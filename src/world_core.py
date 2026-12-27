"""WorldCore v1 — Modular Stems, Canonical ActionEncoder & Clock-Aware Game-Agnostic World Core.

Implements Continual Transfer Slice CT-3 (RFC §3.3 & §4 Slice CT-3):
  1. Tier 1 — Modular Sensory Stems (``ModularStemBank``):
     - Additive base stems inside ``LN_base`` (``nn.ModuleDict``: proprio, ray, optional nav, rule)
       plus shared ``base_bias`` so base capacity is algebraically identical to legacy ``self_encoder``
       with 0 extra parameters.
     - Post-base zero-gated residual vector modality stems (``ZeroGatedResidualStem``):
       ``q = q_base + sum_m tanh(alpha_m) * SiLU(LN_m(E_m(x_m)))`` with ``alpha_m = 0``
       (exact step-0 ``KL == 0.0`` without ``LayerNorm`` variance dilution, non-zero gradients
       satisfying the Single-Zero Boundary Rule).
     - Isolated zero-gated visual cross-attention hook (``ZeroGatedVisualCrossAttention``, ready
       for CT-4 ``NanoPatchPixelStem``) that attends ``q`` into ``T_vis`` without perturbing
       entity ``cross_attn_layers`` or DeepSets pooling.
     - Bias-free ``ActionEncoder`` mapping per-game action vectors ``a_t`` to canonical
       ``e_act = LN(A_g(a_t)) * keep_dh ∈ R^32``.
  2. Tier 2 — Clock-Aware Game-Agnostic ``WorldCore``:
     - Permutation-invariant entity cross-attention + DeepSets fusion -> ``h_t (d_model)``.
     - Factorized ``MinGRUCell`` temporal contexts (``phys_mingru``, ``social_mingru``), optional
       ``macro_mingru``, optional ``vq_radio`` / ``macro_radio``, and universal ``Mini-JEPA``
       dynamics predictor operating on canonical ``e_act ∈ R^32``.
     - Continuous clock-rate scaling ``rho_g = dt_g / 0.05s`` across MinGRU retention
       (``g_scaled = -torch.expm1(rho_g * torch.log1p(-g_0))`` in fp32), finite-difference
       velocity ``dh_t = (h_t - h_{t-1}) / rho_g``, and JEPA residuals
       ``h_{t+1} = h_t + rho_g * Delta_JEPA(...)`` (exact identity at ``rho_g = 1.0``, 0 extra params).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.macro import BoundedMacroMinGRUCell, MACRO_MINGRU_DIM, MacroVQRadio
from src.voice_to_weights import VoiceFiLMParams
from src.vq_radio import SemanticallyAnchoredVQRadio

_C_LINEAR = torch._C._nn.linear
_C_LAYER_NORM = torch.layer_norm
_C_SILU = torch._C._nn.silu

CANONICAL_ACTION_DIM: int = 32
BASE_TICK_DT: float = 0.05  # 20 Hz reference tick period (seconds)
UNIT_BEARING_DIM: int = 4


def augment_tokens_with_unit_bearing(tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
    """Append 4-D unit-bearing + dual-scale soft-clamped angle features to entity tokens.

    Computed in fp32 to prevent fp16/bf16 overflow or sub-degree quantization, with zero
    ``.any()`` branches (``torch.compile``-safe) and NaN-free forward/backward even when
    ``rx == ry == 0`` or ``token_mask == 0``. Uses a fast NumPy path for CPU no-grad
    inference to eliminate eager PyTorch op-dispatch overhead on small ``B=5`` batches.
    """
    if (
        tokens.device.type == "cpu"
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and tokens.dtype == torch.float32
        and token_mask.device.type == "cpu"
        and token_mask.dtype != torch.bfloat16
    ):
        tok_np = tokens.detach().numpy()
        tm_np = token_mask.detach().numpy()
        base = tok_np.shape[-1]
        out_np = np.empty((*tok_np.shape[:-1], base + UNIT_BEARING_DIM), dtype=np.float32)
        out_np[..., :base] = tok_np
        z0 = np.float32(0.0)
        o1 = np.float32(1.0)
        eps = np.float32(1e-10)
        c8 = np.float32(8.0)
        c40 = np.float32(40.0)
        rx = tok_np[..., 8]
        ry = tok_np[..., 9]
        fin = (tm_np > 0) & np.isfinite(rx) & np.isfinite(ry)
        rx_f = np.where(fin, rx, z0)
        ry_f = np.where(fin, ry, z0)
        d2 = rx_f * rx_f + ry_f * ry_f
        valid = fin & np.isfinite(d2) & (d2 > eps)
        safe_rx_0 = np.where(valid, rx_f, z0)
        safe_ry_0 = np.where(valid, ry_f, z0)
        safe_rx_1 = np.where(valid, rx_f, o1)
        safe_d2 = np.where(valid, d2, o1)
        inv_d = np.where(valid, o1 / np.sqrt(np.maximum(safe_d2, eps)), z0)
        phi = np.where(valid, np.arctan2(safe_ry_0, safe_rx_1), z0)
        p8 = c8 * phi
        p40 = c40 * phi
        out_np[..., base] = safe_rx_0 * inv_d
        out_np[..., base + 1] = safe_ry_0 * inv_d
        out_np[..., base + 2] = p8 / (o1 + np.abs(p8))
        out_np[..., base + 3] = p40 / (o1 + np.abs(p40))
        return torch.from_numpy(out_np)

    rx = tokens[..., 8].float()
    ry = tokens[..., 9].float()
    fin = (token_mask > 0) & torch.isfinite(rx) & torch.isfinite(ry)
    rx_f = torch.where(fin, rx, torch.zeros_like(rx))
    ry_f = torch.where(fin, ry, torch.zeros_like(ry))
    d2 = rx_f * rx_f + ry_f * ry_f
    valid = fin & torch.isfinite(d2) & (d2 > 1e-10)
    vf = valid.to(torch.float32)
    safe_rx_0 = torch.where(valid, rx_f, torch.zeros_like(rx_f))
    safe_ry = torch.where(valid, ry_f, torch.zeros_like(ry_f))
    safe_rx_1 = torch.where(valid, rx_f, torch.ones_like(rx_f))
    safe_d2 = torch.where(valid, d2, torch.ones_like(d2))
    inv_d = torch.rsqrt(safe_d2.clamp_min(1e-10))
    ux = safe_rx_0 * inv_d * vf
    uy = safe_ry * inv_d * vf
    phi = torch.atan2(safe_ry, safe_rx_1)
    p8 = 8.0 * phi
    p40 = 40.0 * phi
    b_med = (p8 / (1.0 + p8.abs())) * vf
    b_fine = (p40 / (1.0 + p40.abs())) * vf
    extra = torch.stack((ux, uy, b_med, b_fine), dim=-1).to(dtype=tokens.dtype)
    return torch.cat((tokens, extra), dim=-1)


def _layer_init(
    layer: nn.Linear,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def scale_mingru_gate(
    g_0: torch.Tensor,
    clock_ratio: float = 1.0,
) -> torch.Tensor:
    """Scale MinGRU update gate continuously for tick-rate ratio ``rho_g = dt_g / 0.05s``.

    Preserves wall-clock exponential retention ``1 - g(rho_g) = (1 - g_0)^{rho_g}`` across
    arbitrary game tick rates (e.g. ``rho_g = 1/3`` at 60 Hz, ``rho_g = 2.0`` at 10 Hz).
    Evaluated stably in fp32 via ``-expm1(rho_g * log1p(-g_0))`` so slow channels
    (e.g. 400-tick half-life with ``g_0 ~ 1.7e-3``) never lose significand precision.
    Returns ``g_0`` verbatim at ``clock_ratio == 1.0`` (exact bit identity).
    """
    rho = float(clock_ratio)
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
    if rho == 1.0:
        return g_0
    g_f = g_0.float().clamp(min=0.0, max=1.0 - 1e-7)
    return -torch.expm1(rho * torch.log1p(-g_f))


def build_zero_mean_semi_orthogonal_matrix(
    out_dim: int = CANONICAL_ACTION_DIM,
    in_dim: int = 21,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Construct a deterministic semi-orthogonal zero-column-mean matrix ``U ∈ R^{out_dim × in_dim}``.

    Satisfies:
      - ``U^T U = I_{in_dim}`` (orthonormal columns)
      - ``1_{out_dim}^T U = 0`` (every column has exact zero sum / zero mean)

    Requires ``out_dim > in_dim`` so ``in_dim`` orthonormal vectors fit inside the
    ``(out_dim - 1)``-dimensional subspace orthogonal to ``1_{out_dim}``.
    """
    out_i = int(out_dim)
    in_i = int(in_dim)
    if in_i <= 0 or out_i <= in_i:
        raise ValueError(
            f"Zero-mean semi-orthogonal matrix requires out_dim > in_dim > 0, "
            f"got out_dim={out_i}, in_dim={in_i}"
        )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 10007 + 31337)
    ones = torch.full((out_i, 1), 1.0 / math.sqrt(float(out_i)), dtype=torch.float64)
    rand = torch.randn((out_i, in_i), generator=gen, dtype=torch.float64)
    # Remove any component along ones before QR for maximum numerical conditioning.
    rand = rand - ones * (ones.T @ rand)
    mat = torch.cat([ones, rand], dim=1)  # (out_i, in_i + 1)
    q, r = torch.linalg.qr(mat, mode="reduced")
    # Fix sign ambiguity deterministically using diag(R).
    diag_sign = torch.where(torch.diag(r) >= 0.0, 1.0, -1.0)
    q = q * diag_sign.unsqueeze(0)
    u = q[:, 1 : 1 + in_i].contiguous()
    return u.to(dtype=dtype)


class FiLMModulator(nn.Module):
    """Near-identity Feature-wise Linear Modulation: ``(1 + gamma(c)) * h + beta(c)``.

    Uses tiny weight init (std=0.02, bias=0) so modulation starts near identity while
    allowing non-zero gradients to flow into ``ctx`` (e.g. ``z_phys``) from step 1.
    """

    def __init__(self, ctx_dim: int, feat_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(ctx_dim, 2 * feat_dim, bias=bias)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, ctx: torch.Tensor | None) -> torch.Tensor:
        if ctx is None:
            return h
        gamma_delta, beta = self.proj(ctx).chunk(2, dim=-1)
        return h * (1.0 + gamma_delta) + beta


def _apply_cached_film(
    h: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """Apply precomputed FiLM ``h * scale + shift`` with zero-shot batch/env/sequence broadcasting."""
    s = scale
    b = shift
    if h.ndim == 2:
        if s.ndim == 2 and s.shape[0] != 1 and s.shape[0] != h.shape[0] and h.shape[0] % s.shape[0] == 0:
            rep = h.shape[0] // s.shape[0]
            s = s.repeat_interleave(rep, dim=0)
            b = b.repeat_interleave(rep, dim=0)
    elif h.ndim == 3:
        bsz = h.shape[1]
        if s.ndim == 2:
            if s.shape[0] != 1 and s.shape[0] != bsz and bsz % s.shape[0] == 0:
                rep = bsz // s.shape[0]
                s = s.repeat_interleave(rep, dim=0)
                b = b.repeat_interleave(rep, dim=0)
            s = s.unsqueeze(0)
            b = b.unsqueeze(0)
    return h * s + b


class MinGRUCell(nn.Module):
    """Minimal Gated Recurrent Unit (Feng et al., 2024): ``h_t = (1 - g_t) * h_{t-1} + g_t * u_t``.

    O(1) step at inference (<0.05 ms on CPU B=5), single-GEMM O(log T) parallel scan on GPU
    unrolls, and continuous clock-rate scaling ``rho_g = dt_g / 0.05s`` (exact identity at 1.0).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        gate_bias_range: tuple[float, float] | None = None,
        gate_bias_blocks: tuple[int, ...] | None = None,
        clock_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(clock_ratio)) or float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.clock_ratio = float(clock_ratio)
        self.proj = _layer_init(nn.Linear(in_dim, 2 * hidden_dim), std=1.0)
        if gate_bias_range is None:
            # Slightly negative gate bias gives ~4-5 tick initial integration window.
            nn.init.constant_(self.proj.bias[:hidden_dim], -1.0)
        else:
            b_fast, b_slow = gate_bias_range
            blocks = gate_bias_blocks if gate_bias_blocks is not None else (hidden_dim,)
            if len(blocks) == 0 or any(int(sz) <= 0 for sz in blocks) or sum(int(sz) for sz in blocks) != hidden_dim:
                raise ValueError(
                    f"gate_bias_blocks={blocks} must contain positive sizes summing to hidden_dim={hidden_dim}"
                )
            with torch.no_grad():
                off = 0
                for sz in blocks:
                    sz_i = int(sz)
                    self.proj.bias[off : off + sz_i].copy_(
                        torch.linspace(
                            float(b_fast),
                            float(b_slow),
                            sz_i,
                            device=self.proj.bias.device,
                            dtype=self.proj.bias.dtype,
                        )
                    )
                    off += sz_i
        self.norm = nn.LayerNorm(hidden_dim)

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_cpu_fast"] = None
        return st

    def _get_cpu_fast(self) -> tuple[Any, ...] | None:
        d = self.__dict__
        if d.get("training", True):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods = self._modules
        proj = mods.get("proj")
        norm = mods.get("norm")
        if proj is None or norm is None:
            return None
        cached = d.get("_cpu_fast")
        if cached is not None:
            (r_proj, r_norm, pw, pb, nw, nb, pv0, pv1, nv0, nv1, pd0, pd1, nd0, nd1, data) = cached
            if (
                proj is r_proj
                and norm is r_norm
                and not r_proj._forward_hooks
                and not r_proj._forward_pre_hooks
                and not r_norm._forward_hooks
                and not r_norm._forward_pre_hooks
                and r_proj._parameters.get("weight") is pw and pw._version == pv0 and pw.data_ptr() == pd0
                and r_proj._parameters.get("bias") is pb and (pb is None or (pb._version == pv1 and pb.data_ptr() == pd1))
                and r_norm._parameters.get("weight") is nw and (nw is None or (nw._version == nv0 and nw.data_ptr() == nd0))
                and r_norm._parameters.get("bias") is nb and (nb is None or (nb._version == nv1 and nb.data_ptr() == nd1))
            ):
                return data
        if (
            type(proj) is not nn.Linear
            or type(norm) is not nn.LayerNorm
            or proj._forward_hooks
            or proj._forward_pre_hooks
            or norm._forward_hooks
            or norm._forward_pre_hooks
        ):
            d["_cpu_fast"] = None
            return None
        pw, pb = proj.weight, proj.bias
        nw, nb = norm.weight, norm.bias
        if (
            pw.device.type != "cpu"
            or pw.dtype != torch.float32
            or (pb is not None and (pb.device.type != "cpu" or pb.dtype != torch.float32))
            or (nw is not None and (nw.device.type != "cpu" or nw.dtype != torch.float32))
            or (nb is not None and (nb.device.type != "cpu" or nb.dtype != torch.float32))
        ):
            d["_cpu_fast"] = None
            return None
        data = (pw, pb, norm.normalized_shape, nw, nb, norm.eps)
        d["_cpu_fast"] = (
            proj, norm, pw, pb, nw, nb,
            pw._version, pb._version if pb is not None else -1,
            nw._version if nw is not None else -1, nb._version if nb is not None else -1,
            pw.data_ptr(), pb.data_ptr() if pb is not None else 0,
            nw.data_ptr() if nw is not None else 0, nb.data_ptr() if nb is not None else 0,
            data,
        )
        return data

    def step(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        in_dtype = x.dtype
        rho = self.__dict__["clock_ratio"] if clock_ratio is None else float(clock_ratio)
        if (
            rho == 1.0
            and not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and in_dtype == torch.float32
            and h_prev.dtype == torch.float32
            and x.device.type == "cpu"
            and h_prev.device.type == "cpu"
        ):
            fast = self._get_cpu_fast()
            if fast is not None:
                pw, pb, n_shape, nw, nb, n_eps = fast
                gate_logit, cand = _C_LINEAR(x, pw, pb).chunk(2, dim=-1)
                g = torch.sigmoid(gate_logit)
                h = (1.0 - g) * h_prev + g * cand
                return _C_LAYER_NORM(h, n_shape, nw, nb, n_eps), h
        gate_logit, cand = self.proj(x).chunk(2, dim=-1)
        if rho == 1.0 and in_dtype == torch.float32 and h_prev.dtype == torch.float32 and gate_logit.dtype == torch.float32:
            g = torch.sigmoid(gate_logit)
            h = (1.0 - g) * h_prev + g * cand
            return self.norm(h), h
        g = scale_mingru_gate(torch.sigmoid(gate_logit.float()), rho)
        h = (1.0 - g) * h_prev.float() + g * cand.float()
        b_out = h.to(in_dtype)
        return self.norm(b_out), b_out

    def unroll(
        self,
        x_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        h_init: torch.Tensor,
        *,
        reset_h_seq: torch.Tensor | None = None,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll ``x_seq (T, B, in_dim)`` returning ``(z_seq, h_last)`` via O(log T) parallel scan.

        When ``reset_h_seq`` is provided (shape ``(T, B, hidden_dim)``), steps where
        ``done_prev_seq[t, b]`` is True initialize from ``reset_h_seq[t, b]`` instead
        of zeros (e.g., for restored post-plant retake episodes).
        """
        t_len = x_seq.shape[0]
        in_dtype = x_seq.dtype
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        g_all, u_all = self.proj(x_seq).chunk(2, dim=-1)
        g_all = scale_mingru_gate(torch.sigmoid(g_all.float()), rho)
        u_all = u_all.float()
        keep = (~done_prev_seq.bool()).to(torch.float32).unsqueeze(-1)  # (T, B, 1)

        a = (1.0 - g_all) * keep
        b = g_all * u_all
        if reset_h_seq is not None:
            b = b + (1.0 - g_all) * (1.0 - keep) * reset_h_seq.float()
        b0 = a[0] * h_init.float() + b[0]
        if t_len == 1:
            out = self.norm(b0.to(in_dtype)).unsqueeze(0)
            return out, b0.to(in_dtype)
        b = torch.cat([b0.unsqueeze(0), b[1:]], dim=0)

        step = 1
        while step < t_len:
            b = torch.cat([b[:step], a[step:] * b[:-step] + b[step:]], dim=0)
            if (step << 1) < t_len:
                a = torch.cat([a[:step], a[step:] * a[:-step]], dim=0)
            step <<= 1
        b_out = b.to(in_dtype)
        return self.norm(b_out), b_out[-1]


class MaskedCrossAttentionBlock(nn.Module):
    """Single-query multi-head masked cross-attention (self queries entity tokens) + FFN.

    Strictly permutation-invariant over entity tokens and NaN-safe when token_mask is all zero.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        attn_dim: int = 64,
        ffn_dim: int = 192,
    ) -> None:
        super().__init__()
        assert attn_dim % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.attn_dim = attn_dim
        self.head_dim = attn_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_norm = nn.LayerNorm(d_model)
        self.q_proj = _layer_init(nn.Linear(d_model, attn_dim), std=1.0)
        self.kv_proj = _layer_init(nn.Linear(d_model, 2 * attn_dim), std=1.0)
        self.out_proj = _layer_init(nn.Linear(attn_dim, d_model), std=1.0)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _layer_init(nn.Linear(d_model, ffn_dim)),
            nn.SiLU(),
            _layer_init(nn.Linear(ffn_dim, d_model), std=1.0),
        )

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_cpu_fast"] = None
        return st

    def _get_cpu_fast(self) -> tuple[Any, ...] | None:
        d = self.__dict__
        if d.get("training", True):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods = self._modules
        cached = d.get("_cpu_fast")
        if cached is not None:
            r_mods, r_params, data = cached
            fm = r_mods[5]._modules
            if (
                mods.get("q_norm") is r_mods[0]
                and mods.get("q_proj") is r_mods[1]
                and mods.get("kv_proj") is r_mods[2]
                and mods.get("out_proj") is r_mods[3]
                and mods.get("ffn_norm") is r_mods[4]
                and mods.get("ffn") is r_mods[5]
                and len(fm) == 3
                and fm.get("0") is r_mods[6]
                and fm.get("1") is r_mods[7]
                and fm.get("2") is r_mods[8]
            ):
                ok = True
                for m in r_mods:
                    if m._forward_hooks or m._forward_pre_hooks:
                        ok = False
                        break
                if ok:
                    for owner, attr, t, ver, ptr in r_params:
                        if owner._parameters.get(attr) is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                if ok:
                    return data
        qn = mods.get("q_norm")
        qp = mods.get("q_proj")
        kvp = mods.get("kv_proj")
        op = mods.get("out_proj")
        fn = mods.get("ffn_norm")
        ffn = mods.get("ffn")
        if (
            type(qn) is not nn.LayerNorm
            or type(qp) is not nn.Linear
            or type(kvp) is not nn.Linear
            or type(op) is not nn.Linear
            or type(fn) is not nn.LayerNorm
            or type(ffn) is not nn.Sequential
            or len(ffn) != 3
            or type(ffn[0]) is not nn.Linear
            or type(ffn[1]) is not nn.SiLU
            or type(ffn[2]) is not nn.Linear
        ):
            d["_cpu_fast"] = None
            return None
        f0, f1, f2 = ffn[0], ffn[1], ffn[2]
        all_mods = (qn, qp, kvp, op, fn, ffn, f0, f1, f2)
        if any(m._forward_hooks or m._forward_pre_hooks for m in all_mods):
            d["_cpu_fast"] = None
            return None
        entries = (
            (qn, "weight", qn.weight), (qn, "bias", qn.bias),
            (qp, "weight", qp.weight), (qp, "bias", qp.bias),
            (kvp, "weight", kvp.weight), (kvp, "bias", kvp.bias),
            (op, "weight", op.weight), (op, "bias", op.bias),
            (fn, "weight", fn.weight), (fn, "bias", fn.bias),
            (f0, "weight", f0.weight), (f0, "bias", f0.bias),
            (f2, "weight", f2.weight), (f2, "bias", f2.bias),
        )
        r_params = []
        for owner, attr, t in entries:
            if t is not None:
                if t.device.type != "cpu" or t.dtype != torch.float32:
                    d["_cpu_fast"] = None
                    return None
                r_params.append((owner, attr, t, t._version, t.data_ptr()))
        data = (
            d["num_heads"], d["head_dim"], d["attn_dim"], d["scale"],
            qn.normalized_shape, qn.weight, qn.bias, qn.eps,
            qp.weight, qp.bias, kvp.weight, kvp.bias, op.weight, op.bias,
            fn.normalized_shape, fn.weight, fn.bias, fn.eps,
            f0.weight, f0.bias, f2.weight, f2.bias,
        )
        d["_cpu_fast"] = (all_mods, tuple(r_params), data)
        return data

    def forward(
        self,
        q: torch.Tensor,
        entities: torch.Tensor,
        mask_bool_3d: torch.Tensor,
        mask_f_3d: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> torch.Tensor:
        if (
            not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and q.device.type == "cpu"
            and q.dtype == torch.float32
            and entities.dtype == torch.float32
        ):
            fast = self._get_cpu_fast()
            if fast is not None:
                (
                    nh, hd, ad, sc,
                    qn_sh, qn_w, qn_b, qn_e,
                    qp_w, qp_b, kv_w, kv_b, op_w, op_b,
                    fn_sh, fn_w, fn_b, fn_e,
                    f0_w, f0_b, f2_w, f2_b,
                ) = fast
                bsz, n_tok, _ = entities.shape
                qn = _C_LAYER_NORM(q, qn_sh, qn_w, qn_b, qn_e)
                kv = _C_LINEAR(entities, kv_w, kv_b)
                if all_valid:
                    qh = _C_LINEAR(qn, qp_w, qp_b).view(bsz, nh, 1, hd)
                    kv_v = kv.view(bsz, n_tok, 2, nh, hd)
                    ctx = F.scaled_dot_product_attention(
                        qh, kv_v[:, :, 0].transpose(1, 2), kv_v[:, :, 1].transpose(1, 2)
                    ).reshape(bsz, ad)
                else:
                    qh = _C_LINEAR(qn, qp_w, qp_b).view(bsz, 1, nh, hd)
                    k_raw, v_raw = kv.chunk(2, dim=-1)
                    kh = k_raw.view(bsz, n_tok, nh, hd)
                    vh = v_raw.view(bsz, n_tok, nh, hd)
                    scores = (kh * qh).sum(dim=-1) * sc
                    scores = scores.masked_fill(~mask_bool_3d, -1e9)
                    attn = F.softmax(scores, dim=1) * mask_f_3d
                    ctx = (vh * attn.unsqueeze(-1)).sum(dim=1).reshape(bsz, ad)
                q = q + _C_LINEAR(ctx, op_w, op_b)
                fn = _C_LAYER_NORM(q, fn_sh, fn_w, fn_b, fn_e)
                return q + _C_LINEAR(_C_SILU(_C_LINEAR(fn, f0_w, f0_b)), f2_w, f2_b)

        bsz, n_tok, _ = entities.shape
        q_n = self.q_norm(q)

        q_h = self.q_proj(q_n).view(bsz, 1, self.num_heads, self.head_dim)
        k_raw, v_raw = self.kv_proj(entities).chunk(2, dim=-1)
        k_h = k_raw.view(bsz, n_tok, self.num_heads, self.head_dim)
        v_h = v_raw.view(bsz, n_tok, self.num_heads, self.head_dim)

        scores = (k_h * q_h).sum(dim=-1) * self.scale  # (B, M, H)
        neg_val = -1e4 if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(~mask_bool_3d, neg_val)

        attn = F.softmax(scores, dim=1) * mask_f_3d  # (B, M, H)
        ctx = (v_h * attn.unsqueeze(-1)).sum(dim=1).reshape(bsz, self.attn_dim)
        q = q + self.out_proj(ctx)
        q = q + self.ffn(self.ffn_norm(q))
        return q


# ---------------------------------------------------------------------------
# Tier 1 — Modular Sensory Stems & Canonical ActionEncoder
# ---------------------------------------------------------------------------


class ActionEncoder(nn.Module):
    """Bias-free per-game action encoder: ``e_act = LN(A_g(a_t)) * keep_dh ∈ R^{32}``.

    Post-LayerNorm ``keep_mask`` masking ensures tick-0 and episode-reset vectors stay
    identically ``0`` even after training pushes ``norm.bias`` away from zero.
    Set ``use_norm=False`` for non-constant-norm action encodings (e.g. Era-3/4 barycentric
    fine-aim or folded stance vectors) so closed-form isometric migration stays exact.
    """

    def __init__(
        self,
        in_dim: int,
        action_embed_dim: int = CANONICAL_ACTION_DIM,
        *,
        eps: float = 1e-5,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_embed_dim = int(action_embed_dim)
        self.use_norm = bool(use_norm)
        self.proj = nn.Linear(self.in_dim, self.action_embed_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight, gain=1.0)
        self.norm: nn.Module = (
            nn.LayerNorm(self.action_embed_dim, eps=float(eps)) if self.use_norm else nn.Identity()
        )

    def forward(
        self,
        act: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e = self.norm(self.proj(act))
        if keep_mask is not None:
            km = keep_mask.to(device=e.device, dtype=e.dtype)
            if km.ndim == e.ndim - 1:
                km = km.unsqueeze(-1)
            e = e * km
        return e


class StructuredRayMLP(nn.Module):
    """Pure-Linear 2-stage structured 24-ray encoder (Spatial R3).

    Maps ``(..., num_rays, ray_feat_dim)`` or flattened ``(..., num_rays * ray_feat_dim)``
    to ``(..., out_dim)`` using branchless 7-class hit-type one-hot encoding, replicate-padded
    left/right depth differences via a single matmul, normalized ray angles, and a 3-ray local
    window projection (all pure Linear ops; zero Conv1d / oneDNN thread-pool thrashing at B=5).
    """

    def __init__(
        self,
        num_rays: int = 24,
        ray_feat_dim: int = 2,
        win_hidden: int = 8,
        out_dim: int = 48,
    ) -> None:
        super().__init__()
        r = int(num_rays)
        f_dim = int(ray_feat_dim)
        if r < 1:
            raise ValueError(f"num_rays must be >= 1, got {num_rays}")
        if f_dim < 2:
            raise ValueError(f"ray_feat_dim must be >= 2, got {ray_feat_dim}")
        self.num_rays = r
        self.ray_feat_dim = f_dim
        self.win_hidden = int(win_hidden)
        self.out_dim = int(out_dim)

        self.register_buffer(
            "edges_lo",
            torch.tensor([float("-inf"), 0.10, 0.30, 0.45, 0.55, 0.70, 0.90], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "edges_hi",
            torch.tensor([0.10, 0.30, 0.45, 0.55, 0.70, 0.90, float("inf")], dtype=torch.float32),
            persistent=False,
        )

        diff_mat = torch.zeros((r, 2 * r), dtype=torch.float32)
        for i in range(r):
            if i > 0:
                diff_mat[i, 2 * i] = 1.0
                diff_mat[i - 1, 2 * i] = -1.0
            if i < r - 1:
                diff_mat[i, 2 * i + 1] = 1.0
                diff_mat[i + 1, 2 * i + 1] = -1.0
        self.register_buffer("diff_mat", diff_mat, persistent=False)

        angles = (
            torch.zeros((1, 1, 1), dtype=torch.float32)
            if r == 1
            else torch.linspace(-1.0, 1.0, r, dtype=torch.float32).view(1, r, 1)
        )
        self.register_buffer("ray_angles", angles, persistent=False)

        win_idx = torch.tensor(
            [min(max(i + off, 0), r - 1) for i in range(r) for off in (-1, 0, 1)],
            dtype=torch.long,
        )
        self.register_buffer("win_idx", win_idx, persistent=False)

        self.win_proj = _layer_init(nn.Linear(33, self.win_hidden))
        self.out_proj = _layer_init(nn.Linear(r * self.win_hidden, self.out_dim))

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_cpu_fast"] = None
        return st

    def _get_cpu_fast(self) -> tuple[Any, ...] | None:
        d = self.__dict__
        if d.get("training", True):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods = self._modules
        bufs = self._buffers
        cached = d.get("_cpu_fast")
        if cached is not None:
            r_mods, r_params, data = cached
            if mods.get("win_proj") is r_mods[0] and mods.get("out_proj") is r_mods[1]:
                if (
                    not r_mods[0]._forward_hooks
                    and not r_mods[0]._forward_pre_hooks
                    and not r_mods[1]._forward_hooks
                    and not r_mods[1]._forward_pre_hooks
                    and bufs.get("edges_lo") is data[3]
                    and bufs.get("edges_hi") is data[4]
                    and bufs.get("diff_mat") is data[5]
                    and bufs.get("ray_angles") is data[6]
                    and bufs.get("win_idx") is data[7]
                    and (r_mods[0].bias is None) == (data[14] is None)
                    and (r_mods[1].bias is None) == (data[16] is None)
                ):
                    ok = True
                    for is_buf, owner, attr, t, ver, ptr in r_params:
                        cur = owner._buffers.get(attr) if is_buf else owner._parameters.get(attr)
                        if cur is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                    if ok:
                        return data
        wp = mods.get("win_proj")
        op = mods.get("out_proj")
        if (
            type(wp) is not nn.Linear
            or type(op) is not nn.Linear
            or wp._forward_hooks or wp._forward_pre_hooks
            or op._forward_hooks or op._forward_pre_hooks
        ):
            d["_cpu_fast"] = None
            return None
        elo = bufs.get("edges_lo")
        ehi = bufs.get("edges_hi")
        dm = bufs.get("diff_mat")
        ra = bufs.get("ray_angles")
        wi = bufs.get("win_idx")
        if any(x is None or x.device.type != "cpu" for x in (elo, ehi, dm, ra, wi)):
            d["_cpu_fast"] = None
            return None
        if wp.weight is None or op.weight is None:
            d["_cpu_fast"] = None
            return None
        entries = (
            (False, wp, "weight", wp.weight), (False, wp, "bias", wp.bias),
            (False, op, "weight", op.weight), (False, op, "bias", op.bias),
            (True, self, "edges_lo", elo), (True, self, "edges_hi", ehi),
            (True, self, "diff_mat", dm), (True, self, "ray_angles", ra),
            (True, self, "win_idx", wi),
        )
        r_params = []
        for idx, (is_buf, owner, attr, t) in enumerate(entries):
            if t is not None:
                if t.device.type != "cpu" or (idx < 8 and t.dtype != torch.float32):
                    d["_cpu_fast"] = None
                    return None
                r_params.append((is_buf, owner, attr, t, t._version, t.data_ptr()))
        elo_np = elo.detach().numpy()
        ehi_np = ehi.detach().numpy()
        dm_np = dm.detach().numpy()
        ra_np = ra.detach().numpy()
        wi_np = wi.detach().numpy()
        wp_wt_np = wp.weight.detach().numpy().T
        wb_np = None if wp.bias is None else wp.bias.detach().numpy()
        ow_wt_np = op.weight.detach().numpy().T
        ob_np = None if op.bias is None else op.bias.detach().numpy()
        data = (
            d["num_rays"], d["ray_feat_dim"], d["win_hidden"],
            elo, ehi, dm, ra, wi,
            elo_np, ehi_np, dm_np, ra_np, wi_np,
            wp_wt_np, wb_np, ow_wt_np, ob_np,
        )
        d["_cpu_fast"] = ((wp, op), tuple(r_params), data)
        return data

    def forward(self, ray_obs: torch.Tensor) -> torch.Tensor:
        d = self.__dict__
        if (
            not d.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and ray_obs.device.type == "cpu"
            and ray_obs.dtype == torch.float32
        ):
            fast = self._get_cpu_fast()
            if fast is not None:
                (
                    r_sz, f_dim, w_hid,
                    _elo, _ehi, _dm, _ra, _wi,
                    elo_np, ehi_np, dm_np, ra_np, wi_np,
                    wp_wt_np, wb_np, ow_wt_np, ob_np,
                ) = fast
                x = ray_obs.detach().numpy()
                if not (x.ndim >= 2 and x.shape[-1] == f_dim and x.shape[-2] == r_sz):
                    x = x.reshape(*x.shape[:-1], r_sz, f_dim)
                lead = x.shape[:-2]
                depth = x[..., 0]
                ht = x[..., 1:2]
                oh = ((ht >= elo_np) & (ht < ehi_np)).astype(np.float32)
                diffs = np.matmul(depth, dm_np).reshape(*lead, r_sz, 2)
                if len(lead) == 1:
                    angles = np.broadcast_to(ra_np, (lead[0], r_sz, 1))
                elif len(lead) == 0:
                    angles = ra_np.reshape(r_sz, 1)
                else:
                    angles = np.broadcast_to(
                        ra_np.reshape((1,) * len(lead) + (r_sz, 1)),
                        (*lead, r_sz, 1),
                    )
                per_ray = np.concatenate((depth[..., None], oh, diffs, angles), axis=-1)
                win = per_ray[..., wi_np, :].reshape(*lead, r_sz, 33)
                h = np.matmul(win, wp_wt_np)
                if wb_np is not None:
                    h = h + wb_np
                one = np.float32(1.0)
                lo = np.float32(-80.0)
                hi = np.float32(80.0)
                h = (h / (one + np.exp(-np.clip(h, lo, hi)))).reshape(*lead, r_sz * w_hid)
                out = np.matmul(h, ow_wt_np)
                if ob_np is not None:
                    out = out + ob_np
                out = out / (one + np.exp(-np.clip(out, lo, hi)))
                return torch.from_numpy(out)

        if (
            ray_obs.ndim >= 2
            and ray_obs.shape[-1] == self.ray_feat_dim
            and ray_obs.shape[-2] == self.num_rays
        ):
            x = ray_obs
        else:
            x = ray_obs.reshape(*ray_obs.shape[:-1], self.num_rays, self.ray_feat_dim)
        lead = x.shape[:-2]
        dtype = x.dtype

        depth = x[..., 0]  # (*lead, R)
        ht = x[..., 1].float().unsqueeze(-1)  # (*lead, R, 1)
        oh = ((ht >= self.edges_lo) & (ht < self.edges_hi)).to(dtype=dtype)  # (*lead, R, 7)

        diffs = torch.matmul(depth, self.diff_mat.to(dtype=dtype)).reshape(
            *lead, self.num_rays, 2
        )
        angles_buf = self.ray_angles.to(dtype=dtype)
        if len(lead) == 1:
            angles = angles_buf.expand(lead[0], self.num_rays, 1)
        else:
            angles = angles_buf.view((1,) * len(lead) + (self.num_rays, 1)).expand(
                *lead, self.num_rays, 1
            )

        per_ray = torch.cat([depth.unsqueeze(-1), oh, diffs, angles], dim=-1)  # (*lead, R, 11)
        win = per_ray.index_select(-2, self.win_idx).reshape(*lead, self.num_rays, 33)
        h = F.silu(self.win_proj(win)).reshape(*lead, self.num_rays * self.win_hidden)
        return F.silu(self.out_proj(h))


class RayBaseStem(nn.Module):
    """Additive TactiSwarm 24-ray base stem: ``encoder -> Linear(48, d_model, bias=False)``."""

    def __init__(
        self,
        ray_in_dim: int,
        d_model: int = 128,
        hidden_dim: int = 48,
        *,
        use_structured_rays: bool = False,
        num_rays: int = 24,
    ) -> None:
        super().__init__()
        self.ray_in_dim = int(ray_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.use_structured_rays = bool(use_structured_rays)
        self.num_rays = int(num_rays)
        if self.use_structured_rays:
            if self.num_rays < 1 or self.ray_in_dim % self.num_rays != 0:
                raise ValueError(
                    f"ray_in_dim={self.ray_in_dim} must be divisible by num_rays={self.num_rays}"
                )
            self.encoder: nn.Module = StructuredRayMLP(
                num_rays=self.num_rays,
                ray_feat_dim=self.ray_in_dim // self.num_rays,
                win_hidden=8,
                out_dim=self.hidden_dim,
            )
        else:
            self.encoder = nn.Sequential(
                _layer_init(nn.Linear(self.ray_in_dim, self.hidden_dim)),
                nn.SiLU(),
            )
        self.proj = _layer_init(nn.Linear(self.hidden_dim, self.d_model, bias=False))

    def forward(self, ray_obs: torch.Tensor) -> torch.Tensor:
        if ray_obs.ndim >= 3:
            flat = ray_obs.reshape(*ray_obs.shape[:-2], self.ray_in_dim)
        else:
            flat = ray_obs.reshape(-1, self.ray_in_dim)
        return self.proj(self.encoder(flat))


class NavBaseStem(nn.Module):
    """Additive TactiSwarm static navigation base stem: ``Linear(nav_dim, 32) -> SiLU -> Linear(32, d_model, bias=False)``."""

    def __init__(
        self,
        nav_obs_dim: int,
        d_model: int = 128,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.nav_obs_dim = int(nav_obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.encoder = nn.Sequential(
            _layer_init(nn.Linear(self.nav_obs_dim, self.hidden_dim)),
            nn.SiLU(),
        )
        self.proj = _layer_init(nn.Linear(self.hidden_dim, self.d_model, bias=False))

    def forward(self, nav_obs: torch.Tensor) -> torch.Tensor:
        in_dim = int(nav_obs.shape[-1])
        if in_dim > self.nav_obs_dim:
            nav_obs = nav_obs[..., : self.nav_obs_dim]
        elif in_dim < self.nav_obs_dim:
            nav_obs = F.pad(nav_obs, (0, self.nav_obs_dim - in_dim))
        flat = nav_obs.reshape(*nav_obs.shape[:-1], self.nav_obs_dim)
        return self.proj(self.encoder(flat))


class ZeroGatedResidualStem(nn.Module):
    """Post-base zero-gated residual modality stem (RFC §3.3):

    ``delta_q = tanh(alpha_m) * SiLU(LN_m(E_m(x_m)))`` with ``alpha_m = 0 ∈ R^{d_model}``.
    Preserves exact step-0 ``KL == 0.0`` without diluting ``LN_base`` variance, while
    guaranteeing non-zero gradients to ``alpha_m`` on step 1 and to ``E_m`` on step 2.
    """

    def __init__(
        self,
        encoder: nn.Module,
        d_model: int = 128,
        *,
        apply_norm: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.d_model = int(d_model)
        self.apply_norm = bool(apply_norm)
        self.norm: nn.LayerNorm | None = nn.LayerNorm(self.d_model) if self.apply_norm else None
        self.alpha = nn.Parameter(torch.zeros(self.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        if self.norm is not None:
            feat = self.norm(feat)
        return torch.tanh(self.alpha) * F.silu(feat)


class ZeroGatedVisualCrossAttention(nn.Module):
    """Isolated zero-gated visual cross-attention branch (RFC §3.3, ready for CT-4):

    ``q <- q + tanh(alpha_vis) * CrossAttn_vis(LN_q(q), T_vis)`` with ``alpha_vis = 0``.
    Keeps entity ``cross_attn_layers`` and DeepSets pooling strictly dedicated to discrete
    entity/radar tokens (zero softmax denominator drift or mean_pool dilution).
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        attn_dim: int = 64,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim={attn_dim} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.attn_dim = int(attn_dim)
        self.head_dim = self.attn_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_norm = nn.LayerNorm(self.d_model)
        self.q_proj = _layer_init(nn.Linear(self.d_model, self.attn_dim), std=1.0)
        self.kv_proj = _layer_init(nn.Linear(self.d_model, 2 * self.attn_dim), std=1.0)
        self.out_proj = _layer_init(nn.Linear(self.attn_dim, self.d_model), std=1.0)
        self.alpha = nn.Parameter(torch.zeros(self.d_model))

    def forward(
        self,
        q: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            q: ``(B, D)`` self query token.
            visual_tokens: ``(B, K_vis, D)`` encoded visual patch tokens (e.g. ``K_vis=16``).
            visual_mask: optional ``(B, K_vis)`` bool mask (NaN-safe when all-zero).
        """
        bsz, k_vis, _ = visual_tokens.shape
        q_n = self.q_norm(q)
        q_h = self.q_proj(q_n).view(bsz, 1, self.num_heads, self.head_dim)
        k_raw, v_raw = self.kv_proj(visual_tokens).chunk(2, dim=-1)
        k_h = k_raw.view(bsz, k_vis, self.num_heads, self.head_dim)
        v_h = v_raw.view(bsz, k_vis, self.num_heads, self.head_dim)

        scores = (k_h * q_h).sum(dim=-1) * self.scale  # (B, K_vis, H)
        if visual_mask is not None:
            m_bool = visual_mask.bool().unsqueeze(-1)
            m_f = m_bool.to(visual_tokens.dtype)
            neg_val = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(~m_bool, neg_val)
            attn = F.softmax(scores, dim=1) * m_f
        else:
            attn = F.softmax(scores, dim=1)
        ctx = (v_h * attn.unsqueeze(-1)).sum(dim=1).reshape(bsz, self.attn_dim)
        return q + torch.tanh(self.alpha) * self.out_proj(ctx)


class ModularStemBank(nn.Module):
    """Decoupled Tier-1 sensory stem bank replacing flat concatenated ``self_encoder``.

    Computes:
      1. Additive base stems inside ``LN_base``:
         ``q_base = SiLU(LN_base(base_bias + sum_{k in base_stems} E_k(x_k)))``
      2. Post-base zero-gated residual modality stems:
         ``q = q_base + sum_{m in residual_stems} tanh(alpha_m) * SiLU(LN_m(E_m(x_m)))``
      3. Optional isolated zero-gated visual cross-attention hook:
         ``q = q + tanh(alpha_vis) * CrossAttn_vis(LN_q(q), T_vis)``
    """

    def __init__(
        self,
        base_stems: Mapping[str, nn.Module],
        d_model: int = 128,
        *,
        use_visual_cross_attn: bool = False,
        num_heads: int = 4,
        attn_dim: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.attn_dim = int(attn_dim)
        self.base_stems = nn.ModuleDict(dict(base_stems))
        self.base_bias = nn.Parameter(torch.zeros(self.d_model))
        self.base_norm = nn.LayerNorm(self.d_model)
        self.residual_stems = nn.ModuleDict()
        self.visual_cross_attn: ZeroGatedVisualCrossAttention | None = (
            ZeroGatedVisualCrossAttention(
                d_model=self.d_model,
                num_heads=self.num_heads,
                attn_dim=self.attn_dim,
            )
            if use_visual_cross_attn
            else None
        )

    def register_residual_stem(
        self,
        name: str,
        encoder: nn.Module,
        *,
        apply_norm: bool = True,
    ) -> ZeroGatedResidualStem:
        """Attach a post-base zero-gated residual modality stem (exact step-0 ``KL == 0.0``)."""
        if name in self.base_stems:
            raise ValueError(f"Residual stem name {name!r} collides with an existing base stem")
        stem = (
            encoder
            if isinstance(encoder, ZeroGatedResidualStem)
            else ZeroGatedResidualStem(encoder, d_model=self.d_model, apply_norm=apply_norm)
        )
        # Match existing module device/dtype
        stem = stem.to(device=self.base_bias.device, dtype=self.base_bias.dtype)
        self.residual_stems[name] = stem
        return stem

    def attach_visual_cross_attn(
        self,
        *,
        num_heads: int | None = None,
        attn_dim: int | None = None,
    ) -> ZeroGatedVisualCrossAttention:
        """Attach the isolated zero-gated visual cross-attention branch if not already present."""
        if self.visual_cross_attn is None:
            self.visual_cross_attn = ZeroGatedVisualCrossAttention(
                d_model=self.d_model,
                num_heads=self.num_heads if num_heads is None else int(num_heads),
                attn_dim=self.attn_dim if attn_dim is None else int(attn_dim),
            ).to(device=self.base_bias.device, dtype=self.base_bias.dtype)
        return self.visual_cross_attn

    def forward(
        self,
        base_inputs: Mapping[str, torch.Tensor],
        *,
        extra_inputs: Mapping[str, torch.Tensor] | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        drop_base_stems: Sequence[str] | Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Aggregate additive base stems -> ``LN_base`` -> ``SiLU`` -> residual stems -> visual hook.

        ``drop_base_stems`` supports CT-4 post-encoder sensor dropout: pass either a sequence of
        stem names to omit completely or a mapping ``{stem_name: keep_mask}`` where ``keep_mask``
        broadcasts onto ``(B, d_model)``.
        """
        acc: torch.Tensor | None = None
        drop_set: set[str] | None = None
        drop_masks: Mapping[str, torch.Tensor] | None = None
        if drop_base_stems is not None:
            if isinstance(drop_base_stems, Mapping):
                drop_masks = drop_base_stems
            else:
                drop_set = set(drop_base_stems)

        for name, stem in self.base_stems.items():
            if drop_set is not None and name in drop_set:
                continue
            x = base_inputs.get(name)
            if x is None:
                continue
            contrib = stem(x)
            if drop_masks is not None and name in drop_masks:
                m = drop_masks[name].to(device=contrib.device, dtype=contrib.dtype)
                if m.ndim == contrib.ndim - 1:
                    m = m.unsqueeze(-1)
                contrib = contrib * m
            acc = contrib if acc is None else (acc + contrib)

        if acc is None:
            raise ValueError("ModularStemBank received no active base_inputs matching base_stems")

        q = F.silu(self.base_norm(acc + self.base_bias))

        if extra_inputs is not None and len(self.residual_stems) > 0:
            for name, stem in self.residual_stems.items():
                x_m = extra_inputs.get(name)
                if x_m is not None:
                    q = q + stem(x_m)

        if self.visual_cross_attn is not None and visual_tokens is not None:
            q = self.visual_cross_attn(q, visual_tokens, visual_mask=visual_mask)

        return q


# ---------------------------------------------------------------------------
# Tier 2 — Universal Clock-Aware Mini-JEPA Dynamics & WorldCore
# ---------------------------------------------------------------------------


class UniversalJEPADynamics(nn.Module):
    """Clock-aware game-agnostic Mini-JEPA latent dynamics predictor.

    Predicts ``h_{t+1} = h_t + rho_g * Delta_JEPA(h_t, e_act; FiLM(z_phys))`` using canonical
    action latent ``e_act ∈ R^{action_embed_dim}`` (32d).
    """

    def __init__(
        self,
        d_model: int = 128,
        action_embed_dim: int = CANONICAL_ACTION_DIM,
        phys_dim: int = 32,
        dyn_hidden: int = 160,
        clock_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(clock_ratio)) or float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.d_model = int(d_model)
        self.action_embed_dim = int(action_embed_dim)
        self.phys_dim = int(phys_dim)
        self.dyn_hidden = int(dyn_hidden)
        self.clock_ratio = float(clock_ratio)

        self.dyn_fc1 = _layer_init(nn.Linear(self.d_model + self.action_embed_dim, self.dyn_hidden))
        self.dyn_ln1 = nn.LayerNorm(self.dyn_hidden)
        self.dyn_film = FiLMModulator(self.phys_dim, self.dyn_hidden)
        self.dyn_fc2 = _layer_init(nn.Linear(self.dyn_hidden, self.dyn_hidden))
        self.dyn_ln2 = nn.LayerNorm(self.dyn_hidden)
        self.dyn_out = _layer_init(nn.Linear(self.dyn_hidden, self.d_model), std=0.01)

    def predict_next(
        self,
        z: torch.Tensor,
        e_act: torch.Tensor,
        z_phys: torch.Tensor | None = None,
        *,
        clock_ratio: float | None = None,
    ) -> torch.Tensor:
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        h = F.silu(self.dyn_ln1(self.dyn_fc1(torch.cat([z, e_act], dim=-1))))
        h = self.dyn_film(h, z_phys)
        h = F.silu(self.dyn_ln2(self.dyn_fc2(h)))
        delta = self.dyn_out(h)
        if rho == 1.0:
            return z + delta
        return z + rho * delta


class WorldCore(nn.Module):
    """Universal Clock-Aware Game-Agnostic Recurrent World Model Core (Tier 2).

    Owns all game-agnostic relational and temporal representations:
      - ``cross_attn_layers`` (2x ``MaskedCrossAttentionBlock``) + DeepSets ``fusion`` -> ``h_t``
      - ``phys_mingru`` (``z_phys``) and ``social_mingru`` (``z_team``, ``z_opp``) over
        ``[h_t, dh_t, e_act]`` (width ``2 * d_model + action_embed_dim = 288``)
      - Optional ``macro_mingru`` (``z_macro``), ``vq_radio``, and ``macro_radio``
      - Optional training-only ``jepa_dyn`` (``UniversalJEPADynamics``; stripped at deployment)
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        attn_dim: int = 64,
        num_attn_layers: int = 2,
        ffn_dim: int = 192,
        phys_dim: int = 32,
        team_dim: int = 24,
        opp_dim: int = 24,
        action_embed_dim: int = CANONICAL_ACTION_DIM,
        dyn_hidden: int = 160,
        *,
        multiscale_mingru: bool = False,
        strip_jepa_dyn: bool = False,
        use_vq_radio: bool = False,
        use_macro_mingru: bool = False,
        macro_dim: int = MACRO_MINGRU_DIM,
        use_macro_radio: bool = False,
        clock_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(clock_ratio)) or float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.attn_dim = int(attn_dim)
        self.num_attn_layers = int(num_attn_layers)
        self.ffn_dim = int(ffn_dim)
        self.phys_dim = int(phys_dim)
        self.team_dim = int(team_dim)
        self.opp_dim = int(opp_dim)
        self.social_dim = self.team_dim + self.opp_dim
        self.action_embed_dim = int(action_embed_dim)
        self.dyn_hidden = int(dyn_hidden)
        self.multiscale_mingru = bool(multiscale_mingru)
        self.strip_jepa_dyn = bool(strip_jepa_dyn)
        self.use_vq_radio = bool(use_vq_radio)
        self.use_macro_mingru = bool(use_macro_mingru)
        self.macro_dim = int(macro_dim)
        self.use_macro_radio = bool(use_macro_radio)
        self.clock_ratio = float(clock_ratio)

        # 1. Permutation-invariant Masked Entity Cross-Attention + DeepSets Fusion.
        self.cross_attn_layers = nn.ModuleList(
            [
                MaskedCrossAttentionBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    attn_dim=self.attn_dim,
                    ffn_dim=self.ffn_dim,
                )
                for _ in range(self.num_attn_layers)
            ]
        )
        self.fusion = nn.Sequential(
            _layer_init(nn.Linear(3 * self.d_model, self.d_model)),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        # 2. Factorized clock-aware MinGRU temporal contexts over [h_t, dh_t, e_act].
        self.ctx_in_dim = 2 * self.d_model + self.action_embed_dim
        if self.multiscale_mingru:
            self.phys_mingru = MinGRUCell(
                self.ctx_in_dim,
                self.phys_dim,
                gate_bias_range=(-1.0, -4.0),
                clock_ratio=self.clock_ratio,
            )
            self.social_mingru = MinGRUCell(
                self.ctx_in_dim,
                self.social_dim,
                gate_bias_range=(-1.0, -4.0),
                gate_bias_blocks=(self.team_dim, self.opp_dim),
                clock_ratio=self.clock_ratio,
            )
        else:
            self.phys_mingru = MinGRUCell(
                self.ctx_in_dim,
                self.phys_dim,
                clock_ratio=self.clock_ratio,
            )
            self.social_mingru = MinGRUCell(
                self.ctx_in_dim,
                self.social_dim,
                clock_ratio=self.clock_ratio,
            )

        # 3. Optional slow-timescale macro memory & squad communication channels.
        self.macro_mingru: BoundedMacroMinGRUCell | None = (
            BoundedMacroMinGRUCell(
                in_dim=self.d_model,
                hidden_dim=self.macro_dim,
                clock_ratio=self.clock_ratio,
            )
            if self.use_macro_mingru
            else None
        )
        self.vq_radio: SemanticallyAnchoredVQRadio | None = (
            SemanticallyAnchoredVQRadio(
                d_model=self.d_model,
                team_dim=self.team_dim,
                out_dim=self.team_dim,
            )
            if self.use_vq_radio
            else None
        )
        macro_tx_in = self.d_model + (self.macro_dim if self.use_macro_mingru else 0)
        self.macro_radio: MacroVQRadio | None = (
            MacroVQRadio(in_dim=macro_tx_in) if self.use_macro_radio else None
        )

        # 4. Universal training-only Mini-JEPA dynamics predictor (0 deployed params when stripped).
        self.jepa_dyn: UniversalJEPADynamics | None = (
            None
            if self.strip_jepa_dyn
            else UniversalJEPADynamics(
                d_model=self.d_model,
                action_embed_dim=self.action_embed_dim,
                phys_dim=self.phys_dim,
                dyn_hidden=self.dyn_hidden,
                clock_ratio=self.clock_ratio,
            )
        )

    def set_clock_ratio(self, clock_ratio: float) -> None:
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.clock_ratio = rho
        self.phys_mingru.clock_ratio = rho
        self.social_mingru.clock_ratio = rho
        if self.macro_mingru is not None:
            self.macro_mingru.clock_ratio = rho
        if self.jepa_dyn is not None:
            self.jepa_dyn.clock_ratio = rho

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def fuse_entities(
        self,
        q: torch.Tensor,
        ent: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend self query ``q (B, D)`` over discrete entity tokens ``ent (B, M, D)`` + DeepSets."""
        mask_bool_3d = token_mask.bool().unsqueeze(-1)  # (B, M, 1)
        mask_f_3d = mask_bool_3d.to(ent.dtype)  # (B, M, 1)

        for layer in self.cross_attn_layers:
            q = layer(q, ent, mask_bool_3d, mask_f_3d)

        tok_count = mask_f_3d.sum(dim=1)  # (B, 1)
        mean_pool = (ent * mask_f_3d).sum(dim=1) / tok_count.clamp_min(1.0)

        neg_val = -1e4 if ent.dtype == torch.float16 else -1e9
        max_raw = ent.masked_fill(~mask_bool_3d, neg_val).max(dim=1).values
        has_any = tok_count > 0.0
        max_pool = torch.where(has_any, max_raw, torch.zeros_like(max_raw))

        return self.fusion(torch.cat([q, mean_pool, max_pool], dim=-1))

    def step_temporal(
        self,
        h_t: torch.Tensor,
        prev_h: torch.Tensor,
        has_prev: torch.Tensor,
        e_act: torch.Tensor,
        h_phys: torch.Tensor,
        h_social: torch.Tensor,
        *,
        clock_ratio: float | None = None,
        voice_film: VoiceFiLMParams | None = None,
        use_voice_film: bool = False,
        radio_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance ``phys_mingru`` and ``social_mingru`` by 1 tick with clock ratio ``rho_g``."""
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        has_prev_f = has_prev.to(h_t.dtype).unsqueeze(-1)
        dh = (h_t - prev_h) * has_prev_f
        if rho != 1.0:
            dh = dh / rho
        if voice_film is not None and use_voice_film:
            h_dh = torch.cat([h_t, dh], dim=-1)
            ctx_in = torch.cat([h_dh, e_act], dim=-1)
            # Voice-FiLM social_in is scoped strictly to the 2*d_model [h_t, dh_t] slice.
            social_h_dh = _apply_cached_film(h_dh, voice_film.social_in_scale, voice_film.social_in_shift)
            social_in = torch.cat([social_h_dh, e_act], dim=-1)
        else:
            ctx_in = torch.cat([h_t, dh, e_act], dim=-1)
            social_in = ctx_in

        z_phys, next_h_phys = self.phys_mingru.step(ctx_in, h_phys, clock_ratio=rho)
        z_social, next_h_social = self.social_mingru.step(social_in, h_social, clock_ratio=rho)
        if voice_film is not None and use_voice_film:
            z_social = _apply_cached_film(z_social, voice_film.social_out_scale, voice_film.social_out_shift)

        z_team = z_social[..., : self.team_dim]
        z_opp = z_social[..., self.team_dim :]
        if radio_vec is not None:
            z_team = z_team + radio_vec
        return z_phys, z_team, z_opp, next_h_phys, next_h_social

    def unroll_temporal(
        self,
        h_seq: torch.Tensor,
        e_act_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        h_phys_init: torch.Tensor,
        h_social_init: torch.Tensor,
        prev_h_init: torch.Tensor,
        has_prev_init: torch.Tensor,
        *,
        clock_ratio: float | None = None,
        voice_film: VoiceFiLMParams | None = None,
        use_voice_film: bool = False,
        radio_vec_seq: torch.Tensor | None = None,
        restore_h_phys: torch.Tensor | None = None,
        restore_h_social: torch.Tensor | None = None,
        restore_prev_h: torch.Tensor | None = None,
        restore_has_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact O(log T) parallel scan unroll for ``phys_mingru`` and ``social_mingru``."""
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        done_b = done_prev_seq.bool()
        keep = (~done_b).to(h_seq.dtype).unsqueeze(-1)
        prev_h_seq = torch.cat([prev_h_init.unsqueeze(0), h_seq[:-1].detach()], dim=0)
        step0_keep = has_prev_init.to(h_seq.dtype).unsqueeze(-1) * keep[0]
        keep_dh = torch.cat([step0_keep.unsqueeze(0), keep[1:]], dim=0)
        if restore_has_prev is not None:
            rst_m = done_b & restore_has_prev.bool()
            if restore_prev_h is not None:
                prev_h_seq = torch.where(rst_m.unsqueeze(-1), restore_prev_h.to(h_seq.dtype), prev_h_seq)
            keep_dh = torch.where(rst_m.unsqueeze(-1), torch.ones_like(keep_dh), keep_dh)
        dh_seq = (h_seq - prev_h_seq) * keep_dh
        if rho != 1.0:
            dh_seq = dh_seq / rho
        e_act_masked = e_act_seq * keep_dh
        if voice_film is not None and use_voice_film:
            h_dh_seq = torch.cat([h_seq, dh_seq], dim=-1)
            ctx_in = torch.cat([h_dh_seq, e_act_masked], dim=-1)
            social_h_dh = _apply_cached_film(h_dh_seq, voice_film.social_in_scale, voice_film.social_in_shift)
            social_in = torch.cat([social_h_dh, e_act_masked], dim=-1)
        else:
            ctx_in = torch.cat([h_seq, dh_seq, e_act_masked], dim=-1)
            social_in = ctx_in

        z_phys_seq, h_phys_last = self.phys_mingru.unroll(
            ctx_in, done_prev_seq, h_phys_init, reset_h_seq=restore_h_phys, clock_ratio=rho
        )
        z_social_seq, h_social_last = self.social_mingru.unroll(
            social_in, done_prev_seq, h_social_init, reset_h_seq=restore_h_social, clock_ratio=rho
        )
        if voice_film is not None and use_voice_film:
            z_social_seq = _apply_cached_film(z_social_seq, voice_film.social_out_scale, voice_film.social_out_shift)
        z_team_seq = z_social_seq[..., : self.team_dim]
        z_opp_seq = z_social_seq[..., self.team_dim :]
        if radio_vec_seq is not None:
            z_team_seq = z_team_seq + radio_vec_seq
        return z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last

    def step_macro(
        self,
        h_t: torch.Tensor,
        h_macro_prev: torch.Tensor | None,
        *,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.use_macro_mingru or self.macro_mingru is None:
            return None, None
        h_prev = (
            h_macro_prev
            if h_macro_prev is not None
            else h_t.new_zeros((h_t.shape[0], self.macro_dim))
        )
        return self.macro_mingru.step(h_t, h_prev, clock_ratio=clock_ratio)

    def unroll_macro(
        self,
        h_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        h_macro_init: torch.Tensor | None,
        *,
        restore_h_macro: torch.Tensor | None = None,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.use_macro_mingru or self.macro_mingru is None:
            return None, None
        h_init = (
            h_macro_init
            if h_macro_init is not None
            else h_seq.new_zeros((h_seq.shape[1], self.macro_dim))
        )
        if restore_h_macro is None:
            return self.macro_mingru.unroll(h_seq, done_prev_seq, h_init, clock_ratio=clock_ratio)
        cell = self.macro_mingru
        t_len = h_seq.shape[0]
        in_dtype = h_seq.dtype
        u_gate_all, cand_all = cell.proj(h_seq).chunk(2, dim=-1)
        g_all = cell._bounded_gate(u_gate_all, clock_ratio=clock_ratio)
        u_all = cand_all.float()
        keep = (~done_prev_seq.bool()).to(torch.float32).unsqueeze(-1)

        a = (1.0 - g_all) * keep
        b = g_all * u_all + (1.0 - g_all) * (1.0 - keep) * restore_h_macro.float()
        b0 = a[0] * h_init.float() + b[0]
        if t_len == 1:
            return cell.norm(b0.to(in_dtype)).unsqueeze(0), b0
        b = torch.cat([b0.unsqueeze(0), b[1:]], dim=0)

        step = 1
        while step < t_len:
            b = torch.cat([b[:step], a[step:] * b[:-step] + b[step:]], dim=0)
            if (step << 1) < t_len:
                a = torch.cat([a[:step], a[step:] * a[:-step]], dim=0)
            step <<= 1
        return cell.norm(b.to(in_dtype)), b[-1]

    def predict_next(
        self,
        z: torch.Tensor,
        e_act: torch.Tensor,
        z_phys: torch.Tensor | None = None,
        *,
        clock_ratio: float | None = None,
    ) -> torch.Tensor:
        if self.strip_jepa_dyn or self.jepa_dyn is None:
            raise RuntimeError("WorldCore JEPA dynamics predictor was export-stripped (strip_jepa_dyn=True)")
        return self.jepa_dyn.predict_next(z, e_act, z_phys=z_phys, clock_ratio=clock_ratio)

    def config_dict(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "attn_dim": self.attn_dim,
            "num_attn_layers": self.num_attn_layers,
            "ffn_dim": self.ffn_dim,
            "phys_dim": self.phys_dim,
            "team_dim": self.team_dim,
            "opp_dim": self.opp_dim,
            "action_embed_dim": self.action_embed_dim,
            "dyn_hidden": self.dyn_hidden,
            "multiscale_mingru": self.multiscale_mingru,
            "strip_jepa_dyn": self.strip_jepa_dyn,
            "use_vq_radio": self.use_vq_radio,
            "use_macro_mingru": self.use_macro_mingru,
            "macro_dim": self.macro_dim,
            "use_macro_radio": self.use_macro_radio,
            "clock_ratio": self.clock_ratio,
        }


# ---------------------------------------------------------------------------
# Slice CT-5 — Multi-Game GameAdapterSpec & Shared WorldCore Binding
# ---------------------------------------------------------------------------


@dataclass
class GameState:
    """Recurrent hidden state for any game bound to a shared ``WorldCore``."""

    h_phys: torch.Tensor
    h_social: torch.Tensor
    prev_h: torch.Tensor
    prev_act: torch.Tensor
    has_prev: torch.Tensor
    h_macro: torch.Tensor | None = None

    def detach(self) -> "GameState":
        return GameState(
            h_phys=self.h_phys.detach(),
            h_social=self.h_social.detach(),
            prev_h=self.prev_h.detach(),
            prev_act=self.prev_act.detach(),
            has_prev=self.has_prev.detach(),
            h_macro=self.h_macro.detach() if self.h_macro is not None else None,
        )

    def reset_where(self, done_mask: torch.Tensor) -> "GameState":
        m = done_mask.to(device=self.h_phys.device, dtype=torch.bool)
        m2 = m.unsqueeze(-1)
        return GameState(
            h_phys=torch.where(m2, torch.zeros_like(self.h_phys), self.h_phys),
            h_social=torch.where(m2, torch.zeros_like(self.h_social), self.h_social),
            prev_h=torch.where(m2, torch.zeros_like(self.prev_h), self.prev_h),
            prev_act=torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act),
            has_prev=torch.where(m, torch.zeros_like(self.has_prev), self.has_prev),
            h_macro=(
                torch.where(m2, torch.zeros_like(self.h_macro), self.h_macro)
                if self.h_macro is not None
                else None
            ),
        )


@dataclass
class GameAdapterSpec:
    """Declarative, serializable per-game Tier-1 & Tier-3 adapter specification (Slice CT-5).

    Binds game-specific sensory stems, action encoder, continuous clock ratio
    ``rho_g = dt_g / 0.05s``, policy heads (discrete, continuous, or hybrid),
    optional spatial auxiliary head, and optional training-only critic onto one
    shared ``WorldCore``.
    """

    game_id: str
    clock_ratio: float = 1.0
    obs_specs: dict[str, int] = field(default_factory=lambda: {"proprio": 16})
    entity_dim: int = 16
    action_dim: int = 14
    action_heads: dict[str, int] = field(default_factory=lambda: {"action": 14})
    action_space_type: str = "discrete"  # "discrete", "continuous", or "hybrid"
    continuous_heads: tuple[str, ...] = ()
    spatial_aux_dim: int = 0
    critic_obs_dim: int = 0
    critic_hidden_dim: int = 192
    critic_num_rew_comps: int = 1
    use_macro_context: bool = False
    adapter_kind: str = "generic"  # "generic" or "tactiswarm"
    extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.game_id = str(self.game_id).strip()
        if not self.game_id:
            raise ValueError("GameAdapterSpec.game_id must be a non-empty string")
        self.clock_ratio = float(self.clock_ratio)
        if not math.isfinite(self.clock_ratio) or self.clock_ratio <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {self.clock_ratio}")
        self.obs_specs = {str(k): int(v) for k, v in dict(self.obs_specs).items()}
        if not self.obs_specs or any(v <= 0 for v in self.obs_specs.values()):
            raise ValueError(f"obs_specs must map non-empty keys to positive dims, got {self.obs_specs}")
        self.entity_dim = int(self.entity_dim)
        if self.entity_dim <= 0:
            raise ValueError(f"entity_dim must be > 0, got {self.entity_dim}")
        self.action_dim = int(self.action_dim)
        if self.action_dim <= 0:
            raise ValueError(f"action_dim must be > 0, got {self.action_dim}")
        self.action_heads = {str(k): int(v) for k, v in dict(self.action_heads).items()}
        if not self.action_heads or any(v <= 0 for v in self.action_heads.values()):
            raise ValueError(f"action_heads must map non-empty keys to positive dims, got {self.action_heads}")
        self.action_space_type = str(self.action_space_type)
        if self.action_space_type not in ("discrete", "continuous", "hybrid"):
            raise ValueError(
                f"action_space_type must be 'discrete', 'continuous', or 'hybrid', got {self.action_space_type!r}"
            )
        self.continuous_heads = tuple(str(h) for h in self.continuous_heads)
        for h in self.continuous_heads:
            if h not in self.action_heads:
                raise ValueError(f"continuous_heads entry {h!r} not in action_heads={list(self.action_heads)}")
        if self.action_space_type == "continuous" and not self.continuous_heads:
            self.continuous_heads = tuple(self.action_heads.keys())
        elif self.action_space_type == "discrete" and self.continuous_heads:
            raise ValueError("action_space_type='discrete' cannot specify continuous_heads")
        self.adapter_kind = str(self.adapter_kind)
        if self.adapter_kind not in ("generic", "tactiswarm"):
            raise ValueError(f"adapter_kind must be 'generic' or 'tactiswarm', got {self.adapter_kind!r}")
        head_sum = sum(self.action_heads.values())
        tactiswarm_proj_sum = head_sum
        if self.adapter_kind == "tactiswarm" and self.action_dim == 21:
            if self.action_heads.get("aim", 7) == 11:
                tactiswarm_proj_sum = tactiswarm_proj_sum - 11 + 7
            if self.action_heads.get("stance", 5) in (7, 8):
                tactiswarm_proj_sum = tactiswarm_proj_sum - int(self.action_heads["stance"]) + 5
            if "callout" in self.action_heads:
                tactiswarm_proj_sum = tactiswarm_proj_sum - int(self.action_heads["callout"])
        is_tactiswarm_projected = (
            self.adapter_kind == "tactiswarm"
            and self.action_dim == 21
            and tactiswarm_proj_sum == self.action_dim
        )
        if head_sum != self.action_dim and not is_tactiswarm_projected:
            raise ValueError(
                f"Sum of action_heads dims ({head_sum}) must match action_dim ({self.action_dim})"
            )
        self.spatial_aux_dim = int(self.spatial_aux_dim)
        if self.spatial_aux_dim < 0:
            raise ValueError(f"spatial_aux_dim must be >= 0, got {self.spatial_aux_dim}")
        self.critic_obs_dim = int(self.critic_obs_dim)
        if self.critic_obs_dim < 0:
            raise ValueError(f"critic_obs_dim must be >= 0, got {self.critic_obs_dim}")
        self.critic_hidden_dim = int(self.critic_hidden_dim)
        self.critic_num_rew_comps = int(self.critic_num_rew_comps)
        self.use_macro_context = bool(self.use_macro_context)
        self.extra_config = dict(self.extra_config)

    def is_continuous_head(self, head_name: str) -> bool:
        return head_name in self.continuous_heads

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "clock_ratio": self.clock_ratio,
            "obs_specs": dict(self.obs_specs),
            "entity_dim": self.entity_dim,
            "action_dim": self.action_dim,
            "action_heads": dict(self.action_heads),
            "action_space_type": self.action_space_type,
            "continuous_heads": list(self.continuous_heads),
            "spatial_aux_dim": self.spatial_aux_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "critic_hidden_dim": self.critic_hidden_dim,
            "critic_num_rew_comps": self.critic_num_rew_comps,
            "use_macro_context": self.use_macro_context,
            "adapter_kind": self.adapter_kind,
            "extra_config": dict(self.extra_config),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GameAdapterSpec":
        return cls(
            game_id=str(data["game_id"]),
            clock_ratio=float(data.get("clock_ratio", 1.0)),
            obs_specs=dict(data["obs_specs"]),
            entity_dim=int(data.get("entity_dim", 16)),
            action_dim=int(data["action_dim"]),
            action_heads=dict(data["action_heads"]),
            action_space_type=str(data.get("action_space_type", "discrete")),
            continuous_heads=tuple(data.get("continuous_heads", ())),
            spatial_aux_dim=int(data.get("spatial_aux_dim", 0)),
            critic_obs_dim=int(data.get("critic_obs_dim", 0)),
            critic_hidden_dim=int(data.get("critic_hidden_dim", 192)),
            critic_num_rew_comps=int(data.get("critic_num_rew_comps", 1)),
            use_macro_context=bool(data.get("use_macro_context", False)),
            adapter_kind=str(data.get("adapter_kind", "generic")),
            extra_config=dict(data.get("extra_config", {})),
        )


class GamePolicyHead(nn.Module):
    """Per-game Tier-3 policy adapter supporting discrete, continuous, or hybrid action heads."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        action_heads: Mapping[str, int],
        *,
        continuous_heads: Sequence[str] = (),
        detach_z_phys: bool = True,
        action_dim: int | None = None,
        adapter_kind: str = "generic",
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.action_heads = {str(k): int(v) for k, v in action_heads.items()}
        self.continuous_heads = tuple(str(h) for h in continuous_heads)
        self.detach_z_phys = bool(detach_z_phys)
        self.action_dim = int(sum(self.action_heads.values()) if action_dim is None else action_dim)
        self.adapter_kind = str(adapter_kind)

        self.trunk = nn.Sequential(
            _layer_init(nn.Linear(self.in_dim, self.d_model)),
            nn.SiLU(),
        )
        self.heads = nn.ModuleDict(
            {
                name: _layer_init(nn.Linear(self.d_model, dim), std=0.01)
                for name, dim in self.action_heads.items()
            }
        )
        self.log_stds = nn.ParameterDict(
            {
                name: nn.Parameter(torch.full((self.action_heads[name],), -0.5))
                for name in self.continuous_heads
            }
        )

    def forward(
        self,
        h_t: torch.Tensor,
        z_phys: torch.Tensor,
        z_team: torch.Tensor,
        z_opp: torch.Tensor,
        *,
        z_macro: torch.Tensor | None = None,
        extra_context: Sequence[torch.Tensor] | None = None,
        feat_residual: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zp = z_phys.detach() if self.detach_z_phys else z_phys
        parts: list[torch.Tensor] = [h_t, zp, z_team, z_opp]
        if z_macro is not None:
            parts.append(z_macro)
        if extra_context:
            parts.extend(extra_context)
        feat = self.trunk(torch.cat(parts, dim=-1))
        if feat_residual is not None:
            feat = feat + feat_residual.to(dtype=feat.dtype)
        out: dict[str, torch.Tensor] = {}
        for name, head in self.heads.items():
            raw = head(feat)
            if name in self.log_stds:
                out[f"{name}_mean"] = raw
                log_std = self.log_stds[name].clamp(-4.0, 2.0)
                out[f"{name}_log_std"] = log_std.expand_as(raw)
            else:
                out[f"{name}_logits"] = raw
        return out

    def sample_actions(
        self,
        policy_out: Mapping[str, torch.Tensor],
        *,
        deterministic: bool = False,
        action_masks: Mapping[str, torch.Tensor] | None = None,
        self_obs: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Sample (or take argmax/mean) actions and encode the concatenated ``action_vec``."""
        actions: dict[str, torch.Tensor] = {}
        vec_parts: list[torch.Tensor] = []
        total_lp: torch.Tensor | None = None
        for name, dim in self.action_heads.items():
            if name in self.log_stds:
                mean = policy_out[f"{name}_mean"]
                log_std = policy_out[f"{name}_log_std"]
                std = log_std.exp()
                dist = torch.distributions.Normal(mean.float(), std.float())
                act = mean if deterministic else dist.rsample()
                lp = dist.log_prob(act.float()).sum(dim=-1)
                actions[name] = act
                vec_parts.append(act.to(mean.dtype))
            else:
                logits = policy_out[f"{name}_logits"]
                h_mask = (
                    action_masks[name]
                    if (action_masks is not None and name in action_masks and action_masks[name] is not None)
                    else None
                )
                if self.adapter_kind == "tactiswarm" and name == "callout":
                    from src.model import (
                        TactiSwarmAgent,
                        _apply_resolved_callout_mask,
                        _resolve_callout_mask,
                    )

                    cm = _resolve_callout_mask(logits, h_mask, self_obs)
                    c_logits = _apply_resolved_callout_mask(logits, cm)
                    dist = torch.distributions.Categorical(logits=c_logits.float())
                    act = c_logits.argmax(dim=-1) if deterministic else dist.sample()
                    lp, _ = TactiSwarmAgent.callout_log_prob_and_entropy(logits, act, callout_mask=cm)
                else:
                    if h_mask is not None:
                        m = h_mask.bool()
                        logits = logits.masked_fill(~m, -1e4)
                    dist = torch.distributions.Categorical(logits=logits.float())
                    act = logits.argmax(dim=-1) if deterministic else dist.sample()
                    lp = dist.log_prob(act)
                actions[name] = act
                if (
                    self.adapter_kind == "tactiswarm"
                    and self.action_dim == 21
                    and name == "aim"
                    and dim == 11
                ):
                    from src.model import _get_aim_bary_table

                    vec_parts.append(
                        F.embedding(
                            act.long().clamp(0, 10),
                            _get_aim_bary_table(act.device, logits.dtype),
                        )
                    )
                elif (
                    self.adapter_kind == "tactiswarm"
                    and self.action_dim == 21
                    and name == "stance"
                    and dim in (7, 8)
                ):
                    s_l = act.long()
                    if dim == 8:
                        s_l = torch.where(s_l == 7, torch.ones_like(s_l), s_l)
                    s_legacy = (s_l >= 0) & (s_l < 5)
                    vec_parts.append(
                        F.one_hot(s_l.clamp(0, 4), num_classes=5).to(logits.dtype)
                        * s_legacy.unsqueeze(-1).to(logits.dtype)
                    )
                elif (
                    self.adapter_kind == "tactiswarm"
                    and self.action_dim == 21
                    and name == "callout"
                ):
                    pass
                else:
                    vec_parts.append(F.one_hot(act, num_classes=dim).to(logits.dtype))
            total_lp = lp if total_lp is None else (total_lp + lp)
        assert total_lp is not None
        action_vec = torch.cat(vec_parts, dim=-1)
        return actions, action_vec, total_lp


class GameCritic(nn.Module):
    """Training-only per-game value adapter (stripped for deployed inference)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 192,
        num_rew_comps: int = 1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_rew_comps = int(num_rew_comps)
        self.net = nn.Sequential(
            _layer_init(nn.Linear(self.in_dim, self.hidden_dim)),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _layer_init(nn.Linear(self.hidden_dim, self.hidden_dim)),
            nn.SiLU(),
            _layer_init(nn.Linear(self.hidden_dim, self.num_rew_comps), std=1.0),
        )

    def forward(
        self,
        h_t: torch.Tensor,
        z_phys: torch.Tensor,
        z_team: torch.Tensor,
        z_opp: torch.Tensor,
        global_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = [h_t, z_phys, z_team, z_opp]
        if global_obs is not None:
            parts.append(global_obs)
        out = self.net(torch.cat(parts, dim=-1))
        if self.num_rew_comps == 1:
            return out.squeeze(-1)
        return out


class GameAdapter(nn.Module):
    """Bound per-game Tier-1 (stems, entity_encoder, action_encoder) & Tier-3 (policy, aux, critic)."""

    def __init__(
        self,
        spec: GameAdapterSpec,
        world_core: WorldCore,
        *,
        include_critic: bool = True,
    ) -> None:
        super().__init__()
        self.spec = spec
        d_model = world_core.d_model

        base_stems: dict[str, nn.Module] = {}
        if spec.adapter_kind == "tactiswarm":
            for k, dim in spec.obs_specs.items():
                if k == "ray":
                    base_stems[k] = RayBaseStem(
                        dim,
                        d_model=d_model,
                        use_structured_rays=bool(spec.extra_config.get("use_structured_rays", False)),
                        num_rays=int(spec.extra_config.get("num_rays", 24)),
                    )
                elif k == "nav":
                    base_stems[k] = NavBaseStem(dim, d_model=d_model)
                else:
                    base_stems[k] = _layer_init(nn.Linear(dim, d_model, bias=False))
        else:
            for k, dim in spec.obs_specs.items():
                base_stems[k] = _layer_init(nn.Linear(dim, d_model, bias=False))

        use_vis = bool(spec.extra_config.get("use_visual_cross_attn", False))
        self.stems = ModularStemBank(
            base_stems,
            d_model=d_model,
            use_visual_cross_attn=use_vis,
            num_heads=world_core.num_heads,
            attn_dim=world_core.attn_dim,
        )
        self.pixel_stem: nn.Module | None = None
        if spec.adapter_kind == "tactiswarm" and bool(spec.extra_config.get("use_pixel_stem", False)):
            from src.modalities import NanoPatchPixelStem

            self.pixel_stem = NanoPatchPixelStem(d_model=d_model)
        if spec.adapter_kind == "tactiswarm" and bool(spec.extra_config.get("use_audio_stem", False)):
            from src.modalities import AudioEnvelopeStem

            self.stems.register_residual_stem(
                "audio",
                AudioEnvelopeStem(
                    audio_dim=int(spec.extra_config.get("audio_dim", 32)),
                    d_model=d_model,
                    num_ears=int(spec.extra_config.get("audio_ears", 2)),
                ),
                apply_norm=False,
            )
        self.use_unit_bearing_enc = bool(
            spec.adapter_kind == "tactiswarm"
            and spec.extra_config.get("use_unit_bearing_enc", False)
        )
        if self.use_unit_bearing_enc and int(spec.entity_dim) < 10:
            raise ValueError(
                f"use_unit_bearing_enc requires entity_dim >= 10, got {spec.entity_dim}"
            )
        entity_in_dim = spec.entity_dim + (UNIT_BEARING_DIM if self.use_unit_bearing_enc else 0)
        self.entity_encoder = nn.Sequential(
            _layer_init(nn.Linear(entity_in_dim, d_model)),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.action_encoder = ActionEncoder(
            spec.action_dim,
            action_embed_dim=world_core.action_embed_dim,
            use_norm=bool(spec.extra_config.get("action_encoder_norm", True)),
        )

        use_macro = bool(spec.use_macro_context and world_core.use_macro_mingru)
        extra_actor_dim = int(spec.extra_config.get("extra_actor_dim", 0))
        policy_in_dim = (
            d_model
            + world_core.phys_dim
            + world_core.social_dim
            + (world_core.macro_dim if use_macro else 0)
            + extra_actor_dim
        )
        detach_z_phys = (
            bool(spec.extra_config.get("use_jepa", True)) if spec.adapter_kind == "tactiswarm" else True
        )
        self.policy_head = GamePolicyHead(
            policy_in_dim,
            d_model,
            spec.action_heads,
            continuous_heads=spec.continuous_heads,
            detach_z_phys=detach_z_phys,
            action_dim=spec.action_dim,
            adapter_kind=spec.adapter_kind,
        )

        self.num_callout_acts = int(
            spec.extra_config.get("num_callout_acts", spec.action_heads.get("callout", 20))
        )
        self.call_kind_emb: nn.Embedding | None = None
        if spec.adapter_kind == "tactiswarm" and bool(spec.extra_config.get("use_callout_head", False)):
            self.call_kind_emb = nn.Embedding(self.num_callout_acts, d_model)
            nn.init.zeros_(self.call_kind_emb.weight)

        self.macro_manager: nn.Module | None = None
        if spec.adapter_kind == "tactiswarm" and bool(spec.extra_config.get("use_macro_manager", False)):
            from src.macro import MACRO_RADIO_DIM, MacroManager

            mgr_in_dim = (
                d_model
                + (world_core.macro_dim if world_core.use_macro_mingru else 0)
                + (MACRO_RADIO_DIM if world_core.use_macro_radio else 0)
            )
            self.macro_manager = MacroManager(in_dim=mgr_in_dim)

        self.voice_film_attn: FiLMModulator | None = None
        self.voice_film_social_in: FiLMModulator | None = None
        self.voice_film_social_out: FiLMModulator | None = None
        self.voice_film_actor: FiLMModulator | None = None
        if spec.adapter_kind == "tactiswarm" and bool(spec.extra_config.get("use_voice_film", False)):
            tactic_dim = int(spec.extra_config.get("tactic_dim", 64))
            self.voice_film_attn = FiLMModulator(tactic_dim, d_model, bias=False)
            self.voice_film_social_in = FiLMModulator(tactic_dim, 2 * d_model, bias=False)
            self.voice_film_social_out = FiLMModulator(tactic_dim, world_core.social_dim, bias=False)
            self.voice_film_actor = FiLMModulator(tactic_dim, d_model, bias=False)

        self.spatial_aux_head: nn.Module | None = None
        if spec.spatial_aux_dim > 0:
            aux_in = d_model + world_core.opp_dim
            self.spatial_aux_head = nn.Sequential(
                _layer_init(nn.Linear(aux_in, 96)),
                nn.SiLU(),
                _layer_init(nn.Linear(96, spec.spatial_aux_dim), std=0.1),
            )

        self.critic: GameCritic | None = None
        if include_critic:
            critic_in = d_model + world_core.phys_dim + world_core.social_dim + spec.critic_obs_dim
            self.critic = GameCritic(
                critic_in,
                hidden_dim=spec.critic_hidden_dim,
                num_rew_comps=spec.critic_num_rew_comps,
            )

        # Preserve deployed horizon pyramid bottleneck & Slice 3 counterfactual planner weights.
        self.horizon_pyramid_bottleneck: nn.Module | None = None
        self.macro_cf_planner: nn.Module | None = None
        if spec.adapter_kind == "tactiswarm":
            ec = spec.extra_config
            use_pyr = bool(ec.get("use_horizon_pyramid", False))
            use_cf = bool(ec.get("use_macro_counterfactual", False))
            if use_pyr or use_cf:
                from src.horizon_pyramid import (
                    CF_LATENT_DIM,
                    CF_Q_BINS,
                    CF_Q_VMAX,
                    CF_Q_VMIN,
                    CF_ROLLOUT_STEPS,
                    CounterfactualMacroPlanner,
                    HorizonPyramidBottleneck,
                    PYRAMID_LATENT_DIM,
                )

                pyr_dim = int(ec.get("pyramid_dim", PYRAMID_LATENT_DIM))
                if use_pyr:
                    pyr_in_dim = (
                        d_model
                        + world_core.opp_dim
                        + world_core.team_dim
                        + (world_core.macro_dim if world_core.use_macro_mingru else 0)
                    )
                    self.horizon_pyramid_bottleneck = HorizonPyramidBottleneck(
                        in_dim=pyr_in_dim,
                        d_model=d_model,
                        pyramid_dim=pyr_dim,
                    )
                if use_cf:
                    cf_in_dim = (
                        d_model
                        + world_core.opp_dim
                        + world_core.team_dim
                        + (world_core.macro_dim if world_core.use_macro_mingru else 0)
                        + (pyr_dim if use_pyr else 0)
                    )
                    self.macro_cf_planner = CounterfactualMacroPlanner(
                        in_dim=cf_in_dim,
                        planner_dim=int(ec.get("cf_planner_dim", CF_LATENT_DIM)),
                        num_options=8,
                        q_bins=int(ec.get("cf_q_bins", CF_Q_BINS)),
                        q_vmin=float(ec.get("cf_q_vmin", CF_Q_VMIN)),
                        q_vmax=float(ec.get("cf_q_vmax", CF_Q_VMAX)),
                        rollout_steps=int(ec.get("cf_rollout_steps", CF_ROLLOUT_STEPS)),
                        use_to_macro=bool(ec.get("use_macro_manager", False)),
                    )

    def encode_obs(
        self,
        obs: Mapping[str, torch.Tensor],
        world_core: WorldCore,
        *,
        extra_stems: Mapping[str, torch.Tensor] | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        drop_base_stems: Sequence[str] | Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        base_inputs: dict[str, torch.Tensor] = {}
        for k in self.spec.obs_specs:
            if k in obs and obs[k] is not None:
                base_inputs[k] = obs[k]
            elif k == "proprio" and "self_obs" in obs and obs["self_obs"] is not None:
                base_inputs[k] = obs["self_obs"]
            elif k == "ray" and "ray_obs" in obs and obs["ray_obs"] is not None:
                base_inputs[k] = obs["ray_obs"]
            elif k == "nav" and "nav_obs" in obs and obs["nav_obs"] is not None:
                base_inputs[k] = obs["nav_obs"]
            elif k == "rule" and "rule_card" in obs and obs["rule_card"] is not None:
                base_inputs[k] = obs["rule_card"]
        if "proprio" in base_inputs and "proprio" in self.spec.obs_specs:
            prop = base_inputs["proprio"]
            exp_dim = int(self.spec.obs_specs["proprio"])
            in_dim = int(prop.shape[-1])
            if in_dim > exp_dim:
                base_inputs["proprio"] = prop[..., :exp_dim]
            elif in_dim < exp_dim:
                base_inputs["proprio"] = F.pad(prop, (0, exp_dim - in_dim))

        q = self.stems(
            base_inputs,
            extra_inputs=extra_stems,
            visual_tokens=visual_tokens,
            visual_mask=visual_mask,
            drop_base_stems=drop_base_stems,
        )
        tokens = obs.get("tokens")
        token_mask = obs.get("token_mask")
        if tokens is None or token_mask is None:
            # Handle games with zero discrete entities cleanly via 1 masked dummy slot.
            bsz = q.shape[0]
            ent = q.new_zeros((bsz, 1, world_core.d_model))
            tmask = torch.zeros((bsz, 1), dtype=torch.bool, device=q.device)
        else:
            exp_tok_dim = int(self.spec.entity_dim)
            in_tok_dim = int(tokens.shape[-1])
            if in_tok_dim > exp_tok_dim:
                tokens = tokens[..., :exp_tok_dim]
            elif in_tok_dim < exp_tok_dim:
                tokens = F.pad(tokens, (0, exp_tok_dim - in_tok_dim))
            tok_in = (
                augment_tokens_with_unit_bearing(tokens, token_mask)
                if self.use_unit_bearing_enc
                else tokens
            )
            ent = self.entity_encoder(tok_in)
            if self.call_kind_emb is not None and tokens.shape[-1] > 12:
                is_call = (
                    token_mask.bool()
                    & (tokens[..., 5] > 0.5)
                    & (tokens[..., 11] > 0.25)
                    & (tokens[..., 11] < 0.75)
                )
                scale = float(max(1, self.num_callout_acts - 1))
                kind_idx = (tokens[..., 12] * scale).round().clamp(0.0, scale).long()
                emb = self.call_kind_emb(kind_idx).to(dtype=ent.dtype)
                ent = ent + emb * is_call.unsqueeze(-1).to(dtype=ent.dtype)
            tmask = token_mask
        return world_core.fuse_entities(q, ent, tmask)


class MultiGameWorldModel(nn.Module):
    """Single shared ``WorldCore`` bound to N distinct per-game ``GameAdapter`` modules (Slice CT-5).

    Supports distinct observation dimensions, discrete/continuous/hybrid action spaces,
    and per-game clock ratios ``rho_g = dt_g / 0.05s`` (passed per call without mutating
    ``world_core.clock_ratio``, so interleaved multi-game steps are safe and deterministic).
    """

    def __init__(
        self,
        world_core: WorldCore,
        specs: Sequence[GameAdapterSpec] = (),
        *,
        include_critics: bool = True,
    ) -> None:
        super().__init__()
        self.world_core = world_core
        self.adapters = nn.ModuleDict()
        self.adapter_specs: dict[str, GameAdapterSpec] = {}
        for sp in specs:
            self.register_game(sp, include_critic=include_critics)

    @property
    def game_ids(self) -> tuple[str, ...]:
        return tuple(self.adapter_specs.keys())

    def register_game(
        self,
        spec: GameAdapterSpec,
        *,
        include_critic: bool = True,
        overwrite: bool = False,
    ) -> GameAdapter:
        if spec.game_id in self.adapters and not overwrite:
            raise ValueError(f"Game adapter {spec.game_id!r} is already registered")
        ref_param = next(self.world_core.parameters(), None)
        adapter = GameAdapter(spec, self.world_core, include_critic=include_critic)
        if ref_param is not None:
            adapter = adapter.to(device=ref_param.device, dtype=ref_param.dtype)
        self.adapters[spec.game_id] = adapter
        self.adapter_specs[spec.game_id] = spec
        return adapter

    def get_adapter(self, game_id: str) -> GameAdapter:
        if game_id not in self.adapters:
            raise KeyError(f"Unknown game_id {game_id!r}; registered={list(self.adapters.keys())}")
        adapter = self.adapters[game_id]
        assert isinstance(adapter, GameAdapter)
        return adapter

    @classmethod
    def from_tactiswarm_agent(
        cls,
        agent: Any,
        *,
        game_id: str = "tactiswarm",
        share_world_core: bool = True,
        include_critic: bool = True,
    ) -> "MultiGameWorldModel":
        """Create a ``MultiGameWorldModel`` initialized from a ``TactiSwarmAgent(use_world_core=True)``."""
        if not bool(getattr(agent, "use_world_core", False)) or getattr(agent, "world_core", None) is None:
            raise ValueError(
                "MultiGameWorldModel.from_tactiswarm_agent requires TactiSwarmAgent(use_world_core=True)"
            )
        wc_src: WorldCore = agent.world_core
        if share_world_core:
            wc = wc_src
        else:
            wc = WorldCore(**wc_src.config_dict()).to(
                device=next(wc_src.parameters()).device,
                dtype=next(wc_src.parameters()).dtype,
            )
            wc.load_state_dict(wc_src.state_dict(), strict=True)

        model = cls(wc)
        model.bind_tactiswarm_agent(
            agent,
            game_id=game_id,
            share_world_core=share_world_core,
            include_critic=include_critic,
        )
        return model

    def bind_tactiswarm_agent(
        self,
        agent: Any,
        *,
        game_id: str = "tactiswarm",
        share_world_core: bool = True,
        include_critic: bool = True,
        overwrite: bool = False,
    ) -> GameAdapter:
        """Bind a ``TactiSwarmAgent(use_world_core=True)`` onto this model's shared ``WorldCore``.

        Note: if the source agent enables ``use_macro_manager`` or ``use_macro_radio``, the
        generic ``MultiGameWorldModel.step`` / ``unroll_sequence`` path pads those TactiSwarm-only
        ``extra_actor_dim`` inputs with zeros; run the standalone ``TactiSwarmAgent`` (sharing
        ``self.world_core``) when active macro-manager or macro-radio buses are required.
        """
        if not bool(getattr(agent, "use_world_core", False)) or getattr(agent, "world_core", None) is None:
            raise ValueError(
                "bind_tactiswarm_agent requires TactiSwarmAgent(use_world_core=True)"
            )
        if bool(getattr(agent, "use_local_geo_skip", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_local_geo_skip=True) because generic GamePolicyHead "
                "cannot carry local_geo_skip weights without silent weight drop"
            )
        if bool(getattr(agent, "use_dir_move_head", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_dir_move_head=True) because generic GamePolicyHead "
                "cannot carry dir_move_head weights without silent weight drop"
            )
        if bool(getattr(agent, "use_proprio_slip", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_proprio_slip=True) because generic GamePolicyHead "
                "cannot carry proprio_slip_skip weights without silent weight drop"
            )
        if bool(getattr(agent, "revisit_local_ring", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(revisit_local_ring=True) because generic GamePolicyHead "
                "cannot carry revisit_mem weights without silent weight drop"
            )
        if bool(getattr(agent, "spatial_mem_local_ring", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(spatial_mem_local_ring=True) because generic GamePolicyHead "
                "cannot carry spatial_mem weights without silent weight drop"
            )
        if bool(getattr(agent, "use_revisit_mem", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_revisit_mem=True) because generic GamePolicyHead "
                "cannot carry revisit_mem weights without silent weight drop"
            )
        if bool(getattr(agent, "use_armed_ego_compass", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_armed_ego_compass=True) because generic GamePolicyHead "
                "cannot carry armed_compass_proj weights without silent weight drop"
            )
        if bool(getattr(agent, "use_armed_site_canon", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_armed_site_canon=True) because generic GamePolicyHead "
                "does not implement post-plant [armed, other] slot canonicalization"
            )
        if bool(getattr(agent, "use_armed_site_mask", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_armed_site_mask=True) because generic GamePolicyHead "
                "does not implement post-plant self_encoder site-slot masking"
            )
        if bool(getattr(agent, "use_grid_prop", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_grid_prop=True) because generic GamePolicyHead "
                "cannot carry grid_prop weights without silent weight drop"
            )
        if bool(getattr(agent, "use_static_map_obs", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_static_map_obs=True) because generic GamePolicyHead "
                "cannot carry static_map_encoder weights without silent weight drop"
            )
        if bool(getattr(agent, "use_match_brief", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_match_brief=True) because generic GamePolicyHead "
                "cannot carry match_brief_mlp weights without silent weight drop"
            )
        if bool(getattr(agent, "nav_split_tile_flags", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(nav_split_tile_flags=True) because generic GamePolicyHead "
                "cannot carry nav_door_proj weights without silent weight drop"
            )
        if bool(getattr(agent, "use_slam_obs", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_slam_obs=True) because generic GamePolicyHead "
                "cannot carry slam_encoder weights without silent weight drop"
            )
        if bool(getattr(agent, "use_spatial_mem", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_spatial_mem=True) because generic GamePolicyHead "
                "cannot carry spatial_mem weights without silent weight drop"
            )
        if bool(getattr(agent, "armed_relative_nav", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(armed_relative_nav=True) because generic GameAdapter "
                "cannot carry armed_nav_proj weights without silent weight drop"
            )
        if bool(getattr(agent, "use_dynamic_map_planner", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_dynamic_map_planner=True) because generic GamePolicyHead "
                "cannot carry dynamic_map_planner weights without silent weight drop"
            )
        if bool(getattr(agent, "use_aim_comp_move", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_aim_comp_move=True) because generic GamePolicyHead "
                "cannot carry aim_comp_move_proj weights without silent weight drop"
            )
        if bool(getattr(agent, "use_vq_radio", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_vq_radio=True) because GameState, step(), and "
                "unroll_sequence() do not wire VQ-radio bus state or radio_vec inputs"
            )
        # Note: use_pixel_stem is intentionally allowed here so WorldReplayBank can replay
        # pre-encoded latched vis_tokens straight into adapter.stems.visual_cross_attn.
        # macro_cf_planner weights also round-trip without running in generic step/unroll
        # because CounterfactualMacroPlanner only biases MacroManager on SMDP trigger ticks.
        # call_listener_head is training-only auxiliary supervision and is not carried here.
        if bool(getattr(agent, "use_spatial_wm", False)) and not bool(getattr(agent, "strip_jepa_dyn", False)):
            raise NotImplementedError(
                "MultiGameWorldModel.bind_tactiswarm_agent does not support "
                "TactiSwarmAgent(use_spatial_wm=True, strip_jepa_dyn=False) because generic "
                "GameAdapter cannot carry spatial_wm weights without silent weight drop"
            )
        if bool(getattr(agent, "use_macro_manager", False)) or bool(getattr(agent, "use_macro_radio", False)):
            extra_actor_dim = (16 if bool(getattr(agent, "use_macro_manager", False)) else 0) + (
                16 if bool(getattr(agent, "use_macro_radio", False)) else 0
            )
        else:
            extra_actor_dim = 0

        obs_specs: dict[str, int] = {
            "proprio": int(agent.self_obs_dim),
            "ray": int(agent.num_rays) * int(agent.ray_feat_dim),
        }
        if bool(agent.use_nav_obs):
            obs_specs["nav"] = int(agent.nav_obs_dim)
        obs_specs["rule"] = int(agent.rule_card_dim)

        num_ghosts = int(getattr(agent, "num_ghosts", 0))
        strip_belief_ghost = bool(getattr(agent, "strip_belief_ghost", False))
        use_callout_head = bool(getattr(agent, "use_callout_head", False)) and getattr(agent, "callout_head", None) is not None
        action_heads: dict[str, int] = {
            "move": int(agent.move_head.out_features),
            "aim": int(agent.aim_head.out_features),
            "stance": int(agent.stance_head.out_features),
        }
        if use_callout_head:
            action_heads["callout"] = int(agent.callout_head.out_features)
        spec = GameAdapterSpec(
            game_id=game_id,
            clock_ratio=float(agent.clock_ratio),
            obs_specs=obs_specs,
            entity_dim=int(agent.token_dim),
            action_dim=int(agent.action_encoder.in_dim),
            action_heads=action_heads,
            action_space_type="discrete",
            spatial_aux_dim=num_ghosts * 3 if (num_ghosts > 0 and not strip_belief_ghost) else 0,
            critic_obs_dim=0,
            use_macro_context=bool(agent.use_macro_mingru),
            adapter_kind="tactiswarm",
            extra_config={
                "self_obs_dim": int(agent.self_obs_dim),
                "num_rays": int(agent.num_rays),
                "ray_feat_dim": int(agent.ray_feat_dim),
                "token_dim": int(agent.token_dim),
                "rule_card_dim": int(agent.rule_card_dim),
                "use_nav_obs": bool(agent.use_nav_obs),
                "nav_obs_dim": int(agent.nav_obs_dim),
                "num_ghosts": num_ghosts,
                "strip_belief_ghost": strip_belief_ghost,
                "use_jepa": bool(agent.use_jepa),
                "use_voice_film": bool(getattr(agent, "use_voice_film", False)),
                "tactic_dim": int(getattr(agent, "tactic_dim", 64)),
                "use_stance_mask": bool(agent.use_stance_mask),
                "use_move_mask": bool(getattr(agent, "use_move_mask", False)),
                "use_macro_manager": bool(getattr(agent, "use_macro_manager", False)),
                "use_visual_cross_attn": bool(agent.use_visual_cross_attn),
                "use_pixel_stem": bool(getattr(agent, "use_pixel_stem", False)),
                "visual_refresh_stride": int(getattr(agent, "visual_refresh_stride", 1)),
                "use_audio_stem": bool(getattr(agent, "use_audio_stem", False)),
                "audio_dim": int(getattr(agent, "audio_dim", 32)),
                "audio_ears": int(getattr(agent, "audio_ears", 2)),
                "ego_move_frame": bool(getattr(agent, "ego_move_frame", False)),
                "use_local_geo_skip": bool(getattr(agent, "use_local_geo_skip", False)),
                "use_dir_move_head": bool(getattr(agent, "use_dir_move_head", False)),
                "use_proprio_slip": bool(getattr(agent, "use_proprio_slip", False)),
                "use_revisit_mem": bool(getattr(agent, "use_revisit_mem", False)),
                "revisit_local_ring": bool(getattr(agent, "revisit_local_ring", False)),
                "spatial_mem_local_ring": bool(getattr(agent, "spatial_mem_local_ring", False)),
                "use_armed_ego_compass": bool(getattr(agent, "use_armed_ego_compass", False)),
                "use_armed_site_canon": bool(getattr(agent, "use_armed_site_canon", False)),
                "use_armed_site_mask": bool(getattr(agent, "use_armed_site_mask", False)),
                "use_grid_prop": bool(getattr(agent, "use_grid_prop", False)),
                "use_unit_bearing_enc": bool(getattr(agent, "use_unit_bearing_enc", False)),
                "use_structured_rays": bool(getattr(agent, "use_structured_rays", False)),
                "num_aim_deltas": int(getattr(agent, "num_aim_deltas", int(agent.aim_head.out_features))),
                "num_stance_acts": int(getattr(agent, "num_stance_acts", int(agent.stance_head.out_features))),
                "use_callout_head": use_callout_head,
                "num_callout_acts": int(getattr(agent, "num_callout_acts", 20)),
                "comms_trained": bool(getattr(agent, "comms_trained", False)),
                "action_encoder_norm": bool(getattr(agent, "action_encoder_norm", True)),
                "extra_actor_dim": extra_actor_dim,
                "use_horizon_pyramid": bool(getattr(agent, "use_horizon_pyramid", False)),
                "pyramid_dim": int(getattr(agent, "pyramid_dim", 32)),
                "pyramid_grid_size": int(getattr(agent, "pyramid_grid_size", 8)),
                "strip_pyramid_decoders": True,
                "use_macro_counterfactual": bool(getattr(agent, "use_macro_counterfactual", False)),
                "cf_planner_dim": int(getattr(agent, "cf_planner_dim", 32)),
                "cf_rollout_steps": int(getattr(agent, "cf_rollout_steps", 3)),
                "cf_q_bins": int(getattr(agent, "cf_q_bins", 15)),
                "cf_q_vmin": float(getattr(agent, "cf_q_vmin", -3.0)),
                "cf_q_vmax": float(getattr(agent, "cf_q_vmax", 3.0)),
                "strip_cf_decoders": True,
            },
        )
        adapter = self.register_game(spec, include_critic=include_critic, overwrite=overwrite)
        with torch.no_grad():
            # Copy TactiSwarm Tier-1 stems, entity_encoder, action_encoder.
            adapter.stems.load_state_dict(agent.stems.state_dict(), strict=True)
            if adapter.pixel_stem is not None and getattr(agent, "pixel_stem", None) is not None:
                adapter.pixel_stem.load_state_dict(agent.pixel_stem.state_dict(), strict=True)
            adapter.entity_encoder.load_state_dict(agent.entity_encoder.state_dict(), strict=True)
            adapter.action_encoder.load_state_dict(agent.action_encoder.state_dict(), strict=True)
            # Copy TactiSwarm Tier-3 actor trunk & factored heads.
            adapter.policy_head.trunk.load_state_dict(agent.actor_trunk.state_dict(), strict=True)
            adapter.policy_head.heads["move"].load_state_dict(agent.move_head.state_dict(), strict=True)
            adapter.policy_head.heads["aim"].load_state_dict(agent.aim_head.state_dict(), strict=True)
            adapter.policy_head.heads["stance"].load_state_dict(agent.stance_head.state_dict(), strict=True)
            if use_callout_head and "callout" in adapter.policy_head.heads:
                adapter.policy_head.heads["callout"].load_state_dict(agent.callout_head.state_dict(), strict=True)
            if (
                use_callout_head
                and adapter.call_kind_emb is not None
                and getattr(agent, "call_kind_emb", None) is not None
            ):
                adapter.call_kind_emb.load_state_dict(agent.call_kind_emb.state_dict(), strict=True)
            if adapter.macro_manager is not None and getattr(agent, "macro_manager", None) is not None:
                adapter.macro_manager.load_state_dict(agent.macro_manager.state_dict(), strict=True)
            for vf_attr in (
                "voice_film_attn",
                "voice_film_social_in",
                "voice_film_social_out",
                "voice_film_actor",
            ):
                dst_vf = getattr(adapter, vf_attr, None)
                src_vf = getattr(agent, vf_attr, None)
                if dst_vf is not None and src_vf is not None:
                    dst_vf.load_state_dict(src_vf.state_dict(), strict=True)
            if adapter.spatial_aux_head is not None and getattr(agent, "jepa", None) is not None:
                if getattr(agent.jepa, "belief_ghost_head", None) is not None:
                    adapter.spatial_aux_head.load_state_dict(
                        agent.jepa.belief_ghost_head.state_dict(), strict=True
                    )
            if (
                adapter.horizon_pyramid_bottleneck is not None
                and getattr(agent, "horizon_pyramid_bottleneck", None) is not None
            ):
                adapter.horizon_pyramid_bottleneck.load_state_dict(
                    agent.horizon_pyramid_bottleneck.state_dict(), strict=True
                )
            if (
                adapter.macro_cf_planner is not None
                and getattr(agent, "macro_cf_planner", None) is not None
            ):
                adapter.macro_cf_planner.load_state_dict(
                    agent.macro_cf_planner.state_dict(), strict=True
                )
        if share_world_core and hasattr(agent, "bind_world_core"):
            agent.bind_world_core(self.world_core)
        return adapter

    def sync_to_tactiswarm_agent(
        self,
        agent: Any,
        *,
        game_id: str = "tactiswarm",
    ) -> None:
        """Copy shared ``WorldCore`` and ``game_id`` adapter weights back into a ``TactiSwarmAgent``."""
        if not bool(getattr(agent, "use_world_core", False)) or getattr(agent, "world_core", None) is None:
            raise ValueError("sync_to_tactiswarm_agent requires TactiSwarmAgent(use_world_core=True)")
        adapter = self.get_adapter(game_id)
        if adapter.spec.adapter_kind != "tactiswarm":
            raise ValueError(f"Adapter {game_id!r} has adapter_kind={adapter.spec.adapter_kind!r}, expected 'tactiswarm'")
        with torch.no_grad():
            if agent.world_core is not self.world_core:
                agent.world_core.load_state_dict(self.world_core.state_dict(), strict=True)
            agent.stems.load_state_dict(adapter.stems.state_dict(), strict=True)
            if adapter.pixel_stem is not None and getattr(agent, "pixel_stem", None) is not None:
                agent.pixel_stem.load_state_dict(adapter.pixel_stem.state_dict(), strict=True)
            agent.entity_encoder.load_state_dict(adapter.entity_encoder.state_dict(), strict=True)
            agent.action_encoder.load_state_dict(adapter.action_encoder.state_dict(), strict=True)
            agent.actor_trunk.load_state_dict(adapter.policy_head.trunk.state_dict(), strict=True)
            agent.move_head.load_state_dict(adapter.policy_head.heads["move"].state_dict(), strict=True)
            agent.aim_head.load_state_dict(adapter.policy_head.heads["aim"].state_dict(), strict=True)
            agent.stance_head.load_state_dict(adapter.policy_head.heads["stance"].state_dict(), strict=True)
            if (
                bool(getattr(agent, "use_callout_head", False))
                and getattr(agent, "callout_head", None) is not None
                and "callout" in adapter.policy_head.heads
            ):
                agent.callout_head.load_state_dict(adapter.policy_head.heads["callout"].state_dict(), strict=True)
            if (
                bool(getattr(agent, "use_callout_head", False))
                and adapter.call_kind_emb is not None
                and getattr(agent, "call_kind_emb", None) is not None
            ):
                agent.call_kind_emb.load_state_dict(adapter.call_kind_emb.state_dict(), strict=True)
            if adapter.macro_manager is not None and getattr(agent, "macro_manager", None) is not None:
                agent.macro_manager.load_state_dict(adapter.macro_manager.state_dict(), strict=True)
            for vf_attr in (
                "voice_film_attn",
                "voice_film_social_in",
                "voice_film_social_out",
                "voice_film_actor",
            ):
                src_vf = getattr(adapter, vf_attr, None)
                dst_vf = getattr(agent, vf_attr, None)
                if src_vf is not None and dst_vf is not None:
                    dst_vf.load_state_dict(src_vf.state_dict(), strict=True)
            if adapter.spatial_aux_head is not None and getattr(agent.jepa, "belief_ghost_head", None) is not None:
                agent.jepa.belief_ghost_head.load_state_dict(
                    adapter.spatial_aux_head.state_dict(), strict=True
                )
            if (
                adapter.horizon_pyramid_bottleneck is not None
                and getattr(agent, "horizon_pyramid_bottleneck", None) is not None
            ):
                agent.horizon_pyramid_bottleneck.load_state_dict(
                    adapter.horizon_pyramid_bottleneck.state_dict(), strict=True
                )
            if (
                adapter.macro_cf_planner is not None
                and getattr(agent, "macro_cf_planner", None) is not None
            ):
                agent.macro_cf_planner.load_state_dict(
                    adapter.macro_cf_planner.state_dict(), strict=True
                )

    def build_tactiswarm_agent(
        self,
        game_id: str = "tactiswarm",
        *,
        share_world_core: bool = False,
    ) -> Any:
        """Instantiate a ``TactiSwarmAgent(use_world_core=True)`` backed by ``game_id``'s adapter & ``WorldCore``."""
        from src.model import TactiSwarmAgent

        adapter = self.get_adapter(game_id)
        if adapter.spec.adapter_kind != "tactiswarm":
            raise ValueError(f"Adapter {game_id!r} is not a TactiSwarm adapter")
        ec = adapter.spec.extra_config
        wc = self.world_core
        ref_param = next(wc.parameters(), None)
        agent = TactiSwarmAgent(
            self_obs_dim=int(ec.get("self_obs_dim", adapter.spec.obs_specs["proprio"])),
            num_rays=int(ec.get("num_rays", 24)),
            ray_feat_dim=int(ec.get("ray_feat_dim", 2)),
            token_dim=int(ec.get("token_dim", adapter.spec.entity_dim)),
            rule_card_dim=int(ec.get("rule_card_dim", adapter.spec.obs_specs.get("rule", 16))),
            d_model=wc.d_model,
            num_heads=wc.num_heads,
            attn_dim=wc.attn_dim,
            num_attn_layers=wc.num_attn_layers,
            ffn_dim=wc.ffn_dim,
            phys_dim=wc.phys_dim,
            team_dim=wc.team_dim,
            opp_dim=wc.opp_dim,
            dyn_hidden=wc.dyn_hidden,
            num_ghosts=int(ec.get("num_ghosts", 3)),
            strip_belief_ghost=bool(ec.get("strip_belief_ghost", False)),
            use_jepa=bool(ec.get("use_jepa", True)),
            use_voice_film=bool(ec.get("use_voice_film", False)),
            tactic_dim=int(ec.get("tactic_dim", 64)),
            use_vq_radio=wc.use_vq_radio,
            use_stance_mask=bool(ec.get("use_stance_mask", False)),
            use_move_mask=bool(ec.get("use_move_mask", False)),
            multiscale_mingru=wc.multiscale_mingru,
            use_nav_obs=bool(ec.get("use_nav_obs", "nav" in adapter.spec.obs_specs)),
            nav_obs_dim=int(ec.get("nav_obs_dim", adapter.spec.obs_specs.get("nav", 26))),
            strip_jepa_dyn=wc.strip_jepa_dyn,
            use_macro_mingru=wc.use_macro_mingru,
            macro_dim=wc.macro_dim,
            use_macro_manager=bool(ec.get("use_macro_manager", False)),
            use_macro_radio=wc.use_macro_radio,
            use_world_core=True,
            action_embed_dim=wc.action_embed_dim,
            action_encoder_norm=bool(ec.get("action_encoder_norm", True)),
            clock_ratio=adapter.spec.clock_ratio,
            use_visual_cross_attn=bool(ec.get("use_visual_cross_attn", False)),
            use_pixel_stem=bool(ec.get("use_pixel_stem", False)),
            visual_refresh_stride=int(ec.get("visual_refresh_stride", 1)),
            use_audio_stem=bool(ec.get("use_audio_stem", False)),
            audio_dim=int(ec.get("audio_dim", 32)),
            audio_ears=int(ec.get("audio_ears", 2)),
            ego_move_frame=bool(ec.get("ego_move_frame", False)),
            use_local_geo_skip=bool(ec.get("use_local_geo_skip", False)),
            use_dir_move_head=bool(ec.get("use_dir_move_head", False)),
            use_proprio_slip=bool(ec.get("use_proprio_slip", False)),
            use_revisit_mem=bool(ec.get("use_revisit_mem", False)),
            revisit_local_ring=bool(ec.get("revisit_local_ring", False)),
            spatial_mem_local_ring=bool(ec.get("spatial_mem_local_ring", False)),
            use_armed_ego_compass=bool(ec.get("use_armed_ego_compass", False)),
            use_armed_site_canon=bool(ec.get("use_armed_site_canon", False)),
            use_armed_site_mask=bool(ec.get("use_armed_site_mask", False)),
            use_grid_prop=bool(ec.get("use_grid_prop", False)),
            use_unit_bearing_enc=bool(ec.get("use_unit_bearing_enc", False)),
            use_structured_rays=bool(ec.get("use_structured_rays", False)),
            num_aim_deltas=int(ec.get("num_aim_deltas", adapter.spec.action_heads.get("aim", 7))),
            num_stance_acts=int(ec.get("num_stance_acts", adapter.spec.action_heads.get("stance", 5))),
            use_callout_head=bool(ec.get("use_callout_head", "callout" in adapter.spec.action_heads)),
            num_callout_acts=int(ec.get("num_callout_acts", adapter.spec.action_heads.get("callout", 20))),
            comms_trained=bool(ec.get("comms_trained", False)),
            use_horizon_pyramid=bool(ec.get("use_horizon_pyramid", False)),
            pyramid_dim=int(ec.get("pyramid_dim", 32)),
            pyramid_grid_size=int(ec.get("pyramid_grid_size", 8)),
            strip_pyramid_decoders=bool(ec.get("strip_pyramid_decoders", True)),
            use_macro_counterfactual=bool(ec.get("use_macro_counterfactual", False)),
            cf_planner_dim=int(ec.get("cf_planner_dim", 32)),
            cf_rollout_steps=int(ec.get("cf_rollout_steps", 3)),
            cf_q_bins=int(ec.get("cf_q_bins", 15)),
            cf_q_vmin=float(ec.get("cf_q_vmin", -3.0)),
            cf_q_vmax=float(ec.get("cf_q_vmax", 3.0)),
            strip_cf_decoders=bool(ec.get("strip_cf_decoders", True)),
        )
        if ref_param is not None:
            agent = agent.to(device=ref_param.device, dtype=ref_param.dtype)
        if share_world_core:
            agent.bind_world_core(self.world_core)
        self.sync_to_tactiswarm_agent(agent, game_id=game_id)
        return agent

    def init_state(
        self,
        game_id: str,
        batch_size: int,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> GameState:
        adapter = self.get_adapter(game_id)
        if device is None:
            p = next(self.world_core.parameters(), None)
            dev = p.device if p is not None else torch.device("cpu")
        else:
            dev = torch.device(device)
        wc = self.world_core
        h_macro = (
            torch.zeros((batch_size, wc.macro_dim), device=dev, dtype=dtype)
            if wc.use_macro_mingru
            else None
        )
        return GameState(
            h_phys=torch.zeros((batch_size, wc.phys_dim), device=dev, dtype=dtype),
            h_social=torch.zeros((batch_size, wc.social_dim), device=dev, dtype=dtype),
            prev_h=torch.zeros((batch_size, wc.d_model), device=dev, dtype=dtype),
            prev_act=torch.zeros((batch_size, adapter.spec.action_dim), device=dev, dtype=dtype),
            has_prev=torch.zeros((batch_size,), device=dev, dtype=torch.bool),
            h_macro=h_macro,
        )

    def encode_obs(
        self,
        game_id: str,
        obs: Mapping[str, torch.Tensor],
        **kwargs: Any,
    ) -> torch.Tensor:
        adapter = self.get_adapter(game_id)
        return adapter.encode_obs(obs, self.world_core, **kwargs)

    def step(
        self,
        game_id: str,
        obs: Mapping[str, torch.Tensor],
        state: GameState | None = None,
        *,
        deterministic: bool = False,
        action_masks: Mapping[str, torch.Tensor] | None = None,
        global_obs: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Execute one tick for ``game_id`` using its own ``clock_ratio = rho_g``."""
        adapter = self.get_adapter(game_id)
        rho = adapter.spec.clock_ratio
        h_t = adapter.encode_obs(obs, self.world_core)
        bsz = h_t.shape[0]
        if state is None:
            state = self.init_state(game_id, bsz, device=h_t.device, dtype=h_t.dtype)

        e_act_prev = adapter.action_encoder(state.prev_act, keep_mask=state.has_prev)
        z_phys, z_team, z_opp, next_h_phys, next_h_social = self.world_core.step_temporal(
            h_t,
            state.prev_h,
            state.has_prev,
            e_act_prev,
            state.h_phys,
            state.h_social,
            clock_ratio=rho,
        )
        z_social = torch.cat([z_team, z_opp], dim=-1)

        z_macro: torch.Tensor | None = None
        next_h_macro: torch.Tensor | None = None
        if self.world_core.use_macro_mingru:
            z_macro, next_h_macro = self.world_core.step_macro(h_t, state.h_macro, clock_ratio=rho)

        pol_macro = z_macro if adapter.spec.use_macro_context else None
        fc_res: torch.Tensor | None = None
        if adapter.horizon_pyramid_bottleneck is not None:
            fc_zm = z_macro if self.world_core.use_macro_mingru else None
            fc_sum = adapter.horizon_pyramid_bottleneck(h_t, z_opp, z_team, fc_zm)["summary"]
            fc_res = adapter.horizon_pyramid_bottleneck.actor_residual(fc_sum)
        extra_actor_dim = int(adapter.spec.extra_config.get("extra_actor_dim", 0))
        extra_ctx = [h_t.new_zeros((bsz, extra_actor_dim))] if extra_actor_dim > 0 else None
        policy_out = adapter.policy_head(
            h_t,
            z_phys,
            z_team,
            z_opp,
            z_macro=pol_macro,
            extra_context=extra_ctx,
            feat_residual=fc_res,
        )
        actions, action_vec, log_prob = adapter.policy_head.sample_actions(
            policy_out,
            deterministic=deterministic,
            action_masks=action_masks,
            self_obs=obs.get("proprio", obs.get("self_obs")),
        )

        spatial_aux: torch.Tensor | None = None
        if adapter.spatial_aux_head is not None:
            spatial_aux = adapter.spatial_aux_head(torch.cat([h_t, z_opp], dim=-1))

        value: torch.Tensor | None = None
        if adapter.critic is not None:
            g_obs = global_obs
            if g_obs is None and adapter.spec.critic_obs_dim > 0:
                g_obs = obs.get("global_obs")
                if g_obs is None:
                    g_obs = h_t.new_zeros((bsz, adapter.spec.critic_obs_dim))
            value = adapter.critic(h_t, z_phys, z_team, z_opp, global_obs=g_obs)

        next_state = GameState(
            h_phys=next_h_phys,
            h_social=next_h_social,
            prev_h=h_t.detach(),
            prev_act=action_vec.detach(),
            has_prev=torch.ones((bsz,), device=h_t.device, dtype=torch.bool),
            h_macro=next_h_macro,
        )
        return {
            "h_t": h_t,
            "z_phys": z_phys,
            "z_team": z_team,
            "z_opp": z_opp,
            "z_social": z_social,
            "z_macro": z_macro,
            "policy_out": policy_out,
            "actions": actions,
            "action_vec": action_vec,
            "log_prob": log_prob,
            "spatial_aux": spatial_aux,
            "value": value,
            "state": next_state,
        }

    def unroll_sequence(
        self,
        game_id: str,
        obs_seq: Mapping[str, torch.Tensor],
        prev_act_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        state_init: GameState | None = None,
        *,
        global_obs_seq: torch.Tensor | None = None,
        extra_stems_flat: Mapping[str, torch.Tensor] | None = None,
        visual_tokens_flat: torch.Tensor | None = None,
        visual_mask_flat: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Exact O(log T) parallel scan unroll for ``game_id`` over ``(T, B, ...)`` sequences.

        ``extra_stems_flat`` / ``visual_tokens_flat`` / ``visual_mask_flat`` are already flattened to
        ``(T*B, ...)`` and go straight to the adapter's stems (the residual audio stem and the visual
        cross-attention of a bound CT-4 TactiSwarm agent); replay consolidation uses them.
        """
        adapter = self.get_adapter(game_id)
        rho = adapter.spec.clock_ratio
        t_len, bsz = int(done_prev_seq.shape[0]), int(done_prev_seq.shape[1])
        tb = t_len * bsz

        flat_obs: dict[str, torch.Tensor] = {}
        for k, v in obs_seq.items():
            if v is not None:
                flat_obs[k] = v.reshape(tb, *v.shape[2:])
        h_flat = adapter.encode_obs(
            flat_obs,
            self.world_core,
            extra_stems=extra_stems_flat,
            visual_tokens=visual_tokens_flat,
            visual_mask=visual_mask_flat,
        )
        h_seq = h_flat.view(t_len, bsz, self.world_core.d_model)

        if state_init is None:
            state_init = self.init_state(game_id, bsz, device=h_seq.device, dtype=h_seq.dtype)

        e_act_prev_seq = adapter.action_encoder(prev_act_seq)
        z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last = self.world_core.unroll_temporal(
            h_seq,
            e_act_prev_seq,
            done_prev_seq,
            state_init.h_phys,
            state_init.h_social,
            state_init.prev_h,
            state_init.has_prev,
            clock_ratio=rho,
        )
        z_social_seq = torch.cat([z_team_seq, z_opp_seq], dim=-1)

        z_macro_seq: torch.Tensor | None = None
        h_macro_last: torch.Tensor | None = None
        if self.world_core.use_macro_mingru:
            z_macro_seq, h_macro_last = self.world_core.unroll_macro(
                h_seq, done_prev_seq, state_init.h_macro, clock_ratio=rho
            )

        pol_macro = z_macro_seq if adapter.spec.use_macro_context else None
        fc_res_seq: torch.Tensor | None = None
        if adapter.horizon_pyramid_bottleneck is not None:
            fc_zm_seq = z_macro_seq if self.world_core.use_macro_mingru else None
            fc_sum_seq = adapter.horizon_pyramid_bottleneck(h_seq, z_opp_seq, z_team_seq, fc_zm_seq)["summary"]
            fc_res_seq = adapter.horizon_pyramid_bottleneck.actor_residual(fc_sum_seq)
        extra_actor_dim = int(adapter.spec.extra_config.get("extra_actor_dim", 0))
        extra_ctx = [h_seq.new_zeros((t_len, bsz, extra_actor_dim))] if extra_actor_dim > 0 else None
        policy_out = adapter.policy_head(
            h_seq,
            z_phys_seq,
            z_team_seq,
            z_opp_seq,
            z_macro=pol_macro,
            extra_context=extra_ctx,
            feat_residual=fc_res_seq,
        )

        spatial_aux_seq: torch.Tensor | None = None
        if adapter.spatial_aux_head is not None:
            spatial_aux_seq = adapter.spatial_aux_head(torch.cat([h_seq, z_opp_seq], dim=-1))

        value_seq: torch.Tensor | None = None
        if adapter.critic is not None:
            g_seq = global_obs_seq
            if g_seq is None and adapter.spec.critic_obs_dim > 0:
                g_seq = obs_seq.get("global_obs")
                if g_seq is None:
                    g_seq = h_seq.new_zeros((t_len, bsz, adapter.spec.critic_obs_dim))
            value_seq = adapter.critic(h_seq, z_phys_seq, z_team_seq, z_opp_seq, global_obs=g_seq)

        return {
            "h_seq": h_seq,
            "z_phys_seq": z_phys_seq,
            "z_team_seq": z_team_seq,
            "z_opp_seq": z_opp_seq,
            "z_social_seq": z_social_seq,
            "z_macro_seq": z_macro_seq,
            "policy_out": policy_out,
            "spatial_aux_seq": spatial_aux_seq,
            "value_seq": value_seq,
            "h_phys_last": h_phys_last,
            "h_social_last": h_social_last,
            "h_macro_last": h_macro_last,
        }

    def predict_next(
        self,
        game_id: str,
        h_t: torch.Tensor,
        act: torch.Tensor,
        z_phys: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict next latent ``h_{t+1}`` for ``game_id`` using its ``ActionEncoder`` & ``clock_ratio``."""
        adapter = self.get_adapter(game_id)
        e_act = adapter.action_encoder(act)
        return self.world_core.predict_next(
            h_t,
            e_act,
            z_phys=z_phys,
            clock_ratio=adapter.spec.clock_ratio,
        )

    def config_dict(self) -> dict[str, Any]:
        return {
            "world_core_config": self.world_core.config_dict(),
            "adapter_specs": {gid: sp.to_dict() for gid, sp in self.adapter_specs.items()},
            "adapter_has_critic": {
                gid: (self.get_adapter(gid).critic is not None) for gid in self.adapter_specs
            },
        }


def _is_adapter_critic_key(key: str) -> bool:
    parts = key.split(".")
    return len(parts) > 2 and parts[0] == "adapters" and parts[2] == "critic"


def save_multigame_checkpoint(
    path: str | Path,
    model: MultiGameWorldModel,
    *,
    step: int = 0,
    meta: dict[str, Any] | None = None,
    include_critics: bool = True,
) -> None:
    """Save a ``MultiGameWorldModel`` checkpoint atomically with full ``strict=True`` round-trip support."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.config_dict()
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if not include_critics and _is_adapter_critic_key(k):
            continue
        sd[k] = v.detach().cpu()
    if not include_critics:
        cfg["adapter_has_critic"] = {gid: False for gid in cfg["adapter_specs"]}
    payload: dict[str, Any] = {
        "format": "multigame_world_core_v1",
        "world_core_config": cfg["world_core_config"],
        "adapter_specs": cfg["adapter_specs"],
        "adapter_has_critic": cfg["adapter_has_critic"],
        "state_dict": sd,
        "step": int(step),
        "meta": dict(meta) if meta is not None else {},
    }
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_multigame_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    load_critics: bool = True,
) -> dict[str, Any]:
    """Load a ``MultiGameWorldModel`` checkpoint with ``strict=True`` verification."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != "multigame_world_core_v1":
        raise ValueError(
            f"Expected multigame_world_core_v1 checkpoint format, got {payload.get('format')!r}"
        )
    wc = WorldCore(**dict(payload["world_core_config"])).to(device)
    model = MultiGameWorldModel(wc)
    has_critic_map = dict(payload.get("adapter_has_critic", {}))
    for gid, sp_dict in payload["adapter_specs"].items():
        sp = GameAdapterSpec.from_dict(sp_dict)
        want_critic = bool(load_critics and has_critic_map.get(gid, True))
        model.register_game(sp, include_critic=want_critic)
    sd = dict(payload["state_dict"])
    if not load_critics:
        sd = {k: v for k, v in sd.items() if not _is_adapter_critic_key(k)}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return {
        "model": model,
        "step": int(payload.get("step", 0)),
        "meta": dict(payload.get("meta", {})),
    }
