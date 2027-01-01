"""Phase 4 Slices 4.2 & 4.3a/4.3b — Long-Horizon Bounded Macro-MinGRU, SMDP Macro Manager & 1 Hz Macro VQ-Radio.

All modules are strictly opt-in, pure-Linear (zero Conv2d for <5 ms p99 CPU B=5 inference),
Honest-View compliant, and scale-invariant across 3v3 -> 12v12 squad sizes.

Components:
  - Slice 4.2: ``BoundedMacroMinGRUCell`` (32d, fixed non-learnable log-spaced base biases
    {-3.35, -4.52, -5.44, -6.36} giving half-lives {20t, 64t, 160t, 400t}, two-sided smooth
    bounding b_i + 1.5*tanh(u/1.5), exact fp32 O(log T) Hillis-Steele parallel scan) and
    training-only ``MacroAuxSiteHead`` (5 s / 100-tick enemy-site-majority supervision).
  - Slice 4.3a: Side-specific 8-option vocabularies (``BLUE_MACRO_OPTIONS``,
    ``RED_MACRO_OPTIONS``), ``MacroManager`` (captain-correlated option selection on
    team-visible triggers t=0, K=40t, site_armed, alive-count drop; 16d option embedding
    concatenated into ``actor_trunk`` leaving Voice-FiLM KL("")==0 untouched),
    ``EpisodeMacroBuffer`` (episode-atomic SMDP returns + PPO clipping + V-trace staleness
    guard), and ``compute_option_shaping`` (switch-safe pre-switch o_prev potential,
    Phi(terminal)=0, two-phase fake waypoints).
  - Slice 4.3b: ``MacroVQRadio`` & ``MacroRadioChannel`` (1 Hz / 20-tick latched 4-bit
    channel: 8 grounded + 8 emergent codes, honoring RULE_COMMS_BLACKOUT &
    RULE_PROXIMITY_RADIO, normalized strictly by alive heard allies for 3v3->12v12 invariance).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields as dataclass_fields
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.contract import (
    EGO_DIR_COS,
    EGO_DIR_SIN,
    OBS_POS_SCALE,
    POLICY_HZ,
    RULE_COMMS_BLACKOUT,
    RULE_PROXIMITY_RADIO,
    SLAM_CELLS,
    SLAM_CHANNELS,
    SLAM_GRID,
)

# ---------------------------------------------------------------------------
# Slice 4.2 Constants — Bounded Multi-Timescale Macro-MinGRU
# ---------------------------------------------------------------------------
MACRO_MINGRU_DIM = 32
# Exact logit(1 - 2^(-1/T)) for T in {20t (1.0s), 64t (3.2s), 160t (8.0s), 400t (20.0s)}
MACRO_MINGRU_BASE_BIASES: tuple[float, float, float, float] = (-3.35, -4.52, -5.44, -6.36)
MACRO_MINGRU_BOUND = 1.5
MACRO_AUX_HORIZON_TICKS = 100  # 5.0 s @ 20 Hz

# ---------------------------------------------------------------------------
# Slice 4.3a Constants — Side-Specific Macro Options & SMDP Triggers
# ---------------------------------------------------------------------------
MACRO_NUM_OPTIONS = 8
MACRO_OPTION_EMBED_DIM = 16
MACRO_MI_SUMMARY_DIM = 7
MACRO_DECISION_INTERVAL = 40  # K = 40 ticks (2.0 s)
MACRO_SWITCH_COST = 0.02
MACRO_SUBSET_MODES: tuple[str, ...] = ("none", "random_fraction")

BLUE_MACRO_OPTIONS: tuple[str, ...] = (
    "EXEC_A",
    "EXEC_B",
    "SPLIT_A_MID",
    "SPLIT_B_MID",
    "FAKE_A_ROT_B",
    "FAKE_B_ROT_A",
    "DEFAULT_SPREAD",
    "POSTPLANT_HOLD",
)
RED_MACRO_OPTIONS: tuple[str, ...] = (
    "SPLIT_HOLD",
    "STACK_A",
    "STACK_B",
    "PUSH_MID",
    "ROTATE_A",
    "ROTATE_B",
    "SYNC_RETAKE",
    "SAVE_HOLD",
)
assert len(BLUE_MACRO_OPTIONS) == MACRO_NUM_OPTIONS
assert len(RED_MACRO_OPTIONS) == MACRO_NUM_OPTIONS

# ---------------------------------------------------------------------------
# Slice 4.3b Constants — 1 Hz 4-Bit Macro VQ-Radio
# ---------------------------------------------------------------------------
MACRO_RADIO_NUM_GROUNDED = 8
MACRO_RADIO_NUM_EMERGENT = 8
MACRO_RADIO_NUM_CODES = 16  # 4-bit discrete intent code (0..15)
MACRO_RADIO_DIM = 16
MACRO_RADIO_INTERVAL = 20   # 1 Hz @ 20 Hz tick rate (latched for 20 ticks)
DEFAULT_MACRO_RADIO_RANGE = 14.0

# ---------------------------------------------------------------------------
# Phase R4 Constants — SLAM Actor Encoder & Spatial Grid Memory
# (SLAM_GRID/SLAM_CELLS/SLAM_CHANNELS imported from sim.contract.)
# ---------------------------------------------------------------------------

SPATIAL_MEM_GRID = 8
SPATIAL_MEM_CELLS = SPATIAL_MEM_GRID * SPATIAL_MEM_GRID  # 64
SPATIAL_MEM_DIM = 4

# Nav loop T9 (#1011 Backlog #4) — 16x16x5 D4/SO(2)-equivariant episodic revisit & directional-slip memory
REVISIT_MEM_GRID = 16
REVISIT_MEM_CELLS = REVISIT_MEM_GRID * REVISIT_MEM_GRID  # 256
REVISIT_MEM_DIM = 5
# Half-lives (s) @ 20 Hz: ch0 fast revisit (4s, targets 82% tight <=4s bounces), ch1 episodic visited (45s),
# ch2..4 directional realized-slip (wx, wy) + scalar mag (30s).
REVISIT_MEM_HALF_LIVES_S: tuple[float, ...] = (4.0, 45.0, 30.0, 30.0, 30.0)
# Per-tick charge rates (decoupled from retention decay): ch0=0.15, ch1=0.10, ch2..4=0.25*slip_mag.
REVISIT_MEM_ALPHAS: tuple[float, ...] = (0.15, 0.10, 0.25, 0.25, 0.25)
REVISIT_MEM_HIDDEN_DIM = 32
_REVISIT_TICK_HZ = float(POLICY_HZ)
_REVISIT_V_REF = 2.2  # matches DirectionalMoveHead / proprio_slip floor (crouch/backpedal-safe)
_REVISIT_WORLD_DX: tuple[float, ...] = (1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678)
_REVISIT_WORLD_DY: tuple[float, ...] = (0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678, 1.0, 0.70710678)

NUM_REW_COMPS = 6


def _ortho_init(layer: nn.Linear, std: float = 2.0**0.5, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


# ---------------------------------------------------------------------------
# Slice 4.2 — Bounded Multi-Timescale Macro-MinGRU
# ---------------------------------------------------------------------------


class BoundedMacroMinGRUCell(nn.Module):
    """Dedicated 32d slow-timescale MinGRU fed ``h_t (128)`` only (Phase 4 Slice 4.2).

    Features:
      - Fixed non-learnable buffer ``base_gate_bias`` with 4 log-spaced groups of 8 channels:
        ``{-3.35, -4.52, -5.44, -6.36}`` -> half-lives ``{20t, 64t, 160t, 400t}``.
      - Smooth two-sided gate bounding ``g_logit = b_i + 1.5 * tanh(u_t / 1.5)`` preserving
        non-zero gradients everywhere while preventing both fast collapse and frozen channels.
      - Exact fp32 ``O(log T)`` Hillis-Steele parallel scan matching sequential ``step()`` to
        ``<= 1e-5`` across ``400+`` ticks.
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = MACRO_MINGRU_DIM,
        base_biases: tuple[float, ...] = MACRO_MINGRU_BASE_BIASES,
        bound: float = MACRO_MINGRU_BOUND,
        clock_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim % len(base_biases) != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by len(base_biases)={len(base_biases)}"
            )
        if float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be > 0, got {clock_ratio}")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.bound = float(bound)
        self.clock_ratio = float(clock_ratio)
        self.proj = _ortho_init(nn.Linear(self.in_dim, 2 * self.hidden_dim), std=1.0)
        # Initialize gate delta projection bias to 0 so initial g_logit == base_gate_bias exactly.
        nn.init.zeros_(self.proj.bias)

        group_sz = self.hidden_dim // len(base_biases)
        bias_vals: list[float] = []
        for b in base_biases:
            bias_vals.extend([float(b)] * group_sz)
        # Strictly non-learnable buffer (requires_grad=False)
        self.register_buffer(
            "base_gate_bias",
            torch.tensor(bias_vals, dtype=torch.float32),
            persistent=True,
        )
        self.norm = nn.LayerNorm(self.hidden_dim)

    def _bounded_gate(
        self,
        u_gate: torch.Tensor,
        clock_ratio: float | None = None,
    ) -> torch.Tensor:
        b = self.bound
        g_logit = self.base_gate_bias + b * torch.tanh(u_gate.float() / b)
        g = torch.sigmoid(g_logit)
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if rho <= 0.0:
            raise ValueError(f"clock_ratio must be > 0, got {rho}")
        if rho != 1.0:
            # Stable fp32 retention scaling: 1 - g(rho) = (1 - g_0)^rho without slow-channel cancellation.
            g = -torch.expm1(rho * torch.log1p(-g.clamp(min=0.0, max=1.0 - 1e-7)))
        return g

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
        bgb = self._buffers.get("base_gate_bias")
        cached = d.get("_cpu_fast")
        if cached is not None:
            r_proj, r_norm, r_bgb, r_params, data = cached
            if (
                proj is r_proj
                and norm is r_norm
                and bgb is r_bgb
                and not r_proj._forward_hooks
                and not r_proj._forward_pre_hooks
                and not r_norm._forward_hooks
                and not r_norm._forward_pre_hooks
            ):
                ok = True
                for owner, attr, t, ver, ptr in r_params:
                    cur = owner._buffers.get(attr) if attr == "base_gate_bias" else owner._parameters.get(attr)
                    if cur is not t or t.is_inference() != (ver == -1) or (ver != -1 and t._version != ver) or t.data_ptr() != ptr:
                        ok = False
                        break
                if ok:
                    return data
        if (
            bgb is None
            or type(proj) is not nn.Linear
            or type(norm) is not nn.LayerNorm
            or proj._forward_hooks or proj._forward_pre_hooks
            or norm._forward_hooks or norm._forward_pre_hooks
        ):
            d["_cpu_fast"] = None
            return None
        entries = (
            (proj, "weight", proj.weight),
            (proj, "bias", proj.bias),
            (norm, "weight", norm.weight),
            (norm, "bias", norm.bias),
            (self, "base_gate_bias", bgb),
        )
        r_params = []
        for owner, attr, t in entries:
            if t is not None:
                if t.device.type != "cpu" or t.dtype != torch.float32:
                    d["_cpu_fast"] = None
                    return None
                r_params.append((owner, attr, t, (-1 if t.is_inference() else t._version), t.data_ptr()))
        data = (proj.weight, proj.bias, norm.normalized_shape, norm.weight, norm.bias, norm.eps, bgb, float(d["bound"]))
        d["_cpu_fast"] = (proj, norm, bgb, tuple(r_params), data)
        return data

    def step(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-tick recurrence returning ``(z_macro, next_h_macro)`` with fp32 recurrent state."""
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
                pw, pb, n_sh, nw, nb, n_eps, bgb, b = fast
                u_gate, cand = torch._C._nn.linear(x, pw, pb).chunk(2, dim=-1)
                g = torch.sigmoid(bgb + b * torch.tanh(u_gate / b))
                h = (1.0 - g) * h_prev + g * cand
                return torch.layer_norm(h, n_sh, nw, nb, n_eps), h
        u_gate, cand = self.proj(x).chunk(2, dim=-1)
        g = self._bounded_gate(u_gate, clock_ratio=clock_ratio)
        # Keep recurrent state strictly fp32 so slow 160t/400t channels (g~0.0017) never underflow bf16 ULP
        h = (1.0 - g) * h_prev.float() + g * cand.float()
        return self.norm(h.to(in_dtype)), h

    def unroll(
        self,
        x_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        h_init: torch.Tensor,
        *,
        restore_h_macro: torch.Tensor | None = None,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll ``x_seq (T, B, in_dim)`` via exact fp32 O(log T) Hillis-Steele parallel scan."""
        t_len = x_seq.shape[0]
        in_dtype = x_seq.dtype
        if t_len == 0:
            return x_seq.new_empty((0, x_seq.shape[1], h_init.shape[-1])), h_init.float()
        u_gate_all, cand_all = self.proj(x_seq).chunk(2, dim=-1)
        g_all = self._bounded_gate(u_gate_all, clock_ratio=clock_ratio)
        u_all = cand_all.float()
        keep = (~done_prev_seq.bool()).to(torch.float32).unsqueeze(-1)  # (T, B, 1)

        a = (1.0 - g_all) * keep
        b = g_all * u_all
        if restore_h_macro is not None:
            b = b + (1.0 - g_all) * (1.0 - keep) * restore_h_macro.float()
        b0 = a[0] * h_init.float() + b[0]
        if t_len == 1:
            return self.norm(b0.to(in_dtype)).unsqueeze(0), b0
        b = torch.cat([b0.unsqueeze(0), b[1:]], dim=0)

        step = 1
        while step < t_len:
            b = torch.cat([b[:step], a[step:] * b[:-step] + b[step:]], dim=0)
            if (step << 1) < t_len:
                a = torch.cat([a[:step], a[step:] * a[:-step]], dim=0)
            step <<= 1
        return self.norm(b.to(in_dtype)), b[-1]


class MacroAuxSiteHead(nn.Module):
    """Training-only 5 s (100-tick) auxiliary enemy-site-majority head (0 deployed params)."""

    def __init__(self, macro_dim: int = MACRO_MINGRU_DIM, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(macro_dim, hidden_dim)),
            nn.SiLU(),
            _ortho_init(nn.Linear(hidden_dim, 3), std=0.01),
        )

    def forward(self, z_macro: torch.Tensor) -> torch.Tensor:
        return self.net(z_macro)


def compute_enemy_site_majority_labels(
    global_state_seq: torch.Tensor,
    team_seq: torch.Tensor,
    team_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute privileged enemy site majority class {0=A, 1=B, 2=Split/Even} from ``global_state``.

    Args:
        global_state_seq: ``(T, E, 128)`` global state sequence.
        team_seq: ``(E,)`` learner team id (0=Blue, 1=Red).
        team_size: active agents per team.
    Returns:
        ``(labels (T, E) long, valid (T, E) bool)`` where valid requires >=1 alive enemy.
    """
    t_len, n_envs, _ = global_state_seq.shape
    device = global_state_seq.device
    ts = int(team_size)
    n_act = 2 * ts
    # Verified against sim/tactiswarm_core.c fill_global_state():
    # global_state[0] = tick_norm, [1:3] = site_a (x/64, y/64), [3] = site_a_prog,
    # [4:6] = site_b (x/64, y/64), [6] = site_b_prog
    sa_xy = global_state_seq[:, :, 1:3]  # (T, E, 2)
    sb_xy = global_state_seq[:, :, 4:6]  # (T, E, 2)
    # global_state[16 : 16 + n_act*4] -> (T, E, n_act, 4): (x/64, y/64, hp, team_sign: +1=Blue, -1=Red, 0=dead)
    ag = global_state_seq[:, :, 16 : 16 + n_act * 4].reshape(t_len, n_envs, n_act, 4)
    ag_xy = ag[..., 0:2]
    ag_sign = ag[..., 3]
    enemy_sign = torch.where(team_seq == 0, -1.0, 1.0).view(1, n_envs, 1)
    is_enemy_alive = (ag_sign * enemy_sign) > 0.5  # (T, E, n_act)

    da2 = ((ag_xy - sa_xy.unsqueeze(2)) ** 2).sum(dim=-1)
    db2 = ((ag_xy - sb_xy.unsqueeze(2)) ** 2).sum(dim=-1)
    cnt_a = (is_enemy_alive & (da2 <= db2)).sum(dim=-1)
    cnt_b = (is_enemy_alive & (db2 < da2)).sum(dim=-1)
    total = cnt_a + cnt_b
    valid = total > 0
    labels = torch.full((t_len, n_envs), 2, dtype=torch.long, device=device)
    labels = torch.where(cnt_a > cnt_b, torch.zeros_like(labels), labels)
    labels = torch.where(cnt_b > cnt_a, torch.ones_like(labels), labels)
    return labels, valid


def compute_macro_aux_loss(
    aux_head: MacroAuxSiteHead,
    z_macro_seq: torch.Tensor,
    done_seq: torch.Tensor,
    global_state_seq: torch.Tensor,
    team_env: torch.Tensor,
    team_size: int,
    horizon: int = MACRO_AUX_HORIZON_TICKS,
    alive_seq: torch.Tensor | None = None,
    *,
    valid_seq: torch.Tensor | None = None,
    prealigned: bool = False,
) -> torch.Tensor:
    """Predict enemy site majority ``horizon`` ticks ahead (branchless, masked across episode boundaries & dead agents)."""
    t_len = z_macro_seq.shape[0]
    n_envs = global_state_seq.shape[1]
    if prealigned:
        if t_len < 1:
            return z_macro_seq.new_zeros(())
        h_int = int(horizon)
        if h_int < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        labels, valid_lbl = compute_enemy_site_majority_labels(global_state_seq, team_env, team_size)
        d_len = done_seq.shape[0]
        if d_len < h_int + t_len:
            raise ValueError(
                f"prealigned=True requires done_seq.shape[0] >= horizon + T ({h_int + t_len}), got {d_len}"
            )
        d_env = done_seq[: h_int + t_len].bool().view(h_int + t_len, n_envs, -1).any(dim=-1)  # (H + T, E)
        d_cs = F.pad(d_env.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
        no_done = (d_cs[h_int : h_int + t_len] - d_cs[:t_len]) == 0  # (T, E)
        valid_pair = no_done & valid_lbl  # (T, E)

        z_src = z_macro_seq.reshape(t_len, n_envs, team_size, -1)
        logits = aux_head(z_src.float())  # (T, E, ts, 3)
        tgt = labels.unsqueeze(-1).expand(t_len, n_envs, team_size)
        mask = valid_pair.unsqueeze(-1).expand(t_len, n_envs, team_size)
        if alive_seq is not None:
            mask = mask & alive_seq.bool().reshape(t_len, n_envs, team_size)
        if valid_seq is not None:
            if valid_seq.ndim == 2 and valid_seq.shape[1] == n_envs and team_size > 1:
                v_mask = valid_seq.bool().unsqueeze(-1).expand(t_len, n_envs, team_size)
            else:
                v_mask = valid_seq.bool().reshape(t_len, n_envs, team_size)
            mask = mask & v_mask
        mask_f = mask.to(torch.float32)
        ce_all = F.cross_entropy(logits.reshape(-1, 3), tgt.reshape(-1), reduction="none").reshape_as(mask_f)
        return (ce_all * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    if t_len < 2:
        return z_macro_seq.new_zeros(())
    # Use exact horizon when chunk exceeds horizon; for shorter chunks avoid degenerating to 1 start tick.
    eff_h = int(horizon) if t_len > int(horizon) else max(1, t_len // 2)
    labels, valid_lbl = compute_enemy_site_majority_labels(global_state_seq, team_env, team_size)

    # Ensure no episode boundary occurred in [t, t + eff_h - 1] via branchless O(1) prefix sum.
    d_env = done_seq.bool().view(t_len, n_envs, -1).any(dim=-1)  # (T, E)
    n_starts = t_len - eff_h
    d_cs = F.pad(d_env.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    no_done = (d_cs[eff_h : eff_h + n_starts] - d_cs[:n_starts]) == 0
    valid_pair = no_done & valid_lbl[eff_h : eff_h + n_starts]  # (n_starts, E)

    z_src = z_macro_seq[:n_starts].reshape(n_starts, n_envs, team_size, -1)
    logits = aux_head(z_src.float())  # (n_starts, E, ts, 3)
    tgt = labels[eff_h : eff_h + n_starts].unsqueeze(-1).expand(n_starts, n_envs, team_size)
    mask = valid_pair.unsqueeze(-1).expand(n_starts, n_envs, team_size)
    if alive_seq is not None:
        mask = mask & alive_seq[:n_starts].bool().reshape(n_starts, n_envs, team_size)
    if valid_seq is not None:
        if valid_seq.ndim == 2 and valid_seq.shape[1] == n_envs and team_size > 1:
            v_mask = valid_seq[:n_starts].bool().unsqueeze(-1).expand(n_starts, n_envs, team_size)
        else:
            v_mask = valid_seq[:n_starts].bool().reshape(n_starts, n_envs, team_size)
        mask = mask & v_mask
    mask_f = mask.to(torch.float32)
    ce_all = F.cross_entropy(logits.reshape(-1, 3), tgt.reshape(-1), reduction="none").reshape_as(mask_f)
    return (ce_all * mask_f).sum() / mask_f.sum().clamp_min(1.0)


class MacroAuxHistoryRing:
    """Fixed-shape GPU history ring storing the last ``H = horizon`` ticks for cross-chunk macro aux loss.

    Enables exact ``H = 100`` tick (5.0 s) future prediction even when PPO rollout chunks are shorter
    (e.g. ``T = 64``), with zero GPU->CPU synchronizations and full support for both ``T <= H`` and
    ``T > H``, episode boundaries, and post-plant retake state restores.
    """

    def __init__(
        self,
        horizon: int,
        n_agents: int,
        d_model: int = 128,
        macro_dim: int = MACRO_MINGRU_DIM,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        h_int = int(horizon)
        if h_int < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = h_int
        self.n_agents = int(n_agents)
        self.d_model = int(d_model)
        self.macro_dim = int(macro_dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.h_det = torch.zeros((self.horizon, self.n_agents, self.d_model), device=self.device, dtype=self.dtype)
        self.h_macro_in = torch.zeros(
            (self.horizon, self.n_agents, self.macro_dim), device=self.device, dtype=torch.float32
        )
        self.done_prev = torch.zeros((self.horizon, self.n_agents), device=self.device, dtype=torch.bool)
        self.done = torch.zeros((self.horizon, self.n_agents), device=self.device, dtype=torch.bool)
        self.alive = torch.zeros((self.horizon, self.n_agents), device=self.device, dtype=torch.bool)
        self.valid = torch.zeros((self.horizon, self.n_agents), device=self.device, dtype=torch.bool)
        self.rst_h_macro = torch.zeros(
            (self.horizon, self.n_agents, self.macro_dim), device=self.device, dtype=torch.float32
        )

    def reset(self) -> None:
        """Zero all ring buffers and mark history invalid (zero host syncs)."""
        self.h_det.zero_()
        self.h_macro_in.zero_()
        self.done_prev.zero_()
        self.done.zero_()
        self.alive.zero_()
        self.valid.zero_()
        self.rst_h_macro.zero_()

    def build_aligned_window(
        self,
        cur_h_det: torch.Tensor,
        cur_h_macro_in: torch.Tensor,
        cur_done_prev: torch.Tensor,
        cur_done: torch.Tensor,
        cur_alive: torch.Tensor,
        cur_rst_h_macro: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build static-shape ``(T, N, ...)`` source tensors aligned strictly ``H`` ticks before current chunk.

        Target tick ``k`` of the current chunk pairs with source tick ``k`` returned here.
        Works identically for ``T <= H`` and ``T > H`` with zero GPU->CPU syncs.
        """
        t_len = int(cur_h_det.shape[0])
        h_int = self.horizon
        cur_det = cur_h_det.detach().to(device=self.device, dtype=self.dtype)
        cur_hm = cur_h_macro_in.detach().to(device=self.device, dtype=torch.float32)
        cur_dp = cur_done_prev.detach().to(device=self.device, dtype=torch.bool)
        cur_d = cur_done.detach().to(device=self.device, dtype=torch.bool)
        cur_al = cur_alive.detach().to(device=self.device, dtype=torch.bool)
        if cur_rst_h_macro is not None:
            cur_rst = cur_rst_h_macro.detach().to(device=self.device, dtype=torch.float32)
        else:
            cur_rst = torch.zeros((t_len, self.n_agents, self.macro_dim), device=self.device, dtype=torch.float32)

        if t_len <= h_int:
            src_h_det = self.h_det[:t_len]
            src_h_macro_in = self.h_macro_in[:t_len]
            src_raw_done_prev = self.done_prev[:t_len]
            src_done = self.done[:t_len]
            src_alive = self.alive[:t_len]
            src_valid = self.valid[:t_len]
            src_rst_raw = self.rst_h_macro[:t_len]
        else:
            extra = t_len - h_int
            src_h_det = torch.cat([self.h_det, cur_det[:extra]], dim=0)
            src_h_macro_in = torch.cat([self.h_macro_in, cur_hm[:extra]], dim=0)
            src_raw_done_prev = torch.cat([self.done_prev, cur_dp[:extra]], dim=0)
            src_done = torch.cat([self.done, cur_d[:extra]], dim=0)
            src_alive = torch.cat([self.alive, cur_al[:extra]], dim=0)
            src_valid = torch.cat(
                [self.valid, torch.ones((extra, self.n_agents), device=self.device, dtype=torch.bool)],
                dim=0,
            )
            src_rst_raw = torch.cat([self.rst_h_macro, cur_rst[:extra]], dim=0)

        # Ensure invalid padding ticks never corrupt recurrent state before the first valid tick.
        if t_len > 1:
            prev_valid = torch.cat([torch.ones_like(src_valid[:1]), src_valid[:-1]], dim=0)
        else:
            prev_valid = torch.ones_like(src_valid)
        boundary_start = src_valid & (~prev_valid)
        eff_done_prev = src_raw_done_prev | (~src_valid) | boundary_start
        eff_rst = torch.where(
            src_raw_done_prev.unsqueeze(-1),
            src_rst_raw,
            torch.where(boundary_start.unsqueeze(-1), src_h_macro_in, torch.zeros_like(src_rst_raw)),
        )

        done_span = torch.cat([self.done, cur_d], dim=0)  # (H + T, N)
        init_h_macro = self.h_macro_in[0]  # (N, macro_dim)

        return {
            "h_det": src_h_det,
            "h_macro_in": src_h_macro_in,
            "init_h_macro": init_h_macro,
            "done_prev": eff_done_prev,
            "raw_done_prev": src_raw_done_prev,
            "done": src_done,
            "done_span": done_span,
            "alive": src_alive,
            "valid": src_valid,
            "rst_h_macro": eff_rst,
        }

    def push_chunk(
        self,
        cur_h_det: torch.Tensor,
        cur_h_macro_in: torch.Tensor,
        cur_done_prev: torch.Tensor,
        cur_done: torch.Tensor,
        cur_alive: torch.Tensor,
        cur_rst_h_macro: torch.Tensor | None = None,
    ) -> None:
        """Advance ring by one chunk via a single shift/slice (zero host syncs)."""
        t_len = int(cur_h_det.shape[0])
        if t_len <= 0:
            return
        h_int = self.horizon
        cur_det = cur_h_det.detach().to(device=self.device, dtype=self.dtype)
        cur_hm = cur_h_macro_in.detach().to(device=self.device, dtype=torch.float32)
        cur_dp = cur_done_prev.detach().to(device=self.device, dtype=torch.bool)
        cur_d = cur_done.detach().to(device=self.device, dtype=torch.bool)
        cur_al = cur_alive.detach().to(device=self.device, dtype=torch.bool)
        if cur_rst_h_macro is not None:
            cur_rst = cur_rst_h_macro.detach().to(device=self.device, dtype=torch.float32)
        else:
            cur_rst = torch.zeros((t_len, self.n_agents, self.macro_dim), device=self.device, dtype=torch.float32)

        if t_len >= h_int:
            tail = t_len - h_int
            self.h_det = cur_det[tail:].contiguous()
            self.h_macro_in = cur_hm[tail:].contiguous()
            self.done_prev = cur_dp[tail:].contiguous()
            self.done = cur_d[tail:].contiguous()
            self.alive = cur_al[tail:].contiguous()
            self.valid = torch.ones((h_int, self.n_agents), device=self.device, dtype=torch.bool)
            self.rst_h_macro = cur_rst[tail:].contiguous()
        else:
            cur_val = torch.ones((t_len, self.n_agents), device=self.device, dtype=torch.bool)
            self.h_det = torch.cat([self.h_det[t_len:], cur_det], dim=0)
            self.h_macro_in = torch.cat([self.h_macro_in[t_len:], cur_hm], dim=0)
            self.done_prev = torch.cat([self.done_prev[t_len:], cur_dp], dim=0)
            self.done = torch.cat([self.done[t_len:], cur_d], dim=0)
            self.alive = torch.cat([self.alive[t_len:], cur_al], dim=0)
            self.valid = torch.cat([self.valid[t_len:], cur_val], dim=0)
            self.rst_h_macro = torch.cat([self.rst_h_macro[t_len:], cur_rst], dim=0)


# ---------------------------------------------------------------------------
# Slice 4.3a — Team-Correlated SMDP Macro Manager & Switch-Safe Shaping
# ---------------------------------------------------------------------------


def compute_macro_triggers(
    has_prev: torch.Tensor,
    macro_timer: torch.Tensor,
    prev_armed: torch.Tensor,
    cur_armed: torch.Tensor,
    prev_alive_cnt: torch.Tensor,
    cur_alive_cnt: torch.Tensor,
    interval: int = MACRO_DECISION_INTERVAL,
) -> torch.Tensor:
    """Return ``(E,)`` bool mask firing strictly on team-visible events.

    Triggers: ``t == 0`` (``~has_prev``), periodic ``macro_timer >= K (40)``,
    ``site_armed`` transition, or ``team_alive_count`` drop.
    """
    is_t0 = ~has_prev.bool()
    is_periodic = macro_timer >= int(interval)
    is_armed_chg = cur_armed != prev_armed
    is_alive_drop = has_prev.bool() & (cur_alive_cnt < prev_alive_cnt)
    return is_t0 | is_periodic | is_armed_chg | is_alive_drop


def compute_macro_subset_size(alive_cnt: torch.Tensor, fraction: float = 0.4) -> torch.Tensor:
    """Compute bounded per-env primary-subset size ``k_eff`` for any squad size ``T >= 1``.

    Returns ``0`` when ``alive_cnt == 0``, ``1`` when ``alive_cnt == 1``, and
    ``clamp(round(fraction * alive_cnt), 1, alive_cnt - 1)`` for ``alive_cnt >= 2``
    (using PyTorch ``torch.round`` round-half-to-even semantics).
    """
    f = float(fraction)
    if not (0.0 < f < 1.0):
        raise ValueError(f"subset fraction must be in (0, 1), got {fraction}")
    ac = alive_cnt.long().clamp_min(0)
    raw_k = torch.round(ac.float() * f).long()
    upper = (ac - 1).clamp_min(1)
    k_multi = torch.minimum(torch.maximum(raw_k, torch.ones_like(raw_k)), upper)
    return torch.where(ac <= 1, ac, k_multi)


def select_subset_mask_gumbel_top_k(
    alive_team: torch.Tensor,
    unit_scores: torch.Tensor | None = None,
    *,
    fraction: float = 0.4,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Permutation-equivariant, static-shape Gumbel-top-k subset mask over ``(E, T)`` alive units.

    Layer-2 game-agnostic primitive: accepts no slot IDs, unit indices, or map assumptions.
    When ``unit_scores is None`` (zero-parameter ``random_fraction`` mode), all alive units
    share constant score ``0.0`` and i.i.d. Gumbel noise gives an exact uniform random
    ``k_eff``-subset; a future learned per-unit scorer can drop into ``unit_scores`` with zero
    plumbing changes. Non-finite or extreme ``unit_scores`` are sanitized to ``[-1e4, 1e4]``
    and dead units are filled with ``-inf`` so ``mask.sum(dim=1) == k_eff`` holds without
    slot-ID tie-breaking bias. Pass ``generator=None`` inside ``torch.compile`` regions.
    """
    al = alive_team.bool()
    if al.ndim != 2:
        raise ValueError(f"alive_team must be 2-D (E, T), got shape {tuple(al.shape)}")
    e_sz, t_sz = al.shape
    device = al.device
    if unit_scores is None:
        base = torch.zeros((e_sz, t_sz), device=device, dtype=torch.float32)
    else:
        if unit_scores.shape != al.shape:
            raise ValueError(
                f"unit_scores shape {tuple(unit_scores.shape)} must match alive_team {tuple(al.shape)}"
            )
        base = torch.nan_to_num(
            unit_scores.to(device=device, dtype=torch.float32),
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        ).clamp(-1e4, 1e4)
    if generator is None:
        u = torch.rand_like(base).clamp(1e-7, 1.0 - 1e-7)
    else:
        u = torch.rand((e_sz, t_sz), device=device, dtype=torch.float32, generator=generator).clamp(
            1e-7, 1.0 - 1e-7
        )
    gumbel = -torch.log(-torch.log(u))
    noisy = (base + gumbel).masked_fill(~al, float("-inf"))
    order = noisy.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    rank_vals = torch.arange(t_sz, device=device, dtype=torch.long).unsqueeze(0).expand(e_sz, t_sz)
    ranks.scatter_(1, order, rank_vals)
    k_eff = compute_macro_subset_size(al.sum(dim=1), fraction=fraction)
    return al & (ranks < k_eff.unsqueeze(1))


class MacroManager(nn.Module):
    """Side-specific 8-option hierarchical SMDP macro manager (Phase 4 Slice 4.3a).

    Evaluated ONLY on team-visible decision ticks (via captain correlation) and embeds the
    active option into a 16d vector concatenated into ``actor_trunk`` (leaving ``Voice-FiLM``
    ``KL("") == 0.000000`` mathematically untouched).

    Optional zero-parameter ``subset_mode="random_fraction"`` splits a bounded fraction of
    alive teammates onto the primary option via permutation-equivariant Gumbel-top-k without
    adding any parameters or changing ``state_dict`` keys (default ``"none"`` keeps legacy
    monolithic team broadcast bit-identical).
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 64,
        num_options: int = MACRO_NUM_OPTIONS,
        embed_dim: int = MACRO_OPTION_EMBED_DIM,
        subset_mode: str = "none",
        subset_fraction: float = 0.4,
    ) -> None:
        super().__init__()
        if subset_mode not in MACRO_SUBSET_MODES:
            raise ValueError(
                f"subset_mode must be one of {MACRO_SUBSET_MODES}, got {subset_mode!r}"
            )
        if not (0.0 < float(subset_fraction) < 1.0):
            raise ValueError(f"subset_fraction must be in (0, 1), got {subset_fraction}")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_options = int(num_options)
        self.embed_dim = int(embed_dim)
        self.subset_mode = str(subset_mode)
        self.subset_fraction = float(subset_fraction)

        # Shared trunk -> 2 * num_options logits (0..7 for Blue, 8..15 for Red)
        self.policy_net = nn.Sequential(
            _ortho_init(nn.Linear(self.in_dim, self.hidden_dim)),
            nn.SiLU(),
            _ortho_init(nn.Linear(self.hidden_dim, 2 * self.num_options), std=0.01),
        )
        # Side-specific option embeddings (0..7 Blue, 8..15 Red), small init so actor starts smooth
        self.option_embed = nn.Embedding(2 * self.num_options, self.embed_dim)
        nn.init.normal_(self.option_embed.weight, mean=0.0, std=0.05)

    def logits_for_side(self, feat: torch.Tensor, is_red: torch.Tensor) -> torch.Tensor:
        """Compute ``(..., num_options)`` option logits for each item's side (0=Blue, 1=Red)."""
        raw = self.policy_net(feat)  # (..., 2*K)
        blue_logits = raw[..., : self.num_options]
        red_logits = raw[..., self.num_options :]
        return torch.where(is_red.bool().unsqueeze(-1), red_logits, blue_logits)

    def embed_option(self, option_id: torch.Tensor, is_red: torch.Tensor) -> torch.Tensor:
        """Look up side-specific ``(..., embed_dim)`` option embedding."""
        opt = option_id.long().clamp(0, self.num_options - 1)
        side_off = is_red.long().clamp(0, 1) * self.num_options
        return self.option_embed(opt + side_off)

    def select_team_options(
        self,
        feat_team: torch.Tensor,
        alive_team: torch.Tensor,
        is_red_env: torch.Tensor,
        trigger_env: torch.Tensor,
        prev_option_env: torch.Tensor,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        logit_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Captain-correlated option selection across ``(E, T)`` squad members.

        Lowest-id alive teammate in each triggered env acts as team captain and broadcasts
        the chosen discrete option across all ``T`` teammates so 5 agents never miscoordinate.

        Returns:
            ``(new_option_env (E,), logp_env (E,), captain_feat (E, D), switched_env (E,))``
        """
        e_sz, t_sz, d_in = feat_team.shape
        device = feat_team.device
        # Lowest-id alive slot per env (falls back to slot 0 if all dead)
        slot_ids = torch.arange(t_sz, device=device, dtype=torch.long).unsqueeze(0).expand(e_sz, t_sz)
        masked_slots = torch.where(alive_team.bool(), slot_ids, torch.full_like(slot_ids, t_sz))
        captain_slot = masked_slots.argmin(dim=1)  # (E,)
        captain_slot = captain_slot.clamp(0, max(t_sz - 1, 0))
        batch_idx = torch.arange(e_sz, device=device, dtype=torch.long)
        captain_feat = feat_team[batch_idx, captain_slot]  # (E, D)

        prev_l = prev_option_env.long()
        trig = trigger_env.bool()
        if feat_team.device.type == "cpu" and not torch.compiler.is_compiling():
            new_opt = prev_l.clone()
            logp_env = torch.zeros((e_sz,), device=device, dtype=torch.float32)
            switched = torch.zeros((e_sz,), device=device, dtype=torch.bool)
            if bool(trig.any()):
                trig_idx = torch.nonzero(trig, as_tuple=False).squeeze(-1)
                logits = self.logits_for_side(captain_feat[trig_idx], is_red_env[trig_idx]).float()
                if logit_bias is not None:
                    logits = logits + logit_bias[trig_idx].float()
                if temperature != 1.0:
                    logits = logits * (1.0 / max(float(temperature), 1e-3))
                if deterministic:
                    chosen = logits.argmax(dim=-1)
                else:
                    q = torch.empty_like(logits).exponential_()
                    chosen = (logits - q.clamp_min(1e-30).log()).argmax(dim=-1)
                lp = F.log_softmax(logits, dim=-1).gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
                switched[trig_idx] = chosen != prev_l[trig_idx]
                new_opt[trig_idx] = chosen
                logp_env[trig_idx] = lp
            return new_opt, logp_env, captain_feat, switched

        # CUDA or torch.compile path: 100% branchless static-shape (zero host syncs)
        logits = self.logits_for_side(captain_feat, is_red_env).float()
        if logit_bias is not None:
            logits = logits + logit_bias.float()
        if temperature != 1.0:
            logits = logits * (1.0 / max(float(temperature), 1e-3))
        if deterministic:
            chosen = logits.argmax(dim=-1)
        else:
            q = torch.empty_like(logits).exponential_()
            chosen = (logits - q.clamp_min(1e-30).log()).argmax(dim=-1)
        lp = F.log_softmax(logits, dim=-1).gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
        new_opt = torch.where(trig, chosen, prev_l)
        logp_env = torch.where(trig, lp, torch.zeros_like(lp))
        switched = trig & (chosen != prev_l)
        return new_opt, logp_env, captain_feat, switched

    def assign_subset_options(
        self,
        primary_option_env: torch.Tensor,
        alive_team: torch.Tensor,
        secondary_option_env: torch.Tensor | None = None,
        *,
        unit_scores: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map team-level ``primary_option_env (E,)`` to per-agent ``(E, T)`` options and mask.

        When ``self.subset_mode == "none"`` (default), broadcasts ``primary_option_env`` to all
        teammates identically (exact legacy parity). When ``self.subset_mode == "random_fraction"``,
        selects a bounded ``k_eff``-subset of alive teammates via ``select_subset_mask_gumbel_top_k``
        and assigns ``secondary_option_env`` to the remaining teammates (defaults to
        ``primary_option_env`` if omitted so callers always control the fallback option without
        hardcoding game-specific option IDs here).
        """
        e_sz, t_sz = alive_team.shape
        prim = primary_option_env.long().view(e_sz, 1).expand(e_sz, t_sz)
        al = alive_team.bool()
        if self.subset_mode == "none":
            return prim, al
        prim_mask = select_subset_mask_gumbel_top_k(
            al,
            unit_scores=unit_scores,
            fraction=self.subset_fraction,
            generator=generator,
        )
        if secondary_option_env is None:
            return prim, prim_mask
        sec = secondary_option_env.long().view(e_sz, 1).expand(e_sz, t_sz)
        return torch.where(prim_mask, prim, sec), prim_mask


@dataclass
class MacroTransition:
    feat: torch.Tensor      # (D,) CPU float32
    is_red: bool
    option: int
    old_logp: float
    tick: int
    accum_reward: float = 0.0
    mc_return: float = 0.0
    value_baseline: float = 0.0


class EpisodeMacroBuffer:
    """Episode-atomic SMDP manager buffer (flushed strictly on episode completion).

    Prevents rollout-chunk truncation (64-128t) from corrupting multi-second SMDP Monte-Carlo
    returns, and applies PPO ratio clipping + V-trace staleness guard on update.
    """

    def __init__(self, n_envs: int, gamma: float = 0.997, switch_cost: float = MACRO_SWITCH_COST) -> None:
        self.n_envs = int(n_envs)
        self.gamma = float(gamma)
        self.switch_cost = float(switch_cost)
        self._active: list[list[MacroTransition]] = [[] for _ in range(self.n_envs)]
        self._completed: list[MacroTransition] = []

    def reset(self) -> None:
        self._active = [[] for _ in range(self.n_envs)]
        self._completed.clear()

    def record_decision(
        self,
        env_idx: int,
        feat: torch.Tensor,
        is_red: bool,
        option: int,
        old_logp: float,
        tick: int,
        *,
        switched: bool = False,
        value_baseline: float = 0.0,
    ) -> None:
        """Record a macro option decision on env ``env_idx`` (paying ``-switch_cost`` on switch)."""
        ep = self._active[int(env_idx)]
        tr = MacroTransition(
            feat=feat.detach().float().cpu(),
            is_red=bool(is_red),
            option=int(option),
            old_logp=float(old_logp),
            tick=int(tick),
            accum_reward=(-self.switch_cost if (switched and len(ep) > 0) else 0.0),
            value_baseline=float(value_baseline),
        )
        ep.append(tr)

    def add_step_reward(self, env_idx: int, reward: float, tick: int) -> None:
        """Accumulate discounted primitive step reward into the currently open SMDP option."""
        ep = self._active[int(env_idx)]
        if not ep:
            return
        cur = ep[-1]
        dt = max(0, int(tick) - cur.tick)
        cur.accum_reward += (self.gamma**dt) * float(reward)

    def finish_episode(self, env_idx: int) -> int:
        """Flush completed episode for ``env_idx`` with exact SMDP discounted MC returns."""
        ep = self._active[int(env_idx)]
        if not ep:
            return 0
        # Backward SMDP discounting: G_j = R_j + gamma^(t_{j+1} - t_j) * G_{j+1}
        running = 0.0
        for idx in range(len(ep) - 1, -1, -1):
            if idx + 1 < len(ep):
                dt = max(1, ep[idx + 1].tick - ep[idx].tick)
                running = ep[idx].accum_reward + (self.gamma**dt) * running
            else:
                running = ep[idx].accum_reward
            ep[idx].mc_return = running
        n_flushed = len(ep)
        self._completed.extend(ep)
        self._active[int(env_idx)] = []
        return n_flushed

    @property
    def num_completed(self) -> int:
        return len(self._completed)

    def compute_smdp_ppo_loss(
        self,
        macro_manager: MacroManager,
        device: torch.device,
        *,
        clip_eps: float = 0.2,
        vtrace_c: float = 1.0,
        ent_coef: float = 0.01,
        min_batch_size: int = 4,
        clear: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute PPO-clipped + V-trace-guarded SMDP policy loss over completed episodes."""
        min_bsz = max(2, int(min_batch_size))
        if len(self._completed) < min_bsz:
            return torch.zeros((), device=device), {"n_macro_steps": 0.0, "macro_ent": 0.0}

        feats = torch.stack([t.feat for t in self._completed], dim=0).to(device)
        is_red = torch.tensor([t.is_red for t in self._completed], dtype=torch.bool, device=device)
        opts = torch.tensor([t.option for t in self._completed], dtype=torch.long, device=device)
        old_lp = torch.tensor([t.old_logp for t in self._completed], dtype=torch.float32, device=device)
        rets = torch.tensor([t.mc_return for t in self._completed], dtype=torch.float32, device=device)
        v_base = torch.tensor([t.value_baseline for t in self._completed], dtype=torch.float32, device=device)

        # Normalize SMDP advantages per batch (subtracting critic baseline when non-zero; guard constant batches)
        raw_adv = rets - v_base
        adv_std = raw_adv.std(unbiased=False)
        adv = torch.where(
            adv_std > 1e-4,
            (raw_adv - raw_adv.mean()) / adv_std.clamp_min(1e-4),
            torch.zeros_like(raw_adv),
        )

        logits = macro_manager.logits_for_side(feats, is_red).float()
        log_probs = F.log_softmax(logits, dim=-1)
        new_lp = log_probs.gather(-1, opts.unsqueeze(-1)).squeeze(-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1).mean()

        ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
        # V-trace staleness guard caps stale off-policy importance weights
        rho_bar = ratio.detach().clamp(max=float(vtrace_c))
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        pg_loss = -(torch.minimum(surr1, surr2) * (rho_bar / ratio.detach().clamp_min(1e-6))).mean()
        loss = pg_loss - float(ent_coef) * entropy
        stats = {
            "n_macro_steps": float(len(self._completed)),
            "macro_ent": float(entropy.detach().item()),
            "macro_pg_loss": float(pg_loss.detach().item()),
        }
        if clear:
            self._completed.clear()
        return loss, stats


class GPUEpisodeMacroBuffer:
    """Sync-free fixed-shape GPU episode-atomic SMDP buffer supporting ``MacroManager``.

    - Zero ``.any()`` / ``.nonzero()`` / ``.item()`` GPU->CPU syncs during rollout ticks.
    - Exact multi-gamma backward SMDP discounting via a ``ceil(log2(M))`` (6-step for ``M=64``)
      reverse Hillis-Steele parallel scan on GPU.
    - Critic-baselined advantage, optional bounded gradient flow into ``macro_mingru``,
      PPO clipping + V-trace staleness guard, conditional entropy bonus, and marginal diversity hinge.
    """

    def __init__(
        self,
        n_rows: int,
        feat_dim: int,
        *,
        num_actions: int = MACRO_NUM_OPTIONS,
        max_ep_decisions: int = 64,
        completed_cap: int = 8192,
        num_rew_comps: int = NUM_REW_COMPS,
        gamma: float | Sequence[float] | torch.Tensor = 0.997,
        switch_cost: float = MACRO_SWITCH_COST,
        switch_gamma: float | None = None,
        macro_dim: int = 0,
        h_det_dim: int = 128,
        cf_in_dim: int = 0,
        cf_rollout_steps: int = 0,
        cf_z_macro_offset: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_rows = int(n_rows)
        self.feat_dim = int(feat_dim)
        self.num_actions = int(num_actions)
        self.max_ep_decisions = int(max_ep_decisions)
        self.completed_cap = int(completed_cap)
        self.num_rew_comps = int(num_rew_comps)
        self.switch_cost = float(switch_cost)
        self.macro_dim = int(macro_dim)
        self.h_det_dim = int(h_det_dim)
        self.cf_in_dim = int(cf_in_dim)
        self.cf_rollout_steps = max(0, int(cf_rollout_steps))
        self.cf_z_macro_offset = int(cf_z_macro_offset)
        self.device = torch.device(device)

        if self.n_rows < 1 or self.max_ep_decisions < 1 or self.completed_cap < 1 or self.num_rew_comps < 1:
            raise ValueError("n_rows, max_ep_decisions, completed_cap, num_rew_comps must all be >= 1")

        if isinstance(gamma, (int, float)):
            g_vec = torch.full((self.num_rew_comps,), float(gamma), dtype=torch.float32, device=self.device)
        elif isinstance(gamma, torch.Tensor):
            g_vec = gamma.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            if g_vec.numel() == 1:
                g_vec = g_vec.expand(self.num_rew_comps).clone()
        else:
            g_list = [float(x) for x in gamma]
            if len(g_list) == 1:
                g_list = g_list * self.num_rew_comps
            g_vec = torch.tensor(g_list, dtype=torch.float32, device=self.device)
        if g_vec.numel() != self.num_rew_comps:
            raise ValueError(f"gamma length {g_vec.numel()} != num_rew_comps={self.num_rew_comps}")
        self.gamma_vec = g_vec
        self.log_gamma_vec = torch.log(self.gamma_vec.clamp_min(1e-8))
        sw_g = float(self.gamma_vec[0].item()) if switch_gamma is None else float(switch_gamma)
        self.log_switch_gamma = math.log(max(sw_g, 1e-8))
        self._log_gamma_all = torch.cat(
            [self.log_gamma_vec, torch.tensor([self.log_switch_gamma], dtype=torch.float32, device=self.device)],
            dim=0,
        )  # (C + 1,)

        n, m, a, c = self.n_rows, self.max_ep_decisions, self.num_actions, self.num_rew_comps
        k_cap = self.completed_cap + 1  # +1 unread scratch sentinel slot at index completed_cap

        self._row_idx = torch.arange(n, dtype=torch.long, device=self.device)
        self._slot_arange = torch.arange(m, dtype=torch.long, device=self.device)
        self._dummy_idx = torch.tensor(self.completed_cap, dtype=torch.long, device=self.device)

        # Active episode buffers (N, M, ...)
        self.act_feat = torch.zeros((n, m, self.feat_dim), dtype=torch.float32, device=self.device)
        self.act_h_det: torch.Tensor | None = (
            torch.zeros((n, m, self.h_det_dim), dtype=torch.float32, device=self.device)
            if self.macro_dim > 0
            else None
        )
        self.act_h_macro_prev: torch.Tensor | None = (
            torch.zeros((n, m, self.macro_dim), dtype=torch.float32, device=self.device)
            if self.macro_dim > 0
            else None
        )
        self.act_action = torch.zeros((n, m), dtype=torch.long, device=self.device)
        self.act_is_red = torch.zeros((n, m), dtype=torch.bool, device=self.device)
        self.act_is_rand = torch.zeros((n, m), dtype=torch.bool, device=self.device)
        self.act_valid_mask = torch.ones((n, m, a), dtype=torch.bool, device=self.device)
        self.act_old_logp = torch.zeros((n, m), dtype=torch.float32, device=self.device)
        self.act_value_base = torch.zeros((n, m), dtype=torch.float32, device=self.device)
        self.act_tick = torch.zeros((n, m), dtype=torch.long, device=self.device)
        self.act_rew_vec = torch.zeros((n, m, c), dtype=torch.float32, device=self.device)
        self.act_switch_pen = torch.zeros((n, m), dtype=torch.float32, device=self.device)
        self.act_count = torch.zeros((n,), dtype=torch.long, device=self.device)
        self.cur_tick = torch.zeros((n,), dtype=torch.long, device=self.device)

        # Completed GPU ring buffers (completed_cap + 1, ...)
        self.comp_feat = torch.zeros((k_cap, self.feat_dim), dtype=torch.float32, device=self.device)
        self.comp_h_det: torch.Tensor | None = (
            torch.zeros((k_cap, self.h_det_dim), dtype=torch.float32, device=self.device)
            if self.macro_dim > 0
            else None
        )
        self.comp_h_macro_prev: torch.Tensor | None = (
            torch.zeros((k_cap, self.macro_dim), dtype=torch.float32, device=self.device)
            if self.macro_dim > 0
            else None
        )
        self.comp_action = torch.zeros((k_cap,), dtype=torch.long, device=self.device)
        self.comp_is_red = torch.zeros((k_cap,), dtype=torch.bool, device=self.device)
        self.comp_is_rand = torch.zeros((k_cap,), dtype=torch.bool, device=self.device)
        self.comp_valid_mask = torch.ones((k_cap, a), dtype=torch.bool, device=self.device)
        self.comp_old_logp = torch.zeros((k_cap,), dtype=torch.float32, device=self.device)
        self.comp_value_base = torch.zeros((k_cap,), dtype=torch.float32, device=self.device)
        self.comp_return = torch.zeros((k_cap,), dtype=torch.float32, device=self.device)
        self.comp_write_ptr = torch.zeros((), dtype=torch.long, device=self.device)
        self.comp_count = torch.zeros((), dtype=torch.long, device=self.device)

        # Optional Slice 3 counterfactual planner buffers (allocated only when cf_in_dim > 0).
        # Future step inputs/options are resolved contiguously from comp_* via comp_cf_rem at
        # sample time (zero dense per-done-tick allocations and zero extra future-step storage).
        if self.cf_in_dim > 0:
            self.act_cf_in: torch.Tensor | None = torch.zeros((n, m, self.cf_in_dim), dtype=torch.float32, device=self.device)
            self.act_cf_site_maj: torch.Tensor | None = torch.zeros((n, m), dtype=torch.long, device=self.device)
            self.act_cf_site_maj_valid: torch.Tensor | None = torch.zeros((n, m), dtype=torch.bool, device=self.device)
            self.act_cf_armed: torch.Tensor | None = torch.zeros((n, m), dtype=torch.bool, device=self.device)

            self.comp_cf_in: torch.Tensor | None = torch.zeros((k_cap, self.cf_in_dim), dtype=torch.float32, device=self.device)
            self.comp_cf_rem: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.long, device=self.device)
            self.comp_cf_site_maj: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.long, device=self.device)
            self.comp_cf_site_maj_valid: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.bool, device=self.device)
            self.comp_cf_term_win: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.float32, device=self.device)
            self.comp_cf_term_win_valid: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.bool, device=self.device)
            self.comp_cf_opp_intent: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.long, device=self.device)
            self.comp_cf_opp_intent_valid: torch.Tensor | None = torch.zeros((k_cap,), dtype=torch.bool, device=self.device)
        else:
            self.act_cf_in = None
            self.act_cf_site_maj = None
            self.act_cf_site_maj_valid = None
            self.act_cf_armed = None
            self.comp_cf_in = None
            self.comp_cf_rem = None
            self.comp_cf_site_maj = None
            self.comp_cf_site_maj_valid = None
            self.comp_cf_term_win = None
            self.comp_cf_term_win_valid = None
            self.comp_cf_opp_intent = None
            self.comp_cf_opp_intent_valid = None

    def reset(self) -> None:
        """Clear both active episode slots and completed ring (zero host syncs)."""
        self.act_count.zero_()
        self.cur_tick.zero_()
        self.act_rew_vec.zero_()
        self.act_switch_pen.zero_()
        self.clear_completed()

    def clear_completed(self) -> None:
        """Reset completed ring pointers without touching active episodes (zero host syncs)."""
        self.comp_write_ptr.zero_()
        self.comp_count.zero_()

    @property
    def num_completed(self) -> int:
        return int(self.comp_count.item())

    @torch.no_grad()
    def record_decisions_gpu(
        self,
        trigger_mask: torch.Tensor,
        feat: torch.Tensor,
        action: torch.Tensor,
        old_logp: torch.Tensor,
        tick: torch.Tensor | int,
        *,
        is_red: torch.Tensor | None = None,
        is_rand: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        switched: torch.Tensor | None = None,
        value_baseline: torch.Tensor | None = None,
        h_det: torch.Tensor | None = None,
        h_macro_prev: torch.Tensor | None = None,
        cf_in: torch.Tensor | None = None,
        cf_site_maj: torch.Tensor | None = None,
        cf_site_maj_valid: torch.Tensor | None = None,
        cf_armed: torch.Tensor | None = None,
    ) -> None:
        """Branchlessly record triggered decisions at ``(row_idx, act_count.clamp_max(M-1))`` (zero syncs)."""
        n = self.n_rows
        trig = trigger_mask.detach().to(device=self.device, dtype=torch.bool).reshape(n)
        can_write = trig & (self.act_count < self.max_ep_decisions)
        slot = self.act_count.clamp_max(self.max_ep_decisions - 1)
        row_idx = self._row_idx

        cw1 = can_write
        cw2 = can_write.unsqueeze(-1)

        f_in = feat.detach().to(device=self.device, dtype=torch.float32).reshape(n, self.feat_dim)
        a_in = action.detach().to(device=self.device, dtype=torch.long).reshape(n)
        lp_in = old_logp.detach().to(device=self.device, dtype=torch.float32).reshape(n)
        if isinstance(tick, int):
            tick_t = torch.full((n,), int(tick), dtype=torch.long, device=self.device)
        else:
            tick_t = tick.detach().to(device=self.device, dtype=torch.long).reshape(n)

        self.act_feat[row_idx, slot] = torch.where(cw2, f_in, self.act_feat[row_idx, slot])
        self.act_action[row_idx, slot] = torch.where(cw1, a_in, self.act_action[row_idx, slot])
        self.act_old_logp[row_idx, slot] = torch.where(cw1, lp_in, self.act_old_logp[row_idx, slot])
        self.act_tick[row_idx, slot] = torch.where(cw1, tick_t, self.act_tick[row_idx, slot])

        zeros_r = torch.zeros((n, self.num_rew_comps), dtype=torch.float32, device=self.device)
        self.act_rew_vec[row_idx, slot] = torch.where(cw2, zeros_r, self.act_rew_vec[row_idx, slot])

        if switched is not None and self.switch_cost != 0.0:
            sw_b = switched.detach().to(device=self.device, dtype=torch.bool).reshape(n)
            sw_pen = torch.where(
                sw_b & (self.act_count > 0),
                torch.full((n,), -self.switch_cost, dtype=torch.float32, device=self.device),
                torch.zeros((n,), dtype=torch.float32, device=self.device),
            )
        else:
            sw_pen = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.act_switch_pen[row_idx, slot] = torch.where(cw1, sw_pen, self.act_switch_pen[row_idx, slot])

        if is_red is not None:
            ir_b = is_red.detach().to(device=self.device, dtype=torch.bool).reshape(n)
            self.act_is_red[row_idx, slot] = torch.where(cw1, ir_b, self.act_is_red[row_idx, slot])
        if is_rand is not None:
            irand_b = is_rand.detach().to(device=self.device, dtype=torch.bool).reshape(n)
            self.act_is_rand[row_idx, slot] = torch.where(cw1, irand_b, self.act_is_rand[row_idx, slot])
        else:
            zeros_ir = torch.zeros((n,), dtype=torch.bool, device=self.device)
            self.act_is_rand[row_idx, slot] = torch.where(cw1, zeros_ir, self.act_is_rand[row_idx, slot])
        if valid_mask is not None:
            vm_b = valid_mask.detach().to(device=self.device, dtype=torch.bool).reshape(n, self.num_actions)
            self.act_valid_mask[row_idx, slot] = torch.where(cw2, vm_b, self.act_valid_mask[row_idx, slot])
        else:
            ones_vm = torch.ones((n, self.num_actions), dtype=torch.bool, device=self.device)
            self.act_valid_mask[row_idx, slot] = torch.where(cw2, ones_vm, self.act_valid_mask[row_idx, slot])

        if value_baseline is not None:
            vb_f = value_baseline.detach().to(device=self.device, dtype=torch.float32).reshape(n)
        else:
            vb_f = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self.act_value_base[row_idx, slot] = torch.where(cw1, vb_f, self.act_value_base[row_idx, slot])

        if self.act_h_det is not None and h_det is not None:
            hd_in = h_det.detach().to(device=self.device, dtype=torch.float32).reshape(n, self.h_det_dim)
            self.act_h_det[row_idx, slot] = torch.where(cw2, hd_in, self.act_h_det[row_idx, slot])
        if self.act_h_macro_prev is not None and h_macro_prev is not None:
            hm_in = h_macro_prev.detach().to(device=self.device, dtype=torch.float32).reshape(n, self.macro_dim)
            self.act_h_macro_prev[row_idx, slot] = torch.where(cw2, hm_in, self.act_h_macro_prev[row_idx, slot])
        if self.act_cf_in is not None and cf_in is not None:
            cf_in_t = cf_in.detach().to(device=self.device, dtype=torch.float32).reshape(n, self.cf_in_dim)
            self.act_cf_in[row_idx, slot] = torch.where(cw2, cf_in_t, self.act_cf_in[row_idx, slot])
        if self.act_cf_site_maj is not None and cf_site_maj is not None:
            sm_t = cf_site_maj.detach().to(device=self.device, dtype=torch.long).reshape(n)
            self.act_cf_site_maj[row_idx, slot] = torch.where(cw1, sm_t, self.act_cf_site_maj[row_idx, slot])
        if self.act_cf_site_maj_valid is not None and cf_site_maj_valid is not None:
            smv_t = cf_site_maj_valid.detach().to(device=self.device, dtype=torch.bool).reshape(n)
            self.act_cf_site_maj_valid[row_idx, slot] = torch.where(cw1, smv_t, self.act_cf_site_maj_valid[row_idx, slot])
        if self.act_cf_armed is not None and cf_armed is not None:
            arm_t = cf_armed.detach().to(device=self.device, dtype=torch.bool).reshape(n)
            self.act_cf_armed[row_idx, slot] = torch.where(cw1, arm_t, self.act_cf_armed[row_idx, slot])

        self.act_count = self.act_count + can_write.long()
        self.cur_tick = torch.where(can_write, tick_t, self.cur_tick)

    @torch.no_grad()
    def add_step_rewards_gpu(
        self,
        rew_vec: torch.Tensor,
        tick: torch.Tensor | int | None = None,
    ) -> None:
        """Accumulate multi-gamma discounted primitive step rewards into the open decision slot (zero syncs)."""
        n, c = self.n_rows, self.num_rew_comps
        r_in = rew_vec.detach().to(device=self.device, dtype=torch.float32)
        if r_in.ndim == 1:
            r_mat = torch.zeros((n, c), dtype=torch.float32, device=self.device)
            r_mat[:, 0] = r_in.reshape(n)
        else:
            r_mat = r_in.reshape(n, -1)
            if r_mat.shape[1] < c:
                r_mat = F.pad(r_mat, (0, c - r_mat.shape[1]))
            elif r_mat.shape[1] > c:
                r_mat = r_mat[:, :c]

        has_open = self.act_count > 0
        last_slot = (self.act_count - 1).clamp_min(0)
        row_idx = self._row_idx
        open_tick = self.act_tick[row_idx, last_slot]

        if tick is None:
            t_cur = self.cur_tick
        elif isinstance(tick, int):
            t_cur = torch.full((n,), int(tick), dtype=torch.long, device=self.device)
        else:
            t_cur = tick.detach().to(device=self.device, dtype=torch.long).reshape(n)

        dt = (t_cur - open_tick).clamp_min(0).to(torch.float32)  # (N,)
        disc = torch.exp(dt.unsqueeze(-1) * self.log_gamma_vec.unsqueeze(0))  # (N, C)
        delta = r_mat * disc * has_open.to(torch.float32).unsqueeze(-1)
        self.act_rew_vec[row_idx, last_slot] = self.act_rew_vec[row_idx, last_slot] + delta
        if tick is None:
            self.cur_tick = self.cur_tick + has_open.long()
        else:
            self.cur_tick = torch.where(has_open, t_cur + 1, self.cur_tick)

    @torch.no_grad()
    def finish_episodes_gpu(
        self,
        done_mask_or_idx: torch.Tensor,
        rew_weights: torch.Tensor | Sequence[float] | None = None,
        *,
        term_win: torch.Tensor | None = None,
        term_win_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact multi-gamma backward SMDP returns via O(log M) reverse Hillis-Steele scan (zero syncs).

        Returns a 0-D tensor on ``self.device`` holding the number of newly flushed decisions.
        """
        n, m, c = self.n_rows, self.max_ep_decisions, self.num_rew_comps
        if done_mask_or_idx.dtype == torch.bool:
            done_mask = done_mask_or_idx.detach().to(device=self.device, dtype=torch.bool).reshape(n)
        else:
            idx_t = done_mask_or_idx.detach().to(device=self.device, dtype=torch.long).reshape(-1)
            done_mask = torch.zeros((n,), dtype=torch.bool, device=self.device)
            if idx_t.numel() > 0:
                done_mask.scatter_(0, idx_t.clamp(0, n - 1), True)

        if rew_weights is None:
            w = torch.ones((c,), dtype=torch.float32, device=self.device)
        elif isinstance(rew_weights, torch.Tensor):
            w = rew_weights.detach().to(device=self.device, dtype=torch.float32).reshape(c)
        else:
            w = torch.tensor([float(x) for x in rew_weights], dtype=torch.float32, device=self.device).reshape(c)

        slot_idx = self._slot_arange.unsqueeze(0)  # (1, M)
        cnt_col = self.act_count.unsqueeze(1)      # (N, 1)
        valid_slot = slot_idx < cnt_col            # (N, M)
        has_next = (slot_idx + 1) < cnt_col        # (N, M)

        # Build backward affine recurrence (a_j, b_j): G_j = b_j + a_j * G_{j+1}
        b_all = torch.cat([self.act_rew_vec, self.act_switch_pen.unsqueeze(-1)], dim=-1)  # (N, M, C+1)
        b_all = b_all * valid_slot.to(torch.float32).unsqueeze(-1)

        if m > 1:
            dt_next = (self.act_tick[:, 1:] - self.act_tick[:, :-1]).clamp_min(1).to(torch.float32)  # (N, M-1)
            dt_pad = F.pad(dt_next, (0, 1), value=1.0)  # (N, M)
        else:
            dt_pad = torch.ones((n, 1), dtype=torch.float32, device=self.device)

        a_all = torch.exp(dt_pad.unsqueeze(-1) * self._log_gamma_all.view(1, 1, c + 1))
        a_all = a_all * has_next.to(torch.float32).unsqueeze(-1)

        # Exact ceil(log2(M)) reverse Hillis-Steele parallel scan (6 steps for M = 64)
        step = 1
        while step < m:
            b_all = torch.cat([b_all[:, :-step] + a_all[:, :-step] * b_all[:, step:], b_all[:, -step:]], dim=1)
            if (step << 1) < m:
                a_all = torch.cat([a_all[:, :-step] * a_all[:, step:], a_all[:, -step:]], dim=1)
            step <<= 1

        g_total = (b_all[:, :, :c] * w.view(1, 1, c)).sum(dim=-1) + b_all[:, :, c]  # (N, M)

        # Sync-free scatter of valid completed slots into GPU ring via unread sentinel slot `completed_cap`
        valid_2d = done_mask.unsqueeze(1) & valid_slot  # (N, M)
        valid_flat = valid_2d.reshape(-1)               # (N * M,)
        cs = valid_flat.to(torch.long).cumsum(dim=0)
        n_new = cs[-1]
        rel_pos = cs - 1
        min_keep = (n_new - self.completed_cap).clamp_min(0)
        keep_flat = valid_flat & (rel_pos >= min_keep)
        safe_dest = torch.where(
            keep_flat,
            (self.comp_write_ptr + rel_pos) % self.completed_cap,
            self._dummy_idx,
        )

        self.comp_feat.index_copy_(0, safe_dest, self.act_feat.reshape(-1, self.feat_dim))
        self.comp_action.index_copy_(0, safe_dest, self.act_action.reshape(-1))
        self.comp_is_red.index_copy_(0, safe_dest, self.act_is_red.reshape(-1))
        self.comp_is_rand.index_copy_(0, safe_dest, self.act_is_rand.reshape(-1))
        self.comp_valid_mask.index_copy_(0, safe_dest, self.act_valid_mask.reshape(-1, self.num_actions))
        self.comp_old_logp.index_copy_(0, safe_dest, self.act_old_logp.reshape(-1))
        self.comp_value_base.index_copy_(0, safe_dest, self.act_value_base.reshape(-1))
        self.comp_return.index_copy_(0, safe_dest, g_total.reshape(-1))
        if self.comp_h_det is not None and self.act_h_det is not None:
            self.comp_h_det.index_copy_(0, safe_dest, self.act_h_det.reshape(-1, self.h_det_dim))
        if self.comp_h_macro_prev is not None and self.act_h_macro_prev is not None:
            self.comp_h_macro_prev.index_copy_(0, safe_dest, self.act_h_macro_prev.reshape(-1, self.macro_dim))
        if (
            self.comp_cf_in is not None
            and self.act_cf_in is not None
            and self.comp_cf_rem is not None
            and self.comp_cf_site_maj is not None
            and self.comp_cf_site_maj_valid is not None
            and self.comp_cf_term_win is not None
            and self.comp_cf_term_win_valid is not None
            and self.comp_cf_opp_intent is not None
            and self.comp_cf_opp_intent_valid is not None
            and self.act_cf_site_maj is not None
            and self.act_cf_site_maj_valid is not None
            and self.act_cf_armed is not None
        ):
            self.comp_cf_in.index_copy_(0, safe_dest, self.act_cf_in.reshape(-1, self.cf_in_dim))
            rem_dec = (cnt_col - 1 - slot_idx).clamp_min(0)
            self.comp_cf_rem.index_copy_(0, safe_dest, rem_dec.reshape(-1))
            self.comp_cf_site_maj.index_copy_(0, safe_dest, self.act_cf_site_maj.reshape(-1))
            self.comp_cf_site_maj_valid.index_copy_(0, safe_dest, self.act_cf_site_maj_valid.reshape(-1))

            if term_win is not None and term_win_valid is not None:
                tw_n = term_win.detach().to(device=self.device, dtype=torch.float32).reshape(n, 1).expand(n, m)
                twv_n = term_win_valid.detach().to(device=self.device, dtype=torch.bool).reshape(n, 1).expand(n, m)
            else:
                tw_n = torch.zeros((n, m), dtype=torch.float32, device=self.device)
                twv_n = torch.zeros((n, m), dtype=torch.bool, device=self.device)
            self.comp_cf_term_win.index_copy_(0, safe_dest, tw_n.reshape(-1))
            self.comp_cf_term_win_valid.index_copy_(0, safe_dest, twv_n.reshape(-1))

            # Derive realized role-aware enemy intent at each decision j from next-decision
            # (or current if last) site majority & armed state. Emits 6 of the 7 INTENT_* classes
            # {0=HOLD_SPLIT, 1=EXEC_A, 2=EXEC_B, 4=FAKE_OR_ROTATE (A<->B flip), 5=POST_PLANT_DEF,
            # 6=RETAKE}; combat-gated SPLIT_PUSH (3) remains supervised by Slice 2 decoders.
            row_2d = self._row_idx.unsqueeze(1).expand(n, m)
            nxt1 = (slot_idx + 1).clamp_max(m - 1)
            use_nxt = has_next
            sm_cur = self.act_cf_site_maj
            smv_cur = self.act_cf_site_maj_valid
            sm_fut = torch.where(use_nxt, self.act_cf_site_maj[row_2d, nxt1], sm_cur)
            smv_fut = torch.where(use_nxt, self.act_cf_site_maj_valid[row_2d, nxt1], smv_cur)
            arm_fut = torch.where(use_nxt, self.act_cf_armed[row_2d, nxt1], self.act_cf_armed)
            flipped_ab = (
                use_nxt
                & smv_cur
                & smv_fut
                & (((sm_cur == 0) & (sm_fut == 1)) | ((sm_cur == 1) & (sm_fut == 0)))
            )
            oi_site = torch.where(
                flipped_ab,
                torch.full_like(sm_fut, 4),  # INTENT_FAKE_OR_ROTATE
                torch.where(
                    sm_fut == 0,
                    torch.ones_like(sm_fut),
                    torch.where(sm_fut == 1, torch.full_like(sm_fut, 2), torch.zeros_like(sm_fut)),
                ),
            )
            armed_cls = torch.where(
                self.act_is_red,
                torch.full_like(sm_fut, 5),  # enemy engine-blue (displayed Red-T) attacker post-plant defense
                torch.full_like(sm_fut, 6),  # enemy engine-red (displayed Blue-CT) defender retake
            )
            oi_all = torch.where(arm_fut, armed_cls, oi_site)
            self.comp_cf_opp_intent.index_copy_(0, safe_dest, oi_all.reshape(-1))
            self.comp_cf_opp_intent_valid.index_copy_(0, safe_dest, smv_fut.reshape(-1))

        self.comp_write_ptr = (self.comp_write_ptr + n_new) % self.completed_cap
        self.comp_count = (self.comp_count + n_new).clamp_max(self.completed_cap)

        self.act_count = torch.where(done_mask, torch.zeros_like(self.act_count), self.act_count)
        self.cur_tick = torch.where(done_mask, torch.zeros_like(self.cur_tick), self.cur_tick)
        return n_new

    def sample_counterfactual_batch(
        self,
        device: torch.device | str | None = None,
        *,
        clear: bool = False,
    ) -> dict[str, torch.Tensor] | None:
        """Fetch completed SMDP decision batch for Slice 3 counterfactual training."""
        if self.cf_in_dim <= 0 or self.comp_cf_in is None:
            return None
        dev = self.device if device is None else torch.device(device)
        n_comp = int(self.comp_count.item())
        if n_comp < 2:
            if clear:
                self.clear_completed()
            return None
        idx = (
            self.comp_write_ptr - n_comp + torch.arange(n_comp, dtype=torch.long, device=self.device)
        ) % self.completed_cap
        assert (
            self.comp_cf_rem is not None
            and self.comp_cf_site_maj is not None
            and self.comp_cf_site_maj_valid is not None
            and self.comp_cf_term_win is not None
            and self.comp_cf_term_win_valid is not None
            and self.comp_cf_opp_intent is not None
            and self.comp_cf_opp_intent_valid is not None
        )
        r_steps = max(1, self.cf_rollout_steps)
        pos = torch.arange(n_comp, dtype=torch.long, device=self.device)
        rem = self.comp_cf_rem.index_select(0, idx)
        fut_in_list: list[torch.Tensor] = []
        fut_opt_list: list[torch.Tensor] = []
        fut_val_list: list[torch.Tensor] = []
        fut_sm_list: list[torch.Tensor] = []
        fut_smv_list: list[torch.Tensor] = []
        fut_oi_list: list[torch.Tensor] = []
        fut_oiv_list: list[torch.Tensor] = []
        for k in range(1, r_steps + 1):
            ok = (pos + k < n_comp) & (rem >= k)
            nxt_idx = (idx + k) % self.completed_cap
            fi_k = self.comp_cf_in.index_select(0, nxt_idx)
            fut_in_list.append(torch.where(ok.unsqueeze(-1), fi_k, torch.zeros_like(fi_k)))
            fo_k = self.comp_action.index_select(0, nxt_idx)
            fut_opt_list.append(torch.where(ok, fo_k, torch.zeros_like(fo_k)))
            fut_val_list.append(ok)
            fs_k = self.comp_cf_site_maj.index_select(0, nxt_idx)
            fut_sm_list.append(torch.where(ok, fs_k, torch.zeros_like(fs_k)))
            fut_smv_list.append(ok & self.comp_cf_site_maj_valid.index_select(0, nxt_idx))
            foi_k = self.comp_cf_opp_intent.index_select(0, nxt_idx)
            fut_oi_list.append(torch.where(ok, foi_k, torch.zeros_like(foi_k)))
            fut_oiv_list.append(ok & self.comp_cf_opp_intent_valid.index_select(0, nxt_idx))
        batch = {
            "cf_in": self.comp_cf_in.index_select(0, idx).to(dev),
            "is_red": self.comp_is_red.index_select(0, idx).to(dev),
            "action": self.comp_action.index_select(0, idx).to(dev),
            "smdp_return": self.comp_return.index_select(0, idx).to(dev),
            "term_win": self.comp_cf_term_win.index_select(0, idx).to(dev),
            "term_win_valid": self.comp_cf_term_win_valid.index_select(0, idx).to(dev),
            "opp_intent": self.comp_cf_opp_intent.index_select(0, idx).to(dev),
            "opp_intent_valid": self.comp_cf_opp_intent_valid.index_select(0, idx).to(dev),
            "fut_in": torch.stack(fut_in_list, dim=1).to(dev),
            "fut_opt": torch.stack(fut_opt_list, dim=1).to(dev),
            "fut_valid": torch.stack(fut_val_list, dim=1).to(dev),
            "fut_site_maj": torch.stack(fut_sm_list, dim=1).to(dev),
            "fut_site_maj_valid": torch.stack(fut_smv_list, dim=1).to(dev),
            "fut_opp_intent": torch.stack(fut_oi_list, dim=1).to(dev),
            "fut_opp_intent_valid": torch.stack(fut_oiv_list, dim=1).to(dev),
        }
        if self.macro_dim > 0 and self.comp_h_det is not None and self.comp_h_macro_prev is not None:
            batch["h_det"] = self.comp_h_det.index_select(0, idx).to(dev)
            batch["h_macro_prev"] = self.comp_h_macro_prev.index_select(0, idx).to(dev)
        if clear:
            self.clear_completed()
        return batch

    @torch.no_grad()
    def compute_smdp_advantages(
        self,
        device: torch.device | str | None = None,
        *,
        min_batch_size: int = 4,
    ) -> tuple[int, torch.Tensor | None, float]:
        """Compute global z-scored advantages across all completed SMDP decisions without clearing."""
        dev = self.device if device is None else torch.device(device)
        n_comp = int(self.comp_count.item())
        if n_comp < max(2, int(min_batch_size)):
            return n_comp, None, 0.0
        idx = (
            self.comp_write_ptr - n_comp + torch.arange(n_comp, dtype=torch.long, device=self.device)
        ) % self.completed_cap
        val_base = self.comp_value_base.index_select(0, idx).to(dev)
        rets = self.comp_return.index_select(0, idx).to(dev)
        is_pol = (~self.comp_is_rand.index_select(0, idx)).to(dev)
        n_pol = int(is_pol.sum().item())
        if n_pol < max(2, int(min_batch_size)):
            return n_comp, None, 0.0
        raw_adv = rets - val_base
        raw_pol = raw_adv[is_pol]
        adv_mean = raw_pol.mean()
        adv_std = raw_pol.std(unbiased=False)
        adv = torch.where(
            is_pol & (adv_std > 1e-4),
            (raw_adv - adv_mean) / adv_std.clamp_min(1e-4),
            torch.zeros_like(raw_adv),
        )
        return n_comp, adv, float(adv_std.detach().item())

    def compute_smdp_ppo_loss(
        self,
        manager: nn.Module,
        device: torch.device | str | None = None,
        *,
        macro_mingru: BoundedMacroMinGRUCell | None = None,
        macro_mingru_grad_scale: float = 0.25,
        cf_planner: nn.Module | None = None,
        cf_grad_scale: float = 0.25,
        clip_eps: float = 0.2,
        vtrace_c: float = 1.0,
        ent_coef: float = 0.01,
        diversity_coef: float = 0.0,
        min_eff_regions: float = 4.0,
        min_batch_size: int = 4,
        indices: torch.Tensor | None = None,
        adv_precomputed: torch.Tensor | None = None,
        use_ppo_clip: bool = False,
        clear: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute PPO-clipped + V-trace-guarded SMDP loss with critic baseline & optional diversity hinge."""
        dev = self.device if device is None else torch.device(device)
        n_comp = int(self.comp_count.item())
        min_bsz = max(2, int(min_batch_size))
        if n_comp < min_bsz:
            return torch.zeros((), device=dev), {
                "n_macro_steps": 0.0,
                "macro_ent": 0.0,
                "macro_pg_loss": 0.0,
                "macro_marg_ent": 0.0,
                "macro_eff_regions": 0.0,
                "macro_active_regions": 0.0,
                "macro_adv_std": 0.0,
                "macro_approx_kl": 0.0,
            }

        idx = (
            self.comp_write_ptr - n_comp + torch.arange(n_comp, dtype=torch.long, device=self.device)
        ) % self.completed_cap
        if indices is not None:
            sel_local = indices.to(device=self.device, dtype=torch.long)
            if sel_local.numel() == 0:
                return torch.zeros((), device=dev), {
                    "n_macro_steps": 0.0,
                    "macro_ent": 0.0,
                    "macro_pg_loss": 0.0,
                    "macro_marg_ent": 0.0,
                    "macro_eff_regions": 0.0,
                    "macro_active_regions": 0.0,
                    "macro_adv_std": 0.0,
                    "macro_approx_kl": 0.0,
                }
            idx_sel = idx.index_select(0, sel_local)
        else:
            sel_local = None
            idx_sel = idx

        # Exclude uniform exploration (o perp s) decisions from coach PPO/entropy/KL updates
        # while keeping them in the completed ring so CF transitions (dt, fut_in, fut_opt) stay exact.
        is_pol_sel = ~self.comp_is_rand.index_select(0, idx_sel)
        if not bool(is_pol_sel.all().item()):
            if int(is_pol_sel.sum().item()) < min_bsz:
                if clear and indices is None:
                    self.clear_completed()
                return torch.zeros((), device=dev), {
                    "n_macro_steps": 0.0,
                    "macro_ent": 0.0,
                    "macro_pg_loss": 0.0,
                    "macro_marg_ent": 0.0,
                    "macro_eff_regions": 0.0,
                    "macro_active_regions": 0.0,
                    "macro_adv_std": 0.0,
                    "macro_approx_kl": 0.0,
                }
            idx_sel = idx_sel[is_pol_sel]
            sel_local = (
                sel_local[is_pol_sel]
                if sel_local is not None
                else torch.nonzero(is_pol_sel, as_tuple=False).squeeze(-1)
            )

        feats = self.comp_feat.index_select(0, idx_sel).to(dev)
        actions = self.comp_action.index_select(0, idx_sel).to(dev)
        is_red = self.comp_is_red.index_select(0, idx_sel).to(dev)
        valid_mask = self.comp_valid_mask.index_select(0, idx_sel).to(dev)
        old_lp = self.comp_old_logp.index_select(0, idx_sel).to(dev)
        val_base = self.comp_value_base.index_select(0, idx_sel).to(dev)
        rets = self.comp_return.index_select(0, idx_sel).to(dev)

        raw_adv = rets - val_base
        adv_std = raw_adv.std(unbiased=False)
        if adv_precomputed is not None:
            adv_src = adv_precomputed.to(dev)
            adv = adv_src.index_select(0, sel_local.to(dev)) if sel_local is not None else adv_src
        else:
            adv = torch.where(
                adv_std > 1e-4,
                (raw_adv - raw_adv.mean()) / adv_std.clamp_min(1e-4),
                torch.zeros_like(raw_adv),
            )

        # Optional bounded PPO gradient flow into macro_mingru without keeping 700-tick rollout graphs
        gs = float(macro_mingru_grad_scale)
        if (
            macro_mingru is not None
            and gs > 0.0
            and self.macro_dim > 0
            and self.comp_h_det is not None
            and self.comp_h_macro_prev is not None
        ):
            h_det = self.comp_h_det.index_select(0, idx_sel).to(dev)
            h_macro_prev = self.comp_h_macro_prev.index_select(0, idx_sel).to(dev)
            z_macro_live, _ = macro_mingru.step(h_det, h_macro_prev)
            z_live_f = z_macro_live.float()
            z_macro_in = z_live_f * gs + z_live_f.detach() * (1.0 - gs)
            start = self.h_det_dim
            end = start + self.macro_dim
            if end <= feats.shape[-1]:
                parts = [feats[:, :start], z_macro_in]
                if end < feats.shape[-1]:
                    parts.append(feats[:, end:])
                feats = torch.cat(parts, dim=-1)

        logits = manager.logits_for_side(feats, is_red).float()
        if (
            cf_planner is not None
            and getattr(cf_planner, "to_macro", None) is not None
            and self.comp_cf_in is not None
            and self.cf_in_dim > 0
        ):
            cf_in_b = self.comp_cf_in.index_select(0, idx_sel).to(dev)
            # Detach cf_summary before to_macro so SMDP policy gradients train to_macro
            # without pulling HL-Gauss calibrated Q^M_dist / win_gemm / M off calibration.
            # grad_scale=1.0 because cf_in is detached and detach_summary=True blocks PG
            # from entering state_enc; cf_grad_scale acts on live z_macro in cf_aux instead.
            del cf_grad_scale
            cf_out = cf_planner(cf_in_b, is_red, grad_scale=1.0, detach_summary=True)
            if cf_out.get("macro_logit_bias") is not None:
                logits = logits + cf_out["macro_logit_bias"].float()

        has_valid = valid_mask.any(dim=-1, keepdim=True)
        vm_safe = torch.where(has_valid, valid_mask, torch.ones_like(valid_mask))
        masked_logits = logits.masked_fill(~vm_safe, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        new_lp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        probs = log_probs.exp() * vm_safe.to(log_probs.dtype)
        entropy = -(probs * torch.where(vm_safe, log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()

        marg_p = probs.mean(dim=0).clamp_min(1e-8)
        marg_ent = -(marg_p * marg_p.log()).sum()
        eff_regions = marg_ent.exp()
        active_regions = (marg_p > 0.02).to(torch.float32).sum()

        log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
        ratio = log_ratio.exp()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        if use_ppo_clip:
            pg_loss = -torch.minimum(surr1, surr2).mean()
        else:
            rho_bar = ratio.detach().clamp(max=float(vtrace_c))
            pg_loss = -(torch.minimum(surr1, surr2) * (rho_bar / ratio.detach().clamp_min(1e-6))).mean()
        loss = pg_loss - float(ent_coef) * entropy
        if float(diversity_coef) > 0.0:
            target_h = math.log(max(2.5, float(min_eff_regions)))
            loss = loss + float(diversity_coef) * F.relu(target_h - marg_ent).pow(2)

        stats = {
            "n_macro_steps": float(idx_sel.numel()),
            "macro_ent": float(entropy.detach().item()),
            "macro_pg_loss": float(pg_loss.detach().item()),
            "macro_marg_ent": float(marg_ent.detach().item()),
            "macro_eff_regions": float(eff_regions.detach().item()),
            "macro_active_regions": float(active_regions.detach().item()),
            "macro_adv_std": float(adv_std.detach().item()),
            "macro_approx_kl": float(approx_kl.detach().item()),
        }
        if clear:
            self.clear_completed()
        return loss, stats


class OptionTrajectoryDiscriminator(nn.Module):
    """Game-agnostic Tier-2 DIAYN-style trajectory discriminator ``q(o | summary, side)``.

    Contains zero shooter-specific terms: any game's Layer-1 adapter can feed an arbitrary
    ``in_dim`` trajectory-delta summary vector (canonical action latents, state deltas, or
    site-canonical formation deltas) to verify that the low-level policy behaves differently
    under each coach option ``o in 0..num_options-1``.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_options: int = MACRO_NUM_OPTIONS,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_options = int(num_options)
        if self.in_dim < 1 or self.hidden_dim < 1 or self.num_options < 2:
            raise ValueError(
                f"OptionTrajectoryDiscriminator needs in_dim>=1, hidden_dim>=1, num_options>=2; "
                f"got ({self.in_dim}, {self.hidden_dim}, {self.num_options})"
            )
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(self.in_dim, self.hidden_dim)),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(self.hidden_dim, 2 * self.num_options), std=0.01),
        )

    def logits_for_side(self, summary: torch.Tensor, is_red: torch.Tensor) -> torch.Tensor:
        """Return ``(..., num_options)`` option logits sliced by side (0=Blue, 1=Red)."""
        raw = self.net(summary)
        blue_logits = raw[..., : self.num_options]
        red_logits = raw[..., self.num_options :]
        return torch.where(is_red.bool().unsqueeze(-1), red_logits, blue_logits)


def _squad_mean_and_spread(
    pos_xy: torch.Tensor, alive: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(centroid (N, 2), spread_m (N,), alive_frac (N,))`` safely masking dead/non-finite slots."""
    al_b = alive.bool()
    al_f = al_b.to(dtype=pos_xy.dtype)
    safe_pos = torch.where(al_b.unsqueeze(-1), pos_xy, torch.zeros_like(pos_xy))
    cnt = al_f.sum(dim=1)
    denom = cnt.clamp_min(1.0)
    centroid = safe_pos.sum(dim=1) / denom.unsqueeze(-1)
    diff_sq = torch.where(al_b, ((safe_pos - centroid.unsqueeze(1)) ** 2).sum(dim=-1), torch.zeros_like(al_f))
    spread = torch.sqrt((diff_sq.sum(dim=1) / denom).clamp_min(0.0))
    alive_frac = cnt / max(float(pos_xy.shape[1]), 1.0)
    return centroid, spread, alive_frac


def build_tactiswarm_option_mi_features(
    pos_cur_m: torch.Tensor,
    pos_start_m: torch.Tensor,
    spread_start_m: torch.Tensor,
    da_start_m: torch.Tensor,
    db_start_m: torch.Tensor,
    site_a_xy_m: torch.Tensor,
    site_b_xy_m: torch.Tensor,
    alive_cur: torch.Tensor,
    elapsed_ticks: torch.Tensor,
    *,
    disp_scale_m: float = 32.0,
    horizon_ticks: float = 120.0,
) -> torch.Tensor:
    """Layer-1 TactiSwarm adapter producing a 7-d D4/translation-invariant formation delta.

    Features (zero hardcoded waypoints, zero absolute coordinates, zero map IDs, no raw alive count):
    ``[du_AB, |dv_perp|, dA_prog, dB_prog, spread_cur, spread_delta, elapsed_norm]``.
    Uses ``|dv_perp|`` so mirror reflections (D4 flips) leave the vector invariant, and omits
    ``alive_frac`` so the discriminator cannot cheat by classifying casualty rates.
    """
    cent_cur, spread_cur, alive_frac = _squad_mean_and_spread(pos_cur_m.float(), alive_cur)
    cent_start = pos_start_m.float()
    any_alive = alive_frac > 0.0
    cent_cur = torch.where(any_alive.unsqueeze(-1), cent_cur, cent_start)
    ab = site_b_xy_m.float() - site_a_xy_m.float()
    ab_norm = torch.linalg.norm(ab, dim=-1, keepdim=True).clamp_min(1e-4)
    u_ab = ab / ab_norm
    v_perp = torch.stack((-u_ab[:, 1], u_ab[:, 0]), dim=-1)
    dp = cent_cur - cent_start
    inv_s = 1.0 / max(float(disp_scale_m), 1e-4)
    du_ab = ((dp * u_ab).sum(dim=-1) * inv_s).clamp(-2.0, 2.0)
    dv_perp = ((dp * v_perp).sum(dim=-1).abs() * inv_s).clamp(0.0, 2.0)
    da_cur = torch.linalg.norm(cent_cur - site_a_xy_m.float(), dim=-1)
    db_cur = torch.linalg.norm(cent_cur - site_b_xy_m.float(), dim=-1)
    da_prog = ((da_start_m.float() - da_cur) * inv_s).clamp(-2.0, 2.0)
    db_prog = ((db_start_m.float() - db_cur) * inv_s).clamp(-2.0, 2.0)
    sp_cur_n = torch.where(any_alive, (spread_cur / 16.0).clamp(0.0, 3.0), torch.zeros_like(spread_cur))
    sp_delta_n = torch.where(
        any_alive, ((spread_cur - spread_start_m.float()) / 16.0).clamp(-2.0, 2.0), torch.zeros_like(spread_cur)
    )
    el_n = (elapsed_ticks.float() / max(float(horizon_ticks), 1.0)).clamp(0.0, 1.0)
    return torch.stack((du_ab, dv_perp, da_prog, db_prog, sp_cur_n, sp_delta_n, el_n), dim=-1)


@torch.no_grad()
def step_tactiswarm_option_mi_tracker(
    pos_prev_m: torch.Tensor,
    al_prev: torch.Tensor,
    pos_next_m: torch.Tensor,
    al_next: torch.Tensor,
    sa_m: torch.Tensor,
    sb_m: torch.Tensor,
    switched: torch.Tensor,
    done: torch.Tensor,
    init_sq: torch.Tensor,
    prev_alive_mask: torch.Tensor,
    start_pos: torch.Tensor,
    start_spread: torch.Tensor,
    start_da: torch.Tensor,
    start_db: torch.Tensor,
    opt_ticks: torch.Tensor,
    *,
    min_ticks: int = 20,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Advance the per-squad option-MI formation tracker using exact post-action ``s_{t+1}``.

    - On ``(~init_sq) | switched``: anchor to pre-action ``s_t`` (alive roster ``al_prev``) and reset timer.
    - On mid-option roster change (``al_next != prev_alive_mask`` without switch): re-anchor directly to
      the post-death/post-change **survivor** roster ``s_{t+1}`` and reset timer so subsequent valid ticks
      measure pure survivor motion with zero death-induced centroid/spread discontinuity.
    - Returns ``(feat, valid, new_init, new_prev_alive_mask, new_start_pos, new_start_spread, new_start_da, new_start_db, new_opt_ticks)``.
    """
    sw_b = switched.bool()
    done_b = done.bool()
    reset_timer = (~init_sq.bool()) | sw_b
    roster_changed = (al_next.bool() != prev_alive_mask.bool()).any(dim=1)
    roster_changed_step = (al_next.bool() != al_prev.bool()).any(dim=1)
    reanchor_next = torch.where(reset_timer, roster_changed_step, roster_changed)

    cent_p, sp_p, al_frac_p = _squad_mean_and_spread(pos_prev_m.float(), al_prev.bool())
    cent_n, sp_n, al_frac_n = _squad_mean_and_spread(pos_next_m.float(), al_next.bool())
    da_p = torch.linalg.norm(cent_p - sa_m.float(), dim=-1)
    db_p = torch.linalg.norm(cent_p - sb_m.float(), dim=-1)
    da_n = torch.linalg.norm(cent_n - sa_m.float(), dim=-1)
    db_n = torch.linalg.norm(cent_n - sb_m.float(), dim=-1)

    new_start_pos = torch.where(reset_timer.unsqueeze(-1), cent_p, start_pos)
    new_start_sp = torch.where(reset_timer, sp_p, start_spread)
    new_start_da = torch.where(reset_timer, da_p, start_da)
    new_start_db = torch.where(reset_timer, db_p, start_db)

    new_start_pos = torch.where(reanchor_next.unsqueeze(-1), cent_n, new_start_pos)
    new_start_sp = torch.where(reanchor_next, sp_n, new_start_sp)
    new_start_da = torch.where(reanchor_next, da_n, new_start_da)
    new_start_db = torch.where(reanchor_next, db_n, new_start_db)

    # Effective ticks after this action: 0 on post-death re-anchor (next tick starts fresh at 1),
    # and old_ticks + 1 on normal/switch transitions.
    eff_ticks = torch.where(
        reanchor_next,
        torch.zeros_like(opt_ticks),
        torch.where(reset_timer, torch.zeros_like(opt_ticks), opt_ticks) + 1,
    )
    feat = build_tactiswarm_option_mi_features(
        pos_next_m,
        new_start_pos,
        new_start_sp,
        new_start_da,
        new_start_db,
        sa_m,
        sb_m,
        al_next.bool(),
        eff_ticks,
    )
    valid = (eff_ticks >= int(min_ticks)) & (al_frac_n > 0.0) & (~reanchor_next) & (~done_b)
    new_init = ((init_sq.bool() | reset_timer | reanchor_next) & ((al_frac_p > 0.0) | (al_frac_n > 0.0))) & (~done_b)
    new_prev_mask = torch.where(done_b.unsqueeze(-1), torch.zeros_like(al_next.bool()), al_next.bool())
    return feat, valid, new_init, new_prev_mask, new_start_pos, new_start_sp, new_start_da, new_start_db, eff_ticks


@torch.no_grad()
def update_option_prior_ema(
    prior_ema: torch.Tensor,
    options: torch.Tensor,
    is_red: torch.Tensor,
    valid: torch.Tensor,
    *,
    momentum: float = 0.9,
) -> torch.Tensor:
    """Update side-specific empirical option prior ``prior_ema (2, K)`` in-place-safe fashion."""
    m = float(momentum)
    if not math.isfinite(m) or not (0.0 <= m <= 1.0):
        raise ValueError(f"momentum must be in [0, 1], got {momentum!r}")
    out = prior_ema.clone().float()
    k = out.shape[1]
    opts = options.long().clamp(0, k - 1)
    red_b = is_red.bool()
    val_b = valid.bool()
    for side in (0, 1):
        sel = val_b & (red_b if side == 1 else ~red_b)
        cnt = int(sel.sum().item())
        if cnt > 0:
            hist = torch.bincount(opts[sel], minlength=k).to(dtype=out.dtype, device=out.device) / float(cnt)
            out[side] = m * out[side] + (1.0 - m) * hist
    return out


@torch.no_grad()
def compute_diayn_option_rewards(
    logits_side: torch.Tensor,
    options: torch.Tensor,
    is_red: torch.Tensor,
    prior_ema: torch.Tensor,
    *,
    min_prior: float = 1e-3,
    clamp_abs: float = 2.0,
) -> torch.Tensor:
    """Compute bounded DIAYN intrinsic reward ``log q(o | summary, side) - log p_ema(o | side)``.

    Subtracting the empirical side-specific prior ``p_ema`` ensures collapsing onto a single
    option (even if ``q(o | summary) == 1.0``) yields exact ``0.0`` free reward.
    """
    k = logits_side.shape[-1]
    opts = options.long().clamp(0, k - 1)
    log_q = F.log_softmax(logits_side.float(), dim=-1).gather(-1, opts.unsqueeze(-1)).squeeze(-1)
    side_idx = is_red.long().clamp(0, 1)
    p_row = prior_ema.float().clamp_min(float(min_prior))[side_idx, opts]
    r_mi = log_q - torch.log(p_row)
    return r_mi.clamp(-float(clamp_abs), float(clamp_abs))


@torch.no_grad()
def compute_option_mi_advantages(
    rewards_sq: torch.Tensor,
    done_sq: torch.Tensor,
    switched_sq: torch.Tensor,
    alive_st: torch.Tensor,
    is_red_st: torch.Tensor,
    *,
    team_size: int,
    gamma: float = 0.99,
    active_sq: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal backward discounted MI return-to-go per option window, zero-mean unit-std per side.

    ``rewards_sq[t]`` must be scored on the realized *next* state ``s_{t+1}`` caused by ``a_t``.
    Returns propagate backward to earlier actions inside the same option window and stop cleanly
    at ``done_sq[t]`` (episode boundary), ``switched_sq[t + 1]`` (option change before ``a_{t+1}``),
    and the end of the rollout (truncated without bootstrap).
    When ``active_sq`` ``(T, n_squads)`` is supplied (e.g., ``buf_mi_is_rand`` for randomized
    windows, not post-``min_ticks`` reward mask), excluded ticks stay strictly ``0.0`` and do not
    participate in per-side mean/std normalization.
    Per-side mean/std normalization over active alive ticks keeps ``macro_option_mi_coef`` in unit-std
    task-advantage units regardless of option window length or ``gamma``.
    """
    t_len, n_squads = rewards_sq.shape
    ret_sq = torch.zeros_like(rewards_sq, dtype=torch.float32)
    running = torch.zeros((n_squads,), dtype=torch.float32, device=rewards_sq.device)
    g = float(gamma)
    for t in range(t_len - 1, -1, -1):
        if t + 1 < t_len:
            cont = (~done_sq[t].bool()) & (~switched_sq[t + 1].bool())
            running = rewards_sq[t].float() + g * cont.to(torch.float32) * running
        else:
            running = rewards_sq[t].float()
        ret_sq[t] = running
    adv_st = ret_sq.unsqueeze(2).expand(-1, -1, int(team_size)).reshape(t_len, n_squads * int(team_size))
    al_b = alive_st.bool()
    if active_sq is not None:
        act_st = (
            active_sq.bool()
            .unsqueeze(2)
            .expand(-1, -1, int(team_size))
            .reshape(t_len, n_squads * int(team_size))
        )
        active_b = al_b & act_st
    else:
        active_b = al_b
    adv_st = torch.where(active_b, adv_st, torch.zeros_like(adv_st))
    # Zero-mean, unit-std normalize per side across active alive ticks so MI never overwhelms
    # task advantage or leaks opposite-sign bias onto excluded policy-selected ticks.
    red_b = is_red_st.bool().unsqueeze(0)
    for side_m in (~red_b, red_b):
        sel_m = active_b & side_m
        sel_f = sel_m.to(torch.float32)
        cnt = sel_f.sum()
        if float(cnt.item()) > 0.0:
            mean = (adv_st * sel_f).sum() / cnt
            var = (((adv_st - mean) * sel_f).pow(2).sum() / cnt).clamp_min(0.0)
            std = torch.sqrt(var)
            centered = adv_st - mean
            # Floor denominator at 0.25 so near-zero init/untrained discriminator noise is not
            # amplified to unit-variance N(0, 1) noise in the policy gradient.
            normed = torch.where(std > 1e-4, centered / std.clamp_min(0.25), centered)
            adv_st = torch.where(sel_m, normed, adv_st)
    return adv_st


def compute_option_potential(
    pos_xy: np.ndarray,
    site_a_xy: np.ndarray,
    site_b_xy: np.ndarray,
    option_id: np.ndarray,
    is_red: np.ndarray,
    tick_norm: np.ndarray,
    armed_site: np.ndarray,
    alive: np.ndarray,
    done: np.ndarray,
) -> np.ndarray:
    """Compute switch-safe option shaping potential ``Phi(s, o)`` with ``Phi(terminal) == 0``.

    Supports explicit two-phase waypoints for ``FAKE_A_ROT_B`` (phase 1: approach Site A until
    ``tick_norm >= 0.17``; phase 2: rotate to Site B) and ``FAKE_B_ROT_A`` (exact mirror).

    Args:
        pos_xy: ``(E, T, 2)`` world coords in meters.
        site_a_xy, site_b_xy: ``(E, 2)`` site world coords in meters.
        option_id: ``(E,)`` int option index ``0..7``.
        is_red: ``(E,)`` bool (True for engine-red / displayed Blue-CT Defense, False for engine-blue / displayed Red-T Offense).
        tick_norm: ``(E,)`` float in ``[0, 1]``.
        armed_site: ``(E,)`` int (0=none, 1=A, 2=B).
        alive: ``(E, T)`` bool.
        done: ``(E,)`` bool.
    Returns:
        ``(E, T)`` float32 potential (strictly ``0.0`` where ``done`` or dead).
    """
    e_sz, t_sz, _ = pos_xy.shape
    da = np.hypot(pos_xy[..., 0] - site_a_xy[:, None, 0], pos_xy[..., 1] - site_a_xy[:, None, 1])
    db = np.hypot(pos_xy[..., 0] - site_b_xy[:, None, 0], pos_xy[..., 1] - site_b_xy[:, None, 1])
    mid_xy = 0.5 * (site_a_xy + site_b_xy)
    dmid = np.hypot(pos_xy[..., 0] - mid_xy[:, None, 0], pos_xy[..., 1] - mid_xy[:, None, 1])

    opt = option_id[:, None]  # (E, 1)
    red = is_red[:, None]
    tn = np.asarray(tick_norm, dtype=np.float32)[:, None]
    arm = armed_site[:, None]
    slot_even = (np.arange(t_sz)[None, :] & 1) == 0

    # Target distance by side & option
    # Blue: 0=EXEC_A, 1=EXEC_B, 2=SPLIT_A_MID, 3=SPLIT_B_MID, 4=FAKE_A_ROT_B, 5=FAKE_B_ROT_A, 6=DEFAULT_SPREAD, 7=POSTPLANT_HOLD
    d_blue = np.minimum(da, db)
    d_blue = np.where(opt == 0, da, d_blue)
    d_blue = np.where(opt == 1, db, d_blue)
    d_blue = np.where(opt == 2, np.where(slot_even, da, dmid), d_blue)
    d_blue = np.where(opt == 3, np.where(slot_even, db, dmid), d_blue)
    # Two-phase fake waypoints: phase 1 (tn < 0.17) approach fake site; phase 2 rotate to real site
    fake_p2 = tn >= np.float32(0.17)
    d_blue = np.where(opt == 4, np.where(fake_p2, db, da), d_blue)
    d_blue = np.where(opt == 5, np.where(fake_p2, da, db), d_blue)
    d_blue = np.where(opt == 6, np.where(slot_even, da, db), d_blue)
    d_armed = np.where(arm == 2, db, np.where(arm == 1, da, np.minimum(da, db)))
    d_blue = np.where(opt == 7, d_armed, d_blue)

    # Red: 0=SPLIT_HOLD, 1=STACK_A, 2=STACK_B, 3=PUSH_MID, 4=ROTATE_A, 5=ROTATE_B, 6=SYNC_RETAKE, 7=SAVE_HOLD
    d_red = np.where(slot_even, da, db)
    d_red = np.where(opt == 1, da, d_red)
    d_red = np.where(opt == 2, db, d_red)
    d_red = np.where(opt == 3, dmid, d_red)
    d_red = np.where(opt == 4, da, d_red)
    d_red = np.where(opt == 5, db, d_red)
    d_red = np.where(opt == 6, d_armed, d_red)
    d_red = np.where(opt == 7, np.minimum(da, db), d_red)

    dist = np.where(red, d_red, d_blue)
    # Bounded normalized potential in [0, 1]: closer to option waypoint -> higher potential
    phi = np.clip(1.0 - dist / 64.0, 0.0, 1.0).astype(np.float32)
    valid = alive.astype(bool) & (~done[:, None].astype(bool))
    return np.where(valid, phi, np.float32(0.0))


def compute_option_shaping(
    pos_prev: np.ndarray,
    pos_next: np.ndarray,
    site_a_xy: np.ndarray,
    site_b_xy: np.ndarray,
    option_active: np.ndarray,
    is_red: np.ndarray,
    tick_norm_prev: np.ndarray,
    tick_norm_next: np.ndarray,
    armed_prev: np.ndarray,
    armed_next: np.ndarray,
    alive_prev: np.ndarray,
    alive_next: np.ndarray,
    done: np.ndarray,
    *,
    gamma: float = 0.997,
    coef: float = 0.05,
    switched: np.ndarray | None = None,
) -> np.ndarray:
    """Switch-safe telescoping PBRS option shaping using active ``option_active`` with ``Phi(terminal) == 0``.

    Evaluates ``gamma * Phi(s_{t+1}, o_t, t_{t+1}) - Phi(s_t, o_t, t_t)`` under the active option
    ``o_t`` (so ``t == 0`` immediately shapes toward the chosen option) and zeros out mid-episode
    switch ticks (``switched == True``) to eliminate switch-boundary potential impulses.
    Transitions across the ``tick_norm == 0.17`` phase boundary on fake options are intentionally
    kept so dynamic-potential PBRS telescopes instead of leaking free double-leg credit.
    """
    phi_prev = compute_option_potential(
        pos_prev, site_a_xy, site_b_xy, option_active, is_red,
        tick_norm_prev, armed_prev, alive_prev, np.zeros_like(done, dtype=bool),
    )
    phi_next = compute_option_potential(
        pos_next, site_a_xy, site_b_xy, option_active, is_red,
        tick_norm_next, armed_next, alive_next, done,
    )
    # Zero shaping on already-dead agents at s_t and mid-episode switch ticks.
    active_mask = alive_prev.astype(bool)
    if switched is not None:
        active_mask = active_mask & (~np.asarray(switched, dtype=bool)[:, None])
    delta = np.where(active_mask, float(gamma) * phi_next - phi_prev, np.float32(0.0))
    return (float(coef) * delta).astype(np.float32)


def compute_option_potential_torch(
    pos_xy: torch.Tensor,
    site_a_xy: torch.Tensor,
    site_b_xy: torch.Tensor,
    option_id: torch.Tensor,
    is_red: torch.Tensor,
    tick_norm: torch.Tensor,
    armed_site: torch.Tensor,
    alive: torch.Tensor,
    done: torch.Tensor,
    *,
    geo_dist_a: torch.Tensor | None = None,
    geo_dist_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch GPU counterpart to ``compute_option_potential`` (optional geodesic BFS distances in meters)."""
    e_sz, t_sz, _ = pos_xy.shape
    device = pos_xy.device
    px = pos_xy[..., 0].float()
    py = pos_xy[..., 1].float()
    sa = site_a_xy.float()
    sb = site_b_xy.float()

    da = (
        geo_dist_a.float()
        if geo_dist_a is not None
        else torch.hypot(px - sa[:, None, 0], py - sa[:, None, 1])
    )
    db = (
        geo_dist_b.float()
        if geo_dist_b is not None
        else torch.hypot(px - sb[:, None, 0], py - sb[:, None, 1])
    )
    mid_xy = 0.5 * (sa + sb)
    dmid = torch.hypot(px - mid_xy[:, None, 0], py - mid_xy[:, None, 1])

    opt = option_id.long().unsqueeze(1)  # (E, 1)
    red = is_red.bool().unsqueeze(1)
    tn = tick_norm.float().unsqueeze(1)
    arm = armed_site.long().unsqueeze(1)
    slot_even = (torch.arange(t_sz, device=device, dtype=torch.long).unsqueeze(0) & 1) == 0

    d_min = torch.minimum(da, db)
    d_blue = d_min
    d_blue = torch.where(opt == 0, da, d_blue)
    d_blue = torch.where(opt == 1, db, d_blue)
    d_blue = torch.where(opt == 2, torch.where(slot_even, da, dmid), d_blue)
    d_blue = torch.where(opt == 3, torch.where(slot_even, db, dmid), d_blue)
    fake_p2 = tn >= 0.17
    d_blue = torch.where(opt == 4, torch.where(fake_p2, db, da), d_blue)
    d_blue = torch.where(opt == 5, torch.where(fake_p2, da, db), d_blue)
    d_blue = torch.where(opt == 6, torch.where(slot_even, da, db), d_blue)
    d_armed = torch.where(arm == 2, db, torch.where(arm == 1, da, d_min))
    d_blue = torch.where(opt == 7, d_armed, d_blue)

    d_red = torch.where(slot_even, da, db)
    d_red = torch.where(opt == 1, da, d_red)
    d_red = torch.where(opt == 2, db, d_red)
    d_red = torch.where(opt == 3, dmid, d_red)
    d_red = torch.where(opt == 4, da, d_red)
    d_red = torch.where(opt == 5, db, d_red)
    d_red = torch.where(opt == 6, d_armed, d_red)
    d_red = torch.where(opt == 7, d_min, d_red)

    dist = torch.where(red, d_red, d_blue)
    phi = (1.0 - dist / 64.0).clamp(0.0, 1.0)
    valid = alive.bool() & (~done.bool().unsqueeze(1))
    return torch.where(valid, phi, torch.zeros_like(phi))


def compute_option_shaping_torch(
    pos_prev: torch.Tensor,
    pos_next: torch.Tensor,
    site_a_xy: torch.Tensor,
    site_b_xy: torch.Tensor,
    option_active: torch.Tensor,
    is_red: torch.Tensor,
    tick_norm_prev: torch.Tensor,
    tick_norm_next: torch.Tensor,
    armed_prev: torch.Tensor,
    armed_next: torch.Tensor,
    alive_prev: torch.Tensor,
    alive_next: torch.Tensor,
    done: torch.Tensor,
    *,
    gamma: float = 0.997,
    coef: float = 0.05,
    switched: torch.Tensor | None = None,
    geo_dist_a_prev: torch.Tensor | None = None,
    geo_dist_b_prev: torch.Tensor | None = None,
    geo_dist_a_next: torch.Tensor | None = None,
    geo_dist_b_next: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-GPU switch-safe telescoping PBRS option shaping matching ``compute_option_shaping``."""
    zero_done = torch.zeros_like(done, dtype=torch.bool)
    phi_prev = compute_option_potential_torch(
        pos_prev,
        site_a_xy,
        site_b_xy,
        option_active,
        is_red,
        tick_norm_prev,
        armed_prev,
        alive_prev,
        zero_done,
        geo_dist_a=geo_dist_a_prev,
        geo_dist_b=geo_dist_b_prev,
    )
    phi_next = compute_option_potential_torch(
        pos_next,
        site_a_xy,
        site_b_xy,
        option_active,
        is_red,
        tick_norm_next,
        armed_next,
        alive_next,
        done,
        geo_dist_a=geo_dist_a_next,
        geo_dist_b=geo_dist_b_next,
    )
    # Keep tick_norm == 0.17 transitions unmasked so dynamic-potential PBRS telescopes exactly.
    active_mask = alive_prev.bool()
    if switched is not None:
        active_mask = active_mask & (~switched.bool().unsqueeze(1))
    delta = torch.where(active_mask, float(gamma) * phi_next - phi_prev, torch.zeros_like(phi_prev))
    return float(coef) * delta


# ---------------------------------------------------------------------------
# Slice 4.3b — 1 Hz (20-Tick Latched) 4-Bit Macro VQ-Radio
# ---------------------------------------------------------------------------


@dataclass
class MacroRadioBusState:
    """Latched 1 Hz (20-tick) macro intent bus state per env/agent."""

    latched_emb: torch.Tensor    # (E, T, 16)
    latched_code: torch.Tensor   # (E, T) long in 0..15
    latched_xy: torch.Tensor     # (E, T, 2) meters
    latched_alive: torch.Tensor  # (E, T) bool
    latched_team: torch.Tensor   # (E, T) long
    timer: torch.Tensor          # (E, T) long ticks since last macro broadcast
    has_prev: torch.Tensor       # (E,) bool

    def reset_where(self, done_env_mask: torch.Tensor) -> "MacroRadioBusState":
        m = done_env_mask.bool().view(-1)
        keep_3 = (~m).view(-1, 1, 1)
        keep_2 = (~m).view(-1, 1)
        return MacroRadioBusState(
            latched_emb=self.latched_emb * keep_3.to(self.latched_emb.dtype),
            latched_code=self.latched_code * keep_2.to(self.latched_code.dtype),
            latched_xy=self.latched_xy * keep_3.to(self.latched_xy.dtype),
            latched_alive=self.latched_alive & keep_2,
            latched_team=self.latched_team,
            timer=self.timer * keep_2.to(self.timer.dtype),
            has_prev=self.has_prev & (~m),
        )

    def clone_cpu(self) -> "MacroRadioBusState":
        """Return a detached CPU clone of every tensor field (preserving ``None``)."""
        cloned: dict[str, torch.Tensor | None] = {}
        for f in dataclass_fields(self):
            val = getattr(self, f.name)
            if val is None:
                cloned[f.name] = None
            elif isinstance(val, torch.Tensor):
                cloned[f.name] = val.detach().to(device="cpu").clone()
            else:
                raise TypeError(
                    f"{type(self).__name__}.{f.name} must be torch.Tensor or None, got {type(val).__name__}"
                )
        return type(self)(**cloned)  # type: ignore[arg-type]

    def tile(self, k: int, device: torch.device | str) -> "MacroRadioBusState":
        """Tile every tensor field along dim 0 by ``k`` on ``device`` (preserving ``None``)."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"tile factor k must be an int >= 1, got {k!r}")
        tiled: dict[str, torch.Tensor | None] = {}
        for f in dataclass_fields(self):
            val = getattr(self, f.name)
            if val is None:
                tiled[f.name] = None
            elif isinstance(val, torch.Tensor):
                if val.ndim < 1:
                    raise ValueError(
                        f"{type(self).__name__}.{f.name} must have ndim >= 1 to tile, got {val.ndim}"
                    )
                tiled[f.name] = (
                    val.detach().to(device=device).repeat(k, *(1,) * (val.ndim - 1)).contiguous()
                )
            else:
                raise TypeError(
                    f"{type(self).__name__}.{f.name} must be torch.Tensor or None, got {type(val).__name__}"
                )
        return type(self)(**tiled)  # type: ignore[arg-type]


class MacroRadioChannel:
    """Strict Honest-View 1 Hz (20-tick latched) Macro VQ-Radio bus honoring rule_card physics."""

    @staticmethod
    def init_state(
        n_envs: int,
        team_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> MacroRadioBusState:
        return MacroRadioBusState(
            latched_emb=torch.zeros((n_envs, team_size, MACRO_RADIO_DIM), device=device, dtype=dtype),
            latched_code=torch.zeros((n_envs, team_size), device=device, dtype=torch.long),
            latched_xy=torch.zeros((n_envs, team_size, 2), device=device, dtype=torch.float32),
            latched_alive=torch.zeros((n_envs, team_size), device=device, dtype=torch.bool),
            latched_team=torch.zeros((n_envs, team_size), device=device, dtype=torch.long),
            timer=torch.zeros((n_envs, team_size), device=device, dtype=torch.long),
            has_prev=torch.zeros((n_envs,), device=device, dtype=torch.bool),
        )

    @staticmethod
    def compute_mask(
        rx_xy: torch.Tensor,
        rx_alive: torch.Tensor,
        rx_team: torch.Tensor,
        bus: MacroRadioBusState,
        rule_card: torch.Tensor | None = None,
        radio_range: float | torch.Tensor = DEFAULT_MACRO_RADIO_RANGE,
    ) -> torch.Tensor:
        """Compute ``(E, T, T)`` bool mask honoring blackout, proximity, alive, team & no-self."""
        e_sz, t_sz = rx_alive.shape
        device = rx_alive.device
        eye = torch.eye(t_sz, device=device, dtype=torch.bool).unsqueeze(0)
        mask = (
            bus.has_prev.view(e_sz, 1, 1)
            & rx_alive.unsqueeze(2)
            & bus.latched_alive.unsqueeze(1)
            & (rx_team.unsqueeze(2) == bus.latched_team.unsqueeze(1))
            & (~eye)
        )
        if rule_card is not None:
            # Verified against fill_rule_card() in sim/tactiswarm_core.c & RadioChannel.compute_mask:
            # out_card[8 + b] = (rule_flags & (1u << b)) ? 1 : 0
            # b=1 -> idx 9 (RULE_PROXIMITY_RADIO), b=2 -> idx 10 (RULE_COMMS_BLACKOUT)
            rc = rule_card.to(device=device, dtype=torch.float32)
            if rc.ndim == 1:
                rc = rc.unsqueeze(0).expand(e_sz, -1)
            elif rc.shape[0] == 1 and e_sz > 1:
                rc = rc.expand(e_sz, -1)
            prox = rc[:, 9] > 0.5
            blackout = rc[:, 10] > 0.5
            mask = mask & (~blackout).view(e_sz, 1, 1)
            dx = rx_xy[:, :, 0:1] - bus.latched_xy[:, None, :, 0]
            dy = rx_xy[:, :, 1:2] - bus.latched_xy[:, None, :, 1]
            d2 = dx * dx + dy * dy
            if isinstance(radio_range, torch.Tensor):
                r_in = radio_range.to(device=device, dtype=torch.float32).reshape(-1)
                if r_in.numel() == 1 and e_sz > 1:
                    r_in = r_in.expand(e_sz)
                r2 = r_in.view(e_sz, 1, 1) ** 2
            else:
                r2 = float(radio_range) ** 2
            in_rng = d2 <= r2
            mask = torch.where(prox.view(e_sz, 1, 1), mask & in_rng, mask)
        return mask

    @staticmethod
    def advance_state(
        bus: MacroRadioBusState,
        tx_emb: torch.Tensor,
        tx_code: torch.Tensor,
        xy: torch.Tensor,
        alive: torch.Tensor,
        team: torch.Tensor,
        interval: int = MACRO_RADIO_INTERVAL,
    ) -> MacroRadioBusState:
        """Latch new 4-bit macro codes at 1 Hz (every ``interval=20`` ticks or on first tick)."""
        should_latch = (~bus.has_prev.unsqueeze(1)) | (bus.timer >= int(interval))
        s3 = should_latch.unsqueeze(-1)
        new_emb = torch.where(s3, tx_emb.to(bus.latched_emb.dtype), bus.latched_emb)
        new_code = torch.where(should_latch, tx_code.long(), bus.latched_code)
        new_xy = torch.where(s3, xy.float(), bus.latched_xy)
        # Alive status always reflects current live state so dead teammates stop broadcasting
        new_alive = alive.bool()
        new_timer = torch.where(should_latch, torch.ones_like(bus.timer), bus.timer + 1)
        return MacroRadioBusState(
            latched_emb=new_emb,
            latched_code=new_code,
            latched_xy=new_xy,
            latched_alive=new_alive,
            latched_team=team.long(),
            timer=new_timer,
            has_prev=torch.ones_like(bus.has_prev),
        )


class MacroVQRadio(nn.Module):
    """1 Hz 4-bit (8 grounded + 8 emergent) Macro VQ-Radio with alive-ally normalization.

    Strictly scale-invariant across ``3v3 -> 12v12``: receiver aggregates heard teammate
    intent histograms and quantized embeddings divided by ``alive_allies.clamp_min(1.0)``
    (never fixed ``/12.0``), with zero-init residual projection so blackout/unheard ticks
    produce exact ``0.0`` context.
    """

    def __init__(
        self,
        in_dim: int = 128,
        num_codes: int = MACRO_RADIO_NUM_CODES,
        code_dim: int = MACRO_RADIO_DIM,
        out_dim: int = MACRO_RADIO_DIM,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_codes = int(num_codes)
        self.code_dim = int(code_dim)
        self.out_dim = int(out_dim)

        self.tx_encoder = nn.Sequential(
            _ortho_init(nn.Linear(self.in_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, self.code_dim), std=0.5),
        )
        self.codebook = nn.Embedding(self.num_codes, self.code_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.1)

        # Receiver fuses [alive-ally normalized 16-bin histogram, alive-ally mean embedding (16)] -> out_dim
        self.rx_proj = nn.Sequential(
            _ortho_init(nn.Linear(self.num_codes + self.code_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, self.out_dim), std=0.01),
        )
        # Zero-init final bias so zero-heard (blackout) produces near-zero/exact-zero gated output
        nn.init.zeros_(self.rx_proj[-1].weight)
        nn.init.zeros_(self.rx_proj[-1].bias)

    def transmit(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        """Quantize ``feat (B, in_dim)`` into a 4-bit discrete macro code (STE)."""
        z_e = self.tx_encoder(feat)  # (B, D)
        cb = self.codebook.weight.to(dtype=z_e.dtype)  # (K, D)
        dists_sq = (
            z_e.pow(2).sum(dim=-1, keepdim=True)
            + cb.pow(2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (z_e @ cb.t())
        ).clamp_min(0.0)
        code_ids = dists_sq.argmin(dim=-1)  # (B,)
        z_q_hard = self.codebook(code_ids).to(dtype=z_e.dtype)
        z_q = z_e + (z_q_hard - z_e).detach()
        return {
            "code_ids": code_ids,
            "z_q": z_q,
            "z_e": z_e,
            "z_q_hard": z_q_hard,
            "dists_sq": dists_sq,
        }

    def receive(
        self,
        latched_emb: torch.Tensor,
        latched_code: torch.Tensor,
        radio_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool heard teammate macro intent codes normalized by alive heard allies.

        Args:
            latched_emb: ``(E, T, D)`` quantized teammate intent embeddings.
            latched_code: ``(E, T)`` int codes in ``0..15``.
            radio_mask: ``(E, T, T)`` bool mask (row=receiver, col=sender).
        Returns:
            ``(E * T, out_dim)`` scale-invariant macro radio context (exact 0 where no ally heard).
        """
        e_sz, t_sz, d_c = latched_emb.shape
        dtype = latched_emb.dtype
        m_f = radio_mask.to(dtype=dtype)  # (E, T, T)
        alive_heard = m_f.sum(dim=-1, keepdim=True)  # (E, T, 1)
        denom = alive_heard.clamp_min(1.0)
        has_heard = (alive_heard > 0.5).to(dtype=dtype)

        # Alive-ally normalized 16-bin intent histogram: sum_j mask[i,j]*one_hot(c_j) / alive_heard
        oh = F.one_hot(latched_code.long().clamp(0, self.num_codes - 1), self.num_codes).to(dtype=dtype)  # (E, T, K)
        hist_norm = torch.bmm(m_f, oh) / denom  # (E, T, K)
        safe_emb = torch.nan_to_num(latched_emb, nan=0.0, posinf=0.0, neginf=0.0)
        emb_norm = torch.bmm(m_f, safe_emb) / denom  # (E, T, D)

        rx_in = torch.cat([hist_norm, emb_norm], dim=-1)  # (E, T, K + D)
        out = self.rx_proj(rx_in) * has_heard
        return out.reshape(e_sz * t_sz, self.out_dim)

    def vq_loss(
        self,
        z_e: torch.Tensor,
        z_q_hard: torch.Tensor,
        grounded_targets: torch.Tensor | None = None,
        beta: float = 0.25,
    ) -> torch.Tensor:
        """Standard VQ-VAE commitment + codebook loss (+ optional grounded option alignment)."""
        loss_cb = F.mse_loss(z_q_hard.float(), z_e.detach().float())
        loss_cm = F.mse_loss(z_e.float(), z_q_hard.detach().float())
        loss = loss_cb + float(beta) * loss_cm
        if grounded_targets is not None:
            # Grounded slots 0..7 align with the 8 macro options
            tgt = grounded_targets.long().clamp(0, MACRO_RADIO_NUM_GROUNDED - 1)
            tgt_emb = self.codebook(tgt).detach().float()
            loss = loss + 0.1 * F.mse_loss(z_e.float(), tgt_emb)
        return loss



# ---------------------------------------------------------------------------
# Phase R4a — Heading-Aligned Foveated SLAM Actor Encoder (+13,488 params)
# ---------------------------------------------------------------------------


def slam_actor_encoder_param_count(d_model: int = 128) -> int:
    """Exact parameter count of ``SlamActorEncoder`` (13,488 for ``d_model=128``)."""
    in_dim = 49 * SLAM_CHANNELS + SLAM_CHANNELS  # 150
    hidden = 48
    return (in_dim * hidden + hidden) + (2 * hidden) + (hidden * int(d_model))


_C99_LIB_CACHE: Any = False


def _get_c99_fast_lib() -> Any:
    global _C99_LIB_CACHE
    if _C99_LIB_CACHE is False:
        try:
            from sim.env import load_lib
            lib = load_lib()
            _C99_LIB_CACHE = lib if hasattr(lib, "ts_bilinear_stencil_sample") else None
        except Exception:
            _C99_LIB_CACHE = None
    return _C99_LIB_CACHE


def _normalize_env_dims_torch(
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    lead_shape: tuple[int, ...],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Normalize optional per-env logical map dims (m) to ``lead_shape`` fp32 (default ``OBS_POS_SCALE``)."""
    if env_dims is None:
        return None
    pos_scale = float(OBS_POS_SCALE)
    if isinstance(env_dims, (int, float)):
        val = float(env_dims)
        if not math.isfinite(val) or val <= 0.0:
            val = pos_scale
        return torch.full(lead_shape, val, device=device, dtype=torch.float32)
    d = (
        env_dims.to(device=device, dtype=torch.float32)
        if isinstance(env_dims, torch.Tensor)
        else torch.as_tensor(env_dims, device=device, dtype=torch.float32)
    )
    d = torch.where(torch.isfinite(d) & (d > 0.0), d, torch.full_like(d, pos_scale))
    if d.ndim == 0:
        return d.expand(lead_shape)
    if tuple(d.shape) == lead_shape:
        return d
    if len(lead_shape) == 2 and d.ndim == 1 and int(d.shape[0]) == int(lead_shape[1]):
        return d.unsqueeze(0).expand(lead_shape)
    if d.numel() == (math.prod(lead_shape) if lead_shape else 1):
        return d.reshape(lead_shape)
    raise ValueError(f"env_dims shape {tuple(d.shape)} incompatible with lead shape {lead_shape}")


def _safe_grid_floor_torch(coord: torch.Tensor, g_sz: int) -> torch.Tensor:
    """Clamp non-finite/out-of-range coords before ``floor().long()`` (mirrors ``ts_gp_clamp_floor``)."""
    safe = torch.where(
        torch.isfinite(coord),
        coord.clamp(-2.0, float(g_sz) + 1.0),
        torch.full_like(coord, -2.0),
    )
    return safe.floor().long().clamp(0, g_sz - 1)


def _safe_grid_floor_np(coord: np.ndarray, g_sz: int) -> np.ndarray:
    """Clamp non-finite/out-of-range NumPy coords before ``floor().astype(int64)``."""
    arr = np.asarray(coord, dtype=np.float32)
    safe = np.where(
        np.isfinite(arr),
        np.clip(arr, np.float32(-2.0), np.float32(g_sz + 1.0)),
        np.float32(-2.0),
    )
    return np.clip(np.floor(safe).astype(np.int64), 0, g_sz - 1)


def _safe_grid_floor_scalar(val: float, g_sz: int) -> int:
    """Scalar match to ``_safe_grid_floor_np`` / C99 ``ts_revisit_mem_step_write_cpu``."""
    if not math.isfinite(val) or val < 0.0:
        return 0
    if val >= float(g_sz):
        return g_sz - 1
    return int(math.floor(val))


def _env_dims_c99_ptr(
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    bsz: int,
) -> tuple[int, Any] | None:
    """Return ``(data_ptr, keepalive)`` for contiguous CPU fp32 ``(bsz,)`` ``env_dims`` without numpy copies."""
    if env_dims is None:
        return 0, None
    if (
        isinstance(env_dims, torch.Tensor)
        and env_dims.device.type == "cpu"
        and env_dims.dtype == torch.float32
        and env_dims.ndim == 1
        and int(env_dims.shape[0]) == bsz
        and env_dims.is_contiguous()
    ):
        return env_dims.data_ptr(), env_dims
    return None


def _normalize_env_dims_np(
    env_dims: np.ndarray | torch.Tensor | float | int | None,
    lead_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Normalize optional per-env logical map dims (m) to contiguous ``(B,)`` fp32 (default ``OBS_POS_SCALE``)."""
    if env_dims is None:
        return None
    pos_scale = np.float32(OBS_POS_SCALE)
    bsz = int(math.prod(lead_shape)) if lead_shape else 1
    if isinstance(env_dims, (int, float)):
        val = float(env_dims)
        if not math.isfinite(val) or val <= 0.0:
            val = float(OBS_POS_SCALE)
        return np.full((bsz,), np.float32(val), dtype=np.float32)
    if isinstance(env_dims, torch.Tensor):
        arr = env_dims.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        arr = np.asarray(env_dims, dtype=np.float32)
    if arr.ndim == 0:
        arr = np.full((bsz,), np.float32(arr.item()), dtype=np.float32)
    elif len(lead_shape) == 2 and arr.ndim == 1 and int(arr.shape[0]) == int(lead_shape[1]):
        arr = np.broadcast_to(arr[None, :], lead_shape).reshape(bsz)
    elif int(arr.size) == bsz:
        arr = arr.reshape(bsz)
    else:
        raise ValueError(f"env_dims shape {arr.shape} incompatible with lead shape {lead_shape}")
    bad = ~(np.isfinite(arr) & (arr > np.float32(0.0)))
    if bool(bad.any()):
        arr = np.where(bad, pos_scale, arr).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _bilinear_stencil_feats_cpu(
    grid_bhwc: np.ndarray,
    so_np: np.ndarray,
    fwd_flat: np.ndarray,
    lat_flat: np.ndarray,
    include_max: bool,
    env_dims: np.ndarray | torch.Tensor | float | int | None = None,
) -> np.ndarray:
    """Fast C99 (with NumPy fallback) heading-aligned bilinear stencil + global mean/(max)."""
    lib = _get_c99_fast_lib()
    bsz, h_sz, w_sz, c_sz = grid_bhwc.shape
    dims_np = _normalize_env_dims_np(env_dims, (bsz,))
    n_pts = int(fwd_flat.shape[0])
    out_dim = c_sz * n_pts + c_sz * (2 if include_max else 1)
    if lib is not None:
        import ctypes
        g_c = np.ascontiguousarray(grid_bhwc, dtype=np.float32)
        so_c = np.ascontiguousarray(so_np, dtype=np.float32)
        dims_ptr = (
            dims_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if dims_np is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        out_np = np.empty((bsz, out_dim), dtype=np.float32)
        lib.ts_bilinear_stencil_sample(
            g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(bsz), int(h_sz), int(w_sz), int(c_sz),
            so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(so_c.shape[1]),
            fwd_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lat_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_pts,
            1 if include_max else 0,
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dims_ptr,
        )
        return out_np
    ca_raw = so_np[:, 4]
    sa_raw = so_np[:, 5]
    head_ok = np.isfinite(ca_raw) & np.isfinite(sa_raw)
    ca_s = np.where(head_ok, ca_raw, np.float32(0.0))
    sa_s = np.where(head_ok, sa_raw, np.float32(0.0))
    with np.errstate(over="ignore", invalid="ignore"):
        h_raw = np.hypot(ca_s, sa_s)
    head_ok = head_ok & np.isfinite(h_raw)
    h_norm = np.maximum(np.where(head_ok, h_raw, np.float32(1.0)), np.float32(1e-6))
    ca_u = np.where(head_ok, ca_s / h_norm, np.float32(0.0))
    sa_u = np.where(head_ok, sa_s / h_norm, np.float32(0.0))
    sampled_np = _bilinear_stencil_sample_cpu_np(
        grid_bhwc,
        so_np[:, 0],
        so_np[:, 1],
        ca_u,
        sa_u,
        fwd_flat,
        lat_flat,
        env_dims=dims_np,
        head_ok=head_ok,
    )
    if include_max:
        return np.concatenate([sampled_np, grid_bhwc.mean(axis=(1, 2)), grid_bhwc.max(axis=(1, 2))], axis=-1)
    return np.concatenate([sampled_np, grid_bhwc.mean(axis=(1, 2))], axis=-1)


def _bilinear_stencil_sample_cpu_np(
    grid_bhwc: np.ndarray,
    ego_x_n: np.ndarray,
    ego_y_n: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    fwd_flat: np.ndarray,
    lat_flat: np.ndarray,
    env_dims: np.ndarray | torch.Tensor | float | int | None = None,
    head_ok: np.ndarray | None = None,
) -> np.ndarray:
    """Bit-exact NumPy CPU fast-path for ``F.grid_sample(..., mode='bilinear', padding_mode='zeros', align_corners=False)``.

    Args:
        grid_bhwc: ``(B, H, W, C)`` float32 grid.
        ego_x_n, ego_y_n, ca, sa: ``(B,)`` float32 pose (``OBS_POS_SCALE``-normalized) & unit heading.
        fwd_flat, lat_flat: ``(P,)`` float32 stencil offsets in meters.
        env_dims: optional per-env logical map dim in meters (defaults to ``OBS_POS_SCALE`` = 64 m).
        head_ok: optional ``(B,)`` bool mask; False forces all stencil points out-of-bounds (matching C99).
    Returns:
        ``(B, C * P)`` float32 matching ``F.grid_sample(...).reshape(B, C * P)`` (CHW layout).
    """
    bsz, h_sz, w_sz, c_sz = grid_bhwc.shape
    dx_m = ca[:, None] * fwd_flat[None, :] - sa[:, None] * lat_flat[None, :]
    dy_m = sa[:, None] * fwd_flat[None, :] + ca[:, None] * lat_flat[None, :]
    dims_np = _normalize_env_dims_np(env_dims, (bsz,))
    if dims_np is None:
        inv64 = np.float32(1.0 / float(OBS_POS_SCALE))
        wx_n = ego_x_n[:, None] + dx_m * inv64
        wy_n = ego_y_n[:, None] + dy_m * inv64
    else:
        pos_scale = np.float32(OBS_POS_SCALE)
        d = dims_np[:, None]
        wx_n = (ego_x_n[:, None] * pos_scale + dx_m) / d
        wy_n = (ego_y_n[:, None] * pos_scale + dy_m) / d
    with np.errstate(over="ignore", invalid="ignore"):
        ix_raw = wx_n * np.float32(w_sz) - np.float32(0.5)
        iy_raw = wy_n * np.float32(h_sz) - np.float32(0.5)
    # Match C99 ts_bilinear_stencil_sample_one: non-finite coords (and all points under
    # non-finite heading) clamp to -2.0 so floor->int64 stays safe and padding returns 0.0.
    ix_ok = np.isfinite(ix_raw)
    iy_ok = np.isfinite(iy_raw)
    if head_ok is not None:
        h_ok_2d = np.asarray(head_ok, dtype=bool)[:, None]
        ix_ok = ix_ok & h_ok_2d
        iy_ok = iy_ok & h_ok_2d
    ix = np.where(ix_ok, np.clip(ix_raw, np.float32(-2.0), np.float32(w_sz + 1)), np.float32(-2.0))
    iy = np.where(iy_ok, np.clip(iy_raw, np.float32(-2.0), np.float32(h_sz + 1)), np.float32(-2.0))

    x0 = np.floor(ix).astype(np.int64)
    y0 = np.floor(iy).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = (ix - x0.astype(np.float32))[..., None]  # (B, P, 1)
    dy = (iy - y0.astype(np.float32))[..., None]  # (B, P, 1)
    omx = np.float32(1.0) - dx
    omy = np.float32(1.0) - dy

    x0_ok = (x0 >= 0) & (x0 < w_sz)
    x1_ok = (x1 >= 0) & (x1 < w_sz)
    y0_ok = (y0 >= 0) & (y0 < h_sz)
    y1_ok = (y1 >= 0) & (y1 < h_sz)

    x0c = np.clip(x0, 0, w_sz - 1)
    x1c = np.clip(x1, 0, w_sz - 1)
    y0c = np.clip(y0, 0, h_sz - 1)
    y1c = np.clip(y1, 0, h_sz - 1)

    b_idx = np.arange(bsz, dtype=np.int64)[:, None]
    w00 = np.where((x0_ok & y0_ok)[..., None], omx * omy, np.float32(0.0))
    w10 = np.where((x1_ok & y0_ok)[..., None], dx * omy, np.float32(0.0))
    w01 = np.where((x0_ok & y1_ok)[..., None], omx * dy, np.float32(0.0))
    w11 = np.where((x1_ok & y1_ok)[..., None], dx * dy, np.float32(0.0))

    # (B, P, C)
    val = (
        grid_bhwc[b_idx, y0c, x0c] * w00
        + grid_bhwc[b_idx, y0c, x1c] * w10
        + grid_bhwc[b_idx, y1c, x0c] * w01
        + grid_bhwc[b_idx, y1c, x1c] * w11
    )
    # Transpose to (B, C, P) to match F.grid_sample (B, C, Gh, Gw).reshape(B, C * P)
    return np.ascontiguousarray(val.transpose(0, 2, 1)).reshape(bsz, c_sz * fwd_flat.shape[0])


def _heading_stencil_grid_torch(
    so_flat: torch.Tensor,
    fwd: torch.Tensor,
    lat: torch.Tensor,
    h_sz: int,
    w_sz: int,
    dims_t: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a non-finite-safe ``F.grid_sample`` grid matching C99 ``ts_bilinear_stencil_sample_one``.

    Returns ``(grid, ca, sa)`` where ``ca`` / ``sa`` are finite unit-heading components (``0.0``
    for non-finite or zero headings) and backward gradients remain finite under ``NaN``, ``±Inf``,
    overflow (e.g. ``1e38``), and ``(0, 0)`` headings.
    """
    bsz = so_flat.shape[0]
    ego_x_n = so_flat[:, 0].float()
    ego_y_n = so_flat[:, 1].float()
    ca_raw = so_flat[:, 4].float()
    sa_raw = so_flat[:, 5].float()

    # Guard non-finite heading AND (0, 0) before hypot:
    # d(hypot(0, 0))/da = 0/0 = NaN even behind clamp_min(1e-6).
    head_ok = torch.isfinite(ca_raw) & torch.isfinite(sa_raw)
    ca_s = torch.where(head_ok, ca_raw, torch.zeros_like(ca_raw))
    sa_s = torch.where(head_ok, sa_raw, torch.zeros_like(sa_raw))
    nz = (ca_s != 0.0) | (sa_s != 0.0)
    ca_h = torch.where(nz, ca_s, torch.ones_like(ca_s))
    sa_h = torch.where(nz, sa_s, torch.zeros_like(sa_s))
    h_raw = torch.hypot(ca_h, sa_h)
    head_ok = head_ok & torch.isfinite(h_raw)
    h_norm = torch.where(head_ok, h_raw, torch.ones_like(h_raw)).clamp_min(1e-6)
    ca = torch.where(head_ok & nz, ca_s, torch.zeros_like(ca_s)) / h_norm
    sa = torch.where(head_ok & nz, sa_s, torch.zeros_like(sa_s)) / h_norm

    dx_m = fwd.unsqueeze(0) * ca.view(bsz, 1, 1) - lat.unsqueeze(0) * sa.view(bsz, 1, 1)
    dy_m = fwd.unsqueeze(0) * sa.view(bsz, 1, 1) + lat.unsqueeze(0) * ca.view(bsz, 1, 1)
    if dims_t is None:
        inv_ps = 1.0 / float(OBS_POS_SCALE)
        wx_n = ego_x_n.view(bsz, 1, 1) + dx_m * inv_ps
        wy_n = ego_y_n.view(bsz, 1, 1) + dy_m * inv_ps
    else:
        dims_v = dims_t.reshape(bsz, 1, 1)
        wx_n = (ego_x_n.view(bsz, 1, 1) * float(OBS_POS_SCALE) + dx_m) / dims_v
        wy_n = (ego_y_n.view(bsz, 1, 1) * float(OBS_POS_SCALE) + dy_m) / dims_v

    # Match C99 ts_bilinear_stencil_sample_one: non-finite ix_raw/iy_raw (and all points
    # under non-finite heading) -> -2.0; finite -> clamp [-2.0, size + 1.0].
    coord_ok = head_ok.view(bsz, 1, 1)
    ix_raw = wx_n * float(w_sz) - 0.5
    iy_raw = wy_n * float(h_sz) - 0.5
    ix = torch.where(
        coord_ok & torch.isfinite(ix_raw),
        ix_raw.clamp(-2.0, float(w_sz) + 1.0),
        torch.full_like(ix_raw, -2.0),
    )
    iy = torch.where(
        coord_ok & torch.isfinite(iy_raw),
        iy_raw.clamp(-2.0, float(h_sz) + 1.0),
        torch.full_like(iy_raw, -2.0),
    )
    grid = torch.stack(
        (2.0 * (ix + 0.5) / float(w_sz) - 1.0, 2.0 * (iy + 0.5) / float(h_sz) - 1.0),
        dim=-1,
    )
    return grid, ca, sa


class SlamActorEncoder(nn.Module):
    """SO(2)/D4-invariant heading-aligned 7x7 foveated SLAM encoder (+13,488 params @ d_model=128).

    Samples ``slam_obs (*, 16, 16, 3)`` on a heading-aligned 7x7 stencil at offsets
    ``(-24, -12, -4, 0, +4, +12, +24)`` meters via ``F.grid_sample(align_corners=False)``
    plus 3 global channel means (150 strictly rotation-invariant features). Uses a Single-Zero
    Boundary (ONLY final linear weight zero-initialized, bias-free) so step-0 ``KL == 0.0``
    and step-1/2 gradients are strictly non-zero. Dead agents emit exact ``0.0``.
    """

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = int(d_model)
        offs = torch.tensor([-24.0, -12.0, -4.0, 0.0, 4.0, 12.0, 24.0], dtype=torch.float32)
        fwd, lat = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("stencil_offsets", torch.stack([fwd, lat], dim=-1), persistent=False)  # (7, 7, 2)
        self._fwd_flat_np = fwd.reshape(-1).numpy().copy()
        self._lat_flat_np = lat.reshape(-1).numpy().copy()

        in_dim = 49 * SLAM_CHANNELS + SLAM_CHANNELS  # 150
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(in_dim, 48)),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Linear(48, self.d_model, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(
        self,
        slam_obs: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Encode ``slam_obs (*, 16, 16, 3)`` using ego pose/heading from ``self_obs (*, >=6)``.

        Args:
            env_dims: optional per-env logical map dim in meters (64/96/112/128, e.g. from
                ``obs.env_dims``). Defaults to ``OBS_POS_SCALE`` (64 m).
        """
        lead = slam_obs.shape[:-3]
        bsz = math.prod(lead) if lead else 1
        slam_flat = slam_obs.reshape(bsz, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS)
        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])
        w = self.net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        if (
            slam_flat.device.type == "cpu"
            and so_flat.device.type == "cpu"
            and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            slam_np = slam_flat.numpy() if slam_flat.dtype == torch.float32 else slam_flat.float().numpy()
            so_np = so_flat.numpy() if so_flat.dtype == torch.float32 else so_flat.float().numpy()
            dims_np = _normalize_env_dims_np(env_dims, lead)
            feats_np = _bilinear_stencil_feats_cpu(
                slam_np, so_np, self._fwd_flat_np, self._lat_flat_np, include_max=False, env_dims=dims_np
            )
            feats = torch.from_numpy(feats_np)
            if out_dtype != torch.float32:
                feats = feats.to(dtype=out_dtype)
            out = self.net(feats)
            if so_flat.shape[-1] > 8:
                alive_np = so_np[:, 8] > np.float32(0.5)
                if not bool(alive_np.all()):
                    out = out * torch.from_numpy(alive_np.astype(np.float32)[:, None]).to(dtype=out.dtype)
            return out.reshape(*lead, self.d_model)

        dims_t = _normalize_env_dims_torch(env_dims, lead, device=slam_flat.device)
        grid, _, _ = _heading_stencil_grid_torch(
            so_flat, self.stencil_offsets[..., 0], self.stencil_offsets[..., 1], SLAM_GRID, SLAM_GRID, dims_t
        )  # (B, 7, 7, 2)

        slam_nchw = slam_flat.permute(0, 3, 1, 2).float()  # (B, 3, 16, 16)
        sampled = F.grid_sample(
            slam_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (B, 3, 7, 7)
        global_mean = slam_nchw.mean(dim=(-2, -1))  # (B, 3)
        feats = torch.cat([sampled.reshape(bsz, 49 * SLAM_CHANNELS), global_mean], dim=-1).to(dtype=out_dtype)

        out = self.net(feats)
        if so_flat.shape[-1] > 8:
            alive_f = (so_flat[:, 8:9] > 0.5).to(dtype=out.dtype)
            out = out * alive_f
        return out.reshape(*lead, self.d_model)


# ---------------------------------------------------------------------------
# Phase R4b — D4-Equivariant 8x8x4 Spatial Grid Memory (+15,932 params)
# ---------------------------------------------------------------------------


SPATIAL_MEM_OFFSETS_5X5: tuple[float, ...] = (-20.0, -8.0, 0.0, 8.0, 20.0)
SPATIAL_MEM_OFFSETS_7X7: tuple[float, ...] = (-20.0, -8.0, -2.0, 0.0, 2.0, 8.0, 20.0)
SPATIAL_MEM_5X5_TO_7X7_IDX: tuple[int, ...] = (0, 1, 3, 5, 6)


def spatial_grid_memory_param_count(
    d_model: int = 128,
    mem_dim: int = SPATIAL_MEM_DIM,
    *,
    local_ring: bool = False,
) -> int:
    """Exact parameter count of ``SpatialGridMemory`` (15,932 for 5x5, 20,540 for 7x7 ``local_ring`` at ``d_model=128, mem_dim=4``)."""
    dm = int(d_model)
    md = int(mem_dim)
    write_params = (dm * 32 + 32) + (2 * 32) + (32 * (2 * md) + 2 * md)
    decay_params = md
    n_pts = 49 if local_ring else 25
    read_in = n_pts * md + 2 * md
    read_params = (read_in * 48 + 48) + (2 * 48) + (48 * dm)
    return write_params + decay_params + read_params


class SpatialGridMemory(nn.Module):
    """D4-equivariant 8x8x4 persistent spatial grid memory with exact O(log T) Hillis-Steele scan.

    - Writes are localized strictly to the agent's current cell
      ``(floor(g * x / env_dim), floor(g * y / env_dim))`` (8m..16m per cell across 64..128m maps;
      ``env_dims`` defaults to ``OBS_POS_SCALE = 64.0`` for checkpoint compatibility on maps 0..9)
      while non-visited cells decay exponentially across 4 learned multi-timescale channels
      (initial half-lives 1.7s..6.9s).
    - Reads sample a heading-aligned 5x5 foveated stencil at ``(-20, -8, 0, +8, +20)`` meters (or,
      with ``local_ring=True``, a 7x7 stencil at ``(-20, -8, -2, 0, +2, +8, +20)`` m closing the
      +/-8 m dead zone) plus global mean and global max (``n_pts*4 + 8`` strictly D4-invariant
      features), projected through a Single-Zero Boundary (ONLY final linear weight zero-initialized,
      bias-free).
    """

    def __init__(
        self,
        d_model: int = 128,
        grid_size: int = SPATIAL_MEM_GRID,
        mem_dim: int = SPATIAL_MEM_DIM,
        *,
        local_ring: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.mem_dim = int(mem_dim)
        self.local_ring = bool(local_ring)

        self.write_net = nn.Sequential(
            _ortho_init(nn.Linear(self.d_model, 32)),
            nn.LayerNorm(32),
            nn.SiLU(),
            _ortho_init(nn.Linear(32, 2 * self.mem_dim), std=0.5),
        )
        nn.init.zeros_(self.write_net[-1].bias)

        base_decays = [3.8918, 4.4108, 4.8203, 5.2933]
        if self.mem_dim == 4:
            decay_init = torch.tensor(base_decays, dtype=torch.float32)
        else:
            decay_init = torch.linspace(base_decays[0], base_decays[-1], self.mem_dim, dtype=torch.float32)
        self.decay_logit = nn.Parameter(decay_init)

        if not self.local_ring:
            offs = torch.tensor([-20.0, -8.0, 0.0, 8.0, 20.0], dtype=torch.float32)
        else:
            offs = torch.tensor([-20.0, -8.0, -2.0, 0.0, 2.0, 8.0, 20.0], dtype=torch.float32)
        self.stencil_side = int(offs.shape[0])
        self.num_stencil_pts = self.stencil_side * self.stencil_side  # 25 (5x5) or 49 (7x7)
        fwd, lat = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("stencil_offsets", torch.stack([fwd, lat], dim=-1), persistent=False)  # (K, K, 2)
        self._fwd_flat_np = fwd.reshape(-1).numpy().copy()
        self._lat_flat_np = lat.reshape(-1).numpy().copy()

        read_in_dim = self.num_stencil_pts * self.mem_dim + 2 * self.mem_dim  # 108 (5x5) or 204 (7x7)
        self.read_net = nn.Sequential(
            _ortho_init(nn.Linear(read_in_dim, 48)),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Linear(48, self.d_model, bias=False),
        )
        nn.init.zeros_(self.read_net[-1].weight)
        self._c99_read_cache: tuple[Any, ...] | None = None
        self._c99_write_cache: tuple[Any, ...] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Strip unpicklable ctypes pointer cache so copy.deepcopy / pickle succeed cleanly.
        st = self.__dict__.copy()
        st["_c99_read_cache"] = None
        st["_c99_write_cache"] = None
        return st

    def _read_net_has_hooks(self) -> bool:
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return True
        rn = self._modules.get("read_net")
        if rn is None or rn._forward_hooks or rn._forward_pre_hooks or type(rn) is not nn.Sequential:
            return True
        for m in rn._modules.values():
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        return False

    def _write_net_has_hooks(self) -> bool:
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return True
        wn = self._modules.get("write_net")
        if wn is None or wn._forward_hooks or wn._forward_pre_hooks or type(wn) is not nn.Sequential:
            return True
        for m in wn._modules.values():
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        return False

    def _get_c99_read_packed(self) -> tuple[Any, ...] | None:
        """Pack and cache CPU fp32 ctypes pointers for ``read_actor`` fused C99 call."""
        d = self.__dict__
        rn = self._modules.get("read_net")
        if rn is None:
            d["_c99_read_cache"] = None
            return None
        cached = d.get("_c99_read_cache")
        if cached is not None:
            try:
                (
                    r_rn, r_0, r_1, r_2, r_3,
                    p_w0, p_b0, p_lnw, p_lnb, p_w1,
                    v0, v1, v2, v3, v4,
                    d0, d1, d2, d3, d4,
                    r_fwd, r_lat,
                ) = cached[0]
                rm = rn._modules
                if (
                    rn is r_rn
                    and len(rm) == 4
                    and rm.get("0") is r_0
                    and rm.get("1") is r_1
                    and rm.get("2") is r_2
                    and rm.get("3") is r_3
                    and d.get("_fwd_flat_np") is r_fwd
                    and d.get("_lat_flat_np") is r_lat
                    and r_0._parameters.get("weight") is p_w0 and p_w0._version == v0 and p_w0.data_ptr() == d0
                    and r_0._parameters.get("bias") is p_b0 and (p_b0 is None or (p_b0._version == v1 and p_b0.data_ptr() == d1))
                    and r_1._parameters.get("weight") is p_lnw and (p_lnw is None or (p_lnw._version == v2 and p_lnw.data_ptr() == d2))
                    and r_1._parameters.get("bias") is p_lnb and (p_lnb is None or (p_lnb._version == v3 and p_lnb.data_ptr() == d3))
                    and r_3._parameters.get("weight") is p_w1 and p_w1._version == v4 and p_w1.data_ptr() == d4
                ):
                    return cached[1]
            except (AttributeError, IndexError, TypeError, ValueError):
                d["_c99_read_cache"] = None
                return None
        if (
            type(rn) is not nn.Sequential
            or len(rn) != 4
            or type(rn[0]) is not nn.Linear
            or type(rn[1]) is not nn.LayerNorm
            or type(rn[2]) is not nn.SiLU
            or type(rn[3]) is not nn.Linear
            or rn[3].bias is not None
        ):
            self._c99_read_cache = None
            return None
        l0, ln, l1 = rn[0], rn[1], rn[3]
        if l0.bias is None or ln.weight is None or ln.bias is None:
            self._c99_read_cache = None
            return None
        read_in_dim = int(l0.in_features)
        hid_dim = int(l0.out_features)
        d_model = int(l1.out_features)
        fwd_np = self._fwd_flat_np
        lat_np = self._lat_flat_np
        if (
            fwd_np.dtype != np.float32
            or lat_np.dtype != np.float32
            or not fwd_np.flags.c_contiguous
            or not lat_np.flags.c_contiguous
            or fwd_np.ndim != 1
            or lat_np.shape != fwd_np.shape
        ):
            self._c99_read_cache = None
            return None
        n_pts = int(fwd_np.shape[0])
        if (
            n_pts <= 0
            or not (0 < read_in_dim <= 512)
            or not (0 < hid_dim <= 128)
            or read_in_dim != n_pts * self.mem_dim + 2 * self.mem_dim
            or int(ln.normalized_shape[0]) != hid_dim
            or int(l1.in_features) != hid_dim
            or d_model != self.d_model
        ):
            self._c99_read_cache = None
            return None

        params = (l0.weight, l0.bias, ln.weight, ln.bias, l1.weight)
        if any(
            p.device.type != "cpu"
            or p.dtype != torch.float32
            or not p.is_contiguous()
            or p.is_inference()
            for p in params
        ):
            self._c99_read_cache = None
            return None

        key = (
            rn, rn[0], rn[1], rn[2], rn[3],
            l0.weight, l0.bias, ln.weight, ln.bias, l1.weight,
            l0.weight._version, l0.bias._version, ln.weight._version, ln.bias._version, l1.weight._version,
            l0.weight.data_ptr(), l0.bias.data_ptr(), ln.weight.data_ptr(), ln.bias.data_ptr(), l1.weight.data_ptr(),
            fwd_np, lat_np,
        )

        w0_np = l0.weight.detach().numpy()
        b0_np = l0.bias.detach().numpy()
        ln_w_np = ln.weight.detach().numpy()
        ln_b_np = ln.bias.detach().numpy()
        w1_np = l1.weight.detach().numpy()
        kept_refs = (w0_np, b0_np, ln_w_np, ln_b_np, w1_np, fwd_np, lat_np)
        packed = (
            int(w0_np.ctypes.data),
            int(b0_np.ctypes.data),
            int(ln_w_np.ctypes.data),
            int(ln_b_np.ctypes.data),
            int(w1_np.ctypes.data),
            int(fwd_np.ctypes.data),
            int(lat_np.ctypes.data),
            n_pts,
            read_in_dim,
            hid_dim,
        )
        self._c99_read_cache = (key, packed, kept_refs)
        return packed

    def _get_c99_write_packed(self) -> tuple[Any, ...] | None:
        """Pack and cache CPU fp32 ctypes pointers for ``step_write_fast_cpu`` fused C99 call."""
        d = self.__dict__
        wn = self._modules.get("write_net")
        dl = self._parameters.get("decay_logit")
        if wn is None or dl is None:
            d["_c99_write_cache"] = None
            return None
        cached = d.get("_c99_write_cache")
        if cached is not None:
            try:
                (
                    r_wn, r_0, r_1, r_2, r_3,
                    p_w0, p_b0, p_lnw, p_lnb, p_w1, p_b1, p_dl,
                    v0, v1, v2, v3, v4, v5, v6,
                    d0, d1, d2, d3, d4, d5, d6,
                ) = cached[0]
                wm = wn._modules
                if (
                    wn is r_wn
                    and len(wm) == 4
                    and wm.get("0") is r_0
                    and wm.get("1") is r_1
                    and wm.get("2") is r_2
                    and wm.get("3") is r_3
                    and dl is p_dl and p_dl._version == v6 and p_dl.data_ptr() == d6
                    and r_0._parameters.get("weight") is p_w0 and p_w0._version == v0 and p_w0.data_ptr() == d0
                    and r_0._parameters.get("bias") is p_b0 and p_b0._version == v1 and p_b0.data_ptr() == d1
                    and r_1._parameters.get("weight") is p_lnw and p_lnw._version == v2 and p_lnw.data_ptr() == d2
                    and r_1._parameters.get("bias") is p_lnb and p_lnb._version == v3 and p_lnb.data_ptr() == d3
                    and r_3._parameters.get("weight") is p_w1 and p_w1._version == v4 and p_w1.data_ptr() == d4
                    and r_3._parameters.get("bias") is p_b1 and p_b1._version == v5 and p_b1.data_ptr() == d5
                ):
                    return cached[1]
            except (AttributeError, IndexError, TypeError, ValueError):
                d["_c99_write_cache"] = None
                return None

        if (
            type(wn) is not nn.Sequential
            or len(wn) != 4
            or type(wn[0]) is not nn.Linear
            or type(wn[1]) is not nn.LayerNorm
            or type(wn[2]) is not nn.SiLU
            or type(wn[3]) is not nn.Linear
        ):
            self._c99_write_cache = None
            return None
        l0, ln, l1 = wn[0], wn[1], wn[3]
        if l0.bias is None or ln.weight is None or ln.bias is None or l1.bias is None:
            self._c99_write_cache = None
            return None
        h_dim = int(l0.in_features)
        hid_dim = int(l0.out_features)
        wn_out_dim = int(l1.out_features)
        if (
            not (0 < h_dim <= 512)
            or not (0 < hid_dim <= 128)
            or not (0 < self.mem_dim <= 32)
            or not (0 < self.grid_size <= 64)
            or h_dim != self.d_model
            or int(ln.normalized_shape[0]) != hid_dim
            or int(l1.in_features) != hid_dim
            or wn_out_dim != 2 * self.mem_dim
            or tuple(dl.shape) != (self.mem_dim,)
        ):
            self._c99_write_cache = None
            return None
        params = (l0.weight, l0.bias, ln.weight, ln.bias, l1.weight, l1.bias, dl)
        if any(
            p.device.type != "cpu"
            or p.dtype != torch.float32
            or not p.is_contiguous()
            or p.is_inference()
            for p in params
        ):
            self._c99_write_cache = None
            return None
        key = (
            wn, wn[0], wn[1], wn[2], wn[3],
            l0.weight, l0.bias, ln.weight, ln.bias, l1.weight, l1.bias, dl,
            l0.weight._version, l0.bias._version, ln.weight._version, ln.bias._version,
            l1.weight._version, l1.bias._version, dl._version,
            l0.weight.data_ptr(), l0.bias.data_ptr(), ln.weight.data_ptr(), ln.bias.data_ptr(),
            l1.weight.data_ptr(), l1.bias.data_ptr(), dl.data_ptr(),
        )
        w0_np = l0.weight.detach().numpy()
        b0_np = l0.bias.detach().numpy()
        ln_w_np = ln.weight.detach().numpy()
        ln_b_np = ln.bias.detach().numpy()
        w1_np = l1.weight.detach().numpy()
        b1_np = l1.bias.detach().numpy()
        dl_np = dl.detach().numpy()
        kept_refs = (w0_np, b0_np, ln_w_np, ln_b_np, w1_np, b1_np, dl_np)
        packed = (
            int(w0_np.ctypes.data),
            int(b0_np.ctypes.data),
            int(ln_w_np.ctypes.data),
            int(ln_b_np.ctypes.data),
            int(w1_np.ctypes.data),
            int(b1_np.ctypes.data),
            int(dl_np.ctypes.data),
            h_dim,
            hid_dim,
        )
        self._c99_write_cache = (key, packed, kept_refs)
        return packed

    def step_write_fast_cpu(
        self,
        h_t: torch.Tensor,
        self_obs: torch.Tensor,
        h_mem_prev: torch.Tensor,
        *,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor | None:
        """Single-call fused C99 CPU ``write_net`` + spatial write; returns ``None`` when ineligible."""
        rho = float(clock_ratio)
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not math.isfinite(rho)
            or rho <= 0.0
            or self._write_net_has_hooks()
        ):
            return None
        if (
            h_t.ndim != 2
            or self_obs.ndim != 2
            or h_mem_prev.ndim != 3
            or (isinstance(env_dims, torch.Tensor) and env_dims.device.type != "cpu")
        ):
            return None
        bsz = int(h_t.shape[0])
        h_dim = int(h_t.shape[1])
        so_stride = int(self_obs.shape[1])
        if (
            bsz <= 0
            or h_dim != self.d_model
            or int(self_obs.shape[0]) != bsz
            or so_stride < 9
            or tuple(h_mem_prev.shape) != (bsz, self.num_cells, self.mem_dim)
            or h_t.device.type != "cpu"
            or h_t.dtype != torch.float32
            or h_t.stride(1) != 1
            or h_t.stride(0) < 0
            or (bsz > 1 and h_t.stride(0) < h_dim)
            or self_obs.device.type != "cpu"
            or self_obs.dtype != torch.float32
            or not self_obs.is_contiguous()
            or h_mem_prev.device.type != "cpu"
            or h_mem_prev.dtype != torch.float32
            or not h_mem_prev.is_contiguous()
        ):
            return None
        lib = _get_c99_fast_lib()
        if lib is None or not hasattr(lib, "ts_spatial_mem_write_actor_cpu"):
            return None
        packed = self._get_c99_write_packed()
        if packed is None:
            return None
        w0_ptr, b0_ptr, ln_w_ptr, ln_b_ptr, w1_ptr, b1_ptr, dl_ptr, _hd, hid_dim = packed
        dims_np = _normalize_env_dims_np(env_dims, (bsz,))
        if dims_np is not None:
            dims_c = np.ascontiguousarray(dims_np, dtype=np.float32)
            dims_ptr = int(dims_c.ctypes.data)
        else:
            dims_c = None
            dims_ptr = 0
        h_stride = 0 if bsz == 1 else int(h_t.stride(0))
        out_t = torch.empty((bsz, self.num_cells, self.mem_dim), dtype=torch.float32)
        rc = lib.ts_spatial_mem_write_actor_cpu(
            h_mem_prev.data_ptr(),
            h_t.data_ptr(),
            h_dim,
            h_stride,
            self_obs.data_ptr(),
            so_stride,
            bsz,
            self.grid_size,
            self.mem_dim,
            hid_dim,
            rho,
            w0_ptr,
            b0_ptr,
            ln_w_ptr,
            ln_b_ptr,
            float(self.write_net[1].eps),
            w1_ptr,
            b1_ptr,
            dl_ptr,
            dims_ptr,
            out_t.data_ptr(),
        )
        if rc != 0:
            return None
        return out_t

    def _write_ab(
        self,
        h_in: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        g_sz = self.grid_size
        dims_t = _normalize_env_dims_torch(env_dims, tuple(self_obs.shape[:-1]), device=self_obs.device)
        if dims_t is None:
            ex = _safe_grid_floor_torch(self_obs[..., 0].float() * float(g_sz), g_sz)
            ey = _safe_grid_floor_torch(self_obs[..., 1].float() * float(g_sz), g_sz)
        else:
            scale_pg = float(OBS_POS_SCALE) * float(g_sz)
            ex = _safe_grid_floor_torch((self_obs[..., 0].float() * scale_pg) / dims_t, g_sz)
            ey = _safe_grid_floor_torch((self_obs[..., 1].float() * scale_pg) / dims_t, g_sz)
        c_t = ey * g_sz + ex
        w_t = F.one_hot(c_t, self.num_cells).to(torch.float32).unsqueeze(-1)  # (..., 64, 1)
        alive_f = (self_obs[..., 8].float() > 0.5).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # (..., 1, 1)

        gate_logit, val_raw = self.write_net(h_in).chunk(2, dim=-1)  # (..., mem_dim)
        g_t = torch.sigmoid(gate_logit.float())
        gamma = torch.sigmoid(self.decay_logit.float())
        if rho != 1.0:
            g_t = -torch.expm1(rho * torch.log1p(-g_t.clamp(min=0.0, max=1.0 - 1e-7)))
            gamma = gamma.pow(rho)
        v_t = torch.tanh(val_raw.float())

        g_u = g_t.unsqueeze(-2)  # (..., 1, mem_dim)
        v_u = v_t.unsqueeze(-2)  # (..., 1, mem_dim)
        gamma_u = gamma.view(*([1] * (w_t.ndim - 1)), self.mem_dim)

        a_t = ((1.0 - w_t) * gamma_u + w_t * (1.0 - g_u)) * alive_f
        b_t = (w_t * g_u * v_u) * alive_f
        return a_t, b_t

    def step_write(
        self,
        h_t: torch.Tensor,
        self_obs: torch.Tensor,
        h_mem_prev: torch.Tensor,
        *,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Single-tick fp32 spatial grid memory update returning ``(..., 64, mem_dim)`` fp32."""
        a_t, b_t = self._write_ab(h_t, self_obs, clock_ratio=clock_ratio, env_dims=env_dims)
        return a_t * h_mem_prev.float() + b_t

    def step_write_cpu(
        self,
        h_t: torch.Tensor,
        so_np: np.ndarray,
        prev_sm: torch.Tensor,
        bsz: int,
        *,
        clock_ratio: float = 1.0,
        env_dims: Any = None,
        c99_lib: Any = None,
    ) -> torch.Tensor:
        """Single-tick CPU spatial grid memory write (C99 scaled/unscaled or NumPy fallback)."""
        import ctypes

        g_sz = int(self.grid_size)
        d_md = int(self.mem_dim)
        rho_sm = float(clock_ratio)
        prev_np = np.ascontiguousarray(
            prev_sm.numpy() if prev_sm.dtype == torch.float32 else prev_sm.float().numpy(),
            dtype=np.float32,
        )
        wn_out = np.ascontiguousarray(self.write_net(h_t).float().numpy(), dtype=np.float32)
        d_logit_np = self.decay_logit.detach().float().numpy()
        gamma_np = 1.0 / (1.0 + np.exp(-np.clip(d_logit_np, -80.0, 80.0)))
        if rho_sm != 1.0:
            gamma_np = np.power(gamma_np, np.float32(rho_sm))
        gamma_np = np.ascontiguousarray(gamma_np, dtype=np.float32)
        so_c = np.ascontiguousarray(so_np, dtype=np.float32)
        dims_c = None
        if env_dims is not None:
            raw_dims = env_dims.detach().cpu().numpy() if hasattr(env_dims, "detach") else np.asarray(env_dims)
            dims_arr = np.asarray(raw_dims, dtype=np.float32)
            if dims_arr.ndim == 0:
                dims_c = np.full((bsz,), float(dims_arr), dtype=np.float32)
            elif dims_arr.ndim == 1 and dims_arr.shape[0] == 1:
                dims_c = np.full((bsz,), float(dims_arr[0]), dtype=np.float32)
            elif dims_arr.ndim == 1 and dims_arr.shape[0] == bsz:
                dims_c = np.ascontiguousarray(dims_arr, dtype=np.float32)
            else:
                raise ValueError(f"env_dims must have shape ({bsz},) or scalar, got {dims_arr.shape}")
            bad = ~(np.isfinite(dims_c) & (dims_c > np.float32(0.0)))
            if bool(bad.any()):
                dims_c = dims_c.copy()
                dims_c[bad] = np.float32(64.0)
        if c99_lib is not None:
            if dims_c is not None and hasattr(c99_lib, "ts_spatial_mem_step_write_cpu_scaled"):
                out_sm = np.empty_like(prev_np)
                c99_lib.ts_spatial_mem_step_write_cpu_scaled(
                    prev_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    wn_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    gamma_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(so_c.shape[1]),
                    int(bsz),
                    g_sz,
                    d_md,
                    rho_sm,
                    out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dims_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                return torch.from_numpy(out_sm)
            if dims_c is None and hasattr(c99_lib, "ts_spatial_mem_step_write_cpu"):
                out_sm = np.empty_like(prev_np)
                c99_lib.ts_spatial_mem_step_write_cpu(
                    prev_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    wn_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    gamma_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(so_c.shape[1]),
                    int(bsz),
                    g_sz,
                    d_md,
                    rho_sm,
                    out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                return torch.from_numpy(out_sm)
        g_logit = wn_out[:, :d_md]
        v_raw = wn_out[:, d_md:]
        g_t = (1.0 / (1.0 + np.exp(-np.clip(g_logit, -80.0, 80.0)))).astype(np.float32)
        if rho_sm != 1.0:
            g_t = (-np.expm1(np.float32(rho_sm) * np.log1p(-np.clip(g_t, 0.0, 1.0 - 1e-7)))).astype(
                np.float32
            )
        v_t = np.tanh(v_raw).astype(np.float32)
        if dims_c is not None:
            scale_pg = np.float32(64.0 * g_sz)
            ex = np.clip(np.floor((so_c[:, 0] * scale_pg) / dims_c).astype(np.int64), 0, g_sz - 1)
            ey = np.clip(np.floor((so_c[:, 1] * scale_pg) / dims_c).astype(np.int64), 0, g_sz - 1)
        else:
            ex = np.clip(np.floor(so_c[:, 0] * np.float32(g_sz)).astype(np.int64), 0, g_sz - 1)
            ey = np.clip(np.floor(so_c[:, 1] * np.float32(g_sz)).astype(np.int64), 0, g_sz - 1)
        c_t = ey * g_sz + ex
        alive_np = so_c[:, 8] > np.float32(0.5)
        out_sm = prev_np * gamma_np[None, None, :]
        b_ar = np.arange(bsz, dtype=np.int64)
        out_sm[b_ar, c_t, :] = (np.float32(1.0) - g_t) * prev_np[b_ar, c_t, :] + g_t * v_t
        if not bool(alive_np.all()):
            out_sm[~alive_np] = np.float32(0.0)
        return torch.from_numpy(out_sm)

    def unroll_write(
        self,
        h_seq: torch.Tensor,
        self_obs_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_h_mem: torch.Tensor,
        *,
        restore_h_mem: torch.Tensor | None = None,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact fp32 O(log T) Hillis-Steele parallel scan over ``(T, B, 64, mem_dim)``."""
        t_len = int(h_seq.shape[0])
        a_step, b_step = self._write_ab(h_seq, self_obs_seq, clock_ratio=clock_ratio, env_dims=env_dims)
        keep = (~done_prev_seq.bool()).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # (T, B, 1, 1)

        a = a_step * keep
        b = b_step
        if restore_h_mem is not None:
            b = b + a_step * (1.0 - keep) * restore_h_mem.float()

        b0 = a[0] * init_h_mem.float() + b[0]
        if t_len == 1:
            return b0.unsqueeze(0), b0
        b = torch.cat([b0.unsqueeze(0), b[1:]], dim=0)

        step = 1
        while step < t_len:
            b = torch.cat([b[:step], a[step:] * b[:-step] + b[step:]], dim=0)
            if (step << 1) < t_len:
                a = torch.cat([a[:step], a[step:] * a[:-step]], dim=0)
            step <<= 1
        return b, b[-1]

    def read_actor(
        self,
        h_mem: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Heading-aligned 5x5 or 7x7 foveated read + global mean/max -> ``(*lead, d_model)`` (0 when dead).

        Args:
            env_dims: optional per-env logical map dim in meters (defaults to ``OBS_POS_SCALE`` = 64 m).
        """
        if h_mem.ndim >= 3 and h_mem.shape[-2] == self.grid_size and h_mem.shape[-3] == self.grid_size:
            lead = h_mem.shape[:-3]
        else:
            lead = h_mem.shape[:-2]
        bsz = math.prod(lead) if lead else 1
        w = self.read_net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        mem_grid = h_mem.reshape(bsz, self.grid_size, self.grid_size, self.mem_dim)
        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])

        if (
            mem_grid.device.type == "cpu"
            and so_flat.device.type == "cpu"
            and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            dims_np = _normalize_env_dims_np(env_dims, lead)
            if (
                not self.training
                and bsz > 0
                and mem_grid.dtype == torch.float32
                and so_flat.dtype == torch.float32
                and mem_grid.is_contiguous()
                and so_flat.is_contiguous()
                and so_flat.shape[-1] >= 6
                and out_dtype == torch.float32
                and not self._read_net_has_hooks()
            ):
                lib = _get_c99_fast_lib()
                if lib is not None and hasattr(lib, "ts_spatial_mem_read_actor_cpu"):
                    packed = self._get_c99_read_packed()
                    if packed is not None:
                        (
                            w0_ptr,
                            b0_ptr,
                            ln_w_ptr,
                            ln_b_ptr,
                            w1_ptr,
                            fwd_ptr,
                            lat_ptr,
                            n_pts,
                            read_in_dim,
                            hid_dim,
                        ) = packed
                        if dims_np is not None:
                            dims_c = np.ascontiguousarray(dims_np, dtype=np.float32)
                            dims_ptr = int(dims_c.ctypes.data)
                        else:
                            dims_c = None
                            dims_ptr = 0
                        out_t = torch.empty((bsz, self.d_model), dtype=torch.float32)
                        so_stride = int(so_flat.shape[1])
                        rc = lib.ts_spatial_mem_read_actor_cpu(
                            mem_grid.data_ptr(),
                            bsz,
                            self.grid_size,
                            self.grid_size,
                            self.mem_dim,
                            so_flat.data_ptr(),
                            so_stride,
                            fwd_ptr,
                            lat_ptr,
                            n_pts,
                            dims_ptr,
                            read_in_dim,
                            hid_dim,
                            self.d_model,
                            w0_ptr,
                            b0_ptr,
                            ln_w_ptr,
                            ln_b_ptr,
                            float(self.read_net[1].eps),
                            w1_ptr,
                            out_t.data_ptr(),
                        )
                        if rc == 0:
                            return out_t.reshape(*lead, self.d_model)

            mem_np = mem_grid.detach().numpy() if mem_grid.dtype == torch.float32 else mem_grid.detach().float().numpy()
            so_np = so_flat.detach().numpy() if so_flat.dtype == torch.float32 else so_flat.detach().float().numpy()
            feats_np = _bilinear_stencil_feats_cpu(
                mem_np, so_np, self._fwd_flat_np, self._lat_flat_np, include_max=True, env_dims=dims_np
            )
            feats = torch.from_numpy(feats_np)
            if out_dtype != torch.float32:
                feats = feats.to(dtype=out_dtype)
            out = self.read_net(feats)
            if so_flat.shape[-1] > 8:
                alive_np = so_np[:, 8] > np.float32(0.5)
                if not bool(alive_np.all()):
                    out = out * torch.from_numpy(alive_np.astype(np.float32)[:, None]).to(dtype=out.dtype)
            return out.reshape(*lead, self.d_model)

        mem_nchw = mem_grid.permute(0, 3, 1, 2).float()  # (B, mem_dim, 8, 8)
        dims_t = _normalize_env_dims_torch(env_dims, lead, device=mem_grid.device)
        grid, _, _ = _heading_stencil_grid_torch(
            so_flat, self.stencil_offsets[..., 0], self.stencil_offsets[..., 1], self.grid_size, self.grid_size, dims_t
        )  # (B, K, K, 2)

        sampled = F.grid_sample(
            mem_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (B, mem_dim, K, K)
        g_mean = mem_nchw.mean(dim=(-2, -1))  # (B, mem_dim)
        g_max = mem_nchw.amax(dim=(-2, -1))   # (B, mem_dim)
        feats = torch.cat(
            [sampled.reshape(bsz, self.num_stencil_pts * self.mem_dim), g_mean, g_max], dim=-1
        ).to(dtype=out_dtype)

        out = self.read_net(feats)
        if so_flat.shape[-1] > 8:
            alive_f = (so_flat[:, 8:9] > 0.5).to(dtype=out.dtype)
            out = out * alive_f
        return out.reshape(*lead, self.d_model)


# ---------------------------------------------------------------------------
# Nav Loop T9 (#1011 Backlog #4) — Episodic Revisit & Realized-Slip Memory
# ---------------------------------------------------------------------------
_REVISIT_EGO_MAT_NP = np.stack(
    [np.asarray(EGO_DIR_COS, dtype=np.float32), np.asarray(EGO_DIR_SIN, dtype=np.float32)],
    axis=1,
)  # (8, 2)
_REVISIT_WORLD_MAT_NP = np.stack(
    [np.asarray(_REVISIT_WORLD_DX, dtype=np.float32), np.asarray(_REVISIT_WORLD_DY, dtype=np.float32)],
    axis=1,
)  # (8, 2)
# Prebuilt CPU fp32 tensors for standalone callers (avoids Dynamo new_tensor(np_array)
# lowering to torch.tensor(sourceTensor) lifted-copy warnings in compiled graphs).
_REVISIT_EGO_MAT_T = torch.from_numpy(_REVISIT_EGO_MAT_NP.copy())  # (8, 2)
_REVISIT_WORLD_MAT_T = torch.from_numpy(_REVISIT_WORLD_MAT_NP.copy())  # (8, 2)


REVISIT_MEM_OFFSETS_5X5: tuple[float, ...] = (-16.0, -6.0, 0.0, 6.0, 16.0)
REVISIT_MEM_OFFSETS_7X7: tuple[float, ...] = (-16.0, -6.0, -2.0, 0.0, 2.0, 6.0, 16.0)
REVISIT_MEM_5X5_TO_7X7_IDX: tuple[int, ...] = (0, 1, 3, 5, 6)


def revisit_grid_memory_param_count(
    d_model: int = 128,
    mem_dim: int = REVISIT_MEM_DIM,
    hidden_dim: int = REVISIT_MEM_HIDDEN_DIM,
    *,
    local_ring: bool = False,
) -> int:
    """Exact parameter count of ``RevisitGridMemory`` (8,448 for 5x5, 12,288 for 7x7 ``local_ring`` at ``d_model=128``)."""
    dm = int(d_model)
    md = int(mem_dim)
    hd = int(hidden_dim)
    n_pts = 49 if local_ring else 25
    read_in = n_pts * md + 8
    return (read_in * hd + hd) + (2 * hd) + (hd * dm)


def _compute_revisit_slip_write_np(
    so_np: np.ndarray,
    prev_act_np: np.ndarray | None,
    prev_xy_np: np.ndarray | None,
    *,
    ego_move_frame: bool,
    rule_card_np: np.ndarray | None = None,
    has_prev_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D CPU fp32 NumPy realized-slip write signal matching ``compute_revisit_slip_write``."""
    bsz = int(so_np.shape[0])
    slip_mag = np.zeros((bsz,), dtype=np.float32)
    cmd_wx = np.zeros((bsz,), dtype=np.float32)
    cmd_wy = np.zeros((bsz,), dtype=np.float32)
    if (
        prev_act_np is None
        or prev_xy_np is None
        or so_np.shape[-1] < 9
        or prev_act_np.shape[-1] < 9
        or prev_xy_np.shape[-1] < 2
    ):
        return slip_mag, cmd_wx, cmd_wy
    if bsz <= 16:
        has_v = so_np.shape[-1] > 37
        has_e = so_np.shape[-1] > 56
        has_rc = rule_card_np is not None and rule_card_np.shape[-1] > 7
        rc_single = has_rc and rule_card_np.shape[0] == 1  # type: ignore[union-attr]
        mat = _REVISIT_EGO_MAT_NP if ego_move_frame else _REVISIT_WORLD_MAT_NP
        pos_scale = float(OBS_POS_SCALE)
        hz = _REVISIT_TICK_HZ
        inv_vr = 1.0 / _REVISIT_V_REF
        for b in range(bsz):
            if not (float(so_np[b, 8]) > 0.5):
                continue
            if has_prev_np is not None and not bool(has_prev_np[b]):
                continue
            if has_v and not (float(so_np[b, 37]) <= 0.5):
                continue
            if has_e and not (float(so_np[b, 56]) <= 1e-4):
                continue
            if has_rc and not (float(rule_card_np[0 if rc_single else b, 7]) <= 1e-4):  # type: ignore[index]
                continue
            pa_row = prev_act_np[b]
            wm = 0.0
            c0 = 0.0
            c1 = 0.0
            pa_bad = False
            for k in range(8):
                v = float(pa_row[1 + k])
                if not math.isfinite(v):
                    pa_bad = True
                    break
                if v != 0.0:
                    wm += v
                    c0 += v * float(mat[k, 0])
                    c1 += v * float(mat[k, 1])
            if pa_bad or not (wm > 0.0) or not math.isfinite(wm) or not math.isfinite(c0) or not math.isfinite(c1):
                continue
            if wm > 1.0:
                wm = 1.0
            vx = (float(so_np[b, 0]) * pos_scale - float(prev_xy_np[b, 0])) * hz
            vy = (float(so_np[b, 1]) * pos_scale - float(prev_xy_np[b, 1])) * hz
            if not math.isfinite(vx) or not math.isfinite(vy):
                continue
            head_ok_b = False
            ca = 0.0
            sa = 0.0
            if ego_move_frame:
                ca_r = float(so_np[b, 4])
                sa_r = float(so_np[b, 5])
                hn_r = math.hypot(ca_r, sa_r)
                if not math.isfinite(ca_r) or not math.isfinite(sa_r) or not math.isfinite(hn_r):
                    continue
                hn = 1e-6 if hn_r < 1e-6 else hn_r
                ca = ca_r / hn
                sa = sa_r / hn
                head_ok_b = True
                wx_b = (c0 * ca - c1 * sa) * wm
                wy_b = (c0 * sa + c1 * ca) * wm
            else:
                ca_r = float(so_np[b, 4])
                sa_r = float(so_np[b, 5])
                hn_r = math.hypot(ca_r, sa_r)
                if math.isfinite(ca_r) and math.isfinite(sa_r) and math.isfinite(hn_r) and hn_r >= 1e-6:
                    ca = ca_r / hn_r
                    sa = sa_r / hn_r
                    head_ok_b = True
                wx_b = c0 * wm
                wy_b = c1 * wm
            if not math.isfinite(wx_b) or not math.isfinite(wy_b):
                continue
            cn = math.hypot(wx_b, wy_b)
            if not math.isfinite(cn):
                continue
            ux = (wx_b / cn) if cn > 1e-6 else 0.0
            uy = (wy_b / cn) if cn > 1e-6 else 0.0
            v_along = vx * ux + vy * uy
            v_mult = 1.0
            if so_np.shape[-1] > 60:
                pv = float(so_np[b, 60])
                if pv > 0.75:
                    v_mult *= 0.25
                elif pv > 0.25:
                    v_mult *= 0.60
            if head_ok_b and cn > 1e-6:
                pa_dot = ux * ca + uy * sa
                if pa_dot < -0.2:
                    v_mult *= 0.72
                elif pa_dot < 0.5:
                    v_mult *= 0.85
            if so_np.shape[-1] > 35:
                sup_v = float(so_np[b, 35])
                if math.isfinite(sup_v):
                    v_mult *= 1.0 - 0.15 * max(0.0, min(1.0, sup_v))
            if so_np.shape[-1] > 49 and float(so_np[b, 49]) > 0.5:
                v_mult *= 0.85
            v_ref = max(0.25, _REVISIT_V_REF * v_mult)
            sm = 1.0 - v_along / v_ref
            if not math.isfinite(sm) or not (sm > 0.0):
                continue
            if sm > 1.0:
                sm = 1.0
            slip_mag[b] = sm * wm
            cmd_wx[b] = wx_b
            cmd_wy[b] = wy_b
        return slip_mag, cmd_wx, cmd_wy
    pa_dirs = prev_act_np[:, 1:9]
    pa_ok = np.isfinite(pa_dirs).all(axis=-1)
    safe_pa_raw = np.where(pa_ok[:, None], pa_dirs, np.float32(0.0))
    was_moving = np.clip(safe_pa_raw.sum(axis=-1), 0.0, 1.0)
    valid_b = (so_np[:, 8] > np.float32(0.5)) & pa_ok & (was_moving > np.float32(0.0))
    if has_prev_np is not None:
        valid_b &= has_prev_np != 0
    if so_np.shape[-1] > 37:
        valid_b &= so_np[:, 37] <= np.float32(0.5)
    if so_np.shape[-1] > 56:
        valid_b &= so_np[:, 56] <= np.float32(1e-4)
    if rule_card_np is not None and rule_card_np.shape[-1] > 7:
        valid_b &= rule_card_np[:, 7] <= np.float32(1e-4)

    pos_scale = np.float32(OBS_POS_SCALE)
    hz = np.float32(_REVISIT_TICK_HZ)
    vx = (so_np[:, 0] * pos_scale - prev_xy_np[:, 0]) * hz
    vy = (so_np[:, 1] * pos_scale - prev_xy_np[:, 1]) * hz
    valid_b &= np.isfinite(vx) & np.isfinite(vy)
    safe_pa = np.where(valid_b[:, None], pa_dirs, np.float32(0.0))

    ca_raw = so_np[:, 4]
    sa_raw = so_np[:, 5]
    hn_raw = np.hypot(ca_raw, sa_raw)
    head_ok_n = np.isfinite(ca_raw) & np.isfinite(sa_raw) & np.isfinite(hn_raw)
    if ego_move_frame:
        valid_b &= head_ok_n
        hn = np.maximum(np.where(valid_b, hn_raw, np.float32(1.0)), np.float32(1e-6))
        ca = np.where(valid_b, ca_raw, np.float32(0.0)) / hn
        sa = np.where(valid_b, sa_raw, np.float32(0.0)) / hn
        cmd_el = safe_pa @ _REVISIT_EGO_MAT_NP
        wx_raw = (cmd_el[:, 0] * ca - cmd_el[:, 1] * sa) * was_moving
        wy_raw = (cmd_el[:, 0] * sa + cmd_el[:, 1] * ca) * was_moving
        dir_ok_n = valid_b
    else:
        dir_ok_n = head_ok_n & (hn_raw >= np.float32(1e-6))
        hn = np.maximum(np.where(dir_ok_n, hn_raw, np.float32(1.0)), np.float32(1e-6))
        ca = np.where(dir_ok_n, ca_raw, np.float32(0.0)) / hn
        sa = np.where(dir_ok_n, sa_raw, np.float32(0.0)) / hn
        cmd_w = safe_pa @ _REVISIT_WORLD_MAT_NP
        wx_raw = cmd_w[:, 0] * was_moving
        wy_raw = cmd_w[:, 1] * was_moving
    valid_b &= np.isfinite(wx_raw) & np.isfinite(wy_raw)
    cn = np.hypot(np.where(valid_b, wx_raw, np.float32(0.0)), np.where(valid_b, wy_raw, np.float32(0.0)))
    valid_b &= np.isfinite(cn)
    cn_ok = cn > np.float32(1e-6)
    cn_s = np.maximum(cn, np.float32(1e-6))
    ux = np.where(valid_b & cn_ok, wx_raw, np.float32(0.0)) / cn_s
    uy = np.where(valid_b & cn_ok, wy_raw, np.float32(0.0)) / cn_s
    v_along = np.where(valid_b, vx * ux + vy * uy, np.float32(0.0))
    v_mult = np.ones((bsz,), dtype=np.float32)
    if so_np.shape[-1] > 60:
        pv = so_np[:, 60]
        v_mult *= np.where(pv > np.float32(0.75), np.float32(0.25), np.where(pv > np.float32(0.25), np.float32(0.60), np.float32(1.0)))
    pa_dot = ux * ca + uy * sa
    dir_m = np.where(pa_dot < np.float32(-0.2), np.float32(0.72), np.where(pa_dot < np.float32(0.5), np.float32(0.85), np.float32(1.0)))
    v_mult *= np.where(dir_ok_n & cn_ok, dir_m, np.float32(1.0))
    if so_np.shape[-1] > 35:
        sup = so_np[:, 35]
        v_mult *= np.where(np.isfinite(sup), np.float32(1.0) - np.float32(0.15) * np.clip(sup, 0.0, 1.0), np.float32(1.0))
    if so_np.shape[-1] > 49:
        v_mult *= np.where(so_np[:, 49] > np.float32(0.5), np.float32(0.85), np.float32(1.0))
    v_ref = np.maximum(np.float32(0.25), v_mult * np.float32(_REVISIT_V_REF))
    raw_sm = np.clip(np.float32(1.0) - v_along / v_ref, 0.0, 1.0)
    valid_b &= np.isfinite(raw_sm) & (raw_sm > np.float32(0.0))
    slip_mag = np.where(valid_b, raw_sm * was_moving, np.float32(0.0)).astype(np.float32, copy=False)
    cmd_wx = np.where(valid_b, wx_raw, np.float32(0.0)).astype(np.float32, copy=False)
    cmd_wy = np.where(valid_b, wy_raw, np.float32(0.0)).astype(np.float32, copy=False)
    return slip_mag, cmd_wx, cmd_wy


def compute_revisit_slip_write(
    self_obs: torch.Tensor,
    prev_act: torch.Tensor | None,
    prev_xy: torch.Tensor | None,
    *,
    ego_move_frame: bool = True,
    rule_card: torch.Tensor | None = None,
    move_mat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute post-collision realized-slip write signal ``(slip_mag, cmd_wx, cmd_wy)``.

    Uses true displacement velocity ``(xy_t - prev_xy) * 20 Hz`` (never pre-collision
    ``self_obs[2:4]``). Emits exact zeros on dead, idle, vault, dynamic-evade, action-delay
    mutator games (``rule_card[..., 7] > 1e-4`` disables slip writes game-wide), or
    ``prev_xy is None`` ticks so ``RevisitGridMemory`` never fabricates slip traces.
    """
    lead = self_obs.shape[:-1]
    if (
        prev_act is None
        or prev_xy is None
        or self_obs.shape[-1] < 9
        or prev_act.shape[-1] < 9
        or prev_xy.shape[-1] < 2
    ):
        z = self_obs.new_zeros(lead, dtype=torch.float32)
        return z, z, z

    so = self_obs if self_obs.dtype == torch.float32 else self_obs.float()
    pa = prev_act if prev_act.dtype == torch.float32 else prev_act.float()
    pxy = prev_xy if prev_xy.dtype == torch.float32 else prev_xy.float()
    pa_dirs = pa[..., 1:9]
    pa_ok = torch.isfinite(pa_dirs).all(dim=-1)
    safe_pa_raw = torch.where(pa_ok.unsqueeze(-1), pa_dirs, torch.zeros_like(pa_dirs))
    was_moving = safe_pa_raw.sum(dim=-1).clamp(0.0, 1.0)
    valid_b = (so[..., 8] > 0.5) & pa_ok & (was_moving > 0.0)
    if so.shape[-1] > 37:
        valid_b = valid_b & (so[..., 37] <= 0.5)
    if so.shape[-1] > 56:
        valid_b = valid_b & (so[..., 56] <= 1e-4)
    if rule_card is not None and rule_card.shape[-1] > 7:
        rc = rule_card if rule_card.dtype == torch.float32 else rule_card.float()
        valid_b = valid_b & (rc[..., 7] <= 1e-4)

    pos_scale = float(OBS_POS_SCALE)
    vx = (so[..., 0] * pos_scale - pxy[..., 0]) * _REVISIT_TICK_HZ
    vy = (so[..., 1] * pos_scale - pxy[..., 1]) * _REVISIT_TICK_HZ
    zeros = torch.zeros_like(was_moving)
    ones = torch.ones_like(was_moving)
    v_ok = torch.isfinite(vx) & torch.isfinite(vy)
    valid_b = valid_b & v_ok

    safe_pa = torch.where(valid_b.unsqueeze(-1), pa_dirs, torch.zeros_like(pa_dirs))
    src_mat = (
        move_mat
        if (move_mat is not None and move_mat.dtype == torch.float32)
        else (_REVISIT_EGO_MAT_T if ego_move_frame else _REVISIT_WORLD_MAT_T)
    )
    mat = src_mat if src_mat.device == so.device else src_mat.to(device=so.device)
    ca_raw = so[..., 4]
    sa_raw = so[..., 5]
    # Guard non-finite heading AND (0, 0) before hypot:
    # d(hypot(0, 0))/da = 0/0 = NaN even behind clamp_min(1e-6).
    head_fin = torch.isfinite(ca_raw) & torch.isfinite(sa_raw)
    nz = (ca_raw != 0.0) | (sa_raw != 0.0)
    ca_s = torch.where(head_fin, ca_raw, zeros)
    sa_s = torch.where(head_fin, sa_raw, zeros)
    ca_h = torch.where(head_fin & nz, ca_s, ones)
    sa_h = torch.where(head_fin & nz, sa_s, zeros)
    hn_raw = torch.hypot(ca_h, sa_h)
    head_ok = head_fin & torch.isfinite(hn_raw)
    if ego_move_frame:
        valid_b = valid_b & head_ok
        dir_ok = valid_b
        hn = torch.where(valid_b, hn_raw, ones).clamp_min(1e-6)
        ca = torch.where(valid_b & nz, ca_s, zeros) / hn
        sa = torch.where(valid_b & nz, sa_s, zeros) / hn
        with torch.autocast(device_type=so.device.type, enabled=False):
            cmd_el = torch.matmul(safe_pa.float(), mat)
        wx_raw = (cmd_el[..., 0] * ca - cmd_el[..., 1] * sa) * was_moving
        wy_raw = (cmd_el[..., 0] * sa + cmd_el[..., 1] * ca) * was_moving
    else:
        dir_ok = head_ok & (hn_raw >= 1e-6) & nz
        hn = torch.where(dir_ok, hn_raw, ones).clamp_min(1e-6)
        ca = torch.where(dir_ok, ca_s, zeros) / hn
        sa = torch.where(dir_ok, sa_s, zeros) / hn
        with torch.autocast(device_type=so.device.type, enabled=False):
            cmd_w = torch.matmul(safe_pa.float(), mat)
        wx_raw = cmd_w[..., 0] * was_moving
        wy_raw = cmd_w[..., 1] * was_moving
    cmd_ok = torch.isfinite(wx_raw) & torch.isfinite(wy_raw)
    cn_nz = (wx_raw != 0.0) | (wy_raw != 0.0)
    wx_h = torch.where(valid_b & cmd_ok & cn_nz, wx_raw, ones)
    wy_h = torch.where(valid_b & cmd_ok & cn_nz, wy_raw, zeros)
    cn_raw = torch.hypot(wx_h, wy_h)
    valid_b = valid_b & cmd_ok & torch.isfinite(cn_raw)
    cn_ok = cn_nz & (cn_raw > 1e-6)
    cn_s = torch.where(valid_b & cn_ok, cn_raw, ones).clamp_min(1e-6)
    ux = torch.where(valid_b & cn_ok, wx_raw, zeros) / cn_s
    uy = torch.where(valid_b & cn_ok, wy_raw, zeros) / cn_s
    safe_vx = torch.where(valid_b, vx, zeros)
    safe_vy = torch.where(valid_b, vy, zeros)
    v_along = safe_vx * ux + safe_vy * uy
    v_mult = ones
    if so.shape[-1] > 60:
        pv = so[..., 60]
        v_mult = v_mult * torch.where(pv > 0.75, torch.full_like(ones, 0.25), torch.where(pv > 0.25, torch.full_like(ones, 0.60), ones))
    pa_dot = ux * ca + uy * sa
    dir_m = torch.where(pa_dot < -0.2, torch.full_like(ones, 0.72), torch.where(pa_dot < 0.5, torch.full_like(ones, 0.85), ones))
    v_mult = v_mult * torch.where(dir_ok & cn_ok, dir_m, ones)
    if so.shape[-1] > 35:
        sup = so[..., 35]
        sup_s = torch.where(torch.isfinite(sup), sup, zeros).clamp(0.0, 1.0)
        sup_m = torch.where(torch.isfinite(sup), 1.0 - 0.15 * sup_s, ones)
        v_mult = v_mult * sup_m
    if so.shape[-1] > 49:
        v_mult = v_mult * torch.where(so[..., 49] > 0.5, torch.full_like(ones, 0.85), ones)
    v_ref = (v_mult * float(_REVISIT_V_REF)).clamp_min(0.25)
    raw_sm = (1.0 - v_along / v_ref).clamp(0.0, 1.0)
    valid_b = valid_b & torch.isfinite(raw_sm) & (raw_sm > 0.0)
    slip_mag = torch.where(valid_b, raw_sm * was_moving, zeros)
    cmd_wx = torch.where(valid_b, wx_raw, zeros)
    cmd_wy = torch.where(valid_b, wy_raw, zeros)
    return slip_mag, cmd_wx, cmd_wy


class RevisitGridMemory(nn.Module):
    """C4-equivariant (approx. SO(2) under bilinear sampling) 16x16x5 episodic revisit & slip memory (Backlog #4, #1011).

    Parameter-free causal state transition (immune to sigmoid decay saturation and sparse-reward
    write discovery):
      - ch0: fast revisit dwell trace (4 s half-life, charge 0.15/tick; targets tight <=4 s bounces)
      - ch1: long episodic visited trace (45 s half-life, charge 0.10/tick; whole-round coverage)
      - ch2, ch3: world-frame directional realized-slip vector (30 s half-life, charge 0.25*slip_mag)
      - ch4: scalar realized-slip magnitude (30 s half-life, never cancels on opposing wall jams)

    Reads sample a heading-aligned 5x5 foveated stencil at ``(-16, -6, 0, +6, +16)`` m (or,
    with ``local_ring=True``, a 7x7 stencil at ``(-16, -6, -2, 0, +2, +6, +16)`` m closing the
    +/-6 m dead zone to detect tight +/-2 m doorway/hallway loops) in channel-major ``(5, n_pts)``
    layout (reusing C99 ``ts_bilinear_stencil_sample`` on CPU), rotate ``(ch2, ch3)`` and
    ``gmean[2:4]`` into the agent's heading frame ``(slip_fwd, slip_lat)``, and pass C4-invariant
    (approx. SO(2)-invariant) features (``n_pts*5 + 8``) through a Single-Zero Boundary MLP (only
    final linear weight zero-initialized, bias-free) for exact ``0.0`` step-0 logit diff on
    checkpoint upgrade.
    """

    def __init__(
        self,
        d_model: int = 128,
        grid_size: int = REVISIT_MEM_GRID,
        mem_dim: int = REVISIT_MEM_DIM,
        hidden_dim: int = REVISIT_MEM_HIDDEN_DIM,
        *,
        local_ring: bool = False,
    ) -> None:
        super().__init__()
        if int(mem_dim) != REVISIT_MEM_DIM:
            raise ValueError(f"RevisitGridMemory requires mem_dim={REVISIT_MEM_DIM}, got {mem_dim}")
        self.d_model = int(d_model)
        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.mem_dim = int(mem_dim)
        self.hidden_dim = int(hidden_dim)
        self.local_ring = bool(local_ring)

        gammas = [0.5 ** (1.0 / (_REVISIT_TICK_HZ * hl)) for hl in REVISIT_MEM_HALF_LIVES_S]
        self._base_gamma_np = np.asarray(gammas, dtype=np.float32)
        self._base_alpha_np = np.asarray(REVISIT_MEM_ALPHAS, dtype=np.float32)
        self.register_buffer("base_gamma", torch.tensor(gammas, dtype=torch.float32), persistent=False)
        self.register_buffer("base_alpha", torch.tensor(REVISIT_MEM_ALPHAS, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_revisit_ego_mat", torch.from_numpy(_REVISIT_EGO_MAT_NP.copy()), persistent=False
        )
        self.register_buffer(
            "_revisit_world_mat", torch.from_numpy(_REVISIT_WORLD_MAT_NP.copy()), persistent=False
        )

        if not self.local_ring:
            offs = torch.tensor([-16.0, -6.0, 0.0, 6.0, 16.0], dtype=torch.float32)
        else:
            offs = torch.tensor([-16.0, -6.0, -2.0, 0.0, 2.0, 6.0, 16.0], dtype=torch.float32)
        self.stencil_side = int(offs.shape[0])
        self.num_stencil_pts = self.stencil_side * self.stencil_side  # 25 (5x5) or 49 (7x7)
        fwd, lat = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("stencil_offsets", torch.stack([fwd, lat], dim=-1), persistent=False)  # (K, K, 2)
        self._fwd_flat_np = fwd.reshape(-1).numpy().copy()
        self._lat_flat_np = lat.reshape(-1).numpy().copy()

        read_in_dim = self.num_stencil_pts * self.mem_dim + 8  # 133 (5x5) or 253 (7x7)
        self.read_net = nn.Sequential(
            _ortho_init(nn.Linear(read_in_dim, self.hidden_dim)),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.d_model, bias=False),
        )
        nn.init.zeros_(self.read_net[-1].weight)
        self._c99_read_cache: tuple[Any, ...] | None = None
        self._c99_write_cache: tuple[Any, ...] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Strip raw ctypes pointer caches so copy.deepcopy / pickle never carry stale pointers.
        st = self.__dict__.copy()
        st["_c99_read_cache"] = None
        st["_c99_write_cache"] = None
        return st

    def _read_net_has_hooks(self) -> bool:
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return True
        rn = self._modules.get("read_net")
        if rn is None or rn._forward_hooks or rn._forward_pre_hooks or type(rn) is not nn.Sequential:
            return True
        for m in rn._modules.values():
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        return False

    def _get_c99_read_packed(self) -> tuple[Any, ...] | None:
        """Pack and cache CPU fp32 ctypes pointers for ``read_actor`` fused C99 call."""
        d = self.__dict__
        rn = self._modules.get("read_net")
        if rn is None:
            d["_c99_read_cache"] = None
            return None
        cached = d.get("_c99_read_cache")
        if cached is not None:
            try:
                (
                    r_rn, r_0, r_1, r_2, r_3,
                    p_w0, p_b0, p_lnw, p_lnb, p_w1,
                    meta0, meta1, meta2, meta3, meta4,
                    r_fwd, r_lat,
                ) = cached[0]
                rm = rn._modules
                if (
                    rn is r_rn
                    and len(rm) == 4
                    and rm.get("0") is r_0
                    and rm.get("1") is r_1
                    and rm.get("2") is r_2
                    and rm.get("3") is r_3
                    and d.get("_fwd_flat_np") is r_fwd
                    and d.get("_lat_flat_np") is r_lat
                    and r_0._parameters.get("weight") is p_w0 and (p_w0._version, p_w0.data_ptr(), p_w0.shape, p_w0.is_contiguous(), p_w0.dtype, p_w0.device) == meta0
                    and r_0._parameters.get("bias") is p_b0 and (p_b0._version, p_b0.data_ptr(), p_b0.shape, p_b0.is_contiguous(), p_b0.dtype, p_b0.device) == meta1
                    and r_1._parameters.get("weight") is p_lnw and (p_lnw._version, p_lnw.data_ptr(), p_lnw.shape, p_lnw.is_contiguous(), p_lnw.dtype, p_lnw.device) == meta2
                    and r_1._parameters.get("bias") is p_lnb and (p_lnb._version, p_lnb.data_ptr(), p_lnb.shape, p_lnb.is_contiguous(), p_lnb.dtype, p_lnb.device) == meta3
                    and r_3._parameters.get("weight") is p_w1 and (p_w1._version, p_w1.data_ptr(), p_w1.shape, p_w1.is_contiguous(), p_w1.dtype, p_w1.device) == meta4
                ):
                    return cached[1]
            except (AttributeError, IndexError, TypeError, ValueError):
                d["_c99_read_cache"] = None
                return None
        if (
            type(rn) is not nn.Sequential
            or len(rn) != 4
            or type(rn[0]) is not nn.Linear
            or type(rn[1]) is not nn.LayerNorm
            or type(rn[2]) is not nn.SiLU
            or type(rn[3]) is not nn.Linear
            or rn[3].bias is not None
        ):
            self._c99_read_cache = None
            return None
        l0, ln, l1 = rn[0], rn[1], rn[3]
        if l0.bias is None or ln.weight is None or ln.bias is None:
            self._c99_read_cache = None
            return None
        read_in_dim = int(l0.in_features)
        hid_dim = int(l0.out_features)
        d_model = int(l1.out_features)
        fwd_np = self._fwd_flat_np
        lat_np = self._lat_flat_np
        if (
            fwd_np.dtype != np.float32
            or lat_np.dtype != np.float32
            or not fwd_np.flags.c_contiguous
            or not lat_np.flags.c_contiguous
            or fwd_np.ndim != 1
            or lat_np.shape != fwd_np.shape
        ):
            self._c99_read_cache = None
            return None
        n_pts = int(fwd_np.shape[0])
        if (
            self.mem_dim != REVISIT_MEM_DIM
            or n_pts <= 0
            or n_pts > 100
            or not (0 < read_in_dim + 2 <= 512)
            or not (0 < hid_dim <= 128)
            or read_in_dim != n_pts * self.mem_dim + 8
            or int(ln.normalized_shape[0]) != hid_dim
            or int(l1.in_features) != hid_dim
            or d_model != self.d_model
        ):
            self._c99_read_cache = None
            return None
        params = (l0.weight, l0.bias, ln.weight, ln.bias, l1.weight)
        if (
            tuple(l0.weight.shape) != (hid_dim, read_in_dim)
            or tuple(l0.bias.shape) != (hid_dim,)
            or tuple(ln.weight.shape) != (hid_dim,)
            or tuple(ln.bias.shape) != (hid_dim,)
            or tuple(l1.weight.shape) != (d_model, hid_dim)
            or any(
                p.device.type != "cpu"
                or p.dtype != torch.float32
                or not p.is_contiguous()
                or p.is_inference()
                for p in params
            )
        ):
            self._c99_read_cache = None
            return None
        metas = tuple((p._version, p.data_ptr(), p.shape, p.is_contiguous(), p.dtype, p.device) for p in params)
        key = (
            rn, rn[0], rn[1], rn[2], rn[3],
            *params,
            *metas,
            fwd_np, lat_np,
        )
        w0_np = l0.weight.detach().numpy()
        b0_np = l0.bias.detach().numpy()
        ln_w_np = ln.weight.detach().numpy()
        ln_b_np = ln.bias.detach().numpy()
        w1_np = l1.weight.detach().numpy()
        kept_refs = (w0_np, b0_np, ln_w_np, ln_b_np, w1_np, fwd_np, lat_np)
        packed = (
            int(w0_np.ctypes.data),
            int(b0_np.ctypes.data),
            int(ln_w_np.ctypes.data),
            int(ln_b_np.ctypes.data),
            int(w1_np.ctypes.data),
            int(fwd_np.ctypes.data),
            int(lat_np.ctypes.data),
            n_pts,
            read_in_dim,
            hid_dim,
        )
        self._c99_read_cache = (key, packed, kept_refs)
        return packed

    def _get_c99_write_packed(self) -> tuple[int, int] | None:
        """Cache CPU fp32 ctypes pointers for ``_base_gamma_np`` / ``_base_alpha_np``."""
        d = self.__dict__
        g_np = d.get("_base_gamma_np")
        a_np = d.get("_base_alpha_np")
        cached = d.get("_c99_write_cache")
        if cached is not None and cached[0] is g_np and cached[1] is a_np:
            return cached[2]
        if (
            not isinstance(g_np, np.ndarray)
            or not isinstance(a_np, np.ndarray)
            or g_np.dtype != np.float32
            or a_np.dtype != np.float32
            or not g_np.flags.c_contiguous
            or not a_np.flags.c_contiguous
            or g_np.shape != (REVISIT_MEM_DIM,)
            or not (
                a_np.shape == (3,)
                or (a_np.shape == (REVISIT_MEM_DIM,) and bool(a_np[2] == a_np[3] == a_np[4]))
            )
        ):
            d["_c99_write_cache"] = None
            return None
        ptrs = (int(g_np.ctypes.data), int(a_np.ctypes.data))
        d["_c99_write_cache"] = (g_np, a_np, ptrs)
        return ptrs

    def _effective_rates_torch(self, clock_ratio: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        gamma = self.base_gamma.to(device=device, dtype=torch.float32)
        alpha = self.base_alpha.to(device=device, dtype=torch.float32)
        if rho != 1.0:
            gamma = gamma.pow(rho)
            alpha = -torch.expm1(rho * torch.log1p(-alpha.clamp(min=0.0, max=1.0 - 1e-7)))
        return gamma, alpha

    def _write_ab(
        self,
        self_obs: torch.Tensor,
        *,
        prev_act: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        prev_xy: torch.Tensor | None = None,
        ego_move_frame: bool = True,
        rule_card: torch.Tensor | None = None,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, alpha = self._effective_rates_torch(clock_ratio, self_obs.device)
        g_sz = self.grid_size
        dims_t = _normalize_env_dims_torch(env_dims, tuple(self_obs.shape[:-1]), device=self_obs.device)
        if dims_t is None:
            ex = _safe_grid_floor_torch(self_obs[..., 0].float() * float(g_sz), g_sz)
            ey = _safe_grid_floor_torch(self_obs[..., 1].float() * float(g_sz), g_sz)
        else:
            scale_pg = float(OBS_POS_SCALE) * float(g_sz)
            ex = _safe_grid_floor_torch((self_obs[..., 0].float() * scale_pg) / dims_t, g_sz)
            ey = _safe_grid_floor_torch((self_obs[..., 1].float() * scale_pg) / dims_t, g_sz)
        c_t = ey * g_sz + ex
        w_t = F.one_hot(c_t, self.num_cells).to(torch.float32).unsqueeze(-1)  # (..., 256, 1)
        alive_f = (self_obs[..., 8].float() > 0.5).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # (..., 1, 1)

        pa_eff = prev_act
        if pa_eff is not None and has_prev is not None:
            pa_eff = pa_eff * has_prev.to(device=pa_eff.device, dtype=pa_eff.dtype).unsqueeze(-1)
        slip_mag, cmd_wx, cmd_wy = compute_revisit_slip_write(
            self_obs,
            pa_eff,
            prev_xy,
            ego_move_frame=ego_move_frame,
            rule_card=rule_card,
            move_mat=self._revisit_ego_mat if ego_move_frame else self._revisit_world_mat,
        )
        lead_ones = torch.ones_like(slip_mag)
        a_v0 = alpha[0] * lead_ones
        a_v1 = alpha[1] * lead_ones
        a_sl = alpha[2] * slip_mag
        a_ch = torch.stack((a_v0, a_v1, a_sl, a_sl, a_sl), dim=-1).unsqueeze(-2)  # (..., 1, 5)
        tgt_ch = torch.stack((lead_ones, lead_ones, cmd_wx, cmd_wy, lead_ones), dim=-1).unsqueeze(-2)  # (..., 1, 5)
        gamma_u = gamma.view(*([1] * (w_t.ndim - 1)), self.mem_dim)

        # m_t = ((1 - w_t * alpha_ch) * gamma * alive) * m_{t-1} + (w_t * alpha_ch * tgt_ch * alive)
        a_t = ((1.0 - w_t * a_ch) * gamma_u) * alive_f
        b_t = (w_t * a_ch * tgt_ch) * alive_f
        return a_t, b_t

    def step_write(
        self,
        self_obs: torch.Tensor,
        h_mem_prev: torch.Tensor,
        *,
        prev_act: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        prev_xy: torch.Tensor | None = None,
        ego_move_frame: bool = True,
        rule_card: torch.Tensor | None = None,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Single-tick fp32 revisit & slip grid update returning ``(..., 256, 5)`` fp32."""
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        if (
            self_obs.ndim == 2
            and h_mem_prev.ndim == 3
            and self_obs.device.type == "cpu"
            and h_mem_prev.device.type == "cpu"
            and (prev_act is None or prev_act.device.type == "cpu")
            and (has_prev is None or has_prev.device.type == "cpu")
            and (prev_xy is None or prev_xy.device.type == "cpu")
            and (rule_card is None or rule_card.device.type == "cpu")
            and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            bsz = int(self_obs.shape[0])
            if (
                bsz > 0
                and int(h_mem_prev.shape[0]) == bsz
                and int(h_mem_prev.shape[1]) == self.num_cells
                and int(h_mem_prev.shape[2]) == self.mem_dim
            ):
                if (
                    self.mem_dim == REVISIT_MEM_DIM
                    and 0 < self.grid_size <= 64
                    and int(self_obs.shape[1]) >= 9
                    and self_obs.dtype == torch.float32
                    and h_mem_prev.dtype == torch.float32
                    and self_obs.is_contiguous()
                    and h_mem_prev.is_contiguous()
                    and (
                        prev_act is None
                        or (
                            prev_act.ndim == 2
                            and int(prev_act.shape[0]) == bsz
                            and prev_act.dtype == torch.float32
                            and prev_act.is_contiguous()
                        )
                    )
                    and (
                        has_prev is None
                        or (
                            has_prev.ndim == 1
                            and int(has_prev.shape[0]) == bsz
                            and has_prev.dtype in (torch.bool, torch.uint8)
                            and has_prev.is_contiguous()
                        )
                    )
                    and (
                        prev_xy is None
                        or (
                            prev_xy.ndim == 2
                            and int(prev_xy.shape[0]) == bsz
                            and int(prev_xy.shape[1]) == 2
                            and prev_xy.dtype == torch.float32
                            and prev_xy.is_contiguous()
                        )
                    )
                    and (
                        rule_card is None
                        or (
                            rule_card.ndim == 2
                            and int(rule_card.shape[0]) in (1, bsz)
                            and rule_card.dtype == torch.float32
                            and rule_card.is_contiguous()
                        )
                    )
                ):
                    lib = _get_c99_fast_lib()
                    if lib is not None and hasattr(lib, "ts_revisit_mem_step_write_cpu"):
                        w_ptrs = self._get_c99_write_packed()
                        if w_ptrs is not None:
                            dims_fast = _env_dims_c99_ptr(env_dims, bsz)
                            if dims_fast is not None:
                                dims_ptr, dims_keep = dims_fast
                            else:
                                dims_keep = _normalize_env_dims_np(env_dims, (bsz,))
                                dims_ptr = int(dims_keep.ctypes.data) if dims_keep is not None else 0
                            pa_ptr = prev_act.data_ptr() if prev_act is not None else 0
                            pa_stride = int(prev_act.shape[1]) if prev_act is not None else 0
                            hp_ptr = has_prev.data_ptr() if has_prev is not None else 0
                            pxy_ptr = prev_xy.data_ptr() if prev_xy is not None else 0
                            rc_ptr = rule_card.data_ptr() if rule_card is not None else 0
                            rc_rows = int(rule_card.shape[0]) if rule_card is not None else 0
                            rc_stride = int(rule_card.shape[1]) if rule_card is not None else 0
                            out_t = torch.empty((bsz, self.num_cells, self.mem_dim), dtype=torch.float32)
                            rc = lib.ts_revisit_mem_step_write_cpu(
                                h_mem_prev.data_ptr(),
                                self_obs.data_ptr(),
                                int(self_obs.shape[1]),
                                pa_ptr,
                                pa_stride,
                                hp_ptr,
                                pxy_ptr,
                                rc_ptr,
                                rc_rows,
                                rc_stride,
                                1 if ego_move_frame else 0,
                                bsz,
                                self.grid_size,
                                self.mem_dim,
                                rho,
                                w_ptrs[0],
                                w_ptrs[1],
                                dims_ptr,
                                out_t.data_ptr(),
                            )
                            del dims_keep
                            if rc == 0:
                                return out_t

                so_np = self_obs.detach().numpy() if self_obs.dtype == torch.float32 else self_obs.detach().float().numpy()
                prev_np = h_mem_prev.detach().numpy() if h_mem_prev.dtype == torch.float32 else h_mem_prev.detach().float().numpy()
                pa_np = (
                    (prev_act.detach().numpy() if prev_act.dtype == torch.float32 else prev_act.detach().float().numpy())
                    if prev_act is not None
                    else None
                )
                hp_np = (
                    (
                        has_prev.detach().numpy()
                        if has_prev.dtype in (torch.bool, torch.uint8)
                        else has_prev.detach().to(torch.uint8).numpy()
                    )
                    if has_prev is not None
                    else None
                )
                pxy_np = (
                    (prev_xy.detach().numpy() if prev_xy.dtype == torch.float32 else prev_xy.detach().float().numpy())
                    if prev_xy is not None
                    else None
                )
                rc_np = (
                    (rule_card.detach().numpy() if rule_card.dtype == torch.float32 else rule_card.detach().float().numpy())
                    if rule_card is not None
                    else None
                )
                gamma_np = self._base_gamma_np
                alpha_np = self._base_alpha_np
                if rho != 1.0:
                    gamma_np = np.power(gamma_np, np.float32(rho)).astype(np.float32)
                    alpha_np = (-np.expm1(np.float32(rho) * np.log1p(-np.clip(alpha_np, 0.0, 1.0 - 1e-7)))).astype(np.float32)
                g_sz = self.grid_size
                dims_np = _normalize_env_dims_np(env_dims, (bsz,))
                if dims_np is not None:
                    scale_pg = np.float32(OBS_POS_SCALE * g_sz)
                    ex = _safe_grid_floor_np((so_np[:, 0] * scale_pg) / dims_np, g_sz)
                    ey = _safe_grid_floor_np((so_np[:, 1] * scale_pg) / dims_np, g_sz)
                    c_list = (ey * g_sz + ex).tolist()
                elif bsz <= 16:
                    gf = np.float32(g_sz)
                    c_list = [
                        _safe_grid_floor_scalar(float(np.float32(so_np[b, 1]) * gf), g_sz) * g_sz
                        + _safe_grid_floor_scalar(float(np.float32(so_np[b, 0]) * gf), g_sz)
                        for b in range(bsz)
                    ]
                else:
                    ex = _safe_grid_floor_np(so_np[:, 0] * np.float32(g_sz), g_sz)
                    ey = _safe_grid_floor_np(so_np[:, 1] * np.float32(g_sz), g_sz)
                    c_list = (ey * g_sz + ex).tolist()
                slip_mag, cmd_wx, cmd_wy = _compute_revisit_slip_write_np(
                    so_np,
                    pa_np,
                    pxy_np,
                    ego_move_frame=ego_move_frame,
                    rule_card_np=rc_np,
                    has_prev_np=hp_np,
                )
                out_np = np.multiply(prev_np, gamma_np)
                a_v0 = float(alpha_np[0])
                a_v1 = float(alpha_np[1])
                om_v0 = 1.0 - a_v0
                om_v1 = 1.0 - a_v1
                a_sl_base = float(alpha_np[2])
                for b in range(bsz):
                    if not (float(so_np[b, 8]) > 0.5):
                        out_np[b] = 0.0
                        continue
                    c = c_list[b]
                    out_np[b, c, 0] = om_v0 * out_np[b, c, 0] + a_v0
                    out_np[b, c, 1] = om_v1 * out_np[b, c, 1] + a_v1
                    sm_b = float(slip_mag[b])
                    if sm_b > 0.0:
                        a_sl = a_sl_base * sm_b
                        om_sl = 1.0 - a_sl
                        out_np[b, c, 2] = om_sl * out_np[b, c, 2] + a_sl * float(cmd_wx[b])
                        out_np[b, c, 3] = om_sl * out_np[b, c, 3] + a_sl * float(cmd_wy[b])
                        out_np[b, c, 4] = om_sl * out_np[b, c, 4] + a_sl
                return torch.from_numpy(out_np)

        with torch.no_grad():
            a_t, b_t = self._write_ab(
                self_obs,
                prev_act=prev_act,
                has_prev=has_prev,
                prev_xy=prev_xy,
                ego_move_frame=ego_move_frame,
                rule_card=rule_card,
                clock_ratio=rho,
                env_dims=env_dims,
            )
            return a_t * h_mem_prev.float() + b_t

    def unroll_write(
        self,
        self_obs_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_h_mem: torch.Tensor,
        *,
        prev_act_seq: torch.Tensor | None = None,
        prev_xy_seq: torch.Tensor | None = None,
        ego_move_frame: bool = True,
        rule_card_seq: torch.Tensor | None = None,
        restore_h_mem: torch.Tensor | None = None,
        clock_ratio: float = 1.0,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact fp32 O(log T) Hillis-Steele parallel scan over ``(T, B, 256, 5)`` (parameter-free)."""
        with torch.no_grad():
            t_len = int(self_obs_seq.shape[0])
            a_step, b_step = self._write_ab(
                self_obs_seq,
                prev_act=prev_act_seq,
                prev_xy=prev_xy_seq,
                ego_move_frame=ego_move_frame,
                rule_card=rule_card_seq,
                clock_ratio=clock_ratio,
                env_dims=env_dims,
            )
            keep = (~done_prev_seq.bool()).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # (T, B, 1, 1)
            a = a_step * keep
            b = b_step
            if restore_h_mem is not None:
                b = b + a_step * (1.0 - keep) * restore_h_mem.float()
            b0 = a[0] * init_h_mem.float() + b[0]
            if t_len == 1:
                return b0.unsqueeze(0), b0
            b = torch.cat([b0.unsqueeze(0), b[1:]], dim=0)
            step = 1
            while step < t_len:
                b = torch.cat([b[:step], a[step:] * b[:-step] + b[step:]], dim=0)
                if (step << 1) < t_len:
                    a = torch.cat([a[:step], a[step:] * a[:-step]], dim=0)
                step <<= 1
            return b, b[-1]

    def read_actor(
        self,
        h_mem: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Heading-aligned 5x5 or 7x7 foveated read + SO(2)-invariant slip rotation -> ``(*lead, d_model)``."""
        if h_mem.ndim >= 3 and h_mem.shape[-2] == self.grid_size and h_mem.shape[-3] == self.grid_size:
            lead = h_mem.shape[:-3]
        else:
            lead = h_mem.shape[:-2]
        bsz = math.prod(lead) if lead else 1
        w = self.read_net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        mem_grid = h_mem.reshape(bsz, self.grid_size, self.grid_size, self.mem_dim)
        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])

        if (
            mem_grid.device.type == "cpu"
            and so_flat.device.type == "cpu"
            and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            dims_np: np.ndarray | None = None
            dims_computed = False
            if (
                not self.training
                and bsz > 0
                and mem_grid.dtype == torch.float32
                and so_flat.dtype == torch.float32
                and mem_grid.is_contiguous()
                and so_flat.is_contiguous()
                and so_flat.shape[-1] >= 6
                and out_dtype == torch.float32
                and not self._read_net_has_hooks()
            ):
                lib = _get_c99_fast_lib()
                if lib is not None and hasattr(lib, "ts_revisit_mem_read_actor_cpu"):
                    packed = self._get_c99_read_packed()
                    if packed is not None:
                        (
                            w0_ptr,
                            b0_ptr,
                            ln_w_ptr,
                            ln_b_ptr,
                            w1_ptr,
                            fwd_ptr,
                            lat_ptr,
                            n_pts,
                            read_in_dim,
                            hid_dim,
                        ) = packed
                        dims_fast = _env_dims_c99_ptr(env_dims, bsz)
                        if dims_fast is not None:
                            dims_ptr, dims_keep = dims_fast
                        else:
                            dims_np = _normalize_env_dims_np(env_dims, lead)
                            dims_computed = True
                            dims_keep = dims_np
                            dims_ptr = int(dims_np.ctypes.data) if dims_np is not None else 0
                        out_t = torch.empty((bsz, self.d_model), dtype=torch.float32)
                        rc = lib.ts_revisit_mem_read_actor_cpu(
                            mem_grid.data_ptr(),
                            bsz,
                            self.grid_size,
                            self.grid_size,
                            self.mem_dim,
                            so_flat.data_ptr(),
                            int(so_flat.shape[1]),
                            fwd_ptr,
                            lat_ptr,
                            n_pts,
                            dims_ptr,
                            read_in_dim,
                            hid_dim,
                            self.d_model,
                            w0_ptr,
                            b0_ptr,
                            ln_w_ptr,
                            ln_b_ptr,
                            float(self.read_net[1].eps),
                            w1_ptr,
                            out_t.data_ptr(),
                        )
                        del dims_keep
                        if rc == 0:
                            return out_t.reshape(*lead, self.d_model)
            if not dims_computed:
                dims_np = _normalize_env_dims_np(env_dims, lead)

            mem_np = mem_grid.detach().numpy() if mem_grid.dtype == torch.float32 else mem_grid.detach().float().numpy()
            so_np = so_flat.detach().numpy() if so_flat.dtype == torch.float32 else so_flat.detach().float().numpy()
            raw_np = _bilinear_stencil_feats_cpu(
                mem_np, so_np, self._fwd_flat_np, self._lat_flat_np, include_max=True, env_dims=dims_np
            )  # (B, 5*n_pts + 5 + 5) channel-major (CHW) layout; freshly allocated, rotate in-place
            n_pts = self.num_stencil_pts
            n_st = n_pts * self.mem_dim
            ca_r = so_np[:, 4]
            sa_r = so_np[:, 5]
            head_ok = np.isfinite(ca_r) & np.isfinite(sa_r)
            ca_s = np.where(head_ok, ca_r, np.float32(0.0))
            sa_s = np.where(head_ok, sa_r, np.float32(0.0))
            with np.errstate(over="ignore", invalid="ignore"):
                h_raw = np.hypot(ca_s, sa_s)
            head_ok = head_ok & np.isfinite(h_raw)
            inv_hn = np.float32(1.0) / np.maximum(np.where(head_ok, h_raw, np.float32(1.0)), np.float32(1e-6))
            ca_np = np.where(head_ok, ca_s * inv_hn, np.float32(0.0))
            sa_np = np.where(head_ok, sa_s * inv_hn, np.float32(0.0))
            sx = raw_np[:, 2 * n_pts : 3 * n_pts]
            sy = raw_np[:, 3 * n_pts : 4 * n_pts]
            nsf = sx * ca_np[:, None] + sy * sa_np[:, None]
            nsl = -sx * sa_np[:, None] + sy * ca_np[:, None]
            raw_np[:, 2 * n_pts : 3 * n_pts] = nsf
            raw_np[:, 3 * n_pts : 4 * n_pts] = nsl
            gm2 = raw_np[:, n_st + 2].copy()
            gm3 = raw_np[:, n_st + 3].copy()
            raw_np[:, n_st + 2] = gm2 * ca_np + gm3 * sa_np
            raw_np[:, n_st + 3] = -gm2 * sa_np + gm3 * ca_np
            raw_np[:, n_st + 7] = raw_np[:, n_st + 9]
            feats = torch.from_numpy(raw_np[:, : n_st + 8])
            if out_dtype == torch.float32 and not self.training and not self._read_net_has_hooks():
                rn = self._modules["read_net"]
                l0, ln, l1 = rn._modules["0"], rn._modules["1"], rn._modules["3"]
                h = torch._C._nn.linear(feats, l0.weight, l0.bias)
                h = F.silu(F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps))
                out = torch._C._nn.linear(h, l1.weight, l1.bias)
            else:
                if out_dtype != torch.float32:
                    feats = feats.to(dtype=out_dtype)
                out = self.read_net(feats)
            if so_flat.shape[-1] > 8:
                alive_np = so_np[:, 8] > np.float32(0.5)
                if not bool(alive_np.all()):
                    out = out * torch.from_numpy(alive_np.astype(np.float32)[:, None]).to(dtype=out.dtype)
            return out.reshape(*lead, self.d_model)

        mem_nchw = mem_grid.permute(0, 3, 1, 2).float()  # (B, 5, 16, 16)
        dims_t = _normalize_env_dims_torch(env_dims, lead, device=mem_grid.device)
        grid, ca, sa = _heading_stencil_grid_torch(
            so_flat, self.stencil_offsets[..., 0], self.stencil_offsets[..., 1], self.grid_size, self.grid_size, dims_t
        )  # (B, K, K, 2)

        sampled_nchw = F.grid_sample(
            mem_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (B, 5, K, K) channel-major (matching C99 ts_bilinear_stencil_sample)
        n_pts = self.num_stencil_pts
        sampled_chw = sampled_nchw.reshape(bsz, self.mem_dim, n_pts)
        sx = sampled_chw[:, 2, :]
        sy = sampled_chw[:, 3, :]
        ca_u = ca.unsqueeze(-1)
        sa_u = sa.unsqueeze(-1)
        sampled_rot = torch.stack(
            (
                sampled_chw[:, 0, :],
                sampled_chw[:, 1, :],
                sx * ca_u + sy * sa_u,
                -sx * sa_u + sy * ca_u,
                sampled_chw[:, 4, :],
            ),
            dim=1,
        ).reshape(bsz, n_pts * self.mem_dim)

        g_mean = mem_nchw.mean(dim=(-2, -1))  # (B, 5)
        g_max = mem_nchw.amax(dim=(-2, -1))   # (B, 5)
        gm_sf = g_mean[:, 2] * ca + g_mean[:, 3] * sa
        gm_sl = -g_mean[:, 2] * sa + g_mean[:, 3] * ca
        g_inv = torch.stack(
            (g_mean[:, 0], g_mean[:, 1], gm_sf, gm_sl, g_mean[:, 4], g_max[:, 0], g_max[:, 1], g_max[:, 4]),
            dim=-1,
        )
        feats = torch.cat([sampled_rot, g_inv], dim=-1).to(dtype=out_dtype)

        out = self.read_net(feats)
        if so_flat.shape[-1] > 8:
            alive_f = (so_flat[:, 8:9] > 0.5).to(dtype=out.dtype)
            out = out * alive_f
        return out.reshape(*lead, self.d_model)


# ---------------------------------------------------------------------------
# Turn 31 (#1011 Priority 2) — Honest-View 2D Min-Plus Bellman Grid Propagation
# ---------------------------------------------------------------------------
GRID_PROP_GRID = REVISIT_MEM_GRID  # 16
GRID_PROP_STEPS = 16
GRID_PROP_U_INF = 96.0
GRID_PROP_COST_IN_DIM = 7  # [v_fast, v_long, slip_mag, slam_vis, slam_clr, slam_wall, slam_wall*(1-sc_eff)]
GRID_PROP_FEAT_DIM = 21    # 8*2 relative U rings + c_ego + dist_norm + grad_fwd + grad_lat + active
GRID_PROP_HIDDEN_DIM = 48
_GP_SO_SITE_A_DX = 17
_GP_SO_SITE_A_DY = 18
_GP_SO_SITE_B_DX = 20
_GP_SO_SITE_B_DY = 21
_GP_SO_ARMED_A = 23
_GP_SO_ARMED_B = 24
_GP_SO_IN_SITE = 30
_GP_ANGLES = tuple(k * (math.pi / 4.0) for k in range(8))
_GP_COS_NP = np.asarray([math.cos(a) for a in _GP_ANGLES], dtype=np.float32)
_GP_SIN_NP = np.asarray([math.sin(a) for a in _GP_ANGLES], dtype=np.float32)


def update_gp_ever_clr(
    prev_clr: torch.Tensor,
    slam_obs: torch.Tensor,
    self_obs: torch.Tensor,
) -> torch.Tensor:
    """Parameter-free monotone geometric clearance envelope ``max_t(slam_clr)`` for ``GridPropPlanner``.

    ``slam_obs[..., 1]`` decays with a 3.45 s half-life (``TS_SLAM_DECAY_CLEARED = 0.990``) to
    represent enemy-clearance freshness, while ``slam_obs[..., 2]`` never decays. Retaining
    ``max_t(slam_clr)`` (reset to 0 on ``done`` and dead ticks) keeps doorways and corridors open
    without changing ``slam_obs`` or ``SlamActorEncoder``.
    """
    lead = slam_obs.shape[:-3] if slam_obs.ndim >= 4 else prev_clr.shape[:-1]
    n_cells = int(prev_clr.shape[-1])
    clr_cur = slam_obs[..., 1].reshape(*lead, n_cells).float()
    clr_clean = torch.nan_to_num(clr_cur, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    prev_clean = torch.nan_to_num(prev_clr.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    alive_f = (self_obs[..., 8] > 0.5).to(dtype=torch.float32).unsqueeze(-1)
    return torch.maximum(prev_clean, clr_clean) * alive_f


def unroll_gp_ever_clr(
    slam_obs_seq: torch.Tensor,
    self_obs_seq: torch.Tensor,
    done_prev_seq: torch.Tensor,
    init_clr: torch.Tensor,
    *,
    restore_h_clr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal T-step scan for ``GridPropPlanner`` persistent ``slam_clr`` envelope."""
    t_len = int(slam_obs_seq.shape[0])
    n_cells = int(init_clr.shape[-1])
    bsz = int(init_clr.shape[0])
    clr_seq = torch.nan_to_num(
        slam_obs_seq[..., 1].reshape(t_len, bsz, n_cells).float(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)
    alive_seq = (self_obs_seq[..., 8] > 0.5).to(dtype=torch.float32).unsqueeze(-1)
    done_f = done_prev_seq.bool().unsqueeze(-1)
    cur = torch.nan_to_num(init_clr.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    rst_f = (
        torch.nan_to_num(restore_h_clr.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if restore_h_clr is not None
        else None
    )
    outs: list[torch.Tensor] = []
    for t in range(t_len):
        rst_t = rst_f[t] if rst_f is not None else torch.zeros_like(cur)
        base = torch.where(done_f[t], rst_t, cur)
        cur = torch.maximum(base, clr_seq[t]) * alive_seq[t]
        outs.append(cur)
    return torch.stack(outs, dim=0), cur


def grid_prop_param_count(
    d_model: int = 128,
    hidden_dim: int = GRID_PROP_HIDDEN_DIM,
) -> int:
    """Exact parameter count of ``GridPropPlanner`` (7,162 for ``d_model=128, hidden_dim=48``)."""
    cost_params = GRID_PROP_COST_IN_DIM + 1 + 2  # cost_w + cost_bias + log_w_orth + log_w_diag
    read_params = GRID_PROP_FEAT_DIM * int(hidden_dim) + int(hidden_dim) * int(d_model)
    return int(cost_params + read_params)


def _bilinear_sample_single_ch_np(
    u: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    g_sz: int,
) -> np.ndarray:
    """Bilinear sample ``u (N, G, G)`` at cell-center coords ``gx, gy (N, P)`` with border clamp."""
    n_act, _ = gx.shape
    fx = gx - np.float32(0.5)
    fy = gy - np.float32(0.5)
    fx = np.where(np.isfinite(fx), np.clip(fx, np.float32(-2.0), np.float32(g_sz + 1.0)), np.float32(-2.0))
    fy = np.where(np.isfinite(fy), np.clip(fy, np.float32(-2.0), np.float32(g_sz + 1.0)), np.float32(-2.0))
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    wx = fx - x0.astype(np.float32)
    wy = fy - y0.astype(np.float32)
    # Match F.grid_sample(..., padding_mode="border", align_corners=False) by clamping indices
    # so out-of-bounds query points never create spurious cliffs on the map perimeter.
    x0c = np.clip(x0, 0, g_sz - 1)
    y0c = np.clip(y0, 0, g_sz - 1)
    x1c = np.clip(x0 + 1, 0, g_sz - 1)
    y1c = np.clip(y0 + 1, 0, g_sz - 1)
    bi = np.arange(n_act, dtype=np.int32)[:, None]
    v00 = u[bi, y0c, x0c]
    v01 = u[bi, y0c, x1c]
    v10 = u[bi, y1c, x0c]
    v11 = u[bi, y1c, x1c]
    top = v00 * (np.float32(1.0) - wx) + v01 * wx
    bot = v10 * (np.float32(1.0) - wx) + v11 * wx
    return (top * (np.float32(1.0) - wy) + bot * wy).astype(np.float32, copy=False)


class GridPropPlanner(nn.Module):
    """Honest-view, D4-equivariant, Z_2(A<->B)-invariant 2D min-plus Bellman planner (Turn 31, #1011).

    Computes a non-vanishing additive cost-to-go field ``U(x, y)`` over the ``16x16`` ego map
    from the K6-known armed site using ONLY honest-view agent memory:
      - ``revisit_mem`` (optional ``(*, 256, 5)``): ``visit_fast``, ``visit_long``, ``slip_mag``
      - ``slam_obs`` (optional ``(*, 16, 16, 3)``): ``slam_vis``, ``slam_clr``, ``slam_wall``,
        plus ``slam_wall * (1 - max(slam_clr, ever_clr))`` to distinguish solid walls from doorways
        without letting ``TS_SLAM_DECAY_CLEARED`` (3.45 s half-life) reseal previously cleared corridors

    Per-cell step cost ``c(x, y) = softplus(bias + w . feats) + 0.25`` is strictly positive and
    initialized so open cells cost ~1.25, high-slip / dead-end revisit cells cost higher, and
    ray-observed solid walls carry a high soft barrier cost (~9.8 at init). ``K=16`` iterations of
    isotropic 8-neighbor min-plus relaxation propagate a bounded-horizon (``U >= -96.0``)
    soft-cost field around walls and dead-ends at 64m/96m/112m/128m via ``env_dims``.

    Reads 21 heading-aligned features (8-dir relative ``U`` at 1- and 2-cell radii, ``c_ego``,
    scaled ``-U_ego``, smooth detour-gradient unit vector ``(grad_fwd, grad_lat)``, and
    ``active``) through a bias-free Single-Zero Boundary MLP (ONLY final weight zero-init):
      - exact ``0.0`` step-0 logit diff on checkpoint upgrade
      - exact ``0.0`` residual forever on pre-plant, unknown-K6, and dead ticks
      - exact ``Z_2(A<->B)`` invariance when at most one site is flagged armed (A-first tie-break
        matching ``armed_ego_compass`` if both flags are ever set)
      - zero oracle leakage (reads zero bytes of ``nav_obs``).
    """

    def __init__(
        self,
        d_model: int = 128,
        grid_size: int = GRID_PROP_GRID,
        num_steps: int = GRID_PROP_STEPS,
        hidden_dim: int = GRID_PROP_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.grid_size = int(grid_size)
        self.num_steps = int(num_steps)
        self.hidden_dim = int(hidden_dim)

        # Interpretable isotropic positive step-cost weights:
        # [v_fast, v_long, slip_mag, slam_vis, slam_clr, slam_wall, slam_wall*(1-slam_clr)]
        self.cost_w = nn.Parameter(
            torch.tensor([2.0, 0.4, 4.0, 0.0, -0.3, 1.0, 8.0], dtype=torch.float32)
        )
        self.cost_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.log_w_orth = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_w_diag = nn.Parameter(torch.tensor(math.log(math.sqrt(2.0)), dtype=torch.float32))

        angles = torch.tensor(_GP_ANGLES, dtype=torch.float32)
        self.register_buffer("dir_cos", torch.cos(angles), persistent=False)
        self.register_buffer("dir_sin", torch.sin(angles), persistent=False)

        self.read_net = nn.Sequential(
            _ortho_init(nn.Linear(GRID_PROP_FEAT_DIM, self.hidden_dim, bias=False)),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.d_model, bias=False),
        )
        nn.init.zeros_(self.read_net[2].weight)

    def _run_cpu_np(
        self,
        so_np: np.ndarray,
        revisit_np: np.ndarray | None,
        slam_np: np.ndarray | None,
        dims_np: np.ndarray | None,
        ever_clr_np: np.ndarray | None = None,
    ) -> np.ndarray:
        bsz = int(so_np.shape[0])
        g_sz = self.grid_size
        out_feats = np.zeros((bsz, GRID_PROP_FEAT_DIM), dtype=np.float32)
        if bsz == 0 or so_np.shape[1] <= _GP_SO_IN_SITE:
            return out_feats

        alive = so_np[:, 8] > np.float32(0.5)
        arm_a = so_np[:, _GP_SO_ARMED_A] > np.float32(0.5)
        arm_b = (so_np[:, _GP_SO_ARMED_B] > np.float32(0.5)) & (~arm_a)
        active = alive & (arm_a | arm_b)
        if not bool(active.any()):
            return out_feats

        idx = np.flatnonzero(active)
        n_act = int(idx.shape[0])
        so_a = so_np[idx]
        aa = arm_a[idx]

        dx = np.where(aa, so_a[:, _GP_SO_SITE_A_DX], so_a[:, _GP_SO_SITE_B_DX]).astype(np.float32, copy=False)
        dy = np.where(aa, so_a[:, _GP_SO_SITE_A_DY], so_a[:, _GP_SO_SITE_B_DY]).astype(np.float32, copy=False)
        pos_scale = np.float32(OBS_POS_SCALE)
        if dims_np is None:
            dims_a = np.full((n_act,), pos_scale, dtype=np.float32)
        else:
            dims_a = dims_np.reshape(-1)[idx].astype(np.float32, copy=False)
        inv_cell = np.float32(g_sz) / np.maximum(dims_a, np.float32(1e-6))

        ego_xm = so_a[:, 0] * pos_scale
        ego_ym = so_a[:, 1] * pos_scale
        goal_xm = ego_xm + dx * pos_scale
        goal_ym = ego_ym + dy * pos_scale

        ego_gx = ego_xm * inv_cell
        ego_gy = ego_ym * inv_cell
        goal_x_raw = goal_xm * inv_cell
        goal_y_raw = goal_ym * inv_cell
        goal_ix = np.clip(
            np.floor(np.where(np.isfinite(goal_x_raw), np.clip(goal_x_raw, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
            0,
            g_sz - 1,
        )
        goal_iy = np.clip(
            np.floor(np.where(np.isfinite(goal_y_raw), np.clip(goal_y_raw, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
            0,
            g_sz - 1,
        )

        cw = self.cost_w.detach().cpu().float().numpy().astype(np.float32, copy=False)
        cb = np.float32(float(self.cost_bias.detach().item()))
        w_o = np.float32(math.exp(max(-1.3863, min(1.3863, float(self.log_w_orth.detach().item())))))
        w_d = np.float32(math.exp(max(-1.3863, min(1.3863, float(self.log_w_diag.detach().item())))))

        c_raw = np.full((n_act, g_sz, g_sz), cb, dtype=np.float32)
        if revisit_np is not None:
            rm_a = revisit_np[idx].reshape(n_act, g_sz, g_sz, REVISIT_MEM_DIM)
            c_raw = c_raw + cw[0] * rm_a[..., 0] + cw[1] * rm_a[..., 1] + cw[2] * rm_a[..., 4]
        if slam_np is not None:
            sl_a = slam_np[idx].reshape(n_act, g_sz, g_sz, SLAM_CHANNELS)
            sv = sl_a[..., 0]
            sc = sl_a[..., 1]
            sw = sl_a[..., 2]
            sc_eff = np.clip(sc, np.float32(0.0), np.float32(1.0))
            if ever_clr_np is not None:
                ec_raw = ever_clr_np[idx].reshape(n_act, g_sz, g_sz)
                ec_safe = np.where(
                    np.isfinite(ec_raw),
                    np.clip(ec_raw, np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                )
                sc_eff = np.maximum(sc_eff, ec_safe)
            wall_only = sw * (np.float32(1.0) - sc_eff)
            c_raw = c_raw + cw[3] * sv + cw[4] * sc + cw[5] * sw + cw[6] * wall_only
        c_raw = np.where(np.isfinite(c_raw), c_raw, cb)

        # Numerically stable softplus(c_raw) + 0.25
        c = np.where(
            c_raw > np.float32(20.0),
            c_raw,
            np.log1p(np.exp(np.minimum(c_raw, np.float32(20.0)))),
        ).astype(np.float32, copy=False) + np.float32(0.25)
        co = w_o * c
        cd = w_d * c

        neg_inf = np.float32(-GRID_PROP_U_INF)
        u = np.full((n_act, g_sz, g_sz), neg_inf, dtype=np.float32)
        goal_mask = np.zeros((n_act, g_sz, g_sz), dtype=bool)
        bi = np.arange(n_act, dtype=np.int32)
        u[bi, goal_iy, goal_ix] = np.float32(0.0)
        goal_mask[bi, goal_iy, goal_ix] = True

        u_pad = np.full((n_act, g_sz + 2, g_sz + 2), neg_inf, dtype=np.float32)
        for _ in range(self.num_steps):
            u_pad[:, 1:-1, 1:-1] = u
            m_orth = np.maximum(
                np.maximum(u_pad[:, :-2, 1:-1], u_pad[:, 2:, 1:-1]),
                np.maximum(u_pad[:, 1:-1, :-2], u_pad[:, 1:-1, 2:]),
            )
            m_diag = np.maximum(
                np.maximum(u_pad[:, :-2, :-2], u_pad[:, :-2, 2:]),
                np.maximum(u_pad[:, 2:, :-2], u_pad[:, 2:, 2:]),
            )
            cand = np.maximum(m_orth - co, m_diag - cd)
            np.maximum(cand, neg_inf, out=cand)
            u = cand
            u[goal_mask] = np.float32(0.0)

        ca_r = so_a[:, 4]
        sa_r = so_a[:, 5]
        head_ok = np.isfinite(ca_r) & np.isfinite(sa_r)
        ca_s = np.where(head_ok, ca_r, np.float32(0.0))
        sa_s = np.where(head_ok, sa_r, np.float32(0.0))
        hn_raw = np.hypot(ca_s, sa_s)
        head_ok &= np.isfinite(hn_raw)
        inv_hn = np.float32(1.0) / np.maximum(
            np.where(head_ok, hn_raw, np.float32(1.0)), np.float32(1e-6)
        )
        ca = np.where(head_ok, ca_s, np.float32(0.0)) * inv_hn
        sa = np.where(head_ok, sa_s, np.float32(0.0)) * inv_hn

        # Heading-aligned sample points at radii 1 and 2 cells (+ ego center)
        ego_ix = np.clip(
            np.floor(np.where(np.isfinite(ego_gx), np.clip(ego_gx, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
            0,
            g_sz - 1,
        )
        ego_iy = np.clip(
            np.floor(np.where(np.isfinite(ego_gy), np.clip(ego_gy, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
            0,
            g_sz - 1,
        )
        u_ego = _bilinear_sample_single_ch_np(u, ego_gx[:, None], ego_gy[:, None], g_sz)[:, 0]
        c_ego = c[bi, ego_iy, ego_ix]

        fwd_u = _GP_COS_NP[None, :]  # (1, 8)
        lat_u = _GP_SIN_NP[None, :]
        dir_dx = fwd_u * ca[:, None] - lat_u * sa[:, None]  # (N, 8)
        dir_dy = fwd_u * sa[:, None] + lat_u * ca[:, None]

        gx1 = np.where(head_ok[:, None], ego_gx[:, None] + dir_dx, np.float32(-1.5))
        gy1 = np.where(head_ok[:, None], ego_gy[:, None] + dir_dy, np.float32(-1.5))
        gx2 = np.where(head_ok[:, None], ego_gx[:, None] + np.float32(2.0) * dir_dx, np.float32(-1.5))
        gy2 = np.where(head_ok[:, None], ego_gy[:, None] + np.float32(2.0) * dir_dy, np.float32(-1.5))
        u1 = _bilinear_sample_single_ch_np(u, gx1, gy1, g_sz)
        u2 = _bilinear_sample_single_ch_np(u, gx2, gy2, g_sz)

        inv_wo = np.float32(1.0) / np.maximum(w_o, np.float32(1e-3))
        d1 = np.clip((u1 - u_ego[:, None]) * inv_wo, np.float32(-8.0), np.float32(8.0)) * np.float32(0.25)
        d2 = np.clip((u2 - u_ego[:, None]) * inv_wo, np.float32(-8.0), np.float32(8.0)) * np.float32(0.25)

        logits = np.float32(2.0) * ((u1 - u_ego[:, None]) * inv_wo)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), np.float32(1e-6))
        grad_fwd = np.sum(probs * fwd_u, axis=-1)
        grad_lat = np.sum(probs * lat_u, axis=-1)

        feats_a = np.empty((n_act, GRID_PROP_FEAT_DIM), dtype=np.float32)
        feats_a[:, 0:8] = d1
        feats_a[:, 8:16] = d2
        feats_a[:, 16] = np.clip(c_ego * inv_wo, np.float32(0.0), np.float32(8.0)) * np.float32(0.25)
        feats_a[:, 17] = np.clip((-u_ego * inv_wo) / np.float32(g_sz), np.float32(0.0), np.float32(4.0))
        feats_a[:, 18] = grad_fwd
        feats_a[:, 19] = grad_lat
        feats_a[:, 20] = np.float32(1.0)
        out_feats[idx] = feats_a
        return out_feats

    @torch.no_grad()
    def compute_fields(
        self,
        self_obs: torch.Tensor | np.ndarray,
        *,
        revisit_mem: torch.Tensor | np.ndarray | None = None,
        slam_obs: torch.Tensor | np.ndarray | None = None,
        ever_clr: torch.Tensor | np.ndarray | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> dict[str, np.ndarray]:
        """Read-only diagnostic extraction of step-cost ``c``, potential ``U``, goal/ego cells, and 21-D ``feats``.

        Never called from ``forward()`` (zero ``deployed.pt`` overhead). Accepts Torch tensors or
        NumPy arrays of leading shape ``(*lead, D)`` without mutating inputs, and returns detached
        CPU NumPy arrays matching ``ts_grid_prop_cpu`` / ``_run_cpu_np`` semantics. Inactive rows
        (dead, pre-plant, or unknown K6) carry ``active=False``, ``c=0``, ``u=-GRID_PROP_U_INF``,
        ``goal_ix=goal_iy=ego_ix=ego_iy=-1``, and ``feats=0``.
        """
        def _to_np_f32(x: torch.Tensor | np.ndarray) -> np.ndarray:
            if isinstance(x, torch.Tensor):
                return np.asarray(x.detach().cpu().float().numpy(), dtype=np.float32)
            return np.asarray(x, dtype=np.float32)

        so_arr = _to_np_f32(self_obs)
        lead = tuple(int(d) for d in so_arr.shape[:-1])
        bsz = int(math.prod(lead)) if lead else 1
        g_sz = self.grid_size
        neg_inf = np.float32(-GRID_PROP_U_INF)

        active_full = np.zeros((bsz,), dtype=bool)
        c_full = np.zeros((bsz, g_sz, g_sz), dtype=np.float32)
        u_full = np.full((bsz, g_sz, g_sz), neg_inf, dtype=np.float32)
        goal_ix_full = np.full((bsz,), -1, dtype=np.int32)
        goal_iy_full = np.full((bsz,), -1, dtype=np.int32)
        ego_ix_full = np.full((bsz,), -1, dtype=np.int32)
        ego_iy_full = np.full((bsz,), -1, dtype=np.int32)
        out_feats = np.zeros((bsz, GRID_PROP_FEAT_DIM), dtype=np.float32)

        if bsz == 0 or so_arr.shape[-1] <= _GP_SO_IN_SITE:
            return {
                "active": active_full.reshape(lead),
                "c": c_full.reshape(*lead, g_sz, g_sz),
                "u": u_full.reshape(*lead, g_sz, g_sz),
                "goal_ix": goal_ix_full.reshape(lead),
                "goal_iy": goal_iy_full.reshape(lead),
                "ego_ix": ego_ix_full.reshape(lead),
                "ego_iy": ego_iy_full.reshape(lead),
                "feats": out_feats.reshape(*lead, GRID_PROP_FEAT_DIM),
            }

        so_np = so_arr.reshape(bsz, so_arr.shape[-1])
        rm_np = _to_np_f32(revisit_mem).reshape(bsz, g_sz, g_sz, REVISIT_MEM_DIM) if revisit_mem is not None else None
        sl_np = _to_np_f32(slam_obs).reshape(bsz, g_sz, g_sz, SLAM_CHANNELS) if slam_obs is not None else None
        ec_np = _to_np_f32(ever_clr).reshape(bsz, g_sz, g_sz) if ever_clr is not None else None
        dims_np = _normalize_env_dims_np(env_dims, lead)

        alive = so_np[:, 8] > np.float32(0.5)
        arm_a = so_np[:, _GP_SO_ARMED_A] > np.float32(0.5)
        arm_b = (so_np[:, _GP_SO_ARMED_B] > np.float32(0.5)) & (~arm_a)
        active = alive & (arm_a | arm_b)
        active_full[:] = active

        if bool(active.any()):
            idx = np.flatnonzero(active)
            n_act = int(idx.shape[0])
            so_a = so_np[idx]
            aa = arm_a[idx]

            dx = np.where(aa, so_a[:, _GP_SO_SITE_A_DX], so_a[:, _GP_SO_SITE_B_DX]).astype(np.float32, copy=False)
            dy = np.where(aa, so_a[:, _GP_SO_SITE_A_DY], so_a[:, _GP_SO_SITE_B_DY]).astype(np.float32, copy=False)
            pos_scale = np.float32(OBS_POS_SCALE)
            if dims_np is None:
                dims_a = np.full((n_act,), pos_scale, dtype=np.float32)
            else:
                dims_a = dims_np.reshape(-1)[idx].astype(np.float32, copy=False)
            inv_cell = np.float32(g_sz) / np.maximum(dims_a, np.float32(1e-6))

            ego_xm = so_a[:, 0] * pos_scale
            ego_ym = so_a[:, 1] * pos_scale
            goal_xm = ego_xm + dx * pos_scale
            goal_ym = ego_ym + dy * pos_scale

            ego_gx = ego_xm * inv_cell
            ego_gy = ego_ym * inv_cell
            goal_x_raw = goal_xm * inv_cell
            goal_y_raw = goal_ym * inv_cell
            goal_ix = np.clip(
                np.floor(np.where(np.isfinite(goal_x_raw), np.clip(goal_x_raw, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
                0,
                g_sz - 1,
            )
            goal_iy = np.clip(
                np.floor(np.where(np.isfinite(goal_y_raw), np.clip(goal_y_raw, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
                0,
                g_sz - 1,
            )

            cw = self.cost_w.detach().cpu().float().numpy().astype(np.float32, copy=False)
            cb = np.float32(float(self.cost_bias.detach().item()))
            w_o = np.float32(math.exp(max(-1.3863, min(1.3863, float(self.log_w_orth.detach().item())))))
            w_d = np.float32(math.exp(max(-1.3863, min(1.3863, float(self.log_w_diag.detach().item())))))

            c_raw = np.full((n_act, g_sz, g_sz), cb, dtype=np.float32)
            if rm_np is not None:
                rm_a = rm_np[idx]
                c_raw = c_raw + cw[0] * rm_a[..., 0] + cw[1] * rm_a[..., 1] + cw[2] * rm_a[..., 4]
            if sl_np is not None:
                sl_a = sl_np[idx]
                sv = sl_a[..., 0]
                sc = sl_a[..., 1]
                sw = sl_a[..., 2]
                sc_eff = np.clip(sc, np.float32(0.0), np.float32(1.0))
                if ec_np is not None:
                    ec_raw = ec_np[idx]
                    ec_safe = np.where(
                        np.isfinite(ec_raw),
                        np.clip(ec_raw, np.float32(0.0), np.float32(1.0)),
                        np.float32(0.0),
                    )
                    sc_eff = np.maximum(sc_eff, ec_safe)
                wall_only = sw * (np.float32(1.0) - sc_eff)
                c_raw = c_raw + cw[3] * sv + cw[4] * sc + cw[5] * sw + cw[6] * wall_only
            c_raw = np.where(np.isfinite(c_raw), c_raw, cb)

            c = np.where(
                c_raw > np.float32(20.0),
                c_raw,
                np.log1p(np.exp(np.minimum(c_raw, np.float32(20.0)))),
            ).astype(np.float32, copy=False) + np.float32(0.25)
            co = w_o * c
            cd = w_d * c

            u = np.full((n_act, g_sz, g_sz), neg_inf, dtype=np.float32)
            goal_mask = np.zeros((n_act, g_sz, g_sz), dtype=bool)
            bi = np.arange(n_act, dtype=np.int32)
            u[bi, goal_iy, goal_ix] = np.float32(0.0)
            goal_mask[bi, goal_iy, goal_ix] = True

            u_pad = np.full((n_act, g_sz + 2, g_sz + 2), neg_inf, dtype=np.float32)
            for _ in range(self.num_steps):
                u_pad[:, 1:-1, 1:-1] = u
                m_orth = np.maximum(
                    np.maximum(u_pad[:, :-2, 1:-1], u_pad[:, 2:, 1:-1]),
                    np.maximum(u_pad[:, 1:-1, :-2], u_pad[:, 1:-1, 2:]),
                )
                m_diag = np.maximum(
                    np.maximum(u_pad[:, :-2, :-2], u_pad[:, :-2, 2:]),
                    np.maximum(u_pad[:, 2:, :-2], u_pad[:, 2:, 2:]),
                )
                cand = np.maximum(m_orth - co, m_diag - cd)
                np.maximum(cand, neg_inf, out=cand)
                u = cand
                u[goal_mask] = np.float32(0.0)

            ca_r = so_a[:, 4]
            sa_r = so_a[:, 5]
            head_ok = np.isfinite(ca_r) & np.isfinite(sa_r)
            ca_s = np.where(head_ok, ca_r, np.float32(0.0))
            sa_s = np.where(head_ok, sa_r, np.float32(0.0))
            hn_raw = np.hypot(ca_s, sa_s)
            head_ok &= np.isfinite(hn_raw)
            inv_hn = np.float32(1.0) / np.maximum(
                np.where(head_ok, hn_raw, np.float32(1.0)), np.float32(1e-6)
            )
            ca = np.where(head_ok, ca_s, np.float32(0.0)) * inv_hn
            sa = np.where(head_ok, sa_s, np.float32(0.0)) * inv_hn

            ego_ix = np.clip(
                np.floor(np.where(np.isfinite(ego_gx), np.clip(ego_gx, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
                0,
                g_sz - 1,
            )
            ego_iy = np.clip(
                np.floor(np.where(np.isfinite(ego_gy), np.clip(ego_gy, -2.0, g_sz + 1.0), -2.0)).astype(np.int32),
                0,
                g_sz - 1,
            )
            u_ego = _bilinear_sample_single_ch_np(u, ego_gx[:, None], ego_gy[:, None], g_sz)[:, 0]
            c_ego = c[bi, ego_iy, ego_ix]

            fwd_u = _GP_COS_NP[None, :]
            lat_u = _GP_SIN_NP[None, :]
            dir_dx = fwd_u * ca[:, None] - lat_u * sa[:, None]
            dir_dy = fwd_u * sa[:, None] + lat_u * ca[:, None]
            gx1 = np.where(head_ok[:, None], ego_gx[:, None] + dir_dx, np.float32(-1.5))
            gy1 = np.where(head_ok[:, None], ego_gy[:, None] + dir_dy, np.float32(-1.5))
            gx2 = np.where(head_ok[:, None], ego_gx[:, None] + np.float32(2.0) * dir_dx, np.float32(-1.5))
            gy2 = np.where(head_ok[:, None], ego_gy[:, None] + np.float32(2.0) * dir_dy, np.float32(-1.5))
            u1 = _bilinear_sample_single_ch_np(u, gx1, gy1, g_sz)
            u2 = _bilinear_sample_single_ch_np(u, gx2, gy2, g_sz)

            inv_wo = np.float32(1.0) / np.maximum(w_o, np.float32(1e-3))
            d1 = np.clip((u1 - u_ego[:, None]) * inv_wo, np.float32(-8.0), np.float32(8.0)) * np.float32(0.25)
            d2 = np.clip((u2 - u_ego[:, None]) * inv_wo, np.float32(-8.0), np.float32(8.0)) * np.float32(0.25)
            logits = np.float32(2.0) * ((u1 - u_ego[:, None]) * inv_wo)
            logits = logits - np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), np.float32(1e-6))

            feats_a = np.empty((n_act, GRID_PROP_FEAT_DIM), dtype=np.float32)
            feats_a[:, 0:8] = d1
            feats_a[:, 8:16] = d2
            feats_a[:, 16] = np.clip(c_ego * inv_wo, np.float32(0.0), np.float32(8.0)) * np.float32(0.25)
            feats_a[:, 17] = np.clip((-u_ego * inv_wo) / np.float32(g_sz), np.float32(0.0), np.float32(4.0))
            feats_a[:, 18] = np.sum(probs * fwd_u, axis=-1)
            feats_a[:, 19] = np.sum(probs * lat_u, axis=-1)
            feats_a[:, 20] = np.float32(1.0)

            c_full[idx] = c
            u_full[idx] = u
            goal_ix_full[idx] = goal_ix
            goal_iy_full[idx] = goal_iy
            ego_ix_full[idx] = ego_ix
            ego_iy_full[idx] = ego_iy
            out_feats[idx] = feats_a

        return {
            "active": active_full.reshape(lead),
            "c": c_full.reshape(*lead, g_sz, g_sz),
            "u": u_full.reshape(*lead, g_sz, g_sz),
            "goal_ix": goal_ix_full.reshape(lead),
            "goal_iy": goal_iy_full.reshape(lead),
            "ego_ix": ego_ix_full.reshape(lead),
            "ego_iy": ego_iy_full.reshape(lead),
            "feats": out_feats.reshape(*lead, GRID_PROP_FEAT_DIM),
        }

    def _read_net_has_hooks(self) -> bool:
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return True
        rn = self._modules.get("read_net")
        if rn is None or rn._forward_hooks or rn._forward_pre_hooks or type(rn) is not nn.Sequential:
            return True
        for m in rn._modules.values():
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        return False

    def forward(
        self,
        self_obs: torch.Tensor,
        *,
        revisit_mem: torch.Tensor | None = None,
        slam_obs: torch.Tensor | None = None,
        ever_clr: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Compute honest-view grid-propagation residual ``(*lead, d_model)``."""
        lead = self_obs.shape[:-1]
        bsz = math.prod(lead) if lead else 1
        rn_top = self._modules.get("read_net")
        if type(rn_top) is nn.Sequential and len(rn_top) > 0 and hasattr(rn_top[0], "weight"):
            w_l0 = rn_top[0].weight
            out_dtype = w_l0.dtype if isinstance(w_l0, torch.Tensor) else torch.float32
        elif rn_top is not None:
            p0 = next(rn_top.parameters(), None)
            out_dtype = p0.dtype if p0 is not None else torch.float32
        else:
            out_dtype = torch.float32
        if bsz == 0 or self_obs.shape[-1] <= _GP_SO_IN_SITE:
            return self_obs.new_zeros((*lead, self.d_model), dtype=out_dtype)

        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])
        rm_flat = (
            revisit_mem.reshape(bsz, self.grid_size, self.grid_size, REVISIT_MEM_DIM)
            if revisit_mem is not None
            else None
        )
        sl_flat = (
            slam_obs.reshape(bsz, self.grid_size, self.grid_size, SLAM_CHANNELS)
            if slam_obs is not None
            else None
        )
        ec_flat = (
            ever_clr.reshape(bsz, self.grid_size, self.grid_size)
            if ever_clr is not None
            else None
        )

        if (
            so_flat.device.type == "cpu"
            and (rm_flat is None or rm_flat.device.type == "cpu")
            and (sl_flat is None or sl_flat.device.type == "cpu")
            and (ec_flat is None or ec_flat.device.type == "cpu")
            and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.training
        ):
            dims_np = _normalize_env_dims_np(env_dims, lead)
            if (
                bsz > 0
                and 0 < self.grid_size <= 16
                and 0 < self.num_steps <= 64
                and 0 < self.hidden_dim <= 128
                and 0 < self.d_model <= 512
                and so_flat.dtype == torch.float32
                and so_flat.is_contiguous()
                and so_flat.shape[-1] > _GP_SO_IN_SITE
                and out_dtype == torch.float32
                and (rm_flat is None or (rm_flat.dtype == torch.float32 and rm_flat.is_contiguous()))
                and (sl_flat is None or (sl_flat.dtype == torch.float32 and sl_flat.is_contiguous()))
                and (ec_flat is None or (ec_flat.dtype == torch.float32 and ec_flat.is_contiguous()))
            ):
                rn = self._modules.get("read_net")
                if (
                    not self._read_net_has_hooks()
                    and rn is not None
                    and len(rn) == 3
                    and type(rn[0]) is nn.Linear
                    and type(rn[1]) is nn.SiLU
                    and type(rn[2]) is nn.Linear
                    and rn[0].bias is None
                    and rn[2].bias is None
                ):
                    l0, l2 = rn[0], rn[2]
                    lib = _get_c99_fast_lib()
                    if lib is not None and hasattr(lib, "ts_grid_prop_cpu"):
                        cw_t = self.cost_w
                        w0_t = l0.weight
                        w1_t = l2.weight
                        if (
                            cw_t.device.type == "cpu" and cw_t.dtype == torch.float32 and cw_t.is_contiguous()
                            and w0_t.device.type == "cpu" and w0_t.dtype == torch.float32 and w0_t.is_contiguous()
                            and w1_t.device.type == "cpu" and w1_t.dtype == torch.float32 and w1_t.is_contiguous()
                            and int(l0.in_features) == GRID_PROP_FEAT_DIM
                            and int(l0.out_features) == self.hidden_dim
                            and int(l2.in_features) == self.hidden_dim
                            and int(l2.out_features) == self.d_model
                            and tuple(w0_t.shape) == (self.hidden_dim, GRID_PROP_FEAT_DIM)
                            and tuple(w1_t.shape) == (self.d_model, self.hidden_dim)
                        ):
                            w_o_f = float(math.exp(max(-1.3863, min(1.3863, float(self.log_w_orth.detach().item())))))
                            w_d_f = float(math.exp(max(-1.3863, min(1.3863, float(self.log_w_diag.detach().item())))))
                            cb_f = float(self.cost_bias.detach().item())
                            dims_c = np.ascontiguousarray(dims_np.reshape(-1), dtype=np.float32) if dims_np is not None else None
                            dims_ptr = int(dims_c.ctypes.data) if dims_c is not None else 0
                            out_t = torch.empty((bsz, self.d_model), dtype=torch.float32)
                            rc = lib.ts_grid_prop_cpu(
                                so_flat.data_ptr(),
                                int(so_flat.shape[1]),
                                rm_flat.data_ptr() if rm_flat is not None else 0,
                                sl_flat.data_ptr() if sl_flat is not None else 0,
                                ec_flat.data_ptr() if ec_flat is not None else 0,
                                dims_ptr,
                                bsz,
                                self.grid_size,
                                self.num_steps,
                                cw_t.data_ptr(),
                                cb_f,
                                w_o_f,
                                w_d_f,
                                self.hidden_dim,
                                self.d_model,
                                w0_t.data_ptr(),
                                w1_t.data_ptr(),
                                out_t.data_ptr(),
                            )
                            if rc == 0:
                                return out_t.reshape(*lead, self.d_model)
            so_np = so_flat.detach().numpy() if so_flat.dtype == torch.float32 else so_flat.detach().float().numpy()
            rm_np = (
                (rm_flat.detach().numpy() if rm_flat.dtype == torch.float32 else rm_flat.detach().float().numpy())
                if rm_flat is not None
                else None
            )
            sl_np = (
                (sl_flat.detach().numpy() if sl_flat.dtype == torch.float32 else sl_flat.detach().float().numpy())
                if sl_flat is not None
                else None
            )
            ec_np = (
                (ec_flat.detach().numpy() if ec_flat.dtype == torch.float32 else ec_flat.detach().float().numpy())
                if ec_flat is not None
                else None
            )
            feats = torch.from_numpy(self._run_cpu_np(so_np, rm_np, sl_np, dims_np, ever_clr_np=ec_np))
            if out_dtype == torch.float32 and not self._read_net_has_hooks():
                rn = self._modules.get("read_net")
                if (
                    rn is not None
                    and len(rn) == 3
                    and type(rn[0]) is nn.Linear
                    and type(rn[1]) is nn.SiLU
                    and type(rn[2]) is nn.Linear
                ):
                    l0, l2 = rn[0], rn[2]
                    if (
                        l0.weight.dtype == torch.float32
                        and l2.weight.dtype == torch.float32
                        and (l0.bias is None or l0.bias.dtype == torch.float32)
                        and (l2.bias is None or l2.bias.dtype == torch.float32)
                    ):
                        h = F.silu(torch._C._nn.linear(feats, l0.weight, l0.bias))
                        out = torch._C._nn.linear(h, l2.weight, l2.bias)
                        return out.reshape(*lead, self.d_model)
            return self.read_net(feats.to(dtype=out_dtype)).reshape(*lead, self.d_model)

        so = so_flat.float() if so_flat.dtype != torch.float32 else so_flat
        alive = so[:, 8] > 0.5
        arm_a = so[:, _GP_SO_ARMED_A] > 0.5
        arm_b = (so[:, _GP_SO_ARMED_B] > 0.5) & (~arm_a)
        active = alive & (arm_a | arm_b)
        dims_t = _normalize_env_dims_torch(env_dims, lead, device=so.device)

        # In eager mode (not torch.compile), compact strictly to active rows so pre-plant/dead
        # ticks pay zero Bellman relaxation memory and compute (S3; one host sync via nonzero).
        compact_idx: torch.Tensor | None = None
        if not torch.compiler.is_compiling():
            act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                return so_flat.new_zeros((*lead, self.d_model), dtype=out_dtype)
            if act_idx.numel() < bsz:
                compact_idx = act_idx
                so = so.index_select(0, act_idx)
                arm_a = arm_a.index_select(0, act_idx)
                arm_b = arm_b.index_select(0, act_idx)
                active = active.index_select(0, act_idx)
                if rm_flat is not None:
                    rm_flat = rm_flat.index_select(0, act_idx)
                if sl_flat is not None:
                    sl_flat = sl_flat.index_select(0, act_idx)
                if ec_flat is not None:
                    ec_flat = ec_flat.index_select(0, act_idx)
                if dims_t is not None:
                    dims_t = dims_t.reshape(bsz).index_select(0, act_idx)

        n_run = so.shape[0]
        g_sz = self.grid_size

        dx = torch.where(arm_a, so[:, _GP_SO_SITE_A_DX], torch.where(arm_b, so[:, _GP_SO_SITE_B_DX], torch.zeros_like(so[:, 0])))
        dy = torch.where(arm_a, so[:, _GP_SO_SITE_A_DY], torch.where(arm_b, so[:, _GP_SO_SITE_B_DY], torch.zeros_like(so[:, 0])))
        pos_scale = float(OBS_POS_SCALE)
        if dims_t is None:
            inv_cell = torch.full((n_run,), float(g_sz) / pos_scale, device=so.device, dtype=torch.float32)
        else:
            inv_cell = float(g_sz) / dims_t.reshape(n_run).float().clamp_min(1e-6)

        ego_xm = so[:, 0] * pos_scale
        ego_ym = so[:, 1] * pos_scale
        goal_xm = ego_xm + dx * pos_scale
        goal_ym = ego_ym + dy * pos_scale
        ego_gx = ego_xm * inv_cell
        ego_gy = ego_ym * inv_cell
        goal_ix = _safe_grid_floor_torch(goal_xm * inv_cell, g_sz)
        goal_iy = _safe_grid_floor_torch(goal_ym * inv_cell, g_sz)
        goal_flat = goal_iy * g_sz + goal_ix
        goal_mask = F.one_hot(goal_flat, g_sz * g_sz).bool().reshape(n_run, g_sz, g_sz)

        cw = self.cost_w.float()
        cb_t = self.cost_bias.float()
        c_raw = cb_t.expand(n_run, g_sz, g_sz)
        bad_cell = torch.zeros((n_run, g_sz, g_sz), dtype=torch.bool, device=so.device)
        if rm_flat is not None:
            rm_raw = rm_flat.float()
            bad_cell = bad_cell | (~torch.isfinite(rm_raw[..., [0, 1, 4]]).all(dim=-1))
            rm_f = torch.nan_to_num(rm_raw, nan=0.0, posinf=0.0, neginf=0.0)
            c_raw = c_raw + cw[0] * rm_f[..., 0] + cw[1] * rm_f[..., 1] + cw[2] * rm_f[..., 4]
        if sl_flat is not None:
            sl_raw = sl_flat.float()
            bad_cell = bad_cell | (~torch.isfinite(sl_raw[..., :3]).all(dim=-1))
            sl_f = torch.nan_to_num(sl_raw, nan=0.0, posinf=0.0, neginf=0.0)
            sv, sc, sw = sl_f[..., 0], sl_f[..., 1], sl_f[..., 2]
            sc_eff = sc.clamp(0.0, 1.0)
            if ec_flat is not None:
                ec_raw = ec_flat.float()
                ec_safe = torch.where(torch.isfinite(ec_raw), ec_raw.clamp(0.0, 1.0), torch.zeros_like(sc_eff))
                sc_eff = torch.maximum(sc_eff, ec_safe)
            wall_only = sw * (1.0 - sc_eff)
            c_raw = c_raw + cw[3] * sv + cw[4] * sc + cw[5] * sw + cw[6] * wall_only
        c_raw = torch.where(torch.isfinite(c_raw) & (~bad_cell), c_raw, cb_t)

        c = F.softplus(c_raw) + 0.25
        w_o = torch.exp(self.log_w_orth.float().clamp(-1.3863, 1.3863))
        w_d = torch.exp(self.log_w_diag.float().clamp(-1.3863, 1.3863))
        co = w_o * c
        cd = w_d * c

        u_inf = float(GRID_PROP_U_INF)
        neg_inf = -u_inf
        zero = torch.zeros_like(c)
        u = torch.where(goal_mask, zero, torch.full_like(c, neg_inf))
        for _ in range(self.num_steps):
            u_pad = F.pad(u, (1, 1, 1, 1), value=neg_inf)
            m_orth = torch.maximum(
                torch.maximum(u_pad[:, :-2, 1:-1], u_pad[:, 2:, 1:-1]),
                torch.maximum(u_pad[:, 1:-1, :-2], u_pad[:, 1:-1, 2:]),
            )
            m_diag = torch.maximum(
                torch.maximum(u_pad[:, :-2, :-2], u_pad[:, :-2, 2:]),
                torch.maximum(u_pad[:, 2:, :-2], u_pad[:, 2:, 2:]),
            )
            cand = torch.maximum(m_orth - co, m_diag - cd).clamp_min(neg_inf)
            u = torch.where(goal_mask, zero, cand)

        ca_raw = so[:, 4]
        sa_raw = so[:, 5]
        # Guard non-finite heading AND (0, 0) before hypot:
        # d(hypot(0, 0))/da = 0/0 = NaN even behind clamp_min(1e-6).
        head_ok = torch.isfinite(ca_raw) & torch.isfinite(sa_raw)
        ca_s = torch.where(head_ok, ca_raw, torch.zeros_like(ca_raw))
        sa_s = torch.where(head_ok, sa_raw, torch.zeros_like(sa_raw))
        nz = (ca_s != 0.0) | (sa_s != 0.0)
        ca_h = torch.where(nz, ca_s, torch.ones_like(ca_s))
        sa_h = torch.where(nz, sa_s, torch.zeros_like(sa_s))
        h_raw = torch.hypot(ca_h, sa_h)
        head_ok = head_ok & torch.isfinite(h_raw)
        h_norm = torch.where(head_ok, h_raw, torch.ones_like(h_raw)).clamp_min(1e-6)
        ca = torch.where(head_ok & nz, ca_s, torch.zeros_like(ca_s)) / h_norm
        sa = torch.where(head_ok & nz, sa_s, torch.zeros_like(sa_s)) / h_norm

        fwd_u = self.dir_cos.unsqueeze(0)  # (1, 8)
        lat_u = self.dir_sin.unsqueeze(0)
        dir_dx = fwd_u * ca.unsqueeze(-1) - lat_u * sa.unsqueeze(-1)  # (N, 8)
        dir_dy = fwd_u * sa.unsqueeze(-1) + lat_u * ca.unsqueeze(-1)

        px = torch.cat(
            (ego_gx.unsqueeze(-1), ego_gx.unsqueeze(-1) + dir_dx, ego_gx.unsqueeze(-1) + 2.0 * dir_dx),
            dim=-1,
        )
        py = torch.cat(
            (ego_gy.unsqueeze(-1), ego_gy.unsqueeze(-1) + dir_dy, ego_gy.unsqueeze(-1) + 2.0 * dir_dy),
            dim=-1,
        )
        # Match C99 ts_gp_sample_border: clamp non-finite coords (and ring points 1..16 under
        # non-finite heading, keeping u_ego at index 0 intact) to fx/fy = -2.0 (px/py = -1.5),
        # and clamp finite coords to [-1.5, g_sz + 1.5] so grid_sample outputs/grads stay finite.
        pt_head_ok = torch.cat(
            (torch.ones((n_run, 1), dtype=torch.bool, device=so.device), head_ok.unsqueeze(-1).expand(-1, 16)),
            dim=-1,
        )
        px_safe = torch.where(
            pt_head_ok & torch.isfinite(px),
            px.clamp(-1.5, float(g_sz) + 1.5),
            torch.full_like(px, -1.5),
        )
        py_safe = torch.where(
            pt_head_ok & torch.isfinite(py),
            py.clamp(-1.5, float(g_sz) + 1.5),
            torch.full_like(py, -1.5),
        )
        inv_g = 2.0 / float(g_sz)
        grid = torch.stack((px_safe * inv_g - 1.0, py_safe * inv_g - 1.0), dim=-1).unsqueeze(1)  # (N, 1, 17, 2)
        u_samp = F.grid_sample(
            u.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).reshape(n_run, 17)
        u_ego = u_samp[:, 0:1]
        u1 = u_samp[:, 1:9]
        u2 = u_samp[:, 9:17]

        ego_ix = _safe_grid_floor_torch(ego_gx, g_sz)
        ego_iy = _safe_grid_floor_torch(ego_gy, g_sz)
        bi = torch.arange(n_run, device=so.device)
        c_ego = c[bi, ego_iy, ego_ix].unsqueeze(-1)

        inv_wo = 1.0 / w_o.clamp_min(1e-3)
        d1 = ((u1 - u_ego) * inv_wo).clamp(-8.0, 8.0) * 0.25
        d2 = ((u2 - u_ego) * inv_wo).clamp(-8.0, 8.0) * 0.25
        probs = F.softmax(2.0 * ((u1 - u_ego) * inv_wo), dim=-1)
        grad_fwd = (probs * fwd_u).sum(dim=-1, keepdim=True)
        grad_lat = (probs * lat_u).sum(dim=-1, keepdim=True)
        c_feat = (c_ego * inv_wo).clamp(0.0, 8.0) * 0.25
        dist_feat = ((-u_ego * inv_wo) / float(g_sz)).clamp(0.0, 4.0)
        act_f = active.to(dtype=torch.float32).unsqueeze(-1)

        feats = torch.cat((d1, d2, c_feat, dist_feat, grad_fwd, grad_lat, act_f), dim=-1) * act_f
        out_run = self.read_net(feats.to(dtype=out_dtype)) * act_f.to(dtype=out_dtype)
        if compact_idx is not None:
            out_full = out_run.new_zeros((bsz, self.d_model))
            out_full.index_copy_(0, compact_idx, out_run)
            return out_full.reshape(*lead, self.d_model)
        return out_run.reshape(*lead, self.d_model)


# ---------------------------------------------------------------------------
# Cycle 5 — Layer-2 Generic Hindsight Move-Conditioning + Layer-3 Labeler
# ---------------------------------------------------------------------------

def label_tactiswarm_achieved_options(
    self_obs_tn: torch.Tensor,
    done_tn: torch.Tensor,
    *,
    horizon: int = 32,
    min_disp_m: float = 2.5,
    site_gain_m: float = 3.0,
    margin_m: float = 1.5,
    fake_leg1_m: float = 1.5,
    fake_leg2_m: float = 2.0,
    pos_scale: float = float(OBS_POS_SCALE),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer-3 TactiSwarm hindsight labeler (pure known-map distances, zero waypoints).

    Tags each alive trajectory step ``(t, n)`` with the macro option matching what the
    agent actually achieved over ``[t, t + horizon]`` in the same episode:
      - Blue: 0=EXEC_A, 1=EXEC_B, 2=SPLIT_A_MID, 3=SPLIT_B_MID, 4=FAKE_A_ROT_B,
              5=FAKE_B_ROT_A, 6=DEFAULT_SPREAD, 7=POSTPLANT_HOLD
      - Red:  0=SPLIT_HOLD, 1=STACK_A, 2=STACK_B, 3=PUSH_MID, 4=ROTATE_A,
              5=ROTATE_B, 6=SYNC_RETAKE, 7=SAVE_HOLD
    Returns ``(achieved_opt [T, N] long, valid [T, N] bool)``.
    """
    t_len, n_st = int(self_obs_tn.shape[0]), int(self_obs_tn.shape[1])
    h = int(horizon)
    dev = self_obs_tn.device
    opt_out = torch.zeros((t_len, n_st), dtype=torch.long, device=dev)
    val_out = torch.zeros((t_len, n_st), dtype=torch.bool, device=dev)
    if h < 2 or t_len <= h or n_st == 0:
        return opt_out, val_out

    so_f = self_obs_tn.float()
    d_b = done_tn.bool()
    # Episode boundary prefix sum: same episode iff zero dones in [t, t+h-1]
    d_cs = torch.cat(
        (torch.zeros((1, n_st), dtype=torch.long, device=dev), d_b.long().cumsum(dim=0)),
        dim=0,
    )
    t_end = t_len - h
    same_ep = (d_cs[h:t_len] - d_cs[:t_end]) == 0

    so_0 = so_f[:t_end]
    so_1 = so_f[h:t_len]
    h_mid = h // 2
    so_m = so_f[h_mid : h_mid + t_end]

    alive_ok = (so_0[..., 8] > 0.5) & (so_1[..., 8] > 0.5) & same_ep
    x0, y0 = so_0[..., 0] * float(pos_scale), so_0[..., 1] * float(pos_scale)
    x1, y1 = so_1[..., 0] * float(pos_scale), so_1[..., 1] * float(pos_scale)
    disp = torch.hypot(x1 - x0, y1 - y0)

    da0 = torch.hypot(so_0[..., 17], so_0[..., 18]) * float(pos_scale)
    db0 = torch.hypot(so_0[..., 20], so_0[..., 21]) * float(pos_scale)
    dam = torch.hypot(so_m[..., 17], so_m[..., 18]) * float(pos_scale)
    dbm = torch.hypot(so_m[..., 20], so_m[..., 21]) * float(pos_scale)
    da1 = torch.hypot(so_1[..., 17], so_1[..., 18]) * float(pos_scale)
    db1 = torch.hypot(so_1[..., 20], so_1[..., 21]) * float(pos_scale)

    dda = da1 - da0
    ddb = db1 - db0
    to_a = (dda <= -float(site_gain_m)) & (dda < (ddb - float(margin_m)))
    to_b = (ddb <= -float(site_gain_m)) & (ddb < (dda - float(margin_m)))
    hold = disp < float(min_disp_m)
    armed = (so_0[..., 23] > 0.5) | (so_0[..., 24] > 0.5)
    is_red = so_0[..., 9] > 0.5

    d2_ab = db1 - dbm
    d2_ba = da1 - dam
    raw_fake_ab = ((dam - da0) < -float(fake_leg1_m)) & (d2_ab < -float(fake_leg2_m)) & (~hold) & (~armed)
    raw_fake_ba = ((dbm - db0) < -float(fake_leg1_m)) & (d2_ba < -float(fake_leg2_m)) & (~hold) & (~armed)
    # Explicit mutually exclusive tie-break: pick the stronger leg-2 drop (fake_ab wins exact ties).
    fake_ab = raw_fake_ab & ((~raw_fake_ba) | (d2_ab <= d2_ba))
    fake_ba = raw_fake_ba & (~fake_ab)

    blue = torch.where(da1 < db1, torch.full_like(opt_out[:t_end], 2), torch.full_like(opt_out[:t_end], 3))
    blue = torch.where(hold & (~armed), torch.full_like(blue, 6), blue)
    blue = torch.where(hold & armed, torch.full_like(blue, 7), blue)
    blue = torch.where(to_a, torch.zeros_like(blue), blue)
    blue = torch.where(to_b, torch.ones_like(blue), blue)
    blue = torch.where(fake_ab, torch.full_like(blue, 4), blue)
    blue = torch.where(fake_ba, torch.full_like(blue, 5), blue)

    red = torch.where(armed, torch.full_like(opt_out[:t_end], 6), torch.full_like(opt_out[:t_end], 3))
    red = torch.where(hold & (~armed), torch.zeros_like(red), red)
    red = torch.where(hold & armed, torch.full_like(red, 7), red)
    red = torch.where(to_a & (da0 <= db0), torch.ones_like(red), red)
    red = torch.where(to_a & (da0 > db0), torch.full_like(red, 4), red)
    red = torch.where(to_b & (db0 <= da0), torch.full_like(red, 2), red)
    red = torch.where(to_b & (db0 > da0), torch.full_like(red, 5), red)

    opt_out[:t_end] = torch.where(is_red, red, blue)
    val_out[:t_end] = alive_ok
    return opt_out, val_out


def compute_move_hindsight_bc_loss(
    macro_move_film: nn.Linear,
    move_head: nn.Linear,
    opt_embed_fn: Any,
    actor_feat: torch.Tensor,
    achieved_opt: torch.Tensor,
    is_red: torch.Tensor,
    move_act: torch.Tensor,
    move_mask: torch.Tensor | None,
    valid: torch.Tensor,
    *,
    detach_feat: bool = True,
    detach_move_head: bool = True,
    detach_opt_embed: bool = True,
    mask_fill: float = -1e9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tier-2 game-agnostic zero-sync hindsight move-conditioning cross-entropy loss.

    Conditions ONLY the move pathway via ``macro_move_film(opt_emb)``; detaching
    ``actor_feat``, ``move_head``, and ``opt_emb`` guarantees zero gradient drift on
    combat, aim, stance, flash, reload, ``option_embed``, or the unconditioned trunk.
    Graph-break-free (no boolean indexing or ``.item()``) for ``torch.compile`` parity.
    Note: targets the bare ``move_head`` pathway (callers must disallow or wrap
    ``use_dir_move_head`` / ``use_aim_comp_move``).
    """
    v_mask = valid.bool()
    n_cls = int(move_head.out_features)
    act_idx = move_act.long().clamp(0, n_cls - 1)
    if move_mask is not None:
        m_b = move_mask.bool()
        is_legal = torch.gather(m_b, -1, act_idx.unsqueeze(-1)).squeeze(-1)
        v_mask = v_mask & is_legal
    v_f = v_mask.to(dtype=torch.float32)
    n_valid = v_f.sum()
    denom = n_valid.clamp_min(1.0)

    feat_in = actor_feat.detach() if detach_feat else actor_feat
    opt_in = achieved_opt.long().clamp(0, MACRO_NUM_OPTIONS - 1)
    opt_emb = opt_embed_fn(opt_in, is_red.bool())
    if detach_opt_embed:
        opt_emb = opt_emb.detach()
    opt_emb = opt_emb.to(dtype=feat_in.dtype)
    g, b = macro_move_film(opt_emb).chunk(2, dim=-1)
    feat_m = feat_in * (1.0 + g.tanh()) + b
    w_m = move_head.weight.detach() if detach_move_head else move_head.weight
    b_m = (
        (move_head.bias.detach() if detach_move_head else move_head.bias)
        if move_head.bias is not None
        else None
    )
    logits = F.linear(feat_m.to(dtype=w_m.dtype), w_m, b_m).float()
    if move_mask is not None:
        logits = logits.masked_fill(~move_mask.bool(), float(mask_fill))
    ce = F.cross_entropy(logits.reshape(-1, n_cls), act_idx.reshape(-1), reduction="none").reshape(v_f.shape)
    loss = (ce * v_f).sum() / denom
    acc = (((logits.argmax(dim=-1) == act_idx).to(dtype=torch.float32)) * v_f).sum() / denom
    return loss, acc.detach(), n_valid.detach()

