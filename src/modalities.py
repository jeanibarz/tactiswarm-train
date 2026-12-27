"""Multimodal Sensory Stems for WorldCore v1 (Continual Transfer Slice CT-4).

Implements RFC §3.3 & §4 Slice CT-4 within the Nano Arena CPU deployment envelope:
  1. ``AudioEnvelopeStem`` (10,944 params): shared per-ear MLP over 2 binaural channels x
     (8 log-mel bands x 4 sub-tick frames = 32 floats/ear):
     ``Linear(32, 64) -> SiLU -> Linear(64, 128)`` with learnable left/right ear tags
     summed across ears -> ``LN(128)``, attached as a post-base zero-gated residual stem
     (``ZeroGatedResidualStem(..., apply_norm=False)`` adds 128 gate params).
  2. ``NanoPatchPixelStem`` (45,504 params): zero-copy patch-major ``64x64x3`` -> 64 disjoint
     ``8x8`` patches (192 floats each) -> ``Linear(192, 64) -> SiLU`` (12,352 params) ->
     zero-copy ``2x2`` spatial merge ``Linear(256, 128) + LN(128)`` (33,152 params) +
     2D sinusoidal positional bias (0 params), producing ``K_vis = 16`` tokens routed through
     ``WorldCore``'s isolated ``ZeroGatedVisualCrossAttention`` (33,472 params).
  3. Staggered 5 Hz visual refresh (``agent_slot == tick % stride``, ``B_vis = 1`` crop/tick)
     with exact causal minibatch latch indexing matching sequential rollout bit-for-bit.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.contract import (
    AUDIO_DIM,
    AUDIO_EARS,
    TOK_ENEMY_VIS,
    TOK_SOUND,
    VIS_C,
    VIS_H,
    VIS_NUM_PATCHES,
    VIS_NUM_TOKENS,
    VIS_PATCH_DIM,
    VIS_PATCH_SIZE,
    VIS_W,
)
from src.world_core import _layer_init


# Token type channels (``tokens[..., k]`` one-hot) mirroring ``TS_TOK_*`` in ``sim/contract.py``.
# The RFC's "radar/sound-token jamming" is read as its §3.4 "mask visible enemy/sound tokens":
# ``TOK_ENEMY_VIS`` (an enemy currently seen) and ``TOK_SOUND`` (a heard noise ring), the structured
# enemy evidence a jammed sensor suite loses. Ally tokens ("teammate radar") are left alone.


def sample_structured_sensor_jam(
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    drop_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a post-encoder ray keep mask and a jammed enemy/sound token mask (RFC §3.4).

    Shared by CT-4 Stage-A stem alignment (``src.train``) and the eval-time Sensor-Jammed Probe
    (``src.eval_v2 --sections jam``). It never zeroes raw ``ray_obs``: an all-zero ray fan means
    "a wall 0.0 m away in every direction", not "no ray sensor". It returns ``ray_keep`` ``(B, 1)``
    for ``drop_base_stems={"ray": ray_keep}``, which zeroes the ray stem's *output*, alongside a
    copy of ``token_mask`` (bool) in which each ``TOK_ENEMY_VIS`` / ``TOK_SOUND`` token is hidden
    with probability ``drop_prob``. Ally, memory, smoke and ping tokens are never touched.
    """
    p = float(drop_prob)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"drop_prob must be in [0.0, 1.0], got {drop_prob}")
    bsz = int(tokens.shape[0])
    device = tokens.device
    tm_bool = token_mask.bool()
    if p <= 0.0:
        return torch.ones((bsz, 1), device=device, dtype=torch.float32), tm_bool
    is_drop_tok = (tokens[..., TOK_ENEMY_VIS] > 0.5) | (tokens[..., TOK_SOUND] > 0.5)
    if p >= 1.0:
        ray_keep = torch.zeros((bsz, 1), device=device, dtype=torch.float32)
        return ray_keep, tm_bool & (~is_drop_tok)

    if generator is not None:
        r_ray = torch.rand((bsz, 1), device=device, generator=generator)
        r_tok = torch.rand(tm_bool.shape, device=device, generator=generator)
    else:
        r_ray = torch.rand((bsz, 1), device=device)
        r_tok = torch.rand(tm_bool.shape, device=device)

    ray_keep = (r_ray >= p).to(torch.float32)
    tok_keep = r_tok >= p
    tm_dropped = tm_bool & ((~is_drop_tok) | tok_keep)
    return ray_keep, tm_dropped


def build_2d_sincos_pos_embed(
    grid_h: int = 4,
    grid_w: int = 4,
    d_model: int = 128,
) -> torch.Tensor:
    """Construct fixed 2D sinusoidal positional bias ``(1, grid_h * grid_w, d_model)`` (0 params)."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4 for 2D sincos embedding, got {d_model}")
    half_d = d_model // 2
    quarter_d = d_model // 4
    omega = torch.exp(
        torch.arange(quarter_d, dtype=torch.float32) * (-math.log(10000.0) / max(quarter_d, 1))
    )
    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy_flat = yy.reshape(-1, 1) * omega.unsqueeze(0)  # (H*W, D/4)
    xx_flat = xx.reshape(-1, 1) * omega.unsqueeze(0)  # (H*W, D/4)
    emb = torch.cat(
        [
            torch.sin(yy_flat),
            torch.cos(yy_flat),
            torch.sin(xx_flat),
            torch.cos(xx_flat),
        ],
        dim=-1,
    )
    assert emb.shape == (grid_h * grid_w, half_d * 2)
    return emb.unsqueeze(0).contiguous()


def hwc_to_patch_major(img: torch.Tensor) -> torch.Tensor:
    """Convert standard HWC ``(..., 64, 64, 3)`` images to 2x2-super-patch patch-major ``(..., 64, 64, 3)``.

    Matches ``ts_vis_patch_offset(gx, gy)`` in ``sim/tactiswarm_core.c`` bit-for-bit.
    """
    if img.ndim < 3 or tuple(img.shape[-3:]) != (VIS_H, VIS_W, VIS_C):
        raise ValueError(f"Expected trailing shape ({VIS_H}, {VIS_W}, {VIS_C}), got {tuple(img.shape)}")
    lead = img.shape[:-3]
    n_lead = len(lead)
    # Split H=64 into (sp_y=4, sub_y=2, ly=8) and W=64 into (sp_x=4, sub_x=2, lx=8)
    x = img.reshape(*lead, 4, 2, 8, 4, 2, 8, VIS_C)
    perm = list(range(n_lead)) + [
        n_lead + 0,  # sp_y
        n_lead + 3,  # sp_x
        n_lead + 1,  # sub_y
        n_lead + 4,  # sub_x
        n_lead + 2,  # ly
        n_lead + 5,  # lx
        n_lead + 6,  # c
    ]
    return x.permute(*perm).contiguous().reshape(*lead, VIS_NUM_PATCHES, VIS_PATCH_SIZE * VIS_PATCH_SIZE, VIS_C)


def patch_major_to_hwc(pm: torch.Tensor) -> torch.Tensor:
    """Inverse of ``hwc_to_patch_major``: convert patch-major ``(..., 64, 64, 3)`` back to HWC."""
    if pm.ndim < 3 or tuple(pm.shape[-3:]) != (VIS_NUM_PATCHES, VIS_PATCH_SIZE * VIS_PATCH_SIZE, VIS_C):
        raise ValueError(
            f"Expected trailing shape ({VIS_NUM_PATCHES}, {VIS_PATCH_SIZE * VIS_PATCH_SIZE}, {VIS_C}), "
            f"got {tuple(pm.shape)}"
        )
    lead = pm.shape[:-3]
    n_lead = len(lead)
    x = pm.reshape(*lead, 4, 4, 2, 2, 8, 8, VIS_C)
    perm = list(range(n_lead)) + [
        n_lead + 0,  # sp_y
        n_lead + 2,  # sub_y
        n_lead + 4,  # ly
        n_lead + 1,  # sp_x
        n_lead + 3,  # sub_x
        n_lead + 5,  # lx
        n_lead + 6,  # c
    ]
    return x.permute(*perm).contiguous().reshape(*lead, VIS_H, VIS_W, VIS_C)


class AudioEnvelopeStem(nn.Module):
    """Shared per-ear binaural audio envelope stem (10,944 params at d_model=128).

    Architecture (RFC §3.3):
      ``Linear(32, 64) -> SiLU -> Linear(64, 128)`` modulated by learnable left/right ear tags
      (breaking ear symmetry so binaural sum & ILD are both linearly expressible), summed
      across ears, then normalized by ``LayerNorm(128)``.

    Attach via ``agent.stems.register_residual_stem("audio", AudioEnvelopeStem(...), apply_norm=False)``
    so ``ZeroGatedResidualStem`` applies ``tanh(alpha_aud) * SiLU(out)`` with ``alpha_aud = 0``
    (exact 10,944 stem params + 128 gate params = 11,072 total).
    """

    def __init__(
        self,
        audio_dim: int = AUDIO_DIM,
        hidden_dim: int = 64,
        d_model: int = 128,
        num_ears: int = AUDIO_EARS,
    ) -> None:
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.num_ears = int(num_ears)

        self.fc1 = _layer_init(nn.Linear(self.audio_dim, self.hidden_dim))
        self.fc2 = _layer_init(nn.Linear(self.hidden_dim, self.d_model))
        self.ear_embed = nn.Parameter(torch.empty(self.num_ears, self.d_model))
        nn.init.orthogonal_(self.ear_embed, gain=0.5)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, audio_obs: torch.Tensor) -> torch.Tensor:
        if audio_obs.ndim >= 3 and audio_obs.shape[-2] == 8 and audio_obs.shape[-1] == 4:
            x = audio_obs.reshape(*audio_obs.shape[:-2], self.audio_dim)
        else:
            x = audio_obs
        if x.ndim < 2 or x.shape[-2] != self.num_ears or x.shape[-1] != self.audio_dim:
            raise ValueError(
                f"AudioEnvelopeStem expects trailing shape ({self.num_ears}, {self.audio_dim}), "
                f"got {tuple(audio_obs.shape)}"
            )
        h = self.fc2(F.silu(self.fc1(x)))  # (*lead, 2, D)
        h = h * (1.0 + self.ear_embed)
        return self.norm(h.sum(dim=-2))


class NanoPatchPixelStem(nn.Module):
    """Zero-copy patch-major 2D visual stem (45,504 params at d_model=128, no Conv2d/oneDNN).

    Architecture (RFC §3.3):
      - Zero-copy reshape of patch-major ``(*lead, 64, 64, 3)`` -> ``(*lead, 64, 192)``
      - ``patch_proj = Linear(192, 64) -> SiLU`` (12,352 params)
      - Zero-copy ``2x2`` spatial merge ``(*lead, 64, 64)`` -> ``(*lead, 16, 256)``
      - ``merge_proj = Linear(256, 128) + LN(128)`` (33,152 params)
      - Fixed 2D sinusoidal positional bias ``(1, 16, 128)`` (0 params) -> ``K_vis = 16`` tokens.
    """

    def __init__(
        self,
        patch_size: int = VIS_PATCH_SIZE,
        in_channels: int = VIS_C,
        grid_size: int = 8,
        patch_dim: int = 64,
        d_model: int = 128,
        *,
        patch_major: bool = True,
    ) -> None:
        super().__init__()
        if grid_size % 2 != 0:
            raise ValueError(f"grid_size must be even for 2x2 spatial merge, got {grid_size}")
        self.patch_size = int(patch_size)
        self.in_channels = int(in_channels)
        self.grid_size = int(grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.patch_in_dim = self.patch_size * self.patch_size * self.in_channels
        self.patch_dim = int(patch_dim)
        self.d_model = int(d_model)
        self.num_tokens = (self.grid_size // 2) * (self.grid_size // 2)
        self.patch_major = bool(patch_major)

        self.patch_proj = _layer_init(nn.Linear(self.patch_in_dim, self.patch_dim))
        self.merge_proj = _layer_init(nn.Linear(4 * self.patch_dim, self.d_model))
        self.merge_norm = nn.LayerNorm(self.d_model)
        self.register_buffer(
            "pos_embed",
            build_2d_sincos_pos_embed(
                grid_h=self.grid_size // 2,
                grid_w=self.grid_size // 2,
                d_model=self.d_model,
            ),
        )

    def forward(
        self,
        vis_obs: torch.Tensor,
        *,
        patch_major: bool | None = None,
    ) -> torch.Tensor:
        use_pm = self.patch_major if patch_major is None else bool(patch_major)
        if vis_obs.ndim >= 2 and tuple(vis_obs.shape[-2:]) == (self.num_patches, self.patch_in_dim):
            lead = vis_obs.shape[:-2]
            x_patches = vis_obs
        else:
            if vis_obs.ndim < 3 or tuple(vis_obs.shape[-3:]) != (VIS_H, VIS_W, self.in_channels):
                raise ValueError(
                    f"NanoPatchPixelStem expects trailing shape ({VIS_H}, {VIS_W}, {self.in_channels}) "
                    f"or ({self.num_patches}, {self.patch_in_dim}), got {tuple(vis_obs.shape)}"
                )
            lead = vis_obs.shape[:-3]
            src = vis_obs if use_pm else hwc_to_patch_major(vis_obs)
            x_patches = src.reshape(*lead, self.num_patches, self.patch_in_dim)

        h = F.silu(self.patch_proj(x_patches))  # (*lead, 64, 64)
        h_merged = h.reshape(*lead, self.num_tokens, 4 * self.patch_dim)  # (*lead, 16, 256)
        tokens = self.merge_norm(self.merge_proj(h_merged))  # (*lead, 16, 128)
        return tokens + self.pos_embed.to(device=tokens.device, dtype=tokens.dtype)


def resolve_vis_agent_slots(
    batch_size: int,
    stride: int,
    device: torch.device,
    *,
    agent_slots: torch.Tensor | None = None,
    team_size: int | None = None,
) -> torch.Tensor:
    """Resolve per-stream stagger slot indices ``(B,)`` in ``[0, stride)``."""
    s = max(1, int(stride))
    if agent_slots is not None:
        return agent_slots.to(device=device, dtype=torch.long).reshape(-1) % s
    if team_size is not None and int(team_size) > 0 and batch_size % int(team_size) == 0:
        ts = int(team_size)
        return (torch.arange(batch_size, device=device, dtype=torch.long) % ts) % s
    return torch.arange(batch_size, device=device, dtype=torch.long) % s


def compute_causal_vis_latch_plan(
    done_prev_seq: torch.Tensor,
    init_vis_tick: torch.Tensor | None,
    init_latched_valid: torch.Tensor | None,
    *,
    stride: int,
    agent_slots: torch.Tensor | None = None,
    team_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact causal refresh & latch indices for staggered ``(T, B)`` visual unrolls.

    Matches sequential tick-by-tick ``act``/``forward`` refresh & latching bit-for-bit across
    arbitrary mid-chunk episode resets and non-zero chunk boundaries.

    Returns:
        - ``refresh_mask``: ``(T, B)`` bool — ticks where ``pixel_stem`` executes.
        - ``gather_idx``: ``(T, B)`` long in ``[0, T + 1]`` where:
            ``0`` = unlatched zeros (``vis_valid == False``),
            ``1`` = ``init_latched_tokens`` (valid carried from before chunk),
            ``t + 2`` = freshly encoded tokens from chunk tick ``t``.
        - ``vis_valid_seq``: ``(T, B)`` bool — ``gather_idx > 0``.
        - ``final_vis_tick``: ``(B,)`` long — tick counter after chunk step ``T - 1``.
    """
    t_len, bsz = int(done_prev_seq.shape[0]), int(done_prev_seq.shape[1])
    device = done_prev_seq.device
    s = max(1, int(stride))
    done_b = done_prev_seq.bool()
    slots = resolve_vis_agent_slots(bsz, s, device, agent_slots=agent_slots, team_size=team_size)

    cur_tick = (
        init_vis_tick.to(device=device, dtype=torch.long).clone()
        if init_vis_tick is not None
        else torch.zeros((bsz,), device=device, dtype=torch.long)
    )
    cur_src = (
        init_latched_valid.to(device=device, dtype=torch.bool).to(torch.long)
        if init_latched_valid is not None
        else torch.zeros((bsz,), device=device, dtype=torch.long)
    )

    refresh_rows: list[torch.Tensor] = []
    gather_rows: list[torch.Tensor] = []
    zeros_l = torch.zeros((bsz,), device=device, dtype=torch.long)

    for t in range(t_len):
        d_t = done_b[t]
        cur_tick = torch.where(d_t, zeros_l, cur_tick)
        cur_src = torch.where(d_t, zeros_l, cur_src)
        if s <= 1:
            ref_t = torch.ones((bsz,), device=device, dtype=torch.bool)
        else:
            ref_t = (cur_tick % s) == slots
        cur_src = torch.where(ref_t, torch.full_like(cur_src, t + 2), cur_src)
        refresh_rows.append(ref_t)
        gather_rows.append(cur_src)
        cur_tick = cur_tick + 1

    refresh_mask = torch.stack(refresh_rows, dim=0)  # (T, B)
    gather_idx = torch.stack(gather_rows, dim=0)     # (T, B)
    vis_valid_seq = gather_idx > 0                   # (T, B)
    return refresh_mask, gather_idx, vis_valid_seq, cur_tick


def unroll_staggered_pixel_stem(
    pixel_stem: NanoPatchPixelStem,
    vis_seq: torch.Tensor,
    done_prev_seq: torch.Tensor,
    *,
    stride: int = 1,
    init_latched_tokens: torch.Tensor | None = None,
    init_latched_valid: torch.Tensor | None = None,
    init_vis_tick: torch.Tensor | None = None,
    agent_slots: torch.Tensor | None = None,
    team_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ``vis_seq (T, B, 64, 64, 3)`` with exact causal staggered latching.

    Only runs ``pixel_stem`` on refreshed ``(t, b)`` frames (~``1/stride`` of total frames),
    then causally gathers latched tokens so gradients flow strictly to refreshed frames and
    outputs match sequential tick-by-tick ``act()``/``forward()`` bit-for-bit.

    Returns:
        ``(vis_tokens_seq, vis_valid_seq, final_latched_tokens, final_latched_valid, final_vis_tick)``
        where ``vis_tokens_seq`` has shape ``(T, B, K_vis, D)`` and ``vis_valid_seq`` has shape ``(T, B)``.
    """
    t_len, bsz = int(vis_seq.shape[0]), int(vis_seq.shape[1])
    k_vis = pixel_stem.num_tokens
    d_model = pixel_stem.d_model
    device = vis_seq.device

    def _infer_out_dtype() -> torch.dtype:
        param = next(pixel_stem.parameters(), None)
        probe_dtype = param.dtype if param is not None else vis_seq.dtype
        empty_probe = vis_seq.new_empty((0, *vis_seq.shape[2:]), dtype=probe_dtype)
        with torch.no_grad():
            return pixel_stem(empty_probe).dtype

    if t_len == 0:
        out_dtype = _infer_out_dtype()
        vis_tokens_seq = vis_seq.new_zeros((0, bsz, k_vis, d_model), dtype=out_dtype)
        vis_valid_seq = torch.zeros((0, bsz), device=device, dtype=torch.bool)
        final_latched_tokens = (
            init_latched_tokens.to(device=device, dtype=out_dtype).detach()
            if init_latched_tokens is not None
            else vis_seq.new_zeros((bsz, k_vis, d_model), dtype=out_dtype)
        )
        final_latched_valid = (
            init_latched_valid.to(device=device, dtype=torch.bool).detach()
            if init_latched_valid is not None
            else torch.zeros((bsz,), device=device, dtype=torch.bool)
        )
        final_vis_tick = (
            init_vis_tick.to(device=device, dtype=torch.long).detach()
            if init_vis_tick is not None
            else torch.zeros((bsz,), device=device, dtype=torch.long)
        )
        return (
            vis_tokens_seq,
            vis_valid_seq,
            final_latched_tokens,
            final_latched_valid,
            final_vis_tick,
        )

    refresh_mask, gather_idx, vis_valid_seq, final_vis_tick = compute_causal_vis_latch_plan(
        done_prev_seq,
        init_vis_tick,
        init_latched_valid,
        stride=stride,
        agent_slots=agent_slots,
        team_size=team_size,
    )

    if max(1, int(stride)) <= 1:
        vis_tokens_seq = pixel_stem(vis_seq)  # (T, B, K_vis, D)
        return (
            vis_tokens_seq,
            vis_valid_seq,
            vis_tokens_seq[-1].detach(),
            vis_valid_seq[-1].detach(),
            final_vis_tick.detach(),
        )

    # Encode ONLY the refreshed (t, b) frames (e.g. 1/5th of frames at stride=5).
    flat_ref = refresh_mask.reshape(-1)
    ref_indices = torch.nonzero(flat_ref, as_tuple=False).squeeze(-1)
    if ref_indices.numel() > 0:
        vis_flat = vis_seq.reshape(t_len * bsz, *vis_seq.shape[2:])
        encoded_ref = pixel_stem(vis_flat.index_select(0, ref_indices))  # (N_ref, K_vis, D)
        out_dtype = encoded_ref.dtype
        encoded_table = encoded_ref.new_zeros((t_len * bsz, k_vis, d_model))
        encoded_table.index_copy_(0, ref_indices, encoded_ref)
        encoded_chunk = encoded_table.view(t_len, bsz, k_vis, d_model)
    else:
        out_dtype = _infer_out_dtype()
        encoded_chunk = vis_seq.new_zeros((t_len, bsz, k_vis, d_model), dtype=out_dtype)

    zero_slot = encoded_chunk.new_zeros((1, bsz, k_vis, d_model))
    if init_latched_tokens is not None:
        init_slot = init_latched_tokens.to(device=device, dtype=out_dtype).unsqueeze(0)
    else:
        init_slot = encoded_chunk.new_zeros((1, bsz, k_vis, d_model))

    # Table layout along dim=0: [0]=zeros, [1]=init_latched, [2..T+1]=chunk ticks 0..T-1
    table = torch.cat([zero_slot, init_slot, encoded_chunk], dim=0)  # (T + 2, B, K_vis, D)
    idx_exp = gather_idx.unsqueeze(-1).unsqueeze(-1).expand(t_len, bsz, k_vis, d_model)
    vis_tokens_seq = torch.gather(table, dim=0, index=idx_exp)  # (T, B, K_vis, D)

    return (
        vis_tokens_seq,
        vis_valid_seq,
        vis_tokens_seq[-1].detach(),
        vis_valid_seq[-1].detach(),
        final_vis_tick.detach(),
    )
