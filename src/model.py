"""Scale-Agnostic Nano Tactical Swarm Model (TactiSwarmAgent) + Training-Only CTDE Critic.

Architecture highlights (strictly <= 850K deployed params, < 5 ms CPU B=5):
1. Self + 24-Ray 1D-Conv + Rule-Card encoder -> d_model=128 self query token.
2. Permutation-invariant Masked Entity Cross-Attention (2 layers, 4 heads, NaN-safe for
   all-zero token masks) fused with Masked Mean + Max DeepSets pooling -> h_t (128).
   Works zero-shot across 3v3 -> 5v5 -> 8v8 -> 12v12 without changing a single weight.
3. Factorized MinGRU temporal contexts:
   - phys_mingru (z_phys, 32-dim): driven by JEPA dynamics loss to infer hidden physics
     mutators (friction, speed, lag, HP) without gradient leakage from PPO.
   - social_mingru (z_team 24-dim + z_opp 24-dim): tracks teammate intent and occluded
     enemy beliefs across fog-of-war.
4. Factored Multi-Discrete Actor heads: move_dir (9), aim_delta (7), stance_act (5).
5. Mini-JEPA World Model: FiLM(z_phys)-modulated residual latent dynamics + SIGReg /
   TC-LeWM isotropic Gaussian anti-collapse + Belief Ghost head predicting top-K=3
   occluded enemy (rel_x, rel_y, confidence) for the 60 FPS viewer.
6. Separate training-only CTDECritic (discarded at deployment -> 0 Arena params) predicting
   all 6 decomposed reward components (TS_NUM_REW_COMPS).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass, fields as dataclass_fields, replace as dataclass_replace
import hashlib
import math
import warnings
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sim.contract as _sim_contract
from sim.contract import (
    ACT_HE,
    AIM_DELTAS_DEG,
    AIM_DELTAS_FINE_DEG,
    AIM_IDX_ZERO,
    AUDIO_DIM,
    AUDIO_EARS,
    CALLOUT_BOMB,
    CALLOUT_NOT_HERE,
    CALLOUT_ROTATE,
    CRITIC_MAP_DIM,
    DEFAULT_VISION_RANGE,
    EGO_DIR_COS,
    EGO_DIR_SIN,
    EVADE_SHIELD_RUSH,
    EVADE_VAULT,
    GLOBAL_STATE_DIM,
    MAP_H,
    MAP_W,
    MATCH_BRIEF_DIM,
    MAX_AGENTS,
    MAX_PER_TEAM,
    MAX_TOKENS,
    NAV_OBS_DIM,
    NUM_AIM_DELTAS,
    NUM_AIM_DELTAS_FINE,
    NUM_CALLOUT_ACTS,
    NUM_MOVE_DIRS,
    NUM_RAYS,
    NUM_REW_COMPS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_CQB,
    NUM_STANCE_ACTS_DYN,
    NUM_STANCE_ACTS_HE,
    OBS_POS_SCALE,
    RAY_FEAT_DIM,
    REW_COMBAT,
    REW_UTILITY,
    RULE_AMMO_CQB,
    RULE_CARD_DIM,
    RULE_DYNAMIC_MOVEMENT,
    RULE_FINE_AIM,
    SELF_OBS_DIM,
    SO_AIM_COS,
    SO_AIM_SIN,
    SO_ARMED_A,
    SO_ARMED_B,
    SO_EVADE_CD,
    SO_EVADE_KIND,
    SO_EVADE_TICKS,
    SO_GUN_READY,
    SO_HE_CHARGES,
    SO_IN_SITE,
    SO_POSTURE,
    SO_SITE_A_DX,
    SO_SITE_A_DY,
    SO_SITE_B_DX,
    SO_SITE_B_DY,
    SO_SUPPRESSION,
    STATIC_MAP_CHANNELS,
    STATIC_MAP_GRID,
    TILE_DOOR,
    TILE_EMPTY,
    TILE_LOW_COVER,
    TILE_SITE_A,
    TILE_SITE_B,
    TILE_SPAWN_BLUE,
    TILE_SPAWN_RED,
    TILE_THIN_COVER,
    TILE_WALL,
    TOKEN_DIM,
    VIS_C,
    VIS_H,
    VIS_NUM_TOKENS,
    VIS_W,
)
from src import km_native as _km_native
from src.modalities import (
    AudioEnvelopeStem,
    NanoPatchPixelStem,
    resolve_vis_agent_slots,
    sample_structured_sensor_jam,
    unroll_staggered_pixel_stem,
)
from src.macro import (
    BoundedMacroMinGRUCell,
    MACRO_DECISION_INTERVAL,
    DEFAULT_MACRO_RADIO_RANGE,
    MACRO_MINGRU_DIM,
    MACRO_NUM_OPTIONS,
    MACRO_OPTION_EMBED_DIM,
    MACRO_RADIO_DIM,
    MACRO_RADIO_INTERVAL,
    MacroManager,
    MacroRadioBusState,
    MacroRadioChannel,
    MacroVQRadio,
    GRID_PROP_FEAT_DIM,
    GRID_PROP_GRID,
    GRID_PROP_HIDDEN_DIM,
    GRID_PROP_STEPS,
    GridPropPlanner,
    unroll_gp_ever_clr,
    update_gp_ever_clr,
    REVISIT_MEM_5X5_TO_7X7_IDX,
    REVISIT_MEM_CELLS,
    REVISIT_MEM_DIM,
    REVISIT_MEM_GRID,
    RevisitGridMemory,
    SLAM_CHANNELS,
    SLAM_GRID,
    SPATIAL_MEM_5X5_TO_7X7_IDX,
    SPATIAL_MEM_CELLS,
    SPATIAL_MEM_DIM,
    SPATIAL_MEM_GRID,
    SlamActorEncoder,
    SpatialGridMemory,
    _get_c99_fast_lib,
    _normalize_env_dims_np,
    _normalize_env_dims_torch,
    compute_macro_triggers,
)
from src.horizon_pyramid import (
    CF_LATENT_DIM,
    CF_Q_BINS,
    CF_Q_VMAX,
    CF_Q_VMIN,
    CF_ROLLOUT_STEPS,
    CounterfactualMacroDecoders,
    CounterfactualMacroPlanner,
    HorizonPyramidBottleneck,
    MultiHorizonPyramidDecoders,
    PYRAMID_GRID_SIZE,
    PYRAMID_LATENT_DIM,
)
from src.voice_to_weights import TACTIC_DIM, VoiceFiLMParams
from src.vq_radio import (
    RadioBusState,
    RadioChannel,
    SemanticallyAnchoredVQRadio,
    shuffle_alive_radio_embeddings,
)
from src.world_core import (
    ActionEncoder,
    CANONICAL_ACTION_DIM,
    FiLMModulator,
    GameAdapter,
    GameAdapterSpec,
    GameCritic,
    GamePolicyHead,
    GameState,
    MaskedCrossAttentionBlock,
    MinGRUCell,
    ModularStemBank,
    MultiGameWorldModel,
    NavBaseStem,
    RayBaseStem,
    StructuredRayMLP,
    UNIT_BEARING_DIM,
    WorldCore,
    ZeroGatedResidualStem,
    ZeroGatedVisualCrossAttention,
    _apply_cached_film,
    _layer_init,
    augment_tokens_with_unit_bearing,
    load_multigame_checkpoint,
    save_multigame_checkpoint,
)

ACTION_OH_DIM = NUM_MOVE_DIRS + NUM_AIM_DELTAS + NUM_STANCE_ACTS  # 9 + 7 + 5 = 21
MOVE_EGO_FLAG: int = int(getattr(_sim_contract, "MOVE_EGO_FLAG", 0x80))
STANCE_MASK_FILL: float = -1e4
CALLOUT_MASK_FILL: float = STANCE_MASK_FILL
DEFAULT_CALLOUT_INIT_BIAS: float = -4.0
# At 20 Hz, -4.0 fires spurious partial-mag reloads ~30%/s; -7.0 cuts init misfires to ~1.8%/s.
DEFAULT_RELOAD_INIT_BIAS: float = -7.0


def apply_reload_mask(reload_logits: torch.Tensor, reload_mask: torch.Tensor) -> torch.Tensor:
    """Mask illegal manual reload (bin 2) out of ``[..., 3]`` ``[AUTO, HOLD, RELOAD]`` logits."""
    legal = reload_mask.to(device=reload_logits.device, dtype=torch.bool).reshape(reload_logits.shape[:-1])
    out = reload_logits.clone()
    out[..., 2] = torch.where(legal, out[..., 2], out.new_full((), STANCE_MASK_FILL))
    return out


def sample_reload_action(
    reload_logits: torch.Tensor,
    reload_mask: torch.Tensor | None = None,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    """Sample 3-way ``[AUTO=0, HOLD=1, RELOAD=2]`` reload command (1:1 with ``TS_RELOAD_ACT_*``)."""
    if reload_mask is not None:
        legal = reload_mask.to(device=reload_logits.device, dtype=torch.bool).reshape(reload_logits.shape[:-1])
        logits = reload_logits.float().clone()
        logits[..., 2] = torch.where(legal, logits[..., 2], logits.new_full((), float("-inf")))
    else:
        logits = reload_logits.float()
    if deterministic:
        return logits.argmax(dim=-1).to(torch.uint8)
    return torch.distributions.Categorical(logits=logits).sample().to(torch.uint8)
# Exact (11, 7) barycentric projection table mapping 11-bin fine aim actions onto the 7 coarse
# aim columns so prev_act / ActionEncoder / JEPA stay 21-D while preserving exact angle expectation:
#   0..6 -> identity I_7 (-45, -15, -5, 0, +5, +15, +45 deg)
#   7 (-2.0 deg) -> 0.4*(-5) + 0.6*(0)
#   8 (-0.5 deg) -> 0.1*(-5) + 0.9*(0)
#   9 (+0.5 deg) -> 0.9*(0) + 0.1*(+5)
#  10 (+2.0 deg) -> 0.6*(0) + 0.4*(+5)
_AIM_BARY_NP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.4, 0.6, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.9, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.9, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0],
    ],
    dtype=np.float32,
)
# Previous-action stance one-hot for 7/8/9-action heads, folded onto the 5 legacy slots so ACTION_OH_DIM stays 21:
# MELEE / SWITCH_SIDEARM (CQB) map to zero rows, EVADE (RFC #188) maps onto SPRINT (1), HE (RFC #1561) maps onto UTILITY (3).
_STANCE_OH_NP = np.zeros((NUM_STANCE_ACTS_HE, NUM_STANCE_ACTS), dtype=np.float32)
_STANCE_OH_NP[:NUM_STANCE_ACTS, :NUM_STANCE_ACTS] = np.eye(NUM_STANCE_ACTS, dtype=np.float32)
_STANCE_OH_NP[NUM_STANCE_ACTS_DYN - 1, 1] = 1.0
_STANCE_OH_NP[ACT_HE, 3] = 1.0
_VALID_NUM_STANCE_ACTS = (NUM_STANCE_ACTS, NUM_STANCE_ACTS_CQB, NUM_STANCE_ACTS_DYN, NUM_STANCE_ACTS_HE)
# RFC #188 self_obs slots come from sim.contract (zero unless TS_RULE_DYNAMIC_MOVEMENT)
_SO_EVADE_TICKS = SO_EVADE_TICKS
_SO_EVADE_CD = SO_EVADE_CD
_SO_GUN_READY = SO_GUN_READY
_DYN_EVADE_STAMINA = 0.25
_AIM_BARY_CPU_F32 = torch.from_numpy(_AIM_BARY_NP)
_AIM_BARY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {
    (torch.device("cpu"), torch.float32): _AIM_BARY_CPU_F32,
}


def _get_aim_bary_table(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """Return cached ``(11, 7)`` float barycentric LUT on ``(device, dtype)`` with zero H2D copies."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    key = (dev, dtype)
    tbl = _AIM_BARY_CACHE.get(key)
    if tbl is not None:
        return tbl
    tbl = _AIM_BARY_CPU_F32.to(device=dev, dtype=dtype)
    if not torch.compiler.is_compiling():
        _AIM_BARY_CACHE[key] = tbl
        _AIM_BARY_CACHE[(tbl.device, tbl.dtype)] = tbl
    return tbl


_WORLD_CORE_FORWARD_ATTRS: frozenset[str] = frozenset(
    {
        "cross_attn_layers",
        "fusion",
        "phys_mingru",
        "social_mingru",
        "macro_mingru",
        "vq_radio",
        "macro_radio",
    }
)


def agent_env_rule_flags(agent: Any) -> int:
    """Rule bits an env must run so the sim plays every action ``agent``'s heads and stance mask allow.

    ``RULE_FINE_AIM`` for more than ``NUM_AIM_DELTAS`` aim bins, ``RULE_AMMO_CQB`` for more than
    ``NUM_STANCE_ACTS`` stance actions, and ``RULE_DYNAMIC_MOVEMENT`` (bit 24) when
    ``agent.env_dynamic_movement`` is ``True``, or ``None`` on an 8-action head (the default
    :func:`compute_stance_mask` reads as "EVADE valid"). Without bit 24 the sim runs EVADE as WALK.
    Code that builds its own env ORs this into every spec. Anything without these attributes, such
    as a scripted bot name, gets ``0``.
    """
    n_st = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
    env_dyn = getattr(agent, "env_dynamic_movement", None)
    flags = 0
    if int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)) > NUM_AIM_DELTAS:
        flags |= int(RULE_FINE_AIM)
    if n_st > NUM_STANCE_ACTS:
        flags |= int(RULE_AMMO_CQB)
    if (n_st == NUM_STANCE_ACTS_DYN) if env_dyn is None else bool(env_dyn):
        flags |= int(RULE_DYNAMIC_MOVEMENT)
    return flags


def compute_stance_mask(
    self_obs: torch.Tensor,
    rule_card: torch.Tensor | None = None,
    *,
    num_stance_acts: int = NUM_STANCE_ACTS,
    ammo_cqb: bool | None = None,
    dynamic_movement: bool | None = None,
    he_grenades: bool | None = None,
) -> torch.Tensor:
    """Compute exact boolean validity mask ``(*, 5)``, ``(*, 7)``, ``(*, 8)`` or ``(*, 9)`` for stance actions.

    5-action layout: ``[WALK, SPRINT, FIRE, UTILITY, PING]``.
    7-action CQB layout appends ``[MELEE, SWITCH_SIDEARM]`` matching ``sim/tactiswarm_core.c``.
    8-action layout (RFC #188) appends ``EVADE``. 9-action layout (RFC #1561) appends ``HE``
    (index ``8``), keeping index ``7`` (``EVADE``) masked false when ``dynamic_movement`` is off.
    ``dynamic_movement`` says whether the env runs ``TS_RULE_DYNAMIC_MOVEMENT`` (``rule_card`` only
    encodes bits 0..7); ``None`` means "yes" for an 8-action head and "no" for 9-action heads.
    ``he_grenades`` defaults to ``True`` on 9-action heads and ``False`` otherwise.

    Pure fp32 elementwise ops (zero host syncs, ``torch.compile``-friendly). On eager CPU
    inference, uses a bit-exact vectorized NumPy fast-path to cut dispatch overhead. Mirrors the
    C99 simulator's pre-decrement cooldown semantics (``thresh = 1.5 + action_delay_ticks``).
    """
    n_st = int(num_stance_acts)
    if n_st not in _VALID_NUM_STANCE_ACTS:
        raise ValueError(f"num_stance_acts must be one of {_VALID_NUM_STANCE_ACTS}, got {num_stance_acts}")
    dyn_on = (n_st == NUM_STANCE_ACTS_DYN) if dynamic_movement is None else bool(dynamic_movement)
    he_on = (n_st == NUM_STANCE_ACTS_HE) if he_grenades is None else bool(he_grenades)

    if (
        self_obs.device.type == "cpu"
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and (rule_card is None or rule_card.device.type == "cpu")
    ):
        so_np = self_obs.numpy() if self_obs.dtype == torch.float32 else self_obs.float().numpy()
        lead = so_np.shape[:-1]
        if rule_card is None:
            delay = np.zeros(lead, dtype=np.float32)
        else:
            rc_np = rule_card.numpy() if rule_card.dtype == torch.float32 else rule_card.float().numpy()
            rc_7 = rc_np[..., 7]
            if len(lead) == 0:
                rc_b = rc_7.reshape(())
            elif (
                rc_7.ndim == len(lead) - 1
                and rc_7.shape == lead[:-1]
                and (len(lead) < 2 or rc_7.shape != lead[1:])
            ):
                rc_b = np.broadcast_to(rc_7[..., np.newaxis], lead)
            else:
                rc_b = np.broadcast_to(rc_7, lead)
            delay = np.clip(np.rint(rc_b * np.float32(3.0)), np.float32(0.0), np.float32(3.0))

        inv_w_cd = (
            so_np[..., 43] * np.float32(1.0 / 10.0)
            + so_np[..., 44] * np.float32(1.0 / 3.0)
            + so_np[..., 45] * np.float32(1.0 / 9.0)
        )
        inv_w_rel = (
            so_np[..., 43] * np.float32(1.0 / 36.0)
            + so_np[..., 44] * np.float32(1.0 / 40.0)
            + so_np[..., 45] * np.float32(1.0 / 34.0)
        )
        thresh = np.float32(1.5) + delay
        has_cqb = so_np.shape[-1] >= 55
        if has_cqb:
            is_pistol = so_np[..., 50] > np.float32(0.5)
            is_knife = so_np[..., 51] > np.float32(0.5)
            inv_w_cd = np.where(
                is_pistol,
                np.float32(1.0 / 5.0),
                np.where(is_knife, np.float32(1.0 / 9.0), inv_w_cd),
            )
            inv_w_rel = np.where(
                is_pistol,
                np.float32(1.0 / 24.0),
                np.where(is_knife, np.float32(0.0), inv_w_rel),
            )
            ammo_block = (~is_knife) & (so_np[..., 32] <= np.float32(1e-4)) & (so_np[..., 33] <= np.float32(1e-4))
            draw_block = so_np[..., 54] > thresh * np.float32(1.0 / 8.0)
        else:
            ammo_block = (so_np[..., 32] <= np.float32(1e-4)) & (so_np[..., 33] <= np.float32(1e-4))
            draw_block = False

        vault_block = (delay < np.float32(0.5)) & (so_np[..., 37] > np.float32(0.5))
        has_dyn = so_np.shape[-1] > _SO_GUN_READY
        if has_dyn:
            # RFC #188: cooldowns tick down before the action is read, as for fire_cd (thresh = 1.5 + delay)
            gun_lock = (so_np[..., _SO_EVADE_TICKS] > np.float32(0.0)) | (
                so_np[..., _SO_GUN_READY] > thresh * np.float32(1.0 / 8.0)
            )
        else:
            gun_lock = np.zeros(lead, dtype=np.bool_)
        out = np.empty(lead + (n_st,), dtype=np.bool_)
        out[..., 0] = True
        out[..., 1] = (delay > np.float32(0.5)) | (
            (so_np[..., 7] > np.float32(0.05)) & (so_np[..., 37] <= np.float32(0.5))
        )
        fire_blocked = (
            (so_np[..., 14] > thresh * inv_w_cd)
            | (so_np[..., 33] > thresh * inv_w_rel)
            | ammo_block
            | draw_block
            | vault_block
            | gun_lock
        )
        out[..., 2] = ~fire_blocked
        out[..., 3] = (
            (so_np[..., 13] >= np.float32(0.25)) & (so_np[..., 15] <= thresh * np.float32(0.1)) & (~gun_lock)
        )
        out[..., 4] = so_np[..., 16] <= thresh * np.float32(0.05)
        if n_st >= NUM_STANCE_ACTS_CQB:
            if ammo_cqb is False or not has_cqb:
                out[..., 5] = False
                out[..., 6] = False
            else:
                if ammo_cqb is True:
                    cqb_on = np.ones(lead, dtype=np.bool_)
                else:
                    cqb_on = (
                        is_pistol
                        | is_knife
                        | (so_np[..., 52] > np.float32(1e-4))
                        | (so_np[..., 53] > np.float32(1e-4))
                    )
                v_melee = cqb_on & (~vault_block) & (~gun_lock) & (so_np[..., 14] <= thresh * inv_w_cd)
                can_switch_target = (
                    ((~is_pistol) & (so_np[..., 53] > np.float32(1e-4)))
                    | ((is_pistol | is_knife) & (so_np[..., 52] > np.float32(1e-4)))
                )
                v_switch = cqb_on & (~vault_block) & (~draw_block) & (~gun_lock) & can_switch_target
                out[..., 5] = v_melee
                out[..., 6] = v_switch
        if n_st >= NUM_STANCE_ACTS_DYN:
            if dyn_on and has_dyn:
                out[..., 7] = (
                    (so_np[..., 8] > np.float32(0.5))
                    & (so_np[..., 37] <= np.float32(0.5))
                    & (so_np[..., _SO_EVADE_TICKS] <= np.float32(0.0))
                    & (so_np[..., _SO_EVADE_CD] <= thresh * np.float32(1.0 / 32.0))
                    & (so_np[..., 7] >= np.float32(_DYN_EVADE_STAMINA))
                )
            else:
                out[..., 7] = False
        if n_st == NUM_STANCE_ACTS_HE:
            if he_on and so_np.shape[-1] > SO_HE_CHARGES:
                out[..., ACT_HE] = (
                    (so_np[..., SO_HE_CHARGES] >= np.float32(0.25))
                    & (so_np[..., 15] <= thresh * np.float32(0.1))
                    & (~gun_lock)
                )
            else:
                out[..., ACT_HE] = False
        return torch.from_numpy(out)

    so = self_obs if self_obs.dtype == torch.float32 else self_obs.float()
    lead = so.shape[:-1]
    if rule_card is None:
        delay = so.new_zeros(lead)
    else:
        rc_7 = rule_card[..., 7]
        if rc_7.dtype != torch.float32 or rc_7.device != so.device:
            rc_7 = rc_7.to(device=so.device, dtype=torch.float32)
        if len(lead) == 0:
            rc_b = rc_7.reshape(())
        elif (
            rc_7.ndim == len(lead) - 1
            and rc_7.shape == lead[:-1]
            and (len(lead) < 2 or rc_7.shape != lead[1:])
        ):
            rc_b = rc_7.unsqueeze(-1).expand(lead)
        else:
            rc_b = torch.broadcast_to(rc_7, lead)
        delay = torch.round(rc_b * 3.0).clamp(0.0, 3.0)

    inv_w_cd = so[..., 43] * (1.0 / 10.0) + so[..., 44] * (1.0 / 3.0) + so[..., 45] * (1.0 / 9.0)
    inv_w_rel = so[..., 43] * (1.0 / 36.0) + so[..., 44] * (1.0 / 40.0) + so[..., 45] * (1.0 / 34.0)
    thresh = 1.5 + delay
    has_cqb = so.shape[-1] >= 55
    if has_cqb:
        is_pistol_t = so[..., 50] > 0.5
        is_knife_t = so[..., 51] > 0.5
        inv_w_cd = torch.where(is_pistol_t, 1.0 / 5.0, torch.where(is_knife_t, 1.0 / 9.0, inv_w_cd))
        inv_w_rel = torch.where(is_pistol_t, 1.0 / 24.0, torch.where(is_knife_t, 0.0, inv_w_rel))
        ammo_block_t = (~is_knife_t) & (so[..., 32] <= 1e-4) & (so[..., 33] <= 1e-4)
        draw_block_t = so[..., 54] > thresh * (1.0 / 8.0)
    else:
        ammo_block_t = (so[..., 32] <= 1e-4) & (so[..., 33] <= 1e-4)
        draw_block_t = False

    v_walk = torch.ones(lead, dtype=torch.bool, device=so.device)
    v_sprint = (delay > 0.5) | ((so[..., 7] > 0.05) & (so[..., 37] <= 0.5))
    vault_block_t = (delay < 0.5) & (so[..., 37] > 0.5)
    has_dyn = so.shape[-1] > _SO_GUN_READY
    if has_dyn:
        gun_lock_t = (so[..., _SO_EVADE_TICKS] > 0.0) | (so[..., _SO_GUN_READY] > thresh * (1.0 / 8.0))
    else:
        gun_lock_t = torch.zeros(lead, dtype=torch.bool, device=so.device)
    fire_blocked = (
        (so[..., 14] > thresh * inv_w_cd)
        | (so[..., 33] > thresh * inv_w_rel)
        | ammo_block_t
        | draw_block_t
        | vault_block_t
        | gun_lock_t
    )
    v_fire = ~fire_blocked
    v_util = (so[..., 13] >= 0.25) & (so[..., 15] <= thresh * 0.1) & (~gun_lock_t)
    v_ping = so[..., 16] <= thresh * 0.05
    if n_st == NUM_STANCE_ACTS:
        return torch.stack([v_walk, v_sprint, v_fire, v_util, v_ping], dim=-1)
    if ammo_cqb is False or not has_cqb:
        v_melee = torch.zeros(lead, dtype=torch.bool, device=so.device)
        v_switch = torch.zeros(lead, dtype=torch.bool, device=so.device)
    else:
        if ammo_cqb is True:
            cqb_on_t = torch.ones(lead, dtype=torch.bool, device=so.device)
        else:
            cqb_on_t = is_pistol_t | is_knife_t | (so[..., 52] > 1e-4) | (so[..., 53] > 1e-4)
        v_melee = cqb_on_t & (~vault_block_t) & (~gun_lock_t) & (so[..., 14] <= thresh * inv_w_cd)
        can_switch_target_t = (
            ((~is_pistol_t) & (so[..., 53] > 1e-4))
            | ((is_pistol_t | is_knife_t) & (so[..., 52] > 1e-4))
        )
        v_switch = cqb_on_t & (~vault_block_t) & (~draw_block_t) & (~gun_lock_t) & can_switch_target_t
    if n_st == NUM_STANCE_ACTS_CQB:
        return torch.stack([v_walk, v_sprint, v_fire, v_util, v_ping, v_melee, v_switch], dim=-1)
    if dyn_on and has_dyn:
        v_evade = (
            (so[..., 8] > 0.5)
            & (so[..., 37] <= 0.5)
            & (so[..., _SO_EVADE_TICKS] <= 0.0)
            & (so[..., _SO_EVADE_CD] <= thresh * (1.0 / 32.0))
            & (so[..., 7] >= _DYN_EVADE_STAMINA)
        )
    else:
        v_evade = torch.zeros(lead, dtype=torch.bool, device=so.device)
    if n_st == NUM_STANCE_ACTS_DYN:
        return torch.stack([v_walk, v_sprint, v_fire, v_util, v_ping, v_melee, v_switch, v_evade], dim=-1)
    if he_on and so.shape[-1] > SO_HE_CHARGES:
        v_he = (so[..., SO_HE_CHARGES] >= 0.25) & (so[..., 15] <= thresh * 0.1) & (~gun_lock_t)
    else:
        v_he = torch.zeros(lead, dtype=torch.bool, device=so.device)
    return torch.stack([v_walk, v_sprint, v_fire, v_util, v_ping, v_melee, v_switch, v_evade, v_he], dim=-1)


def apply_stance_mask(
    stance_logits: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mask invalid stance logits with ``STANCE_MASK_FILL`` (fp16/bf16/fp32-safe finite value)."""
    if mask is None:
        return stance_logits
    return stance_logits.masked_fill(~mask.bool(), STANCE_MASK_FILL)


def apply_move_mask(
    move_logits: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mask invalid egocentric move_dir logits with ``STANCE_MASK_FILL`` (fp16/bf16/fp32-safe finite value)."""
    if mask is None:
        return move_logits
    return move_logits.masked_fill(~mask.bool(), STANCE_MASK_FILL)


def compute_move_mask(
    nav_obs: torch.Tensor,
    rule_card: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact boolean validity mask ``(*, 9)`` for egocentric ``move_dir`` ``[IDLE, dir_0..dir_7]``.

    ``IDLE`` (index 0) is unconditionally valid so cover-hold / counter-strafe is always allowed.
    Directions ``1..8`` are valid when ``action_delay_ticks > 0`` (lag mutator safety), swept
    clearance ``nav_obs[..., :8] >= 0.015`` (``0.12m``, keeping vaulting ``[0.015, 0.056]``
    unmasked), or the direction faces an intact breakable door (``|nav_obs[..., 8:16] - 0.5| < 0.2``)
    so agents flush against a closed door can still command forward ``move_dir`` + ``SPRINT`` to
    kick-breach (``sim/core_step.inc:1442``).
    """
    thresh_clr = float(np.float32(0.015))
    if (
        nav_obs.device.type == "cpu"
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and (rule_card is None or rule_card.device.type == "cpu")
    ):
        nav_np = nav_obs.numpy() if nav_obs.dtype == torch.float32 else nav_obs.float().numpy()
        lead = nav_np.shape[:-1]
        if rule_card is None:
            delay = np.zeros(lead, dtype=np.float32)
        else:
            rc_np = rule_card.numpy() if rule_card.dtype == torch.float32 else rule_card.float().numpy()
            rc_7 = rc_np[..., 7]
            if len(lead) == 0:
                rc_b = rc_7.reshape(())
            elif (
                rc_7.ndim == len(lead) - 1
                and rc_7.shape == lead[:-1]
                and (len(lead) < 2 or rc_7.shape != lead[1:])
            ):
                rc_b = np.broadcast_to(rc_7[..., np.newaxis], lead)
            else:
                rc_b = np.broadcast_to(rc_7, lead)
            delay = np.clip(np.rint(rc_b * np.float32(3.0)), np.float32(0.0), np.float32(3.0))

        is_door = np.abs(nav_np[..., 8:16] - np.float32(0.5)) < np.float32(0.2)
        out = np.empty(lead + (NUM_MOVE_DIRS,), dtype=np.bool_)
        out[..., 0] = True
        out[..., 1:9] = (
            (delay[..., np.newaxis] > np.float32(0.5))
            | (nav_np[..., :8] >= np.float32(0.015))
            | is_door
        )
        return torch.from_numpy(out)

    nav = nav_obs if nav_obs.dtype == torch.float32 else nav_obs.float()
    lead = nav.shape[:-1]
    if rule_card is None:
        delay = nav.new_zeros(lead)
    else:
        rc_7 = rule_card[..., 7]
        if rc_7.dtype != torch.float32 or rc_7.device != nav.device:
            rc_7 = rc_7.to(device=nav.device, dtype=torch.float32)
        if len(lead) == 0:
            rc_b = rc_7.reshape(())
        elif (
            rc_7.ndim == len(lead) - 1
            and rc_7.shape == lead[:-1]
            and (len(lead) < 2 or rc_7.shape != lead[1:])
        ):
            rc_b = rc_7.unsqueeze(-1).expand(lead)
        else:
            rc_b = torch.broadcast_to(rc_7, lead)
        delay = torch.round(rc_b * 3.0).clamp(0.0, 3.0)

    v_idle = torch.ones((*lead, 1), dtype=torch.bool, device=nav.device)
    is_door = (nav[..., 8:16] - 0.5).abs() < 0.2
    v_dirs = (delay.unsqueeze(-1) > 0.5) | (nav[..., :8] >= thresh_clr) | is_door
    return torch.cat([v_idle, v_dirs], dim=-1)


_AIM_DELTAS_RAD_NP = np.deg2rad(np.asarray(AIM_DELTAS_DEG, dtype=np.float32)).astype(np.float32)
_AIM_DELTAS_FINE_RAD_NP = np.deg2rad(np.asarray(AIM_DELTAS_FINE_DEG, dtype=np.float32)).astype(np.float32)
_AIM_DELTAS_RAD_T = torch.from_numpy(_AIM_DELTAS_RAD_NP.copy())
_AIM_DELTAS_FINE_RAD_T = torch.from_numpy(_AIM_DELTAS_FINE_RAD_NP.copy())
_AIM_CAP_15_RAD = float(math.radians(15.0))
_AIM_CAP_5_RAD = float(math.radians(5.0))
_SUPPRESS_TURN_THRESH = 0.50
_INV_45_DEG_RAD = float(4.0 / math.pi)
_INV_PI = float(1.0 / math.pi)
_NAV_DIR_OFFSETS_T = torch.arange(8, dtype=torch.float32)
_NAV_DIR_OFFSETS_NP = np.arange(8, dtype=np.float32)


def compute_effective_aim_delta_rad(
    aim_idx: torch.Tensor,
    self_obs: torch.Tensor | None = None,
    *,
    num_aim_deltas: int = NUM_AIM_DELTAS,
    realism_rules: bool | None = None,
    dynamic_movement: bool | None = None,
    aim_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute pre-move post-clamp effective ``d_aim_rad`` matching ``sim/core_step.inc:1277-1295``.

    Applies the ``self_obs``-observable turn clamps:
      * heavy suppression (``so[SO_SUPPRESSION] >= 0.50``) -> ``+-15 deg`` when ``realism_rules``
        (default ``True`` when ``None``) or ``dynamic_movement`` is active;
      * prone (``so[SO_POSTURE] >= 0.75``) -> ``+-15 deg`` when ``dynamic_movement`` is active
        (note: C checks ``low_lock`` unconditionally at ``core_step.inc:1286``, while ``so[60]``
        is zeroed when ``TS_RULE_DYNAMIC_MOVEMENT`` is off at ``core_obs.inc:74``);
      * active evade maneuver (``so[SO_EVADE_TICKS] > 0``) -> ``+-15 deg`` for shield-rush/vault
        else ``+-5 deg`` when ``dynamic_movement`` is active.

    Pre-move caveats where ``d_aim_eff`` can differ from realized C99 turn:
      * forward-sprint clamping (``want_forward_sprint`` in ``core_step.inc:1277``) depends on
        ``move_dir`` and ``stance_act``, which are not sampled yet under ``Aim -> Move`` ordering;
      * suppression decays at ``core_step.inc:1062-1076`` before the clamp is checked;
      * posture requests issued on the current tick apply at ``core_step.inc:1251-1254`` (and
        transient ``posture_shift_ticks`` / ``request==PRONE`` is not exposed in ``self_obs``);
      * the action-delay queue (``core_step.inc:1242-1249``) can execute a queued prior action;
      * without ``RULE_FINE_AIM``, C maps fine-aim bin indices outside ``0..6`` to zero.
    Pure tensor ops (zero host syncs, compile-safe).
    """
    dev = aim_idx.device
    if aim_table is not None:
        tbl = aim_table.to(device=dev, dtype=torch.float32)
    else:
        base_tbl = _AIM_DELTAS_FINE_RAD_T if int(num_aim_deltas) >= NUM_AIM_DELTAS_FINE else _AIM_DELTAS_RAD_T
        tbl = base_tbl.to(device=dev, dtype=torch.float32)
    idx_l = (aim_idx if aim_idx.dtype == torch.long else aim_idx.long()).clamp(0, tbl.shape[0] - 1)
    d_aim = tbl[idx_l]
    if self_obs is None:
        return d_aim

    realism_on = True if realism_rules is None else bool(realism_rules)
    dyn_on = bool(dynamic_movement) if dynamic_movement is not None else False
    so_f = self_obs if self_obs.dtype == torch.float32 else self_obs.float()
    if so_f.device != dev:
        so_f = so_f.to(device=dev)
    so_dim = int(so_f.shape[-1])

    if (realism_on or dyn_on) and so_dim > SO_SUPPRESSION:
        sup_on = so_f[..., SO_SUPPRESSION] >= _SUPPRESS_TURN_THRESH
        d_aim = torch.where(sup_on, d_aim.clamp(-_AIM_CAP_15_RAD, _AIM_CAP_15_RAD), d_aim)
    if dyn_on and so_dim > SO_POSTURE:
        prone_on = so_f[..., SO_POSTURE] >= 0.75
        d_aim = torch.where(prone_on, d_aim.clamp(-_AIM_CAP_15_RAD, _AIM_CAP_15_RAD), d_aim)
    if dyn_on and so_dim > SO_EVADE_KIND:
        evade_on = so_f[..., SO_EVADE_TICKS] > 0.0
        evade_k = torch.round(so_f[..., SO_EVADE_KIND] * 6.0)
        wide_evade = (evade_k == float(EVADE_SHIELD_RUSH)) | (evade_k == float(EVADE_VAULT))
        ev_cap = torch.where(wide_evade, _AIM_CAP_15_RAD, _AIM_CAP_5_RAD)
        d_aim = torch.where(evade_on, d_aim.clamp(-ev_cap, ev_cap), d_aim)
    return d_aim


def rotate_nav_obs_for_aim_delta(
    nav_obs: torch.Tensor,
    d_aim_rad: torch.Tensor,
    *,
    dir_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate ego-frame ``nav_obs`` slots into the post-turn frame ``aim' = aim + d_aim_rad``.

    Matches ``sim/core_slam.inc:355-402``:
      * ``nav[..., 0:8]`` clearances: circular linear interpolation at ``u = (k + d / 45 deg) mod 8``.
      * ``nav[..., 8:16]`` discrete tile flags (``0.0`` empty/wall, ``0.5`` door, ``1.0`` low cover):
        circular **nearest-neighbor** so interpolating ``0.0`` and ``1.0`` never hallucinates a door.
      * ``nav[..., 19:21]`` and ``nav[..., 24:26]`` ego-frame BFS gradients: exact 2D rotation by
        ``-d_aim_rad``.
      * Scalar distances (``16``, ``21``), world-frame gradients (``17:19``, ``22:24``), and posture/K6
        slots (``26:``) stay strictly untouched. Never mutates ``nav_obs``.
    """
    if int(nav_obs.shape[-1]) < 26:
        raise ValueError(f"rotate_nav_obs_for_aim_delta requires nav_obs dim >= 26, got {nav_obs.shape[-1]}")
    orig_dtype = nav_obs.dtype
    nav_f = nav_obs if orig_dtype == torch.float32 else nav_obs.float()
    d = d_aim_rad.to(device=nav_f.device, dtype=torch.float32)
    while d.ndim < nav_f.ndim - 1:
        d = d.unsqueeze(0)
    d = torch.broadcast_to(d, nav_f.shape[:-1])

    offs = (
        dir_offsets.to(device=nav_f.device, dtype=torch.float32)
        if dir_offsets is not None
        else _NAV_DIR_OFFSETS_T.to(device=nav_f.device, dtype=torch.float32)
    )
    u = torch.remainder(offs + d.unsqueeze(-1) * _INV_45_DEG_RAD, 8.0)
    i0 = torch.floor(u).long() % 8
    i1 = (i0 + 1) % 8
    w = u - torch.floor(u)

    clr = nav_f[..., :8]
    clr_rot = (1.0 - w) * clr.gather(-1, i0) + w * clr.gather(-1, i1)

    tflags = nav_f[..., 8:16]
    i_nn = torch.floor(u + 0.5).long() % 8
    tflags_rot = tflags.gather(-1, i_nn)

    cd = torch.cos(d)
    sd = torch.sin(d)
    ga_x, ga_y = nav_f[..., 19], nav_f[..., 20]
    ga_xr = ga_x * cd + ga_y * sd
    ga_yr = -ga_x * sd + ga_y * cd
    gb_x, gb_y = nav_f[..., 24], nav_f[..., 25]
    gb_xr = gb_x * cd + gb_y * sd
    gb_yr = -gb_x * sd + gb_y * cd

    parts = [
        clr_rot,
        tflags_rot,
        nav_f[..., 16:19],
        ga_xr.unsqueeze(-1),
        ga_yr.unsqueeze(-1),
        nav_f[..., 21:24],
        gb_xr.unsqueeze(-1),
        gb_yr.unsqueeze(-1),
    ]
    if int(nav_f.shape[-1]) > 26:
        parts.append(nav_f[..., 26:])
    out = torch.cat(parts, dim=-1)
    return out if out.dtype == orig_dtype else out.to(dtype=orig_dtype)


def default_silent_callout_mask(
    lead_shape: Sequence[int],
    *,
    num_callout_acts: int = NUM_CALLOUT_ACTS,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return all-silent bool callout mask ``(*lead_shape, num_callout_acts)`` with index 0 True."""
    mask = torch.zeros((*lead_shape, int(num_callout_acts)), dtype=torch.bool, device=device)
    mask[..., 0] = True
    return mask


def _resolve_callout_mask(
    callout_logits: torch.Tensor,
    callout_mask: torch.Tensor | None,
    self_obs: torch.Tensor | None,
) -> torch.Tensor:
    """Resolve effective callout validity mask ``(..., C)`` bool with index 0 (SILENT) always valid.

    - If ``callout_mask`` is supplied (e.g. from ``sim`` ``out_callout_mask``), uses it with slot 0 forced valid.
    - Otherwise, inspects ``self_obs[..., 66]`` (``TS_RULE_TEAM_COMMS`` flag): where comms are off
      (or ``self_obs`` lacks slot 66), restricts to silent-only so non-silent callouts stay masked out
      and contribute exact zero log-prob/entropy; where comms are on, allows all callout slots.
    """
    lead = callout_logits.shape[:-1]
    n_c = int(callout_logits.shape[-1])
    if callout_mask is not None:
        m = callout_mask.to(device=callout_logits.device, dtype=torch.bool)
        if m.shape[-1] < n_c:
            m = F.pad(m, (0, n_c - m.shape[-1]), value=False)
        elif m.shape[-1] > n_c:
            m = m[..., :n_c]
        if m.shape[:-1] != lead:
            m = m.reshape(*lead, n_c)
        sil = torch.ones((*lead, 1), dtype=torch.bool, device=callout_logits.device)
        return torch.cat([sil, m[..., 1:]], dim=-1)
    if self_obs is not None and int(self_obs.shape[-1]) > 66:
        if (
            self_obs.device.type == "cpu"
            and callout_logits.device.type == "cpu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and self_obs.ndim == 2
            and len(lead) == 1
            and lead[0] == self_obs.shape[0]
        ):
            out = torch.empty((*lead, n_c), dtype=torch.bool)
            out[:, 0] = True
            if n_c > 1:
                out[:, 1:] = (self_obs[:, 66] > 0.5).unsqueeze(-1)
            return out
        comms_on = (self_obs[..., 66] > 0.5).to(device=callout_logits.device)
        if comms_on.shape != lead:
            comms_on = comms_on.reshape(lead)
        sil = torch.ones((*lead, 1), dtype=torch.bool, device=callout_logits.device)
        rest = comms_on.unsqueeze(-1).expand(*lead, max(n_c - 1, 0))
        return torch.cat([sil, rest], dim=-1)
    return default_silent_callout_mask(lead, num_callout_acts=n_c, device=callout_logits.device)


def _apply_resolved_callout_mask(
    callout_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Apply an already-resolved boolean callout validity mask with NaN-safe finite fill."""
    return callout_logits.masked_fill(~mask, CALLOUT_MASK_FILL)


def apply_callout_mask(
    callout_logits: torch.Tensor,
    callout_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Apply callout validity mask with NaN-safe finite fill (index 0 SILENT always valid)."""
    if callout_mask is None:
        return callout_logits
    m = _resolve_callout_mask(callout_logits, callout_mask, None)
    return callout_logits.masked_fill(~m, CALLOUT_MASK_FILL)


def compute_callout_ppo_terms(
    callout_logits: torch.Tensor,
    callout_act: torch.Tensor,
    callout_mask: torch.Tensor | None,
    self_obs: torch.Tensor,
    alive_mask: torch.Tensor,
    *,
    ent_scale: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute PPO callout log-prob, scaled entropy (default 0.1x), and raw entropy.

    Masks out callout log-prob and entropy wherever ``self_obs[..., 66] <= 0.5`` (comms off)
    or ``alive_mask`` is False (dead agent), ensuring zero gradient when comms are inactive.
    """
    cm = _resolve_callout_mask(callout_logits, callout_mask, self_obs)
    if int(self_obs.shape[-1]) > 66:
        comms_on = (self_obs[..., 66] > 0.5).to(device=callout_logits.device)
        if comms_on.shape != callout_logits.shape[:-1]:
            comms_on = comms_on.reshape(callout_logits.shape[:-1])
        sil = torch.ones((*callout_logits.shape[:-1], 1), dtype=torch.bool, device=callout_logits.device)
        cm = torch.cat([sil, cm[..., 1:] & comms_on.unsqueeze(-1)], dim=-1)
    else:
        comms_on = torch.zeros(callout_logits.shape[:-1], dtype=torch.bool, device=callout_logits.device)
    active = comms_on & alive_mask.to(device=callout_logits.device, dtype=torch.bool)
    active_f = active.to(dtype=torch.float32)
    masked_logits = apply_callout_mask(callout_logits.float(), cm)
    lp_all = F.log_softmax(masked_logits, dim=-1)
    p_all = lp_all.exp()
    lp_c = lp_all.gather(-1, callout_act.long().unsqueeze(-1)).squeeze(-1) * active_f
    ent_raw = (-torch.where(cm, p_all * lp_all, torch.zeros_like(p_all)).sum(dim=-1)).clamp_min(0.0) * active_f
    return lp_c, ent_raw * float(ent_scale), ent_raw


def compute_reload_ppo_terms(
    reload_logits: torch.Tensor,
    reload_act: torch.Tensor,
    reload_mask: torch.Tensor | None,
    alive_mask: torch.Tensor,
    *,
    ent_scale: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute PPO 3-way reload log-prob, scaled entropy, and raw entropy.

    Masks out illegal bin 2 (``RELOAD``) wherever ``reload_mask`` is False, zeroes entropy bonus
    on pre-step ``reload_mask == False`` ticks (almost always a pure no-op between ``HOLD`` and
    ``AUTO``; rare 1-tick exceptions exist when ``gun_ready_cd == 1`` / ``draw_cd == 1`` expires
    in-step or under ``action_delay_ticks > 0``), and zeroes log-prob,
    entropy, and gradients on dead agents (``alive_mask == False``).
    """
    alive_f = alive_mask.to(device=reload_logits.device, dtype=torch.bool).to(dtype=torch.float32)
    lp_r, ent_raw = TactiSwarmAgent.reload_log_prob_and_entropy(
        reload_logits, reload_act, reload_mask=reload_mask
    )
    lp_r = lp_r * alive_f
    if reload_mask is not None:
        rm_f = reload_mask.to(device=reload_logits.device, dtype=torch.bool).reshape(
            reload_logits.shape[:-1]
        ).to(dtype=torch.float32)
        ent_raw = ent_raw * alive_f * rm_f
    else:
        ent_raw = ent_raw * alive_f
    return lp_r, ent_raw * float(ent_scale), ent_raw


def compute_call_listener_loss(
    agent: TactiSwarmAgent,
    feat: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    self_obs: torch.Tensor,
    alive_mask: torch.Tensor,
) -> torch.Tensor:
    """Training-only auxiliary listener loss predicting active received call kinds from ``feat``."""
    logits = agent.predict_call_listener_logits(feat)
    if logits is None or int(self_obs.shape[-1]) <= 66:
        return feat.new_zeros((), dtype=torch.float32)
    n_c = int(logits.shape[-1])
    if n_c <= 1:
        return feat.new_zeros((), dtype=torch.float32)
    lead = logits.shape[:-1]
    comms_on = (self_obs[..., 66] > 0.5).to(device=logits.device)
    if comms_on.shape != lead:
        comms_on = comms_on.reshape(lead)
    valid = comms_on & alive_mask.to(device=logits.device, dtype=torch.bool)
    valid_f = valid.to(dtype=torch.float32)
    is_call = (
        token_mask.bool()
        & (tokens[..., 5] > 0.5)
        & (tokens[..., 11] > 0.25)
        & (tokens[..., 11] < 0.75)
    )
    scale = float(max(1, n_c - 1))
    # Map non-call tokens strictly to index 0 (excluded from BCE) so non-call f12 values
    # (e.g. ENEMY_MEM HP or ENEMY_VIS vx) never overwrite positive call labels in scatter_.
    raw_kind_idx = (tokens[..., 12] * scale).round().clamp(0.0, scale).long()
    kind_idx = torch.where(is_call, raw_kind_idx, torch.zeros_like(raw_kind_idx))
    tgt = torch.zeros((*lead, n_c), device=logits.device, dtype=torch.float32)
    tgt.scatter_(-1, kind_idx, is_call.to(dtype=torch.float32))
    # Predict received callout kinds 1..19 (exclude SILENT index 0)
    bce = F.binary_cross_entropy_with_logits(
        logits.float()[..., 1:], tgt[..., 1:], reduction="none"
    ).mean(dim=-1)
    denom = valid_f.sum().clamp_min(1.0)
    return (bce * valid_f).sum() / denom


def masked_categorical_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute NaN-safe fp32 categorical entropy over valid actions."""
    l = logits.float()
    if mask is not None:
        m = mask.bool()
        l = l.masked_fill(~m, STANCE_MASK_FILL)
    lp = F.log_softmax(l, dim=-1)
    p = lp.exp()
    if mask is not None:
        term = torch.where(m, p * lp, torch.zeros_like(p))
    else:
        term = p * lp
    return (-term.sum(dim=-1)).clamp_min(0.0)


def masked_categorical_kl(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute NaN-safe fp32 forward KL ``KL(p || q)`` restricted to valid actions."""
    lp_in = p_logits.float()
    lq_in = q_logits.float()
    if mask is not None:
        m = mask.bool()
        lp_in = lp_in.masked_fill(~m, STANCE_MASK_FILL)
        lq_in = lq_in.masked_fill(~m, STANCE_MASK_FILL)
    lp = F.log_softmax(lp_in, dim=-1)
    lq = F.log_softmax(lq_in, dim=-1)
    p = lp.exp()
    if mask is not None:
        term = torch.where(m, p * (lp - lq), torch.zeros_like(p))
    else:
        term = p * (lp - lq)
    return term.sum(dim=-1).clamp_min(0.0)


def sigreg_loss(
    z: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    num_slices: int = 64,
    num_knots: int = 17,
    t_max: float = 5.0,
) -> torch.Tensor:
    """Sliced Isotropic Gaussian Regularization (Epps-Pulley characteristic-function test).

    Matches footsies-jepa's SIGReg anti-collapse loss: pushes random 1D projections of
    the latent distribution toward N(0, 1) without EMA target encoders or negative pairs.
    Always computed in fp32 so bf16/fp16 AMP never loses precision in cos/sin/mean.
    """
    bsz, dim = z.shape
    if bsz < 4:
        return z.new_zeros((), dtype=torch.float32)

    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z_f = z.float()
        directions = torch.randn(dim, num_slices, device=z.device, dtype=torch.float32)
        directions = F.normalize(directions, dim=0)

        t = torch.linspace(0.0, t_max, num_knots, device=z.device, dtype=torch.float32)
        dt = t_max / max(num_knots - 1, 1)
        idx_k = torch.arange(num_knots, device=z.device)
        is_end = (idx_k == 0) | (idx_k == num_knots - 1)
        weights = torch.where(
            is_end,
            torch.full((num_knots,), dt, device=z.device, dtype=torch.float32),
            torch.full((num_knots,), 2.0 * dt, device=z.device, dtype=torch.float32),
        )
        gauss = torch.exp(-0.5 * t * t)

        if valid_mask is not None:
            w = valid_mask.reshape(-1).to(device=z.device, dtype=torch.float32)
            use_mask = w.sum() >= 4.0
            eff_w = torch.where(use_mask, w, torch.ones_like(w))
            z_safe = torch.where(eff_w.unsqueeze(-1) > 0.5, z_f, torch.zeros_like(z_f))
            w_norm = eff_w / eff_w.sum().clamp_min(1.0)
            proj = z_safe @ directions  # (B, M)
            angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
            ecf_real = (torch.cos(angles) * w_norm[:, None, None]).sum(dim=0)
            ecf_imag = (torch.sin(angles) * w_norm[:, None, None]).sum(dim=0)
        else:
            proj = z_f @ directions  # (B, M)
            angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
            ecf_real = torch.cos(angles).mean(dim=0)
            ecf_imag = torch.sin(angles).mean(dim=0)

        diff_sq = (ecf_real - gauss.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
        ep = (diff_sq * (gauss * weights).unsqueeze(0)).sum(dim=-1)
        return ep.mean()


def tc_sigreg_loss(
    z_seq: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    num_slices: int = 64,
    num_knots: int = 17,
    t_max: float = 5.0,
    mean_reg_weight: float = 0.1,
    max_samples: int = 2048,
) -> torch.Tensor:
    """Temporally Centered SIGReg (TC-LeWM): centers per-trajectory means before SIGReg
    so persistent map/mutator regimes are preserved instead of collapsed."""
    if z_seq.ndim != 3 or z_seq.shape[0] < 2:
        z_flat = z_seq.reshape(-1, z_seq.shape[-1])
        m_flat = valid_mask.reshape(-1) if valid_mask is not None else None
        if z_flat.shape[0] > max_samples:
            idx = torch.randperm(z_flat.shape[0], device=z_flat.device)[:max_samples]
            z_flat = z_flat[idx]
            if m_flat is not None:
                m_flat = m_flat[idx]
        return sigreg_loss(
            z_flat,
            valid_mask=m_flat,
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
        )

    z_f = z_seq.float()
    if valid_mask is not None:
        m_bool = valid_mask.to(device=z_seq.device, dtype=torch.bool)
        m_f = m_bool.to(torch.float32).unsqueeze(-1)  # (T, B, 1)
        z_masked = torch.where(m_bool.unsqueeze(-1), z_f, torch.zeros_like(z_f))
        denom = m_f.sum(dim=0, keepdim=True).clamp_min(1.0)
        z_bar = z_masked.sum(dim=0, keepdim=True) / denom
        z_res_all = (z_masked - z_bar).reshape(-1, z_seq.shape[-1])
        m_flat = m_bool.reshape(-1)
        has_any = (m_f.sum(dim=0) > 0.0).to(torch.float32)
        loss_mean = (z_bar.squeeze(0).pow(2).mean(dim=-1, keepdim=True) * has_any).sum() / has_any.sum().clamp_min(1.0)
    else:
        z_bar = z_f.mean(dim=0, keepdim=True)  # (1, B, D)
        z_res_all = (z_f - z_bar).reshape(-1, z_seq.shape[-1])
        m_flat = None
        loss_mean = z_bar.pow(2).mean()

    if z_res_all.shape[0] > max_samples:
        idx = torch.randperm(z_res_all.shape[0], device=z_res_all.device)[:max_samples]
        z_res_all = z_res_all[idx]
        if m_flat is not None:
            m_flat = m_flat[idx]
    loss_res = sigreg_loss(
        z_res_all,
        valid_mask=m_flat,
        num_slices=num_slices,
        num_knots=num_knots,
        t_max=t_max,
    )
    return (1.0 - mean_reg_weight) * loss_res + mean_reg_weight * loss_mean


def encode_factored_action(
    move_dir: torch.Tensor,
    aim_delta: torch.Tensor,
    stance_act: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    *,
    num_aim_deltas: int = NUM_AIM_DELTAS_FINE,
) -> torch.Tensor:
    """Encode factored discrete actions into a 21-dim concatenated action vector.

    When ``num_aim_deltas == NUM_AIM_DELTAS`` (7), uses legacy 7-bin one-hot encoding.
    Otherwise (11-bin fine aim), embeds ``aim_delta`` via the ``(11, 7)`` barycentric table so
    ``prev_act`` and JEPA dynamics keep fixed 21-D width and preserve exact angle expectation.
    """
    oh_m = F.one_hot(move_dir.long().clamp(0, NUM_MOVE_DIRS - 1), NUM_MOVE_DIRS).to(dtype)
    if int(num_aim_deltas) == NUM_AIM_DELTAS:
        oh_a = F.one_hot(aim_delta.long().clamp(0, NUM_AIM_DELTAS - 1), NUM_AIM_DELTAS).to(dtype)
    else:
        oh_a = F.embedding(
            aim_delta.long().clamp(0, NUM_AIM_DELTAS_FINE - 1),
            _get_aim_bary_table(aim_delta.device, dtype),
        )
    s_l = stance_act.long()
    # RFC #188 / #1561: EVADE (7) folds onto SPRINT (1); HE (8) folds onto UTILITY (3), matching _STANCE_OH_NP.
    s_l = torch.where(s_l == NUM_STANCE_ACTS_DYN - 1, torch.ones_like(s_l), s_l)
    s_l = torch.where(s_l == ACT_HE, torch.full_like(s_l, 3), s_l)
    s_legacy = (s_l >= 0) & (s_l < NUM_STANCE_ACTS)
    oh_s = (
        F.one_hot(s_l.clamp(0, NUM_STANCE_ACTS - 1), NUM_STANCE_ACTS).to(dtype)
        * s_legacy.unsqueeze(-1).to(dtype)
    )
    return torch.cat([oh_m, oh_a, oh_s], dim=-1)


@dataclass
class AgentState:
    """Recurrent state carried per active agent across simulation ticks."""

    h_phys: torch.Tensor      # (B, phys_dim)
    h_social: torch.Tensor    # (B, team_dim + opp_dim)
    prev_h: torch.Tensor      # (B, d_model)
    prev_act: torch.Tensor    # (B, ACTION_OH_DIM)
    has_prev: torch.Tensor    # (B,) bool
    # Phase 4 Slices 4.2 & 4.3a optional macro state (None when disabled)
    h_macro: torch.Tensor | None = None           # (B, macro_dim)
    macro_option: torch.Tensor | None = None      # (B,) long in 0..7
    macro_timer: torch.Tensor | None = None       # (B,) long
    macro_prev_armed: torch.Tensor | None = None  # (B,) long in {0, 1, 2}
    macro_prev_alive: torch.Tensor | None = None  # (B,) long
    # Slice CT-4 optional staggered visual latch state (None when pixel stem disabled)
    latched_vis_tokens: torch.Tensor | None = None  # (B, K_vis, d_model)
    latched_vis_valid: torch.Tensor | None = None   # (B,) bool
    vis_tick: torch.Tensor | None = None            # (B,) long
    # Phase R4 optional spatial grid memory state (None when disabled)
    h_spatial_mem: torch.Tensor | None = None       # (B, 64, 4) float32
    # Nav loop T9 (#1011 Backlog #4) optional 16x16x5 episodic revisit & realized-slip memory
    h_revisit_mem: torch.Tensor | None = None       # (B, 256, 5) float32
    # Nav loop T33 (#1011) optional persistent max_t(slam_clr) envelope for GridPropPlanner
    h_gp_clr: torch.Tensor | None = None            # (B, 256) float32
    # Nav loop T8/T9 (#1011) optional previous world (x, y) meters for realized Δpos velocity
    prev_xy: torch.Tensor | None = None             # (B, 2) float32

    def reset_where(self, done_mask: torch.Tensor) -> "AgentState":
        """Zero recurrent state for environments/agents where ``done_mask`` is True."""
        m = done_mask.bool()
        keep_f = (~m).to(self.h_phys.dtype).unsqueeze(-1)
        keep_l = (~m).to(torch.long)
        return AgentState(
            h_phys=self.h_phys * keep_f,
            h_social=self.h_social * keep_f,
            prev_h=self.prev_h * keep_f,
            prev_act=self.prev_act * keep_f,
            has_prev=self.has_prev & (~m),
            h_macro=(self.h_macro * (~m).to(self.h_macro.dtype).unsqueeze(-1)) if self.h_macro is not None else None,
            macro_option=(self.macro_option * keep_l) if self.macro_option is not None else None,
            macro_timer=(self.macro_timer * keep_l) if self.macro_timer is not None else None,
            macro_prev_armed=(self.macro_prev_armed * keep_l) if self.macro_prev_armed is not None else None,
            macro_prev_alive=(self.macro_prev_alive * keep_l) if self.macro_prev_alive is not None else None,
            latched_vis_tokens=(
                self.latched_vis_tokens * (~m).to(self.latched_vis_tokens.dtype).view(-1, 1, 1)
                if self.latched_vis_tokens is not None
                else None
            ),
            latched_vis_valid=(self.latched_vis_valid & (~m)) if self.latched_vis_valid is not None else None,
            vis_tick=(self.vis_tick * keep_l) if self.vis_tick is not None else None,
            h_spatial_mem=(
                self.h_spatial_mem * (~m).float().view(-1, 1, 1).to(self.h_spatial_mem.dtype)
                if self.h_spatial_mem is not None
                else None
            ),
            h_revisit_mem=(
                self.h_revisit_mem * (~m).float().view(-1, 1, 1).to(self.h_revisit_mem.dtype)
                if self.h_revisit_mem is not None
                else None
            ),
            h_gp_clr=(
                self.h_gp_clr * (~m).float().view(-1, 1).to(self.h_gp_clr.dtype)
                if self.h_gp_clr is not None
                else None
            ),
            prev_xy=(
                self.prev_xy * (~m).to(self.prev_xy.dtype).unsqueeze(-1)
                if self.prev_xy is not None
                else None
            ),
        )

    def detach(self) -> "AgentState":
        return AgentState(
            h_phys=self.h_phys.detach(),
            h_social=self.h_social.detach(),
            prev_h=self.prev_h.detach(),
            prev_act=self.prev_act.detach(),
            has_prev=self.has_prev.detach(),
            h_macro=self.h_macro.detach() if self.h_macro is not None else None,
            macro_option=self.macro_option.detach() if self.macro_option is not None else None,
            macro_timer=self.macro_timer.detach() if self.macro_timer is not None else None,
            macro_prev_armed=self.macro_prev_armed.detach() if self.macro_prev_armed is not None else None,
            macro_prev_alive=self.macro_prev_alive.detach() if self.macro_prev_alive is not None else None,
            latched_vis_tokens=self.latched_vis_tokens.detach() if self.latched_vis_tokens is not None else None,
            latched_vis_valid=self.latched_vis_valid.detach() if self.latched_vis_valid is not None else None,
            vis_tick=self.vis_tick.detach() if self.vis_tick is not None else None,
            h_spatial_mem=self.h_spatial_mem.detach() if self.h_spatial_mem is not None else None,
            h_revisit_mem=self.h_revisit_mem.detach() if self.h_revisit_mem is not None else None,
            h_gp_clr=self.h_gp_clr.detach() if self.h_gp_clr is not None else None,
            prev_xy=self.prev_xy.detach() if self.prev_xy is not None else None,
        )

    def clone_cpu(self) -> "AgentState":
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

    def tile(self, k: int, device: torch.device | str) -> "AgentState":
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


class MiniJEPAHead(nn.Module):
    """Action-conditioned Mini-JEPA latent predictor (FiLM-modulated by z_phys) + Belief Ghosts."""

    def __init__(
        self,
        d_model: int = 128,
        phys_dim: int = 32,
        opp_dim: int = 24,
        dyn_hidden: int = 160,
        num_ghosts: int = 3,
        strip_dyn: bool = False,
        strip_ghost: bool = False,
        *,
        external_dyn: bool = False,
        clock_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(clock_ratio)) or float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.d_model = d_model
        self.phys_dim = phys_dim
        self.opp_dim = opp_dim
        self.dyn_hidden = dyn_hidden
        self.num_ghosts = num_ghosts
        self.strip_dyn = bool(strip_dyn)
        self.strip_ghost = bool(strip_ghost)
        self.clock_ratio = float(clock_ratio)
        # Non-module tuple reference to (world_core, action_encoder) when backed by WorldCore.
        # Stored in __dict__ (not _modules) so state_dict()/parameters() have zero duplicates
        # while copy.deepcopy() preserves shared identity.
        self._wc_refs: tuple[WorldCore, ActionEncoder] | None = None

        if not self.strip_dyn and not external_dyn:
            self.dyn_fc1: nn.Linear | None = _layer_init(nn.Linear(d_model + ACTION_OH_DIM, dyn_hidden))
            self.dyn_ln1: nn.LayerNorm | None = nn.LayerNorm(dyn_hidden)
            self.dyn_film: FiLMModulator | None = FiLMModulator(phys_dim, dyn_hidden)
            self.dyn_fc2: nn.Linear | None = _layer_init(nn.Linear(dyn_hidden, dyn_hidden))
            self.dyn_ln2: nn.LayerNorm | None = nn.LayerNorm(dyn_hidden)
            self.dyn_out: nn.Linear | None = _layer_init(nn.Linear(dyn_hidden, d_model), std=0.01)
        else:
            self.dyn_fc1 = None
            self.dyn_ln1 = None
            self.dyn_film = None
            self.dyn_fc2 = None
            self.dyn_ln2 = None
            self.dyn_out = None

        # Belief Ghost decoder: (z_opp, h_t) -> top-K (rel_x, rel_y, conf_logit)
        if not self.strip_ghost:
            self.belief_ghost_head: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(d_model + opp_dim, 96)),
                nn.SiLU(),
                _layer_init(nn.Linear(96, num_ghosts * 3), std=0.1),
            )
        else:
            self.belief_ghost_head = None

    def predict_next(
        self,
        z: torch.Tensor,
        act_oh: torch.Tensor,
        z_phys: torch.Tensor | None = None,
        *,
        clock_ratio: float | None = None,
    ) -> torch.Tensor:
        """Predict next latent ``z_hat_{t+1} = z_t + rho_g * delta(z_t, a_t; z_phys)``."""
        if self._wc_refs is not None:
            wc, act_enc = self._wc_refs
            if self.strip_dyn or wc.strip_jepa_dyn or wc.jepa_dyn is None:
                raise RuntimeError("MiniJEPAHead dynamics predictor was export-stripped (strip_dyn=True)")
            if act_oh.shape[-1] == act_enc.in_dim:
                e_act = act_enc(act_oh)
            else:
                e_act = act_oh
            return wc.predict_next(z, e_act, z_phys=z_phys, clock_ratio=clock_ratio)

        if self.strip_dyn or self.dyn_fc1 is None or self.dyn_ln1 is None or self.dyn_film is None or self.dyn_fc2 is None or self.dyn_ln2 is None or self.dyn_out is None:
            raise RuntimeError("MiniJEPAHead dynamics predictor was export-stripped (strip_dyn=True)")
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        h = F.silu(self.dyn_ln1(self.dyn_fc1(torch.cat([z, act_oh], dim=-1))))
        h = self.dyn_film(h, z_phys)
        h = F.silu(self.dyn_ln2(self.dyn_fc2(h)))
        delta = self.dyn_out(h)
        if rho == 1.0:
            return z + delta
        return z + rho * delta

    def predict_belief_ghosts_raw(
        self,
        z_opp: torch.Tensor,
        h_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw ``(..., K, 3)`` tensor ``[dx_raw, dy_raw, conf_logit]``."""
        if self.strip_ghost or self.belief_ghost_head is None:
            return h_t.new_zeros((*h_t.shape[:-1], self.num_ghosts, 3))
        inp = torch.cat([h_t, z_opp], dim=-1)
        out = self.belief_ghost_head(inp)
        return out.view(*inp.shape[:-1], self.num_ghosts, 3)

    def predict_belief_ghosts(
        self,
        z_opp: torch.Tensor,
        h_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return viewer-ready ``(..., K, 3)`` tensor ``[rel_x in [-1,1], rel_y in [-1,1], conf in [0,1]]``."""
        if self.strip_ghost or self.belief_ghost_head is None:
            return h_t.new_zeros((*h_t.shape[:-1], self.num_ghosts, 3))
        raw = self.predict_belief_ghosts_raw(z_opp, h_t)
        rel_xy = torch.tanh(raw[..., :2])
        conf = torch.sigmoid(raw[..., 2:3])
        return torch.cat([rel_xy, conf], dim=-1)


SPATIAL_WM_EGO_HORIZONS: tuple[int, ...] = (1, 2, 4)
SPATIAL_WM_VIS_HORIZONS: tuple[int, ...] = (1, 4, 8)
SPATIAL_WM_AGENT_RADIUS: float = 0.65
SPATIAL_WM_VISION_RANGE: float = float(DEFAULT_VISION_RANGE)


SPATIAL_WM_STATIC_FEAT_DIM: int = 14
SPATIAL_WM_CELL_GEO_DIM: int = 32
STATIC_BP_CHANNELS: int = 16
STATIC_BP_GRID: int = 16
VALID_STATIC_MAP_POOL_MODES: tuple[str, ...] = ("adaptive", "fixed4m")


def _build_adaptive_overlap_weights(
    src_size: int,
    dst_size: int,
    dim_m: torch.Tensor,
) -> torch.Tensor:
    """Exact area-overlap matrix ``(N, dst_size, src_size)`` mapping ``[0, dim_m)`` to ``dst_size`` cells."""
    dev = dim_m.device
    d = dim_m.view(-1, 1, 1).clamp_min(1.0)
    s_idx = torch.arange(src_size, device=dev, dtype=torch.float32).view(1, 1, src_size)
    g_idx = torch.arange(dst_size, device=dev, dtype=torch.float32).view(1, dst_size, 1)
    a = s_idx
    b = torch.minimum(s_idx + 1.0, d)
    dst_cell = d / float(dst_size)
    u = g_idx * dst_cell
    v = u + dst_cell
    overlap = (torch.minimum(v, b) - torch.maximum(u, a)).clamp_min(0.0)
    return overlap * (1.0 / dst_cell)


def compute_static_map_grid_10ch(
    static_tiles: torch.Tensor,
    is_defend: torch.Tensor,
    *,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    grid_size: int = STATIC_MAP_GRID,
    pool_mode: str = "adaptive",
) -> torch.Tensor:
    """Build team-canonical 10-channel Known-Map static blueprint grid ``(*lead, 10, G, G)``.

    Explicitly masks every tile channel ``0..8`` by ``in_bounds_mask`` (``y < dim`` and ``x < dim``)
    before pooling so unused ``TS_TILE_WALL`` padding outside ``[0, dim)^2`` becomes exact ``0.0``.
    """
    if pool_mode not in VALID_STATIC_MAP_POOL_MODES:
        raise ValueError(f"pool_mode must be one of {VALID_STATIC_MAP_POOL_MODES}, got {pool_mode!r}")
    lead = static_tiles.shape[:-2]
    h_sz = int(static_tiles.shape[-2])
    w_sz = int(static_tiles.shape[-1])
    g = int(grid_size)
    flat_n = math.prod(lead) if lead else 1
    st = static_tiles.reshape(flat_n, h_sz, w_sz)
    dev = st.device
    dims_t = _normalize_env_dims_torch(env_dims, lead, device=dev)
    if dims_t is None:
        dim_m = torch.full((flat_n,), float(OBS_POS_SCALE), device=dev, dtype=torch.float32)
    else:
        dim_m = dims_t.reshape(flat_n).to(dtype=torch.float32)
    dim_x = dim_m.clamp(1.0, float(w_sz)).view(flat_n, 1, 1)
    dim_y = dim_m.clamp(1.0, float(h_sz)).view(flat_n, 1, 1)
    xs = torch.arange(w_sz, device=dev, dtype=torch.float32).view(1, 1, w_sz)
    ys = torch.arange(h_sz, device=dev, dtype=torch.float32).view(1, h_sz, 1)
    ib = ((xs < dim_x) & (ys < dim_y)).to(dtype=torch.float32)

    is_def = is_defend.reshape(flat_n).to(device=dev, dtype=torch.float32) > 0.5
    is_def_3 = is_def.view(flat_n, 1, 1)
    t_empty = st == TILE_EMPTY
    t_wall = st == TILE_WALL
    t_thin = st == TILE_THIN_COVER
    t_low = st == TILE_LOW_COVER
    t_door = st == TILE_DOOR
    t_sa = st == TILE_SITE_A
    t_sb = st == TILE_SITE_B
    t_spb = st == TILE_SPAWN_BLUE
    t_spr = st == TILE_SPAWN_RED
    t_walk = t_empty | t_sa | t_sb | t_spb | t_spr
    t_own = torch.where(is_def_3, t_spr, t_spb)
    t_enm = torch.where(is_def_3, t_spb, t_spr)

    ch10 = torch.stack(
        [
            t_walk.float() * ib,
            t_wall.float() * ib,
            t_thin.float() * ib,
            t_low.float() * ib,
            t_door.float() * ib,
            t_sa.float() * ib,
            t_sb.float() * ib,
            t_own.float() * ib,
            t_enm.float() * ib,
            ib,
        ],
        dim=1,
    )  # (N, 10, H, W)

    if pool_mode == "fixed4m":
        if h_sz % g == 0 and w_sz % g == 0:
            pooled = F.avg_pool2d(ch10, kernel_size=(h_sz // g, w_sz // g), stride=(h_sz // g, w_sz // g))
        else:
            pooled = F.adaptive_avg_pool2d(ch10, (g, g))
        ib_pool = pooled[:, 9:10]
        keep = (ib_pool > 0.0).to(dtype=pooled.dtype)
        pooled = torch.cat([pooled[:, :9] * keep, ib_pool], dim=1)
    else:
        wx = _build_adaptive_overlap_weights(w_sz, g, dim_m.clamp(1.0, float(w_sz)))
        wy = (
            wx
            if h_sz == w_sz
            else _build_adaptive_overlap_weights(h_sz, g, dim_m.clamp(1.0, float(h_sz)))
        )
        pooled = torch.matmul(wy.unsqueeze(1), torch.matmul(ch10, wx.transpose(-1, -2).unsqueeze(1)))
        ib_pool = pooled[:, 9:10].clamp(0.0, 1.0)
        keep = (ib_pool > 0.0).to(dtype=pooled.dtype)
        pooled = torch.cat([pooled[:, :9] * keep, ib_pool], dim=1)

    return pooled.reshape(*lead, STATIC_MAP_CHANNELS, g, g)


def project_match_brief_ego_torch(
    match_brief_base: torch.Tensor,
    self_obs: torch.Tensor,
) -> torch.Tensor:
    """Project slots ``7..10`` from world-meter spawn centroids to ego-relative ``(dx/64, dy/64)``."""
    dtype = torch.float32
    mb = match_brief_base.to(dtype=dtype)
    so_xy = self_obs[..., 0:2].to(dtype=dtype) * float(OBS_POS_SCALE)
    inv_s = 1.0 / float(OBS_POS_SCALE)
    known = (mb[..., 11:12] > 0.5).to(dtype=dtype)
    own_rel = (mb[..., 7:9] - so_xy) * inv_s * known
    enm_rel = (mb[..., 9:11] - so_xy) * inv_s * known
    out = torch.cat([mb[..., :7], own_rel, enm_rel, mb[..., 11:12]], dim=-1)
    if match_brief_base.is_floating_point() and match_brief_base.dtype != torch.float32:
        return out.to(dtype=match_brief_base.dtype)
    return out


class KnownMapBlueprintEncoder(nn.Module):
    """Per-``(env, team)`` cached 10-ch static blueprint encoder + heading-aligned foveated read.

    Encodes pre-round, pre-breach ``static_tiles`` into ``(B_team, 16, 16, 16)`` (inference-cached
    per ``(env, team)``; recomputed with gradients during PPO updates). Per-agent ``read_actor``
    samples a heading-aligned ``5x5`` stencil (``+/-16 m``), Site A & B cells, and global mean,
    with a Single-Zero Boundary final linear layer (``0.0`` step-0 logit diff on upgrade).
    """

    def __init__(
        self,
        d_model: int = 128,
        *,
        enc_grid: int = STATIC_MAP_GRID,
        bp_grid: int = STATIC_BP_GRID,
        bp_channels: int = STATIC_BP_CHANNELS,
        pool_mode: str = "adaptive",
    ) -> None:
        super().__init__()
        if pool_mode not in VALID_STATIC_MAP_POOL_MODES:
            raise ValueError(
                f"pool_mode must be one of {VALID_STATIC_MAP_POOL_MODES}, got {pool_mode!r}"
            )
        self.d_model = int(d_model)
        self.enc_grid = int(enc_grid)
        self.bp_grid = int(bp_grid)
        self.bp_channels = int(bp_channels)
        self.pool_mode = str(pool_mode)

        offs = torch.tensor([-16.0, -8.0, 0.0, 8.0, 16.0], dtype=torch.float32)
        fwd, lat = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("stencil_offsets", torch.stack([fwd, lat], dim=-1), persistent=False)
        self.register_buffer("_fwd_o", fwd.reshape(1, 25).contiguous(), persistent=False)
        self.register_buffer("_lat_o", lat.reshape(1, 25).contiguous(), persistent=False)

        # 32x32 -> 16x16 static conv tower (~22.3k params)
        self.conv1 = nn.Conv2d(STATIC_MAP_CHANNELS, 32, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, 32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(4, 32)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.gn3 = nn.GroupNorm(4, 32)
        self.dw4 = nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, groups=32, bias=False)
        self.pw4 = nn.Conv2d(32, self.bp_channels, kernel_size=1, bias=False)
        self.gn4 = nn.GroupNorm(4, self.bp_channels)

        # Readout: 5x5 stencil (25*C) + Site A (C) + Site B (C) + global mean (C) = 28*C
        read_in_dim = 28 * self.bp_channels
        self.read_net = nn.Sequential(
            _layer_init(nn.Linear(read_in_dim, 32, bias=False)),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, self.d_model, bias=False),
        )
        nn.init.zeros_(self.read_net[-1].weight)

    def encode_grid(self, grid_10ch: torch.Tensor) -> torch.Tensor:
        """Encode pre-pooled ``(*lead, 10, 32, 32)`` tensor into ``(*lead, 16, 16, 16)``."""
        lead = grid_10ch.shape[:-3]
        flat_n = math.prod(lead) if lead else 1
        x = grid_10ch.reshape(flat_n, STATIC_MAP_CHANNELS, self.enc_grid, self.enc_grid)
        w = self.conv1.weight
        if x.dtype != w.dtype:
            x = x.to(dtype=w.dtype)
        ib_16 = F.avg_pool2d(x[:, 9:10], kernel_size=2, stride=2)
        h = F.silu(self.gn1(self.conv1(x)))
        h = F.silu(self.gn2(self.conv2(h)))
        h = F.silu(self.gn3(self.conv3(h)))
        h = F.silu(self.gn4(self.pw4(self.dw4(h))))
        if h.shape[-2] != self.bp_grid or h.shape[-1] != self.bp_grid:
            h = F.adaptive_avg_pool2d(h, (self.bp_grid, self.bp_grid))
            ib_16 = F.adaptive_avg_pool2d(ib_16, (self.bp_grid, self.bp_grid))
        h = h * (ib_16 > 0.0).to(dtype=h.dtype)
        return h.reshape(*lead, self.bp_channels, self.bp_grid, self.bp_grid)

    def encode_tiles(
        self,
        static_tiles: torch.Tensor,
        is_defend: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Pool ``static_tiles (*lead, MAP_H, MAP_W)`` into 10-ch and encode blueprint."""
        grid = compute_static_map_grid_10ch(
            static_tiles,
            is_defend,
            env_dims=env_dims,
            grid_size=self.enc_grid,
            pool_mode=self.pool_mode,
        )
        return self.encode_grid(grid)

    def read_actor(
        self,
        blueprint: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Sample heading-aligned ``5x5`` stencil + Site A/B + global mean from cached blueprint."""
        lead = self_obs.shape[:-1]
        bsz = math.prod(lead) if lead else 1
        bp_flat = blueprint.reshape(bsz, self.bp_channels, self.bp_grid, self.bp_grid)
        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])
        w = self.read_net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        bp_f = bp_flat if bp_flat.dtype == torch.float32 else bp_flat.float()
        so_f = so_flat if so_flat.dtype == torch.float32 else so_flat.float()
        ego_x = so_f[:, 0:1] * float(OBS_POS_SCALE)
        ego_y = so_f[:, 1:2] * float(OBS_POS_SCALE)
        ca = so_f[:, 4:5]
        sa = so_f[:, 5:6]
        fwd_o = self._fwd_o if self._fwd_o.device == so_f.device else self._fwd_o.to(device=so_f.device)
        lat_o = self._lat_o if self._lat_o.device == so_f.device else self._lat_o.to(device=so_f.device)
        wx_st = ego_x + ca * fwd_o - sa * lat_o
        wy_st = ego_y + sa * fwd_o + ca * lat_o
        if so_f.shape[1] > 21:
            sax = ego_x + so_f[:, 17:18] * float(OBS_POS_SCALE)
            say = ego_y + so_f[:, 18:19] * float(OBS_POS_SCALE)
            sbx = ego_x + so_f[:, 20:21] * float(OBS_POS_SCALE)
            sby = ego_y + so_f[:, 21:22] * float(OBS_POS_SCALE)
        else:
            sax, say, sbx, sby = ego_x, ego_y, ego_x, ego_y
        wx_all = torch.cat([wx_st, sax, sbx], dim=1)
        wy_all = torch.cat([wy_st, say, sby], dim=1)
        if self.pool_mode == "fixed4m":
            inv_span_t = torch.full((bsz, 1), 1.0 / float(MAP_W), device=so_f.device, dtype=torch.float32)
        else:
            dims_t = _normalize_env_dims_torch(env_dims, lead, device=so_f.device)
            if dims_t is None:
                dims_t = torch.full((bsz,), float(OBS_POS_SCALE), device=so_f.device, dtype=torch.float32)
            inv_span_t = 1.0 / dims_t.reshape(bsz, 1).clamp_min(1.0)
        gx = wx_all * inv_span_t * 2.0 - 1.0
        gy = wy_all * inv_span_t * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # (B, 1, 27, 2)
        samp = F.grid_sample(
            bp_f, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).squeeze(2).reshape(bsz, 27 * self.bp_channels)
        gmean = bp_f.mean(dim=(-2, -1))
        feats = torch.cat([samp, gmean], dim=-1)
        if feats.dtype != out_dtype:
            feats = feats.to(dtype=out_dtype)
        out = self.read_net(feats)
        if so_f.shape[1] > 8:
            alive = (so_f[:, 8] > 0.5).to(dtype=out.dtype).unsqueeze(-1)
            out = out * alive
        return out.reshape(*lead, self.d_model)


DYNAMIC_MAP_OVERLAY_CHANNELS: int = 5


def team_map_planner_param_count(
    d_model: int = 128,
    *,
    bp_channels: int = STATIC_BP_CHANNELS,
    dyn_channels: int = DYNAMIC_MAP_OVERLAY_CHANNELS,
) -> int:
    """Exact closed-form parameter count of ``TeamMapPlanner``."""
    bc = int(bp_channels)
    dc = int(dyn_channels)
    dm = int(d_model)
    fuse = (bc + dc) * bc + 2 * bc
    dw1 = bc * 9 + bc * bc + 2 * bc
    dw2 = bc * 9 + bc * bc + 2 * bc
    read = 28 * bc * 32 + 64 + 32 * dm
    return fuse + dw1 + dw2 + read


def _compute_in_bounds_grid_mask(
    lead: Sequence[int],
    grid_size: int,
    *,
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    pool_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Return ``(flat_n, 1, G, G)`` float32 mask matching ``KnownMapBlueprintEncoder`` padding rules."""
    flat_n = math.prod(lead) if lead else 1
    g = int(grid_size)
    if pool_mode != "fixed4m":
        return torch.ones((flat_n, 1, g, g), device=device, dtype=torch.float32)
    dims_t = _normalize_env_dims_torch(env_dims, lead, device=device)
    if dims_t is None:
        dim_m = torch.full((flat_n,), float(OBS_POS_SCALE), device=device, dtype=torch.float32)
    else:
        dim_m = dims_t.reshape(flat_n).to(dtype=torch.float32)
    dim_m = dim_m.clamp(1.0, float(MAP_W)).view(flat_n, 1, 1)
    cell_m = float(MAP_W) / float(g)
    xs = torch.arange(g, device=device, dtype=torch.float32).view(1, 1, g) * cell_m
    ys = torch.arange(g, device=device, dtype=torch.float32).view(1, g, 1) * cell_m
    return ((xs < dim_m) & (ys < dim_m)).to(dtype=torch.float32).unsqueeze(1)


def build_team_dynamic_overlay_grid(
    self_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    rule_card: torch.Tensor | None = None,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    grid_size: int = STATIC_BP_GRID,
    pool_mode: str = "adaptive",
    has_team_axis: bool = True,
) -> torch.Tensor:
    """Build strictly honest team-shared 5-ch dynamic overlay ``(*lead, 5, G, G)`` from team tokens.

    Pass ``has_team_axis=True`` (default) for ``(*lead, A, K, D)`` inputs (including unbatched
    single-team ``(A, K, D)`` -> ``(5, G, G)``) or ``has_team_axis=False`` for un-teamed
    ``(*lead, K, D)`` inputs (e.g. ``(B, K, D)`` -> ``(B, 5, G, G)``).

    Channels (max-splatted across ``team_size * MAX_TOKENS`` valid tokens, zero ``self_pos`` in the
    shared conv, zero unobserved enemy leakage, zeroed under ``PROXIMITY_RADIO`` / ``COMMS_BLACKOUT``):
      0: ``known_allies`` (``TS_TOK_ALLY`` HP fraction)
      1: ``seen_enemy_vis`` (``TS_TOK_ENEMY_VIS`` HP fraction)
      2: ``seen_enemy_mem`` (``TS_TOK_ENEMY_MEM`` freshness ``1 - age``)
      3: ``active_smoke`` (``TS_TOK_SMOKE`` ttl fraction)
      4: ``heard_sound`` (``TS_TOK_SOUND`` ttl fraction)
    """
    if pool_mode not in VALID_STATIC_MAP_POOL_MODES:
        raise ValueError(f"pool_mode must be one of {VALID_STATIC_MAP_POOL_MODES}, got {pool_mode!r}")
    if tokens.ndim < 3:
        raise ValueError(
            f"tokens must have shape (*lead, A, K, D) (has_team_axis=True) or "
            f"(*lead, K, D) with ndim>=3 (has_team_axis=False), got {tuple(tokens.shape)}"
        )
    if has_team_axis:
        if self_obs.ndim < 2 or tokens.ndim != self_obs.ndim + 1 or token_mask.ndim != self_obs.ndim:
            raise ValueError(
                f"with has_team_axis=True, expected self_obs=(*lead, A, D), tokens=(*lead, A, K, D), "
                f"token_mask=(*lead, A, K); got {tuple(self_obs.shape)}, {tuple(tokens.shape)}, {tuple(token_mask.shape)}"
            )
        lead = self_obs.shape[:-2]
        a_sz = int(self_obs.shape[-2])
        so_in = self_obs
        tk_in = tokens
        tm_in = token_mask
    else:
        if self_obs.ndim < 1 or tokens.ndim != self_obs.ndim + 1 or token_mask.ndim != self_obs.ndim:
            raise ValueError(
                f"with has_team_axis=False, expected self_obs=(*lead, D), tokens=(*lead, K, D), "
                f"token_mask=(*lead, K); got {tuple(self_obs.shape)}, {tuple(tokens.shape)}, {tuple(token_mask.shape)}"
            )
        lead = self_obs.shape[:-1]
        a_sz = 1
        so_in = self_obs.unsqueeze(-2)
        tk_in = tokens.unsqueeze(-3)
        tm_in = token_mask.unsqueeze(-2)
    flat_n = math.prod(lead) if lead else 1
    g = int(grid_size)
    k_tok = int(tk_in.shape[-2])
    d_tok = int(tk_in.shape[-1])
    so_d = int(so_in.shape[-1])
    if flat_n == 0 or a_sz == 0 or k_tok == 0 or d_tok < 16 or so_d < 9:
        return self_obs.new_zeros((*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g), dtype=torch.float32)

    if (
        self_obs.device.type == "cpu"
        and tokens.device.type == "cpu"
        and token_mask.device.type == "cpu"
        and (rule_card is None or rule_card.device.type == "cpu")
        and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled("cpu")
    ):
        out_np = np.zeros((flat_n, DYNAMIC_MAP_OVERLAY_CHANNELS, g * g), dtype=np.float32)
        if rule_card is None or rule_card.shape[-1] <= 10:
            return torch.from_numpy(out_np.reshape(*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g))
        rc_t0 = rule_card.detach()
        rc_np = rc_t0.numpy() if rc_t0.dtype == torch.float32 else rc_t0.float().numpy()
        rc_d = int(rule_card.shape[-1])
        if rc_np.size == flat_n * a_sz * rc_d:
            rc_team = rc_np.reshape(flat_n, a_sz, rc_d)[:, 0, :]
        elif rc_np.size == rc_d:
            rc_team = np.broadcast_to(rc_np.reshape(1, rc_d), (flat_n, rc_d))
        else:
            rc_team = rc_np.reshape(flat_n, rc_d)
        # Hidden rule card is all zeros (sim/core_obs.inc:8-10); visible cards guarantee speed_mult > 0 (sim/core_reset.inc:8 clamps > 0.05, sim/core_batch_api.inc:855 rejects <= 0.0).
        card_visible = rc_team[:, 0] > 0.0
        share_ok = card_visible & (rc_team[:, 9] <= 0.5) & (rc_team[:, 10] <= 0.5)
        if not bool(share_ok.any()):
            return torch.from_numpy(out_np.reshape(*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g))
        so_t0 = so_in.reshape(flat_n, a_sz, so_d).detach()
        so_np = so_t0.numpy() if so_t0.dtype == torch.float32 else so_t0.float().numpy()
        alive = so_np[:, :, 8:9] > np.float32(0.5)
        if not bool(alive.any()):
            return torch.from_numpy(out_np.reshape(*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g))
        tk_t0 = tk_in.reshape(flat_n, a_sz, k_tok, d_tok).detach()
        tm_t0 = tm_in.reshape(flat_n, a_sz, k_tok).detach()
        tk_np = tk_t0.numpy() if tk_t0.dtype == torch.float32 else tk_t0.float().numpy()
        tm_np = tm_t0.numpy() if tm_t0.dtype == torch.float32 else tm_t0.float().numpy()
        dims_np = _normalize_env_dims_np(env_dims, lead)
        if dims_np is None:
            dim_m = np.full((flat_n,), np.float32(OBS_POS_SCALE), dtype=np.float32)
        else:
            dim_m = np.clip(dims_np.reshape(flat_n), np.float32(1.0), np.float32(MAP_W))
        span = np.full((flat_n,), np.float32(MAP_W), dtype=np.float32) if pool_mode == "fixed4m" else dim_m
        scale = np.float32(g) / span[:, None, None]
        ax = so_np[:, :, 0:1] * np.float32(OBS_POS_SCALE)
        ay = so_np[:, :, 1:2] * np.float32(OBS_POS_SCALE)
        tx = ax + tk_np[:, :, :, 6] * np.float32(32.0)
        ty = ay + tk_np[:, :, :, 7] * np.float32(32.0)
        lim = dim_m[:, None, None]
        valid = (
            (tm_np > np.float32(0.5))
            & alive
            & share_ok[:, None, None]
            & (tx >= np.float32(0.0))
            & (tx < lim)
            & (ty >= np.float32(0.0))
            & (ty < lim)
        )
        bi, ai, ki = np.nonzero(valid)
        if bi.size:
            sc_sel = scale[bi, 0, 0]
            gx = np.floor(tx[bi, ai, ki] * sc_sel).astype(np.intp)
            gy = np.floor(ty[bi, ai, ki] * sc_sel).astype(np.intp)
            ok = (gx >= 0) & (gx < g) & (gy >= 0) & (gy < g)
            if not bool(ok.all()):
                bi = bi[ok]
                ai = ai[ok]
                ki = ki[ok]
                gx = gx[ok]
                gy = gy[ok]
            if bi.size:
                sel = tk_np[bi, ai, ki]
                idx = gy * g + gx
                for ch_i, mask, vals in (
                    (0, sel[:, 0] > 0.5, np.clip(sel[:, 11], 0.0, 1.0)),
                    (1, sel[:, 1] > 0.5, np.clip(sel[:, 11], 0.0, 1.0)),
                    (2, sel[:, 2] > 0.5, np.clip(1.0 - sel[:, 15], 0.0, 1.0)),
                    (3, sel[:, 3] > 0.5, np.clip(sel[:, 14], 0.0, 1.0)),
                    (4, sel[:, 4] > 0.5, np.clip(sel[:, 15], 0.0, 1.0)),
                ):
                    if bool(mask.any()):
                        np.maximum.at(out_np[:, ch_i, :], (bi[mask], idx[mask]), vals[mask])
        return torch.from_numpy(out_np.reshape(*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g))

    dev = tokens.device
    so_f = so_in.reshape(flat_n, a_sz, so_d).to(device=dev, dtype=torch.float32)
    tk_f = tk_in.reshape(flat_n, a_sz, k_tok, d_tok).to(dtype=torch.float32)
    tm_f = tm_in.reshape(flat_n, a_sz, k_tok).to(device=dev, dtype=torch.float32)
    dims_t = _normalize_env_dims_torch(env_dims, lead, device=dev)
    if dims_t is None:
        dim_m = torch.full((flat_n,), float(OBS_POS_SCALE), device=dev, dtype=torch.float32)
    else:
        dim_m = dims_t.reshape(flat_n).to(dtype=torch.float32).clamp(1.0, float(MAP_W))
    span = torch.full((flat_n,), float(MAP_W), device=dev, dtype=torch.float32) if pool_mode == "fixed4m" else dim_m
    scale = (float(g) / span).view(flat_n, 1, 1)
    if rule_card is not None and rule_card.shape[-1] > 10:
        rc_f = rule_card.to(device=dev, dtype=torch.float32)
        rc_d = int(rule_card.shape[-1])
        if rc_f.numel() == flat_n * a_sz * rc_d:
            rc_team = rc_f.reshape(flat_n, a_sz, rc_d)[:, 0, :]
        elif rc_f.numel() == rc_d:
            rc_team = rc_f.reshape(1, rc_d).expand(flat_n, rc_d)
        else:
            rc_team = rc_f.reshape(flat_n, rc_d)
        # Hidden rule card is all zeros (sim/core_obs.inc:8-10); visible cards guarantee speed_mult > 0 (sim/core_reset.inc:8 clamps > 0.05, sim/core_batch_api.inc:855 rejects <= 0.0).
        card_visible = rc_team[:, 0] > 0.0
        share_ok = (card_visible & (rc_team[:, 9] <= 0.5) & (rc_team[:, 10] <= 0.5)).view(flat_n, 1, 1)
    else:
        share_ok = torch.zeros((flat_n, 1, 1), device=dev, dtype=torch.bool)
    ax = so_f[:, :, 0:1] * float(OBS_POS_SCALE)
    ay = so_f[:, :, 1:2] * float(OBS_POS_SCALE)
    alive = so_f[:, :, 8:9] > 0.5
    tx = ax + tk_f[:, :, :, 6] * 32.0
    ty = ay + tk_f[:, :, :, 7] * 32.0
    gx = torch.floor(tx * scale)
    gy = torch.floor(ty * scale)
    lim = dim_m.view(flat_n, 1, 1)
    valid = (
        (tm_f > 0.5)
        & alive
        & share_ok
        & (tx >= 0.0)
        & (tx < lim)
        & (ty >= 0.0)
        & (ty < lim)
        & (gx >= 0.0)
        & (gx < float(g))
        & (gy >= 0.0)
        & (gy < float(g))
    )
    fidx = (gy.clamp(0.0, float(g - 1)).long() * g + gx.clamp(0.0, float(g - 1)).long()).reshape(flat_n, a_sz * k_tok)
    vb = valid.reshape(flat_n, a_sz * k_tok)
    tkf = tk_f.reshape(flat_n, a_sz * k_tok, d_tok)
    z = torch.zeros_like(tkf[:, :, 0])
    vals = torch.stack(
        [
            torch.where(vb & (tkf[:, :, 0] > 0.5), tkf[:, :, 11].clamp(0.0, 1.0), z),
            torch.where(vb & (tkf[:, :, 1] > 0.5), tkf[:, :, 11].clamp(0.0, 1.0), z),
            torch.where(vb & (tkf[:, :, 2] > 0.5), (1.0 - tkf[:, :, 15]).clamp(0.0, 1.0), z),
            torch.where(vb & (tkf[:, :, 3] > 0.5), tkf[:, :, 14].clamp(0.0, 1.0), z),
            torch.where(vb & (tkf[:, :, 4] > 0.5), tkf[:, :, 15].clamp(0.0, 1.0), z),
        ],
        dim=1,
    )
    idx5 = fidx.unsqueeze(1).expand(flat_n, DYNAMIC_MAP_OVERLAY_CHANNELS, a_sz * k_tok)
    out = torch.zeros((flat_n, DYNAMIC_MAP_OVERLAY_CHANNELS, g * g), device=dev, dtype=torch.float32)
    out = out.scatter_reduce(2, idx5, vals, reduce="amax", include_self=True)
    return out.reshape(*lead, DYNAMIC_MAP_OVERLAY_CHANNELS, g, g)


class TeamMapPlanner(nn.Module):
    """Once-per-team ``G=16, C=16`` DW-sep dynamic overlay planner + heading-aligned read (KM-2).

    Fuses the cached static blueprint ``(B_team, 16, 16, 16)`` with the strictly honest 5-ch
    team-shared dynamic overlay ``(B_team, 5, 16, 16)`` through a ``1x1`` fuse conv (``86.0k MACs``)
    plus two residual depthwise-separable ``3x3`` conv blocks (``204.8k MACs``; ``290.8k MACs``/team
    total). Final ``read_net`` linear is zero-initialized (Single-Zero Boundary -> exact ``0.0``
    step-0 logit diff on upgrade from base or KM-1).
    """

    def __init__(
        self,
        d_model: int = 128,
        *,
        bp_channels: int = STATIC_BP_CHANNELS,
        bp_grid: int = STATIC_BP_GRID,
        dyn_channels: int = DYNAMIC_MAP_OVERLAY_CHANNELS,
        pool_mode: str = "adaptive",
    ) -> None:
        super().__init__()
        if pool_mode not in VALID_STATIC_MAP_POOL_MODES:
            raise ValueError(
                f"pool_mode must be one of {VALID_STATIC_MAP_POOL_MODES}, got {pool_mode!r}"
            )
        self.d_model = int(d_model)
        self.bp_channels = int(bp_channels)
        self.bp_grid = int(bp_grid)
        self.dyn_channels = int(dyn_channels)
        self.pool_mode = str(pool_mode)

        offs = torch.tensor([-16.0, -8.0, 0.0, 8.0, 16.0], dtype=torch.float32)
        fwd, lat = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("stencil_offsets", torch.stack([fwd, lat], dim=-1), persistent=False)
        self.register_buffer("_fwd_o", fwd.reshape(1, 25).contiguous(), persistent=False)
        self.register_buffer("_lat_o", lat.reshape(1, 25).contiguous(), persistent=False)

        self.fuse = nn.Conv2d(self.bp_channels + self.dyn_channels, self.bp_channels, kernel_size=1, bias=False)
        self.gn_fuse = nn.GroupNorm(4, self.bp_channels)
        self.dw1 = nn.Conv2d(self.bp_channels, self.bp_channels, kernel_size=3, padding=1, groups=self.bp_channels, bias=False)
        self.pw1 = nn.Conv2d(self.bp_channels, self.bp_channels, kernel_size=1, bias=False)
        self.gn1 = nn.GroupNorm(4, self.bp_channels)
        self.dw2 = nn.Conv2d(self.bp_channels, self.bp_channels, kernel_size=3, padding=1, groups=self.bp_channels, bias=False)
        self.pw2 = nn.Conv2d(self.bp_channels, self.bp_channels, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(4, self.bp_channels)

        read_in_dim = 28 * self.bp_channels
        self.read_net = nn.Sequential(
            _layer_init(nn.Linear(read_in_dim, 32, bias=False)),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, self.d_model, bias=False),
        )
        nn.init.zeros_(self.read_net[-1].weight)

    def plan_team(
        self,
        blueprint: torch.Tensor,
        dyn_overlay: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Run 2-step DW-sep planner once per team: ``(*lead, 16, 16, 16) + (*lead, 5, 16, 16)``."""
        lead = blueprint.shape[:-3]
        flat_n = math.prod(lead) if lead else 1
        bp = blueprint.reshape(flat_n, self.bp_channels, self.bp_grid, self.bp_grid)
        dyn = dyn_overlay.reshape(flat_n, self.dyn_channels, self.bp_grid, self.bp_grid)
        w = self.fuse.weight
        if bp.dtype != w.dtype:
            bp = bp.to(dtype=w.dtype)
        if dyn.dtype != w.dtype:
            dyn = dyn.to(dtype=w.dtype)
        nn_mod = torch.nn.modules.module
        use_direct = (
            not nn_mod._global_forward_hooks
            and not nn_mod._global_forward_pre_hooks
            and not nn_mod._global_backward_hooks
            and not nn_mod._global_backward_pre_hooks
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and not self._backward_hooks
            and not self._backward_pre_hooks
            and not any(
                m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                for m in (
                    self.fuse,
                    self.gn_fuse,
                    self.dw1,
                    self.pw1,
                    self.gn1,
                    self.dw2,
                    self.pw2,
                    self.gn2,
                )
            )
        )
        is_fixed4m = self.pool_mode == "fixed4m"
        ib = (
            _compute_in_bounds_grid_mask(
                lead, self.bp_grid, env_dims=env_dims, pool_mode=self.pool_mode, device=bp.device
            ).to(dtype=w.dtype)
            if is_fixed4m
            else None
        )
        x = torch.cat([bp * ib, dyn * ib], dim=1) if ib is not None else torch.cat([bp, dyn], dim=1)
        if use_direct:
            h = F.silu(
                F.group_norm(F.conv2d(x, self.fuse.weight), 4, self.gn_fuse.weight, self.gn_fuse.bias, self.gn_fuse.eps)
            )
            if ib is not None:
                h = h * ib
            h1 = F.conv2d(h, self.dw1.weight, padding=1, groups=self.bp_channels)
            h1 = F.conv2d(h1, self.pw1.weight)
            h = h + F.silu(F.group_norm(h1, 4, self.gn1.weight, self.gn1.bias, self.gn1.eps))
            if ib is not None:
                h = h * ib
            h2 = F.conv2d(h, self.dw2.weight, padding=1, groups=self.bp_channels)
            h2 = F.conv2d(h2, self.pw2.weight)
            h = h + F.silu(F.group_norm(h2, 4, self.gn2.weight, self.gn2.bias, self.gn2.eps))
            if ib is not None:
                h = h * ib
        else:
            h = F.silu(self.gn_fuse(self.fuse(x)))
            if ib is not None:
                h = h * ib
            h = h + F.silu(self.gn1(self.pw1(self.dw1(h))))
            if ib is not None:
                h = h * ib
            h = h + F.silu(self.gn2(self.pw2(self.dw2(h))))
            if ib is not None:
                h = h * ib
        return h.reshape(*lead, self.bp_channels, self.bp_grid, self.bp_grid)

    def read_actor(
        self,
        plan_grid: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Sample heading-aligned ``5x5`` stencil + Site A/B + global mean from ``plan_grid``."""
        lead = self_obs.shape[:-1]
        bsz = math.prod(lead) if lead else 1
        pg_flat = plan_grid.reshape(bsz, self.bp_channels, self.bp_grid, self.bp_grid)
        so_flat = self_obs.reshape(bsz, self_obs.shape[-1])
        w = self.read_net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        pg_f = pg_flat if pg_flat.dtype == torch.float32 else pg_flat.float()
        so_f = so_flat if so_flat.dtype == torch.float32 else so_flat.float()
        ego_x = so_f[:, 0:1] * float(OBS_POS_SCALE)
        ego_y = so_f[:, 1:2] * float(OBS_POS_SCALE)
        ca = so_f[:, 4:5]
        sa = so_f[:, 5:6]
        fwd_o = self._fwd_o if self._fwd_o.device == so_f.device else self._fwd_o.to(device=so_f.device)
        lat_o = self._lat_o if self._lat_o.device == so_f.device else self._lat_o.to(device=so_f.device)
        wx_st = ego_x + ca * fwd_o - sa * lat_o
        wy_st = ego_y + sa * fwd_o + ca * lat_o
        if so_f.shape[1] > 21:
            sax = ego_x + so_f[:, 17:18] * float(OBS_POS_SCALE)
            say = ego_y + so_f[:, 18:19] * float(OBS_POS_SCALE)
            sbx = ego_x + so_f[:, 20:21] * float(OBS_POS_SCALE)
            sby = ego_y + so_f[:, 21:22] * float(OBS_POS_SCALE)
        else:
            sax, say, sbx, sby = ego_x, ego_y, ego_x, ego_y
        wx_all = torch.cat([wx_st, sax, sbx], dim=1)
        wy_all = torch.cat([wy_st, say, sby], dim=1)
        if self.pool_mode == "fixed4m":
            inv_span_t = torch.full((bsz, 1), 1.0 / float(MAP_W), device=so_f.device, dtype=torch.float32)
        else:
            dims_t = _normalize_env_dims_torch(env_dims, lead, device=so_f.device)
            if dims_t is None:
                dims_t = torch.full((bsz,), float(OBS_POS_SCALE), device=so_f.device, dtype=torch.float32)
            inv_span_t = 1.0 / dims_t.reshape(bsz, 1).clamp_min(1.0)
        gx = wx_all * inv_span_t * 2.0 - 1.0
        gy = wy_all * inv_span_t * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)
        samp = F.grid_sample(
            pg_f, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).squeeze(2).reshape(bsz, 27 * self.bp_channels)
        gmean = pg_f.mean(dim=(-2, -1))
        feats = torch.cat([samp, gmean], dim=-1)
        if feats.dtype != out_dtype:
            feats = feats.to(dtype=out_dtype)
        out = self.read_net(feats)
        if so_f.shape[1] > 8:
            alive = (so_f[:, 8] > 0.5).to(dtype=out.dtype).unsqueeze(-1)
            out = out * alive
        return out.reshape(*lead, self.d_model)


def encode_static_blueprint_segments(
    agent: Any,
    static_tiles_sq: torch.Tensor,
    is_defend_sq: torch.Tensor,
    *,
    env_dims_sq: torch.Tensor | None = None,
    done_prev_sq: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode static blueprints once per unique episode segment across ``T`` (W3 PPO pooling).

    Checks ``done_prev_sq``, ``is_defend_sq``, ``env_dims_sq``, AND exact tile equality between
    consecutive ticks so even mid-round mutations trigger a fresh segment. Exact forward and
    exact autograd gradient accumulation via ``index_select``.
    """
    t_len = int(static_tiles_sq.shape[0])
    q_sq = int(static_tiles_sq.shape[1])
    h_sz = int(static_tiles_sq.shape[2])
    w_sz = int(static_tiles_sq.shape[3])
    enc = getattr(agent, "static_map_encoder", None)
    if enc is None:
        raise RuntimeError("encode_static_blueprint_segments requires agent.static_map_encoder")
    if t_len == 0 or q_sq == 0:
        w_dt = enc.conv1.weight.dtype
        return static_tiles_sq.new_zeros(
            (t_len, q_sq, enc.bp_channels, enc.bp_grid, enc.bp_grid), dtype=w_dt
        )
    dev = static_tiles_sq.device
    starts = torch.zeros((t_len, q_sq), device=dev, dtype=torch.bool)
    starts[0] = True
    if t_len > 1:
        diff = (is_defend_sq[1:] != is_defend_sq[:-1]) | (
            (static_tiles_sq[1:] != static_tiles_sq[:-1]).any(dim=(-2, -1))
        )
        if done_prev_sq is not None:
            diff = diff | (done_prev_sq[1:] > 0.5)
        if env_dims_sq is not None:
            diff = diff | (env_dims_sq[1:] != env_dims_sq[:-1])
        starts[1:] = diff
    starts_f = starts.transpose(0, 1).contiguous().reshape(-1)
    seg_ids_f = torch.cumsum(starts_f.to(torch.long), dim=0) - 1
    first_idx = torch.nonzero(starts_f, as_tuple=False).squeeze(-1)
    st_f = static_tiles_sq.transpose(0, 1).contiguous().reshape(q_sq * t_len, h_sz, w_sz)
    def_f = is_defend_sq.transpose(0, 1).contiguous().reshape(q_sq * t_len)
    ed_f = (
        env_dims_sq.transpose(0, 1).contiguous().reshape(q_sq * t_len)
        if env_dims_sq is not None
        else None
    )
    bp_u = agent.encode_static_blueprint(
        st_f.index_select(0, first_idx),
        def_f.index_select(0, first_idx),
        env_dims=(ed_f.index_select(0, first_idx) if ed_f is not None else None),
    )
    bp_f = bp_u.index_select(0, seg_ids_f)
    return bp_f.reshape(q_sq, t_len, enc.bp_channels, enc.bp_grid, enc.bp_grid).transpose(0, 1).contiguous()


class MatchBriefMLP(nn.Module):
    """Single-Zero Boundary MLP encoding ego-relative ``match_brief[12]`` (~4.5k params @ d=128)."""

    def __init__(self, d_model: int = 128, brief_dim: int = MATCH_BRIEF_DIM) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.brief_dim = int(brief_dim)
        self.net = nn.Sequential(
            _layer_init(nn.Linear(self.brief_dim, 32, bias=False)),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, self.d_model, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(
        self,
        match_brief: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        *,
        is_ego_relative: bool = False,
    ) -> torch.Tensor:
        w = self.net[0].weight
        out_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32
        x = match_brief
        if (not is_ego_relative) and self_obs is not None:
            x = project_match_brief_ego_torch(x, self_obs)
        if x.dtype != out_dtype:
            x = x.to(dtype=out_dtype)
        nn_mod = torch.nn.modules.module
        net = self.net
        if (
            not nn_mod._global_forward_hooks
            and not nn_mod._global_forward_pre_hooks
            and not nn_mod._global_backward_hooks
            and not nn_mod._global_backward_pre_hooks
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and not self._backward_hooks
            and not self._backward_pre_hooks
            and not net._forward_hooks
            and not net._forward_pre_hooks
            and not net._backward_hooks
            and not net._backward_pre_hooks
            and not any(
                m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                for m in net
            )
        ):
            l0, ln, _act, l3 = net[0], net[1], net[2], net[3]
            h = F.linear(x, l0.weight, l0.bias)
            h = F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)
            h = F.silu(h)
            out = F.linear(h, l3.weight, l3.bias)
        else:
            out = net(x)
        if self_obs is not None and self_obs.shape[-1] > 8:
            alive = (self_obs[..., 8] > 0.5).to(dtype=out.dtype).unsqueeze(-1)
            out = out * alive
        return out


class StaticBlueprintCache:
    """Inference-only per-``(env, team)`` cache for ``KnownMapBlueprintEncoder`` outputs.

    Automatically invalidates whenever ``env._static_tiles_gen[e]`` (or ``env.static_tiles_version``)
    advances — covering ``reset()``, auto-resets, ``set_env_state()``, and ``_sync_probe_nav_cache()``.
    """

    def __init__(self) -> None:
        self._blueprints: dict[tuple[int, int], torch.Tensor] = {}
        self._gens: dict[tuple[int, int], int] = {}
        self._env_id: int | None = None
        self._agent_id: int | None = None

    def clear(self) -> None:
        self._blueprints.clear()
        self._gens.clear()
        self._env_id = None
        self._agent_id = None

    @torch.no_grad()
    def get_batch(
        self,
        agent: Any,
        env: Any,
        env_indices: Sequence[int] | np.ndarray,
        teams: Sequence[int] | np.ndarray,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return batched ``(len(env_indices), 16, 16, 16)`` blueprint tensors, re-encoding dirty entries only."""
        enc: KnownMapBlueprintEncoder | None = getattr(agent, "static_map_encoder", None)
        if enc is None:
            raise RuntimeError("StaticBlueprintCache requires agent.static_map_encoder")
        cur_env_id = id(env)
        cur_agent_id = id(agent)
        if self._env_id != cur_env_id or self._agent_id != cur_agent_id:
            self.clear()
            self._env_id = cur_env_id
            self._agent_id = cur_agent_id
        e_arr = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        t_arr = np.asarray(teams, dtype=np.int64).reshape(-1)
        if e_arr.shape[0] != t_arr.shape[0]:
            raise ValueError(f"env_indices length {e_arr.shape[0]} != teams length {t_arr.shape[0]}")
        enc_dev = next(enc.parameters()).device
        dev = torch.device(device) if device is not None else enc_dev
        gens = getattr(env, "_static_tiles_gen", None)
        fallback_ver = int(getattr(env, "static_tiles_version", 0))
        dirty_keys: list[tuple[int, int]] = []
        seen_dirty: set[tuple[int, int]] = set()
        for e_i, t_i in zip(e_arr.tolist(), t_arr.tolist()):
            k = (int(e_i), int(t_i))
            cur_g = int(gens[e_i]) if gens is not None else fallback_ver
            if (k not in self._blueprints or self._gens.get(k) != cur_g) and k not in seen_dirty:
                dirty_keys.append(k)
                seen_dirty.add(k)
        if dirty_keys:
            if hasattr(env, "ensure_static_nav_cache"):
                st_np = env.ensure_static_nav_cache()[0]
            else:
                st_np = env.get_static_tiles()
            ed_all = getattr(env, "env_dims", None)
            de_idx = [k[0] for k in dirty_keys]
            dt_def = [float(k[1]) for k in dirty_keys]
            st_sub = torch.from_numpy(np.ascontiguousarray(st_np[de_idx])).to(device=enc_dev)
            def_sub = torch.tensor(dt_def, dtype=torch.float32, device=enc_dev)
            if ed_all is not None:
                if isinstance(ed_all, torch.Tensor):
                    ed_sub = ed_all[de_idx].to(device=enc_dev, dtype=torch.float32)
                else:
                    ed_sub = torch.from_numpy(np.asarray(ed_all[de_idx], dtype=np.float32)).to(device=enc_dev)
            else:
                ed_sub = None
            bp_sub = enc.encode_tiles(st_sub, def_sub, env_dims=ed_sub)
            for idx_j, k in enumerate(dirty_keys):
                self._blueprints[k] = bp_sub[idx_j].detach()
                self._gens[k] = int(gens[k[0]]) if gens is not None else fallback_ver
        out_list = [
            (
                self._blueprints[(int(e_i), int(t_i))].to(device=dev)
                if self._blueprints[(int(e_i), int(t_i))].device != dev
                else self._blueprints[(int(e_i), int(t_i))]
            )
            for e_i, t_i in zip(e_arr.tolist(), t_arr.tolist())
        ]
        return torch.stack(out_list, dim=0)


def _resolve_active_crop_dims(
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    lead: tuple[int, ...],
    grid_size: int,
    h_sz: int,
    w_sz: int,
    device: torch.device,
) -> torch.Tensor:
    """Resolve per-sample integer active crop edge lengths divisible by ``grid_size``."""
    g = int(grid_size)
    flat_n = int(math.prod(lead)) if lead else 1
    dims_t = _normalize_env_dims_torch(env_dims, lead, device=device)
    if dims_t is None:
        dim_i = torch.full((flat_n,), int(OBS_POS_SCALE), dtype=torch.long, device=device)
    else:
        dim_f = dims_t.reshape(flat_n).to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(dim_f).all()):
            raise ValueError("active_crop env_dims must be finite")
        dim_r = torch.round(dim_f)
        if bool((dim_f - dim_r).abs().max().item() > 1e-3):
            raise ValueError(f"active_crop env_dims must be integer tile counts, got {dim_f.unique().tolist()}")
        dim_i = dim_r.long()
    max_dim = min(int(h_sz), int(w_sz))
    for d in dim_i.unique().tolist():
        di = int(d)
        if di < g or di > max_dim or (di % g) != 0:
            raise ValueError(
                f"active_crop env_dim={di} must lie in [{g}, {max_dim}] and be divisible by grid_size={g}"
            )
    return dim_i


def compute_static_cell_feats(
    static_tiles: torch.Tensor,
    grid_size: int = 16,
    *,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    active_crop: bool = False,
) -> torch.Tensor:
    """Compute 14 strictly D4-equivariant Honest-View static blueprint features per ``G x G`` cell.

    Accepts ``static_tiles`` of shape ``(*lead, MAP_H, MAP_W)`` (uint8/int) and returns
    ``(*lead, G*G, 14)`` float32:
      - 7 raw cell fractions: ``[walk, open, cover, spawn_blue, spawn_red, site_a, site_b]``
      - 4 isotropic 3x3 avg-pooled context features: ``[walk_3, cover_3, spawn_blue_3, spawn_red_3]``
      - 3 isotropic 7x7 macro context features: ``[walk_7, spawn_blue_7, spawn_red_7]``

    When ``active_crop=True``, crops each sample to ``[0, env_dim)^2`` (default ``OBS_POS_SCALE``
    = 64 m) before pooling to ``G x G`` so 64 m maps become exact 4 m grids with 0% dead padding
    while 96/112/128 m maps stay intact (zero padding bleed into ``p3``/``p7``).
    """
    lead = static_tiles.shape[:-2]
    h_sz = int(static_tiles.shape[-2])
    w_sz = int(static_tiles.shape[-1])
    g = int(grid_size)
    n_cells = g * g
    flat_n = 1
    for d in lead:
        flat_n *= int(d)
    st = static_tiles.reshape(flat_n, h_sz, w_sz)
    if active_crop:
        if flat_n == 0:
            return torch.zeros((*lead, n_cells, SPATIAL_WM_STATIC_FEAT_DIM), dtype=torch.float32, device=st.device)
        dim_i = _resolve_active_crop_dims(env_dims, lead, g, h_sz, w_sz, st.device)
        uniq_dims = dim_i.unique().tolist()
        if len(uniq_dims) == 1:
            di = int(uniq_dims[0])
            return compute_static_cell_feats(st[:, :di, :di], grid_size=g).reshape(
                *lead, n_cells, SPATIAL_WM_STATIC_FEAT_DIM
            )
        out = torch.empty((flat_n, n_cells, SPATIAL_WM_STATIC_FEAT_DIM), dtype=torch.float32, device=st.device)
        for d in uniq_dims:
            di = int(d)
            mask = dim_i == di
            out[mask] = compute_static_cell_feats(st[mask, :di, :di], grid_size=g)
        return out.reshape(*lead, n_cells, SPATIAL_WM_STATIC_FEAT_DIM)

    ct_h = h_sz // g
    ct_w = w_sz // g
    perm_solid = (st == TILE_WALL) | (st == TILE_THIN_COVER)
    move_blk = perm_solid | (st == TILE_LOW_COVER) | (st == TILE_DOOR)
    cover_t = (st == TILE_THIN_COVER) | (st == TILE_LOW_COVER) | (st == TILE_DOOR)

    def _pool_cell(mask_b: torch.Tensor) -> torch.Tensor:
        return mask_b.float().view(flat_n, g, ct_h, g, ct_w).mean(dim=(2, 4))

    walk_f = _pool_cell(~move_blk)
    open_f = _pool_cell(~perm_solid)
    cover_f = _pool_cell(cover_t)
    sb_f = _pool_cell(st == TILE_SPAWN_BLUE)
    sr_f = _pool_cell(st == TILE_SPAWN_RED)
    sa_f = _pool_cell(st == TILE_SITE_A)
    sbf = _pool_cell(st == TILE_SITE_B)

    p3 = F.avg_pool2d(
        torch.stack([walk_f, cover_f, sb_f, sr_f], dim=1),
        kernel_size=3,
        stride=1,
        padding=1,
    )  # (N, 4, G, G)
    p7 = F.avg_pool2d(
        torch.stack([walk_f, sb_f, sr_f], dim=1),
        kernel_size=7,
        stride=1,
        padding=3,
    )  # (N, 3, G, G)
    raw7 = torch.stack([walk_f, open_f, cover_f, sb_f, sr_f, sa_f, sbf], dim=1)  # (N, 7, G, G)
    all14 = torch.cat([raw7, p3, p7], dim=1)  # (N, 14, G, G)
    return all14.permute(0, 2, 3, 1).reshape(*lead, n_cells, SPATIAL_WM_STATIC_FEAT_DIM)


SWM_SIGHTING_GRID_CHANNELS: int = 5
SWM_SIGHTING_DEFAULT_USE_STATIC: bool = False
SWM_SIGHTING_DEFAULT_CHANNELS: int = 12
SWM_SIGHTING_DECAY_FAST: float = math.exp(-1.0 / 100.0)  # tau = 5.0 s at POLICY_HZ = 20 Hz
SWM_SIGHTING_DECAY_SLOW: float = math.exp(-1.0 / 400.0)  # tau = 20.0 s at POLICY_HZ = 20 Hz


def swm_sighting_param_count(
    *,
    use_static: bool = SWM_SIGHTING_DEFAULT_USE_STATIC,
    channels: int = SWM_SIGHTING_DEFAULT_CHANNELS,
) -> int:
    """Exact closed-form parameter count of ``SpatialWorldModelHead.occ_sighting_*`` D4-iso CNN."""
    in_ch = (6 if bool(use_static) else 0) + SWM_SIGHTING_GRID_CHANNELS
    ch = int(channels)
    # _D4IsoConv2d(in_ch, ch, 3) + 3 * _D4IsoConv2d(ch, ch, 3) + Conv2d(ch, 1, 1, bias=False)
    return int((in_ch * ch * 3 + ch) + 3 * (ch * ch * 3 + ch) + ch)


class _D4IsoConv2d(nn.Module):
    """Exact D4-equivariant 3x3 dilated convolution via ``[center, edge, corner]`` weight tying."""

    def __init__(self, in_ch: int, out_ch: int, *, dilation: int = 1) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.padding = int(dilation)
        self.weight_cec = nn.Parameter(torch.empty(out_ch, in_ch, 3))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.normal_(self.weight_cec, std=1.0 / math.sqrt(float(in_ch) * 9.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, e, k = self.weight_cec[..., 0], self.weight_cec[..., 1], self.weight_cec[..., 2]
        row0 = torch.stack([k, e, k], dim=-1)
        row1 = torch.stack([e, c, e], dim=-1)
        kernel = torch.stack([row0, row1, row0], dim=-2)
        return F.conv2d(x, kernel, self.bias, padding=self.padding, dilation=self.dilation)


def step_entity_sighting_grid(
    prev_2ch: torch.Tensor,
    self_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    grid_size: int = 16,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    decay_fast: float = SWM_SIGHTING_DECAY_FAST,
    decay_slow: float = SWM_SIGHTING_DECAY_SLOW,
    clear_fov_mask: torch.Tensor | None = None,
    active_crop: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance strictly honest per-agent 2-timescale fading entity-sighting grid one tick.

    Layer-1 -> Layer-2 boundary: token coordinate splatting maps each agent's own
    ``(self_obs, tokens, token_mask)`` (zero privileged state, zero cross-agent pooling even under
    comms blackout) onto ``G x G`` cells clipped to ``[0, env_dim)^2``; ``prev_2ch`` fading decay
    and erasing from the generic boolean ``clear_fov_mask`` are pure Layer-2 game-agnostic state
    updates. When ``active_crop=True``, spans ``[0, env_dim)^2`` (default ``OBS_POS_SCALE`` = 64 m)
    instead of padded ``[0, MAP_W)^2`` — matching ``build_team_dynamic_overlay_grid``'s active crop.

    When ``clear_fov_mask`` (``(B, G*G)`` or ``(B, G, G)`` bool, True = clearly visible empty cell)
    is supplied, ``seen_fast`` / ``seen_slow`` are cleared on cells currently inside clear FOV
    that contain **no** currently visible enemy token (strictly D4-equivariant negative evidence).

    Returns:
      - ``next_2ch``: ``(B, 2, G, G)`` updated fading state ``[seen_fast, seen_slow]`` (caller
        zeros rows on ``done`` *after* reading ``grid_5ch`` so terminal ticks keep own sightings).
      - ``grid_5ch``: ``(B, 5, G, G)`` ``[seen_fast, seen_slow, seen_vis_now, ally_now, heard_sound]``.
    """
    bsz = int(self_obs.shape[0])
    g = int(grid_size)
    dev = self_obs.device
    so_f = self_obs.float()
    tk_f = tokens.to(device=dev, dtype=torch.float32)
    tm_f = token_mask.to(device=dev, dtype=torch.float32)
    k_tok = int(tk_f.shape[1])
    d_tok = int(tk_f.shape[2])
    if bsz == 0 or k_tok == 0 or d_tok < 16 or int(so_f.shape[-1]) < 9:
        z2 = torch.zeros((bsz, 2, g, g), device=dev, dtype=torch.float32)
        z5 = torch.zeros((bsz, SWM_SIGHTING_GRID_CHANNELS, g, g), device=dev, dtype=torch.float32)
        return z2, z5
    dims_t = _normalize_env_dims_torch(env_dims, (bsz,), device=dev)
    dim_m = (
        torch.full((bsz,), float(OBS_POS_SCALE), device=dev, dtype=torch.float32)
        if dims_t is None
        else dims_t.reshape(bsz).to(dtype=torch.float32).clamp(1.0, float(MAP_W))
    )
    scale = (float(g) / dim_m.unsqueeze(1)) if active_crop else (float(g) / float(MAP_W))
    ax = so_f[:, 0:1] * float(OBS_POS_SCALE)
    ay = so_f[:, 1:2] * float(OBS_POS_SCALE)
    alive = so_f[:, 8:9] > 0.5
    tx = ax + tk_f[:, :, 6] * 32.0
    ty = ay + tk_f[:, :, 7] * 32.0
    gx = torch.floor(tx * scale)
    gy = torch.floor(ty * scale)
    lim = dim_m.unsqueeze(1)
    valid = (
        (tm_f > 0.5)
        & alive
        & (tx >= 0.0)
        & (tx < lim)
        & (ty >= 0.0)
        & (ty < lim)
        & (gx >= 0.0)
        & (gx < float(g))
        & (gy >= 0.0)
        & (gy < float(g))
    )
    fidx = gy.clamp(0.0, float(g - 1)).long() * g + gx.clamp(0.0, float(g - 1)).long()
    z = torch.zeros_like(tx)
    is_en_vis = valid & (tk_f[:, :, 1] > 0.5)
    is_en_mem = valid & (tk_f[:, :, 2] > 0.5)
    en_mem_fresh = (1.0 - tk_f[:, :, 15]).clamp(0.0, 1.0)
    en_any = torch.where(is_en_vis, torch.ones_like(tx), torch.where(is_en_mem, en_mem_fresh, z))
    en_vis = torch.where(is_en_vis, torch.ones_like(tx), z)
    ally_v = torch.where(valid & (tk_f[:, :, 0] > 0.5), tk_f[:, :, 11].clamp(0.0, 1.0), z)
    snd_v = torch.where(valid & (tk_f[:, :, 4] > 0.5), tk_f[:, :, 15].clamp(0.0, 1.0), z)
    vals = torch.stack([en_any, en_vis, ally_v, snd_v], dim=1)  # (B, 4, K)
    idx4 = fidx.unsqueeze(1).expand(bsz, 4, k_tok)
    splat = torch.zeros((bsz, 4, g * g), device=dev, dtype=torch.float32)
    splat = splat.scatter_reduce(2, idx4, vals, reduce="amax", include_self=True).reshape(bsz, 4, g, g)
    prev_f = prev_2ch.to(device=dev, dtype=torch.float32)
    hit_now = splat[:, 0:1]
    seen_fast = torch.maximum(prev_f[:, 0:1] * float(decay_fast), hit_now)
    seen_slow = torch.maximum(prev_f[:, 1:2] * float(decay_slow), hit_now)
    if clear_fov_mask is not None:
        cf_b = clear_fov_mask.to(device=dev, dtype=torch.bool).reshape(bsz, 1, g, g)
        erase = cf_b & (splat[:, 1:2] <= 0.5)
        seen_fast = seen_fast.masked_fill(erase, 0.0)
        seen_slow = seen_slow.masked_fill(erase, 0.0)
    next_2ch = torch.cat([seen_fast, seen_slow], dim=1)
    grid_5ch = torch.cat([next_2ch, splat[:, 1:4]], dim=1)
    return next_2ch, grid_5ch


@torch.no_grad()
def unroll_entity_sighting_grid(
    init_2ch: torch.Tensor,
    self_obs_seq: torch.Tensor,
    tokens_seq: torch.Tensor,
    token_mask_seq: torch.Tensor,
    done_seq: torch.Tensor,
    *,
    grid_size: int = 16,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    clear_fov_seq: torch.Tensor | None = None,
    return_seq: bool = True,
    seq_dtype: torch.dtype | None = None,
    active_crop: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Unroll ``step_entity_sighting_grid`` over ``(T, B, ...)`` with post-emit ``done`` resets.

    Tick ``t`` keeps its own observations even when ``done_seq[t]`` is True, and the carry
    entering tick ``t + 1`` (or the next rollout update) is zeroed cleanly.
    """
    t_len = int(self_obs_seq.shape[0])
    bsz = int(self_obs_seq.shape[1])
    g = int(grid_size)
    dev = self_obs_seq.device
    carry = init_2ch.to(device=dev, dtype=torch.float32)
    out_dt = torch.float32 if seq_dtype is None else seq_dtype
    seq_out = (
        torch.empty((t_len, bsz, SWM_SIGHTING_GRID_CHANNELS, g, g), device=dev, dtype=out_dt)
        if return_seq
        else None
    )
    ed_t = _normalize_env_dims_torch(env_dims, (t_len, bsz), device=dev) if env_dims is not None else None
    for t in range(t_len):
        nxt, grid_t = step_entity_sighting_grid(
            carry,
            self_obs_seq[t],
            tokens_seq[t],
            token_mask_seq[t],
            grid_size=g,
            env_dims=(ed_t[t] if ed_t is not None else None),
            clear_fov_mask=(clear_fov_seq[t] if clear_fov_seq is not None else None),
            active_crop=active_crop,
        )
        if seq_out is not None:
            seq_out[t] = grid_t if grid_t.dtype == out_dt else grid_t.to(dtype=out_dt)
        keep = (~done_seq[t].to(device=dev, dtype=torch.bool)).float().view(bsz, 1, 1, 1)
        carry = nxt * keep
    return seq_out, carry


class EntitySightingTracker:
    """Shared Layer-1/Layer-2 per-team entity-sighting tracker for viewer & X-Ray parity.

    Reuses ``compute_static_solid_grid_torch(block_low_cover_clear=True)``,
    ``compute_low_cover_dilated_torch``, ``compute_honest_clear_fov_mask_torch(...,
    apply_prone_conceal_cap=True)``, and ``step_entity_sighting_grid`` so live inference
    and diagnostics match training/eval_v2 erasing and decay bit-for-bit.
    """

    def __init__(
        self,
        *,
        grid_size: int = 16,
        active_crop: bool = False,
        clear_fov: bool = True,
        decay_fast: float = SWM_SIGHTING_DECAY_FAST,
        decay_slow: float = SWM_SIGHTING_DECAY_SLOW,
    ) -> None:
        self.grid_size = int(grid_size)
        self.active_crop = bool(active_crop)
        self.clear_fov = bool(clear_fov)
        self.decay_fast = float(decay_fast)
        self.decay_slow = float(decay_slow)
        self._carry: torch.Tensor | None = None
        self._last_grid: torch.Tensor | None = None
        self._last_tick: int | None = None
        self._warned_no_static: bool = False
        self._static_cache_key: tuple[int, bool, tuple[int, ...], tuple[float, ...], bytes, str] | None = None
        self._solid_mask: torch.Tensor | None = None
        self._low_cover_dil: torch.Tensor | None = None

    @property
    def last_grid(self) -> torch.Tensor | None:
        return self._last_grid

    def reset(self) -> None:
        self._carry = None
        self._last_grid = None
        self._last_tick = None

    def _get_static_clear_masks(
        self,
        static_tiles: torch.Tensor | np.ndarray,
        env_dims: torch.Tensor | np.ndarray | float | int | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st_np = (
            static_tiles.detach().cpu().numpy().astype(np.uint8, copy=False)
            if isinstance(static_tiles, torch.Tensor)
            else np.asarray(static_tiles, dtype=np.uint8)
        )
        if st_np.ndim == 2:
            st_np = st_np[None, :, :]
        ed_tuple: tuple[float, ...]
        if env_dims is None:
            ed_tuple = ()
        elif isinstance(env_dims, (int, float)):
            ed_tuple = (round(float(env_dims), 3),)
        elif isinstance(env_dims, torch.Tensor):
            ed_tuple = tuple(round(float(v), 3) for v in env_dims.detach().cpu().reshape(-1).tolist())
        else:
            ed_tuple = tuple(round(float(v), 3) for v in np.asarray(env_dims).reshape(-1).tolist())
        digest = hashlib.blake2b(np.ascontiguousarray(st_np).tobytes(), digest_size=16).digest()
        key = (
            self.grid_size,
            self.active_crop,
            tuple(int(d) for d in st_np.shape),
            ed_tuple,
            digest,
            str(device),
        )
        if self._static_cache_key == key and self._solid_mask is not None and self._low_cover_dil is not None:
            return self._solid_mask, self._low_cover_dil
        st_t = torch.from_numpy(np.ascontiguousarray(st_np)).to(device=device, dtype=torch.uint8)
        ed_static: torch.Tensor | np.ndarray | float | int | None = env_dims
        if int(st_t.shape[0]) == 1 and len(ed_tuple) > 1:
            if len(set(ed_tuple)) != 1:
                raise ValueError(
                    f"Single-env static_tiles requires uniform env_dims, got {ed_tuple}"
                )
            ed_static = float(ed_tuple[0])
        solid_m = compute_static_solid_grid_torch(
            st_t,
            grid_size=self.grid_size,
            block_low_cover_clear=True,
            env_dims=ed_static,
            active_crop=self.active_crop,
        )
        lc_dil = compute_low_cover_dilated_torch(st_t)
        self._static_cache_key = key
        self._solid_mask = solid_m
        self._low_cover_dil = lc_dil
        return solid_m, lc_dil

    @torch.no_grad()
    def step(
        self,
        self_obs: torch.Tensor,
        ray_obs: torch.Tensor | None,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        static_tiles: torch.Tensor | np.ndarray | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        fov_deg: float | torch.Tensor = 100.0,
        vision_range: float | torch.Tensor | None = None,
        low_cover_env_idx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        tick: int | None = None,
    ) -> torch.Tensor:
        """Advance per-agent sighting grid one decision tick and return ``(B, 5, G, G)``.

        Callers must invoke ``reset()`` across round boundaries; repeating the same ``tick``
        is idempotent (guards duplicate calls on one tick without double-decaying).
        """
        bsz = int(self_obs.shape[0])
        g = self.grid_size
        dev = self_obs.device
        if (
            self._carry is None
            or self._carry.shape != (bsz, 2, g, g)
            or self._carry.device != dev
            or (tick is not None and self._last_tick is not None and int(tick) < self._last_tick)
        ):
            self._carry = torch.zeros((bsz, 2, g, g), device=dev, dtype=torch.float32)
            self._last_grid = None
            self._last_tick = None
        if tick is not None and self._last_tick is not None and int(tick) == self._last_tick and self._last_grid is not None:
            return self._last_grid

        cf_mask: torch.Tensor | None = None
        if self.clear_fov and bsz > 0:
            if static_tiles is None or ray_obs is None:
                if not self._warned_no_static:
                    warnings.warn(
                        "EntitySightingTracker(clear_fov=True) called without static_tiles or ray_obs; "
                        "skipping clear-FOV erasing.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._warned_no_static = True
            else:
                solid_m, lc_dil = self._get_static_clear_masks(static_tiles, env_dims, dev)
                n_st = int(lc_dil.shape[0])
                if low_cover_env_idx is None and n_st not in (1, bsz):
                    raise ValueError(
                        f"EntitySightingTracker static_tiles env dim {n_st} must be 1 or batch {bsz} "
                        "when low_cover_env_idx is None"
                    )
                env_idx = (
                    low_cover_env_idx
                    if low_cover_env_idx is not None
                    else (torch.zeros(bsz, device=dev, dtype=torch.long) if n_st == 1 else None)
                )
                solid_arg = (
                    solid_m[0]
                    if n_st == 1
                    else (solid_m[low_cover_env_idx.to(device=dev, dtype=torch.long)] if low_cover_env_idx is not None else solid_m)
                )
                cf_mask = compute_honest_clear_fov_mask_torch(
                    self_obs,
                    ray_obs,
                    solid_arg,
                    grid_size=g,
                    fov_deg=fov_deg,
                    vision_range=vision_range,
                    low_cover_dil=lc_dil,
                    low_cover_env_idx=env_idx,
                    apply_prone_conceal_cap=True,
                    env_dims=env_dims,
                    active_crop=self.active_crop,
                )
        nxt, grid_5ch = step_entity_sighting_grid(
            self._carry,
            self_obs,
            tokens,
            token_mask,
            grid_size=g,
            env_dims=env_dims,
            decay_fast=self.decay_fast,
            decay_slow=self.decay_slow,
            clear_fov_mask=cf_mask,
            active_crop=self.active_crop,
        )
        if done_mask is not None:
            keep = (~done_mask.to(device=dev, dtype=torch.bool)).float().view(bsz, 1, 1, 1)
            nxt = nxt * keep
        self._carry = nxt
        self._last_grid = grid_5ch
        self._last_tick = int(tick) if tick is not None else None
        return grid_5ch


def spatial_wm_param_count(
    d_model: int = 128,
    phys_dim: int = 32,
    opp_dim: int = 24,
    grid_size: int = 16,
    *,
    use_slam_obs: bool = False,
    use_spatial_mem: bool = False,
    use_swm_sighting_mem: bool = False,
    swm_sighting_use_static: bool = SWM_SIGHTING_DEFAULT_USE_STATIC,
    swm_sighting_channels: int = SWM_SIGHTING_DEFAULT_CHANNELS,
) -> int:
    """Exact closed-form parameter count of ``SpatialWorldModelHead``."""
    _ = int(grid_size)
    n_vis_out = 1 + len(SPATIAL_WM_VIS_HORIZONS)
    # Head 1: Strictly D4-Isotropic Multi-Scale Blueprint + Ego/Site Bilinear Query Decoder
    #   occ_trunk: Linear(d+opp, 96) + LN(96)
    #   occ_q_proj: Linear(96, 64) + occ_any_head: Linear(96, 1)
    #   occ_k_net: Linear(32, 64) + LN(64) + Linear(64, 64) + occ_k_bias: Linear(64, 1)
    p_occ = (
        (d_model + opp_dim) * 96 + 96 + 192
        + 96 * 64 + 64
        + 96 + 1
        + SPATIAL_WM_CELL_GEO_DIM * 64 + 64 + 128
        + 64 * 64 + 64
        + 64 + 1
    )
    # Head 2: ego_state_proj(d+phys->96) + ego_act_proj(24->96, no bias) + LN(96) + fc2(96->96) + LN(96) + out(96->4) + afford(d->8)
    p_ego = (
        (d_model + phys_dim) * 96 + 96
        + (ACTION_OH_DIM + len(SPATIAL_WM_EGO_HORIZONS)) * 96
        + 192
        + 96 * 96 + 96
        + 192
        + 96 * 4 + 4
        + d_model * 8 + 8
    )
    # Head 3: vis_net Linear(d+opp, 64) + LN(64) + Linear(64, 4)
    p_vis = (d_model + opp_dim) * 64 + 64 + 128 + 64 * n_vis_out + n_vis_out
    # Phase R4 additive zero-init residual branches
    p_r4 = 0
    if bool(use_slam_obs):
        # occ_slam_k: 5->32 + LN(32) + 32->64 (no bias)
        # occ_slam_bias: 5->16 + 16->1 (no bias)
        # occ_any_slam_res: 3->1 (no bias)
        # vis_slam_res: 30->32 + 32->4 (no bias)
        p_r4 += (
            (5 * 32 + 32 + 64 + 32 * 64)
            + (5 * 16 + 16 + 16 * 1)
            + (3 * 1)
            + (30 * 32 + 32 + 32 * n_vis_out)
        )
    if bool(use_spatial_mem):
        # occ_mem_k: 8->32 + LN(32) + 32->64 (no bias)
        # occ_mem_bias: 8->16 + 16->1 (no bias)
        # occ_any_mem_res: 4->1 (no bias)
        # vis_mem_res: 40->32 + 32->4 (no bias)
        p_r4 += (
            (8 * 32 + 32 + 64 + 32 * 64)
            + (8 * 16 + 16 + 16 * 1)
            + (4 * 1)
            + (40 * 32 + 32 + 32 * n_vis_out)
        )
    if bool(use_swm_sighting_mem):
        p_r4 += swm_sighting_param_count(
            use_static=swm_sighting_use_static,
            channels=swm_sighting_channels,
        )
    return int(p_occ + p_ego + p_vis + p_r4)


def _build_axis_overlap_weights(
    src_size: int,
    dst_size: int,
    dim_m: torch.Tensor,
    world_size: float | torch.Tensor,
) -> torch.Tensor:
    """Exact area-overlap matrix ``(N, dst_size, src_size)`` mapping ``[0, dim_m)`` to ``[0, world_size)``."""
    dev = dim_m.device
    d = dim_m.view(-1, 1, 1)
    ws = (
        world_size.to(device=dev, dtype=torch.float32).view(-1, 1, 1)
        if isinstance(world_size, torch.Tensor)
        else float(world_size)
    )
    s_idx = torch.arange(src_size, device=dev, dtype=torch.float32).view(1, 1, src_size)
    g_idx = torch.arange(dst_size, device=dev, dtype=torch.float32).view(1, dst_size, 1)
    src_cell = d / float(src_size)
    dst_cell = ws / float(dst_size)
    a = s_idx * src_cell
    b = a + src_cell
    u = g_idx * dst_cell
    v = u + dst_cell
    overlap = (torch.minimum(v, b) - torch.maximum(u, a)).clamp_min(0.0)
    return overlap * (1.0 / dst_cell)


def _resample_grid_to_world(
    grid_nchw: torch.Tensor,
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    lead: tuple[int, ...],
    dst_size: int,
    *,
    active_crop: bool = False,
    dst_world_dims: torch.Tensor | np.ndarray | float | int | None = None,
) -> torch.Tensor:
    """Area-average ``grid_nchw (N, C, S, S)`` over ``[0, dim)`` into ``(N, C, dst_size, dst_size)``.

    Maps onto ``[0, MAP_W) x [0, MAP_H)`` (zero-padding outside ``[0, dim)``) when
    ``active_crop=False``, or onto ``[0, dst_dim)^2`` (defaulting ``dst_dim`` to ``dim``) when
    ``active_crop=True``. Defaults ``env_dims=None`` to ``OBS_POS_SCALE`` (64 m).
    """
    bsz, _, src_h, src_w = grid_nchw.shape
    dims_t = _normalize_env_dims_torch(env_dims, lead, device=grid_nchw.device)
    if dims_t is None:
        dim_m = torch.full((bsz,), float(OBS_POS_SCALE), device=grid_nchw.device, dtype=torch.float32)
    else:
        dim_m = dims_t.reshape(bsz)
    if active_crop:
        dst_t = _normalize_env_dims_torch(dst_world_dims, lead, device=grid_nchw.device) if dst_world_dims is not None else None
        dst_m = dim_m if dst_t is None else dst_t.reshape(bsz)
        wx = _build_axis_overlap_weights(src_w, dst_size, dim_m, dst_m)
        wy = wx if src_h == src_w else _build_axis_overlap_weights(src_h, dst_size, dim_m, dst_m)
    else:
        wx = _build_axis_overlap_weights(src_w, dst_size, dim_m, float(MAP_W))
        wy = (
            wx
            if (src_h == src_w and MAP_H == MAP_W)
            else _build_axis_overlap_weights(src_h, dst_size, dim_m, float(MAP_H))
        )
    x_f = grid_nchw.float()
    return torch.matmul(wy.unsqueeze(1), torch.matmul(x_f, wx.transpose(-1, -2).unsqueeze(1)))


class SpatialWorldModelHead(nn.Module):
    """Phase R2 training-only spatial world-model heads (stripped at deploy -> 0 deployed params).

    Three complementary heads shaping ``[h_t, z_phys, z_opp]`` without adding any inference cost:
      1. ``OccupancyBeliefHead``: count-invariant ``G x G`` (default ``16x16``) occluded-enemy
         spatial occupancy distribution + calibrated ``P(M > 0)`` presence head on ``[h_t, z_opp]``.
      2. ``EgoMotionHead``: multi-step action-conditioned ego-motion ``(vel_x, vel_y, blocked, in_cover)``
         for ``k in (1, 2, 4)`` on ``[h_t, z_phys, act_bar_k, e_k]`` + 8-dir local swept-body
         traversability affordance head on ``h_t`` (zero privileged enemy info).
      3. ``VisibilityAuxHead``: ``P(in_enemy_los)`` + ``P(see_enemy_in_k)`` for ``k in (1, 4, 8)``
         on ``[h_t, z_opp]``.
    """

    def __init__(
        self,
        d_model: int = 128,
        phys_dim: int = 32,
        opp_dim: int = 24,
        grid_size: int = 16,
        *,
        use_slam_obs: bool = False,
        use_spatial_mem: bool = False,
        use_swm_sighting_mem: bool = False,
        swm_active_crop: bool = False,
        swm_sighting_clear_fov: bool = True,
        swm_sighting_use_static: bool = SWM_SIGHTING_DEFAULT_USE_STATIC,
        swm_sighting_channels: int = SWM_SIGHTING_DEFAULT_CHANNELS,
        occ_only: bool = False,
    ) -> None:
        super().__init__()
        if int(grid_size) not in (8, 16):
            raise ValueError(f"spatial_wm_grid must be 8 or 16, got {grid_size}")
        if int(swm_sighting_channels) < 1:
            raise ValueError(f"swm_sighting_channels must be >= 1, got {swm_sighting_channels}")
        self.d_model = int(d_model)
        self.phys_dim = int(phys_dim)
        self.opp_dim = int(opp_dim)
        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.n_ego_horizons = len(SPATIAL_WM_EGO_HORIZONS)
        self.n_vis_horizons = len(SPATIAL_WM_VIS_HORIZONS)
        self.use_slam_obs = bool(use_slam_obs)
        self.use_spatial_mem = bool(use_spatial_mem)
        self.use_swm_sighting_mem = bool(use_swm_sighting_mem)
        self.swm_active_crop = bool(swm_active_crop)
        self.swm_sighting_clear_fov = bool(swm_sighting_clear_fov)
        self.swm_sighting_use_static = bool(swm_sighting_use_static)
        self.swm_sighting_channels = int(swm_sighting_channels)
        self.occ_only = bool(occ_only)

        # 1. Strictly D4-Isotropic Multi-Scale Blueprint + Ego/Site Bilinear Spatial Query Occupancy Head
        #    Uses ONLY Honest-View ego pose + site A/B coords (self_obs) + isotropic multi-scale static
        #    map blueprint (zero raw map world coords or world-axis biases) for zero-shot held-out transfer!
        self.occ_trunk = nn.Sequential(
            _layer_init(nn.Linear(self.d_model + self.opp_dim, 96)),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.occ_q_proj = _layer_init(nn.Linear(96, 64))
        self.occ_any_head = _layer_init(nn.Linear(96, 1), std=0.05)
        self.occ_k_net = nn.Sequential(
            _layer_init(nn.Linear(SPATIAL_WM_CELL_GEO_DIM, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _layer_init(nn.Linear(64, 64)),
        )
        self.occ_k_bias = _layer_init(nn.Linear(64, 1), std=0.05)
        # Precomputed cell world centers in normalized [0, 1] map units: (C, 2)
        c_lin = (torch.arange(self.grid_size, dtype=torch.float32) + 0.5) / float(self.grid_size)
        cy_buf, cx_buf = torch.meshgrid(c_lin, c_lin, indexing="ij")
        self.register_buffer(
            "occ_cell_centers_norm",
            torch.stack([cx_buf.reshape(-1), cy_buf.reshape(-1)], dim=-1),
            persistent=False,
        )

        # 2. Action-conditioned multi-step ego-motion + 8-dir swept-body affordance
        # 3. Visibility / enemy-LOS auxiliary: [h_t, z_opp] -> [in_enemy_los, see_1, see_4, see_8]
        # Omitted when occ_only=True (deployed belief sidecar keeps occ_* verbatim with zero dead heads).
        if not self.occ_only:
            self.ego_state_proj: nn.Linear | None = _layer_init(nn.Linear(self.d_model + self.phys_dim, 96))
            self.ego_act_proj: nn.Linear | None = _layer_init(
                nn.Linear(ACTION_OH_DIM + self.n_ego_horizons, 96, bias=False)
            )
            self.ego_ln1: nn.LayerNorm | None = nn.LayerNorm(96)
            self.ego_fc2: nn.Linear | None = _layer_init(nn.Linear(96, 96))
            self.ego_ln2: nn.LayerNorm | None = nn.LayerNorm(96)
            self.ego_out: nn.Linear | None = _layer_init(nn.Linear(96, 4), std=0.05)
            self.ego_afford_head: nn.Linear | None = _layer_init(nn.Linear(self.d_model, 8), std=0.05)

            self.vis_net: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(self.d_model + self.opp_dim, 64)),
                nn.LayerNorm(64),
                nn.SiLU(),
                _layer_init(nn.Linear(64, 1 + self.n_vis_horizons), std=0.05),
            )
        else:
            self.ego_state_proj = None
            self.ego_act_proj = None
            self.ego_ln1 = None
            self.ego_fc2 = None
            self.ego_ln2 = None
            self.ego_out = None
            self.ego_afford_head = None
            self.vis_net = None

        # 4. Phase R4 additive zero-init residual branches (strictly at end of __init__ so legacy R3 RNG is bit-identical)
        if (not self.occ_only) and (self.use_slam_obs or self.use_spatial_mem):
            vis_offs = torch.tensor([-8.0, 0.0, 8.0], dtype=torch.float32)
            vfwd, vlat = torch.meshgrid(vis_offs, vis_offs, indexing="ij")
            self.register_buffer("vis_crop_offsets", torch.stack([vfwd, vlat], dim=-1), persistent=False)
        else:
            self.vis_crop_offsets = None

        if self.use_slam_obs:
            self.occ_slam_k: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(5, 32)),
                nn.LayerNorm(32),
                nn.SiLU(),
                nn.Linear(32, 64, bias=False),
            )
            nn.init.zeros_(self.occ_slam_k[-1].weight)
            self.occ_slam_bias: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(5, 16)),
                nn.SiLU(),
                nn.Linear(16, 1, bias=False),
            )
            nn.init.zeros_(self.occ_slam_bias[-1].weight)
            self.occ_any_slam_res: nn.Linear | None = nn.Linear(3, 1, bias=False)
            nn.init.zeros_(self.occ_any_slam_res.weight)
            if not self.occ_only:
                self.vis_slam_res: nn.Sequential | None = nn.Sequential(
                    _layer_init(nn.Linear(30, 32)),
                    nn.SiLU(),
                    nn.Linear(32, 1 + self.n_vis_horizons, bias=False),
                )
                nn.init.zeros_(self.vis_slam_res[-1].weight)
            else:
                self.vis_slam_res = None
        else:
            self.occ_slam_k = None
            self.occ_slam_bias = None
            self.occ_any_slam_res = None
            self.vis_slam_res = None

        if self.use_spatial_mem:
            self.occ_mem_k: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(8, 32)),
                nn.LayerNorm(32),
                nn.SiLU(),
                nn.Linear(32, 64, bias=False),
            )
            nn.init.zeros_(self.occ_mem_k[-1].weight)
            self.occ_mem_bias: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(8, 16)),
                nn.SiLU(),
                nn.Linear(16, 1, bias=False),
            )
            nn.init.zeros_(self.occ_mem_bias[-1].weight)
            self.occ_any_mem_res: nn.Linear | None = nn.Linear(4, 1, bias=False)
            nn.init.zeros_(self.occ_any_mem_res.weight)
            if not self.occ_only:
                self.vis_mem_res: nn.Sequential | None = nn.Sequential(
                    _layer_init(nn.Linear(40, 32)),
                    nn.SiLU(),
                    nn.Linear(32, 1 + self.n_vis_horizons, bias=False),
                )
                nn.init.zeros_(self.vis_mem_res[-1].weight)
            else:
                self.vis_mem_res = None
        else:
            self.occ_mem_k = None
            self.occ_mem_bias = None
            self.occ_any_mem_res = None
            self.vis_mem_res = None

        # 5. Tier-2 game-agnostic exact D4-equivariant fading entity-sighting dilated CNN residual
        #    (strictly at end of __init__ so legacy RNG is bit-identical; Single-Zero on out).
        #    Defaults to sighting-only 5-ch, 12 hidden channels (1,536 params): Cycle-10 LOMO CV
        #    and 3-seed held-out tests proved static terrain st_6 inside the 17x17 RF CNN memorized
        #    training layouts (+0.31 to +0.59 nats pool8 overfit). Legacy (use_static=True, ch=24)
        #    remains supported for loading Cycle 4-9 checkpoints and sidecars.
        if self.use_swm_sighting_mem:
            _sg_in_ch = (6 if self.swm_sighting_use_static else 0) + SWM_SIGHTING_GRID_CHANNELS
            _sg_ch = self.swm_sighting_channels
            self.occ_sighting_in: _D4IsoConv2d | None = _D4IsoConv2d(_sg_in_ch, _sg_ch, dilation=1)
            self.occ_sighting_c1: _D4IsoConv2d | None = _D4IsoConv2d(_sg_ch, _sg_ch, dilation=1)
            self.occ_sighting_c2: _D4IsoConv2d | None = _D4IsoConv2d(_sg_ch, _sg_ch, dilation=2)
            self.occ_sighting_c3: _D4IsoConv2d | None = _D4IsoConv2d(_sg_ch, _sg_ch, dilation=4)
            self.occ_sighting_out: nn.Conv2d | None = nn.Conv2d(_sg_ch, 1, kernel_size=1, bias=False)
            nn.init.zeros_(self.occ_sighting_out.weight)
        else:
            self.occ_sighting_in = None
            self.occ_sighting_c1 = None
            self.occ_sighting_c2 = None
            self.occ_sighting_c3 = None
            self.occ_sighting_out = None

    def _extract_slam_occ_feats(
        self,
        slam_obs: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-cell 5-ch SLAM feats ``(*lead, C, 5)`` and global 3-ch mean (D4-equivariant within ``[0, dim)^2``).

        Resamples ``slam_obs`` from its writer frame ``[0, dim)`` (default ``OBS_POS_SCALE`` = 64 m)
        onto the ``MAP_W x MAP_H`` occupancy grid, zero-padding outside ``[0, dim)``.
        """
        lead = slam_obs.shape[:-3]
        bsz = int(math.prod(lead)) if lead else 1
        slam_nchw = slam_obs.reshape(bsz, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS).permute(0, 3, 1, 2).float()
        slam_g = _resample_grid_to_world(
            slam_nchw, env_dims, lead, self.grid_size, active_crop=self.swm_active_crop
        )
        p3 = F.avg_pool2d(slam_g[:, :2], kernel_size=3, stride=1, padding=1)  # (N, 2, G, G)
        feat5 = torch.cat([slam_g, p3], dim=1)  # (N, 5, G, G)
        cell5 = feat5.permute(0, 2, 3, 1).reshape(*lead, self.num_cells, 5).to(dtype=out_dtype)
        gmean3 = slam_nchw.mean(dim=(-2, -1)).reshape(*lead, SLAM_CHANNELS).to(dtype=out_dtype)
        return cell5, gmean3

    def _extract_mem_occ_feats(
        self,
        spatial_mem: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        dst_world_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-cell 8-ch memory feats ``(*lead, C, 8)`` and global 4-ch mean (D4-equivariant within ``[0, dim)^2``).

        Resamples ``spatial_mem`` from its writer frame ``[0, dim)`` (default ``OBS_POS_SCALE`` = 64 m)
        onto the ``MAP_W x MAP_H`` occupancy grid, zero-padding outside ``[0, dim)``.
        """
        if (
            spatial_mem.ndim >= 3
            and spatial_mem.shape[-2] == SPATIAL_MEM_GRID
            and spatial_mem.shape[-3] == SPATIAL_MEM_GRID
        ):
            lead = spatial_mem.shape[:-3]
        else:
            lead = spatial_mem.shape[:-2]
        bsz = int(math.prod(lead)) if lead else 1
        mem_8 = (
            spatial_mem.reshape(bsz, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID, SPATIAL_MEM_DIM)
            .permute(0, 3, 1, 2)
            .float()
        )
        mem_g = _resample_grid_to_world(
            mem_8,
            env_dims,
            lead,
            self.grid_size,
            active_crop=self.swm_active_crop,
            dst_world_dims=dst_world_dims,
        )
        mem_p3 = F.avg_pool2d(mem_g, kernel_size=3, stride=1, padding=1)
        mem_cat = torch.cat([mem_g, mem_p3], dim=1)  # (N, 8, G, G)
        cell8 = mem_cat.permute(0, 2, 3, 1).reshape(*lead, self.num_cells, 2 * SPATIAL_MEM_DIM).to(dtype=out_dtype)
        gmean4 = mem_8.mean(dim=(-2, -1)).reshape(*lead, SPATIAL_MEM_DIM).to(dtype=out_dtype)
        return cell8, gmean4

    def _sample_ego_vis_crop(
        self,
        grid_nchw: torch.Tensor,
        self_obs: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Sample heading-aligned 3x3 ego crop at ``{-8, 0, +8}m`` + global channel mean.

        Args:
            env_dims: optional per-env writer extent in meters (64/96/112/128). Defaults to
                ``OBS_POS_SCALE`` (64 m) to match ``SpatialGridMemory``'s default frame and
                maps 0..9 ``slam_obs``; pass ``ts_map_logical_dim`` for ``slam_obs`` on
                96/112/128 m maps and the matching extent when ``spatial_mem`` is written
                with ``env_dims``.
        """
        bsz, n_ch = grid_nchw.shape[0], grid_nchw.shape[1]
        if self_obs is None:
            lead: tuple[int, ...] = (bsz,)
            ego_x_n = torch.full((bsz,), 0.5, device=grid_nchw.device, dtype=torch.float32)
            ego_y_n = torch.full((bsz,), 0.5, device=grid_nchw.device, dtype=torch.float32)
            ca = torch.ones((bsz,), device=grid_nchw.device, dtype=torch.float32)
            sa = torch.zeros((bsz,), device=grid_nchw.device, dtype=torch.float32)
        else:
            lead = tuple(self_obs.shape[:-1]) if self_obs.ndim >= 2 else ()
            so_flat = self_obs.reshape(bsz, self_obs.shape[-1])
            ego_x_n = so_flat[:, 0].float()
            ego_y_n = so_flat[:, 1].float()
            ca_raw = so_flat[:, 4].float()
            sa_raw = so_flat[:, 5].float()
            h_norm = torch.hypot(ca_raw, sa_raw).clamp_min(1e-6)
            ca = ca_raw / h_norm
            sa = sa_raw / h_norm

        assert self.vis_crop_offsets is not None
        fwd = self.vis_crop_offsets[..., 0]  # (3, 3)
        lat = self.vis_crop_offsets[..., 1]  # (3, 3)
        dx_m = fwd.unsqueeze(0) * ca.view(bsz, 1, 1) - lat.unsqueeze(0) * sa.view(bsz, 1, 1)
        dy_m = fwd.unsqueeze(0) * sa.view(bsz, 1, 1) + lat.unsqueeze(0) * ca.view(bsz, 1, 1)
        dims_t = _normalize_env_dims_torch(env_dims, lead, device=grid_nchw.device)
        if dims_t is None:
            inv64 = 1.0 / float(OBS_POS_SCALE)
            wx_n = ego_x_n.view(bsz, 1, 1) + dx_m * inv64
            wy_n = ego_y_n.view(bsz, 1, 1) + dy_m * inv64
        else:
            dims_v = dims_t.reshape(bsz, 1, 1)
            if self_obs is None:
                wx_n = ego_x_n.view(bsz, 1, 1) + dx_m / dims_v
                wy_n = ego_y_n.view(bsz, 1, 1) + dy_m / dims_v
            else:
                pos_scale = float(OBS_POS_SCALE)
                wx_n = (ego_x_n.view(bsz, 1, 1) * pos_scale + dx_m) / dims_v
                wy_n = (ego_y_n.view(bsz, 1, 1) * pos_scale + dy_m) / dims_v
        grid = torch.stack([2.0 * wx_n - 1.0, 2.0 * wy_n - 1.0], dim=-1)  # (B, 3, 3, 2)
        sampled = F.grid_sample(
            grid_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (B, C, 3, 3)
        gmean = grid_nchw.mean(dim=(-2, -1))  # (B, C)
        return torch.cat([sampled.reshape(bsz, 9 * n_ch), gmean], dim=-1).to(dtype=out_dtype)

    def _build_cell_geo_feats(
        self,
        self_obs: torch.Tensor,
        cell_static_feats: torch.Tensor | None = None,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Build 32-dim strictly D4-invariant cell features ``(..., C, 32)`` from Honest-View ``self_obs`` + static blueprint."""
        so = self_obs.float()
        cell_xy = self.occ_cell_centers_norm.to(device=so.device, dtype=torch.float32)  # (C, 2)
        view_c = (1,) * (so.ndim - 1) + (self.num_cells,)
        u_c = cell_xy[:, 0].view(view_c)
        v_c = cell_xy[:, 1].view(view_c)
        if self.swm_active_crop:
            dims_t = _normalize_env_dims_torch(env_dims, tuple(so.shape[:-1]), device=so.device)
            dim_m = (
                torch.full((*so.shape[:-1], 1), float(OBS_POS_SCALE), device=so.device, dtype=torch.float32)
                if dims_t is None
                else dims_t.to(dtype=torch.float32).clamp(1.0, float(MAP_W)).unsqueeze(-1)
            )
            span_x_n = dim_m / float(MAP_W)
            span_y_n = dim_m / float(MAP_H)
            cx = u_c * span_x_n
            cy = v_c * span_y_n
        else:
            span_x_n = 1.0
            span_y_n = 1.0
            cx = u_c
            cy = v_c

        scale_x = float(OBS_POS_SCALE) / float(MAP_W)
        scale_y = float(OBS_POS_SCALE) / float(MAP_H)
        ego_x = so[..., 0:1] * scale_x
        ego_y = so[..., 1:2] * scale_y
        ca = so[..., 4:5]
        sa = so[..., 5:6]
        is_red = so[..., 9:10] > 0.5  # self_obs[9] == team (0=Blue, 1=Red)
        sa_x = ego_x + so[..., 17:18] * scale_x
        sa_y = ego_y + so[..., 18:19] * scale_y
        sb_x = ego_x + so[..., 20:21] * scale_x
        sb_y = ego_y + so[..., 21:22] * scale_y
        armed_a = so[..., 23:24]
        armed_b = so[..., 24:25]

        # 1. Ego heading-frame polar/relative coordinates (strictly rotation-invariant!)
        dx_e = cx - ego_x
        dy_e = cy - ego_y
        dist_e = torch.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-6)
        fwd_e = dx_e * ca + dy_e * sa
        lat_e = -dx_e * sa + dy_e * ca
        cos_e = fwd_e / dist_e.clamp_min(1e-3)
        rbf_e_near = torch.exp(-dist_e * 8.0)
        rbf_e_mid = torch.exp(-dist_e * 3.2)

        # 2. Site A / Site B distances & proximity kernels
        dist_a = torch.sqrt((cx - sa_x).pow(2) + (cy - sa_y).pow(2) + 1e-6)
        dist_b = torch.sqrt((cx - sb_x).pow(2) + (cy - sb_y).pow(2) + 1e-6)
        min_ab = torch.minimum(dist_a, dist_b)
        dist_armed = torch.where(
            armed_a > 0.5, dist_a, torch.where(armed_b > 0.5, dist_b, min_ab)
        )
        rbf_min_ab = torch.exp(-min_ab * 6.0)
        rbf_arm = torch.exp(-dist_armed * 6.0)

        # 3. Honest-View static blueprint (14 channels) with team-canonicalized own/enemy spawn
        if cell_static_feats is not None:
            csf = cell_static_feats.to(device=so.device, dtype=torch.float32)
            walk_f = csf[..., 0]
            open_f = csf[..., 1]
            cover_f = csf[..., 2]
            sb_f, sr_f = csf[..., 3], csf[..., 4]
            site_a_f, site_b_f = csf[..., 5], csf[..., 6]
            walk_3, cover_3 = csf[..., 7], csf[..., 8]
            sb_3, sr_3 = csf[..., 9], csf[..., 10]
            walk_7 = csf[..., 11]
            sb_7, sr_7 = csf[..., 12], csf[..., 13]

            own_sp_f = torch.where(is_red, sr_f, sb_f)
            en_sp_f = torch.where(is_red, sb_f, sr_f)
            own_sp_3 = torch.where(is_red, sr_3, sb_3)
            en_sp_3 = torch.where(is_red, sb_3, sr_3)
            own_sp_7 = torch.where(is_red, sr_7, sb_7)
            en_sp_7 = torch.where(is_red, sb_7, sr_7)

            # Canonical D4-invariant map frame from static spawn centroids oriented toward Site A
            esum = en_sp_f.sum(dim=-1, keepdim=True)
            osum = own_sp_f.sum(dim=-1, keepdim=True)
            has_sp = (esum > 1e-4) & (osum > 1e-4)
            esx = torch.where(has_sp, (en_sp_f * cx).sum(dim=-1, keepdim=True) / esum.clamp_min(1e-4), span_x_n - ego_x)
            esy = torch.where(has_sp, (en_sp_f * cy).sum(dim=-1, keepdim=True) / esum.clamp_min(1e-4), span_y_n - ego_y)
            osx = torch.where(has_sp, (own_sp_f * cx).sum(dim=-1, keepdim=True) / osum.clamp_min(1e-4), ego_x)
            osy = torch.where(has_sp, (own_sp_f * cy).sum(dim=-1, keepdim=True) / osum.clamp_min(1e-4), ego_y)
        else:
            ones = torch.ones_like(dx_e)
            zeros = torch.zeros_like(dx_e)
            walk_f = open_f = walk_3 = walk_7 = ones
            cover_f = own_sp_f = en_sp_f = site_a_f = site_b_f = zeros
            cover_3 = own_sp_3 = en_sp_3 = own_sp_7 = en_sp_7 = zeros
            esx, esy = span_x_n - ego_x, span_y_n - ego_y
            osx, osy = ego_x, ego_y

        dist_esp = torch.sqrt((cx - esx).pow(2) + (cy - esy).pow(2) + 1e-6)
        rbf_esp = torch.exp(-dist_esp * 4.0)
        dist_osp = torch.sqrt((cx - osx).pow(2) + (cy - osy).pow(2) + 1e-6)

        vx = esx - osx
        vy = esy - osy
        vl = torch.sqrt(vx * vx + vy * vy + 1e-6)
        ux = vx / vl
        uy = vy / vl
        px_raw = -uy
        py_raw = ux
        mid_x = 0.5 * (osx + esx)
        mid_y = 0.5 * (osy + esy)
        sa_perp = (sa_x - mid_x) * px_raw + (sa_y - mid_y) * py_raw
        sgn_a = torch.where(sa_perp >= 0.0, torch.ones_like(sa_perp), -torch.ones_like(sa_perp))
        dmx = cx - mid_x
        dmy = cy - mid_y
        front = dmx * ux + dmy * uy
        front_perp = (dmx * px_raw + dmy * py_raw) * sgn_a
        border_d = (torch.minimum(torch.minimum(u_c, 1.0 - u_c), torch.minimum(v_c, 1.0 - v_c)) * 2.0).expand_as(dx_e)

        return torch.stack(
            [
                walk_f,
                open_f,
                cover_f,
                own_sp_f,
                en_sp_f,
                site_a_f,
                site_b_f,
                walk_3,
                cover_3,
                own_sp_3,
                en_sp_3,
                walk_7,
                own_sp_7,
                en_sp_7,
                dist_e,
                fwd_e,
                lat_e,
                cos_e,
                rbf_e_near,
                rbf_e_mid,
                dist_a,
                dist_b,
                min_ab,
                dist_armed,
                rbf_min_ab,
                rbf_arm,
                dist_esp,
                rbf_esp,
                dist_osp,
                front,
                front_perp,
                border_d,
            ],
            dim=-1,
        )

    def predict_occupancy_logits(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        cell_static_feats: torch.Tensor | None = None,
        *,
        slam_obs: torch.Tensor | None = None,
        spatial_mem: torch.Tensor | None = None,
        sighting_grid: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        mem_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(occ_logits [..., G*G], occ_any_logit [...])`` via D4-isotropic multi-scale spatial query.

        ``env_dims`` sets the ``slam_obs`` logical map dim (m) and ``mem_dims`` sets the
        ``spatial_mem`` writer extent (m). Both independently default to ``OBS_POS_SCALE``
        (64 m) when ``None`` so callers using default 64 m ``SpatialGridMemory`` can pass
        ``env_dims`` alone for ``slam_obs`` without shifting memory overlays.
        """
        feat = self.occ_trunk(torch.cat([h_t, z_opp], dim=-1))
        occ_any = self.occ_any_head(feat).squeeze(-1)
        q_ctx = self.occ_q_proj(feat)  # (..., 64)
        if self_obs is None:
            so_in = h_t.new_zeros((*h_t.shape[:-1], SELF_OBS_DIM))
            if self.swm_active_crop:
                dims_d = _normalize_env_dims_torch(env_dims, tuple(h_t.shape[:-1]), device=h_t.device)
                dm_d = (
                    torch.full(h_t.shape[:-1], float(OBS_POS_SCALE), device=h_t.device, dtype=torch.float32)
                    if dims_d is None
                    else dims_d.to(dtype=torch.float32).clamp(1.0, float(MAP_W))
                )
                so_in[..., 0] = (0.5 * dm_d / float(OBS_POS_SCALE)).to(dtype=so_in.dtype)
                so_in[..., 1] = (0.5 * dm_d / float(OBS_POS_SCALE)).to(dtype=so_in.dtype)
            else:
                so_in[..., 0] = 0.5 * float(MAP_W) / float(OBS_POS_SCALE)
                so_in[..., 1] = 0.5 * float(MAP_H) / float(OBS_POS_SCALE)
            so_in[..., 4] = 1.0
        else:
            so_in = self_obs
        cell_geo = self._build_cell_geo_feats(
            so_in, cell_static_feats=cell_static_feats, env_dims=env_dims
        ).to(dtype=q_ctx.dtype)
        k_cell = self.occ_k_net(cell_geo)  # (..., C, 64)

        bias_extra: torch.Tensor | None = None
        if self.use_slam_obs and self.occ_slam_k is not None and slam_obs is not None:
            assert self.occ_slam_bias is not None and self.occ_any_slam_res is not None
            slam_cell5, slam_gmean = self._extract_slam_occ_feats(
                slam_obs, q_ctx.dtype, env_dims=env_dims
            )
            k_cell = k_cell + self.occ_slam_k(slam_cell5)
            b_s = self.occ_slam_bias(slam_cell5).squeeze(-1)
            bias_extra = b_s if bias_extra is None else (bias_extra + b_s)
            occ_any = occ_any + self.occ_any_slam_res(slam_gmean).squeeze(-1)
        if self.use_spatial_mem and self.occ_mem_k is not None and spatial_mem is not None:
            assert self.occ_mem_bias is not None and self.occ_any_mem_res is not None
            mem_cell8, mem_gmean = self._extract_mem_occ_feats(
                spatial_mem, q_ctx.dtype, env_dims=mem_dims, dst_world_dims=env_dims
            )
            k_cell = k_cell + self.occ_mem_k(mem_cell8)
            b_m = self.occ_mem_bias(mem_cell8).squeeze(-1)
            bias_extra = b_m if bias_extra is None else (bias_extra + b_m)
            occ_any = occ_any + self.occ_any_mem_res(mem_gmean).squeeze(-1)

        occ_logits = (
            (k_cell * q_ctx.unsqueeze(-2)).sum(dim=-1) * (1.0 / math.sqrt(64.0))
            + self.occ_k_bias(k_cell).squeeze(-1)
        )
        if bias_extra is not None:
            occ_logits = occ_logits + bias_extra
        if (
            self.use_swm_sighting_mem
            and self.occ_sighting_in is not None
            and self.occ_sighting_c1 is not None
            and self.occ_sighting_c2 is not None
            and self.occ_sighting_c3 is not None
            and self.occ_sighting_out is not None
            and sighting_grid is not None
            and ((not self.swm_sighting_use_static) or cell_static_feats is not None)
        ):
            lead = occ_logits.shape[:-1]
            bsz_s = int(math.prod(lead)) if lead else 1
            g = self.grid_size
            sg_5 = sighting_grid.reshape(bsz_s, SWM_SIGHTING_GRID_CHANNELS, g, g).to(
                device=occ_logits.device, dtype=q_ctx.dtype
            )
            if self.swm_sighting_use_static:
                assert cell_static_feats is not None
                # Legacy team-canonicalized static terrain (6 ch): [walk, cover, own_sp, en_sp, site_a, site_b]
                csf_6 = cell_static_feats.reshape(bsz_s, self.num_cells, -1).to(
                    device=occ_logits.device, dtype=q_ctx.dtype
                )
                is_red_s = (so_in[..., 9] > 0.5).reshape(bsz_s, 1)
                own_sp_s = torch.where(is_red_s, csf_6[..., 4], csf_6[..., 3])
                en_sp_s = torch.where(is_red_s, csf_6[..., 3], csf_6[..., 4])
                st_6 = torch.stack(
                    [csf_6[..., 0], csf_6[..., 2], own_sp_s, en_sp_s, csf_6[..., 5], csf_6[..., 6]],
                    dim=1,
                ).reshape(bsz_s, 6, g, g)
                x_in_s = torch.cat([st_6, sg_5], dim=1)
            else:
                x_in_s = sg_5
            x_s = F.silu(self.occ_sighting_in(x_in_s))
            x_s = x_s + F.silu(self.occ_sighting_c1(x_s))
            x_s = x_s + F.silu(self.occ_sighting_c2(x_s))
            x_s = x_s + F.silu(self.occ_sighting_c3(x_s))
            occ_res_s = self.occ_sighting_out(x_s).reshape(*lead, self.num_cells)
            occ_logits = occ_logits + occ_res_s
        return occ_logits, occ_any

    def predict_occupancy_probs(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        solid_mask: torch.Tensor | None = None,
        cell_static_feats: torch.Tensor | None = None,
        *,
        slam_obs: torch.Tensor | None = None,
        spatial_mem: torch.Tensor | None = None,
        sighting_grid: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        mem_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fp32 ``(probs [..., G*G], any_prob [...])``; masks ``solid_mask`` iff provided.

        ``env_dims`` (``slam_obs`` logical map dim) and ``mem_dims`` (``spatial_mem`` writer extent)
        both independently default to ``OBS_POS_SCALE`` (64 m) when ``None``.
        """
        occ_logits, occ_any = self.predict_occupancy_logits(
            h_t,
            z_opp,
            self_obs=self_obs,
            cell_static_feats=cell_static_feats,
            slam_obs=slam_obs,
            spatial_mem=spatial_mem,
            sighting_grid=sighting_grid,
            env_dims=env_dims,
            mem_dims=mem_dims,
        )
        logits_f = occ_logits.float()
        if solid_mask is not None:
            sm = solid_mask.to(device=logits_f.device, dtype=torch.bool)
            eff_solid = sm & (~sm.all(dim=-1, keepdim=True))
            logits_f = logits_f.masked_fill(eff_solid, -1e9)
        probs = F.softmax(logits_f, dim=-1)
        any_prob = torch.sigmoid(occ_any.float())
        return probs, any_prob

    def predict_ego_state_feat(self, h_t: torch.Tensor, z_phys: torch.Tensor) -> torch.Tensor:
        if self.occ_only or self.ego_state_proj is None:
            raise RuntimeError("predict_ego_state_feat unavailable on occ_only SpatialWorldModelHead")
        return self.ego_state_proj(torch.cat([h_t, z_phys], dim=-1))

    def predict_ego_from_feat(
        self,
        state_feat: torch.Tensor,
        act_bar_k: torch.Tensor,
        horizon_idx: int,
    ) -> torch.Tensor:
        """Predict ``[vel_x, vel_y, blocked_logit, cover_logit]`` for horizon index ``horizon_idx``."""
        if (
            self.occ_only
            or self.ego_act_proj is None
            or self.ego_ln1 is None
            or self.ego_fc2 is None
            or self.ego_ln2 is None
            or self.ego_out is None
        ):
            raise RuntimeError("predict_ego_from_feat unavailable on occ_only SpatialWorldModelHead")
        h_oh = state_feat.new_zeros((*act_bar_k.shape[:-1], self.n_ego_horizons))
        h_oh[..., int(horizon_idx)] = 1.0
        act_in = torch.cat([act_bar_k.to(state_feat.dtype), h_oh], dim=-1)
        u = F.silu(self.ego_ln1(state_feat + self.ego_act_proj(act_in)))
        u = F.silu(self.ego_ln2(self.ego_fc2(u)))
        return self.ego_out(u)

    def predict_ego_affordance(self, h_t: torch.Tensor) -> torch.Tensor:
        """Predict 8-dir aim-relative 0.25m swept-body blockedness logits ``(..., 8)``."""
        if self.occ_only or self.ego_afford_head is None:
            raise RuntimeError("predict_ego_affordance unavailable on occ_only SpatialWorldModelHead")
        return self.ego_afford_head(h_t)

    def predict_visibility_logits(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        *,
        self_obs: torch.Tensor | None = None,
        slam_obs: torch.Tensor | None = None,
        spatial_mem: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        mem_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Return ``(..., 4)`` logits ``[in_enemy_los, see_in_1, see_in_4, see_in_8]``.

        ``env_dims`` sets the ``slam_obs`` logical map dim (m) and ``mem_dims`` sets the
        ``spatial_mem`` writer extent (m). Both independently default to ``OBS_POS_SCALE`` (64 m).
        """
        if self.occ_only or self.vis_net is None:
            raise RuntimeError("predict_visibility_logits unavailable on occ_only SpatialWorldModelHead")
        out = self.vis_net(torch.cat([h_t, z_opp], dim=-1))
        lead = tuple(h_t.shape[:-1])
        bsz = int(math.prod(lead)) if lead else 1
        if self.use_slam_obs and self.vis_slam_res is not None and slam_obs is not None:
            slam_nchw = slam_obs.reshape(bsz, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS).permute(0, 3, 1, 2).float()
            slam_dims_t = _normalize_env_dims_torch(env_dims, lead, device=h_t.device)
            slam_dims_flat = slam_dims_t.reshape(bsz) if slam_dims_t is not None else None
            vis_s_in = self._sample_ego_vis_crop(slam_nchw, self_obs, out.dtype, env_dims=slam_dims_flat)
            out = out + self.vis_slam_res(vis_s_in).reshape(*lead, 1 + self.n_vis_horizons)
        if self.use_spatial_mem and self.vis_mem_res is not None and spatial_mem is not None:
            mem_nchw = (
                spatial_mem.reshape(bsz, SPATIAL_MEM_GRID, SPATIAL_MEM_GRID, SPATIAL_MEM_DIM)
                .permute(0, 3, 1, 2)
                .float()
            )
            mem_dims_t = _normalize_env_dims_torch(mem_dims, lead, device=h_t.device)
            mem_dims_flat = mem_dims_t.reshape(bsz) if mem_dims_t is not None else None
            vis_m_in = self._sample_ego_vis_crop(mem_nchw, self_obs, out.dtype, env_dims=mem_dims_flat)
            out = out + self.vis_mem_res(vis_m_in).reshape(*lead, 1 + self.n_vis_horizons)
        return out

    @torch.no_grad()
    def extract_top_k_ghosts(
        self,
        probs: torch.Tensor,
        ego_xy_norm: torch.Tensor,
        *,
        k: int = 3,
        min_dist_m: float | torch.Tensor = 4.0,
        any_prob: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Extract top-K ``(rel_x, rel_y, conf)`` peaks with greedy spatial NMS from ``probs (..., G*G)``."""
        orig_shape = probs.shape[:-1]
        p_flat = probs.detach().float().reshape(-1, self.num_cells).clone()
        ego_flat = ego_xy_norm.detach().float().reshape(-1, 2)
        n_rows = p_flat.shape[0]
        g = self.grid_size
        device = p_flat.device

        if self.swm_active_crop:
            dims_t = _normalize_env_dims_torch(env_dims, orig_shape, device=device)
            dim_m = (
                torch.full((n_rows,), float(OBS_POS_SCALE), device=device, dtype=torch.float32)
                if dims_t is None
                else dims_t.reshape(n_rows).to(dtype=torch.float32).clamp(1.0, float(MAP_W))
            )
            u_lin = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) / float(g)
            gy_u, gx_u = torch.meshgrid(u_lin, u_lin, indexing="ij")
            unit_xy = torch.stack([gx_u.reshape(-1), gy_u.reshape(-1)], dim=-1)  # (C, 2)
            cell_xy_n = unit_xy.unsqueeze(0) * dim_m.view(n_rows, 1, 1)  # (N, C, 2) in meters
            row_idx = torch.arange(n_rows, device=device, dtype=torch.long)
        else:
            cell_m = float(MAP_W) / float(g)
            cy = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) * cell_m
            cx = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) * cell_m
            gy_grid, gx_grid = torch.meshgrid(cy, cx, indexing="ij")
            cell_xy = torch.stack([gx_grid.reshape(-1), gy_grid.reshape(-1)], dim=-1)  # (C, 2)
            cell_xy_n = cell_xy.unsqueeze(0)
            row_idx = None

        out_rel = torch.zeros((n_rows, k, 2), device=device, dtype=torch.float32)
        out_conf = torch.zeros((n_rows, k, 1), device=device, dtype=torch.float32)
        if isinstance(min_dist_m, torch.Tensor):
            md_t = min_dist_m.to(device=device, dtype=torch.float32).reshape(n_rows, 1)
            min_d2: float | torch.Tensor = md_t * md_t
        else:
            min_d2 = float(min_dist_m) * float(min_dist_m)
        scale_any = (
            any_prob.detach().float().reshape(n_rows)
            if any_prob is not None
            else torch.ones((n_rows,), device=device, dtype=torch.float32)
        )
        # Scale cell probability by local peak mass (sum within NMS radius) so confidence is meaningful in [0, 1].
        for slot in range(k):
            peak_val, peak_idx = p_flat.max(dim=-1)  # (N,)
            peak_xy = (
                cell_xy_n[row_idx, peak_idx]
                if row_idx is not None
                else cell_xy[peak_idx]
            )  # (N, 2) in meters
            d2 = ((cell_xy_n - peak_xy.unsqueeze(1)) ** 2).sum(dim=-1)  # (N, C)
            near = d2 <= min_d2
            local_mass = (p_flat * near.float()).sum(dim=-1)
            rel_xy = ((peak_xy / float(OBS_POS_SCALE)) - ego_flat).clamp(-2.0, 2.0)
            out_rel[:, slot, :] = rel_xy
            out_conf[:, slot, 0] = (local_mass * scale_any).clamp(0.0, 1.0)
            p_flat = p_flat.masked_fill(near, 0.0)

        out = torch.cat([out_rel, out_conf], dim=-1)
        return out.reshape(*orig_shape, k, 3)


@torch.no_grad()
def extract_spatial_wm_targets(
    static_tiles_env: torch.Tensor,
    global_state: torch.Tensor,
    self_obs: torch.Tensor,
    ray_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    done: torch.Tensor,
    alive: torch.Tensor,
    team_ids: torch.Tensor,
    stream_to_env: torch.Tensor,
    *,
    team_size: int,
    grid_size: int = 16,
    time_chunk: int = 4,
    include_expanded_cell_sf: bool = False,
    include_dynamic_agents: bool = False,
    live_tiles_env: torch.Tensor | None = None,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    active_crop: bool = False,
) -> dict[str, torch.Tensor]:
    """GPU-vectorized target extraction for Phase R2 ``SpatialWorldModelHead`` (zero host sync).

    Computes all privileged training-only targets once per JEPA update outside PPO epochs:
      - ``occ_cell_idx`` ``(T, B, ts)`` int64 & ``occ_enemy_mask`` ``(T, B, ts)`` bool:
        strictly occluded alive enemies ONLY (no visible fallback!).
      - ``solid_mask`` ``(T, B, G*G)`` bool: 100% permanently solid (``WALL|THIN_COVER``) cells.
      - ``clear_fov_mask`` ``(T, B, G*G)`` bool: non-solid cells whose 4 interior quadrant centers
        and cell center are unobstructed inside the agent's current ``ray_obs`` FOV cone with a
        conservative 0.35m margin (guarded against ever masking an actual occluded target).
      - ``cell_static_env`` ``(T, E, G*G, 14)`` float32: unexpanded per-env static blueprint
        features (gather ``[:, stream_to_env[mb_idx]]`` per minibatch to avoid holding a
        ``(T, B, G*G, 14)`` copy alive across the PPO loop).
      - ``cell_static_feats`` ``(T, B, G*G, 14)`` float32: returned only when
        ``include_expanded_cell_sf=True`` for callers that require the expanded layout.
      - ``afford_blocked_8dir`` ``(T, B, 8)`` float32: exact ``r=0.65m`` swept-disk collision at
        ``0.25m`` along ``aim + k*45 deg`` against ``static_tiles_env`` by default (or privileged
        live ``env->tiles`` when ``live_tiles_env`` is provided, opening breached doors).
        When ``include_dynamic_agents=True``, also ORs in an approach-only ``min_sep = 2*r``
        (``1.30m``) check against other alive agents (allies and enemies) from ``global_state``,
        excluding self via closest alive same-team agent within ``1e-4 m^2`` and requiring
        ``d2_probe < d2_now`` so escape directions stay open on overlaps. Smoke is excluded (LOS
        only); ``global_state`` omits ``vault_ticks`` so rare mid-vault pass-throughs are ignored.
      - ``in_enemy_los`` ``(T, B)`` float32: symmetric unobstructed LOS within ``200.0m`` to any
        alive enemy (``static_tiles_env`` or ``live_tiles_env`` when provided + active ``TOK_SMOKE``).
      - ``see_enemy_k`` ``(T, B, 3)`` & ``see_valid_k`` ``(T, B, 3)`` float32 for ``k in (1, 4, 8)``.

    Note: ``live_tiles_env`` is privileged training-only ground-truth tile state (never fed into
    Honest-View inputs or ``_site_bfs``). ``solid_mask``, ``clear_fov_mask``, and
    ``cell_static_env`` always use ``static_tiles_env``; when ``live_tiles_env`` is supplied, only
    ``vis_blk_env`` (``in_enemy_los``) and ``move_blk_env`` (``afford_blocked_8dir``) reflect live
    tile changes such as breached doors.
    """
    if live_tiles_env is not None:
        if live_tiles_env.shape != static_tiles_env.shape:
            raise ValueError(
                f"live_tiles_env shape {tuple(live_tiles_env.shape)} must match "
                f"static_tiles_env shape {tuple(static_tiles_env.shape)}"
            )
        if live_tiles_env.device != static_tiles_env.device or live_tiles_env.dtype != static_tiles_env.dtype:
            raise ValueError(
                f"live_tiles_env (dtype={live_tiles_env.dtype}, device={live_tiles_env.device}) "
                f"must match static_tiles_env (dtype={static_tiles_env.dtype}, device={static_tiles_env.device})"
            )
    t_len, bsz, _ = self_obs.shape
    device = self_obs.device
    g = int(grid_size)
    h_map = int(static_tiles_env.shape[-2])
    w_map = int(static_tiles_env.shape[-1])
    cell_tiles_h = h_map // g
    cell_tiles_w = w_map // g
    n_cells = g * g
    n_envs = static_tiles_env.shape[1]
    env_idx = stream_to_env.to(device=device, dtype=torch.long)

    # 1. Coarse GxG static-tile masks per (T, E) -> gather solid_mask (bool) to (T, B, G*G).
    #    Defer compute_static_cell_feats() until after the chunk loop so its (T, E, C, 14)
    #    allocation and pool temporaries never overlap with the visibility/FOV intermediates.
    ed_te_t: torch.Tensor | None = None
    ed_tb_t: torch.Tensor | None = None
    if active_crop:
        ed_raw = _normalize_env_dims_torch(env_dims, (t_len, n_envs), device=device)
        ed_te_t = (
            torch.full((t_len, n_envs), float(OBS_POS_SCALE), dtype=torch.float32, device=device)
            if ed_raw is None
            else ed_raw.to(dtype=torch.float32)
        )
        ed_tb_t = ed_te_t[:, env_idx]  # (T, B)
        solid_env_g = compute_static_solid_grid_torch(
            static_tiles_env, grid_size=g, env_dims=ed_te_t, active_crop=True
        )
        perm_solid_env = (static_tiles_env == TILE_WALL) | (static_tiles_env == TILE_THIN_COVER)
    else:
        perm_solid_env = (static_tiles_env == TILE_WALL) | (static_tiles_env == TILE_THIN_COVER)
        solid_env_g = (
            perm_solid_env.view(t_len, n_envs, g, cell_tiles_h, g, cell_tiles_w)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(t_len, n_envs, n_cells, cell_tiles_h * cell_tiles_w)
            .all(dim=-1)
        )  # (T, E, C)
    if live_tiles_env is None:
        vis_blk_env = perm_solid_env | (static_tiles_env == TILE_DOOR)
        move_blk_env = vis_blk_env | (static_tiles_env == TILE_LOW_COVER)
        del perm_solid_env
    else:
        del perm_solid_env
        vis_blk_env = (
            (live_tiles_env == TILE_WALL)
            | (live_tiles_env == TILE_THIN_COVER)
            | (live_tiles_env == TILE_DOOR)
        )
        move_blk_env = vis_blk_env | (live_tiles_env == TILE_LOW_COVER)
    solid_mask = solid_env_g[:, env_idx, :]  # (T, B, C), fresh tensor from advanced indexing

    # 2. Strictly occluded alive enemies from global_state + TOK_ENEMY_VIS exclusion
    n_active = 2 * team_size
    ag = global_state[..., 16 : 16 + 4 * n_active].reshape(t_len, bsz, n_active, 4)
    blue_enemies = ag[:, :, team_size:n_active, :]
    red_enemies = ag[:, :, :team_size, :]
    is_blue = (team_ids.to(device=device) == 0).view(1, bsz, 1, 1)
    enemies = torch.where(is_blue, blue_enemies, red_enemies)  # (T, B, ts, 4)
    enemy_xy_n = enemies[..., :2].float()  # [0, 1]
    enemy_alive = enemies[..., 2].float() > 1e-4  # (T, B, ts)

    ego_xy_n = self_obs[..., :2].float()  # (T, B, 2)
    rel_xy = (enemy_xy_n - ego_xy_n.unsqueeze(2)).clamp(-1.0, 1.0)
    vis_tok_mask = (tokens[..., 1] > 0.5) & (token_mask > 0)  # (T, B, M)
    vis_xy = tokens[..., 6:8].float() * 0.5  # (dx/64, dy/64)
    diff_vis = rel_xy.unsqueeze(3) - vis_xy.unsqueeze(2)  # (T, B, ts, M, 2)
    d2_vis = (diff_vis * diff_vis).sum(dim=-1).masked_fill(~vis_tok_mask.unsqueeze(2), 1e6)
    is_vis_enemy = d2_vis.min(dim=-1).values < (0.03 * 0.03)
    occ_enemy_mask = enemy_alive & (~is_vis_enemy)  # (T, B, ts) strictly occluded ONLY!
    del diff_vis, d2_vis, vis_xy, rel_xy, enemies, ag, blue_enemies, red_enemies

    if active_crop and ed_tb_t is not None:
        ex_cell = ((enemy_xy_n[..., 0] * float(OBS_POS_SCALE)) / ed_tb_t.unsqueeze(-1) * float(g)).long().clamp(0, g - 1)
        ey_cell = ((enemy_xy_n[..., 1] * float(OBS_POS_SCALE)) / ed_tb_t.unsqueeze(-1) * float(g)).long().clamp(0, g - 1)
    else:
        ex_cell = (enemy_xy_n[..., 0] * (float(OBS_POS_SCALE) / float(w_map)) * float(g)).long().clamp(0, g - 1)
        ey_cell = (enemy_xy_n[..., 1] * (float(OBS_POS_SCALE) / float(h_map)) * float(g)).long().clamp(0, g - 1)
    occ_cell_idx = ey_cell * g + ex_cell  # (T, B, ts)

    has_occ_cell = torch.zeros((t_len, bsz, n_cells), dtype=torch.bool, device=device)
    has_occ_cell.scatter_(2, occ_cell_idx, occ_enemy_mask)

    # 3. Fast GPU clear-FOV cell mask from ray_obs (chunked over T to bound peak VRAM)
    # Test the 4 interior quadrant centers (0.25/0.75 of each cell) + cell center (0.5, 0.5)
    # so corridor cells bordering walls are properly recognized as clear-FOV without false positives!
    cell_m = float(w_map) / float(g)
    g_base = torch.arange(g, device=device, dtype=torch.float32)
    gy_b, gx_b = torch.meshgrid(g_base, g_base, indexing="ij")
    gx_f = gx_b.reshape(-1)  # (C,)
    gy_f = gy_b.reshape(-1)  # (C,)
    quad_offs = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75), (0.50, 0.50))
    pts_unit_x = torch.cat([gx_f + ox for ox, _ in quad_offs], dim=0)  # (5*C,)
    pts_unit_y = torch.cat([gy_f + oy for _, oy in quad_offs], dim=0)
    pts_list = [
        torch.stack([(gx_f + ox) * cell_m, (gy_f + oy) * cell_m], dim=-1)
        for ox, oy in quad_offs
    ]
    pts_xy = torch.cat(pts_list, dim=0)  # (5*C, 2)

    clear_fov_mask = torch.zeros((t_len, bsz, n_cells), dtype=torch.bool, device=device)
    in_enemy_los = torch.zeros((t_len, bsz), dtype=torch.float32, device=device)
    afford_blocked_8dir = torch.zeros((t_len, bsz, 8), dtype=torch.float32, device=device)

    # Precompute 8 aim-relative unit vectors (cos(k*pi/4), sin(k*pi/4)) and 3x3 tile offsets
    k_ang = torch.arange(8, device=device, dtype=torch.float32) * (math.pi * 0.25)
    k_cos = torch.cos(k_ang)
    k_sin = torch.sin(k_ang)
    nb_off = torch.tensor([-1, 0, 1], device=device, dtype=torch.long)
    nb_dy, nb_dx = torch.meshgrid(nb_off, nb_off, indexing="ij")
    nb_dy = nb_dy.reshape(9)
    nb_dx = nb_dx.reshape(9)

    # 280-step uniform LOS samples (max step 200/280 = 0.71m < 1.0m tile width)
    los_s = (torch.arange(280, device=device, dtype=torch.float32) + 0.5) / 280.0  # (280,)
    if include_dynamic_agents:
        ag_idx_dyn = torch.arange(n_active, device=device, dtype=torch.long).view(1, 1, n_active)
        is_blue_dyn = is_blue.view(1, bsz, 1)
        min_sep2_dyn = (2.0 * SPATIAL_WM_AGENT_RADIUS) * (2.0 * SPATIAL_WM_AGENT_RADIUS)

    chunk = max(1, int(time_chunk))
    for t0 in range(0, t_len, chunk):
        t1 = min(t_len, t0 + chunk)
        tc = t1 - t0
        so_c = self_obs[t0:t1].float()  # (tc, B, 50)
        ro_c = ray_obs[t0:t1].float()  # (tc, B, 24, 2)
        gs_c = global_state[t0:t1].float()  # (tc, B, 128)
        tk_c = tokens[t0:t1].float()  # (tc, B, M, 16)
        tm_c = token_mask[t0:t1]  # (tc, B, M)

        ego_x = so_c[..., 0] * float(OBS_POS_SCALE)  # (tc, B)
        ego_y = so_c[..., 1] * float(OBS_POS_SCALE)
        ca = so_c[..., 4]
        sa = so_c[..., 5]
        is_scout = (so_c[..., 12] > 0.5).float()
        # Protocol-A safe base FOV from privileged global_state[115] * 100.0 (fallback 100 deg if 0)
        base_fov_deg = gs_c[..., 115] * 100.0
        base_fov_deg = torch.where(base_fov_deg > 1.0, base_fov_deg, torch.full_like(base_fov_deg, 100.0))
        eff_fov_rad = (base_fov_deg + 20.0 * is_scout).clamp(10.0, 360.0) * (math.pi / 180.0)
        is_blind = so_c[..., 40] > 0.0
        eff_vr = torch.where(is_blind, torch.full_like(ego_x, 3.0), torch.full_like(ego_x, SPATIAL_WM_VISION_RANGE))

        # --- 3a. Clear-FOV cells via ray_obs ---
        if active_crop and ed_tb_t is not None:
            cm_c = (ed_tb_t[t0:t1] / float(g)).unsqueeze(-1)  # (tc, B, 1)
            dx_p = pts_unit_x.view(1, 1, -1) * cm_c - ego_x.unsqueeze(-1)
            dy_p = pts_unit_y.view(1, 1, -1) * cm_c - ego_y.unsqueeze(-1)
        else:
            dx_p = pts_xy[:, 0].view(1, 1, -1) - ego_x.unsqueeze(-1)  # (tc, B, P)
            dy_p = pts_xy[:, 1].view(1, 1, -1) - ego_y.unsqueeze(-1)
        dist_p = torch.hypot(dx_p, dy_p)
        fwd_p = dx_p * ca.unsqueeze(-1) + dy_p * sa.unsqueeze(-1)
        lat_p = -dx_p * sa.unsqueeze(-1) + dy_p * ca.unsqueeze(-1)
        ang_p = torch.atan2(lat_p, fwd_p)
        u_p = (ang_p / eff_fov_rad.unsqueeze(-1) + 0.5) * float(NUM_RAYS - 1)
        u_lo = u_p.floor().long().clamp(0, NUM_RAYS - 1)
        u_hi = u_p.ceil().long().clamp(0, NUM_RAYS - 1)
        ray_dist_m = ro_c[..., 0] * eff_vr.unsqueeze(-1)  # (tc, B, 24)
        rd_lo = torch.gather(ray_dist_m, 2, u_lo)
        rd_hi = torch.gather(ray_dist_m, 2, u_hi)
        rd_min = torch.minimum(rd_lo, rd_hi)
        pt_clear = (
            (fwd_p > 0.0)
            & (u_p >= 0.5)
            & (u_p <= float(NUM_RAYS - 1) - 0.5)
            & ((dist_p + 0.35) < rd_min)
            & (~is_blind.unsqueeze(-1))
        )
        # All 5 interior sample points (4 quadrant centers + cell center) clear and cell non-solid
        cell_clr = pt_clear.view(tc, bsz, 5, n_cells).all(dim=2) & (~solid_mask[t0:t1])
        clear_fov_mask[t0:t1] = cell_clr

        # --- 3b. 8-dir aim-relative 0.25m swept-body local blockedness (Honest-View static tiles) ---
        # Direction k: angle = aim + k*pi/4 -> cos = ca*k_cos - sa*k_sin, sin = sa*k_cos + ca*k_sin
        dir_cos = ca.unsqueeze(-1) * k_cos.view(1, 1, 8) - sa.unsqueeze(-1) * k_sin.view(1, 1, 8)
        dir_sin = sa.unsqueeze(-1) * k_cos.view(1, 1, 8) + ca.unsqueeze(-1) * k_sin.view(1, 1, 8)
        px = ego_x.unsqueeze(-1) + 0.25 * dir_cos  # (tc, B, 8)
        py = ego_y.unsqueeze(-1) + 0.25 * dir_sin
        r = SPATIAL_WM_AGENT_RADIUS
        oob = (px < r) | (px > float(w_map) - r) | (py < r) | (py > float(h_map) - r)
        tx0 = px.floor().long().clamp(0, w_map - 1)
        ty0 = py.floor().long().clamp(0, h_map - 1)
        # 3x3 neighbor tiles around (tx0, ty0): (tc, B, 8, 9)
        ntx = (tx0.unsqueeze(-1) + nb_dx.view(1, 1, 1, 9)).clamp(0, w_map - 1)
        nty = (ty0.unsqueeze(-1) + nb_dy.view(1, 1, 1, 9)).clamp(0, h_map - 1)
        t_idx_9 = torch.arange(t0, t1, device=device, dtype=torch.long).view(tc, 1, 1, 1)
        e_idx_9 = env_idx.view(1, bsz, 1, 1)
        tile_blk = move_blk_env[t_idx_9, e_idx_9, nty, ntx]  # (tc, B, 8, 9)
        cx_cl = px.unsqueeze(-1).clamp(ntx.float(), (ntx + 1).float())
        cy_cl = py.unsqueeze(-1).clamp(nty.float(), (nty + 1).float())
        d2_tile = (px.unsqueeze(-1) - cx_cl).pow(2) + (py.unsqueeze(-1) - cy_cl).pow(2)
        hit_tile = (tile_blk & (d2_tile < (r * r))).any(dim=-1)
        blocked_8dir = oob | hit_tile
        if include_dynamic_agents:
            ag_c = gs_c[..., 16 : 16 + 4 * n_active].reshape(tc, bsz, n_active, 4)
            ag_x = ag_c[..., 0] * float(OBS_POS_SCALE)
            ag_y = ag_c[..., 1] * float(OBS_POS_SCALE)
            ag_hp = ag_c[..., 2]
            ag_tsign = ag_c[..., 3]
            # Dead slots have hp=0 and team_sign=0 in core_obs.inc / tactiswarm_core.cu.
            ag_alive = (ag_hp > 1e-4) & (ag_tsign.abs() > 0.5)
            dx_now = ag_x - ego_x.unsqueeze(-1)
            dy_now = ag_y - ego_y.unsqueeze(-1)
            d2_now = dx_now * dx_now + dy_now * dy_now
            same_team = torch.where(is_blue_dyn, ag_tsign > 0.5, ag_tsign < -0.5)
            d2_same = d2_now.masked_fill(~(ag_alive & same_team), 1e12)
            min_d2_same, self_idx = d2_same.min(dim=-1)
            is_self = (ag_idx_dyn == self_idx.unsqueeze(-1)) & (min_d2_same.unsqueeze(-1) < 1e-4)
            other_alive = ag_alive & (~is_self)
            dx_p_ag = ag_x.unsqueeze(2) - px.unsqueeze(-1)
            dy_p_ag = ag_y.unsqueeze(2) - py.unsqueeze(-1)
            d2_probe = dx_p_ag * dx_p_ag + dy_p_ag * dy_p_ag
            hit_dyn = (
                other_alive.unsqueeze(2)
                & (d2_probe < min_sep2_dyn)
                & (d2_probe < d2_now.unsqueeze(2))
            ).any(dim=-1)
            blocked_8dir = blocked_8dir | hit_dyn
        afford_blocked_8dir[t0:t1] = blocked_8dir.float()

        # --- 3c. Symmetric unobstructed enemy LOS within 200.0m (static tiles + active TOK_SMOKE) ---
        ex_c = enemy_xy_n[t0:t1, :, :, 0] * float(OBS_POS_SCALE)  # (tc, B, ts)
        ey_c = enemy_xy_n[t0:t1, :, :, 1] * float(OBS_POS_SCALE)
        eal_c = enemy_alive[t0:t1]  # (tc, B, ts)
        edx = ex_c - ego_x.unsqueeze(-1)
        edy = ey_c - ego_y.unsqueeze(-1)
        ed2 = edx * edx + edy * edy
        in_range = eal_c & (ed2 <= (SPATIAL_WM_VISION_RANGE * SPATIAL_WM_VISION_RANGE))

        sx_pts = ego_x.unsqueeze(-1).unsqueeze(-1) + edx.unsqueeze(-1) * los_s.view(1, 1, 1, 280)
        sy_pts = ego_y.unsqueeze(-1).unsqueeze(-1) + edy.unsqueeze(-1) * los_s.view(1, 1, 1, 280)
        stx = sx_pts.floor().long().clamp(0, w_map - 1)
        sty = sy_pts.floor().long().clamp(0, h_map - 1)
        t_idx_40 = torch.arange(t0, t1, device=device, dtype=torch.long).view(tc, 1, 1, 1)
        e_idx_40 = env_idx.view(1, bsz, 1, 1)
        static_clear = ~(vis_blk_env[t_idx_40, e_idx_40, sty, stx].any(dim=-1))  # (tc, B, ts)

        # Analytic smoke circle occlusion against segment (0, 0) -> (edx, edy)
        sm_mask = (tm_c > 0) & (tk_c[..., 3] > 0.5)  # (tc, B, M)
        sm_x = tk_c[..., 6] * 32.0  # relative to ego in meters
        sm_y = tk_c[..., 7] * 32.0
        sm_r2 = (tk_c[..., 11] * 10.0).pow(2)
        # Project smoke center onto segment (0,0)->(edx, edy): t_proj = clamp((sm.d)/ed2, 0, 1)
        dot_sd = sm_x.unsqueeze(2) * edx.unsqueeze(3) + sm_y.unsqueeze(2) * edy.unsqueeze(3)  # (tc, B, ts, M)
        t_proj = (dot_sd / ed2.unsqueeze(3).clamp_min(1e-6)).clamp(0.0, 1.0)
        px_seg = t_proj * edx.unsqueeze(3)
        py_seg = t_proj * edy.unsqueeze(3)
        dist2_sm = (sm_x.unsqueeze(2) - px_seg).pow(2) + (sm_y.unsqueeze(2) - py_seg).pow(2)
        smoke_hit = (sm_mask.unsqueeze(2) & (dist2_sm <= sm_r2.unsqueeze(2))).any(dim=-1)  # (tc, B, ts)
        in_enemy_los[t0:t1] = (in_range & static_clear & (~smoke_hit)).any(dim=-1).float()

    del vis_blk_env, move_blk_env

    # Safety guard: never mark a cell containing an actual occluded target as solid or clear-FOV
    solid_mask.masked_fill_(has_occ_cell, False)
    clear_fov_mask.masked_fill_(has_occ_cell, False)
    clear_fov_mask.masked_fill_(solid_mask, False)
    cell_static_env = compute_static_cell_feats(
        static_tiles_env, grid_size=g, env_dims=ed_te_t, active_crop=active_crop
    )  # (T, E, C, 14)

    # 4. Future visibility targets: P(see_enemy_in_k) for k in (1, 4, 8) (zero survivorship bias)
    has_vis_now = vis_tok_mask.any(dim=-1)  # (T, B) bool
    alive_b = alive.bool()
    not_done = ~done.bool()
    n_vh = len(SPATIAL_WM_VIS_HORIZONS)
    see_enemy_k = torch.zeros((t_len, bsz, n_vh), dtype=torch.float32, device=device)
    see_valid_k = torch.zeros((t_len, bsz, n_vh), dtype=torch.float32, device=device)
    for h_i, k_h in enumerate(SPATIAL_WM_VIS_HORIZONS):
        if t_len <= k_h:
            continue
        n_s = t_len - k_h
        cont = torch.ones((n_s, bsz), dtype=torch.bool, device=device)
        seen_any = torch.zeros((n_s, bsz), dtype=torch.bool, device=device)
        for j in range(k_h):
            cont = cont & not_done[j : j + n_s]
            seen_any = seen_any | (cont & alive_b[j + 1 : j + 1 + n_s] & has_vis_now[j + 1 : j + 1 + n_s])
        see_enemy_k[:n_s, :, h_i] = seen_any.float()
        see_valid_k[:n_s, :, h_i] = (alive_b[:n_s] & cont).float()

    out = {
        "occ_cell_idx": occ_cell_idx,
        "occ_enemy_mask": occ_enemy_mask,
        "solid_mask": solid_mask,
        "clear_fov_mask": clear_fov_mask,
        "cell_static_env": cell_static_env,
        "afford_blocked_8dir": afford_blocked_8dir,
        "in_enemy_los": in_enemy_los,
        "see_enemy_k": see_enemy_k,
        "see_valid_k": see_valid_k,
    }
    if include_expanded_cell_sf:
        out["cell_static_feats"] = cell_static_env[:, env_idx, :, :]  # (T, B, C, 14)
    return out


def directional_move_head_param_count(
    d_model: int = 128,
    ctx_dim: int = 16,
    hidden_dim: int = 24,
    feat_dim: int = 11,
) -> int:
    """Exact parameter count for ``DirectionalMoveHead`` (2,760 for default ``d_model=128``)."""
    return (
        (int(d_model) * int(ctx_dim) + int(ctx_dim))
        + (int(feat_dim) * int(hidden_dim) + int(hidden_dim))
        + (int(ctx_dim) * int(hidden_dim))
        + int(hidden_dim)
    )


class DirectionalMoveHead(nn.Module):
    """Lightweight weight-shared per-direction residual logit head (RFC #120 Slice N2).

    Scores each of the 8 egocentric movement directions ``k=0..7`` (``move_dir=1..8``)
    with a shared MLP over 11 local geometric / alignment / history features modulated
    by a compact projection of the actor trunk feature ``feat``.

    Strict Single-Zero Boundary: ``out_proj`` (bias-free) is zero-initialized so newly
    attached heads yield exact step-0 ``KL == 0.0`` while producing non-zero step-1
    gradients into ``out_proj.weight``.
    """

    def __init__(
        self,
        d_model: int = 128,
        ctx_dim: int = 16,
        hidden_dim: int = 24,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ctx_dim = int(ctx_dim)
        self.hidden_dim = int(hidden_dim)

        self.ctx_proj = _layer_init(nn.Linear(self.d_model, self.ctx_dim, bias=True))
        self.dir_proj = _layer_init(nn.Linear(11, self.hidden_dim, bias=True))
        self.ctx_to_hidden = _layer_init(nn.Linear(self.ctx_dim, self.hidden_dim, bias=False))
        self.out_proj = nn.Linear(self.hidden_dim, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        geo_mat_np = np.asarray([EGO_DIR_COS, EGO_DIR_SIN], dtype=np.float32)  # (2, 8)
        left_idx_np = np.asarray([7, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
        right_idx_np = np.asarray([1, 2, 3, 4, 5, 6, 7, 0], dtype=np.int64)
        fwd_cone_np = np.asarray([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        self.register_buffer("geo_mat", torch.from_numpy(geo_mat_np.copy()), persistent=False)
        self.register_buffer("left_idx", torch.from_numpy(left_idx_np.copy()), persistent=False)
        self.register_buffer("right_idx", torch.from_numpy(right_idx_np.copy()), persistent=False)
        self.register_buffer("fwd_cone", torch.from_numpy(fwd_cone_np.copy()), persistent=False)

        self._geo_mat_np = geo_mat_np
        self._left_idx_np = left_idx_np
        self._right_idx_np = right_idx_np
        self._fwd_cone_np = fwd_cone_np

    def __getstate__(self) -> dict[str, Any]:
        st = dict(self.__dict__)
        st.pop("_dmh_cpu_plan", None)
        return st

    def forward(
        self,
        feat: torch.Tensor,
        nav_obs: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        prev_act: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute residual logits ``delta_dirs`` of shape ``(*lead, 8)`` for ``move_dir=1..8``."""
        if (
            _km_native.LIB is not None
            and not self.__dict__.get("training", True)
            and feat.device.type == "cpu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and feat.ndim == 2
            and feat.dtype == torch.float32
        ):
            out_c99 = _km_native.dmh_forward(self, feat, nav_obs, self_obs, prev_act)
            if out_c99 is not None:
                return out_c99
        if (
            feat.device.type == "cpu"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and not _km_native._has_hooks(self, self.ctx_proj, self.ctx_to_hidden, self.dir_proj, self.out_proj)
            and feat.ndim == 2
            and feat.dtype == torch.float32
            and nav_obs.device.type == "cpu"
            and nav_obs.ndim == 2
            and (self_obs is None or (self_obs.device.type == "cpu" and self_obs.ndim == 2))
            and (prev_act is None or (prev_act.device.type == "cpu" and prev_act.ndim == 2))
            and isinstance(self.ctx_proj.weight, torch.Tensor)
            and isinstance(self.ctx_proj.bias, torch.Tensor)
            and isinstance(self.ctx_to_hidden.weight, torch.Tensor)
            and isinstance(self.dir_proj.weight, torch.Tensor)
            and isinstance(self.dir_proj.bias, torch.Tensor)
            and isinstance(self.out_proj.weight, torch.Tensor)
            and self.ctx_proj.weight.device.type == "cpu"
            and self.ctx_proj.weight.dtype == torch.float32
        ):
            feat_np = feat.detach().numpy()
            nav_np = (
                nav_obs.detach().numpy()
                if nav_obs.dtype == torch.float32
                else nav_obs.detach().float().numpy()
            )
            bsz = int(feat_np.shape[0])

            clr = nav_np[:, :8]
            tile = nav_np[:, 8:16]
            is_low_cover = (tile > 0.75).astype(np.float32, copy=False)
            is_door = ((tile > 0.25) & (tile < 0.75)).astype(np.float32, copy=False)

            so_np: np.ndarray | None = None
            if self_obs is not None:
                so_np = (
                    self_obs.detach().numpy()
                    if self_obs.dtype == torch.float32
                    else self_obs.detach().float().numpy()
                )

            u = np.empty((bsz, 8, 11), dtype=np.float32)
            u[:, :, 0] = clr
            u[:, :, 1] = clr[:, self._left_idx_np]
            u[:, :, 2] = clr[:, self._right_idx_np]
            u[:, :, 3] = is_low_cover
            u[:, :, 4] = is_door
            if so_np is not None and so_np.shape[-1] > 7:
                u[:, :, 5] = (
                    is_low_cover
                    * (so_np[:, 7:8] >= 0.25).astype(np.float32, copy=False)
                    * self._fwd_cone_np[None, :]
                )
            else:
                u[:, :, 5] = 0.0
            u[:, :, 6] = nav_np[:, 19:21] @ self._geo_mat_np
            u[:, :, 7] = nav_np[:, 24:26] @ self._geo_mat_np
            # Slot 8 (ex-subgoal compass alignment) retained as zero for dir_move_head checkpoint compat (#329).
            u[:, :, 8] = 0.0
            if prev_act is not None and prev_act.shape[-1] >= 9:
                pa_np = (
                    prev_act.detach().numpy()
                    if prev_act.dtype == torch.float32
                    else prev_act.detach().float().numpy()
                )
                was_prev_dir = pa_np[:, 1:9]
                u[:, :, 9] = was_prev_dir
                if so_np is not None and so_np.shape[-1] >= 4:
                    spd = np.hypot(so_np[:, 2:3], so_np[:, 3:4]) * np.float32(10.0)
                    not_vault = (
                        np.float32(1.0) - so_np[:, 37:38]
                        if so_np.shape[-1] > 37
                        else np.float32(1.0)
                    )
                    inst_slip = (
                        np.clip(np.float32(1.0) - spd / np.float32(2.2), np.float32(0.0), np.float32(1.0))
                        * not_vault
                    )
                    u[:, :, 10] = was_prev_dir * inst_slip
                else:
                    u[:, :, 10] = 0.0
            else:
                u[:, :, 9] = 0.0
                u[:, :, 10] = 0.0

            w_ctx = self.ctx_proj.weight.detach().numpy()
            b_ctx = self.ctx_proj.bias.detach().numpy()
            w_c2h = self.ctx_to_hidden.weight.detach().numpy()
            w_dir = self.dir_proj.weight.detach().numpy()
            b_dir = self.dir_proj.bias.detach().numpy()
            w_out = self.out_proj.weight.detach().numpy()

            ctx = feat_np @ w_ctx.T + b_ctx
            h_ctx = ctx @ w_c2h.T
            h = u @ w_dir.T + b_dir + h_ctx[:, None, :]
            h = h / (np.float32(1.0) + np.exp(-np.clip(h, np.float32(-80.0), np.float32(80.0))))
            out_np = h @ w_out[0]
            out_np = out_np - out_np.mean(axis=-1, keepdims=True)
            return torch.from_numpy(np.ascontiguousarray(out_np, dtype=np.float32))

        nav_f = nav_obs if nav_obs.dtype == torch.float32 else nav_obs.float()
        geo_mat = self.geo_mat if self.geo_mat.dtype == torch.float32 else self.geo_mat.float()
        fwd_cone = self.fwd_cone if self.fwd_cone.dtype == torch.float32 else self.fwd_cone.float()

        clr = nav_f[..., :8]
        clr_left = clr[..., self.left_idx]
        clr_right = clr[..., self.right_idx]
        tile = nav_f[..., 8:16]
        is_low_cover = (tile > 0.75).to(dtype=torch.float32)
        is_door = ((tile > 0.25) & (tile < 0.75)).to(dtype=torch.float32)

        so_f = (
            (self_obs if self_obs.dtype == torch.float32 else self_obs.float())
            if self_obs is not None
            else None
        )
        if so_f is not None and so_f.shape[-1] > 7:
            vault_ready = is_low_cover * (so_f[..., 7:8] >= 0.25).to(dtype=torch.float32) * fwd_cone
        else:
            vault_ready = torch.zeros_like(clr)

        align_geo_a = torch.matmul(nav_f[..., 19:21], geo_mat)
        align_geo_b = torch.matmul(nav_f[..., 24:26], geo_mat)
        # Slot 8 (ex-subgoal compass alignment) retained as zero for dir_move_head checkpoint compat (#329).
        align_sg = torch.zeros_like(clr)

        if prev_act is not None and prev_act.shape[-1] >= 9:
            pa_f = prev_act if prev_act.dtype == torch.float32 else prev_act.float()
            was_prev_dir = pa_f[..., 1:9]
            if so_f is not None and so_f.shape[-1] >= 4:
                spd = torch.hypot(so_f[..., 2:3], so_f[..., 3:4]) * 10.0
                not_vault = (1.0 - so_f[..., 37:38]) if so_f.shape[-1] > 37 else 1.0
                inst_slip = torch.clamp(1.0 - spd / 2.2, 0.0, 1.0) * not_vault
                prev_dir_slip = was_prev_dir * inst_slip
            else:
                prev_dir_slip = torch.zeros_like(clr)
        else:
            was_prev_dir = torch.zeros_like(clr)
            prev_dir_slip = torch.zeros_like(clr)

        u = torch.stack(
            (
                clr,
                clr_left,
                clr_right,
                is_low_cover,
                is_door,
                vault_ready,
                align_geo_a,
                align_geo_b,
                align_sg,
                was_prev_dir,
                prev_dir_slip,
            ),
            dim=-1,
        )
        if u.dtype != feat.dtype:
            u = u.to(dtype=feat.dtype)

        h_ctx = self.ctx_to_hidden(self.ctx_proj(feat)).unsqueeze(-2)
        h = F.silu(self.dir_proj(u) + h_ctx)
        delta = self.out_proj(h).squeeze(-1)
        # Zero-center across the 8 ego movement directions so DirectionalMoveHead
        # purely routes among moving directions 1..8 and can never hijack move-vs-IDLE.
        return delta - delta.mean(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Lean Proprioceptive Slip & Block Residual (Backlog #2, #1011)
# ---------------------------------------------------------------------------
PROPRIO_SLIP_DIM = 10
PROPRIO_SLIP_HIDDEN_DIM = 32
# sim/core_step.inc updates a->vx, a->vy PRE-collision (before wall/ally separation),
# so true realized velocity must come from per-tick Δpos * 20 Hz decision rate.
_PROPRIO_SLIP_TICK_HZ = 20.0
_PROPRIO_SLIP_V_NORM = 5.0
_PROPRIO_SLIP_V_REF = 2.2  # matches DirectionalMoveHead floor (crouch/backpedal-safe)
_PROPRIO_SLIP_STALL_ALONG_REF = 1.0
_PROPRIO_SLIP_STALL_SPD_REF = 1.5
_PROPRIO_SLIP_REV_THRESH = -0.2  # m/s: matches Turn 6 rev_vel open-air reversal threshold

# Move direction unit vectors 1..8 matching sim/tactiswarm_core.c MOVE_DX/MOVE_DY (+y = south).
_WORLD_MOVE_DX_NP = np.asarray(
    (1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678),
    dtype=np.float32,
)
_WORLD_MOVE_DY_NP = np.asarray(
    (0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678, 1.0, 0.70710678),
    dtype=np.float32,
)
_EGO_DIR_COS_NP = np.asarray(EGO_DIR_COS, dtype=np.float32)
_EGO_DIR_SIN_NP = np.asarray(EGO_DIR_SIN, dtype=np.float32)
_PROPRIO_EGO_MAT_NP = np.stack([_EGO_DIR_COS_NP, _EGO_DIR_SIN_NP], axis=1)  # (8, 2)
_PROPRIO_WORLD_MAT_NP = np.stack([_WORLD_MOVE_DX_NP, _WORLD_MOVE_DY_NP], axis=1)  # (8, 2)
# Prebuilt CPU fp32 tensors for standalone callers (avoids Dynamo new_tensor(np_array)
# lowering to torch.tensor(sourceTensor) lifted-copy warnings in compiled graphs).
_PROPRIO_EGO_MAT_T = torch.from_numpy(_PROPRIO_EGO_MAT_NP.copy())  # (8, 2)
_PROPRIO_WORLD_MAT_T = torch.from_numpy(_PROPRIO_WORLD_MAT_NP.copy())  # (8, 2)


def proprio_slip_param_count(
    d_model: int = 128,
    in_dim: int = PROPRIO_SLIP_DIM,
    hidden_dim: int = PROPRIO_SLIP_HIDDEN_DIM,
) -> int:
    """Exact parameter count of ``TactiSwarmAgent.proprio_slip_skip`` (bias-free so masked ticks emit exact 0)."""
    return int(hidden_dim) * (int(in_dim) + int(d_model))


def _compute_proprio_slip_features_cpu_np(
    self_obs: torch.Tensor,
    prev_act: torch.Tensor | None,
    *,
    ego_move_frame: bool,
    rule_card: torch.Tensor | None = None,
    prev_xy: torch.Tensor | None = None,
) -> np.ndarray:
    """2D CPU fp32 NumPy fast path matching ``compute_proprio_slip_features``."""
    bsz = int(self_obs.shape[0])
    out = np.zeros((bsz, PROPRIO_SLIP_DIM), dtype=np.float32)
    if (
        prev_act is None
        or prev_xy is None
        or self_obs.shape[-1] < 9
        or prev_act.shape[-1] < 9
        or prev_xy.shape[-1] < 2
    ):
        return out
    so_np = self_obs.detach().numpy() if self_obs.dtype == torch.float32 else self_obs.detach().float().numpy()
    pa_np = prev_act.detach().numpy() if prev_act.dtype == torch.float32 else prev_act.detach().float().numpy()
    pxy_np = prev_xy.detach().numpy() if prev_xy.dtype == torch.float32 else prev_xy.detach().float().numpy()
    pa_dirs = pa_np[:, 1:9]
    was_moving = np.clip(pa_dirs.sum(axis=-1), 0.0, 1.0).astype(np.float32, copy=False)
    valid = (so_np[:, 8] > 0.5).astype(np.float32, copy=False) * was_moving
    if so_np.shape[-1] > 37:
        valid = valid * (so_np[:, 37] <= 0.5).astype(np.float32, copy=False)
    if so_np.shape[-1] > 56:
        valid = valid * (so_np[:, 56] <= 1e-4).astype(np.float32, copy=False)
    if rule_card is not None and rule_card.ndim == 2 and rule_card.shape[-1] > 7:
        rc_np = rule_card.detach().numpy() if rule_card.dtype == torch.float32 else rule_card.detach().float().numpy()
        valid = valid * (rc_np[:, 7] <= 1e-4).astype(np.float32, copy=False)
    if not np.any(valid > 0.0):
        return out

    pos_scale = np.float32(OBS_POS_SCALE)
    tick_hz = np.float32(_PROPRIO_SLIP_TICK_HZ)
    vx = (so_np[:, 0] * pos_scale - pxy_np[:, 0]) * tick_hz
    vy = (so_np[:, 1] * pos_scale - pxy_np[:, 1]) * tick_hz
    ca = so_np[:, 4]
    sa = so_np[:, 5]
    if ego_move_frame:
        cmd_xy = pa_dirs @ _PROPRIO_EGO_MAT_NP
        cmd_fwd = cmd_xy[:, 0]
        cmd_lat = cmd_xy[:, 1]
        v_fwd = vx * ca + vy * sa
        v_lat = -vx * sa + vy * ca
        v_along = cmd_fwd * v_fwd + cmd_lat * v_lat
        v_perp = cmd_fwd * v_lat - cmd_lat * v_fwd
    else:
        cmd_xy = pa_dirs @ _PROPRIO_WORLD_MAT_NP
        mx = cmd_xy[:, 0]
        my = cmd_xy[:, 1]
        cmd_fwd = mx * ca + my * sa
        cmd_lat = -mx * sa + my * ca
        v_along = mx * vx + my * vy
        v_perp = mx * vy - my * vx
    spd = np.hypot(vx, vy)

    inv_vn = np.float32(1.0 / _PROPRIO_SLIP_V_NORM)
    inv_vr = np.float32(1.0 / _PROPRIO_SLIP_V_REF)
    out[:, 0] = valid
    out[:, 1] = cmd_fwd * valid
    out[:, 2] = cmd_lat * valid
    out[:, 3] = np.clip(v_along * inv_vn, -2.0, 2.0) * valid
    out[:, 4] = np.clip(v_perp * inv_vn, -2.0, 2.0) * valid
    out[:, 5] = np.clip(spd * inv_vn, 0.0, 2.0) * valid
    out[:, 6] = np.clip(np.float32(1.0) - v_along * inv_vr, 0.0, 2.0) * valid
    out[:, 7] = np.clip(np.float32(1.0) - spd * inv_vr, 0.0, 1.0) * valid
    out[:, 8] = (v_along < np.float32(_PROPRIO_SLIP_REV_THRESH)).astype(np.float32, copy=False) * valid
    stall_a = np.clip(np.float32(1.0) - np.maximum(v_along, np.float32(0.0)) * np.float32(1.0 / _PROPRIO_SLIP_STALL_ALONG_REF), 0.0, 1.0)
    stall_s = np.clip(np.float32(1.0) - spd * np.float32(1.0 / _PROPRIO_SLIP_STALL_SPD_REF), 0.0, 1.0)
    out[:, 9] = stall_a * stall_s * valid
    return out


def compute_proprio_slip_features(
    self_obs: torch.Tensor | None,
    prev_act: torch.Tensor | None,
    *,
    ego_move_frame: bool = True,
    rule_card: torch.Tensor | None = None,
    prev_xy: torch.Tensor | None = None,
    move_mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 10-D proprioceptive slip & block residual comparing ``prev_act`` vs realized ``Δpos * 20 Hz``.

    Uses true post-collision displacement velocity ``(xy_t - prev_xy) * 20 Hz`` rather than
    ``self_obs[2:4]`` (``sim/core_step.inc`` updates ``a->vx, a->vy`` pre-collision, hiding wall/ally
    blocks and strafe-flip momentum cancellations). When ``prev_xy`` is omitted, emits exact zeros.

    Masks out dead ticks (``so[..., 8] <= 0.5``), idle / no-prev ticks (``sum(prev_act[..., 1:9]) == 0``),
    vault ticks (``so[..., 37] > 0.5``), dynamic-movement evade ticks (``so[..., 56] > 1e-4``), and
    action-delayed mutators (``rule_card[..., 7] > 1e-4``), emitting exact zeros on all masked ticks.

    Channels:
      0: ``valid`` (1 when an active move command is compared against realized velocity)
      1: ``cmd_fwd`` (ego forward component of previous commanded move)
      2: ``cmd_lat`` (ego lateral component of previous commanded move)
      3: ``v_along / 5`` (signed realized velocity along commanded direction)
      4: ``v_perp / 5`` (signed lateral slide/deflection velocity)
      5: ``spd / 5`` (realized speed magnitude)
      6: ``slip_along`` (``clamp(1 - v_along / 2.2, 0, 2)``)
      7: ``slip_mag`` (``clamp(1 - spd / 2.2, 0, 1)``)
      8: ``rev_vel`` (``1`` when ``v_along < -0.2 m/s``)
      9: ``blocked_stall`` (high when speed and forward progress are both near zero)
    """
    if self_obs is None:
        if prev_act is None:
            return torch.zeros((PROPRIO_SLIP_DIM,), dtype=torch.float32)
        return prev_act.new_zeros((*prev_act.shape[:-1], PROPRIO_SLIP_DIM), dtype=torch.float32)
    lead = self_obs.shape[:-1]
    if (
        prev_act is None
        or prev_xy is None
        or self_obs.shape[-1] < 9
        or prev_act.shape[-1] < 9
        or prev_xy.shape[-1] < 2
    ):
        return self_obs.new_zeros((*lead, PROPRIO_SLIP_DIM), dtype=torch.float32)

    so = self_obs if self_obs.dtype == torch.float32 else self_obs.float()
    pa = prev_act if prev_act.dtype == torch.float32 else prev_act.float()
    pxy = prev_xy if prev_xy.dtype == torch.float32 else prev_xy.float()
    pa_dirs = pa[..., 1:9]
    was_moving = pa_dirs.sum(dim=-1).clamp(0.0, 1.0)
    valid = (so[..., 8] > 0.5).to(dtype=torch.float32) * was_moving
    if so.shape[-1] > 37:
        valid = valid * (so[..., 37] <= 0.5).to(dtype=torch.float32)
    if so.shape[-1] > 56:
        valid = valid * (so[..., 56] <= 1e-4).to(dtype=torch.float32)
    if rule_card is not None and rule_card.shape[-1] > 7:
        rc = rule_card if rule_card.dtype == torch.float32 else rule_card.float()
        valid = valid * (rc[..., 7] <= 1e-4).to(dtype=torch.float32)

    pos_scale = float(OBS_POS_SCALE)
    vx = (so[..., 0] * pos_scale - pxy[..., 0]) * _PROPRIO_SLIP_TICK_HZ
    vy = (so[..., 1] * pos_scale - pxy[..., 1]) * _PROPRIO_SLIP_TICK_HZ
    ca = so[..., 4]
    sa = so[..., 5]
    src_mat = (
        move_mat
        if (move_mat is not None and move_mat.dtype == torch.float32)
        else (_PROPRIO_EGO_MAT_T if ego_move_frame else _PROPRIO_WORLD_MAT_T)
    )
    mat = src_mat if src_mat.device == so.device else src_mat.to(device=so.device)
    if ego_move_frame:
        cmd_xy = torch.matmul(pa_dirs, mat)
        cmd_fwd = cmd_xy[..., 0]
        cmd_lat = cmd_xy[..., 1]
        v_fwd = vx * ca + vy * sa
        v_lat = -vx * sa + vy * ca
        v_along = cmd_fwd * v_fwd + cmd_lat * v_lat
        v_perp = cmd_fwd * v_lat - cmd_lat * v_fwd
    else:
        cmd_xy = torch.matmul(pa_dirs, mat)
        mx = cmd_xy[..., 0]
        my = cmd_xy[..., 1]
        cmd_fwd = mx * ca + my * sa
        cmd_lat = -mx * sa + my * ca
        v_along = mx * vx + my * vy
        v_perp = mx * vy - my * vx
    spd = torch.hypot(vx, vy)

    inv_vn = 1.0 / _PROPRIO_SLIP_V_NORM
    inv_vr = 1.0 / _PROPRIO_SLIP_V_REF
    stall_a = (1.0 - v_along.clamp(min=0.0) * (1.0 / _PROPRIO_SLIP_STALL_ALONG_REF)).clamp(0.0, 1.0)
    stall_s = (1.0 - spd * (1.0 / _PROPRIO_SLIP_STALL_SPD_REF)).clamp(0.0, 1.0)
    rev_vel = (v_along < _PROPRIO_SLIP_REV_THRESH).to(dtype=torch.float32)
    return torch.stack(
        (
            valid,
            cmd_fwd * valid,
            cmd_lat * valid,
            (v_along * inv_vn).clamp(-2.0, 2.0) * valid,
            (v_perp * inv_vn).clamp(-2.0, 2.0) * valid,
            (spd * inv_vn).clamp(0.0, 2.0) * valid,
            (1.0 - v_along * inv_vr).clamp(0.0, 2.0) * valid,
            (1.0 - spd * inv_vr).clamp(0.0, 1.0) * valid,
            rev_vel * valid,
            stall_a * stall_s * valid,
        ),
        dim=-1,
    )


# ---------------------------------------------------------------------------
# Honest-View Armed-Site Ego Compass (Turn 29, #1011)
# ---------------------------------------------------------------------------
ARMED_EGO_COMPASS_DIM = 5
_SO_AIM_COS_IDX = SO_AIM_COS
_SO_AIM_SIN_IDX = SO_AIM_SIN
_SO_SITE_A_DX_IDX = SO_SITE_A_DX
_SO_SITE_A_DY_IDX = SO_SITE_A_DY
_SO_SITE_B_DX_IDX = SO_SITE_B_DX
_SO_SITE_B_DY_IDX = SO_SITE_B_DY
_SO_IN_SITE_IDX = SO_IN_SITE
_ARMED_EGO_COMPASS_EPS = 1e-4


def armed_ego_compass_param_count(
    in_dim: int = ARMED_EGO_COMPASS_DIM,
    d_model: int = 128,
) -> int:
    """Exact parameter count of ``TactiSwarmAgent.armed_compass_proj`` (bias-free)."""
    return int(in_dim) * int(d_model)


def _compute_armed_ego_compass_features_cpu_np(self_obs: torch.Tensor) -> np.ndarray:
    """Fast CPU NumPy path for ``compute_armed_ego_compass_features`` on ``(..., D)`` float32 tensors."""
    so = self_obs.detach().numpy()
    if so.dtype != np.float32:
        so = so.astype(np.float32, copy=False)
    lead = so.shape[:-1]
    out = np.zeros((*lead, ARMED_EGO_COMPASS_DIM), dtype=np.float32)
    if so.shape[-1] <= _SO_IN_SITE_IDX or out.size == 0:
        return out

    arm_a = so[..., _SO_ARMED_A_IDX] > np.float32(0.5)
    arm_b = (so[..., _SO_ARMED_B_IDX] > np.float32(0.5)) & (~arm_a)
    active = arm_a | arm_b
    if not bool(active.any()):
        return out

    dx = np.where(arm_a, so[..., _SO_SITE_A_DX_IDX], np.where(arm_b, so[..., _SO_SITE_B_DX_IDX], np.float32(0.0)))
    dy = np.where(arm_a, so[..., _SO_SITE_A_DY_IDX], np.where(arm_b, so[..., _SO_SITE_B_DY_IDX], np.float32(0.0)))
    dist = np.hypot(dx, dy)
    inv_d = np.float32(1.0) / np.maximum(dist, np.float32(_ARMED_EGO_COMPASS_EPS))
    ux = dx * inv_d
    uy = dy * inv_d
    ca = so[..., _SO_AIM_COS_IDX]
    sa = so[..., _SO_AIM_SIN_IDX]
    # Matches sim/core_sensors.inc and sim/core_obs.inc ego frame (+y = south).
    fwd = ux * ca + uy * sa
    right = -ux * sa + uy * ca
    target_in_site = np.where(arm_a, np.float32(1.0), np.float32(-1.0))
    in_site = (np.abs(so[..., _SO_IN_SITE_IDX] - target_in_site) < np.float32(0.5)) & active

    out[..., 0] = np.where(active, dist, np.float32(0.0))
    out[..., 1] = np.where(active, fwd, np.float32(0.0))
    out[..., 2] = np.where(active, right, np.float32(0.0))
    out[..., 3] = np.where(active, np.float32(1.0), np.float32(0.0))
    out[..., 4] = np.where(in_site, np.float32(1.0), np.float32(0.0))
    return out


def compute_armed_ego_compass_features(self_obs: torch.Tensor) -> torch.Tensor:
    """Honest-view ego-frame armed-site compass, ``[..., 5]``, from ``self_obs`` only.

    Returns ``[dist, fwd, right, active, in_site]`` with exact zeros when no site is armed
    (or agent is dead, or defender K6 does not know a site is armed). Reads zero bytes of
    ``nav_obs`` (compatible with ``--nav-bfs-dropout-prob``) and is ``D4 x Z_2(A<->B)``
    equivariant whenever at most one site flag is set (if K6 reports both sites armed, A wins
    to match ``sim/core_sensors.inc``): swapping A<->B is bit-identical, rotating leaves
    ``[dist, fwd, right]`` invariant, and reflecting flips ``right`` to match mirrored ego
    move actions.
    """
    out_dtype = self_obs.dtype if self_obs.is_floating_point() else torch.float32
    lead = self_obs.shape[:-1]
    if self_obs.shape[-1] <= _SO_IN_SITE_IDX or self_obs.numel() == 0:
        return self_obs.new_zeros((*lead, ARMED_EGO_COMPASS_DIM), dtype=out_dtype)

    so = self_obs.float() if self_obs.dtype != torch.float32 else self_obs
    arm_a = so[..., _SO_ARMED_A_IDX] > 0.5
    arm_b = (so[..., _SO_ARMED_B_IDX] > 0.5) & (~arm_a)
    active = arm_a | arm_b
    zero = torch.zeros_like(so[..., 0])
    one = torch.ones_like(so[..., 0])

    dx = torch.where(arm_a, so[..., _SO_SITE_A_DX_IDX], torch.where(arm_b, so[..., _SO_SITE_B_DX_IDX], zero))
    dy = torch.where(arm_a, so[..., _SO_SITE_A_DY_IDX], torch.where(arm_b, so[..., _SO_SITE_B_DY_IDX], zero))
    dist = torch.hypot(dx, dy)
    inv_d = 1.0 / dist.clamp_min(_ARMED_EGO_COMPASS_EPS)
    ux = dx * inv_d
    uy = dy * inv_d
    ca = so[..., _SO_AIM_COS_IDX]
    sa = so[..., _SO_AIM_SIN_IDX]
    fwd = ux * ca + uy * sa
    right = -ux * sa + uy * ca
    target_in_site = torch.where(arm_a, one, -one)
    in_site = ((so[..., _SO_IN_SITE_IDX] - target_in_site).abs() < 0.5) & active

    out = torch.stack(
        (
            torch.where(active, dist, zero),
            torch.where(active, fwd, zero),
            torch.where(active, right, zero),
            torch.where(active, one, zero),
            torch.where(in_site, one, zero),
        ),
        dim=-1,
    )
    return out.to(dtype=out_dtype) if out.dtype != out_dtype else out


# ---------------------------------------------------------------------------
# Honest-View Armed-Site Canonicalization (Turn 30, #1011)
# ---------------------------------------------------------------------------
_SO_SITE_A_BLK = slice(17, 20)
_SO_SITE_B_BLK = slice(20, 23)
_NAV_K6_A_BLK = slice(28, 30)
_NAV_K6_B_BLK = slice(30, 32)
_SITE_CALL_KINDS = (int(CALLOUT_BOMB), int(CALLOUT_NOT_HERE), int(CALLOUT_ROTATE))


def _canonicalize_site_callout_tokens_cpu_np(
    tokens: torch.Tensor,
    sw: np.ndarray,
    *,
    num_callout_acts: int = NUM_CALLOUT_ACTS,
) -> torch.Tensor:
    """Relabel BOMB/NOT_HERE/ROTATE callout token payload ``f13`` (0.5 <-> 1.0) on swapped rows."""
    if tokens.ndim < 3 or tokens.shape[-1] < 14 or tokens.numel() == 0 or not bool(sw.any()):
        return tokens
    if tokens.shape[:-2] != sw.shape:
        raise ValueError(
            f"tokens leading shape {tuple(tokens.shape[:-2])} != self_obs leading shape {tuple(sw.shape)}"
        )
    tok_np = tokens.detach().numpy()
    sw_tok = tok_np[sw]
    is_call = (sw_tok[..., 5] > 0.5) & (sw_tok[..., 11] > 0.25) & (sw_tok[..., 11] < 0.75)
    if not bool(is_call.any()):
        return tokens
    scale = float(max(1, int(num_callout_acts) - 1))
    kind = np.clip(np.rint(sw_tok[..., 12] * scale), 0.0, scale).astype(np.int64)
    is_site = is_call & (
        (kind == _SITE_CALL_KINDS[0])
        | (kind == _SITE_CALL_KINDS[1])
        | (kind == _SITE_CALL_KINDS[2])
    )
    if not bool(is_site.any()):
        return tokens
    f13 = sw_tok[..., 13]
    is_a = is_site & (np.abs(f13 - 0.5) < 0.1)
    is_b = is_site & (np.abs(f13 - 1.0) < 0.1)
    if not bool((is_a | is_b).any()):
        return tokens
    out_np = np.array(tok_np, copy=True)
    f13_new = np.where(is_a, np.float32(1.0), np.where(is_b, np.float32(0.5), f13)).astype(
        out_np.dtype, copy=False
    )
    out_np[sw, :, 13] = f13_new
    return torch.from_numpy(out_np)


def canonicalize_site_callout_tokens(
    tokens: torch.Tensor,
    sw: torch.Tensor,
    *,
    num_callout_acts: int = NUM_CALLOUT_ACTS,
) -> torch.Tensor:
    """Out-of-place, ``torch.compile``-safe relabeling of site-call ``f13`` (0.5 <-> 1.0) on swapped rows.

    Matches ``sim/core_obs.inc`` (``BOMB`` / ``NOT_HERE`` / ``ROTATE`` emit ``f13 = payload * 0.5``,
    with ``0.5 = A``, ``1.0 = B``, ``0.0 = unknown``). Non-site callouts and unknown payloads stay
    untouched. Never mutates ``tokens``.
    """
    if tokens.ndim < 3 or tokens.shape[-1] < 14 or tokens.numel() == 0:
        return tokens
    if tokens.shape[:-2] != sw.shape:
        raise ValueError(
            f"tokens leading shape {tuple(tokens.shape[:-2])} != self_obs leading shape {tuple(sw.shape)}"
        )
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and not bool(sw.any()):
        return tokens
    is_call = (tokens[..., 5] > 0.5) & (tokens[..., 11] > 0.25) & (tokens[..., 11] < 0.75)
    scale = float(max(1, int(num_callout_acts) - 1))
    kind = torch.round(tokens[..., 12] * scale).clamp(0.0, scale).long()
    is_site = (
        sw.unsqueeze(-1)
        & is_call
        & (
            (kind == _SITE_CALL_KINDS[0])
            | (kind == _SITE_CALL_KINDS[1])
            | (kind == _SITE_CALL_KINDS[2])
        )
    )
    f13 = tokens[..., 13]
    is_a = is_site & ((f13 - 0.5).abs() < 0.1)
    is_b = is_site & ((f13 - 1.0).abs() < 0.1)
    half = torch.full_like(f13, 0.5)
    one = torch.full_like(f13, 1.0)
    f13_c = torch.where(is_a, one, torch.where(is_b, half, f13))
    return torch.cat((tokens[..., :13], f13_c.unsqueeze(-1), tokens[..., 14:]), dim=-1)


def _canonicalize_armed_site_obs_cpu_np(
    self_obs: torch.Tensor,
    nav_obs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fast CPU NumPy path for ``canonicalize_armed_site_obs`` (exact zero-copy if no B-armed row)."""
    if self_obs.shape[-1] <= _SO_IN_SITE_IDX or self_obs.numel() == 0:
        return self_obs, nav_obs
    if nav_obs is not None and nav_obs.shape[:-1] != self_obs.shape[:-1]:
        raise ValueError(
            f"nav_obs leading shape {tuple(nav_obs.shape[:-1])} != self_obs leading shape {tuple(self_obs.shape[:-1])}"
        )
    so_np = self_obs.detach().numpy()
    sw = (so_np[..., _SO_ARMED_B_IDX] > 0.5) & (so_np[..., _SO_ARMED_A_IDX] <= 0.5)
    if not bool(sw.any()):
        return self_obs, nav_obs
    so_c = np.array(so_np, copy=True)
    tmp_blk = so_c[..., _SO_SITE_A_BLK][sw].copy()
    so_c[..., _SO_SITE_A_BLK][sw] = so_c[..., _SO_SITE_B_BLK][sw]
    so_c[..., _SO_SITE_B_BLK][sw] = tmp_blk
    tmp_flag = so_c[..., _SO_ARMED_A_IDX][sw].copy()
    so_c[..., _SO_ARMED_A_IDX][sw] = so_c[..., _SO_ARMED_B_IDX][sw]
    so_c[..., _SO_ARMED_B_IDX][sw] = tmp_flag
    ins_sw = so_c[..., _SO_IN_SITE_IDX][sw]
    so_c[..., _SO_IN_SITE_IDX][sw] = np.where(ins_sw == 0.0, 0.0, 0.0 - ins_sw)
    so_out = torch.from_numpy(so_c)
    if nav_obs is None or nav_obs.shape[-1] < 26:
        return so_out, nav_obs
    nv_c = np.array(nav_obs.detach().numpy(), copy=True)
    tmp_na = nv_c[..., _NAV_SITE_A][sw].copy()
    nv_c[..., _NAV_SITE_A][sw] = nv_c[..., _NAV_SITE_B][sw]
    nv_c[..., _NAV_SITE_B][sw] = tmp_na
    if nv_c.shape[-1] >= 32:
        tmp_ka = nv_c[..., _NAV_K6_A_BLK][sw].copy()
        nv_c[..., _NAV_K6_A_BLK][sw] = nv_c[..., _NAV_K6_B_BLK][sw]
        nv_c[..., _NAV_K6_B_BLK][sw] = tmp_ka
    return so_out, torch.from_numpy(nv_c)


def canonicalize_armed_site_obs(
    self_obs: torch.Tensor,
    nav_obs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Canonicalize post-plant single-site observations into ``[armed, other]`` slots.

    When exactly Site B is armed according to the agent's own K6-masked flags
    (``self_obs[..., 24] > 0.5`` and ``self_obs[..., 23] <= 0.5``), swaps Site A <-> Site B:
      - ``self_obs``: ``[17:20] <-> [20:23]``, ``[23] <-> [24]``, and negates ``[30]`` (``in_site``,
        preserving ``+0.0``).
      - ``nav_obs`` (if provided and width >= 26): ``[16:21] <-> [21:26]``, and if width >= 32,
        K6 site knowledge ``[28:30] <-> [30:32]``.

    Note: ``encode_obs`` also relabels received ``BOMB``/``NOT_HERE``/``ROTATE`` callout token
    payloads ``f13`` (``0.5 <-> 1.0``) on swapped rows via :func:`canonicalize_site_callout_tokens`
    so ``Z_2(A<->B)`` invariance holds under ``TS_RULE_TEAM_COMMS`` as well (when sites do not
    overlap). Raises ``ValueError`` if ``nav_obs`` leading dimensions disagree with ``self_obs``.
    Pre-plant, dead, unknown-K6, and dual-armed K6 ticks (A-first tie-break matching
    ``sim/core_sensors.inc`` and :func:`compute_armed_ego_compass_features`) pass through
    unchanged. Zero extra parameters, zero oracle leak, out-of-place and ``torch.compile``-safe.
    """
    if self_obs.shape[-1] <= _SO_IN_SITE_IDX or self_obs.numel() == 0:
        return self_obs, nav_obs
    if nav_obs is not None and nav_obs.shape[:-1] != self_obs.shape[:-1]:
        raise ValueError(
            f"nav_obs leading shape {tuple(nav_obs.shape[:-1])} != self_obs leading shape {tuple(self_obs.shape[:-1])}"
        )
    arm_a = self_obs[..., _SO_ARMED_A_IDX] > 0.5
    arm_b = self_obs[..., _SO_ARMED_B_IDX] > 0.5
    sw = arm_b & (~arm_a)
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and not bool(sw.any()):
        return self_obs, nav_obs
    sw_1 = sw.unsqueeze(-1)
    a_blk = torch.where(sw_1, self_obs[..., _SO_SITE_B_BLK], self_obs[..., _SO_SITE_A_BLK])
    b_blk = torch.where(sw_1, self_obs[..., _SO_SITE_A_BLK], self_obs[..., _SO_SITE_B_BLK])
    a_flg = torch.where(
        sw_1,
        self_obs[..., _SO_ARMED_B_IDX : _SO_ARMED_B_IDX + 1],
        self_obs[..., _SO_ARMED_A_IDX : _SO_ARMED_A_IDX + 1],
    )
    b_flg = torch.where(
        sw_1,
        self_obs[..., _SO_ARMED_A_IDX : _SO_ARMED_A_IDX + 1],
        self_obs[..., _SO_ARMED_B_IDX : _SO_ARMED_B_IDX + 1],
    )
    in_s = self_obs[..., _SO_IN_SITE_IDX : _SO_IN_SITE_IDX + 1]
    in_s_neg = torch.where(in_s == 0.0, torch.zeros_like(in_s), 0.0 - in_s)
    in_s_c = torch.where(sw_1, in_s_neg, in_s)
    so_out = torch.cat(
        (
            self_obs[..., :17],
            a_blk,
            b_blk,
            a_flg,
            b_flg,
            self_obs[..., 25:30],
            in_s_c,
            self_obs[..., 31:],
        ),
        dim=-1,
    )
    if nav_obs is None or nav_obs.shape[-1] < 26:
        return so_out, nav_obs
    nv_a = torch.where(sw_1, nav_obs[..., _NAV_SITE_B], nav_obs[..., _NAV_SITE_A])
    nv_b = torch.where(sw_1, nav_obs[..., _NAV_SITE_A], nav_obs[..., _NAV_SITE_B])
    if nav_obs.shape[-1] >= 32:
        k6_a = torch.where(sw_1, nav_obs[..., _NAV_K6_B_BLK], nav_obs[..., _NAV_K6_A_BLK])
        k6_b = torch.where(sw_1, nav_obs[..., _NAV_K6_A_BLK], nav_obs[..., _NAV_K6_B_BLK])
        nv_out = torch.cat(
            (nav_obs[..., :16], nv_a, nv_b, nav_obs[..., 26:28], k6_a, k6_b, nav_obs[..., 32:]),
            dim=-1,
        )
    else:
        nv_out = torch.cat((nav_obs[..., :16], nv_a, nv_b, nav_obs[..., 26:]), dim=-1)
    return so_out, nv_out


def compute_armed_flip_seq(self_obs_seq: torch.Tensor) -> torch.Tensor:
    """Return ``(T, ...)`` bool mask True at ``t`` when ``(armed_a, armed_b)`` changes on ``t -> t+1``.

    Matches ``done_seq`` indexing in :meth:`TactiSwarmAgent.compute_jepa_losses`: the final row
    ``t = T - 1`` is always ``False``. Strictly reads the agent's own K6-masked armed flags
    (``self_obs[..., 23]`` and ``self_obs[..., 24]``), so it catches ``0->A``, ``0->B``,
    ``A<->B``, and disarming transitions without oracle leakage. Out-of-place, branchless,
    zero host sync, and ``torch.compile``-safe.
    """
    if self_obs_seq.ndim < 2 or self_obs_seq.shape[-1] <= _SO_ARMED_B_IDX:
        raise ValueError(
            f"compute_armed_flip_seq requires ndim >= 2 and last dim >= {_SO_ARMED_B_IDX + 1}, "
            f"got shape {tuple(self_obs_seq.shape)}"
        )
    arm_a = self_obs_seq[..., _SO_ARMED_A_IDX] > 0.5
    arm_b = self_obs_seq[..., _SO_ARMED_B_IDX] > 0.5
    if self_obs_seq.shape[0] <= 1:
        return torch.zeros_like(arm_a, dtype=torch.bool)
    flips = (arm_a[:-1] != arm_a[1:]) | (arm_b[:-1] != arm_b[1:])
    tail = torch.zeros_like(arm_a[-1:], dtype=torch.bool)
    return torch.cat((flips, tail), dim=0)


# World-frame site delta & armed-flag slots masked from self_encoder on K6-armed ticks by
# --use-armed-site-mask (Z_2(A<->B)-equivariant: {17<->20, 18<->21, 23<->24} maps onto itself;
# preserves plant_prog [19,22], defuse_prog [25], fuse_norm [26], tick/alive [27:30], and in_site [30]).
_SO_ARMED_MASK_IDXS = (17, 18, 20, 21, 23, 24)


def _mask_armed_site_self_obs_cpu_np(self_obs: torch.Tensor) -> torch.Tensor:
    """Fast CPU NumPy path for ``mask_armed_site_self_obs`` (exact zero-copy if no armed row)."""
    if self_obs.shape[-1] <= _SO_IN_SITE_IDX or self_obs.numel() == 0:
        return self_obs
    so_np = self_obs.detach().numpy()
    am = (so_np[..., _SO_ARMED_A_IDX] > 0.5) | (so_np[..., _SO_ARMED_B_IDX] > 0.5)
    if not bool(am.any()):
        return self_obs
    so_c = np.array(so_np, copy=True)
    for idx in _SO_ARMED_MASK_IDXS:
        so_c[..., idx][am] = 0.0
    return torch.from_numpy(so_c)


def mask_armed_site_self_obs(self_obs: torch.Tensor) -> torch.Tensor:
    """Zero world-frame site deltas ``[17,18,20,21]`` and armed flags ``[23,24]`` on K6-armed ticks.

    Intended strictly for the ``self_encoder`` input inside ``encode_obs`` (and ``stems["proprio"]``
    when ``use_world_core=True``) so legacy world-frame site weights cannot fight
    ``armed_ego_compass`` / ``GridPropPlanner`` / ``armed_site_canon``. Caller tensors and
    downstream honest-view consumers (``armed_ego_compass``, ``GridPropPlanner``,
    ``armed_relative_nav_features``, ``canonicalize_armed_site_obs``, masks, critic) keep unmasked
    ``self_obs``. Strictly ``Z_2(A<->B)``-equivariant (NOT invariant alone: ``in_site[30]``,
    ``plant_prog[19,22]``, and ``nav_obs`` still carry site identity unless paired with
    ``use_armed_site_canon=True``). Pre-plant, dead, and unknown-K6 ticks pass through
    bit-identically. Zero extra params, out-of-place, zero CUDA host sync, and ``torch.compile``-safe.
    """
    if self_obs.shape[-1] <= _SO_IN_SITE_IDX or self_obs.numel() == 0:
        return self_obs
    am = (self_obs[..., _SO_ARMED_A_IDX] > 0.5) | (self_obs[..., _SO_ARMED_B_IDX] > 0.5)
    if (
        self_obs.device.type == "cpu"
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not bool(am.any())
    ):
        return self_obs
    am_1 = am.unsqueeze(-1)
    z2 = torch.zeros_like(self_obs[..., 17:19])
    return torch.cat(
        (
            self_obs[..., :17],
            torch.where(am_1, z2, self_obs[..., 17:19]),
            self_obs[..., 19:20],
            torch.where(am_1, z2, self_obs[..., 20:22]),
            self_obs[..., 22:23],
            torch.where(am_1, z2, self_obs[..., 23:25]),
            self_obs[..., 25:],
        ),
        dim=-1,
    )


class TactiSwarmAgent(nn.Module):
    """Scale-Agnostic Nano Tactical Swarm Agent (deployed policy + JEPA + Belief Ghosts).

    Strict Nano Arena budget: <= 850,000 total parameters and < 5 ms CPU B=5 latency.
    """

    def __init__(
        self,
        self_obs_dim: int = SELF_OBS_DIM,
        num_rays: int = NUM_RAYS,
        ray_feat_dim: int = RAY_FEAT_DIM,
        token_dim: int = TOKEN_DIM,
        rule_card_dim: int = RULE_CARD_DIM,
        d_model: int = 128,
        num_heads: int = 4,
        attn_dim: int = 64,
        num_attn_layers: int = 2,
        ffn_dim: int = 192,
        phys_dim: int = 32,
        team_dim: int = 24,
        opp_dim: int = 24,
        dyn_hidden: int = 160,
        num_ghosts: int = 3,
        use_jepa: bool = True,
        use_vq_radio: bool = False,
        use_voice_film: bool = False,
        tactic_dim: int = TACTIC_DIM,
        use_stance_mask: bool = False,
        multiscale_mingru: bool = False,
        use_nav_obs: bool = False,
        nav_obs_dim: int = NAV_OBS_DIM,
        strip_jepa_dyn: bool = False,
        use_macro_mingru: bool = False,
        macro_dim: int = MACRO_MINGRU_DIM,
        use_macro_manager: bool = False,
        use_macro_radio: bool = False,
        use_world_core: bool = False,
        action_embed_dim: int = CANONICAL_ACTION_DIM,
        action_encoder_norm: bool = True,
        clock_ratio: float = 1.0,
        use_visual_cross_attn: bool = False,
        use_audio_stem: bool = False,
        use_pixel_stem: bool = False,
        visual_refresh_stride: int = 1,
        audio_dim: int = AUDIO_DIM,
        audio_ears: int = AUDIO_EARS,
        use_spatial_wm: bool = False,
        spatial_wm_grid: int = 16,
        use_swm_sighting_mem: bool = False,
        swm_active_crop: bool = False,
        swm_sighting_use_static: bool = SWM_SIGHTING_DEFAULT_USE_STATIC,
        swm_sighting_channels: int = SWM_SIGHTING_DEFAULT_CHANNELS,
        strip_belief_ghost: bool = False,
        ego_move_frame: bool = False,
        use_local_geo_skip: bool = False,
        use_structured_rays: bool = False,
        use_slam_obs: bool = False,
        use_spatial_mem: bool = False,
        use_move_mask: bool = False,
        num_aim_deltas: int = NUM_AIM_DELTAS,
        use_dir_move_head: bool = False,
        use_unit_bearing_enc: bool = False,
        num_stance_acts: int = NUM_STANCE_ACTS,
        armed_relative_nav: bool = False,
        use_callout_head: bool = False,
        num_callout_acts: int = NUM_CALLOUT_ACTS,
        comms_trained: bool = False,
        use_horizon_pyramid: bool = False,
        pyramid_dim: int = PYRAMID_LATENT_DIM,
        pyramid_grid_size: int = PYRAMID_GRID_SIZE,
        strip_pyramid_decoders: bool = False,
        use_macro_counterfactual: bool = False,
        cf_planner_dim: int = CF_LATENT_DIM,
        cf_rollout_steps: int = CF_ROLLOUT_STEPS,
        cf_q_bins: int = CF_Q_BINS,
        cf_q_vmin: float | None = None,
        cf_q_vmax: float | None = None,
        strip_cf_decoders: bool = False,
        use_proprio_slip: bool = False,
        use_revisit_mem: bool = False,
        revisit_local_ring: bool = False,
        spatial_mem_local_ring: bool = False,
        use_armed_ego_compass: bool = False,
        use_armed_site_canon: bool = False,
        use_armed_site_mask: bool = False,
        use_grid_prop: bool = False,
        nav_split_tile_flags: bool = False,
        use_static_map_obs: bool = False,
        static_map_pool_mode: str = "adaptive",
        use_match_brief: bool = False,
        use_dynamic_map_planner: bool = False,
        use_aim_comp_move: bool = False,
        use_reload_head: bool = False,
        use_macro_option_film: bool = False,
        use_macro_move_film: bool = False,
    ) -> None:
        super().__init__()
        if str(static_map_pool_mode) not in VALID_STATIC_MAP_POOL_MODES:
            raise ValueError(
                f"static_map_pool_mode must be one of {VALID_STATIC_MAP_POOL_MODES}, "
                f"got {static_map_pool_mode!r}"
            )
        if bool(use_dynamic_map_planner) and not bool(use_static_map_obs):
            raise ValueError("use_dynamic_map_planner=True requires use_static_map_obs=True")
        if bool(use_aim_comp_move) and not bool(use_dir_move_head):
            raise ValueError("use_aim_comp_move=True requires use_dir_move_head=True")
        if bool(use_aim_comp_move) and not bool(ego_move_frame):
            raise ValueError("use_aim_comp_move=True requires ego_move_frame=True")
        if bool(revisit_local_ring) and not bool(use_revisit_mem):
            raise ValueError("revisit_local_ring=True requires use_revisit_mem=True")
        if bool(spatial_mem_local_ring) and not bool(use_spatial_mem):
            raise ValueError("spatial_mem_local_ring=True requires use_spatial_mem=True")
        if bool(use_armed_ego_compass) and int(self_obs_dim) <= _SO_IN_SITE_IDX:
            raise ValueError(
                f"use_armed_ego_compass requires self_obs_dim >= {_SO_IN_SITE_IDX + 1}, got {self_obs_dim}"
            )
        if bool(use_armed_site_canon) and int(self_obs_dim) <= _SO_IN_SITE_IDX:
            raise ValueError(
                f"use_armed_site_canon requires self_obs_dim >= {_SO_IN_SITE_IDX + 1}, got {self_obs_dim}"
            )
        if bool(use_armed_site_mask) and int(self_obs_dim) <= _SO_IN_SITE_IDX:
            raise ValueError(
                f"use_armed_site_mask requires self_obs_dim >= {_SO_IN_SITE_IDX + 1}, got {self_obs_dim}"
            )
        if bool(use_grid_prop) and int(self_obs_dim) <= _SO_IN_SITE_IDX:
            raise ValueError(
                f"use_grid_prop requires self_obs_dim >= {_SO_IN_SITE_IDX + 1}, got {self_obs_dim}"
            )
        if bool(nav_split_tile_flags) and (
            not bool(use_nav_obs) or bool(use_world_core) or int(nav_obs_dim) < 16
        ):
            raise ValueError(
                "nav_split_tile_flags needs use_nav_obs=True, nav_obs_dim >= 16 and use_world_core=False"
            )
        if bool(armed_relative_nav) and (
            not bool(use_nav_obs) or bool(use_world_core) or int(nav_obs_dim) < 26
        ):
            raise ValueError(
                "armed_relative_nav needs use_nav_obs=True, nav_obs_dim >= 26 and use_world_core=False"
            )
        if not math.isfinite(float(clock_ratio)) or float(clock_ratio) <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        if int(visual_refresh_stride) < 1:
            raise ValueError(f"visual_refresh_stride must be >= 1, got {visual_refresh_stride}")
        if (bool(use_audio_stem) or bool(use_pixel_stem)) and not bool(use_world_core):
            raise ValueError(
                "use_audio_stem and use_pixel_stem require TactiSwarmAgent(use_world_core=True)"
            )
        if bool(use_local_geo_skip) and not bool(use_nav_obs):
            raise ValueError("use_local_geo_skip requires use_nav_obs=True")
        if int(num_aim_deltas) not in (NUM_AIM_DELTAS, NUM_AIM_DELTAS_FINE):
            raise ValueError(
                f"num_aim_deltas must be {NUM_AIM_DELTAS} or {NUM_AIM_DELTAS_FINE}, got {num_aim_deltas}"
            )
        if int(num_stance_acts) not in _VALID_NUM_STANCE_ACTS:
            raise ValueError(f"num_stance_acts must be one of {_VALID_NUM_STANCE_ACTS}, got {num_stance_acts}")
        if int(num_callout_acts) < 2:
            raise ValueError(f"num_callout_acts must be >= 2, got {num_callout_acts}")
        if bool(use_dir_move_head) and (not bool(use_nav_obs) or not bool(ego_move_frame)):
            raise ValueError("use_dir_move_head requires use_nav_obs=True and ego_move_frame=True")
        if bool(use_dir_move_head) and int(nav_obs_dim) < 26:
            raise ValueError(f"use_dir_move_head requires nav_obs_dim >= 26, got {nav_obs_dim}")
        if bool(use_unit_bearing_enc) and int(token_dim) < 10:
            raise ValueError(f"use_unit_bearing_enc requires token_dim >= 10, got {token_dim}")
        self.self_obs_dim = self_obs_dim
        self.num_rays = num_rays
        self.ray_feat_dim = ray_feat_dim
        self.token_dim = token_dim
        self.rule_card_dim = rule_card_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.attn_dim = attn_dim
        self.num_attn_layers = num_attn_layers
        self.ffn_dim = ffn_dim
        self.phys_dim = phys_dim
        self.team_dim = team_dim
        self.opp_dim = opp_dim
        self.social_dim = team_dim + opp_dim
        self.dyn_hidden = dyn_hidden
        self.num_ghosts = num_ghosts
        self.use_jepa = use_jepa
        self.use_vq_radio = bool(use_vq_radio)
        self.use_voice_film = bool(use_voice_film)
        self.tactic_dim = int(tactic_dim)
        self.use_stance_mask = bool(use_stance_mask)
        self.multiscale_mingru = bool(multiscale_mingru)
        self.use_nav_obs = bool(use_nav_obs)
        self.nav_obs_dim = int(nav_obs_dim)
        self.strip_jepa_dyn = bool(strip_jepa_dyn)
        self.use_macro_mingru = bool(use_macro_mingru)
        self.macro_dim = int(macro_dim)
        self.use_macro_manager = bool(use_macro_manager)
        self.use_macro_option_film = bool(use_macro_option_film)
        if self.use_macro_option_film and not self.use_macro_manager:
            raise ValueError("use_macro_option_film=True requires use_macro_manager=True")
        self.use_macro_move_film = bool(use_macro_move_film)
        if self.use_macro_move_film and not self.use_macro_manager:
            raise ValueError("use_macro_move_film=True requires use_macro_manager=True")
        self.use_macro_radio = bool(use_macro_radio)
        self.use_world_core = bool(use_world_core)
        self.action_embed_dim = int(action_embed_dim)
        self.action_encoder_norm = bool(action_encoder_norm)
        self.clock_ratio = float(clock_ratio)
        self.use_audio_stem = bool(use_audio_stem)
        self.use_pixel_stem = bool(use_pixel_stem)
        self.use_visual_cross_attn = bool(use_visual_cross_attn or self.use_pixel_stem)
        self.visual_refresh_stride = int(visual_refresh_stride)
        self.audio_dim = int(audio_dim)
        self.audio_ears = int(audio_ears)
        self.use_spatial_wm = bool(use_spatial_wm)
        self.spatial_wm_grid = int(spatial_wm_grid)
        self.use_swm_sighting_mem = bool(use_swm_sighting_mem)
        if self.use_swm_sighting_mem and not self.use_spatial_wm:
            raise ValueError("use_swm_sighting_mem=True requires use_spatial_wm=True")
        self.swm_active_crop = bool(swm_active_crop)
        if self.swm_active_crop and not self.use_spatial_wm:
            raise ValueError("swm_active_crop=True requires use_spatial_wm=True")
        if int(swm_sighting_channels) < 1:
            raise ValueError(f"swm_sighting_channels must be >= 1, got {swm_sighting_channels}")
        self.swm_sighting_use_static = bool(swm_sighting_use_static)
        self.swm_sighting_channels = int(swm_sighting_channels)
        self.strip_belief_ghost = bool(strip_belief_ghost)
        self.ego_move_frame = bool(ego_move_frame)
        self.use_local_geo_skip = bool(use_local_geo_skip)
        self.use_structured_rays = bool(use_structured_rays)
        self.use_slam_obs = bool(use_slam_obs)
        self.use_spatial_mem = bool(use_spatial_mem)
        self.use_move_mask = bool(use_move_mask)
        self.num_aim_deltas = int(num_aim_deltas)
        self.use_dir_move_head = bool(use_dir_move_head)
        self.use_proprio_slip = bool(use_proprio_slip)
        self.use_revisit_mem = bool(use_revisit_mem)
        self.revisit_local_ring = bool(revisit_local_ring)
        self.spatial_mem_local_ring = bool(spatial_mem_local_ring)
        self.use_static_map_obs = bool(use_static_map_obs)
        self.static_map_pool_mode = str(static_map_pool_mode)
        self.use_match_brief = bool(use_match_brief)
        self.use_dynamic_map_planner = bool(use_dynamic_map_planner)
        self.use_aim_comp_move = bool(use_aim_comp_move)
        self.use_reload_head = bool(use_reload_head)
        self.use_armed_ego_compass = bool(use_armed_ego_compass)
        self.use_armed_site_canon = bool(use_armed_site_canon)
        self.use_armed_site_mask = bool(use_armed_site_mask)
        self.use_grid_prop = bool(use_grid_prop)
        self.nav_split_tile_flags = bool(nav_split_tile_flags)
        self.use_unit_bearing_enc = bool(use_unit_bearing_enc)
        self.num_stance_acts = int(num_stance_acts)
        self.armed_relative_nav = bool(armed_relative_nav)
        self.use_callout_head = bool(use_callout_head)
        self.num_callout_acts = int(num_callout_acts)
        self.comms_trained = bool(comms_trained)
        if int(pyramid_dim) < 8:
            raise ValueError(f"pyramid_dim must be >= 8, got {pyramid_dim}")
        if int(pyramid_grid_size) < 2:
            raise ValueError(f"pyramid_grid_size must be >= 2, got {pyramid_grid_size}")
        self.use_horizon_pyramid = bool(use_horizon_pyramid)
        self.pyramid_dim = int(pyramid_dim)
        self.pyramid_grid_size = int(pyramid_grid_size)
        self.strip_pyramid_decoders = bool(strip_pyramid_decoders)
        if int(cf_planner_dim) < 8:
            raise ValueError(f"cf_planner_dim must be >= 8, got {cf_planner_dim}")
        if not (2 <= int(cf_rollout_steps) <= 4):
            raise ValueError(f"cf_rollout_steps must be in [2, 4], got {cf_rollout_steps}")
        if int(cf_q_bins) < 3:
            raise ValueError(f"cf_q_bins must be >= 3, got {cf_q_bins}")
        if (cf_q_vmin is None) != (cf_q_vmax is None):
            raise ValueError("cf_q_vmin and cf_q_vmax must both be provided or both omitted")
        resolved_cf_q_vmin = float(CF_Q_VMIN if cf_q_vmin is None else cf_q_vmin)
        resolved_cf_q_vmax = float(CF_Q_VMAX if cf_q_vmax is None else cf_q_vmax)
        if not (math.isfinite(resolved_cf_q_vmin) and math.isfinite(resolved_cf_q_vmax)):
            raise ValueError(f"cf_q_vmin/cf_q_vmax must be finite, got ({resolved_cf_q_vmin}, {resolved_cf_q_vmax})")
        if resolved_cf_q_vmax <= resolved_cf_q_vmin:
            raise ValueError(
                f"cf_q_vmax ({resolved_cf_q_vmax}) must exceed cf_q_vmin ({resolved_cf_q_vmin})"
            )
        self.use_macro_counterfactual = bool(use_macro_counterfactual)
        self.cf_planner_dim = int(cf_planner_dim)
        self.cf_rollout_steps = int(cf_rollout_steps)
        self.cf_q_bins = int(cf_q_bins)
        self.cf_q_vmin = resolved_cf_q_vmin
        self.cf_q_vmax = resolved_cf_q_vmax
        self.strip_cf_decoders = bool(strip_cf_decoders)
        # Whether the env this agent plays in runs TS_RULE_DYNAMIC_MOVEMENT (bit 24). No observation carries
        # that bit (``rule_card`` encodes bits 0..7 only), so whoever builds the env sets it here; every stance
        # mask then masks EVADE when it is False. Runtime-only: not a buffer, not saved in checkpoints. ``None``
        # keeps the old default (EVADE maskable-valid for an 8-action head, which training always runs with).
        self.env_dynamic_movement: bool | None = None
        # Runtime-only mirror of TS_RULE_TACTICAL_REALISM (bit 12, not carried in rule_card[8..15]).
        # ``None`` defaults to True (Era-6 realism) in compute_effective_aim_delta_rad.
        self.env_realism_rules: bool | None = None

        ray_in_dim = num_rays * ray_feat_dim
        entity_in_dim = token_dim + (UNIT_BEARING_DIM if self.use_unit_bearing_enc else 0)

        if self.use_world_core:
            # Tier 1: Decoupled additive base stems inside LN_base + post-base zero-gated
            # residual modality stems + isolated zero-gated visual cross-attention hook.
            base_stems: dict[str, nn.Module] = {
                "proprio": _layer_init(nn.Linear(self_obs_dim, d_model, bias=False)),
                "ray": RayBaseStem(
                    ray_in_dim,
                    d_model=d_model,
                    use_structured_rays=self.use_structured_rays,
                    num_rays=num_rays,
                ),
            }
            if self.use_nav_obs:
                base_stems["nav"] = NavBaseStem(self.nav_obs_dim, d_model=d_model)
            base_stems["rule"] = _layer_init(nn.Linear(rule_card_dim, d_model, bias=False))

            self.stems: ModularStemBank | None = ModularStemBank(
                base_stems,
                d_model=d_model,
                use_visual_cross_attn=self.use_visual_cross_attn,
                num_heads=num_heads,
                attn_dim=attn_dim,
            )
            if self.use_audio_stem:
                self.stems.register_residual_stem(
                    "audio",
                    AudioEnvelopeStem(
                        audio_dim=self.audio_dim,
                        d_model=d_model,
                        num_ears=self.audio_ears,
                    ),
                    apply_norm=False,
                )
            self.pixel_stem: NanoPatchPixelStem | None = (
                NanoPatchPixelStem(d_model=d_model) if self.use_pixel_stem else None
            )
            self.entity_encoder = nn.Sequential(
                _layer_init(nn.Linear(entity_in_dim, d_model)),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.action_encoder: ActionEncoder | None = ActionEncoder(
                ACTION_OH_DIM,
                action_embed_dim=self.action_embed_dim,
                use_norm=self.action_encoder_norm,
            )

            # Tier 2: Universal clock-aware game-agnostic WorldCore.
            self.world_core: WorldCore | None = WorldCore(
                d_model=d_model,
                num_heads=num_heads,
                attn_dim=attn_dim,
                num_attn_layers=num_attn_layers,
                ffn_dim=ffn_dim,
                phys_dim=phys_dim,
                team_dim=team_dim,
                opp_dim=opp_dim,
                action_embed_dim=self.action_embed_dim,
                dyn_hidden=dyn_hidden,
                multiscale_mingru=self.multiscale_mingru,
                strip_jepa_dyn=self.strip_jepa_dyn,
                use_vq_radio=self.use_vq_radio,
                use_macro_mingru=self.use_macro_mingru,
                macro_dim=self.macro_dim,
                use_macro_radio=self.use_macro_radio,
                clock_ratio=self.clock_ratio,
            )

            # Tier 3: TactiSwarm SMDP Macro Manager, Actor Heads, Belief Ghosts & Voice-FiLM.
            mgr_in_dim = (
                d_model
                + (self.macro_dim if self.use_macro_mingru else 0)
                + (MACRO_RADIO_DIM if self.use_macro_radio else 0)
            )
            self.macro_manager: MacroManager | None = (
                MacroManager(in_dim=mgr_in_dim) if self.use_macro_manager else None
            )

            actor_in_dim = (
                d_model
                + phys_dim
                + self.social_dim
                + (self.macro_dim if self.use_macro_mingru else 0)
                + (MACRO_OPTION_EMBED_DIM if self.use_macro_manager else 0)
                + (MACRO_RADIO_DIM if self.use_macro_radio else 0)
            )
            self.actor_trunk = nn.Sequential(
                _layer_init(nn.Linear(actor_in_dim, d_model)),
                nn.SiLU(),
            )
            self.move_head = _layer_init(nn.Linear(d_model, NUM_MOVE_DIRS), std=0.01)
            self.aim_head = _layer_init(nn.Linear(d_model, self.num_aim_deltas), std=0.01)
            self.stance_head = _layer_init(nn.Linear(d_model, self.num_stance_acts), std=0.01)

            self.jepa = MiniJEPAHead(
                d_model=d_model,
                phys_dim=phys_dim,
                opp_dim=opp_dim,
                dyn_hidden=dyn_hidden,
                num_ghosts=num_ghosts,
                strip_dyn=self.strip_jepa_dyn,
                strip_ghost=self.strip_belief_ghost,
                external_dyn=True,
                clock_ratio=self.clock_ratio,
            )
            assert self.world_core is not None and self.action_encoder is not None
            object.__setattr__(self.jepa, "_wc_refs", (self.world_core, self.action_encoder))
            social_film_in_dim = 2 * d_model  # Game-agnostic [h_t, dh_t] slice (256d)
        else:
            self.stems = None
            self.action_encoder = None
            self.world_core = None
            self.pixel_stem = None

            # Preserve exact legacy module creation order for bit-identical RNG initialization.
            # 1. Lightweight MLP over the 24-ray visibility/cover fan (48 -> 48).
            # Using pure Linear layers avoids oneDNN Conv1d CPU multi-thread thrashing at B=5.
            if self.use_structured_rays:
                self.ray_encoder: nn.Module = StructuredRayMLP(
                    num_rays=num_rays,
                    ray_feat_dim=ray_feat_dim,
                    win_hidden=8,
                    out_dim=48,
                )
            else:
                self.ray_encoder = nn.Sequential(
                    _layer_init(nn.Linear(ray_in_dim, 48)),
                    nn.SiLU(),
                )

            # Tier 2A / Phase 4 Slice 4.1: optional static geodesic compass + 360-deg move clearance.
            self.nav_encoder: nn.Sequential | None = (
                nn.Sequential(
                    _layer_init(nn.Linear(self.nav_obs_dim, 32)),
                    nn.SiLU(),
                )
                if self.use_nav_obs
                else None
            )
            nav_embed_dim = 32 if self.use_nav_obs else 0

            # Self + Ray + (optional Nav) + Rule-Card -> d_model self token.
            self.self_encoder = nn.Sequential(
                _layer_init(nn.Linear(self_obs_dim + 48 + nav_embed_dim + rule_card_dim, d_model)),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

            # 2. Permutation-equivariant entity token encoder + 2x Masked Cross-Attention + DeepSets.
            self.entity_encoder = nn.Sequential(
                _layer_init(nn.Linear(entity_in_dim, d_model)),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.cross_attn_layers = nn.ModuleList(
                [
                    MaskedCrossAttentionBlock(
                        d_model=d_model, num_heads=num_heads, attn_dim=attn_dim, ffn_dim=ffn_dim
                    )
                    for _ in range(num_attn_layers)
                ]
            )
            # Fuse [attended_self (D), masked_mean (D), masked_max (D)] -> h_t (D).
            self.fusion = nn.Sequential(
                _layer_init(nn.Linear(3 * d_model, d_model)),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

            # 3. Factorized MinGRU temporal contexts.
            ctx_in_dim = 2 * d_model + ACTION_OH_DIM  # [h_t, dh_t, prev_act_oh]
            if self.multiscale_mingru:
                self.phys_mingru = MinGRUCell(
                    ctx_in_dim,
                    phys_dim,
                    gate_bias_range=(-1.0, -4.0),
                    clock_ratio=self.clock_ratio,
                )
                self.social_mingru = MinGRUCell(
                    ctx_in_dim,
                    self.social_dim,
                    gate_bias_range=(-1.0, -4.0),
                    gate_bias_blocks=(team_dim, opp_dim),
                    clock_ratio=self.clock_ratio,
                )
            else:
                self.phys_mingru = MinGRUCell(ctx_in_dim, phys_dim, clock_ratio=self.clock_ratio)
                self.social_mingru = MinGRUCell(ctx_in_dim, self.social_dim, clock_ratio=self.clock_ratio)

            # 3b. Phase 4 Slice 4.2 optional bounded slow-timescale macro_mingru (fed h_t only).
            self.macro_mingru: BoundedMacroMinGRUCell | None = (
                BoundedMacroMinGRUCell(
                    in_dim=d_model,
                    hidden_dim=self.macro_dim,
                    clock_ratio=self.clock_ratio,
                )
                if self.use_macro_mingru
                else None
            )

            # 3c. Phase 4 Slice 4.3b optional 1 Hz 4-bit Macro VQ-Radio.
            macro_tx_in = d_model + (self.macro_dim if self.use_macro_mingru else 0)
            self.macro_radio: MacroVQRadio | None = (
                MacroVQRadio(in_dim=macro_tx_in) if self.use_macro_radio else None
            )

            # 3d. Phase 4 Slice 4.3a optional team-correlated SMDP Macro Manager.
            mgr_in_dim = (
                d_model
                + (self.macro_dim if self.use_macro_mingru else 0)
                + (MACRO_RADIO_DIM if self.use_macro_radio else 0)
            )
            self.macro_manager: MacroManager | None = (
                MacroManager(in_dim=mgr_in_dim) if self.use_macro_manager else None
            )

            # 4. Factored Multi-Discrete Actor heads.
            actor_in_dim = (
                d_model
                + phys_dim
                + self.social_dim
                + (self.macro_dim if self.use_macro_mingru else 0)
                + (MACRO_OPTION_EMBED_DIM if self.use_macro_manager else 0)
                + (MACRO_RADIO_DIM if self.use_macro_radio else 0)
            )
            self.actor_trunk = nn.Sequential(
                _layer_init(nn.Linear(actor_in_dim, d_model)),
                nn.SiLU(),
            )
            self.move_head = _layer_init(nn.Linear(d_model, NUM_MOVE_DIRS), std=0.01)
            self.aim_head = _layer_init(nn.Linear(d_model, self.num_aim_deltas), std=0.01)
            self.stance_head = _layer_init(nn.Linear(d_model, self.num_stance_acts), std=0.01)

            # 5. Mini-JEPA dynamics + Belief Ghost decoder (always present for viewer & JEPA training).
            self.jepa = MiniJEPAHead(
                d_model=d_model,
                phys_dim=phys_dim,
                opp_dim=opp_dim,
                dyn_hidden=dyn_hidden,
                num_ghosts=num_ghosts,
                strip_dyn=self.strip_jepa_dyn,
                strip_ghost=self.strip_belief_ghost,
                clock_ratio=self.clock_ratio,
            )

            # 6. Phase 2D optional Semantically-Anchored VQ-Radio bottleneck.
            self.vq_radio: SemanticallyAnchoredVQRadio | None = (
                SemanticallyAnchoredVQRadio(d_model=d_model, team_dim=team_dim, out_dim=team_dim)
                if self.use_vq_radio
                else None
            )
            social_film_in_dim = ctx_in_dim

        # 5b. Phase R2 training-only spatial world-model heads (stripped at export -> 0 deployed params).
        self.spatial_wm: SpatialWorldModelHead | None = (
            SpatialWorldModelHead(
                d_model=d_model,
                phys_dim=phys_dim,
                opp_dim=opp_dim,
                grid_size=self.spatial_wm_grid,
                use_slam_obs=self.use_slam_obs,
                use_spatial_mem=self.use_spatial_mem,
                use_swm_sighting_mem=self.use_swm_sighting_mem,
                swm_active_crop=self.swm_active_crop,
                swm_sighting_use_static=self.swm_sighting_use_static,
                swm_sighting_channels=self.swm_sighting_channels,
            )
            if (self.use_spatial_wm and not self.strip_jepa_dyn)
            else None
        )

        # 7. Phase 2D optional Voice-to-Weights FiLM modulators (precomputed once per round).
        # Bias-free projection guarantees exact identity (scale=1, shift=0) when z_tactic == 0.
        if self.use_voice_film:
            self.voice_film_attn: FiLMModulator | None = FiLMModulator(self.tactic_dim, d_model, bias=False)
            self.voice_film_social_in: FiLMModulator | None = FiLMModulator(
                self.tactic_dim, social_film_in_dim, bias=False
            )
            self.voice_film_social_out: FiLMModulator | None = FiLMModulator(self.tactic_dim, self.social_dim, bias=False)
            self.voice_film_actor: FiLMModulator | None = FiLMModulator(self.tactic_dim, d_model, bias=False)
        else:
            self.voice_film_attn = None
            self.voice_film_social_in = None
            self.voice_film_social_out = None
            self.voice_film_actor = None

        # 8. Spatial R3 optional local-geometry residual skip into actor trunk output.
        # Placed strictly at the end of __init__ so legacy RNG order is bit-identical when False.
        if self.use_local_geo_skip:
            self.local_geo_skip: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(self.nav_obs_dim, 32)),
                nn.SiLU(),
                nn.Linear(32, d_model, bias=False),
            )
            nn.init.zeros_(self.local_geo_skip[2].weight)
        else:
            self.local_geo_skip = None

        # 9. Spatial R4 optional modules (placed strictly at end of __init__ for bit-identical legacy RNG).
        self.slam_encoder: SlamActorEncoder | None = (
            SlamActorEncoder(d_model=d_model) if self.use_slam_obs else None
        )
        self.spatial_mem: SpatialGridMemory | None = (
            SpatialGridMemory(d_model=d_model, local_ring=self.spatial_mem_local_ring)
            if self.use_spatial_mem
            else None
        )

        # 10. RFC #120 Slice N2 optional directional move residual head.
        # Placed strictly at the end of __init__ so legacy RNG order is bit-identical when False.
        self.dir_move_head: DirectionalMoveHead | None = (
            DirectionalMoveHead(d_model=d_model) if self.use_dir_move_head else None
        )

        # 11. ``--armed-relative-nav``: the armed site's nav block (armed_relative_nav_features), added
        # to the nav encoder's first layer through its own bias-free projection. Zero-initialised, so
        # a checkpoint that gains it plays bit-identically until training moves these weights. Created
        # last, so the RNG order of every earlier module is unchanged.
        self.armed_nav_proj: nn.Linear | None = (
            nn.Linear(ARMED_REL_NAV_DIM, 32, bias=False) if self.armed_relative_nav else None
        )
        if self.armed_nav_proj is not None:
            nn.init.zeros_(self.armed_nav_proj.weight)

        # 12. Team Communication RFC v7 Slice M2 + K5: optional 4th action head (callout, 20 values),
        # zero-initialized received-call kind embedding (gated on TOK_PING & f11==0.5), and
        # training-only auxiliary listener head predicting received call kinds.
        # Created strictly last so legacy RNG order is bit-identical when use_callout_head=False.
        # Initialized with silent bias (bias[0]=0, bias[1:]=-4.0) so untrained policies stay silent.
        if self.use_callout_head:
            self.callout_head: nn.Linear | None = _layer_init(
                nn.Linear(d_model, self.num_callout_acts), std=0.01
            )
            with torch.no_grad():
                assert self.callout_head.bias is not None
                self.callout_head.bias.fill_(DEFAULT_CALLOUT_INIT_BIAS)
                self.callout_head.bias[0] = 0.0
            self.call_kind_emb: nn.Embedding | None = nn.Embedding(self.num_callout_acts, d_model)
            nn.init.zeros_(self.call_kind_emb.weight)
            self.call_listener_head: nn.Linear | None = _layer_init(
                nn.Linear(d_model, self.num_callout_acts), std=0.01
            )
        else:
            self.callout_head = None
            self.call_kind_emb = None
            self.call_listener_head = None

        # 13. Multi-Horizon Anticipation Pyramid (RFC docs/rfc-horizon-pyramid.md).
        # Created strictly last so legacy RNG order is bit-identical when False.
        # `horizon_pyramid_bottleneck` stays deployed (~23k params, zero-init actor
        # residual -> bit-identical step-0 logits); `horizon_pyramid_decoders` is
        # export-strippable (0 deployed params, 0 ms inference).
        if self.use_horizon_pyramid:
            pyr_in_dim = (
                self.d_model
                + self.opp_dim
                + self.team_dim
                + (self.macro_dim if self.use_macro_mingru else 0)
            )
            self.horizon_pyramid_bottleneck: HorizonPyramidBottleneck | None = HorizonPyramidBottleneck(
                in_dim=pyr_in_dim,
                d_model=self.d_model,
                pyramid_dim=self.pyramid_dim,
            )
            self.horizon_pyramid_decoders: MultiHorizonPyramidDecoders | None = (
                None
                if self.strip_pyramid_decoders
                else MultiHorizonPyramidDecoders(
                    pyramid_dim=self.pyramid_dim,
                    grid_size=self.pyramid_grid_size,
                )
            )
        else:
            self.horizon_pyramid_bottleneck = None
            self.horizon_pyramid_decoders = None

        # 14. Slice 3 Counterfactual 8-branch Q^M_dist(s, o) + abstract macro rollout.
        # Created strictly after section 13 so RNG order is bit-identical when False.
        # `to_macro` is instantiated ONLY when use_macro_manager=True (live SMDP trains it).
        if self.use_macro_counterfactual:
            cf_in_dim = (
                self.d_model
                + self.opp_dim
                + self.team_dim
                + (self.macro_dim if self.use_macro_mingru else 0)
                + (self.pyramid_dim if self.use_horizon_pyramid else 0)
            )
            self.macro_cf_planner: CounterfactualMacroPlanner | None = CounterfactualMacroPlanner(
                in_dim=cf_in_dim,
                planner_dim=self.cf_planner_dim,
                num_options=MACRO_NUM_OPTIONS,
                q_bins=self.cf_q_bins,
                q_vmin=self.cf_q_vmin,
                q_vmax=self.cf_q_vmax,
                rollout_steps=self.cf_rollout_steps,
                use_to_macro=self.use_macro_manager,
            )
            self.macro_cf_decoders: CounterfactualMacroDecoders | None = (
                None
                if self.strip_cf_decoders
                else CounterfactualMacroDecoders(planner_dim=self.cf_planner_dim)
            )
        else:
            self.macro_cf_planner = None
            self.macro_cf_decoders = None

        # 15. Lean proprioceptive slip & block residual into actor trunk output (Backlog #2, #1011).
        # Created strictly last so legacy RNG order is bit-identical when False.
        # Bias-free throughout so SiLU(0)==0 guarantees exact zero residual on all masked ticks forever.
        if self.use_proprio_slip:
            self.proprio_slip_skip: nn.Sequential | None = nn.Sequential(
                _layer_init(nn.Linear(PROPRIO_SLIP_DIM, PROPRIO_SLIP_HIDDEN_DIM, bias=False)),
                nn.SiLU(),
                nn.Linear(PROPRIO_SLIP_HIDDEN_DIM, d_model, bias=False),
            )
            nn.init.zeros_(self.proprio_slip_skip[2].weight)
            self.register_buffer(
                "_proprio_ego_mat", torch.from_numpy(_PROPRIO_EGO_MAT_NP.copy()), persistent=False
            )
            self.register_buffer(
                "_proprio_world_mat", torch.from_numpy(_PROPRIO_WORLD_MAT_NP.copy()), persistent=False
            )
        else:
            self.proprio_slip_skip = None

        # 16. SO(2)-equivariant 16x16x5 episodic revisit & realized-slip memory (Backlog #4, #1011).
        # Created strictly last so legacy RNG order is bit-identical when False.
        # Parameter-free causal write + Single-Zero Boundary read_net (0.0 step-0 logit diff on upgrade).
        if self.use_revisit_mem:
            self.revisit_mem: RevisitGridMemory | None = RevisitGridMemory(
                d_model=d_model, local_ring=self.revisit_local_ring
            )
        else:
            self.revisit_mem = None

        # 17. Honest-view D4 x Z_2(A<->B)-equivariant armed-site ego compass (Turn 29, #1011).
        # Created strictly last so legacy RNG order is bit-identical when False.
        # Bias-free zero-init Linear(5, d_model) injected pre-SiLU inside actor_trunk:
        # 0.0 step-0 logit diff on upgrade, exact zero on inactive/dead ticks forever, and
        # nonlinear gating with walls/rays/history via actor_trunk's SiLU.
        if self.use_armed_ego_compass:
            self.armed_compass_proj: nn.Linear | None = nn.Linear(
                ARMED_EGO_COMPASS_DIM, d_model, bias=False
            )
            nn.init.zeros_(self.armed_compass_proj.weight)
        else:
            self.armed_compass_proj = None

        # 18. Honest-view D4 x Z_2(A<->B)-equivariant 2D min-plus Bellman planner (Turn 31, #1011).
        # Created strictly last so legacy RNG order is bit-identical when False.
        # Bias-free Single-Zero Boundary read_net (0.0 step-0 logit diff on upgrade; exact zero on
        # pre-plant, unknown-K6, and dead ticks forever).
        if self.use_grid_prop:
            self.grid_prop: GridPropPlanner | None = GridPropPlanner(d_model=d_model)
        else:
            self.grid_prop = None

        # 19. Zero-ABI #1052 door / low-cover tile-flag decoder (--nav-split-tile-flags).
        # Created strictly last and isolated with fork_rng so global RNG state matches paired
        # baseline runs whether False or True. Bias-free zero-init Linear(16, 32) on
        # [is_door(8), is_low_cover(8)] decoded from nav_obs[8:16] (0=other, 0.5=door,
        # 1.0=low_cover), added pre-SiLU inside nav_encoder.
        if self.nav_split_tile_flags:
            with torch.random.fork_rng(devices=[]):
                self.nav_door_proj: nn.Linear | None = nn.Linear(
                    NAV_SPLIT_TILE_FLAGS_DIM, 32, bias=False
                )
            nn.init.zeros_(self.nav_door_proj.weight)
        else:
            self.nav_door_proj = None

        # Tier-2 game-agnostic zero-init residual option-FiLM gate (--use-macro-option-film).
        # Bypasses actor_trunk.0 column suppression while preserving exact 0.0 step-0 logits on
        # checkpoint upgrade (bias=False so missing/zero option embeddings leave feat unchanged).
        if self.use_macro_option_film:
            with torch.random.fork_rng(devices=[]):
                self.macro_option_film: nn.Linear | None = nn.Linear(
                    MACRO_OPTION_EMBED_DIM, 2 * d_model, bias=False
                )
            nn.init.zeros_(self.macro_option_film.weight)
        else:
            self.macro_option_film = None

        # Tier-2 game-agnostic zero-init move-only option-FiLM gate (--use-macro-move-film).
        # Modulates ONLY feat_m inside _compute_move_logits so aim/stance/flash/reload heads are
        # mathematically invariant to option conditioning.
        if self.use_macro_move_film:
            with torch.random.fork_rng(devices=[]):
                self.macro_move_film: nn.Linear | None = nn.Linear(
                    MACRO_OPTION_EMBED_DIM, 2 * d_model, bias=False
                )
            nn.init.zeros_(self.macro_move_film.weight)
        else:
            self.macro_move_film = None

        # 20. Known-Map Static Blueprint Encoder + MatchBrief MLP (KM-1, #1011, RFC draft).
        # Created strictly last and isolated with fork_rng so global RNG state matches paired
        # baseline runs whether False or True. Single-Zero Boundary final layers -> exact 0.0
        # step-0 logit diff on upgrade.
        if self.use_static_map_obs:
            with torch.random.fork_rng(devices=[]):
                self.static_map_encoder: KnownMapBlueprintEncoder | None = KnownMapBlueprintEncoder(
                    d_model=d_model, pool_mode=self.static_map_pool_mode
                )
        else:
            self.static_map_encoder = None

        if self.use_match_brief:
            with torch.random.fork_rng(devices=[]):
                self.match_brief_mlp: MatchBriefMLP | None = MatchBriefMLP(
                    d_model=d_model, brief_dim=MATCH_BRIEF_DIM
                )
        else:
            self.match_brief_mlp = None

        if self.use_dynamic_map_planner:
            with torch.random.fork_rng(devices=[]):
                self.dynamic_map_planner: TeamMapPlanner | None = TeamMapPlanner(
                    d_model=d_model, pool_mode=self.static_map_pool_mode
                )
        else:
            self.dynamic_map_planner = None

        # RFC docs/rfc-decoupled-aim-move-and-threat-preaim.md Slice A2:
        # zero-init conditioning on [sin(d_aim_eff), cos(d_aim_eff)-1, d_aim_eff/pi] for Aim -> Move.
        # Created strictly last inside fork_rng so legacy RNG order is bit-identical when False.
        if self.use_aim_comp_move:
            with torch.random.fork_rng(devices=[]):
                self.aim_comp_move_proj: nn.Linear | None = nn.Linear(3, d_model, bias=False)
                nn.init.zeros_(self.aim_comp_move_proj.weight)
            _acm_tbl = (
                _AIM_DELTAS_FINE_RAD_T
                if self.num_aim_deltas >= NUM_AIM_DELTAS_FINE
                else _AIM_DELTAS_RAD_T
            )
            self.register_buffer("_acm_aim_tbl", _acm_tbl.clone(), persistent=False)
            self.register_buffer("_acm_nav_offs", _NAV_DIR_OFFSETS_T.clone(), persistent=False)
        else:
            self.aim_comp_move_proj = None

        # Issue #1447: optional 3-way manual reload head ([0=AUTO, 1=HOLD, 2=RELOAD], 1:1 with TS_RELOAD_ACT_*).
        # Created strictly last inside fork_rng so legacy RNG order is bit-identical when False.
        # Zero-init weights + bias [0, DEFAULT_RELOAD_INIT_BIAS, DEFAULT_RELOAD_INIT_BIAS] (-7.0) preserve AUTO=0 behavior at step 0 on upgrade.
        if self.use_reload_head:
            with torch.random.fork_rng(devices=[]):
                self.reload_head: nn.Linear | None = nn.Linear(d_model, 3)
                nn.init.zeros_(self.reload_head.weight)
                with torch.no_grad():
                    assert self.reload_head.bias is not None
                    self.reload_head.bias[0] = 0.0
                    self.reload_head.bias[1] = DEFAULT_RELOAD_INIT_BIAS
                    self.reload_head.bias[2] = DEFAULT_RELOAD_INIT_BIAS
        else:
            self.reload_head = None

    def compute_dynamic_map_plan(
        self,
        static_blueprint: torch.Tensor,
        self_obs: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        rule_card: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        team_size: int | None = None,
    ) -> torch.Tensor:
        """Compute once-per-team ``G=16, C=16`` planned map and expand back to ``self_obs`` batch."""
        if self.dynamic_map_planner is None:
            raise RuntimeError("compute_dynamic_map_plan requires use_dynamic_map_planner=True")
        bsz = int(self_obs.shape[0])
        ts_i = int(team_size) if (team_size is not None and int(team_size) >= 1) else 0
        if self_obs.ndim == 2 and ts_i > 0 and bsz % ts_i == 0:
            n_t = bsz // ts_i
            bp_t = static_blueprint.reshape(n_t, ts_i, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)[:, 0]
            so_t = self_obs.reshape(n_t, ts_i, self_obs.shape[-1])
            tk_t = tokens.reshape(n_t, ts_i, tokens.shape[-2], tokens.shape[-1])
            tm_t = token_mask.reshape(n_t, ts_i, token_mask.shape[-1])
            rc_t = (
                rule_card.reshape(n_t, ts_i, rule_card.shape[-1])
                if (rule_card is not None and rule_card.shape[0] == bsz)
                else rule_card
            )
            ed_t: torch.Tensor | np.ndarray | float | int | None
            if isinstance(env_dims, torch.Tensor) and env_dims.ndim >= 1 and env_dims.shape[0] == bsz:
                ed_t = env_dims.reshape(n_t, ts_i)[:, 0]
            elif isinstance(env_dims, np.ndarray) and env_dims.ndim >= 1 and env_dims.shape[0] == bsz:
                ed_t = env_dims.reshape(n_t, ts_i)[:, 0]
            else:
                ed_t = env_dims
            dyn_t = build_team_dynamic_overlay_grid(
                so_t,
                tk_t,
                tm_t,
                rule_card=rc_t,
                env_dims=ed_t,
                grid_size=self.dynamic_map_planner.bp_grid,
                pool_mode=self.static_map_pool_mode,
            )
            plan_t = self.dynamic_map_planner.plan_team(bp_t, dyn_t, env_dims=ed_t)
            return (
                plan_t.unsqueeze(1)
                .expand(n_t, ts_i, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
                .reshape(bsz, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
            )
        so_u = self_obs.unsqueeze(1) if self_obs.ndim == 2 else self_obs
        tk_u = tokens.unsqueeze(1) if tokens.ndim == 3 else tokens
        tm_u = token_mask.unsqueeze(1) if token_mask.ndim == 2 else token_mask
        rc_u = (
            rule_card.unsqueeze(1)
            if (rule_card is not None and rule_card.ndim == 2 and rule_card.shape[0] == bsz and so_u.ndim == 3)
            else rule_card
        )
        dyn_b = build_team_dynamic_overlay_grid(
            so_u,
            tk_u,
            tm_u,
            rule_card=rc_u,
            env_dims=env_dims,
            grid_size=self.dynamic_map_planner.bp_grid,
            pool_mode=self.static_map_pool_mode,
        )
        return self.dynamic_map_planner.plan_team(static_blueprint, dyn_b, env_dims=env_dims)

    def encode_static_blueprint(
        self,
        static_tiles: torch.Tensor,
        is_defend: torch.Tensor,
        *,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> torch.Tensor:
        """Encode pre-round ``static_tiles (*lead, MAP_H, MAP_W)`` into ``(*lead, 16, 16, 16)``."""
        if self.static_map_encoder is None:
            raise RuntimeError("encode_static_blueprint requires use_static_map_obs=True")
        return self.static_map_encoder.encode_tiles(static_tiles, is_defend, env_dims=env_dims)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in _WORLD_CORE_FORWARD_ATTRS and self.__dict__.get("use_world_core", False):
                wc = self._modules.get("world_core")
                if wc is not None:
                    return getattr(wc, name)
            raise

    def bind_world_core(self, world_core: WorldCore) -> None:
        """Bind a shared ``WorldCore`` instance onto this ``TactiSwarmAgent(use_world_core=True)``.

        Updates ``self.world_core`` and refreshes ``self.jepa._wc_refs`` so Mini-JEPA dynamics
        and temporal recurrence operate on the shared core in-place.
        """
        if not self.use_world_core or self.world_core is None or self.action_encoder is None:
            raise RuntimeError("bind_world_core requires TactiSwarmAgent(use_world_core=True)")
        checks = (
            ("d_model", self.d_model, world_core.d_model),
            ("phys_dim", self.phys_dim, world_core.phys_dim),
            ("team_dim", self.team_dim, world_core.team_dim),
            ("opp_dim", self.opp_dim, world_core.opp_dim),
            ("action_embed_dim", self.action_embed_dim, world_core.action_embed_dim),
            ("use_macro_mingru", self.use_macro_mingru, world_core.use_macro_mingru),
            ("use_vq_radio", self.use_vq_radio, world_core.use_vq_radio),
            ("use_macro_radio", self.use_macro_radio, world_core.use_macro_radio),
        )
        for field_name, a_val, wc_val in checks:
            if a_val != wc_val:
                raise ValueError(
                    f"Cannot bind incompatible WorldCore: {field_name} mismatch "
                    f"(agent={a_val}, world_core={wc_val})"
                )
        self.world_core = world_core
        object.__setattr__(self.jepa, "_wc_refs", (self.world_core, self.action_encoder))

    def set_clock_ratio(self, clock_ratio: float) -> None:
        """Update continuous tick-rate ratio ``rho_g = dt_g / 0.05s`` across all temporal modules."""
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")
        self.clock_ratio = rho
        self.jepa.clock_ratio = rho
        if self.use_world_core and self.world_core is not None:
            self.world_core.set_clock_ratio(rho)
        else:
            self.phys_mingru.clock_ratio = rho
            self.social_mingru.clock_ratio = rho
            if self.macro_mingru is not None:
                self.macro_mingru.clock_ratio = rho

    def encode_action(
        self,
        act: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode raw game action vector into canonical ``e_act ∈ R^{32}`` (or masked raw action in legacy mode)."""
        if self.use_world_core and self.action_encoder is not None:
            return self.action_encoder(act, keep_mask=keep_mask)
        if keep_mask is None:
            return act
        km = keep_mask.to(device=act.device, dtype=act.dtype)
        if km.ndim == act.ndim - 1:
            km = km.unsqueeze(-1)
        return act * km

    def register_residual_stem(
        self,
        name: str,
        encoder: nn.Module,
        *,
        apply_norm: bool = True,
    ) -> ZeroGatedResidualStem:
        """Attach a post-base zero-gated residual modality stem (WorldCore mode only)."""
        if not self.use_world_core or self.stems is None:
            raise RuntimeError("register_residual_stem requires TactiSwarmAgent(use_world_core=True)")
        return self.stems.register_residual_stem(name, encoder, apply_norm=apply_norm)

    def attach_visual_cross_attn(
        self,
        *,
        num_heads: int | None = None,
        attn_dim: int | None = None,
    ) -> ZeroGatedVisualCrossAttention:
        """Attach the isolated zero-gated visual cross-attention branch (WorldCore mode only)."""
        if not self.use_world_core or self.stems is None:
            raise RuntimeError("attach_visual_cross_attn requires TactiSwarmAgent(use_world_core=True)")
        self.use_visual_cross_attn = True
        return self.stems.attach_visual_cross_attn(num_heads=num_heads, attn_dim=attn_dim)

    def attach_audio_stem(
        self,
        *,
        audio_dim: int | None = None,
        audio_ears: int | None = None,
    ) -> ZeroGatedResidualStem:
        """Attach zero-gated ``AudioEnvelopeStem`` (10,944 + 128 params) with exact step-0 KL == 0."""
        if not self.use_world_core or self.stems is None:
            raise RuntimeError("attach_audio_stem requires TactiSwarmAgent(use_world_core=True)")
        if audio_dim is not None:
            self.audio_dim = int(audio_dim)
        if audio_ears is not None:
            self.audio_ears = int(audio_ears)
        self.use_audio_stem = True
        if "audio" in self.stems.residual_stems:
            existing = self.stems.residual_stems["audio"]
            assert isinstance(existing, ZeroGatedResidualStem)
            return existing
        return self.stems.register_residual_stem(
            "audio",
            AudioEnvelopeStem(
                audio_dim=self.audio_dim,
                d_model=self.d_model,
                num_ears=self.audio_ears,
            ),
            apply_norm=False,
        )

    def attach_pixel_stem(
        self,
        *,
        visual_refresh_stride: int | None = None,
    ) -> tuple[NanoPatchPixelStem, ZeroGatedVisualCrossAttention]:
        """Attach ``NanoPatchPixelStem`` (45,504 params) + isolated ``ZeroGatedVisualCrossAttention``."""
        if not self.use_world_core or self.stems is None:
            raise RuntimeError("attach_pixel_stem requires TactiSwarmAgent(use_world_core=True)")
        if visual_refresh_stride is not None:
            if int(visual_refresh_stride) < 1:
                raise ValueError(f"visual_refresh_stride must be >= 1, got {visual_refresh_stride}")
            self.visual_refresh_stride = int(visual_refresh_stride)
        vca = self.attach_visual_cross_attn()
        self.use_pixel_stem = True
        if self.pixel_stem is None:
            self.pixel_stem = NanoPatchPixelStem(d_model=self.d_model).to(
                device=self.stems.base_bias.device,
                dtype=self.stems.base_bias.dtype,
            )
        return self.pixel_stem, vca

    def multimodal_stem_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters belonging exclusively to attached multimodal stems & visual attn."""
        params: list[nn.Parameter] = []
        if self.stems is not None:
            if "audio" in self.stems.residual_stems:
                params.extend(self.stems.residual_stems["audio"].parameters())
            if self.stems.visual_cross_attn is not None:
                params.extend(self.stems.visual_cross_attn.parameters())
        if self.pixel_stem is not None:
            params.extend(self.pixel_stem.parameters())
        return params

    def encode_vis_sequence(
        self,
        vis_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState | None = None,
        *,
        agent_slots: torch.Tensor | None = None,
        team_size: int | None = None,
        stride: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal minibatch visual encoding matching sequential staggered ``act``/``forward`` bit-for-bit."""
        if self.pixel_stem is None:
            raise RuntimeError("encode_vis_sequence requires TactiSwarmAgent(use_pixel_stem=True)")
        eff_stride = self.visual_refresh_stride if stride is None else int(stride)
        return unroll_staggered_pixel_stem(
            self.pixel_stem,
            vis_seq,
            done_prev_seq,
            stride=eff_stride,
            init_latched_tokens=init_state.latched_vis_tokens if init_state is not None else None,
            init_latched_valid=init_state.latched_vis_valid if init_state is not None else None,
            init_vis_tick=init_state.vis_tick if init_state is not None else None,
            agent_slots=agent_slots,
            team_size=team_size,
        )

    def precompute_voice_film(self, z_tactic: torch.Tensor | None) -> VoiceFiLMParams | None:
        """Precompute cached FiLM scale/shift tensors once per round from ``z_tactic (*, tactic_dim)``."""
        if not self.use_voice_film or z_tactic is None:
            return None
        z = z_tactic.unsqueeze(0) if z_tactic.ndim == 1 else z_tactic
        assert self.voice_film_attn is not None
        assert self.voice_film_social_in is not None
        assert self.voice_film_social_out is not None
        assert self.voice_film_actor is not None
        ag, ab = self.voice_film_attn.proj(z).chunk(2, dim=-1)
        sig, sib = self.voice_film_social_in.proj(z).chunk(2, dim=-1)
        sog, sob = self.voice_film_social_out.proj(z).chunk(2, dim=-1)
        acg, acb = self.voice_film_actor.proj(z).chunk(2, dim=-1)
        return VoiceFiLMParams(
            attn_scale=1.0 + ag,
            attn_shift=ab,
            social_in_scale=1.0 + sig,
            social_in_shift=sib,
            social_out_scale=1.0 + sog,
            social_out_shift=sob,
            actor_scale=1.0 + acg,
            actor_shift=acb,
            z_tactic=z,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> AgentState:
        return AgentState(
            h_phys=torch.zeros((batch_size, self.phys_dim), device=device, dtype=dtype),
            h_social=torch.zeros((batch_size, self.social_dim), device=device, dtype=dtype),
            prev_h=torch.zeros((batch_size, self.d_model), device=device, dtype=dtype),
            prev_act=torch.zeros((batch_size, ACTION_OH_DIM), device=device, dtype=dtype),
            has_prev=torch.zeros((batch_size,), device=device, dtype=torch.bool),
            h_macro=(
                torch.zeros((batch_size, self.macro_dim), device=device, dtype=dtype)
                if self.use_macro_mingru
                else None
            ),
            macro_option=(
                torch.zeros((batch_size,), device=device, dtype=torch.long)
                if self.use_macro_manager
                else None
            ),
            macro_timer=(
                torch.zeros((batch_size,), device=device, dtype=torch.long)
                if self.use_macro_manager
                else None
            ),
            macro_prev_armed=(
                torch.zeros((batch_size,), device=device, dtype=torch.long)
                if self.use_macro_manager
                else None
            ),
            macro_prev_alive=(
                torch.zeros((batch_size,), device=device, dtype=torch.long)
                if self.use_macro_manager
                else None
            ),
            latched_vis_tokens=(
                torch.zeros((batch_size, VIS_NUM_TOKENS, self.d_model), device=device, dtype=dtype)
                if self.use_pixel_stem
                else None
            ),
            latched_vis_valid=(
                torch.zeros((batch_size,), device=device, dtype=torch.bool)
                if self.use_pixel_stem
                else None
            ),
            vis_tick=(
                torch.zeros((batch_size,), device=device, dtype=torch.long)
                if self.use_pixel_stem
                else None
            ),
            h_spatial_mem=(
                torch.zeros((batch_size, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM), device=device, dtype=torch.float32)
                if self.use_spatial_mem
                else None
            ),
            h_revisit_mem=(
                torch.zeros((batch_size, REVISIT_MEM_CELLS, REVISIT_MEM_DIM), device=device, dtype=torch.float32)
                if self.use_revisit_mem
                else None
            ),
            h_gp_clr=(
                torch.zeros((batch_size, GRID_PROP_GRID * GRID_PROP_GRID), device=device, dtype=torch.float32)
                if (self.use_grid_prop and self.use_slam_obs)
                else None
            ),
            prev_xy=(
                torch.zeros((batch_size, 2), device=device, dtype=torch.float32)
                if (self.use_proprio_slip or self.use_revisit_mem)
                else None
            ),
        )

    def _adapt_self_obs(self, self_obs: torch.Tensor) -> torch.Tensor:
        """Adapt trailing ``self_obs`` width to ``self.self_obs_dim`` via slice or right zero-pad."""
        in_dim = int(self_obs.shape[-1])
        if in_dim == self.self_obs_dim:
            return self_obs
        if in_dim > self.self_obs_dim:
            return self_obs[..., : self.self_obs_dim]
        return F.pad(self_obs, (0, self.self_obs_dim - in_dim))

    def _adapt_nav_obs(self, nav_obs: torch.Tensor) -> torch.Tensor:
        """Adapt trailing ``nav_obs`` width to ``self.nav_obs_dim`` via slice or right zero-pad."""
        in_dim = int(nav_obs.shape[-1])
        if in_dim == self.nav_obs_dim:
            return nav_obs
        if in_dim > self.nav_obs_dim:
            return nav_obs[..., : self.nav_obs_dim]
        return F.pad(nav_obs, (0, self.nav_obs_dim - in_dim))

    def _adapt_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Adapt trailing ``tokens`` width to ``self.token_dim`` via slice or right zero-pad."""
        in_dim = int(tokens.shape[-1])
        if in_dim == self.token_dim:
            return tokens
        if in_dim > self.token_dim:
            return tokens[..., : self.token_dim]
        return F.pad(tokens, (0, self.token_dim - in_dim))

    def _apply_call_kind_emb(
        self, ent: torch.Tensor, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> torch.Tensor:
        """Add zero-init call-kind embedding strictly to received-call tokens (slot 5, f11==0.5)."""
        if self.call_kind_emb is None:
            return ent
        nn_mod = torch.nn.modules.module
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and ent.device.type == "cpu"
            and tokens.device.type == "cpu"
            and tokens.dtype == torch.float32
            and token_mask.device.type == "cpu"
            and token_mask.dtype != torch.bfloat16
            and not nn_mod._global_forward_hooks
            and not nn_mod._global_forward_pre_hooks
            and not self.call_kind_emb._forward_hooks
            and not self.call_kind_emb._forward_pre_hooks
        ):
            tok_np = tokens.detach().numpy()
            tm_np = token_mask.detach().numpy()
            is_call_np = (
                (tm_np > 0)
                & (tok_np[..., 5] > 0.5)
                & (tok_np[..., 11] > 0.25)
                & (tok_np[..., 11] < 0.75)
            )
            if not is_call_np.any():
                return ent
            scale = float(max(1, self.num_callout_acts - 1))
            kind_np = np.clip(np.rint(tok_np[..., 12][is_call_np] * scale), 0.0, scale).astype(np.int64)
            emb_w = self.call_kind_emb.weight
            emb_sel = torch.embedding(emb_w, torch.from_numpy(kind_np)).to(dtype=ent.dtype)
            out = ent.clone()
            out[torch.from_numpy(is_call_np)] += emb_sel
            return out
        is_call = (
            token_mask.bool()
            & (tokens[..., 5] > 0.5)
            & (tokens[..., 11] > 0.25)
            & (tokens[..., 11] < 0.75)
        )
        scale = float(max(1, self.num_callout_acts - 1))
        kind_idx = (
            (tokens[..., 12] * scale)
            .round()
            .clamp(0.0, scale)
            .long()
        )
        emb = self.call_kind_emb(kind_idx).to(dtype=ent.dtype)
        return ent + emb * is_call.unsqueeze(-1).to(dtype=ent.dtype)

    @staticmethod
    def _compile_cpu_seq(
        mod: nn.Module | None,
    ) -> tuple[
        tuple[Any, ...],
        list[Any],
        list[tuple[Any, str, torch.Tensor, int, int]],
        list[tuple[Any, tuple[tuple[str, Any], ...]]],
    ] | None:
        if mod is None or type(mod) is not nn.Sequential:
            return None
        if mod._forward_hooks or mod._forward_pre_hooks:
            return None
        ops: list[tuple[Any, ...]] = []
        mods: list[Any] = [mod]
        params: list[tuple[Any, str, torch.Tensor, int, int]] = []
        children: list[tuple[str, Any]] = []
        for key, sub in mod._modules.items():
            if sub is None or sub._forward_hooks or sub._forward_pre_hooks:
                return None
            children.append((key, sub))
            mods.append(sub)
            st = type(sub)
            if st is nn.Linear:
                w, b = sub.weight, sub.bias
                if w.device.type != "cpu" or w.dtype != torch.float32:
                    return None
                if b is not None and (b.device.type != "cpu" or b.dtype != torch.float32):
                    return None
                ops.append((0, w, b))
                params.append((sub, "weight", w, w._version, w.data_ptr()))
                if b is not None:
                    params.append((sub, "bias", b, b._version, b.data_ptr()))
            elif st is nn.LayerNorm:
                w, b = sub.weight, sub.bias
                if w is not None and (w.device.type != "cpu" or w.dtype != torch.float32):
                    return None
                if b is not None and (b.device.type != "cpu" or b.dtype != torch.float32):
                    return None
                ops.append((1, sub.normalized_shape, w, b, sub.eps))
                if w is not None:
                    params.append((sub, "weight", w, w._version, w.data_ptr()))
                if b is not None:
                    params.append((sub, "bias", b, b._version, b.data_ptr()))
            elif st is nn.SiLU:
                ops.append((2,))
            else:
                return None
        return tuple(ops), mods, params, [(mod, tuple(children))]

    @staticmethod
    def _run_cpu_seq(ops: tuple[tuple[Any, ...], ...], x: torch.Tensor) -> torch.Tensor:
        c_lin = torch._C._nn.linear
        c_ln = torch.layer_norm
        c_silu = torch._C._nn.silu
        for op in ops:
            kind = op[0]
            if kind == 0:
                x = c_lin(x, op[1], op[2])
            elif kind == 1:
                x = c_ln(x, op[1], op[2], op[3], op[4])
            else:
                x = c_silu(x)
        return x

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_cpu_enc_plan"] = None
        st["_cpu_actor_plan"] = None
        st["_km_cpu_plan"] = None
        st["_move_cpu_plan"] = None
        return st

    def _get_cpu_enc_plan(self) -> tuple[Any, ...] | None:
        """Cached version-checked CPU fp32 eval plan for ``encode_obs`` (``use_world_core=False``)."""
        d = self.__dict__
        if d.get("training", True) or d.get("use_world_core", False):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods_dict = self._modules
        plan = d.get("_cpu_enc_plan")
        if plan is not None:
            r_mods, hook_mods, seq_children, r_params, enc_data = plan
            ca_m = mods_dict.get("cross_attn_layers")
            if (
                mods_dict.get("self_encoder") is r_mods[0]
                and mods_dict.get("nav_encoder") is r_mods[1]
                and mods_dict.get("entity_encoder") is r_mods[2]
                and mods_dict.get("fusion") is r_mods[3]
                and mods_dict.get("ray_encoder") is r_mods[4]
                and ca_m is r_mods[5]
                and mods_dict.get("call_kind_emb") is r_mods[6]
                and mods_dict.get("armed_nav_proj") is r_mods[7]
                and mods_dict.get("nav_door_proj") is r_mods[8]
                and (r_mods[7] is None or r_mods[7]._parameters.get("bias") is None)
                and (r_mods[8] is None or r_mods[8]._parameters.get("bias") is None)
                and not self._forward_hooks
                and not self._forward_pre_hooks
                and len(ca_m._modules) == len(enc_data[5])
            ):
                ok = True
                for m in hook_mods:
                    if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                        ok = False
                        break
                if ok:
                    for seq_m, exp_children in seq_children:
                        sm = seq_m._modules
                        if len(sm) != len(exp_children):
                            ok = False
                            break
                        for key, exp_sub in exp_children:
                            if sm.get(key) is not exp_sub:
                                ok = False
                                break
                        if not ok:
                            break
                if ok:
                    for a, b in zip(ca_m._modules.values(), enc_data[5]):
                        if a is not b:
                            ok = False
                            break
                if ok:
                    for owner, attr, t, ver, ptr in r_params:
                        if owner._parameters.get(attr) is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                if ok:
                    return enc_data
        if self._forward_hooks or self._forward_pre_hooks:
            d["_cpu_enc_plan"] = None
            return None
        se = mods_dict.get("self_encoder")
        ne = mods_dict.get("nav_encoder")
        ee = mods_dict.get("entity_encoder")
        fu = mods_dict.get("fusion")
        re = mods_dict.get("ray_encoder")
        ca = mods_dict.get("cross_attn_layers")
        ck = mods_dict.get("call_kind_emb")
        se_p = self._compile_cpu_seq(se)
        ee_p = self._compile_cpu_seq(ee)
        fu_p = self._compile_cpu_seq(fu)
        if se_p is None or ee_p is None or fu_p is None or ca is None:
            d["_cpu_enc_plan"] = None
            return None
        ne_p = None
        if d.get("use_nav_obs", False):
            ne_p = self._compile_cpu_seq(ne)
            if ne_p is None:
                d["_cpu_enc_plan"] = None
                return None
        if re is None or re._forward_hooks or re._forward_pre_hooks:
            d["_cpu_enc_plan"] = None
            return None
        ca_layers = tuple(ca._modules.values())
        if ca._forward_hooks or ca._forward_pre_hooks:
            d["_cpu_enc_plan"] = None
            return None
        for lay in ca_layers:
            if lay is None or lay._forward_hooks or lay._forward_pre_hooks:
                d["_cpu_enc_plan"] = None
                return None
        if ck is not None and (ck._forward_hooks or ck._forward_pre_hooks):
            d["_cpu_enc_plan"] = None
            return None
        anp = mods_dict.get("armed_nav_proj")
        ndp = mods_dict.get("nav_door_proj")
        anp_w: torch.Tensor | None = None
        ndp_w: torch.Tensor | None = None
        if anp is not None or ndp is not None:
            if ne_p is None or len(ne_p[0]) != 2 or ne_p[0][0][0] != 0 or ne_p[0][1][0] != 2:
                d["_cpu_enc_plan"] = None
                return None
            for proj in (anp, ndp):
                if proj is None:
                    continue
                if (
                    type(proj) is not nn.Linear
                    or proj._forward_hooks
                    or proj._forward_pre_hooks
                    or proj.bias is not None
                    or proj.weight.device.type != "cpu"
                    or proj.weight.dtype != torch.float32
                ):
                    d["_cpu_enc_plan"] = None
                    return None
            if anp is not None:
                anp_w = anp.weight
            if ndp is not None:
                ndp_w = ndp.weight
        all_params: list[tuple[Any, str, torch.Tensor, int, int]] = []
        all_params.extend(se_p[2])
        all_params.extend(ee_p[2])
        all_params.extend(fu_p[2])
        if ne_p is not None:
            all_params.extend(ne_p[2])
        if ck is not None:
            ck_w = ck._parameters.get("weight")
            if ck_w is not None:
                all_params.append((ck, "weight", ck_w, ck_w._version, ck_w.data_ptr()))
        if anp is not None and anp_w is not None:
            all_params.append((anp, "weight", anp_w, anp_w._version, anp_w.data_ptr()))
        if ndp is not None and ndp_w is not None:
            all_params.append((ndp, "weight", ndp_w, ndp_w._version, ndp_w.data_ptr()))
        seq_children: list[tuple[Any, tuple[tuple[str, Any], ...]]] = []
        seq_children.extend(se_p[3])
        seq_children.extend(ee_p[3])
        seq_children.extend(fu_p[3])
        if ne_p is not None:
            seq_children.extend(ne_p[3])
        hook_mods: list[Any] = []
        hook_mods.extend(se_p[1])
        hook_mods.extend(ee_p[1])
        hook_mods.extend(fu_p[1])
        if ne_p is not None:
            hook_mods.extend(ne_p[1])
        hook_mods.append(re)
        hook_mods.append(ca)
        hook_mods.extend(ca_layers)
        if ck is not None:
            hook_mods.append(ck)
        if anp is not None:
            hook_mods.append(anp)
        if ndp is not None:
            hook_mods.append(ndp)
        r_mods = (se, ne, ee, fu, re, ca, ck, anp, ndp)
        enc_data = (
            se_p[0],
            ne_p[0] if ne_p is not None else None,
            ee_p[0],
            fu_p[0],
            re,
            ca_layers,
            ck,
            anp_w,
            ndp_w,
        )
        d["_cpu_enc_plan"] = (r_mods, tuple(hook_mods), tuple(seq_children), tuple(all_params), enc_data)
        return enc_data

    def _get_cpu_actor_plan(self) -> tuple[Any, ...] | None:
        """Cached version-checked CPU fp32 eval plan for ``actor_logits``."""
        d = self.__dict__
        if (
            d.get("training", True)
            or d.get("use_world_core", False)
            or d.get("use_macro_option_film", False)
            or d.get("use_macro_move_film", False)
        ):
            return None
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return None
        mods_dict = self._modules
        plan = d.get("_cpu_actor_plan")
        if plan is not None:
            r_mods, hook_mods, seq_children, r_params, act_data = plan
            if (
                mods_dict.get("actor_trunk") is r_mods[0]
                and mods_dict.get("local_geo_skip") is r_mods[1]
                and mods_dict.get("proprio_slip_skip") is r_mods[2]
                and mods_dict.get("move_head") is r_mods[3]
                and mods_dict.get("aim_head") is r_mods[4]
                and mods_dict.get("stance_head") is r_mods[5]
                and mods_dict.get("callout_head") is r_mods[6]
                and mods_dict.get("armed_compass_proj") is r_mods[7]
            ):
                ok = True
                for m in hook_mods:
                    if m._forward_hooks or m._forward_pre_hooks:
                        ok = False
                        break
                if ok:
                    for seq_m, exp_children in seq_children:
                        sm = seq_m._modules
                        if len(sm) != len(exp_children):
                            ok = False
                            break
                        for key, exp_sub in exp_children:
                            if sm.get(key) is not exp_sub:
                                ok = False
                                break
                        if not ok:
                            break
                if ok:
                    for owner, attr, t, ver, ptr in r_params:
                        if owner._parameters.get(attr) is not t or t._version != ver or t.data_ptr() != ptr:
                            ok = False
                            break
                if ok:
                    return act_data
        at = mods_dict.get("actor_trunk")
        lg = mods_dict.get("local_geo_skip")
        ps = mods_dict.get("proprio_slip_skip")
        ac = mods_dict.get("armed_compass_proj")
        mh = mods_dict.get("move_head")
        ah = mods_dict.get("aim_head")
        sh = mods_dict.get("stance_head")
        ch = mods_dict.get("callout_head")
        at_p = self._compile_cpu_seq(at)
        if at_p is None:
            d["_cpu_actor_plan"] = None
            return None
        ac_wb: tuple[torch.Tensor, torch.Tensor | None] | None = None
        if d.get("use_armed_ego_compass", False) and ac is not None:
            if (
                type(ac) is not nn.Linear
                or ac._forward_hooks
                or ac._forward_pre_hooks
                or len(at_p[0]) != 2
                or at_p[0][0][0] != 0
                or at_p[0][1][0] != 2
                or ac.weight.device.type != "cpu"
                or ac.weight.dtype != torch.float32
                or (ac.bias is not None and (ac.bias.device.type != "cpu" or ac.bias.dtype != torch.float32))
            ):
                d["_cpu_actor_plan"] = None
                return None
            ac_wb = (ac.weight, ac.bias)
        lg_p = None
        if d.get("use_local_geo_skip", False) and lg is not None:
            lg_p = self._compile_cpu_seq(lg)
            if lg_p is None:
                d["_cpu_actor_plan"] = None
                return None
        ps_p = None
        ps_c99: tuple[int, int, int, int, int] | None = None
        if d.get("use_proprio_slip", False) and ps is not None:
            ps_p = self._compile_cpu_seq(ps)
            if ps_p is None:
                d["_cpu_actor_plan"] = None
                return None
            ps_ops_c = ps_p[0]
            if (
                len(ps_ops_c) == 3
                and ps_ops_c[0][0] == 0
                and ps_ops_c[0][2] is None
                and ps_ops_c[1][0] == 2
                and ps_ops_c[2][0] == 0
                and ps_ops_c[2][2] is None
            ):
                w0_ps = ps_ops_c[0][1]
                w1_ps = ps_ops_c[2][1]
                if (
                    w0_ps.ndim == 2
                    and w1_ps.ndim == 2
                    and w0_ps.shape[1] == PROPRIO_SLIP_DIM
                    and 0 < w0_ps.shape[0] <= 128
                    and w1_ps.shape[1] == w0_ps.shape[0]
                    and w1_ps.shape[0] > 0
                    and w0_ps.is_contiguous()
                    and w1_ps.is_contiguous()
                ):
                    ps_c99 = (
                        w0_ps.data_ptr(),
                        w1_ps.data_ptr(),
                        int(w0_ps.shape[0]),
                        int(w1_ps.shape[0]),
                        int(w0_ps.shape[1]),
                    )
        all_params: list[tuple[Any, str, torch.Tensor, int, int]] = []
        all_params.extend(at_p[2])
        if lg_p is not None:
            all_params.extend(lg_p[2])
        if ps_p is not None:
            all_params.extend(ps_p[2])
        seq_children: list[tuple[Any, tuple[tuple[str, Any], ...]]] = list(at_p[3])
        if lg_p is not None:
            seq_children.extend(lg_p[3])
        if ps_p is not None:
            seq_children.extend(ps_p[3])
        hook_mods: list[Any] = list(at_p[1])
        if lg_p is not None:
            hook_mods.extend(lg_p[1])
        if ps_p is not None:
            hook_mods.extend(ps_p[1])
        if ac_wb is not None and ac is not None:
            hook_mods.append(ac)
            all_params.append((ac, "weight", ac_wb[0], ac_wb[0]._version, ac_wb[0].data_ptr()))
            if ac_wb[1] is not None:
                all_params.append((ac, "bias", ac_wb[1], ac_wb[1]._version, ac_wb[1].data_ptr()))
        head_wb: list[tuple[torch.Tensor, torch.Tensor | None] | None] = []
        for hm in (mh, ah, sh, ch):
            if hm is None:
                head_wb.append(None)
                continue
            if type(hm) is not nn.Linear or hm._forward_hooks or hm._forward_pre_hooks:
                d["_cpu_actor_plan"] = None
                return None
            hook_mods.append(hm)
            w, b = hm.weight, hm.bias
            if w.device.type != "cpu" or w.dtype != torch.float32:
                d["_cpu_actor_plan"] = None
                return None
            if b is not None and (b.device.type != "cpu" or b.dtype != torch.float32):
                d["_cpu_actor_plan"] = None
                return None
            head_wb.append((w, b))
            all_params.append((hm, "weight", w, w._version, w.data_ptr()))
            if b is not None:
                all_params.append((hm, "bias", b, b._version, b.data_ptr()))
        r_mods = (at, lg, ps, mh, ah, sh, ch, ac)
        act_data = (
            at_p[0],
            lg_p[0] if lg_p is not None else None,
            ps_p[0] if ps_p is not None else None,
            head_wb[0],
            head_wb[1],
            head_wb[2],
            head_wb[3],
            ps_c99,
            ac_wb,
        )
        d["_cpu_actor_plan"] = (r_mods, tuple(hook_mods), tuple(seq_children), tuple(all_params), act_data)
        return act_data

    def predict_call_listener_logits(self, feat: torch.Tensor) -> torch.Tensor | None:
        """Training-only auxiliary listener head predicting active received callout kinds."""
        if self.call_listener_head is None:
            return None
        return self.call_listener_head(feat)

    def encode_obs(
        self,
        self_obs: torch.Tensor,
        ray_obs: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        rule_card: torch.Tensor,
        voice_film: VoiceFiLMParams | None = None,
        nav_obs: torch.Tensor | None = None,
        *,
        extra_stems: Mapping[str, torch.Tensor] | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        drop_base_stems: Sequence[str] | Mapping[str, torch.Tensor] | None = None,
        audio_obs: torch.Tensor | None = None,
        vis_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode observation batch ``(B, ...)`` into permutation-invariant representation ``h_t (B, D)``."""
        bsz = self_obs.shape[0]
        if (
            not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and self_obs.device.type == "cpu"
            and self_obs.dtype == torch.float32
            and ray_obs.device.type == "cpu"
            and ray_obs.dtype == torch.float32
            and tokens.device.type == "cpu"
            and tokens.dtype == torch.float32
            and token_mask.device.type == "cpu"
            and token_mask.dtype in (
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.float32,
                torch.float64,
            )
            and rule_card.device.type == "cpu"
            and rule_card.dtype == torch.float32
            and (nav_obs is None or nav_obs.device.type == "cpu")
            and extra_stems is None
            and visual_tokens is None
            and visual_mask is None
            and drop_base_stems is None
            and audio_obs is None
            and vis_obs is None
            and bool(self._modules.get("cross_attn_layers"))
        ):
            enc_plan = self._get_cpu_enc_plan()
            if enc_plan is not None:
                se_ops, ne_ops, ee_ops, fu_ops, ray_enc, ca_layers, ck_emb, anp_w, ndp_w = enc_plan
                d = self.__dict__
                use_s_rays = d.get("use_structured_rays", False)
                n_rays = d.get("num_rays", NUM_RAYS)
                r_fdim = d.get("ray_feat_dim", RAY_FEAT_DIM)
                use_nav = d.get("use_nav_obs", False)
                use_asc = d.get("use_armed_site_canon", False)
                use_asm = d.get("use_armed_site_mask", False)
                use_vf = d.get("use_voice_film", False)
                use_ub = d.get("use_unit_bearing_enc", False)
                n_call = d.get("num_callout_acts", NUM_CALLOUT_ACTS)
                so_dim = d.get("self_obs_dim", SELF_OBS_DIM)
                tok_dim = d.get("token_dim", TOKEN_DIM)
                nav_dim = d.get("nav_obs_dim", NAV_OBS_DIM)
                if self_obs.shape[-1] != so_dim:
                    self_obs = self._adapt_self_obs(self_obs)
                if tokens.shape[-1] != tok_dim:
                    tokens = self._adapt_tokens(tokens)
                if rule_card.ndim == 1:
                    rule_card = rule_card.unsqueeze(0).expand(bsz, -1)
                elif rule_card.shape[0] == 1 and bsz > 1:
                    rule_card = rule_card.expand(bsz, -1)
                ray_in = ray_obs.reshape(bsz, n_rays, r_fdim) if use_s_rays else ray_obs.reshape(bsz, -1)
                ray_feat = ray_enc(ray_in)
                sw_asc_np: np.ndarray | None = None
                if use_asc and self_obs.shape[-1] > _SO_IN_SITE_IDX and self_obs.numel() > 0:
                    raw_so_np = self_obs.detach().numpy()
                    sw_asc_np = (raw_so_np[..., _SO_ARMED_B_IDX] > 0.5) & (raw_so_np[..., _SO_ARMED_A_IDX] <= 0.5)
                    if tokens.dtype == torch.float32 and bool(sw_asc_np.any()):
                        tokens = _canonicalize_site_callout_tokens_cpu_np(
                            tokens, sw_asc_np, num_callout_acts=n_call
                        )
                if use_nav and ne_ops is not None:
                    if nav_obs is None:
                        nav_in = self_obs.new_zeros((bsz, nav_dim))
                    else:
                        nav_in = nav_obs.reshape(bsz, -1)
                        if nav_in.shape[-1] != nav_dim:
                            nav_in = self._adapt_nav_obs(nav_in)
                        if nav_in.dtype != torch.float32:
                            nav_in = nav_in.to(torch.float32)
                    if use_asc:
                        self_obs, nav_in_c = _canonicalize_armed_site_obs_cpu_np(self_obs, nav_in)
                        assert nav_in_c is not None
                        nav_in = nav_in_c
                    if anp_w is not None or ndp_w is not None:
                        c_lin = torch._C._nn.linear
                        c_silu = torch._C._nn.silu
                        nav_pre = c_lin(nav_in, ne_ops[0][1], ne_ops[0][2])
                        if anp_w is not None:
                            nav_pre = nav_pre + c_lin(
                                armed_relative_nav_features(self_obs, nav_in), anp_w, None
                            )
                        if ndp_w is not None:
                            nav_pre = nav_pre + c_lin(
                                nav_tile_flag_features(nav_in), ndp_w, None
                            )
                        nav_feat = c_silu(nav_pre)
                    else:
                        nav_feat = self._run_cpu_seq(ne_ops, nav_in)
                    so_se = _mask_armed_site_self_obs_cpu_np(self_obs) if use_asm else self_obs
                    q_in = torch.cat((so_se, ray_feat, nav_feat, rule_card), dim=-1)
                else:
                    if use_asc:
                        self_obs, _ = _canonicalize_armed_site_obs_cpu_np(self_obs, None)
                    so_se = _mask_armed_site_self_obs_cpu_np(self_obs) if use_asm else self_obs
                    q_in = torch.cat((so_se, ray_feat, rule_card), dim=-1)
                q = self._run_cpu_seq(se_ops, q_in)
                if voice_film is not None and use_vf:
                    q = _apply_cached_film(q, voice_film.attn_scale, voice_film.attn_shift)
                # CPU fp32 eval fast path: bypass zero-valid token batches and compact sparse/scattered
                # masks before unit-bearing/entity_encoder/attention (sublayer hooks inside
                # MaskedCrossAttentionBlock observe compacted (B, max_k, D) or (B, 0, D) tensors).
                if (
                    tokens.dtype == torch.float32
                    and tokens.ndim == 3
                    and token_mask.ndim == 2
                    and tokens.shape[:2] == token_mask.shape
                ):
                    tm_np = token_mask.detach().numpy()
                    valid_np = tm_np != 0
                    n_tok = int(tokens.shape[1])
                    if not valid_np.any():
                        c_lin = torch._C._nn.linear
                        c_ln = torch.layer_norm
                        c_silu = torch._C._nn.silu
                        ent_empty: torch.Tensor | None = None
                        mb_empty: torch.Tensor | None = None
                        mf_empty: torch.Tensor | None = None
                        for layer in ca_layers:
                            fast = (
                                layer._get_cpu_fast()
                                if type(layer) is MaskedCrossAttentionBlock
                                else None
                            )
                            if fast is not None:
                                (
                                    _nh, _hd, _ad, _sc,
                                    _qn_sh, _qn_w, _qn_b, _qn_e,
                                    _qp_w, _qp_b, _kv_w, _kv_b, _op_w, op_b,
                                    fn_sh, fn_w, fn_b, fn_e,
                                    f0_w, f0_b, f2_w, f2_b,
                                ) = fast
                                if op_b is not None:
                                    q = q + op_b
                                fn = c_ln(q, fn_sh, fn_w, fn_b, fn_e)
                                q = q + c_lin(c_silu(c_lin(fn, f0_w, f0_b)), f2_w, f2_b)
                            else:
                                if ent_empty is None:
                                    ent_empty = q.new_zeros((bsz, 0, q.shape[-1]))
                                    mb_empty = torch.zeros((bsz, 0, 1), dtype=torch.bool)
                                    mf_empty = mb_empty.to(torch.float32)
                                assert mb_empty is not None and mf_empty is not None
                                q = layer(q, ent_empty, mb_empty, mf_empty, all_valid=False)
                        zeros_pool = torch.zeros_like(q)
                        return self._run_cpu_seq(
                            fu_ops, torch.cat((q, zeros_pool, zeros_pool), dim=-1)
                        )
                    row_counts = valid_np.sum(axis=1)
                    n_valid = int(row_counts.sum())
                    if n_valid < bsz * n_tok:
                        max_k = int(row_counts.max())
                        flat_r, flat_c = np.nonzero(valid_np)
                        tok_np = tokens.detach().numpy()
                        tok_flat_np = tok_np[flat_r, flat_c]
                        tm_flat_np = tm_np[flat_r, flat_c]
                        tok_flat_t = torch.from_numpy(tok_flat_np)
                        tok_in = (
                            augment_tokens_with_unit_bearing(
                                tok_flat_t, torch.from_numpy(tm_flat_np)
                            )
                            if use_ub
                            else tok_flat_t
                        )
                        ent_flat = self._run_cpu_seq(ee_ops, tok_in)
                        if ck_emb is not None:
                            is_call_np = (
                                (tm_flat_np > 0)
                                & (tok_flat_np[:, 5] > 0.5)
                                & (tok_flat_np[:, 11] > 0.25)
                                & (tok_flat_np[:, 11] < 0.75)
                            )
                            if is_call_np.any():
                                scale = float(max(1, n_call - 1))
                                kind_np = np.clip(
                                    np.rint(tok_flat_np[:, 12][is_call_np] * scale), 0.0, scale
                                ).astype(np.int64)
                                emb_sel = torch.embedding(ck_emb.weight, torch.from_numpy(kind_np))
                                if emb_sel.dtype != ent_flat.dtype:
                                    emb_sel = emb_sel.to(dtype=ent_flat.dtype)
                                ent_flat[torch.from_numpy(is_call_np)] += emb_sel
                        starts = np.cumsum(row_counts) - row_counts
                        dest_c = np.arange(n_valid, dtype=np.int64) - np.repeat(starts, row_counts)
                        ent_c = ent_flat.new_zeros((bsz, max_k, ent_flat.shape[-1]))
                        ent_c[torch.from_numpy(flat_r), torch.from_numpy(dest_c)] = ent_flat
                        if n_valid == bsz * max_k:
                            mask_bool_3d = torch.ones((bsz, max_k, 1), dtype=torch.bool)
                            mask_f_3d = mask_bool_3d.to(torch.float32)
                            for layer in ca_layers:
                                q = layer(q, ent_c, mask_bool_3d, mask_f_3d, all_valid=True)
                            mean_pool = ent_c.mean(dim=1)
                            max_pool = ent_c.max(dim=1).values
                        else:
                            mb_np = np.zeros((bsz, max_k, 1), dtype=bool)
                            mb_np[flat_r, dest_c, 0] = True
                            mask_bool_3d = torch.from_numpy(mb_np)
                            mask_f_3d = mask_bool_3d.to(torch.float32)
                            for layer in ca_layers:
                                q = layer(q, ent_c, mask_bool_3d, mask_f_3d, all_valid=False)
                            tok_count = torch.from_numpy(row_counts.astype(np.float32)).unsqueeze(-1)
                            mean_pool = ent_c.sum(dim=1) / tok_count.clamp_min(1.0)
                            max_raw = ent_c.masked_fill(~mask_bool_3d, -1e9).max(dim=1).values
                            max_pool = torch.where(tok_count > 0.0, max_raw, torch.zeros_like(max_raw))
                        return self._run_cpu_seq(
                            fu_ops, torch.cat((q, mean_pool, max_pool), dim=-1)
                        )
                tok_in = augment_tokens_with_unit_bearing(tokens, token_mask) if use_ub else tokens
                ent = self._run_cpu_seq(ee_ops, tok_in)
                if ck_emb is not None:
                    tok_np = tokens.detach().numpy()
                    tm_np = token_mask.detach().numpy()
                    is_call_np = (
                        (tm_np > 0)
                        & (tok_np[..., 5] > 0.5)
                        & (tok_np[..., 11] > 0.25)
                        & (tok_np[..., 11] < 0.75)
                    )
                    if is_call_np.any():
                        scale = float(max(1, n_call - 1))
                        kind_np = np.clip(np.rint(tok_np[..., 12][is_call_np] * scale), 0.0, scale).astype(np.int64)
                        emb_sel = torch.embedding(ck_emb.weight, torch.from_numpy(kind_np))
                        if emb_sel.dtype != ent.dtype:
                            emb_sel = emb_sel.to(dtype=ent.dtype)
                        ent = ent.clone()
                        ent[torch.from_numpy(is_call_np)] += emb_sel
                tm_bool = token_mask if token_mask.dtype == torch.bool else token_mask.bool()
                all_valid = (ent.shape[1] > 0) and bool(tm_bool.all())
                if all_valid:
                    mask_bool_3d = tm_bool.unsqueeze(-1)
                    mask_f_3d = mask_bool_3d.to(torch.float32)
                    for layer in ca_layers:
                        q = layer(q, ent, mask_bool_3d, mask_f_3d, all_valid=True)
                    mean_pool = ent.mean(dim=1)
                    max_pool = ent.max(dim=1).values
                else:
                    mask_bool_3d = tm_bool.unsqueeze(-1)
                    mask_f_3d = mask_bool_3d.to(torch.float32)
                    for layer in ca_layers:
                        q = layer(q, ent, mask_bool_3d, mask_f_3d, all_valid=False)
                    if ent.shape[1] == 0:
                        mean_pool = torch.zeros_like(q)
                        max_pool = mean_pool
                    else:
                        tok_count = mask_f_3d.sum(dim=1)
                        mean_pool = (ent * mask_f_3d).sum(dim=1) / tok_count.clamp_min(1.0)
                        max_raw = ent.masked_fill(~mask_bool_3d, -1e9).max(dim=1).values
                        max_pool = torch.where(tok_count > 0.0, max_raw, torch.zeros_like(max_raw))
                return self._run_cpu_seq(fu_ops, torch.cat((q, mean_pool, max_pool), dim=-1))

        self_obs = self._adapt_self_obs(self_obs)
        tokens = self._adapt_tokens(tokens)
        if rule_card.ndim == 1:
            rule_card = rule_card.unsqueeze(0).expand(bsz, -1)
        elif rule_card.shape[0] == 1 and bsz > 1:
            rule_card = rule_card.expand(bsz, -1)

        if self.use_armed_site_canon:
            need_nav_c = self.use_nav_obs and nav_obs is not None and (
                self.use_world_core or self.nav_encoder is not None
            )
            nav_adapt = (
                self._adapt_nav_obs(nav_obs.reshape(bsz, -1)).to(dtype=self_obs.dtype)
                if need_nav_c and nav_obs is not None
                else None
            )
            if self_obs.shape[-1] > _SO_IN_SITE_IDX and self_obs.numel() > 0:
                sw_asc = (self_obs[..., _SO_ARMED_B_IDX] > 0.5) & (self_obs[..., _SO_ARMED_A_IDX] <= 0.5)
                tokens = canonicalize_site_callout_tokens(
                    tokens, sw_asc, num_callout_acts=self.num_callout_acts
                )
            self_obs, nav_canon = canonicalize_armed_site_obs(self_obs, nav_adapt)
        else:
            nav_canon = None

        if self.use_world_core:
            assert self.stems is not None and self.world_core is not None
            base_inputs: dict[str, torch.Tensor] = {
                "proprio": (
                    mask_armed_site_self_obs(self_obs) if self.use_armed_site_mask else self_obs
                ),
                "ray": ray_obs,
                "rule": rule_card,
            }
            if self.use_nav_obs:
                if nav_obs is None:
                    nav_in = self_obs.new_zeros((bsz, self.nav_obs_dim))
                elif nav_canon is not None:
                    nav_in = nav_canon
                else:
                    nav_in = self._adapt_nav_obs(nav_obs.reshape(bsz, -1)).to(dtype=self_obs.dtype)
                base_inputs["nav"] = nav_in
            eff_extra = extra_stems
            if audio_obs is not None and self.use_audio_stem:
                if eff_extra is None:
                    eff_extra = {"audio": audio_obs}
                elif "audio" not in eff_extra:
                    eff_extra = dict(eff_extra)
                    eff_extra["audio"] = audio_obs
            eff_vis_tokens = visual_tokens
            if eff_vis_tokens is None and vis_obs is not None and self.pixel_stem is not None:
                eff_vis_tokens = self.pixel_stem(vis_obs)
            q = self.stems(
                base_inputs,
                extra_inputs=eff_extra,
                visual_tokens=eff_vis_tokens,
                visual_mask=visual_mask,
                drop_base_stems=drop_base_stems,
            )
            if voice_film is not None and self.use_voice_film:
                q = _apply_cached_film(q, voice_film.attn_scale, voice_film.attn_shift)
            tokens_safe = torch.where(token_mask.bool().unsqueeze(-1), tokens, torch.zeros_like(tokens))
            tok_in = (
                augment_tokens_with_unit_bearing(tokens_safe, token_mask)
                if self.use_unit_bearing_enc
                else tokens_safe
            )
            ent = self.entity_encoder(tok_in)
            ent = self._apply_call_kind_emb(ent, tokens_safe, token_mask)
            return self.world_core.fuse_entities(q, ent, token_mask)

        # Ray fan MLP: (B, 24, 2) -> (B, 48) -> (B, 48)
        ray_feat = (
            self.ray_encoder(ray_obs.reshape(bsz, self.num_rays, self.ray_feat_dim))
            if self.use_structured_rays
            else self.ray_encoder(ray_obs.reshape(bsz, -1))
        )

        if self.use_nav_obs and self.nav_encoder is not None:
            if nav_obs is None:
                nav_in = self_obs.new_zeros((bsz, self.nav_obs_dim))
            elif nav_canon is not None:
                nav_in = nav_canon
            else:
                nav_in = self._adapt_nav_obs(nav_obs.reshape(bsz, -1)).to(dtype=self_obs.dtype)
            if self.armed_nav_proj is not None or self.nav_door_proj is not None:
                nav_pre = self.nav_encoder[0](nav_in)
                if self.armed_nav_proj is not None:
                    nav_pre = nav_pre + self.armed_nav_proj(
                        armed_relative_nav_features(self_obs, nav_in)
                    )
                if self.nav_door_proj is not None:
                    nav_pre = nav_pre + self.nav_door_proj(
                        nav_tile_flag_features(nav_in)
                    )
                nav_feat = self.nav_encoder[1](nav_pre)
            else:
                nav_feat = self.nav_encoder(nav_in)
            so_se = mask_armed_site_self_obs(self_obs) if self.use_armed_site_mask else self_obs
            q_in = torch.cat([so_se, ray_feat, nav_feat, rule_card], dim=-1)
        else:
            so_se = mask_armed_site_self_obs(self_obs) if self.use_armed_site_mask else self_obs
            q_in = torch.cat([so_se, ray_feat, rule_card], dim=-1)

        q = self.self_encoder(q_in)  # (B, D)
        if voice_film is not None and self.use_voice_film:
            q = _apply_cached_film(q, voice_film.attn_scale, voice_film.attn_shift)

        # Entity tokens: (B, M, 16[+4]) -> (B, M, D)
        mask_bool_3d = token_mask.bool().unsqueeze(-1)  # (B, M, 1)
        # Zero masked padding rows before unit-bearing/entity_encoder, cross-attention, and mean pooling.
        tokens_safe = torch.where(mask_bool_3d, tokens, torch.zeros_like(tokens))
        tok_in = (
            augment_tokens_with_unit_bearing(tokens_safe, token_mask)
            if self.use_unit_bearing_enc
            else tokens_safe
        )
        ent = self.entity_encoder(tok_in)
        ent = self._apply_call_kind_emb(ent, tokens_safe, token_mask)
        ent = torch.where(mask_bool_3d, ent, torch.zeros_like(ent))
        mask_f_3d = mask_bool_3d.to(ent.dtype)  # (B, M, 1)

        # 2-layer Masked Cross-Attention (self queries entities).
        for layer in self.cross_attn_layers:
            q = layer(q, ent, mask_bool_3d, mask_f_3d)

        # Masked DeepSets Mean + Max pooling (NaN-safe for all-zero masks and M=0).
        if ent.shape[1] == 0:
            mean_pool = torch.zeros_like(q)
            max_pool = mean_pool
        else:
            tok_count = mask_f_3d.sum(dim=1)  # (B, 1)
            mean_pool = (ent * mask_f_3d).sum(dim=1) / tok_count.clamp_min(1.0)

            neg_val = -1e4 if ent.dtype == torch.float16 else -1e9
            max_raw = ent.masked_fill(~mask_bool_3d, neg_val).max(dim=1).values
            has_any = tok_count > 0.0  # (B, 1)
            max_pool = torch.where(has_any, max_raw, torch.zeros_like(max_raw))

        return self.fusion(torch.cat([q, mean_pool, max_pool], dim=-1))

    def step_context(
        self,
        h_t: torch.Tensor,
        state: AgentState,
        voice_film: VoiceFiLMParams | None = None,
        radio_vec: torch.Tensor | None = None,
        *,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, AgentState]:
        """Advance factorized phys & social MinGRUs by 1 step.

        Returns ``(z_phys, z_team, z_opp, next_state)`` (with ``prev_act`` carried until
        updated by ``update_state_action`` or ``act``).
        """
        d = self.__dict__
        rho = d["clock_ratio"] if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        has_prev_f = state.has_prev.to(h_t.dtype).unsqueeze(-1)
        if d.get("use_world_core", False):
            wc = self._modules["world_core"]
            ae = self._modules["action_encoder"]
            assert wc is not None and ae is not None
            e_act = ae(state.prev_act, keep_mask=has_prev_f)
            z_phys, z_team, z_opp, next_h_phys, next_h_social = wc.step_temporal(
                h_t,
                state.prev_h,
                state.has_prev,
                e_act,
                state.h_phys,
                state.h_social,
                clock_ratio=rho,
                voice_film=voice_film,
                use_voice_film=d.get("use_voice_film", False),
                radio_vec=radio_vec,
            )
        else:
            dh = (h_t - state.prev_h) * has_prev_f
            if rho != 1.0:
                dh = dh / rho
            ctx_in = torch.cat((h_t, dh, state.prev_act), dim=-1)
            mods = self._modules
            use_vf = d.get("use_voice_film", False)
            z_phys, next_h_phys = mods["phys_mingru"].step(ctx_in, state.h_phys, clock_ratio=rho)
            social_in = (
                _apply_cached_film(ctx_in, voice_film.social_in_scale, voice_film.social_in_shift)
                if (voice_film is not None and use_vf)
                else ctx_in
            )
            z_social, next_h_social = mods["social_mingru"].step(social_in, state.h_social, clock_ratio=rho)
            if voice_film is not None and use_vf:
                z_social = _apply_cached_film(z_social, voice_film.social_out_scale, voice_film.social_out_shift)
            team_dim = d["team_dim"]
            z_team = z_social[..., :team_dim]
            z_opp = z_social[..., team_dim:]
            if radio_vec is not None:
                z_team = z_team + radio_vec

        next_state = dataclass_replace(
            state,
            h_phys=next_h_phys,
            h_social=next_h_social,
            prev_h=h_t.detach(),
            has_prev=torch.ones_like(state.has_prev),
        )
        return z_phys, z_team, z_opp, next_state

    def unroll_spatial_mem(
        self,
        h_seq: torch.Tensor,
        self_obs_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState,
        *,
        restore_h_mem: torch.Tensor | None = None,
        clock_ratio: float | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact fp32 O(log T) parallel scan unroll for Phase R4b ``SpatialGridMemory``.

        ``env_dims`` is optional **per-agent** ``(T, B)`` / ``(B,)`` / scalar logical map dim in
        meters (never env-indexed ``(E,)``); defaults to ``OBS_POS_SCALE`` (64.0).
        """
        if not self.use_spatial_mem or self.spatial_mem is None:
            return None, None
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        init_h_mem = (
            init_state.h_spatial_mem
            if init_state.h_spatial_mem is not None
            else torch.zeros(
                (h_seq.shape[1], SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM),
                device=h_seq.device,
                dtype=torch.float32,
            )
        )
        return self.spatial_mem.unroll_write(
            h_seq,
            self_obs_seq,
            done_prev_seq,
            init_h_mem,
            restore_h_mem=restore_h_mem,
            clock_ratio=rho,
            env_dims=env_dims,
        )

    def unroll_revisit_mem(
        self,
        self_obs_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState,
        *,
        prev_act_seq: torch.Tensor | None = None,
        prev_xy_seq: torch.Tensor | None = None,
        rule_card_seq: torch.Tensor | None = None,
        restore_h_mem: torch.Tensor | None = None,
        clock_ratio: float | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact fp32 O(log T) parallel scan unroll for ``RevisitGridMemory`` (Backlog #4, #1011)."""
        if not self.use_revisit_mem or self.revisit_mem is None:
            return None, None
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        init_h_mem = (
            init_state.h_revisit_mem
            if init_state.h_revisit_mem is not None
            else torch.zeros(
                (self_obs_seq.shape[1], REVISIT_MEM_CELLS, REVISIT_MEM_DIM),
                device=self_obs_seq.device,
                dtype=torch.float32,
            )
        )
        return self.revisit_mem.unroll_write(
            self_obs_seq,
            done_prev_seq,
            init_h_mem,
            prev_act_seq=prev_act_seq,
            prev_xy_seq=prev_xy_seq,
            ego_move_frame=self.ego_move_frame,
            rule_card_seq=rule_card_seq,
            restore_h_mem=restore_h_mem,
            clock_ratio=rho,
            env_dims=env_dims,
        )

    def unroll_gp_clr(
        self,
        slam_obs_seq: torch.Tensor,
        self_obs_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState,
        *,
        restore_h_clr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact causal scan for ``GridPropPlanner`` persistent ``slam_clr`` envelope (Turn 33, #1011)."""
        if not (self.use_grid_prop and self.use_slam_obs):
            return None, None
        init_h_clr = (
            init_state.h_gp_clr
            if init_state.h_gp_clr is not None
            else torch.zeros(
                (slam_obs_seq.shape[1], GRID_PROP_GRID * GRID_PROP_GRID),
                device=slam_obs_seq.device,
                dtype=torch.float32,
            )
        )
        return unroll_gp_ever_clr(
            slam_obs_seq,
            self_obs_seq,
            done_prev_seq,
            init_h_clr,
            restore_h_clr=restore_h_clr,
        )

    def step_macro_context(
        self,
        h_t: torch.Tensor,
        state: AgentState,
        *,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Advance Phase 4 Slice 4.2 ``macro_mingru`` (fed ``h_t (128)`` only)."""
        d = self.__dict__
        if d.get("use_world_core", False):
            wc = self._modules.get("world_core")
            if wc is not None:
                return wc.step_macro(h_t, state.h_macro, clock_ratio=clock_ratio)
        if not d.get("use_macro_mingru", False):
            return None, None
        mm = self._modules.get("macro_mingru")
        if mm is None:
            return None, None
        h_prev = (
            state.h_macro
            if state.h_macro is not None
            else h_t.new_zeros((h_t.shape[0], d["macro_dim"]))
        )
        return mm.step(h_t, h_prev, clock_ratio=clock_ratio)

    def unroll_macro_context(
        self,
        h_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState,
        *,
        restore_h_macro: torch.Tensor | None = None,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact fp32 O(log T) parallel scan unroll for ``macro_mingru`` (fed ``h_seq`` only)."""
        if self.use_world_core and self.world_core is not None:
            return self.world_core.unroll_macro(
                h_seq,
                done_prev_seq,
                init_state.h_macro,
                restore_h_macro=restore_h_macro,
                clock_ratio=clock_ratio,
            )
        if not self.use_macro_mingru or self.macro_mingru is None:
            return None, None
        h_init = (
            init_state.h_macro
            if init_state.h_macro is not None
            else h_seq.new_zeros((h_seq.shape[1], self.macro_dim))
        )
        return self.macro_mingru.unroll(
            h_seq,
            done_prev_seq,
            h_init,
            restore_h_macro=restore_h_macro,
            clock_ratio=clock_ratio,
        )

    def unroll_context(
        self,
        h_seq: torch.Tensor,
        prev_act_seq: torch.Tensor,
        done_prev_seq: torch.Tensor,
        init_state: AgentState,
        voice_film: VoiceFiLMParams | None = None,
        radio_vec_seq: torch.Tensor | None = None,
        *,
        restore_h_phys: torch.Tensor | None = None,
        restore_h_social: torch.Tensor | None = None,
        restore_prev_h: torch.Tensor | None = None,
        restore_has_prev: torch.Tensor | None = None,
        return_state: bool = False,
        clock_ratio: float | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Fast vectorized MinGRU unroll over ``(T, B, ...)`` sequence chunks.

        Args:
            h_seq: ``(T, B, D)`` encoded representations.
            prev_act_seq: ``(T, B, 21)`` one-hot previous actions (zeroed when ``done_prev_seq[t]``
                unless restored via ``restore_has_prev``).
            done_prev_seq: ``(T, B)`` bool True when step ``t`` starts a fresh episode.
            init_state: ``AgentState`` at the start of the chunk.
            restore_h_phys: Optional ``(T, B, phys_dim)`` recurrent state to restore on ``done_prev_seq`` ticks.
            restore_h_social: Optional ``(T, B, team_dim + opp_dim)`` recurrent state to restore on ``done_prev_seq`` ticks.
            restore_prev_h: Optional ``(T, B, D)`` previous embedding to restore when ``done_prev_seq & restore_has_prev``.
            restore_has_prev: Optional ``(T, B)`` bool indicating a non-zero restored episode start on ``done_prev_seq`` ticks.
            return_state: When True, also return ``(h_phys_last, h_social_last)`` final
                MinGRU hidden states so callers (e.g. online teacher distillation) can carry
                exact multi-chunk recurrence across consecutive rollouts.
            clock_ratio: Optional override for continuous tick-rate ratio ``rho_g = dt_g / 0.05s``.
        Returns:
            ``(z_phys_seq, z_team_seq, z_opp_seq)`` each ``(T, B, *)``, or
            ``(z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last)`` if ``return_state=True``.
        """
        rho = self.clock_ratio if clock_ratio is None else float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {rho}")
        if self.use_world_core:
            assert self.world_core is not None and self.action_encoder is not None
            e_act_seq = self.action_encoder(prev_act_seq)
            z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last = self.world_core.unroll_temporal(
                h_seq,
                e_act_seq,
                done_prev_seq,
                init_state.h_phys,
                init_state.h_social,
                init_state.prev_h,
                init_state.has_prev,
                clock_ratio=rho,
                voice_film=voice_film,
                use_voice_film=self.use_voice_film,
                radio_vec_seq=radio_vec_seq,
                restore_h_phys=restore_h_phys,
                restore_h_social=restore_h_social,
                restore_prev_h=restore_prev_h,
                restore_has_prev=restore_has_prev,
            )
            if return_state:
                return z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last
            return z_phys_seq, z_team_seq, z_opp_seq

        done_b = done_prev_seq.bool()
        keep = (~done_b).to(h_seq.dtype).unsqueeze(-1)
        prev_h_seq = torch.cat([init_state.prev_h.unsqueeze(0), h_seq[:-1].detach()], dim=0)
        # On step 0, if init_state.has_prev is False, zero dh as well.
        step0_keep = init_state.has_prev.to(h_seq.dtype).unsqueeze(-1) * keep[0]
        keep_dh = torch.cat([step0_keep.unsqueeze(0), keep[1:]], dim=0)
        if restore_has_prev is not None:
            rst_m = done_b & restore_has_prev.bool()
            if restore_prev_h is not None:
                prev_h_seq = torch.where(rst_m.unsqueeze(-1), restore_prev_h.to(h_seq.dtype), prev_h_seq)
            keep_dh = torch.where(rst_m.unsqueeze(-1), torch.ones_like(keep_dh), keep_dh)
        dh_seq = (h_seq - prev_h_seq) * keep_dh
        if rho != 1.0:
            dh_seq = dh_seq / rho
        ctx_in = torch.cat([h_seq, dh_seq, prev_act_seq * keep_dh], dim=-1)

        z_phys_seq, h_phys_last = self.phys_mingru.unroll(
            ctx_in, done_prev_seq, init_state.h_phys, reset_h_seq=restore_h_phys, clock_ratio=rho
        )
        social_in = (
            _apply_cached_film(ctx_in, voice_film.social_in_scale, voice_film.social_in_shift)
            if (voice_film is not None and self.use_voice_film)
            else ctx_in
        )
        z_social_seq, h_social_last = self.social_mingru.unroll(
            social_in, done_prev_seq, init_state.h_social, reset_h_seq=restore_h_social, clock_ratio=rho
        )
        if voice_film is not None and self.use_voice_film:
            z_social_seq = _apply_cached_film(z_social_seq, voice_film.social_out_scale, voice_film.social_out_shift)
        z_team_seq = z_social_seq[..., : self.team_dim]
        z_opp_seq = z_social_seq[..., self.team_dim :]
        if radio_vec_seq is not None:
            z_team_seq = z_team_seq + radio_vec_seq
        if return_state:
            return z_phys_seq, z_team_seq, z_opp_seq, h_phys_last, h_social_last
        return z_phys_seq, z_team_seq, z_opp_seq

    @staticmethod
    def _compute_acm_features_and_rotate_cpu_np(
        nav_np: np.ndarray,
        aim_np: np.ndarray | None,
        so_np: np.ndarray | None,
        aim_tbl_np: np.ndarray,
        realism_on: bool,
        dyn_on: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        bsz = int(nav_np.shape[0])
        if aim_np is None:
            acm_in = np.zeros((bsz, 3), dtype=np.float32)
            return acm_in, nav_np
        idx = np.clip(aim_np, 0, aim_tbl_np.shape[0] - 1)
        d = aim_tbl_np[idx].astype(np.float32, copy=True)
        if so_np is not None:
            so_dim = int(so_np.shape[-1])
            if (realism_on or dyn_on) and so_dim > SO_SUPPRESSION:
                sup_on = so_np[:, SO_SUPPRESSION] >= np.float32(_SUPPRESS_TURN_THRESH)
                d = np.where(sup_on, np.clip(d, np.float32(-_AIM_CAP_15_RAD), np.float32(_AIM_CAP_15_RAD)), d)
            if dyn_on and so_dim > SO_POSTURE:
                prone_on = so_np[:, SO_POSTURE] >= np.float32(0.75)
                d = np.where(prone_on, np.clip(d, np.float32(-_AIM_CAP_15_RAD), np.float32(_AIM_CAP_15_RAD)), d)
            if dyn_on and so_dim > SO_EVADE_KIND:
                evade_on = so_np[:, SO_EVADE_TICKS] > np.float32(0.0)
                evade_k = np.rint(so_np[:, SO_EVADE_KIND] * np.float32(6.0))
                wide_evade = (evade_k == np.float32(EVADE_SHIELD_RUSH)) | (evade_k == np.float32(EVADE_VAULT))
                ev_cap = np.where(wide_evade, np.float32(_AIM_CAP_15_RAD), np.float32(_AIM_CAP_5_RAD))
                d = np.where(evade_on, np.clip(d, -ev_cap, ev_cap), d)
        sd = np.sin(d)
        cd = np.cos(d)
        acm_in = np.stack(
            (sd, cd - np.float32(1.0), d * np.float32(_INV_PI)), axis=-1
        ).astype(np.float32, copy=False)

        u = np.mod(_NAV_DIR_OFFSETS_NP[None, :] + d[:, None] * np.float32(_INV_45_DEG_RAD), np.float32(8.0))
        uf = np.floor(u)
        i0 = uf.astype(np.intp) & 7
        i1 = (i0 + 1) & 7
        w = (u - uf).astype(np.float32, copy=False)
        i_nn = np.floor(u + np.float32(0.5)).astype(np.intp) & 7

        nav_rot = nav_np.copy()
        clr = nav_np[:, :8]
        tflags = nav_np[:, 8:16]
        rows = np.arange(bsz)[:, None]
        nav_rot[:, :8] = (np.float32(1.0) - w) * clr[rows, i0] + w * clr[rows, i1]
        nav_rot[:, 8:16] = tflags[rows, i_nn]
        ga_x, ga_y = nav_np[:, 19], nav_np[:, 20]
        nav_rot[:, 19] = ga_x * cd + ga_y * sd
        nav_rot[:, 20] = -ga_x * sd + ga_y * cd
        gb_x, gb_y = nav_np[:, 24], nav_np[:, 25]
        nav_rot[:, 24] = gb_x * cd + gb_y * sd
        nav_rot[:, 25] = -gb_x * sd + gb_y * cd
        return acm_in, nav_rot

    def _compute_move_logits(
        self,
        feat: torch.Tensor,
        *,
        nav_obs: torch.Tensor | None = None,
        nav_canon_act: torch.Tensor | None = None,
        self_obs: torch.Tensor | None = None,
        prev_act: torch.Tensor | None = None,
        move_mask: torch.Tensor | None = None,
        rule_card: torch.Tensor | None = None,
        raw_move_logits: bool = False,
        aim_action: torch.Tensor | None = None,
        macro_option_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``move_logits`` from actor trunk ``feat`` (optionally conditioned on ``aim_action``)."""
        feat_m = feat
        if self.use_macro_move_film and self.macro_move_film is not None and macro_option_emb is not None:
            _mmf_g, _mmf_b = self.macro_move_film(macro_option_emb.to(dtype=feat_m.dtype)).chunk(2, dim=-1)
            feat_m = feat_m * (1.0 + _mmf_g.tanh()) + _mmf_b
        need_acm = bool(
            self.use_aim_comp_move
            and self.aim_comp_move_proj is not None
            and self.ego_move_frame
        )
        need_dmh = bool(
            self.use_dir_move_head
            and self.dir_move_head is not None
            and self.ego_move_frame
        )
        nav_dir_base: torch.Tensor | None = None
        if (need_acm or need_dmh) and (nav_canon_act is not None or nav_obs is not None):
            nav_dir_base = (
                nav_canon_act
                if nav_canon_act is not None
                else self._adapt_nav_obs(nav_obs)  # type: ignore[arg-type]
            )
        nav_dir = nav_dir_base
        if (
            (need_acm or need_dmh)
            and (not self.use_macro_move_film)
            and _km_native.LIB is not None
            and not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and feat.ndim == 2
            and feat.device.type == "cpu"
            and feat.dtype == torch.float32
        ):
            tbl_fb = (
                _AIM_DELTAS_FINE_RAD_T
                if int(self.num_aim_deltas) >= NUM_AIM_DELTAS_FINE
                else _AIM_DELTAS_RAD_T
            )
            out_mv = _km_native.move_logits_forward(
                self,
                feat,
                need_acm=need_acm,
                need_dmh=need_dmh,
                nav_dir_base=nav_dir_base,
                nav_obs=nav_obs,
                self_obs=self_obs,
                prev_act=prev_act,
                move_mask=move_mask,
                rule_card=rule_card,
                raw_move_logits=raw_move_logits,
                aim_action=aim_action,
                aim_tbl_fallback=tbl_fb,
                mask_fill=STANCE_MASK_FILL,
            )
            if out_mv is not None:
                return out_mv
        used_cpu_fast = False
        if need_acm and nav_dir_base is not None:
            acm_proj = self.aim_comp_move_proj
            assert acm_proj is not None
            nn_mod = torch.nn.modules.module
            mh = self.move_head
            if (
                not self.__dict__.get("training", True)
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and not torch.is_autocast_enabled("cpu")
                and not nn_mod._global_forward_hooks
                and not nn_mod._global_forward_pre_hooks
                and not acm_proj._forward_hooks
                and not acm_proj._forward_pre_hooks
                and type(acm_proj) is nn.Linear
                and type(mh) is nn.Linear
                and not mh._forward_hooks
                and not mh._forward_pre_hooks
                and feat.ndim == 2
                and feat.device.type == "cpu"
                and feat.dtype == torch.float32
                and nav_dir_base.ndim == 2
                and nav_dir_base.device.type == "cpu"
                and nav_dir_base.dtype == torch.float32
                and int(nav_dir_base.shape[-1]) >= 26
                and (
                    aim_action is None
                    or (
                        aim_action.ndim == 1
                        and aim_action.device.type == "cpu"
                        and aim_action.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
                    )
                )
                and (self_obs is None or (self_obs.ndim == 2 and self_obs.device.type == "cpu"))
                and acm_proj.weight.device.type == "cpu"
                and acm_proj.weight.dtype == torch.float32
                and mh.weight.device.type == "cpu"
                and mh.weight.dtype == torch.float32
            ):
                tbl_buf = getattr(self, "_acm_aim_tbl", None)
                if tbl_buf is not None and tbl_buf.device.type == "cpu" and tbl_buf.dtype == torch.float32:
                    aim_tbl_np = tbl_buf.detach().numpy()
                else:
                    aim_tbl_np = (
                        _AIM_DELTAS_FINE_RAD_NP
                        if int(self.num_aim_deltas) >= NUM_AIM_DELTAS_FINE
                        else _AIM_DELTAS_RAD_NP
                    )
                nav_np = nav_dir_base.detach().numpy()
                aim_np = aim_action.detach().numpy() if aim_action is not None else None
                so_np = (
                    (self_obs.detach().numpy() if self_obs.dtype == torch.float32 else self_obs.detach().float().numpy())
                    if self_obs is not None
                    else None
                )
                realism_on = True if self.env_realism_rules is None else bool(self.env_realism_rules)
                dyn_on = bool(self.env_dynamic_movement) if self.env_dynamic_movement is not None else False
                acm_in_np, nav_rot_np = self._compute_acm_features_and_rotate_cpu_np(
                    nav_np, aim_np, so_np, aim_tbl_np, realism_on, dyn_on
                )
                c_lin = torch._C._nn.linear
                if aim_np is not None:
                    feat_m = feat_m + c_lin(torch.from_numpy(acm_in_np), acm_proj.weight, acm_proj.bias)
                nav_dir = nav_dir_base if aim_np is None else torch.from_numpy(nav_rot_np)
                move_logits = c_lin(feat_m, mh.weight, mh.bias)
                used_cpu_fast = True
            else:
                if aim_action is None:
                    d_aim_eff = feat.new_zeros(feat.shape[:-1], dtype=torch.float32)
                else:
                    d_aim_eff = compute_effective_aim_delta_rad(
                        aim_action,
                        self_obs=self_obs,
                        num_aim_deltas=self.num_aim_deltas,
                        realism_rules=self.env_realism_rules,
                        dynamic_movement=self.env_dynamic_movement,
                        aim_table=getattr(self, "_acm_aim_tbl", None),
                    )
                acm_in = torch.stack(
                    (torch.sin(d_aim_eff), torch.cos(d_aim_eff) - 1.0, d_aim_eff * _INV_PI),
                    dim=-1,
                )
                if acm_in.dtype != feat.dtype:
                    acm_in = acm_in.to(dtype=feat.dtype)
                feat_m = feat_m + acm_proj(acm_in)
                nav_dir = rotate_nav_obs_for_aim_delta(
                    nav_dir_base, d_aim_eff, dir_offsets=getattr(self, "_acm_nav_offs", None)
                )

        if not used_cpu_fast:
            move_logits = self.move_head(feat_m)
        if need_dmh and self.dir_move_head is not None and nav_dir is not None:
            delta_dirs = self.dir_move_head(
                feat_m,
                nav_dir,
                self_obs=self_obs,
                prev_act=prev_act,
            )
            if delta_dirs.dtype != move_logits.dtype:
                delta_dirs = delta_dirs.to(dtype=move_logits.dtype)
            move_logits = torch.cat([move_logits[..., :1], move_logits[..., 1:] + delta_dirs], dim=-1)
        if self.use_move_mask and self.ego_move_frame and not raw_move_logits:
            m_mask = (
                move_mask
                if move_mask is not None
                else (compute_move_mask(nav_obs, rule_card) if nav_obs is not None else None)
            )
            move_logits = apply_move_mask(move_logits, m_mask)
        return move_logits

    def actor_logits(
        self,
        h_t: torch.Tensor,
        z_phys: torch.Tensor,
        z_team: torch.Tensor,
        z_opp: torch.Tensor,
        voice_film: VoiceFiLMParams | None = None,
        *,
        self_obs: torch.Tensor | None = None,
        rule_card: torch.Tensor | None = None,
        nav_obs: torch.Tensor | None = None,
        stance_mask: torch.Tensor | None = None,
        raw_stance_logits: bool = False,
        move_mask: torch.Tensor | None = None,
        raw_move_logits: bool = False,
        z_macro: torch.Tensor | None = None,
        macro_option: torch.Tensor | None = None,
        macro_radio_vec: torch.Tensor | None = None,
        slam_obs: torch.Tensor | None = None,
        spatial_mem: torch.Tensor | None = None,
        revisit_mem: torch.Tensor | None = None,
        gp_ever_clr: torch.Tensor | None = None,
        prev_act: torch.Tensor | None = None,
        ammo_cqb: bool | None = None,
        callout_mask: torch.Tensor | None = None,
        raw_callout_logits: bool = False,
        return_callout: bool = False,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        forecast_summary: torch.Tensor | None = None,
        forecast_residual: torch.Tensor | None = None,
        prev_xy: torch.Tensor | None = None,
        static_blueprint: torch.Tensor | None = None,
        static_tiles: torch.Tensor | None = None,
        match_brief_base: torch.Tensor | None = None,
        match_brief: torch.Tensor | None = None,
        dynamic_map_plan: torch.Tensor | None = None,
        aim_action: torch.Tensor | None = None,
        _km_residual: torch.Tensor | None = None,
        _return_actor_feat: bool = False,
        _skip_move_logits: bool = False,
    ) -> Any:
        """Compute factored logits ``(move_logits, aim_logits, stance_logits)``, or 4-tuple with ``callout_logits`` when ``return_callout=True``."""
        if (
            self.use_dynamic_map_planner
            and self.dynamic_map_planner is not None
            and dynamic_map_plan is None
            and _km_residual is None
        ):
            raise ValueError(
                "actor_logits requires dynamic_map_plan (or _km_residual) when "
                "use_dynamic_map_planner=True; call forward()/act() with static_blueprint "
                "(or static_tiles) and tokens/token_mask, or pass a precomputed dynamic_map_plan"
            )
        if (
            not self.__dict__.get("training", True)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cpu")
            and h_t.device.type == "cpu"
            and h_t.dtype == torch.float32
            and z_phys.dtype == torch.float32
            and z_team.dtype == torch.float32
            and z_opp.dtype == torch.float32
            and (nav_obs is None or nav_obs.device.type == "cpu")
            and (self_obs is None or self_obs.device.type == "cpu")
            and (rule_card is None or rule_card.device.type == "cpu")
            and (prev_act is None or prev_act.device.type == "cpu")
            and (prev_xy is None or prev_xy.device.type == "cpu")
        ):
            act_plan = self._get_cpu_actor_plan()
            if act_plan is not None:
                at_ops, lg_ops, ps_ops, mh_wb, ah_wb, sh_wb, ch_wb, ps_c99, ac_wb = act_plan
                d = self.__dict__
                use_jepa = d.get("use_jepa", False)
                use_mm = d.get("use_macro_mingru", False)
                mm_dim = d.get("macro_dim", 0)
                use_mgr = d.get("use_macro_manager", False)
                use_mr = d.get("use_macro_radio", False)
                use_hp = d.get("use_horizon_pyramid", False)
                use_lg = d.get("use_local_geo_skip", False)
                use_ps = d.get("use_proprio_slip", False)
                use_aec = d.get("use_armed_ego_compass", False)
                use_asc = d.get("use_armed_site_canon", False)
                use_slam = d.get("use_slam_obs", False)
                use_smem = d.get("use_spatial_mem", False)
                use_rmem = d.get("use_revisit_mem", False)
                use_gp = d.get("use_grid_prop", False)
                use_smap = d.get("use_static_map_obs", False)
                use_mb = d.get("use_match_brief", False)
                use_dmp = d.get("use_dynamic_map_planner", False)
                use_vf = d.get("use_voice_film", False)
                use_dmh = d.get("use_dir_move_head", False)
                use_mmask = d.get("use_move_mask", False)
                ego_mf = d.get("ego_move_frame", False)
                use_smask = d.get("use_stance_mask", False)
                n_st = d.get("num_stance_acts", NUM_STANCE_ACTS)
                env_dyn = d.get("env_dynamic_movement", None)
                use_ch = d.get("use_callout_head", False)
                use_acm = d.get("use_aim_comp_move", False)
                nav_dim = d.get("nav_obs_dim", NAV_OBS_DIM)
                hp_mod = self._modules.get("horizon_pyramid_bottleneck")
                if not (use_hp and hp_mod is not None and forecast_residual is None):
                    c_lin = torch._C._nn.linear
                    z_phys_in = z_phys.detach() if use_jepa else z_phys
                    parts = [h_t, z_phys_in, z_team, z_opp]
                    if use_mm:
                        if z_macro is not None:
                            zm = z_macro if z_macro.dtype == torch.float32 else z_macro.to(torch.float32)
                        else:
                            zm = h_t.new_zeros((*h_t.shape[:-1], mm_dim))
                        parts.append(zm)
                    if use_mgr:
                        mgr_m = self._modules.get("macro_manager")
                        if mgr_m is not None:
                            if macro_option is not None:
                                if self_obs is not None:
                                    is_red = self_obs[..., 9] > 0.5
                                else:
                                    is_red = torch.zeros(h_t.shape[:-1], dtype=torch.bool)
                                opt_emb = mgr_m.embed_option(macro_option, is_red)
                                if opt_emb.dtype != torch.float32:
                                    opt_emb = opt_emb.to(torch.float32)
                            else:
                                opt_emb = h_t.new_zeros((*h_t.shape[:-1], MACRO_OPTION_EMBED_DIM))
                            parts.append(opt_emb)
                    if use_mr:
                        if macro_radio_vec is not None:
                            mr = macro_radio_vec if macro_radio_vec.dtype == torch.float32 else macro_radio_vec.to(torch.float32)
                        else:
                            mr = h_t.new_zeros((*h_t.shape[:-1], MACRO_RADIO_DIM))
                        parts.append(mr)
                    if use_aec and ac_wb is not None and self_obs is not None:
                        pre = c_lin(torch.cat(parts, dim=-1), at_ops[0][1], at_ops[0][2])
                        if self_obs.ndim == 2 and self_obs.dtype == torch.float32:
                            aec_in = torch.from_numpy(_compute_armed_ego_compass_features_cpu_np(self_obs))
                        else:
                            aec_in = compute_armed_ego_compass_features(self_obs)
                            if aec_in.dtype != torch.float32:
                                aec_in = aec_in.to(torch.float32)
                        feat = torch._C._nn.silu(pre + c_lin(aec_in, ac_wb[0], ac_wb[1]))
                    else:
                        feat = self._run_cpu_seq(at_ops, torch.cat(parts, dim=-1))
                    if use_hp and hp_mod is not None and forecast_residual is not None:
                        fc_res = forecast_residual if forecast_residual.dtype == torch.float32 else forecast_residual.to(torch.float32)
                        feat = feat + fc_res
                    nav_canon_cpu: torch.Tensor | None = None
                    need_nav_canon_cpu = bool(
                        use_asc
                        and nav_obs is not None
                        and ((use_lg and lg_ops is not None) or (use_dmh and ego_mf))
                    )
                    if need_nav_canon_cpu:
                        if self_obs is None:
                            raise ValueError(
                                "use_armed_site_canon=True requires self_obs when nav_obs is passed to actor_logits"
                            )
                        nav_pre_c = nav_obs if nav_obs.shape[-1] == nav_dim else self._adapt_nav_obs(nav_obs)
                        if nav_pre_c.dtype != torch.float32:
                            nav_pre_c = nav_pre_c.to(torch.float32)
                        if self_obs.dtype == torch.float32:
                            _, nav_canon_cpu = _canonicalize_armed_site_obs_cpu_np(self_obs, nav_pre_c)
                        else:
                            _, nav_canon_cpu = canonicalize_armed_site_obs(self_obs, nav_pre_c)
                            if nav_canon_cpu is not None and nav_canon_cpu.dtype != torch.float32:
                                nav_canon_cpu = nav_canon_cpu.to(torch.float32)
                    if use_lg and lg_ops is not None and nav_obs is not None:
                        if nav_canon_cpu is not None:
                            nav_in = nav_canon_cpu
                        else:
                            nav_in = nav_obs if nav_obs.shape[-1] == nav_dim else self._adapt_nav_obs(nav_obs)
                            if nav_in.dtype != torch.float32:
                                nav_in = nav_in.to(torch.float32)
                        feat = feat + self._run_cpu_seq(lg_ops, nav_in)
                    if use_ps and ps_ops is not None and self_obs is not None and prev_act is not None and prev_xy is not None:
                        bsz_ps = int(self_obs.shape[0]) if self_obs.ndim == 2 else 0
                        ps_done = False
                        if (
                            ps_c99 is not None
                            and bsz_ps > 0
                            and prev_act.ndim == 2
                            and prev_xy.ndim == 2
                            and feat.ndim == 2
                            and int(prev_act.shape[0]) == bsz_ps
                            and int(prev_xy.shape[0]) == bsz_ps
                            and int(feat.shape[0]) == bsz_ps
                            and int(feat.shape[1]) == ps_c99[3]
                            and int(self_obs.shape[1]) >= 9
                            and int(prev_act.shape[1]) >= 9
                            and int(prev_xy.shape[1]) >= 2
                            and self_obs.dtype == torch.float32
                            and prev_act.dtype == torch.float32
                            and prev_xy.dtype == torch.float32
                            and feat.dtype == torch.float32
                            and self_obs.is_contiguous()
                            and prev_act.is_contiguous()
                            and prev_xy.is_contiguous()
                            and feat.is_contiguous()
                            and (
                                rule_card is None
                                or (
                                    rule_card.ndim == 2
                                    and int(rule_card.shape[0]) in (1, bsz_ps)
                                    and rule_card.dtype == torch.float32
                                    and rule_card.is_contiguous()
                                )
                            )
                        ):
                            lib = _get_c99_fast_lib()
                            if lib is not None and hasattr(lib, "ts_proprio_slip_skip_cpu"):
                                rc_ptr = rule_card.data_ptr() if rule_card is not None else 0
                                rc_rows = int(rule_card.shape[0]) if rule_card is not None else 0
                                rc_stride = int(rule_card.shape[1]) if rule_card is not None else 0
                                out_feat = torch.empty((bsz_ps, ps_c99[3]), dtype=torch.float32)
                                if lib.ts_proprio_slip_skip_cpu(
                                    self_obs.data_ptr(),
                                    int(self_obs.shape[1]),
                                    prev_act.data_ptr(),
                                    int(prev_act.shape[1]),
                                    prev_xy.data_ptr(),
                                    int(prev_xy.shape[1]),
                                    rc_ptr,
                                    rc_rows,
                                    rc_stride,
                                    1 if ego_mf else 0,
                                    bsz_ps,
                                    ps_c99[4],
                                    ps_c99[2],
                                    ps_c99[3],
                                    ps_c99[0],
                                    ps_c99[1],
                                    feat.data_ptr(),
                                    out_feat.data_ptr(),
                                ) == 0:
                                    feat = out_feat
                                    ps_done = True
                        if not ps_done:
                            if (
                                self_obs.ndim == 2
                                and prev_act.ndim == 2
                                and prev_xy.ndim == 2
                                and self_obs.shape[0] == prev_act.shape[0]
                                and self_obs.shape[0] == prev_xy.shape[0]
                                and (rule_card is None or (rule_card.ndim == 2 and rule_card.shape[0] in (1, self_obs.shape[0])))
                            ):
                                ps_np = _compute_proprio_slip_features_cpu_np(
                                    self_obs, prev_act, ego_move_frame=ego_mf, rule_card=rule_card, prev_xy=prev_xy
                                )
                                ps_in = torch.from_numpy(ps_np)
                            else:
                                pm_buf = self._buffers.get(
                                    "_proprio_ego_mat" if ego_mf else "_proprio_world_mat"
                                )
                                ps_in = compute_proprio_slip_features(
                                    self_obs,
                                    prev_act,
                                    ego_move_frame=ego_mf,
                                    rule_card=rule_card,
                                    prev_xy=prev_xy,
                                    move_mat=pm_buf,
                                )
                            feat = feat + self._run_cpu_seq(ps_ops, ps_in)
                    if use_slam and slam_obs is not None and self_obs is not None:
                        slam_m = self._modules.get("slam_encoder")
                        if slam_m is not None:
                            sr = slam_m(slam_obs, self_obs, env_dims=env_dims)
                            feat = feat + (sr if sr.dtype == torch.float32 else sr.to(torch.float32))
                    if use_smem and spatial_mem is not None and self_obs is not None:
                        sm_m = self._modules.get("spatial_mem")
                        if sm_m is not None:
                            mr_s = sm_m.read_actor(spatial_mem, self_obs, env_dims=env_dims)
                            feat = feat + (mr_s if mr_s.dtype == torch.float32 else mr_s.to(torch.float32))
                    if use_rmem and revisit_mem is not None and self_obs is not None:
                        rm_m = self._modules.get("revisit_mem")
                        if rm_m is not None:
                            rr_s = rm_m.read_actor(revisit_mem, self_obs, env_dims=env_dims)
                            feat = feat + (rr_s if rr_s.dtype == torch.float32 else rr_s.to(torch.float32))
                    if use_gp and self_obs is not None:
                        gp_m = self._modules.get("grid_prop")
                        if gp_m is not None:
                            gp_s = gp_m(
                                self_obs,
                                revisit_mem=revisit_mem if use_rmem else None,
                                slam_obs=slam_obs if use_slam else None,
                                ever_clr=gp_ever_clr if use_slam else None,
                                env_dims=env_dims,
                            )
                            feat = feat + (gp_s if gp_s.dtype == torch.float32 else gp_s.to(torch.float32))
                    if _km_residual is not None:
                        feat = feat + (
                            _km_residual if _km_residual.dtype == torch.float32 else _km_residual.to(torch.float32)
                        )
                    elif (use_smap or use_mb or use_dmp) and self_obs is not None:
                        km_res_cpu = (
                            _km_native.forward_batched(
                                self,
                                self_obs,
                                static_blueprint=static_blueprint,
                                dynamic_map_plan=dynamic_map_plan,
                                match_brief=match_brief,
                                match_brief_base=match_brief_base,
                                env_dims=env_dims,
                            )
                            if (
                                _km_native.LIB is not None
                                and not (use_smap and static_blueprint is None and static_tiles is not None)
                            )
                            else None
                        )
                        if km_res_cpu is not None:
                            feat = feat + km_res_cpu
                        else:
                            if use_smap:
                                smap_m = self._modules.get("static_map_encoder")
                                if smap_m is not None:
                                    bp_in = static_blueprint
                                    if bp_in is None and static_tiles is not None and self_obs.shape[-1] > 9:
                                        bp_in = smap_m.encode_tiles(static_tiles, self_obs[..., 9], env_dims=env_dims)
                                    if bp_in is not None:
                                        smap_r = smap_m.read_actor(bp_in, self_obs, env_dims=env_dims)
                                        feat = feat + (smap_r if smap_r.dtype == torch.float32 else smap_r.to(torch.float32))
                            if use_mb:
                                mb_m = self._modules.get("match_brief_mlp")
                                if mb_m is not None:
                                    if match_brief is not None:
                                        mb_r = mb_m(match_brief, self_obs=self_obs, is_ego_relative=True)
                                        feat = feat + (mb_r if mb_r.dtype == torch.float32 else mb_r.to(torch.float32))
                                    elif match_brief_base is not None:
                                        mb_r = mb_m(match_brief_base, self_obs=self_obs, is_ego_relative=False)
                                        feat = feat + (mb_r if mb_r.dtype == torch.float32 else mb_r.to(torch.float32))
                            if use_dmp and dynamic_map_plan is not None:
                                dmp_m = self._modules.get("dynamic_map_planner")
                                if dmp_m is not None:
                                    dmp_r = dmp_m.read_actor(dynamic_map_plan, self_obs, env_dims=env_dims)
                                    feat = feat + (dmp_r if dmp_r.dtype == torch.float32 else dmp_r.to(torch.float32))
                    if voice_film is not None and use_vf:
                        feat = _apply_cached_film(feat, voice_film.actor_scale, voice_film.actor_shift)
                    if _skip_move_logits:
                        move_logits = feat.new_zeros((*feat.shape[:-1], NUM_MOVE_DIRS))
                    elif use_acm and ego_mf and nav_obs is not None:
                        move_logits = self._compute_move_logits(
                            feat,
                            nav_obs=nav_obs,
                            nav_canon_act=nav_canon_cpu,
                            self_obs=self_obs,
                            prev_act=prev_act,
                            move_mask=move_mask,
                            rule_card=rule_card,
                            raw_move_logits=raw_move_logits,
                            aim_action=aim_action,
                            macro_option_emb=None,
                        )
                    else:
                        move_logits = c_lin(feat, mh_wb[0], mh_wb[1])
                        if use_dmh and ego_mf and nav_obs is not None:
                            dmh_m = self._modules.get("dir_move_head")
                            if dmh_m is not None:
                                nav_dir = (
                                    nav_canon_cpu
                                    if nav_canon_cpu is not None
                                    else (nav_obs if nav_obs.shape[-1] == nav_dim else self._adapt_nav_obs(nav_obs))
                                )
                                dd = dmh_m(feat, nav_dir, self_obs=self_obs, prev_act=prev_act)
                                if dd.dtype != torch.float32:
                                    dd = dd.to(torch.float32)
                                move_logits = torch.cat((move_logits[..., :1], move_logits[..., 1:] + dd), dim=-1)
                        if use_mmask and ego_mf and not raw_move_logits:
                            m_mask = (
                                move_mask
                                if move_mask is not None
                                else (compute_move_mask(nav_obs, rule_card) if nav_obs is not None else None)
                            )
                            move_logits = apply_move_mask(move_logits, m_mask)
                    stance_logits = c_lin(feat, sh_wb[0], sh_wb[1])
                    if use_smask and not raw_stance_logits:
                        if stance_mask is not None:
                            mask = stance_mask
                        elif self_obs is not None:
                            if n_st == NUM_STANCE_ACTS and ammo_cqb is None:
                                mask = compute_stance_mask(self_obs, rule_card)
                            else:
                                mask = compute_stance_mask(
                                    self_obs,
                                    rule_card,
                                    num_stance_acts=n_st,
                                    ammo_cqb=ammo_cqb,
                                    dynamic_movement=env_dyn,
                                )
                        else:
                            mask = None
                        stance_logits = apply_stance_mask(stance_logits, mask)
                    aim_logits = c_lin(feat, ah_wb[0], ah_wb[1])
                    if not return_callout:
                        if _return_actor_feat:
                            return move_logits, aim_logits, stance_logits, feat, nav_canon_cpu
                        return move_logits, aim_logits, stance_logits
                    callout_logits: torch.Tensor | None = None
                    if use_ch and ch_wb is not None:
                        callout_logits = c_lin(feat, ch_wb[0], ch_wb[1])
                        if not raw_callout_logits:
                            cm = _resolve_callout_mask(callout_logits, callout_mask, self_obs)
                            callout_logits = _apply_resolved_callout_mask(callout_logits, cm)
                    if _return_actor_feat:
                        return move_logits, aim_logits, stance_logits, callout_logits, feat, nav_canon_cpu
                    return move_logits, aim_logits, stance_logits, callout_logits

        # When JEPA is enabled, detach z_phys into the actor so PPO never leaks policy bias
        # into the physics-identification context.
        z_phys_in = z_phys.detach() if self.use_jepa else z_phys
        parts = [h_t, z_phys_in, z_team, z_opp]
        if self.use_macro_mingru:
            zm = (
                (z_macro if z_macro.dtype == h_t.dtype else z_macro.to(dtype=h_t.dtype))
                if z_macro is not None
                else h_t.new_zeros((*h_t.shape[:-1], self.macro_dim))
            )
            parts.append(zm)
        opt_emb: torch.Tensor | None = None
        if self.use_macro_manager and self.macro_manager is not None:
            if macro_option is not None:
                if self_obs is not None:
                    is_red = self_obs[..., 9] > 0.5
                else:
                    is_red = torch.zeros(h_t.shape[:-1], dtype=torch.bool, device=h_t.device)
                opt_emb = self.macro_manager.embed_option(macro_option, is_red)
                if opt_emb.dtype != h_t.dtype:
                    opt_emb = opt_emb.to(dtype=h_t.dtype)
            else:
                opt_emb = h_t.new_zeros((*h_t.shape[:-1], MACRO_OPTION_EMBED_DIM))
            parts.append(opt_emb)
        if self.use_macro_radio:
            mr = (
                (macro_radio_vec if macro_radio_vec.dtype == h_t.dtype else macro_radio_vec.to(dtype=h_t.dtype))
                if macro_radio_vec is not None
                else h_t.new_zeros((*h_t.shape[:-1], MACRO_RADIO_DIM))
            )
            parts.append(mr)
        if (
            self.use_armed_ego_compass
            and self.armed_compass_proj is not None
            and self_obs is not None
        ):
            trunk_pre = self.actor_trunk[0](torch.cat(parts, dim=-1))
            aec_in = compute_armed_ego_compass_features(self_obs)
            if aec_in.dtype != trunk_pre.dtype:
                aec_in = aec_in.to(dtype=trunk_pre.dtype)
            feat = self.actor_trunk[1](trunk_pre + self.armed_compass_proj(aec_in))
        else:
            feat = self.actor_trunk(torch.cat(parts, dim=-1))
        if self.use_macro_option_film and self.macro_option_film is not None and opt_emb is not None:
            _mof_g, _mof_b = self.macro_option_film(opt_emb.to(dtype=feat.dtype)).chunk(2, dim=-1)
            feat = feat * (1.0 + _mof_g.tanh()) + _mof_b
        if self.use_horizon_pyramid and self.horizon_pyramid_bottleneck is not None:
            if forecast_residual is not None:
                fc_res = forecast_residual
            else:
                fc_sum = forecast_summary
                if fc_sum is None:
                    fc_zm = (
                        (z_macro if z_macro.dtype == h_t.dtype else z_macro.to(dtype=h_t.dtype))
                        if (self.use_macro_mingru and z_macro is not None)
                        else (
                            h_t.new_zeros((*h_t.shape[:-1], self.macro_dim))
                            if self.use_macro_mingru
                            else None
                        )
                    )
                    fc_sum = self.horizon_pyramid_bottleneck(h_t, z_opp, z_team, fc_zm)["summary"]
                fc_res = self.horizon_pyramid_bottleneck.actor_residual(fc_sum)
            if fc_res.dtype != feat.dtype:
                fc_res = fc_res.to(dtype=feat.dtype)
            feat = feat + fc_res
        nav_canon_act: torch.Tensor | None = None
        if (
            self.use_armed_site_canon
            and nav_obs is not None
            and (
                (self.use_local_geo_skip and self.local_geo_skip is not None)
                or (self.use_dir_move_head and self.dir_move_head is not None and self.ego_move_frame)
            )
        ):
            if self_obs is None:
                raise ValueError(
                    "use_armed_site_canon=True requires self_obs when nav_obs is passed to actor_logits"
                )
            _, nav_canon_act = canonicalize_armed_site_obs(self_obs, self._adapt_nav_obs(nav_obs))
        if self.use_local_geo_skip and self.local_geo_skip is not None and nav_obs is not None:
            nav_in = nav_canon_act if nav_canon_act is not None else self._adapt_nav_obs(nav_obs)
            if nav_in.dtype != feat.dtype:
                nav_in = nav_in.to(dtype=feat.dtype)
            feat = feat + self.local_geo_skip(nav_in)
        if (
            self.use_proprio_slip
            and self.proprio_slip_skip is not None
            and self_obs is not None
            and prev_act is not None
            and prev_xy is not None
        ):
            pm_buf = self._proprio_ego_mat if self.ego_move_frame else self._proprio_world_mat
            ps_in = compute_proprio_slip_features(
                self_obs,
                prev_act,
                ego_move_frame=self.ego_move_frame,
                rule_card=rule_card,
                prev_xy=prev_xy,
                move_mat=pm_buf,
            )
            if ps_in.dtype != feat.dtype:
                ps_in = ps_in.to(dtype=feat.dtype)
            feat = feat + self.proprio_slip_skip(ps_in)
        if self.use_slam_obs and self.slam_encoder is not None and slam_obs is not None and self_obs is not None:
            slam_res = self.slam_encoder(slam_obs, self_obs, env_dims=env_dims)
            if slam_res.dtype != feat.dtype:
                slam_res = slam_res.to(dtype=feat.dtype)
            feat = feat + slam_res
        if self.use_spatial_mem and self.spatial_mem is not None and spatial_mem is not None and self_obs is not None:
            mem_res = self.spatial_mem.read_actor(spatial_mem, self_obs, env_dims=env_dims)
            if mem_res.dtype != feat.dtype:
                mem_res = mem_res.to(dtype=feat.dtype)
            feat = feat + mem_res
        if self.use_revisit_mem and self.revisit_mem is not None and revisit_mem is not None and self_obs is not None:
            rmem_res = self.revisit_mem.read_actor(revisit_mem, self_obs, env_dims=env_dims)
            if rmem_res.dtype != feat.dtype:
                rmem_res = rmem_res.to(dtype=feat.dtype)
            feat = feat + rmem_res
        if self.use_grid_prop and self.grid_prop is not None and self_obs is not None:
            gp_res = self.grid_prop(
                self_obs,
                revisit_mem=revisit_mem if self.use_revisit_mem else None,
                slam_obs=slam_obs if self.use_slam_obs else None,
                ever_clr=gp_ever_clr if self.use_slam_obs else None,
                env_dims=env_dims,
            )
            if gp_res.dtype != feat.dtype:
                gp_res = gp_res.to(dtype=feat.dtype)
            feat = feat + gp_res
        if _km_residual is not None:
            feat = feat + (_km_residual if _km_residual.dtype == feat.dtype else _km_residual.to(dtype=feat.dtype))
        elif (
            (self.use_static_map_obs or self.use_match_brief or self.use_dynamic_map_planner)
            and self_obs is not None
        ):
            km_res_fb = (
                _km_native.forward_batched(
                    self,
                    self_obs,
                    static_blueprint=static_blueprint,
                    dynamic_map_plan=dynamic_map_plan,
                    match_brief=match_brief,
                    match_brief_base=match_brief_base,
                    env_dims=env_dims,
                )
                if (
                    _km_native.LIB is not None
                    and not (self.use_static_map_obs and static_blueprint is None and static_tiles is not None)
                )
                else None
            )
            if km_res_fb is not None:
                feat = feat + (km_res_fb if km_res_fb.dtype == feat.dtype else km_res_fb.to(dtype=feat.dtype))
            else:
                if self.use_static_map_obs and self.static_map_encoder is not None:
                    bp_in = static_blueprint
                    if bp_in is None and static_tiles is not None and self_obs.shape[-1] > 9:
                        bp_in = self.static_map_encoder.encode_tiles(static_tiles, self_obs[..., 9], env_dims=env_dims)
                    if bp_in is not None:
                        smap_res = self.static_map_encoder.read_actor(bp_in, self_obs, env_dims=env_dims)
                        if smap_res.dtype != feat.dtype:
                            smap_res = smap_res.to(dtype=feat.dtype)
                        feat = feat + smap_res
                if self.use_match_brief and self.match_brief_mlp is not None:
                    if match_brief is not None:
                        mb_res = self.match_brief_mlp(match_brief, self_obs=self_obs, is_ego_relative=True)
                        if mb_res.dtype != feat.dtype:
                            mb_res = mb_res.to(dtype=feat.dtype)
                        feat = feat + mb_res
                    elif match_brief_base is not None:
                        mb_res = self.match_brief_mlp(match_brief_base, self_obs=self_obs, is_ego_relative=False)
                        if mb_res.dtype != feat.dtype:
                            mb_res = mb_res.to(dtype=feat.dtype)
                        feat = feat + mb_res
                if self.use_dynamic_map_planner and self.dynamic_map_planner is not None and dynamic_map_plan is not None:
                    dmp_res = self.dynamic_map_planner.read_actor(dynamic_map_plan, self_obs, env_dims=env_dims)
                    if dmp_res.dtype != feat.dtype:
                        dmp_res = dmp_res.to(dtype=feat.dtype)
                    feat = feat + dmp_res
        if voice_film is not None and self.use_voice_film:
            feat = _apply_cached_film(feat, voice_film.actor_scale, voice_film.actor_shift)
        if _skip_move_logits:
            move_logits = feat.new_zeros((*feat.shape[:-1], NUM_MOVE_DIRS))
        else:
            move_logits = self._compute_move_logits(
                feat,
                nav_obs=nav_obs,
                nav_canon_act=nav_canon_act,
                self_obs=self_obs,
                prev_act=prev_act,
                move_mask=move_mask,
                rule_card=rule_card,
                raw_move_logits=raw_move_logits,
                aim_action=aim_action,
                macro_option_emb=opt_emb,
            )
        stance_logits = self.stance_head(feat)
        if self.use_stance_mask and not raw_stance_logits:
            if stance_mask is not None:
                mask = stance_mask
            elif self_obs is not None:
                if self.num_stance_acts == NUM_STANCE_ACTS and ammo_cqb is None:
                    mask = compute_stance_mask(self_obs, rule_card)
                else:
                    mask = compute_stance_mask(
                        self_obs,
                        rule_card,
                        num_stance_acts=self.num_stance_acts,
                        ammo_cqb=ammo_cqb,
                        dynamic_movement=self.env_dynamic_movement,
                    )
            else:
                mask = None
            stance_logits = apply_stance_mask(stance_logits, mask)
        aim_logits = self.aim_head(feat)
        if not return_callout:
            if _return_actor_feat:
                return move_logits, aim_logits, stance_logits, feat, nav_canon_act
            return move_logits, aim_logits, stance_logits
        callout_logits: torch.Tensor | None = None
        if self.use_callout_head and self.callout_head is not None:
            callout_logits = self.callout_head(feat)
            if not raw_callout_logits:
                cm = _resolve_callout_mask(callout_logits, callout_mask, self_obs)
                callout_logits = _apply_resolved_callout_mask(callout_logits, cm)
        if _return_actor_feat:
            return move_logits, aim_logits, stance_logits, callout_logits, feat, nav_canon_act
        return move_logits, aim_logits, stance_logits, callout_logits

    def predict_spatial_belief(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        self_obs: torch.Tensor,
        *,
        belief_head: SpatialWorldModelHead | None = None,
        cell_static_feats: torch.Tensor | None = None,
        solid_mask: torch.Tensor | None = None,
        slam_obs: torch.Tensor | None = None,
        spatial_mem: torch.Tensor | None = None,
        sighting_grid: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        mem_dims: torch.Tensor | np.ndarray | float | int | None = None,
        map_w: float | int | None = None,
        map_h: float | int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Head-only occupancy prediction reusing policy ``(h_t, z_opp)`` with OOB masking.

        Applies ``solid_mask | oob_mask`` before softmax when ``map_w``/``map_h`` (or
        ``solid_mask``) are provided. ``mem_dims`` defaults to ``env_dims`` when omitted.
        """
        occ_head = belief_head if belief_head is not None else self.spatial_wm
        if occ_head is None:
            raise RuntimeError("predict_spatial_belief requires a spatial occupancy head")
        if getattr(occ_head, "use_swm_sighting_mem", False) and sighting_grid is None:
            warnings.warn(
                "predict_spatial_belief called with use_swm_sighting_mem=True and sighting_grid=None; "
                "occ_sighting_* residual is skipped (feed step_entity_sighting_grid for live parity).",
                UserWarning,
                stacklevel=2,
            )
        eff_solid = solid_mask
        eff_crop = bool(getattr(occ_head, "swm_active_crop", False))
        eff_env_dims = env_dims
        if map_w is not None or map_h is not None:
            mw = float(MAP_W if map_w is None else map_w)
            mh = float(MAP_H if map_h is None else map_h)
            if eff_crop and eff_env_dims is None:
                eff_env_dims = float(max(mw, mh))
            oob = compute_belief_grid_oob_mask(
                occ_head.grid_size,
                mw,
                mh,
                device=h_t.device,
                active_crop=eff_crop,
            )
            if eff_solid is None:
                eff_solid = oob.expand(*h_t.shape[:-1], occ_head.num_cells)
            else:
                eff_solid = eff_solid.to(device=h_t.device, dtype=torch.bool) | oob
        eff_mem_dims = eff_env_dims if mem_dims is None else mem_dims
        return occ_head.predict_occupancy_probs(
            h_t,
            z_opp,
            self_obs=self_obs,
            solid_mask=eff_solid,
            cell_static_feats=cell_static_feats,
            slam_obs=slam_obs,
            spatial_mem=spatial_mem,
            sighting_grid=sighting_grid,
            env_dims=eff_env_dims,
            mem_dims=eff_mem_dims,
        )

    def predict_belief_ghosts(
        self,
        *args: Any,
        hidden: AgentState | None = None,
        state: AgentState | None = None,
        **kwargs: Any,
    ) -> Any:
        """Predict top-K Belief Ghosts.

        Supports two calling conventions:
          1. Internal / training API: ``predict_belief_ghosts(z_opp, h_t)`` -> tensor
             ``(..., K, 3)`` with ``(rel_x in [-1, 1], rel_y in [-1, 1], conf in [0, 1])``.
          2. Viewer / inference API:
             ``predict_belief_ghosts(self_obs, ray_obs, tokens, token_mask, rule_card, hidden=...)``
             -> list of world-space ``{"x": float, "y": float, "conf": float}`` dicts.
             Prefers ``belief_head`` or ``self.spatial_wm`` whenever present (never gated on
             ``self.jepa.strip_ghost``).
        """
        if len(args) == 2 and not kwargs:
            z_opp, h_t = args
            return self.jepa.predict_belief_ghosts(z_opp, h_t)

        if "z_opp" in kwargs and "h_t" in kwargs and len(args) == 0:
            return self.jepa.predict_belief_ghosts(kwargs["z_opp"], kwargs["h_t"])

        if len(args) >= 5:
            self_obs, ray_obs, tokens, token_mask, rule_card = args[:5]
            st = state if state is not None else hidden
            bsz = self_obs.shape[0]
            if st is None or not isinstance(st, AgentState) or st.h_phys.shape[0] != bsz:
                st = self.init_state(bsz, device=self_obs.device, dtype=self_obs.dtype)
            slam_obs = kwargs.get("slam_obs")
            env_dims = kwargs.get("env_dims")
            mem_dims = kwargs.get("mem_dims")
            spatial_mem = kwargs.get("spatial_mem")
            pre_h = kwargs.get("h_t")
            pre_z_opp = kwargs.get("z_opp")
            if pre_h is not None and pre_z_opp is not None:
                h_t = pre_h
                z_opp = pre_z_opp
                if spatial_mem is None and st.h_spatial_mem is not None:
                    spatial_mem = st.h_spatial_mem
            else:
                h_t = self.encode_obs(
                    self_obs,
                    ray_obs,
                    tokens,
                    token_mask,
                    rule_card,
                    voice_film=kwargs.get("voice_film"),
                    nav_obs=kwargs.get("nav_obs"),
                )
                _, _, z_opp, _ = self.step_context(
                    h_t,
                    st,
                    voice_film=kwargs.get("voice_film"),
                    radio_vec=kwargs.get("radio_vec"),
                )
                if spatial_mem is None and st.h_spatial_mem is not None:
                    spatial_mem = st.h_spatial_mem

            occ_head = kwargs.get("belief_head")
            if occ_head is None:
                occ_head = self.spatial_wm
            map_w = kwargs.get("map_w")
            map_h = kwargs.get("map_h")
            eff_map_w = float(MAP_W if map_w is None else map_w)
            eff_map_h = float(MAP_H if map_h is None else map_h)
            if occ_head is not None:
                csf = kwargs.get("cell_static_feats")
                if csf is None:
                    # Guard against unconditioned omit_csf collapse (46.8m / 85.5% wall mass)
                    # between Slice 1 and Slice 2 callers; returning [] triggers safe MEM fallback.
                    return []
                occ_p, any_p = self.predict_spatial_belief(
                    h_t,
                    z_opp,
                    self_obs,
                    belief_head=occ_head,
                    cell_static_feats=csf,
                    solid_mask=kwargs.get("solid_mask"),
                    slam_obs=slam_obs,
                    spatial_mem=spatial_mem,
                    sighting_grid=kwargs.get("sighting_grid"),
                    env_dims=env_dims,
                    mem_dims=mem_dims,
                    map_w=eff_map_w,
                    map_h=eff_map_h,
                )
                eff_crop = bool(getattr(occ_head, "swm_active_crop", False))
                eff_env_dims = (
                    float(max(eff_map_w, eff_map_h))
                    if (eff_crop and env_dims is None)
                    else env_dims
                )
                cell_m = (float(eff_map_w) if eff_crop else float(MAP_W)) / float(occ_head.grid_size)
                min_dist_m = float(kwargs.get("min_dist_m", 1.5 * cell_m))
                rel_ghosts = occ_head.extract_top_k_ghosts(
                    occ_p,
                    self_obs[:, :2],
                    k=self.num_ghosts,
                    min_dist_m=min_dist_m,
                    any_prob=any_p,
                    env_dims=eff_env_dims,
                )
                source_tag = "spatial_wm"
            else:
                rel_ghosts = self.jepa.predict_belief_ghosts(z_opp, h_t)  # (B, K, 3)
                source_tag = "legacy"

            # Convert ego-relative (dx/64, dy/64) to world-space (x, y) clamped to logical (map_w, map_h).
            self_xy = self_obs[:, :2]  # (B, 2) normalized by OBS_POS_SCALE (64.0)
            alive = self_obs[:, 8] > 0.5
            max_wx = max(0.02, eff_map_w / float(OBS_POS_SCALE) - 0.01)
            max_wy = max(0.02, eff_map_h / float(OBS_POS_SCALE) - 0.01)
            world_xy = self_xy.unsqueeze(1) + rel_ghosts[..., :2]
            world_xy = torch.stack(
                [world_xy[..., 0].clamp(0.01, max_wx), world_xy[..., 1].clamp(0.01, max_wy)], dim=-1
            )
            confs = rel_ghosts[..., 2]

            ghosts: list[dict[str, Any]] = []
            w_np = world_xy.detach().cpu().numpy()
            c_np = confs.detach().cpu().numpy()
            a_np = alive.detach().cpu().numpy()
            min_conf = float(kwargs.get("min_conf", 0.15))
            for i in range(bsz):
                if not bool(a_np[i]):
                    continue
                for k in range(self.num_ghosts):
                    c = float(c_np[i, k])
                    if c >= min_conf:
                        ghosts.append(
                            {
                                "x": float(w_np[i, k, 0] * OBS_POS_SCALE),
                                "y": float(w_np[i, k, 1] * OBS_POS_SCALE),
                                "conf": c,
                                "coord_unit": "m",
                                "belief_source": source_tag,
                            }
                        )
            return ghosts

        raise TypeError(
            "predict_belief_ghosts expects (z_opp, h_t) or "
            "(self_obs, ray_obs, tokens, token_mask, rule_card, hidden=...)"
        )

    def forward(
        self,
        self_obs: torch.Tensor,
        ray_obs: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        rule_card: torch.Tensor,
        state: AgentState | None = None,
        hidden: AgentState | None = None,
        return_beliefs: bool = False,
        voice_film: VoiceFiLMParams | None = None,
        radio_prev_emb: torch.Tensor | None = None,
        radio_mask: torch.Tensor | None = None,
        radio_vec: torch.Tensor | None = None,
        nav_obs: torch.Tensor | None = None,
        macro_option: torch.Tensor | None = None,
        macro_radio_vec: torch.Tensor | None = None,
        macro_radio_prev_emb: torch.Tensor | None = None,
        macro_radio_prev_code: torch.Tensor | None = None,
        macro_radio_mask: torch.Tensor | None = None,
        team_size: int | None = None,
        deterministic_macro: bool = False,
        macro_temperature: float = 1.0,
        macro_option_rand_prob: float = 0.0,
        skip_macro_radio_tx: bool = False,
        extra_stems: Mapping[str, torch.Tensor] | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        drop_base_stems: Sequence[str] | Mapping[str, torch.Tensor] | None = None,
        clock_ratio: float | None = None,
        audio_obs: torch.Tensor | None = None,
        vis_obs: torch.Tensor | None = None,
        vis_agent_slots: torch.Tensor | None = None,
        stance_mask: torch.Tensor | None = None,
        raw_stance_logits: bool = False,
        slam_obs: torch.Tensor | None = None,
        move_mask: torch.Tensor | None = None,
        raw_move_logits: bool = False,
        ammo_cqb: bool | None = None,
        callout_mask: torch.Tensor | None = None,
        raw_callout_logits: bool = False,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        static_blueprint: torch.Tensor | None = None,
        static_tiles: torch.Tensor | None = None,
        match_brief_base: torch.Tensor | None = None,
        match_brief: torch.Tensor | None = None,
        dynamic_map_plan: torch.Tensor | None = None,
        aim_action: torch.Tensor | None = None,
        reload_mask: torch.Tensor | None = None,
        raw_reload_logits: bool = False,
        _return_actor_feat: bool = False,
        _skip_move_logits: bool = False,
    ) -> dict[str, Any]:
        """Single-tick forward pass for a batch of ``B`` agents (e.g., B=3, 5, 8, 12 or N*A).

        ``env_dims`` is optional **per-agent** ``(B,)`` (or scalar) logical map dim in meters
        (never env-indexed ``(E,)``); ``None`` stays bit-identical to ``OBS_POS_SCALE`` (64.0).
        """
        bsz = self_obs.shape[0]
        st = state if state is not None else hidden
        if st is None or not isinstance(st, AgentState) or st.h_phys.shape[0] != bsz:
            st = self.init_state(bsz, device=self_obs.device, dtype=self_obs.dtype)

        eff_vis_tokens = visual_tokens
        eff_vis_mask = visual_mask
        next_latched_vis_tokens = st.latched_vis_tokens
        next_latched_vis_valid = st.latched_vis_valid
        next_vis_tick = st.vis_tick

        if (
            self.use_pixel_stem
            and self.pixel_stem is not None
            and vis_obs is not None
            and eff_vis_tokens is None
        ):
            stride = max(1, int(self.visual_refresh_stride))
            cur_tick = (
                st.vis_tick
                if st.vis_tick is not None
                else torch.zeros((bsz,), device=self_obs.device, dtype=torch.long)
            )
            if stride <= 1:
                eff_vis_tokens = self.pixel_stem(vis_obs)
                next_latched_vis_tokens = eff_vis_tokens.detach()
                next_latched_vis_valid = torch.ones((bsz,), device=self_obs.device, dtype=torch.bool)
                next_vis_tick = (cur_tick + 1).detach()
            else:
                slots = resolve_vis_agent_slots(
                    bsz,
                    stride,
                    self_obs.device,
                    agent_slots=vis_agent_slots,
                    team_size=team_size,
                )
                refresh_mask = (cur_tick % stride) == slots
                prev_tok = (
                    st.latched_vis_tokens
                    if st.latched_vis_tokens is not None
                    else self_obs.new_zeros((bsz, self.pixel_stem.num_tokens, self.d_model))
                )
                prev_valid = (
                    st.latched_vis_valid
                    if st.latched_vis_valid is not None
                    else torch.zeros((bsz,), device=self_obs.device, dtype=torch.bool)
                )
                if bool(refresh_mask.any()):
                    ref_idx = torch.nonzero(refresh_mask, as_tuple=False).squeeze(-1)
                    fresh_tok = self.pixel_stem(vis_obs.index_select(0, ref_idx))
                    latched_tok = prev_tok.to(dtype=fresh_tok.dtype).clone()
                    latched_tok.index_copy_(0, ref_idx, fresh_tok)
                    latched_valid = prev_valid | refresh_mask
                else:
                    latched_tok = prev_tok
                    latched_valid = prev_valid
                eff_vis_tokens = latched_tok
                if eff_vis_mask is None:
                    eff_vis_mask = latched_valid.unsqueeze(-1).expand(bsz, self.pixel_stem.num_tokens)
                next_latched_vis_tokens = latched_tok.detach()
                next_latched_vis_valid = latched_valid.detach()
                next_vis_tick = (cur_tick + 1).detach()

        h_t = self.encode_obs(
            self_obs,
            ray_obs,
            tokens,
            token_mask,
            rule_card,
            voice_film=voice_film,
            nav_obs=nav_obs,
            extra_stems=extra_stems,
            visual_tokens=eff_vis_tokens,
            visual_mask=eff_vis_mask,
            drop_base_stems=drop_base_stems,
            audio_obs=audio_obs,
        )

        r_t = radio_vec
        if (
            r_t is None
            and self.use_vq_radio
            and self.vq_radio is not None
            and radio_prev_emb is not None
            and radio_mask is not None
        ):
            r_t = self.vq_radio.receive(h_t, radio_prev_emb, radio_mask)
        r_t = gate_vq_radio_by_team_comms(r_t, self_obs)

        z_phys, z_team, z_opp, next_state = self.step_context(
            h_t, st, voice_film=voice_film, radio_vec=r_t, clock_ratio=clock_ratio
        )
        next_state.latched_vis_tokens = next_latched_vis_tokens
        next_state.latched_vis_valid = next_latched_vis_valid
        next_state.vis_tick = next_vis_tick

        # Slice 4.2: bounded slow-timescale macro_mingru (fed h_t only)
        z_macro, next_h_macro = self.step_macro_context(h_t, st, clock_ratio=clock_ratio)
        if next_h_macro is not None:
            next_state.h_macro = next_h_macro

        # Multi-Horizon Pyramid: deployed z_forecast bottleneck (FoW-safe latents only)
        fc_out: dict[str, Any] | None = None
        if self.use_horizon_pyramid and self.horizon_pyramid_bottleneck is not None:
            fc_zm = (
                z_macro
                if (self.use_macro_mingru and z_macro is not None)
                else (h_t.new_zeros((bsz, self.macro_dim)) if self.use_macro_mingru else None)
            )
            fc_out = self.horizon_pyramid_bottleneck.forward_fast_cpu(
                h_t, z_opp, z_team, fc_zm, need_summary=False, need_actor_res=True
            )
            if fc_out is None:
                fc_out = self.horizon_pyramid_bottleneck(h_t, z_opp, z_team, fc_zm)

        # Phase R4b: D4-equivariant 8x8x4 spatial grid memory step write
        next_h_spatial_mem: torch.Tensor | None = None
        if self.use_spatial_mem and self.spatial_mem is not None:
            rho_sm = self.clock_ratio if clock_ratio is None else float(clock_ratio)
            prev_sm = (
                st.h_spatial_mem
                if st.h_spatial_mem is not None
                else torch.zeros(
                    (bsz, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM),
                    device=self_obs.device,
                    dtype=torch.float32,
                )
            )
            if (
                self_obs.device.type == "cpu"
                and (not isinstance(env_dims, torch.Tensor) or env_dims.device.type == "cpu")
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
            ):
                sm_mod = self.spatial_mem
                fast_sm = sm_mod.step_write_fast_cpu(
                    h_t, self_obs, prev_sm, clock_ratio=rho_sm, env_dims=env_dims
                )
                if fast_sm is not None:
                    next_h_spatial_mem = fast_sm
                else:
                    g_sz = sm_mod.grid_size
                    d_md = sm_mod.mem_dim
                    so_np = self_obs.numpy() if self_obs.dtype == torch.float32 else self_obs.float().numpy()
                    prev_np = prev_sm.numpy() if prev_sm.dtype == torch.float32 else prev_sm.float().numpy()
                    wn_out = sm_mod.write_net(h_t).float().numpy()
                    d_logit_np = sm_mod.decay_logit.detach().float().numpy()
                    gamma_np = (1.0 / (1.0 + np.exp(-np.clip(d_logit_np, -80.0, 80.0)))).astype(np.float32)
                    if rho_sm != 1.0:
                        gamma_np = np.power(gamma_np, np.float32(rho_sm)).astype(np.float32)
                    dims_np = _normalize_env_dims_np(env_dims, (bsz,))
                    from src.macro import _get_c99_fast_lib
                    _c99_lib = _get_c99_fast_lib()
                    if (
                        dims_np is not None
                        and _c99_lib is not None
                        and hasattr(_c99_lib, "ts_spatial_mem_step_write_cpu_scaled")
                    ):
                        import ctypes
                        prev_c = np.ascontiguousarray(prev_np, dtype=np.float32)
                        wn_c = np.ascontiguousarray(wn_out, dtype=np.float32)
                        g_c = np.ascontiguousarray(gamma_np, dtype=np.float32)
                        so_c = np.ascontiguousarray(so_np, dtype=np.float32)
                        dims_c = np.ascontiguousarray(dims_np, dtype=np.float32)
                        out_sm = np.empty_like(prev_c)
                        _c99_lib.ts_spatial_mem_step_write_cpu_scaled(
                            prev_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            wn_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            int(so_c.shape[1]),
                            int(bsz),
                            int(g_sz),
                            int(d_md),
                            float(rho_sm),
                            out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            dims_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        )
                        next_h_spatial_mem = torch.from_numpy(out_sm)
                    elif (
                        dims_np is None
                        and _c99_lib is not None
                        and hasattr(_c99_lib, "ts_spatial_mem_step_write_cpu")
                    ):
                        import ctypes
                        prev_c = np.ascontiguousarray(prev_np, dtype=np.float32)
                        wn_c = np.ascontiguousarray(wn_out, dtype=np.float32)
                        g_c = np.ascontiguousarray(gamma_np, dtype=np.float32)
                        so_c = np.ascontiguousarray(so_np, dtype=np.float32)
                        out_sm = np.empty_like(prev_c)
                        _c99_lib.ts_spatial_mem_step_write_cpu(
                            prev_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            wn_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            so_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            int(so_c.shape[1]),
                            int(bsz),
                            int(g_sz),
                            int(d_md),
                            float(rho_sm),
                            out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        )
                        next_h_spatial_mem = torch.from_numpy(out_sm)
                    else:
                        g_logit = wn_out[:, :d_md]
                        v_raw = wn_out[:, d_md:]
                        g_t = (1.0 / (1.0 + np.exp(-np.clip(g_logit, -80.0, 80.0)))).astype(np.float32)
                        if rho_sm != 1.0:
                            g_t = (-np.expm1(np.float32(rho_sm) * np.log1p(-np.clip(g_t, 0.0, 1.0 - 1e-7)))).astype(np.float32)
                        v_t = np.tanh(v_raw).astype(np.float32)

                        if dims_np is not None:
                            scale_pg = np.float32(OBS_POS_SCALE * g_sz)
                            ex = np.clip(np.floor((so_np[:, 0] * scale_pg) / dims_np).astype(np.int64), 0, g_sz - 1)
                            ey = np.clip(np.floor((so_np[:, 1] * scale_pg) / dims_np).astype(np.int64), 0, g_sz - 1)
                        else:
                            ex = np.clip(np.floor(so_np[:, 0] * np.float32(g_sz)).astype(np.int64), 0, g_sz - 1)
                            ey = np.clip(np.floor(so_np[:, 1] * np.float32(g_sz)).astype(np.int64), 0, g_sz - 1)
                        c_t = ey * g_sz + ex
                        alive_np = so_np[:, 8] > np.float32(0.5)

                        out_sm = prev_np * gamma_np[None, None, :]
                        b_ar = np.arange(bsz, dtype=np.int64)
                        out_sm[b_ar, c_t, :] = (np.float32(1.0) - g_t) * prev_np[b_ar, c_t, :] + g_t * v_t
                        if not bool(alive_np.all()):
                            out_sm[~alive_np] = np.float32(0.0)
                        next_h_spatial_mem = torch.from_numpy(out_sm)
            else:
                next_h_spatial_mem = self.spatial_mem.step_write(
                    h_t, self_obs, prev_sm, clock_ratio=rho_sm, env_dims=env_dims
                )
            next_state.h_spatial_mem = next_h_spatial_mem

        # Nav loop T9 (#1011 Backlog #4): SO(2)-equivariant 16x16x5 episodic revisit & slip memory
        next_h_revisit_mem: torch.Tensor | None = None
        if self.use_revisit_mem and self.revisit_mem is not None:
            rho_rm = self.clock_ratio if clock_ratio is None else float(clock_ratio)
            prev_rm = (
                st.h_revisit_mem
                if st.h_revisit_mem is not None
                else torch.zeros(
                    (bsz, REVISIT_MEM_CELLS, REVISIT_MEM_DIM),
                    device=self_obs.device,
                    dtype=torch.float32,
                )
            )
            next_h_revisit_mem = self.revisit_mem.step_write(
                self_obs,
                prev_rm,
                prev_act=st.prev_act,
                has_prev=st.has_prev,
                prev_xy=st.prev_xy,
                ego_move_frame=self.ego_move_frame,
                rule_card=rule_card,
                clock_ratio=rho_rm,
                env_dims=env_dims,
            )
            next_state.h_revisit_mem = next_h_revisit_mem
        if self.use_proprio_slip or self.use_revisit_mem:
            next_state.prev_xy = (self_obs[..., :2].float() * float(OBS_POS_SCALE)).detach()

        # Nav loop T33 (#1011): persistent monotone max_t(slam_clr) envelope for GridPropPlanner
        next_h_gp_clr: torch.Tensor | None = None
        if self.use_grid_prop and self.use_slam_obs:
            prev_gp_clr = (
                st.h_gp_clr
                if st.h_gp_clr is not None
                else torch.zeros(
                    (bsz, GRID_PROP_GRID * GRID_PROP_GRID),
                    device=self_obs.device,
                    dtype=torch.float32,
                )
            )
            if slam_obs is not None:
                next_h_gp_clr = update_gp_ever_clr(prev_gp_clr, slam_obs, self_obs)
            else:
                next_h_gp_clr = prev_gp_clr * (self_obs[..., 8] > 0.5).to(dtype=prev_gp_clr.dtype).unsqueeze(-1)
            next_state.h_gp_clr = next_h_gp_clr

        # Slice 4.3b: 1 Hz 4-bit Macro VQ-Radio receive & transmit
        mr_t = macro_radio_vec
        if (
            mr_t is None
            and self.use_macro_radio
            and self.macro_radio is not None
            and macro_radio_prev_emb is not None
            and macro_radio_prev_code is not None
            and macro_radio_mask is not None
        ):
            mr_t = self.macro_radio.receive(macro_radio_prev_emb, macro_radio_prev_code, macro_radio_mask)

        # Slice 4.3a: captain-correlated SMDP Macro Manager on team-visible triggers
        active_opt: torch.Tensor | None = macro_option
        macro_logp: torch.Tensor | None = None
        macro_triggered: torch.Tensor | None = None
        macro_switched: torch.Tensor | None = None
        macro_is_rand: torch.Tensor | None = None
        macro_cap_feat: torch.Tensor | None = None
        cf_cap_in: torch.Tensor | None = None
        cf_cap_out: dict[str, torch.Tensor] | None = None
        if self.use_macro_manager and self.macro_manager is not None:
            ts = int(team_size) if (team_size is not None and int(team_size) > 0 and bsz % int(team_size) == 0) else bsz
            e_sz = max(1, bsz // max(ts, 1))
            _fast_macro_held = False
            if (
                active_opt is None
                and e_sz == 1
                and self_obs.device.type == "cpu"
                and self_obs.dtype == torch.float32
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and st.macro_option is not None
                and st.macro_timer is not None
                and st.macro_prev_armed is not None
                and st.macro_prev_alive is not None
            ):
                so_np = self_obs.detach().numpy()
                cur_alive = int((so_np[:, 8] > 0.5).sum())
                if cur_alive > 0:
                    cur_armed = (1 if (so_np[:, 23] > 0.5).any() else 0) + (
                        2 if (so_np[:, 24] > 0.5).any() else 0
                    )
                    hp = bool(st.has_prev[0].item())
                    pt = int(st.macro_timer[0].item())
                    pa = int(st.macro_prev_armed[0].item())
                    pal = int(st.macro_prev_alive[0].item())
                    if hp and pt < MACRO_DECISION_INTERVAL and cur_armed == pa and cur_alive >= pal:
                        active_opt = st.macro_option
                        macro_triggered = torch.zeros((1,), dtype=torch.bool)
                        next_state.macro_option = st.macro_option
                        next_state.macro_timer = st.macro_timer + 1
                        next_state.macro_prev_armed = st.macro_prev_armed
                        next_state.macro_prev_alive = (
                            st.macro_prev_alive
                            if cur_alive == pal
                            else torch.full((bsz,), cur_alive, dtype=torch.long)
                        )
                        _fast_macro_held = True
            if not _fast_macro_held:
                so_team = self_obs.view(e_sz, ts, -1)
                alive_team = so_team[..., 8] > 0.5
                armed_a_env = (so_team[..., 23] > 0.5).any(dim=1)
                armed_b_env = (so_team[..., 24] > 0.5).any(dim=1)
                cur_armed_env = armed_a_env.long() + armed_b_env.long() * 2
                cur_alive_env = alive_team.sum(dim=1).long()
                has_prev_env = st.has_prev.view(e_sz, ts)[:, 0]
                prev_opt_env = (
                    st.macro_option.view(e_sz, ts)[:, 0]
                    if st.macro_option is not None
                    else torch.zeros((e_sz,), dtype=torch.long, device=self_obs.device)
                )
                prev_timer_env = (
                    st.macro_timer.view(e_sz, ts)[:, 0]
                    if st.macro_timer is not None
                    else torch.zeros((e_sz,), dtype=torch.long, device=self_obs.device)
                )
                prev_armed_env = (
                    st.macro_prev_armed.view(e_sz, ts)[:, 0]
                    if st.macro_prev_armed is not None
                    else torch.zeros((e_sz,), dtype=torch.long, device=self_obs.device)
                )
                prev_alive_env = (
                    st.macro_prev_alive.view(e_sz, ts)[:, 0]
                    if st.macro_prev_alive is not None
                    else cur_alive_env
                )

                if active_opt is None:
                    any_alive_env = cur_alive_env > 0
                    trig_env = (
                        compute_macro_triggers(
                            has_prev_env,
                            prev_timer_env,
                            prev_armed_env,
                            cur_armed_env,
                            prev_alive_env,
                            cur_alive_env,
                            interval=MACRO_DECISION_INTERVAL,
                        )
                        & any_alive_env
                    )
                    macro_triggered = trig_env
                    use_cpu_eager_skip = (self_obs.device.type == "cpu") and (not torch.compiler.is_compiling())
                    if (not use_cpu_eager_skip) or bool(trig_env.any()):
                        mgr_parts = [h_t]
                        if self.use_macro_mingru:
                            mgr_parts.append(
                                z_macro if z_macro is not None else h_t.new_zeros((bsz, self.macro_dim))
                            )
                        if self.use_macro_radio:
                            mgr_parts.append(
                                mr_t if mr_t is not None else h_t.new_zeros((bsz, MACRO_RADIO_DIM))
                            )
                        mgr_feat = torch.cat(mgr_parts, dim=-1).view(e_sz, ts, -1)
                        is_red_env = (so_team[..., 9] > 0.5).any(dim=1)
                        cf_logit_bias: torch.Tensor | None = None
                        if self.use_macro_counterfactual and self.macro_cf_planner is not None:
                            cf_parts = [h_t, z_opp, z_team]
                            if self.use_macro_mingru:
                                cf_parts.append(
                                    z_macro if z_macro is not None else h_t.new_zeros((bsz, self.macro_dim))
                                )
                            if self.use_horizon_pyramid:
                                cf_parts.append(
                                    fc_out["z_lat"] if fc_out is not None else h_t.new_zeros((bsz, self.pyramid_dim))
                                )
                            cf_full = torch.cat(cf_parts, dim=-1).view(e_sz, ts, -1)
                            slot_ids_cf = torch.arange(ts, device=h_t.device, dtype=torch.long).unsqueeze(0).expand(e_sz, ts)
                            masked_cf = torch.where(alive_team, slot_ids_cf, torch.full_like(slot_ids_cf, ts))
                            cap_slot_cf = masked_cf.argmin(dim=1).clamp(0, max(ts - 1, 0))
                            b_cf = torch.arange(e_sz, device=h_t.device, dtype=torch.long)
                            cf_cap_in = cf_full[b_cf, cap_slot_cf]
                            if use_cpu_eager_skip:
                                trig_idx_cf = torch.nonzero(trig_env, as_tuple=False).squeeze(-1)
                                cf_sub = self.macro_cf_planner(cf_cap_in[trig_idx_cf], is_red_env[trig_idx_cf])
                                cf_logit_bias = cf_cap_in.new_zeros((e_sz, MACRO_NUM_OPTIONS))
                                if cf_sub["macro_logit_bias"] is not None:
                                    cf_logit_bias[trig_idx_cf] = cf_sub["macro_logit_bias"].to(dtype=cf_logit_bias.dtype)
                                cf_cap_out = {
                                    "cf_q_probs": cf_cap_in.new_zeros((e_sz, MACRO_NUM_OPTIONS, self.cf_q_bins)),
                                    "cf_q_expected": cf_cap_in.new_zeros((e_sz, MACRO_NUM_OPTIONS)),
                                    "cf_q_entropy": cf_cap_in.new_zeros((e_sz, MACRO_NUM_OPTIONS)),
                                    "cf_win_probs": cf_cap_in.new_zeros((e_sz, MACRO_NUM_OPTIONS)),
                                    "cf_opp_intent_probs": cf_cap_in.new_zeros((e_sz, self.macro_cf_planner.num_opp_intents)),
                                }
                                cf_cap_out["cf_q_probs"][trig_idx_cf] = cf_sub["q_probs"].to(dtype=cf_cap_in.dtype)
                                cf_cap_out["cf_q_expected"][trig_idx_cf] = cf_sub["q_expected"].to(dtype=cf_cap_in.dtype)
                                cf_cap_out["cf_q_entropy"][trig_idx_cf] = cf_sub["q_entropy"].to(dtype=cf_cap_in.dtype)
                                cf_cap_out["cf_win_probs"][trig_idx_cf] = cf_sub["win_probs"].to(dtype=cf_cap_in.dtype)
                                cf_cap_out["cf_opp_intent_probs"][trig_idx_cf] = cf_sub["opp_intent_probs"].to(dtype=cf_cap_in.dtype)
                            else:
                                cf_sub = self.macro_cf_planner(cf_cap_in, is_red_env)
                                cf_logit_bias = cf_sub["macro_logit_bias"]
                                cf_cap_out = {
                                    "cf_q_probs": cf_sub["q_probs"],
                                    "cf_q_expected": cf_sub["q_expected"],
                                    "cf_q_entropy": cf_sub["q_entropy"],
                                    "cf_win_probs": cf_sub["win_probs"],
                                    "cf_opp_intent_probs": cf_sub["opp_intent_probs"],
                                }
                        opt_env, macro_logp, macro_cap_feat, macro_switched = self.macro_manager.select_team_options(
                            mgr_feat,
                            alive_team,
                            is_red_env,
                            trig_env,
                            prev_opt_env,
                            deterministic=deterministic_macro,
                            temperature=macro_temperature,
                            logit_bias=cf_logit_bias,
                        )
                        # Only count a switch after t == 0 (t == 0 is initial selection, not a mid-episode switch)
                        macro_switched = macro_switched & has_prev_env
                        if macro_option_rand_prob > 0.0:
                            # Caller-gated (defaults to 0.0; train.py runs rollouts with agent.eval()).
                            rand_hit = trig_env & (
                                torch.rand(trig_env.shape, device=trig_env.device) < float(macro_option_rand_prob)
                            )
                            rand_opt = torch.randint(
                                0,
                                self.macro_manager.num_options,
                                opt_env.shape,
                                device=opt_env.device,
                                dtype=opt_env.dtype,
                            )
                            opt_env = torch.where(rand_hit, rand_opt, opt_env)
                            macro_switched = (opt_env != prev_opt_env) & trig_env & has_prev_env
                            macro_is_rand = rand_hit
                        active_opt = opt_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz)
                        next_timer_env = torch.where(
                            trig_env,
                            torch.ones_like(prev_timer_env),
                            torch.where(any_alive_env, prev_timer_env + 1, prev_timer_env),
                        )
                        next_armed_env = torch.where(any_alive_env, cur_armed_env, prev_armed_env)
                        next_state.macro_option = active_opt.detach()
                        next_state.macro_timer = next_timer_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                        next_state.macro_prev_armed = next_armed_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                        next_state.macro_prev_alive = cur_alive_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                    else:
                        # Eager CPU fast path (39/40 non-decision ticks): hold latched option with zero manager forward!
                        if macro_option_rand_prob > 0.0:
                            macro_is_rand = torch.zeros_like(trig_env)
                        if (
                            st.macro_option is not None
                            and st.macro_timer is not None
                            and st.macro_prev_armed is not None
                            and st.macro_prev_alive is not None
                            and bool(any_alive_env.all())
                        ):
                            active_opt = st.macro_option
                            next_state.macro_option = st.macro_option
                            next_state.macro_timer = st.macro_timer + 1
                            # Since trig_env is False and any_alive_env is True, cur_armed_env == prev_armed_env
                            next_state.macro_prev_armed = st.macro_prev_armed
                            next_state.macro_prev_alive = (
                                st.macro_prev_alive
                                if bool((cur_alive_env == prev_alive_env).all())
                                else cur_alive_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                            )
                        else:
                            active_opt = (
                                st.macro_option
                                if st.macro_option is not None
                                else prev_opt_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz)
                            )
                            next_timer_env = torch.where(any_alive_env, prev_timer_env + 1, prev_timer_env)
                            next_armed_env = torch.where(any_alive_env, cur_armed_env, prev_armed_env)
                            next_state.macro_option = active_opt.detach()
                            next_state.macro_timer = next_timer_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                            next_state.macro_prev_armed = next_armed_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                            next_state.macro_prev_alive = cur_alive_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                else:
                    any_alive_env = cur_alive_env > 0
                    next_armed_env = torch.where(any_alive_env, cur_armed_env, prev_armed_env)
                    next_state.macro_option = active_opt.long().detach()
                    next_state.macro_timer = (
                        torch.where(any_alive_env, prev_timer_env + 1, prev_timer_env)
                        .unsqueeze(1)
                        .expand(e_sz, ts)
                        .reshape(bsz)
                        .detach()
                    )
                    next_state.macro_prev_armed = next_armed_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()
                    next_state.macro_prev_alive = cur_alive_env.unsqueeze(1).expand(e_sz, ts).reshape(bsz).detach()

        km_res_eff: torch.Tensor | None = None
        if (
            _km_native.LIB is not None
            and not self.__dict__.get("training", True)
            and (self.use_static_map_obs or self.use_match_brief or self.use_dynamic_map_planner)
            and not (self.use_static_map_obs and static_blueprint is None and static_tiles is not None)
        ):
            km_res_eff = _km_native.forward_batched(
                self,
                self_obs,
                static_blueprint=static_blueprint,
                dynamic_map_plan=dynamic_map_plan,
                match_brief=match_brief,
                match_brief_base=match_brief_base,
                tokens=tokens,
                token_mask=token_mask,
                rule_card=rule_card,
                env_dims=env_dims,
                team_size=team_size,
            )

        dyn_plan_eff = dynamic_map_plan
        if (
            km_res_eff is None
            and self.use_dynamic_map_planner
            and self.dynamic_map_planner is not None
            and dyn_plan_eff is None
        ):
            bp_for_plan = static_blueprint
            if (
                bp_for_plan is None
                and self.static_map_encoder is not None
                and static_tiles is not None
                and self_obs.shape[-1] > 9
            ):
                bp_for_plan = self.static_map_encoder.encode_tiles(
                    static_tiles, self_obs[..., 9], env_dims=env_dims
                )
            if bp_for_plan is not None:
                dyn_plan_eff = self.compute_dynamic_map_plan(
                    bp_for_plan,
                    self_obs,
                    tokens,
                    token_mask,
                    rule_card=rule_card,
                    env_dims=env_dims,
                    team_size=team_size,
                )

        callout_logits: torch.Tensor | None = None
        actor_feat_ret: torch.Tensor | None = None
        nav_canon_ret: torch.Tensor | None = None
        need_actor_feat = _return_actor_feat or (self.use_reload_head and self.reload_head is not None)
        if self.use_callout_head and self.callout_head is not None:
            al_res = self.actor_logits(
                h_t,
                z_phys,
                z_team,
                z_opp,
                voice_film=voice_film,
                self_obs=self_obs,
                rule_card=rule_card,
                nav_obs=nav_obs,
                stance_mask=stance_mask,
                raw_stance_logits=raw_stance_logits,
                move_mask=move_mask,
                raw_move_logits=raw_move_logits,
                z_macro=z_macro,
                macro_option=active_opt,
                macro_radio_vec=mr_t,
                slam_obs=slam_obs,
                spatial_mem=next_h_spatial_mem,
                revisit_mem=next_h_revisit_mem,
                gp_ever_clr=(next_h_gp_clr if slam_obs is not None else None),
                prev_act=(
                    st.prev_act * st.has_prev.to(st.prev_act.dtype).unsqueeze(-1)
                    if (self.use_dir_move_head or self.use_proprio_slip)
                    else None
                ),
                ammo_cqb=ammo_cqb,
                callout_mask=callout_mask,
                raw_callout_logits=raw_callout_logits,
                return_callout=True,
                env_dims=env_dims,
                forecast_summary=(fc_out.get("summary") if fc_out is not None else None),
                forecast_residual=(fc_out.get("actor_residual") if fc_out is not None else None),
                prev_xy=(st.prev_xy if self.use_proprio_slip else None),
                static_blueprint=static_blueprint,
                static_tiles=static_tiles,
                match_brief_base=match_brief_base,
                match_brief=match_brief,
                dynamic_map_plan=dyn_plan_eff,
                aim_action=aim_action,
                _km_residual=km_res_eff,
                _return_actor_feat=need_actor_feat,
                _skip_move_logits=_skip_move_logits,
            )
            if need_actor_feat:
                move_logits, aim_logits, stance_logits, callout_logits, actor_feat_ret, nav_canon_ret = al_res
            else:
                move_logits, aim_logits, stance_logits, callout_logits = al_res
        else:
            al_res = self.actor_logits(
                h_t,
                z_phys,
                z_team,
                z_opp,
                voice_film=voice_film,
                self_obs=self_obs,
                rule_card=rule_card,
                nav_obs=nav_obs,
                stance_mask=stance_mask,
                raw_stance_logits=raw_stance_logits,
                move_mask=move_mask,
                raw_move_logits=raw_move_logits,
                z_macro=z_macro,
                macro_option=active_opt,
                macro_radio_vec=mr_t,
                slam_obs=slam_obs,
                spatial_mem=next_h_spatial_mem,
                revisit_mem=next_h_revisit_mem,
                gp_ever_clr=(next_h_gp_clr if slam_obs is not None else None),
                prev_act=(
                    st.prev_act * st.has_prev.to(st.prev_act.dtype).unsqueeze(-1)
                    if (self.use_dir_move_head or self.use_proprio_slip)
                    else None
                ),
                ammo_cqb=ammo_cqb,
                env_dims=env_dims,
                forecast_summary=(fc_out.get("summary") if fc_out is not None else None),
                forecast_residual=(fc_out.get("actor_residual") if fc_out is not None else None),
                prev_xy=(st.prev_xy if self.use_proprio_slip else None),
                static_blueprint=static_blueprint,
                static_tiles=static_tiles,
                match_brief_base=match_brief_base,
                match_brief=match_brief,
                dynamic_map_plan=dyn_plan_eff,
                aim_action=aim_action,
                _km_residual=km_res_eff,
                _return_actor_feat=need_actor_feat,
                _skip_move_logits=_skip_move_logits,
            )
            if need_actor_feat:
                move_logits, aim_logits, stance_logits, actor_feat_ret, nav_canon_ret = al_res
            else:
                move_logits, aim_logits, stance_logits = al_res

        reload_logits: torch.Tensor | None = None
        if self.use_reload_head and self.reload_head is not None and actor_feat_ret is not None:
            reload_logits = self.reload_head(actor_feat_ret)
            if reload_mask is not None and not raw_reload_logits:
                reload_logits = apply_reload_mask(reload_logits, reload_mask)

        out: dict[str, Any] = {
            "h_t": h_t,
            "z_phys": z_phys,
            "z_team": z_team,
            "z_opp": z_opp,
            "move_logits": move_logits,
            "aim_logits": aim_logits,
            "stance_logits": stance_logits,
            "act_logits": stance_logits,
            "state": next_state,
            "hidden": next_state,
        }
        if reload_logits is not None:
            out["reload_logits"] = reload_logits
        if _return_actor_feat:
            out["_actor_feat"] = actor_feat_ret
            out["_nav_canon_act"] = nav_canon_ret
        if callout_logits is not None:
            out["callout_logits"] = callout_logits
        if next_h_spatial_mem is not None:
            out["spatial_mem"] = next_h_spatial_mem
        if z_macro is not None:
            out["z_macro"] = z_macro
        if fc_out is not None:
            out["z_forecast"] = fc_out["z_lat"]
            out["forecast_entropies"] = fc_out["entropies"]
        if cf_cap_in is not None:
            out["cf_in"] = cf_cap_in
        if cf_cap_out is not None:
            out.update(cf_cap_out)
        if active_opt is not None:
            out["macro_option"] = active_opt
        if macro_logp is not None:
            out["macro_log_prob"] = macro_logp
        if macro_triggered is not None:
            out["macro_triggered"] = macro_triggered
        if macro_switched is not None:
            out["macro_switched"] = macro_switched
        if macro_is_rand is not None:
            out["macro_is_rand"] = macro_is_rand
        if macro_cap_feat is not None:
            out["macro_feat"] = macro_cap_feat
        if self.use_macro_radio and self.macro_radio is not None:
            if not skip_macro_radio_tx:
                mr_tx_in = (
                    torch.cat([h_t, z_macro], dim=-1)
                    if (self.use_macro_mingru and z_macro is not None)
                    else (torch.cat([h_t, h_t.new_zeros((bsz, self.macro_dim))], dim=-1) if self.use_macro_mingru else h_t)
                )
                mr_tx = self.macro_radio.transmit(mr_tx_in)
                out["macro_radio_code_ids"] = mr_tx["code_ids"]
                out["macro_radio_z_q"] = mr_tx["z_q"]
                out["macro_radio_z_e"] = mr_tx["z_e"]
                out["macro_radio_z_q_hard"] = mr_tx["z_q_hard"]
            if mr_t is not None:
                out["macro_radio_vec"] = mr_t
        if self.use_vq_radio and self.vq_radio is not None:
            tx_out = self.vq_radio.transmit(h_t, z_team)
            out["radio_code_ids"] = tx_out["code_ids"]
            out["radio_z_q"] = tx_out["z_q"]
            out["radio_z_e"] = tx_out["z_e"]
            out["radio_dists_sq"] = tx_out["dists_sq"]
            if r_t is not None:
                out["radio_vec"] = r_t
        if return_beliefs:
            out["belief_ghosts"] = self.jepa.predict_belief_ghosts(z_opp, h_t)
        return out

    @torch.no_grad()
    def act(
        self,
        self_obs: torch.Tensor,
        ray_obs: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        rule_card: torch.Tensor,
        state: AgentState | None = None,
        hidden: AgentState | None = None,
        deterministic: bool = False,
        return_beliefs: bool = False,
        voice_film: VoiceFiLMParams | None = None,
        radio_prev_emb: torch.Tensor | None = None,
        radio_mask: torch.Tensor | None = None,
        radio_vec: torch.Tensor | None = None,
        nav_obs: torch.Tensor | None = None,
        temperature: float = 1.0,
        macro_option_rand_prob: float = 0.0,
        macro_option: torch.Tensor | None = None,
        macro_radio_vec: torch.Tensor | None = None,
        macro_radio_prev_emb: torch.Tensor | None = None,
        macro_radio_prev_code: torch.Tensor | None = None,
        macro_radio_mask: torch.Tensor | None = None,
        team_size: int | None = None,
        skip_macro_radio_tx: bool = False,
        extra_stems: Mapping[str, torch.Tensor] | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        drop_base_stems: Sequence[str] | Mapping[str, torch.Tensor] | None = None,
        clock_ratio: float | None = None,
        audio_obs: torch.Tensor | None = None,
        vis_obs: torch.Tensor | None = None,
        vis_agent_slots: torch.Tensor | None = None,
        return_log_prob: bool = True,
        slam_obs: torch.Tensor | None = None,
        ammo_cqb: bool | None = None,
        callout_mask: torch.Tensor | None = None,
        reload_mask: torch.Tensor | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        static_blueprint: torch.Tensor | None = None,
        static_tiles: torch.Tensor | None = None,
        match_brief_base: torch.Tensor | None = None,
        match_brief: torch.Tensor | None = None,
        dynamic_map_plan: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Fast inference step returning sampled/greedy factored actions, log_prob, and updated state."""
        if self.use_stance_mask:
            if self.num_stance_acts == NUM_STANCE_ACTS and ammo_cqb is None:
                sm = compute_stance_mask(self_obs, rule_card)
            else:
                sm = compute_stance_mask(
                    self_obs,
                    rule_card,
                    num_stance_acts=self.num_stance_acts,
                    ammo_cqb=ammo_cqb,
                    dynamic_movement=self.env_dynamic_movement,
                )
        else:
            sm = None
        mm = (
            compute_move_mask(nav_obs, rule_card)
            if (self.use_move_mask and self.ego_move_frame and nav_obs is not None)
            else None
        )
        use_acm_step = bool(
            self.use_aim_comp_move
            and self.aim_comp_move_proj is not None
            and self.ego_move_frame
            and nav_obs is not None
        )
        st_in_acm = state if state is not None else hidden
        prev_act_acm = (
            st_in_acm.prev_act * st_in_acm.has_prev.to(st_in_acm.prev_act.dtype).unsqueeze(-1)
            if (
                use_acm_step
                and st_in_acm is not None
                and isinstance(st_in_acm, AgentState)
                and st_in_acm.h_phys.shape[0] == self_obs.shape[0]
            )
            else None
        )
        out = self.forward(
            self_obs,
            ray_obs,
            tokens,
            token_mask,
            rule_card,
            state=state,
            hidden=hidden,
            return_beliefs=return_beliefs,
            voice_film=voice_film,
            radio_prev_emb=radio_prev_emb,
            radio_mask=radio_mask,
            radio_vec=radio_vec,
            nav_obs=nav_obs,
            macro_option=macro_option,
            macro_radio_vec=macro_radio_vec,
            macro_radio_prev_emb=macro_radio_prev_emb,
            macro_radio_prev_code=macro_radio_prev_code,
            macro_radio_mask=macro_radio_mask,
            team_size=team_size,
            deterministic_macro=deterministic,
            macro_temperature=temperature,
            macro_option_rand_prob=macro_option_rand_prob,
            skip_macro_radio_tx=skip_macro_radio_tx,
            extra_stems=extra_stems,
            visual_tokens=visual_tokens,
            visual_mask=visual_mask,
            drop_base_stems=drop_base_stems,
            clock_ratio=clock_ratio,
            audio_obs=audio_obs,
            vis_obs=vis_obs,
            vis_agent_slots=vis_agent_slots,
            stance_mask=sm,
            raw_stance_logits=(temperature != 1.0),
            slam_obs=slam_obs,
            move_mask=mm,
            raw_move_logits=(temperature != 1.0),
            ammo_cqb=ammo_cqb,
            callout_mask=callout_mask,
            raw_callout_logits=True if (self.use_callout_head and self.callout_head is not None) else (temperature != 1.0),
            reload_mask=reload_mask,
            raw_reload_logits=True if (self.use_reload_head and self.reload_head is not None) else (temperature != 1.0),
            env_dims=env_dims,
            static_blueprint=static_blueprint,
            static_tiles=static_tiles,
            match_brief_base=match_brief_base,
            match_brief=match_brief,
            dynamic_map_plan=dynamic_map_plan,
            _return_actor_feat=use_acm_step,
            _skip_move_logits=use_acm_step,
        )
        acm_feat = out.pop("_actor_feat", None)
        acm_nav_canon = out.pop("_nav_canon_act", None)
        m_raw = out["move_logits"]
        a_raw = out["aim_logits"]
        s_raw = out["stance_logits"]
        m_logits_f = m_raw if m_raw.dtype == torch.float32 else m_raw.float()
        a_logits_f = a_raw if a_raw.dtype == torch.float32 else a_raw.float()
        s_logits_f = s_raw if s_raw.dtype == torch.float32 else s_raw.float()
        c_raw = out.get("callout_logits")
        c_logits_f: torch.Tensor | None = None
        cm: torch.Tensor | None = None
        if c_raw is not None:
            c_logits_f = c_raw if c_raw.dtype == torch.float32 else c_raw.float()
            cm = _resolve_callout_mask(c_logits_f, callout_mask, self_obs)
        r_raw = out.get("reload_logits")
        r_logits_f: torch.Tensor | None = None
        rm_b: torch.Tensor | None = None
        if r_raw is not None:
            r_logits_f = r_raw if r_raw.dtype == torch.float32 else r_raw.float()
            rm_b = (
                reload_mask.to(device=r_logits_f.device, dtype=torch.bool).reshape(r_logits_f.shape[:-1])
                if reload_mask is not None
                else None
            )
        if temperature != 1.0:
            inv_t = 1.0 / max(float(temperature), 1e-3)
            m_logits_f = m_logits_f * inv_t
            a_logits_f = a_logits_f * inv_t
            s_logits_f = s_logits_f * inv_t
            if mm is not None:
                m_logits_f = apply_move_mask(m_logits_f, mm)
                out["move_logits"] = apply_move_mask(out["move_logits"], mm)
            if sm is not None:
                s_logits_f = apply_stance_mask(s_logits_f, sm)
                masked_raw_s = apply_stance_mask(out["stance_logits"], sm)
                out["stance_logits"] = masked_raw_s
                out["act_logits"] = masked_raw_s
            if c_logits_f is not None and cm is not None:
                c_logits_f = _apply_resolved_callout_mask(c_logits_f * inv_t, cm)
                out["callout_logits"] = _apply_resolved_callout_mask(out["callout_logits"], cm)
            if r_logits_f is not None:
                r_logits_f = r_logits_f * inv_t
                if rm_b is not None:
                    r_logits_f = apply_reload_mask(r_logits_f, rm_b)
                    out["reload_logits"] = apply_reload_mask(out["reload_logits"], rm_b)
        else:
            if c_raw is not None and cm is not None:
                out["callout_logits"] = _apply_resolved_callout_mask(c_raw, cm)
            if r_raw is not None and r_logits_f is not None and rm_b is not None:
                r_logits_f = apply_reload_mask(r_logits_f, rm_b)
                out["reload_logits"] = apply_reload_mask(r_raw, rm_b)

        callout: torch.Tensor | None = None
        reload_act: torch.Tensor | None = None
        if deterministic:
            aim = a_logits_f.argmax(dim=-1)
            if use_acm_step and acm_feat is not None:
                _acm_opt_emb: torch.Tensor | None = None
                if self.use_macro_move_film and self.macro_manager is not None and out.get("macro_option") is not None:
                    _is_r_acm = self_obs[..., 9] > 0.5 if self_obs is not None else torch.zeros(acm_feat.shape[:-1], dtype=torch.bool, device=acm_feat.device)
                    _acm_opt_emb = self.macro_manager.embed_option(out["macro_option"], _is_r_acm).to(dtype=acm_feat.dtype)
                m_cond_raw = self._compute_move_logits(
                    acm_feat,
                    nav_obs=nav_obs,
                    nav_canon_act=acm_nav_canon,
                    self_obs=self_obs,
                    prev_act=prev_act_acm,
                    move_mask=mm,
                    rule_card=rule_card,
                    raw_move_logits=(temperature != 1.0),
                    aim_action=aim,
                    macro_option_emb=_acm_opt_emb,
                )
                m_logits_f = m_cond_raw if m_cond_raw.dtype == torch.float32 else m_cond_raw.float()
                if temperature != 1.0:
                    inv_t_m = 1.0 / max(float(temperature), 1e-3)
                    m_logits_f = m_logits_f * inv_t_m
                    if mm is not None:
                        m_logits_f = apply_move_mask(m_logits_f, mm)
                        m_cond_raw = apply_move_mask(m_cond_raw, mm)
                out["move_logits"] = m_cond_raw
            m_det = m_logits_f.masked_fill(~mm.bool(), float("-inf")) if mm is not None else m_logits_f
            move = m_det.argmax(dim=-1)
            stance = s_logits_f.argmax(dim=-1)
            if c_logits_f is not None:
                c_det = c_logits_f.masked_fill(~cm.bool(), float("-inf")) if cm is not None else c_logits_f
                callout = c_det.argmax(dim=-1)
            if r_logits_f is not None:
                if rm_b is not None:
                    r_det = r_logits_f.clone()
                    r_det[..., 2] = torch.where(rm_b, r_det[..., 2], r_det.new_full((), float("-inf")))
                    reload_act = r_det.argmax(dim=-1)
                else:
                    reload_act = r_logits_f.argmax(dim=-1)
        else:
            # Fused fp32 Gumbel-Max sampling (exact Categorical without Distribution overhead).
            if use_acm_step and acm_feat is not None:
                q_a = torch.empty_like(a_logits_f).exponential_()
                aim = (a_logits_f - q_a.clamp_min(1e-30).log()).argmax(dim=-1)
                _acm_opt_emb_s: torch.Tensor | None = None
                if self.use_macro_move_film and self.macro_manager is not None and out.get("macro_option") is not None:
                    _is_r_acm_s = self_obs[..., 9] > 0.5 if self_obs is not None else torch.zeros(acm_feat.shape[:-1], dtype=torch.bool, device=acm_feat.device)
                    _acm_opt_emb_s = self.macro_manager.embed_option(out["macro_option"], _is_r_acm_s).to(dtype=acm_feat.dtype)
                m_cond_raw = self._compute_move_logits(
                    acm_feat,
                    nav_obs=nav_obs,
                    nav_canon_act=acm_nav_canon,
                    self_obs=self_obs,
                    prev_act=prev_act_acm,
                    move_mask=mm,
                    rule_card=rule_card,
                    raw_move_logits=(temperature != 1.0),
                    aim_action=aim,
                    macro_option_emb=_acm_opt_emb_s,
                )
                m_logits_f = m_cond_raw if m_cond_raw.dtype == torch.float32 else m_cond_raw.float()
                if temperature != 1.0:
                    inv_t_m = 1.0 / max(float(temperature), 1e-3)
                    m_logits_f = m_logits_f * inv_t_m
                    if mm is not None:
                        m_logits_f = apply_move_mask(m_logits_f, mm)
                        m_cond_raw = apply_move_mask(m_cond_raw, mm)
                out["move_logits"] = m_cond_raw
                q_m = torch.empty_like(m_logits_f).exponential_()
                m_gumbel = apply_move_mask(m_logits_f - q_m.clamp_min(1e-30).log(), mm)
                move = m_gumbel.argmax(dim=-1)
            else:
                q_m = torch.empty_like(m_logits_f).exponential_()
                m_gumbel = apply_move_mask(m_logits_f - q_m.clamp_min(1e-30).log(), mm)
                move = m_gumbel.argmax(dim=-1)
                q_a = torch.empty_like(a_logits_f).exponential_()
                aim = (a_logits_f - q_a.clamp_min(1e-30).log()).argmax(dim=-1)
            q_s = torch.empty_like(s_logits_f).exponential_()
            s_gumbel = s_logits_f - q_s.clamp_min(1e-30).log()
            if sm is not None:
                s_gumbel = apply_stance_mask(s_gumbel, sm)
            stance = s_gumbel.argmax(dim=-1)
            if c_logits_f is not None:
                q_c = torch.empty_like(c_logits_f).exponential_()
                c_gumbel = apply_callout_mask(c_logits_f - q_c.clamp_min(1e-30).log(), cm)
                callout = c_gumbel.argmax(dim=-1)
            if r_logits_f is not None:
                q_r = torch.empty_like(r_logits_f).exponential_()
                r_gumbel = r_logits_f - q_r.clamp_min(1e-30).log()
                if rm_b is not None:
                    r_gumbel[..., 2] = torch.where(rm_b, r_gumbel[..., 2], r_gumbel.new_full((), float("-inf")))
                reload_act = r_gumbel.argmax(dim=-1)

        if return_log_prob:
            lp_m = F.log_softmax(m_logits_f, dim=-1)
            lp_a = F.log_softmax(a_logits_f, dim=-1)
            lp_s = F.log_softmax(s_logits_f, dim=-1)
            log_prob = (
                lp_m.gather(-1, move.unsqueeze(-1)).squeeze(-1)
                + lp_a.gather(-1, aim.unsqueeze(-1)).squeeze(-1)
                + lp_s.gather(-1, stance.unsqueeze(-1)).squeeze(-1)
            )
            if c_logits_f is not None and callout is not None and cm is not None:
                lp_c, _ = self.callout_log_prob_and_entropy(c_logits_f, callout, callout_mask=cm)
                log_prob = log_prob + lp_c
            if r_logits_f is not None and reload_act is not None:
                lp_r, _ = self.reload_log_prob_and_entropy(r_logits_f, reload_act, reload_mask=rm_b)
                log_prob = log_prob + lp_r
        else:
            log_prob = torch.zeros((self_obs.shape[0],), device=self_obs.device, dtype=torch.float32)

        # Record taken action into next_state.prev_act via a single scatter (or lean CPU NumPy fill).
        bsz_a = self_obs.shape[0]
        if (
            self_obs.device.type == "cpu"
            and self_obs.dtype == torch.float32
            and not torch.compiler.is_compiling()
        ):
            m_np = move.numpy()
            a_np = aim.numpy()
            s_np = stance.numpy()
            pa_np = np.zeros((bsz_a, ACTION_OH_DIM), dtype=np.float32)
            ar_np = np.arange(bsz_a, dtype=np.int64)
            pa_np[ar_np, m_np] = 1.0
            if self.num_aim_deltas == NUM_AIM_DELTAS:
                pa_np[ar_np, a_np + NUM_MOVE_DIRS] = 1.0
            else:
                pa_np[:, NUM_MOVE_DIRS : NUM_MOVE_DIRS + NUM_AIM_DELTAS] = _AIM_BARY_NP[
                    np.clip(a_np, 0, NUM_AIM_DELTAS_FINE - 1)
                ]
            s_off = NUM_MOVE_DIRS + NUM_AIM_DELTAS
            if self.num_stance_acts == NUM_STANCE_ACTS:
                pa_np[ar_np, s_np + s_off] = 1.0
            else:
                pa_np[:, s_off : s_off + NUM_STANCE_ACTS] = _STANCE_OH_NP[
                    np.clip(s_np, 0, NUM_STANCE_ACTS_HE - 1)
                ]
            prev_act = torch.from_numpy(pa_np)
            sim_move = (
                torch.from_numpy(np.where(m_np > 0, m_np | MOVE_EGO_FLAG, m_np))
                if self.ego_move_frame
                else move
            )
        else:
            prev_act = self_obs.new_zeros((bsz_a, ACTION_OH_DIM))
            m_l = move if move.dtype == torch.long else move.long()
            a_l = aim if aim.dtype == torch.long else aim.long()
            s_l = stance if stance.dtype == torch.long else stance.long()
            # RFC #188 / #1561: EVADE (7) -> SPRINT (1), HE (8) -> UTILITY (3), matching _STANCE_OH_NP.
            s_l = torch.where(s_l == NUM_STANCE_ACTS_DYN - 1, torch.ones_like(s_l), s_l)
            s_l = torch.where(s_l == ACT_HE, torch.full_like(s_l, 3), s_l)
            s_off = NUM_MOVE_DIRS + NUM_AIM_DELTAS
            s_idx = s_l.clamp(0, NUM_STANCE_ACTS - 1) + s_off
            if self.num_aim_deltas == NUM_AIM_DELTAS:
                act_idx = torch.stack(
                    [
                        m_l,
                        a_l + NUM_MOVE_DIRS,
                        s_idx,
                    ],
                    dim=1,
                )
                if self.num_stance_acts == NUM_STANCE_ACTS:
                    prev_act.scatter_(1, act_idx, 1.0)
                else:
                    s_val = ((s_l >= 0) & (s_l < NUM_STANCE_ACTS)).to(prev_act.dtype)
                    ones_col = torch.ones_like(s_val)
                    act_val = torch.stack([ones_col, ones_col, s_val], dim=1)
                    prev_act.scatter_(1, act_idx, act_val)
            else:
                ms_idx = torch.stack(
                    [
                        m_l,
                        s_idx,
                    ],
                    dim=1,
                )
                if self.num_stance_acts == NUM_STANCE_ACTS:
                    prev_act.scatter_(1, ms_idx, 1.0)
                else:
                    s_val = ((s_l >= 0) & (s_l < NUM_STANCE_ACTS)).to(prev_act.dtype)
                    ms_val = torch.stack([torch.ones_like(s_val), s_val], dim=1)
                    prev_act.scatter_(1, ms_idx, ms_val)
                prev_act[:, NUM_MOVE_DIRS : NUM_MOVE_DIRS + NUM_AIM_DELTAS] = F.embedding(
                    a_l.clamp(0, NUM_AIM_DELTAS_FINE - 1),
                    _get_aim_bary_table(prev_act.device, prev_act.dtype),
                )
            sim_move = torch.where(move > 0, move | MOVE_EGO_FLAG, move) if self.ego_move_frame else move
        next_prev_xy = (
            (self_obs[..., :2].float() * float(OBS_POS_SCALE)).detach()
            if (self.use_proprio_slip or self.use_revisit_mem)
            else out["state"].prev_xy
        )
        updated_state = dataclass_replace(out["state"], prev_act=prev_act, prev_xy=next_prev_xy)
        out["state"] = updated_state
        out["hidden"] = updated_state
        out["move_dir"] = move
        out["sim_move_dir"] = sim_move
        out["aim_delta"] = aim
        out["stance_act"] = stance
        if callout is not None:
            out["callout_act"] = callout
        if reload_act is not None:
            out["reload_act"] = reload_act
        out["log_prob"] = log_prob
        return out

    @staticmethod
    def reload_log_prob_and_entropy(
        reload_logits: torch.Tensor,
        reload_act: torch.Tensor,
        reload_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact fp32 3-way reload log-probability and entropy, masking illegal bin 2."""
        r_f = reload_logits.float()
        lead = r_f.shape[:-1]
        if reload_mask is not None:
            rm = reload_mask.to(device=r_f.device, dtype=torch.bool).reshape(lead)
            # Zero -inf / finite-fill anywhere in the graph: exact 2-way vs 3-way softmax
            # avoids 0 * (-inf) = NaN gradients at extreme temperatures or huge logit gaps.
            lp_2_all = F.log_softmax(r_f[..., :2], dim=-1)
            p_2_all = lp_2_all.exp()
            ent_2 = (-(p_2_all * lp_2_all).sum(dim=-1)).clamp_min(0.0)
            lp_2 = lp_2_all.gather(-1, reload_act.long().clamp_max(1).unsqueeze(-1)).squeeze(-1)
            lp_3_all = F.log_softmax(r_f, dim=-1)
            p_3_all = lp_3_all.exp()
            ent_3 = (-(p_3_all * lp_3_all).sum(dim=-1)).clamp_min(0.0)
            lp_3 = lp_3_all.gather(-1, reload_act.long().unsqueeze(-1)).squeeze(-1)
            return torch.where(rm, lp_3, lp_2), torch.where(rm, ent_3, ent_2)
        lp_all = F.log_softmax(r_f, dim=-1)
        ent = (-(lp_all.exp() * lp_all).sum(dim=-1)).clamp_min(0.0)
        lp = lp_all.gather(-1, reload_act.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent

    @staticmethod
    def callout_log_prob_and_entropy(
        callout_logits: torch.Tensor,
        callout_act: torch.Tensor,
        callout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact fp32 callout log-probability and entropy, strictly zeroed when only SILENT is valid.

        Per Team Communication RFC v7 §6.6, when comms are off (all-silent mask) both log-prob and
        entropy evaluate to exact ``0.0`` with zero gradient so the head is inert until active.
        """
        c_f = callout_logits.float()
        if callout_mask is not None:
            cm = _resolve_callout_mask(c_f, callout_mask, None)
            c_masked = apply_callout_mask(c_f, cm)
            lp_all = F.log_softmax(c_masked, dim=-1)
            p_all = lp_all.exp()
            ent = (-torch.where(cm, p_all * lp_all, torch.zeros_like(p_all)).sum(dim=-1)).clamp_min(0.0)
            active = cm[..., 1:].any(dim=-1)
            lp = lp_all.gather(-1, callout_act.long().unsqueeze(-1)).squeeze(-1)
            zeros = torch.zeros_like(lp)
            return torch.where(active, lp, zeros), torch.where(active, ent, zeros)
        lp_all = F.log_softmax(c_f, dim=-1)
        ent = (-(lp_all.exp() * lp_all).sum(dim=-1)).clamp_min(0.0)
        lp = lp_all.gather(-1, callout_act.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent

    @staticmethod
    def factored_log_prob_and_head_entropies(
        move_logits: torch.Tensor,
        aim_logits: torch.Tensor,
        stance_logits: torch.Tensor,
        move_dir: torch.Tensor,
        aim_delta: torch.Tensor,
        stance_act: torch.Tensor,
        stance_mask: torch.Tensor | None = None,
        move_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact fp32 factored log-probability and per-head entropies."""
        if move_mask is not None:
            mm = move_mask.bool()
            m_f = apply_move_mask(move_logits.float(), mm)
            lp_m = F.log_softmax(m_f, dim=-1)
            p_m = lp_m.exp()
            ent_m = (-torch.where(mm, p_m * lp_m, torch.zeros_like(p_m)).sum(dim=-1)).clamp_min(0.0)
        else:
            lp_m = F.log_softmax(move_logits.float(), dim=-1)
            ent_m = -(lp_m.exp() * lp_m).sum(dim=-1)
        lp_a = F.log_softmax(aim_logits.float(), dim=-1)
        if stance_mask is not None:
            sm = stance_mask.bool()
            s_f = apply_stance_mask(stance_logits.float(), sm)
            lp_s = F.log_softmax(s_f, dim=-1)
            p_s = lp_s.exp()
            ent_s = (-torch.where(sm, p_s * lp_s, torch.zeros_like(p_s)).sum(dim=-1)).clamp_min(0.0)
        else:
            lp_s = F.log_softmax(stance_logits.float(), dim=-1)
            ent_s = -(lp_s.exp() * lp_s).sum(dim=-1)

        log_prob = (
            lp_m.gather(-1, move_dir.long().unsqueeze(-1)).squeeze(-1)
            + lp_a.gather(-1, aim_delta.long().unsqueeze(-1)).squeeze(-1)
            + lp_s.gather(-1, stance_act.long().unsqueeze(-1)).squeeze(-1)
        )
        ent_a = -(lp_a.exp() * lp_a).sum(dim=-1)
        return log_prob, ent_m, ent_a, ent_s

    @staticmethod
    def factored_log_prob_and_entropy(
        move_logits: torch.Tensor,
        aim_logits: torch.Tensor,
        stance_logits: torch.Tensor,
        move_dir: torch.Tensor,
        aim_delta: torch.Tensor,
        stance_act: torch.Tensor,
        stance_mask: torch.Tensor | None = None,
        move_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact factored log-probability and total entropy across the 3 action heads."""
        lp, ent_m, ent_a, ent_s = TactiSwarmAgent.factored_log_prob_and_head_entropies(
            move_logits,
            aim_logits,
            stance_logits,
            move_dir,
            aim_delta,
            stance_act,
            stance_mask=stance_mask,
            move_mask=move_mask,
        )
        return lp, ent_m + ent_a + ent_s

    def compute_jepa_losses(
        self,
        z_seq: torch.Tensor,
        move_seq: torch.Tensor,
        aim_seq: torch.Tensor,
        stance_seq: torch.Tensor,
        done_seq: torch.Tensor,
        z_phys_seq: torch.Tensor,
        z_opp_seq: torch.Tensor,
        alive_seq: torch.Tensor | None = None,
        ghost_targets: torch.Tensor | None = None,
        ghost_valid: torch.Tensor | None = None,
        horizon: int = 3,
        tc_sigreg: bool = True,
        dyn_weight: float = 1.0,
        sigreg_weight: float = 0.05,
        belief_weight: float = 0.5,
        armed_flip_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Mini-JEPA dynamics + SIGReg/TC-LeWM + Belief Ghost supervision losses.

        Args:
            z_seq: ``(T, B, D)`` sequence of encoded ``h_t`` representations.
            move_seq, aim_seq, stance_seq: ``(T, B)`` discrete actions.
            done_seq: ``(T, B)`` bool True when episode terminates after step ``t``.
            z_phys_seq: ``(T, B, phys_dim)`` physics context sequence.
            z_opp_seq: ``(T, B, opp_dim)`` opponent context sequence.
            alive_seq: optional ``(T, B)`` bool mask of active alive agents.
            ghost_targets: optional ``(T, B, K, 2)`` privileged relative enemy coords in ``[-1, 1]``.
            ghost_valid: optional ``(T, B, K)`` float/bool mask for present ghost targets.
            armed_flip_seq: optional ``(T, B)`` bool True when ``(armed_a, armed_b)`` changes on
                transition ``t -> t+1`` (masks discontinuous plant/K6-discovery jumps out of dynamics
                rollout targets only, leaving SIGReg and Belief Ghost unaffected).
        """
        t_len, bsz, _ = z_seq.shape
        dtype = z_seq.dtype
        if armed_flip_seq is not None and tuple(armed_flip_seq.shape) != (t_len, bsz):
            raise ValueError(
                f"armed_flip_seq shape {tuple(armed_flip_seq.shape)} != {(t_len, bsz)}"
            )

        if alive_seq is None:
            alive_f = torch.ones((t_len, bsz), device=z_seq.device, dtype=dtype)
        else:
            alive_f = alive_seq.to(dtype)

        # 1. SIGReg / TC-LeWM anti-collapse regularization.
        if tc_sigreg:
            loss_sigreg = tc_sigreg_loss(z_seq, valid_mask=alive_seq)
        else:
            z_flat = z_seq.reshape(-1, self.d_model)
            m_flat = alive_seq.reshape(-1) if alive_seq is not None else None
            if z_flat.shape[0] > 2048:
                idx = torch.randperm(z_flat.shape[0], device=z_seq.device)[:2048]
                z_flat = z_flat[idx]
                if m_flat is not None:
                    m_flat = m_flat[idx]
            loss_sigreg = sigreg_loss(z_flat, valid_mask=m_flat)

        # 2. Multi-step FiLM(z_phys)-conditioned JEPA latent dynamics prediction.
        act_oh_seq = encode_factored_action(
            move_seq, aim_seq, stance_seq, dtype=dtype, num_aim_deltas=self.num_aim_deltas
        )  # (T, B, 21)
        h = min(max(horizon, 1), max(t_len - 1, 1))
        loss_dyn = z_seq.new_zeros(())
        cos_sim = z_seq.new_zeros(())

        if t_len >= 2 and not self.jepa.strip_dyn:
            n_starts = max(t_len - h, 1)
            z_pred = z_seq[:n_starts].reshape(-1, self.d_model)
            z_phys_in = z_phys_seq[:n_starts].reshape(-1, self.phys_dim)
            valid = alive_f[:n_starts].clone()

            act_dyn_seq = (
                self.action_encoder(act_oh_seq)
                if (self.use_world_core and self.action_encoder is not None)
                else act_oh_seq
            )
            act_dyn_dim = act_dyn_seq.shape[-1]
            weight_sum = 0.0
            for k in range(h):
                valid = valid * (~done_seq[k : k + n_starts].bool()).to(dtype) * alive_f[k + 1 : k + 1 + n_starts]
                if armed_flip_seq is not None:
                    valid = valid * (~armed_flip_seq[k : k + n_starts].bool()).to(dtype)
                mask = valid.reshape(-1)
                denom = mask.sum().clamp_min(1.0)

                act_k = act_dyn_seq[k : k + n_starts].reshape(-1, act_dyn_dim)
                if self.use_world_core and self.world_core is not None:
                    z_pred = self.world_core.predict_next(z_pred, act_k, z_phys=z_phys_in)
                else:
                    z_pred = self.jepa.predict_next(z_pred, act_k, z_phys=z_phys_in)
                z_tgt = z_seq[k + 1 : k + 1 + n_starts].reshape(-1, self.d_model).detach()

                mse_row = (z_pred - z_tgt).pow(2).mean(dim=-1)
                decay = 0.85**k
                loss_dyn = loss_dyn + decay * (mse_row * mask).sum() / denom
                with torch.no_grad():
                    cos = F.cosine_similarity(z_pred, z_tgt, dim=-1)
                    cos_sim = cos_sim + (cos * mask).sum() / denom
                weight_sum += decay

            loss_dyn = loss_dyn / max(weight_sum, 1e-6)
            cos_sim = cos_sim / max(h, 1)

        # 3. Belief Ghost supervision (privileged hidden enemy coords during training).
        loss_belief = z_seq.new_zeros(())
        if (
            ghost_targets is not None
            and ghost_valid is not None
            and belief_weight > 0.0
            and not self.jepa.strip_ghost
        ):
            raw = self.jepa.predict_belief_ghosts_raw(z_opp_seq, z_seq)  # (T, B, K, 3)
            pred_xy = torch.tanh(raw[..., :2])
            conf_logits = raw[..., 2]

            gv = ghost_valid.to(dtype)  # (T, B, K)
            agent_m = alive_f.unsqueeze(-1)  # (T, B, 1)
            slot_m = agent_m.expand_as(gv)

            bce_all = F.binary_cross_entropy_with_logits(conf_logits, gv, reduction="none")
            loss_conf = (bce_all * slot_m).sum() / slot_m.sum().clamp_min(1.0)

            coord_m = gv * agent_m
            coord_err = F.smooth_l1_loss(pred_xy, ghost_targets.to(dtype), reduction="none").mean(dim=-1)
            loss_coord = (coord_err * coord_m).sum() / coord_m.sum().clamp_min(1.0)
            loss_belief = loss_conf + 2.0 * loss_coord

        total = dyn_weight * loss_dyn + sigreg_weight * loss_sigreg + belief_weight * loss_belief
        return {
            "total": total,
            "dyn": loss_dyn,
            "sigreg": loss_sigreg,
            "belief": loss_belief,
            "cos_sim": cos_sim,
        }

    def compute_spatial_wm_losses(
        self,
        h_seq: torch.Tensor,
        z_phys_seq: torch.Tensor,
        z_opp_seq: torch.Tensor,
        self_obs_seq: torch.Tensor,
        move_seq: torch.Tensor,
        aim_seq: torch.Tensor,
        stance_seq: torch.Tensor,
        done_seq: torch.Tensor,
        alive_seq: torch.Tensor,
        occ_cell_idx: torch.Tensor,
        occ_enemy_mask: torch.Tensor,
        solid_mask: torch.Tensor,
        clear_fov_mask: torch.Tensor,
        afford_blocked_8dir: torch.Tensor,
        in_enemy_los: torch.Tensor,
        see_enemy_k: torch.Tensor,
        see_valid_k: torch.Tensor,
        cell_static_feats: torch.Tensor | None = None,
        *,
        occ_weight: float = 0.35,
        ego_weight: float = 0.30,
        vis_weight: float = 0.25,
        fov_mass_weight: float = 8.0,
        solid_mass_weight: float = 2.5,
        afford_weight: float = 0.75,
        h_grad_scale: float = 0.15,
        ego_move_frame: bool | None = None,
        slam_obs_seq: torch.Tensor | None = None,
        spatial_mem_seq: torch.Tensor | None = None,
        sighting_grid_seq: torch.Tensor | None = None,
        mem_grad_scale: float = 0.75,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        mem_dims: torch.Tensor | np.ndarray | float | int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Phase R2 training-only spatial world-model losses (branchless, torch.compile-safe).

        All reductions run in fp32 with ``.clamp_min(1.0)`` denominators for AMP & empty-mask safety.
        ``h_grad_scale`` bounds auxiliary gradients back into shared PPO backbone ``(h_seq, z_opp_seq)``
        while preserving full ``1.0`` gradients into ``spatial_wm`` and ``phys_mingru`` (``z_phys_seq``).
        """
        zero_f = h_seq.new_zeros((), dtype=torch.float32)
        if self.spatial_wm is None:
            return {"total": zero_f, "occ": zero_f, "ego": zero_f, "vis": zero_f}

        t_len = h_seq.shape[0]
        alive_f = alive_seq.to(torch.float32)
        alive_denom = alive_f.sum().clamp_min(1.0)
        done_b = done_seq.bool()

        # Scale auxiliary gradient into shared PPO backbone (h_seq, z_opp_seq); keep full 1.0 into z_phys_seq
        gs = float(h_grad_scale)
        if gs >= 1.0:
            h_in = h_seq
            z_opp_in = z_opp_seq
        elif gs <= 0.0:
            h_in = h_seq.detach()
            z_opp_in = z_opp_seq.detach()
        else:
            h_in = h_seq * gs + h_seq.detach() * (1.0 - gs)
            z_opp_in = z_opp_seq * gs + z_opp_seq.detach() * (1.0 - gs)

        if spatial_mem_seq is not None:
            mgs = float(mem_grad_scale)
            if mgs >= 1.0:
                mem_in: torch.Tensor | None = spatial_mem_seq
            elif mgs <= 0.0:
                mem_in = spatial_mem_seq.detach()
            else:
                mem_in = spatial_mem_seq * mgs + spatial_mem_seq.detach() * (1.0 - mgs)
        else:
            mem_in = None

        # --- 1. Unmasked D4-Isotropic Occupancy Belief CE + Impossible-Mass Barrier + P(M > 0) ---
        occ_logits, occ_any_logit = self.spatial_wm.predict_occupancy_logits(
            h_in,
            z_opp_in,
            self_obs=self_obs_seq,
            cell_static_feats=cell_static_feats,
            slam_obs=slam_obs_seq,
            spatial_mem=mem_in,
            sighting_grid=sighting_grid_seq,
            env_dims=env_dims,
            mem_dims=mem_dims,
        )
        occ_logits_f = occ_logits.float()
        log_probs = F.log_softmax(occ_logits_f, dim=-1)
        probs = log_probs.exp()

        gathered_lp = torch.gather(log_probs, dim=-1, index=occ_cell_idx.long())  # (T, B, ts)
        m_occ = occ_enemy_mask.to(torch.float32)
        n_occ = m_occ.sum(dim=-1)  # (T, B)
        has_occ = (n_occ > 0.5).to(torch.float32)
        occ_valid = alive_f * has_occ
        nll_tb = -(gathered_lp * m_occ).sum(dim=-1) / n_occ.clamp_min(1.0)
        loss_occ_ce = (nll_tb * occ_valid).sum() / occ_valid.sum().clamp_min(1.0)

        solid_b = solid_mask.bool()
        fov_b = clear_fov_mask.bool() & (~solid_b)
        has_sol = alive_f * solid_b.any(dim=-1).to(torch.float32)
        has_fov = alive_f * fov_b.any(dim=-1).to(torch.float32)
        p_sol = (probs * solid_b.to(torch.float32)).sum(dim=-1)
        p_fov = (probs * fov_b.to(torch.float32)).sum(dim=-1)
        loss_occ_sol = (-torch.log((1.0 - p_sol).clamp_min(1e-4)) * has_sol).sum() / has_sol.sum().clamp_min(1.0)
        loss_occ_fov = (-torch.log((1.0 - p_fov).clamp_min(1e-4)) * has_fov).sum() / has_fov.sum().clamp_min(1.0)

        loss_occ_any = (
            F.binary_cross_entropy_with_logits(occ_any_logit.float(), has_occ, reduction="none") * alive_f
        ).sum() / alive_denom
        loss_occ_reg = 1e-4 * (occ_logits_f.pow(2).mean(dim=-1) * alive_f).sum() / alive_denom
        loss_occ = (
            loss_occ_ce
            + float(solid_mass_weight) * loss_occ_sol
            + float(fov_mass_weight) * loss_occ_fov
            + 0.15 * loss_occ_any
            + loss_occ_reg
        )

        # --- 2. Multi-Step Action-Conditioned Ego-Motion (k in {1, 2, 4}) + 8-Dir Affordance ---
        eff_ego = self.ego_move_frame if ego_move_frame is None else bool(ego_move_frame)
        act_oh_seq = encode_factored_action(
            move_seq, aim_seq, stance_seq, dtype=torch.float32, num_aim_deltas=self.num_aim_deltas
        )  # (T, B, 21)
        ego_state_feat = self.spatial_wm.predict_ego_state_feat(h_in, z_phys_seq)
        so_f = self_obs_seq.float()
        xy_m = so_f[..., 0:2] * float(OBS_POS_SCALE)
        in_cover_all = (so_f[..., 36] > 0.25).to(torch.float32)
        not_vault_all = so_f[..., 37] < 0.5
        moved_cmd_f = (move_seq != 0).to(torch.float32)

        h_weights = (1.0, 0.85, 0.70)
        ego_dyn_acc = zero_f
        ego_w_sum = 0.0
        for h_idx, k_h in enumerate(SPATIAL_WM_EGO_HORIZONS):
            if t_len <= k_h:
                continue
            n_k = t_len - k_h
            # Mean action one-hot over [t, t+k)
            act_sum = act_oh_seq[:n_k]
            cmd_sum = moved_cmd_f[:n_k]
            valid_k = alive_f[:n_k].clone()
            for j in range(k_h):
                if j > 0:
                    act_sum = act_sum + act_oh_seq[j : j + n_k]
                    cmd_sum = cmd_sum + moved_cmd_f[j : j + n_k]
                valid_k = valid_k * (~done_b[j : j + n_k]).to(torch.float32) * alive_f[j + 1 : j + 1 + n_k]
            act_bar = act_sum * (1.0 / float(k_h))

            pred_k = self.spatial_wm.predict_ego_from_feat(ego_state_feat[:n_k], act_bar, h_idx).float()
            dxy_m = xy_m[k_h:t_len] - xy_m[:n_k]
            if eff_ego:
                ca_t = so_f[:n_k, ..., 4]
                sa_t = so_f[:n_k, ..., 5]
                norm_h = torch.hypot(ca_t, sa_t).clamp_min(1e-6)
                ca_u = ca_t / norm_h
                sa_u = sa_t / norm_h
                dfwd = dxy_m[..., 0] * ca_u + dxy_m[..., 1] * sa_u
                dlat = -dxy_m[..., 0] * sa_u + dxy_m[..., 1] * ca_u
                vel_tgt = torch.stack([dfwd, dlat], dim=-1) * (1.0 / float(k_h))
            else:
                vel_tgt = dxy_m * (1.0 / float(k_h))
            v_denom = valid_k.sum().clamp_min(1.0)

            vel_err = F.smooth_l1_loss(pred_k[..., 0:2], vel_tgt, beta=0.1, reduction="none").mean(dim=-1)
            loss_vel_k = (vel_err * valid_k).sum() / v_denom

            disp_k = torch.hypot(dxy_m[..., 0], dxy_m[..., 1])
            blk_tgt = (disp_k < (0.05 * float(k_h))).to(torch.float32)
            attempted_k = ((cmd_sum * (1.0 / float(k_h))) >= 0.5) & not_vault_all[:n_k] & not_vault_all[k_h:t_len]
            blk_valid = valid_k * attempted_k.to(torch.float32)
            blk_pw = pred_k.new_tensor(3.0)
            blk_bce = F.binary_cross_entropy_with_logits(
                pred_k[..., 2], blk_tgt, pos_weight=blk_pw, reduction="none"
            )
            loss_blk_k = (blk_bce * blk_valid).sum() / blk_valid.sum().clamp_min(1.0)

            cov_bce = F.binary_cross_entropy_with_logits(
                pred_k[..., 3], in_cover_all[k_h:t_len], reduction="none"
            )
            loss_cov_k = (cov_bce * valid_k).sum() / v_denom

            wk = h_weights[h_idx]
            ego_dyn_acc = ego_dyn_acc + wk * (2.0 * loss_vel_k + 1.0 * loss_blk_k + 0.5 * loss_cov_k)
            ego_w_sum += wk

        loss_ego_dyn = ego_dyn_acc / max(ego_w_sum, 1e-6)
        afford_logits = self.spatial_wm.predict_ego_affordance(h_in).float()
        afford_pw = afford_logits.new_tensor(2.0)
        afford_bce = F.binary_cross_entropy_with_logits(
            afford_logits, afford_blocked_8dir.float(), pos_weight=afford_pw, reduction="none"
        ).mean(dim=-1)
        loss_afford = (afford_bce * alive_f).sum() / alive_denom
        loss_ego = loss_ego_dyn + float(afford_weight) * loss_afford

        # --- 3. Visibility / Enemy-LOS Auxiliary ---
        vis_logits = self.spatial_wm.predict_visibility_logits(
            h_in,
            z_opp_in,
            self_obs=self_obs_seq,
            slam_obs=slam_obs_seq,
            spatial_mem=mem_in,
            env_dims=env_dims,
            mem_dims=mem_dims,
        ).float()  # (T, B, 4)
        loss_los = (
            F.binary_cross_entropy_with_logits(vis_logits[..., 0], in_enemy_los.float(), reduction="none") * alive_f
        ).sum() / alive_denom
        see_bce = F.binary_cross_entropy_with_logits(
            vis_logits[..., 1:], see_enemy_k.float(), reduction="none"
        )  # (T, B, 3)
        see_val = see_valid_k.float()
        loss_see_per_h = (see_bce * see_val).sum(dim=(0, 1)) / see_val.sum(dim=(0, 1)).clamp_min(1.0)
        loss_see = loss_see_per_h.mean()
        loss_vis = loss_los + loss_see

        total = float(occ_weight) * loss_occ + float(ego_weight) * loss_ego + float(vis_weight) * loss_vis
        return {
            "total": total,
            "occ": loss_occ,
            "ego": loss_ego,
            "vis": loss_vis,
        }

    def evaluate_counterfactual_options(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        z_team: torch.Tensor,
        is_red: torch.Tensor,
        *,
        z_macro: torch.Tensor | None = None,
        z_forecast: torch.Tensor | None = None,
        rollout_steps: int | None = None,
    ) -> dict[str, Any]:
        """Directly evaluate ``Q^M_dist(s, o)`` & abstract rollout from honest latents (FoW-safe)."""
        if not self.use_macro_counterfactual or self.macro_cf_planner is None:
            raise RuntimeError("evaluate_counterfactual_options requires use_macro_counterfactual=True")
        parts = [h_t, z_opp, z_team]
        if self.use_macro_mingru:
            parts.append(
                z_macro.to(dtype=h_t.dtype)
                if z_macro is not None
                else h_t.new_zeros((*h_t.shape[:-1], self.macro_dim))
            )
        if self.use_horizon_pyramid:
            parts.append(
                z_forecast.to(dtype=h_t.dtype)
                if z_forecast is not None
                else h_t.new_zeros((*h_t.shape[:-1], self.pyramid_dim))
            )
        return self.macro_cf_planner(torch.cat(parts, dim=-1), is_red, rollout_steps=rollout_steps)

    def export_belief_occ_sidecar(
        self,
    ) -> tuple[dict[str, Any] | None, dict[str, torch.Tensor] | None]:
        """Extract occupancy-only ``spatial_wm.occ_*`` weights as a top-level deployment sidecar.

        Leaves ``agent_config`` and ``agent_state_dict`` completely invariant so strict loaders,
        ``expected_params_ref``, and model-ID hashes remain backwards-compatible.
        """
        swm = self.spatial_wm
        if swm is None:
            return None, None
        occ_sd = {
            k: v.detach().cpu()
            for k, v in swm.state_dict().items()
            if k.startswith("occ_")
        }
        if not occ_sd:
            return None, None
        occ_cfg: dict[str, Any] = {
            "source": "spatial_wm_occ",
            "d_model": int(swm.d_model),
            "phys_dim": int(swm.phys_dim),
            "opp_dim": int(swm.opp_dim),
            "grid_size": int(swm.grid_size),
            "use_slam_obs": bool(swm.use_slam_obs),
            "use_spatial_mem": bool(swm.use_spatial_mem),
            "use_swm_sighting_mem": bool(swm.use_swm_sighting_mem),
            "swm_active_crop": bool(swm.swm_active_crop),
            "swm_sighting_use_static": bool(getattr(swm, "swm_sighting_use_static", SWM_SIGHTING_DEFAULT_USE_STATIC)),
            "swm_sighting_channels": int(getattr(swm, "swm_sighting_channels", SWM_SIGHTING_DEFAULT_CHANNELS)),
        }
        if not bool(getattr(swm, "swm_sighting_clear_fov", True)):
            occ_cfg["swm_sighting_clear_fov"] = False
        return occ_cfg, occ_sd

    def export_deployed_state_dict(
        self,
        *,
        strip_jepa_dyn: bool = True,
        strip_training_heads: bool = True,
        strip_belief_ghost: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Return ``(agent_config, state_dict)`` for deployment, stripping inference-dead
        ``jepa.dyn_*`` and training-only ``spatial_wm.*`` heads (0 deployed params delta)
        and optionally stripping legacy ``jepa.belief_ghost_head.*``."""
        cfg = self.config_dict()
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        if strip_jepa_dyn:
            cfg["strip_jepa_dyn"] = True
            sd = {
                k: v
                for k, v in sd.items()
                if not (k.startswith("jepa.dyn_") or k.startswith("world_core.jepa_dyn."))
            }
        if strip_training_heads:
            cfg["use_spatial_wm"] = False
            cfg["use_swm_sighting_mem"] = False
            cfg["swm_active_crop"] = False
            sd = {k: v for k, v in sd.items() if not k.startswith("spatial_wm.")}
            if self.use_horizon_pyramid:
                cfg["strip_pyramid_decoders"] = True
                sd = {k: v for k, v in sd.items() if not k.startswith("horizon_pyramid_decoders.")}
            if self.use_macro_counterfactual:
                cfg["strip_cf_decoders"] = True
                sd = {k: v for k, v in sd.items() if not k.startswith("macro_cf_decoders.")}
        if strip_belief_ghost:
            cfg["strip_belief_ghost"] = True
            sd = {k: v for k, v in sd.items() if not k.startswith("jepa.belief_ghost_head.")}
        return cfg, sd

    def config_dict(self) -> dict[str, Any]:
        return {
            "self_obs_dim": self.self_obs_dim,
            "num_rays": self.num_rays,
            "ray_feat_dim": self.ray_feat_dim,
            "token_dim": self.token_dim,
            "rule_card_dim": self.rule_card_dim,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "attn_dim": self.attn_dim,
            "num_attn_layers": self.num_attn_layers,
            "ffn_dim": self.ffn_dim,
            "phys_dim": self.phys_dim,
            "team_dim": self.team_dim,
            "opp_dim": self.opp_dim,
            "dyn_hidden": self.dyn_hidden,
            "num_ghosts": self.num_ghosts,
            "use_jepa": self.use_jepa,
            "use_vq_radio": self.use_vq_radio,
            "use_voice_film": self.use_voice_film,
            "tactic_dim": self.tactic_dim,
            "use_stance_mask": self.use_stance_mask,
            "multiscale_mingru": self.multiscale_mingru,
            "use_nav_obs": self.use_nav_obs,
            "nav_obs_dim": self.nav_obs_dim,
            "strip_jepa_dyn": self.strip_jepa_dyn,
            "use_macro_mingru": self.use_macro_mingru,
            "macro_dim": self.macro_dim,
            "use_macro_manager": self.use_macro_manager,
            "use_macro_option_film": self.use_macro_option_film,
            "use_macro_move_film": self.use_macro_move_film,
            "use_macro_radio": self.use_macro_radio,
            "use_world_core": self.use_world_core,
            "action_embed_dim": self.action_embed_dim,
            "action_encoder_norm": self.action_encoder_norm,
            "clock_ratio": self.clock_ratio,
            "use_visual_cross_attn": self.use_visual_cross_attn,
            "use_audio_stem": self.use_audio_stem,
            "use_pixel_stem": self.use_pixel_stem,
            "visual_refresh_stride": self.visual_refresh_stride,
            "audio_dim": self.audio_dim,
            "audio_ears": self.audio_ears,
            "use_spatial_wm": self.use_spatial_wm,
            "spatial_wm_grid": self.spatial_wm_grid,
            "use_swm_sighting_mem": self.use_swm_sighting_mem,
            "swm_active_crop": self.swm_active_crop,
            "swm_sighting_use_static": self.swm_sighting_use_static,
            "swm_sighting_channels": self.swm_sighting_channels,
            "strip_belief_ghost": self.strip_belief_ghost,
            "ego_move_frame": self.ego_move_frame,
            "use_local_geo_skip": self.use_local_geo_skip,
            "use_structured_rays": self.use_structured_rays,
            "use_slam_obs": self.use_slam_obs,
            "use_spatial_mem": self.use_spatial_mem,
            "use_move_mask": self.use_move_mask,
            "num_aim_deltas": self.num_aim_deltas,
            "use_dir_move_head": self.use_dir_move_head,
            "use_proprio_slip": self.use_proprio_slip,
            "use_revisit_mem": self.use_revisit_mem,
            "revisit_local_ring": self.revisit_local_ring,
            "spatial_mem_local_ring": self.spatial_mem_local_ring,
            "use_armed_ego_compass": self.use_armed_ego_compass,
            "use_armed_site_canon": self.use_armed_site_canon,
            "use_armed_site_mask": self.use_armed_site_mask,
            "use_grid_prop": self.use_grid_prop,
            "nav_split_tile_flags": self.nav_split_tile_flags,
            "use_static_map_obs": self.use_static_map_obs,
            "static_map_pool_mode": self.static_map_pool_mode,
            "use_match_brief": self.use_match_brief,
            "use_dynamic_map_planner": self.use_dynamic_map_planner,
            "use_aim_comp_move": self.use_aim_comp_move,
            "use_reload_head": bool(self.use_reload_head),
            "use_unit_bearing_enc": bool(self.use_unit_bearing_enc),
            "num_stance_acts": self.num_stance_acts,
            "armed_relative_nav": bool(self.armed_relative_nav),
            "use_callout_head": bool(self.use_callout_head),
            "num_callout_acts": int(self.num_callout_acts),
            "comms_trained": bool(self.comms_trained),
            "use_horizon_pyramid": bool(self.use_horizon_pyramid),
            "pyramid_dim": int(self.pyramid_dim),
            "pyramid_grid_size": int(self.pyramid_grid_size),
            "strip_pyramid_decoders": bool(self.strip_pyramid_decoders),
            "use_macro_counterfactual": bool(self.use_macro_counterfactual),
            "cf_planner_dim": int(self.cf_planner_dim),
            "cf_rollout_steps": int(self.cf_rollout_steps),
            "cf_q_bins": int(self.cf_q_bins),
            "cf_q_vmin": float(self.cf_q_vmin),
            "cf_q_vmax": float(self.cf_q_vmax),
            "strip_cf_decoders": bool(self.strip_cf_decoders),
        }


# Width of the opt-in ``--armed-relative-nav`` input block (actor nav encoder and critic).
ARMED_REL_NAV_DIM = 5
# self_obs slots of the armed flags (1.0 when that site's bomb is armed) and nav_obs blocks per site:
# [geodesic distance / 64, gradient x, gradient y, gradient forward, gradient right].
_SO_ARMED_A_IDX, _SO_ARMED_B_IDX = SO_ARMED_A, SO_ARMED_B
_NAV_SITE_A = slice(16, 21)
_NAV_SITE_B = slice(21, 26)


def gate_vq_radio_by_team_comms(
    radio_vec: torch.Tensor | None,
    self_obs: torch.Tensor | None,
) -> torch.Tensor | None:
    """RFC Team Communication v7 §6.9: zero VQ-Radio messages per env when TS_RULE_TEAM_COMMS is on (so[66] > 0.5)."""
    if radio_vec is None or self_obs is None or self_obs.shape[-1] <= 66:
        return radio_vec
    keep = (self_obs[..., 66:67] <= 0.5).to(dtype=radio_vec.dtype)
    return radio_vec * keep


def armed_relative_nav_features(self_obs: torch.Tensor, nav_obs: torch.Tensor) -> torch.Tensor:
    """The armed site's navigation block, ``[..., 5]``, selected by the armed flags.

    ``nav_obs[16:21]`` when site A is armed, ``nav_obs[21:26]`` when site B is armed, zeros
    before a plant (and for dead agents, whose ``self_obs`` is zero-filled). The inputs already
    hold both blocks and the flags; this hands the policy the flag-selected one ready-made.
    It reads the flags from the ``self_obs`` it is given, so a probe that swaps the flags
    (``free_defuse_probe --swap-armed-flags``) swaps these features too.
    """
    dtype = nav_obs.dtype if nav_obs.is_floating_point() else torch.float32
    nav = nav_obs.to(dtype=dtype)
    arm_a = (self_obs[..., _SO_ARMED_A_IDX : _SO_ARMED_A_IDX + 1] > 0.5).to(dtype=dtype)
    arm_b = (self_obs[..., _SO_ARMED_B_IDX : _SO_ARMED_B_IDX + 1] > 0.5).to(dtype=dtype)
    return nav[..., _NAV_SITE_A] * arm_a + nav[..., _NAV_SITE_B] * arm_b * (1.0 - arm_a)


# Width of ``nav_tile_flag_features``: ``[is_door(8), is_low_cover(8)]`` decoded from ``nav_obs[8:16]``.
NAV_SPLIT_TILE_FLAGS_DIM = 16


def nav_tile_flag_features(nav_obs: torch.Tensor) -> torch.Tensor:
    """Decode packed ``nav_obs[..., 8:16]`` (0=other, 0.5=door, 1.0=low_cover) into ``[is_door, is_low_cover]``."""
    dtype = nav_obs.dtype if nav_obs.is_floating_point() else torch.float32
    tile = nav_obs[..., 8:16]
    is_door = (tile > 0.25) & (tile < 0.75)
    is_low_cover = tile > 0.75
    return torch.cat([is_door, is_low_cover], dim=-1).to(dtype=dtype)


# Width of the opt-in ``CTDECritic(armed_geo_agg=True)`` input block: 6 features per C-core team.
ARMED_GEO_AGG_DIM = 12
# "Near the armed site": within 16 geodesic tiles, in the critic map's 1/64-tile units.
_ARMED_GEO_NEAR = 16.0 / 64.0


def armed_geo_agg_features(global_state: torch.Tensor, critic_map_feats: torch.Tensor) -> torch.Tensor:
    """Team-aggregated, alive-masked geodesic distances to the bomb sites, ``[..., 12]``.

    The v3 critic map stores every agent slot's geodesic distance to sites A and B
    (``critic_map[2i]``, ``critic_map[2i + 1]``, in units of 64 tiles; reachable distances
    >= 64 clamp to ``63/64``, reserving ``1.0`` strictly for unreachable). A dead slot is
    written as 0.0, which reads as "standing on the site". To
    read "how far is the nearest living defender from the armed bomb" the critic must
    mask slots by alive and team (``global_state[16 + 4i + 3]``: +1 team 0, -1 team 1,
    0 dead) and pick the column the armed flag (``global_state[7]``, ``[8]``) selects.
    This computes that masked aggregate explicitly. It adds no information the critic
    does not already receive; it changes the representation only.

    For C-core team 0 (Red, T-Attack) then team 1 (Blue, CT-Defend), six features:
    nearest living member to site A, to site B, to the armed site; mean living distance
    to the armed site; living members within 16 tiles of the armed site divided by team
    size; and 1.0 if nobody on the team is alive. With no living member, or no bomb
    armed, distances read 1.0 (far) and the near count reads 0.
    """
    n = MAX_AGENTS
    dtype = critic_map_feats.dtype
    gs = global_state.to(dtype=dtype)
    sign = gs[..., 16 : 16 + 4 * n].unflatten(-1, (n, 4))[..., 3]
    dist = critic_map_feats[..., : 2 * n].unflatten(-1, (n, 2))
    d_a, d_b = dist[..., 0], dist[..., 1]
    arm_a = gs[..., 7:8]
    arm_b = gs[..., 8:9]
    unarmed = (1.0 - (arm_a + arm_b)).clamp(0.0, 1.0)
    d_armed = d_a * arm_a + d_b * arm_b + unarmed
    team_size = (gs[..., 13:14] * float(MAX_PER_TEAM)).clamp(min=1.0)
    one = torch.ones_like(d_a)
    feats: list[torch.Tensor] = []
    for member in (sign > 0.5, sign < -0.5):
        m_f = member.to(dtype=dtype)
        cnt = m_f.sum(dim=-1, keepdim=True)
        none_alive = (cnt < 0.5).to(dtype=dtype)

        def _nearest(d: torch.Tensor, member: torch.Tensor = member) -> torch.Tensor:
            return torch.where(member, d, one).amin(dim=-1, keepdim=True)

        mean_armed = (d_armed * m_f).sum(dim=-1, keepdim=True) / cnt.clamp(min=1.0) + none_alive
        near = ((d_armed <= _ARMED_GEO_NEAR).to(dtype=dtype) * m_f).sum(dim=-1, keepdim=True) * (1.0 - unarmed)
        feats += [_nearest(d_a), _nearest(d_b), _nearest(d_armed), mean_armed, near / team_size, none_alive]
    return torch.cat(feats, dim=-1)


# ``--value-hlgauss`` (issue #311): a distributional head for the ``round_win`` channel, trained by
# cross-entropy (as KL) on an HL-Gauss target (Farebrother et al. 2024, "Stop Regressing"). Bins live
# in RAW return space: round_win pays only terminal rewards in {+1, -1, -0.5}, so its lambda-returns
# stay within [-1, 1]. The range is padded to [-2.5, 2.5] so the warm start (a Gaussian as wide as the
# return spread around each state's old value, see ``CTDECritic.init_hlgauss_head``) is not truncated;
# bins stay ~0.05 wide. Fixed before any training run.
HLG_NUM_BINS = 101
HLG_V_MIN = -2.5
HLG_V_MAX = 2.5
HLG_SIGMA_BINS = 0.75  # Gaussian std in bin widths (the paper's sigma/zeta)


def hlgauss_bin_edges(device: torch.device | str | None = None) -> torch.Tensor:
    """``HLG_NUM_BINS + 1`` evenly spaced bin edges over ``[HLG_V_MIN, HLG_V_MAX]`` (fp32)."""
    return torch.linspace(HLG_V_MIN, HLG_V_MAX, HLG_NUM_BINS + 1, dtype=torch.float32, device=device)


def hlgauss_target(y: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """HL-Gauss target: the mass of ``N(clamp(y), sigma^2)`` in each bin, renormalised to the range.

    ``y`` (any shape, raw return units) -> ``(*y.shape, K)`` probabilities that sum to 1. ``edges``
    must span ``[HLG_V_MIN, HLG_V_MAX]``; the clamp uses those Python constants, not ``edges[0]``,
    so a compiled loss reads no tensor value back to the host.
    """
    yc = y.float().clamp(HLG_V_MIN, HLG_V_MAX).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.special.erf((edges - yc) / (sigma * math.sqrt(2.0))))
    mass = cdf[..., 1:] - cdf[..., :-1]
    return mass / (cdf[..., -1:] - cdf[..., :1]).clamp_min(1e-12)


class CTDECritic(nn.Module):
    """Training-only Centralized-Training Decentralized-Execution (CTDE) Multi-Component Critic.

    Discarded at deployment (0 Arena parameters).
    - v1 (default): ``global_state (128)`` + ``h_t (128)`` + ``rule_card (16)`` (in_dim=272).
    - v2: ``global_state (128)`` + ``self_obs (50)`` + ``alive_now (1)`` + ``h_t (128)`` +
      ``z_social (48)`` + ``rule_card (16)`` (in_dim=371), with optional PopArt/ValueNorm.
    Predicts all 6 decomposed value heads matching ``TS_NUM_REW_COMPS``:
        [round_win, site_prog, plant_defuse, anti_stall, utility, combat].
    """

    def __init__(
        self,
        global_state_dim: int = GLOBAL_STATE_DIM,
        d_model: int = 128,
        rule_card_dim: int = RULE_CARD_DIM,
        hidden_dim: int = 256,
        num_rew_comps: int = NUM_REW_COMPS,
        critic_version: int = 1,
        self_obs_dim: int = SELF_OBS_DIM,
        social_dim: int = 48,
        use_value_norm: bool = False,
        vn_beta: float = 0.01,
        vn_std_floor: float = 1e-2,
        critic_map_dim: int = CRITIC_MAP_DIM,
        macro_ctx_dim: int = 0,
        armed_geo_agg: bool = False,
        armed_relative_nav: bool = False,
        value_hlgauss: bool = False,
    ) -> None:
        super().__init__()
        if critic_version not in (1, 2, 3):
            raise ValueError(f"critic_version must be 1, 2, or 3, got {critic_version}")
        if int(macro_ctx_dim) < 0:
            raise ValueError(f"macro_ctx_dim must be >= 0, got {macro_ctx_dim}")
        self.global_state_dim = global_state_dim
        self.d_model = d_model
        self.rule_card_dim = rule_card_dim
        self.hidden_dim = hidden_dim
        self.num_rew_comps = num_rew_comps
        self.critic_version = int(critic_version)
        self.self_obs_dim = int(self_obs_dim)
        self.social_dim = int(social_dim)
        self.use_value_norm = bool(use_value_norm)
        self.vn_beta = float(vn_beta)
        self.vn_std_floor = float(vn_std_floor)
        self.critic_map_dim = int(critic_map_dim)
        self.macro_ctx_dim = int(macro_ctx_dim)
        self.armed_geo_agg = bool(armed_geo_agg)
        if self.armed_geo_agg and (self.critic_version != 3 or self.critic_map_dim < 2 * MAX_AGENTS):
            raise ValueError("armed_geo_agg needs critic_version=3 with the per-slot critic map")
        self.armed_geo_agg_dim = ARMED_GEO_AGG_DIM if self.armed_geo_agg else 0
        self.armed_relative_nav = bool(armed_relative_nav)
        if self.armed_relative_nav and self.critic_version < 2:
            raise ValueError("armed_relative_nav needs critic_version >= 2 (per-agent critic input)")

        if self.critic_version == 1:
            in_dim = global_state_dim + d_model + rule_card_dim + self.macro_ctx_dim
        elif self.critic_version == 2:
            in_dim = (
                global_state_dim
                + self.self_obs_dim
                + 1
                + d_model
                + self.social_dim
                + rule_card_dim
                + self.macro_ctx_dim
            )
        else:
            in_dim = (
                global_state_dim
                + self.self_obs_dim
                + 1
                + d_model
                + self.social_dim
                + rule_card_dim
                + self.critic_map_dim
                + self.armed_geo_agg_dim
                + self.macro_ctx_dim
            )

        self.net = nn.Sequential(
            _layer_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _layer_init(nn.Linear(hidden_dim, num_rew_comps), std=1.0),
        )
        # ``--armed-relative-nav``: this agent's armed-site nav block (current tick, zero when dead or
        # before a plant), added to the first layer through its own zero-initialised projection, so a
        # critic that gains it predicts bit-identical values until training moves these weights.
        self.armed_nav_proj: nn.Linear | None = (
            nn.Linear(ARMED_REL_NAV_DIM, hidden_dim, bias=False) if self.armed_relative_nav else None
        )
        if self.armed_nav_proj is not None:
            nn.init.zeros_(self.armed_nav_proj.weight)

        # ``--value-hlgauss``: K logits over round_win return bins, read from the same penultimate
        # activation as ``net[-1]``. ``net[-1]``'s round_win row stays (old checkpoints load strictly,
        # probes hook ``net[6]``) but no longer feeds any value or loss.
        self.value_hlgauss = bool(value_hlgauss)
        self.hlg_head: nn.Linear | None = nn.Linear(hidden_dim, HLG_NUM_BINS) if self.value_hlgauss else None
        if self.value_hlgauss:
            edges = hlgauss_bin_edges()
            self.register_buffer("hlg_edges", edges, persistent=False)
            self.register_buffer("hlg_centers", 0.5 * (edges[1:] + edges[:-1]), persistent=False)
            self.hlg_sigma = HLG_SIGMA_BINS * (HLG_V_MAX - HLG_V_MIN) / HLG_NUM_BINS

        if self.use_value_norm:
            self.register_buffer("vn_ema_mean", torch.zeros(num_rew_comps, dtype=torch.float32))
            self.register_buffer("vn_ema_sq", torch.zeros(num_rew_comps, dtype=torch.float32))
            self.register_buffer("vn_debias", torch.zeros(num_rew_comps, dtype=torch.float32))
            self.register_buffer("vn_mean", torch.zeros(num_rew_comps, dtype=torch.float32))
            self.register_buffer("vn_std", torch.ones(num_rew_comps, dtype=torch.float32))
        if self.value_hlgauss:
            self.init_hlgauss_head()

    @torch.no_grad()
    def init_hlgauss_head(self) -> None:
        """Warm-start the HL-Gauss head from the scalar round_win head ``net[-1]`` row 0.

        That row predicts a raw value ``v(x) = u . pen + a`` (``u``, ``a`` fold in the ValueNorm
        statistics). Logits ``c_k v(x) / s^2 - c_k^2 / (2 s^2)`` are linear in ``pen`` and give, for
        every state, a discretised ``N(v(x), s^2)`` over the bin centres ``c_k``: its mean is the old
        value (to ~1e-3 while ``|v| <= 1``), so PPO reads the same round_win values at step 0. With
        ``s = vn_std[0]`` (the return spread ValueNorm tracks) the trunk's step-0 gradient also
        equals the scalar MSE's: ``W^T (p - q) = (v - y) u / s^2``. Training then sharpens it."""
        assert self.hlg_head is not None
        w0 = self.net[-1].weight[0].detach().float()
        b0 = self.net[-1].bias[0].detach().float()
        if self.use_value_norm:
            std0, m0 = self.vn_std[0].float(), self.vn_mean[0].float()
            u, a = std0 * w0, std0 * b0 + m0
            s = max(float(std0), 4.0 * self.hlg_sigma)
        else:
            u, a, s = w0, b0, 0.5
        c = self.hlg_centers.to(device=w0.device)
        inv = 1.0 / (s * s)
        self.hlg_head.weight.copy_((c * inv).unsqueeze(-1) * u.unsqueeze(0))
        self.hlg_head.bias.copy_(c * inv * a - c * c * (0.5 * inv))

    def _hlg_logits(self, pen: torch.Tensor) -> torch.Tensor:
        """fp32 HL-Gauss logits (autocast off: bf16 logits would blur the bins)."""
        assert self.hlg_head is not None
        with torch.autocast(device_type=pen.device.type, enabled=False):
            return F.linear(pen.float(), self.hlg_head.weight.float(), self.hlg_head.bias.float())

    def _hlg_mean(self, logits: torch.Tensor) -> torch.Tensor:
        """Raw-return mean of the HL-Gauss distribution, fp32, shape ``logits.shape[:-1]``."""
        return (torch.softmax(logits.float(), dim=-1) * self.hlg_centers).sum(dim=-1)

    def _adapt_self_obs(self, self_obs: torch.Tensor) -> torch.Tensor:
        """Adapt trailing ``self_obs`` width to ``self.self_obs_dim`` via slice or right zero-pad."""
        in_dim = int(self_obs.shape[-1])
        if in_dim == self.self_obs_dim:
            return self_obs
        if in_dim > self.self_obs_dim:
            return self_obs[..., : self.self_obs_dim]
        return F.pad(self_obs, (0, self.self_obs_dim - in_dim))

    def _build_input(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.critic_version == 1:
            if self.macro_ctx_dim > 0:
                mc = (
                    macro_ctx.to(dtype=h_t.dtype)
                    if macro_ctx is not None
                    else h_t.new_zeros((*h_t.shape[:-1], self.macro_ctx_dim))
                )
                return torch.cat([global_state, h_t, rule_card, mc], dim=-1)
            return torch.cat([global_state, h_t, rule_card], dim=-1)

        lead = h_t.shape[:-1]
        dtype = h_t.dtype
        so = (
            self._adapt_self_obs(self_obs).to(dtype=dtype)
            if self_obs is not None
            else h_t.new_zeros((*lead, self.self_obs_dim))
        )
        if alive_now is None:
            if self_obs is not None:
                alive_f = (self_obs[..., 8:9] > 0.5).to(dtype=dtype)
            else:
                alive_f = h_t.new_zeros((*lead, 1))
        else:
            alive_f = alive_now.to(dtype=dtype)
            if alive_f.ndim == h_t.ndim - 1:
                alive_f = alive_f.unsqueeze(-1)
        zs = (
            z_social.to(dtype=dtype)
            if z_social is not None
            else h_t.new_zeros((*lead, self.social_dim))
        )
        parts = [global_state.to(dtype=dtype), so, alive_f, h_t, zs, rule_card.to(dtype=dtype)]
        if self.critic_version == 3:
            cm = (
                critic_map_feats.to(dtype=dtype)
                if critic_map_feats is not None
                else h_t.new_zeros((*lead, self.critic_map_dim))
            )
            parts.append(cm)
            if self.armed_geo_agg:
                if critic_map_feats is None:
                    raise ValueError("CTDECritic(armed_geo_agg=True) needs critic_map_feats")
                parts.append(armed_geo_agg_features(global_state, cm))
        if self.macro_ctx_dim > 0:
            mc = (
                macro_ctx.to(dtype=dtype)
                if macro_ctx is not None
                else h_t.new_zeros((*lead, self.macro_ctx_dim))
            )
            parts.append(mc)
        return torch.cat(parts, dim=-1)

    def _forward_parts(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(net outputs, HL-Gauss logits or None)``. Without ``value_hlgauss`` the outputs are
        computed exactly as before the head existed."""
        if self.hlg_head is None:
            out = self._forward_net(
                global_state, h_t, rule_card, self_obs, alive_now, z_social,
                critic_map_feats, macro_ctx, armed_nav_feats,
            )
            return out, None
        x = self._build_input(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
        )
        if self.armed_nav_proj is None:
            pen = self.net[:-1](x)
        else:
            if armed_nav_feats is None:
                raise ValueError("CTDECritic(armed_relative_nav=True) needs armed_nav_feats")
            h0 = self.net[0](x) + self.armed_nav_proj(armed_nav_feats.to(dtype=x.dtype))
            pen = self.net[1:-1](h0)
        return self.net[-1](pen), self._hlg_logits(pen)

    def forward_normalized(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw network outputs (normalized value space when ``use_value_norm=True``).

        With ``value_hlgauss`` the round_win column is the HL-Gauss mean, normalized like the rest."""
        out, logits = self._forward_parts(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
            armed_nav_feats=armed_nav_feats,
        )
        if logits is None:
            return out
        v0 = self._hlg_mean(logits)
        if self.use_value_norm:
            v0 = (v0 - self.vn_mean[0]) / self.vn_std[0]
        return torch.cat([v0.unsqueeze(-1).to(out.dtype), out[..., 1:]], dim=-1)

    def _forward_net(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The network without the HL-Gauss head (the pre-``value_hlgauss`` ``forward_normalized``)."""
        x = self._build_input(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
        )
        if self.armed_nav_proj is None:
            return self.net(x)
        if armed_nav_feats is None:
            raise ValueError("CTDECritic(armed_relative_nav=True) needs armed_nav_feats")
        h0 = self.net[0](x) + self.armed_nav_proj(armed_nav_feats.to(dtype=x.dtype))
        return self.net[1:](h0)

    def forward(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return denormalized decomposed value predictions ``(..., TS_NUM_REW_COMPS)``.

        With ``value_hlgauss`` the round_win column is the HL-Gauss mean in raw return units."""
        v_norm, logits = self._forward_parts(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
            armed_nav_feats=armed_nav_feats,
        )
        vals = v_norm.float() * self.vn_std + self.vn_mean if self.use_value_norm else v_norm
        if logits is None:
            return vals
        v0 = self._hlg_mean(logits).unsqueeze(-1)
        return torch.cat([v0.to(vals.dtype), vals[..., 1:]], dim=-1)

    def scalar_value(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        weights: torch.Tensor,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vals = self.forward(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
            armed_nav_feats=armed_nav_feats,
        )
        return (vals * weights).sum(dim=-1)

    @torch.no_grad()
    def update_value_norm(
        self,
        returns: torch.Tensor,
        alive_mask: torch.Tensor | None = None,
    ) -> None:
        """Branchless fp32 debiased EMA update for per-channel ValueNorm statistics.

        Team-level channels ``0..3`` include all ticks; agent-local channels
        ``REW_UTILITY`` (4) and ``REW_COMBAT`` (5) are masked by ``alive_mask``.
        """
        if not self.use_value_norm:
            return
        ret = returns.float().reshape(-1, self.num_rew_comps)
        if ret.shape[0] == 0:
            return

        w = torch.ones_like(ret)
        if alive_mask is not None:
            am = alive_mask.reshape(-1).to(device=ret.device, dtype=torch.float32)
            if REW_UTILITY < self.num_rew_comps:
                w[:, REW_UTILITY] = am
            if REW_COMBAT < self.num_rew_comps:
                w[:, REW_COMBAT] = am

        ret_safe = torch.where(w > 0.5, ret, torch.zeros_like(ret))
        count = w.sum(dim=0)
        has_data = count > 0.0
        denom = count.clamp_min(1.0)
        batch_mean = (ret_safe * w).sum(dim=0) / denom
        batch_sq = (ret_safe.pow(2) * w).sum(dim=0) / denom

        beta_c = torch.where(
            has_data,
            ret.new_full((self.num_rew_comps,), self.vn_beta),
            ret.new_zeros((self.num_rew_comps,)),
        )
        one_m_b = 1.0 - beta_c
        self.vn_ema_mean.mul_(one_m_b).add_(beta_c * batch_mean)
        self.vn_ema_sq.mul_(one_m_b).add_(beta_c * batch_sq)
        self.vn_debias.mul_(one_m_b).add_(beta_c)

        initialized = self.vn_debias > 0.0
        deb = self.vn_debias.clamp_min(1e-8)
        mean = torch.where(initialized, self.vn_ema_mean / deb, torch.zeros_like(self.vn_mean))
        sq = torch.where(initialized, self.vn_ema_sq / deb, torch.ones_like(self.vn_std))
        var = (sq - mean.pow(2)).clamp_min(0.0)
        std = torch.where(
            initialized,
            var.sqrt().clamp_min(self.vn_std_floor),
            torch.ones_like(self.vn_std),
        )
        self.vn_mean.copy_(mean)
        self.vn_std.copy_(std)

    def compute_value_loss(
        self,
        global_state: torch.Tensor,
        h_t: torch.Tensor,
        rule_card: torch.Tensor,
        returns: torch.Tensor,
        comp_weights: torch.Tensor,
        *,
        self_obs: torch.Tensor | None = None,
        alive_now: torch.Tensor | None = None,
        z_social: torch.Tensor | None = None,
        alive_mask: torch.Tensor | None = None,
        critic_map_feats: torch.Tensor | None = None,
        macro_ctx: torch.Tensor | None = None,
        armed_nav_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-channel (optionally ValueNorm-normalized & dead-masked) value loss.

        With ``value_hlgauss`` the round_win term is ``KL(target || predicted)`` over the bins, against
        the HL-Gauss target of the raw return (the cross-entropy minus the target's entropy: the same
        gradient, and a loss that floors at 0 like the MSE it replaces); its MSE term is dropped."""
        v_out, logits = self._forward_parts(
            global_state,
            h_t,
            rule_card,
            self_obs=self_obs,
            alive_now=alive_now,
            z_social=z_social,
            critic_map_feats=critic_map_feats,
            macro_ctx=macro_ctx,
            armed_nav_feats=armed_nav_feats,
        )
        v_pred = v_out.float().reshape(-1, self.num_rew_comps)
        ret = returns.float().reshape(-1, self.num_rew_comps)
        if self.use_value_norm:
            target = (ret - self.vn_mean) / self.vn_std
        else:
            target = ret

        w = torch.ones_like(v_pred)
        if alive_mask is not None:
            am = alive_mask.reshape(-1).to(device=v_pred.device, dtype=torch.float32)
            if REW_UTILITY < self.num_rew_comps:
                w[:, REW_UTILITY] = am
            if REW_COMBAT < self.num_rew_comps:
                w[:, REW_COMBAT] = am

        err = 0.5 * (v_pred - target).pow(2)
        err_safe = torch.where(w > 0.5, err, torch.zeros_like(err))
        per_chan = err_safe.sum(dim=0) / w.sum(dim=0).clamp_min(1.0)
        if logits is not None:
            q = hlgauss_target(ret[:, 0], self.hlg_edges, self.hlg_sigma)
            log_p = torch.log_softmax(logits.float().reshape(-1, HLG_NUM_BINS), dim=-1)
            kl = (torch.xlogy(q, q) - q * log_p).sum(dim=-1)
            per_chan = torch.cat([kl.mean().reshape(1), per_chan[1:]])
        cw = comp_weights.to(device=v_pred.device, dtype=torch.float32).reshape(-1)
        return (per_chan * cw).mean()

    def config_dict(self) -> dict[str, Any]:
        return {
            "global_state_dim": self.global_state_dim,
            "d_model": self.d_model,
            "rule_card_dim": self.rule_card_dim,
            "hidden_dim": self.hidden_dim,
            "num_rew_comps": self.num_rew_comps,
            "critic_version": self.critic_version,
            "self_obs_dim": self.self_obs_dim,
            "social_dim": self.social_dim,
            "use_value_norm": self.use_value_norm,
            "vn_beta": self.vn_beta,
            "vn_std_floor": self.vn_std_floor,
            "critic_map_dim": self.critic_map_dim,
            "macro_ctx_dim": self.macro_ctx_dim,
            "armed_geo_agg": self.armed_geo_agg,
            "armed_relative_nav": self.armed_relative_nav,
            "value_hlgauss": self.value_hlgauss,
        }


def _clone_optimizer_state_to_cpu(
    optimizer_state_dict: Mapping[str, Any],
    *,
    skip_param_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Deep-copy a PyTorch optimizer state dict with all tensors detached on CPU."""
    skip = skip_param_indices or set()
    raw_groups = optimizer_state_dict.get("param_groups", [])
    raw_state = optimizer_state_dict.get("state", {})
    groups_out = [copy.deepcopy(dict(g)) for g in raw_groups]
    state_out: dict[Any, dict[str, Any]] = {}
    for pid, st in raw_state.items():
        if pid in skip or not isinstance(st, Mapping):
            continue
        state_out[pid] = {
            k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in st.items()
        }
    return {"state": state_out, "param_groups": groups_out}


def _clone_mapping_to_cpu(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Shallow-to-deep copy a metadata dict while detaching any tensors to CPU."""
    return {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in raw.items()
    }


def save_checkpoint(
    path: str | Path,
    agent: TactiSwarmAgent,
    critic: CTDECritic | None = None,
    config: dict[str, Any] | None = None,
    step: int = 0,
    meta: dict[str, Any] | None = None,
    *,
    belief_config: dict[str, Any] | None = None,
    belief_state_dict: dict[str, torch.Tensor] | None = None,
    optimizer_state_dict: Mapping[str, Any] | None = None,
    optimizer_param_meta: Mapping[str, Any] | None = None,
    optimizer_skip_param_indices: set[int] | None = None,
    grad_scaler_state_dict: Mapping[str, Any] | None = None,
) -> None:
    """Save deployed agent weights (+ optional training-only CTDE critic / belief / optimizer state) atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "agent_config": agent.config_dict(),
        "agent_state_dict": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
        "critic_config": critic.config_dict() if critic is not None else None,
        "critic_state_dict": (
            {k: v.detach().cpu() for k, v in critic.state_dict().items()} if critic is not None else None
        ),
        "train_config": config or {},
        "step": int(step),
        "meta": meta or {},
    }
    if belief_config is not None and belief_state_dict is not None:
        payload["belief_config"] = dict(belief_config)
        payload["belief_state_dict"] = {k: v.detach().cpu() for k, v in belief_state_dict.items()}
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = _clone_optimizer_state_to_cpu(
            optimizer_state_dict,
            skip_param_indices=optimizer_skip_param_indices,
        )
        if optimizer_param_meta is not None:
            payload["optimizer_param_meta"] = copy.deepcopy(dict(optimizer_param_meta))
    if grad_scaler_state_dict is not None:
        payload["grad_scaler_state_dict"] = _clone_mapping_to_cpu(grad_scaler_state_dict)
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


def _splice_named_input_blocks(
    dst_linear: nn.Linear,
    src_weight: torch.Tensor,
    src_bias: torch.Tensor | None,
    src_blocks: Sequence[tuple[str, int]],
    dst_blocks: Sequence[tuple[str, int]],
) -> list[str]:
    """Function-preserving named-block column splice into ``dst_linear`` (Slice CT-1).

    Zeroes ``dst_linear.weight``, copies each shared semantic input block from its
    source column slice to its destination column slice (zero-padding any widened block
    such as ``self_obs_dim``), and copies ``src_bias`` verbatim so forward outputs match
    the parent checkpoint bit-for-bit at step 0.
    """
    src_offsets: dict[str, tuple[int, int]] = {}
    cur = 0
    for name, width in src_blocks:
        w = int(width)
        if w > 0:
            src_offsets[name] = (cur, cur + w)
            cur += w
    if cur != int(src_weight.shape[1]):
        raise ValueError(
            f"Source block widths sum to {cur}, expected src_weight.shape[1]={int(src_weight.shape[1])}"
        )

    dst_offsets: dict[str, tuple[int, int]] = {}
    cur_dst = 0
    for name, width in dst_blocks:
        w = int(width)
        if w > 0:
            dst_offsets[name] = (cur_dst, cur_dst + w)
            cur_dst += w
    if cur_dst != int(dst_linear.weight.shape[1]):
        raise ValueError(
            f"Target block widths sum to {cur_dst}, expected dst_linear.in_features={int(dst_linear.weight.shape[1])}"
        )

    spliced_blocks: list[str] = []
    with torch.no_grad():
        dst_linear.weight.zero_()
        for name, (d0, d1) in dst_offsets.items():
            if name in src_offsets:
                s0, s1 = src_offsets[name]
                src_w = s1 - s0
                dst_w = d1 - d0
                if dst_w < src_w:
                    raise ValueError(
                        f"Cannot shrink input block {name!r} from {src_w} to {dst_w} during upgrade"
                    )
                dst_linear.weight[:, d0 : d0 + src_w].copy_(
                    src_weight[:, s0:s1].to(device=dst_linear.weight.device, dtype=dst_linear.weight.dtype)
                )
                if dst_w > src_w:
                    spliced_blocks.append(f"{name}(+{dst_w - src_w})")
            else:
                spliced_blocks.append(f"{name}(+{d1 - d0})")
        if dst_linear.bias is not None and src_bias is not None:
            dst_linear.bias.copy_(src_bias.to(device=dst_linear.bias.device, dtype=dst_linear.bias.dtype))
    return spliced_blocks


def _self_encoder_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks: list[tuple[str, int]] = [
        ("self_obs", int(cfg["self_obs_dim"])),
        ("ray_feat", 48),
    ]
    if bool(cfg.get("use_nav_obs", False)):
        blocks.append(("nav_feat", 32))
    blocks.append(("rule_card", int(cfg["rule_card_dim"])))
    return blocks


def _entity_encoder_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks: list[tuple[str, int]] = [("tokens", int(cfg["token_dim"]))]
    if bool(cfg.get("use_unit_bearing_enc", False)):
        blocks.append(("unit_bearing", UNIT_BEARING_DIM))
    return blocks


def _actor_trunk_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    base_dim = int(cfg["d_model"]) + int(cfg["phys_dim"]) + int(cfg["team_dim"]) + int(cfg["opp_dim"])
    blocks: list[tuple[str, int]] = [("base", base_dim)]
    if bool(cfg.get("use_macro_mingru", False)):
        blocks.append(("macro_mingru", int(cfg.get("macro_dim", MACRO_MINGRU_DIM))))
    if bool(cfg.get("use_macro_manager", False)):
        blocks.append(("macro_manager", MACRO_OPTION_EMBED_DIM))
    if bool(cfg.get("use_macro_radio", False)):
        blocks.append(("macro_radio", MACRO_RADIO_DIM))
    return blocks


def _macro_radio_tx_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks: list[tuple[str, int]] = [("h_t", int(cfg["d_model"]))]
    if bool(cfg.get("use_macro_mingru", False)):
        blocks.append(("macro_mingru", int(cfg.get("macro_dim", MACRO_MINGRU_DIM))))
    return blocks


def _macro_manager_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks: list[tuple[str, int]] = [("h_t", int(cfg["d_model"]))]
    if bool(cfg.get("use_macro_mingru", False)):
        blocks.append(("macro_mingru", int(cfg.get("macro_dim", MACRO_MINGRU_DIM))))
    if bool(cfg.get("use_macro_radio", False)):
        blocks.append(("macro_radio", MACRO_RADIO_DIM))
    return blocks


def _pyramid_bottleneck_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks: list[tuple[str, int]] = [
        ("h_t", int(cfg["d_model"])),
        ("z_opp", int(cfg["opp_dim"])),
        ("z_team", int(cfg["team_dim"])),
    ]
    if bool(cfg.get("use_macro_mingru", False)):
        blocks.append(("macro_mingru", int(cfg.get("macro_dim", MACRO_MINGRU_DIM))))
    return blocks


def _cf_planner_blocks(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    blocks = _pyramid_bottleneck_blocks(cfg)
    if bool(cfg.get("use_horizon_pyramid", False)):
        blocks.append(("z_forecast", int(cfg.get("pyramid_dim", PYRAMID_LATENT_DIM))))
    return blocks


def upgrade_agent_checkpoint(
    src_agent: TactiSwarmAgent,
    target_config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    *,
    return_report: bool = False,
    fine_aim_init_bias: float = -3.5,
    cqb_stance_init_bias: float = -3.5,
    callout_init_bias: float = DEFAULT_CALLOUT_INIT_BIAS,
    **overrides: Any,
) -> TactiSwarmAgent | tuple[TactiSwarmAgent, dict[str, Any]]:
    """Upgrade ``src_agent`` to a superset configuration with exact step-0 logit parity (Slice CT-1).

    Exception: enabling ``use_armed_site_canon=True`` intentionally canonicalizes B-armed ticks
    into ``[armed, other]`` slots at step 0 (pre-plant, dead, and A-armed ticks remain exact), and
    enabling ``use_armed_site_mask=True`` intentionally zeros ``self_obs[17,18,20,21,23,24]`` inside
    ``self_encoder`` on K6-armed ticks at step 0 (pre-plant, dead, and unknown-K6 ticks remain exact).

    Applies named semantic block column splicing across all four cross-coupled matrices
    (``self_encoder[0]``, ``actor_trunk[0]``, ``macro_radio.tx_encoder[0]``, and
    ``macro_manager.policy_net[0]``) while enforcing the Single-Zero Boundary Rule:
      - Newly added ``vq_radio`` sets ``rx_out`` to orthogonal ``std=0.1`` and zeroes post-LN
        ``rx_norm.weight = 0, bias = 0`` so step 0 is exact ``0.0`` without a step-2 LayerNorm jump.
      - Newly added ``macro_radio`` re-initializes ``rx_proj[-1]`` to orthogonal ``std=0.1`` while
        zero-splicing downstream ``macro_radio`` columns so no double-zero gradient saddle occurs.
    """
    if device is None:
        first_param = next(src_agent.parameters(), None)
        resolved_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    src_cfg = src_agent.config_dict()
    dst_cfg: dict[str, Any] = dict(src_cfg)
    for mapping in (target_config, overrides):
        if mapping is None:
            continue
        for k, v in mapping.items():
            if k in ("use_subgoal_hierarchy", "subgoal_interval"):
                if k == "use_subgoal_hierarchy" and bool(v):
                    raise ValueError("use_subgoal_hierarchy has been removed (#329)")
                continue
            if k not in dst_cfg:
                raise ValueError(f"Unknown TactiSwarmAgent config key in upgrade_agent_checkpoint: {k!r}")
            if v is not None:
                dst_cfg[k] = v

    # Normalize integer and boolean fields
    int_keys = (
        "self_obs_dim",
        "num_rays",
        "ray_feat_dim",
        "token_dim",
        "rule_card_dim",
        "d_model",
        "num_heads",
        "attn_dim",
        "num_attn_layers",
        "ffn_dim",
        "phys_dim",
        "team_dim",
        "opp_dim",
        "dyn_hidden",
        "num_ghosts",
        "tactic_dim",
        "nav_obs_dim",
        "macro_dim",
        "action_embed_dim",
        "visual_refresh_stride",
        "audio_dim",
        "audio_ears",
        "spatial_wm_grid",
        "swm_sighting_channels",
        "num_aim_deltas",
        "num_stance_acts",
        "num_callout_acts",
        "pyramid_dim",
        "pyramid_grid_size",
        "cf_planner_dim",
        "cf_rollout_steps",
        "cf_q_bins",
    )
    bool_keys = (
        "use_jepa",
        "use_vq_radio",
        "use_voice_film",
        "use_stance_mask",
        "multiscale_mingru",
        "use_nav_obs",
        "strip_jepa_dyn",
        "use_macro_mingru",
        "use_macro_manager",
        "use_macro_radio",
        "use_world_core",
        "action_encoder_norm",
        "use_visual_cross_attn",
        "use_audio_stem",
        "use_pixel_stem",
        "use_spatial_wm",
        "strip_belief_ghost",
        "ego_move_frame",
        "use_local_geo_skip",
        "use_structured_rays",
        "use_slam_obs",
        "use_spatial_mem",
        "use_move_mask",
        "use_dir_move_head",
        "use_proprio_slip",
        "use_revisit_mem",
        "revisit_local_ring",
        "spatial_mem_local_ring",
        "use_armed_ego_compass",
        "use_armed_site_canon",
        "use_armed_site_mask",
        "use_grid_prop",
        "nav_split_tile_flags",
        "use_static_map_obs",
        "use_match_brief",
        "use_dynamic_map_planner",
        "use_aim_comp_move",
        "use_reload_head",
        "use_macro_option_film",
        "use_macro_move_film",
        "use_swm_sighting_mem",
        "swm_active_crop",
        "swm_sighting_use_static",
        "use_unit_bearing_enc",
        "armed_relative_nav",
        "use_callout_head",
        "comms_trained",
        "use_horizon_pyramid",
        "strip_pyramid_decoders",
        "use_macro_counterfactual",
        "strip_cf_decoders",
    )
    for k in int_keys:
        dst_cfg[k] = int(dst_cfg[k])
    for k in bool_keys:
        dst_cfg[k] = bool(dst_cfg[k])
    if dst_cfg["use_pixel_stem"]:
        dst_cfg["use_visual_cross_attn"] = True
    dst_cfg["clock_ratio"] = float(dst_cfg["clock_ratio"])
    dst_cfg["cf_q_vmin"] = float(dst_cfg["cf_q_vmin"])
    dst_cfg["cf_q_vmax"] = float(dst_cfg["cf_q_vmax"])

    if bool(src_cfg["use_world_core"]) != bool(dst_cfg["use_world_core"]):
        raise ValueError(
            "upgrade_agent_checkpoint cannot flip use_world_core "
            f"(src={src_cfg['use_world_core']}, target={dst_cfg['use_world_core']}); "
            "use tools.migrate_to_world_core.migrate_agent_to_world_core for legacy -> WorldCore v1 conversion"
        )
    if bool(src_cfg["use_world_core"]) and dst_cfg["action_embed_dim"] != src_cfg["action_embed_dim"]:
        raise ValueError(
            f"Cannot change action_embed_dim during upgrade "
            f"(src={src_cfg['action_embed_dim']}, target={dst_cfg['action_embed_dim']})"
        )
    if bool(src_cfg["use_world_core"]) and dst_cfg["action_encoder_norm"] != src_cfg["action_encoder_norm"]:
        raise ValueError(
            f"Cannot change action_encoder_norm during upgrade "
            f"(src={src_cfg['action_encoder_norm']}, target={dst_cfg['action_encoder_norm']})"
        )

    # Validate invariant backbone dimensions.
    fixed_keys = (
        "num_rays",
        "ray_feat_dim",
        "rule_card_dim",
        "d_model",
        "num_heads",
        "attn_dim",
        "num_attn_layers",
        "ffn_dim",
        "phys_dim",
        "team_dim",
        "opp_dim",
        "dyn_hidden",
        "num_ghosts",
        "use_structured_rays",
        "ego_move_frame",
    )
    for k in fixed_keys:
        if dst_cfg[k] != src_cfg[k]:
            raise ValueError(
                f"upgrade_agent_checkpoint requires matching {k} (src={src_cfg[k]}, target={dst_cfg[k]})"
            )
    if src_cfg["use_voice_film"] and dst_cfg["tactic_dim"] != src_cfg["tactic_dim"]:
        raise ValueError(
            f"Cannot change tactic_dim on an agent with existing Voice-FiLM weights "
            f"(src={src_cfg['tactic_dim']}, target={dst_cfg['tactic_dim']})"
        )
    if src_cfg["use_nav_obs"] and dst_cfg["nav_obs_dim"] < src_cfg["nav_obs_dim"]:
        raise ValueError(
            f"Cannot shrink nav_obs_dim on an agent with existing nav_encoder weights "
            f"(src={src_cfg['nav_obs_dim']}, target={dst_cfg['nav_obs_dim']})"
        )
    if dst_cfg["use_local_geo_skip"] and not dst_cfg["use_nav_obs"]:
        raise ValueError("use_local_geo_skip requires use_nav_obs=True")
    if dst_cfg["use_dir_move_head"] and (not dst_cfg["use_nav_obs"] or not dst_cfg["ego_move_frame"]):
        raise ValueError("use_dir_move_head requires use_nav_obs=True and ego_move_frame=True")
    if dst_cfg["use_dir_move_head"] and dst_cfg["nav_obs_dim"] < 26:
        raise ValueError(f"use_dir_move_head requires nav_obs_dim >= 26, got {dst_cfg['nav_obs_dim']}")
    if dst_cfg["revisit_local_ring"] and not dst_cfg["use_revisit_mem"]:
        raise ValueError("revisit_local_ring=True requires use_revisit_mem=True")
    if dst_cfg["spatial_mem_local_ring"] and not dst_cfg["use_spatial_mem"]:
        raise ValueError("spatial_mem_local_ring=True requires use_spatial_mem=True")
    if src_cfg.get("use_static_map_obs") and dst_cfg.get("static_map_pool_mode") != src_cfg.get("static_map_pool_mode"):
        raise ValueError(
            "Cannot change static_map_pool_mode on an agent with existing static_map_encoder weights "
            f"(src={src_cfg.get('static_map_pool_mode')}, target={dst_cfg.get('static_map_pool_mode')})"
        )
    if dst_cfg.get("use_dynamic_map_planner") and not dst_cfg.get("use_static_map_obs"):
        raise ValueError("use_dynamic_map_planner=True requires use_static_map_obs=True")
    if dst_cfg.get("use_aim_comp_move") and not dst_cfg.get("use_dir_move_head"):
        raise ValueError("use_aim_comp_move=True requires use_dir_move_head=True")
    if dst_cfg.get("use_aim_comp_move") and not dst_cfg.get("ego_move_frame"):
        raise ValueError("use_aim_comp_move=True requires ego_move_frame=True")
    if dst_cfg["use_unit_bearing_enc"] and dst_cfg["token_dim"] < 10:
        raise ValueError(f"use_unit_bearing_enc requires token_dim >= 10, got {dst_cfg['token_dim']}")
    if src_cfg["use_macro_mingru"] and dst_cfg["macro_dim"] != src_cfg["macro_dim"]:
        raise ValueError(
            f"Cannot change macro_dim on an agent with existing macro_mingru weights "
            f"(src={src_cfg['macro_dim']}, target={dst_cfg['macro_dim']})"
        )
    if src_cfg["use_audio_stem"] and (
        dst_cfg["audio_dim"] != src_cfg["audio_dim"] or dst_cfg["audio_ears"] != src_cfg["audio_ears"]
    ):
        raise ValueError(
            f"Cannot change audio_dim/audio_ears on an agent with existing AudioEnvelopeStem weights "
            f"(src=({src_cfg['audio_ears']}, {src_cfg['audio_dim']}), "
            f"target=({dst_cfg['audio_ears']}, {dst_cfg['audio_dim']}))"
        )
    if (dst_cfg["use_audio_stem"] or dst_cfg["use_pixel_stem"]) and not dst_cfg["use_world_core"]:
        raise ValueError(
            "Cannot attach use_audio_stem or use_pixel_stem onto a legacy agent (use_world_core=False); "
            "migrate to WorldCore v1 first via tools.migrate_to_world_core.migrate_agent_to_world_core"
        )
    if dst_cfg["self_obs_dim"] < src_cfg["self_obs_dim"]:
        raise ValueError(
            f"Cannot shrink self_obs_dim during upgrade (src={src_cfg['self_obs_dim']}, target={dst_cfg['self_obs_dim']})"
        )
    if dst_cfg["token_dim"] < src_cfg["token_dim"]:
        raise ValueError(
            f"Cannot shrink token_dim during upgrade (src={src_cfg['token_dim']}, target={dst_cfg['token_dim']})"
        )
    if dst_cfg["num_aim_deltas"] not in (NUM_AIM_DELTAS, NUM_AIM_DELTAS_FINE):
        raise ValueError(
            f"num_aim_deltas must be {NUM_AIM_DELTAS} or {NUM_AIM_DELTAS_FINE}, got {dst_cfg['num_aim_deltas']}"
        )
    if dst_cfg["num_aim_deltas"] < src_cfg["num_aim_deltas"]:
        raise ValueError(
            f"Cannot shrink num_aim_deltas during upgrade "
            f"(src={src_cfg['num_aim_deltas']}, target={dst_cfg['num_aim_deltas']})"
        )
    if dst_cfg["num_stance_acts"] not in _VALID_NUM_STANCE_ACTS:
        raise ValueError(
            f"num_stance_acts must be one of {_VALID_NUM_STANCE_ACTS}, got {dst_cfg['num_stance_acts']}"
        )
    if dst_cfg["num_stance_acts"] < src_cfg["num_stance_acts"]:
        raise ValueError(
            f"Cannot shrink num_stance_acts during upgrade "
            f"(src={src_cfg['num_stance_acts']}, target={dst_cfg['num_stance_acts']})"
        )
    if dst_cfg["num_callout_acts"] < 2:
        raise ValueError(f"num_callout_acts must be >= 2, got {dst_cfg['num_callout_acts']}")
    if src_cfg["use_callout_head"] and dst_cfg["num_callout_acts"] < src_cfg["num_callout_acts"]:
        raise ValueError(
            f"Cannot shrink num_callout_acts during upgrade "
            f"(src={src_cfg['num_callout_acts']}, target={dst_cfg['num_callout_acts']})"
        )
    if src_cfg["strip_jepa_dyn"] and not dst_cfg["strip_jepa_dyn"]:
        raise ValueError(
            "Cannot restore stripped MiniJEPA dynamics weights from a deployed checkpoint (strip_jepa_dyn=True)"
        )
    if src_cfg["strip_belief_ghost"] and not dst_cfg["strip_belief_ghost"]:
        raise ValueError(
            "Cannot restore stripped BeliefGhostHead weights from a deployed checkpoint (strip_belief_ghost=True)"
        )
    if src_cfg["use_spatial_wm"] and dst_cfg["use_spatial_wm"] and dst_cfg["spatial_wm_grid"] != src_cfg["spatial_wm_grid"]:
        raise ValueError(
            f"Cannot change spatial_wm_grid on an agent with existing SpatialWorldModelHead weights "
            f"(src={src_cfg['spatial_wm_grid']}, target={dst_cfg['spatial_wm_grid']})"
        )
    if src_cfg["use_spatial_wm"] and dst_cfg["use_spatial_wm"] and dst_cfg["swm_active_crop"] != src_cfg["swm_active_crop"]:
        raise ValueError(
            f"Cannot change swm_active_crop on an agent with existing SpatialWorldModelHead weights "
            f"(src={src_cfg['swm_active_crop']}, target={dst_cfg['swm_active_crop']})"
        )
    if (
        src_cfg["use_swm_sighting_mem"]
        and dst_cfg["use_swm_sighting_mem"]
        and (
            bool(dst_cfg["swm_sighting_use_static"]) != bool(src_cfg["swm_sighting_use_static"])
            or int(dst_cfg["swm_sighting_channels"]) != int(src_cfg["swm_sighting_channels"])
        )
    ):
        raise ValueError(
            "Cannot change swm_sighting_use_static/swm_sighting_channels on an agent with existing "
            f"occ_sighting_* weights (src=({src_cfg['swm_sighting_use_static']}, {src_cfg['swm_sighting_channels']}), "
            f"target=({dst_cfg['swm_sighting_use_static']}, {dst_cfg['swm_sighting_channels']}))"
        )
    if src_cfg["strip_pyramid_decoders"] and not dst_cfg["strip_pyramid_decoders"]:
        raise ValueError(
            "Cannot restore stripped MultiHorizonPyramidDecoders weights from a deployed checkpoint "
            "(strip_pyramid_decoders=True)"
        )
    if src_cfg["strip_cf_decoders"] and not dst_cfg["strip_cf_decoders"]:
        raise ValueError(
            "Cannot restore stripped CounterfactualMacroDecoders weights from a deployed checkpoint "
            "(strip_cf_decoders=True)"
        )
    if src_cfg["use_horizon_pyramid"] and dst_cfg["use_horizon_pyramid"]:
        if dst_cfg["pyramid_dim"] != src_cfg["pyramid_dim"]:
            raise ValueError(
                f"Cannot change pyramid_dim on an agent with existing horizon_pyramid weights "
                f"(src={src_cfg['pyramid_dim']}, target={dst_cfg['pyramid_dim']})"
            )
        if dst_cfg["pyramid_grid_size"] != src_cfg["pyramid_grid_size"]:
            raise ValueError(
                f"Cannot change pyramid_grid_size on an agent with existing horizon_pyramid weights "
                f"(src={src_cfg['pyramid_grid_size']}, target={dst_cfg['pyramid_grid_size']})"
            )
    if src_cfg["use_macro_counterfactual"] and dst_cfg["use_macro_counterfactual"]:
        for ck in ("cf_planner_dim", "cf_rollout_steps", "cf_q_bins"):
            if dst_cfg[ck] != src_cfg[ck]:
                raise ValueError(
                    f"Cannot change {ck} on an agent with existing macro_cf_planner weights "
                    f"(src={src_cfg[ck]}, target={dst_cfg[ck]})"
                )
        for ck in ("cf_q_vmin", "cf_q_vmax"):
            if abs(float(dst_cfg[ck]) - float(src_cfg[ck])) > 1e-6:
                raise ValueError(
                    f"Cannot change {ck} on an agent with existing macro_cf_planner weights "
                    f"(src={src_cfg[ck]}, target={dst_cfg[ck]})"
                )

    additive_module_flags = (
        "use_nav_obs",
        "use_vq_radio",
        "use_voice_film",
        "use_macro_mingru",
        "use_macro_manager",
        "use_macro_radio",
        "use_visual_cross_attn",
        "use_audio_stem",
        "use_pixel_stem",
        "use_local_geo_skip",
        "use_slam_obs",
        "use_spatial_mem",
        "use_dir_move_head",
        "use_proprio_slip",
        "use_revisit_mem",
        "revisit_local_ring",
        "spatial_mem_local_ring",
        "use_armed_ego_compass",
        "use_armed_site_canon",
        "use_armed_site_mask",
        "use_grid_prop",
        "nav_split_tile_flags",
        "use_static_map_obs",
        "use_match_brief",
        "use_dynamic_map_planner",
        "use_aim_comp_move",
        "use_reload_head",
        "use_macro_option_film",
        "use_macro_move_film",
        "use_swm_sighting_mem",
        "swm_active_crop",
        "use_unit_bearing_enc",
        "armed_relative_nav",
        "use_callout_head",
        "use_horizon_pyramid",
        "use_macro_counterfactual",
    )
    for flag in additive_module_flags:
        if bool(src_cfg[flag]) and not bool(dst_cfg[flag]):
            raise ValueError(
                f"Cannot disable already-enabled module {flag}=True -> False in upgrade_agent_checkpoint"
            )

    added_modules = [f for f in additive_module_flags if (not bool(src_cfg[f]) and bool(dst_cfg[f]))]
    if not bool(src_cfg["use_spatial_wm"]) and bool(dst_cfg["use_spatial_wm"]) and not dst_cfg["strip_jepa_dyn"]:
        added_modules.append("use_spatial_wm")
    if dst_cfg["self_obs_dim"] > src_cfg["self_obs_dim"]:
        added_modules.append(f"self_obs_dim({src_cfg['self_obs_dim']}->{dst_cfg['self_obs_dim']})")
    if dst_cfg["token_dim"] > src_cfg["token_dim"]:
        added_modules.append(f"token_dim({src_cfg['token_dim']}->{dst_cfg['token_dim']})")
    if src_cfg["use_nav_obs"] and dst_cfg["nav_obs_dim"] > src_cfg["nav_obs_dim"]:
        added_modules.append(f"nav_obs_dim({src_cfg['nav_obs_dim']}->{dst_cfg['nav_obs_dim']})")
    if dst_cfg["num_aim_deltas"] > src_cfg["num_aim_deltas"]:
        added_modules.append(f"num_aim_deltas({src_cfg['num_aim_deltas']}->{dst_cfg['num_aim_deltas']})")
    if dst_cfg["num_stance_acts"] > src_cfg["num_stance_acts"]:
        added_modules.append(f"num_stance_acts({src_cfg['num_stance_acts']}->{dst_cfg['num_stance_acts']})")
    if src_cfg["use_callout_head"] and dst_cfg["num_callout_acts"] > src_cfg["num_callout_acts"]:
        added_modules.append(f"num_callout_acts({src_cfg['num_callout_acts']}->{dst_cfg['num_callout_acts']})")

    was_upgraded = bool(
        added_modules
        or (dst_cfg["strip_jepa_dyn"] != src_cfg["strip_jepa_dyn"])
        or (dst_cfg["clock_ratio"] != src_cfg["clock_ratio"])
        or (dst_cfg["visual_refresh_stride"] != src_cfg["visual_refresh_stride"])
        or (dst_cfg["use_spatial_wm"] != src_cfg["use_spatial_wm"])
        or (dst_cfg["strip_belief_ghost"] != src_cfg["strip_belief_ghost"])
        or (dst_cfg["use_move_mask"] != src_cfg["use_move_mask"])
        or (dst_cfg["comms_trained"] != src_cfg["comms_trained"])
    )
    upgraded = TactiSwarmAgent(**dst_cfg).to(resolved_device)
    upgraded.env_dynamic_movement = getattr(src_agent, "env_dynamic_movement", None)
    upgraded.env_realism_rules = getattr(src_agent, "env_realism_rules", None)
    if getattr(src_agent, "spatial_wm", None) is not None and getattr(upgraded, "spatial_wm", None) is not None:
        upgraded.spatial_wm.swm_sighting_clear_fov = bool(
            getattr(src_agent.spatial_wm, "swm_sighting_clear_fov", True)
        )
    src_sd = src_agent.state_dict()

    spliced_weight_keys: set[str] = set()
    spliced_tensors: dict[str, list[str]] = {}
    is_wc = bool(dst_cfg["use_world_core"])

    if is_wc:
        if dst_cfg["self_obs_dim"] > src_cfg["self_obs_dim"]:
            assert upgraded.stems is not None
            prop_lin = upgraded.stems.base_stems["proprio"]
            assert isinstance(prop_lin, nn.Linear)
            spliced_tensors["stems.base_stems.proprio.weight"] = _splice_named_input_blocks(
                prop_lin,
                src_sd["stems.base_stems.proprio.weight"],
                None,
                [("self_obs", int(src_cfg["self_obs_dim"]))],
                [("self_obs", int(dst_cfg["self_obs_dim"]))],
            )
            spliced_weight_keys.add("stems.base_stems.proprio.weight")
    elif _self_encoder_blocks(src_cfg) != _self_encoder_blocks(dst_cfg):
        se_linear = upgraded.self_encoder[0]
        assert isinstance(se_linear, nn.Linear)
        spliced_tensors["self_encoder.0.weight"] = _splice_named_input_blocks(
            se_linear,
            src_sd["self_encoder.0.weight"],
            src_sd.get("self_encoder.0.bias"),
            _self_encoder_blocks(src_cfg),
            _self_encoder_blocks(dst_cfg),
        )
        spliced_weight_keys.update({"self_encoder.0.weight", "self_encoder.0.bias"})

    if src_cfg["use_nav_obs"] and dst_cfg["nav_obs_dim"] > src_cfg["nav_obs_dim"]:
        if is_wc:
            assert upgraded.stems is not None
            nav_stem = upgraded.stems.base_stems["nav"]
            assert isinstance(nav_stem, NavBaseStem)
            nav_lin = nav_stem.encoder[0]
            assert isinstance(nav_lin, nn.Linear)
            nav_w_key = "stems.base_stems.nav.encoder.0.weight"
            nav_b_key = "stems.base_stems.nav.encoder.0.bias"
        else:
            assert upgraded.nav_encoder is not None
            nav_lin = upgraded.nav_encoder[0]
            assert isinstance(nav_lin, nn.Linear)
            nav_w_key = "nav_encoder.0.weight"
            nav_b_key = "nav_encoder.0.bias"
        spliced_tensors[nav_w_key] = _splice_named_input_blocks(
            nav_lin,
            src_sd[nav_w_key],
            src_sd.get(nav_b_key),
            [("nav_obs", int(src_cfg["nav_obs_dim"]))],
            [("nav_obs", int(dst_cfg["nav_obs_dim"]))],
        )
        spliced_weight_keys.update({nav_w_key, nav_b_key})

        if src_cfg["use_local_geo_skip"] and dst_cfg["use_local_geo_skip"]:
            assert upgraded.local_geo_skip is not None
            lgs_lin = upgraded.local_geo_skip[0]
            assert isinstance(lgs_lin, nn.Linear)
            lgs_w_key = "local_geo_skip.0.weight"
            lgs_b_key = "local_geo_skip.0.bias"
            spliced_tensors[lgs_w_key] = _splice_named_input_blocks(
                lgs_lin,
                src_sd[lgs_w_key],
                src_sd.get(lgs_b_key),
                [("nav_obs", int(src_cfg["nav_obs_dim"]))],
                [("nav_obs", int(dst_cfg["nav_obs_dim"]))],
            )
            spliced_weight_keys.update({lgs_w_key, lgs_b_key})

    if _entity_encoder_blocks(src_cfg) != _entity_encoder_blocks(dst_cfg):
        ent_lin = upgraded.entity_encoder[0]
        assert isinstance(ent_lin, nn.Linear)
        spliced_tensors["entity_encoder.0.weight"] = _splice_named_input_blocks(
            ent_lin,
            src_sd["entity_encoder.0.weight"],
            src_sd.get("entity_encoder.0.bias"),
            _entity_encoder_blocks(src_cfg),
            _entity_encoder_blocks(dst_cfg),
        )
        spliced_weight_keys.update({"entity_encoder.0.weight", "entity_encoder.0.bias"})

    if _actor_trunk_blocks(src_cfg) != _actor_trunk_blocks(dst_cfg):
        at_linear = upgraded.actor_trunk[0]
        assert isinstance(at_linear, nn.Linear)
        spliced_tensors["actor_trunk.0.weight"] = _splice_named_input_blocks(
            at_linear,
            src_sd["actor_trunk.0.weight"],
            src_sd.get("actor_trunk.0.bias"),
            _actor_trunk_blocks(src_cfg),
            _actor_trunk_blocks(dst_cfg),
        )
        spliced_weight_keys.update({"actor_trunk.0.weight", "actor_trunk.0.bias"})

    if src_cfg["use_macro_radio"] and dst_cfg["use_macro_radio"]:
        if _macro_radio_tx_blocks(src_cfg) != _macro_radio_tx_blocks(dst_cfg):
            assert upgraded.macro_radio is not None
            mr_tx_linear = upgraded.macro_radio.tx_encoder[0]
            assert isinstance(mr_tx_linear, nn.Linear)
            mr_prefix = "world_core.macro_radio" if is_wc else "macro_radio"
            w_key = f"{mr_prefix}.tx_encoder.0.weight"
            b_key = f"{mr_prefix}.tx_encoder.0.bias"
            spliced_tensors[w_key] = _splice_named_input_blocks(
                mr_tx_linear,
                src_sd[w_key],
                src_sd.get(b_key),
                _macro_radio_tx_blocks(src_cfg),
                _macro_radio_tx_blocks(dst_cfg),
            )
            spliced_weight_keys.update({w_key, b_key})

    if src_cfg["use_macro_manager"] and dst_cfg["use_macro_manager"]:
        if _macro_manager_blocks(src_cfg) != _macro_manager_blocks(dst_cfg):
            assert upgraded.macro_manager is not None
            mm_linear = upgraded.macro_manager.policy_net[0]
            assert isinstance(mm_linear, nn.Linear)
            spliced_tensors["macro_manager.policy_net.0.weight"] = _splice_named_input_blocks(
                mm_linear,
                src_sd["macro_manager.policy_net.0.weight"],
                src_sd.get("macro_manager.policy_net.0.bias"),
                _macro_manager_blocks(src_cfg),
                _macro_manager_blocks(dst_cfg),
            )
            spliced_weight_keys.update(
                {"macro_manager.policy_net.0.weight", "macro_manager.policy_net.0.bias"}
            )

    if src_cfg["use_horizon_pyramid"] and dst_cfg["use_horizon_pyramid"]:
        if _pyramid_bottleneck_blocks(src_cfg) != _pyramid_bottleneck_blocks(dst_cfg):
            assert upgraded.horizon_pyramid_bottleneck is not None
            pb_linear = upgraded.horizon_pyramid_bottleneck.encoder[0]
            assert isinstance(pb_linear, nn.Linear)
            spliced_tensors["horizon_pyramid_bottleneck.encoder.0.weight"] = _splice_named_input_blocks(
                pb_linear,
                src_sd["horizon_pyramid_bottleneck.encoder.0.weight"],
                src_sd.get("horizon_pyramid_bottleneck.encoder.0.bias"),
                _pyramid_bottleneck_blocks(src_cfg),
                _pyramid_bottleneck_blocks(dst_cfg),
            )
            spliced_weight_keys.update(
                {
                    "horizon_pyramid_bottleneck.encoder.0.weight",
                    "horizon_pyramid_bottleneck.encoder.0.bias",
                }
            )

    if src_cfg["use_macro_counterfactual"] and dst_cfg["use_macro_counterfactual"]:
        if _cf_planner_blocks(src_cfg) != _cf_planner_blocks(dst_cfg):
            assert upgraded.macro_cf_planner is not None
            cf_linear = upgraded.macro_cf_planner.state_enc[0]
            assert isinstance(cf_linear, nn.Linear)
            spliced_tensors["macro_cf_planner.state_enc.0.weight"] = _splice_named_input_blocks(
                cf_linear,
                src_sd["macro_cf_planner.state_enc.0.weight"],
                src_sd.get("macro_cf_planner.state_enc.0.bias"),
                _cf_planner_blocks(src_cfg),
                _cf_planner_blocks(dst_cfg),
            )
            spliced_weight_keys.update(
                {
                    "macro_cf_planner.state_enc.0.weight",
                    "macro_cf_planner.state_enc.0.bias",
                }
            )

    if dst_cfg["num_aim_deltas"] > src_cfg["num_aim_deltas"]:
        src_na = int(src_cfg["num_aim_deltas"])
        dst_na = int(dst_cfg["num_aim_deltas"])
        with torch.no_grad():
            src_w = src_sd["aim_head.weight"].to(
                device=upgraded.aim_head.weight.device, dtype=upgraded.aim_head.weight.dtype
            )
            upgraded.aim_head.weight.zero_()
            upgraded.aim_head.weight[:src_na].copy_(src_w)
            if upgraded.aim_head.bias is not None:
                upgraded.aim_head.bias.fill_(float(fine_aim_init_bias))
                src_b = src_sd.get("aim_head.bias")
                if src_b is not None:
                    upgraded.aim_head.bias[:src_na].copy_(
                        src_b.to(device=upgraded.aim_head.bias.device, dtype=upgraded.aim_head.bias.dtype)
                    )
        spliced_tensors["aim_head.weight"] = [f"rows(0:{src_na})<-src", f"rows({src_na}:{dst_na})<-zero"]
        spliced_tensors["aim_head.bias"] = [
            f"rows(0:{src_na})<-src",
            f"rows({src_na}:{dst_na})<-{float(fine_aim_init_bias):g}",
        ]
        spliced_weight_keys.update({"aim_head.weight", "aim_head.bias"})

    if dst_cfg["num_stance_acts"] > src_cfg["num_stance_acts"]:
        src_ns = int(src_cfg["num_stance_acts"])
        dst_ns = int(dst_cfg["num_stance_acts"])
        with torch.no_grad():
            src_w = src_sd["stance_head.weight"].to(
                device=upgraded.stance_head.weight.device, dtype=upgraded.stance_head.weight.dtype
            )
            upgraded.stance_head.weight.zero_()
            upgraded.stance_head.weight[:src_ns].copy_(src_w)
            if upgraded.stance_head.bias is not None:
                upgraded.stance_head.bias.fill_(float(cqb_stance_init_bias))
                src_b = src_sd.get("stance_head.bias")
                if src_b is not None:
                    upgraded.stance_head.bias[:src_ns].copy_(
                        src_b.to(device=upgraded.stance_head.bias.device, dtype=upgraded.stance_head.bias.dtype)
                    )
        spliced_tensors["stance_head.weight"] = [f"rows(0:{src_ns})<-src", f"rows({src_ns}:{dst_ns})<-zero"]
        spliced_tensors["stance_head.bias"] = [
            f"rows(0:{src_ns})<-src",
            f"rows({src_ns}:{dst_ns})<-{float(cqb_stance_init_bias):g}",
        ]
        spliced_weight_keys.update({"stance_head.weight", "stance_head.bias"})

    if src_cfg["use_callout_head"] and dst_cfg["use_callout_head"] and dst_cfg["num_callout_acts"] > src_cfg["num_callout_acts"]:
        src_nc = int(src_cfg["num_callout_acts"])
        dst_nc = int(dst_cfg["num_callout_acts"])
        assert upgraded.callout_head is not None
        with torch.no_grad():
            src_w = src_sd["callout_head.weight"].to(
                device=upgraded.callout_head.weight.device, dtype=upgraded.callout_head.weight.dtype
            )
            upgraded.callout_head.weight.zero_()
            upgraded.callout_head.weight[:src_nc].copy_(src_w)
            if upgraded.callout_head.bias is not None:
                upgraded.callout_head.bias.fill_(float(callout_init_bias))
                src_b = src_sd.get("callout_head.bias")
                if src_b is not None:
                    upgraded.callout_head.bias[:src_nc].copy_(
                        src_b.to(device=upgraded.callout_head.bias.device, dtype=upgraded.callout_head.bias.dtype)
                    )
        spliced_tensors["callout_head.weight"] = [f"rows(0:{src_nc})<-src", f"rows({src_nc}:{dst_nc})<-zero"]
        spliced_tensors["callout_head.bias"] = [
            f"rows(0:{src_nc})<-src",
            f"rows({src_nc}:{dst_nc})<-{float(callout_init_bias):g}",
        ]
        spliced_weight_keys.update({"callout_head.weight", "callout_head.bias"})
        if upgraded.call_kind_emb is not None and "call_kind_emb.weight" in src_sd:
            with torch.no_grad():
                upgraded.call_kind_emb.weight.zero_()
                upgraded.call_kind_emb.weight[:src_nc].copy_(
                    src_sd["call_kind_emb.weight"].to(
                        device=upgraded.call_kind_emb.weight.device,
                        dtype=upgraded.call_kind_emb.weight.dtype,
                    )
                )
            spliced_weight_keys.add("call_kind_emb.weight")
        if upgraded.call_listener_head is not None and "call_listener_head.weight" in src_sd:
            with torch.no_grad():
                upgraded.call_listener_head.weight.zero_()
                upgraded.call_listener_head.weight[:src_nc].copy_(
                    src_sd["call_listener_head.weight"].to(
                        device=upgraded.call_listener_head.weight.device,
                        dtype=upgraded.call_listener_head.weight.dtype,
                    )
                )
                if upgraded.call_listener_head.bias is not None:
                    upgraded.call_listener_head.bias.zero_()
                    src_lb = src_sd.get("call_listener_head.bias")
                    if src_lb is not None:
                        upgraded.call_listener_head.bias[:src_nc].copy_(
                            src_lb.to(
                                device=upgraded.call_listener_head.bias.device,
                                dtype=upgraded.call_listener_head.bias.dtype,
                            )
                        )
            spliced_weight_keys.update({"call_listener_head.weight", "call_listener_head.bias"})

    if (
        src_cfg["use_revisit_mem"]
        and not src_cfg["revisit_local_ring"]
        and dst_cfg["revisit_local_ring"]
    ):
        assert upgraded.revisit_mem is not None
        rm_lin = upgraded.revisit_mem.read_net[0]
        assert isinstance(rm_lin, nn.Linear)
        w_key = "revisit_mem.read_net.0.weight"
        src_w = src_sd[w_key]
        md = int(upgraded.revisit_mem.mem_dim)
        old_n = 25
        new_n = 49
        if tuple(src_w.shape) != (int(rm_lin.out_features), old_n * md + 8):
            raise RuntimeError(f"Unexpected {w_key} shape during 5x5->7x7 upgrade: {tuple(src_w.shape)}")
        with torch.no_grad():
            rm_lin.weight.zero_()
            src_t = src_w.to(device=rm_lin.weight.device, dtype=rm_lin.weight.dtype)
            for c in range(md):
                src_base = c * old_n
                dst_base = c * new_n
                for r_old, r_new in enumerate(REVISIT_MEM_5X5_TO_7X7_IDX):
                    for k_old, k_new in enumerate(REVISIT_MEM_5X5_TO_7X7_IDX):
                        rm_lin.weight[:, dst_base + r_new * 7 + k_new].copy_(
                            src_t[:, src_base + r_old * 5 + k_old]
                        )
            rm_lin.weight[:, md * new_n :].copy_(src_t[:, md * old_n :])
        spliced_weight_keys.add(w_key)
        spliced_tensors[w_key] = [
            f"remap(5x5->7x7 x{md} ch)",
            "new(+/-2m cols)<-zero",
            f"global[{md * new_n}:{md * new_n + 8}]<-src[{md * old_n}:{md * old_n + 8}]",
        ]

    if (
        src_cfg["use_spatial_mem"]
        and not src_cfg["spatial_mem_local_ring"]
        and dst_cfg["spatial_mem_local_ring"]
    ):
        assert upgraded.spatial_mem is not None
        sm_lin = upgraded.spatial_mem.read_net[0]
        assert isinstance(sm_lin, nn.Linear)
        w_key = "spatial_mem.read_net.0.weight"
        src_w = src_sd[w_key]
        md = int(upgraded.spatial_mem.mem_dim)
        old_n = 25
        new_n = 49
        glob_dim = 2 * md
        if tuple(src_w.shape) != (int(sm_lin.out_features), old_n * md + glob_dim):
            raise RuntimeError(f"Unexpected {w_key} shape during 5x5->7x7 upgrade: {tuple(src_w.shape)}")
        with torch.no_grad():
            sm_lin.weight.zero_()
            src_t = src_w.to(device=sm_lin.weight.device, dtype=sm_lin.weight.dtype)
            for c in range(md):
                src_base = c * old_n
                dst_base = c * new_n
                for r_old, r_new in enumerate(SPATIAL_MEM_5X5_TO_7X7_IDX):
                    for k_old, k_new in enumerate(SPATIAL_MEM_5X5_TO_7X7_IDX):
                        sm_lin.weight[:, dst_base + r_new * 7 + k_new].copy_(
                            src_t[:, src_base + r_old * 5 + k_old]
                        )
            sm_lin.weight[:, md * new_n :].copy_(src_t[:, md * old_n :])
        spliced_weight_keys.add(w_key)
        spliced_tensors[w_key] = [
            f"remap(5x5->7x7 x{md} ch)",
            "new(+/-2m cols)<-zero",
            f"global[{md * new_n}:{md * new_n + glob_dim}]<-src[{md * old_n}:{md * old_n + glob_dim}]",
        ]

    # Copy all matching unchanged tensors strictly.
    dst_after_splice = upgraded.state_dict()
    for k, v in src_sd.items():
        if k in spliced_weight_keys:
            continue
        if (
            dst_cfg["strip_jepa_dyn"]
            and not src_cfg["strip_jepa_dyn"]
            and (k.startswith("jepa.dyn_") or k.startswith("world_core.jepa_dyn."))
        ):
            continue
        if (not dst_cfg["use_spatial_wm"] or dst_cfg["strip_jepa_dyn"]) and k.startswith("spatial_wm."):
            continue
        if dst_cfg["strip_belief_ghost"] and not src_cfg["strip_belief_ghost"] and k.startswith("jepa.belief_ghost_head."):
            continue
        if dst_cfg["strip_pyramid_decoders"] and not src_cfg["strip_pyramid_decoders"] and k.startswith("horizon_pyramid_decoders."):
            continue
        if dst_cfg["strip_cf_decoders"] and not src_cfg["strip_cf_decoders"] and k.startswith("macro_cf_decoders."):
            continue
        if k not in dst_after_splice:
            raise RuntimeError(f"Unexpected source state_dict key during checkpoint upgrade: {k}")
        if tuple(dst_after_splice[k].shape) != tuple(v.shape):
            raise RuntimeError(
                f"Shape mismatch on unspliced key {k}: src={tuple(v.shape)} vs dst={tuple(dst_after_splice[k].shape)}"
            )
        dst_after_splice[k] = v.to(device=dst_after_splice[k].device, dtype=dst_after_splice[k].dtype)

    upgraded.load_state_dict(dst_after_splice, strict=True)

    # Single-Zero Boundary initializations for newly attached modules:
    with torch.no_grad():
        if is_wc and not src_cfg["use_nav_obs"] and dst_cfg["use_nav_obs"]:
            assert upgraded.stems is not None
            nav_stem = upgraded.stems.base_stems["nav"]
            assert isinstance(nav_stem, NavBaseStem)
            nn.init.zeros_(nav_stem.proj.weight)

        if not src_cfg["use_vq_radio"] and dst_cfg["use_vq_radio"]:
            assert upgraded.vq_radio is not None
            _layer_init(upgraded.vq_radio.rx_out, std=0.1, bias_const=0.0)
            nn.init.zeros_(upgraded.vq_radio.rx_norm.weight)
            nn.init.zeros_(upgraded.vq_radio.rx_norm.bias)

        if not src_cfg["armed_relative_nav"] and dst_cfg["armed_relative_nav"]:
            assert upgraded.armed_nav_proj is not None
            nn.init.zeros_(upgraded.armed_nav_proj.weight)

        if not src_cfg["nav_split_tile_flags"] and dst_cfg["nav_split_tile_flags"]:
            assert upgraded.nav_door_proj is not None
            nn.init.zeros_(upgraded.nav_door_proj.weight)

        if not src_cfg["use_armed_ego_compass"] and dst_cfg["use_armed_ego_compass"]:
            assert upgraded.armed_compass_proj is not None
            nn.init.zeros_(upgraded.armed_compass_proj.weight)

        if not src_cfg["use_macro_option_film"] and dst_cfg["use_macro_option_film"]:
            assert upgraded.macro_option_film is not None
            nn.init.zeros_(upgraded.macro_option_film.weight)

        if not src_cfg["use_macro_move_film"] and dst_cfg["use_macro_move_film"]:
            assert upgraded.macro_move_film is not None
            nn.init.zeros_(upgraded.macro_move_film.weight)

        if not src_cfg["use_swm_sighting_mem"] and dst_cfg["use_swm_sighting_mem"]:
            if upgraded.spatial_wm is not None and upgraded.spatial_wm.occ_sighting_out is not None:
                nn.init.zeros_(upgraded.spatial_wm.occ_sighting_out.weight)

        if not src_cfg["use_grid_prop"] and dst_cfg["use_grid_prop"]:
            assert upgraded.grid_prop is not None
            nn.init.zeros_(upgraded.grid_prop.read_net[2].weight)

        if not src_cfg["use_callout_head"] and dst_cfg["use_callout_head"]:
            assert upgraded.callout_head is not None
            nn.init.zeros_(upgraded.callout_head.weight)
            if upgraded.callout_head.bias is not None:
                upgraded.callout_head.bias.fill_(float(callout_init_bias))
                upgraded.callout_head.bias[0] = 0.0
            spliced_tensors["callout_head.weight"] = ["rows(all)<-zero"]
            spliced_tensors["callout_head.bias"] = ["row(0)<-0", f"rows(1:)<-{float(callout_init_bias):g}"]
            if upgraded.call_kind_emb is not None:
                nn.init.zeros_(upgraded.call_kind_emb.weight)
                spliced_tensors["call_kind_emb.weight"] = ["rows(all)<-zero"]
            if upgraded.call_listener_head is not None:
                _layer_init(upgraded.call_listener_head, std=0.01)
                spliced_tensors["call_listener_head.weight"] = ["rows(all)<-orth(0.01)"]

        if not src_cfg["use_macro_radio"] and dst_cfg["use_macro_radio"]:
            assert upgraded.macro_radio is not None
            rx_last = upgraded.macro_radio.rx_proj[-1]
            assert isinstance(rx_last, nn.Linear)
            _layer_init(rx_last, std=0.1, bias_const=0.0)

        if not src_cfg["use_reload_head"] and dst_cfg["use_reload_head"]:
            assert upgraded.reload_head is not None
            nn.init.zeros_(upgraded.reload_head.weight)
            if upgraded.reload_head.bias is not None:
                upgraded.reload_head.bias[0] = 0.0
                upgraded.reload_head.bias[1] = DEFAULT_RELOAD_INIT_BIAS
                upgraded.reload_head.bias[2] = DEFAULT_RELOAD_INIT_BIAS
            spliced_tensors["reload_head.weight"] = ["rows(all)<-zero"]
            spliced_tensors["reload_head.bias"] = [
                "row(0)<-0",
                f"rows(1:)<-{DEFAULT_RELOAD_INIT_BIAS:g}",
            ]

    upgraded.train(src_agent.training)
    report: dict[str, Any] = {
        "upgraded": was_upgraded,
        "added_modules": added_modules,
        "spliced_tensors": spliced_tensors,
    }
    if return_report:
        return upgraded, report
    return upgraded


def upgrade_critic_checkpoint(
    src_critic: CTDECritic,
    *,
    self_obs_dim: int | None = None,
    macro_ctx_dim: int | None = None,
    device: str | torch.device | None = None,
    armed_relative_nav: bool | None = None,
    value_hlgauss: bool | None = None,
) -> CTDECritic:
    """Function-preserving ``self_obs_dim`` / ``macro_ctx_dim`` widening for ``CTDECritic`` on ``--resume``.

    ``armed_relative_nav=True`` also attaches the zero-initialised armed-nav projection (never removes it).
    ``value_hlgauss=True`` attaches the HL-Gauss round_win head (never removes it), warm-started by
    ``CTDECritic.init_hlgauss_head`` from the scalar round_win head: values match to ~1e-3 at step 0
    while ``|v| <= 1`` and ``vn_std[0]`` is about 0.45 (``combat_c3e_s43``); a much wider return
    spread truncates the warm-start Gaussian at the range edge and moves values near +-1 more.
    """
    if device is None:
        first_param = next(src_critic.parameters(), None)
        resolved_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    cfg = src_critic.config_dict()
    src_so = int(cfg["self_obs_dim"])
    src_mc = int(cfg.get("macro_ctx_dim", 0))
    target_so = int(src_so if self_obs_dim is None else self_obs_dim)
    target_mc = int(src_mc if macro_ctx_dim is None else macro_ctx_dim)
    if target_so < src_so:
        raise ValueError(
            f"Cannot shrink CTDECritic self_obs_dim from {src_so} to {target_so}"
        )
    if target_mc < src_mc:
        raise ValueError(
            f"Cannot shrink CTDECritic macro_ctx_dim from {src_mc} to {target_mc}"
        )
    dst_cfg = dict(cfg)
    dst_cfg["self_obs_dim"] = target_so
    dst_cfg["macro_ctx_dim"] = target_mc
    src_arn = bool(cfg.get("armed_relative_nav", False))
    if armed_relative_nav is not None:
        if src_arn and not bool(armed_relative_nav):
            raise ValueError("Cannot remove CTDECritic armed_relative_nav in upgrade_critic_checkpoint")
        dst_cfg["armed_relative_nav"] = bool(armed_relative_nav)
    src_hlg = bool(cfg.get("value_hlgauss", False))
    if value_hlgauss is not None:
        if src_hlg and not bool(value_hlgauss):
            raise ValueError("Cannot remove CTDECritic value_hlgauss in upgrade_critic_checkpoint")
        dst_cfg["value_hlgauss"] = bool(value_hlgauss)
    upgraded = CTDECritic(**dst_cfg).to(resolved_device)
    src_sd = src_critic.state_dict()
    dst_sd = upgraded.state_dict()

    did_splice = (int(cfg["critic_version"]) >= 2 and target_so > src_so) or (target_mc > src_mc)
    if did_splice:
        def _critic_blocks(c: Mapping[str, Any]) -> list[tuple[str, int]]:
            if int(c["critic_version"]) == 1:
                blks = [
                    ("global_state", int(c["global_state_dim"])),
                    ("h_t", int(c["d_model"])),
                    ("rule_card", int(c["rule_card_dim"])),
                ]
            else:
                blks = [
                    ("global_state", int(c["global_state_dim"])),
                    ("self_obs", int(c["self_obs_dim"])),
                    ("alive", 1),
                    ("h_t", int(c["d_model"])),
                    ("z_social", int(c["social_dim"])),
                    ("rule_card", int(c["rule_card_dim"])),
                ]
                if int(c["critic_version"]) == 3:
                    blks.append(("critic_map", int(c["critic_map_dim"])))
                    if bool(c.get("armed_geo_agg", False)):
                        blks.append(("armed_geo_agg", ARMED_GEO_AGG_DIM))
            mc_d = int(c.get("macro_ctx_dim", 0))
            if mc_d > 0:
                blks.append(("macro_ctx", mc_d))
            return blks

        c_linear = upgraded.net[0]
        assert isinstance(c_linear, nn.Linear)
        _splice_named_input_blocks(
            c_linear,
            src_sd["net.0.weight"],
            src_sd.get("net.0.bias"),
            _critic_blocks(cfg),
            _critic_blocks(dst_cfg),
        )
        dst_sd["net.0.weight"] = c_linear.weight.detach()
        if c_linear.bias is not None:
            dst_sd["net.0.bias"] = c_linear.bias.detach()

    for k, v in src_sd.items():
        if k in ("net.0.weight", "net.0.bias") and did_splice:
            continue
        dst_sd[k] = v.to(device=dst_sd[k].device, dtype=dst_sd[k].dtype)

    upgraded.load_state_dict(dst_sd, strict=True)
    if upgraded.value_hlgauss and not src_hlg:
        upgraded.init_hlgauss_head()
    upgraded.train(src_critic.training)
    return upgraded


def _resolve_payload_swm_sighting_clear_fov(payload: Mapping[str, Any]) -> bool | None:
    """Resolve persisted ``swm_sighting_clear_fov`` from payload metadata (belief_config > train_config)."""
    b_cfg = payload.get("belief_config")
    if isinstance(b_cfg, Mapping) and "swm_sighting_clear_fov" in b_cfg:
        return bool(b_cfg["swm_sighting_clear_fov"])
    tc_raw = payload.get("train_config")
    if isinstance(tc_raw, Mapping) and "swm_sighting_clear_fov" in tc_raw:
        return bool(tc_raw["swm_sighting_clear_fov"])
    return None


def build_agent_from_payload(
    payload: dict[str, Any], device: str | torch.device = "cpu"
) -> TactiSwarmAgent:
    """Build ``TactiSwarmAgent`` from an already-unpickled checkpoint payload.

    Keeps backward-compatible config defaults; shared by ``load_agent`` and
    ``load_checkpoint`` so each unpickles the ``.pt`` file exactly once.
    """
    cfg = dict(payload.get("agent_config", payload.get("config", {})))
    # Filter only recognized constructor kwargs for forward/backward compatibility.
    valid_keys = {
        "self_obs_dim",
        "num_rays",
        "ray_feat_dim",
        "token_dim",
        "rule_card_dim",
        "d_model",
        "num_heads",
        "attn_dim",
        "num_attn_layers",
        "ffn_dim",
        "phys_dim",
        "team_dim",
        "opp_dim",
        "dyn_hidden",
        "num_ghosts",
        "use_jepa",
        "use_vq_radio",
        "use_voice_film",
        "tactic_dim",
        "use_stance_mask",
        "multiscale_mingru",
        "use_nav_obs",
        "nav_obs_dim",
        "strip_jepa_dyn",
        "use_macro_mingru",
        "macro_dim",
        "use_macro_manager",
        "use_macro_radio",
        "use_world_core",
        "action_embed_dim",
        "action_encoder_norm",
        "clock_ratio",
        "use_visual_cross_attn",
        "use_audio_stem",
        "use_pixel_stem",
        "visual_refresh_stride",
        "audio_dim",
        "audio_ears",
        "use_spatial_wm",
        "spatial_wm_grid",
        "strip_belief_ghost",
        "ego_move_frame",
        "use_local_geo_skip",
        "use_structured_rays",
        "use_slam_obs",
        "use_spatial_mem",
        "use_move_mask",
        "num_aim_deltas",
        "use_dir_move_head",
        "use_proprio_slip",
        "use_revisit_mem",
        "revisit_local_ring",
        "spatial_mem_local_ring",
        "use_armed_ego_compass",
        "use_armed_site_canon",
        "use_armed_site_mask",
        "use_grid_prop",
        "nav_split_tile_flags",
        "use_static_map_obs",
        "static_map_pool_mode",
        "use_match_brief",
        "use_dynamic_map_planner",
        "use_aim_comp_move",
        "use_reload_head",
        "use_macro_option_film",
        "use_macro_move_film",
        "use_swm_sighting_mem",
        "swm_active_crop",
        "swm_sighting_use_static",
        "swm_sighting_channels",
        "use_unit_bearing_enc",
        "num_stance_acts",
        "armed_relative_nav",
        "use_callout_head",
        "num_callout_acts",
        "comms_trained",
        "use_horizon_pyramid",
        "pyramid_dim",
        "pyramid_grid_size",
        "strip_pyramid_decoders",
        "use_macro_counterfactual",
        "cf_planner_dim",
        "cf_rollout_steps",
        "cf_q_bins",
        "cf_q_vmin",
        "cf_q_vmax",
        "strip_cf_decoders",
    }
    filtered = {k: v for k, v in cfg.items() if k in valid_keys}
    for _sk in ("swm_sighting_use_static", "swm_sighting_channels"):
        if filtered.get(_sk, None) is None:
            filtered.pop(_sk, None)
    state_dict = payload.get("agent_state_dict", payload.get("state_dict"))
    # Infer legacy 11-ch/24-ch sighting CNN shape when older checkpoints omit these config keys.
    if (
        isinstance(state_dict, Mapping)
        and "spatial_wm.occ_sighting_in.weight_cec" in state_dict
        and ("swm_sighting_use_static" not in filtered or "swm_sighting_channels" not in filtered)
    ):
        _w_cec = state_dict["spatial_wm.occ_sighting_in.weight_cec"]
        filtered.setdefault("swm_sighting_use_static", int(_w_cec.shape[1]) == 6 + SWM_SIGHTING_GRID_CHANNELS)
        filtered.setdefault("swm_sighting_channels", int(_w_cec.shape[0]))
    agent = TactiSwarmAgent(**filtered).to(device)
    # Legacy checkpoints saved before #329 carry subgoal_manager.* / subgoal_compass_skip.* weights;
    # strip them on load while keeping strict=True for every remaining parameter.
    if isinstance(state_dict, Mapping) and any(
        k.startswith(("subgoal_manager.", "subgoal_compass_skip.")) for k in state_dict
    ):
        state_dict = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith(("subgoal_manager.", "subgoal_compass_skip."))
        }
    # Legacy checkpoints saved before win_roll_head lack these two zero-init residual tensors;
    # synthesize exact zeros so existing checkpoints load bit-identically while keeping strict=True
    # for every other parameter.
    if isinstance(state_dict, Mapping) and agent.macro_cf_planner is not None:
        win_roll_keys = (
            "macro_cf_planner.win_roll_head.weight",
            "macro_cf_planner.win_roll_head.bias",
        )
        missing_wr = [k for k in win_roll_keys if k not in state_dict]
        if missing_wr:
            state_dict = dict(state_dict)
            if "macro_cf_planner.win_roll_head.weight" not in state_dict:
                w = agent.macro_cf_planner.win_roll_head.weight
                state_dict["macro_cf_planner.win_roll_head.weight"] = torch.zeros_like(w)
            if "macro_cf_planner.win_roll_head.bias" not in state_dict:
                b = agent.macro_cf_planner.win_roll_head.bias
                state_dict["macro_cf_planner.win_roll_head.bias"] = torch.zeros_like(b)
    agent.load_state_dict(state_dict, strict=True)
    if getattr(agent, "spatial_wm", None) is not None:
        cf = _resolve_payload_swm_sighting_clear_fov(payload)
        if cf is not None:
            agent.spatial_wm.swm_sighting_clear_fov = cf
    agent.eval()
    return agent


def build_critic_from_payload(
    payload: dict[str, Any], device: str | torch.device = "cpu"
) -> CTDECritic | None:
    """Build the optional training-only ``CTDECritic`` from an already-unpickled payload.

    Returns ``None`` when the checkpoint holds no critic weights.
    """
    if payload.get("critic_state_dict") is None:
        return None
    c_cfg = dict(payload.get("critic_config") or {})
    valid_critic_keys = {
        "global_state_dim",
        "d_model",
        "rule_card_dim",
        "hidden_dim",
        "num_rew_comps",
        "critic_version",
        "self_obs_dim",
        "social_dim",
        "use_value_norm",
        "vn_beta",
        "vn_std_floor",
        "critic_map_dim",
        "macro_ctx_dim",
        "armed_geo_agg",
        "armed_relative_nav",
        "value_hlgauss",
    }
    c_filtered = {k: v for k, v in c_cfg.items() if k in valid_critic_keys}
    c_filtered.setdefault("critic_version", 1)
    c_filtered.setdefault("use_value_norm", False)
    critic = CTDECritic(**c_filtered).to(device)
    critic.load_state_dict(payload["critic_state_dict"], strict=True)
    return critic


def load_agent(path: str | Path, device: str | torch.device = "cpu") -> TactiSwarmAgent:
    """Load deployed ``TactiSwarmAgent`` with backward-compatible config defaults."""
    # Unpickle onto CPU first so checkpoints carrying optimizer state never allocate Adam moments on GPU.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return build_agent_from_payload(payload, device=device)


def compute_belief_grid_oob_mask(
    grid_size: int,
    map_w: float | int,
    map_h: float | int,
    *,
    device: torch.device | str | None = None,
    active_crop: bool = False,
) -> torch.Tensor:
    """Return bool mask ``(grid_size * grid_size,)`` marking cells strictly outside ``[0, map_w) x [0, map_h)``."""
    g = int(grid_size)
    if active_crop:
        return torch.zeros((g * g,), device=device, dtype=torch.bool)
    cell_m = float(MAP_W) / float(g)
    xs = torch.arange(g, device=device, dtype=torch.float32) * cell_m
    ys = torch.arange(g, device=device, dtype=torch.float32) * cell_m
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return ((gx >= float(map_w)) | (gy >= float(map_h))).reshape(-1)


def compute_honest_clear_fov_mask_np(
    self_obs: np.ndarray,
    ray_obs: np.ndarray,
    solid_mask: np.ndarray | None = None,
    *,
    grid_size: int = 16,
    fov_deg: float = 100.0,
    vision_range: float | None = None,
    env_dims: np.ndarray | float | int | None = None,
    active_crop: bool = False,
) -> np.ndarray:
    """Pure Honest-View NumPy port of ``ray_obs`` 5-point cell clear-FOV check (zero privileged state).

    Args:
        self_obs: ``(B, self_obs_dim)`` ego observations for alive/team agents.
        ray_obs: ``(B, NUM_RAYS, ray_feat_dim)`` normalized ray distances in ``[..., 0]``.
        solid_mask: optional ``(G*G,)`` or ``(B, G*G)`` bool permanently solid/OOB mask.
        env_dims: optional per-env active map edge length (m) when ``active_crop=True`` (default ``OBS_POS_SCALE``).
        active_crop: if True, sample cells over ``[0, env_dim)^2`` instead of padded ``[0, MAP_W)^2``.
    Returns:
        ``(B, G*G)`` bool mask where all 5 interior cell points (4 quadrants + center) are clearly visible.
    """
    so = np.asarray(self_obs, dtype=np.float32)
    ro = np.asarray(ray_obs, dtype=np.float32)
    if so.ndim == 1:
        so = so[None, :]
        ro = ro[None, :, :]
    bsz = so.shape[0]
    g = int(grid_size)
    n_cells = g * g
    if bsz == 0:
        return np.zeros((0, n_cells), dtype=bool)
    g_base = np.arange(g, dtype=np.float32)
    gy_b, gx_b = np.meshgrid(g_base, g_base, indexing="ij")
    gx_f = gx_b.reshape(-1)
    gy_f = gy_b.reshape(-1)
    offs = ((0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
    ego_x = so[:, 0] * float(OBS_POS_SCALE)
    ego_y = so[:, 1] * float(OBS_POS_SCALE)
    if active_crop:
        ed_np = _normalize_env_dims_np(env_dims, (bsz,))
        dim_m = (
            np.full((bsz,), np.float32(OBS_POS_SCALE), dtype=np.float32)
            if ed_np is None
            else np.clip(ed_np.reshape(bsz), np.float32(1.0), np.float32(MAP_W))
        )
        cm = (dim_m / np.float32(g))[:, None]
        pts_ux = np.concatenate([gx_f + ox for ox, _ in offs], axis=0)[None, :]
        pts_uy = np.concatenate([gy_f + oy for _, oy in offs], axis=0)[None, :]
        dx = pts_ux * cm - ego_x[:, None]
        dy = pts_uy * cm - ego_y[:, None]
    else:
        cell_m = float(MAP_W) / float(g)
        pts_x = np.concatenate([(gx_f + ox) * cell_m for ox, _ in offs], axis=0)  # (5*C,)
        pts_y = np.concatenate([(gy_f + oy) * cell_m for _, oy in offs], axis=0)
        dx = pts_x[None, :] - ego_x[:, None]
        dy = pts_y[None, :] - ego_y[:, None]
    ca = so[:, 4]
    sa = so[:, 5]
    is_scout = (so[:, 12] > 0.5).astype(np.float32) if so.shape[-1] > 12 else np.zeros(bsz, dtype=np.float32)
    base_fov = float(fov_deg) if float(fov_deg) > 1.0 else 100.0
    eff_fov_rad = np.clip(base_fov + 20.0 * is_scout, 10.0, 360.0) * (math.pi / 180.0)
    is_blind = (so[:, 40] > 0.0) if so.shape[-1] > 40 else np.zeros(bsz, dtype=bool)
    base_vr = float(SPATIAL_WM_VISION_RANGE if vision_range is None else vision_range)
    eff_vr = np.where(is_blind, 3.0, base_vr).astype(np.float32)

    dist = np.hypot(dx, dy)
    fwd = dx * ca[:, None] + dy * sa[:, None]
    lat = -dx * sa[:, None] + dy * ca[:, None]
    ang = np.arctan2(lat, fwd)
    n_rays = ro.shape[1]
    u = (ang / eff_fov_rad[:, None] + 0.5) * float(n_rays - 1)
    u_lo = np.clip(np.floor(u).astype(np.int64), 0, n_rays - 1)
    u_hi = np.clip(np.ceil(u).astype(np.int64), 0, n_rays - 1)
    ray_dist_m = ro[:, :, 0] * eff_vr[:, None]
    rows = np.arange(bsz)[:, None]
    rd_min = np.minimum(ray_dist_m[rows, u_lo], ray_dist_m[rows, u_hi])
    pt_clear = (
        (fwd > 0.0)
        & (u >= 0.5)
        & (u <= float(n_rays - 1) - 0.5)
        & ((dist + 0.35) < rd_min)
        & (~is_blind[:, None])
    )
    clr = pt_clear.reshape(bsz, 5, n_cells).all(axis=1)
    if solid_mask is not None:
        sm = np.asarray(solid_mask, dtype=bool)
        if sm.ndim == 1 and sm.shape[0] == n_cells:
            clr = clr & (~sm[None, :])
        elif sm.ndim == 2 and sm.shape == (bsz, n_cells):
            clr = clr & (~sm)
        else:
            raise ValueError(
                f"solid_mask must have shape ({n_cells},) or ({bsz}, {n_cells}), got {sm.shape}"
            )
    return clr


@torch.no_grad()
def compute_static_solid_grid_torch(
    static_tiles: torch.Tensor,
    grid_size: int = 16,
    *,
    block_low_cover_clear: bool = False,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    active_crop: bool = False,
) -> torch.Tensor:
    """Layer-1 visibility adapter: pool ``static_tiles`` ``(..., H, W)`` uint8 into ``(..., G*G)`` bool.

    Strictly static pre-breach terrain (zero privileged state). By default returns cells where
    every tile is ``TILE_WALL | TILE_THIN_COVER``. When ``block_low_cover_clear=True``, also
    blocks any cell containing a ``TILE_LOW_COVER`` tile (same-cell protection; pair with
    ``low_cover_dil`` on ``compute_honest_clear_fov_mask_torch`` for full down-range low-cover
    shadow protection, since ``ray_obs`` passes through low cover while enemy LOS checks
    ``low_cover_occludes_z`` against prone silhouettes). When ``active_crop=True``, crops each
    sample to ``[0, env_dim)^2`` (default ``OBS_POS_SCALE`` = 64 m) before pooling to ``G x G``.
    """
    g = int(grid_size)
    if static_tiles.ndim < 2:
        raise ValueError(f"static_tiles must have at least 2 dims (..., H, W), got {tuple(static_tiles.shape)}")
    lead = static_tiles.shape[:-2]
    h_map, w_map = int(static_tiles.shape[-2]), int(static_tiles.shape[-1])
    if active_crop:
        flat_n = int(math.prod(lead)) if lead else 1
        if flat_n == 0:
            return torch.zeros((*lead, g * g), dtype=torch.bool, device=static_tiles.device)
        st_f = static_tiles.reshape(flat_n, h_map, w_map)
        dim_i = _resolve_active_crop_dims(env_dims, lead, g, h_map, w_map, st_f.device)
        uniq_dims = dim_i.unique().tolist()
        if len(uniq_dims) == 1:
            di = int(uniq_dims[0])
            return compute_static_solid_grid_torch(
                st_f[:, :di, :di], grid_size=g, block_low_cover_clear=block_low_cover_clear
            ).reshape(*lead, g * g)
        out = torch.empty((flat_n, g * g), dtype=torch.bool, device=st_f.device)
        for d in uniq_dims:
            di = int(d)
            mask = dim_i == di
            out[mask] = compute_static_solid_grid_torch(
                st_f[mask, :di, :di], grid_size=g, block_low_cover_clear=block_low_cover_clear
            )
        return out.reshape(*lead, g * g)
    if h_map % g != 0 or w_map % g != 0:
        raise ValueError(f"static_tiles spatial dims {(h_map, w_map)} must be divisible by grid_size={g}")
    ch, cw = h_map // g, w_map // g
    perm_idx = (*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 1, len(lead) + 3)
    perm_solid = (static_tiles == TILE_WALL) | (static_tiles == TILE_THIN_COVER)
    solid_g = (
        perm_solid.view(*lead, g, ch, g, cw)
        .permute(*perm_idx)
        .reshape(*lead, g * g, ch * cw)
        .all(dim=-1)
    )
    if block_low_cover_clear:
        has_lc_g = (
            (static_tiles == TILE_LOW_COVER)
            .view(*lead, g, ch, g, cw)
            .permute(*perm_idx)
            .reshape(*lead, g * g, ch * cw)
            .any(dim=-1)
        )
        return solid_g | has_lc_g
    return solid_g


@torch.no_grad()
def compute_low_cover_dilated_torch(static_tiles: torch.Tensor, *, t_chunk: int = 8) -> torch.Tensor:
    """Layer-1 visibility adapter: 3x3-dilated bool ``TILE_LOW_COVER`` mask ``(..., H, W)`` (zero privileged state).

    Chunked along the leading axis for 4D ``(T, E, H, W)`` inputs to bound transient float32 VRAM.
    Pair with ``compute_honest_clear_fov_mask_torch``'s 112-ray x 64-step (2.0 m) shadow cast:
    guarantees no 1 m x 1 m tile is skipped even on a 45-deg corner graze out to ~52 m at 100 deg
    FOV (~44 m for 120 deg scout, ~39 m for 135 deg randomized scout; rare grazing misses remain
    possible beyond that range, and the march caps cleanly at 128.0 m).
    """
    lead = static_tiles.shape[:-2]
    h_map, w_map = int(static_tiles.shape[-2]), int(static_tiles.shape[-1])
    if static_tiles.ndim == 4:
        t_len, n_envs = int(lead[0]), int(lead[1])
        out = torch.zeros((t_len, n_envs, h_map, w_map), dtype=torch.bool, device=static_tiles.device)
        step = max(1, int(t_chunk))
        for t0 in range(0, t_len, step):
            t1 = min(t_len, t0 + step)
            lc_c = (static_tiles[t0:t1] == TILE_LOW_COVER).to(dtype=torch.float32).reshape(-1, 1, h_map, w_map)
            out[t0:t1] = (F.max_pool2d(lc_c, kernel_size=3, stride=1, padding=1) > 0.5).reshape(
                t1 - t0, n_envs, h_map, w_map
            )
        return out
    lc_f = (static_tiles == TILE_LOW_COVER).to(dtype=torch.float32).reshape(-1, 1, h_map, w_map)
    return (F.max_pool2d(lc_f, kernel_size=3, stride=1, padding=1) > 0.5).reshape(*lead, h_map, w_map)


@torch.no_grad()
def compute_honest_clear_fov_mask_torch(
    self_obs: torch.Tensor,
    ray_obs: torch.Tensor,
    solid_mask: torch.Tensor | None = None,
    *,
    grid_size: int = 16,
    fov_deg: float | torch.Tensor = 100.0,
    vision_range: float | torch.Tensor | None = None,
    low_cover_dil: torch.Tensor | None = None,
    low_cover_env_idx: torch.Tensor | None = None,
    low_cover_time_idx: torch.Tensor | None = None,
    apply_prone_conceal_cap: bool = False,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    active_crop: bool = False,
    t_chunk: int = 8,
) -> torch.Tensor:
    """Strict Honest-View PyTorch mirror of ``compute_honest_clear_fov_mask_np`` (zero privileged state).

    Accepts ``(B, D)`` / ``(B, R, F)`` or ``(T, B, D)`` / ``(T, B, R, F)`` tensors (chunking along
    ``T`` to bound peak VRAM). Returns ``(B, G*G)`` or ``(T, B, G*G)`` bool mask where all 5
    interior cell points (center + 4 quadrant centers) lie cleanly inside the agent's own ray cone.

    When ``low_cover_dil`` (from ``compute_low_cover_dilated_torch``, shape ``(E, H, W)`` or
    ``(T, E, H, W)`` with optional ``low_cover_env_idx`` ``(B,)``) is supplied, runs a single
    vectorized 112-ray x 64-step (2.0 m) low-cover shadow cast so down-range cells hidden behind
    low cover (e.g., prone enemy behind a sandbag in an adjacent cell, or prone viewer behind
    low cover) are never marked clear for erasing. When ``apply_prone_conceal_cap=True`` and
    ``vision_range < DEFAULT_VISION_RANGE``, also caps clear erasing to
    ``0.45 * min(eff_vr, max(ray_dist_m))`` to stay conservative under slew blur and match
    ``ts_target_spot_range`` prone concealment.
    """
    g = int(grid_size)
    n_cells = g * g
    dev = self_obs.device
    if self_obs.ndim == 3:
        t_len, bsz, _ = self_obs.shape
        out = torch.zeros((t_len, bsz, n_cells), dtype=torch.bool, device=dev)
        if t_len == 0 or bsz == 0:
            return out
        # Bound (tc * bsz, 112, 64) transient int32/fp32 VRAM while cutting 4D low_cover_dil loop count:
        # B=640 -> tc=2 (~1.76x faster vs tc=1, +258 MB transient), B=320 -> tc=4.
        step = (
            max(1, min(int(t_chunk), max(1, 1280 // max(bsz, 1))))
            if (low_cover_dil is not None)
            else max(1, int(t_chunk))
        )
        for t0 in range(0, t_len, step):
            t1 = min(t_len, t0 + step)
            tc = t1 - t0
            sm_c: torch.Tensor | None = None
            if solid_mask is not None:
                if solid_mask.ndim == 1:
                    sm_c = solid_mask
                elif solid_mask.ndim == 2 and solid_mask.shape == (g, g):
                    sm_c = solid_mask.reshape(n_cells)
                elif solid_mask.ndim == 2:
                    sm_c = solid_mask.unsqueeze(0).expand(tc, -1, -1).reshape(tc * bsz, -1)
                elif solid_mask.ndim == 3:
                    sm_c = solid_mask[t0:t1].reshape(tc * bsz, -1)
                else:
                    raise ValueError(f"solid_mask must be 1D/2D/3D, got {tuple(solid_mask.shape)}")
            fov_c: float | torch.Tensor = (
                fov_deg[t0:t1].reshape(tc * bsz)
                if (isinstance(fov_deg, torch.Tensor) and fov_deg.ndim == 2)
                else (
                    fov_deg
                    if (isinstance(fov_deg, torch.Tensor) and fov_deg.ndim == 1 and fov_deg.numel() == 1)
                    else (
                        fov_deg.unsqueeze(0).expand(tc, -1).reshape(tc * bsz)
                        if (isinstance(fov_deg, torch.Tensor) and fov_deg.ndim == 1)
                        else fov_deg
                    )
                )
            )
            vr_c: float | torch.Tensor | None = (
                vision_range[t0:t1].reshape(tc * bsz)
                if (isinstance(vision_range, torch.Tensor) and vision_range.ndim == 2)
                else (
                    vision_range
                    if (isinstance(vision_range, torch.Tensor) and vision_range.ndim == 1 and vision_range.numel() == 1)
                    else (
                        vision_range.unsqueeze(0).expand(tc, -1).reshape(tc * bsz)
                        if (isinstance(vision_range, torch.Tensor) and vision_range.ndim == 1)
                        else vision_range
                    )
                )
            )
            lc_c: torch.Tensor | None = None
            lc_e_c: torch.Tensor | None = low_cover_env_idx
            lc_t_c: torch.Tensor | None = None
            if low_cover_dil is not None:
                if low_cover_dil.ndim == 4:
                    n_envs_lc_c = int(low_cover_dil.shape[1])
                    if tc == 1:
                        lc_c = low_cover_dil[t0]
                    else:
                        lc_c = low_cover_dil[t0:t1]
                        lc_t_c = torch.arange(tc, device=dev, dtype=torch.int32).unsqueeze(1).expand(tc, bsz).reshape(tc * bsz)
                        if low_cover_env_idx is not None:
                            lc_e_c = low_cover_env_idx.to(device=dev, dtype=torch.int32).unsqueeze(0).expand(tc, bsz).reshape(tc * bsz)
                        elif n_envs_lc_c == bsz:
                            lc_e_c = torch.arange(bsz, device=dev, dtype=torch.int32).unsqueeze(0).expand(tc, bsz).reshape(tc * bsz)
                        elif n_envs_lc_c == 1:
                            lc_e_c = torch.zeros(tc * bsz, device=dev, dtype=torch.int32)
                        else:
                            raise ValueError(
                                f"low_cover_dil env dim {n_envs_lc_c} != batch {bsz}; pass low_cover_env_idx"
                            )
                elif low_cover_dil.ndim == 3:
                    n_envs_lc_c = int(low_cover_dil.shape[0])
                    lc_c = low_cover_dil
                    if tc > 1:
                        if low_cover_env_idx is not None:
                            lc_e_c = low_cover_env_idx.to(device=dev, dtype=torch.int32).unsqueeze(0).expand(tc, bsz).reshape(tc * bsz)
                        elif n_envs_lc_c == bsz:
                            lc_e_c = torch.arange(bsz, device=dev, dtype=torch.int32).unsqueeze(0).expand(tc, bsz).reshape(tc * bsz)
                        elif n_envs_lc_c == 1:
                            lc_e_c = torch.zeros(tc * bsz, device=dev, dtype=torch.int32)
                        else:
                            raise ValueError(
                                f"low_cover_dil env dim {n_envs_lc_c} != batch {bsz}; pass low_cover_env_idx"
                            )
                else:
                    raise ValueError(f"low_cover_dil must be 3D (E,H,W) or 4D (T,E,H,W), got {tuple(low_cover_dil.shape)}")
            ed_c: torch.Tensor | np.ndarray | float | int | None = None
            if active_crop and env_dims is not None:
                ed_all = _normalize_env_dims_torch(env_dims, (t_len, bsz), device=dev)
                if ed_all is not None:
                    ed_c = ed_all[t0:t1].reshape(tc * bsz)
            out[t0:t1] = compute_honest_clear_fov_mask_torch(
                self_obs[t0:t1].reshape(tc * bsz, self_obs.shape[-1]),
                ray_obs[t0:t1].reshape(tc * bsz, ray_obs.shape[-2], ray_obs.shape[-1]),
                sm_c,
                grid_size=g,
                fov_deg=fov_c,
                vision_range=vr_c,
                low_cover_dil=lc_c,
                low_cover_env_idx=lc_e_c,
                low_cover_time_idx=lc_t_c,
                apply_prone_conceal_cap=apply_prone_conceal_cap,
                env_dims=ed_c,
                active_crop=active_crop,
            ).reshape(tc, bsz, n_cells)
        return out

    so = self_obs.to(device=dev, dtype=torch.float32)
    ro = ray_obs.to(device=dev, dtype=torch.float32)
    if so.ndim == 1:
        so = so.unsqueeze(0)
        ro = ro.unsqueeze(0)
    bsz = int(so.shape[0])
    if bsz == 0 or ro.ndim != 3 or int(ro.shape[1]) == 0 or int(ro.shape[2]) == 0:
        return torch.zeros((bsz, n_cells), dtype=torch.bool, device=dev)

    g_base = torch.arange(g, device=dev, dtype=torch.float32)
    gy_b, gx_b = torch.meshgrid(g_base, g_base, indexing="ij")
    gx_f = gx_b.reshape(-1)
    gy_f = gy_b.reshape(-1)
    offs = ((0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
    ego_x = so[:, 0] * float(OBS_POS_SCALE)
    ego_y = so[:, 1] * float(OBS_POS_SCALE)
    dim_m_lc: torch.Tensor | None = None
    if active_crop:
        ed_t = _normalize_env_dims_torch(env_dims, (bsz,), device=dev)
        dim_m_lc = (
            torch.full((bsz,), float(OBS_POS_SCALE), device=dev, dtype=torch.float32)
            if ed_t is None
            else ed_t.reshape(bsz).to(dtype=torch.float32).clamp(1.0, float(MAP_W))
        )
        cm_t = (dim_m_lc / float(g)).unsqueeze(1)
        pts_ux = torch.cat([gx_f + ox for ox, _ in offs], dim=0).unsqueeze(0)
        pts_uy = torch.cat([gy_f + oy for _, oy in offs], dim=0).unsqueeze(0)
        dx = pts_ux * cm_t - ego_x.unsqueeze(1)
        dy = pts_uy * cm_t - ego_y.unsqueeze(1)
    else:
        cell_m = float(MAP_W) / float(g)
        pts_x = torch.cat([(gx_f + ox) * cell_m for ox, _ in offs], dim=0)  # (5*C,)
        pts_y = torch.cat([(gy_f + oy) * cell_m for _, oy in offs], dim=0)
        dx = pts_x.unsqueeze(0) - ego_x.unsqueeze(1)
        dy = pts_y.unsqueeze(0) - ego_y.unsqueeze(1)
    ca = so[:, 4]
    sa = so[:, 5]
    is_scout = (
        (so[:, 12] > 0.5).to(dtype=torch.float32)
        if so.shape[-1] > 12
        else torch.zeros(bsz, device=dev, dtype=torch.float32)
    )
    if isinstance(fov_deg, torch.Tensor):
        fov_t = fov_deg.to(device=dev, dtype=torch.float32).reshape(-1)
        if fov_t.numel() == 1:
            fov_t = fov_t.expand(bsz)
        elif fov_t.shape[0] != bsz:
            raise ValueError(f"fov_deg tensor must have 1 or {bsz} elements, got {tuple(fov_deg.shape)}")
        base_fov_t = torch.where(fov_t > 1.0, fov_t, torch.full_like(fov_t, 100.0))
    else:
        bf_s = float(fov_deg) if float(fov_deg) > 1.0 else 100.0
        base_fov_t = torch.full((bsz,), bf_s, device=dev, dtype=torch.float32)
    eff_fov_rad = (base_fov_t + 20.0 * is_scout).clamp(10.0, 360.0) * (math.pi / 180.0)

    is_blind = (
        (so[:, 40] > 0.0) if so.shape[-1] > 40 else torch.zeros(bsz, device=dev, dtype=torch.bool)
    )
    if vision_range is None:
        base_vr_t = torch.full((bsz,), float(SPATIAL_WM_VISION_RANGE), device=dev, dtype=torch.float32)
    elif isinstance(vision_range, torch.Tensor):
        vr_t = vision_range.to(device=dev, dtype=torch.float32).reshape(-1)
        if vr_t.numel() == 1:
            base_vr_t = vr_t.expand(bsz)
        elif vr_t.shape[0] == bsz:
            base_vr_t = vr_t
        else:
            raise ValueError(
                f"vision_range tensor must have 1 or {bsz} elements, got {tuple(vision_range.shape)}"
            )
    else:
        base_vr_t = torch.full((bsz,), float(vision_range), device=dev, dtype=torch.float32)
    eff_vr = torch.where(is_blind, torch.full_like(base_vr_t, 3.0), base_vr_t)

    dist = torch.hypot(dx, dy)
    fwd = dx * ca.unsqueeze(1) + dy * sa.unsqueeze(1)
    lat = -dx * sa.unsqueeze(1) + dy * ca.unsqueeze(1)
    ang = torch.atan2(lat, fwd)
    n_rays = int(ro.shape[1])
    u = (ang / eff_fov_rad.unsqueeze(1) + 0.5) * float(n_rays - 1)
    u_lo = torch.floor(u).long().clamp(0, n_rays - 1)
    u_hi = torch.ceil(u).long().clamp(0, n_rays - 1)
    ray_dist_m = ro[:, :, 0] * eff_vr.unsqueeze(1)
    rd_min = torch.minimum(torch.gather(ray_dist_m, 1, u_lo), torch.gather(ray_dist_m, 1, u_hi))
    if apply_prone_conceal_cap:
        eff_vr_obs = torch.minimum(eff_vr, ray_dist_m.max(dim=1).values)
        prone_cap = torch.where(base_vr_t < float(DEFAULT_VISION_RANGE), 0.45 * eff_vr_obs, eff_vr)
        rd_min = torch.minimum(rd_min, prone_cap.unsqueeze(1))
    if low_cover_dil is not None:
        if low_cover_dil.ndim == 4:
            if low_cover_time_idx is None:
                raise ValueError("4D low_cover_dil requires low_cover_time_idx")
            n_envs_lc = int(low_cover_dil.shape[1])
            t_idx_lc = low_cover_time_idx.to(device=dev, dtype=torch.int32).reshape(bsz)
        elif low_cover_dil.ndim == 3:
            n_envs_lc = int(low_cover_dil.shape[0])
            t_idx_lc = None
        else:
            raise ValueError(f"low_cover_dil must be (E, H, W) or (T, E, H, W) for 2D self_obs, got {tuple(low_cover_dil.shape)}")
        n_rays_lc = 112
        step_m = 2.0
        n_steps_lc = 64  # covers up to 128.0 m exact sentinel cap
        h_lc, w_lc = int(low_cover_dil.shape[-2]), int(low_cover_dil.shape[-1])
        lc_dev = low_cover_dil.to(device=dev, dtype=torch.bool)
        if low_cover_env_idx is not None:
            e_idx = low_cover_env_idx.to(device=dev, dtype=torch.int32).reshape(bsz)
        elif n_envs_lc == bsz:
            e_idx = torch.arange(bsz, device=dev, dtype=torch.int32)
        elif n_envs_lc == 1:
            e_idx = torch.zeros(bsz, device=dev, dtype=torch.int32)
        else:
            raise ValueError(
                f"low_cover_dil env dim {n_envs_lc} != batch {bsz}; pass low_cover_env_idx"
            )
        rel_lc = (
            torch.arange(n_rays_lc, device=dev, dtype=torch.float32) / float(n_rays_lc - 1) - 0.5
        ).unsqueeze(0) * eff_fov_rad.unsqueeze(1)
        cr_lc, sr_lc = torch.cos(rel_lc), torch.sin(rel_lc)
        ux_lc = ca.unsqueeze(1) * cr_lc - sa.unsqueeze(1) * sr_lc
        uy_lc = sa.unsqueeze(1) * cr_lc + ca.unsqueeze(1) * sr_lc
        dk = torch.arange(1, n_steps_lc + 1, device=dev, dtype=torch.float32) * step_m
        sx_f = ego_x[:, None, None] + ux_lc[:, :, None] * dk[None, None, :]
        sy_f = ego_y[:, None, None] + uy_lc[:, :, None] * dk[None, None, :]
        lim_x_lc = (
            torch.clamp(dim_m_lc, max=float(w_lc)).view(bsz, 1, 1)
            if dim_m_lc is not None
            else float(w_lc)
        )
        lim_y_lc = (
            torch.clamp(dim_m_lc, max=float(h_lc)).view(bsz, 1, 1)
            if dim_m_lc is not None
            else float(h_lc)
        )
        in_b = (sx_f >= 0.0) & (sx_f < lim_x_lc) & (sy_f >= 0.0) & (sy_f < lim_y_lc)
        sx_i = sx_f.to(torch.int32).clamp(0, w_lc - 1)
        sy_i = sy_f.to(torch.int32).clamp(0, h_lc - 1)
        lc_hit = (
            lc_dev[t_idx_lc[:, None, None], e_idx[:, None, None], sy_i, sx_i]
            if t_idx_lc is not None
            else lc_dev[e_idx[:, None, None], sy_i, sx_i]
        )
        hits_lc = in_b & lc_hit
        d_grid = torch.where(
            hits_lc,
            dk[None, None, :],
            torch.full_like(hits_lc, float(n_steps_lc) * step_m + step_m, dtype=torch.float32),
        )
        d_lc_ray = (d_grid.min(dim=-1).values - step_m).clamp_min(0.0)
        u_lc = (ang / eff_fov_rad.unsqueeze(1) + 0.5) * float(n_rays_lc - 1)
        u_lc_lo = torch.floor(u_lc).long().clamp(0, n_rays_lc - 1)
        u_lc_hi = torch.ceil(u_lc).long().clamp(0, n_rays_lc - 1)
        d_lc_min = torch.minimum(torch.gather(d_lc_ray, 1, u_lc_lo), torch.gather(d_lc_ray, 1, u_lc_hi))
        rd_min = torch.minimum(rd_min, d_lc_min)
    pt_clear = (
        (fwd > 0.0)
        & (u >= 0.5)
        & (u <= float(n_rays - 1) - 0.5)
        & ((dist + 0.35) < rd_min)
        & (~is_blind.unsqueeze(1))
    )
    clr = pt_clear.reshape(bsz, 5, n_cells).all(dim=1)
    if solid_mask is not None:
        sm = solid_mask.to(device=dev, dtype=torch.bool)
        if sm.ndim == 2 and sm.shape == (g, g):
            sm = sm.reshape(n_cells)
        elif sm.ndim == 3 and sm.shape == (bsz, g, g):
            sm = sm.reshape(bsz, n_cells)
        if sm.ndim == 1 and sm.shape[0] == n_cells:
            clr = clr & (~sm.unsqueeze(0))
        elif sm.ndim == 2 and sm.shape == (bsz, n_cells):
            clr = clr & (~sm)
        else:
            raise ValueError(
                f"solid_mask must have shape ({n_cells},) or ({bsz}, {n_cells}), got {tuple(solid_mask.shape)}"
            )
    return clr


def pool_team_occupancy_belief(
    probs_team: torch.Tensor,
    any_prob_team: torch.Tensor,
    *,
    clear_fov_mask: torch.Tensor | None = None,
    fov_attenuation: float = 0.10,
) -> tuple[torch.Tensor, float, float]:
    """Pool alive teammates' masked occupancy probabilities without renormalizing away FOV dimming.

    Callers implementing team-union FOV dimming (RFC §5.2) should pass a single ``(C,)``
    union mask ``clear_fov_mask`` across alive teammates (a per-agent ``(K, C)`` mask
    averages dimmed and undimmed teammates instead of dimming any cell seen by the team).

    Returns ``(display_p [C], residual_mass, team_any)`` where:
      - ``raw_team = mean_i(probs_i * w_fov)``, ``w_fov in {fov_attenuation, 1.0}``
      - ``residual_mass = clamp(raw_team.sum(), 0, 1)``
      - ``display_p = raw_team * mean_i(any_prob_i)`` (never divided back up by ``residual_mass``!)
      - ``team_any = clamp(display_p.sum(), 0, 1)``
    """
    if probs_team.ndim != 2 or probs_team.shape[0] == 0:
        n_cells = int(probs_team.shape[-1]) if probs_team.ndim >= 1 else 0
        return probs_team.new_zeros((n_cells,), dtype=torch.float32), 0.0, 0.0
    any_flat = any_prob_team.float().reshape(-1)
    if int(any_flat.numel()) != int(probs_team.shape[0]):
        raise ValueError(
            f"any_prob_team length ({any_flat.numel()}) must match probs_team rows ({probs_team.shape[0]})"
        )
    p = probs_team.float()
    if clear_fov_mask is not None:
        cf = clear_fov_mask.to(device=p.device, dtype=torch.bool)
        if cf.ndim == 1:
            cf = cf.unsqueeze(0)
        w = torch.where(cf, p.new_full((), float(fov_attenuation)), p.new_full((), 1.0))
        p = p * w
    raw_team = p.mean(dim=0)
    residual_mass = float(raw_team.sum().clamp(0.0, 1.0).item())
    mean_any = any_flat.mean().clamp(0.0, 1.0)
    display_p = raw_team * mean_any
    team_any = float(display_p.sum().clamp(0.0, 1.0).item())
    return display_p, residual_mass, team_any


def build_belief_head_from_payload(
    payload: Mapping[str, Any],
    *,
    agent: TactiSwarmAgent | None = None,
    device: str | torch.device = "cpu",
) -> SpatialWorldModelHead | None:
    """Return ``agent.spatial_wm`` if present, else construct an ``occ_only`` sidecar head from ``payload``."""
    cf_persisted = _resolve_payload_swm_sighting_clear_fov(payload)
    if agent is not None and getattr(agent, "spatial_wm", None) is not None:
        if cf_persisted is not None:
            agent.spatial_wm.swm_sighting_clear_fov = cf_persisted
        return agent.spatial_wm
    b_cfg = payload.get("belief_config")
    b_sd = payload.get("belief_state_dict")
    if not (isinstance(b_cfg, Mapping) and isinstance(b_sd, Mapping) and b_sd):
        return None
    sg_static_default = SWM_SIGHTING_DEFAULT_USE_STATIC
    sg_ch_default = SWM_SIGHTING_DEFAULT_CHANNELS
    _b_st_raw = b_cfg.get("swm_sighting_use_static")
    _b_ch_raw = b_cfg.get("swm_sighting_channels")
    if "occ_sighting_in.weight_cec" in b_sd and (
        _b_st_raw is None or _b_ch_raw is None
    ):
        _w_cec = b_sd["occ_sighting_in.weight_cec"]
        sg_static_default = int(_w_cec.shape[1]) == 6 + SWM_SIGHTING_GRID_CHANNELS
        sg_ch_default = int(_w_cec.shape[0])
    head = SpatialWorldModelHead(
        d_model=int(b_cfg.get("d_model", getattr(agent, "d_model", 128))),
        phys_dim=int(b_cfg.get("phys_dim", getattr(agent, "phys_dim", 32))),
        opp_dim=int(b_cfg.get("opp_dim", getattr(agent, "opp_dim", 24))),
        grid_size=int(b_cfg.get("grid_size", 16)),
        use_slam_obs=bool(b_cfg.get("use_slam_obs", False)),
        use_spatial_mem=bool(b_cfg.get("use_spatial_mem", False)),
        use_swm_sighting_mem=bool(b_cfg.get("use_swm_sighting_mem", False)),
        swm_active_crop=bool(b_cfg.get("swm_active_crop", False)),
        swm_sighting_clear_fov=True if cf_persisted is None else cf_persisted,
        swm_sighting_use_static=sg_static_default if _b_st_raw is None else bool(_b_st_raw),
        swm_sighting_channels=sg_ch_default if _b_ch_raw is None else int(_b_ch_raw),
        occ_only=True,
    ).to(device)
    head.load_state_dict(dict(b_sd), strict=True)
    head.eval()
    return head


def classify_belief_ghost_source(
    agent: Any,
    belief_head: Any = None,
    train_config: Mapping[str, Any] | None = None,
    *,
    ignore_spatial_wm: bool = False,
) -> str:
    """Classify the active belief-ghost source without trusting ``agent_config['use_spatial_wm']``.

    Returns one of: ``'spatial_wm'``, ``'legacy_stale'``, ``'legacy_trained'``, ``'stripped'``.
    Pass ``ignore_spatial_wm=True`` when classifying the legacy ``jepa.belief_ghost_head``
    scored by ``jepa_quality`` even on checkpoints that still retain ``agent.spatial_wm``.
    """
    if not ignore_spatial_wm and (
        belief_head is not None or getattr(agent, "spatial_wm", None) is not None
    ):
        return "spatial_wm"
    jepa = getattr(agent, "jepa", None)
    if bool(getattr(agent, "strip_belief_ghost", False)) or jepa is None or getattr(jepa, "belief_ghost_head", None) is None:
        return "stripped"
    tc = train_config if isinstance(train_config, Mapping) else {}
    raw_swm = tc.get("use_spatial_wm_resolved")
    if raw_swm is None:
        raw_swm = tc.get("use_spatial_wm")
    is_spatial = bool(raw_swm)
    raw_bw = tc.get("belief_weight")
    eff_bw = (0.0 if is_spatial else 0.25) if raw_bw is None else float(raw_bw)
    if is_spatial or eff_bw == 0.0:
        return "legacy_stale"
    return "legacy_trained"


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    load_critic: bool = False,
    *,
    load_optimizer: bool = False,
) -> dict[str, Any]:
    """Load full checkpoint payload including ``agent``, optional ``critic``, ``belief_head``, ``step``, and ``meta``.

    Unpickles the ``.pt`` file exactly once (``load_agent`` is not re-invoked on the path).
    When ``load_optimizer=True``, also returns CPU-resident ``optimizer_state_dict``,
    ``optimizer_param_meta``, and ``grad_scaler_state_dict`` (``None`` on legacy checkpoints).
    """
    # Unpickle onto CPU first so Adam moments never allocate VRAM on eval/inference/init-from loads.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    agent = build_agent_from_payload(payload, device=device)
    belief_head = build_belief_head_from_payload(payload, agent=agent, device=device)
    critic: CTDECritic | None = build_critic_from_payload(payload, device=device) if load_critic else None
    out: dict[str, Any] = {
        "agent": agent,
        "belief_head": belief_head,
        "critic": critic,
        "train_config": payload.get("train_config", {}),
        "step": int(payload.get("step", 0)),
        "meta": payload.get("meta", {}),
        "is_bc_cache": bool("bc_cache_key" in payload and "bc_summary" in payload),
    }
    if load_optimizer:
        out["optimizer_state_dict"] = payload.get("optimizer_state_dict")
        out["optimizer_param_meta"] = payload.get("optimizer_param_meta")
        out["grad_scaler_state_dict"] = payload.get("grad_scaler_state_dict")
    return out


class SquadPolicyWrapper:
    """Stateful ``src.metrics`` / PFSP-compatible squad wrapper around ``TactiSwarmAgent``.

    Exposes ``.reset(n_envs, team_size)``, ``.reset_envs(done_mask)``, and
    ``.act_batch(obs, team, team_size) -> (move, aim, act)`` so any trained checkpoint plugs
    directly into ``src.metrics.evaluate_matchup`` and ``run_teammate_mask_ablation``.
    """

    def __init__(
        self,
        agent: TactiSwarmAgent,
        device: str | torch.device = "cpu",
        deterministic: bool = False,
        voice_film: VoiceFiLMParams | None = None,
        *,
        use_amp: bool = False,
        track_radio_codes: bool = True,
        radio_mode: str = "normal",
        radio_perm_seed: int = 0,
        radio_shuffle_groups: Sequence[tuple[slice, int]] | None = None,
        temperature: float = 1.0,
        compile_model: bool = False,
        ammo_cqb: bool | None = None,
        sensor_jam_p: float = 0.0,
        sensor_jam_seed: int = 0,
    ) -> None:
        if radio_mode not in ("normal", "blackout", "shuffled"):
            raise ValueError(
                f"radio_mode must be one of 'normal', 'blackout', 'shuffled', got {radio_mode!r}"
            )
        self.agent = agent.to(device).eval()
        self.device = torch.device(device)
        self.deterministic = deterministic
        # CT-4 Sensor-Jammed Probe (opt-in, eval only): each tick, each agent's ray stem output is
        # dropped with probability ``sensor_jam_p`` (post-encoder, via ``drop_base_stems``) and each
        # visible-enemy / sound token is hidden with the same probability. 0.0 = off (default).
        self.sensor_jam_p = float(sensor_jam_p)
        if not math.isfinite(self.sensor_jam_p) or not (0.0 <= self.sensor_jam_p <= 1.0):
            raise ValueError(f"sensor_jam_p must be in [0.0, 1.0], got {sensor_jam_p}")
        if self.sensor_jam_p > 0.0 and not bool(getattr(agent, "use_world_core", False)):
            raise ValueError(
                "sensor_jam_p > 0 needs TactiSwarmAgent(use_world_core=True): only WorldCore stems "
                "support post-encoder ray dropout (drop_base_stems); zeroing raw ray_obs would "
                "encode a 0 m wall instead of a missing sensor"
            )
        self.sensor_jam_seed = int(sensor_jam_seed)
        self._jam_gen: torch.Generator | None = None
        if self.sensor_jam_p > 0.0:
            self._jam_gen = torch.Generator(device=self.device).manual_seed(self.sensor_jam_seed * 7919 + 13)
        self.temperature = float(temperature)
        self.ammo_cqb: bool | None = None if ammo_cqb is None else bool(ammo_cqb)
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
        self.compile_model = bool(compile_model) and self.device.type == "cuda" and hasattr(torch, "compile")
        self._compiled_act_fn: Any = None
        if self.compile_model:
            cached_fn = getattr(self.agent, "_compiled_act_fn_cache", None)
            if cached_fn is None:
                cached_fn = torch.compile(self.agent.act, mode="default")
                setattr(self.agent, "_compiled_act_fn_cache", cached_fn)
            self._compiled_act_fn = cached_fn
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.track_radio_codes = bool(track_radio_codes)
        self.radio_mode = str(radio_mode)
        self.radio_perm_seed = int(radio_perm_seed)
        self._radio_shuffle_groups: tuple[tuple[slice, int], ...] | None = (
            tuple((sl, int(g_seed)) for sl, g_seed in radio_shuffle_groups)
            if radio_shuffle_groups is not None
            else None
        )
        self._radio_perm_gen = torch.Generator(device="cpu").manual_seed(self.radio_perm_seed * 997 + 17)
        self._radio_group_gens: list[torch.Generator] | None = (
            [torch.Generator(device="cpu").manual_seed(int(g_seed) * 997 + 17) for _, g_seed in self._radio_shuffle_groups]
            if self._radio_shuffle_groups is not None
            else None
        )
        self.n_envs: int = 0
        self.team_size: int = 0
        self.state: AgentState | None = None
        self.voice_film: VoiceFiLMParams | None = (
            voice_film.to(self.device).detach() if voice_film is not None else None
        )
        self.radio_bus: RadioBusState | None = None
        self.macro_radio_bus: MacroRadioBusState | None = None
        self.last_radio_codes: np.ndarray | None = None
        self.last_callouts: np.ndarray | None = None
        self.last_reloads: np.ndarray | None = None
        # Opt-in: keep the agent's last raw forward output (``h_t``, ``z_team``, ...) so offline
        # probes can rebuild the training critic's inputs from the exact forward pass that chose
        # the actions. Off by default; never changes actions.
        self.capture_last_out: bool = False
        self.last_out: dict[str, Any] | None = None
        self._staging_key: tuple[int, int, int, int, int, int, str] | None = None
        self._staging: dict[str, Any] | None = None
        self._pending_event: Any = None

    def _get_cuda_staging(
        self,
        cap_envs: int,
        team_size: int,
        so_dim: int,
        tok_dim: int,
        rc_dim: int,
        nav_dim: int,
        tm_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Lazily allocate pinned host + GPU staging buffers (grows monotonically up to ``n_envs``)."""
        cur_cap = max(int(cap_envs), int(self.n_envs))
        key = (cur_cap, int(team_size), int(so_dim), int(tok_dim), int(rc_dim), int(nav_dim), str(tm_dtype))
        if (
            self._staging is not None
            and self._staging_key is not None
            and self._staging_key[0] >= cap_envs
            and self._staging_key[1:] == key[1:]
        ):
            return self._staging

        def _pair(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
            pin = torch.empty(shape, dtype=dtype, pin_memory=True)
            gpu = torch.empty(shape, dtype=dtype, device=self.device)
            return pin, pin.numpy(), gpu

        st: dict[str, Any] = {}
        st["pin_so"], st["pin_so_np"], st["gpu_so"] = _pair((cur_cap, team_size, so_dim), torch.float32)
        st["pin_ro"], st["pin_ro_np"], st["gpu_ro"] = _pair(
            (cur_cap, team_size, NUM_RAYS, RAY_FEAT_DIM), torch.float32
        )
        st["pin_tk"], st["pin_tk_np"], st["gpu_tk"] = _pair(
            (cur_cap, team_size, MAX_TOKENS, tok_dim), torch.float32
        )
        st["pin_tm"], st["pin_tm_np"], st["gpu_tm"] = _pair((cur_cap, team_size, MAX_TOKENS), tm_dtype)
        st["pin_rc"], st["pin_rc_np"], st["gpu_rc"] = _pair((cur_cap, rc_dim), torch.float32)
        st["pin_rc_phys"], st["pin_rc_phys_np"], st["gpu_rc_phys"] = _pair((cur_cap, RULE_CARD_DIM), torch.float32)
        st["pin_team"], st["pin_team_np"], st["gpu_team"] = _pair((cur_cap,), torch.long)
        st["pin_env_idx"], st["pin_env_idx_np"], st["gpu_env_idx"] = _pair((cur_cap,), torch.long)
        if nav_dim > 0:
            st["pin_nav"], st["pin_nav_np"], st["gpu_nav"] = _pair((cur_cap, team_size, nav_dim), torch.float32)
        else:
            st["pin_nav"] = st["pin_nav_np"] = st["gpu_nav"] = None
        pin_acts = torch.empty((cur_cap, team_size, 3), dtype=torch.uint8, pin_memory=True)
        st["pin_acts"] = pin_acts
        st["pin_acts_np"] = pin_acts.numpy()
        pin_radio = torch.empty((cur_cap, team_size), dtype=torch.long, pin_memory=True)
        st["pin_radio"] = pin_radio
        st["pin_radio_np"] = pin_radio.numpy()
        pin_callout = torch.empty((cur_cap, team_size), dtype=torch.uint8, pin_memory=True)
        st["pin_callout"] = pin_callout
        st["pin_callout_np"] = pin_callout.numpy()
        pin_reload = torch.empty((cur_cap, team_size), dtype=torch.uint8, pin_memory=True)
        st["pin_reload"] = pin_reload
        st["pin_reload_np"] = pin_reload.numpy()
        st["event"] = torch.cuda.Event()
        self._staging = st
        self._staging_key = key
        return st

    def set_voice_film(self, voice_film: VoiceFiLMParams | None) -> None:
        self.voice_film = voice_film.to(self.device).detach() if voice_film is not None else None

    @torch.inference_mode()
    def set_tactic(self, z_tactic: torch.Tensor | None) -> None:
        if z_tactic is None:
            self.voice_film = None
        else:
            vf = self.agent.precompute_voice_film(z_tactic.to(self.device))
            self.voice_film = vf.detach() if vf is not None else None

    def reset(self, n_envs: int = 1, team_size: int = 5) -> None:
        self.n_envs = int(n_envs)
        self.team_size = int(team_size)
        self.state = self.agent.init_state(self.n_envs * self.team_size, device=self.device)
        if self.agent.use_vq_radio:
            self.radio_bus = RadioChannel.init_state(self.n_envs, self.team_size, device=self.device)
        else:
            self.radio_bus = None
        if self.agent.use_macro_radio:
            self.macro_radio_bus = MacroRadioChannel.init_state(
                self.n_envs, self.team_size, device=self.device
            )
        else:
            self.macro_radio_bus = None
        self._radio_perm_gen = torch.Generator(device="cpu").manual_seed(self.radio_perm_seed * 997 + 17)
        if self._jam_gen is not None:
            self._jam_gen.manual_seed(self.sensor_jam_seed * 7919 + 13)
        if self._radio_shuffle_groups is not None:
            self._radio_group_gens = [
                torch.Generator(device="cpu").manual_seed(int(g_seed) * 997 + 17)
                for _, g_seed in self._radio_shuffle_groups
            ]
        self.last_radio_codes = None
        self.last_callouts = None
        self.last_reloads = None

    def reset_envs(self, done_mask: np.ndarray | torch.Tensor) -> None:
        if self.state is None or self.team_size <= 0:
            return
        d_np = np.asarray(done_mask, dtype=bool).reshape(-1)
        if not np.any(d_np):
            return
        agent_done = np.repeat(d_np, self.team_size)
        self.state = self.state.reset_where(torch.from_numpy(agent_done).to(self.device))
        if self.radio_bus is not None:
            self.radio_bus = self.radio_bus.reset_where(torch.from_numpy(d_np).to(self.device))
        if self.macro_radio_bus is not None:
            self.macro_radio_bus = self.macro_radio_bus.reset_where(
                torch.from_numpy(d_np).to(self.device)
            )

    @torch.inference_mode()
    def act_batch_async(
        self,
        obs: Any,
        team: int | np.ndarray,
        team_size: int,
        *,
        env_indices: np.ndarray | None = None,
        ammo_cqb: bool | None = None,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        radio_range: torch.Tensor | np.ndarray | float | int | None = None,
        static_blueprint: torch.Tensor | None = None,
        static_tiles: torch.Tensor | None = None,
        match_brief_base: torch.Tensor | None = None,
        match_brief: torch.Tensor | None = None,
        km_per_env: bool = False,
        reload_mask: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Launch neural forward pass (async H2D + GPU compute + D2H on CUDA); pair with ``finish_batch_async``.

        KM kwargs (``static_blueprint``, ``static_tiles``, ``match_brief_base``, ``match_brief``) are
        expected per-agent (``k_envs * team_size`` / ``n_envs * team_size`` or ``1``) by default.
        Pass ``km_per_env=True`` to supply per-env (``k_envs`` / ``n_envs`` or ``1``) tensors instead.
        With ``env_indices``, default per-agent ``(k_envs * team_size, ...)`` tensors are assumed
        already ordered to match ``env_indices`` (including ``k_envs == n_envs`` full-length
        permutations as in ``eval_v2.py`` and ``k_envs * team_size == n_envs``); full-batch slicing
        from ``(n_envs * team_size, ...)`` runs only when ``lead != k_envs * team_size``.
        """
        if bool(getattr(self.agent, "use_static_map_obs", False)) and (
            static_blueprint is None and static_tiles is None
        ):
            raise NotImplementedError(
                "SquadPolicyWrapper requires static_blueprint or static_tiles when "
                "agent.use_static_map_obs=True (refusing to silently bypass static_map_encoder)"
            )
        if bool(getattr(self.agent, "use_match_brief", False)) and (
            match_brief_base is None and match_brief is None
        ):
            raise NotImplementedError(
                "SquadPolicyWrapper requires match_brief_base or match_brief when "
                "agent.use_match_brief=True (refusing to silently bypass match_brief_mlp)"
            )
        if self._pending_event is not None:
            raise RuntimeError(
                "act_batch_async called while a previous async batch has not been finished via finish_batch_async"
            )

        n_envs = int(np.asarray(obs.self_obs).shape[0])
        if self.state is None or self.n_envs != n_envs or self.team_size != team_size:
            self.reset(n_envs=n_envs, team_size=team_size)

        is_subset = env_indices is not None
        if is_subset:
            env_idx = np.asarray(env_indices, dtype=np.int64).reshape(-1)
            k_envs = int(env_idx.size)
            if k_envs == 0:
                if self.track_radio_codes:
                    self.last_radio_codes = np.empty((0, team_size), dtype=np.int64)
                self.last_callouts = (
                    np.empty((0, team_size), dtype=np.uint8)
                    if bool(getattr(self.agent, "use_callout_head", False))
                    else None
                )
                self.last_reloads = (
                    np.empty((0, team_size), dtype=np.uint8)
                    if (bool(getattr(self.agent, "use_reload_head", False)) and getattr(self.agent, "reload_head", None) is not None)
                    else None
                )
                empty = np.empty((0, team_size), dtype=np.uint8)
                return {"sync": True, "result": (empty, empty.copy(), empty.copy())}
        else:
            env_idx = None
            k_envs = n_envs

        if isinstance(team, (int, np.integer)):
            team_scalar: int | None = int(team)
            team_arr: np.ndarray | None = None
        else:
            team_raw = np.asarray(team, dtype=np.int64).reshape(-1)
            if is_subset and env_idx is not None:
                if team_raw.size == k_envs:
                    team_arr = team_raw
                elif team_raw.size == n_envs:
                    team_arr = team_raw[env_idx]
                else:
                    raise ValueError(
                        f"team array length {team_raw.size} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
                    )
            else:
                if team_raw.size != n_envs:
                    raise ValueError(f"team array length {team_raw.size} does not match n_envs ({n_envs})")
                team_arr = team_raw
            team_scalar = None

        nav_raw = getattr(obs, "nav_obs", None)
        use_nav = bool(
            (
                self.agent.use_nav_obs
                or (self.agent.use_move_mask and self.agent.ego_move_frame)
                or getattr(self.agent, "use_dir_move_head", False)
            )
            and nav_raw is not None
        )
        aud_raw = getattr(obs, "audio_obs", None)
        use_aud = bool(self.agent.use_audio_stem and aud_raw is not None)
        vis_raw = getattr(obs, "vis_obs", None)
        use_vis = bool(self.agent.use_pixel_stem and vis_raw is not None)
        slam_raw = getattr(obs, "slam_obs", None)
        use_slam = bool(self.agent.use_slam_obs and slam_raw is not None)
        use_cuda_staging = self.device.type == "cuda"

        # Detect sorted [0, ..., 0, 1, ..., 1] team layout (works for both full batch and sorted active subsets!)
        use_split = False
        split_n = 0
        if team_scalar is None and team_arr is not None and k_envs > 0:
            if int(team_arr[0]) == 0 and int(team_arr[-1]) == 1:
                split_n = int(np.searchsorted(team_arr, 1))
                if bool(np.all(team_arr[:split_n] == 0)) and bool(np.all(team_arr[split_n:] == 1)):
                    use_split = True
            elif bool(np.all(team_arr == 0)):
                team_scalar = 0
                team_arr = None
            elif bool(np.all(team_arr == 1)):
                team_scalar = 1
                team_arr = None

        staging: dict[str, Any] | None = None
        env_idx_t: torch.Tensor | None = None
        stream_idx_t: torch.Tensor | None = None
        nav_t: torch.Tensor | None = None
        aud_t: torch.Tensor | None = None
        vis_t: torch.Tensor | None = None
        slam_t: torch.Tensor | None = None

        def _extract_agent_modal(raw_arr: Any) -> torch.Tensor:
            if isinstance(raw_arr, torch.Tensor):
                if team_scalar is not None:
                    start = 0 if team_scalar == 0 else team_size
                    end = start + team_size
                    sub = raw_arr[env_idx, start:end] if (is_subset and env_idx is not None) else raw_arr[:, start:end]
                elif use_split and not is_subset:
                    n_act_m = 2 * team_size
                    sub = torch.cat((raw_arr[:split_n, :team_size], raw_arr[split_n:, team_size:n_act_m]), dim=0)
                else:
                    assert team_arr is not None
                    rows_m = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                    slot_off_m = (
                        np.where(team_arr == 0, 0, team_size)[:, None]
                        + np.arange(team_size, dtype=np.int64)[None, :]
                    )
                    sub = raw_arr[rows_m[:, None], slot_off_m]
                return sub.to(device=self.device, dtype=torch.float32, non_blocking=True).reshape(
                    k_envs * team_size, *raw_arr.shape[2:]
                )
            arr_np = np.asarray(raw_arr, dtype=np.float32)
            if team_scalar is not None:
                start = 0 if team_scalar == 0 else team_size
                end = start + team_size
                sub_np = arr_np[env_idx, start:end] if (is_subset and env_idx is not None) else arr_np[:, start:end]
            elif use_split and not is_subset:
                n_act_m = 2 * team_size
                sub_np = np.concatenate((arr_np[:split_n, :team_size], arr_np[split_n:, team_size:n_act_m]), axis=0)
            else:
                assert team_arr is not None
                rows_m = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                slot_off_m = (
                    np.where(team_arr == 0, 0, team_size)[:, None]
                    + np.arange(team_size, dtype=np.int64)[None, :]
                )
                sub_np = arr_np[rows_m[:, None], slot_off_m]
            return torch.from_numpy(np.ascontiguousarray(sub_np)).to(self.device).reshape(
                k_envs * team_size, *arr_np.shape[2:]
            )

        if use_aud and aud_raw is not None:
            aud_t = _extract_agent_modal(aud_raw)
        if use_vis and vis_raw is not None:
            vis_t = _extract_agent_modal(vis_raw)
        if use_slam and slam_raw is not None:
            slam_t = _extract_agent_modal(slam_raw)

        if use_cuda_staging:
            so_arr = np.asarray(obs.self_obs, dtype=np.float32)
            ro_arr = np.asarray(obs.ray_obs, dtype=np.float32)
            tk_arr = np.asarray(obs.tokens, dtype=np.float32)
            tm_arr = np.asarray(obs.token_mask)
            rc_arr = np.asarray(obs.rule_card, dtype=np.float32)
            nav_arr = np.asarray(nav_raw, dtype=np.float32) if use_nav else None
            so_dim = int(so_arr.shape[-1])
            tok_dim = int(tk_arr.shape[-1])
            rc_dim = int(rc_arr.shape[-1])
            nav_dim = int(nav_arr.shape[-1]) if nav_arr is not None else 0
            tm_dtype = torch.from_numpy(tm_arr[:0]).dtype
            staging = self._get_cuda_staging(k_envs, team_size, so_dim, tok_dim, rc_dim, nav_dim, tm_dtype)

            pin_so_np = staging["pin_so_np"]
            pin_ro_np = staging["pin_ro_np"]
            pin_tk_np = staging["pin_tk_np"]
            pin_tm_np = staging["pin_tm_np"]
            pin_rc_np = staging["pin_rc_np"]
            pin_nav_np = staging["pin_nav_np"]
            n_act = 2 * team_size

            if team_scalar is not None:
                start = 0 if team_scalar == 0 else team_size
                end = start + team_size
                if is_subset and env_idx is not None:
                    pin_so_np[:k_envs] = so_arr[env_idx, start:end]
                    pin_ro_np[:k_envs] = ro_arr[env_idx, start:end]
                    pin_tk_np[:k_envs] = tk_arr[env_idx, start:end]
                    pin_tm_np[:k_envs] = tm_arr[env_idx, start:end]
                    pin_rc_np[:k_envs] = rc_arr[env_idx]
                    if nav_arr is not None and pin_nav_np is not None:
                        pin_nav_np[:k_envs] = nav_arr[env_idx, start:end]
                else:
                    np.copyto(pin_so_np[:k_envs], so_arr[:, start:end])
                    np.copyto(pin_ro_np[:k_envs], ro_arr[:, start:end])
                    np.copyto(pin_tk_np[:k_envs], tk_arr[:, start:end])
                    np.copyto(pin_tm_np[:k_envs], tm_arr[:, start:end])
                    np.copyto(pin_rc_np[:k_envs], rc_arr)
                    if nav_arr is not None and pin_nav_np is not None:
                        np.copyto(pin_nav_np[:k_envs], nav_arr[:, start:end])
            elif use_split:
                if is_subset and env_idx is not None:
                    b_idx = env_idx[:split_n]
                    r_idx = env_idx[split_n:]
                    pin_so_np[:split_n] = so_arr[b_idx, :team_size]
                    pin_so_np[split_n:k_envs] = so_arr[r_idx, team_size:n_act]
                    pin_ro_np[:split_n] = ro_arr[b_idx, :team_size]
                    pin_ro_np[split_n:k_envs] = ro_arr[r_idx, team_size:n_act]
                    pin_tk_np[:split_n] = tk_arr[b_idx, :team_size]
                    pin_tk_np[split_n:k_envs] = tk_arr[r_idx, team_size:n_act]
                    pin_tm_np[:split_n] = tm_arr[b_idx, :team_size]
                    pin_tm_np[split_n:k_envs] = tm_arr[r_idx, team_size:n_act]
                    pin_rc_np[:k_envs] = rc_arr[env_idx]
                    if nav_arr is not None and pin_nav_np is not None:
                        pin_nav_np[:split_n] = nav_arr[b_idx, :team_size]
                        pin_nav_np[split_n:k_envs] = nav_arr[r_idx, team_size:n_act]
                else:
                    np.copyto(pin_so_np[:split_n], so_arr[:split_n, :team_size])
                    np.copyto(pin_so_np[split_n:k_envs], so_arr[split_n:, team_size:n_act])
                    np.copyto(pin_ro_np[:split_n], ro_arr[:split_n, :team_size])
                    np.copyto(pin_ro_np[split_n:k_envs], ro_arr[split_n:, team_size:n_act])
                    np.copyto(pin_tk_np[:split_n], tk_arr[:split_n, :team_size])
                    np.copyto(pin_tk_np[split_n:k_envs], tk_arr[split_n:, team_size:n_act])
                    np.copyto(pin_tm_np[:split_n], tm_arr[:split_n, :team_size])
                    np.copyto(pin_tm_np[split_n:k_envs], tm_arr[split_n:, team_size:n_act])
                    np.copyto(pin_rc_np[:k_envs], rc_arr)
                    if nav_arr is not None and pin_nav_np is not None:
                        np.copyto(pin_nav_np[:split_n], nav_arr[:split_n, :team_size])
                        np.copyto(pin_nav_np[split_n:k_envs], nav_arr[split_n:, team_size:n_act])
            else:
                assert team_arr is not None
                rows = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                slot_offsets = (
                    np.where(team_arr == 0, 0, team_size)[:, None] + np.arange(team_size, dtype=np.int64)[None, :]
                )
                np.copyto(pin_so_np[:k_envs], so_arr[rows[:, None], slot_offsets])
                np.copyto(pin_ro_np[:k_envs], ro_arr[rows[:, None], slot_offsets])
                np.copyto(pin_tk_np[:k_envs], tk_arr[rows[:, None], slot_offsets])
                np.copyto(pin_tm_np[:k_envs], tm_arr[rows[:, None], slot_offsets])
                np.copyto(pin_rc_np[:k_envs], rc_arr[rows])
                if nav_arr is not None and pin_nav_np is not None:
                    np.copyto(pin_nav_np[:k_envs], nav_arr[rows[:, None], slot_offsets])

            so = staging["gpu_so"][:k_envs]
            ro = staging["gpu_ro"][:k_envs]
            tk = staging["gpu_tk"][:k_envs]
            tm = staging["gpu_tm"][:k_envs]
            rc_env = staging["gpu_rc"][:k_envs]
            so.copy_(staging["pin_so"][:k_envs], non_blocking=True)
            ro.copy_(staging["pin_ro"][:k_envs], non_blocking=True)
            tk.copy_(staging["pin_tk"][:k_envs], non_blocking=True)
            tm.copy_(staging["pin_tm"][:k_envs], non_blocking=True)
            rc_env.copy_(staging["pin_rc"][:k_envs], non_blocking=True)
            if use_nav and staging["gpu_nav"] is not None:
                nav_g = staging["gpu_nav"][:k_envs]
                nav_g.copy_(staging["pin_nav"][:k_envs], non_blocking=True)
                nav_t = nav_g.reshape(k_envs * team_size, -1)
            if is_subset and env_idx is not None:
                np.copyto(staging["pin_env_idx_np"][:k_envs], env_idx)
                env_idx_t = staging["gpu_env_idx"][:k_envs]
                env_idx_t.copy_(staging["pin_env_idx"][:k_envs], non_blocking=True)
        else:
            nav_np: np.ndarray | None = None
            if team_scalar is not None:
                start = 0 if team_scalar == 0 else team_size
                end = start + team_size
                if is_subset and env_idx is not None:
                    so_np = obs.self_obs[env_idx, start:end]
                    ro_np = obs.ray_obs[env_idx, start:end]
                    tk_np = obs.tokens[env_idx, start:end]
                    tm_np = obs.token_mask[env_idx, start:end]
                    rc_np = obs.rule_card[env_idx]
                    if use_nav and nav_raw is not None:
                        nav_np = nav_raw[env_idx, start:end]
                else:
                    so_np = obs.self_obs[:, start:end]
                    ro_np = obs.ray_obs[:, start:end]
                    tk_np = obs.tokens[:, start:end]
                    tm_np = obs.token_mask[:, start:end]
                    rc_np = obs.rule_card
                    if use_nav and nav_raw is not None:
                        nav_np = nav_raw[:, start:end]
            elif use_split and not is_subset:
                n_act = 2 * team_size
                so_np = np.concatenate((obs.self_obs[:split_n, :team_size], obs.self_obs[split_n:, team_size:n_act]), axis=0)
                ro_np = np.concatenate((obs.ray_obs[:split_n, :team_size], obs.ray_obs[split_n:, team_size:n_act]), axis=0)
                tk_np = np.concatenate((obs.tokens[:split_n, :team_size], obs.tokens[split_n:, team_size:n_act]), axis=0)
                tm_np = np.concatenate((obs.token_mask[:split_n, :team_size], obs.token_mask[split_n:, team_size:n_act]), axis=0)
                rc_np = obs.rule_card
                if use_nav and nav_raw is not None:
                    nav_np = np.concatenate((nav_raw[:split_n, :team_size], nav_raw[split_n:, team_size:n_act]), axis=0)
            else:
                assert team_arr is not None
                rows = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                slot_offsets = np.where(team_arr == 0, 0, team_size)[:, None] + np.arange(team_size, dtype=np.int64)[None, :]
                so_np = obs.self_obs[rows[:, None], slot_offsets]
                ro_np = obs.ray_obs[rows[:, None], slot_offsets]
                tk_np = obs.tokens[rows[:, None], slot_offsets]
                tm_np = obs.token_mask[rows[:, None], slot_offsets]
                rc_np = obs.rule_card[rows]
                if use_nav and nav_raw is not None:
                    nav_np = nav_raw[rows[:, None], slot_offsets]

            so = torch.from_numpy(np.ascontiguousarray(so_np)).to(self.device)
            ro = torch.from_numpy(np.ascontiguousarray(ro_np)).to(self.device)
            tk = torch.from_numpy(np.ascontiguousarray(tk_np)).to(self.device)
            tm = torch.from_numpy(np.ascontiguousarray(tm_np)).to(self.device)
            if nav_np is not None:
                nav_t = torch.from_numpy(np.ascontiguousarray(nav_np)).to(self.device).reshape(k_envs * team_size, -1)
            rc_env = torch.from_numpy(np.ascontiguousarray(rc_np)).to(self.device)
            if is_subset and env_idx is not None:
                env_idx_t = torch.from_numpy(env_idx).to(self.device)

        rc = rc_env.unsqueeze(1).expand(k_envs, team_size, -1).reshape(k_envs * team_size, -1)

        assert self.state is not None
        if is_subset and env_idx_t is not None:
            stream_idx_t = (
                env_idx_t[:, None] * team_size + torch.arange(team_size, device=self.device, dtype=torch.long)[None, :]
            ).reshape(-1)
            sub_state = AgentState(
                h_phys=self.state.h_phys[stream_idx_t],
                h_social=self.state.h_social[stream_idx_t],
                prev_h=self.state.prev_h[stream_idx_t],
                prev_act=self.state.prev_act[stream_idx_t],
                has_prev=self.state.has_prev[stream_idx_t],
                h_macro=self.state.h_macro[stream_idx_t] if self.state.h_macro is not None else None,
                macro_option=self.state.macro_option[stream_idx_t] if self.state.macro_option is not None else None,
                macro_timer=self.state.macro_timer[stream_idx_t] if self.state.macro_timer is not None else None,
                macro_prev_armed=self.state.macro_prev_armed[stream_idx_t] if self.state.macro_prev_armed is not None else None,
                macro_prev_alive=self.state.macro_prev_alive[stream_idx_t] if self.state.macro_prev_alive is not None else None,
                latched_vis_tokens=self.state.latched_vis_tokens[stream_idx_t] if self.state.latched_vis_tokens is not None else None,
                latched_vis_valid=self.state.latched_vis_valid[stream_idx_t] if self.state.latched_vis_valid is not None else None,
                vis_tick=self.state.vis_tick[stream_idx_t] if self.state.vis_tick is not None else None,
                h_spatial_mem=self.state.h_spatial_mem[stream_idx_t] if self.state.h_spatial_mem is not None else None,
                h_revisit_mem=self.state.h_revisit_mem[stream_idx_t] if self.state.h_revisit_mem is not None else None,
                h_gp_clr=self.state.h_gp_clr[stream_idx_t] if self.state.h_gp_clr is not None else None,
                prev_xy=self.state.prev_xy[stream_idx_t] if self.state.prev_xy is not None else None,
            )
        else:
            sub_state = self.state

        vf_in = self.voice_film
        if is_subset and vf_in is not None and vf_in.attn_scale.ndim >= 2:
            if env_idx_t is not None and vf_in.attn_scale.shape[0] == n_envs:
                vf_in = VoiceFiLMParams(
                    attn_scale=vf_in.attn_scale[env_idx_t],
                    attn_shift=vf_in.attn_shift[env_idx_t],
                    social_in_scale=vf_in.social_in_scale[env_idx_t],
                    social_in_shift=vf_in.social_in_shift[env_idx_t],
                    social_out_scale=vf_in.social_out_scale[env_idx_t],
                    social_out_shift=vf_in.social_out_shift[env_idx_t],
                    actor_scale=vf_in.actor_scale[env_idx_t],
                    actor_shift=vf_in.actor_shift[env_idx_t],
                    z_tactic=vf_in.z_tactic[env_idx_t],
                )
            elif stream_idx_t is not None and vf_in.attn_scale.shape[0] == n_envs * team_size:
                vf_in = VoiceFiLMParams(
                    attn_scale=vf_in.attn_scale[stream_idx_t],
                    attn_shift=vf_in.attn_shift[stream_idx_t],
                    social_in_scale=vf_in.social_in_scale[stream_idx_t],
                    social_in_shift=vf_in.social_in_shift[stream_idx_t],
                    social_out_scale=vf_in.social_out_scale[stream_idx_t],
                    social_out_shift=vf_in.social_out_shift[stream_idx_t],
                    actor_scale=vf_in.actor_scale[stream_idx_t],
                    actor_shift=vf_in.actor_shift[stream_idx_t],
                    z_tactic=vf_in.z_tactic[stream_idx_t],
                )

        radio_prev_emb: torch.Tensor | None = None
        radio_mask: torch.Tensor | None = None
        macro_radio_prev_emb: torch.Tensor | None = None
        macro_radio_prev_code: torch.Tensor | None = None
        macro_radio_mask: torch.Tensor | None = None
        rx_xy: torch.Tensor | None = None
        rx_alive: torch.Tensor | None = None
        rx_team: torch.Tensor | None = None
        rc_phys: torch.Tensor | None = None
        rr_t: torch.Tensor | float | None = None
        sub_bus: RadioBusState | None = None
        sub_macro_bus: MacroRadioBusState | None = None
        need_any_radio = bool(
            (self.agent.use_vq_radio and self.agent.vq_radio is not None)
            or (self.agent.use_macro_radio and self.agent.macro_radio is not None)
        )
        if need_any_radio:
            rr_raw = radio_range if radio_range is not None else getattr(obs, "radio_range", None)
            if rr_raw is not None:
                if isinstance(rr_raw, (int, float, np.floating, np.integer)):
                    rr_t = float(rr_raw)
                elif isinstance(rr_raw, torch.Tensor):
                    if rr_raw.ndim == 0:
                        rr_t = rr_raw.to(device=self.device, dtype=torch.float32)
                    else:
                        rr_flat = rr_raw.reshape(-1)
                        if int(rr_flat.numel()) == 1:
                            rr_t = rr_flat.to(device=self.device, dtype=torch.float32)
                        elif is_subset and env_idx is not None:
                            if int(rr_flat.shape[0]) == n_envs:
                                idx_rr = (
                                    torch.from_numpy(env_idx)
                                    if rr_flat.device.type == "cpu"
                                    else (
                                        env_idx_t.to(device=rr_flat.device)
                                        if env_idx_t is not None
                                        else torch.from_numpy(env_idx).to(device=rr_flat.device)
                                    )
                                )
                                rr_sel = rr_flat[idx_rr]
                            elif int(rr_flat.shape[0]) == k_envs:
                                rr_sel = rr_flat
                            else:
                                raise ValueError(
                                    f"radio_range length {int(rr_flat.shape[0])} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
                                )
                            rr_t = rr_sel.to(device=self.device, dtype=torch.float32)
                        else:
                            if int(rr_flat.shape[0]) != n_envs:
                                raise ValueError(
                                    f"radio_range length {int(rr_flat.shape[0])} does not match n_envs ({n_envs})"
                                )
                            rr_t = rr_flat.to(device=self.device, dtype=torch.float32)
                else:
                    rr_arr = np.asarray(rr_raw, dtype=np.float32)
                    if rr_arr.ndim == 0:
                        rr_t = float(rr_arr.item())
                    else:
                        rr_flat_np = rr_arr.reshape(-1)
                        if rr_flat_np.size == 1:
                            rr_t = float(rr_flat_np[0])
                        elif is_subset and env_idx is not None:
                            if rr_flat_np.size == n_envs:
                                rr_sub = rr_flat_np[env_idx]
                            elif rr_flat_np.size == k_envs:
                                rr_sub = rr_flat_np
                            else:
                                raise ValueError(
                                    f"radio_range length {rr_flat_np.size} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
                                )
                            rr_t = torch.from_numpy(np.ascontiguousarray(rr_sub, dtype=np.float32)).to(self.device)
                        else:
                            if rr_flat_np.size != n_envs:
                                raise ValueError(
                                    f"radio_range length {rr_flat_np.size} does not match n_envs ({n_envs})"
                                )
                            rr_t = torch.from_numpy(np.ascontiguousarray(rr_flat_np, dtype=np.float32)).to(self.device)
            rx_xy = so[..., :2].float() * float(OBS_POS_SCALE)
            rx_alive = so[..., 8] > 0.5
            if team_scalar is not None:
                rx_team = torch.full((k_envs, team_size), team_scalar, dtype=torch.long, device=self.device)
            else:
                assert team_arr is not None
                if staging is not None:
                    np.copyto(staging["pin_team_np"][:k_envs], team_arr)
                    gt = staging["gpu_team"][:k_envs]
                    gt.copy_(staging["pin_team"][:k_envs], non_blocking=True)
                    rx_team = gt.unsqueeze(1).expand(k_envs, team_size).contiguous()
                else:
                    rx_team = (
                        torch.from_numpy(np.ascontiguousarray(team_arr))
                        .to(self.device)
                        .unsqueeze(1)
                        .expand(k_envs, team_size)
                        .contiguous()
                    )
            gs_raw = getattr(obs, "global_state", None)
            if gs_raw is not None and np.asarray(gs_raw).shape[-1] >= 128:
                gs_arr = np.asarray(gs_raw, dtype=np.float32)
                if staging is not None:
                    if is_subset and env_idx is not None:
                        staging["pin_rc_phys_np"][:k_envs] = gs_arr[env_idx, 112:128]
                    else:
                        np.copyto(staging["pin_rc_phys_np"][:k_envs], gs_arr[:, 112:128])
                    rc_phys = staging["gpu_rc_phys"][:k_envs]
                    rc_phys.copy_(staging["pin_rc_phys"][:k_envs], non_blocking=True)
                else:
                    gs_rc = gs_arr[env_idx, 112:128] if (is_subset and env_idx is not None) else gs_arr[:, 112:128]
                    rc_phys = torch.from_numpy(np.ascontiguousarray(gs_rc)).to(self.device)
            else:
                rc_phys = rc_env

        if self.agent.use_vq_radio and self.agent.vq_radio is not None:
            if self.radio_bus is None:
                self.radio_bus = RadioChannel.init_state(n_envs, team_size, device=self.device)
            if is_subset and env_idx_t is not None:
                sub_bus = RadioBusState(
                    prev_emb=self.radio_bus.prev_emb[env_idx_t],
                    prev_id=self.radio_bus.prev_id[env_idx_t],
                    prev_xy=self.radio_bus.prev_xy[env_idx_t],
                    prev_alive=self.radio_bus.prev_alive[env_idx_t],
                    prev_team=self.radio_bus.prev_team[env_idx_t],
                    has_prev=self.radio_bus.has_prev[env_idx_t],
                )
            else:
                sub_bus = self.radio_bus
            assert rx_xy is not None and rx_alive is not None and rx_team is not None
            radio_mask = RadioChannel.compute_mask(
                rx_xy, rx_alive, rx_team, sub_bus, rule_card=rc_phys, radio_range=rr_t
            )
            radio_prev_emb = sub_bus.prev_emb
            if self.radio_mode == "blackout":
                radio_mask = torch.zeros_like(radio_mask)
            elif self.radio_mode == "shuffled":
                if self._radio_shuffle_groups is not None and self._radio_group_gens is not None:
                    shuf_out = sub_bus.prev_emb.clone()
                    if not is_subset:
                        for (g_sl, _), g_gen in zip(self._radio_shuffle_groups, self._radio_group_gens):
                            shuf_out[g_sl] = shuffle_alive_radio_embeddings(
                                sub_bus.prev_emb[g_sl],
                                sub_bus.prev_alive[g_sl],
                                generator=g_gen,
                            )
                    else:
                        assert env_idx is not None
                        for (g_sl, _), g_gen in zip(self._radio_shuffle_groups, self._radio_group_gens):
                            lo, hi, _ = g_sl.indices(n_envs)
                            pos = np.flatnonzero((env_idx >= lo) & (env_idx < hi))
                            if pos.size > 0:
                                pos_t = torch.from_numpy(pos).to(self.device)
                                shuf_out[pos_t] = shuffle_alive_radio_embeddings(
                                    sub_bus.prev_emb[pos_t],
                                    sub_bus.prev_alive[pos_t],
                                    generator=g_gen,
                                )
                    radio_prev_emb = shuf_out
                else:
                    radio_prev_emb = shuffle_alive_radio_embeddings(
                        sub_bus.prev_emb,
                        sub_bus.prev_alive,
                        generator=self._radio_perm_gen,
                    )

        skip_mr_tx = False
        if self.agent.use_macro_radio and self.agent.macro_radio is not None:
            if self.macro_radio_bus is None:
                self.macro_radio_bus = MacroRadioChannel.init_state(n_envs, team_size, device=self.device)
            if is_subset and env_idx_t is not None:
                sub_macro_bus = MacroRadioBusState(
                    latched_emb=self.macro_radio_bus.latched_emb[env_idx_t],
                    latched_code=self.macro_radio_bus.latched_code[env_idx_t],
                    latched_xy=self.macro_radio_bus.latched_xy[env_idx_t],
                    latched_alive=self.macro_radio_bus.latched_alive[env_idx_t],
                    latched_team=self.macro_radio_bus.latched_team[env_idx_t],
                    timer=self.macro_radio_bus.timer[env_idx_t],
                    has_prev=self.macro_radio_bus.has_prev[env_idx_t],
                )
            else:
                sub_macro_bus = self.macro_radio_bus
            assert rx_xy is not None and rx_alive is not None and rx_team is not None
            macro_radio_mask = MacroRadioChannel.compute_mask(
                rx_xy,
                rx_alive,
                rx_team,
                sub_macro_bus,
                rule_card=rc_phys,
                radio_range=(rr_t if rr_t is not None else DEFAULT_MACRO_RADIO_RANGE),
            )
            if self.radio_mode == "blackout":
                macro_radio_mask = torch.zeros_like(macro_radio_mask)
            macro_radio_prev_emb = sub_macro_bus.latched_emb
            macro_radio_prev_code = sub_macro_bus.latched_code
            if self.radio_mode == "shuffled":
                # Permute (latched_emb, latched_code) jointly across alive senders for causal radio ablation.
                # Generate permutation on CPU with private CPU generator so CUDA tensors never hit device mismatch.
                def _shuffle_mr_slice(
                    emb_in: torch.Tensor,
                    code_in: torch.Tensor,
                    alive_in: torch.Tensor,
                    gen: torch.Generator | None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    out_e = emb_in.clone()
                    out_c = code_in.clone()
                    alive_idx = torch.nonzero(alive_in.reshape(-1), as_tuple=False).squeeze(-1)
                    n_al = int(alive_idx.numel())
                    if n_al > 1:
                        perm = torch.randperm(n_al, generator=gen)
                        if torch.equal(perm, torch.arange(n_al)):
                            perm = torch.roll(perm, shifts=1, dims=0)
                        src_idx = alive_idx[perm.to(alive_idx.device)]
                        out_e.reshape(-1, out_e.shape[-1])[alive_idx] = (
                            emb_in.reshape(-1, emb_in.shape[-1])[src_idx]
                        )
                        out_c.reshape(-1)[alive_idx] = code_in.reshape(-1)[src_idx]
                    return out_e, out_c

                if self._radio_shuffle_groups is not None and self._radio_group_gens is not None:
                    mr_shuf_emb = macro_radio_prev_emb.clone()
                    mr_shuf_code = macro_radio_prev_code.clone()
                    if not is_subset:
                        for (g_sl, _), g_gen in zip(self._radio_shuffle_groups, self._radio_group_gens):
                            mr_shuf_emb[g_sl], mr_shuf_code[g_sl] = _shuffle_mr_slice(
                                sub_macro_bus.latched_emb[g_sl],
                                sub_macro_bus.latched_code[g_sl],
                                sub_macro_bus.latched_alive[g_sl],
                                g_gen,
                            )
                    else:
                        assert env_idx is not None
                        for (g_sl, _), g_gen in zip(self._radio_shuffle_groups, self._radio_group_gens):
                            lo, hi, _ = g_sl.indices(n_envs)
                            pos = np.flatnonzero((env_idx >= lo) & (env_idx < hi))
                            if pos.size > 0:
                                pos_t = torch.from_numpy(pos).to(self.device)
                                mr_shuf_emb[pos_t], mr_shuf_code[pos_t] = _shuffle_mr_slice(
                                    sub_macro_bus.latched_emb[pos_t],
                                    sub_macro_bus.latched_code[pos_t],
                                    sub_macro_bus.latched_alive[pos_t],
                                    g_gen,
                                )
                    macro_radio_prev_emb = mr_shuf_emb
                    macro_radio_prev_code = mr_shuf_code
                else:
                    macro_radio_prev_emb, macro_radio_prev_code = _shuffle_mr_slice(
                        macro_radio_prev_emb,
                        macro_radio_prev_code,
                        sub_macro_bus.latched_alive,
                        self._radio_perm_gen,
                    )
            # Only compute MacroVQRadio transmit on 1 Hz latch ticks (bit-identical on 19/20 held ticks)
            skip_mr_tx = bool(sub_macro_bus.has_prev.all()) and not bool(
                (sub_macro_bus.timer >= MACRO_RADIO_INTERVAL).any()
            )

        eff_ammo_cqb = self.ammo_cqb if ammo_cqb is None else bool(ammo_cqb)
        cm_t: torch.Tensor | None = None
        cm_raw = getattr(obs, "callout_mask", None)
        if cm_raw is not None and bool(getattr(self.agent, "use_callout_head", False)):
            if isinstance(cm_raw, torch.Tensor):
                env_idx_cm = (
                    env_idx_t.to(device=cm_raw.device)
                    if (is_subset and env_idx_t is not None)
                    else None
                )
                if team_scalar is not None:
                    start = 0 if team_scalar == 0 else team_size
                    end = start + team_size
                    cm_sel = cm_raw[env_idx_cm, start:end] if env_idx_cm is not None else cm_raw[:, start:end]
                else:
                    assert team_arr is not None
                    rows_t = (
                        env_idx_cm
                        if env_idx_cm is not None
                        else torch.arange(n_envs, device=cm_raw.device, dtype=torch.long)
                    )
                    t_t = torch.as_tensor(team_arr, device=cm_raw.device, dtype=torch.long)
                    slot_off = torch.where(t_t == 0, 0, team_size)[:, None] + torch.arange(
                        team_size, device=cm_raw.device, dtype=torch.long
                    )[None, :]
                    cm_sel = cm_raw[rows_t[:, None], slot_off]
                cm_t = cm_sel.to(device=self.device, dtype=torch.bool).reshape(k_envs * team_size, -1)
            else:
                cm_arr = np.asarray(cm_raw)
                if team_scalar is not None:
                    start = 0 if team_scalar == 0 else team_size
                    end = start + team_size
                    cm_np = cm_arr[env_idx, start:end] if (is_subset and env_idx is not None) else cm_arr[:, start:end]
                else:
                    assert team_arr is not None
                    rows = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                    slot_off_np = (
                        np.where(team_arr == 0, 0, team_size)[:, None] + np.arange(team_size, dtype=np.int64)[None, :]
                    )
                    cm_np = cm_arr[rows[:, None], slot_off_np]
                cm_t = (
                    torch.from_numpy(np.ascontiguousarray(cm_np != 0))
                    .to(device=self.device, dtype=torch.bool)
                    .reshape(k_envs * team_size, -1)
                )
        act_fn = self._compiled_act_fn if self._compiled_act_fn is not None else self.agent.act
        jam_drop: dict[str, torch.Tensor] | None = None
        eff_tok_dim = int(tk.shape[-1])
        if self._jam_gen is not None:
            n_rows = k_envs * team_size
            tk_flat = tk.reshape(n_rows, MAX_TOKENS, eff_tok_dim)
            tm_flat = tm.reshape(n_rows, MAX_TOKENS)
            ray_keep, tm_jam = sample_structured_sensor_jam(
                tk_flat, tm_flat, drop_prob=self.sensor_jam_p, generator=self._jam_gen
            )
            tm = tm_jam.to(dtype=tm_flat.dtype)
            jam_drop = {"ray": ray_keep}
            act_fn = self.agent.act  # keep the compiled graph free of the jam-only kwarg
        act_extra_kw: dict[str, Any] = {}
        if cm_t is not None:
            act_extra_kw["callout_mask"] = cm_t
        if (
            reload_mask is not None
            and bool(getattr(self.agent, "use_reload_head", False))
            and getattr(self.agent, "reload_head", None) is not None
        ):
            if isinstance(reload_mask, torch.Tensor):
                env_idx_rm = (
                    env_idx_t.to(device=reload_mask.device)
                    if (is_subset and env_idx_t is not None)
                    else None
                )
                if team_scalar is not None:
                    start = 0 if team_scalar == 0 else team_size
                    end = start + team_size
                    rm_sel = (
                        reload_mask[env_idx_rm, start:end]
                        if env_idx_rm is not None
                        else reload_mask[:, start:end]
                    )
                else:
                    assert team_arr is not None
                    rows_t = (
                        env_idx_rm
                        if env_idx_rm is not None
                        else torch.arange(n_envs, device=reload_mask.device, dtype=torch.long)
                    )
                    t_t = torch.as_tensor(team_arr, device=reload_mask.device, dtype=torch.long)
                    slot_off = torch.where(t_t == 0, 0, team_size)[:, None] + torch.arange(
                        team_size, device=reload_mask.device, dtype=torch.long
                    )[None, :]
                    rm_sel = reload_mask[rows_t[:, None], slot_off]
                act_extra_kw["reload_mask"] = rm_sel.to(device=self.device, dtype=torch.bool).reshape(
                    k_envs * team_size
                )
            else:
                rm_arr = np.asarray(reload_mask)
                if team_scalar is not None:
                    start = 0 if team_scalar == 0 else team_size
                    end = start + team_size
                    rm_np = (
                        rm_arr[env_idx, start:end]
                        if (is_subset and env_idx is not None)
                        else rm_arr[:, start:end]
                    )
                else:
                    assert team_arr is not None
                    rows = env_idx if (is_subset and env_idx is not None) else np.arange(n_envs, dtype=np.int64)
                    slot_off_np = (
                        np.where(team_arr == 0, 0, team_size)[:, None]
                        + np.arange(team_size, dtype=np.int64)[None, :]
                    )
                    rm_np = rm_arr[rows[:, None], slot_off_np]
                act_extra_kw["reload_mask"] = (
                    torch.from_numpy(np.ascontiguousarray(rm_np != 0))
                    .to(device=self.device, dtype=torch.bool)
                    .reshape(k_envs * team_size)
                )
        need_ed = bool(
            getattr(self.agent, "use_slam_obs", False)
            or getattr(self.agent, "use_spatial_mem", False)
            or getattr(self.agent, "use_revisit_mem", False)
            or getattr(self.agent, "use_grid_prop", False)
            or getattr(self.agent, "use_static_map_obs", False)
        )
        ed_raw = (env_dims if env_dims is not None else getattr(obs, "env_dims", None)) if need_ed else None
        if ed_raw is not None:
            if isinstance(ed_raw, (int, float, np.floating, np.integer)):
                val = float(ed_raw)
                if not math.isfinite(val) or val <= 0.0:
                    val = float(OBS_POS_SCALE)
                ed_t = torch.full((k_envs * team_size,), val, device=self.device, dtype=torch.float32)
            elif isinstance(ed_raw, torch.Tensor):
                if ed_raw.ndim == 0:
                    ed_env = ed_raw.to(device=self.device, dtype=torch.float32, non_blocking=use_cuda_staging).expand(
                        k_envs
                    )
                else:
                    ed_flat = ed_raw.reshape(-1)
                    if is_subset and env_idx is not None:
                        if int(ed_flat.shape[0]) == n_envs:
                            idx_ed = (
                                torch.from_numpy(env_idx)
                                if ed_flat.device.type == "cpu"
                                else (
                                    env_idx_t.to(device=ed_flat.device)
                                    if env_idx_t is not None
                                    else torch.from_numpy(env_idx).to(device=ed_flat.device)
                                )
                            )
                            ed_sel = ed_flat[idx_ed]
                        elif int(ed_flat.shape[0]) == k_envs:
                            ed_sel = ed_flat
                        else:
                            raise ValueError(
                                f"env_dims length {int(ed_flat.shape[0])} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
                            )
                    else:
                        if int(ed_flat.shape[0]) != n_envs:
                            raise ValueError(
                                f"env_dims length {int(ed_flat.shape[0])} does not match n_envs ({n_envs})"
                            )
                        ed_sel = ed_flat
                    ed_env = ed_sel.to(device=self.device, dtype=torch.float32, non_blocking=use_cuda_staging)
                ed_env = torch.where(
                    torch.isfinite(ed_env) & (ed_env > 0.0),
                    ed_env,
                    torch.full_like(ed_env, float(OBS_POS_SCALE)),
                )
                ed_t = ed_env.unsqueeze(1).expand(k_envs, team_size).reshape(k_envs * team_size)
            else:
                ed_arr = np.asarray(ed_raw, dtype=np.float32)
                if ed_arr.ndim == 0:
                    ed_sub = np.full((k_envs,), float(ed_arr.item()), dtype=np.float32)
                else:
                    ed_flat_np = ed_arr.reshape(-1)
                    if is_subset and env_idx is not None:
                        if ed_flat_np.size == n_envs:
                            ed_sub = ed_flat_np[env_idx]
                        elif ed_flat_np.size == k_envs:
                            ed_sub = ed_flat_np
                        else:
                            raise ValueError(
                                f"env_dims length {ed_flat_np.size} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
                            )
                    else:
                        if ed_flat_np.size != n_envs:
                            raise ValueError(
                                f"env_dims length {ed_flat_np.size} does not match n_envs ({n_envs})"
                            )
                        ed_sub = ed_flat_np
                bad_ed = ~(np.isfinite(ed_sub) & (ed_sub > np.float32(0.0)))
                if bool(bad_ed.any()):
                    ed_sub = np.where(bad_ed, np.float32(OBS_POS_SCALE), ed_sub).astype(np.float32)
                ed_ag = np.ascontiguousarray(np.repeat(ed_sub, team_size), dtype=np.float32)
                ed_t = torch.from_numpy(ed_ag).to(self.device, non_blocking=use_cuda_staging)
            act_extra_kw["env_dims"] = ed_t
        def _slice_km_kwarg(name: str, t: torch.Tensor) -> torch.Tensor:
            if t.ndim < 1:
                raise ValueError(f"{name} must have at least 1 dimension, got shape {tuple(t.shape)}")
            lead = int(t.shape[0])
            target_bsz = k_envs * team_size
            if km_per_env:
                if is_subset and env_idx is not None:
                    is_id_full = k_envs == n_envs and bool(
                        np.array_equal(env_idx, np.arange(n_envs, dtype=np.int64))
                    )
                    if k_envs == n_envs and not is_id_full and lead == k_envs:
                        raise ValueError(
                            f"{name} leading dim {lead} is ambiguous for full-length permuted/duplicated "
                            f"env_indices (k_envs={k_envs}, n_envs={n_envs}) with km_per_env=True; "
                            f"reorder/slice inputs and omit env_indices"
                        )
                    if lead == k_envs:
                        sel = t
                    elif lead == n_envs:
                        if env_idx_t is not None and t.device == env_idx_t.device:
                            idx_e = env_idx_t
                        else:
                            idx_e = torch.from_numpy(env_idx).to(device=t.device)
                        sel = t.index_select(0, idx_e)
                    elif lead == 1:
                        return t.to(self.device, non_blocking=use_cuda_staging).expand(target_bsz, *t.shape[1:])
                    else:
                        raise ValueError(
                            f"{name} leading dim {lead} does not match per-env env_indices ({k_envs}), "
                            f"n_envs ({n_envs}), or 1 when km_per_env=True"
                        )
                    if team_size > 1:
                        sel = sel.unsqueeze(1).expand(k_envs, team_size, *sel.shape[1:]).reshape(
                            k_envs * team_size, *sel.shape[1:]
                        )
                else:
                    if lead == n_envs:
                        sel = (
                            t.unsqueeze(1).expand(n_envs, team_size, *t.shape[1:]).reshape(
                                n_envs * team_size, *t.shape[1:]
                            )
                            if team_size > 1
                            else t
                        )
                    elif lead == 1:
                        return t.to(self.device, non_blocking=use_cuda_staging).expand(target_bsz, *t.shape[1:])
                    else:
                        raise ValueError(
                            f"{name} leading dim {lead} does not match per-env n_envs ({n_envs}) or 1 "
                            f"when km_per_env=True"
                        )
            elif is_subset and env_idx is not None:
                # Per-agent (k_envs * team_size, ...) tensors are treated as already ordered by env_indices
                # (required by eval_v2.py, which passes full-length permuted opp_env_idx and k_envs*ts == n_envs).
                if lead == k_envs * team_size:
                    sel = t
                elif lead == 1:
                    return t.to(self.device, non_blocking=use_cuda_staging).expand(target_bsz, *t.shape[1:])
                elif lead == n_envs * team_size:
                    if stream_idx_t is not None and t.device == stream_idx_t.device:
                        idx_s = stream_idx_t
                    else:
                        s_np = (env_idx[:, None] * team_size + np.arange(team_size, dtype=np.int64)[None, :]).reshape(-1)
                        idx_s = torch.from_numpy(s_np).to(device=t.device)
                    sel = t.index_select(0, idx_s)
                else:
                    raise ValueError(
                        f"{name} leading dim {lead} does not match env_indices ({k_envs * team_size}), "
                        f"n_envs ({n_envs * team_size}), or 1 (pass km_per_env=True for per-env tensors)"
                    )
            else:
                if lead == n_envs * team_size:
                    sel = t
                elif lead == 1:
                    return t.to(self.device, non_blocking=use_cuda_staging).expand(target_bsz, *t.shape[1:])
                else:
                    raise ValueError(
                        f"{name} leading dim {lead} does not match n_envs ({n_envs * team_size}) or 1 "
                        f"(pass km_per_env=True for per-env tensors)"
                    )
            return sel.to(self.device, non_blocking=use_cuda_staging)

        if static_blueprint is not None:
            act_extra_kw["static_blueprint"] = _slice_km_kwarg("static_blueprint", static_blueprint)
        if static_tiles is not None:
            act_extra_kw["static_tiles"] = _slice_km_kwarg("static_tiles", static_tiles)
        if match_brief_base is not None:
            act_extra_kw["match_brief_base"] = _slice_km_kwarg("match_brief_base", match_brief_base)
        if match_brief is not None:
            act_extra_kw["match_brief"] = _slice_km_kwarg("match_brief", match_brief)
        if self.use_amp:
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                out = act_fn(
                    so.reshape(k_envs * team_size, -1),
                    ro.reshape(k_envs * team_size, NUM_RAYS, RAY_FEAT_DIM),
                    tk.reshape(k_envs * team_size, MAX_TOKENS, eff_tok_dim),
                    tm.reshape(k_envs * team_size, MAX_TOKENS),
                    rc,
                    state=sub_state,
                    deterministic=self.deterministic,
                    return_beliefs=False,
                    voice_film=vf_in,
                    radio_prev_emb=radio_prev_emb,
                    radio_mask=radio_mask,
                    nav_obs=nav_t,
                    temperature=self.temperature,
                    macro_radio_prev_emb=macro_radio_prev_emb,
                    macro_radio_prev_code=macro_radio_prev_code,
                    macro_radio_mask=macro_radio_mask,
                    team_size=team_size,
                    skip_macro_radio_tx=skip_mr_tx,
                    audio_obs=aud_t,
                    vis_obs=vis_t,
                    drop_base_stems=jam_drop,
                    return_log_prob=False,
                    slam_obs=slam_t,
                    ammo_cqb=eff_ammo_cqb,
                    **act_extra_kw,
                )
        else:
            out = act_fn(
                so.reshape(k_envs * team_size, -1),
                ro.reshape(k_envs * team_size, NUM_RAYS, RAY_FEAT_DIM),
                tk.reshape(k_envs * team_size, MAX_TOKENS, eff_tok_dim),
                tm.reshape(k_envs * team_size, MAX_TOKENS),
                rc,
                state=sub_state,
                deterministic=self.deterministic,
                return_beliefs=False,
                voice_film=vf_in,
                radio_prev_emb=radio_prev_emb,
                radio_mask=radio_mask,
                nav_obs=nav_t,
                temperature=self.temperature,
                macro_radio_prev_emb=macro_radio_prev_emb,
                macro_radio_prev_code=macro_radio_prev_code,
                macro_radio_mask=macro_radio_mask,
                team_size=team_size,
                skip_macro_radio_tx=skip_mr_tx,
                audio_obs=aud_t,
                vis_obs=vis_t,
                drop_base_stems=jam_drop,
                return_log_prob=False,
                slam_obs=slam_t,
                ammo_cqb=eff_ammo_cqb,
                **act_extra_kw,
            )

        self.last_out = out if self.capture_last_out else None

        new_st: AgentState = out["state"]
        if is_subset and stream_idx_t is not None:
            self.state.h_phys[stream_idx_t] = new_st.h_phys.to(self.state.h_phys.dtype)
            self.state.h_social[stream_idx_t] = new_st.h_social.to(self.state.h_social.dtype)
            self.state.prev_h[stream_idx_t] = new_st.prev_h.to(self.state.prev_h.dtype)
            self.state.prev_act[stream_idx_t] = new_st.prev_act.to(self.state.prev_act.dtype)
            self.state.has_prev[stream_idx_t] = new_st.has_prev.to(self.state.has_prev.dtype)
            if self.state.h_macro is not None and new_st.h_macro is not None:
                self.state.h_macro[stream_idx_t] = new_st.h_macro.to(self.state.h_macro.dtype)
            if self.state.macro_option is not None and new_st.macro_option is not None:
                self.state.macro_option[stream_idx_t] = new_st.macro_option.to(self.state.macro_option.dtype)
            if self.state.macro_timer is not None and new_st.macro_timer is not None:
                self.state.macro_timer[stream_idx_t] = new_st.macro_timer.to(self.state.macro_timer.dtype)
            if self.state.macro_prev_armed is not None and new_st.macro_prev_armed is not None:
                self.state.macro_prev_armed[stream_idx_t] = new_st.macro_prev_armed.to(self.state.macro_prev_armed.dtype)
            if self.state.macro_prev_alive is not None and new_st.macro_prev_alive is not None:
                self.state.macro_prev_alive[stream_idx_t] = new_st.macro_prev_alive.to(self.state.macro_prev_alive.dtype)
            if self.state.latched_vis_tokens is not None and new_st.latched_vis_tokens is not None:
                self.state.latched_vis_tokens[stream_idx_t] = new_st.latched_vis_tokens.to(
                    self.state.latched_vis_tokens.dtype
                )
            if self.state.latched_vis_valid is not None and new_st.latched_vis_valid is not None:
                self.state.latched_vis_valid[stream_idx_t] = new_st.latched_vis_valid.to(
                    self.state.latched_vis_valid.dtype
                )
            if self.state.vis_tick is not None and new_st.vis_tick is not None:
                self.state.vis_tick[stream_idx_t] = new_st.vis_tick.to(self.state.vis_tick.dtype)
            if self.state.h_spatial_mem is not None and new_st.h_spatial_mem is not None:
                self.state.h_spatial_mem[stream_idx_t] = new_st.h_spatial_mem.to(self.state.h_spatial_mem.dtype)
            if self.state.h_revisit_mem is not None and new_st.h_revisit_mem is not None:
                self.state.h_revisit_mem[stream_idx_t] = new_st.h_revisit_mem.to(self.state.h_revisit_mem.dtype)
            if self.state.h_gp_clr is not None and new_st.h_gp_clr is not None:
                self.state.h_gp_clr[stream_idx_t] = new_st.h_gp_clr.to(self.state.h_gp_clr.dtype)
            if self.state.prev_xy is not None and new_st.prev_xy is not None:
                self.state.prev_xy[stream_idx_t] = new_st.prev_xy.to(self.state.prev_xy.dtype)
        else:
            self.state = AgentState(
                h_phys=new_st.h_phys.to(self.state.h_phys.dtype),
                h_social=new_st.h_social.to(self.state.h_social.dtype),
                prev_h=new_st.prev_h.to(self.state.prev_h.dtype),
                prev_act=new_st.prev_act.to(self.state.prev_act.dtype),
                has_prev=new_st.has_prev.to(self.state.has_prev.dtype),
                h_macro=(
                    new_st.h_macro.to(self.state.h_macro.dtype)
                    if (self.state.h_macro is not None and new_st.h_macro is not None)
                    else self.state.h_macro
                ),
                macro_option=(
                    new_st.macro_option.to(self.state.macro_option.dtype)
                    if (self.state.macro_option is not None and new_st.macro_option is not None)
                    else self.state.macro_option
                ),
                macro_timer=(
                    new_st.macro_timer.to(self.state.macro_timer.dtype)
                    if (self.state.macro_timer is not None and new_st.macro_timer is not None)
                    else self.state.macro_timer
                ),
                macro_prev_armed=(
                    new_st.macro_prev_armed.to(self.state.macro_prev_armed.dtype)
                    if (self.state.macro_prev_armed is not None and new_st.macro_prev_armed is not None)
                    else self.state.macro_prev_armed
                ),
                macro_prev_alive=(
                    new_st.macro_prev_alive.to(self.state.macro_prev_alive.dtype)
                    if (self.state.macro_prev_alive is not None and new_st.macro_prev_alive is not None)
                    else self.state.macro_prev_alive
                ),
                latched_vis_tokens=(
                    new_st.latched_vis_tokens.to(self.state.latched_vis_tokens.dtype)
                    if (self.state.latched_vis_tokens is not None and new_st.latched_vis_tokens is not None)
                    else self.state.latched_vis_tokens
                ),
                latched_vis_valid=(
                    new_st.latched_vis_valid.to(self.state.latched_vis_valid.dtype)
                    if (self.state.latched_vis_valid is not None and new_st.latched_vis_valid is not None)
                    else self.state.latched_vis_valid
                ),
                vis_tick=(
                    new_st.vis_tick.to(self.state.vis_tick.dtype)
                    if (self.state.vis_tick is not None and new_st.vis_tick is not None)
                    else self.state.vis_tick
                ),
                h_spatial_mem=(
                    new_st.h_spatial_mem.to(self.state.h_spatial_mem.dtype)
                    if (self.state.h_spatial_mem is not None and new_st.h_spatial_mem is not None)
                    else self.state.h_spatial_mem
                ),
                h_revisit_mem=(
                    new_st.h_revisit_mem.to(self.state.h_revisit_mem.dtype)
                    if (self.state.h_revisit_mem is not None and new_st.h_revisit_mem is not None)
                    else self.state.h_revisit_mem
                ),
                h_gp_clr=(
                    new_st.h_gp_clr.to(self.state.h_gp_clr.dtype)
                    if (self.state.h_gp_clr is not None and new_st.h_gp_clr is not None)
                    else self.state.h_gp_clr
                ),
                prev_xy=(
                    new_st.prev_xy.to(self.state.prev_xy.dtype)
                    if (self.state.prev_xy is not None and new_st.prev_xy is not None)
                    else self.state.prev_xy
                ),
            )

        if (
            self.agent.use_macro_radio
            and self.macro_radio_bus is not None
            and sub_macro_bus is not None
            and rx_xy is not None
            and rx_alive is not None
            and rx_team is not None
        ):
            if "macro_radio_z_q" in out:
                mr_tx_emb = out["macro_radio_z_q"].reshape(k_envs, team_size, -1)
                mr_tx_code = out["macro_radio_code_ids"].reshape(k_envs, team_size)
            else:
                mr_tx_emb = sub_macro_bus.latched_emb
                mr_tx_code = sub_macro_bus.latched_code
            new_mbus = MacroRadioChannel.advance_state(
                sub_macro_bus, mr_tx_emb, mr_tx_code, rx_xy, rx_alive, rx_team, interval=MACRO_RADIO_INTERVAL
            )
            if is_subset and env_idx_t is not None:
                self.macro_radio_bus.latched_emb[env_idx_t] = new_mbus.latched_emb.to(self.macro_radio_bus.latched_emb.dtype)
                self.macro_radio_bus.latched_code[env_idx_t] = new_mbus.latched_code.to(self.macro_radio_bus.latched_code.dtype)
                self.macro_radio_bus.latched_xy[env_idx_t] = new_mbus.latched_xy.to(self.macro_radio_bus.latched_xy.dtype)
                self.macro_radio_bus.latched_alive[env_idx_t] = new_mbus.latched_alive.to(self.macro_radio_bus.latched_alive.dtype)
                self.macro_radio_bus.latched_team[env_idx_t] = new_mbus.latched_team.to(self.macro_radio_bus.latched_team.dtype)
                self.macro_radio_bus.timer[env_idx_t] = new_mbus.timer.to(self.macro_radio_bus.timer.dtype)
                self.macro_radio_bus.has_prev[env_idx_t] = new_mbus.has_prev.to(self.macro_radio_bus.has_prev.dtype)
            else:
                self.macro_radio_bus = MacroRadioBusState(
                    latched_emb=new_mbus.latched_emb.to(self.macro_radio_bus.latched_emb.dtype),
                    latched_code=new_mbus.latched_code.to(self.macro_radio_bus.latched_code.dtype),
                    latched_xy=new_mbus.latched_xy.to(self.macro_radio_bus.latched_xy.dtype),
                    latched_alive=new_mbus.latched_alive.to(self.macro_radio_bus.latched_alive.dtype),
                    latched_team=new_mbus.latched_team.to(self.macro_radio_bus.latched_team.dtype),
                    timer=new_mbus.timer.to(self.macro_radio_bus.timer.dtype),
                    has_prev=new_mbus.has_prev.to(self.macro_radio_bus.has_prev.dtype),
                )

        tx_id_out: torch.Tensor | None = None
        if (
            self.agent.use_vq_radio
            and self.radio_bus is not None
            and sub_bus is not None
            and "radio_z_q" in out
            and rx_xy is not None
            and rx_alive is not None
            and rx_team is not None
        ):
            tx_emb = out["radio_z_q"].reshape(k_envs, team_size, -1)
            tx_id = out["radio_code_ids"].reshape(k_envs, team_size)
            new_bus = RadioChannel.advance_state(
                sub_bus, tx_emb, tx_id, rx_xy, rx_alive, rx_team
            )
            if is_subset and env_idx_t is not None:
                self.radio_bus.prev_emb[env_idx_t] = new_bus.prev_emb.to(self.radio_bus.prev_emb.dtype)
                self.radio_bus.prev_id[env_idx_t] = new_bus.prev_id.to(self.radio_bus.prev_id.dtype)
                self.radio_bus.prev_xy[env_idx_t] = new_bus.prev_xy.to(self.radio_bus.prev_xy.dtype)
                self.radio_bus.prev_alive[env_idx_t] = new_bus.prev_alive.to(self.radio_bus.prev_alive.dtype)
                self.radio_bus.prev_team[env_idx_t] = new_bus.prev_team.to(self.radio_bus.prev_team.dtype)
                self.radio_bus.has_prev[env_idx_t] = new_bus.has_prev.to(self.radio_bus.has_prev.dtype)
            else:
                self.radio_bus = RadioBusState(
                    prev_emb=new_bus.prev_emb.to(self.radio_bus.prev_emb.dtype),
                    prev_id=new_bus.prev_id.to(self.radio_bus.prev_id.dtype),
                    prev_xy=new_bus.prev_xy.to(self.radio_bus.prev_xy.dtype),
                    prev_alive=new_bus.prev_alive.to(self.radio_bus.prev_alive.dtype),
                    prev_team=new_bus.prev_team.to(self.radio_bus.prev_team.dtype),
                    has_prev=new_bus.has_prev.to(self.radio_bus.has_prev.dtype),
                )
            if self.track_radio_codes:
                tx_id_out = tx_id.detach()

        acts_gpu = torch.stack([out["sim_move_dir"], out["aim_delta"], out["stance_act"]], dim=-1).to(
            torch.uint8
        ).reshape(k_envs, team_size, 3)
        callout_gpu: torch.Tensor | None = None
        if "callout_act" in out:
            callout_gpu = out["callout_act"].to(torch.uint8).reshape(k_envs, team_size)
        reload_gpu: torch.Tensor | None = None
        if "reload_act" in out:
            reload_gpu = out["reload_act"].to(torch.uint8).reshape(k_envs, team_size)

        if staging is not None:
            staging["pin_acts"][:k_envs].copy_(acts_gpu, non_blocking=True)
            radio_view: np.ndarray | None = None
            if tx_id_out is not None:
                staging["pin_radio"][:k_envs].copy_(tx_id_out, non_blocking=True)
                radio_view = staging["pin_radio_np"][:k_envs]
            callout_view: np.ndarray | None = None
            if callout_gpu is not None:
                staging["pin_callout"][:k_envs].copy_(callout_gpu, non_blocking=True)
                callout_view = staging["pin_callout_np"][:k_envs]
            reload_view: np.ndarray | None = None
            if reload_gpu is not None:
                staging["pin_reload"][:k_envs].copy_(reload_gpu, non_blocking=True)
                reload_view = staging["pin_reload_np"][:k_envs]
            ev = staging["event"]
            ev.record()
            self._pending_event = ev
            return {
                "sync": False,
                "event": ev,
                "acts_view": staging["pin_acts_np"][:k_envs],
                "radio_view": radio_view,
                "callout_view": callout_view,
                "reload_view": reload_view,
            }

        if tx_id_out is not None:
            self.last_radio_codes = tx_id_out.cpu().numpy()
        self.last_callouts = callout_gpu.cpu().numpy() if callout_gpu is not None else None
        self.last_reloads = reload_gpu.cpu().numpy() if reload_gpu is not None else None
        acts = acts_gpu.cpu().numpy()
        return {"sync": True, "result": (acts[..., 0], acts[..., 1], acts[..., 2])}

    def finish_batch_async(self, pending: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Complete an ``act_batch_async`` call and return ``(move, aim, act)``."""
        if pending.get("sync", True):
            return pending["result"]
        ev = pending["event"]
        ev.synchronize()
        if self._pending_event is ev:
            self._pending_event = None
        radio_view = pending.get("radio_view")
        if radio_view is not None:
            self.last_radio_codes = radio_view.copy()
        callout_view = pending.get("callout_view")
        self.last_callouts = callout_view.copy() if callout_view is not None else None
        reload_view = pending.get("reload_view")
        self.last_reloads = reload_view.copy() if reload_view is not None else None
        acts = pending["acts_view"].copy()
        return acts[..., 0], acts[..., 1], acts[..., 2]

    @torch.inference_mode()
    def act_batch(
        self,
        obs: Any,
        team: int | np.ndarray,
        team_size: int,
        *,
        env_indices: np.ndarray | None = None,
        ammo_cqb: bool | None = None,
        return_callout: bool = False,
        env_dims: torch.Tensor | np.ndarray | float | int | None = None,
        radio_range: torch.Tensor | np.ndarray | float | int | None = None,
        static_blueprint: torch.Tensor | None = None,
        static_tiles: torch.Tensor | None = None,
        match_brief_base: torch.Tensor | None = None,
        match_brief: torch.Tensor | None = None,
        km_per_env: bool = False,
        reload_mask: torch.Tensor | np.ndarray | None = None,
    ) -> Any:
        pending = self.act_batch_async(
            obs,
            team=team,
            team_size=team_size,
            env_indices=env_indices,
            ammo_cqb=ammo_cqb,
            env_dims=env_dims,
            radio_range=radio_range,
            static_blueprint=static_blueprint,
            static_tiles=static_tiles,
            match_brief_base=match_brief_base,
            match_brief=match_brief,
            km_per_env=km_per_env,
            reload_mask=reload_mask,
        )
        m, a, s = self.finish_batch_async(pending)
        if not return_callout:
            return m, a, s
        c = (
            self.last_callouts
            if self.last_callouts is not None
            else np.zeros_like(m, dtype=np.uint8)
        )
        return m, a, s, c
