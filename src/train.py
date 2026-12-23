"""MAPPO + CTDE + Mini-JEPA + Blended PFSP Self-Play Trainer for TactiSwarm 2D.

Trains our Scale-Agnostic Nano Tactical Swarm Model (``TactiSwarmAgent``) alongside a
training-only 6-component ``CTDECritic`` on the OpenMP C99 simulation engine:
  - Syte-proof ``DEFAULT_REWARD_WEIGHTS`` (``combat = 0.0`` by default; configurable via
    ``--combat-weight`` for TDM-collapse ablations).
  - Dual-side training: in every rollout, half the environments train the learner on Blue
    (Attack) and half on Red (Defend) so one shared policy masters both roles.
  - Mini-JEPA auxiliary losses: FiLM(z_phys)-modulated multi-step latent dynamics +
    TC-LeWM SIGReg anti-collapse + privileged occluded-enemy Belief Ghost supervision.
  - Blended PFSP opponent pool (scripted bots + historical checkpoints + latest self-copy)
    and EMAgnet forward-KL anchor (``--magnet-coef``) to prevent RPS cycling or drift.
  - CPU-hosted rollout storage + GPU minibatch updates (+ optional bf16/fp16 AMP) keeping
    peak GPU VRAM well below 2 GB even at ``--n-envs 512``.

Example:
    uv run python -m src.train --n-envs 256 --total-steps 5000000 --use-jepa --opponent pfsp
"""

from __future__ import annotations

import os

# Persist TorchInductor FX graphs at module import time (matching src/eval_v2.py) so
# pytest / Python callers importing src.train share ~/.cache/tactiswarm/inductor
# instead of cold-compiling into /tmp. Keep OMP_* inside __main__ so latency tests
# never inherit OMP_WAIT_POLICY=PASSIVE.
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault(
    "TORCHINDUCTOR_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "tactiswarm", "inductor"),
)

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    # Avoid reserved-vs-allocated CUDA fragmentation on long training jobs (must be set
    # before the CUDA allocator initializes; setdefault keeps any explicit user value).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import deque
from contextlib import nullcontext
import copy
from dataclasses import dataclass, fields as dataclass_fields
import hashlib
import inspect
import json
import math
import multiprocessing
from pathlib import Path
import queue
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Distribution

from sim.contract import (
    AIM_IDX_ZERO,
    AUDIO_DIM,
    AUDIO_EARS,
    CRITIC_MAP_DIM,
    DEFAULT_REWARD_WEIGHTS,
    GLOBAL_STATE_DIM,
    MAP_H,
    MAP_POOLS,
    MAP_SELECT_EXPLICIT,
    MAP_W,
    DEFAULT_RULE_FLAGS,
    MAX_AGENTS,
    MAX_TOKENS,
    MUTATOR_PRESETS,
    NAV_OBS_DIM,
    NUM_AIM_DELTAS,
    NUM_AIM_DELTAS_FINE,
    NUM_MOVE_DIRS,
    NUM_RAYS,
    NUM_CALLOUT_ACTS,
    NUM_REW_COMPS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_CQB,
    NUM_STANCE_ACTS_DYN,
    NUM_TOTAL_MAPS,
    OBS_POS_SCALE,
    POSTURE_ACT_CROUCH,
    POSTURE_ACT_PRONE,
    RAY_FEAT_DIM,
    REW_ANTI_STALL,
    REW_COMBAT,
    REW_SITE_PROG,
    REW_UTILITY,
    RULE_AMMO_CQB,
    RULE_COMMS_VOICE_ONLY,
    RULE_DYNAMIC_MOVEMENT,
    RULE_BALANCED_SPAWNS,
    RULE_CARD_DIM,
    RULE_FINE_AIM,
    RULE_HE_GRENADES,
    RULE_LIVE_SWEPT_NAV,
    RULE_LEGACY_ACOUSTICS,
    RULE_LEGACY_DEFUSE,
    RULE_LEGACY_FLASH,
    RULE_SMOKE_CQB_LOS,
    RULE_SMOOTH_NAV,
    RULE_TACTICAL_REALISM,
    RULE_TEAM_COMMS,
    SELF_OBS_DIM,
    SLAM_CHANNELS,
    SLAM_GRID,
    TOKEN_DIM,
    VIS_C,
    VIS_H,
    VIS_NUM_TOKENS,
    VIS_W,
    BatchObs,
    TSMutatorSpec,
    map_dims,
)
from sim.env import (
    BFS_UNREACHABLE,
    TactiSwarmVecEnv,
    preset_mutator,
    resolve_map_id,
    ts_get_max_threads,
    ts_set_num_threads,
)
from sim.posture import GpuBatchAutoPosture
from src.modalities import sample_structured_sensor_jam
from src.replay_bank import (
    DEFAULT_REPLAY_CHUNK_LEN,
    DEFAULT_REPLAY_CHUNKS,
    RowNormHingeRegularizer,
    WorldReplayBank,
    compute_replay_consolidation_loss,
    harvest_tactiswarm_replay_bank,
    measure_dormant_neuron_fraction,
)
from src.bot_pool import ScriptedBotPool
from src.bots import make_bot
from src.phase_timer import PHASE_TIMING_MODES, PhaseTimer
from src.horizon_pyramid import (
    CF_LATENT_DIM,
    CF_Q_BINS,
    CF_ROLLOUT_STEPS,
    HorizonPyramidTargets,
    PYRAMID_FIXED_HORIZONS,
    PYRAMID_GAMMAS,
    PYRAMID_GRID_SIZE,
    PYRAMID_LATENT_DIM,
    assemble_post_step_global_state,
    build_episode_walkable_mask,
    build_horizon_pyramid_targets,
    compute_foveal_enemy_targets,
    map_sim_winner_to_learner,
    slice_horizon_pyramid_targets,
)
from src.macro import (
    EpisodeMacroBuffer,
    GPUEpisodeMacroBuffer,
    MACRO_AUX_HORIZON_TICKS,
    MACRO_DECISION_INTERVAL,
    MACRO_NUM_OPTIONS,
    MACRO_RADIO_DIM,
    MACRO_RADIO_INTERVAL,
    MACRO_SWITCH_COST,
    MacroAuxHistoryRing,
    MacroAuxSiteHead,
    MacroRadioBusState,
    MacroRadioChannel,
    SPATIAL_MEM_CELLS,
    SPATIAL_MEM_DIM,
    compute_macro_aux_loss,
    compute_macro_triggers,
    compute_option_potential_torch,
    compute_option_shaping,
    compute_option_shaping_torch,
)
from src.metrics import EpisodeAccumulator, compute_team_spatial_spread, evaluate_matchup
from src.model import (
    ACTION_OH_DIM,
    STANCE_MASK_FILL,
    AgentState,
    CTDECritic,
    SquadPolicyWrapper,
    TactiSwarmAgent,
    apply_move_mask,
    apply_stance_mask,
    armed_relative_nav_features,
    gate_vq_radio_by_team_comms,
    compute_call_listener_loss,
    compute_callout_ppo_terms,
    compute_move_mask,
    compute_stance_mask,
    encode_factored_action,
    extract_spatial_wm_targets,
    load_checkpoint,
    masked_categorical_entropy,
    masked_categorical_kl,
    save_checkpoint,
    upgrade_agent_checkpoint,
    upgrade_critic_checkpoint,
)
from src.vq_radio import (
    VQ_CODE_DIM,
    RadioBusState,
    RadioChannel,
    RadioRxAuxHeads,
    RadioSemanticAnchorProjector,
    build_radio_anchor_embeddings,
    compute_rx_bias_reg,
    extract_heard_teammate_summary_targets,
    infer_grounding_targets,
)

SCRIPTED_BOT_NAMES = ("rush", "hold", "tactical")

# Persistent episode-atomic opponent slots (non-symmetric modes).
# Capped to 2 GPU neural slots (SLOT_LATEST_A + SLOT_SNAP_0) with staggered drain-before-reload;
# legacy slot indices 2 and 4 are preserved in opp_slot_counts (always 0) for telemetry compatibility.
SLOT_SCRIPTED = 0
SLOT_LATEST_A = 1
SLOT_LATEST_B = 2
SLOT_SNAP_0 = 3
SLOT_SNAP_1 = 4
NEURAL_OPP_SLOTS = (SLOT_LATEST_A, SLOT_SNAP_0)

# Categorical argument validation costs ~20% of rollout wall-clock at B=640 and never fires
# on our own logits; disable it globally for the trainer process.
Distribution.set_default_validate_args(False)


def _compute_retake_harvest_trigger_gpu(
    gs_prev: torch.Tensor,
    gs_next: torch.Tensor,
    dones_bool: torch.Tensor,
    env_is_retake: torch.Tensor,
    *,
    cleared_enabled: bool,
    cleared_min_fuse_norm: float,
    cleared_max_defuse_prog: float,
) -> torch.Tensor:
    """Return a scalar bool tensor matching ``PostPlantRetakeBank.find_all_harvest_envs().size > 0``.

    Excludes ``env_is_retake`` environments so retake episodes clearing the last T-attacker do
    not trigger spurious D2H global-state copies that CPU harvesting immediately discards.
    """
    prev_arm = (gs_prev[:, 7] > 0.5) | (gs_prev[:, 8] > 0.5)
    next_arm = (gs_next[:, 7] > 0.5) | (gs_next[:, 8] > 0.5)
    non_done_non_retake = (~dones_bool) & (~env_is_retake) & (gs_next[:, 12] > 0.0)
    has_plant_t = ((~prev_arm) & next_arm & non_done_non_retake).any()
    if cleared_enabled:
        has_cleared_t = (
            prev_arm
            & next_arm
            & non_done_non_retake
            & (gs_prev[:, 11] > 0.0)
            & (gs_next[:, 11] <= 0.0)
            & (gs_next[:, 10] >= cleared_min_fuse_norm)
            & (gs_next[:, 9] < cleared_max_defuse_prog)
        ).any()
        has_plant_t = has_plant_t | has_cleared_t
    return has_plant_t


# ---------------------------------------------------------------------------
# Phase 2A schedules (all expressed as a fraction of the run's total updates)
# ---------------------------------------------------------------------------


def cosine_anneal(frac: float, start: float, end: float) -> float:
    """Cosine interpolation ``start -> end`` over ``frac in [0, 1]``."""
    f = min(max(frac, 0.0), 1.0)
    return end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * f))


def magnet_schedule(frac: float, coef: float, warmup_frac: float, ramp_frac: float = 0.10) -> float:
    """EMAgnet weight: exactly 0 during warmup, then linear ramp to ``coef`` over ``ramp_frac``."""
    if coef <= 0.0 or frac < warmup_frac:
        return 0.0
    if ramp_frac <= 0.0:
        return coef
    return coef * min(1.0, (frac - warmup_frac) / ramp_frac)


def shaping_schedule(frac: float, init: float, final: float, warmup_frac: float) -> float:
    """Dense combat-shaping weight: cosine ``init -> final`` over the warmup, then held at ``final``."""
    if warmup_frac <= 0.0:
        return final
    return cosine_anneal(frac / warmup_frac, init, final) if frac < warmup_frac else final


def pfsp_scripted_prob(
    frac: float,
    opponent: str,
    scripted_warmup_frac: float,
    pfsp_scripted_floor: float = 0.50,
    pfsp_ramp_frac: float = 0.15,
) -> float:
    """Smooth scripted-bot assignment probability for episode-atomic PFSP curriculum."""
    if opponent == "scripted_mix":
        return 1.0
    if opponent == "self_play":
        return 0.0
    floor = min(max(float(pfsp_scripted_floor), 0.0), 1.0)
    if frac < scripted_warmup_frac:
        return 1.0
    if pfsp_ramp_frac <= 0.0:
        return floor
    t = min(max((frac - scripted_warmup_frac) / pfsp_ramp_frac, 0.0), 1.0)
    return float(1.0 - t * (1.0 - floor))


def compute_pfsp_partition(
    n_envs: int,
    scripted_frac: float = 0.25,
    snap_frac: float = 0.25,
) -> tuple[int, int, int]:
    """Partition ``n_envs`` into fixed contiguous ``(n_scripted, n_snap, n_dual)`` pools.

    Guarantees:
    - ``n_scripted + n_snap + n_dual == n_envs`` with all counts ``>= 0``.
    - For all ``n_envs >= 2``, global Blue and Red learner-team counts are strictly equal
      when paired with ``n_scr_b = (n_scripted + 1) // 2``, ``n_snap_b = n_snap // 2``.
    - For ``n_envs >= 6``, every pool with positive fraction receives at least 2 envs
      (1 Blue-learner + 1 Red-learner) whenever ``n_envs // 2 >= num_active_pools``.
    """
    n_e = int(n_envs)
    if n_e < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}")
    f_scr = float(scripted_frac)
    f_snap = float(snap_frac)
    if not (math.isfinite(f_scr) and math.isfinite(f_snap)):
        raise ValueError(f"Pool fractions must be finite, got scripted={scripted_frac}, snap={snap_frac}")
    if f_scr < 0.0 or f_snap < 0.0 or (f_scr + f_snap) > 1.0 + 1e-9:
        raise ValueError(
            f"Require 0 <= scripted_frac, snap_frac and scripted_frac + snap_frac <= 1.0; "
            f"got scripted={scripted_frac}, snap={snap_frac}"
        )
    f_dual = max(0.0, 1.0 - f_scr - f_snap)
    if f_dual < 1e-9:
        f_dual = 0.0

    # Priority order for ties: dual > scripted > snap
    fracs = (f_scr, f_snap, f_dual)
    tie_prio = (1, 0, 2)  # higher wins: dual(2) > scripted(1) > snap(0)

    if n_e == 1:
        best = max(range(3), key=lambda i: (fracs[i], tie_prio[i]))
        out = [0, 0, 0]
        out[best] = 1
        return (out[0], out[1], out[2])

    if n_e == 2:
        best = max(range(3), key=lambda i: (fracs[i], tie_prio[i]))
        out = [0, 0, 0]
        out[best] = 2
        return (out[0], out[1], out[2])

    active = [i for i in range(3) if fracs[i] > 0.0]
    if n_e in (3, 4, 5) and len(active) == 3:
        # Tiny smoke-test layout: 1 scripted (Blue), 1 snap (Red), remainder dual (B+R each).
        return (1, 1, n_e - 2)

    n_pairs = n_e // 2
    raw = [fracs[i] * n_pairs for i in range(3)]
    pairs = [int(math.floor(raw[i])) if fracs[i] > 0.0 else 0 for i in range(3)]
    rem = n_pairs - sum(pairs)
    if rem > 0:
        order = sorted(active, key=lambda i: (raw[i] - pairs[i], tie_prio[i]), reverse=True)
        for k in range(rem):
            pairs[order[k % len(order)]] += 1

    # Ensure every active pool gets at least 1 pair when enough pairs exist.
    if n_pairs >= len(active):
        for i in active:
            if pairs[i] == 0:
                donor = max(active, key=lambda j: (pairs[j], tie_prio[j]))
                if pairs[donor] > 1:
                    pairs[donor] -= 1
                    pairs[i] += 1

    n_scripted = 2 * pairs[0]
    n_snap = 2 * pairs[1]
    n_dual = n_e - n_scripted - n_snap
    if f_dual == 0.0 and n_dual > 0:
        # Odd n_envs with dual_frac == 0: assign leftover 1 env to larger active pool.
        if f_scr >= f_snap:
            n_scripted += n_dual
        else:
            n_snap += n_dual
        n_dual = 0
    return (n_scripted, n_snap, n_dual)


TIER1A_GAMMA_PER_CHANNEL: tuple[float, ...] = (
    0.998,  # REW_ROUND_WIN: 346t half-life (17.3s), 0.998^370 = 0.477 (3.0x vs 0.995)
    0.992,  # REW_SITE_PROG: 86t half-life (4.3s), BFS retake / site rotation
    0.997,  # REW_PLANT_DEFUSE: 231t half-life (11.5s), matches 240t bomb fuse
    0.985,  # REW_ANTI_STALL: 46t half-life (2.3s), local urgency
    0.980,  # REW_UTILITY: 34t half-life (1.7s), 0.98^12 = 0.785 flash/smoke window
    0.985,  # REW_COMBAT: 46t half-life (2.3s), micro-duel horizon
)
# Slice C3e: calibrated to longer contested defuse (440t fuse / 180t solo defuse)
# while preserving sharp 34t utility horizon for throw-tick CTDE flash/HE credit.
C3E_GAMMA_PER_CHANNEL: tuple[float, ...] = (
    0.998,  # REW_ROUND_WIN: 346t half-life (17.3s)
    0.996,  # REW_SITE_PROG: 173t half-life (8.7s), matches 180t solo defuse
    0.998,  # REW_PLANT_DEFUSE: 346t half-life (17.3s), matches 440t fuse
    0.985,  # REW_ANTI_STALL: 46t half-life (2.3s)
    0.980,  # REW_UTILITY: 34t half-life (1.7s)
    0.985,  # REW_COMBAT: 46t half-life (2.3s)
)
GAMMA_PER_CHANNEL_PRESETS: dict[str, tuple[float, ...]] = {
    "tier1a": TIER1A_GAMMA_PER_CHANNEL,
    "c3e": C3E_GAMMA_PER_CHANNEL,
}

R1_GAE_LAMBDA_PER_CHANNEL: tuple[float, ...] = (
    0.98,  # REW_ROUND_WIN
    0.95,  # REW_SITE_PROG
    0.98,  # REW_PLANT_DEFUSE
    0.95,  # REW_ANTI_STALL
    0.95,  # REW_UTILITY
    0.95,  # REW_COMBAT
)
GAE_LAMBDA_PER_CHANNEL_PRESETS: dict[str, tuple[float, ...]] = {
    "r1": R1_GAE_LAMBDA_PER_CHANNEL,
}


def parse_gamma_per_channel(
    spec: str | Sequence[float] | None,
    fallback_gamma: float = 0.995,
    *,
    n_comp: int = NUM_REW_COMPS,
) -> tuple[float, ...] | None:
    """Parse & validate ``--gamma-per-channel`` (``None`` -> scalar ``--gamma`` path).

    Accepts preset alias (``"tier1a"``), comma-separated string of ``n_comp`` floats,
    or a sequence of ``n_comp`` floats in ``[0.0, 1.0]``.
    """
    if not math.isfinite(float(fallback_gamma)) or not (0.0 <= float(fallback_gamma) <= 1.0):
        raise ValueError(f"fallback_gamma must be finite and in [0, 1], got {fallback_gamma}")
    if spec is None:
        return None
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return None
        key = raw.lower()
        if key in GAMMA_PER_CHANNEL_PRESETS:
            vals = GAMMA_PER_CHANNEL_PRESETS[key]
            if len(vals) != n_comp:
                raise ValueError(f"gamma preset {key!r} has length {len(vals)}, expected {n_comp}")
            return vals
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != n_comp:
            raise ValueError(
                f"--gamma-per-channel must be a preset ({sorted(GAMMA_PER_CHANNEL_PRESETS)}) "
                f"or {n_comp} comma-separated floats; got {spec!r}"
            )
        try:
            parsed = tuple(float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Invalid float in --gamma-per-channel={spec!r}") from exc
    else:
        parsed = tuple(float(x) for x in spec)
        if len(parsed) != n_comp:
            raise ValueError(f"gamma_per_channel must have length {n_comp}, got {len(parsed)}")
    for idx, g in enumerate(parsed):
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError(f"gamma_per_channel[{idx}] must be finite and in [0, 1], got {g}")
    return parsed


def parse_gae_lambda_per_channel(
    spec: str | Sequence[float] | None,
    fallback_lambda: float = 0.95,
    *,
    n_comp: int = NUM_REW_COMPS,
) -> tuple[float, ...] | None:
    """Parse & validate ``--gae-lambda-per-channel`` (``None`` -> scalar ``--gae-lambda`` path).

    Accepts preset alias (``"r1"``), comma-separated string of ``n_comp`` floats,
    or a sequence of ``n_comp`` floats in ``[0.0, 1.0]``.
    """
    if not math.isfinite(float(fallback_lambda)) or not (0.0 <= float(fallback_lambda) <= 1.0):
        raise ValueError(f"fallback_lambda must be finite and in [0, 1], got {fallback_lambda}")
    if spec is None:
        return None
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return None
        key = raw.lower()
        if key in GAE_LAMBDA_PER_CHANNEL_PRESETS:
            vals = GAE_LAMBDA_PER_CHANNEL_PRESETS[key]
            if len(vals) != n_comp:
                raise ValueError(f"gae_lambda preset {key!r} has length {len(vals)}, expected {n_comp}")
            return vals
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != n_comp:
            raise ValueError(
                f"--gae-lambda-per-channel must be a preset ({sorted(GAE_LAMBDA_PER_CHANNEL_PRESETS)}) "
                f"or {n_comp} comma-separated floats; got {spec!r}"
            )
        try:
            parsed = tuple(float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Invalid float in --gae-lambda-per-channel={spec!r}") from exc
    else:
        parsed = tuple(float(x) for x in spec)
        if len(parsed) != n_comp:
            raise ValueError(f"gae_lambda_per_channel must have length {n_comp}, got {len(parsed)}")
    for idx, lam in enumerate(parsed):
        if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
            raise ValueError(f"gae_lambda_per_channel[{idx}] must be finite and in [0, 1], got {lam}")
    return parsed


def kl_adaptive_lr_step(
    cur_agent_lr: float,
    kl_val: float,
    *,
    kl_low: float = 0.008,
    kl_high: float = 0.015,
    up_factor: float = 1.15,
    down_factor: float = 1.25,
    lr_min: float = 2.5e-5,
    lr_max: float = 7.5e-4,
    allow_increase: bool = True,
) -> float:
    """Deadband KL-adaptive actor LR update (asymmetric braking > boosting).

    Guards non-finite or non-positive KL values by returning ``cur_agent_lr`` unchanged
    (clamped to ``[lr_min, lr_max]``).
    """
    lo = float(lr_min)
    hi = max(lo, float(lr_max))
    cur = min(max(float(cur_agent_lr), lo), hi)
    if not math.isfinite(kl_val) or kl_val <= 0.0:
        return cur
    if kl_val > float(kl_high):
        return max(lo, cur / max(1.0, float(down_factor)))
    if kl_val < float(kl_low) and allow_increase:
        return min(hi, cur * max(1.0, float(up_factor)))
    return cur


def kickstart_schedule(pg_steps: int, kickstart_kl: float, kickstart_steps: int) -> float:
    """Linear decay schedule for forward-KL kickstarting to a frozen post-BC anchor."""
    if kickstart_kl <= 0.0 or kickstart_steps <= 0 or pg_steps >= kickstart_steps:
        return 0.0
    return float(kickstart_kl * max(0.0, 1.0 - float(max(0, pg_steps)) / float(kickstart_steps)))


def teacher_distill_schedule(
    frac: float,
    coef: float,
    horizon_frac: float = 0.25,
    *,
    released: bool = False,
) -> float:
    """Linear decay schedule for online teacher distillation over ``[0, horizon_frac]``.

    Returns ``0.0`` immediately once ``released`` is True (competence release) or once
    post-warmup training progress ``frac`` reaches ``horizon_frac``.
    """
    c = float(coef)
    h = float(horizon_frac)
    if released or c <= 0.0 or h <= 0.0 or frac >= h:
        return 0.0
    t = min(max(float(frac) / h, 0.0), 1.0)
    return float(c * (1.0 - t))


def should_release_teacher(
    rolling_eval_wr: float | None,
    teacher_baseline_wr: float | None,
    *,
    margin: float = 0.02,
) -> bool:
    """Return True when student rolling eval WR surpasses teacher baseline by ``margin`` (+2.0pp)."""
    if rolling_eval_wr is None or teacher_baseline_wr is None:
        return False
    r_wr = float(rolling_eval_wr)
    t_wr = float(teacher_baseline_wr)
    if not (math.isfinite(r_wr) and math.isfinite(t_wr)):
        return False
    return bool(r_wr >= t_wr + float(margin))


def retake_curriculum_schedule(
    frac: float,
    prob_init: float,
    prob_final: float,
    anneal_end: float = 0.75,
) -> float:
    """Linear decay schedule for post-plant retake curriculum probability.

    Gives dense post-plant retake exposure during early/mid RL while decaying to a small
    anti-forgetting floor (e.g. ``0.20 -> 0.05``) so Red retains strong pre-plant defense.
    """
    p0 = min(max(float(prob_init), 0.0), 1.0)
    p1 = min(max(float(prob_final), 0.0), 1.0)
    if p0 <= 0.0:
        return 0.0
    if anneal_end <= 0.0 or frac >= anneal_end:
        return p1
    t = min(max(float(frac) / float(anneal_end), 0.0), 1.0)
    return float(p0 + t * (p1 - p0))


def radio_ally_dropout_schedule(
    frac: float,
    target_prob: float,
    warmup_frac: float = 0.10,
    delay_frac: float = 0.10,
) -> float:
    """Delayed linear ramp ``0.0 -> target_prob`` over ``frac in [delay_frac, delay_frac + warmup_frac]``.

    Keeps full ``TS_TOK_ALLY`` observations during ``[0, delay_frac]`` (aligned with the
    kickstart window) so ``tx_proj`` and ``RadioRxAuxHeads`` warm up an audible, accurate
    radio embedding before ally-radar dropout ramps in.
    """
    p_tgt = min(max(float(target_prob), 0.0), 1.0)
    if p_tgt <= 0.0:
        return 0.0
    if warmup_frac <= 0.0:
        return p_tgt if frac >= delay_frac else 0.0
    if frac <= delay_frac:
        return 0.0
    if frac >= delay_frac + warmup_frac:
        return p_tgt
    t = min(max((float(frac) - float(delay_frac)) / float(warmup_frac), 0.0), 1.0)
    return float(p_tgt * t)


def resolve_bc_rl_hparams(
    args: argparse.Namespace,
    *,
    bc_active: bool,
    rl_warmstart: bool = False,
) -> dict[str, Any]:
    """Resolve None-sentinel RL hyperparameters for BC or RL-checkpoint warm-starts.

    When either ``bc_active`` or ``rl_warmstart`` is True, applies low-entropy,
    critic-calibrated warm-start defaults (with ``scripted_warmup_frac=0.0`` for
    RL-lineage checkpoints so self-play competence is preserved). Any explicitly
    provided value on ``args`` (i.e. not ``None``) always wins.
    """
    use_bfs_retake = bool(getattr(args, "use_bfs_retake", False))
    has_teacher = bool(getattr(args, "teacher_checkpoint", None))
    warmstart_active = bool(bc_active or rl_warmstart)
    defaults: dict[str, int | float] = (
        {
            "critic_warmup_updates": 24,
            "approach_shaping": 1.0,
            "aim_shaping": 0.25,
            "retake_shaping": 0.50 if use_bfs_retake else 0.0,
            "combat_weight_init": 0.50,
            "shaping_warmup_frac": 0.30,
            "scripted_warmup_frac": 0.0 if (rl_warmstart and not bc_active) else 0.25,
            "magnet_warmup_frac": 0.50,
            "kickstart_kl": 0.0 if has_teacher else 0.02,
            "ent_coef": 0.001,
            "ent_coef_final": 0.0003,
        }
        if warmstart_active
        else {
            "critic_warmup_updates": 4,
            "approach_shaping": 2.0,
            "aim_shaping": 0.5,
            "retake_shaping": 0.40,
            "combat_weight_init": 1.0,
            "shaping_warmup_frac": 0.40,
            "scripted_warmup_frac": 0.50,
            "magnet_warmup_frac": 0.60,
            "kickstart_kl": 0.0,
            "ent_coef": 0.006,
            "ent_coef_final": 0.001,
        }
    )
    resolved: dict[str, Any] = {}
    for field, default_val in defaults.items():
        val = getattr(args, field, None)
        if val is None:
            resolved[field] = default_val
        elif isinstance(default_val, int):
            resolved[field] = int(val)
        else:
            resolved[field] = float(val)
    return resolved


def objective_dist(self_obs: np.ndarray) -> np.ndarray:
    """Normalized distance ``d / 64`` to the active objective site from honest self obs.

    Targets Site A when A is armed, Site B when B is armed, or the nearer site before arming.
    """
    da = np.hypot(self_obs[..., 17], self_obs[..., 18])
    db = np.hypot(self_obs[..., 20], self_obs[..., 21])
    armed_a = self_obs[..., 23] > 0.5
    armed_b = self_obs[..., 24] > 0.5
    return np.where(armed_a, da, np.where(armed_b, db, np.minimum(da, db)))


def active_objective_dist(self_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalized distance ``d / 64`` and ``target_id`` to the active objective site.

    ``target_id`` codes:
      - 1: Site A armed
      - 2: Site B armed
      - 3: Site A actively channeled (pre-plant, ``prog_a > prog_b + 1e-4``)
      - 4: Site B actively channeled (pre-plant, ``prog_b > prog_a + 1e-4``)
      - 0: Neither armed nor uniquely channeled (nearer site ``min(da, db)``)
    """
    da = np.hypot(self_obs[..., 17], self_obs[..., 18]).astype(np.float32)
    db = np.hypot(self_obs[..., 20], self_obs[..., 21]).astype(np.float32)
    armed_a = self_obs[..., 23] > 0.5
    armed_b = self_obs[..., 24] > 0.5
    chan_a = (~armed_a) & (~armed_b) & (self_obs[..., 19] > self_obs[..., 22] + 1e-4)
    chan_b = (~armed_a) & (~armed_b) & (self_obs[..., 22] > self_obs[..., 19] + 1e-4)
    target_id = np.where(
        armed_a,
        1,
        np.where(armed_b, 2, np.where(chan_a, 3, np.where(chan_b, 4, 0))),
    ).astype(np.int8)
    dist = np.where(
        (target_id == 1) | (target_id == 3),
        da,
        np.where((target_id == 2) | (target_id == 4), db, np.minimum(da, db)),
    ).astype(np.float32)
    return dist, target_id


def _geo_ab_to_float_np(geo_ab: np.ndarray, expected_b: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(B, 2)`` uint8 (``255 == BFS_UNREACHABLE``) or float32 geodesic distances to ``(da, db)``."""
    arr = np.asarray(geo_ab)
    if arr.ndim != 2 or arr.shape != (expected_b, 2):
        raise ValueError(f"geo_ab must have shape ({expected_b}, 2), got {arr.shape}")
    if arr.dtype == np.uint8:
        f = arr.astype(np.float32) * np.float32(1.0 / 64.0)
        f[arr == BFS_UNREACHABLE] = np.nan
    else:
        f = arr.astype(np.float32, copy=False)
    return f[:, 0], f[:, 1]


def _select_site_geo_np(da: np.ndarray, db: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Select active-site geodesic distance matching ``tgt`` (0=nearer, 1/3=A, 2/4=B)."""
    da_fin = np.isfinite(da)
    db_fin = np.isfinite(db)
    d_min = np.where(da_fin & db_fin, np.minimum(da, db), np.where(da_fin, da, db))
    return np.where(
        (tgt == 1) | (tgt == 3),
        da,
        np.where((tgt == 2) | (tgt == 4), db, d_min),
    ).astype(np.float32)


def compute_step_shaping(
    so_prev: np.ndarray,
    so_next: np.ndarray,
    tk_prev: np.ndarray | None,
    tm_prev: np.ndarray | None,
    tk_next: np.ndarray | None,
    tm_next: np.ndarray | None,
    stance_act: np.ndarray | None,
    done_streams: np.ndarray,
    min_armed_dist: np.ndarray,
    *,
    approach_shaping: float = 2.0,
    aim_shaping: float = 0.5,
    retake_shaping: float = 0.40,
    geo_dist_prev: np.ndarray | None = None,
    geo_dist_next: np.ndarray | None = None,
    approach_shaping_mode: str = "euclidean",
    approach_pbrs_gamma: float = 0.995,
    geo_ab_prev: np.ndarray | None = None,
    geo_ab_next: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-exploit side-symmetric combat shaping & monotonic Red retake shaping.

    Returns ``(combat_shaping [B], retake_bonus [B], updated_min_armed_dist [B])``:
      - ``combat_shaping`` goes into the annealed ``REW_COMBAT`` channel:
        * Blue approach progress: active ONLY pre-plant when ``same_target``.
        * Red approach progress: active ONLY pre-plant when a site is actively channeled
          (``target_id in (3, 4)``) and ``same_target`` (0 penalty for flanking/off-angles).
        * When ``approach_shaping_mode == "geodesic_pbrs"``, uses exact Ng-et-al PBRS
          ``gamma * Phi(s') - Phi(s)`` over training-only geodesic BFS site distances
          ``geo_ab_prev`` / ``geo_ab_next`` with ``Phi(terminal_or_dead) = 0``.
        * Crosshair alignment + aligned fire trigger toward visible enemy.
      - ``retake_bonus`` goes into un-annealed ``REW_SITE_PROG``:
        * Monotonic high-watermark distance reduction for alive Red post-plant outside the
          armed site (clamped at 0.07 in Euclidean mode; floored at 0.0 with 0.10 per-step
          cap when training-only geodesic BFS ``geo_dist_prev`` / ``geo_dist_next`` are given).
    """
    if (geo_dist_prev is None) != (geo_dist_next is None):
        raise ValueError("geo_dist_prev and geo_dist_next must both be provided or both be None")
    if (geo_ab_prev is None) != (geo_ab_next is None):
        raise ValueError("geo_ab_prev and geo_ab_next must both be provided or both be None")
    mode = str(approach_shaping_mode).strip().lower()
    if mode not in ("euclidean", "geodesic_pbrs"):
        raise ValueError(
            f"approach_shaping_mode must be 'euclidean' or 'geodesic_pbrs', got {approach_shaping_mode!r}"
        )
    gamma_c = float(approach_pbrs_gamma)
    if not math.isfinite(gamma_c) or not (0.0 <= gamma_c <= 1.0):
        raise ValueError(f"approach_pbrs_gamma must be finite and in [0, 1], got {approach_pbrs_gamma}")
    if mode == "geodesic_pbrs" and approach_shaping != 0.0 and (geo_ab_prev is None or geo_ab_next is None):
        raise ValueError("geo_ab_prev and geo_ab_next are required when approach_shaping_mode='geodesic_pbrs'")
    use_geo = geo_dist_prev is not None and geo_dist_next is not None

    n = so_prev.shape[0]
    combat_shaping = np.zeros(n, dtype=np.float32)
    retake_bonus = np.zeros(n, dtype=np.float32)
    alive_prev = so_prev[:, 8] > 0.5
    alive_next = so_next[:, 8] > 0.5
    alive_both = alive_prev & alive_next
    done_b = np.asarray(done_streams, dtype=bool)
    valid_step = alive_both & (~done_b)

    d_prev, tgt_prev = active_objective_dist(so_prev)
    d_next, tgt_next = active_objective_dist(so_next)
    armed_prev = (tgt_prev == 1) | (tgt_prev == 2)
    armed_next = (tgt_next == 1) | (tgt_next == 2)
    same_target = tgt_prev == tgt_next
    same_armed = armed_prev & armed_next & same_target
    is_blue = so_prev[:, 9] < 0.5
    is_red = so_prev[:, 9] > 0.5

    if approach_shaping != 0.0:
        red_chan = (tgt_prev == 3) | (tgt_prev == 4)
        if mode == "geodesic_pbrs":
            assert geo_ab_prev is not None and geo_ab_next is not None
            da_prev, db_prev = _geo_ab_to_float_np(geo_ab_prev, n)
            da_next, db_next = _geo_ab_to_float_np(geo_ab_next, n)
            d_geo_prev = _select_site_geo_np(da_prev, db_prev, tgt_prev)
            d_geo_next = _select_site_geo_np(da_next, db_next, tgt_next)
            d_geo_prev_fin = np.isfinite(d_geo_prev)
            d_geo_next_fin = np.isfinite(d_geo_next)

            full_role = (is_blue & (~armed_prev)) | (is_red & red_chan)
            red_perim_role = is_red & (~armed_prev) & (~red_chan)
            if use_geo and retake_shaping != 0.0:
                red_armed_role = np.zeros_like(is_red)
            else:
                red_armed_role = is_red & armed_prev
            role_active = full_role | red_perim_role | red_armed_role

            floor = np.where(red_perim_role, np.float32(0.18), np.float32(0.0))
            d_prev_safe = np.where(d_geo_prev_fin, d_geo_prev, np.float32(0.0))
            d_next_safe = np.where(d_geo_next_fin, d_geo_next, np.float32(0.0))
            # Non-negative potential Phi(d) = max(0, 1.5 - max(d, floor)) >= 0 (1.5 > max 64x64 BFS 88/64=1.375)
            # so Phi(terminal_or_dead) = 0 never pays a positive suicide bonus and AFK strictly pays <= 0.
            phi_prev = np.maximum(np.float32(0.0), np.float32(1.5) - np.maximum(d_prev_safe, floor))
            phi_next = np.maximum(np.float32(0.0), np.float32(1.5) - np.maximum(d_next_safe, floor))

            is_term_or_dead = done_b | (~alive_next)
            nonterm_ok = (
                alive_prev & (~is_term_or_dead) & same_target & d_geo_prev_fin & d_geo_next_fin & role_active
            )
            term_ok = alive_prev & is_term_or_dead & d_geo_prev_fin & role_active
            pbrs_step = np.where(
                nonterm_ok,
                np.float32(gamma_c) * phi_next - phi_prev,
                np.where(term_ok, -phi_prev, np.float32(0.0)),
            )
            combat_shaping += (np.float32(approach_shaping) * pbrs_step).astype(np.float32)
        else:
            # Blue pre-plant + Red channeling get full telescoping progress.
            # Red pre-plant idle uses telescoping clamp max(d, 0.14): pulls Red out of spawn
            # onto the 9m site-defense perimeter with 0 oscillation exploit & 0 off-angle penalty inside 9m.
            # Red post-plant uses telescoping clamp max(d, 0.07) ONLY in Euclidean mode; disabled when
            # geodesic BFS retake shaping is active so Euclidean pull never fights compound walls.
            full_mask = valid_step & same_target & ((is_blue & (~armed_prev)) | (is_red & red_chan))
            red_perim_mask = valid_step & same_target & is_red & (~armed_prev) & (~red_chan)
            if use_geo and retake_shaping != 0.0:
                red_armed_mask = np.zeros_like(valid_step)
            else:
                red_armed_mask = valid_step & is_red & same_armed
            prog_full = d_prev - d_next
            prog_perim = np.maximum(d_prev, 0.14) - np.maximum(d_next, 0.14)
            prog_armed = np.maximum(d_prev, 0.07) - np.maximum(d_next, 0.07)
            combat_shaping += np.where(
                full_mask,
                approach_shaping * prog_full,
                np.where(
                    red_perim_mask,
                    approach_shaping * prog_perim,
                    np.where(red_armed_mask, approach_shaping * prog_armed, 0.0),
                ),
            ).astype(np.float32)

    if (
        aim_shaping != 0.0
        and tk_prev is not None
        and tm_prev is not None
        and tk_next is not None
        and tm_next is not None
        and stance_act is not None
    ):
        vis_prev, cos_prev = nearest_vis_enemy_cos(tk_prev, tm_prev)
        vis_next, cos_next = nearest_vis_enemy_cos(tk_next, tm_next)
        aim_prog = np.where(valid_step & vis_prev & vis_next, cos_next - cos_prev, 0.0)
        aligned_fire = np.where(valid_step & vis_prev & (stance_act == 2) & (cos_prev > 0.96), 0.12, 0.0)
        combat_shaping += (aim_shaping * (aim_prog + aligned_fire)).astype(np.float32)

    d_prev_c = np.maximum(d_prev, 0.07).astype(np.float32)
    d_next_c = np.maximum(d_next, 0.07).astype(np.float32)
    geo_prev_fin: np.ndarray | None = None
    geo_next_fin: np.ndarray | None = None
    if use_geo:
        assert geo_dist_prev is not None and geo_dist_next is not None
        geo_prev = np.asarray(geo_dist_prev, dtype=np.float32)
        geo_next = np.asarray(geo_dist_next, dtype=np.float32)
        geo_prev_fin = np.isfinite(geo_prev)
        geo_next_fin = np.isfinite(geo_next)
        d_prev_c = np.where(geo_prev_fin, np.maximum(geo_prev, 0.0), d_prev_c).astype(np.float32)
        d_next_c = np.where(geo_next_fin, np.maximum(geo_next, 0.0), d_next_c).astype(np.float32)

    new_min = min_armed_dist.astype(np.float32, copy=True)
    # Initialize watermark on first armed tick (False -> True transition or uninitialized armed state).
    just_armed = (~armed_prev) & armed_next & (~done_streams)
    new_min = np.where(just_armed, d_next_c, new_min)
    init_armed = armed_prev & np.isinf(new_min)
    new_min = np.where(init_armed, d_prev_c, new_min)

    if retake_shaping != 0.0:
        in_armed_site = (
            ((so_prev[:, 23] > 0.5) & (so_prev[:, 30] > 0.5))
            | ((so_prev[:, 24] > 0.5) & (so_prev[:, 30] < -0.5))
        )
        retake_active = valid_step & is_red & same_armed & (~in_armed_site)
        if use_geo:
            assert geo_prev_fin is not None and geo_next_fin is not None
            retake_active = retake_active & geo_prev_fin & geo_next_fin
        raw_prog = np.maximum(0.0, new_min - d_next_c)
        if use_geo:
            raw_prog = np.minimum(raw_prog, 0.10)
        retake_prog = np.where(retake_active, raw_prog, 0.0).astype(np.float32)
        new_min = np.where(retake_active, np.minimum(new_min, d_next_c), new_min)
        retake_bonus = (retake_shaping * retake_prog).astype(np.float32)

    new_min = np.where(done_streams | (~armed_next), np.inf, new_min).astype(np.float32)
    return combat_shaping, retake_bonus, new_min


def site_potential(self_obs: np.ndarray) -> np.ndarray:
    """Objective potential ``phi = -objective_dist(self_obs)`` from honest self obs."""
    return -objective_dist(self_obs)


def nearest_vis_enemy_cos(tokens: np.ndarray, token_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(has_vis [B], cos_aim [B])`` to nearest visible enemy from honest entity tokens."""
    is_vis = (tokens[..., 1] > 0.5) & (token_mask > 0)
    dist = np.where(is_vis, tokens[..., 10], 1e6)
    best_k = np.argmin(dist, axis=-1)
    idx = np.arange(tokens.shape[0])
    has_vis = is_vis[idx, best_k]
    fwd = tokens[idx, best_k, 8]
    right = tokens[idx, best_k, 9]
    norm = np.maximum(1e-6, np.hypot(fwd, right))
    cos_aim = np.where(has_vis, fwd / norm, 0.0).astype(np.float32)
    return has_vis, cos_aim


@torch.no_grad()
def active_objective_dist_torch(self_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch/GPU equivalent of :func:`active_objective_dist` (supports arbitrary leading dims)."""
    da = torch.hypot(self_obs[..., 17], self_obs[..., 18]).to(torch.float32)
    db = torch.hypot(self_obs[..., 20], self_obs[..., 21]).to(torch.float32)
    armed_a = self_obs[..., 23] > 0.5
    armed_b = self_obs[..., 24] > 0.5
    chan_a = (~armed_a) & (~armed_b) & (self_obs[..., 19] > self_obs[..., 22] + 1e-4)
    chan_b = (~armed_a) & (~armed_b) & (self_obs[..., 22] > self_obs[..., 19] + 1e-4)
    z = torch.zeros_like(armed_a, dtype=torch.int8)
    target_id = torch.where(
        armed_a,
        torch.ones_like(z),
        torch.where(
            armed_b,
            torch.full_like(z, 2),
            torch.where(chan_a, torch.full_like(z, 3), torch.where(chan_b, torch.full_like(z, 4), z)),
        ),
    )
    dist = torch.where(
        (target_id == 1) | (target_id == 3),
        da,
        torch.where((target_id == 2) | (target_id == 4), db, torch.minimum(da, db)),
    ).to(torch.float32)
    return dist, target_id


@torch.no_grad()
def nearest_vis_enemy_cos_torch(
    tokens: torch.Tensor, token_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch/GPU equivalent of :func:`nearest_vis_enemy_cos` (supports arbitrary leading dims)."""
    is_vis = (tokens[..., 1] > 0.5) & (token_mask > 0)
    dist = torch.where(is_vis, tokens[..., 10], torch.full_like(tokens[..., 10], 1e6))
    best_k = dist.argmin(dim=-1, keepdim=True)
    has_vis = torch.gather(is_vis, dim=-1, index=best_k).squeeze(-1)
    fwd = torch.gather(tokens[..., 8], dim=-1, index=best_k).squeeze(-1)
    right = torch.gather(tokens[..., 9], dim=-1, index=best_k).squeeze(-1)
    norm = torch.hypot(fwd, right).clamp_min(1e-6)
    cos_aim = torch.where(has_vis, fwd / norm, torch.zeros_like(fwd)).to(torch.float32)
    return has_vis, cos_aim


@torch.no_grad()
def _geo_ab_to_float_torch(geo_ab: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(..., 2)`` uint8 (``255 == BFS_UNREACHABLE``) or float32 geodesic distances to ``(da, db)``."""
    g = geo_ab.to(device=device)
    if g.dtype == torch.uint8:
        f = torch.where(
            g == BFS_UNREACHABLE,
            torch.full_like(g, float("nan"), dtype=torch.float32),
            g.to(torch.float32) * (1.0 / 64.0),
        )
    else:
        f = g.to(dtype=torch.float32)
    return f[..., 0], f[..., 1]


@torch.no_grad()
def _select_site_geo_torch(da: torch.Tensor, db: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Select active-site geodesic distance matching ``tgt`` (0=nearer, 1/3=A, 2/4=B)."""
    da_fin = torch.isfinite(da)
    db_fin = torch.isfinite(db)
    d_min = torch.where(da_fin & db_fin, torch.minimum(da, db), torch.where(da_fin, da, db))
    return torch.where(
        (tgt == 1) | (tgt == 3),
        da,
        torch.where((tgt == 2) | (tgt == 4), db, d_min),
    ).to(torch.float32)


@torch.no_grad()
def compute_step_shaping_gpu(
    so_seq: torch.Tensor,
    tk_seq: torch.Tensor | None,
    tm_seq: torch.Tensor | None,
    stance_seq: torch.Tensor | None,
    done_seq: torch.Tensor,
    min_armed_dist: torch.Tensor,
    *,
    approach_shaping: float = 2.0,
    aim_shaping: float = 0.5,
    retake_shaping: float = 0.40,
    geo_dist_seq: torch.Tensor | None = None,
    approach_shaping_mode: str = "euclidean",
    approach_pbrs_gamma: float = 0.995,
    geo_ab_seq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU rollout shaping matching :func:`compute_step_shaping` to ``< 1e-6``.

    Args:
        so_seq: ``(T + 1, B, SELF_OBS_DIM)`` self obs (slot ``T`` holds post-step/bootstrap obs).
        tk_seq: optional ``(T + 1, B, MAX_TOKENS, TOKEN_DIM)`` entity tokens.
        tm_seq: optional ``(T + 1, B, MAX_TOKENS)`` token validity masks.
        stance_seq: optional ``(T, B)`` discrete stance actions.
        done_seq: ``(T, B)`` bool episode termination flags.
        min_armed_dist: ``(B,)`` float32 carry-in high-watermark armed distance.
        geo_dist_seq: optional ``(T + 1, B)`` float32 training-only geodesic BFS distance to
            armed site (``nan`` where unarmed/dead/unreachable).
        approach_shaping_mode: ``"euclidean"`` (default) or ``"geodesic_pbrs"``.
        approach_pbrs_gamma: discount factor used in Ng-et-al PBRS ``gamma * Phi(s') - Phi(s)``.
        geo_ab_seq: optional ``(T + 1, B, 2)`` uint8 or float32 geodesic BFS distances to Sites A/B
            (required when ``approach_shaping_mode == "geodesic_pbrs"`` and ``approach_shaping != 0``).
    Returns:
        ``(combat_shaping [T, B], retake_bonus [T, B], updated_min_armed_dist [B])``.
    """
    mode = str(approach_shaping_mode).strip().lower()
    if mode not in ("euclidean", "geodesic_pbrs"):
        raise ValueError(
            f"approach_shaping_mode must be 'euclidean' or 'geodesic_pbrs', got {approach_shaping_mode!r}"
        )
    gamma_c = float(approach_pbrs_gamma)
    if not math.isfinite(gamma_c) or not (0.0 <= gamma_c <= 1.0):
        raise ValueError(f"approach_pbrs_gamma must be finite and in [0, 1], got {approach_pbrs_gamma}")
    if mode == "geodesic_pbrs" and approach_shaping != 0.0 and geo_ab_seq is None:
        raise ValueError("geo_ab_seq is required when approach_shaping_mode='geodesic_pbrs'")
    use_geo = geo_dist_seq is not None
    t_len = int(done_seq.shape[0])
    bsz = int(done_seq.shape[1])
    device = so_seq.device
    combat_shaping = torch.zeros((t_len, bsz), dtype=torch.float32, device=device)
    retake_bonus = torch.zeros((t_len, bsz), dtype=torch.float32, device=device)
    if t_len == 0:
        return combat_shaping, retake_bonus, min_armed_dist.to(dtype=torch.float32, device=device).clone()

    so_prev = so_seq[:t_len]
    so_next = so_seq[1 : t_len + 1]
    done_b = done_seq.bool()
    alive_prev = so_prev[..., 8] > 0.5
    alive_next = so_next[..., 8] > 0.5
    alive_both = alive_prev & alive_next
    valid_step = alive_both & (~done_b)

    d_all, tgt_all = active_objective_dist_torch(so_seq[: t_len + 1])
    d_prev = d_all[:t_len]
    d_next = d_all[1 : t_len + 1]
    tgt_prev = tgt_all[:t_len]
    tgt_next = tgt_all[1 : t_len + 1]

    armed_prev = (tgt_prev == 1) | (tgt_prev == 2)
    armed_next = (tgt_next == 1) | (tgt_next == 2)
    same_target = tgt_prev == tgt_next
    same_armed = armed_prev & armed_next & same_target
    is_blue = so_prev[..., 9] < 0.5
    is_red = so_prev[..., 9] > 0.5

    if approach_shaping != 0.0:
        red_chan = (tgt_prev == 3) | (tgt_prev == 4)
        if mode == "geodesic_pbrs":
            assert geo_ab_seq is not None
            if geo_ab_seq.ndim != 3 or geo_ab_seq.shape[0] < (t_len + 1) or geo_ab_seq.shape[1] != bsz or geo_ab_seq.shape[2] != 2:
                raise ValueError(
                    f"geo_ab_seq must have shape (>={t_len + 1}, {bsz}, 2), got {tuple(geo_ab_seq.shape)}"
                )
            da_all, db_all = _geo_ab_to_float_torch(geo_ab_seq[: t_len + 1], device)
            d_geo_all = _select_site_geo_torch(da_all, db_all, tgt_all)
            d_geo_prev = d_geo_all[:t_len]
            d_geo_next = d_geo_all[1 : t_len + 1]
            d_geo_prev_fin = torch.isfinite(d_geo_prev)
            d_geo_next_fin = torch.isfinite(d_geo_next)

            full_role = (is_blue & (~armed_prev)) | (is_red & red_chan)
            red_perim_role = is_red & (~armed_prev) & (~red_chan)
            if use_geo and retake_shaping != 0.0:
                red_armed_role = torch.zeros_like(is_red)
            else:
                red_armed_role = is_red & armed_prev
            role_active = full_role | red_perim_role | red_armed_role

            zero_tb = torch.zeros_like(d_geo_prev)
            floor = torch.where(red_perim_role, torch.full_like(d_geo_prev, 0.18), zero_tb)
            d_prev_safe = torch.where(d_geo_prev_fin, d_geo_prev, zero_tb)
            d_next_safe = torch.where(d_geo_next_fin, d_geo_next, zero_tb)
            phi_prev = (1.5 - torch.maximum(d_prev_safe, floor)).clamp_min(0.0)
            phi_next = (1.5 - torch.maximum(d_next_safe, floor)).clamp_min(0.0)

            is_term_or_dead = done_b | (~alive_next)
            nonterm_ok = (
                alive_prev & (~is_term_or_dead) & same_target & d_geo_prev_fin & d_geo_next_fin & role_active
            )
            term_ok = alive_prev & is_term_or_dead & d_geo_prev_fin & role_active
            pbrs_step = torch.where(
                nonterm_ok,
                float(gamma_c) * phi_next - phi_prev,
                torch.where(term_ok, -phi_prev, zero_tb),
            )
            combat_shaping = combat_shaping + float(approach_shaping) * pbrs_step
        else:
            full_mask = valid_step & same_target & ((is_blue & (~armed_prev)) | (is_red & red_chan))
            red_perim_mask = valid_step & same_target & is_red & (~armed_prev) & (~red_chan)
            if use_geo and retake_shaping != 0.0:
                red_armed_mask = torch.zeros_like(valid_step)
            else:
                red_armed_mask = valid_step & is_red & same_armed
            prog_full = d_prev - d_next
            prog_perim = d_prev.clamp_min(0.14) - d_next.clamp_min(0.14)
            prog_armed = d_prev.clamp_min(0.07) - d_next.clamp_min(0.07)
            zero_tb = torch.zeros_like(prog_full)
            combat_shaping = combat_shaping + torch.where(
                full_mask,
                float(approach_shaping) * prog_full,
                torch.where(
                    red_perim_mask,
                    float(approach_shaping) * prog_perim,
                    torch.where(red_armed_mask, float(approach_shaping) * prog_armed, zero_tb),
                ),
            )

    if (
        aim_shaping != 0.0
        and tk_seq is not None
        and tm_seq is not None
        and stance_seq is not None
    ):
        vis_all, cos_all = nearest_vis_enemy_cos_torch(tk_seq[: t_len + 1], tm_seq[: t_len + 1])
        vis_prev = vis_all[:t_len]
        vis_next = vis_all[1 : t_len + 1]
        cos_prev = cos_all[:t_len]
        cos_next = cos_all[1 : t_len + 1]
        zero_tb = torch.zeros_like(cos_prev)
        aim_prog = torch.where(valid_step & vis_prev & vis_next, cos_next - cos_prev, zero_tb)
        aligned_fire = torch.where(
            valid_step & vis_prev & (stance_seq == 2) & (cos_prev > 0.96),
            torch.full_like(cos_prev, 0.12),
            zero_tb,
        )
        combat_shaping = combat_shaping + float(aim_shaping) * (aim_prog + aligned_fire)

    # Exact O(log T) Hillis-Steele parallel prefix scan for monotonic Red retake watermark.
    init_min = min_armed_dist.to(dtype=torch.float32, device=device)
    inf_tb = torch.full((t_len, bsz), float("inf"), dtype=torch.float32, device=device)
    d_prev_c = d_prev.clamp_min(0.07)
    d_next_c = d_next.clamp_min(0.07)
    geo_prev_fin: torch.Tensor | None = None
    geo_next_fin: torch.Tensor | None = None
    if use_geo:
        assert geo_dist_seq is not None
        geo_prev = geo_dist_seq[:t_len].to(dtype=torch.float32, device=device)
        geo_next = geo_dist_seq[1 : t_len + 1].to(dtype=torch.float32, device=device)
        geo_prev_fin = torch.isfinite(geo_prev)
        geo_next_fin = torch.isfinite(geo_next)
        d_prev_c = torch.where(geo_prev_fin, geo_prev.clamp_min(0.0), d_prev_c)
        d_next_c = torch.where(geo_next_fin, geo_next.clamp_min(0.0), d_next_c)

    just_armed = (~armed_prev) & armed_next & (~done_b)
    reset_after = done_b | (~armed_next)
    if t_len > 1:
        m_in_is_inf = torch.cat([torch.isinf(init_min).unsqueeze(0), reset_after[:-1]], dim=0)
    else:
        m_in_is_inf = torch.isinf(init_min).unsqueeze(0)
    init_armed = armed_prev & m_in_is_inf

    if retake_shaping != 0.0:
        in_armed_site = (
            ((so_prev[..., 23] > 0.5) & (so_prev[..., 30] > 0.5))
            | ((so_prev[..., 24] > 0.5) & (so_prev[..., 30] < -0.5))
        )
        retake_active = valid_step & is_red & same_armed & (~in_armed_site)
        if use_geo:
            assert geo_prev_fin is not None and geo_next_fin is not None
            retake_active = retake_active & geo_prev_fin & geo_next_fin
    else:
        retake_active = torch.zeros((t_len, bsz), dtype=torch.bool, device=device)

    c_init = torch.where(retake_active, torch.minimum(d_prev_c, d_next_c), d_prev_c)
    c_pass = torch.where(retake_active, d_next_c, inf_tb)
    p_op = (~reset_after) & (~just_armed) & (~init_armed)
    c_op = torch.where(
        reset_after,
        inf_tb,
        torch.where(just_armed, d_next_c, torch.where(init_armed, c_init, c_pass)),
    )

    p_scan = p_op
    c_scan = c_op
    stride = 1
    while stride < t_len:
        p_prev = p_scan[:-stride]
        c_prev = c_scan[:-stride]
        p_cur = p_scan[stride:]
        c_cur = c_scan[stride:]
        p_next = p_prev & p_cur
        c_next = torch.where(p_cur, torch.minimum(c_prev, c_cur), c_cur)
        p_scan = torch.cat([p_scan[:stride], p_next], dim=0)
        c_scan = torch.cat([c_scan[:stride], c_next], dim=0)
        stride <<= 1

    m_out = torch.where(p_scan, torch.minimum(init_min.unsqueeze(0), c_scan), c_scan)
    if t_len > 1:
        m_in = torch.cat([init_min.unsqueeze(0), m_out[:-1]], dim=0)
    else:
        m_in = init_min.unsqueeze(0)

    if retake_shaping != 0.0:
        m_pre = torch.where(just_armed, d_next_c, torch.where(init_armed, d_prev_c, m_in))
        raw_prog = (m_pre - d_next_c).clamp(0.0, 0.10) if use_geo else (m_pre - d_next_c).clamp_min(0.0)
        retake_prog = torch.where(
            retake_active,
            raw_prog,
            torch.zeros_like(d_next_c),
        )
        retake_bonus = float(retake_shaping) * retake_prog

    return combat_shaping, retake_bonus, m_out[-1]


# T3: cover-safe non-combat oscillation shaping (issue #265), exactly as pre-registered in
# report/nav16_transit_validate/T3_PREREGISTRATION.md. The thresholds are frozen there.
T3_MOVE_WINDOW = 16  # commanded-move ticks: this tick and the 15 before it
T3_NET_MAX_M = 0.45  # net displacement over those ticks (the osc16 net threshold)
T3_CONTACT_HORIZON = 48  # unengaged: no contact tick in this tick and the 47 before it
T3_COVER_MIN_TICKS = 8  # exempt when crouched or leaning on at least 8 of the last 16 ticks
T3_ACT_FIRE, T3_ACT_UTILITY, T3_ACT_MELEE = 2, 3, 5
# The sim decrements smoke_cd before it checks ``smoke_cd == 0`` for a throw in the same step, so in
# the pre-step observation (so[15] = min(1, 0.1 * smoke_cd)) a throw needs smoke_cd <= 1.
T3_THROW_CD_OBS_MAX = 0.15


class T3OscTracker:
    """Per-stream state of the T3 penalty on unengaged oscillation ticks; carries history across rollouts.

    ``step_rollout`` returns, for every tick of a rollout, whether the agent behind each learner stream
    is oscillating while unengaged. A tick counts when all three conditions hold:

    1. Moving without getting anywhere. The agent made an active move on this tick and on each of the
       15 before it. An active move is a commanded move (``move != 0``) by an agent that is alive
       before and after the step, is not vaulting before or after it, and whose round does not end on
       that tick. The net displacement, from the position before the oldest of the 16 ticks to the
       position after this one, is under 0.45 m. This is the bout detector of ``eval_v2``.
    2. Unengaged. No contact tick among this tick and the 47 before it. A contact tick has an enemy
       token visible, or act 2 (fire) or act 5 (melee) commanded, or act 3 (utility) commanded when it
       actually throws (a charge held and a cooldown of 0 at the sim's check), or damage taken (hp
       lower than on the previous tick, the step-1 rule of ``tools/nav16_bout_windows.py``).
    3. Not in a cover posture. The agent was crouched or leaning (posture bits 0-2) on fewer than 8 of
       the last 16 ticks. ``cover_obs`` is deliberately not an exemption (it is 0.5 beside any wall).

    Standing still (``move == 0``) never counts. A round end (``done``) clears every history.
    """

    _NEVER = 1 << 20  # "ticks since the last contact" when the round has had none

    def __init__(self, n_streams: int, device: torch.device) -> None:
        w = T3_MOVE_WINDOW
        self.n_streams = int(n_streams)
        self.streak = torch.zeros(n_streams, dtype=torch.int32, device=device)
        self.since_contact = torch.full((n_streams,), self._NEVER, dtype=torch.int32, device=device)
        self.prev_hp = torch.zeros(n_streams, dtype=torch.float32, device=device)
        self.hp_valid = torch.zeros(n_streams, dtype=torch.bool, device=device)
        self.ring_x = torch.zeros((w, n_streams), dtype=torch.float32, device=device)
        self.ring_y = torch.zeros((w, n_streams), dtype=torch.float32, device=device)
        self.ring_cover = torch.zeros((w, n_streams), dtype=torch.bool, device=device)
        self.new_round = torch.ones(n_streams, dtype=torch.bool, device=device)
        self.k = 0

    @torch.no_grad()
    def step_rollout(
        self,
        self_seq: torch.Tensor,
        tok_seq: torch.Tensor,
        tmask_seq: torch.Tensor,
        move: torch.Tensor,
        stance: torch.Tensor,
        done: torch.Tensor,
        posture: torch.Tensor,
    ) -> torch.Tensor:
        """Advance over one rollout and return the ``[T, n_streams]`` bool mask of penalised ticks.

        ``self_seq``/``tok_seq``/``tmask_seq`` hold ``T + 1`` pre-step observations (the last one is the
        bootstrap observation, read as the post-step state of tick ``T - 1``). ``move``, ``stance`` and
        ``done`` are ``[T, n_streams]``: the commanded move index (0 = no move), the stance act, and
        whether the round ended on that tick. ``posture`` is the ``[T, n_streams]`` pre-step posture
        bitfield of ``env.get_agent_posture()``.
        """
        w = T3_MOVE_WINDOW
        t_len = int(move.shape[0])
        out = torch.zeros((t_len, self.n_streams), dtype=torch.bool, device=move.device)
        for t in range(t_len):
            so = self_seq[t]
            so_next = self_seq[t + 1]
            nr = self.new_round
            self.streak = torch.where(nr, torch.zeros_like(self.streak), self.streak)
            self.since_contact = torch.where(nr, torch.full_like(self.since_contact, self._NEVER), self.since_contact)
            self.hp_valid = self.hp_valid & ~nr

            alive = so[:, 8] > 0.5
            hp = so[:, 6].float()
            st = stance[t]
            enemy_visible = ((tmask_seq[t] > 0) & (tok_seq[t][..., 1] > 0.5)).any(dim=-1)
            throws = (st == T3_ACT_UTILITY) & (so[:, 13] > 0.0) & (so[:, 15] < T3_THROW_CD_OBS_MAX)
            damaged = self.hp_valid & (hp < self.prev_hp - 1e-6)
            contact = enemy_visible | (st == T3_ACT_FIRE) | (st == T3_ACT_MELEE) | throws | damaged
            self.since_contact = torch.where(
                contact,
                torch.zeros_like(self.since_contact),
                (self.since_contact + 1).clamp_max(self._NEVER),
            )

            slot = self.k % w
            self.ring_x[slot] = so[:, 0].float() * float(OBS_POS_SCALE)
            self.ring_y[slot] = so[:, 1].float() * float(OBS_POS_SCALE)
            self.ring_cover[slot] = alive & ((posture[t].to(torch.int32) & 7) != 0)

            active_move = (
                alive
                & (so_next[:, 8] > 0.5)
                & (move[t] != 0)
                & (so[:, 37] <= 0.5)
                & (so_next[:, 37] <= 0.5)
                & ~done[t]
            )
            self.streak = torch.where(active_move, self.streak + 1, torch.zeros_like(self.streak))
            oldest = (self.k + 1) % w
            net = torch.hypot(
                so_next[:, 0].float() * float(OBS_POS_SCALE) - self.ring_x[oldest],
                so_next[:, 1].float() * float(OBS_POS_SCALE) - self.ring_y[oldest],
            )
            in_cover = self.ring_cover.sum(dim=0) >= T3_COVER_MIN_TICKS
            out[t] = (
                (self.streak >= w)
                & (net < T3_NET_MAX_M)
                & (self.since_contact >= T3_CONTACT_HORIZON)
                & ~in_cover
            )

            self.prev_hp = hp.clone()  # hp is a view of the caller's buffer, rewritten every rollout
            self.hp_valid = torch.ones_like(self.hp_valid)
            self.new_round = done[t].clone()
            self.k += 1
        return out


def _reshape_gae_channel_tensor(
    t: torch.Tensor,
    name: str,
    n_comp: int,
    device: torch.device,
) -> torch.Tensor:
    if t.ndim == 0:
        return t.to(device=device, dtype=torch.float32).view(1, 1, 1)
    if t.ndim == 1 and t.shape[0] == n_comp:
        return t.to(device=device, dtype=torch.float32).view(1, 1, n_comp)
    if t.ndim == 3 and tuple(t.shape) == (1, 1, n_comp):
        return t.to(device=device, dtype=torch.float32)
    raise ValueError(
        f"{name} tensor shape must be (), ({n_comp},), or (1, 1, {n_comp}); got {tuple(t.shape)}"
    )


def validate_life_value(life_value: float, combat_weight: float | None) -> float:
    """Validate ``--life-value`` (issue #278 C2) and require a pinned ``--combat-weight`` when > 0."""
    lv = float(life_value)
    if not math.isfinite(lv) or lv < 0.0:
        raise ValueError(f"--life-value must be finite and >= 0.0, got {life_value!r}")
    if lv > 0.0 and combat_weight is None:
        raise ValueError(
            "--life-value > 0 requires --combat-weight to be pinned "
            "(RFC F4: the shaping schedule would rescale the death cost)"
        )
    return lv


@torch.no_grad()
def apply_life_value_cost(
    buf_rew: torch.Tensor,
    buf_alive: torch.Tensor,
    buf_alive_after: torch.Tensor,
    life_value: float,
) -> torch.Tensor:
    """Charge each alive->dead transition ``-life_value`` on ``REW_COMBAT`` in place (issue #278 C2).

    ``buf_alive_after`` must be read from each step's own pre-reset observation so deaths on
    round-ending ticks and at ``t = T - 1`` are charged, while agents already dead at step start
    (e.g. in a retake restore) are not. Returns the scalar death count tensor on device (no host
    sync). ``life_value == 0`` leaves ``buf_rew`` untouched.
    """
    lv = float(life_value)
    if not math.isfinite(lv) or lv < 0.0:
        raise ValueError(f"--life-value must be finite and >= 0.0, got {life_value!r}")
    expected = tuple(buf_rew.shape[:2])
    if tuple(buf_alive.shape) != expected:
        raise ValueError(f"buf_alive shape {tuple(buf_alive.shape)} must match buf_rew[:2] {expected}")
    if tuple(buf_alive_after.shape) != expected:
        raise ValueError(
            f"buf_alive_after shape {tuple(buf_alive_after.shape)} must match buf_rew[:2] {expected}"
        )
    if int(buf_rew.shape[-1]) <= REW_COMBAT:
        raise ValueError(
            f"apply_life_value_cost needs a COMBAT channel (index {REW_COMBAT}), got {buf_rew.shape[-1]}"
        )
    if lv == 0.0:
        return torch.zeros((), dtype=torch.int64, device=buf_rew.device)
    deaths = buf_alive.bool() & ~buf_alive_after.bool()
    buf_rew[..., REW_COMBAT] -= lv * deaths.to(buf_rew.dtype)
    return deaths.sum()


@torch.no_grad()
def compute_gae_gpu(
    buf_rew: torch.Tensor,
    buf_val: torch.Tensor,
    buf_done: torch.Tensor,
    next_val: torch.Tensor,
    gamma: float | torch.Tensor,
    gae_lambda: float | torch.Tensor,
    *,
    combat_alive_next: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(log T) parallel prefix scan decomposed GAE completely on device (zero host syncs).

    Supports scalar ``float`` or per-channel ``torch.Tensor`` (shape ``()``, ``(C,)``, or
    ``(1, 1, C)``) independently for both ``gamma`` and ``gae_lambda`` (bit-exact legacy
    behavior when both are scalars).

    ``combat_alive_next`` (``(T, streams)`` bool, ``--per-agent-termination``, issue #278 C1):
    whether each agent is still alive *after* step ``t``, read from that step's own observation
    before any reset or retake restore. When given, the COMBAT channel (``REW_COMBAT``) stops at
    the agent's death: it bootstraps 0 there instead of ``V(dead)``, because a dead agent earns no
    more COMBAT reward. The other channels keep the round-level ``done``. ``None`` is the legacy path.
    """
    t_len = int(buf_rew.shape[0])
    n_comp = int(buf_rew.shape[-1])
    nonterminal = (~buf_done.bool()).to(torch.float32).unsqueeze(-1)
    if combat_alive_next is not None:
        if tuple(combat_alive_next.shape) != tuple(buf_done.shape):
            raise ValueError(
                f"combat_alive_next shape {tuple(combat_alive_next.shape)} must match buf_done {tuple(buf_done.shape)}"
            )
        if n_comp <= REW_COMBAT:
            raise ValueError(f"combat_alive_next needs a COMBAT channel (index {REW_COMBAT}), got {n_comp} channels")
        nt_combat = (~buf_done.bool() & combat_alive_next.bool()).to(torch.float32).unsqueeze(-1)
        nonterminal = torch.cat(
            [
                nonterminal.expand(*buf_done.shape, REW_COMBAT),
                nt_combat,
                nonterminal.expand(*buf_done.shape, n_comp - REW_COMBAT - 1),
            ],
            dim=-1,
        )
    if t_len > 1:
        next_v = torch.cat([buf_val[1:], next_val.unsqueeze(0)], dim=0)
    else:
        next_v = next_val.unsqueeze(0)

    gamma_is_t = isinstance(gamma, torch.Tensor)
    lam_is_t = isinstance(gae_lambda, torch.Tensor)

    if gamma_is_t:
        g_t = _reshape_gae_channel_tensor(gamma, "gamma", n_comp, buf_rew.device)
        delta = buf_rew + g_t * next_v * nonterminal - buf_val
        if lam_is_t:
            lam_t = _reshape_gae_channel_tensor(gae_lambda, "gae_lambda", n_comp, buf_rew.device)
            decay = (g_t * lam_t) * nonterminal
        else:
            lam_f = float(gae_lambda)
            if not math.isfinite(lam_f) or not (0.0 <= lam_f <= 1.0):
                raise ValueError(f"gae_lambda must be finite and in [0, 1], got {gae_lambda}")
            decay = (g_t * lam_f) * nonterminal
    else:
        g_f = float(gamma)
        if not math.isfinite(g_f) or not (0.0 <= g_f <= 1.0):
            raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}")
        delta = buf_rew + g_f * next_v * nonterminal - buf_val
        if lam_is_t:
            lam_t = _reshape_gae_channel_tensor(gae_lambda, "gae_lambda", n_comp, buf_rew.device)
            decay = (g_f * lam_t) * nonterminal
        else:
            lam_f = float(gae_lambda)
            if not math.isfinite(lam_f) or not (0.0 <= lam_f <= 1.0):
                raise ValueError(f"gae_lambda must be finite and in [0, 1], got {gae_lambda}")
            decay = (g_f * lam_f) * nonterminal
    adv = delta
    stride = 1
    while stride < t_len:
        adv_head = adv[:-stride] + decay[:-stride] * adv[stride:]
        decay_head = decay[:-stride] * decay[stride:]
        adv = torch.cat([adv_head, adv[-stride:]], dim=0)
        decay = torch.cat([decay_head, decay[-stride:]], dim=0)
        stride <<= 1
    ret_comp = adv + buf_val
    return adv, ret_comp


@torch.no_grad()
def _compute_explained_variance_gpu(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    alive_mask: torch.Tensor,
    rew_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute pre-update explained variance completely on device (zero host syncs).

    Returns shape ``(8,)`` fp32 tensor:
      - ``[0..5]``: per-channel EV for ``ROUND_WIN, SITE_PROG, PLANT_DEFUSE, ANTI_STALL,
        UTILITY, COMBAT`` (all ticks for ``0..3``, ``alive_mask`` for ``4..5``).
      - ``[6]``: ``ev_round_win_alive`` (channel 0 restricted to ``alive_mask``).
      - ``[7]``: ``ev_weighted`` (scalar weighted return vs weighted value over all ticks).
    """
    yp = y_pred.float()
    yt = y_true.float()
    w = rew_weights.to(device=yt.device, dtype=torch.float32).view(1, 1, -1)
    yp_w = (yp * w).sum(dim=-1, keepdim=True)
    yt_w = (yt * w).sum(dim=-1, keepdim=True)

    y_all = torch.cat([yt, yt[..., 0:1], yt_w], dim=-1)
    p_all = torch.cat([yp, yp[..., 0:1], yp_w], dim=-1)
    e_all = y_all - p_all

    t_len, bsz = alive_mask.shape
    ones_m = torch.ones((t_len, bsz, 1), dtype=torch.float32, device=yt.device)
    alive_m = alive_mask.to(device=yt.device, dtype=torch.float32).unsqueeze(-1)
    m_all = torch.cat([ones_m.expand(-1, -1, 4), alive_m.expand(-1, -1, 3), ones_m], dim=-1)

    cnt = m_all.sum(dim=(0, 1))
    denom = cnt.clamp_min(1.0)
    y_mean = (y_all * m_all).sum(dim=(0, 1)) / denom
    e_mean = (e_all * m_all).sum(dim=(0, 1)) / denom
    var_y = (((y_all - y_mean.view(1, 1, 8)).pow(2)) * m_all).sum(dim=(0, 1)) / denom
    var_e = (((e_all - e_mean.view(1, 1, 8)).pow(2)) * m_all).sum(dim=(0, 1)) / denom
    valid = (cnt > 0.0) & (var_y > 1e-8)
    return torch.where(
        valid,
        1.0 - var_e / var_y.clamp_min(1e-8),
        torch.full_like(var_y, float("nan")),
    )


def factored_entropies(
    m_logits: torch.Tensor,
    a_logits: torch.Tensor,
    s_logits: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-head categorical entropies (move, aim, stance)."""
    def _ent(lg: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(lg, dim=-1)
        return -(lp.exp() * lp).sum(dim=-1)

    ent_s = masked_categorical_entropy(s_logits, stance_mask)
    return _ent(m_logits), _ent(a_logits), ent_s


# ---------------------------------------------------------------------------
# Slice R3: Prior-Anchored Masked KL (A1) & Event-Gated CAPS Smoothness (A2)
# ---------------------------------------------------------------------------

# RFC #32 §4 A1 tactical priors (floored >= 0.03 so rare utility/ping KL <= 3.5 nats):
#   aim_delta bins: {-45, -15, -5, 0, +5, +15, +45} deg
#   stance_act bins: {walk, sprint, fire, util, ping}
PRIOR_AIM_PROBS: tuple[float, ...] = (0.04, 0.09, 0.16, 0.42, 0.16, 0.09, 0.04)
PRIOR_STANCE_PROBS: tuple[float, ...] = (0.40, 0.25, 0.27, 0.05, 0.03)
PRIOR_MOVE_EGO_PROBS: tuple[float, ...] = (0.13, 0.30, 0.15, 0.09, 0.03, 0.03, 0.03, 0.09, 0.15)
PRIOR_MOVE_LOG_PROBS: tuple[float, ...] = tuple(0.0 for _ in range(NUM_MOVE_DIRS))
PRIOR_MOVE_EGO_LOG_PROBS: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_MOVE_EGO_PROBS)
PRIOR_AIM_LOG_PROBS: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_AIM_PROBS)
# RFC #128 C1a append-order 11-bin fine-aim priors (0..6 legacy angles; 7..10 = {-2, -0.5, +0.5, +2} deg).
# Keeps 0-deg hold mass near the 7-bin steady-state (0.40 vs 0.42) and caps total fine-bin prior mass
# at 0.08 (0.02 per fine bin) so Prior-KL preserves PRIOR_STANCE_PROBS (flash/smoke utility) without
# injecting aim jitter across the ~98.9% of agent-ticks that have no visible enemy inside +-3.75 deg.
PRIOR_AIM_PROBS_11: tuple[float, ...] = (
    0.04,
    0.08,
    0.14,
    0.40,
    0.14,
    0.08,
    0.04,
    0.02,
    0.02,
    0.02,
    0.02,
)
PRIOR_AIM_PROBS_11_START: tuple[float, ...] = (
    *(0.96 * p for p in PRIOR_AIM_PROBS),
    0.01,
    0.01,
    0.01,
    0.01,
)
PRIOR_AIM_LOG_PROBS_11: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_AIM_PROBS_11)


def prior_aim_log_probs_schedule(
    pg_steps_elapsed: int,
    *,
    num_aim_deltas: int = NUM_AIM_DELTAS,
    anneal_steps: int = 2_000_000,
    upgraded_from_legacy: bool = False,
) -> tuple[float, ...]:
    """Return aim-head prior log-probabilities for the current PG step (RFC #128 C1a).

    For legacy 7-bin heads returns ``PRIOR_AIM_LOG_PROBS`` verbatim. For 11-bin heads
    upgraded from a legacy 7-bin checkpoint (``upgraded_from_legacy=True``), linearly
    interpolates in probability space from ``PRIOR_AIM_PROBS_11_START`` (``alpha=0``)
    to ``PRIOR_AIM_PROBS_11`` (``alpha=1``) over ``anneal_steps`` PG agent-steps to
    eliminate step-0 Prior-KL shock under ``-3.5`` split-mass fine-row initialization.
    """
    if int(num_aim_deltas) != int(NUM_AIM_DELTAS_FINE):
        return PRIOR_AIM_LOG_PROBS
    if not upgraded_from_legacy or int(anneal_steps) <= 0:
        return PRIOR_AIM_LOG_PROBS_11
    alpha = min(1.0, max(0.0, float(max(0, int(pg_steps_elapsed))) / float(int(anneal_steps))))
    if alpha >= 1.0:
        return PRIOR_AIM_LOG_PROBS_11
    return tuple(
        math.log((1.0 - alpha) * p0 + alpha * p1)
        for p0, p1 in zip(PRIOR_AIM_PROBS_11_START, PRIOR_AIM_PROBS_11)
    )


PRIOR_STANCE_LOG_PROBS: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_STANCE_PROBS)
# RFC #128 C3 conservative 7-stance CQB priors (0..4 legacy stances; 5=MELEE, 6=SWITCH_SIDEARM).
# Caps melee/switch prior mass at 0.01 each since MELEE & SWITCH stay valid on ~95% of ticks,
# preventing air-stabbing / weapon-swap bloat while keeping KL finite.
PRIOR_STANCE_PROBS_7: tuple[float, ...] = (0.39, 0.24, 0.27, 0.05, 0.03, 0.01, 0.01)
PRIOR_STANCE_PROBS_7_START: tuple[float, ...] = (
    *(0.99 * p for p in PRIOR_STANCE_PROBS),
    0.005,
    0.005,
)
PRIOR_STANCE_LOG_PROBS_7: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_STANCE_PROBS_7)
# RFC #188 M3 8-stance priors (7 = EVADE): a 0.005 EVADE mass keeps the KL finite while it pulls against
# spawn-to-site evade spam (EVADE is valid on most ticks off cooldown).
PRIOR_STANCE_PROBS_8: tuple[float, ...] = (*(0.995 * p for p in PRIOR_STANCE_PROBS_7), 0.005)
PRIOR_STANCE_LOG_PROBS_8: tuple[float, ...] = tuple(math.log(p) for p in PRIOR_STANCE_PROBS_8)


def _prior_stance_probs_8_start(src_num_stance_acts: int) -> tuple[float, ...]:
    """Step-0 8-stance prior for a head upgraded from ``src_num_stance_acts`` (new rows near zero mass)."""
    if int(src_num_stance_acts) >= int(NUM_STANCE_ACTS_CQB):
        return (*(0.998 * p for p in PRIOR_STANCE_PROBS_7), 0.002)
    return (*(0.99 * p for p in PRIOR_STANCE_PROBS), 0.004, 0.004, 0.002)


def prior_stance_log_probs_schedule(
    pg_steps_elapsed: int,
    *,
    num_stance_acts: int = NUM_STANCE_ACTS,
    anneal_steps: int = 2_000_000,
    upgraded_from_legacy: bool = False,
    src_num_stance_acts: int = NUM_STANCE_ACTS,
) -> tuple[float, ...]:
    """Return stance-head prior log-probabilities for the current PG step (RFC #128 C3, RFC #188 M3).

    8-action heads (``EVADE`` appended) use ``PRIOR_STANCE_PROBS_8``; when upgraded from a smaller head
    (``src_num_stance_acts``) they anneal from a start prior that gives the new actions near-zero mass.

    For legacy 5-action heads returns ``PRIOR_STANCE_LOG_PROBS`` verbatim. For 7-action
    CQB heads upgraded from a legacy 5-action checkpoint (``upgraded_from_legacy=True``),
    linearly interpolates in probability space from ``PRIOR_STANCE_PROBS_7_START``
    (``alpha=0``) to ``PRIOR_STANCE_PROBS_7`` (``alpha=1``) over ``anneal_steps`` PG
    agent-steps to eliminate step-0 Prior-KL shock under ``-3.5`` CQB row initialization.
    """
    if int(num_stance_acts) == int(NUM_STANCE_ACTS_DYN):
        if not upgraded_from_legacy or int(anneal_steps) <= 0:
            return PRIOR_STANCE_LOG_PROBS_8
        alpha8 = min(1.0, max(0.0, float(max(0, int(pg_steps_elapsed))) / float(int(anneal_steps))))
        if alpha8 >= 1.0:
            return PRIOR_STANCE_LOG_PROBS_8
        start8 = _prior_stance_probs_8_start(src_num_stance_acts)
        return tuple(math.log((1.0 - alpha8) * p0 + alpha8 * p1) for p0, p1 in zip(start8, PRIOR_STANCE_PROBS_8))
    if int(num_stance_acts) != int(NUM_STANCE_ACTS_CQB):
        return PRIOR_STANCE_LOG_PROBS
    if not upgraded_from_legacy or int(anneal_steps) <= 0:
        return PRIOR_STANCE_LOG_PROBS_7
    alpha = min(1.0, max(0.0, float(max(0, int(pg_steps_elapsed))) / float(int(anneal_steps))))
    if alpha >= 1.0:
        return PRIOR_STANCE_LOG_PROBS_7
    return tuple(
        math.log((1.0 - alpha) * p0 + alpha * p1)
        for p0, p1 in zip(PRIOR_STANCE_PROBS_7_START, PRIOR_STANCE_PROBS_7)
    )


def compute_prior_kl_loss(
    m_logits: torch.Tensor,
    a_logits: torch.Tensor,
    s_logits: torch.Tensor,
    alive_mask_f: torch.Tensor,
    *,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
    head_mult: tuple[float, float, float] = (1.0, 1.0, 0.7),
    prior_move_logits: torch.Tensor | None = None,
    prior_aim_logits: torch.Tensor | None = None,
    prior_stance_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Prior-Anchored Masked KL regularization (RFC #32 §4 A1).

    Replaces uniform Shannon entropy ``-H(pi)`` with ``+KL(pi || p_0^masked)`` using
    ``masked_categorical_kl`` in fp32 so 1-action ``{walk}`` ticks have exact ``0.0`` KL.
    Returns ``(kl_weighted, kl_m_mean, kl_a_mean, kl_s_mean)``.
    """
    dev = m_logits.device
    q_m = (
        prior_move_logits
        if prior_move_logits is not None
        else torch.zeros((NUM_MOVE_DIRS,), dtype=torch.float32, device=dev)
    )
    q_a = (
        prior_aim_logits
        if prior_aim_logits is not None
        else torch.tensor(
            PRIOR_AIM_LOG_PROBS_11 if a_logits.shape[-1] == NUM_AIM_DELTAS_FINE else PRIOR_AIM_LOG_PROBS,
            dtype=torch.float32,
            device=dev,
        )
    )
    q_s = (
        prior_stance_logits
        if prior_stance_logits is not None
        else torch.tensor(
            {NUM_STANCE_ACTS_CQB: PRIOR_STANCE_LOG_PROBS_7, NUM_STANCE_ACTS_DYN: PRIOR_STANCE_LOG_PROBS_8}.get(
                int(s_logits.shape[-1]), PRIOR_STANCE_LOG_PROBS
            ),
            dtype=torch.float32,
            device=dev,
        )
    )
    kl_m = masked_categorical_kl(m_logits, q_m.expand_as(m_logits), move_mask)
    kl_a = masked_categorical_kl(a_logits, q_a.expand_as(a_logits), None)
    kl_s = masked_categorical_kl(s_logits, q_s.expand_as(s_logits), stance_mask)

    alive_f = alive_mask_f.to(torch.float32)
    denom = alive_f.sum().clamp_min(1.0)
    kl_m_mean = (kl_m * alive_f).sum() / denom
    kl_a_mean = (kl_a * alive_f).sum() / denom
    kl_s_mean = (kl_s * alive_f).sum() / denom
    kl_weighted = head_mult[0] * kl_m_mean + head_mult[1] * kl_a_mean + head_mult[2] * kl_s_mean
    return kl_weighted, kl_m_mean, kl_a_mean, kl_s_mean


def _sym_kl_sg(logits_prev: torch.Tensor, logits_curr: torch.Tensor) -> torch.Tensor:
    """Symmetric stop-grad KL ``0.5 * (KL(sg(p) || q) + KL(sg(q) || p))`` in fp32."""
    lp_prev = F.log_softmax(logits_prev.float(), dim=-1)
    lp_curr = F.log_softmax(logits_curr.float(), dim=-1)
    p_prev_sg = lp_prev.detach().exp()
    p_curr_sg = lp_curr.detach().exp()
    kl_pq = (p_prev_sg * (lp_prev.detach() - lp_curr)).sum(dim=-1).clamp_min(0.0)
    kl_qp = (p_curr_sg * (lp_curr.detach() - lp_prev)).sum(dim=-1).clamp_min(0.0)
    return 0.5 * (kl_pq + kl_qp)


def _sym_kl_sg_masked(
    logits_prev: torch.Tensor,
    logits_curr: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask-safe fp32 symmetric stop-grad KL strictly over valid ``mask`` entries.

    Re-normalizes ``log_softmax`` over ``mask`` (zero ``STANCE_MASK_FILL`` leakage) and
    returns exact ``0.0`` whenever ``mask`` has ``<= 1`` valid action.
    """
    if mask is None:
        return _sym_kl_sg(logits_prev, logits_curr)
    m = mask.bool()
    valid_cnt = m.sum(dim=-1)
    has_multi = valid_cnt > 1
    lp_raw = logits_prev.float().masked_fill(~m, float(STANCE_MASK_FILL))
    lc_raw = logits_curr.float().masked_fill(~m, float(STANCE_MASK_FILL))
    with torch.no_grad():
        neg_inf = torch.full_like(lp_raw, float("-inf"))
        has_any = (valid_cnt > 0).unsqueeze(-1)
        lp_max = torch.where(has_any, torch.where(m, lp_raw, neg_inf).amax(dim=-1, keepdim=True), torch.zeros_like(lp_raw[..., :1]))
        lc_max = torch.where(has_any, torch.where(m, lc_raw, neg_inf).amax(dim=-1, keepdim=True), torch.zeros_like(lc_raw[..., :1]))

    zeros_like = torch.zeros_like(lp_raw)
    lp_shift = torch.where(m, lp_raw - lp_max, zeros_like)
    lc_shift = torch.where(m, lc_raw - lc_max, zeros_like)
    ep = torch.where(m, torch.exp(lp_shift), zeros_like)
    ec = torch.where(m, torch.exp(lc_shift), zeros_like)
    zp = ep.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    zc = ec.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    lp_prev = lp_shift - torch.log(zp)
    lp_curr = lc_shift - torch.log(zc)

    p_prev_sg = torch.where(m, (ep / zp).detach(), zeros_like)
    p_curr_sg = torch.where(m, (ec / zc).detach(), zeros_like)
    kl_pq = torch.where(m, p_prev_sg * (lp_prev.detach() - lp_curr), zeros_like).sum(dim=-1).clamp_min(0.0)
    kl_qp = torch.where(m, p_curr_sg * (lp_curr.detach() - lp_prev), zeros_like).sum(dim=-1).clamp_min(0.0)
    sym = 0.5 * (kl_pq + kl_qp)
    return torch.where(has_multi, sym, torch.zeros_like(sym))


def compute_event_gated_caps_loss(
    m_logits: torch.Tensor,
    a_logits: torch.Tensor,
    mb_self: torch.Tensor,
    mb_tok: torch.Tensor,
    mb_tmask: torch.Tensor,
    mb_done_prev: torch.Tensor,
    mb_alive: torch.Tensor,
    *,
    s_logits: torch.Tensor | None = None,
    stance_mask: torch.Tensor | None = None,
    caps_stance_weight: float = 0.0,
    nav_obs: torch.Tensor | None = None,
    prev_move: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
    gate_aim_on_visible: bool = False,
) -> torch.Tensor:
    """Boundary- & event-gated symmetric stop-grad CAPS smoothness loss (RFC #32 §4 A2).

    Penalizes consecutive-tick aim & move (and optional mask-safe stance) dithering only on
    calm transit transitions (``m_calm == 1``), gating off across episode resets/deaths and
    on any alert event:
      - visible enemy count change (``TS_TOK_ENEMY``)
      - HP (``so[6]``), armor (``so[38]``), or shield (``so[48]``) decrease, or
        suppression (``so[35]``) increase
      - fresh combat sound (``TS_TOK_SOUND``, ``ttl_norm >= 0.93``, kind in ``{0.5, 2.0, 2.5}``)
      - site arming state flip (``so[23]`` or ``so[24]``)
    When ``gate_aim_on_visible=True`` (RFC #128 C1b), aim CAPS additionally gates off on any
    transition where at least one visible enemy is present at ``t`` or ``t+1`` so active
    firefight micro-aiming is never penalized while calm-transit aim CAPS stays active.
    Move CAPS additionally gates off (keeping aim CAPS smooth) on move-mask flips, obstacle
    velocity stalls (``prev_move != 0``, not vaulting, ``spd < 1.0``), and forward swept
    clearance collapse (``nav_obs[..., 0]`` dropping below ``0.06``).
    Stance CAPS additionally gates off on stance-mask flips (cooldown/ammo/stamina transitions)
    and bomb-site boundary crossings (``so[30]``).
    """
    csw = float(caps_stance_weight)
    if not math.isfinite(csw) or csw < 0.0:
        raise ValueError(f"caps_stance_weight must be finite and >= 0.0, got {caps_stance_weight}")
    t_len = int(m_logits.shape[0])
    if t_len <= 1:
        return m_logits.new_zeros((), dtype=torch.float32)

    boundary = (~mb_done_prev[1:].bool()) & mb_alive[:-1].bool() & mb_alive[1:].bool()

    # Visible enemy count change (TS_TOK_ENEMY = kind index 1).
    vis_enemy_cnt = ((mb_tmask > 0.5) & (mb_tok[..., 1] > 0.5)).sum(dim=-1)
    vis_changed = vis_enemy_cnt[1:] != vis_enemy_cnt[:-1]

    # Combat impact / suppression transition.
    hp_drop = mb_self[1:, :, 6] < (mb_self[:-1, :, 6] - 1e-5)
    armor_drop = mb_self[1:, :, 38] < (mb_self[:-1, :, 38] - 1e-5)
    shield_drop = mb_self[1:, :, 48] < (mb_self[:-1, :, 48] - 1e-5)
    supp_rise = mb_self[1:, :, 35] > (mb_self[:-1, :, 35] + 1e-5)

    # Fresh combat sound heard: gunshot (0.5), door_breach (2.0), flash_pop (2.5),
    # HE_BLAST (kind 12 -> 6.0, >= 5.75) at ttl_norm >= 0.93; CQB tactile body-bump
    # rustle (kind 8 -> 4.0, ttl in {4, 3} -> ttl_norm >= 0.18); CQB melee slash
    # (kind 9 -> 4.5, ttl = 8 -> ttl_norm = 0.50, >= 0.43); or live HE_WARN
    # (kind 11 -> 5.5 in [5.25, 5.75]) within 7.0 m (t[10] <= 7.0 / 32.0) independent
    # of ttl_norm so agents are never penalized by CAPS for snap-sprinting away from
    # an incoming frag. Ignores footsteps (0.0).
    snd_dist = mb_tok[1:, ..., 10]
    snd_kind = mb_tok[1:, ..., 14]
    snd_ttl = mb_tok[1:, ..., 15]
    is_combat_snd = (
        ((snd_kind - 0.5).abs() < 0.1)
        | ((snd_kind - 2.0).abs() < 0.1)
        | ((snd_kind - 2.5).abs() < 0.1)
        | (snd_kind >= 5.75)
    )
    is_cqb_rustle = (snd_kind - 4.0).abs() < 0.1
    is_cqb_melee = (snd_kind - 4.5).abs() < 0.1
    is_he_warn_close = (snd_kind >= 5.25) & (snd_kind <= 5.75) & (snd_dist <= (7.0 / 32.0))
    fresh_combat_snd = (
        (mb_tmask[1:] > 0.5)
        & (mb_tok[1:, ..., 4] > 0.5)
        & (
            ((snd_ttl >= 0.93) & is_combat_snd)
            | ((snd_ttl >= 0.18) & is_cqb_rustle)
            | ((snd_ttl >= 0.43) & is_cqb_melee)
            | is_he_warn_close
        )
    ).any(dim=-1)

    # Site arming state flip.
    armed_flip = (
        ((mb_self[1:, :, 23] > 0.5) != (mb_self[:-1, :, 23] > 0.5))
        | ((mb_self[1:, :, 24] > 0.5) != (mb_self[:-1, :, 24] > 0.5))
    )

    event_alert = vis_changed | hp_drop | armor_drop | shield_drop | supp_rise | fresh_combat_snd | armed_flip
    m_calm = (boundary & (~event_alert)).to(torch.float32)

    aim_caps = _sym_kl_sg(a_logits[:-1], a_logits[1:])
    if gate_aim_on_visible:
        has_vis_any = (vis_enemy_cnt[:-1] > 0) | (vis_enemy_cnt[1:] > 0)
        aim_caps = aim_caps * (~has_vis_any).to(torch.float32)
    m_gate_off: torch.Tensor | None = None
    mm_both: torch.Tensor | None = None
    if move_mask is not None:
        mm_b = move_mask.bool()
        mm_both = mm_b[:-1] & mm_b[1:]
        m_gate_off = (mm_b[1:] != mm_b[:-1]).any(dim=-1)
    if prev_move is not None:
        pm = prev_move[1:] if int(prev_move.shape[0]) == t_len else prev_move
        was_moving = pm.bool() if pm.dtype == torch.bool else (pm != 0)
        not_vaulting = mb_self[1:, :, 37] <= 0.5
        spd = torch.hypot(mb_self[1:, :, 2].float(), mb_self[1:, :, 3].float()) * 10.0
        obs_stall = was_moving & not_vaulting & (spd < 1.0)
        m_gate_off = obs_stall if m_gate_off is None else (m_gate_off | obs_stall)
    if nav_obs is not None and int(nav_obs.shape[-1]) >= 1:
        fwd_clr = nav_obs[..., 0].float()
        fwd_collapse = (fwd_clr[1:] < 0.06) & (fwd_clr[:-1] >= 0.06)
        m_gate_off = fwd_collapse if m_gate_off is None else (m_gate_off | fwd_collapse)

    move_caps = _sym_kl_sg_masked(m_logits[:-1], m_logits[1:], mm_both)
    if m_gate_off is not None:
        move_caps = move_caps * (~m_gate_off).to(torch.float32)
    caps_step = aim_caps + 0.5 * move_caps
    if s_logits is not None and csw > 0.0:
        site_edge_flip = (mb_self[1:, :, 30].abs() > 0.5) != (mb_self[:-1, :, 30].abs() > 0.5)
        if stance_mask is not None:
            sm_b = stance_mask.bool()
            m_both: torch.Tensor | None = sm_b[:-1] & sm_b[1:]
            mask_flip = (sm_b[1:] != sm_b[:-1]).any(dim=-1)
            s_extra_gate = (~(mask_flip | site_edge_flip)).to(torch.float32)
        else:
            m_both = None
            s_extra_gate = (~site_edge_flip).to(torch.float32)
        caps_step = caps_step + csw * _sym_kl_sg_masked(s_logits[:-1], s_logits[1:], m_both) * s_extra_gate
    return (caps_step * m_calm).sum() / m_calm.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Continual Transfer Slice CT-2: Online Cross-Architecture Teacher Distillation
# ---------------------------------------------------------------------------


@dataclass
class TeacherRolloutState:
    """Persistent frozen-teacher recurrent and radio state carried across rollout chunks."""

    agent_state: AgentState
    radio_bus: RadioBusState | None = None
    macro_radio_bus: MacroRadioBusState | None = None


def init_teacher_rollout_state(
    teacher: TactiSwarmAgent,
    n_squads: int,
    team_size: int,
    device: torch.device | str,
) -> TeacherRolloutState:
    """Initialize persistent teacher ``AgentState`` and enabled teacher radio buses."""
    n_streams = int(n_squads) * int(team_size)
    st = teacher.init_state(n_streams, device=device, dtype=torch.float32)
    rbus = (
        RadioChannel.init_state(n_squads, team_size, device=device, dtype=torch.float32)
        if (bool(getattr(teacher, "use_vq_radio", False)) and teacher.vq_radio is not None)
        else None
    )
    mbus = (
        MacroRadioChannel.init_state(n_squads, team_size, device=device, dtype=torch.float32)
        if (bool(getattr(teacher, "use_macro_radio", False)) and teacher.macro_radio is not None)
        else None
    )
    return TeacherRolloutState(agent_state=st, radio_bus=rbus, macro_radio_bus=mbus)


def _slice_teacher_rollout_state(
    state: TeacherRolloutState,
    q_lo: int,
    q_hi: int,
    team_size: int,
) -> TeacherRolloutState:
    """View a squad-aligned slice ``[q_lo:q_hi]`` of ``TeacherRolloutState``."""
    s_lo = q_lo * team_size
    s_hi = q_hi * team_size
    st = state.agent_state
    sub_st = AgentState(
        h_phys=st.h_phys[s_lo:s_hi],
        h_social=st.h_social[s_lo:s_hi],
        prev_h=st.prev_h[s_lo:s_hi],
        prev_act=st.prev_act[s_lo:s_hi],
        has_prev=st.has_prev[s_lo:s_hi],
        h_macro=st.h_macro[s_lo:s_hi] if st.h_macro is not None else None,
        macro_option=st.macro_option[s_lo:s_hi] if st.macro_option is not None else None,
        macro_timer=st.macro_timer[s_lo:s_hi] if st.macro_timer is not None else None,
        macro_prev_armed=st.macro_prev_armed[s_lo:s_hi] if st.macro_prev_armed is not None else None,
        macro_prev_alive=st.macro_prev_alive[s_lo:s_hi] if st.macro_prev_alive is not None else None,
    )
    sub_rbus: RadioBusState | None = None
    if state.radio_bus is not None:
        rb = state.radio_bus
        sub_rbus = RadioBusState(
            prev_emb=rb.prev_emb[q_lo:q_hi],
            prev_id=rb.prev_id[q_lo:q_hi],
            prev_xy=rb.prev_xy[q_lo:q_hi],
            prev_alive=rb.prev_alive[q_lo:q_hi],
            prev_team=rb.prev_team[q_lo:q_hi],
            has_prev=rb.has_prev[q_lo:q_hi],
        )
    sub_mbus: MacroRadioBusState | None = None
    if state.macro_radio_bus is not None:
        mb = state.macro_radio_bus
        sub_mbus = MacroRadioBusState(
            latched_emb=mb.latched_emb[q_lo:q_hi],
            latched_code=mb.latched_code[q_lo:q_hi],
            latched_xy=mb.latched_xy[q_lo:q_hi],
            latched_alive=mb.latched_alive[q_lo:q_hi],
            latched_team=mb.latched_team[q_lo:q_hi],
            timer=mb.timer[q_lo:q_hi],
            has_prev=mb.has_prev[q_lo:q_hi],
        )
    return TeacherRolloutState(agent_state=sub_st, radio_bus=sub_rbus, macro_radio_bus=sub_mbus)


def _write_teacher_rollout_state_(
    dst: TeacherRolloutState,
    src: TeacherRolloutState,
    q_lo: int,
    q_hi: int,
    team_size: int,
) -> None:
    """Write a squad-aligned updated ``TeacherRolloutState`` slice back into ``dst``."""
    s_lo = q_lo * team_size
    s_hi = q_hi * team_size
    d_st = dst.agent_state
    s_st = src.agent_state
    d_st.h_phys[s_lo:s_hi].copy_(s_st.h_phys)
    d_st.h_social[s_lo:s_hi].copy_(s_st.h_social)
    d_st.prev_h[s_lo:s_hi].copy_(s_st.prev_h)
    d_st.prev_act[s_lo:s_hi].copy_(s_st.prev_act)
    d_st.has_prev[s_lo:s_hi].copy_(s_st.has_prev)
    if d_st.h_macro is not None and s_st.h_macro is not None:
        d_st.h_macro[s_lo:s_hi].copy_(s_st.h_macro)
    if d_st.macro_option is not None and s_st.macro_option is not None:
        d_st.macro_option[s_lo:s_hi].copy_(s_st.macro_option)
    if d_st.macro_timer is not None and s_st.macro_timer is not None:
        d_st.macro_timer[s_lo:s_hi].copy_(s_st.macro_timer)
    if d_st.macro_prev_armed is not None and s_st.macro_prev_armed is not None:
        d_st.macro_prev_armed[s_lo:s_hi].copy_(s_st.macro_prev_armed)
    if d_st.macro_prev_alive is not None and s_st.macro_prev_alive is not None:
        d_st.macro_prev_alive[s_lo:s_hi].copy_(s_st.macro_prev_alive)
    if dst.radio_bus is not None and src.radio_bus is not None:
        d_rb = dst.radio_bus
        s_rb = src.radio_bus
        d_rb.prev_emb[q_lo:q_hi].copy_(s_rb.prev_emb)
        d_rb.prev_id[q_lo:q_hi].copy_(s_rb.prev_id)
        d_rb.prev_xy[q_lo:q_hi].copy_(s_rb.prev_xy)
        d_rb.prev_alive[q_lo:q_hi].copy_(s_rb.prev_alive)
        d_rb.prev_team[q_lo:q_hi].copy_(s_rb.prev_team)
        d_rb.has_prev[q_lo:q_hi].copy_(s_rb.has_prev)
    if dst.macro_radio_bus is not None and src.macro_radio_bus is not None:
        d_mb = dst.macro_radio_bus
        s_mb = src.macro_radio_bus
        d_mb.latched_emb[q_lo:q_hi].copy_(s_mb.latched_emb)
        d_mb.latched_code[q_lo:q_hi].copy_(s_mb.latched_code)
        d_mb.latched_xy[q_lo:q_hi].copy_(s_mb.latched_xy)
        d_mb.latched_alive[q_lo:q_hi].copy_(s_mb.latched_alive)
        d_mb.latched_team[q_lo:q_hi].copy_(s_mb.latched_team)
        d_mb.timer[q_lo:q_hi].copy_(s_mb.timer)
        d_mb.has_prev[q_lo:q_hi].copy_(s_mb.has_prev)


def _teacher_encode_unroll(
    teacher: TactiSwarmAgent,
    self_tb: torch.Tensor,
    ray_tb: torch.Tensor,
    tok_tb: torch.Tensor,
    tmask_tb: torch.Tensor,
    rc_tb: torch.Tensor,
    nav_tb: torch.Tensor | None,
    prev_act_seq: torch.Tensor,
    done_prev_seq: torch.Tensor,
    h_phys: torch.Tensor,
    h_social: torch.Tensor,
    prev_h: torch.Tensor,
    prev_act: torch.Tensor,
    has_prev: torch.Tensor,
    h_macro: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Teacher chunk stage A: encoder over ``T*B`` ticks, MinGRU context unroll, optional macro unroll.

    Tensors in, tensors out, no value-dependent Python branching: ``torch.compile`` can trace it
    as one graph. The initial ``AgentState`` is rebuilt from tensors (as ``_ema_chunk_fwd_impl``
    does) because the unrolls read only these fields.

    Returns ``(h_seq, z_phys, z_team_base, z_opp, h_phys_last, h_social_last, z_macro, h_macro_last)``.
    """
    t_len, c_b = prev_act_seq.shape[0], prev_act_seq.shape[1]
    init_st = AgentState(
        h_phys=h_phys, h_social=h_social, prev_h=prev_h, prev_act=prev_act, has_prev=has_prev, h_macro=h_macro
    )
    h_seq = teacher.encode_obs(self_tb, ray_tb, tok_tb, tmask_tb, rc_tb, nav_obs=nav_tb).view(
        t_len, c_b, teacher.d_model
    )
    z_phys_seq, z_team_base, z_opp_seq, h_phys_last, h_social_last = teacher.unroll_context(
        h_seq, prev_act_seq, done_prev_seq, init_st, return_state=True
    )
    z_macro_seq: torch.Tensor | None = None
    h_macro_last: torch.Tensor | None = None
    if bool(getattr(teacher, "use_macro_mingru", False)) and teacher.macro_mingru is not None:
        z_macro_seq, h_macro_last = teacher.unroll_macro_context(h_seq, done_prev_seq, init_st)
    return h_seq, z_phys_seq, z_team_base, z_opp_seq, h_phys_last, h_social_last, z_macro_seq, h_macro_last


@dataclass(frozen=True)
class TeacherChunkStages:
    """The two static-shape stages of ``precompute_teacher_chunk``, eager or ``torch.compile``d.

    ``encode_unroll`` has the signature of ``_teacher_encode_unroll`` minus ``teacher``;
    ``actor_logits`` is ``teacher.actor_logits``. The radio, macro-radio and macro-manager loops
    between them branch on tensor values, so they always stay eager.
    """

    encode_unroll: Callable[..., tuple[torch.Tensor | None, ...]]
    actor_logits: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def build_teacher_chunk_stages(teacher: TactiSwarmAgent, *, compile_mode: str | None = None) -> TeacherChunkStages:
    """Build the teacher chunk stages; ``compile_mode`` (e.g. ``"default"``) wraps both in ``torch.compile``.

    Build once per run and reuse across updates: chunk shapes are uniform because
    ``teacher_n_chunks`` is an exact divisor of the squad count, so the compiled graphs do not recompile.
    """

    def _encode_unroll(*args: Any) -> tuple[torch.Tensor | None, ...]:
        return _teacher_encode_unroll(teacher, *args)

    actor_logits = teacher.actor_logits
    if compile_mode is None:
        return TeacherChunkStages(encode_unroll=_encode_unroll, actor_logits=actor_logits)
    return TeacherChunkStages(
        encode_unroll=torch.compile(_encode_unroll, mode=compile_mode),
        actor_logits=torch.compile(actor_logits, mode=compile_mode),
    )


@torch.no_grad()
def precompute_teacher_chunk(
    teacher: TactiSwarmAgent,
    state: TeacherRolloutState,
    c_self: torch.Tensor,
    c_ray: torch.Tensor,
    c_tok: torch.Tensor,
    c_tmask: torch.Tensor,
    c_rc_sq: torch.Tensor,
    c_prev_act: torch.Tensor,
    c_done_prev: torch.Tensor,
    c_done: torch.Tensor,
    *,
    team_size: int,
    c_nav: torch.Tensor | None = None,
    c_gs_sq: torch.Tensor | None = None,
    c_team_sq: torch.Tensor | None = None,
    c_radio_range_sq: torch.Tensor | None = None,
    c_last_act_oh: torch.Tensor | None = None,
    amp_ctx: Any = None,
    stages: TeacherChunkStages | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, TeacherRolloutState]:
    """Precompute frozen teacher targets over one squad-aligned ``(T, Q*team_size, ...)`` chunk.

    Uses vectorized ``encode_obs`` and ``MinGRUCell.unroll`` (via ``unroll_context(..., return_state=True)``
    and ``unroll_macro_context``), slices shared base observation channels when student inputs are wider
    (e.g. ``c_self.shape[-1] > teacher.self_obs_dim`` or ``c_nav`` ignored when ``not teacher.use_nav_obs``),
    extracts **raw unmasked** teacher stance logits (``raw_stance_logits=True``), and advances
    ``TeacherRolloutState`` (including ``teacher_radio_bus``, ``teacher_macro_radio_bus``, and
    ``macro_manager`` state when enabled on ``teacher``) cleanly across chunk and episode boundaries.

    ``stages`` (from ``build_teacher_chunk_stages``) supplies the encoder/unroll and actor-logits
    stages, compiled on CUDA ``--compile`` runs; ``None`` runs the same stages eagerly.

    Returns:
        ``(t_move_logits, t_aim_logits, t_stance_raw_logits, t_h_seq, next_state)`` in fp32.
    """
    if stages is None:
        stages = build_teacher_chunk_stages(teacher)
    t_len, c_b, stu_so_dim = c_self.shape
    t_so_dim = int(teacher.self_obs_dim)
    if stu_so_dim < t_so_dim:
        raise ValueError(
            f"Student self_obs_dim ({stu_so_dim}) is narrower than teacher self_obs_dim ({t_so_dim})"
        )
    if c_b % int(team_size) != 0:
        raise ValueError(f"Chunk stream count ({c_b}) must be divisible by team_size ({team_size})")
    c_q = c_b // int(team_size)
    c_tb = t_len * c_b
    device = c_self.device
    ctx = amp_ctx if amp_ctx is not None else nullcontext()

    # Cross-architecture observation slicing: feed only the teacher's base self_obs channels
    # and pass nav_obs only when teacher.use_nav_obs is enabled.
    c_self_t = c_self[..., :t_so_dim] if stu_so_dim > t_so_dim else c_self
    t_has_nav = bool(getattr(teacher, "use_nav_obs", False) or getattr(teacher, "use_dir_move_head", False))
    c_nav_t = c_nav.reshape(c_tb, -1) if (t_has_nav and c_nav is not None) else None

    c_rc_f = (
        c_rc_sq.unsqueeze(2)
        .expand(t_len, c_q, team_size, RULE_CARD_DIM)
        .reshape(c_tb, RULE_CARD_DIM)
    )
    done_prev_sq = c_done_prev.bool().view(t_len, c_q, team_size)[:, :, 0]
    done_sq = c_done.bool().view(t_len, c_q, team_size)[:, :, 0]
    rc_phys_sq = c_gs_sq[..., 112:128] if c_gs_sq is not None else c_rc_sq

    so_4d = c_self_t.view(t_len, c_q, team_size, t_so_dim)
    rx_xy_all = so_4d[..., :2].float() * float(OBS_POS_SCALE)
    rx_alive_all = so_4d[..., 8] > 0.5
    if c_team_sq is not None:
        rx_team = c_team_sq.to(device=device, dtype=torch.long)
    else:
        rx_team = (so_4d[..., 9] > 0.5).any(dim=0).long()

    st_in = state.agent_state
    with ctx:
        (
            h_seq,
            z_phys_seq,
            z_team_base,
            z_opp_seq,
            h_phys_last,
            h_social_last,
            z_macro_seq,
            h_macro_last,
        ) = stages.encode_unroll(
            c_self_t.reshape(c_tb, t_so_dim),
            c_ray.reshape(c_tb, NUM_RAYS, RAY_FEAT_DIM),
            c_tok.reshape(c_tb, MAX_TOKENS, TOKEN_DIM),
            c_tmask.reshape(c_tb, MAX_TOKENS),
            c_rc_f,
            c_nav_t,
            c_prev_act,
            c_done_prev,
            st_in.h_phys,
            st_in.h_social,
            st_in.prev_h,
            st_in.prev_act,
            st_in.has_prev,
            st_in.h_macro,
        )

        # Teacher-owned 20 Hz VQ-Radio (strict 1-tick causal bus over teacher's own codebook).
        next_rbus: RadioBusState | None = state.radio_bus
        if bool(getattr(teacher, "use_vq_radio", False)) and teacher.vq_radio is not None:
            rbus = (
                state.radio_bus
                if state.radio_bus is not None
                else RadioChannel.init_state(c_q, team_size, device=device, dtype=torch.float32)
            )
            h_4d = h_seq.view(t_len, c_q, team_size, teacher.d_model)
            z_team_steps: list[torch.Tensor] = []
            for t in range(t_len):
                if t == 0:
                    rbus = rbus.reset_where(done_prev_sq[0])
                rr_t = c_radio_range_sq[t] if c_radio_range_sq is not None else None
                r_mask_t = RadioChannel.compute_mask(
                    rx_xy_all[t],
                    rx_alive_all[t],
                    rx_team,
                    rbus,
                    rule_card=rc_phys_sq[t],
                    radio_range=rr_t,
                )
                r_t = teacher.vq_radio.receive(
                    h_4d[t], rbus.prev_emb.to(h_seq.dtype), r_mask_t
                ).reshape(c_b, teacher.team_dim)
                r_t = gate_vq_radio_by_team_comms(r_t, c_self_t[t])
                z_team_t = z_team_base[t] + r_t
                z_team_steps.append(z_team_t)
                tx_out = teacher.vq_radio.transmit(h_seq[t], z_team_t)
                rbus = RadioChannel.advance_state(
                    rbus,
                    tx_out["z_q"].float().view(c_q, team_size, -1),
                    tx_out["code_ids"].view(c_q, team_size),
                    rx_xy_all[t],
                    rx_alive_all[t],
                    rx_team,
                )
                rbus = rbus.reset_where(done_sq[t])
            z_team_seq = torch.stack(z_team_steps, dim=0)
            next_rbus = rbus.detach()
        else:
            z_team_seq = z_team_base

        # Teacher-owned 1 Hz Macro VQ-Radio (vectorized transmit & receive + lightweight 20t latch loop).
        mr_seq: torch.Tensor | None = None
        next_mbus: MacroRadioBusState | None = state.macro_radio_bus
        if bool(getattr(teacher, "use_macro_radio", False)) and teacher.macro_radio is not None:
            mbus = (
                state.macro_radio_bus
                if state.macro_radio_bus is not None
                else MacroRadioChannel.init_state(c_q, team_size, device=device, dtype=torch.float32)
            )
            if bool(getattr(teacher, "use_macro_mingru", False)):
                zm_in = (
                    z_macro_seq
                    if z_macro_seq is not None
                    else h_seq.new_zeros((t_len, c_b, teacher.macro_dim))
                )
                mr_tx_in = torch.cat([h_seq, zm_in], dim=-1)
            else:
                mr_tx_in = h_seq
            mr_tx_all = teacher.macro_radio.transmit(mr_tx_in.reshape(c_tb, -1))
            tx_emb_all = mr_tx_all["z_q"].float().view(t_len, c_q, team_size, MACRO_RADIO_DIM)
            tx_code_all = mr_tx_all["code_ids"].view(t_len, c_q, team_size)

            latched_embs: list[torch.Tensor] = []
            latched_codes: list[torch.Tensor] = []
            mr_masks: list[torch.Tensor] = []
            for t in range(t_len):
                if t == 0:
                    mbus = mbus.reset_where(done_prev_sq[0])
                rr_t = c_radio_range_sq[t] if c_radio_range_sq is not None else None
                mr_mask_t = (
                    MacroRadioChannel.compute_mask(
                        rx_xy_all[t],
                        rx_alive_all[t],
                        rx_team,
                        mbus,
                        rule_card=rc_phys_sq[t],
                        radio_range=rr_t,
                    )
                    if rr_t is not None
                    else MacroRadioChannel.compute_mask(
                        rx_xy_all[t],
                        rx_alive_all[t],
                        rx_team,
                        mbus,
                        rule_card=rc_phys_sq[t],
                    )
                )
                latched_embs.append(mbus.latched_emb)
                latched_codes.append(mbus.latched_code)
                mr_masks.append(mr_mask_t)
                mbus = MacroRadioChannel.advance_state(
                    mbus,
                    tx_emb_all[t],
                    tx_code_all[t],
                    rx_xy_all[t],
                    rx_alive_all[t],
                    rx_team,
                    interval=MACRO_RADIO_INTERVAL,
                )
                mbus = mbus.reset_where(done_sq[t])
            all_mr_emb = torch.stack(latched_embs, dim=0).reshape(t_len * c_q, team_size, MACRO_RADIO_DIM)
            all_mr_code = torch.stack(latched_codes, dim=0).reshape(t_len * c_q, team_size)
            all_mr_mask = torch.stack(mr_masks, dim=0).reshape(t_len * c_q, team_size, team_size)
            mr_seq = teacher.macro_radio.receive(
                all_mr_emb.to(h_seq.dtype), all_mr_code, all_mr_mask
            ).reshape(t_len, c_b, MACRO_RADIO_DIM)
            next_mbus = MacroRadioBusState(
                latched_emb=mbus.latched_emb.detach(),
                latched_code=mbus.latched_code.detach(),
                latched_xy=mbus.latched_xy.detach(),
                latched_alive=mbus.latched_alive.detach(),
                latched_team=mbus.latched_team.detach(),
                timer=mbus.timer.detach(),
                has_prev=mbus.has_prev.detach(),
            )

        # Teacher-owned captain-correlated SMDP Macro Manager (trigger-only option selection).
        macro_opt_seq: torch.Tensor | None = None
        next_macro_opt: torch.Tensor | None = state.agent_state.macro_option
        next_macro_timer: torch.Tensor | None = state.agent_state.macro_timer
        next_macro_armed: torch.Tensor | None = state.agent_state.macro_prev_armed
        next_macro_alive: torch.Tensor | None = state.agent_state.macro_prev_alive
        if bool(getattr(teacher, "use_macro_manager", False)) and teacher.macro_manager is not None:
            st0 = state.agent_state
            cur_has_prev_env = st0.has_prev.view(c_q, team_size)[:, 0].clone()
            cur_opt_env = (
                st0.macro_option.view(c_q, team_size)[:, 0].clone()
                if st0.macro_option is not None
                else torch.zeros((c_q,), dtype=torch.long, device=device)
            )
            cur_timer_env = (
                st0.macro_timer.view(c_q, team_size)[:, 0].clone()
                if st0.macro_timer is not None
                else torch.zeros((c_q,), dtype=torch.long, device=device)
            )
            cur_prev_armed_env = (
                st0.macro_prev_armed.view(c_q, team_size)[:, 0].clone()
                if st0.macro_prev_armed is not None
                else torch.zeros((c_q,), dtype=torch.long, device=device)
            )
            cur_prev_alive_env = (
                st0.macro_prev_alive.view(c_q, team_size)[:, 0].clone()
                if st0.macro_prev_alive is not None
                else rx_alive_all[0].sum(dim=1).long()
            )
            opt_steps: list[torch.Tensor] = []
            for t in range(t_len):
                if t == 0 and bool(done_prev_sq[0].any()):
                    k0 = ~done_prev_sq[0]
                    k0_l = k0.long()
                    cur_has_prev_env = cur_has_prev_env & k0
                    cur_opt_env = cur_opt_env * k0_l
                    cur_timer_env = cur_timer_env * k0_l
                    cur_prev_armed_env = cur_prev_armed_env * k0_l
                    cur_prev_alive_env = cur_prev_alive_env * k0_l
                so_t_4d = so_4d[t]
                alive_team_t = rx_alive_all[t]
                armed_a_t = (so_t_4d[..., 23] > 0.5).any(dim=1)
                armed_b_t = (so_t_4d[..., 24] > 0.5).any(dim=1)
                cur_armed_t = armed_a_t.long() + armed_b_t.long() * 2
                cur_alive_t = alive_team_t.sum(dim=1).long()
                any_alive_t = cur_alive_t > 0
                trig_t = (
                    compute_macro_triggers(
                        cur_has_prev_env,
                        cur_timer_env,
                        cur_prev_armed_env,
                        cur_armed_t,
                        cur_prev_alive_env,
                        cur_alive_t,
                        interval=MACRO_DECISION_INTERVAL,
                    )
                    & any_alive_t
                )
                if bool(trig_t.any()):
                    mgr_parts = [h_seq[t]]
                    if bool(getattr(teacher, "use_macro_mingru", False)):
                        mgr_parts.append(
                            z_macro_seq[t]
                            if z_macro_seq is not None
                            else h_seq.new_zeros((c_b, teacher.macro_dim))
                        )
                    if bool(getattr(teacher, "use_macro_radio", False)):
                        mgr_parts.append(
                            mr_seq[t]
                            if mr_seq is not None
                            else h_seq.new_zeros((c_b, MACRO_RADIO_DIM))
                        )
                    mgr_feat_t = torch.cat(mgr_parts, dim=-1).view(c_q, team_size, -1)
                    is_red_t = (so_t_4d[..., 9] > 0.5).any(dim=1)
                    opt_t, _, _, _ = teacher.macro_manager.select_team_options(
                        mgr_feat_t,
                        alive_team_t,
                        is_red_t,
                        trig_t,
                        cur_opt_env,
                        deterministic=True,
                        temperature=1.0,
                    )
                    cur_opt_env = opt_t
                    cur_timer_env = torch.where(
                        trig_t,
                        torch.ones_like(cur_timer_env),
                        torch.where(any_alive_t, cur_timer_env + 1, cur_timer_env),
                    )
                else:
                    cur_timer_env = torch.where(any_alive_t, cur_timer_env + 1, cur_timer_env)
                cur_prev_armed_env = torch.where(any_alive_t, cur_armed_t, cur_prev_armed_env)
                cur_prev_alive_env = cur_alive_t
                cur_has_prev_env = torch.ones_like(cur_has_prev_env)
                opt_steps.append(cur_opt_env.unsqueeze(1).expand(c_q, team_size).reshape(c_b))
                if bool(done_sq[t].any()):
                    kt = ~done_sq[t]
                    kt_l = kt.long()
                    cur_has_prev_env = cur_has_prev_env & kt
                    cur_opt_env = cur_opt_env * kt_l
                    cur_timer_env = cur_timer_env * kt_l
                    cur_prev_armed_env = cur_prev_armed_env * kt_l
                    cur_prev_alive_env = cur_prev_alive_env * kt_l
            macro_opt_seq = torch.stack(opt_steps, dim=0)
            next_macro_opt = cur_opt_env.unsqueeze(1).expand(c_q, team_size).reshape(c_b).detach()
            next_macro_timer = cur_timer_env.unsqueeze(1).expand(c_q, team_size).reshape(c_b).detach()
            next_macro_armed = cur_prev_armed_env.unsqueeze(1).expand(c_q, team_size).reshape(c_b).detach()
            next_macro_alive = cur_prev_alive_env.unsqueeze(1).expand(c_q, team_size).reshape(c_b).detach()

        # Raw UNMASKED teacher move & stance logits so student computes Z_valid(o_t) cleanly under its own masks.
        tm_l, ta_l, ts_raw = stages.actor_logits(
            h_seq,
            z_phys_seq,
            z_team_seq,
            z_opp_seq,
            self_obs=c_self_t,
            rule_card=c_rc_f.view(t_len, c_b, RULE_CARD_DIM),
            raw_stance_logits=True,
            raw_move_logits=True,
            z_macro=z_macro_seq,
            macro_option=macro_opt_seq,
            macro_radio_vec=mr_seq,
            nav_obs=c_nav_t.view(t_len, c_b, -1) if c_nav_t is not None else None,
            prev_act=c_prev_act,
        )

    next_prev_act = (
        c_last_act_oh.float().detach()
        if c_last_act_oh is not None
        else torch.zeros((c_b, ACTION_OH_DIM), dtype=torch.float32, device=device)
    )
    next_agent_state = AgentState(
        h_phys=h_phys_last.float().detach(),
        h_social=h_social_last.float().detach(),
        prev_h=h_seq[-1].float().detach(),
        prev_act=next_prev_act,
        has_prev=torch.ones((c_b,), dtype=torch.bool, device=device),
        h_macro=h_macro_last.float().detach() if h_macro_last is not None else None,
        macro_option=next_macro_opt,
        macro_timer=next_macro_timer,
        macro_prev_armed=next_macro_armed,
        macro_prev_alive=next_macro_alive,
    ).reset_where(c_done[-1])
    next_state = TeacherRolloutState(
        agent_state=next_agent_state.detach(),
        radio_bus=next_rbus,
        macro_radio_bus=next_mbus,
    )
    return tm_l.float(), ta_l.float(), ts_raw.float(), h_seq.float(), next_state


def compute_teacher_distill_loss(
    m_logits: torch.Tensor,
    a_logits: torch.Tensor,
    s_logits: torch.Tensor,
    h_student: torch.Tensor,
    teacher_m_logits: torch.Tensor,
    teacher_a_logits: torch.Tensor,
    teacher_s_raw_logits: torch.Tensor,
    teacher_h: torch.Tensor,
    move_act: torch.Tensor,
    aim_act: torch.Tensor,
    stance_act: torch.Tensor,
    adv: torch.Tensor,
    alive_mask_f: torch.Tensor,
    *,
    student_stance_mask: torch.Tensor | None = None,
    student_move_mask: torch.Tensor | None = None,
    adv_gate: bool = True,
    tau_adv: float = 0.5,
    head_weights: tuple[float, float, float] = (1.0, 1.0, 0.7),
    lat_proj: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Disagreement- & advantage-gated policy KL + decaying ``h_t`` cosine alignment (RFC §3.2).

    Per-head gate on alive ticks when ``adv_gate=True``:
        ``w_t^(h) = sigmoid(-sg(A_hat_t) / tau_adv) * sg(1 - pi_teacher^(h)(a_t^(h) | o_t))``
    Stance head (and optional move head when ``student_move_mask`` is provided) extracts raw
    unmasked teacher probabilities to compute valid-support mass
    ``Z_valid(o_t) = sg(sum_{a in m_theta} softmax(z_T)_a)`` and weights
    ``masked_categorical_kl(..., mask=...)`` by ``Z_valid(o_t)``.

    Returns:
        ``(teacher_kl_loss, teacher_lat_loss, teacher_lat_cos, teacher_z_valid_mean, teacher_gate_mean)``
    """
    alive_f = alive_mask_f.to(torch.float32)
    denom = alive_f.sum().clamp_min(1.0)

    tm_det = teacher_m_logits.float().detach()
    ta_det = teacher_a_logits.float().detach()
    ts_det = teacher_s_raw_logits.float().detach()
    th_det = teacher_h.float().detach()
    adv_det = adv.float().detach()

    tm_probs_raw = F.softmax(tm_det, dim=-1)
    if student_move_mask is not None:
        mm_bool: torch.Tensor | None = student_move_mask.bool()
        z_valid_m: torch.Tensor | None = (
            (tm_probs_raw * mm_bool.to(torch.float32)).sum(dim=-1).clamp(0.0, 1.0).detach()
        )
        tm_probs_valid = F.softmax(apply_move_mask(tm_det, mm_bool), dim=-1)
    else:
        mm_bool = None
        z_valid_m = None
        tm_probs_valid = tm_probs_raw

    t_s_dim = int(ts_det.shape[-1])
    s_s_dim = int(s_logits.shape[-1])
    if t_s_dim > s_s_dim:
        raise ValueError(
            f"teacher_s_raw_logits dim ({t_s_dim}) exceeds student s_logits dim ({s_s_dim})"
        )
    ts_probs_raw = F.softmax(ts_det, dim=-1)
    stance_support_mask: torch.Tensor | None = None
    if t_s_dim < s_s_dim:
        pad_s = s_s_dim - t_s_dim
        ts_probs_raw = F.pad(ts_probs_raw, (0, pad_s), value=0.0)
        ts_det = F.pad(ts_det, (0, pad_s), value=float(STANCE_MASK_FILL))
        stance_support_mask = (
            torch.arange(s_s_dim, device=s_logits.device) < t_s_dim
        ).expand_as(s_logits)

    sm_bool: torch.Tensor | None = (
        student_stance_mask.bool() if student_stance_mask is not None else None
    )
    if sm_bool is not None:
        z_valid = (ts_probs_raw * sm_bool.to(torch.float32)).sum(dim=-1).clamp(0.0, 1.0).detach()
    else:
        z_valid = torch.ones_like(alive_f)

    if stance_support_mask is not None:
        sm_eff: torch.Tensor | None = (
            stance_support_mask if sm_bool is None else (sm_bool & stance_support_mask)
        )
    else:
        sm_eff = sm_bool

    if sm_eff is not None:
        ts_probs_valid = F.softmax(apply_stance_mask(ts_det, sm_eff), dim=-1)
        if stance_support_mask is not None:
            ts_probs_valid = torch.where(
                stance_support_mask, ts_probs_valid, torch.zeros_like(ts_probs_valid)
            )
    else:
        ts_probs_valid = ts_probs_raw

    t_a_dim = int(ta_det.shape[-1])
    s_a_dim = int(a_logits.shape[-1])
    if t_a_dim > s_a_dim:
        raise ValueError(
            f"teacher_a_logits dim ({t_a_dim}) exceeds student a_logits dim ({s_a_dim})"
        )
    ta_probs = F.softmax(ta_det, dim=-1)
    aim_support_mask: torch.Tensor | None = None
    if t_a_dim < s_a_dim:
        pad_w = s_a_dim - t_a_dim
        ta_probs = F.pad(ta_probs, (0, pad_w), value=0.0)
        ta_det = F.pad(ta_det, (0, pad_w), value=float(STANCE_MASK_FILL))
        aim_support_mask = (
            torch.arange(s_a_dim, device=a_logits.device) < t_a_dim
        ).expand_as(a_logits)

    if adv_gate:
        adv_sig = torch.sigmoid(-adv_det / float(tau_adv))
        pi_t_m = tm_probs_valid.gather(-1, move_act.long().unsqueeze(-1)).squeeze(-1)
        pi_t_a = ta_probs.gather(-1, aim_act.long().unsqueeze(-1)).squeeze(-1)
        pi_t_s = ts_probs_valid.gather(-1, stance_act.long().unsqueeze(-1)).squeeze(-1)
        w_m = (adv_sig * (1.0 - pi_t_m).clamp(0.0, 1.0)).detach()
        w_a = (adv_sig * (1.0 - pi_t_a).clamp(0.0, 1.0)).detach()
        w_s = (adv_sig * (1.0 - pi_t_s).clamp(0.0, 1.0)).detach()
    else:
        ones = torch.ones_like(alive_f)
        w_m = ones
        w_a = ones
        w_s = ones

    kl_m = masked_categorical_kl(tm_det, m_logits.float(), mm_bool)
    kl_a = masked_categorical_kl(ta_det, a_logits.float(), aim_support_mask)
    kl_s = masked_categorical_kl(ts_det, s_logits.float(), sm_eff)

    move_kl_term = (
        float(head_weights[0]) * w_m * kl_m
        if z_valid_m is None
        else float(head_weights[0]) * w_m * z_valid_m * kl_m
    )
    kl_tb = (
        move_kl_term
        + float(head_weights[1]) * w_a * kl_a
        + float(head_weights[2]) * w_s * z_valid * kl_s
    )
    teacher_kl_loss = (kl_tb * alive_f).sum() / denom

    h_s_f = lat_proj(h_student.float()) if lat_proj is not None else h_student.float()
    cos_tb = F.cosine_similarity(h_s_f, th_det, dim=-1, eps=1e-8)
    teacher_lat_cos = (cos_tb * alive_f).sum() / denom
    teacher_lat_loss = ((1.0 - cos_tb) * alive_f).sum() / denom

    z_valid_report = (
        z_valid
        if z_valid_m is None
        else (z_valid_m if student_stance_mask is None else 0.5 * (z_valid + z_valid_m))
    )
    teacher_z_valid_mean = (z_valid_report * alive_f).sum() / denom
    teacher_gate_mean = (((w_m + w_a + w_s) / 3.0) * alive_f).sum() / denom
    return teacher_kl_loss, teacher_lat_loss, teacher_lat_cos, teacher_z_valid_mean, teacher_gate_mean


# ---------------------------------------------------------------------------
# Continual Transfer Slice CT-4: Stage-A Self-Supervised Cross-Modal JEPA Alignment
# ---------------------------------------------------------------------------


def apply_post_encoder_structured_dropout(
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    drop_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample post-encoder ray keep mask and visible-enemy/sound token mask (RFC §3.4).

    Thin alias of :func:`src.modalities.sample_structured_sensor_jam`, which the eval-time
    Sensor-Jammed Probe shares. Never zeroes raw ``ray_obs``; returns ``ray_keep`` ``(B, 1)`` for
    ``drop_base_stems={"ray": ray_keep}`` and the token mask with ``TS_TOK_ENEMY_VIS`` /
    ``TS_TOK_SOUND`` tokens hidden with probability ``drop_prob``.
    """
    return sample_structured_sensor_jam(tokens, token_mask, drop_prob=drop_prob, generator=generator)


def run_stage_a_stem_alignment(
    agent: TactiSwarmAgent,
    *,
    align_steps: int,
    device: torch.device,
    n_envs: int = 8,
    team_size: int = 5,
    rollout_len: int = 32,
    sensor_drop_prob: float = 0.5,
    align_lr: float = 1e-3,
    align_epochs: int = 2,
    seed: int = 42,
    preset_id: int = 0,
    mutator_mix: bool = False,
    fixed_map_seed: int | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    sim_backend: str = "cpu",
    use_amp: bool = False,
    ammo_cqb: bool | None = None,
) -> dict[str, Any]:
    """Run Stage-A self-supervised cross-modal JEPA alignment with core & policy frozen (RFC §3.4).

    Collects on-policy rollouts from the frozen agent while generating Honest-View audio/pixel
    observations, then trains ONLY attached multimodal stem parameters (``AudioEnvelopeStem``,
    ``NanoPatchPixelStem``, and ``ZeroGatedVisualCrossAttention``) to match ``sg(h_t^teacher)``
    and future JEPA latent targets under **post-encoder** ray dropout (``drop_base_stems`` on
    ``E_ray(x_ray)`` — never zeroing raw ``ray_obs``) and ``p_drop`` visible enemy/sound token
    masking. Restores original ``requires_grad`` flags in ``finally`` for Stage-B joint RL.
    """
    if int(align_steps) <= 0:
        return {"stage_a_steps": 0, "stage_a_updates": 0}
    if not bool(getattr(agent, "use_world_core", False)):
        raise ValueError("Stage-A stem alignment (--align-new-stems-steps > 0) requires use_world_core=True")
    stem_params = agent.multimodal_stem_parameters()
    if not stem_params:
        raise ValueError(
            "Stage-A stem alignment (--align-new-stems-steps > 0) requires at least one attached "
            "multimodal stem (--use-audio-stem and/or --use-pixel-stem)"
        )
    p_drop = float(sensor_drop_prob)
    if not math.isfinite(p_drop) or p_drop < 0.0 or p_drop > 1.0:
        raise ValueError(f"--align-sensor-drop-prob must be in [0.0, 1.0], got {sensor_drop_prob}")

    use_aud = bool(getattr(agent, "use_audio_stem", False))
    use_vis = bool(getattr(agent, "use_pixel_stem", False))
    use_nav = bool(getattr(agent, "use_nav_obs", False))
    t_len = max(2, int(rollout_len))
    n_e = max(1, int(n_envs))
    ts = max(1, int(team_size))
    n_streams = n_e * ts
    steps_per_chunk = t_len * n_streams
    n_chunks = max(1, math.ceil(int(align_steps) / steps_per_chunk))
    n_epochs = max(2, int(align_epochs))

    stem_ids = {id(p) for p in stem_params}
    orig_req_grad: dict[int, bool] = {}
    for p in agent.parameters():
        orig_req_grad[id(p)] = bool(p.requires_grad)
        p.requires_grad_(id(p) in stem_ids)

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_enabled else nullcontext()

    rng = np.random.default_rng(int(seed) + 4049)
    specs = []
    for _i in range(n_e):
        sp = sample_mutator_spec(
            preset_id,
            rng,
            mutator_mix=bool(mutator_mix),
            fixed_map_seed=fixed_map_seed,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
        )
        sp.team_size = ts
        specs.append(sp)

    use_cuda_sim = str(sim_backend).strip().lower() == "cuda" and device.type == "cuda"
    align_env: Any = None
    try:
        if use_cuda_sim:
            from sim.cuda_env import TactiSwarmCudaVecEnv

            align_env = TactiSwarmCudaVecEnv(
                n_envs=n_e,
                preset_id=preset_id,
                seed=int(seed) + 4051,
                auto_reset=True,
                specs=specs,
                include_nav_obs=use_nav,
                include_audio_obs=use_aud,
                include_vis_obs=use_vis,
                device=device,
            )
        else:
            # Pixel stagger (#355): frames reach the stems only through ``encode_vis_sequence``'s
            # causal latch plan, which re-encodes the crops ``act`` would on the env's own tick
            # (streams = team 0 in order, ``team_size=ts``, the plan restarts on every auto-reset).
            align_env = TactiSwarmVecEnv(
                n_envs=n_e,
                preset_id=preset_id,
                seed=int(seed) + 4051,
                auto_reset=True,
                specs=specs,
                include_nav_obs=use_nav,
                include_audio_obs=use_aud,
                include_vis_obs=use_vis,
                vis_refresh_stride=int(agent.visual_refresh_stride) if use_vis else 1,
            )

        stage_a_ammo_cqb = (
            bool(int(rule_flags_or) & int(RULE_AMMO_CQB))
            if ammo_cqb is None
            else bool(ammo_cqb)
        )
        opp_bot = make_bot("tactical", seed=int(seed) + 4057, ammo_cqb=stage_a_ammo_cqb)
        opp_bot.reset(n_envs=n_e, team_size=ts)
        obs = align_env.reset()

        opt = torch.optim.Adam(stem_params, lr=float(align_lr), eps=1e-5)
        rollout_state = agent.init_state(n_streams, device=device)
        done_prev = torch.ones((n_streams,), device=device, dtype=torch.bool)

        def _to_dev_learner(arr: Any, trailing: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if isinstance(arr, torch.Tensor):
                return arr[:, :ts].to(device=device, dtype=dtype).reshape(n_streams, *trailing)
            return torch.from_numpy(np.ascontiguousarray(arr[:, :ts])).to(device=device, dtype=dtype).reshape(
                n_streams, *trailing
            )

        def _to_dev_rc(arr: Any) -> torch.Tensor:
            if isinstance(arr, torch.Tensor):
                rc_e = arr.to(device=device, dtype=torch.float32)
            else:
                rc_e = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)
            return rc_e.unsqueeze(1).expand(n_e, ts, RULE_CARD_DIM).reshape(n_streams, RULE_CARD_DIM)

        def _obs_for_cpu_bot(cur_obs: BatchObs) -> BatchObs:
            if not isinstance(cur_obs.self_obs, torch.Tensor):
                return cur_obs
            return BatchObs(
                self_obs=cur_obs.self_obs.detach().cpu().numpy(),
                ray_obs=cur_obs.ray_obs.detach().cpu().numpy(),
                tokens=cur_obs.tokens.detach().cpu().numpy(),
                token_mask=cur_obs.token_mask.detach().cpu().numpy(),
                rule_card=cur_obs.rule_card.detach().cpu().numpy(),
                global_state=cur_obs.global_state.detach().cpu().numpy(),
                nav_obs=cur_obs.nav_obs.detach().cpu().numpy() if cur_obs.nav_obs is not None else None,
            )

        total_steps_collected = 0
        total_opt_steps = 0
        last_loss = 0.0
        last_h_mse = 0.0
        last_h_cos = 0.0
        last_jepa_mse = 0.0

        move_all = np.zeros((n_e, 2 * ts), dtype=np.uint8)
        aim_all = np.full((n_e, 2 * ts), AIM_IDX_ZERO, dtype=np.uint8)
        act_all = np.zeros((n_e, 2 * ts), dtype=np.uint8)

        for _chunk in range(n_chunks):
            chunk_init_state = rollout_state.detach()

            c_self = torch.empty((t_len, n_streams, SELF_OBS_DIM), device=device, dtype=torch.float32)
            c_ray = torch.empty((t_len, n_streams, NUM_RAYS, RAY_FEAT_DIM), device=device, dtype=torch.float32)
            c_tok = torch.empty((t_len, n_streams, MAX_TOKENS, TOKEN_DIM), device=device, dtype=torch.float32)
            c_tm = torch.empty((t_len, n_streams, MAX_TOKENS), device=device, dtype=torch.uint8)
            c_rc = torch.empty((t_len, n_streams, RULE_CARD_DIM), device=device, dtype=torch.float32)
            c_nav = (
                torch.empty((t_len, n_streams, NAV_OBS_DIM), device=device, dtype=torch.float32)
                if use_nav
                else None
            )
            c_aud = (
                torch.empty((t_len, n_streams, AUDIO_EARS, AUDIO_DIM), device=device, dtype=torch.float32)
                if use_aud
                else None
            )
            c_vis = (
                torch.empty((t_len, n_streams, VIS_H, VIS_W, VIS_C), device=device, dtype=torch.float32)
                if use_vis
                else None
            )
            c_prev_act = torch.empty((t_len, n_streams, ACTION_OH_DIM), device=device, dtype=torch.float32)
            c_move = torch.empty((t_len, n_streams), device=device, dtype=torch.long)
            c_aim = torch.empty((t_len, n_streams), device=device, dtype=torch.long)
            c_stance = torch.empty((t_len, n_streams), device=device, dtype=torch.long)
            c_done = torch.empty((t_len, n_streams), device=device, dtype=torch.bool)
            c_done_prev = torch.empty((t_len, n_streams), device=device, dtype=torch.bool)
            c_alive = torch.empty((t_len, n_streams), device=device, dtype=torch.bool)

            agent.eval()
            with torch.no_grad():
                for t in range(t_len):
                    so_t = _to_dev_learner(obs.self_obs, (SELF_OBS_DIM,), torch.float32)
                    ro_t = _to_dev_learner(obs.ray_obs, (NUM_RAYS, RAY_FEAT_DIM), torch.float32)
                    tk_t = _to_dev_learner(obs.tokens, (MAX_TOKENS, TOKEN_DIM), torch.float32)
                    tm_t = _to_dev_learner(obs.token_mask, (MAX_TOKENS,), torch.uint8)
                    rc_t = _to_dev_rc(obs.rule_card)
                    nav_t = (
                        _to_dev_learner(obs.nav_obs, (NAV_OBS_DIM,), torch.float32)
                        if (use_nav and obs.nav_obs is not None)
                        else None
                    )
                    aud_t = (
                        _to_dev_learner(obs.audio_obs, (AUDIO_EARS, AUDIO_DIM), torch.float32)
                        if (use_aud and obs.audio_obs is not None)
                        else None
                    )
                    vis_t = (
                        _to_dev_learner(obs.vis_obs, (VIS_H, VIS_W, VIS_C), torch.float32)
                        if (use_vis and obs.vis_obs is not None)
                        else None
                    )

                    c_self[t] = so_t
                    c_ray[t] = ro_t
                    c_tok[t] = tk_t
                    c_tm[t] = tm_t
                    c_rc[t] = rc_t
                    if c_nav is not None and nav_t is not None:
                        c_nav[t] = nav_t
                    if c_aud is not None and aud_t is not None:
                        c_aud[t] = aud_t
                    if c_vis is not None and vis_t is not None:
                        c_vis[t] = vis_t
                    c_prev_act[t] = rollout_state.prev_act
                    c_done_prev[t] = done_prev
                    c_alive[t] = so_t[:, 8] > 0.5

                    # Frozen structured-only rollouts keep on-policy distribution clean during Stage A.
                    out = agent.act(
                        so_t,
                        ro_t,
                        tk_t,
                        tm_t,
                        rc_t,
                        state=rollout_state,
                        deterministic=False,
                        nav_obs=nav_t,
                        team_size=ts,
                    )
                    rollout_state = out["state"]
                    c_move[t] = out["move_dir"]
                    c_aim[t] = out["aim_delta"]
                    c_stance[t] = out["stance_act"]

                    m_blue = out["sim_move_dir"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    a_blue = out["aim_delta"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    s_blue = out["stance_act"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    m_red, a_red, s_red = opp_bot.act_batch(_obs_for_cpu_bot(obs), team=1, team_size=ts)
                    move_all[:, :ts] = m_blue
                    aim_all[:, :ts] = a_blue
                    act_all[:, :ts] = s_blue
                    move_all[:, ts : 2 * ts] = m_red
                    aim_all[:, ts : 2 * ts] = a_red
                    act_all[:, ts : 2 * ts] = s_red

                    obs, _rews, dones_env = align_env.step(move_all, aim_all, act_all)
                    dones_np = (
                        dones_env.detach().cpu().numpy()
                        if isinstance(dones_env, torch.Tensor)
                        else np.asarray(dones_env)
                    ).astype(bool)
                    if bool(dones_np.any()):
                        opp_bot.reset_envs(dones_np)
                        d_streams = torch.from_numpy(np.repeat(dones_np, ts)).to(device=device, dtype=torch.bool)
                        rollout_state = rollout_state.reset_where(d_streams)
                    else:
                        d_streams = torch.zeros((n_streams,), device=device, dtype=torch.bool)
                    c_done[t] = d_streams
                    done_prev = d_streams

            total_steps_collected += steps_per_chunk

            # Precompute frozen parent teacher targets sg(h_t^teacher) and z_phys_teacher
            # using CLEAN un-dropped structured sensors and NO new-stem contribution.
            tb = t_len * n_streams
            so_flat = c_self.reshape(tb, SELF_OBS_DIM)
            ro_flat = c_ray.reshape(tb, NUM_RAYS, RAY_FEAT_DIM)
            tk_flat = c_tok.reshape(tb, MAX_TOKENS, TOKEN_DIM)
            tm_flat = c_tm.reshape(tb, MAX_TOKENS)
            rc_flat = c_rc.reshape(tb, RULE_CARD_DIM)
            nav_flat = c_nav.reshape(tb, NAV_OBS_DIM) if c_nav is not None else None
            aud_flat = c_aud.reshape(tb, AUDIO_EARS, AUDIO_DIM) if c_aud is not None else None
            alive_f = c_alive.reshape(tb).float()
            alive_denom = alive_f.sum().clamp_min(1.0)

            with torch.no_grad():
                h_teacher_flat = agent.encode_obs(
                    so_flat,
                    ro_flat,
                    tk_flat,
                    tm_flat,
                    rc_flat,
                    nav_obs=nav_flat,
                    audio_obs=None,
                    visual_tokens=None,
                    drop_base_stems=None,
                ).detach()
                h_teacher_seq = h_teacher_flat.view(t_len, n_streams, agent.d_model)
                z_phys_teacher, _, _ = agent.unroll_context(
                    h_teacher_seq,
                    c_prev_act,
                    c_done_prev,
                    chunk_init_state,
                )
                z_phys_teacher = z_phys_teacher.detach()
                act_oh_seq = encode_factored_action(
                    c_move,
                    c_aim,
                    c_stance,
                    dtype=h_teacher_flat.dtype,
                    num_aim_deltas=int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)),
                )
                e_act_seq = agent.encode_action(act_oh_seq).detach()

            # Train ONLY multimodal stem parameters under post-encoder ray & enemy/sound token dropout.
            agent.train()
            last_vis_fin: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            for _ep in range(n_epochs):
                ray_keep, tm_dropped = apply_post_encoder_structured_dropout(
                    tk_flat,
                    tm_flat,
                    drop_prob=p_drop,
                )
                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    vis_tok_flat: torch.Tensor | None = None
                    vis_mask_flat: torch.Tensor | None = None
                    if use_vis and c_vis is not None:
                        vis_tok_seq, vis_val_seq, fin_vtok, fin_vval, fin_vtick = agent.encode_vis_sequence(
                            c_vis,
                            c_done_prev,
                            chunk_init_state,
                            team_size=ts,
                        )
                        last_vis_fin = (fin_vtok, fin_vval, fin_vtick)
                        vis_tok_flat = vis_tok_seq.reshape(tb, VIS_NUM_TOKENS, agent.d_model)
                        vis_mask_flat = vis_val_seq.reshape(tb, 1).expand(tb, VIS_NUM_TOKENS)

                    h_student_flat = agent.encode_obs(
                        so_flat,
                        ro_flat,
                        tk_flat,
                        tm_dropped,
                        rc_flat,
                        nav_obs=nav_flat,
                        audio_obs=aud_flat,
                        visual_tokens=vis_tok_flat,
                        visual_mask=vis_mask_flat,
                        drop_base_stems={"ray": ray_keep},
                    )
                    h_s_f = h_student_flat.float()
                    h_t_f = h_teacher_flat.float()
                    loss_h_mse = ((h_s_f - h_t_f).pow(2).mean(dim=-1) * alive_f).sum() / alive_denom
                    cos_row = F.cosine_similarity(h_s_f, h_t_f, dim=-1, eps=1e-8)
                    mean_h_cos = (cos_row * alive_f).sum() / alive_denom
                    loss_h_cos = ((1.0 - cos_row) * alive_f).sum() / alive_denom

                    loss_jepa = h_s_f.new_zeros(())
                    if (
                        not agent.strip_jepa_dyn
                        and agent.world_core is not None
                        and agent.world_core.jepa_dyn is not None
                        and t_len >= 2
                    ):
                        h_s_seq = h_student_flat.view(t_len, n_streams, agent.d_model)
                        valid_next = (
                            c_alive[:-1].float() * (~c_done[:-1]).float() * c_alive[1:].float()
                        ).reshape(-1)
                        valid_denom = valid_next.sum().clamp_min(1.0)
                        pred_next = agent.world_core.predict_next(
                            h_s_seq[:-1].reshape(-1, agent.d_model),
                            e_act_seq[:-1].reshape(-1, e_act_seq.shape[-1]),
                            z_phys=z_phys_teacher[:-1].reshape(-1, agent.phys_dim),
                        ).float()
                        tgt_next = h_teacher_seq[1:].reshape(-1, agent.d_model).float()
                        loss_jepa = (
                            (pred_next - tgt_next).pow(2).mean(dim=-1) * valid_next
                        ).sum() / valid_denom

                    loss = loss_h_mse + 0.5 * loss_h_cos + 0.5 * loss_jepa

                loss.backward()
                torch.nn.utils.clip_grad_norm_(stem_params, max_norm=1.0)
                opt.step()
                total_opt_steps += 1
                last_loss = float(loss.detach().cpu().item())
                last_h_mse = float(loss_h_mse.detach().cpu().item())
                last_h_cos = float(mean_h_cos.detach().cpu().item())
                last_jepa_mse = float(loss_jepa.detach().cpu().item())

            # Carry visual latch & tick phase seamlessly across consecutive Stage-A chunks
            if last_vis_fin is not None:
                fin_vtok, fin_vval, fin_vtick = last_vis_fin
                rollout_state.latched_vis_tokens = fin_vtok
                rollout_state.latched_vis_valid = fin_vval
                rollout_state.vis_tick = fin_vtick
                if bool(done_prev.any()):
                    rollout_state = rollout_state.reset_where(done_prev)

        summary: dict[str, Any] = {
            "stage_a_steps": int(total_steps_collected),
            "stage_a_updates": int(total_opt_steps),
            "stage_a_loss": last_loss,
            "stage_a_h_mse": last_h_mse,
            "stage_a_h_cos": last_h_cos,
            "stage_a_jepa_mse": last_jepa_mse,
            "stage_a_sensor_drop_prob": p_drop,
        }
        if use_aud and agent.stems is not None and "audio" in agent.stems.residual_stems:
            aud_stem = agent.stems.residual_stems["audio"]
            summary["stage_a_alpha_audio_abs_mean"] = float(aud_stem.alpha.detach().abs().mean().item())
        if use_vis and agent.stems is not None and agent.stems.visual_cross_attn is not None:
            summary["stage_a_alpha_vis_abs_mean"] = float(
                agent.stems.visual_cross_attn.alpha.detach().abs().mean().item()
            )
        return summary
    finally:
        if align_env is not None:
            align_env.close()
        for p in agent.parameters():
            p.requires_grad_(orig_req_grad.get(id(p), True))


def run_fine_aim_alignment(
    agent: TactiSwarmAgent,
    env: Any,
    *,
    align_steps: int,
    device: torch.device,
    seed: int = 42,
    align_lr: float = 1e-3,
    align_epochs: int = 2,
    rollout_chunk_len: int = 32,
    minibatch_size: int = 2048,
    rule_flags_or: int = 0,
) -> dict[str, Any]:
    """Optional pre-PPO surgical Stage-0 fine-aim alignment (RFC #128 Slice C1b).

    Rolls out a frozen deepcopy of ``agent`` in ``env`` using 100% Honest-View observations,
    freezes every module of ``agent`` except ``aim_head`` and the newly spliced unit-bearing
    columns ``entity_encoder.0.weight[:, token_dim:]`` (preserving original ``[:, :token_dim]``,
    bias, and LayerNorm bit-exactly via gradient masking), and trains them with Adam (``eps=1e-8``) on:
      - All alive ticks: nullspace-preserving anchors ``5.0 * (move_kl + stance_kl) + 5.0 * (1 - h_cos)``
      - Visible-enemy alive ticks: exact 11-bin visible-enemy bearing cross-entropy (weight 3.0)
      - Non-combat alive ticks: 2.0x KL to the frozen initial 7-bin aim distribution (pushing
        non-combat fine bins 7..10 down to prevent transit dither).
    Restores original ``requires_grad`` flags and resets ``env`` cleanly in ``finally``.
    """
    if int(align_steps) <= 0:
        return {
            "fine_aim_align_steps": 0,
            "fine_aim_align_updates": 0,
            "fine_aim_align_vis_ticks": 0,
            "fine_aim_align_nc_ticks": 0,
            "fine_aim_align_vis_acc": 0.0,
            "fine_aim_align_ce": 0.0,
            "fine_aim_align_nc_kl": 0.0,
            "fine_aim_align_h_cos": 1.0,
        }
    cur_num_aim = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
    cur_num_stance = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
    if cur_num_aim != int(NUM_AIM_DELTAS_FINE):
        raise ValueError(
            f"--fine-aim-align-steps > 0 requires 11-bin --fine-aim (num_aim_deltas={NUM_AIM_DELTAS_FINE}), "
            f"got num_aim_deltas={cur_num_aim}"
        )

    trainable_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    ent_w_param: nn.Parameter | None = None
    ent_base_cols = int(getattr(agent, "token_dim", TOKEN_DIM))
    ent_mod = getattr(agent, "entity_encoder", None)
    if bool(getattr(agent, "use_unit_bearing_enc", False)) and ent_mod is not None:
        ent_lin = ent_mod[0] if isinstance(ent_mod, nn.Sequential) and len(ent_mod) > 0 else ent_mod
        if isinstance(ent_lin, nn.Linear) and int(ent_lin.weight.shape[1]) > ent_base_cols:
            ent_w_param = ent_lin.weight
            seen_ids.add(id(ent_w_param))
            trainable_params.append(ent_w_param)
    aim_mod = getattr(agent, "aim_head", None)
    if aim_mod is not None:
        for p in aim_mod.parameters():
            pid = id(p)
            if pid not in seen_ids:
                seen_ids.add(pid)
                trainable_params.append(p)
    if not trainable_params:
        raise ValueError("run_fine_aim_alignment requires agent.entity_encoder and/or agent.aim_head parameters")

    orig_training = bool(agent.training)
    orig_req_grad: dict[int, bool] = {}
    for p in agent.parameters():
        orig_req_grad[id(p)] = bool(p.requires_grad)

    ref_agent: TactiSwarmAgent | None = copy.deepcopy(agent).to(device).eval()
    for p in ref_agent.parameters():
        p.requires_grad_(False)

    for p in agent.parameters():
        p.requires_grad_(id(p) in seen_ids)

    use_dir_move = bool(getattr(agent, "use_dir_move_head", False))
    use_nav = bool(getattr(agent, "use_nav_obs", False) or use_dir_move)
    use_aud = bool(getattr(agent, "use_audio_stem", False))
    use_vis = bool(getattr(agent, "use_pixel_stem", False))
    use_slam = bool(getattr(agent, "use_slam_obs", False))
    use_smem = bool(getattr(agent, "use_spatial_mem", False))
    use_macro_mg = bool(getattr(agent, "use_macro_mingru", False))
    use_macro_mgr = bool(getattr(agent, "use_macro_manager", False))
    use_macro_rad = bool(getattr(agent, "use_macro_radio", False))

    n_e = int(env.n_envs)
    ts = int(env.team_size)
    n_streams_align = n_e * ts
    total_ticks = max(1, math.ceil(int(align_steps) / max(1, n_streams_align)))
    t_len = min(max(1, int(rollout_chunk_len)), total_ticks)
    n_chunks = max(1, math.ceil(total_ticks / t_len))
    n_epochs = max(1, int(align_epochs))
    mb_sz = max(1, int(minibatch_size))

    # Exact midpoint edges (in radians) for append-order 11-bin fine aim:
    # sorted angles: [-45, -15, -5, -2, -0.5, 0, +0.5, +2, +5, +15, +45] deg
    fine_edges_rad = torch.tensor(
        [math.radians(d) for d in (-30.0, -10.0, -3.5, -1.25, -0.25, 0.25, 1.25, 3.5, 10.0, 30.0)],
        device=device,
        dtype=torch.float32,
    )
    fine_sorted_to_bin = torch.tensor(
        [0, 1, 2, 7, 8, 3, 9, 10, 4, 5, 6],
        device=device,
        dtype=torch.long,
    )

    def _to_dev_learner(arr: Any, trailing: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr[:, :ts].to(device=device, dtype=dtype).reshape(n_streams_align, *trailing)
        return (
            torch.from_numpy(np.ascontiguousarray(arr[:, :ts]))
            .to(device=device, dtype=dtype)
            .reshape(n_streams_align, *trailing)
        )

    def _to_dev_rc(arr: Any) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            rc_e = arr.to(device=device, dtype=torch.float32)
        else:
            rc_e = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)
        return rc_e.unsqueeze(1).expand(n_e, ts, RULE_CARD_DIM).reshape(n_streams_align, RULE_CARD_DIM)

    def _to_dev_env(arr: Any, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.to(device=device, dtype=dtype)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

    def _obs_for_cpu_bot(cur_obs: BatchObs) -> BatchObs:
        if not isinstance(cur_obs.self_obs, torch.Tensor):
            return cur_obs
        return BatchObs(
            self_obs=cur_obs.self_obs.detach().cpu().numpy(),
            ray_obs=cur_obs.ray_obs.detach().cpu().numpy(),
            tokens=cur_obs.tokens.detach().cpu().numpy(),
            token_mask=cur_obs.token_mask.detach().cpu().numpy(),
            rule_card=cur_obs.rule_card.detach().cpu().numpy(),
            global_state=cur_obs.global_state.detach().cpu().numpy(),
            nav_obs=cur_obs.nav_obs.detach().cpu().numpy() if cur_obs.nav_obs is not None else None,
        )

    try:
        opp_bot = make_bot(
            "tactical",
            seed=int(seed) + 4129,
            ammo_cqb=bool(int(rule_flags_or) & int(RULE_AMMO_CQB)),
        )
        opp_bot.reset(n_envs=n_e, team_size=ts)
        obs = env.reset()
        opt = torch.optim.Adam(trainable_params, lr=float(align_lr), eps=1e-8)
        rollout_state = ref_agent.init_state(n_streams_align, device=device)

        move_all = np.zeros((n_e, 2 * ts), dtype=np.uint8)
        aim_all = np.full((n_e, 2 * ts), AIM_IDX_ZERO, dtype=np.uint8)
        act_all = np.zeros((n_e, 2 * ts), dtype=np.uint8)

        total_steps_collected = 0
        total_opt_steps = 0
        vis_count = 0
        vis_correct = 0
        ce_sum = 0.0
        nc_count = 0
        nc_kl_sum = 0.0
        h_cos_sum = 0.0

        ticks_remaining = total_ticks
        for _chunk in range(n_chunks):
            cur_t = min(t_len, ticks_remaining)
            if cur_t <= 0:
                break
            ticks_remaining -= cur_t

            c_self = torch.empty((cur_t, n_streams_align, SELF_OBS_DIM), device=device, dtype=torch.float32)
            c_ray = torch.empty((cur_t, n_streams_align, NUM_RAYS, RAY_FEAT_DIM), device=device, dtype=torch.float32)
            c_tok = torch.empty((cur_t, n_streams_align, MAX_TOKENS, TOKEN_DIM), device=device, dtype=torch.float32)
            c_tm = torch.empty((cur_t, n_streams_align, MAX_TOKENS), device=device, dtype=torch.uint8)
            c_rc = torch.empty((cur_t, n_streams_align, RULE_CARD_DIM), device=device, dtype=torch.float32)
            c_alive = torch.empty((cur_t, n_streams_align), device=device, dtype=torch.bool)
            c_nav = (
                torch.empty((cur_t, n_streams_align, NAV_OBS_DIM), device=device, dtype=torch.float32)
                if use_nav
                else None
            )
            c_aud = (
                torch.empty((cur_t, n_streams_align, AUDIO_EARS, AUDIO_DIM), device=device, dtype=torch.float32)
                if use_aud
                else None
            )
            c_vtok = (
                torch.empty((cur_t, n_streams_align, VIS_NUM_TOKENS, agent.d_model), device=device, dtype=torch.float32)
                if use_vis
                else None
            )
            c_vmask = (
                torch.empty((cur_t, n_streams_align, VIS_NUM_TOKENS), device=device, dtype=torch.bool)
                if use_vis
                else None
            )
            c_slam = (
                torch.empty(
                    (cur_t, n_streams_align, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    device=device,
                    dtype=torch.float32,
                )
                if use_slam
                else None
            )
            c_env_dims = (
                torch.empty((cur_t, n_streams_align), device=device, dtype=torch.float32)
                if (use_slam or use_smem)
                else None
            )
            c_smem = (
                torch.empty(
                    (cur_t, n_streams_align, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM),
                    device=device,
                    dtype=torch.float32,
                )
                if use_smem
                else None
            )
            c_z_phys = torch.empty((cur_t, n_streams_align, agent.phys_dim), device=device, dtype=torch.float32)
            c_z_team = torch.empty((cur_t, n_streams_align, agent.team_dim), device=device, dtype=torch.float32)
            c_z_opp = torch.empty((cur_t, n_streams_align, agent.opp_dim), device=device, dtype=torch.float32)
            c_z_macro = (
                torch.empty((cur_t, n_streams_align, agent.macro_dim), device=device, dtype=torch.float32)
                if use_macro_mg
                else None
            )
            c_macro_opt = (
                torch.empty((cur_t, n_streams_align), device=device, dtype=torch.long)
                if use_macro_mgr
                else None
            )
            c_macro_rv = (
                torch.empty((cur_t, n_streams_align, MACRO_RADIO_DIM), device=device, dtype=torch.float32)
                if use_macro_rad
                else None
            )
            c_prev_act = (
                torch.empty(
                    (cur_t, n_streams_align, int(getattr(agent, "action_oh_dim", ACTION_OH_DIM))),
                    device=device,
                    dtype=torch.float32,
                )
                if use_dir_move
                else None
            )
            c_h_ref = torch.empty((cur_t, n_streams_align, agent.d_model), device=device, dtype=torch.float32)
            c_m_ref = torch.empty((cur_t, n_streams_align, NUM_MOVE_DIRS), device=device, dtype=torch.float32)
            c_a_ref = torch.empty((cur_t, n_streams_align, cur_num_aim), device=device, dtype=torch.float32)
            c_s_ref = torch.empty((cur_t, n_streams_align, cur_num_stance), device=device, dtype=torch.float32)

            ref_agent.eval()
            with torch.no_grad():
                for t in range(cur_t):
                    so_t = _to_dev_learner(obs.self_obs, (SELF_OBS_DIM,), torch.float32)
                    ro_t = _to_dev_learner(obs.ray_obs, (NUM_RAYS, RAY_FEAT_DIM), torch.float32)
                    tk_t = _to_dev_learner(obs.tokens, (MAX_TOKENS, TOKEN_DIM), torch.float32)
                    tm_t = _to_dev_learner(obs.token_mask, (MAX_TOKENS,), torch.uint8)
                    rc_t = _to_dev_rc(obs.rule_card)
                    nav_raw = obs.nav_obs
                    if use_nav and nav_raw is None and hasattr(env, "compute_nav_obs"):
                        nav_raw = env.compute_nav_obs()
                    nav_t = (
                        _to_dev_learner(nav_raw, (NAV_OBS_DIM,), torch.float32)
                        if (use_nav and nav_raw is not None)
                        else None
                    )
                    aud_t = (
                        _to_dev_learner(obs.audio_obs, (AUDIO_EARS, AUDIO_DIM), torch.float32)
                        if (use_aud and obs.audio_obs is not None)
                        else None
                    )
                    vis_t = (
                        _to_dev_learner(obs.vis_obs, (VIS_H, VIS_W, VIS_C), torch.float32)
                        if (use_vis and obs.vis_obs is not None)
                        else None
                    )
                    slam_t = (
                        _to_dev_learner(obs.slam_obs, (SLAM_GRID, SLAM_GRID, SLAM_CHANNELS), torch.float32)
                        if (use_slam and obs.slam_obs is not None)
                        else None
                    )
                    if c_env_dims is not None:
                        if getattr(obs, "env_dims", None) is not None:
                            ed_e = _to_dev_env(obs.env_dims, torch.float32)
                        else:
                            ed_e = torch.tensor(
                                [float(map_dims(resolve_map_id(s))[0]) for s in env._specs],
                                device=device,
                                dtype=torch.float32,
                            )
                        ed_t: torch.Tensor | None = ed_e.unsqueeze(1).expand(n_e, ts).reshape(n_streams_align)
                    else:
                        ed_t = None

                    if c_prev_act is not None:
                        c_prev_act[t] = (
                            rollout_state.prev_act
                            * rollout_state.has_prev.to(rollout_state.prev_act.dtype).unsqueeze(-1)
                        ).float()

                    out = ref_agent.act(
                        so_t,
                        ro_t,
                        tk_t,
                        tm_t,
                        rc_t,
                        state=rollout_state,
                        deterministic=False,
                        nav_obs=nav_t,
                        audio_obs=aud_t,
                        vis_obs=vis_t,
                        slam_obs=slam_t,
                        team_size=ts,
                        return_log_prob=False,
                        env_dims=ed_t,
                    )
                    rollout_state = out["state"]

                    c_self[t] = so_t
                    c_ray[t] = ro_t
                    c_tok[t] = tk_t
                    c_tm[t] = tm_t
                    c_rc[t] = rc_t
                    c_alive[t] = so_t[:, 8] > 0.5
                    if c_nav is not None:
                        c_nav[t] = nav_t if nav_t is not None else 0.0
                    if c_aud is not None:
                        c_aud[t] = aud_t if aud_t is not None else 0.0
                    if c_vtok is not None and c_vmask is not None:
                        lv_tok = rollout_state.latched_vis_tokens
                        lv_val = rollout_state.latched_vis_valid
                        if lv_tok is not None:
                            c_vtok[t] = lv_tok.float()
                            if lv_val is not None:
                                c_vmask[t] = lv_val.bool().unsqueeze(-1).expand(n_streams_align, VIS_NUM_TOKENS)
                            else:
                                c_vmask[t] = True
                        else:
                            c_vtok[t] = 0.0
                            c_vmask[t] = False
                    if c_slam is not None:
                        c_slam[t] = slam_t if slam_t is not None else 0.0
                    if c_env_dims is not None and ed_t is not None:
                        c_env_dims[t] = ed_t
                    if c_smem is not None:
                        sm_out = out.get("spatial_mem")
                        c_smem[t] = sm_out.float() if sm_out is not None else 0.0
                    c_z_phys[t] = out["z_phys"].float()
                    c_z_team[t] = out["z_team"].float()
                    c_z_opp[t] = out["z_opp"].float()
                    if c_z_macro is not None:
                        zm_out = out.get("z_macro")
                        c_z_macro[t] = zm_out.float() if zm_out is not None else 0.0
                    if c_macro_opt is not None:
                        mo_out = out.get("macro_option")
                        c_macro_opt[t] = mo_out.long() if mo_out is not None else 0
                    if c_macro_rv is not None:
                        mrv_out = out.get("macro_radio_vec")
                        c_macro_rv[t] = mrv_out.float() if mrv_out is not None else 0.0
                    c_h_ref[t] = out["h_t"].float()
                    c_m_ref[t] = out["move_logits"].float()
                    c_a_ref[t] = out["aim_logits"].float()
                    c_s_ref[t] = out["stance_logits"].float()

                    m_blue = out["sim_move_dir"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    a_blue = out["aim_delta"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    s_blue = out["stance_act"].view(n_e, ts).cpu().numpy().astype(np.uint8)
                    m_red, a_red, s_red = opp_bot.act_batch(_obs_for_cpu_bot(obs), team=1, team_size=ts)
                    move_all[:, :ts] = m_blue
                    aim_all[:, :ts] = a_blue
                    act_all[:, :ts] = s_blue
                    move_all[:, ts : 2 * ts] = m_red
                    aim_all[:, ts : 2 * ts] = a_red
                    act_all[:, ts : 2 * ts] = s_red

                    obs, _rews, dones_env = env.step(move_all, aim_all, act_all, auto_reset=True)
                    dones_np = (
                        dones_env.detach().cpu().numpy()
                        if isinstance(dones_env, torch.Tensor)
                        else np.asarray(dones_env)
                    ).astype(bool)
                    if bool(dones_np.any()):
                        opp_bot.reset_envs(dones_np)
                        d_streams = torch.from_numpy(np.repeat(dones_np, ts)).to(device=device, dtype=torch.bool)
                        rollout_state = rollout_state.reset_where(d_streams)

            tb = cur_t * n_streams_align
            total_steps_collected += tb

            f_self = c_self.reshape(tb, SELF_OBS_DIM)
            f_ray = c_ray.reshape(tb, NUM_RAYS, RAY_FEAT_DIM)
            f_tok = c_tok.reshape(tb, MAX_TOKENS, TOKEN_DIM)
            f_tm = c_tm.reshape(tb, MAX_TOKENS)
            f_rc = c_rc.reshape(tb, RULE_CARD_DIM)
            f_alive = c_alive.reshape(tb)
            f_nav = c_nav.reshape(tb, NAV_OBS_DIM) if c_nav is not None else None
            f_aud = c_aud.reshape(tb, AUDIO_EARS, AUDIO_DIM) if c_aud is not None else None
            f_vtok = c_vtok.reshape(tb, VIS_NUM_TOKENS, agent.d_model) if c_vtok is not None else None
            f_vmask = c_vmask.reshape(tb, VIS_NUM_TOKENS) if c_vmask is not None else None
            f_slam = c_slam.reshape(tb, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS) if c_slam is not None else None
            f_env_dims = c_env_dims.reshape(tb) if c_env_dims is not None else None
            f_smem = c_smem.reshape(tb, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM) if c_smem is not None else None
            f_z_phys = c_z_phys.reshape(tb, agent.phys_dim)
            f_z_team = c_z_team.reshape(tb, agent.team_dim)
            f_z_opp = c_z_opp.reshape(tb, agent.opp_dim)
            f_z_macro = c_z_macro.reshape(tb, agent.macro_dim) if c_z_macro is not None else None
            f_macro_opt = c_macro_opt.reshape(tb) if c_macro_opt is not None else None
            f_macro_rv = c_macro_rv.reshape(tb, MACRO_RADIO_DIM) if c_macro_rv is not None else None
            f_prev_act = (
                c_prev_act.reshape(tb, int(getattr(agent, "action_oh_dim", ACTION_OH_DIM)))
                if c_prev_act is not None
                else None
            )
            f_h_ref = c_h_ref.reshape(tb, agent.d_model)
            f_m_ref = c_m_ref.reshape(tb, NUM_MOVE_DIRS)
            f_a_ref = c_a_ref.reshape(tb, cur_num_aim)
            f_s_ref = c_s_ref.reshape(tb, cur_num_stance)

            agent.train()
            for ep in range(n_epochs):
                perm = torch.randperm(tb, device=device)
                for start in range(0, tb, mb_sz):
                    idx = perm[start : start + mb_sz]
                    so_mb = f_self.index_select(0, idx)
                    ro_mb = f_ray.index_select(0, idx)
                    tk_mb = f_tok.index_select(0, idx)
                    tm_mb = f_tm.index_select(0, idx)
                    rc_mb = f_rc.index_select(0, idx)
                    al_mb = f_alive.index_select(0, idx)
                    nav_mb = f_nav.index_select(0, idx) if f_nav is not None else None
                    aud_mb = f_aud.index_select(0, idx) if f_aud is not None else None
                    vtok_mb = f_vtok.index_select(0, idx) if f_vtok is not None else None
                    vmask_mb = f_vmask.index_select(0, idx) if f_vmask is not None else None
                    slam_mb = f_slam.index_select(0, idx) if f_slam is not None else None
                    env_dims_mb = f_env_dims.index_select(0, idx) if f_env_dims is not None else None
                    smem_mb = f_smem.index_select(0, idx) if f_smem is not None else None
                    zp_mb = f_z_phys.index_select(0, idx)
                    zt_mb = f_z_team.index_select(0, idx)
                    zo_mb = f_z_opp.index_select(0, idx)
                    zm_mb = f_z_macro.index_select(0, idx) if f_z_macro is not None else None
                    mo_mb = f_macro_opt.index_select(0, idx) if f_macro_opt is not None else None
                    mrv_mb = f_macro_rv.index_select(0, idx) if f_macro_rv is not None else None
                    pa_mb = f_prev_act.index_select(0, idx) if f_prev_act is not None else None
                    href_mb = f_h_ref.index_select(0, idx)
                    mref_mb = f_m_ref.index_select(0, idx)
                    aref_mb = f_a_ref.index_select(0, idx)
                    sref_mb = f_s_ref.index_select(0, idx)

                    opt.zero_grad(set_to_none=True)
                    h_s = agent.encode_obs(
                        so_mb,
                        ro_mb,
                        tk_mb,
                        tm_mb,
                        rc_mb,
                        nav_obs=nav_mb,
                        audio_obs=aud_mb,
                        visual_tokens=vtok_mb,
                        visual_mask=vmask_mb,
                    )
                    m_logits_s, a_logits_s, s_logits_s = agent.actor_logits(
                        h_s,
                        zp_mb,
                        zt_mb,
                        zo_mb,
                        self_obs=so_mb,
                        rule_card=rc_mb,
                        nav_obs=nav_mb,
                        raw_stance_logits=False,
                        raw_move_logits=False,
                        z_macro=zm_mb,
                        macro_option=mo_mb,
                        macro_radio_vec=mrv_mb,
                        slam_obs=slam_mb,
                        spatial_mem=smem_mb,
                        prev_act=pa_mb,
                        env_dims=env_dims_mb,
                    )

                    vis_mask = (tm_mb > 0) & (tk_mb[..., 1] > 0.5)
                    has_vis = vis_mask.any(dim=-1)
                    vis_alive = al_mb & has_vis
                    nc_alive = al_mb & (~has_vis)

                    loss = a_logits_s.new_zeros((), dtype=torch.float32)
                    has_loss = False

                    if bool(al_mb.any()):
                        al_idx = torch.nonzero(al_mb, as_tuple=False).squeeze(-1)
                        m_kl = masked_categorical_kl(
                            mref_mb.index_select(0, al_idx).float(),
                            m_logits_s.index_select(0, al_idx).float(),
                        ).mean()
                        s_kl = masked_categorical_kl(
                            sref_mb.index_select(0, al_idx).float(),
                            s_logits_s.index_select(0, al_idx).float(),
                        ).mean()
                        h_cos_all = F.cosine_similarity(
                            h_s.index_select(0, al_idx).float(),
                            href_mb.index_select(0, al_idx).float(),
                            dim=-1,
                            eps=1e-8,
                        )
                        loss = loss + 5.0 * (m_kl + s_kl) + 5.0 * (1.0 - h_cos_all).mean()
                        has_loss = True

                    if bool(vis_alive.any()):
                        vis_idx = torch.nonzero(vis_alive, as_tuple=False).squeeze(-1)
                        tk_v = tk_mb.index_select(0, vis_idx)
                        vm_v = vis_mask.index_select(0, vis_idx)
                        closest = tk_v[..., 10].masked_fill(~vm_v, 1e9).argmin(dim=-1)
                        ar_v = torch.arange(vis_idx.numel(), device=device, dtype=torch.long)
                        rx_v = tk_v[ar_v, closest, 8].float()
                        ry_v = tk_v[ar_v, closest, 9].float()
                        phi_rad = torch.atan2(ry_v, rx_v)
                        target_bin = fine_sorted_to_bin[torch.bucketize(phi_rad, fine_edges_rad)]
                        a_v = a_logits_s.index_select(0, vis_idx).float()
                        ce_loss = F.cross_entropy(a_v, target_bin)
                        loss = loss + 3.0 * ce_loss
                        has_loss = True
                        if ep == n_epochs - 1:
                            nv = int(vis_idx.numel())
                            vis_count += nv
                            vis_correct += int((a_v.argmax(dim=-1) == target_bin).sum().item())
                            ce_sum += float(ce_loss.detach().item()) * nv

                    if bool(nc_alive.any()):
                        nc_idx = torch.nonzero(nc_alive, as_tuple=False).squeeze(-1)
                        a_nc = a_logits_s.index_select(0, nc_idx).float()
                        aref_nc = aref_mb.index_select(0, nc_idx).float()
                        ref_log_p7 = F.log_softmax(aref_nc[..., :NUM_AIM_DELTAS], dim=-1)
                        ref_p7 = ref_log_p7.exp()
                        stu_log_p11 = F.log_softmax(a_nc, dim=-1)
                        nc_kl = (ref_p7 * (ref_log_p7 - stu_log_p11[..., :NUM_AIM_DELTAS])).sum(dim=-1).mean()
                        h_s_nc = h_s.index_select(0, nc_idx).float()
                        h_ref_nc = href_mb.index_select(0, nc_idx).float()
                        h_cos_vec = F.cosine_similarity(h_s_nc, h_ref_nc, dim=-1, eps=1e-8)
                        loss = loss + 2.0 * nc_kl
                        has_loss = True
                        if ep == n_epochs - 1:
                            nnc = int(nc_idx.numel())
                            nc_count += nnc
                            nc_kl_sum += float(nc_kl.detach().item()) * nnc
                            h_cos_sum += float(h_cos_vec.detach().mean().item()) * nnc

                    if has_loss and loss.requires_grad:
                        loss.backward()
                        if ent_w_param is not None and ent_w_param.grad is not None:
                            ent_w_param.grad[:, :ent_base_cols].zero_()
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                        total_opt_steps += 1

        return {
            "fine_aim_align_steps": int(total_steps_collected),
            "fine_aim_align_updates": int(total_opt_steps),
            "fine_aim_align_vis_ticks": int(vis_count),
            "fine_aim_align_nc_ticks": int(nc_count),
            "fine_aim_align_vis_acc": float(vis_correct / vis_count) if vis_count > 0 else 0.0,
            "fine_aim_align_ce": float(ce_sum / vis_count) if vis_count > 0 else 0.0,
            "fine_aim_align_nc_kl": float(nc_kl_sum / nc_count) if nc_count > 0 else 0.0,
            "fine_aim_align_h_cos": float(h_cos_sum / nc_count) if nc_count > 0 else 1.0,
        }
    finally:
        for p in agent.parameters():
            p.requires_grad_(orig_req_grad.get(id(p), True))
        agent.train(orig_training)
        if ref_agent is not None:
            del ref_agent
        env.reset()


_run_fine_aim_alignment = run_fine_aim_alignment


# ---------------------------------------------------------------------------
# Environment & In-Distribution Mutator Randomization
# ---------------------------------------------------------------------------


def _resolve_map_pool(map_pool: str = "classic", map_id: int | None = None) -> tuple[int, ...]:
    if map_id is not None:
        mid = int(map_id)
        if not (0 <= mid < NUM_TOTAL_MAPS):
            raise ValueError(f"map_id must be in [0, {NUM_TOTAL_MAPS - 1}], got {mid}")
        return (mid,)
    key = str(map_pool or "classic").strip().lower()
    if key not in MAP_POOLS:
        raise ValueError(f"Unknown map_pool {map_pool!r}; valid choices: {sorted(MAP_POOLS)}")
    return MAP_POOLS[key]


def sample_mutator_spec(
    preset_id: int,
    rng: np.random.Generator,
    mutator_mix: bool = False,
    fixed_map_seed: int | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
) -> TSMutatorSpec:
    """Create a ``TSMutatorSpec`` with fresh procedural map seed, map pool selection, and optional in-dist DR.

    When ``mutator_mix=True``, gently randomizes continuous physics (speed, HP, friction,
    FOV, 0..1 tick delay, Protocol A/B rule-card visibility) while keeping held-out Cup
    mutators (Ricochet, Glass Cannon, Friendly Fire, Paper Walls, Proximity Radio,
    Total Blackout, and Swarm 8v8) strictly untouched.
    """
    map_seed = int(fixed_map_seed) if fixed_map_seed is not None else int(rng.integers(1, 2**31 - 1))
    pool = _resolve_map_pool(map_pool=map_pool, map_id=map_id)
    chosen_map_id = pool[0] if len(pool) == 1 else int(pool[int(rng.integers(0, len(pool)))])
    spec = preset_mutator(
        preset_id=preset_id,
        map_seed=map_seed,
        map_id=chosen_map_id,
        map_select=MAP_SELECT_EXPLICIT,
    )
    if rule_flags_or:
        spec.rule_flags = int(spec.rule_flags) | int(rule_flags_or)
    if rule_flags_clear:
        spec.rule_flags = int(spec.rule_flags) & ~int(rule_flags_clear)
    if mutator_mix:
        spec.speed_mult = float(rng.uniform(0.85, 1.15))
        spec.hp_mult = float(rng.uniform(0.80, 1.25))
        spec.friction = float(rng.uniform(0.65, 1.05))
        spec.fov_deg = float(rng.uniform(80.0, 115.0))
        spec.action_delay_ticks = int(1 if rng.random() < 0.20 else 0)
        spec.protocol_b_card = int(1 if rng.random() < 0.50 else 0)
    return spec


class _EvalVecEnvAdapter:
    """Thin adapter exposing ``reset_envs(done_mask)`` over ``TactiSwarmVecEnv(auto_reset=False)``
    so ``src.metrics.evaluate_matchup`` reads exact ``TSEpisodeStats`` before resetting done slots."""

    def __init__(
        self,
        n_envs: int,
        preset_id: int,
        seed: int,
        map_pool: str = "classic",
        map_id: int | None = None,
        include_nav_obs: bool = False,
        include_audio_obs: bool = False,
        include_vis_obs: bool = False,
        include_slam_obs: bool = False,
        rule_flags_or: int = 0,
        rule_flags_clear: int = 0,
        max_ticks: int | None = None,
        vis_refresh_stride: int = 1,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._pool = _resolve_map_pool(map_pool=map_pool, map_id=map_id)
        self._map_cursor = 0
        self._rule_flags_or = int(rule_flags_or)
        self._rule_flags_clear = int(rule_flags_clear)
        self._max_ticks = int(max_ticks) if (max_ticks is not None and int(max_ticks) > 0) else None
        specs = []
        for i in range(n_envs):
            mid = self._pool[i % len(self._pool)]
            sp = preset_mutator(
                preset_id=preset_id,
                map_seed=int(self._rng.integers(1, 2**31 - 1)),
                map_id=mid,
                map_select=MAP_SELECT_EXPLICIT,
            )
            if self._rule_flags_or:
                sp.rule_flags = int(sp.rule_flags) | self._rule_flags_or
            if self._rule_flags_clear:
                sp.rule_flags = int(sp.rule_flags) & ~self._rule_flags_clear
            if self._max_ticks is not None:
                sp.max_ticks = min(int(sp.max_ticks), self._max_ticks)
            specs.append(sp)
        self._map_cursor = n_envs
        self._env = TactiSwarmVecEnv(
            n_envs=n_envs,
            preset_id=preset_id,
            seed=seed,
            auto_reset=False,
            specs=specs,
            include_nav_obs=include_nav_obs,
            include_audio_obs=include_audio_obs,
            include_vis_obs=include_vis_obs,
            include_slam_obs=include_slam_obs,
            vis_refresh_stride=vis_refresh_stride,
        )
        self.n_envs = self._env.n_envs
        self.team_size = self._env.team_size
        self.auto_reset = False

    def reset(self) -> BatchObs:
        return self._env.reset()

    def reset_envs(self, done_mask: np.ndarray) -> BatchObs:
        mask = np.asarray(done_mask, dtype=np.uint8)
        if np.any(mask):
            for i in range(self.n_envs):
                if mask[i]:
                    self._env._specs[i].map_seed = int(self._rng.integers(1, 2**31 - 1))
                    self._env._specs[i].map_id = self._pool[self._map_cursor % len(self._pool)]
                    self._map_cursor += 1
            return self._env.reset(reset_mask=mask)
        return self._env.observe()

    def step(self, move: Any, aim: Any, act: Any) -> tuple[BatchObs, np.ndarray, np.ndarray]:
        return self._env.step(move, aim, act, auto_reset=False)

    def get_stats(self, env_idx: int) -> Any:
        return self._env.get_stats(env_idx)

    def get_render_snapshot(self, env_idx: int) -> Any:
        return self._env.get_render_snapshot(env_idx)

    def close(self) -> None:
        self._env.close()


# ---------------------------------------------------------------------------
# Privileged Belief Ghost Target Extraction (GPU-Vectorized)
# ---------------------------------------------------------------------------


def extract_belief_ghost_targets(
    global_state: torch.Tensor,
    self_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    team_ids: torch.Tensor,
    team_size: int,
    num_ghosts: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract top-K privileged relative enemy coordinates ``(rel_x, rel_y)`` and validity mask.

    Prioritizes **occluded** alive enemies (those not currently visible in ``TS_TOK_ENEMY_VIS``)
    sorted by distance, falling back to visible alive enemies if fewer than K are occluded.

    Args:
        global_state: ``(T, B, 128)`` privileged match + agent states.
        self_obs: ``(T, B, 32)`` ego observations (``[..., 0:2]`` = ego ``x/64, y/64``).
        tokens: ``(T, B, 32, 16)`` entity tokens.
        token_mask: ``(T, B, 32)`` uint8/bool validity mask.
        team_ids: ``(B,)`` int64 (0 = Blue ego, 1 = Red ego).
        team_size: active agents per team.
        num_ghosts: top-K ghosts (default 3).
    Returns:
        ``(targets [T, B, K, 2], valid [T, B, K])`` with coords clamped to ``[-1, 1]``.
    """
    t_len, bsz, _ = self_obs.shape
    device = self_obs.device
    dtype = self_obs.dtype

    # Extract all 2*team_size agents from global_state[16 : 16 + 4*(2*ts)]
    n_active = 2 * team_size
    ag = global_state[..., 16 : 16 + 4 * n_active].reshape(t_len, bsz, n_active, 4)
    # Blue enemies are indices [team_size : 2*team_size]; Red enemies are [0 : team_size].
    blue_enemies = ag[:, :, team_size:n_active, :]  # (T, B, ts, 4)
    red_enemies = ag[:, :, :team_size, :]           # (T, B, ts, 4)
    is_blue = (team_ids == 0).view(1, bsz, 1, 1)
    enemies = torch.where(is_blue, blue_enemies, red_enemies)  # (T, B, ts, 4)

    enemy_xy = enemies[..., :2]                     # (T, B, ts, 2) in [0, 1]
    enemy_alive = enemies[..., 2] > 1e-4            # (T, B, ts)

    ego_xy = self_obs[..., :2].unsqueeze(2)         # (T, B, 1, 2)
    rel_xy = (enemy_xy - ego_xy).clamp(-1.0, 1.0)   # (T, B, ts, 2)
    dist2 = (rel_xy * rel_xy).sum(dim=-1)           # (T, B, ts)

    # Identify which enemies are currently directly visible in TOK_ENEMY_VIS (index 1).
    # Note: sim/tactiswarm_core.c scales tokens[..., 6:8] by (1/32), whereas rel_xy is (1/64).
    vis_mask = (tokens[..., 1] > 0.5) & (token_mask > 0)        # (T, B, M)
    vis_xy = tokens[..., 6:8] * 0.5                             # (T, B, M, 2) = (dx/64, dy/64)
    # Pairwise distance between enemy rel_xy (T, B, ts, 1, 2) and vis tokens (T, B, 1, M, 2)
    diff_vis = rel_xy.unsqueeze(3) - vis_xy.unsqueeze(2)
    d2_vis = (diff_vis * diff_vis).sum(dim=-1)                  # (T, B, ts, M)
    d2_vis = d2_vis.masked_fill(~vis_mask.unsqueeze(2), 1e6)
    is_visible = d2_vis.min(dim=-1).values < (0.03 * 0.03)      # within ~2 meters

    # Sort score: occluded alive enemies strictly first (dist2 <= 2.0), then visible (+4.0),
    # then dead (+100.0).
    score = dist2 + is_visible.to(dtype) * 4.0 + (~enemy_alive).to(dtype) * 100.0

    k_take = min(num_ghosts, team_size)
    _, top_idx = torch.topk(score, k=k_take, dim=-1, largest=False)  # (T, B, k_take)
    gather_xy = top_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
    sel_xy = torch.gather(rel_xy, dim=2, index=gather_xy)            # (T, B, k_take, 2)
    sel_alive = torch.gather(enemy_alive, dim=2, index=top_idx)      # (T, B, k_take)

    if k_take < num_ghosts:
        pad = num_ghosts - k_take
        sel_xy = F.pad(sel_xy, (0, 0, 0, pad))
        sel_alive = F.pad(sel_alive, (0, pad), value=False)

    sel_xy = sel_xy * sel_alive.to(dtype).unsqueeze(-1)
    return sel_xy, sel_alive.to(dtype)


# ---------------------------------------------------------------------------
# Blended PFSP Opponent Pool & EMAgnet Helper
# ---------------------------------------------------------------------------


class PFSPOpponentPool:
    """Blended Prioritized Fictitious Self-Play opponent manager.

    Mixes:
      - Scripted tactical bots (``rush``, ``hold``, ``tactical``)
      - Latest self-copy of the learning policy
      - Bounded historical snapshots prioritized by ``(1 - win_rate)^2`` with monotonic
        ``snap_id`` tracking and recent + best-``eval_wr`` pinning.
    """

    def __init__(
        self,
        max_snapshots: int = 12,
        recent_pinned: int = 4,
        best_pinned: int = 2,
        seed: int = 42,
        side_split: bool = False,
    ) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.recent_pinned = max(0, int(recent_pinned))
        self.best_pinned = max(0, int(best_pinned))
        self.side_split = bool(side_split)
        self.rng = np.random.default_rng(seed)
        self.snapshots: list[dict[str, Any]] = []
        self.win_ema: list[float] = []
        self.win_ema_blue: list[float] = []
        self.win_ema_red: list[float] = []
        self.total_added: int = 0
        self._next_id: int = 0

    def _effective_wr_at(self, idx: int) -> float:
        if self.side_split:
            return min(self.win_ema_blue[idx], self.win_ema_red[idx])
        return self.win_ema[idx]

    def add_snapshot(
        self,
        agent: TactiSwarmAgent | dict[str, torch.Tensor],
        step: int,
        eval_wr: float | None = None,
        *,
        pinned: bool = False,
        tag: str | None = None,
    ) -> int:
        if isinstance(agent, dict):
            state_cpu = {k: v.detach().cpu().clone() for k, v in agent.items()}
        else:
            state_cpu = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
        snap_id = self._next_id
        self._next_id += 1
        is_pinned = bool(pinned)
        entry = {
            "id": snap_id,
            "step": int(step),
            "eval_wr": float(eval_wr) if eval_wr is not None else 0.0,
            "pinned": is_pinned,
            "tag": str(tag) if tag is not None else f"self@{int(step)}",
            "state_dict": state_cpu,
        }
        self.total_added += 1
        if is_pinned:
            self.snapshots.append(entry)
            self.win_ema.append(0.5)
            self.win_ema_blue.append(0.5)
            self.win_ema_red.append(0.5)
            return snap_id

        unpinned_idxs = [i for i, e in enumerate(self.snapshots) if not e.get("pinned", False)]
        if len(unpinned_idxs) < self.max_snapshots:
            self.snapshots.append(entry)
            self.win_ema.append(0.5)
            self.win_ema_blue.append(0.5)
            self.win_ema_red.append(0.5)
            return snap_id

        n_unpinned = len(unpinned_idxs)
        # Pin the `recent_pinned` newest unpinned entries (highest monotonic `id`) AND top
        # `best_pinned` highest `eval_wr` unpinned entries, always leaving at least 1 evictable slot when n_unpinned > 1.
        max_pin = max(0, n_unpinned - 1)
        recent_k = min(self.recent_pinned, max_pin)
        by_recent = sorted(unpinned_idxs, key=lambda i: self.snapshots[i]["id"], reverse=True)
        pinned_rolling: set[int] = set(by_recent[:recent_k])

        by_best = sorted(
            unpinned_idxs,
            key=lambda i: (self.snapshots[i]["eval_wr"], self.snapshots[i]["id"]),
            reverse=True,
        )
        best_added = 0
        for idx in by_best:
            if best_added >= self.best_pinned or len(pinned_rolling) >= max_pin:
                break
            pinned_rolling.add(idx)
            best_added += 1

        candidates = [i for i in unpinned_idxs if i not in pinned_rolling] or list(unpinned_idxs)
        # Evict the already-solved unpinned snapshot with the HIGHEST effective learner win_ema (tie-break oldest id).
        evict_idx = max(candidates, key=lambda i: (self._effective_wr_at(i), -self.snapshots[i]["id"]))
        self.snapshots[evict_idx] = entry
        self.win_ema[evict_idx] = 0.5
        self.win_ema_blue[evict_idx] = 0.5
        self.win_ema_red[evict_idx] = 0.5
        return snap_id

    @property
    def pinned_count(self) -> int:
        return sum(1 for e in self.snapshots if e.get("pinned", False))

    def pinned_wr_summary(self) -> dict[str, float]:
        return {
            str(e["tag"]): round(float(self._effective_wr_at(i)), 4)
            for i, e in enumerate(self.snapshots)
            if e.get("pinned", False)
        }

    def update_win_rate_by_id(
        self,
        snap_id: int,
        outcome_0_or_1: float,
        alpha: float = 0.1,
        *,
        learner_team: int | None = None,
    ) -> bool:
        """Update win_ema (and optional side-split EMA) for exact ``snap_id`` (returns False if evicted)."""
        for i, entry in enumerate(self.snapshots):
            if entry["id"] == snap_id:
                val = float(outcome_0_or_1)
                self.win_ema[i] = (1.0 - alpha) * self.win_ema[i] + alpha * val
                if learner_team == 0:
                    self.win_ema_blue[i] = (1.0 - alpha) * self.win_ema_blue[i] + alpha * val
                elif learner_team == 1:
                    self.win_ema_red[i] = (1.0 - alpha) * self.win_ema_red[i] + alpha * val
                return True
        return False

    def update_win_rate(
        self,
        snap_id_or_idx: int,
        learner_win_rate: float,
        alpha: float = 0.2,
    ) -> None:
        """Update win_ema by ``snap_id`` (preferred) or backward-compatible list index."""
        if self.update_win_rate_by_id(snap_id_or_idx, learner_win_rate, alpha=alpha):
            return
        if 0 <= snap_id_or_idx < len(self.win_ema):
            self.win_ema[snap_id_or_idx] = (
                (1.0 - alpha) * self.win_ema[snap_id_or_idx] + alpha * float(learner_win_rate)
            )

    def sample_snapshot(
        self,
        *,
        exclude_snap_id: int | None = None,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        """Sample ``(snap_id, state_dict)`` prioritized by ``(1 - wr_eff)^2``."""
        if not self.snapshots:
            raise RuntimeError("Cannot sample from empty PFSPOpponentPool")
        if exclude_snap_id is not None:
            eligible = [i for i, e in enumerate(self.snapshots) if int(e["id"]) != int(exclude_snap_id)]
            if not eligible:
                eligible = list(range(len(self.snapshots)))
        else:
            eligible = list(range(len(self.snapshots)))
        wr = np.asarray(
            [self._effective_wr_at(i) for i in eligible],
            dtype=np.float64,
        )
        weights = np.square(np.clip(1.0 - wr, 0.05, 1.0))
        probs = weights / weights.sum()
        pos = int(self.rng.choice(len(eligible), p=probs))
        entry = self.snapshots[eligible[pos]]
        return int(entry["id"]), entry["state_dict"]

    def sample_opponent_kind(self, mode: str) -> tuple[str, int]:
        """Return ``(kind, idx)`` where ``kind`` in ``('scripted_mix', 'latest', 'snapshot')``."""
        if mode == "scripted_mix":
            return "scripted_mix", -1
        if mode == "self_play":
            return "latest", -1
        # Blended PFSP: 35% scripted_mix, 35% latest self, 30% PFSP historical pool.
        r = float(self.rng.random())
        if not self.snapshots:
            return ("scripted_mix", -1) if r < 0.50 else ("latest", -1)
        if r < 0.35:
            return "scripted_mix", -1
        if r < 0.70:
            return "latest", -1

        # Prioritize tougher historical checkpoints: weight ~ (1 - wr_eff)^2
        wr = np.asarray(
            [self._effective_wr_at(i) for i in range(len(self.snapshots))],
            dtype=np.float64,
        )
        weights = np.square(np.clip(1.0 - wr, 0.05, 1.0))
        probs = weights / weights.sum()
        idx = int(self.rng.choice(len(self.snapshots), p=probs))
        return "snapshot", idx


_PFSP_CFG_MISSING = object()


def _parse_pfsp_seed_checkpoints(raw: list[str] | str | None) -> list[Path]:
    """Parse space/comma-separated PFSP seed checkpoint paths, resolving and deduplicating in order."""
    if not raw:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[Path] = []
    seen: set[Path] = set()
    for item in items:
        for part in str(item).split(","):
            s = part.strip()
            if not s:
                continue
            p = Path(s).expanduser().resolve()
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _widen_pfsp_seed_obs_and_stance(seed_agent: TactiSwarmAgent, learner_agent: TactiSwarmAgent) -> TactiSwarmAgent:
    """Widen an older league seed's observation dims / ``num_stance_acts`` / ``use_callout_head`` to the learner's.

    Uses the same function-preserving ``upgrade_agent_checkpoint`` surgery as the learner, so an older
    56/62-self_obs, 28-nav, 16-token, 7-stance, no-callout seed plays identically plus any low-prior appended head rows.
    Any other config difference is left for ``_validate_pfsp_seed_agent`` to reject.
    """
    target: dict[str, Any] = {}
    for key in ("self_obs_dim", "token_dim", "num_stance_acts"):
        sv = int(getattr(seed_agent, key))
        lv = int(getattr(learner_agent, key))
        if sv < lv:
            target[key] = lv
    if bool(getattr(seed_agent, "use_nav_obs", False)) == bool(getattr(learner_agent, "use_nav_obs", False)):
        sv_nav = int(getattr(seed_agent, "nav_obs_dim"))
        lv_nav = int(getattr(learner_agent, "nav_obs_dim"))
        if sv_nav < lv_nav:
            target["nav_obs_dim"] = lv_nav
    if not bool(getattr(seed_agent, "use_callout_head", False)) and bool(
        getattr(learner_agent, "use_callout_head", False)
    ):
        target["use_callout_head"] = True
        target["num_callout_acts"] = int(getattr(learner_agent, "num_callout_acts", 20))
    if not target:
        return seed_agent
    widened = upgrade_agent_checkpoint(seed_agent, target, device="cpu")
    print(f"[PFSP] widened league seed {sorted(target)} -> {target}")
    return widened


def _validate_pfsp_seed_agent(
    seed_agent: TactiSwarmAgent,
    learner_agent: TactiSwarmAgent,
    *,
    ckpt_path: Path,
) -> dict[str, torch.Tensor]:
    """Validate strict architecture, state_dict key/shape, and weight finiteness for a PFSP league seed."""
    seed_cfg = seed_agent.config_dict()
    learner_cfg = learner_agent.config_dict()
    all_keys = sorted(set(seed_cfg.keys()) | set(learner_cfg.keys()))
    mismatches: list[str] = []
    for k in all_keys:
        if k == "comms_trained":
            # Provenance flag only (used by eval_v2 to choose bit 26); no architecture/forward effect.
            continue
        sv = seed_cfg.get(k, _PFSP_CFG_MISSING)
        lv = learner_cfg.get(k, _PFSP_CFG_MISSING)
        if sv != lv or (isinstance(sv, bool) != isinstance(lv, bool)):
            mismatches.append(f"{k}(seed={sv!r} vs learner={lv!r})")
    if mismatches:
        strip_note = ""
        if any(m.startswith("strip_jepa_dyn(") for m in mismatches):
            strip_note = " Pass a full best.pt or latest.pt checkpoint, not a stripped deployed.pt."
        raise ValueError(
            f"PFSP seed checkpoint {ckpt_path} config_dict mismatch on keys [{', '.join(mismatches)}].{strip_note}"
        )

    seed_sd = seed_agent.state_dict()
    learner_sd = learner_agent.state_dict()
    if set(seed_sd.keys()) != set(learner_sd.keys()):
        missing = sorted(set(learner_sd.keys()) - set(seed_sd.keys()))
        extra = sorted(set(seed_sd.keys()) - set(learner_sd.keys()))
        raise ValueError(
            f"PFSP seed checkpoint {ckpt_path} state_dict key mismatch "
            f"(missing={missing[:5]}, unexpected={extra[:5]})"
        )
    shape_mismatches = [
        f"{k}({tuple(seed_sd[k].shape)} vs {tuple(learner_sd[k].shape)})"
        for k in learner_sd.keys()
        if tuple(seed_sd[k].shape) != tuple(learner_sd[k].shape)
    ]
    if shape_mismatches:
        raise ValueError(
            f"PFSP seed checkpoint {ckpt_path} tensor shape mismatch on [{', '.join(shape_mismatches[:5])}]"
        )

    for k, v in seed_sd.items():
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"PFSP seed checkpoint {ckpt_path} contains non-finite weights in {k!r}")

    return {k: v.detach().cpu().to(dtype=learner_sd[k].dtype).clone() for k, v in seed_sd.items()}


@torch.no_grad()
def update_ema_weights(ema_model: nn.Module, online_model: nn.Module, decay: float) -> None:
    """In-place exponential moving average update for EMAgnet anchor."""
    for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
        p_ema.mul_(decay).add_(p_on, alpha=1.0 - decay)


def _act_scripted_mix_split(
    bots: list[Any],
    obs: BatchObs,
    env_indices: np.ndarray,
    team: int,
    team_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run 3 scripted bot archetypes evenly sliced across ``env_indices`` (zero-copy when contiguous)."""
    n_sub = len(env_indices)
    move = np.zeros((n_sub, team_size), dtype=np.uint8)
    aim = np.full((n_sub, team_size), 3, dtype=np.uint8)
    act = np.zeros((n_sub, team_size), dtype=np.uint8)
    if n_sub == 0:
        return move, aim, act

    base_idx: int | None = None
    if n_sub == 1 or (
        int(env_indices[-1]) - int(env_indices[0]) == n_sub - 1
        and bool(np.all(np.diff(env_indices) == 1))
    ):
        base_idx = int(env_indices[0])

    n_bots = len(bots)
    for b_i, bot in enumerate(bots):
        lo = (b_i * n_sub) // n_bots
        hi = ((b_i + 1) * n_sub) // n_bots
        if hi <= lo:
            continue
        sl: Any = slice(base_idx + lo, base_idx + hi) if base_idx is not None else env_indices[lo:hi]
        sub_obs = BatchObs(
            self_obs=obs.self_obs[sl],
            ray_obs=obs.ray_obs[sl],
            tokens=obs.tokens[sl],
            token_mask=obs.token_mask[sl],
            rule_card=obs.rule_card[sl],
            global_state=obs.global_state[sl],
        )
        bm, ba, bs = bot.act_batch(sub_obs, team=team, team_size=team_size)
        move[lo:hi] = bm
        aim[lo:hi] = ba
        act[lo:hi] = bs
    return move, aim, act


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------


def _async_eval_worker_loop(
    req_q: Any,
    res_q: Any,
    agent_cfg: dict[str, Any],
    preset_id: int,
    num_episodes: int,
    seed: int,
    num_threads: int,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    max_ticks: int | None = None,
    rule_flags_clear: int = 0,
) -> None:
    """Persistent CPU subprocess running single-pass mixed-side evals with zero GPU/GIL contention."""
    n_t = max(1, int(num_threads))
    os.environ["OMP_NUM_THREADS"] = str(n_t)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(n_t)
    ts_set_num_threads(n_t)
    cpu_dev = torch.device("cpu")
    eval_agent = TactiSwarmAgent(**agent_cfg).to(cpu_dev).eval()
    eval_agent.env_dynamic_movement = bool(
        int(rule_flags_or) & int(RULE_DYNAMIC_MOVEMENT) & ~int(rule_flags_clear)
    )
    while True:
        item = req_q.get()
        if item is None:
            break
        eval_update, eval_step, eval_frac, state_dict_np = item
        t0 = time.perf_counter()
        state_dict = {k: torch.from_numpy(v) for k, v in state_dict_np.items()}
        eval_agent.load_state_dict(state_dict, strict=True)
        eval_agent.eval()
        eval_res = run_eval_suite(
            eval_agent,
            preset_id=preset_id,
            device=cpu_dev,
            num_episodes=num_episodes,
            seed=seed,
            use_amp=False,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            max_ticks=max_ticks,
        )
        worker_s = max(0.0, time.perf_counter() - t0)
        res_q.put((int(eval_update), int(eval_step), float(eval_frac), eval_res, float(worker_s)))


class _AsyncEvalWorker:
    """Non-blocking background CPU subprocess evaluator for zero-stall periodic evals."""

    def __init__(
        self,
        agent_cfg: dict[str, Any],
        preset_id: int,
        num_episodes: int,
        seed: int,
        num_threads: int = 4,
        map_pool: str = "classic",
        map_id: int | None = None,
        rule_flags_or: int = 0,
        max_ticks: int | None = None,
        rule_flags_clear: int = 0,
    ) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._req_q = ctx.Queue(maxsize=2)
        self._res_q = ctx.Queue(maxsize=2)
        self._proc = ctx.Process(
            target=_async_eval_worker_loop,
            args=(
                self._req_q,
                self._res_q,
                dict(agent_cfg),
                int(preset_id),
                int(num_episodes),
                int(seed),
                int(num_threads),
                str(map_pool),
                map_id,
                int(rule_flags_or),
                max_ticks,
                int(rule_flags_clear),
            ),
            daemon=True,
        )
        self._proc.start()
        self._pending: tuple[int, int, float, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None

    @property
    def is_busy(self) -> bool:
        return self._pending is not None

    def submit(
        self,
        eval_update: int,
        eval_step: int,
        eval_frac: float,
        agent_sd_cpu: dict[str, torch.Tensor],
        critic_sd_cpu: dict[str, torch.Tensor],
    ) -> bool:
        if self._pending is not None:
            return False
        self._pending = (int(eval_update), int(eval_step), float(eval_frac), agent_sd_cpu, critic_sd_cpu)
        # Send plain NumPy arrays (not torch.Tensor) so PyTorch's fd-sharing IPC socket thread is never spawned.
        state_dict_np = {k: v.detach().cpu().numpy() for k, v in agent_sd_cpu.items()}
        self._req_q.put((int(eval_update), int(eval_step), float(eval_frac), state_dict_np))
        return True

    def poll(
        self,
        block: bool = False,
        timeout: float = 300.0,
    ) -> tuple[int, int, float, dict[str, float], float, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None:
        if self._pending is None:
            return None
        try:
            if block:
                eval_update, eval_step, eval_frac, eval_res, worker_s = self._res_q.get(timeout=timeout)
            else:
                eval_update, eval_step, eval_frac, eval_res, worker_s = self._res_q.get_nowait()
        except queue.Empty:
            return None
        _, _, _, agent_sd_cpu, critic_sd_cpu = self._pending
        self._pending = None
        return eval_update, eval_step, eval_frac, eval_res, worker_s, agent_sd_cpu, critic_sd_cpu

    def close(self) -> None:
        try:
            if self._proc.is_alive():
                try:
                    self._req_q.put_nowait(None)
                except Exception:
                    pass
                self._proc.join(timeout=5.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=2.0)
        finally:
            self._pending = None
            for q in (self._req_q, self._res_q):
                try:
                    while True:
                        q.get_nowait()
                except Exception:
                    pass
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass


def _save_checkpoint_from_state_dicts(
    path: str | Path,
    agent_cfg: dict[str, Any],
    agent_sd_cpu: dict[str, torch.Tensor],
    critic_cfg: dict[str, Any] | None,
    critic_sd_cpu: dict[str, torch.Tensor] | None,
    config: dict[str, Any] | None,
    step: int,
    meta: dict[str, Any] | None,
) -> None:
    """Atomically write a checkpoint matching ``save_checkpoint`` from CPU state dicts."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "agent_config": dict(agent_cfg),
        "agent_state_dict": agent_sd_cpu,
        "critic_config": dict(critic_cfg) if critic_cfg is not None else None,
        "critic_state_dict": critic_sd_cpu,
        "train_config": config or {},
        "step": int(step),
        "meta": meta or {},
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


class _CompiledEvalRunner:
    """CUDA-graph compiled fixed-shape mixed-side eval runner reused across periodic evals."""

    def __init__(
        self,
        agent: TactiSwarmAgent,
        n_eval_envs: int,
        team_size: int,
        device: torch.device,
        use_amp: bool,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        self.agent = agent
        self.n_eval_envs = int(n_eval_envs)
        self.team_size = int(team_size)
        self.n_streams = self.n_eval_envs * self.team_size
        self.device = device
        self.use_vq_radio = bool(agent.use_vq_radio and agent.vq_radio is not None)
        self.use_nav_obs = bool(getattr(agent, "use_nav_obs", False))
        self.use_macro_mingru = bool(getattr(agent, "use_macro_mingru", False))
        self.use_macro_manager = bool(getattr(agent, "use_macro_manager", False))
        self.use_macro_radio = bool(
            getattr(agent, "use_macro_radio", False) and getattr(agent, "macro_radio", None) is not None
        )
        self.use_slam_obs = bool(getattr(agent, "use_slam_obs", False))
        self.use_spatial_mem = bool(getattr(agent, "use_spatial_mem", False))
        self.need_env_dims = bool(self.use_slam_obs or self.use_spatial_mem)
        self.need_rc_phys = bool(self.use_vq_radio or self.use_macro_radio)
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        self.amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

        n_envs = self.n_eval_envs
        ts = self.team_size
        n_streams = self.n_streams
        half_eval = n_envs // 2
        teams_2d = torch.cat(
            [
                torch.zeros((half_eval, ts), dtype=torch.long, device=device),
                torch.ones((n_envs - half_eval, ts), dtype=torch.long, device=device),
            ],
            dim=0,
        )

        # Pinned 1-tick staging & GPU buffers
        self.pin_self = torch.empty((n_streams, SELF_OBS_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_ray = torch.empty((n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_tok = torch.empty((n_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_tmask = torch.empty((n_streams, MAX_TOKENS), dtype=torch.uint8, pin_memory=True)
        self.pin_rc_env = torch.empty((n_envs, RULE_CARD_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_rc_phys = torch.empty((n_envs, RULE_CARD_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_acts = torch.empty((n_envs, ts, 3), dtype=torch.uint8, pin_memory=True)

        self.pin_self_np = self.pin_self.numpy()
        self.pin_ray_np = self.pin_ray.numpy()
        self.pin_tok_np = self.pin_tok.numpy()
        self.pin_tmask_np = self.pin_tmask.numpy()
        self.pin_rc_env_np = self.pin_rc_env.numpy()
        self.pin_rc_phys_np = self.pin_rc_phys.numpy()
        self.pin_acts_np = self.pin_acts.numpy()

        self.gpu_self = torch.zeros((n_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
        self.gpu_ray = torch.zeros((n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=device)
        self.gpu_tok = torch.zeros((n_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, device=device)
        self.gpu_tmask = torch.zeros((n_streams, MAX_TOKENS), dtype=torch.uint8, device=device)
        self.gpu_rc_env = torch.zeros((n_envs, RULE_CARD_DIM), dtype=torch.float32, device=device)
        self.gpu_rc_phys = torch.zeros((n_envs, RULE_CARD_DIM), dtype=torch.float32, device=device)
        if self.use_nav_obs:
            self.pin_nav: torch.Tensor | None = torch.empty(
                (n_streams, NAV_OBS_DIM), dtype=torch.float32, pin_memory=True
            )
            self.pin_nav_np: np.ndarray | None = self.pin_nav.numpy()
            self.gpu_nav: torch.Tensor | None = torch.zeros(
                (n_streams, NAV_OBS_DIM), dtype=torch.float32, device=device
            )
        else:
            self.pin_nav = None
            self.pin_nav_np = None
            self.gpu_nav = None
        if self.use_slam_obs:
            self.pin_slam: torch.Tensor | None = torch.empty(
                (n_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS), dtype=torch.uint8, pin_memory=True
            )
            self.pin_slam_np: np.ndarray | None = self.pin_slam.numpy()
            self.gpu_slam: torch.Tensor | None = torch.zeros(
                (n_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS), dtype=torch.uint8, device=device
            )
        else:
            self.pin_slam = None
            self.pin_slam_np = None
            self.gpu_slam = None
        if self.need_env_dims:
            self.pin_env_dims: torch.Tensor | None = torch.full(
                (n_envs,), float(OBS_POS_SCALE), dtype=torch.float32, pin_memory=True
            )
            self.pin_env_dims_np: np.ndarray | None = self.pin_env_dims.numpy()
            self.gpu_env_dims: torch.Tensor | None = torch.full(
                (n_envs,), float(OBS_POS_SCALE), dtype=torch.float32, device=device
            )
        else:
            self.pin_env_dims = None
            self.pin_env_dims_np = None
            self.gpu_env_dims = None
        self._env_dims_dirty = True

        st0 = agent.init_state(n_streams, device=device)
        self.state_bufs = (st0, _clone_agent_state(st0))
        if self.use_vq_radio:
            b0 = RadioChannel.init_state(n_envs, ts, device=device)
            self.bus_bufs: tuple[RadioBusState, RadioBusState] | None = (b0, _clone_radio_bus(b0))
        else:
            self.bus_bufs = None
        if self.use_macro_radio:
            mb0 = MacroRadioChannel.init_state(n_envs, ts, device=device)
            self.mbus_bufs: tuple[MacroRadioBusState, MacroRadioBusState] | None = (
                mb0,
                _clone_macro_radio_bus(mb0),
            )
        else:
            self.mbus_bufs = None
        self.parity = 0

        amp_ctx = self.amp_ctx
        use_nav_obs_static = self.use_nav_obs
        use_vq_radio_static = self.use_vq_radio
        use_macro_mingru_static = self.use_macro_mingru
        use_macro_manager_static = self.use_macro_manager
        use_macro_radio_static = self.use_macro_radio
        use_slam_obs_static = self.use_slam_obs
        use_spatial_mem_static = self.use_spatial_mem
        need_env_dims_static = self.need_env_dims

        def _step_unified(
            so_t: torch.Tensor,
            ro_t: torch.Tensor,
            tk_t: torch.Tensor,
            tm_t: torch.Tensor,
            rc_env_t: torch.Tensor,
            rc_phys_t: torch.Tensor | None,
            h_phys: torch.Tensor,
            h_social: torch.Tensor,
            prev_h: torch.Tensor,
            prev_act: torch.Tensor,
            has_prev: torch.Tensor,
            nav_t: torch.Tensor | None,
            slam_u8_t: torch.Tensor | None,
            r_prev_emb: torch.Tensor | None,
            r_prev_id: torch.Tensor | None,
            r_prev_xy: torch.Tensor | None,
            r_prev_alive: torch.Tensor | None,
            r_prev_team: torch.Tensor | None,
            r_has_prev: torch.Tensor | None,
            h_macro: torch.Tensor | None,
            macro_option: torch.Tensor | None,
            macro_timer: torch.Tensor | None,
            macro_prev_armed: torch.Tensor | None,
            macro_prev_alive: torch.Tensor | None,
            mr_latched_emb: torch.Tensor | None,
            mr_latched_code: torch.Tensor | None,
            mr_latched_xy: torch.Tensor | None,
            mr_latched_alive: torch.Tensor | None,
            mr_latched_team: torch.Tensor | None,
            mr_timer: torch.Tensor | None,
            mr_has_prev: torch.Tensor | None,
            h_spatial_mem: torch.Tensor | None,
            env_dims_env_t: torch.Tensor | None,
        ) -> tuple[torch.Tensor, ...]:
            rc_t = rc_env_t.unsqueeze(1).expand(n_envs, ts, RULE_CARD_DIM).reshape(n_streams, RULE_CARD_DIM)
            st = AgentState(
                h_phys=h_phys,
                h_social=h_social,
                prev_h=prev_h,
                prev_act=prev_act,
                has_prev=has_prev,
                h_macro=h_macro if use_macro_mingru_static else None,
                macro_option=macro_option if use_macro_manager_static else None,
                macro_timer=macro_timer if use_macro_manager_static else None,
                macro_prev_armed=macro_prev_armed if use_macro_manager_static else None,
                macro_prev_alive=macro_prev_alive if use_macro_manager_static else None,
                h_spatial_mem=h_spatial_mem if use_spatial_mem_static else None,
            )
            so_3d = so_t.view(n_envs, ts, SELF_OBS_DIM)
            rx_xy = so_3d[..., :2] * float(OBS_POS_SCALE)
            rx_alive = so_3d[..., 8] > 0.5
            r_mask: torch.Tensor | None = None
            bus: RadioBusState | None = None
            if use_vq_radio_static:
                assert (
                    r_prev_emb is not None
                    and r_prev_id is not None
                    and r_prev_xy is not None
                    and r_prev_alive is not None
                    and r_prev_team is not None
                    and r_has_prev is not None
                )
                bus = RadioBusState(
                    prev_emb=r_prev_emb,
                    prev_id=r_prev_id,
                    prev_xy=r_prev_xy,
                    prev_alive=r_prev_alive,
                    prev_team=r_prev_team,
                    has_prev=r_has_prev,
                )
                r_mask = RadioChannel.compute_mask(rx_xy, rx_alive, teams_2d, bus, rule_card=rc_phys_t)
            mr_mask: torch.Tensor | None = None
            mbus: MacroRadioBusState | None = None
            if use_macro_radio_static:
                assert (
                    mr_latched_emb is not None
                    and mr_latched_code is not None
                    and mr_latched_xy is not None
                    and mr_latched_alive is not None
                    and mr_latched_team is not None
                    and mr_timer is not None
                    and mr_has_prev is not None
                )
                mbus = MacroRadioBusState(
                    latched_emb=mr_latched_emb,
                    latched_code=mr_latched_code,
                    latched_xy=mr_latched_xy,
                    latched_alive=mr_latched_alive,
                    latched_team=mr_latched_team,
                    timer=mr_timer,
                    has_prev=mr_has_prev,
                )
                mr_mask = MacroRadioChannel.compute_mask(rx_xy, rx_alive, teams_2d, mbus, rule_card=rc_phys_t)
            slam_f = (
                slam_u8_t.to(torch.float32) * (1.0 / 255.0)
                if (use_slam_obs_static and slam_u8_t is not None)
                else None
            )
            env_dims_s = (
                env_dims_env_t.unsqueeze(1).expand(n_envs, ts).reshape(n_streams)
                if (need_env_dims_static and env_dims_env_t is not None)
                else None
            )
            with amp_ctx:
                out = agent.act(
                    so_t,
                    ro_t,
                    tk_t,
                    tm_t,
                    rc_t,
                    state=st,
                    deterministic=False,
                    return_beliefs=False,
                    radio_prev_emb=bus.prev_emb if bus is not None else None,
                    radio_mask=r_mask,
                    nav_obs=nav_t if use_nav_obs_static else None,
                    macro_radio_prev_emb=mbus.latched_emb if mbus is not None else None,
                    macro_radio_prev_code=mbus.latched_code if mbus is not None else None,
                    macro_radio_mask=mr_mask,
                    team_size=ts,
                    slam_obs=slam_f,
                    env_dims=env_dims_s,
                )
                adv_bus = (
                    RadioChannel.advance_state(
                        bus,
                        out["radio_z_q"].float().view(n_envs, ts, -1),
                        out["radio_code_ids"].view(n_envs, ts),
                        rx_xy,
                        rx_alive,
                        teams_2d,
                    )
                    if (use_vq_radio_static and bus is not None)
                    else None
                )
                adv_mbus = (
                    MacroRadioChannel.advance_state(
                        mbus,
                        out["macro_radio_z_q"].float().view(n_envs, ts, -1),
                        out["macro_radio_code_ids"].view(n_envs, ts),
                        rx_xy,
                        rx_alive,
                        teams_2d,
                        interval=MACRO_RADIO_INTERVAL,
                    )
                    if (use_macro_radio_static and mbus is not None)
                    else None
                )
            ns = out["state"]
            acts = (
                torch.stack([out["sim_move_dir"], out["aim_delta"], out["stance_act"]], dim=-1)
                .to(torch.uint8)
                .view(n_envs, ts, 3)
            )
            res: list[torch.Tensor] = [
                acts,
                ns.h_phys.float(),
                ns.h_social.float(),
                ns.prev_h.float(),
                ns.prev_act.float(),
                ns.has_prev,
            ]
            if use_vq_radio_static and adv_bus is not None:
                res.extend(
                    [
                        adv_bus.prev_emb.float(),
                        adv_bus.prev_id,
                        adv_bus.prev_xy.float(),
                        adv_bus.prev_alive,
                        adv_bus.prev_team,
                        adv_bus.has_prev,
                    ]
                )
            if use_macro_mingru_static:
                assert ns.h_macro is not None
                res.append(ns.h_macro.float())
            if use_macro_manager_static:
                assert (
                    ns.macro_option is not None
                    and ns.macro_timer is not None
                    and ns.macro_prev_armed is not None
                    and ns.macro_prev_alive is not None
                )
                res.extend([ns.macro_option, ns.macro_timer, ns.macro_prev_armed, ns.macro_prev_alive])
            if use_macro_radio_static and adv_mbus is not None:
                res.extend(
                    [
                        adv_mbus.latched_emb.float(),
                        adv_mbus.latched_code,
                        adv_mbus.latched_xy.float(),
                        adv_mbus.latched_alive,
                        adv_mbus.latched_team,
                        adv_mbus.timer,
                        adv_mbus.has_prev,
                    ]
                )
            if use_spatial_mem_static:
                assert ns.h_spatial_mem is not None
                res.append(ns.h_spatial_mem.float())
            return tuple(res)

        self._step_fn = torch.compile(_step_unified, mode=compile_mode)

    def reset(self) -> None:
        self.parity = 0
        self._env_dims_dirty = True
        for st in self.state_bufs:
            for f in dataclass_fields(st):
                v = getattr(st, f.name)
                if v is not None:
                    v.zero_()
        if self.bus_bufs is not None:
            for b in self.bus_bufs:
                b.prev_emb.zero_()
                b.prev_id.zero_()
                b.prev_xy.zero_()
                b.prev_alive.zero_()
                b.prev_team.zero_()
                b.has_prev.zero_()
        if self.mbus_bufs is not None:
            for mb in self.mbus_bufs:
                mb.latched_emb.zero_()
                mb.latched_code.zero_()
                mb.latched_xy.zero_()
                mb.latched_alive.zero_()
                mb.latched_team.zero_()
                mb.timer.zero_()
                mb.has_prev.zero_()

    def reset_envs(self, reset_mask: np.ndarray) -> None:
        if not np.any(reset_mask):
            return
        self._env_dims_dirty = True
        st = self.state_bufs[self.parity]
        done_streams = torch.from_numpy(np.repeat(reset_mask, self.team_size)).to(self.device)
        _copy_agent_state_(st, st.reset_where(done_streams))
        if self.bus_bufs is not None:
            b = self.bus_bufs[self.parity]
            done_envs = torch.from_numpy(reset_mask).to(self.device)
            _copy_radio_bus_(b, b.reset_where(done_envs))
        if self.mbus_bufs is not None:
            mb = self.mbus_bufs[self.parity]
            done_envs = torch.from_numpy(reset_mask).to(self.device)
            _copy_macro_radio_bus_(mb, mb.reset_where(done_envs))

    @torch.no_grad()
    def act_all(self, obs: BatchObs) -> np.ndarray:
        half_eval = self.n_eval_envs // 2
        ts = self.team_size
        n_act = 2 * ts
        n_b = half_eval * ts
        n_r = self.n_streams - n_b
        np.copyto(self.pin_self_np[:n_b], obs.self_obs[:half_eval, :ts].reshape(n_b, SELF_OBS_DIM))
        np.copyto(self.pin_ray_np[:n_b], obs.ray_obs[:half_eval, :ts].reshape(n_b, NUM_RAYS, RAY_FEAT_DIM))
        np.copyto(self.pin_tok_np[:n_b], obs.tokens[:half_eval, :ts].reshape(n_b, MAX_TOKENS, TOKEN_DIM))
        np.copyto(self.pin_tmask_np[:n_b], obs.token_mask[:half_eval, :ts].reshape(n_b, MAX_TOKENS))
        if n_r > 0:
            np.copyto(self.pin_self_np[n_b:], obs.self_obs[half_eval:, ts:n_act].reshape(n_r, SELF_OBS_DIM))
            np.copyto(self.pin_ray_np[n_b:], obs.ray_obs[half_eval:, ts:n_act].reshape(n_r, NUM_RAYS, RAY_FEAT_DIM))
            np.copyto(self.pin_tok_np[n_b:], obs.tokens[half_eval:, ts:n_act].reshape(n_r, MAX_TOKENS, TOKEN_DIM))
            np.copyto(self.pin_tmask_np[n_b:], obs.token_mask[half_eval:, ts:n_act].reshape(n_r, MAX_TOKENS))
        np.copyto(self.pin_rc_env_np, obs.rule_card)
        if self.use_nav_obs and self.pin_nav_np is not None and self.pin_nav is not None and self.gpu_nav is not None and obs.nav_obs is not None:
            np.copyto(self.pin_nav_np[:n_b], obs.nav_obs[:half_eval, :ts].reshape(n_b, NAV_OBS_DIM))
            if n_r > 0:
                np.copyto(self.pin_nav_np[n_b:], obs.nav_obs[half_eval:, ts:n_act].reshape(n_r, NAV_OBS_DIM))
            self.gpu_nav.copy_(self.pin_nav, non_blocking=True)
        if self.use_slam_obs and self.pin_slam_np is not None and self.pin_slam is not None and self.gpu_slam is not None and obs.slam_obs is not None:
            np.copyto(
                self.pin_slam_np[:n_b],
                np.rint(np.clip(obs.slam_obs[:half_eval, :ts], 0.0, 1.0) * 255.0)
                .astype(np.uint8)
                .reshape(n_b, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
            )
            if n_r > 0:
                np.copyto(
                    self.pin_slam_np[n_b:],
                    np.rint(np.clip(obs.slam_obs[half_eval:, ts:n_act], 0.0, 1.0) * 255.0)
                    .astype(np.uint8)
                    .reshape(n_r, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                )
            self.gpu_slam.copy_(self.pin_slam, non_blocking=True)
        if (
            self.need_env_dims
            and self._env_dims_dirty
            and self.pin_env_dims_np is not None
            and self.pin_env_dims is not None
            and self.gpu_env_dims is not None
            and obs.env_dims is not None
        ):
            np.copyto(self.pin_env_dims_np, np.asarray(obs.env_dims, dtype=np.float32))
            self.gpu_env_dims.copy_(self.pin_env_dims, non_blocking=True)
            self._env_dims_dirty = False
        self.gpu_self.copy_(self.pin_self, non_blocking=True)
        self.gpu_ray.copy_(self.pin_ray, non_blocking=True)
        self.gpu_tok.copy_(self.pin_tok, non_blocking=True)
        self.gpu_tmask.copy_(self.pin_tmask, non_blocking=True)
        self.gpu_rc_env.copy_(self.pin_rc_env, non_blocking=True)
        if self.need_rc_phys:
            np.copyto(self.pin_rc_phys_np, obs.global_state[:, 112:128])
            self.gpu_rc_phys.copy_(self.pin_rc_phys, non_blocking=True)

        cur_st = self.state_bufs[self.parity]
        nxt_parity = 1 - self.parity
        dst_st = self.state_bufs[nxt_parity]
        cur_b = self.bus_bufs[self.parity] if self.bus_bufs is not None else None
        dst_b = self.bus_bufs[nxt_parity] if self.bus_bufs is not None else None
        cur_mb = self.mbus_bufs[self.parity] if self.mbus_bufs is not None else None
        dst_mb = self.mbus_bufs[nxt_parity] if self.mbus_bufs is not None else None

        torch.compiler.cudagraph_mark_step_begin()
        step_out = self._step_fn(
            self.gpu_self,
            self.gpu_ray,
            self.gpu_tok,
            self.gpu_tmask,
            self.gpu_rc_env,
            self.gpu_rc_phys if self.need_rc_phys else None,
            cur_st.h_phys,
            cur_st.h_social,
            cur_st.prev_h,
            cur_st.prev_act,
            cur_st.has_prev,
            self.gpu_nav,
            self.gpu_slam,
            cur_b.prev_emb if cur_b is not None else None,
            cur_b.prev_id if cur_b is not None else None,
            cur_b.prev_xy if cur_b is not None else None,
            cur_b.prev_alive if cur_b is not None else None,
            cur_b.prev_team if cur_b is not None else None,
            cur_b.has_prev if cur_b is not None else None,
            cur_st.h_macro,
            cur_st.macro_option,
            cur_st.macro_timer,
            cur_st.macro_prev_armed,
            cur_st.macro_prev_alive,
            cur_mb.latched_emb if cur_mb is not None else None,
            cur_mb.latched_code if cur_mb is not None else None,
            cur_mb.latched_xy if cur_mb is not None else None,
            cur_mb.latched_alive if cur_mb is not None else None,
            cur_mb.latched_team if cur_mb is not None else None,
            cur_mb.timer if cur_mb is not None else None,
            cur_mb.has_prev if cur_mb is not None else None,
            cur_st.h_spatial_mem,
            self.gpu_env_dims,
        )
        idx = 0
        acts_t = step_out[idx]; idx += 1
        dst_st.h_phys.copy_(step_out[idx]); idx += 1
        dst_st.h_social.copy_(step_out[idx]); idx += 1
        dst_st.prev_h.copy_(step_out[idx]); idx += 1
        dst_st.prev_act.copy_(step_out[idx]); idx += 1
        dst_st.has_prev.copy_(step_out[idx]); idx += 1
        if self.use_vq_radio and dst_b is not None:
            dst_b.prev_emb.copy_(step_out[idx]); idx += 1
            dst_b.prev_id.copy_(step_out[idx]); idx += 1
            dst_b.prev_xy.copy_(step_out[idx]); idx += 1
            dst_b.prev_alive.copy_(step_out[idx]); idx += 1
            dst_b.prev_team.copy_(step_out[idx]); idx += 1
            dst_b.has_prev.copy_(step_out[idx]); idx += 1
        if self.use_macro_mingru and dst_st.h_macro is not None:
            dst_st.h_macro.copy_(step_out[idx]); idx += 1
        if self.use_macro_manager:
            assert (
                dst_st.macro_option is not None
                and dst_st.macro_timer is not None
                and dst_st.macro_prev_armed is not None
                and dst_st.macro_prev_alive is not None
            )
            dst_st.macro_option.copy_(step_out[idx]); idx += 1
            dst_st.macro_timer.copy_(step_out[idx]); idx += 1
            dst_st.macro_prev_armed.copy_(step_out[idx]); idx += 1
            dst_st.macro_prev_alive.copy_(step_out[idx]); idx += 1
        if self.use_macro_radio and dst_mb is not None:
            dst_mb.latched_emb.copy_(step_out[idx]); idx += 1
            dst_mb.latched_code.copy_(step_out[idx]); idx += 1
            dst_mb.latched_xy.copy_(step_out[idx]); idx += 1
            dst_mb.latched_alive.copy_(step_out[idx]); idx += 1
            dst_mb.latched_team.copy_(step_out[idx]); idx += 1
            dst_mb.timer.copy_(step_out[idx]); idx += 1
            dst_mb.has_prev.copy_(step_out[idx]); idx += 1
        if self.use_spatial_mem and dst_st.h_spatial_mem is not None:
            dst_st.h_spatial_mem.copy_(step_out[idx]); idx += 1
        self.parity = nxt_parity
        self.pin_acts.copy_(acts_t, non_blocking=False)
        return self.pin_acts_np


def run_eval_suite(
    agent: TactiSwarmAgent,
    preset_id: int,
    device: torch.device,
    num_episodes: int = 24,
    seed: int = 999,
    *,
    use_amp: bool | None = None,
    _eval_runner: _CompiledEvalRunner | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    max_ticks: int | None = None,
) -> dict[str, float]:
    """Evaluate learner symmetrically (Blue & Red) vs all 3 scripted bots in ONE mixed-side vectorized pass."""
    eps_per_bot = max(2, int(num_episodes) // 6)
    envs_per_bucket = min(eps_per_bot, 16)
    n_bots = len(SCRIPTED_BOT_NAMES)
    n_buckets = 2 * n_bots  # 0..2: learner=Blue vs rush/hold/tactical; 3..5: learner=Red vs rush/hold/tactical
    n_eval_envs = n_buckets * envs_per_bucket
    amp_enabled = bool(device.type == "cuda") if use_amp is None else bool(use_amp and device.type == "cuda")

    env = _EvalVecEnvAdapter(
        n_eval_envs,
        preset_id,
        seed=seed,
        map_pool=map_pool,
        map_id=map_id,
        include_nav_obs=bool(getattr(agent, "use_nav_obs", False)),
        include_audio_obs=bool(getattr(agent, "use_audio_stem", False)),
        include_vis_obs=bool(getattr(agent, "use_pixel_stem", False)),
        include_slam_obs=bool(getattr(agent, "use_slam_obs", False)),
        rule_flags_or=rule_flags_or,
        rule_flags_clear=rule_flags_clear,
        max_ticks=max_ticks,
        # Pixel stagger (#355): only the learner reads frames, through ``SquadPolicyWrapper`` (team
        # slices in agent order, ``team_size`` passed to ``act``), which is reset with every env reset.
        vis_refresh_stride=(
            int(agent.visual_refresh_stride) if bool(getattr(agent, "use_pixel_stem", False)) else 1
        ),
    )
    try:
        obs = env.reset()
        team_size = env.team_size
        n_active = 2 * team_size

        learner_teams_np = np.concatenate(
            [
                np.zeros(n_bots * envs_per_bucket, dtype=np.int64),
                np.ones(n_bots * envs_per_bucket, dtype=np.int64),
            ]
        )

        use_compiled_runner = (
            _eval_runner is not None
            and _eval_runner.n_eval_envs == n_eval_envs
            and _eval_runner.team_size == team_size
        )
        learner: SquadPolicyWrapper | None = None
        if use_compiled_runner:
            assert _eval_runner is not None
            agent.eval()
            _eval_runner.reset()
        else:
            learner = SquadPolicyWrapper(
                agent,
                device=device,
                deterministic=False,
                use_amp=amp_enabled,
                track_radio_codes=False,
            )
            learner.reset(n_envs=n_eval_envs, team_size=team_size)

        bot_buckets: list[tuple[Any, slice, int]] = []
        for b_i, name in enumerate(SCRIPTED_BOT_NAMES):
            # Learner=Blue (team 0), scripted bot=Red (team 1)
            sl_b = slice(b_i * envs_per_bucket, (b_i + 1) * envs_per_bucket)
            bot_r = make_bot(name, seed=seed + 10 + b_i)
            bot_r.reset(n_envs=envs_per_bucket, team_size=team_size)
            bot_buckets.append((bot_r, sl_b, 1))
        for b_i, name in enumerate(SCRIPTED_BOT_NAMES):
            # Learner=Red (team 1), scripted bot=Blue (team 0)
            bucket = n_bots + b_i
            sl_r = slice(bucket * envs_per_bucket, (bucket + 1) * envs_per_bucket)
            bot_b = make_bot(name, seed=seed + 110 + b_i)
            bot_b.reset(n_envs=envs_per_bucket, team_size=team_size)
            bot_buckets.append((bot_b, sl_r, 0))

        accs = [EpisodeAccumulator() for _ in range(n_buckets)]
        bucket_started = np.full((n_buckets,), envs_per_bucket, dtype=np.int32)
        env_active = np.ones((n_eval_envs,), dtype=bool)

        blue_spread_sum = np.zeros(n_eval_envs, dtype=np.float64)
        blue_spread_cnt = np.zeros(n_eval_envs, dtype=np.int32)
        red_spread_sum = np.zeros(n_eval_envs, dtype=np.float64)
        red_spread_cnt = np.zeros(n_eval_envs, dtype=np.int32)
        ep_ticks = np.zeros(n_eval_envs, dtype=np.int32)

        move_full = np.zeros((n_eval_envs, MAX_AGENTS), dtype=np.uint8)
        aim_full = np.full((n_eval_envs, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
        act_full = np.zeros((n_eval_envs, MAX_AGENTS), dtype=np.uint8)

        total_steps = 0
        max_total_steps = max(2000 * max(1, (eps_per_bot + envs_per_bucket - 1) // envs_per_bucket) * 2, 2000)

        while env_active.any() and total_steps < max_total_steps:
            active_envs = np.flatnonzero(env_active)
            if total_steps % 4 == 0:
                so_act = obs.self_obs[active_envs, :n_active, :]
                pos = np.empty((active_envs.size, n_active, 2), dtype=np.float32)
                pos[..., 0] = so_act[..., 0] * float(OBS_POS_SCALE)
                pos[..., 1] = so_act[..., 1] * float(OBS_POS_SCALE)
                alive = (so_act[..., 8] > 0.5) | (so_act[..., 6] > 1e-4)
                b_sp, b_val = compute_team_spatial_spread(pos[:, :team_size, :], alive[:, :team_size])
                r_sp, r_val = compute_team_spatial_spread(
                    pos[:, team_size:n_active, :], alive[:, team_size:n_active]
                )
                blue_spread_sum[active_envs] += np.where(b_val, b_sp, 0.0)
                blue_spread_cnt[active_envs] += b_val.astype(np.int32)
                red_spread_sum[active_envs] += np.where(r_val, r_sp, 0.0)
                red_spread_cnt[active_envs] += r_val.astype(np.int32)

            if use_compiled_runner:
                assert _eval_runner is not None
                acts_all = _eval_runner.act_all(obs)
                half_eval = n_eval_envs // 2
                move_full[:half_eval, :team_size] = acts_all[:half_eval, :, 0]
                aim_full[:half_eval, :team_size] = acts_all[:half_eval, :, 1]
                act_full[:half_eval, :team_size] = acts_all[:half_eval, :, 2]
                move_full[half_eval:, team_size:n_active] = acts_all[half_eval:, :, 0]
                aim_full[half_eval:, team_size:n_active] = acts_all[half_eval:, :, 1]
                act_full[half_eval:, team_size:n_active] = acts_all[half_eval:, :, 2]
            else:
                assert learner is not None
                lm, la, ls = learner.act_batch(
                    obs, team=learner_teams_np, team_size=team_size, env_indices=active_envs
                )
                is_blue_act = learner_teams_np[active_envs] == 0
                if is_blue_act.any():
                    b_envs = active_envs[is_blue_act]
                    move_full[b_envs, :team_size] = lm[is_blue_act]
                    aim_full[b_envs, :team_size] = la[is_blue_act]
                    act_full[b_envs, :team_size] = ls[is_blue_act]
                if (~is_blue_act).any():
                    r_envs = active_envs[~is_blue_act]
                    move_full[r_envs, team_size:n_active] = lm[~is_blue_act]
                    aim_full[r_envs, team_size:n_active] = la[~is_blue_act]
                    act_full[r_envs, team_size:n_active] = ls[~is_blue_act]

            for bot, sl, opp_team in bot_buckets:
                active = env_active[sl]
                if not active.any():
                    continue
                o_lo, o_hi = (team_size, n_active) if opp_team == 1 else (0, team_size)
                if active.all():
                    sub_obs = BatchObs(
                        self_obs=obs.self_obs[sl],
                        ray_obs=obs.ray_obs[sl],
                        tokens=obs.tokens[sl],
                        token_mask=obs.token_mask[sl],
                        rule_card=obs.rule_card[sl],
                        global_state=obs.global_state[sl],
                    )
                    bm, ba, bs = bot.act_batch(sub_obs, team=opp_team, team_size=team_size)
                    move_full[sl, o_lo:o_hi] = bm
                    aim_full[sl, o_lo:o_hi] = ba
                    act_full[sl, o_lo:o_hi] = bs
                else:
                    active_local = np.flatnonzero(active)
                    active_global = sl.start + active_local
                    sub_obs_active = BatchObs(
                        self_obs=obs.self_obs[active_global],
                        ray_obs=obs.ray_obs[active_global],
                        tokens=obs.tokens[active_global],
                        token_mask=obs.token_mask[active_global],
                        rule_card=obs.rule_card[active_global],
                        global_state=obs.global_state[active_global],
                    )
                    bm, ba, bs = bot.act_batch(
                        sub_obs_active, team=opp_team, team_size=team_size, env_indices=active_local
                    )
                    move_full[active_global, o_lo:o_hi] = bm
                    aim_full[active_global, o_lo:o_hi] = ba
                    act_full[active_global, o_lo:o_hi] = bs

            next_obs, _rewards, dones = env.step(move_full, aim_full, act_full)
            dones_bool = np.asarray(dones, dtype=bool).reshape(n_eval_envs)
            ep_ticks[active_envs] += 1
            total_steps += 1

            newly_done = dones_bool & env_active
            if np.any(newly_done):
                reset_mask = np.zeros((n_eval_envs,), dtype=bool)
                for idx in np.flatnonzero(newly_done):
                    idx_i = int(idx)
                    b_i = idx_i // envs_per_bucket
                    if accs[b_i].num_episodes < eps_per_bot:
                        st = env.get_stats(idx_i)
                        b_mean = (
                            float(blue_spread_sum[idx_i] / blue_spread_cnt[idx_i])
                            if blue_spread_cnt[idx_i] > 0
                            else None
                        )
                        r_mean = (
                            float(red_spread_sum[idx_i] / red_spread_cnt[idx_i])
                            if red_spread_cnt[idx_i] > 0
                            else None
                        )
                        accs[b_i].add_episode(
                            st,
                            blue_spatial_spread=b_mean,
                            red_spatial_spread=r_mean,
                            episode_ticks=int(ep_ticks[idx_i]),
                        )
                    blue_spread_sum[idx_i] = 0.0
                    blue_spread_cnt[idx_i] = 0
                    red_spread_sum[idx_i] = 0.0
                    red_spread_cnt[idx_i] = 0
                    ep_ticks[idx_i] = 0

                    if bucket_started[b_i] < eps_per_bot:
                        bucket_started[b_i] += 1
                        reset_mask[idx_i] = True
                    else:
                        env_active[idx_i] = False

                if np.any(reset_mask):
                    if use_compiled_runner:
                        assert _eval_runner is not None
                        _eval_runner.reset_envs(reset_mask)
                    else:
                        assert learner is not None
                        learner.reset_envs(reset_mask)
                    for bot, sl, _ in bot_buckets:
                        if reset_mask[sl].any():
                            bot.reset_envs(reset_mask[sl])
                    next_obs = env.reset_envs(reset_mask)

            obs = next_obs

        m_blue = [accs[i].compute() for i in range(n_bots)]
        m_red = [accs[n_bots + i].compute() for i in range(n_bots)]
    finally:
        env.close()

    blue_wr = float(np.mean([m.blue_win_rate for m in m_blue]))
    red_wr = float(np.mean([m.red_win_rate for m in m_red]))
    win_rate = 0.5 * (blue_wr + red_wr)
    wr_vs_rush = 0.5 * (m_blue[0].blue_win_rate + m_red[0].red_win_rate)
    wr_vs_hold = 0.5 * (m_blue[1].blue_win_rate + m_red[1].red_win_rate)
    wr_vs_tactical = 0.5 * (m_blue[2].blue_win_rate + m_red[2].red_win_rate)
    all_m = m_blue + m_red

    return {
        "win_rate": float(win_rate),
        "blue_wr": float(blue_wr),
        "red_wr": float(red_wr),
        "blue_wr_vs_tactical": float(m_blue[2].blue_win_rate),
        "red_wr_vs_rush": float(m_red[0].red_win_rate),
        "wr_vs_rush": float(wr_vs_rush),
        "wr_vs_hold": float(wr_vs_hold),
        "wr_vs_tactical": float(wr_vs_tactical),
        "arm_rate": float(np.mean([m.arm_rate for m in all_m])),
        "defuse_rate": float(np.mean([m.defuse_rate for m in all_m])),
        "red_defuse_rate": float(np.mean([m.defuse_rate for m in m_red])),
        "smokes_per_round": float(np.mean([m.smokes_per_round for m in all_m])),
        "flank_hit_ratio": float(np.mean([m.flank_hit_ratio for m in all_m])),
        "crossfire_assist_rate": float(np.mean([m.crossfire_assist_rate for m in all_m])),
        "spatial_spread": float(np.mean([m.spatial_spread for m in all_m])),
    }


def compute_rollout_radio_mask(
    obs: BatchObs,
    so_t: torch.Tensor,
    team_ids_t: torch.Tensor,
    radio_bus: RadioBusState,
    n_envs: int,
    n_ag: int,
    radio_range: torch.Tensor | float | None = None,
    env_indices: np.ndarray | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strict Honest-View radio mask for rollout using simulator-side ``global_state[:, 112:128]``.

    Never reads ``obs.rule_card`` (which is all zeros under Protocol A).
    Returns ``(radio_mask, rx_xy, rx_alive, rx_team)``.
    """
    if isinstance(obs.global_state, torch.Tensor):
        if env_indices is not None:
            idx_t = (
                env_indices
                if isinstance(env_indices, torch.Tensor)
                else torch.as_tensor(env_indices, device=obs.global_state.device, dtype=torch.long)
            )
            gs_phys = obs.global_state.index_select(0, idx_t)[:, 112:128]
        else:
            gs_phys = obs.global_state[:, 112:128]
        rc_phys = gs_phys.to(device=so_t.device, dtype=torch.float32, non_blocking=True).contiguous()
    else:
        gs_phys = (
            obs.global_state[env_indices, 112:128]
            if env_indices is not None
            else obs.global_state[:, 112:128]
        )
        rc_phys = torch.from_numpy(np.ascontiguousarray(gs_phys)).to(
            so_t.device, non_blocking=True
        )
    rr = radio_range
    if (
        env_indices is not None
        and isinstance(radio_range, torch.Tensor)
        and radio_range.ndim >= 1
        and radio_range.shape[0] > 1
    ):
        rr_idx = (
            env_indices.to(device=radio_range.device, dtype=torch.long)
            if isinstance(env_indices, torch.Tensor)
            else torch.as_tensor(env_indices, device=radio_range.device, dtype=torch.long)
        )
        rr = radio_range.index_select(0, rr_idx)
    so_3d = so_t.view(n_envs, n_ag, SELF_OBS_DIM)
    rx_xy = so_3d[..., :2] * float(OBS_POS_SCALE)
    rx_alive = so_3d[..., 8] > 0.5
    rx_team = team_ids_t.view(n_envs, n_ag)
    radio_mask = RadioChannel.compute_mask(
        rx_xy, rx_alive, rx_team, radio_bus, rule_card=rc_phys, radio_range=rr
    )
    return radio_mask, rx_xy, rx_alive, rx_team


# ---------------------------------------------------------------------------
# Main MAPPO + CTDE + Mini-JEPA Training Loop
# ---------------------------------------------------------------------------


DEFAULT_REPLAY_HARVEST_ENVS = 32
DEFAULT_DORMANT_EVAL_EVERY = 10


def replay_harvest_n_envs(max_envs: int, *, train_n_envs: int, num_chunks: int, team_size: int) -> int:
    """Env count for the end-of-run replay harvest.

    Capped by ``--replay-harvest-envs``, by the training ``--n-envs``, and by the envs needed to fill
    ``num_chunks`` (each env yields ``team_size`` chunks per round), so a small bank does not run
    envs whose streams would be thrown away.
    """
    needed = max(1, math.ceil(int(num_chunks) / max(1, int(team_size))))
    return max(1, min(int(max_envs), int(train_n_envs), needed))


def should_measure_dormant(update: int, total_updates: int, every: int) -> bool:
    """True on update 1, on every multiple of ``every``, and on the final update."""
    return update == 1 or update == total_updates or update % max(1, int(every)) == 0


class MixedTeamController:
    """Team Communication RFC v7 Slice K7 ``mixed_team`` controller.

    Places 1-2 talking/listening scripted bots into learner team seats on a fraction of
    episodes, rotating which seat indices are bot-controlled across episodes, and returns
    a per-stream mask so bot-controlled seats are masked out of PPO policy/entropy/listener
    loss while episodes remain tagged so pure-learner stats/PFSP stay uncontaminated.
    """

    def __init__(
        self,
        *,
        n_envs: int,
        team_size: int,
        n_bots_per_team: int = 1,
        mixed_frac: float = 0.5,
        seed: int = 0,
        bot_kind: str = "tactical",
        ammo_cqb: bool = False,
        fine_aim: bool = False,
    ) -> None:
        self.n_envs = int(n_envs)
        self.team_size = int(team_size)
        self.n_bots_per_team = max(1, min(int(n_bots_per_team), max(1, self.team_size - 1)))
        self.mixed_frac = float(np.clip(mixed_frac, 0.0, 1.0))
        self.rng = np.random.default_rng(int(seed) + 77_319)
        self.ep_count = np.zeros((self.n_envs,), dtype=np.int64)
        self.env_is_mixed = self.rng.random(self.n_envs) < self.mixed_frac
        if self.mixed_frac >= 1.0:
            self.env_is_mixed[:] = True
        elif self.mixed_frac <= 0.0:
            self.env_is_mixed[:] = False
        self.bot_blue = make_bot(bot_kind, seed=int(seed) + 81_001, ammo_cqb=ammo_cqb, fine_aim=fine_aim)
        self.bot_red = make_bot(bot_kind, seed=int(seed) + 81_002, ammo_cqb=ammo_cqb, fine_aim=fine_aim)
        self.bot_blue.reset(self.n_envs, self.team_size)
        self.bot_red.reset(self.n_envs, self.team_size)

    def bot_seat_offsets(self, env_idx: int) -> tuple[int, ...]:
        """Return rotating 0..team_size-1 seat offsets controlled by scripted bots on ``env_idx``."""
        if not bool(self.env_is_mixed[env_idx]) or self.team_size <= 1:
            return ()
        base = int(self.ep_count[env_idx]) % self.team_size
        return tuple((base + k) % self.team_size for k in range(self.n_bots_per_team))

    def on_envs_done(self, done_mask: np.ndarray) -> None:
        done = np.asarray(done_mask, dtype=bool).reshape(self.n_envs)
        if not done.any():
            return
        self.ep_count[done] += 1
        if self.mixed_frac >= 1.0:
            self.env_is_mixed[done] = True
        elif self.mixed_frac <= 0.0:
            self.env_is_mixed[done] = False
        else:
            self.env_is_mixed[done] = self.rng.random(int(done.sum())) < self.mixed_frac
        self.bot_blue.reset_envs(done)
        self.bot_red.reset_envs(done)

    def apply_step(
        self,
        obs_cpu: BatchObs,
        slot_to_stream: np.ndarray,
        n_streams: int,
        move_full: np.ndarray,
        aim_full: np.ndarray,
        act_full: np.ndarray,
        callout_full: np.ndarray | None,
    ) -> np.ndarray:
        """Overlay scripted-bot actions & callouts onto mixed-team learner seats.

        Returns ``bot_stream_mask [n_streams]`` bool (True for bot-controlled learner seats
        that must be masked out of PPO loss).
        """
        bot_mask = np.zeros((n_streams,), dtype=bool)
        if not self.env_is_mixed.any() or self.team_size <= 1:
            return bot_mask
        ts = self.team_size
        for team, bot, lo in ((0, self.bot_blue, 0), (1, self.bot_red, ts)):
            # Only invoke bot for mixed envs where this team has learner streams
            has_learner = self.env_is_mixed & (slot_to_stream[:, lo : lo + ts] >= 0).any(axis=1)
            if not has_learner.any():
                continue
            bm, ba, bs = bot.act_batch(obs_cpu, team=team, team_size=ts)
            bc = bot.last_callouts
            for e_i in np.flatnonzero(has_learner):
                ei = int(e_i)
                for off in self.bot_seat_offsets(ei):
                    ag = lo + off
                    st_id = int(slot_to_stream[ei, ag])
                    if st_id < 0:
                        continue
                    move_full[ei, ag] = bm[ei, off]
                    aim_full[ei, ag] = ba[ei, off]
                    act_full[ei, ag] = bs[ei, off]
                    if callout_full is not None and bc is not None:
                        callout_full[ei, ag] = bc[ei, off]
                    bot_mask[st_id] = True
        return bot_mask


class CalloutBCTeacher:
    """Lightweight vectorized talking-bot callout teacher for Slice 8a auxiliary BC.

    Produces honest, ``callout_mask``-legal callout targets (10 tactical kinds plus
    ``0 = SILENT``) strictly from each learner stream's own ``self_obs``, ``tokens``,
    ``token_mask``, ``callout_mask``, and chosen ``stance_act``. Cooldowns pace target
    talk inside the RFC §6.5 15–30 calls/min band. Decays to 0.0 over ``decay_frac``.
    """

    def __init__(
        self,
        n_streams: int,
        *,
        cd_ticks: int = 120,
        caller_cd_ticks: int = 220,
    ) -> None:
        self.n_streams = int(n_streams)
        self.cd_ticks = max(40, int(cd_ticks))
        self.caller_cd_ticks = max(80, int(caller_cd_ticks))
        self.prev_vis = np.zeros((self.n_streams,), dtype=bool)
        self.cd = np.zeros((self.n_streams,), dtype=np.int16)
        self.caller_cd = np.full((self.n_streams,), 25, dtype=np.int16)
        self.last_time = np.full((self.n_streams,), -1.0, dtype=np.float32)

    def compute_targets(
        self,
        self_obs: np.ndarray,
        tokens: np.ndarray,
        token_mask: np.ndarray,
        callout_mask: np.ndarray,
        stance_acts: np.ndarray,
    ) -> np.ndarray:
        n = self.n_streams
        out = np.zeros((n,), dtype=np.int64)
        if n == 0 or int(self_obs.shape[-1]) <= 68:
            return out
        alive = self_obs[:, 8] > 0.5
        comms_on = (self_obs[:, 66] > 0.5) & alive
        cur_time = self_obs[:, 27].astype(np.float32, copy=False)
        ep_rst = (self.last_time < 0.0) | (cur_time + np.float32(1e-4) < self.last_time)
        prev_vis = np.where(ep_rst, False, self.prev_vis)
        cd = np.where(ep_rst, np.int16(0), np.maximum(self.cd - np.int16(1), np.int16(0)))
        caller_cd = np.where(ep_rst, np.int16(25), np.maximum(self.caller_cd - np.int16(1), np.int16(0)))
        if not comms_on.any():
            self.prev_vis = np.zeros((n,), dtype=bool)
            self.cd = cd
            self.caller_cd = caller_cd
            self.last_time = cur_time.copy()
            return out

        vis_now = (token_mask > 0) & (tokens[..., 1] > 0.5)
        has_vis = vis_now.any(axis=-1)
        new_contact = has_vis & (~prev_vis)
        team_def = self_obs[:, 9] > 0.5
        hp = self_obs[:, 6]
        smokes = self_obs[:, 13]
        any_armed_known = (self_obs[:, 23] > 0.5) | (self_obs[:, 24] > 0.5)
        bomb_armed_any = self_obs[:, 68] > 0.5
        net_busy = self_obs[:, 62] > 0.5
        is_caller = self_obs[:, 65] > 0.5
        cm = callout_mask > 0

        def _can(kind: int) -> np.ndarray:
            return comms_on & cm[:, kind] if cm.shape[1] > kind else np.zeros((n,), dtype=bool)

        def _pick(cond: np.ndarray, kind: int, set_cd: int, *, urgent: bool = False) -> None:
            elig = cond & (out == 0) & _can(kind)
            if not urgent:
                elig = elig & (cd == 0) & (~net_busy)
            if elig.any():
                out[elig] = kind
                cd[elig] = np.int16(set_cd)

        _pick(team_def & any_armed_known, 5, self.cd_ticks, urgent=False)  # BOMB
        _pick(team_def & bomb_armed_any & (~any_armed_known), 6, self.cd_ticks, urgent=False)  # NOT_HERE
        _pick((stance_acts == 3) & (smokes > 0.25), 16, 60, urgent=True)  # UTIL_OUT (1-tick throw)
        _pick(new_contact, 1, self.cd_ticks, urgent=False)  # CONTACT
        _pick(comms_on, 3, self.cd_ticks, urgent=False)  # ENEMY_DOWN (mask guarantees witnessed kill)
        _pick(hp < 0.40, 12, self.cd_ticks + 40, urgent=False)  # NEED_HEAL
        _pick(comms_on, 18, self.cd_ticks, urgent=False)  # YES (mask guarantees addressed request)

        caller_ready = is_caller & (caller_cd == 0) & (out == 0) & (~net_busy)
        if caller_ready.any():
            rot = caller_ready & team_def & any_armed_known & _can(10)
            if rot.any():
                out[rot] = 10  # ROTATE
                caller_cd[rot] = np.int16(self.caller_cd_ticks)
                cd[rot] = np.int16(60)
            go = caller_ready & (~team_def) & (~any_armed_known) & (out == 0) & _can(7)
            if go.any():
                out[go] = 7  # GO
                caller_cd[go] = np.int16(self.caller_cd_ticks)
                cd[go] = np.int16(60)
            hold = caller_ready & (out == 0) & _can(8) & (
                (team_def & (~any_armed_known)) | ((~team_def) & any_armed_known)
            )
            if hold.any():
                out[hold] = 8  # HOLD
                caller_cd[hold] = np.int16(self.caller_cd_ticks + 20)
                cd[hold] = np.int16(60)

        self.prev_vis = has_vis & alive
        self.cd = cd
        self.caller_cd = caller_cd
        self.last_time = cur_time.copy()
        return out


def compute_callout_bc_loss(
    callout_logits: torch.Tensor,
    callout_mask: torch.Tensor | None,
    callout_bc_tgt: torch.Tensor,
    self_obs: torch.Tensor,
    alive_f: torch.Tensor,
    alive_denom: torch.Tensor,
) -> torch.Tensor:
    """Masked cross-entropy auxiliary BC loss toward honest talking-bot callout targets."""
    if int(self_obs.shape[-1]) <= 66:
        return callout_logits.new_zeros((), dtype=torch.float32)
    comms_on = (self_obs[..., 66] > 0.5).to(device=callout_logits.device, dtype=torch.float32)
    if comms_on.shape != alive_f.shape:
        comms_on = comms_on.reshape(alive_f.shape)
    active_f = alive_f * comms_on
    logits_f = callout_logits.float()
    if callout_mask is not None:
        cm = callout_mask.to(device=logits_f.device, dtype=torch.bool)
        if cm.shape != logits_f.shape:
            cm = cm.reshape(logits_f.shape)
        sil = torch.ones((*logits_f.shape[:-1], 1), dtype=torch.bool, device=logits_f.device)
        cm = torch.cat([sil, cm[..., 1:] & (comms_on.unsqueeze(-1) > 0.5)], dim=-1)
        logits_f = logits_f.masked_fill(~cm, -1e4)
    ce = F.cross_entropy(
        logits_f.reshape(-1, logits_f.shape[-1]),
        callout_bc_tgt.long().reshape(-1),
        reduction="none",
    ).reshape(alive_f.shape)
    return (ce * active_f).sum() / alive_denom


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TactiSwarm 2D MAPPO + CTDE + Mini-JEPA + PFSP Trainer")
    p.add_argument("--run-name", type=str, default="tactiswarm_jepa")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=10_000_000, help="Total learner agent-steps")
    p.add_argument("--rollout-len", type=int, default=64, help="Ticks collected per update")
    p.add_argument("--preset", type=int, default=0, choices=sorted(MUTATOR_PRESETS))
    p.add_argument("--mutator-mix", action="store_true", help="Enable in-distribution physics DR")
    p.add_argument("--fixed-map-seed", type=int, default=None, help="Optional fixed map seed")
    p.add_argument(
        "--map-pool",
        type=str,
        default="classic",
        choices=sorted(MAP_POOLS.keys()),
        help="Map pool to sample per episode: classic (Map 0), small (10 small maps), all, spatial_train (7 maps), or spatial_heldout (3 held-out maps)",
    )
    p.add_argument(
        "--map-id",
        type=int,
        default=None,
        help="Pin training & eval to a single explicit map id (0..9); overrides --map-pool",
    )
    p.add_argument(
        "--balanced-spawns",
        action="store_true",
        help="Enable TS_RULE_BALANCED_SPAWNS (bit 11): center/equalize Blue & Red spawn-to-site distances across all 10 maps",
    )
    p.add_argument(
        "--include-adaptive-bot",
        action="store_true",
        help="Include reactive AdaptiveCounterBot ('adaptive') in training scripted opponent slices (Tier 3B)",
    )
    p.add_argument(
        "--include-reactive-bots",
        action="store_true",
        help="Include Phase 4 Slice 4.0 'reactive_tactical' and 'adaptive_stack' bots in training scripted opponent slices",
    )
    p.add_argument(
        "--bot-workers",
        type=int,
        default=0,
        help="Run the CPU scripted bots in this many worker processes, overlapped with the learner and opponent "
        "forwards (issue #202). Each bot instance lives in one worker with its own RNG and state, so actions are "
        "bit-identical to the in-process path. 0 (default) keeps them in-process. --sim-backend cpu only.",
    )
    p.add_argument(
        "--use-macro-mingru",
        action="store_true",
        help="Enable Phase 4 Slice 4.2 bounded 32d slow-timescale macro_mingru (half-lives 20t..400t) + 5s aux site head",
    )
    p.add_argument(
        "--macro-aux-coef",
        type=float,
        default=0.10,
        help="Loss weight for training-only 5s enemy-site-majority head when --use-macro-mingru is enabled",
    )
    p.add_argument(
        "--use-horizon-pyramid",
        action="store_true",
        help="Enable Multi-Horizon Anticipation Pyramid (z_forecast bottleneck + export-strippable decoders)",
    )
    p.add_argument(
        "--pyramid-aux-coef",
        type=float,
        default=0.15,
        help="Loss weight for MultiHorizonPyramidDecoders when --use-horizon-pyramid is enabled (default: 0.15)",
    )
    p.add_argument(
        "--pyramid-grad-scale",
        type=float,
        default=0.25,
        help="Gradient scale from HorizonPyramidBottleneck back into [h_t, z_opp, z_team, z_macro] after warmup",
    )
    p.add_argument(
        "--pyramid-warmup-frac",
        type=float,
        default=0.10,
        help="Fraction of training updates with stop-grad (grad_scale=0) from pyramid head into backbone",
    )
    p.add_argument(
        "--pyramid-dim",
        type=int,
        default=PYRAMID_LATENT_DIM,
        help="Bottleneck latent dim for z_forecast (default: 32)",
    )
    p.add_argument(
        "--pyramid-grid-size",
        type=int,
        default=PYRAMID_GRID_SIZE,
        help="Flat spatial grid size (G x G) for successor heatmap decoders (default: 8)",
    )
    p.add_argument(
        "--use-macro-counterfactual",
        action="store_true",
        help="Enable counterfactual 8-branch Q^M_dist(s, o) + 2-4 step abstract macro rollout (0.5-1 Hz)",
    )
    p.add_argument(
        "--cf-aux-coef",
        type=float,
        default=0.15,
        help="Loss weight for CounterfactualMacroDecoders when --use-macro-counterfactual is enabled (default: 0.15)",
    )
    p.add_argument(
        "--cf-rollout-steps",
        type=int,
        default=CF_ROLLOUT_STEPS,
        help="Abstract macro transition rollout steps K in [2, 4] (default: 3)",
    )
    p.add_argument(
        "--cf-grad-scale",
        type=float,
        default=0.25,
        help="Gradient scale on live spliced z_macro in CounterfactualMacroDecoders auxiliary loss (default: 0.25; h_t/z_opp/z_team/z_lat remain detached and SMDP detach_summary=True isolates Q/win/M)",
    )
    p.add_argument(
        "--cf-epochs",
        type=int,
        default=3,
        help="Number of shuffled minibatch epochs per PPO update for CounterfactualMacroDecoders (default: 3)",
    )
    p.add_argument(
        "--cf-minibatch-size",
        type=int,
        default=128,
        help="Target minibatch size for CounterfactualMacroDecoders updates, balanced without 1-sample tails (default: 128)",
    )
    p.add_argument(
        "--pyr-to-actor-lr-mult",
        type=float,
        default=4.0,
        help="LR multiplier (with eps=1e-8, capped at 1e-3, tracking KL-braked agent_lr) for zero-init horizon_pyramid_bottleneck.to_actor (default: 4.0)",
    )
    p.add_argument(
        "--cf-to-macro-lr-mult",
        type=float,
        default=4.0,
        help="LR multiplier (with eps=1e-8, capped at 1e-3, tracking unbraked r4_lr) for zero-init macro_cf_planner.to_macro (default: 4.0)",
    )
    p.add_argument(
        "--cf-planner-dim",
        type=int,
        default=CF_LATENT_DIM,
        help="Abstract latent dim for CounterfactualMacroPlanner (default: 32)",
    )
    p.add_argument(
        "--cf-q-bins",
        type=int,
        default=CF_Q_BINS,
        help="Number of HL-Gauss return bins per macro option in Q^M_dist(s, o) (default: 15)",
    )
    p.add_argument(
        "--use-macro-manager",
        action="store_true",
        help="Enable Phase 4 Slice 4.3a team-correlated SMDP Macro Manager + episode-atomic buffer + switch-safe option shaping",
    )
    p.add_argument(
        "--macro-ppo-coef",
        type=float,
        default=0.50,
        help="Loss weight for SMDP Macro Manager PPO update when --use-macro-manager is enabled",
    )
    p.add_argument(
        "--macro-shape-coef",
        type=float,
        default=0.05,
        help="Switch-safe PBRS option shaping weight (Phi(terminal)=0, pre-switch o_prev) when --use-macro-manager is enabled",
    )
    p.add_argument(
        "--macro-switch-cost",
        type=float,
        default=MACRO_SWITCH_COST,
        help="Switching deliberation penalty paid on option changes in EpisodeMacroBuffer (default: 0.02)",
    )
    p.add_argument(
        "--use-macro-radio",
        action="store_true",
        help="Enable Phase 4 Slice 4.3b 1 Hz (20-tick latched) 4-bit Macro VQ-Radio with alive-ally normalization",
    )
    p.add_argument(
        "--macro-radio-coef",
        type=float,
        default=0.10,
        help="VQ commitment/codebook loss weight for --use-macro-radio",
    )
    # Phase R4: Honest-View SLAM Actor Encoder, Spatial Grid Memory & Critic Macro Conditioning
    p.add_argument(
        "--use-slam-obs",
        action="store_true",
        help="Phase R4a: enable Honest-View 16x16x3 geometric SLAM ledger + heading-aligned 7x7 foveated SlamActorEncoder",
    )
    p.add_argument(
        "--use-spatial-mem",
        action="store_true",
        help="Phase R4b: enable D4-equivariant 8x8x4 persistent SpatialGridMemory with exact O(log T) Hillis-Steele BPTT",
    )
    p.add_argument(
        "--swm-mem-grad-scale",
        type=float,
        default=0.75,
        help="Gradient scale from SpatialWorldModelHead auxiliary losses into SpatialGridMemory (default: 0.75)",
    )
    p.add_argument(
        "--macro-mingru-grad-scale",
        type=float,
        default=0.25,
        help="Bounded SMDP PPO gradient scale flowing into macro_mingru from GPUEpisodeMacroBuffer (default: 0.25)",
    )
    p.add_argument(
        "--use-critic-macro",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Condition CTDECritic on detached macro_ctx (default: auto-enabled when macro_mingru or macro_manager is active)",
    )
    p.add_argument(
        "--use-jepa",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable SIGReg + dynamics + Belief Ghost supervision (default: True)",
    )
    p.add_argument(
        "--opponent",
        type=str,
        default="pfsp",
        choices=["scripted_mix", "self_play", "pfsp"],
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument(
        "--sim-backend",
        type=str,
        default="cpu",
        choices=("cpu", "cuda"),
        help="Vectorized simulator backend: cpu (C99 OpenMP default) or cuda (GPU-resident libtactiswarm_cuda.so)",
    )
    p.add_argument("--amp", action="store_true", help="Use bfloat16/fp16 autocast on CUDA")
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compile hot GPU rollout/PPO wrappers via torch.compile (default: True on CUDA, False on CPU)",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        default="reduce-overhead",
        choices=("reduce-overhead", "default"),
        help="torch.compile mode for compiled rollout/PPO kernels",
    )
    p.add_argument(
        "--phase-timing",
        type=str,
        default="off",
        choices=PHASE_TIMING_MODES,
        help=(
            "Per-update wall-clock breakdown of training phases, appended to <run_dir>/phase_timing.jsonl: "
            "off (default, zero cost), wall (no device syncs: real total, async GPU time lands in the phase "
            "that waits for it) or sync (synchronize CUDA at every phase boundary: attributes GPU time but "
            "removes rollout overlap, so the total is slower than a real run)"
        ),
    )
    p.add_argument(
        "--omp-threads",
        type=int,
        default=0,
        help="C99 OpenMP threads (0 = env OMP_NUM_THREADS or min(8, cpu_count))",
    )
    p.add_argument("--eval-every", type=int, default=25, help="Run eval every N updates (0=disable)")
    p.add_argument("--eval-episodes", type=int, default=48)
    p.add_argument(
        "--eval-max-ticks",
        type=int,
        default=0,
        help="Optional per-round tick cap for periodic in-loop eval (0 = preset default 700)",
    )
    p.add_argument(
        "--async-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run periodic eval asynchronously in a background CPU subprocess (default: True on CUDA, False on CPU)",
    )
    p.add_argument("--snapshot-every", type=int, default=12, help="Add PFSP snapshot every N updates")
    p.add_argument(
        "--combat-weight",
        type=float,
        default=None,
        help="Constant combat weight (legacy v0.1 behaviour; overrides the shaping schedule)",
    )
    p.add_argument(
        "--combat-weight-init",
        type=float,
        default=None,
        help="Dense combat shaping at step 0 (default: 1.0, or 0.50 with BC warmstart)",
    )
    p.add_argument("--combat-weight-final", type=float, default=0.15, help="Combat shaping after warmup")
    p.add_argument(
        "--shaping-warmup-frac",
        type=float,
        default=None,
        help="Cosine shaping anneal span (default: 0.40, or 0.30 with BC warmstart)",
    )
    p.add_argument(
        "--schedule-steps",
        type=int,
        default=0,
        help="Optional absolute step horizon for curriculum/shaping/magnet schedules (0 = use --total-steps)",
    )
    p.add_argument(
        "--scripted-warmup-frac",
        type=float,
        default=None,
        help="Train only vs scripted rush/hold/tactical bots before switching to --opponent (pfsp) "
        "(default: 0.50, or 0.25 with BC warmstart)",
    )
    p.add_argument(
        "--pfsp-scripted-floor",
        type=float,
        default=0.50,
        help="Minimum scripted-opponent assignment probability during PFSP anti-forgetting",
    )
    p.add_argument(
        "--pfsp-ramp-frac",
        type=float,
        default=0.15,
        help="Fraction of schedule over which scripted_prob ramps from 1.0 to --pfsp-scripted-floor",
    )
    p.add_argument(
        "--pfsp-partitioned",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Tier 1C fixed contiguous 3-pool PFSP (scripted + SLOT_SNAP_0 + dual-team live self-play); requires --opponent pfsp",
    )
    p.add_argument(
        "--pfsp-scripted-frac",
        type=float,
        default=0.25,
        help="Env fraction for Pool A (scripted bots) when --pfsp-partitioned is enabled (default: 0.25)",
    )
    p.add_argument(
        "--pfsp-snap-frac",
        type=float,
        default=0.25,
        help="Env fraction for Pool B (SLOT_SNAP_0) when --pfsp-partitioned is enabled (default: 0.25)",
    )
    p.add_argument(
        "--pfsp-snap-reload-updates",
        type=int,
        default=16,
        help="Minimum post-load dwell updates before initiating an episode-atomic reload of Pool B SLOT_SNAP_0 (default: 16)",
    )
    p.add_argument(
        "--pfsp-seed-checkpoints",
        type=str,
        nargs="+",
        default=None,
        help="Space- or comma-separated checkpoint paths to seed into PFSPOpponentPool as permanent pinned cross-lineage league anchors",
    )
    p.add_argument(
        "--overlap-rollout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlap async GPU rollout with CPU scripted bots and use a single merged D2H action sync per tick (default: True)",
    )
    p.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=None,
        help="Value-only updates before PPO (default: 4, or 24 with BC warmstart)",
    )
    p.add_argument(
        "--approach-shaping",
        type=float,
        default=None,
        help="Step-wise objective progress shaping dist(s)-dist(s') toward the active site (0 passive "
        "spawn income, 0 death cliff), added to the scheduled dense-shaping (combat) channel; 0 disables "
        "(default: 2.0, or 1.0 with BC warmstart)",
    )
    p.add_argument(
        "--approach-shaping-mode",
        type=str,
        default="euclidean",
        choices=("euclidean", "geodesic_pbrs"),
        help="Approach shaping geometry: euclidean (legacy straight-line progress) or geodesic_pbrs "
        "(exact Ng-et-al PBRS over training-only geodesic BFS site distances)",
    )
    p.add_argument(
        "--retake-shaping",
        type=float,
        default=None,
        help="Un-annealed monotonic post-plant retake approach shaping for Red in REW_SITE_PROG; 0 disables "
        "(default: 0.40, or 0.0 with BC warmstart, or 0.50 with BC + --use-bfs-retake)",
    )
    p.add_argument(
        "--aim-shaping",
        type=float,
        default=None,
        help="Honest-view visible-enemy aim alignment progress + aligned fire trigger shaping inside "
        "the annealed combat channel; 0 disables (default: 0.5, or 0.25 with BC warmstart)",
    )
    p.add_argument(
        "--t3-osc-penalty",
        type=float,
        default=0.0,
        help="T3 (issue #265): per-tick penalty, in round-win units, on an agent that commanded a move on "
        "each of the last 16 ticks with under 0.45 m of net displacement, had no contact in the last 48 "
        "ticks, and was crouched or leaning on fewer than 8 of the last 16 ticks (see T3OscTracker). "
        "Added to the anti-stall channel scaled by 1/its weight. 0 disables it and leaves training "
        "unchanged (default: 0)",
    )
    p.add_argument(
        "--per-side-adv-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize advantages separately for learner-as-Blue and learner-as-Red streams",
    )
    p.add_argument(
        "--save-at-steps",
        type=str,
        default="2000000,5000000,10000000,20000000",
        help="Comma-separated sample-efficiency ladder (writes ckpt_<N>.pt once global_step >= N)",
    )
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument(
        "--lr-final",
        type=float,
        default=None,
        help="Final learning rate for cosine LR decay (default: 0.1 * --lr)",
    )
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument(
        "--gamma-per-channel",
        type=str,
        default=None,
        help="Optional per-channel GAE discount vector (6 comma-separated floats for "
        "ROUND_WIN,SITE_PROG,PLANT_DEFUSE,ANTI_STALL,UTILITY,COMBAT or preset 'tier1a'; overrides --gamma)",
    )
    p.add_argument(
        "--kl-adaptive-lr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Tier 1A KL-adaptive actor LR controller targeting final-epoch approx_kl in [--kl-target-low, --kl-target-high]",
    )
    p.add_argument("--kl-target-low", type=float, default=0.008, help="Lower deadband bound for --kl-adaptive-lr")
    p.add_argument("--kl-target-high", type=float, default=0.015, help="Upper deadband bound for --kl-adaptive-lr")
    p.add_argument("--kl-lr-up", type=float, default=1.15, help="Multiplicative LR increase factor when kl_last_epoch < --kl-target-low")
    p.add_argument("--kl-lr-down", type=float, default=1.25, help="Multiplicative LR braking divisor when kl_last_epoch > --kl-target-high")
    p.add_argument("--kl-lr-min", type=float, default=None, help="Minimum actor LR for --kl-adaptive-lr (default: 0.05 * --lr)")
    p.add_argument("--kl-lr-max", type=float, default=None, help="Maximum actor LR for --kl-adaptive-lr (default: 1.5 * --lr)")
    p.add_argument(
        "--kl-cooldown-min",
        type=float,
        default=0.35,
        help="Minimum KL-adaptive LR cooldown multiplier during magnet phase (default: 0.35; Tier 3A recommends 0.65)",
    )
    p.add_argument(
        "--kl-allow-increase-with-magnet",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow --kl-adaptive-lr to increase LR back into the KL deadband while EMAgnet is active (prevents late-training freeze)",
    )
    p.add_argument(
        "--red-env-frac",
        type=float,
        default=0.50,
        help="Fraction of single-team envs assigned to Red learner (default: 0.50; Tier 3A recommends 0.65-0.70 when Blue is near 100%%)",
    )
    p.add_argument(
        "--pfsp-side-split",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Track separate Blue/Red win EMAs per PFSP snapshot and prioritize by min(wr_blue, wr_red)",
    )
    p.add_argument(
        "--bc-actor-lr-cap",
        type=float,
        default=None,
        help="Post-BC actor LR multiplier relative to --lr after critic warmup (default: 1.0 with --kl-adaptive-lr, else 0.5)",
    )
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument(
        "--gae-lambda-per-channel",
        type=str,
        default=None,
        help="Optional per-channel GAE lambda vector (6 comma-separated floats for "
        "ROUND_WIN,SITE_PROG,PLANT_DEFUSE,ANTI_STALL,UTILITY,COMBAT or preset 'r1'; overrides --gae-lambda)",
    )
    p.add_argument(
        "--per-agent-termination",
        action="store_true",
        default=False,
        help=(
            "Issue #278 C1: the COMBAT reward channel ends at the agent's own death. GAE bootstraps 0 there "
            "instead of the critic's value of a dead agent, read from the step's own pre-reset observation. "
            "The team channels and UTILITY keep the round-level end. Off by default (unchanged training)."
        ),
    )
    p.add_argument(
        "--life-value",
        type=float,
        default=0.0,
        help=(
            "Issue #278 C2: death cost L subtracted from the victim's own COMBAT reward on each "
            "alive->dead transition (pre-reset observation, before GAE). Requires --combat-weight "
            "to be pinned when > 0 (RFC F4). Default 0.0 leaves today's objective unchanged."
        ),
    )
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument(
        "--ent-coef",
        "--ent-coef-init",
        dest="ent_coef",
        type=float,
        default=None,
        help="Initial entropy bonus coefficient (default: 0.006, or 0.001 with BC warmstart)",
    )
    p.add_argument(
        "--ent-coef-final",
        type=float,
        default=None,
        help="Final entropy bonus coefficient (default: 0.001, or 0.0003 with BC warmstart)",
    )
    p.add_argument(
        "--ent-head-mult",
        type=str,
        default="1.0,1.0,0.7",
        help="Per-head entropy multipliers move,aim,stance (aim decays slower, stance sharpens)",
    )
    p.add_argument("--jepa-coef", type=float, default=0.15)
    p.add_argument("--jepa-horizon", type=int, default=3)
    p.add_argument(
        "--jepa-every",
        type=int,
        default=1,
        help="Amortization period for Mini-JEPA + spatial-WM aux updates (>=1; e.g., 4 runs JEPA on 1/4 updates for +10-15%% SPS)",
    )
    p.add_argument(
        "--jepa-every-scale",
        type=str,
        choices=("none", "sqrt", "linear"),
        default="sqrt",
        help="Rescaling of --jepa-coef when --jepa-every > 1 ('sqrt' preserves gradient variance; 'linear' preserves total step sum)",
    )
    p.add_argument("--sigreg-weight", type=float, default=0.10)
    p.add_argument(
        "--belief-weight",
        type=float,
        default=None,
        help="Legacy BeliefGhostHead weight (default: 0.25, or 0.0 when --use-spatial-wm is enabled)",
    )
    p.add_argument(
        "--use-spatial-wm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Phase R2 training-only spatial world-model heads (masked occupancy belief, multi-step ego-motion/affordance, enemy-LOS; stripped at deploy -> 0 deployed params)",
    )
    p.add_argument(
        "--spatial-wm-grid",
        type=int,
        choices=(8, 16),
        default=16,
        help="Grid resolution G for SpatialWorldModelHead GxG occupancy belief (default: 16 -> 4m cells)",
    )
    p.add_argument("--occ-weight", type=float, default=0.35, help="Spatial WM occupancy belief loss weight")
    p.add_argument("--ego-weight", type=float, default=0.30, help="Spatial WM multi-step ego-motion + affordance loss weight")
    p.add_argument("--vis-weight", type=float, default=0.25, help="Spatial WM visibility / enemy-LOS loss weight")
    p.add_argument(
        "--swm-h-grad-scale",
        type=float,
        default=0.15,
        help="Gradient scale from SpatialWorldModelHead back into shared (h_t, z_opp) (1.0 always into z_phys & spatial_wm)",
    )
    p.add_argument(
        "--phys-lr-floor",
        type=float,
        default=None,
        help="Decouple phys_mingru from KL-braked core_params with LR floor frac*cur_lr (default: 0.50 when --use-spatial-wm, else disabled)",
    )
    p.add_argument(
        "--export-strip-jepa-dyn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also export deployed.pt stripping training-only jepa.predict_next (-81,568 params) and spatial_wm.* (bit-identical inference)",
    )
    p.add_argument(
        "--export-strip-belief-ghost",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also strip legacy jepa.belief_ghost_head (-15,561 params) when exporting deployed.pt",
    )
    p.add_argument("--magnet-coef", type=float, default=0.015, help="EMAgnet forward KL anchor (after warmup)")
    p.add_argument(
        "--magnet-warmup-frac",
        type=float,
        default=None,
        help="Magnet is exactly 0 before this (default: 0.60, or 0.50 with BC warmstart)",
    )
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    # Phase 2B: Semantic-Aligned JEPA (training-only; projector & text encoder never deployed)
    p.add_argument("--semantic-coef", type=float, default=0.0, help="Weight of the semantic alignment loss (0=off)")
    p.add_argument(
        "--semantic-warmup-frac",
        type=float,
        default=0.10,
        help="Linear warmup fraction of PG updates for --semantic-coef",
    )
    p.add_argument(
        "--semantic-encoder",
        type=str,
        default="ollama:qwen3-embedding:0.6b-q8_0",
        help="Frozen caption encoder: ollama:<model> or hash[:dim] (random-prototype control)",
    )
    p.add_argument("--semantic-cache-dir", type=str, default="runs/semantic_cache")
    p.add_argument("--semantic-horizon", type=int, default=3, help="k in dz = zhat_{t+k} - z_t")
    p.add_argument(
        "--semantic-h-grad-scale",
        type=float,
        default=0.2,
        help="Backbone gradient scale (h_seq & z_phys_seq) for Phase 2B Semantic-JEPA (0=detach backbone, 1=unscaled legacy)",
    )
    # Phase 2C: LLM-Guided Deterministic Counterfactual Branching
    p.add_argument(
        "--ldcb-proposer",
        type=str,
        default="none",
        choices=["none", "rule", "random", "enum", "llm"],
        help="Counterfactual proposer (none = LDCB off; rule = deterministic mock; random/enum = controls)",
    )
    p.add_argument("--ldcb-llm-model", type=str, default="qwen3:1.7b")
    p.add_argument("--ldcb-coef", type=float, default=0.1, help="Weight of the verified DPO loss")
    p.add_argument("--ldcb-beta", type=float, default=0.5)
    p.add_argument("--ldcb-tau", type=float, default=0.02, help="Accept iff mean dV_true > tau")
    p.add_argument("--ldcb-horizon", type=int, default=60)
    p.add_argument("--ldcb-seeds", type=int, default=4, help="CRN noise seeds per branch")
    p.add_argument("--ldcb-k", type=int, default=3, help="Candidates per trigger")
    p.add_argument("--ldcb-max-triggers", type=int, default=8, help="Triggers verified per update")
    p.add_argument(
        "--ldcb-every",
        type=int,
        default=4,
        help="Run LDCB trigger detection & oracle every K post-warmup updates (>= 1)",
    )
    # Phase 2D: Semantically-Anchored VQ-Radio (32 discrete codes: 24 grounded + 8 emergent)
    p.add_argument(
        "--use-vq-radio",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Semantically-Anchored VQ-Radio inter-agent tactical communication",
    )
    p.add_argument("--radio-coef", type=float, default=0.10, help="Total VQ-Radio auxiliary loss weight")
    p.add_argument("--radio-anchor-coef", type=float, default=0.15, help="Semantic anchor InfoNCE loss weight")
    p.add_argument("--radio-ent-coef", type=float, default=0.05, help="Marginal codebook entropy loss weight")
    p.add_argument(
        "--radio-rx-coef",
        type=float,
        default=0.25,
        help="Training-only RadioRxAuxHeads + rx_bias_reg loss weight when --use-vq-radio is active (0 disables)",
    )
    p.add_argument(
        "--radio-rx-bias-reg-coef",
        type=float,
        default=1.0,
        help="Relative L2 weight on rx_norm.bias/rx_out.bias/count_feat inside the radio_rx loss",
    )
    p.add_argument(
        "--radio-ally-dropout-prob",
        type=float,
        default=0.0,
        help="Training-only per-episode learner TS_TOK_ALLY dropout probability (requires --use-vq-radio; zero OOD leakage)",
    )
    p.add_argument(
        "--radio-ally-dropout-warmup-frac",
        type=float,
        default=0.10,
        help="PG progress fraction over which --radio-ally-dropout-prob linearly ramps from 0 to target",
    )
    p.add_argument(
        "--radio-anchor-backend",
        type=str,
        default="auto",
        choices=("auto", "ollama", "hash"),
        help="Backend for 24 grounded radio anchor embeddings (auto tries ollama then falls back to hash)",
    )
    # System-2: Voice-to-Weights Between-Round Coaching FiLM Adapter
    p.add_argument(
        "--use-voice-film",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Voice-to-Weights FiLM tactical modulation layers on TactiSwarmAgent",
    )
    p.add_argument(
        "--voice-film-steps",
        type=int,
        default=0,
        help="Post-RL frozen-backbone Voice-to-Weights FiLM adapter steps (0=skip)",
    )
    p.add_argument(
        "--voice-encoder",
        type=str,
        default="offline",
        choices=("offline", "ollama"),
        help="Directive text encoder backend for Voice-to-Weights FiLM adapter",
    )
    p.add_argument(
        "--voice-encoder-model",
        type=str,
        default="qwen3-embedding:0.6b-q8_0",
        help="Ollama embedding model when --voice-encoder ollama is used",
    )
    p.add_argument("--voice-rollout-envs", type=int, default=24, help="Envs for Voice-FiLM adapter rollout")
    p.add_argument("--voice-rollout-ticks", type=int, default=128, help="Ticks per env for Voice-FiLM adapter rollout")
    # Phase 3: Stance action masking + CTDECritic v2 (ValueNorm + self_obs/z_social/alive_now)
    p.add_argument(
        "--stance-mask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mask physically impossible/no-op stance actions via compute_stance_mask",
    )
    p.add_argument(
        "--move-mask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mask wall-colliding egocentric movement directions via compute_move_mask (requires --ego-move-frame)",
    )
    p.add_argument(
        "--critic-version",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help="CTDECritic architecture version (1=legacy v1, 2=v2 with self_obs/z_social/alive_now, 3=v3 with v2 + static corridor map features)",
    )
    p.add_argument(
        "--armed-relative-nav",
        action="store_true",
        help=(
            "Hand the actor's nav encoder and the critic the armed site's nav block (geodesic distance "
            "and gradient, nav_obs 16-20 or 21-25 picked by the self_obs armed flags; zeros before a "
            "plant) through zero-initialised projections, so a resumed checkpoint plays bit-identically "
            "at step 0. Sticky: a checkpoint that has it keeps it."
        ),
    )
    p.add_argument(
        "--armed-nav-lr-mult",
        type=float,
        default=4.0,
        help=(
            "With --armed-relative-nav: the two zero-initialised armed-nav projections train in their "
            "own Adam groups (eps 1e-8) at this multiple of the actor / critic learning rate (max 1e-3)"
        ),
    )
    p.add_argument(
        "--value-hlgauss",
        action="store_true",
        help=(
            "Distributional round_win value (issue #311): a categorical head over 101 bins of raw return "
            "in [-2.5, 2.5], trained by cross-entropy on an HL-Gauss target (sigma 0.75 bin widths); "
            "its mean replaces the scalar round_win value everywhere. Sticky: a checkpoint that has it "
            "keeps it. Attached on --resume, it is warm-started from the scalar head (same values at step 0)."
        ),
    )
    p.add_argument(
        "--value-hlgauss-lr-mult",
        type=float,
        default=4.0,
        help="With --value-hlgauss: the head trains in its own Adam group (eps 1e-8) at this multiple of the critic learning rate (max 1e-3)",
    )
    p.add_argument(
        "--critic-armed-geo-agg",
        action="store_true",
        help=(
            "v3 critic only: also feed team-aggregated, alive-masked geodesic distances to the bomb "
            "sites (12 features derived inside the critic from global_state and the critic map)"
        ),
    )
    p.add_argument(
        "--critic-only",
        action="store_true",
        help=(
            "With --init-from: every update is a value-only update with the actor frozen, so the "
            "run trains a fresh critic for a fixed policy (critic-input ablations)"
        ),
    )
    p.add_argument(
        "--use-nav-obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append Honest-View corridor navigation features (clearance rays, low-cover/door flags, Site A/B geodesic gradients) to agent encoder",
    )
    p.add_argument(
        "--ego-move-frame",
        action="store_true",
        help="Spatial R3: egocentric heading-frame movement action space (encodes nonzero move_dir with 0x80 for sim)",
    )
    p.add_argument(
        "--live-swept-nav",
        action="store_true",
        help="Spatial R3: enable TS_RULE_LIVE_SWEPT_NAV (bit 15) live-tile swept nav_obs computation",
    )
    p.add_argument(
        "--legacy-defuse",
        action="store_true",
        help="Restore legacy 12s (240t) fuse and uncapped 3s (60t) defuse via TS_RULE_LEGACY_DEFUSE (bit 17)",
    )
    p.add_argument(
        "--legacy-acoustics",
        action="store_true",
        help="Restore unoccluded omnidirectional sound hearing via TS_RULE_LEGACY_ACOUSTICS (bit 29)",
    )
    p.add_argument(
        "--legacy-flash",
        action="store_true",
        help="Restore legacy flat 40t/18t flashbangs and binary 3.0m vision clamp via TS_RULE_LEGACY_FLASH (bit 30)",
    )
    p.add_argument(
        "--smooth-nav",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_SMOOTH_NAV (bit 18) LOW_COVER-blocked BFS, corner-safe BFS gradients, and Honest-View ally-swept nav_obs",
    )
    # RFC #128 C1a: Append-Order Fine Aim (11-bin discrete aim, AIM_IDX_ZERO == 3 invariant)
    p.add_argument(
        "--fine-aim",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_FINE_AIM (bit 19) append-order 11-bin discrete aiming ({-45,-15,-5,0,+5,+15,+45,-2,-0.5,+0.5,+2} deg)",
    )
    p.add_argument(
        "--smoke-cqb-los",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_SMOKE_CQB_LOS (bit 21) optical-depth smoke chord LOS (<= 2.20 m) and physical-contact tactile bump",
    )
    # RFC #128 C3: 7-Stance CQB Ammo, Sidearm Draw & Melee Lunge
    p.add_argument(
        "--ammo-cqb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_AMMO_CQB (bit 22) reserve ammo, sidearm draw, and melee lunge (defaults --num-stance-acts to 7)",
    )
    p.add_argument(
        "--dynamic-movement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable TS_RULE_DYNAMIC_MOVEMENT (bit 24, RFC #188): move-vs-shoot fire discipline and the context "
            "EVADE stance (defaults --num-stance-acts to 8 with --ammo-cqb)"
        ),
    )
    p.add_argument(
        "--num-stance-acts",
        type=int,
        default=None,
        choices=(5, 7, 8),
        help=(
            "Policy stance_head output dimension (default: 8 with --ammo-cqb --dynamic-movement, 7 with --ammo-cqb, "
            "else 5; 7 requires --ammo-cqb, 8 also --dynamic-movement)"
        ),
    )
    p.add_argument(
        "--prior-stance-anneal-steps",
        type=int,
        default=2_000_000,
        help="PG agent-step horizon over which upgraded 7-stance prior anneals from legacy-compatible start to PRIOR_STANCE_PROBS_7",
    )
    p.add_argument(
        "--train-ammo-cqb-bots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable CQB (7-stance melee/sidearm) scripted training bots (default: True when --ammo-cqb is set, else False; True requires --ammo-cqb)",
    )
    p.add_argument(
        "--train-auto-posture",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drive voluntary postures during training rollouts via P0 GpuBatchAutoPosture on all neural seats "
        "(learner, dual self-play, and PFSP neural opponents) and honest-view bot.last_postures on scripted-bot seats "
        "(default: False, zero behavior change when off)",
    )
    p.add_argument(
        "--vlm-tactical-coach",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Issue #423 V4 (opt-in): label keyframes of a few self-play envs with the frozen local TactiSwarm "
        "VLM student (llama-server at --vlm-coach-url) and use its per-squad coordination score as delayed, "
        "zero-sum-per-episode shaping and its radio intent as extra VQ-radio grounding targets. Labels are used "
        "when they arrive and never block the rollout. Needs --sim-backend cpu. Default off: no import, no change.",
    )
    p.add_argument("--vlm-coach-url", type=str, default="http://127.0.0.1:8092",
                   help="llama-server serving the V2 student GGUF + mmproj (see src/vlm_coach.py)")
    p.add_argument("--vlm-coach-envs", type=int, default=2, help="Envs watched by the coach (self-play envs first)")
    p.add_argument("--vlm-coach-workers", type=int, default=2, help="Concurrent student calls")
    p.add_argument("--vlm-coach-stride-s", type=float, default=2.0, help="Seconds of round between keyframes")
    p.add_argument("--vlm-coach-shaping-coef", type=float, default=0.05,
                   help="Potential scale: phi = coef * score / 10 per squad (0 disables shaping)")
    p.add_argument("--vlm-coach-radio-hold-ticks", type=int, default=20,
                   help="Ticks a labelled squad intent stays a VQ-radio grounding target (0 disables radio targets)")
    p.add_argument("--vlm-coach-shuffle-labels", action=argparse.BooleanOptionalAction, default=False,
                   help="Control arm: apply the label of a random recent keyframe instead of this one's")
    p.add_argument(
        "--use-callout-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attach optional 20-way Team Communication RFC v7 M2 callout action head (silent-bias init, inert when comms off)",
    )
    p.add_argument(
        "--team-comms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable TS_RULE_TEAM_COMMS (bit 26, RFC Team Communication v7 K2-K6, default: ON matching ts_default_mutator; pass --no-team-comms to strip bit 26): auto-enables --use-callout-head and marks checkpoint comms_trained=True",
    )
    p.add_argument(
        "--comms-voice-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_TEAM_COMMS | TS_RULE_COMMS_VOICE_ONLY (bits 26+28): disables automatic K2 contact sharing so all contact sharing flows through voice callouts",
    )
    p.add_argument(
        "--callout-ent-scale",
        type=float,
        default=0.1,
        help="Entropy coefficient multiplier for the callout action head relative to base entropy (RFC §6.5 default: 0.1)",
    )
    p.add_argument(
        "--call-listener-coef",
        type=float,
        default=0.05,
        help="Training-only auxiliary listener loss weight predicting active received callout kinds (RFC §6.5 default: 0.05)",
    )
    p.add_argument(
        "--callout-bc-coef",
        type=float,
        default=0.0,
        help="Auxiliary talking-bot callout BC weight decaying linearly to 0 by --callout-bc-decay-frac (default: 0.0)",
    )
    p.add_argument(
        "--callout-bc-decay-frac",
        type=float,
        default=0.5,
        help="Fraction of training updates over which --callout-bc-coef decays linearly to 0.0 (default: 0.5)",
    )
    p.add_argument(
        "--callout-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for callout_head/call_kind_emb/call_listener_head param group (capped at 3e-3 while --callout-bc-coef is active, 1e-3 otherwise; default: 1.0)",
    )
    p.add_argument(
        "--mixed-team",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Slice K7 mixed_team training: 1-2 learner team seats are talking/listening scripted bots (masked out of PPO loss, rotating across episodes)",
    )
    p.add_argument(
        "--mixed-team-bots",
        type=int,
        default=1,
        choices=(1, 2),
        help="Number of talking scripted bots per mixed-team squad (1 or 2, default: 1)",
    )
    p.add_argument(
        "--mixed-team-frac",
        type=float,
        default=0.5,
        help="Fraction of episodes run in mixed_team mode when --mixed-team is enabled (default: 0.5; pure-learner stats/PFSP stay clean)",
    )
    p.add_argument(
        "--he-grenades",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable TS_RULE_HE_GRENADES (bit 23, default: ON matching ts_default_mutator; pass --no-he-grenades to strip bit 23)",
    )
    p.add_argument(
        "--num-aim-deltas",
        type=int,
        default=None,
        choices=(7, 11),
        help="Policy aim_head output dimension (default: 11 if --fine-aim else 7; 11 requires --fine-aim)",
    )
    p.add_argument(
        "--prior-aim-anneal-steps",
        type=int,
        default=2_000_000,
        help="PG agent-step horizon over which upgraded 11-bin aim prior anneals from legacy-compatible start to PRIOR_AIM_PROBS_11",
    )
    p.add_argument(
        "--train-fine-aim-bots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in fine-aim (11-bin) Pool A scripted training bots (default: False keeps legacy 7-bin scripted bots exact)",
    )
    # RFC #128 C1b: Distance-invariant fp32 unit-bearing entity augmentation + surgical Stage-0 fine-aim alignment
    p.add_argument(
        "--use-unit-bearing-enc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="RFC #128 C1b: distance-invariant fp32 unit-bearing entity token augmentation ([ux, uy, b_med, b_fine], +512 params)",
    )
    p.add_argument(
        "--fine-aim-lr-mult",
        type=float,
        default=4.0,
        help="LR multiplier (with eps=1e-8) for dedicated fine_aim optimizer group (entity_encoder + aim_head) when --use-unit-bearing-enc is active (clamped to min(1e-3, mult * lr))",
    )
    p.add_argument(
        "--fine-aim-align-steps",
        type=int,
        default=0,
        help="Optional pre-PPO surgical Stage-0 fine-aim alignment steps (freezes all modules except entity_encoder + aim_head; supervises exact honest-view 11-bin visible-enemy bearing CE + non-combat KL/cosine anchor; requires --fine-aim; 0 disables)",
    )
    p.add_argument(
        "--use-local-geo-skip",
        action="store_true",
        help="Spatial R3: add zero-initialized local geometry residual skip from nav_obs into actor trunk (implies --use-nav-obs)",
    )
    p.add_argument(
        "--use-dir-move-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="RFC #120 N2 (A1): add zero-initialized ego-aligned per-direction DirectionalMoveHead residual (implies --use-nav-obs; requires --ego-move-frame)",
    )
    p.add_argument(
        "--dir-move-lr-mult",
        type=float,
        default=8.0,
        help="Dedicated optimizer LR multiplier for DirectionalMoveHead (with eps=1e-8 so zero-init out_proj wakes up cleanly without destabilizing core trunk; capped at 2e-3)",
    )
    p.add_argument(
        "--use-structured-rays",
        action="store_true",
        help="Spatial R3: use StructuredRayMLP pure-Linear 2-stage 24-ray encoder",
    )
    p.add_argument(
        "--value-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable ValueNorm on CTDECritic (default: enabled for --critic-version >= 2, disabled for v1)",
    )
    # Phase 3 Slice 3A: Pre-RL TacticalBot BC+DAgger Warmstart & Kickstart KL
    p.add_argument(
        "--bc-warmstart-steps",
        type=int,
        default=0,
        help="Pre-RL BC+DAgger warmstart agent-steps from TacticalBot (0=disabled)",
    )
    p.add_argument(
        "--bc-dagger-rounds",
        type=int,
        default=2,
        help="Number of BC+DAgger rounds during --bc-warmstart-steps",
    )
    p.add_argument(
        "--bc-label-smoothing",
        type=float,
        default=0.005,
        help="Move/aim label smoothing epsilon for BC warmstart cross-entropy (default: 0.005)",
    )
    p.add_argument(
        "--kickstart-kl",
        type=float,
        default=None,
        help="Initial forward-KL weight to frozen post-BC anchor (default: 0.0, or 0.02 with BC warmstart)",
    )
    p.add_argument(
        "--kickstart-steps",
        type=int,
        default=1_000_000,
        help="PG agent-step horizon over which --kickstart-kl decays linearly to 0",
    )
    p.add_argument(
        "--bc-actor-lr-warmup-updates",
        type=int,
        default=10,
        help="Post-warmup RL updates over which actor LR ramps 0.2x->1.0x of its 0.5x post-BC base (0.1x->0.5x of --lr)",
    )
    p.add_argument(
        "--bc-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable content-addressed BC warmstart cache (<out-dir>/bc_cache/<schema_hash>_s<seed>.pt)",
    )
    p.add_argument(
        "--bc-cache-dir",
        type=str,
        default=None,
        help="Directory for content-addressed BC cache (default: $TACTISWARM_BC_CACHE_DIR or <out-dir>/bc_cache)",
    )
    p.add_argument(
        "--bc-n-envs",
        type=int,
        default=None,
        help="Override env count for BC warmstart (default: auto 256 on CUDA for >=200k BC steps, else --n-envs)",
    )
    p.add_argument(
        "--bc-minibatch-streams",
        type=int,
        default=None,
        help="Override minibatch streams for BC warmstart (default: 160)",
    )
    # Phase 3 Slice 3B: Geodesic BFS Retake Shaping, Online Post-Plant Retake Curriculum,
    # Training-Only CTDE Flash Credit Shaping, & Multi-Scale MinGRU Initialization
    p.add_argument(
        "--retake-curriculum-prob",
        type=float,
        default=0.0,
        help="Initial probability of restoring a live post-plant armed snapshot on Red-learner episode resets; 0 disables",
    )
    p.add_argument(
        "--retake-curriculum-prob-final",
        type=float,
        default=None,
        help="Final retake-curriculum restore probability after annealing over [0, 0.75] of training "
        "(default: 0.5 * --retake-curriculum-prob so Red retains both retake defuses and pre-plant defense)",
    )
    p.add_argument(
        "--retake-bank-capacity",
        type=int,
        default=2048,
        help="Maximum ring-buffer capacity of harvested live post-plant retake snapshots",
    )
    p.add_argument(
        "--retake-bank-min-size",
        type=int,
        default=32,
        help="Minimum harvested post-plant snapshots before sampling retake restores",
    )
    p.add_argument(
        "--retake-min-red-alive",
        type=int,
        default=1,
        help="Minimum alive Red operators required to harvest a post-plant retake snapshot (default: 1; Tier 2B recommends 2)",
    )
    p.add_argument(
        "--retake-max-deficit",
        type=int,
        default=None,
        help="Maximum (blue_alive - red_alive) deficit allowed when harvesting post-plant retake snapshots (default: None=unfiltered; Tier 2B recommends 1)",
    )
    p.add_argument(
        "--retake-stratify-sites",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Maintain separate Site A / Site B sub-banks in PostPlantRetakeBank and sample 50/50",
    )
    p.add_argument(
        "--retake-preserve-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve & restore MinGRU AgentState across PostPlantRetakeBank harvest/restore with exact PPO BPTT parity (default: True)",
    )
    p.add_argument(
        "--retake-cleared-prob",
        type=float,
        default=0.0,
        help="Probability of sampling cleared-site (0 T alive, >=45%% fuse) free-defuse snapshots on retake restores "
        "of single-side envs where the learner plays Blue (CT-Defend); any number of CTs may be alive (default: 0.0)",
    )
    p.add_argument(
        "--defuse-credit-shaping",
        type=float,
        default=0.0,
        help="Training-only individual monotonic CT defuse-channeling credit scale in REW_SITE_PROG (Slice C3e); 0 disables",
    )
    p.add_argument(
        "--defuse-credit-retake-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gate --defuse-credit-shaping strictly to retake-curriculum episodes so full rounds have zero intentional-plant incentive (default: True)",
    )
    p.add_argument(
        "--use-bfs-retake",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use out-of-TSEnv sidecar geodesic BFS distance-to-site for Red retake shaping (training-only)",
    )
    p.add_argument(
        "--flash-credit-shaping",
        type=float,
        default=0.0,
        help="Training-only CTDE throw-tick flash outcome credit scale in REW_UTILITY; 0 disables",
    )
    p.add_argument(
        "--flash-credit-preset",
        type=str,
        choices=("legacy", "calibrated", "disciplined", "tactical"),
        default="legacy",
        help=(
            "Flashbang CTDE credit parameter preset ('legacy' preserves historical Slice 3B defaults; "
            "'calibrated' lifts eb_cap=2 and lowers whiff cost; 'disciplined' enables clean_eb_only=True "
            "so any friendly/self blind zeroes enemy-blind credit; 'tactical' lifts clean EB payoff while "
            "keeping clean_eb_only=True and |fb_penalty| >= 3.0 * eb_bonus)"
        ),
    )
    p.add_argument(
        "--flash-throw-cost",
        type=float,
        default=None,
        help="Optional override for compute_flash_credit_shaping throw_cost (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--flash-eb-bonus",
        type=float,
        default=None,
        help="Optional override for compute_flash_credit_shaping eb_bonus (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--flash-eb-cap",
        type=int,
        default=None,
        help="Optional override for compute_flash_credit_shaping eb_cap (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--flash-fb-penalty",
        type=float,
        default=None,
        help="Optional override for compute_flash_credit_shaping fb_penalty (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--flash-sb-penalty",
        type=float,
        default=None,
        help="Optional override for compute_flash_credit_shaping sb_penalty (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--flash-clean-eb-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for compute_flash_credit_shaping clean_eb_only (default: from --flash-credit-preset)",
    )
    p.add_argument(
        "--he-credit-shaping",
        type=float,
        default=0.0,
        help="Training-only CTDE throw-tick HE grenade outcome credit scale in REW_UTILITY (RFC explosive-grenades §5.2.4); 0 disables",
    )
    p.add_argument(
        "--he-credit-preset",
        type=str,
        choices=("legacy", "disciplined", "tactical"),
        default="legacy",
        help=(
            "HE grenade CTDE credit parameter preset ('legacy' preserves Slice C3b defaults; "
            "'disciplined' enables clean_he_only=True and raises impact breakeven; "
            "'tactical' amplifies 20-40+ HP hits while keeping clean_he_only=True and >=11.5 HP breakeven)"
        ),
    )
    p.add_argument(
        "--he-clean-he-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for compute_he_credit_shaping clean_he_only (default: from --he-credit-preset)",
    )
    p.add_argument(
        "--utility-weight",
        type=float,
        default=None,
        help="Reward weight for REW_UTILITY channel (default: 0.20 if --flash-credit-shaping > 0 or --he-credit-shaping > 0 else 0.02)",
    )
    p.add_argument(
        "--util-bc-coef",
        type=float,
        default=0.0,
        help="Auxiliary BC coefficient nudging UTIL strictly on safe Breacher-flash/Scout-HE ticks (learner heading, normalized by alive_denom; 0=off)",
    )
    p.add_argument(
        "--util-bc-decay-frac",
        type=float,
        default=0.60,
        help="Training progress fraction by which --util-bc-coef linearly decays to 0.0",
    )
    p.add_argument(
        "--util-bc-flash-safety",
        type=float,
        default=0.5,
        help="Flash safety clearance [0, 1] passed to _breacher_flashbang_mask for --util-bc-coef",
    )
    p.add_argument(
        "--multiscale-mingru",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Initialize MinGRU gate biases per-subblock across [-1.0, -4.0] for multi-scale temporal credit",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Warm-start fresh RL run at step=0 from a checkpoint's agent weights (fresh critic; mutually exclusive with --resume)",
    )
    p.add_argument(
        "--allow-arch-upgrade",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow function-preserving named-block checkpoint surgery when enabling new modules "
        "(default: True for --init-from, False for --resume)",
    )
    # Continual Transfer Slice CT-2: Precomputed Cross-Architecture Online Teacher Distillation
    p.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="Path to a frozen cross-architecture teacher checkpoint for online policy-KL & h_t latent distillation",
    )
    p.add_argument(
        "--teacher-kl-coef",
        type=float,
        default=0.04,
        help="Initial disagreement- & advantage-gated teacher forward-KL weight (default: 0.04; sets kickstart_kl=0 unless overridden)",
    )
    p.add_argument(
        "--teacher-kl-horizon-frac",
        type=float,
        default=0.25,
        help="Fraction of post-warmup updates over which teacher KL & latent alignment linearly decay to 0 (default: 0.25)",
    )
    p.add_argument(
        "--teacher-adv-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 4-quadrant disagreement & advantage gating on teacher forward-KL (default: True)",
    )
    p.add_argument(
        "--teacher-latent-coef",
        type=float,
        default=0.10,
        help="Initial decaying cosine alignment weight for h_t toward sg(h_teacher) over alive ticks (default: 0.10)",
    )
    p.add_argument(
        "--teacher-baseline-wr",
        type=float,
        default=None,
        help="Optional teacher new-mechanics baseline win rate for +2pp early competence release "
        "(auto-evaluated at startup when omitted and --eval-every > 0)",
    )
    p.add_argument(
        "--gpu-lock",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Serialize GPU execution via flock before starting training (env TACTISWARM_GPU_LOCK, default ~/.cache/swe-compose-gpu.lock)",
    )
    p.add_argument(
        "--gpu-lock-file",
        type=str,
        default=None,
        help="Override GPU flock lockfile path when --gpu-lock is enabled",
    )
    # Behavioral Realism & Anti-Exploit Mechanics (RFC #32, Slice R3)
    p.add_argument(
        "--realism-rules",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_TACTICAL_REALISM (bit 12) in training, BC warmstart, retake harvesting, and eval",
    )
    p.add_argument(
        "--use-prior-kl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Prior-Anchored Masked KL regularization (RFC #32 A1) instead of uniform Shannon entropy "
        "(default: True when --realism-rules is set, else False)",
    )
    p.add_argument(
        "--caps-coef",
        type=float,
        default=None,
        help="Event-gated symmetric stop-grad CAPS smoothness penalty weight (RFC #32 A2; "
        "default: 0.02 when --realism-rules is set, else 0.0)",
    )
    p.add_argument(
        "--caps-stance-weight",
        type=float,
        default=0.25,
        help="Relative weight of mask-safe stance-head CAPS smoothness term inside compute_event_gated_caps_loss (>= 0.0; 0 disables)",
    )
    # Continual Transfer Slices CT-3 & CT-4: WorldCore v1 & Multimodal Sense Onboarding
    p.add_argument(
        "--use-world-core",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Build TactiSwarmAgent on WorldCore v1 modular stem bank & canonical 32d ActionEncoder (auto-enabled by multimodal stems)",
    )
    p.add_argument(
        "--use-audio-stem",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attach zero-gated binaural AudioEnvelopeStem (2x32 -> 128d, 10,944 + 128 params) on WorldCore",
    )
    p.add_argument(
        "--use-pixel-stem",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attach NanoPatchPixelStem (64x64x3 Honest-View patch-major -> 16 tokens) + ZeroGatedVisualCrossAttention on WorldCore",
    )
    p.add_argument(
        "--visual-refresh-stride",
        type=int,
        default=1,
        help="Staggered visual refresh stride (1 = 20 Hz every tick; 5 = per-agent staggered refresh B_vis=1/tick)",
    )
    p.add_argument(
        "--align-new-stems-steps",
        type=int,
        default=0,
        help="Stage-A self-supervised cross-modal JEPA alignment budget in learner agent-steps with core & policy frozen (recommended: 250000; 0 disables)",
    )
    p.add_argument(
        "--align-sensor-drop-prob",
        type=float,
        default=0.5,
        help="Post-encoder ray & visible enemy/sound token dropout probability during Stage-A sense onboarding (default: 0.5)",
    )
    p.add_argument(
        "--align-lr",
        type=float,
        default=1e-3,
        help="Learning rate for Stage-A stem-only alignment optimizer (default: 1e-3)",
    )
    # Continual Transfer Slice CT-5: WorldReplayBank Consolidation & Plasticity Maintenance
    p.add_argument(
        "--replay-bank",
        type=str,
        default=None,
        help="Path to a saved WorldReplayBank (.npz) for periodic pure-device replay consolidation",
    )
    p.add_argument(
        "--save-replay-bank",
        type=str,
        default=None,
        help="Optional output path (.npz) to harvest and save a WorldReplayBank from the trained agent at run end",
    )
    p.add_argument(
        "--replay-bank-chunks",
        type=int,
        default=DEFAULT_REPLAY_CHUNKS,
        help="Number of contiguous trajectory chunks to harvest when --save-replay-bank is set (default: 128)",
    )
    p.add_argument(
        "--replay-bank-chunk-len",
        type=int,
        default=DEFAULT_REPLAY_CHUNK_LEN,
        help="Ticks per harvested replay chunk when --save-replay-bank is set (default: 128)",
    )
    p.add_argument(
        "--replay-consolidation-every",
        type=int,
        default=4,
        help="Run one pure-device WorldReplayBank consolidation step every K PPO updates (default: 4 = 25%% cadence)",
    )
    p.add_argument(
        "--replay-consolidation-coef",
        type=float,
        default=0.10,
        help="Global loss scale for WorldReplayBank replay consolidation (0 disables; default: 0.10)",
    )
    p.add_argument(
        "--replay-batch-size",
        type=int,
        default=8,
        help="Number of trajectory chunks sampled per game during each replay consolidation step (default: 8)",
    )
    p.add_argument(
        "--ctx-align-coef",
        type=float,
        default=0.50,
        help="Weight on L_ctx_align = ||z_phys - sg(z_phys^T)||^2 + ||z_social - sg(z_social^T)||^2 inside replay consolidation",
    )
    p.add_argument(
        "--row-norm-hinge-coef",
        type=float,
        default=0.0,
        help="Soft quadratic row-norm hinge penalty weight strictly above --row-norm-hinge-ratio * initial max row norm (0 disables)",
    )
    p.add_argument(
        "--row-norm-hinge-ratio",
        type=float,
        default=1.25,
        help="Initial max row-norm multiplier above which soft hinge penalty activates (default: 1.25)",
    )
    p.add_argument(
        "--replay-harvest-envs",
        type=int,
        default=DEFAULT_REPLAY_HARVEST_ENVS,
        help=(
            "Max parallel envs for the end-of-run --save-replay-bank harvest, also capped by --n-envs and "
            f"by the envs needed for --replay-bank-chunks (default: {DEFAULT_REPLAY_HARVEST_ENVS})"
        ),
    )
    p.add_argument(
        "--dormant-eval-every",
        type=int,
        default=DEFAULT_DORMANT_EVAL_EVERY,
        help=(
            "Measure dormant_frac_core on update 1, every N updates and the final update; other updates "
            "repeat the last finite measurement in metrics.jsonl (1 = every update; "
            f"default: {DEFAULT_DORMANT_EVAL_EVERY})"
        ),
    )
    return p


BC_CACHE_DIR_ENV = "TACTISWARM_BC_CACHE_DIR"


def resolve_fine_aim_args(args: argparse.Namespace) -> tuple[bool, int, int, bool]:
    """Resolve and validate RFC #128 C1a fine-aim CLI options.

    Returns ``(fine_aim, num_aim_deltas, prior_aim_anneal_steps, train_fine_aim_bots)``.
    """
    fine_aim = bool(getattr(args, "fine_aim", False))
    raw_num_aim = getattr(args, "num_aim_deltas", None)
    if raw_num_aim is None:
        num_aim_deltas = int(NUM_AIM_DELTAS_FINE) if fine_aim else int(NUM_AIM_DELTAS)
    else:
        num_aim_deltas = int(raw_num_aim)
        if num_aim_deltas not in (int(NUM_AIM_DELTAS), int(NUM_AIM_DELTAS_FINE)):
            raise ValueError(
                f"--num-aim-deltas must be {NUM_AIM_DELTAS} or {NUM_AIM_DELTAS_FINE}, got {num_aim_deltas}"
            )
    if num_aim_deltas == int(NUM_AIM_DELTAS_FINE) and not fine_aim:
        raise ValueError(
            "--num-aim-deltas 11 requires --fine-aim so sim enables TS_RULE_FINE_AIM"
        )
    raw_anneal = getattr(args, "prior_aim_anneal_steps", 2_000_000)
    prior_aim_anneal_steps = 2_000_000 if raw_anneal is None else int(raw_anneal)
    if prior_aim_anneal_steps < 0:
        raise ValueError(
            f"--prior-aim-anneal-steps must be >= 0, got {prior_aim_anneal_steps}"
        )
    train_fine_aim_bots = bool(getattr(args, "train_fine_aim_bots", False))
    if train_fine_aim_bots and not fine_aim:
        raise ValueError(
            "--train-fine-aim-bots requires --fine-aim so scripted bots' fine bins (7..10) are active in sim"
        )
    return fine_aim, num_aim_deltas, prior_aim_anneal_steps, train_fine_aim_bots


def resolve_ammo_cqb_args(args: argparse.Namespace) -> tuple[bool, int, int, bool]:
    """Resolve and validate RFC #128 C3 ammo-CQB CLI options.

    Returns ``(ammo_cqb, num_stance_acts, prior_stance_anneal_steps, train_ammo_cqb_bots)``.
    """
    ammo_cqb = bool(getattr(args, "ammo_cqb", False))
    dynamic_movement = bool(getattr(args, "dynamic_movement", False))
    raw_num_stance = getattr(args, "num_stance_acts", None)
    if raw_num_stance is None:
        if dynamic_movement and ammo_cqb:
            num_stance_acts = int(NUM_STANCE_ACTS_DYN)
        else:
            num_stance_acts = int(NUM_STANCE_ACTS_CQB) if ammo_cqb else int(NUM_STANCE_ACTS)
    else:
        num_stance_acts = int(raw_num_stance)
        if num_stance_acts not in (int(NUM_STANCE_ACTS), int(NUM_STANCE_ACTS_CQB), int(NUM_STANCE_ACTS_DYN)):
            raise ValueError(
                f"--num-stance-acts must be {NUM_STANCE_ACTS}, {NUM_STANCE_ACTS_CQB} or {NUM_STANCE_ACTS_DYN}, "
                f"got {num_stance_acts}"
            )
    if num_stance_acts >= int(NUM_STANCE_ACTS_CQB) and not ammo_cqb:
        raise ValueError(
            f"--num-stance-acts {num_stance_acts} requires --ammo-cqb so sim enables TS_RULE_AMMO_CQB"
        )
    if num_stance_acts == int(NUM_STANCE_ACTS_DYN) and not dynamic_movement:
        raise ValueError(
            "--num-stance-acts 8 requires --dynamic-movement so sim enables TS_RULE_DYNAMIC_MOVEMENT (EVADE)"
        )
    raw_anneal = getattr(args, "prior_stance_anneal_steps", 2_000_000)
    prior_stance_anneal_steps = 2_000_000 if raw_anneal is None else int(raw_anneal)
    if prior_stance_anneal_steps < 0:
        raise ValueError(
            f"--prior-stance-anneal-steps must be >= 0, got {prior_stance_anneal_steps}"
        )
    raw_train_bots = getattr(args, "train_ammo_cqb_bots", None)
    train_ammo_cqb_bots = bool(ammo_cqb) if raw_train_bots is None else bool(raw_train_bots)
    if train_ammo_cqb_bots and not ammo_cqb:
        raise ValueError(
            "--train-ammo-cqb-bots requires --ammo-cqb so scripted bots' CQB stances (5..6) are active in sim"
        )
    return ammo_cqb, num_stance_acts, prior_stance_anneal_steps, train_ammo_cqb_bots


def resolve_bc_cache_dir(raw_cache_dir: str | Path | None, out_dir: str | Path) -> Path:
    """Resolve BC cache dir: explicit CLI flag > $TACTISWARM_BC_CACHE_DIR > <out_dir>/bc_cache."""
    explicit = str(raw_cache_dir).strip() if raw_cache_dir is not None else ""
    if explicit:
        return Path(explicit).expanduser()
    env_dir = os.environ.get(BC_CACHE_DIR_ENV, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(out_dir) / "bc_cache"


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev_arg)


def collect_pyramid_decoder_params(agent: TactiSwarmAgent) -> list[nn.Parameter]:
    """Collect export-strippable pyramid & counterfactual supervision decoder parameters."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for mod_name in ("horizon_pyramid_decoders", "macro_cf_decoders"):
        mod = getattr(agent, mod_name, None)
        if mod is None:
            continue
        for p in mod.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                params.append(p)
    return params


def split_agent_param_groups(
    agent: TactiSwarmAgent,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split ``agent`` parameters into disjoint ``(core_params, jepa_params, radio_params)`` lists.

    Clipping each submodule independently prevents auxiliary JEPA or VQ-Radio gradient spikes
    from crushing shared backbone / actor PPO gradients. Export-strippable pyramid decoders
    are excluded from both ``core_params`` and ``jepa_params`` so they clip in their own group
    via :func:`collect_pyramid_decoder_params`.
    """
    jepa_params = list(agent.jepa.parameters()) if getattr(agent, "jepa", None) is not None else []
    if getattr(agent, "spatial_wm", None) is not None:
        jepa_params = jepa_params + list(agent.spatial_wm.parameters())
    radio_params = list(agent.vq_radio.parameters()) if getattr(agent, "vq_radio", None) is not None else []
    if getattr(agent, "macro_radio", None) is not None:
        radio_params = radio_params + list(agent.macro_radio.parameters())
    pyr_dec_ids = {id(p) for p in collect_pyramid_decoder_params(agent)}
    aux_ids = {id(p) for p in jepa_params} | {id(p) for p in radio_params} | pyr_dec_ids
    core_params = [p for p in agent.parameters() if id(p) not in aux_ids]
    return core_params, jepa_params, radio_params


_CLIP_GROUP_IDX_CACHE: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}


@torch.no_grad()
def clip_disjoint_grad_norms_(
    param_groups: Sequence[Sequence[nn.Parameter]],
    max_norm: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Clip L2 gradient norms independently per disjoint parameter group with zero host sync.

    Uses batched ``torch._foreach_norm`` + ``scatter_add_`` + ``torch._foreach_mul_`` and
    returns a 1-D float32 tensor ``(len(param_groups),)`` of pre-clip L2 norms on device.
    """
    n_groups = len(param_groups)
    device: torch.device | None = None
    grads: list[torch.Tensor] = []
    counts: list[int] = []
    for group in param_groups:
        c = 0
        for p in group:
            if device is None:
                device = p.device
            if p.grad is not None:
                grads.append(p.grad)
                c += 1
        counts.append(c)

    if device is None:
        device = torch.device("cpu")
    if not grads:
        return torch.zeros((n_groups,), dtype=torch.float32, device=device)

    cache_key = (device, tuple(counts))
    group_idx_t = _CLIP_GROUP_IDX_CACHE.get(cache_key)
    if group_idx_t is None:
        idx_list: list[int] = []
        for g_i, c in enumerate(counts):
            if c > 0:
                idx_list.extend([g_i] * c)
        group_idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
        if len(_CLIP_GROUP_IDX_CACHE) > 64:
            _CLIP_GROUP_IDX_CACHE.clear()
        _CLIP_GROUP_IDX_CACHE[cache_key] = group_idx_t

    per_grad_norms = torch.stack(torch._foreach_norm(grads, 2.0)).to(torch.float32)
    sq_sums = torch.zeros((n_groups,), dtype=torch.float32, device=device)
    sq_sums.scatter_add_(0, group_idx_t, per_grad_norms.pow(2))
    total_norms = torch.sqrt(sq_sums)

    clip_coefs = (float(max_norm) / (total_norms + float(eps))).clamp_max(1.0)
    per_grad_scales = clip_coefs.index_select(0, group_idx_t)
    torch._foreach_mul_(grads, list(per_grad_scales.unbind(0)))
    return total_norms


def collect_r4_unbraked_params(agent: TactiSwarmAgent) -> list[nn.Parameter]:
    """Collect new Phase R4 / macro parameters that must stay unbraked under KL-adaptive LR.

    Includes ``slam_encoder``, ``spatial_mem``, ``macro_manager``, ``macro_mingru``
    (including WorldCore's ``world_core.macro_mingru``), ``macro_cf_planner``, and
    ``horizon_pyramid_bottleneck`` encoder/summary heads — while keeping
    ``horizon_pyramid_bottleneck.to_actor`` in ``core_params`` under KL-adaptive LR braking.
    """
    mods: list[nn.Module | None] = [
        getattr(agent, "slam_encoder", None),
        getattr(agent, "spatial_mem", None),
        getattr(agent, "macro_manager", None),
        getattr(agent, "macro_mingru", None),
        getattr(agent, "macro_cf_planner", None),
    ]
    wc = getattr(agent, "world_core", None)
    if wc is not None:
        mods.append(getattr(wc, "macro_mingru", None))
    pb = getattr(agent, "horizon_pyramid_bottleneck", None)
    pb_actor_ids = (
        {id(p) for p in pb.to_actor.parameters()}
        if (pb is not None and getattr(pb, "to_actor", None) is not None)
        else set()
    )
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for mod in mods:
        if mod is None:
            continue
        for p in mod.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                params.append(p)
    if pb is not None:
        for p in pb.parameters():
            pid = id(p)
            if pid not in seen and pid not in pb_actor_ids:
                seen.add(pid)
                params.append(p)
    return params


def _clone_agent_state(st: AgentState) -> AgentState:
    return AgentState(
        **{
            f.name: (v.detach().clone() if v is not None else None)
            for f in dataclass_fields(st)
            for v in (getattr(st, f.name),)
        }
    )


def _copy_agent_state_(dst: AgentState, src: AgentState) -> None:
    for f in dataclass_fields(dst):
        d_val = getattr(dst, f.name)
        s_val = getattr(src, f.name)
        if d_val is not None and s_val is not None:
            d_val.copy_(s_val)


def _index_select_agent_state(st: AgentState, idx: torch.Tensor) -> AgentState:
    return AgentState(
        **{
            f.name: (v.index_select(0, idx) if v is not None else None)
            for f in dataclass_fields(st)
            for v in (getattr(st, f.name),)
        }
    )


def _index_copy_agent_state_(dst: AgentState, idx: torch.Tensor, src: AgentState) -> None:
    for f in dataclass_fields(dst):
        d_val = getattr(dst, f.name)
        s_val = getattr(src, f.name)
        if d_val is not None and s_val is not None:
            d_val.index_copy_(0, idx, s_val.to(dtype=d_val.dtype))


def _clone_radio_bus(bus: RadioBusState) -> RadioBusState:
    return RadioBusState(
        prev_emb=bus.prev_emb.detach().clone(),
        prev_id=bus.prev_id.detach().clone(),
        prev_xy=bus.prev_xy.detach().clone(),
        prev_alive=bus.prev_alive.detach().clone(),
        prev_team=bus.prev_team.detach().clone(),
        has_prev=bus.has_prev.detach().clone(),
    )


def _copy_radio_bus_(dst: RadioBusState, src: RadioBusState) -> None:
    dst.prev_emb.copy_(src.prev_emb)
    dst.prev_id.copy_(src.prev_id)
    dst.prev_xy.copy_(src.prev_xy)
    dst.prev_alive.copy_(src.prev_alive)
    dst.prev_team.copy_(src.prev_team)
    dst.has_prev.copy_(src.has_prev)


def _clone_macro_radio_bus(bus: MacroRadioBusState) -> MacroRadioBusState:
    return MacroRadioBusState(
        latched_emb=bus.latched_emb.detach().clone(),
        latched_code=bus.latched_code.detach().clone(),
        latched_xy=bus.latched_xy.detach().clone(),
        latched_alive=bus.latched_alive.detach().clone(),
        latched_team=bus.latched_team.detach().clone(),
        timer=bus.timer.detach().clone(),
        has_prev=bus.has_prev.detach().clone(),
    )


def _copy_macro_radio_bus_(dst: MacroRadioBusState, src: MacroRadioBusState) -> None:
    dst.latched_emb.copy_(src.latched_emb)
    dst.latched_code.copy_(src.latched_code)
    dst.latched_xy.copy_(src.latched_xy)
    dst.latched_alive.copy_(src.latched_alive)
    dst.latched_team.copy_(src.latched_team)
    dst.timer.copy_(src.timer)
    dst.has_prev.copy_(src.has_prev)


def _build_macro_ctx_tensor(
    *,
    z_macro: torch.Tensor | None,
    macro_option: torch.Tensor | None,
    use_macro_mingru: bool,
    macro_dim: int,
    use_macro_manager: bool,
    lead_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Assemble detached ``(*lead_shape, macro_ctx_dim)`` fp32 context for ``CTDECritic``."""
    parts: list[torch.Tensor] = []
    if use_macro_mingru:
        if z_macro is not None:
            parts.append(z_macro.detach().float())
        else:
            parts.append(torch.zeros((*lead_shape, int(macro_dim)), dtype=torch.float32, device=device))
    if use_macro_manager:
        if macro_option is not None:
            parts.append(
                F.one_hot(macro_option.long().clamp(0, MACRO_NUM_OPTIONS - 1), MACRO_NUM_OPTIONS).to(torch.float32)
            )
        else:
            parts.append(torch.zeros((*lead_shape, MACRO_NUM_OPTIONS), dtype=torch.float32, device=device))
    if not parts:
        return torch.zeros((*lead_shape, 0), dtype=torch.float32, device=device)
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=-1)


def upgrade_agent_for_voice_film(
    agent: TactiSwarmAgent,
    device: torch.device | str,
) -> TactiSwarmAgent:
    """Upgrade a non-FiLM ``TactiSwarmAgent`` to ``use_voice_film=True`` with bit-identical base weights."""
    if agent.use_voice_film:
        return agent
    upgraded = upgrade_agent_checkpoint(agent, {"use_voice_film": True}, device=device)
    assert isinstance(upgraded, TactiSwarmAgent)
    return upgraded


def _build_voice_film_meta(
    hypernet: Any,
    vf_metrics: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    backend = str(getattr(args, "voice_encoder", "offline"))
    model_name = str(getattr(args, "voice_encoder_model", "qwen3-embedding:0.6b-q8_0"))
    if hasattr(hypernet, "config_dict"):
        hypernet_cfg = hypernet.config_dict()
    else:
        ffn_dim = int(getattr(hypernet, "ffn_dim", hypernet.ffn[0].out_features))
        hypernet_cfg = {
            "text_dim": int(hypernet.text_dim),
            "tactic_dim": int(hypernet.tactic_dim),
            "num_queries": int(hypernet.num_queries),
            "num_heads": int(hypernet.num_heads),
            "ffn_dim": ffn_dim,
            "legacy_norms": bool(getattr(hypernet, "legacy_norms", False)),
        }
    return {
        "voice_hypernet_state_dict": {k: v.detach().cpu() for k, v in hypernet.state_dict().items()},
        "voice_hypernet_config": hypernet_cfg,
        "voice_encoder_backend": backend,
        "voice_encoder_model": model_name if backend == "ollama" else "",
        "voice_film_metrics": vf_metrics,
    }


def _attach_voice_film_to_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    args: argparse.Namespace,
    *,
    agent_override: TactiSwarmAgent | None = None,
    critic_override: CTDECritic | None = None,
    pretrained_source: tuple[TactiSwarmAgent, dict[str, Any]] | None = None,
) -> tuple[TactiSwarmAgent, dict[str, Any], dict[str, Any]]:
    """Train (or copy) a frozen-backbone Voice-FiLM adapter onto a checkpoint and re-save atomically."""
    ckpt = load_checkpoint(ckpt_path, device=device, load_critic=(critic_override is None))
    target_agent = agent_override if agent_override is not None else ckpt["agent"]
    target_critic = critic_override if critic_override is not None else ckpt["critic"]
    if not target_agent.use_voice_film:
        target_agent = upgrade_agent_for_voice_film(target_agent, device=device)

    if pretrained_source is not None:
        src_agent, vf_meta = pretrained_source
        src_sd = src_agent.state_dict()
        dst_sd = target_agent.state_dict()
        for k, v in src_sd.items():
            if k.startswith("voice_film_"):
                dst_sd[k] = v.to(device=dst_sd[k].device, dtype=dst_sd[k].dtype)
        target_agent.load_state_dict(dst_sd, strict=True)
        vf_metrics = dict(vf_meta.get("voice_film_metrics", {}))
    else:
        from src.voice_to_weights import train_voice_film_adapter

        hypernet, vf_metrics = train_voice_film_adapter(
            target_agent,
            device=device,
            backend=str(getattr(args, "voice_encoder", "offline")),
            model=str(getattr(args, "voice_encoder_model", "qwen3-embedding:0.6b-q8_0")),
            steps=int(getattr(args, "voice_film_steps", 0)),
            rollout_envs=int(getattr(args, "voice_rollout_envs", 24)),
            rollout_ticks=int(getattr(args, "voice_rollout_ticks", 128)),
            seed=int(args.seed) + 404,
            preset_id=int(args.preset),
        )
        vf_meta = _build_voice_film_meta(hypernet, vf_metrics, args)

    meta = dict(ckpt.get("meta") or {})
    meta.update(vf_meta)
    save_checkpoint(
        ckpt_path,
        agent=target_agent,
        critic=target_critic,
        config=ckpt.get("train_config") or vars(args),
        step=int(ckpt["step"]),
        meta=meta,
    )
    return target_agent, vf_meta, vf_metrics


def train(args: argparse.Namespace) -> dict[str, Any]:
    t_train_entry = time.perf_counter()
    prev_omp_threads = int(ts_get_max_threads())
    omp_arg = int(getattr(args, "omp_threads", 0) or 0)
    if omp_arg > 0:
        target_omp = omp_arg
    else:
        env_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
        if env_omp.isdigit() and int(env_omp) > 0:
            target_omp = int(env_omp)
        else:
            target_omp = min(8, max(1, os.cpu_count() or 1))
    ts_set_num_threads(target_omp)

    env: Any = None
    ldcb: Any = None
    async_eval_worker: _AsyncEvalWorker | None = None
    bot_pool: ScriptedBotPool | None = None
    vlm_coach_hooks: Any = None
    try:
        sem_h_grad_scale_f = float(getattr(args, "semantic_h_grad_scale", 0.2))
        if not math.isfinite(sem_h_grad_scale_f) or sem_h_grad_scale_f < 0.0:
            raise ValueError(
                f"--semantic-h-grad-scale must be finite and >= 0.0, got {sem_h_grad_scale_f}"
            )
        init_from_arg = getattr(args, "init_from", None)
        if args.resume and init_from_arg:
            raise ValueError("--resume and --init-from are mutually exclusive")
        bc_warmstart_steps_early = max(0, int(getattr(args, "bc_warmstart_steps", 0) or 0))
        if init_from_arg and bc_warmstart_steps_early > 0:
            raise ValueError(
                "--init-from cannot be combined with --bc-warmstart-steps > 0; "
                "omit --bc-warmstart-steps when warm-starting from an existing checkpoint"
            )
        bc_n_envs_arg = getattr(args, "bc_n_envs", None)
        if bc_n_envs_arg is not None and int(bc_n_envs_arg) <= 0:
            raise ValueError(f"--bc-n-envs must be > 0, got {bc_n_envs_arg}")
        bc_mb_streams_arg = getattr(args, "bc_minibatch_streams", None)
        if bc_mb_streams_arg is not None and int(bc_mb_streams_arg) <= 0:
            raise ValueError(f"--bc-minibatch-streams must be > 0, got {bc_mb_streams_arg}")
        device = _resolve_device(args.device)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)

        run_dir = Path(args.out_dir) / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.jsonl"

        # Build initial mutator specs (one per env)
        realism_rules_active = bool(getattr(args, "realism_rules", False))
        use_prior_kl_arg = getattr(args, "use_prior_kl", None)
        use_prior_kl_static = realism_rules_active if use_prior_kl_arg is None else bool(use_prior_kl_arg)
        caps_coef_arg = getattr(args, "caps_coef", None)
        caps_coef_f = (
            (0.02 if realism_rules_active else 0.0)
            if caps_coef_arg is None
            else max(0.0, float(caps_coef_arg))
        )
        caps_stance_weight_f = float(getattr(args, "caps_stance_weight", 0.25))
        if not math.isfinite(caps_stance_weight_f) or caps_stance_weight_f < 0.0:
            raise ValueError(
                f"--caps-stance-weight must be finite and >= 0.0, got {caps_stance_weight_f}"
            )
        approach_shaping_mode = str(getattr(args, "approach_shaping_mode", "euclidean")).strip().lower()
        if approach_shaping_mode not in ("euclidean", "geodesic_pbrs"):
            raise ValueError(
                f"--approach-shaping-mode must be 'euclidean' or 'geodesic_pbrs', got {approach_shaping_mode!r}"
            )
        t3_osc_penalty = float(getattr(args, "t3_osc_penalty", 0.0) or 0.0)
        if not math.isfinite(t3_osc_penalty) or t3_osc_penalty < 0.0:
            raise ValueError(f"--t3-osc-penalty must be a finite value >= 0, got {t3_osc_penalty!r}")
        life_value_raw = getattr(args, "life_value", 0.0)
        life_value = validate_life_value(
            0.0 if life_value_raw is None else life_value_raw,
            getattr(args, "combat_weight", None),
        )
        util_bc_coef_init = float(getattr(args, "util_bc_coef", 0.0) or 0.0)
        if not math.isfinite(util_bc_coef_init) or util_bc_coef_init < 0.0:
            raise ValueError(f"--util-bc-coef must be finite and >= 0.0, got {util_bc_coef_init!r}")
        util_bc_decay_frac = float(getattr(args, "util_bc_decay_frac", 0.60))
        if not math.isfinite(util_bc_decay_frac) or not (0.0 < util_bc_decay_frac <= 1.0):
            raise ValueError(
                f"--util-bc-decay-frac must be finite and in (0, 1], got {util_bc_decay_frac!r}"
            )
        util_bc_flash_safety = float(getattr(args, "util_bc_flash_safety", 0.5))
        if not math.isfinite(util_bc_flash_safety) or not (0.0 <= util_bc_flash_safety <= 1.0):
            raise ValueError(
                f"--util-bc-flash-safety must be finite and in [0, 1], got {util_bc_flash_safety!r}"
            )
        use_util_bc_static = bool(util_bc_coef_init > 0.0)

        map_pool = str(getattr(args, "map_pool", "classic"))
        map_id_arg = getattr(args, "map_id", None)
        balanced_spawns = bool(getattr(args, "balanced_spawns", False))
        live_swept_nav_arg = bool(getattr(args, "live_swept_nav", False))
        legacy_defuse_arg = bool(getattr(args, "legacy_defuse", False))
        legacy_acoustics_arg = bool(getattr(args, "legacy_acoustics", False))
        legacy_flash_arg = bool(getattr(args, "legacy_flash", False))
        smooth_nav_arg = bool(getattr(args, "smooth_nav", False))
        smoke_cqb_los_arg = bool(getattr(args, "smoke_cqb_los", False))
        he_grenades_arg = bool(getattr(args, "he_grenades", True))
        dynamic_movement_arg = bool(getattr(args, "dynamic_movement", False))
        (
            fine_aim_arg,
            num_aim_deltas_arg,
            prior_aim_anneal_steps_resolved,
            train_fine_aim_bots_arg,
        ) = resolve_fine_aim_args(args)
        (
            ammo_cqb_arg,
            num_stance_acts_arg,
            prior_stance_anneal_steps_resolved,
            train_ammo_cqb_bots_arg,
        ) = resolve_ammo_cqb_args(args)
        use_unit_bearing_enc_arg = bool(getattr(args, "use_unit_bearing_enc", False))
        comms_voice_only_arg = bool(getattr(args, "comms_voice_only", False))
        team_comms_arg = bool(getattr(args, "team_comms", False)) or comms_voice_only_arg
        use_callout_head_arg = bool(getattr(args, "use_callout_head", False)) or team_comms_arg
        callout_ent_scale_f = float(getattr(args, "callout_ent_scale", 0.1))
        call_listener_coef_f = float(getattr(args, "call_listener_coef", 0.05))
        callout_bc_coef_init = max(0.0, float(getattr(args, "callout_bc_coef", 0.0)))
        callout_bc_decay_frac = max(0.0, min(1.0, float(getattr(args, "callout_bc_decay_frac", 0.5))))
        callout_lr_mult = max(0.0, float(getattr(args, "callout_lr_mult", 1.0)))
        fine_aim_lr_mult = float(getattr(args, "fine_aim_lr_mult", 4.0))
        if not math.isfinite(fine_aim_lr_mult) or fine_aim_lr_mult < 0.0:
            raise ValueError(f"--fine-aim-lr-mult must be finite and >= 0.0, got {fine_aim_lr_mult}")
        fine_aim_align_steps = int(getattr(args, "fine_aim_align_steps", 0) or 0)
        if fine_aim_align_steps < 0:
            raise ValueError(f"--fine-aim-align-steps must be >= 0, got {fine_aim_align_steps}")
        if fine_aim_align_steps > 0 and int(num_aim_deltas_arg) != int(NUM_AIM_DELTAS_FINE):
            raise ValueError(
                f"--fine-aim-align-steps > 0 requires 11-bin --fine-aim (num_aim_deltas={NUM_AIM_DELTAS_FINE}), "
                f"got num_aim_deltas={num_aim_deltas_arg}"
            )
        base_rule_flags = (
            (int(RULE_BALANCED_SPAWNS) if balanced_spawns else 0)
            | (int(RULE_TACTICAL_REALISM) if realism_rules_active else 0)
            | (int(RULE_LIVE_SWEPT_NAV) if live_swept_nav_arg else 0)
            | (int(RULE_LEGACY_DEFUSE) if legacy_defuse_arg else 0)
            | (int(RULE_LEGACY_ACOUSTICS) if legacy_acoustics_arg else 0)
            | (int(RULE_LEGACY_FLASH) if legacy_flash_arg else 0)
            | (int(RULE_SMOOTH_NAV) if smooth_nav_arg else 0)
            | (int(RULE_FINE_AIM) if fine_aim_arg else 0)
            | (int(RULE_SMOKE_CQB_LOS) if smoke_cqb_los_arg else 0)
            | (int(RULE_AMMO_CQB) if ammo_cqb_arg else 0)
            | (int(RULE_DYNAMIC_MOVEMENT) if dynamic_movement_arg else 0)
            | (int(RULE_TEAM_COMMS) if team_comms_arg else 0)
            | (int(RULE_COMMS_VOICE_ONLY) if comms_voice_only_arg else 0)
        )
        rule_flags_or = base_rule_flags
        # Clear any default-ON rule bit whose CLI switch is False so --no-* flags
        # actually disable the rule and train_config/model heads stay consistent with the env.
        base_rule_flags_clear = (
            (0 if balanced_spawns else int(RULE_BALANCED_SPAWNS))
            | (0 if realism_rules_active else int(RULE_TACTICAL_REALISM))
            | (0 if live_swept_nav_arg else int(RULE_LIVE_SWEPT_NAV))
            | (0 if smooth_nav_arg else int(RULE_SMOOTH_NAV))
            | (0 if fine_aim_arg else int(RULE_FINE_AIM))
            | (0 if smoke_cqb_los_arg else int(RULE_SMOKE_CQB_LOS))
            | (0 if ammo_cqb_arg else int(RULE_AMMO_CQB))
            | (0 if he_grenades_arg else int(RULE_HE_GRENADES))
            | (0 if team_comms_arg else int(RULE_TEAM_COMMS))
        )
        resolved_rule_flags = (int(DEFAULT_RULE_FLAGS) | int(rule_flags_or)) & ~int(base_rule_flags_clear)
        map_kw: dict[str, Any] = {}
        if map_pool != "classic" or map_id_arg is not None:
            map_kw["map_pool"] = map_pool
            map_kw["map_id"] = map_id_arg
        if base_rule_flags:
            map_kw["rule_flags_or"] = base_rule_flags
        if base_rule_flags_clear:
            map_kw["rule_flags_clear"] = base_rule_flags_clear
        init_specs = [
            sample_mutator_spec(
                args.preset,
                rng,
                mutator_mix=args.mutator_mix,
                fixed_map_seed=args.fixed_map_seed,
                **map_kw,
            )
            for _ in range(args.n_envs)
        ]
        sim_backend = str(getattr(args, "sim_backend", "cpu")).strip().lower()
        if sim_backend not in ("cpu", "cuda"):
            raise ValueError(f"--sim-backend must be 'cpu' or 'cuda', got {sim_backend!r}")
        use_cuda_sim = sim_backend == "cuda"
        if use_cuda_sim and bool(getattr(args, "vlm_tactical_coach", False)):
            raise ValueError("--vlm-tactical-coach needs --sim-backend cpu (it reads per-env render snapshots)")
        if use_cuda_sim:
            if device.type != "cuda":
                raise ValueError(f"--sim-backend cuda requires a CUDA device, got device={device}")
            from sim.cuda_env import TactiSwarmCudaVecEnv

            env = TactiSwarmCudaVecEnv(
                n_envs=args.n_envs,
                preset_id=args.preset,
                seed=args.seed,
                auto_reset=False,
                specs=init_specs,
                device=device,
            )
        else:
            env = TactiSwarmVecEnv(
                n_envs=args.n_envs,
                preset_id=args.preset,
                seed=args.seed,
                auto_reset=False,
                specs=init_specs,
            )
        team_size = env.team_size
        n_envs = env.n_envs
        n_active = 2 * team_size

        # Uniform-squad learner layout:
        #   - self_play:        all n_envs are dual-team (2*n_envs squads of team_size).
        #   - pfsp_partitioned: fixed contiguous 3-pool layout:
        #       Pool A [0, e_snap0)       : scripted bots (n_scr_b Blue + n_scr_r Red)
        #       Pool B [e_snap0, e_dual0) : SLOT_SNAP_0 (n_snap_b Blue + n_snap_r Red; scripted during warmup/drain)
        #       Pool C [e_dual0, n_envs)  : dual-team live self-play (2*n_dual squads: Blue + Red per env)
        #   - legacy pfsp/scripted_mix: single-team dynamic layout (half_envs Blue + remainder Red).
        symmetric_self_play = args.opponent == "self_play"
        pfsp_partitioned = bool(getattr(args, "pfsp_partitioned", False))
        if pfsp_partitioned and args.opponent != "pfsp":
            raise ValueError("--pfsp-partitioned requires --opponent pfsp")
        snap_reload_updates = max(1, int(getattr(args, "pfsp_snap_reload_updates", 16)))
        overlap_rollout = bool(getattr(args, "overlap_rollout", True))
        red_env_frac = float(getattr(args, "red_env_frac", 0.50))
        if not math.isfinite(red_env_frac) or not (0.0 < red_env_frac < 1.0):
            raise ValueError(f"--red-env-frac must be finite and in (0.0, 1.0), got {red_env_frac}")
        pfsp_side_split = bool(getattr(args, "pfsp_side_split", False))

        def _split_blue_red(total_pool: int, default_blue_ceil: bool) -> tuple[int, int]:
            if total_pool <= 0:
                return 0, 0
            if total_pool == 1:
                return (1, 0) if default_blue_ceil else (0, 1)
            if abs(red_env_frac - 0.50) < 1e-9:
                nb = (total_pool + 1) // 2 if default_blue_ceil else total_pool // 2
                return nb, total_pool - nb
            nr = min(total_pool - 1, max(1, int(round(total_pool * red_env_frac))))
            return total_pool - nr, nr

        if symmetric_self_play:
            n_scripted = 0
            n_snap = 0
            n_dual = n_envs
            n_scr_b = 0
            n_scr_r = 0
            n_snap_b = 0
            n_snap_r = 0
            half_envs = max(1, n_envs // 2)
        elif pfsp_partitioned:
            n_scripted, n_snap, n_dual = compute_pfsp_partition(
                n_envs,
                scripted_frac=float(getattr(args, "pfsp_scripted_frac", 0.25)),
                snap_frac=float(getattr(args, "pfsp_snap_frac", 0.25)),
            )
            n_scr_b, n_scr_r = _split_blue_red(n_scripted, default_blue_ceil=True)
            n_snap_b, n_snap_r = _split_blue_red(n_snap, default_blue_ceil=False)
            half_envs = n_scr_b
        else:
            n_scripted = n_envs
            n_snap = 0
            n_dual = 0
            n_scr_b, n_scr_r = _split_blue_red(n_envs, default_blue_ceil=False)
            if abs(red_env_frac - 0.50) < 1e-9:
                half_envs = max(1, n_envs // 2)
                n_scr_b = half_envs
                n_scr_r = n_envs - half_envs
            else:
                half_envs = n_scr_b
            n_snap_b = 0
            n_snap_r = 0

        e_snap0 = n_scripted
        e_dual0 = n_scripted + n_snap
        n_single = e_dual0
        has_single_envs = n_single > 0
        has_dual_envs = n_dual > 0
        all_dual_sp = n_single == 0

        pfsp_seed_paths = _parse_pfsp_seed_checkpoints(getattr(args, "pfsp_seed_checkpoints", None))
        if pfsp_seed_paths:
            if args.opponent != "pfsp":
                raise ValueError("--pfsp-seed-checkpoints requires --opponent pfsp")
            if not has_single_envs or (pfsp_partitioned and n_snap <= 0):
                raise ValueError(
                    "--pfsp-seed-checkpoints requires single-team PFSP snapshot envs (n_snap > 0)"
                )
            for seed_p in pfsp_seed_paths:
                if not seed_p.is_file():
                    raise FileNotFoundError(f"PFSP seed checkpoint not found: {seed_p}")

        # Uniform squad geometry: every learner squad has exact width ``team_size``.
        n_squads = n_single + 2 * n_dual
        n_ag = team_size
        n_streams = n_squads * team_size

        # Contiguous 5-block learner env slices and stream offsets.
        sl_scr_b = slice(0, n_scr_b)
        sl_scr_r = slice(n_scr_b, e_snap0)
        sl_snap_b = slice(e_snap0, e_snap0 + n_snap_b)
        sl_snap_r = slice(e_snap0 + n_snap_b, e_dual0)
        sl_dual = slice(e_dual0, n_envs)

        st_scr_b0, st_scr_b1 = 0, n_scr_b * team_size
        st_scr_r0, st_scr_r1 = st_scr_b1, st_scr_b1 + n_scr_r * team_size
        st_snap_b0, st_snap_b1 = st_scr_r1, st_scr_r1 + n_snap_b * team_size
        st_snap_r0, st_snap_r1 = st_snap_b1, st_snap_b1 + n_snap_r * team_size
        st_dual0, st_dual1 = st_snap_r1, n_streams

        # Per-env side/pool classification masks.
        env_is_single_red_np = np.zeros((n_envs,), dtype=bool)
        if n_scr_r > 0:
            env_is_single_red_np[sl_scr_r] = True
        if n_snap_r > 0:
            env_is_single_red_np[sl_snap_r] = True
        env_is_dual_np = np.zeros((n_envs,), dtype=bool)
        if n_dual > 0:
            env_is_dual_np[sl_dual] = True

        # Precompute squad -> env, squad -> team, and stream -> env / team mappings.
        squad_to_env_parts: list[np.ndarray] = []
        squad_team_parts: list[np.ndarray] = []
        if n_scr_b > 0:
            squad_to_env_parts.append(np.arange(0, n_scr_b, dtype=np.int64))
            squad_team_parts.append(np.zeros(n_scr_b, dtype=np.int64))
        if n_scr_r > 0:
            squad_to_env_parts.append(np.arange(n_scr_b, e_snap0, dtype=np.int64))
            squad_team_parts.append(np.ones(n_scr_r, dtype=np.int64))
        if n_snap_b > 0:
            squad_to_env_parts.append(np.arange(e_snap0, e_snap0 + n_snap_b, dtype=np.int64))
            squad_team_parts.append(np.zeros(n_snap_b, dtype=np.int64))
        if n_snap_r > 0:
            squad_to_env_parts.append(np.arange(e_snap0 + n_snap_b, e_dual0, dtype=np.int64))
            squad_team_parts.append(np.ones(n_snap_r, dtype=np.int64))
        if n_dual > 0:
            squad_to_env_parts.append(np.repeat(np.arange(e_dual0, n_envs, dtype=np.int64), 2))
            squad_team_parts.append(np.tile(np.array([0, 1], dtype=np.int64), n_dual))
        squad_to_env_np = np.concatenate(squad_to_env_parts)
        squad_team_np = np.concatenate(squad_team_parts)
        squad_to_env_t = torch.from_numpy(squad_to_env_np).to(device)
        squad_team_t = torch.from_numpy(squad_team_np).to(device=device, dtype=torch.long)
        stream_to_env_np = np.repeat(squad_to_env_np, team_size)
        stream_to_env_t = torch.from_numpy(stream_to_env_np).to(device)
        stream_team_ids_np = np.repeat(squad_team_np, team_size)
        stream_team_ids_t = torch.from_numpy(stream_team_ids_np).to(device)
        stream_agent_slot_np = stream_team_ids_np * team_size + (np.arange(n_streams, dtype=np.int64) % team_size)
        stream_agent_slot_t = torch.from_numpy(stream_agent_slot_np).to(device)
        stream_team_ids_2d = stream_team_ids_t.view(n_squads, team_size)
        stream_is_blue_t = stream_team_ids_t == 0
        all_streams_mask_t = torch.ones((n_streams,), device=device, dtype=torch.bool)

        # Neural opponent slice geometry:
        #   - pfsp_partitioned: ONLY Pool B [e_snap0, e_dual0) (size n_snap), single SLOT_SNAP_0.
        #   - legacy pfsp/scripted_mix: ALL [0, n_envs) (size n_envs), NEURAL_OPP_SLOTS (SLOT_LATEST_A + SLOT_SNAP_0).
        if pfsp_partitioned:
            opp_env_start = e_snap0
            opp_env_end = e_dual0
            n_opp_envs = n_snap
            opp_blue_learner_end = e_snap0 + n_snap_b
            n_opp_red = n_snap_b
            n_opp_blue = n_snap_r
            active_neural_slots: tuple[int, ...] = (SLOT_SNAP_0,) if n_snap > 0 else ()
        elif has_single_envs:
            opp_env_start = 0
            opp_env_end = n_envs
            n_opp_envs = n_envs
            opp_blue_learner_end = half_envs
            n_opp_red = half_envs
            n_opp_blue = n_envs - half_envs
            active_neural_slots = NEURAL_OPP_SLOTS
        else:
            opp_env_start = 0
            opp_env_end = 0
            n_opp_envs = 0
            opp_blue_learner_end = 0
            n_opp_red = 0
            n_opp_blue = 0
            active_neural_slots = ()
        opp_env_sl = slice(opp_env_start, opp_env_end)
        if n_opp_envs > 0:
            opp_team_ids_np = np.concatenate(
                [
                    np.ones(n_opp_red * team_size, dtype=np.int64),
                    np.zeros(n_opp_blue * team_size, dtype=np.int64),
                ]
            )
            opp_team_ids_t: torch.Tensor | None = torch.from_numpy(opp_team_ids_np).to(device)
        else:
            opp_team_ids_t = None

        # Models (never wrapped with torch.compile(module) so state_dict() stays clean)
        use_vq_radio_arg = bool(getattr(args, "use_vq_radio", False))
        use_voice_film_arg = bool(getattr(args, "use_voice_film", False))
        use_stance_mask_arg = bool(getattr(args, "stance_mask", False))
        use_move_mask_arg = bool(getattr(args, "move_mask", False))
        use_multiscale_mingru_arg = bool(getattr(args, "multiscale_mingru", False))
        ego_move_frame_arg = bool(getattr(args, "ego_move_frame", False))
        use_local_geo_skip_arg = bool(getattr(args, "use_local_geo_skip", False))
        use_dir_move_head_arg = bool(getattr(args, "use_dir_move_head", False))
        use_structured_rays_arg = bool(getattr(args, "use_structured_rays", False))
        use_nav_obs_arg = bool(
            getattr(args, "use_nav_obs", False)
            or use_local_geo_skip_arg
            or use_dir_move_head_arg
            or (use_move_mask_arg and ego_move_frame_arg)
        )
        if use_dir_move_head_arg and not ego_move_frame_arg and not (getattr(args, "resume", None) or getattr(args, "init_from", None)):
            raise ValueError("--use-dir-move-head requires --ego-move-frame")
        use_macro_mingru_arg = bool(getattr(args, "use_macro_mingru", False))
        use_macro_manager_arg = bool(getattr(args, "use_macro_manager", False))
        use_macro_radio_arg = bool(getattr(args, "use_macro_radio", False))
        use_slam_obs_arg = bool(getattr(args, "use_slam_obs", False))
        use_spatial_mem_arg = bool(getattr(args, "use_spatial_mem", False))
        swm_mem_grad_scale_f = float(getattr(args, "swm_mem_grad_scale", 0.75))
        macro_mingru_grad_scale = float(getattr(args, "macro_mingru_grad_scale", 0.25))
        raw_use_critic_macro = getattr(args, "use_critic_macro", None)
        if not math.isfinite(swm_mem_grad_scale_f) or swm_mem_grad_scale_f < 0.0:
            raise ValueError(f"--swm-mem-grad-scale must be finite and >= 0, got {swm_mem_grad_scale_f}")
        if not math.isfinite(macro_mingru_grad_scale) or macro_mingru_grad_scale < 0.0:
            raise ValueError(f"--macro-mingru-grad-scale must be finite and >= 0, got {macro_mingru_grad_scale}")
        use_audio_stem_arg = bool(getattr(args, "use_audio_stem", False))
        use_pixel_stem_arg = bool(getattr(args, "use_pixel_stem", False))
        use_world_core_arg = bool(
            getattr(args, "use_world_core", False) or use_audio_stem_arg or use_pixel_stem_arg
        )
        visual_refresh_stride_arg = int(getattr(args, "visual_refresh_stride", 1))
        if visual_refresh_stride_arg < 1:
            raise ValueError(f"--visual-refresh-stride must be >= 1, got {visual_refresh_stride_arg}")
        align_new_stems_steps = int(getattr(args, "align_new_stems_steps", 0) or 0)
        if align_new_stems_steps < 0:
            raise ValueError(f"--align-new-stems-steps must be >= 0, got {align_new_stems_steps}")
        align_sensor_drop_prob = float(getattr(args, "align_sensor_drop_prob", 0.5))
        align_lr = float(getattr(args, "align_lr", 1e-3))
        macro_aux_coef = float(getattr(args, "macro_aux_coef", 0.10))
        use_horizon_pyramid_arg = bool(getattr(args, "use_horizon_pyramid", False))
        pyramid_aux_coef = float(getattr(args, "pyramid_aux_coef", 0.15))
        pyramid_grad_scale = float(getattr(args, "pyramid_grad_scale", 0.25))
        pyramid_warmup_frac = float(getattr(args, "pyramid_warmup_frac", 0.10))
        pyramid_dim_arg = int(getattr(args, "pyramid_dim", PYRAMID_LATENT_DIM))
        pyramid_grid_size_arg = int(getattr(args, "pyramid_grid_size", PYRAMID_GRID_SIZE))
        use_macro_cf_arg = bool(getattr(args, "use_macro_counterfactual", False))
        cf_aux_coef = float(getattr(args, "cf_aux_coef", 0.15))
        cf_rollout_steps_arg = int(getattr(args, "cf_rollout_steps", CF_ROLLOUT_STEPS))
        cf_grad_scale = float(getattr(args, "cf_grad_scale", 0.25))
        cf_epochs = int(getattr(args, "cf_epochs", 3))
        cf_minibatch_size = int(getattr(args, "cf_minibatch_size", 128))
        pyr_to_actor_lr_mult = float(getattr(args, "pyr_to_actor_lr_mult", 4.0))
        cf_to_macro_lr_mult = float(getattr(args, "cf_to_macro_lr_mult", 4.0))
        cf_planner_dim_arg = int(getattr(args, "cf_planner_dim", CF_LATENT_DIM))
        cf_q_bins_arg = int(getattr(args, "cf_q_bins", CF_Q_BINS))
        if not math.isfinite(pyramid_aux_coef) or pyramid_aux_coef < 0.0:
            raise ValueError(f"--pyramid-aux-coef must be finite and >= 0, got {pyramid_aux_coef}")
        if not math.isfinite(pyramid_grad_scale) or not (0.0 <= pyramid_grad_scale <= 1.0):
            raise ValueError(f"--pyramid-grad-scale must be in [0, 1], got {pyramid_grad_scale}")
        if not math.isfinite(pyramid_warmup_frac) or not (0.0 <= pyramid_warmup_frac <= 1.0):
            raise ValueError(f"--pyramid-warmup-frac must be in [0, 1], got {pyramid_warmup_frac}")
        if not math.isfinite(cf_aux_coef) or cf_aux_coef < 0.0:
            raise ValueError(f"--cf-aux-coef must be finite and >= 0, got {cf_aux_coef}")
        if not (2 <= cf_rollout_steps_arg <= 4):
            raise ValueError(f"--cf-rollout-steps must be in [2, 4], got {cf_rollout_steps_arg}")
        if not math.isfinite(cf_grad_scale) or not (0.0 <= cf_grad_scale <= 1.0):
            raise ValueError(f"--cf-grad-scale must be in [0, 1], got {cf_grad_scale}")
        if cf_epochs < 1:
            raise ValueError(f"--cf-epochs must be >= 1, got {cf_epochs}")
        if cf_minibatch_size < 8:
            raise ValueError(f"--cf-minibatch-size must be >= 8, got {cf_minibatch_size}")
        if not math.isfinite(pyr_to_actor_lr_mult) or pyr_to_actor_lr_mult <= 0.0:
            raise ValueError(f"--pyr-to-actor-lr-mult must be finite and > 0, got {pyr_to_actor_lr_mult}")
        if not math.isfinite(cf_to_macro_lr_mult) or cf_to_macro_lr_mult <= 0.0:
            raise ValueError(f"--cf-to-macro-lr-mult must be finite and > 0, got {cf_to_macro_lr_mult}")
        macro_ppo_coef = float(getattr(args, "macro_ppo_coef", 0.50))
        macro_shape_coef = float(getattr(args, "macro_shape_coef", 0.05))
        macro_switch_cost = float(getattr(args, "macro_switch_cost", MACRO_SWITCH_COST))
        macro_radio_coef = float(getattr(args, "macro_radio_coef", 0.10))
        raw_jepa_every = getattr(args, "jepa_every", 1)
        jepa_every = 1 if raw_jepa_every is None else int(raw_jepa_every)
        if jepa_every < 1:
            raise ValueError(f"--jepa-every must be >= 1, got {jepa_every}")
        jepa_every_scale = str(getattr(args, "jepa_every_scale", "sqrt") or "sqrt")
        if jepa_every_scale not in ("none", "sqrt", "linear"):
            raise ValueError(f"--jepa-every-scale must be none|sqrt|linear, got {jepa_every_scale!r}")
        if jepa_every <= 1 or jepa_every_scale == "none":
            jepa_every_mult = 1.0
        elif jepa_every_scale == "sqrt":
            jepa_every_mult = math.sqrt(float(jepa_every))
        else:
            jepa_every_mult = float(jepa_every)
        jepa_coef_eff = float(args.jepa_coef) * jepa_every_mult
        use_spatial_wm_arg = bool(getattr(args, "use_spatial_wm", False))
        spatial_wm_grid_arg = int(getattr(args, "spatial_wm_grid", 16))
        if spatial_wm_grid_arg not in (8, 16):
            raise ValueError(f"--spatial-wm-grid must be 8 or 16, got {spatial_wm_grid_arg}")
        swm_occ_w_f = float(getattr(args, "occ_weight", 0.35))
        swm_ego_w_f = float(getattr(args, "ego_weight", 0.30))
        swm_vis_w_f = float(getattr(args, "vis_weight", 0.25))
        swm_h_grad_scale_f = float(getattr(args, "swm_h_grad_scale", 0.15))
        raw_phys_lr_floor = getattr(args, "phys_lr_floor", None)
        if raw_phys_lr_floor is not None:
            raw_phys_lr_floor = float(raw_phys_lr_floor)
            if not math.isfinite(raw_phys_lr_floor) or not (0.0 <= raw_phys_lr_floor <= 1.0):
                raise ValueError(f"--phys-lr-floor must be in [0.0, 1.0], got {raw_phys_lr_floor}")
        export_strip_jepa_dyn = bool(getattr(args, "export_strip_jepa_dyn", False))
        export_strip_belief_ghost = bool(getattr(args, "export_strip_belief_ghost", False))
        retake_min_red_alive = int(getattr(args, "retake_min_red_alive", 1))
        if retake_min_red_alive < 1:
            raise ValueError(f"--retake-min-red-alive must be >= 1, got {retake_min_red_alive}")
        raw_retake_max_deficit = getattr(args, "retake_max_deficit", None)
        retake_max_deficit: int | None = (
            None if raw_retake_max_deficit is None else int(raw_retake_max_deficit)
        )
        if retake_max_deficit is not None and retake_max_deficit < 0:
            raise ValueError(f"--retake-max-deficit must be >= 0 or None, got {retake_max_deficit}")
        retake_stratify_sites = bool(getattr(args, "retake_stratify_sites", False))
        target_critic_version = int(getattr(args, "critic_version", 2))
        target_armed_geo_agg = bool(getattr(args, "critic_armed_geo_agg", False))
        if target_armed_geo_agg and target_critic_version != 3:
            raise ValueError("--critic-armed-geo-agg requires --critic-version 3")
        target_use_value_norm = (
            (target_critic_version >= 2)
            if getattr(args, "value_norm", None) is None
            else bool(args.value_norm)
        )
        reinit_critic = False
        radio_coef = float(getattr(args, "radio_coef", 0.10))
        radio_anchor_coef = float(getattr(args, "radio_anchor_coef", 0.15))
        radio_ent_coef = float(getattr(args, "radio_ent_coef", 0.05))
        radio_rx_coef = float(getattr(args, "radio_rx_coef", 0.25))
        radio_rx_bias_reg_coef = float(getattr(args, "radio_rx_bias_reg_coef", 1.0))
        radio_ally_dropout_prob = float(getattr(args, "radio_ally_dropout_prob", 0.0))
        radio_ally_dropout_warmup_frac = float(getattr(args, "radio_ally_dropout_warmup_frac", 0.10))
        radio_anchor_backend = str(getattr(args, "radio_anchor_backend", "auto"))
        if not math.isfinite(radio_rx_coef) or radio_rx_coef < 0.0:
            raise ValueError(f"--radio-rx-coef must be finite and >= 0.0, got {radio_rx_coef}")
        if not math.isfinite(radio_rx_bias_reg_coef) or radio_rx_bias_reg_coef < 0.0:
            raise ValueError(f"--radio-rx-bias-reg-coef must be finite and >= 0.0, got {radio_rx_bias_reg_coef}")
        if not math.isfinite(radio_ally_dropout_prob) or not (0.0 <= radio_ally_dropout_prob <= 1.0):
            raise ValueError(
                f"--radio-ally-dropout-prob must be in [0.0, 1.0], got {radio_ally_dropout_prob}"
            )
        if not math.isfinite(radio_ally_dropout_warmup_frac) or not (0.0 <= radio_ally_dropout_warmup_frac <= 1.0):
            raise ValueError(
                f"--radio-ally-dropout-warmup-frac must be in [0.0, 1.0], got {radio_ally_dropout_warmup_frac}"
            )

        ckpt: dict[str, Any] | None = None
        raw_allow_arch_upg = getattr(args, "allow_arch_upgrade", None)
        newly_added_vq_radio = False
        newly_added_macro_manager = False
        upgraded_fine_aim_from_legacy = False
        upgraded_cqb_stance_from_legacy = False
        upgraded_stance_src_num = int(NUM_STANCE_ACTS)
        arch_upgraded_on_resume = False
        preserved_voice_meta: dict[str, Any] = {}

        def _compute_critic_macro_dim(ag: TactiSwarmAgent) -> tuple[bool, int]:
            mm_on = bool(getattr(ag, "use_macro_mingru", False))
            mgr_on = bool(getattr(ag, "use_macro_manager", False))
            use_cm = (mm_on or mgr_on) if raw_use_critic_macro is None else bool(raw_use_critic_macro)
            if not use_cm:
                return False, 0
            dim = (
                (int(getattr(ag, "macro_dim", 32)) if mm_on else 0)
                + (MACRO_NUM_OPTIONS if mgr_on else 0)
            )
            return dim > 0, dim

        if args.resume:
            allow_arch_upgrade = False if raw_allow_arch_upg is None else bool(raw_allow_arch_upg)
            ckpt = load_checkpoint(args.resume, device=device, load_critic=True)
            agent: TactiSwarmAgent = ckpt["agent"]
            if isinstance(ckpt.get("meta"), dict):
                for mk in (
                    "voice_hypernet_state_dict",
                    "voice_hypernet_config",
                    "voice_encoder_backend",
                    "voice_encoder_model",
                    "voice_film_metrics",
                ):
                    if mk in ckpt["meta"]:
                        preserved_voice_meta[mk] = ckpt["meta"][mk]
            if bool(getattr(agent, "strip_jepa_dyn", False)) and (
                bool(args.use_jepa) or float(getattr(args, "semantic_coef", 0.0) or 0.0) > 0.0
            ):
                raise ValueError(
                    "--resume cannot continue JEPA/semantic training from a stripped deployed.pt checkpoint "
                    "(strip_jepa_dyn=True); pass the full latest.pt or best.pt instead"
                )
            if ego_move_frame_arg and not bool(getattr(agent, "ego_move_frame", False)):
                raise ValueError(
                    "Cannot resume across mismatched ego_move_frame contracts "
                    f"(ckpt={bool(getattr(agent, 'ego_move_frame', False))}, cli={ego_move_frame_arg})"
                )
            prev_num_aim_deltas = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
            if prev_num_aim_deltas == int(NUM_AIM_DELTAS_FINE) and not fine_aim_arg:
                raise ValueError(
                    "Cannot resume an 11-bin fine-aim checkpoint without --fine-aim "
                    f"(ckpt num_aim_deltas={prev_num_aim_deltas}, cli fine_aim={fine_aim_arg})"
                )
            if int(num_aim_deltas_arg) < prev_num_aim_deltas:
                raise ValueError(
                    f"--resume cannot shrink num_aim_deltas (ckpt={prev_num_aim_deltas}, cli={num_aim_deltas_arg})"
                )
            prev_num_stance_acts = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
            if prev_num_stance_acts >= int(NUM_STANCE_ACTS_CQB) and not ammo_cqb_arg:
                raise ValueError(
                    f"Cannot resume a {prev_num_stance_acts}-stance CQB checkpoint without --ammo-cqb "
                    f"(ckpt num_stance_acts={prev_num_stance_acts}, cli ammo_cqb={ammo_cqb_arg})"
                )
            if prev_num_stance_acts == int(NUM_STANCE_ACTS_DYN) and not dynamic_movement_arg:
                raise ValueError(
                    "Cannot resume an 8-stance (EVADE) checkpoint without --dynamic-movement "
                    f"(ckpt num_stance_acts={prev_num_stance_acts})"
                )
            if int(num_stance_acts_arg) < prev_num_stance_acts:
                raise ValueError(
                    f"--resume cannot shrink num_stance_acts (ckpt={prev_num_stance_acts}, cli={num_stance_acts_arg})"
                )
            if allow_arch_upgrade:
                upg_target = {
                    "self_obs_dim": int(SELF_OBS_DIM),
                    "token_dim": max(int(getattr(agent, "token_dim", TOKEN_DIM)), int(TOKEN_DIM)),
                    "nav_obs_dim": max(int(getattr(agent, "nav_obs_dim", NAV_OBS_DIM)), int(NAV_OBS_DIM)),
                    "num_aim_deltas": max(prev_num_aim_deltas, int(num_aim_deltas_arg)),
                    "num_stance_acts": max(prev_num_stance_acts, int(num_stance_acts_arg)),
                    "use_callout_head": bool(getattr(agent, "use_callout_head", False) or use_callout_head_arg),
                    "use_vq_radio": bool(getattr(agent, "use_vq_radio", False) or use_vq_radio_arg),
                    "use_nav_obs": bool(
                        getattr(agent, "use_nav_obs", False)
                        or use_nav_obs_arg
                        or getattr(agent, "use_dir_move_head", False)
                        or use_dir_move_head_arg
                        or (
                            (getattr(agent, "ego_move_frame", False) or ego_move_frame_arg)
                            and (getattr(agent, "use_move_mask", False) or use_move_mask_arg)
                        )
                    ),
                    "ego_move_frame": bool(getattr(agent, "ego_move_frame", False) or ego_move_frame_arg),
                    "use_local_geo_skip": bool(getattr(agent, "use_local_geo_skip", False) or use_local_geo_skip_arg),
                    "use_dir_move_head": bool(getattr(agent, "use_dir_move_head", False) or use_dir_move_head_arg),
                    "use_unit_bearing_enc": bool(
                        getattr(agent, "use_unit_bearing_enc", False) or use_unit_bearing_enc_arg
                    ),
                    "use_structured_rays": bool(getattr(agent, "use_structured_rays", False) or use_structured_rays_arg),
                    "use_macro_mingru": bool(getattr(agent, "use_macro_mingru", False) or use_macro_mingru_arg),
                    "use_macro_manager": bool(getattr(agent, "use_macro_manager", False) or use_macro_manager_arg),
                    "use_macro_radio": bool(getattr(agent, "use_macro_radio", False) or use_macro_radio_arg),
                    "use_slam_obs": bool(getattr(agent, "use_slam_obs", False) or use_slam_obs_arg),
                    "use_spatial_mem": bool(getattr(agent, "use_spatial_mem", False) or use_spatial_mem_arg),
                    "use_voice_film": bool(agent.use_voice_film or use_voice_film_arg),
                    "use_stance_mask": bool(getattr(agent, "use_stance_mask", False) or use_stance_mask_arg),
                    "use_move_mask": bool(getattr(agent, "use_move_mask", False) or use_move_mask_arg),
                    "use_audio_stem": bool(getattr(agent, "use_audio_stem", False) or use_audio_stem_arg),
                    "use_pixel_stem": bool(getattr(agent, "use_pixel_stem", False) or use_pixel_stem_arg),
                    "visual_refresh_stride": (
                        visual_refresh_stride_arg
                        if (use_pixel_stem_arg or visual_refresh_stride_arg != 1)
                        else int(getattr(agent, "visual_refresh_stride", 1))
                    ),
                    "use_spatial_wm": bool(getattr(agent, "use_spatial_wm", False) or use_spatial_wm_arg),
                    "spatial_wm_grid": int(getattr(agent, "spatial_wm_grid", spatial_wm_grid_arg))
                    if bool(getattr(agent, "use_spatial_wm", False))
                    else int(spatial_wm_grid_arg),
                    "use_horizon_pyramid": bool(getattr(agent, "use_horizon_pyramid", False) or use_horizon_pyramid_arg),
                    "pyramid_dim": int(getattr(agent, "pyramid_dim", pyramid_dim_arg))
                    if bool(getattr(agent, "use_horizon_pyramid", False))
                    else int(pyramid_dim_arg),
                    "pyramid_grid_size": int(getattr(agent, "pyramid_grid_size", pyramid_grid_size_arg))
                    if bool(getattr(agent, "use_horizon_pyramid", False))
                    else int(pyramid_grid_size_arg),
                    "use_macro_counterfactual": bool(
                        getattr(agent, "use_macro_counterfactual", False) or use_macro_cf_arg
                    ),
                    "cf_planner_dim": int(getattr(agent, "cf_planner_dim", cf_planner_dim_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_planner_dim_arg),
                    "cf_rollout_steps": int(getattr(agent, "cf_rollout_steps", cf_rollout_steps_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_rollout_steps_arg),
                    "cf_q_bins": int(getattr(agent, "cf_q_bins", cf_q_bins_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_q_bins_arg),
                }
                upg_res = upgrade_agent_checkpoint(agent, upg_target, device=device, return_report=True)
                assert isinstance(upg_res, tuple)
                agent, upg_rep = upg_res
                if bool(upg_rep["upgraded"]):
                    arch_upgraded_on_resume = True
                    newly_added_vq_radio = "use_vq_radio" in upg_rep["added_modules"]
                    newly_added_macro_manager = "use_macro_manager" in upg_rep["added_modules"]
                    if prev_num_aim_deltas < int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)):
                        upgraded_fine_aim_from_legacy = True
                    if prev_num_stance_acts < int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)):
                        upgraded_cqb_stance_from_legacy = True
                        upgraded_stance_src_num = prev_num_stance_acts
                    print(
                        f"[ArchUpgrade] --resume upgraded checkpoint: "
                        f"added={upg_rep['added_modules']} spliced={upg_rep['spliced_tensors']}"
                    )
            else:
                if int(agent.self_obs_dim) != int(SELF_OBS_DIM):
                    raise ValueError(
                        f"--resume self_obs_dim mismatch (ckpt={agent.self_obs_dim}, env={SELF_OBS_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(agent.token_dim) != int(TOKEN_DIM):
                    raise ValueError(
                        f"--resume token_dim mismatch (ckpt={agent.token_dim}, env={TOKEN_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if bool(getattr(agent, "use_nav_obs", False)) and int(agent.nav_obs_dim) != int(NAV_OBS_DIM):
                    raise ValueError(
                        f"--resume nav_obs_dim mismatch (ckpt={agent.nav_obs_dim}, env={NAV_OBS_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(num_aim_deltas_arg) != prev_num_aim_deltas:
                    raise ValueError(
                        f"--resume num_aim_deltas mismatch (ckpt={prev_num_aim_deltas}, cli={num_aim_deltas_arg}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(num_stance_acts_arg) != prev_num_stance_acts:
                    raise ValueError(
                        f"--resume num_stance_acts mismatch (ckpt={prev_num_stance_acts}, cli={num_stance_acts_arg}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_vq_radio_arg and not bool(getattr(agent, "use_vq_radio", False)):
                    raise ValueError(
                        "--resume with --use-vq-radio requires a checkpoint trained with use_vq_radio=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_nav_obs_arg and not bool(getattr(agent, "use_nav_obs", False)):
                    raise ValueError(
                        "--resume with --use-nav-obs requires a checkpoint trained with use_nav_obs=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_local_geo_skip_arg and not bool(getattr(agent, "use_local_geo_skip", False)):
                    raise ValueError(
                        "--resume with --use-local-geo-skip requires a checkpoint trained with use_local_geo_skip=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_dir_move_head_arg and not bool(getattr(agent, "use_dir_move_head", False)):
                    raise ValueError(
                        "--resume with --use-dir-move-head requires a checkpoint trained with use_dir_move_head=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_callout_head_arg and not bool(getattr(agent, "use_callout_head", False)):
                    raise ValueError(
                        "--resume with --use-callout-head requires a checkpoint trained with use_callout_head=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_unit_bearing_enc_arg and not bool(getattr(agent, "use_unit_bearing_enc", False)):
                    raise ValueError(
                        "--resume with --use-unit-bearing-enc requires a checkpoint trained with use_unit_bearing_enc=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_structured_rays_arg and not bool(getattr(agent, "use_structured_rays", False)):
                    raise ValueError(
                        "--resume with --use-structured-rays requires a checkpoint trained with use_structured_rays=True"
                    )
                if use_macro_mingru_arg and not bool(getattr(agent, "use_macro_mingru", False)):
                    raise ValueError(
                        "--resume with --use-macro-mingru requires a checkpoint with use_macro_mingru=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_manager_arg and not bool(getattr(agent, "use_macro_manager", False)):
                    raise ValueError(
                        "--resume with --use-macro-manager requires a checkpoint with use_macro_manager=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_radio_arg and not bool(getattr(agent, "use_macro_radio", False)):
                    raise ValueError(
                        "--resume with --use-macro-radio requires a checkpoint with use_macro_radio=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_slam_obs_arg and not bool(getattr(agent, "use_slam_obs", False)):
                    raise ValueError(
                        "--resume with --use-slam-obs requires a checkpoint with use_slam_obs=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_spatial_mem_arg and not bool(getattr(agent, "use_spatial_mem", False)):
                    raise ValueError(
                        "--resume with --use-spatial-mem requires a checkpoint with use_spatial_mem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_audio_stem_arg and not bool(getattr(agent, "use_audio_stem", False)):
                    raise ValueError(
                        "--resume with --use-audio-stem requires a checkpoint with use_audio_stem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_pixel_stem_arg and not bool(getattr(agent, "use_pixel_stem", False)):
                    raise ValueError(
                        "--resume with --use-pixel-stem requires a checkpoint with use_pixel_stem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_spatial_wm_arg and not bool(getattr(agent, "use_spatial_wm", False)):
                    raise ValueError(
                        "--resume with --use-spatial-wm requires a checkpoint with use_spatial_wm=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_horizon_pyramid_arg and not bool(getattr(agent, "use_horizon_pyramid", False)):
                    raise ValueError(
                        "--resume with --use-horizon-pyramid requires a checkpoint with use_horizon_pyramid=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_cf_arg and not bool(getattr(agent, "use_macro_counterfactual", False)):
                    raise ValueError(
                        "--resume with --use-macro-counterfactual requires a checkpoint with use_macro_counterfactual=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_voice_film_arg and not agent.use_voice_film:
                    agent = upgrade_agent_for_voice_film(agent, device=device)
                if use_stance_mask_arg and not bool(getattr(agent, "use_stance_mask", False)):
                    agent.use_stance_mask = True
                if use_move_mask_arg and not bool(getattr(agent, "use_move_mask", False)):
                    agent.use_move_mask = True
            use_critic_macro_active, target_critic_macro_dim = _compute_critic_macro_dim(agent)
            loaded_critic = ckpt["critic"]
            loaded_cv = int(getattr(loaded_critic, "critic_version", 1)) if loaded_critic is not None else None
            loaded_vn = bool(getattr(loaded_critic, "use_value_norm", False)) if loaded_critic is not None else None
            loaded_c_so = (
                int(getattr(loaded_critic, "self_obs_dim", SELF_OBS_DIM))
                if loaded_critic is not None
                else None
            )
            loaded_c_mc = (
                int(getattr(loaded_critic, "macro_ctx_dim", 0))
                if loaded_critic is not None
                else None
            )
            loaded_geo_agg = bool(getattr(loaded_critic, "armed_geo_agg", False)) if loaded_critic is not None else None
            if (
                loaded_critic is None
                or loaded_cv != target_critic_version
                or loaded_vn != target_use_value_norm
                or loaded_geo_agg != target_armed_geo_agg
                or (
                    target_critic_version >= 2
                    and loaded_c_so is not None
                    and loaded_c_so != agent.self_obs_dim
                    and not (allow_arch_upgrade and loaded_c_so < agent.self_obs_dim)
                )
                or (
                    loaded_c_mc is not None
                    and loaded_c_mc != target_critic_macro_dim
                    and not (allow_arch_upgrade and loaded_c_mc < target_critic_macro_dim)
                )
            ):
                print(
                    f"[Resume] Re-initializing CTDECritic "
                    f"(ckpt: version={loaded_cv}, value_norm={loaded_vn}, self_obs_dim={loaded_c_so}, "
                    f"macro_ctx_dim={loaded_c_mc}, armed_geo_agg={loaded_geo_agg} -> "
                    f"target: version={target_critic_version}, value_norm={target_use_value_norm}, "
                    f"self_obs_dim={agent.self_obs_dim}, macro_ctx_dim={target_critic_macro_dim}, "
                    f"armed_geo_agg={target_armed_geo_agg})"
                )
                critic: CTDECritic = CTDECritic(
                    critic_version=target_critic_version,
                    self_obs_dim=agent.self_obs_dim,
                    social_dim=agent.social_dim,
                    use_value_norm=target_use_value_norm,
                    macro_ctx_dim=target_critic_macro_dim,
                    armed_geo_agg=target_armed_geo_agg,
                ).to(device)
                reinit_critic = True
            elif (
                (target_critic_version >= 2 and loaded_c_so is not None and loaded_c_so < agent.self_obs_dim)
                or (loaded_c_mc is not None and loaded_c_mc < target_critic_macro_dim)
            ):
                critic = upgrade_critic_checkpoint(
                    loaded_critic,
                    self_obs_dim=agent.self_obs_dim,
                    macro_ctx_dim=target_critic_macro_dim,
                    device=device,
                )
            else:
                critic = loaded_critic
            global_step = int(ckpt["step"])
        elif init_from_arg:
            allow_arch_upgrade = True if raw_allow_arch_upg is None else bool(raw_allow_arch_upg)
            ckpt = load_checkpoint(init_from_arg, device=device, load_critic=False)
            agent = ckpt["agent"]
            if isinstance(ckpt.get("meta"), dict):
                for mk in (
                    "voice_hypernet_state_dict",
                    "voice_hypernet_config",
                    "voice_encoder_backend",
                    "voice_encoder_model",
                    "voice_film_metrics",
                ):
                    if mk in ckpt["meta"]:
                        preserved_voice_meta[mk] = ckpt["meta"][mk]
            if bool(getattr(agent, "strip_jepa_dyn", False)) and (
                bool(args.use_jepa) or float(getattr(args, "semantic_coef", 0.0) or 0.0) > 0.0
            ):
                raise ValueError(
                    "--init-from cannot train JEPA/semantic objectives from a stripped deployed.pt checkpoint "
                    "(strip_jepa_dyn=True); pass a full checkpoint instead"
                )
            if bool(getattr(agent, "ego_move_frame", False)) != bool(ego_move_frame_arg):
                raise ValueError(
                    "Cannot init-from across mismatched ego_move_frame contracts "
                    f"(src={bool(getattr(agent, 'ego_move_frame', False))}, dst={bool(ego_move_frame_arg)})"
                )
            prev_num_aim_deltas = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
            if prev_num_aim_deltas == int(NUM_AIM_DELTAS_FINE) and not fine_aim_arg:
                raise ValueError(
                    "Cannot init-from an 11-bin fine-aim checkpoint without --fine-aim "
                    f"(src num_aim_deltas={prev_num_aim_deltas}, dst fine_aim={fine_aim_arg})"
                )
            if int(num_aim_deltas_arg) < prev_num_aim_deltas:
                raise ValueError(
                    f"--init-from cannot shrink num_aim_deltas (src={prev_num_aim_deltas}, dst={num_aim_deltas_arg})"
                )
            prev_num_stance_acts = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
            if prev_num_stance_acts >= int(NUM_STANCE_ACTS_CQB) and not ammo_cqb_arg:
                raise ValueError(
                    f"Cannot init-from a {prev_num_stance_acts}-stance CQB checkpoint without --ammo-cqb "
                    f"(src num_stance_acts={prev_num_stance_acts}, dst ammo_cqb={ammo_cqb_arg})"
                )
            if prev_num_stance_acts == int(NUM_STANCE_ACTS_DYN) and not dynamic_movement_arg:
                raise ValueError(
                    "Cannot init-from an 8-stance (EVADE) checkpoint without --dynamic-movement "
                    f"(src num_stance_acts={prev_num_stance_acts})"
                )
            if int(num_stance_acts_arg) < prev_num_stance_acts:
                raise ValueError(
                    f"--init-from cannot shrink num_stance_acts (src={prev_num_stance_acts}, dst={num_stance_acts_arg})"
                )
            if allow_arch_upgrade:
                upg_target = {
                    "self_obs_dim": int(SELF_OBS_DIM),
                    "token_dim": max(int(getattr(agent, "token_dim", TOKEN_DIM)), int(TOKEN_DIM)),
                    "nav_obs_dim": max(int(getattr(agent, "nav_obs_dim", NAV_OBS_DIM)), int(NAV_OBS_DIM)),
                    "num_aim_deltas": max(prev_num_aim_deltas, int(num_aim_deltas_arg)),
                    "num_stance_acts": max(prev_num_stance_acts, int(num_stance_acts_arg)),
                    "use_callout_head": bool(getattr(agent, "use_callout_head", False) or use_callout_head_arg),
                    "use_vq_radio": bool(getattr(agent, "use_vq_radio", False) or use_vq_radio_arg),
                    "use_nav_obs": bool(
                        getattr(agent, "use_nav_obs", False)
                        or use_nav_obs_arg
                        or getattr(agent, "use_dir_move_head", False)
                        or use_dir_move_head_arg
                        or (
                            (getattr(agent, "ego_move_frame", False) or ego_move_frame_arg)
                            and (getattr(agent, "use_move_mask", False) or use_move_mask_arg)
                        )
                    ),
                    "ego_move_frame": bool(getattr(agent, "ego_move_frame", False) or ego_move_frame_arg),
                    "use_local_geo_skip": bool(getattr(agent, "use_local_geo_skip", False) or use_local_geo_skip_arg),
                    "use_dir_move_head": bool(getattr(agent, "use_dir_move_head", False) or use_dir_move_head_arg),
                    "use_unit_bearing_enc": bool(
                        getattr(agent, "use_unit_bearing_enc", False) or use_unit_bearing_enc_arg
                    ),
                    "use_structured_rays": bool(getattr(agent, "use_structured_rays", False) or use_structured_rays_arg),
                    "use_macro_mingru": bool(getattr(agent, "use_macro_mingru", False) or use_macro_mingru_arg),
                    "use_macro_manager": bool(getattr(agent, "use_macro_manager", False) or use_macro_manager_arg),
                    "use_macro_radio": bool(getattr(agent, "use_macro_radio", False) or use_macro_radio_arg),
                    "use_slam_obs": bool(getattr(agent, "use_slam_obs", False) or use_slam_obs_arg),
                    "use_spatial_mem": bool(getattr(agent, "use_spatial_mem", False) or use_spatial_mem_arg),
                    "use_voice_film": bool(agent.use_voice_film or use_voice_film_arg),
                    "use_stance_mask": bool(getattr(agent, "use_stance_mask", False) or use_stance_mask_arg),
                    "use_move_mask": bool(getattr(agent, "use_move_mask", False) or use_move_mask_arg),
                    "use_audio_stem": bool(getattr(agent, "use_audio_stem", False) or use_audio_stem_arg),
                    "use_pixel_stem": bool(getattr(agent, "use_pixel_stem", False) or use_pixel_stem_arg),
                    "visual_refresh_stride": (
                        visual_refresh_stride_arg
                        if (use_pixel_stem_arg or visual_refresh_stride_arg != 1)
                        else int(getattr(agent, "visual_refresh_stride", 1))
                    ),
                    "use_spatial_wm": bool(getattr(agent, "use_spatial_wm", False) or use_spatial_wm_arg),
                    "spatial_wm_grid": int(getattr(agent, "spatial_wm_grid", spatial_wm_grid_arg))
                    if bool(getattr(agent, "use_spatial_wm", False))
                    else int(spatial_wm_grid_arg),
                    "use_horizon_pyramid": bool(getattr(agent, "use_horizon_pyramid", False) or use_horizon_pyramid_arg),
                    "pyramid_dim": int(getattr(agent, "pyramid_dim", pyramid_dim_arg))
                    if bool(getattr(agent, "use_horizon_pyramid", False))
                    else int(pyramid_dim_arg),
                    "pyramid_grid_size": int(getattr(agent, "pyramid_grid_size", pyramid_grid_size_arg))
                    if bool(getattr(agent, "use_horizon_pyramid", False))
                    else int(pyramid_grid_size_arg),
                    "use_macro_counterfactual": bool(
                        getattr(agent, "use_macro_counterfactual", False) or use_macro_cf_arg
                    ),
                    "cf_planner_dim": int(getattr(agent, "cf_planner_dim", cf_planner_dim_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_planner_dim_arg),
                    "cf_rollout_steps": int(getattr(agent, "cf_rollout_steps", cf_rollout_steps_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_rollout_steps_arg),
                    "cf_q_bins": int(getattr(agent, "cf_q_bins", cf_q_bins_arg))
                    if bool(getattr(agent, "use_macro_counterfactual", False))
                    else int(cf_q_bins_arg),
                }
                upg_res = upgrade_agent_checkpoint(agent, upg_target, device=device, return_report=True)
                assert isinstance(upg_res, tuple)
                agent, upg_rep = upg_res
                if bool(upg_rep["upgraded"]):
                    newly_added_vq_radio = "use_vq_radio" in upg_rep["added_modules"]
                    newly_added_macro_manager = "use_macro_manager" in upg_rep["added_modules"]
                    if prev_num_aim_deltas < int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)):
                        upgraded_fine_aim_from_legacy = True
                    if prev_num_stance_acts < int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)):
                        upgraded_cqb_stance_from_legacy = True
                        upgraded_stance_src_num = prev_num_stance_acts
                    print(
                        f"[ArchUpgrade] --init-from upgraded checkpoint: "
                        f"added={upg_rep['added_modules']} spliced={upg_rep['spliced_tensors']}"
                    )
            else:
                if int(agent.self_obs_dim) != int(SELF_OBS_DIM):
                    raise ValueError(
                        f"--init-from self_obs_dim mismatch (ckpt={agent.self_obs_dim}, env={SELF_OBS_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(agent.token_dim) != int(TOKEN_DIM):
                    raise ValueError(
                        f"--init-from token_dim mismatch (ckpt={agent.token_dim}, env={TOKEN_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if bool(getattr(agent, "use_nav_obs", False)) and int(agent.nav_obs_dim) != int(NAV_OBS_DIM):
                    raise ValueError(
                        f"--init-from nav_obs_dim mismatch (ckpt={agent.nav_obs_dim}, env={NAV_OBS_DIM}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(num_aim_deltas_arg) != prev_num_aim_deltas:
                    raise ValueError(
                        f"--init-from num_aim_deltas mismatch (ckpt={prev_num_aim_deltas}, cli={num_aim_deltas_arg}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if int(num_stance_acts_arg) != prev_num_stance_acts:
                    raise ValueError(
                        f"--init-from num_stance_acts mismatch (ckpt={prev_num_stance_acts}, cli={num_stance_acts_arg}) "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_vq_radio_arg and not bool(getattr(agent, "use_vq_radio", False)):
                    raise ValueError(
                        "--init-from with --use-vq-radio requires a checkpoint trained with use_vq_radio=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_nav_obs_arg and not bool(getattr(agent, "use_nav_obs", False)):
                    raise ValueError(
                        "--init-from with --use-nav-obs requires a checkpoint trained with use_nav_obs=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_local_geo_skip_arg and not bool(getattr(agent, "use_local_geo_skip", False)):
                    raise ValueError(
                        "--init-from with --use-local-geo-skip requires a checkpoint trained with use_local_geo_skip=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_dir_move_head_arg and not bool(getattr(agent, "use_dir_move_head", False)):
                    raise ValueError(
                        "--init-from with --use-dir-move-head requires a checkpoint trained with use_dir_move_head=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_callout_head_arg and not bool(getattr(agent, "use_callout_head", False)):
                    raise ValueError(
                        "--init-from with --use-callout-head requires a checkpoint trained with use_callout_head=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_unit_bearing_enc_arg and not bool(getattr(agent, "use_unit_bearing_enc", False)):
                    raise ValueError(
                        "--init-from with --use-unit-bearing-enc requires a checkpoint trained with use_unit_bearing_enc=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_structured_rays_arg and not bool(getattr(agent, "use_structured_rays", False)):
                    raise ValueError(
                        "--init-from with --use-structured-rays requires a checkpoint trained with use_structured_rays=True"
                    )
                if use_macro_mingru_arg and not bool(getattr(agent, "use_macro_mingru", False)):
                    raise ValueError(
                        "--init-from with --use-macro-mingru requires a checkpoint with use_macro_mingru=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_manager_arg and not bool(getattr(agent, "use_macro_manager", False)):
                    raise ValueError(
                        "--init-from with --use-macro-manager requires a checkpoint with use_macro_manager=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_radio_arg and not bool(getattr(agent, "use_macro_radio", False)):
                    raise ValueError(
                        "--init-from with --use-macro-radio requires a checkpoint with use_macro_radio=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_slam_obs_arg and not bool(getattr(agent, "use_slam_obs", False)):
                    raise ValueError(
                        "--init-from with --use-slam-obs requires a checkpoint with use_slam_obs=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_spatial_mem_arg and not bool(getattr(agent, "use_spatial_mem", False)):
                    raise ValueError(
                        "--init-from with --use-spatial-mem requires a checkpoint with use_spatial_mem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_audio_stem_arg and not bool(getattr(agent, "use_audio_stem", False)):
                    raise ValueError(
                        "--init-from with --use-audio-stem requires a checkpoint with use_audio_stem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_pixel_stem_arg and not bool(getattr(agent, "use_pixel_stem", False)):
                    raise ValueError(
                        "--init-from with --use-pixel-stem requires a checkpoint with use_pixel_stem=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_spatial_wm_arg and not bool(getattr(agent, "use_spatial_wm", False)):
                    raise ValueError(
                        "--init-from with --use-spatial-wm requires a checkpoint with use_spatial_wm=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_horizon_pyramid_arg and not bool(getattr(agent, "use_horizon_pyramid", False)):
                    raise ValueError(
                        "--init-from with --use-horizon-pyramid requires a checkpoint with use_horizon_pyramid=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_macro_cf_arg and not bool(getattr(agent, "use_macro_counterfactual", False)):
                    raise ValueError(
                        "--init-from with --use-macro-counterfactual requires a checkpoint with use_macro_counterfactual=True "
                        "(or pass --allow-arch-upgrade)"
                    )
                if use_voice_film_arg and not agent.use_voice_film:
                    agent = upgrade_agent_for_voice_film(agent, device=device)
                if use_stance_mask_arg and not bool(getattr(agent, "use_stance_mask", False)):
                    agent.use_stance_mask = True
                if use_move_mask_arg and not bool(getattr(agent, "use_move_mask", False)):
                    agent.use_move_mask = True
            use_critic_macro_active, target_critic_macro_dim = _compute_critic_macro_dim(agent)
            critic = CTDECritic(
                critic_version=target_critic_version,
                self_obs_dim=agent.self_obs_dim,
                social_dim=agent.social_dim,
                use_value_norm=target_use_value_norm,
                macro_ctx_dim=target_critic_macro_dim,
                armed_geo_agg=target_armed_geo_agg,
            ).to(device)
            global_step = 0
        else:
            agent = TactiSwarmAgent(
                use_jepa=args.use_jepa,
                use_vq_radio=use_vq_radio_arg,
                use_voice_film=use_voice_film_arg,
                use_stance_mask=use_stance_mask_arg,
                use_move_mask=use_move_mask_arg,
                multiscale_mingru=use_multiscale_mingru_arg,
                use_nav_obs=use_nav_obs_arg,
                use_macro_mingru=use_macro_mingru_arg,
                use_macro_manager=use_macro_manager_arg,
                use_macro_radio=use_macro_radio_arg,
                use_world_core=use_world_core_arg,
                use_audio_stem=use_audio_stem_arg,
                use_pixel_stem=use_pixel_stem_arg,
                visual_refresh_stride=visual_refresh_stride_arg,
                use_spatial_wm=use_spatial_wm_arg,
                spatial_wm_grid=spatial_wm_grid_arg,
                ego_move_frame=ego_move_frame_arg,
                use_local_geo_skip=use_local_geo_skip_arg,
                use_dir_move_head=use_dir_move_head_arg,
                use_structured_rays=use_structured_rays_arg,
                use_slam_obs=use_slam_obs_arg,
                use_spatial_mem=use_spatial_mem_arg,
                num_aim_deltas=num_aim_deltas_arg,
                num_stance_acts=num_stance_acts_arg,
                use_unit_bearing_enc=use_unit_bearing_enc_arg,
                use_callout_head=use_callout_head_arg,
                use_horizon_pyramid=use_horizon_pyramid_arg,
                pyramid_dim=pyramid_dim_arg,
                pyramid_grid_size=pyramid_grid_size_arg,
                use_macro_counterfactual=use_macro_cf_arg,
                cf_planner_dim=cf_planner_dim_arg,
                cf_rollout_steps=cf_rollout_steps_arg,
                cf_q_bins=cf_q_bins_arg,
            ).to(device)
            use_critic_macro_active, target_critic_macro_dim = _compute_critic_macro_dim(agent)
            critic = CTDECritic(
                critic_version=target_critic_version,
                self_obs_dim=agent.self_obs_dim,
                social_dim=agent.social_dim,
                use_value_norm=target_use_value_norm,
                macro_ctx_dim=target_critic_macro_dim,
                armed_geo_agg=target_armed_geo_agg,
            ).to(device)
            global_step = 0
        if bool(getattr(args, "armed_relative_nav", False)) and not bool(getattr(agent, "armed_relative_nav", False)):
            if (args.resume or init_from_arg) and not allow_arch_upgrade:
                raise ValueError(
                    "--armed-relative-nav on a checkpoint without it needs --allow-arch-upgrade"
                )
            arn_res = upgrade_agent_checkpoint(
                agent, {"armed_relative_nav": True}, device=device, return_report=True
            )
            assert isinstance(arn_res, tuple)
            agent = arn_res[0]
            print(f"[ArchUpgrade] --armed-relative-nav: added={arn_res[1]['added_modules']}")
        armed_relative_nav_active = bool(getattr(agent, "armed_relative_nav", False))
        if armed_relative_nav_active and not bool(getattr(critic, "armed_relative_nav", False)):
            if int(getattr(critic, "critic_version", 1)) < 2:
                raise ValueError("--armed-relative-nav needs --critic-version >= 2")
            critic = upgrade_critic_checkpoint(critic, armed_relative_nav=True, device=device)
        if bool(getattr(args, "value_hlgauss", False)) and not bool(getattr(critic, "value_hlgauss", False)):
            critic = upgrade_critic_checkpoint(critic, value_hlgauss=True, device=device)
            print(
                "[ArchUpgrade] --value-hlgauss: attached the HL-Gauss round_win head, "
                "warm-started from the scalar round_win head"
            )
        value_hlgauss_active = bool(getattr(critic, "value_hlgauss", False))
        agent_num_aim_deltas = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
        if fine_aim_align_steps > 0 and agent_num_aim_deltas != int(NUM_AIM_DELTAS_FINE):
            raise ValueError(
                f"--fine-aim-align-steps > 0 requires 11-bin --fine-aim (num_aim_deltas={NUM_AIM_DELTAS_FINE}), "
                f"got agent num_aim_deltas={agent_num_aim_deltas}"
            )
        agent_num_stance_acts = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
        # Set before the deepcopies (EMA, PFSP opponent slots, alignment refs) so they mask EVADE like the env.
        agent.env_dynamic_movement = bool(int(resolved_rule_flags) & int(RULE_DYNAMIC_MOVEMENT))
        if team_comms_arg:
            agent.comms_trained = True
        use_callout_head_active = bool(
            getattr(agent, "use_callout_head", False) and getattr(agent, "callout_head", None) is not None
        )
        use_voice_film_active = bool(agent.use_voice_film)
        ego_move_frame_active = bool(getattr(agent, "ego_move_frame", False))
        use_dir_move_head_active = bool(getattr(agent, "use_dir_move_head", False))
        use_unit_bearing_enc_active = bool(getattr(agent, "use_unit_bearing_enc", False))
        use_nav_obs_active = bool(
            getattr(agent, "use_nav_obs", False)
            or use_dir_move_head_active
            or (bool(getattr(agent, "use_move_mask", False)) and ego_move_frame_active)
        )
        use_local_geo_skip_active = bool(getattr(agent, "use_local_geo_skip", False))
        use_structured_rays_active = bool(getattr(agent, "use_structured_rays", False))
        use_macro_mingru_active = bool(getattr(agent, "use_macro_mingru", False))
        use_macro_manager_active = bool(getattr(agent, "use_macro_manager", False))
        use_macro_radio_active = bool(getattr(agent, "use_macro_radio", False))
        use_slam_obs_active = bool(getattr(agent, "use_slam_obs", False))
        use_spatial_mem_active = bool(getattr(agent, "use_spatial_mem", False))
        use_audio_stem_active = bool(getattr(agent, "use_audio_stem", False))
        use_pixel_stem_active = bool(getattr(agent, "use_pixel_stem", False))
        use_multimodal_active = use_audio_stem_active or use_pixel_stem_active
        use_spatial_wm_active = bool(getattr(agent, "use_spatial_wm", False) and getattr(agent, "spatial_wm", None) is not None)
        spatial_wm_grid_active = int(getattr(agent, "spatial_wm_grid", spatial_wm_grid_arg))
        use_horizon_pyramid_active = bool(
            getattr(agent, "use_horizon_pyramid", False)
            and getattr(agent, "horizon_pyramid_bottleneck", None) is not None
        )
        if (
            use_horizon_pyramid_active
            and getattr(agent, "horizon_pyramid_decoders", None) is None
            and pyramid_aux_coef > 0.0
        ):
            raise ValueError(
                "Checkpoint has strip_pyramid_decoders=True; pass --pyramid-aux-coef 0.0 or resume from latest.pt/best.pt"
            )
        if use_horizon_pyramid_active and pyramid_aux_coef > 0.0 and int(args.rollout_len) <= max(PYRAMID_FIXED_HORIZONS):
            r_len_w = int(args.rollout_len)
            censored_h = [h for h in PYRAMID_FIXED_HORIZONS if h >= r_len_w]
            cov_5s = 100.0 * max(0, r_len_w - 100) / max(1, r_len_w)
            cov_12s = 100.0 * max(0, r_len_w - 240) / max(1, r_len_w)
            censored_g = [
                g for g in PYRAMID_GAMMAS
                if g >= 1.0 or math.ceil(2.0 / (1.0 - g)) > r_len_w
            ]
            cov_g988 = 100.0 * max(0, r_len_w - (math.ceil(2.0 / (1.0 - 0.988)) - 1)) / max(1, r_len_w)
            print(
                f"[HorizonPyramid] warning: --rollout-len {r_len_w} <= max fixed horizon "
                f"{max(PYRAMID_FIXED_HORIZONS)}t; on chunks without an in-chunk done, horizons {censored_h} "
                f"and gammas {censored_g} are 0% valid (non-done coverage: site_maj_5s={cov_5s:.1f}%, "
                f"h=240={cov_12s:.1f}%, gamma=0.988={cov_g988:.1f}%; h=600, gamma>=0.996, and terminal_* "
                f"require done). Use --rollout-len 256+ for broad 5s/0.988 coverage (128 gives only 21.9% on 5s "
                f"and 0% on 0.988/240)."
            )
        use_macro_cf_active = bool(
            getattr(agent, "use_macro_counterfactual", False)
            and getattr(agent, "macro_cf_planner", None) is not None
        )
        if (
            use_macro_cf_active
            and getattr(agent, "macro_cf_decoders", None) is None
            and cf_aux_coef > 0.0
        ):
            raise ValueError(
                "Checkpoint has strip_cf_decoders=True; pass --cf-aux-coef 0.0 or resume from latest.pt/best.pt"
            )
        if use_macro_cf_active and not use_macro_manager_active:
            print(
                "[CounterfactualMacro] warning: --use-macro-counterfactual requires --use-macro-manager "
                "to populate the episode-atomic SMDP buffer; planner weights stay unused in training."
            )
        # use_callout_head_active is wired through _rollout_step_unified and _ppo_fwd_loss_impl
        # with pure tensor ops; keep only multimodal stems & pyramid/counterfactual paths blocked from compile.
        use_compile_blocked = bool(use_multimodal_active or use_horizon_pyramid_active or use_macro_cf_active)
        if use_callout_head_active:
            env.enable_callout_mask(True)
        if use_multimodal_active:
            env.enable_multimodal_obs(audio=use_audio_stem_active, vis=use_pixel_stem_active)
        if use_slam_obs_active:
            env.enable_slam_obs(True)
        macro_aux_head: MacroAuxSiteHead | None = (
            MacroAuxSiteHead(macro_dim=agent.macro_dim).to(device)
            if use_macro_mingru_active
            else None
        )
        macro_aux_ring: MacroAuxHistoryRing | None = (
            MacroAuxHistoryRing(
                horizon=MACRO_AUX_HORIZON_TICKS,
                n_agents=n_streams,
                d_model=agent.d_model,
                macro_dim=agent.macro_dim,
                device=device,
                dtype=torch.float32,
            )
            if (use_macro_mingru_active and macro_aux_coef > 0.0)
            else None
        )
        use_critic_map_active = int(getattr(critic, "critic_version", 1)) >= 3
        critic_macro_dim_active = int(getattr(critic, "macro_ctx_dim", 0))
        use_critic_macro_active = bool(use_critic_macro_active and critic_macro_dim_active > 0)

        # Continual Transfer Slice CT-2: Precomputed Cross-Architecture Online Teacher Distillation
        teacher_ckpt_arg = getattr(args, "teacher_checkpoint", None)
        teacher_kl_coef = float(getattr(args, "teacher_kl_coef", 0.04))
        teacher_kl_horizon_frac = float(getattr(args, "teacher_kl_horizon_frac", 0.25))
        teacher_adv_gate = bool(getattr(args, "teacher_adv_gate", True))
        teacher_latent_coef = float(getattr(args, "teacher_latent_coef", 0.10))
        teacher_baseline_wr_arg = getattr(args, "teacher_baseline_wr", None)
        if not math.isfinite(teacher_kl_coef) or teacher_kl_coef < 0.0:
            raise ValueError(f"--teacher-kl-coef must be finite and >= 0 (got {teacher_kl_coef})")
        if not math.isfinite(teacher_latent_coef) or teacher_latent_coef < 0.0:
            raise ValueError(f"--teacher-latent-coef must be finite and >= 0 (got {teacher_latent_coef})")
        if (
            not math.isfinite(teacher_kl_horizon_frac)
            or teacher_kl_horizon_frac < 0.0
            or teacher_kl_horizon_frac > 1.0
        ):
            raise ValueError(
                f"--teacher-kl-horizon-frac must be finite in [0, 1] (got {teacher_kl_horizon_frac})"
            )
        if teacher_baseline_wr_arg is not None and not math.isfinite(float(teacher_baseline_wr_arg)):
            raise ValueError(f"--teacher-baseline-wr must be finite (got {teacher_baseline_wr_arg})")

        teacher_agent: TactiSwarmAgent | None = None
        teacher_ckpt_meta: dict[str, Any] = {}
        teacher_num_aim_deltas = agent_num_aim_deltas
        teacher_num_stance_acts = agent_num_stance_acts
        if teacher_ckpt_arg:
            t_ckpt = load_checkpoint(teacher_ckpt_arg, device=device, load_critic=False)
            teacher_agent = t_ckpt["agent"].to(device).eval()
            teacher_agent.env_dynamic_movement = agent.env_dynamic_movement
            for p in teacher_agent.parameters():
                p.requires_grad_(False)
            if isinstance(t_ckpt.get("meta"), dict):
                teacher_ckpt_meta = dict(t_ckpt["meta"])
            if int(agent.self_obs_dim) < int(teacher_agent.self_obs_dim):
                raise ValueError(
                    f"--teacher-checkpoint self_obs_dim ({teacher_agent.self_obs_dim}) exceeds student "
                    f"self_obs_dim ({agent.self_obs_dim}); cannot slice shared base observation channels"
                )
            if int(agent.token_dim) < int(teacher_agent.token_dim):
                raise ValueError(
                    f"--teacher-checkpoint token_dim ({teacher_agent.token_dim}) exceeds student "
                    f"token_dim ({agent.token_dim}); cannot slice shared token channels"
                )
            if (
                bool(getattr(teacher_agent, "use_nav_obs", False))
                and bool(getattr(agent, "use_nav_obs", False))
                and int(agent.nav_obs_dim) < int(teacher_agent.nav_obs_dim)
            ):
                raise ValueError(
                    f"--teacher-checkpoint nav_obs_dim ({teacher_agent.nav_obs_dim}) exceeds student "
                    f"nav_obs_dim ({agent.nav_obs_dim}); cannot slice shared nav channels"
                )
            if bool(getattr(teacher_agent, "ego_move_frame", False)) != bool(getattr(agent, "ego_move_frame", False)):
                raise ValueError(
                    "Cannot distill across mismatched ego_move_frame contracts "
                    f"(teacher={bool(getattr(teacher_agent, 'ego_move_frame', False))}, "
                    f"student={bool(getattr(agent, 'ego_move_frame', False))})"
                )
            teacher_num_aim_deltas = int(getattr(teacher_agent, "num_aim_deltas", NUM_AIM_DELTAS))
            teacher_num_stance_acts = int(getattr(teacher_agent, "num_stance_acts", NUM_STANCE_ACTS))
            if teacher_num_aim_deltas > agent_num_aim_deltas:
                raise ValueError(
                    f"--teacher-checkpoint num_aim_deltas ({teacher_num_aim_deltas}) exceeds student "
                    f"num_aim_deltas ({agent_num_aim_deltas}); cannot distill finer teacher into coarser student"
                )
            if teacher_num_stance_acts > agent_num_stance_acts:
                raise ValueError(
                    f"--teacher-checkpoint num_stance_acts ({teacher_num_stance_acts}) exceeds student "
                    f"num_stance_acts ({agent_num_stance_acts})"
                )
        teacher_has_nav = bool(
            teacher_agent is not None
            and (
                getattr(teacher_agent, "use_nav_obs", False)
                or getattr(teacher_agent, "use_dir_move_head", False)
                or (getattr(teacher_agent, "use_move_mask", False) and getattr(teacher_agent, "ego_move_frame", False))
            )
        )
        collect_nav_obs = bool(use_nav_obs_active or teacher_has_nav)
        if collect_nav_obs:
            env.enable_nav_obs(True, defer=True)

        # Continual Transfer Slice CT-5: WorldReplayBank Consolidation & Plasticity Maintenance
        replay_bank_arg = getattr(args, "replay_bank", None)
        save_replay_bank_arg = getattr(args, "save_replay_bank", None)
        raw_replay_bank_chunks = getattr(args, "replay_bank_chunks", DEFAULT_REPLAY_CHUNKS)
        replay_bank_chunks = (
            DEFAULT_REPLAY_CHUNKS if raw_replay_bank_chunks is None else int(raw_replay_bank_chunks)
        )
        raw_replay_bank_chunk_len = getattr(args, "replay_bank_chunk_len", DEFAULT_REPLAY_CHUNK_LEN)
        replay_bank_chunk_len = (
            DEFAULT_REPLAY_CHUNK_LEN if raw_replay_bank_chunk_len is None else int(raw_replay_bank_chunk_len)
        )
        raw_replay_every = getattr(args, "replay_consolidation_every", 4)
        replay_consolidation_every = 4 if raw_replay_every is None else int(raw_replay_every)
        replay_consolidation_coef = float(getattr(args, "replay_consolidation_coef", 0.10))
        raw_replay_batch_size = getattr(args, "replay_batch_size", 8)
        replay_batch_size = 8 if raw_replay_batch_size is None else int(raw_replay_batch_size)
        ctx_align_coef = float(getattr(args, "ctx_align_coef", 0.50))
        row_norm_hinge_coef = float(getattr(args, "row_norm_hinge_coef", 0.0))
        row_norm_hinge_ratio = float(getattr(args, "row_norm_hinge_ratio", 1.25))
        if replay_bank_chunks < 1:
            raise ValueError(f"--replay-bank-chunks must be >= 1, got {replay_bank_chunks}")
        if replay_bank_chunk_len < 1:
            raise ValueError(f"--replay-bank-chunk-len must be >= 1, got {replay_bank_chunk_len}")
        if replay_consolidation_every < 1:
            raise ValueError(f"--replay-consolidation-every must be >= 1, got {replay_consolidation_every}")
        if not math.isfinite(replay_consolidation_coef) or replay_consolidation_coef < 0.0:
            raise ValueError(f"--replay-consolidation-coef must be finite and >= 0, got {replay_consolidation_coef}")
        if replay_batch_size < 1:
            raise ValueError(f"--replay-batch-size must be >= 1, got {replay_batch_size}")
        if not math.isfinite(ctx_align_coef) or ctx_align_coef < 0.0:
            raise ValueError(f"--ctx-align-coef must be finite and >= 0, got {ctx_align_coef}")
        if not math.isfinite(row_norm_hinge_coef) or row_norm_hinge_coef < 0.0:
            raise ValueError(f"--row-norm-hinge-coef must be finite and >= 0, got {row_norm_hinge_coef}")
        if not math.isfinite(row_norm_hinge_ratio) or row_norm_hinge_ratio <= 0.0:
            raise ValueError(f"--row-norm-hinge-ratio must be finite and > 0, got {row_norm_hinge_ratio}")
        raw_harvest_envs = getattr(args, "replay_harvest_envs", DEFAULT_REPLAY_HARVEST_ENVS)
        replay_harvest_envs = DEFAULT_REPLAY_HARVEST_ENVS if raw_harvest_envs is None else int(raw_harvest_envs)
        if replay_harvest_envs < 1:
            raise ValueError(f"--replay-harvest-envs must be >= 1, got {replay_harvest_envs}")
        raw_dormant_every = getattr(args, "dormant_eval_every", DEFAULT_DORMANT_EVAL_EVERY)
        dormant_eval_every = DEFAULT_DORMANT_EVAL_EVERY if raw_dormant_every is None else int(raw_dormant_every)
        if dormant_eval_every < 1:
            raise ValueError(f"--dormant-eval-every must be >= 1, got {dormant_eval_every}")

        replay_bank: WorldReplayBank | None = None
        if replay_bank_arg:
            replay_bank = WorldReplayBank.load(replay_bank_arg, device=device)
        plasticity_target_mod: nn.Module = (
            agent.world_core
            if (bool(getattr(agent, "use_world_core", False)) and agent.world_core is not None)
            else agent
        )
        row_norm_reg: RowNormHingeRegularizer | None = (
            RowNormHingeRegularizer(plasticity_target_mod, ratio_limit=row_norm_hinge_ratio)
            if row_norm_hinge_coef > 0.0
            else None
        )

        # Phase 2D: Semantically-Anchored VQ-Radio setup (anchor projector & rx aux heads are strictly training-only!)
        use_vq_radio_active = bool(agent.use_vq_radio and agent.vq_radio is not None)
        if radio_ally_dropout_prob > 0.0 and not use_vq_radio_active:
            raise ValueError("--radio-ally-dropout-prob > 0 requires --use-vq-radio")
        radio_anchor_embs: torch.Tensor | None = None
        radio_anchor_proj: RadioSemanticAnchorProjector | None = None
        radio_rx_heads: RadioRxAuxHeads | None = None
        if use_vq_radio_active:
            assert agent.vq_radio is not None
            radio_cache_dir = (
                None
                if str(args.semantic_cache_dir) == "runs/semantic_cache"
                else args.semantic_cache_dir
            )
            if radio_anchor_backend == "auto":
                try:
                    radio_anchor_embs = build_radio_anchor_embeddings(
                        backend="ollama", cache_dir=radio_cache_dir
                    )
                    radio_anchor_resolved = "ollama"
                except Exception:
                    radio_anchor_embs = build_radio_anchor_embeddings(backend="hash")
                    radio_anchor_resolved = "hash"
            else:
                radio_anchor_embs = build_radio_anchor_embeddings(
                    backend=radio_anchor_backend, cache_dir=radio_cache_dir
                )
                radio_anchor_resolved = radio_anchor_backend
            radio_anchor_embs = radio_anchor_embs.to(device)
            if (not args.resume and not init_from_arg) or newly_added_vq_radio:
                agent.vq_radio.init_from_anchors(radio_anchor_embs)
            radio_anchor_proj = RadioSemanticAnchorProjector().to(device)
            if radio_rx_coef > 0.0:
                radio_rx_heads = RadioRxAuxHeads().to(device)
            print(
                f"[VQ-Radio] 32 codes (24 grounded + 8 emergent), anchors={radio_anchor_resolved} "
                f"rx_coef={radio_rx_coef:.2f} rx_bias_reg={radio_rx_bias_reg_coef:.2f} "
                f"ally_drop={radio_ally_dropout_prob:.2f}(warmup={radio_ally_dropout_warmup_frac:.2f})"
            )

        # Phase 3 Slice 3A: Pre-RL TacticalBot BC+DAgger warmstart & BC-aware hparam resolution
        bc_warmstart_steps = max(0, int(getattr(args, "bc_warmstart_steps", 0) or 0))
        resumed_from_bc = bool(
            args.resume
            and ckpt is not None
            and global_step == 0
            and isinstance(ckpt.get("meta"), dict)
            and ckpt["meta"].get("phase") == "bc_warmstart"
        )
        init_from_bc = bool(
            init_from_arg
            and ckpt is not None
            and (
                bool(ckpt.get("is_bc_cache", False))
                or (
                    isinstance(ckpt.get("meta"), dict)
                    and ckpt["meta"].get("phase") == "bc_warmstart"
                )
            )
        )
        bc_active = (
            (not args.resume and not init_from_arg and bc_warmstart_steps > 0)
            or resumed_from_bc
            or init_from_bc
        )
        rl_warmstart = bool(init_from_arg and not bc_active)
        warmstart_active = bool(bc_active or rl_warmstart)
        freeze_agent_warmup = bool(bc_active or init_from_arg)
        resolved_hp = resolve_bc_rl_hparams(args, bc_active=bc_active, rl_warmstart=rl_warmstart)
        critic_warmup_updates = int(resolved_hp["critic_warmup_updates"])
        approach_shaping_w = float(resolved_hp["approach_shaping"])
        aim_shaping_w = float(resolved_hp["aim_shaping"])
        retake_shaping_w = float(resolved_hp["retake_shaping"])
        combat_weight_init = float(resolved_hp["combat_weight_init"])
        shaping_warmup_frac = float(resolved_hp["shaping_warmup_frac"])
        scripted_warmup_frac = float(resolved_hp["scripted_warmup_frac"])
        if args.resume and not resumed_from_bc and getattr(args, "scripted_warmup_frac", None) is None:
            scripted_warmup_frac = 0.0
        magnet_warmup_frac = float(resolved_hp["magnet_warmup_frac"])
        kickstart_kl_init = float(resolved_hp["kickstart_kl"])
        ent_coef_init = float(resolved_hp["ent_coef"])
        ent_coef_final = float(resolved_hp["ent_coef_final"])
        kickstart_steps = max(0, int(getattr(args, "kickstart_steps", 1_000_000) or 0))
        bc_actor_lr_warmup = max(0, int(getattr(args, "bc_actor_lr_warmup_updates", 10) or 0))
        kl_adaptive_lr = bool(getattr(args, "kl_adaptive_lr", False))
        kl_target_low = float(getattr(args, "kl_target_low", 0.008))
        kl_target_high = float(getattr(args, "kl_target_high", 0.015))
        if (
            not math.isfinite(kl_target_low)
            or not math.isfinite(kl_target_high)
            or kl_target_low <= 0.0
            or kl_target_high < kl_target_low
        ):
            raise ValueError(
                f"Invalid KL deadband: --kl-target-low={kl_target_low}, --kl-target-high={kl_target_high}"
            )
        kl_lr_up = float(getattr(args, "kl_lr_up", 1.15))
        kl_lr_down = float(getattr(args, "kl_lr_down", 1.25))
        if (
            not math.isfinite(kl_lr_up)
            or not math.isfinite(kl_lr_down)
            or kl_lr_up < 1.0
            or kl_lr_down < 1.0
        ):
            raise ValueError(f"--kl-lr-up ({kl_lr_up}) and --kl-lr-down ({kl_lr_down}) must be finite and >= 1.0")
        raw_kl_lr_min = getattr(args, "kl_lr_min", None)
        raw_kl_lr_max = getattr(args, "kl_lr_max", None)
        kl_lr_min = (0.05 * float(args.lr)) if raw_kl_lr_min is None else float(raw_kl_lr_min)
        kl_lr_max = (1.5 * float(args.lr)) if raw_kl_lr_max is None else float(raw_kl_lr_max)
        if (
            not math.isfinite(kl_lr_min)
            or not math.isfinite(kl_lr_max)
            or (kl_adaptive_lr and (kl_lr_min <= 0.0 or kl_lr_max < kl_lr_min))
            or (not kl_adaptive_lr and (kl_lr_min < 0.0 or kl_lr_max < kl_lr_min))
        ):
            raise ValueError(f"Invalid KL LR bounds: min={kl_lr_min}, max={kl_lr_max}")
        kl_cooldown_min = float(getattr(args, "kl_cooldown_min", 0.35))
        if not math.isfinite(kl_cooldown_min) or not (0.0 < kl_cooldown_min <= 1.0):
            raise ValueError(f"--kl-cooldown-min must be finite and in (0.0, 1.0], got {kl_cooldown_min}")
        kl_allow_increase_with_magnet = bool(getattr(args, "kl_allow_increase_with_magnet", False))
        raw_bc_cap = getattr(args, "bc_actor_lr_cap", None)
        bc_actor_lr_cap = (1.0 if kl_adaptive_lr else 0.5) if raw_bc_cap is None else float(raw_bc_cap)
        if not math.isfinite(bc_actor_lr_cap) or bc_actor_lr_cap <= 0.0:
            raise ValueError(f"--bc-actor-lr-cap must be finite and > 0, got {bc_actor_lr_cap}")

        gamma_vec_tuple = parse_gamma_per_channel(
            getattr(args, "gamma_per_channel", None),
            fallback_gamma=float(args.gamma),
            n_comp=NUM_REW_COMPS,
        )
        gae_gamma_arg: float | torch.Tensor = (
            torch.tensor(gamma_vec_tuple, dtype=torch.float32, device=device).view(1, 1, NUM_REW_COMPS)
            if gamma_vec_tuple is not None
            else float(args.gamma)
        )
        approach_pbrs_gamma = (
            float(gamma_vec_tuple[REW_COMBAT]) if gamma_vec_tuple is not None else float(args.gamma)
        )
        site_prog_gamma = (
            float(gamma_vec_tuple[REW_SITE_PROG]) if gamma_vec_tuple is not None else float(args.gamma)
        )
        smdp_macro_mingru = (
            (agent.world_core.macro_mingru if (agent.use_world_core and agent.world_core is not None) else agent.macro_mingru)
            if use_macro_mingru_active
            else None
        )
        smdp_active = bool(use_macro_manager_active)
        smdp_n_rows = n_squads
        smdp_feat_dim = (
            int(agent.d_model)
            + (int(agent.macro_dim) if use_macro_mingru_active else 0)
            + (MACRO_RADIO_DIM if use_macro_radio_active else 0)
        )
        smdp_ppo_coef_active = float(macro_ppo_coef)
        active_smdp_mgr: nn.Module | None = agent.macro_manager if use_macro_manager_active else None
        active_cf_planner: nn.Module | None = agent.macro_cf_planner if use_macro_cf_active else None
        smdp_cf_in_dim = (
            int(agent.macro_cf_planner.in_dim)
            if (use_macro_cf_active and agent.macro_cf_planner is not None)
            else 0
        )
        smdp_cf_rollout_steps = (
            int(agent.macro_cf_planner.rollout_steps)
            if (use_macro_cf_active and agent.macro_cf_planner is not None)
            else 0
        )
        smdp_cf_z_macro_offset = int(agent.d_model + agent.opp_dim + agent.team_dim)
        gpu_macro_buffer: GPUEpisodeMacroBuffer | None = (
            GPUEpisodeMacroBuffer(
                n_rows=smdp_n_rows,
                feat_dim=smdp_feat_dim,
                num_actions=MACRO_NUM_OPTIONS,
                max_ep_decisions=64,
                completed_cap=max(8192, min(65536, smdp_n_rows * 8)),
                num_rew_comps=NUM_REW_COMPS,
                gamma=gae_gamma_arg,
                switch_cost=macro_switch_cost,
                macro_dim=(int(agent.macro_dim) if use_macro_mingru_active else 0),
                h_det_dim=int(agent.d_model),
                cf_in_dim=smdp_cf_in_dim,
                cf_rollout_steps=smdp_cf_rollout_steps,
                cf_z_macro_offset=smdp_cf_z_macro_offset,
                device=device,
            )
            if smdp_active
            else None
        )
        smdp_ep_tick: torch.Tensor | None = (
            torch.zeros((smdp_n_rows,), dtype=torch.long, device=device) if smdp_active else None
        )
        gae_lambda_vec_tuple = parse_gae_lambda_per_channel(
            getattr(args, "gae_lambda_per_channel", None),
            fallback_lambda=float(args.gae_lambda),
            n_comp=NUM_REW_COMPS,
        )
        gae_lambda_arg: float | torch.Tensor = (
            torch.tensor(gae_lambda_vec_tuple, dtype=torch.float32, device=device).view(1, 1, NUM_REW_COMPS)
            if gae_lambda_vec_tuple is not None
            else float(args.gae_lambda)
        )
        retake_curriculum_prob = float(getattr(args, "retake_curriculum_prob", 0.0) or 0.0)
        raw_retake_prob_final = getattr(args, "retake_curriculum_prob_final", None)
        retake_curriculum_prob_final = (
            float(raw_retake_prob_final)
            if raw_retake_prob_final is not None
            else (0.50 * retake_curriculum_prob)
        )
        retake_restore_mask_np = (
            (env_is_single_red_np | env_is_dual_np) if pfsp_partitioned else env_is_single_red_np
        )
        retake_bank_active = (
            (retake_curriculum_prob > 0.0)
            and (not symmetric_self_play)
            and bool(np.any(retake_restore_mask_np))
        )
        retake_preserve_state_active = bool(
            retake_bank_active and getattr(args, "retake_preserve_state", True)
        )
        save_config: dict[str, Any] = dict(vars(args))
        save_config["approach_shaping_mode"] = approach_shaping_mode
        save_config["life_value"] = life_value
        if gamma_vec_tuple is not None:
            save_config["gamma_vec"] = list(gamma_vec_tuple)
        if gae_lambda_vec_tuple is not None:
            save_config["gae_lambda_vec"] = list(gae_lambda_vec_tuple)
        save_config["bc_actor_lr_cap_resolved"] = float(bc_actor_lr_cap)
        save_config["kl_lr_min_resolved"] = float(kl_lr_min)
        save_config["kl_lr_max_resolved"] = float(kl_lr_max)
        save_config["use_nav_obs_resolved"] = bool(getattr(agent, "use_nav_obs", False))
        save_config["ego_move_frame"] = bool(ego_move_frame_active)
        save_config["live_swept_nav"] = bool(live_swept_nav_arg)
        save_config["legacy_defuse"] = bool(legacy_defuse_arg)
        save_config["legacy_acoustics"] = bool(legacy_acoustics_arg)
        save_config["legacy_flash"] = bool(legacy_flash_arg)
        save_config["smooth_nav"] = bool(smooth_nav_arg)
        save_config["fine_aim"] = bool(fine_aim_arg)
        save_config["smoke_cqb_los"] = bool(smoke_cqb_los_arg)
        save_config["ammo_cqb"] = bool(ammo_cqb_arg)
        save_config["dynamic_movement"] = bool(dynamic_movement_arg)
        save_config["team_comms"] = bool(team_comms_arg)
        save_config["comms_voice_only"] = bool(comms_voice_only_arg)
        save_config["comms_trained"] = bool(getattr(agent, "comms_trained", False))
        save_config["use_callout_head_resolved"] = bool(use_callout_head_active)
        save_config["callout_ent_scale"] = float(callout_ent_scale_f)
        save_config["call_listener_coef"] = float(call_listener_coef_f)
        save_config["callout_bc_coef"] = float(callout_bc_coef_init)
        save_config["callout_bc_decay_frac"] = float(callout_bc_decay_frac)
        save_config["callout_lr_mult"] = float(callout_lr_mult)
        mixed_team_active = bool(getattr(args, "mixed_team", False))
        mixed_team_bots = int(getattr(args, "mixed_team_bots", 1))
        mixed_team_frac = float(getattr(args, "mixed_team_frac", 0.5))
        save_config["mixed_team"] = mixed_team_active
        save_config["mixed_team_bots"] = mixed_team_bots
        save_config["mixed_team_frac"] = mixed_team_frac
        mixed_ctrl: MixedTeamController | None = (
            MixedTeamController(
                n_envs=n_envs,
                team_size=team_size,
                n_bots_per_team=mixed_team_bots,
                mixed_frac=mixed_team_frac,
                seed=int(args.seed),
                ammo_cqb=bool(train_ammo_cqb_bots_arg),
                fine_aim=bool(train_fine_aim_bots_arg),
            )
            if mixed_team_active
            else None
        )
        mixed_ep_total = 0
        save_config["num_aim_deltas_resolved"] = int(agent_num_aim_deltas)
        save_config["num_stance_acts_resolved"] = int(agent_num_stance_acts)
        save_config["prior_aim_anneal_steps_resolved"] = int(prior_aim_anneal_steps_resolved)
        save_config["prior_stance_anneal_steps_resolved"] = int(prior_stance_anneal_steps_resolved)
        save_config["train_fine_aim_bots"] = bool(train_fine_aim_bots_arg)
        save_config["train_ammo_cqb_bots"] = bool(train_ammo_cqb_bots_arg)
        train_auto_posture_active = bool(getattr(args, "train_auto_posture", False))
        save_config["train_auto_posture"] = train_auto_posture_active
        save_config["use_move_mask_resolved"] = bool(getattr(agent, "use_move_mask", False))
        save_config["use_local_geo_skip"] = bool(use_local_geo_skip_active)
        save_config["use_dir_move_head"] = bool(use_dir_move_head_active)
        save_config["use_dir_move_head_resolved"] = bool(use_dir_move_head_active)
        save_config["use_unit_bearing_enc"] = bool(use_unit_bearing_enc_active)
        save_config["use_unit_bearing_enc_resolved"] = bool(use_unit_bearing_enc_active)
        save_config["armed_relative_nav"] = bool(armed_relative_nav_active)
        save_config["value_hlgauss_resolved"] = bool(value_hlgauss_active)
        save_config["fine_aim_align_steps_resolved"] = int(fine_aim_align_steps)
        save_config["use_structured_rays"] = bool(use_structured_rays_active)
        save_config["critic_version_resolved"] = int(critic.critic_version)
        save_config["jepa_every_resolved"] = int(jepa_every)
        save_config["jepa_every_scale_resolved"] = str(jepa_every_scale)
        save_config["jepa_coef_eff_resolved"] = float(jepa_coef_eff)
        save_config["use_spatial_wm_resolved"] = bool(use_spatial_wm_active)
        save_config["spatial_wm_grid_resolved"] = int(spatial_wm_grid_active)
        save_config["use_slam_obs_resolved"] = bool(use_slam_obs_active)
        save_config["use_spatial_mem_resolved"] = bool(use_spatial_mem_active)
        save_config["swm_mem_grad_scale_resolved"] = float(swm_mem_grad_scale_f)
        save_config["use_critic_macro_resolved"] = bool(use_critic_macro_active)
        save_config["critic_macro_dim_resolved"] = int(critic_macro_dim_active)
        save_config["realism_rules_resolved"] = bool(realism_rules_active)
        save_config["rule_flags_or_resolved"] = int(rule_flags_or)
        if base_rule_flags_clear:
            save_config["rule_flags_clear_resolved"] = int(base_rule_flags_clear)
        save_config["he_grenades"] = bool(resolved_rule_flags & int(RULE_HE_GRENADES))
        save_config["use_prior_kl_resolved"] = bool(use_prior_kl_static)
        save_config["caps_coef_resolved"] = float(caps_coef_f)
        save_config["caps_stance_weight_resolved"] = float(caps_stance_weight_f)
        save_config["util_bc_coef_resolved"] = float(util_bc_coef_init)
        save_config["util_bc_decay_frac_resolved"] = float(util_bc_decay_frac)
        save_config["util_bc_flash_safety_resolved"] = float(util_bc_flash_safety)
        save_config["retake_preserve_state_resolved"] = bool(retake_preserve_state_active)
        save_config["teacher_checkpoint_resolved"] = str(teacher_ckpt_arg) if teacher_ckpt_arg else None
        save_config["teacher_kl_coef_resolved"] = float(teacher_kl_coef)
        save_config["teacher_kl_horizon_frac_resolved"] = float(teacher_kl_horizon_frac)
        save_config["teacher_adv_gate_resolved"] = bool(teacher_adv_gate)
        save_config["teacher_latent_coef_resolved"] = float(teacher_latent_coef)
        save_config["use_world_core_resolved"] = bool(getattr(agent, "use_world_core", False))
        save_config["use_audio_stem_resolved"] = bool(use_audio_stem_active)
        save_config["use_pixel_stem_resolved"] = bool(use_pixel_stem_active)
        save_config["visual_refresh_stride_resolved"] = int(getattr(agent, "visual_refresh_stride", 1))
        save_config["align_new_stems_steps_resolved"] = int(align_new_stems_steps)
        save_config["align_sensor_drop_prob_resolved"] = float(align_sensor_drop_prob)
        save_config["replay_bank_resolved"] = str(replay_bank_arg) if replay_bank_arg else None
        save_config["replay_consolidation_every_resolved"] = int(replay_consolidation_every)
        save_config["replay_consolidation_coef_resolved"] = float(replay_consolidation_coef)
        save_config["ctx_align_coef_resolved"] = float(ctx_align_coef)
        save_config["row_norm_hinge_coef_resolved"] = float(row_norm_hinge_coef)
        save_config["row_norm_hinge_ratio_resolved"] = float(row_norm_hinge_ratio)
        save_config["pfsp_seed_checkpoints_resolved"] = [str(p) for p in pfsp_seed_paths]

        base_init_lr = (bc_actor_lr_cap * float(args.lr)) if warmstart_active else float(args.lr)
        adaptive_agent_lr = min(max(base_init_lr, kl_lr_min), kl_lr_max)
        if kl_adaptive_lr and args.resume and not resumed_from_bc and ckpt is not None and isinstance(ckpt.get("meta"), dict):
            prev_agent_lr = ckpt["meta"].get("adaptive_agent_lr")
            if prev_agent_lr is None:
                prev_agent_lr = ckpt["meta"].get("agent_lr")
            if isinstance(prev_agent_lr, (int, float)) and math.isfinite(float(prev_agent_lr)) and float(prev_agent_lr) > 0.0:
                adaptive_agent_lr = min(max(float(prev_agent_lr), kl_lr_min), kl_lr_max)

        bc_summary: dict[str, Any] | None = None
        if not args.resume and not init_from_arg and bc_warmstart_steps > 0:
            from src.bc_warmstart import (
                BC_CACHE_SCHEMA_VERSION,
                bc_cache_path,
                build_bc_cache_schema,
                compute_bc_cache_key,
                load_bc_cache,
                resolve_bc_amp_mode,
                resolve_bc_minibatch_streams,
                resolve_bc_n_envs,
                run_bc_warmstart,
                save_bc_cache,
            )

            bc_n_envs_eff = resolve_bc_n_envs(
                args.n_envs,
                total_steps=bc_warmstart_steps,
                chunk_len=args.rollout_len,
                device_type=device.type,
                bc_n_envs=bc_n_envs_arg,
                team_size=team_size,
            )
            bc_mb_eff = resolve_bc_minibatch_streams(device.type, bc_mb_streams_arg)
            bc_amp_mode = resolve_bc_amp_mode(device, bool(args.amp and device.type == "cuda"))
            radio_anchor_hash = (
                hashlib.sha256(
                    radio_anchor_embs.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
                ).hexdigest()[:16]
                if (use_vq_radio_active and radio_anchor_embs is not None)
                else None
            )
            schema = build_bc_cache_schema(
                agent,
                preset_id=args.preset,
                mutator_mix=args.mutator_mix,
                fixed_map_seed=args.fixed_map_seed,
                map_pool=map_pool,
                map_id=map_id_arg,
                n_envs=bc_n_envs_eff,
                chunk_len=args.rollout_len,
                total_steps=bc_warmstart_steps,
                dagger_rounds=int(getattr(args, "bc_dagger_rounds", 2)),
                label_smoothing=float(getattr(args, "bc_label_smoothing", 0.005)),
                use_jepa=bool(args.use_jepa),
                jepa_horizon=int(args.jepa_horizon),
                sigreg_weight=float(args.sigreg_weight),
                belief_weight=float(0.25 if getattr(args, "belief_weight", None) is None else args.belief_weight),
                max_grad_norm=float(args.max_grad_norm),
                device_type=device.type,
                amp_mode=bc_amp_mode,
                minibatch_streams=bc_mb_eff,
                radio_anchor_hash=radio_anchor_hash,
                **({"rule_flags_or": base_rule_flags} if base_rule_flags else {}),
                **({"rule_flags_clear": base_rule_flags_clear} if base_rule_flags_clear else {}),
                **(
                    {"teacher_fine_aim": True}
                    if (fine_aim_arg and agent_num_aim_deltas >= NUM_AIM_DELTAS_FINE)
                    else {}
                ),
                **(
                    {"teacher_ammo_cqb": True}
                    if (ammo_cqb_arg and agent_num_stance_acts >= NUM_STANCE_ACTS_CQB)
                    else {}
                ),
            )
            cache_key = compute_bc_cache_key(schema)
            bc_cache_enabled = bool(getattr(args, "bc_cache", True))
            raw_cache_dir = getattr(args, "bc_cache_dir", None)
            cache_file: Path | None = None
            if bc_cache_enabled:
                cache_dir = resolve_bc_cache_dir(raw_cache_dir, args.out_dir)
                cache_file = bc_cache_path(cache_dir, cache_key, args.seed)

            cpu_rng_st = torch.get_rng_state()
            cuda_rng_st = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            try:
                if bc_cache_enabled and cache_file is not None:
                    bc_summary = load_bc_cache(
                        cache_file,
                        agent,
                        expected_key=cache_key,
                        expected_seed=args.seed,
                        device=device,
                    )
                if bc_summary is not None:
                    if use_vq_radio_active and radio_anchor_embs is not None:
                        assert agent.vq_radio is not None
                        agent.vq_radio.init_from_anchors(radio_anchor_embs)
                    bc_summary.setdefault("bc_cache_hit", True)
                    bc_summary.setdefault("bc_cache_enabled", True)
                    bc_summary.setdefault("bc_cache_key", cache_key)
                    bc_summary.setdefault("bc_cache_path", str(cache_file))
                    bc_summary.setdefault("bc_cache_schema_version", BC_CACHE_SCHEMA_VERSION)
                    print(
                        f"[BC Cache] HIT {cache_file} "
                        f"(key={cache_key}, load={float(bc_summary.get('bc_wall_sec', 0.0)):.3f}s, "
                        f"saved={float(bc_summary.get('bc_origin_wall_sec', 0.0)):.1f}s)"
                    )
                else:
                    bc_summary = run_bc_warmstart(
                        agent,
                        total_steps=bc_warmstart_steps,
                        device=device,
                        seed=args.seed,
                        preset_id=args.preset,
                        mutator_mix=args.mutator_mix,
                        fixed_map_seed=args.fixed_map_seed,
                        map_pool=map_pool,
                        map_id=map_id_arg,
                        n_envs=bc_n_envs_eff,
                        chunk_len=args.rollout_len,
                        dagger_rounds=int(getattr(args, "bc_dagger_rounds", 2)),
                        minibatch_streams=bc_mb_eff,
                        label_smoothing=float(getattr(args, "bc_label_smoothing", 0.005)),
                        use_jepa=bool(args.use_jepa),
                        jepa_horizon=int(args.jepa_horizon),
                        sigreg_weight=float(args.sigreg_weight),
                        belief_weight=float(0.25 if getattr(args, "belief_weight", None) is None else args.belief_weight),
                        use_amp=bool(args.amp and device.type == "cuda"),
                        max_grad_norm=float(args.max_grad_norm),
                        **({"rule_flags_or": base_rule_flags} if base_rule_flags else {}),
                        **({"rule_flags_clear": base_rule_flags_clear} if base_rule_flags_clear else {}),
                        **(
                            {"teacher_fine_aim": True}
                            if (fine_aim_arg and agent_num_aim_deltas >= NUM_AIM_DELTAS_FINE)
                            else {}
                        ),
                        **(
                            {"teacher_ammo_cqb": True}
                            if (ammo_cqb_arg and agent_num_stance_acts >= NUM_STANCE_ACTS_CQB)
                            else {}
                        ),
                    )
                    bc_summary["bc_cache_hit"] = False
                    bc_summary["bc_cache_enabled"] = bc_cache_enabled
                    bc_summary["bc_cache_key"] = cache_key
                    bc_summary["bc_cache_path"] = (
                        str(cache_file) if (bc_cache_enabled and cache_file is not None) else None
                    )
                    bc_summary["bc_cache_schema_version"] = BC_CACHE_SCHEMA_VERSION
                    if bc_cache_enabled and cache_file is not None:
                        save_bc_cache(
                            cache_file,
                            agent,
                            cache_key=cache_key,
                            schema=schema,
                            seed=args.seed,
                            bc_summary=bc_summary,
                        )
                        print(
                            f"[BC Cache] MISS -> saved {cache_file} "
                            f"(key={cache_key}, wall={float(bc_summary.get('bc_wall_sec', 0.0)):.1f}s)"
                        )
            finally:
                torch.set_rng_state(cpu_rng_st)
                if cuda_rng_st is not None:
                    torch.cuda.set_rng_state(cuda_rng_st, device=device)

            save_checkpoint(
                run_dir / "ckpt_bc.pt",
                agent=agent,
                critic=critic,
                config=save_config,
                step=0,
                meta={"phase": "bc_warmstart", **bc_summary},
            )
            (run_dir / "bc_summary.json").write_text(
                json.dumps(bc_summary, indent=2) + "\n", encoding="utf-8"
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        stage_a_summary: dict[str, Any] | None = None
        if align_new_stems_steps > 0:
            stage_a_summary = run_stage_a_stem_alignment(
                agent,
                align_steps=align_new_stems_steps,
                device=device,
                n_envs=n_envs,
                team_size=team_size,
                rollout_len=int(args.rollout_len),
                sensor_drop_prob=align_sensor_drop_prob,
                align_lr=align_lr,
                seed=args.seed,
                preset_id=args.preset,
                mutator_mix=args.mutator_mix,
                fixed_map_seed=args.fixed_map_seed,
                map_pool=map_pool,
                map_id=map_id_arg,
                rule_flags_or=base_rule_flags,
                rule_flags_clear=base_rule_flags_clear,
                sim_backend=sim_backend,
                use_amp=bool(args.amp and device.type == "cuda"),
                ammo_cqb=train_ammo_cqb_bots_arg,
            )
            print(
                f"[Stage-A Align] steps={stage_a_summary['stage_a_steps']:,} "
                f"updates={stage_a_summary['stage_a_updates']} "
                f"loss={stage_a_summary['stage_a_loss']:.4f} "
                f"h_cos={stage_a_summary['stage_a_h_cos']:.4f} "
                f"jepa_mse={stage_a_summary['stage_a_jepa_mse']:.4f} "
                f"p_drop={align_sensor_drop_prob:.2f}"
            )

        fine_aim_align_summary: dict[str, Any] | None = None
        if fine_aim_align_steps > 0:
            fine_aim_align_summary = run_fine_aim_alignment(
                agent,
                env,
                align_steps=fine_aim_align_steps,
                device=device,
                seed=args.seed,
                rule_flags_or=base_rule_flags,
            )
            print(
                f"[FineAimAlign] steps={fine_aim_align_summary['fine_aim_align_steps']:,} "
                f"vis_ticks={fine_aim_align_summary['fine_aim_align_vis_ticks']:,} "
                f"vis_acc={fine_aim_align_summary['fine_aim_align_vis_acc']:.4f} "
                f"ce={fine_aim_align_summary['fine_aim_align_ce']:.4f} "
                f"nc_kl={fine_aim_align_summary['fine_aim_align_nc_kl']:.5f} "
                f"h_cos={fine_aim_align_summary['fine_aim_align_h_cos']:.4f}"
            )

        ema_agent: TactiSwarmAgent | None = None
        if args.magnet_coef > 0.0 or kickstart_kl_init > 0.0:
            ema_agent = copy.deepcopy(agent).to(device).eval()
            for p in ema_agent.parameters():
                p.requires_grad_(False)

        # Persistent episode-atomic opponent slots:
        #   - Legacy PFSP: 2 GPU neural slots (SLOT_LATEST_A + SLOT_SNAP_0) over all n_envs.
        #   - Partitioned PFSP: 1 GPU neural slot (SLOT_SNAP_0) over Pool B [e_snap0, e_dual0).
        opp_models: dict[int, TactiSwarmAgent] = {}
        for slot_id in active_neural_slots:
            m = copy.deepcopy(agent).to(device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            opp_models[slot_id] = m

        # Independent CPU scripted bot sets with precomputed contiguous slices (zero-copy views).
        # Under --pfsp-partitioned, Pool A gets dedicated permanent scripted slices while Pool B
        # gets separate fallback scripted slices invoked only during warmup or snapshot drain.
        scripted_red_slices: list[tuple[Any, slice]] = []
        scripted_blue_slices: list[tuple[Any, slice]] = []

        train_scripted_bot_names = list(SCRIPTED_BOT_NAMES)
        if bool(getattr(args, "include_adaptive_bot", False)):
            train_scripted_bot_names.append("adaptive")
        if bool(getattr(args, "include_reactive_bots", False)):
            train_scripted_bot_names.extend(("reactive_tactical", "adaptive_stack"))
        train_scripted_bot_names = tuple(train_scripted_bot_names)

        def _bind_scripted_slices(
            env_start: int,
            env_count: int,
            seed_offset: int,
            dst: list[tuple[Any, slice]],
        ) -> None:
            if env_count <= 0:
                return
            n_bots = len(train_scripted_bot_names)
            bot_kw: dict[str, Any] = {}
            if train_fine_aim_bots_arg:
                bot_kw["fine_aim"] = True
            if train_ammo_cqb_bots_arg:
                bot_kw["ammo_cqb"] = True
            bots = [
                make_bot(name, seed=args.seed + seed_offset + i, **bot_kw)
                for i, name in enumerate(train_scripted_bot_names)
            ]
            for b_i, bot in enumerate(bots):
                lo = env_start + (b_i * env_count) // n_bots
                hi = env_start + ((b_i + 1) * env_count) // n_bots
                if hi > lo:
                    bot.reset(n_envs=hi - lo, team_size=team_size)
                    dst.append((bot, slice(lo, hi)))

        if has_single_envs:
            _bind_scripted_slices(0, n_scr_b, 100, scripted_red_slices)
            _bind_scripted_slices(n_scr_b, n_scr_r, 200, scripted_blue_slices)
            if pfsp_partitioned and n_snap > 0:
                _bind_scripted_slices(e_snap0, n_snap_b, 300, scripted_red_slices)
                _bind_scripted_slices(e_snap0 + n_snap_b, n_snap_r, 400, scripted_blue_slices)
        bot_workers_arg = max(0, int(getattr(args, "bot_workers", 0) or 0))
        # The pool is built at the first rollout tick (it needs an obs batch for shapes) and from then on owns
        # the bot objects bound above: every act_batch and reset_envs goes through it.
        use_bot_pool = bot_workers_arg > 0 and bool(scripted_red_slices or scripted_blue_slices) and not use_cuda_sim
        if bot_workers_arg > 0 and use_cuda_sim:
            print("[bots] --bot-workers ignored: --sim-backend cuda runs its scripted bots on its own path")

        pfsp_pool = PFSPOpponentPool(seed=args.seed + 777, side_split=pfsp_side_split)
        warmup_snap_seeded = False
        seeded_anchor_paths: set[Path] = set()
        if pfsp_seed_paths:
            used_anchor_tags: set[str] = set()
            seeded_tags: list[str] = []
            for seed_p in pfsp_seed_paths:
                seed_ckpt = load_checkpoint(seed_p, device="cpu", load_critic=False)
                seed_agent_obj = _widen_pfsp_seed_obs_and_stance(seed_ckpt["agent"], agent)
                seed_sd = _validate_pfsp_seed_agent(seed_agent_obj, agent, ckpt_path=seed_p)
                base_tag = f"league:{seed_p.parent.name}/{seed_p.stem}"
                tag = base_tag
                suffix_idx = 2
                while tag in used_anchor_tags:
                    tag = f"{base_tag}#{suffix_idx}"
                    suffix_idx += 1
                used_anchor_tags.add(tag)
                pfsp_pool.add_snapshot(
                    seed_sd,
                    int(seed_ckpt.get("step", 0)),
                    eval_wr=0.50,
                    pinned=True,
                    tag=tag,
                )
                seeded_anchor_paths.add(seed_p)
                seeded_tags.append(tag)
            print(f"[PFSP-League] Seeded {len(seeded_tags)} pinned anchors: {seeded_tags}")
        start_ckpt_raw = args.resume if args.resume else (init_from_arg if init_from_arg else None)
        start_ckpt_resolved: Path | None = (
            Path(start_ckpt_raw).expanduser().resolve() if start_ckpt_raw else None
        )
        if (bc_active or init_from_arg or args.resume) and args.opponent == "pfsp" and has_single_envs:
            if start_ckpt_resolved is None or start_ckpt_resolved not in seeded_anchor_paths:
                pfsp_pool.add_snapshot(
                    agent,
                    global_step,
                    eval_wr=0.50,
                    pinned=False,
                    tag=f"self_init@{global_step}",
                )
        if pfsp_pool.snapshots and scripted_warmup_frac <= 0.0:
            warmup_snap_seeded = True
        env_opp_slot = np.full((n_envs,), SLOT_SCRIPTED, dtype=np.int64)
        if pfsp_partitioned and n_dual > 0:
            env_opp_slot[sl_dual] = SLOT_LATEST_A
        env_snap_id = np.full((n_envs,), -1, dtype=np.int64)
        slot_snap_ids: dict[int, int] = {SLOT_SNAP_0: -1}
        latest_synced_once = False
        draining_latest = False
        draining_snap = False
        snap_loaded_update = -snap_reload_updates
        snap_consec_renews = 0
        pending_snap: tuple[int, dict[str, torch.Tensor]] | None = None

        # Phase 3 Slice 3B / C3b: Geodesic BFS retake shaping, online retake bank, & CTDE utility credit
        flash_credit_shaping_w = float(getattr(args, "flash_credit_shaping", 0.0) or 0.0)
        if not math.isfinite(flash_credit_shaping_w) or flash_credit_shaping_w < 0.0:
            raise ValueError(f"--flash-credit-shaping must be finite and >= 0.0, got {flash_credit_shaping_w}")
        need_flash_credit = flash_credit_shaping_w > 0.0
        he_credit_shaping_w = float(getattr(args, "he_credit_shaping", 0.0) or 0.0)
        if not math.isfinite(he_credit_shaping_w) or he_credit_shaping_w < 0.0:
            raise ValueError(f"--he-credit-shaping must be finite and >= 0.0, got {he_credit_shaping_w}")
        need_he_credit = he_credit_shaping_w > 0.0
        retake_cleared_prob = float(getattr(args, "retake_cleared_prob", 0.0) or 0.0)
        if not math.isfinite(retake_cleared_prob) or not (0.0 <= retake_cleared_prob <= 1.0):
            raise ValueError(f"--retake-cleared-prob must be in [0.0, 1.0], got {retake_cleared_prob}")
        defuse_credit_shaping_w = float(getattr(args, "defuse_credit_shaping", 0.0) or 0.0)
        if not math.isfinite(defuse_credit_shaping_w) or defuse_credit_shaping_w < 0.0:
            raise ValueError(f"--defuse-credit-shaping must be finite and >= 0.0, got {defuse_credit_shaping_w}")
        need_defuse_credit = defuse_credit_shaping_w > 0.0
        defuse_credit_retake_only = bool(getattr(args, "defuse_credit_retake_only", True))
        if not retake_bank_active:
            # Issue #189: these settings only act through the retake bank; without one they
            # would silently do nothing, so refuse them instead.
            no_bank_why = (
                "there is no active retake bank (needs --retake-curriculum-prob > 0, no symmetric self-play, "
                "and envs where the learner plays Blue (CT-Defend))"
            )
            if need_defuse_credit and defuse_credit_retake_only:
                raise ValueError(
                    "--defuse-credit-shaping > 0 with --defuse-credit-retake-only pays only in retake episodes, but "
                    f"{no_bank_why}; enable the retake curriculum or pass --no-defuse-credit-retake-only"
                )
            if retake_cleared_prob > 0.0:
                raise ValueError(f"--retake-cleared-prob > 0 has no effect because {no_bank_why}")
        flash_credit_preset = str(getattr(args, "flash_credit_preset", "legacy") or "legacy").strip().lower()
        flash_credit_kwargs: dict[str, Any] = {}
        he_credit_preset = str(getattr(args, "he_credit_preset", "legacy") or "legacy").strip().lower()
        he_credit_kwargs: dict[str, Any] = {}
        use_bfs_retake_active = bool(getattr(args, "use_bfs_retake", False)) and (retake_shaping_w != 0.0)
        use_geo_approach_active = (approach_shaping_mode == "geodesic_pbrs") and (approach_shaping_w != 0.0)
        retake_bank: Any = None
        gs_prev_retake_buf: np.ndarray | None = (
            np.empty((n_envs, 16), dtype=np.float32) if retake_bank_active else None
        )
        env_is_retake = np.zeros((n_envs,), dtype=bool)
        fl_fuse_ticks = 12
        he_fuse_ticks = 22
        accumulate_flash_events_step_fn: Any = None
        compute_flash_credit_shaping_fn: Any = None
        accumulate_he_ff_events_step_fn: Any = None
        he_credit_tracker_cls: Any = None
        compute_defuse_credit_shaping_gpu_fn: Any = None
        compute_safe_util_bc_mask_fn: Any = None
        compute_util_bc_loss_fn: Any = None
        util_bc_schedule_fn: Any = None
        if use_util_bc_static:
            from src.util_bc import (
                compute_safe_util_bc_mask,
                compute_util_bc_loss,
                util_bc_schedule,
            )

            compute_safe_util_bc_mask_fn = compute_safe_util_bc_mask
            compute_util_bc_loss_fn = compute_util_bc_loss
            util_bc_schedule_fn = util_bc_schedule
        if retake_bank_active or need_flash_credit or need_he_credit or need_defuse_credit:
            from src.retake_curriculum import (
                FLASH_CREDIT_PRESETS,
                FLASH_FUSE_TICKS,
                HE_CREDIT_PRESETS,
                HE_FUSE_TICKS,
                PostPlantRetakeBank,
                SparseHeCreditTracker,
                accumulate_flash_events_step,
                accumulate_he_ff_events_step,
                compute_defuse_credit_shaping_gpu,
                compute_flash_credit_shaping,
            )

            fl_fuse_ticks = int(FLASH_FUSE_TICKS)
            he_fuse_ticks = int(HE_FUSE_TICKS)
            accumulate_flash_events_step_fn = accumulate_flash_events_step
            compute_flash_credit_shaping_fn = compute_flash_credit_shaping
            accumulate_he_ff_events_step_fn = accumulate_he_ff_events_step
            he_credit_tracker_cls = SparseHeCreditTracker
            compute_defuse_credit_shaping_gpu_fn = compute_defuse_credit_shaping_gpu
            if flash_credit_preset not in FLASH_CREDIT_PRESETS:
                raise ValueError(
                    f"--flash-credit-preset must be one of {sorted(FLASH_CREDIT_PRESETS)}, got {flash_credit_preset!r}"
                )
            flash_credit_kwargs = dict(FLASH_CREDIT_PRESETS[flash_credit_preset])
            for cli_attr, kw_key, cast_fn in (
                ("flash_throw_cost", "throw_cost", float),
                ("flash_eb_bonus", "eb_bonus", float),
                ("flash_eb_cap", "eb_cap", int),
                ("flash_fb_penalty", "fb_penalty", float),
                ("flash_sb_penalty", "sb_penalty", float),
                ("flash_clean_eb_only", "clean_eb_only", bool),
            ):
                ov = getattr(args, cli_attr, None)
                if ov is not None:
                    flash_credit_kwargs[kw_key] = cast_fn(ov)
            if he_credit_preset not in HE_CREDIT_PRESETS:
                raise ValueError(
                    f"--he-credit-preset must be one of {sorted(HE_CREDIT_PRESETS)}, got {he_credit_preset!r}"
                )
            he_credit_kwargs = dict(HE_CREDIT_PRESETS[he_credit_preset])
            he_clean_ov = getattr(args, "he_clean_he_only", None)
            if he_clean_ov is not None:
                he_credit_kwargs["clean_he_only"] = bool(he_clean_ov)
            if retake_bank_active:
                bank_kwargs: dict[str, Any] = {
                    "capacity": int(getattr(args, "retake_bank_capacity", 2048)),
                    "min_size": int(getattr(args, "retake_bank_min_size", 32)),
                }
                if retake_min_red_alive != 1:
                    bank_kwargs["min_red_alive"] = retake_min_red_alive
                if retake_max_deficit is not None:
                    bank_kwargs["max_red_deficit"] = retake_max_deficit
                if retake_stratify_sites:
                    bank_kwargs["stratify_sites"] = True
                if retake_cleared_prob > 0.0:
                    bank_kwargs["cleared_sample_prob"] = retake_cleared_prob
                retake_bank = PostPlantRetakeBank(**bank_kwargs)

        save_config["he_credit_shaping_resolved"] = float(he_credit_shaping_w)
        save_config["he_credit_preset_resolved"] = str(he_credit_preset)
        if need_he_credit:
            save_config["he_credit_params_resolved"] = dict(he_credit_kwargs)
        save_config["flash_credit_preset_resolved"] = str(flash_credit_preset)
        if need_flash_credit:
            save_config["flash_credit_params_resolved"] = dict(flash_credit_kwargs)
        save_config["retake_cleared_prob_resolved"] = float(retake_cleared_prob)
        save_config["defuse_credit_shaping_resolved"] = float(defuse_credit_shaping_w)
        save_config["defuse_credit_retake_only_resolved"] = bool(defuse_credit_retake_only)

        # Reward weights: Syte-proof defaults + scheduled dense combat shaping (Phase 2A curriculum).
        base_rew_weights_np = np.array(DEFAULT_REWARD_WEIGHTS, dtype=np.float32)
        utility_weight_arg = getattr(args, "utility_weight", None)
        if utility_weight_arg is not None:
            base_rew_weights_np[REW_UTILITY] = np.float32(utility_weight_arg)
        elif flash_credit_shaping_w > 0.0 or he_credit_shaping_w > 0.0:
            base_rew_weights_np[REW_UTILITY] = np.float32(0.20)
        critic_w_np = np.abs(base_rew_weights_np) + 0.1
        critic_w_np[REW_COMBAT] = max(
            abs(combat_weight_init), abs(args.combat_weight_final),
            abs(args.combat_weight) if args.combat_weight is not None else 0.0,
        ) + 0.1
        critic_comp_weights_t = torch.from_numpy(critic_w_np).to(device)
        ent_head_mult = [float(x) for x in str(args.ent_head_mult).split(",")]
        if len(ent_head_mult) != 3:
            raise ValueError("--ent-head-mult must have 3 comma-separated values (move,aim,stance)")
        ladder_steps = sorted(int(float(x)) for x in str(args.save_at_steps).split(",") if x.strip())
        ladder_done: set[int] = {n for n in ladder_steps if n <= global_step}

        # Phase 2B semantic aligner (training-only module, separate from the deployed agent)
        aligner = None
        sem_flash_fuse = 12
        sem_assign_captions = None
        sem_rollout_delta_dense = None
        if args.semantic_coef > 0.0:
            from src.semantic import (
                FLASH_FUSE_TICKS,
                CaptionCatalog,
                SemanticAligner,
                assign_captions,
                jepa_rollout_delta_dense,
                load_caption_embeddings,
                make_embedder,
            )

            sem_flash_fuse = FLASH_FUSE_TICKS
            sem_assign_captions = assign_captions
            sem_rollout_delta_dense = jepa_rollout_delta_dense
            catalog = CaptionCatalog.build()
            cap_emb = load_caption_embeddings(catalog, make_embedder(args.semantic_encoder), args.semantic_cache_dir)
            aligner = SemanticAligner(agent.d_model, cap_emb).to(device)
            print(f"[Semantic] {len(catalog)} captions x {cap_emb.shape[1]}d via {args.semantic_encoder}")

        teacher_lat_proj: nn.Linear | None = (
            nn.Linear(agent.d_model, teacher_agent.d_model, bias=False).to(device)
            if (teacher_agent is not None and int(agent.d_model) != int(teacher_agent.d_model))
            else None
        )
        core_params, jepa_params, radio_params = split_agent_param_groups(agent)
        pyr_dec_params: list[nn.Parameter] = collect_pyramid_decoder_params(agent)
        use_jepa_opt_check = bool(args.use_jepa and getattr(agent, "use_jepa", True))
        phys_lr_floor_resolved: float | None = (
            raw_phys_lr_floor
            if raw_phys_lr_floor is not None
            else (0.50 if use_spatial_wm_active else None)
        )
        decouple_phys_opt = bool(use_jepa_opt_check and phys_lr_floor_resolved is not None)
        phys_params: list[nn.Parameter] = []
        if decouple_phys_opt:
            phys_params = list(agent.phys_mingru.parameters())
            phys_ids = {id(p) for p in phys_params}
            core_params = [p for p in core_params if id(p) not in phys_ids]
        r4_params: list[nn.Parameter] = collect_r4_unbraked_params(agent)
        if r4_params:
            r4_ids = {id(p) for p in r4_params}
            core_params = [p for p in core_params if id(p) not in r4_ids]
            phys_params = [p for p in phys_params if id(p) not in r4_ids]
        dir_head_params: list[nn.Parameter] = (
            list(agent.dir_move_head.parameters())
            if getattr(agent, "dir_move_head", None) is not None
            else []
        )
        if dir_head_params:
            dir_head_ids = {id(p) for p in dir_head_params}
            core_params = [p for p in core_params if id(p) not in dir_head_ids]
            phys_params = [p for p in phys_params if id(p) not in dir_head_ids]
            r4_params = [p for p in r4_params if id(p) not in dir_head_ids]
        dir_move_lr_mult = max(0.0, float(getattr(args, "dir_move_lr_mult", 8.0)))
        save_config["dir_move_lr_mult_resolved"] = float(dir_move_lr_mult) if dir_head_params else None
        fine_aim_params: list[nn.Parameter] = []
        if use_unit_bearing_enc_active:
            excluded_fa_ids = {
                id(p)
                for p in (
                    list(phys_params)
                    + list(r4_params)
                    + list(dir_head_params)
                    + list(jepa_params)
                    + list(radio_params)
                )
            }
            seen_fa_ids: set[int] = set()
            for mod in (getattr(agent, "entity_encoder", None), getattr(agent, "aim_head", None)):
                if mod is not None:
                    for p in mod.parameters():
                        pid = id(p)
                        if pid not in excluded_fa_ids and pid not in seen_fa_ids:
                            seen_fa_ids.add(pid)
                            fine_aim_params.append(p)
            if fine_aim_params:
                fine_aim_ids = {id(p) for p in fine_aim_params}
                core_params = [p for p in core_params if id(p) not in fine_aim_ids]
        save_config["fine_aim_lr_mult_resolved"] = float(fine_aim_lr_mult) if fine_aim_params else None
        callout_params: list[nn.Parameter] = []
        if use_callout_head_active and callout_lr_mult != 1.0:
            excluded_co_ids = {
                id(p)
                for p in (
                    list(phys_params)
                    + list(r4_params)
                    + list(dir_head_params)
                    + list(fine_aim_params)
                    + list(jepa_params)
                    + list(radio_params)
                )
            }
            seen_co_ids: set[int] = set()
            for mod_name in ("callout_head", "call_kind_emb", "call_listener_head"):
                mod = getattr(agent, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        pid = id(p)
                        if pid not in excluded_co_ids and pid not in seen_co_ids:
                            seen_co_ids.add(pid)
                            callout_params.append(p)
            if callout_params:
                callout_ids = {id(p) for p in callout_params}
                core_params = [p for p in core_params if id(p) not in callout_ids]
        save_config["callout_lr_mult_resolved"] = float(callout_lr_mult) if callout_params else None
        save_config["phys_lr_floor_resolved"] = (
            float(phys_lr_floor_resolved) if decouple_phys_opt and phys_lr_floor_resolved is not None else None
        )
        aux_opt_params: list[nn.Parameter] = list(jepa_params) + list(radio_params) + list(pyr_dec_params)
        if aligner is not None:
            aux_opt_params += list(aligner.parameters())
        if radio_anchor_proj is not None:
            aux_opt_params += list(radio_anchor_proj.parameters())
        if radio_rx_heads is not None:
            aux_opt_params += list(radio_rx_heads.parameters())
        if macro_aux_head is not None:
            aux_opt_params += list(macro_aux_head.parameters())
        if teacher_lat_proj is not None:
            aux_opt_params += list(teacher_lat_proj.parameters())
        agent_opt_params = (
            list(core_params)
            + list(phys_params)
            + list(r4_params)
            + list(dir_head_params)
            + list(fine_aim_params)
            + list(callout_params)
            + aux_opt_params
        )

        # Disjoint clipping groups (strictly preserves core/phys/r4/dir_head/fine_aim/jepa/radio/critic/aligner/anchor isolation)
        clip_groups: list[list[nn.Parameter]] = []
        idx_core_gn = -1
        idx_phys_gn = -1
        idx_r4_gn = -1
        idx_dir_head_gn = -1
        idx_fine_aim_gn = -1
        idx_jepa_gn = -1
        idx_pyr_dec_gn = -1
        idx_radio_gn = -1
        idx_aligner_gn = -1
        if core_params:
            idx_core_gn = len(clip_groups)
            clip_groups.append(core_params)
        if phys_params:
            idx_phys_gn = len(clip_groups)
            clip_groups.append(phys_params)
        if r4_params:
            idx_r4_gn = len(clip_groups)
            clip_groups.append(r4_params)
        if dir_head_params:
            idx_dir_head_gn = len(clip_groups)
            clip_groups.append(dir_head_params)
        if fine_aim_params:
            idx_fine_aim_gn = len(clip_groups)
            clip_groups.append(fine_aim_params)
        if jepa_params:
            idx_jepa_gn = len(clip_groups)
            clip_groups.append(jepa_params)
        if pyr_dec_params:
            idx_pyr_dec_gn = len(clip_groups)
            clip_groups.append(pyr_dec_params)
        if radio_params:
            idx_radio_gn = len(clip_groups)
            clip_groups.append(radio_params)
        critic_params = list(critic.parameters())
        if critic_params:
            clip_groups.append(critic_params)
        if aligner is not None:
            aligner_params = list(aligner.parameters())
            if aligner_params:
                idx_aligner_gn = len(clip_groups)
                clip_groups.append(aligner_params)
        if radio_anchor_proj is not None:
            rap_params = list(radio_anchor_proj.parameters())
            if rap_params:
                clip_groups.append(rap_params)
        if radio_rx_heads is not None:
            rrx_params = list(radio_rx_heads.parameters())
            if rrx_params:
                clip_groups.append(rrx_params)
        if macro_aux_head is not None:
            maux_params = list(macro_aux_head.parameters())
            if maux_params:
                clip_groups.append(maux_params)
        if teacher_lat_proj is not None:
            tlat_params = list(teacher_lat_proj.parameters())
            if tlat_params:
                clip_groups.append(tlat_params)
        n_clip_groups = len(clip_groups)

        # Multi-group RL optimizer:
        # Group 0 = core actor/backbone, Group 1 = critic,
        # Group 2 (optional) = auxiliary heads (JEPA/SpatialWM/VQ-Radio/aligner),
        # Group 3 (optional) = decoupled phys_mingru (unstarved from KL-LR actor braking),
        # Group 4 (optional) = unbraked R4 spatial/macro modules (slam_encoder, spatial_mem,
        #                      macro_manager, macro_mingru).
        # --armed-relative-nav: the zero-initialised projections get their own groups (eps 1e-8, a
        # learning-rate multiple), as the zero-init fine-aim heads do; their clip groups are unchanged.
        arn_actor_params: list[nn.Parameter] = (
            list(agent.armed_nav_proj.parameters()) if getattr(agent, "armed_nav_proj", None) is not None else []
        )
        arn_critic_params: list[nn.Parameter] = (
            list(critic.armed_nav_proj.parameters()) if getattr(critic, "armed_nav_proj", None) is not None else []
        )
        arn_ids = {id(p) for p in arn_actor_params + arn_critic_params}
        # --value-hlgauss: the head trains in its own group (eps 1e-8, a learning-rate multiple).
        hlg_params: list[nn.Parameter] = (
            list(critic.hlg_head.parameters()) if getattr(critic, "hlg_head", None) is not None else []
        )
        hlg_ids = {id(p) for p in hlg_params}
        value_hlgauss_lr_mult = float(getattr(args, "value_hlgauss_lr_mult", 4.0))
        if not math.isfinite(value_hlgauss_lr_mult) or value_hlgauss_lr_mult <= 0.0:
            raise ValueError(f"--value-hlgauss-lr-mult must be finite and > 0, got {value_hlgauss_lr_mult}")
        save_config["value_hlgauss_lr_mult_resolved"] = float(value_hlgauss_lr_mult) if hlg_ids else None
        armed_nav_lr_mult = float(getattr(args, "armed_nav_lr_mult", 4.0))
        if not math.isfinite(armed_nav_lr_mult) or armed_nav_lr_mult <= 0.0:
            raise ValueError(f"--armed-nav-lr-mult must be finite and > 0, got {armed_nav_lr_mult}")
        save_config["armed_nav_lr_mult_resolved"] = float(armed_nav_lr_mult) if arn_ids else None
        # Zero-init Slice 2/3 residual adapters get dedicated eps=1e-8 optimizer groups while
        # keeping core_params, r4_params, agent_opt_params, and clip_groups unchanged so existing
        # partition checks and gradient clipping isolation stay intact.
        _pb_mod = getattr(agent, "horizon_pyramid_bottleneck", None)
        pyr_to_actor_params: list[nn.Parameter] = (
            list(_pb_mod.to_actor.parameters())
            if (_pb_mod is not None and getattr(_pb_mod, "to_actor", None) is not None)
            else []
        )
        pyr_to_actor_ids = {id(p) for p in pyr_to_actor_params}
        _cf_mod = getattr(agent, "macro_cf_planner", None)
        cf_to_macro_params: list[nn.Parameter] = (
            list(_cf_mod.to_macro.parameters())
            if (_cf_mod is not None and getattr(_cf_mod, "to_macro", None) is not None)
            else []
        )
        cf_to_macro_ids = {id(p) for p in cf_to_macro_params}
        save_config["pyr_to_actor_lr_mult_resolved"] = float(pyr_to_actor_lr_mult) if pyr_to_actor_ids else None
        save_config["cf_to_macro_lr_mult_resolved"] = float(cf_to_macro_lr_mult) if cf_to_macro_ids else None
        save_config["cf_epochs_resolved"] = int(cf_epochs) if use_macro_cf_active else None
        save_config["cf_minibatch_size_resolved"] = int(cf_minibatch_size) if use_macro_cf_active else None
        opt_groups: list[dict[str, Any]] = [
            {
                "params": [
                    p for p in core_params
                    if id(p) not in arn_ids and id(p) not in pyr_to_actor_ids
                ],
                "lr": args.lr,
            },
            {"params": [p for p in critic_params if id(p) not in arn_ids and id(p) not in hlg_ids], "lr": args.lr},
        ]
        idx_opt_aux = -1
        has_aux_opt_group = len(aux_opt_params) > 0
        if has_aux_opt_group:
            idx_opt_aux = len(opt_groups)
            opt_groups.append({"params": aux_opt_params, "lr": args.lr})
        idx_opt_phys = -1
        if decouple_phys_opt and phys_params:
            idx_opt_phys = len(opt_groups)
            opt_groups.append({"params": phys_params, "lr": args.lr})
        idx_opt_r4 = -1
        r4_opt_params = [p for p in r4_params if id(p) not in cf_to_macro_ids]
        if r4_opt_params:
            idx_opt_r4 = len(opt_groups)
            opt_groups.append({"params": r4_opt_params, "lr": args.lr})
        idx_opt_pyr_to_actor = -1
        if pyr_to_actor_params:
            idx_opt_pyr_to_actor = len(opt_groups)
            opt_groups.append(
                {"params": pyr_to_actor_params, "lr": min(1e-3, pyr_to_actor_lr_mult * float(args.lr)), "eps": 1e-8}
            )
        idx_opt_cf_to_macro = -1
        if cf_to_macro_params:
            idx_opt_cf_to_macro = len(opt_groups)
            opt_groups.append(
                {"params": cf_to_macro_params, "lr": min(1e-3, cf_to_macro_lr_mult * float(args.lr)), "eps": 1e-8}
            )
        idx_opt_dir_head = -1
        if dir_head_params:
            idx_opt_dir_head = len(opt_groups)
            opt_groups.append({"params": dir_head_params, "lr": min(2e-3, dir_move_lr_mult * float(args.lr)), "eps": 1e-8})
        idx_opt_fine_aim = -1
        if fine_aim_params:
            idx_opt_fine_aim = len(opt_groups)
            opt_groups.append({"params": fine_aim_params, "lr": min(1e-3, fine_aim_lr_mult * float(args.lr)), "eps": 1e-8})
        idx_opt_callout = -1
        if callout_params:
            idx_opt_callout = len(opt_groups)
            co_cap = 3e-3 if callout_bc_coef_init > 0.0 else 1e-3
            opt_groups.append({"params": callout_params, "lr": min(co_cap, callout_lr_mult * float(args.lr)), "eps": 1e-8})
        idx_opt_arn_actor = -1
        idx_opt_arn_critic = -1
        if arn_actor_params:
            idx_opt_arn_actor = len(opt_groups)
            opt_groups.append(
                {"params": arn_actor_params, "lr": min(1e-3, armed_nav_lr_mult * float(args.lr)), "eps": 1e-8}
            )
        if arn_critic_params:
            idx_opt_arn_critic = len(opt_groups)
            opt_groups.append(
                {"params": arn_critic_params, "lr": min(1e-3, armed_nav_lr_mult * float(args.lr)), "eps": 1e-8}
            )
        idx_opt_hlg = -1
        if hlg_params:
            idx_opt_hlg = len(opt_groups)
            opt_groups.append(
                {"params": hlg_params, "lr": min(1e-3, value_hlgauss_lr_mult * float(args.lr)), "eps": 1e-8}
            )
        n_opt_params = sum(len(g["params"]) for g in opt_groups)
        n_opt_unique = len({id(p) for g in opt_groups for p in g["params"]})
        if arn_ids and (n_opt_params != n_opt_unique or not arn_ids <= {id(p) for g in opt_groups for p in g["params"]}):
            raise RuntimeError("armed-nav projections must sit in exactly one optimizer group")
        if hlg_ids and (n_opt_params != n_opt_unique or not hlg_ids <= {id(p) for g in opt_groups for p in g["params"]}):
            raise RuntimeError("the HL-Gauss head must sit in exactly one optimizer group")
        if pyr_to_actor_ids and (n_opt_params != n_opt_unique or not pyr_to_actor_ids <= {id(p) for g in opt_groups for p in g["params"]}):
            raise RuntimeError("horizon_pyramid_bottleneck.to_actor must sit in exactly one optimizer group")
        if cf_to_macro_ids and (n_opt_params != n_opt_unique or not cf_to_macro_ids <= {id(p) for g in opt_groups for p in g["params"]}):
            raise RuntimeError("macro_cf_planner.to_macro must sit in exactly one optimizer group")
        optimizer = torch.optim.Adam(
            opt_groups,
            lr=args.lr,
            eps=1e-5,
            fused=(device.type == "cuda"),
        )
        lr_final = (0.1 * float(args.lr)) if getattr(args, "lr_final", None) is None else float(args.lr_final)
        pfsp_scripted_floor = float(getattr(args, "pfsp_scripted_floor", 0.50))
        pfsp_ramp_frac = float(getattr(args, "pfsp_ramp_frac", 0.15))
        semantic_warmup_frac = float(getattr(args, "semantic_warmup_frac", 0.10))
        ldcb_every = max(1, int(getattr(args, "ldcb_every", 4)))

        use_amp = bool(args.amp and device.type == "cuda")
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

        compile_arg = getattr(args, "compile", None)
        use_compile = bool(device.type == "cuda") if compile_arg is None else bool(compile_arg and device.type == "cuda")
        compile_mode = str(getattr(args, "compile_mode", "reduce-overhead"))
        compile_active = bool(use_compile and not use_compile_blocked)
        save_config["compile_active"] = compile_active

        # GPU-resident rollout buffers (T+1 on self/tok/tmask for zero-cat GPU shaping & bootstrap).
        t_len = int(args.rollout_len)
        k_sem = max(1, int(args.semantic_horizon))
        sem_active_static = (aligner is not None) and (sem_rollout_delta_dense is not None) and (k_sem <= t_len)

        buf_self = torch.zeros((t_len + 1, n_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
        buf_ray = torch.zeros((t_len, n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=device)
        buf_tok = torch.zeros((t_len + 1, n_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, device=device)
        buf_tmask = torch.zeros((t_len + 1, n_streams, MAX_TOKENS), dtype=torch.uint8, device=device)
        buf_rc_env = torch.zeros((t_len, n_envs, RULE_CARD_DIM), dtype=torch.float32, device=device)
        buf_gs_env = torch.zeros((t_len, n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, device=device)
        last_ray_t = torch.zeros((n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=device)
        last_rc_env_t = torch.zeros((n_envs, RULE_CARD_DIM), dtype=torch.float32, device=device)
        last_gs_env_t = torch.zeros((n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, device=device)
        buf_nav: torch.Tensor | None = (
            torch.zeros((t_len + 1, n_streams, NAV_OBS_DIM), dtype=torch.float32, device=device)
            if collect_nav_obs
            else None
        )
        buf_audio: torch.Tensor | None = (
            torch.zeros((t_len + 1, n_streams, AUDIO_EARS, AUDIO_DIM), dtype=torch.float32, device=device)
            if use_audio_stem_active
            else None
        )
        buf_vis: torch.Tensor | None = (
            torch.zeros((t_len + 1, n_streams, VIS_H, VIS_W, VIS_C), dtype=torch.float32, device=device)
            if use_pixel_stem_active
            else None
        )
        # Phase R4a compact uint8 SLAM rollout buffer (~63 MB @ T=64, 512 envs)
        buf_slam: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS), dtype=torch.uint8, device=device)
            if use_slam_obs_active
            else None
        )
        # Phase R4 MacroAuxHistoryRing per-tick history tensors
        buf_h_det: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.d_model), dtype=torch.float32, device=device)
            if macro_aux_ring is not None
            else None
        )
        buf_h_macro_in: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.macro_dim), dtype=torch.float32, device=device)
            if (use_macro_mingru_active and (macro_aux_ring is not None or smdp_active))
            else None
        )
        scratch_next_self: torch.Tensor | None = (
            torch.zeros((n_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
            if smdp_active
            else None
        )
        scratch_next_gs_env: torch.Tensor | None = (
            torch.zeros((n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, device=device)
            if use_macro_manager_active
            else None
        )
        buf_cmap_env: torch.Tensor | None = (
            torch.zeros((t_len, n_envs, CRITIC_MAP_DIM), dtype=torch.float32, device=device)
            if use_critic_map_active
            else None
        )
        need_static_tiles_rollout = bool(use_spatial_wm_active or use_horizon_pyramid_active)
        buf_static_tiles_env: torch.Tensor | None = (
            torch.zeros((t_len, n_envs, MAP_H, MAP_W), dtype=torch.uint8, device=device)
            if need_static_tiles_rollout
            else None
        )
        cur_static_tiles_env: torch.Tensor | None = (
            torch.zeros((n_envs, MAP_H, MAP_W), dtype=torch.uint8, device=device)
            if need_static_tiles_rollout
            else None
        )
        pin_static_tiles: torch.Tensor | None = (
            torch.zeros((n_envs, MAP_H, MAP_W), dtype=torch.uint8, pin_memory=(device.type == "cuda"))
            if (need_static_tiles_rollout and not use_cuda_sim)
            else None
        )
        pin_static_tiles_np: np.ndarray | None = (
            pin_static_tiles.numpy() if pin_static_tiles is not None else None
        )
        need_env_dims_rollout = bool(
            use_spatial_wm_active or use_slam_obs_active or use_spatial_mem_active or use_horizon_pyramid_active
        )
        buf_term_gs_env: torch.Tensor | None = (
            torch.zeros((t_len, n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, device=device)
            if use_horizon_pyramid_active
            else None
        )
        buf_raw_winner_np: np.ndarray | None = (
            np.full((t_len, n_envs), -2, dtype=np.int8) if use_horizon_pyramid_active else None
        )
        buf_raw_reason_np: np.ndarray | None = (
            np.full((t_len, n_envs), -1, dtype=np.int8) if use_horizon_pyramid_active else None
        )
        buf_raw_winner_gpu: torch.Tensor | None = (
            torch.full((t_len, n_envs), -2, dtype=torch.long, device=device)
            if use_horizon_pyramid_active
            else None
        )
        buf_raw_reason_gpu: torch.Tensor | None = (
            torch.full((t_len, n_envs), -1, dtype=torch.long, device=device)
            if use_horizon_pyramid_active
            else None
        )
        last_pyr_metrics: dict[str, float] = {}
        last_cf_metrics: dict[str, float] = {}
        buf_swm_env_dims_env: torch.Tensor | None = (
            torch.full((t_len, n_envs), float(OBS_POS_SCALE), dtype=torch.float32, device=device)
            if need_env_dims_rollout
            else None
        )
        cur_swm_env_dims_env: torch.Tensor | None = (
            torch.full((n_envs,), float(OBS_POS_SCALE), dtype=torch.float32, device=device)
            if need_env_dims_rollout
            else None
        )
        pin_swm_env_dims: torch.Tensor | None = (
            torch.full((n_envs,), float(OBS_POS_SCALE), dtype=torch.float32, pin_memory=(device.type == "cuda"))
            if need_env_dims_rollout
            else None
        )
        pin_swm_env_dims_np: np.ndarray | None = (
            pin_swm_env_dims.numpy() if pin_swm_env_dims is not None else None
        )
        static_tiles_dirty_rollout = True
        env_dims_dirty_rollout = True
        last_cmap_env_t: torch.Tensor | None = (
            torch.zeros((n_envs, CRITIC_MAP_DIM), dtype=torch.float32, device=device)
            if use_critic_map_active
            else None
        )

        buf_prev_act = torch.zeros((t_len, n_streams, ACTION_OH_DIM), dtype=torch.float32, device=device)
        buf_move = torch.zeros((t_len, n_streams), dtype=torch.int64, device=device)
        buf_aim = torch.zeros((t_len, n_streams), dtype=torch.int64, device=device)
        buf_stance = torch.zeros((t_len, n_streams), dtype=torch.int64, device=device)
        buf_callout: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.int64, device=device)
            if use_callout_head_active
            else None
        )
        buf_callout_mask: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, int(getattr(agent, "num_callout_acts", NUM_CALLOUT_ACTS))), dtype=torch.bool, device=device)
            if use_callout_head_active
            else None
        )
        use_callout_bc_static = bool(use_callout_head_active and callout_bc_coef_init > 0.0)
        buf_callout_bc_tgt: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.int64, device=device)
            if use_callout_bc_static
            else None
        )
        callout_bc_teacher: CalloutBCTeacher | None = (
            CalloutBCTeacher(n_streams) if use_callout_bc_static else None
        )
        buf_logp = torch.zeros((t_len, n_streams), dtype=torch.float32, device=device)
        buf_val = torch.zeros((t_len, n_streams, NUM_REW_COMPS), dtype=torch.float32, device=device)
        buf_rew = torch.zeros((t_len, n_streams, NUM_REW_COMPS), dtype=torch.float32, device=device)
        buf_done = torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
        # Issue #423 V4: opt-in VLM tactical coach (lazy import; nothing changes when the flag is off).
        vlm_coach_ground_np: np.ndarray | None = None
        if bool(getattr(args, "vlm_tactical_coach", False)):
            from src.vlm_coach import CoachRolloutHooks, VLMTacticalCoach, select_coach_envs

            coach_envs = select_coach_envs(stream_to_env_np, stream_team_ids_np, int(args.vlm_coach_envs))
            vlm_coach = VLMTacticalCoach(
                coach_envs=coach_envs,
                team_size=team_size,
                stride_s=float(args.vlm_coach_stride_s),
                workers=int(args.vlm_coach_workers),
                backend="process",
                url=str(args.vlm_coach_url),
                shuffle_labels=bool(args.vlm_coach_shuffle_labels),
                seed=int(args.seed),
            )
            try:
                vlm_coach_hooks = CoachRolloutHooks(
                    vlm_coach,
                    stream_to_env=stream_to_env_np,
                    stream_team=stream_team_ids_np,
                    shaping_coef=float(args.vlm_coach_shaping_coef),
                    radio_hold_ticks=int(args.vlm_coach_radio_hold_ticks),
                )
            except BaseException:
                vlm_coach.close()
                raise
            if int(args.vlm_coach_radio_hold_ticks) > 0:
                vlm_coach_ground_np = np.full((t_len, n_streams), -1, dtype=np.int64)
            print(f"[VLM-COACH] envs={coach_envs} url={args.vlm_coach_url} "
                  f"shaping_coef={args.vlm_coach_shaping_coef} radio_hold={args.vlm_coach_radio_hold_ticks} "
                  f"shuffle={bool(args.vlm_coach_shuffle_labels)}")
        buf_done_prev = torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
        buf_alive = torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
        # Issue #278 C1/C2: whether each agent is alive after step t, read from that step's own
        # observation before any reset or retake restore (buf_alive[t + 1] is already the next round
        # on a done tick). Allocated only with --per-agent-termination or --life-value > 0, so a run
        # without them is unchanged.
        per_agent_termination_active = bool(getattr(args, "per_agent_termination", False))
        need_alive_after = per_agent_termination_active or (life_value > 0.0)
        buf_alive_after: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.bool, device=device) if need_alive_after else None
        )
        pat_deaths_t: torch.Tensor | None = None
        life_value_deaths_t: torch.Tensor | None = None
        # T3 (issue #265): built only when the penalty is on, so a run at 0 is unchanged.
        t3_osc_tracker: T3OscTracker | None = None
        t3_posture_env_np: np.ndarray | None = None
        t3_buf_posture_np: np.ndarray | None = None
        t3_anti_stall_scale = 0.0
        t3_pen_ticks_u = 0
        t3_alive_ticks_u = 0
        if t3_osc_penalty > 0.0:
            w_anti_stall = float(base_rew_weights_np[REW_ANTI_STALL])
            if w_anti_stall <= 0.0:
                raise ValueError(f"--t3-osc-penalty needs a positive anti-stall weight, got {w_anti_stall}")
            # The PPO advantage weights each channel, so -penalty / w costs exactly `penalty` round-win units.
            t3_anti_stall_scale = t3_osc_penalty / w_anti_stall
            t3_osc_tracker = T3OscTracker(n_streams, device)
            t3_posture_env_np = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            t3_buf_posture_np = np.zeros((t_len, n_streams), dtype=np.uint8)

        # Lightweight CPU buffers ONLY for CPU event caption backdating (Phase 2B) & CTDE flash credit (Phase 3B).
        buf_self_cpu: np.ndarray | None = (
            np.zeros((t_len, n_streams, SELF_OBS_DIM), dtype=np.float32) if aligner is not None else None
        )
        buf_done_cpu = np.zeros((t_len, n_streams), dtype=np.bool_)
        pin_cap: torch.Tensor | None = (
            torch.full((t_len, n_streams), -1, dtype=torch.int64, pin_memory=(device.type == "cuda"))
            if aligner is not None
            else None
        )
        buf_cap: np.ndarray | None = pin_cap.numpy() if pin_cap is not None else None
        buf_cap_gpu: torch.Tensor | None = (
            torch.full((t_len, n_streams), -1, dtype=torch.int64, device=device)
            if aligner is not None
            else None
        )
        buf_fl_thrown: np.ndarray | None = (
            np.zeros((t_len, n_streams), dtype=np.uint8) if need_flash_credit else None
        )
        buf_fl_eb: np.ndarray | None = (
            np.zeros((t_len, n_streams), dtype=np.uint8) if need_flash_credit else None
        )
        buf_fl_fb: np.ndarray | None = (
            np.zeros((t_len, n_streams), dtype=np.uint8) if need_flash_credit else None
        )
        buf_fl_sb: np.ndarray | None = (
            np.zeros((t_len, n_streams), dtype=np.uint8) if need_flash_credit else None
        )
        pin_util_bc: torch.Tensor | None = (
            torch.zeros((n_streams,), dtype=torch.bool, pin_memory=(device.type == "cuda"))
            if use_util_bc_static
            else None
        )
        pin_util_bc_np: np.ndarray | None = pin_util_bc.numpy() if pin_util_bc is not None else None
        buf_util_bc_mask: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
            if use_util_bc_static
            else None
        )
        he_credit_tracker: Any = (
            he_credit_tracker_cls(t_len, n_streams, fuse_ticks=he_fuse_ticks)
            if (need_he_credit and he_credit_tracker_cls is not None)
            else None
        )
        buf_geo: torch.Tensor | None = (
            torch.full((t_len + 1, n_streams), float("nan"), dtype=torch.float32, device=device)
            if use_bfs_retake_active
            else None
        )
        buf_geo_ab: torch.Tensor | None = (
            torch.full((t_len + 1, n_streams, 2), BFS_UNREACHABLE, dtype=torch.uint8, device=device)
            if use_geo_approach_active
            else None
        )
        buf_rst_h_phys: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.phys_dim), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        buf_rst_h_social: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.social_dim), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        buf_rst_prev_h: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.d_model), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        buf_rst_has_prev: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
            if retake_preserve_state_active
            else None
        )
        buf_rst_h_macro: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent.macro_dim), dtype=torch.float32, device=device)
            if (retake_preserve_state_active and use_macro_mingru_active)
            else None
        )
        buf_rst_h_spatial_mem: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM), dtype=torch.float32, device=device)
            if (retake_preserve_state_active and use_spatial_mem_active)
            else None
        )
        last_rst_h_phys: torch.Tensor | None = (
            torch.zeros((n_streams, agent.phys_dim), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        last_rst_h_social: torch.Tensor | None = (
            torch.zeros((n_streams, agent.social_dim), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        last_rst_prev_h: torch.Tensor | None = (
            torch.zeros((n_streams, agent.d_model), dtype=torch.float32, device=device)
            if retake_preserve_state_active
            else None
        )
        last_rst_has_prev: torch.Tensor | None = (
            torch.zeros((n_streams,), dtype=torch.bool, device=device)
            if retake_preserve_state_active
            else None
        )
        last_rst_h_macro: torch.Tensor | None = (
            torch.zeros((n_streams, agent.macro_dim), dtype=torch.float32, device=device)
            if (retake_preserve_state_active and use_macro_mingru_active)
            else None
        )
        last_rst_h_spatial_mem: torch.Tensor | None = (
            torch.zeros((n_streams, SPATIAL_MEM_CELLS, SPATIAL_MEM_DIM), dtype=torch.float32, device=device)
            if (retake_preserve_state_active and use_spatial_mem_active)
            else None
        )
        last_rst_dirty = False

        buf_radio_prev_emb: torch.Tensor | None = (
            torch.zeros((t_len, n_squads, team_size, VQ_CODE_DIM), dtype=torch.float32, device=device)
            if use_vq_radio_active
            else None
        )
        buf_radio_mask: torch.Tensor | None = (
            torch.zeros((t_len, n_squads, team_size, team_size), dtype=torch.bool, device=device)
            if use_vq_radio_active
            else None
        )
        buf_macro_opt: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.long, device=device)
            if use_macro_manager_active
            else None
        )
        buf_mradio_prev_emb: torch.Tensor | None = (
            torch.zeros((t_len, n_squads, team_size, MACRO_RADIO_DIM), dtype=torch.float32, device=device)
            if use_macro_radio_active
            else None
        )
        buf_mradio_prev_code: torch.Tensor | None = (
            torch.zeros((t_len, n_squads, team_size), dtype=torch.long, device=device)
            if use_macro_radio_active
            else None
        )
        buf_mradio_mask: torch.Tensor | None = (
            torch.zeros((t_len, n_squads, team_size, team_size), dtype=torch.bool, device=device)
            if use_macro_radio_active
            else None
        )
        buf_mradio_latch_src: torch.Tensor | None = (
            torch.full((t_len, n_squads, team_size), -1, dtype=torch.long, device=device)
            if use_macro_radio_active
            else None
        )
        squad_mradio_latch_tick: torch.Tensor | None = (
            torch.full((n_squads, team_size), -1, dtype=torch.long, device=device)
            if use_macro_radio_active
            else None
        )
        revive_ze_buf: torch.Tensor | None = (
            torch.empty((t_len * n_streams, VQ_CODE_DIM), dtype=torch.float32, device=device)
            if use_vq_radio_active
            else None
        )
        revive_alive_buf: torch.Tensor | None = (
            torch.empty((t_len * n_streams,), dtype=torch.bool, device=device)
            if use_vq_radio_active
            else None
        )

        # Preallocated epoch-invariant target buffers on GPU
        buf_ema_m: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, NUM_MOVE_DIRS), dtype=torch.float32, device=device)
            if ema_agent is not None
            else None
        )
        buf_ema_a: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent_num_aim_deltas), dtype=torch.float32, device=device)
            if ema_agent is not None
            else None
        )
        buf_ema_s: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, agent_num_stance_acts), dtype=torch.float32, device=device)
            if ema_agent is not None
            else None
        )
        # Preallocated frozen-teacher target buffers + persistent multi-chunk teacher state (Slice CT-2)
        buf_teacher_m: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, NUM_MOVE_DIRS), dtype=torch.float32, device=device)
            if teacher_agent is not None
            else None
        )
        buf_teacher_a: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, teacher_num_aim_deltas), dtype=torch.float32, device=device)
            if teacher_agent is not None
            else None
        )
        buf_teacher_s_raw: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, teacher_num_stance_acts), dtype=torch.float32, device=device)
            if teacher_agent is not None
            else None
        )
        buf_teacher_h: torch.Tensor | None = (
            torch.zeros((t_len, n_streams, teacher_agent.d_model), dtype=torch.float32, device=device)
            if teacher_agent is not None
            else None
        )
        teacher_needs_radio_range = bool(
            teacher_agent is not None
            and (
                (getattr(teacher_agent, "use_vq_radio", False) and teacher_agent.vq_radio is not None)
                or (getattr(teacher_agent, "use_macro_radio", False) and teacher_agent.macro_radio is not None)
            )
        )
        buf_radio_range_env: torch.Tensor | None = (
            torch.zeros((t_len, n_envs), dtype=torch.float32, device=device)
            if teacher_needs_radio_range
            else None
        )
        teacher_state: TeacherRolloutState | None = (
            init_teacher_rollout_state(teacher_agent, n_squads, team_size, device)
            if teacher_agent is not None
            else None
        )

        # 1-tick pinned CPU staging tensors (only pinned for CPU sim backend; CUDA sim stays in VRAM)
        pin = (device.type == "cuda") and (not use_cuda_sim)
        pin_self = torch.empty((n_streams, SELF_OBS_DIM), dtype=torch.float32, pin_memory=pin)
        pin_ray = torch.empty((n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, pin_memory=pin)
        pin_tok = torch.empty((n_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=pin)
        pin_tmask = torch.empty((n_streams, MAX_TOKENS), dtype=torch.uint8, pin_memory=pin)
        pin_rc_env = torch.empty((n_envs, RULE_CARD_DIM), dtype=torch.float32, pin_memory=pin)
        pin_gs_env = torch.empty((n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, pin_memory=pin)
        pin_rew = torch.empty((n_streams, NUM_REW_COMPS), dtype=torch.float32, pin_memory=pin)
        pin_done = torch.empty((n_streams,), dtype=torch.bool, pin_memory=pin)
        pin_done_env = torch.empty((n_envs,), dtype=torch.bool, pin_memory=pin)
        pin_radio_range = torch.empty((n_envs,), dtype=torch.float32, pin_memory=(device.type == "cuda"))
        pin_acts = torch.empty((n_streams, 3), dtype=torch.uint8, pin_memory=pin)
        pin_nav: torch.Tensor | None = (
            torch.empty((n_streams, NAV_OBS_DIM), dtype=torch.float32, pin_memory=pin)
            if collect_nav_obs
            else None
        )
        pin_nav_np: np.ndarray | None = pin_nav.numpy() if pin_nav is not None else None
        pin_audio: torch.Tensor | None = (
            torch.empty((n_streams, AUDIO_EARS, AUDIO_DIM), dtype=torch.float32, pin_memory=pin)
            if use_audio_stem_active
            else None
        )
        pin_audio_np: np.ndarray | None = pin_audio.numpy() if pin_audio is not None else None
        pin_vis: torch.Tensor | None = (
            torch.empty((n_streams, VIS_H, VIS_W, VIS_C), dtype=torch.float32, pin_memory=pin)
            if use_pixel_stem_active
            else None
        )
        pin_vis_np: np.ndarray | None = pin_vis.numpy() if pin_vis is not None else None
        pin_slam: torch.Tensor | None = (
            torch.empty((n_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS), dtype=torch.uint8, pin_memory=pin)
            if (use_slam_obs_active and not use_cuda_sim)
            else None
        )
        pin_slam_np: np.ndarray | None = pin_slam.numpy() if pin_slam is not None else None
        pin_cmap_env: torch.Tensor | None = (
            torch.empty((n_envs, CRITIC_MAP_DIM), dtype=torch.float32, pin_memory=pin)
            if use_critic_map_active
            else None
        )
        pin_cmap_env_np: np.ndarray | None = pin_cmap_env.numpy() if pin_cmap_env is not None else None
        pin_geo: torch.Tensor | None = (
            torch.empty((n_streams,), dtype=torch.float32, pin_memory=pin) if use_bfs_retake_active else None
        )
        pin_geo_np: np.ndarray | None = pin_geo.numpy() if pin_geo is not None else None
        geo_scratch: np.ndarray | None = (
            np.empty((n_envs, MAX_AGENTS), dtype=np.float32) if use_bfs_retake_active else None
        )
        pin_geo_ab: torch.Tensor | None = (
            torch.empty((n_streams, 2), dtype=torch.uint8, pin_memory=pin)
            if (use_geo_approach_active and not use_cuda_sim)
            else None
        )
        pin_geo_ab_np: np.ndarray | None = pin_geo_ab.numpy() if pin_geo_ab is not None else None

        pin_self_np = pin_self.numpy()
        pin_ray_np = pin_ray.numpy()
        pin_tok_np = pin_tok.numpy()
        pin_tmask_np = pin_tmask.numpy()
        pin_rc_env_np = pin_rc_env.numpy()
        pin_gs_env_np = pin_gs_env.numpy()
        pin_rew_np = pin_rew.numpy()
        pin_done_np = pin_done.numpy()
        pin_done_env_np = pin_done_env.numpy()
        pin_radio_range_np = pin_radio_range.numpy()
        pin_acts_np = pin_acts.numpy()
        done_env_t = torch.zeros((n_envs,), dtype=torch.bool, device=device)

        ldcb_opp_bot = None
        ldcb_pre_step_accepts_radio_bus = False
        if args.ldcb_proposer != "none":
            from src.ldcb import LDCBManager, make_proposer

            ldcb = LDCBManager(
                team_size,
                make_proposer(
                    args.ldcb_proposer,
                    seed=args.seed,
                    llm_model=args.ldcb_llm_model,
                    num_aim_deltas=agent_num_aim_deltas,
                    num_stance_acts=agent_num_stance_acts,
                ),
                device,
                horizon=args.ldcb_horizon,
                n_seeds=args.ldcb_seeds,
                k_candidates=args.ldcb_k,
                tau=args.ldcb_tau,
                gamma=args.gamma,
                max_triggers=args.ldcb_max_triggers,
                beta=args.ldcb_beta,
                seed=args.seed,
            )
            ldcb_opp_bot = (
                make_bot("tactical", seed=args.seed + 999, ammo_cqb=True)
                if train_ammo_cqb_bots_arg
                else make_bot("tactical", seed=args.seed + 999)
            )
            ldcb_pre_step_accepts_radio_bus = "radio_bus" in inspect.signature(ldcb.detector.pre_step).parameters
            print(
                f"[LDCB] proposer={args.ldcb_proposer} H={args.ldcb_horizon} seeds={args.ldcb_seeds} "
                f"tau={args.ldcb_tau} every={ldcb_every}"
            )

        # (env, agent slot) -> learner stream index (or -1) for privileged event attribution.
        slot_to_stream = np.full((n_envs, MAX_AGENTS), -1, dtype=np.int64)
        if n_scr_b > 0:
            slot_to_stream[sl_scr_b, :team_size] = np.arange(st_scr_b0, st_scr_b1).reshape(n_scr_b, team_size)
        if n_scr_r > 0:
            slot_to_stream[sl_scr_r, team_size:n_active] = np.arange(st_scr_r0, st_scr_r1).reshape(n_scr_r, team_size)
        if n_snap_b > 0:
            slot_to_stream[sl_snap_b, :team_size] = np.arange(st_snap_b0, st_snap_b1).reshape(n_snap_b, team_size)
        if n_snap_r > 0:
            slot_to_stream[sl_snap_r, team_size:n_active] = np.arange(st_snap_r0, st_snap_r1).reshape(
                n_snap_r, team_size
            )
        if n_dual > 0:
            slot_to_stream[sl_dual, :n_active] = np.arange(st_dual0, st_dual1).reshape(n_dual, n_active)

        # Scratch action arrays for stepping C99 engine (and GPU-resident equivalents for --sim-backend cuda).
        move_full = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
        aim_full = np.full((n_envs, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
        act_full = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
        callout_full: np.ndarray | None = (
            np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            if ((use_callout_head_active or mixed_ctrl is not None) and not use_cuda_sim)
            else None
        )
        posture_full: np.ndarray | None = (
            np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            if (train_auto_posture_active and not use_cuda_sim)
            else None
        )
        move_full_gpu: torch.Tensor | None = None
        aim_full_gpu: torch.Tensor | None = None
        act_full_gpu: torch.Tensor | None = None
        callout_full_gpu: torch.Tensor | None = None
        posture_full_gpu: torch.Tensor | None = None
        auto_posture_ctrl: GpuBatchAutoPosture | None = (
            GpuBatchAutoPosture(
                n_envs=n_envs,
                n_agents=n_active,
                device=(device if use_cuda_sim else "cpu"),
            )
            if train_auto_posture_active
            else None
        )
        ap_flags_np: np.ndarray | None = (
            np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            if (train_auto_posture_active and not use_cuda_sim)
            else None
        )
        ap_seat_mask_np: np.ndarray | None = (
            np.ones((n_envs, n_active), dtype=bool)
            if (train_auto_posture_active and has_single_envs)
            else None
        )
        ap_seat_mask_t: torch.Tensor | None = (
            torch.from_numpy(ap_seat_mask_np)
            if (ap_seat_mask_np is not None and not use_cuda_sim)
            else None
        )
        pin_ap_seat_mask: torch.Tensor | None = None
        pin_ap_seat_mask_np: np.ndarray | None = None
        ap_seat_mask_gpu: torch.Tensor | None = None
        ap_crouch_gpu: torch.Tensor | None = (
            torch.zeros((), dtype=torch.int64, device=device)
            if (train_auto_posture_active and use_cuda_sim)
            else None
        )
        ap_prone_gpu: torch.Tensor | None = (
            torch.zeros((), dtype=torch.int64, device=device)
            if (train_auto_posture_active and use_cuda_sim)
            else None
        )
        ap_alive_gpu: torch.Tensor | None = (
            torch.zeros((), dtype=torch.int64, device=device)
            if (train_auto_posture_active and use_cuda_sim)
            else None
        )
        geo_scratch_gpu: torch.Tensor | None = None
        pin_dones_u8: torch.Tensor | None = None
        pin_dones_u8_np: np.ndarray | None = None
        gpu_dones_and_plant: torch.Tensor | None = None
        gpu_gs_prev_retake: torch.Tensor | None = None
        gpu_gs_next_retake: torch.Tensor | None = None
        gpu_env_is_retake: torch.Tensor | None = None
        pin_env_is_retake: torch.Tensor | None = None
        pin_env_is_retake_np: np.ndarray | None = None
        pin_gs_retake: torch.Tensor | None = None
        pin_gs_retake_np: np.ndarray | None = None
        pin_gs_next_retake: torch.Tensor | None = None
        pin_gs_next_retake_np: np.ndarray | None = None
        scr_stream: torch.cuda.Stream | None = None
        n_scr_max = (e_dual0 if pfsp_partitioned else n_envs) if has_single_envs else 0
        gpu_scr_self: torch.Tensor | None = None
        gpu_scr_ray: torch.Tensor | None = None
        gpu_scr_tok: torch.Tensor | None = None
        gpu_scr_tmask: torch.Tensor | None = None
        pin_scr_self: torch.Tensor | None = None
        pin_scr_ray: torch.Tensor | None = None
        pin_scr_tok: torch.Tensor | None = None
        pin_scr_tmask: torch.Tensor | None = None
        pin_scr_self_np: np.ndarray | None = None
        pin_scr_ray_np: np.ndarray | None = None
        pin_scr_tok_np: np.ndarray | None = None
        pin_scr_tmask_np: np.ndarray | None = None
        pin_scr_move: torch.Tensor | None = None
        pin_scr_aim: torch.Tensor | None = None
        pin_scr_act: torch.Tensor | None = None
        pin_scr_posture: torch.Tensor | None = None
        pin_scr_move_np: np.ndarray | None = None
        pin_scr_aim_np: np.ndarray | None = None
        pin_scr_act_np: np.ndarray | None = None
        pin_scr_posture_np: np.ndarray | None = None
        gpu_scr_move: torch.Tensor | None = None
        gpu_scr_aim: torch.Tensor | None = None
        gpu_scr_act: torch.Tensor | None = None
        gpu_scr_posture: torch.Tensor | None = None
        dummy_scr_rc: np.ndarray | None = None
        dummy_scr_gs: np.ndarray | None = None
        if use_cuda_sim:
            move_full_gpu = torch.zeros((n_envs, MAX_AGENTS), dtype=torch.uint8, device=device)
            aim_full_gpu = torch.full((n_envs, MAX_AGENTS), AIM_IDX_ZERO, dtype=torch.uint8, device=device)
            act_full_gpu = torch.zeros((n_envs, MAX_AGENTS), dtype=torch.uint8, device=device)
            if use_callout_head_active or mixed_ctrl is not None:
                callout_full_gpu = torch.zeros((n_envs, MAX_AGENTS), dtype=torch.uint8, device=device)
            if train_auto_posture_active:
                posture_full_gpu = torch.zeros((n_envs, MAX_AGENTS), dtype=torch.uint8, device=device)
                if has_single_envs:
                    pin_ap_seat_mask = torch.ones((n_envs, n_active), dtype=torch.bool, pin_memory=True)
                    pin_ap_seat_mask_np = pin_ap_seat_mask.numpy()
                    ap_seat_mask_gpu = torch.ones((n_envs, n_active), dtype=torch.bool, device=device)
            if use_bfs_retake_active:
                geo_scratch_gpu = torch.empty((n_envs, MAX_AGENTS), dtype=torch.float32, device=device)
            pin_dones_u8 = torch.empty((n_envs + 2,), dtype=torch.uint8, pin_memory=True)
            pin_dones_u8_np = pin_dones_u8.numpy()
            gpu_dones_and_plant = torch.zeros((n_envs + 2,), dtype=torch.uint8, device=device)
            if retake_bank is not None:
                gpu_gs_prev_retake = torch.empty((n_envs, 16), dtype=torch.float32, device=device)
                gpu_gs_next_retake = torch.empty((n_envs, 16), dtype=torch.float32, device=device)
                gpu_env_is_retake = torch.zeros((n_envs,), dtype=torch.bool, device=device)
                pin_env_is_retake = torch.empty((n_envs,), dtype=torch.bool, pin_memory=True)
                pin_env_is_retake_np = pin_env_is_retake.numpy()
                pin_gs_retake = torch.empty((n_envs, 16), dtype=torch.float32, pin_memory=True)
                pin_gs_retake_np = pin_gs_retake.numpy()
                pin_gs_next_retake = torch.empty((n_envs, 16), dtype=torch.float32, pin_memory=True)
                pin_gs_next_retake_np = pin_gs_next_retake.numpy()
            if has_single_envs and n_scr_max > 0:
                scr_stream = torch.cuda.Stream(device=device)
                # Contiguous GPU-packed team-sliced staging: exactly team_size agents across [0, n_scr_max)
                # so PCIe D2H/H2D uses single contiguous DMA transfers (30x+ faster than strided copies).
                gpu_scr_self = torch.empty((n_scr_max, team_size, SELF_OBS_DIM), dtype=torch.float32, device=device)
                gpu_scr_ray = torch.empty((n_scr_max, team_size, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=device)
                gpu_scr_tok = torch.empty((n_scr_max, team_size, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, device=device)
                gpu_scr_tmask = torch.empty((n_scr_max, team_size, MAX_TOKENS), dtype=torch.uint8, device=device)
                pin_scr_self = torch.empty((n_scr_max, team_size, SELF_OBS_DIM), dtype=torch.float32, pin_memory=True)
                pin_scr_ray = torch.empty((n_scr_max, team_size, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, pin_memory=True)
                pin_scr_tok = torch.empty((n_scr_max, team_size, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=True)
                pin_scr_tmask = torch.empty((n_scr_max, team_size, MAX_TOKENS), dtype=torch.uint8, pin_memory=True)
                pin_scr_self_np = pin_scr_self.numpy()
                pin_scr_ray_np = pin_scr_ray.numpy()
                pin_scr_tok_np = pin_scr_tok.numpy()
                pin_scr_tmask_np = pin_scr_tmask.numpy()
                pin_scr_move = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, pin_memory=True)
                pin_scr_aim = torch.full((n_scr_max, team_size), 3, dtype=torch.uint8, pin_memory=True)
                pin_scr_act = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, pin_memory=True)
                pin_scr_move_np = pin_scr_move.numpy()
                pin_scr_aim_np = pin_scr_aim.numpy()
                pin_scr_act_np = pin_scr_act.numpy()
                gpu_scr_move = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, device=device)
                gpu_scr_aim = torch.full((n_scr_max, team_size), 3, dtype=torch.uint8, device=device)
                gpu_scr_act = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, device=device)
                if train_auto_posture_active:
                    pin_scr_posture = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, pin_memory=True)
                    pin_scr_posture_np = pin_scr_posture.numpy()
                    gpu_scr_posture = torch.zeros((n_scr_max, team_size), dtype=torch.uint8, device=device)
                dummy_scr_rc = np.zeros((n_scr_max, RULE_CARD_DIM), dtype=np.float32)
                dummy_scr_gs = np.zeros((n_scr_max, GLOBAL_STATE_DIM), dtype=np.float32)

        def _refresh_ap_seat_mask() -> None:
            """Partition [n_envs, n_active] into neural seats (True -> AutoPosture) vs scripted seats (False)."""
            if ap_seat_mask_np is None:
                return
            ap_seat_mask_np.fill(True)
            is_scr = (env_opp_slot == SLOT_SCRIPTED) & (~env_is_dual_np)
            scr_red = is_scr & (~env_is_single_red_np)
            scr_blue = is_scr & env_is_single_red_np
            if scr_red.any():
                ap_seat_mask_np[scr_red, team_size:n_active] = False
            if scr_blue.any():
                ap_seat_mask_np[scr_blue, :team_size] = False
            if use_cuda_sim and pin_ap_seat_mask is not None and pin_ap_seat_mask_np is not None and ap_seat_mask_gpu is not None:
                np.copyto(pin_ap_seat_mask_np, ap_seat_mask_np)
                ap_seat_mask_gpu.copy_(pin_ap_seat_mask, non_blocking=True)

        if train_auto_posture_active:
            _refresh_ap_seat_mask()

        # Pixel stagger (#355): from here on ``reset`` / ``step`` render only the crops the learner's
        # ``act`` re-encodes this tick, and PPO's latch plan reads no other frame. The learner's
        # streams are team-ordered blocks of ``team_size`` (``act`` gets ``team_size``), its state is
        # reset with every env reset (round end and retake restore alike), and snapshot opponents get
        # no ``vis_obs``. Set here, after the fine-aim pre-pass, so that pass still renders every crop.
        # The CUDA sim has no stagger and keeps rendering every crop.
        if use_pixel_stem_active and hasattr(env, "set_vis_refresh_stride"):
            env.set_vis_refresh_stride(int(agent.visual_refresh_stride))
        obs = env.reset()
        # Exactly 2 init_state calls (learner + opp) and 2 RadioChannel.init_state calls at startup when n_opp_envs > 0.
        learner_state = agent.init_state(n_streams, device=device)
        n_opp_streams = n_opp_envs * team_size
        opp_state: AgentState | None = (
            agent.init_state(n_opp_streams, device=device) if n_opp_envs > 0 else None
        )
        learner_radio_bus: RadioBusState | None = (
            RadioChannel.init_state(n_squads, team_size, device=device) if use_vq_radio_active else None
        )
        learner_macro_radio_bus: MacroRadioBusState | None = (
            MacroRadioChannel.init_state(n_squads, team_size, device=device) if use_macro_radio_active else None
        )
        opp_radio_bus: RadioBusState | None = (
            RadioChannel.init_state(n_opp_envs, team_size, device=device)
            if (use_vq_radio_active and n_opp_envs > 0)
            else None
        )
        opp_macro_radio_bus: MacroRadioBusState | None = (
            MacroRadioChannel.init_state(n_opp_envs, team_size, device=device)
            if (use_macro_radio_active and n_opp_envs > 0)
            else None
        )

        # Non-graphed ping-pong state buffers for CUDA graph aliasing protection (zero extra init_state calls).
        state_bufs: tuple[AgentState, AgentState] = (learner_state, _clone_agent_state(learner_state))
        bus_bufs: tuple[RadioBusState, RadioBusState] | None = (
            (learner_radio_bus, _clone_radio_bus(learner_radio_bus))
            if learner_radio_bus is not None
            else None
        )
        mbus_bufs: tuple[MacroRadioBusState, MacroRadioBusState] | None = (
            (learner_macro_radio_bus, _clone_macro_radio_bus(learner_macro_radio_bus))
            if learner_macro_radio_bus is not None
            else None
        )
        state_parity = 0

        opp_state_bufs: tuple[AgentState, AgentState] | None = (
            (opp_state, _clone_agent_state(opp_state)) if opp_state is not None else None
        )
        opp_bus_bufs: tuple[RadioBusState, RadioBusState] | None = (
            (opp_radio_bus, _clone_radio_bus(opp_radio_bus))
            if opp_radio_bus is not None
            else None
        )
        opp_mbus_bufs: tuple[MacroRadioBusState, MacroRadioBusState] | None = (
            (opp_macro_radio_bus, _clone_macro_radio_bus(opp_macro_radio_bus))
            if opp_macro_radio_bus is not None
            else None
        )
        opp_state_parity = 0

        # Compiled static-shape opponent staging buffers scoped strictly to [opp_env_start, opp_env_end).
        opp_team_ids_2d = (
            opp_team_ids_t.view(n_opp_envs, team_size)
            if (opp_team_ids_t is not None and n_opp_envs > 0)
            else None
        )
        pin_opp_mask_by_slot: dict[int, torch.Tensor] = {}
        pin_opp_mask_np_by_slot: dict[int, np.ndarray] = {}
        gpu_opp_mask_by_slot: dict[int, torch.Tensor] = {}
        pin_opp_acts_by_slot: dict[int, torch.Tensor] = {}
        pin_opp_acts_np_by_slot: dict[int, np.ndarray] = {}
        pin_opp_nav: torch.Tensor | None = None
        pin_opp_nav_np: np.ndarray | None = None
        gpu_opp_nav: torch.Tensor | None = None
        pin_opp_slam: torch.Tensor | None = None
        pin_opp_slam_np: np.ndarray | None = None
        gpu_opp_slam: torch.Tensor | None = None
        if use_compile and (not use_compile_blocked) and n_opp_envs > 0 and active_neural_slots:
            pin_opp_flag = not use_cuda_sim
            pin_opp_self = torch.empty((n_opp_streams, SELF_OBS_DIM), dtype=torch.float32, pin_memory=pin_opp_flag)
            pin_opp_ray = torch.empty((n_opp_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, pin_memory=pin_opp_flag)
            pin_opp_tok = torch.empty((n_opp_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=pin_opp_flag)
            pin_opp_tmask = torch.empty((n_opp_streams, MAX_TOKENS), dtype=torch.uint8, pin_memory=pin_opp_flag)
            pin_opp_self_np = pin_opp_self.numpy()
            pin_opp_ray_np = pin_opp_ray.numpy()
            pin_opp_tok_np = pin_opp_tok.numpy()
            pin_opp_tmask_np = pin_opp_tmask.numpy()

            gpu_opp_self = torch.zeros((n_opp_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
            gpu_opp_ray = torch.zeros((n_opp_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=device)
            gpu_opp_tok = torch.zeros((n_opp_streams, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, device=device)
            gpu_opp_tmask = torch.zeros((n_opp_streams, MAX_TOKENS), dtype=torch.uint8, device=device)
            if use_nav_obs_active:
                pin_opp_nav = torch.empty(
                    (n_opp_streams, NAV_OBS_DIM), dtype=torch.float32, pin_memory=pin_opp_flag
                )
                pin_opp_nav_np = pin_opp_nav.numpy()
                gpu_opp_nav = torch.zeros(
                    (n_opp_streams, NAV_OBS_DIM), dtype=torch.float32, device=device
                )
            if use_slam_obs_active:
                pin_opp_slam = torch.empty(
                    (n_opp_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    dtype=torch.uint8,
                    pin_memory=pin_opp_flag,
                )
                pin_opp_slam_np = pin_opp_slam.numpy()
                gpu_opp_slam = torch.zeros(
                    (n_opp_streams, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    dtype=torch.uint8,
                    device=device,
                )
            for slot_id in active_neural_slots:
                pm = torch.empty((n_opp_envs,), dtype=torch.bool, pin_memory=True)
                pa = torch.empty((n_opp_envs, team_size, 3), dtype=torch.uint8, pin_memory=pin_opp_flag)
                pin_opp_mask_by_slot[slot_id] = pm
                pin_opp_mask_np_by_slot[slot_id] = pm.numpy()
                gpu_opp_mask_by_slot[slot_id] = torch.zeros((n_opp_envs,), dtype=torch.bool, device=device)
                pin_opp_acts_by_slot[slot_id] = pa
                pin_opp_acts_np_by_slot[slot_id] = pa.numpy()
        opp_step_fns: dict[int, Any] = {}

        def _get_compiled_opp_step_fn(slot_id: int) -> Any:
            fn = opp_step_fns.get(slot_id)
            if fn is not None:
                return fn
            slot_model = opp_models[slot_id]
            use_slot_radio = bool(slot_model.use_vq_radio and opp_radio_bus is not None and opp_team_ids_2d is not None)
            use_slot_nav = bool(getattr(slot_model, "use_nav_obs", False))
            use_slot_macro_mingru = bool(getattr(slot_model, "use_macro_mingru", False))
            use_slot_macro_mgr = bool(getattr(slot_model, "use_macro_manager", False))
            use_slot_macro_radio = bool(
                getattr(slot_model, "use_macro_radio", False)
                and getattr(slot_model, "macro_radio", None) is not None
                and opp_macro_radio_bus is not None
                and opp_team_ids_2d is not None
            )
            use_slot_slam = bool(getattr(slot_model, "use_slam_obs", False))
            use_slot_smem = bool(getattr(slot_model, "use_spatial_mem", False))
            opp_rr_view = env_radio_range_t.narrow(0, opp_env_start, n_opp_envs)

            def _opp_step_unified(
                oso_t: torch.Tensor,
                oro_t: torch.Tensor,
                otk_t: torch.Tensor,
                otm_t: torch.Tensor,
                rc_env_t: torch.Tensor,
                gs_env_t: torch.Tensor,
                slot_mask_env: torch.Tensor,
                h_phys: torch.Tensor,
                h_social: torch.Tensor,
                prev_h: torch.Tensor,
                prev_act: torch.Tensor,
                has_prev: torch.Tensor,
                onav_t: torch.Tensor | None,
                oslam_u8_t: torch.Tensor | None,
                r_prev_emb: torch.Tensor | None,
                r_prev_id: torch.Tensor | None,
                r_prev_xy: torch.Tensor | None,
                r_prev_alive: torch.Tensor | None,
                r_prev_team: torch.Tensor | None,
                r_has_prev: torch.Tensor | None,
                h_macro: torch.Tensor | None,
                macro_option: torch.Tensor | None,
                macro_timer: torch.Tensor | None,
                macro_prev_armed: torch.Tensor | None,
                macro_prev_alive: torch.Tensor | None,
                mr_latched_emb: torch.Tensor | None,
                mr_latched_code: torch.Tensor | None,
                mr_latched_xy: torch.Tensor | None,
                mr_latched_alive: torch.Tensor | None,
                mr_latched_team: torch.Tensor | None,
                mr_timer: torch.Tensor | None,
                mr_has_prev: torch.Tensor | None,
                h_spatial_mem: torch.Tensor | None,
                oenv_dims_t: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, ...]:
                rc_t = rc_env_t.unsqueeze(1).expand(n_opp_envs, team_size, RULE_CARD_DIM).reshape(
                    n_opp_streams, RULE_CARD_DIM
                )
                st = AgentState(
                    h_phys=h_phys,
                    h_social=h_social,
                    prev_h=prev_h,
                    prev_act=prev_act,
                    has_prev=has_prev,
                    h_macro=h_macro if use_slot_macro_mingru else None,
                    macro_option=macro_option if use_slot_macro_mgr else None,
                    macro_timer=macro_timer if use_slot_macro_mgr else None,
                    macro_prev_armed=macro_prev_armed if use_slot_macro_mgr else None,
                    macro_prev_alive=macro_prev_alive if use_slot_macro_mgr else None,
                    h_spatial_mem=h_spatial_mem if use_slot_smem else None,
                )
                rc_phys = gs_env_t[:, 112:128]
                so_3d = oso_t.view(n_opp_envs, team_size, SELF_OBS_DIM)
                rx_xy = so_3d[..., :2] * float(OBS_POS_SCALE)
                rx_alive = so_3d[..., 8] > 0.5
                r_mask: torch.Tensor | None = None
                bus: RadioBusState | None = None
                if use_slot_radio:
                    assert (
                        opp_team_ids_2d is not None
                        and r_prev_emb is not None
                        and r_prev_id is not None
                        and r_prev_xy is not None
                        and r_prev_alive is not None
                        and r_prev_team is not None
                        and r_has_prev is not None
                    )
                    bus = RadioBusState(
                        prev_emb=r_prev_emb,
                        prev_id=r_prev_id,
                        prev_xy=r_prev_xy,
                        prev_alive=r_prev_alive,
                        prev_team=r_prev_team,
                        has_prev=r_has_prev,
                    )
                    r_mask = RadioChannel.compute_mask(
                        rx_xy, rx_alive, opp_team_ids_2d, bus, rule_card=rc_phys, radio_range=opp_rr_view
                    )
                mr_mask: torch.Tensor | None = None
                mbus: MacroRadioBusState | None = None
                if use_slot_macro_radio:
                    assert (
                        opp_team_ids_2d is not None
                        and mr_latched_emb is not None
                        and mr_latched_code is not None
                        and mr_latched_xy is not None
                        and mr_latched_alive is not None
                        and mr_latched_team is not None
                        and mr_timer is not None
                        and mr_has_prev is not None
                    )
                    mbus = MacroRadioBusState(
                        latched_emb=mr_latched_emb,
                        latched_code=mr_latched_code,
                        latched_xy=mr_latched_xy,
                        latched_alive=mr_latched_alive,
                        latched_team=mr_latched_team,
                        timer=mr_timer,
                        has_prev=mr_has_prev,
                    )
                    mr_mask = MacroRadioChannel.compute_mask(
                        rx_xy, rx_alive, opp_team_ids_2d, mbus, rule_card=rc_phys, radio_range=opp_rr_view
                    )
                oslam_f = (
                    oslam_u8_t.to(torch.float32) * (1.0 / 255.0)
                    if (use_slot_slam and oslam_u8_t is not None)
                    else None
                )
                oenv_dims_s = (
                    oenv_dims_t.unsqueeze(1).expand(n_opp_envs, team_size).reshape(n_opp_streams)
                    if ((use_slot_slam or use_slot_smem) and oenv_dims_t is not None)
                    else None
                )
                with amp_ctx:
                    o_out = slot_model.act(
                        oso_t,
                        oro_t,
                        otk_t,
                        otm_t,
                        rc_t,
                        state=st,
                        deterministic=False,
                        return_beliefs=False,
                        radio_prev_emb=bus.prev_emb if bus is not None else None,
                        radio_mask=r_mask,
                        nav_obs=onav_t if use_slot_nav else None,
                        macro_radio_prev_emb=mbus.latched_emb if mbus is not None else None,
                        macro_radio_prev_code=mbus.latched_code if mbus is not None else None,
                        macro_radio_mask=mr_mask,
                        team_size=team_size,
                        slam_obs=oslam_f,
                        env_dims=oenv_dims_s,
                    )
                    adv_bus = (
                        RadioChannel.advance_state(
                            bus,
                            o_out["radio_z_q"].float().view(n_opp_envs, team_size, -1),
                            o_out["radio_code_ids"].view(n_opp_envs, team_size),
                            rx_xy,
                            rx_alive,
                            opp_team_ids_2d,
                        )
                        if (use_slot_radio and bus is not None and opp_team_ids_2d is not None)
                        else None
                    )
                    adv_mbus = (
                        MacroRadioChannel.advance_state(
                            mbus,
                            o_out["macro_radio_z_q"].float().view(n_opp_envs, team_size, -1),
                            o_out["macro_radio_code_ids"].view(n_opp_envs, team_size),
                            rx_xy,
                            rx_alive,
                            opp_team_ids_2d,
                            interval=MACRO_RADIO_INTERVAL,
                        )
                        if (use_slot_macro_radio and mbus is not None and opp_team_ids_2d is not None)
                        else None
                    )
                ns = o_out["state"]
                sm_1d = slot_mask_env.unsqueeze(1).expand(n_opp_envs, team_size).reshape(n_opp_streams)
                sm_2d = sm_1d.unsqueeze(-1)
                sm_3d = sm_1d.view(n_opp_streams, 1, 1)
                sm_e2 = slot_mask_env.unsqueeze(1)
                sm_e3 = slot_mask_env.view(n_opp_envs, 1, 1)
                o_acts = (
                    torch.stack([o_out["sim_move_dir"], o_out["aim_delta"], o_out["stance_act"]], dim=-1)
                    .to(torch.uint8)
                    .view(n_opp_envs, team_size, 3)
                )
                res: list[torch.Tensor] = [
                    o_acts,
                    torch.where(sm_2d, ns.h_phys.float(), h_phys),
                    torch.where(sm_2d, ns.h_social.float(), h_social),
                    torch.where(sm_2d, ns.prev_h.float(), prev_h),
                    torch.where(sm_2d, ns.prev_act.float(), prev_act),
                    torch.where(sm_1d, ns.has_prev, has_prev),
                ]
                if use_slot_radio and adv_bus is not None:
                    assert (
                        r_prev_emb is not None
                        and r_prev_id is not None
                        and r_prev_xy is not None
                        and r_prev_alive is not None
                        and r_prev_team is not None
                        and r_has_prev is not None
                    )
                    res.extend(
                        [
                            torch.where(sm_e3, adv_bus.prev_emb.float(), r_prev_emb),
                            torch.where(sm_e2, adv_bus.prev_id, r_prev_id),
                            torch.where(sm_e3, adv_bus.prev_xy.float(), r_prev_xy),
                            torch.where(sm_e2, adv_bus.prev_alive, r_prev_alive),
                            torch.where(sm_e2, adv_bus.prev_team, r_prev_team),
                            torch.where(slot_mask_env, adv_bus.has_prev, r_has_prev),
                        ]
                    )
                if use_slot_macro_mingru:
                    assert ns.h_macro is not None and h_macro is not None
                    res.append(torch.where(sm_2d, ns.h_macro.float(), h_macro))
                if use_slot_macro_mgr:
                    assert (
                        ns.macro_option is not None
                        and ns.macro_timer is not None
                        and ns.macro_prev_armed is not None
                        and ns.macro_prev_alive is not None
                        and macro_option is not None
                        and macro_timer is not None
                        and macro_prev_armed is not None
                        and macro_prev_alive is not None
                    )
                    res.extend(
                        [
                            torch.where(sm_1d, ns.macro_option, macro_option),
                            torch.where(sm_1d, ns.macro_timer, macro_timer),
                            torch.where(sm_1d, ns.macro_prev_armed, macro_prev_armed),
                            torch.where(sm_1d, ns.macro_prev_alive, macro_prev_alive),
                        ]
                    )
                if use_slot_macro_radio and adv_mbus is not None:
                    assert (
                        mr_latched_emb is not None
                        and mr_latched_code is not None
                        and mr_latched_xy is not None
                        and mr_latched_alive is not None
                        and mr_latched_team is not None
                        and mr_timer is not None
                        and mr_has_prev is not None
                    )
                    res.extend(
                        [
                            torch.where(sm_e3, adv_mbus.latched_emb.float(), mr_latched_emb),
                            torch.where(sm_e2, adv_mbus.latched_code, mr_latched_code),
                            torch.where(sm_e3, adv_mbus.latched_xy.float(), mr_latched_xy),
                            torch.where(sm_e2, adv_mbus.latched_alive, mr_latched_alive),
                            torch.where(sm_e2, adv_mbus.latched_team, mr_latched_team),
                            torch.where(sm_e2, adv_mbus.timer, mr_timer),
                            torch.where(slot_mask_env, adv_mbus.has_prev, mr_has_prev),
                        ]
                    )
                if use_slot_smem:
                    assert ns.h_spatial_mem is not None and h_spatial_mem is not None
                    res.append(torch.where(sm_3d, ns.h_spatial_mem.float(), h_spatial_mem))
                return tuple(res)

            fn = torch.compile(_opp_step_unified, mode=compile_mode)
            opp_step_fns[slot_id] = fn
            return fn

        eval_runner: _CompiledEvalRunner | None = None

        np.copyto(pin_radio_range_np, np.asarray([float(s.radio_range) for s in env._specs], dtype=np.float32))
        env_radio_range_t = torch.empty((n_envs,), device=device, dtype=torch.float32)
        env_radio_range_t.copy_(pin_radio_range, non_blocking=False)
        last_done_streams_t = torch.zeros((n_streams,), dtype=torch.bool, device=device)
        last_alive_h = torch.zeros((n_streams, agent.d_model), dtype=torch.float32, device=device)
        last_alive_self = torch.zeros((n_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
        last_alive_z_social = torch.zeros((n_streams, agent.social_dim), dtype=torch.float32, device=device)
        last_alive_macro_ctx: torch.Tensor | None = (
            torch.zeros((n_streams, critic_macro_dim_active), dtype=torch.float32, device=device)
            if use_critic_macro_active
            else None
        )
        min_armed_dist_t = torch.full((n_streams,), float("inf"), dtype=torch.float32, device=device)
        max_defuse_prog_t = torch.zeros((n_streams,), dtype=torch.float32, device=device)
        buf_raw_site_prog: torch.Tensor | None = (
            torch.zeros((t_len, n_streams), dtype=torch.float32, device=device)
            if need_defuse_credit
            else None
        )
        buf_is_retake_cpu: np.ndarray | None = (
            np.zeros((t_len, n_streams), dtype=bool)
            if (need_defuse_credit and defuse_credit_retake_only)
            else None
        )

        steps_per_update = t_len * n_streams
        if (align_new_stems_steps > 0 or fine_aim_align_steps > 0) and int(args.total_steps) <= 0:
            total_updates = 0
        else:
            total_updates = max(1, math.ceil(max(1, args.total_steps - global_step) / steps_per_update))
        critic_only_run = bool(getattr(args, "critic_only", False))
        if critic_only_run and (
            not init_from_arg or bc_active or align_new_stems_steps > 0 or fine_aim_align_steps > 0
        ):
            raise ValueError(
                "--critic-only requires --init-from and no BC warm start or stem/fine-aim alignment "
                "(those phases train the actor)"
            )
        dynamic_critic_warmup = bool(
            warmstart_active
            and getattr(args, "critic_warmup_updates", None) is None
            and not (args.resume and not resumed_from_bc)
            and not critic_only_run
        )
        if critic_only_run:
            warmup_u = total_updates
        elif args.resume and not resumed_from_bc:
            warmup_u = 0
        elif dynamic_critic_warmup:
            warmup_u = min(32, max(0, total_updates - 1))
        else:
            warmup_u = min(critic_warmup_updates, max(0, total_updates - 1))
        min_critic_warmup_u = min(12, warmup_u) if dynamic_critic_warmup else warmup_u
        cumulative_warmup_episodes = 0
        if reinit_critic:
            warmup_u = max(warmup_u, 2)
        pg_updates = max(1, total_updates - warmup_u)
        sched_steps = int(getattr(args, "schedule_steps", 0) or 0)
        sched_total_u = max(1, math.ceil(sched_steps / steps_per_update)) if sched_steps > 0 else 0
        if sched_steps > 0:
            schedule_pg_updates = max(1, sched_total_u - warmup_u)
        else:
            schedule_pg_updates = pg_updates

        buf_critic_h: torch.Tensor | None = None
        buf_critic_self: torch.Tensor | None = None
        buf_critic_z_social: torch.Tensor | None = None
        buf_critic_macro_ctx: torch.Tensor | None = None
        if freeze_agent_warmup and warmup_u > 0:
            buf_critic_h = torch.zeros((t_len, n_streams, agent.d_model), dtype=torch.float32, device=device)
            buf_critic_self = torch.zeros((t_len, n_streams, SELF_OBS_DIM), dtype=torch.float32, device=device)
            buf_critic_z_social = torch.zeros((t_len, n_streams, agent.social_dim), dtype=torch.float32, device=device)
            if use_critic_macro_active:
                buf_critic_macro_ctx = torch.zeros(
                    (t_len, n_streams, critic_macro_dim_active), dtype=torch.float32, device=device
                )

        use_squad_grouped_mb = bool(
            use_vq_radio_active
            or use_macro_mingru_active
            or use_macro_radio_active
            or use_horizon_pyramid_active
        )
        if use_squad_grouped_mb:
            n_mb = min(args.minibatches, n_squads)
            squad_perm = np.arange(n_squads, dtype=np.int64)
            blue_squad_perm = np.flatnonzero(squad_team_np == 0).astype(np.int64)
            red_squad_perm = np.flatnonzero(squad_team_np == 1).astype(np.int64)
            ag_offsets_t = torch.arange(team_size, device=device, dtype=torch.long).unsqueeze(0)
        else:
            n_mb = min(args.minibatches, n_streams)
            stream_perm = np.arange(n_streams, dtype=np.int64)
            squad_perm = None
            blue_squad_perm = None
            red_squad_perm = None
            ag_offsets_t = None

        uniform_mb = (n_streams % n_mb == 0) and (not use_squad_grouped_mb or (n_squads % n_mb == 0))
        ppo_compile_mode = ("default" if use_spatial_mem_active else compile_mode) if uniform_mb else "default"

        # Preallocated 0-D GPU schedule tensors so Dynamo never recompiles across updates.
        pg_scale_t = torch.zeros((), dtype=torch.float32, device=device)
        ent_coef_t = torch.zeros((), dtype=torch.float32, device=device)
        util_bc_coef_t = torch.zeros((), dtype=torch.float32, device=device)
        callout_bc_coef_t = torch.zeros((), dtype=torch.float32, device=device)
        magnet_w_t = torch.zeros((), dtype=torch.float32, device=device)
        teacher_kl_w_t = torch.zeros((), dtype=torch.float32, device=device)
        teacher_lat_w_t = torch.zeros((), dtype=torch.float32, device=device)
        sem_coef_t = torch.zeros((), dtype=torch.float32, device=device)
        jepa_coef_t = torch.tensor(float(args.jepa_coef), dtype=torch.float32, device=device)
        radio_coef_t = torch.tensor(float(radio_coef), dtype=torch.float32, device=device)
        radio_rx_coef_t = torch.tensor(float(radio_rx_coef), dtype=torch.float32, device=device)
        radio_rx_bias_reg_coef_f = float(radio_rx_bias_reg_coef)

        # Episode-atomic learner-only TS_TOK_ALLY dropout state (0.0 during critic warmup).
        env_ally_drop = np.zeros((n_envs,), dtype=bool)
        if (
            use_vq_radio_active
            and radio_ally_dropout_prob > 0.0
            and warmup_u == 0
            and radio_ally_dropout_warmup_frac <= 0.0
        ):
            env_ally_drop[:] = rng.random(n_envs) < radio_ally_dropout_prob
        drop_stream_idx = np.flatnonzero(env_ally_drop[stream_to_env_np])
        drop_stream_idx_t: torch.Tensor | None = (
            torch.from_numpy(drop_stream_idx).to(device=device, dtype=torch.long)
            if (use_cuda_sim and drop_stream_idx.size > 0)
            else None
        )

        # Preallocated GPU metric accumulators (single D2H sync per update).
        # Layout (28 scalars):
        #  0: pg_loss, 1: v_loss, 2: ent_loss, 3: ent_m, 4: ent_a, 5: ent_s,
        #  6: approx_kl, 7: clipfrac, 8: lp_diff, 9: mag_loss,
        # 10: jepa_total, 11: j_sigreg, 12: j_belief,
        # 13: sem_nce*n, 14: sem_cos*n, 15: sem_acc*n, 16: sem_n,
        # 17: radio_total, 18: radio_perp, 19: radio_active,
        # 20: radio_rx_sum, 21: radio_rx_cb,
        # 22: prior_kl, 23: caps_loss,
        # 24: teacher_kl, 25: teacher_lat_cos, 26: teacher_z_valid_mean, 27: teacher_gate_mean,
        # 28: swm_occ, 29: swm_ego, 30: swm_vis, 31: macro_aux_loss,
        # 32: util_bc_loss, 33: util_bc_frac, 34: pyramid_loss
        acc_metrics = torch.zeros((35,), dtype=torch.float32, device=device)
        acc_gn = torch.zeros((max(1, n_clip_groups),), dtype=torch.float32, device=device)
        acc_dpo = torch.zeros((2,), dtype=torch.float32, device=device)
        lp_consistency_t = torch.zeros((), dtype=torch.float32, device=device)
        acc_kl_last_epoch = torch.zeros((), dtype=torch.float32, device=device)

        # ---- Compiled Functional Wrappers (pure tensor-in / tensor-out; modules stay unwrapped) ----
        def _rollout_step_unified(
            so_t: torch.Tensor,
            ro_t: torch.Tensor,
            tk_t: torch.Tensor,
            tm_t: torch.Tensor,
            rc_env_t: torch.Tensor,
            gs_env_t: torch.Tensor,
            h_phys: torch.Tensor,
            h_social: torch.Tensor,
            prev_h: torch.Tensor,
            prev_act: torch.Tensor,
            has_prev: torch.Tensor,
            cur_last_alive_h: torch.Tensor,
            cur_last_alive_self: torch.Tensor,
            cur_last_alive_z_social: torch.Tensor,
            cur_last_alive_macro_ctx: torch.Tensor | None,
            nav_t: torch.Tensor | None,
            cmap_env_t: torch.Tensor | None,
            slam_u8_t: torch.Tensor | None,
            r_prev_emb: torch.Tensor | None,
            r_prev_id: torch.Tensor | None,
            r_prev_xy: torch.Tensor | None,
            r_prev_alive: torch.Tensor | None,
            r_prev_team: torch.Tensor | None,
            r_has_prev: torch.Tensor | None,
            h_macro: torch.Tensor | None,
            macro_option: torch.Tensor | None,
            macro_timer: torch.Tensor | None,
            macro_prev_armed: torch.Tensor | None,
            macro_prev_alive: torch.Tensor | None,
            mr_latched_emb: torch.Tensor | None,
            mr_latched_code: torch.Tensor | None,
            mr_latched_xy: torch.Tensor | None,
            mr_latched_alive: torch.Tensor | None,
            mr_latched_team: torch.Tensor | None,
            mr_timer: torch.Tensor | None,
            mr_has_prev: torch.Tensor | None,
            h_spatial_mem: torch.Tensor | None,
            env_dims_env_t: torch.Tensor | None = None,
            callout_mask_t: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, ...]:
            rc_sq = rc_env_t.index_select(0, squad_to_env_t) if has_dual_envs else rc_env_t
            gs_sq = gs_env_t.index_select(0, squad_to_env_t) if has_dual_envs else gs_env_t
            rr_sq = env_radio_range_t.index_select(0, squad_to_env_t) if has_dual_envs else env_radio_range_t
            rc_t = rc_sq.unsqueeze(1).expand(n_squads, team_size, RULE_CARD_DIM).reshape(n_streams, RULE_CARD_DIM)
            gs_t = gs_sq.unsqueeze(1).expand(n_squads, team_size, GLOBAL_STATE_DIM).reshape(n_streams, GLOBAL_STATE_DIM)
            if use_critic_map_active:
                assert cmap_env_t is not None
                cm_sq = cmap_env_t.index_select(0, squad_to_env_t) if has_dual_envs else cmap_env_t
                cm_t: torch.Tensor | None = cm_sq.unsqueeze(1).expand(n_squads, team_size, CRITIC_MAP_DIM).reshape(
                    n_streams, CRITIC_MAP_DIM
                )
            else:
                cm_t = None
            st = AgentState(
                h_phys=h_phys,
                h_social=h_social,
                prev_h=prev_h,
                prev_act=prev_act,
                has_prev=has_prev,
                h_macro=h_macro if use_macro_mingru_active else None,
                macro_option=macro_option if use_macro_manager_active else None,
                macro_timer=macro_timer if use_macro_manager_active else None,
                macro_prev_armed=macro_prev_armed if use_macro_manager_active else None,
                macro_prev_alive=macro_prev_alive if use_macro_manager_active else None,
                h_spatial_mem=h_spatial_mem if use_spatial_mem_active else None,
            )
            rc_phys = gs_sq[:, 112:128]
            so_3d = so_t.view(n_squads, team_size, SELF_OBS_DIM)
            rx_xy = so_3d[..., :2] * float(OBS_POS_SCALE)
            rx_alive = so_3d[..., 8] > 0.5
            rx_team = stream_team_ids_2d

            radio_mask: torch.Tensor | None = None
            bus: RadioBusState | None = None
            if use_vq_radio_active:
                assert (
                    r_prev_emb is not None
                    and r_prev_id is not None
                    and r_prev_xy is not None
                    and r_prev_alive is not None
                    and r_prev_team is not None
                    and r_has_prev is not None
                )
                bus = RadioBusState(
                    prev_emb=r_prev_emb,
                    prev_id=r_prev_id,
                    prev_xy=r_prev_xy,
                    prev_alive=r_prev_alive,
                    prev_team=r_prev_team,
                    has_prev=r_has_prev,
                )
                radio_mask = RadioChannel.compute_mask(
                    rx_xy, rx_alive, rx_team, bus, rule_card=rc_phys, radio_range=rr_sq
                )

            macro_radio_mask: torch.Tensor | None = None
            mbus: MacroRadioBusState | None = None
            should_latch_mr: torch.Tensor | None = None
            if use_macro_radio_active:
                assert (
                    mr_latched_emb is not None
                    and mr_latched_code is not None
                    and mr_latched_xy is not None
                    and mr_latched_alive is not None
                    and mr_latched_team is not None
                    and mr_timer is not None
                    and mr_has_prev is not None
                )
                mbus = MacroRadioBusState(
                    latched_emb=mr_latched_emb,
                    latched_code=mr_latched_code,
                    latched_xy=mr_latched_xy,
                    latched_alive=mr_latched_alive,
                    latched_team=mr_latched_team,
                    timer=mr_timer,
                    has_prev=mr_has_prev,
                )
                macro_radio_mask = MacroRadioChannel.compute_mask(
                    rx_xy, rx_alive, rx_team, mbus, rule_card=rc_phys, radio_range=rr_sq
                )
                should_latch_mr = (~mbus.has_prev.unsqueeze(1)) | (mbus.timer >= MACRO_RADIO_INTERVAL)

            slam_f = (
                slam_u8_t.to(torch.float32) * (1.0 / 255.0)
                if (use_slam_obs_active and slam_u8_t is not None)
                else None
            )
            env_dims_s_t = (
                env_dims_env_t.index_select(0, stream_to_env_t)
                if ((use_slam_obs_active or use_spatial_mem_active) and env_dims_env_t is not None)
                else None
            )

            with amp_ctx:
                out = agent.act(
                    so_t,
                    ro_t,
                    tk_t,
                    tm_t,
                    rc_t,
                    state=st,
                    deterministic=False,
                    return_beliefs=False,
                    radio_prev_emb=bus.prev_emb if bus is not None else None,
                    radio_mask=radio_mask,
                    nav_obs=nav_t if use_nav_obs_active else None,
                    macro_radio_prev_emb=mbus.latched_emb if mbus is not None else None,
                    macro_radio_prev_code=mbus.latched_code if mbus is not None else None,
                    macro_radio_mask=macro_radio_mask,
                    team_size=team_size,
                    slam_obs=slam_f,
                    callout_mask=callout_mask_t if use_callout_head_active else None,
                    env_dims=env_dims_s_t,
                )
                adv_bus = (
                    RadioChannel.advance_state(
                        bus,
                        out["radio_z_q"].float().view(n_squads, team_size, -1),
                        out["radio_code_ids"].view(n_squads, team_size),
                        rx_xy,
                        rx_alive,
                        rx_team,
                    )
                    if (use_vq_radio_active and bus is not None)
                    else None
                )
                adv_mbus = (
                    MacroRadioChannel.advance_state(
                        mbus,
                        out["macro_radio_z_q"].float().view(n_squads, team_size, -1),
                        out["macro_radio_code_ids"].view(n_squads, team_size),
                        rx_xy,
                        rx_alive,
                        rx_team,
                        interval=MACRO_RADIO_INTERVAL,
                    )
                    if (use_macro_radio_active and mbus is not None)
                    else None
                )
                z_social_t = torch.cat([out["z_team"], out["z_opp"]], dim=-1).float()
                alive_t = (so_t[:, 8] > 0.5).unsqueeze(-1)
                h_t_f = out["h_t"].float()
                new_last_h = torch.where(alive_t, h_t_f, cur_last_alive_h)
                new_last_self = torch.where(alive_t, so_t.float(), cur_last_alive_self)
                new_last_z_social = torch.where(alive_t, z_social_t, cur_last_alive_z_social)
                new_last_macro_ctx: torch.Tensor | None = None
                if use_critic_macro_active:
                    assert cur_last_alive_macro_ctx is not None
                    macro_ctx_now = _build_macro_ctx_tensor(
                        z_macro=out.get("z_macro"),
                        macro_option=out.get("macro_option"),
                        use_macro_mingru=use_macro_mingru_active,
                        macro_dim=agent.macro_dim,
                        use_macro_manager=use_macro_manager_active,
                        lead_shape=(n_streams,),
                        device=device,
                    )
                    new_last_macro_ctx = torch.where(alive_t, macro_ctx_now, cur_last_alive_macro_ctx)
                val_t = critic(
                    gs_t,
                    new_last_h,
                    rc_t,
                    self_obs=new_last_self,
                    alive_now=alive_t.float(),
                    z_social=new_last_z_social,
                    critic_map_feats=cm_t,
                    macro_ctx=new_last_macro_ctx if use_critic_macro_active else None,
                    armed_nav_feats=(
                        armed_relative_nav_features(so_t, nav_t)
                        if (armed_relative_nav_active and nav_t is not None)
                        else None
                    ),
                ).float()
            ns = out["state"]
            move = out["move_dir"].long()
            aim = out["aim_delta"].long()
            stance = out["stance_act"].long()
            acts_u8 = torch.stack([out["sim_move_dir"].long(), aim, stance], dim=-1).to(torch.uint8)
            res: list[torch.Tensor] = [
                move,
                aim,
                stance,
                acts_u8,
                out["log_prob"].float(),
                val_t,
                h_t_f,
                new_last_h,
                new_last_self,
                new_last_z_social,
                ns.h_phys.float(),
                ns.h_social.float(),
                ns.prev_h.float(),
                ns.prev_act.float(),
                ns.has_prev,
            ]
            if use_critic_macro_active:
                assert new_last_macro_ctx is not None
                res.append(new_last_macro_ctx)
            if use_vq_radio_active:
                assert radio_mask is not None and adv_bus is not None
                res.extend(
                    [
                        radio_mask,
                        adv_bus.prev_emb.float(),
                        adv_bus.prev_id,
                        adv_bus.prev_xy.float(),
                        adv_bus.prev_alive,
                        adv_bus.prev_team,
                        adv_bus.has_prev,
                    ]
                )
            if use_macro_mingru_active:
                assert ns.h_macro is not None
                res.append(ns.h_macro.float())
            if use_macro_manager_active:
                assert (
                    ns.macro_option is not None
                    and ns.macro_timer is not None
                    and ns.macro_prev_armed is not None
                    and ns.macro_prev_alive is not None
                )
                res.extend(
                    [
                        ns.macro_option,
                        ns.macro_timer,
                        ns.macro_prev_armed,
                        ns.macro_prev_alive,
                        out["macro_option"].long(),
                        out["macro_log_prob"].float(),
                        out["macro_triggered"].bool(),
                        out["macro_switched"].bool(),
                        out["macro_feat"].float(),
                    ]
                )
            if use_macro_radio_active:
                assert macro_radio_mask is not None and should_latch_mr is not None and adv_mbus is not None
                res.extend(
                    [
                        macro_radio_mask,
                        should_latch_mr,
                        adv_mbus.latched_emb.float(),
                        adv_mbus.latched_code,
                        adv_mbus.latched_xy.float(),
                        adv_mbus.latched_alive,
                        adv_mbus.latched_team,
                        adv_mbus.timer,
                        adv_mbus.has_prev,
                    ]
                )
            if use_spatial_mem_active:
                assert ns.h_spatial_mem is not None
                res.append(ns.h_spatial_mem.float())
            if use_callout_head_active:
                c_act_t = out.get("callout_act")
                res.append(torch.zeros_like(stance) if c_act_t is None else c_act_t.long())
            return tuple(res)

        if use_compile and not use_compile_blocked:
            rollout_step_fn = torch.compile(
                _rollout_step_unified,
                mode=compile_mode,
            )
        else:
            rollout_step_fn = None

        ent_mult_0, ent_mult_1, ent_mult_2 = ent_head_mult[0], ent_head_mult[1], ent_head_mult[2]
        clip_coef_f = float(args.clip_coef)
        vf_coef_f = float(args.vf_coef)
        jepa_horizon_i = int(args.jepa_horizon)
        sigreg_w_f = float(args.sigreg_weight)
        raw_bw = getattr(args, "belief_weight", None)
        belief_w_f = float((0.0 if use_spatial_wm_active else 0.25) if raw_bw is None else raw_bw)
        has_ema = ema_agent is not None
        has_teacher = teacher_agent is not None
        teacher_adv_gate_static = bool(teacher_adv_gate)
        use_jepa_static = bool(args.use_jepa and getattr(agent, "use_jepa", True))
        use_swm_static = bool(use_spatial_wm_active and use_jepa_static)
        use_stance_mask_static = bool(agent.use_stance_mask)
        env_dynamic_movement_static = agent.env_dynamic_movement
        use_move_mask_static = bool(
            getattr(agent, "use_move_mask", False) and getattr(agent, "ego_move_frame", False)
        )
        prior_move_logits_t = (
            torch.tensor(PRIOR_MOVE_EGO_LOG_PROBS, dtype=torch.float32, device=device)
            if bool(getattr(agent, "ego_move_frame", False))
            else torch.zeros((NUM_MOVE_DIRS,), dtype=torch.float32, device=device)
        )
        prior_aim_logits_t = torch.tensor(
            prior_aim_log_probs_schedule(
                0,
                num_aim_deltas=agent_num_aim_deltas,
                anneal_steps=prior_aim_anneal_steps_resolved,
                upgraded_from_legacy=upgraded_fine_aim_from_legacy,
            ),
            dtype=torch.float32,
            device=device,
        )
        prior_stance_logits_t = torch.tensor(
            prior_stance_log_probs_schedule(
                0,
                num_stance_acts=agent_num_stance_acts,
                anneal_steps=prior_stance_anneal_steps_resolved,
                upgraded_from_legacy=upgraded_cqb_stance_from_legacy,
                src_num_stance_acts=upgraded_stance_src_num,
            ),
            dtype=torch.float32,
            device=device,
        )
        use_caps_static = bool(caps_coef_f > 0.0)
        use_caps_gate_aim_static = bool(
            use_unit_bearing_enc_active or agent_num_aim_deltas == int(NUM_AIM_DELTAS_FINE)
        )

        def _make_ppo_fwd_loss(run_jepa_flag: bool) -> Any:
            run_jepa_static = bool(use_jepa_static and run_jepa_flag)

            def _ppo_fwd_loss_impl(
                mb_self: torch.Tensor,
                mb_ray: torch.Tensor,
                mb_tok: torch.Tensor,
                mb_tmask: torch.Tensor,
                mb_rc: torch.Tensor,
                mb_gs: torch.Tensor,
                mb_prev_act: torch.Tensor,
                mb_move: torch.Tensor,
                mb_aim: torch.Tensor,
                mb_stance: torch.Tensor,
                mb_old_lp: torch.Tensor,
                mb_ret: torch.Tensor,
                mb_adv: torch.Tensor,
                mb_done: torch.Tensor,
                mb_done_prev: torch.Tensor,
                mb_alive: torch.Tensor,
                init_h_phys: torch.Tensor,
                init_h_social: torch.Tensor,
                init_prev_h: torch.Tensor,
                init_prev_act: torch.Tensor,
                init_has_prev: torch.Tensor,
                mb_init_critic_h: torch.Tensor,
                mb_init_critic_self: torch.Tensor,
                mb_init_critic_z_social: torch.Tensor,
                cur_pg_scale: torch.Tensor,
                cur_ent_coef: torch.Tensor,
                cur_magnet_w: torch.Tensor,
                cur_sem_coef: torch.Tensor,
                cur_jepa_coef: torch.Tensor,
                cur_radio_coef: torch.Tensor,
                cur_radio_rx_coef: torch.Tensor,
                cur_critic_w: torch.Tensor,
                cur_prior_aim_logits: torch.Tensor,
                cur_prior_stance_logits: torch.Tensor,
                mb_ema_m: torch.Tensor | None,
                mb_ema_a: torch.Tensor | None,
                mb_ema_s: torch.Tensor | None,
                mb_ghost_tgt: torch.Tensor | None,
                mb_ghost_val: torch.Tensor | None,
                mb_act_oh: torch.Tensor | None,
                mb_cap_sem: torch.Tensor | None,
                mb_sem_ok: torch.Tensor | None,
                mb_r_prev: torch.Tensor | None,
                mb_r_mask: torch.Tensor | None,
                mb_ground_tgt: torch.Tensor | None,
                mb_ground_mask: torch.Tensor | None,
                mb_r_sum_tgt: torch.Tensor | None,
                mb_r_sum_val: torch.Tensor | None,
                mb_nav: torch.Tensor | None,
                mb_cmap: torch.Tensor | None,
                init_h_macro: torch.Tensor | None = None,
                mb_macro_opt: torch.Tensor | None = None,
                mb_mr_prev_emb: torch.Tensor | None = None,
                mb_mr_prev_code: torch.Tensor | None = None,
                mb_mr_mask: torch.Tensor | None = None,
                mb_mr_latch_src: torch.Tensor | None = None,
                mb_squad_teams: torch.Tensor | None = None,
                mb_rst_h_phys: torch.Tensor | None = None,
                mb_rst_h_social: torch.Tensor | None = None,
                mb_rst_prev_h: torch.Tensor | None = None,
                mb_rst_has_prev: torch.Tensor | None = None,
                mb_rst_h_macro: torch.Tensor | None = None,
                cur_teacher_kl_w: torch.Tensor | None = None,
                cur_teacher_lat_w: torch.Tensor | None = None,
                mb_teacher_m: torch.Tensor | None = None,
                mb_teacher_a: torch.Tensor | None = None,
                mb_teacher_s_raw: torch.Tensor | None = None,
                mb_teacher_h: torch.Tensor | None = None,
                mb_audio: torch.Tensor | None = None,
                mb_vis: torch.Tensor | None = None,
                init_latched_vis_tokens: torch.Tensor | None = None,
                init_latched_vis_valid: torch.Tensor | None = None,
                init_vis_tick: torch.Tensor | None = None,
                mb_vis_agent_slots: torch.Tensor | None = None,
                mb_swm_occ_idx: torch.Tensor | None = None,
                mb_swm_occ_mask: torch.Tensor | None = None,
                mb_swm_solid: torch.Tensor | None = None,
                mb_swm_clear_fov: torch.Tensor | None = None,
                mb_swm_afford: torch.Tensor | None = None,
                mb_swm_los: torch.Tensor | None = None,
                mb_swm_see_k: torch.Tensor | None = None,
                mb_swm_see_val: torch.Tensor | None = None,
                mb_swm_cell_sf: torch.Tensor | None = None,
                mb_swm_env_dims: torch.Tensor | None = None,
                mb_init_critic_macro_ctx: torch.Tensor | None = None,
                mb_slam_u8: torch.Tensor | None = None,
                init_h_spatial_mem: torch.Tensor | None = None,
                mb_rst_h_spatial_mem: torch.Tensor | None = None,
                mb_aux_h_det: torch.Tensor | None = None,
                mb_aux_init_hm: torch.Tensor | None = None,
                mb_aux_done_prev: torch.Tensor | None = None,
                mb_aux_done_span: torch.Tensor | None = None,
                mb_aux_alive: torch.Tensor | None = None,
                mb_aux_valid: torch.Tensor | None = None,
                mb_aux_rst_hm: torch.Tensor | None = None,
                mb_callout: torch.Tensor | None = None,
                mb_callout_mask: torch.Tensor | None = None,
                mb_util_bc_mask: torch.Tensor | None = None,
                cur_util_bc_coef: torch.Tensor | None = None,
                mb_callout_bc_tgt: torch.Tensor | None = None,
                cur_callout_bc_coef: torch.Tensor | None = None,
                mb_pyr_targets: HorizonPyramidTargets | None = None,
                mb_pyr_grad_scale: float = 0.0,
                mb_foveal_targets: tuple[torch.Tensor, torch.Tensor] | None = None,
                mb_pyr_return_metrics: bool = False,
            ) -> tuple[torch.Tensor, ...]:
                mb_b = mb_self.shape[1]
                tb = t_len * mb_b
                mb_alive_f = mb_alive.to(torch.float32)
                alive_denom = mb_alive_f.sum().clamp_min(1.0)
                mb_init = AgentState(
                    h_phys=init_h_phys,
                    h_social=init_h_social,
                    prev_h=init_prev_h,
                    prev_act=init_prev_act,
                    has_prev=init_has_prev,
                    h_macro=init_h_macro,
                    latched_vis_tokens=init_latched_vis_tokens,
                    latched_vis_valid=init_latched_vis_valid,
                    vis_tick=init_vis_tick,
                    h_spatial_mem=init_h_spatial_mem,
                )

                with amp_ctx:
                    mb_vis_tok_flat: torch.Tensor | None = None
                    mb_vis_mask_flat: torch.Tensor | None = None
                    if use_pixel_stem_active and mb_vis is not None:
                        mb_vis_tok_seq, mb_vis_val_seq, _, _, _ = agent.encode_vis_sequence(
                            mb_vis,
                            mb_done_prev,
                            mb_init,
                            agent_slots=mb_vis_agent_slots,
                            team_size=team_size,
                        )
                        mb_vis_tok_flat = mb_vis_tok_seq.reshape(tb, VIS_NUM_TOKENS, agent.d_model)
                        mb_vis_mask_flat = mb_vis_val_seq.reshape(tb, 1).expand(tb, VIS_NUM_TOKENS)
                    h_flat = agent.encode_obs(
                        mb_self.reshape(tb, SELF_OBS_DIM),
                        mb_ray.reshape(tb, NUM_RAYS, RAY_FEAT_DIM),
                        mb_tok.reshape(tb, MAX_TOKENS, TOKEN_DIM),
                        mb_tmask.reshape(tb, MAX_TOKENS),
                        mb_rc.reshape(tb, RULE_CARD_DIM),
                        nav_obs=mb_nav.reshape(tb, NAV_OBS_DIM) if (use_nav_obs_active and mb_nav is not None) else None,
                        audio_obs=(
                            mb_audio.reshape(tb, AUDIO_EARS, AUDIO_DIM)
                            if (use_audio_stem_active and mb_audio is not None)
                            else None
                        ),
                        visual_tokens=mb_vis_tok_flat,
                        visual_mask=mb_vis_mask_flat,
                    )
                    h_seq = h_flat.view(t_len, mb_b, agent.d_model)

                    tx_out: dict[str, torch.Tensor] | None = None
                    r_seq_4d: torch.Tensor | None = None
                    mb_n_radio = 0
                    if use_vq_radio_active:
                        assert agent.vq_radio is not None and mb_r_prev is not None and mb_r_mask is not None
                        mb_n_radio = mb_r_prev.shape[1]
                        z_phys_seq, z_team_base, z_opp_seq = agent.unroll_context(
                            h_seq,
                            mb_prev_act,
                            mb_done_prev,
                            mb_init,
                            restore_h_phys=mb_rst_h_phys if retake_preserve_state_active else None,
                            restore_h_social=mb_rst_h_social if retake_preserve_state_active else None,
                            restore_prev_h=mb_rst_prev_h if retake_preserve_state_active else None,
                            restore_has_prev=mb_rst_has_prev if retake_preserve_state_active else None,
                        )
                        h_4d = h_seq.view(t_len, mb_n_radio, team_size, -1)
                        with torch.no_grad():
                            r_roll = agent.vq_radio.receive(h_4d, mb_r_prev, mb_r_mask).reshape(
                                t_len, mb_b, agent.team_dim
                            )
                            r_roll = gate_vq_radio_by_team_comms(r_roll, mb_self)
                        tx_out = agent.vq_radio.transmit(h_seq.detach(), (z_team_base + r_roll).detach())
                        if t_len > 1:
                            alive_4d = mb_alive.view(t_len, mb_n_radio, team_size)
                            done_prev_4d = mb_done_prev.view(t_len, mb_n_radio, team_size)
                            keep_tx = ((~done_prev_4d[1:]) & alive_4d[:-1]).to(tx_out["z_q"].dtype).unsqueeze(-1)
                            shifted = tx_out["z_q"].view(t_len, mb_n_radio, team_size, -1)[:-1] * keep_tx
                            live_prev = torch.cat([mb_r_prev[:1].to(tx_out["z_q"].dtype), shifted], dim=0)
                        else:
                            live_prev = mb_r_prev.to(tx_out["z_q"].dtype)
                        # Detach h_4d into receive() so RadioRxAuxHeads & radio attention cannot leak
                        # auxiliary gradients back into encode_obs (core_params), while preserving full
                        # end-to-end STE gradients r_seq -> rx_* -> live_prev -> codebook/tx_proj.
                        r_seq_4d = agent.vq_radio.receive(h_4d.detach(), live_prev, mb_r_mask)
                        r_seq = r_seq_4d.reshape(t_len, mb_b, agent.team_dim)
                        r_seq = gate_vq_radio_by_team_comms(r_seq, mb_self)
                        z_team_seq = z_team_base + r_seq
                    else:
                        z_phys_seq, z_team_seq, z_opp_seq = agent.unroll_context(
                            h_seq,
                            mb_prev_act,
                            mb_done_prev,
                            mb_init,
                            restore_h_phys=mb_rst_h_phys if retake_preserve_state_active else None,
                            restore_h_social=mb_rst_h_social if retake_preserve_state_active else None,
                            restore_prev_h=mb_rst_prev_h if retake_preserve_state_active else None,
                            restore_has_prev=mb_rst_has_prev if retake_preserve_state_active else None,
                        )

                    z_macro_seq: torch.Tensor | None = None
                    if use_macro_mingru_active:
                        z_macro_seq, _ = agent.unroll_macro_context(
                            h_seq,
                            mb_done_prev,
                            mb_init,
                            restore_h_macro=mb_rst_h_macro if retake_preserve_state_active else None,
                        )

                    spatial_mem_seq: torch.Tensor | None = None
                    if use_spatial_mem_active:
                        spatial_mem_seq, _ = agent.unroll_spatial_mem(
                            h_seq,
                            mb_self,
                            mb_done_prev,
                            mb_init,
                            restore_h_mem=mb_rst_h_spatial_mem if retake_preserve_state_active else None,
                            env_dims=mb_swm_env_dims,
                        )

                    mb_slam_f: torch.Tensor | None = (
                        mb_slam_u8.to(torch.float32) * (1.0 / 255.0)
                        if (use_slam_obs_active and mb_slam_u8 is not None)
                        else None
                    )

                    live_mradio_vec: torch.Tensor | None = None
                    mr_tx_mb: dict[str, torch.Tensor] | None = None
                    if (
                        use_macro_radio_active
                        and agent.macro_radio is not None
                        and mb_mr_prev_emb is not None
                        and mb_mr_prev_code is not None
                        and mb_mr_mask is not None
                    ):
                        n_mb_mr = mb_mr_prev_emb.shape[1]
                        mr_in = (
                            torch.cat([h_seq.detach(), z_macro_seq.detach()], dim=-1)
                            if (use_macro_mingru_active and z_macro_seq is not None)
                            else h_seq.detach()
                        )
                        mr_tx_mb = agent.macro_radio.transmit(mr_in.reshape(tb, -1))
                        z_q_4d = mr_tx_mb["z_q"].view(t_len, n_mb_mr, team_size, MACRO_RADIO_DIM)
                        if mb_mr_latch_src is not None:
                            has_live_mr = mb_mr_latch_src >= 0
                            gather_t = (
                                mb_mr_latch_src.clamp(0, t_len - 1)
                                .unsqueeze(-1)
                                .expand(-1, -1, -1, MACRO_RADIO_DIM)
                            )
                            live_from_chunk = torch.gather(z_q_4d, 0, gather_t)
                            live_latched_emb = torch.where(
                                has_live_mr.unsqueeze(-1),
                                live_from_chunk,
                                mb_mr_prev_emb.to(z_q_4d.dtype),
                            )
                        else:
                            live_latched_emb = mb_mr_prev_emb.to(z_q_4d.dtype)
                        live_mradio_vec = agent.macro_radio.receive(
                            live_latched_emb.reshape(t_len * n_mb_mr, team_size, MACRO_RADIO_DIM),
                            mb_mr_prev_code.reshape(t_len * n_mb_mr, team_size),
                            mb_mr_mask.reshape(t_len * n_mb_mr, team_size, team_size),
                        ).reshape(t_len, mb_b, MACRO_RADIO_DIM)

                    mb_sm = (
                        compute_stance_mask(
                            mb_self,
                            mb_rc,
                            num_stance_acts=agent_num_stance_acts,
                            dynamic_movement=env_dynamic_movement_static,
                        )
                        if use_stance_mask_static
                        else None
                    )
                    mb_mm = (
                        compute_move_mask(mb_nav, mb_rc)
                        if (use_move_mask_static and use_nav_obs_active and mb_nav is not None)
                        else None
                    )
                    fc_mb_out: dict[str, Any] | None = None
                    if (
                        use_horizon_pyramid_active
                        and agent.horizon_pyramid_bottleneck is not None
                    ):
                        fc_mb_zm = (
                            z_macro_seq
                            if (use_macro_mingru_active and z_macro_seq is not None)
                            else (
                                h_seq.new_zeros((t_len, mb_b, agent.macro_dim))
                                if use_macro_mingru_active
                                else None
                            )
                        )
                        fc_mb_out = agent.horizon_pyramid_bottleneck(
                            h_seq,
                            z_opp_seq,
                            z_team_seq,
                            fc_mb_zm,
                            grad_scale=float(mb_pyr_grad_scale),
                        )
                    c_logits: torch.Tensor | None = None
                    if use_callout_head_active and mb_callout is not None:
                        m_logits, a_logits, s_logits, c_logits = agent.actor_logits(
                            h_seq,
                            z_phys_seq,
                            z_team_seq,
                            z_opp_seq,
                            self_obs=mb_self,
                            stance_mask=mb_sm,
                            move_mask=mb_mm,
                            rule_card=mb_rc,
                            z_macro=z_macro_seq,
                            macro_option=mb_macro_opt,
                            macro_radio_vec=live_mradio_vec,
                            nav_obs=mb_nav if (use_nav_obs_active and mb_nav is not None) else None,
                            slam_obs=mb_slam_f,
                            spatial_mem=spatial_mem_seq,
                            prev_act=mb_prev_act,
                            callout_mask=mb_callout_mask,
                            return_callout=True,
                            env_dims=mb_swm_env_dims,
                            forecast_summary=(fc_mb_out["summary"] if fc_mb_out is not None else None),
                        )
                    else:
                        m_logits, a_logits, s_logits = agent.actor_logits(
                            h_seq,
                            z_phys_seq,
                            z_team_seq,
                            z_opp_seq,
                            self_obs=mb_self,
                            stance_mask=mb_sm,
                            move_mask=mb_mm,
                            rule_card=mb_rc,
                            z_macro=z_macro_seq,
                            macro_option=mb_macro_opt,
                            macro_radio_vec=live_mradio_vec,
                            nav_obs=mb_nav if (use_nav_obs_active and mb_nav is not None) else None,
                            slam_obs=mb_slam_f,
                            spatial_mem=spatial_mem_seq,
                            prev_act=mb_prev_act,
                            env_dims=mb_swm_env_dims,
                            forecast_summary=(fc_mb_out["summary"] if fc_mb_out is not None else None),
                        )

                    # Factored fp32 log-prob + per-head entropies (single log_softmax per head).
                    new_lp, ent_m, ent_a, ent_s = agent.factored_log_prob_and_head_entropies(
                        m_logits,
                        a_logits,
                        s_logits,
                        mb_move,
                        mb_aim,
                        mb_stance,
                        stance_mask=mb_sm,
                        move_mask=mb_mm,
                    )
                    ent_c_scaled = ent_s.new_zeros(ent_s.shape)
                    if use_callout_head_active and c_logits is not None and mb_callout is not None:
                        lp_c, ent_c_scaled, _ = compute_callout_ppo_terms(
                            c_logits,
                            mb_callout,
                            mb_callout_mask,
                            mb_self,
                            mb_alive,
                            ent_scale=callout_ent_scale_f,
                        )
                        new_lp = new_lp + lp_c
                    entropy = ent_m + ent_a + ent_s + ent_c_scaled

                    log_ratio = (new_lp - mb_old_lp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef_f, 1.0 + clip_coef_f)
                    pg_loss = (torch.maximum(pg1, pg2) * mb_alive_f).sum() / alive_denom
                    ent_loss = (entropy * mb_alive_f).sum() / alive_denom
                    ent_m_mean = (ent_m * mb_alive_f).sum() / alive_denom
                    ent_a_mean = (ent_a * mb_alive_f).sum() / alive_denom
                    ent_s_mean = (ent_s * mb_alive_f).sum() / alive_denom
                    ent_c_mean = (ent_c_scaled * mb_alive_f).sum() / alive_denom
                    ent_weighted = ent_mult_0 * ent_m_mean + ent_mult_1 * ent_a_mean + ent_mult_2 * ent_s_mean + ent_c_mean
                    if use_callout_head_active and call_listener_coef_f > 0.0:
                        call_listener_loss = compute_call_listener_loss(
                            agent, h_seq, mb_tok, mb_tmask, mb_self, mb_alive
                        )
                    else:
                        call_listener_loss = pg_loss.new_zeros(())
                    if use_prior_kl_static:
                        prior_kl_weighted, _, _, _ = compute_prior_kl_loss(
                            m_logits,
                            a_logits,
                            s_logits,
                            mb_alive_f,
                            stance_mask=mb_sm,
                            move_mask=mb_mm,
                            head_mult=(ent_mult_0, ent_mult_1, ent_mult_2),
                            prior_move_logits=prior_move_logits_t,
                            prior_aim_logits=cur_prior_aim_logits,
                            prior_stance_logits=cur_prior_stance_logits,
                        )
                    else:
                        prior_kl_weighted = pg_loss.new_zeros(())
                    if use_caps_static:
                        caps_loss = compute_event_gated_caps_loss(
                            m_logits,
                            a_logits,
                            mb_self,
                            mb_tok,
                            mb_tmask,
                            mb_done_prev,
                            mb_alive,
                            s_logits=s_logits,
                            stance_mask=mb_sm,
                            caps_stance_weight=caps_stance_weight_f,
                            nav_obs=(mb_nav if (use_nav_obs_active and mb_nav is not None) else None),
                            prev_move=(mb_prev_act[..., 1:NUM_MOVE_DIRS] > 0.5).any(dim=-1),
                            move_mask=mb_mm,
                            gate_aim_on_visible=use_caps_gate_aim_static,
                        )
                    else:
                        caps_loss = pg_loss.new_zeros(())
                    if use_util_bc_static and mb_util_bc_mask is not None and compute_util_bc_loss_fn is not None:
                        util_bc_loss, util_bc_frac = compute_util_bc_loss_fn(
                            s_logits,
                            mb_sm,
                            mb_util_bc_mask,
                            mb_alive_f,
                        )
                    else:
                        util_bc_loss = pg_loss.new_zeros(())
                        util_bc_frac = pg_loss.new_zeros(())
                    if use_callout_bc_static and c_logits is not None and mb_callout_bc_tgt is not None:
                        callout_bc_loss = compute_callout_bc_loss(
                            c_logits,
                            mb_callout_mask,
                            mb_callout_bc_tgt,
                            mb_self,
                            mb_alive_f,
                            alive_denom,
                        )
                    else:
                        callout_bc_loss = pg_loss.new_zeros(())
                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * mb_alive_f).sum() / alive_denom
                        clipfrac = (((ratio - 1.0).abs() > clip_coef_f).to(torch.float32) * mb_alive_f).sum() / alive_denom
                        lp_diff = ((new_lp - mb_old_lp).abs() * mb_alive_f).sum() / alive_denom

                    # CTDE 6-component value loss across ALL ticks using vectorized last-alive (h, self, z_social).
                    h_det = h_seq.detach()
                    z_social_det = torch.cat([z_team_seq, z_opp_seq], dim=-1).detach()
                    h_pool = torch.cat([mb_init_critic_h.to(h_det.dtype).unsqueeze(0), h_det], dim=0)
                    self_pool = torch.cat([mb_init_critic_self.to(mb_self.dtype).unsqueeze(0), mb_self], dim=0)
                    zsoc_pool = torch.cat(
                        [mb_init_critic_z_social.to(z_social_det.dtype).unsqueeze(0), z_social_det], dim=0
                    )
                    t_idx = torch.arange(1, t_len + 1, device=device, dtype=torch.long).unsqueeze(1).expand(t_len, mb_b)
                    alive_idx = torch.where(mb_alive, t_idx, torch.zeros_like(t_idx))
                    last_idx = torch.cummax(alive_idx, dim=0).values
                    h_for_critic = torch.gather(h_pool, 0, last_idx.unsqueeze(-1).expand(-1, -1, agent.d_model))
                    self_for_critic = torch.gather(self_pool, 0, last_idx.unsqueeze(-1).expand(-1, -1, SELF_OBS_DIM))
                    z_social_for_critic = torch.gather(
                        zsoc_pool, 0, last_idx.unsqueeze(-1).expand(-1, -1, agent.social_dim)
                    )
                    macro_ctx_for_critic: torch.Tensor | None = None
                    if use_critic_macro_active:
                        assert mb_init_critic_macro_ctx is not None
                        mc_seq = _build_macro_ctx_tensor(
                            z_macro=z_macro_seq,
                            macro_option=mb_macro_opt,
                            use_macro_mingru=use_macro_mingru_active,
                            macro_dim=agent.macro_dim,
                            use_macro_manager=use_macro_manager_active,
                            lead_shape=(t_len, mb_b),
                            device=device,
                        )
                        mc_pool = torch.cat(
                            [mb_init_critic_macro_ctx.to(mc_seq.dtype).unsqueeze(0), mc_seq], dim=0
                        )
                        macro_ctx_for_critic = torch.gather(
                            mc_pool, 0, last_idx.unsqueeze(-1).expand(-1, -1, critic_macro_dim_active)
                        )
                    v_loss = critic.compute_value_loss(
                        mb_gs,
                        h_for_critic,
                        mb_rc,
                        mb_ret,
                        cur_critic_w,
                        self_obs=self_for_critic,
                        alive_now=mb_alive_f.unsqueeze(-1),
                        z_social=z_social_for_critic,
                        alive_mask=mb_alive,
                        critic_map_feats=mb_cmap if use_critic_map_active else None,
                        macro_ctx=macro_ctx_for_critic,
                        armed_nav_feats=(
                            armed_relative_nav_features(mb_self, mb_nav)
                            if (armed_relative_nav_active and mb_nav is not None)
                            else None
                        ),
                    ).float()

                    # EMAgnet forward KL(pi_ema || pi) from precomputed fp32 EMA logits.
                    zero_f = pg_loss.new_zeros(())
                    if has_ema:
                        assert mb_ema_m is not None and mb_ema_a is not None and mb_ema_s is not None
                        kl_m = masked_categorical_kl(mb_ema_m, m_logits.float(), mb_mm)
                        kl_a = (
                            F.softmax(mb_ema_a, dim=-1)
                            * (F.log_softmax(mb_ema_a, dim=-1) - F.log_softmax(a_logits.float(), dim=-1))
                        ).sum(dim=-1)
                        kl_s = masked_categorical_kl(mb_ema_s, s_logits.float(), mb_sm)
                        mag_raw = ((kl_m + kl_a + kl_s) * mb_alive_f).sum() / alive_denom
                        mag_loss = mag_raw * (cur_magnet_w > 0.0).to(torch.float32)
                    else:
                        mag_loss = zero_f

                    # Online Cross-Architecture Teacher Distillation (Slice CT-2):
                    # Disagreement- & advantage-gated policy KL (with Z_valid stance-mask weighting)
                    # + decaying h_t cosine alignment over alive ticks.
                    if has_teacher:
                        assert (
                            mb_teacher_m is not None
                            and mb_teacher_a is not None
                            and mb_teacher_s_raw is not None
                            and mb_teacher_h is not None
                            and cur_teacher_kl_w is not None
                            and cur_teacher_lat_w is not None
                        )
                        teacher_student_sm = (
                            mb_sm
                            if mb_sm is not None
                            else compute_stance_mask(
                                mb_self,
                                rule_card=mb_rc,
                                num_stance_acts=agent_num_stance_acts,
                                dynamic_movement=env_dynamic_movement_static,
                            )
                        )
                        (
                            t_kl_raw,
                            t_lat_raw,
                            t_lat_cos,
                            t_z_valid_mean,
                            t_gate_mean,
                        ) = compute_teacher_distill_loss(
                            m_logits,
                            a_logits,
                            s_logits,
                            h_seq,
                            mb_teacher_m,
                            mb_teacher_a,
                            mb_teacher_s_raw,
                            mb_teacher_h,
                            mb_move,
                            mb_aim,
                            mb_stance,
                            mb_adv,
                            mb_alive_f,
                            student_stance_mask=teacher_student_sm,
                            student_move_mask=mb_mm,
                            adv_gate=teacher_adv_gate_static,
                            tau_adv=0.5,
                            head_weights=(1.0, 1.0, 0.7),
                            lat_proj=teacher_lat_proj,
                        )
                        teacher_kl_term = cur_teacher_kl_w * t_kl_raw
                        teacher_lat_term = cur_teacher_lat_w * t_lat_raw
                    else:
                        t_kl_raw = zero_f
                        t_lat_cos = zero_f
                        t_z_valid_mean = zero_f
                        t_gate_mean = zero_f
                        teacher_kl_term = zero_f
                        teacher_lat_term = zero_f

                    # Mini-JEPA dynamics + TC-SIGReg + Belief Ghost + Phase R2 Spatial WM supervision.
                    if run_jepa_static:
                        j_out = agent.compute_jepa_losses(
                            z_seq=h_seq,
                            move_seq=mb_move,
                            aim_seq=mb_aim,
                            stance_seq=mb_stance,
                            done_seq=mb_done,
                            z_phys_seq=z_phys_seq,
                            z_opp_seq=z_opp_seq,
                            alive_seq=mb_alive,
                            ghost_targets=mb_ghost_tgt,
                            ghost_valid=mb_ghost_val,
                            horizon=jepa_horizon_i,
                            tc_sigreg=True,
                            sigreg_weight=sigreg_w_f,
                            belief_weight=belief_w_f,
                        )
                        jepa_total = j_out["total"].float()
                        j_sigreg = j_out["sigreg"].float()
                        j_belief = j_out["belief"].float()
                        if (
                            use_swm_static
                            and mb_swm_occ_idx is not None
                            and mb_swm_occ_mask is not None
                            and mb_swm_solid is not None
                            and mb_swm_clear_fov is not None
                            and mb_swm_afford is not None
                            and mb_swm_los is not None
                            and mb_swm_see_k is not None
                            and mb_swm_see_val is not None
                        ):
                            swm_out = agent.compute_spatial_wm_losses(
                                h_seq=h_seq,
                                z_phys_seq=z_phys_seq,
                                z_opp_seq=z_opp_seq,
                                self_obs_seq=mb_self,
                                move_seq=mb_move,
                                aim_seq=mb_aim,
                                stance_seq=mb_stance,
                                done_seq=mb_done,
                                alive_seq=mb_alive,
                                occ_cell_idx=mb_swm_occ_idx,
                                occ_enemy_mask=mb_swm_occ_mask,
                                solid_mask=mb_swm_solid,
                                clear_fov_mask=mb_swm_clear_fov,
                                afford_blocked_8dir=mb_swm_afford,
                                in_enemy_los=mb_swm_los,
                                see_enemy_k=mb_swm_see_k,
                                see_valid_k=mb_swm_see_val,
                                cell_static_feats=mb_swm_cell_sf,
                                occ_weight=swm_occ_w_f,
                                ego_weight=swm_ego_w_f,
                                vis_weight=swm_vis_w_f,
                                h_grad_scale=swm_h_grad_scale_f,
                                slam_obs_seq=mb_slam_f,
                                spatial_mem_seq=spatial_mem_seq,
                                mem_grad_scale=swm_mem_grad_scale_f,
                                env_dims=mb_swm_env_dims,
                                mem_dims=mb_swm_env_dims,
                            )
                            jepa_total = jepa_total + swm_out["total"].float()
                            swm_occ_l = swm_out["occ"].float()
                            swm_ego_l = swm_out["ego"].float()
                            swm_vis_l = swm_out["vis"].float()
                        else:
                            swm_occ_l = zero_f
                            swm_ego_l = zero_f
                            swm_vis_l = zero_f
                    else:
                        jepa_total = zero_f
                        j_sigreg = zero_f
                        j_belief = zero_f
                        swm_occ_l = zero_f
                        swm_ego_l = zero_f
                        swm_vis_l = zero_f

                    # Phase 2B dense static-shape SemanticAligner (zero nonzero() / zero graph breaks).
                    if sem_active_static:
                        assert (
                            aligner is not None
                            and sem_rollout_delta_dense is not None
                            and mb_act_oh is not None
                            and mb_cap_sem is not None
                            and mb_sem_ok is not None
                        )
                        dz = sem_rollout_delta_dense(
                            agent,
                            h_seq,
                            mb_act_oh.to(h_seq.dtype),
                            z_phys_seq,
                            k_sem,
                            h_grad_scale=sem_h_grad_scale_f,
                        )
                        s_out = aligner(
                            dz.reshape(-1, agent.d_model),
                            mb_cap_sem.reshape(-1),
                            valid_mask=mb_sem_ok.reshape(-1),
                        )
                        sem_total = s_out["total"].float()
                        sem_n_f = s_out["n_valid"].detach().float()
                        sem_nce_w = s_out["nce"].detach().float() * sem_n_f
                        sem_cos_w = s_out["cos"].detach().float() * sem_n_f
                        sem_acc_w = s_out["acc"].detach().float() * sem_n_f
                    else:
                        sem_total = zero_f
                        sem_nce_w = zero_f
                        sem_cos_w = zero_f
                        sem_acc_w = zero_f
                        sem_n_f = zero_f

                    # Phase 2D VQ-Radio losses + training-only scale-invariant RadioRxAuxHeads (branchless).
                    if use_vq_radio_active:
                        assert agent.vq_radio is not None and tx_out is not None
                        vq_losses = agent.vq_radio.compute_losses(
                            tx_out,
                            alive_mask=mb_alive,
                            anchor_projector=radio_anchor_proj,
                            anchor_embeddings=radio_anchor_embs,
                            ground_targets=mb_ground_tgt,
                            ground_mask=mb_ground_mask,
                            sem_weight=radio_anchor_coef,
                            ent_weight=radio_ent_coef,
                            ground_weight=0.15,
                        )
                        radio_total = vq_losses["loss_total"].float()
                        radio_perp = vq_losses["perplexity"].detach().float()
                        radio_active = (vq_losses["active_grounded"] + vq_losses["active_emergent"]).detach().float()
                        if (
                            radio_rx_heads is not None
                            and r_seq_4d is not None
                            and mb_r_sum_tgt is not None
                            and mb_r_sum_val is not None
                            and mb_r_mask is not None
                        ):
                            rx_losses = radio_rx_heads.compute_loss(
                                r_seq_4d,
                                mb_r_sum_tgt,
                                mb_r_sum_val,
                                tx_out["code_ids"].view(t_len, mb_n_radio, team_size),
                                mb_r_mask,
                                codebag_weight=0.5,
                            )
                            radio_rx_sum_l = rx_losses["loss_summary"].float()
                            radio_rx_cb_l = rx_losses["loss_codebag"].float()
                            radio_rx_total = rx_losses["loss_total"].float()
                            if radio_rx_bias_reg_coef_f > 0.0:
                                radio_rx_total = radio_rx_total + radio_rx_bias_reg_coef_f * compute_rx_bias_reg(
                                    agent.vq_radio
                                )
                        else:
                            radio_rx_sum_l = zero_f
                            radio_rx_cb_l = zero_f
                            radio_rx_total = zero_f
                    else:
                        radio_total = zero_f
                        radio_perp = zero_f
                        radio_active = zero_f
                        radio_rx_sum_l = zero_f
                        radio_rx_cb_l = zero_f
                        radio_rx_total = zero_f

                    macro_aux_loss = zero_f
                    if (
                        use_macro_mingru_active
                        and macro_aux_head is not None
                        and mb_squad_teams is not None
                        and macro_aux_coef > 0.0
                    ):
                        n_mb_sq = mb_squad_teams.shape[0]
                        gs_sq_seq = mb_gs.view(t_len, n_mb_sq, team_size, GLOBAL_STATE_DIM)[:, :, 0, :]
                        if (
                            mb_aux_h_det is not None
                            and mb_aux_init_hm is not None
                            and mb_aux_done_prev is not None
                            and mb_aux_done_span is not None
                            and mb_aux_alive is not None
                            and mb_aux_valid is not None
                        ):
                            hist_init_st = AgentState(
                                h_phys=init_h_phys,
                                h_social=init_h_social,
                                prev_h=init_prev_h,
                                prev_act=init_prev_act,
                                has_prev=init_has_prev,
                                h_macro=mb_aux_init_hm,
                            )
                            z_macro_hist, _ = agent.unroll_macro_context(
                                mb_aux_h_det,
                                mb_aux_done_prev,
                                hist_init_st,
                                restore_h_macro=mb_aux_rst_hm,
                            )
                            assert z_macro_hist is not None
                            macro_aux_loss = compute_macro_aux_loss(
                                macro_aux_head,
                                z_macro_hist,
                                mb_aux_done_span,
                                gs_sq_seq,
                                mb_squad_teams,
                                team_size=team_size,
                                horizon=MACRO_AUX_HORIZON_TICKS,
                                alive_seq=mb_aux_alive,
                                valid_seq=mb_aux_valid,
                                prealigned=True,
                            ).float()
                        elif z_macro_seq is not None:
                            macro_aux_loss = compute_macro_aux_loss(
                                macro_aux_head,
                                z_macro_seq,
                                mb_done,
                                gs_sq_seq,
                                mb_squad_teams,
                                team_size=team_size,
                                alive_seq=mb_alive,
                            ).float()

                    macro_radio_loss = zero_f
                    if (
                        use_macro_radio_active
                        and agent.macro_radio is not None
                        and macro_radio_coef > 0.0
                    ):
                        if mr_tx_mb is None:
                            mr_in = (
                                torch.cat([h_seq.detach(), z_macro_seq.detach()], dim=-1)
                                if (use_macro_mingru_active and z_macro_seq is not None)
                                else h_seq.detach()
                            )
                            mr_tx_mb = agent.macro_radio.transmit(mr_in.reshape(tb, -1))
                        mr_gt = mb_macro_opt.reshape(tb) if mb_macro_opt is not None else None
                        macro_radio_loss = agent.macro_radio.vq_loss(
                            mr_tx_mb["z_e"], mr_tx_mb["z_q_hard"], mr_tx_mb["code_ids"], grounded_targets=mr_gt
                        ).float()

                    pyramid_aux_loss = zero_f
                    if (
                        use_horizon_pyramid_active
                        and fc_mb_out is not None
                        and agent.horizon_pyramid_decoders is not None
                        and mb_pyr_targets is not None
                        and pyramid_aux_coef > 0.0
                    ):
                        pyr_res = agent.horizon_pyramid_decoders.compute_loss(
                            fc_mb_out["z_lat"],
                            fc_mb_out["summary_logits"],
                            mb_pyr_targets,
                            alive_mask=mb_alive,
                            team_size=team_size,
                            foveal_targets=mb_foveal_targets,
                            return_metrics=bool(mb_pyr_return_metrics),
                        )
                        if mb_pyr_return_metrics:
                            pyr_res_l, pyr_m = pyr_res
                            pyramid_aux_loss = pyr_res_l.float()
                            last_pyr_metrics.clear()
                            last_pyr_metrics.update(pyr_m)
                        else:
                            pyramid_aux_loss = pyr_res.float()

                    ent_reg_term = (
                        cur_ent_coef * prior_kl_weighted
                        if use_prior_kl_static
                        else (-cur_ent_coef * ent_weighted)
                    )
                    loss = (
                        cur_pg_scale
                        * (
                            pg_loss
                            + ent_reg_term
                            + caps_coef_f * caps_loss
                            + cur_magnet_w * mag_loss
                            + teacher_kl_term
                            + teacher_lat_term
                        )
                        + vf_coef_f * v_loss
                        + (cur_jepa_coef * jepa_total if run_jepa_static else zero_f)
                        + cur_sem_coef * sem_total
                        + cur_radio_coef * radio_total
                        + cur_radio_rx_coef * radio_rx_total
                        + cur_pg_scale * (
                            macro_aux_coef * macro_aux_loss
                            + pyramid_aux_coef * pyramid_aux_loss
                            + macro_radio_coef * macro_radio_loss
                            + call_listener_coef_f * call_listener_loss
                            + (
                                cur_util_bc_coef * util_bc_loss
                                if (use_util_bc_static and cur_util_bc_coef is not None)
                                else zero_f
                            )
                            + (
                                cur_callout_bc_coef * callout_bc_loss
                                if (use_callout_bc_static and cur_callout_bc_coef is not None)
                                else zero_f
                            )
                        )
                    )

                metrics_vec = torch.stack(
                    [
                        pg_loss.detach().float(),
                        v_loss.detach().float(),
                        ent_loss.detach().float(),
                        ent_m_mean.detach().float(),
                        ent_a_mean.detach().float(),
                        ent_s_mean.detach().float(),
                        approx_kl.detach().float(),
                        clipfrac.detach().float(),
                        lp_diff.detach().float(),
                        mag_loss.detach().float(),
                        jepa_total.detach().float(),
                        j_sigreg.detach().float(),
                        j_belief.detach().float(),
                        sem_nce_w,
                        sem_cos_w,
                        sem_acc_w,
                        sem_n_f,
                        radio_total.detach().float(),
                        radio_perp,
                        radio_active,
                        radio_rx_sum_l.detach().float(),
                        radio_rx_cb_l.detach().float(),
                        prior_kl_weighted.detach().float(),
                        caps_loss.detach().float(),
                        t_kl_raw.detach().float(),
                        t_lat_cos.detach().float(),
                        t_z_valid_mean.detach().float(),
                        t_gate_mean.detach().float(),
                        swm_occ_l.detach().float(),
                        swm_ego_l.detach().float(),
                        swm_vis_l.detach().float(),
                        macro_aux_loss.detach().float(),
                        util_bc_loss.detach().float(),
                        util_bc_frac.detach().float(),
                        pyramid_aux_loss.detach().float(),
                    ]
                )
                if use_vq_radio_active:
                    assert tx_out is not None
                    return loss, metrics_vec, tx_out["z_e"].detach().float()
                return loss, metrics_vec

            return (
                torch.compile(_ppo_fwd_loss_impl, mode=ppo_compile_mode)
                if (use_compile and not use_compile_blocked)
                else _ppo_fwd_loss_impl
            )

        def _critic_warmup_fwd_loss_impl(
            mb_gs: torch.Tensor,
            mb_h_critic: torch.Tensor,
            mb_rc: torch.Tensor,
            mb_self_critic: torch.Tensor,
            mb_zsoc_critic: torch.Tensor,
            mb_ret: torch.Tensor,
            mb_alive: torch.Tensor,
            cur_critic_w: torch.Tensor,
            mb_cmap: torch.Tensor | None = None,
            mb_macro_ctx_critic: torch.Tensor | None = None,
            mb_armed_nav: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mb_alive_f = mb_alive.to(torch.float32)
            with amp_ctx:
                v_loss = critic.compute_value_loss(
                    mb_gs,
                    mb_h_critic,
                    mb_rc,
                    mb_ret,
                    cur_critic_w,
                    self_obs=mb_self_critic,
                    alive_now=mb_alive_f.unsqueeze(-1),
                    z_social=mb_zsoc_critic,
                    alive_mask=mb_alive,
                    critic_map_feats=mb_cmap if use_critic_map_active else None,
                    macro_ctx=mb_macro_ctx_critic if use_critic_macro_active else None,
                    armed_nav_feats=mb_armed_nav,
                ).float()
            return vf_coef_f * v_loss, v_loss.detach()

        ppo_fwd_loss_fn = _make_ppo_fwd_loss(True)
        ppo_fwd_loss_nojepa_fn = (
            _make_ppo_fwd_loss(False) if (use_jepa_static and jepa_every > 1) else ppo_fwd_loss_fn
        )

        # Static-shape compiled EMA chunk forward for fast EMAgnet KL precomputation.
        ema_chunk_fn: Any = None
        ema_n_chunks = 1
        if ema_agent is not None:
            min_ema_chunks = min(n_squads, max(2, math.ceil(n_streams / 240)))
            ema_n_chunks = min_ema_chunks
            for cand_c in range(min_ema_chunks, n_squads + 1):
                if n_squads % cand_c == 0:
                    ema_n_chunks = cand_c
                    break
            ema_has_nav_static = bool(
                getattr(ema_agent, "use_nav_obs", False) or getattr(ema_agent, "use_dir_move_head", False)
            )
            ema_has_radio_static = bool(
                use_vq_radio_active and ema_agent.use_vq_radio and ema_agent.vq_radio is not None
            )

            ema_has_macro_mingru_static = bool(
                use_macro_mingru_active and getattr(ema_agent, "use_macro_mingru", False)
            )
            ema_has_macro_radio_static = bool(
                use_macro_radio_active
                and getattr(ema_agent, "use_macro_radio", False)
                and getattr(ema_agent, "macro_radio", None) is not None
            )
            ema_has_slam_static = bool(
                use_slam_obs_active and getattr(ema_agent, "use_slam_obs", False)
            )
            ema_has_spatial_mem_static = bool(
                use_spatial_mem_active and getattr(ema_agent, "use_spatial_mem", False)
            )

            def _ema_chunk_fwd_impl(
                c_self: torch.Tensor,
                c_ray: torch.Tensor,
                c_tok: torch.Tensor,
                c_tmask: torch.Tensor,
                c_rc_sq: torch.Tensor,
                c_prev_act: torch.Tensor,
                c_done_prev: torch.Tensor,
                init_hp: torch.Tensor,
                init_hs: torch.Tensor,
                init_ph: torch.Tensor,
                init_pa: torch.Tensor,
                init_hprev: torch.Tensor,
                c_nav: torch.Tensor | None,
                c_r_prev: torch.Tensor | None,
                c_r_mask: torch.Tensor | None,
                init_hm: torch.Tensor | None = None,
                c_macro_opt: torch.Tensor | None = None,
                c_mr_prev_emb: torch.Tensor | None = None,
                c_mr_prev_code: torch.Tensor | None = None,
                c_mr_mask: torch.Tensor | None = None,
                c_rst_h_phys: torch.Tensor | None = None,
                c_rst_h_social: torch.Tensor | None = None,
                c_rst_prev_h: torch.Tensor | None = None,
                c_rst_has_prev: torch.Tensor | None = None,
                c_rst_h_macro: torch.Tensor | None = None,
                c_slam_u8: torch.Tensor | None = None,
                init_h_spatial_mem: torch.Tensor | None = None,
                c_rst_h_spatial_mem: torch.Tensor | None = None,
                c_env_dims_sq: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                c_b_i = c_self.shape[1]
                c_q_i = c_rc_sq.shape[1]
                c_tb_i = t_len * c_b_i
                c_rc_f = (
                    c_rc_sq.unsqueeze(2)
                    .expand(t_len, c_q_i, team_size, RULE_CARD_DIM)
                    .reshape(c_tb_i, RULE_CARD_DIM)
                )
                c_init_st = AgentState(
                    h_phys=init_hp,
                    h_social=init_hs,
                    prev_h=init_ph,
                    prev_act=init_pa,
                    has_prev=init_hprev,
                    h_macro=init_hm,
                    h_spatial_mem=init_h_spatial_mem,
                )
                with amp_ctx:
                    ema_h = ema_agent.encode_obs(
                        c_self.reshape(c_tb_i, SELF_OBS_DIM),
                        c_ray.reshape(c_tb_i, NUM_RAYS, RAY_FEAT_DIM),
                        c_tok.reshape(c_tb_i, MAX_TOKENS, TOKEN_DIM),
                        c_tmask.reshape(c_tb_i, MAX_TOKENS),
                        c_rc_f,
                        nav_obs=c_nav.reshape(c_tb_i, NAV_OBS_DIM) if (ema_has_nav_static and c_nav is not None) else None,
                    ).view(t_len, c_b_i, agent.d_model)
                    ema_r_seq: torch.Tensor | None = None
                    if ema_has_radio_static and c_r_prev is not None and c_r_mask is not None:
                        assert ema_agent.vq_radio is not None
                        ema_r_seq = ema_agent.vq_radio.receive(
                            ema_h.view(t_len, c_q_i, team_size, -1),
                            c_r_prev,
                            c_r_mask,
                        ).reshape(t_len, c_b_i, ema_agent.team_dim)
                        ema_r_seq = gate_vq_radio_by_team_comms(ema_r_seq, c_self)
                    ema_zp, ema_zt, ema_zo = ema_agent.unroll_context(
                        ema_h,
                        c_prev_act,
                        c_done_prev,
                        c_init_st,
                        radio_vec_seq=ema_r_seq,
                        restore_h_phys=c_rst_h_phys if retake_preserve_state_active else None,
                        restore_h_social=c_rst_h_social if retake_preserve_state_active else None,
                        restore_prev_h=c_rst_prev_h if retake_preserve_state_active else None,
                        restore_has_prev=c_rst_has_prev if retake_preserve_state_active else None,
                    )
                    ema_zm: torch.Tensor | None = None
                    if ema_has_macro_mingru_static:
                        ema_zm, _ = ema_agent.unroll_macro_context(
                            ema_h,
                            c_done_prev,
                            c_init_st,
                            restore_h_macro=c_rst_h_macro if retake_preserve_state_active else None,
                        )
                    c_env_dims_f = (
                        c_env_dims_sq.unsqueeze(2)
                        .expand(t_len, c_q_i, team_size)
                        .reshape(t_len, c_b_i)
                        if ((ema_has_slam_static or ema_has_spatial_mem_static) and c_env_dims_sq is not None)
                        else None
                    )
                    ema_sm: torch.Tensor | None = None
                    if ema_has_spatial_mem_static:
                        ema_sm, _ = ema_agent.unroll_spatial_mem(
                            ema_h,
                            c_self,
                            c_done_prev,
                            c_init_st,
                            restore_h_mem=c_rst_h_spatial_mem if retake_preserve_state_active else None,
                            env_dims=c_env_dims_f,
                        )
                    ema_slam_f: torch.Tensor | None = (
                        c_slam_u8.to(torch.float32) * (1.0 / 255.0)
                        if (ema_has_slam_static and c_slam_u8 is not None)
                        else None
                    )
                    ema_mr: torch.Tensor | None = None
                    if (
                        ema_has_macro_radio_static
                        and ema_agent.macro_radio is not None
                        and c_mr_prev_emb is not None
                        and c_mr_prev_code is not None
                        and c_mr_mask is not None
                    ):
                        ema_mr = ema_agent.macro_radio.receive(
                            c_mr_prev_emb.reshape(t_len * c_q_i, team_size, MACRO_RADIO_DIM).to(ema_h.dtype),
                            c_mr_prev_code.reshape(t_len * c_q_i, team_size),
                            c_mr_mask.reshape(t_len * c_q_i, team_size, team_size),
                        ).reshape(t_len, c_b_i, MACRO_RADIO_DIM)
                    em_l, ea_l, es_l = ema_agent.actor_logits(
                        ema_h,
                        ema_zp,
                        ema_zt,
                        ema_zo,
                        self_obs=c_self,
                        rule_card=c_rc_f.view(t_len, c_b_i, RULE_CARD_DIM),
                        raw_move_logits=True,
                        z_macro=ema_zm,
                        macro_option=c_macro_opt,
                        macro_radio_vec=ema_mr,
                        nav_obs=c_nav if (ema_has_nav_static and c_nav is not None) else None,
                        slam_obs=ema_slam_f,
                        spatial_mem=ema_sm,
                        prev_act=c_prev_act,
                        env_dims=c_env_dims_f,
                    )
                return em_l.float(), ea_l.float(), es_l.float()

            ema_chunk_fn = (
                torch.compile(_ema_chunk_fwd_impl, mode="default")
                if (use_compile and not use_compile_blocked)
                else _ema_chunk_fwd_impl
            )

        eval_max_ticks_raw = int(getattr(args, "eval_max_ticks", 0) or 0)
        eval_max_ticks_opt: int | None = eval_max_ticks_raw if eval_max_ticks_raw > 0 else None
        async_eval_flag = getattr(args, "async_eval", None)
        use_async_eval = (
            (bool(device.type == "cuda") if async_eval_flag is None else bool(async_eval_flag))
            and args.eval_every > 0
        )
        if use_async_eval:
            eval_threads = min(4, max(1, (os.cpu_count() or 4) // 4))
            async_eval_worker = _AsyncEvalWorker(
                agent_cfg=agent.config_dict(),
                preset_id=args.preset,
                num_episodes=args.eval_episodes,
                seed=args.seed + 10_000,
                num_threads=eval_threads,
                map_pool=map_pool,
                map_id=map_id_arg,
                rule_flags_or=base_rule_flags,
                max_ticks=eval_max_ticks_opt,
                rule_flags_clear=base_rule_flags_clear,
            )

        # Teacher chunk sizing + optional one-time baseline eval (before t_start so startup eval
        # does not distort training SPS or eval_wall_share).
        teacher_n_chunks = 1
        teacher_baseline_wr: float | None = None
        teacher_released = False
        teacher_chunk_stages: TeacherChunkStages | None = None
        if teacher_agent is not None:
            min_t_chunks = min(n_squads, max(2, math.ceil(n_streams / 240)))
            teacher_n_chunks = min_t_chunks
            for cand_c in range(min_t_chunks, n_squads + 1):
                if n_squads % cand_c == 0:
                    teacher_n_chunks = cand_c
                    break
            # Exact divisor above => every chunk has the same shape, so the compiled stages never recompile.
            teacher_chunk_stages = build_teacher_chunk_stages(
                teacher_agent,
                compile_mode="default" if (use_compile and not use_compile_blocked) else None,
            )
            if teacher_baseline_wr_arg is not None:
                teacher_baseline_wr = float(teacher_baseline_wr_arg)
            elif args.eval_every > 0:
                t_eval_model = teacher_agent
                t_upg: dict[str, int] = {}
                if int(teacher_agent.self_obs_dim) < int(SELF_OBS_DIM):
                    t_upg["self_obs_dim"] = int(SELF_OBS_DIM)
                if int(teacher_agent.token_dim) < int(TOKEN_DIM):
                    t_upg["token_dim"] = int(TOKEN_DIM)
                if bool(getattr(teacher_agent, "use_nav_obs", False)) and int(teacher_agent.nav_obs_dim) < int(NAV_OBS_DIM):
                    t_upg["nav_obs_dim"] = int(NAV_OBS_DIM)
                if t_upg:
                    t_eval_model = upgrade_agent_checkpoint(
                        teacher_agent, t_upg, device=device
                    )
                    assert isinstance(t_eval_model, TactiSwarmAgent)
                    t_eval_model.eval()
                t_ev_res = run_eval_suite(
                    t_eval_model,
                    preset_id=args.preset,
                    device=device,
                    num_episodes=args.eval_episodes,
                    seed=args.seed + 10_000,
                    use_amp=use_amp,
                    map_pool=map_pool,
                    map_id=map_id_arg,
                    rule_flags_or=base_rule_flags,
                    rule_flags_clear=base_rule_flags_clear,
                    max_ticks=eval_max_ticks_opt,
                )
                teacher_baseline_wr = float(t_ev_res["win_rate"])
                if t_eval_model is not teacher_agent:
                    del t_eval_model
            else:
                meta_wr = teacher_ckpt_meta.get("eval_wr")
                if isinstance(meta_wr, (int, float)) and math.isfinite(float(meta_wr)):
                    teacher_baseline_wr = float(meta_wr)
            save_config["teacher_baseline_wr_resolved"] = (
                round(float(teacher_baseline_wr), 4) if teacher_baseline_wr is not None else None
            )

        sem_banner = (
            f"sem={args.semantic_coef:.2f}(hg={sem_h_grad_scale_f:.2f}) "
            if aligner is not None
            else ""
        )
        part_banner = (
            f"partition=({n_scripted}scr/{n_snap}snap/{n_dual}dual) overlap={overlap_rollout} "
            if pfsp_partitioned
            else f"overlap={overlap_rollout} "
        )
        init_from_banner = f"init_from={init_from_arg} " if init_from_arg else ""
        teacher_banner = (
            f"teacher={teacher_ckpt_arg}(kl={teacher_kl_coef:.3f},lat={teacher_latent_coef:.3f},"
            f"h={teacher_kl_horizon_frac:.2f},gate={teacher_adv_gate},"
            f"base_wr={f'{teacher_baseline_wr:.3f}' if teacher_baseline_wr is not None else 'n/a'}) "
            if teacher_agent is not None
            else ""
        )
        bc_banner = (
            bc_warmstart_steps
            if bc_warmstart_steps > 0
            else ("resumed" if resumed_from_bc else ("init_from_bc" if init_from_bc else 0))
        )
        print(
            f"[TactiSwarm] run={args.run_name} device={device} sim={sim_backend} params={agent.count_parameters():,} "
            f"n_envs={n_envs} team_size={team_size} squads={n_squads} streams={n_streams} opponent={args.opponent} "
            f"{part_banner}jepa={args.use_jepa}(every={jepa_every}) {sem_banner}vq_radio={use_vq_radio_active} "
            f"voice_film={use_voice_film_active} nav_obs={use_nav_obs_active} "
            f"dir_move_head={use_dir_move_head_active} unit_bearing={use_unit_bearing_enc_active} "
            f"stance_mask={use_stance_mask_static} critic=v{critic.critic_version}(vn={critic.use_value_norm}) "
            f"amp={use_amp} compile={use_compile}({compile_mode}) async_eval={use_async_eval} omp={target_omp} "
            f"mutator_mix={args.mutator_mix} "
            f"combat_w={combat_weight_init:.2f}->{args.combat_weight_final:.2f} "
            f"{init_from_banner}{teacher_banner}bc={bc_banner} "
            f"updates={total_updates} steps/update={steps_per_update:,}"
        )

        t_start = time.perf_counter()
        # SPS counts only the steps this process ran: a --resume run starts at the checkpoint's step.
        step_at_start = global_step
        total_eval_s = 0.0
        phase_timer = PhaseTimer(str(getattr(args, "phase_timing", "off")), device)
        phase_timing_path = run_dir / "phase_timing.jsonl"
        last_completed_eval_update = 0
        last_submitted_eval_update = 0
        best_eval_wr = -1.0
        best_eval_score = -1e9
        latest_eval_wr: float | None = None
        eval_wr_window: deque[float] = deque(maxlen=3)
        best_warmup_state: dict[str, torch.Tensor] | None = None
        best_warmup_eval_wr = -1.0
        last_summary: dict[str, Any] = {}
        # Steps at which latest.pt / best.pt were written this run; None means the file
        # (if any) pre-exists this run, so its header must be read from disk when needed.
        latest_saved_step: int | None = None
        best_saved_step: int | None = None
        team_offsets = np.arange(team_size, dtype=np.int64)[None, :]

        def _slice_learner_obs_into_pinned(cur_obs: BatchObs) -> None:
            if all_dual_sp:
                np.copyto(pin_self_np, cur_obs.self_obs[:, :n_active].reshape(n_streams, SELF_OBS_DIM))
                np.copyto(pin_ray_np, cur_obs.ray_obs[:, :n_active].reshape(n_streams, NUM_RAYS, RAY_FEAT_DIM))
                np.copyto(pin_tok_np, cur_obs.tokens[:, :n_active].reshape(n_streams, MAX_TOKENS, TOKEN_DIM))
                np.copyto(pin_tmask_np, cur_obs.token_mask[:, :n_active].reshape(n_streams, MAX_TOKENS))
            else:
                if n_scr_b > 0:
                    c = st_scr_b1 - st_scr_b0
                    np.copyto(pin_self_np[st_scr_b0:st_scr_b1], cur_obs.self_obs[sl_scr_b, :team_size].reshape(c, SELF_OBS_DIM))
                    np.copyto(pin_ray_np[st_scr_b0:st_scr_b1], cur_obs.ray_obs[sl_scr_b, :team_size].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    np.copyto(pin_tok_np[st_scr_b0:st_scr_b1], cur_obs.tokens[sl_scr_b, :team_size].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    np.copyto(pin_tmask_np[st_scr_b0:st_scr_b1], cur_obs.token_mask[sl_scr_b, :team_size].reshape(c, MAX_TOKENS))
                if n_scr_r > 0:
                    c = st_scr_r1 - st_scr_r0
                    np.copyto(pin_self_np[st_scr_r0:st_scr_r1], cur_obs.self_obs[sl_scr_r, team_size:n_active].reshape(c, SELF_OBS_DIM))
                    np.copyto(pin_ray_np[st_scr_r0:st_scr_r1], cur_obs.ray_obs[sl_scr_r, team_size:n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    np.copyto(pin_tok_np[st_scr_r0:st_scr_r1], cur_obs.tokens[sl_scr_r, team_size:n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    np.copyto(pin_tmask_np[st_scr_r0:st_scr_r1], cur_obs.token_mask[sl_scr_r, team_size:n_active].reshape(c, MAX_TOKENS))
                if n_snap_b > 0:
                    c = st_snap_b1 - st_snap_b0
                    np.copyto(pin_self_np[st_snap_b0:st_snap_b1], cur_obs.self_obs[sl_snap_b, :team_size].reshape(c, SELF_OBS_DIM))
                    np.copyto(pin_ray_np[st_snap_b0:st_snap_b1], cur_obs.ray_obs[sl_snap_b, :team_size].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    np.copyto(pin_tok_np[st_snap_b0:st_snap_b1], cur_obs.tokens[sl_snap_b, :team_size].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    np.copyto(pin_tmask_np[st_snap_b0:st_snap_b1], cur_obs.token_mask[sl_snap_b, :team_size].reshape(c, MAX_TOKENS))
                if n_snap_r > 0:
                    c = st_snap_r1 - st_snap_r0
                    np.copyto(pin_self_np[st_snap_r0:st_snap_r1], cur_obs.self_obs[sl_snap_r, team_size:n_active].reshape(c, SELF_OBS_DIM))
                    np.copyto(pin_ray_np[st_snap_r0:st_snap_r1], cur_obs.ray_obs[sl_snap_r, team_size:n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    np.copyto(pin_tok_np[st_snap_r0:st_snap_r1], cur_obs.tokens[sl_snap_r, team_size:n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    np.copyto(pin_tmask_np[st_snap_r0:st_snap_r1], cur_obs.token_mask[sl_snap_r, team_size:n_active].reshape(c, MAX_TOKENS))
                if n_dual > 0:
                    c = st_dual1 - st_dual0
                    np.copyto(pin_self_np[st_dual0:st_dual1], cur_obs.self_obs[sl_dual, :n_active].reshape(c, SELF_OBS_DIM))
                    np.copyto(pin_ray_np[st_dual0:st_dual1], cur_obs.ray_obs[sl_dual, :n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    np.copyto(pin_tok_np[st_dual0:st_dual1], cur_obs.tokens[sl_dual, :n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    np.copyto(pin_tmask_np[st_dual0:st_dual1], cur_obs.token_mask[sl_dual, :n_active].reshape(c, MAX_TOKENS))
            np.copyto(pin_rc_env_np, cur_obs.rule_card)
            np.copyto(pin_gs_env_np, cur_obs.global_state)
            if collect_nav_obs and pin_nav_np is not None and cur_obs.nav_obs is not None:
                if all_dual_sp:
                    np.copyto(pin_nav_np, cur_obs.nav_obs[:, :n_active].reshape(n_streams, NAV_OBS_DIM))
                else:
                    if n_scr_b > 0:
                        np.copyto(pin_nav_np[st_scr_b0:st_scr_b1], cur_obs.nav_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, NAV_OBS_DIM))
                    if n_scr_r > 0:
                        np.copyto(pin_nav_np[st_scr_r0:st_scr_r1], cur_obs.nav_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, NAV_OBS_DIM))
                    if n_snap_b > 0:
                        np.copyto(pin_nav_np[st_snap_b0:st_snap_b1], cur_obs.nav_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, NAV_OBS_DIM))
                    if n_snap_r > 0:
                        np.copyto(pin_nav_np[st_snap_r0:st_snap_r1], cur_obs.nav_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, NAV_OBS_DIM))
                    if n_dual > 0:
                        np.copyto(pin_nav_np[st_dual0:st_dual1], cur_obs.nav_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, NAV_OBS_DIM))
            if use_audio_stem_active and pin_audio_np is not None and cur_obs.audio_obs is not None:
                if all_dual_sp:
                    np.copyto(pin_audio_np, cur_obs.audio_obs[:, :n_active].reshape(n_streams, AUDIO_EARS, AUDIO_DIM))
                else:
                    if n_scr_b > 0:
                        np.copyto(pin_audio_np[st_scr_b0:st_scr_b1], cur_obs.audio_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, AUDIO_EARS, AUDIO_DIM))
                    if n_scr_r > 0:
                        np.copyto(pin_audio_np[st_scr_r0:st_scr_r1], cur_obs.audio_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, AUDIO_EARS, AUDIO_DIM))
                    if n_snap_b > 0:
                        np.copyto(pin_audio_np[st_snap_b0:st_snap_b1], cur_obs.audio_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, AUDIO_EARS, AUDIO_DIM))
                    if n_snap_r > 0:
                        np.copyto(pin_audio_np[st_snap_r0:st_snap_r1], cur_obs.audio_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, AUDIO_EARS, AUDIO_DIM))
                    if n_dual > 0:
                        np.copyto(pin_audio_np[st_dual0:st_dual1], cur_obs.audio_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, AUDIO_EARS, AUDIO_DIM))
            if use_pixel_stem_active and pin_vis_np is not None and cur_obs.vis_obs is not None:
                if all_dual_sp:
                    np.copyto(pin_vis_np, cur_obs.vis_obs[:, :n_active].reshape(n_streams, VIS_H, VIS_W, VIS_C))
                else:
                    if n_scr_b > 0:
                        np.copyto(pin_vis_np[st_scr_b0:st_scr_b1], cur_obs.vis_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, VIS_H, VIS_W, VIS_C))
                    if n_scr_r > 0:
                        np.copyto(pin_vis_np[st_scr_r0:st_scr_r1], cur_obs.vis_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, VIS_H, VIS_W, VIS_C))
                    if n_snap_b > 0:
                        np.copyto(pin_vis_np[st_snap_b0:st_snap_b1], cur_obs.vis_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, VIS_H, VIS_W, VIS_C))
                    if n_snap_r > 0:
                        np.copyto(pin_vis_np[st_snap_r0:st_snap_r1], cur_obs.vis_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, VIS_H, VIS_W, VIS_C))
                    if n_dual > 0:
                        np.copyto(pin_vis_np[st_dual0:st_dual1], cur_obs.vis_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, VIS_H, VIS_W, VIS_C))
            if use_slam_obs_active and pin_slam_np is not None and cur_obs.slam_obs is not None:
                def _f32_to_u8_slam(arr: np.ndarray, n_rows: int) -> np.ndarray:
                    return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8).reshape(
                        n_rows, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                    )
                if all_dual_sp:
                    np.copyto(pin_slam_np, _f32_to_u8_slam(cur_obs.slam_obs[:, :n_active], n_streams))
                else:
                    if n_scr_b > 0:
                        np.copyto(pin_slam_np[st_scr_b0:st_scr_b1], _f32_to_u8_slam(cur_obs.slam_obs[sl_scr_b, :team_size], st_scr_b1 - st_scr_b0))
                    if n_scr_r > 0:
                        np.copyto(pin_slam_np[st_scr_r0:st_scr_r1], _f32_to_u8_slam(cur_obs.slam_obs[sl_scr_r, team_size:n_active], st_scr_r1 - st_scr_r0))
                    if n_snap_b > 0:
                        np.copyto(pin_slam_np[st_snap_b0:st_snap_b1], _f32_to_u8_slam(cur_obs.slam_obs[sl_snap_b, :team_size], st_snap_b1 - st_snap_b0))
                    if n_snap_r > 0:
                        np.copyto(pin_slam_np[st_snap_r0:st_snap_r1], _f32_to_u8_slam(cur_obs.slam_obs[sl_snap_r, team_size:n_active], st_snap_r1 - st_snap_r0))
                    if n_dual > 0:
                        np.copyto(pin_slam_np[st_dual0:st_dual1], _f32_to_u8_slam(cur_obs.slam_obs[sl_dual, :n_active], st_dual1 - st_dual0))
            if drop_stream_idx.size > 0:
                sub_tk = pin_tok_np[drop_stream_idx]
                ally_m = sub_tk[..., 0] > 0.5
                if ally_m.any():
                    sub_tm = pin_tmask_np[drop_stream_idx]
                    sub_tm[ally_m] = 0
                    pin_tmask_np[drop_stream_idx] = sub_tm
                    sub_tk[ally_m] = 0.0
                    pin_tok_np[drop_stream_idx] = sub_tk

        def _slice_learner_self_into_pinned(self_obs_np: np.ndarray) -> None:
            if all_dual_sp:
                np.copyto(pin_self_np, self_obs_np[:, :n_active].reshape(n_streams, SELF_OBS_DIM))
            else:
                if n_scr_b > 0:
                    np.copyto(pin_self_np[st_scr_b0:st_scr_b1], self_obs_np[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, SELF_OBS_DIM))
                if n_scr_r > 0:
                    np.copyto(pin_self_np[st_scr_r0:st_scr_r1], self_obs_np[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, SELF_OBS_DIM))
                if n_snap_b > 0:
                    np.copyto(pin_self_np[st_snap_b0:st_snap_b1], self_obs_np[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, SELF_OBS_DIM))
                if n_snap_r > 0:
                    np.copyto(pin_self_np[st_snap_r0:st_snap_r1], self_obs_np[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, SELF_OBS_DIM))
                if n_dual > 0:
                    np.copyto(pin_self_np[st_dual0:st_dual1], self_obs_np[sl_dual, :n_active].reshape(st_dual1 - st_dual0, SELF_OBS_DIM))

        def _slice_learner_geo_into_pinned(geo_np: np.ndarray) -> None:
            assert pin_geo_np is not None
            if all_dual_sp:
                np.copyto(pin_geo_np, geo_np[:, :n_active].reshape(n_streams))
            else:
                if n_scr_b > 0:
                    np.copyto(pin_geo_np[st_scr_b0:st_scr_b1], geo_np[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0))
                if n_scr_r > 0:
                    np.copyto(pin_geo_np[st_scr_r0:st_scr_r1], geo_np[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0))
                if n_snap_b > 0:
                    np.copyto(pin_geo_np[st_snap_b0:st_snap_b1], geo_np[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0))
                if n_snap_r > 0:
                    np.copyto(pin_geo_np[st_snap_r0:st_snap_r1], geo_np[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0))
                if n_dual > 0:
                    np.copyto(pin_geo_np[st_dual0:st_dual1], geo_np[sl_dual, :n_active].reshape(st_dual1 - st_dual0))

        def _slice_learner_geo_ab_into_pinned(da_np: np.ndarray, db_np: np.ndarray) -> None:
            assert pin_geo_ab_np is not None
            for ch, g_np in enumerate((da_np, db_np)):
                if all_dual_sp:
                    np.copyto(pin_geo_ab_np[:, ch], g_np[:, :n_active].reshape(n_streams))
                else:
                    if n_scr_b > 0:
                        np.copyto(pin_geo_ab_np[st_scr_b0:st_scr_b1, ch], g_np[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0))
                    if n_scr_r > 0:
                        np.copyto(pin_geo_ab_np[st_scr_r0:st_scr_r1, ch], g_np[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0))
                    if n_snap_b > 0:
                        np.copyto(pin_geo_ab_np[st_snap_b0:st_snap_b1, ch], g_np[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0))
                    if n_snap_r > 0:
                        np.copyto(pin_geo_ab_np[st_snap_r0:st_snap_r1, ch], g_np[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0))
                    if n_dual > 0:
                        np.copyto(pin_geo_ab_np[st_dual0:st_dual1, ch], g_np[sl_dual, :n_active].reshape(st_dual1 - st_dual0))

        def _slice_learner_rew_into_pinned(rew_np: np.ndarray) -> None:
            if all_dual_sp:
                np.copyto(pin_rew_np, rew_np[:, :n_active].reshape(n_streams, NUM_REW_COMPS))
            else:
                if n_scr_b > 0:
                    np.copyto(pin_rew_np[st_scr_b0:st_scr_b1], rew_np[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, NUM_REW_COMPS))
                if n_scr_r > 0:
                    np.copyto(pin_rew_np[st_scr_r0:st_scr_r1], rew_np[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, NUM_REW_COMPS))
                if n_snap_b > 0:
                    np.copyto(pin_rew_np[st_snap_b0:st_snap_b1], rew_np[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, NUM_REW_COMPS))
                if n_snap_r > 0:
                    np.copyto(pin_rew_np[st_snap_r0:st_snap_r1], rew_np[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, NUM_REW_COMPS))
                if n_dual > 0:
                    np.copyto(pin_rew_np[st_dual0:st_dual1], rew_np[sl_dual, :n_active].reshape(st_dual1 - st_dual0, NUM_REW_COMPS))

        def _scatter_learner_actions() -> None:
            m_np = pin_acts_np[:, 0]
            a_np = pin_acts_np[:, 1]
            s_np = pin_acts_np[:, 2]
            if all_dual_sp:
                move_full[:, :n_active] = m_np.reshape(n_envs, n_active)
                aim_full[:, :n_active] = a_np.reshape(n_envs, n_active)
                act_full[:, :n_active] = s_np.reshape(n_envs, n_active)
                return
            if n_scr_b > 0:
                move_full[sl_scr_b, :team_size] = m_np[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size)
                aim_full[sl_scr_b, :team_size] = a_np[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size)
                act_full[sl_scr_b, :team_size] = s_np[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size)
            if n_scr_r > 0:
                move_full[sl_scr_r, team_size:n_active] = m_np[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size)
                aim_full[sl_scr_r, team_size:n_active] = a_np[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size)
                act_full[sl_scr_r, team_size:n_active] = s_np[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size)
            if n_snap_b > 0:
                move_full[sl_snap_b, :team_size] = m_np[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size)
                aim_full[sl_snap_b, :team_size] = a_np[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size)
                act_full[sl_snap_b, :team_size] = s_np[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size)
            if n_snap_r > 0:
                move_full[sl_snap_r, team_size:n_active] = m_np[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size)
                aim_full[sl_snap_r, team_size:n_active] = a_np[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size)
                act_full[sl_snap_r, team_size:n_active] = s_np[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size)
            if n_dual > 0:
                move_full[sl_dual, :n_active] = m_np[st_dual0:st_dual1].reshape(n_dual, n_active)
                aim_full[sl_dual, :n_active] = a_np[st_dual0:st_dual1].reshape(n_dual, n_active)
                act_full[sl_dual, :n_active] = s_np[st_dual0:st_dual1].reshape(n_dual, n_active)

        def _slice_opp_obs_into_pinned(cur_obs: BatchObs) -> None:
            """Slice opponent obs for ``[opp_env_start, opp_env_end)`` into pinned staging."""
            n_b_opp = n_opp_red * team_size
            if n_b_opp > 0:
                sl_r = slice(opp_env_start, opp_blue_learner_end)
                np.copyto(pin_opp_self_np[:n_b_opp], cur_obs.self_obs[sl_r, team_size:n_active].reshape(n_b_opp, SELF_OBS_DIM))
                np.copyto(pin_opp_ray_np[:n_b_opp], cur_obs.ray_obs[sl_r, team_size:n_active].reshape(n_b_opp, NUM_RAYS, RAY_FEAT_DIM))
                np.copyto(pin_opp_tok_np[:n_b_opp], cur_obs.tokens[sl_r, team_size:n_active].reshape(n_b_opp, MAX_TOKENS, TOKEN_DIM))
                np.copyto(pin_opp_tmask_np[:n_b_opp], cur_obs.token_mask[sl_r, team_size:n_active].reshape(n_b_opp, MAX_TOKENS))
            if n_opp_streams > n_b_opp:
                n_r_opp = n_opp_streams - n_b_opp
                sl_b = slice(opp_blue_learner_end, opp_env_end)
                np.copyto(pin_opp_self_np[n_b_opp:], cur_obs.self_obs[sl_b, :team_size].reshape(n_r_opp, SELF_OBS_DIM))
                np.copyto(pin_opp_ray_np[n_b_opp:], cur_obs.ray_obs[sl_b, :team_size].reshape(n_r_opp, NUM_RAYS, RAY_FEAT_DIM))
                np.copyto(pin_opp_tok_np[n_b_opp:], cur_obs.tokens[sl_b, :team_size].reshape(n_r_opp, MAX_TOKENS, TOKEN_DIM))
                np.copyto(pin_opp_tmask_np[n_b_opp:], cur_obs.token_mask[sl_b, :team_size].reshape(n_r_opp, MAX_TOKENS))
            if use_nav_obs_active and pin_opp_nav_np is not None and cur_obs.nav_obs is not None:
                if n_b_opp > 0:
                    sl_r = slice(opp_env_start, opp_blue_learner_end)
                    np.copyto(pin_opp_nav_np[:n_b_opp], cur_obs.nav_obs[sl_r, team_size:n_active].reshape(n_b_opp, NAV_OBS_DIM))
                if n_opp_streams > n_b_opp:
                    n_r_opp = n_opp_streams - n_b_opp
                    sl_b = slice(opp_blue_learner_end, opp_env_end)
                    np.copyto(pin_opp_nav_np[n_b_opp:], cur_obs.nav_obs[sl_b, :team_size].reshape(n_r_opp, NAV_OBS_DIM))
            if use_slam_obs_active and pin_opp_slam_np is not None and cur_obs.slam_obs is not None:
                if n_b_opp > 0:
                    sl_r = slice(opp_env_start, opp_blue_learner_end)
                    np.copyto(
                        pin_opp_slam_np[:n_b_opp],
                        np.rint(np.clip(cur_obs.slam_obs[sl_r, team_size:n_active], 0.0, 1.0) * 255.0)
                        .astype(np.uint8)
                        .reshape(n_b_opp, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    )
                if n_opp_streams > n_b_opp:
                    n_r_opp = n_opp_streams - n_b_opp
                    sl_b = slice(opp_blue_learner_end, opp_env_end)
                    np.copyto(
                        pin_opp_slam_np[n_b_opp:],
                        np.rint(np.clip(cur_obs.slam_obs[sl_b, :team_size], 0.0, 1.0) * 255.0)
                        .astype(np.uint8)
                        .reshape(n_r_opp, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    )

        def _slice_opp_slam_subset(
            cur_obs: BatchObs,
            e_red_opp: np.ndarray,
            e_blue_opp: np.ndarray,
        ) -> np.ndarray | None:
            if not use_slam_obs_active or cur_obs.slam_obs is None:
                return None
            if e_blue_opp.size == 0:
                return np.ascontiguousarray(
                    cur_obs.slam_obs[e_red_opp, team_size:n_active].reshape(-1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS)
                )
            if e_red_opp.size == 0:
                return np.ascontiguousarray(
                    cur_obs.slam_obs[e_blue_opp, :team_size].reshape(-1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS)
                )
            return np.concatenate(
                [
                    cur_obs.slam_obs[e_red_opp, team_size:n_active].reshape(-1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                    cur_obs.slam_obs[e_blue_opp, :team_size].reshape(-1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                ],
                axis=0,
            )

        def _slice_opp_nav_subset(
            cur_obs: BatchObs,
            e_red_opp: np.ndarray,
            e_blue_opp: np.ndarray,
        ) -> np.ndarray | None:
            if not use_nav_obs_active or cur_obs.nav_obs is None:
                return None
            if e_blue_opp.size == 0:
                return np.ascontiguousarray(cur_obs.nav_obs[e_red_opp, team_size:n_active].reshape(-1, NAV_OBS_DIM))
            if e_red_opp.size == 0:
                return np.ascontiguousarray(cur_obs.nav_obs[e_blue_opp, :team_size].reshape(-1, NAV_OBS_DIM))
            return np.concatenate(
                [
                    cur_obs.nav_obs[e_red_opp, team_size:n_active].reshape(-1, NAV_OBS_DIM),
                    cur_obs.nav_obs[e_blue_opp, :team_size].reshape(-1, NAV_OBS_DIM),
                ],
                axis=0,
            )

        def _slice_opp_obs_subset(
            cur_obs: BatchObs,
            env_indices: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """Slice opponent observations for ascending global ``env_indices`` within ``[opp_env_start, opp_env_end)``."""
            e_red_opp = env_indices[env_indices < opp_blue_learner_end]
            e_blue_opp = env_indices[env_indices >= opp_blue_learner_end]
            if e_blue_opp.size == 0:
                so = cur_obs.self_obs[e_red_opp, team_size:n_active].reshape(-1, SELF_OBS_DIM)
                ro = cur_obs.ray_obs[e_red_opp, team_size:n_active].reshape(-1, NUM_RAYS, RAY_FEAT_DIM)
                tk = cur_obs.tokens[e_red_opp, team_size:n_active].reshape(-1, MAX_TOKENS, TOKEN_DIM)
                tm = cur_obs.token_mask[e_red_opp, team_size:n_active].reshape(-1, MAX_TOKENS)
            elif e_red_opp.size == 0:
                so = cur_obs.self_obs[e_blue_opp, :team_size].reshape(-1, SELF_OBS_DIM)
                ro = cur_obs.ray_obs[e_blue_opp, :team_size].reshape(-1, NUM_RAYS, RAY_FEAT_DIM)
                tk = cur_obs.tokens[e_blue_opp, :team_size].reshape(-1, MAX_TOKENS, TOKEN_DIM)
                tm = cur_obs.token_mask[e_blue_opp, :team_size].reshape(-1, MAX_TOKENS)
            else:
                so = np.concatenate(
                    [
                        cur_obs.self_obs[e_red_opp, team_size:n_active].reshape(-1, SELF_OBS_DIM),
                        cur_obs.self_obs[e_blue_opp, :team_size].reshape(-1, SELF_OBS_DIM),
                    ],
                    axis=0,
                )
                ro = np.concatenate(
                    [
                        cur_obs.ray_obs[e_red_opp, team_size:n_active].reshape(-1, NUM_RAYS, RAY_FEAT_DIM),
                        cur_obs.ray_obs[e_blue_opp, :team_size].reshape(-1, NUM_RAYS, RAY_FEAT_DIM),
                    ],
                    axis=0,
                )
                tk = np.concatenate(
                    [
                        cur_obs.tokens[e_red_opp, team_size:n_active].reshape(-1, MAX_TOKENS, TOKEN_DIM),
                        cur_obs.tokens[e_blue_opp, :team_size].reshape(-1, MAX_TOKENS, TOKEN_DIM),
                    ],
                    axis=0,
                )
                tm = np.concatenate(
                    [
                        cur_obs.token_mask[e_red_opp, team_size:n_active].reshape(-1, MAX_TOKENS),
                        cur_obs.token_mask[e_blue_opp, :team_size].reshape(-1, MAX_TOKENS),
                    ],
                    axis=0,
                )
            rc = np.repeat(cur_obs.rule_card[env_indices], team_size, axis=0)
            return so, ro, tk, tm, rc, e_red_opp, e_blue_opp

        def _run_scripted_bots(cur_obs: BatchObs, posture_out: np.ndarray | None = None) -> None:
            for bot, sl in scripted_red_slices:
                active = env_opp_slot[sl] == SLOT_SCRIPTED
                if not active.any():
                    continue
                if active.all():
                    sub_obs = BatchObs(
                        self_obs=cur_obs.self_obs[sl],
                        ray_obs=cur_obs.ray_obs[sl],
                        tokens=cur_obs.tokens[sl],
                        token_mask=cur_obs.token_mask[sl],
                        rule_card=cur_obs.rule_card[sl],
                        global_state=cur_obs.global_state[sl],
                    )
                    bm, ba, bs = bot.act_batch(sub_obs, team=1, team_size=team_size)
                    move_full[sl, team_size:n_active] = bm
                    aim_full[sl, team_size:n_active] = ba
                    act_full[sl, team_size:n_active] = bs
                    if posture_out is not None:
                        bp = getattr(bot, "last_postures", None)
                        posture_out[sl, team_size:n_active] = bp if bp is not None else 0
                else:
                    active_local = np.flatnonzero(active)
                    active_global = sl.start + active_local
                    sub_obs_active = BatchObs(
                        self_obs=cur_obs.self_obs[active_global],
                        ray_obs=cur_obs.ray_obs[active_global],
                        tokens=cur_obs.tokens[active_global],
                        token_mask=cur_obs.token_mask[active_global],
                        rule_card=cur_obs.rule_card[active_global],
                        global_state=cur_obs.global_state[active_global],
                    )
                    bm, ba, bs = bot.act_batch(
                        sub_obs_active, team=1, team_size=team_size, env_indices=active_local
                    )
                    move_full[active_global, team_size:n_active] = bm
                    aim_full[active_global, team_size:n_active] = ba
                    act_full[active_global, team_size:n_active] = bs
                    if posture_out is not None:
                        bp = getattr(bot, "last_postures", None)
                        posture_out[active_global, team_size:n_active] = bp if bp is not None else 0

            for bot, sl in scripted_blue_slices:
                active = env_opp_slot[sl] == SLOT_SCRIPTED
                if not active.any():
                    continue
                if active.all():
                    sub_obs = BatchObs(
                        self_obs=cur_obs.self_obs[sl],
                        ray_obs=cur_obs.ray_obs[sl],
                        tokens=cur_obs.tokens[sl],
                        token_mask=cur_obs.token_mask[sl],
                        rule_card=cur_obs.rule_card[sl],
                        global_state=cur_obs.global_state[sl],
                    )
                    bm, ba, bs = bot.act_batch(sub_obs, team=0, team_size=team_size)
                    move_full[sl, :team_size] = bm
                    aim_full[sl, :team_size] = ba
                    act_full[sl, :team_size] = bs
                    if posture_out is not None:
                        bp = getattr(bot, "last_postures", None)
                        posture_out[sl, :team_size] = bp if bp is not None else 0
                else:
                    active_local = np.flatnonzero(active)
                    active_global = sl.start + active_local
                    sub_obs_active = BatchObs(
                        self_obs=cur_obs.self_obs[active_global],
                        ray_obs=cur_obs.ray_obs[active_global],
                        tokens=cur_obs.tokens[active_global],
                        token_mask=cur_obs.token_mask[active_global],
                        rule_card=cur_obs.rule_card[active_global],
                        global_state=cur_obs.global_state[active_global],
                    )
                    bm, ba, bs = bot.act_batch(
                        sub_obs_active, team=0, team_size=team_size, env_indices=active_local
                    )
                    move_full[active_global, :team_size] = bm
                    aim_full[active_global, :team_size] = ba
                    act_full[active_global, :team_size] = bs
                    if posture_out is not None:
                        bp = getattr(bot, "last_postures", None)
                        posture_out[active_global, :team_size] = bp if bp is not None else 0

        # ---- GPU-Resident Rollout Helpers (--sim-backend cuda; zero host round-trips for learner & neural opps) ----
        def _slice_learner_obs_gpu(
            cur_obs: BatchObs,
            dst_self: torch.Tensor,
            dst_ray: torch.Tensor,
            dst_tok: torch.Tensor,
            dst_tmask: torch.Tensor,
            dst_rc: torch.Tensor,
            dst_gs: torch.Tensor,
            dst_nav: torch.Tensor | None,
            dst_audio: torch.Tensor | None = None,
            dst_vis: torch.Tensor | None = None,
            dst_slam: torch.Tensor | None = None,
        ) -> None:
            if all_dual_sp:
                dst_self.copy_(cur_obs.self_obs[:, :n_active].reshape(n_streams, SELF_OBS_DIM))
                dst_ray.copy_(cur_obs.ray_obs[:, :n_active].reshape(n_streams, NUM_RAYS, RAY_FEAT_DIM))
                dst_tok.copy_(cur_obs.tokens[:, :n_active].reshape(n_streams, MAX_TOKENS, TOKEN_DIM))
                dst_tmask.copy_(cur_obs.token_mask[:, :n_active].reshape(n_streams, MAX_TOKENS))
            else:
                if n_scr_b > 0:
                    c = st_scr_b1 - st_scr_b0
                    dst_self[st_scr_b0:st_scr_b1].copy_(cur_obs.self_obs[sl_scr_b, :team_size].reshape(c, SELF_OBS_DIM))
                    dst_ray[st_scr_b0:st_scr_b1].copy_(cur_obs.ray_obs[sl_scr_b, :team_size].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    dst_tok[st_scr_b0:st_scr_b1].copy_(cur_obs.tokens[sl_scr_b, :team_size].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    dst_tmask[st_scr_b0:st_scr_b1].copy_(cur_obs.token_mask[sl_scr_b, :team_size].reshape(c, MAX_TOKENS))
                if n_scr_r > 0:
                    c = st_scr_r1 - st_scr_r0
                    dst_self[st_scr_r0:st_scr_r1].copy_(cur_obs.self_obs[sl_scr_r, team_size:n_active].reshape(c, SELF_OBS_DIM))
                    dst_ray[st_scr_r0:st_scr_r1].copy_(cur_obs.ray_obs[sl_scr_r, team_size:n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    dst_tok[st_scr_r0:st_scr_r1].copy_(cur_obs.tokens[sl_scr_r, team_size:n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    dst_tmask[st_scr_r0:st_scr_r1].copy_(cur_obs.token_mask[sl_scr_r, team_size:n_active].reshape(c, MAX_TOKENS))
                if n_snap_b > 0:
                    c = st_snap_b1 - st_snap_b0
                    dst_self[st_snap_b0:st_snap_b1].copy_(cur_obs.self_obs[sl_snap_b, :team_size].reshape(c, SELF_OBS_DIM))
                    dst_ray[st_snap_b0:st_snap_b1].copy_(cur_obs.ray_obs[sl_snap_b, :team_size].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    dst_tok[st_snap_b0:st_snap_b1].copy_(cur_obs.tokens[sl_snap_b, :team_size].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    dst_tmask[st_snap_b0:st_snap_b1].copy_(cur_obs.token_mask[sl_snap_b, :team_size].reshape(c, MAX_TOKENS))
                if n_snap_r > 0:
                    c = st_snap_r1 - st_snap_r0
                    dst_self[st_snap_r0:st_snap_r1].copy_(cur_obs.self_obs[sl_snap_r, team_size:n_active].reshape(c, SELF_OBS_DIM))
                    dst_ray[st_snap_r0:st_snap_r1].copy_(cur_obs.ray_obs[sl_snap_r, team_size:n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    dst_tok[st_snap_r0:st_snap_r1].copy_(cur_obs.tokens[sl_snap_r, team_size:n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    dst_tmask[st_snap_r0:st_snap_r1].copy_(cur_obs.token_mask[sl_snap_r, team_size:n_active].reshape(c, MAX_TOKENS))
                if n_dual > 0:
                    c = st_dual1 - st_dual0
                    dst_self[st_dual0:st_dual1].copy_(cur_obs.self_obs[sl_dual, :n_active].reshape(c, SELF_OBS_DIM))
                    dst_ray[st_dual0:st_dual1].copy_(cur_obs.ray_obs[sl_dual, :n_active].reshape(c, NUM_RAYS, RAY_FEAT_DIM))
                    dst_tok[st_dual0:st_dual1].copy_(cur_obs.tokens[sl_dual, :n_active].reshape(c, MAX_TOKENS, TOKEN_DIM))
                    dst_tmask[st_dual0:st_dual1].copy_(cur_obs.token_mask[sl_dual, :n_active].reshape(c, MAX_TOKENS))
            dst_rc.copy_(cur_obs.rule_card)
            dst_gs.copy_(cur_obs.global_state)
            if collect_nav_obs and dst_nav is not None and cur_obs.nav_obs is not None:
                if all_dual_sp:
                    dst_nav.copy_(cur_obs.nav_obs[:, :n_active].reshape(n_streams, NAV_OBS_DIM))
                else:
                    if n_scr_b > 0:
                        dst_nav[st_scr_b0:st_scr_b1].copy_(cur_obs.nav_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, NAV_OBS_DIM))
                    if n_scr_r > 0:
                        dst_nav[st_scr_r0:st_scr_r1].copy_(cur_obs.nav_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, NAV_OBS_DIM))
                    if n_snap_b > 0:
                        dst_nav[st_snap_b0:st_snap_b1].copy_(cur_obs.nav_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, NAV_OBS_DIM))
                    if n_snap_r > 0:
                        dst_nav[st_snap_r0:st_snap_r1].copy_(cur_obs.nav_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, NAV_OBS_DIM))
                    if n_dual > 0:
                        dst_nav[st_dual0:st_dual1].copy_(cur_obs.nav_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, NAV_OBS_DIM))
            if use_audio_stem_active and dst_audio is not None and cur_obs.audio_obs is not None:
                if all_dual_sp:
                    dst_audio.copy_(cur_obs.audio_obs[:, :n_active].reshape(n_streams, AUDIO_EARS, AUDIO_DIM))
                else:
                    if n_scr_b > 0:
                        dst_audio[st_scr_b0:st_scr_b1].copy_(cur_obs.audio_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, AUDIO_EARS, AUDIO_DIM))
                    if n_scr_r > 0:
                        dst_audio[st_scr_r0:st_scr_r1].copy_(cur_obs.audio_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, AUDIO_EARS, AUDIO_DIM))
                    if n_snap_b > 0:
                        dst_audio[st_snap_b0:st_snap_b1].copy_(cur_obs.audio_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, AUDIO_EARS, AUDIO_DIM))
                    if n_snap_r > 0:
                        dst_audio[st_snap_r0:st_snap_r1].copy_(cur_obs.audio_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, AUDIO_EARS, AUDIO_DIM))
                    if n_dual > 0:
                        dst_audio[st_dual0:st_dual1].copy_(cur_obs.audio_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, AUDIO_EARS, AUDIO_DIM))
            if use_pixel_stem_active and dst_vis is not None and cur_obs.vis_obs is not None:
                if all_dual_sp:
                    dst_vis.copy_(cur_obs.vis_obs[:, :n_active].reshape(n_streams, VIS_H, VIS_W, VIS_C))
                else:
                    if n_scr_b > 0:
                        dst_vis[st_scr_b0:st_scr_b1].copy_(cur_obs.vis_obs[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, VIS_H, VIS_W, VIS_C))
                    if n_scr_r > 0:
                        dst_vis[st_scr_r0:st_scr_r1].copy_(cur_obs.vis_obs[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, VIS_H, VIS_W, VIS_C))
                    if n_snap_b > 0:
                        dst_vis[st_snap_b0:st_snap_b1].copy_(cur_obs.vis_obs[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, VIS_H, VIS_W, VIS_C))
                    if n_snap_r > 0:
                        dst_vis[st_snap_r0:st_snap_r1].copy_(cur_obs.vis_obs[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, VIS_H, VIS_W, VIS_C))
                    if n_dual > 0:
                        dst_vis[st_dual0:st_dual1].copy_(cur_obs.vis_obs[sl_dual, :n_active].reshape(st_dual1 - st_dual0, VIS_H, VIS_W, VIS_C))
            if use_slam_obs_active and dst_slam is not None and cur_obs.slam_obs is not None:
                def _f32_to_u8_slam_gpu(t_in: torch.Tensor, n_rows: int) -> torch.Tensor:
                    return (t_in.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).reshape(
                        n_rows, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                    )
                if all_dual_sp:
                    dst_slam.copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[:, :n_active], n_streams))
                else:
                    if n_scr_b > 0:
                        dst_slam[st_scr_b0:st_scr_b1].copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[sl_scr_b, :team_size], st_scr_b1 - st_scr_b0))
                    if n_scr_r > 0:
                        dst_slam[st_scr_r0:st_scr_r1].copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[sl_scr_r, team_size:n_active], st_scr_r1 - st_scr_r0))
                    if n_snap_b > 0:
                        dst_slam[st_snap_b0:st_snap_b1].copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[sl_snap_b, :team_size], st_snap_b1 - st_snap_b0))
                    if n_snap_r > 0:
                        dst_slam[st_snap_r0:st_snap_r1].copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[sl_snap_r, team_size:n_active], st_snap_r1 - st_snap_r0))
                    if n_dual > 0:
                        dst_slam[st_dual0:st_dual1].copy_(_f32_to_u8_slam_gpu(cur_obs.slam_obs[sl_dual, :n_active], st_dual1 - st_dual0))
            if drop_stream_idx_t is not None and drop_stream_idx_t.numel() > 0:
                sub_tk = dst_tok.index_select(0, drop_stream_idx_t)
                ally_m = sub_tk[..., 0] > 0.5
                sub_tk = sub_tk.masked_fill(ally_m.unsqueeze(-1), 0.0)
                dst_tok.index_copy_(0, drop_stream_idx_t, sub_tk)
                sub_tm = dst_tmask.index_select(0, drop_stream_idx_t).masked_fill(ally_m, 0)
                dst_tmask.index_copy_(0, drop_stream_idx_t, sub_tm)

        def _slice_learner_self_gpu(self_obs_gpu: torch.Tensor, dst_self: torch.Tensor) -> None:
            if all_dual_sp:
                dst_self.copy_(self_obs_gpu[:, :n_active].reshape(n_streams, SELF_OBS_DIM))
            else:
                if n_scr_b > 0:
                    dst_self[st_scr_b0:st_scr_b1].copy_(self_obs_gpu[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, SELF_OBS_DIM))
                if n_scr_r > 0:
                    dst_self[st_scr_r0:st_scr_r1].copy_(self_obs_gpu[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, SELF_OBS_DIM))
                if n_snap_b > 0:
                    dst_self[st_snap_b0:st_snap_b1].copy_(self_obs_gpu[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, SELF_OBS_DIM))
                if n_snap_r > 0:
                    dst_self[st_snap_r0:st_snap_r1].copy_(self_obs_gpu[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, SELF_OBS_DIM))
                if n_dual > 0:
                    dst_self[st_dual0:st_dual1].copy_(self_obs_gpu[sl_dual, :n_active].reshape(st_dual1 - st_dual0, SELF_OBS_DIM))

        def _slice_learner_geo_gpu(geo_gpu: torch.Tensor, dst_geo: torch.Tensor) -> None:
            if all_dual_sp:
                dst_geo.copy_(geo_gpu[:, :n_active].reshape(n_streams))
            else:
                if n_scr_b > 0:
                    dst_geo[st_scr_b0:st_scr_b1].copy_(geo_gpu[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0))
                if n_scr_r > 0:
                    dst_geo[st_scr_r0:st_scr_r1].copy_(geo_gpu[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0))
                if n_snap_b > 0:
                    dst_geo[st_snap_b0:st_snap_b1].copy_(geo_gpu[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0))
                if n_snap_r > 0:
                    dst_geo[st_snap_r0:st_snap_r1].copy_(geo_gpu[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0))
                if n_dual > 0:
                    dst_geo[st_dual0:st_dual1].copy_(geo_gpu[sl_dual, :n_active].reshape(st_dual1 - st_dual0))

        def _slice_learner_geo_ab_gpu(
            da_gpu: torch.Tensor, db_gpu: torch.Tensor, dst_geo_ab: torch.Tensor
        ) -> None:
            _slice_learner_geo_gpu(da_gpu, dst_geo_ab[:, 0])
            _slice_learner_geo_gpu(db_gpu, dst_geo_ab[:, 1])

        def _gather_retake_state_entries(
            src_state: AgentState,
            entries: list[tuple[int, str, np.ndarray]],
            out: dict[int, dict[str, np.ndarray]],
        ) -> None:
            if not entries:
                return
            all_idx = np.concatenate([s for _, _, s in entries], axis=0)
            idx_t = torch.from_numpy(all_idx).to(device=src_state.h_phys.device, dtype=torch.long)
            hp_np = src_state.h_phys.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
            hs_np = src_state.h_social.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
            ph_np = src_state.prev_h.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
            pa_np = src_state.prev_act.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
            hprev_np = src_state.has_prev.index_select(0, idx_t).detach().to(torch.bool).cpu().numpy()
            hm_np = (
                src_state.h_macro.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
                if src_state.h_macro is not None
                else None
            )
            mopt_np = (
                src_state.macro_option.index_select(0, idx_t).detach().to(torch.long).cpu().numpy()
                if src_state.macro_option is not None
                else None
            )
            mtmr_np = (
                src_state.macro_timer.index_select(0, idx_t).detach().to(torch.long).cpu().numpy()
                if src_state.macro_timer is not None
                else None
            )
            marm_np = (
                src_state.macro_prev_armed.index_select(0, idx_t).detach().to(torch.long).cpu().numpy()
                if src_state.macro_prev_armed is not None
                else None
            )
            malv_np = (
                src_state.macro_prev_alive.index_select(0, idx_t).detach().to(torch.long).cpu().numpy()
                if src_state.macro_prev_alive is not None
                else None
            )
            hsm_np = (
                src_state.h_spatial_mem.index_select(0, idx_t).detach().to(torch.float32).cpu().numpy()
                if src_state.h_spatial_mem is not None
                else None
            )
            for k, (e, pfx, _s) in enumerate(entries):
                lo = k * team_size
                hi = lo + team_size
                snap_d = out.setdefault(e, {})
                snap_d[pfx + "h_phys"] = np.ascontiguousarray(hp_np[lo:hi])
                snap_d[pfx + "h_social"] = np.ascontiguousarray(hs_np[lo:hi])
                snap_d[pfx + "prev_h"] = np.ascontiguousarray(ph_np[lo:hi])
                snap_d[pfx + "prev_act"] = np.ascontiguousarray(pa_np[lo:hi])
                snap_d[pfx + "has_prev"] = np.ascontiguousarray(hprev_np[lo:hi])
                if hm_np is not None:
                    snap_d[pfx + "h_macro"] = np.ascontiguousarray(hm_np[lo:hi])
                if mopt_np is not None:
                    snap_d[pfx + "macro_option"] = np.ascontiguousarray(mopt_np[lo:hi])
                if mtmr_np is not None:
                    snap_d[pfx + "macro_timer"] = np.ascontiguousarray(mtmr_np[lo:hi])
                if marm_np is not None:
                    snap_d[pfx + "macro_prev_armed"] = np.ascontiguousarray(marm_np[lo:hi])
                if malv_np is not None:
                    snap_d[pfx + "macro_prev_alive"] = np.ascontiguousarray(malv_np[lo:hi])
                if hsm_np is not None:
                    snap_d[pfx + "h_spatial_mem"] = np.ascontiguousarray(hsm_np[lo:hi])

        def _extract_retake_hidden_snapshots(
            elig_idxs: np.ndarray,
            cur_learner_state: AgentState,
            cur_opp_state: AgentState | None,
        ) -> dict[int, dict[str, np.ndarray]]:
            l_entries: list[tuple[int, str, np.ndarray]] = []
            o_entries: list[tuple[int, str, np.ndarray]] = []
            for e_np in elig_idxs:
                e = int(e_np)
                b_streams = slot_to_stream[e, :team_size]
                if int(b_streams[0]) >= 0:
                    l_entries.append((e, "b_", b_streams))
                r_streams = slot_to_stream[e, team_size:n_active]
                if int(r_streams[0]) >= 0:
                    l_entries.append((e, "r_", r_streams))
                if (
                    cur_opp_state is not None
                    and opp_env_start <= e < opp_env_end
                    and int(env_opp_slot[e]) != SLOT_SCRIPTED
                ):
                    opp_pfx = "r_" if e < opp_blue_learner_end else "b_"
                    loc = e - opp_env_start
                    o_streams = np.arange(loc * team_size, (loc + 1) * team_size, dtype=np.int64)
                    o_entries.append((e, opp_pfx, o_streams))
            out: dict[int, dict[str, np.ndarray]] = {}
            _gather_retake_state_entries(cur_learner_state, l_entries, out)
            if cur_opp_state is not None and o_entries:
                _gather_retake_state_entries(cur_opp_state, o_entries, out)
            return out

        def _apply_retake_state_restore_(
            dst_state: AgentState,
            entries: list[tuple[np.ndarray, str, dict[str, np.ndarray]]],
            *,
            rst_h_phys: torch.Tensor | None = None,
            rst_h_social: torch.Tensor | None = None,
            rst_prev_h: torch.Tensor | None = None,
            rst_has_prev: torch.Tensor | None = None,
            rst_h_macro: torch.Tensor | None = None,
            rst_h_spatial_mem: torch.Tensor | None = None,
        ) -> bool:
            if not entries:
                return False
            exp_hp = (team_size, int(dst_state.h_phys.shape[1]))
            exp_hs = (team_size, int(dst_state.h_social.shape[1]))
            exp_ph = (team_size, int(dst_state.prev_h.shape[1]))
            exp_pa = (team_size, int(dst_state.prev_act.shape[1]))
            exp_hprev = (team_size,)
            valid_entries: list[tuple[np.ndarray, str, dict[str, np.ndarray]]] = []
            for streams, pfx, snap_d in entries:
                hp = snap_d.get(pfx + "h_phys")
                hs = snap_d.get(pfx + "h_social")
                ph = snap_d.get(pfx + "prev_h")
                pa = snap_d.get(pfx + "prev_act")
                hprev = snap_d.get(pfx + "has_prev")
                if (
                    hp is None
                    or hs is None
                    or ph is None
                    or pa is None
                    or hprev is None
                    or hp.shape != exp_hp
                    or hs.shape != exp_hs
                    or ph.shape != exp_ph
                    or pa.shape != exp_pa
                    or hprev.shape != exp_hprev
                ):
                    continue
                valid_entries.append((streams, pfx, snap_d))
            if not valid_entries:
                return False
            dev = dst_state.h_phys.device
            all_streams = np.concatenate([s for s, _, _ in valid_entries], axis=0)
            idx_t = torch.from_numpy(all_streams).to(device=dev, dtype=torch.long)
            hp_t = torch.from_numpy(
                np.concatenate([d[p + "h_phys"] for _, p, d in valid_entries], axis=0)
            ).to(device=dev, dtype=dst_state.h_phys.dtype)
            hs_t = torch.from_numpy(
                np.concatenate([d[p + "h_social"] for _, p, d in valid_entries], axis=0)
            ).to(device=dev, dtype=dst_state.h_social.dtype)
            ph_t = torch.from_numpy(
                np.concatenate([d[p + "prev_h"] for _, p, d in valid_entries], axis=0)
            ).to(device=dev, dtype=dst_state.prev_h.dtype)
            hprev_t = torch.from_numpy(
                np.concatenate([d[p + "has_prev"] for _, p, d in valid_entries], axis=0)
            ).to(device=dev, dtype=torch.bool)
            pa_t = (
                torch.from_numpy(
                    np.concatenate([d[p + "prev_act"] for _, p, d in valid_entries], axis=0)
                ).to(device=dev, dtype=dst_state.prev_act.dtype)
                * hprev_t.to(dst_state.prev_act.dtype).unsqueeze(-1)
            )
            dst_state.h_phys.index_copy_(0, idx_t, hp_t)
            dst_state.h_social.index_copy_(0, idx_t, hs_t)
            dst_state.prev_h.index_copy_(0, idx_t, ph_t)
            dst_state.prev_act.index_copy_(0, idx_t, pa_t)
            dst_state.has_prev.index_copy_(0, idx_t, hprev_t)
            if rst_h_phys is not None and rst_h_social is not None and rst_prev_h is not None and rst_has_prev is not None:
                rst_h_phys.index_copy_(0, idx_t, hp_t.to(torch.float32))
                rst_h_social.index_copy_(0, idx_t, hs_t.to(torch.float32))
                rst_prev_h.index_copy_(0, idx_t, ph_t.to(torch.float32))
                rst_has_prev.index_copy_(0, idx_t, hprev_t)
            for attr_name, carry_buf in (
                ("h_macro", rst_h_macro),
                ("macro_option", None),
                ("macro_timer", None),
                ("macro_prev_armed", None),
                ("macro_prev_alive", None),
                ("h_spatial_mem", rst_h_spatial_mem),
            ):
                dst_f = getattr(dst_state, attr_name, None)
                if dst_f is None:
                    continue
                exp_shape = (team_size, *tuple(int(x) for x in dst_f.shape[1:]))
                sub_streams: list[np.ndarray] = []
                sub_arrs: list[np.ndarray] = []
                for streams, pfx, snap_d in valid_entries:
                    arr = snap_d.get(pfx + attr_name)
                    if arr is not None and arr.shape == exp_shape:
                        sub_streams.append(streams)
                        sub_arrs.append(arr)
                if sub_streams:
                    sub_idx_t = torch.from_numpy(np.concatenate(sub_streams, axis=0)).to(
                        device=dev, dtype=torch.long
                    )
                    sub_val_t = torch.from_numpy(np.concatenate(sub_arrs, axis=0)).to(
                        device=dev, dtype=dst_f.dtype
                    )
                    dst_f.index_copy_(0, sub_idx_t, sub_val_t)
                    if carry_buf is not None:
                        carry_buf.index_copy_(0, sub_idx_t, sub_val_t.to(carry_buf.dtype))
            return True

        def _slice_learner_rew_gpu(rew_gpu: torch.Tensor, dst_rew: torch.Tensor) -> None:
            if all_dual_sp:
                dst_rew.copy_(rew_gpu[:, :n_active].reshape(n_streams, NUM_REW_COMPS))
            else:
                if n_scr_b > 0:
                    dst_rew[st_scr_b0:st_scr_b1].copy_(rew_gpu[sl_scr_b, :team_size].reshape(st_scr_b1 - st_scr_b0, NUM_REW_COMPS))
                if n_scr_r > 0:
                    dst_rew[st_scr_r0:st_scr_r1].copy_(rew_gpu[sl_scr_r, team_size:n_active].reshape(st_scr_r1 - st_scr_r0, NUM_REW_COMPS))
                if n_snap_b > 0:
                    dst_rew[st_snap_b0:st_snap_b1].copy_(rew_gpu[sl_snap_b, :team_size].reshape(st_snap_b1 - st_snap_b0, NUM_REW_COMPS))
                if n_snap_r > 0:
                    dst_rew[st_snap_r0:st_snap_r1].copy_(rew_gpu[sl_snap_r, team_size:n_active].reshape(st_snap_r1 - st_snap_r0, NUM_REW_COMPS))
                if n_dual > 0:
                    dst_rew[st_dual0:st_dual1].copy_(rew_gpu[sl_dual, :n_active].reshape(st_dual1 - st_dual0, NUM_REW_COMPS))

        def _scatter_learner_actions_gpu(acts_u8_t: torch.Tensor) -> None:
            assert move_full_gpu is not None and aim_full_gpu is not None and act_full_gpu is not None
            m_t = acts_u8_t[:, 0]
            a_t = acts_u8_t[:, 1]
            s_t = acts_u8_t[:, 2]
            if all_dual_sp:
                move_full_gpu[:, :n_active].copy_(m_t.reshape(n_envs, n_active))
                aim_full_gpu[:, :n_active].copy_(a_t.reshape(n_envs, n_active))
                act_full_gpu[:, :n_active].copy_(s_t.reshape(n_envs, n_active))
                return
            if n_scr_b > 0:
                move_full_gpu[sl_scr_b, :team_size].copy_(m_t[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size))
                aim_full_gpu[sl_scr_b, :team_size].copy_(a_t[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size))
                act_full_gpu[sl_scr_b, :team_size].copy_(s_t[st_scr_b0:st_scr_b1].reshape(n_scr_b, team_size))
            if n_scr_r > 0:
                move_full_gpu[sl_scr_r, team_size:n_active].copy_(m_t[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size))
                aim_full_gpu[sl_scr_r, team_size:n_active].copy_(a_t[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size))
                act_full_gpu[sl_scr_r, team_size:n_active].copy_(s_t[st_scr_r0:st_scr_r1].reshape(n_scr_r, team_size))
            if n_snap_b > 0:
                move_full_gpu[sl_snap_b, :team_size].copy_(m_t[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size))
                aim_full_gpu[sl_snap_b, :team_size].copy_(a_t[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size))
                act_full_gpu[sl_snap_b, :team_size].copy_(s_t[st_snap_b0:st_snap_b1].reshape(n_snap_b, team_size))
            if n_snap_r > 0:
                move_full_gpu[sl_snap_r, team_size:n_active].copy_(m_t[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size))
                aim_full_gpu[sl_snap_r, team_size:n_active].copy_(a_t[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size))
                act_full_gpu[sl_snap_r, team_size:n_active].copy_(s_t[st_snap_r0:st_snap_r1].reshape(n_snap_r, team_size))
            if n_dual > 0:
                move_full_gpu[sl_dual, :n_active].copy_(m_t[st_dual0:st_dual1].reshape(n_dual, n_active))
                aim_full_gpu[sl_dual, :n_active].copy_(a_t[st_dual0:st_dual1].reshape(n_dual, n_active))
                act_full_gpu[sl_dual, :n_active].copy_(s_t[st_dual0:st_dual1].reshape(n_dual, n_active))

        def _slice_opp_obs_gpu(cur_obs: BatchObs) -> None:
            n_b_opp = n_opp_red * team_size
            if n_b_opp > 0:
                sl_r = slice(opp_env_start, opp_blue_learner_end)
                gpu_opp_self[:n_b_opp].copy_(cur_obs.self_obs[sl_r, team_size:n_active].reshape(n_b_opp, SELF_OBS_DIM))
                gpu_opp_ray[:n_b_opp].copy_(cur_obs.ray_obs[sl_r, team_size:n_active].reshape(n_b_opp, NUM_RAYS, RAY_FEAT_DIM))
                gpu_opp_tok[:n_b_opp].copy_(cur_obs.tokens[sl_r, team_size:n_active].reshape(n_b_opp, MAX_TOKENS, TOKEN_DIM))
                gpu_opp_tmask[:n_b_opp].copy_(cur_obs.token_mask[sl_r, team_size:n_active].reshape(n_b_opp, MAX_TOKENS))
            if n_opp_streams > n_b_opp:
                n_r_opp = n_opp_streams - n_b_opp
                sl_b = slice(opp_blue_learner_end, opp_env_end)
                gpu_opp_self[n_b_opp:].copy_(cur_obs.self_obs[sl_b, :team_size].reshape(n_r_opp, SELF_OBS_DIM))
                gpu_opp_ray[n_b_opp:].copy_(cur_obs.ray_obs[sl_b, :team_size].reshape(n_r_opp, NUM_RAYS, RAY_FEAT_DIM))
                gpu_opp_tok[n_b_opp:].copy_(cur_obs.tokens[sl_b, :team_size].reshape(n_r_opp, MAX_TOKENS, TOKEN_DIM))
                gpu_opp_tmask[n_b_opp:].copy_(cur_obs.token_mask[sl_b, :team_size].reshape(n_r_opp, MAX_TOKENS))
            if use_nav_obs_active and gpu_opp_nav is not None and cur_obs.nav_obs is not None:
                if n_b_opp > 0:
                    sl_r = slice(opp_env_start, opp_blue_learner_end)
                    gpu_opp_nav[:n_b_opp].copy_(cur_obs.nav_obs[sl_r, team_size:n_active].reshape(n_b_opp, NAV_OBS_DIM))
                if n_opp_streams > n_b_opp:
                    n_r_opp = n_opp_streams - n_b_opp
                    sl_b = slice(opp_blue_learner_end, opp_env_end)
                    gpu_opp_nav[n_b_opp:].copy_(cur_obs.nav_obs[sl_b, :team_size].reshape(n_r_opp, NAV_OBS_DIM))
            if use_slam_obs_active and gpu_opp_slam is not None and cur_obs.slam_obs is not None:
                if n_b_opp > 0:
                    sl_r = slice(opp_env_start, opp_blue_learner_end)
                    gpu_opp_slam[:n_b_opp].copy_(
                        (cur_obs.slam_obs[sl_r, team_size:n_active].clamp(0.0, 1.0) * 255.0)
                        .round()
                        .to(torch.uint8)
                        .reshape(n_b_opp, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS)
                    )
                if n_opp_streams > n_b_opp:
                    n_r_opp = n_opp_streams - n_b_opp
                    sl_b = slice(opp_blue_learner_end, opp_env_end)
                    gpu_opp_slam[n_b_opp:].copy_(
                        (cur_obs.slam_obs[sl_b, :team_size].clamp(0.0, 1.0) * 255.0)
                        .round()
                        .to(torch.uint8)
                        .reshape(n_r_opp, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS)
                    )

        def _scatter_opp_actions_gpu(o_acts_t: torch.Tensor, slot_mask_np: np.ndarray, slot_mask_gpu: torch.Tensor) -> None:
            assert move_full_gpu is not None and aim_full_gpu is not None and act_full_gpu is not None
            sl_opp_red = slice(opp_env_start, opp_blue_learner_end)
            sl_opp_blue = slice(opp_blue_learner_end, opp_env_end)
            if n_opp_red > 0:
                red_m = slot_mask_np[:n_opp_red]
                if red_m.all():
                    move_full_gpu[sl_opp_red, team_size:n_active].copy_(o_acts_t[:n_opp_red, :, 0])
                    aim_full_gpu[sl_opp_red, team_size:n_active].copy_(o_acts_t[:n_opp_red, :, 1])
                    act_full_gpu[sl_opp_red, team_size:n_active].copy_(o_acts_t[:n_opp_red, :, 2])
                elif red_m.any():
                    rm_t = slot_mask_gpu[:n_opp_red].unsqueeze(1)
                    move_full_gpu[sl_opp_red, team_size:n_active].copy_(
                        torch.where(rm_t, o_acts_t[:n_opp_red, :, 0], move_full_gpu[sl_opp_red, team_size:n_active])
                    )
                    aim_full_gpu[sl_opp_red, team_size:n_active].copy_(
                        torch.where(rm_t, o_acts_t[:n_opp_red, :, 1], aim_full_gpu[sl_opp_red, team_size:n_active])
                    )
                    act_full_gpu[sl_opp_red, team_size:n_active].copy_(
                        torch.where(rm_t, o_acts_t[:n_opp_red, :, 2], act_full_gpu[sl_opp_red, team_size:n_active])
                    )
            if n_opp_blue > 0:
                blue_m = slot_mask_np[n_opp_red:]
                if blue_m.all():
                    move_full_gpu[sl_opp_blue, :team_size].copy_(o_acts_t[n_opp_red:, :, 0])
                    aim_full_gpu[sl_opp_blue, :team_size].copy_(o_acts_t[n_opp_red:, :, 1])
                    act_full_gpu[sl_opp_blue, :team_size].copy_(o_acts_t[n_opp_red:, :, 2])
                elif blue_m.any():
                    bm_t = slot_mask_gpu[n_opp_red:].unsqueeze(1)
                    move_full_gpu[sl_opp_blue, :team_size].copy_(
                        torch.where(bm_t, o_acts_t[n_opp_red:, :, 0], move_full_gpu[sl_opp_blue, :team_size])
                    )
                    aim_full_gpu[sl_opp_blue, :team_size].copy_(
                        torch.where(bm_t, o_acts_t[n_opp_red:, :, 1], aim_full_gpu[sl_opp_blue, :team_size])
                    )
                    act_full_gpu[sl_opp_blue, :team_size].copy_(
                        torch.where(bm_t, o_acts_t[n_opp_red:, :, 2], act_full_gpu[sl_opp_blue, :team_size])
                    )

        def _launch_scripted_d2h_gpu(cur_obs: BatchObs) -> list[tuple[Any, slice, int, np.ndarray | None]]:
            """Pack active scripted opponent-team obs contiguously on GPU and queue async DMA on secondary stream."""
            assert (
                scr_stream is not None
                and gpu_scr_self is not None
                and gpu_scr_ray is not None
                and gpu_scr_tok is not None
                and gpu_scr_tmask is not None
                and pin_scr_self is not None
                and pin_scr_ray is not None
                and pin_scr_tok is not None
                and pin_scr_tmask is not None
            )
            active_jobs: list[tuple[Any, slice, int, np.ndarray | None]] = []
            red_active_blocks: list[slice] = []
            blue_active_blocks: list[slice] = []
            hi_env = 0
            for bot, sl in scripted_red_slices:
                active = env_opp_slot[sl] == SLOT_SCRIPTED
                if not active.any():
                    continue
                active_local = None if active.all() else np.flatnonzero(active)
                active_jobs.append((bot, sl, 1, active_local))
                if sl.stop > hi_env:
                    hi_env = sl.stop
                if red_active_blocks and red_active_blocks[-1].stop == sl.start:
                    red_active_blocks[-1] = slice(red_active_blocks[-1].start, sl.stop)
                else:
                    red_active_blocks.append(sl)
            for bot, sl in scripted_blue_slices:
                active = env_opp_slot[sl] == SLOT_SCRIPTED
                if not active.any():
                    continue
                active_local = None if active.all() else np.flatnonzero(active)
                active_jobs.append((bot, sl, 0, active_local))
                if sl.stop > hi_env:
                    hi_env = sl.stop
                if blue_active_blocks and blue_active_blocks[-1].stop == sl.start:
                    blue_active_blocks[-1] = slice(blue_active_blocks[-1].start, sl.stop)
                else:
                    blue_active_blocks.append(sl)
            if not active_jobs:
                return active_jobs

            main_stream = torch.cuda.current_stream(device)
            scr_stream.wait_stream(main_stream)
            with torch.cuda.stream(scr_stream):
                # 1. Pack opponent-team slices contiguously in VRAM (fast GPU-to-GPU copy).
                for bsl in red_active_blocks:
                    gpu_scr_self[bsl].copy_(cur_obs.self_obs[bsl, team_size:n_active])
                    gpu_scr_ray[bsl].copy_(cur_obs.ray_obs[bsl, team_size:n_active])
                    gpu_scr_tok[bsl].copy_(cur_obs.tokens[bsl, team_size:n_active])
                    gpu_scr_tmask[bsl].copy_(cur_obs.token_mask[bsl, team_size:n_active])
                for bsl in blue_active_blocks:
                    gpu_scr_self[bsl].copy_(cur_obs.self_obs[bsl, :team_size])
                    gpu_scr_ray[bsl].copy_(cur_obs.ray_obs[bsl, :team_size])
                    gpu_scr_tok[bsl].copy_(cur_obs.tokens[bsl, :team_size])
                    gpu_scr_tmask[bsl].copy_(cur_obs.token_mask[bsl, :team_size])
                # 2. Single contiguous DMA per tensor for [0:hi_env] (overlaps with main_stream forwards!).
                pin_scr_self[:hi_env].copy_(gpu_scr_self[:hi_env], non_blocking=True)
                pin_scr_ray[:hi_env].copy_(gpu_scr_ray[:hi_env], non_blocking=True)
                pin_scr_tok[:hi_env].copy_(gpu_scr_tok[:hi_env], non_blocking=True)
                pin_scr_tmask[:hi_env].copy_(gpu_scr_tmask[:hi_env], non_blocking=True)
            return active_jobs

        def _exec_scripted_job(job: tuple[Any, slice, int, np.ndarray | None]) -> None:
            assert (
                pin_scr_self_np is not None
                and pin_scr_ray_np is not None
                and pin_scr_tok_np is not None
                and pin_scr_tmask_np is not None
                and pin_scr_move_np is not None
                and pin_scr_aim_np is not None
                and pin_scr_act_np is not None
                and dummy_scr_rc is not None
                and dummy_scr_gs is not None
            )
            bot, sl, team, active_local = job
            if active_local is None:
                sub_obs = BatchObs(
                    self_obs=pin_scr_self_np[sl],
                    ray_obs=pin_scr_ray_np[sl],
                    tokens=pin_scr_tok_np[sl],
                    token_mask=pin_scr_tmask_np[sl],
                    rule_card=dummy_scr_rc[sl],
                    global_state=dummy_scr_gs[sl],
                )
                bm, ba, bs = bot.act_batch(sub_obs, team=team, team_size=team_size)
                pin_scr_move_np[sl] = bm
                pin_scr_aim_np[sl] = ba
                pin_scr_act_np[sl] = bs
                if pin_scr_posture_np is not None:
                    bp = getattr(bot, "last_postures", None)
                    pin_scr_posture_np[sl] = bp if bp is not None else 0
            else:
                active_global = sl.start + active_local
                sub_obs = BatchObs(
                    self_obs=pin_scr_self_np[active_global],
                    ray_obs=pin_scr_ray_np[active_global],
                    tokens=pin_scr_tok_np[active_global],
                    token_mask=pin_scr_tmask_np[active_global],
                    rule_card=dummy_scr_rc[active_global],
                    global_state=dummy_scr_gs[active_global],
                )
                bm, ba, bs = bot.act_batch(sub_obs, team=team, team_size=team_size, env_indices=active_local)
                pin_scr_move_np[active_global] = bm
                pin_scr_aim_np[active_global] = ba
                pin_scr_act_np[active_global] = bs
                if pin_scr_posture_np is not None:
                    bp = getattr(bot, "last_postures", None)
                    pin_scr_posture_np[active_global] = bp if bp is not None else 0

        def _finish_scripted_bots_gpu(active_jobs: list[tuple[Any, slice, int, np.ndarray | None]]) -> None:
            """Wait only for scripted D2H stream, execute CPU bots serially (zero GIL contention), and scatter H2D."""
            if not active_jobs:
                return
            assert (
                scr_stream is not None
                and move_full_gpu is not None
                and aim_full_gpu is not None
                and act_full_gpu is not None
                and pin_scr_move is not None
                and pin_scr_aim is not None
                and pin_scr_act is not None
                and gpu_scr_move is not None
                and gpu_scr_aim is not None
                and gpu_scr_act is not None
            )
            scr_stream.synchronize()
            hi_env = 0
            for job in active_jobs:
                _exec_scripted_job(job)
                if job[1].stop > hi_env:
                    hi_env = job[1].stop

            # Single contiguous H2D DMA for [0:hi_env] on main_stream, then GPU-to-GPU scatter into full action tensors.
            gpu_scr_move[:hi_env].copy_(pin_scr_move[:hi_env], non_blocking=True)
            gpu_scr_aim[:hi_env].copy_(pin_scr_aim[:hi_env], non_blocking=True)
            gpu_scr_act[:hi_env].copy_(pin_scr_act[:hi_env], non_blocking=True)
            has_scr_post = (
                posture_full_gpu is not None
                and pin_scr_posture is not None
                and gpu_scr_posture is not None
            )
            if has_scr_post:
                assert gpu_scr_posture is not None and pin_scr_posture is not None
                gpu_scr_posture[:hi_env].copy_(pin_scr_posture[:hi_env], non_blocking=True)
            for _bot, sl, team, active_local in active_jobs:
                col_sl = slice(team_size, n_active) if team == 1 else slice(0, team_size)
                if active_local is None:
                    move_full_gpu[sl, col_sl].copy_(gpu_scr_move[sl])
                    aim_full_gpu[sl, col_sl].copy_(gpu_scr_aim[sl])
                    act_full_gpu[sl, col_sl].copy_(gpu_scr_act[sl])
                    if has_scr_post:
                        assert posture_full_gpu is not None and gpu_scr_posture is not None
                        posture_full_gpu[sl, col_sl].copy_(gpu_scr_posture[sl])
                else:
                    idx_t = torch.from_numpy(sl.start + active_local).to(device=device, dtype=torch.long)
                    move_full_gpu[idx_t, col_sl] = gpu_scr_move.index_select(0, idx_t)
                    aim_full_gpu[idx_t, col_sl] = gpu_scr_aim.index_select(0, idx_t)
                    act_full_gpu[idx_t, col_sl] = gpu_scr_act.index_select(0, idx_t)
                    if has_scr_post:
                        assert posture_full_gpu is not None and gpu_scr_posture is not None
                        posture_full_gpu[idx_t, col_sl] = gpu_scr_posture.index_select(0, idx_t)

        last_dormant_frac_core: float | None = None  # carried forward between --dormant-eval-every updates
        for update in range(1, total_updates + 1):
            phase_timer.mark("upd_setup")
            # Do not burn schedule progress during value-only critic warmup updates.
            pg_scale = 0.0 if update <= warmup_u else 1.0
            critic_only_warmup = bool(freeze_agent_warmup and pg_scale == 0.0)
            if (not use_jepa_static) or critic_only_warmup:
                run_jepa_this_update = False
            elif jepa_every <= 1:
                run_jepa_this_update = True
            elif update > warmup_u:
                run_jepa_this_update = ((update - warmup_u - 1) % jepa_every) == 0
            else:
                run_jepa_this_update = ((update - 1) % jepa_every) == 0
            frac = 0.0 if update <= warmup_u else min(1.0, (update - warmup_u - 1) / max(1, schedule_pg_updates - 1))
            cur_lr = cosine_anneal(frac, float(args.lr), lr_final)
            magnet_w = magnet_schedule(frac, args.magnet_coef, magnet_warmup_frac)
            in_bc_actor_warmup = bool(
                warmstart_active
                and pg_scale > 0.0
                and bc_actor_lr_warmup > 0
                and (update - warmup_u) <= bc_actor_lr_warmup
            )
            in_resume_upgrade_warmup = bool(
                arch_upgraded_on_resume
                and not warmstart_active
                and pg_scale > 0.0
                and (update - warmup_u) <= 10
            )
            kl_cooldown_factor = 1.0
            if kl_adaptive_lr and magnet_w > 0.0 and magnet_warmup_frac < 1.0:
                cd_prog = min(1.0, max(0.0, (frac - magnet_warmup_frac) / max(1e-6, 1.0 - magnet_warmup_frac)))
                kl_cooldown_factor = cosine_anneal(cd_prog, 1.0, kl_cooldown_min)
            if critic_only_warmup:
                agent_lr = 0.0
            elif in_resume_upgrade_warmup:
                upg_lr_scale = 0.1 + 0.9 * ((update - warmup_u - 1) / 9.0)
                base_resume_lr = (
                    max(kl_lr_min, adaptive_agent_lr * kl_cooldown_factor)
                    if kl_adaptive_lr
                    else cur_lr
                )
                agent_lr = base_resume_lr * upg_lr_scale
            elif in_bc_actor_warmup:
                actor_lr_scale = 0.2 + 0.8 * ((update - warmup_u) / bc_actor_lr_warmup)
                agent_lr = bc_actor_lr_cap * cur_lr * actor_lr_scale
                if kl_adaptive_lr:
                    adaptive_agent_lr = min(max(bc_actor_lr_cap * cur_lr, kl_lr_min), kl_lr_max)
            elif kl_adaptive_lr and pg_scale > 0.0:
                agent_lr = max(kl_lr_min, adaptive_agent_lr * kl_cooldown_factor)
            elif warmstart_active:
                agent_lr = bc_actor_lr_cap * cur_lr
            else:
                agent_lr = cur_lr
            critic_lr = max(cur_lr, agent_lr) if (kl_adaptive_lr and pg_scale > 0.0) else cur_lr
            optimizer.param_groups[0]["lr"] = agent_lr
            optimizer.param_groups[1]["lr"] = critic_lr
            if idx_opt_arn_actor >= 0:
                optimizer.param_groups[idx_opt_arn_actor]["lr"] = min(1e-3, armed_nav_lr_mult * agent_lr)
            if idx_opt_arn_critic >= 0:
                optimizer.param_groups[idx_opt_arn_critic]["lr"] = min(1e-3, armed_nav_lr_mult * critic_lr)
            if idx_opt_hlg >= 0:
                optimizer.param_groups[idx_opt_hlg]["lr"] = min(1e-3, value_hlgauss_lr_mult * critic_lr)
            if has_aux_opt_group and idx_opt_aux >= 0:
                if critic_only_warmup:
                    aux_lr = 0.0
                elif kl_adaptive_lr:
                    aux_lr = cur_lr
                else:
                    aux_lr = agent_lr
                optimizer.param_groups[idx_opt_aux]["lr"] = aux_lr
            phys_lr_val: float | None = None
            if idx_opt_phys >= 0 and phys_lr_floor_resolved is not None:
                if critic_only_warmup:
                    phys_lr_val = 0.0
                elif in_bc_actor_warmup or in_resume_upgrade_warmup:
                    phys_lr_val = agent_lr
                elif kl_adaptive_lr:
                    phys_lr_val = min(cur_lr, max(agent_lr, phys_lr_floor_resolved * cur_lr))
                else:
                    phys_lr_val = agent_lr
                optimizer.param_groups[idx_opt_phys]["lr"] = phys_lr_val
            r4_lr_val: float | None = None
            if idx_opt_r4 >= 0:
                if critic_only_warmup:
                    r4_lr_val = 0.0
                elif in_resume_upgrade_warmup:
                    upg_r4_scale = 0.1 + 0.9 * ((update - warmup_u - 1) / 9.0)
                    r4_lr_val = cur_lr * upg_r4_scale
                elif kl_adaptive_lr:
                    r4_lr_val = cur_lr
                else:
                    r4_lr_val = max(agent_lr, cur_lr if in_bc_actor_warmup else agent_lr)
                optimizer.param_groups[idx_opt_r4]["lr"] = r4_lr_val
            if idx_opt_pyr_to_actor >= 0:
                # KL-braked via agent_lr (zero during critic_only_warmup, ramped on upgrade warmup).
                optimizer.param_groups[idx_opt_pyr_to_actor]["lr"] = min(1e-3, pyr_to_actor_lr_mult * agent_lr)
            if idx_opt_cf_to_macro >= 0:
                # Unbraked SMDP residual adapter (zero during critic_only_warmup, ramped on upgrade warmup).
                cf_tm_base_lr = r4_lr_val if r4_lr_val is not None else (0.0 if critic_only_warmup else cur_lr)
                optimizer.param_groups[idx_opt_cf_to_macro]["lr"] = min(1e-3, cf_to_macro_lr_mult * cf_tm_base_lr)
            dir_head_lr_val: float | None = None
            if idx_opt_dir_head >= 0:
                if critic_only_warmup:
                    dir_head_lr_val = 0.0
                else:
                    dir_head_lr_val = min(2e-3, dir_move_lr_mult * cur_lr)
                optimizer.param_groups[idx_opt_dir_head]["lr"] = dir_head_lr_val
            fine_aim_lr_val: float | None = None
            if idx_opt_fine_aim >= 0:
                if critic_only_warmup:
                    fine_aim_lr_val = 0.0
                elif in_resume_upgrade_warmup:
                    upg_fa_scale = 0.1 + 0.9 * ((update - warmup_u - 1) / 9.0)
                    fine_aim_lr_val = min(1e-3, fine_aim_lr_mult * cur_lr) * upg_fa_scale
                else:
                    fine_aim_lr_val = min(1e-3, fine_aim_lr_mult * cur_lr)
                optimizer.param_groups[idx_opt_fine_aim]["lr"] = fine_aim_lr_val
            callout_bc_coef_cur = (
                0.0
                if (not use_callout_bc_static or callout_bc_decay_frac <= 0.0 or frac >= callout_bc_decay_frac)
                else callout_bc_coef_init * (1.0 - frac / callout_bc_decay_frac)
            )
            if idx_opt_callout >= 0:
                co_cap_cur = 3e-3 if (callout_bc_coef_cur > 0.0) else 1e-3
                optimizer.param_groups[idx_opt_callout]["lr"] = (
                    0.0 if critic_only_warmup else min(co_cap_cur, callout_lr_mult * cur_lr)
                )
            ent_coef = cosine_anneal(frac, ent_coef_init, ent_coef_final)
            util_bc_coef_cur = (
                0.0
                if (not use_util_bc_static or util_bc_schedule_fn is None)
                else util_bc_schedule_fn(frac, util_bc_coef_init, util_bc_decay_frac)
            )
            pg_steps_elapsed = max(0, (update - warmup_u - 1) * steps_per_update)
            kickstart_w = (
                0.0
                if pg_scale <= 0.0
                else kickstart_schedule(pg_steps_elapsed, kickstart_kl_init, kickstart_steps)
            )
            kickstart_still_active = (kickstart_kl_init > 0.0) and (pg_steps_elapsed < kickstart_steps)
            kl_anchor_w = kickstart_w if kickstart_w > 0.0 else magnet_w
            teacher_kl_w = (
                0.0
                if (not has_teacher or pg_scale <= 0.0)
                else teacher_distill_schedule(
                    frac, teacher_kl_coef, teacher_kl_horizon_frac, released=teacher_released
                )
            )
            teacher_lat_w = (
                0.0
                if (not has_teacher or pg_scale <= 0.0)
                else teacher_distill_schedule(
                    frac, teacher_latent_coef, teacher_kl_horizon_frac, released=teacher_released
                )
            )
            teacher_ran_this_update = bool(
                has_teacher and not critic_only_warmup and (teacher_kl_w > 0.0 or teacher_lat_w > 0.0)
            )
            combat_w = (
                float(args.combat_weight)
                if args.combat_weight is not None
                else shaping_schedule(frac, combat_weight_init, args.combat_weight_final, shaping_warmup_frac)
            )
            sem_ramp_u = max(1, int(semantic_warmup_frac * schedule_pg_updates))
            sem_scale = 0.0 if update <= warmup_u else min(1.0, (update - warmup_u) / sem_ramp_u)
            sem_coef_eff = float(args.semantic_coef) * sem_scale
            rew_weights_np = base_rew_weights_np.copy()
            rew_weights_np[REW_COMBAT] = combat_w
            critic_w_np = (np.abs(rew_weights_np) + np.float32(0.1)).astype(np.float32)
            critic_w_np[REW_COMBAT] = np.float32(abs(combat_w) + 0.05)
            critic_comp_weights_t.copy_(torch.from_numpy(critic_w_np))

            scripted_prob = pfsp_scripted_prob(
                frac,
                args.opponent,
                scripted_warmup_frac,
                pfsp_scripted_floor=pfsp_scripted_floor,
                pfsp_ramp_frac=pfsp_ramp_frac,
            )
            cur_retake_prob = retake_curriculum_schedule(
                frac,
                retake_curriculum_prob,
                retake_curriculum_prob_final,
            )
            cur_ally_drop_prob = (
                0.0
                if (not use_vq_radio_active or pg_scale <= 0.0 or radio_ally_dropout_prob <= 0.0)
                else radio_ally_dropout_schedule(
                    frac,
                    radio_ally_dropout_prob,
                    radio_ally_dropout_warmup_frac,
                    delay_frac=radio_ally_dropout_warmup_frac if bc_active else 0.0,
                )
            )
            opp_kind = (
                "self_play"
                if symmetric_self_play
                else (
                    "pfsp_partitioned"
                    if pfsp_partitioned
                    else ("scripted_mix" if scripted_prob >= 0.999 else "pfsp")
                )
            )

            ldcb_active = (
                (ldcb is not None)
                and (pg_scale > 0.0)
                and (((update - warmup_u - 1) % ldcb_every) == 0)
            )
            need_sem_u = (aligner is not None) and (not critic_only_warmup)
            need_events_u = need_sem_u or ldcb_active or need_flash_credit or need_he_credit

            # Episode-atomic drain-before-reload for GPU neural opponent slots (zero mid-episode swaps).
            if has_single_envs and args.opponent == "pfsp":
                if (
                    frac >= scripted_warmup_frac
                    and pg_scale > 0.0
                    and not warmup_snap_seeded
                ):
                    if best_warmup_state is not None:
                        pfsp_pool.add_snapshot(best_warmup_state, global_step, eval_wr=best_warmup_eval_wr)
                    else:
                        pfsp_pool.add_snapshot(agent, global_step, eval_wr=latest_eval_wr)
                    warmup_snap_seeded = True

                if pfsp_partitioned:
                    # Pool B (SLOT_SNAP_0): cooldown-gated, self-renewal-skipping episode-atomic reload.
                    if (
                        n_snap > 0
                        and pg_scale > 0.0
                        and frac >= scripted_warmup_frac
                        and pfsp_pool.snapshots
                    ):
                        snap_slots_view = env_opp_slot[opp_env_sl]
                        if slot_snap_ids[SLOT_SNAP_0] < 0 and not np.any(snap_slots_view == SLOT_SNAP_0):
                            sid, sd = pfsp_pool.sample_snapshot()
                            opp_models[SLOT_SNAP_0].load_state_dict(sd)
                            slot_snap_ids[SLOT_SNAP_0] = sid
                            snap_consec_renews = 0
                            snap_loaded_update = update
                            draining_snap = False
                            pending_snap = None
                        elif (
                            not draining_snap
                            and len(pfsp_pool.snapshots) > 1
                            and (update - snap_loaded_update) >= snap_reload_updates
                        ):
                            cand_sid, cand_sd = pfsp_pool.sample_snapshot()
                            if cand_sid == slot_snap_ids[SLOT_SNAP_0]:
                                if snap_consec_renews < 1:
                                    # Zero-cost self-renewal (at most 1 consecutive): keep current snapshot loaded without draining.
                                    snap_consec_renews += 1
                                    snap_loaded_update = update
                                else:
                                    cand_sid, cand_sd = pfsp_pool.sample_snapshot(
                                        exclude_snap_id=slot_snap_ids[SLOT_SNAP_0]
                                    )
                            if cand_sid != slot_snap_ids[SLOT_SNAP_0]:
                                if not np.any(snap_slots_view == SLOT_SNAP_0):
                                    opp_models[SLOT_SNAP_0].load_state_dict(cand_sd)
                                    slot_snap_ids[SLOT_SNAP_0] = cand_sid
                                    snap_consec_renews = 0
                                    snap_loaded_update = update
                                    draining_snap = False
                                    pending_snap = None
                                else:
                                    pending_snap = (cand_sid, cand_sd)
                                    draining_snap = True
                elif scripted_prob < 1.0:
                    if not latest_synced_once and not np.any(env_opp_slot == SLOT_LATEST_A):
                        opp_models[SLOT_LATEST_A].load_state_dict(agent.state_dict())
                        latest_synced_once = True
                        draining_latest = False
                    elif update % 4 == 0 and not draining_snap:
                        if not np.any(env_opp_slot == SLOT_LATEST_A):
                            opp_models[SLOT_LATEST_A].load_state_dict(agent.state_dict())
                            latest_synced_once = True
                            draining_latest = False
                        else:
                            draining_latest = True

                    if pfsp_pool.snapshots:
                        if slot_snap_ids[SLOT_SNAP_0] < 0 and not np.any(env_opp_slot == SLOT_SNAP_0):
                            sid, sd = pfsp_pool.sample_snapshot()
                            opp_models[SLOT_SNAP_0].load_state_dict(sd)
                            slot_snap_ids[SLOT_SNAP_0] = sid
                            draining_snap = False
                        elif update % 8 == 2 and not draining_latest:
                            if not np.any(env_opp_slot == SLOT_SNAP_0):
                                sid, sd = pfsp_pool.sample_snapshot()
                                opp_models[SLOT_SNAP_0].load_state_dict(sd)
                                slot_snap_ids[SLOT_SNAP_0] = sid
                                draining_snap = False
                            else:
                                draining_snap = True

            # Snapshot recurrent init_state and last-alive critic (h, self, z_social, macro_ctx) on GPU at start of chunk.
            chunk_init_state = _clone_agent_state(learner_state)
            chunk_init_critic_h = last_alive_h.detach().clone()
            chunk_init_critic_self = last_alive_self.detach().clone()
            chunk_init_critic_z_social = last_alive_z_social.detach().clone()
            chunk_init_critic_macro_ctx = (
                last_alive_macro_ctx.detach().clone() if last_alive_macro_ctx is not None else None
            )

            ep_acc = EpisodeAccumulator()
            learner_ep_wins = 0
            learner_ep_total = 0
            scripted_ep_wins = 0
            scripted_ep_total = 0
            selfplay_ep_wins = 0
            selfplay_ep_total = 0
            side_wins = [0, 0]
            side_total = [0, 0]
            learner_fb = 0
            learner_flashes = 0
            learner_enemy_blinds = 0
            learner_he_thrown = 0
            learner_he_enemy_dmg = 0.0
            learner_he_self_dmg = 0.0
            learner_team_rounds = 0
            side_arms = [0, 0]
            side_kills = [0, 0]
            side_deaths = [0, 0]
            dual_sp_episodes = 0
            dual_sp_blue_wins = 0
            dual_sp_arms = 0
            dual_sp_defuses = 0
            retake_ep_total = 0
            retake_ep_wins = 0
            retake_ep_defuses = 0
            ap_crouch_ticks_u = 0
            ap_prone_ticks_u = 0
            ap_alive_ticks_u = 0
            if ap_crouch_gpu is not None and ap_prone_gpu is not None and ap_alive_gpu is not None:
                ap_crouch_gpu.zero_()
                ap_prone_gpu.zero_()
                ap_alive_gpu.zero_()

            agent.eval()
            critic.eval()

            # ---- 1. Rollout Collection (GPU-resident buffers + pinned staging) ----
            if buf_cap is not None:
                buf_cap.fill(-1)
            if need_flash_credit:
                assert (
                    buf_fl_thrown is not None
                    and buf_fl_eb is not None
                    and buf_fl_fb is not None
                    and buf_fl_sb is not None
                )
                buf_fl_thrown.fill(0)
                buf_fl_eb.fill(0)
                buf_fl_fb.fill(0)
                buf_fl_sb.fill(0)
            if he_credit_tracker is not None:
                he_credit_tracker.reset()
            need_shaping = (approach_shaping_w != 0.0) or (aim_shaping_w != 0.0) or (retake_shaping_w != 0.0)
            need_rollout_extras = collect_nav_obs or use_critic_map_active or use_bfs_retake_active
            record_smdp = bool(
                smdp_active
                and gpu_macro_buffer is not None
                and active_smdp_mgr is not None
                and (not critic_only_warmup)
                and pg_scale > 0.0
                and smdp_ppo_coef_active > 0.0
            )
            if gpu_macro_buffer is not None and not record_smdp:
                gpu_macro_buffer.reset()
                if smdp_ep_tick is not None:
                    smdp_ep_tick.zero_()
            eff_macro_shape_coef = (
                (
                    0.0
                    if pg_scale == 0.0
                    else macro_shape_coef
                    * min(1.0, float(max(1, update - warmup_u)) / float(max(1, bc_actor_lr_warmup)))
                )
                if newly_added_macro_manager
                else macro_shape_coef
            )
            if squad_mradio_latch_tick is not None:
                squad_mradio_latch_tick.fill_(-1)
            if retake_preserve_state_active:
                assert (
                    buf_rst_h_phys is not None
                    and buf_rst_h_social is not None
                    and buf_rst_prev_h is not None
                    and buf_rst_has_prev is not None
                )
                buf_rst_h_phys.zero_()
                buf_rst_h_social.zero_()
                buf_rst_prev_h.zero_()
                buf_rst_has_prev.zero_()
                if buf_rst_h_macro is not None:
                    buf_rst_h_macro.zero_()
                if buf_rst_h_spatial_mem is not None:
                    buf_rst_h_spatial_mem.zero_()
            if buf_raw_winner_np is not None:
                buf_raw_winner_np.fill(-2)
            if buf_raw_reason_np is not None:
                buf_raw_reason_np.fill(-1)
            cur_rew_weights_t = torch.from_numpy(rew_weights_np).to(device=device)
            squad_is_red_t = squad_team_t == 1
            zero_done_sq_t = torch.zeros((n_squads,), dtype=torch.bool, device=device)
            sq_slot_arange_t = torch.arange(team_size, device=device, dtype=torch.long).unsqueeze(0).expand(
                n_squads, team_size
            )
            sq_row_arange_t = torch.arange(n_squads, device=device, dtype=torch.long)
            for t in range(t_len):
                phase_timer.mark("roll_obs_prep")
                cuda_scr_jobs: list[tuple[Any, slice, int, np.ndarray | None]] = []
                if use_cuda_sim:
                    if need_rollout_extras:
                        env.compute_rollout_extras(
                            need_nav=collect_nav_obs,
                            out_cmap=buf_cmap_env[t] if (use_critic_map_active and buf_cmap_env is not None) else None,
                            out_geo=geo_scratch_gpu if use_bfs_retake_active else None,
                        )
                    if use_geo_approach_active:
                        assert buf_geo_ab is not None
                        da_u8_g, db_u8_g, _ = env.query_site_bfs()
                        _slice_learner_geo_ab_gpu(da_u8_g, db_u8_g, buf_geo_ab[t])
                    if (
                        need_env_dims_rollout
                        and buf_swm_env_dims_env is not None
                        and cur_swm_env_dims_env is not None
                    ):
                        if env_dims_dirty_rollout:
                            if pin_swm_env_dims_np is not None and pin_swm_env_dims is not None:
                                np.copyto(
                                    pin_swm_env_dims_np,
                                    np.asarray(
                                        [float(map_dims(resolve_map_id(s))[0]) for s in env._specs],
                                        dtype=np.float32,
                                    ),
                                )
                                cur_swm_env_dims_env.copy_(pin_swm_env_dims, non_blocking=False)
                            env_dims_dirty_rollout = False
                        buf_swm_env_dims_env[t].copy_(cur_swm_env_dims_env)
                    if (
                        ((use_spatial_wm_active and run_jepa_this_update) or use_horizon_pyramid_active)
                        and buf_static_tiles_env is not None
                        and cur_static_tiles_env is not None
                    ):
                        if static_tiles_dirty_rollout:
                            env.copy_static_tiles_to(cur_static_tiles_env)
                            static_tiles_dirty_rollout = False
                        buf_static_tiles_env[t].copy_(cur_static_tiles_env)
                    if has_single_envs:
                        cuda_scr_jobs = _launch_scripted_d2h_gpu(obs)
                    _slice_learner_obs_gpu(
                        obs,
                        buf_self[t],
                        buf_ray[t],
                        buf_tok[t],
                        buf_tmask[t],
                        buf_rc_env[t],
                        buf_gs_env[t],
                        buf_nav[t] if (collect_nav_obs and buf_nav is not None) else None,
                        buf_audio[t] if (use_audio_stem_active and buf_audio is not None) else None,
                        buf_vis[t] if (use_pixel_stem_active and buf_vis is not None) else None,
                        buf_slam[t] if (use_slam_obs_active and buf_slam is not None) else None,
                    )
                    if need_sem_u and buf_self_cpu is not None:
                        np.copyto(buf_self_cpu[t], buf_self[t].detach().cpu().numpy())
                    if use_bfs_retake_active:
                        assert buf_geo is not None and geo_scratch_gpu is not None
                        _slice_learner_geo_gpu(geo_scratch_gpu, buf_geo[t])
                else:
                    if use_bot_pool:
                        # Start the scripted bots now; they run in their workers during obs prep and the
                        # learner/opponent launches, and Phase C collects them. Nothing in between writes the
                        # obs fields they read, and env_opp_slot only changes after env.step.
                        if bot_pool is None:
                            bot_pool = ScriptedBotPool(
                                [(b, sl, 1) for b, sl in scripted_red_slices]
                                + [(b, sl, 0) for b, sl in scripted_blue_slices],
                                obs,
                                team_size=team_size,
                                n_active=n_active,
                                act_dtype=move_full.dtype,
                                n_workers=bot_workers_arg,
                            )
                            print(
                                f"[bots] {len(scripted_red_slices) + len(scripted_blue_slices)} scripted bot "
                                f"instances in {bot_pool.n_workers} worker processes"
                            )
                        bot_pool.launch(obs, env_opp_slot == SLOT_SCRIPTED)
                    if need_rollout_extras:
                        env.compute_rollout_extras(
                            need_nav=collect_nav_obs,
                            out_cmap=pin_cmap_env_np if use_critic_map_active else None,
                            out_geo=geo_scratch if use_bfs_retake_active else None,
                        )
                    if use_geo_approach_active:
                        assert buf_geo_ab is not None and pin_geo_ab is not None
                        da_u8_np, db_u8_np, _ = env.query_site_bfs()
                        _slice_learner_geo_ab_into_pinned(da_u8_np, db_u8_np)
                        buf_geo_ab[t].copy_(pin_geo_ab, non_blocking=True)
                    if (
                        need_env_dims_rollout
                        and buf_swm_env_dims_env is not None
                        and cur_swm_env_dims_env is not None
                    ):
                        if env_dims_dirty_rollout:
                            if pin_swm_env_dims_np is not None and pin_swm_env_dims is not None:
                                np.copyto(
                                    pin_swm_env_dims_np,
                                    np.asarray(
                                        [float(map_dims(resolve_map_id(s))[0]) for s in env._specs],
                                        dtype=np.float32,
                                    ),
                                )
                                cur_swm_env_dims_env.copy_(pin_swm_env_dims, non_blocking=False)
                            env_dims_dirty_rollout = False
                        buf_swm_env_dims_env[t].copy_(cur_swm_env_dims_env)
                    if (
                        ((use_spatial_wm_active and run_jepa_this_update) or use_horizon_pyramid_active)
                        and buf_static_tiles_env is not None
                        and cur_static_tiles_env is not None
                        and pin_static_tiles is not None
                        and pin_static_tiles_np is not None
                    ):
                        if static_tiles_dirty_rollout:
                            st_np, _ = env.ensure_static_nav_cache()
                            np.copyto(pin_static_tiles_np, st_np)
                            cur_static_tiles_env.copy_(pin_static_tiles, non_blocking=True)
                            static_tiles_dirty_rollout = False
                        buf_static_tiles_env[t].copy_(cur_static_tiles_env)
                    _slice_learner_obs_into_pinned(obs)
                    if need_sem_u and buf_self_cpu is not None:
                        np.copyto(buf_self_cpu[t], pin_self_np)
                    if use_bfs_retake_active:
                        assert buf_geo is not None and pin_geo is not None and geo_scratch is not None
                        _slice_learner_geo_into_pinned(geo_scratch)
                        buf_geo[t].copy_(pin_geo, non_blocking=True)

                    buf_self[t].copy_(pin_self, non_blocking=True)
                    buf_ray[t].copy_(pin_ray, non_blocking=True)
                    buf_tok[t].copy_(pin_tok, non_blocking=True)
                    buf_tmask[t].copy_(pin_tmask, non_blocking=True)
                    buf_rc_env[t].copy_(pin_rc_env, non_blocking=True)
                    buf_gs_env[t].copy_(pin_gs_env, non_blocking=True)
                    if collect_nav_obs and buf_nav is not None and pin_nav is not None:
                        buf_nav[t].copy_(pin_nav, non_blocking=True)
                    if use_audio_stem_active and buf_audio is not None and pin_audio is not None:
                        buf_audio[t].copy_(pin_audio, non_blocking=True)
                    if use_pixel_stem_active and buf_vis is not None and pin_vis is not None:
                        buf_vis[t].copy_(pin_vis, non_blocking=True)
                    if use_slam_obs_active and buf_slam is not None and pin_slam is not None:
                        buf_slam[t].copy_(pin_slam, non_blocking=True)
                    if use_critic_map_active and buf_cmap_env is not None and pin_cmap_env is not None:
                        buf_cmap_env[t].copy_(pin_cmap_env, non_blocking=True)
                if t3_buf_posture_np is not None and t3_posture_env_np is not None:
                    env.get_agent_posture(out=t3_posture_env_np)  # pre-step, like buf_self[t]
                    t3_buf_posture_np[t] = t3_posture_env_np[stream_to_env_np, stream_agent_slot_np]
                buf_done_prev[t].copy_(last_done_streams_t)
                if retake_preserve_state_active and last_rst_dirty:
                    assert (
                        buf_rst_h_phys is not None
                        and buf_rst_h_social is not None
                        and buf_rst_prev_h is not None
                        and buf_rst_has_prev is not None
                        and last_rst_h_phys is not None
                        and last_rst_h_social is not None
                        and last_rst_prev_h is not None
                        and last_rst_has_prev is not None
                    )
                    buf_rst_h_phys[t].copy_(last_rst_h_phys)
                    buf_rst_h_social[t].copy_(last_rst_h_social)
                    buf_rst_prev_h[t].copy_(last_rst_prev_h)
                    buf_rst_has_prev[t].copy_(last_rst_has_prev)
                    last_rst_h_phys.zero_()
                    last_rst_h_social.zero_()
                    last_rst_prev_h.zero_()
                    last_rst_has_prev.zero_()
                    if buf_rst_h_macro is not None and last_rst_h_macro is not None:
                        buf_rst_h_macro[t].copy_(last_rst_h_macro)
                        last_rst_h_macro.zero_()
                    if buf_rst_h_spatial_mem is not None and last_rst_h_spatial_mem is not None:
                        buf_rst_h_spatial_mem[t].copy_(last_rst_h_spatial_mem)
                        last_rst_h_spatial_mem.zero_()
                    last_rst_dirty = False
                buf_alive[t].copy_(buf_self[t, :, 8] > 0.5)
                if (
                    use_util_bc_static
                    and buf_util_bc_mask is not None
                    and pin_util_bc is not None
                    and pin_util_bc_np is not None
                    and compute_safe_util_bc_mask_fn is not None
                ):
                    if util_bc_coef_cur > 0.0 and not critic_only_warmup:
                        if use_cuda_sim:
                            compute_safe_util_bc_mask_fn(
                                buf_self[t].detach().cpu().numpy(),
                                buf_ray[t].detach().cpu().numpy(),
                                buf_tok[t].detach().cpu().numpy(),
                                buf_tmask[t].detach().cpu().numpy(),
                                flash_safety=util_bc_flash_safety,
                                out=pin_util_bc_np,
                            )
                        else:
                            compute_safe_util_bc_mask_fn(
                                pin_self_np,
                                pin_ray_np,
                                pin_tok_np,
                                pin_tmask_np,
                                flash_safety=util_bc_flash_safety,
                                out=pin_util_bc_np,
                            )
                        buf_util_bc_mask[t].copy_(pin_util_bc, non_blocking=False)
                    else:
                        buf_util_bc_mask[t].zero_()
                if use_callout_head_active and buf_callout_mask is not None and obs.callout_mask is not None:
                    if use_cuda_sim:
                        buf_callout_mask[t].copy_(obs.callout_mask[stream_to_env_t, stream_agent_slot_t].bool())
                    else:
                        buf_callout_mask[t].copy_(
                            torch.from_numpy(obs.callout_mask[stream_to_env_np, stream_agent_slot_np]).to(
                                device=device, dtype=torch.bool, non_blocking=True
                            )
                        )
                buf_prev_act[t].copy_(learner_state.prev_act.detach())
                if buf_h_macro_in is not None and learner_state.h_macro is not None:
                    buf_h_macro_in[t].copy_(learner_state.h_macro.detach().float())
                if buf_radio_range_env is not None:
                    buf_radio_range_env[t].copy_(env_radio_range_t)

                state_before = learner_state
                radio_bus_before = learner_radio_bus
                cur_h_det_t: torch.Tensor | None = None
                cur_macro_opt_sq_t: torch.Tensor | None = None
                cur_macro_trig_t: torch.Tensor | None = None
                cur_macro_sw_t: torch.Tensor | None = None
                cur_macro_lp_t: torch.Tensor | None = None
                cur_macro_feat_t: torch.Tensor | None = None
                cur_cf_in_t: torch.Tensor | None = None

                phase_timer.mark("roll_learner_act")
                with torch.no_grad():
                    if rollout_step_fn is not None:
                        torch.compiler.cudagraph_mark_step_begin()
                        nxt_parity = 1 - state_parity
                        dst_state = state_bufs[nxt_parity]
                        if use_vq_radio_active:
                            assert (
                                learner_radio_bus is not None
                                and bus_bufs is not None
                                and buf_radio_prev_emb is not None
                                and buf_radio_mask is not None
                            )
                            buf_radio_prev_emb[t].copy_(learner_radio_bus.prev_emb.detach())
                        if use_macro_radio_active:
                            assert (
                                learner_macro_radio_bus is not None
                                and mbus_bufs is not None
                                and buf_mradio_prev_emb is not None
                                and buf_mradio_prev_code is not None
                                and buf_mradio_mask is not None
                                and buf_mradio_latch_src is not None
                                and squad_mradio_latch_tick is not None
                            )
                            buf_mradio_prev_emb[t].copy_(learner_macro_radio_bus.latched_emb.detach())
                            buf_mradio_prev_code[t].copy_(learner_macro_radio_bus.latched_code.detach())
                            buf_mradio_latch_src[t].copy_(squad_mradio_latch_tick)
                        step_out = rollout_step_fn(
                            buf_self[t],
                            buf_ray[t],
                            buf_tok[t],
                            buf_tmask[t],
                            buf_rc_env[t],
                            buf_gs_env[t],
                            learner_state.h_phys,
                            learner_state.h_social,
                            learner_state.prev_h,
                            learner_state.prev_act,
                            learner_state.has_prev,
                            last_alive_h,
                            last_alive_self,
                            last_alive_z_social,
                            last_alive_macro_ctx,
                            buf_nav[t] if (use_nav_obs_active and buf_nav is not None) else None,
                            buf_cmap_env[t] if buf_cmap_env is not None else None,
                            buf_slam[t] if (use_slam_obs_active and buf_slam is not None) else None,
                            learner_radio_bus.prev_emb if learner_radio_bus is not None else None,
                            learner_radio_bus.prev_id if learner_radio_bus is not None else None,
                            learner_radio_bus.prev_xy if learner_radio_bus is not None else None,
                            learner_radio_bus.prev_alive if learner_radio_bus is not None else None,
                            learner_radio_bus.prev_team if learner_radio_bus is not None else None,
                            learner_radio_bus.has_prev if learner_radio_bus is not None else None,
                            learner_state.h_macro,
                            learner_state.macro_option,
                            learner_state.macro_timer,
                            learner_state.macro_prev_armed,
                            learner_state.macro_prev_alive,
                            learner_macro_radio_bus.latched_emb if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.latched_code if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.latched_xy if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.latched_alive if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.latched_team if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.timer if learner_macro_radio_bus is not None else None,
                            learner_macro_radio_bus.has_prev if learner_macro_radio_bus is not None else None,
                            learner_state.h_spatial_mem,
                            cur_swm_env_dims_env,
                            buf_callout_mask[t] if (use_callout_head_active and buf_callout_mask is not None) else None,
                        )
                        s_i = 0
                        move_t = step_out[s_i]; s_i += 1
                        aim_t = step_out[s_i]; s_i += 1
                        stance_t = step_out[s_i]; s_i += 1
                        acts_u8_t = step_out[s_i]; s_i += 1
                        logp_t = step_out[s_i]; s_i += 1
                        val_t = step_out[s_i]; s_i += 1
                        cur_h_det_t = step_out[s_i]; s_i += 1
                        new_last_h = step_out[s_i]; s_i += 1
                        new_last_self = step_out[s_i]; s_i += 1
                        new_last_z_social = step_out[s_i]; s_i += 1
                        dst_state.h_phys.copy_(step_out[s_i]); s_i += 1
                        dst_state.h_social.copy_(step_out[s_i]); s_i += 1
                        dst_state.prev_h.copy_(step_out[s_i]); s_i += 1
                        dst_state.prev_act.copy_(step_out[s_i]); s_i += 1
                        dst_state.has_prev.copy_(step_out[s_i]); s_i += 1
                        if use_critic_macro_active and last_alive_macro_ctx is not None:
                            last_alive_macro_ctx.copy_(step_out[s_i]); s_i += 1
                        if use_vq_radio_active:
                            assert bus_bufs is not None and buf_radio_mask is not None
                            buf_radio_mask[t].copy_(step_out[s_i]); s_i += 1
                            dst_bus = bus_bufs[nxt_parity]
                            dst_bus.prev_emb.copy_(step_out[s_i]); s_i += 1
                            dst_bus.prev_id.copy_(step_out[s_i]); s_i += 1
                            dst_bus.prev_xy.copy_(step_out[s_i]); s_i += 1
                            dst_bus.prev_alive.copy_(step_out[s_i]); s_i += 1
                            dst_bus.prev_team.copy_(step_out[s_i]); s_i += 1
                            dst_bus.has_prev.copy_(step_out[s_i]); s_i += 1
                            learner_radio_bus = dst_bus
                        if use_macro_mingru_active:
                            assert dst_state.h_macro is not None
                            dst_state.h_macro.copy_(step_out[s_i]); s_i += 1
                        if use_macro_manager_active:
                            assert (
                                dst_state.macro_option is not None
                                and dst_state.macro_timer is not None
                                and dst_state.macro_prev_armed is not None
                                and dst_state.macro_prev_alive is not None
                            )
                            dst_state.macro_option.copy_(step_out[s_i]); s_i += 1
                            dst_state.macro_timer.copy_(step_out[s_i]); s_i += 1
                            dst_state.macro_prev_armed.copy_(step_out[s_i]); s_i += 1
                            dst_state.macro_prev_alive.copy_(step_out[s_i]); s_i += 1
                            m_opt_all_t = step_out[s_i]; s_i += 1
                            cur_macro_lp_t = step_out[s_i].clone(); s_i += 1
                            cur_macro_trig_t = step_out[s_i].clone(); s_i += 1
                            cur_macro_sw_t = step_out[s_i].clone(); s_i += 1
                            cur_macro_feat_t = step_out[s_i].clone(); s_i += 1
                            if buf_macro_opt is not None:
                                buf_macro_opt[t].copy_(m_opt_all_t)
                            cur_macro_opt_sq_t = m_opt_all_t.view(n_squads, team_size)[:, 0].clone()
                        if use_macro_radio_active:
                            assert mbus_bufs is not None and buf_mradio_mask is not None
                            buf_mradio_mask[t].copy_(step_out[s_i]); s_i += 1
                            should_latch_mr_t = step_out[s_i]; s_i += 1
                            dst_mbus = mbus_bufs[nxt_parity]
                            dst_mbus.latched_emb.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.latched_code.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.latched_xy.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.latched_alive.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.latched_team.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.timer.copy_(step_out[s_i]); s_i += 1
                            dst_mbus.has_prev.copy_(step_out[s_i]); s_i += 1
                            learner_macro_radio_bus = dst_mbus
                            if squad_mradio_latch_tick is not None:
                                squad_mradio_latch_tick = torch.where(
                                    should_latch_mr_t,
                                    torch.full_like(squad_mradio_latch_tick, t),
                                    squad_mradio_latch_tick,
                                )
                        if use_spatial_mem_active:
                            assert dst_state.h_spatial_mem is not None
                            dst_state.h_spatial_mem.copy_(step_out[s_i]); s_i += 1
                        learner_state = dst_state
                        state_parity = nxt_parity
                        last_alive_h.copy_(new_last_h)
                        last_alive_self.copy_(new_last_self)
                        last_alive_z_social.copy_(new_last_z_social)
                        if buf_h_det is not None and cur_h_det_t is not None:
                            buf_h_det[t].copy_(cur_h_det_t)
                        buf_move[t].copy_(move_t)
                        buf_aim[t].copy_(aim_t)
                        buf_stance[t].copy_(stance_t)
                        if use_callout_head_active and buf_callout is not None:
                            callout_t = step_out[s_i]; s_i += 1
                            buf_callout[t].copy_(callout_t)
                            if use_cuda_sim and callout_full_gpu is not None:
                                callout_full_gpu.zero_()
                                callout_full_gpu[stream_to_env_t, stream_agent_slot_t] = callout_t.to(torch.uint8)
                            elif callout_full is not None:
                                callout_full.fill(0)
                                callout_full[stream_to_env_np, stream_agent_slot_np] = (
                                    callout_t.detach().cpu().numpy().astype(np.uint8)
                                )
                            if (
                                use_callout_bc_static
                                and buf_callout_bc_tgt is not None
                                and callout_bc_teacher is not None
                                and callout_bc_coef_cur > 0.0
                                and buf_callout_mask is not None
                            ):
                                cb_so = buf_self[t].detach().cpu().numpy() if use_cuda_sim else pin_self_np
                                cb_tk = buf_tok[t].detach().cpu().numpy() if use_cuda_sim else pin_tok_np
                                cb_tm = buf_tmask[t].detach().cpu().numpy() if use_cuda_sim else pin_tmask_np
                                cb_cm = buf_callout_mask[t].detach().cpu().numpy()
                                cb_st = stance_t.detach().cpu().numpy()
                                cb_tgt = callout_bc_teacher.compute_targets(cb_so, cb_tk, cb_tm, cb_cm, cb_st)
                                buf_callout_bc_tgt[t].copy_(torch.from_numpy(cb_tgt).to(device=device, dtype=torch.int64))
                            elif use_callout_bc_static and buf_callout_bc_tgt is not None:
                                buf_callout_bc_tgt[t].zero_()
                        elif use_cuda_sim and callout_full_gpu is not None:
                            callout_full_gpu.zero_()
                        elif callout_full is not None:
                            callout_full.fill(0)
                        buf_logp[t].copy_(logp_t)
                        buf_val[t].copy_(val_t)
                        val_t_for_smdp = buf_val[t]
                        cur_h_det_for_smdp = (
                            buf_h_det[t] if buf_h_det is not None else cur_h_det_t.clone()
                        )
                        # Copy learner actions immediately before any second cudagraph_mark_step_begin().
                        if use_cuda_sim:
                            _scatter_learner_actions_gpu(acts_u8_t)
                        else:
                            pin_acts.copy_(acts_u8_t, non_blocking=(overlap_rollout and device.type == "cuda"))
                    else:
                        # Eager path (CPU default or --no-compile): calls compute_rollout_radio_mask & agent.act directly.
                        so_t = buf_self[t]
                        ro_t = buf_ray[t]
                        tk_t = buf_tok[t]
                        tm_t = buf_tmask[t]
                        rc_sq = buf_rc_env[t].index_select(0, squad_to_env_t) if has_dual_envs else buf_rc_env[t]
                        gs_sq = buf_gs_env[t].index_select(0, squad_to_env_t) if has_dual_envs else buf_gs_env[t]
                        rc_t = rc_sq.unsqueeze(1).expand(n_squads, team_size, RULE_CARD_DIM).reshape(
                            n_streams, RULE_CARD_DIM
                        )
                        gs_t = gs_sq.unsqueeze(1).expand(n_squads, team_size, GLOBAL_STATE_DIM).reshape(
                            n_streams, GLOBAL_STATE_DIM
                        )

                        radio_prev_emb: torch.Tensor | None = None
                        radio_mask: torch.Tensor | None = None
                        rx_xy: torch.Tensor | None = None
                        rx_alive: torch.Tensor | None = None
                        rx_team: torch.Tensor | None = None
                        if use_vq_radio_active and learner_radio_bus is not None:
                            radio_mask, rx_xy, rx_alive, rx_team = compute_rollout_radio_mask(
                                obs,
                                so_t,
                                stream_team_ids_t,
                                learner_radio_bus,
                                n_envs=n_squads,
                                n_ag=team_size,
                                radio_range=env_radio_range_t,
                                env_indices=((squad_to_env_t if use_cuda_sim else squad_to_env_np) if has_dual_envs else None),
                            )
                            radio_prev_emb = learner_radio_bus.prev_emb
                            assert buf_radio_prev_emb is not None and buf_radio_mask is not None
                            buf_radio_prev_emb[t].copy_(radio_prev_emb.detach())
                            buf_radio_mask[t].copy_(radio_mask)

                        macro_radio_prev_emb: torch.Tensor | None = None
                        macro_radio_prev_code: torch.Tensor | None = None
                        macro_radio_mask: torch.Tensor | None = None
                        mrx_xy: torch.Tensor | None = None
                        mrx_alive: torch.Tensor | None = None
                        mrx_team: torch.Tensor | None = None
                        if use_macro_radio_active and learner_macro_radio_bus is not None:
                            mrx_xy = so_t.view(n_squads, team_size, -1)[..., :2].float() * float(OBS_POS_SCALE)
                            mrx_alive = so_t.view(n_squads, team_size, -1)[..., 8] > 0.5
                            mrx_team = stream_team_ids_t.view(n_squads, team_size)
                            rc_phys_mr = gs_sq[:, 112:128]
                            rr_sq = (
                                env_radio_range_t.index_select(0, squad_to_env_t)
                                if has_dual_envs
                                else env_radio_range_t
                            )
                            macro_radio_mask = MacroRadioChannel.compute_mask(
                                mrx_xy,
                                mrx_alive,
                                mrx_team,
                                learner_macro_radio_bus,
                                rule_card=rc_phys_mr,
                                radio_range=rr_sq,
                            )
                            macro_radio_prev_emb = learner_macro_radio_bus.latched_emb
                            macro_radio_prev_code = learner_macro_radio_bus.latched_code
                            assert (
                                buf_mradio_prev_emb is not None
                                and buf_mradio_prev_code is not None
                                and buf_mradio_mask is not None
                                and buf_mradio_latch_src is not None
                                and squad_mradio_latch_tick is not None
                            )
                            buf_mradio_prev_emb[t].copy_(macro_radio_prev_emb.detach())
                            buf_mradio_prev_code[t].copy_(macro_radio_prev_code.detach())
                            buf_mradio_mask[t].copy_(macro_radio_mask)
                            buf_mradio_latch_src[t].copy_(squad_mradio_latch_tick)

                        slam_f_eager = (
                            buf_slam[t].to(torch.float32) * (1.0 / 255.0)
                            if (use_slam_obs_active and buf_slam is not None)
                            else None
                        )

                        with amp_ctx:
                            out = agent.act(
                                so_t,
                                ro_t,
                                tk_t,
                                tm_t,
                                rc_t,
                                state=learner_state,
                                deterministic=False,
                                return_beliefs=False,
                                radio_prev_emb=radio_prev_emb,
                                radio_mask=radio_mask,
                                nav_obs=buf_nav[t] if (use_nav_obs_active and buf_nav is not None) else None,
                                macro_radio_prev_emb=macro_radio_prev_emb,
                                macro_radio_prev_code=macro_radio_prev_code,
                                macro_radio_mask=macro_radio_mask,
                                team_size=team_size,
                                audio_obs=buf_audio[t] if (use_audio_stem_active and buf_audio is not None) else None,
                                vis_obs=buf_vis[t] if (use_pixel_stem_active and buf_vis is not None) else None,
                                slam_obs=slam_f_eager,
                                callout_mask=buf_callout_mask[t] if (use_callout_head_active and buf_callout_mask is not None) else None,
                                env_dims=(
                                    cur_swm_env_dims_env.index_select(0, stream_to_env_t)
                                    if ((use_slam_obs_active or use_spatial_mem_active) and cur_swm_env_dims_env is not None)
                                    else None
                                ),
                            )
                            if (
                                use_macro_radio_active
                                and learner_macro_radio_bus is not None
                                and "macro_radio_z_q" in out
                                and mrx_xy is not None
                                and mrx_alive is not None
                                and mrx_team is not None
                            ):
                                should_latch_mr = (
                                    (~learner_macro_radio_bus.has_prev.unsqueeze(1))
                                    | (learner_macro_radio_bus.timer >= MACRO_RADIO_INTERVAL)
                                )
                                learner_macro_radio_bus = MacroRadioChannel.advance_state(
                                    learner_macro_radio_bus,
                                    out["macro_radio_z_q"].float().view(n_squads, team_size, -1),
                                    out["macro_radio_code_ids"].view(n_squads, team_size),
                                    mrx_xy,
                                    mrx_alive,
                                    mrx_team,
                                    interval=MACRO_RADIO_INTERVAL,
                                )
                                if squad_mradio_latch_tick is not None:
                                    squad_mradio_latch_tick = torch.where(
                                        should_latch_mr,
                                        torch.full_like(squad_mradio_latch_tick, t),
                                        squad_mradio_latch_tick,
                                    )
                            if use_macro_manager_active:
                                if buf_macro_opt is not None and "macro_option" in out:
                                    buf_macro_opt[t].copy_(out["macro_option"].long())
                                    cur_macro_opt_sq_t = out["macro_option"].long().view(n_squads, team_size)[:, 0]
                                else:
                                    cur_macro_opt_sq_t = torch.zeros((n_squads,), dtype=torch.long, device=device)
                                cur_macro_trig_t = out.get("macro_triggered")
                                cur_macro_sw_t = (
                                    out["macro_switched"].bool()
                                    if "macro_switched" in out
                                    else torch.zeros((n_squads,), dtype=torch.bool, device=device)
                                )
                                cur_macro_lp_t = out.get("macro_log_prob")
                                cur_macro_feat_t = out.get("macro_feat")
                                cur_cf_in_t = out.get("cf_in") if use_macro_cf_active else None
                            if (
                                use_vq_radio_active
                                and learner_radio_bus is not None
                                and "radio_z_q" in out
                                and rx_xy is not None
                                and rx_alive is not None
                                and rx_team is not None
                            ):
                                learner_radio_bus = RadioChannel.advance_state(
                                    learner_radio_bus,
                                    out["radio_z_q"].float().view(n_squads, team_size, -1),
                                    out["radio_code_ids"].view(n_squads, team_size),
                                    rx_xy,
                                    rx_alive,
                                    rx_team,
                                )
                            z_social_t = torch.cat([out["z_team"], out["z_opp"]], dim=-1).float()
                            alive_t = (so_t[:, 8] > 0.5).unsqueeze(-1)
                            cur_h_det_t = out["h_t"].detach().float()
                            if buf_h_det is not None:
                                buf_h_det[t].copy_(cur_h_det_t)
                            last_alive_h = torch.where(alive_t, cur_h_det_t, last_alive_h)
                            last_alive_self = torch.where(alive_t, so_t.float(), last_alive_self)
                            last_alive_z_social = torch.where(alive_t, z_social_t, last_alive_z_social)
                            if use_critic_macro_active and last_alive_macro_ctx is not None:
                                macro_ctx_now = _build_macro_ctx_tensor(
                                    z_macro=out.get("z_macro"),
                                    macro_option=out.get("macro_option"),
                                    use_macro_mingru=use_macro_mingru_active,
                                    macro_dim=agent.macro_dim,
                                    use_macro_manager=use_macro_manager_active,
                                    lead_shape=(n_streams,),
                                    device=device,
                                )
                                last_alive_macro_ctx = torch.where(alive_t, macro_ctx_now, last_alive_macro_ctx)
                            if use_critic_map_active and buf_cmap_env is not None:
                                cm_sq = (
                                    buf_cmap_env[t].index_select(0, squad_to_env_t)
                                    if has_dual_envs
                                    else buf_cmap_env[t]
                                )
                                cm_t = cm_sq.unsqueeze(1).expand(
                                    n_squads, team_size, CRITIC_MAP_DIM
                                ).reshape(n_streams, CRITIC_MAP_DIM)
                            else:
                                cm_t = None
                            val_t = critic(
                                gs_t,
                                last_alive_h,
                                rc_t,
                                self_obs=last_alive_self,
                                alive_now=alive_t.float(),
                                z_social=last_alive_z_social,
                                critic_map_feats=cm_t,
                                macro_ctx=last_alive_macro_ctx if use_critic_macro_active else None,
                                armed_nav_feats=(
                                    armed_relative_nav_features(so_t, buf_nav[t])
                                    if (armed_relative_nav_active and buf_nav is not None)
                                    else None
                                ),
                            ).float()
                        ns = out["state"]
                        learner_state = AgentState(
                            h_phys=ns.h_phys.float(),
                            h_social=ns.h_social.float(),
                            prev_h=ns.prev_h.float(),
                            prev_act=ns.prev_act.float(),
                            has_prev=ns.has_prev,
                            h_macro=ns.h_macro.float() if ns.h_macro is not None else None,
                            macro_option=ns.macro_option,
                            macro_timer=ns.macro_timer,
                            macro_prev_armed=ns.macro_prev_armed,
                            macro_prev_alive=ns.macro_prev_alive,
                            latched_vis_tokens=ns.latched_vis_tokens,
                            latched_vis_valid=ns.latched_vis_valid,
                            vis_tick=ns.vis_tick,
                            h_spatial_mem=ns.h_spatial_mem.float() if ns.h_spatial_mem is not None else None,
                        )
                        move_t = out["move_dir"].long()
                        aim_t = out["aim_delta"].long()
                        stance_t = out["stance_act"].long()
                        buf_move[t].copy_(move_t)
                        buf_aim[t].copy_(aim_t)
                        buf_stance[t].copy_(stance_t)
                        if use_callout_head_active and buf_callout is not None:
                            callout_t = out.get("callout_act")
                            if callout_t is None:
                                callout_t = torch.zeros_like(stance_t)
                            else:
                                callout_t = callout_t.long()
                            buf_callout[t].copy_(callout_t)
                            if use_cuda_sim and callout_full_gpu is not None:
                                callout_full_gpu.zero_()
                                callout_full_gpu[stream_to_env_t, stream_agent_slot_t] = callout_t.to(torch.uint8)
                            elif callout_full is not None:
                                callout_full.fill(0)
                                callout_full[stream_to_env_np, stream_agent_slot_np] = (
                                    callout_t.detach().cpu().numpy().astype(np.uint8)
                                )
                            if (
                                use_callout_bc_static
                                and buf_callout_bc_tgt is not None
                                and callout_bc_teacher is not None
                                and callout_bc_coef_cur > 0.0
                                and buf_callout_mask is not None
                            ):
                                cb_so = buf_self[t].detach().cpu().numpy() if use_cuda_sim else pin_self_np
                                cb_tk = buf_tok[t].detach().cpu().numpy() if use_cuda_sim else pin_tok_np
                                cb_tm = buf_tmask[t].detach().cpu().numpy() if use_cuda_sim else pin_tmask_np
                                cb_cm = buf_callout_mask[t].detach().cpu().numpy()
                                cb_st = stance_t.detach().cpu().numpy()
                                cb_tgt = callout_bc_teacher.compute_targets(cb_so, cb_tk, cb_tm, cb_cm, cb_st)
                                buf_callout_bc_tgt[t].copy_(torch.from_numpy(cb_tgt).to(device=device, dtype=torch.int64))
                            elif use_callout_bc_static and buf_callout_bc_tgt is not None:
                                buf_callout_bc_tgt[t].zero_()
                        elif use_cuda_sim and callout_full_gpu is not None:
                            callout_full_gpu.zero_()
                        elif callout_full is not None:
                            callout_full.fill(0)
                        buf_logp[t].copy_(out["log_prob"].float())
                        buf_val[t].copy_(val_t)
                        val_t_for_smdp = buf_val[t]
                        cur_h_det_for_smdp = cur_h_det_t
                        acts_u8_t = torch.stack([out["sim_move_dir"].long(), aim_t, stance_t], dim=-1).to(torch.uint8)
                        if use_cuda_sim:
                            _scatter_learner_actions_gpu(acts_u8_t)
                        else:
                            pin_acts.copy_(acts_u8_t, non_blocking=(overlap_rollout and device.type == "cuda"))

                    # Sync-free GPU SMDP decision recording with PBRS-unbiased multi-gamma critic baseline!
                    if record_smdp and gpu_macro_buffer is not None and smdp_ep_tick is not None:
                        if (
                            use_macro_manager_active
                            and cur_macro_trig_t is not None
                            and cur_macro_opt_sq_t is not None
                            and cur_macro_feat_t is not None
                            and cur_macro_lp_t is not None
                        ):
                            so_prev_sq = buf_self[t].view(n_squads, team_size, SELF_OBS_DIM)
                            gs_prev_sq = (
                                buf_gs_env[t].index_select(0, squad_to_env_t) if has_dual_envs else buf_gs_env[t]
                            )
                            sa_xy_t = gs_prev_sq[:, 1:3] * float(OBS_POS_SCALE)
                            sb_xy_t = gs_prev_sq[:, 4:6] * float(OBS_POS_SCALE)
                            arm_prev_t = torch.where(
                                gs_prev_sq[:, 8] > 0.5,
                                torch.full((n_squads,), 2, dtype=torch.long, device=device),
                                (gs_prev_sq[:, 7] > 0.5).long(),
                            )
                            alive_prev_sq = so_prev_sq[..., 8] > 0.5
                            phi_prev_sq = compute_option_potential_torch(
                                so_prev_sq[..., 0:2] * float(OBS_POS_SCALE),
                                sa_xy_t,
                                sb_xy_t,
                                cur_macro_opt_sq_t,
                                squad_is_red_t,
                                gs_prev_sq[:, 0],
                                arm_prev_t,
                                alive_prev_sq,
                                zero_done_sq_t,
                            )
                            v_w_sq = (
                                val_t_for_smdp.view(n_squads, team_size, NUM_REW_COMPS)
                                * cur_rew_weights_t.view(1, 1, NUM_REW_COMPS)
                            ).sum(dim=-1)
                            v_task_sq = (
                                v_w_sq
                                + cur_rew_weights_t[REW_SITE_PROG] * float(eff_macro_shape_coef) * phi_prev_sq
                            ).mean(dim=-1)
                            cap_h_det: torch.Tensor | None = None
                            cap_hm_prev: torch.Tensor | None = None
                            if (
                                use_macro_mingru_active
                                and cur_h_det_for_smdp is not None
                                and buf_h_macro_in is not None
                            ):
                                cap_slot = (
                                    torch.where(
                                        alive_prev_sq,
                                        sq_slot_arange_t,
                                        torch.full_like(sq_slot_arange_t, team_size),
                                    )
                                    .argmin(dim=1)
                                    .clamp(0, max(team_size - 1, 0))
                                )
                                cap_h_det = cur_h_det_for_smdp.view(n_squads, team_size, -1)[sq_row_arange_t, cap_slot]
                                cap_hm_prev = buf_h_macro_in[t].view(n_squads, team_size, -1)[sq_row_arange_t, cap_slot]
                            cf_sm_t: torch.Tensor | None = None
                            cf_smv_t: torch.Tensor | None = None
                            cf_arm_t: torch.Tensor | None = None
                            if use_macro_cf_active and cur_cf_in_t is not None:
                                n_act_cf = 2 * team_size
                                ag_cf = gs_prev_sq[:, 16 : 16 + n_act_cf * 4].reshape(n_squads, n_act_cf, 4)
                                ag_xy_cf = ag_cf[..., 0:2] * float(OBS_POS_SCALE)
                                enemy_sign_cf = torch.where(squad_team_t == 0, -1.0, 1.0).view(n_squads, 1)
                                en_alive_cf = (ag_cf[..., 3] * enemy_sign_cf) > 0.5
                                da2_cf = ((ag_xy_cf - sa_xy_t.unsqueeze(1)) ** 2).sum(dim=-1)
                                db2_cf = ((ag_xy_cf - sb_xy_t.unsqueeze(1)) ** 2).sum(dim=-1)
                                ca_cf = (en_alive_cf & (da2_cf <= db2_cf)).sum(dim=-1)
                                cb_cf = (en_alive_cf & (db2_cf < da2_cf)).sum(dim=-1)
                                cf_smv_t = (ca_cf + cb_cf) > 0
                                cf_sm_t = torch.full((n_squads,), 2, dtype=torch.long, device=device)
                                cf_sm_t = torch.where(ca_cf > cb_cf, torch.zeros_like(cf_sm_t), cf_sm_t)
                                cf_sm_t = torch.where(cb_cf > ca_cf, torch.ones_like(cf_sm_t), cf_sm_t)
                                cf_arm_t = arm_prev_t > 0
                            gpu_macro_buffer.record_decisions_gpu(
                                cur_macro_trig_t,
                                cur_macro_feat_t,
                                cur_macro_opt_sq_t,
                                cur_macro_lp_t,
                                smdp_ep_tick,
                                is_red=squad_is_red_t,
                                switched=cur_macro_sw_t,
                                value_baseline=v_task_sq,
                                h_det=cap_h_det,
                                h_macro_prev=cap_hm_prev,
                                cf_in=cur_cf_in_t if use_macro_cf_active else None,
                                cf_site_maj=cf_sm_t,
                                cf_site_maj_valid=cf_smv_t,
                                cf_armed=cf_arm_t,
                            )

                if (
                    critic_only_warmup
                    and buf_critic_h is not None
                    and buf_critic_self is not None
                    and buf_critic_z_social is not None
                ):
                    buf_critic_h[t].copy_(last_alive_h)
                    buf_critic_self[t].copy_(last_alive_self)
                    buf_critic_z_social[t].copy_(last_alive_z_social)
                    if buf_critic_macro_ctx is not None and last_alive_macro_ctx is not None:
                        buf_critic_macro_ctx[t].copy_(last_alive_macro_ctx)

                phase_timer.mark("roll_opp_launch")
                # Phase B (cont.) — Async GPU neural opponent launch (compiled CUDA) BEFORE CPU scripted bots
                # so GPU learner + opp forwards overlap concurrently with CPU scripted bots, then sync ONCE.
                use_async_sync = bool(overlap_rollout and device.type == "cuda")
                compiled_opp_ran: list[tuple[int, np.ndarray]] = []
                if use_compile and (not use_compile_blocked) and n_opp_envs > 0 and active_neural_slots:
                    assert opp_state is not None and opp_state_bufs is not None
                    opp_slot_slice = env_opp_slot[opp_env_sl]
                    active_slot_masks: list[tuple[int, np.ndarray]] = []
                    for slot_id in active_neural_slots:
                        sm = opp_slot_slice == slot_id
                        if sm.any():
                            active_slot_masks.append((slot_id, sm))
                    if active_slot_masks:
                        if use_cuda_sim:
                            _slice_opp_obs_gpu(obs)
                        else:
                            _slice_opp_obs_into_pinned(obs)
                            gpu_opp_self.copy_(pin_opp_self, non_blocking=True)
                            gpu_opp_ray.copy_(pin_opp_ray, non_blocking=True)
                            gpu_opp_tok.copy_(pin_opp_tok, non_blocking=True)
                            gpu_opp_tmask.copy_(pin_opp_tmask, non_blocking=True)
                            if use_nav_obs_active and pin_opp_nav is not None and gpu_opp_nav is not None:
                                gpu_opp_nav.copy_(pin_opp_nav, non_blocking=True)
                            if use_slam_obs_active and pin_opp_slam is not None and gpu_opp_slam is not None:
                                gpu_opp_slam.copy_(pin_opp_slam, non_blocking=True)
                        opp_rc_t = buf_rc_env[t, opp_env_sl]
                        opp_gs_t = buf_gs_env[t, opp_env_sl]
                        opp_env_dims_t = (
                            cur_swm_env_dims_env[opp_env_sl]
                            if cur_swm_env_dims_env is not None
                            else (
                                obs.env_dims[opp_env_sl]
                                if (use_cuda_sim and isinstance(obs.env_dims, torch.Tensor))
                                else None
                            )
                        )
                        for slot_id, slot_mask in active_slot_masks:
                            np.copyto(pin_opp_mask_np_by_slot[slot_id], slot_mask)
                            gpu_opp_mask_by_slot[slot_id].copy_(pin_opp_mask_by_slot[slot_id], non_blocking=True)
                            opp_fn = _get_compiled_opp_step_fn(slot_id)
                            slot_model_c = opp_models[slot_id]
                            nxt_op = 1 - opp_state_parity
                            dst_ost = opp_state_bufs[nxt_op]
                            use_slot_radio_c = bool(
                                slot_model_c.use_vq_radio and opp_radio_bus is not None and opp_bus_bufs is not None
                            )
                            use_slot_mm_c = bool(getattr(slot_model_c, "use_macro_mingru", False))
                            use_slot_mgr_c = bool(getattr(slot_model_c, "use_macro_manager", False))
                            use_slot_mr_c = bool(
                                getattr(slot_model_c, "use_macro_radio", False)
                                and getattr(slot_model_c, "macro_radio", None) is not None
                                and opp_macro_radio_bus is not None
                                and opp_mbus_bufs is not None
                            )
                            use_slot_smem_c = bool(getattr(slot_model_c, "use_spatial_mem", False))
                            with torch.no_grad():
                                torch.compiler.cudagraph_mark_step_begin()
                                o_step_out = opp_fn(
                                    gpu_opp_self,
                                    gpu_opp_ray,
                                    gpu_opp_tok,
                                    gpu_opp_tmask,
                                    opp_rc_t,
                                    opp_gs_t,
                                    gpu_opp_mask_by_slot[slot_id],
                                    opp_state.h_phys,
                                    opp_state.h_social,
                                    opp_state.prev_h,
                                    opp_state.prev_act,
                                    opp_state.has_prev,
                                    gpu_opp_nav,
                                    gpu_opp_slam,
                                    opp_radio_bus.prev_emb if opp_radio_bus is not None else None,
                                    opp_radio_bus.prev_id if opp_radio_bus is not None else None,
                                    opp_radio_bus.prev_xy if opp_radio_bus is not None else None,
                                    opp_radio_bus.prev_alive if opp_radio_bus is not None else None,
                                    opp_radio_bus.prev_team if opp_radio_bus is not None else None,
                                    opp_radio_bus.has_prev if opp_radio_bus is not None else None,
                                    opp_state.h_macro,
                                    opp_state.macro_option,
                                    opp_state.macro_timer,
                                    opp_state.macro_prev_armed,
                                    opp_state.macro_prev_alive,
                                    opp_macro_radio_bus.latched_emb if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.latched_code if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.latched_xy if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.latched_alive if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.latched_team if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.timer if opp_macro_radio_bus is not None else None,
                                    opp_macro_radio_bus.has_prev if opp_macro_radio_bus is not None else None,
                                    opp_state.h_spatial_mem,
                                    opp_env_dims_t,
                                )
                                oi = 0
                                o_acts_t = o_step_out[oi]; oi += 1
                                dst_ost.h_phys.copy_(o_step_out[oi]); oi += 1
                                dst_ost.h_social.copy_(o_step_out[oi]); oi += 1
                                dst_ost.prev_h.copy_(o_step_out[oi]); oi += 1
                                dst_ost.prev_act.copy_(o_step_out[oi]); oi += 1
                                dst_ost.has_prev.copy_(o_step_out[oi]); oi += 1
                                if use_slot_radio_c and opp_bus_bufs is not None:
                                    dst_ob = opp_bus_bufs[nxt_op]
                                    dst_ob.prev_emb.copy_(o_step_out[oi]); oi += 1
                                    dst_ob.prev_id.copy_(o_step_out[oi]); oi += 1
                                    dst_ob.prev_xy.copy_(o_step_out[oi]); oi += 1
                                    dst_ob.prev_alive.copy_(o_step_out[oi]); oi += 1
                                    dst_ob.prev_team.copy_(o_step_out[oi]); oi += 1
                                    dst_ob.has_prev.copy_(o_step_out[oi]); oi += 1
                                    opp_radio_bus = dst_ob
                                if use_slot_mm_c and dst_ost.h_macro is not None:
                                    dst_ost.h_macro.copy_(o_step_out[oi]); oi += 1
                                if use_slot_mgr_c:
                                    assert (
                                        dst_ost.macro_option is not None
                                        and dst_ost.macro_timer is not None
                                        and dst_ost.macro_prev_armed is not None
                                        and dst_ost.macro_prev_alive is not None
                                    )
                                    dst_ost.macro_option.copy_(o_step_out[oi]); oi += 1
                                    dst_ost.macro_timer.copy_(o_step_out[oi]); oi += 1
                                    dst_ost.macro_prev_armed.copy_(o_step_out[oi]); oi += 1
                                    dst_ost.macro_prev_alive.copy_(o_step_out[oi]); oi += 1
                                if use_slot_mr_c and opp_mbus_bufs is not None:
                                    dst_omb = opp_mbus_bufs[nxt_op]
                                    dst_omb.latched_emb.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.latched_code.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.latched_xy.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.latched_alive.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.latched_team.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.timer.copy_(o_step_out[oi]); oi += 1
                                    dst_omb.has_prev.copy_(o_step_out[oi]); oi += 1
                                    opp_macro_radio_bus = dst_omb
                                if use_slot_smem_c and dst_ost.h_spatial_mem is not None:
                                    dst_ost.h_spatial_mem.copy_(o_step_out[oi]); oi += 1
                                opp_state = dst_ost
                                opp_state_parity = nxt_op
                                if use_cuda_sim:
                                    _scatter_opp_actions_gpu(o_acts_t, slot_mask, gpu_opp_mask_by_slot[slot_id])
                                else:
                                    pin_opp_acts_by_slot[slot_id].copy_(o_acts_t, non_blocking=use_async_sync)
                            compiled_opp_ran.append((slot_id, slot_mask))

                phase_timer.mark("roll_scripted_bots")
                # Phase C — Concurrent CPU scripted bots + retake pre-step snapshot (100% read-only on obs).
                if buf_is_retake_cpu is not None:
                    buf_is_retake_cpu[t] = env_is_retake[stream_to_env_np]
                if use_cuda_sim:
                    if has_single_envs:
                        _finish_scripted_bots_gpu(cuda_scr_jobs)
                    if retake_bank is not None and gpu_gs_prev_retake is not None:
                        gpu_gs_prev_retake.copy_(obs.global_state[:, :16])
                    gs_prev_retake: np.ndarray | None = None
                else:
                    if bot_pool is not None:
                        bot_pool.collect(move_full, aim_full, act_full, posture=posture_full)
                    elif has_single_envs:
                        _run_scripted_bots(obs, posture_out=posture_full)
                    if retake_bank is not None and gs_prev_retake_buf is not None:
                        np.copyto(gs_prev_retake_buf, obs.global_state[:, :16])
                        gs_prev_retake = gs_prev_retake_buf
                    else:
                        gs_prev_retake = None

                phase_timer.mark("roll_action_sync")
                # Phase D — SINGLE merged GPU->CPU action sync (CPU backend only), then scatter learner + opp actions.
                if not use_cuda_sim:
                    if use_async_sync:
                        torch.cuda.current_stream().synchronize()
                    _scatter_learner_actions()

                phase_timer.mark("roll_opp_scatter_or_eager")
                if compiled_opp_ran and (not use_cuda_sim):
                    sl_opp_red = slice(opp_env_start, opp_blue_learner_end)
                    sl_opp_blue = slice(opp_blue_learner_end, opp_env_end)
                    for slot_id, slot_mask in compiled_opp_ran:
                        o_acts_np = pin_opp_acts_np_by_slot[slot_id]
                        if n_opp_red > 0:
                            red_m = slot_mask[:n_opp_red]
                            if red_m.all():
                                move_full[sl_opp_red, team_size:n_active] = o_acts_np[:n_opp_red, :, 0]
                                aim_full[sl_opp_red, team_size:n_active] = o_acts_np[:n_opp_red, :, 1]
                                act_full[sl_opp_red, team_size:n_active] = o_acts_np[:n_opp_red, :, 2]
                            elif red_m.any():
                                move_full[sl_opp_red, team_size:n_active][red_m] = o_acts_np[:n_opp_red, :, 0][red_m]
                                aim_full[sl_opp_red, team_size:n_active][red_m] = o_acts_np[:n_opp_red, :, 1][red_m]
                                act_full[sl_opp_red, team_size:n_active][red_m] = o_acts_np[:n_opp_red, :, 2][red_m]
                        if n_opp_blue > 0:
                            blue_m = slot_mask[n_opp_red:]
                            if blue_m.all():
                                move_full[sl_opp_blue, :team_size] = o_acts_np[n_opp_red:, :, 0]
                                aim_full[sl_opp_blue, :team_size] = o_acts_np[n_opp_red:, :, 1]
                                act_full[sl_opp_blue, :team_size] = o_acts_np[n_opp_red:, :, 2]
                            elif blue_m.any():
                                move_full[sl_opp_blue, :team_size][blue_m] = o_acts_np[n_opp_red:, :, 0][blue_m]
                                aim_full[sl_opp_blue, :team_size][blue_m] = o_acts_np[n_opp_red:, :, 1][blue_m]
                                act_full[sl_opp_blue, :team_size][blue_m] = o_acts_np[n_opp_red:, :, 2][blue_m]
                elif ((not use_compile) or use_compile_blocked) and n_opp_envs > 0 and active_neural_slots:
                    assert opp_state is not None
                    opp_slot_slice = env_opp_slot[opp_env_sl]
                    for slot_id in active_neural_slots:
                        slot_envs_local = np.flatnonzero(opp_slot_slice == slot_id)
                        if slot_envs_local.size == 0:
                            continue
                        slot_envs_global = opp_env_start + slot_envs_local
                        slot_model = opp_models[slot_id]
                        k_slot = int(slot_envs_local.size)
                        slot_streams_local = (slot_envs_local[:, None] * team_size + team_offsets).reshape(-1)
                        slot_streams_t = torch.from_numpy(slot_streams_local).to(device)
                        slot_envs_t = torch.from_numpy(slot_envs_local).to(device)
                        slot_glob_idx_t = torch.from_numpy(slot_envs_global).to(device=device, dtype=torch.long)

                        if use_cuda_sim:
                            e_red_opp = slot_envs_global[slot_envs_global < opp_blue_learner_end]
                            e_blue_opp = slot_envs_global[slot_envs_global >= opp_blue_learner_end]
                            er_t = torch.from_numpy(e_red_opp).to(device=device, dtype=torch.long)
                            eb_t = torch.from_numpy(e_blue_opp).to(device=device, dtype=torch.long)
                            if er_t.numel() > 0 and eb_t.numel() > 0:
                                oso_t = torch.cat(
                                    [
                                        obs.self_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, SELF_OBS_DIM),
                                        obs.self_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, SELF_OBS_DIM),
                                    ],
                                    dim=0,
                                )
                                oro_t = torch.cat(
                                    [
                                        obs.ray_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, NUM_RAYS, RAY_FEAT_DIM),
                                        obs.ray_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, NUM_RAYS, RAY_FEAT_DIM),
                                    ],
                                    dim=0,
                                )
                                otk_t = torch.cat(
                                    [
                                        obs.tokens.index_select(0, er_t)[:, team_size:n_active].reshape(-1, MAX_TOKENS, TOKEN_DIM),
                                        obs.tokens.index_select(0, eb_t)[:, :team_size].reshape(-1, MAX_TOKENS, TOKEN_DIM),
                                    ],
                                    dim=0,
                                )
                                otm_t = torch.cat(
                                    [
                                        obs.token_mask.index_select(0, er_t)[:, team_size:n_active].reshape(-1, MAX_TOKENS),
                                        obs.token_mask.index_select(0, eb_t)[:, :team_size].reshape(-1, MAX_TOKENS),
                                    ],
                                    dim=0,
                                )
                                onav_t = (
                                    torch.cat(
                                        [
                                            obs.nav_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, NAV_OBS_DIM),
                                            obs.nav_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, NAV_OBS_DIM),
                                        ],
                                        dim=0,
                                    )
                                    if (getattr(slot_model, "use_nav_obs", False) and obs.nav_obs is not None)
                                    else None
                                )
                                oslam_t = (
                                    torch.cat(
                                        [
                                            obs.slam_obs.index_select(0, er_t)[:, team_size:n_active].reshape(
                                                -1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                                            ),
                                            obs.slam_obs.index_select(0, eb_t)[:, :team_size].reshape(
                                                -1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                                            ),
                                        ],
                                        dim=0,
                                    )
                                    if (getattr(slot_model, "use_slam_obs", False) and obs.slam_obs is not None)
                                    else None
                                )
                            elif er_t.numel() > 0:
                                oso_t = obs.self_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, SELF_OBS_DIM)
                                oro_t = obs.ray_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, NUM_RAYS, RAY_FEAT_DIM)
                                otk_t = obs.tokens.index_select(0, er_t)[:, team_size:n_active].reshape(-1, MAX_TOKENS, TOKEN_DIM)
                                otm_t = obs.token_mask.index_select(0, er_t)[:, team_size:n_active].reshape(-1, MAX_TOKENS)
                                onav_t = (
                                    obs.nav_obs.index_select(0, er_t)[:, team_size:n_active].reshape(-1, NAV_OBS_DIM)
                                    if (getattr(slot_model, "use_nav_obs", False) and obs.nav_obs is not None)
                                    else None
                                )
                                oslam_t = (
                                    obs.slam_obs.index_select(0, er_t)[:, team_size:n_active].reshape(
                                        -1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                                    )
                                    if (getattr(slot_model, "use_slam_obs", False) and obs.slam_obs is not None)
                                    else None
                                )
                            else:
                                oso_t = obs.self_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, SELF_OBS_DIM)
                                oro_t = obs.ray_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, NUM_RAYS, RAY_FEAT_DIM)
                                otk_t = obs.tokens.index_select(0, eb_t)[:, :team_size].reshape(-1, MAX_TOKENS, TOKEN_DIM)
                                otm_t = obs.token_mask.index_select(0, eb_t)[:, :team_size].reshape(-1, MAX_TOKENS)
                                onav_t = (
                                    obs.nav_obs.index_select(0, eb_t)[:, :team_size].reshape(-1, NAV_OBS_DIM)
                                    if (getattr(slot_model, "use_nav_obs", False) and obs.nav_obs is not None)
                                    else None
                                )
                                oslam_t = (
                                    obs.slam_obs.index_select(0, eb_t)[:, :team_size].reshape(
                                        -1, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS
                                    )
                                    if (getattr(slot_model, "use_slam_obs", False) and obs.slam_obs is not None)
                                    else None
                                )
                            orc_t = obs.rule_card.index_select(0, slot_glob_idx_t).repeat_interleave(team_size, dim=0)
                        else:
                            oso, oro, otk, otm, orc, e_red_opp, e_blue_opp = _slice_opp_obs_subset(obs, slot_envs_global)
                            onav = _slice_opp_nav_subset(obs, e_red_opp, e_blue_opp) if getattr(slot_model, "use_nav_obs", False) else None
                            oslam = _slice_opp_slam_subset(obs, e_red_opp, e_blue_opp) if getattr(slot_model, "use_slam_obs", False) else None
                            oso_t = torch.from_numpy(oso).to(device, non_blocking=True)
                            oro_t = torch.from_numpy(oro).to(device, non_blocking=True)
                            otk_t = torch.from_numpy(otk).to(device, non_blocking=True)
                            otm_t = torch.from_numpy(otm).to(device, non_blocking=True)
                            orc_t = torch.from_numpy(orc).to(device, non_blocking=True)
                            onav_t = torch.from_numpy(onav).to(device, non_blocking=True) if onav is not None else None
                            oslam_t = torch.from_numpy(oslam).to(device, non_blocking=True) if oslam is not None else None
                        sub_opp_state = _index_select_agent_state(opp_state, slot_streams_t)
                        if getattr(slot_model, "use_slam_obs", False) or getattr(
                            slot_model, "use_spatial_mem", False
                        ):
                            if cur_swm_env_dims_env is not None:
                                oenv_dims_sub_t: torch.Tensor | None = cur_swm_env_dims_env.index_select(
                                    0, slot_glob_idx_t
                                ).repeat_interleave(team_size, dim=0)
                            elif getattr(obs, "env_dims", None) is not None:
                                if isinstance(obs.env_dims, torch.Tensor):
                                    oenv_dims_sub_t = obs.env_dims.index_select(
                                        0, slot_glob_idx_t
                                    ).repeat_interleave(team_size, dim=0)
                                else:
                                    oenv_dims_sub_t = (
                                        torch.from_numpy(
                                            np.ascontiguousarray(obs.env_dims[slot_envs_global], dtype=np.float32)
                                        )
                                        .to(device=device, non_blocking=True)
                                        .repeat_interleave(team_size, dim=0)
                                    )
                            else:
                                oenv_dims_sub_t = None
                        else:
                            oenv_dims_sub_t = None
                        with torch.no_grad():
                            opp_r_prev: torch.Tensor | None = None
                            opp_r_mask: torch.Tensor | None = None
                            opp_xy: torch.Tensor | None = None
                            opp_alive: torch.Tensor | None = None
                            opp_team: torch.Tensor | None = None
                            sub_opp_bus: RadioBusState | None = None
                            if (
                                slot_model.use_vq_radio
                                and opp_radio_bus is not None
                                and opp_team_ids_t is not None
                            ):
                                sub_opp_bus = RadioBusState(
                                    prev_emb=opp_radio_bus.prev_emb[slot_envs_t],
                                    prev_id=opp_radio_bus.prev_id[slot_envs_t],
                                    prev_xy=opp_radio_bus.prev_xy[slot_envs_t],
                                    prev_alive=opp_radio_bus.prev_alive[slot_envs_t],
                                    prev_team=opp_radio_bus.prev_team[slot_envs_t],
                                    has_prev=opp_radio_bus.has_prev[slot_envs_t],
                                )
                                opp_r_mask, opp_xy, opp_alive, opp_team = compute_rollout_radio_mask(
                                    obs,
                                    oso_t,
                                    opp_team_ids_t[slot_streams_t],
                                    sub_opp_bus,
                                    n_envs=k_slot,
                                    n_ag=team_size,
                                    radio_range=env_radio_range_t,
                                    env_indices=slot_envs_global,
                                )
                                opp_r_prev = sub_opp_bus.prev_emb
                            opp_mr_prev_emb: torch.Tensor | None = None
                            opp_mr_prev_code: torch.Tensor | None = None
                            opp_mr_mask: torch.Tensor | None = None
                            opp_mr_xy: torch.Tensor | None = None
                            opp_mr_alive: torch.Tensor | None = None
                            opp_mr_team: torch.Tensor | None = None
                            sub_opp_mbus: MacroRadioBusState | None = None
                            skip_opp_mr_tx = False
                            if (
                                getattr(slot_model, "use_macro_radio", False)
                                and opp_macro_radio_bus is not None
                                and opp_team_ids_t is not None
                            ):
                                sub_opp_mbus = MacroRadioBusState(
                                    latched_emb=opp_macro_radio_bus.latched_emb[slot_envs_t],
                                    latched_code=opp_macro_radio_bus.latched_code[slot_envs_t],
                                    latched_xy=opp_macro_radio_bus.latched_xy[slot_envs_t],
                                    latched_alive=opp_macro_radio_bus.latched_alive[slot_envs_t],
                                    latched_team=opp_macro_radio_bus.latched_team[slot_envs_t],
                                    timer=opp_macro_radio_bus.timer[slot_envs_t],
                                    has_prev=opp_macro_radio_bus.has_prev[slot_envs_t],
                                )
                                oso_3d = oso_t.view(k_slot, team_size, SELF_OBS_DIM)
                                opp_mr_xy = oso_3d[..., :2].float() * float(OBS_POS_SCALE)
                                opp_mr_alive = oso_3d[..., 8] > 0.5
                                opp_mr_team = opp_team_ids_t[slot_streams_t].view(k_slot, team_size)
                                if use_cuda_sim:
                                    slot_glob_t = torch.from_numpy(slot_envs_global).to(device=device, dtype=torch.long)
                                    orc_phys = obs.global_state[slot_glob_t, 112:128]
                                else:
                                    orc_phys = torch.from_numpy(
                                        np.ascontiguousarray(obs.global_state[slot_envs_global, 112:128])
                                    ).to(device=device, dtype=torch.float32)
                                opp_rr_sub = env_radio_range_t[
                                    torch.from_numpy(slot_envs_global).to(device=device, dtype=torch.long)
                                ]
                                opp_mr_mask = MacroRadioChannel.compute_mask(
                                    opp_mr_xy,
                                    opp_mr_alive,
                                    opp_mr_team,
                                    sub_opp_mbus,
                                    rule_card=orc_phys,
                                    radio_range=opp_rr_sub,
                                )
                                opp_mr_prev_emb = sub_opp_mbus.latched_emb
                                opp_mr_prev_code = sub_opp_mbus.latched_code
                                skip_opp_mr_tx = bool(sub_opp_mbus.has_prev.all()) and not bool(
                                    (sub_opp_mbus.timer >= MACRO_RADIO_INTERVAL).any()
                                )
                            with amp_ctx:
                                o_out = slot_model.act(
                                    oso_t,
                                    oro_t,
                                    otk_t,
                                    otm_t,
                                    orc_t,
                                    state=sub_opp_state,
                                    deterministic=False,
                                    return_beliefs=False,
                                    radio_prev_emb=opp_r_prev,
                                    radio_mask=opp_r_mask,
                                    nav_obs=onav_t,
                                    macro_radio_prev_emb=opp_mr_prev_emb,
                                    macro_radio_prev_code=opp_mr_prev_code,
                                    macro_radio_mask=opp_mr_mask,
                                    team_size=team_size,
                                    skip_macro_radio_tx=skip_opp_mr_tx,
                                    slam_obs=oslam_t,
                                    env_dims=oenv_dims_sub_t,
                                )
                            new_sub_state = o_out["state"]
                            _index_copy_agent_state_(opp_state, slot_streams_t, new_sub_state)
                            if (
                                slot_model.use_vq_radio
                                and opp_radio_bus is not None
                                and sub_opp_bus is not None
                                and "radio_z_q" in o_out
                                and opp_xy is not None
                                and opp_alive is not None
                                and opp_team is not None
                            ):
                                adv_sub_bus = RadioChannel.advance_state(
                                    sub_opp_bus,
                                    o_out["radio_z_q"].float().view(k_slot, team_size, -1),
                                    o_out["radio_code_ids"].view(k_slot, team_size),
                                    opp_xy,
                                    opp_alive,
                                    opp_team,
                                )
                                opp_radio_bus.prev_emb[slot_envs_t] = adv_sub_bus.prev_emb.float()
                                opp_radio_bus.prev_id[slot_envs_t] = adv_sub_bus.prev_id
                                opp_radio_bus.prev_xy[slot_envs_t] = adv_sub_bus.prev_xy.float()
                                opp_radio_bus.prev_alive[slot_envs_t] = adv_sub_bus.prev_alive
                                opp_radio_bus.prev_team[slot_envs_t] = adv_sub_bus.prev_team
                                opp_radio_bus.has_prev[slot_envs_t] = adv_sub_bus.has_prev
                            if (
                                getattr(slot_model, "use_macro_radio", False)
                                and opp_macro_radio_bus is not None
                                and sub_opp_mbus is not None
                                and opp_mr_xy is not None
                                and opp_mr_alive is not None
                                and opp_mr_team is not None
                            ):
                                if "macro_radio_z_q" in o_out:
                                    tx_mr_emb = o_out["macro_radio_z_q"].float().view(k_slot, team_size, -1)
                                    tx_mr_code = o_out["macro_radio_code_ids"].view(k_slot, team_size)
                                else:
                                    tx_mr_emb = sub_opp_mbus.latched_emb
                                    tx_mr_code = sub_opp_mbus.latched_code
                                adv_sub_mbus = MacroRadioChannel.advance_state(
                                    sub_opp_mbus,
                                    tx_mr_emb,
                                    tx_mr_code,
                                    opp_mr_xy,
                                    opp_mr_alive,
                                    opp_mr_team,
                                    interval=MACRO_RADIO_INTERVAL,
                                )
                                opp_macro_radio_bus.latched_emb[slot_envs_t] = adv_sub_mbus.latched_emb.float()
                                opp_macro_radio_bus.latched_code[slot_envs_t] = adv_sub_mbus.latched_code
                                opp_macro_radio_bus.latched_xy[slot_envs_t] = adv_sub_mbus.latched_xy.float()
                                opp_macro_radio_bus.latched_alive[slot_envs_t] = adv_sub_mbus.latched_alive
                                opp_macro_radio_bus.latched_team[slot_envs_t] = adv_sub_mbus.latched_team
                                opp_macro_radio_bus.timer[slot_envs_t] = adv_sub_mbus.timer
                                opp_macro_radio_bus.has_prev[slot_envs_t] = adv_sub_mbus.has_prev
                            o_acts_gpu = (
                                torch.stack([o_out["sim_move_dir"], o_out["aim_delta"], o_out["stance_act"]], dim=-1)
                                .to(torch.uint8)
                                .reshape(k_slot, team_size, 3)
                            )
                        n_red_opp_sub = int(e_red_opp.size)
                        if use_cuda_sim:
                            assert move_full_gpu is not None and aim_full_gpu is not None and act_full_gpu is not None
                            if n_red_opp_sub > 0:
                                move_full_gpu[er_t, team_size:n_active] = o_acts_gpu[:n_red_opp_sub, :, 0]
                                aim_full_gpu[er_t, team_size:n_active] = o_acts_gpu[:n_red_opp_sub, :, 1]
                                act_full_gpu[er_t, team_size:n_active] = o_acts_gpu[:n_red_opp_sub, :, 2]
                            if e_blue_opp.size > 0:
                                move_full_gpu[eb_t, :team_size] = o_acts_gpu[n_red_opp_sub:, :, 0]
                                aim_full_gpu[eb_t, :team_size] = o_acts_gpu[n_red_opp_sub:, :, 1]
                                act_full_gpu[eb_t, :team_size] = o_acts_gpu[n_red_opp_sub:, :, 2]
                        else:
                            o_acts = o_acts_gpu.cpu().numpy()
                            if n_red_opp_sub > 0:
                                move_full[e_red_opp, team_size:n_active] = o_acts[:n_red_opp_sub, :, 0]
                                aim_full[e_red_opp, team_size:n_active] = o_acts[:n_red_opp_sub, :, 1]
                                act_full[e_red_opp, team_size:n_active] = o_acts[:n_red_opp_sub, :, 2]
                            if e_blue_opp.size > 0:
                                move_full[e_blue_opp, :team_size] = o_acts[n_red_opp_sub:, :, 0]
                                aim_full[e_blue_opp, :team_size] = o_acts[n_red_opp_sub:, :, 1]
                                act_full[e_blue_opp, :team_size] = o_acts[n_red_opp_sub:, :, 2]

                if auto_posture_ctrl is not None:
                    if use_cuda_sim:
                        assert move_full_gpu is not None and posture_full_gpu is not None
                        ap_flags_gpu = env.get_auto_posture_flags()
                        ap_acts_gpu = auto_posture_ctrl.decide(
                            obs.self_obs[:, :n_active],
                            move_full_gpu[:, :n_active],
                            state_flags=ap_flags_gpu[:, :n_active],
                            seat_mask=ap_seat_mask_gpu,
                        )
                        if ap_seat_mask_gpu is not None:
                            posture_full_gpu[:, :n_active].copy_(
                                torch.where(ap_seat_mask_gpu, ap_acts_gpu, posture_full_gpu[:, :n_active])
                            )
                        else:
                            posture_full_gpu[:, :n_active].copy_(ap_acts_gpu)
                        if ap_crouch_gpu is not None and ap_prone_gpu is not None and ap_alive_gpu is not None:
                            ap_live_g = obs.self_obs[:, :n_active, 8] > 0.5
                            ap_p_g = posture_full_gpu[:, :n_active]
                            ap_crouch_gpu.add_(((ap_p_g == POSTURE_ACT_CROUCH) & ap_live_g).sum())
                            ap_prone_gpu.add_(((ap_p_g == POSTURE_ACT_PRONE) & ap_live_g).sum())
                            ap_alive_gpu.add_(ap_live_g.sum())
                    else:
                        assert posture_full is not None and ap_flags_np is not None
                        env.get_auto_posture_flags(out=ap_flags_np)
                        ap_acts_cpu = auto_posture_ctrl.decide(
                            torch.from_numpy(obs.self_obs[:, :n_active]),
                            torch.from_numpy(move_full[:, :n_active]),
                            state_flags=torch.from_numpy(ap_flags_np[:, :n_active]),
                            seat_mask=ap_seat_mask_t,
                        )
                        ap_acts_np = ap_acts_cpu.numpy()
                        if ap_seat_mask_np is not None:
                            np.copyto(posture_full[:, :n_active], ap_acts_np, where=ap_seat_mask_np)
                        else:
                            posture_full[:, :n_active] = ap_acts_np
                        ap_live_np = obs.self_obs[:, :n_active, 8] > 0.5
                        ap_p_np = posture_full[:, :n_active]
                        ap_crouch_ticks_u += int(np.count_nonzero((ap_p_np == POSTURE_ACT_CROUCH) & ap_live_np))
                        ap_prone_ticks_u += int(np.count_nonzero((ap_p_np == POSTURE_ACT_PRONE) & ap_live_np))
                        ap_alive_ticks_u += int(np.count_nonzero(ap_live_np))

                if ldcb_active:
                    assert ldcb is not None
                    if use_cuda_sim:
                        assert move_full_gpu is not None and aim_full_gpu is not None and act_full_gpu is not None
                        ldcb_obs = BatchObs(
                            self_obs=obs.self_obs.detach().cpu().numpy(),
                            ray_obs=obs.ray_obs.detach().cpu().numpy(),
                            tokens=obs.tokens.detach().cpu().numpy(),
                            token_mask=obs.token_mask.detach().cpu().numpy(),
                            rule_card=obs.rule_card.detach().cpu().numpy(),
                            global_state=obs.global_state.detach().cpu().numpy(),
                            nav_obs=obs.nav_obs.detach().cpu().numpy() if obs.nav_obs is not None else None,
                        )
                        np.copyto(move_full, move_full_gpu.detach().cpu().numpy())
                        np.copyto(aim_full, aim_full_gpu.detach().cpu().numpy())
                        np.copyto(act_full, act_full_gpu.detach().cpu().numpy())
                    else:
                        ldcb_obs = obs
                    if use_vq_radio_active and ldcb_pre_step_accepts_radio_bus:
                        ldcb.detector.pre_step(
                            env, ldcb_obs, move_full, aim_full, act_full, slot_to_stream, state_before, t, update,
                            radio_bus=radio_bus_before,
                        )
                    else:
                        ldcb.detector.pre_step(
                            env, ldcb_obs, move_full, aim_full, act_full, slot_to_stream, state_before, t, update
                        )

                if mixed_ctrl is not None:
                    if use_cuda_sim:
                        assert move_full_gpu is not None and aim_full_gpu is not None and act_full_gpu is not None
                        mx_obs_cpu = BatchObs(
                            self_obs=obs.self_obs.detach().cpu().numpy(),
                            ray_obs=obs.ray_obs.detach().cpu().numpy(),
                            tokens=obs.tokens.detach().cpu().numpy(),
                            token_mask=obs.token_mask.detach().cpu().numpy(),
                            rule_card=obs.rule_card.detach().cpu().numpy(),
                            global_state=obs.global_state.detach().cpu().numpy(),
                            nav_obs=obs.nav_obs.detach().cpu().numpy() if obs.nav_obs is not None else None,
                            callout_mask=(
                                obs.callout_mask.detach().cpu().numpy() if obs.callout_mask is not None else None
                            ),
                        )
                        np.copyto(move_full, move_full_gpu.detach().cpu().numpy())
                        np.copyto(aim_full, aim_full_gpu.detach().cpu().numpy())
                        np.copyto(act_full, act_full_gpu.detach().cpu().numpy())
                        mx_co_cpu = (
                            callout_full_gpu.detach().cpu().numpy()
                            if callout_full_gpu is not None
                            else np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
                        )
                        mx_bot_mask = mixed_ctrl.apply_step(
                            mx_obs_cpu, slot_to_stream, n_streams, move_full, aim_full, act_full, mx_co_cpu
                        )
                        if mx_bot_mask.any():
                            move_full_gpu.copy_(torch.from_numpy(move_full).to(device))
                            aim_full_gpu.copy_(torch.from_numpy(aim_full).to(device))
                            act_full_gpu.copy_(torch.from_numpy(act_full).to(device))
                            if callout_full_gpu is not None:
                                callout_full_gpu.copy_(torch.from_numpy(mx_co_cpu).to(device))
                            buf_alive[t].masked_fill_(torch.from_numpy(mx_bot_mask).to(device), False)
                    else:
                        mx_bot_mask = mixed_ctrl.apply_step(
                            obs, slot_to_stream, n_streams, move_full, aim_full, act_full, callout_full
                        )
                        if mx_bot_mask.any():
                            buf_alive[t].masked_fill_(torch.from_numpy(mx_bot_mask).to(device), False)

                phase_timer.mark("roll_env_step")
                dones_bool_gpu: torch.Tensor | None = None
                if use_cuda_sim:
                    assert (
                        move_full_gpu is not None
                        and aim_full_gpu is not None
                        and act_full_gpu is not None
                        and pin_dones_u8 is not None
                        and pin_dones_u8_np is not None
                        and gpu_dones_and_plant is not None
                    )
                    if posture_full_gpu is not None or callout_full_gpu is not None:
                        next_obs, rewards_gpu, dones_u8_gpu = env.step(
                            move_full_gpu,
                            aim_full_gpu,
                            act_full_gpu,
                            auto_reset=False,
                            callouts=callout_full_gpu,
                            postures=posture_full_gpu,
                        )
                    else:
                        next_obs, rewards_gpu, dones_u8_gpu = env.step(
                            move_full_gpu, aim_full_gpu, act_full_gpu, auto_reset=False
                        )
                    _slice_learner_rew_gpu(rewards_gpu, buf_rew[t])
                    dones_bool_gpu = dones_u8_gpu.bool()
                    buf_done[t].copy_(dones_bool_gpu.index_select(0, stream_to_env_t))
                    if buf_alive_after is not None:
                        buf_alive_after[t].copy_(next_obs.self_obs[stream_to_env_t, stream_agent_slot_t, 8] > 0.5)
                    last_done_streams_t.copy_(buf_done[t])
                    gpu_dones_and_plant[:n_envs].copy_(dones_u8_gpu)
                    if (
                        retake_bank is not None
                        and gpu_gs_prev_retake is not None
                        and gpu_gs_next_retake is not None
                        and gpu_env_is_retake is not None
                    ):
                        gpu_gs_next_retake.copy_(next_obs.global_state[:, :16])
                        has_plant_t = _compute_retake_harvest_trigger_gpu(
                            gpu_gs_prev_retake,
                            gpu_gs_next_retake,
                            dones_bool_gpu,
                            gpu_env_is_retake,
                            cleared_enabled=retake_bank.cleared_enabled,
                            cleared_min_fuse_norm=retake_bank.cleared_min_fuse_norm,
                            cleared_max_defuse_prog=retake_bank.cleared_max_defuse_prog,
                        )
                        gpu_dones_and_plant[n_envs].copy_(has_plant_t.to(torch.uint8))
                    else:
                        gpu_dones_and_plant[n_envs].zero_()
                    he_conf_gpu: torch.Tensor | None = None
                    if he_credit_tracker is not None and (t + he_fuse_ticks) < t_len:
                        pre_so_t = buf_self[t]
                        post_so_s = next_obs.self_obs[stream_to_env_t, stream_agent_slot_t]
                        he_conf_gpu = (
                            (buf_stance[t] == 3)
                            & (pre_so_t[:, 8] > 0.5)
                            & (pre_so_t[:, 46] < -0.5)
                            & (pre_so_t[:, 13] >= 0.25)
                            & (pre_so_t[:, 15] <= 0.15 + 1e-4)
                            & (~buf_done[t])
                            & (post_so_s[:, 8] > 0.5)
                            & (post_so_s[:, 13] < pre_so_t[:, 13] - 0.25)
                        )
                        gpu_dones_and_plant[n_envs + 1].copy_(he_conf_gpu.any().to(torch.uint8))
                    else:
                        gpu_dones_and_plant[n_envs + 1].zero_()
                    pin_dones_u8.copy_(gpu_dones_and_plant, non_blocking=False)
                    dones_u8 = pin_dones_u8_np[:n_envs]
                    dones_bool = dones_u8.astype(bool)
                    done_streams = dones_bool[stream_to_env_np]
                    buf_done_cpu[t] = done_streams
                    if he_credit_tracker is not None and he_conf_gpu is not None and pin_dones_u8_np[n_envs + 1] != 0:
                        raw_he_streams = torch.nonzero(he_conf_gpu, as_tuple=False).squeeze(-1).cpu().tolist()
                        valid_he_streams = [
                            int(s)
                            for s in raw_he_streams
                            if int(env._specs[int(stream_to_env_np[int(s)])].action_delay_ticks) == 0
                        ]
                        if valid_he_streams:
                            he_credit_tracker.record_throws(
                                t, valid_he_streams, stream_to_env_np, stream_team_ids_np
                            )
                    if (
                        retake_bank is not None
                        and pin_dones_u8_np[n_envs] != 0
                        and gpu_gs_prev_retake is not None
                        and gpu_gs_next_retake is not None
                        and pin_gs_retake is not None
                        and pin_gs_retake_np is not None
                        and pin_gs_next_retake is not None
                        and pin_gs_next_retake_np is not None
                    ):
                        pin_gs_retake.copy_(gpu_gs_prev_retake, non_blocking=True)
                        pin_gs_next_retake.copy_(gpu_gs_next_retake, non_blocking=False)
                        hidden_snaps_gpu: dict[int, dict[str, np.ndarray]] | None = None
                        if retake_preserve_state_active:
                            elig_idxs = retake_bank.find_all_harvest_envs(
                                pin_gs_retake_np, pin_gs_next_retake_np, dones_bool, env_is_retake
                            )
                            if elig_idxs.size > 0:
                                hidden_snaps_gpu = _extract_retake_hidden_snapshots(
                                    elig_idxs, learner_state, opp_state
                                )
                        retake_bank.harvest(
                            env,
                            pin_gs_retake_np,
                            pin_gs_next_retake_np,
                            dones_bool,
                            env_is_retake,
                            allow_non_classic=(args.preset != 0),
                            hidden_snapshots=hidden_snaps_gpu,
                            **({"allowed_rule_flags_mask": base_rule_flags} if base_rule_flags else {}),
                        )
                else:
                    he_pre_cands_cpu: list[tuple[int, int, float]] = []
                    he_pre_ha_cpu: np.ndarray | None = None
                    if he_credit_tracker is not None:
                        if (t + he_fuse_ticks) < t_len:
                            pre_so_a = obs.self_obs[:, :n_active]
                            he_cand_cpu = (
                                (slot_to_stream[:, :n_active] >= 0)
                                & (act_full[:, :n_active] == 3)
                                & (pre_so_a[..., 8] > 0.5)
                                & (pre_so_a[..., 46] < -0.5)
                                & (pre_so_a[..., 13] >= 0.25)
                                & (pre_so_a[..., 15] <= 0.15 + 1e-4)
                            )
                            if np.any(he_cand_cpu):
                                he_e_idx, he_slot_idx = np.nonzero(he_cand_cpu)
                                for e_i, a_i in zip(he_e_idx, he_slot_idx):
                                    ei, ai = int(e_i), int(a_i)
                                    if int(env._specs[ei].action_delay_ticks) == 0:
                                        he_pre_cands_cpu.append((ei, ai, float(pre_so_a[ei, ai, 13])))
                        pre_pop_entries_cpu = he_credit_tracker.active_pop_entries(t)
                        if pre_pop_entries_cpu:
                            pe_cpu = [rec[2] for rec in pre_pop_entries_cpu]
                            pa_cpu = [int(stream_agent_slot_np[rec[1]]) for rec in pre_pop_entries_cpu]
                            he_pre_ha_cpu = np.stack(
                                [obs.self_obs[pe_cpu, pa_cpu, 6], obs.self_obs[pe_cpu, pa_cpu, 38]],
                                axis=-1,
                            ).astype(np.float32, copy=True)
                    if posture_full is not None or callout_full is not None:
                        next_obs, rewards_np, dones_u8 = env.step(
                            move_full,
                            aim_full,
                            act_full,
                            auto_reset=False,
                            callouts=callout_full,
                            postures=posture_full,
                        )
                    else:
                        next_obs, rewards_np, dones_u8 = env.step(
                            move_full, aim_full, act_full, auto_reset=False
                        )
                    dones_bool = dones_u8.astype(bool)
                    done_streams = dones_bool[stream_to_env_np]
                    if buf_alive_after is not None:
                        # env.step and env.reset share one observation buffer; fancy indexing copies
                        # the alive bits now, before the reset below overwrites done envs in place.
                        buf_alive_after[t].copy_(
                            torch.from_numpy(next_obs.self_obs[stream_to_env_np, stream_agent_slot_np, 8] > 0.5)
                        )
                    if he_credit_tracker is not None and he_pre_cands_cpu:
                        post_so_a = next_obs.self_obs[:, :n_active]
                        valid_he_streams = [
                            int(slot_to_stream[ei, ai])
                            for ei, ai, pre_chg in he_pre_cands_cpu
                            if (not bool(dones_bool[ei]))
                            and float(post_so_a[ei, ai, 8]) > 0.5
                            and float(post_so_a[ei, ai, 13]) < (pre_chg - 0.25)
                        ]
                        if valid_he_streams:
                            he_credit_tracker.record_throws(
                                t, valid_he_streams, stream_to_env_np, stream_team_ids_np
                            )

                    if retake_bank is not None and gs_prev_retake is not None:
                        hidden_snaps_cpu: dict[int, dict[str, np.ndarray]] | None = None
                        if retake_preserve_state_active:
                            elig_idxs = retake_bank.find_all_harvest_envs(
                                gs_prev_retake, next_obs.global_state, dones_bool, env_is_retake
                            )
                            if elig_idxs.size > 0:
                                hidden_snaps_cpu = _extract_retake_hidden_snapshots(
                                    elig_idxs, learner_state, opp_state
                                )
                        retake_bank.harvest(
                            env,
                            gs_prev_retake,
                            next_obs.global_state,
                            dones_bool,
                            env_is_retake,
                            allow_non_classic=(args.preset != 0),
                            hidden_snapshots=hidden_snaps_cpu,
                            **({"allowed_rule_flags_mask": base_rule_flags} if base_rule_flags else {}),
                        )

                phase_timer.mark("roll_post_step")
                if need_events_u:
                    ev_np, ev_cnt = env.get_events()
                    if need_sem_u and sem_assign_captions is not None and ev_cnt.any():
                        assert buf_self_cpu is not None and buf_cap is not None
                        t_back = t - sem_flash_fuse
                        throw_so = buf_self_cpu[t_back] if t_back >= 0 else None
                        cap_now, cap_back = sem_assign_captions(
                            ev_np, ev_cnt, buf_self_cpu[t], slot_to_stream, n_streams, throw_self_obs=throw_so
                        )
                        has_now = cap_now >= 0
                        buf_cap[t, has_now] = cap_now[has_now]
                        if t_back >= 0:
                            same_ep = ~np.any(buf_done_cpu[t_back:t], axis=0)
                            has_back = (cap_back >= 0) & same_ep
                            buf_cap[t_back, has_back] = cap_back[has_back]
                    if ldcb_active:
                        assert ldcb is not None
                        ldcb.on_triggers(ldcb.detector.post_step(ev_np, ev_cnt, dones_bool, t))
                    if need_flash_credit:
                        assert (
                            accumulate_flash_events_step_fn is not None
                            and buf_fl_thrown is not None
                            and buf_fl_eb is not None
                            and buf_fl_fb is not None
                            and buf_fl_sb is not None
                        )
                        accumulate_flash_events_step_fn(
                            ev_np,
                            ev_cnt,
                            t,
                            n_envs,
                            half_envs,
                            team_size,
                            symmetric_self_play,
                            buf_fl_thrown,
                            buf_fl_eb,
                            buf_fl_fb,
                            buf_fl_sb,
                            slot_to_stream=slot_to_stream,
                        )
                    if he_credit_tracker is not None and accumulate_he_ff_events_step_fn is not None:
                        accumulate_he_ff_events_step_fn(
                            ev_np,
                            ev_cnt,
                            t,
                            n_envs,
                            slot_to_stream,
                            he_credit_tracker.buf_ff_hits,
                            he_credit_tracker.buf_self_kills,
                        )

                if not use_cuda_sim:
                    _slice_learner_rew_into_pinned(rewards_np)
                    np.copyto(pin_done_np, done_streams)
                    buf_rew[t].copy_(pin_rew, non_blocking=True)
                    buf_done[t].copy_(pin_done, non_blocking=True)
                    buf_done_cpu[t] = done_streams
                    last_done_streams_t.copy_(buf_done[t])

                if buf_raw_site_prog is not None:
                    buf_raw_site_prog[t].copy_(buf_rew[t, :, REW_SITE_PROG])

                pending_smdp_done_t: torch.Tensor | None = None
                if smdp_active and gpu_macro_buffer is not None and smdp_ep_tick is not None:
                    with torch.no_grad():
                        # 1. Accumulate RAW task rewards into GPUEpisodeMacroBuffer BEFORE adding PBRS shaping;
                        #    defer finish_episodes_gpu until stats_by_env_t is populated so Slice 3 receives
                        #    exact round winners with zero extra host syncs.
                        if use_macro_manager_active:
                            done_smdp_t = (
                                dones_bool_gpu.index_select(0, squad_to_env_t)
                                if (use_cuda_sim and dones_bool_gpu is not None and has_dual_envs)
                                else (
                                    dones_bool_gpu
                                    if (use_cuda_sim and dones_bool_gpu is not None)
                                    else buf_done[t].view(n_squads, team_size)[:, 0]
                                )
                            )
                            if record_smdp:
                                raw_rew_sq = buf_rew[t].view(n_squads, team_size, NUM_REW_COMPS).mean(dim=1)
                                gpu_macro_buffer.add_step_rewards_gpu(raw_rew_sq, tick=smdp_ep_tick)
                                if np.any(dones_bool):
                                    pending_smdp_done_t = done_smdp_t
                            smdp_ep_tick = torch.where(done_smdp_t, torch.zeros_like(smdp_ep_tick), smdp_ep_tick + 1)

                            if eff_macro_shape_coef > 0.0:
                                assert scratch_next_self is not None and scratch_next_gs_env is not None
                                if use_cuda_sim:
                                    _slice_learner_self_gpu(next_obs.self_obs, scratch_next_self)
                                    scratch_next_gs_env.copy_(next_obs.global_state)
                                else:
                                    _slice_learner_self_into_pinned(next_obs.self_obs)
                                    scratch_next_self.copy_(pin_self, non_blocking=True)
                                    np.copyto(pin_gs_env_np, next_obs.global_state)
                                    scratch_next_gs_env.copy_(pin_gs_env, non_blocking=True)
                                so_prev_sq = buf_self[t].view(n_squads, team_size, SELF_OBS_DIM)
                                so_next_sq = scratch_next_self.view(n_squads, team_size, SELF_OBS_DIM)
                                gs_prev_sq = (
                                    buf_gs_env[t].index_select(0, squad_to_env_t) if has_dual_envs else buf_gs_env[t]
                                )
                                gs_next_sq = (
                                    scratch_next_gs_env.index_select(0, squad_to_env_t)
                                    if has_dual_envs
                                    else scratch_next_gs_env
                                )
                                opt_cur_use_t = (
                                    cur_macro_opt_sq_t
                                    if cur_macro_opt_sq_t is not None
                                    else (
                                        buf_macro_opt[t].view(n_squads, team_size)[:, 0]
                                        if buf_macro_opt is not None
                                        else torch.zeros((n_squads,), dtype=torch.long, device=device)
                                    )
                                )
                                sa_xy_t = gs_prev_sq[:, 1:3] * float(OBS_POS_SCALE)
                                sb_xy_t = gs_prev_sq[:, 4:6] * float(OBS_POS_SCALE)
                                arm_prev_t = torch.where(
                                    gs_prev_sq[:, 8] > 0.5,
                                    torch.full((n_squads,), 2, dtype=torch.long, device=device),
                                    (gs_prev_sq[:, 7] > 0.5).long(),
                                )
                                arm_next_t = torch.where(
                                    gs_next_sq[:, 8] > 0.5,
                                    torch.full((n_squads,), 2, dtype=torch.long, device=device),
                                    (gs_next_sq[:, 7] > 0.5).long(),
                                )
                                sh_opt_t = compute_option_shaping_torch(
                                    so_prev_sq[..., 0:2] * float(OBS_POS_SCALE),
                                    so_next_sq[..., 0:2] * float(OBS_POS_SCALE),
                                    sa_xy_t,
                                    sb_xy_t,
                                    opt_cur_use_t,
                                    squad_is_red_t,
                                    gs_prev_sq[:, 0],
                                    gs_next_sq[:, 0],
                                    arm_prev_t,
                                    arm_next_t,
                                    so_prev_sq[..., 8] > 0.5,
                                    so_next_sq[..., 8] > 0.5,
                                    done_smdp_t,
                                    gamma=site_prog_gamma,
                                    coef=eff_macro_shape_coef,
                                    switched=cur_macro_sw_t,
                                )
                                buf_rew[t, :, REW_SITE_PROG].add_(sh_opt_t.reshape(n_streams))

                if vlm_coach_hooks is not None:
                    # After this tick's rewards land (and after the SMDP block, which accumulates raw
                    # task rewards), before any reset: tap the coach envs, add the shaping of labels
                    # that arrived, and write this tick's coach radio targets.
                    vlm_coach_hooks.on_tick(
                        env,
                        dones_bool,
                        buf_rew[t],
                        vlm_coach_ground_np[t] if vlm_coach_ground_np is not None else None,
                        REW_SITE_PROG,
                    )

                has_any_done = bool(np.any(dones_bool))
                done_idxs = np.flatnonzero(dones_bool) if has_any_done else np.empty((0,), dtype=np.int64)
                he_needed_envs = (
                    he_credit_tracker.needed_stats_envs(t, dones_bool)
                    if he_credit_tracker is not None
                    else set()
                )
                stats_by_env_t: dict[int, Any] = {}
                if has_any_done or he_needed_envs:
                    if use_cuda_sim:
                        if he_needed_envs:
                            query_envs = sorted({int(e) for e in done_idxs} | he_needed_envs)
                        else:
                            query_envs = [int(e) for e in done_idxs]
                        batch_stats = env.get_stats_batch(query_envs)
                        for e_i, st_i in zip(query_envs, batch_stats):
                            stats_by_env_t[e_i] = st_i
                    else:
                        query_envs_cpu = (
                            ({int(e) for e in done_idxs} | he_needed_envs)
                            if he_needed_envs
                            else [int(e) for e in done_idxs]
                        )
                        for e_i in query_envs_cpu:
                            stats_by_env_t[e_i] = env.get_stats(e_i)

                if he_credit_tracker is not None:
                    pop_entries = he_credit_tracker.active_pop_entries(t)
                    pre_ha_np: np.ndarray | None = None
                    post_ha_np: np.ndarray | None = None
                    hp_mult_np: np.ndarray | None = None
                    if pop_entries:
                        pop_streams = [rec[1] for rec in pop_entries]
                        pop_envs = [rec[2] for rec in pop_entries]
                        pop_slots = [int(stream_agent_slot_np[s]) for s in pop_streams]
                        hp_mult_np = np.asarray(
                            [float(env._specs[e_i].hp_mult) for e_i in pop_envs],
                            dtype=np.float32,
                        )
                        if use_cuda_sim:
                            ps_t = torch.tensor(pop_streams, dtype=torch.long, device=device)
                            pe_t = torch.tensor(pop_envs, dtype=torch.long, device=device)
                            pa_t = torch.tensor(pop_slots, dtype=torch.long, device=device)
                            pre_ha_np = (
                                torch.stack([buf_self[t, ps_t, 6], buf_self[t, ps_t, 38]], dim=-1)
                                .detach()
                                .cpu()
                                .numpy()
                            )
                            post_ha_np = (
                                torch.stack(
                                    [next_obs.self_obs[pe_t, pa_t, 6], next_obs.self_obs[pe_t, pa_t, 38]],
                                    dim=-1,
                                )
                                .detach()
                                .cpu()
                                .numpy()
                            )
                        else:
                            pre_ha_np = he_pre_ha_cpu
                            post_ha_np = np.stack(
                                [
                                    next_obs.self_obs[pop_envs, pop_slots, 6],
                                    next_obs.self_obs[pop_envs, pop_slots, 38],
                                ],
                                axis=-1,
                            ).astype(np.float32, copy=False)
                    he_credit_tracker.on_step(
                        t,
                        stats_by_env_t,
                        dones_bool,
                        pre_hp_armor=pre_ha_np,
                        post_hp_armor=post_ha_np,
                        hp_mult=hp_mult_np,
                    )

                if has_any_done:
                    if buf_term_gs_env is not None:
                        if use_cuda_sim and isinstance(next_obs.global_state, torch.Tensor):
                            done_idxs_t = torch.from_numpy(done_idxs).to(device=device, dtype=torch.long)
                            buf_term_gs_env[t].index_copy_(
                                0, done_idxs_t, next_obs.global_state.index_select(0, done_idxs_t).float()
                            )
                        else:
                            buf_term_gs_env[t, done_idxs] = torch.from_numpy(
                                np.asarray(next_obs.global_state[done_idxs], dtype=np.float32)
                            ).to(device=device)
                    if pending_smdp_done_t is not None and gpu_macro_buffer is not None:
                        tw_sq_arg: torch.Tensor | None = None
                        twv_sq_arg: torch.Tensor | None = None
                        if use_macro_cf_active:
                            raw_w_env = np.full((n_envs,), -2, dtype=np.int64)
                            for idx_d in done_idxs:
                                idx_di = int(idx_d)
                                raw_w_env[idx_di] = int(stats_by_env_t[idx_di].winner)
                            raw_w_sq = torch.from_numpy(
                                raw_w_env[squad_to_env_np] if has_dual_envs else raw_w_env
                            ).to(device=device)
                            tw_sq_arg, twv_sq_arg = map_sim_winner_to_learner(raw_w_sq, squad_team_t)
                        gpu_macro_buffer.finish_episodes_gpu(
                            pending_smdp_done_t,
                            cur_rew_weights_t,
                            term_win=tw_sq_arg,
                            term_win_valid=twv_sq_arg,
                        )
                    restore_idxs: list[int] = []
                    retake_mask_dirty = False
                    normal_reset_u8 = dones_u8.copy()
                    for idx in done_idxs:
                        idx_i = int(idx)
                        st = stats_by_env_t[idx_i]
                        if buf_raw_winner_np is not None:
                            buf_raw_winner_np[t, idx_i] = int(st.winner)
                        if buf_raw_reason_np is not None:
                            buf_raw_reason_np[t, idx_i] = int(st.win_reason)
                        was_retake = bool(env_is_retake[idx_i])
                        was_mixed = bool(mixed_ctrl is not None and mixed_ctrl.env_is_mixed[idx_i])
                        if was_mixed:
                            mixed_ep_total += 1
                        elif was_retake:
                            retake_ep_total += 1
                            retake_ep_wins += int(int(st.winner) == 1)
                            retake_ep_defuses += int(st.defused > 0)
                        else:
                            ep_acc.add_episode(st)
                            if env_is_dual_np[idx_i]:
                                dual_sp_episodes += 1
                                dual_sp_blue_wins += int(int(st.winner) == 0)
                                dual_sp_arms += int(st.armed_site != 0)
                                dual_sp_defuses += int(st.defused > 0)
                                if pfsp_partitioned:
                                    learner_team_rounds += 2
                                    learner_fb += int(st.friendly_blinds_blue) + int(st.friendly_blinds_red)
                                    learner_flashes += int(st.flashes_blue) + int(st.flashes_red)
                                    learner_enemy_blinds += int(st.enemies_blinded_by_blue) + int(st.enemies_blinded_by_red)
                                    learner_he_thrown += int(st.he_thrown_blue) + int(st.he_thrown_red)
                                    learner_he_enemy_dmg += float(st.he_enemy_dmg_blue) + float(st.he_enemy_dmg_red)
                                    learner_he_self_dmg += float(st.he_self_dmg)
                            else:
                                learner_ep_total += 1
                                learner_team_rounds += 1
                                learner_team = 1 if env_is_single_red_np[idx_i] else 0
                                side_total[learner_team] += 1
                                learner_won = int(st.winner) == learner_team
                                if learner_won:
                                    learner_ep_wins += 1
                                    side_wins[learner_team] += 1

                                # Attribute episode outcome to exact opponent slot & snap_id
                                prev_slot = int(env_opp_slot[idx_i])
                                prev_sid = int(env_snap_id[idx_i])
                                if prev_slot == SLOT_SCRIPTED:
                                    scripted_ep_total += 1
                                    if learner_won:
                                        scripted_ep_wins += 1
                                else:
                                    selfplay_ep_total += 1
                                    if learner_won:
                                        selfplay_ep_wins += 1
                                    if prev_slot in (SLOT_SNAP_0, SLOT_SNAP_1) and prev_sid >= 0:
                                        if pfsp_side_split:
                                            pfsp_pool.update_win_rate_by_id(
                                                prev_sid, 1.0 if learner_won else 0.0, learner_team=learner_team
                                            )
                                        else:
                                            pfsp_pool.update_win_rate_by_id(prev_sid, 1.0 if learner_won else 0.0)

                                side_arms[learner_team] += int(st.armed_site != 0)
                                side_kills[learner_team] += int(st.kills_blue if learner_team == 0 else st.kills_red)
                                side_deaths[learner_team] += int(st.kills_red if learner_team == 0 else st.kills_blue)
                                if learner_team == 0:
                                    learner_fb += int(st.friendly_blinds_blue)
                                    learner_flashes += int(st.flashes_blue)
                                    learner_enemy_blinds += int(st.enemies_blinded_by_blue)
                                    learner_he_thrown += int(st.he_thrown_blue)
                                    learner_he_enemy_dmg += float(st.he_enemy_dmg_blue)
                                else:
                                    learner_fb += int(st.friendly_blinds_red)
                                    learner_flashes += int(st.flashes_red)
                                    learner_enemy_blinds += int(st.enemies_blinded_by_red)
                                    learner_he_thrown += int(st.he_thrown_red)
                                    learner_he_enemy_dmg += float(st.he_enemy_dmg_red)
                                learner_he_self_dmg += float(st.he_self_dmg)

                        if (
                            retake_bank is not None
                            and retake_restore_mask_np[idx_i]
                            and retake_bank.can_sample
                            and float(rng.random()) < cur_retake_prob
                        ):
                            restore_idxs.append(idx_i)
                            normal_reset_u8[idx_i] = 0
                            if not was_retake:
                                env_is_retake[idx_i] = True
                                retake_mask_dirty = True
                        else:
                            # Refresh procedural map seed & optional in-dist DR on done slot.
                            new_spec = sample_mutator_spec(
                                args.preset,
                                rng,
                                mutator_mix=args.mutator_mix,
                                fixed_map_seed=args.fixed_map_seed,
                                **map_kw,
                            )
                            env._specs[idx_i] = new_spec
                            pin_radio_range_np[idx_i] = float(new_spec.radio_range)
                            if was_retake:
                                env_is_retake[idx_i] = False
                                retake_mask_dirty = True

                    if mixed_ctrl is not None:
                        mixed_ctrl.on_envs_done(dones_bool)

                    # Check drained neural slots BEFORE reassigning done_idxs (zero mid-episode swaps!).
                    if has_single_envs and args.opponent == "pfsp":
                        if pfsp_partitioned:
                            if draining_snap and n_snap > 0:
                                still_active_snap = ~dones_bool[opp_env_sl]
                                if not np.any(env_opp_slot[opp_env_sl][still_active_snap] == SLOT_SNAP_0):
                                    if pending_snap is not None:
                                        sid, sd = pending_snap
                                        pending_snap = None
                                    elif pfsp_pool.snapshots:
                                        sid, sd = pfsp_pool.sample_snapshot()
                                    else:
                                        sid, sd = -1, None
                                    if sd is not None:
                                        opp_models[SLOT_SNAP_0].load_state_dict(sd)
                                        slot_snap_ids[SLOT_SNAP_0] = sid
                                        snap_consec_renews = 0
                                        snap_loaded_update = update
                                    draining_snap = False
                        else:
                            still_active = ~dones_bool
                            if draining_latest and not np.any(env_opp_slot[still_active] == SLOT_LATEST_A):
                                opp_models[SLOT_LATEST_A].load_state_dict(agent.state_dict())
                                latest_synced_once = True
                                draining_latest = False
                            if draining_snap and pfsp_pool.snapshots and not np.any(
                                env_opp_slot[still_active] == SLOT_SNAP_0
                            ):
                                sid, sd = pfsp_pool.sample_snapshot()
                                opp_models[SLOT_SNAP_0].load_state_dict(sd)
                                slot_snap_ids[SLOT_SNAP_0] = sid
                                draining_snap = False

                    # Episode-atomic opponent reassignment (strictly on done; never assigns to a draining slot).
                    if has_single_envs:
                        if pfsp_partitioned:
                            snap_avail = (
                                (n_snap > 0)
                                and (pg_scale > 0.0)
                                and (frac >= scripted_warmup_frac)
                                and (slot_snap_ids[SLOT_SNAP_0] >= 0)
                                and (not draining_snap)
                            )
                            for idx in done_idxs:
                                idx_i = int(idx)
                                if idx_i < e_snap0:
                                    env_opp_slot[idx_i] = SLOT_SCRIPTED
                                    env_snap_id[idx_i] = -1
                                elif idx_i < e_dual0:
                                    if snap_avail:
                                        env_opp_slot[idx_i] = SLOT_SNAP_0
                                        env_snap_id[idx_i] = slot_snap_ids[SLOT_SNAP_0]
                                    else:
                                        env_opp_slot[idx_i] = SLOT_SCRIPTED
                                        env_snap_id[idx_i] = -1
                                else:
                                    env_opp_slot[idx_i] = SLOT_LATEST_A
                                    env_snap_id[idx_i] = -1
                        else:
                            latest_avail = latest_synced_once and (not draining_latest)
                            snap_avail = (slot_snap_ids[SLOT_SNAP_0] >= 0) and (not draining_snap)
                            for idx in done_idxs:
                                idx_i = int(idx)
                                if scripted_prob >= 1.0 - 1e-12:
                                    env_opp_slot[idx_i] = SLOT_SCRIPTED
                                    env_snap_id[idx_i] = -1
                                else:
                                    r_slot = float(rng.random())
                                    if r_slot < scripted_prob or (not latest_avail and not snap_avail):
                                        env_opp_slot[idx_i] = SLOT_SCRIPTED
                                        env_snap_id[idx_i] = -1
                                    elif latest_avail and snap_avail:
                                        rem_r = (r_slot - scripted_prob) / max(1e-12, 1.0 - scripted_prob)
                                        if rem_r >= 0.5:
                                            env_opp_slot[idx_i] = SLOT_SNAP_0
                                            env_snap_id[idx_i] = slot_snap_ids[SLOT_SNAP_0]
                                        else:
                                            env_opp_slot[idx_i] = SLOT_LATEST_A
                                            env_snap_id[idx_i] = -1
                                    elif snap_avail:
                                        env_opp_slot[idx_i] = SLOT_SNAP_0
                                        env_snap_id[idx_i] = slot_snap_ids[SLOT_SNAP_0]
                                    else:
                                        env_opp_slot[idx_i] = SLOT_LATEST_A
                                        env_snap_id[idx_i] = -1

                    if auto_posture_ctrl is not None:
                        if use_cuda_sim and dones_bool_gpu is not None:
                            auto_posture_ctrl.reset_done(dones_bool_gpu)
                        else:
                            auto_posture_ctrl.reset_done(dones_bool)
                        _refresh_ap_seat_mask()

                    if np.any(normal_reset_u8):
                        next_obs = env.reset(reset_mask=normal_reset_u8)
                        static_tiles_dirty_rollout = True
                        env_dims_dirty_rollout = True
                    restored_hs: list[tuple[int, dict[str, np.ndarray]]] = []
                    if restore_idxs:
                        assert retake_bank is not None
                        static_tiles_dirty_rollout = True
                        env_dims_dirty_rollout = True
                        for idx_i in restore_idxs:
                            allow_cl = bool(env_is_single_red_np[idx_i] and (not env_is_dual_np[idx_i]))
                            snap_bytes, _snap_rr, snap_hs = retake_bank.sample_with_state(rng, allow_cleared=allow_cl)
                            env.set_env_state(idx_i, snap_bytes, refresh_obs=False)
                            env.prepare_retake_state(idx_i, int(rng.integers(1, (1 << 63) - 1)))
                            pin_radio_range_np[idx_i] = float(_snap_rr)
                            next_obs = env.observe_env(idx_i)
                            if retake_preserve_state_active and snap_hs is not None:
                                restored_hs.append((idx_i, snap_hs))
                    # Single zero-sync async H2D for updated radio ranges and done flags.
                    env_radio_range_t.copy_(pin_radio_range, non_blocking=True)
                    if (
                        retake_mask_dirty
                        and use_cuda_sim
                        and gpu_env_is_retake is not None
                        and pin_env_is_retake is not None
                        and pin_env_is_retake_np is not None
                    ):
                        np.copyto(pin_env_is_retake_np, env_is_retake)
                        gpu_env_is_retake.copy_(pin_env_is_retake, non_blocking=True)
                    if use_vq_radio_active and (radio_ally_dropout_prob > 0.0 or env_ally_drop.any()):
                        if cur_ally_drop_prob > 0.0:
                            env_ally_drop[done_idxs] = rng.random(done_idxs.size) < cur_ally_drop_prob
                        else:
                            env_ally_drop[done_idxs] = False
                        drop_stream_idx = np.flatnonzero(env_ally_drop[stream_to_env_np])
                        drop_stream_idx_t = (
                            torch.from_numpy(drop_stream_idx).to(device=device, dtype=torch.long)
                            if (use_cuda_sim and drop_stream_idx.size > 0)
                            else None
                        )
                    done_stream_2d = buf_done[t].unsqueeze(-1)
                    last_alive_h.masked_fill_(done_stream_2d, 0.0)
                    last_alive_self.masked_fill_(done_stream_2d, 0.0)
                    last_alive_z_social.masked_fill_(done_stream_2d, 0.0)
                    if last_alive_macro_ctx is not None:
                        last_alive_macro_ctx.masked_fill_(done_stream_2d, 0.0)
                    if rollout_step_fn is not None:
                        _copy_agent_state_(learner_state, learner_state.reset_where(buf_done[t]))
                    else:
                        learner_state = learner_state.reset_where(buf_done[t])
                    if retake_preserve_state_active and restored_hs:
                        learner_rst_entries: list[tuple[np.ndarray, str, dict[str, np.ndarray]]] = []
                        for r_idx, r_snap in restored_hs:
                            b_st = slot_to_stream[r_idx, :team_size]
                            if int(b_st[0]) >= 0 and ("b_h_phys" in r_snap):
                                learner_rst_entries.append((b_st, "b_", r_snap))
                            r_st = slot_to_stream[r_idx, team_size:n_active]
                            if int(r_st[0]) >= 0 and ("r_h_phys" in r_snap):
                                learner_rst_entries.append((r_st, "r_", r_snap))
                        if _apply_retake_state_restore_(
                            learner_state,
                            learner_rst_entries,
                            rst_h_phys=last_rst_h_phys,
                            rst_h_social=last_rst_h_social,
                            rst_prev_h=last_rst_prev_h,
                            rst_has_prev=last_rst_has_prev,
                            rst_h_macro=last_rst_h_macro,
                            rst_h_spatial_mem=last_rst_h_spatial_mem,
                        ):
                            last_rst_dirty = True
                    need_done_env_gpu = (
                        (learner_radio_bus is not None)
                        or (learner_macro_radio_bus is not None)
                        or (opp_state is not None)
                        or (opp_radio_bus is not None)
                        or (opp_macro_radio_bus is not None)
                    )
                    if need_done_env_gpu:
                        if use_cuda_sim and dones_bool_gpu is not None:
                            done_env_t.copy_(dones_bool_gpu)
                        else:
                            np.copyto(pin_done_env_np, dones_bool)
                            done_env_t.copy_(pin_done_env, non_blocking=True)
                    if learner_radio_bus is not None:
                        done_squad_t = done_env_t.index_select(0, squad_to_env_t) if has_dual_envs else done_env_t
                        if rollout_step_fn is not None:
                            _copy_radio_bus_(learner_radio_bus, learner_radio_bus.reset_where(done_squad_t))
                        else:
                            learner_radio_bus = learner_radio_bus.reset_where(done_squad_t)
                    if learner_macro_radio_bus is not None:
                        done_squad_t = done_env_t.index_select(0, squad_to_env_t) if has_dual_envs else done_env_t
                        if rollout_step_fn is not None:
                            _copy_macro_radio_bus_(learner_macro_radio_bus, learner_macro_radio_bus.reset_where(done_squad_t))
                        else:
                            learner_macro_radio_bus = learner_macro_radio_bus.reset_where(done_squad_t)
                        if squad_mradio_latch_tick is not None:
                            squad_mradio_latch_tick = torch.where(
                                done_squad_t.unsqueeze(1),
                                torch.full_like(squad_mradio_latch_tick, -1),
                                squad_mradio_latch_tick,
                            )
                    if opp_state is not None:
                        opp_done_env_t = done_env_t[opp_env_sl]
                        opp_done_t = opp_done_env_t.repeat_interleave(team_size)
                        if use_compile and (not use_compile_blocked):
                            _copy_agent_state_(opp_state, opp_state.reset_where(opp_done_t))
                        else:
                            opp_state = opp_state.reset_where(opp_done_t)
                        if retake_preserve_state_active and restored_hs:
                            opp_rst_entries: list[tuple[np.ndarray, str, dict[str, np.ndarray]]] = []
                            for r_idx, r_snap in restored_hs:
                                if (
                                    opp_env_start <= r_idx < opp_env_end
                                    and int(env_opp_slot[r_idx]) != SLOT_SCRIPTED
                                ):
                                    opp_pfx = "r_" if r_idx < opp_blue_learner_end else "b_"
                                    if (opp_pfx + "h_phys") in r_snap:
                                        loc = r_idx - opp_env_start
                                        o_st = np.arange(
                                            loc * team_size, (loc + 1) * team_size, dtype=np.int64
                                        )
                                        opp_rst_entries.append((o_st, opp_pfx, r_snap))
                            _apply_retake_state_restore_(opp_state, opp_rst_entries)
                        if opp_radio_bus is not None:
                            if use_compile and (not use_compile_blocked):
                                _copy_radio_bus_(opp_radio_bus, opp_radio_bus.reset_where(opp_done_env_t))
                            else:
                                opp_radio_bus = opp_radio_bus.reset_where(opp_done_env_t)
                        if opp_macro_radio_bus is not None:
                            if use_compile and (not use_compile_blocked):
                                _copy_macro_radio_bus_(opp_macro_radio_bus, opp_macro_radio_bus.reset_where(opp_done_env_t))
                            else:
                                opp_macro_radio_bus = opp_macro_radio_bus.reset_where(opp_done_env_t)
                    if bot_pool is not None:
                        bot_pool.reset_envs(dones_bool)
                    elif has_single_envs:
                        for bot, sl in scripted_red_slices:
                            bot.reset_envs(dones_bool[sl])
                        for bot, sl in scripted_blue_slices:
                            bot.reset_envs(dones_bool[sl])

                obs = next_obs
                global_step += n_streams

            phase_timer.mark("ldcb")
            if ldcb is not None:
                if ldcb_active:
                    if ldcb_every == 1:
                        ldcb.detector.roll_over(t_len)
                    elif hasattr(ldcb.detector, "clear"):
                        ldcb.detector.clear()
                    else:
                        ldcb.detector.pending.clear()
                    eff_scripted_prob = (
                        float(np.count_nonzero(env_opp_slot == SLOT_SCRIPTED)) / float(n_envs)
                        if pfsp_partitioned
                        else scripted_prob
                    )
                    opp_for_oracle = ldcb_opp_bot if (has_single_envs and eff_scripted_prob >= 0.45) else None
                    ldcb.process(agent, critic, update, opp_bot=opp_for_oracle)
                else:
                    if hasattr(ldcb.detector, "clear"):
                        ldcb.detector.clear()
                    else:
                        ldcb.detector.pending.clear()
                    ldcb.skip_update(update, t_len)

            phase_timer.mark("gae_targets")
            # ---- 2. Bootstrap Obs, GPU Shaping, GPU Decomposed GAE & Target Precomputation ----
            if use_cuda_sim:
                if need_rollout_extras:
                    env.compute_rollout_extras(
                        need_nav=collect_nav_obs,
                        out_cmap=last_cmap_env_t if use_critic_map_active else None,
                        out_geo=geo_scratch_gpu if use_bfs_retake_active else None,
                    )
                if use_geo_approach_active:
                    assert buf_geo_ab is not None
                    da_u8_g, db_u8_g, _ = env.query_site_bfs()
                    _slice_learner_geo_ab_gpu(da_u8_g, db_u8_g, buf_geo_ab[t_len])
                _slice_learner_obs_gpu(
                    obs,
                    buf_self[t_len],
                    last_ray_t,
                    buf_tok[t_len],
                    buf_tmask[t_len],
                    last_rc_env_t,
                    last_gs_env_t,
                    buf_nav[t_len] if (collect_nav_obs and buf_nav is not None) else None,
                    buf_audio[t_len] if (use_audio_stem_active and buf_audio is not None) else None,
                    buf_vis[t_len] if (use_pixel_stem_active and buf_vis is not None) else None,
                )
                if use_bfs_retake_active:
                    assert buf_geo is not None and geo_scratch_gpu is not None
                    _slice_learner_geo_gpu(geo_scratch_gpu, buf_geo[t_len])
            else:
                if need_rollout_extras:
                    env.compute_rollout_extras(
                        need_nav=collect_nav_obs,
                        out_cmap=pin_cmap_env_np if use_critic_map_active else None,
                        out_geo=geo_scratch if use_bfs_retake_active else None,
                    )
                if use_geo_approach_active:
                    assert buf_geo_ab is not None and pin_geo_ab is not None
                    da_u8_np, db_u8_np, _ = env.query_site_bfs()
                    _slice_learner_geo_ab_into_pinned(da_u8_np, db_u8_np)
                    buf_geo_ab[t_len].copy_(pin_geo_ab, non_blocking=True)
                _slice_learner_obs_into_pinned(obs)
                buf_self[t_len].copy_(pin_self, non_blocking=True)
                buf_tok[t_len].copy_(pin_tok, non_blocking=True)
                buf_tmask[t_len].copy_(pin_tmask, non_blocking=True)
                last_ray_t.copy_(pin_ray, non_blocking=True)
                last_rc_env_t.copy_(pin_rc_env, non_blocking=True)
                last_gs_env_t.copy_(pin_gs_env, non_blocking=True)
                if collect_nav_obs and buf_nav is not None and pin_nav is not None:
                    buf_nav[t_len].copy_(pin_nav, non_blocking=True)
                if use_audio_stem_active and buf_audio is not None and pin_audio is not None:
                    buf_audio[t_len].copy_(pin_audio, non_blocking=True)
                if use_pixel_stem_active and buf_vis is not None and pin_vis is not None:
                    buf_vis[t_len].copy_(pin_vis, non_blocking=True)
                if use_critic_map_active and last_cmap_env_t is not None and pin_cmap_env is not None:
                    last_cmap_env_t.copy_(pin_cmap_env, non_blocking=True)
                if use_bfs_retake_active:
                    assert buf_geo is not None and pin_geo is not None and geo_scratch is not None
                    _slice_learner_geo_into_pinned(geo_scratch)
                    buf_geo[t_len].copy_(pin_geo, non_blocking=True)

            defuse_credit_mean_u = 0.0
            with torch.no_grad():
                if need_shaping:
                    shaping_gpu, retake_gpu, min_armed_dist_t = compute_step_shaping_gpu(
                        buf_self,
                        buf_tok if aim_shaping_w != 0.0 else None,
                        buf_tmask if aim_shaping_w != 0.0 else None,
                        buf_stance if aim_shaping_w != 0.0 else None,
                        buf_done,
                        min_armed_dist_t,
                        approach_shaping=approach_shaping_w,
                        aim_shaping=aim_shaping_w,
                        retake_shaping=retake_shaping_w,
                        geo_dist_seq=buf_geo,
                        approach_shaping_mode=approach_shaping_mode,
                        approach_pbrs_gamma=approach_pbrs_gamma,
                        geo_ab_seq=buf_geo_ab,
                    )
                    buf_rew[:, :, REW_COMBAT].add_(shaping_gpu)
                    buf_rew[:, :, REW_SITE_PROG].add_(retake_gpu)
                else:
                    min_armed_dist_t = torch.where(
                        buf_done.any(dim=0),
                        torch.full_like(min_armed_dist_t, float("inf")),
                        min_armed_dist_t,
                    )
                if need_defuse_credit:
                    assert (
                        compute_defuse_credit_shaping_gpu_fn is not None
                        and buf_raw_site_prog is not None
                    )
                    rm_gpu = (
                        torch.from_numpy(buf_is_retake_cpu).to(device)
                        if buf_is_retake_cpu is not None
                        else None
                    )
                    defuse_credit_gpu, max_defuse_prog_t = compute_defuse_credit_shaping_gpu_fn(
                        buf_self,
                        buf_stance,
                        buf_raw_site_prog,
                        buf_done,
                        max_defuse_prog_t,
                        retake_mask=rm_gpu,
                        scale=defuse_credit_shaping_w,
                    )
                    buf_rew[:, :, REW_SITE_PROG].add_(defuse_credit_gpu)
                    defuse_credit_mean_u = float(defuse_credit_gpu.mean().item())
                if need_flash_credit:
                    assert (
                        compute_flash_credit_shaping_fn is not None
                        and buf_fl_thrown is not None
                        and buf_fl_eb is not None
                        and buf_fl_fb is not None
                        and buf_fl_sb is not None
                    )
                    fl_rew_np = compute_flash_credit_shaping_fn(
                        buf_fl_thrown,
                        buf_fl_eb,
                        buf_fl_fb,
                        buf_fl_sb,
                        buf_done_cpu,
                        fuse_ticks=fl_fuse_ticks,
                        scale=flash_credit_shaping_w,
                        **flash_credit_kwargs,
                    )
                    buf_rew[:, :, REW_UTILITY].add_(torch.from_numpy(fl_rew_np).to(device))
                if he_credit_tracker is not None:
                    he_rew_np = he_credit_tracker.compute_shaping(
                        buf_done_cpu,
                        scale=he_credit_shaping_w,
                        **he_credit_kwargs,
                    )
                    buf_rew[:, :, REW_UTILITY].add_(torch.from_numpy(he_rew_np).to(device))
                if t3_osc_tracker is not None:
                    assert t3_buf_posture_np is not None
                    t3_pen = t3_osc_tracker.step_rollout(
                        buf_self,
                        buf_tok,
                        buf_tmask,
                        buf_move,
                        buf_stance,
                        buf_done,
                        torch.from_numpy(t3_buf_posture_np).to(device),
                    )
                    buf_rew[:, :, REW_ANTI_STALL].sub_(t3_pen.to(torch.float32) * t3_anti_stall_scale)
                    t3_pen_ticks_u = int(t3_pen.sum().item())
                    t3_alive_ticks_u = int(buf_alive.sum().item())

                rc_last_sq = last_rc_env_t.index_select(0, squad_to_env_t) if has_dual_envs else last_rc_env_t
                gs_last_sq = last_gs_env_t.index_select(0, squad_to_env_t) if has_dual_envs else last_gs_env_t
                rc_last_t = rc_last_sq.unsqueeze(1).expand(n_squads, team_size, RULE_CARD_DIM).reshape(
                    n_streams, RULE_CARD_DIM
                )
                gs_last_t = gs_last_sq.unsqueeze(1).expand(n_squads, team_size, GLOBAL_STATE_DIM).reshape(
                    n_streams, GLOBAL_STATE_DIM
                )
                with amp_ctx:
                    boot_vis_tok: torch.Tensor | None = None
                    boot_vis_mask: torch.Tensor | None = None
                    if use_pixel_stem_active and buf_vis is not None:
                        bv_seq, bv_val, _, _, _ = agent.encode_vis_sequence(
                            buf_vis[t_len : t_len + 1],
                            last_done_streams_t.unsqueeze(0),
                            learner_state,
                            team_size=team_size,
                        )
                        boot_vis_tok = bv_seq[0]
                        boot_vis_mask = bv_val[0].unsqueeze(-1).expand(n_streams, VIS_NUM_TOKENS)
                    h_last = agent.encode_obs(
                        buf_self[t_len],
                        last_ray_t,
                        buf_tok[t_len],
                        buf_tmask[t_len],
                        rc_last_t,
                        nav_obs=buf_nav[t_len] if (use_nav_obs_active and buf_nav is not None) else None,
                        audio_obs=buf_audio[t_len] if (use_audio_stem_active and buf_audio is not None) else None,
                        visual_tokens=boot_vis_tok,
                        visual_mask=boot_vis_mask,
                    )
                    r_last: torch.Tensor | None = None
                    if use_vq_radio_active and agent.vq_radio is not None and learner_radio_bus is not None:
                        so_last_3d = buf_self[t_len].view(n_squads, team_size, SELF_OBS_DIM)
                        rx_xy_last = so_last_3d[..., :2] * float(OBS_POS_SCALE)
                        rx_alive_last = so_last_3d[..., 8] > 0.5
                        rr_last_sq = (
                            env_radio_range_t.index_select(0, squad_to_env_t)
                            if has_dual_envs
                            else env_radio_range_t
                        )
                        radio_mask_last = RadioChannel.compute_mask(
                            rx_xy_last,
                            rx_alive_last,
                            stream_team_ids_2d,
                            learner_radio_bus,
                            rule_card=gs_last_sq[:, 112:128],
                            radio_range=rr_last_sq,
                        )
                        r_last = agent.vq_radio.receive(h_last, learner_radio_bus.prev_emb, radio_mask_last)
                        r_last = gate_vq_radio_by_team_comms(r_last, buf_self[t_len])
                    _, z_t_last, z_o_last, _ = agent.step_context(h_last, learner_state, radio_vec=r_last)
                    z_soc_last = torch.cat([z_t_last, z_o_last], dim=-1).float()
                    alive_last = (buf_self[t_len, :, 8] > 0.5).unsqueeze(-1)
                    critic_h_last = torch.where(alive_last, h_last.float(), last_alive_h)
                    critic_self_last = torch.where(alive_last, buf_self[t_len].float(), last_alive_self)
                    critic_zsoc_last = torch.where(alive_last, z_soc_last, last_alive_z_social)
                    critic_macro_ctx_last: torch.Tensor | None = None
                    if use_critic_macro_active and last_alive_macro_ctx is not None:
                        z_macro_last: torch.Tensor | None = None
                        if use_macro_mingru_active:
                            z_macro_last, _ = agent.step_macro_context(h_last, learner_state)
                        mc_last_now = _build_macro_ctx_tensor(
                            z_macro=z_macro_last,
                            macro_option=learner_state.macro_option,
                            use_macro_mingru=use_macro_mingru_active,
                            macro_dim=agent.macro_dim,
                            use_macro_manager=use_macro_manager_active,
                            lead_shape=(n_streams,),
                            device=device,
                        )
                        critic_macro_ctx_last = torch.where(alive_last, mc_last_now, last_alive_macro_ctx)
                    if use_critic_map_active and last_cmap_env_t is not None:
                        cm_last_sq = (
                            last_cmap_env_t.index_select(0, squad_to_env_t)
                            if has_dual_envs
                            else last_cmap_env_t
                        )
                        cm_last_t: torch.Tensor | None = cm_last_sq.unsqueeze(1).expand(
                            n_squads, team_size, CRITIC_MAP_DIM
                        ).reshape(n_streams, CRITIC_MAP_DIM)
                    else:
                        cm_last_t = None
                    next_val_t = critic(
                        gs_last_t,
                        critic_h_last,
                        rc_last_t,
                        self_obs=critic_self_last,
                        alive_now=alive_last.float(),
                        z_social=critic_zsoc_last,
                        critic_map_feats=cm_last_t,
                        macro_ctx=critic_macro_ctx_last if use_critic_macro_active else None,
                        armed_nav_feats=(
                            armed_relative_nav_features(buf_self[t_len], buf_nav[t_len])
                            if (armed_relative_nav_active and buf_nav is not None)
                            else None
                        ),
                    ).float()

                if life_value > 0.0:
                    assert buf_alive_after is not None
                    life_value_deaths_t = apply_life_value_cost(buf_rew, buf_alive, buf_alive_after, life_value)
                adv_comp, ret_comp = compute_gae_gpu(
                    buf_rew, buf_val, buf_done, next_val_t, gae_gamma_arg, gae_lambda_arg,
                    combat_alive_next=buf_alive_after if per_agent_termination_active else None,
                )
                if per_agent_termination_active and buf_alive_after is not None:
                    # Manipulation check: the learner deaths whose COMBAT return C1 cut this update.
                    pat_deaths_t = (buf_alive & ~buf_alive_after).sum()

                rew_weights_t = torch.from_numpy(rew_weights_np).to(device)
                ev_vec = _compute_explained_variance_gpu(buf_val, ret_comp, buf_alive, rew_weights_t)
                critic.update_value_norm(ret_comp, buf_alive)
                adv_scalar = (adv_comp * rew_weights_t.view(1, 1, -1)).sum(dim=-1)
                if args.per_side_adv_norm and not all_dual_sp:
                    side_masks_t: tuple[torch.Tensor, ...] = (stream_is_blue_t, ~stream_is_blue_t)
                else:
                    side_masks_t = (all_streams_mask_t,)
                for grp_mask in side_masks_t:
                    sel_f = (buf_alive & grp_mask.unsqueeze(0)).to(torch.float32)
                    cnt = sel_f.sum()
                    denom = cnt.clamp_min(1.0)
                    mean = (adv_scalar * sel_f).sum() / denom
                    var = (((adv_scalar - mean) * sel_f).pow(2).sum() / denom).clamp_min(0.0)
                    normed = (adv_scalar - mean) / (torch.sqrt(var) + 1e-8)
                    adv_scalar = torch.where(grp_mask.unsqueeze(0) & (cnt > 0.0), normed, adv_scalar)

                # Precompute epoch-invariant targets ONCE before ppo_epochs loop (chunked over squads to bound VRAM):
                if ema_agent is not None and ema_chunk_fn is not None and kl_anchor_w > 0.0 and pg_scale > 0.0:
                    assert buf_ema_m is not None and buf_ema_a is not None and buf_ema_s is not None
                    for c_i in range(ema_n_chunks):
                        q_lo = (c_i * n_squads) // ema_n_chunks
                        q_hi = ((c_i + 1) * n_squads) // ema_n_chunks
                        if q_hi <= q_lo:
                            continue
                        s_lo = q_lo * team_size
                        s_hi = q_hi * team_size
                        c_rc_sq = (
                            buf_rc_env[:, squad_to_env_t[q_lo:q_hi]]
                            if has_dual_envs
                            else buf_rc_env[:, q_lo:q_hi]
                        )
                        c_env_dims_sq = (
                            (
                                buf_swm_env_dims_env[:, squad_to_env_t[q_lo:q_hi]]
                                if has_dual_envs
                                else buf_swm_env_dims_env[:, q_lo:q_hi]
                            )
                            if buf_swm_env_dims_env is not None
                            else None
                        )
                        em_l, ea_l, es_l = ema_chunk_fn(
                            buf_self[:t_len, s_lo:s_hi],
                            buf_ray[:, s_lo:s_hi],
                            buf_tok[:t_len, s_lo:s_hi],
                            buf_tmask[:t_len, s_lo:s_hi],
                            c_rc_sq,
                            buf_prev_act[:, s_lo:s_hi],
                            buf_done_prev[:, s_lo:s_hi],
                            chunk_init_state.h_phys[s_lo:s_hi],
                            chunk_init_state.h_social[s_lo:s_hi],
                            chunk_init_state.prev_h[s_lo:s_hi],
                            chunk_init_state.prev_act[s_lo:s_hi],
                            chunk_init_state.has_prev[s_lo:s_hi],
                            buf_nav[:t_len, s_lo:s_hi] if buf_nav is not None else None,
                            buf_radio_prev_emb[:, q_lo:q_hi] if buf_radio_prev_emb is not None else None,
                            buf_radio_mask[:, q_lo:q_hi] if buf_radio_mask is not None else None,
                            chunk_init_state.h_macro[s_lo:s_hi]
                            if (use_macro_mingru_active and chunk_init_state.h_macro is not None)
                            else None,
                            buf_macro_opt[:, s_lo:s_hi] if buf_macro_opt is not None else None,
                            buf_mradio_prev_emb[:, q_lo:q_hi] if buf_mradio_prev_emb is not None else None,
                            buf_mradio_prev_code[:, q_lo:q_hi] if buf_mradio_prev_code is not None else None,
                            buf_mradio_mask[:, q_lo:q_hi] if buf_mradio_mask is not None else None,
                            buf_rst_h_phys[:, s_lo:s_hi] if buf_rst_h_phys is not None else None,
                            buf_rst_h_social[:, s_lo:s_hi] if buf_rst_h_social is not None else None,
                            buf_rst_prev_h[:, s_lo:s_hi] if buf_rst_prev_h is not None else None,
                            buf_rst_has_prev[:, s_lo:s_hi] if buf_rst_has_prev is not None else None,
                            buf_rst_h_macro[:, s_lo:s_hi] if buf_rst_h_macro is not None else None,
                            buf_slam[:, s_lo:s_hi] if buf_slam is not None else None,
                            chunk_init_state.h_spatial_mem[s_lo:s_hi]
                            if (use_spatial_mem_active and chunk_init_state.h_spatial_mem is not None)
                            else None,
                            buf_rst_h_spatial_mem[:, s_lo:s_hi] if buf_rst_h_spatial_mem is not None else None,
                            c_env_dims_sq,
                        )
                        buf_ema_m[:, s_lo:s_hi].copy_(em_l)
                        buf_ema_a[:, s_lo:s_hi].copy_(ea_l)
                        buf_ema_s[:, s_lo:s_hi].copy_(es_l)

                # Precompute frozen teacher targets ONCE per PPO update before ppo_epochs loop
                # in squad-aligned chunks via MinGRUCell.unroll, keeping teacher_state continuous
                # across chunks (including critic warmup so post-warmup update 1 starts in-sync).
                teacher_need_precompute = bool(
                    teacher_agent is not None
                    and teacher_state is not None
                    and (
                        teacher_kl_w > 0.0
                        or teacher_lat_w > 0.0
                        or (
                            pg_scale <= 0.0
                            and not teacher_released
                            and (teacher_kl_coef > 0.0 or teacher_latent_coef > 0.0)
                            and teacher_kl_horizon_frac > 0.0
                        )
                    )
                )
                if teacher_need_precompute:
                    assert (
                        teacher_agent is not None
                        and teacher_state is not None
                        and buf_teacher_m is not None
                        and buf_teacher_a is not None
                        and buf_teacher_s_raw is not None
                        and buf_teacher_h is not None
                    )
                    last_act_oh_full = encode_factored_action(
                        buf_move[t_len - 1],
                        buf_aim[t_len - 1],
                        buf_stance[t_len - 1],
                        dtype=torch.float32,
                        num_aim_deltas=agent_num_aim_deltas,
                    )
                    for c_i in range(teacher_n_chunks):
                        q_lo = (c_i * n_squads) // teacher_n_chunks
                        q_hi = ((c_i + 1) * n_squads) // teacher_n_chunks
                        if q_hi <= q_lo:
                            continue
                        s_lo = q_lo * team_size
                        s_hi = q_hi * team_size
                        c_rc_sq = (
                            buf_rc_env[:, squad_to_env_t[q_lo:q_hi]]
                            if has_dual_envs
                            else buf_rc_env[:, q_lo:q_hi]
                        )
                        c_gs_sq = (
                            buf_gs_env[:, squad_to_env_t[q_lo:q_hi]]
                            if has_dual_envs
                            else buf_gs_env[:, q_lo:q_hi]
                        )
                        c_rr_sq: torch.Tensor | None = None
                        if buf_radio_range_env is not None:
                            c_rr_sq = (
                                buf_radio_range_env[:, squad_to_env_t[q_lo:q_hi]]
                                if has_dual_envs
                                else buf_radio_range_env[:, q_lo:q_hi]
                            )
                        sub_t_state = _slice_teacher_rollout_state(teacher_state, q_lo, q_hi, team_size)
                        tm_l, ta_l, ts_raw, th_seq, nxt_t_state = precompute_teacher_chunk(
                            teacher_agent,
                            sub_t_state,
                            buf_self[:t_len, s_lo:s_hi],
                            buf_ray[:, s_lo:s_hi],
                            buf_tok[:t_len, s_lo:s_hi],
                            buf_tmask[:t_len, s_lo:s_hi],
                            c_rc_sq,
                            buf_prev_act[:, s_lo:s_hi],
                            buf_done_prev[:, s_lo:s_hi],
                            buf_done[:, s_lo:s_hi],
                            team_size=team_size,
                            c_nav=buf_nav[:t_len, s_lo:s_hi] if (teacher_has_nav and buf_nav is not None) else None,
                            c_gs_sq=c_gs_sq,
                            c_team_sq=stream_team_ids_2d[q_lo:q_hi],
                            c_radio_range_sq=c_rr_sq,
                            c_last_act_oh=last_act_oh_full[s_lo:s_hi],
                            amp_ctx=amp_ctx,
                            stages=teacher_chunk_stages,
                        )
                        buf_teacher_m[:, s_lo:s_hi].copy_(tm_l)
                        buf_teacher_a[:, s_lo:s_hi].copy_(ta_l)
                        buf_teacher_s_raw[:, s_lo:s_hi].copy_(ts_raw)
                        buf_teacher_h[:, s_lo:s_hi].copy_(th_seq)
                        _write_teacher_rollout_state_(teacher_state, nxt_t_state, q_lo, q_hi, team_size)
                buf_ghost_tgt: torch.Tensor | None = None
                buf_ghost_val: torch.Tensor | None = None
                buf_swm_tgts: dict[str, torch.Tensor] | None = None
                if run_jepa_this_update:
                    gs_sq_seq = buf_gs_env.index_select(1, squad_to_env_t) if has_dual_envs else buf_gs_env
                    gs_full = (
                        gs_sq_seq.unsqueeze(2)
                        .expand(t_len, n_squads, team_size, GLOBAL_STATE_DIM)
                        .reshape(t_len, n_streams, GLOBAL_STATE_DIM)
                    )
                    if belief_w_f > 0.0 and not getattr(agent.jepa, "strip_ghost", False):
                        buf_ghost_tgt, buf_ghost_val = extract_belief_ghost_targets(
                            gs_full,
                            buf_self[:t_len],
                            buf_tok[:t_len],
                            buf_tmask[:t_len],
                            stream_team_ids_t,
                            team_size=team_size,
                            num_ghosts=agent.num_ghosts,
                        )
                    if use_swm_static and buf_static_tiles_env is not None:
                        buf_swm_tgts = extract_spatial_wm_targets(
                            buf_static_tiles_env,
                            gs_full,
                            buf_self[:t_len],
                            buf_ray[:t_len],
                            buf_tok[:t_len],
                            buf_tmask[:t_len],
                            buf_done,
                            buf_alive,
                            stream_team_ids_t,
                            stream_to_env_t,
                            team_size=team_size,
                            grid_size=spatial_wm_grid_active,
                        )

                buf_ground_tgt: torch.Tensor | None = None
                buf_ground_mask: torch.Tensor | None = None
                buf_r_sum_tgt: torch.Tensor | None = None
                buf_r_sum_val: torch.Tensor | None = None
                if use_vq_radio_active and not critic_only_warmup:
                    buf_ground_tgt, buf_ground_mask = infer_grounding_targets(
                        buf_self[:t_len], buf_tok[:t_len], buf_tmask[:t_len]
                    )
                    if vlm_coach_ground_np is not None:
                        # Coach intents fill only alive agents with no honest target of their own.
                        coach_tgt = torch.from_numpy(vlm_coach_ground_np[:t_len]).to(device)
                        coach_fill = (coach_tgt >= 0) & (~buf_ground_mask) & buf_alive[:t_len]
                        buf_ground_tgt = torch.where(coach_fill, coach_tgt, buf_ground_tgt)
                        buf_ground_mask = buf_ground_mask | coach_fill
                    if radio_rx_heads is not None and buf_radio_mask is not None:
                        buf_r_sum_tgt, buf_r_sum_val = extract_heard_teammate_summary_targets(
                            buf_self[:t_len].view(t_len, n_squads, team_size, SELF_OBS_DIM),
                            buf_tok[:t_len].view(t_len, n_squads, team_size, MAX_TOKENS, TOKEN_DIM),
                            buf_tmask[:t_len].view(t_len, n_squads, team_size, MAX_TOKENS),
                            buf_radio_mask,
                        )
                if vlm_coach_ground_np is not None:
                    vlm_coach_ground_np.fill(-1)

                buf_act_oh: torch.Tensor | None = None
                buf_cap_sem_gpu: torch.Tensor | None = None
                buf_sem_ok_gpu: torch.Tensor | None = None
                if sem_active_static and not critic_only_warmup:
                    assert pin_cap is not None and buf_cap_gpu is not None
                    buf_act_oh = encode_factored_action(
                        buf_move,
                        buf_aim,
                        buf_stance,
                        dtype=torch.float32,
                        num_aim_deltas=agent_num_aim_deltas,
                    )
                    buf_cap_gpu.copy_(pin_cap, non_blocking=True)
                    sem_ok = (buf_cap_gpu >= 0) & buf_alive
                    if k_sem > 1:
                        sem_ok[t_len - k_sem + 1 :] = False
                        for j in range(k_sem - 1):
                            sem_ok[: t_len - j - 1] &= (~buf_done[j : t_len - 1]) & buf_alive[j + 1 : t_len]
                    n_sem_starts = t_len - k_sem + 1
                    buf_cap_sem_gpu = buf_cap_gpu[:n_sem_starts].clamp_min(0)
                    buf_sem_ok_gpu = sem_ok[:n_sem_starts]

                aux_win: dict[str, torch.Tensor] | None = None
                if (
                    macro_aux_ring is not None
                    and buf_h_det is not None
                    and buf_h_macro_in is not None
                    and not critic_only_warmup
                ):
                    aux_win = macro_aux_ring.build_aligned_window(
                        buf_h_det,
                        buf_h_macro_in,
                        buf_done_prev,
                        buf_done,
                        buf_alive,
                        cur_rst_h_macro=buf_rst_h_macro,
                    )

            phase_timer.mark("ppo_setup")
            if buf_raw_winner_gpu is not None and buf_raw_winner_np is not None:
                buf_raw_winner_gpu.copy_(torch.from_numpy(buf_raw_winner_np), non_blocking=True)
            if buf_raw_reason_gpu is not None and buf_raw_reason_np is not None:
                buf_raw_reason_gpu.copy_(torch.from_numpy(buf_raw_reason_np), non_blocking=True)

            # Precompute HorizonPyramid targets, episode-segment walkable masks, and foveal targets
            # ONCE per update instead of rebuilding per minibatch x epoch (eliminates 16x work and
            # (T, E, 128, 128) float32 transients inside the minibatch loop).
            upd_pyr_targets_sq: HorizonPyramidTargets | None = None
            upd_fov_tgt: torch.Tensor | None = None
            upd_fov_val: torch.Tensor | None = None
            if (
                use_horizon_pyramid_active
                and agent.horizon_pyramid_decoders is not None
                and pyramid_aux_coef > 0.0
                and not critic_only_warmup
            ):
                all_done_sq = buf_done.view(t_len, n_squads, team_size).any(dim=-1)
                if has_dual_envs:
                    all_gs_pre = buf_gs_env[:, squad_to_env_t]
                    all_last_gs = last_gs_env_t[squad_to_env_t]
                    all_term_gs = buf_term_gs_env[:, squad_to_env_t] if buf_term_gs_env is not None else None
                    all_raw_w = buf_raw_winner_gpu[:, squad_to_env_t] if buf_raw_winner_gpu is not None else None
                    all_raw_r = buf_raw_reason_gpu[:, squad_to_env_t] if buf_raw_reason_gpu is not None else None
                    all_dims = buf_swm_env_dims_env[:, squad_to_env_t] if buf_swm_env_dims_env is not None else None
                else:
                    all_gs_pre = buf_gs_env
                    all_last_gs = last_gs_env_t
                    all_term_gs = buf_term_gs_env
                    all_raw_w = buf_raw_winner_gpu
                    all_raw_r = buf_raw_reason_gpu
                    all_dims = buf_swm_env_dims_env
                all_post_gs = assemble_post_step_global_state(
                    all_gs_pre, all_last_gs, all_done_sq, all_term_gs
                )
                all_ms_norm: float | torch.Tensor = (
                    (all_dims / float(OBS_POS_SCALE)).clamp_min(1.0) if all_dims is not None else 1.0
                )
                if buf_static_tiles_env is not None:
                    if has_dual_envs:
                        env_done_for_tiles = torch.zeros((t_len, n_envs), dtype=torch.int32, device=device)
                        env_done_for_tiles.index_add_(1, squad_to_env_t, all_done_sq.to(torch.int32))
                        upd_walk_mask_env = build_episode_walkable_mask(
                            buf_static_tiles_env,
                            env_done_for_tiles > 0,
                            grid_size=agent.pyramid_grid_size,
                            logical_dims=(
                                buf_swm_env_dims_env.clamp_min(float(OBS_POS_SCALE)).round().long()
                                if buf_swm_env_dims_env is not None
                                else int(OBS_POS_SCALE)
                            ),
                        )
                        upd_walk_mask: torch.Tensor | None = upd_walk_mask_env[:, squad_to_env_t]
                    else:
                        upd_walk_mask = build_episode_walkable_mask(
                            buf_static_tiles_env,
                            all_done_sq,
                            grid_size=agent.pyramid_grid_size,
                            logical_dims=(
                                (all_ms_norm * float(OBS_POS_SCALE)).round().long()
                                if isinstance(all_ms_norm, torch.Tensor)
                                else int(round(float(all_ms_norm) * float(OBS_POS_SCALE)))
                            ),
                        )
                else:
                    upd_walk_mask = None
                upd_pyr_targets_sq = build_horizon_pyramid_targets(
                    all_post_gs,
                    all_done_sq,
                    squad_team_t,
                    team_size,
                    map_size_norm=all_ms_norm,
                    grid_size=agent.pyramid_grid_size,
                    raw_winner_seq=all_raw_w,
                    raw_reason_seq=all_raw_r,
                    walkable_mask=upd_walk_mask,
                    censored_tail=True,
                )
                upd_fov_tgt, upd_fov_val = compute_foveal_enemy_targets(
                    all_post_gs,
                    buf_self[:t_len],
                    all_done_sq,
                    squad_team_t,
                    team_size,
                    post_step_gs=True,
                )
            pyr_grad_scale_cur = (
                0.0
                if (pyramid_warmup_frac > 0.0 and frac < pyramid_warmup_frac)
                else pyramid_grad_scale
            )
            # ---- 3. MAPPO + CTDE + Mini-JEPA Minibatch Updates (Sequence-Preserving) ----
            if not critic_only_warmup:
                agent.train()
            critic.train()
            pg_scale_t.fill_(pg_scale)
            ent_coef_t.fill_(ent_coef)
            util_bc_coef_t.fill_(0.0 if critic_only_warmup else util_bc_coef_cur)
            callout_bc_coef_t.fill_(0.0 if critic_only_warmup else callout_bc_coef_cur)
            magnet_w_t.fill_(kl_anchor_w if pg_scale > 0.0 else 0.0)
            teacher_kl_w_t.fill_(teacher_kl_w if pg_scale > 0.0 else 0.0)
            teacher_lat_w_t.fill_(teacher_lat_w if pg_scale > 0.0 else 0.0)
            if agent_num_aim_deltas == NUM_AIM_DELTAS_FINE:
                prior_aim_anneal_alpha = (
                    min(
                        1.0,
                        max(0.0, float(pg_steps_elapsed) / float(prior_aim_anneal_steps_resolved)),
                    )
                    if (upgraded_fine_aim_from_legacy and prior_aim_anneal_steps_resolved > 0)
                    else 1.0
                )
                prior_aim_logits_t.copy_(
                    torch.tensor(
                        prior_aim_log_probs_schedule(
                            pg_steps_elapsed,
                            num_aim_deltas=agent_num_aim_deltas,
                            anneal_steps=prior_aim_anneal_steps_resolved,
                            upgraded_from_legacy=upgraded_fine_aim_from_legacy,
                        ),
                        dtype=torch.float32,
                    )
                )
            else:
                prior_aim_anneal_alpha = 1.0
            if agent_num_stance_acts >= NUM_STANCE_ACTS_CQB:
                prior_stance_anneal_alpha = (
                    min(
                        1.0,
                        max(0.0, float(pg_steps_elapsed) / float(prior_stance_anneal_steps_resolved)),
                    )
                    if (upgraded_cqb_stance_from_legacy and prior_stance_anneal_steps_resolved > 0)
                    else 1.0
                )
                prior_stance_logits_t.copy_(
                    torch.tensor(
                        prior_stance_log_probs_schedule(
                            pg_steps_elapsed,
                            num_stance_acts=agent_num_stance_acts,
                            anneal_steps=prior_stance_anneal_steps_resolved,
                            upgraded_from_legacy=upgraded_cqb_stance_from_legacy,
                            src_num_stance_acts=upgraded_stance_src_num,
                        ),
                        dtype=torch.float32,
                    )
                )
            else:
                prior_stance_anneal_alpha = 1.0
            if critic_only_warmup:
                sem_coef_t.fill_(0.0)
                jepa_coef_t.fill_(0.0)
                radio_coef_t.fill_(0.0)
                radio_rx_coef_t.fill_(0.0)
            else:
                sem_coef_t.fill_(sem_coef_eff)
                jepa_coef_t.fill_(float(jepa_coef_eff))
                radio_coef_t.fill_(float(radio_coef))
                radio_rx_coef_t.fill_(float(radio_rx_coef) if radio_rx_heads is not None else 0.0)

            acc_metrics.zero_()
            acc_gn.zero_()
            acc_dpo.zero_()
            lp_consistency_t.zero_()
            acc_kl_last_epoch.zero_()
            mb_count = 0
            mb_last_epoch_count = 0
            dpo_count = 0
            revive_cursor = 0

            for _epoch in range(args.ppo_epochs):
                if use_squad_grouped_mb:
                    assert ag_offsets_t is not None and squad_perm is not None
                    if (
                        blue_squad_perm is not None
                        and red_squad_perm is not None
                        and blue_squad_perm.size >= n_mb
                        and red_squad_perm.size >= n_mb
                    ):
                        # Side-stratified squad-grouped minibatches: every minibatch gets exact
                        # 50/50 Blue/Red balance while keeping each squad's team_size agents grouped for radio.
                        rng.shuffle(blue_squad_perm)
                        rng.shuffle(red_squad_perm)
                        b_splits = np.array_split(blue_squad_perm, n_mb)
                        r_splits = np.array_split(red_squad_perm, n_mb)
                        mb_env_splits = [
                            torch.from_numpy(np.concatenate([bs, rs])).to(device, non_blocking=True)
                            for bs, rs in zip(b_splits, reversed(r_splits))
                        ]
                    else:
                        rng.shuffle(squad_perm)
                        squad_perm_t = torch.from_numpy(squad_perm).to(device, non_blocking=True)
                        mb_env_splits = list(torch.tensor_split(squad_perm_t, n_mb))
                    mb_iter = [
                        (mb_envs_t, (mb_envs_t[:, None] * team_size + ag_offsets_t).reshape(-1))
                        for mb_envs_t in mb_env_splits
                        if mb_envs_t.numel() > 0
                    ]
                else:
                    rng.shuffle(stream_perm)
                    stream_perm_t = torch.from_numpy(stream_perm).to(device, non_blocking=True)
                    mb_splits = torch.tensor_split(stream_perm_t, n_mb)
                    mb_iter = [(None, mb_idx_t) for mb_idx_t in mb_splits if mb_idx_t.numel() > 0]

                for mb_i, (mb_envs_t, mb_idx_t) in enumerate(mb_iter):
                    phase_timer.mark("ppo_mb_gather")
                    if critic_only_warmup:
                        phase_timer.mark("ppo_critic_warmup")
                        assert (
                            buf_critic_h is not None
                            and buf_critic_self is not None
                            and buf_critic_z_social is not None
                        )
                        mb_env_idx_t = stream_to_env_t[mb_idx_t]
                        mb_rc = buf_rc_env[:, mb_env_idx_t]
                        mb_gs = buf_gs_env[:, mb_env_idx_t]
                        mb_h_c = buf_critic_h[:, mb_idx_t]
                        mb_self_c = buf_critic_self[:, mb_idx_t]
                        mb_zsoc_c = buf_critic_z_social[:, mb_idx_t]
                        mb_ret = ret_comp[:, mb_idx_t]
                        mb_alive = buf_alive[:, mb_idx_t]
                        mb_cmap = buf_cmap_env[:, mb_env_idx_t] if buf_cmap_env is not None else None
                        mb_mc_c = buf_critic_macro_ctx[:, mb_idx_t] if buf_critic_macro_ctx is not None else None

                        loss, v_loss_det = _critic_warmup_fwd_loss_impl(
                            mb_gs,
                            mb_h_c,
                            mb_rc,
                            mb_self_c,
                            mb_zsoc_c,
                            mb_ret,
                            mb_alive,
                            critic_comp_weights_t,
                            mb_cmap=mb_cmap,
                            mb_macro_ctx_critic=mb_mc_c,
                            mb_armed_nav=(
                                armed_relative_nav_features(
                                    buf_self[: mb_ret.shape[0], mb_idx_t], buf_nav[: mb_ret.shape[0], mb_idx_t]
                                )
                                if (armed_relative_nav_active and buf_nav is not None)
                                else None
                            ),
                        )
                        acc_metrics[1].add_(v_loss_det)
                        mb_count += 1

                        optimizer.zero_grad(set_to_none=True)
                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            gn_vec = clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            gn_vec = clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                            optimizer.step()
                        if n_clip_groups > 0:
                            acc_gn.add_(gn_vec)
                        continue

                    mb_env_idx_t = stream_to_env_t[mb_idx_t]
                    mb_self = buf_self[:t_len, mb_idx_t]
                    mb_ray = buf_ray[:, mb_idx_t]
                    mb_tok = buf_tok[:t_len, mb_idx_t]
                    mb_tmask = buf_tmask[:t_len, mb_idx_t]
                    mb_rc = buf_rc_env[:, mb_env_idx_t]
                    mb_gs = buf_gs_env[:, mb_env_idx_t]
                    mb_prev_act = buf_prev_act[:, mb_idx_t]
                    mb_move = buf_move[:, mb_idx_t]
                    mb_aim = buf_aim[:, mb_idx_t]
                    mb_stance = buf_stance[:, mb_idx_t]
                    mb_old_lp = buf_logp[:, mb_idx_t]
                    mb_ret = ret_comp[:, mb_idx_t]
                    mb_adv = adv_scalar[:, mb_idx_t]
                    mb_done = buf_done[:, mb_idx_t]
                    mb_done_prev = buf_done_prev[:, mb_idx_t]
                    mb_alive = buf_alive[:, mb_idx_t]

                    init_h_phys = chunk_init_state.h_phys[mb_idx_t]
                    init_h_social = chunk_init_state.h_social[mb_idx_t]
                    init_prev_h = chunk_init_state.prev_h[mb_idx_t]
                    init_prev_act = chunk_init_state.prev_act[mb_idx_t]
                    init_has_prev = chunk_init_state.has_prev[mb_idx_t]
                    mb_init_critic_h = chunk_init_critic_h[mb_idx_t]
                    mb_init_critic_self = chunk_init_critic_self[mb_idx_t]
                    mb_init_critic_z_social = chunk_init_critic_z_social[mb_idx_t]
                    mb_init_critic_macro_ctx = (
                        chunk_init_critic_macro_ctx[mb_idx_t]
                        if (use_critic_macro_active and chunk_init_critic_macro_ctx is not None)
                        else None
                    )

                    mb_ema_m = buf_ema_m[:, mb_idx_t] if buf_ema_m is not None else None
                    mb_ema_a = buf_ema_a[:, mb_idx_t] if buf_ema_a is not None else None
                    mb_ema_s = buf_ema_s[:, mb_idx_t] if buf_ema_s is not None else None
                    mb_ghost_tgt = buf_ghost_tgt[:, mb_idx_t] if buf_ghost_tgt is not None else None
                    mb_ghost_val = buf_ghost_val[:, mb_idx_t] if buf_ghost_val is not None else None
                    mb_act_oh = buf_act_oh[:, mb_idx_t] if buf_act_oh is not None else None
                    mb_cap_sem = buf_cap_sem_gpu[:, mb_idx_t] if buf_cap_sem_gpu is not None else None
                    mb_sem_ok = buf_sem_ok_gpu[:, mb_idx_t] if buf_sem_ok_gpu is not None else None
                    mb_r_prev = (
                        buf_radio_prev_emb[:, mb_envs_t]
                        if (buf_radio_prev_emb is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_r_mask = (
                        buf_radio_mask[:, mb_envs_t]
                        if (buf_radio_mask is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_ground_tgt = buf_ground_tgt[:, mb_idx_t] if buf_ground_tgt is not None else None
                    mb_ground_mask = buf_ground_mask[:, mb_idx_t] if buf_ground_mask is not None else None
                    mb_r_sum_tgt = (
                        buf_r_sum_tgt[:, mb_envs_t]
                        if (buf_r_sum_tgt is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_r_sum_val = (
                        buf_r_sum_val[:, mb_envs_t]
                        if (buf_r_sum_val is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_nav = buf_nav[:t_len, mb_idx_t] if (use_nav_obs_active and buf_nav is not None) else None
                    mb_audio = buf_audio[:t_len, mb_idx_t] if (use_audio_stem_active and buf_audio is not None) else None
                    mb_vis = buf_vis[:t_len, mb_idx_t] if (use_pixel_stem_active and buf_vis is not None) else None
                    init_latched_vis_tokens = (
                        chunk_init_state.latched_vis_tokens[mb_idx_t]
                        if (use_pixel_stem_active and chunk_init_state.latched_vis_tokens is not None)
                        else None
                    )
                    init_latched_vis_valid = (
                        chunk_init_state.latched_vis_valid[mb_idx_t]
                        if (use_pixel_stem_active and chunk_init_state.latched_vis_valid is not None)
                        else None
                    )
                    init_vis_tick = (
                        chunk_init_state.vis_tick[mb_idx_t]
                        if (use_pixel_stem_active and chunk_init_state.vis_tick is not None)
                        else None
                    )
                    mb_vis_agent_slots = (mb_idx_t % team_size) if use_pixel_stem_active else None
                    mb_cmap = buf_cmap_env[:, mb_env_idx_t] if buf_cmap_env is not None else None
                    mb_teacher_m = buf_teacher_m[:, mb_idx_t] if buf_teacher_m is not None else None
                    mb_teacher_a = buf_teacher_a[:, mb_idx_t] if buf_teacher_a is not None else None
                    mb_teacher_s_raw = buf_teacher_s_raw[:, mb_idx_t] if buf_teacher_s_raw is not None else None
                    mb_teacher_h = buf_teacher_h[:, mb_idx_t] if buf_teacher_h is not None else None
                    init_h_macro = (
                        chunk_init_state.h_macro[mb_idx_t]
                        if (use_macro_mingru_active and chunk_init_state.h_macro is not None)
                        else None
                    )
                    mb_macro_opt = buf_macro_opt[:, mb_idx_t] if buf_macro_opt is not None else None
                    mb_mr_prev_emb = (
                        buf_mradio_prev_emb[:, mb_envs_t]
                        if (buf_mradio_prev_emb is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_mr_prev_code = (
                        buf_mradio_prev_code[:, mb_envs_t]
                        if (buf_mradio_prev_code is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_mr_mask = (
                        buf_mradio_mask[:, mb_envs_t]
                        if (buf_mradio_mask is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_mr_latch_src = (
                        buf_mradio_latch_src[:, mb_envs_t]
                        if (buf_mradio_latch_src is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_squad_teams = (
                        squad_team_t[mb_envs_t]
                        if ((use_macro_mingru_active or use_horizon_pyramid_active) and mb_envs_t is not None)
                        else None
                    )
                    mb_pyr_targets: HorizonPyramidTargets | None = (
                        slice_horizon_pyramid_targets(upd_pyr_targets_sq, mb_envs_t)
                        if (upd_pyr_targets_sq is not None and mb_envs_t is not None)
                        else None
                    )
                    mb_foveal_targets: tuple[torch.Tensor, torch.Tensor] | None = (
                        (upd_fov_tgt[:, mb_idx_t], upd_fov_val[:, mb_idx_t])
                        if (upd_fov_tgt is not None and upd_fov_val is not None)
                        else None
                    )
                    mb_rst_h_phys = buf_rst_h_phys[:, mb_idx_t] if buf_rst_h_phys is not None else None
                    mb_rst_h_social = buf_rst_h_social[:, mb_idx_t] if buf_rst_h_social is not None else None
                    mb_rst_prev_h = buf_rst_prev_h[:, mb_idx_t] if buf_rst_prev_h is not None else None
                    mb_rst_has_prev = buf_rst_has_prev[:, mb_idx_t] if buf_rst_has_prev is not None else None
                    mb_rst_h_macro = buf_rst_h_macro[:, mb_idx_t] if buf_rst_h_macro is not None else None
                    mb_slam_u8 = buf_slam[:, mb_idx_t] if buf_slam is not None else None
                    init_h_spatial_mem = (
                        chunk_init_state.h_spatial_mem[mb_idx_t]
                        if (use_spatial_mem_active and chunk_init_state.h_spatial_mem is not None)
                        else None
                    )
                    mb_rst_h_spatial_mem = (
                        buf_rst_h_spatial_mem[:, mb_idx_t] if buf_rst_h_spatial_mem is not None else None
                    )
                    if aux_win is not None:
                        mb_aux_h_det = aux_win["h_det"][:, mb_idx_t]
                        mb_aux_init_hm = aux_win["init_h_macro"][mb_idx_t]
                        mb_aux_done_prev = aux_win["done_prev"][:, mb_idx_t]
                        mb_aux_done_span = aux_win["done_span"][:, mb_idx_t]
                        mb_aux_alive = aux_win["alive"][:, mb_idx_t]
                        mb_aux_valid = aux_win["valid"][:, mb_idx_t]
                        mb_aux_rst_hm = aux_win["rst_h_macro"][:, mb_idx_t]
                    else:
                        mb_aux_h_det = None
                        mb_aux_init_hm = None
                        mb_aux_done_prev = None
                        mb_aux_done_span = None
                        mb_aux_alive = None
                        mb_aux_valid = None
                        mb_aux_rst_hm = None
                    mb_swm_env_dims = (
                        buf_swm_env_dims_env[:, mb_env_idx_t]
                        if buf_swm_env_dims_env is not None
                        else None
                    )
                    if buf_swm_tgts is not None:
                        mb_swm_occ_idx = buf_swm_tgts["occ_cell_idx"][:, mb_idx_t]
                        mb_swm_occ_mask = buf_swm_tgts["occ_enemy_mask"][:, mb_idx_t]
                        mb_swm_solid = buf_swm_tgts["solid_mask"][:, mb_idx_t]
                        mb_swm_clear_fov = buf_swm_tgts["clear_fov_mask"][:, mb_idx_t]
                        mb_swm_afford = buf_swm_tgts["afford_blocked_8dir"][:, mb_idx_t]
                        mb_swm_los = buf_swm_tgts["in_enemy_los"][:, mb_idx_t]
                        mb_swm_see_k = buf_swm_tgts["see_enemy_k"][:, mb_idx_t]
                        mb_swm_see_val = buf_swm_tgts["see_valid_k"][:, mb_idx_t]
                        mb_swm_cell_sf = buf_swm_tgts["cell_static_env"][:, mb_env_idx_t]
                    else:
                        mb_swm_occ_idx = None
                        mb_swm_occ_mask = None
                        mb_swm_solid = None
                        mb_swm_clear_fov = None
                        mb_swm_afford = None
                        mb_swm_los = None
                        mb_swm_see_k = None
                        mb_swm_see_val = None
                        mb_swm_cell_sf = None
                    phase_timer.mark("ppo_fwd")
                    active_ppo_fn = ppo_fwd_loss_fn if run_jepa_this_update else ppo_fwd_loss_nojepa_fn

                    if compile_active:
                        torch.compiler.cudagraph_mark_step_begin()
                    fwd_out = active_ppo_fn(
                        mb_self,
                        mb_ray,
                        mb_tok,
                        mb_tmask,
                        mb_rc,
                        mb_gs,
                        mb_prev_act,
                        mb_move,
                        mb_aim,
                        mb_stance,
                        mb_old_lp,
                        mb_ret,
                        mb_adv,
                        mb_done,
                        mb_done_prev,
                        mb_alive,
                        init_h_phys,
                        init_h_social,
                        init_prev_h,
                        init_prev_act,
                        init_has_prev,
                        mb_init_critic_h,
                        mb_init_critic_self,
                        mb_init_critic_z_social,
                        pg_scale_t,
                        ent_coef_t,
                        magnet_w_t,
                        sem_coef_t,
                        jepa_coef_t,
                        radio_coef_t,
                        radio_rx_coef_t,
                        critic_comp_weights_t,
                        prior_aim_logits_t,
                        prior_stance_logits_t,
                        mb_ema_m,
                        mb_ema_a,
                        mb_ema_s,
                        mb_ghost_tgt,
                        mb_ghost_val,
                        mb_act_oh,
                        mb_cap_sem,
                        mb_sem_ok,
                        mb_r_prev,
                        mb_r_mask,
                        mb_ground_tgt,
                        mb_ground_mask,
                        mb_r_sum_tgt,
                        mb_r_sum_val,
                        mb_nav,
                        mb_cmap,
                        init_h_macro,
                        mb_macro_opt,
                        mb_mr_prev_emb,
                        mb_mr_prev_code,
                        mb_mr_mask,
                        mb_mr_latch_src,
                        mb_squad_teams,
                        mb_rst_h_phys,
                        mb_rst_h_social,
                        mb_rst_prev_h,
                        mb_rst_has_prev,
                        mb_rst_h_macro,
                        teacher_kl_w_t if has_teacher else None,
                        teacher_lat_w_t if has_teacher else None,
                        mb_teacher_m,
                        mb_teacher_a,
                        mb_teacher_s_raw,
                        mb_teacher_h,
                        mb_audio,
                        mb_vis,
                        init_latched_vis_tokens,
                        init_latched_vis_valid,
                        init_vis_tick,
                        mb_vis_agent_slots,
                        mb_swm_occ_idx,
                        mb_swm_occ_mask,
                        mb_swm_solid,
                        mb_swm_clear_fov,
                        mb_swm_afford,
                        mb_swm_los,
                        mb_swm_see_k,
                        mb_swm_see_val,
                        mb_swm_cell_sf,
                        mb_swm_env_dims,
                        mb_init_critic_macro_ctx,
                        mb_slam_u8,
                        init_h_spatial_mem,
                        mb_rst_h_spatial_mem,
                        mb_aux_h_det,
                        mb_aux_init_hm,
                        mb_aux_done_prev,
                        mb_aux_done_span,
                        mb_aux_alive,
                        mb_aux_valid,
                        mb_aux_rst_hm,
                        buf_callout[:, mb_idx_t] if (use_callout_head_active and buf_callout is not None) else None,
                        buf_callout_mask[:, mb_idx_t] if (use_callout_head_active and buf_callout_mask is not None) else None,
                        buf_util_bc_mask[:, mb_idx_t] if (use_util_bc_static and buf_util_bc_mask is not None) else None,
                        util_bc_coef_t if use_util_bc_static else None,
                        buf_callout_bc_tgt[:, mb_idx_t] if (use_callout_bc_static and buf_callout_bc_tgt is not None) else None,
                        callout_bc_coef_t if use_callout_bc_static else None,
                        mb_pyr_targets,
                        pyr_grad_scale_cur,
                        mb_foveal_targets,
                        (_epoch == args.ppo_epochs - 1 and mb_i == len(mb_iter) - 1),
                    )
                    if use_vq_radio_active:
                        loss, metrics_vec, tx_z_e = fwd_out
                    else:
                        loss, metrics_vec = fwd_out
                        tx_z_e = None

                    # Copy tx_z_e out of potential CUDA-graph storage before next replay.
                    if (
                        use_vq_radio_active
                        and tx_z_e is not None
                        and _epoch == args.ppo_epochs - 1
                        and revive_ze_buf is not None
                        and revive_alive_buf is not None
                    ):
                        z_flat = tx_z_e.reshape(-1, VQ_CODE_DIM)
                        n_el = z_flat.shape[0]
                        revive_ze_buf[revive_cursor : revive_cursor + n_el].copy_(z_flat)
                        revive_alive_buf[revive_cursor : revive_cursor + n_el].copy_(mb_alive.reshape(-1))
                        revive_cursor += n_el

                    # Keep LDCB DPO eager outside compiled ppo_fwd_loss_fn (zero host syncs).
                    if ldcb is not None and pg_scale > 0.0 and mb_i == 0 and len(ldcb.buffer) > 0:
                        ldcb_loss, dpo_info = ldcb.dpo_loss(agent, return_tensors=True)
                        loss = loss + pg_scale_t * float(args.ldcb_coef) * ldcb_loss
                        if dpo_info:
                            acc_dpo[0].add_(dpo_info["dpo_margin"].detach().float())
                            acc_dpo[1].add_(dpo_info["dpo_pref_acc"].detach().float())
                            dpo_count += 1

                    if _epoch == 0 and mb_i == 0:
                        lp_consistency_t.copy_(metrics_vec[8])
                    if _epoch == args.ppo_epochs - 1:
                        acc_kl_last_epoch.add_(metrics_vec[6])
                        mb_last_epoch_count += 1
                    acc_metrics.add_(metrics_vec)
                    mb_count += 1

                    phase_timer.mark("ppo_bwd_step")
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        gn_vec = clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        gn_vec = clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        optimizer.step()
                    if n_clip_groups > 0:
                        acc_gn.add_(gn_vec)

            phase_timer.mark("post_ppo_aux_replay")
            if macro_aux_ring is not None and buf_h_det is not None and buf_h_macro_in is not None:
                macro_aux_ring.push_chunk(
                    buf_h_det,
                    buf_h_macro_in,
                    buf_done_prev,
                    buf_done,
                    buf_alive,
                    cur_rst_h_macro=buf_rst_h_macro,
                )

            # Episode-atomic GPU SMDP Macro Manager PPO update (flushed strictly on completed episodes)
            smdp_stats: dict[str, float] | None = None
            cf_aux_loss_val: float | None = None
            if (
                record_smdp
                and gpu_macro_buffer is not None
                and active_smdp_mgr is not None
            ):
                run_cf_aux = bool(
                    use_macro_cf_active
                    and active_cf_planner is not None
                    and getattr(agent, "macro_cf_decoders", None) is not None
                    and cf_aux_coef > 0.0
                )
                smdp_loss, smdp_stats = gpu_macro_buffer.compute_smdp_ppo_loss(
                    active_smdp_mgr,
                    device,
                    macro_mingru=smdp_macro_mingru,
                    macro_mingru_grad_scale=macro_mingru_grad_scale,
                    cf_planner=active_cf_planner if use_macro_cf_active else None,
                    cf_grad_scale=cf_grad_scale,
                    clip_eps=float(args.clip_coef),
                    vtrace_c=1.0,
                    ent_coef=max(float(ent_coef), 0.005),
                    diversity_coef=0.0,
                    min_batch_size=4,
                    clear=(not run_cf_aux),
                )
                if smdp_stats["n_macro_steps"] > 0.0:
                    smdp_total = pg_scale_t * float(smdp_ppo_coef_active) * smdp_loss
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(smdp_total).backward()
                        scaler.unscale_(optimizer)
                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        smdp_total.backward()
                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        optimizer.step()
                if run_cf_aux and smdp_stats["n_macro_steps"] > 0.0:
                    cf_batch = gpu_macro_buffer.sample_counterfactual_batch(device, clear=True)
                    if cf_batch is not None and agent.macro_cf_decoders is not None and agent.macro_cf_planner is not None:
                        n_cf = int(cf_batch["cf_in"].shape[0])
                        # Balanced tensor_split prevents 1-sample tail spikes on Kendall log_vars.
                        n_cf_mb = (
                            1
                            if n_cf < 32
                            else min(8, max(1, math.ceil(n_cf / cf_minibatch_size)), n_cf // 16)
                        )
                        cf_loss_wsum = 0.0
                        cf_m_wsum: dict[str, float] = {}
                        cf_m_wcnt: dict[str, float] = {}
                        cf_total_seen = 0.0
                        cf_steps_taken = 0
                        for _cf_ep in range(cf_epochs):
                            cf_perm = torch.randperm(n_cf, device=device)
                            for mb_idx in torch.tensor_split(cf_perm, n_cf_mb):
                                mb_n = int(mb_idx.numel())
                                if mb_n == 0:
                                    continue
                                cf_loss_t, cf_m = agent.macro_cf_decoders.compute_loss(
                                    agent.macro_cf_planner,
                                    cf_batch["cf_in"].index_select(0, mb_idx),
                                    cf_batch["is_red"].index_select(0, mb_idx),
                                    cf_batch["action"].index_select(0, mb_idx),
                                    cf_batch["smdp_return"].index_select(0, mb_idx),
                                    cf_batch["term_win"].index_select(0, mb_idx),
                                    cf_batch["term_win_valid"].index_select(0, mb_idx),
                                    cf_batch["opp_intent"].index_select(0, mb_idx),
                                    cf_batch["opp_intent_valid"].index_select(0, mb_idx),
                                    cf_batch["fut_in"].index_select(0, mb_idx),
                                    cf_batch["fut_opt"].index_select(0, mb_idx),
                                    cf_batch["fut_valid"].index_select(0, mb_idx),
                                    cf_batch["fut_site_maj"].index_select(0, mb_idx),
                                    cf_batch["fut_site_maj_valid"].index_select(0, mb_idx),
                                    grad_scale=cf_grad_scale,
                                    macro_mingru=smdp_macro_mingru,
                                    h_det=(
                                        cf_batch["h_det"].index_select(0, mb_idx)
                                        if "h_det" in cf_batch
                                        else None
                                    ),
                                    h_macro_prev=(
                                        cf_batch["h_macro_prev"].index_select(0, mb_idx)
                                        if "h_macro_prev" in cf_batch
                                        else None
                                    ),
                                    z_macro_offset=gpu_macro_buffer.cf_z_macro_offset,
                                    return_metrics=True,
                                )
                                cf_total_seen += float(mb_n)
                                cf_loss_wsum += float(cf_loss_t.detach().item()) * float(mb_n)
                                for mk, mv in cf_m.items():
                                    if mk == "cf_n":
                                        continue
                                    cf_m_wsum[mk] = cf_m_wsum.get(mk, 0.0) + float(mv) * float(mb_n)
                                    cf_m_wcnt[mk] = cf_m_wcnt.get(mk, 0.0) + float(mb_n)
                                if cf_loss_t.requires_grad:
                                    cf_scaled = float(cf_aux_coef) * cf_loss_t
                                    optimizer.zero_grad(set_to_none=True)
                                    if scaler.is_enabled():
                                        scaler.scale(cf_scaled).backward()
                                        scaler.unscale_(optimizer)
                                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                                        scaler.step(optimizer)
                                        scaler.update()
                                    else:
                                        cf_scaled.backward()
                                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                                        optimizer.step()
                                    cf_steps_taken += 1
                        if cf_total_seen > 0.0:
                            cf_aux_loss_val = cf_loss_wsum / cf_total_seen
                            last_cf_metrics.clear()
                            for mk, msum in cf_m_wsum.items():
                                last_cf_metrics[mk] = msum / max(cf_m_wcnt[mk], 1.0)
                            last_cf_metrics["cf_n"] = float(n_cf)
                            last_cf_metrics["cf_steps"] = float(cf_steps_taken)
                            sr_all = cf_batch["smdp_return"].detach().float()
                            last_cf_metrics["cf_ret_mean"] = float(sr_all.mean().item())
                            last_cf_metrics["cf_ret_std"] = float(sr_all.std(unbiased=False).item())
                            last_cf_metrics["cf_ret_min"] = float(sr_all.min().item())
                            last_cf_metrics["cf_ret_max"] = float(sr_all.max().item())

            if critic_only_warmup and update == warmup_u:
                buf_critic_h = None
                buf_critic_self = None
                buf_critic_z_social = None
                buf_critic_macro_ctx = None

            # Continual Transfer Slice CT-5: Periodic pure-device WorldReplayBank consolidation
            # (25% cadence by default: every 4th PPO update) + soft 1.25x row-norm hinge penalty.
            replay_ran_this_update = False
            replay_stats: dict[str, Any] | None = None
            m_row_norm_hinge: float | None = None
            do_replay_this_update = (
                replay_bank is not None
                and replay_consolidation_coef > 0.0
                and pg_scale > 0.0
                and (update % replay_consolidation_every == 0)
            )
            if do_replay_this_update:
                assert replay_bank is not None
                replay_loss_raw, replay_stats = compute_replay_consolidation_loss(
                    agent,
                    replay_bank,
                    batch_size=replay_batch_size,
                    ctx_align_coef=ctx_align_coef,
                    device=device,
                )
                replay_total_loss = float(replay_consolidation_coef) * replay_loss_raw
                if row_norm_reg is not None and row_norm_hinge_coef > 0.0:
                    hinge_t = row_norm_reg.loss(plasticity_target_mod)
                    m_row_norm_hinge = float(hinge_t.detach().item())
                    replay_total_loss = replay_total_loss + float(row_norm_hinge_coef) * hinge_t
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(replay_total_loss).backward()
                    scaler.unscale_(optimizer)
                    clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    replay_total_loss.backward()
                    clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                    optimizer.step()
                replay_ran_this_update = True
            elif row_norm_reg is not None and row_norm_hinge_coef > 0.0 and pg_scale > 0.0:
                hinge_t = row_norm_reg.loss(plasticity_target_mod)
                m_row_norm_hinge = float(hinge_t.detach().item())
                if m_row_norm_hinge > 0.0:
                    hinge_scaled = float(row_norm_hinge_coef) * hinge_t
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(hinge_scaled).backward()
                        scaler.unscale_(optimizer)
                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        hinge_scaled.backward()
                        clip_disjoint_grad_norms_(clip_groups, args.max_grad_norm)
                        optimizer.step()

            phase_timer.mark("metrics_sync")
            # Plasticity telemetry: Dormant Neuron Fraction (SiLU units < 1% layer mean activation)
            # measured on a lightweight rollout slice with zero compile/minibatch interference.
            # The extra hooked forward pass runs only on the --dormant-eval-every cadence; other
            # updates repeat the last finite measurement so every metrics row carries a value.
            if should_measure_dormant(update, total_updates, dormant_eval_every):
                k_t_d = min(8, t_len)
                k_s_d = min(32, n_streams)
                k_tb_d = k_t_d * k_s_d
                d_so_raw = buf_self[:k_t_d, :k_s_d].reshape(k_tb_d, SELF_OBS_DIM)
                if d_so_raw.shape[-1] < agent.self_obs_dim:
                    d_so = F.pad(d_so_raw, (0, agent.self_obs_dim - d_so_raw.shape[-1]))
                elif d_so_raw.shape[-1] > agent.self_obs_dim:
                    d_so = d_so_raw[:, : agent.self_obs_dim]
                else:
                    d_so = d_so_raw
                d_ro = buf_ray[:k_t_d, :k_s_d].reshape(k_tb_d, NUM_RAYS, RAY_FEAT_DIM)
                d_tk = buf_tok[:k_t_d, :k_s_d].reshape(k_tb_d, MAX_TOKENS, TOKEN_DIM)
                d_tm = buf_tmask[:k_t_d, :k_s_d].reshape(k_tb_d, MAX_TOKENS)
                d_env_idx = stream_to_env_t[:k_s_d]
                d_rc = buf_rc_env[:k_t_d, d_env_idx].reshape(k_tb_d, RULE_CARD_DIM)
                d_nav = (
                    buf_nav[:k_t_d, :k_s_d].reshape(k_tb_d, NAV_OBS_DIM)
                    if (use_nav_obs_active and buf_nav is not None)
                    else None
                )
                measured_dormant, _ = measure_dormant_neuron_fraction(
                    plasticity_target_mod,
                    lambda: agent.encode_obs(d_so, d_ro, d_tk, d_tm, d_rc, nav_obs=d_nav),
                )
                if math.isfinite(float(measured_dormant)):
                    last_dormant_frac_core = float(measured_dormant)
            dormant_frac_core = last_dormant_frac_core

            # Single D2H sync for ALL minibatch metrics, grad norms, DPO, lp_consistency, kl_last_epoch, and EV!
            synced = torch.cat(
                [
                    acc_metrics,
                    acc_gn,
                    acc_dpo,
                    lp_consistency_t.unsqueeze(0),
                    acc_kl_last_epoch.unsqueeze(0),
                    ev_vec,
                ],
                dim=0,
            ).cpu().tolist()
            inv_mb = 1.0 / max(1, mb_count)
            m_pg = synced[0] * inv_mb
            m_v = synced[1] * inv_mb
            m_ent = synced[2] * inv_mb
            m_ent_m = synced[3] * inv_mb
            m_ent_a = synced[4] * inv_mb
            m_ent_s = synced[5] * inv_mb
            m_kl = synced[6] * inv_mb
            m_clip = synced[7] * inv_mb
            m_mag = synced[9] * inv_mb
            m_jepa = synced[10] * inv_mb
            m_sigreg = synced[11] * inv_mb
            m_belief = synced[12] * inv_mb
            m_sem_nce_w = synced[13]
            m_sem_cos_w = synced[14]
            m_sem_acc_w = synced[15]
            m_sem_n = synced[16]
            m_radio_loss = synced[17] * inv_mb
            m_radio_perp = synced[18] * inv_mb
            m_radio_active = synced[19] * inv_mb
            m_radio_rx_sum = synced[20] * inv_mb
            m_radio_rx_cb = synced[21] * inv_mb
            m_prior_kl = synced[22] * inv_mb
            m_caps_loss = synced[23] * inv_mb
            m_teacher_kl = synced[24] * inv_mb
            m_teacher_lat_cos = synced[25] * inv_mb
            m_teacher_z_valid = synced[26] * inv_mb
            m_teacher_gate = synced[27] * inv_mb
            m_swm_occ = synced[28] * inv_mb
            m_swm_ego = synced[29] * inv_mb
            m_swm_vis = synced[30] * inv_mb
            m_macro_aux_loss = synced[31] * inv_mb
            m_util_bc_loss = synced[32] * inv_mb
            m_util_bc_frac = synced[33] * inv_mb
            m_pyramid_loss = synced[34] * inv_mb

            gn_off = int(acc_metrics.numel())
            gn_len = max(1, n_clip_groups)
            m_core_gn = synced[gn_off + idx_core_gn] * inv_mb if idx_core_gn >= 0 else 0.0
            m_phys_gn = synced[gn_off + idx_phys_gn] * inv_mb if idx_phys_gn >= 0 else None
            m_r4_gn = synced[gn_off + idx_r4_gn] * inv_mb if idx_r4_gn >= 0 else None
            m_dir_head_gn = synced[gn_off + idx_dir_head_gn] * inv_mb if idx_dir_head_gn >= 0 else None
            m_fine_aim_gn = synced[gn_off + idx_fine_aim_gn] * inv_mb if idx_fine_aim_gn >= 0 else None
            m_jepa_gn = synced[gn_off + idx_jepa_gn] * inv_mb if idx_jepa_gn >= 0 else None
            m_pyr_dec_gn = synced[gn_off + idx_pyr_dec_gn] * inv_mb if idx_pyr_dec_gn >= 0 else None
            m_radio_gn = synced[gn_off + idx_radio_gn] * inv_mb if idx_radio_gn >= 0 else None
            m_aligner_gn = synced[gn_off + idx_aligner_gn] * inv_mb if idx_aligner_gn >= 0 else None
            dpo_off = gn_off + gn_len
            m_dpo_margin_sum = synced[dpo_off]
            m_dpo_pref_sum = synced[dpo_off + 1]
            lp_consistency = float(synced[dpo_off + 2])
            m_kl_last_epoch = float(synced[dpo_off + 3]) / max(1, mb_last_epoch_count)
            ev_off = dpo_off + 4

            if (
                kl_adaptive_lr
                and pg_scale > 0.0
                and not in_bc_actor_warmup
                and not in_resume_upgrade_warmup
            ):
                adaptive_agent_lr = kl_adaptive_lr_step(
                    adaptive_agent_lr,
                    m_kl_last_epoch,
                    kl_low=kl_target_low,
                    kl_high=kl_target_high,
                    up_factor=kl_lr_up,
                    down_factor=kl_lr_down,
                    lr_min=kl_lr_min,
                    lr_max=kl_lr_max,
                    allow_increase=(
                        not kickstart_still_active
                        and (kl_allow_increase_with_magnet or (magnet_w <= 0.0 and teacher_kl_w <= 0.0))
                    ),
                )

            def _clean_ev(v: float) -> float | None:
                return None if (not math.isfinite(v)) else round(float(v), 5)

            ev_round_win = _clean_ev(synced[ev_off + 0])
            ev_site_prog = _clean_ev(synced[ev_off + 1])
            ev_plant_defuse = _clean_ev(synced[ev_off + 2])
            ev_anti_stall = _clean_ev(synced[ev_off + 3])
            ev_utility = _clean_ev(synced[ev_off + 4])
            ev_combat = _clean_ev(synced[ev_off + 5])
            ev_round_win_alive = _clean_ev(synced[ev_off + 6])
            ev_weighted = _clean_ev(synced[ev_off + 7])

            # Dead-code revival ONCE per PPO update after all epochs
            radio_revivals = 0
            if (
                use_vq_radio_active
                and agent.vq_radio is not None
                and revive_ze_buf is not None
                and revive_alive_buf is not None
                and revive_cursor > 0
                and not critic_only_warmup
            ):
                radio_revivals = int(
                    agent.vq_radio.revive_dead_codes(
                        revive_ze_buf[:revive_cursor],
                        alive_mask=revive_alive_buf[:revive_cursor],
                        anchor_projector=radio_anchor_proj,
                        anchor_embeddings=radio_anchor_embs,
                        patience=20,
                    )
                )

            # ---- 4. Periodic Eval, Competence-Gated EMA/PFSP, Logging & Checkpointing ----
            roll_m = ep_acc.compute()

            eval_res: dict[str, float] | None = None
            eval_res_update: int | None = None
            eval_res_step: int | None = None
            eval_worker_s: float | None = None
            eval_best_agent_sd: dict[str, torch.Tensor] | None = None
            eval_best_critic_sd: dict[str, torch.Tensor] | None = None
            is_new_best = False
            eval_s = 0.0
            do_eval = args.eval_every > 0 and ((update % args.eval_every == 0) or (update == total_updates))

            def _apply_eval_result(
                ev_u: int,
                ev_step: int,
                ev_frac: float,
                ev_res: dict[str, float],
                ev_agent_sd: dict[str, torch.Tensor] | None,
                ev_critic_sd: dict[str, torch.Tensor] | None,
                ev_worker_s: float | None,
            ) -> None:
                nonlocal eval_res, eval_res_update, eval_res_step, eval_worker_s
                nonlocal eval_best_agent_sd, eval_best_critic_sd, is_new_best
                nonlocal latest_eval_wr, best_eval_wr, best_warmup_eval_wr, best_warmup_state
                nonlocal best_eval_score, last_completed_eval_update, teacher_released
                eval_res = ev_res
                eval_res_update = ev_u
                eval_res_step = ev_step
                eval_worker_s = ev_worker_s
                last_completed_eval_update = ev_u
                latest_eval_wr = float(ev_res["win_rate"])
                eval_wr_window.append(latest_eval_wr)
                if has_teacher and not teacher_released and teacher_baseline_wr is not None:
                    rolling_eval_wr = sum(eval_wr_window) / float(len(eval_wr_window))
                    if should_release_teacher(rolling_eval_wr, teacher_baseline_wr, margin=0.02):
                        teacher_released = True
                if latest_eval_wr > best_eval_wr:
                    best_eval_wr = latest_eval_wr
                if ev_frac < scripted_warmup_frac and latest_eval_wr >= best_warmup_eval_wr:
                    best_warmup_eval_wr = latest_eval_wr
                    best_warmup_state = (
                        ev_agent_sd
                        if ev_agent_sd is not None
                        else {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
                    )
                eval_score = float(ev_res["win_rate"]) - 0.15 * abs(
                    float(ev_res["blue_wr"]) - float(ev_res["red_wr"])
                )
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    is_new_best = True
                    eval_best_agent_sd = ev_agent_sd
                    eval_best_critic_sd = ev_critic_sd

            phase_timer.mark("eval")
            if async_eval_worker is not None:
                t_e0 = time.perf_counter()
                polled = async_eval_worker.poll(block=False)
                eval_s += max(0.0, time.perf_counter() - t_e0)
                if polled is not None:
                    ev_u, ev_step, ev_frac, ev_res, ev_ws, ev_asd, ev_csd = polled
                    _apply_eval_result(ev_u, ev_step, ev_frac, ev_res, ev_asd, ev_csd, ev_ws)

                should_submit_async = (
                    update < total_updates
                    and args.eval_every > 0
                    and update >= args.eval_every
                    and (update - last_submitted_eval_update) >= args.eval_every
                    and not async_eval_worker.is_busy
                )
                if should_submit_async:
                    t_sub0 = time.perf_counter()
                    snap_a = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
                    snap_c = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
                    if async_eval_worker.submit(update, global_step, frac, snap_a, snap_c):
                        last_submitted_eval_update = update
                    eval_s += max(0.0, time.perf_counter() - t_sub0)
                elif update == total_updates and args.eval_every > 0:
                    if async_eval_worker.is_busy:
                        t_w0 = time.perf_counter()
                        polled_fin = async_eval_worker.poll(block=True)
                        eval_s += max(0.0, time.perf_counter() - t_w0)
                        if polled_fin is not None:
                            ev_u, ev_step, ev_frac, ev_res, ev_ws, ev_asd, ev_csd = polled_fin
                            _apply_eval_result(ev_u, ev_step, ev_frac, ev_res, ev_asd, ev_csd, ev_ws)
                    if last_completed_eval_update == 0:
                        t_eval0 = time.perf_counter()
                        ev_sync = run_eval_suite(
                            agent,
                            preset_id=args.preset,
                            device=device,
                            num_episodes=args.eval_episodes,
                            seed=args.seed + 10_000,
                            use_amp=use_amp,
                            _eval_runner=eval_runner,
                            map_pool=map_pool,
                            map_id=map_id_arg,
                            rule_flags_or=base_rule_flags,
                            rule_flags_clear=base_rule_flags_clear,
                            max_ticks=eval_max_ticks_opt,
                        )
                        eval_s += max(0.0, time.perf_counter() - t_eval0)
                        _apply_eval_result(update, global_step, frac, ev_sync, None, None, None)
                total_eval_s += eval_s
            elif do_eval:
                if use_compile and (not use_compile_blocked) and eval_runner is None:
                    eps_per_bot_eval = max(2, int(args.eval_episodes) // 6)
                    n_eval_envs_cfg = 2 * len(SCRIPTED_BOT_NAMES) * min(eps_per_bot_eval, 16)
                    eval_runner = _CompiledEvalRunner(
                        agent,
                        n_eval_envs=n_eval_envs_cfg,
                        team_size=team_size,
                        device=device,
                        use_amp=use_amp,
                        compile_mode=compile_mode,
                    )
                t_eval0 = time.perf_counter()
                ev_sync = run_eval_suite(
                    agent,
                    preset_id=args.preset,
                    device=device,
                    num_episodes=args.eval_episodes,
                    seed=args.seed + 10_000,
                    use_amp=use_amp,
                    _eval_runner=eval_runner,
                    map_pool=map_pool,
                    map_id=map_id_arg,
                    rule_flags_or=base_rule_flags,
                    rule_flags_clear=base_rule_flags_clear,
                    max_ticks=eval_max_ticks_opt,
                )
                eval_s = max(0.0, time.perf_counter() - t_eval0)
                total_eval_s += eval_s
                _apply_eval_result(update, global_step, frac, ev_sync, None, None, None)

            phase_timer.mark("ema_pfsp_log")
            # Elapsed, SPS, and eval wall-clock share measured AFTER blocking eval!
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            sps = (global_step - step_at_start) / elapsed
            eval_wall_share = total_eval_s / elapsed

            # Per-update EMAgnet anchor update with competence guard (pause EMA during collapse).
            if ema_agent is not None:
                if kickstart_still_active:
                    pass  # keep frozen post-BC anchor during kickstart window
                elif magnet_w <= 0.0:
                    ema_agent.load_state_dict(agent.state_dict())
                else:
                    ema_collapsed = (
                        latest_eval_wr is not None
                        and best_eval_wr > 0.0
                        and latest_eval_wr < best_eval_wr - 0.15
                    )
                    if not ema_collapsed:
                        update_ema_weights(ema_agent, agent, args.ema_decay)

            # Competence-gated PFSP snapshot addition (strictly post-warmup).
            if (
                args.opponent == "pfsp"
                and pg_scale > 0.0
                and frac >= scripted_warmup_frac
                and (update % max(1, args.snapshot_every) == 0)
            ):
                allow_snap = (args.eval_every == 0) or (
                    latest_eval_wr is not None and latest_eval_wr >= max(0.35, best_eval_wr - 0.15)
                )
                if allow_snap:
                    pfsp_pool.add_snapshot(agent, global_step, eval_wr=latest_eval_wr)

            wr_show = eval_res["win_rate"] if eval_res is not None else (
                (learner_ep_wins / learner_ep_total) if learner_ep_total > 0 else roll_m.blue_win_rate
            )
            arm_show = eval_res["arm_rate"] if eval_res is not None else roll_m.arm_rate
            smk_show = eval_res["smokes_per_round"] if eval_res is not None else roll_m.smokes_per_round
            flk_show = eval_res["flank_hit_ratio"] if eval_res is not None else roll_m.flank_hit_ratio
            xfr_show = eval_res["crossfire_assist_rate"] if eval_res is not None else roll_m.crossfire_assist_rate

            opp_slot_counts = (
                [0, 0, 0, 0, 0]
                if symmetric_self_play
                else [int(np.count_nonzero(env_opp_slot == s)) for s in range(5)]
            )
            logged_scripted_prob = (
                float(opp_slot_counts[SLOT_SCRIPTED]) / float(n_envs)
                if pfsp_partitioned
                else float(scripted_prob)
            )
            flash_denom = learner_team_rounds if pfsp_partitioned else learner_ep_total

            record: dict[str, Any] = {
                "update": update,
                "step": global_step,
                "elapsed_s": round(elapsed, 3),
                "eval_s": round(eval_s, 3),
                "eval_total_s": round(total_eval_s, 3),
                "eval_wall_share": round(eval_wall_share, 4),
                "sps": round(sps, 1),
                "opponent": opp_kind,
                "lr": round(cur_lr, 7),
                "agent_lr": round(float(agent_lr), 7),
                "adaptive_agent_lr": round(float(adaptive_agent_lr), 7) if kl_adaptive_lr else None,
                "critic_lr": round(float(critic_lr), 7),
                "phys_lr": round(float(phys_lr_val), 7) if phys_lr_val is not None else None,
                "r4_lr": round(float(r4_lr_val), 7) if r4_lr_val is not None else None,
                "dir_head_lr": round(float(dir_head_lr_val), 7) if dir_head_lr_val is not None else None,
                "fine_aim_lr": round(float(fine_aim_lr_val), 7) if fine_aim_lr_val is not None else None,
                "kl_lr_scale": round(float(agent_lr / cur_lr), 4) if cur_lr > 0.0 else 0.0,
                "scripted_prob": round(logged_scripted_prob, 4),
                "pfsp_pool_size": int(len(pfsp_pool.snapshots)),
                "pfsp_pinned_count": int(pfsp_pool.pinned_count),
                "pfsp_pinned_wrs": pfsp_pool.pinned_wr_summary(),
                "opp_slot_counts": opp_slot_counts,
                "pfsp_partition": [n_scripted, n_snap, n_dual] if pfsp_partitioned else None,
                "win_rate": round(wr_show, 4),
                "arm_rate": round(arm_show, 4),
                "smokes_per_round": round(smk_show, 3),
                "flank_hit_ratio": round(flk_show, 4),
                "crossfire_assist_rate": round(xfr_show, 4),
                "jepa_ran": bool(run_jepa_this_update),
                "jepa_loss": round(float(m_jepa), 5) if (run_jepa_this_update or not use_jepa_static) else None,
                "sigreg_loss": round(float(m_sigreg), 5) if (run_jepa_this_update or not use_jepa_static) else None,
                "belief_loss": round(float(m_belief), 5) if (run_jepa_this_update or not use_jepa_static) else None,
                "swm_occ_loss": round(float(m_swm_occ), 5) if (use_swm_static and run_jepa_this_update) else None,
                "swm_ego_loss": round(float(m_swm_ego), 5) if (use_swm_static and run_jepa_this_update) else None,
                "swm_vis_loss": round(float(m_swm_vis), 5) if (use_swm_static and run_jepa_this_update) else None,
                "macro_aux_loss": round(float(m_macro_aux_loss), 5) if use_macro_mingru_active else None,
                "horizon_pyramid_loss": round(float(m_pyramid_loss), 5) if use_horizon_pyramid_active else None,
                "pyr_dec_gn": round(float(m_pyr_dec_gn), 5) if m_pyr_dec_gn is not None else None,
                "horizon_pyramid_metrics": (
                    {k: round(float(v), 5) for k, v in last_pyr_metrics.items()}
                    if (use_horizon_pyramid_active and last_pyr_metrics)
                    else None
                ),
                "cf_aux_loss": round(float(cf_aux_loss_val), 5) if (use_macro_cf_active and cf_aux_loss_val is not None) else None,
                "pyr_to_actor_norm": (
                    round(float(pyr_to_actor_params[0].detach().float().norm().item()), 6)
                    if pyr_to_actor_params
                    else None
                ),
                "cf_to_macro_norm": (
                    round(float(cf_to_macro_params[0].detach().float().norm().item()), 6)
                    if cf_to_macro_params
                    else None
                ),
                "cf_metrics": (
                    {k: round(float(v), 5) for k, v in last_cf_metrics.items()}
                    if (use_macro_cf_active and last_cf_metrics)
                    else None
                ),
                "compile_active": bool(compile_active),
                "pg_loss": round(float(m_pg), 5),
                "v_loss": round(float(m_v), 5),
                "ev_round_win": ev_round_win,
                "ev_round_win_alive": ev_round_win_alive,
                "explained_variance": {
                    "round_win": ev_round_win,
                    "round_win_alive": ev_round_win_alive,
                    "site_prog": ev_site_prog,
                    "plant_defuse": ev_plant_defuse,
                    "anti_stall": ev_anti_stall,
                    "utility": ev_utility,
                    "combat": ev_combat,
                    "weighted": ev_weighted,
                },
                "entropy": round(float(m_ent), 4),
                "ent_move": round(float(m_ent_m), 4),
                "ent_aim": round(float(m_ent_a), 4),
                "ent_stance": round(float(m_ent_s), 4),
                "approx_kl": round(float(m_kl), 5),
                "kl_last_epoch": round(float(m_kl_last_epoch), 5),
                "agent_grad_norm": round(float(m_core_gn), 4),
                "phys_grad_norm": round(float(m_phys_gn), 4) if m_phys_gn is not None else None,
                "r4_grad_norm": round(float(m_r4_gn), 4) if m_r4_gn is not None else None,
                "dir_head_grad_norm": round(float(m_dir_head_gn), 4) if m_dir_head_gn is not None else None,
                "fine_aim_grad_norm": round(float(m_fine_aim_gn), 4) if m_fine_aim_gn is not None else None,
                "jepa_grad_norm": round(float(m_jepa_gn), 4) if m_jepa_gn is not None else None,
                "radio_grad_norm": round(float(m_radio_gn), 4) if m_radio_gn is not None else None,
                "aligner_grad_norm": round(float(m_aligner_gn), 4) if m_aligner_gn is not None else None,
                "clipfrac": round(float(m_clip), 4),
                "lp_consistency": round(float(lp_consistency), 7),
                "magnet_kl": round(float(m_mag), 5),
                "sem_nce": round(float(m_sem_nce_w / m_sem_n), 5) if m_sem_n > 0.0 else None,
                "sem_cos": round(float(m_sem_cos_w / m_sem_n), 5) if m_sem_n > 0.0 else None,
                "sem_acc": round(float(m_sem_acc_w / m_sem_n), 4) if m_sem_n > 0.0 else None,
                "sem_coef_eff": round(float(sem_coef_eff), 5) if aligner is not None else None,
                "sem_h_grad_scale": round(float(sem_h_grad_scale_f), 4) if aligner is not None else None,
                "sem_valid_per_update": round(float(m_sem_n / max(1, int(args.ppo_epochs))), 2) if aligner is not None else None,
                "sem_active_frac": (
                    round(float(m_sem_n / max(1, int(args.ppo_epochs) * max(1, t_len - k_sem + 1) * n_streams)), 5)
                    if aligner is not None
                    else None
                ),
                "sem_events_per_update": int(np.sum(buf_cap >= 0)) if (aligner is not None and buf_cap is not None) else None,
                "radio_loss": round(float(m_radio_loss), 5) if use_vq_radio_active else None,
                "radio_perplexity": round(float(m_radio_perp), 3) if use_vq_radio_active else None,
                "radio_active_codes": round(float(m_radio_active), 2) if use_vq_radio_active else None,
                "radio_revivals": int(radio_revivals) if use_vq_radio_active else None,
                "radio_rx_sum_loss": round(float(m_radio_rx_sum), 5) if (use_vq_radio_active and radio_rx_heads is not None) else None,
                "radio_rx_cb_loss": round(float(m_radio_rx_cb), 5) if (use_vq_radio_active and radio_rx_heads is not None) else None,
                "radio_ally_drop_prob": round(float(cur_ally_drop_prob), 4) if use_vq_radio_active else None,
                "radio_ally_drop_frac": round(float(env_ally_drop.mean()), 4) if use_vq_radio_active else None,
                "ent_coef": round(ent_coef, 5),
                "prior_kl": round(float(m_prior_kl), 5) if use_prior_kl_static else None,
                "prior_aim_anneal_alpha": (
                    round(float(prior_aim_anneal_alpha), 5)
                    if (use_prior_kl_static and agent_num_aim_deltas == NUM_AIM_DELTAS_FINE)
                    else None
                ),
                "prior_stance_anneal_alpha": (
                    round(float(prior_stance_anneal_alpha), 5)
                    if (use_prior_kl_static and agent_num_stance_acts >= NUM_STANCE_ACTS_CQB)
                    else None
                ),
                "caps_loss": round(float(m_caps_loss), 5) if use_caps_static else None,
                "util_bc_coef": round(float(util_bc_coef_cur), 5) if use_util_bc_static else None,
                "util_bc_loss": round(float(m_util_bc_loss), 5) if use_util_bc_static else None,
                "util_bc_frac": round(float(m_util_bc_frac), 5) if use_util_bc_static else None,
                "callout_bc_coef": round(float(callout_bc_coef_cur), 5) if use_callout_bc_static else None,
                "callout_bc_pos_frac": (
                    round(float(((buf_callout_bc_tgt > 0) & buf_alive).float().sum().item() / max(1.0, float(buf_alive.float().sum().item()))), 5)
                    if (use_callout_bc_static and buf_callout_bc_tgt is not None)
                    else None
                ),
                "callout_speak_frac": (
                    round(float(((buf_callout > 0) & buf_alive).float().sum().item() / max(1.0, float(buf_alive.float().sum().item()))), 5)
                    if (use_callout_head_active and buf_callout is not None)
                    else None
                ),
                "teacher_kl": (
                    round(float(m_teacher_kl), 5)
                    if teacher_ran_this_update
                    else (0.0 if has_teacher else None)
                ),
                "teacher_lat_cos": round(float(m_teacher_lat_cos), 5) if teacher_ran_this_update else None,
                "teacher_z_valid_mean": round(float(m_teacher_z_valid), 5) if teacher_ran_this_update else None,
                "teacher_gate_mean": round(float(m_teacher_gate), 5) if teacher_ran_this_update else None,
                "teacher_kl_w": round(float(teacher_kl_w), 5) if has_teacher else None,
                "teacher_lat_w": round(float(teacher_lat_w), 5) if has_teacher else None,
                "teacher_released": bool(teacher_released) if has_teacher else None,
                "teacher_baseline_wr": (
                    round(float(teacher_baseline_wr), 4)
                    if (has_teacher and teacher_baseline_wr is not None)
                    else None
                ),
                "dormant_frac_core": (
                    round(float(dormant_frac_core), 5) if dormant_frac_core is not None else None
                ),
                "replay_ran": bool(replay_ran_this_update) if replay_bank is not None else None,
                "replay_loss": (
                    round(float(replay_stats["replay_total"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "replay_kl": (
                    round(float(replay_stats["replay_kl"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "replay_latent": (
                    round(float(replay_stats["replay_latent"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "replay_jepa": (
                    round(float(replay_stats["replay_jepa"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "replay_ctx_align": (
                    round(float(replay_stats["replay_ctx_align"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "replay_sigreg": (
                    round(float(replay_stats["replay_sigreg"]), 5)
                    if (replay_ran_this_update and replay_stats is not None)
                    else None
                ),
                "row_norm_hinge_loss": (
                    round(float(m_row_norm_hinge), 6) if m_row_norm_hinge is not None else None
                ),
                "magnet_w": round(magnet_w, 5),
                "kickstart_w": round(float(kickstart_w), 5),
                "combat_w": round(combat_w, 4),
                "pg_scale": pg_scale,
                "train_wr_blue": round(side_wins[0] / side_total[0], 4) if side_total[0] else None,
                "train_wr_red": round(side_wins[1] / side_total[1], 4) if side_total[1] else None,
                "train_wr_scripted": round(scripted_ep_wins / scripted_ep_total, 4) if scripted_ep_total else None,
                "train_wr_selfplay": round(selfplay_ep_wins / selfplay_ep_total, 4) if selfplay_ep_total else None,
                "train_episodes": learner_ep_total,
                "train_arm_blue": round(side_arms[0] / side_total[0], 4) if side_total[0] else None,
                "train_kd_blue": (
                    [round(side_kills[0] / side_total[0], 3), round(side_deaths[0] / side_total[0], 3)]
                    if side_total[0]
                    else None
                ),
                "train_kd_red": (
                    [round(side_kills[1] / side_total[1], 3), round(side_deaths[1] / side_total[1], 3)]
                    if side_total[1]
                    else None
                ),
                "learner_friendly_blinds_per_round": round(learner_fb / flash_denom, 4) if flash_denom else None,
                "learner_flashes_per_round": round(learner_flashes / flash_denom, 4) if flash_denom else None,
                "learner_enemy_blinds_per_round": (
                    round(learner_enemy_blinds / flash_denom, 4) if flash_denom else None
                ),
                "learner_he_thrown_per_round": round(learner_he_thrown / flash_denom, 4) if flash_denom else None,
                "learner_he_enemy_dmg_per_throw": (
                    round(learner_he_enemy_dmg / learner_he_thrown, 2) if learner_he_thrown > 0 else None
                ),
                "learner_he_self_dmg_per_round": (
                    round(learner_he_self_dmg / flash_denom, 3) if flash_denom else None
                ),
            }
            if pfsp_partitioned:
                record["dual_sp_episodes"] = int(dual_sp_episodes)
                record["dual_sp_blue_wr"] = (
                    round(dual_sp_blue_wins / dual_sp_episodes, 4) if dual_sp_episodes else None
                )
                record["dual_sp_arm_rate"] = (
                    round(dual_sp_arms / dual_sp_episodes, 4) if dual_sp_episodes else None
                )
                record["dual_sp_defuse_rate"] = (
                    round(dual_sp_defuses / dual_sp_episodes, 4) if dual_sp_episodes else None
                )
            if retake_bank is not None:
                record["retake_bank_size"] = int(retake_bank.size)
                if retake_stratify_sites:
                    record["retake_bank_size_a"] = int(retake_bank.size_a)
                    record["retake_bank_size_b"] = int(retake_bank.size_b)
                if retake_bank.cleared_enabled:
                    record["retake_bank_cleared_size"] = int(retake_bank.size_cleared)
                    if retake_stratify_sites:
                        record["retake_bank_cleared_size_a"] = int(retake_bank.size_cleared_a)
                        record["retake_bank_cleared_size_b"] = int(retake_bank.size_cleared_b)
                    record["retake_cleared_restored"] = int(retake_bank.total_cleared_restored)
                if retake_bank.total_rejected_unwinnable > 0:
                    record["retake_rejected_unwinnable"] = int(retake_bank.total_rejected_unwinnable)
                record["retake_episodes"] = int(retake_ep_total)
                record["train_retake_wr"] = (
                    round(retake_ep_wins / retake_ep_total, 4) if retake_ep_total else None
                )
                record["train_retake_defuse_rate"] = (
                    round(retake_ep_defuses / retake_ep_total, 4) if retake_ep_total else None
                )
            if need_defuse_credit:
                record["defuse_credit_mean"] = round(float(defuse_credit_mean_u), 6)
            if ldcb is not None:
                ldcb_reaim = int(getattr(ldcb.stats, "accepted_reaim", 0))
                ldcb_abstain = int(getattr(ldcb.stats, "accepted_abstain", 0))
                record.update(ldcb.flush_stats())
                if "ldcb_accepted_reaim" not in record:
                    record["ldcb_accepted_reaim"] = ldcb_reaim
                if "ldcb_accepted_abstain" not in record:
                    record["ldcb_accepted_abstain"] = ldcb_abstain
                if dpo_count > 0:
                    record["dpo_margin"] = round(float(m_dpo_margin_sum / dpo_count), 5)
                    record["dpo_pref_acc"] = round(float(m_dpo_pref_sum / dpo_count), 4)
            if smdp_active:
                record["macro_n_steps"] = (
                    int(smdp_stats["n_macro_steps"]) if smdp_stats is not None else 0
                )
                record["macro_ent"] = (
                    round(float(smdp_stats["macro_ent"]), 4)
                    if (smdp_stats is not None and smdp_stats["n_macro_steps"] > 0.0)
                    else None
                )
                record["macro_pg_loss"] = (
                    round(float(smdp_stats["macro_pg_loss"]), 5)
                    if (smdp_stats is not None and smdp_stats["n_macro_steps"] > 0.0)
                    else None
                )
            if pat_deaths_t is not None:
                record["pat_deaths"] = int(pat_deaths_t.item())
            if life_value_deaths_t is not None:
                record["life_value_deaths"] = int(life_value_deaths_t.item())
                record["life_value_eff_cost"] = float(life_value * combat_w)
            if t3_osc_tracker is not None:
                # Share of the learner's alive ticks in this update's rollout that took the T3 penalty.
                record["t3_osc_pen_frac"] = round(t3_pen_ticks_u / max(1, t3_alive_ticks_u), 5)
            if auto_posture_ctrl is not None:
                if use_cuda_sim and ap_crouch_gpu is not None and ap_prone_gpu is not None and ap_alive_gpu is not None:
                    ap_c_u = int(ap_crouch_gpu.item())
                    ap_p_u = int(ap_prone_gpu.item())
                    ap_a_u = int(ap_alive_gpu.item())
                else:
                    ap_c_u = ap_crouch_ticks_u
                    ap_p_u = ap_prone_ticks_u
                    ap_a_u = ap_alive_ticks_u
                record["ap_crouch_cmd_frac"] = round(ap_c_u / max(1, ap_a_u), 5)
                record["ap_prone_cmd_frac"] = round(ap_p_u / max(1, ap_a_u), 5)
            if eval_res is not None:
                record["eval"] = eval_res
                if eval_res_update is not None and eval_res_update != update:
                    record["eval_update"] = eval_res_update
                    record["eval_step"] = eval_res_step
                if eval_worker_s is not None:
                    record["eval_worker_s"] = round(eval_worker_s, 3)
            if vlm_coach_hooks is not None:
                record.update(vlm_coach_hooks.coach.summary())
            last_summary = record

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            if critic_only_warmup:
                cumulative_warmup_episodes += (
                    int(learner_ep_total) + int(dual_sp_episodes) + int(retake_ep_total)
                )
                if (
                    dynamic_critic_warmup
                    and update >= min_critic_warmup_u
                    and update < warmup_u
                    and cumulative_warmup_episodes >= n_envs
                    and ev_round_win is not None
                    and ev_round_win >= 0.20
                ):
                    warmup_u = update
                    pg_updates = max(1, total_updates - warmup_u)
                    schedule_pg_updates = (
                        max(1, sched_total_u - warmup_u) if sched_steps > 0 else pg_updates
                    )
                    buf_critic_h = None
                    buf_critic_self = None
                    buf_critic_z_social = None
                    buf_critic_macro_ctx = None

            ckpt_meta = {**preserved_voice_meta, **record} if preserved_voice_meta else record

            ev_rw_str = f"{ev_round_win:.3f}" if ev_round_win is not None else "nan"
            jepa_str = f"{record['jepa_loss']:.4f}" if record["jepa_loss"] is not None else "skip"
            sigreg_str = f"{record['sigreg_loss']:.4f}" if record["sigreg_loss"] is not None else "skip"
            tag = "[EVAL]" if eval_res is not None else "[UPD] "
            macro_log_str = ""
            if smdp_active and smdp_stats is not None and smdp_stats["n_macro_steps"] > 0.0:
                macro_log_str = f" mEnt={smdp_stats['macro_ent']:.2f}"
            print(
                f"{tag} upd={update:4d}/{total_updates} step={global_step:9,d} "
                f"SPS={sps:7,.0f} t={elapsed:5.1f}s | "
                f"WR={wr_show*100:5.1f}% arm={arm_show*100:4.1f}% smk={smk_show:4.2f} "
                f"flank={flk_show*100:4.1f}% xfire={xfr_show*100:4.1f}% | "
                f"jepa={jepa_str} sigreg={sigreg_str} "
                f"ent={record['entropy']:.2f} kl={record['approx_kl']:.4f} evW={ev_rw_str} "
                f"cw={combat_w:.2f} mg={magnet_w:.3f} "
                f"trWR B/R={record['train_wr_blue']}/{record['train_wr_red']} "
                f"fb/r={record['learner_friendly_blinds_per_round']}{macro_log_str}"
            )

            phase_timer.mark("checkpoint_io")
            for n_ladder in ladder_steps:
                if n_ladder not in ladder_done and global_step >= n_ladder:
                    ladder_done.add(n_ladder)
                    save_checkpoint(
                        run_dir / f"ckpt_{n_ladder // 1_000_000}M.pt" if n_ladder % 1_000_000 == 0 else run_dir / f"ckpt_{n_ladder}.pt",
                        agent=agent,
                        critic=critic,
                        config=save_config,
                        step=global_step,
                        meta=ckpt_meta,
                    )

            if do_eval:
                save_checkpoint(
                    run_dir / "latest.pt",
                    agent=agent,
                    critic=critic,
                    config=save_config,
                    step=global_step,
                    meta=ckpt_meta,
                )
                latest_saved_step = global_step
            if eval_res is not None and is_new_best:
                if eval_best_agent_sd is not None:
                    _save_checkpoint_from_state_dicts(
                        run_dir / "best.pt",
                        agent_cfg=agent.config_dict(),
                        agent_sd_cpu=eval_best_agent_sd,
                        critic_cfg=critic.config_dict(),
                        critic_sd_cpu=eval_best_critic_sd,
                        config=save_config,
                        step=int(eval_res_step if eval_res_step is not None else global_step),
                        meta=ckpt_meta,
                    )
                    best_saved_step = int(eval_res_step if eval_res_step is not None else global_step)
                else:
                    save_checkpoint(
                        run_dir / "best.pt",
                        agent=agent,
                        critic=critic,
                        config=save_config,
                        step=global_step,
                        meta=ckpt_meta,
                    )
                    best_saved_step = global_step

            if phase_timer.enabled:
                phase_timer.mark(None)
                phase_s = phase_timer.pop()
                with phase_timing_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "update": update,
                        "step": global_step,
                        "mode": phase_timer.mode,
                        "since_start_s": round(time.perf_counter() - t_start, 3),
                        "train_entry_to_loop_s": round(t_start - t_train_entry, 3),
                        "total_s": round(sum(phase_s.values()), 6),
                        "jepa": bool(run_jepa_this_update),
                        "replay": bool(replay_ran_this_update),
                        "phase_s": phase_s,
                    }) + "\n")

        if stage_a_summary is not None:
            last_summary["stage_a_align"] = stage_a_summary
        if fine_aim_align_summary is not None:
            last_summary["fine_aim_align"] = fine_aim_align_summary
        # Ensure latest.pt and best.pt always exist at exit.
        final_ckpt_meta = {**preserved_voice_meta, **last_summary} if preserved_voice_meta else last_summary
        latest_path = run_dir / "latest.pt"
        best_path = run_dir / "best.pt"
        if not latest_path.exists():
            save_checkpoint(
                latest_path,
                agent=agent,
                critic=critic,
                config=save_config,
                step=global_step,
                meta=final_ckpt_meta,
            )
            latest_saved_step = global_step
        if not best_path.exists():
            save_checkpoint(
                best_path,
                agent=agent,
                critic=critic,
                config=save_config,
                step=global_step,
                meta=final_ckpt_meta,
            )
            best_saved_step = global_step

        # Post-RL frozen-backbone System-2 Voice-to-Weights FiLM stage.
        if use_voice_film_active and int(getattr(args, "voice_film_steps", 0)) > 0:
            # Steps were tracked at save time; re-read the header only for a file that
            # pre-exists this run (e.g. a resumed run_dir), and only once.
            latest_ckpt_step = (
                latest_saved_step
                if latest_saved_step is not None
                else int(torch.load(latest_path, map_location="cpu", weights_only=False).get("step", global_step))
            )
            agent, latest_vf_meta, vf_metrics = _attach_voice_film_to_checkpoint(
                latest_path,
                device=device,
                args=args,
                agent_override=agent,
                critic_override=critic,
            )
            last_summary["voice_film"] = vf_metrics
            preserved_voice_meta.update(latest_vf_meta)
            if best_path.exists():
                best_ckpt_step = (
                    best_saved_step
                    if best_saved_step is not None
                    else int(torch.load(best_path, map_location="cpu", weights_only=False).get("step", -1))
                )
                if best_ckpt_step == latest_ckpt_step:
                    _attach_voice_film_to_checkpoint(
                        best_path,
                        device=device,
                        args=args,
                        pretrained_source=(agent, latest_vf_meta),
                    )
                else:
                    _attach_voice_film_to_checkpoint(
                        best_path,
                        device=device,
                        args=args,
                    )
            print(
                f"[Voice-FiLM] steps={args.voice_film_steps} encoder={args.voice_encoder} "
                f"metrics={vf_metrics}"
            )
        final_ckpt_meta = {**preserved_voice_meta, **last_summary} if preserved_voice_meta else last_summary
        if export_strip_jepa_dyn or use_spatial_wm_active or export_strip_belief_ghost or use_horizon_pyramid_active or use_macro_cf_active:
            dep_cfg, dep_sd = agent.export_deployed_state_dict(
                strip_jepa_dyn=bool(export_strip_jepa_dyn or use_spatial_wm_active),
                strip_training_heads=True,
                strip_belief_ghost=bool(export_strip_belief_ghost),
            )
            _save_checkpoint_from_state_dicts(
                run_dir / "deployed.pt",
                agent_cfg=dep_cfg,
                agent_sd_cpu=dep_sd,
                critic_cfg=None,
                critic_sd_cpu=None,
                config=save_config,
                step=global_step,
                meta=final_ckpt_meta,
            )
            if best_path.exists():
                best_ckpt = load_checkpoint(best_path, device=torch.device("cpu"), load_critic=False)
                best_agent: TactiSwarmAgent = best_ckpt["agent"]
                b_dep_cfg, b_dep_sd = best_agent.export_deployed_state_dict(
                    strip_jepa_dyn=bool(export_strip_jepa_dyn or use_spatial_wm_active),
                    strip_training_heads=True,
                    strip_belief_ghost=bool(export_strip_belief_ghost),
                )
                _save_checkpoint_from_state_dicts(
                    run_dir / "deployed_best.pt",
                    agent_cfg=b_dep_cfg,
                    agent_sd_cpu=b_dep_sd,
                    critic_cfg=None,
                    critic_sd_cpu=None,
                    config=save_config,
                    step=int(best_ckpt["step"]),
                    meta=best_ckpt.get("meta") or last_summary,
                )
        if save_replay_bank_arg:
            harvested_bank = harvest_tactiswarm_replay_bank(
                agent,
                num_chunks=replay_bank_chunks,
                chunk_len=replay_bank_chunk_len,
                n_envs=replay_harvest_n_envs(
                    replay_harvest_envs,
                    train_n_envs=int(args.n_envs),
                    num_chunks=replay_bank_chunks,
                    team_size=team_size,
                ),
                team_size=team_size,
                seed=int(args.seed) + 70_000,
                preset_id=int(args.preset),
                device=device,
            )
            saved_bank_path = harvested_bank.save(save_replay_bank_arg)
            last_summary["saved_replay_bank"] = str(saved_bank_path)
        return last_summary
    finally:
        if vlm_coach_hooks is not None:
            vlm_coach_hooks.coach.close()
        if async_eval_worker is not None:
            async_eval_worker.close()
        if bot_pool is not None:
            bot_pool.close()
        if env is not None:
            env.close()
        if ldcb is not None:
            if hasattr(ldcb, "close"):
                ldcb.close()
            elif hasattr(ldcb.proposer, "close"):
                ldcb.proposer.close()
        ts_set_num_threads(prev_omp_threads)


def _ensure_train_mirror_context() -> None:
    """Fail closed when invoked directly from the monorepo instead of the standalone train mirror."""
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / ".tactiswarm-train-mirror").is_file():
        return
    if not (repo_root / "tools" / "train_via_mirror.py").is_file():
        return
    if os.environ.get("TACTISWARM_ALLOW_DIRECT_TRAIN") == "1":
        sys.stderr.write(
            "[train] WARNING: TACTISWARM_ALLOW_DIRECT_TRAIN=1 bypassed standalone train mirror guard.\n"
        )
        return
    raise SystemExit(
        "Direct training from this checkout is disabled so every run dogfoods the standalone "
        "training mirror.\n"
        "Run instead:\n"
        "  python tools/train_via_mirror.py train -- <args...>\n"
        "(For unexported research-only flags, set TACTISWARM_ALLOW_DIRECT_TRAIN=1 explicitly.)"
    )


def main(*, _enforce_mirror: bool = False) -> None:
    args = build_arg_parser().parse_args()
    if _enforce_mirror:
        _ensure_train_mirror_context()
    from src.gpu_lock import gpu_lock

    with gpu_lock(getattr(args, "gpu_lock_file", None), enabled=bool(getattr(args, "gpu_lock", False))):
        train(args)


if __name__ == "__main__":
    main(_enforce_mirror=True)
