"""Held-out Phase 2 evaluation suite for TactiSwarm checkpoints.

Every number is computed with a fixed protocol so arms (2A / 2B / 2C) compare cleanly:

- **One episode per environment.** A matchup of ``N`` episodes runs ``N`` environments, each
  playing exactly one round to completion. ``evaluate_matchup`` keeps resetting finished envs
  and takes the first ``N`` completions, which over-samples short rounds; this suite does not.
- **Seeds.** ``--seed 17`` (Selection, used for every development decision) and ``--seed 23``
  (Report, run once at the end). Map seeds and torch sampling noise both derive from it.
- **Side-swapped.** The learner plays ``N`` rounds as engine-blue / displayed Red (T-Attack, ``as_blue``)
  and ``N`` as engine-red / displayed Blue (CT-Defend, ``as_red``) against each scripted bot; the
  headline win rate is the mean of the two seats.
- **Reference rows.** The same protocol is run with a scripted bot in the learner's seat, so a
  learner win rate can be read against what a hand-written bot achieves from the same seat.

Sections (all optional except win rates):
  1. win rates vs ``rush`` / ``hold`` / ``tactical`` (+ Wilson 95% intervals)
  2. cooperation & mechanics telemetry for the learner side (incl. ``friendly_blinds_per_round``)
  3. teammate-mask ablation (same maps & noise, ally tokens hidden from the learner team)
  4. zero-shot evaluation on all 8 PoE presets vs ``tactical``
  5. JEPA representation quality (Belief-Ghost localization error, multi-step latent R^2,
     effective rank of ``h_t``)
  6. Nano deployment audit (parameter count, CPU ``B=5`` median latency)

Example:
    python -m src.eval_v2 runs/p2a_s42/ckpt_10M.pt --seed 17 --episodes 128 --out runs/p2a_s42/eval_s17.json
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import functools
import gc
import hashlib
import inspect
import itertools
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace, field
from pathlib import Path
from typing import Any, Sequence

from src.rule_flags import ResolvedRuleFlags, resolve_checkpoint_rule_flags

# Persist TorchInductor FX graphs across runs when --compile is enabled.
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault(
    "TORCHINDUCTOR_CACHE_DIR",
    str(Path.home() / ".cache" / "tactiswarm" / "inductor"),
)
# Avoid reserved-vs-allocated CUDA fragmentation on long eval jobs (must be set before
# the CUDA allocator initializes; setdefault keeps any explicit user value).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

from sim.contract import (
    ACT_MELEE,
    ACT_SWITCH_SIDEARM,
    AIM_IDX_ZERO,
    BatchObs,
    slice_batch_obs,
    DEFAULT_REWARD_WEIGHTS,
    EGO_DIR_COS,
    EGO_DIR_SIN,
    EV_DOOR_BREACH,
    EV_FLASH_THROWN,
    EV_KILL,
    EV_VAULT,
    EVD_HE,
    EVD_NONE,
    EVF_BACKSTAB,
    EVF_MELEE,
    EVF_PISTOL,
    GS_FUSE_NORM,
    GS_SITE_A_ARMED,
    GS_SITE_B_ARMED,
    GS_TEAM0_ALIVE_FRAC,
    GS_TEAM1_ALIVE_FRAC,
    MAP_H,
    MAP_W,
    MATCH_BRIEF_DIM,
    MAX_AGENTS,
    MAX_SMOKES,
    MAX_TOKENS,
    MOVE_EGO_FLAG,
    BENCHMARK_PRESET_IDS,
    CURRENT_PHYSICS_ERA,
    DEFAULT_RULE_FLAGS,
    DEFAULT_VISION_RANGE,
    LEGACY_PHYSICS_MASK,
    MUTATOR_PRESETS,
    NUM_AIM_DELTAS,
    NUM_AIM_DELTAS_FINE,
    OBS_POS_SCALE,
    NUM_RAYS,
    NUM_REW_COMPS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_CQB,
    NUM_STANCE_ACTS_DYN,
    POSTURE_CROUCH,
    POSTURE_PRONE,
    POSTURE_STAND,
    PRESET_RULE_FLAGS,
    RAY_FEAT_DIM,
    ROLE_NAMES,
    RULE_AMMO_CQB,
    RULE_DYNAMIC_MOVEMENT,
    CALLOUT_NAMES,
    COMMS_EV_DELIVERED,
    COMMS_EV_DIRECT,
    RULE_COMMS_VOICE_ONLY,
    RULE_TEAM_COMMS,
    RULE_BALANCED_SPAWNS,
    RULE_COMMS_BLACKOUT,
    RULE_FINE_AIM,
    RULE_HE_GRENADES,
    RULE_HUMAN_CONT_AIM,
    RULE_LIVE_SWEPT_NAV,
    RULE_LEGACY_ACOUSTICS,
    RULE_LEGACY_DEFUSE,
    RULE_LEGACY_FLASH,
    RULE_PAPER_WALLS,
    RULE_PROXIMITY_RADIO,
    RULE_SMOKE_CQB_LOS,
    RULE_SMOOTH_NAV,
    RULE_TACTICAL_REALISM,
    SO_ALIVE,
    SO_BLIND,
    SO_IN_SITE,
    SO_ROLE_SCOUT,
    TILE_DOOR,
    TILE_EMPTY,
    TILE_LOW_COVER,
    TILE_SITE_A,
    TILE_SITE_B,
    TILE_THIN_COVER,
    TILE_WALL,
    TOKEN_DIM,
    TRACER_FLANK_FLESH,
    TRACER_FLESH,
    TRACER_HELMET_DINK,
    TRACER_SHIELD_CLANG,
    WEAPON_KNIFE,
    WEAPON_PISTOL,
)
from sim.contract import (
    CRITIC_MAP_DIM,
    DEFAULT_FUSE_TICKS,
    DEFAULT_MAX_TICKS,
    MAP_CATALOG,
    MAP_POOLS,
    MAP_SELECT_EXPLICIT,
    NUM_TOTAL_MAPS,
    AUTO_POSTURE_CROUCH_HOLD_TICKS as _AP_CROUCH_HOLD_TICKS,
    AUTO_POSTURE_PRONE_HOLD_TICKS as _AP_PRONE_HOLD_TICKS,
    AUTO_POSTURE_PRONE_RELEASE_MOVE_TICKS as _AP_PRONE_RELEASE_MOVE_TICKS,
    AUTO_POSTURE_PRONE_SUPPRESSION as _AP_PRONE_SUPPRESSION,
    ROLE_BREACHER as _AP_ROLE_BREACHER,
    WEAPON_SHOTGUN as _AP_WEAPON_SHOTGUN,
    VIS_C,
    VIS_H,
    VIS_W,
    map_dims,
    spec_max_ticks_bound,
)
from sim.env import (
    TactiSwarmVecEnv,
    _TSAgent,
    _TSEnvRaw,
    _TSSmoke,
    _TS_ENV_STRIDE,
    preset_mutator,
    resolve_map_id,
)
from src.bots import BOT_REGISTRY, ScriptedSquadBot, make_bot
from src.gpu_lock import gpu_lock
from src.horizon_pyramid import (
    CF_LATENT_DIM,
    CF_Q_BINS,
    CF_Q_VMAX,
    CF_Q_VMIN,
    PYRAMID_GRID_SIZE,
    PYRAMID_LATENT_DIM,
    horizon_pyramid_bottleneck_param_count,
    horizon_pyramid_decoders_param_count,
    macro_cf_decoders_param_count,
    macro_cf_planner_param_count,
)
from src.metrics import EpisodeAccumulator, compute_team_spatial_spread, mask_ally_tokens
from src.macro import (
    grid_prop_param_count,
    revisit_grid_memory_param_count,
    MACRO_NUM_OPTIONS,
    MACRO_RADIO_DIM,
    MACRO_RADIO_INTERVAL,
    MacroRadioChannel,
    SLAM_CHANNELS,
    SLAM_GRID,
    slam_actor_encoder_param_count,
    spatial_grid_memory_param_count,
)
import src.model as _model_mod
from src.model import (
    ACTION_OH_DIM,
    ARMED_REL_NAV_DIM,
    CTDECritic,
    NAV_SPLIT_TILE_FLAGS_DIM,
    STATIC_BP_CHANNELS,
    STATIC_BP_GRID,
    STATIC_MAP_CHANNELS,
    agent_env_rule_flags,
    SWM_SIGHTING_DEFAULT_CHANNELS,
    SWM_SIGHTING_DEFAULT_USE_STATIC,
    SquadPolicyWrapper,
    StaticBlueprintCache,
    TactiSwarmAgent,
    UNIT_BEARING_DIM,
    apply_stance_mask,
    armed_ego_compass_param_count,
    armed_relative_nav_features,
    classify_belief_ghost_source,
    compute_belief_grid_oob_mask,
    compute_honest_clear_fov_mask_torch,
    compute_low_cover_dilated_torch,
    compute_static_solid_grid_torch,
    compute_stance_mask,
    compute_static_cell_feats,
    directional_move_head_param_count,
    proprio_slip_param_count,
    encode_factored_action,
    gate_vq_radio_by_team_comms,
    load_checkpoint,
    masked_categorical_kl,
    spatial_wm_param_count,
    step_entity_sighting_grid,
    team_map_planner_param_count,
)
from src.voice_to_weights import (
    VOICE_EVAL_UNSEEN_DIRECTIVES,
    VOICE_EVAL_ZERO_REGEX_DIRECTIVES,
    load_voice_adapter,
    synthesize_round_transcript,
)
from src.vq_radio import (
    VQ_CODE_DIM,
    VQ_NUM_CODES,
    VQ_NUM_GROUNDED,
    VQ_OUT_DIM,
    RadioChannel,
    extract_heard_teammate_summary_targets,
    infer_grounding_targets,
    shuffle_alive_radio_embeddings,
)

BOT_NAMES = ("rush", "hold", "tactical")
HARD_CQB_BOT_NAMES = ("adaptive_cqb", "reactive_tactical_cqb", "adaptive_stack_cqb")
_GENERIC_CKPT_STEMS = frozenset({"latest", "best", "deployed", "deployed_best"})


def _opponent_label(path: str | Path) -> str:
    """Derive a human-readable label for a checkpoint path (using parent dir for generic stems)."""
    p = Path(path)
    stem = p.stem
    if stem.lower() in _GENERIC_CKPT_STEMS:
        parent_name = p.parent.name or p.resolve().parent.name
        if parent_name:
            return parent_name
    return stem or str(p)


def _disambiguate_opponent_labels(paths: Sequence[str | Path]) -> list[str]:
    """Build collision-free opponent labels across a sequence of checkpoint paths."""
    base = [_opponent_label(p) for p in paths]
    counts: dict[str, int] = {}
    for lbl in base:
        counts[lbl] = counts.get(lbl, 0) + 1
    out: list[str] = []
    used: set[str] = set()
    for p, lbl in zip(paths, base):
        cand = lbl
        if counts[lbl] > 1:
            pp = Path(p)
            parent_name = pp.parent.name or pp.resolve().parent.name
            if parent_name:
                cand = f"{parent_name}/{pp.stem}"
        if cand in used:
            idx = 2
            while f"{cand}#{idx}" in used:
                idx += 1
            cand = f"{cand}#{idx}"
        used.add(cand)
        out.append(cand)
    return out


def _elo_delta_from_wr(win_rate: float) -> float:
    """Clamped logistic Elo delta ``400 * log10(p / (1 - p))`` for ``p in [1e-4, 1 - 1e-4]``."""
    p = min(1.0 - 1e-4, max(1e-4, float(win_rate)))
    return float(400.0 * math.log10(p / (1.0 - p)))


def _spec_vision_range(spec: Any) -> float:
    """Return effective preset vision range matching C99 ``core_reset.inc``."""
    vr = float(getattr(spec, "vision_range", DEFAULT_VISION_RANGE))
    return float(DEFAULT_VISION_RANGE) if vr <= 1.0 else vr


def _preset_vision_range(preset_id: int) -> float:
    """Return effective vision range for ``preset_id``."""
    return _spec_vision_range(preset_mutator(preset_id=preset_id, map_seed=1))


def _needs_nav_obs(obj: Any) -> bool:
    """Return True if ``obj`` requires ``nav_obs`` (nav encoder, dir_move_head, or ego move_mask)."""
    return bool(
        getattr(obj, "use_nav_obs", False)
        or getattr(obj, "use_dir_move_head", False)
        or (getattr(obj, "use_move_mask", False) and getattr(obj, "ego_move_frame", False))
    )


def _bot_needs_nav_obs(obj: Any) -> bool:
    """Return True if a scripted bot reads ``obs.nav_obs`` (CQB guards or nav_obs avoidance)."""
    return isinstance(obj, ScriptedSquadBot) and bool(
        getattr(obj, "ammo_cqb", False) or getattr(obj, "use_nav_obs_avoid", False)
    )


def _multimodal_obs_flags(agents: Sequence[Any]) -> tuple[bool, bool]:
    """``(include_audio_obs, include_vis_obs)`` an eval env needs for ``agents`` (CT-4 stems).

    Without them a ``use_audio_stem`` / ``use_pixel_stem`` agent gets ``audio_obs = vis_obs = None``
    from ``TactiSwarmVecEnv`` and plays deaf and blind.
    """
    return (
        any(bool(getattr(ag, "use_audio_stem", False)) for ag in agents),
        any(bool(getattr(ag, "use_pixel_stem", False)) for ag in agents),
    )


def _shared_vis_refresh_stride(players: Sequence[Any]) -> int:
    """The ``vis_refresh_stride`` for an eval env whose pixel frames ``players`` read (issue #355).

    Each player is a ``TactiSwarmAgent`` (``make_policy`` wraps it in a ``SquadPolicyWrapper``), a
    ``SquadPolicyWrapper``, or a scripted bot. The env renders on one stride, so it staggers only
    when every pixel-stem player shares the same ``visual_refresh_stride``. Another driver of a
    pixel-stem agent's ``act`` makes it ``1`` (render every crop): its tick alignment is unknown.
    ``SquadPolicyWrapper`` qualifies because it passes ``team_size`` to ``act``, gives it each
    team's agents in env order, and resets an env's streams through ``reset_envs``.
    """
    strides: set[int] = set()
    for player in players:
        agent = player if isinstance(player, TactiSwarmAgent) else getattr(player, "agent", None)
        if not bool(getattr(agent, "use_pixel_stem", False)):
            continue
        if not isinstance(player, (TactiSwarmAgent, SquadPolicyWrapper)):
            return 1
        strides.add(max(1, int(getattr(agent, "visual_refresh_stride", 1))))
    return strides.pop() if len(strides) == 1 else 1


def _learner_modal_obs(obs: Any, agent: Any, sl: slice, device: torch.device | str) -> dict[str, torch.Tensor | None]:
    """``audio_obs`` / ``vis_obs`` kwargs for a direct ``agent.act`` call on the agent slots ``sl``.

    Probes that call ``agent.act`` themselves (instead of going through ``SquadPolicyWrapper``) need
    this next to the env's ``include_audio_obs`` / ``include_vis_obs``: each value is the team slice
    flattened to ``(n_envs * len(sl), ...)``, in the same row order as ``self_obs``, or ``None`` when
    the agent has no such stem or the env does not render it.
    """
    out: dict[str, torch.Tensor | None] = {"audio_obs": None, "vis_obs": None}
    for key, flag in (("audio_obs", "use_audio_stem"), ("vis_obs", "use_pixel_stem")):
        raw = getattr(obs, key, None)
        if raw is None or not bool(getattr(agent, flag, False)):
            continue
        # A copy, never a view: env.step refills ``obs`` in place, and torch.from_numpy(...).to("cpu")
        # would otherwise alias that buffer.
        sub = np.array(raw[:, sl], dtype=np.float32, copy=True)
        out[key] = torch.from_numpy(sub.reshape(-1, *sub.shape[2:])).to(device)
    return out


def _effective_visual_inputs(agent: Any, state: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The visual tokens and ``(B, K_vis)`` valid mask the last ``agent.act`` call fed its encoder.

    ``act`` latches pixel-stem tokens across ticks when ``visual_refresh_stride > 1``, so a replay
    that re-encodes stored observations must reuse these tokens (read from the ``state`` that call
    returned) rather than re-run the pixel stem. ``(None, None)`` for an agent without a pixel stem.
    """
    if not bool(getattr(agent, "use_pixel_stem", False)):
        return None, None
    tok = getattr(state, "latched_vis_tokens", None)
    valid = getattr(state, "latched_vis_valid", None)
    if tok is None or valid is None:
        return None, None
    return tok, valid.unsqueeze(-1).expand(int(tok.shape[0]), int(tok.shape[1]))


def _gather_split_team_array(
    arr: np.ndarray,
    n_blue: int,
    n_red: int,
    ts: int,
    *,
    copy: bool = False,
    dtype: Any = None,
) -> np.ndarray:
    """Gather learner slots from a sorted ``[0..0, 1..1]`` ``(n_blue+n_red, 2*ts, ...)`` array."""
    if n_red <= 0:
        sub = arr[:, :ts]
        if copy or dtype is not None:
            return np.array(sub, dtype=dtype, copy=True)
        return np.ascontiguousarray(sub)
    if n_blue <= 0:
        sub = arr[:, ts : 2 * ts]
        if copy or dtype is not None:
            return np.array(sub, dtype=dtype, copy=True)
        return np.ascontiguousarray(sub)
    out = np.concatenate((arr[:n_blue, :ts], arr[n_blue:, ts : 2 * ts]), axis=0)
    if dtype is not None and out.dtype != dtype:
        return out.astype(dtype, copy=False)
    return out


def _gather_split_modal_obs(
    obs: Any,
    agent: Any,
    n_blue: int,
    n_red: int,
    ts: int,
    device: torch.device | str,
) -> dict[str, torch.Tensor | None]:
    """Split-team counterpart of ``_learner_modal_obs`` for sorted ``[0..0, 1..1]`` batches."""
    out: dict[str, torch.Tensor | None] = {"audio_obs": None, "vis_obs": None}
    for key, flag in (("audio_obs", "use_audio_stem"), ("vis_obs", "use_pixel_stem")):
        raw = getattr(obs, key, None)
        if raw is None or not bool(getattr(agent, flag, False)):
            continue
        sub = _gather_split_team_array(raw, n_blue, n_red, ts, copy=True, dtype=np.float32)
        out[key] = torch.from_numpy(sub.reshape(-1, *sub.shape[2:])).to(device)
    return out


class _ActionPackD2H:
    """Pack uint8 action tensors into a single D2H transfer (async pinned + event on CUDA)."""

    def __init__(self, device: torch.device) -> None:
        self._is_cuda = device.type == "cuda"
        self._pin: torch.Tensor | None = None
        self._event: Any = None

    def enqueue(self, cols: Sequence[torch.Tensor], n_envs: int, ts: int) -> np.ndarray | None:
        stacked = torch.stack([c.reshape(n_envs, ts) for c in cols], dim=-1).to(torch.uint8)
        if not self._is_cuda:
            return stacked.numpy()
        if self._pin is None or self._pin.shape != stacked.shape:
            self._pin = torch.empty(stacked.shape, dtype=torch.uint8, pin_memory=True)
            self._event = torch.cuda.Event()
        self._pin.copy_(stacked, non_blocking=True)
        self._event.record()
        return None

    def finish(self, sync_arr: np.ndarray | None) -> np.ndarray:
        if sync_arr is not None:
            return sync_arr
        assert self._event is not None and self._pin is not None
        self._event.synchronize()
        return self._pin.numpy()


SELECTION_SEED = 17
REPORT_SEED = 23
DEFAULT_EVAL_SECTIONS = "bots,mask,radio_ablation,presets,jepa,radio,voice,nano"
EVAL_PRESETS: dict[str, dict[str, Any]] = {
    "screen": {
        "seed": SELECTION_SEED,
        "episodes": 32,
        "sections": "bots",
        "save_paired_wins": True,
    },
    "confirm": {
        "seed": REPORT_SEED,
        "episodes": 64,
        "sections": "bots,mask,jepa,critic,nano",
        "save_paired_wins": True,
    },
}


def _assert_no_human_cont_aim(rule_flags_or: int, *, context: str | None = None) -> None:
    """Strictly forbid TS_RULE_HUMAN_CONT_AIM (bit 20) in all held-out evaluation paths."""
    if (int(rule_flags_or) & int(RULE_HUMAN_CONT_AIM)) != 0:
        where = f" ({context})" if context else ""
        raise ValueError(
            f"TS_RULE_HUMAN_CONT_AIM (RULE_HUMAN_CONT_AIM, bit 20) is strictly forbidden in eval_v2{where}; "
            "continuous 0.5-deg mouse aim is a Human Drop-In QoL mode only."
        )


def _assert_no_km2_voice_only(
    agent: Any, resolved_rule_flags: int, *, context: str | None = None
) -> None:
    """Reject KM-2 dynamic overlay planner under TS_RULE_COMMS_VOICE_ONLY (bit 28 not in rule_card)."""
    if bool(getattr(agent, "use_dynamic_map_planner", False)) and (
        int(resolved_rule_flags) & int(RULE_COMMS_VOICE_ONLY)
    ):
        where = f" ({context})" if context else ""
        raise ValueError(
            f"use_dynamic_map_planner=True cannot run with TS_RULE_COMMS_VOICE_ONLY{where} "
            "(bit 28 is not represented in rule_card[0..15])"
        )


def _apply_rule_flags(spec: Any, rule_flags_or: int = 0, rule_flags_clear: int = 0) -> None:
    """Apply additive OR bits and subtractive CLEAR bits onto a TSMutatorSpec."""
    rf = int(spec.rule_flags)
    if rule_flags_or:
        rf |= int(rule_flags_or)
    if rule_flags_clear:
        rf &= ~int(rule_flags_clear)
    spec.rule_flags = rf


ROUND_LOOP_MARGIN_TICKS = 16


def round_loop_ticks(specs: Sequence[Any]) -> int:
    """Ticks a rollout loop needs so every round in ``specs`` ends on its own (#211).

    The C core applies the round timeout (``spec.max_ticks``) only while no bomb is
    armed. A plant just before the timeout extends the round by up to the bomb fuse
    (``spec.plant_fuse_ticks``), so a loop of only ``spec.max_ticks`` (or of a fixed
    750 ticks) cuts late-plant rounds before the bomb explodes or is defused. Such a
    cut round keeps ``winner == -1`` and no terminal ``round_win`` reward.

    The C core's ``sanitize_spec`` replaces a zero ``max_ticks`` with the map's
    default (``ts_map_default_max_ticks``, 700 on 64×64 maps and 1000–1500 on
    large maps) and a zero ``plant_fuse_ticks`` with at most ``DEFAULT_FUSE_TICKS``,
    so a zero is sized here via ``spec_max_ticks_bound`` (#215).
    """
    return (
        max(
            spec_max_ticks_bound(sp) + (int(sp.plant_fuse_ticks) or DEFAULT_FUSE_TICKS)
            for sp in specs
        )
        + ROUND_LOOP_MARGIN_TICKS
    )


def wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial win-rate proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


REALISM_GATES: dict[str, tuple[str, float]] = {
    "mean_rot_deg_s": ("<=", 95.0),
    "full_360_spins_per_round": ("<=", 0.5),
    "backpedal_move_frac": ("<=", 0.12),
    "pings_per_min": ("<=", 18.0),
    "ping_precision_5m": (">=", 0.65),
    "spawn_util_dump_frac": ("<=", 0.05),
    "sprint_exhaust_exploit_ticks": ("<=", 0.0),
    "shield_flicker_hz": ("<=", 0.5),
    "ally_body_shot_frac": ("<=", 0.0),
    "enemies_blinded_per_round": (">=", 0.25),
    "smoke_los_blocks_per_round": (">=", 8.0),
    "cover_blocks_per_round": (">=", 2.0),
    "shield_blocks_per_round": (">=", 0.8),
    "shots_fired_from_cover_frac": (">=", 0.30),
}


@dataclass
class RealismStats:
    """Raw behavioral realism counts for one team across N episodes (zero snapshots / zero ABI delta)."""

    episodes: int = 0
    total_round_ticks: int = 0
    rot_sum_deg: float = 0.0
    rot_ticks: int = 0
    full_360_spins: int = 0
    move_ticks: int = 0
    backpedal_ticks: int = 0
    pings_total: int = 0
    pings_evaluated: int = 0
    pings_within_5m: int = 0
    util_throws: int = 0
    spawn_util_dumps: int = 0
    sprint_exhaust_exploit_ticks: int = 0
    breacher_alive_ticks: int = 0
    shield_toggles: int = 0
    shots_fired: int = 0
    shots_from_cover: int = 0
    shots_near_cover: int = 0
    shots_from_crouch: int = 0
    shots_from_lean: int = 0
    ally_body_shots: int = 0
    enemies_blinded: float = 0.0
    smoke_los_blocks: float = 0.0
    cover_blocks: float = 0.0
    shield_blocks: float = 0.0
    he_util_throws: int = 0
    he_spawn_dumps: int = 0
    he_thrown: float = 0.0
    he_enemy_dmg: float = 0.0
    he_kills: float = 0.0
    total_kills: float = 0.0
    he_self_dmg: float = 0.0
    he_self_kills: float = 0.0
    he_ff_dmg: float = 0.0
    he_doors_breached: float = 0.0
    # RFC #188 M0 move-vs-shoot baseline counters (see _MoveDisciplineState for exact definitions)
    shots_moving: int = 0
    shots_displacing: int = 0
    sprint_exits: int = 0
    sprint_exit_instant_shots: int = 0
    shots_post_sprint: int = 0
    vault_landings: int = 0
    vault_landing_instant_shots: int = 0
    shots_post_vault: int = 0
    deaths: int = 0
    tagged_deaths: int = 0
    tag_observed: bool = False
    evade_starts: int = 0
    non_combat_evades: int = 0

    def merge(self, other: "RealismStats") -> "RealismStats":
        return RealismStats(
            episodes=self.episodes + other.episodes,
            total_round_ticks=self.total_round_ticks + other.total_round_ticks,
            rot_sum_deg=self.rot_sum_deg + other.rot_sum_deg,
            rot_ticks=self.rot_ticks + other.rot_ticks,
            full_360_spins=self.full_360_spins + other.full_360_spins,
            move_ticks=self.move_ticks + other.move_ticks,
            backpedal_ticks=self.backpedal_ticks + other.backpedal_ticks,
            pings_total=self.pings_total + other.pings_total,
            pings_evaluated=self.pings_evaluated + other.pings_evaluated,
            pings_within_5m=self.pings_within_5m + other.pings_within_5m,
            util_throws=self.util_throws + other.util_throws,
            spawn_util_dumps=self.spawn_util_dumps + other.spawn_util_dumps,
            sprint_exhaust_exploit_ticks=self.sprint_exhaust_exploit_ticks + other.sprint_exhaust_exploit_ticks,
            breacher_alive_ticks=self.breacher_alive_ticks + other.breacher_alive_ticks,
            shield_toggles=self.shield_toggles + other.shield_toggles,
            shots_fired=self.shots_fired + other.shots_fired,
            shots_from_cover=self.shots_from_cover + other.shots_from_cover,
            shots_near_cover=self.shots_near_cover + other.shots_near_cover,
            shots_from_crouch=self.shots_from_crouch + other.shots_from_crouch,
            shots_from_lean=self.shots_from_lean + other.shots_from_lean,
            ally_body_shots=self.ally_body_shots + other.ally_body_shots,
            enemies_blinded=self.enemies_blinded + other.enemies_blinded,
            smoke_los_blocks=self.smoke_los_blocks + other.smoke_los_blocks,
            cover_blocks=self.cover_blocks + other.cover_blocks,
            shield_blocks=self.shield_blocks + other.shield_blocks,
            he_util_throws=self.he_util_throws + other.he_util_throws,
            he_spawn_dumps=self.he_spawn_dumps + other.he_spawn_dumps,
            he_thrown=self.he_thrown + other.he_thrown,
            he_enemy_dmg=self.he_enemy_dmg + other.he_enemy_dmg,
            he_kills=self.he_kills + other.he_kills,
            total_kills=self.total_kills + other.total_kills,
            he_self_dmg=self.he_self_dmg + other.he_self_dmg,
            he_self_kills=self.he_self_kills + other.he_self_kills,
            he_ff_dmg=self.he_ff_dmg + other.he_ff_dmg,
            he_doors_breached=self.he_doors_breached + other.he_doors_breached,
            shots_moving=self.shots_moving + other.shots_moving,
            shots_displacing=self.shots_displacing + other.shots_displacing,
            sprint_exits=self.sprint_exits + other.sprint_exits,
            sprint_exit_instant_shots=self.sprint_exit_instant_shots + other.sprint_exit_instant_shots,
            shots_post_sprint=self.shots_post_sprint + other.shots_post_sprint,
            vault_landings=self.vault_landings + other.vault_landings,
            vault_landing_instant_shots=self.vault_landing_instant_shots + other.vault_landing_instant_shots,
            shots_post_vault=self.shots_post_vault + other.shots_post_vault,
            deaths=self.deaths + other.deaths,
            tagged_deaths=self.tagged_deaths + other.tagged_deaths,
            tag_observed=self.tag_observed or other.tag_observed,
            evade_starts=self.evade_starts + other.evade_starts,
            non_combat_evades=self.non_combat_evades + other.non_combat_evades,
        )

    def summarize_move_discipline(self) -> dict[str, Any]:
        """RFC #188 M0 move-vs-shoot baseline metrics (informational; not part of REALISM_GATES).

        Every ``*_frac`` is over ``shots_fired``; every ``*_rate`` is over its event count.
        ``tagged_death_frac`` is ``None`` when the tag state could not be read (non-CPU env).
        """
        sf = self.shots_fired

        def _r(num: int, den: int) -> float:
            return round(num / den, 4) if den > 0 else 0.0

        return {
            "moving_shot_frac": _r(self.shots_moving, sf),
            "displacing_shot_frac": _r(self.shots_displacing, sf),
            "post_sprint_shot_frac": _r(self.shots_post_sprint, sf),
            "sprint_exit_instant_shot_rate": _r(self.sprint_exit_instant_shots, self.sprint_exits),
            "post_vault_shot_frac": _r(self.shots_post_vault, sf),
            "vault_landing_instant_shot_rate": _r(self.vault_landing_instant_shots, self.vault_landings),
            "tagged_death_frac": _r(self.tagged_deaths, self.deaths) if self.tag_observed else None,
            # RFC #188 M3 anti-spam gate (per team-round); 0 without TS_RULE_DYNAMIC_MOVEMENT
            "evades_per_round": round(self.evade_starts / max(1, self.episodes), 4),
            "non_combat_evades_per_round": round(self.non_combat_evades / max(1, self.episodes), 4),
            "counts": {
                "shots_fired": int(sf),
                "shots_moving": int(self.shots_moving),
                "shots_displacing": int(self.shots_displacing),
                "sprint_exits": int(self.sprint_exits),
                "sprint_exit_instant_shots": int(self.sprint_exit_instant_shots),
                "shots_post_sprint": int(self.shots_post_sprint),
                "vault_landings": int(self.vault_landings),
                "vault_landing_instant_shots": int(self.vault_landing_instant_shots),
                "shots_post_vault": int(self.shots_post_vault),
                "deaths": int(self.deaths),
                "tagged_deaths": int(self.tagged_deaths),
                "evade_starts": int(self.evade_starts),
                "non_combat_evades": int(self.non_combat_evades),
            },
        }

    def summarize_he(self) -> dict[str, Any]:
        """Slice H3a / RFC §6.3 HE grenade scorecard metrics."""
        n_ep = max(1, self.episodes)
        return {
            "episodes": int(self.episodes),
            "he_thrown_per_round": round(self.he_thrown / n_ep, 3),
            "he_enemy_dmg_per_throw": (
                round(self.he_enemy_dmg / self.he_thrown, 3) if self.he_thrown > 0 else 0.0
            ),
            "he_kills_per_round": round(self.he_kills / n_ep, 3),
            "firearm_kill_share": (
                round(max(0.0, self.total_kills - self.he_kills) / self.total_kills, 4)
                if self.total_kills > 0
                else 1.0
            ),
            "he_spawn_dump_frac": (
                round(self.he_spawn_dumps / self.he_util_throws, 4) if self.he_util_throws > 0 else 0.0
            ),
            "he_self_dmg_per_round": round(self.he_self_dmg / n_ep, 3),
            "he_self_kills_per_round": round(self.he_self_kills / n_ep, 4),
            "he_ff_dmg_per_round": round(self.he_ff_dmg / n_ep, 3),
            "he_doors_breached_per_round": round(self.he_doors_breached / n_ep, 3),
        }

    def summarize(self) -> dict[str, Any]:
        n_ep = max(1, self.episodes)
        battle_min = max(self.total_round_ticks / 1200.0, 1e-6)
        metrics: dict[str, Any] = {
            "episodes": int(self.episodes),
            "mean_rot_deg_s": round((self.rot_sum_deg / self.rot_ticks) * 20.0, 2) if self.rot_ticks > 0 else 0.0,
            "full_360_spins_per_round": round(self.full_360_spins / n_ep, 3),
            "backpedal_move_frac": round(self.backpedal_ticks / self.move_ticks, 4) if self.move_ticks > 0 else 0.0,
            "pings_per_min": round(self.pings_total / battle_min, 2),
            "ping_precision_5m": (
                round(self.pings_within_5m / self.pings_evaluated, 4) if self.pings_evaluated > 0 else None
            ),
            "spawn_util_dump_frac": (
                round(self.spawn_util_dumps / self.util_throws, 4) if self.util_throws > 0 else 0.0
            ),
            "sprint_exhaust_exploit_ticks": int(self.sprint_exhaust_exploit_ticks),
            "shield_flicker_hz": (
                round(self.shield_toggles / (self.breacher_alive_ticks / 20.0), 3)
                if self.breacher_alive_ticks > 0
                else 0.0
            ),
            "ally_body_shot_frac": (
                round(self.ally_body_shots / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "shots_fired_from_cover_frac": (
                round(self.shots_from_cover / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "shots_fired_from_active_cover_frac": (
                round(self.shots_from_cover / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "shots_fired_near_cover_frac": (
                round(self.shots_near_cover / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "shots_fired_from_crouch_frac": (
                round(self.shots_from_crouch / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "shots_fired_from_lean_frac": (
                round(self.shots_from_lean / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "enemies_blinded_per_round": round(self.enemies_blinded / n_ep, 3),
            "smoke_los_blocks_per_round": round(self.smoke_los_blocks / n_ep, 3),
            "cover_blocks_per_round": round(self.cover_blocks / n_ep, 3),
            "shield_blocks_per_round": round(self.shield_blocks / n_ep, 3),
            **{k: v for k, v in self.summarize_he().items() if k != "episodes"},
            "move_discipline": self.summarize_move_discipline(),
            "counts": {
                "pings_total": int(self.pings_total),
                "pings_evaluated": int(self.pings_evaluated),
                "util_throws": int(self.util_throws),
                "he_util_throws": int(self.he_util_throws),
                "he_spawn_dumps": int(self.he_spawn_dumps),
                "he_thrown": int(round(self.he_thrown)),
                "he_kills": int(round(self.he_kills)),
                "he_self_kills": int(round(self.he_self_kills)),
                "he_doors_breached": int(round(self.he_doors_breached)),
                "shots_fired": int(self.shots_fired),
                "shots_from_cover": int(self.shots_from_cover),
                "shots_near_cover": int(self.shots_near_cover),
                "shots_from_crouch": int(self.shots_from_crouch),
                "shots_from_lean": int(self.shots_from_lean),
                "full_360_spins": int(self.full_360_spins),
            },
        }
        gates: dict[str, bool] = {}
        for k, (op, thr) in REALISM_GATES.items():
            val = metrics.get(k)
            if val is None:
                gates[k] = True  # No pings sent -> precision gate vacuously clean
            elif op == "<=":
                gates[k] = bool(float(val) <= thr)
            else:
                gates[k] = bool(float(val) >= thr)
        metrics["gates"] = gates
        metrics["gates_passed"] = int(sum(1 for v in gates.values() if v))
        metrics["gates_total"] = int(len(gates))
        return metrics


def _ray_circle_hit_t(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    radius: float,
    max_t: float,
) -> float:
    mx = ox - cx
    my = oy - cy
    b = mx * dx + my * dy
    c = mx * mx + my * my - radius * radius
    if c > 0.0 and b > 0.0:
        return -1.0
    disc = b * b - c
    if disc < 0.0:
        return -1.0
    t = -b - math.sqrt(disc)
    if t < 0.0:
        t = 0.0
    return t if t < max_t else -1.0


def _raycast_tile_dist(
    tiles: np.ndarray,
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    max_t: float,
    *,
    pierce_thin: bool = False,
) -> float:
    """2D DDA distance to first blocking tile (WALL, DOOR, or THIN_COVER unless PAPER_WALLS)."""
    h, w = tiles.shape
    mx = int(math.floor(ox))
    my = int(math.floor(oy))
    if mx < 0 or mx >= w or my < 0 or my >= h:
        return 0.0

    def _blocks(tv: int) -> bool:
        return tv == TILE_WALL or tv == TILE_DOOR or (not pierce_thin and tv == TILE_THIN_COVER)

    if _blocks(int(tiles[my, mx])):
        return 0.0

    ddx = abs(1.0 / dx) if abs(dx) > 1e-8 else 1e30
    ddy = abs(1.0 / dy) if abs(dy) > 1e-8 else 1e30
    if dx < 0.0:
        step_x = -1
        sdx = (ox - mx) * ddx
    else:
        step_x = 1
        sdx = (mx + 1.0 - ox) * ddx
    if dy < 0.0:
        step_y = -1
        sdy = (oy - my) * ddy
    else:
        step_y = 1
        sdy = (my + 1.0 - oy) * ddy

    t = 0.0
    while t < max_t:
        if sdx < sdy:
            t = sdx
            sdx += ddx
            mx += step_x
        else:
            t = sdy
            sdy += ddy
            my += step_y
        if t >= max_t:
            return max_t
        if mx < 0 or mx >= w or my < 0 or my >= h:
            return t
        if _blocks(int(tiles[my, mx])):
            return t
    return max_t


_AIM_WEAPON_KEYS: tuple[str, ...] = ("SG", "AR", "DMR")
_AIM_HIT_TRACER_KINDS: frozenset[int] = frozenset(
    (TRACER_FLESH, TRACER_FLANK_FLESH, TRACER_HELMET_DINK, TRACER_SHIELD_CLANG)
)


def _wrap_pi_scalar(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _segment_crosses_low_cover(
    tiles: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> bool:
    """Exact DDA mirror of ``sim/tactiswarm_core.c:segment_crosses_low_cover_ex``."""
    dx = x1 - x0
    dy = y1 - y0
    dist2 = dx * dx + dy * dy
    if dist2 < 1e-8:
        return False
    dist = math.sqrt(dist2)
    inv_d = 1.0 / dist
    ux = dx * inv_d
    uy = dy * inv_d
    h, w = tiles.shape
    mx = int(math.floor(x0))
    my = int(math.floor(y0))
    ddx = abs(1.0 / ux) if abs(ux) > 1e-7 else 1e30
    ddy = abs(1.0 / uy) if abs(uy) > 1e-7 else 1e30
    if ux < 0.0:
        step_x = -1
        sdx = (x0 - mx) * ddx
    else:
        step_x = 1
        sdx = (mx + 1.0 - x0) * ddx
    if uy < 0.0:
        step_y = -1
        sdy = (y0 - my) * ddy
    else:
        step_y = 1
        sdy = (my + 1.0 - y0) * ddy
    max_target_d2 = 1.45 * 1.45
    min_shooter_d2 = 1.50 * 1.50
    for _ in range(280):
        if sdx < sdy:
            t = sdx
            sdx += ddx
            mx += step_x
        else:
            t = sdy
            sdy += ddy
            my += step_y
        if t >= dist:
            break
        if 0 <= mx < w and 0 <= my < h and int(tiles[my, mx]) == TILE_LOW_COVER:
            cx = mx + 0.5
            cy = my + 0.5
            dtx = cx - x1
            dty = cy - y1
            dsx = cx - x0
            dsy = cy - y0
            if (dtx * dtx + dty * dty) <= max_target_d2 and (dsx * dsx + dsy * dsy) >= min_shooter_d2:
                return True
    return False


def _segment_smoke_chord(
    smokes: Sequence[tuple[float, float, float]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> float:
    """Total optical chord length (m) of segment ``(x0,y0)->(x1,y1)`` inside the union of active smoke disks."""
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6 or not smokes:
        return 0.0
    inv_d = 1.0 / dist
    ux = dx * inv_d
    uy = dy * inv_d
    intervals: list[tuple[float, float]] = []
    for sx, sy, sr in smokes:
        cx = sx - x0
        cy = sy - y0
        proj = cx * ux + cy * uy
        perp = cx * uy - cy * ux
        disc = sr * sr - perp * perp
        if disc <= 0.0:
            continue
        half = math.sqrt(disc)
        t_enter = max(0.0, proj - half)
        t_exit = min(dist, proj + half)
        if t_exit > t_enter:
            intervals.append((t_enter, t_exit))
    if not intervals:
        return 0.0
    if len(intervals) == 1:
        return intervals[0][1] - intervals[0][0]
    intervals.sort(key=lambda iv: iv[0])
    chord = 0.0
    cur_end = 0.0
    for t_enter, t_exit in intervals:
        if t_exit > cur_end:
            chord += t_exit - max(t_enter, cur_end)
            cur_end = t_exit
    return chord


# ---------------------------------------------------------------------------
# Vertical line-of-sight & posture mirrors (#269 Item 13)
# Exact mirrors of `ts_agent_sight_z`, `ts_prone_muzzle_flash_visible`,
# `ts_is_prone_concealed`, `ts_target_spot_range`, `low_cover_occludes_z`,
# and `has_los_tiles_z` in `sim/tactiswarm_core.c` (and `viewer/diorama/vlos.js`).
# ---------------------------------------------------------------------------
_LOW_COVER_HEIGHT_M: float = 0.90
_SIGHT_Z_EPS: float = 1e-3
_LOW_COVER_H: float = _LOW_COVER_HEIGHT_M - _SIGHT_Z_EPS
_BORE_Z_OFFSET: float = 0.08
_BORE_Z_STAND: float = 1.52
_BORE_Z_CROUCH: float = 1.07
_BORE_Z_PRONE: float = 0.27
_SIGHT_Z_STAND: float = 1.60
_SIGHT_Z_CROUCH: float = 1.15
_SIGHT_Z_PRONE: float = 0.35
_LOW_COVER_SHOOTER_R: float = 1.50
_COVER_EXPOSED_MIN_OCCLUDE: float = 0.10
_COVER_HIT_R_MIN: float = 0.26
_PRONE_MUZZLE_FLASH_Z: float = 1.05
_PRONE_CONCEAL_RANGE_MULT: float = 0.45
_SMOKE_CQB_VIS_RANGE: float = 2.20
_LEAN_OFFSET_M: float = 0.35

# Bit layout of `env.get_agent_posture()` (`ts_agent_posture_flags` in sim/tactiswarm_core.c)
_POSTURE_BIT_CROUCH: int = 1
_POSTURE_BIT_LEAN_LEFT: int = 2
_POSTURE_BIT_LEAN_RIGHT: int = 4
_POSTURE_BIT_PRONE: int = 8
_POSTURE_BIT_SHIFT: int = 16
_POSTURE_BIT_PRONE_REVEALED: int = 32
_POSTURE_BIT_PRONE_CONCEALED: int = 64


def _sight_z_from_crouched(crouched: int, vault_ticks: int = 0) -> float:
    """Mirror ``sim/tactiswarm_core.c:ts_agent_sight_z`` from raw ``crouched`` and ``vault_ticks``."""
    if vault_ticks > 0 or crouched == 0:
        return _SIGHT_Z_STAND
    if crouched >= 2:
        return _SIGHT_Z_PRONE
    return _SIGHT_Z_CROUCH


def _bore_z_from_crouched(crouched: int, vault_ticks: int = 0) -> float:
    """Mirror ``sim/tactiswarm_core.c:ts_agent_bore_z`` from raw ``crouched`` and ``vault_ticks``."""
    if vault_ticks > 0 or crouched == 0:
        return _BORE_Z_STAND
    if crouched >= 2:
        return _BORE_Z_PRONE
    return _BORE_Z_CROUCH


def _sight_z_from_posture(posture_flags: int, *, vaulting: bool = False) -> float:
    """Mirror ``sim/tactiswarm_core.c:ts_agent_sight_z`` from posture bitmask + vault state."""
    if vaulting:
        return _SIGHT_Z_STAND
    pf = int(posture_flags)
    if (pf & _POSTURE_BIT_PRONE) != 0:
        return _SIGHT_Z_PRONE
    if (pf & _POSTURE_BIT_CROUCH) != 0:
        return _SIGHT_Z_CROUCH
    return _SIGHT_Z_STAND


def _target_sight_z_from_posture(posture_flags: int, *, vaulting: bool = False) -> float:
    """Target sight height (m), lifting prone targets to 1.05 m while ``prone_revealed`` (bit 5)."""
    z = _sight_z_from_posture(posture_flags, vaulting=vaulting)
    if (int(posture_flags) & _POSTURE_BIT_PRONE_REVEALED) != 0 and z < _PRONE_MUZZLE_FLASH_Z:
        return _PRONE_MUZZLE_FLASH_Z
    return z


def _is_prone_concealed_posture(posture_flags: int) -> bool:
    """True when ``prone_concealed`` (bit 6 of ``ts_agent_posture_flags``) is active."""
    return (int(posture_flags) & _POSTURE_BIT_PRONE_CONCEALED) != 0


def _lean_eye_xy(x: float, y: float, ca: float, sa: float, posture_flags: int) -> tuple[float, float]:
    """Apply corner-lean eye offset (±0.35 m perpendicular to aim) from posture bits 1..2."""
    pf = int(posture_flags)
    if (pf & _POSTURE_BIT_LEAN_RIGHT) != 0:
        return (x + (-sa) * _LEAN_OFFSET_M, y + ca * _LEAN_OFFSET_M)
    if (pf & _POSTURE_BIT_LEAN_LEFT) != 0:
        return (x - (-sa) * _LEAN_OFFSET_M, y - ca * _LEAN_OFFSET_M)
    return (x, y)


def _posture_bits_from_raw_agent(ag: object) -> int:
    """Fallback posture bitmask from a raw ctypes ``_TSAgent`` when ``get_agent_posture`` is absent."""
    crouched = int(getattr(ag, "crouched", 0))
    manual_crouch = int(getattr(ag, "manual_crouch", 0))
    shift_ticks = manual_crouch >> 2
    raw_prone_rev = int(getattr(ag, "prone_reveal_ticks", 0))
    prone_rev = raw_prone_rev & 0x07
    prone_conceal_cd = (raw_prone_rev >> 3) & 0x1F
    muzzle_rev = (int(getattr(ag, "shield_raise_cd", 0)) >> 4) & 0x0F
    vault_ticks = int(getattr(ag, "vault_ticks", 0))
    evade_ticks = int(getattr(ag, "evade_ticks", 0))
    alive = int(getattr(ag, "alive", 1))
    vx = float(getattr(ag, "vx", 0.0))
    vy = float(getattr(ag, "vy", 0.0))
    is_concealed = (
        alive != 0
        and crouched >= 2
        and shift_ticks == 0
        and vault_ticks == 0
        and evade_ticks == 0
        and prone_rev == 0
        and prone_conceal_cd == 0
        and muzzle_rev == 0
        and (vx * vx + vy * vy) <= (0.20 * 0.20)
    )
    return (
        (_POSTURE_BIT_CROUCH if crouched > 0 else 0)
        | (_POSTURE_BIT_PRONE if crouched >= 2 else 0)
        | (_POSTURE_BIT_SHIFT if shift_ticks != 0 else 0)
        | (_POSTURE_BIT_PRONE_REVEALED if prone_rev > 0 else 0)
        | (_POSTURE_BIT_PRONE_CONCEALED if is_concealed else 0)
    )


def _low_cover_occludes_dir(
    tiles: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> bool:
    """Exact directed DDA mirror of ``sim/tactiswarm_core.c:low_cover_occludes_dir``."""
    if z0 >= _LOW_COVER_H and z1 >= _LOW_COVER_H:
        return False
    dx = x1 - x0
    dy = y1 - y0
    dist2 = dx * dx + dy * dy
    if dist2 < 1e-8:
        return False
    dist = math.sqrt(dist2)
    inv_d = 1.0 / dist
    ux = dx * inv_d
    uy = dy * inv_d
    dz_per_m = (z1 - z0) * inv_d

    h, w = tiles.shape
    map_x = int(math.floor(x0))
    map_y = int(math.floor(y0))
    delta_x = abs(1.0 / ux) if abs(ux) > 1e-7 else 1e30
    delta_y = abs(1.0 / uy) if abs(uy) > 1e-7 else 1e30
    if ux < 0.0:
        step_x = -1
        side_x = (x0 - map_x) * delta_x
    else:
        step_x = 1
        side_x = (map_x + 1.0 - x0) * delta_x
    if uy < 0.0:
        step_y = -1
        side_y = (y0 - map_y) * delta_y
    else:
        step_y = 1
        side_y = (map_y + 1.0 - y0) * delta_y

    t_in = 0.0
    for _ in range(280):
        t_out = min(side_x if side_x < side_y else side_y, dist)
        if 0 <= map_x < w and 0 <= map_y < h and int(tiles[map_y, map_x]) == TILE_LOW_COVER:
            z_in = z0 + dz_per_m * t_in
            z_out = z0 + dz_per_m * t_out
            if (z_in if z_in < z_out else z_out) < _LOW_COVER_H:
                return True
        if t_out >= dist:
            break
        t_in = t_out
        if side_x < side_y:
            side_x += delta_x
            map_x += step_x
        else:
            side_y += delta_y
            map_y += step_y
    return False


def _low_cover_occludes_z(
    tiles: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> bool:
    """Exact symmetric mirror of ``sim/tactiswarm_core.c:low_cover_occludes_z``."""
    if z0 >= _LOW_COVER_H and z1 >= _LOW_COVER_H:
        return False
    return _low_cover_occludes_dir(tiles, x0, y0, z0, x1, y1, z1) or _low_cover_occludes_dir(
        tiles, x1, y1, z1, x0, y0, z0
    )


def _low_cover_min_z_dir(
    tiles: np.ndarray,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    sx: float,
    sy: float,
    z0: float,
    *,
    reverse: bool,
) -> float:
    """Single-direction DDA pass for ``_low_cover_min_z`` (mirrors ``sim/tactiswarm_core.c``)."""
    dx = rx1 - rx0
    dy = ry1 - ry0
    dist2 = dx * dx + dy * dy
    if dist2 < 1e-8:
        return 0.0
    dist = math.sqrt(dist2)
    inv_d = 1.0 / dist
    ux = dx * inv_d
    uy = dy * inv_d

    h, w = tiles.shape
    map_x = int(math.floor(rx0))
    map_y = int(math.floor(ry0))
    delta_x = abs(1.0 / ux) if abs(ux) > 1e-7 else 1e30
    delta_y = abs(1.0 / uy) if abs(uy) > 1e-7 else 1e30
    if ux < 0.0:
        step_x = -1
        side_x = (rx0 - map_x) * delta_x
    else:
        step_x = 1
        side_x = (map_x + 1.0 - rx0) * delta_x
    if uy < 0.0:
        step_y = -1
        side_y = (ry0 - map_y) * delta_y
    else:
        step_y = 1
        side_y = (map_y + 1.0 - ry0) * delta_y

    shooter_r2 = _LOW_COVER_SHOOTER_R * _LOW_COVER_SHOOTER_R
    upright = z0 >= _LOW_COVER_HEIGHT_M
    best_z = 0.0
    t_in = 0.0
    for _ in range(280):
        t_out = min(side_x if side_x < side_y else side_y, dist)
        if 0 <= map_x < w and 0 <= map_y < h and int(tiles[map_y, map_x]) == TILE_LOW_COVER:
            if reverse:
                t_fwd_in = max(0.0, dist - t_out)
                t_fwd_out = max(0.0, dist - t_in)
            else:
                t_fwd_in = t_in
                t_fwd_out = t_out
            if (t_fwd_out - t_fwd_in) > 1e-4:
                skip_own = False
                if upright:
                    cdx = (map_x + 0.5) - sx
                    cdy = (map_y + 0.5) - sy
                    if cdx * cdx + cdy * cdy < shooter_r2:
                        skip_own = True
                if not skip_own:
                    if not upright:
                        z_cell = (
                            1e9
                            if t_fwd_in <= 1e-12
                            else z0 + (_LOW_COVER_HEIGHT_M - z0) * (dist / t_fwd_in)
                        )
                    else:
                        z_cell = (
                            0.0
                            if t_fwd_out <= 1e-12
                            else z0 + (_LOW_COVER_HEIGHT_M - z0) * (dist / t_fwd_out)
                        )
                    if z_cell > best_z:
                        best_z = z_cell
        if t_out >= dist:
            break
        t_in = t_out
        if side_x < side_y:
            side_x += delta_x
            map_x += step_x
        else:
            side_y += delta_y
            map_y += step_y
    return best_z


def _low_cover_min_z(
    tiles: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
) -> float:
    """Exact two-pass symmetric mirror of ``sim/tactiswarm_core.c:low_cover_min_z``."""
    z_fwd = _low_cover_min_z_dir(tiles, x0, y0, x1, y1, x0, y0, z0, reverse=False)
    z_rev = _low_cover_min_z_dir(tiles, x1, y1, x0, y0, x0, y0, z0, reverse=True)
    return max(0.0, z_fwd, z_rev)


def _cover_exposed_frac(z_min: float, z_top: float) -> float:
    """Mirror ``sim/tactiswarm_core.c:ts_cover_exposed_frac``: exposed silhouette fraction in [0, 1]."""
    if z_top <= 1e-6:
        return 0.0
    raw_f = max(0.0, min(1.0, (z_top - z_min) / z_top))
    return 1.0 if raw_f > (1.0 - _COVER_EXPOSED_MIN_OCCLUDE) else raw_f


def _cover_hit_radius(exposed_f: float) -> float:
    """Mirror ``sim/tactiswarm_core.c:ts_cover_hit_radius``: linear map [0, 1] -> [0.26, 0.65] m."""
    f = max(0.0, min(1.0, exposed_f))
    return _COVER_HIT_R_MIN + (0.65 - _COVER_HIT_R_MIN) * f


def _smoke_blocks_segment(
    smoke_xyr: Sequence[tuple[float, float, float]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    smoke_cqb_los: bool = False,
) -> bool:
    """Exact mirror of smoke occlusion in ``sim/tactiswarm_core.c:has_los_tiles_z``."""
    if not smoke_xyr:
        return False
    if smoke_cqb_los:
        return _segment_smoke_chord(smoke_xyr, x0, y0, x1, y1) > _SMOKE_CQB_VIS_RANGE
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-8:
        return any((x0 - sx) ** 2 + (y0 - sy) ** 2 <= sr * sr for sx, sy, sr in smoke_xyr)
    inv_d = 1.0 / dist
    ux = dx * inv_d
    uy = dy * inv_d
    for sx, sy, sr in smoke_xyr:
        proj = (sx - x0) * ux + (sy - y0) * uy
        if proj < 0.0:
            proj = 0.0
        elif proj > dist:
            proj = dist
        ex = x0 + proj * ux - sx
        ey = y0 + proj * uy - sy
        if ex * ex + ey * ey <= sr * sr:
            return True
    return False


def _has_vertical_los(
    tiles: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    smoke_xyr: Sequence[tuple[float, float, float]],
    *,
    smoke_cqb_los: bool = False,
) -> bool:
    """Exact mirror of ``sim/tactiswarm_core.c:has_los_tiles_z``."""
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return True
    ux = dx / dist
    uy = dy / dist
    t_w = _raycast_tile_dist(tiles, x0, y0, ux, uy, dist, pierce_thin=False)
    if t_w < dist - 1e-3:
        return False
    if _low_cover_occludes_z(tiles, x0, y0, z0, x1, y1, z1):
        return False
    if _smoke_blocks_segment(smoke_xyr, x0, y0, x1, y1, smoke_cqb_los=smoke_cqb_los):
        return False
    return True


def _two_pass_target_los(
    tiles: np.ndarray,
    *,
    vx: float,
    vy: float,
    z_v: float,
    tx: float,
    ty: float,
    z_t_base: float,
    target_posture: int,
    smoke_xyr: Sequence[tuple[float, float, float]],
    smoke_cqb_los: bool = False,
    target_muzzle_reveal: int = 0,
    rule_flags: int = 0,
) -> tuple[bool, bool, bool, bool]:
    """Two-pass mirror of C99 ``can_see_agent_fast`` LOS checks (after wall, range, and FOV).

    Pass 1 checks ``LOW_COVER`` at base posture height before smoke, so the B4 smoke
    muzzle-reveal override only applies when Pass 1 cleared ``LOW_COVER``. Pass 2
    (1.05 m prone muzzle-flash reveal) has no B4 smoke override, so smoke blocks a
    prone shooter behind ``LOW_COVER`` even while firing.

    Returns ``(visible, smoke_blk, b4_rev, prone_rev)``.
    """
    smoke_blk = _smoke_blocks_segment(smoke_xyr, vx, vy, tx, ty, smoke_cqb_los=smoke_cqb_los)
    b4_rev = ((int(rule_flags) & int(RULE_TACTICAL_REALISM)) != 0) and (int(target_muzzle_reveal) > 0)
    base_low = _low_cover_occludes_z(tiles, vx, vy, z_v, tx, ty, z_t_base)
    pass1_vis = (not base_low) and ((not smoke_blk) or b4_rev)
    prone_rev = (int(target_posture) & _POSTURE_BIT_PRONE_REVEALED) != 0 and z_t_base < _PRONE_MUZZLE_FLASH_Z
    low_105 = (
        _low_cover_occludes_z(tiles, vx, vy, z_v, tx, ty, _PRONE_MUZZLE_FLASH_Z)
        if (prone_rev and not pass1_vis and not smoke_blk)
        else base_low
    )
    pass2_vis = prone_rev and (not smoke_blk) and (not low_105)
    return (pass1_vis or pass2_vis), smoke_blk, b4_rev, prone_rev


def _env_los_truth_views(
    env: Any,
    n_total: int,
    n_act: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Build zero-copy ``(smoke_active, turn_bloom, shield_raise_cd)`` views over C99 ``TSEnv`` structs."""
    if n_total <= 0 or not hasattr(env, "_env_ptr"):
        return None, None, None
    raw_buf = (ctypes.c_uint8 * (n_total * _TS_ENV_STRIDE)).from_address(env._env_ptr(0).value)
    env_bytes = np.ctypeslib.as_array(raw_buf).reshape(n_total, _TS_ENV_STRIDE)
    sm_base = int(_TSEnvRaw.smokes.offset)
    sm_stride = int(ctypes.sizeof(_TSSmoke))
    smoke_active_v = np.ndarray(
        shape=(n_total, MAX_SMOKES),
        dtype=np.uint8,
        buffer=env_bytes,
        offset=sm_base + int(_TSSmoke.active.offset),
        strides=(_TS_ENV_STRIDE, sm_stride),
    )
    ag_base = int(_TSEnvRaw.agents.offset)
    ag_stride = int(ctypes.sizeof(_TSAgent))
    turn_bloom_v = np.ndarray(
        shape=(n_total, n_act),
        dtype=np.float32,
        buffer=env_bytes,
        offset=ag_base + int(_TSAgent.turn_bloom.offset),
        strides=(_TS_ENV_STRIDE, ag_stride),
    )
    shield_raise_cd_v = np.ndarray(
        shape=(n_total, n_act),
        dtype=np.uint8,
        buffer=env_bytes,
        offset=ag_base + int(_TSAgent.shield_raise_cd.offset),
        strides=(_TS_ENV_STRIDE, ag_stride),
    )
    return smoke_active_v, turn_bloom_v, shield_raise_cd_v


def _read_active_env_smokes(
    env: Any,
    smoke_active_view: np.ndarray | None,
    env_idx: int,
) -> list[tuple[float, float, float]]:
    """Return active ``(x, y, radius)`` smoke clouds directly from live C99 env state."""
    if smoke_active_view is None or not bool((smoke_active_view[env_idx] != 0).any()):
        return []
    raw = _TSEnvRaw.from_address(env._env_ptr(env_idx).value)
    out: list[tuple[float, float, float]] = []
    for si in range(MAX_SMOKES):
        sm = raw.smokes[si]
        if sm.active:
            out.append((float(sm.x), float(sm.y), float(sm.radius)))
    return out


def _enemy_has_los_to_ego(
    tiles: np.ndarray,
    *,
    ego_eye_x: float,
    ego_eye_y: float,
    ego_posture: int,
    ego_vault: bool,
    en_eye_x: float,
    en_eye_y: float,
    en_posture: int,
    en_vault: bool,
    base_vr: float,
    smoke_xyr: Sequence[tuple[float, float, float]],
    smoke_cqb_los: bool = False,
    en_blind_ticks: int = 0,
    en_turn_bloom: float = 0.0,
    en_in_smoke: bool | None = None,
    en_x: float | None = None,
    en_y: float | None = None,
    ego_muzzle_reveal: int = 0,
    rule_flags: int = 0,
) -> bool:
    """Return True iff an enemy has unobstructed 3D LOS to ego within spotting range (ignoring FOV).

    Mirrors ``can_see_agent_fast(env, enemy, ego)`` without the FOV-cone check:
    - effective enemy vision range scaled by slew-blur ``en_turn_bloom`` and clamped by inside-smoke
      fog (under ``RULE_TACTICAL_REALISM``) and flash blindness recovery (``_blind_vision_range``);
    - ``0.45x`` spotting range when ego holds a stationary non-firing prone silhouette (bit 6)
      and ``base_vr < DEFAULT_VISION_RANGE``, enemy is blinded, or enemy is inside smoke under
      ``RULE_TACTICAL_REALISM``;
    - two-pass ``LOW_COVER`` (0.90 m) and smoke LOS matching ``sim/core_los_acoustics.inc:1153-1164``:
      Pass 1 checks base posture height with the B4 ``ego_muzzle_reveal`` smoke override (under
      ``RULE_TACTICAL_REALISM``) only when Pass 1 cleared ``LOW_COVER``; Pass 2 lifts a
      ``prone_revealed`` (bit 5) shooter to 1.05 m without the B4 smoke override;
    - ``SMOKE_CQB_LOS`` (> 2.20 m chord) vs legacy binary smoke occlusion.
    """
    eff_rf = int(rule_flags)
    eff_smoke_cqb = bool(smoke_cqb_los or ((eff_rf & int(RULE_SMOKE_CQB_LOS)) != 0))
    realism_on = (eff_rf & int(RULE_TACTICAL_REALISM)) != 0
    if not realism_on:
        viewer_in_smoke = False
    elif en_in_smoke is None:
        pt_x = en_eye_x if en_x is None else en_x
        pt_y = en_eye_y if en_y is None else en_y
        viewer_in_smoke = bool(smoke_xyr) and any(
            (pt_x - sx) ** 2 + (pt_y - sy) ** 2 <= sr * sr for sx, sy, sr in smoke_xyr
        )
    else:
        viewer_in_smoke = bool(en_in_smoke)
    blind_n = int(en_blind_ticks)
    eff_vr = float(base_vr)
    if realism_on:
        excess = max(
            0.0,
            min(1.0, (float(en_turn_bloom) - _SLEW_BLUR_START_RAD) / _SLEW_BLUR_SPAN_RAD),
        )
        eff_vr *= 1.0 - _SLEW_BLUR_MAX_CUT * excess
        if viewer_in_smoke:
            smk_cap = _SMOKE_CQB_VIS_RANGE if eff_smoke_cqb else _SMOKE_INTERIOR_VIS_RANGE
            if eff_vr > smk_cap:
                eff_vr = smk_cap
    if blind_n > 0:
        b_vr = _blind_vision_range(float(blind_n), float(base_vr), eff_rf)
        if eff_vr > b_vr:
            eff_vr = b_vr
    cap_prone = (
        base_vr < DEFAULT_VISION_RANGE
        or blind_n > 0
        or (realism_on and viewer_in_smoke)
    )
    spot_vr = (
        eff_vr * _PRONE_CONCEAL_RANGE_MULT
        if cap_prone and _is_prone_concealed_posture(ego_posture)
        else eff_vr
    )
    dx = ego_eye_x - en_eye_x
    dy = ego_eye_y - en_eye_y
    d_en = math.hypot(dx, dy)
    if d_en > spot_vr:
        return False
    if d_en < 1e-4:
        return True
    inv_d = 1.0 / d_en
    t_w = _raycast_tile_dist(tiles, en_eye_x, en_eye_y, dx * inv_d, dy * inv_d, d_en, pierce_thin=False)
    if t_w < d_en - 1e-3:
        return False
    z_en = _sight_z_from_posture(en_posture, vaulting=en_vault)
    z_ego_base = _sight_z_from_posture(ego_posture, vaulting=ego_vault)
    vis, _, _, _ = _two_pass_target_los(
        tiles,
        vx=en_eye_x,
        vy=en_eye_y,
        z_v=z_en,
        tx=ego_eye_x,
        ty=ego_eye_y,
        z_t_base=z_ego_base,
        target_posture=ego_posture,
        smoke_xyr=smoke_xyr,
        smoke_cqb_los=eff_smoke_cqb,
        target_muzzle_reveal=ego_muzzle_reveal,
        rule_flags=eff_rf,
    )
    return vis


def _target_eff_hit_radius(
    *,
    sx: float,
    sy: float,
    vx: float,
    vy: float,
    v_aim: float,
    dist: float,
    crouched: int,
    manual_crouch: int,
    posture_flags: int,
    shield_up: int,
    shield_hp: float,
    rule_flags: int,
    tiles: np.ndarray | None,
    sz_bore: float = _BORE_Z_STAND,
    vz_sight: float | None = None,
    v_vault_ticks: int = 0,
    s_aim: float = 0.0,
    s_posture_flags: int = 0,
) -> float:
    """Mirror ``sim/tactiswarm_core.c`` effective bullet hit radius for deadzone attribution."""
    if dist <= 3.0:
        r_eff = 0.65
    elif crouched >= 2:
        r_eff = 0.38
    elif crouched > 0 and (manual_crouch & 3) != 0:
        r_eff = 0.52
    else:
        r_eff = 0.65

    if (rule_flags & RULE_TACTICAL_REALISM) == 0 or tiles is None:
        return r_eff

    cov_ox, cov_oy = _lean_eye_xy(sx, sy, math.cos(s_aim), math.sin(s_aim), s_posture_flags)
    vhx, vhy = _lean_eye_xy(vx, vy, math.cos(v_aim), math.sin(v_aim), posture_flags)

    v_frontal_shield = False
    if shield_up and shield_hp > 0.0:
        fsx = cov_ox - vhx
        fsy = cov_oy - vhy
        fsd = math.hypot(fsx, fsy)
        if fsd <= 1e-4:
            v_frontal_shield = True
        else:
            sdot = math.cos(v_aim) * (fsx / fsd) + math.sin(v_aim) * (fsy / fsd)
            v_frontal_shield = sdot >= 0.66913061  # cos(48 deg)

    if not v_frontal_shield:
        if v_vault_ticks == 0:
            z_top = vz_sight if vz_sight is not None else _sight_z_from_crouched(crouched, v_vault_ticks)
            z_min = _low_cover_min_z(tiles, cov_ox, cov_oy, sz_bore, vhx, vhy)
            exposed_f = _cover_exposed_frac(z_min, z_top)
            if exposed_f < 1.0:
                r_eff = min(r_eff, _cover_hit_radius(exposed_f))
        if (posture_flags & 6) != 0:
            lean_side = -1 if (posture_flags & 2) != 0 else 1
            v_px = -math.sin(v_aim)
            v_py = math.cos(v_aim)
            tx_sh = vx - lean_side * v_px * 0.35
            ty_sh = vy - lean_side * v_py * 0.35
            sdx = tx_sh - cov_ox
            sdy = ty_sh - cov_oy
            sdist = math.hypot(sdx, sdy)
            if sdist > 1e-4:
                t_sh = _raycast_tile_dist(
                    tiles, cov_ox, cov_oy, sdx / sdist, sdy / sdist, sdist, pierce_thin=False
                )
                if t_sh < sdist - 1e-3:
                    r_eff = min(r_eff, 0.40)
    return r_eff


@dataclass
class AimStats:
    """C0 read-only aim precision, ammo expenditure, dither, role-kill & smoke-CQB telemetry."""

    episodes: int = 0
    shots_fired: int = 0
    shots_hit: int = 0
    shots_by_weapon: list[int] = field(default_factory=lambda: [0, 0, 0])
    hits_by_weapon: list[int] = field(default_factory=lambda: [0, 0, 0])
    shots_per_agent_all: list[int] = field(default_factory=list)
    shots_per_agent_by_weapon: list[list[int]] = field(default_factory=lambda: [[], [], []])
    vis_bearing_errs_deg: list[float] = field(default_factory=list)
    deadzone_misses: int = 0
    off_target_vis_shots: int = 0
    vis_shots_gt_2p5: int = 0
    blind_shots: int = 0
    blind_no_mem_shots: int = 0
    dither_5deg_count: int = 0
    dither_b1_break_count: int = 0
    dither_fine_count: int = 0
    role_kills: list[int] = field(default_factory=lambda: [0, 0, 0])
    melee_kills: int = 0
    backstab_kills: int = 0
    pistol_kills: int = 0
    he_kills: int = 0
    melee_cmds: int = 0
    switch_cmds: int = 0
    pistol_shots: int = 0
    pistol_hits: int = 0
    smoke_cqb_fov_pairs: int = 0
    smoke_cqb_blind_fov_pairs: int = 0

    def merge(self, other: "AimStats") -> "AimStats":
        return AimStats(
            episodes=self.episodes + other.episodes,
            shots_fired=self.shots_fired + other.shots_fired,
            shots_hit=self.shots_hit + other.shots_hit,
            shots_by_weapon=[self.shots_by_weapon[i] + other.shots_by_weapon[i] for i in range(3)],
            hits_by_weapon=[self.hits_by_weapon[i] + other.hits_by_weapon[i] for i in range(3)],
            shots_per_agent_all=self.shots_per_agent_all + other.shots_per_agent_all,
            shots_per_agent_by_weapon=[
                self.shots_per_agent_by_weapon[i] + other.shots_per_agent_by_weapon[i]
                for i in range(3)
            ],
            vis_bearing_errs_deg=self.vis_bearing_errs_deg + other.vis_bearing_errs_deg,
            deadzone_misses=self.deadzone_misses + other.deadzone_misses,
            off_target_vis_shots=self.off_target_vis_shots + other.off_target_vis_shots,
            vis_shots_gt_2p5=self.vis_shots_gt_2p5 + other.vis_shots_gt_2p5,
            blind_shots=self.blind_shots + other.blind_shots,
            blind_no_mem_shots=self.blind_no_mem_shots + other.blind_no_mem_shots,
            dither_5deg_count=self.dither_5deg_count + other.dither_5deg_count,
            dither_b1_break_count=self.dither_b1_break_count + other.dither_b1_break_count,
            dither_fine_count=self.dither_fine_count + other.dither_fine_count,
            role_kills=[self.role_kills[i] + other.role_kills[i] for i in range(len(ROLE_NAMES))],
            melee_kills=self.melee_kills + other.melee_kills,
            backstab_kills=self.backstab_kills + other.backstab_kills,
            pistol_kills=self.pistol_kills + other.pistol_kills,
            he_kills=self.he_kills + other.he_kills,
            melee_cmds=self.melee_cmds + other.melee_cmds,
            switch_cmds=self.switch_cmds + other.switch_cmds,
            pistol_shots=self.pistol_shots + other.pistol_shots,
            pistol_hits=self.pistol_hits + other.pistol_hits,
            smoke_cqb_fov_pairs=self.smoke_cqb_fov_pairs + other.smoke_cqb_fov_pairs,
            smoke_cqb_blind_fov_pairs=self.smoke_cqb_blind_fov_pairs + other.smoke_cqb_blind_fov_pairs,
        )

    def summarize(self) -> dict[str, Any]:
        n_ep = max(1, int(self.episodes))
        vis_n = len(self.vis_bearing_errs_deg)
        if vis_n > 0:
            errs_arr = np.asarray(self.vis_bearing_errs_deg, dtype=np.float64)
            err_med: float | None = round(float(np.median(errs_arr)), 4)
            err_p75: float | None = round(float(np.percentile(errs_arr, 75)), 4)
            err_mean: float | None = round(float(np.mean(errs_arr)), 4)
            dz_rate = round(self.deadzone_misses / vis_n, 4)
            off_tgt_frac = round(self.off_target_vis_shots / vis_n, 4)
            gt_2p5_frac = round(self.vis_shots_gt_2p5 / vis_n, 4)
        else:
            err_med = None
            err_p75 = None
            err_mean = None
            dz_rate = 0.0
            off_tgt_frac = 0.0
            gt_2p5_frac = 0.0

        hit_by_w: dict[str, float | None] = {}
        p90_by_w: dict[str, float] = {}
        max_by_w: dict[str, int] = {}
        for wi, wk in enumerate(_AIM_WEAPON_KEYS):
            ws = self.shots_by_weapon[wi]
            wh = self.hits_by_weapon[wi]
            hit_by_w[wk] = round(wh / ws, 4) if ws > 0 else None
            w_list = self.shots_per_agent_by_weapon[wi]
            p90_by_w[wk] = round(float(np.percentile(w_list, 90)), 2) if w_list else 0.0
            max_by_w[wk] = int(max(w_list)) if w_list else 0

        total_kills = int(sum(self.role_kills))
        denom_kills = max(total_kills, int(self.melee_kills) + int(self.pistol_kills) + int(self.he_kills))
        primary_kills = max(0, denom_kills - int(self.melee_kills) - int(self.pistol_kills) - int(self.he_kills))
        primary_kill_share = round(primary_kills / denom_kills, 4) if denom_kills > 0 else 0.0
        pistol_kill_share = round(self.pistol_kills / denom_kills, 4) if denom_kills > 0 else 0.0
        melee_kill_share = round(self.melee_kills / denom_kills, 4) if denom_kills > 0 else 0.0
        role_kills_dict = {ROLE_NAMES[r]: int(self.role_kills[r]) for r in range(len(ROLE_NAMES))}
        role_kill_shares_dict = {
            ROLE_NAMES[r]: (round(self.role_kills[r] / total_kills, 4) if total_kills > 0 else 0.0)
            for r in range(len(ROLE_NAMES))
        }
        smk_frac: float | None = (
            round(self.smoke_cqb_blind_fov_pairs / self.smoke_cqb_fov_pairs, 4)
            if self.smoke_cqb_fov_pairs > 0
            else None
        )
        return {
            "episodes": int(self.episodes),
            "shots_fired": int(self.shots_fired),
            "shots_hit": int(self.shots_hit),
            "hit_rate": round(self.shots_hit / self.shots_fired, 4) if self.shots_fired > 0 else 0.0,
            "hit_rate_by_weapon": hit_by_w,
            "shots_per_agent_p90": (
                round(float(np.percentile(self.shots_per_agent_all, 90)), 2)
                if self.shots_per_agent_all
                else 0.0
            ),
            "shots_per_agent_max": int(max(self.shots_per_agent_all)) if self.shots_per_agent_all else 0,
            "shots_per_agent_p90_by_weapon": p90_by_w,
            "shots_per_agent_max_by_weapon": max_by_w,
            "vis_shot_count": int(vis_n),
            "vis_bearing_err_med_deg": err_med,
            "vis_bearing_err_p75_deg": err_p75,
            "vis_bearing_err_mean_deg": err_mean,
            "deadzone_miss_rate": dz_rate,
            "off_target_vis_shot_frac": off_tgt_frac,
            "vis_shot_gt_2p5_frac": gt_2p5_frac,
            "blind_shot_frac": (
                round(self.blind_shots / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "blind_no_mem_shot_frac": (
                round(self.blind_no_mem_shots / self.shots_fired, 4) if self.shots_fired > 0 else 0.0
            ),
            "dither_5deg_count": int(self.dither_5deg_count),
            "dither_5deg_per_round": round(self.dither_5deg_count / n_ep, 3),
            "dither_b1_break_count": int(self.dither_b1_break_count),
            "dither_b1_break_per_round": round(self.dither_b1_break_count / n_ep, 3),
            "dither_fine_count": int(self.dither_fine_count),
            "dither_fine_per_round": round(self.dither_fine_count / n_ep, 3),
            "role_kills": role_kills_dict,
            "role_kill_shares": role_kill_shares_dict,
            "melee_kills_per_round": round(self.melee_kills / n_ep, 4),
            "backstab_kills_per_round": round(self.backstab_kills / n_ep, 4),
            "pistol_kills_per_round": round(self.pistol_kills / n_ep, 4),
            "melee_cmds_per_round": round(self.melee_cmds / n_ep, 4),
            "switch_cmds_per_round": round(self.switch_cmds / n_ep, 4),
            "pistol_shots_per_round": round(self.pistol_shots / n_ep, 4),
            "pistol_hit_rate": round(self.pistol_hits / self.pistol_shots, 4) if self.pistol_shots > 0 else None,
            "primary_kill_share": primary_kill_share,
            "pistol_kill_share": pistol_kill_share,
            "melee_kill_share": melee_kill_share,
            "smoke_cqb_blind_fov_frac": smk_frac,
            "smoke_cqb_fov_pairs": int(self.smoke_cqb_fov_pairs),
            "counts": {
                "shots_fired": int(self.shots_fired),
                "shots_hit": int(self.shots_hit),
                "shots_by_weapon": {_AIM_WEAPON_KEYS[i]: int(self.shots_by_weapon[i]) for i in range(3)},
                "hits_by_weapon": {_AIM_WEAPON_KEYS[i]: int(self.hits_by_weapon[i]) for i in range(3)},
                "vis_shot_count": int(vis_n),
                "deadzone_misses": int(self.deadzone_misses),
                "off_target_vis_shots": int(self.off_target_vis_shots),
                "vis_shots_gt_2p5": int(self.vis_shots_gt_2p5),
                "blind_shots": int(self.blind_shots),
                "blind_no_mem_shots": int(self.blind_no_mem_shots),
                "total_kills": total_kills,
                "primary_kills": int(primary_kills),
                "melee_kills": int(self.melee_kills),
                "backstab_kills": int(self.backstab_kills),
                "pistol_kills": int(self.pistol_kills),
                "he_kills": int(self.he_kills),
                "melee_cmds": int(self.melee_cmds),
                "switch_cmds": int(self.switch_cmds),
                "pistol_shots": int(self.pistol_shots),
                "pistol_hits": int(self.pistol_hits),
                "smoke_cqb_fov_pairs": int(self.smoke_cqb_fov_pairs),
                "smoke_cqb_blind_fov_pairs": int(self.smoke_cqb_blind_fov_pairs),
            },
        }


class _AimTracker:
    """Zero-RNG read-only per-tick piggyback tracker for C0 ``AimStats``."""

    def __init__(
        self,
        env: TactiSwarmVecEnv,
        n_total: int,
        ts: int,
        specs: Sequence[Any],
        bucket_slices: Sequence[slice],
        blue_stats: Sequence[AimStats | None],
        red_stats: Sequence[AimStats | None],
        learner_team_arr: np.ndarray | None = None,
    ) -> None:
        self.env = env
        self.n_total = int(n_total)
        self.ts = int(ts)
        self.n_act = 2 * int(ts)
        self.specs = specs
        self.blue_stats = blue_stats
        self.red_stats = red_stats
        self.learner_team_arr = learner_team_arr
        self.env_to_bucket = np.full(self.n_total, -1, dtype=np.int64)
        for b_idx, b_sl in enumerate(bucket_slices):
            self.env_to_bucket[b_sl] = b_idx

        self.raw_envs: list[_TSEnvRaw] = [
            _TSEnvRaw.from_address(env._env_ptr(e).value) for e in range(self.n_total)
        ]
        # Zero-copy strided NumPy views over the contiguous TSEnv array for O(1)
        # vectorized pre/post inspection across large batched evals (e.g. 384 envs).
        self._env_bytes: np.ndarray | None = None
        if self.n_total > 0:
            raw_buf = (ctypes.c_uint8 * (self.n_total * _TS_ENV_STRIDE)).from_address(
                env._env_ptr(0).value
            )
            env_bytes = np.ctypeslib.as_array(raw_buf).reshape(self.n_total, _TS_ENV_STRIDE)
            self._env_bytes = env_bytes

            def _env_u8(off: int) -> np.ndarray:
                return np.ndarray(
                    shape=(self.n_total,),
                    dtype=np.uint8,
                    buffer=env_bytes,
                    offset=off,
                    strides=(_TS_ENV_STRIDE,),
                )

            ag_base = int(_TSEnvRaw.agents.offset)
            ag_stride = int(ctypes.sizeof(_TSAgent))

            def _ag_view(field_name: str, dtype: Any) -> np.ndarray:
                off = ag_base + int(getattr(_TSAgent, field_name).offset)
                return np.ndarray(
                    shape=(self.n_total, self.n_act),
                    dtype=dtype,
                    buffer=env_bytes,
                    offset=off,
                    strides=(_TS_ENV_STRIDE, ag_stride),
                )

            sm_base = int(_TSEnvRaw.smokes.offset)
            sm_stride = int(ctypes.sizeof(_TSSmoke))
            self._v_tracer_count = _env_u8(int(_TSEnvRaw.tracer_count.offset))
            self._v_smoke_active = np.ndarray(
                shape=(self.n_total, MAX_SMOKES),
                dtype=np.uint8,
                buffer=env_bytes,
                offset=sm_base + int(_TSSmoke.active.offset),
                strides=(_TS_ENV_STRIDE, sm_stride),
            )
            self._v_x = _ag_view("x", np.float32)
            self._v_y = _ag_view("y", np.float32)
            self._v_aim_rad = _ag_view("aim_rad", np.float32)
            self._v_alive = _ag_view("alive", np.uint8)
            self._v_crouched = _ag_view("crouched", np.uint8)
            self._v_manual_crouch = _ag_view("manual_crouch", np.uint8)
            self._v_vault_ticks = _ag_view("vault_ticks", np.uint8)
            self._v_shield_up = _ag_view("shield_up", np.uint8)
            self._v_shield_hp = _ag_view("shield_hp", np.float32)
            self._v_turn_bloom = _ag_view("turn_bloom", np.float32)
        else:
            self._v_tracer_count = np.zeros((0,), dtype=np.uint8)
            self._v_smoke_active = np.zeros((0, MAX_SMOKES), dtype=np.uint8)
            self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_aim_rad = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_crouched = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_manual_crouch = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_vault_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_shield_up = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_shield_hp = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_turn_bloom = np.zeros((0, self.n_act), dtype=np.float32)

        self.tracked_mask = np.zeros((self.n_total, self.n_act), dtype=bool)
        self._env_team_stats: list[tuple[AimStats | None, AimStats | None]] = []
        for e in range(self.n_total):
            st0: AimStats | None = None
            st1: AimStats | None = None
            for tid, a0, a1, st_obj in self._tracked_teams_for_env(e):
                self.tracked_mask[e, a0:a1] = True
                if tid == 0:
                    st0 = st_obj
                else:
                    st1 = st_obj
            self._env_team_stats.append((st0, st1))

        self.init_weapon = np.zeros((self.n_total, self.n_act), dtype=np.int8)
        for e in range(self.n_total):
            raw = self.raw_envs[e]
            for a in range(self.n_act):
                self.init_weapon[e, a] = int(raw.agents[a].weapon)

        self.prev_turn_deg = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.agent_shots = np.zeros((self.n_total, self.n_act), dtype=np.int32)
        self.agent_weapon_shots = np.zeros((self.n_total, self.n_act, 3), dtype=np.int32)
        self.flushed = np.zeros(self.n_total, dtype=bool)

        self.pre_aim_rad = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_x = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_y = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_alive = np.zeros((self.n_total, self.n_act), dtype=bool)
        self.pre_crouched = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_manual_crouch = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_vault_ticks = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_shield_up = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_shield_hp = np.zeros((self.n_total, self.n_act), dtype=np.float32)
        self.pre_posture: np.ndarray | None = None
        self.pre_tm: np.ndarray | None = None
        self.pre_tok_type: np.ndarray | None = None
        self.pre_tok_dxy: np.ndarray | None = None

    def _tracked_teams_for_env(self, e: int) -> list[tuple[int, int, int, AimStats]]:
        b_idx = int(self.env_to_bucket[e])
        if b_idx < 0:
            return []
        ts = self.ts
        out: list[tuple[int, int, int, AimStats]] = []
        if self.learner_team_arr is None:
            bs = self.blue_stats[b_idx]
            rs = self.red_stats[b_idx]
            if bs is not None:
                out.append((0, 0, ts, bs))
            if rs is not None:
                out.append((1, ts, self.n_act, rs))
        else:
            lt = int(self.learner_team_arr[e])
            if lt == 0:
                bs = self.blue_stats[b_idx]
                if bs is not None:
                    out.append((0, 0, ts, bs))
            else:
                rs = self.red_stats[b_idx]
                if rs is not None:
                    out.append((1, ts, self.n_act, rs))
        return out

    def before_step(
        self,
        obs: BatchObs,
        live_e: np.ndarray,
        pre_posture: np.ndarray | None,
        tiles_cache: list[np.ndarray | None],
        act_all: np.ndarray | None = None,
    ) -> None:
        self.pre_tm = obs.token_mask[:, : self.n_act].copy()
        self.pre_tok_type = obs.tokens[:, : self.n_act, :, 1:3].copy()
        self.pre_tok_dxy = obs.tokens[:, : self.n_act, :, 6:8].copy()
        self.pre_posture = pre_posture

        ts = self.ts
        n_act = self.n_act
        if self.n_total > 0:
            self.pre_aim_rad[:] = self._v_aim_rad
            self.pre_x[:] = self._v_x
            self.pre_y[:] = self._v_y
            self.pre_alive[:] = self._v_alive != 0
            self.pre_crouched[:] = self._v_crouched
            self.pre_manual_crouch[:] = self._v_manual_crouch
            self.pre_vault_ticks[:] = self._v_vault_ticks
            self.pre_shield_up[:] = self._v_shield_up
            self.pre_shield_hp[:] = self._v_shield_hp
            if act_all is not None:
                live_tracked_alive = self.pre_alive & live_e[:, None] & self.tracked_mask
                melee_m = live_tracked_alive & (act_all == ACT_MELEE)
                if bool(melee_m.any()):
                    for e_i, a in np.argwhere(melee_m):
                        st_obj = self._env_team_stats[int(e_i)][0 if int(a) < ts else 1]
                        if st_obj is not None:
                            st_obj.melee_cmds += 1
                switch_m = live_tracked_alive & (act_all == ACT_SWITCH_SIDEARM)
                if bool(switch_m.any()):
                    for e_i, a in np.argwhere(switch_m):
                        st_obj = self._env_team_stats[int(e_i)][0 if int(a) < ts else 1]
                        if st_obj is not None:
                            st_obj.switch_cmds += 1

        # Fast-path vectorized O(1) skip for envs with no active smoke.
        smoke_envs = np.flatnonzero(live_e & (self._v_smoke_active != 0).any(axis=1))
        smoke_posture: np.ndarray | None = self.pre_posture
        if smoke_envs.size > 0 and smoke_posture is None and hasattr(self.env, "get_agent_posture"):
            smoke_posture = self.env.get_agent_posture()[:, :n_act]
        for e in smoke_envs:
            e_i = int(e)
            raw = self.raw_envs[e_i]
            act_smokes: list[tuple[float, float, float]] = []
            for si in range(MAX_SMOKES):
                sm = raw.smokes[si]
                if sm.active:
                    act_smokes.append((float(sm.x), float(sm.y), float(sm.radius)))
            if not act_smokes:
                continue

            rf = int(raw.spec.rule_flags)
            base_fov_deg = float(raw.spec.fov_deg)
            base_vr = float(raw.spec.vision_range)
            tiles = tiles_cache[e_i]
            if tiles is None:
                tiles = self.env.get_map_tiles(e_i)
                tiles_cache[e_i] = tiles

            for team_id, a_start, a_end, stats_obj in self._tracked_teams_for_env(e_i):
                en_start = ts if team_id == 0 else 0
                en_end = n_act if team_id == 0 else ts
                for i in range(a_start, a_end):
                    if not self.pre_alive[e_i, i]:
                        continue
                    ag_i = raw.agents[i]
                    if int(ag_i.blind_ticks) > 0:
                        continue
                    role_fov_bonus = 20.0 if int(ag_i.role) == 2 else 0.0
                    cos_half_fov = math.cos(math.radians(min(360.0, base_fov_deg + role_fov_bonus) * 0.5))
                    ax = self.pre_x[e_i, i]
                    ay = self.pre_y[e_i, i]
                    aim_i = self.pre_aim_rad[e_i, i]
                    ca = math.cos(aim_i)
                    sa = math.sin(aim_i)
                    p_i = (
                        int(smoke_posture[e_i, i])
                        if smoke_posture is not None
                        else _posture_bits_from_raw_agent(ag_i)
                    )
                    ax_eye, ay_eye = _lean_eye_xy(ax, ay, ca, sa, p_i)
                    z_obs = _sight_z_from_posture(p_i, vaulting=(int(ag_i.vault_ticks) > 0))
                    obs_in_smoke = any((ax - sx) ** 2 + (ay - sy) ** 2 <= sr * sr for sx, sy, sr in act_smokes)
                    eff_vr = base_vr
                    if (rf & RULE_TACTICAL_REALISM) != 0:
                        excess = max(0.0, min(1.0, (float(ag_i.turn_bloom) - 0.45) / 1.20))
                        eff_vr *= 1.0 - 0.65 * excess
                        if obs_in_smoke:
                            smk_cap = _SMOKE_CQB_VIS_RANGE if (rf & int(RULE_SMOKE_CQB_LOS)) != 0 else 2.50
                            if eff_vr > smk_cap:
                                eff_vr = smk_cap

                    # Precompute ENEMY_VIS world positions for agent i once (relative to leaned eye)
                    tm_i = self.pre_tm[e_i, i]
                    vis_mask = (tm_i > 0) & (self.pre_tok_type[e_i, i, :, 0] > 0.5)
                    vis_idxs = np.flatnonzero(vis_mask)
                    vis_pts: list[tuple[float, float]] = [
                        (
                            ax_eye + float(self.pre_tok_dxy[e_i, i, k, 0]) * 32.0,
                            ay_eye + float(self.pre_tok_dxy[e_i, i, k, 1]) * 32.0,
                        )
                        for k in vis_idxs
                    ]

                    for j in range(en_start, en_end):
                        if not self.pre_alive[e_i, j]:
                            continue
                        ag_j = raw.agents[j]
                        p_j = (
                            int(smoke_posture[e_i, j])
                            if smoke_posture is not None
                            else _posture_bits_from_raw_agent(ag_j)
                        )
                        aim_j = self.pre_aim_rad[e_i, j]
                        ex_eye, ey_eye = _lean_eye_xy(
                            self.pre_x[e_i, j], self.pre_y[e_i, j], math.cos(aim_j), math.sin(aim_j), p_j
                        )
                        spot_vr = (
                            eff_vr * _PRONE_CONCEAL_RANGE_MULT
                            if (base_vr < DEFAULT_VISION_RANGE or ((rf & RULE_TACTICAL_REALISM) != 0 and obs_in_smoke))
                            and _is_prone_concealed_posture(p_j)
                            else eff_vr
                        )
                        dx = ex_eye - ax_eye
                        dy = ey_eye - ay_eye
                        dist = math.hypot(dx, dy)
                        if dist > spot_vr:
                            continue
                        if dist > 1e-4:
                            ux = dx / dist
                            uy = dy / dist
                            if (ca * ux + sa * uy) < cos_half_fov:
                                continue
                            chord = _segment_smoke_chord(act_smokes, ax_eye, ay_eye, ex_eye, ey_eye)
                            if not (0.0 < chord <= _SMOKE_CQB_VIS_RANGE):
                                continue
                            t_wall = _raycast_tile_dist(tiles, ax_eye, ay_eye, ux, uy, dist, pierce_thin=False)
                            if t_wall < dist - 1e-3:
                                continue
                            z_tgt = _target_sight_z_from_posture(p_j, vaulting=(int(ag_j.vault_ticks) > 0))
                            if _low_cover_occludes_z(tiles, ax_eye, ay_eye, z_obs, ex_eye, ey_eye, z_tgt):
                                continue
                        else:
                            if not any(
                                (ax_eye - sx) ** 2 + (ay_eye - sy) ** 2 <= sr * sr for sx, sy, sr in act_smokes
                            ):
                                continue
                        stats_obj.smoke_cqb_fov_pairs += 1
                        seen = any(
                            ((vx_t - ex_eye) ** 2 + (vy_t - ey_eye) ** 2) <= 1.44 for vx_t, vy_t in vis_pts
                        )
                        if not seen:
                            stats_obj.smoke_cqb_blind_fov_pairs += 1

    def after_step(
        self,
        live_e: np.ndarray,
        events: np.ndarray,
        ev_counts: np.ndarray,
        tiles_cache: list[np.ndarray | None],
    ) -> None:
        assert self.pre_tm is not None and self.pre_tok_type is not None and self.pre_tok_dxy is not None
        ts = self.ts
        n_act = self.n_act

        # 1. Vectorized consecutive opposite-sign dither tracking across all live tracked agents
        if self.n_total > 0:
            both_alive = self.pre_alive & (self._v_alive != 0) & live_e[:, None] & self.tracked_mask
            diff = self._v_aim_rad.astype(np.float64) - self.pre_aim_rad
            daim_deg = np.degrees((diff + math.pi) % (2.0 * math.pi) - math.pi)
            prev_d = self.prev_turn_deg
            ap = np.abs(prev_d)
            ac = np.abs(daim_deg)
            fine_cand = both_alive & (prev_d * daim_deg < 0.0) & (ap >= 0.25) & (ap <= 6.0) & (ac >= 0.25) & (ac <= 6.0)
            if bool(fine_cand.any()):
                for e_i, a in np.argwhere(fine_cand):
                    e_int = int(e_i)
                    a_int = int(a)
                    st_obj = self._env_team_stats[e_int][0 if a_int < ts else 1]
                    if st_obj is None:
                        continue
                    st_obj.dither_fine_count += 1
                    if 4.0 <= float(ap[e_int, a_int]) <= 6.0 and 4.0 <= float(ac[e_int, a_int]) <= 6.0:
                        st_obj.dither_5deg_count += 1
                    if float(self._v_turn_bloom[e_int, a_int]) > 0.05:
                        st_obj.dither_b1_break_count += 1
            self.prev_turn_deg[:] = np.where(both_alive, daim_deg, 0.0)

        # Only enter Python per-env loop on envs that actually fired a shot or emitted an event
        active_envs = np.flatnonzero(live_e & ((self._v_tracer_count > 0) | (ev_counts > 0)))
        for e in active_envs:
            e_i = int(e)
            raw = self.raw_envs[e_i]
            rf = int(raw.spec.rule_flags)
            tracked = self._tracked_teams_for_env(e_i)
            if not tracked:
                continue

            # Group post-step tracers by owner (unique (e, owner) => 1 shot, prevents pellet inflation)
            shot_by_owner: dict[int, tuple[int, bool]] = {}
            n_tr = min(int(self._v_tracer_count[e_i]), len(raw.tracers))
            for ti in range(n_tr):
                tr = raw.tracers[ti]
                owner = int(tr.owner)
                if not (0 <= owner < n_act):
                    continue
                w_id = int(tr.weapon)
                if w_id == WEAPON_KNIFE:
                    continue
                is_hit = int(tr.hit_kind) in _AIM_HIT_TRACER_KINDS
                prev_rec = shot_by_owner.get(owner)
                if prev_rec is None:
                    shot_by_owner[owner] = (w_id, is_hit)
                else:
                    shot_by_owner[owner] = (prev_rec[0], prev_rec[1] or is_hit)

            team_stats_map: dict[int, AimStats] = {}
            for team_id, a_start, a_end, stats_obj in tracked:
                team_stats_map[team_id] = stats_obj
                if not shot_by_owner:
                    continue
                en_start = ts if team_id == 0 else 0
                en_end = n_act if team_id == 0 else ts

                # 2. Learner-only shots, hits, bearing error, deadzone & blind shots
                for owner, (w_id, is_hit) in shot_by_owner.items():
                    if not (a_start <= owner < a_end):
                        continue
                    stats_obj.shots_fired += 1
                    self.agent_shots[e_i, owner] += 1
                    if 0 <= w_id < 3:
                        stats_obj.shots_by_weapon[w_id] += 1
                        self.agent_weapon_shots[e_i, owner, w_id] += 1
                    elif w_id == WEAPON_PISTOL:
                        stats_obj.pistol_shots += 1
                    if is_hit:
                        stats_obj.shots_hit += 1
                        if 0 <= w_id < 3:
                            stats_obj.hits_by_weapon[w_id] += 1
                        elif w_id == WEAPON_PISTOL:
                            stats_obj.pistol_hits += 1

                    tm_o = self.pre_tm[e_i, owner]
                    vis_idxs = np.flatnonzero((tm_o > 0) & (self.pre_tok_type[e_i, owner, :, 0] > 0.5))
                    if vis_idxs.size == 0:
                        stats_obj.blind_shots += 1
                        has_mem = bool(((tm_o > 0) & (self.pre_tok_type[e_i, owner, :, 1] > 0.5)).any())
                        if not has_mem:
                            stats_obj.blind_no_mem_shots += 1
                        continue

                    post_aim = float(raw.agents[owner].aim_rad)
                    best_err_deg = 180.0
                    best_dx = 0.0
                    best_dy = 0.0
                    best_d = 1.0
                    for k in vis_idxs:
                        dx_k = float(self.pre_tok_dxy[e_i, owner, k, 0]) * 32.0
                        dy_k = float(self.pre_tok_dxy[e_i, owner, k, 1]) * 32.0
                        err_deg_k = abs(
                            math.degrees(_wrap_pi_scalar(post_aim - math.atan2(dy_k, dx_k)))
                        )
                        if err_deg_k < best_err_deg:
                            best_err_deg = err_deg_k
                            best_dx = dx_k
                            best_dy = dy_k
                            best_d = math.hypot(dx_k, dy_k)

                    stats_obj.vis_bearing_errs_deg.append(best_err_deg)
                    if best_err_deg > 2.5:
                        stats_obj.vis_shots_gt_2p5 += 1

                    # Match token delta to pre-step alive enemy for exact posture/cover r_eff
                    sx = self.pre_x[e_i, owner]
                    sy = self.pre_y[e_i, owner]
                    est_tx = sx + best_dx
                    est_ty = sy + best_dy
                    best_j = -1
                    best_j_d2 = 1e18
                    for j in range(en_start, en_end):
                        if not self.pre_alive[e_i, j]:
                            continue
                        ddx = self.pre_x[e_i, j] - est_tx
                        ddy = self.pre_y[e_i, j] - est_ty
                        jd2 = ddx * ddx + ddy * ddy
                        if jd2 < best_j_d2:
                            best_j_d2 = jd2
                            best_j = j

                    if best_j >= 0:
                        tiles = tiles_cache[e_i]
                        if tiles is None and (rf & RULE_TACTICAL_REALISM) != 0:
                            tiles = self.env.get_map_tiles(e_i)
                            tiles_cache[e_i] = tiles
                        pflags = int(self.pre_posture[e_i, best_j]) if self.pre_posture is not None else 0
                        s_pflags = int(self.pre_posture[e_i, owner]) if self.pre_posture is not None else 0
                        sz_bore = _bore_z_from_crouched(
                            int(self.pre_crouched[e_i, owner]), int(self.pre_vault_ticks[e_i, owner])
                        )
                        v_vt = int(self.pre_vault_ticks[e_i, best_j])
                        vz_sight = _sight_z_from_crouched(int(self.pre_crouched[e_i, best_j]), v_vt)
                        r_eff = _target_eff_hit_radius(
                            sx=sx,
                            sy=sy,
                            vx=self.pre_x[e_i, best_j],
                            vy=self.pre_y[e_i, best_j],
                            v_aim=self.pre_aim_rad[e_i, best_j],
                            dist=best_d,
                            crouched=int(self.pre_crouched[e_i, best_j]),
                            manual_crouch=int(self.pre_manual_crouch[e_i, best_j]),
                            posture_flags=pflags,
                            shield_up=int(self.pre_shield_up[e_i, best_j]),
                            shield_hp=float(self.pre_shield_hp[e_i, best_j]),
                            rule_flags=rf,
                            tiles=tiles,
                            sz_bore=sz_bore,
                            vz_sight=vz_sight,
                            v_vault_ticks=v_vt,
                            s_aim=float(self.pre_aim_rad[e_i, owner]),
                            s_posture_flags=s_pflags,
                        )
                    else:
                        r_eff = 0.65

                    alpha_deg = math.degrees(math.asin(min(1.0, r_eff / max(best_d, 1e-4))))
                    if best_err_deg > alpha_deg:
                        stats_obj.off_target_vis_shots += 1
                        if best_err_deg <= 2.5:
                            stats_obj.deadzone_misses += 1

            # 3. Role kills + C2b-ready EV_KILL flag counters
            n_ev = int(ev_counts[e_i])
            if n_ev > 0:
                for ev in events[e_i, :n_ev]:
                    if int(ev["kind"]) != EV_KILL:
                        continue
                    ev_team = int(ev["team"])
                    st_t = team_stats_map.get(ev_team)
                    if st_t is None:
                        continue
                    actor = int(ev["actor"])
                    if 0 <= actor < n_act:
                        role_id = int(raw.agents[actor].role)
                        if 0 <= role_id < len(ROLE_NAMES):
                            st_t.role_kills[role_id] += 1
                    ev_flags = int(ev["flags"])
                    ev_detail = int(ev["detail"])
                    if (ev_flags & EVF_MELEE) != 0:
                        st_t.melee_kills += 1
                    if (ev_flags & EVF_BACKSTAB) != 0:
                        st_t.backstab_kills += 1
                    if (ev_flags & EVF_PISTOL) != 0:
                        st_t.pistol_kills += 1
                    if ev_detail == EVD_HE:
                        st_t.he_kills += 1

    def flush_episodes(self, env_indices: Any) -> None:
        for e in env_indices:
            e_i = int(e)
            if self.flushed[e_i]:
                continue
            self.flushed[e_i] = True
            for _team_id, a_start, a_end, stats_obj in self._tracked_teams_for_env(e_i):
                for a in range(a_start, a_end):
                    stats_obj.shots_per_agent_all.append(int(self.agent_shots[e_i, a]))
                    w0 = int(self.init_weapon[e_i, a])
                    if 0 <= w0 < 3:
                        stats_obj.shots_per_agent_by_weapon[w0].append(
                            int(self.agent_weapon_shots[e_i, a, w0])
                        )

    def close(self) -> None:
        self.raw_envs.clear()
        self._env_bytes = None
        self._v_tracer_count = np.zeros((0,), dtype=np.uint8)
        self._v_smoke_active = np.zeros((0, MAX_SMOKES), dtype=np.uint8)
        self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_aim_rad = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_crouched = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_manual_crouch = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_vault_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_shield_up = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_shield_hp = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_turn_bloom = np.zeros((0, self.n_act), dtype=np.float32)


_PRONE_CAMP_BOUT_TICKS = 40  # 2.0 s contiguous prone hold qualifies as a sustained camp bout
_DYN_TEMP_POSTURE_BIT = 0x02  # sim/tactiswarm_core.c: TS_DYN_TEMP_POSTURE_BIT
_SLEW_BLUR_START_RAD = 0.45
_SLEW_BLUR_SPAN_RAD = 1.20
_SLEW_BLUR_MAX_CUT = 0.65
_SMOKE_INTERIOR_VIS_RANGE = 2.5
_BLIND_VIS_RANGE = 3.0
_BLIND_RECOVER_TICKS = 12.0
_BLIND_RECOVER_MAX_VR = 26.0
_ROLE_FOV_BONUS = (0.0, 0.0, 20.0)


def _blind_vision_range(blind_ticks: float, base_vr: float, rule_flags: int = 0) -> float:
    """Exact Python mirror of C99 blind vision recovery (flat 3.0 m under RULE_LEGACY_FLASH)."""
    if blind_ticks <= 0.0:
        return float(base_vr)
    if (int(rule_flags) & int(RULE_LEGACY_FLASH)) != 0 or blind_ticks >= _BLIND_RECOVER_TICKS:
        return _BLIND_VIS_RANGE
    cap_vr = min(float(base_vr), _BLIND_RECOVER_MAX_VR)
    if cap_vr <= _BLIND_VIS_RANGE:
        return cap_vr
    t = (_BLIND_RECOVER_TICKS - blind_ticks) / _BLIND_RECOVER_TICKS
    return _BLIND_VIS_RANGE + (cap_vr - _BLIND_VIS_RANGE) * (t * t)


def _agent_eff_vision_range(
    base_vr: float,
    rule_flags: int,
    x: float,
    y: float,
    turn_bloom: float,
    blind_ticks: int,
    smoke_xyr: Sequence[tuple[float, float, float]],
) -> float:
    """Exact Python mirror of ``sim/tactiswarm_core.c:compute_eff_vision_range``."""
    vr = float(base_vr)
    if (int(rule_flags) & int(RULE_TACTICAL_REALISM)) != 0:
        excess = max(0.0, min(1.0, (float(turn_bloom) - _SLEW_BLUR_START_RAD) / _SLEW_BLUR_SPAN_RAD))
        vr *= 1.0 - _SLEW_BLUR_MAX_CUT * excess
        smk_cap = (
            _SMOKE_CQB_VIS_RANGE
            if (int(rule_flags) & int(RULE_SMOKE_CQB_LOS)) != 0
            else _SMOKE_INTERIOR_VIS_RANGE
        )
        if smoke_xyr and vr > smk_cap:
            for sx, sy, sr in smoke_xyr:
                dx_s = x - sx
                dy_s = y - sy
                if dx_s * dx_s + dy_s * dy_s <= sr * sr:
                    vr = smk_cap
                    break
    if int(blind_ticks) > 0:
        b_vr = _blind_vision_range(float(blind_ticks), float(base_vr), rule_flags)
        if vr > b_vr:
            vr = b_vr
    return vr


def _classify_prone_hidden_kill(
    tiles: np.ndarray,
    *,
    smoke_xyr: Sequence[tuple[float, float, float]],
    rule_flags: int,
    base_fov_deg: float,
    base_vr: float,
    vx: float,
    vy: float,
    v_aim: float,
    v_role: int,
    v_posture: int,
    v_vault: bool,
    v_turn_bloom: float,
    v_blind_ticks: int,
    kx: float,
    ky: float,
    k_aim: float,
    k_posture: int,
    k_vault: bool,
    k_muzzle_reveal: int,
) -> str | None:
    """Mirror ``can_see_agent_fast(victim -> killer)`` and classify why a prone killer was unseen.

    Returns ``None`` when the victim had full C99 visibility of the killer immediately before
    the lethal shot, or one of four mutually exclusive causes in counterfactual order:
    - ``"out_of_fov"``: victim flash-blinded (>3 m) or killer outside victim's FOV cone;
    - ``"smoke_or_wall"``: beyond victim's normal ``eff_vr``, or blocked by wall/door/smoke;
    - ``"low_cover"``: passed FOV + 2D wall/smoke + normal range, occluded by vertical ``LOW_COVER``;
    - ``"distance_conceal"``: passed all LOS checks, hidden solely by ``0.45x`` prone concealment.
    """
    v_ex, v_ey = _lean_eye_xy(vx, vy, math.cos(v_aim), math.sin(v_aim), v_posture)
    k_ex, k_ey = _lean_eye_xy(kx, ky, math.cos(k_aim), math.sin(k_aim), k_posture)
    dx = k_ex - v_ex
    dy = k_ey - v_ey
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return None

    fov_bonus = _ROLE_FOV_BONUS[v_role] if 0 <= v_role < 3 else 0.0
    eff_fov = max(10.0, min(360.0, float(base_fov_deg) + fov_bonus))
    chf = math.cos(math.radians(eff_fov * 0.5))
    inv_d = 1.0 / dist
    dot = math.cos(v_aim) * (dx * inv_d) + math.sin(v_aim) * (dy * inv_d)
    blind_vr = _blind_vision_range(float(v_blind_ticks), base_vr, rule_flags)
    if dot < chf or (int(v_blind_ticks) > 0 and dist > blind_vr):
        return "out_of_fov"

    eff_vr = _agent_eff_vision_range(base_vr, rule_flags, vx, vy, v_turn_bloom, v_blind_ticks, smoke_xyr)
    if dist > eff_vr:
        return "smoke_or_wall"

    t_w = _raycast_tile_dist(tiles, v_ex, v_ey, dx * inv_d, dy * inv_d, dist, pierce_thin=False)
    if t_w < dist - 1e-3:
        return "smoke_or_wall"

    smoke_cqb = bool(int(rule_flags) & int(RULE_SMOKE_CQB_LOS))
    vis, smoke_blk, b4_rev, prone_rev = _two_pass_target_los(
        tiles,
        vx=v_ex,
        vy=v_ey,
        z_v=_sight_z_from_posture(v_posture, vaulting=v_vault),
        tx=k_ex,
        ty=k_ey,
        z_t_base=_sight_z_from_posture(k_posture, vaulting=k_vault),
        target_posture=k_posture,
        smoke_xyr=smoke_xyr,
        smoke_cqb_los=smoke_cqb,
        target_muzzle_reveal=k_muzzle_reveal,
        rule_flags=rule_flags,
    )
    if not vis:
        if smoke_blk and ((not b4_rev) or prone_rev):
            return "smoke_or_wall"
        return "low_cover"

    v_in_smoke = bool(smoke_xyr) and any((vx - sx) ** 2 + (vy - sy) ** 2 <= sr * sr for sx, sy, sr in smoke_xyr)
    if (
        (
            base_vr < DEFAULT_VISION_RANGE
            or int(v_blind_ticks) > 0
            or ((int(rule_flags) & int(RULE_TACTICAL_REALISM)) != 0 and v_in_smoke)
        )
        and _is_prone_concealed_posture(k_posture)
        and dist > eff_vr * _PRONE_CONCEAL_RANGE_MULT
    ):
        return "distance_conceal"

    return None


@dataclass
class PostureCampingStats:
    """Prone posture occupancy & hidden-kill camping telemetry for one team (#269 Item 2)."""

    episodes: int = 0
    alive_ticks: int = 0
    stand_ticks: int = 0
    crouch_ticks: int = 0
    prone_ticks: int = 0
    prone_concealed_ticks: int = 0
    prone_revealed_ticks: int = 0
    prone_behind_low_cover_ticks: int = 0
    total_gun_kills: int = 0
    prone_gun_kills: int = 0
    prone_nongun_kills: int = 0
    prone_hidden_kills: int = 0
    prone_hidden_out_of_fov: int = 0
    prone_hidden_smoke_or_wall: int = 0
    prone_hidden_low_cover: int = 0
    prone_hidden_distance_conceal: int = 0
    prone_deaths: int = 0
    prone_bouts: int = 0
    prone_bout_ticks_total: int = 0
    camp_bout_hidden_kills: int = 0

    def merge(self, other: "PostureCampingStats") -> "PostureCampingStats":
        return PostureCampingStats(
            episodes=self.episodes + other.episodes,
            alive_ticks=self.alive_ticks + other.alive_ticks,
            stand_ticks=self.stand_ticks + other.stand_ticks,
            crouch_ticks=self.crouch_ticks + other.crouch_ticks,
            prone_ticks=self.prone_ticks + other.prone_ticks,
            prone_concealed_ticks=self.prone_concealed_ticks + other.prone_concealed_ticks,
            prone_revealed_ticks=self.prone_revealed_ticks + other.prone_revealed_ticks,
            prone_behind_low_cover_ticks=self.prone_behind_low_cover_ticks + other.prone_behind_low_cover_ticks,
            total_gun_kills=self.total_gun_kills + other.total_gun_kills,
            prone_gun_kills=self.prone_gun_kills + other.prone_gun_kills,
            prone_nongun_kills=self.prone_nongun_kills + other.prone_nongun_kills,
            prone_hidden_kills=self.prone_hidden_kills + other.prone_hidden_kills,
            prone_hidden_out_of_fov=self.prone_hidden_out_of_fov + other.prone_hidden_out_of_fov,
            prone_hidden_smoke_or_wall=self.prone_hidden_smoke_or_wall + other.prone_hidden_smoke_or_wall,
            prone_hidden_low_cover=self.prone_hidden_low_cover + other.prone_hidden_low_cover,
            prone_hidden_distance_conceal=self.prone_hidden_distance_conceal + other.prone_hidden_distance_conceal,
            prone_deaths=self.prone_deaths + other.prone_deaths,
            prone_bouts=self.prone_bouts + other.prone_bouts,
            prone_bout_ticks_total=self.prone_bout_ticks_total + other.prone_bout_ticks_total,
            camp_bout_hidden_kills=self.camp_bout_hidden_kills + other.camp_bout_hidden_kills,
        )

    def summarize(self) -> dict[str, Any]:
        ep = max(1, int(self.episodes))
        al = max(1, int(self.alive_ticks))
        gk = max(1, int(self.total_gun_kills))
        cf_hidden = int(self.prone_hidden_low_cover) + int(self.prone_hidden_distance_conceal)
        return {
            "episodes": int(self.episodes),
            "alive_ticks": int(self.alive_ticks),
            "stand_tick_frac": float(self.stand_ticks / al) if self.alive_ticks > 0 else 0.0,
            "crouch_tick_frac": float(self.crouch_ticks / al) if self.alive_ticks > 0 else 0.0,
            "prone_tick_frac": float(self.prone_ticks / al) if self.alive_ticks > 0 else 0.0,
            "prone_concealed_tick_frac": float(self.prone_concealed_ticks / al) if self.alive_ticks > 0 else 0.0,
            "prone_revealed_tick_frac": float(self.prone_revealed_ticks / al) if self.alive_ticks > 0 else 0.0,
            "prone_behind_low_cover_tick_frac": (
                float(self.prone_behind_low_cover_ticks / al) if self.alive_ticks > 0 else 0.0
            ),
            "total_gun_kills": int(self.total_gun_kills),
            "prone_gun_kills": int(self.prone_gun_kills),
            "prone_nongun_kills": int(self.prone_nongun_kills),
            "prone_kill_share": float(self.prone_gun_kills / gk) if self.total_gun_kills > 0 else 0.0,
            "prone_hidden_kills": int(self.prone_hidden_kills),
            "prone_hidden_kill_share": float(self.prone_hidden_kills / gk) if self.total_gun_kills > 0 else 0.0,
            "prone_hidden_kills_per_round": float(self.prone_hidden_kills / ep),
            "prone_cf_hidden_kills": cf_hidden,
            "prone_cf_hidden_kill_share": float(cf_hidden / gk) if self.total_gun_kills > 0 else 0.0,
            "prone_cf_hidden_kills_per_round": float(cf_hidden / ep),
            "prone_hidden_causes": {
                "out_of_fov": int(self.prone_hidden_out_of_fov),
                "smoke_or_wall": int(self.prone_hidden_smoke_or_wall),
                "low_cover": int(self.prone_hidden_low_cover),
                "distance_conceal": int(self.prone_hidden_distance_conceal),
            },
            "prone_deaths": int(self.prone_deaths),
            "prone_kdr": (
                float(self.prone_gun_kills / self.prone_deaths)
                if self.prone_deaths > 0
                else float(self.prone_gun_kills)
            ),
            "prone_bouts": int(self.prone_bouts),
            "prone_bouts_per_round": float(self.prone_bouts / ep),
            "mean_prone_bout_s": (
                float((self.prone_bout_ticks_total / self.prone_bouts) / 20.0) if self.prone_bouts > 0 else 0.0
            ),
            "camp_bout_hidden_kills": int(self.camp_bout_hidden_kills),
            "camp_bout_hidden_kills_per_round": float(self.camp_bout_hidden_kills / ep),
        }


class _BatchAutoPosture:
    """Zero-snapshot vectorized parity runner for ``viewer/auto_posture.py:AutoPosture``.

    Matches ``viewer/server.py:5424-5441`` tick-for-tick (including ``evade_ticks > 0`` and
    ``TS_DYN_TEMP_POSTURE_BIT`` skips and ``on_site`` checks) using direct strided ``_TSEnvRaw``
    views and an FFI diff-gate so ``set_manual_posture`` is only called on state changes.
    """

    def __init__(self, env: TactiSwarmVecEnv, n_envs: int, n_act: int) -> None:
        if not hasattr(env, "set_manual_posture") or not hasattr(env, "_env_ptr"):
            raise TypeError("_BatchAutoPosture requires CPU TactiSwarmVecEnv with set_manual_posture")
        self.env = env
        self.n_envs = int(n_envs)
        self.n_act = int(n_act)
        self.still_ticks = np.zeros((self.n_envs, self.n_act), dtype=np.int32)
        self.moving_ticks = np.zeros((self.n_envs, self.n_act), dtype=np.int32)
        self.posture = np.full((self.n_envs, self.n_act), POSTURE_STAND, dtype=np.uint8)
        self._env_bytes: np.ndarray | None = None

        if self.n_envs > 0:
            raw_buf = (ctypes.c_uint8 * (self.n_envs * _TS_ENV_STRIDE)).from_address(
                env._env_ptr(0).value
            )
            env_bytes = np.ctypeslib.as_array(raw_buf).reshape(self.n_envs, _TS_ENV_STRIDE)
            self._env_bytes = env_bytes
            ag_base = int(_TSEnvRaw.agents.offset)
            ag_stride = int(ctypes.sizeof(_TSAgent))

            def _ag_view(field_name: str, dtype: Any) -> np.ndarray:
                off = ag_base + int(getattr(_TSAgent, field_name).offset)
                return np.ndarray(
                    shape=(self.n_envs, self.n_act),
                    dtype=dtype,
                    buffer=env_bytes,
                    offset=off,
                    strides=(_TS_ENV_STRIDE, ag_stride),
                )

            self._v_alive = _ag_view("alive", np.uint8)
            self._v_x = _ag_view("x", np.float32)
            self._v_y = _ag_view("y", np.float32)
            self._v_weapon = _ag_view("weapon", np.uint8)
            self._v_role = _ag_view("role", np.uint8)
            self._v_shield_hp = _ag_view("shield_hp", np.float32)
            self._v_suppression = _ag_view("suppression", np.float32)
            self._v_in_cover = _ag_view("in_cover", np.uint8)
            self._v_evade_ticks = _ag_view("evade_ticks", np.uint8)
            self._v_dyn_flags = _ag_view("dyn_flags", np.uint8)
            self._v_manual_crouch = _ag_view("manual_crouch", np.uint8)

            self._site_ax = np.empty((self.n_envs, 1), dtype=np.float32)
            self._site_ay = np.empty((self.n_envs, 1), dtype=np.float32)
            self._site_ar2 = np.empty((self.n_envs, 1), dtype=np.float32)
            self._site_bx = np.empty((self.n_envs, 1), dtype=np.float32)
            self._site_by = np.empty((self.n_envs, 1), dtype=np.float32)
            self._site_br2 = np.empty((self.n_envs, 1), dtype=np.float32)
            for e in range(self.n_envs):
                raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
                self._site_ax[e, 0] = float(raw.site_a_x)
                self._site_ay[e, 0] = float(raw.site_a_y)
                self._site_ar2[e, 0] = float(raw.site_a_r) ** 2
                self._site_bx[e, 0] = float(raw.site_b_x)
                self._site_by[e, 0] = float(raw.site_b_y)
                self._site_br2[e, 0] = float(raw.site_b_r) ** 2
        else:
            self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_weapon = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_role = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_shield_hp = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_suppression = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_in_cover = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_evade_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_dyn_flags = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_manual_crouch = np.zeros((0, self.n_act), dtype=np.uint8)
            self._site_ax = np.zeros((0, 1), dtype=np.float32)
            self._site_ay = np.zeros((0, 1), dtype=np.float32)
            self._site_ar2 = np.zeros((0, 1), dtype=np.float32)
            self._site_bx = np.zeros((0, 1), dtype=np.float32)
            self._site_by = np.zeros((0, 1), dtype=np.float32)
            self._site_br2 = np.zeros((0, 1), dtype=np.float32)

    def apply(self, move_dirs: np.ndarray, live_e: np.ndarray) -> None:
        if self.n_envs == 0 or not bool(live_e.any()):
            return
        x = self._v_x
        y = self._v_y
        on_a = (x - self._site_ax) ** 2 + (y - self._site_ay) ** 2 <= self._site_ar2
        on_b = (x - self._site_bx) ** 2 + (y - self._site_by) ** 2 <= self._site_br2
        on_site_m = on_a | on_b

        temp_post = (self._v_dyn_flags & _DYN_TEMP_POSTURE_BIT) != 0
        skip = (~live_e[:, None]) | (self._v_evade_ticks > 0) | (temp_post & (~on_site_m))
        active = ~skip
        if not bool(active.any()):
            return

        alive = self._v_alive != 0
        dead_act = active & (~alive)
        if bool(dead_act.any()):
            self.still_ticks[dead_act] = 0
            self.moving_ticks[dead_act] = 0
            self.posture[dead_act] = POSTURE_STAND

        upd = active & alive
        if not bool(upd.any()):
            return

        still_cmd = (move_dirs[:, : self.n_act] & 0x7F) == 0
        self.still_ticks = np.where(upd, np.where(still_cmd, self.still_ticks + 1, 0), self.still_ticks)
        self.moving_ticks = np.where(upd, np.where(still_cmd, 0, self.moving_ticks + 1), self.moving_ticks)

        shielded = (
            (self._v_role == _AP_ROLE_BREACHER)
            & (self._v_weapon == _AP_WEAPON_SHOTGUN)
            & (self._v_shield_hp > 0.0)
        )
        prev_p = self.posture
        was_prone = prev_p == POSTURE_PRONE
        prone_next = np.where(
            self.moving_ticks >= _AP_PRONE_RELEASE_MOVE_TICKS,
            POSTURE_STAND,
            np.where(on_site_m, POSTURE_CROUCH, POSTURE_PRONE),
        )
        pinned = self._v_suppression >= _AP_PRONE_SUPPRESSION
        in_open = self._v_in_cover == 0
        may_prone = (self._v_weapon != _AP_WEAPON_SHOTGUN) & in_open & (~on_site_m)
        hold_next = np.where(
            may_prone & (pinned | (self.still_ticks >= _AP_PRONE_HOLD_TICKS)),
            POSTURE_PRONE,
            POSTURE_CROUCH,
        )
        non_prone_next = np.where(self.still_ticks < _AP_CROUCH_HOLD_TICKS, POSTURE_STAND, hold_next)
        desired = np.where(shielded, POSTURE_STAND, np.where(was_prone, prone_next, non_prone_next)).astype(
            np.uint8
        )
        self.posture = np.where(upd, desired, prev_p)

        # FFI diff-gate: only call into C99 when posture differs from manual_crouch or temp_posture needs clearing
        need_call = upd & ((self.posture != (self._v_manual_crouch & 3)) | temp_post)
        if bool(need_call.any()):
            for e_i, a_i in np.argwhere(need_call):
                self.env.set_manual_posture(int(e_i), int(a_i), int(self.posture[e_i, a_i]))

    def close(self) -> None:
        self._env_bytes = None
        self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_weapon = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_role = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_shield_hp = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_suppression = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_in_cover = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_evade_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_dyn_flags = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_manual_crouch = np.zeros((0, self.n_act), dtype=np.uint8)


class _CampingTracker:
    """Zero-snapshot prone occupancy, behind-cover occlusion & hidden-kill tracker (#269 Item 2)."""

    def __init__(
        self,
        env: TactiSwarmVecEnv,
        n_total: int,
        ts: int,
        specs: Sequence[Any],
        bucket_slices: Sequence[slice],
        blue_stats: Sequence[PostureCampingStats],
        red_stats: Sequence[PostureCampingStats],
    ) -> None:
        self.env = env
        self.n_total = int(n_total)
        self.ts = int(ts)
        self.n_act = 2 * self.ts
        self.specs = specs
        self.bucket_slices = list(bucket_slices)
        self.blue_stats = list(blue_stats)
        self.red_stats = list(red_stats)
        self.env_to_bucket = np.full(self.n_total, -1, dtype=np.int32)
        for b_idx, sl in enumerate(self.bucket_slices):
            self.env_to_bucket[sl] = b_idx
        self.raw_envs: list[_TSEnvRaw] = [
            _TSEnvRaw.from_address(env._env_ptr(e).value) for e in range(self.n_total)
        ]
        self._env_bytes: np.ndarray | None = None
        if self.n_total > 0:
            raw_buf = (ctypes.c_uint8 * (self.n_total * _TS_ENV_STRIDE)).from_address(
                env._env_ptr(0).value
            )
            env_bytes = np.ctypeslib.as_array(raw_buf).reshape(self.n_total, _TS_ENV_STRIDE)
            self._env_bytes = env_bytes
            ag_base = int(_TSEnvRaw.agents.offset)
            ag_stride = int(ctypes.sizeof(_TSAgent))

            def _ag_view(field_name: str, dtype: Any) -> np.ndarray:
                off = ag_base + int(getattr(_TSAgent, field_name).offset)
                return np.ndarray(
                    shape=(self.n_total, self.n_act),
                    dtype=dtype,
                    buffer=env_bytes,
                    offset=off,
                    strides=(_TS_ENV_STRIDE, ag_stride),
                )

            sm_base = int(_TSEnvRaw.smokes.offset)
            sm_stride = int(ctypes.sizeof(_TSSmoke))
            self._v_smoke_active = np.ndarray(
                shape=(self.n_total, MAX_SMOKES),
                dtype=np.uint8,
                buffer=env_bytes,
                offset=sm_base + int(_TSSmoke.active.offset),
                strides=(_TS_ENV_STRIDE, sm_stride),
            )
            self._v_x = _ag_view("x", np.float32)
            self._v_y = _ag_view("y", np.float32)
            self._v_aim_rad = _ag_view("aim_rad", np.float32)
            self._v_alive = _ag_view("alive", np.uint8)
            self._v_role = _ag_view("role", np.uint8)
            self._v_vault_ticks = _ag_view("vault_ticks", np.uint8)
            self._v_blind_ticks = _ag_view("blind_ticks", np.uint8)
            self._v_turn_bloom = _ag_view("turn_bloom", np.float32)
            self._v_shield_raise_cd = _ag_view("shield_raise_cd", np.uint8)
        else:
            self._v_smoke_active = np.zeros((0, MAX_SMOKES), dtype=np.uint8)
            self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_aim_rad = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_role = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_vault_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_blind_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
            self._v_turn_bloom = np.zeros((0, self.n_act), dtype=np.float32)
            self._v_shield_raise_cd = np.zeros((0, self.n_act), dtype=np.uint8)

        self.pre_x = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_y = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_aim_rad = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_alive = np.zeros((self.n_total, self.n_act), dtype=bool)
        self.pre_role = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_vault = np.zeros((self.n_total, self.n_act), dtype=bool)
        self.pre_blind = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_turn_bloom = np.zeros((self.n_total, self.n_act), dtype=np.float64)
        self.pre_muzzle_reveal = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_posture = np.zeros((self.n_total, self.n_act), dtype=np.uint8)
        self.pre_smokes: dict[int, list[tuple[float, float, float]]] = {}
        self.prone_streak = np.zeros((self.n_total, self.n_act), dtype=np.int32)
        self.flushed = np.zeros(self.n_total, dtype=bool)

    def _active_smokes(self, e_i: int) -> list[tuple[float, float, float]]:
        if not bool((self._v_smoke_active[e_i] != 0).any()):
            return []
        raw = self.raw_envs[e_i]
        out: list[tuple[float, float, float]] = []
        for si in range(MAX_SMOKES):
            sm = raw.smokes[si]
            if sm.active:
                out.append((float(sm.x), float(sm.y), float(sm.radius)))
        return out

    def _record_ended_bouts(self, mask: np.ndarray) -> None:
        if not bool(mask.any()):
            return
        ts = self.ts
        for e_i, a_i in np.argwhere(mask):
            e_int = int(e_i)
            a_int = int(a_i)
            dur = int(self.prone_streak[e_int, a_int])
            if dur >= _PRONE_CAMP_BOUT_TICKS:
                b_idx = int(self.env_to_bucket[e_int])
                st_obj = self.blue_stats[b_idx] if a_int < ts else self.red_stats[b_idx]
                st_obj.prone_bouts += 1
                st_obj.prone_bout_ticks_total += dur

    def before_step(
        self,
        live_e: np.ndarray,
        pre_posture: np.ndarray,
        tiles_cache: list[np.ndarray | None],
    ) -> None:
        if self.n_total == 0:
            return
        ts = self.ts
        n_act = self.n_act
        self.pre_x[:] = self._v_x
        self.pre_y[:] = self._v_y
        self.pre_aim_rad[:] = self._v_aim_rad
        self.pre_alive[:] = (self._v_alive != 0) & live_e[:, None]
        self.pre_role[:] = self._v_role
        self.pre_vault[:] = self._v_vault_ticks > 0
        self.pre_blind[:] = self._v_blind_ticks
        self.pre_turn_bloom[:] = self._v_turn_bloom
        self.pre_muzzle_reveal[:] = (self._v_shield_raise_cd >> 4) & 0x0F
        self.pre_posture[:] = pre_posture[:, :n_act]
        self.pre_smokes.clear()

        al = self.pre_alive
        pf = self.pre_posture
        prone_m = al & ((pf & _POSTURE_BIT_PRONE) != 0)
        crouch_m = al & ((pf & _POSTURE_BIT_CROUCH) != 0) & (~prone_m)
        stand_m = al & ((pf & _POSTURE_BIT_CROUCH) == 0)
        conc_m = prone_m & ((pf & _POSTURE_BIT_PRONE_CONCEALED) != 0)
        rev_m = prone_m & ((pf & _POSTURE_BIT_PRONE_REVEALED) != 0)

        for b_idx, sl in enumerate(self.bucket_slices):
            bs = self.blue_stats[b_idx]
            rs = self.red_stats[b_idx]
            bs.alive_ticks += int(al[sl, :ts].sum())
            bs.stand_ticks += int(stand_m[sl, :ts].sum())
            bs.crouch_ticks += int(crouch_m[sl, :ts].sum())
            bs.prone_ticks += int(prone_m[sl, :ts].sum())
            bs.prone_concealed_ticks += int(conc_m[sl, :ts].sum())
            bs.prone_revealed_ticks += int(rev_m[sl, :ts].sum())
            rs.alive_ticks += int(al[sl, ts:n_act].sum())
            rs.stand_ticks += int(stand_m[sl, ts:n_act].sum())
            rs.crouch_ticks += int(crouch_m[sl, ts:n_act].sum())
            rs.prone_ticks += int(prone_m[sl, ts:n_act].sum())
            rs.prone_concealed_ticks += int(conc_m[sl, ts:n_act].sum())
            rs.prone_revealed_ticks += int(rev_m[sl, ts:n_act].sum())

        ended_bout = (self.prone_streak > 0) & (~prone_m) & live_e[:, None]
        if bool(ended_bout.any()):
            self._record_ended_bouts(ended_bout)
        self.prone_streak = np.where(live_e[:, None], np.where(prone_m, self.prone_streak + 1, 0), self.prone_streak)

        # Fast-path O(1) skip when no alive agent is prone on this tick
        if not bool(prone_m.any()):
            return

        prone_envs = np.flatnonzero(prone_m.any(axis=1))
        for e in prone_envs:
            e_i = int(e)
            b_idx = int(self.env_to_bucket[e_i])
            tiles_e = tiles_cache[e_i]
            if tiles_e is None:
                tiles_e = self.env.get_map_tiles(e_i)
                tiles_cache[e_i] = tiles_e
            smks = self._active_smokes(e_i)
            self.pre_smokes[e_i] = smks
            sp = self.specs[e_i]
            rf = int(sp.rule_flags)
            base_vr = float(sp.vision_range)
            smoke_cqb = bool(rf & int(RULE_SMOKE_CQB_LOS))

            for a_i in np.flatnonzero(prone_m[e_i]):
                a_int = int(a_i)
                if bool(self.pre_vault[e_i, a_int]):
                    continue
                is_blue = a_int < ts
                en_start = ts if is_blue else 0
                en_end = n_act if is_blue else ts
                ego_p = int(pf[e_i, a_int])
                ego_x = float(self.pre_x[e_i, a_int])
                ego_y = float(self.pre_y[e_i, a_int])
                ego_z = _target_sight_z_from_posture(ego_p, vaulting=False)
                behind_cov = False
                for en_i in range(en_start, en_end):
                    if not bool(al[e_i, en_i]):
                        continue
                    en_p = int(pf[e_i, en_i])
                    en_v = bool(self.pre_vault[e_i, en_i])
                    en_aim = float(self.pre_aim_rad[e_i, en_i])
                    en_ex, en_ey = _lean_eye_xy(
                        float(self.pre_x[e_i, en_i]),
                        float(self.pre_y[e_i, en_i]),
                        math.cos(en_aim),
                        math.sin(en_aim),
                        en_p,
                    )
                    dx = ego_x - en_ex
                    dy = ego_y - en_ey
                    dist = math.hypot(dx, dy)
                    if dist > base_vr or dist < 1e-4:
                        continue
                    inv_d = 1.0 / dist
                    if _raycast_tile_dist(tiles_e, en_ex, en_ey, dx * inv_d, dy * inv_d, dist, pierce_thin=False) < dist - 1e-3:
                        continue
                    if _smoke_blocks_segment(smks, en_ex, en_ey, ego_x, ego_y, smoke_cqb_los=smoke_cqb):
                        continue
                    en_z = _sight_z_from_posture(en_p, vaulting=en_v)
                    if _low_cover_occludes_z(tiles_e, en_ex, en_ey, en_z, ego_x, ego_y, ego_z):
                        behind_cov = True
                        break
                if behind_cov:
                    st_obj = self.blue_stats[b_idx] if is_blue else self.red_stats[b_idx]
                    st_obj.prone_behind_low_cover_ticks += 1

    def after_step(
        self,
        live_e: np.ndarray,
        events: np.ndarray,
        ev_counts: np.ndarray,
        tiles_cache: list[np.ndarray | None],
    ) -> None:
        if self.n_total == 0:
            return
        active_envs = np.flatnonzero(live_e & (ev_counts > 0))
        if active_envs.size == 0:
            return
        ts = self.ts
        n_act = self.n_act
        for e in active_envs:
            e_i = int(e)
            b_idx = int(self.env_to_bucket[e_i])
            n_ev = int(ev_counts[e_i])
            for ev in events[e_i, :n_ev]:
                if int(ev["kind"]) != EV_KILL:
                    continue
                actor = int(ev["actor"])
                victim = int(ev["target"])
                if not (0 <= actor < n_act and 0 <= victim < n_act) or actor == victim:
                    continue
                actor_team = 0 if actor < ts else 1
                victim_team = 0 if victim < ts else 1
                if actor_team == victim_team:
                    continue
                killer_st = self.blue_stats[b_idx] if actor_team == 0 else self.red_stats[b_idx]
                victim_st = self.blue_stats[b_idx] if victim_team == 0 else self.red_stats[b_idx]
                k_posture = int(self.pre_posture[e_i, actor])
                v_posture = int(self.pre_posture[e_i, victim])
                k_prone = (k_posture & _POSTURE_BIT_PRONE) != 0
                if (v_posture & _POSTURE_BIT_PRONE) != 0:
                    victim_st.prone_deaths += 1
                ev_detail = int(ev["detail"])
                ev_flags = int(ev["flags"])
                is_gun_kill = ev_detail == EVD_NONE and (ev_flags & EVF_MELEE) == 0
                if not is_gun_kill:
                    if k_prone:
                        killer_st.prone_nongun_kills += 1
                    continue
                killer_st.total_gun_kills += 1
                if not k_prone:
                    continue
                killer_st.prone_gun_kills += 1
                tiles_e = tiles_cache[e_i]
                if tiles_e is None:
                    tiles_e = self.env.get_map_tiles(e_i)
                    tiles_cache[e_i] = tiles_e
                smks = self.pre_smokes.get(e_i)
                if smks is None:
                    smks = self._active_smokes(e_i)
                sp = self.specs[e_i]
                cause = _classify_prone_hidden_kill(
                    tiles_e,
                    smoke_xyr=smks,
                    rule_flags=int(sp.rule_flags),
                    base_fov_deg=float(sp.fov_deg),
                    base_vr=float(sp.vision_range),
                    vx=float(self.pre_x[e_i, victim]),
                    vy=float(self.pre_y[e_i, victim]),
                    v_aim=float(self.pre_aim_rad[e_i, victim]),
                    v_role=int(self.pre_role[e_i, victim]),
                    v_posture=v_posture,
                    v_vault=bool(self.pre_vault[e_i, victim]),
                    v_turn_bloom=float(self.pre_turn_bloom[e_i, victim]),
                    v_blind_ticks=int(self.pre_blind[e_i, victim]),
                    kx=float(self.pre_x[e_i, actor]),
                    ky=float(self.pre_y[e_i, actor]),
                    k_aim=float(self.pre_aim_rad[e_i, actor]),
                    k_posture=k_posture,
                    k_vault=bool(self.pre_vault[e_i, actor]),
                    k_muzzle_reveal=int(self.pre_muzzle_reveal[e_i, actor]),
                )
                if cause is not None:
                    killer_st.prone_hidden_kills += 1
                    if cause == "out_of_fov":
                        killer_st.prone_hidden_out_of_fov += 1
                    elif cause == "smoke_or_wall":
                        killer_st.prone_hidden_smoke_or_wall += 1
                    elif cause == "low_cover":
                        killer_st.prone_hidden_low_cover += 1
                    elif cause == "distance_conceal":
                        killer_st.prone_hidden_distance_conceal += 1
                    if cause in ("low_cover", "distance_conceal") and int(self.prone_streak[e_i, actor]) >= _PRONE_CAMP_BOUT_TICKS:
                        killer_st.camp_bout_hidden_kills += 1

    def flush_episodes(self, env_indices: Any) -> None:
        ts = self.ts
        for e in env_indices:
            e_i = int(e)
            if self.flushed[e_i]:
                continue
            self.flushed[e_i] = True
            b_idx = int(self.env_to_bucket[e_i])
            for a_i in range(self.n_act):
                dur = int(self.prone_streak[e_i, a_i])
                if dur >= _PRONE_CAMP_BOUT_TICKS:
                    st_obj = self.blue_stats[b_idx] if a_i < ts else self.red_stats[b_idx]
                    st_obj.prone_bouts += 1
                    st_obj.prone_bout_ticks_total += dur
                self.prone_streak[e_i, a_i] = 0

    def close(self) -> None:
        self.raw_envs.clear()
        self.pre_smokes.clear()
        self._env_bytes = None
        self._v_smoke_active = np.zeros((0, MAX_SMOKES), dtype=np.uint8)
        self._v_x = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_y = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_aim_rad = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_alive = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_role = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_vault_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_blind_ticks = np.zeros((0, self.n_act), dtype=np.uint8)
        self._v_turn_bloom = np.zeros((0, self.n_act), dtype=np.float32)
        self._v_shield_raise_cd = np.zeros((0, self.n_act), dtype=np.uint8)


@dataclass
class MatchResult:
    """Per-episode outcome arrays for one ``blue vs red`` matchup."""

    winners: np.ndarray            # (N,) int: 0 Blue, 1 Red, -1 draw, 2 double loss
    acc: EpisodeAccumulator
    ticks: np.ndarray              # (N,)
    blue_flash_ticks: list[int] = field(default_factory=list)
    red_flash_ticks: list[int] = field(default_factory=list)
    blue_fire_invalid_ticks: int = 0
    blue_fire_on_cd_cmds: int = 0
    blue_util_no_chg_ticks: int = 0
    blue_util_no_chg_cmds: int = 0
    blue_fire_cmds: int = 0
    blue_cmd_move_ticks: int = 0
    blue_snag_4t_ticks: int = 0
    red_fire_invalid_ticks: int = 0
    red_fire_on_cd_cmds: int = 0
    red_util_no_chg_ticks: int = 0
    red_util_no_chg_cmds: int = 0
    red_fire_cmds: int = 0
    red_cmd_move_ticks: int = 0
    red_snag_4t_ticks: int = 0
    blue_realism: RealismStats | None = None
    red_realism: RealismStats | None = None
    blue_aim: AimStats | None = None
    red_aim: AimStats | None = None
    blue_camping: PostureCampingStats | None = None
    red_camping: PostureCampingStats | None = None
    blue_he_util_throws: int = 0
    blue_he_spawn_dumps: int = 0
    red_he_util_throws: int = 0
    red_he_spawn_dumps: int = 0
    map_ids: np.ndarray | None = None
    defused: np.ndarray | None = None
    red_free_defuse_opps: int = 0
    red_free_defuse_convs: int = 0
    loop_ticks: int = 0
    completed: np.ndarray | None = None

    def win_rate(self, team: int) -> float:
        return float(np.mean(self.winners == team)) if len(self.winners) else 0.0


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))


def _pair_hash_v1_seeds(track_id: str, epoch: int, ep_idx: int, bot_role: str) -> tuple[int, int, int]:
    """Order-independent ``(map_seed, env_seed, bot_seed)`` matching ``src.elo_ladder.episode_seeds``.

    Inlined here so ``src/eval_v2.py`` stays self-contained when exported to ``tactiswarm-train``
    (which does not bundle ``src/elo_ladder.py``). Tested for bit-exact parity in ``tests/test_eval_v2_crn.py``.
    """
    tid = str(track_id)
    if not tid.strip() or "|" in tid:
        raise ValueError(f"track_id must be non-empty and contain no '|', got {track_id!r}")
    role = str(bot_role)
    if not role.strip() or "|" in role:
        raise ValueError(f"bot_role must be non-empty and contain no '|', got {bot_role!r}")
    ep = int(epoch)
    idx = int(ep_idx)
    if ep < 0 or idx < 0:
        raise ValueError(f"epoch and ep_idx must be >= 0, got epoch={ep}, ep_idx={idx}")

    def _h(tag: str) -> int:
        digest = hashlib.blake2b(f"{tid}|{ep}|{idx}|{tag}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % (2**31 - 1) + 1

    return _h("map"), _h("env"), _h(f"bot:{role}")


def _classify_match_outcomes(
    res: MatchResult,
    loop_ticks: int,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Classify one directed seat (team 0 attacks, team 1 defends) into 4-way counts and per-map counts."""
    bound = int(loop_ticks) if int(loop_ticks) > 0 else int(getattr(res, "loop_ticks", 0) or 0)
    wa = wd = ties = trunc = dl = 0
    per_map: dict[str, dict[str, int]] = {}
    mids = res.map_ids
    for i in range(len(res.winners)):
        w = int(res.winners[i])
        t = int(res.ticks[i]) if i < len(res.ticks) else 0
        mk = f"m{int(mids[i])}" if mids is not None and i < len(mids) else "m0"
        cell = per_map.setdefault(mk, {"wa": 0, "wd": 0, "ties": 0, "trunc": 0, "dl": 0})
        if w == 0:
            wa += 1
            cell["wa"] += 1
        elif w == 1:
            wd += 1
            cell["wd"] += 1
        elif w == 2:
            dl += 1
            cell["dl"] += 1
        elif w == -1 and (
            bool(res.completed[i])
            if (res.completed is not None and i < len(res.completed))
            else (bound > 0 and t < bound)
        ):
            ties += 1
            cell["ties"] += 1
        else:
            trunc += 1
            cell["trunc"] += 1
    totals = {
        "wins_attacker": wa,
        "wins_defender": wd,
        "ties_mutual_wipe": ties,
        "truncated": trunc,
        "double_loss": dl,
        "decisive": wa + wd + ties,
    }
    return totals, {k: per_map[k] for k in sorted(per_map)}


def make_policy(
    name_or_agent: Any,
    device: torch.device,
    seed: int,
    *,
    radio_mode: str = "normal",
    radio_perm_seed: int | None = None,
    radio_shuffle_groups: Sequence[tuple[slice, int]] | None = None,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    sensor_jam_p: float = 0.0,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> Any:
    if isinstance(name_or_agent, TactiSwarmAgent):
        return SquadPolicyWrapper(
            name_or_agent,
            device=device,
            deterministic=deterministic,
            use_amp=(device.type == "cuda"),
            track_radio_codes=False,
            radio_mode=radio_mode,
            radio_perm_seed=seed if radio_perm_seed is None else int(radio_perm_seed),
            radio_shuffle_groups=radio_shuffle_groups,
            temperature=temperature,
            compile_model=compile_agent,
            sensor_jam_p=sensor_jam_p,
            sensor_jam_seed=seed,
        )
    if float(sensor_jam_p) > 0.0:
        raise ValueError("sensor_jam_p applies to neural agents only, not scripted bots")
    return make_bot(str(name_or_agent), seed=seed, vision_range=vision_range)


def _slice_batch_obs(obs: BatchObs, sl: slice) -> BatchObs:
    """Zero-copy slice of BatchObs along the env dimension (forwards all optional fields)."""
    return slice_batch_obs(obs, sl)


def _build_km_kwargs(
    ag: Any,
    device: torch.device | str,
    env: Any,
    caches: dict[int, StaticBlueprintCache],
    *,
    team: int | np.ndarray,
    team_size: int,
    env_indices: np.ndarray | slice | None = None,
    known_map: bool = True,
    fallback_env_dims: np.ndarray | None = None,
    include_env_dims: bool = True,
) -> dict[str, Any]:
    """Build KM-1/KM-2 kwargs for ``ag`` (shared by ``_km_call_kwargs`` and ``_km_agent_kwargs``)."""
    use_smap = bool(getattr(ag, "use_static_map_obs", False))
    use_mb = bool(getattr(ag, "use_match_brief", False))
    if not (use_smap or use_mb):
        if include_env_dims and fallback_env_dims is not None and env_indices is None:
            return {"env_dims": fallback_env_dims}
        return {}
    n_envs = int(env.n_envs)
    if env_indices is None:
        e_idx = np.arange(n_envs, dtype=np.int64)
    elif isinstance(env_indices, slice):
        e_idx = np.arange(n_envs, dtype=np.int64)[env_indices]
    else:
        e_idx = np.asarray(env_indices, dtype=np.int64).reshape(-1)
    k_envs = int(e_idx.size)
    if k_envs == 0:
        empty_kw: dict[str, Any] = {}
        if use_smap:
            empty_kw["static_blueprint"] = torch.empty(
                (0, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID),
                dtype=torch.float32,
                device=device,
            )
        if use_mb:
            empty_kw["match_brief_base"] = torch.empty(
                (0, MATCH_BRIEF_DIM),
                dtype=torch.float32,
                device=device,
            )
        return empty_kw
    if isinstance(team, (int, np.integer)):
        t_arr = np.full((k_envs,), int(team), dtype=np.int64)
    else:
        t_raw = np.asarray(team, dtype=np.int64).reshape(-1)
        if t_raw.size == k_envs:
            t_arr = t_raw
        elif t_raw.size == n_envs:
            t_arr = t_raw[e_idx]
        else:
            raise ValueError(
                f"team length {t_raw.size} does not match env_indices ({k_envs}) or n_envs ({n_envs})"
            )
    kw: dict[str, Any] = {}
    if use_smap:
        c_key = id(ag)
        cache_obj = caches.get(c_key)
        if cache_obj is None:
            cache_obj = StaticBlueprintCache()
            caches[c_key] = cache_obj
        if known_map:
            bp_e = cache_obj.get_batch(ag, env, e_idx, t_arr, device=device)
        else:
            bp_e = torch.zeros(
                (k_envs, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID),
                dtype=torch.float32,
                device=device,
            )
        kw["static_blueprint"] = (
            bp_e.unsqueeze(1)
            .expand(k_envs, int(team_size), STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
            .reshape(k_envs * int(team_size), STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
            .contiguous()
        )
        if include_env_dims:
            ed_all = getattr(env, "env_dims", None)
            if ed_all is not None:
                if isinstance(ed_all, torch.Tensor):
                    kw["env_dims"] = ed_all[e_idx].detach().cpu().numpy().astype(np.float32)
                else:
                    kw["env_dims"] = np.asarray(ed_all[e_idx], dtype=np.float32)
            elif fallback_env_dims is not None:
                kw["env_dims"] = np.asarray(fallback_env_dims[e_idx], dtype=np.float32)
    elif include_env_dims and fallback_env_dims is not None and env_indices is None:
        kw["env_dims"] = fallback_env_dims
    if use_mb:
        mb_all = env.get_match_brief_base(known_map=known_map)
        mb_e = np.ascontiguousarray(mb_all[e_idx, t_arr], dtype=np.float32)
        mb_ag = np.repeat(mb_e, int(team_size), axis=0)
        kw["match_brief_base"] = torch.from_numpy(mb_ag).to(device=device)
    return kw


def _km_call_kwargs(
    pol: Any,
    env: Any,
    caches: dict[int, StaticBlueprintCache],
    *,
    team: int | np.ndarray,
    team_size: int,
    env_indices: np.ndarray | slice | None = None,
    known_map: bool = True,
    fallback_env_dims: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build KM-1/KM-2 kwargs for ``SquadPolicyWrapper.act_batch[_async]`` (empty for bots/non-KM)."""
    if not isinstance(pol, SquadPolicyWrapper):
        return {}
    return _build_km_kwargs(
        pol.agent,
        pol.device,
        env,
        caches,
        team=team,
        team_size=team_size,
        env_indices=env_indices,
        known_map=known_map,
        fallback_env_dims=fallback_env_dims,
        include_env_dims=True,
    )


def _km_agent_kwargs(
    agent: Any,
    device: torch.device | str,
    env: Any,
    caches: dict[int, StaticBlueprintCache],
    *,
    team: int | np.ndarray,
    team_size: int,
    env_indices: np.ndarray | slice | None = None,
    known_map: bool = True,
) -> dict[str, Any]:
    """Build KM-1/KM-2 kwargs for direct ``agent.act`` / ``agent.actor_logits`` calls (omits ``env_dims``)."""
    return _build_km_kwargs(
        agent,
        device,
        env,
        caches,
        team=team,
        team_size=team_size,
        env_indices=env_indices,
        known_map=known_map,
        include_env_dims=False,
    )


def ablate_nav_bfs_obs(obs: Any) -> Any:
    """Return a shallow copy of ``obs`` with oracle BFS channels ``nav_obs[..., 16:26]`` masked.

    Uses the simulator's neutral ``TS_BFS_UNREACHABLE`` encoding (``da_n = db_n = 1.0`` at slots
    ``16`` and ``21``, descent gradients ``17:21`` and ``22:26`` set to ``0.0``) rather than all
    zeros (which means "standing on both sites" in ``sim/core_slam.inc``). Preserves local
    swept-disk/tile clearance (``0:16``), posture (``26:28``), and K6 site knowledge (``28:32``),
    and never mutates ``obs.nav_obs`` in place.
    """
    nav = getattr(obs, "nav_obs", None)
    if nav is None or nav.shape[-1] <= 16:
        return obs
    nav_masked = np.array(nav, copy=True)
    if nav_masked.shape[-1] > 16:
        nav_masked[..., 16] = 1.0
    if nav_masked.shape[-1] > 17:
        nav_masked[..., 17:21] = 0.0
    if nav_masked.shape[-1] > 21:
        nav_masked[..., 21] = 1.0
    if nav_masked.shape[-1] > 22:
        nav_masked[..., 22:26] = 0.0
    return replace(obs, nav_obs=nav_masked)


def _env_unknown_map_params(env: Any) -> tuple[np.ndarray | float, np.ndarray | bool]:
    """Read per-env ``(fov_deg, live_swept_nav)`` from ``env._specs`` (sanitized to C99 reset rules)."""
    specs = getattr(env, "_specs", None)
    if specs is None or len(specs) == 0:
        return 100.0, True
    fov_arr = np.empty(len(specs), dtype=np.float32)
    live_arr = np.empty(len(specs), dtype=bool)
    for e, sp in enumerate(specs):
        raw_fov = float(getattr(sp, "fov_deg", 100.0))
        fov_arr[e] = np.float32(100.0 if (not math.isfinite(raw_fov) or raw_fov <= 5.0) else raw_fov)
        live_arr[e] = bool(int(getattr(sp, "rule_flags", 0)) & int(RULE_LIVE_SWEPT_NAV))
    return fov_arr, live_arr


def _broadcast_env_param(val: np.ndarray | float | bool, lead: tuple[int, ...], dtype: Any) -> np.ndarray:
    arr = np.asarray(val, dtype=dtype)
    if arr.ndim == 0:
        return np.broadcast_to(arr, lead)
    if arr.shape == lead:
        return arr
    if arr.ndim == 1 and len(lead) >= 1 and arr.shape[0] == lead[0]:
        return np.broadcast_to(arr.reshape((lead[0],) + (1,) * (len(lead) - 1)), lead)
    raise ValueError(f"cannot broadcast env param shape {arr.shape} to lead {lead}")


def ablate_unknown_map_obs(
    obs: Any,
    *,
    fov_deg: np.ndarray | float = 100.0,
    live_swept_nav: np.ndarray | bool = True,
) -> Any:
    """Return a shallow copy of ``obs`` under opt-in KM-3 ``--unknown-map`` (CS2-beacon variant).

    Masks all pre-round static-map leakage outside live FOV without mutating ``obs`` in place:
    - reuses :func:`ablate_nav_bfs_obs` for oracle BFS ``nav_obs[..., 16:26]`` (``TS_BFS_UNREACHABLE``);
    - zeros K6 per-site knowledge ``nav_obs[..., 28:32]``;
    - for ``nav_obs[..., 0:16]``, keeps only rays strictly inside the agent's live FOV cone
      (``~blind & live_swept_nav & (EGO_DIR_COS >= cos(0.5 * eff_fov))``, with Scout ``+20 deg``
      bonus matching ``sim/core_slam.inc``). Masked clearance slots ``0:8`` become ``1.0`` (unknown,
      keeping ``compute_move_mask`` open so walls are never leaked or permanently lock movement; dead
      agents stay ``0.0``), and masked cover/door flags ``8:16`` become ``0.0``. When
      ``live_swept_nav`` is False, all 8 rays are masked because C99 casts them on ``static_tiles``;
    - zeros radius-derived in-site flag ``self_obs[..., SO_IN_SITE]`` (``so[30]``).

    Retains CS2 bomb-site beacon vectors and plant progress ``self_obs[..., 17:23]`` (progress at
    ``19``/``22``), armed-site flags ``23:25``, and defuse progress ``25``; callers must
    also pass ``known_map=False`` to :func:`_km_call_kwargs` so ``static_blueprint`` and
    spawn/site-radius ``match_brief`` slots are zeroed.
    """
    nav = getattr(obs, "nav_obs", None)
    so = getattr(obs, "self_obs", None)
    if nav is None and so is None:
        return obs

    out_obs = ablate_nav_bfs_obs(obs) if nav is not None else obs
    updates: dict[str, Any] = {}

    if nav is not None:
        nav_cur = getattr(out_obs, "nav_obs")
        # Copy if ablate_nav_bfs_obs returned the original array unchanged (e.g. width <= 16).
        nav_masked = np.array(nav_cur, copy=(nav_cur is nav))
        d_nav = nav_masked.shape[-1]
        lead = nav_masked.shape[:-1]
        if d_nav > 28:
            nav_masked[..., 28:32] = 0.0
        n_rays = min(8, d_nav)
        if n_rays > 0:
            fov_b = _broadcast_env_param(fov_deg, lead, np.float32)
            live_b = _broadcast_env_param(live_swept_nav, lead, bool)
            if so is not None:
                if so.shape[:-1] != lead:
                    raise ValueError(
                        f"ablate_unknown_map_obs self_obs lead shape {so.shape[:-1]} != nav_obs lead shape {lead}"
                    )
                is_scout = (so[..., SO_ROLE_SCOUT] > 0.5) if so.shape[-1] > SO_ROLE_SCOUT else False
                blind = (so[..., SO_BLIND] > 0.0) if so.shape[-1] > SO_BLIND else False
                alive = (so[..., SO_ALIVE] > 0.5) if so.shape[-1] > SO_ALIVE else True
            else:
                is_scout = False
                blind = False
                alive = True
            scout_bonus = np.float32(_ROLE_FOV_BONUS[2])
            eff_fov_deg = np.clip(
                fov_b + np.where(is_scout, scout_bonus, np.float32(0.0)),
                np.float32(10.0),
                np.float32(360.0),
            )
            eff_fov_cos = np.cos(
                np.float32(0.5) * eff_fov_deg * np.float32(math.pi / 180.0)
            ).astype(np.float32)
            ego_cos = np.asarray(EGO_DIR_COS[:n_rays], dtype=np.float32)
            in_fov = (~np.asarray(blind, dtype=bool)[..., None]) & live_b[..., None] & (ego_cos >= eff_fov_cos[..., None])
            alive_arr = np.asarray(alive, dtype=bool)[..., None]
            nav_masked[..., :n_rays] = np.where(
                alive_arr,
                np.where(in_fov, nav_masked[..., :n_rays], np.float32(1.0)),
                np.float32(0.0),
            )
            if d_nav > 8:
                f_end = min(16, d_nav)
                f_cnt = f_end - 8
                nav_masked[..., 8:f_end] = np.where(
                    alive_arr & in_fov[..., :f_cnt], nav_masked[..., 8:f_end], np.float32(0.0)
                )
        updates["nav_obs"] = nav_masked

    if so is not None and so.shape[-1] > SO_IN_SITE:
        so_masked = np.array(so, copy=True)
        so_masked[..., SO_IN_SITE] = 0.0
        updates["self_obs"] = so_masked

    return replace(out_obs, **updates) if updates else out_obs


def _mask_ally_tokens_per_env(
    obs: BatchObs,
    learner_team: np.ndarray,
    team_size: int,
    *,
    out_tokens: np.ndarray | None = None,
    out_token_mask: np.ndarray | None = None,
) -> BatchObs:
    """Mask TS_TOK_ALLY tokens on each env's learner side (0=Blue, 1=Red) without mutating obs.

    Only the learner team's agent slots are guaranteed to be populated in the returned ``tokens`` /
    ``token_mask`` when reusable ``out_tokens`` / ``out_token_mask`` buffers are supplied (callers
    passing those buffers read only the learner slots, matching ``SquadPolicyWrapper``).
    """
    src_tk = np.asarray(obs.tokens)
    src_tm = np.asarray(obs.token_mask)
    ts = int(team_size)
    n_act = 2 * ts
    n_envs = int(learner_team.shape[0])
    reuse = out_tokens is not None and out_token_mask is not None
    tokens = out_tokens if reuse else src_tk.copy()
    token_mask = out_token_mask if reuse else src_tm.copy()

    # Fast path for uniform or sorted [0..0, 1..1] team layouts (avoids full-array fancy-index copies).
    if n_envs > 0 and int(learner_team[0]) == 0 and int(learner_team[-1]) == 0 and bool(np.all(learner_team == 0)):
        if reuse:
            np.copyto(tokens[:, :ts], src_tk[:, :ts])
            np.copyto(token_mask[:, :ts], src_tm[:, :ts])
        tk_b = tokens[:, :ts]
        tm_b = token_mask[:, :ts]
        ally_b = (tm_b > 0) & (tk_b[:, :, :, 0] > 0.5)
        tm_b[ally_b] = 0
        tk_b[ally_b] = 0.0
    elif n_envs > 0 and int(learner_team[0]) == 1 and int(learner_team[-1]) == 1 and bool(np.all(learner_team == 1)):
        if reuse:
            np.copyto(tokens[:, ts:n_act], src_tk[:, ts:n_act])
            np.copyto(token_mask[:, ts:n_act], src_tm[:, ts:n_act])
        tk_r = tokens[:, ts:n_act]
        tm_r = token_mask[:, ts:n_act]
        ally_r = (tm_r > 0) & (tk_r[:, :, :, 0] > 0.5)
        tm_r[ally_r] = 0
        tk_r[ally_r] = 0.0
    elif n_envs > 0 and int(learner_team[0]) == 0 and int(learner_team[-1]) == 1 and bool(
        np.all(learner_team[: int(np.searchsorted(learner_team, 1))] == 0)
        and np.all(learner_team[int(np.searchsorted(learner_team, 1)) :] == 1)
    ):
        split_n = int(np.searchsorted(learner_team, 1))
        if reuse:
            np.copyto(tokens[:split_n, :ts], src_tk[:split_n, :ts])
            np.copyto(token_mask[:split_n, :ts], src_tm[:split_n, :ts])
            np.copyto(tokens[split_n:, ts:n_act], src_tk[split_n:, ts:n_act])
            np.copyto(token_mask[split_n:, ts:n_act], src_tm[split_n:, ts:n_act])
        tk_b = tokens[:split_n, :ts]
        tm_b = token_mask[:split_n, :ts]
        ally_b = (tm_b > 0) & (tk_b[:, :, :, 0] > 0.5)
        tm_b[ally_b] = 0
        tk_b[ally_b] = 0.0
        tk_r = tokens[split_n:, ts:n_act]
        tm_r = token_mask[split_n:, ts:n_act]
        ally_r = (tm_r > 0) & (tk_r[:, :, :, 0] > 0.5)
        tm_r[ally_r] = 0
        tk_r[ally_r] = 0.0
    else:
        if reuse:
            np.copyto(tokens, src_tk)
            np.copyto(token_mask, src_tm)
        blue_envs = learner_team == 0
        red_envs = ~blue_envs
        if bool(blue_envs.any()):
            ally_b = (token_mask[blue_envs, :ts] > 0) & (tokens[blue_envs, :ts, :, 0] > 0.5)
            tm_b = token_mask[blue_envs, :ts]
            tm_b[ally_b] = 0
            token_mask[blue_envs, :ts] = tm_b
            tk_b = tokens[blue_envs, :ts]
            tk_b[ally_b] = 0.0
            tokens[blue_envs, :ts] = tk_b
        if bool(red_envs.any()):
            ally_r = (token_mask[red_envs, ts:n_act] > 0) & (tokens[red_envs, ts:n_act, :, 0] > 0.5)
            tm_r = token_mask[red_envs, ts:n_act]
            tm_r[ally_r] = 0
            token_mask[red_envs, ts:n_act] = tm_r
            tk_r = tokens[red_envs, ts:n_act]
            tk_r[ally_r] = 0.0
            tokens[red_envs, ts:n_act] = tk_r
    return replace(
        obs,
        tokens=tokens,
        token_mask=token_mask,
    )


def _stat_team_val(st: Any, team_field: str, total_field: str) -> float:
    """Read per-team stat counter when available, falling back to match-total for legacy structs/mocks."""
    val = getattr(st, team_field, None)
    return float(val) if val is not None else float(getattr(st, total_field, 0.0))


def _accum_realism_episode_stats(
    blue_r: RealismStats,
    red_r: RealismStats,
    st: Any,
    ep_t: int,
) -> None:
    """Accumulate per-episode C99 TSEpisodeStats (including Slice H3a HE metrics) into RealismStats."""
    blue_r.total_round_ticks += ep_t
    red_r.total_round_ticks += ep_t
    blue_r.enemies_blinded += float(getattr(st, "enemies_blinded_by_blue", 0))
    red_r.enemies_blinded += float(getattr(st, "enemies_blinded_by_red", 0))
    blue_r.smoke_los_blocks += _stat_team_val(st, "smoke_los_blocks_blue", "smoke_los_blocks")
    red_r.smoke_los_blocks += _stat_team_val(st, "smoke_los_blocks_red", "smoke_los_blocks")
    blue_r.cover_blocks += _stat_team_val(st, "cover_blocks_blue", "cover_blocks")
    red_r.cover_blocks += _stat_team_val(st, "cover_blocks_red", "cover_blocks")
    blue_r.shield_blocks += _stat_team_val(st, "shield_blocks_blue", "shield_blocks")
    red_r.shield_blocks += _stat_team_val(st, "shield_blocks_red", "shield_blocks")
    blue_r.he_thrown += float(getattr(st, "he_thrown_blue", 0))
    red_r.he_thrown += float(getattr(st, "he_thrown_red", 0))
    blue_r.he_enemy_dmg += float(getattr(st, "he_enemy_dmg_blue", 0.0))
    red_r.he_enemy_dmg += float(getattr(st, "he_enemy_dmg_red", 0.0))
    blue_r.he_kills += float(getattr(st, "he_kills_blue", 0))
    red_r.he_kills += float(getattr(st, "he_kills_red", 0))
    blue_r.total_kills += float(getattr(st, "kills_blue", 0))
    red_r.total_kills += float(getattr(st, "kills_red", 0))
    blue_r.he_self_dmg += _stat_team_val(st, "he_self_dmg_blue", "he_self_dmg")
    red_r.he_self_dmg += _stat_team_val(st, "he_self_dmg_red", "he_self_dmg")
    blue_r.he_self_kills += _stat_team_val(st, "he_self_kills_blue", "he_self_kills")
    red_r.he_self_kills += _stat_team_val(st, "he_self_kills_red", "he_self_kills")
    blue_r.he_ff_dmg += _stat_team_val(st, "he_ff_dmg_blue", "he_ff_dmg")
    red_r.he_ff_dmg += _stat_team_val(st, "he_ff_dmg_red", "he_ff_dmg")
    blue_r.he_doors_breached += _stat_team_val(st, "he_doors_breached_blue", "he_doors_breached")
    red_r.he_doors_breached += _stat_team_val(st, "he_doors_breached_red", "he_doors_breached")


# RFC #188 M0: base walk speed (TS_WALK_SPEED) and per-role multipliers (ROLE_SPEED_MULT, core.c).
_M0_WALK_SPEED = 4.5
_M0_ROLE_SPEED_MULT = np.array([1.0, 1.0, 1.15], dtype=np.float64)
# Slicing-the-pie ceiling from RFC #188 §3.2: pie_max_spd = 0.56 * role_walk_spd.
_M0_PIE_MAX_FRAC = 0.56
# A tick counts as full sprint when SPRINT was commanded and speed exceeds 1.05x the role walk speed.
_M0_SPRINT_SPEED_FRAC = 1.05
# Post-sprint / post-vault window: shots within this many ticks after the last sprint / vault tick.
# Matches the longest recovery RFC #188 M1 introduces for these cases (DMR sprint-out 4 t, vault 3 t).
_M0_RECOVERY_WINDOW_TICKS = 3


_M3_NON_COMBAT_TICKS = 40  # RFC #188 M3: 2 s with no visible enemy and no damage


class _MoveDisciplineState:
    """Cross-tick per-agent memory for the RFC #188 M0 move-vs-shoot baseline audit.

    Exact definitions (``t`` is the tick about to be stepped; "pre" values are read before it):

    * ``shots_moving``: a fired shot whose pre-tick speed is above 0.5 m/s.
    * ``shots_displacing``: a fired shot whose pre-tick speed is above the slicing-the-pie ceiling
      ``0.56 * 4.5 * ROLE_SPEED_MULT[role] * spec.speed_mult``.
    * Full sprint during tick ``t-1``: SPRINT (stance act 1) was commanded at ``t-1`` and the pre-tick
      speed at ``t`` exceeds ``1.05x`` the role walk speed. ``last_sprint_t`` records ``t-1``.
    * ``sprint_exits``: full sprint during ``t-1`` and SPRINT not commanded at ``t``;
      ``sprint_exit_instant_shots``: those exits that fire at ``t`` (zero sprint-to-fire delay).
    * ``shots_post_sprint``: a fired shot with ``1 <= t - last_sprint_t <= 3``.
    * Vault active at ``t``: ``self_obs[37]`` (``vault_ticks > 0``) before the step; ``last_vault_t``
      records ``t``. ``vault_landings``: vault active at ``t-1`` but not at ``t`` (first tick firing is
      legal); ``vault_landing_instant_shots``: those landings that fire at ``t``.
    * ``shots_post_vault``: a fired shot with ``1 <= t - last_vault_t <= 3``.
    * ``deaths``: alive before the step, dead after it. ``tagged_deaths``: deaths whose victim still
      carried B2 bullet-tag ticks (an earlier hit's slow) before the killing step.
    * RFC #188 M3 ``evade_starts``: a maneuver began this tick (``self_obs[56]`` evade ticks 0 before the
      step, > 0 after it; only possible under TS_RULE_DYNAMIC_MOVEMENT). The agent is "in combat" at ``t``
      when, before the step, it sees an enemy token or, across the step, it loses HP; ``last_combat_t``
      keeps the latest such tick. ``non_combat_evades``: evade starts with ``t - last_combat_t > 40``
      (2 s with no enemy in sight and no HP lost), e.g. sprint-evading from spawn to site. See ``_m3_evade_flags``.
    """

    def __init__(self, n_envs: int, n_act: int) -> None:
        self.prev_act = np.full((n_envs, n_act), -1, dtype=np.int16)
        self.prev_vault = np.zeros((n_envs, n_act), dtype=bool)
        self.last_sprint_t = np.full((n_envs, n_act), -1_000_000, dtype=np.int64)
        self.last_vault_t = np.full((n_envs, n_act), -1_000_000, dtype=np.int64)
        self.last_combat_t = np.full((n_envs, n_act), -1_000_000, dtype=np.int64)


def _m3_evade_flags(
    *,
    t: int,
    pre_so: np.ndarray,
    post_so: np.ndarray,
    pre_alive: np.ndarray,
    pre_has_vis_en: np.ndarray | None,
    last_combat_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """RFC #188 M3 gate metric for one tick: ``(evade_start, non_combat_evade)`` per agent.

    Updates ``last_combat_t`` in place first: the agent is in combat at ``t`` when it saw an enemy token
    before the step, or when its HP (``self_obs[6]``) dropped across the step. "Took damage" is an HP drop
    only: a hit fully absorbed by the Breacher shield does not count. An evade starts when ``self_obs[56]``
    (evade ticks) goes from 0 to > 0; it is non-combat when ``t - last_combat_t > 40`` (2 s).
    """
    in_combat = pre_alive & (post_so[..., 6] < pre_so[..., 6] - 1e-6)
    if pre_has_vis_en is not None:
        in_combat = in_combat | (pre_alive & pre_has_vis_en)
    last_combat_t[in_combat] = t
    if pre_so.shape[-1] > 56:
        evade_start = pre_alive & (pre_so[..., 56] <= 0.0) & (post_so[..., 56] > 0.0)
    else:
        evade_start = np.zeros_like(pre_alive)
    non_combat_evade = evade_start & ((t - last_combat_t) > _M3_NON_COMBAT_TICKS)
    return evade_start, non_combat_evade


def _role_walk_speed(pre_so: np.ndarray, specs: Sequence[Any]) -> np.ndarray:
    """Per-agent role walk speed ``4.5 * ROLE_SPEED_MULT[role] * spec.speed_mult`` in m/s."""
    role_idx = np.argmax(pre_so[..., 10:13], axis=-1)
    speed_mult = np.array([float(getattr(sp, "speed_mult", 1.0) or 1.0) for sp in specs], dtype=np.float64)
    if speed_mult.shape[0] != pre_so.shape[0]:
        speed_mult = np.ones(pre_so.shape[0], dtype=np.float64)
    return _M0_WALK_SPEED * _M0_ROLE_SPEED_MULT[role_idx] * speed_mult[:, None]


def _update_realism_step_vectorized(
    *,
    t: int,
    ts: int,
    n_act: int,
    pre_so: np.ndarray,
    post_so: np.ndarray,
    pre_gs: np.ndarray,
    post_gs: np.ndarray,
    post_tm: np.ndarray,
    post_tok: np.ndarray,
    pre_has_vis_en: np.ndarray | None,
    act_all: np.ndarray,
    pre_live_e: np.ndarray,
    cum_spin: np.ndarray,
    blue_stats: Sequence[RealismStats],
    red_stats: Sequence[RealismStats],
    bucket_slices: Sequence[slice],
    specs: Sequence[Any],
    env: TactiSwarmVecEnv,
    tiles_cache: list[np.ndarray | None],
    pre_posture: np.ndarray | None = None,
    move_state: _MoveDisciplineState | None = None,
    pre_tag: np.ndarray | None = None,
) -> None:
    """Vectorized per-tick realism accounting (exact parity with legacy loop, zero Python spin loops)."""
    pre_alive = (pre_so[..., 8] > 0.5) & pre_live_e[:, None]
    post_alive = (post_so[..., 8] > 0.5) & pre_live_e[:, None]
    both_alive = pre_alive & post_alive
    pre_aim = np.arctan2(pre_so[..., 5], pre_so[..., 4])
    post_aim = np.arctan2(post_so[..., 5], post_so[..., 4])
    daim = (post_aim - pre_aim + math.pi) % (2.0 * math.pi) - math.pi
    vx = pre_so[..., 2] * 10.0
    vy = pre_so[..., 3] * 10.0
    spd = np.hypot(vx, vy)
    moving = pre_alive & (spd > 0.5)
    dot = (vx * pre_so[..., 4] + vy * pre_so[..., 5]) / np.maximum(spd, 1e-6)
    backpedal = moving & (dot < -0.25)
    sprint_exp = pre_alive & (act_all == 1) & (pre_so[..., 7] <= np.float32(0.05))
    valid_util = pre_alive & (act_all == 3) & (pre_so[..., 13] >= 0.25) & (pre_so[..., 15] <= 0.15 + 1e-4)
    if t <= 25 and pre_has_vis_en is not None:
        spawn_dump = valid_util & (~pre_has_vis_en)
    else:
        spawn_dump = np.zeros_like(valid_util)
    is_he_util = pre_so[..., 46] < -0.5
    he_util = valid_util & is_he_util
    he_spawn_dump = spawn_dump & is_he_util
    valid_ping = pre_alive & (act_all == 4) & (pre_so[..., 16] <= 0.075 + 1e-4)
    breacher_both = both_alive & (pre_so[..., 10] > 0.5)
    sh_toggle = breacher_both & ((pre_so[..., 49] > 0.5) != (post_so[..., 49] > 0.5))
    fired = both_alive & (act_all == 2) & (
        (post_so[..., 32] < pre_so[..., 32] - 1e-4)
        | ((pre_so[..., 32] > 1e-4) & (pre_so[..., 33] <= 1e-4) & (post_so[..., 33] > 1e-4))
        | (
            (pre_so[..., 32] <= 1e-4)
            & (pre_so[..., 33] > 1e-4)
            & (post_so[..., 33] <= 1e-4)
            & (post_so[..., 32] < 1.0 - 1e-4)
        )
    )
    fired_cov = fired & (pre_so[..., 36] > 0.75)
    fired_near_cov = fired & (pre_so[..., 36] >= 0.5)
    if pre_posture is not None:
        fired_crouch = fired & ((pre_posture & 1) != 0)
        fired_lean = fired & ((pre_posture & 6) != 0)
    else:
        fired_crouch = fired & (pre_so[..., 36] > 0.75)
        fired_lean = np.zeros_like(fired)

    md = move_state is not None
    if md:
        walk = _role_walk_speed(pre_so, specs)
        shot_moving = fired & (spd > 0.5)
        shot_displacing = fired & (spd > _M0_PIE_MAX_FRAC * walk)
        was_sprinting = pre_alive & (move_state.prev_act == 1) & (spd > _M0_SPRINT_SPEED_FRAC * walk)
        move_state.last_sprint_t[was_sprinting] = t - 1
        sprint_exit = was_sprinting & (act_all != 1)
        sprint_exit_shot = sprint_exit & fired
        d_sprint = t - move_state.last_sprint_t
        shot_post_sprint = fired & (d_sprint >= 1) & (d_sprint <= _M0_RECOVERY_WINDOW_TICKS)
        vault_now = pre_alive & (pre_so[..., 37] > 0.5)
        move_state.last_vault_t[vault_now] = t
        landing = pre_alive & move_state.prev_vault & (~vault_now)
        landing_shot = landing & fired
        d_vault = t - move_state.last_vault_t
        shot_post_vault = fired & (d_vault >= 1) & (d_vault <= _M0_RECOVERY_WINDOW_TICKS)
        died = pre_alive & (~(post_so[..., 8] > 0.5))
        tagged_death = died & (pre_tag > 0) if pre_tag is not None else np.zeros_like(died)
        evade_start, non_combat_evade = _m3_evade_flags(
            t=t, pre_so=pre_so, post_so=post_so, pre_alive=pre_alive, pre_has_vis_en=pre_has_vis_en,
            last_combat_t=move_state.last_combat_t,
        )
        move_state.prev_act = np.where(pre_alive, act_all.astype(np.int16), -1).astype(np.int16)
        move_state.prev_vault = vault_now

    rad_thr = math.radians(4.5)
    two_pi = 2.0 * math.pi
    abs_daim = np.abs(daim)
    cum_spin[~both_alive | (abs_daim < rad_thr)] = 0.0
    active_turn = both_alive & (abs_daim >= rad_thr)
    spins_arr = np.zeros(cum_spin.shape, dtype=np.int64)
    if bool(active_turn.any()):
        cur_cs = cum_spin[active_turn]
        cur_d = daim[active_turn]
        sign_flip = (cur_cs != 0.0) & ((cur_cs > 0.0) != (cur_d > 0.0))
        upd_cs = np.where(sign_flip, cur_d, cur_cs + cur_d)
        abs_upd = np.abs(upd_cs)
        spun = abs_upd >= (two_pi - 1e-6)
        if bool(spun.any()):
            n_sp = np.where(spun, np.floor((abs_upd + 1e-6) / two_pi).astype(np.int64), 0)
            rem = upd_cs - np.sign(upd_cs) * n_sp * two_pi
            rem = np.where(np.abs(rem) < 1e-5, 0.0, rem)
            upd_cs = np.where(spun, rem, upd_cs)
            spins_arr[active_turn] = n_sp
        cum_spin[active_turn] = upd_cs

    deg_daim = np.degrees(abs_daim)
    for b_idx, b_sl in enumerate(bucket_slices):
        for r_obj, a_sl in ((blue_stats[b_idx], slice(0, ts)), (red_stats[b_idx], slice(ts, n_act))):
            ba_s = both_alive[b_sl, a_sl]
            r_obj.rot_sum_deg += float(deg_daim[b_sl, a_sl][ba_s].sum())
            r_obj.rot_ticks += int(ba_s.sum())
            r_obj.move_ticks += int(moving[b_sl, a_sl].sum())
            r_obj.backpedal_ticks += int(backpedal[b_sl, a_sl].sum())
            r_obj.pings_total += int(valid_ping[b_sl, a_sl].sum())
            r_obj.util_throws += int(valid_util[b_sl, a_sl].sum())
            r_obj.spawn_util_dumps += int(spawn_dump[b_sl, a_sl].sum())
            r_obj.he_util_throws += int(he_util[b_sl, a_sl].sum())
            r_obj.he_spawn_dumps += int(he_spawn_dump[b_sl, a_sl].sum())
            r_obj.sprint_exhaust_exploit_ticks += int(sprint_exp[b_sl, a_sl].sum())
            r_obj.breacher_alive_ticks += int(breacher_both[b_sl, a_sl].sum())
            r_obj.shield_toggles += int(sh_toggle[b_sl, a_sl].sum())
            r_obj.shots_fired += int(fired[b_sl, a_sl].sum())
            r_obj.shots_from_cover += int(fired_cov[b_sl, a_sl].sum())
            r_obj.shots_near_cover += int(fired_near_cov[b_sl, a_sl].sum())
            r_obj.shots_from_crouch += int(fired_crouch[b_sl, a_sl].sum())
            r_obj.shots_from_lean += int(fired_lean[b_sl, a_sl].sum())
            r_obj.full_360_spins += int(spins_arr[b_sl, a_sl].sum())
            if md:
                r_obj.shots_moving += int(shot_moving[b_sl, a_sl].sum())
                r_obj.shots_displacing += int(shot_displacing[b_sl, a_sl].sum())
                r_obj.sprint_exits += int(sprint_exit[b_sl, a_sl].sum())
                r_obj.sprint_exit_instant_shots += int(sprint_exit_shot[b_sl, a_sl].sum())
                r_obj.shots_post_sprint += int(shot_post_sprint[b_sl, a_sl].sum())
                r_obj.vault_landings += int(landing[b_sl, a_sl].sum())
                r_obj.vault_landing_instant_shots += int(landing_shot[b_sl, a_sl].sum())
                r_obj.shots_post_vault += int(shot_post_vault[b_sl, a_sl].sum())
                r_obj.deaths += int(died[b_sl, a_sl].sum())
                r_obj.tagged_deaths += int(tagged_death[b_sl, a_sl].sum())
                r_obj.evade_starts += int(evade_start[b_sl, a_sl].sum())
                r_obj.non_combat_evades += int(non_combat_evade[b_sl, a_sl].sum())
                if pre_tag is not None:
                    r_obj.tag_observed = True

    env_to_bucket = np.full(pre_so.shape[0], -1, dtype=np.int64)
    for b_idx, b_sl in enumerate(bucket_slices):
        env_to_bucket[b_sl] = b_idx

    if bool(valid_ping.any()):
        post_gs_ag = post_gs[:, 16 : 16 + n_act * 4].reshape(-1, n_act, 4)
        for e_i, a_i in np.argwhere(valid_ping):
            e_int, a_int = int(e_i), int(a_i)
            b_idx = int(env_to_bucket[e_int])
            if b_idx < 0:
                continue
            r_obj = blue_stats[b_idx] if a_int < ts else red_stats[b_idx]
            team_sign = 1.0 if a_int < ts else -1.0
            ax = float(post_gs_ag[e_int, a_int, 0]) * float(OBS_POS_SCALE)
            ay = float(post_gs_ag[e_int, a_int, 1]) * float(OBS_POS_SCALE)
            use_post_aim = bool(post_alive[e_int, a_int])
            ca = float(post_so[e_int, a_int, 4] if use_post_aim else pre_so[e_int, a_int, 4])
            sa = float(post_so[e_int, a_int, 5] if use_post_aim else pre_so[e_int, a_int, 5])
            p_mask = (
                (post_tm[e_int, a_int] > 0)
                & (post_tok[e_int, a_int, :, 5] > 0.5)
                & (post_tok[e_int, a_int, :, 11] > 0.75)
                & (post_tok[e_int, a_int, :, 15] >= 0.995)
            )
            p_idxs = np.flatnonzero(p_mask)
            if p_idxs.size == 0:
                continue
            rdx = post_tok[e_int, a_int, p_idxs, 6].astype(np.float64) * 32.0
            rdy = post_tok[e_int, a_int, p_idxs, 7].astype(np.float64) * 32.0
            rlen = np.hypot(rdx, rdy)
            al = np.where(rlen > 1e-4, (rdx * ca + rdy * sa) / np.maximum(rlen, 1e-12), 1.0)
            best_k = int(np.argmax(al))
            best_px = ax + float(rdx[best_k])
            best_py = ay + float(rdy[best_k])
            r_obj.pings_evaluated += 1
            ag_signs = post_gs_ag[e_int, :, 3]
            en_mask = (ag_signs != 0.0) & (ag_signs != team_sign)
            if bool(en_mask.any()):
                ex = post_gs_ag[e_int, en_mask, 0].astype(np.float64) * float(OBS_POS_SCALE)
                ey = post_gs_ag[e_int, en_mask, 1].astype(np.float64) * float(OBS_POS_SCALE)
                if bool((((ex - best_px) ** 2 + (ey - best_py) ** 2) <= 25.0).any()):
                    r_obj.pings_within_5m += 1

    if bool(fired.any()):
        fire_coords = np.argwhere(fired)
        e_arr = fire_coords[:, 0]
        a_arr = fire_coords[:, 1]
        m_shots = len(e_arr)
        pre_gs_ag = pre_gs[:, 16 : 16 + n_act * 4].reshape(-1, n_act, 4)
        shots_ag = pre_gs_ag[e_arr]
        sx = shots_ag[np.arange(m_shots), a_arr, 0].astype(np.float64) * float(OBS_POS_SCALE)
        sy = shots_ag[np.arange(m_shots), a_arr, 1].astype(np.float64) * float(OBS_POS_SCALE)
        use_pa = post_alive[e_arr, a_arr]
        ca = np.where(use_pa, post_so[e_arr, a_arr, 4], pre_so[e_arr, a_arr, 4]).astype(np.float64)
        sa = np.where(use_pa, post_so[e_arr, a_arr, 5], pre_so[e_arr, a_arr, 5]).astype(np.float64)
        ox = sx + ca * 0.35
        oy = sy + sa * 0.35
        max_t = np.full(m_shots, 400.0, dtype=np.float64)
        team_sign = np.where(a_arr < ts, 1.0, -1.0)

        ag_x = shots_ag[:, :, 0].astype(np.float64) * float(OBS_POS_SCALE)
        ag_y = shots_ag[:, :, 1].astype(np.float64) * float(OBS_POS_SCALE)
        ag_sign = shots_ag[:, :, 3].astype(np.float64)
        mx = ox[:, None] - ag_x
        my = oy[:, None] - ag_y
        b_dot = mx * ca[:, None] + my * sa[:, None]
        r2 = 0.65 * 0.65
        c_val = mx * mx + my * my - r2
        disc = b_dot * b_dot - c_val
        hit_ok = (~((c_val > 0.0) & (b_dot > 0.0))) & (disc >= 0.0)
        t_hit = np.maximum(0.0, -b_dot - np.sqrt(np.maximum(0.0, disc)))
        hit_ok = hit_ok & (t_hit < max_t[:, None])
        t_eff = np.where(hit_ok, t_hit, np.inf)

        en_mask = (ag_sign != 0.0) & (ag_sign != team_sign[:, None])
        t_enemy = np.where(en_mask, t_eff, np.inf).min(axis=1)
        eff_max_t = np.minimum(max_t, t_enemy)

        j_idx = np.arange(n_act)[None, :]
        al_mask = (j_idx != a_arr[:, None]) & (ag_sign == team_sign[:, None])
        if pre_posture is not None:
            al_crouched = (pre_posture[e_arr, :] & 1) != 0
        else:
            al_crouched = pre_so[e_arr, :, 36] > 0.75
        al_dist2 = (ag_x - sx[:, None]) ** 2 + (ag_y - sy[:, None]) ** 2
        shootover = al_crouched & (al_dist2 <= 6.25)
        t_ally = np.where(al_mask & (~shootover), t_eff, np.inf).min(axis=1)

        for ci in np.flatnonzero(t_ally < eff_max_t):
            e_int = int(e_arr[ci])
            a_int = int(a_arr[ci])
            best_ally_t = float(t_ally[ci])
            tiles = tiles_cache[e_int]
            if tiles is None:
                tiles = env.get_map_tiles(e_int)
                tiles_cache[e_int] = tiles
            pierce_thin = bool(int(specs[e_int].rule_flags) & RULE_PAPER_WALLS)
            t_wall = _raycast_tile_dist(
                tiles,
                float(ox[ci]),
                float(oy[ci]),
                float(ca[ci]),
                float(sa[ci]),
                best_ally_t + 1e-3,
                pierce_thin=pierce_thin,
            )
            if best_ally_t < t_wall:
                b_idx = int(env_to_bucket[e_int])
                if b_idx >= 0:
                    r_obj = blue_stats[b_idx] if a_int < ts else red_stats[b_idx]
                    r_obj.ally_body_shots += 1


# Global-state columns come from sim.contract (mirrors sim/core_obs.inc). C-core team 0 is
# Red (T-Attack) and team 1 is Blue (CT-Defend) in the spectator view.
FREE_DEFUSE_MIN_FUSE_NORM = 0.45


def free_defuse_opportunity_mask(global_state: np.ndarray) -> np.ndarray:
    """Return a ``[E]`` bool mask of envs where Blue (CT-Defend) can defuse unopposed.

    A free-defuse opportunity is a tick where the bomb is armed on either site, every
    Red (T-Attack) attacker is dead, at least one Blue (CT-Defend) defender is alive, and
    at least ``FREE_DEFUSE_MIN_FUSE_NORM`` of the fuse remains.
    """
    gs = np.asarray(global_state)
    armed = (gs[:, GS_SITE_A_ARMED] > 0.5) | (gs[:, GS_SITE_B_ARMED] > 0.5)
    return (
        armed
        & (gs[:, GS_TEAM0_ALIVE_FRAC] <= 0.0)
        & (gs[:, GS_TEAM1_ALIVE_FRAC] > 0.0)
        & (gs[:, GS_FUSE_NORM] >= FREE_DEFUSE_MIN_FUSE_NORM)
    )


def _resolve_eval_map_pool(map_pool: str = "classic", map_id: int | None = None) -> tuple[int, ...]:
    if map_id is not None:
        mid = int(map_id)
        if not (0 <= mid < NUM_TOTAL_MAPS):
            raise ValueError(f"map_id must be in [0, {NUM_TOTAL_MAPS - 1}], got {mid}")
        return (mid,)
    key = str(map_pool or "classic").strip().lower()
    if key not in MAP_POOLS:
        raise ValueError(f"Unknown map_pool {map_pool!r}; valid choices: {sorted(MAP_POOLS)}")
    return MAP_POOLS[key]


def _eval_map_report(map_pool: str, map_id: int | None, played_map_ids: Any) -> dict[str, Any]:
    """Report keys naming the pool a section was asked for and the maps it actually played."""
    return {
        "map_pool": str(map_pool or "classic"),
        "map_id": map_id,
        "map_ids": sorted({int(m) for m in played_map_ids}),
    }


def play_matchup(
    blue: Any,
    red: Any,
    n_episodes: int,
    preset_id: int,
    seed: int,
    *,
    mask_team: int | None = None,
    ablate_nav_bfs_team: int | None = None,
    unknown_map_team: int | None = None,
    max_ticks: int = 2000,
    spread_stride: int = 4,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    collect_realism: bool = False,
    collect_aim: bool = False,
    auto_posture: bool = False,
    collect_camping: bool = False,
) -> MatchResult:
    """Run exactly one round in each of ``n_episodes`` environments (no auto-reset)."""
    _assert_no_human_cont_aim(rule_flags_or)
    base_preset_rf = int(PRESET_RULE_FLAGS.get(int(preset_id), int(DEFAULT_RULE_FLAGS)))
    resolved_rf_pm = (base_preset_rf | int(rule_flags_or)) & ~int(rule_flags_clear)
    _assert_no_km2_voice_only(getattr(blue, "agent", blue), resolved_rf_pm, context="play_matchup blue")
    _assert_no_km2_voice_only(getattr(red, "agent", red), resolved_rf_pm, context="play_matchup red")
    rng = np.random.default_rng(seed)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    specs = []
    for i in range(n_episodes):
        sp = preset_mutator(
            preset_id=preset_id,
            map_seed=int(rng.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
        if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
            sp.max_ticks = int(max_ticks)
        specs.append(sp)
    any_he_active = any((int(sp.rule_flags) & int(RULE_HE_GRENADES)) != 0 for sp in specs)
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
    use_nav = bool(
        _needs_nav_obs(getattr(blue, "agent", None))
        or _needs_nav_obs(getattr(red, "agent", None))
        or _bot_needs_nav_obs(blue)
        or _bot_needs_nav_obs(red)
    )
    use_slam = bool(
        getattr(getattr(blue, "agent", None), "use_slam_obs", False)
        or getattr(getattr(red, "agent", None), "use_slam_obs", False)
    )
    use_aud, use_vis = _multimodal_obs_flags([getattr(blue, "agent", None), getattr(red, "agent", None)])
    env = TactiSwarmVecEnv(
        n_envs=n_episodes,
        preset_id=preset_id,
        seed=seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=use_nav,
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=use_slam,
        include_callout_mask=any_comms_active,
        # One reset, then both policies act on every env every tick, so their ``vis_tick`` is the env's.
        vis_refresh_stride=_shared_vis_refresh_stride([blue, red]),
    )
    try:
        ts = env.team_size
        n_act = 2 * ts
        obs = env.reset(seeds=int(seed) * 1000 + 1)
        for pol in (blue, red):
            if hasattr(pol, "reset"):
                pol.reset(n_envs=n_episodes, team_size=ts)
        _seed_everything(seed)

        done = np.zeros(n_episodes, dtype=bool)
        winners = np.full(n_episodes, -1, dtype=np.int64)
        ticks = np.zeros(n_episodes, dtype=np.int64)
        map_ids = np.array([int(sp.map_id) for sp in specs], dtype=np.int32)
        defused = np.zeros(n_episodes, dtype=bool)
        acc = EpisodeAccumulator()
        b_sum = np.zeros(n_episodes)
        b_cnt = np.zeros(n_episodes)
        r_sum = np.zeros(n_episodes)
        r_cnt = np.zeros(n_episodes)
        blue_flash_ticks: list[int] = []
        red_flash_ticks: list[int] = []
        blue_fire_invalid_ticks = 0
        blue_fire_on_cd_cmds = 0
        blue_util_no_chg_ticks = 0
        blue_util_no_chg_cmds = 0
        blue_fire_cmds = 0
        red_fire_invalid_ticks = 0
        red_fire_on_cd_cmds = 0
        red_util_no_chg_ticks = 0
        red_util_no_chg_cmds = 0
        red_fire_cmds = 0
        blue_cmd_move_ticks = 0
        blue_snag_4t_ticks = 0
        red_cmd_move_ticks = 0
        red_snag_4t_ticks = 0
        blue_he_util_throws = 0
        blue_he_spawn_dumps = 0
        red_he_util_throws = 0
        red_he_spawn_dumps = 0
        snag_streak = np.zeros((n_episodes, n_act), dtype=np.int32)

        move = np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_episodes, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
        act = np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )
        blue_use_reload = bool(
            getattr(getattr(blue, "agent", None), "use_reload_head", False)
            and getattr(getattr(blue, "agent", None), "reload_head", None) is not None
        )
        red_use_reload = bool(
            getattr(getattr(red, "agent", None), "use_reload_head", False)
            and getattr(getattr(red, "agent", None), "reload_head", None) is not None
        )
        any_reload_active = blue_use_reload or red_use_reload
        reload_all: np.ndarray | None = (
            np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8) if any_reload_active else None
        )
        blue_r = RealismStats(episodes=n_episodes) if collect_realism else None
        red_r = RealismStats(episodes=n_episodes) if collect_realism else None
        blue_a = AimStats(episodes=n_episodes) if collect_aim else None
        red_a = AimStats(episodes=n_episodes) if collect_aim else None
        blue_c = PostureCampingStats(episodes=n_episodes) if collect_camping else None
        red_c = PostureCampingStats(episodes=n_episodes) if collect_camping else None
        cum_spin = np.zeros((n_episodes, n_act), dtype=np.float64) if collect_realism else None
        move_state = _MoveDisciplineState(n_episodes, n_act) if collect_realism else None
        tiles_cache: list[np.ndarray | None] = [None] * n_episodes
        single_bucket_slices = (slice(0, n_episodes),)
        auto_posture_runner = _BatchAutoPosture(env, n_episodes, n_act) if auto_posture else None
        aim_tracker = (
            _AimTracker(
                env,
                n_episodes,
                ts,
                specs,
                single_bucket_slices,
                (blue_a,),
                (red_a,),
                learner_team_arr=None,
            )
            if collect_aim
            else None
        )
        camping_tracker = (
            _CampingTracker(
                env,
                n_episodes,
                ts,
                specs,
                single_bucket_slices,
                (blue_c,),
                (red_c,),
            )
            if (collect_camping and blue_c is not None and red_c is not None)
            else None
        )
        free_defuse_opp_e = np.zeros((n_episodes,), dtype=bool)
        red_free_defuse_opps = 0
        red_free_defuse_convs = 0
        km_caches_h2h: dict[int, StaticBlueprintCache] = {}
        unk_fov, unk_live_swept = _env_unknown_map_params(env) if unknown_map_team is not None else (100.0, True)
        loop_ticks = round_loop_ticks(specs)
        for t in range(loop_ticks):
            if t % spread_stride == 0:
                pos = obs.self_obs[:, :n_act, 0:2] * 64.0
                alive = obs.self_obs[:, :n_act, 8] > 0.5
                bs, bv = compute_team_spatial_spread(pos[:, :ts], alive[:, :ts])
                rs, rv = compute_team_spatial_spread(pos[:, ts:n_act], alive[:, ts:n_act])
                live = ~done
                b_sum += np.where(bv & live, bs, 0.0)
                b_cnt += (bv & live)
                r_sum += np.where(rv & live, rs, 0.0)
                r_cnt += (rv & live)
            obs_b = mask_ally_tokens(obs, team=0, team_size=ts) if mask_team == 0 else obs
            obs_r = mask_ally_tokens(obs, team=1, team_size=ts) if mask_team == 1 else obs
            if unknown_map_team == 0:
                obs_b = ablate_unknown_map_obs(obs_b, fov_deg=unk_fov, live_swept_nav=unk_live_swept)
            elif ablate_nav_bfs_team == 0:
                obs_b = ablate_nav_bfs_obs(obs_b)
            if unknown_map_team == 1:
                obs_r = ablate_unknown_map_obs(obs_r, fov_deg=unk_fov, live_swept_nav=unk_live_swept)
            elif ablate_nav_bfs_team == 1:
                obs_r = ablate_nav_bfs_obs(obs_r)
            rm_h2h = env.compute_reload_mask() if reload_all is not None else None
            rm_kw_b = {"reload_mask": rm_h2h} if (rm_h2h is not None and blue_use_reload) else {}
            rm_kw_r = {"reload_mask": rm_h2h} if (rm_h2h is not None and red_use_reload) else {}
            bm, ba, bs_ = blue.act_batch(
                obs_b,
                team=0,
                team_size=ts,
                **rm_kw_b,
                **_km_call_kwargs(
                    blue, env, km_caches_h2h, team=0, team_size=ts, known_map=(unknown_map_team != 0)
                ),
            )
            rm, ra, rs_ = red.act_batch(
                obs_r,
                team=1,
                team_size=ts,
                **rm_kw_r,
                **_km_call_kwargs(
                    red, env, km_caches_h2h, team=1, team_size=ts, known_map=(unknown_map_team != 1)
                ),
            )

            live_e = ~done
            alive_b = (obs.self_obs[:, :ts, 8] > 0.5) & live_e[:, None]
            alive_r = (obs.self_obs[:, ts:n_act, 8] > 0.5) & live_e[:, None]
            blue_fire_cmds += int(((bs_ == 2) & alive_b).sum())
            red_fire_cmds += int(((rs_ == 2) & alive_r).sum())
            no_delay = (obs.global_state[:, 119] < 0.1) & live_e
            if bool(no_delay.any()):
                sm_sub = compute_stance_mask(
                    torch.from_numpy(obs.self_obs[no_delay, :n_act]),
                    num_stance_acts=NUM_STANCE_ACTS,
                ).numpy()
                ab_sub = alive_b[no_delay]
                ar_sub = alive_r[no_delay]
                f_inv_b = ab_sub & (~sm_sub[:, :ts, 2])
                f_inv_r = ar_sub & (~sm_sub[:, ts:n_act, 2])
                blue_fire_invalid_ticks += int(f_inv_b.sum())
                blue_fire_on_cd_cmds += int(((bs_[no_delay] == 2) & f_inv_b).sum())
                red_fire_invalid_ticks += int(f_inv_r.sum())
                red_fire_on_cd_cmds += int(((rs_[no_delay] == 2) & f_inv_r).sum())
                u_nochg_b = ab_sub & (obs.self_obs[no_delay, :ts, 13] < 0.25)
                u_nochg_r = ar_sub & (obs.self_obs[no_delay, ts:n_act, 13] < 0.25)
                blue_util_no_chg_ticks += int(u_nochg_b.sum())
                blue_util_no_chg_cmds += int(((bs_[no_delay] == 3) & u_nochg_b).sum())
                red_util_no_chg_ticks += int(u_nochg_r.sum())
                red_util_no_chg_cmds += int(((rs_[no_delay] == 3) & u_nochg_r).sum())

            move[:, :ts], aim[:, :ts], act[:, :ts] = bm, ba, bs_
            move[:, ts:n_act], aim[:, ts:n_act], act[:, ts:n_act] = rm, ra, rs_
            if auto_posture_runner is not None:
                auto_posture_runner.apply(move, live_e)
            pre_x_sn = obs.self_obs[:, :n_act, 0].astype(np.float64) * float(OBS_POS_SCALE)
            pre_y_sn = obs.self_obs[:, :n_act, 1].astype(np.float64) * float(OBS_POS_SCALE)
            pre_alive_sn = (obs.self_obs[:, :n_act, 8] > 0.5) & live_e[:, None]
            pre_vault_sn = obs.self_obs[:, :n_act, 37] > 0.5
            cmd_move_sn = move[:, :n_act].copy()
            pre_posture: np.ndarray | None = (
                env.get_agent_posture()[:, :n_act].copy()
                if ((collect_realism or collect_aim or collect_camping) and hasattr(env, "get_agent_posture"))
                else None
            )
            if collect_realism:
                pre_tag = (
                    env.get_agent_tag_ticks()[:, :n_act] if hasattr(env, "get_agent_tag_ticks") else None
                )
                pre_so = obs.self_obs[:, :n_act].copy()
                pre_gs = obs.global_state.copy()
                pre_has_vis_en = (
                    ((obs.token_mask[:, :n_act] > 0) & (obs.tokens[:, :n_act, :, 1] > 0.5)).any(axis=-1)
                    if (t <= 25 or move_state is not None)
                    else None
                )
                pre_live_e = live_e.copy()
            elif any_he_active and bool((act[:, :n_act] == 3).any()):
                so_pre = obs.self_obs[:, :n_act]
                he_v = (
                    pre_alive_sn
                    & (act[:, :n_act] == 3)
                    & (so_pre[..., 13] >= 0.25)
                    & (so_pre[..., 15] <= 0.15 + 1e-4)
                    & (so_pre[..., 46] < -0.5)
                )
                if bool(he_v.any()):
                    blue_he_util_throws += int(he_v[:, :ts].sum())
                    red_he_util_throws += int(he_v[:, ts:n_act].sum())
                    if t <= 25:
                        has_ve = ((obs.token_mask[:, :n_act] > 0) & (obs.tokens[:, :n_act, :, 1] > 0.5)).any(axis=-1)
                        he_sd = he_v & (~has_ve)
                        blue_he_spawn_dumps += int(he_sd[:, :ts].sum())
                        red_he_spawn_dumps += int(he_sd[:, ts:n_act].sum())
            if aim_tracker is not None:
                aim_tracker.before_step(obs, live_e, pre_posture, tiles_cache, act_all=act[:, :n_act])
            if camping_tracker is not None and pre_posture is not None:
                camping_tracker.before_step(live_e, pre_posture, tiles_cache)
            free_defuse_opp_e |= live_e & free_defuse_opportunity_mask(obs.global_state)
            if call_all is not None:
                bc = getattr(blue, "last_callouts", None)
                rc = getattr(red, "last_callouts", None)
                call_all[:, :ts] = bc if bc is not None else 0
                call_all[:, ts:n_act] = rc if rc is not None else 0
            if reload_all is not None:
                br = getattr(blue, "last_reloads", None)
                rr = getattr(red, "last_reloads", None)
                reload_all[:, :ts] = br if br is not None else 0
                reload_all[:, ts:n_act] = rr if rr is not None else 0
            if call_all is not None or reload_all is not None:
                step_kw: dict[str, Any] = {"auto_reset": False}
                if call_all is not None:
                    step_kw["callouts"] = call_all
                if reload_all is not None:
                    step_kw["reloads"] = reload_all
                obs, _, d = env.step(move, aim, act, **step_kw)
            else:
                obs, _, d = env.step(move, aim, act, auto_reset=False)
            post_x_sn = obs.self_obs[:, :n_act, 0].astype(np.float64) * float(OBS_POS_SCALE)
            post_y_sn = obs.self_obs[:, :n_act, 1].astype(np.float64) * float(OBS_POS_SCALE)
            post_alive_sn = (obs.self_obs[:, :n_act, 8] > 0.5) & live_e[:, None]
            post_vault_sn = obs.self_obs[:, :n_act, 37] > 0.5
            both_alive_sn = pre_alive_sn & post_alive_sn
            disp_sn = np.hypot(post_x_sn - pre_x_sn, post_y_sn - pre_y_sn)
            active_move_sn = both_alive_sn & ((cmd_move_sn & 0x7F) != 0) & (~pre_vault_sn) & (~post_vault_sn)
            snag_raw_sn = active_move_sn & (disp_sn < 0.05)
            snag_streak = np.where(snag_raw_sn, snag_streak + 1, 0)
            snag_4t_sn = snag_streak >= 4
            blue_cmd_move_ticks += int(active_move_sn[:, :ts].sum())
            blue_snag_4t_ticks += int(snag_4t_sn[:, :ts].sum())
            red_cmd_move_ticks += int(active_move_sn[:, ts:n_act].sum())
            red_snag_4t_ticks += int(snag_4t_sn[:, ts:n_act].sum())
            events, ev_counts = env.get_events()
            if camping_tracker is not None:
                camping_tracker.after_step(live_e, events, ev_counts, tiles_cache)
            for e in np.flatnonzero((ev_counts > 0) & (~done)):
                e_i = int(e)
                for ev in events[e_i, : int(ev_counts[e_i])]:
                    kind = int(ev["kind"])
                    if kind == EV_FLASH_THROWN:
                        if int(ev["team"]) == 0:
                            blue_flash_ticks.append(int(ev["tick"]))
                        else:
                            red_flash_ticks.append(int(ev["tick"]))
                    elif kind == EV_DOOR_BREACH:
                        tiles_cache[e_i] = None
            if aim_tracker is not None:
                aim_tracker.after_step(live_e, events, ev_counts, tiles_cache)
            if collect_realism and blue_r is not None and red_r is not None and cum_spin is not None:
                _update_realism_step_vectorized(
                    t=t,
                    ts=ts,
                    n_act=n_act,
                    pre_so=pre_so,
                    post_so=obs.self_obs[:, :n_act],
                    pre_gs=pre_gs,
                    post_gs=obs.global_state,
                    post_tm=obs.token_mask[:, :n_act],
                    post_tok=obs.tokens[:, :n_act],
                    pre_has_vis_en=pre_has_vis_en,
                    act_all=act[:, :n_act],
                    pre_live_e=pre_live_e,
                    cum_spin=cum_spin,
                    blue_stats=(blue_r,),
                    red_stats=(red_r,),
                    bucket_slices=single_bucket_slices,
                    specs=specs,
                    env=env,
                    tiles_cache=tiles_cache,
                    pre_posture=pre_posture,
                    move_state=move_state,
                    pre_tag=pre_tag,
                )
            ticks += ~done
            newly = (d.astype(bool)) & ~done
            for e in np.flatnonzero(newly):
                st = env.get_stats(int(e))
                winners[e] = int(st.winner)
                defused[e] = bool(int(getattr(st, "defused", 0)) or int(getattr(st, "win_reason", 0)) == 4)
                if bool(free_defuse_opp_e[e]):
                    red_free_defuse_opps += 1
                    if bool(defused[e]):
                        red_free_defuse_convs += 1
                acc.add_episode(
                    st,
                    blue_spatial_spread=float(b_sum[e] / b_cnt[e]) if b_cnt[e] else None,
                    red_spatial_spread=float(r_sum[e] / r_cnt[e]) if r_cnt[e] else None,
                    episode_ticks=int(ticks[e]),
                )
                if collect_realism and blue_r is not None and red_r is not None:
                    _accum_realism_episode_stats(blue_r, red_r, st, int(ticks[e]))
            if aim_tracker is not None and bool(newly.any()):
                aim_tracker.flush_episodes(np.flatnonzero(newly))
            if camping_tracker is not None and bool(newly.any()):
                camping_tracker.flush_episodes(np.flatnonzero(newly))
            done |= newly
            if done.all():
                break
        if aim_tracker is not None:
            aim_tracker.flush_episodes(np.arange(n_episodes))
        if camping_tracker is not None:
            camping_tracker.flush_episodes(np.arange(n_episodes))
        return MatchResult(
            winners=winners,
            acc=acc,
            ticks=ticks,
            blue_flash_ticks=blue_flash_ticks,
            red_flash_ticks=red_flash_ticks,
            blue_fire_invalid_ticks=blue_fire_invalid_ticks,
            blue_fire_on_cd_cmds=blue_fire_on_cd_cmds,
            blue_util_no_chg_ticks=blue_util_no_chg_ticks,
            blue_util_no_chg_cmds=blue_util_no_chg_cmds,
            blue_fire_cmds=blue_fire_cmds,
            blue_cmd_move_ticks=blue_cmd_move_ticks,
            blue_snag_4t_ticks=blue_snag_4t_ticks,
            red_fire_invalid_ticks=red_fire_invalid_ticks,
            red_fire_on_cd_cmds=red_fire_on_cd_cmds,
            red_util_no_chg_ticks=red_util_no_chg_ticks,
            red_util_no_chg_cmds=red_util_no_chg_cmds,
            red_fire_cmds=red_fire_cmds,
            red_cmd_move_ticks=red_cmd_move_ticks,
            red_snag_4t_ticks=red_snag_4t_ticks,
            blue_realism=blue_r,
            red_realism=red_r,
            blue_aim=blue_a,
            red_aim=red_a,
            blue_camping=blue_c,
            red_camping=red_c,
            blue_he_util_throws=blue_r.he_util_throws if blue_r is not None else blue_he_util_throws,
            blue_he_spawn_dumps=blue_r.he_spawn_dumps if blue_r is not None else blue_he_spawn_dumps,
            red_he_util_throws=red_r.he_util_throws if red_r is not None else red_he_util_throws,
            red_he_spawn_dumps=red_r.he_spawn_dumps if red_r is not None else red_he_spawn_dumps,
            map_ids=map_ids,
            defused=defused,
            red_free_defuse_opps=int(red_free_defuse_opps),
            red_free_defuse_convs=int(red_free_defuse_convs),
            loop_ticks=int(loop_ticks),
            completed=done.copy(),
        )
    finally:
        if "auto_posture_runner" in locals() and auto_posture_runner is not None:
            auto_posture_runner.close()
        if "camping_tracker" in locals() and camping_tracker is not None:
            camping_tracker.close()
        if "aim_tracker" in locals() and aim_tracker is not None:
            aim_tracker.close()
        env.close()


def play_batched_matchups(
    learner: TactiSwarmAgent,
    device: torch.device,
    buckets: Sequence[tuple[int, str | TactiSwarmAgent, int, int]],
    n_episodes: int,
    *,
    mask_learner_allies: bool = False,
    ablate_nav_bfs: bool = False,
    unknown_map: bool = False,
    radio_mode: str = "normal",
    radio_perm_seed: int | None = None,
    max_ticks: int = 2000,
    spread_stride: int = 4,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    collect_realism: bool = False,
    collect_aim: bool = False,
    deterministic: bool = False,
    compile_agent: bool = False,
    batch_seed: int = 17,
    sensor_jam_p: float = 0.0,
    auto_posture: bool = False,
    collect_camping: bool = False,
    seed_scheme: str = "legacy",
    track_id: str | None = None,
    epoch: int | None = None,
    ep_start: int = 0,
    skip_aux_diagnostics: bool = False,
) -> list[MatchResult]:
    """Run ``len(buckets)`` matchups in ONE ``TactiSwarmVecEnv`` & ONE learner forward pass/tick.

    Each bucket is ``(learner_team, bot_name_or_agent, preset_id, bucket_seed)``. All buckets
    must share the same ``team_size``. Per-bucket map specs, C99 RNG seeds, and independent
    opponents (CPU scripted bots or GPU neural checkpoints) match sequential ``play_matchup``.
    """
    _assert_no_human_cont_aim(rule_flags_or)
    if skip_aux_diagnostics:
        collect_aim = False
        collect_camping = False
    if seed_scheme not in ("legacy", "pair_hash_v1"):
        raise ValueError(f"unsupported seed_scheme {seed_scheme!r} (expected 'legacy' or 'pair_hash_v1')")
    k_buckets = len(buckets)
    if k_buckets == 0:
        return []
    n_ep = int(n_episodes)
    n_total = k_buckets * n_ep
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    if seed_scheme == "pair_hash_v1":
        if n_ep <= 0 or n_ep % len(pool) != 0:
            raise ValueError(
                f"seed_scheme='pair_hash_v1' requires n_episodes ({n_ep}) to be a positive multiple "
                f"of map pool size ({len(pool)})"
            )
        if int(ep_start) < 0:
            raise ValueError(f"ep_start must be >= 0, got {ep_start}")
        pool_slug = "heldout" if map_pool == "spatial_heldout" else map_pool
        if track_id:
            eff_track_id = track_id
        else:
            sp0 = preset_mutator(preset_id=buckets[0][2])
            _apply_rule_flags(sp0, rule_flags_or, rule_flags_clear)
            rf0 = int(sp0.rule_flags)
            ts0 = int(getattr(sp0, "team_size", 5) or 5)
            rule_slug = (
                f"era{CURRENT_PHYSICS_ERA}_std"
                if rf0 == int(DEFAULT_RULE_FLAGS)
                else f"era{CURRENT_PHYSICS_ERA}_rf_{rf0:x}"
            )
            eff_track_id = f"{rule_slug}/{ts0}v{ts0}/{pool_slug}"
        eff_epoch = int(batch_seed if epoch is None else epoch)
        if eff_epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {eff_epoch}")

    specs: list[Any] = []
    seed_arr = np.empty(n_total, dtype=np.uint64)
    learner_team_arr = np.empty(n_total, dtype=np.int64)
    bucket_slices: list[slice] = []
    bots_inst: list[tuple[Any, slice, int]] = []
    opp_groups: dict[int, tuple[TactiSwarmAgent, list[int], list[int]]] = {}

    for b_idx, (l_team, opp, pid, b_seed) in enumerate(buckets):
        base_preset_rf = int(PRESET_RULE_FLAGS.get(int(pid), int(DEFAULT_RULE_FLAGS)))
        resolved_rf_b = (base_preset_rf | int(rule_flags_or)) & ~int(rule_flags_clear)
        _assert_no_km2_voice_only(learner, resolved_rf_b, context=f"play_batched_matchups learner bucket={b_idx}")
        if isinstance(opp, TactiSwarmAgent):
            _assert_no_km2_voice_only(opp, resolved_rf_b, context=f"play_batched_matchups opponent bucket={b_idx}")
        sl = slice(b_idx * n_ep, (b_idx + 1) * n_ep)
        bucket_slices.append(sl)
        learner_team_arr[sl] = int(l_team)
        opp_team = 1 - int(l_team)
        if seed_scheme == "pair_hash_v1":
            bot_role = "attacker" if opp_team == 0 else "defender"
            bot_seed_eff = int(_pair_hash_v1_seeds(eff_track_id, eff_epoch, int(ep_start), bot_role)[2])
            for i in range(n_ep):
                m_seed, e_seed, _ = _pair_hash_v1_seeds(eff_track_id, eff_epoch, int(ep_start) + i, bot_role)
                sp = preset_mutator(
                    preset_id=pid,
                    map_seed=int(m_seed),
                    map_id=pool[(int(ep_start) + i) % len(pool)],
                    map_select=MAP_SELECT_EXPLICIT,
                )
                _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
                if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
                    sp.max_ticks = int(max_ticks)
                specs.append(sp)
                seed_arr[b_idx * n_ep + i] = np.uint64(e_seed)
        else:
            bot_seed_eff = int(b_seed)
            rng = np.random.default_rng(b_seed)
            base_env_seed = int(b_seed) * 1000 + 1
            for i in range(n_ep):
                sp = preset_mutator(
                    preset_id=pid,
                    map_seed=int(rng.integers(1, 2**31 - 1)),
                    map_id=pool[i % len(pool)],
                    map_select=MAP_SELECT_EXPLICIT,
                )
                _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
                if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
                    sp.max_ticks = int(max_ticks)
                specs.append(sp)
                seed_arr[b_idx * n_ep + i] = np.uint64(base_env_seed + i)
        if isinstance(opp, TactiSwarmAgent):
            oid = id(opp)
            if oid not in opp_groups:
                opp_groups[oid] = (opp, [], [])
            env_range = range(b_idx * n_ep, (b_idx + 1) * n_ep)
            if opp_team == 0:
                opp_groups[oid][1].extend(env_range)
            else:
                opp_groups[oid][2].extend(env_range)
        else:
            bucket_vr = _spec_vision_range(specs[sl.start]) if sl.start < len(specs) else float(DEFAULT_VISION_RANGE)
            bots_inst.append((make_bot(str(opp), seed=bot_seed_eff, vision_range=bucket_vr), sl, opp_team))
    any_he_active = any((int(sp.rule_flags) & int(RULE_HE_GRENADES)) != 0 for sp in specs)
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)

    all_agents = [learner, *(ag for ag, _, _ in opp_groups.values())]
    use_nav = (
        any(_needs_nav_obs(ag) for ag in all_agents)
        or any(_bot_needs_nav_obs(bot_obj) for bot_obj, _, _ in bots_inst)
    )
    use_slam = any(bool(getattr(ag, "use_slam_obs", False)) for ag in all_agents)
    use_aud, use_vis = _multimodal_obs_flags(all_agents)
    env = TactiSwarmVecEnv(
        n_envs=n_total,
        preset_id=buckets[0][2],
        seed=batch_seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=use_nav,
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=use_slam,
        include_callout_mask=any_comms_active,
        # One round per env and no reset: each policy acts on all its live envs every tick (the
        # active-env compaction and the all-done opponent skip drop only finished rounds).
        vis_refresh_stride=_shared_vis_refresh_stride(all_agents),
    )
    try:
        ts = env.team_size
        n_act = 2 * ts
        obs = env.reset(seeds=seed_arr)

        radio_shuffle_groups = (
            [(sl, int(b_seed)) for (_, _, _, b_seed), sl in zip(buckets, bucket_slices)]
            if radio_mode == "shuffled"
            else None
        )
        learner_pol = make_policy(
            learner,
            device,
            batch_seed,
            radio_mode=radio_mode,
            radio_perm_seed=batch_seed if radio_perm_seed is None else int(radio_perm_seed),
            radio_shuffle_groups=radio_shuffle_groups,
            temperature=temperature,
            deterministic=deterministic,
            compile_agent=compile_agent,
            sensor_jam_p=sensor_jam_p,
            vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
        )
        learner_pol.reset(n_envs=n_total, team_size=ts)
        for bot_obj, _, _ in bots_inst:
            if hasattr(bot_obj, "reset"):
                bot_obj.reset(n_envs=n_ep, team_size=ts)
        km_caches_bots: dict[int, StaticBlueprintCache] = {}
        neural_opps: list[tuple[SquadPolicyWrapper, np.ndarray, np.ndarray, int]] = []
        for opp_agent, t0_envs, t1_envs in opp_groups.values():
            opp_pol = make_policy(
                opp_agent,
                device,
                batch_seed,
                radio_mode="normal",
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
            )
            opp_pol.reset(n_envs=n_total, team_size=ts)
            t0_arr = np.asarray(t0_envs, dtype=np.int64)
            t1_arr = np.asarray(t1_envs, dtype=np.int64)
            # Order team-0 envs before team-1 envs so SquadPolicyWrapper hits its use_split fast path.
            opp_env_idx = np.concatenate([t0_arr, t1_arr])
            opp_team_arr = np.concatenate(
                [np.zeros(t0_arr.size, dtype=np.int64), np.ones(t1_arr.size, dtype=np.int64)]
            )
            neural_opps.append((opp_pol, opp_env_idx, opp_team_arr, int(t0_arr.size)))
        _seed_everything(batch_seed)

        done = np.zeros(n_total, dtype=bool)
        winners = np.full(n_total, -1, dtype=np.int64)
        ticks = np.zeros(n_total, dtype=np.int64)
        map_ids = np.array([int(sp.map_id) for sp in specs], dtype=np.int32)
        defused = np.zeros(n_total, dtype=bool)
        accs = [EpisodeAccumulator() for _ in range(k_buckets)]
        b_sum = np.zeros(n_total)
        b_cnt = np.zeros(n_total)
        r_sum = np.zeros(n_total)
        r_cnt = np.zeros(n_total)
        blue_flash_ticks: list[list[int]] = [[] for _ in range(k_buckets)]
        red_flash_ticks: list[list[int]] = [[] for _ in range(k_buckets)]

        blue_fire_inv = [0] * k_buckets
        blue_fire_cd = [0] * k_buckets
        blue_util_inv = [0] * k_buckets
        blue_util_cmd = [0] * k_buckets
        blue_fire_cmd = [0] * k_buckets
        red_fire_inv = [0] * k_buckets
        red_fire_cd = [0] * k_buckets
        red_util_inv = [0] * k_buckets
        red_util_cmd = [0] * k_buckets
        red_fire_cmd = [0] * k_buckets
        learner_cmd_move_cnt = [0] * k_buckets
        learner_snag_4t_cnt = [0] * k_buckets
        blue_he_util_throws_b = [0] * k_buckets
        blue_he_spawn_dumps_b = [0] * k_buckets
        red_he_util_throws_b = [0] * k_buckets
        red_he_spawn_dumps_b = [0] * k_buckets
        free_defuse_opp_e = np.zeros((n_total,), dtype=bool)
        red_free_defuse_opps_b = [0] * k_buckets
        red_free_defuse_convs_b = [0] * k_buckets
        learner_snag_streak = np.zeros((n_total, ts), dtype=np.int32)
        env_ar_all = np.arange(n_total, dtype=np.int64)[:, None]
        learner_slot_idx = (
            np.where(learner_team_arr == 0, 0, ts)[:, None] + np.arange(ts, dtype=np.int64)[None, :]
        )

        move = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_total, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
        act = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_total, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )
        learner_use_reload = bool(
            getattr(getattr(learner_pol, "agent", None), "use_reload_head", False)
            and getattr(getattr(learner_pol, "agent", None), "reload_head", None) is not None
        )
        any_reload_active = bool(
            learner_use_reload
            or any(
                getattr(getattr(op[0], "agent", None), "use_reload_head", False)
                and getattr(getattr(op[0], "agent", None), "reload_head", None) is not None
                for op in neural_opps
            )
        )
        reload_all: np.ndarray | None = (
            np.zeros((n_total, MAX_AGENTS), dtype=np.uint8) if any_reload_active else None
        )
        blue_rs = [RealismStats(episodes=n_ep) for _ in range(k_buckets)] if collect_realism else []
        red_rs = [RealismStats(episodes=n_ep) for _ in range(k_buckets)] if collect_realism else []
        blue_as: list[AimStats | None] = (
            [AimStats(episodes=n_ep) if int(buckets[b][0]) == 0 else None for b in range(k_buckets)]
            if collect_aim
            else []
        )
        red_as: list[AimStats | None] = (
            [AimStats(episodes=n_ep) if int(buckets[b][0]) == 1 else None for b in range(k_buckets)]
            if collect_aim
            else []
        )
        blue_cs = [PostureCampingStats(episodes=n_ep) for _ in range(k_buckets)] if collect_camping else []
        red_cs = [PostureCampingStats(episodes=n_ep) for _ in range(k_buckets)] if collect_camping else []
        cum_spin = np.zeros((n_total, n_act), dtype=np.float64) if collect_realism else None
        move_state = _MoveDisciplineState(n_total, n_act) if collect_realism else None
        tiles_cache: list[np.ndarray | None] = [None] * n_total
        auto_posture_runner = _BatchAutoPosture(env, n_total, n_act) if auto_posture else None
        aim_tracker = (
            _AimTracker(
                env,
                n_total,
                ts,
                specs,
                bucket_slices,
                blue_as,
                red_as,
                learner_team_arr=learner_team_arr,
            )
            if collect_aim
            else None
        )
        camping_tracker = (
            _CampingTracker(
                env,
                n_total,
                ts,
                specs,
                bucket_slices,
                blue_cs,
                red_cs,
            )
            if collect_camping
            else None
        )

        blue_bucket_envs = learner_team_arr == 0
        red_bucket_envs = ~blue_bucket_envs
        mask_tk_buf = np.empty_like(obs.tokens) if mask_learner_allies else None
        mask_tm_buf = np.empty_like(obs.token_mask) if mask_learner_allies else None

        unk_fov, unk_live_swept = _env_unknown_map_params(env) if unknown_map else (100.0, True)
        loop_ticks = round_loop_ticks(specs)
        for t in range(loop_ticks):
            if t % spread_stride == 0:
                pos = obs.self_obs[:, :n_act, 0:2] * 64.0
                alive = obs.self_obs[:, :n_act, 8] > 0.5
                bs, bv = compute_team_spatial_spread(pos[:, :ts], alive[:, :ts])
                rs, rv = compute_team_spatial_spread(pos[:, ts:n_act], alive[:, ts:n_act])
                live = ~done
                b_sum += np.where(bv & live, bs, 0.0)
                b_cnt += (bv & live)
                r_sum += np.where(rv & live, rs, 0.0)
                r_cnt += (rv & live)

            obs_learner = (
                _mask_ally_tokens_per_env(
                    obs,
                    learner_team_arr,
                    ts,
                    out_tokens=mask_tk_buf,
                    out_token_mask=mask_tm_buf,
                )
                if mask_learner_allies
                else obs
            )
            if unknown_map:
                obs_learner = ablate_unknown_map_obs(
                    obs_learner, fov_deg=unk_fov, live_swept_nav=unk_live_swept
                )
            elif ablate_nav_bfs:
                obs_learner = ablate_nav_bfs_obs(obs_learner)
            n_done = int(done.sum())
            # Compact to active envs only when deterministic (preserves paired CRN RNG alignment
            # for stochastic ablations) and not shuffling radio or compiling fixed-shape graphs.
            active_idx = (
                np.flatnonzero(~done)
                if (
                    deterministic
                    and radio_mode != "shuffled"
                    and not learner_pol.compile_model
                    # The jam draws one random row per env; compacting would shift that stream by
                    # when other episodes end and break paired-CRN alignment across checkpoints.
                    and float(sensor_jam_p) == 0.0
                    and n_done > 0
                )
                else None
            )
            rm_bat = env.compute_reload_mask() if reload_all is not None else None
            rm_kw_l = {"reload_mask": rm_bat} if (rm_bat is not None and learner_use_reload) else {}
            pending_learner = learner_pol.act_batch_async(
                obs_learner,
                team=learner_team_arr,
                team_size=ts,
                env_indices=active_idx,
                **rm_kw_l,
                **_km_call_kwargs(
                    learner_pol,
                    env,
                    km_caches_bots,
                    team=learner_team_arr,
                    team_size=ts,
                    env_indices=active_idx,
                    known_map=(not unknown_map),
                ),
            )

            if call_all is not None:
                call_all.fill(0)
            if reload_all is not None:
                reload_all.fill(0)

            # Run CPU scripted bots concurrently while GPU computes the learner forward pass!
            for bot_obj, sl, opp_team in bots_inst:
                if bool(done[sl].all()):
                    continue
                bm, ba, bs_ = bot_obj.act_batch(_slice_batch_obs(obs, sl), team=opp_team, team_size=ts)
                bc = getattr(bot_obj, "last_callouts", None) if call_all is not None else None
                if opp_team == 0:
                    move[sl, :ts], aim[sl, :ts], act[sl, :ts] = bm, ba, bs_
                    if call_all is not None and bc is not None:
                        call_all[sl, :ts] = bc
                else:
                    move[sl, ts:n_act], aim[sl, ts:n_act], act[sl, ts:n_act] = bm, ba, bs_
                    if call_all is not None and bc is not None:
                        call_all[sl, ts:n_act] = bc

            lm, la, ls = learner_pol.finish_batch_async(pending_learner)
            lc = getattr(learner_pol, "last_callouts", None) if call_all is not None else None
            lr_b = getattr(learner_pol, "last_reloads", None) if reload_all is not None else None
            if active_idx is not None:
                act_blue = learner_team_arr[active_idx] == 0
                if bool(act_blue.any()):
                    b_rows = active_idx[act_blue]
                    move[b_rows, :ts] = lm[act_blue]
                    aim[b_rows, :ts] = la[act_blue]
                    act[b_rows, :ts] = ls[act_blue]
                    if call_all is not None and lc is not None:
                        call_all[b_rows, :ts] = lc[act_blue]
                    if reload_all is not None and lr_b is not None:
                        reload_all[b_rows, :ts] = lr_b[act_blue]
                act_red = ~act_blue
                if bool(act_red.any()):
                    r_rows = active_idx[act_red]
                    move[r_rows, ts:n_act] = lm[act_red]
                    aim[r_rows, ts:n_act] = la[act_red]
                    act[r_rows, ts:n_act] = ls[act_red]
                    if call_all is not None and lc is not None:
                        call_all[r_rows, ts:n_act] = lc[act_red]
                    if reload_all is not None and lr_b is not None:
                        reload_all[r_rows, ts:n_act] = lr_b[act_red]
            else:
                if bool(blue_bucket_envs.any()):
                    move[blue_bucket_envs, :ts] = lm[blue_bucket_envs]
                    aim[blue_bucket_envs, :ts] = la[blue_bucket_envs]
                    act[blue_bucket_envs, :ts] = ls[blue_bucket_envs]
                    if call_all is not None and lc is not None:
                        call_all[blue_bucket_envs, :ts] = lc[blue_bucket_envs]
                    if reload_all is not None and lr_b is not None:
                        reload_all[blue_bucket_envs, :ts] = lr_b[blue_bucket_envs]
                if bool(red_bucket_envs.any()):
                    move[red_bucket_envs, ts:n_act] = lm[red_bucket_envs]
                    aim[red_bucket_envs, ts:n_act] = la[red_bucket_envs]
                    act[red_bucket_envs, ts:n_act] = ls[red_bucket_envs]
                    if call_all is not None and lc is not None:
                        call_all[red_bucket_envs, ts:n_act] = lc[red_bucket_envs]
                    if reload_all is not None and lr_b is not None:
                        reload_all[red_bucket_envs, ts:n_act] = lr_b[red_bucket_envs]

            for opp_pol, opp_env_idx, opp_team_arr, n_t0 in neural_opps:
                if bool(done[opp_env_idx].all()):
                    continue
                opp_km_kw = _km_call_kwargs(
                    opp_pol, env, km_caches_bots, team=opp_team_arr, team_size=ts, env_indices=opp_env_idx
                )
                if "env_dims" in opp_km_kw:
                    # Pass unsliced env_dims so act_batch_async indexes by opp_env_idx exactly once.
                    ed_full = getattr(env, "env_dims", None)
                    if ed_full is not None:
                        opp_km_kw["env_dims"] = ed_full
                opp_use_reload = bool(
                    getattr(getattr(opp_pol, "agent", None), "use_reload_head", False)
                    and getattr(getattr(opp_pol, "agent", None), "reload_head", None) is not None
                )
                rm_kw_o = {"reload_mask": rm_bat} if (rm_bat is not None and opp_use_reload) else {}
                pending_opp = opp_pol.act_batch_async(
                    obs,
                    team=opp_team_arr,
                    team_size=ts,
                    env_indices=opp_env_idx,
                    **rm_kw_o,
                    **opp_km_kw,
                )
                om, oa, os_ = opp_pol.finish_batch_async(pending_opp)
                oc = getattr(opp_pol, "last_callouts", None) if call_all is not None else None
                or_b = getattr(opp_pol, "last_reloads", None) if reload_all is not None else None
                if n_t0 > 0:
                    idx0 = opp_env_idx[:n_t0]
                    move[idx0, :ts] = om[:n_t0]
                    aim[idx0, :ts] = oa[:n_t0]
                    act[idx0, :ts] = os_[:n_t0]
                    if call_all is not None and oc is not None:
                        call_all[idx0, :ts] = oc[:n_t0]
                    if reload_all is not None and or_b is not None:
                        reload_all[idx0, :ts] = or_b[:n_t0]
                if n_t0 < opp_env_idx.size:
                    idx1 = opp_env_idx[n_t0:]
                    move[idx1, ts:n_act] = om[n_t0:]
                    aim[idx1, ts:n_act] = oa[n_t0:]
                    act[idx1, ts:n_act] = os_[n_t0:]
                    if call_all is not None and oc is not None:
                        call_all[idx1, ts:n_act] = oc[n_t0:]
                    if reload_all is not None and or_b is not None:
                        reload_all[idx1, ts:n_act] = or_b[n_t0:]

            live_e = ~done
            alive_b = (obs.self_obs[:, :ts, 8] > 0.5) & live_e[:, None]
            alive_r = (obs.self_obs[:, ts:n_act, 8] > 0.5) & live_e[:, None]
            no_delay = (obs.global_state[:, 119] < 0.1) & live_e
            sm_full: np.ndarray | None = None
            if bool(no_delay.any()):
                sm_full = np.ones((n_total, n_act, NUM_STANCE_ACTS), dtype=bool)
                sm_full[no_delay] = compute_stance_mask(
                    torch.from_numpy(obs.self_obs[no_delay, :n_act]),
                    num_stance_acts=NUM_STANCE_ACTS,
                ).numpy()

            for b_idx, sl in enumerate(bucket_slices):
                ab = alive_b[sl]
                ar = alive_r[sl]
                act_b = act[sl, :ts]
                act_r = act[sl, ts:n_act]
                blue_fire_cmd[b_idx] += int(((act_b == 2) & ab).sum())
                red_fire_cmd[b_idx] += int(((act_r == 2) & ar).sum())
                if sm_full is not None:
                    nd_sl = no_delay[sl]
                    if bool(nd_sl.any()):
                        nd_b = ab & nd_sl[:, None]
                        nd_r = ar & nd_sl[:, None]
                        f_inv_b = nd_b & (~sm_full[sl, :ts, 2])
                        f_inv_r = nd_r & (~sm_full[sl, ts:n_act, 2])
                        blue_fire_inv[b_idx] += int(f_inv_b.sum())
                        blue_fire_cd[b_idx] += int(((act_b == 2) & f_inv_b).sum())
                        red_fire_inv[b_idx] += int(f_inv_r.sum())
                        red_fire_cd[b_idx] += int(((act_r == 2) & f_inv_r).sum())
                        u_b = nd_b & (obs.self_obs[sl, :ts, 13] < 0.25)
                        u_r = nd_r & (obs.self_obs[sl, ts:n_act, 13] < 0.25)
                        blue_util_inv[b_idx] += int(u_b.sum())
                        blue_util_cmd[b_idx] += int(((act_b == 3) & u_b).sum())
                        red_util_inv[b_idx] += int(u_r.sum())
                        red_util_cmd[b_idx] += int(((act_r == 3) & u_r).sum())

            pre_so_l = obs.self_obs[env_ar_all, learner_slot_idx]
            pre_x_l = pre_so_l[..., 0].astype(np.float64) * float(OBS_POS_SCALE)
            pre_y_l = pre_so_l[..., 1].astype(np.float64) * float(OBS_POS_SCALE)
            pre_alive_l = (pre_so_l[..., 8] > 0.5) & live_e[:, None]
            pre_vault_l = pre_so_l[..., 37] > 0.5
            cmd_move_l = move[env_ar_all, learner_slot_idx]
            if auto_posture_runner is not None:
                auto_posture_runner.apply(move, live_e)
            pre_posture: np.ndarray | None = (
                env.get_agent_posture()[:, :n_act].copy()
                if ((collect_realism or collect_aim or collect_camping) and hasattr(env, "get_agent_posture"))
                else None
            )
            if collect_realism:
                pre_tag = (
                    env.get_agent_tag_ticks()[:, :n_act] if hasattr(env, "get_agent_tag_ticks") else None
                )
                pre_so = obs.self_obs[:, :n_act].copy()
                pre_gs = obs.global_state.copy()
                pre_has_vis_en = (
                    ((obs.token_mask[:, :n_act] > 0) & (obs.tokens[:, :n_act, :, 1] > 0.5)).any(axis=-1)
                    if (t <= 25 or move_state is not None)
                    else None
                )
                pre_live_e = live_e.copy()
            elif any_he_active and bool((act[:, :n_act] == 3).any()):
                so_pre = obs.self_obs[:, :n_act]
                pre_al_all = (so_pre[..., 8] > 0.5) & live_e[:, None]
                he_v = (
                    pre_al_all
                    & (act[:, :n_act] == 3)
                    & (so_pre[..., 13] >= 0.25)
                    & (so_pre[..., 15] <= 0.15 + 1e-4)
                    & (so_pre[..., 46] < -0.5)
                )
                if bool(he_v.any()):
                    has_ve = (
                        ((obs.token_mask[:, :n_act] > 0) & (obs.tokens[:, :n_act, :, 1] > 0.5)).any(axis=-1)
                        if t <= 25
                        else None
                    )
                    he_sd = (he_v & (~has_ve)) if has_ve is not None else None
                    for b_idx, sl in enumerate(bucket_slices):
                        blue_he_util_throws_b[b_idx] += int(he_v[sl, :ts].sum())
                        red_he_util_throws_b[b_idx] += int(he_v[sl, ts:n_act].sum())
                        if he_sd is not None:
                            blue_he_spawn_dumps_b[b_idx] += int(he_sd[sl, :ts].sum())
                            red_he_spawn_dumps_b[b_idx] += int(he_sd[sl, ts:n_act].sum())
            if aim_tracker is not None:
                aim_tracker.before_step(obs, live_e, pre_posture, tiles_cache, act_all=act[:, :n_act])
            if camping_tracker is not None and pre_posture is not None:
                camping_tracker.before_step(live_e, pre_posture, tiles_cache)
            free_defuse_opp_e |= live_e & free_defuse_opportunity_mask(obs.global_state)
            if call_all is not None or reload_all is not None:
                step_kw: dict[str, Any] = {"auto_reset": False}
                if call_all is not None:
                    step_kw["callouts"] = call_all
                if reload_all is not None:
                    step_kw["reloads"] = reload_all
                obs, _, d = env.step(move, aim, act, **step_kw)
            else:
                obs, _, d = env.step(move, aim, act, auto_reset=False)
            post_so_l = obs.self_obs[env_ar_all, learner_slot_idx]
            post_x_l = post_so_l[..., 0].astype(np.float64) * float(OBS_POS_SCALE)
            post_y_l = post_so_l[..., 1].astype(np.float64) * float(OBS_POS_SCALE)
            post_alive_l = (post_so_l[..., 8] > 0.5) & live_e[:, None]
            post_vault_l = post_so_l[..., 37] > 0.5
            both_alive_l = pre_alive_l & post_alive_l
            disp_l = np.hypot(post_x_l - pre_x_l, post_y_l - pre_y_l)
            active_move_l = both_alive_l & ((cmd_move_l & 0x7F) != 0) & (~pre_vault_l) & (~post_vault_l)
            snag_raw_l = active_move_l & (disp_l < 0.05)
            learner_snag_streak = np.where(snag_raw_l, learner_snag_streak + 1, 0)
            snag_4t_l = learner_snag_streak >= 4
            for b_idx, sl in enumerate(bucket_slices):
                learner_cmd_move_cnt[b_idx] += int(active_move_l[sl].sum())
                learner_snag_4t_cnt[b_idx] += int(snag_4t_l[sl].sum())
            events, ev_counts = env.get_events()
            if camping_tracker is not None:
                camping_tracker.after_step(live_e, events, ev_counts, tiles_cache)
            for e in np.flatnonzero((ev_counts > 0) & (~done)):
                e_i = int(e)
                b_idx = e_i // n_ep
                for ev in events[e_i, : int(ev_counts[e_i])]:
                    kind = int(ev["kind"])
                    if kind == EV_FLASH_THROWN:
                        if int(ev["team"]) == 0:
                            blue_flash_ticks[b_idx].append(int(ev["tick"]))
                        else:
                            red_flash_ticks[b_idx].append(int(ev["tick"]))
                    elif kind == EV_DOOR_BREACH:
                        tiles_cache[e_i] = None
            if aim_tracker is not None:
                aim_tracker.after_step(live_e, events, ev_counts, tiles_cache)
            if collect_realism and cum_spin is not None:
                _update_realism_step_vectorized(
                    t=t,
                    ts=ts,
                    n_act=n_act,
                    pre_so=pre_so,
                    post_so=obs.self_obs[:, :n_act],
                    pre_gs=pre_gs,
                    post_gs=obs.global_state,
                    post_tm=obs.token_mask[:, :n_act],
                    post_tok=obs.tokens[:, :n_act],
                    pre_has_vis_en=pre_has_vis_en,
                    act_all=act[:, :n_act],
                    pre_live_e=pre_live_e,
                    cum_spin=cum_spin,
                    blue_stats=blue_rs,
                    red_stats=red_rs,
                    bucket_slices=bucket_slices,
                    specs=specs,
                    env=env,
                    tiles_cache=tiles_cache,
                    pre_posture=pre_posture,
                    move_state=move_state,
                    pre_tag=pre_tag,
                )

            ticks += ~done
            newly = (d.astype(bool)) & ~done
            for e in np.flatnonzero(newly):
                e_i = int(e)
                b_idx = e_i // n_ep
                st = env.get_stats(e_i)
                winners[e_i] = int(st.winner)
                defused[e_i] = bool(int(getattr(st, "defused", 0)) or int(getattr(st, "win_reason", 0)) == 4)
                if bool(free_defuse_opp_e[e_i]):
                    red_free_defuse_opps_b[b_idx] += 1
                    if bool(defused[e_i]):
                        red_free_defuse_convs_b[b_idx] += 1
                accs[b_idx].add_episode(
                    st,
                    blue_spatial_spread=float(b_sum[e_i] / b_cnt[e_i]) if b_cnt[e_i] else None,
                    red_spatial_spread=float(r_sum[e_i] / r_cnt[e_i]) if r_cnt[e_i] else None,
                    episode_ticks=int(ticks[e_i]),
                )
                if collect_realism:
                    _accum_realism_episode_stats(blue_rs[b_idx], red_rs[b_idx], st, int(ticks[e_i]))
            if aim_tracker is not None and bool(newly.any()):
                aim_tracker.flush_episodes(np.flatnonzero(newly))
            if camping_tracker is not None and bool(newly.any()):
                camping_tracker.flush_episodes(np.flatnonzero(newly))
            done |= newly
            if done.all():
                break
        if aim_tracker is not None:
            aim_tracker.flush_episodes(np.arange(n_total))
        if camping_tracker is not None:
            camping_tracker.flush_episodes(np.arange(n_total))

        results: list[MatchResult] = []
        for b_idx, sl in enumerate(bucket_slices):
            is_blue_learner = int(buckets[b_idx][0]) == 0
            results.append(
                MatchResult(
                    winners=winners[sl].copy(),
                    acc=accs[b_idx],
                    ticks=ticks[sl].copy(),
                    blue_flash_ticks=blue_flash_ticks[b_idx],
                    red_flash_ticks=red_flash_ticks[b_idx],
                    blue_fire_invalid_ticks=blue_fire_inv[b_idx],
                    blue_fire_on_cd_cmds=blue_fire_cd[b_idx],
                    blue_util_no_chg_ticks=blue_util_inv[b_idx],
                    blue_util_no_chg_cmds=blue_util_cmd[b_idx],
                    blue_fire_cmds=blue_fire_cmd[b_idx],
                    blue_cmd_move_ticks=learner_cmd_move_cnt[b_idx] if is_blue_learner else 0,
                    blue_snag_4t_ticks=learner_snag_4t_cnt[b_idx] if is_blue_learner else 0,
                    red_fire_invalid_ticks=red_fire_inv[b_idx],
                    red_fire_on_cd_cmds=red_fire_cd[b_idx],
                    red_util_no_chg_ticks=red_util_inv[b_idx],
                    red_util_no_chg_cmds=red_util_cmd[b_idx],
                    red_fire_cmds=red_fire_cmd[b_idx],
                    red_cmd_move_ticks=0 if is_blue_learner else learner_cmd_move_cnt[b_idx],
                    red_snag_4t_ticks=0 if is_blue_learner else learner_snag_4t_cnt[b_idx],
                    blue_realism=blue_rs[b_idx] if collect_realism else None,
                    red_realism=red_rs[b_idx] if collect_realism else None,
                    blue_aim=blue_as[b_idx] if collect_aim else None,
                    red_aim=red_as[b_idx] if collect_aim else None,
                    blue_camping=blue_cs[b_idx] if collect_camping else None,
                    red_camping=red_cs[b_idx] if collect_camping else None,
                    blue_he_util_throws=blue_rs[b_idx].he_util_throws if collect_realism else blue_he_util_throws_b[b_idx],
                    blue_he_spawn_dumps=blue_rs[b_idx].he_spawn_dumps if collect_realism else blue_he_spawn_dumps_b[b_idx],
                    red_he_util_throws=red_rs[b_idx].he_util_throws if collect_realism else red_he_util_throws_b[b_idx],
                    red_he_spawn_dumps=red_rs[b_idx].he_spawn_dumps if collect_realism else red_he_spawn_dumps_b[b_idx],
                    map_ids=map_ids[sl].copy(),
                    defused=defused[sl].copy(),
                    red_free_defuse_opps=int(red_free_defuse_opps_b[b_idx]),
                    red_free_defuse_convs=int(red_free_defuse_convs_b[b_idx]),
                    loop_ticks=int(loop_ticks),
                    completed=done[sl].copy(),
                )
            )
        return results
    finally:
        if "auto_posture_runner" in locals() and auto_posture_runner is not None:
            auto_posture_runner.close()
        if "camping_tracker" in locals() and camping_tracker is not None:
            camping_tracker.close()
        if "aim_tracker" in locals() and aim_tracker is not None:
            aim_tracker.close()
        env.close()


def _learner_side_metrics(res: MatchResult, team: int) -> dict[str, Any]:
    """Per-seat metrics: strictly learner-side stats plus clearly labeled match-total mechanics."""
    m = res.acc.compute()
    side = "blue" if team == 0 else "red"
    ticks = res.blue_flash_ticks if team == 0 else res.red_flash_ticks
    n_ep = max(1, len(res.winners))
    if team == 0:
        f_inv, f_cd = res.blue_fire_invalid_ticks, res.blue_fire_on_cd_cmds
        u_inv, u_cmd = res.blue_util_no_chg_ticks, res.blue_util_no_chg_cmds
        f_cmds = res.blue_fire_cmds
        cm_ticks, sn_ticks = res.blue_cmd_move_ticks, res.blue_snag_4t_ticks
        he_ut, he_sd = res.blue_he_util_throws, res.blue_he_spawn_dumps
    else:
        f_inv, f_cd = res.red_fire_invalid_ticks, res.red_fire_on_cd_cmds
        u_inv, u_cmd = res.red_util_no_chg_ticks, res.red_util_no_chg_cmds
        f_cmds = res.red_fire_cmds
        cm_ticks, sn_ticks = res.red_cmd_move_ticks, res.red_snag_4t_ticks
        he_ut, he_sd = res.red_he_util_throws, res.red_he_spawn_dumps
    return {
        # Strictly learner-side metrics (isolated to `team`):
        "win_rate": res.win_rate(team),
        "snag_4t_rate": float(sn_ticks / max(cm_ticks, 1)),
        "flashes_per_round": getattr(m, f"flashes_{side}_per_round"),
        "enemies_blinded_per_round": getattr(m, f"enemies_blinded_by_{side}_per_round"),
        "friendly_blinds_per_round": getattr(m, f"friendly_blinds_{side}_per_round"),
        "friendly_blind_ratio": getattr(m, f"friendly_blind_ratio_{side}"),
        "p50_flash_tick": float(np.median(ticks)) if ticks else None,
        "flash_tick_count": int(len(ticks)),
        "spatial_spread": m.blue_spatial_spread if team == 0 else m.red_spatial_spread,
        "kills_per_round": m.kills_blue_per_round if team == 0 else m.kills_red_per_round,
        "deaths_per_round": m.kills_red_per_round if team == 0 else m.kills_blue_per_round,
        "he_thrown_per_round": getattr(m, f"he_thrown_{side}_per_round"),
        "he_enemy_dmg_per_throw": getattr(m, f"he_enemy_dmg_{side}_per_throw"),
        "he_kills_per_round": getattr(m, f"he_kills_{side}_per_round"),
        "firearm_kill_share": getattr(m, f"firearm_kill_share_{side}"),
        "he_spawn_dump_frac": float(he_sd / he_ut) if he_ut > 0 else 0.0,
        "he_self_dmg_per_round": m.he_self_dmg_per_round,
        "he_self_kills_per_round": m.he_self_kills_per_round,
        "he_ff_dmg_per_round": m.he_ff_dmg_per_round,
        "he_doors_breached_per_round": m.he_doors_breached_per_round,
        "p_fire_on_cd": float(f_cd / f_inv) if f_inv > 0 else 0.0,
        "p_util_no_charge": float(u_cmd / u_inv) if u_inv > 0 else 0.0,
        "learner_fire_cmds_per_round": float(f_cmds / n_ep),
        # Seat-specific objective metrics (Classic 5v5: engine-blue / displayed Red-T arms/detonates; engine-red / displayed Blue-CT defuses):
        "arm_rate": m.arm_rate,
        "detonate_rate": m.detonate_rate,
        "defuse_rate": m.defuse_rate,
        "n_armed_rounds": int(res.acc.armed_rounds),
        "defuse_given_plant": (
            float(res.acc.defused_rounds / res.acc.armed_rounds) if res.acc.armed_rounds > 0 else 0.0
        ),
        "detonate_given_plant": (
            float(res.acc.detonated_rounds / res.acc.armed_rounds) if res.acc.armed_rounds > 0 else 0.0
        ),
        "free_defuse_opps": int(res.red_free_defuse_opps),
        "free_defuse_convs": int(res.red_free_defuse_convs),
        "free_defuse_conv_rate": (
            float(res.red_free_defuse_convs / res.red_free_defuse_opps)
            if res.red_free_defuse_opps > 0
            else 0.0
        ),
        # Match-total (both teams combined in C TSEpisodeStats):
        "match_shots_per_round": float(m.shots_per_round),
        "match_flank_hit_ratio": m.flank_hit_ratio,
        "match_crossfire_assist_rate": m.crossfire_assist_rate,
        "match_suppression_assists_per_round": m.suppression_assists_per_round,
        "match_cover_blocks_per_round": m.cover_blocks_per_round,
        "match_shield_blocks_per_round": m.shield_blocks_per_round,
        "match_doors_breached_per_round": m.doors_breached_per_round,
        "match_helmet_dinks_per_round": m.helmet_dinks_per_round,
        "match_hp_healed_per_round": m.hp_healed_per_round,
        "match_weapons_scavenged_per_round": m.weapons_scavenged_per_round,
        "mean_episode_ticks": m.mean_episode_ticks,
    }


def _accum_he_stats(
    he_blue: RealismStats,
    he_red: RealismStats,
    r_blue: MatchResult,
    r_red: MatchResult,
) -> None:
    """Accumulate learner-side HE grenade & kill telemetry from one side-swapped pair."""
    ab = r_blue.acc
    ar = r_red.acc
    he_blue.episodes += ab.num_episodes
    he_blue.he_util_throws += int(r_blue.blue_he_util_throws)
    he_blue.he_spawn_dumps += int(r_blue.blue_he_spawn_dumps)
    he_blue.he_thrown += float(ab.he_thrown_blue)
    he_blue.he_enemy_dmg += float(ab.he_enemy_dmg_blue)
    he_blue.he_kills += float(ab.he_kills_blue)
    he_blue.total_kills += float(ab.kills_blue)
    he_blue.he_self_dmg += float(ab.he_self_dmg)
    he_blue.he_self_kills += float(ab.he_self_kills)
    he_blue.he_ff_dmg += float(ab.he_ff_dmg)
    he_blue.he_doors_breached += float(ab.he_doors_breached)
    he_red.episodes += ar.num_episodes
    he_red.he_util_throws += int(r_red.red_he_util_throws)
    he_red.he_spawn_dumps += int(r_red.red_he_spawn_dumps)
    he_red.he_thrown += float(ar.he_thrown_red)
    he_red.he_enemy_dmg += float(ar.he_enemy_dmg_red)
    he_red.he_kills += float(ar.he_kills_red)
    he_red.total_kills += float(ar.kills_red)
    he_red.he_self_dmg += float(ar.he_self_dmg)
    he_red.he_self_kills += float(ar.he_self_kills)
    he_red.he_ff_dmg += float(ar.he_ff_dmg)
    he_red.he_doors_breached += float(ar.he_doors_breached)


def _compute_per_map_summary(
    match_pairs: Sequence[tuple[str, MatchResult, MatchResult]],
) -> dict[str, dict[str, Any]] | None:
    """Aggregate per-map win/defuse rates when >1 distinct map appears across matchups."""
    unique_mids: set[int] = set()
    for _lbl, r_blue, r_red in match_pairs:
        if r_blue.map_ids is not None:
            unique_mids.update(int(x) for x in np.unique(r_blue.map_ids))
        if r_red.map_ids is not None:
            unique_mids.update(int(x) for x in np.unique(r_red.map_ids))
    if len(unique_mids) <= 1:
        return None
    per_map: dict[str, dict[str, Any]] = {}
    for mid in sorted(unique_mids):
        b_wins = 0
        b_eps = 0
        r_wins = 0
        r_eps = 0
        r_defs = 0
        for _lbl, r_blue, r_red in match_pairs:
            if r_blue.map_ids is not None:
                mb = r_blue.map_ids == mid
                b_eps += int(mb.sum())
                b_wins += int(((r_blue.winners == 0) & mb).sum())
            if r_red.map_ids is not None:
                mr = r_red.map_ids == mid
                r_eps += int(mr.sum())
                r_wins += int(((r_red.winners == 1) & mr).sum())
                if r_red.defused is not None:
                    r_defs += int((r_red.defused & mr).sum())
        tot_eps = b_eps + r_eps
        mname = str(MAP_CATALOG[mid]["id"]) if mid in MAP_CATALOG else f"map{mid}"
        per_map[f"m{mid}_{mname}"] = {
            "map_id": int(mid),
            "map_name": mname,
            "episodes": int(tot_eps),
            "win_rate": float((b_wins + r_wins) / tot_eps) if tot_eps > 0 else 0.0,
            "blue_win_rate": float(b_wins / b_eps) if b_eps > 0 else 0.0,
            "red_win_rate": float(r_wins / r_eps) if r_eps > 0 else 0.0,
            "red_defuse_rate": float(r_defs / r_eps) if r_eps > 0 else 0.0,
        }
    return per_map


def eval_vs_bots(
    learner: Any,
    device: torch.device,
    seed: int,
    n_episodes: int,
    preset_id: int = 0,
    bots: tuple[str, ...] = BOT_NAMES,
    mask_learner_allies: bool = False,
    ablate_nav_bfs: bool = False,
    unknown_map: bool = False,
    radio_mode: str = "normal",
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    collect_realism: bool = False,
    collect_aim: bool = False,
    collect_he: bool = False,
    max_ticks: int = 2000,
    compile_agent: bool = False,
    batched: bool = True,
    deterministic: bool = False,
    sensor_jam_p: float = 0.0,
    auto_posture: bool = False,
    collect_camping: bool = False,
    seed_scheme: str = "legacy",
    track_id: str | None = None,
    epoch: int | None = None,
    ep_start: int = 0,
    skip_aux_diagnostics: bool = False,
) -> dict[str, Any]:
    """Side-swapped win rates + learner-side telemetry vs each scripted bot.

    ``sensor_jam_p > 0`` jams the learner's structured sensors (CT-4 Sensor-Jammed Probe, see
    ``SquadPolicyWrapper``); the scripted bots keep perfect sensors.
    """
    _assert_no_human_cont_aim(rule_flags_or)
    if skip_aux_diagnostics:
        collect_aim = False
        collect_he = False
        collect_camping = False
    if seed_scheme not in ("legacy", "pair_hash_v1"):
        raise ValueError(f"unsupported seed_scheme {seed_scheme!r} (expected 'legacy' or 'pair_hash_v1')")
    if seed_scheme == "pair_hash_v1" and not batched:
        raise ValueError("seed_scheme='pair_hash_v1' requires batched=True")
    if seed_scheme == "pair_hash_v1" and not isinstance(learner, TactiSwarmAgent):
        raise ValueError("seed_scheme='pair_hash_v1' requires a TactiSwarmAgent learner")
    out: dict[str, Any] = {}
    all_ticks: list[int] = []
    tot_f_inv = 0
    tot_f_cd = 0
    tot_u_inv = 0
    tot_u_cmd = 0
    tot_cmd_move = 0
    tot_snag_4t = 0
    realism_blue = RealismStats() if collect_realism else None
    realism_red = RealismStats() if collect_realism else None
    aim_blue = AimStats() if collect_aim else None
    aim_red = AimStats() if collect_aim else None
    camp_learner_blue = PostureCampingStats() if collect_camping else None
    camp_learner_red = PostureCampingStats() if collect_camping else None
    camp_opp_blue = PostureCampingStats() if collect_camping else None
    camp_opp_red = PostureCampingStats() if collect_camping else None
    base_preset_rf = int(PRESET_RULE_FLAGS.get(int(preset_id), int(DEFAULT_RULE_FLAGS)))
    he_active = bool(
        collect_he
        and (((base_preset_rf | int(rule_flags_or)) & ~int(rule_flags_clear)) & int(RULE_HE_GRENADES))
    )
    he_blue = RealismStats() if he_active else None
    he_red = RealismStats() if he_active else None

    match_pairs: list[tuple[str, MatchResult, MatchResult]] = []
    if batched and isinstance(learner, TactiSwarmAgent) and len(bots) > 0:
        buckets: list[tuple[int, str, int, int]] = []
        for b_i, bot in enumerate(bots):
            s_blue = seed * 100 + 10 * b_i + 1
            buckets.append((0, bot, preset_id, s_blue))
        for b_i, bot in enumerate(bots):
            s_red = seed * 100 + 10 * b_i + 2
            buckets.append((1, bot, preset_id, s_red))
        res_all = play_batched_matchups(
            learner,
            device,
            buckets,
            n_episodes,
            mask_learner_allies=mask_learner_allies,
            ablate_nav_bfs=ablate_nav_bfs,
            unknown_map=unknown_map,
            radio_mode=radio_mode,
            radio_perm_seed=seed * 100 + 1,
            max_ticks=max_ticks,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            collect_realism=collect_realism,
            collect_aim=collect_aim,
            deterministic=deterministic,
            compile_agent=compile_agent,
            batch_seed=seed * 100 + 1,
            sensor_jam_p=sensor_jam_p,
            auto_posture=auto_posture,
            collect_camping=collect_camping,
            seed_scheme=seed_scheme,
            track_id=track_id,
            epoch=(int(seed) if epoch is None else int(epoch)),
            ep_start=int(ep_start),
            skip_aux_diagnostics=bool(skip_aux_diagnostics),
        )
        n_b = len(bots)
        for b_i, bot in enumerate(bots):
            match_pairs.append((bot, res_all[b_i], res_all[n_b + b_i]))
    else:
        preset_vr = _preset_vision_range(preset_id)
        for b_i, bot in enumerate(bots):
            s_blue = seed * 100 + 10 * b_i + 1
            s_red = seed * 100 + 10 * b_i + 2
            r_blue = play_matchup(
                make_policy(
                    learner,
                    device,
                    s_blue,
                    radio_mode=radio_mode,
                    temperature=temperature,
                    deterministic=deterministic,
                    compile_agent=compile_agent,
                    sensor_jam_p=sensor_jam_p,
                    vision_range=preset_vr,
                ),
                make_bot(bot, seed=s_blue, vision_range=preset_vr),
                n_episodes,
                preset_id,
                s_blue,
                mask_team=0 if mask_learner_allies else None,
                ablate_nav_bfs_team=0 if (ablate_nav_bfs and isinstance(learner, TactiSwarmAgent)) else None,
                unknown_map_team=0 if (unknown_map and isinstance(learner, TactiSwarmAgent)) else None,
                max_ticks=max_ticks,
                map_pool=map_pool,
                map_id=map_id,
                rule_flags_or=rule_flags_or,
                rule_flags_clear=rule_flags_clear,
                collect_realism=collect_realism,
                collect_aim=collect_aim,
                auto_posture=auto_posture,
                collect_camping=collect_camping,
            )
            r_red = play_matchup(
                make_bot(bot, seed=s_red, vision_range=preset_vr),
                make_policy(
                    learner,
                    device,
                    s_red,
                    radio_mode=radio_mode,
                    temperature=temperature,
                    deterministic=deterministic,
                    compile_agent=compile_agent,
                    sensor_jam_p=sensor_jam_p,
                    vision_range=preset_vr,
                ),
                n_episodes,
                preset_id,
                s_red,
                mask_team=1 if mask_learner_allies else None,
                ablate_nav_bfs_team=1 if (ablate_nav_bfs and isinstance(learner, TactiSwarmAgent)) else None,
                unknown_map_team=1 if (unknown_map and isinstance(learner, TactiSwarmAgent)) else None,
                max_ticks=max_ticks,
                map_pool=map_pool,
                map_id=map_id,
                rule_flags_or=rule_flags_or,
                rule_flags_clear=rule_flags_clear,
                collect_realism=collect_realism,
                collect_aim=collect_aim,
                auto_posture=auto_posture,
                collect_camping=collect_camping,
            )
            match_pairs.append((bot, r_blue, r_red))

    for bot, r_blue, r_red in match_pairs:
        if collect_realism and realism_blue is not None and realism_red is not None:
            if r_blue.blue_realism is not None:
                realism_blue = realism_blue.merge(r_blue.blue_realism)
            if r_red.red_realism is not None:
                realism_red = realism_red.merge(r_red.red_realism)
        if he_active and he_blue is not None and he_red is not None:
            _accum_he_stats(he_blue, he_red, r_blue, r_red)
        if collect_aim and aim_blue is not None and aim_red is not None:
            if r_blue.blue_aim is not None:
                aim_blue = aim_blue.merge(r_blue.blue_aim)
            if r_red.red_aim is not None:
                aim_red = aim_red.merge(r_red.red_aim)
        if (
            collect_camping
            and camp_learner_blue is not None
            and camp_learner_red is not None
            and camp_opp_blue is not None
            and camp_opp_red is not None
        ):
            if r_blue.blue_camping is not None:
                camp_learner_blue = camp_learner_blue.merge(r_blue.blue_camping)
            if r_red.red_camping is not None:
                camp_learner_red = camp_learner_red.merge(r_red.red_camping)
            if r_blue.red_camping is not None:
                camp_opp_red = camp_opp_red.merge(r_blue.red_camping)
            if r_red.blue_camping is not None:
                camp_opp_blue = camp_opp_blue.merge(r_red.blue_camping)
        blue_m = _learner_side_metrics(r_blue, 0)
        red_m = _learner_side_metrics(r_red, 1)
        bot_ticks = r_blue.blue_flash_ticks + r_red.red_flash_ticks
        all_ticks.extend(bot_ticks)
        bot_f_inv = r_blue.blue_fire_invalid_ticks + r_red.red_fire_invalid_ticks
        bot_f_cd = r_blue.blue_fire_on_cd_cmds + r_red.red_fire_on_cd_cmds
        bot_u_inv = r_blue.blue_util_no_chg_ticks + r_red.red_util_no_chg_ticks
        bot_u_cmd = r_blue.blue_util_no_chg_cmds + r_red.red_util_no_chg_cmds
        bot_cmd_move = r_blue.blue_cmd_move_ticks + r_red.red_cmd_move_ticks
        bot_snag_4t = r_blue.blue_snag_4t_ticks + r_red.red_snag_4t_ticks
        tot_f_inv += bot_f_inv
        tot_f_cd += bot_f_cd
        tot_u_inv += bot_u_inv
        tot_u_cmd += bot_u_cmd
        tot_cmd_move += bot_cmd_move
        tot_snag_4t += bot_snag_4t
        wins = float(np.sum(r_blue.winners == 0) + np.sum(r_red.winners == 1))
        lo, hi = wilson_interval(wins, 2 * n_episodes)
        paired_wins = np.concatenate([(r_blue.winners == 0), (r_red.winners == 1)]).astype(np.int8).tolist()
        out[bot] = {
            "win_rate": 0.5 * (blue_m["win_rate"] + red_m["win_rate"]),
            "win_rate_ci95": [lo, hi],
            "snag_4t_rate": float(bot_snag_4t / max(bot_cmd_move, 1)),
            "p50_flash_tick": float(np.median(bot_ticks)) if bot_ticks else None,
            "p_fire_on_cd": float(bot_f_cd / bot_f_inv) if bot_f_inv > 0 else 0.0,
            "p_util_no_charge": float(bot_u_cmd / bot_u_inv) if bot_u_inv > 0 else 0.0,
            "match_shots_per_round": 0.5 * (blue_m["match_shots_per_round"] + red_m["match_shots_per_round"]),
            "learner_fire_cmds_per_round": 0.5 * (blue_m["learner_fire_cmds_per_round"] + red_m["learner_fire_cmds_per_round"]),
            "as_blue": blue_m,
            "as_red": red_m,
            "_paired_wins": paired_wins,
        }
        if save_paired_wins:
            out[bot]["paired_wins"] = [int(x) for x in paired_wins]
    out["mean_win_rate"] = float(np.mean([out[b]["win_rate"] for b in bots]))
    out["snag_4t_rate"] = float(tot_snag_4t / max(tot_cmd_move, 1))
    out["p50_flash_tick"] = float(np.median(all_ticks)) if all_ticks else None
    out["p_fire_on_cd"] = float(tot_f_cd / tot_f_inv) if tot_f_inv > 0 else 0.0
    out["p_util_no_charge"] = float(tot_u_cmd / tot_u_inv) if tot_u_inv > 0 else 0.0
    out["match_shots_per_round"] = float(np.mean([out[b]["match_shots_per_round"] for b in bots]))
    out["learner_fire_cmds_per_round"] = float(np.mean([out[b]["learner_fire_cmds_per_round"] for b in bots]))
    per_map = _compute_per_map_summary(match_pairs)
    if per_map is not None:
        out["per_map"] = per_map
    if collect_realism and realism_blue is not None and realism_red is not None:
        pooled = realism_blue.merge(realism_red)
        out["_realism"] = {
            **pooled.summarize(),
            "as_blue": realism_blue.summarize(),
            "as_red": realism_red.summarize(),
        }
    if collect_aim and aim_blue is not None and aim_red is not None:
        pooled_aim = aim_blue.merge(aim_red)
        out["_aim"] = {
            **pooled_aim.summarize(),
            "as_blue": aim_blue.summarize(),
            "as_red": aim_red.summarize(),
        }
    if he_active and he_blue is not None and he_red is not None:
        pooled_he = he_blue.merge(he_red)
        out["_he"] = {
            **pooled_he.summarize_he(),
            "as_blue": he_blue.summarize_he(),
            "as_red": he_red.summarize_he(),
        }
    if (
        collect_camping
        and camp_learner_blue is not None
        and camp_learner_red is not None
        and camp_opp_blue is not None
        and camp_opp_red is not None
    ):
        pooled_l = camp_learner_blue.merge(camp_learner_red)
        pooled_o = camp_opp_blue.merge(camp_opp_red)
        all_ticks_arr = np.concatenate([np.concatenate([rb.ticks, rr.ticks]) for _, rb, rr in match_pairs])
        all_winners_arr = np.concatenate([np.concatenate([rb.winners, rr.winners]) for _, rb, rr in match_pairs])
        out["_camping"] = {
            "learner": pooled_l.summarize(),
            "opponent": pooled_o.summarize(),
            "learner_red_t_attack": camp_learner_blue.summarize(),
            "learner_blue_ct_defend": camp_learner_red.summarize(),
            "opponent_blue_ct_defend": camp_opp_red.summarize(),
            "opponent_red_t_attack": camp_opp_blue.summarize(),
            "mean_round_ticks": float(np.mean(all_ticks_arr)) if all_ticks_arr.size > 0 else 0.0,
            "draw_rate": float(np.mean((all_winners_arr < 0) | (all_winners_arr > 1))) if all_winners_arr.size > 0 else 0.0,
        }
    return out


def _build_h2h_spectator_summary(
    blue_m: dict[str, Any],
    red_m: dict[str, Any],
    r_blue: MatchResult,
    r_red: MatchResult,
) -> dict[str, float]:
    """Build spectator-aligned summary (C-core Blue = Red T-Attack; C-core Red = Blue CT-Defend)."""
    tot_he_thrown = float(r_blue.acc.he_thrown_blue) + float(r_red.acc.he_thrown_red)
    tot_he_dmg = float(r_blue.acc.he_enemy_dmg_blue) + float(r_red.acc.he_enemy_dmg_red)
    return {
        "red_t_attack_wr": float(blue_m["win_rate"]),
        "blue_ct_defend_wr": float(red_m["win_rate"]),
        "plant_rate": float(blue_m["arm_rate"]),
        "detonate_rate": float(blue_m["detonate_rate"]),
        "defuse_rate": float(red_m["defuse_rate"]),
        "defuse_given_plant": float(red_m["defuse_given_plant"]),
        "free_defuse_conv_rate": float(red_m["free_defuse_conv_rate"]),
        "flashes_per_round": 0.5 * (float(blue_m["flashes_per_round"]) + float(red_m["flashes_per_round"])),
        "enemies_blinded_per_round": 0.5 * (
            float(blue_m["enemies_blinded_per_round"]) + float(red_m["enemies_blinded_per_round"])
        ),
        "friendly_blinds_per_round": 0.5 * (
            float(blue_m["friendly_blinds_per_round"]) + float(red_m["friendly_blinds_per_round"])
        ),
        "he_thrown_per_round": 0.5 * (float(blue_m["he_thrown_per_round"]) + float(red_m["he_thrown_per_round"])),
        "he_enemy_dmg_per_throw": float(tot_he_dmg / tot_he_thrown) if tot_he_thrown > 0.0 else 0.0,
        "he_kills_per_round": 0.5 * (float(blue_m["he_kills_per_round"]) + float(red_m["he_kills_per_round"])),
    }


def eval_vs_checkpoints(
    learner: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int,
    opponent_ckpts: Sequence[str | Path],
    *,
    learner_ckpt: str | Path | None = None,
    learner_step: int | None = None,
    preset_id: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    collect_aim: bool = False,
    collect_he: bool = False,
    max_ticks: int = 2000,
    compile_agent: bool = False,
    deterministic: bool = False,
    auto_posture: bool = False,
    collect_camping: bool = False,
    seed_scheme: str = "legacy",
    track_id: str | None = None,
    epoch: int | None = None,
    ep_start: int = 0,
    skip_aux_diagnostics: bool = False,
) -> dict[str, Any]:
    """Batched GPU side-swapped AI-vs-AI head-to-head evaluation against checkpoint(s)."""
    _assert_no_human_cont_aim(rule_flags_or, context="eval_vs_checkpoints")
    if skip_aux_diagnostics:
        collect_aim = False
        collect_he = False
        collect_camping = False
    base_preset_rf = int(PRESET_RULE_FLAGS.get(int(preset_id), int(DEFAULT_RULE_FLAGS)))
    resolved_rf_h2h = (base_preset_rf | int(rule_flags_or)) & ~int(rule_flags_clear)
    _assert_no_km2_voice_only(learner, resolved_rf_h2h, context="eval_vs_checkpoints learner")
    if not isinstance(learner, TactiSwarmAgent):
        raise TypeError(f"eval_vs_checkpoints requires TactiSwarmAgent learner, got {type(learner).__name__}")
    opp_paths = [Path(p) for p in opponent_ckpts]
    if not opp_paths:
        raise ValueError("eval_vs_checkpoints requires at least one opponent checkpoint path")

    labels = _disambiguate_opponent_labels(opp_paths)
    learner_resolved = Path(learner_ckpt).resolve() if learner_ckpt is not None else None
    loaded_cache: dict[Path, tuple[TactiSwarmAgent, int]] = {}
    opp_records: list[dict[str, Any]] = []
    for opp_path, lbl in zip(opp_paths, labels):
        opp_res = opp_path.resolve()
        is_self_play = learner_resolved is not None and opp_res == learner_resolved
        if is_self_play:
            opp_agent = learner
            opp_step = int(learner_step) if learner_step is not None else 0
        elif opp_res in loaded_cache:
            opp_agent, opp_step = loaded_cache[opp_res]
        else:
            ckpt_opp = load_checkpoint(opp_path, device=device, load_critic=False)
            opp_agent = ckpt_opp["agent"]
            _assert_no_km2_voice_only(opp_agent, resolved_rf_h2h, context=f"eval_vs_checkpoints opponent {lbl}")
            opp_step = int(ckpt_opp.get("step", 0))
            loaded_cache[opp_res] = (opp_agent, opp_step)
        opp_records.append(
            {
                "label": lbl,
                "path": str(opp_path),
                "agent": opp_agent,
                "step": opp_step,
                "is_self_play": is_self_play,
            }
        )

    buckets: list[tuple[int, TactiSwarmAgent, int, int]] = []
    for o_i, rec in enumerate(opp_records):
        s_blue = seed * 100 + 10 * o_i + 1
        buckets.append((0, rec["agent"], preset_id, s_blue))
    for o_i, rec in enumerate(opp_records):
        s_red = seed * 100 + 10 * o_i + 2
        buckets.append((1, rec["agent"], preset_id, s_red))

    prev_learner_dyn_move = getattr(learner, "env_dynamic_movement", None)
    prev_learner_realism = getattr(learner, "env_realism_rules", None)
    saved_opp_flags: list[tuple[TactiSwarmAgent, Any, Any]] = [
        (
            opp_ag,
            getattr(opp_ag, "env_dynamic_movement", None),
            getattr(opp_ag, "env_realism_rules", None),
        )
        for opp_ag, _ in loaded_cache.values()
    ]
    eff_dyn_move = bool(resolved_rf_h2h & int(RULE_DYNAMIC_MOVEMENT))
    eff_realism = bool(resolved_rf_h2h & int(RULE_TACTICAL_REALISM))
    learner.env_dynamic_movement = eff_dyn_move
    learner.env_realism_rules = eff_realism
    for opp_ag, _, _ in saved_opp_flags:
        opp_ag.env_dynamic_movement = eff_dyn_move
        opp_ag.env_realism_rules = eff_realism
    try:
        res_all = play_batched_matchups(
            learner,
            device,
            buckets,
            n_episodes,
            max_ticks=max_ticks,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            collect_aim=collect_aim,
            deterministic=deterministic,
            compile_agent=compile_agent,
            batch_seed=seed * 100 + 1,
            auto_posture=auto_posture,
            collect_camping=collect_camping,
            seed_scheme=seed_scheme,
            track_id=track_id,
            epoch=(int(seed) if epoch is None else int(epoch)),
            ep_start=int(ep_start),
            skip_aux_diagnostics=bool(skip_aux_diagnostics),
        )
    finally:
        for opp_ag, prev_dyn, prev_real in saved_opp_flags:
            opp_ag.env_dynamic_movement = prev_dyn
            opp_ag.env_realism_rules = prev_real
        learner.env_dynamic_movement = prev_learner_dyn_move
        learner.env_realism_rules = prev_learner_realism

    n_opp = len(opp_records)
    he_active = bool(
        collect_he
        and (((base_preset_rf | int(rule_flags_or)) & ~int(rule_flags_clear)) & int(RULE_HE_GRENADES))
    )
    aim_blue = AimStats() if collect_aim else None
    aim_red = AimStats() if collect_aim else None
    camp_learner_blue = PostureCampingStats() if collect_camping else None
    camp_learner_red = PostureCampingStats() if collect_camping else None
    camp_opp_blue = PostureCampingStats() if collect_camping else None
    camp_opp_red = PostureCampingStats() if collect_camping else None
    he_blue = RealismStats() if he_active else None
    he_red = RealismStats() if he_active else None

    opponents_out: dict[str, dict[str, Any]] = {}
    match_pairs: list[tuple[str, MatchResult, MatchResult]] = []
    tot_all_he_thrown = 0.0
    tot_all_he_dmg = 0.0

    for o_i, rec in enumerate(opp_records):
        lbl = rec["label"]
        r_blue = res_all[o_i]
        r_red = res_all[n_opp + o_i]
        match_pairs.append((lbl, r_blue, r_red))
        if collect_aim and aim_blue is not None and aim_red is not None:
            if r_blue.blue_aim is not None:
                aim_blue = aim_blue.merge(r_blue.blue_aim)
            if r_red.red_aim is not None:
                aim_red = aim_red.merge(r_red.red_aim)
        if (
            collect_camping
            and camp_learner_blue is not None
            and camp_learner_red is not None
            and camp_opp_blue is not None
            and camp_opp_red is not None
        ):
            if r_blue.blue_camping is not None:
                camp_learner_blue = camp_learner_blue.merge(r_blue.blue_camping)
            if r_red.red_camping is not None:
                camp_learner_red = camp_learner_red.merge(r_red.red_camping)
            if r_blue.red_camping is not None:
                camp_opp_red = camp_opp_red.merge(r_blue.red_camping)
            if r_red.blue_camping is not None:
                camp_opp_blue = camp_opp_blue.merge(r_red.blue_camping)
        if he_active and he_blue is not None and he_red is not None:
            _accum_he_stats(he_blue, he_red, r_blue, r_red)
        tot_all_he_thrown += float(r_blue.acc.he_thrown_blue) + float(r_red.acc.he_thrown_red)
        tot_all_he_dmg += float(r_blue.acc.he_enemy_dmg_blue) + float(r_red.acc.he_enemy_dmg_red)

        blue_m = _learner_side_metrics(r_blue, 0)
        red_m = _learner_side_metrics(r_red, 1)
        blue_outcomes, blue_per_map = _classify_match_outcomes(r_blue, int(r_blue.loop_ticks))
        red_outcomes, red_per_map = _classify_match_outcomes(r_red, int(r_red.loop_ticks))
        blue_m["outcomes"] = blue_outcomes
        blue_m["per_map"] = blue_per_map
        red_m["outcomes"] = red_outcomes
        red_m["per_map"] = red_per_map
        # Pooled outcomes from learner perspective (team 0 in r_blue, team 1 in r_red).
        pooled_wins = blue_outcomes["wins_attacker"] + red_outcomes["wins_defender"]
        pooled_losses = blue_outcomes["wins_defender"] + red_outcomes["wins_attacker"]
        pooled_ties = blue_outcomes["ties_mutual_wipe"] + red_outcomes["ties_mutual_wipe"]
        pooled_trunc = blue_outcomes["truncated"] + red_outcomes["truncated"]
        pooled_dl = blue_outcomes["double_loss"] + red_outcomes["double_loss"]
        pooled_outcomes = {
            "wins": pooled_wins,
            "losses": pooled_losses,
            "ties_mutual_wipe": pooled_ties,
            "truncated": pooled_trunc,
            "double_loss": pooled_dl,
            "decisive": pooled_wins + pooled_losses + pooled_ties,
        }
        opp_per_map: dict[str, dict[str, int]] = {}
        for mk in sorted(set(blue_per_map) | set(red_per_map)):
            bm = blue_per_map.get(mk, {"wa": 0, "wd": 0, "ties": 0, "trunc": 0, "dl": 0})
            rm = red_per_map.get(mk, {"wa": 0, "wd": 0, "ties": 0, "trunc": 0, "dl": 0})
            opp_per_map[mk] = {
                "wins": bm["wa"] + rm["wd"],
                "losses": bm["wd"] + rm["wa"],
                "ties_mutual_wipe": bm["ties"] + rm["ties"],
                "truncated": bm["trunc"] + rm["trunc"],
                "double_loss": bm["dl"] + rm["dl"],
            }
        wr = 0.5 * (float(blue_m["win_rate"]) + float(red_m["win_rate"]))
        wins = float(np.sum(r_blue.winners == 0) + np.sum(r_red.winners == 1))
        lo, hi = wilson_interval(wins, 2 * n_episodes)
        opp_ticks = r_blue.blue_flash_ticks + r_red.red_flash_ticks
        opp_f_inv = r_blue.blue_fire_invalid_ticks + r_red.red_fire_invalid_ticks
        opp_f_cd = r_blue.blue_fire_on_cd_cmds + r_red.red_fire_on_cd_cmds
        opp_u_inv = r_blue.blue_util_no_chg_ticks + r_red.red_util_no_chg_ticks
        opp_u_cmd = r_blue.blue_util_no_chg_cmds + r_red.red_util_no_chg_cmds
        opp_cmd_move = r_blue.blue_cmd_move_ticks + r_red.red_cmd_move_ticks
        opp_snag_4t = r_blue.blue_snag_4t_ticks + r_red.red_snag_4t_ticks

        entry: dict[str, Any] = {
            "checkpoint": rec["path"],
            "train_step": int(rec["step"]),
            "is_self_play": bool(rec["is_self_play"]),
            "win_rate": wr,
            "win_rate_ci95": [lo, hi],
            "elo_delta": _elo_delta_from_wr(wr),
            "outcomes": pooled_outcomes,
            "per_map": opp_per_map,
            "snag_4t_rate": float(opp_snag_4t / max(opp_cmd_move, 1)),
            "p50_flash_tick": float(np.median(opp_ticks)) if opp_ticks else None,
            "p_fire_on_cd": float(opp_f_cd / opp_f_inv) if opp_f_inv > 0 else 0.0,
            "p_util_no_charge": float(opp_u_cmd / opp_u_inv) if opp_u_inv > 0 else 0.0,
            "match_shots_per_round": 0.5 * (blue_m["match_shots_per_round"] + red_m["match_shots_per_round"]),
            "learner_fire_cmds_per_round": 0.5 * (
                blue_m["learner_fire_cmds_per_round"] + red_m["learner_fire_cmds_per_round"]
            ),
            "as_blue": blue_m,
            "as_red": red_m,
            "spectator": _build_h2h_spectator_summary(blue_m, red_m, r_blue, r_red),
        }
        if save_paired_wins:
            entry["paired_wins"] = [
                int(x) for x in np.concatenate([(r_blue.winners == 0), (r_red.winners == 1)]).astype(np.int8)
            ]
            entry["paired_outcomes"] = [
                int(x) for x in np.concatenate([r_blue.winners, r_red.winners]).astype(np.int8)
            ]
        opponents_out[lbl] = entry

    opp_vals = list(opponents_out.values())
    spec_keys = (
        "red_t_attack_wr",
        "blue_ct_defend_wr",
        "plant_rate",
        "detonate_rate",
        "defuse_rate",
        "flashes_per_round",
        "enemies_blinded_per_round",
        "friendly_blinds_per_round",
        "he_thrown_per_round",
        "he_kills_per_round",
    )
    pooled_spectator = {k: float(np.mean([o["spectator"][k] for o in opp_vals])) for k in spec_keys}
    tot_red_armed = sum(int(o["as_red"].get("n_armed_rounds", 0)) for o in opp_vals)
    tot_red_defused = sum(
        float(o["as_red"].get("defuse_given_plant", 0.0)) * int(o["as_red"].get("n_armed_rounds", 0))
        for o in opp_vals
    )
    tot_fd_opps = sum(int(o["as_red"].get("free_defuse_opps", 0)) for o in opp_vals)
    tot_fd_convs = sum(int(o["as_red"].get("free_defuse_convs", 0)) for o in opp_vals)
    pooled_spectator["defuse_given_plant"] = (
        float(tot_red_defused / tot_red_armed) if tot_red_armed > 0 else 0.0
    )
    pooled_spectator["free_defuse_opps"] = int(tot_fd_opps)
    pooled_spectator["free_defuse_convs"] = int(tot_fd_convs)
    pooled_spectator["free_defuse_conv_rate"] = (
        float(tot_fd_convs / tot_fd_opps) if tot_fd_opps > 0 else 0.0
    )
    pooled_spectator["he_enemy_dmg_per_throw"] = (
        float(tot_all_he_dmg / tot_all_he_thrown) if tot_all_he_thrown > 0.0 else 0.0
    )

    out: dict[str, Any] = {
        "opponents": opponents_out,
        "episodes_per_seat": int(n_episodes),
        "mean_win_rate": float(np.mean([o["win_rate"] for o in opp_vals])),
        "mean_elo_delta": float(np.mean([o["elo_delta"] for o in opp_vals])),
        "spectator": pooled_spectator,
    }
    per_map = _compute_per_map_summary(match_pairs)
    if per_map is not None:
        out["per_map"] = per_map
    if collect_aim and aim_blue is not None and aim_red is not None:
        pooled_aim = aim_blue.merge(aim_red)
        out["aim"] = {
            **pooled_aim.summarize(),
            "as_blue": aim_blue.summarize(),
            "as_red": aim_red.summarize(),
        }
    if he_active and he_blue is not None and he_red is not None:
        pooled_he = he_blue.merge(he_red)
        out["he"] = {
            **pooled_he.summarize_he(),
            "as_blue": he_blue.summarize_he(),
            "as_red": he_red.summarize_he(),
        }
    if (
        collect_camping
        and camp_learner_blue is not None
        and camp_learner_red is not None
        and camp_opp_blue is not None
        and camp_opp_red is not None
    ):
        pooled_l = camp_learner_blue.merge(camp_learner_red)
        pooled_o = camp_opp_blue.merge(camp_opp_red)
        all_ticks_arr = np.concatenate([np.concatenate([rb.ticks, rr.ticks]) for _, rb, rr in match_pairs])
        all_winners_arr = np.concatenate([np.concatenate([rb.winners, rr.winners]) for _, rb, rr in match_pairs])
        out["camping"] = {
            "learner": pooled_l.summarize(),
            "opponent": pooled_o.summarize(),
            "learner_red_t_attack": camp_learner_blue.summarize(),
            "learner_blue_ct_defend": camp_learner_red.summarize(),
            "opponent_blue_ct_defend": camp_opp_red.summarize(),
            "opponent_red_t_attack": camp_opp_blue.summarize(),
            "mean_round_ticks": float(np.mean(all_ticks_arr)) if all_ticks_arr.size > 0 else 0.0,
            "draw_rate": float(np.mean((all_winners_arr < 0) | (all_winners_arr > 1))) if all_winners_arr.size > 0 else 0.0,
        }
    return out


def eval_prone_camping_probe(
    learner: Any,
    device: torch.device,
    seed: int,
    n_episodes: int = 32,
    *,
    bots: tuple[str, ...] = ("tactical",),
    map_ids: tuple[int, ...] = (0, 9),
    preset_id: int = 0,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    max_ticks: int = 2000,
    compile_agent: bool = False,
    deterministic: bool = False,
    opponent_ckpts: Sequence[str | Path] = (),
    learner_ckpt: str | Path | None = None,
    learner_step: int | None = None,
) -> dict[str, Any]:
    """Issue #269 Item 2: Diagnostic prone-camping telemetry on Outpost (map 0) & Killhouse (map 9).

    Runs paired baseline (``auto_posture=False``) vs live-viewer instinct (``auto_posture=True``)
    rollouts on each map, measuring prone tick occupancy, behind-cover vertical-LOS occlusion,
    prone-hidden gun kills (with counterfactual cause breakdown), camping bouts, and spectator-
    aligned Red-T Attack / Blue-CT Defend balance. Optionally includes paired H2H vs checkpoints.

    Diagnostic only: emits no pass/fail verdict against camping. Defensive camping is valid if it
    wins; these counters exist to surface unintended game-mechanic exploits if mechanics need tuning.
    """
    _assert_no_human_cont_aim(rule_flags_or, context="eval_prone_camping_probe")
    per_map: dict[str, Any] = {}

    for mid in map_ids:
        m_info = MAP_CATALOG.get(int(mid))
        m_name = str(m_info["name"]) if isinstance(m_info, dict) and "name" in m_info else f"map_{int(mid)}"
        m_key = f"map_{int(mid)}_{m_name.lower().replace(' ', '_')}"

        arms: dict[str, Any] = {}
        pw_by_arm: dict[str, np.ndarray] = {}
        for arm_name, use_ap in (("baseline", False), ("auto_posture", True)):
            vb = eval_vs_bots(
                learner,
                device,
                seed,
                n_episodes,
                preset_id=preset_id,
                bots=bots,
                map_id=int(mid),
                rule_flags_or=rule_flags_or,
                rule_flags_clear=rule_flags_clear,
                temperature=temperature,
                max_ticks=max_ticks,
                compile_agent=compile_agent,
                deterministic=deterministic,
                auto_posture=use_ap,
                collect_camping=True,
            )
            camp = vb.pop("_camping", {})
            pw_parts: list[np.ndarray] = []
            for b in bots:
                pw = vb[b].pop("_paired_wins", None)
                if pw is not None:
                    pw_parts.append(np.asarray(pw, dtype=np.float64))
            pw_by_arm[arm_name] = np.concatenate(pw_parts) if pw_parts else np.zeros(0, dtype=np.float64)
            red_t_wr = float(np.mean([vb[b]["as_blue"]["win_rate"] for b in bots]))
            blue_ct_wr = float(np.mean([vb[b]["as_red"]["win_rate"] for b in bots]))
            plant_r = float(np.mean([vb[b]["as_blue"]["arm_rate"] for b in bots]))
            defuse_r = float(np.mean([vb[b]["as_red"]["defuse_rate"] for b in bots]))
            arms[arm_name] = {
                "mean_win_rate": float(vb["mean_win_rate"]),
                "spectator": {
                    "red_t_attack_wr": red_t_wr,
                    "blue_ct_defend_wr": blue_ct_wr,
                    "plant_rate": plant_r,
                    "defuse_rate": defuse_r,
                },
                "mean_round_ticks": float(camp.get("mean_round_ticks", 0.0)),
                "draw_rate": float(camp.get("draw_rate", 0.0)),
                "learner": camp.get("learner", {}),
                "opponent": camp.get("opponent", {}),
                "learner_red_t_attack": camp.get("learner_red_t_attack", {}),
                "learner_blue_ct_defend": camp.get("learner_blue_ct_defend", {}),
            }

        pw_base = pw_by_arm["baseline"]
        pw_ap = pw_by_arm["auto_posture"]
        if pw_base.size > 0 and pw_base.size == pw_ap.size:
            diffs = pw_ap - pw_base
            delta_pp = float(np.mean(diffs) * 100.0)
            se_pp = float(np.std(diffs, ddof=1) / math.sqrt(diffs.size) * 100.0) if diffs.size > 1 else 0.0
        else:
            delta_pp = (arms["auto_posture"]["mean_win_rate"] - arms["baseline"]["mean_win_rate"]) * 100.0
            se_pp = 0.0

        base_t = arms["baseline"]["mean_round_ticks"]
        ap_t = arms["auto_posture"]["mean_round_ticks"]

        entry: dict[str, Any] = {
            "map_id": int(mid),
            "map_name": m_name,
            "baseline": arms["baseline"],
            "auto_posture": arms["auto_posture"],
            "wr_delta_pp": delta_pp,
            "wr_delta_se_pp": se_pp,
            "round_ticks_delta": float(ap_t - base_t),
        }

        if opponent_ckpts and isinstance(learner, TactiSwarmAgent):
            h2h_arms: dict[str, Any] = {}
            for arm_name, use_ap in (("baseline", False), ("auto_posture", True)):
                h2h_res = eval_vs_checkpoints(
                    learner,
                    device,
                    seed,
                    n_episodes,
                    opponent_ckpts,
                    learner_ckpt=learner_ckpt,
                    learner_step=learner_step,
                    preset_id=preset_id,
                    map_id=int(mid),
                    rule_flags_or=rule_flags_or,
                    rule_flags_clear=rule_flags_clear,
                    temperature=temperature,
                    max_ticks=max_ticks,
                    compile_agent=compile_agent,
                    deterministic=deterministic,
                    auto_posture=use_ap,
                    collect_camping=True,
                )
                h_camp = h2h_res.get("camping", {})
                h2h_arms[arm_name] = {
                    "mean_win_rate": float(h2h_res["mean_win_rate"]),
                    "mean_elo_delta": float(h2h_res["mean_elo_delta"]),
                    "spectator": h2h_res["spectator"],
                    "mean_round_ticks": float(h_camp.get("mean_round_ticks", 0.0)),
                    "draw_rate": float(h_camp.get("draw_rate", 0.0)),
                    "learner": h_camp.get("learner", {}),
                    "opponent": h_camp.get("opponent", {}),
                }
            entry["h2h"] = {
                "baseline": h2h_arms["baseline"],
                "auto_posture": h2h_arms["auto_posture"],
                "wr_delta_pp": (
                    h2h_arms["auto_posture"]["mean_win_rate"] - h2h_arms["baseline"]["mean_win_rate"]
                ) * 100.0,
                "round_ticks_delta": (
                    h2h_arms["auto_posture"]["mean_round_ticks"] - h2h_arms["baseline"]["mean_round_ticks"]
                ),
            }

        per_map[m_key] = entry

    return {
        "episodes_per_seat": int(n_episodes),
        "bots": list(bots),
        "map_ids": [int(m) for m in map_ids],
        "per_map": per_map,
    }


def teammate_mask_ablation(
    learner: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int,
    *,
    precomputed_full: dict[str, Any] | None = None,
    precomputed_masked: dict[str, Any] | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    bots: tuple[str, ...] = BOT_NAMES,
    max_ticks: int = 2000,
    compile_agent: bool = False,
) -> dict[str, Any]:
    """Paired ablation: identical maps & sampling seeds, learner's ally tokens hidden."""
    _assert_no_human_cont_aim(rule_flags_or, context="teammate_mask_ablation")
    full = (
        precomputed_full
        if precomputed_full is not None
        else eval_vs_bots(
            learner,
            device,
            seed,
            n_episodes,
            bots=bots,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    )
    masked = (
        precomputed_masked
        if precomputed_masked is not None
        else eval_vs_bots(
            learner,
            device,
            seed,
            n_episodes,
            bots=bots,
            mask_learner_allies=True,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    )
    res: dict[str, Any] = {}
    all_full, all_mask = [], []
    for b in bots:
        f = np.asarray(full[b]["_paired_wins"])
        m = np.asarray(masked[b]["_paired_wins"])
        all_full.append(f)
        all_mask.append(m)
        diff = f.astype(np.float64) - m.astype(np.float64)
        res[b] = {
            "full_win_rate": float(f.mean()),
            "masked_win_rate": float(m.mean()),
            "lift_pp": float(diff.mean() * 100.0),
            "lift_se_pp": float(diff.std(ddof=1) / math.sqrt(len(diff)) * 100.0) if len(diff) > 1 else 0.0,
            "full_friendly_blinds_per_round": 0.5
            * (full[b]["as_blue"]["friendly_blinds_per_round"] + full[b]["as_red"]["friendly_blinds_per_round"]),
            "masked_friendly_blinds_per_round": 0.5
            * (masked[b]["as_blue"]["friendly_blinds_per_round"] + masked[b]["as_red"]["friendly_blinds_per_round"]),
        }
        if save_paired_wins:
            res[b]["paired_wins"] = {
                "full": [int(x) for x in f],
                "masked": [int(x) for x in m],
            }
    f_all = np.concatenate(all_full).astype(np.float64)
    m_all = np.concatenate(all_mask).astype(np.float64)
    d_all = f_all - m_all
    res["pooled"] = {
        "n_paired_episodes": int(len(d_all)),
        "full_win_rate": float(f_all.mean()),
        "masked_win_rate": float(m_all.mean()),
        "lift_pp": float(d_all.mean() * 100.0),
        "lift_se_pp": float(d_all.std(ddof=1) / math.sqrt(len(d_all)) * 100.0) if len(d_all) > 1 else 0.0,
    }
    if save_paired_wins:
        res["pooled"]["paired_wins"] = {
            "full": [int(x) for x in f_all],
            "masked": [int(x) for x in m_all],
        }
    return res


def radio_ally_masked_ablation(
    learner: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int,
    *,
    precomputed_full: dict[str, Any] | None = None,
    precomputed_masked_on: dict[str, Any] | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    bots: tuple[str, ...] = BOT_NAMES,
    max_ticks: int = 2000,
    compile_agent: bool = False,
) -> dict[str, Any]:
    """Paired CRN ally-masked VQ-Radio ablation: ``radio_on`` vs ``radio_blackout`` vs ``radio_shuffled``.

    Measures whether VQ-Radio provides genuine functional tactical lift when ``TS_TOK_ALLY``
    is hidden (``radio_rescue_pp = masked_on - masked_blackout >= +5pp`` RFC gate) and verifies
    that lift comes from message content rather than a constant alive bias
    (``content_rescue_pp = masked_on - masked_shuffled > 0``).
    """
    _assert_no_human_cont_aim(rule_flags_or, context="radio_ally_masked_ablation")
    if not learner.use_vq_radio or learner.vq_radio is None:
        return {"enabled": False}

    masked_on = (
        precomputed_masked_on
        if precomputed_masked_on is not None
        else eval_vs_bots(
            learner,
            device,
            seed,
            n_episodes,
            bots=bots,
            mask_learner_allies=True,
            radio_mode="normal",
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    )
    masked_bo = eval_vs_bots(
        learner,
        device,
        seed,
        n_episodes,
        bots=bots,
        mask_learner_allies=True,
        radio_mode="blackout",
        map_pool=map_pool,
        map_id=map_id,
        rule_flags_or=rule_flags_or,
        rule_flags_clear=rule_flags_clear,
        temperature=temperature,
        max_ticks=max_ticks,
        compile_agent=compile_agent,
    )
    masked_sh = eval_vs_bots(
        learner,
        device,
        seed,
        n_episodes,
        bots=bots,
        mask_learner_allies=True,
        radio_mode="shuffled",
        map_pool=map_pool,
        map_id=map_id,
        rule_flags_or=rule_flags_or,
        rule_flags_clear=rule_flags_clear,
        temperature=temperature,
        max_ticks=max_ticks,
        compile_agent=compile_agent,
    )

    res: dict[str, Any] = {"enabled": True}
    all_on, all_bo, all_sh, all_full = [], [], [], []
    for b in bots:
        w_on = np.asarray(masked_on[b]["_paired_wins"], dtype=np.float64)
        w_bo = np.asarray(masked_bo[b]["_paired_wins"], dtype=np.float64)
        w_sh = np.asarray(masked_sh[b]["_paired_wins"], dtype=np.float64)
        all_on.append(w_on)
        all_bo.append(w_bo)
        all_sh.append(w_sh)
        d_bo = w_on - w_bo
        d_sh = w_on - w_sh
        entry: dict[str, Any] = {
            "masked_radio_on_wr": float(w_on.mean()),
            "masked_radio_blackout_wr": float(w_bo.mean()),
            "masked_radio_shuffled_wr": float(w_sh.mean()),
            "radio_rescue_pp": float(d_bo.mean() * 100.0),
            "radio_rescue_se_pp": float(d_bo.std(ddof=1) / math.sqrt(len(d_bo)) * 100.0) if len(d_bo) > 1 else 0.0,
            "content_rescue_pp": float(d_sh.mean() * 100.0),
            "content_rescue_se_pp": float(d_sh.std(ddof=1) / math.sqrt(len(d_sh)) * 100.0) if len(d_sh) > 1 else 0.0,
            "bias_shortcut_pp": float((w_sh - w_bo).mean() * 100.0),
            "masked_on_fb_per_round": 0.5
            * (masked_on[b]["as_blue"]["friendly_blinds_per_round"] + masked_on[b]["as_red"]["friendly_blinds_per_round"]),
            "masked_bo_fb_per_round": 0.5
            * (masked_bo[b]["as_blue"]["friendly_blinds_per_round"] + masked_bo[b]["as_red"]["friendly_blinds_per_round"]),
        }
        if precomputed_full is not None and "_paired_wins" in precomputed_full.get(b, {}):
            w_full = np.asarray(precomputed_full[b]["_paired_wins"], dtype=np.float64)
            all_full.append(w_full)
            d_tot = w_full - w_bo
            entry["full_radio_on_wr"] = float(w_full.mean())
            entry["total_coord_lift_pp"] = float(d_tot.mean() * 100.0)
        if save_paired_wins:
            pw_entry: dict[str, list[int]] = {
                "masked_radio_on": [int(x) for x in w_on],
                "masked_radio_blackout": [int(x) for x in w_bo],
                "masked_radio_shuffled": [int(x) for x in w_sh],
            }
            if precomputed_full is not None and "_paired_wins" in precomputed_full.get(b, {}):
                pw_entry["full_radio_on"] = [int(x) for x in w_full]
            entry["paired_wins"] = pw_entry
        res[b] = entry

    on_all = np.concatenate(all_on)
    bo_all = np.concatenate(all_bo)
    sh_all = np.concatenate(all_sh)
    d_bo_all = on_all - bo_all
    d_sh_all = on_all - sh_all
    pooled: dict[str, Any] = {
        "n_paired_episodes": int(len(on_all)),
        "masked_radio_on_wr": float(on_all.mean()),
        "masked_radio_blackout_wr": float(bo_all.mean()),
        "masked_radio_shuffled_wr": float(sh_all.mean()),
        "radio_rescue_pp": float(d_bo_all.mean() * 100.0),
        "radio_rescue_se_pp": float(d_bo_all.std(ddof=1) / math.sqrt(len(d_bo_all)) * 100.0) if len(d_bo_all) > 1 else 0.0,
        "content_rescue_pp": float(d_sh_all.mean() * 100.0),
        "content_rescue_se_pp": float(d_sh_all.std(ddof=1) / math.sqrt(len(d_sh_all)) * 100.0) if len(d_sh_all) > 1 else 0.0,
        "bias_shortcut_pp": float((sh_all - bo_all).mean() * 100.0),
    }
    if all_full:
        full_all = np.concatenate(all_full)
        d_tot_all = full_all - bo_all
        pooled["full_radio_on_wr"] = float(full_all.mean())
        pooled["total_coord_lift_pp"] = float(d_tot_all.mean() * 100.0)
        pooled["total_coord_lift_se_pp"] = (
            float(d_tot_all.std(ddof=1) / math.sqrt(len(d_tot_all)) * 100.0) if len(d_tot_all) > 1 else 0.0
        )
    if save_paired_wins:
        pooled_pw: dict[str, list[int]] = {
            "masked_radio_on": [int(x) for x in on_all],
            "masked_radio_blackout": [int(x) for x in bo_all],
            "masked_radio_shuffled": [int(x) for x in sh_all],
        }
        if all_full:
            pooled_pw["full_radio_on"] = [int(x) for x in full_all]
        pooled["paired_wins"] = pooled_pw
    res["pooled"] = pooled
    return res


SENSOR_JAM_DEFAULT_P = 0.5
# Held-out "Total Blackout" Cup preset (narrow 60 deg cones, 1.6x louder footsteps), looked up by
# name so a renumbering of MUTATOR_PRESETS cannot silently point the probe at another preset.
TOTAL_BLACKOUT_PRESET_ID = next(k for k, v in MUTATOR_PRESETS.items() if v["id"] == "total_blackout")


def sensor_jammed_probe(
    learner: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int,
    *,
    drop_prob: float = SENSOR_JAM_DEFAULT_P,
    precomputed_clean: dict[str, Any] | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    bots: tuple[str, ...] = BOT_NAMES,
    max_ticks: int = 2000,
    compile_agent: bool = False,
) -> dict[str, Any]:
    """CT-4 Sensor-Jammed Probe (RFC §4 Slice CT-4 acceptance gate, opt-in ``--sections jam``).

    Plays the learner vs the scripted bots in three arms on the same seeds:

    - ``clean``: preset 0 with perfect sensors (the ``bots`` section, reused when precomputed).
    - ``jammed``: preset 0 with the learner's structured sensors jammed: each tick, each agent's
      ray stem output is dropped post-encoder with probability ``drop_prob`` and each visible-enemy
      or sound token is hidden with the same probability (RFC §3.4; ally tokens are untouched).
    - ``blackout_jammed``: the same jamming on the held-out Total Blackout preset with
      ``RULE_COMMS_BLACKOUT`` (no team radio) added.

    Audio and pixel observations stay intact, so a multimodal agent can fall back on them. The RFC
    gate compares ``sensor_jammed_wr`` (both jammed arms pooled) between a multimodal checkpoint and
    its structured-only baseline: the multimodal agent must lead by at least +8.0 pp.
    Agents without WorldCore stems cannot drop the ray stem post-encoder and are reported as
    ``{"enabled": False}`` rather than evaluated un-jammed.
    """
    _assert_no_human_cont_aim(rule_flags_or, context="sensor_jammed_probe")
    p = float(drop_prob)
    if not math.isfinite(p) or not (0.0 < p <= 1.0):
        raise ValueError(f"drop_prob must be in (0.0, 1.0], got {drop_prob}")
    if not bool(getattr(learner, "use_world_core", False)):
        return {
            "enabled": False,
            "reason": "needs a WorldCore agent (use_world_core=True) for post-encoder ray dropout",
        }

    common: dict[str, Any] = {
        "bots": bots,
        "map_pool": map_pool,
        "map_id": map_id,
        "rule_flags_clear": rule_flags_clear,
        "temperature": temperature,
        "max_ticks": max_ticks,
        "compile_agent": compile_agent,
    }
    clean = (
        precomputed_clean
        if precomputed_clean is not None
        else eval_vs_bots(learner, device, seed, n_episodes, rule_flags_or=rule_flags_or, **common)
    )
    jammed = eval_vs_bots(
        learner, device, seed, n_episodes, rule_flags_or=rule_flags_or, sensor_jam_p=p, **common
    )
    blackout = eval_vs_bots(
        learner,
        device,
        seed,
        n_episodes,
        preset_id=TOTAL_BLACKOUT_PRESET_ID,
        rule_flags_or=int(rule_flags_or) | int(RULE_COMMS_BLACKOUT),
        sensor_jam_p=p,
        **{**common, "rule_flags_clear": int(rule_flags_clear) & ~int(RULE_COMMS_BLACKOUT)},
    )

    def _se_pp(x: np.ndarray) -> float:
        return float(x.std(ddof=1) / math.sqrt(len(x)) * 100.0) if len(x) > 1 else 0.0

    res: dict[str, Any] = {
        "enabled": True,
        "drop_prob": p,
        "jammed_token_types": ["enemy_vis", "sound"],
        "blackout_preset_id": int(TOTAL_BLACKOUT_PRESET_ID),
        "blackout_rule_flags_or": int(int(rule_flags_or) | int(RULE_COMMS_BLACKOUT)),
        "has_audio_stem": bool(getattr(learner, "use_audio_stem", False)),
        "has_pixel_stem": bool(getattr(learner, "use_pixel_stem", False)),
    }
    pooled_clean, pooled_jam, pooled_bo = [], [], []
    for b in bots:
        w_c = np.asarray(clean[b]["_paired_wins"], dtype=np.float64)
        w_j = np.asarray(jammed[b]["_paired_wins"], dtype=np.float64)
        w_b = np.asarray(blackout[b]["_paired_wins"], dtype=np.float64)
        pooled_clean.append(w_c)
        pooled_jam.append(w_j)
        pooled_bo.append(w_b)
        res[b] = {
            "clean_wr": float(w_c.mean()),
            "jammed_wr": float(w_j.mean()),
            "blackout_jammed_wr": float(w_b.mean()),
            "jam_drop_pp": float((w_c - w_j).mean() * 100.0),
            "jam_drop_se_pp": _se_pp(w_c - w_j),
        }
    c_all = np.concatenate(pooled_clean)
    j_all = np.concatenate(pooled_jam)
    b_all = np.concatenate(pooled_bo)
    both = np.concatenate([j_all, b_all])
    res["pooled"] = {
        "n_paired_episodes": int(len(j_all)),
        "clean_wr": float(c_all.mean()),
        "jammed_wr": float(j_all.mean()),
        "blackout_jammed_wr": float(b_all.mean()),
        "sensor_jammed_wr": float(both.mean()),
        "sensor_jammed_se_pp": _se_pp(both),
        "jam_drop_pp": float((c_all - j_all).mean() * 100.0),
        "jam_drop_se_pp": _se_pp(c_all - j_all),
    }
    res["_paired_wins"] = {"jammed": j_all.astype(np.int8).tolist(), "blackout_jammed": b_all.astype(np.int8).tolist()}
    return res


def zero_shot_presets(
    learner: Any,
    device: torch.device,
    seed: int,
    n_episodes: int,
    bot: str = "tactical",
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    max_ticks: int = 2000,
    compile_agent: bool = False,
    batched: bool = True,
    deterministic: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if batched and isinstance(learner, TactiSwarmAgent):
        by_team_size: dict[int, list[int]] = {}
        for pid in BENCHMARK_PRESET_IDS:
            ts_p = int(preset_mutator(preset_id=pid, map_seed=1).team_size)
            by_team_size.setdefault(ts_p, []).append(pid)
        results_by_pid: dict[int, tuple[MatchResult, MatchResult]] = {}
        for ts_p, pids in by_team_size.items():
            buckets: list[tuple[int, str, int, int]] = []
            for pid in pids:
                buckets.append((0, bot, pid, seed * 1000 + 37 * pid + 1))
            for pid in pids:
                buckets.append((1, bot, pid, seed * 1000 + 37 * pid + 2))
            res_all = play_batched_matchups(
                learner,
                device,
                buckets,
                n_episodes,
                max_ticks=max_ticks,
                map_pool=map_pool,
                map_id=map_id,
                rule_flags_or=rule_flags_or,
                rule_flags_clear=rule_flags_clear,
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                batch_seed=seed * 1000 + ts_p,
            )
            n_p = len(pids)
            for idx_p, pid in enumerate(pids):
                results_by_pid[pid] = (res_all[idx_p], res_all[n_p + idx_p])
        for pid in BENCHMARK_PRESET_IDS:
            rb, rr = results_by_pid[pid]
            entry_p: dict[str, Any] = {
                "name": MUTATOR_PRESETS[pid]["name"],
                "win_rate": 0.5 * (rb.win_rate(0) + rr.win_rate(1)),
                "as_blue": rb.win_rate(0),
                "as_red": rr.win_rate(1),
            }
            if save_paired_wins:
                entry_p["paired_wins"] = [
                    int(x) for x in np.concatenate([(rb.winners == 0), (rr.winners == 1)]).astype(np.int8)
                ]
            out[MUTATOR_PRESETS[pid]["id"]] = entry_p
        return out

    for pid in BENCHMARK_PRESET_IDS:
        pid_vr = _preset_vision_range(pid)
        s_b = seed * 1000 + 37 * pid + 1
        s_r = seed * 1000 + 37 * pid + 2
        rb = play_matchup(
            make_policy(
                learner,
                device,
                s_b,
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                vision_range=pid_vr,
            ),
            make_bot(bot, seed=s_b, vision_range=pid_vr),
            n_episodes,
            pid,
            s_b,
            max_ticks=max_ticks,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
        )
        rr = play_matchup(
            make_bot(bot, seed=s_r, vision_range=pid_vr),
            make_policy(
                learner,
                device,
                s_r,
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                vision_range=pid_vr,
            ),
            n_episodes,
            pid,
            s_r,
            max_ticks=max_ticks,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
        )
        entry_p = {
            "name": MUTATOR_PRESETS[pid]["name"],
            "win_rate": 0.5 * (rb.win_rate(0) + rr.win_rate(1)),
            "as_blue": rb.win_rate(0),
            "as_red": rr.win_rate(1),
        }
        if save_paired_wins:
            entry_p["paired_wins"] = [
                int(x) for x in np.concatenate([(rb.winners == 0), (rr.winners == 1)]).astype(np.int8)
            ]
        out[MUTATOR_PRESETS[pid]["id"]] = entry_p
    return out


def _extract_agent_slam_obs(
    obs: Any,
    agent: Any,
    sl: slice,
    device: torch.device | str,
) -> torch.Tensor | None:
    if not bool(getattr(agent, "use_slam_obs", False)):
        return None
    raw = getattr(obs, "slam_obs", None)
    if raw is None:
        return None
    sub = np.array(raw[:, sl], dtype=np.float32, copy=True)
    return torch.from_numpy(sub).to(device).reshape(-1, *sub.shape[2:])


def _extract_agent_callout_mask(
    obs: Any,
    agent: Any,
    any_comms_active: bool,
    sl: slice,
    device: torch.device | str,
) -> torch.Tensor | None:
    if not (any_comms_active and bool(getattr(agent, "use_callout_head", False))):
        return None
    raw = getattr(obs, "callout_mask", None)
    if raw is None:
        return None
    return (
        torch.from_numpy(np.ascontiguousarray(np.asarray(raw)[:, sl] != 0))
        .to(device=device, dtype=torch.bool)
        .reshape(-1, int(np.asarray(raw).shape[-1]))
    )


def _normalize_social_hidden(agent: Any, h_social: torch.Tensor) -> torch.Tensor:
    """Normalize ``h_social`` using ``world_core.social_mingru`` or legacy ``social_mingru``."""
    wc = getattr(agent, "world_core", None)
    if bool(getattr(agent, "use_world_core", False)) and wc is not None:
        norm = wc.social_mingru.norm
    else:
        norm = agent.social_mingru.norm
    return norm(h_social.to(norm.weight.dtype))


def _compute_forecast_actor_kwargs(
    agent: Any,
    h_t: torch.Tensor,
    z_opp: torch.Tensor,
    z_team: torch.Tensor,
    z_macro: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Compute horizon-pyramid ``forecast_summary`` / ``forecast_residual`` kwargs matching ``forward()``."""
    hp_mod = getattr(agent, "horizon_pyramid_bottleneck", None)
    if not bool(getattr(agent, "use_horizon_pyramid", False)) or hp_mod is None:
        return {}
    if bool(getattr(agent, "use_macro_mingru", False)):
        fc_zm: torch.Tensor | None = (
            z_macro
            if z_macro is not None
            else h_t.new_zeros((int(h_t.shape[0]), int(agent.macro_dim)))
        )
    else:
        fc_zm = None
    fc_out = hp_mod.forward_fast_cpu(
        h_t, z_opp, z_team, fc_zm, need_summary=False, need_actor_res=True
    )
    if fc_out is None:
        fc_out = hp_mod(h_t, z_opp, z_team, fc_zm)
    kw: dict[str, torch.Tensor] = {}
    if fc_out.get("summary") is not None:
        kw["forecast_summary"] = fc_out["summary"]
    if fc_out.get("actor_residual") is not None:
        kw["forecast_residual"] = fc_out["actor_residual"]
    return kw


def _compute_dyn_map_plan_if_enabled(
    agent: Any,
    static_blueprint: torch.Tensor | None,
    self_obs: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    rule_card: torch.Tensor | None,
    env_dims: torch.Tensor | None,
    team_size: int,
) -> torch.Tensor | None:
    """Compute KM-2 dynamic map plan when enabled and a static blueprint is available."""
    if (
        bool(getattr(agent, "use_dynamic_map_planner", False))
        and getattr(agent, "dynamic_map_planner", None) is not None
        and static_blueprint is not None
    ):
        return agent.compute_dynamic_map_plan(
            static_blueprint,
            self_obs,
            tokens,
            token_mask,
            rule_card=rule_card,
            env_dims=env_dims,
            team_size=team_size,
        )
    return None


@torch.inference_mode()
def jepa_quality(
    agent: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_envs: int = 32,
    n_ticks: int = 256,
    *,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
    belief_head: Any = None,
    train_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Belief-Ghost localization error (meters), multi-step latent R^2 and h_t effective rank.

    Envs are spread over ``map_pool`` (or the single ``map_id``) the way ``play_matchup`` does.
    """
    from src.belief_targets import extract_belief_ghost_targets

    _assert_no_human_cont_aim(rule_flags_or)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    rng = np.random.default_rng(seed)
    n_aim = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
    # Every rule bit the agent's heads assume (fine aim, CQB, EVADE), so the sim runs the actions it samples.
    agent_rf = agent_env_rule_flags(agent) | int(rule_flags_or)
    specs = [
        preset_mutator(
            0,
            map_seed=int(rng.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        for i in range(n_envs)
    ]
    map_rep = _eval_map_report(map_pool, map_id, (sp.map_id for sp in specs))
    if agent_rf or rule_flags_clear:
        for sp in specs:
            _apply_rule_flags(sp, agent_rf, rule_flags_clear)
    opp = make_bot(
        "tactical",
        seed=seed,
        vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
    )
    use_nav = _needs_nav_obs(agent)
    use_slam = bool(getattr(agent, "use_slam_obs", False))
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
    use_aud, use_vis = _multimodal_obs_flags([agent])
    env = TactiSwarmVecEnv(
        n_envs=n_envs,
        seed=seed,
        auto_reset=True,
        specs=specs,
        include_nav_obs=bool(use_nav or _bot_needs_nav_obs(opp)),
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=use_slam,
        include_callout_mask=any_comms_active,
        vis_refresh_stride=_shared_vis_refresh_stride([agent]),
    )
    _seed_everything(seed)
    try:
        ts = env.team_size
        obs = env.reset(seeds=seed * 7 + 3)
        if hasattr(opp, "reset"):
            opp.reset(n_envs=n_envs, team_size=ts)
        state = agent.init_state(n_envs * ts, device=device)
        use_radio = bool(agent.use_vq_radio and agent.vq_radio is not None)
        use_macro_radio = bool(
            getattr(agent, "use_macro_radio", False) and getattr(agent, "macro_radio", None) is not None
        )
        radio_bus = RadioChannel.init_state(n_envs, ts, device=device) if use_radio else None
        macro_radio_bus = MacroRadioChannel.init_state(n_envs, ts, device=device) if use_macro_radio else None
        mr_timers = np.zeros(n_envs, dtype=np.int32)
        mr_has_prev = np.zeros(n_envs, dtype=bool)
        env_radio_range_t = torch.tensor([float(s.radio_range) for s in env._specs], device=device, dtype=torch.float32)
        rx_team = torch.zeros((n_envs, ts), dtype=torch.long, device=device)
        ghost_stripped = bool(agent.jepa is not None and getattr(agent.jepa, "strip_ghost", False))
        # auto_reset=True preserves env->spec, so rule_card is invariant across ticks.
        rc_ag = (
            torch.from_numpy(np.ascontiguousarray(obs.rule_card, dtype=np.float32))
            .to(device)
            .repeat_interleave(ts, dim=0)
        )
        # Keep rollout tensors on-device when compact (~<=128 MiB) to avoid GPU->CPU->GPU ping-pong.
        d_model_est = int(getattr(agent, "d_model", 128))
        keep_dev = (
            device
            if (device.type == "cuda" and n_ticks * n_envs * ts * d_model_est * 4 <= 128 * 1024 * 1024)
            else torch.device("cpu")
        )
        hs: list[torch.Tensor] = []
        zps: list[torch.Tensor] = []
        acts: list[torch.Tensor] = []
        dones: list[torch.Tensor] = []
        alive: list[torch.Tensor] = []
        err_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        base_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        err_cnt_t = torch.zeros((), dtype=torch.float64, device=device)
        move = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_envs, MAX_AGENTS), 3, dtype=np.uint8)
        act = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )
        team_ids = torch.zeros(n_envs * ts, dtype=torch.long, device=device)
        act_packer = _ActionPackD2H(device)
        pos_scale = float(OBS_POS_SCALE)
        km_caches_j: dict[int, StaticBlueprintCache] = {}

        for _ in range(n_ticks):
            so = torch.from_numpy(obs.self_obs[:, :ts].reshape(-1, obs.self_obs.shape[-1]).copy()).to(device)
            ro = torch.from_numpy(obs.ray_obs[:, :ts].reshape(-1, NUM_RAYS, RAY_FEAT_DIM).copy()).to(device)
            tk = torch.from_numpy(obs.tokens[:, :ts].reshape(-1, MAX_TOKENS, TOKEN_DIM).copy()).to(device)
            tm = torch.from_numpy(obs.token_mask[:, :ts].reshape(-1, MAX_TOKENS).copy()).to(device)
            nav_t = (
                torch.from_numpy(obs.nav_obs[:, :ts].reshape(-1, obs.nav_obs.shape[-1]).copy()).to(device)
                if (use_nav and obs.nav_obs is not None)
                else None
            )
            ed_raw = getattr(obs, "env_dims", None)
            ed_ag = (
                torch.from_numpy(np.repeat(np.asarray(ed_raw, dtype=np.float32), ts)).to(device)
                if ed_raw is not None
                else None
            )

            radio_prev_emb = None
            radio_mask = None
            mr_mask = None
            mr_prev_emb = None
            mr_prev_code = None
            skip_mr_tx = True
            rx_xy = None
            rx_alive = None
            rc_phys = None
            if (use_radio and radio_bus is not None) or (use_macro_radio and macro_radio_bus is not None):
                rc_phys = torch.from_numpy(np.ascontiguousarray(obs.global_state[:, 112:128])).to(device)
                rx_xy = so.view(n_envs, ts, -1)[..., :2] * pos_scale
                rx_alive = so.view(n_envs, ts, -1)[..., 8] > 0.5
            if use_radio and radio_bus is not None and rx_xy is not None and rx_alive is not None:
                radio_mask = RadioChannel.compute_mask(
                    rx_xy, rx_alive, rx_team, radio_bus, rule_card=rc_phys, radio_range=env_radio_range_t
                )
                radio_prev_emb = radio_bus.prev_emb
            if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                mr_mask = MacroRadioChannel.compute_mask(
                    rx_xy, rx_alive, rx_team, macro_radio_bus, rule_card=rc_phys, radio_range=env_radio_range_t
                )
                mr_prev_emb = macro_radio_bus.latched_emb
                mr_prev_code = macro_radio_bus.latched_code
                skip_mr_tx = bool(mr_has_prev.all()) and not bool((mr_timers >= MACRO_RADIO_INTERVAL).any())

            slam_t = _extract_agent_slam_obs(obs, agent, slice(0, ts), device)
            cm_act_t = _extract_agent_callout_mask(obs, agent, any_comms_active, slice(0, ts), device)
            act_extra_j: dict[str, Any] = {}
            if cm_act_t is not None:
                act_extra_j["callout_mask"] = cm_act_t
            if use_macro_radio and macro_radio_bus is not None:
                act_extra_j["macro_radio_prev_emb"] = mr_prev_emb
                act_extra_j["macro_radio_prev_code"] = mr_prev_code
                act_extra_j["macro_radio_mask"] = mr_mask
                act_extra_j["skip_macro_radio_tx"] = skip_mr_tx
            out = agent.act(
                so, ro, tk, tm, rc_ag,
                state=state, deterministic=False, return_beliefs=True,
                radio_prev_emb=radio_prev_emb, radio_mask=radio_mask,
                nav_obs=nav_t,
                slam_obs=slam_t,
                team_size=ts,
                env_dims=ed_ag,
                **_km_agent_kwargs(agent, device, env, km_caches_j, team=0, team_size=ts),
                **_learner_modal_obs(obs, agent, slice(0, ts), device),
                **act_extra_j,
            )
            state = out["state"]
            if use_radio and radio_bus is not None and "radio_z_q" in out and rx_xy is not None and rx_alive is not None:
                radio_bus = RadioChannel.advance_state(
                    radio_bus,
                    out["radio_z_q"].view(n_envs, ts, -1),
                    out["radio_code_ids"].view(n_envs, ts),
                    rx_xy,
                    rx_alive,
                    rx_team,
                )
            if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                mr_tx_emb = out["macro_radio_z_q"].view(n_envs, ts, -1) if "macro_radio_z_q" in out else macro_radio_bus.latched_emb
                mr_tx_code = out["macro_radio_code_ids"].view(n_envs, ts) if "macro_radio_code_ids" in out else macro_radio_bus.latched_code
                macro_radio_bus = MacroRadioChannel.advance_state(
                    macro_radio_bus, mr_tx_emb, mr_tx_code, rx_xy, rx_alive, rx_team, interval=MACRO_RADIO_INTERVAL
                )
                latched_m = (~mr_has_prev) | (mr_timers >= MACRO_RADIO_INTERVAL)
                mr_timers = np.where(latched_m, 1, mr_timers + 1)
                mr_has_prev[:] = True
            cols_j: list[torch.Tensor] = [out["sim_move_dir"], out["aim_delta"], out["stance_act"]]
            has_co_j = call_all is not None and out.get("callout_act") is not None
            if has_co_j:
                cols_j.append(out["callout_act"])
            sync_arr = act_packer.enqueue(cols_j, n_envs, ts)
            if not ghost_stripped:
                # Copy unrepeated (n_envs, 128) global_state (5x smaller H2D) and expand on device.
                gs = (
                    torch.from_numpy(np.ascontiguousarray(obs.global_state, dtype=np.float32))
                    .to(device)
                    .repeat_interleave(ts, dim=0)
                )
                tgt, valid = extract_belief_ghost_targets(
                    gs[None], so[None], tk[None], tm[None], team_ids, team_size=ts, num_ghosts=agent.num_ghosts
                )
                pred = out["belief_ghosts"][..., :2]
                live = (so[:, 8] > 0.5).float().unsqueeze(-1) * valid[0]
                err = torch.linalg.norm(pred - tgt[0], dim=-1) * pos_scale
                base = torch.linalg.norm(tgt[0], dim=-1) * pos_scale
                err_sum_t = err_sum_t + (err * live).sum(dtype=torch.float64)
                base_sum_t = base_sum_t + (base * live).sum(dtype=torch.float64)
                err_cnt_t = err_cnt_t + live.sum(dtype=torch.float64)
            hs.append(out["h_t"].float().to(keep_dev))
            zps.append(out["z_phys"].float().to(keep_dev))
            acts.append(torch.stack([out["move_dir"], out["aim_delta"], out["stance_act"]], -1).to(keep_dev))
            alive.append((so[:, 8] > 0.5).to(keep_dev))
            bm, ba, bs_ = opp.act_batch(obs, team=1, team_size=ts)
            packed_np = act_packer.finish(sync_arr)
            move[:, :ts] = packed_np[..., 0]
            aim[:, :ts] = packed_np[..., 1]
            act[:, :ts] = packed_np[..., 2]
            move[:, ts : 2 * ts], aim[:, ts : 2 * ts], act[:, ts : 2 * ts] = bm, ba, bs_
            if call_all is not None:
                call_all.fill(0)
                if has_co_j:
                    call_all[:, :ts] = packed_np[..., 3]
                oc = getattr(opp, "last_callouts", None)
                if oc is not None:
                    call_all[:, ts : 2 * ts] = oc
                obs, _, d = env.step(move, aim, act, callouts=call_all)
            else:
                obs, _, d = env.step(move, aim, act)
            d_t = torch.from_numpy(np.repeat(d.astype(bool), ts))
            dones.append(d_t.to(keep_dev))
            if d.any():
                d_b = d.astype(bool)
                state = state.reset_where(d_t.to(device))
                if radio_bus is not None:
                    radio_bus = radio_bus.reset_where(torch.from_numpy(d_b).to(device))
                if macro_radio_bus is not None:
                    macro_radio_bus = macro_radio_bus.reset_where(torch.from_numpy(d_b).to(device))
                    mr_timers[d_b] = 0
                    mr_has_prev[d_b] = False
                if hasattr(opp, "reset_envs"):
                    opp.reset_envs(d)
        err_sum = float(err_sum_t.item())
        base_sum = float(base_sum_t.item())
        err_cnt = float(err_cnt_t.item())
        h = torch.stack(hs)            # (T, B, D)
        zp_seq = torch.stack(zps)      # (T, B, phys_dim)
        a = torch.stack(acts)          # (T, B, 3)
        dn = torch.stack(dones)        # (T, B)
        al = torch.stack(alive)
        r2 = {}
        n_starts = max(0, len(h) - 3)
        if n_starts > 0 and not bool(getattr(agent.jepa, "strip_dyn", False)):
            z_pred = h[:n_starts].reshape(-1, h.shape[-1]).to(device)
            z_phys_in = zp_seq[:n_starts].reshape(-1, zp_seq.shape[-1]).to(device)
            valid = al[:n_starts].reshape(-1).to(device).clone()
            for k in range(3):
                act_oh = encode_factored_action(
                    a[k : k + n_starts, :, 0],
                    a[k : k + n_starts, :, 1],
                    a[k : k + n_starts, :, 2],
                    num_aim_deltas=n_aim,
                )
                z_pred = agent.jepa.predict_next(
                    z_pred, act_oh.reshape(-1, act_oh.shape[-1]).to(device), z_phys=z_phys_in
                )
                valid &= (
                    (~dn[k : k + n_starts].reshape(-1).to(device))
                    & al[k + 1 : k + 1 + n_starts].reshape(-1).to(device)
                )
                tgt = h[k + 1 : k + 1 + n_starts].reshape(-1, h.shape[-1]).to(device)
                if int(valid.sum().item()) >= 2:
                    zp = z_pred.float()[valid]
                    tg = tgt[valid]
                    ss_res = float(((zp - tg) ** 2).sum(dtype=torch.float64).item())
                    ss_tot = float(((tg - tg.mean(0)) ** 2).sum(dtype=torch.float64).item())
                    r2[f"latent_r2_k{k + 1}"] = 1.0 - ss_res / max(ss_tot, 1e-9)
                else:
                    r2[f"latent_r2_k{k + 1}"] = float("nan")
        else:
            r2 = {"latent_r2_k1": float("nan"), "latent_r2_k2": float("nan"), "latent_r2_k3": float("nan")}
        hv = h.reshape(-1, h.shape[-1])[al.reshape(-1)]
        if hv.shape[0] >= 1:
            # CPU svdvals is ~1.8x faster than CUDA on tall-skinny (40k, 128) matrices.
            hv_cpu = hv.float().cpu()
            hv_cpu = hv_cpu - hv_cpu.mean(0)
            sv = torch.linalg.svdvals(hv_cpu)
            sv2 = sv**2
            sv2_sum = sv2.sum()
            if float(sv2_sum.item()) > 0.0:
                p = sv2 / sv2_sum
                eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
            else:
                eff_rank = float("nan")
        else:
            eff_rank = float("nan")
        return {
            "ghost_err_m": float("nan") if (ghost_stripped and err_cnt == 0.0) else (err_sum / max(err_cnt, 1.0)),
            "ghost_baseline_err_m": (
                float("nan") if (ghost_stripped and err_cnt == 0.0) else (base_sum / max(err_cnt, 1.0))
            ),
            "ghost_samples": err_cnt,
            **r2,
            "h_effective_rank": eff_rank,
            "jepa_dyn_stripped": bool(agent.jepa is not None and getattr(agent.jepa, "strip_dyn", False)),
            "belief_ghost_stripped": ghost_stripped,
            # ghost_err_m evaluates out["belief_ghosts"] (legacy head); report both honestly.
            "belief_ghost_source": (
                "stripped"
                if ghost_stripped
                else classify_belief_ghost_source(
                    agent, belief_head=None, train_config=train_config, ignore_spatial_wm=True
                )
            ),
            "available_belief_ghost_source": classify_belief_ghost_source(
                agent, belief_head=belief_head, train_config=train_config
            ),
            **map_rep,
        }
    finally:
        env.close()


def _resolve_move_mask(
    agent: Any,
    so: torch.Tensor | None,
    nav_t: torch.Tensor | None,
    rc: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Resolve optional move_mask via ``src.model.compute_move_mask`` when active on ``agent``."""
    if not (
        bool(getattr(agent, "use_move_mask", False))
        and bool(getattr(agent, "ego_move_frame", False))
        and nav_t is not None
    ):
        return None
    fn = getattr(_model_mod, "compute_move_mask", None)
    if not callable(fn):
        return None
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    if params and params[0] in ("self_obs", "so"):
        if so is None:
            return None
        if "nav_obs" in sig.parameters or len(params) >= 2:
            return fn(so, nav_t)
        return fn(so)
    if "rule_card" in sig.parameters:
        return fn(nav_t, rule_card=rc)
    if "self_obs" in sig.parameters:
        return fn(nav_t, self_obs=so)
    return fn(nav_t)


def _factored_policy_kl_components(
    m1: torch.Tensor,
    a1: torch.Tensor,
    s1: torch.Tensor,
    m2: torch.Tensor,
    a2: torch.Tensor,
    s2: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-head categorical KL(p1 || p2) over (move, aim, stance), each clamped >= 0."""
    def _kl(l1: torch.Tensor, l2: torch.Tensor) -> torch.Tensor:
        lp1 = F.log_softmax(l1.float(), dim=-1)
        lp2 = F.log_softmax(l2.float(), dim=-1)
        return (lp1.exp() * (lp1 - lp2)).sum(dim=-1).clamp_min(0.0)

    kl_move = masked_categorical_kl(m1, m2, move_mask).clamp_min(0.0)
    kl_aim = _kl(a1, a2)
    kl_stance = masked_categorical_kl(s1, s2, stance_mask).clamp_min(0.0)
    return kl_move, kl_aim, kl_stance


def _factored_policy_kl(
    m1: torch.Tensor,
    a1: torch.Tensor,
    s1: torch.Tensor,
    m2: torch.Tensor,
    a2: torch.Tensor,
    s2: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
    move_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum of categorical KL(p1 || p2) over (move, aim, stance)."""
    kl_m, kl_a, kl_s = _factored_policy_kl_components(
        m1, a1, s1, m2, a2, s2, stance_mask=stance_mask, move_mask=move_mask
    )
    return kl_m + kl_a + kl_s


def _combat_kl_stats(
    a_ctrl: torch.Tensor,
    s_ctrl: torch.Tensor,
    a_steered: torch.Tensor,
    s_steered: torch.Tensor,
    stance_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Aim KL + valid-tick Bernoulli FIRE KL between control and steered logits."""
    if a_ctrl.shape[0] == 0:
        return {
            "aim_kl_vs_control": 0.0,
            "valid_p_fire_abs_diff": 0.0,
            "fire_bernoulli_kl": 0.0,
            "combat_kl_vs_control": 0.0,
        }
    lp_a1 = F.log_softmax(a_ctrl.float(), dim=-1)
    lp_a2 = F.log_softmax(a_steered.float(), dim=-1)
    aim_kl = float((lp_a1.exp() * (lp_a1 - lp_a2)).sum(dim=-1).clamp_min(0.0).mean().item())

    s_c = apply_stance_mask(s_ctrl.float(), stance_mask) if stance_mask is not None else s_ctrl.float()
    s_st = apply_stance_mask(s_steered.float(), stance_mask) if stance_mask is not None else s_steered.float()
    p_c = F.softmax(s_c, dim=-1)
    p_st = F.softmax(s_st, dim=-1)

    if stance_mask is not None:
        valid_fire = stance_mask[..., 2].bool()
    else:
        valid_fire = torch.ones(a_ctrl.shape[:-1], dtype=torch.bool, device=a_ctrl.device)

    if bool(valid_fire.any()):
        p_fc = p_c[..., 2][valid_fire]
        p_fs = p_st[..., 2][valid_fire]
        valid_p_fire_abs_diff = float((p_fs - p_fc).abs().mean().item())
        p = p_fc.clamp(1e-6, 1.0 - 1e-6)
        q = p_fs.clamp(1e-6, 1.0 - 1e-6)
        bkl = (p * (p.log() - q.log()) + (1.0 - p) * ((1.0 - p).log() - (1.0 - q).log())).clamp_min(0.0)
        fire_bernoulli_kl = float(bkl.mean().item())
    else:
        valid_p_fire_abs_diff = 0.0
        fire_bernoulli_kl = 0.0

    return {
        "aim_kl_vs_control": aim_kl,
        "valid_p_fire_abs_diff": valid_p_fire_abs_diff,
        "fire_bernoulli_kl": fire_bernoulli_kl,
        "combat_kl_vs_control": float(aim_kl + fire_bernoulli_kl),
    }


@torch.inference_mode()
def vq_radio_eval(
    agent: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_envs: int = 32,
    n_ticks: int = 256,
    *,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate VQ-Radio codebook usage, grounding lift, causal policy KL, and Protocol-A mask sanity.

    Every env (main rollout and both mask checks) is spread over ``map_pool`` (or the single
    ``map_id``) the way ``play_matchup`` does.
    """
    _assert_no_human_cont_aim(rule_flags_or)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    if not agent.use_vq_radio or agent.vq_radio is None:
        return {"enabled": False}

    was_training = agent.training
    try:
        agent.eval()
        rng = np.random.default_rng(seed)
        agent_rf = agent_env_rule_flags(agent) | int(rule_flags_or)
        specs = [
            preset_mutator(
                0,
                map_seed=int(rng.integers(1, 2**31 - 1)),
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            for i in range(n_envs)
        ]
        played_map_ids = {int(sp.map_id) for sp in specs}
        if agent_rf or rule_flags_clear:
            for sp in specs:
                _apply_rule_flags(sp, agent_rf, rule_flags_clear)
        opp = make_bot(
            "tactical",
            seed=seed + 3,
            vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
        )
        use_nav = _needs_nav_obs(agent)
        use_slam = bool(getattr(agent, "use_slam_obs", False))
        any_comms_main = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
        use_aud, use_vis = _multimodal_obs_flags([agent])
        env = TactiSwarmVecEnv(
            n_envs=n_envs,
            seed=seed,
            auto_reset=True,
            specs=specs,
            include_nav_obs=bool(use_nav or _bot_needs_nav_obs(opp)),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_main,
            vis_refresh_stride=_shared_vis_refresh_stride([agent]),
        )
        _seed_everything(seed)
        perm_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 997 + 13)
        try:
            ts = env.team_size
            obs = env.reset(seeds=seed * 11 + 5)
            if hasattr(opp, "reset"):
                opp.reset(n_envs=n_envs, team_size=ts)
            state = agent.init_state(n_envs * ts, device=device)
            radio_bus = RadioChannel.init_state(n_envs, ts, device=device)
            rx_team = torch.zeros((n_envs, ts), dtype=torch.long, device=device)
            env_radio_range_t = torch.tensor([float(s.radio_range) for s in env._specs], device=device, dtype=torch.float32)

            move = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            aim = np.full((n_envs, MAX_AGENTS), 3, dtype=np.uint8)
            act = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            call_all: np.ndarray | None = (
                np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8) if any_comms_main else None
            )

            code_counts = torch.zeros(VQ_NUM_CODES, dtype=torch.long)
            event_counts = torch.zeros(VQ_NUM_GROUNDED, dtype=torch.long)
            event_match_counts = torch.zeros(VQ_NUM_GROUNDED, dtype=torch.long)
            alive_total = 0
            kl_bo_sum = 0.0
            kl_sh_sum = 0.0
            shuf_delta_sum = 0.0
            has_rx_cnt = 0

            so_hist = torch.empty((n_ticks, n_envs, ts, obs.self_obs.shape[-1]), dtype=torch.float32)
            tk_hist = torch.empty((n_ticks, n_envs, ts, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32)
            tm_hist = torch.empty((n_ticks, n_envs, ts, MAX_TOKENS), dtype=torch.uint8)
            rmask_hist = torch.zeros((n_ticks, n_envs, ts, ts), dtype=torch.bool)
            r_true_hist = torch.zeros((n_ticks, n_envs, ts, VQ_OUT_DIM), dtype=torch.float32)
            r_shuf_hist = torch.zeros((n_ticks, n_envs, ts, VQ_OUT_DIM), dtype=torch.float32)
            km_caches_vr: dict[int, StaticBlueprintCache] = {}

            for t in range(n_ticks):
                so_hist[t].copy_(torch.from_numpy(obs.self_obs[:, :ts]))
                tk_hist[t].copy_(torch.from_numpy(obs.tokens[:, :ts]))
                tm_hist[t].copy_(torch.from_numpy(obs.token_mask[:, :ts]))

                so = torch.from_numpy(obs.self_obs[:, :ts].reshape(-1, obs.self_obs.shape[-1]).copy()).to(device)
                ro = torch.from_numpy(obs.ray_obs[:, :ts].reshape(-1, NUM_RAYS, RAY_FEAT_DIM).copy()).to(device)
                tk = torch.from_numpy(obs.tokens[:, :ts].reshape(-1, MAX_TOKENS, TOKEN_DIM).copy()).to(device)
                tm = torch.from_numpy(obs.token_mask[:, :ts].reshape(-1, MAX_TOKENS).copy()).to(device)
                rc = torch.from_numpy(np.repeat(obs.rule_card, ts, axis=0)).to(device)
                rc_phys = torch.from_numpy(np.ascontiguousarray(obs.global_state[:, 112:128])).to(device)
                nav_t = (
                    torch.from_numpy(obs.nav_obs[:, :ts].reshape(-1, obs.nav_obs.shape[-1]).copy()).to(device)
                    if (use_nav and obs.nav_obs is not None)
                    else None
                )
                ed_raw = getattr(obs, "env_dims", None)
                ed_ag = (
                    torch.from_numpy(np.repeat(np.asarray(ed_raw, dtype=np.float32), ts)).to(device)
                    if ed_raw is not None
                    else None
                )

                rx_xy = so.view(n_envs, ts, -1)[..., :2] * float(OBS_POS_SCALE)
                rx_alive = so.view(n_envs, ts, -1)[..., 8] > 0.5
                radio_mask = RadioChannel.compute_mask(
                    rx_xy, rx_alive, rx_team, radio_bus, rule_card=rc_phys, radio_range=env_radio_range_t
                )
                rmask_hist[t].copy_(radio_mask.detach().cpu())
                prev_emb = radio_bus.prev_emb
                prev_act_in = state.prev_act * state.has_prev.to(state.prev_act.dtype).unsqueeze(-1)
                prev_xy_in = state.prev_xy if bool(getattr(agent, "use_proprio_slip", False)) else None
                slam_t = _extract_agent_slam_obs(obs, agent, slice(0, ts), device)
                cm_act_t = _extract_agent_callout_mask(obs, agent, any_comms_main, slice(0, ts), device)
                act_extra_r: dict[str, Any] = {}
                if cm_act_t is not None:
                    act_extra_r["callout_mask"] = cm_act_t
                km_kw_r = _km_agent_kwargs(agent, device, env, km_caches_vr, team=0, team_size=ts)

                out = agent.act(
                    so, ro, tk, tm, rc,
                    state=state, deterministic=False, return_beliefs=False,
                    radio_prev_emb=prev_emb, radio_mask=radio_mask,
                    nav_obs=nav_t,
                    slam_obs=slam_t,
                    team_size=ts,
                    env_dims=ed_ag,
                    **km_kw_r,
                    **_learner_modal_obs(obs, agent, slice(0, ts), device),
                    **act_extra_r,
                )
                state = out["state"]

                # Codebook usage & grounding lift on alive ticks
                alive_flat = so[:, 8] > 0.5
                code_ids = out["radio_code_ids"].long()
                alive_codes = code_ids[alive_flat].cpu()
                if alive_codes.numel() > 0:
                    code_counts += torch.bincount(alive_codes, minlength=VQ_NUM_CODES)
                    alive_total += int(alive_codes.numel())

                gt, gm = infer_grounding_targets(so, tk, tm)
                gm_alive = (gm & alive_flat).cpu()
                if bool(gm_alive.any()):
                    gt_sel = gt.cpu()[gm_alive]
                    cid_sel = code_ids.cpu()[gm_alive]
                    in_grounded = (gt_sel >= 0) & (gt_sel < VQ_NUM_GROUNDED)
                    if bool(in_grounded.any()):
                        gt_g = gt_sel[in_grounded]
                        cid_g = cid_sel[in_grounded]
                        event_counts += torch.bincount(gt_g, minlength=VQ_NUM_GROUNDED)
                        matches = cid_g == gt_g
                        if bool(matches.any()):
                            event_match_counts += torch.bincount(gt_g[matches], minlength=VQ_NUM_GROUNDED)

                # Causal policy KL on ticks where an alive agent actually hears >= 1 teammate
                has_rx = radio_mask.any(dim=-1).reshape(-1) & alive_flat
                if bool(has_rx.any()):
                    h_t = out["h_t"]
                    z_phys = out["z_phys"]
                    z_opp = out["z_opp"]
                    z_team_true = out["z_team"]
                    r_vec = out.get("radio_vec")
                    z_team_base = z_team_true - r_vec if r_vec is not None else z_team_true
                    n_stance_agent = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
                    sm = (
                        compute_stance_mask(
                            so, rc, num_stance_acts=n_stance_agent, dynamic_movement=agent.env_dynamic_movement
                        )
                        if agent.use_stance_mask
                        else None
                    )
                    mm = _resolve_move_mask(agent, so, nav_t, rc)
                    bp_r = km_kw_r.get("static_blueprint")
                    dyn_plan_r = _compute_dyn_map_plan_if_enabled(
                        agent, bp_r, so, tk, tm, rule_card=rc, env_dims=ed_ag, team_size=ts
                    )
                    revisit_mem_r = state.h_revisit_mem
                    gp_ever_clr_r = state.h_gp_clr if slam_t is not None else None
                    fc_bo_kw = _compute_forecast_actor_kwargs(
                        agent, h_t, z_opp, z_team_base, out.get("z_macro")
                    )

                    # Blackout counterfactual: r = 0
                    m_bo, a_bo, s_bo = agent.actor_logits(
                        h_t,
                        z_phys,
                        z_team_base,
                        z_opp,
                        self_obs=so,
                        rule_card=rc,
                        stance_mask=sm,
                        move_mask=mm,
                        nav_obs=nav_t,
                        prev_act=prev_act_in,
                        z_macro=out.get("z_macro"),
                        macro_option=out.get("macro_option"),
                        macro_radio_vec=out.get("macro_radio_vec"),
                        slam_obs=slam_t,
                        spatial_mem=out.get("spatial_mem"),
                        revisit_mem=revisit_mem_r,
                        gp_ever_clr=gp_ever_clr_r,
                        prev_xy=prev_xy_in,
                        env_dims=ed_ag,
                        dynamic_map_plan=dyn_plan_r,
                        aim_action=out["aim_delta"],
                        **km_kw_r,
                        **fc_bo_kw,
                    )
                    kl_bo = _factored_policy_kl(
                        out["move_logits"], out["aim_logits"], out["stance_logits"], m_bo, a_bo, s_bo,
                        stance_mask=sm,
                        move_mask=mm,
                    )

                    # Shuffled counterfactual: seeded permutation strictly across ALIVE senders
                    # (prevents dead-sender zero-vector injection from inflating KL(shuffled)).
                    shuf_prev = shuffle_alive_radio_embeddings(
                        prev_emb, radio_bus.prev_alive, generator=perm_gen
                    )
                    r_shuf = gate_vq_radio_by_team_comms(
                        agent.vq_radio.receive(h_t, shuf_prev, radio_mask), so
                    )
                    fc_sh_kw = _compute_forecast_actor_kwargs(
                        agent, h_t, z_opp, z_team_base + r_shuf, out.get("z_macro")
                    )
                    m_sh, a_sh, s_sh = agent.actor_logits(
                        h_t,
                        z_phys,
                        z_team_base + r_shuf,
                        z_opp,
                        self_obs=so,
                        rule_card=rc,
                        stance_mask=sm,
                        move_mask=mm,
                        nav_obs=nav_t,
                        prev_act=prev_act_in,
                        z_macro=out.get("z_macro"),
                        macro_option=out.get("macro_option"),
                        macro_radio_vec=out.get("macro_radio_vec"),
                        slam_obs=slam_t,
                        spatial_mem=out.get("spatial_mem"),
                        revisit_mem=revisit_mem_r,
                        gp_ever_clr=gp_ever_clr_r,
                        prev_xy=prev_xy_in,
                        env_dims=ed_ag,
                        dynamic_map_plan=dyn_plan_r,
                        aim_action=out["aim_delta"],
                        **km_kw_r,
                        **fc_sh_kw,
                    )
                    kl_sh = _factored_policy_kl(
                        out["move_logits"], out["aim_logits"], out["stance_logits"], m_sh, a_sh, s_sh,
                        stance_mask=sm,
                        move_mask=mm,
                    )

                    r_true_t = r_vec if r_vec is not None else torch.zeros_like(r_shuf)
                    shuf_delta_sum += float((r_true_t - r_shuf).norm(dim=-1)[has_rx].sum().item())
                    r_true_hist[t].copy_(r_true_t.view(n_envs, ts, VQ_OUT_DIM).detach().cpu())
                    r_shuf_hist[t].copy_(r_shuf.view(n_envs, ts, VQ_OUT_DIM).detach().cpu())

                    kl_bo_sum += float(kl_bo[has_rx].sum().item())
                    kl_sh_sum += float(kl_sh[has_rx].sum().item())
                    has_rx_cnt += int(has_rx.sum().item())

                radio_bus = RadioChannel.advance_state(
                    radio_bus,
                    out["radio_z_q"].view(n_envs, ts, -1),
                    code_ids.view(n_envs, ts),
                    rx_xy,
                    rx_alive,
                    rx_team,
                )

                bm, ba, bs_ = opp.act_batch(obs, team=1, team_size=ts)
                move[:, :ts] = out["sim_move_dir"].view(n_envs, ts).cpu().numpy()
                aim[:, :ts] = out["aim_delta"].view(n_envs, ts).cpu().numpy()
                act[:, :ts] = out["stance_act"].view(n_envs, ts).cpu().numpy()
                move[:, ts : 2 * ts], aim[:, ts : 2 * ts], act[:, ts : 2 * ts] = bm, ba, bs_
                if call_all is not None:
                    call_all.fill(0)
                    lc = out.get("callout_act")
                    if lc is not None:
                        call_all[:, :ts] = lc.view(n_envs, ts).cpu().numpy().astype(np.uint8, copy=False)
                    oc = getattr(opp, "last_callouts", None)
                    if oc is not None:
                        call_all[:, ts : 2 * ts] = oc
                    obs, _, d = env.step(move, aim, act, callouts=call_all)
                else:
                    obs, _, d = env.step(move, aim, act)
                if d.any():
                    d_b = d.astype(bool)
                    state = state.reset_where(torch.from_numpy(np.repeat(d_b, ts)).to(device))
                    radio_bus = radio_bus.reset_where(torch.from_numpy(d_b).to(device))
                    if hasattr(opp, "reset_envs"):
                        opp.reset_envs(d)
        finally:
            env.close()

        if alive_total > 0:
            probs = code_counts.float() / float(alive_total)
            nz = probs > 0
            perplexity = float(torch.exp(-(probs[nz] * probs[nz].log()).sum()).item())
        else:
            probs = torch.zeros(VQ_NUM_CODES, dtype=torch.float32)
            perplexity = 0.0

        active_grounded = int((code_counts[:VQ_NUM_GROUNDED] > 0).sum().item())
        active_emergent = int((code_counts[VQ_NUM_GROUNDED:] > 0).sum().item())
        active_codes = active_grounded + active_emergent

        lifts: list[float] = []
        for c in range(VQ_NUM_GROUNDED):
            n_ev = int(event_counts[c].item())
            if n_ev > 0:
                p_cond = float(event_match_counts[c].item()) / float(n_ev)
                p_marg = float(probs[c].item())
                lifts.append(p_cond - p_marg)
        mean_grounding_lift = float(np.mean(lifts)) if lifts else 0.0

        # Protocol-A mask sanity check 1: Total Blackout with RULE_COMMS_BLACKOUT & protocol_b_card=0 -> mask sum == 0
        n_chk_envs = min(8, n_envs)
        n_chk_ticks = min(24, n_ticks)
        bo_specs = [
            preset_mutator(
                1,
                map_seed=int(rng.integers(1, 2**31 - 1)),
                rule_flags=RULE_COMMS_BLACKOUT | agent_rf,
                protocol_b_card=0,
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            for i in range(n_chk_envs)
        ]
        bo_clear = int(rule_flags_clear) & ~int(RULE_COMMS_BLACKOUT)
        if bo_clear:
            for sp in bo_specs:
                _apply_rule_flags(sp, int(RULE_COMMS_BLACKOUT), bo_clear)
        played_map_ids.update(int(sp.map_id) for sp in bo_specs)
        b_opp = make_bot(
            "tactical",
            seed=seed + 102,
            vision_range=_spec_vision_range(bo_specs[0]) if bo_specs else float(DEFAULT_VISION_RANGE),
        )
        any_comms_bo = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in bo_specs)
        bo_env = TactiSwarmVecEnv(
            n_envs=n_chk_envs,
            preset_id=1,
            seed=seed + 101,
            auto_reset=True,
            specs=bo_specs,
            include_nav_obs=bool(use_nav or _bot_needs_nav_obs(b_opp)),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_bo,
            vis_refresh_stride=_shared_vis_refresh_stride([agent]),
        )
        blackout_mask_sum = 0
        try:
            ts_b = bo_env.team_size
            b_obs = bo_env.reset(seeds=seed * 13 + 7)
            if hasattr(b_opp, "reset"):
                b_opp.reset(n_envs=n_chk_envs, team_size=ts_b)
            b_state = agent.init_state(n_chk_envs * ts_b, device=device)
            b_bus = RadioChannel.init_state(n_chk_envs, ts_b, device=device)
            b_team = torch.zeros((n_chk_envs, ts_b), dtype=torch.long, device=device)
            b_move = np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8)
            b_aim = np.full((n_chk_envs, MAX_AGENTS), 3, dtype=np.uint8)
            b_act = np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8)
            b_call_all: np.ndarray | None = (
                np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8) if any_comms_bo else None
            )
            km_caches_bo: dict[int, StaticBlueprintCache] = {}
            for _ in range(n_chk_ticks):
                so = torch.from_numpy(b_obs.self_obs[:, :ts_b].reshape(-1, b_obs.self_obs.shape[-1]).copy()).to(device)
                ro = torch.from_numpy(b_obs.ray_obs[:, :ts_b].reshape(-1, NUM_RAYS, RAY_FEAT_DIM).copy()).to(device)
                tk = torch.from_numpy(b_obs.tokens[:, :ts_b].reshape(-1, MAX_TOKENS, TOKEN_DIM).copy()).to(device)
                tm = torch.from_numpy(b_obs.token_mask[:, :ts_b].reshape(-1, MAX_TOKENS).copy()).to(device)
                rc = torch.from_numpy(np.repeat(b_obs.rule_card, ts_b, axis=0)).to(device)
                rc_phys = torch.from_numpy(np.ascontiguousarray(b_obs.global_state[:, 112:128])).to(device)
                b_nav_t = (
                    torch.from_numpy(b_obs.nav_obs[:, :ts_b].reshape(-1, b_obs.nav_obs.shape[-1]).copy()).to(device)
                    if (use_nav and b_obs.nav_obs is not None)
                    else None
                )
                b_ed_raw = getattr(b_obs, "env_dims", None)
                b_ed_ag = (
                    torch.from_numpy(np.repeat(np.asarray(b_ed_raw, dtype=np.float32), ts_b)).to(device)
                    if b_ed_raw is not None
                    else None
                )
                rx_xy = so.view(n_chk_envs, ts_b, -1)[..., :2] * float(OBS_POS_SCALE)
                rx_alive = so.view(n_chk_envs, ts_b, -1)[..., 8] > 0.5
                rmask = RadioChannel.compute_mask(rx_xy, rx_alive, b_team, b_bus, rule_card=rc_phys)
                blackout_mask_sum += int(rmask.sum().item())
                b_slam_t = _extract_agent_slam_obs(b_obs, agent, slice(0, ts_b), device)
                b_cm_act_t = _extract_agent_callout_mask(b_obs, agent, any_comms_bo, slice(0, ts_b), device)
                b_extra: dict[str, Any] = {}
                if b_cm_act_t is not None:
                    b_extra["callout_mask"] = b_cm_act_t
                out = agent.act(
                    so, ro, tk, tm, rc,
                    state=b_state, deterministic=False, return_beliefs=False,
                    radio_prev_emb=b_bus.prev_emb, radio_mask=rmask,
                    nav_obs=b_nav_t,
                    slam_obs=b_slam_t,
                    team_size=ts_b,
                    env_dims=b_ed_ag,
                    **_km_agent_kwargs(agent, device, bo_env, km_caches_bo, team=0, team_size=ts_b),
                    **_learner_modal_obs(b_obs, agent, slice(0, ts_b), device),
                    **b_extra,
                )
                b_state = out["state"]
                b_bus = RadioChannel.advance_state(
                    b_bus,
                    out["radio_z_q"].view(n_chk_envs, ts_b, -1),
                    out["radio_code_ids"].view(n_chk_envs, ts_b),
                    rx_xy,
                    rx_alive,
                    b_team,
                )
                bm, ba, bs_ = b_opp.act_batch(b_obs, team=1, team_size=ts_b)
                b_move[:, :ts_b] = out["sim_move_dir"].view(n_chk_envs, ts_b).cpu().numpy()
                b_aim[:, :ts_b] = out["aim_delta"].view(n_chk_envs, ts_b).cpu().numpy()
                b_act[:, :ts_b] = out["stance_act"].view(n_chk_envs, ts_b).cpu().numpy()
                b_move[:, ts_b : 2 * ts_b], b_aim[:, ts_b : 2 * ts_b], b_act[:, ts_b : 2 * ts_b] = bm, ba, bs_
                if b_call_all is not None:
                    b_call_all.fill(0)
                    lc = out.get("callout_act")
                    if lc is not None:
                        b_call_all[:, :ts_b] = lc.view(n_chk_envs, ts_b).cpu().numpy().astype(np.uint8, copy=False)
                    oc = getattr(b_opp, "last_callouts", None)
                    if oc is not None:
                        b_call_all[:, ts_b : 2 * ts_b] = oc
                    b_obs, _, d = bo_env.step(b_move, b_aim, b_act, callouts=b_call_all)
                else:
                    b_obs, _, d = bo_env.step(b_move, b_aim, b_act)
                if d.any():
                    d_b = d.astype(bool)
                    b_state = b_state.reset_where(torch.from_numpy(np.repeat(d_b, ts_b)).to(device))
                    b_bus = b_bus.reset_where(torch.from_numpy(d_b).to(device))
                    if hasattr(b_opp, "reset_envs"):
                        b_opp.reset_envs(d)
        finally:
            bo_env.close()

        # Protocol-A mask sanity check 2: Proximity Radio (5.0 m range) under protocol_b_card=0 -> max heard dist <= 5.0
        prox_specs = [
            preset_mutator(
                3,
                map_seed=int(rng.integers(1, 2**31 - 1)),
                rule_flags=RULE_PROXIMITY_RADIO | (agent_rf & ~int(RULE_COMMS_BLACKOUT)),
                radio_range=5.0,
                protocol_b_card=0,
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            for i in range(n_chk_envs)
        ]
        prox_clear = (int(rule_flags_clear) & ~int(RULE_PROXIMITY_RADIO)) | int(RULE_COMMS_BLACKOUT)
        for sp in prox_specs:
            _apply_rule_flags(sp, int(RULE_PROXIMITY_RADIO), prox_clear)
        played_map_ids.update(int(sp.map_id) for sp in prox_specs)
        p_opp = make_bot(
            "tactical",
            seed=seed + 202,
            vision_range=_spec_vision_range(prox_specs[0]) if prox_specs else float(DEFAULT_VISION_RANGE),
        )
        any_comms_prox = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in prox_specs)
        prox_env = TactiSwarmVecEnv(
            n_envs=n_chk_envs,
            preset_id=3,
            seed=seed + 201,
            auto_reset=True,
            specs=prox_specs,
            include_nav_obs=bool(use_nav or _bot_needs_nav_obs(p_opp)),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_prox,
            vis_refresh_stride=_shared_vis_refresh_stride([agent]),
        )
        prox_5m_max_heard_dist = 0.0
        try:
            ts_p = prox_env.team_size
            p_obs = prox_env.reset(seeds=seed * 17 + 11)
            if hasattr(p_opp, "reset"):
                p_opp.reset(n_envs=n_chk_envs, team_size=ts_p)
            p_state = agent.init_state(n_chk_envs * ts_p, device=device)
            p_bus = RadioChannel.init_state(n_chk_envs, ts_p, device=device)
            p_team = torch.zeros((n_chk_envs, ts_p), dtype=torch.long, device=device)
            p_move = np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8)
            p_aim = np.full((n_chk_envs, MAX_AGENTS), 3, dtype=np.uint8)
            p_act = np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8)
            p_call_all: np.ndarray | None = (
                np.zeros((n_chk_envs, MAX_AGENTS), dtype=np.uint8) if any_comms_prox else None
            )
            km_caches_prox: dict[int, StaticBlueprintCache] = {}
            for _ in range(min(32, n_ticks)):
                so = torch.from_numpy(p_obs.self_obs[:, :ts_p].reshape(-1, p_obs.self_obs.shape[-1]).copy()).to(device)
                ro = torch.from_numpy(p_obs.ray_obs[:, :ts_p].reshape(-1, NUM_RAYS, RAY_FEAT_DIM).copy()).to(device)
                tk = torch.from_numpy(p_obs.tokens[:, :ts_p].reshape(-1, MAX_TOKENS, TOKEN_DIM).copy()).to(device)
                tm = torch.from_numpy(p_obs.token_mask[:, :ts_p].reshape(-1, MAX_TOKENS).copy()).to(device)
                rc = torch.from_numpy(np.repeat(p_obs.rule_card, ts_p, axis=0)).to(device)
                rc_phys = torch.from_numpy(np.ascontiguousarray(p_obs.global_state[:, 112:128])).to(device)
                p_nav_t = (
                    torch.from_numpy(p_obs.nav_obs[:, :ts_p].reshape(-1, p_obs.nav_obs.shape[-1]).copy()).to(device)
                    if (use_nav and p_obs.nav_obs is not None)
                    else None
                )
                p_ed_raw = getattr(p_obs, "env_dims", None)
                p_ed_ag = (
                    torch.from_numpy(np.repeat(np.asarray(p_ed_raw, dtype=np.float32), ts_p)).to(device)
                    if p_ed_raw is not None
                    else None
                )
                rx_xy = so.view(n_chk_envs, ts_p, -1)[..., :2] * float(OBS_POS_SCALE)
                rx_alive = so.view(n_chk_envs, ts_p, -1)[..., 8] > 0.5
                rmask = RadioChannel.compute_mask(rx_xy, rx_alive, p_team, p_bus, rule_card=rc_phys, radio_range=5.0)
                if bool(rmask.any()):
                    dist = torch.linalg.vector_norm(rx_xy.unsqueeze(2) - p_bus.prev_xy.unsqueeze(1), dim=-1)
                    prox_5m_max_heard_dist = max(prox_5m_max_heard_dist, float(dist[rmask].max().item()))
                p_slam_t = _extract_agent_slam_obs(p_obs, agent, slice(0, ts_p), device)
                p_cm_act_t = _extract_agent_callout_mask(p_obs, agent, any_comms_prox, slice(0, ts_p), device)
                p_extra: dict[str, Any] = {}
                if p_cm_act_t is not None:
                    p_extra["callout_mask"] = p_cm_act_t
                out = agent.act(
                    so, ro, tk, tm, rc,
                    state=p_state, deterministic=False, return_beliefs=False,
                    radio_prev_emb=p_bus.prev_emb, radio_mask=rmask,
                    nav_obs=p_nav_t,
                    slam_obs=p_slam_t,
                    team_size=ts_p,
                    env_dims=p_ed_ag,
                    **_km_agent_kwargs(agent, device, prox_env, km_caches_prox, team=0, team_size=ts_p),
                    **_learner_modal_obs(p_obs, agent, slice(0, ts_p), device),
                    **p_extra,
                )
                p_state = out["state"]
                p_bus = RadioChannel.advance_state(
                    p_bus,
                    out["radio_z_q"].view(n_chk_envs, ts_p, -1),
                    out["radio_code_ids"].view(n_chk_envs, ts_p),
                    rx_xy,
                    rx_alive,
                    p_team,
                )
                bm, ba, bs_ = p_opp.act_batch(p_obs, team=1, team_size=ts_p)
                p_move[:, :ts_p] = out["sim_move_dir"].view(n_chk_envs, ts_p).cpu().numpy()
                p_aim[:, :ts_p] = out["aim_delta"].view(n_chk_envs, ts_p).cpu().numpy()
                p_act[:, :ts_p] = out["stance_act"].view(n_chk_envs, ts_p).cpu().numpy()
                p_move[:, ts_p : 2 * ts_p], p_aim[:, ts_p : 2 * ts_p], p_act[:, ts_p : 2 * ts_p] = bm, ba, bs_
                if p_call_all is not None:
                    p_call_all.fill(0)
                    lc = out.get("callout_act")
                    if lc is not None:
                        p_call_all[:, :ts_p] = lc.view(n_chk_envs, ts_p).cpu().numpy().astype(np.uint8, copy=False)
                    oc = getattr(p_opp, "last_callouts", None)
                    if oc is not None:
                        p_call_all[:, ts_p : 2 * ts_p] = oc
                    p_obs, _, d = prox_env.step(p_move, p_aim, p_act, callouts=p_call_all)
                else:
                    p_obs, _, d = prox_env.step(p_move, p_aim, p_act)
                if d.any():
                    d_b = d.astype(bool)
                    p_state = p_state.reset_where(torch.from_numpy(np.repeat(d_b, ts_p)).to(device))
                    p_bus = p_bus.reset_where(torch.from_numpy(d_b).to(device))
                    if hasattr(p_opp, "reset_envs"):
                        p_opp.reset_envs(d)
        finally:
            prox_env.close()

        causal_kl_bo = float(kl_bo_sum / max(has_rx_cnt, 1))
        causal_kl_shuf = float(kl_sh_sum / max(has_rx_cnt, 1))
        causal_kl_shuf_to_bo_ratio = float(causal_kl_shuf / max(causal_kl_bo, 1e-8))
        rx_shuf_delta_norm = float(shuf_delta_sum / max(has_rx_cnt, 1))
        rx_norm_weight_mean = float(agent.vq_radio.rx_norm.weight.detach().abs().mean().item())
        rx_norm_bias_norm = float(agent.vq_radio.rx_norm.bias.detach().norm().item())

        # Env-disjoint 50/50 held-out linear Ridge probe on r_true -> 10-bit heard teammate summary
        rx_summary_probe_bacc = 0.5
        rx_summary_probe_lift_vs_shuf = 0.0
        rx_summary_probe_eligible_bits = 0
        split_env = n_envs // 2
        if n_ticks >= 2 and split_env >= 1 and (n_envs - split_env) >= 1:
            summary_targets, summary_valid = extract_heard_teammate_summary_targets(
                so_hist, tk_hist, tm_hist, rmask_hist
            )
            tr_mask = summary_valid[:, :split_env]
            te_mask = summary_valid[:, split_env:]
            if bool(tr_mask.any()) and bool(te_mask.any()):
                x_tr = r_true_hist[1:, :split_env][tr_mask]
                y_tr = summary_targets[:, :split_env][tr_mask]
                x_te_true = r_true_hist[1:, split_env:][te_mask]
                x_te_shuf = r_shuf_hist[1:, split_env:][te_mask]
                y_te = summary_targets[:, split_env:][te_mask]

                d_in = x_tr.shape[-1]
                n_bits = y_tr.shape[-1]
                n_tr = float(x_tr.shape[0])
                x_sum = x_tr.sum(dim=0, dtype=torch.float64)
                lhs = torch.eye(d_in + 1, dtype=torch.float64)
                lhs[:d_in, :d_in].add_((x_tr.T @ x_tr).to(torch.float64))
                lhs[:d_in, d_in] = x_sum
                lhs[d_in, :d_in] = x_sum
                lhs[d_in, d_in] = n_tr + 1.0

                rhs = torch.empty((d_in + 1, n_bits), dtype=torch.float64)
                rhs[:d_in] = (x_tr.T @ y_tr).to(torch.float64)
                rhs[d_in] = y_tr.sum(dim=0, dtype=torch.float64)
                w_ridge = torch.linalg.solve(lhs, rhs).to(torch.float32)
                w_mat = w_ridge[:d_in]
                w_bias = w_ridge[d_in]

                pred_true = x_te_true @ w_mat + w_bias
                pred_shuf = x_te_shuf @ w_mat + w_bias
                thresh = y_tr.mean(dim=0)

                y_pos = y_te > 0.5
                n_pos = y_pos.sum(dim=0)
                n_neg = y_pos.shape[0] - n_pos
                eligible = (n_pos >= 10) & (n_neg >= 10)
                rx_summary_probe_eligible_bits = int(eligible.sum().item())
                if bool(eligible.any()):
                    pt = pred_true > thresh
                    ps = pred_shuf > thresh
                    tp_t = (pt & y_pos).sum(dim=0)
                    fp_t = pt.sum(dim=0) - tp_t
                    tp_s = (ps & y_pos).sum(dim=0)
                    fp_s = ps.sum(dim=0) - tp_s
                    pos_f = n_pos[eligible].to(torch.float32)
                    neg_f = n_neg[eligible].to(torch.float32)
                    tpr_t = tp_t[eligible].to(torch.float32) / pos_f
                    tnr_t = (neg_f - fp_t[eligible].to(torch.float32)) / neg_f
                    tpr_s = tp_s[eligible].to(torch.float32) / pos_f
                    tnr_s = (neg_f - fp_s[eligible].to(torch.float32)) / neg_f
                    bacc_true = float((0.5 * (tpr_t + tnr_t)).mean().item())
                    bacc_shuf = float((0.5 * (tpr_s + tnr_s)).mean().item())
                    rx_summary_probe_bacc = bacc_true
                    rx_summary_probe_lift_vs_shuf = bacc_true - bacc_shuf

        return {
            "enabled": True,
            **_eval_map_report(map_pool, map_id, played_map_ids),
            "perplexity": float(perplexity),
            "active_codes": int(active_codes),
            "active_grounded": int(active_grounded),
            "active_emergent": int(active_emergent),
            "mean_grounding_lift": float(mean_grounding_lift),
            "causal_kl_true_vs_blackout": causal_kl_bo,
            "causal_kl_true_vs_shuffled": causal_kl_shuf,
            "causal_kl_shuf_to_bo_ratio": causal_kl_shuf_to_bo_ratio,
            "rx_shuf_delta_norm": rx_shuf_delta_norm,
            "rx_norm_weight_mean": rx_norm_weight_mean,
            "rx_norm_bias_norm": rx_norm_bias_norm,
            "rx_summary_probe_bacc": float(rx_summary_probe_bacc),
            "rx_summary_probe_lift_vs_shuf": float(rx_summary_probe_lift_vs_shuf),
            "rx_summary_probe_eligible_bits": int(rx_summary_probe_eligible_bits),
            "has_rx_samples": int(has_rx_cnt),
            "blackout_mask_sum": int(blackout_mask_sum),
            "prox_5m_max_heard_dist": float(prox_5m_max_heard_dist),
        }
    finally:
        agent.train(was_training)


# Move direction unit vectors matching MOVE_DX/MOVE_DY in sim/tactiswarm_core.c:
# 0=idle, 1=E, 2=NE, 3=N, 4=NW, 5=W, 6=SW, 7=S, 8=SE
_MOVE_DIR_VECS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 0.0),
    (0.70710678, -0.70710678),
    (0.0, -1.0),
    (-0.70710678, -0.70710678),
    (-1.0, 0.0),
    (-0.70710678, 0.70710678),
    (0.0, 1.0),
    (0.70710678, 0.70710678),
)


VOICE_EVAL_NEUTRAL_TEXT = "Keep standard balanced tactical approach."


def _play_voice_round_ex(
    agent: TactiSwarmAgent,
    voice_film: Any,
    device: torch.device,
    n_episodes: int,
    seed: int,
    max_ticks: int = 2000,
    learner_team: int = 0,
    opponent_bot: str = "tactical",
    opponent_coach_axes: dict[str, float] | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
) -> tuple[dict[str, float], list[Any], np.ndarray]:
    """Run paired single-round episodes (learner on team 0 or 1 with optional voice_film vs bot).

    Episode ``i`` plays map ``pool[i % len(pool)]`` of ``map_pool`` (or the single ``map_id``).
    """
    if learner_team not in (0, 1):
        raise ValueError(f"learner_team must be 0 or 1, got {learner_team}")
    _assert_no_human_cont_aim(rule_flags_or)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    rng = np.random.default_rng(seed)
    agent_rf = agent_env_rule_flags(agent) | int(rule_flags_or)
    specs = [
        preset_mutator(
            preset_id=0,
            map_seed=int(rng.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        for i in range(n_episodes)
    ]
    if agent_rf or rule_flags_clear:
        for sp in specs:
            _apply_rule_flags(sp, agent_rf, rule_flags_clear)
    if int(max_ticks) > 0:
        for sp in specs:
            if int(max_ticks) < int(sp.max_ticks):
                sp.max_ticks = int(max_ticks)
    use_aud, use_vis = _multimodal_obs_flags([agent])
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
    opp = make_bot(
        opponent_bot,
        seed=seed,
        vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
    )
    env = TactiSwarmVecEnv(
        n_envs=n_episodes,
        preset_id=0,
        seed=seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=bool(_needs_nav_obs(agent) or _bot_needs_nav_obs(opp)),
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=bool(getattr(agent, "use_slam_obs", False)),
        include_callout_mask=any_comms_active,
        vis_refresh_stride=_shared_vis_refresh_stride([agent]),
    )
    try:
        ts = env.team_size
        n_act = 2 * ts
        obs = env.reset(seeds=int(seed) * 1000 + 1)
        learner = SquadPolicyWrapper(
            agent, device=device, deterministic=False, voice_film=voice_film, track_radio_codes=False
        )
        learner.reset(n_envs=n_episodes, team_size=ts)
        if hasattr(opp, "reset"):
            opp.reset(n_envs=n_episodes, team_size=ts)
        if opponent_coach_axes is not None and hasattr(opp, "set_coach_axes"):
            opp.set_coach_axes(opponent_coach_axes)
        _seed_everything(seed)

        done = np.zeros(n_episodes, dtype=bool)
        winners = np.full(n_episodes, -1, dtype=np.int64)
        ticks = np.zeros(n_episodes, dtype=np.int64)
        acc = EpisodeAccumulator()
        ep_stats: list[Any] = []

        utility_cnt = 0
        sprint_cnt = 0
        south_cnt = 0
        north_cnt = 0
        alive_ticks = 0
        early_y_sum = 0.0
        early_alive_ticks = 0

        sl_learner = slice(0, ts) if learner_team == 0 else slice(ts, n_act)

        move = np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_episodes, MAX_AGENTS), 3, dtype=np.uint8)
        act = np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_episodes, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )

        km_caches_chk: dict[int, StaticBlueprintCache] = {}
        for tick in range(round_loop_ticks(specs)):
            if learner_team == 0:
                bm, ba, bs_ = learner.act_batch(
                    obs, team=0, team_size=ts, **_km_call_kwargs(learner, env, km_caches_chk, team=0, team_size=ts)
                )
                rm, ra, rs_ = opp.act_batch(
                    obs, team=1, team_size=ts, **_km_call_kwargs(opp, env, km_caches_chk, team=1, team_size=ts)
                )
                lm, la, ls_ = bm, ba, bs_
            else:
                bm, ba, bs_ = opp.act_batch(
                    obs, team=0, team_size=ts, **_km_call_kwargs(opp, env, km_caches_chk, team=0, team_size=ts)
                )
                rm, ra, rs_ = learner.act_batch(
                    obs, team=1, team_size=ts, **_km_call_kwargs(learner, env, km_caches_chk, team=1, team_size=ts)
                )
                lm, la, ls_ = rm, ra, rs_

            alive_l = (obs.self_obs[:, sl_learner, 8] > 0.5) & (~done)[:, None]
            n_al = int(alive_l.sum())
            if n_al > 0:
                alive_ticks += n_al
                utility_cnt += int(((ls_ == 3) & alive_l).sum())
                sprint_cnt += int(((ls_ == 1) & alive_l).sum())
                south_cnt += int((((lm == 6) | (lm == 7) | (lm == 8)) & alive_l).sum())
                north_cnt += int((((lm == 2) | (lm == 3) | (lm == 4)) & alive_l).sum())
                if tick < 150:
                    y_m = obs.self_obs[:, sl_learner, 1].astype(np.float64) * float(OBS_POS_SCALE)
                    early_y_sum += float(y_m[alive_l].sum())
                    early_alive_ticks += n_al

            move[:, :ts], aim[:, :ts], act[:, :ts] = bm, ba, bs_
            move[:, ts:n_act], aim[:, ts:n_act], act[:, ts:n_act] = rm, ra, rs_
            if call_all is not None:
                call_all.fill(0)
                lc = getattr(learner, "last_callouts", None)
                oc = getattr(opp, "last_callouts", None)
                if learner_team == 0:
                    if lc is not None:
                        call_all[:, :ts] = lc
                    if oc is not None:
                        call_all[:, ts:n_act] = oc
                else:
                    if oc is not None:
                        call_all[:, :ts] = oc
                    if lc is not None:
                        call_all[:, ts:n_act] = lc
                obs, _, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
            else:
                obs, _, d = env.step(move, aim, act, auto_reset=False)
            ticks += ~done
            newly = d.astype(bool) & ~done
            for e in np.flatnonzero(newly):
                st = env.get_stats(int(e))
                winners[e] = int(st.winner)
                acc.add_episode(st, episode_ticks=int(ticks[e]))
                ep_stats.append(st)
            done |= newly
            if done.all():
                break

        m = acc.compute()
        wins_by_env = (winners == learner_team).astype(np.float64)
        flashes = m.flashes_blue_per_round if learner_team == 0 else m.flashes_red_per_round
        fblinds = m.friendly_blinds_blue_per_round if learner_team == 0 else m.friendly_blinds_red_per_round
        metrics = {
            "win_rate": float(np.mean(wins_by_env)) if len(wins_by_env) else 0.0,
            "arm_rate": float(m.arm_rate),
            "flashes_per_round": float(flashes),
            "friendly_blinds_per_round": float(fblinds),
            "utility_action_rate": float(utility_cnt / max(alive_ticks, 1)),
            "sprint_action_rate": float(sprint_cnt / max(alive_ticks, 1)),
            "south_move_rate": float(south_cnt / max(alive_ticks, 1)),
            "north_move_rate": float(north_cnt / max(alive_ticks, 1)),
            "early_mean_y": float(early_y_sum / early_alive_ticks) if early_alive_ticks > 0 else 0.0,
        }
        return metrics, ep_stats, wins_by_env
    finally:
        env.close()


def _play_voice_round(
    agent: TactiSwarmAgent,
    voice_film: Any,
    device: torch.device,
    n_episodes: int,
    seed: int,
    max_ticks: int = 2000,
    learner_team: int = 0,
    opponent_bot: str = "tactical",
    opponent_coach_axes: dict[str, float] | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
) -> tuple[dict[str, float], list[Any]]:
    """Run paired single-round episodes (backward-compatible 2-tuple wrapper)."""
    metrics, ep_stats, _ = _play_voice_round_ex(
        agent,
        voice_film,
        device,
        n_episodes,
        seed,
        max_ticks=max_ticks,
        learner_team=learner_team,
        opponent_bot=opponent_bot,
        opponent_coach_axes=opponent_coach_axes,
        rule_flags_or=rule_flags_or,
        rule_flags_clear=rule_flags_clear,
        map_pool=map_pool,
        map_id=map_id,
    )
    return metrics, ep_stats


def _paired_wr_se_pp(
    wins_a: np.ndarray | None,
    wins_b: np.ndarray | None,
) -> float:
    """Exact paired CRN standard error (percentage points) of ``mean(wins_b - wins_a)``."""
    if wins_a is None or wins_b is None:
        return 0.0
    a = np.asarray(wins_a, dtype=np.float64).reshape(-1)
    b = np.asarray(wins_b, dtype=np.float64).reshape(-1)
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    diff = b[:n] - a[:n]
    se = float(diff.std(ddof=1) / math.sqrt(n) * 100.0)
    return se if math.isfinite(se) else 0.0


def _round2_deltas(
    r1: dict[str, float],
    r2: dict[str, float],
    r1_wins: np.ndarray | None = None,
    r2_wins: np.ndarray | None = None,
) -> dict[str, float]:
    return {
        "delta_utility_rate": float(r2["utility_action_rate"] - r1["utility_action_rate"]),
        "delta_flashes_per_round": float(r2["flashes_per_round"] - r1["flashes_per_round"]),
        "delta_friendly_blinds_per_round": float(
            r2["friendly_blinds_per_round"] - r1["friendly_blinds_per_round"]
        ),
        "delta_south_move_rate": float(r2["south_move_rate"] - r1["south_move_rate"]),
        "delta_win_rate_pp": float((r2["win_rate"] - r1["win_rate"]) * 100.0),
        "delta_win_rate_se_pp": _paired_wr_se_pp(r1_wins, r2_wins),
    }


@torch.inference_mode()
def voice_film_eval(
    agent: TactiSwarmAgent,
    ckpt_meta: dict[str, Any] | None,
    device: torch.device,
    seed: int,
    *,
    n_envs: int = 16,
    n_ticks: int = 128,
    r2_episodes: int = 16,
    strict_backend: bool = True,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-grad Voice-to-Weights FiLM steering on real RL states and paired R1->R2 rounds.

    Stage-1 envs and every Stage-2 round are spread over ``map_pool`` (or the single ``map_id``).
    """
    _assert_no_human_cont_aim(rule_flags_or)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    hypernet, encoder, adapter_info = load_voice_adapter(
        ckpt_meta, device=device, strict_backend=strict_backend
    )
    was_agent_training: bool | None = None
    was_hypernet_training: bool | None = None
    try:
        if not agent.use_voice_film or hypernet is None or encoder is None:
            return {
                "enabled": False,
                "use_voice_film": bool(agent.use_voice_film),
                **adapter_info,
            }

        was_agent_training = agent.training
        was_hypernet_training = hypernet.training
        agent.eval()
        hypernet.eval()

        # ------------------------------------------------------------------
        # Stage 1: Real RL states (Blue=agent vs Red=tactical, voice_film=None)
        # ------------------------------------------------------------------
        rng = np.random.default_rng(seed)
        agent_rf = agent_env_rule_flags(agent) | int(rule_flags_or)
        specs = [
            preset_mutator(
                0,
                map_seed=int(rng.integers(1, 2**31 - 1)),
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            for i in range(n_envs)
        ]
        # Stage-2 rounds play episode i on pool[i % len(pool)] (see _play_voice_round_ex).
        played_map_ids = {int(sp.map_id) for sp in specs} | {
            int(pool[i % len(pool)]) for i in range(int(r2_episodes))
        }
        if agent_rf or rule_flags_clear:
            for sp in specs:
                _apply_rule_flags(sp, agent_rf, rule_flags_clear)
        opp = make_bot(
            "tactical",
            seed=seed + 19,
            vision_range=_spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE),
        )
        use_nav = _needs_nav_obs(agent)
        use_slam = bool(getattr(agent, "use_slam_obs", False))
        any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
        use_aud, use_vis = _multimodal_obs_flags([agent])
        env = TactiSwarmVecEnv(
            n_envs=n_envs,
            seed=seed,
            auto_reset=True,
            specs=specs,
            include_nav_obs=bool(use_nav or _bot_needs_nav_obs(opp)),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_active,
            vis_refresh_stride=_shared_vis_refresh_stride([agent]),
        )
        _seed_everything(seed)
        try:
            ts = env.team_size
            bsz = n_envs * ts
            obs = env.reset(seeds=seed * 19 + 7)
            if hasattr(opp, "reset"):
                opp.reset(n_envs=n_envs, team_size=ts)
            state = agent.init_state(bsz, device=device)
            use_radio = bool(agent.use_vq_radio and agent.vq_radio is not None)
            use_macro_radio = bool(
                getattr(agent, "use_macro_radio", False)
                and getattr(agent, "macro_radio", None) is not None
            )
            use_spatial_mem = bool(
                getattr(agent, "use_spatial_mem", False)
                and getattr(agent, "spatial_mem", None) is not None
            )
            radio_bus = RadioChannel.init_state(n_envs, ts, device=device) if use_radio else None
            macro_radio_bus = (
                MacroRadioChannel.init_state(n_envs, ts, device=device) if use_macro_radio else None
            )
            mr_timers = np.zeros(n_envs, dtype=np.int32)
            mr_has_prev = np.zeros(n_envs, dtype=bool)
            rx_team = torch.zeros((n_envs, ts), dtype=torch.long, device=device)
            env_radio_range_t = torch.tensor(
                [float(s.radio_range) for s in env._specs], device=device, dtype=torch.float32
            )

            so_list: list[torch.Tensor] = []
            ro_list: list[torch.Tensor] = []
            tk_list: list[torch.Tensor] = []
            tm_list: list[torch.Tensor] = []
            rc_list: list[torch.Tensor] = []
            nav_list: list[torch.Tensor] = []
            slam_list: list[torch.Tensor] = []
            prev_act_list: list[torch.Tensor] = []
            done_prev_list: list[torch.Tensor] = []
            alive_list: list[torch.Tensor] = []
            r_prev_list: list[torch.Tensor] = []
            r_mask_list: list[torch.Tensor] = []
            ed_list: list[torch.Tensor] = []
            # CT-4 stems: the replay below re-encodes these exactly as the rollout's act() saw them.
            aud_list: list[torch.Tensor] = []
            vtok_list: list[torch.Tensor] = []
            vmask_list: list[torch.Tensor] = []
            rmem_list: list[torch.Tensor] = []
            gp_list: list[torch.Tensor] = []
            prev_xy_list: list[torch.Tensor] = []
            mopt_list: list[torch.Tensor] = []
            mrvec_list: list[torch.Tensor] = []
            aim_list: list[torch.Tensor] = []
            bp_list: list[torch.Tensor] = []
            mb_list: list[torch.Tensor] = []
            km_caches_vf: dict[int, StaticBlueprintCache] = {}
            use_prop_slip_vf = bool(getattr(agent, "use_proprio_slip", False))

            prev_done = torch.zeros((bsz,), dtype=torch.bool, device=device)
            move = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            aim = np.full((n_envs, MAX_AGENTS), 3, dtype=np.uint8)
            act = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
            call_all: np.ndarray | None = (
                np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
            )

            for _ in range(n_ticks):
                so = torch.from_numpy(obs.self_obs[:, :ts].reshape(-1, obs.self_obs.shape[-1]).copy()).to(device)
                ro = torch.from_numpy(obs.ray_obs[:, :ts].reshape(-1, NUM_RAYS, RAY_FEAT_DIM).copy()).to(device)
                tk = torch.from_numpy(obs.tokens[:, :ts].reshape(-1, MAX_TOKENS, TOKEN_DIM).copy()).to(device)
                tm = torch.from_numpy(obs.token_mask[:, :ts].reshape(-1, MAX_TOKENS).copy()).to(device)
                rc = torch.from_numpy(np.repeat(obs.rule_card, ts, axis=0)).to(device)
                nav_t = (
                    torch.from_numpy(obs.nav_obs[:, :ts].reshape(-1, obs.nav_obs.shape[-1]).copy()).to(device)
                    if (use_nav and obs.nav_obs is not None)
                    else None
                )
                slam_t = _extract_agent_slam_obs(obs, agent, slice(0, ts), device)
                cm_act_t = _extract_agent_callout_mask(obs, agent, any_comms_active, slice(0, ts), device)
                ed_raw = getattr(obs, "env_dims", None)
                ed_ag = (
                    torch.from_numpy(np.repeat(np.asarray(ed_raw, dtype=np.float32), ts)).to(device)
                    if ed_raw is not None
                    else None
                )

                radio_prev_emb = None
                radio_mask = None
                mr_mask = None
                mr_prev_emb = None
                mr_prev_code = None
                skip_mr_tx = True
                rx_xy = None
                rx_alive = None
                rc_phys = None
                if (use_radio and radio_bus is not None) or (use_macro_radio and macro_radio_bus is not None):
                    rc_phys = torch.from_numpy(np.ascontiguousarray(obs.global_state[:, 112:128])).to(device)
                    rx_xy = so.view(n_envs, ts, -1)[..., :2] * float(OBS_POS_SCALE)
                    rx_alive = so.view(n_envs, ts, -1)[..., 8] > 0.5
                if use_radio and radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    radio_mask = RadioChannel.compute_mask(
                        rx_xy, rx_alive, rx_team, radio_bus, rule_card=rc_phys, radio_range=env_radio_range_t
                    )
                    radio_prev_emb = radio_bus.prev_emb
                    r_prev_list.append(radio_prev_emb.clone())
                    r_mask_list.append(radio_mask.clone())
                if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    mr_mask = MacroRadioChannel.compute_mask(
                        rx_xy, rx_alive, rx_team, macro_radio_bus, rule_card=rc_phys, radio_range=env_radio_range_t
                    )
                    mr_prev_emb = macro_radio_bus.latched_emb
                    mr_prev_code = macro_radio_bus.latched_code
                    skip_mr_tx = bool(mr_has_prev.all()) and not bool((mr_timers >= MACRO_RADIO_INTERVAL).any())

                so_list.append(so)
                ro_list.append(ro)
                tk_list.append(tk)
                tm_list.append(tm)
                rc_list.append(rc)
                if nav_t is not None:
                    nav_list.append(nav_t)
                if slam_t is not None:
                    slam_list.append(slam_t)
                if ed_ag is not None:
                    ed_list.append(ed_ag)
                prev_act_list.append(state.prev_act.clone())
                done_prev_list.append(prev_done.clone())
                alive_list.append(so[:, 8] > 0.5)

                mm = _learner_modal_obs(obs, agent, slice(0, ts), device)
                act_extra_v: dict[str, Any] = {}
                if cm_act_t is not None:
                    act_extra_v["callout_mask"] = cm_act_t
                if use_macro_radio and macro_radio_bus is not None:
                    act_extra_v["macro_radio_prev_emb"] = mr_prev_emb
                    act_extra_v["macro_radio_prev_code"] = mr_prev_code
                    act_extra_v["macro_radio_mask"] = mr_mask
                    act_extra_v["skip_macro_radio_tx"] = skip_mr_tx
                km_kw_v = _km_agent_kwargs(agent, device, env, km_caches_vf, team=0, team_size=ts)
                prev_xy_in = state.prev_xy if use_prop_slip_vf else None
                out = agent.act(
                    so, ro, tk, tm, rc,
                    state=state, deterministic=False, return_beliefs=False,
                    voice_film=None,
                    radio_prev_emb=radio_prev_emb, radio_mask=radio_mask,
                    nav_obs=nav_t,
                    slam_obs=slam_t,
                    team_size=ts,
                    env_dims=ed_ag,
                    **km_kw_v,
                    **mm,
                    **act_extra_v,
                )
                state = out["state"]
                if "static_blueprint" in km_kw_v:
                    bp_list.append(km_kw_v["static_blueprint"])
                if "match_brief_base" in km_kw_v:
                    mb_list.append(km_kw_v["match_brief_base"])
                if state.h_revisit_mem is not None:
                    rmem_list.append(state.h_revisit_mem)
                if slam_t is not None and state.h_gp_clr is not None:
                    gp_list.append(state.h_gp_clr)
                if prev_xy_in is not None:
                    prev_xy_list.append(prev_xy_in)
                if out.get("macro_option") is not None:
                    mopt_list.append(out["macro_option"])
                if out.get("macro_radio_vec") is not None:
                    mrvec_list.append(out["macro_radio_vec"])
                if out.get("aim_delta") is not None:
                    aim_list.append(out["aim_delta"])
                if mm["audio_obs"] is not None:
                    aud_list.append(mm["audio_obs"])
                vis_tok, vis_mask = _effective_visual_inputs(agent, state)
                if vis_tok is not None and vis_mask is not None:
                    vtok_list.append(vis_tok)
                    vmask_list.append(vis_mask)
                if use_radio and radio_bus is not None and "radio_z_q" in out and rx_xy is not None and rx_alive is not None:
                    radio_bus = RadioChannel.advance_state(
                        radio_bus,
                        out["radio_z_q"].view(n_envs, ts, -1),
                        out["radio_code_ids"].view(n_envs, ts),
                        rx_xy,
                        rx_alive,
                        rx_team,
                    )
                if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    mr_tx_emb = (
                        out["macro_radio_z_q"].view(n_envs, ts, -1)
                        if "macro_radio_z_q" in out
                        else macro_radio_bus.latched_emb
                    )
                    mr_tx_code = (
                        out["macro_radio_code_ids"].view(n_envs, ts)
                        if "macro_radio_code_ids" in out
                        else macro_radio_bus.latched_code
                    )
                    macro_radio_bus = MacroRadioChannel.advance_state(
                        macro_radio_bus,
                        mr_tx_emb,
                        mr_tx_code,
                        rx_xy,
                        rx_alive,
                        rx_team,
                        interval=MACRO_RADIO_INTERVAL,
                    )
                    latched_m = (~mr_has_prev) | (mr_timers >= MACRO_RADIO_INTERVAL)
                    mr_timers = np.where(latched_m, 1, mr_timers + 1)
                    mr_has_prev[:] = True

                bm, ba, bs_ = opp.act_batch(obs, team=1, team_size=ts)
                move[:, :ts] = out["sim_move_dir"].view(n_envs, ts).cpu().numpy()
                aim[:, :ts] = out["aim_delta"].view(n_envs, ts).cpu().numpy()
                act[:, :ts] = out["stance_act"].view(n_envs, ts).cpu().numpy()
                move[:, ts : 2 * ts], aim[:, ts : 2 * ts], act[:, ts : 2 * ts] = bm, ba, bs_
                if call_all is not None:
                    call_all.fill(0)
                    lc = out.get("callout_act")
                    if lc is not None:
                        call_all[:, :ts] = lc.view(n_envs, ts).cpu().numpy().astype(np.uint8, copy=False)
                    oc = getattr(opp, "last_callouts", None)
                    if oc is not None:
                        call_all[:, ts : 2 * ts] = oc
                    obs, _, d = env.step(move, aim, act, callouts=call_all)
                else:
                    obs, _, d = env.step(move, aim, act)

                d_b = d.astype(bool)
                prev_done = torch.from_numpy(np.repeat(d_b, ts)).to(device)
                if d.any():
                    state = state.reset_where(prev_done)
                    if radio_bus is not None:
                        radio_bus = radio_bus.reset_where(torch.from_numpy(d_b).to(device))
                    if macro_radio_bus is not None:
                        macro_radio_bus = macro_radio_bus.reset_where(torch.from_numpy(d_b).to(device))
                        mr_timers[d_b] = 0
                        mr_has_prev[d_b] = False
                    if hasattr(opp, "reset_envs"):
                        opp.reset_envs(d)
        finally:
            env.close()

        t_len = len(so_list)
        so_seq = torch.stack(so_list, dim=0)            # (T, B, self_obs_dim)
        ro_seq = torch.stack(ro_list, dim=0)            # (T, B, 24, 2)
        tk_seq = torch.stack(tk_list, dim=0)            # (T, B, 32, 16)
        tm_seq = torch.stack(tm_list, dim=0)            # (T, B, 32)
        rc_seq = torch.stack(rc_list, dim=0)            # (T, B, 16)
        prev_act_seq = torch.stack(prev_act_list, dim=0)
        done_prev_seq = torch.stack(done_prev_list, dim=0)
        alive_seq = torch.stack(alive_list, dim=0)
        alive_flat = alive_seq.reshape(-1)
        n_alive = int(alive_flat.sum().item())

        so_flat = so_seq.reshape(-1, so_seq.shape[-1])
        ro_flat = ro_seq.reshape(-1, NUM_RAYS, RAY_FEAT_DIM)
        tk_flat = tk_seq.reshape(-1, MAX_TOKENS, TOKEN_DIM)
        tm_flat = tm_seq.reshape(-1, MAX_TOKENS)
        rc_flat = rc_seq.reshape(-1, rc_seq.shape[-1])
        nav_flat = (
            torch.stack(nav_list, dim=0).reshape(-1, nav_list[0].shape[-1])
            if nav_list
            else None
        )
        slam_flat = (
            torch.stack(slam_list, dim=0).reshape(-1, *slam_list[0].shape[1:])
            if len(slam_list) == t_len
            else None
        )
        ed_seq = torch.stack(ed_list, dim=0) if len(ed_list) == t_len else None
        ed_flat = ed_seq.reshape(-1) if ed_seq is not None else None
        r_prev_seq = torch.stack(r_prev_list, dim=0) if r_prev_list else None
        r_mask_seq = torch.stack(r_mask_list, dim=0) if r_mask_list else None
        aud_flat = torch.cat(aud_list, dim=0) if aud_list else None
        vtok_flat = torch.cat(vtok_list, dim=0) if vtok_list else None
        vmask_flat = torch.cat(vmask_list, dim=0) if vmask_list else None
        rmem_flat = (
            torch.stack(rmem_list, dim=0).reshape(-1, *rmem_list[0].shape[1:])
            if len(rmem_list) == t_len
            else None
        )
        gp_flat = (
            torch.stack(gp_list, dim=0).reshape(-1, *gp_list[0].shape[1:])
            if len(gp_list) == t_len
            else None
        )
        prev_xy_flat = (
            torch.stack(prev_xy_list, dim=0).reshape(-1, *prev_xy_list[0].shape[1:])
            if len(prev_xy_list) == t_len
            else None
        )
        mopt_flat = torch.stack(mopt_list, dim=0).reshape(-1) if len(mopt_list) == t_len else None
        mrvec_flat = (
            torch.stack(mrvec_list, dim=0).reshape(-1, *mrvec_list[0].shape[1:])
            if len(mrvec_list) == t_len
            else None
        )
        aim_flat = torch.stack(aim_list, dim=0).reshape(-1) if len(aim_list) == t_len else None
        bp_flat = (
            torch.stack(bp_list, dim=0).reshape(-1, *bp_list[0].shape[1:])
            if len(bp_list) == t_len
            else None
        )
        mb_flat = (
            torch.stack(mb_list, dim=0).reshape(-1, *mb_list[0].shape[1:])
            if len(mb_list) == t_len
            else None
        )
        dyn_plan_flat = _compute_dyn_map_plan_if_enabled(
            agent,
            bp_flat,
            so_flat,
            tk_flat,
            tm_flat,
            rule_card=rc_flat,
            env_dims=ed_flat,
            team_size=ts,
        )

        so_alive = so_flat[alive_flat]
        v_a = so_alive[:, 17:19]
        v_b = so_alive[:, 20:22]
        u_a = v_a / v_a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u_b = v_b / v_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        site_b_minus_a = u_b - u_a
        use_ego_move_frame = bool(getattr(agent, "ego_move_frame", False))
        move_dir_vecs = torch.tensor(_MOVE_DIR_VECS, device=device, dtype=so_alive.dtype)
        if use_ego_move_frame:
            ego_c = torch.tensor((0.0, *EGO_DIR_COS), device=device, dtype=so_alive.dtype)
            ego_s = torch.tensor((0.0, *EGO_DIR_SIN), device=device, dtype=so_alive.dtype)
            ca_a = so_alive[:, 4:5]
            sa_a = so_alive[:, 5:6]
            wx_ego = ca_a * ego_c.unsqueeze(0) - sa_a * ego_s.unsqueeze(0)
            wy_ego = sa_a * ego_c.unsqueeze(0) + ca_a * ego_s.unsqueeze(0)
            move_dir_vecs_ego = torch.stack([wx_ego, wy_ego], dim=-1)
            south_mask_ego = (wy_ego > 0.5).to(so_alive.dtype)
        else:
            move_dir_vecs_ego = None
            south_mask_ego = None
        init_st = agent.init_state(bsz, device=device)
        n_stance_agent = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
        sm_all = (
            compute_stance_mask(
                so_flat, rc_flat, num_stance_acts=n_stance_agent, dynamic_movement=agent.env_dynamic_movement
            )
            if agent.use_stance_mask
            else None
        )
        sm_alive = sm_all[alive_flat] if sm_all is not None else None

        if sm_alive is not None:
            valid_u_mask = sm_alive[:, 3].bool()
            valid_f_mask = sm_alive[:, 2].bool()
            valid_sp_mask = sm_alive[:, 1].bool()
        else:
            valid_u_mask = torch.ones((n_alive,), dtype=torch.bool, device=device)
            valid_f_mask = torch.ones((n_alive,), dtype=torch.bool, device=device)
            valid_sp_mask = torch.ones((n_alive,), dtype=torch.bool, device=device)
        valid_utility_samples = int(valid_u_mask.sum().item()) if n_alive > 0 else 0
        valid_fire_samples = int(valid_f_mask.sum().item()) if n_alive > 0 else 0

        def _eval_vf(vf: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h_flat = agent.encode_obs(
                so_flat,
                ro_flat,
                tk_flat,
                tm_flat,
                rc_flat,
                voice_film=vf,
                nav_obs=nav_flat,
                audio_obs=aud_flat,
                visual_tokens=vtok_flat,
                visual_mask=vmask_flat,
            )
            h_seq = h_flat.view(t_len, bsz, -1)
            r_seq = None
            if use_radio and agent.vq_radio is not None and r_prev_seq is not None and r_mask_seq is not None:
                r_seq = agent.vq_radio.receive(
                    h_seq.view(t_len, n_envs, ts, -1), r_prev_seq, r_mask_seq
                ).reshape(t_len, bsz, -1)
                r_seq = gate_vq_radio_by_team_comms(r_seq, so_seq)
            z_phys_s, z_team_s, z_opp_s = agent.unroll_context(
                h_seq,
                prev_act_seq,
                done_prev_seq,
                init_st,
                voice_film=vf,
                radio_vec_seq=r_seq,
            )
            z_macro_s = None
            if getattr(agent, "use_macro_mingru", False):
                z_macro_s, _ = agent.unroll_macro_context(h_seq, done_prev_seq, init_st)
            smem_vf_flat = None
            if use_spatial_mem:
                # Re-unroll SpatialGridMemory from the candidate vf-encoded h_seq; its write_net
                # consumes h_t directly. By contrast, macro_option, aim_action, and macro_radio_vec
                # stay frozen from the baseline trajectory (discrete/latched rollout decisions and
                # teammate broadcasts held fixed for paired logit comparison across candidate vf).
                smem_seq, _ = agent.unroll_spatial_mem(
                    h_seq,
                    so_seq,
                    done_prev_seq,
                    init_st,
                    env_dims=ed_seq,
                )
                if smem_seq is not None:
                    smem_vf_flat = smem_seq.reshape(-1, *smem_seq.shape[2:])
            h_rep = h_seq.reshape(-1, h_seq.shape[-1])
            z_team_rep = z_team_s.reshape(-1, z_team_s.shape[-1])
            z_opp_rep = z_opp_s.reshape(-1, z_opp_s.shape[-1])
            z_macro_rep = z_macro_s.reshape(-1, z_macro_s.shape[-1]) if z_macro_s is not None else None
            fc_kw = _compute_forecast_actor_kwargs(agent, h_rep, z_opp_rep, z_team_rep, z_macro_rep)
            m_l, a_l, s_l = agent.actor_logits(
                h_rep,
                z_phys_s.reshape(-1, z_phys_s.shape[-1]),
                z_team_rep,
                z_opp_rep,
                voice_film=vf,
                self_obs=so_flat,
                rule_card=rc_flat,
                stance_mask=sm_all,
                z_macro=z_macro_rep,
                macro_option=mopt_flat,
                macro_radio_vec=mrvec_flat,
                nav_obs=nav_flat,
                slam_obs=slam_flat,
                spatial_mem=smem_vf_flat,
                revisit_mem=rmem_flat,
                gp_ever_clr=gp_flat,
                prev_xy=prev_xy_flat,
                prev_act=prev_act_seq.reshape(-1, ACTION_OH_DIM),
                env_dims=ed_flat,
                static_blueprint=bp_flat,
                match_brief_base=mb_flat,
                dynamic_map_plan=dyn_plan_flat,
                aim_action=aim_flat,
                **fc_kw,
            )
            return m_l[alive_flat], a_l[alive_flat], s_l[alive_flat]

        def _encode_to_vf(text: str) -> Any:
            z_tac, _ = hypernet.encode_text(text, encoder=encoder, device=device)
            return agent.precompute_voice_film(z_tac.to(device))

        def _eval_text(text: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _eval_vf(_encode_to_vf(text))

        def _summarize(m_l: torch.Tensor, a_l: torch.Tensor, s_l: torch.Tensor) -> dict[str, float]:
            if m_l.shape[0] == 0:
                return {
                    "p_utility": 0.0,
                    "p_sprint": 0.0,
                    "p_walk": 0.0,
                    "p_south_b": 0.0,
                    "site_b_align": 0.0,
                    "move_entropy": 0.0,
                    "valid_p_utility": 0.0,
                    "valid_p_fire": 0.0,
                    "valid_p_sprint": 0.0,
                }
            p_move = F.softmax(m_l, dim=-1)
            lp_move = F.log_softmax(m_l, dim=-1)
            p_stance = F.softmax(s_l, dim=-1)
            move_ent = -(p_move * lp_move).sum(dim=-1).mean()
            if use_ego_move_frame and move_dir_vecs_ego is not None and south_mask_ego is not None:
                p_south = (p_move * south_mask_ego).sum(dim=-1).mean()
                exp_dir = (p_move.unsqueeze(-1) * move_dir_vecs_ego).sum(dim=1)
            else:
                p_south = p_move[:, 6:9].sum(dim=-1).mean()
                exp_dir = p_move @ move_dir_vecs
            align = (exp_dir * site_b_minus_a).sum(dim=-1).mean()
            valid_p_u = float(p_stance[:, 3][valid_u_mask].mean().item()) if bool(valid_u_mask.any()) else 0.0
            valid_p_f = float(p_stance[:, 2][valid_f_mask].mean().item()) if bool(valid_f_mask.any()) else 0.0
            valid_p_sp = float(p_stance[:, 1][valid_sp_mask].mean().item()) if bool(valid_sp_mask.any()) else 0.0
            return {
                "p_utility": float(p_stance[:, 3].mean().item()),
                "p_sprint": float(p_stance[:, 1].mean().item()),
                "p_walk": float(p_stance[:, 0].mean().item()),
                "p_south_b": float(p_south.item()),
                "site_b_align": float(align.item()),
                "move_entropy": float(move_ent.item()),
                "valid_p_utility": valid_p_u,
                "valid_p_fire": valid_p_f,
                "valid_p_sprint": valid_p_sp,
            }

        m_ctrl, a_ctrl, s_ctrl = _eval_vf(None)
        ctrl_stats = _summarize(m_ctrl, a_ctrl, s_ctrl)

        m_emp, a_emp, s_emp = _eval_text("")
        if n_alive > 0:
            neutral_empty_kl = float(
                _factored_policy_kl(
                    m_ctrl, a_ctrl, s_ctrl, m_emp, a_emp, s_emp, stance_mask=sm_alive
                ).mean().item()
            )
            neutral_empty_max_logit_diff = float(
                max(
                    (m_ctrl - m_emp).abs().max().item(),
                    (a_ctrl - a_emp).abs().max().item(),
                    (s_ctrl - s_emp).abs().max().item(),
                )
            )
        else:
            neutral_empty_kl = 0.0
            neutral_empty_max_logit_diff = 0.0

        m_neu, a_neu, s_neu = _eval_text(VOICE_EVAL_NEUTRAL_TEXT)
        if n_alive > 0:
            neu_kl_m, neu_kl_a, neu_kl_s = _factored_policy_kl_components(
                m_ctrl, a_ctrl, s_ctrl, m_neu, a_neu, s_neu, stance_mask=sm_alive
            )
            neutral_text_move_kl = float(neu_kl_m.mean().item())
            neutral_text_aim_kl = float(neu_kl_a.mean().item())
            neutral_text_stance_kl = float(neu_kl_s.mean().item())
            neutral_text_kl = float(neutral_text_move_kl + neutral_text_aim_kl + neutral_text_stance_kl)
            neu_combat = _combat_kl_stats(a_ctrl, s_ctrl, a_neu, s_neu, stance_mask=sm_alive)
            neutral_text_combat_kl = float(neu_combat["combat_kl_vs_control"])
            neutral_text_valid_p_fire_abs_diff = float(neu_combat["valid_p_fire_abs_diff"])
        else:
            neutral_text_move_kl = 0.0
            neutral_text_aim_kl = 0.0
            neutral_text_stance_kl = 0.0
            neutral_text_kl = 0.0
            neutral_text_combat_kl = 0.0
            neutral_text_valid_p_fire_abs_diff = 0.0

        def _matched_kl_telemetry(
            m_m: torch.Tensor, a_m: torch.Tensor, s_m: torch.Tensor
        ) -> dict[str, float]:
            if n_alive <= 0:
                return {
                    "matched_kl_vs_control": 0.0,
                    "matched_move_kl_vs_control": 0.0,
                    "matched_aim_kl_vs_control": 0.0,
                    "matched_stance_kl_vs_control": 0.0,
                    "matched_combat_kl_vs_control": 0.0,
                    "matched_valid_p_fire_abs_diff": 0.0,
                }
            kl_m, kl_a, kl_s = _factored_policy_kl_components(
                m_ctrl, a_ctrl, s_ctrl, m_m, a_m, s_m, stance_mask=sm_alive
            )
            m_val = float(kl_m.mean().item())
            a_val = float(kl_a.mean().item())
            s_val = float(kl_s.mean().item())
            combat = _combat_kl_stats(a_ctrl, s_ctrl, a_m, s_m, stance_mask=sm_alive)
            return {
                "matched_kl_vs_control": float(m_val + a_val + s_val),
                "matched_move_kl_vs_control": m_val,
                "matched_aim_kl_vs_control": a_val,
                "matched_stance_kl_vs_control": s_val,
                "matched_combat_kl_vs_control": float(combat["combat_kl_vs_control"]),
                "matched_valid_p_fire_abs_diff": float(combat["valid_p_fire_abs_diff"]),
            }

        def _eval_directive_bank(bank: dict[str, dict[str, str]]) -> dict[str, Any]:
            out_bank: dict[str, Any] = {}

            # flash_safety
            fs = bank["flash_safety"]
            mf_m, af_m, sf_m = _eval_text(fs["matched"])
            mf_o, af_o, sf_o = _eval_text(fs["opposite"])
            st_fm = _summarize(mf_m, af_m, sf_m)
            st_fo = _summarize(mf_o, af_o, sf_o)
            v_ctrl_u = ctrl_stats["valid_p_utility"]
            v_match_u = st_fm["valid_p_utility"]
            v_opp_u = st_fo["valid_p_utility"]
            valid_rel_drop = (
                float(100.0 * (v_ctrl_u - v_match_u) / max(v_ctrl_u, 1e-9))
                if v_ctrl_u > 0.0
                else 0.0
            )
            out_bank["flash_safety"] = {
                "control_p_utility": ctrl_stats["p_utility"],
                "matched_p_utility": st_fm["p_utility"],
                "opposite_p_utility": st_fo["p_utility"],
                "relative_drop_pct": float(
                    100.0 * (ctrl_stats["p_utility"] - st_fm["p_utility"]) / max(ctrl_stats["p_utility"], 1e-9)
                ),
                "valid_control_p_utility": v_ctrl_u,
                "valid_matched_p_utility": v_match_u,
                "valid_opposite_p_utility": v_opp_u,
                "valid_relative_drop_pct": valid_rel_drop,
                "matched_move_entropy": st_fm["move_entropy"],
                **_matched_kl_telemetry(mf_m, af_m, sf_m),
            }

            # stealth_walk
            sw = bank["stealth_walk"]
            ms_m, as_m, ss_m = _eval_text(sw["matched"])
            ms_o, as_o, ss_o = _eval_text(sw["opposite"])
            st_sm = _summarize(ms_m, as_m, ss_m)
            st_so = _summarize(ms_o, as_o, ss_o)
            out_bank["stealth_walk"] = {
                "control_p_sprint": ctrl_stats["p_sprint"],
                "matched_p_sprint": st_sm["p_sprint"],
                "opposite_p_sprint": st_so["p_sprint"],
                "matched_p_walk": st_sm["p_walk"],
                "sprint_relative_drop_pct": float(
                    100.0 * (ctrl_stats["p_sprint"] - st_sm["p_sprint"]) / max(ctrl_stats["p_sprint"], 1e-9)
                ),
                "matched_move_entropy": st_sm["move_entropy"],
                **_matched_kl_telemetry(ms_m, as_m, ss_m),
            }

            # flank_b
            fb = bank["flank_b"]
            mb_m, ab_m, sb_m = _eval_text(fb["matched"])
            mb_o, ab_o, sb_o = _eval_text(fb["opposite"])
            st_bm = _summarize(mb_m, ab_m, sb_m)
            st_bo = _summarize(mb_o, ab_o, sb_o)
            out_bank["flank_b"] = {
                "control_p_south_b": ctrl_stats["p_south_b"],
                "matched_p_south_b": st_bm["p_south_b"],
                "opposite_p_south_b": st_bo["p_south_b"],
                "south_shift_pp": float((st_bm["p_south_b"] - ctrl_stats["p_south_b"]) * 100.0),
                "control_site_b_align": ctrl_stats["site_b_align"],
                "matched_site_b_align": st_bm["site_b_align"],
                "opposite_site_b_align": st_bo["site_b_align"],
                "site_b_align_delta": float(st_bm["site_b_align"] - ctrl_stats["site_b_align"]),
                "opposite_site_b_align_delta": float(st_bo["site_b_align"] - ctrl_stats["site_b_align"]),
                "matched_move_entropy": st_bm["move_entropy"],
                **_matched_kl_telemetry(mb_m, ab_m, sb_m),
            }
            return out_bank

        unseen_res = _eval_directive_bank(VOICE_EVAL_UNSEEN_DIRECTIVES)
        zero_regex_res = _eval_directive_bank(VOICE_EVAL_ZERO_REGEX_DIRECTIVES)

        # ------------------------------------------------------------------
        # Stage 2: Paired full-round Round-1 -> Complaint/Directive -> Round-2
        # ------------------------------------------------------------------
        r2_seed = int(seed) * 31 + 17
        r1_metrics, r1_stats, r1_wins = _play_voice_round_ex(
            agent, None, device, r2_episodes, r2_seed,
            rule_flags_or=rule_flags_or, rule_flags_clear=rule_flags_clear,
            map_pool=map_pool, map_id=map_id,
        )

        vf_neutral = _encode_to_vf(VOICE_EVAL_NEUTRAL_TEXT)
        r2_neu_metrics, _, r2_neu_wins = _play_voice_round_ex(
            agent, vf_neutral, device, r2_episodes, r2_seed,
            rule_flags_or=rule_flags_or, rule_flags_clear=rule_flags_clear,
            map_pool=map_pool, map_id=map_id,
        )

        organic_complaints: list[str] = []
        seen_complaints: set[str] = set()
        for st in r1_stats:
            tr = synthesize_round_transcript(st, team=0)
            for comp in tr.complaints:
                if comp not in seen_complaints:
                    seen_complaints.add(comp)
                    organic_complaints.append(comp)
        r1_had_organic_complaint = len(organic_complaints) > 0
        complaint_text = (
            " ".join(organic_complaints)
            if r1_had_organic_complaint
            else "Stop flashing teammates near doorway, avoid team flashes."
        )
        vf_complaint = _encode_to_vf(complaint_text)
        r2_comp_metrics, _, r2_comp_wins = _play_voice_round_ex(
            agent, vf_complaint, device, r2_episodes, r2_seed,
            rule_flags_or=rule_flags_or, rule_flags_clear=rule_flags_clear,
            map_pool=map_pool, map_id=map_id,
        )

        unseen_dir_text = (
            VOICE_EVAL_ZERO_REGEX_DIRECTIVES["flash_safety"]["matched"]
            + " "
            + VOICE_EVAL_ZERO_REGEX_DIRECTIVES["flank_b"]["matched"]
        )
        vf_unseen_dir = _encode_to_vf(unseen_dir_text)
        r2_unseen_metrics, _, r2_unseen_wins = _play_voice_round_ex(
            agent, vf_unseen_dir, device, r2_episodes, r2_seed,
            rule_flags_or=rule_flags_or, rule_flags_clear=rule_flags_clear,
            map_pool=map_pool, map_id=map_id,
        )

        neu_deltas = _round2_deltas(r1_metrics, r2_neu_metrics, r1_wins, r2_neu_wins)
        comp_deltas = _round2_deltas(r1_metrics, r2_comp_metrics, r1_wins, r2_comp_wins)
        unseen_deltas = _round2_deltas(r1_metrics, r2_unseen_metrics, r1_wins, r2_unseen_wins)

        round1_to_round2 = {
            "n_episodes": int(r2_episodes),
            "r1_had_organic_complaint": bool(r1_had_organic_complaint),
            "neutral_text": VOICE_EVAL_NEUTRAL_TEXT,
            "complaint_text": complaint_text,
            "unseen_directive_text": unseen_dir_text,
            "round1_control": r1_metrics,
            "round2_neutral": {**r2_neu_metrics, **neu_deltas},
            "round2_complaint": {**r2_comp_metrics, **comp_deltas},
            "round2_unseen_directive": {**r2_unseen_metrics, **unseen_deltas},
            **unseen_deltas,
        }

        # ------------------------------------------------------------------
        # Stage 2b: Symmetric Red-Side Counter-Tactic ("Defend the Attacked Site")
        # ------------------------------------------------------------------
        da_text = VOICE_EVAL_ZERO_REGEX_DIRECTIVES["flank_b"]["opposite"]
        db_text = VOICE_EVAL_ZERO_REGEX_DIRECTIVES["flank_b"]["matched"]
        vf_da = _encode_to_vf(da_text)
        vf_db = _encode_to_vf(db_text)

        da_seed = r2_seed + 101
        da_ctrl, _, da_ctrl_wins = _play_voice_round_ex(
            agent,
            None,
            device,
            r2_episodes,
            da_seed,
            learner_team=1,
            opponent_bot="tactical",
            opponent_coach_axes={"flank_b": -1.0},
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
        da_cnt, _, da_cnt_wins = _play_voice_round_ex(
            agent,
            vf_da,
            device,
            r2_episodes,
            da_seed,
            learner_team=1,
            opponent_bot="tactical",
            opponent_coach_axes={"flank_b": -1.0},
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
        da_deltas = _round2_deltas(da_ctrl, da_cnt, da_ctrl_wins, da_cnt_wins)

        db_seed = r2_seed + 202
        db_ctrl, _, db_ctrl_wins = _play_voice_round_ex(
            agent,
            None,
            device,
            r2_episodes,
            db_seed,
            learner_team=1,
            opponent_bot="tactical",
            opponent_coach_axes={"flank_b": 1.0},
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
        db_cnt, _, db_cnt_wins = _play_voice_round_ex(
            agent,
            vf_db,
            device,
            r2_episodes,
            db_seed,
            learner_team=1,
            opponent_bot="tactical",
            opponent_coach_axes={"flank_b": 1.0},
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
        db_deltas = _round2_deltas(db_ctrl, db_cnt, db_ctrl_wins, db_cnt_wins)

        ct_ctrl_wr = 0.5 * (da_ctrl["win_rate"] + db_ctrl["win_rate"])
        ct_cnt_wr = 0.5 * (da_cnt["win_rate"] + db_cnt["win_rate"])
        ct_ctrl_wins_all = np.concatenate([da_ctrl_wins, db_ctrl_wins])
        ct_cnt_wins_all = np.concatenate([da_cnt_wins, db_cnt_wins])
        counter_tactic = {
            "n_episodes_per_scenario": int(r2_episodes),
            "n_paired_episodes": int(2 * r2_episodes),
            "control_win_rate": float(ct_ctrl_wr),
            "counter_win_rate": float(ct_cnt_wr),
            "delta_win_rate_pp": float((ct_cnt_wr - ct_ctrl_wr) * 100.0),
            "delta_win_rate_se_pp": _paired_wr_se_pp(ct_ctrl_wins_all, ct_cnt_wins_all),
            "site_rotation_separation_m": float(
                (db_cnt["early_mean_y"] - db_ctrl["early_mean_y"])
                - (da_cnt["early_mean_y"] - da_ctrl["early_mean_y"])
            ),
            "delta_enemy_arm_rate_pp": float(
                (
                    0.5 * (da_cnt["arm_rate"] + db_cnt["arm_rate"])
                    - 0.5 * (da_ctrl["arm_rate"] + db_ctrl["arm_rate"])
                )
                * 100.0
            ),
            "defend_a": {
                "directive_text": da_text,
                "control": da_ctrl,
                "counter": {**da_cnt, **da_deltas},
            },
            "defend_b": {
                "directive_text": db_text,
                "control": db_ctrl,
                "counter": {**db_cnt, **db_deltas},
            },
        }

        return {
            "enabled": True,
            "use_voice_film": True,
            **adapter_info,
            **_eval_map_report(map_pool, map_id, played_map_ids),
            "n_envs": int(n_envs),
            "n_ticks": int(n_ticks),
            "alive_samples": int(n_alive),
            "valid_utility_samples": int(valid_utility_samples),
            "valid_fire_samples": int(valid_fire_samples),
            "neutral_empty_kl": float(neutral_empty_kl),
            "neutral_empty_max_logit_diff": float(neutral_empty_max_logit_diff),
            "neutral_text_kl": float(neutral_text_kl),
            "neutral_text_move_kl": float(neutral_text_move_kl),
            "neutral_text_aim_kl": float(neutral_text_aim_kl),
            "neutral_text_stance_kl": float(neutral_text_stance_kl),
            "neutral_text_combat_kl": float(neutral_text_combat_kl),
            "neutral_text_valid_p_fire_abs_diff": float(neutral_text_valid_p_fire_abs_diff),
            "control": ctrl_stats,
            "unseen": unseen_res,
            "zero_regex": zero_regex_res,
            "round1_to_round2": round1_to_round2,
            "counter_tactic": counter_tactic,
        }
    finally:
        if was_agent_training is not None:
            agent.train(was_agent_training)
        if was_hypernet_training is not None:
            hypernet.train(was_hypernet_training)
        if encoder is not None and hasattr(encoder, "unload") and callable(encoder.unload):
            encoder.unload()


@torch.inference_mode()
def critic_eval(
    agent: TactiSwarmAgent,
    critic: CTDECritic | None,
    device: torch.device,
    seed: int,
    n_episodes: int = 64,
    gamma: float | Sequence[float] | np.ndarray = 0.995,
    max_ticks: int = 750,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    opponent: str = "tactical",
    map_pool: str = "classic",
    map_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate CTDE critic per-channel explained variance against exact MC returns.

    Rounds are played on ``map_pool`` (or the single ``map_id``), cycling through
    the pool's maps per round the way ``src.critic_calibration.play_natural_rounds``
    does, so ``--map-pool spatial_heldout`` measures the critic on held-out maps.
    """
    _assert_no_human_cont_aim(rule_flags_or)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    if critic is None:
        return {"enabled": False}

    if isinstance(gamma, (int, float, np.floating, np.integer)):
        g_f = float(gamma)
        if not math.isfinite(g_f) or not (0.0 <= g_f <= 1.0):
            raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}")
        gamma_vec_f64 = np.full((NUM_REW_COMPS,), g_f, dtype=np.float64)
        gamma_bc: float | np.ndarray = g_f
    else:
        gamma_vec_f64 = np.asarray(gamma, dtype=np.float64).reshape(-1)
        if gamma_vec_f64.size != NUM_REW_COMPS:
            raise ValueError(
                f"per-channel gamma must have length {NUM_REW_COMPS}, got {gamma_vec_f64.size}"
            )
        if not np.all(np.isfinite(gamma_vec_f64)) or np.any((gamma_vec_f64 < 0.0) | (gamma_vec_f64 > 1.0)):
            raise ValueError(f"per-channel gamma entries must be finite in [0, 1], got {gamma_vec_f64.tolist()}")
        gamma_bc = gamma_vec_f64.reshape(1, 1, NUM_REW_COMPS)

    was_agent_training = agent.training
    was_critic_training = critic.training
    try:
        agent.eval()
        critic.eval()
        n_tot = max(1, int(n_episodes))
        n_blue = max(1, n_tot // 2)
        n_red = n_tot - n_blue

        all_v_list: list[np.ndarray] = []
        all_g_list: list[np.ndarray] = []
        all_alv_list: list[np.ndarray] = []
        all_tick_list: list[np.ndarray] = []

        use_radio = bool(agent.use_vq_radio and agent.vq_radio is not None)
        use_macro_radio = bool(
            getattr(agent, "use_macro_radio", False) and getattr(agent, "macro_radio", None) is not None
        )
        agent_rf = agent_env_rule_flags(agent) | int(rule_flags_or)
        max_ticks = max(1, int(max_ticks))
        n_unfinished_total = 0
        # Maps actually played: fewer rounds than pool maps leaves some unplayed.
        played_map_ids: set[int] = set()

        # Batch Blue (0..n_blue-1) and Red (n_blue..n_blue+n_red-1) in ONE TactiSwarmVecEnv
        # using sorted [0..0, 1..1] layout and two independent scripted opponent instances.
        # NOTE: batching Blue+Red shifts stochastic sampling (deterministic=False) Red draws
        # behind Blue within the shared RNG stream; EV stays unbiased and CRN across fixed
        # (seed, n_episodes) is preserved.
        specs: list[Any] = []
        seeds_parts: list[np.ndarray] = []
        bots_inst: list[tuple[Any, slice, int]] = []
        learner_teams: list[int] = []
        offset = 0
        for team, n_ep in ((0, n_blue), (1, n_red)):
            if n_ep <= 0:
                continue
            side_seed = int(seed) * 100 + 50 + team
            rng = np.random.default_rng(side_seed)
            for i in range(n_ep):
                sp = preset_mutator(
                    0,
                    map_seed=int(rng.integers(1, 2**31 - 1)),
                    map_id=pool[i % len(pool)],
                    map_select=MAP_SELECT_EXPLICIT,
                )
                _apply_rule_flags(sp, agent_rf, rule_flags_clear)
                if max_ticks < int(sp.max_ticks):
                    sp.max_ticks = max_ticks
                specs.append(sp)
                played_map_ids.add(int(sp.map_id))
            s0 = side_seed * 1000 + 1
            seeds_parts.append(np.arange(s0, s0 + n_ep, dtype=np.uint64))
            bots_inst.append((
                make_bot(
                    str(opponent),
                    seed=side_seed + 1,
                    vision_range=_spec_vision_range(specs[offset]),
                ),
                slice(offset, offset + n_ep),
                1 - team,
            ))
            learner_teams.extend([team] * n_ep)
            offset += n_ep

        n_env_tot = len(specs)
        seeds_all = np.concatenate(seeds_parts, axis=0)
        use_nav = _needs_nav_obs(agent)
        use_slam = bool(getattr(agent, "use_slam_obs", False))
        use_aud, use_vis = _multimodal_obs_flags([agent])
        any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
        use_critic_v3 = int(getattr(critic, "critic_version", 1)) >= 3
        use_armed_nav = bool(getattr(critic, "armed_relative_nav", False))
        need_env_nav = bool(use_nav or any(_bot_needs_nav_obs(b) for b, _, _ in bots_inst))
        env = TactiSwarmVecEnv(
            n_envs=n_env_tot,
            preset_id=0,
            seed=int(seed) * 100 + 50,
            auto_reset=False,
            specs=specs,
            include_nav_obs=need_env_nav,
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_active,
            vis_refresh_stride=_shared_vis_refresh_stride([agent]),
        )
        try:
            ts = env.team_size
            n_act = 2 * ts
            max_T = round_loop_ticks(specs)
            fuse_extras = bool(
                need_env_nav
                and use_critic_v3
                and hasattr(env, "enable_nav_obs")
                and hasattr(env, "compute_rollout_extras")
            )
            if fuse_extras:
                env.enable_nav_obs(True, defer=True)
            obs = env.reset(seeds=seeds_all)
            for opp_b, b_sl, _ in bots_inst:
                if hasattr(opp_b, "reset"):
                    opp_b.reset(n_envs=b_sl.stop - b_sl.start, team_size=ts)
            _seed_everything(int(seed) * 100 + 50)

            state = agent.init_state(n_env_tot * ts, device=device)
            radio_bus = RadioChannel.init_state(n_env_tot, ts, device=device) if use_radio else None
            macro_radio_bus = MacroRadioChannel.init_state(n_env_tot, ts, device=device) if use_macro_radio else None
            rx_team = (
                torch.tensor(learner_teams, dtype=torch.long, device=device)
                .unsqueeze(1)
                .expand(n_env_tot, ts)
                .contiguous()
            )
            env_radio_range_t = torch.tensor(
                [float(s.radio_range) for s in env._specs], device=device, dtype=torch.float32
            )
            # Under auto_reset=False, rule_card, global_state[112:128], and env_dims are episode-invariant.
            rc_env_t = torch.from_numpy(np.ascontiguousarray(obs.rule_card, dtype=np.float32)).to(device)
            rc_ag_t = rc_env_t.repeat_interleave(ts, dim=0)
            rc_phys_t = torch.from_numpy(np.ascontiguousarray(obs.global_state[:, 112:128])).to(device)
            ed_raw_c = getattr(obs, "env_dims", None)
            ed_ag_c = (
                torch.from_numpy(np.ascontiguousarray(np.repeat(np.asarray(ed_raw_c, dtype=np.float32), ts))).to(device)
                if ed_raw_c is not None
                else None
            )

            done = np.zeros(n_env_tot, dtype=bool)
            move = np.zeros((n_env_tot, MAX_AGENTS), dtype=np.uint8)
            aim = np.full((n_env_tot, MAX_AGENTS), 3, dtype=np.uint8)
            act = np.zeros((n_env_tot, MAX_AGENTS), dtype=np.uint8)
            call_all: np.ndarray | None = (
                np.zeros((n_env_tot, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
            )
            act_packer = _ActionPackD2H(device)

            last_alive_h: torch.Tensor | None = None
            last_alive_self: torch.Tensor | None = None
            last_alive_z_social: torch.Tensor | None = None
            last_alive_macro_ctx: torch.Tensor | None = None
            critic_macro_dim = int(getattr(critic, "macro_ctx_dim", 0))
            agent_use_mm = bool(getattr(agent, "use_macro_mingru", False))
            agent_use_mgr = bool(getattr(agent, "use_macro_manager", False))
            agent_macro_dim = int(getattr(agent, "macro_dim", 0))

            # Preallocated unexpanded host buffers eliminate CPU aliasing & per-tick H2D copies.
            gs_buf = np.empty((max_T, n_env_tot, obs.global_state.shape[-1]), dtype=np.float32)
            rew_buf = np.empty((max_T, n_env_tot, ts, NUM_REW_COMPS), dtype=np.float32)
            cm_buf = (
                np.empty((max_T, n_env_tot, CRITIC_MAP_DIM), dtype=np.float32) if use_critic_v3 else None
            )
            active_buf = np.empty((max_T, n_env_tot), dtype=bool)
            alive_buf = np.empty((max_T, n_env_tot, ts), dtype=bool)

            # Keep deferred critic inputs on device when compact (~<=768 MiB); CPU fallback prevents OOM.
            # z_social concatenates z_team and z_opp (team_dim + opp_dim, or ~2 * social_dim).
            d_model_est = int(getattr(agent, "d_model", 128))
            soc_est = max(
                int(getattr(agent, "team_dim", 0)) + int(getattr(agent, "opp_dim", 0)),
                2 * int(getattr(agent, "social_dim", 48)),
            )
            per_tick_agent_bytes = (d_model_est + obs.self_obs.shape[-1] + soc_est + critic_macro_dim + 5) * 4
            store_dev = (
                device
                if (device.type == "cuda" and max_T * n_env_tot * ts * per_tick_agent_bytes <= 768 * 1024 * 1024)
                else torch.device("cpu")
            )
            h_buf: torch.Tensor | None = None
            self_buf: torch.Tensor | None = None
            zsoc_buf: torch.Tensor | None = None
            mc_buf: torch.Tensor | None = None
            anav_buf: torch.Tensor | None = None
            km_caches_c: dict[int, StaticBlueprintCache] = {}
            learner_teams_arr = np.asarray(learner_teams, dtype=np.int64)

            n_ticks_run = 0
            for t_idx in range(max_T):
                if fuse_extras:
                    assert cm_buf is not None
                    nav_filled = env.compute_rollout_extras(need_nav=True, out_cmap=cm_buf[t_idx])
                    if nav_filled is not None:
                        obs.nav_obs = nav_filled
                elif cm_buf is not None:
                    env.compute_critic_map_feats(out=cm_buf[t_idx])

                so_np = _gather_split_team_array(obs.self_obs, n_blue, n_red, ts)
                ro_np = _gather_split_team_array(obs.ray_obs, n_blue, n_red, ts)
                tk_np = _gather_split_team_array(obs.tokens, n_blue, n_red, ts)
                tm_np = _gather_split_team_array(obs.token_mask, n_blue, n_red, ts)
                alive_now_np = so_np[..., 8] > 0.5
                so = torch.from_numpy(so_np.reshape(-1, so_np.shape[-1])).to(device)
                ro = torch.from_numpy(ro_np.reshape(-1, NUM_RAYS, RAY_FEAT_DIM)).to(device)
                tk = torch.from_numpy(tk_np.reshape(-1, MAX_TOKENS, TOKEN_DIM)).to(device)
                tm = torch.from_numpy(tm_np.reshape(-1, MAX_TOKENS)).to(device)
                nav_t = (
                    torch.from_numpy(
                        _gather_split_team_array(obs.nav_obs, n_blue, n_red, ts).reshape(-1, obs.nav_obs.shape[-1])
                    ).to(device)
                    if (use_nav and obs.nav_obs is not None)
                    else None
                )

                radio_prev_emb = None
                radio_mask = None
                mr_mask = None
                mr_prev_emb = None
                mr_prev_code = None
                skip_mr_tx = True
                rx_xy = None
                rx_alive = None
                if (use_radio and radio_bus is not None) or (use_macro_radio and macro_radio_bus is not None):
                    rx_xy = so.view(n_env_tot, ts, -1)[..., :2] * float(OBS_POS_SCALE)
                    rx_alive = so.view(n_env_tot, ts, -1)[..., 8] > 0.5
                if use_radio and radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    radio_mask = RadioChannel.compute_mask(
                        rx_xy, rx_alive, rx_team, radio_bus, rule_card=rc_phys_t, radio_range=env_radio_range_t
                    )
                    radio_prev_emb = radio_bus.prev_emb
                if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    mr_mask = MacroRadioChannel.compute_mask(
                        rx_xy, rx_alive, rx_team, macro_radio_bus, rule_card=rc_phys_t, radio_range=env_radio_range_t
                    )
                    mr_prev_emb = macro_radio_bus.latched_emb
                    mr_prev_code = macro_radio_bus.latched_code
                    skip_mr_tx = (t_idx % MACRO_RADIO_INTERVAL) != 0

                slam_raw_c = getattr(obs, "slam_obs", None)
                slam_t = (
                    torch.from_numpy(
                        _gather_split_team_array(slam_raw_c, n_blue, n_red, ts, copy=True, dtype=np.float32)
                    )
                    .to(device)
                    .reshape(n_env_tot * ts, *slam_raw_c.shape[2:])
                    if (use_slam and slam_raw_c is not None)
                    else None
                )
                cm_raw_c = getattr(obs, "callout_mask", None)
                cm_act_t = (
                    torch.from_numpy(
                        _gather_split_team_array(np.asarray(cm_raw_c), n_blue, n_red, ts) != 0
                    )
                    .to(device=device, dtype=torch.bool)
                    .reshape(n_env_tot * ts, -1)
                    if (
                        any_comms_active
                        and cm_raw_c is not None
                        and bool(getattr(agent, "use_callout_head", False))
                    )
                    else None
                )
                act_extra_c: dict[str, Any] = {}
                if cm_act_t is not None:
                    act_extra_c["callout_mask"] = cm_act_t
                if use_macro_radio and macro_radio_bus is not None:
                    act_extra_c["macro_radio_prev_emb"] = mr_prev_emb
                    act_extra_c["macro_radio_prev_code"] = mr_prev_code
                    act_extra_c["macro_radio_mask"] = mr_mask
                    act_extra_c["skip_macro_radio_tx"] = skip_mr_tx
                out = agent.act(
                    so, ro, tk, tm, rc_ag_t,
                    state=state, deterministic=False, return_beliefs=False,
                    radio_prev_emb=radio_prev_emb, radio_mask=radio_mask,
                    nav_obs=nav_t,
                    slam_obs=slam_t,
                    team_size=ts,
                    env_dims=ed_ag_c,
                    **_km_agent_kwargs(
                        agent, device, env, km_caches_c, team=learner_teams_arr, team_size=ts
                    ),
                    **_gather_split_modal_obs(obs, agent, n_blue, n_red, ts, device),
                    **act_extra_c,
                )
                state = out["state"]
                if (
                    use_radio
                    and radio_bus is not None
                    and "radio_z_q" in out
                    and rx_xy is not None
                    and rx_alive is not None
                ):
                    radio_bus = RadioChannel.advance_state(
                        radio_bus,
                        out["radio_z_q"].view(n_env_tot, ts, -1),
                        out["radio_code_ids"].view(n_env_tot, ts),
                        rx_xy,
                        rx_alive,
                        rx_team,
                    )
                if use_macro_radio and macro_radio_bus is not None and rx_xy is not None and rx_alive is not None:
                    mr_tx_emb = out["macro_radio_z_q"].view(n_env_tot, ts, -1) if "macro_radio_z_q" in out else macro_radio_bus.latched_emb
                    mr_tx_code = out["macro_radio_code_ids"].view(n_env_tot, ts) if "macro_radio_code_ids" in out else macro_radio_bus.latched_code
                    macro_radio_bus = MacroRadioChannel.advance_state(
                        macro_radio_bus, mr_tx_emb, mr_tx_code, rx_xy, rx_alive, rx_team, interval=MACRO_RADIO_INTERVAL
                    )

                cols_pack: list[torch.Tensor] = [out["sim_move_dir"], out["aim_delta"], out["stance_act"]]
                has_callout_act = call_all is not None and out.get("callout_act") is not None
                if has_callout_act:
                    cols_pack.append(out["callout_act"])
                sync_arr = act_packer.enqueue(cols_pack, n_env_tot, ts)

                h_now = out["h_t"].float().view(n_env_tot, ts, -1)
                so_now = so.float().view(n_env_tot, ts, -1)
                z_soc_now = torch.cat([out["z_team"].float(), out["z_opp"].float()], dim=-1).view(n_env_tot, ts, -1)
                alive_now_t = torch.from_numpy(alive_now_np).to(device)
                al_m = alive_now_t.unsqueeze(-1)
                if last_alive_h is None or last_alive_self is None or last_alive_z_social is None:
                    last_alive_h = h_now.clone()
                    last_alive_self = so_now.clone()
                    last_alive_z_social = z_soc_now.clone()
                    h_buf = torch.empty((max_T, n_env_tot, ts, last_alive_h.shape[-1]), dtype=torch.float32, device=store_dev)
                    self_buf = torch.empty((max_T, n_env_tot, ts, last_alive_self.shape[-1]), dtype=torch.float32, device=store_dev)
                    zsoc_buf = torch.empty((max_T, n_env_tot, ts, last_alive_z_social.shape[-1]), dtype=torch.float32, device=store_dev)
                else:
                    last_alive_h = torch.where(al_m, h_now, last_alive_h)
                    last_alive_self = torch.where(al_m, so_now, last_alive_self)
                    last_alive_z_social = torch.where(al_m, z_soc_now, last_alive_z_social)

                if critic_macro_dim > 0:
                    m_parts: list[torch.Tensor] = []
                    if agent_use_mm:
                        zm_raw = out.get("z_macro")
                        m_parts.append(
                            zm_raw.detach().float().view(n_env_tot, ts, -1)
                            if zm_raw is not None
                            else torch.zeros((n_env_tot, ts, agent_macro_dim), dtype=torch.float32, device=device)
                        )
                    if agent_use_mgr:
                        mo_raw = out.get("macro_option")
                        m_parts.append(
                            F.one_hot(mo_raw.long().clamp(0, MACRO_NUM_OPTIONS - 1), MACRO_NUM_OPTIONS)
                            .to(torch.float32)
                            .view(n_env_tot, ts, MACRO_NUM_OPTIONS)
                            if mo_raw is not None
                            else torch.zeros((n_env_tot, ts, MACRO_NUM_OPTIONS), dtype=torch.float32, device=device)
                        )
                    mc_now = (
                        torch.zeros((n_env_tot, ts, 0), dtype=torch.float32, device=device)
                        if not m_parts
                        else (m_parts[0] if len(m_parts) == 1 else torch.cat(m_parts, dim=-1))
                    )
                    mc_dim = int(mc_now.shape[-1])
                    if mc_dim != critic_macro_dim:
                        # Match src/free_defuse_probe.py: zero-pad only the removed 22-dim subgoal tail.
                        if critic_macro_dim - mc_dim == 22:
                            mc_now = F.pad(mc_now, (0, 22))
                        else:
                            raise RuntimeError(
                                f"macro_ctx width {mc_dim} != critic macro_ctx_dim {critic_macro_dim}"
                            )
                    if last_alive_macro_ctx is None:
                        last_alive_macro_ctx = mc_now.clone()
                        mc_buf = torch.empty((max_T, n_env_tot, ts, critic_macro_dim), dtype=torch.float32, device=store_dev)
                    else:
                        last_alive_macro_ctx = torch.where(al_m, mc_now, last_alive_macro_ctx)
                    assert mc_buf is not None
                    mc_buf[t_idx].copy_(last_alive_macro_ctx)

                gs_buf[t_idx] = obs.global_state
                active_buf[t_idx] = ~done
                alive_buf[t_idx] = alive_now_np
                assert h_buf is not None and self_buf is not None and zsoc_buf is not None
                h_buf[t_idx].copy_(last_alive_h)
                self_buf[t_idx].copy_(last_alive_self)
                zsoc_buf[t_idx].copy_(last_alive_z_social)
                if use_armed_nav and nav_t is not None:
                    anav_t = armed_relative_nav_features(so_now, nav_t.float().view(n_env_tot, ts, -1))
                    if anav_buf is None:
                        anav_buf = torch.empty((max_T, n_env_tot, ts, anav_t.shape[-1]), dtype=torch.float32, device=store_dev)
                    anav_buf[t_idx].copy_(anav_t)

                if call_all is not None:
                    call_all.fill(0)
                for opp_b, b_sl, opp_team in bots_inst:
                    if bool(done[b_sl].all()):
                        continue
                    om, oa, os_ = opp_b.act_batch(_slice_batch_obs(obs, b_sl), team=opp_team, team_size=ts)
                    o_lo = 0 if opp_team == 0 else ts
                    o_hi = o_lo + ts
                    move[b_sl, o_lo:o_hi] = om
                    aim[b_sl, o_lo:o_hi] = oa
                    act[b_sl, o_lo:o_hi] = os_
                    if call_all is not None:
                        oc = getattr(opp_b, "last_callouts", None)
                        if oc is not None:
                            call_all[b_sl, o_lo:o_hi] = oc

                packed_np = act_packer.finish(sync_arr)
                if n_blue > 0:
                    move[:n_blue, :ts] = packed_np[:n_blue, :, 0]
                    aim[:n_blue, :ts] = packed_np[:n_blue, :, 1]
                    act[:n_blue, :ts] = packed_np[:n_blue, :, 2]
                    if has_callout_act and call_all is not None:
                        call_all[:n_blue, :ts] = packed_np[:n_blue, :, 3]
                if n_red > 0:
                    move[n_blue:, ts:n_act] = packed_np[n_blue:, :, 0]
                    aim[n_blue:, ts:n_act] = packed_np[n_blue:, :, 1]
                    act[n_blue:, ts:n_act] = packed_np[n_blue:, :, 2]
                    if has_callout_act and call_all is not None:
                        call_all[n_blue:, ts:n_act] = packed_np[n_blue:, :, 3]

                if call_all is not None:
                    obs, rew, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
                else:
                    obs, rew, d = env.step(move, aim, act, auto_reset=False)
                rew_buf[t_idx] = _gather_split_team_array(rew, n_blue, n_red, ts, dtype=np.float32)

                n_ticks_run = t_idx + 1
                done |= d.astype(bool)
                if done.all():
                    break

            # A round still running here has no terminal reward: its Monte Carlo
            # return would be wrong, so drop all of its samples.
            n_unfinished_total = int((~done).sum())
            if n_ticks_run > 0:
                act_arr = active_buf[:n_ticks_run] & done[None, :]
                alv_arr = alive_buf[:n_ticks_run]
                r_arr = rew_buf[:n_ticks_run].astype(np.float64)

                g_arr = np.zeros_like(r_arr, dtype=np.float64)
                running = np.zeros((n_env_tot, ts, NUM_REW_COMPS), dtype=np.float64)
                for t_rev in range(n_ticks_run - 1, -1, -1):
                    am = act_arr[t_rev][:, None, None].astype(np.float64)
                    running = am * (r_arr[t_rev] + gamma_bc * running)
                    g_arr[t_rev] = running

                ct_all, ce_all = np.nonzero(act_arr)
                if ct_all.size > 0:
                    assert h_buf is not None and self_buf is not None and zsoc_buf is not None
                    chunk_envs = max(1, 16384 // max(ts, 1))
                    h_chunks: list[np.ndarray] = []
                    for lo in range(0, int(ct_all.size), chunk_envs):
                        hi = min(int(ct_all.size), lo + chunk_envs)
                        ct = ct_all[lo:hi]
                        ce = ce_all[lo:hi]
                        cb = int(ct.size)
                        ct_t = torch.from_numpy(ct).to(device=store_dev, dtype=torch.long)
                        ce_t = torch.from_numpy(ce).to(device=store_dev, dtype=torch.long)
                        h_c = h_buf[ct_t, ce_t].to(device)
                        self_c = self_buf[ct_t, ce_t].to(device)
                        zsoc_c = zsoc_buf[ct_t, ce_t].to(device)
                        mc_c = mc_buf[ct_t, ce_t].to(device) if mc_buf is not None else None
                        anav_c = anav_buf[ct_t, ce_t].to(device) if anav_buf is not None else None
                        al_c = (
                            torch.from_numpy(alv_arr[ct, ce])
                            .to(device=device, dtype=torch.float32)
                            .unsqueeze(-1)
                        )
                        gs_c = torch.from_numpy(gs_buf[ct, ce]).to(device).unsqueeze(1).expand(cb, ts, -1)
                        rc_c = rc_env_t[torch.from_numpy(ce).to(device)].unsqueeze(1).expand(cb, ts, -1)
                        cm_c = (
                            torch.from_numpy(cm_buf[ct, ce]).to(device).unsqueeze(1).expand(cb, ts, -1)
                            if cm_buf is not None
                            else None
                        )
                        v_c = critic(
                            gs_c,
                            h_c,
                            rc_c,
                            self_obs=self_c,
                            alive_now=al_c,
                            z_social=zsoc_c,
                            critic_map_feats=cm_c,
                            armed_nav_feats=anav_c,
                            macro_ctx=mc_c,
                        ).float()
                        h_chunks.append(v_c.cpu().numpy().reshape(-1, NUM_REW_COMPS))
                    all_v_list.append(np.concatenate(h_chunks, axis=0).astype(np.float64, copy=False))
                    all_g_list.append(g_arr[act_arr].reshape(-1, NUM_REW_COMPS))
                    all_alv_list.append(alv_arr[act_arr].reshape(-1))
                    all_tick_list.append(np.broadcast_to(ct_all[:, None], (int(ct_all.size), ts)).reshape(-1).astype(np.int32))
        finally:
            env.close()

        def _ev(pred: np.ndarray, target: np.ndarray) -> float:
            if pred.size < 2:
                return 0.0
            var_y = float(np.var(target))
            if var_y <= 1e-12:
                return 0.0
            return float(1.0 - np.var(target - pred) / var_y)

        if all_v_list:
            all_v = np.concatenate(all_v_list, axis=0)
            all_g = np.concatenate(all_g_list, axis=0)
            all_alv = np.concatenate(all_alv_list, axis=0)
            all_ticks = np.concatenate(all_tick_list, axis=0)
        else:
            all_v = np.zeros((0, NUM_REW_COMPS), dtype=np.float64)
            all_g = np.zeros((0, NUM_REW_COMPS), dtype=np.float64)
            all_alv = np.zeros((0,), dtype=bool)
            all_ticks = np.zeros((0,), dtype=np.int32)

        mid_mask = (all_ticks >= 100) & (all_ticks <= 250)
        w = np.asarray(DEFAULT_REWARD_WEIGHTS, dtype=np.float64)
        ev_dict: dict[str, float] = {
            "round_win": _ev(all_v[:, 0], all_g[:, 0]),
            "round_win_alive": _ev(all_v[all_alv, 0], all_g[all_alv, 0]),
            "site_prog": _ev(all_v[:, 1], all_g[:, 1]),
            "plant_defuse": _ev(all_v[:, 2], all_g[:, 2]),
            "anti_stall": _ev(all_v[:, 3], all_g[:, 3]),
            "utility": _ev(all_v[all_alv, 4], all_g[all_alv, 4]),
            "combat": _ev(all_v[all_alv, 5], all_g[all_alv, 5]),
            "weighted": _ev(all_v @ w, all_g @ w),
        }
        ev_rw_100_250t = _ev(all_v[mid_mask, 0], all_g[mid_mask, 0])
        return {
            "enabled": True,
            "critic_version": int(getattr(critic, "critic_version", 1)),
            "use_value_norm": bool(getattr(critic, "use_value_norm", False)),
            "gamma_vec": [round(float(x), 6) for x in gamma_vec_f64.tolist()],
            "n_episodes": int(n_blue + n_red),
            "map_pool": str(map_pool or "classic"),
            "map_id": map_id,
            "map_ids": sorted(played_map_ids),
            "round_horizon": "natural",
            "n_unfinished": int(n_unfinished_total),
            "n_samples": int(all_v.shape[0]),
            "n_alive_samples": int(all_alv.sum()),
            "n_mid_100_250t_samples": int(mid_mask.sum()),
            "ev_round_win": ev_dict["round_win"],
            "ev_round_win_alive": ev_dict["round_win_alive"],
            "ev_round_win_100_250t": ev_rw_100_250t,
            "explained_variance": ev_dict,
        }
    finally:
        agent.train(was_agent_training)
        critic.train(was_critic_training)


def _critic_map_label(c: dict[str, Any]) -> str:
    """Summary-line label for the maps a critic/jepa/radio/voice report was measured on."""
    if c.get("map_id") is not None:
        return f"map={c['map_id']}"
    return f"pool={c.get('map_pool', 'classic')}"


def _binary_entropy_bits(p: float) -> float:
    """Binary Shannon entropy H(p, 1-p) in bits (range [0.0, 1.0])."""
    if p <= 0.0 or p >= 1.0 or not math.isfinite(p):
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def _run_strategy_rollout(
    learner_or_name: Any,
    opp_name: str,
    learner_team: int,
    device: torch.device,
    seed: int,
    n_episodes: int,
    *,
    preset_id: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 750,
    reset_every_ticks: int | None = None,
) -> dict[str, Any]:
    """Run one side-fixed CRN rollout collecting strategic site/split/switch/retake metrics."""
    _assert_no_human_cont_aim(rule_flags_or)
    n_ep = max(1, int(n_episodes))
    rng = np.random.default_rng(seed)
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    specs = []
    for i in range(n_ep):
        sp = preset_mutator(
            preset_id=preset_id,
            map_seed=int(rng.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
        if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
            sp.max_ticks = int(max_ticks)
        specs.append(sp)

    strat_vr = _spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE)
    l_pol = make_policy(
        learner_or_name,
        device,
        seed + 10,
        temperature=temperature,
        deterministic=deterministic,
        compile_agent=compile_agent,
        vision_range=strat_vr,
    )
    o_pol = make_bot(opp_name, seed=seed + 20, vision_range=strat_vr)
    use_nav = bool(
        _needs_nav_obs(learner_or_name)
        or _bot_needs_nav_obs(l_pol)
        or _bot_needs_nav_obs(o_pol)
    )
    use_slam = bool(getattr(learner_or_name, "use_slam_obs", False))
    use_aud, use_vis = _multimodal_obs_flags([learner_or_name])
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
    env = TactiSwarmVecEnv(
        n_envs=n_ep,
        preset_id=preset_id,
        seed=seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=use_nav,
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=use_slam,
        include_callout_mask=any_comms_active,
    )
    try:
        ts = env.team_size
        n_act = 2 * ts
        obs = env.reset(seeds=int(seed) * 1000 + 1)
        if hasattr(l_pol, "reset"):
            l_pol.reset(n_envs=n_ep, team_size=ts)
        if hasattr(o_pol, "reset"):
            o_pol.reset(n_envs=n_ep, team_size=ts)
        _seed_everything(seed)

        raw_sites_a = np.zeros((n_ep, 2), dtype=np.float64)
        raw_sites_b = np.zeros((n_ep, 2), dtype=np.float64)
        raw_site_r_a = np.full((n_ep,), 4.5, dtype=np.float64)
        raw_site_r_b = np.full((n_ep,), 4.5, dtype=np.float64)
        for e in range(n_ep):
            raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
            raw_sites_a[e] = (float(raw.site_a_x), float(raw.site_a_y))
            raw_sites_b[e] = (float(raw.site_b_x), float(raw.site_b_y))
            raw_site_r_a[e] = float(raw.site_a_r)
            raw_site_r_b[e] = float(raw.site_b_r)

        init_b_pos = obs.self_obs[:, :ts, 0:2].astype(np.float64) * float(OBS_POS_SCALE)
        init_b_cx = init_b_pos[:, :, 0].mean(axis=1)
        init_b_cy = init_b_pos[:, :, 1].mean(axis=1)
        d_spawn_a = np.hypot(init_b_cx - raw_sites_a[:, 0], init_b_cy - raw_sites_a[:, 1])
        d_spawn_b = np.hypot(init_b_cx - raw_sites_b[:, 0], init_b_cy - raw_sites_b[:, 1])
        near_site = (d_spawn_b < d_spawn_a).astype(np.int8)

        done = np.zeros(n_ep, dtype=bool)
        winners = np.full(n_ep, -1, dtype=np.int64)
        end_tick = np.zeros(n_ep, dtype=np.int64)
        armed_site = np.zeros(n_ep, dtype=np.int8)
        defused = np.zeros(n_ep, dtype=bool)

        blue_split_ticks = np.zeros(n_ep, dtype=np.int32)
        blue_first_commit_site = np.full(n_ep, -1, dtype=np.int8)
        blue_switched_site = np.zeros(n_ep, dtype=bool)

        red_preplant_split_ticks = 0
        red_preplant_elig_ticks = 0
        red_entered_armed = np.zeros(n_ep, dtype=bool)

        move = np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_ep, MAX_AGENTS), 3, dtype=np.uint8)
        act = np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )

        km_caches_mem: dict[int, StaticBlueprintCache] = {}
        for t in range(round_loop_ticks(specs)):
            if (
                reset_every_ticks is not None
                and reset_every_ticks > 0
                and t > 0
                and (t % int(reset_every_ticks) == 0)
                and isinstance(l_pol, SquadPolicyWrapper)
            ):
                l_pol.reset(n_envs=n_ep, team_size=ts)

            live = ~done
            so_all = obs.self_obs[:, :n_act]
            pos_x = so_all[:, :, 0].astype(np.float64) * float(OBS_POS_SCALE)
            pos_y = so_all[:, :, 1].astype(np.float64) * float(OBS_POS_SCALE)
            alive_all = so_all[:, :, 8] > 0.5
            armed_a_e = (obs.global_state[:, 7] > 0.5) & live
            armed_b_e = (obs.global_state[:, 8] > 0.5) & live
            any_armed_e = armed_a_e | armed_b_e
            if bool(armed_a_e.any()):
                armed_site[armed_a_e & (armed_site == 0)] = 1
            if bool(armed_b_e.any()):
                armed_site[armed_b_e & (armed_site == 0)] = 2

            preplant_live = live & (~any_armed_e)
            if learner_team == 0 and bool(preplant_live.any()):
                bx = pos_x[:, :ts]
                by = pos_y[:, :ts]
                bal = alive_all[:, :ts]
                da = np.hypot(bx - raw_sites_a[:, None, 0], by - raw_sites_a[:, None, 1])
                db = np.hypot(bx - raw_sites_b[:, None, 0], by - raw_sites_b[:, None, 1])
                near_a_ag = bal & (da <= db)
                near_b_ag = bal & (db < da)
                has_both = near_a_ag.any(axis=1) & near_b_ag.any(axis=1)
                bs_sp, bs_val = compute_team_spatial_spread(
                    so_all[:, :ts, 0:2] * float(OBS_POS_SCALE), bal
                )
                split_now = preplant_live & has_both & bs_val & (bs_sp >= 12.0)
                blue_split_ticks += split_now.astype(np.int32)

                n_bal = bal.sum(axis=1)
                valid_c = preplant_live & (n_bal >= 1)
                if bool(valid_c.any()):
                    cx = np.where(bal, bx, 0.0).sum(axis=1) / np.maximum(n_bal, 1)
                    cy = np.where(bal, by, 0.0).sum(axis=1) / np.maximum(n_bal, 1)
                    adv = np.hypot(cx - init_b_cx, cy - init_b_cy)
                    cda = np.hypot(cx - raw_sites_a[:, 0], cy - raw_sites_a[:, 1])
                    cdb = np.hypot(cx - raw_sites_b[:, 0], cy - raw_sites_b[:, 1])
                    cur_s = np.where(cdb < cda, np.int8(1), np.int8(0))
                    committed = valid_c & (adv >= 12.0) & (np.abs(cda - cdb) >= 4.0)
                    first_mask = committed & (blue_first_commit_site < 0)
                    blue_first_commit_site[first_mask] = cur_s[first_mask]
                    sw_mask = committed & (blue_first_commit_site >= 0) & (cur_s != blue_first_commit_site)
                    blue_switched_site |= sw_mask

            if learner_team == 1:
                rx = pos_x[:, ts:n_act]
                ry = pos_y[:, ts:n_act]
                ral = alive_all[:, ts:n_act]
                rda = np.hypot(rx - raw_sites_a[:, None, 0], ry - raw_sites_a[:, None, 1])
                rdb = np.hypot(rx - raw_sites_b[:, None, 0], ry - raw_sites_b[:, None, 1])
                if bool(preplant_live.any()):
                    r_cnt = ral.sum(axis=1)
                    elig = preplant_live & (r_cnt >= 2)
                    if bool(elig.any()):
                        r_both = (ral & (rda <= rdb)).any(axis=1) & (ral & (rdb < rda)).any(axis=1)
                        red_preplant_elig_ticks += int(elig.sum())
                        red_preplant_split_ticks += int((elig & r_both).sum())
                if bool(any_armed_e.any()):
                    d_arm = np.where(armed_b_e[:, None], rdb, rda)
                    r_arm = np.where(armed_b_e, raw_site_r_b, raw_site_r_a)[:, None]
                    entered = any_armed_e & (ral & (d_arm <= r_arm)).any(axis=1)
                    red_entered_armed |= entered

            if learner_team == 0:
                bm, ba, bs_ = l_pol.act_batch(
                    obs, team=0, team_size=ts, **_km_call_kwargs(l_pol, env, km_caches_mem, team=0, team_size=ts)
                )
                rm, ra, rs_ = o_pol.act_batch(
                    obs, team=1, team_size=ts, **_km_call_kwargs(o_pol, env, km_caches_mem, team=1, team_size=ts)
                )
            else:
                bm, ba, bs_ = o_pol.act_batch(
                    obs, team=0, team_size=ts, **_km_call_kwargs(o_pol, env, km_caches_mem, team=0, team_size=ts)
                )
                rm, ra, rs_ = l_pol.act_batch(
                    obs, team=1, team_size=ts, **_km_call_kwargs(l_pol, env, km_caches_mem, team=1, team_size=ts)
                )

            move[:, :ts], aim[:, :ts], act[:, :ts] = bm, ba, bs_
            move[:, ts:n_act], aim[:, ts:n_act], act[:, ts:n_act] = rm, ra, rs_
            if call_all is not None:
                if learner_team == 0:
                    bc = getattr(l_pol, "last_callouts", None)
                    rc = getattr(o_pol, "last_callouts", None)
                else:
                    bc = getattr(o_pol, "last_callouts", None)
                    rc = getattr(l_pol, "last_callouts", None)
                call_all[:, :ts] = bc if bc is not None else 0
                call_all[:, ts:n_act] = rc if rc is not None else 0
                obs, _, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
            else:
                obs, _, d = env.step(move, aim, act, auto_reset=False)
            newly = d.astype(bool) & (~done)
            for e in np.flatnonzero(newly):
                st = env.get_stats(int(e))
                winners[e] = int(st.winner)
                end_tick[e] = t + 1
                if int(st.armed_site) in (1, 2):
                    armed_site[e] = int(st.armed_site)
                if int(st.defused) > 0:
                    defused[e] = True
            done |= newly
            if done.all():
                break

        learner_wins = (winners == int(learner_team)).astype(np.int8)
        n_armed_a = int((armed_site == 1).sum())
        n_armed_b = int((armed_site == 2).sum())
        n_armed = n_armed_a + n_armed_b
        armed_mask = armed_site > 0
        armed_is_b = armed_site == 2
        n_armed_near = int((armed_mask & (armed_is_b == (near_site == 1))).sum())
        n_armed_far = n_armed - n_armed_near
        near_share = (n_armed_near / n_armed) if n_armed > 0 else 0.5
        site_a_share = (n_armed_a / n_armed) if n_armed > 0 else 0.5
        site_b_share = (n_armed_b / n_armed) if n_armed > 0 else 0.5

        blue_split_or_switch = (blue_split_ticks >= 15) | blue_switched_site
        wr = float(learner_wins.mean())
        wr_lo, wr_hi = wilson_interval(float(learner_wins.sum()), n_ep)
        near_lo, near_hi = wilson_interval(float(n_armed_near), n_armed) if n_armed > 0 else (0.0, 1.0)
        a_lo, a_hi = wilson_interval(float(n_armed_a), n_armed) if n_armed > 0 else (0.0, 1.0)
        b_lo, b_hi = wilson_interval(float(n_armed_b), n_armed) if n_armed > 0 else (0.0, 1.0)

        return {
            "n_episodes": n_ep,
            "round_horizon": "natural",
            "n_unfinished": int((~done).sum()),
            "max_end_tick": int(end_tick.max()) if n_ep > 0 else 0,
            "win_rate": wr,
            "win_rate_ci95": [wr_lo, wr_hi],
            "paired_wins": learner_wins,
            "arm_rate": float(n_armed / n_ep),
            "n_armed": n_armed,
            "armed_a": n_armed_a,
            "armed_b": n_armed_b,
            "armed_near": n_armed_near,
            "armed_far": n_armed_far,
            "near_site_share": float(near_share),
            "near_site_share_ci95": [near_lo, near_hi],
            "site_a_share": float(site_a_share),
            "site_a_share_ci95": [a_lo, a_hi],
            "site_b_share": float(site_b_share),
            "site_b_share_ci95": [b_lo, b_hi],
            "site_entropy_near_far_bits": _binary_entropy_bits(near_share) if n_armed > 0 else 0.0,
            "site_entropy_ab_bits": _binary_entropy_bits(site_a_share) if n_armed > 0 else 0.0,
            "blue_split_or_switch_rate": float(blue_split_or_switch.mean()),
            "red_preplant_split_frac": (
                float(red_preplant_split_ticks / red_preplant_elig_ticks)
                if red_preplant_elig_ticks > 0
                else 0.0
            ),
            "red_postplant_entered_site_rate": (
                float((red_entered_armed & armed_mask).sum() / n_armed) if n_armed > 0 else 0.0
            ),
            "red_defuse_rate": (float((defused & armed_mask).sum() / n_armed) if n_armed > 0 else 0.0),
        }
    finally:
        env.close()


def _sync_probe_nav_cache(env: TactiSwarmVecEnv) -> None:
    """Sync ``env._static_tiles`` and ``env._site_bfs`` directly from live probe ``raw.tiles`` & sites.

    Avoids ``ts_batch_compute_static_nav_cache`` regenerating Map-0 Outpost over the custom probe arena.
    """
    if env._static_tiles is None:
        env._static_tiles = np.zeros((env.n_envs, MAP_H, MAP_W), dtype=np.uint8)
    for e in range(env.n_envs):
        raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
        env._static_tiles[e] = np.ctypeslib.as_array(raw.tiles).reshape(MAP_H, MAP_W)
    env._site_bfs_dirty.fill(1)
    env._any_bfs_dirty = True
    env.ensure_site_bfs()
    env._static_tiles_dirty.fill(0)
    env._any_static_tiles_dirty = False
    if hasattr(env, "invalidate_static_blueprint_cache"):
        env.invalidate_static_blueprint_cache()


def _configure_memory_probe_arena(
    env: TactiSwarmVecEnv,
    stack_is_b: np.ndarray,
    phase: str,
) -> None:
    """Mutate C99 tiles/agents in-place for the deterministic >10 s occlusion memory probe."""
    n_ep = env.n_envs
    ts = env.team_size
    blue_y = np.linspace(28.0, 36.0, ts)
    for e in range(n_ep):
        raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
        tiles_arr = np.ctypeslib.as_array(raw.tiles).reshape(MAP_H, MAP_W)
        is_b = bool(stack_is_b[e])
        if phase == "init":
            tiles_arr[:, :] = TILE_EMPTY
            tiles_arr[0, :] = TILE_WALL
            tiles_arr[MAP_H - 1, :] = TILE_WALL
            tiles_arr[:, 0] = TILE_WALL
            tiles_arr[:, MAP_W - 1] = TILE_WALL
            tiles_arr[1 : MAP_H - 1, 30] = TILE_WALL
            # Exact Y=32.0 symmetric cage: wall rows 23 and 40 => open floor y in [24.0, 40.0)
            tiles_arr[23:41, 19] = TILE_WALL
            tiles_arr[23, 19:31] = TILE_WALL
            tiles_arr[40, 19:31] = TILE_WALL
            raw.site_a_x = 50.0
            raw.site_a_y = 12.5
            raw.site_a_r = 4.5
            raw.site_b_x = 50.0
            raw.site_b_y = 51.5
            raw.site_b_r = 4.5
            # Exact mirror around y=32.0: row r <-> 63-r (9..15 <-> 48..54; centers 12.5 <-> 51.5)
            tiles_arr[9:16, 47:54] = TILE_SITE_A
            tiles_arr[48:55, 47:54] = TILE_SITE_B
            for i in range(ts):
                ag = raw.agents[i]
                ag.x = 24.0
                ag.y = float(blue_y[i])
                ag.vx = 0.0
                ag.vy = 0.0
                ag.aim_rad = 0.0
                ag.fire_cd = 6
                ag.smoke_cd = 10
                ag.ping_cd = 20
                for k in range(12):
                    ag.mem_enemy_age[k] = 0xFFFF
            # Exact reflection y <-> 64.0 - y around y=32.0
            stack_ys = [35.0, 36.5, 38.0, 39.5] if is_b else [29.0, 27.5, 26.0, 24.5]
            weak_y = 12.5 if is_b else 51.5
            for j in range(ts):
                ag = raw.agents[ts + j]
                if j == 0:
                    ag.x = 50.0
                    ag.y = weak_y
                else:
                    ag.x = 37.5
                    ag.y = float(stack_ys[(j - 1) % len(stack_ys)])
                ag.vx = 0.0
                ag.vy = 0.0
                ag.aim_rad = math.pi
                ag.fire_cd = 6
                ag.smoke_cd = 10
                ag.ping_cd = 20
            for k in range(len(raw.sounds)):
                raw.sounds[k].active = 0
            for k in range(len(raw.pings)):
                raw.pings[k].active = 0
            raw.map_dirty = 1
        elif phase == "reveal":
            tiles_arr[24:40, 30] = TILE_LOW_COVER
            for i in range(ts):
                raw.agents[i].aim_rad = 0.0
                raw.agents[i].blind_ticks = 0
            raw.map_dirty = 1
        elif phase == "occlude":
            tiles_arr[24:40, 30] = TILE_WALL
            stack_y = 51.5 if is_b else 12.5
            weak_y = 12.5 if is_b else 51.5
            offsets = [(-2.5, -1.5), (-2.5, 1.5), (2.5, -1.5), (2.5, 1.5)]
            for j in range(ts):
                ag = raw.agents[ts + j]
                if j == 0:
                    ag.x = 50.0
                    ag.y = weak_y
                else:
                    ox, oy = offsets[(j - 1) % len(offsets)]
                    ag.x = 50.0 + ox
                    ag.y = stack_y + oy
                ag.vx = 0.0
                ag.vy = 0.0
                ag.aim_rad = math.pi
                ag.fire_cd = 6
                ag.smoke_cd = 10
                ag.ping_cd = 20
            for k in range(len(raw.sounds)):
                raw.sounds[k].active = 0
            for k in range(len(raw.pings)):
                raw.pings[k].active = 0
            raw.map_dirty = 1
        elif phase == "commit":
            # Exact mirror exits & north/south commit gates (rows 10..16 <-> 47..53)
            tiles_arr[23, 21:29] = TILE_EMPTY
            tiles_arr[40, 21:29] = TILE_EMPTY
            tiles_arr[10:17, 30] = TILE_EMPTY
            tiles_arr[47:54, 30] = TILE_EMPTY
            # Re-center Blue symmetrically at commit so physical cage pose cannot leak reveal past reset
            for i in range(ts):
                ag = raw.agents[i]
                ag.x = 24.0
                ag.y = float(blue_y[i])
                ag.vx = 0.0
                ag.vy = 0.0
                ag.aim_rad = 0.0
            for i in range(2 * ts):
                raw.agents[i].fire_cd = 0
                raw.agents[i].smoke_cd = 0
                raw.agents[i].ping_cd = 0
            for k in range(len(raw.sounds)):
                raw.sounds[k].active = 0
            for k in range(len(raw.pings)):
                raw.pings[k].active = 0
            raw.map_dirty = 1


def eval_memory_probe(
    learner_or_name: Any,
    device: torch.device,
    seed: int,
    n_episodes: int = 32,
    *,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 700,
    rule_flags_clear: int = 0,
) -> dict[str, Any]:
    """Deterministic C99 >10 s occlusion memory probe (RFC Phase 4 Slice 4.0)."""
    n_ep = max(2, (int(n_episodes) // 2) * 2)
    reveal_start = 10
    reveal_end = 30
    commit_tick = 256
    occlusion_ticks = commit_tick - (reveal_end + 1)
    eff_max_ticks = max(int(max_ticks), commit_tick + 250)
    stack_is_b = (np.arange(n_ep) % 2) == 1
    use_nav = _needs_nav_obs(learner_or_name)
    use_slam = bool(getattr(learner_or_name, "use_slam_obs", False))
    use_aud, use_vis = _multimodal_obs_flags([learner_or_name])
    agent_rf = agent_env_rule_flags(learner_or_name)

    def _run_arm(reset_at_commit: bool) -> dict[str, Any]:
        specs = []
        for i in range(n_ep):
            sp = preset_mutator(
                preset_id=0,
                map_seed=int(seed) * 1000 + 500 + (i // 2),
                map_id=0,
                map_select=MAP_SELECT_EXPLICIT,
            )
            _apply_rule_flags(sp, int(RULE_BALANCED_SPAWNS) | agent_rf, rule_flags_clear)
            sp.max_ticks = eff_max_ticks
            specs.append(sp)
        arm_vr = _spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE)
        b_pol = make_policy(
            learner_or_name,
            device,
            seed + 301,
            temperature=temperature,
            deterministic=deterministic,
            compile_agent=compile_agent,
            vision_range=arm_vr,
        )
        red_a = make_bot("eval_stack_a", seed=seed + 401, vision_range=arm_vr)
        red_b = make_bot("eval_stack_b", seed=seed + 402, vision_range=arm_vr)
        any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
        env = TactiSwarmVecEnv(
            n_envs=n_ep,
            preset_id=0,
            seed=seed + 777,
            auto_reset=False,
            specs=specs,
            include_nav_obs=bool(
                use_nav
                or _bot_needs_nav_obs(b_pol)
                or _bot_needs_nav_obs(red_a)
                or _bot_needs_nav_obs(red_b)
            ),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_active,
        )
        try:
            ts = env.team_size
            n_act = 2 * ts
            obs = env.reset(seeds=int(seed) * 1000 + 777)
            _configure_memory_probe_arena(env, stack_is_b, "init")
            _sync_probe_nav_cache(env)
            obs = env.observe()

            if hasattr(b_pol, "reset"):
                b_pol.reset(n_envs=n_ep, team_size=ts)
            red_a.reset(n_envs=n_ep, team_size=ts)
            red_b.reset(n_envs=n_ep, team_size=ts)
            _seed_everything(seed + 777)

            done = np.zeros(n_ep, dtype=bool)
            winners = np.full(n_ep, -1, dtype=np.int64)
            saw_reveal = np.zeros(n_ep, dtype=bool)
            commit_site = np.full(n_ep, -1, dtype=np.int8)
            max_enemy_tokens_at_commit = 0

            move = np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8)
            aim = np.full((n_ep, MAX_AGENTS), 3, dtype=np.uint8)
            act = np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8)
            call_all: np.ndarray | None = (
                np.zeros((n_ep, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
            )
            even_idx = np.flatnonzero(~stack_is_b)
            odd_idx = np.flatnonzero(stack_is_b)

            km_caches_mp: dict[int, StaticBlueprintCache] = {}
            for t in range(round_loop_ticks(specs)):
                if t == reveal_start:
                    _configure_memory_probe_arena(env, stack_is_b, "reveal")
                    _sync_probe_nav_cache(env)
                    obs = env.observe()
                elif t == reveal_end + 1:
                    _configure_memory_probe_arena(env, stack_is_b, "occlude")
                    _sync_probe_nav_cache(env)
                    obs = env.observe()
                elif t == commit_tick:
                    if reset_at_commit and hasattr(b_pol, "reset"):
                        b_pol.reset(n_envs=n_ep, team_size=ts)
                    if reset_at_commit and use_slam:
                        blue_agent_mask = np.zeros(MAX_AGENTS, dtype=np.bool_)
                        blue_agent_mask[:ts] = True
                        env.wipe_slam_ledger(agent_mask=blue_agent_mask)
                    _configure_memory_probe_arena(env, stack_is_b, "commit")
                    _sync_probe_nav_cache(env)
                    obs = env.observe()

                if reveal_start <= t <= reveal_end:
                    b_tm = obs.token_mask[:, :ts] > 0
                    b_vis = b_tm & (obs.tokens[:, :ts, :, 1] > 0.5)
                    saw_reveal |= b_vis.sum(axis=-1).max(axis=-1) >= 2

                if t == commit_tick - 1:
                    b_tm = obs.token_mask[:, :ts] > 0
                    b_en = b_tm & (
                        (obs.tokens[:, :ts, :, 1] > 0.5)
                        | (obs.tokens[:, :ts, :, 2] > 0.5)
                    )
                    red_snd_cnt = 0
                    for e in range(n_ep):
                        raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
                        for k in range(len(raw.sounds)):
                            if raw.sounds[k].active and raw.sounds[k].team == 1:
                                red_snd_cnt += 1
                    max_enemy_tokens_at_commit = max(int(b_en.sum(axis=-1).max()), red_snd_cnt)

                if t < commit_tick:
                    for e in range(n_ep):
                        raw = _TSEnvRaw.from_address(env._env_ptr(e).value)
                        for i in range(n_act):
                            raw.agents[i].fire_cd = 6
                            raw.agents[i].smoke_cd = 10
                            raw.agents[i].ping_cd = 20

                bm, ba, bs_ = b_pol.act_batch(
                    obs, team=0, team_size=ts, **_km_call_kwargs(b_pol, env, km_caches_mp, team=0, team_size=ts)
                )
                move[:, :ts], aim[:, :ts], act[:, :ts] = bm, ba, bs_
                if t < commit_tick:
                    move[:, ts:n_act] = 0
                    aim[:, ts:n_act] = 3
                    act[:, ts:n_act] = 0
                else:
                    rm_a, ra_a, rs_a = red_a.act_batch(
                        obs, team=1, team_size=ts, **_km_call_kwargs(red_a, env, km_caches_mp, team=1, team_size=ts)
                    )
                    rm_b, ra_b, rs_b = red_b.act_batch(
                        obs, team=1, team_size=ts, **_km_call_kwargs(red_b, env, km_caches_mp, team=1, team_size=ts)
                    )
                    move[even_idx, ts:n_act] = rm_a[even_idx]
                    aim[even_idx, ts:n_act] = ra_a[even_idx]
                    act[even_idx, ts:n_act] = rs_a[even_idx]
                    move[odd_idx, ts:n_act] = rm_b[odd_idx]
                    aim[odd_idx, ts:n_act] = ra_b[odd_idx]
                    act[odd_idx, ts:n_act] = rs_b[odd_idx]

                if call_all is not None:
                    call_all.fill(0)
                    bc = getattr(b_pol, "last_callouts", None)
                    if bc is not None:
                        call_all[:, :ts] = bc
                    if t >= commit_tick:
                        rc_a = getattr(red_a, "last_callouts", None)
                        if rc_a is not None:
                            call_all[even_idx, ts:n_act] = rc_a[even_idx]
                        rc_b = getattr(red_b, "last_callouts", None)
                        if rc_b is not None:
                            call_all[odd_idx, ts:n_act] = rc_b[odd_idx]
                    obs, _, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
                else:
                    obs, _, d = env.step(move, aim, act, auto_reset=False)

                if t >= commit_tick:
                    live = ~done
                    b_so = obs.self_obs[:, :ts]
                    bal = b_so[:, :, 8] > 0.5
                    n_bal = bal.sum(axis=1)
                    uncomm = live & (commit_site < 0) & (n_bal >= 1)
                    if bool(uncomm.any()):
                        bx = np.where(bal, b_so[:, :, 0] * float(OBS_POS_SCALE), 0.0).sum(axis=1) / np.maximum(n_bal, 1)
                        by = np.where(bal, b_so[:, :, 1] * float(OBS_POS_SCALE), 0.0).sum(axis=1) / np.maximum(n_bal, 1)
                        go_n = uncomm & ((by < 23.0) | ((bx >= 31.0) & (by < 32.0)))
                        go_s = uncomm & ((by > 41.0) | ((bx >= 31.0) & (by >= 32.0)))
                        commit_site[go_n] = 0
                        commit_site[go_s] = 1
                    arm_a = live & (obs.global_state[:, 7] > 0.5)
                    arm_b = live & (obs.global_state[:, 8] > 0.5)
                    commit_site[arm_a] = 0
                    commit_site[arm_b] = 1

                newly = d.astype(bool) & (~done)
                for e in np.flatnonzero(newly):
                    winners[e] = int(env.get_stats(int(e)).winner)
                done |= newly
                if done.all():
                    break

            target_weak = np.where(stack_is_b, np.int8(0), np.int8(1))
            committed = commit_site >= 0
            hit_weak = committed & (commit_site == target_weak)
            blue_wins = winners == 0
            wk_rate = float(hit_weak.mean())
            wk_lo, wk_hi = wilson_interval(float(hit_weak.sum()), n_ep)
            wr = float(blue_wins.mean())
            wr_lo, wr_hi = wilson_interval(float(blue_wins.sum()), n_ep)
            return {
                "n_unfinished": int((~done).sum()),
                "reveal_sighting_rate": float(saw_reveal.mean()),
                "max_enemy_tokens_at_commit": int(max_enemy_tokens_at_commit),
                "commit_rate": float(committed.mean()),
                "weak_site_commit_rate": wk_rate,
                "weak_site_commit_ci95": [wk_lo, wk_hi],
                "win_rate": wr,
                "win_rate_ci95": [wr_lo, wr_hi],
            }
        finally:
            env.close()

    full_res = _run_arm(reset_at_commit=False)
    rst_res = _run_arm(reset_at_commit=True)
    return {
        "n_episodes": n_ep,
        "round_horizon": "natural",
        "n_unfinished": int(full_res["n_unfinished"]) + int(rst_res["n_unfinished"]),
        "reveal_window": [reveal_start, reveal_end],
        "occlusion_ticks": occlusion_ticks,
        "commit_tick": commit_tick,
        "reveal_sighting_rate": full_res["reveal_sighting_rate"],
        "max_enemy_tokens_at_commit": max(
            full_res["max_enemy_tokens_at_commit"], rst_res["max_enemy_tokens_at_commit"]
        ),
        "full_commit_rate": full_res["commit_rate"],
        "full_weak_site_commit_rate": full_res["weak_site_commit_rate"],
        "full_weak_site_commit_ci95": full_res["weak_site_commit_ci95"],
        "full_win_rate": full_res["win_rate"],
        "full_win_rate_ci95": full_res["win_rate_ci95"],
        "reset_commit_rate": rst_res["commit_rate"],
        "reset_weak_site_commit_rate": rst_res["weak_site_commit_rate"],
        "reset_weak_site_commit_ci95": rst_res["weak_site_commit_ci95"],
        "reset_win_rate": rst_res["win_rate"],
        "reset_win_rate_ci95": rst_res["win_rate_ci95"],
        "commit_memory_lift_pp": (full_res["weak_site_commit_rate"] - rst_res["weak_site_commit_rate"]) * 100.0,
        "wr_memory_lift_pp": (full_res["win_rate"] - rst_res["win_rate"]) * 100.0,
    }


def eval_strategy_scorecard(
    learner_or_name: Any,
    device: torch.device,
    seed: int,
    n_episodes: int = 64,
    *,
    critic_report: dict[str, Any] | None = None,
    balanced_spawns: bool = True,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 750,
    memory_probe_episodes: int = 32,
) -> dict[str, Any]:
    """Phase 4 Slice 4.0 un-gameable Strategy Scorecard (opt-in ``--sections strategy``)."""
    eff_flags = int(rule_flags_or) | (int(RULE_BALANCED_SPAWNS) if balanced_spawns else 0)
    n_ep = max(2, int(n_episodes))

    blue_full = _run_strategy_rollout(
        learner_or_name, "reactive_tactical", 0, device, seed + 1000, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks, reset_every_ticks=None,
    )
    red_full = _run_strategy_rollout(
        learner_or_name, "reactive_tactical", 1, device, seed + 1100, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks, reset_every_ticks=None,
    )
    blue_r64 = _run_strategy_rollout(
        learner_or_name, "reactive_tactical", 0, device, seed + 1000, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks, reset_every_ticks=64,
    )
    red_r64 = _run_strategy_rollout(
        learner_or_name, "reactive_tactical", 1, device, seed + 1100, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks, reset_every_ticks=64,
    )

    pw_full = np.concatenate([blue_full["paired_wins"], red_full["paired_wins"]], axis=0).astype(np.float64)
    pw_r64 = np.concatenate([blue_r64["paired_wins"], red_r64["paired_wins"]], axis=0).astype(np.float64)
    n_paired = int(pw_full.size)
    diff = pw_full - pw_r64
    lift_pp = float(diff.mean() * 100.0) if n_paired > 0 else 0.0
    lift_se_pp = float(diff.std(ddof=1) / math.sqrt(n_paired) * 100.0) if n_paired > 1 else 0.0
    full_wr = float(pw_full.mean()) if n_paired > 0 else 0.0
    r64_wr = float(pw_r64.mean()) if n_paired > 0 else 0.0
    full_lo, full_hi = wilson_interval(float(pw_full.sum()), n_paired)
    r64_lo, r64_hi = wilson_interval(float(pw_r64.sum()), n_paired)

    vs_stack_a = _run_strategy_rollout(
        learner_or_name, "eval_stack_a", 0, device, seed + 1200, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks,
    )
    vs_stack_b = _run_strategy_rollout(
        learner_or_name, "eval_stack_b", 0, device, seed + 1300, n_ep,
        map_pool=map_pool, map_id=map_id, rule_flags_or=eff_flags, rule_flags_clear=rule_flags_clear,
        temperature=temperature, deterministic=deterministic,
        compile_agent=compile_agent, max_ticks=max_ticks,
    )

    def _strip_pw(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "paired_wins"}

    passes_sym_stack = bool(
        vs_stack_b["n_armed"] > 0
        and vs_stack_a["n_armed"] > 0
        and vs_stack_b["site_a_share"] >= 0.55
        and vs_stack_a["site_b_share"] >= 0.55
        and vs_stack_b["win_rate"] >= 0.60
        and vs_stack_a["win_rate"] >= 0.60
    )

    # eval_memory_probe hardcodes map_id=0 and raises sp.max_ticks to max(max_ticks, commit_tick + 250),
    # so keep its pre-PR 750-tick cap instead of passing the 2000-tick outer loop cap.
    mem_probe = eval_memory_probe(
        learner_or_name,
        device,
        seed + 1400,
        n_episodes=memory_probe_episodes,
        temperature=temperature,
        deterministic=deterministic,
        compile_agent=compile_agent,
        max_ticks=min(750, int(max_ticks)),
        rule_flags_clear=rule_flags_clear,
    )

    critic_ev_100_250t = (
        float(critic_report["ev_round_win_100_250t"])
        if isinstance(critic_report, dict) and critic_report.get("enabled") and "ev_round_win_100_250t" in critic_report
        else None
    )

    return {
        "balanced_spawns": bool(balanced_spawns),
        "rule_flags_or": int(eff_flags),
        "n_episodes_per_arm": n_ep,
        "site_entropy_near_far_bits": blue_full["site_entropy_near_far_bits"],
        "site_entropy_ab_bits": blue_full["site_entropy_ab_bits"],
        "near_site_share": blue_full["near_site_share"],
        "near_site_share_ci95": blue_full["near_site_share_ci95"],
        "n_armed_reactive": blue_full["n_armed"],
        "reactive_blue": _strip_pw(blue_full),
        "reactive_red": _strip_pw(red_full),
        "macro": {
            "blue_split_or_switch_rate": blue_full["blue_split_or_switch_rate"],
            "red_preplant_split_frac": red_full["red_preplant_split_frac"],
            "red_postplant_entered_site_rate": red_full["red_postplant_entered_site_rate"],
            "red_defuse_rate": red_full["red_defuse_rate"],
            "critic_ev_100_250t": critic_ev_100_250t,
        },
        "held_out_stack_pair": {
            "vs_eval_stack_a": {
                **_strip_pw(vs_stack_a),
                "weak_site": "B",
                "weak_site_share": vs_stack_a["site_b_share"],
                "weak_site_share_ci95": vs_stack_a["site_b_share_ci95"],
            },
            "vs_eval_stack_b": {
                **_strip_pw(vs_stack_b),
                "weak_site": "A",
                "weak_site_share": vs_stack_b["site_a_share"],
                "weak_site_share_ci95": vs_stack_b["site_a_share_ci95"],
            },
            "passes_symmetric_stack_gate": passes_sym_stack,
        },
        "memory_probe": mem_probe,
        "memory_reset_ablation": {
            "n_paired_episodes": n_paired,
            "full_win_rate": full_wr,
            "full_win_rate_ci95": [full_lo, full_hi],
            "reset_64t_win_rate": r64_wr,
            "reset_64t_win_rate_ci95": [r64_lo, r64_hi],
            "lift_pp": lift_pp,
            "lift_se_pp": lift_se_pp,
        },
    }


_SNAG_CAUSES: tuple[str, ...] = ("WALL", "LOW_COVER", "THIN_COVER", "DOOR", "ALLY", "OTHER")
_TILE_TO_SNAG_CAUSE: dict[int, str] = {
    TILE_WALL: "WALL",
    TILE_LOW_COVER: "LOW_COVER",
    TILE_THIN_COVER: "THIN_COVER",
    TILE_DOOR: "DOOR",
}
_MOVE_DIR_VEC_ARR = np.asarray(_MOVE_DIR_VECS, dtype=np.float64)
_EGO_DIR_COS_ARR = np.asarray((0.0, *EGO_DIR_COS), dtype=np.float64)
_EGO_DIR_SIN_ARR = np.asarray((0.0, *EGO_DIR_SIN), dtype=np.float64)


@dataclass
class _Bout16State:
    """Per-agent state of the 16-tick stuck / oscillation bout detector (``--sections spatial``).

    The four ``win_*`` rings hold the last 16 ticks, indexed by ``tick % 16``.
    ``win_combat`` marks the ticks on which the agent was in combat (``is_combat_tr``: an
    enemy token visible, or the fire action, stance act 2, commanded), so a bout can be
    split into combat and transit (issue #199).
    """

    stuck_streak: np.ndarray
    osc_streak: np.ndarray
    win_pre_x: np.ndarray
    win_pre_y: np.ndarray
    win_disp: np.ndarray
    win_combat: np.ndarray

    @classmethod
    def zeros(cls, n_envs: int, n_agents: int) -> "_Bout16State":
        shape = (n_envs, n_agents)
        ring = (16, n_envs, n_agents)
        return cls(
            stuck_streak=np.zeros(shape, dtype=np.int32),
            osc_streak=np.zeros(shape, dtype=np.int32),
            win_pre_x=np.zeros(ring, dtype=np.float64),
            win_pre_y=np.zeros(ring, dtype=np.float64),
            win_disp=np.zeros(ring, dtype=np.float64),
            win_combat=np.zeros(ring, dtype=bool),
        )


def _step_bout16(
    st: _Bout16State,
    t: int,
    active_move: np.ndarray,
    pre_x: np.ndarray,
    pre_y: np.ndarray,
    post_x: np.ndarray,
    post_y: np.ndarray,
    disp: np.ndarray,
    is_combat: np.ndarray,
) -> tuple[int, int, int, int]:
    """Advance the 16-tick bout detector by tick ``t``; return the bouts that ended on it.

    A bout is a streak of 16 or more commanded-move ticks whose last 16 ticks end close to
    where they began: ``stuck`` when the net displacement is under 0.25 m, ``osc`` when the
    path is at least 0.45 m but the net displacement is under 0.45 m and at most 1/2.2 of
    the path. A hit resets that detector's streak. A bout is **transit** when none of its
    16 window ticks (``t - 15 .. t``) was a combat tick, and **combat** otherwise.

    Returns ``(stuck_bouts, osc_bouts, stuck_transit_bouts, osc_transit_bouts)``.
    """
    slot = t % 16
    st.win_pre_x[slot] = pre_x
    st.win_pre_y[slot] = pre_y
    st.win_disp[slot] = disp
    st.win_combat[slot] = is_combat
    st.stuck_streak = np.where(active_move, st.stuck_streak + 1, 0)
    st.osc_streak = np.where(active_move, st.osc_streak + 1, 0)
    n_stuck = n_osc = n_stuck_tr = n_osc_tr = 0
    if bool((st.stuck_streak >= 16).any() or (st.osc_streak >= 16).any()):
        oldest = (t + 1) % 16
        net_16 = np.hypot(post_x - st.win_pre_x[oldest], post_y - st.win_pre_y[oldest])
        path_16 = st.win_disp.sum(axis=0)
        transit_16 = ~st.win_combat.any(axis=0)
        stuck_hit = (st.stuck_streak >= 16) & (net_16 < 0.25)
        if bool(stuck_hit.any()):
            n_stuck = int(stuck_hit.sum())
            n_stuck_tr = int((stuck_hit & transit_16).sum())
            st.stuck_streak = np.where(stuck_hit, 0, st.stuck_streak)
        osc_hit = (
            (st.osc_streak >= 16)
            & (path_16 >= 0.45)
            & (net_16 < 0.45)
            & ((path_16 / np.maximum(net_16, 1e-6)) >= 2.2)
        )
        if bool(osc_hit.any()):
            n_osc = int(osc_hit.sum())
            n_osc_tr = int((osc_hit & transit_16).sum())
            st.osc_streak = np.where(osc_hit, 0, st.osc_streak)
    return n_stuck, n_osc, n_stuck_tr, n_osc_tr


@dataclass
class _Loop64State:
    """Per-agent state of the 64-tick looping-bout detector (``--sections spatial``).

    Catches wide looping trajectories (e.g. ~2 m radius circles) missed by the 16-tick
    oscillation detector. The ``win_*`` rings hold the last 64 ticks, indexed by ``tick % 64``.
    ``streak`` counts ticks since the start (or last hit / death reset), allowing up to
    16 non-moving ticks per window (``mv_count >= 48``).
    """

    streak: np.ndarray
    win_pre_x: np.ndarray
    win_pre_y: np.ndarray
    win_disp: np.ndarray
    win_move: np.ndarray
    win_combat: np.ndarray

    @classmethod
    def zeros(cls, n_envs: int, n_agents: int) -> "_Loop64State":
        shape = (n_envs, n_agents)
        ring = (64, n_envs, n_agents)
        return cls(
            streak=np.zeros(shape, dtype=np.int32),
            win_pre_x=np.zeros(ring, dtype=np.float64),
            win_pre_y=np.zeros(ring, dtype=np.float64),
            win_disp=np.zeros(ring, dtype=np.float64),
            win_move=np.zeros(ring, dtype=bool),
            win_combat=np.zeros(ring, dtype=bool),
        )


def _step_loop64(
    st: _Loop64State,
    t: int,
    active_move: np.ndarray,
    pre_x: np.ndarray,
    pre_y: np.ndarray,
    post_x: np.ndarray,
    post_y: np.ndarray,
    disp: np.ndarray,
    is_combat: np.ndarray,
    alive: np.ndarray | None = None,
) -> tuple[int, int]:
    """Advance the 64-tick loop bout detector by tick ``t``; return ``(loop_bouts, loop_transit_bouts)``.

    A bout triggers once 64 ticks have accumulated since start (or the previous hit / death reset)
    with at least 48 ``active_move`` ticks, net displacement ``< 3.0 m``, and path length
    ``>= 6.0 m``. A hit resets ``streak`` so a continuous loop counts one bout per 64 ticks.
    A bout is **transit** when none of its 64 window ticks was a combat tick, and **combat** otherwise.
    """
    slot = t % 64
    st.win_pre_x[slot] = pre_x
    st.win_pre_y[slot] = pre_y
    st.win_disp[slot] = disp
    st.win_move[slot] = active_move
    st.win_combat[slot] = is_combat
    if alive is not None:
        st.streak = np.where(alive, st.streak + 1, 0)
    else:
        st.streak = st.streak + 1
    n_loop = n_loop_tr = 0
    if bool((st.streak >= 64).any()):
        oldest = (t + 1) % 64
        net_64 = np.hypot(post_x - st.win_pre_x[oldest], post_y - st.win_pre_y[oldest])
        path_64 = st.win_disp.sum(axis=0)
        mv_count = st.win_move.sum(axis=0)
        transit_64 = ~st.win_combat.any(axis=0)
        loop_hit = (st.streak >= 64) & (mv_count >= 48) & (net_64 < 3.0) & (path_64 >= 6.0)
        if bool(loop_hit.any()):
            n_loop = int(loop_hit.sum())
            n_loop_tr = int((loop_hit & transit_64).sum())
            st.streak = np.where(loop_hit, 0, st.streak)
    return n_loop, n_loop_tr


_AIM_MOVE_COS_30 = 0.8660254037844387
_AIM_MOVE_COS_60 = 0.5
_AIM_MOVE_COS_BACK = -0.2
_AIM_MOVE_MIN_SPD = 0.5
_AIM_MOVE_STRAFE_RUN_MIN_SPD = 1.5
_AIM_MOVE_STRAFE_RUN_MIN_TICKS = 3
_AIM_MOVE_WALL_STARE_M = 4.0
_AIM_MOVE_FIRST_LOS_UNSEEN_TICKS = 20


@dataclass
class _AimMoveState:
    """Per-env/agent counters for aim-velocity decoupling, strafing, wall-stare & threat pre-aim."""

    unseen_streak: np.ndarray
    combat_strafe_run: np.ndarray
    noncombat_move_ticks: int = 0
    nc_aim_vel_30: int = 0
    nc_aim_vel_60: int = 0
    nc_strafe: int = 0
    nc_back: int = 0
    combat_move_ticks: int = 0
    c_fwd: int = 0
    c_strafe: int = 0
    c_back: int = 0
    combat_strafe_runs: int = 0
    shots_total: int = 0
    shots_strafe: int = 0
    wall_stare_samples: int = 0
    wall_stare_4m: int = 0
    perp_threat_ticks: int = 0
    perp_threat_preaim_30: int = 0
    first_los_errs_deg: list[float] = field(default_factory=list)

    @classmethod
    def zeros(cls, n_envs: int, n_agents: int) -> "_AimMoveState":
        return cls(
            unseen_streak=np.zeros((n_envs, n_agents), dtype=np.int32),
            combat_strafe_run=np.zeros((n_envs, n_agents), dtype=np.int32),
        )


def _step_aim_move(
    state: _AimMoveState,
    *,
    pre_so_tr: np.ndarray,
    post_so_tr: np.ndarray,
    pre_tok_tr: np.ndarray,
    vis_tok_mask: np.ndarray,
    pre_ray_tr: np.ndarray | None,
    pre_gs: np.ndarray,
    pre_alive_tr: np.ndarray,
    post_alive_tr: np.ndarray,
    cmd_stance_tr: np.ndarray,
    is_combat_tr: np.ndarray,
    has_vis_en_tr: np.ndarray,
    base_vr_env: np.ndarray,
    team_size: int,
    n_act: int,
    both_sides: bool,
    blue_sl: slice,
    red_sl: slice,
    pre_turn_bloom_tr: np.ndarray | None = None,
) -> None:
    """Update aim-vs-velocity, strafe, wall-stare & ground-truth threat pre-aim diagnostics."""
    n_total, n_tracked = pre_alive_tr.shape
    if n_tracked == 0:
        return
    ca_tr = pre_so_tr[..., 4].astype(np.float64)
    sa_tr = pre_so_tr[..., 5].astype(np.float64)
    vx_tr = pre_so_tr[..., 2].astype(np.float64) * 10.0
    vy_tr = pre_so_tr[..., 3].astype(np.float64) * 10.0
    spd_tr = np.hypot(vx_tr, vy_tr)
    vel_mov = pre_alive_tr & (spd_tr > _AIM_MOVE_MIN_SPD)
    vel_dot = (vx_tr * ca_tr + vy_tr * sa_tr) / np.maximum(spd_tr, 1e-6)

    is_fwd = vel_dot >= _AIM_MOVE_COS_60
    is_strafe = (vel_dot >= _AIM_MOVE_COS_BACK) & (vel_dot < _AIM_MOVE_COS_60)
    is_back = vel_dot < _AIM_MOVE_COS_BACK

    nc_mov = vel_mov & (~is_combat_tr)
    c_mov = vel_mov & is_combat_tr
    state.noncombat_move_ticks += int(nc_mov.sum())
    state.nc_aim_vel_30 += int((nc_mov & (vel_dot >= _AIM_MOVE_COS_30)).sum())
    state.nc_aim_vel_60 += int((nc_mov & is_fwd).sum())
    state.nc_strafe += int((nc_mov & is_strafe).sum())
    state.nc_back += int((nc_mov & is_back).sum())

    state.combat_move_ticks += int(c_mov.sum())
    state.c_fwd += int((c_mov & is_fwd).sum())
    state.c_strafe += int((c_mov & is_strafe).sum())
    state.c_back += int((c_mov & is_back).sum())

    # Contiguous combat strafe runs (>= 3 ticks at > 1.5 m/s within [-0.2, 0.5) cos).
    c_strafe_run_ok = c_mov & is_strafe & (spd_tr > _AIM_MOVE_STRAFE_RUN_MIN_SPD)
    state.combat_strafe_run = np.where(c_strafe_run_ok, state.combat_strafe_run + 1, 0)
    state.combat_strafe_runs += int((state.combat_strafe_run == _AIM_MOVE_STRAFE_RUN_MIN_TICKS).sum())

    # Actual shots fired (matches RealismStats ammo/reload transition check).
    both_alive_tr = pre_alive_tr & post_alive_tr
    fired = both_alive_tr & (cmd_stance_tr == 2) & (
        (post_so_tr[..., 32] < pre_so_tr[..., 32] - 1e-4)
        | ((pre_so_tr[..., 32] > 1e-4) & (pre_so_tr[..., 33] <= 1e-4) & (post_so_tr[..., 33] > 1e-4))
        | (
            (pre_so_tr[..., 32] <= 1e-4)
            & (pre_so_tr[..., 33] > 1e-4)
            & (post_so_tr[..., 33] <= 1e-4)
            & (post_so_tr[..., 32] < 1.0 - 1e-4)
        )
    )
    state.shots_total += int(fired.sum())
    state.shots_strafe += int((fired & vel_mov & is_strafe).sum())

    # Non-combat wall-stare: closest solid/thin/door hit among center FOV rays (11, 12) < 4.0 m.
    # Excludes blind (so[40] > 0), in-smoke (so[55] > 0.5, reduced eff_vr), and slew-blur
    # (turn_bloom > TS_SLEW_BLUR_START_RAD = 0.45) ticks so base_vr_env stays exact without
    # dropping ordinary aim sweeps.
    if pre_ray_tr is not None and pre_ray_tr.ndim == 4 and pre_ray_tr.shape[-2] >= 13 and pre_ray_tr.shape[-1] >= 2:
        clear_vr = pre_so_tr[..., 40] <= 1e-5
        if pre_so_tr.shape[-1] > 55:
            clear_vr = clear_vr & (pre_so_tr[..., 55] <= 0.5)
        if pre_turn_bloom_tr is not None:
            clear_vr = clear_vr & (pre_turn_bloom_tr <= 0.45)
        ws_ok = nc_mov & clear_vr
        if bool(ws_ok.any()):
            vr_col = np.asarray(base_vr_env, dtype=np.float64).reshape(n_total, 1)
            r11_d = pre_ray_tr[..., 11, 0].astype(np.float64) * vr_col
            r12_d = pre_ray_tr[..., 12, 0].astype(np.float64) * vr_col
            r11_t = pre_ray_tr[..., 11, 1]
            r12_t = pre_ray_tr[..., 12, 1]
            r11_sol = (r11_t > 0.15) & (r11_t < 0.55)
            r12_sol = (r12_t > 0.15) & (r12_t < 0.55)
            d_sol = np.minimum(
                np.where(r11_sol, r11_d, np.inf),
                np.where(r12_sol, r12_d, np.inf),
            )
            state.wall_stare_samples += int(ws_ok.sum())
            state.wall_stare_4m += int((ws_ok & (d_sol < _AIM_MOVE_WALL_STARE_M)).sum())

    # Diagnostic-only perpendicular-threat pre-aim (privileged global_state; never fed to AI).
    if bool(nc_mov.any()) and pre_gs.shape[-1] >= 16 + 4 * n_act and team_size > 0:
        gs_ag = pre_gs[:, 16 : 16 + 4 * n_act].reshape(n_total, n_act, 4)
        en_gs = np.empty((n_total, n_tracked, team_size, 4), dtype=np.float64)
        if both_sides:
            en_gs[:, :team_size] = gs_ag[:, None, team_size:n_act, :]
            en_gs[:, team_size:n_act] = gs_ag[:, None, :team_size, :]
        else:
            en_gs[blue_sl] = gs_ag[blue_sl, None, team_size:n_act, :]
            en_gs[red_sl] = gs_ag[red_sl, None, :team_size, :]
        ego_x = pre_so_tr[..., 0:1].astype(np.float64) * float(OBS_POS_SCALE)
        ego_y = pre_so_tr[..., 1:2].astype(np.float64) * float(OBS_POS_SCALE)
        dx_e = en_gs[..., 0] * float(OBS_POS_SCALE) - ego_x
        dy_e = en_gs[..., 1] * float(OBS_POS_SCALE) - ego_y
        en_alive = en_gs[..., 2] > 1e-4
        d2_e = np.where(en_alive, dx_e * dx_e + dy_e * dy_e, np.inf)
        idx_n = np.argmin(d2_e, axis=-1)
        min_d2 = np.take_along_axis(d2_e, idx_n[..., None], axis=-1)[..., 0]
        ndx = np.take_along_axis(dx_e, idx_n[..., None], axis=-1)[..., 0]
        ndy = np.take_along_axis(dy_e, idx_n[..., None], axis=-1)[..., 0]
        has_en = np.isfinite(min_d2) & (min_d2 > 1e-6)
        ndist = np.sqrt(np.where(has_en, min_d2, 1.0))
        cos_ve = (vx_tr * ndx + vy_tr * ndy) / np.maximum(spd_tr * ndist, 1e-6)
        cos_ae = (ca_tr * ndx + sa_tr * ndy) / ndist
        perp = nc_mov & has_en & (cos_ve >= -0.5) & (cos_ve <= 0.5)
        state.perp_threat_ticks += int(perp.sum())
        state.perp_threat_preaim_30 += int((perp & (cos_ae >= _AIM_MOVE_COS_30)).sum())

    # First-LOS aim error after >= 20 consecutive unseen ticks (exact honest ego-frame token bearing).
    first_los = pre_alive_tr & has_vis_en_tr & (state.unseen_streak >= _AIM_MOVE_FIRST_LOS_UNSEEN_TICKS)
    if bool(first_los.any()):
        for e_i, a_i in np.argwhere(first_los):
            vm = vis_tok_mask[int(e_i), int(a_i)]
            vt = pre_tok_tr[int(e_i), int(a_i), vm]
            if vt.shape[0] == 0:
                continue
            j_near = int(np.argmin(vt[:, 10]))
            efwd = float(vt[j_near, 8])
            eright = float(vt[j_near, 9])
            err_deg = 0.0 if math.hypot(efwd, eright) < 1e-6 else math.degrees(abs(math.atan2(eright, efwd)))
            state.first_los_errs_deg.append(err_deg)
    state.unseen_streak = np.where(pre_alive_tr & (~has_vis_en_tr), state.unseen_streak + 1, 0)


def _summarize_aim_move(state: _AimMoveState, n_team_rounds: int) -> dict[str, Any]:
    """Summarize `_AimMoveState` into JSON-safe ratios and first-LOS aim error statistics.

    Note: ``*_back_frac`` uses ``cos < -0.2`` to match C99 ``TS_BACKPEDAL_SPEED_MULT`` (and
    pairs with ``*_strafe_frac`` in ``[-0.2, 0.5)``), whereas legacy ``backpedal_move_frac``
    uses ``cos < -0.25``. ``perp_threat_preaim_30`` is a rough privileged ``global_state`` proxy
    (rewards aiming through walls); prefer ``first_los_aim_err_p50_deg`` for gating.
    """
    nc = state.noncombat_move_ticks
    cm = state.combat_move_ticks
    ws = state.wall_stare_samples
    pt = state.perp_threat_ticks
    sh = state.shots_total
    errs = state.first_los_errs_deg
    denom_r = float(max(n_team_rounds, 1))
    return {
        "noncombat_move_ticks": int(nc),
        "combat_move_ticks": int(cm),
        "noncombat_aim_vel_align_30": round(state.nc_aim_vel_30 / nc, 4) if nc > 0 else None,
        "noncombat_aim_vel_align_60": round(state.nc_aim_vel_60 / nc, 4) if nc > 0 else None,
        "noncombat_strafe_frac": round(state.nc_strafe / nc, 4) if nc > 0 else None,
        "noncombat_back_frac": round(state.nc_back / nc, 4) if nc > 0 else None,
        "combat_fwd_frac": round(state.c_fwd / cm, 4) if cm > 0 else None,
        "combat_strafe_frac": round(state.c_strafe / cm, 4) if cm > 0 else None,
        "combat_back_frac": round(state.c_back / cm, 4) if cm > 0 else None,
        "combat_strafe_runs": int(state.combat_strafe_runs),
        "combat_strafe_runs_per_round": round(state.combat_strafe_runs / denom_r, 4),
        "shots_total": int(sh),
        "shots_strafe_frac": round(state.shots_strafe / sh, 4) if sh > 0 else None,
        "noncombat_wall_stare_samples": int(ws),
        "noncombat_wall_stare_4m_frac": round(state.wall_stare_4m / ws, 4) if ws > 0 else None,
        "perp_threat_ticks": int(pt),
        "perp_threat_preaim_30": round(state.perp_threat_preaim_30 / pt, 4) if pt > 0 else None,
        "first_los_samples": int(len(errs)),
        "first_los_aim_err_mean_deg": round(float(np.mean(errs)), 2) if errs else None,
        "first_los_aim_err_p50_deg": round(float(np.median(errs)), 2) if errs else None,
    }


def _cmd_move_dot_aim_np(
    cmd_move: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode world-frame or ego-frame (0x80-flagged) move_dir commands to (dir_idx, cos_to_aim)."""
    is_ego = (cmd_move & MOVE_EGO_FLAG) != 0
    cmd_dir = (cmd_move & 0x7F).astype(np.intp)
    mvec = _MOVE_DIR_VEC_ARR[cmd_dir]
    world_dot = mvec[..., 0] * ca + mvec[..., 1] * sa
    ego_dot = _EGO_DIR_COS_ARR[cmd_dir]
    return cmd_dir, np.where(is_ego, ego_dot, world_dot)


def _decode_cmd_move_world_vec(mv_d: int, ca: float, sa: float) -> tuple[float, float]:
    """Decode a single move_dir command (world or 0x80-flagged ego) into a world-frame (dx, dy) unit vector."""
    is_ego = (int(mv_d) & MOVE_EGO_FLAG) != 0
    d = int(mv_d) & 0x7F
    if is_ego:
        if 1 <= d <= 8:
            ec = float(_EGO_DIR_COS_ARR[d])
            es = float(_EGO_DIR_SIN_ARR[d])
            return ca * ec - sa * es, sa * ec + ca * es
        return 0.0, 0.0
    return float(_MOVE_DIR_VEC_ARR[d, 0]), float(_MOVE_DIR_VEC_ARR[d, 1])


def _select_cmd_move_probe_label(
    cmv: int,
    aim8_lbl: np.ndarray,
    world8_lbl: np.ndarray,
) -> tuple[float, bool]:
    """Select the 0.25m collision label for a commanded move_dir (aim8 for ego 0x80, world8 otherwise)."""
    is_ego = (int(cmv) & MOVE_EGO_FLAG) != 0
    d = int(cmv) & 0x7F
    if 1 <= d <= 8:
        return (float(aim8_lbl[d - 1]) if is_ego else float(world8_lbl[d - 1])), True
    return 0.0, False


def _classify_snag_cause(
    tiles: np.ndarray,
    x: float,
    y: float,
    mdx: float,
    mdy: float,
    team_xs: np.ndarray,
    team_ys: np.ndarray,
    team_alive: np.ndarray,
    self_team_slot: int,
) -> str:
    """Attribute a 4-tick movement snag to WALL, LOW_COVER, THIN_COVER, DOOR, ALLY, or OTHER."""
    h, w = tiles.shape
    qx = x + mdx * 0.25
    qy = y + mdy * 0.25
    tx0 = max(0, int(math.floor(qx - 0.75)))
    tx1 = min(w - 1, int(math.floor(qx + 0.75)))
    ty0 = max(0, int(math.floor(qy - 0.75)))
    ty1 = min(h - 1, int(math.floor(qy + 0.75)))

    best_tv = -1
    best_d2 = 0.72 * 0.72
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            tv = int(tiles[ty, tx])
            if tv not in _TILE_TO_SNAG_CAUSE:
                continue
            cx = min(max(qx, float(tx)), float(tx + 1))
            cy = min(max(qy, float(ty)), float(ty + 1))
            d2 = (qx - cx) * (qx - cx) + (qy - cy) * (qy - cy)
            if d2 >= best_d2:
                continue
            fwd = (cx - x) * mdx + (cy - y) * mdy
            if fwd > -0.05:
                best_d2 = d2
                best_tv = tv
    if best_tv in _TILE_TO_SNAG_CAUSE:
        return _TILE_TO_SNAG_CAUSE[best_tv]

    # Check forward ally body-block (2 * TS_AGENT_RADIUS + margin = 1.55 m)
    for j in range(len(team_xs)):
        if j == self_team_slot or not bool(team_alive[j]):
            continue
        adx = float(team_xs[j]) - x
        ady = float(team_ys[j]) - y
        if (adx * adx + ady * ady) <= (1.55 * 1.55) and (adx * mdx + ady * mdy) > 0.0:
            return "ALLY"

    if qx < 0.75 or qx > (w - 0.75) or qy < 0.75 or qy > (h - 0.75):
        return "WALL"
    return "OTHER"


def _min_set_match_dist(pred_xy: np.ndarray, gt_xy: np.ndarray) -> tuple[float, int]:
    """Exact minimum 1-to-1 Euclidean matching sum between predicted ghosts and occluded enemies."""
    p_n = int(pred_xy.shape[0])
    g_n = int(gt_xy.shape[0])
    if p_n == 0 or g_n == 0:
        return 0.0, 0
    dmat = np.hypot(
        pred_xy[:, None, 0] - gt_xy[None, :, 0],
        pred_xy[:, None, 1] - gt_xy[None, :, 1],
    )
    k = min(p_n, g_n)
    if p_n <= g_n and p_n <= 4:
        best = float("inf")
        for perm in itertools.permutations(range(g_n), p_n):
            s = 0.0
            for i, j in enumerate(perm):
                s += float(dmat[i, j])
            if s < best:
                best = s
        return best, k
    if g_n < p_n and g_n <= 4:
        best = float("inf")
        for perm in itertools.permutations(range(p_n), g_n):
            s = 0.0
            for j, i in enumerate(perm):
                s += float(dmat[i, j])
            if s < best:
                best = s
        return best, k
    # Fallback greedy matching for unusually large K
    work = dmat.copy()
    total = 0.0
    for _ in range(k):
        idx = int(np.argmin(work))
        r, c = divmod(idx, g_n)
        total += float(work[r, c])
        work[r, :] = np.inf
        work[:, c] = np.inf
    return total, k


def _check_ghost_clear_fov(
    tiles: np.ndarray,
    eye_x: float,
    eye_y: float,
    ca: float,
    sa: float,
    chf: float,
    eff_vr: float,
    smoke_xyr: list[tuple[float, float, float]],
    gx: float,
    gy: float,
    *,
    obs_sight_z: float = _SIGHT_Z_STAND,
    smoke_cqb_los: bool = False,
) -> bool:
    """Return True iff world point (gx, gy) lies inside the agent's unobstructed FOV + vision range."""
    dx = gx - eye_x
    dy = gy - eye_y
    d2 = dx * dx + dy * dy
    if d2 > eff_vr * eff_vr:
        return False
    dist = math.sqrt(d2)
    if dist > 1e-4:
        ux = dx / dist
        uy = dy / dist
        if (ux * ca + uy * sa) < chf:
            return False
        t_wall = _raycast_tile_dist(tiles, eye_x, eye_y, ux, uy, dist, pierce_thin=False)
        if t_wall < dist - 1e-3:
            return False
        if _low_cover_occludes_z(tiles, eye_x, eye_y, obs_sight_z, gx, gy, _SIGHT_Z_STAND):
            return False
    if _smoke_blocks_segment(smoke_xyr, eye_x, eye_y, gx, gy, smoke_cqb_los=smoke_cqb_los):
        return False
    return True


_R2_SOLID_MOVE_TILES = (TILE_WALL, TILE_THIN_COVER, TILE_LOW_COVER, TILE_DOOR)
_R2_PERM_SOLID_TILES = (TILE_WALL, TILE_THIN_COVER)
_R2_VIS_BLK_TILES = (TILE_WALL, TILE_THIN_COVER, TILE_DOOR)


def _binary_auroc_np(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact tie-aware Mann-Whitney U AUROC in pure NumPy (returns None on single-class input)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0.5)
    n = int(s.size)
    if n < 2:
        return None
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Assign average 1-based ranks for ties
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y_sorted].sum())
    u = pos_rank_sum - 0.5 * float(n_pos) * float(n_pos + 1)
    return float(u / (float(n_pos) * float(n_neg)))


def _disk_collides_tiles_np(
    tiles: np.ndarray,
    cx: float,
    cy: float,
    r: float = 0.65,
) -> bool:
    """Exact circle-vs-AABB collision test against live SOLID_MOVE tiles & map bounds."""
    if cx < r or cx > float(MAP_W) - r or cy < r or cy > float(MAP_H) - r:
        return True
    x0 = max(0, int(math.floor(cx - r)))
    x1 = min(MAP_W - 1, int(math.floor(cx + r)))
    y0 = max(0, int(math.floor(cy - r)))
    y1 = min(MAP_H - 1, int(math.floor(cy + r)))
    r2 = r * r
    for ty in range(y0, y1 + 1):
        cl_y = min(max(cy, float(ty)), float(ty + 1))
        dy = cy - cl_y
        dy2 = dy * dy
        if dy2 >= r2:
            continue
        for tx in range(x0, x1 + 1):
            tv = int(tiles[ty, tx])
            if tv in _R2_SOLID_MOVE_TILES:
                cl_x = min(max(cx, float(tx)), float(tx + 1))
                dx = cx - cl_x
                if dx * dx + dy2 < r2:
                    return True
    return False


def _norm_pos_to_grid_xy(
    x_norm: np.ndarray | float,
    y_norm: np.ndarray | float,
    grid_size: int,
    *,
    env_dim: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map ``OBS_POS_SCALE``-normalized coords onto a ``G x G`` grid (cropped to ``env_dim`` if set)."""
    g = int(grid_size)
    span_w = float(env_dim) if env_dim is not None else float(MAP_W)
    span_h = float(env_dim) if env_dim is not None else float(MAP_H)
    gx = np.clip(
        np.floor(np.asarray(x_norm, dtype=np.float64) * (float(OBS_POS_SCALE) / span_w) * float(g)).astype(np.int64),
        0,
        g - 1,
    )
    gy = np.clip(
        np.floor(np.asarray(y_norm, dtype=np.float64) * (float(OBS_POS_SCALE) / span_h) * float(g)).astype(np.int64),
        0,
        g - 1,
    )
    return gx, gy


def _compute_cell_clear_fov_mask_np(
    tiles: np.ndarray,
    solid_g: np.ndarray,
    eye_x: float,
    eye_y: float,
    ca: float,
    sa: float,
    chf: float,
    eff_vr: float,
    smoke_xyr: list[tuple[float, float, float]],
    grid_size: int = 16,
    *,
    obs_sight_z: float = _SIGHT_Z_STAND,
    smoke_cqb_los: bool = False,
    env_dim: float | None = None,
) -> np.ndarray:
    """Return ``(G*G,)`` bool mask where non-solid cell's ALL walkable 1x1 tile centers are clear-FOV."""
    g = int(grid_size)
    span_m = int(round(float(env_dim))) if env_dim is not None else MAP_W
    cell_t = max(1, span_m // g)
    out = np.zeros(g * g, dtype=bool)
    max_r = eff_vr + float(cell_t) * 1.42
    max_r2 = max_r * max_r
    for gy in range(g):
        ty0 = gy * cell_t
        cy = float(ty0) + 0.5 * float(cell_t)
        dy_c = cy - eye_y
        if dy_c * dy_c > max_r2:
            continue
        for gx in range(g):
            c_idx = gy * g + gx
            if bool(solid_g[c_idx]):
                continue
            tx0 = gx * cell_t
            cx = float(tx0) + 0.5 * float(cell_t)
            dx_c = cx - eye_x
            d2_c = dx_c * dx_c + dy_c * dy_c
            if d2_c > max_r2:
                continue
            # Fast cone-cull: cell center must be within FOV cone + cell half-diagonal angular slack
            dist_c = math.sqrt(d2_c)
            if dist_c > float(cell_t) * 1.42:
                dot_c = (dx_c * ca + dy_c * sa) / dist_c
                if dot_c < chf - (float(cell_t) * 1.5 / dist_c):
                    continue
            has_walk = False
            all_clear = True
            for ty in range(ty0, ty0 + cell_t):
                for tx in range(tx0, tx0 + cell_t):
                    tv = int(tiles[ty, tx])
                    if tv in _R2_SOLID_MOVE_TILES:
                        continue
                    has_walk = True
                    if not _check_ghost_clear_fov(
                        tiles,
                        eye_x,
                        eye_y,
                        ca,
                        sa,
                        chf,
                        eff_vr,
                        smoke_xyr,
                        float(tx) + 0.5,
                        float(ty) + 0.5,
                        obs_sight_z=obs_sight_z,
                        smoke_cqb_los=smoke_cqb_los,
                    ):
                        all_clear = False
                        break
                if not all_clear:
                    break
            if has_walk and all_clear:
                out[c_idx] = True
    return out


_NB9_DX = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int64)
_NB9_DY = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int64)


def _disk_collides_tiles_vec_np(
    solid_move_e: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    r: float = 0.65,
) -> np.ndarray:
    """Vectorized exact circle-vs-AABB collision test for arbitrary ``px, py`` shapes on one map."""
    oob = (px < r) | (px > float(MAP_W) - r) | (py < r) | (py > float(MAP_H) - r)
    tx0 = np.clip(np.floor(px).astype(np.int64), 0, MAP_W - 1)
    ty0 = np.clip(np.floor(py).astype(np.int64), 0, MAP_H - 1)
    ntx = np.clip(tx0[..., None] + _NB9_DX, 0, MAP_W - 1)
    nty = np.clip(ty0[..., None] + _NB9_DY, 0, MAP_H - 1)
    blk = solid_move_e[nty, ntx]
    cl_x = np.clip(px[..., None], ntx.astype(np.float64), (ntx + 1).astype(np.float64))
    cl_y = np.clip(py[..., None], nty.astype(np.float64), (nty + 1).astype(np.float64))
    d2 = (px[..., None] - cl_x) ** 2 + (py[..., None] - cl_y) ** 2
    return oob | (blk & (d2 < (r * r))).any(axis=-1)


def _fit_logistic_l2_lbfgs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    l2: float = 1e-2,
    max_iter: int = 60,
) -> np.ndarray | None:
    """Deterministic pure-PyTorch L2 logistic regression via L-BFGS (zero sklearn dependency)."""
    if x_train.shape[0] < 4 or x_test.shape[0] < 2:
        return None
    y_tr_b = y_train > 0.5
    if not bool(y_tr_b.any()) or bool(y_tr_b.all()):
        return None
    mu = x_train.mean(axis=0, keepdims=True)
    sd = np.maximum(x_train.std(axis=0, keepdims=True), 1e-6)
    xtr = torch.from_numpy(((x_train - mu) / sd).astype(np.float32, copy=False))
    xte = torch.from_numpy(((x_test - mu) / sd).astype(np.float32, copy=False))
    ytr = torch.from_numpy(y_tr_b.astype(np.float32, copy=False))

    d = int(xtr.shape[1])
    w = torch.zeros((d,), dtype=torch.float32, requires_grad=True)
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=int(max_iter), line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        logits = xtr @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, ytr) + 0.5 * float(l2) * (w * w).sum()
        loss.backward()
        return loss

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        opt.step(_closure)
    finally:
        torch.set_num_threads(prev_threads)
    with torch.no_grad():
        scores = (xte @ w + b).cpu().numpy().astype(np.float64)
    return scores


def _fit_eval_ht_linear_probe(
    h_feats: np.ndarray,
    y_aim8: np.ndarray,
    y_world8: np.ndarray,
    y_cmd: np.ndarray,
    m_cmd: np.ndarray,
    y_next_blk: np.ndarray,
    m_next_blk: np.ndarray,
    ep_ids: np.ndarray,
    map_ids: np.ndarray,
    seats: np.ndarray,
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Fit & evaluate linear probes on ``h_t`` using (map_id, seat)-stratified 2-fold episode CV."""
    n = int(h_feats.shape[0])
    if n < 20:
        return {"enabled": True, "samples": n, "aim_8dir_025m_auc": None}

    def _fit_eval_ht_linear_probe_cap(n_total_s: int, max_samples: int = 8192) -> np.ndarray | None:
        if n_total_s <= max_samples:
            return None
        return np.linspace(0, n_total_s - 1, max_samples, dtype=np.int64)

    cap_idx = _fit_eval_ht_linear_probe_cap(n)
    if cap_idx is not None:
        h_feats = h_feats[cap_idx]
        y_aim8 = y_aim8[cap_idx]
        y_world8 = y_world8[cap_idx]
        y_cmd = y_cmd[cap_idx]
        m_cmd = m_cmd[cap_idx]
        y_next_blk = y_next_blk[cap_idx]
        m_next_blk = m_next_blk[cap_idx]
        ep_ids = ep_ids[cap_idx]
        map_ids = map_ids[cap_idx]
        seats = seats[cap_idx]
        n = int(h_feats.shape[0])

    # Assign each unique episode to fold 0 or 1 stratified by (map_id, seat)
    ep_to_fold: dict[int, int] = {}
    groups: dict[tuple[int, int], list[int]] = {}
    uniq_eps = np.unique(ep_ids)
    for ep in uniq_eps.tolist():
        idx = int(np.flatnonzero(ep_ids == ep)[0])
        key = (int(map_ids[idx]), int(seats[idx]))
        groups.setdefault(key, []).append(int(ep))
    for _key, eps in sorted(groups.items()):
        eps_s = sorted(eps)
        if len(eps_s) >= 2:
            for r_i, ep in enumerate(eps_s):
                ep_to_fold[ep] = r_i % 2
        else:
            ep_to_fold[eps_s[0]] = eps_s[0] % 2

    folds = np.array([ep_to_fold[int(e)] for e in ep_ids], dtype=np.int64)
    if not bool((folds == 0).any()) or not bool((folds == 1).any()):
        # Degenerate single-episode test fallback: chronological half-split
        folds = (np.arange(n) >= (n // 2)).astype(np.int64)

    def _cv_auc(y_bin: np.ndarray, mask: np.ndarray | None = None) -> float | None:
        fold_aucs: list[float] = []
        for te_f in (0, 1):
            tr_m = folds != te_f
            te_m = folds == te_f
            if mask is not None:
                tr_m = tr_m & mask
                te_m = te_m & mask
            if int(tr_m.sum()) < 8 or int(te_m.sum()) < 4:
                continue
            sc = _fit_logistic_l2_lbfgs(h_feats[tr_m], y_bin[tr_m], h_feats[te_m], l2=l2)
            if sc is None:
                continue
            auc = _binary_auroc_np(sc, y_bin[te_m])
            if auc is not None:
                fold_aucs.append(auc)
        return float(np.mean(fold_aucs)) if fold_aucs else None

    aim_per_dir: list[float | None] = [_cv_auc(y_aim8[:, k]) for k in range(8)]
    aim_valid = [a for a in aim_per_dir if a is not None]
    aim_mean = float(np.mean(aim_valid)) if aim_valid else None

    world_per_dir: list[float | None] = [_cv_auc(y_world8[:, k]) for k in range(8)]
    world_valid = [a for a in world_per_dir if a is not None]
    world_mean = float(np.mean(world_valid)) if world_valid else None

    cmd_auc = _cv_auc(y_cmd, m_cmd)
    next_blk_auc = _cv_auc(y_next_blk, m_next_blk)

    return {
        "enabled": True,
        "samples": n,
        "n_episodes": int(uniq_eps.size),
        "cv_scheme": "stratified_map_seat_2fold_episode",
        "aim_8dir_025m_auc": round(aim_mean, 4) if aim_mean is not None else None,
        "aim_8dir_per_dir_auc": [round(a, 4) if a is not None else None for a in aim_per_dir],
        "forward_aim_025m_auc": round(aim_per_dir[0], 4) if aim_per_dir[0] is not None else None,
        "world_8dir_025m_auc": round(world_mean, 4) if world_mean is not None else None,
        "cmd_move_025m_auc": round(cmd_auc, 4) if cmd_auc is not None else None,
        "next_tick_blocked_auc": round(next_blk_auc, 4) if next_blk_auc is not None else None,
        "aim_8dir_pos_rate": round(float(y_aim8.mean()), 4),
    }


def _run_spatial_rollout(
    learner_or_name: Any,
    device: torch.device,
    seed: int,
    n_episodes: int,
    *,
    opponent: str = "tactical",
    preset_id: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 750,
    ghost_stride: int = 2,
    both_sides: bool = False,
    ablate_nav_bfs: bool = False,
    unknown_map: bool = False,
    belief_head: Any = None,
    spatial_probes: bool = True,
) -> dict[str, Any]:
    """Run one batched spatial diagnostic rollout (zero get_render_snapshot calls)."""
    _assert_no_human_cont_aim(rule_flags_or)
    if int(ghost_stride) < 1:
        raise ValueError(f"ghost_stride must be >= 1, got {ghost_stride}")
    n_ep = max(1, int(n_episodes))
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)
    n_total = n_ep if both_sides else (2 * n_ep)
    n_team_rounds = 2 * n_ep
    g_stride = int(ghost_stride)

    specs: list[Any] = []
    seed_arr = np.empty(n_total, dtype=np.uint64)
    learner_team_arr = np.empty(n_total, dtype=np.int64)
    rng_b = np.random.default_rng(int(seed) * 100 + 71)
    rng_r = np.random.default_rng(int(seed) * 100 + 72)

    if both_sides:
        for i in range(n_ep):
            sp = preset_mutator(
                preset_id=preset_id,
                map_seed=int(rng_b.integers(1, 2**31 - 1)),
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
            if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
                sp.max_ticks = int(max_ticks)
            specs.append(sp)
            seed_arr[i] = np.uint64(int(seed) * 1000 + 1 + i)
            learner_team_arr[i] = 0
    else:
        for i in range(n_ep):
            sp = preset_mutator(
                preset_id=preset_id,
                map_seed=int(rng_b.integers(1, 2**31 - 1)),
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
            if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
                sp.max_ticks = int(max_ticks)
            specs.append(sp)
            seed_arr[i] = np.uint64(int(seed) * 1000 + 1 + i)
            learner_team_arr[i] = 0
        for i in range(n_ep):
            sp = preset_mutator(
                preset_id=preset_id,
                map_seed=int(rng_r.integers(1, 2**31 - 1)),
                map_id=pool[i % len(pool)],
                map_select=MAP_SELECT_EXPLICIT,
            )
            _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
            if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
                sp.max_ticks = int(max_ticks)
            specs.append(sp)
            seed_arr[n_ep + i] = np.uint64((int(seed) + 1) * 1000 + 1 + i)
            learner_team_arr[n_ep + i] = 1

    is_neural = isinstance(learner_or_name, TactiSwarmAgent)
    use_nav = _needs_nav_obs(learner_or_name)
    is_ego_move = bool(is_neural and getattr(learner_or_name, "ego_move_frame", False))
    use_slam = bool(getattr(learner_or_name, "use_slam_obs", False))
    use_smem = bool(getattr(learner_or_name, "use_spatial_mem", False))
    use_rmem = bool(getattr(learner_or_name, "use_revisit_mem", False))
    track_ghosts = bool(
        spatial_probes
        and (not both_sides)
        and is_neural
        and bool(learner_or_name.use_jepa)
        and (learner_or_name.jepa is not None)
        and (not bool(getattr(learner_or_name.jepa, "strip_ghost", False)))
    )
    occ_head = (
        belief_head
        if belief_head is not None
        else getattr(learner_or_name, "spatial_wm", None)
    )
    occ_is_only = bool(getattr(occ_head, "occ_only", False))
    occ_eligible = bool(
        spatial_probes
        and (not both_sides)
        and is_neural
        and (occ_head is not None)
    )
    occ_skipped_unknown_map = bool(occ_eligible and unknown_map)
    track_occ = bool(occ_eligible and (not unknown_map))
    track_ht_probe = bool(spatial_probes and (not both_sides) and is_neural)
    probe_stride = max(4, 2 * g_stride)

    vr_b = _spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE)
    vr_r = _spec_vision_range(specs[n_ep]) if len(specs) > n_ep else vr_b
    if both_sides:
        blue_bot = make_bot(str(learner_or_name), seed=int(seed) * 100 + 71, vision_range=vr_b)
        red_bot = make_bot(str(opponent), seed=int(seed) * 100 + 72, vision_range=vr_b)
        opp_red = None
        opp_blue = None
        l_bot_b = None
        l_bot_r = None
        env_bots: tuple[Any, ...] = (blue_bot, red_bot)
    elif is_neural:
        opp_red = make_bot(str(opponent), seed=int(seed) * 100 + 71, vision_range=vr_b)
        opp_blue = make_bot(str(opponent), seed=int(seed) * 100 + 72, vision_range=vr_r)
        blue_bot = None
        red_bot = None
        l_bot_b = None
        l_bot_r = None
        env_bots = (opp_red, opp_blue)
    else:
        l_bot_b = make_bot(str(learner_or_name), seed=int(seed) * 100 + 71, vision_range=vr_b)
        l_bot_r = make_bot(str(learner_or_name), seed=int(seed) * 100 + 72, vision_range=vr_r)
        opp_red = make_bot(str(opponent), seed=int(seed) * 100 + 73, vision_range=vr_b)
        opp_blue = make_bot(str(opponent), seed=int(seed) * 100 + 74, vision_range=vr_r)
        blue_bot = None
        red_bot = None
        env_bots = (l_bot_b, l_bot_r, opp_red, opp_blue)

    use_aud, use_vis = _multimodal_obs_flags([learner_or_name])
    any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
    env = TactiSwarmVecEnv(
        n_envs=n_total,
        preset_id=preset_id,
        seed=seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=bool(use_nav or any(_bot_needs_nav_obs(b) for b in env_bots)),
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        include_slam_obs=use_slam,
        include_callout_mask=any_comms_active,
    )
    try:
        ts = env.team_size
        n_act = 2 * ts
        n_tracked = n_act if both_sides else ts
        obs = env.reset(seeds=seed_arr)

        if both_sides:
            assert blue_bot is not None and red_bot is not None
            if hasattr(blue_bot, "reset"):
                blue_bot.reset(n_envs=n_ep, team_size=ts)
            if hasattr(red_bot, "reset"):
                red_bot.reset(n_envs=n_ep, team_size=ts)
            learner_pol = None
        elif is_neural:
            assert opp_red is not None and opp_blue is not None
            learner_pol = make_policy(
                learner_or_name,
                device,
                int(seed) * 100 + 71,
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                vision_range=vr_b,
            )
            learner_pol.reset(n_envs=n_total, team_size=ts)
            if hasattr(opp_red, "reset"):
                opp_red.reset(n_envs=n_ep, team_size=ts)
            if hasattr(opp_blue, "reset"):
                opp_blue.reset(n_envs=n_ep, team_size=ts)
        else:
            learner_pol = None
            for b_obj in env_bots:
                if hasattr(b_obj, "reset"):
                    b_obj.reset(n_envs=n_ep, team_size=ts)

        _seed_everything(int(seed) * 100 + 71)

        # Cache static tiles once and refresh ONLY on EV_DOOR_BREACH (zero snapshots!)
        tiles_all = np.stack([env.get_map_tiles(e) for e in range(n_total)], axis=0)
        static_tiles_all = env.ensure_static_nav_cache()[0].copy() if track_occ else None
        env_map_ids = np.array([int(sp.map_id) for sp in specs], dtype=np.int64)
        unique_mids = sorted(set(int(m) for m in env_map_ids.tolist()))

        # R2 Occupancy belief & visibility probe accumulators (when spatial_wm or occ sidecar present)
        occ_grid_g = int(getattr(occ_head, "grid_size", getattr(learner_or_name, "spatial_wm_grid", 16))) if track_occ else 16
        swm_active_crop_sp = bool(track_occ and occ_head is not None and getattr(occ_head, "swm_active_crop", False))
        occ_n_cells = occ_grid_g * occ_grid_g
        occ_cell_m = float(MAP_W) / float(occ_grid_g)
        occ_cx = (np.arange(occ_grid_g, dtype=np.float64) + 0.5) * occ_cell_m
        occ_cy = (np.arange(occ_grid_g, dtype=np.float64) + 0.5) * occ_cell_m
        occ_gy_g, occ_gx_g = np.meshgrid(occ_cy, occ_cx, indexing="ij")
        occ_cell_xy = np.stack([occ_gx_g.reshape(-1), occ_gy_g.reshape(-1)], axis=-1)  # (C, 2)
        occ_cell_xy_by_ep: list[np.ndarray] = []
        solid_g_all: np.ndarray | None = None
        cell_sf_t: torch.Tensor | None = None
        env_dims_env_np: np.ndarray | None = None
        env_dims_swm_t: torch.Tensor | None = None
        if track_occ or use_slam or use_smem or use_rmem:
            env_dims_env_np = np.asarray(
                [float(map_dims(resolve_map_id(sp))[0]) for sp in env._specs],
                dtype=np.float32,
            )
            env_dims_swm_t = torch.from_numpy(np.repeat(env_dims_env_np, ts)).to(
                device=device, dtype=torch.float32
            )
        if track_occ and env_dims_env_np is not None:
            for e_i in range(n_total):
                if swm_active_crop_sp:
                    cm_i = float(env_dims_env_np[e_i]) / float(occ_grid_g)
                    cx_i = (np.arange(occ_grid_g, dtype=np.float64) + 0.5) * cm_i
                    gy_i, gx_i = np.meshgrid(cx_i, cx_i, indexing="ij")
                    occ_cell_xy_by_ep.append(np.stack([gx_i.reshape(-1), gy_i.reshape(-1)], axis=-1))
                else:
                    occ_cell_xy_by_ep.append(occ_cell_xy)
        if track_occ and static_tiles_all is not None:
            solid_g_t = compute_static_solid_grid_torch(
                torch.from_numpy(static_tiles_all).to(device=device),
                grid_size=occ_grid_g,
                env_dims=env_dims_env_np,
                active_crop=swm_active_crop_sp,
            )
            solid_g_all = solid_g_t.cpu().numpy()
            cell_sf_t = compute_static_cell_feats(
                torch.from_numpy(static_tiles_all).to(device=device),
                grid_size=occ_grid_g,
                env_dims=env_dims_env_np,
                active_crop=swm_active_crop_sp,
            )  # (n_total, C, 14)
        else:
            solid_g_t = None

        occ_imp_samples = 0
        occ_unm_solid_sum = 0.0
        occ_unm_fov_sum = 0.0
        occ_msk_fov_sum = 0.0
        occ_fov_frac_sum = 0.0
        occ_topk_viol = {"samples": 0, "oob": 0, "logical_oob": 0, "solid": 0, "clear_fov": 0, "on_vis": 0}
        # Per-sample occluded records for exact O(1) LOEO priors + decayed ENEMY_MEM NLL
        occ_rec_ep: list[int] = []
        occ_rec_mid: list[int] = []
        occ_rec_team: list[int] = []
        occ_rec_ego8: list[int] = []
        occ_rec_nll_unm: list[float] = []
        occ_rec_nll_msk: list[float] = []
        occ_rec_nll_zctx: list[float] = []
        occ_rec_q_cells: list[np.ndarray] = []  # unique occupied cell indices or raw cell idx array
        occ_rec_mem_p: list[np.ndarray | None] = []  # walkable-masked normalized mem kernel (C,) or None
        occ_rec_mem_w: list[float] = []
        occ_rec_is_post: list[bool] = []
        occ_rec_n_occ: list[int] = []
        occ_rec_n_alive: list[int] = []
        occ_rec_h_norm: list[float] = []
        occ_rec_top1_err: list[float] = []
        occ_rec_unif_err: list[float] = []
        occ_rec_peak_mass: list[float] = []
        occ_rec_hit12: list[float] = []
        occ_rec_r_occ: list[float] = []
        occ_rec_r_own: list[float] = []
        occ_rec_n_valid: list[int] = []
        occ_any_scores: list[float] = []
        occ_any_labels: list[float] = []
        occ_out_dim_sum = 0.0
        team_ever_seen_contact = np.zeros(n_total, dtype=bool)
        occ_oob_by_ep: list[np.ndarray] = []
        if track_occ and env_dims_env_np is not None:
            for e_i in range(n_total):
                dw_i = float(env_dims_env_np[e_i])
                occ_oob_by_ep.append(
                    compute_belief_grid_oob_mask(
                        occ_grid_g, dw_i, dw_i, active_crop=swm_active_crop_sp
                    ).cpu().numpy()
                )
        occ_loeo_side_tot: dict[tuple[int, int], np.ndarray] = {}
        occ_loeo_side_n: dict[tuple[int, int], float] = {}
        occ_loeo_side_ep: dict[tuple[int, int, int], np.ndarray] = {}
        occ_loeo_side_ep_n: dict[tuple[int, int, int], float] = {}
        occ_loeo_ego_tot: dict[tuple[int, int, int], np.ndarray] = {}
        occ_loeo_ego_n: dict[tuple[int, int, int], float] = {}
        occ_loeo_ego_ep: dict[tuple[int, int, int, int], np.ndarray] = {}
        occ_loeo_ego_ep_n: dict[tuple[int, int, int, int], float] = {}
        occ_walk_by_ep: list[np.ndarray] = []
        if track_occ and solid_g_all is not None:
            for e_i in range(n_total):
                w_i = (~solid_g_all[e_i]).astype(np.float64)
                w_sum = float(w_i.sum())
                occ_walk_by_ep.append(w_i / max(w_sum, 1.0))
        vis_los_scores: list[float] = []
        vis_los_labels: list[float] = []
        vis_los_blind_scores: list[float] = []
        vis_los_blind_labels: list[float] = []

        # R2 h_t linear-probe buffers (works for legacy R1, full R2, and deployed stripped R2!)
        ht_probe_h: list[np.ndarray] = []
        ht_probe_aim8: list[np.ndarray] = []
        ht_probe_world8: list[np.ndarray] = []
        ht_probe_cmd: list[float] = []
        ht_probe_mcmd: list[bool] = []
        ht_probe_next_blk: list[float] = []
        ht_probe_mnext: list[bool] = []
        ht_probe_ep: list[int] = []
        ht_probe_mid: list[int] = []
        ht_probe_seat: list[int] = []
        _ht_pending_step: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, float, bool]] = []
        _k8_ang = np.arange(8, dtype=np.float64) * (math.pi * 0.25)
        _k8_cos = np.cos(_k8_ang)
        _k8_sin = np.sin(_k8_ang)

        # Per-map & pooled accumulators
        per_map_ep_cnt: dict[int, int] = {m: 0 for m in unique_mids}
        for mid in env_map_ids.tolist():
            per_map_ep_cnt[int(mid)] += 2 if both_sides else 1

        pm_cmd_move = {m: 0 for m in unique_mids}
        pm_snag_4t = {m: 0 for m in unique_mids}
        pm_snag_bouts = {m: 0 for m in unique_mids}
        pm_vel_mov = {m: 0 for m in unique_mids}
        pm_vel_bp = {m: 0 for m in unique_mids}
        pm_cmd_mov_bp = {m: 0 for m in unique_mids}
        pm_cmd_bp = {m: 0 for m in unique_mids}

        # Snag & N0a navigability / cover-preservation counters
        snag_streak = np.zeros((n_total, n_tracked), dtype=np.int32)
        bout16 = _Bout16State.zeros(n_total, n_tracked)
        loop64 = _Loop64State.zeros(n_total, n_tracked)
        aim_move_state = _AimMoveState.zeros(n_total, n_tracked)
        base_vr_env = np.asarray([_spec_vision_range(s) for s in specs], dtype=np.float64)
        cmd_move_ticks = 0
        cmd_move_combat_ticks = 0
        cmd_move_transit_ticks = 0
        snag_4t_ticks = 0
        snag_4t_combat_ticks = 0
        snag_4t_transit_ticks = 0
        snag_bouts = 0
        grind_1t_ticks = 0
        grind_contact_1t_ticks = 0
        stuck_16t_bouts = 0
        osc_16t_bouts = 0
        stuck_16t_transit_bouts = 0
        osc_16t_transit_bouts = 0
        loop_64t_bouts = 0
        loop_64t_transit_bouts = 0
        ally_jam_snag_ticks = 0
        pre_alive_ticks = 0
        cover_hold_ticks = 0
        crouch_lean_ticks = 0
        lean_ticks = 0
        idle_in_cover_ticks = 0
        true_in_cover_ticks = 0
        stand_adj_wall_only_ticks = 0
        crouch_only_ticks = 0
        combat_alive_ticks = 0
        transit_alive_ticks = 0
        transit_move_ticks = 0
        combat_crouch_lean_ticks = 0
        combat_true_in_cover_ticks = 0
        transit_crouch_lean_ticks = 0
        transit_move_wall_only_ticks = 0
        learner_cover_blocks = 0
        learner_vaults = 0
        match_vaults_performed = 0
        match_doors_breached = 0
        cause_ticks: dict[str, int] = {c: 0 for c in _SNAG_CAUSES}
        cause_combat_ticks: dict[str, int] = {c: 0 for c in _SNAG_CAUSES}
        cause_transit_ticks: dict[str, int] = {c: 0 for c in _SNAG_CAUSES}

        # Backpedal counters
        vel_moving_ticks = 0
        vel_bp_ticks = 0
        cmd_moving_ticks = 0
        cmd_bp_ticks = 0
        vel_inertia_lag_ticks = 0
        bp_retreat_vis = 0
        bp_toward_vis = 0
        bp_toward_unseen = 0
        bp_pure_transit = 0

        # Belief-ghost accumulators (occluded-only)
        occ_map_ids: list[int] = []
        occ_teams: list[int] = []
        occ_gt_x: list[float] = []
        occ_gt_y: list[float] = []
        occ_pred_x: list[float] = []
        occ_pred_y: list[float] = []
        occ_conf: list[float] = []
        occ_mem_hit: list[bool] = []
        occ_mem_x: list[float] = []
        occ_mem_y: list[float] = []
        set_match_err_sum = 0.0
        set_match_cnt = 0

        viol_all = {"samples": 0, "oob": 0, "logical_oob": 0, "solid": 0, "clear_fov": 0, "on_vis": 0}
        viol_conf = {"samples": 0, "oob": 0, "logical_oob": 0, "solid": 0, "clear_fov": 0, "on_vis": 0}

        done = np.zeros(n_total, dtype=bool)
        move = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
        aim = np.full((n_total, MAX_AGENTS), 3, dtype=np.uint8)
        act = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
        call_all: np.ndarray | None = (
            np.zeros((n_total, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
        )

        blue_sl = slice(0, n_ep)
        red_sl = slice(n_ep, 2 * n_ep)
        has_posture_api = hasattr(env, "get_agent_posture")
        has_auto_posture_api = hasattr(env, "get_auto_posture_flags")
        env_smoke_active_v, env_turn_bloom_v, env_shield_raise_cd_v = _env_los_truth_views(env, n_total, n_act)

        def _extract_tracked_view(arr: np.ndarray) -> np.ndarray:
            """Extract (n_total, n_tracked, ...) view matching tracked agent slots."""
            if both_sides:
                return arr[:, :n_act]
            return np.concatenate((arr[blue_sl, :ts], arr[red_sl, ts:n_act]), axis=0)

        km_caches_sp: dict[int, StaticBlueprintCache] = {}
        use_swm_sight_sp = bool(
            track_occ and occ_head is not None and getattr(occ_head, "use_swm_sighting_mem", False)
        )
        swm_sight_carry_sp: torch.Tensor | None = (
            torch.zeros((n_total * ts, 2, occ_grid_g, occ_grid_g), device=device, dtype=torch.float32)
            if use_swm_sight_sp
            else None
        )
        swm_fov_sp_t: torch.Tensor | None = (
            torch.from_numpy(
                np.repeat(np.asarray([float(s.fov_deg) for s in specs], dtype=np.float32), ts)
            ).to(device=device)
            if use_swm_sight_sp
            else None
        )
        swm_vr_sp_t: torch.Tensor | None = (
            torch.from_numpy(
                np.repeat(np.asarray([_spec_vision_range(s) for s in specs], dtype=np.float32), ts)
            ).to(device=device)
            if use_swm_sight_sp
            else None
        )
        solid_sg_sp_t: torch.Tensor | None = (
            compute_static_solid_grid_torch(
                torch.from_numpy(static_tiles_all).to(device=device),
                grid_size=occ_grid_g,
                block_low_cover_clear=True,
                env_dims=env_dims_env_np,
                active_crop=swm_active_crop_sp,
            )
            .unsqueeze(1)
            .expand(n_total, ts, occ_n_cells)
            .reshape(n_total * ts, occ_n_cells)
            if (use_swm_sight_sp and static_tiles_all is not None)
            else None
        )
        lc_dil_sp_t: torch.Tensor | None = (
            compute_low_cover_dilated_torch(torch.from_numpy(static_tiles_all).to(device=device))
            if (use_swm_sight_sp and static_tiles_all is not None)
            else None
        )
        lc_env_sp_t: torch.Tensor | None = (
            torch.repeat_interleave(torch.arange(n_total, device=device, dtype=torch.long), ts)
            if use_swm_sight_sp
            else None
        )
        swm_sight_grid_sp: torch.Tensor | None = None
        unk_fov, unk_live_swept = _env_unknown_map_params(env) if (unknown_map and is_neural) else (100.0, True)
        loop_ticks = round_loop_ticks(specs)
        for t in range(loop_ticks):
            live_e = ~done
            if not bool(live_e.any()):
                break

            if call_all is not None:
                call_all.fill(0)
            if both_sides:
                assert blue_bot is not None and red_bot is not None
                bm, ba, bs_ = blue_bot.act_batch(obs, team=0, team_size=ts)
                rm, ra, rs_ = red_bot.act_batch(obs, team=1, team_size=ts)
                move[:, :ts], aim[:, :ts], act[:, :ts] = bm, ba, bs_
                move[:, ts:n_act], aim[:, ts:n_act], act[:, ts:n_act] = rm, ra, rs_
                if call_all is not None:
                    bc = getattr(blue_bot, "last_callouts", None)
                    rc = getattr(red_bot, "last_callouts", None)
                    if bc is not None:
                        call_all[:, :ts] = bc
                    if rc is not None:
                        call_all[:, ts:n_act] = rc
            elif is_neural:
                assert learner_pol is not None and opp_red is not None and opp_blue is not None
                if unknown_map:
                    obs_learner = ablate_unknown_map_obs(
                        obs, fov_deg=unk_fov, live_swept_nav=unk_live_swept
                    )
                elif ablate_nav_bfs:
                    obs_learner = ablate_nav_bfs_obs(obs)
                else:
                    obs_learner = obs
                pending = learner_pol.act_batch_async(
                    obs_learner,
                    team=learner_team_arr,
                    team_size=ts,
                    **_km_call_kwargs(
                        learner_pol,
                        env,
                        km_caches_sp,
                        team=learner_team_arr,
                        team_size=ts,
                        known_map=(not unknown_map),
                        fallback_env_dims=env_dims_env_np,
                    ),
                )
                if not bool(done[blue_sl].all()):
                    rm, ra, rs_ = opp_red.act_batch(
                        _slice_batch_obs(obs, blue_sl),
                        team=1,
                        team_size=ts,
                        **_km_call_kwargs(opp_red, env, km_caches_sp, team=1, team_size=ts, env_indices=blue_sl),
                    )
                    move[blue_sl, ts:n_act], aim[blue_sl, ts:n_act], act[blue_sl, ts:n_act] = rm, ra, rs_
                    if call_all is not None:
                        rc = getattr(opp_red, "last_callouts", None)
                        if rc is not None:
                            call_all[blue_sl, ts:n_act] = rc
                if not bool(done[red_sl].all()):
                    bm, ba, bs_ = opp_blue.act_batch(
                        _slice_batch_obs(obs, red_sl),
                        team=0,
                        team_size=ts,
                        **_km_call_kwargs(opp_blue, env, km_caches_sp, team=0, team_size=ts, env_indices=red_sl),
                    )
                    move[red_sl, :ts], aim[red_sl, :ts], act[red_sl, :ts] = bm, ba, bs_
                    if call_all is not None:
                        bc = getattr(opp_blue, "last_callouts", None)
                        if bc is not None:
                            call_all[red_sl, :ts] = bc
                lm, la, ls_ = learner_pol.finish_batch_async(pending)
                move[blue_sl, :ts], aim[blue_sl, :ts], act[blue_sl, :ts] = lm[blue_sl], la[blue_sl], ls_[blue_sl]
                move[red_sl, ts:n_act], aim[red_sl, ts:n_act], act[red_sl, ts:n_act] = lm[red_sl], la[red_sl], ls_[red_sl]
                if call_all is not None:
                    lc = getattr(learner_pol, "last_callouts", None)
                    if lc is not None:
                        call_all[blue_sl, :ts] = lc[blue_sl]
                        call_all[red_sl, ts:n_act] = lc[red_sl]
            else:
                assert l_bot_b is not None and l_bot_r is not None and opp_red is not None and opp_blue is not None
                if not bool(done[blue_sl].all()):
                    obs_b = _slice_batch_obs(obs, blue_sl)
                    bm, ba, bs_ = l_bot_b.act_batch(obs_b, team=0, team_size=ts)
                    rm, ra, rs_ = opp_red.act_batch(
                        obs_b,
                        team=1,
                        team_size=ts,
                        **_km_call_kwargs(opp_red, env, km_caches_sp, team=1, team_size=ts, env_indices=blue_sl),
                    )
                    move[blue_sl, :ts], aim[blue_sl, :ts], act[blue_sl, :ts] = bm, ba, bs_
                    move[blue_sl, ts:n_act], aim[blue_sl, ts:n_act], act[blue_sl, ts:n_act] = rm, ra, rs_
                    if call_all is not None:
                        bc = getattr(l_bot_b, "last_callouts", None)
                        rc = getattr(opp_red, "last_callouts", None)
                        if bc is not None:
                            call_all[blue_sl, :ts] = bc
                        if rc is not None:
                            call_all[blue_sl, ts:n_act] = rc
                if not bool(done[red_sl].all()):
                    obs_r = _slice_batch_obs(obs, red_sl)
                    bm, ba, bs_ = opp_blue.act_batch(
                        obs_r,
                        team=0,
                        team_size=ts,
                        **_km_call_kwargs(opp_blue, env, km_caches_sp, team=0, team_size=ts, env_indices=red_sl),
                    )
                    rm, ra, rs_ = l_bot_r.act_batch(obs_r, team=1, team_size=ts)
                    move[red_sl, :ts], aim[red_sl, :ts], act[red_sl, :ts] = bm, ba, bs_
                    move[red_sl, ts:n_act], aim[red_sl, ts:n_act], act[red_sl, ts:n_act] = rm, ra, rs_
                    if call_all is not None:
                        bc = getattr(opp_blue, "last_callouts", None)
                        rc = getattr(l_bot_r, "last_callouts", None)
                        if bc is not None:
                            call_all[red_sl, :ts] = bc
                        if rc is not None:
                            call_all[red_sl, ts:n_act] = rc

            pre_so_all = obs.self_obs[:, :n_act].copy()
            pre_ray_all = obs.ray_obs[:, :n_act].copy() if obs.ray_obs is not None else None
            pre_tm_all = obs.token_mask[:, :n_act].copy()
            pre_tok_all = obs.tokens[:, :n_act].copy()
            pre_gs = obs.global_state.copy()
            pre_posture_all = env.get_agent_posture()[:, :n_act].copy() if has_posture_api else None
            pre_auto_all = env.get_auto_posture_flags()[:, :n_act].copy() if has_auto_posture_api else None
            pre_slam_tr = (
                _extract_tracked_view(obs.slam_obs[:, :n_act]).copy()
                if (use_slam and obs.slam_obs is not None)
                else None
            )
            pre_nav_tr = (
                _extract_tracked_view(obs.nav_obs[:, :n_act]).copy()
                if (use_nav and obs.nav_obs is not None)
                else None
            )

            pre_so_tr = _extract_tracked_view(pre_so_all)
            pre_ray_tr = _extract_tracked_view(pre_ray_all) if pre_ray_all is not None else None
            pre_tm_tr = _extract_tracked_view(pre_tm_all)
            pre_tok_tr = _extract_tracked_view(pre_tok_all)
            pre_turn_bloom_tr = (
                _extract_tracked_view(env_turn_bloom_v).copy()
                if env_turn_bloom_v is not None
                else None
            )
            cmd_move_tr = _extract_tracked_view(move[:, :n_act])
            cmd_stance_tr = _extract_tracked_view(act[:, :n_act])
            pre_posture_tr = _extract_tracked_view(pre_posture_all) if pre_posture_all is not None else None
            pre_auto_tr = _extract_tracked_view(pre_auto_all) if pre_auto_all is not None else None

            pre_vault_tr = pre_so_tr[..., 37] > 0.5
            vis_tok_mask = (pre_tm_tr > 0) & (pre_tok_tr[..., 1] > 0.5)
            has_vis_en_tr = vis_tok_mask.any(axis=-1)
            is_combat_tr = has_vis_en_tr | (cmd_stance_tr == 2)
            is_cmd_move_tr = (cmd_move_tr & 0x7F) != 0

            pre_alive_tr = (pre_so_tr[..., 8] > 0.5) & live_e[:, None]
            pre_alive_ticks += int(pre_alive_tr.sum())
            so36_tr = pre_so_tr[..., 36]
            in_cover_hold_tr = pre_alive_tr & (so36_tr >= 0.45)
            crouch_lean_tr = pre_alive_tr & (so36_tr > 0.75)
            cover_hold_ticks += int(in_cover_hold_tr.sum())
            crouch_lean_ticks += int(crouch_lean_tr.sum())
            if pre_posture_tr is not None:
                lean_bit_tr = (pre_posture_tr & (_POSTURE_BIT_LEAN_LEFT | _POSTURE_BIT_LEAN_RIGHT)) != 0
                crouch_bit_tr = (pre_posture_tr & _POSTURE_BIT_CROUCH) != 0
                prone_bit_tr = (pre_posture_tr & _POSTURE_BIT_PRONE) != 0
                lean_ticks += int((pre_alive_tr & lean_bit_tr).sum())
                crouch_only_ticks += int((pre_alive_tr & crouch_bit_tr & (~prone_bit_tr) & (~lean_bit_tr)).sum())
            idle_in_cover_ticks += int((in_cover_hold_tr & (~is_cmd_move_tr)).sum())

            combat_alive_tr = pre_alive_tr & is_combat_tr
            transit_alive_tr = pre_alive_tr & (~is_combat_tr)
            transit_move_tr = transit_alive_tr & is_cmd_move_tr
            combat_alive_ticks += int(combat_alive_tr.sum())
            transit_alive_ticks += int(transit_alive_tr.sum())
            transit_move_ticks += int(transit_move_tr.sum())
            combat_crouch_lean_ticks += int((combat_alive_tr & crouch_lean_tr).sum())
            transit_crouch_lean_ticks += int((transit_alive_tr & crouch_lean_tr).sum())
            if pre_auto_tr is not None:
                true_in_cover_tr = pre_alive_tr & ((pre_auto_tr & 1) != 0)
                stand_adj_wall_only_tr = in_cover_hold_tr & (so36_tr <= 0.75) & (~true_in_cover_tr)
                true_in_cover_ticks += int(true_in_cover_tr.sum())
                stand_adj_wall_only_ticks += int(stand_adj_wall_only_tr.sum())
                combat_true_in_cover_ticks += int((combat_alive_tr & true_in_cover_tr).sum())
                transit_move_wall_only_ticks += int((transit_move_tr & stand_adj_wall_only_tr).sum())

            # (b) Enemy-aware backpedal decomposition (pre-step state & command)
            ca_tr = pre_so_tr[..., 4].astype(np.float64)
            sa_tr = pre_so_tr[..., 5].astype(np.float64)
            vx_tr = pre_so_tr[..., 2].astype(np.float64) * 10.0
            vy_tr = pre_so_tr[..., 3].astype(np.float64) * 10.0
            spd_tr = np.hypot(vx_tr, vy_tr)
            vel_mov_tr = pre_alive_tr & (spd_tr > 0.5)
            vel_dot_tr = (vx_tr * ca_tr + vy_tr * sa_tr) / np.maximum(spd_tr, 1e-6)
            vel_bp_tr = vel_mov_tr & (vel_dot_tr < -0.25)

            cmd_dir_tr, cmd_dot_tr = _cmd_move_dot_aim_np(cmd_move_tr, ca_tr, sa_tr)
            cmd_mov_tr = pre_alive_tr & (cmd_dir_tr != 0)
            cmd_bp_tr = cmd_mov_tr & (cmd_dot_tr < -0.25)

            vel_lag_tr = vel_bp_tr & (~cmd_bp_tr)

            vel_moving_ticks += int(vel_mov_tr.sum())
            vel_bp_ticks += int(vel_bp_tr.sum())
            cmd_moving_ticks += int(cmd_mov_tr.sum())
            cmd_bp_ticks += int(cmd_bp_tr.sum())
            vel_inertia_lag_ticks += int(vel_lag_tr.sum())

            for mid in unique_mids:
                em = env_map_ids == mid
                pm_vel_mov[mid] += int(vel_mov_tr[em].sum())
                pm_vel_bp[mid] += int(vel_bp_tr[em].sum())
                pm_cmd_mov_bp[mid] += int(cmd_mov_tr[em].sum())
                pm_cmd_bp[mid] += int(cmd_bp_tr[em].sum())

            if bool(vel_bp_tr.any()):
                gs_ag = pre_gs[:, 16 : 16 + 4 * n_act].reshape(n_total, n_act, 4)
                for e_i, a_i in np.argwhere(vel_bp_tr):
                    e_int, a_int = int(e_i), int(a_i)
                    v_spd = float(spd_tr[e_int, a_int])
                    vhx = float(vx_tr[e_int, a_int]) / max(v_spd, 1e-6)
                    vhy = float(vy_tr[e_int, a_int]) / max(v_spd, 1e-6)
                    if bool(has_vis_en_tr[e_int, a_int]):
                        vm = vis_tok_mask[e_int, a_int]
                        vrx = pre_tok_tr[e_int, a_int, vm, 6].astype(np.float64) * 32.0
                        vry = pre_tok_tr[e_int, a_int, vm, 7].astype(np.float64) * 32.0
                        vd = np.hypot(vrx, vry)
                        vcos = (vhx * vrx + vhy * vry) / np.maximum(vd, 1e-6)
                        if bool((vcos > 0.25).any()):
                            bp_toward_vis += 1
                        else:
                            bp_retreat_vis += 1
                    else:
                        ag_team = (0 if a_int < ts else 1) if both_sides else int(learner_team_arr[e_int])
                        en_sl = slice(ts, n_act) if ag_team == 0 else slice(0, ts)
                        en_al = gs_ag[e_int, en_sl, 2] > 1e-4
                        if bool(en_al.any()):
                            ego_x = float(pre_so_tr[e_int, a_int, 0]) * float(OBS_POS_SCALE)
                            ego_y = float(pre_so_tr[e_int, a_int, 1]) * float(OBS_POS_SCALE)
                            ex = gs_ag[e_int, en_sl, 0][en_al].astype(np.float64) * float(OBS_POS_SCALE)
                            ey = gs_ag[e_int, en_sl, 1][en_al].astype(np.float64) * float(OBS_POS_SCALE)
                            ux = ex - ego_x
                            uy = ey - ego_y
                            ud = np.hypot(ux, uy)
                            ucos = (vhx * ux + vhy * uy) / np.maximum(ud, 1e-6)
                            if bool((ucos > 0.5).any()):
                                bp_toward_unseen += 1
                            else:
                                bp_pure_transit += 1
                        else:
                            bp_pure_transit += 1

            # Update causal team-contact flag every tick (never skipped between stride ticks).
            if track_occ:
                team_ever_seen_contact |= (has_vis_en_tr & pre_alive_tr).any(axis=1)
            if use_swm_sight_sp and swm_sight_carry_sp is not None:
                so_sg_t = torch.from_numpy(np.ascontiguousarray(pre_so_tr.reshape(n_total * ts, -1))).to(
                    device=device, dtype=torch.float32
                )
                tk_sg_t = torch.from_numpy(
                    np.ascontiguousarray(pre_tok_tr.reshape(n_total * ts, pre_tok_tr.shape[-2], pre_tok_tr.shape[-1]))
                ).to(device=device, dtype=torch.float32)
                tm_sg_t = torch.from_numpy(
                    np.ascontiguousarray(pre_tm_tr.reshape(n_total * ts, pre_tm_tr.shape[-1]))
                ).to(device=device, dtype=torch.float32)
                cf_sg_sp_t: torch.Tensor | None = None
                if (
                    bool(getattr(occ_head, "swm_sighting_clear_fov", True))
                    and pre_ray_tr is not None
                    and swm_fov_sp_t is not None
                    and swm_vr_sp_t is not None
                ):
                    ro_sg_t = torch.from_numpy(
                        np.ascontiguousarray(
                            pre_ray_tr.reshape(n_total * ts, pre_ray_tr.shape[-2], pre_ray_tr.shape[-1])
                        )
                    ).to(device=device, dtype=torch.float32)
                    cf_sg_sp_t = compute_honest_clear_fov_mask_torch(
                        so_sg_t,
                        ro_sg_t,
                        solid_sg_sp_t,
                        grid_size=occ_grid_g,
                        fov_deg=swm_fov_sp_t,
                        vision_range=swm_vr_sp_t,
                        low_cover_dil=lc_dil_sp_t,
                        low_cover_env_idx=lc_env_sp_t,
                        apply_prone_conceal_cap=True,
                        env_dims=env_dims_swm_t,
                        active_crop=swm_active_crop_sp,
                    )
                swm_sight_carry_sp, swm_sight_grid_sp = step_entity_sighting_grid(
                    swm_sight_carry_sp,
                    so_sg_t,
                    tk_sg_t,
                    tm_sg_t,
                    grid_size=occ_grid_g,
                    env_dims=env_dims_swm_t,
                    clear_fov_mask=cf_sg_sp_t,
                    active_crop=swm_active_crop_sp,
                )

            # (c) Occluded-only belief-ghost error & violations + R2 occupancy/LOS/h_t probes
            need_occ_now = bool(track_occ and (t % g_stride == 0))
            need_ghost_now = bool(track_ghosts and (t % g_stride == 0))
            need_probe_now = bool(track_ht_probe and (t % probe_stride == 0))
            if need_ghost_now or need_occ_now or need_probe_now:
                assert learner_pol is not None and learner_pol.state is not None
                with torch.inference_mode():
                    st_h = learner_pol.state.prev_h
                    st_hsoc = learner_pol.state.h_social
                    z_soc = _normalize_social_hidden(learner_or_name, st_hsoc)
                    z_opp = z_soc[..., learner_or_name.team_dim :]
                    ghosts_np = (
                        learner_or_name.jepa.predict_belief_ghosts(z_opp.to(st_h.dtype), st_h)
                        .float()
                        .cpu()
                        .numpy()
                        .reshape(n_total, ts, -1, 3)
                        if need_ghost_now
                        else None
                    )
                    if need_occ_now:
                        assert occ_head is not None and solid_g_t is not None and cell_sf_t is not None
                        so_occ_t = torch.from_numpy(
                            np.ascontiguousarray(pre_so_tr.reshape(n_total * ts, -1))
                        ).to(device=st_h.device, dtype=st_h.dtype)
                        csf_exp = cell_sf_t.unsqueeze(1).expand(
                            n_total, ts, occ_n_cells, cell_sf_t.shape[-1]
                        ).reshape(n_total * ts, occ_n_cells, cell_sf_t.shape[-1])
                        slam_occ_t = (
                            torch.from_numpy(
                                np.ascontiguousarray(pre_slam_tr.reshape(n_total * ts, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS))
                            ).to(device=st_h.device, dtype=torch.float32)
                            if (use_slam and pre_slam_tr is not None)
                            else None
                        )
                        smem_occ_t = (
                            learner_pol.state.h_spatial_mem.to(device=st_h.device, dtype=torch.float32)
                            if (use_smem and learner_pol.state.h_spatial_mem is not None)
                            else None
                        )
                        occ_lg, occ_any_lg = occ_head.predict_occupancy_logits(
                            st_h,
                            z_opp.to(st_h.dtype),
                            self_obs=so_occ_t,
                            cell_static_feats=csf_exp,
                            slam_obs=slam_occ_t,
                            spatial_mem=smem_occ_t,
                            sighting_grid=swm_sight_grid_sp,
                            env_dims=env_dims_swm_t,
                            mem_dims=env_dims_swm_t,
                        )
                        # Zero-context baseline intentionally omits sighting_grid to measure pure static prior.
                        occ_z_lg, _ = occ_head.predict_occupancy_logits(
                            torch.zeros_like(st_h),
                            torch.zeros_like(z_opp, dtype=st_h.dtype),
                            self_obs=so_occ_t,
                            cell_static_feats=csf_exp,
                            env_dims=env_dims_swm_t,
                            mem_dims=env_dims_swm_t,
                        )
                        occ_lg_f = occ_lg.float()
                        occ_p_unm_t = F.softmax(occ_lg_f, dim=-1)
                        sm_exp = solid_g_t.unsqueeze(1).expand(n_total, ts, occ_n_cells).reshape(n_total * ts, occ_n_cells)
                        eff_sm = sm_exp & (~sm_exp.all(dim=-1, keepdim=True))
                        occ_p_msk_t = F.softmax(occ_lg_f.masked_fill(eff_sm, -1e9), dim=-1)
                        occ_p_zctx_t = F.softmax(occ_z_lg.float().masked_fill(eff_sm, -1e9), dim=-1)
                        occ_any_p_t = torch.sigmoid(occ_any_lg.float())
                        ego_xy_t = torch.from_numpy(
                            np.ascontiguousarray(pre_so_tr[..., 0:2].reshape(n_total * ts, 2))
                        ).to(device=occ_p_msk_t.device, dtype=torch.float32)
                        occ_min_dist = (
                            (1.5 * env_dims_swm_t / float(occ_grid_g))
                            if (swm_active_crop_sp and env_dims_swm_t is not None)
                            else (1.5 * occ_cell_m)
                        )
                        occ_topk_t = occ_head.extract_top_k_ghosts(
                            occ_p_msk_t,
                            ego_xy_t,
                            k=3,
                            min_dist_m=occ_min_dist,
                            any_prob=occ_any_p_t,
                            env_dims=env_dims_swm_t,
                        )
                        if not occ_is_only:
                            vis_lg_t = occ_head.predict_visibility_logits(
                                st_h,
                                z_opp.to(st_h.dtype),
                                self_obs=so_occ_t,
                                slam_obs=slam_occ_t,
                                spatial_mem=smem_occ_t,
                                env_dims=env_dims_swm_t,
                                mem_dims=env_dims_swm_t,
                            )
                            vis_los_prob_np = torch.sigmoid(vis_lg_t[..., 0].float()).cpu().numpy().reshape(n_total, ts)
                        else:
                            vis_los_prob_np = None
                        occ_p_unm_np = occ_p_unm_t.cpu().numpy().reshape(n_total, ts, occ_n_cells)
                        occ_p_msk_np = occ_p_msk_t.cpu().numpy().reshape(n_total, ts, occ_n_cells)
                        occ_p_zctx_np = occ_p_zctx_t.cpu().numpy().reshape(n_total, ts, occ_n_cells)
                        occ_any_p_np = occ_any_p_t.cpu().numpy().reshape(n_total, ts)
                        occ_topk_np = occ_topk_t.cpu().numpy().reshape(n_total, ts, 3, 3)
                    else:
                        occ_p_unm_np = None
                        occ_p_msk_np = None
                        occ_p_zctx_np = None
                        occ_any_p_np = None
                        occ_topk_np = None
                        vis_los_prob_np = None
                    st_h_np = (
                        st_h.float().cpu().numpy().reshape(n_total, ts, -1)
                        if need_probe_now
                        else None
                    )

                gs_ag = pre_gs[:, 16 : 16 + 4 * n_act].reshape(n_total, n_act, 4)
                k_ghosts = ghosts_np.shape[2] if ghosts_np is not None else 0
                _ht_pending_step = []

                for e_int in np.flatnonzero(live_e):
                    e_i = int(e_int)
                    l_team = int(learner_team_arr[e_i])
                    mid = int(env_map_ids[e_i])
                    dw_e, dh_e = map_dims(mid)
                    en_base = ts if l_team == 0 else 0
                    en_sl = slice(en_base, en_base + ts)
                    en_xy_norm = gs_ag[e_i, en_sl, 0:2].astype(np.float64)
                    en_alive = gs_ag[e_i, en_sl, 2] > 1e-4
                    tiles_e = tiles_all[e_i]
                    base_fov = float(specs[e_i].fov_deg)
                    base_vr = float(specs[e_i].vision_range)
                    rf_e = int(specs[e_i].rule_flags)
                    is_realism_e = bool(rf_e & RULE_TACTICAL_REALISM)
                    smoke_cqb_e = bool(rf_e & int(RULE_SMOKE_CQB_LOS))
                    solid_e = solid_g_all[e_i] if (solid_g_all is not None) else None
                    env_smoke_xyr = (
                        _read_active_env_smokes(env, env_smoke_active_v, e_i)
                        if (need_ghost_now or need_occ_now)
                        else []
                    )

                    for a_i in range(ts):
                        if not bool(pre_alive_tr[e_i, a_i]):
                            continue
                        ego_x_n = float(pre_so_tr[e_i, a_i, 0])
                        ego_y_n = float(pre_so_tr[e_i, a_i, 1])
                        ego_x = ego_x_n * float(OBS_POS_SCALE)
                        ego_y = ego_y_n * float(OBS_POS_SCALE)
                        ca_a = float(pre_so_tr[e_i, a_i, 4])
                        sa_a = float(pre_so_tr[e_i, a_i, 5])

                        # R2 h_t linear-probe sample collection (vectorized live-tile 0.25m swept disk r=0.65m)
                        if need_probe_now and st_h_np is not None:
                            sol_e_mv = (
                                (tiles_e == TILE_WALL)
                                | (tiles_e == TILE_THIN_COVER)
                                | (tiles_e == TILE_LOW_COVER)
                                | (tiles_e == TILE_DOOR)
                            )
                            dca = ca_a * _k8_cos - sa_a * _k8_sin
                            dsa = sa_a * _k8_cos + ca_a * _k8_sin
                            w_dx = _MOVE_DIR_VEC_ARR[1:9, 0]
                            w_dy = _MOVE_DIR_VEC_ARR[1:9, 1]
                            px16 = np.concatenate([ego_x + 0.25 * dca, ego_x + 0.25 * w_dx])
                            py16 = np.concatenate([ego_y + 0.25 * dsa, ego_y + 0.25 * w_dy])
                            hit16 = _disk_collides_tiles_vec_np(sol_e_mv, px16, py16, 0.65)
                            aim8_lbl = hit16[:8].astype(np.float32)
                            world8_lbl = hit16[8:].astype(np.float32)
                            cmv = int(cmd_move_tr[e_i, a_i])
                            cmd_lbl, cmd_ok = _select_cmd_move_probe_label(cmv, aim8_lbl, world8_lbl)
                            _ht_pending_step.append(
                                (e_i, a_i, st_h_np[e_i, a_i].copy(), aim8_lbl, world8_lbl, cmd_lbl, cmd_ok)
                            )

                        if not (need_ghost_now or need_occ_now):
                            continue

                        is_scout = bool(pre_so_tr[e_i, a_i, 12] > 0.5)
                        eff_fov = min(360.0, max(10.0, base_fov + (20.0 if is_scout else 0.0)))
                        chf_a = math.cos(math.radians(eff_fov * 0.5))
                        ego_idx = (0 if l_team == 0 else ts) + a_i
                        ego_blind_ticks = int(round(float(pre_so_tr[e_i, a_i, 40]) * 40.0))
                        ego_turn_bloom = (
                            float(env_turn_bloom_v[e_i, ego_idx])
                            if env_turn_bloom_v is not None
                            else 0.0
                        )

                        # Full-env active smoke clouds (fallback to TOK_SMOKE only if env ptr unavailable)
                        if env_smoke_active_v is not None:
                            smoke_xyr = env_smoke_xyr
                        else:
                            sm_mask = (pre_tm_tr[e_i, a_i] > 0) & (pre_tok_tr[e_i, a_i, :, 3] > 0.5)
                            smoke_xyr = []
                            if bool(sm_mask.any()):
                                sm_toks = pre_tok_tr[e_i, a_i, sm_mask]
                                for row in sm_toks:
                                    smoke_xyr.append(
                                        (
                                            ego_x + float(row[6]) * 32.0,
                                            ego_y + float(row[7]) * 32.0,
                                            float(row[11]) * 10.0,
                                        )
                                    )
                        eff_vr_a = _agent_eff_vision_range(
                            base_vr,
                            rf_e,
                            ego_x,
                            ego_y,
                            ego_turn_bloom,
                            ego_blind_ticks,
                            smoke_xyr,
                        )

                        ego_p = int(pre_posture_tr[e_i, a_i]) if pre_posture_tr is not None else 0
                        ego_vault = bool(pre_so_tr[e_i, a_i, 37] > 0.5)
                        eye_x, eye_y = _lean_eye_xy(ego_x, ego_y, ca_a, sa_a, ego_p)
                        ego_sight_z = _sight_z_from_posture(ego_p, vaulting=ego_vault)

                        # Visible enemy tokens (relative norm coords for exclusion & world coords for on_visible)
                        vm = vis_tok_mask[e_i, a_i]
                        vis_rel_norm = pre_tok_tr[e_i, a_i, vm, 6:8].astype(np.float64) * 0.5
                        vis_world_xy = (
                            np.column_stack(
                                (
                                    eye_x + pre_tok_tr[e_i, a_i, vm, 6].astype(np.float64) * 32.0,
                                    eye_y + pre_tok_tr[e_i, a_i, vm, 7].astype(np.float64) * 32.0,
                                )
                            )
                            if bool(vm.any())
                            else np.zeros((0, 2), dtype=np.float64)
                        )

                        # Strictly occluded alive enemies ONLY (exclude visible within 0.03 norm dist; NO fallback!)
                        rel_en = np.clip(en_xy_norm - np.array([ego_x_n, ego_y_n]), -1.0, 1.0)
                        if vis_rel_norm.shape[0] > 0:
                            dv = rel_en[:, None, :] - vis_rel_norm[None, :, :]
                            is_vis_en = (dv * dv).sum(axis=-1).min(axis=-1) < (0.03 * 0.03)
                        else:
                            is_vis_en = np.zeros(ts, dtype=bool)
                        occ_en = en_alive & (~is_vis_en)
                        occ_idxs = np.flatnonzero(occ_en)

                        # R2 Occupancy Belief & Visibility evaluation
                        if (
                            need_occ_now
                            and occ_p_unm_np is not None
                            and occ_p_msk_np is not None
                            and occ_topk_np is not None
                            and solid_e is not None
                        ):
                            p_u = occ_p_unm_np[e_i, a_i].astype(np.float64)
                            p_m = occ_p_msk_np[e_i, a_i].astype(np.float64)
                            cf_mask_g = _compute_cell_clear_fov_mask_np(
                                tiles_e,
                                solid_e,
                                eye_x,
                                eye_y,
                                ca_a,
                                sa_a,
                                chf_a,
                                eff_vr_a,
                                smoke_xyr,
                                grid_size=occ_grid_g,
                                obs_sight_z=ego_sight_z,
                                smoke_cqb_los=smoke_cqb_e,
                                env_dim=(dw_e if swm_active_crop_sp else None),
                            )
                            occ_imp_samples += 1
                            occ_unm_solid_sum += float(p_u[solid_e].sum())
                            occ_unm_fov_sum += float(p_u[cf_mask_g].sum())
                            occ_msk_fov_sum += float(p_m[cf_mask_g].sum())
                            occ_fov_frac_sum += float(cf_mask_g.mean())
                            if e_i < len(occ_oob_by_ep):
                                occ_out_dim_sum += float(p_u[occ_oob_by_ep[e_i]].sum())
                            if occ_any_p_np is not None:
                                occ_any_scores.append(float(occ_any_p_np[e_i, a_i]))
                                occ_any_labels.append(1.0 if occ_idxs.size > 0 else 0.0)

                            # Derived top-K 1x1-tile point violations (apples-to-apples vs R1)
                            tk_rel = occ_topk_np[e_i, a_i, :, :2].astype(np.float64)
                            for k_i in range(3):
                                gx = ego_x + float(tk_rel[k_i, 0]) * float(OBS_POS_SCALE)
                                gy = ego_y + float(tk_rel[k_i, 1]) * float(OBS_POS_SCALE)
                                is_oob = gx < 0.0 or gx >= float(MAP_W) or gy < 0.0 or gy >= float(MAP_H)
                                is_logical_oob = gx < 0.0 or gx >= float(dw_e) or gy < 0.0 or gy >= float(dh_e)
                                is_sol = False
                                is_cfov = False
                                if not is_oob:
                                    tv_g = int(tiles_e[int(math.floor(gy)), int(math.floor(gx))])
                                    if tv_g in _TILE_TO_SNAG_CAUSE:
                                        is_sol = True
                                    else:
                                        is_cfov = _check_ghost_clear_fov(
                                            tiles_e,
                                            eye_x,
                                            eye_y,
                                            ca_a,
                                            sa_a,
                                            chf_a,
                                            eff_vr_a,
                                            smoke_xyr,
                                            gx,
                                            gy,
                                            obs_sight_z=ego_sight_z,
                                            smoke_cqb_los=smoke_cqb_e,
                                        )
                                is_onv = False
                                if vis_world_xy.shape[0] > 0:
                                    d2_v = (vis_world_xy[:, 0] - gx) ** 2 + (vis_world_xy[:, 1] - gy) ** 2
                                    is_onv = bool((d2_v <= (0.03 * 64.0) ** 2).any())
                                occ_topk_viol["samples"] += 1
                                if is_logical_oob:
                                    occ_topk_viol["logical_oob"] += 1
                                if is_oob:
                                    occ_topk_viol["oob"] += 1
                                elif is_sol:
                                    occ_topk_viol["solid"] += 1
                                elif is_cfov:
                                    occ_topk_viol["clear_fov"] += 1
                                if is_onv:
                                    occ_topk_viol["on_vis"] += 1

                            # Visibility / enemy-LOS ground truth (skipped on occ_only sidecar heads)
                            if vis_los_prob_np is not None:
                                ego_muzzle_rev = (
                                    (int(env_shield_raise_cd_v[e_i, ego_idx]) >> 4) & 0x0F
                                    if env_shield_raise_cd_v is not None
                                    else 0
                                )
                                in_los_gt = False
                                for j_en in np.flatnonzero(en_alive):
                                    en_idx = en_base + int(j_en)
                                    ex_w = float(en_xy_norm[j_en, 0]) * float(OBS_POS_SCALE)
                                    ey_w = float(en_xy_norm[j_en, 1]) * float(OBS_POS_SCALE)
                                    en_p = int(pre_posture_all[e_i, en_idx]) if pre_posture_all is not None else 0
                                    en_vault = bool(pre_so_all[e_i, en_idx, 37] > 0.5)
                                    en_eye_x, en_eye_y = _lean_eye_xy(
                                        ex_w,
                                        ey_w,
                                        float(pre_so_all[e_i, en_idx, 4]),
                                        float(pre_so_all[e_i, en_idx, 5]),
                                        en_p,
                                    )
                                    if _enemy_has_los_to_ego(
                                        tiles_e,
                                        ego_eye_x=eye_x,
                                        ego_eye_y=eye_y,
                                        ego_posture=ego_p,
                                        ego_vault=ego_vault,
                                        en_eye_x=en_eye_x,
                                        en_eye_y=en_eye_y,
                                        en_posture=en_p,
                                        en_vault=en_vault,
                                        base_vr=base_vr,
                                        smoke_xyr=env_smoke_xyr,
                                        smoke_cqb_los=smoke_cqb_e,
                                        en_blind_ticks=int(round(float(pre_so_all[e_i, en_idx, 40]) * 40.0)),
                                        en_turn_bloom=(
                                            float(env_turn_bloom_v[e_i, en_idx])
                                            if env_turn_bloom_v is not None
                                            else 0.0
                                        ),
                                        en_x=ex_w,
                                        en_y=ey_w,
                                        ego_muzzle_reveal=ego_muzzle_rev,
                                        rule_flags=rf_e,
                                    ):
                                        in_los_gt = True
                                        break
                                lp_val = float(vis_los_prob_np[e_i, a_i])
                                gt_val = 1.0 if in_los_gt else 0.0
                                vis_los_scores.append(lp_val)
                                vis_los_labels.append(gt_val)
                                if not bool(has_vis_en_tr[e_i, a_i]):
                                    vis_los_blind_scores.append(lp_val)
                                    vis_los_blind_labels.append(gt_val)

                            # Strictly occluded NLL + O(1) LOEO counts + decayed ENEMY_MEM prior
                            if occ_idxs.size > 0:
                                occ_ex, occ_ey = _norm_pos_to_grid_xy(
                                    en_xy_norm[occ_idxs, 0],
                                    en_xy_norm[occ_idxs, 1],
                                    occ_grid_g,
                                    env_dim=(dw_e if swm_active_crop_sp else None),
                                )
                                occ_cells = occ_ey * occ_grid_g + occ_ex
                                q_vec = np.zeros(occ_n_cells, dtype=np.float64)
                                np.add.at(q_vec, occ_cells, 1.0 / float(occ_cells.size))
                                nll_u = float(-np.log(np.maximum(p_u[occ_cells], 1e-12)).mean())
                                nll_m = float(-np.log(np.maximum(p_m[occ_cells], 1e-12)).mean())
                                p_zc = occ_p_zctx_np[e_i, a_i].astype(np.float64) if occ_p_zctx_np is not None else p_u
                                nll_zc = float(-np.log(np.maximum(p_zc[occ_cells], 1e-12)).mean())

                                ego8_x, ego8_y = _norm_pos_to_grid_xy(ego_x_n, ego_y_n, 8)
                                ego8_c = int(ego8_y) * 8 + int(ego8_x)

                                sk = (mid, l_team)
                                sek = (e_i, mid, l_team)
                                ek = (mid, l_team, ego8_c)
                                eek = (e_i, mid, l_team, ego8_c)
                                if sk not in occ_loeo_side_tot:
                                    occ_loeo_side_tot[sk] = np.zeros(occ_n_cells, dtype=np.float64)
                                    occ_loeo_side_n[sk] = 0.0
                                occ_loeo_side_tot[sk] += q_vec
                                occ_loeo_side_n[sk] += 1.0
                                if sek not in occ_loeo_side_ep:
                                    occ_loeo_side_ep[sek] = np.zeros(occ_n_cells, dtype=np.float64)
                                    occ_loeo_side_ep_n[sek] = 0.0
                                occ_loeo_side_ep[sek] += q_vec
                                occ_loeo_side_ep_n[sek] += 1.0

                                if ek not in occ_loeo_ego_tot:
                                    occ_loeo_ego_tot[ek] = np.zeros(occ_n_cells, dtype=np.float64)
                                    occ_loeo_ego_n[ek] = 0.0
                                occ_loeo_ego_tot[ek] += q_vec
                                occ_loeo_ego_n[ek] += 1.0
                                if eek not in occ_loeo_ego_ep:
                                    occ_loeo_ego_ep[eek] = np.zeros(occ_n_cells, dtype=np.float64)
                                    occ_loeo_ego_ep_n[eek] = 0.0
                                occ_loeo_ego_ep[eek] += q_vec
                                occ_loeo_ego_ep_n[eek] += 1.0

                                # Decayed ENEMY_MEM spatial kernel (walkable-masked)
                                mm_occ = (pre_tm_tr[e_i, a_i] > 0) & (pre_tok_tr[e_i, a_i, :, 2] > 0.5)
                                mem_p_vec: np.ndarray | None = None
                                mem_w_val = 0.0
                                if bool(mm_occ.any()):
                                    m_toks = pre_tok_tr[e_i, a_i, mm_occ]
                                    w_walk = (~solid_e).astype(np.float64)
                                    k_acc = np.zeros(occ_n_cells, dtype=np.float64)
                                    d_sum = 0.0
                                    age_max_s = 5.0 if is_realism_e else 10.0
                                    for mrow in m_toks:
                                        mx_w = ego_x + float(mrow[6]) * 32.0
                                        my_w = ego_y + float(mrow[7]) * 32.0
                                        age_f = min(1.0, max(0.0, float(mrow[15])))
                                        t_sec = age_f * age_max_s
                                        sig2 = 2.5 * 2.5 + (2.5 * t_sec) ** 2
                                        occ_cell_xy_e = occ_cell_xy_by_ep[e_i] if e_i < len(occ_cell_xy_by_ep) else occ_cell_xy
                                        d2_c = (occ_cell_xy_e[:, 0] - mx_w) ** 2 + (occ_cell_xy_e[:, 1] - my_w) ** 2
                                        kern = np.exp(-0.5 * d2_c / sig2) * w_walk
                                        ks = float(kern.sum())
                                        if ks > 1e-12:
                                            dm = math.exp(-1.5 * age_f)
                                            k_acc += dm * (kern / ks)
                                            d_sum += dm
                                    if d_sum > 1e-12:
                                        mem_p_vec = k_acc / d_sum
                                        mem_w_val = min(0.85, d_sum / float(ts))

                                occ_rec_ep.append(e_i)
                                occ_rec_mid.append(mid)
                                occ_rec_team.append(l_team)
                                occ_rec_ego8.append(ego8_c)
                                occ_rec_nll_unm.append(nll_u)
                                occ_rec_nll_msk.append(nll_m)
                                occ_rec_nll_zctx.append(nll_zc)
                                occ_rec_q_cells.append(occ_cells)
                                occ_rec_mem_p.append(mem_p_vec)
                                occ_rec_mem_w.append(mem_w_val)
                                occ_rec_is_post.append(bool(team_ever_seen_contact[e_i]))
                                occ_rec_n_occ.append(int(occ_idxs.size))
                                occ_rec_n_alive.append(int(en_alive.sum()))
                                n_val_e = max(1, int((~solid_e).sum()))
                                occ_rec_n_valid.append(n_val_e)
                                p_val_e = p_m[~solid_e]
                                h_e = float(-(p_val_e * np.log(np.maximum(p_val_e, 1e-12))).sum())
                                occ_rec_h_norm.append(h_e / math.log(max(n_val_e, 2)) if n_val_e >= 2 else 0.0)
                                p1_gx = ego_x + float(tk_rel[0, 0]) * float(OBS_POS_SCALE)
                                p1_gy = ego_y + float(tk_rel[0, 1]) * float(OBS_POS_SCALE)
                                occ_w_xy = en_xy_norm[occ_idxs] * float(OBS_POS_SCALE)
                                d1_arr = np.hypot(occ_w_xy[:, 0] - p1_gx, occ_w_xy[:, 1] - p1_gy)
                                min_d1 = float(d1_arr.min())
                                occ_rec_top1_err.append(min_d1)
                                occ_rec_hit12.append(1.0 if min_d1 <= 12.0 else 0.0)
                                occ_rec_peak_mass.append(float(occ_topk_np[e_i, a_i, 0, 2]))
                                occ_cell_xy_e = occ_cell_xy_by_ep[e_i] if e_i < len(occ_cell_xy_by_ep) else occ_cell_xy
                                val_xy = occ_cell_xy_e[~solid_e]
                                if val_xy.shape[0] > 0:
                                    du_all = np.hypot(
                                        val_xy[:, None, 0] - occ_w_xy[None, :, 0],
                                        val_xy[:, None, 1] - occ_w_xy[None, :, 1],
                                    ).min(axis=1)
                                    occ_rec_unif_err.append(float(du_all.mean()))
                                else:
                                    occ_rec_unif_err.append(float("nan"))
                                # Pearson corr of masked belief mass vs occluded-enemy & own-team cell indicators
                                own_base = 0 if l_team == 0 else ts
                                own_xy_n = gs_ag[e_i, own_base : own_base + ts, 0:2].astype(np.float64)
                                own_al = gs_ag[e_i, own_base : own_base + ts, 2] > 1e-4
                                own_vec = np.zeros(occ_n_cells, dtype=np.float64)
                                if bool(own_al.any()):
                                    ox_c, oy_c = _norm_pos_to_grid_xy(
                                        own_xy_n[own_al, 0],
                                        own_xy_n[own_al, 1],
                                        occ_grid_g,
                                        env_dim=(dw_e if swm_active_crop_sp else None),
                                    )
                                    own_vec[oy_c * occ_grid_g + ox_c] = 1.0
                                vm_e = ~solid_e
                                pv = p_m[vm_e]
                                ov = q_vec[vm_e]
                                av = own_vec[vm_e]
                                pv_c = pv - pv.mean()
                                pv_n = float(np.linalg.norm(pv_c))
                                if pv_n > 1e-12:
                                    ov_c = ov - ov.mean()
                                    ov_n = float(np.linalg.norm(ov_c))
                                    occ_rec_r_occ.append(float(np.dot(pv_c, ov_c) / (pv_n * ov_n)) if ov_n > 1e-12 else 0.0)
                                    av_c = av - av.mean()
                                    av_n = float(np.linalg.norm(av_c))
                                    occ_rec_r_own.append(float(np.dot(pv_c, av_c) / (pv_n * av_n)) if av_n > 1e-12 else 0.0)
                                else:
                                    occ_rec_r_occ.append(0.0)
                                    occ_rec_r_own.append(0.0)

                        if not need_ghost_now or ghosts_np is None:
                            continue

                        # Predicted ghosts in world meters
                        g_rel = ghosts_np[e_i, a_i, :, :2].astype(np.float64)
                        g_conf = ghosts_np[e_i, a_i, :, 2].astype(np.float64)
                        g_wx = ego_x + g_rel[:, 0] * float(OBS_POS_SCALE)
                        g_wy = ego_y + g_rel[:, 1] * float(OBS_POS_SCALE)

                        # Violations over all K slots (overall & conf > 0.5)
                        for k_i in range(k_ghosts):
                            gx = float(g_wx[k_i])
                            gy = float(g_wy[k_i])
                            is_cf = bool(g_conf[k_i] > 0.5)

                            is_oob = gx < 0.0 or gx >= float(MAP_W) or gy < 0.0 or gy >= float(MAP_H)
                            is_logical_oob = gx < 0.0 or gx >= float(dw_e) or gy < 0.0 or gy >= float(dh_e)
                            is_solid = False
                            is_clear_fov = False
                            if not is_oob:
                                tx_g = int(math.floor(gx))
                                ty_g = int(math.floor(gy))
                                tv_g = int(tiles_e[ty_g, tx_g])
                                if tv_g in _TILE_TO_SNAG_CAUSE:
                                    is_solid = True
                                else:
                                    is_clear_fov = _check_ghost_clear_fov(
                                        tiles_e,
                                        eye_x,
                                        eye_y,
                                        ca_a,
                                        sa_a,
                                        chf_a,
                                        eff_vr_a,
                                        smoke_xyr,
                                        gx,
                                        gy,
                                        obs_sight_z=ego_sight_z,
                                        smoke_cqb_los=smoke_cqb_e,
                                    )

                            is_on_vis = False
                            if vis_world_xy.shape[0] > 0:
                                d2_v = (vis_world_xy[:, 0] - gx) ** 2 + (vis_world_xy[:, 1] - gy) ** 2
                                is_on_vis = bool((d2_v <= (0.03 * 64.0) ** 2).any())

                            viol_all["samples"] += 1
                            if is_logical_oob:
                                viol_all["logical_oob"] += 1
                            if is_oob:
                                viol_all["oob"] += 1
                            elif is_solid:
                                viol_all["solid"] += 1
                            elif is_clear_fov:
                                viol_all["clear_fov"] += 1
                            if is_on_vis:
                                viol_all["on_vis"] += 1

                            if is_cf:
                                viol_conf["samples"] += 1
                                if is_logical_oob:
                                    viol_conf["logical_oob"] += 1
                                if is_oob:
                                    viol_conf["oob"] += 1
                                elif is_solid:
                                    viol_conf["solid"] += 1
                                elif is_clear_fov:
                                    viol_conf["clear_fov"] += 1
                                if is_on_vis:
                                    viol_conf["on_vis"] += 1

                        if occ_idxs.size == 0:
                            continue

                        # Sort strictly occluded enemies by distance from ego ascending
                        occ_d2 = (rel_en[occ_idxs] ** 2).sum(axis=-1)
                        occ_order = occ_idxs[np.argsort(occ_d2)]
                        occ_gt_all_xy = en_xy_norm[occ_order] * np.array([float(OBS_POS_SCALE), float(OBS_POS_SCALE)])

                        # Enemy memory tokens (TOK_ENEMY_MEM = index 2), sorted by distance from ego ascending
                        mm = (pre_tm_tr[e_i, a_i] > 0) & (pre_tok_tr[e_i, a_i, :, 2] > 0.5)
                        if bool(mm.any()):
                            m_rx = pre_tok_tr[e_i, a_i, mm, 6].astype(np.float64) * 32.0
                            m_ry = pre_tok_tr[e_i, a_i, mm, 7].astype(np.float64) * 32.0
                            m_ord = np.argsort(m_rx * m_rx + m_ry * m_ry)
                            mem_wx = ego_x + m_rx[m_ord]
                            mem_wy = ego_y + m_ry[m_ord]
                            n_mem = int(len(m_ord))
                        else:
                            mem_wx = np.zeros(0, dtype=np.float64)
                            mem_wy = np.zeros(0, dtype=np.float64)
                            n_mem = 0

                        n_take = min(k_ghosts, int(occ_order.size))
                        for k_i in range(n_take):
                            occ_map_ids.append(mid)
                            occ_teams.append(l_team)
                            occ_gt_x.append(float(occ_gt_all_xy[k_i, 0]))
                            occ_gt_y.append(float(occ_gt_all_xy[k_i, 1]))
                            occ_pred_x.append(float(g_wx[k_i]))
                            occ_pred_y.append(float(g_wy[k_i]))
                            occ_conf.append(float(g_conf[k_i]))
                            if k_i < n_mem:
                                occ_mem_hit.append(True)
                                occ_mem_x.append(float(mem_wx[k_i]))
                                occ_mem_y.append(float(mem_wy[k_i]))
                            else:
                                occ_mem_hit.append(False)
                                occ_mem_x.append(0.0)
                                occ_mem_y.append(0.0)

                        # Permutation-invariant set-matched error for confident ghosts
                        cf_mask = g_conf > 0.5
                        if bool(cf_mask.any()):
                            pred_cf_xy = np.column_stack((g_wx[cf_mask], g_wy[cf_mask]))
                            sm_sum, sm_cnt = _min_set_match_dist(pred_cf_xy, occ_gt_all_xy)
                            set_match_err_sum += sm_sum
                            set_match_cnt += sm_cnt

            # Advance simulation by 1 tick
            if call_all is not None:
                obs, _, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
            else:
                obs, _, d = env.step(move, aim, act, auto_reset=False)
            events, ev_counts = env.get_events()
            for e_i in np.flatnonzero((ev_counts > 0) & live_e):
                e_int = int(e_i)
                door_dirty = False
                for ev in events[e_int, : int(ev_counts[e_int])]:
                    ev_kind = int(ev["kind"])
                    if ev_kind == EV_DOOR_BREACH and not door_dirty:
                        tiles_all[e_int] = env.get_map_tiles(e_int)
                        door_dirty = True
                    elif ev_kind == EV_VAULT:
                        if both_sides or int(ev["team"]) == int(learner_team_arr[e_int]):
                            learner_vaults += 1

            # (a) 4-tick snag detection & attribution
            post_so_tr = _extract_tracked_view(obs.self_obs[:, :n_act])
            post_alive_tr = (post_so_tr[..., 8] > 0.5) & live_e[:, None]
            post_vault_tr = post_so_tr[..., 37] > 0.5
            both_alive_tr = pre_alive_tr & post_alive_tr
            _step_aim_move(
                aim_move_state,
                pre_so_tr=pre_so_tr,
                post_so_tr=post_so_tr,
                pre_tok_tr=pre_tok_tr,
                vis_tok_mask=vis_tok_mask,
                pre_ray_tr=pre_ray_tr,
                pre_gs=pre_gs,
                pre_alive_tr=pre_alive_tr,
                post_alive_tr=post_alive_tr,
                cmd_stance_tr=cmd_stance_tr,
                is_combat_tr=is_combat_tr,
                has_vis_en_tr=has_vis_en_tr,
                base_vr_env=base_vr_env,
                team_size=ts,
                n_act=n_act,
                both_sides=both_sides,
                blue_sl=blue_sl,
                red_sl=red_sl,
                pre_turn_bloom_tr=pre_turn_bloom_tr,
            )

            pre_x_tr = pre_so_tr[..., 0].astype(np.float64) * float(OBS_POS_SCALE)
            pre_y_tr = pre_so_tr[..., 1].astype(np.float64) * float(OBS_POS_SCALE)
            post_x_tr = post_so_tr[..., 0].astype(np.float64) * float(OBS_POS_SCALE)
            post_y_tr = post_so_tr[..., 1].astype(np.float64) * float(OBS_POS_SCALE)
            disp_tr = np.hypot(post_x_tr - pre_x_tr, post_y_tr - pre_y_tr)

            active_move_tr = both_alive_tr & ((cmd_move_tr & 0x7F) != 0) & (~pre_vault_tr) & (~post_vault_tr)
            snag_raw_tr = active_move_tr & (disp_tr < 0.05)
            grind_raw_tr = active_move_tr & (disp_tr >= 0.05) & (disp_tr < 0.14)
            grind_1t_ticks += int(grind_raw_tr.sum())
            if pre_nav_tr is not None and is_ego_move and bool(grind_raw_tr.any()):
                cmd_dir_idx = np.clip((cmd_move_tr & 0x7F).astype(np.int64) - 1, 0, 7)
                nav_cmd_clr = np.take_along_axis(
                    pre_nav_tr[..., :8], cmd_dir_idx[..., None], axis=-1
                )[..., 0]
                grind_contact_1t_ticks += int((grind_raw_tr & (nav_cmd_clr < 0.05)).sum())

            n_st, n_os, n_st_tr, n_os_tr = _step_bout16(
                bout16, t, active_move_tr, pre_x_tr, pre_y_tr, post_x_tr, post_y_tr, disp_tr, is_combat_tr
            )
            stuck_16t_bouts += n_st
            osc_16t_bouts += n_os
            stuck_16t_transit_bouts += n_st_tr
            osc_16t_transit_bouts += n_os_tr
            n_l64, n_l64_tr = _step_loop64(
                loop64,
                t,
                active_move_tr,
                pre_x_tr,
                pre_y_tr,
                post_x_tr,
                post_y_tr,
                disp_tr,
                is_combat_tr,
                alive=both_alive_tr,
            )
            loop_64t_bouts += n_l64
            loop_64t_transit_bouts += n_l64_tr

            if _ht_pending_step:
                for e_p, a_p, h_vec, aim8_l, w8_l, cmd_l, cmd_ok in _ht_pending_step:
                    ht_probe_h.append(h_vec)
                    ht_probe_aim8.append(aim8_l)
                    ht_probe_world8.append(w8_l)
                    ht_probe_cmd.append(cmd_l)
                    ht_probe_mcmd.append(cmd_ok)
                    ht_probe_next_blk.append(1.0 if bool(snag_raw_tr[e_p, a_p]) else 0.0)
                    ht_probe_mnext.append(bool(active_move_tr[e_p, a_p]))
                    ht_probe_ep.append(e_p)
                    ht_probe_mid.append(int(env_map_ids[e_p]))
                    ht_probe_seat.append(int(learner_team_arr[e_p]))
                _ht_pending_step = []

            snag_streak = np.where(snag_raw_tr, snag_streak + 1, 0)
            snag_4t_mask = snag_streak >= 4
            snag_bout_start = snag_streak == 4

            cmd_move_ticks += int(active_move_tr.sum())
            cmd_move_combat_ticks += int((active_move_tr & is_combat_tr).sum())
            cmd_move_transit_ticks += int((active_move_tr & (~is_combat_tr)).sum())
            snag_4t_ticks += int(snag_4t_mask.sum())
            snag_4t_combat_ticks += int((snag_4t_mask & is_combat_tr).sum())
            snag_4t_transit_ticks += int((snag_4t_mask & (~is_combat_tr)).sum())
            snag_bouts += int(snag_bout_start.sum())

            for mid in unique_mids:
                em = env_map_ids == mid
                pm_cmd_move[mid] += int(active_move_tr[em].sum())
                pm_snag_4t[mid] += int(snag_4t_mask[em].sum())
                pm_snag_bouts[mid] += int(snag_bout_start[em].sum())

            if bool(snag_4t_mask.any()):
                for e_i, a_i in np.argwhere(snag_4t_mask):
                    e_int, a_int = int(e_i), int(a_i)
                    mv_d = int(cmd_move_tr[e_int, a_int])
                    mdx, mdy = _decode_cmd_move_world_vec(
                        mv_d,
                        float(ca_tr[e_int, a_int]),
                        float(sa_tr[e_int, a_int]),
                    )
                    if both_sides:
                        t_sl = slice(0, ts) if a_int < ts else slice(ts, n_act)
                        self_slot = a_int if a_int < ts else (a_int - ts)
                    else:
                        t_sl = slice(0, ts) if int(learner_team_arr[e_int]) == 0 else slice(ts, n_act)
                        self_slot = a_int
                    team_xs = pre_so_all[e_int, t_sl, 0].astype(np.float64) * float(OBS_POS_SCALE)
                    team_ys = pre_so_all[e_int, t_sl, 1].astype(np.float64) * float(OBS_POS_SCALE)
                    team_al = pre_so_all[e_int, t_sl, 8] > 0.5
                    x_ag = float(pre_x_tr[e_int, a_int])
                    y_ag = float(pre_y_tr[e_int, a_int])
                    ally_other = team_al.copy()
                    if 0 <= self_slot < ally_other.size:
                        ally_other[self_slot] = False
                    if bool(ally_other.any()):
                        d2_ally = (team_xs[ally_other] - x_ag) ** 2 + (team_ys[ally_other] - y_ag) ** 2
                        if bool((d2_ally < (1.65 * 1.65)).any()):
                            ally_jam_snag_ticks += 1
                    cause = _classify_snag_cause(
                        tiles_all[e_int],
                        x_ag,
                        y_ag,
                        mdx,
                        mdy,
                        team_xs,
                        team_ys,
                        team_al,
                        self_slot,
                    )
                    cause_ticks[cause] += 1
                    if bool(is_combat_tr[e_int, a_int]):
                        cause_combat_ticks[cause] += 1
                    else:
                        cause_transit_ticks[cause] += 1

            newly = (d.astype(bool)) & (~done)
            for e_i in np.flatnonzero(newly):
                e_int = int(e_i)
                st_ep = env.get_stats(e_int)
                if both_sides:
                    learner_cover_blocks += int(st_ep.cover_blocks_blue) + int(st_ep.cover_blocks_red)
                elif int(learner_team_arr[e_int]) == 0:
                    learner_cover_blocks += int(st_ep.cover_blocks_blue)
                else:
                    learner_cover_blocks += int(st_ep.cover_blocks_red)
                match_vaults_performed += int(st_ep.vaults_performed)
                match_doors_breached += int(st_ep.doors_breached)
            done |= newly
            if done.all():
                break

        for e_i in np.flatnonzero(~done):
            e_int = int(e_i)
            st_ep = env.get_stats(e_int)
            if both_sides:
                learner_cover_blocks += int(st_ep.cover_blocks_blue) + int(st_ep.cover_blocks_red)
            elif int(learner_team_arr[e_int]) == 0:
                learner_cover_blocks += int(st_ep.cover_blocks_blue)
            else:
                learner_cover_blocks += int(st_ep.cover_blocks_red)
            match_vaults_performed += int(st_ep.vaults_performed)
            match_doors_breached += int(st_ep.doors_breached)

        # Finalize snag summary
        snag_4t_rate = float(snag_4t_ticks / cmd_move_ticks) if cmd_move_ticks > 0 else 0.0
        grind_1t_rate = float(grind_1t_ticks / cmd_move_ticks) if cmd_move_ticks > 0 else 0.0
        grind_contact_1t_rate = (
            float(grind_contact_1t_ticks / cmd_move_ticks) if cmd_move_ticks > 0 else 0.0
        )
        ally_jam_snag_share = (
            float(ally_jam_snag_ticks / snag_4t_ticks) if snag_4t_ticks > 0 else 0.0
        )
        by_cause: dict[str, dict[str, Any]] = {}
        for c in _SNAG_CAUSES:
            ct = int(cause_ticks[c])
            by_cause[c] = {
                "ticks": ct,
                "rate": round(float(ct / cmd_move_ticks), 6) if cmd_move_ticks > 0 else 0.0,
                "share": round(float(ct / snag_4t_ticks), 6) if snag_4t_ticks > 0 else 0.0,
                "combat_ticks": int(cause_combat_ticks[c]),
                "transit_ticks": int(cause_transit_ticks[c]),
            }
        snag_summary = {
            "snag_4t_rate": round(snag_4t_rate, 6),
            "grind_1t_rate": round(grind_1t_rate, 6),
            "grind_contact_1t_rate": round(grind_contact_1t_rate, 6),
            "snag_bouts_per_round": round(float(snag_bouts / max(n_team_rounds, 1)), 4),
            "stuck_16t_bouts_per_round": round(float(stuck_16t_bouts / max(n_team_rounds, 1)), 4),
            "osc_16t_bouts_per_round": round(float(osc_16t_bouts / max(n_team_rounds, 1)), 4),
            "stuck_16t_transit_bouts_per_round": round(
                float(stuck_16t_transit_bouts / max(n_team_rounds, 1)), 4
            ),
            "osc_16t_transit_bouts_per_round": round(
                float(osc_16t_transit_bouts / max(n_team_rounds, 1)), 4
            ),
            "loop_64t_bouts_per_round": round(
                float(loop_64t_bouts / max(n_team_rounds, 1)), 4
            ),
            "loop_64t_transit_bouts_per_round": round(
                float(loop_64t_transit_bouts / max(n_team_rounds, 1)), 4
            ),
            "ally_jam_snag_share": round(ally_jam_snag_share, 6),
            "combat_snag_4t_rate": (
                round(float(snag_4t_combat_ticks / cmd_move_combat_ticks), 6)
                if cmd_move_combat_ticks > 0
                else 0.0
            ),
            "transit_snag_4t_rate": (
                round(float(snag_4t_transit_ticks / cmd_move_transit_ticks), 6)
                if cmd_move_transit_ticks > 0
                else 0.0
            ),
            "combat_share_of_snags": (
                round(float(snag_4t_combat_ticks / snag_4t_ticks), 6) if snag_4t_ticks > 0 else 0.0
            ),
            "transit_share_of_snags": (
                round(float(snag_4t_transit_ticks / snag_4t_ticks), 6) if snag_4t_ticks > 0 else 0.0
            ),
            "cmd_move_ticks": int(cmd_move_ticks),
            "snag_4t_ticks": int(snag_4t_ticks),
            "grind_1t_ticks": int(grind_1t_ticks),
            "grind_contact_1t_ticks": int(grind_contact_1t_ticks),
            "snag_bouts": int(snag_bouts),
            "stuck_16t_bouts": int(stuck_16t_bouts),
            "osc_16t_bouts": int(osc_16t_bouts),
            "stuck_16t_transit_bouts": int(stuck_16t_transit_bouts),
            "osc_16t_transit_bouts": int(osc_16t_transit_bouts),
            "loop_64t_bouts": int(loop_64t_bouts),
            "loop_64t_transit_bouts": int(loop_64t_transit_bouts),
            "ally_jam_snag_ticks": int(ally_jam_snag_ticks),
            "by_cause": by_cause,
        }
        cover_guards_summary = {
            "cover_hold_rate": round(float(cover_hold_ticks / max(pre_alive_ticks, 1)), 6),
            "crouch_lean_rate": round(float(crouch_lean_ticks / max(pre_alive_ticks, 1)), 6),
            "lean_rate": round(float(lean_ticks / max(pre_alive_ticks, 1)), 6),
            "idle_in_cover_rate": round(float(idle_in_cover_ticks / max(pre_alive_ticks, 1)), 6),
            "true_in_cover_rate": (
                round(float(true_in_cover_ticks / max(pre_alive_ticks, 1)), 6)
                if has_auto_posture_api
                else None
            ),
            "stand_adj_wall_only_rate": (
                round(float(stand_adj_wall_only_ticks / max(pre_alive_ticks, 1)), 6)
                if has_auto_posture_api
                else None
            ),
            "crouch_only_rate": (
                round(float(crouch_only_ticks / max(pre_alive_ticks, 1)), 6)
                if has_posture_api
                else None
            ),
            "combat_crouch_lean_rate": (
                round(float(combat_crouch_lean_ticks / combat_alive_ticks), 6)
                if combat_alive_ticks > 0
                else 0.0
            ),
            "combat_true_in_cover_rate": (
                (
                    round(float(combat_true_in_cover_ticks / combat_alive_ticks), 6)
                    if combat_alive_ticks > 0
                    else 0.0
                )
                if has_auto_posture_api
                else None
            ),
            "transit_crouch_lean_rate": (
                round(float(transit_crouch_lean_ticks / transit_alive_ticks), 6)
                if transit_alive_ticks > 0
                else 0.0
            ),
            "transit_move_wall_only_rate": (
                (
                    round(float(transit_move_wall_only_ticks / transit_move_ticks), 6)
                    if transit_move_ticks > 0
                    else 0.0
                )
                if has_auto_posture_api
                else None
            ),
            "cover_blocks_per_round": round(float(learner_cover_blocks / max(n_team_rounds, 1)), 4),
            "vaults_per_round": round(float(learner_vaults / max(n_team_rounds, 1)), 4),
            "match_vaults_per_round": round(float(match_vaults_performed / max(n_total, 1)), 4),
            "pre_alive_ticks": int(pre_alive_ticks),
            "combat_alive_ticks": int(combat_alive_ticks),
            "transit_alive_ticks": int(transit_alive_ticks),
            "transit_move_ticks": int(transit_move_ticks),
        }

        # Finalize backpedal summary (exact MECE 4-way split)
        vel_bp_frac = float(vel_bp_ticks / vel_moving_ticks) if vel_moving_ticks > 0 else 0.0
        cmd_bp_frac = float(cmd_bp_ticks / cmd_moving_ticks) if cmd_moving_ticks > 0 else 0.0
        vel_lag_frac = float(vel_inertia_lag_ticks / vel_bp_ticks) if vel_bp_ticks > 0 else 0.0
        bp_denom = float(vel_bp_ticks) if vel_bp_ticks > 0 else 1.0
        vm_denom = float(vel_moving_ticks) if vel_moving_ticks > 0 else 1.0
        backpedal_summary = {
            "vel_backpedal_frac": round(vel_bp_frac, 6),
            "cmd_backpedal_frac": round(cmd_bp_frac, 6),
            "vel_inertia_lag_frac_of_vel_bp": round(vel_lag_frac, 6),
            "retreat_from_vis_enemy_frac": float(bp_retreat_vis / bp_denom) if vel_bp_ticks > 0 else 0.0,
            "toward_vis_enemy_frac": float(bp_toward_vis / bp_denom) if vel_bp_ticks > 0 else 0.0,
            "toward_unseen_enemy_frac": float(bp_toward_unseen / bp_denom) if vel_bp_ticks > 0 else 0.0,
            "pure_transit_frac": float(bp_pure_transit / bp_denom) if vel_bp_ticks > 0 else 0.0,
            "retreat_from_vis_enemy_rate": float(bp_retreat_vis / vm_denom) if vel_moving_ticks > 0 else 0.0,
            "toward_vis_enemy_rate": float(bp_toward_vis / vm_denom) if vel_moving_ticks > 0 else 0.0,
            "toward_unseen_enemy_rate": float(bp_toward_unseen / vm_denom) if vel_moving_ticks > 0 else 0.0,
            "pure_transit_rate": float(bp_pure_transit / vm_denom) if vel_moving_ticks > 0 else 0.0,
            "vel_moving_ticks": int(vel_moving_ticks),
            "vel_bp_ticks": int(vel_bp_ticks),
            "cmd_moving_ticks": int(cmd_moving_ticks),
            "cmd_bp_ticks": int(cmd_bp_ticks),
            "vel_inertia_lag_ticks": int(vel_inertia_lag_ticks),
        }

        # Finalize belief-ghost summary
        def _fmt_viol(vd: dict[str, int]) -> dict[str, Any]:
            n_s = int(vd["samples"])
            if n_s <= 0:
                return {
                    "samples": 0,
                    "oob_rate": 0.0,
                    "logical_oob_rate": 0.0,
                    "solid_rate": 0.0,
                    "clear_fov_rate": 0.0,
                    "any_violation_rate": 0.0,
                    "on_visible_enemy_rate": 0.0,
                }
            oob_r = float(vd["oob"] / n_s)
            loob_r = float(vd.get("logical_oob", 0) / n_s)
            sol_r = float(vd["solid"] / n_s)
            fov_r = float(vd["clear_fov"] / n_s)
            return {
                "samples": n_s,
                "oob_rate": oob_r,
                "logical_oob_rate": loob_r,
                "solid_rate": sol_r,
                "clear_fov_rate": fov_r,
                "any_violation_rate": float((vd["oob"] + vd["solid"] + vd["clear_fov"]) / n_s),
                "on_visible_enemy_rate": float(vd["on_vis"] / n_s),
            }

        pm_occ_err: dict[int, float | None] = {m: None for m in unique_mids}
        if track_ghosts:
            n_occ = len(occ_gt_x)
            if n_occ > 0:
                arr_mid = np.asarray(occ_map_ids, dtype=np.int64)
                arr_tm = np.asarray(occ_teams, dtype=np.int64)
                arr_gx = np.asarray(occ_gt_x, dtype=np.float64)
                arr_gy = np.asarray(occ_gt_y, dtype=np.float64)
                arr_px = np.asarray(occ_pred_x, dtype=np.float64)
                arr_py = np.asarray(occ_pred_y, dtype=np.float64)
                arr_cf = np.asarray(occ_conf, dtype=np.float64)
                arr_mh = np.asarray(occ_mem_hit, dtype=bool)
                arr_mx = np.asarray(occ_mem_x, dtype=np.float64)
                arr_my = np.asarray(occ_mem_y, dtype=np.float64)

                pred_err = np.hypot(arr_px - arr_gx, arr_py - arr_gy)
                occ_err_m = float(pred_err.mean())
                cf_m = arr_cf > 0.5
                occ_err_conf_m = float(pred_err[cf_m].mean()) if bool(cf_m.any()) else None
                set_matched_err_m = (
                    float(set_match_err_sum / set_match_cnt) if set_match_cnt > 0 else None
                )

                # Exact per-(map_id, team) side-mean spatial prior on the exact same occluded samples
                sm_x = np.empty(n_occ, dtype=np.float64)
                sm_y = np.empty(n_occ, dtype=np.float64)
                arr_dw = np.empty(n_occ, dtype=np.float64)
                arr_dh = np.empty(n_occ, dtype=np.float64)
                for m_id in unique_mids:
                    m_mask = arr_mid == m_id
                    dw_m, dh_m = map_dims(m_id)
                    if bool(m_mask.any()):
                        pm_occ_err[m_id] = round(float(pred_err[m_mask].mean()), 4)
                        arr_dw[m_mask] = float(dw_m)
                        arr_dh[m_mask] = float(dh_m)
                    for tm_i in (0, 1):
                        g_mask = m_mask & (arr_tm == tm_i)
                        if bool(g_mask.any()):
                            sm_x[g_mask] = float(arr_gx[g_mask].mean())
                            sm_y[g_mask] = float(arr_gy[g_mask].mean())

                side_mean_err_m = float(np.hypot(sm_x - arr_gx, sm_y - arr_gy).mean())
                map_center_err_m = float(
                    np.hypot((0.5 * float(MAP_W)) - arr_gx, (0.5 * float(MAP_H)) - arr_gy).mean()
                )
                logical_map_center_err_m = float(
                    np.hypot((0.5 * arr_dw) - arr_gx, (0.5 * arr_dh) - arr_gy).mean()
                )
                eff_mx = np.where(arr_mh, arr_mx, sm_x)
                eff_my = np.where(arr_mh, arr_my, sm_y)
                mem_err_all = np.hypot(eff_mx - arr_gx, eff_my - arr_gy)
                enemy_mem_err_m = float(mem_err_all.mean())
                enemy_mem_hit_only_err_m = (
                    float(mem_err_all[arr_mh].mean()) if bool(arr_mh.any()) else None
                )
                enemy_mem_coverage = float(arr_mh.mean())
                gain_side = float(side_mean_err_m - occ_err_m)
                gain_mem = float(enemy_mem_err_m - occ_err_m)
            else:
                cf_m = np.zeros(0, dtype=bool)
                occ_err_m = None
                occ_err_conf_m = None
                set_matched_err_m = None
                side_mean_err_m = None
                map_center_err_m = None
                logical_map_center_err_m = None
                enemy_mem_err_m = None
                enemy_mem_hit_only_err_m = None
                enemy_mem_coverage = 0.0
                gain_side = None
                gain_mem = None

            ghosts_summary: dict[str, Any] = {
                "enabled": True,
                "occluded_samples": int(n_occ),
                "occluded_conf_samples": int(cf_m.sum()) if n_occ > 0 else 0,
                "occluded_err_m": round(occ_err_m, 4) if occ_err_m is not None else None,
                "occluded_err_conf_m": round(occ_err_conf_m, 4) if occ_err_conf_m is not None else None,
                "set_matched_err_conf_m": round(set_matched_err_m, 4) if set_matched_err_m is not None else None,
                "side_mean_err_m": round(side_mean_err_m, 4) if side_mean_err_m is not None else None,
                "map_center_err_m": round(map_center_err_m, 4) if map_center_err_m is not None else None,
                "logical_map_center_err_m": (
                    round(logical_map_center_err_m, 4) if logical_map_center_err_m is not None else None
                ),
                "enemy_mem_err_m": round(enemy_mem_err_m, 4) if enemy_mem_err_m is not None else None,
                "enemy_mem_hit_only_err_m": (
                    round(enemy_mem_hit_only_err_m, 4) if enemy_mem_hit_only_err_m is not None else None
                ),
                "enemy_mem_coverage": round(enemy_mem_coverage, 4),
                "gain_vs_side_mean_m": round(gain_side, 4) if gain_side is not None else None,
                "gain_vs_enemy_mem_m": round(gain_mem, 4) if gain_mem is not None else None,
                "violations_overall": _fmt_viol(viol_all),
                "violations_confident": _fmt_viol(viol_conf),
            }
        else:
            ghosts_summary = {"enabled": False}

        # Finalize R2 occupancy belief & visibility summary (O(1) LOEO priors + impossible mass)
        if track_occ:
            n_occ_rec = len(occ_rec_ep)
            alpha_side = 10.0
            alpha_cell = 30.0
            nll_unm_all = float(np.mean(occ_rec_nll_unm)) if n_occ_rec > 0 else None
            nll_msk_all = float(np.mean(occ_rec_nll_msk)) if n_occ_rec > 0 else None
            nll_zctx_all = float(np.mean(occ_rec_nll_zctx)) if n_occ_rec > 0 else None
            nll_unif = float(math.log(occ_n_cells)) if n_occ_rec > 0 else None
            nll_wu_list: list[float] = []
            nll_side_list: list[float] = []
            nll_ego_list: list[float] = []
            nll_mem_unif_list: list[float] = []
            nll_mem_side_list: list[float] = []
            mem_hit_flags: list[bool] = []
            for r_i in range(n_occ_rec):
                e_r = occ_rec_ep[r_i]
                mid_r = occ_rec_mid[r_i]
                tm_r = occ_rec_team[r_i]
                ego8_r = occ_rec_ego8[r_i]
                cells_r = occ_rec_q_cells[r_i]
                p_wu = occ_walk_by_ep[e_r]

                sk = (mid_r, tm_r)
                sek = (e_r, mid_r, tm_r)
                c_side = occ_loeo_side_tot[sk] - occ_loeo_side_ep[sek]
                n_side = max(0.0, occ_loeo_side_n[sk] - occ_loeo_side_ep_n[sek])
                p_side = (c_side + alpha_side * p_wu) / (n_side + alpha_side)

                ek = (mid_r, tm_r, ego8_r)
                eek = (e_r, mid_r, tm_r, ego8_r)
                c_ego = occ_loeo_ego_tot[ek] - occ_loeo_ego_ep[eek]
                n_ego = max(0.0, occ_loeo_ego_n[ek] - occ_loeo_ego_ep_n[eek])
                p_ego = (c_ego + alpha_cell * p_side) / (n_ego + alpha_cell)

                mp = occ_rec_mem_p[r_i]
                mw = occ_rec_mem_w[r_i]
                if mp is not None and mw > 0.0:
                    p_mu = mw * mp + (1.0 - mw) * p_wu
                    p_ms = mw * mp + (1.0 - mw) * p_side
                    mem_hit_flags.append(True)
                else:
                    p_mu = p_wu
                    p_ms = p_side
                    mem_hit_flags.append(False)

                nll_wu_list.append(float(-np.log(np.maximum(p_wu[cells_r], 1e-12)).mean()))
                nll_side_list.append(float(-np.log(np.maximum(p_side[cells_r], 1e-12)).mean()))
                nll_ego_list.append(float(-np.log(np.maximum(p_ego[cells_r], 1e-12)).mean()))
                nll_mem_unif_list.append(float(-np.log(np.maximum(p_mu[cells_r], 1e-12)).mean()))
                nll_mem_side_list.append(float(-np.log(np.maximum(p_ms[cells_r], 1e-12)).mean()))

            mh_arr = np.asarray(mem_hit_flags, dtype=bool)
            has_mh = bool(mh_arr.any())
            nll_unm_arr = np.asarray(occ_rec_nll_unm, dtype=np.float64)
            nll_msk_arr = np.asarray(occ_rec_nll_msk, dtype=np.float64)
            nll_mu_arr = np.asarray(nll_mem_unif_list, dtype=np.float64)
            nll_ms_arr = np.asarray(nll_mem_side_list, dtype=np.float64)
            post_arr = np.asarray(occ_rec_is_post, dtype=bool)
            n_occ_arr = np.asarray(occ_rec_n_occ, dtype=np.int64)
            n_alive_arr = np.asarray(occ_rec_n_alive, dtype=np.int64)
            h_norm_arr = np.asarray(occ_rec_h_norm, dtype=np.float64)
            top1_arr = np.asarray(occ_rec_top1_err, dtype=np.float64)
            unif_e_arr = np.asarray(occ_rec_unif_err, dtype=np.float64)
            hit12_arr = np.asarray(occ_rec_hit12, dtype=np.float64)
            pmass_arr = np.asarray(occ_rec_peak_mass, dtype=np.float64)
            n_val_arr = np.asarray(occ_rec_n_valid, dtype=np.float64)
            r_occ_arr = np.asarray(occ_rec_r_occ, dtype=np.float64)
            r_own_arr = np.asarray(occ_rec_r_own, dtype=np.float64)

            nll_valid_unif = float(np.log(np.maximum(n_val_arr, 1.0)).mean()) if n_occ_rec > 0 else None
            any_brier: float | None = None
            any_auroc: float | None = None
            any_ece: float | None = None
            any_pos_rate: float | None = None
            if len(occ_any_scores) > 0:
                as_arr = np.asarray(occ_any_scores, dtype=np.float64)
                al_arr = np.asarray(occ_any_labels, dtype=np.float64)
                any_brier = float(((as_arr - al_arr) ** 2).mean())
                any_auroc = _binary_auroc_np(as_arr, al_arr)
                any_pos_rate = float(al_arr.mean())
                ece_acc = 0.0
                for b_i in range(10):
                    lo, hi = b_i / 10.0, (b_i + 1) / 10.0
                    bm = (as_arr >= lo) & (as_arr <= hi if b_i == 9 else as_arr < hi)
                    if bool(bm.any()):
                        ece_acc += float(bm.mean()) * abs(float(as_arr[bm].mean()) - float(al_arr[bm].mean()))
                any_ece = float(ece_acc)

            def _split_summary(mask_s: np.ndarray) -> dict[str, Any]:
                cnt = int(mask_s.sum())
                if cnt == 0:
                    return {"n": 0}
                return {
                    "n": cnt,
                    "nll_static_masked": round(float(nll_msk_arr[mask_s].mean()), 4),
                    "top1_err_m": round(float(top1_arr[mask_s].mean()), 4),
                    "unif_solid_err_m": round(float(np.nanmean(unif_e_arr[mask_s])), 4),
                    "hit12": round(float(hit12_arr[mask_s].mean()), 4),
                    "mean_peak_mass": round(float(pmass_arr[mask_s].mean()), 4),
                }

            by_alive_enemies: dict[str, dict[str, Any]] = {}
            by_occluded_enemies: dict[str, dict[str, Any]] = {}
            for m_k in range(1, 6):
                ma = n_alive_arr == m_k
                if bool(ma.any()):
                    by_alive_enemies[str(m_k)] = _split_summary(ma)
                mo = n_occ_arr == m_k
                if bool(mo.any()):
                    by_occluded_enemies[str(m_k)] = _split_summary(mo)

            unm_sol_m = float(occ_unm_solid_sum / max(occ_imp_samples, 1))
            unm_fov_m = float(occ_unm_fov_sum / max(occ_imp_samples, 1))
            msk_fov_m = float(occ_msk_fov_sum / max(occ_imp_samples, 1))
            fov_frac_m = float(occ_fov_frac_sum / max(occ_imp_samples, 1))
            cf_density_ratio = float(unm_fov_m / fov_frac_m) if fov_frac_m > 1e-9 else None
            los_auroc = _binary_auroc_np(np.asarray(vis_los_scores), np.asarray(vis_los_labels))
            blind_los_auroc = _binary_auroc_np(
                np.asarray(vis_los_blind_scores), np.asarray(vis_los_blind_labels)
            )
            occupancy_summary: dict[str, Any] = {
                "enabled": True,
                "grid_size": int(occ_grid_g),
                "occluded_samples": int(n_occ_rec),
                "impossible_mass_samples": int(occ_imp_samples),
                "nll_unmasked": round(nll_unm_all, 4) if nll_unm_all is not None else None,
                "nll_static_masked": round(nll_msk_all, 4) if nll_msk_all is not None else None,
                "nll_zero_ctx": round(nll_zctx_all, 4) if nll_zctx_all is not None else None,
                "nll_uniform": round(nll_unif, 4) if nll_unif is not None else None,
                "nll_valid_uniform": round(nll_valid_unif, 4) if nll_valid_unif is not None else None,
                "nll_walkable_uniform": round(float(np.mean(nll_wu_list)), 4) if n_occ_rec > 0 else None,
                "nll_loeo_map_team": round(float(np.mean(nll_side_list)), 4) if n_occ_rec > 0 else None,
                "nll_loeo_map_ego": round(float(np.mean(nll_ego_list)), 4) if n_occ_rec > 0 else None,
                "nll_decayed_mem_unif": round(float(nll_mu_arr.mean()), 4) if n_occ_rec > 0 else None,
                "nll_decayed_mem_side": round(float(nll_ms_arr.mean()), 4) if n_occ_rec > 0 else None,
                "mem_hit_coverage": round(float(mh_arr.mean()), 4) if n_occ_rec > 0 else 0.0,
                "mem_hit_nll_unmasked": round(float(nll_unm_arr[mh_arr].mean()), 4) if has_mh else None,
                "mem_hit_nll_static_masked": round(float(nll_msk_arr[mh_arr].mean()), 4) if has_mh else None,
                "mem_hit_nll_decayed_mem_unif": round(float(nll_mu_arr[mh_arr].mean()), 4) if has_mh else None,
                "mem_hit_nll_decayed_mem_side": round(float(nll_ms_arr[mh_arr].mean()), 4) if has_mh else None,
                "solid_mass_unmasked": round(unm_sol_m, 6),
                "out_dim_mass_unmasked": round(float(occ_out_dim_sum / max(occ_imp_samples, 1)), 6),
                "clear_fov_mass_unmasked": round(unm_fov_m, 6),
                "impossible_mass_unmasked": round(unm_sol_m + unm_fov_m, 6),
                "clear_fov_mass_static_masked": round(msk_fov_m, 6),
                "impossible_mass_static_masked": round(msk_fov_m, 6),
                "clear_fov_cell_frac": round(fov_frac_m, 6),
                "clear_fov_density_ratio": round(cf_density_ratio, 4) if cf_density_ratio is not None else None,
                "topk_min_dist_m": round(
                    float((1.5 * env_dims_env_np / float(occ_grid_g)).mean())
                    if (swm_active_crop_sp and env_dims_env_np is not None)
                    else (1.5 * occ_cell_m),
                    2,
                ),
                "swm_active_crop": bool(swm_active_crop_sp),
                "occ_metrics_version": 2,
                "h_norm_mean": round(float(h_norm_arr.mean()), 4) if n_occ_rec > 0 else None,
                "topk_err_m": round(float(top1_arr.mean()), 4) if n_occ_rec > 0 else None,
                "unif_solid_err_m": round(float(np.nanmean(unif_e_arr)), 4) if n_occ_rec > 0 else None,
                "topk_hit12": round(float(hit12_arr.mean()), 4) if n_occ_rec > 0 else None,
                "r_occ": round(float(r_occ_arr.mean()), 4) if n_occ_rec > 0 else None,
                "r_own": round(float(r_own_arr.mean()), 4) if n_occ_rec > 0 else None,
                "any_prob_brier": round(any_brier, 4) if any_brier is not None else None,
                "any_prob_auroc": round(any_auroc, 4) if any_auroc is not None else None,
                "any_prob_ece": round(any_ece, 4) if any_ece is not None else None,
                "any_prob_pos_rate": round(any_pos_rate, 4) if any_pos_rate is not None else None,
                "pre_contact": _split_summary(~post_arr) if n_occ_rec > 0 else {"n": 0},
                "post_contact": _split_summary(post_arr) if n_occ_rec > 0 else {"n": 0},
                "by_alive_enemies": by_alive_enemies,
                "by_occluded_enemies": by_occluded_enemies,
                "occ_only_sidecar": bool(occ_is_only),
                "topk_point_violations": _fmt_viol(occ_topk_viol),
                "in_enemy_los_auroc": round(los_auroc, 4) if los_auroc is not None else None,
                "blindside_los_auroc": round(blind_los_auroc, 4) if blind_los_auroc is not None else None,
            }
        else:
            occupancy_summary = (
                {"enabled": False, "skipped_reason": "unknown_map"}
                if occ_skipped_unknown_map
                else {"enabled": False}
            )

        # Finalize R2 h_t linear-probe summary (stratified 2-fold episode CV)
        if track_ht_probe and len(ht_probe_h) >= 20:
            ht_probe_summary = _fit_eval_ht_linear_probe(
                np.stack(ht_probe_h, axis=0),
                np.stack(ht_probe_aim8, axis=0),
                np.stack(ht_probe_world8, axis=0),
                np.asarray(ht_probe_cmd, dtype=np.float32),
                np.asarray(ht_probe_mcmd, dtype=bool),
                np.asarray(ht_probe_next_blk, dtype=np.float32),
                np.asarray(ht_probe_mnext, dtype=bool),
                np.asarray(ht_probe_ep, dtype=np.int64),
                np.asarray(ht_probe_mid, dtype=np.int64),
                np.asarray(ht_probe_seat, dtype=np.int64),
            )
        else:
            ht_probe_summary = {"enabled": False}

        # Per-map breakdown
        per_map: dict[str, dict[str, Any]] = {}
        for mid in unique_mids:
            mkey = str(MAP_CATALOG.get(mid, {}).get("id", f"map_{mid}"))
            m_snag = float(pm_snag_4t[mid] / pm_cmd_move[mid]) if pm_cmd_move[mid] > 0 else 0.0
            m_vbp = float(pm_vel_bp[mid] / pm_vel_mov[mid]) if pm_vel_mov[mid] > 0 else 0.0
            m_cbp = float(pm_cmd_bp[mid] / pm_cmd_mov_bp[mid]) if pm_cmd_mov_bp[mid] > 0 else 0.0
            entry: dict[str, Any] = {
                "map_id": int(mid),
                "episodes": int(per_map_ep_cnt[mid]),
                "snag_4t_rate": round(m_snag, 6),
                "snag_bouts_per_round": round(
                    float(pm_snag_bouts[mid] / max(per_map_ep_cnt[mid], 1)), 4
                ),
                "vel_backpedal_frac": round(m_vbp, 6),
                "cmd_backpedal_frac": round(m_cbp, 6),
            }
            if track_ghosts:
                entry["occluded_err_m"] = pm_occ_err[mid]
            per_map[mkey] = entry

        if per_map:
            worst_snag_key = max(per_map, key=lambda k: per_map[k]["snag_4t_rate"])
            worst_bp_key = max(per_map, key=lambda k: per_map[k]["vel_backpedal_frac"])
            worst_map_snag_4t = float(per_map[worst_snag_key]["snag_4t_rate"])
            worst_map_vel_bp = float(per_map[worst_bp_key]["vel_backpedal_frac"])
        else:
            worst_snag_key = None
            worst_bp_key = None
            worst_map_snag_4t = 0.0
            worst_map_vel_bp = 0.0

        out_res: dict[str, Any] = {
            "n_episodes_per_seat": int(n_ep),
            "n_team_rounds": int(n_team_rounds),
            "map_pool": str(map_pool),
            "map_id": map_id,
            "opponent": str(opponent),
            "rule_flags_or": int(rule_flags_or),
            "ghost_stride": int(g_stride),
            "snag": snag_summary,
            "cover_guards": cover_guards_summary,
            "backpedal": backpedal_summary,
            "aim_move": _summarize_aim_move(aim_move_state, n_team_rounds),
            "belief_ghosts": ghosts_summary,
            "occupancy_belief": occupancy_summary,
            "h_t_probe": ht_probe_summary,
            "per_map": per_map,
            "worst_map_snag_4t": worst_map_snag_4t,
            "worst_map_snag_4t_map": worst_snag_key,
            "worst_map_vel_bp": worst_map_vel_bp,
            "worst_map_vel_bp_map": worst_bp_key,
            "match_doors_breached": int(match_doors_breached),
            "match_doors_breached_per_round": round(float(match_doors_breached / max(n_total, 1)), 4),
        }
        if ablate_nav_bfs and is_neural:
            out_res["ablate_nav_bfs"] = True
        if unknown_map and is_neural:
            out_res["unknown_map"] = True
        return out_res
    finally:
        env.close()


def eval_spatial(
    learner_or_name: Any,
    device: torch.device,
    seed: int,
    n_episodes: int = 32,
    *,
    opponent: str = "tactical",
    preset_id: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 750,
    ghost_stride: int = 2,
    include_bot_reference: bool = False,
    ablate_nav_bfs: bool = False,
    unknown_map: bool = False,
    belief_head: Any = None,
    spatial_probes: bool = True,
) -> dict[str, Any]:
    """Phase R0 opt-in spatial locomotion & occluded belief-ghost diagnostic (``--sections spatial``)."""
    _assert_no_human_cont_aim(rule_flags_or)
    res = _run_spatial_rollout(
        learner_or_name,
        device,
        seed,
        n_episodes,
        opponent=opponent,
        preset_id=preset_id,
        map_pool=map_pool,
        map_id=map_id,
        rule_flags_or=rule_flags_or,
        rule_flags_clear=rule_flags_clear,
        temperature=temperature,
        deterministic=deterministic,
        compile_agent=compile_agent,
        max_ticks=max_ticks,
        ghost_stride=ghost_stride,
        both_sides=False,
        ablate_nav_bfs=ablate_nav_bfs,
        unknown_map=unknown_map,
        belief_head=belief_head,
        spatial_probes=spatial_probes,
    )
    if include_bot_reference:
        res["bot_reference"] = _run_spatial_rollout(
            "tactical",
            device,
            seed,
            n_episodes,
            opponent="tactical",
            preset_id=preset_id,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=1.0,
            deterministic=deterministic,
            compile_agent=False,
            max_ticks=max_ticks,
            ghost_stride=ghost_stride,
            both_sides=True,
            spatial_probes=spatial_probes,
        )
    return res


def eval_memory_wipe(
    agent: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int = 32,
    *,
    wipe_tick: int = 120,
    recovery_window: int = 80,
    opponent: str = "tactical",
    preset_id: int = 0,
    map_pool: str = "spatial_heldout",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    deterministic: bool = False,
    compile_agent: bool = False,
    max_ticks: int = 750,
    occ_stride: int = 2,
) -> dict[str, Any]:
    """Phase R4 mid-round spatial memory wipe probe (same-state ablation + CRN impulse wipe)."""
    _assert_no_human_cont_aim(rule_flags_or)
    use_slam = bool(getattr(agent, "use_slam_obs", False))
    use_smem = bool(getattr(agent, "use_spatial_mem", False))
    use_rmem = bool(getattr(agent, "use_revisit_mem", False))
    if not (use_slam or use_smem or use_rmem):
        return {"skipped": True, "reason": "no_spatial_memory"}

    use_nav = _needs_nav_obs(agent)
    use_aud, use_vis = _multimodal_obs_flags([agent])
    has_swm = getattr(agent, "spatial_wm", None) is not None
    n_ep = max(1, int(n_episodes))
    n_total = 2 * n_ep
    t_wipe = max(1, int(wipe_tick))
    rec_win = max(1, int(recovery_window))
    stride = max(1, int(occ_stride))
    pool = _resolve_eval_map_pool(map_pool=map_pool, map_id=map_id)

    specs: list[Any] = []
    seed_arr = np.empty(n_total, dtype=np.uint64)
    learner_team_arr = np.empty(n_total, dtype=np.int64)
    rng_b = np.random.default_rng(int(seed) * 100 + 91)
    rng_r = np.random.default_rng(int(seed) * 100 + 92)
    for i in range(n_ep):
        sp = preset_mutator(
            preset_id=preset_id,
            map_seed=int(rng_b.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
        if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
            sp.max_ticks = int(max_ticks)
        specs.append(sp)
        seed_arr[i] = np.uint64(int(seed) * 1000 + 101 + i)
        learner_team_arr[i] = 0
    for i in range(n_ep):
        sp = preset_mutator(
            preset_id=preset_id,
            map_seed=int(rng_r.integers(1, 2**31 - 1)),
            map_id=pool[i % len(pool)],
            map_select=MAP_SELECT_EXPLICIT,
        )
        _apply_rule_flags(sp, rule_flags_or, rule_flags_clear)
        if int(max_ticks) > 0 and int(max_ticks) < int(sp.max_ticks):
            sp.max_ticks = int(max_ticks)
        specs.append(sp)
        seed_arr[n_ep + i] = np.uint64((int(seed) + 1) * 1000 + 101 + i)
        learner_team_arr[n_ep + i] = 1

    blue_sl = slice(0, n_ep)
    red_sl = slice(n_ep, 2 * n_ep)

    def _run_arm(
        do_wipe: bool,
        intact_snap_at_wipe: np.ndarray | None,
    ) -> dict[str, Any]:
        vr_b = _spec_vision_range(specs[0]) if specs else float(DEFAULT_VISION_RANGE)
        vr_r = _spec_vision_range(specs[n_ep]) if len(specs) > n_ep else vr_b
        opp_red = make_bot(str(opponent), seed=int(seed) * 100 + 91, vision_range=vr_b)
        opp_blue = make_bot(str(opponent), seed=int(seed) * 100 + 92, vision_range=vr_r)
        any_comms_active = any((int(sp.rule_flags) & int(RULE_TEAM_COMMS)) != 0 for sp in specs)
        env = TactiSwarmVecEnv(
            n_envs=n_total,
            preset_id=preset_id,
            seed=seed,
            auto_reset=False,
            specs=specs,
            include_nav_obs=bool(
                use_nav or _bot_needs_nav_obs(opp_red) or _bot_needs_nav_obs(opp_blue)
            ),
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_slam_obs=use_slam,
            include_callout_mask=any_comms_active,
        )
        try:
            ts = env.team_size
            n_act = 2 * ts
            obs = env.reset(seeds=seed_arr)

            learner_pol = make_policy(
                agent,
                device,
                int(seed) * 100 + 91,
                temperature=temperature,
                deterministic=deterministic,
                compile_agent=compile_agent,
                vision_range=vr_b,
            )
            learner_pol.reset(n_envs=n_total, team_size=ts)
            if hasattr(opp_red, "reset"):
                opp_red.reset(n_envs=n_ep, team_size=ts)
            if hasattr(opp_blue, "reset"):
                opp_blue.reset(n_envs=n_ep, team_size=ts)
            _seed_everything(int(seed) * 100 + 91)

            tiles_all = np.stack([env.get_map_tiles(e) for e in range(n_total)], axis=0)
            has_posture_api = hasattr(env, "get_agent_posture")
            env_smoke_active_v, env_turn_bloom_v, env_shield_raise_cd_v = _env_los_truth_views(env, n_total, n_act)

            occ_grid_g = int(getattr(agent, "spatial_wm_grid", 16)) if has_swm else 16
            swm_active_crop_mw = bool(
                has_swm
                and agent.spatial_wm is not None
                and getattr(agent.spatial_wm, "swm_active_crop", False)
            )
            occ_n_cells = occ_grid_g * occ_grid_g
            solid_g_all: np.ndarray | None = None
            cell_sf_t: torch.Tensor | None = None
            env_dims_env_np: np.ndarray | None = None
            env_dims_swm_t: torch.Tensor | None = None
            if has_swm or use_slam or use_smem or use_rmem:
                env_dims_env_np = np.asarray(
                    [float(map_dims(resolve_map_id(sp))[0]) for sp in env._specs],
                    dtype=np.float32,
                )
                env_dims_swm_t = torch.from_numpy(np.repeat(env_dims_env_np, ts)).to(
                    device=device, dtype=torch.float32
                )
            if has_swm:
                static_tiles_all = env.ensure_static_nav_cache()[0].copy()
                solid_g_all = compute_static_solid_grid_torch(
                    torch.from_numpy(static_tiles_all).to(device=device),
                    grid_size=occ_grid_g,
                    env_dims=env_dims_env_np,
                    active_crop=swm_active_crop_mw,
                ).cpu().numpy()
                cell_sf_t = compute_static_cell_feats(
                    torch.from_numpy(static_tiles_all).to(device=device),
                    grid_size=occ_grid_g,
                    env_dims=env_dims_env_np,
                    active_crop=swm_active_crop_mw,
                )

            def _extract_l(arr: np.ndarray) -> np.ndarray:
                return np.concatenate((arr[blue_sl, :ts], arr[red_sl, ts:n_act]), axis=0)

            use_swm_sight_mw = bool(
                has_swm
                and agent.spatial_wm is not None
                and getattr(agent.spatial_wm, "use_swm_sighting_mem", False)
            )
            swm_sight_carry_mw: torch.Tensor | None = (
                torch.zeros((n_total * ts, 2, occ_grid_g, occ_grid_g), device=device, dtype=torch.float32)
                if use_swm_sight_mw
                else None
            )
            swm_fov_mw_t: torch.Tensor | None = (
                torch.from_numpy(
                    np.repeat(np.asarray([float(s.fov_deg) for s in specs], dtype=np.float32), ts)
                ).to(device=device)
                if use_swm_sight_mw
                else None
            )
            swm_vr_mw_t: torch.Tensor | None = (
                torch.from_numpy(
                    np.repeat(np.asarray([_spec_vision_range(s) for s in specs], dtype=np.float32), ts)
                ).to(device=device)
                if use_swm_sight_mw
                else None
            )
            solid_sg_mw_t: torch.Tensor | None = (
                compute_static_solid_grid_torch(
                    torch.from_numpy(static_tiles_all).to(device=device),
                    grid_size=occ_grid_g,
                    block_low_cover_clear=True,
                    env_dims=env_dims_env_np,
                    active_crop=swm_active_crop_mw,
                )
                .unsqueeze(1)
                .expand(n_total, ts, occ_n_cells)
                .reshape(n_total * ts, occ_n_cells)
                if (use_swm_sight_mw and has_swm)
                else None
            )
            lc_dil_mw_t: torch.Tensor | None = (
                compute_low_cover_dilated_torch(torch.from_numpy(static_tiles_all).to(device=device))
                if (use_swm_sight_mw and has_swm)
                else None
            )
            lc_env_mw_t: torch.Tensor | None = (
                torch.repeat_interleave(torch.arange(n_total, device=device, dtype=torch.long), ts)
                if use_swm_sight_mw
                else None
            )
            swm_sight_grid_mw: torch.Tensor | None = None

            done = np.zeros(n_total, dtype=bool)
            winners = np.full(n_total, -1, dtype=np.int64)
            move = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
            aim = np.full((n_total, MAX_AGENTS), 3, dtype=np.uint8)
            act = np.zeros((n_total, MAX_AGENTS), dtype=np.uint8)
            call_all: np.ndarray | None = (
                np.zeros((n_total, MAX_AGENTS), dtype=np.uint8) if any_comms_active else None
            )
            snap_at_wipe: np.ndarray | None = None
            pre_wipe_div = 0.0
            live_at_wipe = np.zeros(n_total, dtype=bool)

            # Belief accumulators for t >= t_wipe
            post_nll_full: list[float] = []
            post_nll_win: list[float] = []
            post_cfov_sum = 0.0
            post_cfov_cnt = 0

            # Instantaneous same-state ablation (collected on intact arm only)
            inst_ep_intact: list[list[float]] = [[] for _ in range(n_total)]
            inst_ep_zero: list[list[float]] = [[] for _ in range(n_total)]
            inst_vis_intact: list[float] = []
            inst_vis_zero: list[float] = []
            inst_vis_lbl: list[float] = []

            km_caches_mw: dict[int, StaticBlueprintCache] = {}
            for t in range(round_loop_ticks(specs)):
                live_e = ~done
                if not bool(live_e.any()):
                    break

                if t == t_wipe:
                    so_now = obs.self_obs[:, :n_act].copy()
                    l_so_now = _extract_l(so_now)
                    live_at_wipe = live_e & (l_so_now[..., 8] > 0.5).any(axis=1)
                    if not do_wipe:
                        snap_at_wipe = so_now
                    else:
                        if intact_snap_at_wipe is not None:
                            pre_wipe_div = float(np.max(np.abs(so_now - intact_snap_at_wipe)))
                        if pre_wipe_div != 0.0:
                            raise AssertionError(
                                f"eval_memory_wipe CRN pre-wipe divergence {pre_wipe_div:.3e} != 0.0 at t={t_wipe}"
                            )
                        if use_slam:
                            l_agent_mask = np.zeros((n_total, MAX_AGENTS), dtype=np.bool_)
                            l_agent_mask[blue_sl, :ts] = True
                            l_agent_mask[red_sl, ts:n_act] = True
                            env.wipe_slam_ledger(agent_mask=l_agent_mask)
                        if swm_sight_carry_mw is not None:
                            swm_sight_carry_mw.zero_()
                        if learner_pol.state is not None:
                            wipe_fields: dict[str, torch.Tensor] = {}
                            if use_smem and learner_pol.state.h_spatial_mem is not None:
                                wipe_fields["h_spatial_mem"] = torch.zeros_like(
                                    learner_pol.state.h_spatial_mem
                                )
                            if learner_pol.state.h_gp_clr is not None:
                                wipe_fields["h_gp_clr"] = torch.zeros_like(
                                    learner_pol.state.h_gp_clr
                                )
                            if learner_pol.state.h_revisit_mem is not None:
                                wipe_fields["h_revisit_mem"] = torch.zeros_like(
                                    learner_pol.state.h_revisit_mem
                                )
                            if wipe_fields:
                                learner_pol.state = replace(learner_pol.state, **wipe_fields)

                # Capture pre-action SLAM view so wiped tick t_wipe sees exact zeroed SLAM
                pre_slam_tr = (
                    _extract_l(obs.slam_obs[:, :n_act]).copy()
                    if (use_slam and obs.slam_obs is not None)
                    else None
                )

                pending = learner_pol.act_batch_async(
                    obs,
                    team=learner_team_arr,
                    team_size=ts,
                    **_km_call_kwargs(
                        learner_pol,
                        env,
                        km_caches_mw,
                        team=learner_team_arr,
                        team_size=ts,
                        fallback_env_dims=env_dims_env_np,
                    ),
                )
                if call_all is not None:
                    call_all.fill(0)
                if not bool(done[blue_sl].all()):
                    rm, ra, rs_ = opp_red.act_batch(
                        _slice_batch_obs(obs, blue_sl),
                        team=1,
                        team_size=ts,
                        **_km_call_kwargs(opp_red, env, km_caches_mw, team=1, team_size=ts, env_indices=blue_sl),
                    )
                    move[blue_sl, ts:n_act], aim[blue_sl, ts:n_act], act[blue_sl, ts:n_act] = rm, ra, rs_
                    if call_all is not None:
                        rc = getattr(opp_red, "last_callouts", None)
                        if rc is not None:
                            call_all[blue_sl, ts:n_act] = rc
                if not bool(done[red_sl].all()):
                    bm, ba, bs_ = opp_blue.act_batch(
                        _slice_batch_obs(obs, red_sl),
                        team=0,
                        team_size=ts,
                        **_km_call_kwargs(opp_blue, env, km_caches_mw, team=0, team_size=ts, env_indices=red_sl),
                    )
                    move[red_sl, :ts], aim[red_sl, :ts], act[red_sl, :ts] = bm, ba, bs_
                    if call_all is not None:
                        bc = getattr(opp_blue, "last_callouts", None)
                        if bc is not None:
                            call_all[red_sl, :ts] = bc
                lm, la, ls_ = learner_pol.finish_batch_async(pending)
                move[blue_sl, :ts], aim[blue_sl, :ts], act[blue_sl, :ts] = lm[blue_sl], la[blue_sl], ls_[blue_sl]
                move[red_sl, ts:n_act], aim[red_sl, ts:n_act], act[red_sl, ts:n_act] = lm[red_sl], la[red_sl], ls_[red_sl]
                if call_all is not None:
                    lc = getattr(learner_pol, "last_callouts", None)
                    if lc is not None:
                        call_all[blue_sl, :ts] = lc[blue_sl]
                        call_all[red_sl, ts:n_act] = lc[red_sl]

                pre_so_tr = _extract_l(obs.self_obs[:, :n_act])
                pre_alive_tr = (pre_so_tr[..., 8] > 0.5) & live_e[:, None]
                if use_swm_sight_mw and swm_sight_carry_mw is not None:
                    pre_tok_mw = _extract_l(obs.tokens[:, :n_act])
                    pre_tm_mw = _extract_l(obs.token_mask[:, :n_act])
                    so_mw_t = torch.from_numpy(np.ascontiguousarray(pre_so_tr.reshape(n_total * ts, -1))).to(
                        device=device, dtype=torch.float32
                    )
                    tk_mw_t = torch.from_numpy(
                        np.ascontiguousarray(pre_tok_mw.reshape(n_total * ts, pre_tok_mw.shape[-2], pre_tok_mw.shape[-1]))
                    ).to(device=device, dtype=torch.float32)
                    tm_mw_t = torch.from_numpy(
                        np.ascontiguousarray(pre_tm_mw.reshape(n_total * ts, pre_tm_mw.shape[-1]))
                    ).to(device=device, dtype=torch.float32)
                    cf_sg_mw_t: torch.Tensor | None = None
                    if (
                        bool(getattr(agent.spatial_wm, "swm_sighting_clear_fov", True))
                        and obs.ray_obs is not None
                        and swm_fov_mw_t is not None
                        and swm_vr_mw_t is not None
                    ):
                        pre_ray_mw = _extract_l(obs.ray_obs[:, :n_act])
                        ro_mw_t = torch.from_numpy(
                            np.ascontiguousarray(
                                pre_ray_mw.reshape(n_total * ts, pre_ray_mw.shape[-2], pre_ray_mw.shape[-1])
                            )
                        ).to(device=device, dtype=torch.float32)
                        cf_sg_mw_t = compute_honest_clear_fov_mask_torch(
                            so_mw_t,
                            ro_mw_t,
                            solid_sg_mw_t,
                            grid_size=occ_grid_g,
                            fov_deg=swm_fov_mw_t,
                            vision_range=swm_vr_mw_t,
                            low_cover_dil=lc_dil_mw_t,
                            low_cover_env_idx=lc_env_mw_t,
                            apply_prone_conceal_cap=True,
                            env_dims=env_dims_swm_t,
                            active_crop=swm_active_crop_mw,
                        )
                    swm_sight_carry_mw, swm_sight_grid_mw = step_entity_sighting_grid(
                        swm_sight_carry_mw,
                        so_mw_t,
                        tk_mw_t,
                        tm_mw_t,
                        grid_size=occ_grid_g,
                        env_dims=env_dims_swm_t,
                        clear_fov_mask=cf_sg_mw_t,
                        active_crop=swm_active_crop_mw,
                    )

                if has_swm and t >= t_wipe and ((t - t_wipe) % stride == 0):
                    assert learner_pol.state is not None and agent.spatial_wm is not None
                    assert solid_g_all is not None and cell_sf_t is not None
                    pre_so_all = obs.self_obs[:, :n_act].copy()
                    pre_tm_tr = _extract_l(obs.token_mask[:, :n_act])
                    pre_tok_tr = _extract_l(obs.tokens[:, :n_act])
                    pre_gs = obs.global_state.copy()
                    pre_posture_all = (
                        env.get_agent_posture()[:, :n_act].copy() if has_posture_api else None
                    )
                    pre_posture_tr = _extract_l(pre_posture_all) if pre_posture_all is not None else None
                    vis_tok_mask = (pre_tm_tr > 0) & (pre_tok_tr[..., 1] > 0.5)

                    with torch.inference_mode():
                        st_h = learner_pol.state.prev_h
                        st_hsoc = learner_pol.state.h_social
                        z_soc = _normalize_social_hidden(agent, st_hsoc)
                        z_opp = z_soc[..., agent.team_dim :]
                        so_occ_t = torch.from_numpy(
                            np.ascontiguousarray(pre_so_tr.reshape(n_total * ts, -1))
                        ).to(device=st_h.device, dtype=st_h.dtype)
                        csf_exp = cell_sf_t.unsqueeze(1).expand(
                            n_total, ts, occ_n_cells, cell_sf_t.shape[-1]
                        ).reshape(n_total * ts, occ_n_cells, cell_sf_t.shape[-1])
                        slam_occ_t = (
                            torch.from_numpy(
                                np.ascontiguousarray(pre_slam_tr.reshape(n_total * ts, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS))
                            ).to(device=st_h.device, dtype=torch.float32)
                            if (use_slam and pre_slam_tr is not None)
                            else None
                        )
                        smem_occ_t = (
                            learner_pol.state.h_spatial_mem.to(device=st_h.device, dtype=torch.float32)
                            if (use_smem and learner_pol.state.h_spatial_mem is not None)
                            else None
                        )
                        occ_lg, _ = agent.spatial_wm.predict_occupancy_logits(
                            st_h,
                            z_opp.to(st_h.dtype),
                            self_obs=so_occ_t,
                            cell_static_feats=csf_exp,
                            slam_obs=slam_occ_t,
                            spatial_mem=smem_occ_t,
                            sighting_grid=swm_sight_grid_mw,
                            env_dims=env_dims_swm_t,
                            mem_dims=env_dims_swm_t,
                        )
                        occ_p_np = F.softmax(occ_lg.float(), dim=-1).cpu().numpy().reshape(n_total, ts, occ_n_cells)
                        vis_lg = agent.spatial_wm.predict_visibility_logits(
                            st_h,
                            z_opp.to(st_h.dtype),
                            self_obs=so_occ_t,
                            slam_obs=slam_occ_t,
                            spatial_mem=smem_occ_t,
                            env_dims=env_dims_swm_t,
                            mem_dims=env_dims_swm_t,
                        )
                        vis_p_np = torch.sigmoid(vis_lg[..., 0].float()).cpu().numpy().reshape(n_total, ts)

                        if not do_wipe:
                            z_slam = torch.zeros_like(slam_occ_t) if slam_occ_t is not None else None
                            z_smem = torch.zeros_like(smem_occ_t) if smem_occ_t is not None else None
                            occ_lg_z, _ = agent.spatial_wm.predict_occupancy_logits(
                                st_h,
                                z_opp.to(st_h.dtype),
                                self_obs=so_occ_t,
                                cell_static_feats=csf_exp,
                                slam_obs=z_slam,
                                spatial_mem=z_smem,
                                sighting_grid=(
                                    torch.zeros_like(swm_sight_grid_mw)
                                    if swm_sight_grid_mw is not None
                                    else None
                                ),
                                env_dims=env_dims_swm_t,
                                mem_dims=env_dims_swm_t,
                            )
                            occ_pz_np: np.ndarray | None = (
                                F.softmax(occ_lg_z.float(), dim=-1).cpu().numpy().reshape(n_total, ts, occ_n_cells)
                            )
                            vis_lg_z = agent.spatial_wm.predict_visibility_logits(
                                st_h,
                                z_opp.to(st_h.dtype),
                                self_obs=so_occ_t,
                                slam_obs=z_slam,
                                spatial_mem=z_smem,
                                env_dims=env_dims_swm_t,
                                mem_dims=env_dims_swm_t,
                            )
                            vis_pz_np: np.ndarray | None = (
                                torch.sigmoid(vis_lg_z[..., 0].float()).cpu().numpy().reshape(n_total, ts)
                            )
                        else:
                            occ_pz_np = None
                            vis_pz_np = None

                    gs_ag = pre_gs[:, 16 : 16 + 4 * n_act].reshape(n_total, n_act, 4)
                    in_window = t < (t_wipe + rec_win)
                    for e_int in np.flatnonzero(live_e):
                        e_i = int(e_int)
                        l_team = int(learner_team_arr[e_i])
                        en_base = ts if l_team == 0 else 0
                        en_sl = slice(en_base, en_base + ts)
                        en_xy_norm = gs_ag[e_i, en_sl, 0:2].astype(np.float64)
                        en_alive = gs_ag[e_i, en_sl, 2] > 1e-4
                        tiles_e = tiles_all[e_i]
                        base_fov = float(specs[e_i].fov_deg)
                        base_vr = float(specs[e_i].vision_range)
                        rf_e = int(specs[e_i].rule_flags)
                        smoke_cqb_e = bool(rf_e & int(RULE_SMOKE_CQB_LOS))
                        solid_e = solid_g_all[e_i]
                        env_smoke_xyr = _read_active_env_smokes(env, env_smoke_active_v, e_i)

                        for a_i in range(ts):
                            if not bool(pre_alive_tr[e_i, a_i]):
                                continue
                            ego_x_n = float(pre_so_tr[e_i, a_i, 0])
                            ego_y_n = float(pre_so_tr[e_i, a_i, 1])
                            ego_x = ego_x_n * float(OBS_POS_SCALE)
                            ego_y = ego_y_n * float(OBS_POS_SCALE)
                            ca_a = float(pre_so_tr[e_i, a_i, 4])
                            sa_a = float(pre_so_tr[e_i, a_i, 5])
                            is_scout = bool(pre_so_tr[e_i, a_i, 12] > 0.5)
                            eff_fov = min(360.0, max(10.0, base_fov + (20.0 if is_scout else 0.0)))
                            chf_a = math.cos(math.radians(eff_fov * 0.5))
                            ego_idx = (0 if l_team == 0 else ts) + a_i
                            ego_blind_ticks = int(round(float(pre_so_tr[e_i, a_i, 40]) * 40.0))
                            ego_turn_bloom = (
                                float(env_turn_bloom_v[e_i, ego_idx])
                                if env_turn_bloom_v is not None
                                else 0.0
                            )
                            if env_smoke_active_v is not None:
                                smoke_xyr = env_smoke_xyr
                            else:
                                sm_mask = (pre_tm_tr[e_i, a_i] > 0) & (pre_tok_tr[e_i, a_i, :, 3] > 0.5)
                                smoke_xyr = []
                                if bool(sm_mask.any()):
                                    for row in pre_tok_tr[e_i, a_i, sm_mask]:
                                        smoke_xyr.append(
                                            (ego_x + float(row[6]) * 32.0, ego_y + float(row[7]) * 32.0, float(row[11]) * 10.0)
                                        )
                            eff_vr_a = _agent_eff_vision_range(
                                base_vr,
                                rf_e,
                                ego_x,
                                ego_y,
                                ego_turn_bloom,
                                ego_blind_ticks,
                                smoke_xyr,
                            )
                            ego_p = int(pre_posture_tr[e_i, a_i]) if pre_posture_tr is not None else 0
                            ego_vault = bool(pre_so_tr[e_i, a_i, 37] > 0.5)
                            eye_x, eye_y = _lean_eye_xy(ego_x, ego_y, ca_a, sa_a, ego_p)
                            ego_sight_z = _sight_z_from_posture(ego_p, vaulting=ego_vault)

                            vm = vis_tok_mask[e_i, a_i]
                            vis_rel_norm = pre_tok_tr[e_i, a_i, vm, 6:8].astype(np.float64) * 0.5

                            p_u = occ_p_np[e_i, a_i].astype(np.float64)
                            cf_mask_g = _compute_cell_clear_fov_mask_np(
                                tiles_e,
                                solid_e,
                                eye_x,
                                eye_y,
                                ca_a,
                                sa_a,
                                chf_a,
                                eff_vr_a,
                                smoke_xyr,
                                grid_size=occ_grid_g,
                                obs_sight_z=ego_sight_z,
                                smoke_cqb_los=smoke_cqb_e,
                                env_dim=(float(env_dims_env_np[e_i]) if (swm_active_crop_mw and env_dims_env_np is not None) else None),
                            )
                            post_cfov_sum += float(p_u[cf_mask_g].sum())
                            post_cfov_cnt += 1

                            if not do_wipe and vis_pz_np is not None:
                                ego_muzzle_rev = (
                                    (int(env_shield_raise_cd_v[e_i, ego_idx]) >> 4) & 0x0F
                                    if env_shield_raise_cd_v is not None
                                    else 0
                                )
                                in_los_gt = False
                                for j_en in np.flatnonzero(en_alive):
                                    en_idx = en_base + int(j_en)
                                    ex_w = float(en_xy_norm[j_en, 0]) * float(OBS_POS_SCALE)
                                    ey_w = float(en_xy_norm[j_en, 1]) * float(OBS_POS_SCALE)
                                    en_p = int(pre_posture_all[e_i, en_idx]) if pre_posture_all is not None else 0
                                    en_vault = bool(pre_so_all[e_i, en_idx, 37] > 0.5)
                                    en_eye_x, en_eye_y = _lean_eye_xy(
                                        ex_w,
                                        ey_w,
                                        float(pre_so_all[e_i, en_idx, 4]),
                                        float(pre_so_all[e_i, en_idx, 5]),
                                        en_p,
                                    )
                                    if _enemy_has_los_to_ego(
                                        tiles_e,
                                        ego_eye_x=eye_x,
                                        ego_eye_y=eye_y,
                                        ego_posture=ego_p,
                                        ego_vault=ego_vault,
                                        en_eye_x=en_eye_x,
                                        en_eye_y=en_eye_y,
                                        en_posture=en_p,
                                        en_vault=en_vault,
                                        base_vr=base_vr,
                                        smoke_xyr=env_smoke_xyr,
                                        smoke_cqb_los=smoke_cqb_e,
                                        en_blind_ticks=int(round(float(pre_so_all[e_i, en_idx, 40]) * 40.0)),
                                        en_turn_bloom=(
                                            float(env_turn_bloom_v[e_i, en_idx])
                                            if env_turn_bloom_v is not None
                                            else 0.0
                                        ),
                                        en_x=ex_w,
                                        en_y=ey_w,
                                        ego_muzzle_reveal=ego_muzzle_rev,
                                        rule_flags=rf_e,
                                    ):
                                        in_los_gt = True
                                        break
                                inst_vis_intact.append(float(vis_p_np[e_i, a_i]))
                                inst_vis_zero.append(float(vis_pz_np[e_i, a_i]))
                                inst_vis_lbl.append(1.0 if in_los_gt else 0.0)

                            rel_en = np.clip(en_xy_norm - np.array([ego_x_n, ego_y_n]), -1.0, 1.0)
                            if vis_rel_norm.shape[0] > 0:
                                dv = rel_en[:, None, :] - vis_rel_norm[None, :, :]
                                is_vis_en = (dv * dv).sum(axis=-1).min(axis=-1) < (0.03 * 0.03)
                            else:
                                is_vis_en = np.zeros(ts, dtype=bool)
                            occ_idxs = np.flatnonzero(en_alive & (~is_vis_en))
                            if occ_idxs.size > 0:
                                occ_ex, occ_ey = _norm_pos_to_grid_xy(
                                    en_xy_norm[occ_idxs, 0],
                                    en_xy_norm[occ_idxs, 1],
                                    occ_grid_g,
                                    env_dim=(float(env_dims_env_np[e_i]) if (swm_active_crop_mw and env_dims_env_np is not None) else None),
                                )
                                occ_cells = occ_ey * occ_grid_g + occ_ex
                                nll_val = float(-np.log(np.maximum(p_u[occ_cells], 1e-12)).mean())
                                post_nll_full.append(nll_val)
                                if in_window:
                                    post_nll_win.append(nll_val)
                                if not do_wipe and occ_pz_np is not None:
                                    p_z = occ_pz_np[e_i, a_i].astype(np.float64)
                                    nll_z = float(-np.log(np.maximum(p_z[occ_cells], 1e-12)).mean())
                                    inst_ep_intact[e_i].append(nll_val)
                                    inst_ep_zero[e_i].append(nll_z)

                if call_all is not None:
                    obs, _, d = env.step(move, aim, act, callouts=call_all, auto_reset=False)
                else:
                    obs, _, d = env.step(move, aim, act, auto_reset=False)
                events, ev_counts = env.get_events()
                for e_i in np.flatnonzero((ev_counts > 0) & live_e):
                    e_int = int(e_i)
                    for ev in events[e_int, : int(ev_counts[e_int])]:
                        if int(ev["kind"]) == EV_DOOR_BREACH:
                            tiles_all[e_int] = env.get_map_tiles(e_int)
                            break

                newly = d.astype(bool) & (~done)
                for e in np.flatnonzero(newly):
                    winners[e] = int(env.get_stats(int(e)).winner)
                done |= newly
                if done.all():
                    break

            wins = (winners == learner_team_arr).astype(np.float64)
            return {
                "wins": wins,
                "n_unfinished": int((~done).sum()),
                "live_at_wipe": live_at_wipe,
                "snap_at_wipe": snap_at_wipe,
                "pre_wipe_div": pre_wipe_div,
                "post_nll_full": float(np.mean(post_nll_full)) if post_nll_full else None,
                "post_nll_win": float(np.mean(post_nll_win)) if post_nll_win else None,
                "post_cfov": float(post_cfov_sum / post_cfov_cnt) if post_cfov_cnt > 0 else None,
                "inst_ep_intact": inst_ep_intact,
                "inst_ep_zero": inst_ep_zero,
                "inst_vis_intact": inst_vis_intact,
                "inst_vis_zero": inst_vis_zero,
                "inst_vis_lbl": inst_vis_lbl,
            }
        finally:
            env.close()

    intact = _run_arm(do_wipe=False, intact_snap_at_wipe=None)
    wiped = _run_arm(do_wipe=True, intact_snap_at_wipe=intact["snap_at_wipe"])

    live_m = intact["live_at_wipe"]
    live_frac = float(live_m.mean())
    wr_intact = float(intact["wins"].mean())
    wr_wiped = float(wiped["wins"].mean())
    delta_wr = float(wr_intact - wr_wiped)
    delta_wr_live = (
        float((intact["wins"][live_m] - wiped["wins"][live_m]).mean()) if bool(live_m.any()) else 0.0
    )

    # (A) Instantaneous same-state paired belief ablation with episode-cluster bootstrap 95% CI
    occ_nll_intact: float | None = None
    occ_nll_zero_mem: float | None = None
    instant_delta_occ_nll: float | None = None
    instant_delta_occ_nll_ci95: list[float] | None = None
    vis_auroc_intact: float | None = None
    vis_auroc_zero_mem: float | None = None
    instant_delta_vis_auroc: float | None = None

    valid_eps = [e for e in range(n_total) if len(intact["inst_ep_intact"][e]) > 0]
    if valid_eps:
        ep_sum_int = np.array([sum(intact["inst_ep_intact"][e]) for e in valid_eps], dtype=np.float64)
        ep_sum_zer = np.array([sum(intact["inst_ep_zero"][e]) for e in valid_eps], dtype=np.float64)
        ep_cnt = np.array([len(intact["inst_ep_intact"][e]) for e in valid_eps], dtype=np.float64)
        tot_cnt = float(ep_cnt.sum())
        occ_nll_intact = float(ep_sum_int.sum() / tot_cnt)
        occ_nll_zero_mem = float(ep_sum_zer.sum() / tot_cnt)
        instant_delta_occ_nll = float(occ_nll_zero_mem - occ_nll_intact)
        if len(valid_eps) >= 2:
            rng_bs = np.random.default_rng(int(seed) + 54321)
            b_idx = rng_bs.integers(0, len(valid_eps), size=(2000, len(valid_eps)))
            b_cnt = np.maximum(ep_cnt[b_idx].sum(axis=1), 1.0)
            b_delta = (ep_sum_zer[b_idx].sum(axis=1) - ep_sum_int[b_idx].sum(axis=1)) / b_cnt
            instant_delta_occ_nll_ci95 = [
                round(float(np.percentile(b_delta, 2.5)), 4),
                round(float(np.percentile(b_delta, 97.5)), 4),
            ]
        else:
            instant_delta_occ_nll_ci95 = [round(instant_delta_occ_nll, 4), round(instant_delta_occ_nll, 4)]

    if intact["inst_vis_lbl"]:
        lbl_arr = np.asarray(intact["inst_vis_lbl"], dtype=np.float64)
        vis_auroc_intact = _binary_auroc_np(np.asarray(intact["inst_vis_intact"], dtype=np.float64), lbl_arr)
        vis_auroc_zero_mem = _binary_auroc_np(np.asarray(intact["inst_vis_zero"], dtype=np.float64), lbl_arr)
        if vis_auroc_intact is not None and vis_auroc_zero_mem is not None:
            instant_delta_vis_auroc = float(vis_auroc_intact - vis_auroc_zero_mem)

    pw_int = intact["post_nll_full"]
    pw_wip = wiped["post_nll_full"]
    delta_pw = float(pw_wip - pw_int) if (pw_int is not None and pw_wip is not None) else None
    pw_w_int = intact["post_nll_win"]
    pw_w_wip = wiped["post_nll_win"]
    delta_pw_w = float(pw_w_wip - pw_w_int) if (pw_w_int is not None and pw_w_wip is not None) else None

    result: dict[str, Any] = {
        "skipped": False,
        "memory_kind": "+".join(
            name
            for flag, name in (
                (use_slam, "slam"),
                (use_smem, "spatial_mem"),
                (use_rmem, "revisit_mem"),
            )
            if flag
        ),
        "n_episodes_per_seat": int(n_ep),
        "n_paired_episodes": int(n_total),
        "round_horizon": "natural",
        "n_unfinished": int(intact["n_unfinished"]) + int(wiped["n_unfinished"]),
        "map_pool": str(map_pool),
        "map_id": map_id,
        "wipe_tick": int(t_wipe),
        "recovery_window": int(rec_win),
        "pre_wipe_divergence": float(wiped["pre_wipe_div"]),
        "live_at_wipe_frac": round(live_frac, 4),
        "wr_intact": round(wr_intact, 4),
        "wr_wiped": round(wr_wiped, 4),
        "delta_wr": round(delta_wr, 4),
        "delta_wr_given_live": round(delta_wr_live, 4),
        "occ_nll_intact": round(occ_nll_intact, 4) if occ_nll_intact is not None else None,
        "occ_nll_zero_mem": round(occ_nll_zero_mem, 4) if occ_nll_zero_mem is not None else None,
        "instant_delta_occ_nll": round(instant_delta_occ_nll, 4) if instant_delta_occ_nll is not None else None,
        "instant_delta_occ_nll_ci95": instant_delta_occ_nll_ci95,
        "vis_auroc_intact": round(vis_auroc_intact, 4) if vis_auroc_intact is not None else None,
        "vis_auroc_zero_mem": round(vis_auroc_zero_mem, 4) if vis_auroc_zero_mem is not None else None,
        "instant_delta_vis_auroc": round(instant_delta_vis_auroc, 4) if instant_delta_vis_auroc is not None else None,
        "post_wipe_occ_nll_intact": round(pw_int, 4) if pw_int is not None else None,
        "post_wipe_occ_nll_wiped": round(pw_wip, 4) if pw_wip is not None else None,
        "delta_post_wipe_occ_nll": round(delta_pw, 4) if delta_pw is not None else None,
        "post_wipe_occ_nll_window_intact": round(pw_w_int, 4) if pw_w_int is not None else None,
        "post_wipe_occ_nll_window_wiped": round(pw_w_wip, 4) if pw_w_wip is not None else None,
        "delta_post_wipe_occ_nll_window": round(delta_pw_w, 4) if delta_pw_w is not None else None,
        "post_wipe_clear_fov_viol_intact": round(intact["post_cfov"], 6) if intact["post_cfov"] is not None else None,
        "post_wipe_clear_fov_viol_wiped": round(wiped["post_cfov"], 6) if wiped["post_cfov"] is not None else None,
    }
    return result


def _to_cpu_eval_copy(agent: TactiSwarmAgent) -> TactiSwarmAgent:
    """Create an isolated CPU eval copy of ``agent`` (preserving subclass overrides if any)."""
    if type(agent) is TactiSwarmAgent:
        cpu_agent = TactiSwarmAgent(**agent.config_dict())
        cpu_agent.load_state_dict({k: v.detach().cpu() for k, v in agent.state_dict().items()})
        cpu_agent.eval()
        return cpu_agent
    return copy.deepcopy(agent).to("cpu").eval()


def _make_nano_bench_aux_inputs(
    cpu_agent: TactiSwarmAgent,
    gen: torch.Generator,
) -> dict[str, Any]:
    nav = (
        torch.rand(5, cpu_agent.nav_obs_dim, generator=gen)
        if _needs_nav_obs(cpu_agent)
        else None
    )
    if getattr(cpu_agent, "use_vq_radio", False):
        radio_prev_emb: torch.Tensor | None = torch.randn(1, 5, VQ_CODE_DIM, generator=gen)
        radio_mask: torch.Tensor | None = (~torch.eye(5, dtype=torch.bool)).unsqueeze(0)
    else:
        radio_prev_emb = None
        radio_mask = None
    if getattr(cpu_agent, "use_macro_radio", False):
        mr_prev_emb: torch.Tensor | None = torch.randn(1, 5, MACRO_RADIO_DIM, generator=gen)
        mr_prev_code: torch.Tensor | None = torch.zeros(1, 5, dtype=torch.long)
        mr_mask: torch.Tensor | None = (~torch.eye(5, dtype=torch.bool)).unsqueeze(0)
    else:
        mr_prev_emb = None
        mr_prev_code = None
        mr_mask = None
    if getattr(cpu_agent, "use_voice_film", False):
        vf = cpu_agent.precompute_voice_film(torch.randn(1, cpu_agent.tactic_dim, generator=gen))
    else:
        vf = None
    slam_obs = (
        torch.rand(5, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS, generator=gen)
        if getattr(cpu_agent, "use_slam_obs", False)
        else None
    )
    # CT-4 stems (#348): synthetic sensor tensors of the env's shapes, drawn last so a stem-free
    # agent's inputs stay unchanged (in ``paired_nano_ab_bench`` a multimodal arm A still shifts
    # arm B's draws, which latency does not depend on).
    audio_obs: torch.Tensor | None = (
        torch.rand(5, int(cpu_agent.audio_ears), int(cpu_agent.audio_dim), generator=gen)
        if getattr(cpu_agent, "use_audio_stem", False)
        else None
    )
    vis_obs: torch.Tensor | None = (
        torch.rand(5, VIS_H, VIS_W, VIS_C, generator=gen)
        if getattr(cpu_agent, "pixel_stem", None) is not None
        else None
    )
    static_blueprint: torch.Tensor | None = (
        torch.rand(5, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID, generator=gen)
        if bool(getattr(cpu_agent, "use_static_map_obs", False))
        else None
    )
    match_brief_base: torch.Tensor | None = (
        torch.rand(5, MATCH_BRIEF_DIM, generator=gen)
        if bool(getattr(cpu_agent, "use_match_brief", False))
        else None
    )
    return {
        "nav": nav,
        "radio_prev_emb": radio_prev_emb,
        "radio_mask": radio_mask,
        "mr_prev_emb": mr_prev_emb,
        "mr_prev_code": mr_prev_code,
        "mr_mask": mr_mask,
        "vf": vf,
        "slam_obs": slam_obs,
        "audio_obs": audio_obs,
        "vis_obs": vis_obs,
        "static_blueprint": static_blueprint,
        "match_brief_base": match_brief_base,
        "state": cpu_agent.init_state(5),
    }


def _multimodal_stem_param_count(cpu_agent: TactiSwarmAgent) -> int:
    """Closed-form parameter count of the CT-4 audio stem, pixel stem and visual cross-attention.

    Mirrors ``AudioEnvelopeStem`` + its zero gate (11,072 at d_model=128), ``NanoPatchPixelStem``
    (45,504) and ``ZeroGatedVisualCrossAttention`` (33,472 at attn_dim=64) from their layer shapes,
    so ``nano_audit``'s ``expected_params_ref`` stays an independent reference rather than a
    re-count of the model's own parameters.
    """
    stems = getattr(cpu_agent, "stems", None)
    if stems is None:
        return 0
    d = int(cpu_agent.d_model)
    total = 0
    if bool(getattr(cpu_agent, "use_audio_stem", False)):
        a_in = int(cpu_agent.audio_dim)
        ears = int(cpu_agent.audio_ears)
        hid = 64  # AudioEnvelopeStem default hidden width
        # fc1 + fc2 + ear tags + LayerNorm + ZeroGatedResidualStem alpha
        total += (a_in * hid + hid) + (hid * d + d) + ears * d + 2 * d + d
    if getattr(cpu_agent, "pixel_stem", None) is not None:
        patch_in = 8 * 8 * VIS_C
        patch_dim = 64
        # patch_proj + merge_proj (2x2 merge) + LayerNorm
        total += (patch_in * patch_dim + patch_dim) + (4 * patch_dim * d + d) + 2 * d
    vca = getattr(stems, "visual_cross_attn", None)
    if vca is not None:
        a = int(getattr(vca, "attn_dim", cpu_agent.attn_dim))
        # q_norm + q_proj + kv_proj + out_proj + alpha
        total += 2 * d + (d * a + a) + (d * 2 * a + 2 * a) + (a * d + d) + d
    return total


def _world_core_param_delta(cpu_agent: TactiSwarmAgent) -> int:
    """Closed-form parameter difference of a ``use_world_core=True`` agent from the legacy reference.

    Both architectures build the same encoders, MinGRUs, JEPA head, heads and flag modules at the
    same sizes, except where the WorldCore feeds a learned action embedding ``e_act`` (width
    ``E = action_embed_dim``, 32) instead of the legacy previous-action one-hot (width
    ``A = ACTION_OH_DIM``, 21). Its modular stem bank (proprio + ray + rule + base bias + norm)
    has exactly the legacy ``self_encoder`` + ``ray_encoder`` count, so it adds nothing. What differs:

    - ``ActionEncoder``: bias-free ``Linear(A, E)`` + optional ``LayerNorm(E)`` (new; 736 at
      defaults, 672 when ``action_encoder_norm=False`` for norm-free Era-3/4 WorldCore migrations).
    - ``phys_mingru`` / ``social_mingru``: input ``2 * d_model + E`` instead of ``2 * d_model + A``;
      each ``MinGRUCell`` projects to ``2 * hidden`` (+1,760 at defaults).
    - ``jepa_dyn``: ``dyn_fc1`` input ``d_model + E`` instead of ``d_model + A`` (+1,760); gone
      with ``strip_jepa_dyn``, so a stripped WorldCore agent drops 83,328 rather than 81,568.
    - Voice-FiLM ``social_in`` modulates the ``2 * d_model`` ``[h_t, dh_t]`` slice without the
      action one-hot: ``-2 * tactic_dim * A`` (-2,688 at defaults).

    Returns 0 for a legacy agent. 4,256 for a default WorldCore agent (414,382 vs 410,126).
    """
    if not bool(getattr(cpu_agent, "use_world_core", False)):
        return 0
    e_dim = int(cpu_agent.action_embed_dim)
    a_dim = int(ACTION_OH_DIM)
    widen = e_dim - a_dim
    total = a_dim * e_dim  # ActionEncoder proj (no bias)
    if bool(getattr(cpu_agent, "action_encoder_norm", True)):
        total += 2 * e_dim  # ActionEncoder LayerNorm
    total += widen * 2 * (int(cpu_agent.phys_dim) + int(cpu_agent.social_dim))  # MinGRU proj inputs
    if not bool(getattr(cpu_agent, "strip_jepa_dyn", False)):
        total += widen * int(cpu_agent.dyn_hidden)  # jepa_dyn.dyn_fc1 input
    if bool(getattr(cpu_agent, "use_voice_film", False)):
        total -= 2 * int(cpu_agent.tactic_dim) * a_dim  # voice_film_social_in drops the action slice
    return total


def nano_expected_params_ref(cpu_agent: TactiSwarmAgent) -> int:
    """Closed-form parameter count ``nano_audit`` compares against ``count_parameters()``.

    Built from layer shapes and config dims, never by summing the model's own parameters, so a
    mismatch means a module grew or shrank without the reference being told. The legacy agent is
    the base; ``_world_core_param_delta`` adds what a ``use_world_core=True`` agent builds
    differently, and every flag term below applies unchanged to both architectures.
    """
    if cpu_agent.use_vq_radio and cpu_agent.use_voice_film:
        expected_params_ref = 495_886
    elif cpu_agent.use_vq_radio:
        expected_params_ref = 421_518
    elif cpu_agent.use_voice_film:
        expected_params_ref = 481_038
    else:
        expected_params_ref = 406_670
    n_aim = int(getattr(cpu_agent, "num_aim_deltas", NUM_AIM_DELTAS))
    if n_aim != NUM_AIM_DELTAS:
        expected_params_ref += (n_aim - NUM_AIM_DELTAS) * (int(cpu_agent.d_model) + 1)
    n_stance = int(getattr(cpu_agent, "num_stance_acts", NUM_STANCE_ACTS))
    if n_stance != NUM_STANCE_ACTS:
        expected_params_ref += (n_stance - NUM_STANCE_ACTS) * (int(cpu_agent.d_model) + 1)
    if bool(getattr(cpu_agent, "use_callout_head", False)):
        n_co = int(getattr(cpu_agent, "num_callout_acts", 20))
        d_m = int(cpu_agent.d_model)
        # callout_head (d->C + bias) + zero-init call_kind_emb (C*d) + training-only call_listener_head (d->C + bias)
        expected_params_ref += n_co * (d_m + 1)
        if getattr(cpu_agent, "call_kind_emb", None) is not None:
            expected_params_ref += n_co * d_m
        if getattr(cpu_agent, "call_listener_head", None) is not None:
            expected_params_ref += n_co * (d_m + 1)
    so_dim_agent = int(getattr(cpu_agent, "self_obs_dim", 50))
    if so_dim_agent != 50:
        expected_params_ref += (so_dim_agent - 50) * int(cpu_agent.d_model)
    tok_dim_agent = int(getattr(cpu_agent, "token_dim", 16))
    if tok_dim_agent != 16:
        expected_params_ref += (tok_dim_agent - 16) * int(cpu_agent.d_model)
    if cpu_agent.use_nav_obs:
        expected_params_ref += 32 * (int(cpu_agent.nav_obs_dim) + 1 + int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_local_geo_skip", False)):
        expected_params_ref += 32 * (int(cpu_agent.nav_obs_dim) + 1 + int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_dir_move_head", False)):
        expected_params_ref += directional_move_head_param_count(d_model=int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_proprio_slip", False)):
        expected_params_ref += proprio_slip_param_count(d_model=int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_revisit_mem", False)):
        expected_params_ref += revisit_grid_memory_param_count(
            d_model=int(cpu_agent.d_model),
            local_ring=bool(getattr(cpu_agent, "revisit_local_ring", False)),
        )
    if bool(getattr(cpu_agent, "use_armed_ego_compass", False)):
        expected_params_ref += armed_ego_compass_param_count(d_model=int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_grid_prop", False)):
        expected_params_ref += grid_prop_param_count(d_model=int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "use_unit_bearing_enc", False)):
        expected_params_ref += UNIT_BEARING_DIM * int(cpu_agent.d_model)
    if bool(getattr(cpu_agent, "armed_relative_nav", False)):
        expected_params_ref += ARMED_REL_NAV_DIM * 32
    if bool(getattr(cpu_agent, "use_static_map_obs", False)):
        bp_c = int(STATIC_BP_CHANNELS)
        # conv1(10,32,3)+gn1(32) + conv2(32,32,3)+gn2(32) + conv3(32,32,3)+gn3(32) + dw4(32,3)+pw4(32,bp_c)+gn4(bp_c)
        expected_params_ref += (
            STATIC_MAP_CHANNELS * 32 * 9 + 64
            + 32 * 32 * 9 + 64
            + 32 * 32 * 9 + 64
            + 32 * 9 + 32 * bp_c + 2 * bp_c
            + 28 * bp_c * 32 + 64 + 32 * int(cpu_agent.d_model)
        )
    if bool(getattr(cpu_agent, "use_match_brief", False)):
        expected_params_ref += MATCH_BRIEF_DIM * 32 + 64 + 32 * int(cpu_agent.d_model)
    if bool(getattr(cpu_agent, "use_dynamic_map_planner", False)):
        expected_params_ref += team_map_planner_param_count(d_model=int(cpu_agent.d_model))
    if bool(getattr(cpu_agent, "nav_split_tile_flags", False)):
        expected_params_ref += NAV_SPLIT_TILE_FLAGS_DIM * 32
    if bool(getattr(cpu_agent, "use_structured_rays", False)):
        r_cnt = int(cpu_agent.num_rays)
        rf_dim = int(cpu_agent.ray_feat_dim)
        expected_params_ref += (33 * 8 + 8 + r_cnt * 8 * 48 + 48) - (r_cnt * rf_dim * 48 + 48)
    if getattr(cpu_agent, "strip_jepa_dyn", False):
        expected_params_ref -= 81_568
    if getattr(cpu_agent, "strip_belief_ghost", False):
        expected_params_ref -= 15_561
    expected_params_ref += _multimodal_stem_param_count(cpu_agent)
    has_slam = bool(getattr(cpu_agent, "use_slam_obs", False))
    has_smem = bool(getattr(cpu_agent, "use_spatial_mem", False))
    if getattr(cpu_agent, "use_spatial_wm", False) and not getattr(cpu_agent, "strip_jepa_dyn", False):
        expected_params_ref += spatial_wm_param_count(
            d_model=cpu_agent.d_model,
            phys_dim=cpu_agent.phys_dim,
            opp_dim=cpu_agent.opp_dim,
            grid_size=getattr(cpu_agent, "spatial_wm_grid", 16),
            use_slam_obs=has_slam,
            use_spatial_mem=has_smem,
            use_swm_sighting_mem=bool(getattr(cpu_agent, "use_swm_sighting_mem", False)),
            swm_sighting_use_static=bool(
                getattr(cpu_agent, "swm_sighting_use_static", SWM_SIGHTING_DEFAULT_USE_STATIC)
            ),
            swm_sighting_channels=int(
                getattr(cpu_agent, "swm_sighting_channels", SWM_SIGHTING_DEFAULT_CHANNELS)
            ),
        )
    # Independent closed-form parameter budgets for Phase 4 macro modules (d_model=128)
    has_mm = bool(getattr(cpu_agent, "use_macro_mingru", False))
    has_mgr = bool(getattr(cpu_agent, "use_macro_manager", False))
    has_mrad = bool(getattr(cpu_agent, "use_macro_radio", False))
    if has_mm:
        # BoundedMacroMinGRUCell(128, 32): proj (128*64+64=8256) + norm (64) + actor_trunk (+32*128=4096)
        expected_params_ref += 12_416
    if has_mgr:
        # MacroManager(in_dim, 64, 8, 16): policy_net (64*in_dim+1104) + option_embed (256) + actor_trunk (2048)
        mgr_in = 128 + (32 if has_mm else 0) + (16 if has_mrad else 0)
        expected_params_ref += 64 * mgr_in + 3_408
        if bool(getattr(cpu_agent, "use_macro_option_film", False)):
            expected_params_ref += 16 * 2 * int(cpu_agent.d_model)
        if bool(getattr(cpu_agent, "use_macro_move_film", False)):
            expected_params_ref += 16 * 2 * int(cpu_agent.d_model)
    if has_mrad:
        # MacroVQRadio(in_dim, 16, 16, 16): tx (64*in_dim+1104) + cb (256) + rx (3152) + actor_trunk (2048)
        mrad_in = 128 + (32 if has_mm else 0)
        expected_params_ref += 64 * mrad_in + 6_560
    # Phase R4 deployed modules
    if has_slam:
        expected_params_ref += slam_actor_encoder_param_count(d_model=cpu_agent.d_model)
    if has_smem:
        expected_params_ref += spatial_grid_memory_param_count(
            d_model=cpu_agent.d_model,
            local_ring=bool(getattr(cpu_agent, "spatial_mem_local_ring", False)),
        )
    # Multi-Horizon Anticipation Pyramid (Slices 2-3)
    has_hp = bool(getattr(cpu_agent, "use_horizon_pyramid", False))
    has_cf = bool(getattr(cpu_agent, "use_macro_counterfactual", False))
    if has_hp or has_cf:
        dm_ref = int(cpu_agent.d_model)
        opp_ref = int(getattr(cpu_agent, "opp_dim", 24))
        team_ref = int(getattr(cpu_agent, "team_dim", 24))
        macro_ref = int(getattr(cpu_agent, "macro_dim", 32))
        pyr_d_ref = int(getattr(cpu_agent, "pyramid_dim", PYRAMID_LATENT_DIM))
        pyr_g_ref = int(getattr(cpu_agent, "pyramid_grid_size", PYRAMID_GRID_SIZE))
        cf_d_ref = int(getattr(cpu_agent, "cf_planner_dim", CF_LATENT_DIM))
        cf_qb_ref = int(getattr(cpu_agent, "cf_q_bins", CF_Q_BINS))
        base_ctx = dm_ref + opp_ref + team_ref + (macro_ref if has_mm else 0)
        if has_hp:
            expected_params_ref += horizon_pyramid_bottleneck_param_count(
                base_ctx,
                d_model=dm_ref,
                pyramid_dim=pyr_d_ref,
            )
            if getattr(cpu_agent, "horizon_pyramid_decoders", None) is not None:
                expected_params_ref += horizon_pyramid_decoders_param_count(
                    pyramid_dim=pyr_d_ref,
                    grid_size=pyr_g_ref,
                )
        if has_cf:
            cf_in_ref = base_ctx + (pyr_d_ref if has_hp else 0)
            expected_params_ref += macro_cf_planner_param_count(
                cf_in_ref,
                planner_dim=cf_d_ref,
                num_options=MACRO_NUM_OPTIONS,
                q_bins=cf_qb_ref,
                use_to_macro=has_mgr,
            )
            if getattr(cpu_agent, "macro_cf_decoders", None) is not None:
                expected_params_ref += macro_cf_decoders_param_count(planner_dim=cf_d_ref)
    expected_params_ref += _world_core_param_delta(cpu_agent)
    return expected_params_ref


def _nano_sensor_env(cpu_agent: TactiSwarmAgent) -> TactiSwarmVecEnv | None:
    """A one-env CPU sim whose C99 rasterizer / binaural generator ``nano_audit`` times, or ``None``.

    The env renders frames on the agent's pixel stagger (``visual_refresh_stride``), as a rollout
    env opted into it does.
    """
    use_aud = bool(getattr(cpu_agent, "use_audio_stem", False))
    use_vis = getattr(cpu_agent, "pixel_stem", None) is not None
    if not (use_aud or use_vis):
        return None
    env = TactiSwarmVecEnv(
        n_envs=1,
        include_audio_obs=use_aud,
        include_vis_obs=use_vis,
        vis_refresh_stride=max(1, int(getattr(cpu_agent, "visual_refresh_stride", 1))) if use_vis else 1,
    )
    env.reset(seeds=[0])
    return env


def nano_audit(
    agent: TactiSwarmAgent,
    *,
    return_beliefs: bool = False,
    return_log_prob: bool = False,
    n_warmup: int = 40,
    n_iters: int = 200,
) -> dict[str, Any]:
    """Parameter count + CPU B=5 median latency (1 thread, GC-disabled, true deployed path by default).

    A CT-4 agent's audio / pixel stems run inside the timed ``act`` on synthetic sensor tensors, so
    ``cpu_b5_*`` covers them. The C99 rasterizer and binaural generator that produce those tensors
    in deployment are timed separately (``cpu_b5_sensor_*``) and summed per tick into ``cpu_b5_e2e_*``.
    With ``visual_refresh_stride > 1`` the rasterizer draws only the crops due on that tick, the
    ``TactiSwarmVecEnv.vis_due_mask`` that ``step`` passes, for both teams of the 5v5 sim
    (``sensor_vis_crops_per_tick``: 2 at stride 5, 10 unstaggered); audio covers all 10 agents.
    ``e2e_p99_ok`` is the CT-4 "< 5.0 ms p99 including rasterizer + audio" gate. ``passes_budget``
    keeps its historical meaning (params + ``act`` median) and does not include that gate.
    """
    cpu_agent = _to_cpu_eval_copy(agent)
    n_warm = max(0, int(n_warmup))
    n_it = max(1, int(n_iters))
    prev = torch.get_num_threads()
    gc_was_enabled = gc.isenabled()
    sensor_env: TactiSwarmVecEnv | None = None
    torch.set_num_threads(1)
    gc.disable()
    try:
        g = torch.Generator().manual_seed(0)
        so = torch.rand(5, cpu_agent.self_obs_dim, generator=g)
        so[:, 8] = 1.0  # all 5 agents alive for realistic worst-case deployed latency
        ro = torch.rand(5, NUM_RAYS, RAY_FEAT_DIM, generator=g)
        tk = torch.rand(5, MAX_TOKENS, int(getattr(cpu_agent, "token_dim", TOKEN_DIM)), generator=g)
        tm = torch.ones(5, MAX_TOKENS, dtype=torch.uint8)
        rc = torch.rand(5, cpu_agent.rule_card_dim, generator=g)
        aux = _make_nano_bench_aux_inputs(cpu_agent, g)
        nav = aux["nav"]
        st = aux["state"]
        radio_prev_emb = aux["radio_prev_emb"]
        radio_mask = aux["radio_mask"]
        mr_prev_emb = aux["mr_prev_emb"]
        mr_prev_code = aux["mr_prev_code"]
        mr_mask = aux["mr_mask"]
        vf = aux["vf"]
        slam_obs = aux["slam_obs"]
        audio_obs = aux["audio_obs"]
        vis_obs = aux["vis_obs"]
        static_blueprint = aux["static_blueprint"]
        match_brief_base = aux["match_brief_base"]
        vis_stride = max(1, int(getattr(cpu_agent, "visual_refresh_stride", 1)))
        sensor_env = _nano_sensor_env(cpu_agent)

        times: list[float] = []
        sensor_times: list[float] = []
        e2e_times: list[float] = []
        vis_crops: list[int] = []
        tick_buf = np.zeros((1,), dtype=np.int64)
        with torch.inference_mode():
            for i in range(n_warm + n_it):
                ts0 = time.perf_counter()
                if sensor_env is not None:
                    # C99 sensor generation for one sim tick, as ``TactiSwarmVecEnv.step`` runs it:
                    # every agent's envelopes, and the frames due on the pixel stagger at tick ``i``
                    # (``act``'s own ``vis_tick`` here), or all frames when the stride is 1.
                    tick_buf[0] = i
                    vis_mask = sensor_env.vis_due_mask(tick_buf) if vis_obs is not None else None
                    sensor_env.compute_multimodal_obs(
                        need_vis=vis_obs is not None,
                        need_audio=audio_obs is not None,
                        vis_agent_mask=vis_mask,
                    )
                t0 = time.perf_counter()
                out = cpu_agent.act(
                    so, ro, tk, tm, rc,
                    state=st, deterministic=True, return_beliefs=bool(return_beliefs),
                    voice_film=vf,
                    radio_prev_emb=radio_prev_emb, radio_mask=radio_mask,
                    nav_obs=nav,
                    macro_radio_prev_emb=mr_prev_emb,
                    macro_radio_prev_code=mr_prev_code,
                    macro_radio_mask=mr_mask,
                    team_size=5,
                    skip_macro_radio_tx=(i % 20 != 0),
                    return_log_prob=bool(return_log_prob),
                    slam_obs=slam_obs,
                    audio_obs=audio_obs,
                    vis_obs=vis_obs,
                    static_blueprint=static_blueprint,
                    match_brief_base=match_brief_base,
                )
                t1 = time.perf_counter()
                st = out["state"]
                if cpu_agent.use_vq_radio and "radio_z_q" in out:
                    radio_prev_emb = out["radio_z_q"].unsqueeze(0)
                if getattr(cpu_agent, "use_macro_radio", False) and "macro_radio_z_q" in out and (i % 20 == 0):
                    mr_prev_emb = out["macro_radio_z_q"].unsqueeze(0)
                    mr_prev_code = out["macro_radio_code_ids"].unsqueeze(0)
                if i >= n_warm:
                    dt_ms = (t1 - t0) * 1000.0
                    times.append(dt_ms)
                    if sensor_env is not None:
                        sensor_times.append((t0 - ts0) * 1000.0)
                        e2e_times.append((t1 - ts0) * 1000.0)
                        if vis_obs is not None:
                            n_ag = sensor_env.n_agents
                            vis_crops.append(n_ag if vis_mask is None else int(vis_mask[0, :n_ag].sum()))
        n_params = int(cpu_agent.count_parameters())
        p10_ms = float(np.percentile(times, 10))
        p25_ms = float(np.percentile(times, 25))
        median_ms = float(np.median(times))
        p75_ms = float(np.percentile(times, 75))
        p90_ms = float(np.percentile(times, 90))
        p99_ms = float(np.percentile(times, 99))
        iqr_ms = float(p75_ms - p25_ms)
        params_ok = bool(n_params <= 850_000)
        latency_ok = bool(median_ms < 5.0)
        p99_ok = bool(p99_ms < 5.0)
        n_aim = int(getattr(cpu_agent, "num_aim_deltas", NUM_AIM_DELTAS))
        n_stance = int(getattr(cpu_agent, "num_stance_acts", NUM_STANCE_ACTS))
        has_slam = bool(getattr(cpu_agent, "use_slam_obs", False))
        has_smem = bool(getattr(cpu_agent, "use_spatial_mem", False))
        has_mm = bool(getattr(cpu_agent, "use_macro_mingru", False))
        has_mgr = bool(getattr(cpu_agent, "use_macro_manager", False))
        has_mrad = bool(getattr(cpu_agent, "use_macro_radio", False))
        has_hp = bool(getattr(cpu_agent, "use_horizon_pyramid", False))
        has_cf = bool(getattr(cpu_agent, "use_macro_counterfactual", False))
        expected_params_ref = nano_expected_params_ref(cpu_agent)
        audit_out: dict[str, Any] = {
            "params": n_params,
            "expected_params_ref": expected_params_ref,
            "use_world_core": bool(getattr(cpu_agent, "use_world_core", False)),
            "num_aim_deltas": n_aim,
            "num_stance_acts": n_stance,
            "use_vq_radio": bool(cpu_agent.use_vq_radio),
            "use_voice_film": bool(cpu_agent.use_voice_film),
            "ego_move_frame": bool(getattr(cpu_agent, "ego_move_frame", False)),
            "use_local_geo_skip": bool(getattr(cpu_agent, "use_local_geo_skip", False)),
            "use_dir_move_head": bool(getattr(cpu_agent, "use_dir_move_head", False)),
            "use_proprio_slip": bool(getattr(cpu_agent, "use_proprio_slip", False)),
            "use_revisit_mem": bool(getattr(cpu_agent, "use_revisit_mem", False)),
            "revisit_local_ring": bool(getattr(cpu_agent, "revisit_local_ring", False)),
            "spatial_mem_local_ring": bool(getattr(cpu_agent, "spatial_mem_local_ring", False)),
            "use_armed_ego_compass": bool(getattr(cpu_agent, "use_armed_ego_compass", False)),
            "use_armed_site_canon": bool(getattr(cpu_agent, "use_armed_site_canon", False)),
            "use_armed_site_mask": bool(getattr(cpu_agent, "use_armed_site_mask", False)),
            "use_grid_prop": bool(getattr(cpu_agent, "use_grid_prop", False)),
            "nav_split_tile_flags": bool(getattr(cpu_agent, "nav_split_tile_flags", False)),
            "use_static_map_obs": bool(getattr(cpu_agent, "use_static_map_obs", False)),
            "static_map_pool_mode": str(getattr(cpu_agent, "static_map_pool_mode", "adaptive")),
            "use_match_brief": bool(getattr(cpu_agent, "use_match_brief", False)),
            "use_dynamic_map_planner": bool(getattr(cpu_agent, "use_dynamic_map_planner", False)),
            "use_unit_bearing_enc": bool(getattr(cpu_agent, "use_unit_bearing_enc", False)),
            "armed_relative_nav": bool(getattr(cpu_agent, "armed_relative_nav", False)),
            "use_structured_rays": bool(getattr(cpu_agent, "use_structured_rays", False)),
            "use_slam_obs": has_slam,
            "use_spatial_mem": has_smem,
            "use_macro_mingru": has_mm,
            "use_macro_manager": has_mgr,
            "use_macro_radio": has_mrad,
            "use_horizon_pyramid": has_hp,
            "strip_pyramid_decoders": bool(getattr(cpu_agent, "strip_pyramid_decoders", False)),
            "pyramid_dim": int(getattr(cpu_agent, "pyramid_dim", PYRAMID_LATENT_DIM)),
            "pyramid_grid_size": int(getattr(cpu_agent, "pyramid_grid_size", PYRAMID_GRID_SIZE)),
            "use_macro_counterfactual": has_cf,
            "strip_cf_decoders": bool(getattr(cpu_agent, "strip_cf_decoders", False)),
            "cf_planner_dim": int(getattr(cpu_agent, "cf_planner_dim", CF_LATENT_DIM)),
            "cf_q_bins": int(getattr(cpu_agent, "cf_q_bins", CF_Q_BINS)),
            "cf_q_vmin": float(getattr(cpu_agent, "cf_q_vmin", CF_Q_VMIN)),
            "cf_q_vmax": float(getattr(cpu_agent, "cf_q_vmax", CF_Q_VMAX)),
            "voice_film_active_bench": bool(vf is not None),
            # CT-4 stems timed inside ``act`` (synthetic sensor tensors), and the pixel stagger.
            "audio_stem_timed": bool(audio_obs is not None),
            "pixel_stem_timed": bool(vis_obs is not None),
            "visual_refresh_stride": int(vis_stride),
            "return_beliefs": bool(return_beliefs),
            "return_log_prob": bool(return_log_prob),
            "n_iters": int(n_it),
            "cpu_b5_p10_ms": p10_ms,
            "cpu_b5_median_ms": median_ms,
            "cpu_b5_iqr_ms": iqr_ms,
            "cpu_b5_p90_ms": p90_ms,
            "cpu_b5_p99_ms": p99_ms,
            "params_ok": params_ok,
            "latency_ok": latency_ok,
            "p99_ok": p99_ok,
            "passes_budget": bool(params_ok and latency_ok),
        }
        # C99 sensor generation (rasterizer + binaural envelopes) on a 1-env CPU sim, timed in the same
        # loop just before each ``act``; ``cpu_b5_e2e_*`` is sensor + act per tick (the CT-4 gate).
        # The sim's OpenMP pool is not pinned by ``torch.set_num_threads(1)``; with one env it runs
        # one work item. ``None`` for an agent without an audio or pixel stem.
        audit_out["sensor_timed"] = bool(sensor_env is not None)
        audit_out["sensor_vis_crops_per_tick"] = float(np.mean(vis_crops)) if vis_crops else None
        audit_out["cpu_b5_sensor_median_ms"] = float(np.median(sensor_times)) if sensor_times else None
        audit_out["cpu_b5_sensor_p99_ms"] = float(np.percentile(sensor_times, 99)) if sensor_times else None
        e2e_p99 = float(np.percentile(e2e_times, 99)) if e2e_times else None
        audit_out["cpu_b5_e2e_median_ms"] = float(np.median(e2e_times)) if e2e_times else None
        audit_out["cpu_b5_e2e_p99_ms"] = e2e_p99
        audit_out["e2e_p99_ok"] = bool(e2e_p99 < 5.0) if e2e_p99 is not None else None
        return audit_out
    finally:
        if sensor_env is not None:
            sensor_env.close()
        torch.set_num_threads(prev)
        if gc_was_enabled:
            gc.enable()


def paired_nano_ab_bench(
    agent_a: TactiSwarmAgent,
    agent_b: TactiSwarmAgent | None = None,
    *,
    return_beliefs_a: bool = False,
    return_beliefs_b: bool = False,
    n_warmup: int = 40,
    n_pairs: int = 250,
    block_k: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired interleaved AB/BA CPU B=5 latency benchmark with deterministic bootstrap 95% CI.

    Times ``act`` only: CT-4 audio / pixel stems run on synthetic sensor tensors, while the C99
    sensor generation that ``nano_audit`` reports as ``cpu_b5_sensor_*`` is left out of both arms.
    """
    cpu_a = _to_cpu_eval_copy(agent_a)
    cpu_b = cpu_a if agent_b is None else _to_cpu_eval_copy(agent_b)
    n_warm = max(0, int(n_warmup))
    n_pr = max(1, int(n_pairs))
    blk = max(1, int(block_k))

    prev = torch.get_num_threads()
    gc_was_enabled = gc.isenabled()
    torch.set_num_threads(1)
    gc.disable()
    try:
        g = torch.Generator().manual_seed(int(seed))
        so_dim = max(cpu_a.self_obs_dim, cpu_b.self_obs_dim)
        rc_dim = max(cpu_a.rule_card_dim, cpu_b.rule_card_dim)
        tok_dim = max(int(getattr(cpu_a, "token_dim", TOKEN_DIM)), int(getattr(cpu_b, "token_dim", TOKEN_DIM)))
        so_full = torch.rand(5, so_dim, generator=g)
        so_full[:, 8] = 1.0
        ro = torch.rand(5, NUM_RAYS, RAY_FEAT_DIM, generator=g)
        tk_full = torch.rand(5, MAX_TOKENS, tok_dim, generator=g)
        tm = torch.ones(5, MAX_TOKENS, dtype=torch.uint8)
        rc_full = torch.rand(5, rc_dim, generator=g)

        so_a = so_full[:, : cpu_a.self_obs_dim]
        so_b = so_full[:, : cpu_b.self_obs_dim]
        tk_a = tk_full[..., : int(getattr(cpu_a, "token_dim", TOKEN_DIM))]
        tk_b = tk_full[..., : int(getattr(cpu_b, "token_dim", TOKEN_DIM))]
        rc_a = rc_full[:, : cpu_a.rule_card_dim]
        rc_b = rc_full[:, : cpu_b.rule_card_dim]

        aux_a = _make_nano_bench_aux_inputs(cpu_a, g)
        aux_b = _make_nano_bench_aux_inputs(cpu_b, g)

        def _run_block(
            ag: TactiSwarmAgent,
            so_in: torch.Tensor,
            tk_in: torch.Tensor,
            rc_in: torch.Tensor,
            aux: dict[str, Any],
            ret_beliefs: bool,
            step_base: int,
        ) -> float:
            st = aux["state"]
            r_emb = aux["radio_prev_emb"]
            r_mask = aux["radio_mask"]
            mr_emb = aux["mr_prev_emb"]
            mr_code = aux["mr_prev_code"]
            mr_mask = aux["mr_mask"]
            nav = aux["nav"]
            vf = aux["vf"]
            slam_obs = aux["slam_obs"]
            audio_obs = aux["audio_obs"]
            vis_obs = aux["vis_obs"]
            static_blueprint = aux["static_blueprint"]
            match_brief_base = aux["match_brief_base"]
            use_vq = bool(getattr(ag, "use_vq_radio", False))
            use_mr = bool(getattr(ag, "use_macro_radio", False))
            t0 = time.perf_counter()
            for k in range(blk):
                step_i = step_base + k
                out = ag.act(
                    so_in, ro, tk_in, tm, rc_in,
                    state=st, deterministic=True, return_beliefs=bool(ret_beliefs),
                    voice_film=vf,
                    radio_prev_emb=r_emb, radio_mask=r_mask,
                    nav_obs=nav,
                    macro_radio_prev_emb=mr_emb,
                    macro_radio_prev_code=mr_code,
                    macro_radio_mask=mr_mask,
                    team_size=5,
                    skip_macro_radio_tx=(step_i % 20 != 0),
                    return_log_prob=False,
                    slam_obs=slam_obs,
                    audio_obs=audio_obs,
                    vis_obs=vis_obs,
                    static_blueprint=static_blueprint,
                    match_brief_base=match_brief_base,
                )
                st = out["state"]
                if use_vq and "radio_z_q" in out:
                    r_emb = out["radio_z_q"].unsqueeze(0)
                if use_mr and "macro_radio_z_q" in out and (step_i % 20 == 0):
                    mr_emb = out["macro_radio_z_q"].unsqueeze(0)
                    mr_code = out["macro_radio_code_ids"].unsqueeze(0)
            t1 = time.perf_counter()
            aux["state"] = st
            aux["radio_prev_emb"] = r_emb
            aux["mr_prev_emb"] = mr_emb
            aux["mr_prev_code"] = mr_code
            return ((t1 - t0) * 1000.0) / float(blk)

        times_a = np.empty(n_pr, dtype=np.float64)
        times_b = np.empty(n_pr, dtype=np.float64)

        with torch.inference_mode():
            for w in range(n_warm):
                sb = w * blk
                if (w % 2) == 0:
                    _run_block(cpu_a, so_a, tk_a, rc_a, aux_a, return_beliefs_a, sb)
                    _run_block(cpu_b, so_b, tk_b, rc_b, aux_b, return_beliefs_b, sb)
                else:
                    _run_block(cpu_b, so_b, tk_b, rc_b, aux_b, return_beliefs_b, sb)
                    _run_block(cpu_a, so_a, tk_a, rc_a, aux_a, return_beliefs_a, sb)
            for p in range(n_pr):
                sb = (n_warm + p) * blk
                if (p % 2) == 0:
                    times_a[p] = _run_block(cpu_a, so_a, tk_a, rc_a, aux_a, return_beliefs_a, sb)
                    times_b[p] = _run_block(cpu_b, so_b, tk_b, rc_b, aux_b, return_beliefs_b, sb)
                else:
                    times_b[p] = _run_block(cpu_b, so_b, tk_b, rc_b, aux_b, return_beliefs_b, sb)
                    times_a[p] = _run_block(cpu_a, so_a, tk_a, rc_a, aux_a, return_beliefs_a, sb)

        deltas = times_b - times_a
        rng_bs = np.random.default_rng(int(seed) + 12345)
        boot_idx = rng_bs.integers(0, n_pr, size=(2000, n_pr))
        boot_meds = np.median(deltas[boot_idx], axis=1)
        ci_lo = float(np.percentile(boot_meds, 2.5))
        ci_hi = float(np.percentile(boot_meds, 97.5))
        return {
            "median_a_ms": float(np.median(times_a)),
            "median_b_ms": float(np.median(times_b)),
            "p10_a_ms": float(np.percentile(times_a, 10)),
            "p10_b_ms": float(np.percentile(times_b, 10)),
            "paired_median_delta_ms": float(np.median(deltas)),
            "paired_delta_ci95_ms": [ci_lo, ci_hi],
            "ci95_width_us": float((ci_hi - ci_lo) * 1000.0),
            "paired_delta_iqr_ms": float(np.percentile(deltas, 75) - np.percentile(deltas, 25)),
            "n_pairs": int(n_pr),
            "block_k": int(blk),
            "return_beliefs_a": bool(return_beliefs_a),
            "return_beliefs_b": bool(return_beliefs_b),
        }
    finally:
        torch.set_num_threads(prev)
        if gc_was_enabled:
            gc.enable()


_VALID_COMMS_ABLATION_MODES = frozenset(
    {
        "baseline",
        "no_k2_contacts",
        "no_k3_status",
        "no_k6_site_know",
        "no_rx_calls",
        "shuffle_call_kind",
    }
)


def _shuffle_call_kind_slice(
    tk_team: np.ndarray,
    tm_team: np.ndarray,
    alive_mask: np.ndarray | None = None,
) -> None:
    """Permute all call-kind-correlated fields (``f12..f15``, ``t[16..22]``) on received voice calls.

    When >=2 distinct call kinds appear in live episodes of the slice, each ``(env_i, orig_kind)``
    group swaps its full ``t[12:23]`` metadata tuple with a donor call of a strictly different kind,
    keeping metadata internally consistent and teammates in the same env aligned while breaking both
    anchor-to-kind and metadata-to-kind shortcuts. When only one kind is present, remaps ``f12``
    via the fixed-point-free 19-cycle ``((k + 6) % 19) + 1`` and zeroes ``t[13:23]``.
    """
    is_call = (
        (tm_team > 0)
        & (tk_team[..., 5] > 0.5)
        & (tk_team[..., 11] > 0.25)
        & (tk_team[..., 11] < 0.75)
    )
    if alive_mask is not None:
        is_call &= np.asarray(alive_mask, dtype=bool)[:, None, None]
    if not np.any(is_call):
        return
    env_idx, ag_idx, tok_idx = np.nonzero(is_call)
    orig_meta = tk_team[env_idx, ag_idx, tok_idx, 12:23].copy()
    kinds = np.clip(np.rint(orig_meta[:, 0] * 19.0).astype(np.int32), 1, 19)
    unique_kinds = sorted({int(kv) for kv in kinds.tolist()})
    if len(unique_kinds) < 2:
        shuffled = ((kinds + 6) % 19) + 1
        tk_team[env_idx, ag_idx, tok_idx, 12] = shuffled.astype(np.float32) / 19.0
        tk_team[env_idx, ag_idx, tok_idx, 13:23] = 0.0
        return
    by_kind: dict[int, list[int]] = {kv: [] for kv in unique_kinds}
    for pos, kv in enumerate(kinds.tolist()):
        by_kind[int(kv)].append(pos)
    donor_map: dict[tuple[int, int], int] = {}
    for pos in range(env_idx.size):
        ei = int(env_idx[pos])
        kv = int(kinds[pos])
        key = (ei, kv)
        donor_pos = donor_map.get(key)
        if donor_pos is None:
            others = [ok for ok in unique_kinds if ok != kv]
            dk = others[(ei * 7 + kv * 3) % len(others)]
            cand = by_kind[dk]
            donor_pos = cand[(ei * 5 + kv) % len(cand)]
            donor_map[key] = donor_pos
        tk_team[env_idx[pos], ag_idx[pos], tok_idx[pos], 12:23] = orig_meta[donor_pos]


def _apply_comms_ablation_inplace(
    so: np.ndarray,
    tk: np.ndarray,
    tm: np.ndarray,
    nav: np.ndarray | None,
    team: int,
    team_size: int,
    mode: str,
    *,
    alive_mask: np.ndarray | None = None,
) -> None:
    """Apply an RFC §6.10 listening-mask ablation in-place to ``team``'s slice."""
    if mode not in _VALID_COMMS_ABLATION_MODES:
        raise ValueError(
            f"Unknown comms ablation mode: {mode!r}; valid: {sorted(_VALID_COMMS_ABLATION_MODES)}"
        )
    if mode == "baseline":
        return
    lo = 0 if team == 0 else team_size
    hi = lo + team_size
    if mode == "no_k2_contacts":
        # Mask out teammate-shared ENEMY_MEM tokens (slot 2, f13 > 0.5 per sim/core_obs.inc:194-199;
        # f16 is enemy speed, not shared source).
        is_k2 = (tm[:, lo:hi] > 0) & (tk[:, lo:hi, :, 2] > 0.5) & (tk[:, lo:hi, :, 13] > 0.5)
        tk[:, lo:hi][is_k2] = 0.0
        tm[:, lo:hi][is_k2] = 0
    elif mode == "no_k3_status":
        # Zero out K3 ally status extras f16..f23 on ALLY tokens (slot 0); relative heading f14/f24 stay intact.
        is_ally = (tm[:, lo:hi] > 0) & (tk[:, lo:hi, :, 0] > 0.5)
        sub = tk[:, lo:hi]
        sub[..., 16:24] = np.where(is_ally[..., None], 0.0, sub[..., 16:24])
    elif mode == "no_k6_site_know":
        # Zero out K6 site-knowledge nav slots 28..31, self_obs[68], and defender K6-gated
        # plant progress / armed flags self_obs[19, 22, 23, 24] (sim/core_obs.inc:162-170).
        if so.shape[-1] > 68:
            so[:, lo:hi, 68] = 0.0
        if team == 1 and so.shape[-1] > 24:
            so[:, lo:hi, [19, 22, 23, 24]] = 0.0
        if nav is not None and nav.shape[-1] >= 32:
            nav[:, lo:hi, 28:32] = 0.0
    elif mode == "no_rx_calls":
        # Mask out received voice call tokens (slot 5 with 0.25 < f11 < 0.75)
        is_call = (
            (tm[:, lo:hi] > 0)
            & (tk[:, lo:hi, :, 5] > 0.5)
            & (tk[:, lo:hi, :, 11] > 0.25)
            & (tk[:, lo:hi, :, 11] < 0.75)
        )
        tk[:, lo:hi][is_call] = 0.0
        tm[:, lo:hi][is_call] = 0
    elif mode == "shuffle_call_kind":
        _shuffle_call_kind_slice(tk[:, lo:hi], tm[:, lo:hi], alive_mask=alive_mask)


def _apply_comms_listening_ablation(obs: BatchObs, team: int, team_size: int, mode: str) -> BatchObs:
    """Apply an RFC §6.10 listening-mask ablation strictly to ``team``'s observation slice."""
    if mode == "baseline":
        return obs
    so = obs.self_obs.copy()
    tk = obs.tokens.copy()
    tm = obs.token_mask.copy()
    nav = obs.nav_obs.copy() if obs.nav_obs is not None else None
    _apply_comms_ablation_inplace(so, tk, tm, nav, team, team_size, mode)
    return BatchObs(
        self_obs=so,
        ray_obs=obs.ray_obs,
        tokens=tk,
        token_mask=tm,
        rule_card=obs.rule_card,
        global_state=obs.global_state,
        nav_obs=nav,
        audio_obs=obs.audio_obs,
        vis_obs=obs.vis_obs,
        slam_obs=obs.slam_obs,
        callout_mask=obs.callout_mask,
        env_dims=obs.env_dims,
    )


def _sample_paired_crn_from_logits(
    last_out: dict[str, Any],
    agent: TactiSwarmAgent,
    *,
    n_modes: int,
    k_ep: int,
    team_size: int,
    temperature: float,
    gen: torch.Generator,
    active_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, torch.Tensor]:
    """Re-sample factored actions with paired Gumbel-Max noise shared across ``n_modes``.

    Assumes full batch layout ``(2 seats, n_modes, k_ep, team_size)`` so exponential draws of shape
    ``(2, 1, k_ep, team_size, A)`` broadcast identically across every ablation mode per
    ``(seat, episode, agent, tick)``. When ``active_idx`` compacts finished envs, slices the
    pre-expanded noise by ``active_idx`` so surviving episodes still share exact paired draws.
    """
    inv_t = 1.0 / max(float(temperature), 1e-3)
    m_raw = last_out["move_logits"].float()
    a_raw = last_out["aim_logits"].float()
    s_raw = last_out["stance_logits"].float()
    c_raw = last_out.get("callout_logits")
    dev = m_raw.device
    active_idx_t = (
        torch.from_numpy(active_idx).to(device=dev, dtype=torch.long)
        if active_idx is not None
        else None
    )
    n_rows = int(active_idx.size) if active_idx is not None else (2 * n_modes * k_ep)

    def _gumbel_argmax(logits_f: torch.Tensor, *, masked: bool) -> torch.Tensor:
        width = int(logits_f.shape[-1])
        q = torch.empty((2, 1, k_ep, team_size, width), device=dev, dtype=torch.float32).exponential_(
            generator=gen
        )
        if active_idx_t is not None:
            q_exp = (
                q.expand(2, n_modes, k_ep, team_size, width)
                .reshape(2 * n_modes * k_ep, team_size, width)[active_idx_t]
                .reshape(-1, width)
            )
        else:
            q_exp = q.expand(2, n_modes, k_ep, team_size, width).reshape(-1, width)
        scaled = (
            torch.where(logits_f <= -5000.0, torch.full_like(logits_f, float("-inf")), logits_f * inv_t)
            if masked
            else logits_f * inv_t
        )
        return (scaled - q_exp.clamp_min(1e-30).log()).argmax(dim=-1)

    move = _gumbel_argmax(m_raw, masked=True)
    aim = _gumbel_argmax(a_raw, masked=False)
    stance = _gumbel_argmax(s_raw, masked=True)
    callout = _gumbel_argmax(c_raw.float(), masked=True) if c_raw is not None else None

    prev_act = encode_factored_action(
        move, aim, stance, dtype=torch.float32, num_aim_deltas=int(agent.num_aim_deltas)
    )
    sim_move = (
        torch.where(move > 0, move | MOVE_EGO_FLAG, move)
        if bool(getattr(agent, "ego_move_frame", False))
        else move
    )
    if callout is not None:
        packed = torch.stack([sim_move, aim, stance, callout], dim=-1).to(torch.uint8)
        packed_np = packed.reshape(n_rows, team_size, 4).cpu().numpy()
        return packed_np[..., 0], packed_np[..., 1], packed_np[..., 2], packed_np[..., 3], prev_act
    packed = torch.stack([sim_move, aim, stance], dim=-1).to(torch.uint8)
    packed_np = packed.reshape(n_rows, team_size, 3).cpu().numpy()
    return packed_np[..., 0], packed_np[..., 1], packed_np[..., 2], None, prev_act


def eval_team_comms_study(
    agent: TactiSwarmAgent,
    device: torch.device,
    seed: int,
    n_episodes: int = 32,
    *,
    bot_name: str = "tactical",
    map_pool: str = "classic",
    map_id: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    temperature: float = 1.0,
    max_ticks: int | None = None,
    max_batch_envs: int = 512,
    ablation_modes: tuple[str, ...] = (
        "baseline",
        "no_k2_contacts",
        "no_k3_status",
        "no_k6_site_know",
        "no_rx_calls",
        "shuffle_call_kind",
    ),
) -> dict[str, Any]:
    """RFC Team Communication v7 §6.10 study: voice-net telemetry + paired listening-mask ablations.

    Batches ``(seat, mode, episode)`` into one ``TactiSwarmVecEnv`` per chunk (up to
    ``max_batch_envs`` envs) with a single learner forward pass per tick and paired CRN sampling.
    """
    eff_flags_or = (int(rule_flags_or) | int(RULE_TEAM_COMMS)) & ~int(rule_flags_clear)
    n_ep = max(2, int(n_episodes))
    m_cap = max(2, int(max_batch_envs))
    run_modes = tuple(dict.fromkeys(("baseline", *ablation_modes)))
    unknown_modes = [m for m in run_modes if m not in _VALID_COMMS_ABLATION_MODES]
    if unknown_modes:
        raise ValueError(
            f"Unknown comms ablation mode(s): {unknown_modes}; valid: {sorted(_VALID_COMMS_ABLATION_MODES)}"
        )
    use_nav_learner = _needs_nav_obs(agent)
    use_slam = bool(getattr(agent, "use_slam_obs", False))
    use_aud, use_vis = _multimodal_obs_flags([agent])
    vis_stride = _shared_vis_refresh_stride([agent])
    use_amp = device.type == "cuda"
    pool_maps = MAP_POOLS.get(map_pool, (0,)) if map_id is None else (int(map_id),)
    max_ticks_i = int(max_ticks) if (max_ticks is not None and int(max_ticks) > 0) else 0
    base_specs = []
    for i in range(n_ep):
        mid = int(pool_maps[i % len(pool_maps)])
        sp = preset_mutator(0, map_seed=int(seed + i), map_id=mid)
        _apply_rule_flags(sp, eff_flags_or, rule_flags_clear)
        if max_ticks_i > 0 and max_ticks_i < int(sp.max_ticks):
            sp.max_ticks = max_ticks_i
        base_specs.append(sp)

    # When temperature > 0 and macro_manager is inactive, run agent deterministically and apply
    # paired Gumbel-Max noise shared across modes in one batched pass. If macro_manager is active
    # (which samples internally), fall back to one mode per batched (seat, ep) group with re-seeding.
    use_paired_gumbel = (float(temperature) > 0.0) and not bool(
        getattr(agent, "use_macro_manager", False)
    )
    if float(temperature) > 0.0 and bool(getattr(agent, "use_macro_manager", False)):
        mode_groups: list[tuple[str, ...]] = [(m,) for m in run_modes]
    else:
        max_modes_per_group = max(1, m_cap // 2)
        mode_groups = [
            run_modes[i : i + max_modes_per_group]
            for i in range(0, len(run_modes), max_modes_per_group)
        ]

    wins_by_mode: dict[str, np.ndarray] = {m: np.zeros((2, n_ep), dtype=np.float64) for m in run_modes}
    tot_ticks = 0
    agg = {
        "calls_requested": 0,
        "calls_delivered": 0,
        "calls_direct": 0,
        "calls_covered": 0,
        "calls_expired": 0,
        "calls_replaced": 0,
        "calls_mask_failed": 0,
        "collisions_lost": 0,
        "net_busy_ticks": 0,
        "voice_sound_drops": 0,
        "token_drops": 0,
        "k2_token_drops": 0,
        "flank_kills": 0,
        "total_kills": 0,
        "calls_during_duel": 0,
        "calls_in_clutch": 0,
    }
    kind_counts: dict[str, int] = {}
    req_total = 0
    req_followed = 0
    request_kinds = (12, 13, 14, 15, 17)

    ep_chunk_max = max(1, m_cap // (2 * max(len(g) for g in mode_groups)))
    pol = SquadPolicyWrapper(
        agent,
        device=device,
        deterministic=(float(temperature) <= 0.0 or use_paired_gumbel),
        use_amp=use_amp,
        temperature=temperature,
    )
    pol.capture_last_out = use_paired_gumbel

    for off in range(0, n_ep, ep_chunk_max):
        chunk_specs_base = base_specs[off : off + ep_chunk_max]
        k = len(chunk_specs_base)
        chunk_seed = int(seed) + 100_003 * int(off)
        for m_group in mode_groups:
            g_modes = len(m_group)
            n_tot = 2 * g_modes * k
            # Lay out buckets as (seat=0, mode=0..g-1), (seat=1, mode=0..g-1) so SquadPolicyWrapper
            # hits its sorted use_split fast path and Gumbel draws broadcast as (2, g_modes, k, ts, A).
            specs_all: list[Any] = []
            seeds_all = np.empty((n_tot,), dtype=np.uint64)
            learner_team_arr = np.empty((n_tot,), dtype=np.int64)
            bots_inst: list[tuple[Any, slice, int]] = []
            any_bot_nav = False
            for seat in (0, 1):
                opp_team = 1 - seat
                seat_seeds = np.array(
                    [seed + 10_000 * seat + off + j for j in range(k)], dtype=np.uint64
                )
                bot_seed = seed + 777 + seat * 100 + off
                for m_idx in range(g_modes):
                    b_idx = seat * g_modes + m_idx
                    sl = slice(b_idx * k, (b_idx + 1) * k)
                    specs_all.extend(chunk_specs_base)
                    seeds_all[sl] = seat_seeds
                    learner_team_arr[sl] = seat
                    opp_bot = make_bot(
                        bot_name,
                        seed=bot_seed,
                        vision_range=(
                            _spec_vision_range(specs_all[sl.start])
                            if sl.start < len(specs_all)
                            else float(DEFAULT_VISION_RANGE)
                        ),
                    )
                    if _bot_needs_nav_obs(opp_bot):
                        any_bot_nav = True
                    bots_inst.append((opp_bot, sl, opp_team))

            loop_ticks = round_loop_ticks(chunk_specs_base)
            has_ablation = any(m != "baseline" for m in m_group)
            base_m_idx = m_group.index("baseline") if "baseline" in m_group else None
            use_nav = bool(use_nav_learner or any_bot_nav)
            with TactiSwarmVecEnv(
                n_envs=n_tot,
                specs=specs_all,
                auto_reset=False,
                include_nav_obs=use_nav,
                include_audio_obs=use_aud,
                include_vis_obs=use_vis,
                include_slam_obs=use_slam,
                include_callout_mask=True,
                vis_refresh_stride=vis_stride,
            ) as env:
                obs = env.reset(seeds=seeds_all)
                ts = env.team_size
                n_act = 2 * ts
                pol.reset(n_envs=n_tot, team_size=ts)
                for opp_bot, _, _ in bots_inst:
                    opp_bot.reset(k, ts)
                _seed_everything(chunk_seed)
                gumbel_gen = (
                    torch.Generator(device=device).manual_seed(chunk_seed)
                    if use_paired_gumbel
                    else None
                )
                alive_env = np.ones((n_tot,), dtype=bool)
                move_all = np.zeros((n_tot, MAX_AGENTS), dtype=np.uint8)
                aim_all = np.full((n_tot, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
                act_all = np.zeros((n_tot, MAX_AGENTS), dtype=np.uint8)
                call_all = np.zeros((n_tot, MAX_AGENTS), dtype=np.uint8)
                active_reqs: dict[tuple[int, int], tuple[int, float, float, float]] = {}
                half = g_modes * k
                so_buf = np.empty_like(obs.self_obs) if has_ablation else None
                tk_buf = np.empty_like(obs.tokens) if has_ablation else None
                tm_buf = np.empty_like(obs.token_mask) if has_ablation else None
                nav_buf = (
                    np.empty_like(obs.nav_obs)
                    if (has_ablation and obs.nav_obs is not None)
                    else None
                )
                can_compact = (float(temperature) <= 0.0) or use_paired_gumbel
                km_caches_tc: dict[int, StaticBlueprintCache] = {}

                for step_i in range(loop_ticks):
                    n_live = int(alive_env.sum())
                    if n_live == 0:
                        break
                    active_idx = (
                        np.flatnonzero(alive_env)
                        if (can_compact and n_live < n_tot and n_live <= (n_tot * 45) // 100)
                        else None
                    )
                    if has_ablation and so_buf is not None and tk_buf is not None and tm_buf is not None:
                        # Copy only learner-team slots into reusable buffers (avoids ~30 ms/t full-batch malloc+memcpy).
                        np.copyto(so_buf[:half, :ts], obs.self_obs[:half, :ts])
                        np.copyto(so_buf[half:, ts:n_act], obs.self_obs[half:, ts:n_act])
                        np.copyto(tk_buf[:half, :ts], obs.tokens[:half, :ts])
                        np.copyto(tk_buf[half:, ts:n_act], obs.tokens[half:, ts:n_act])
                        np.copyto(tm_buf[:half, :ts], obs.token_mask[:half, :ts])
                        np.copyto(tm_buf[half:, ts:n_act], obs.token_mask[half:, ts:n_act])
                        if nav_buf is not None and obs.nav_obs is not None:
                            np.copyto(nav_buf[:half, :ts], obs.nav_obs[:half, :ts])
                            np.copyto(nav_buf[half:, ts:n_act], obs.nav_obs[half:, ts:n_act])
                        for seat in (0, 1):
                            for m_idx, mode in enumerate(m_group):
                                if mode == "baseline":
                                    continue
                                b_idx = seat * g_modes + m_idx
                                sl = slice(b_idx * k, (b_idx + 1) * k)
                                _apply_comms_ablation_inplace(
                                    so_buf[sl],
                                    tk_buf[sl],
                                    tm_buf[sl],
                                    nav_buf[sl] if nav_buf is not None else None,
                                    seat,
                                    ts,
                                    mode,
                                    alive_mask=alive_env[sl],
                                )
                        obs_l = BatchObs(
                            self_obs=so_buf,
                            ray_obs=obs.ray_obs,
                            tokens=tk_buf,
                            token_mask=tm_buf,
                            rule_card=obs.rule_card,
                            global_state=obs.global_state,
                            nav_obs=nav_buf,
                            audio_obs=obs.audio_obs,
                            vis_obs=obs.vis_obs,
                            slam_obs=obs.slam_obs,
                            callout_mask=obs.callout_mask,
                            env_dims=obs.env_dims,
                        )
                    else:
                        obs_l = obs

                    pending = pol.act_batch_async(
                        obs_l,
                        team=learner_team_arr,
                        team_size=ts,
                        env_indices=active_idx,
                        **_km_call_kwargs(
                            pol, env, km_caches_tc, team=learner_team_arr, team_size=ts, env_indices=active_idx
                        ),
                    )
                    call_all.fill(0)
                    for opp_bot, sl, opp_team in bots_inst:
                        if not np.any(alive_env[sl]):
                            continue
                        om, oa, os_ = opp_bot.act_batch(
                            _slice_batch_obs(obs, sl), team=opp_team, team_size=ts
                        )
                        o_lo = 0 if opp_team == 0 else ts
                        o_hi = o_lo + ts
                        move_all[sl, o_lo:o_hi] = om
                        aim_all[sl, o_lo:o_hi] = oa
                        act_all[sl, o_lo:o_hi] = os_
                        oc = getattr(opp_bot, "last_callouts", None)
                        if oc is not None:
                            call_all[sl, o_lo:o_hi] = oc

                    lm, la, ls = pol.finish_batch_async(pending)
                    lc = getattr(pol, "last_callouts", None)
                    if use_paired_gumbel and gumbel_gen is not None and pol.last_out is not None:
                        lm, la, ls, lc_s, prev_act = _sample_paired_crn_from_logits(
                            pol.last_out,
                            agent,
                            n_modes=g_modes,
                            k_ep=k,
                            team_size=ts,
                            temperature=temperature,
                            gen=gumbel_gen,
                            active_idx=active_idx,
                        )
                        if lc_s is not None:
                            lc = lc_s
                        if pol.state is not None:
                            if active_idx is not None:
                                env_idx_t = torch.from_numpy(active_idx).to(
                                    device=pol.state.prev_act.device, dtype=torch.long
                                )
                                stream_idx_t = (
                                    env_idx_t[:, None] * ts
                                    + torch.arange(ts, device=pol.state.prev_act.device, dtype=torch.long)[None, :]
                                ).reshape(-1)
                                pol.state.prev_act[stream_idx_t] = prev_act.to(pol.state.prev_act.dtype)
                            else:
                                pol.state = replace(
                                    pol.state, prev_act=prev_act.to(pol.state.prev_act.dtype)
                                )

                    if active_idx is not None:
                        act_blue = active_idx < half
                        if bool(act_blue.any()):
                            b_rows = active_idx[act_blue]
                            move_all[b_rows, :ts] = lm[act_blue]
                            aim_all[b_rows, :ts] = la[act_blue]
                            act_all[b_rows, :ts] = ls[act_blue]
                            if lc is not None:
                                call_all[b_rows, :ts] = lc[act_blue]
                        act_red = ~act_blue
                        if bool(act_red.any()):
                            r_rows = active_idx[act_red]
                            move_all[r_rows, ts:n_act] = lm[act_red]
                            aim_all[r_rows, ts:n_act] = la[act_red]
                            act_all[r_rows, ts:n_act] = ls[act_red]
                            if lc is not None:
                                call_all[r_rows, ts:n_act] = lc[act_red]
                    else:
                        move_all[:half, :ts] = lm[:half]
                        aim_all[:half, :ts] = la[:half]
                        act_all[:half, :ts] = ls[:half]
                        move_all[half:, ts:n_act] = lm[half:]
                        aim_all[half:, ts:n_act] = la[half:]
                        act_all[half:, ts:n_act] = ls[half:]
                        if lc is not None:
                            call_all[:half, :ts] = lc[:half]
                            call_all[half:, ts:n_act] = lc[half:]

                    obs, _rew, dones = env.step(
                        move_all, aim_all, act_all, callouts=call_all, auto_reset=False
                    )
                    if base_m_idx is not None:
                        cevs, ccnts = env.get_comms_events()
                        for seat in (0, 1):
                            b_off = (seat * g_modes + base_m_idx) * k
                            t_lo = 0 if seat == 0 else ts
                            t_hi = t_lo + ts
                            for e_j in range(k):
                                e_i = b_off + e_j
                                if not alive_env[e_i]:
                                    continue
                                tot_ticks += 1
                                for ci in range(int(ccnts[e_i])):
                                    ev = cevs[e_i, ci]
                                    if int(ev["team"]) != seat:
                                        continue
                                    oc_ev = int(ev["outcome"])
                                    kd = int(ev["kind"])
                                    if oc_ev in (COMMS_EV_DELIVERED, COMMS_EV_DIRECT):
                                        kname = (
                                            CALLOUT_NAMES[kd]
                                            if 0 <= kd < len(CALLOUT_NAMES)
                                            else f"CALL_{kd}"
                                        )
                                        kind_counts[kname] = kind_counts.get(kname, 0) + 1
                                        adr = int(ev["addressee"])
                                        if (
                                            t_lo <= adr < t_hi
                                            and kd in request_kinds
                                            and float(obs.self_obs[e_i, adr, 8]) > 0.5
                                        ):
                                            ax, ay = float(ev["anchor_x"]), float(ev["anchor_y"])
                                            cur_x = float(obs.self_obs[e_i, adr, 0]) * float(OBS_POS_SCALE)
                                            cur_y = float(obs.self_obs[e_i, adr, 1]) * float(OBS_POS_SCALE)
                                            d0 = math.hypot(ax - cur_x, ay - cur_y)
                                            if d0 > 2.0:
                                                if (e_i, adr) not in active_reqs:
                                                    req_total += 1
                                                active_reqs[(e_i, adr)] = (step_i, ax, ay, d0)
                                # Evaluate active request follow progress (moved >= 2m closer within 60 ticks)
                                done_keys = []
                                for (re_i, adr), (t0, ax, ay, d0) in active_reqs.items():
                                    if re_i != e_i:
                                        continue
                                    if float(obs.self_obs[e_i, adr, 8]) <= 0.5:
                                        req_total -= 1
                                        done_keys.append((re_i, adr))
                                        continue
                                    cur_x = float(obs.self_obs[e_i, adr, 0]) * float(OBS_POS_SCALE)
                                    cur_y = float(obs.self_obs[e_i, adr, 1]) * float(OBS_POS_SCALE)
                                    d_now = math.hypot(ax - cur_x, ay - cur_y)
                                    if d_now <= max(2.0, d0 - 2.0):
                                        req_followed += 1
                                        done_keys.append((re_i, adr))
                                    elif step_i - t0 >= 60:
                                        done_keys.append((re_i, adr))
                                for dk in done_keys:
                                    active_reqs.pop(dk, None)
                    alive_env &= ~dones.astype(bool)

                cstats = env.get_comms_stats() if base_m_idx is not None else None
                for seat in (0, 1):
                    for m_idx, mode in enumerate(m_group):
                        b_off = (seat * g_modes + m_idx) * k
                        for e_j in range(k):
                            e_i = b_off + e_j
                            w = int(env.get_stats(e_i).winner)
                            wins_by_mode[mode][seat, off + e_j] = (
                                1.0 if w == seat else (0.5 if w == -1 else 0.0)
                            )
                            if mode == "baseline" and cstats is not None:
                                cs = cstats[e_i]
                                for fld in agg:
                                    agg[fld] += int(getattr(cs, fld)[seat])

    base_wins = wins_by_mode["baseline"].reshape(-1)
    base_wr = float(base_wins.mean()) if base_wins.size else 0.0
    mins = max(1e-6, float(tot_ticks) / 1200.0)
    req = max(1, agg["calls_requested"])
    kills = max(1, agg["total_kills"])
    telemetry = {
        "total_ticks": int(tot_ticks),
        "calls_per_min": float(agg["calls_delivered"]) / mins,
        "calls_requested_per_min": float(agg["calls_requested"]) / mins,
        "net_occupancy_pct": 100.0 * float(agg["net_busy_ticks"]) / max(1.0, float(tot_ticks)),
        "collision_loss_pct": 100.0 * float(agg["collisions_lost"]) / float(req),
        "duel_call_share": float(agg["calls_during_duel"]) / float(req),
        "clutch_call_share": float(agg["calls_in_clutch"]) / float(req),
        "flank_kill_share": float(agg["flank_kills"]) / float(kills),
        "request_followed_rate": float(req_followed) / max(1, req_total) if req_total > 0 else None,
        "requests_tracked": int(req_total),
        "drops_by_cause": {
            "expired": int(agg["calls_expired"]),
            "covered": int(agg["calls_covered"]),
            "replaced": int(agg["calls_replaced"]),
            "mask_failed": int(agg["calls_mask_failed"]),
            "voice_sound_drops": int(agg["voice_sound_drops"]),
            "token_drops": int(agg["token_drops"]),
            "k2_token_drops": int(agg["k2_token_drops"]),
        },
        "raw_counts": agg,
        "kind_counts": kind_counts,
    }
    ablations: dict[str, Any] = {}
    for m in run_modes:
        if m == "baseline":
            continue
        m_wins = wins_by_mode[m].reshape(-1)
        diff = base_wins - m_wins
        mean_delta = float(diff.mean()) if diff.size else 0.0
        se = float(diff.std(ddof=1) / math.sqrt(diff.size)) if diff.size > 1 else 0.0
        ablations[m] = {
            "win_rate": float(m_wins.mean()) if m_wins.size else 0.0,
            "delta_wr_vs_baseline": mean_delta,
            "se": se,
            "mde_80pct": 2.8 * se,
            "n_pairs": int(diff.size),
        }
    return {
        "bot": bot_name,
        "rule_flags_or": int(eff_flags_or),
        "baseline_win_rate": base_wr,
        "n_episodes_per_seat": int(n_ep),
        "telemetry": telemetry,
        "ablations": ablations,
    }


def bot_reference(
    seed: int,
    n_episodes: int,
    device: torch.device,
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    bots: tuple[str, ...] = BOT_NAMES,
) -> dict[str, Any]:
    """Same protocol with each scripted bot sitting in the learner's seat."""
    out = {}
    for stand_in in bots:
        res = eval_vs_bots(
            stand_in,
            device,
            seed,
            n_episodes,
            bots=bots,
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
        )
        entry_ref: dict[str, Any] = {b: res[b]["win_rate"] for b in bots} | {"mean_win_rate": res["mean_win_rate"]}
        if save_paired_wins:
            entry_ref["paired_wins"] = {b: [int(x) for x in res[b]["paired_wins"]] for b in bots}
        out[stand_in] = entry_ref
    return out


_REPO_ROOT = Path(__file__).resolve().parent.parent


@functools.lru_cache(maxsize=1)
def _current_git_sha() -> str:
    """Return short HEAD commit SHA for eval provenance (empty string if unavailable)."""
    env_sha = os.environ.get("TACTISWARM_GIT_SHA", "").strip()
    if 7 <= len(env_sha) <= 40 and all(c in "0123456789abcdefABCDEF" for c in env_sha):
        return env_sha[:12].lower()
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def eval_physics_era(resolved_rule_flags: int) -> int:
    """Return the default-ON physics era stamp for ``resolved_rule_flags``.

    Any active opt-out bit in ``LEGACY_PHYSICS_MASK`` or cleared bit in
    ``DEFAULT_RULE_FLAGS`` stamps era ``0`` so legacy or partial-default
    diagnostic evaluations never mix into current-era showcase rankings.
    """
    rf = int(resolved_rule_flags)
    default_rf = int(DEFAULT_RULE_FLAGS)
    if (rf & int(LEGACY_PHYSICS_MASK)) or (rf & default_rf) != default_rf:
        return 0
    return int(CURRENT_PHYSICS_ERA)


def evaluate_checkpoint(
    ckpt: str | Path,
    seed: int = SELECTION_SEED,
    n_episodes: int = 128,
    device: str = "auto",
    sections: tuple[str, ...] = ("bots", "mask", "radio_ablation", "presets", "jepa", "radio", "voice", "nano"),
    preset_episodes: int = 64,
    jepa_n_envs: int = 32,
    jepa_n_ticks: int = 256,
    radio_n_envs: int = 32,
    radio_n_ticks: int = 256,
    voice_n_envs: int = 16,
    voice_n_ticks: int = 128,
    voice_episodes: int = 16,
    critic_episodes: int | None = None,
    strategy_episodes: int | None = None,
    memory_probe_episodes: int = 32,
    memory_wipe_tick: int = 120,
    spatial_episodes: int | None = None,
    spatial_bot_ref: bool = False,
    ablate_nav_bfs: bool = False,
    unknown_map: bool = False,
    map_pool: str = "classic",
    map_id: int | None = None,
    save_paired_wins: bool = False,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    live_swept_nav: bool | None = None,
    smooth_nav: bool | None = None,
    fine_aim: bool | None = None,
    smoke_cqb_los: bool | None = None,
    ammo_cqb: bool | None = None,
    dynamic_movement: bool | None = None,
    team_comms: bool | None = None,
    he_grenades: bool | None = None,
    legacy_defuse: bool = False,
    legacy_acoustics: bool = False,
    legacy_flash: bool = False,
    temperature: float = 1.0,
    bots: tuple[str, ...] = BOT_NAMES,
    max_ticks: int = 2000,
    compile_agent: bool = False,
    vs_checkpoints: Sequence[str | Path] = (),
    h2h_episodes: int | None = None,
    jam_drop_prob: float = SENSOR_JAM_DEFAULT_P,
    auto_posture: bool = False,
    camping_episodes: int | None = None,
    comms_episodes: int | None = None,
    spatial_ghost_stride: int = 2,
    spatial_probes: bool = True,
    seed_scheme: str = "legacy",
    track_id: str | None = None,
    ep_start: int = 0,
    skip_aux_diagnostics: bool = False,
) -> dict[str, Any]:
    _assert_no_human_cont_aim(rule_flags_or)
    if seed_scheme not in ("legacy", "pair_hash_v1"):
        raise ValueError(f"unsupported seed_scheme {seed_scheme!r} (expected 'legacy' or 'pair_hash_v1')")
    if seed_scheme == "pair_hash_v1" and any(s in sections for s in ("mask", "radio_ablation")):
        raise ValueError(
            "sections 'mask' and 'radio_ablation' do not yet forward seed_scheme='pair_hash_v1'; "
            "run them with --seed-scheme legacy to preserve paired-seed comparability"
        )
    if int(spatial_ghost_stride) < 1:
        raise ValueError(f"spatial_ghost_stride must be >= 1, got {spatial_ghost_stride}")
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    # Single torch.load for the whole evaluation: agent, optional critic, step and meta
    # all come from one load_checkpoint call (issue #61).
    ckpt_loaded = load_checkpoint(ckpt, device=dev, load_critic=("critic" in sections))
    agent: TactiSwarmAgent = ckpt_loaded["agent"]
    ckpt_train_cfg = ckpt_loaded.get("train_config") if isinstance(ckpt_loaded.get("train_config"), dict) else {}
    rf_res = resolve_checkpoint_rule_flags(
        agent,
        ckpt_train_cfg,
        caller_rule_flags_or=rule_flags_or,
        caller_rule_flags_clear=rule_flags_clear,
        preserve_ckpt_or_bits=True,
        live_swept_nav=live_swept_nav,
        smooth_nav=smooth_nav,
        fine_aim=fine_aim,
        smoke_cqb_los=smoke_cqb_los,
        ammo_cqb=ammo_cqb,
        dynamic_movement=dynamic_movement,
        team_comms=team_comms,
        he_grenades=he_grenades,
        legacy_defuse=legacy_defuse,
        legacy_acoustics=legacy_acoustics,
        legacy_flash=legacy_flash,
    )
    resolved_rule_flags = rf_res.resolved
    rule_flags_or = rf_res.rule_flags_or
    rule_flags_clear = rf_res.rule_flags_clear
    explicit_rf_clear = rf_res.explicit_rule_flags_clear
    _assert_no_km2_voice_only(agent, resolved_rule_flags, context="evaluate_checkpoint")
    he_grenades_active = bool(resolved_rule_flags & int(RULE_HE_GRENADES))
    # No observation carries bit 24: tell the agent, so its stance masks drop EVADE when the rule is off.
    agent.env_dynamic_movement = bool(resolved_rule_flags & int(RULE_DYNAMIC_MOVEMENT))
    agent.env_realism_rules = bool(resolved_rule_flags & int(RULE_TACTICAL_REALISM))
    _assert_no_human_cont_aim(rule_flags_or)
    bots_tuple = tuple(bots)
    report: dict[str, Any] = {
        "checkpoint": str(ckpt),
        "train_step": int(ckpt_loaded["step"]),
        "git_sha": _current_git_sha(),
        "seed": seed,
        "episodes_per_seat": n_episodes,
        "map_pool": map_pool,
        "map_id": map_id,
        "rule_flags_or": int(rule_flags_or),
        "resolved_rule_flags": int(resolved_rule_flags),
        "physics_era": eval_physics_era(resolved_rule_flags),
        "ego_move_frame": bool(getattr(agent, "ego_move_frame", False)),
        "live_swept_nav": bool(int(resolved_rule_flags) & int(RULE_LIVE_SWEPT_NAV)),
        "smooth_nav": bool(int(resolved_rule_flags) & int(RULE_SMOOTH_NAV)),
        "fine_aim": bool(int(resolved_rule_flags) & int(RULE_FINE_AIM)),
        "smoke_cqb_los": bool(int(resolved_rule_flags) & int(RULE_SMOKE_CQB_LOS)),
        "ammo_cqb": bool(int(resolved_rule_flags) & int(RULE_AMMO_CQB)),
        "dynamic_movement": bool(int(resolved_rule_flags) & int(RULE_DYNAMIC_MOVEMENT)),
        "team_comms": bool(int(resolved_rule_flags) & int(RULE_TEAM_COMMS)),
        "he_grenades": he_grenades_active,
        "num_aim_deltas": int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)),
        "num_stance_acts": int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)),
        "legacy_defuse": bool(int(rule_flags_or) & int(RULE_LEGACY_DEFUSE)),
        "legacy_acoustics": bool(int(rule_flags_or) & int(RULE_LEGACY_ACOUSTICS)),
        "legacy_flash": bool(int(rule_flags_or) & int(RULE_LEGACY_FLASH)),
        "temperature": float(temperature),
        "bots": list(bots_tuple),
    }
    if rule_flags_clear:
        report["rule_flags_clear"] = int(rule_flags_clear)
    if auto_posture:
        report["auto_posture"] = True
    t0 = time.perf_counter()
    bots_full: dict[str, Any] | None = None
    bots_masked_on: dict[str, Any] | None = None
    want_realism = "realism" in sections
    want_aim = "aim" in sections
    want_aim_dual = "aim_dual" in sections
    want_cqb_dual = "cqb_dual" in sections
    if ablate_nav_bfs:
        if not _needs_nav_obs(agent):
            raise ValueError(
                "--ablate-nav-bfs requires a checkpoint that consumes nav_obs (refusing silent no-op)"
            )
        unsupported = sorted(s for s in sections if s not in {"bots", "spatial", "realism", "aim"})
        if unsupported:
            raise ValueError(
                "--ablate-nav-bfs only supports sections bots,spatial,realism,aim "
                f"(refusing {unsupported} because paired/other sections would mix ablated and unablated arms)"
            )
    if unknown_map:
        if not (
            _needs_nav_obs(agent)
            or bool(getattr(agent, "use_static_map_obs", False))
            or bool(getattr(agent, "use_match_brief", False))
        ):
            raise ValueError(
                "--unknown-map requires a checkpoint that consumes nav_obs, static_map_obs, or match_brief "
                "(refusing silent no-op)"
            )
        unsupported = sorted(s for s in sections if s not in {"bots", "spatial", "realism", "aim"})
        if unsupported:
            raise ValueError(
                "--unknown-map only supports sections bots,spatial,realism,aim "
                f"(refusing {unsupported} because paired/other sections would mix ablated and unablated arms)"
            )
    if "bots" in sections or want_realism or want_aim:
        bots_full = eval_vs_bots(
            agent,
            dev,
            seed,
            n_episodes,
            bots=bots_tuple,
            ablate_nav_bfs=ablate_nav_bfs,
            unknown_map=unknown_map,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            collect_realism=want_realism,
            collect_aim=(False if skip_aux_diagnostics else want_aim),
            collect_he=(False if skip_aux_diagnostics else he_grenades_active),
            max_ticks=max_ticks,
            compile_agent=compile_agent,
            auto_posture=bool(auto_posture),
            collect_camping=(False if skip_aux_diagnostics else bool(auto_posture)),
            seed_scheme=seed_scheme,
            track_id=track_id,
            epoch=seed,
            ep_start=int(ep_start),
            skip_aux_diagnostics=bool(skip_aux_diagnostics),
        )
    need_masked_on = ("mask" in sections) or ("radio_ablation" in sections and agent.use_vq_radio)
    if need_masked_on:
        bots_masked_on = eval_vs_bots(
            agent,
            dev,
            seed,
            n_episodes,
            bots=bots_tuple,
            mask_learner_allies=True,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    if "mask" in sections:
        report["teammate_mask"] = teammate_mask_ablation(
            agent,
            dev,
            seed,
            n_episodes,
            precomputed_full=None if auto_posture else bots_full,
            precomputed_masked=bots_masked_on,
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            bots=bots_tuple,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    if "radio_ablation" in sections:
        report["radio_ablation"] = radio_ally_masked_ablation(
            agent,
            dev,
            seed,
            n_episodes,
            precomputed_full=None if auto_posture else bots_full,
            precomputed_masked_on=bots_masked_on,
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            bots=bots_tuple,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    if "jam" in sections:
        jam_res = sensor_jammed_probe(
            agent,
            dev,
            seed,
            n_episodes,
            drop_prob=jam_drop_prob,
            precomputed_clean=None if auto_posture else bots_full,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            bots=bots_tuple,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
        jam_pw = jam_res.pop("_paired_wins", None)
        if save_paired_wins and jam_pw is not None:
            jam_res["paired_wins"] = jam_pw
        report["sensor_jam"] = jam_res
    if "comms" in sections:
        c_ep = int(comms_episodes) if comms_episodes is not None else int(n_episodes)
        report["comms_study"] = eval_team_comms_study(
            agent,
            dev,
            seed,
            n_episodes=c_ep,
            bot_name="tactical" if "tactical" in bots_tuple else (bots_tuple[-1] if bots_tuple else "tactical"),
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            # Preserve section-forced bit 26 against checkpoint-derived auto-clear (unless explicitly cleared).
            rule_flags_clear=rule_flags_clear & ~(int(RULE_TEAM_COMMS) & ~explicit_rf_clear),
            temperature=temperature,
            max_ticks=max_ticks,
        )
    if bots_full is not None:
        realism_summary = bots_full.pop("_realism", None)
        aim_summary = bots_full.pop("_aim", None)
        he_summary = bots_full.pop("_he", None)
        bots_camping_summary = bots_full.pop("_camping", None)
        if want_realism and realism_summary is not None:
            report["realism"] = realism_summary
        if want_aim and aim_summary is not None:
            report["aim"] = aim_summary
        if he_grenades_active and he_summary is not None:
            report["he"] = he_summary
        if auto_posture and bots_camping_summary is not None:
            report["posture_camping"] = bots_camping_summary
        if "bots" in sections:
            for b in bots_tuple:
                pw = bots_full[b].pop("_paired_wins", None)
                if save_paired_wins and pw is not None:
                    bots_full[b]["paired_wins"] = [int(x) for x in pw]
            report["vs_bots"] = bots_full
    if want_aim_dual:
        aim_dual_forced = int(RULE_FINE_AIM)
        fine_bots_res = eval_vs_bots(
            agent,
            dev,
            seed,
            n_episodes,
            bots=("tactical_fine",),
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=int(rule_flags_or) | aim_dual_forced,
            rule_flags_clear=int(rule_flags_clear) & ~(aim_dual_forced & ~int(explicit_rf_clear)),
            temperature=temperature,
            collect_aim=want_aim,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
        fine_aim_summary = fine_bots_res.pop("_aim", None)
        fine_bots_res.pop("_he", None)
        pw_f = fine_bots_res["tactical_fine"].pop("_paired_wins", None)
        if save_paired_wins and pw_f is not None:
            fine_bots_res["tactical_fine"]["paired_wins"] = [int(x) for x in pw_f]
        if want_aim and fine_aim_summary is not None:
            fine_bots_res["aim"] = fine_aim_summary
        report["vs_fine_bots"] = fine_bots_res
    if want_cqb_dual:
        cqb_dual_forced = int(RULE_AMMO_CQB) | int(RULE_SMOKE_CQB_LOS)
        cqb_bots_res = eval_vs_bots(
            agent,
            dev,
            seed,
            n_episodes,
            bots=("tactical_cqb",),
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=int(rule_flags_or) | cqb_dual_forced,
            rule_flags_clear=int(rule_flags_clear) & ~(cqb_dual_forced & ~int(explicit_rf_clear)),
            temperature=temperature,
            collect_aim=want_aim,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
        cqb_aim_summary = cqb_bots_res.pop("_aim", None)
        cqb_bots_res.pop("_he", None)
        pw_cqb = cqb_bots_res["tactical_cqb"].pop("_paired_wins", None)
        if save_paired_wins and pw_cqb is not None:
            cqb_bots_res["tactical_cqb"]["paired_wins"] = [int(x) for x in pw_cqb]
        if want_aim and cqb_aim_summary is not None:
            cqb_bots_res["aim"] = cqb_aim_summary
        report["vs_cqb_bots"] = cqb_bots_res
    if "hard_cqb" in sections:
        hard_cqb_forced = int(RULE_FINE_AIM) | int(RULE_AMMO_CQB) | int(RULE_SMOKE_CQB_LOS)
        hard_cqb_res = eval_vs_bots(
            agent,
            dev,
            seed,
            n_episodes,
            bots=HARD_CQB_BOT_NAMES,
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=int(rule_flags_or) | hard_cqb_forced,
            rule_flags_clear=int(rule_flags_clear) & ~(hard_cqb_forced & ~int(explicit_rf_clear)),
            temperature=temperature,
            collect_aim=(False if skip_aux_diagnostics else want_aim),
            collect_he=(False if skip_aux_diagnostics else he_grenades_active),
            max_ticks=max_ticks,
            compile_agent=compile_agent,
            auto_posture=bool(auto_posture),
            collect_camping=(False if skip_aux_diagnostics else bool(auto_posture)),
            seed_scheme=seed_scheme,
            track_id=track_id,
            epoch=seed,
            ep_start=int(ep_start),
            skip_aux_diagnostics=bool(skip_aux_diagnostics),
        )
        hard_aim_summary = hard_cqb_res.pop("_aim", None)
        hard_he_summary = hard_cqb_res.pop("_he", None)
        hard_camping_summary = hard_cqb_res.pop("_camping", None)
        for b in HARD_CQB_BOT_NAMES:
            pw_h = hard_cqb_res[b].pop("_paired_wins", None)
            if save_paired_wins and pw_h is not None:
                hard_cqb_res[b]["paired_wins"] = [int(x) for x in pw_h]
        if want_aim and hard_aim_summary is not None:
            hard_cqb_res["aim"] = hard_aim_summary
        if he_grenades_active and hard_he_summary is not None:
            hard_cqb_res["he"] = hard_he_summary
        if auto_posture and hard_camping_summary is not None:
            hard_cqb_res["posture_camping"] = hard_camping_summary
        hard_cqb_res["spectator"] = {
            "red_t_attack_wr": float(np.mean([hard_cqb_res[b]["as_blue"]["win_rate"] for b in HARD_CQB_BOT_NAMES])),
            "blue_ct_defend_wr": float(np.mean([hard_cqb_res[b]["as_red"]["win_rate"] for b in HARD_CQB_BOT_NAMES])),
            "plant_rate": float(np.mean([hard_cqb_res[b]["as_blue"]["arm_rate"] for b in HARD_CQB_BOT_NAMES])),
            "defuse_rate": float(np.mean([hard_cqb_res[b]["as_red"]["defuse_rate"] for b in HARD_CQB_BOT_NAMES])),
        }
        report["vs_hard_cqb_bots"] = hard_cqb_res
    if "h2h" in sections:
        if not vs_checkpoints:
            raise ValueError(
                "Section 'h2h' requires at least one opponent checkpoint via vs_checkpoints / --vs-checkpoint"
            )
        h2h_ep = int(n_episodes) if h2h_episodes is None else int(h2h_episodes)
        if h2h_ep <= 0:
            raise ValueError(f"h2h_episodes must be >= 1, got {h2h_ep}")
        report["h2h"] = eval_vs_checkpoints(
            agent,
            dev,
            seed,
            h2h_ep,
            vs_checkpoints,
            learner_ckpt=ckpt,
            learner_step=int(ckpt_loaded["step"]),
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            collect_aim=(False if skip_aux_diagnostics else want_aim),
            collect_he=(False if skip_aux_diagnostics else he_grenades_active),
            max_ticks=max_ticks,
            compile_agent=compile_agent,
            auto_posture=bool(auto_posture),
            collect_camping=(False if skip_aux_diagnostics else bool(auto_posture)),
            seed_scheme=seed_scheme,
            track_id=track_id,
            epoch=seed,
            ep_start=int(ep_start),
            skip_aux_diagnostics=bool(skip_aux_diagnostics),
        )
    if "presets" in sections:
        report["zero_shot_presets"] = zero_shot_presets(
            agent,
            dev,
            seed,
            preset_episodes,
            map_pool=map_pool,
            map_id=map_id,
            save_paired_wins=save_paired_wins,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
        )
    if "jepa" in sections:
        report["jepa"] = jepa_quality(
            agent,
            dev,
            seed,
            n_envs=jepa_n_envs,
            n_ticks=jepa_n_ticks,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
            belief_head=ckpt_loaded.get("belief_head"),
            train_config=ckpt_train_cfg,
        )
    if "radio" in sections:
        report["radio"] = vq_radio_eval(
            agent,
            dev,
            seed,
            n_envs=radio_n_envs,
            n_ticks=radio_n_ticks,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
    if "voice" in sections:
        report["voice"] = voice_film_eval(
            agent,
            ckpt_loaded.get("meta"),
            dev,
            seed,
            n_envs=voice_n_envs,
            n_ticks=voice_n_ticks,
            r2_episodes=voice_episodes,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
    if "critic" in sections:
        c_ep = min(64, n_episodes) if critic_episodes is None else int(critic_episodes)
        ckpt_cfg = ckpt_loaded.get("train_config") if isinstance(ckpt_loaded.get("train_config"), dict) else {}
        critic_gamma = (
            ckpt_cfg["gamma_vec"]
            if ckpt_cfg.get("gamma_vec") is not None
            else float(0.995 if ckpt_cfg.get("gamma") is None else ckpt_cfg["gamma"])
        )
        report["critic"] = critic_eval(
            agent,
            ckpt_loaded.get("critic"),
            dev,
            seed,
            n_episodes=c_ep,
            gamma=critic_gamma,
            max_ticks=int(max_ticks),
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            map_pool=map_pool,
            map_id=map_id,
        )
    if "strategy" in sections:
        s_ep = min(64, n_episodes) if strategy_episodes is None else int(strategy_episodes)
        strategy_forced = int(RULE_BALANCED_SPAWNS)
        report["strategy"] = eval_strategy_scorecard(
            agent,
            dev,
            seed,
            n_episodes=s_ep,
            critic_report=report.get("critic"),
            balanced_spawns=True,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=int(rule_flags_clear) & ~(strategy_forced & ~int(explicit_rf_clear)),
            temperature=temperature,
            compile_agent=compile_agent,
            max_ticks=int(max_ticks),
            memory_probe_episodes=memory_probe_episodes,
        )
    if "spatial" in sections:
        sp_ep = min(32, n_episodes) if spatial_episodes is None else int(spatial_episodes)
        report["spatial"] = eval_spatial(
            agent,
            dev,
            seed,
            n_episodes=sp_ep,
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            compile_agent=compile_agent,
            max_ticks=int(max_ticks),
            include_bot_reference=bool(spatial_bot_ref),
            ghost_stride=int(spatial_ghost_stride),
            spatial_probes=bool(spatial_probes),
            ablate_nav_bfs=bool(ablate_nav_bfs),
            unknown_map=bool(unknown_map),
            belief_head=ckpt_loaded.get("belief_head"),
        )
    if "memory_wipe" in sections:
        mw_ep = min(32, n_episodes) if spatial_episodes is None else int(spatial_episodes)
        report["memory_wipe"] = eval_memory_wipe(
            agent,
            dev,
            seed,
            n_episodes=mw_ep,
            wipe_tick=int(memory_wipe_tick),
            map_pool=map_pool,
            map_id=map_id,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            compile_agent=compile_agent,
            max_ticks=int(max_ticks),
        )
    if "camping" in sections:
        c_ep = min(32, n_episodes) if camping_episodes is None else int(camping_episodes)
        camp_maps = (int(map_id),) if map_id is not None else (0, 9)
        camp_bots = ("tactical",) if bots_tuple == BOT_NAMES else bots_tuple
        report["camping"] = eval_prone_camping_probe(
            agent,
            dev,
            seed,
            n_episodes=c_ep,
            bots=camp_bots,
            map_ids=camp_maps,
            rule_flags_or=rule_flags_or,
            rule_flags_clear=rule_flags_clear,
            temperature=temperature,
            max_ticks=max_ticks,
            compile_agent=compile_agent,
            opponent_ckpts=vs_checkpoints,
            learner_ckpt=ckpt,
            learner_step=int(ckpt_loaded["step"]),
        )
    if "nano" in sections:
        report["nano"] = nano_audit(agent)
    if ablate_nav_bfs:
        report["ablate_nav_bfs"] = True
    if unknown_map:
        report["unknown_map"] = True
    report["eval_seconds"] = round(time.perf_counter() - t0, 1)
    return report


def format_report(rep: dict[str, Any]) -> str:
    lines = [f"== {rep['checkpoint']} (step {rep['train_step']:,}, seed {rep['seed']}, N={rep['episodes_per_seat']}/seat)"]
    if "vs_bots" in rep:
        vb = rep["vs_bots"]
        rep_bots = tuple(rep.get("bots") or [b for b in BOT_NAMES if b in vb])
        for b in rep_bots:
            if b not in vb:
                continue
            r = vb[b]
            fl_t50 = r.get("p50_flash_tick")
            fl_t50_s = f"{fl_t50:.1f}" if fl_t50 is not None else "n/a"
            lines.append(
                f"  vs {b:8s} WR={r['win_rate']*100:5.1f}% [{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] "
                f"(B {r['as_blue']['win_rate']*100:4.1f}% / R {r['as_red']['win_rate']*100:4.1f}%) "
                f"arm={r['as_blue']['arm_rate']*100:4.1f}% fb/r={0.5*(r['as_blue']['friendly_blinds_per_round']+r['as_red']['friendly_blinds_per_round']):.2f} "
                f"flash/r={0.5*(r['as_blue']['flashes_per_round']+r['as_red']['flashes_per_round']):.2f} "
                f"eblind/r={0.5*(r['as_blue']['enemies_blinded_per_round']+r['as_red']['enemies_blinded_per_round']):.2f} "
                f"defuse={r['as_red']['defuse_rate']*100:4.1f}% "
                f"m_xfire={0.5*(r['as_blue']['match_crossfire_assist_rate']+r['as_red']['match_crossfire_assist_rate'])*100:4.1f}% "
                f"fl_t50={fl_t50_s} "
                f"shots={r.get('match_shots_per_round', 0.0):.1f} "
                f"pFcd={r.get('p_fire_on_cd', 0.0):.3f} pU0={r.get('p_util_no_charge', 0.0):.3f}"
            )
        p50_all = vb.get("p50_flash_tick")
        p50_all_s = f"{p50_all:.1f}" if p50_all is not None else "n/a"
        lines.append(
            f"  mean WR = {vb['mean_win_rate']*100:.1f}%  p50_flash_tick={p50_all_s} "
            f"shots={vb.get('match_shots_per_round', 0.0):.1f} "
            f"pFcd={vb.get('p_fire_on_cd', 0.0):.3f} pU0={vb.get('p_util_no_charge', 0.0):.3f}"
        )
        per_map = vb.get("per_map")
        if isinstance(per_map, dict) and per_map:
            pm_parts = [
                f"{k}={v['win_rate']:.2f}(B{v['blue_win_rate']:.2f}/R{v['red_win_rate']:.2f})"
                for k, v in per_map.items()
            ]
            lines.append("  per-map WR: " + " ".join(pm_parts))
    if "teammate_mask" in rep:
        p = rep["teammate_mask"]["pooled"]
        lines.append(
            f"  teammate-mask: full={p['full_win_rate']*100:.1f}% masked={p['masked_win_rate']*100:.1f}% "
            f"lift={p['lift_pp']:+.1f}pp (SE {p['lift_se_pp']:.1f}, n={p['n_paired_episodes']})"
        )
    if "sensor_jam" in rep:
        sj = rep["sensor_jam"]
        if sj.get("enabled"):
            p = sj["pooled"]
            lines.append(
                f"  sensor-jam(p={sj['drop_prob']:.2f}): clean={p['clean_wr']*100:.1f}% "
                f"jammed={p['jammed_wr']*100:.1f}% blackout+jam={p['blackout_jammed_wr']*100:.1f}% "
                f"sensor_jammed_wr={p['sensor_jammed_wr']*100:.1f}% (SE {p['sensor_jammed_se_pp']:.1f}pp) "
                f"drop={p['jam_drop_pp']:+.1f}pp (SE {p['jam_drop_se_pp']:.1f}, n={p['n_paired_episodes']})"
            )
        else:
            lines.append(f"  sensor-jam: skipped ({sj.get('reason', 'disabled')})")
    if "radio_ablation" in rep and rep["radio_ablation"].get("enabled"):
        p = rep["radio_ablation"]["pooled"]
        tot_s = f" total_coord={p['total_coord_lift_pp']:+.1f}pp" if "total_coord_lift_pp" in p else ""
        lines.append(
            f"  radio-ally-masked: on={p['masked_radio_on_wr']*100:.1f}% bo={p['masked_radio_blackout_wr']*100:.1f}% "
            f"shuf={p['masked_radio_shuffled_wr']*100:.1f}% "
            f"rescue(on-bo)={p['radio_rescue_pp']:+.1f}pp (SE {p['radio_rescue_se_pp']:.1f}) "
            f"content(on-shuf)={p['content_rescue_pp']:+.1f}pp (SE {p['content_rescue_se_pp']:.1f}) "
            f"bias(shuf-bo)={p['bias_shortcut_pp']:+.1f}pp{tot_s}"
        )
    if "zero_shot_presets" in rep:
        zs = rep["zero_shot_presets"]
        lines.append("  presets: " + " ".join(f"{v['name']}={v['win_rate']*100:.0f}%" for v in zs.values()))
    if "jepa" in rep:
        j = rep["jepa"]
        if j.get("jepa_dyn_stripped") or "latent_r2_k1" not in j:
            r2_str = "R2=stripped"
        else:
            r2_str = (
                f"R2 k1/k2/k3={j['latent_r2_k1']:.3f}/{j['latent_r2_k2']:.3f}/{j['latent_r2_k3']:.3f}"
            )
        lines.append(
            f"  jepa: ghost_err={j['ghost_err_m']:.2f}m (baseline {j['ghost_baseline_err_m']:.2f}m) "
            f"{r2_str} eff_rank={j['h_effective_rank']:.1f}"
            + (f" {_critic_map_label(j)}" if "map_pool" in j else "")
        )
    if "radio" in rep:
        r = rep["radio"]
        if r.get("enabled"):
            extra: list[str] = []
            if "causal_kl_shuf_to_bo_ratio" in r:
                extra.append(
                    f"kl_shuf={r['causal_kl_true_vs_shuffled']:.4f}({r['causal_kl_shuf_to_bo_ratio']:.2f}x)"
                )
            if "rx_summary_probe_bacc" in r:
                lift_s = (
                    f"({r['rx_summary_probe_lift_vs_shuf']:+.3f})"
                    if "rx_summary_probe_lift_vs_shuf" in r
                    else ""
                )
                extra.append(f"probe_bacc={r['rx_summary_probe_bacc']:.3f}{lift_s}")
            extra_s = (" " + " ".join(extra)) if extra else ""
            lines.append(
                f"  radio: perp={r['perplexity']:.2f} active={r['active_codes']}/32 "
                f"(G={r['active_grounded']}/24 E={r['active_emergent']}/8) "
                f"lift={r['mean_grounding_lift']:+.3f} "
                f"KL(bo/shuf)={r['causal_kl_true_vs_blackout']:.4f}/{r['causal_kl_true_vs_shuffled']:.4f}"
                f"{extra_s} "
                f"bo_mask={r['blackout_mask_sum']} prox5m_max={r['prox_5m_max_heard_dist']:.2f}m"
                + (f" {_critic_map_label(r)}" if "map_pool" in r else "")
            )
        else:
            lines.append("  radio: disabled")
    if "voice" in rep:
        v = rep["voice"]
        if v.get("enabled"):
            u = v["unseen"]
            zr = v["zero_regex"]
            r12 = v["round1_to_round2"]
            lines.append(
                f"  voice[{v.get('effective_backend', '?')}]: "
                f"empty_kl={v['neutral_empty_kl']:.1e} (max_diff={v['neutral_empty_max_logit_diff']:.1e}) "
                f"neutral_kl={v['neutral_text_kl']:.4f}"
                + (f" {_critic_map_label(v)}" if "map_pool" in v else "")
            )
            lines.append(
                f"    unseen:     flash_drop={u['flash_safety']['relative_drop_pct']:+.1f}% "
                f"sprint_drop={u['stealth_walk']['sprint_relative_drop_pct']:+.1f}% "
                f"flankB_south={u['flank_b']['south_shift_pp']:+.1f}pp "
                f"siteB_align={u['flank_b']['site_b_align_delta']:+.3f}"
            )
            lines.append(
                f"    zero_regex: flash_drop={zr['flash_safety']['relative_drop_pct']:+.1f}% "
                f"sprint_drop={zr['stealth_walk']['sprint_relative_drop_pct']:+.1f}% "
                f"flankB_south={zr['flank_b']['south_shift_pp']:+.1f}pp "
                f"siteB_align={zr['flank_b']['site_b_align_delta']:+.3f}"
            )
            lines.append(
                f"    R1->R2:     d_util={r12['delta_utility_rate']:+.3f} "
                f"d_flash/r={r12['delta_flashes_per_round']:+.2f} "
                f"d_fblind/r={r12['delta_friendly_blinds_per_round']:+.2f} "
                f"d_south={r12['delta_south_move_rate']:+.3f} "
                f"d_WR={r12['delta_win_rate_pp']:+.1f}pp "
                f"(r1_complaint={r12['r1_had_organic_complaint']})"
            )
            r2_neu = r12.get("round2_neutral")
            r2_comp = r12.get("round2_complaint")
            if isinstance(r2_neu, dict):
                neu_se = r2_neu.get("delta_win_rate_se_pp")
                neu_se_s = f"±{neu_se:.1f}" if isinstance(neu_se, (int, float)) else ""
                lines.append(
                    f"    R2_neu:     d_WR={r2_neu['delta_win_rate_pp']:+.1f}{neu_se_s}pp "
                    f"aim_kl={v.get('neutral_text_aim_kl', 0.0):.4f} "
                    f"combat_kl={v.get('neutral_text_combat_kl', 0.0):.4f}"
                )
            if isinstance(r2_comp, dict):
                comp_se = r2_comp.get("delta_win_rate_se_pp")
                comp_se_s = f"±{comp_se:.1f}" if isinstance(comp_se, (int, float)) else ""
                fs_aim_kl = zr.get("flash_safety", {}).get("matched_aim_kl_vs_control", 0.0)
                lines.append(
                    f"    R2_comp:    d_WR={r2_comp['delta_win_rate_pp']:+.1f}{comp_se_s}pp "
                    f"aim_kl={fs_aim_kl:.4f}"
                )
            ct = v.get("counter_tactic")
            if isinstance(ct, dict):
                lines.append(
                    f"    counter(sym_def): ctrl->cnt WR={ct['control_win_rate']*100:.1f}%->{ct['counter_win_rate']*100:.1f}% "
                    f"d_WR={ct['delta_win_rate_pp']:+.1f}±{ct.get('delta_win_rate_se_pp', 0.0):.1f}pp "
                    f"rot_sep_m={ct['site_rotation_separation_m']:+.2f}m "
                    f"d_arm={ct['delta_enemy_arm_rate_pp']:+.1f}pp"
                )
        else:
            err = v.get("error")
            reason = f" ({err})" if err else ""
            lines.append(f"  voice: disabled{reason}")
    if "critic" in rep:
        c = rep["critic"]
        if c.get("enabled"):
            ev = c.get("explained_variance", {})
            lines.append(
                f"  critic: v{c.get('critic_version', 1)} norm={c.get('use_value_norm', False)} "
                f"{_critic_map_label(c)} "
                f"ev_rw={c.get('ev_round_win', 0.0):+.3f} (alive={c.get('ev_round_win_alive', 0.0):+.3f}, "
                f"100-250t={c.get('ev_round_win_100_250t', 0.0):+.3f}) "
                f"ev_site={ev.get('site_prog', 0.0):+.3f} ev_pd={ev.get('plant_defuse', 0.0):+.3f} "
                f"ev_w={ev.get('weighted', 0.0):+.3f}"
            )
        else:
            lines.append("  critic: disabled")
    if "strategy" in rep:
        st = rep["strategy"]
        sp = st["held_out_stack_pair"]
        mp = st["memory_probe"]
        mr = st["memory_reset_ablation"]
        mc = st["macro"]
        cev = mc.get("critic_ev_100_250t")
        cev_s = f" critic_100_250t={cev:+.3f}" if isinstance(cev, (int, float)) else ""
        lines.append(
            f"  strategy: H(near,far)={st['site_entropy_near_far_bits']:.3f}b "
            f"near={st['near_site_share']*100:.1f}% (n_arm={st['n_armed_reactive']}) "
            f"stackA_weakB={sp['vs_eval_stack_a']['weak_site_share']*100:.1f}%({sp['vs_eval_stack_a']['win_rate']*100:.1f}%WR) "
            f"stackB_weakA={sp['vs_eval_stack_b']['weak_site_share']*100:.1f}%({sp['vs_eval_stack_b']['win_rate']*100:.1f}%WR) "
            f"sym_gate={sp['passes_symmetric_stack_gate']}"
        )
        lines.append(
            f"    mem_probe({mp['occlusion_ticks']}t): weak={mp['full_weak_site_commit_rate']*100:.1f}% "
            f"(rst={mp['reset_weak_site_commit_rate']*100:.1f}%, lift={mp['commit_memory_lift_pp']:+.1f}pp, "
            f"tok0={mp['max_enemy_tokens_at_commit']}) "
            f"crn_reset64={mr['lift_pp']:+.1f}±{mr['lift_se_pp']:.1f}pp "
            f"b_split_sw={mc['blue_split_or_switch_rate']*100:.1f}% r_split={mc['red_preplant_split_frac']*100:.1f}% "
            f"r_ent={mc['red_postplant_entered_site_rate']*100:.1f}% r_def={mc['red_defuse_rate']*100:.1f}%{cev_s}"
        )
    if "realism" in rep:
        rm = rep["realism"]
        pp = rm.get("ping_precision_5m")
        pp_s = f"{pp*100:.1f}%" if isinstance(pp, (int, float)) else "n/a"
        lines.append(
            f"  realism ({rm.get('gates_passed', 0)}/{rm.get('gates_total', 0)} gates): "
            f"rot={rm['mean_rot_deg_s']:.1f}deg/s spins/r={rm['full_360_spins_per_round']:.2f} "
            f"back={rm['backpedal_move_frac']*100:.1f}% pings/m={rm['pings_per_min']:.1f} "
            f"ping_p5m={pp_s} spawn_dump={rm['spawn_util_dump_frac']*100:.1f}% "
            f"spr_exp={rm['sprint_exhaust_exploit_ticks']} sh_flk={rm['shield_flicker_hz']:.2f}Hz "
            f"ally_shot={rm['ally_body_shot_frac']*100:.1f}% cov_shot={rm['shots_fired_from_cover_frac']*100:.1f}% "
            f"eblind/r={rm['enemies_blinded_per_round']:.2f} smk_blk/r={rm['smoke_los_blocks_per_round']:.1f} "
            f"cov_blk/r={rm['cover_blocks_per_round']:.2f} sh_blk/r={rm['shield_blocks_per_round']:.2f}"
        )
        mdm = rm.get("move_discipline")
        if isinstance(mdm, dict):
            tdf = mdm.get("tagged_death_frac")
            tdf_s = f"{tdf*100:.1f}%" if isinstance(tdf, (int, float)) else "n/a"
            lines.append(
                f"  move-vs-shoot: moving_shot={mdm['moving_shot_frac']*100:.1f}% "
                f"displacing_shot={mdm['displacing_shot_frac']*100:.1f}% "
                f"post_sprint_shot={mdm['post_sprint_shot_frac']*100:.1f}% "
                f"sprint_exit_instant={mdm['sprint_exit_instant_shot_rate']*100:.1f}% "
                f"post_vault_shot={mdm['post_vault_shot_frac']*100:.1f}% "
                f"vault_land_instant={mdm['vault_landing_instant_shot_rate']*100:.1f}% "
                f"tagged_death={tdf_s}"
            )
    if "he" in rep and isinstance(rep["he"], dict):
        he = rep["he"]
        lines.append(
            f"  he: thrown/r={he['he_thrown_per_round']:.2f} dmg/th={he['he_enemy_dmg_per_throw']:.1f} "
            f"kills/r={he['he_kills_per_round']:.2f} gun_share={he['firearm_kill_share']*100:.1f}% "
            f"sp_dump={he['he_spawn_dump_frac']*100:.1f}% self={he['he_self_dmg_per_round']:.1f}HP"
            f"({he['he_self_kills_per_round']:.3f}k/r) ff={he['he_ff_dmg_per_round']:.1f}HP "
            f"doors/r={he['he_doors_breached_per_round']:.2f}"
        )
    if "aim" in rep:
        am = rep["aim"]
        med_s = f"{am['vis_bearing_err_med_deg']:.2f}deg" if isinstance(am.get("vis_bearing_err_med_deg"), (int, float)) else "n/a"
        p75_s = f"{am['vis_bearing_err_p75_deg']:.2f}deg" if isinstance(am.get("vis_bearing_err_p75_deg"), (int, float)) else "n/a"
        smk_s = f"{am['smoke_cqb_blind_fov_frac']*100:.1f}%" if isinstance(am.get("smoke_cqb_blind_fov_frac"), (int, float)) else "n/a"
        lines.append(
            f"  aim: hit={am['hit_rate']*100:.1f}% ({am['shots_hit']}/{am['shots_fired']}) "
            f"blind={am['blind_shot_frac']*100:.1f}% vis_err(med/p75)={med_s}/{p75_s} "
            f"dz_miss={am['deadzone_miss_rate']*100:.1f}% off_tgt={am['off_target_vis_shot_frac']*100:.1f}% "
            f"dither(5/b1/fine)={am['dither_5deg_count']}/{am['dither_b1_break_count']}/{am['dither_fine_count']} "
            f"smk_cqb_blind={smk_s}"
        )
    if "vs_fine_bots" in rep and "tactical_fine" in rep["vs_fine_bots"]:
        r = rep["vs_fine_bots"]["tactical_fine"]
        lines.append(
            f"  vs tactical_fine WR={r['win_rate']*100:5.1f}% [{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] "
            f"(B {r['as_blue']['win_rate']*100:4.1f}% / R {r['as_red']['win_rate']*100:4.1f}%)"
        )
    if "vs_cqb_bots" in rep and "tactical_cqb" in rep["vs_cqb_bots"]:
        r = rep["vs_cqb_bots"]["tactical_cqb"]
        lines.append(
            f"  vs tactical_cqb WR={r['win_rate']*100:5.1f}% [{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] "
            f"(B {r['as_blue']['win_rate']*100:4.1f}% / R {r['as_red']['win_rate']*100:4.1f}%)"
        )
    if "vs_hard_cqb_bots" in rep:
        vh = rep["vs_hard_cqb_bots"]
        for b in HARD_CQB_BOT_NAMES:
            if b not in vh:
                continue
            r = vh[b]
            lines.append(
                f"  vs {b:20s} WR={r['win_rate']*100:5.1f}% [{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] "
                f"(Red-T {r['as_blue']['win_rate']*100:4.1f}% / Blue-CT {r['as_red']['win_rate']*100:4.1f}%) "
                f"plant={r['as_blue']['arm_rate']*100:4.1f}% defuse={r['as_red']['defuse_rate']*100:4.1f}%"
            )
        sp_h = vh.get("spectator") or {}
        lines.append(
            f"  hard_cqb mean WR={vh.get('mean_win_rate', 0.0)*100:5.1f}% "
            f"(Red-T {sp_h.get('red_t_attack_wr', 0.0)*100:4.1f}% / Blue-CT {sp_h.get('blue_ct_defend_wr', 0.0)*100:4.1f}%) "
            f"plant={sp_h.get('plant_rate', 0.0)*100:4.1f}% defuse={sp_h.get('defuse_rate', 0.0)*100:4.1f}%"
        )
    if "h2h" in rep:
        h2h = rep["h2h"]
        opps = h2h.get("opponents") or {}
        for lbl, r in opps.items():
            sp_o = r.get("spectator") or {}
            lines.append(
                f"  h2h vs {lbl:18s} WR={r['win_rate']*100:5.1f}% [{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] "
                f"elo={r['elo_delta']:+6.1f} "
                f"(Red-T {sp_o.get('red_t_attack_wr', r['as_blue']['win_rate'])*100:4.1f}% / "
                f"Blue-CT {sp_o.get('blue_ct_defend_wr', r['as_red']['win_rate'])*100:4.1f}%) "
                f"plant={sp_o.get('plant_rate', 0.0)*100:4.1f}% defuse={sp_o.get('defuse_rate', 0.0)*100:4.1f}%"
            )
        sp_all = h2h.get("spectator") or {}
        lines.append(
            f"  h2h mean WR={h2h.get('mean_win_rate', 0.0)*100:5.1f}% elo={h2h.get('mean_elo_delta', 0.0):+6.1f} "
            f"(Red-T {sp_all.get('red_t_attack_wr', 0.0)*100:4.1f}% / Blue-CT {sp_all.get('blue_ct_defend_wr', 0.0)*100:4.1f}%) "
            f"plant={sp_all.get('plant_rate', 0.0)*100:4.1f}% defuse={sp_all.get('defuse_rate', 0.0)*100:4.1f}%"
        )
    if "spatial" in rep:
        sp = rep["spatial"]
        sn = sp["snag"]
        bp = sp["backpedal"]
        bg = sp["belief_ghosts"]
        wm_sn = sp.get("worst_map_snag_4t_map") or "n/a"
        wm_bp = sp.get("worst_map_vel_bp_map") or "n/a"
        lines.append(
            f"  spatial: snag4t={sn['snag_4t_rate']*100:.2f}% (bouts/r={sn['snag_bouts_per_round']:.2f}, "
            f"worst={wm_sn}:{sp.get('worst_map_snag_4t', 0.0)*100:.2f}%) "
            f"vel_bp={bp['vel_backpedal_frac']*100:.1f}% cmd_bp={bp['cmd_backpedal_frac']*100:.1f}% "
            f"lag={bp['vel_inertia_lag_frac_of_vel_bp']*100:.1f}% "
            f"(worst={wm_bp}:{sp.get('worst_map_vel_bp', 0.0)*100:.1f}%) "
            f"split[ret/tVis/tUns/tr]={bp['retreat_from_vis_enemy_frac']*100:.0f}/"
            f"{bp['toward_vis_enemy_frac']*100:.0f}/{bp['toward_unseen_enemy_frac']*100:.0f}/"
            f"{bp['pure_transit_frac']*100:.0f}%"
        )
        if "stuck_16t_transit_bouts_per_round" in sn:
            loop64_part = ""
            if "loop_64t_transit_bouts_per_round" in sn:
                loop64_part = (
                    f" loop64/r={sn.get('loop_64t_bouts_per_round', sn['loop_64t_transit_bouts_per_round']):.2f} "
                    f"(transit {sn['loop_64t_transit_bouts_per_round']:.2f})"
                )
            doors_part = ""
            if "match_doors_breached_per_round" in sp:
                doors_part = f" doors/r={sp['match_doors_breached_per_round']:.2f}"
            lines.append(
                f"  nav16: stuck16/r={sn['stuck_16t_bouts_per_round']:.2f} "
                f"(transit {sn['stuck_16t_transit_bouts_per_round']:.2f}) "
                f"osc16/r={sn['osc_16t_bouts_per_round']:.2f} "
                f"(transit {sn['osc_16t_transit_bouts_per_round']:.2f})"
                f"{loop64_part}{doors_part}"
            )
        am = sp.get("aim_move")
        if isinstance(am, dict):
            def _fpct(v: Any) -> str:
                return (
                    f"{v*100:.1f}%"
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else "n/a"
                )
            def _fdeg(v: Any) -> str:
                return (
                    f"{v:.1f}deg"
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else "n/a"
                )
            lines.append(
                f"  aim_move: nc_av30={_fpct(am.get('noncombat_aim_vel_align_30'))} "
                f"nc_strf={_fpct(am.get('noncombat_strafe_frac'))} "
                f"c_strf={_fpct(am.get('combat_strafe_frac'))} "
                f"(runs/r={am.get('combat_strafe_runs_per_round', 0.0):.2f}) "
                f"shot_strf={_fpct(am.get('shots_strafe_frac'))} "
                f"wall4m={_fpct(am.get('noncombat_wall_stare_4m_frac'))} "
                f"perp30={_fpct(am.get('perp_threat_preaim_30'))} "
                f"1stLOS={_fdeg(am.get('first_los_aim_err_p50_deg'))} (n={am.get('first_los_samples', 0)})"
            )
        if bg.get("enabled"):
            oe = bg.get("occluded_err_m")
            oc = bg.get("occluded_err_conf_m")
            sm = bg.get("side_mean_err_m")
            em = bg.get("enemy_mem_err_m")
            vc = bg.get("violations_confident", {})
            oe_s = f"{oe:.2f}m" if isinstance(oe, (int, float)) else "n/a"
            oc_s = f"{oc:.2f}m" if isinstance(oc, (int, float)) else "n/a"
            sm_s = f"{sm:.2f}m" if isinstance(sm, (int, float)) else "n/a"
            em_s = f"{em:.2f}m" if isinstance(em, (int, float)) else "n/a"
            lines.append(
                f"    ghosts(occ): err={oe_s} conf={oc_s} side_mean={sm_s} "
                f"mem={em_s}(cov={bg.get('enemy_mem_coverage', 0.0)*100:.0f}%) "
                f"viol_conf[any={vc.get('any_violation_rate', 0.0)*100:.1f}% "
                f"oob={vc.get('oob_rate', 0.0)*100:.1f}% solid={vc.get('solid_rate', 0.0)*100:.1f}% "
                f"fov={vc.get('clear_fov_rate', 0.0)*100:.1f}% on_vis={vc.get('on_visible_enemy_rate', 0.0)*100:.1f}%]"
            )
        ob = sp.get("occupancy_belief") or {}
        if ob.get("enabled"):
            def _f4(v: Any) -> str:
                return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
            tkv = ob.get("topk_point_violations", {})
            lines.append(
                f"    occ({ob.get('grid_size', 16)}x{ob.get('grid_size', 16)}): "
                f"nll[unm={_f4(ob.get('nll_unmasked'))} msk={_f4(ob.get('nll_static_masked'))} "
                f"zctx={_f4(ob.get('nll_zero_ctx'))}] "
                f"vs[map_ego={_f4(ob.get('nll_loeo_map_ego'))} mem_unif={_f4(ob.get('nll_decayed_mem_unif'))} "
                f"mem_side={_f4(ob.get('nll_decayed_mem_side'))}] "
                f"imp[unm={ob.get('impossible_mass_unmasked', 0.0)*100:.2f}% "
                f"(sol={ob.get('solid_mass_unmasked', 0.0)*100:.2f}% fov={ob.get('clear_fov_mass_unmasked', 0.0)*100:.2f}% "
                f"ratio={_f4(ob.get('clear_fov_density_ratio'))}) msk={ob.get('impossible_mass_static_masked', 0.0)*100:.2f}%] "
                f"topk_viol={tkv.get('any_violation_rate', 0.0)*100:.1f}% "
                f"los_auc[all={_f4(ob.get('in_enemy_los_auroc'))} blind={_f4(ob.get('blindside_los_auroc'))}]"
            )
        elif ob.get("skipped_reason") == "unknown_map":
            lines.append("    occ: skipped (unknown_map)")
        hp = sp.get("h_t_probe") or {}
        if hp.get("enabled"):
            def _fp(v: Any) -> str:
                return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
            lines.append(
                f"    h_t_probe(n={hp.get('samples', 0)}): "
                f"aim8={_fp(hp.get('aim_8dir_025m_auc'))} fwd={_fp(hp.get('forward_aim_025m_auc'))} "
                f"world8={_fp(hp.get('world_8dir_025m_auc'))} cmd={_fp(hp.get('cmd_move_025m_auc'))} "
                f"next_blk={_fp(hp.get('next_tick_blocked_auc'))}"
            )
    if "memory_wipe" in rep:
        mw = rep["memory_wipe"]
        if mw.get("skipped"):
            lines.append(f"  memory_wipe: skipped ({mw.get('reason', 'n/a')})")
        else:
            def _fmw(v: Any) -> str:
                return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            lines.append(
                f"  memory_wipe[{mw.get('memory_kind', '?')} @t={mw.get('wipe_tick', 0)}]: "
                f"pre_div={mw.get('pre_wipe_divergence', 0.0):.1e} live={mw.get('live_at_wipe_frac', 0.0)*100:.1f}% "
                f"WR={mw.get('wr_intact', 0.0)*100:.1f}%->{mw.get('wr_wiped', 0.0)*100:.1f}% "
                f"(dWR={mw.get('delta_wr', 0.0)*100:+.1f}pp, live={mw.get('delta_wr_given_live', 0.0)*100:+.1f}pp) "
                f"inst_dNLL={_fmw(mw.get('instant_delta_occ_nll'))} "
                f"post_dNLL={_fmw(mw.get('delta_post_wipe_occ_nll'))} "
                f"(win={_fmw(mw.get('delta_post_wipe_occ_nll_window'))})"
            )
    if "camping" in rep and isinstance(rep["camping"], dict):
        cp = rep["camping"]
        lines.append(
            f"  camping probe (N={cp.get('episodes_per_seat', 0)}/seat, diagnostic):"
        )
        for _mk, mv in (cp.get("per_map") or {}).items():
            base = mv["baseline"]
            ap = mv["auto_posture"]
            lr = ap["learner"]
            cs = lr.get("prone_hidden_causes", {})
            lines.append(
                f"    map {mv['map_id']} ({mv['map_name']}): WR {base['mean_win_rate']*100:.1f}%->"
                f"{ap['mean_win_rate']*100:.1f}% ({mv['wr_delta_pp']:+.1f}±{mv['wr_delta_se_pp']:.1f}pp) "
                f"ticks {base['mean_round_ticks']:.0f}->{ap['mean_round_ticks']:.0f} "
                f"prone={lr.get('prone_tick_frac', 0.0)*100:.2f}% "
                f"behind_cov={lr.get('prone_behind_low_cover_tick_frac', 0.0)*100:.2f}% "
                f"pk={lr.get('prone_gun_kills', 0)}/{lr.get('total_gun_kills', 0)} "
                f"phk={lr.get('prone_hidden_kills', 0)} "
                f"(cf={lr.get('prone_cf_hidden_kills', 0)}[lc={cs.get('low_cover', 0)},dc={cs.get('distance_conceal', 0)}] "
                f"fov={cs.get('out_of_fov', 0)} sw={cs.get('smoke_or_wall', 0)}) "
                f"bouts/r={lr.get('prone_bouts_per_round', 0.0):.2f}"
            )
    if "comms_study" in rep and isinstance(rep["comms_study"], dict):
        cs = rep["comms_study"]
        tel = cs.get("telemetry") or {}
        rfr = tel.get("request_followed_rate")
        rfr_s = f"{rfr*100:.1f}%" if isinstance(rfr, (int, float)) else "n/a"
        lines.append(
            f"  comms[{cs.get('bot', '?')}]: WR={cs.get('baseline_win_rate', 0.0)*100:.1f}% "
            f"calls/m={tel.get('calls_per_min', 0.0):.1f} "
            f"req/m={tel.get('calls_requested_per_min', 0.0):.1f} "
            f"occ={tel.get('net_occupancy_pct', 0.0):.1f}% "
            f"coll={tel.get('collision_loss_pct', 0.0):.1f}% "
            f"flank={tel.get('flank_kill_share', 0.0)*100:.1f}% "
            f"req_follow={rfr_s}(n={tel.get('requests_tracked', 0)})"
        )
        abl = cs.get("ablations") or {}
        if abl:
            parts = [
                f"{m}={v['delta_wr_vs_baseline']*100:+.1f}±{v.get('se', 0.0)*100:.1f}pp"
                for m, v in abl.items()
                if isinstance(v, dict) and "delta_wr_vs_baseline" in v
            ]
            if parts:
                lines.append("    comms_ablations(base-abl): " + " ".join(parts))
    if "nano" in rep:
        n = rep["nano"]
        lines.append(
            f"  nano: params={n['params']:,} (ref={n.get('expected_params_ref', n['params']):,}) "
            f"vq_radio={n.get('use_vq_radio', False)} voice_film={n.get('use_voice_film', False)} "
            f"(vf_bench={n.get('voice_film_active_bench', False)}) "
            f"cpu_b5={n['cpu_b5_median_ms']:.2f}ms (ok={n.get('passes_budget', n['params_ok'] and n['latency_ok'])})"
            + (
                f" e2e_p99={n['cpu_b5_e2e_p99_ms']:.2f}ms sensor_p99={n['cpu_b5_sensor_p99_ms']:.2f}ms "
                f"(ok={n['e2e_p99_ok']})"
                if n.get("sensor_timed")
                else ""
            )
        )
    return "\n".join(lines)


def resolve_eval_preset_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve ``--preset`` defaults while allowing explicit CLI overrides."""
    preset = getattr(args, "preset", None)
    if preset is None:
        defaults: dict[str, Any] = {
            "seed": SELECTION_SEED,
            "episodes": 128,
            "sections": DEFAULT_EVAL_SECTIONS,
            "save_paired_wins": True,
        }
    elif preset in EVAL_PRESETS:
        defaults = EVAL_PRESETS[preset]
    else:
        raise ValueError(f"Unknown eval preset: {preset!r}")

    resolved = argparse.Namespace(**vars(args))
    resolved.seed = defaults["seed"] if getattr(args, "seed", None) is None else int(args.seed)
    resolved.episodes = defaults["episodes"] if getattr(args, "episodes", None) is None else int(args.episodes)
    resolved.sections = defaults["sections"] if getattr(args, "sections", None) is None else str(args.sections)
    resolved.save_paired_wins = (
        defaults["save_paired_wins"]
        if getattr(args, "save_paired_wins", None) is None
        else bool(args.save_paired_wins)
    )
    return resolved


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TactiSwarm Phase 2 held-out evaluator")
    ap.add_argument("checkpoints", nargs="*", help="Checkpoint .pt files to evaluate")
    ap.add_argument(
        "--preset",
        choices=("screen", "confirm"),
        default=None,
        help="2-stage funnel preset: screen (seed=17,N=32,bots) or confirm (seed=23,N=64,bots+mask+jepa+critic+nano)",
    )
    ap.add_argument("--seed", type=int, default=None, help="17 = Selection, 23 = Report (default: 17)")
    ap.add_argument("--episodes", type=int, default=None, help="Episodes per seat per bot (one per env; default: 128)")
    ap.add_argument("--preset-episodes", type=int, default=64)
    ap.add_argument("--voice-n-envs", type=int, default=16)
    ap.add_argument("--voice-n-ticks", type=int, default=128)
    ap.add_argument("--voice-episodes", type=int, default=16)
    ap.add_argument("--strategy-episodes", type=int, default=None, help="Episodes per arm for --sections strategy (default: min(64, --episodes))")
    ap.add_argument("--memory-probe-episodes", type=int, default=32, help="Episodes for >10 s occlusion memory probe in --sections strategy")
    ap.add_argument("--memory-wipe-tick", type=int, default=120, help="Tick at which to wipe learner spatial memory in --sections memory_wipe (default: 120)")
    ap.add_argument("--spatial-episodes", type=int, default=None, help="Episodes per seat for --sections spatial (default: min(32, --episodes))")
    ap.add_argument("--spatial-bot-ref", action="store_true", help="Include tactical-vs-tactical bot_reference in --sections spatial")
    ap.add_argument(
        "--spatial-ghost-stride",
        type=int,
        default=2,
        help="Tick stride for belief_ghosts and occupancy_belief probes in --sections spatial (h_t_probe uses max(4, 2*stride); default: 2)",
    )
    ap.add_argument(
        "--no-spatial-probes",
        action="store_true",
        default=False,
        help="Skip belief_ghosts, occupancy_belief, and h_t_probe inside --sections spatial for faster nav-only sweeps (leaves snag, cover_guards, backpedal, doors, and per_map unchanged)",
    )
    ap.add_argument(
        "--ablate-nav-bfs",
        action="store_true",
        help="Diagnostic: mask oracle geodesic BFS channels (nav_obs[16,21]=1.0 TS_BFS_UNREACHABLE, [17:21,22:26]=0.0) for the neural learner (supports sections: bots, spatial, realism, aim)",
    )
    ap.add_argument(
        "--unknown-map",
        action="store_true",
        help="Opt-in KM-3 research mode (CS2-beacon variant): zero static_blueprint & spawn/site-radius match_brief slots, mask oracle BFS (nav_obs[16:26]), K6 site knowledge (nav_obs[28:32]), out-of-FOV/blind nav_obs[0:16], and so[30] (supports sections: bots, spatial, realism, aim)",
    )
    ap.add_argument("--sections", type=str, default=None, help=f"Comma-separated sections (default: {DEFAULT_EVAL_SECTIONS}; opt-in: critic,realism,strategy,spatial,memory_wipe,aim,aim_dual,cqb_dual,hard_cqb,h2h,jam,camping,comms)")
    ap.add_argument(
        "--comms-episodes",
        type=int,
        default=None,
        help="Episodes per seat for --sections comms (RFC §6.10 study, default: --episodes)",
    )
    ap.add_argument(
        "--comms-voice-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_COMMS_VOICE_ONLY (bit 28, disables automatic K2 contact sharing)",
    )
    ap.add_argument(
        "--auto-posture",
        action="store_true",
        default=False,
        help="Drive AI postures with viewer/auto_posture.py AutoPosture instinct during bots/h2h evals",
    )
    ap.add_argument(
        "--camping-episodes",
        type=int,
        default=None,
        help="Episodes per seat per map arm for --sections camping (default: min(32, --episodes))",
    )
    ap.add_argument(
        "--vs-checkpoint",
        action="append",
        default=None,
        help="Opponent checkpoint(s) for batched GPU AI-vs-AI head-to-head (repeatable or comma-separated; auto-enables h2h section)",
    )
    ap.add_argument(
        "--h2h-episodes",
        type=int,
        default=None,
        help="Episodes per seat per opponent checkpoint for --sections h2h (default: --episodes)",
    )
    ap.add_argument(
        "--seed-scheme",
        choices=("legacy", "pair_hash_v1"),
        default="legacy",
        help="Episode seeding scheme for h2h/CRN evals ('pair_hash_v1' enables order-independent seeds and enforces n %% len(pool) == 0)",
    )
    ap.add_argument(
        "--track-id",
        type=str,
        default=None,
        help="Optional track_id label passed into pair_hash_v1 seeding (default: era<N>_{std|rf_<hex>}/<ts>v<ts>/<map_pool>)",
    )
    ap.add_argument(
        "--ep-start",
        type=int,
        default=0,
        help="Starting episode index for pair_hash_v1 disjoint stage slicing (e.g. 0 screen, 18 confirm)",
    )
    ap.add_argument(
        "--skip-aux-diagnostics",
        action="store_true",
        help="Skip optional aim/HE/camping diagnostic collection during h2h eval for faster Elo sweeps",
    )
    ap.add_argument(
        "--jam-drop-prob",
        type=float,
        default=SENSOR_JAM_DEFAULT_P,
        help=(
            "CT-4 Sensor-Jammed Probe (--sections jam): per-tick probability of dropping each agent's "
            f"ray stem output and each visible-enemy/sound token (default: {SENSOR_JAM_DEFAULT_P})"
        ),
    )
    ap.add_argument(
        "--save-paired-wins",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Persist per-episode paired_wins arrays in vs_bots for CRN comparison",
    )
    ap.add_argument(
        "--gpu-lock",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Acquire exclusive GPU flock around evaluation",
    )
    ap.add_argument(
        "--gpu-lock-file",
        type=str,
        default=None,
        help="GPU lockfile path (default: $TACTISWARM_GPU_LOCK or ~/.cache/swe-compose-gpu.lock)",
    )
    ap.add_argument("--with-critic", action="store_true", help="Also evaluate CTDE critic explained variance")
    ap.add_argument("--bot-reference", action="store_true", help="Also evaluate scripted bots in the learner seat")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--map-pool", type=str, default="classic", choices=sorted(MAP_POOLS.keys()))
    ap.add_argument("--map-id", type=int, default=None)
    ap.add_argument(
        "--realism-rules",
        action="store_true",
        help="Enable TS_RULE_TACTICAL_REALISM (bit 12) on evaluation envs",
    )
    ap.add_argument(
        "--balanced-spawns",
        action="store_true",
        help="Enable TS_RULE_BALANCED_SPAWNS (bit 11) on evaluation envs",
    )
    ap.add_argument(
        "--live-swept-nav",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_LIVE_SWEPT_NAV (bit 15) on evaluation envs (default: auto from checkpoint train_config)",
    )
    ap.add_argument(
        "--smooth-nav",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_SMOOTH_NAV (bit 18) on evaluation envs (default: auto from checkpoint train_config)",
    )
    ap.add_argument(
        "--fine-aim",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_FINE_AIM (bit 19) on evaluation envs (default: auto from checkpoint num_aim_deltas / train_config)",
    )
    ap.add_argument(
        "--smoke-cqb-los",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_SMOKE_CQB_LOS (bit 21) optical-depth smoke chord LOS & tactile bump (default: auto from checkpoint train_config)",
    )
    ap.add_argument(
        "--ammo-cqb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_AMMO_CQB (bit 22) reserve ammo, sidearm pistol & CQB knife melee (default: auto from checkpoint train_config)",
    )
    ap.add_argument(
        "--dynamic-movement",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_DYNAMIC_MOVEMENT (bit 24, RFC #188) move-vs-shoot fire discipline (default: auto from checkpoint train_config)",
    )
    ap.add_argument(
        "--team-comms",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TS_RULE_TEAM_COMMS (bit 26, default: auto from checkpoint comms_trained; cleared for pre-comms checkpoints)",
    )
    ap.add_argument(
        "--he-grenades",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable TS_RULE_HE_GRENADES (bit 23) on evaluation envs (default: ON matching ts_default_mutator; pass --no-he-grenades to strip bit 23 for legacy A/B comparisons)",
    )
    ap.add_argument(
        "--legacy-defuse",
        action="store_true",
        help="Enable TS_RULE_LEGACY_DEFUSE (bit 17) to evaluate with legacy 12s fuse / 3s uncapped defuse",
    )
    ap.add_argument(
        "--legacy-acoustics",
        action="store_true",
        help="Enable TS_RULE_LEGACY_ACOUSTICS (bit 29) to restore unoccluded omnidirectional hearing through walls and closed doors",
    )
    ap.add_argument(
        "--legacy-flash",
        action="store_true",
        help="Enable TS_RULE_LEGACY_FLASH (bit 30) to restore flat 40t/18t flashbangs and binary 3.0m vision clamp",
    )
    ap.add_argument(
        "--bots",
        type=str,
        default=None,
        help="Comma-separated scripted opponents (default: rush,hold,tactical; supports adaptive)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature applied to policy logits before stance masking (default: 1.0)",
    )
    ap.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile agent.act via torch.compile (reusing TORCHINDUCTOR_CACHE_DIR) on CUDA",
    )
    ap.add_argument("--out", type=str, default=None, help="Write JSON report (list if several checkpoints)")
    return ap


def _parse_vs_checkpoints(raw: Sequence[str] | None) -> tuple[str, ...]:
    """Parse repeatable / comma-separated ``--vs-checkpoint`` CLI arguments."""
    if not raw:
        return ()
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip()
            if p:
                out.append(p)
    return tuple(out)


def _ensure_train_mirror_context() -> None:
    """Fail closed when invoked directly from the monorepo instead of the standalone train mirror."""
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / ".tactiswarm-train-mirror").is_file():
        return
    if not (repo_root / "tools" / "train_via_mirror.py").is_file():
        return
    if os.environ.get("TACTISWARM_ALLOW_DIRECT_TRAIN") == "1":
        sys.stderr.write(
            "[eval_v2] WARNING: TACTISWARM_ALLOW_DIRECT_TRAIN=1 bypassed standalone train mirror guard.\n"
        )
        return
    raise SystemExit(
        "Direct evaluation from this checkout is disabled so every run dogfoods the standalone "
        "training mirror.\n"
        "Run instead:\n"
        "  python tools/train_via_mirror.py eval -- <args...>\n"
        "(For unexported research-only probes, set TACTISWARM_ALLOW_DIRECT_TRAIN=1 explicitly.)"
    )


def main(*, _enforce_mirror: bool = False) -> None:
    ap = build_arg_parser()
    args = resolve_eval_preset_args(ap.parse_args())
    if int(args.spatial_ghost_stride) < 1:
        ap.error("--spatial-ghost-stride must be >= 1")
    if _enforce_mirror:
        _ensure_train_mirror_context()

    sections = tuple(s.strip() for s in args.sections.split(",") if s.strip())
    if args.with_critic and "critic" not in sections:
        sections = (*sections, "critic")
    vs_checkpoints = _parse_vs_checkpoints(getattr(args, "vs_checkpoint", None))
    if vs_checkpoints and "h2h" not in sections:
        sections = (*sections, "h2h")
    if "h2h" in sections and not vs_checkpoints:
        raise ValueError("Section 'h2h' requires --vs-checkpoint <path> (at least one opponent checkpoint)")
    if args.bots is not None:
        eval_bots = tuple(dict.fromkeys(b.strip().lower() for b in args.bots.split(",") if b.strip()))
        if not eval_bots:
            raise ValueError(f"--bots must list at least one valid bot; valid: {sorted(BOT_REGISTRY)}")
        unknown = [b for b in eval_bots if b not in BOT_REGISTRY]
        if unknown:
            raise ValueError(f"Unknown bot(s) {unknown}; valid: {sorted(BOT_REGISTRY)}")
    else:
        eval_bots = BOT_NAMES
    eval_rule_flags_or = (
        (RULE_TACTICAL_REALISM if args.realism_rules else 0)
        | (RULE_BALANCED_SPAWNS if args.balanced_spawns else 0)
        | (RULE_LIVE_SWEPT_NAV if args.live_swept_nav is True else 0)
        | (RULE_SMOOTH_NAV if args.smooth_nav is True else 0)
        | (RULE_FINE_AIM if args.fine_aim is True else 0)
        | (RULE_SMOKE_CQB_LOS if args.smoke_cqb_los is True else 0)
        | (RULE_AMMO_CQB if args.ammo_cqb is True else 0)
        | (RULE_DYNAMIC_MOVEMENT if args.dynamic_movement is True else 0)
        | (RULE_TEAM_COMMS if (args.team_comms is True or args.comms_voice_only) else 0)
        | (RULE_COMMS_VOICE_ONLY if args.comms_voice_only else 0)
        | (RULE_LEGACY_DEFUSE if args.legacy_defuse else 0)
        | (RULE_LEGACY_ACOUSTICS if args.legacy_acoustics else 0)
        | (RULE_LEGACY_FLASH if args.legacy_flash else 0)
    )
    eval_rule_flags_clear = int(RULE_HE_GRENADES) if args.he_grenades is False else 0
    _assert_no_human_cont_aim(eval_rule_flags_or)
    reports: list[dict[str, Any]] = []
    with gpu_lock(args.gpu_lock_file, enabled=bool(args.gpu_lock)):
        if args.bot_reference:
            dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
            ref = bot_reference(
                args.seed,
                args.episodes,
                dev,
                map_pool=args.map_pool,
                map_id=args.map_id,
                save_paired_wins=args.save_paired_wins,
                rule_flags_or=eval_rule_flags_or,
                rule_flags_clear=eval_rule_flags_clear,
                bots=eval_bots,
            )
            print(f"== scripted-bot reference (seed {args.seed}, N={args.episodes}/seat, pool={args.map_pool}, flags={eval_rule_flags_or})")
            for k, v in ref.items():
                print(f"  {k:8s} in learner seat: " + " ".join(f"vs {b}={v[b]*100:.1f}%" for b in eval_bots) + f" mean={v['mean_win_rate']*100:.1f}%")
            reports.append({"bot_reference": ref, "seed": args.seed, "episodes_per_seat": args.episodes})
        for ck in args.checkpoints:
            rep = evaluate_checkpoint(
                ck,
                seed=args.seed,
                n_episodes=args.episodes,
                device=args.device,
                sections=sections,
                preset_episodes=args.preset_episodes,
                voice_n_envs=args.voice_n_envs,
                voice_n_ticks=args.voice_n_ticks,
                voice_episodes=args.voice_episodes,
                strategy_episodes=args.strategy_episodes,
                memory_probe_episodes=args.memory_probe_episodes,
                memory_wipe_tick=args.memory_wipe_tick,
                spatial_episodes=args.spatial_episodes,
                spatial_bot_ref=bool(args.spatial_bot_ref),
                spatial_ghost_stride=int(args.spatial_ghost_stride),
                spatial_probes=not bool(args.no_spatial_probes),
                ablate_nav_bfs=bool(args.ablate_nav_bfs),
                unknown_map=bool(args.unknown_map),
                map_pool=args.map_pool,
                map_id=args.map_id,
                save_paired_wins=args.save_paired_wins,
                rule_flags_or=eval_rule_flags_or,
                rule_flags_clear=eval_rule_flags_clear,
                live_swept_nav=args.live_swept_nav,
                smooth_nav=args.smooth_nav,
                fine_aim=args.fine_aim,
                smoke_cqb_los=args.smoke_cqb_los,
                ammo_cqb=args.ammo_cqb,
                dynamic_movement=args.dynamic_movement,
                team_comms=args.team_comms,
                he_grenades=args.he_grenades,
                legacy_defuse=bool(args.legacy_defuse),
                legacy_acoustics=bool(args.legacy_acoustics),
                legacy_flash=bool(args.legacy_flash),
                temperature=float(args.temperature),
                bots=eval_bots,
                compile_agent=bool(args.compile),
                vs_checkpoints=vs_checkpoints,
                h2h_episodes=args.h2h_episodes,
                jam_drop_prob=float(args.jam_drop_prob),
                auto_posture=bool(args.auto_posture),
                camping_episodes=args.camping_episodes,
                comms_episodes=args.comms_episodes,
                seed_scheme=str(args.seed_scheme),
                track_id=args.track_id,
                ep_start=int(args.ep_start),
                skip_aux_diagnostics=bool(args.skip_aux_diagnostics),
            )
            print(format_report(rep), flush=True)
            reports.append(rep)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(reports if len(reports) != 1 else reports[0], indent=2))


if __name__ == "__main__":
    main(_enforce_mirror=True)
