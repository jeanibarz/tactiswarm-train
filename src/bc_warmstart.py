"""Behavior Cloning + 2-Round Online Shadow-Step DAgger Warm-Start for TactiSwarm 2D.

Pre-trains a ``TactiSwarmAgent`` policy (and optional Mini-JEPA dynamics + SIGReg +
Belief Ghost heads) from honest-view scripted squad teachers (``tactical`` + ``hold``)
before MAPPO self-play fine-tuning:
  - Round 0: Pure teacher demonstrations against a diverse scripted opponent mix.
  - Rounds 1..R (Online Shadow-Step DAgger): Student rolls out (deterministically by
    default via ``dagger_deterministic=True``) with live recurrent ``AgentState`` while
    matched shadow teachers relabel the exact same ``BatchObs`` before each simulator step
    (keeping bot stall/plan state aligned with student motion).
  - Strict action separation: ``prev_act_exec`` and JEPA dynamics consume executed
    actions while supervised CE targets come strictly from teacher labels.
  - Honest-view isolation: privileged ``global_state`` is only held transiently per
    chunk to pre-extract compact Belief Ghost targets and is never stored in the dataset
    or passed to ``agent``.
  - Fast eager bf16 training with zero ``torch.compile`` overhead and zero host syncs
    inside the minibatch optimization loop (except ``torch.unique`` when ``use_static_map_obs``
    is active, which deduplicates blueprint encodes per minibatch).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from contextlib import nullcontext
import dataclasses
import functools
import hashlib
import inspect
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Sequence
import uuid
import zipfile
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from sim.contract import (
    DEFAULT_RULE_FLAGS,
    DEFAULT_VISION_RANGE,
    GLOBAL_STATE_DIM,
    MAP_POOLS,
    MATCH_BRIEF_DIM,
    MAX_TOKENS,
    NAV_OBS_DIM,
    NUM_AIM_DELTAS,
    NUM_AIM_DELTAS_FINE,
    NUM_CALLOUT_ACTS,
    NUM_MOVE_DIRS,
    NUM_RAYS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_CQB,
    NUM_STANCE_ACTS_DYN,
    OBS_POS_SCALE,
    RAY_FEAT_DIM,
    RULE_AMMO_CQB,
    RULE_COMMS_VOICE_ONLY,
    RULE_DYNAMIC_MOVEMENT,
    RULE_BALANCED_SPAWNS,
    RULE_CARD_DIM,
    RULE_FINE_AIM,
    RULE_HE_GRENADES,
    RULE_LIVE_SWEPT_NAV,
    RULE_SMOKE_CQB_LOS,
    RULE_SMOOTH_NAV,
    RULE_TACTICAL_REALISM,
    RULE_TEAM_COMMS,
    SELF_OBS_DIM,
    SO_EVADE_KIND,
    SO_EVADE_TICKS,
    SO_POSTURE,
    TOKEN_DIM,
    BatchObs,
    encode_sim_move_dir,
    slice_batch_obs,
)
from sim.env import TactiSwarmVecEnv
from src.bots import ScriptedSquadBot, make_bot, world_to_ego_move_dir
from src.model import (
    ACTION_OH_DIM,
    STATIC_BP_CHANNELS,
    STATIC_BP_GRID,
    VALID_STATIC_MAP_POOL_MODES,
    AgentState,
    StaticBlueprintCache,
    TactiSwarmAgent,
    apply_callout_mask,
    apply_stance_mask,
    build_team_dynamic_overlay_grid,
    compute_call_listener_loss,
    compute_move_mask,
    compute_stance_mask,
    encode_factored_action,
    masked_categorical_entropy,
    save_checkpoint,
)


def masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    smoothing: float = 0.05,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-safe fp32 label-smoothed cross-entropy over valid discrete actions.

    When ``mask`` is provided, label smoothing is distributed strictly across valid
    actions, invalid logits receive exact zero gradient, and elements whose target is
    masked out return ``per_elem = 0.0`` and ``valid_tgt = False``.
    """
    n_classes = int(logits.shape[-1])
    eps = float(smoothing)
    device = logits.device
    tgt = targets.to(device=device, dtype=torch.long).clamp(0, n_classes - 1)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        logits_f = logits.float()
        one_hot = F.one_hot(tgt, n_classes).float()
        if mask is not None:
            m = mask.to(device=device, dtype=torch.bool)
            masked_logits = apply_stance_mask(logits_f, m)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            valid_tgt = m.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            n_valid = m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            q = torch.where(
                m,
                (1.0 - eps) * one_hot + (eps / n_valid),
                torch.zeros_like(one_hot),
            )
            per_elem = -torch.where(
                m,
                q * log_probs,
                torch.zeros_like(log_probs),
            ).sum(dim=-1)
            per_elem = torch.where(valid_tgt, per_elem, torch.zeros_like(per_elem))
        else:
            valid_tgt = torch.ones_like(tgt, dtype=torch.bool)
            log_probs = F.log_softmax(logits_f, dim=-1)
            q = (1.0 - eps) * one_hot + (eps / float(n_classes))
            per_elem = -(q * log_probs).sum(dim=-1)

        if class_weights is not None:
            w = class_weights.to(device=device, dtype=torch.float32)[tgt]
            per_elem = per_elem * w

    return per_elem, valid_tgt


def _default_round_step_fracs(dagger_rounds: int) -> tuple[float, ...]:
    if dagger_rounds <= 0:
        return (1.0,)
    if dagger_rounds == 1:
        return (0.75, 0.25)
    if dagger_rounds == 2:
        return (0.70, 0.15, 0.15)
    return (0.60, *(0.40 / float(dagger_rounds),) * dagger_rounds)


def _default_epochs_per_round(dagger_rounds: int) -> tuple[int, ...]:
    if dagger_rounds <= 0:
        return (20,)
    if dagger_rounds == 1:
        return (16, 12)
    if dagger_rounds == 2:
        return (14, 9, 10)
    return (14, *(9,) * dagger_rounds)


def _slice_batch_obs_honest(obs: BatchObs, sl: slice) -> BatchObs:
    """Create a zero-copy honest-view ``BatchObs`` slice (without ``global_state``)."""
    return slice_batch_obs(obs, sl, drop_global_state=True)


def _align_teacher_plan(
    bot: ScriptedSquadBot,
    sub_obs: BatchObs,
    team: int,
    team_size: int,
) -> None:
    """Align hidden teacher coin-flips to observable honest-view geometry so Round 0 and
    shadow-step DAgger never emit 180-degree contradictory labels from identical observations.

    - Both teams enable disciplined ``flash_safety=0.85`` to avoid self-blinding.
    - Site centers live on tile midpoints (``k + 0.5``), so ``np.floor`` recovers the exact
      integer tile coordinates without IEEE-754 half-to-even collapse or float32 boundary jitter.
    - Blue (attack, ``team == 0``) commits to the closer site when ``|da - db| > 0.08`` (preserving
      legacy unbalanced Map 0) and splits ~50/50 across Site A/B via a deterministic site-coord
      hash when near-equidistant under balanced spawns.
    - Red (defend, ``team == 1``) uses an independent bit of the same observable site-coord hash
      for balanced 3-2 Site A/B anchor coverage without colliding with Blue on balanced spawns.
    """
    if hasattr(bot, "_coach_axes") and isinstance(bot._coach_axes, dict):
        bot._coach_axes["flash_safety"] = 0.85
    sl_ag = slice(0, team_size) if team == 0 else slice(team_size, 2 * team_size)
    so = sub_obs.self_obs[:, sl_ag]  # [N, T, SELF_OBS_DIM]
    n_sub = so.shape[0]
    if getattr(bot, "_flank_sign", None) is None or bot._flank_sign.shape[0] != n_sub:
        bot._flank_sign = np.ones((n_sub,), dtype=np.float32)
    else:
        bot._flank_sign[:] = 1.0

    alive = (so[..., 8] > 0.5).astype(np.float32)
    denom = np.maximum(alive.sum(axis=1), 1.0)
    sa_x_mean = (((so[..., 0] + so[..., 17]) * 64.0) * alive).sum(axis=1) / denom
    sa_y_mean = (((so[..., 1] + so[..., 18]) * 64.0) * alive).sum(axis=1) / denom
    sb_x_mean = (((so[..., 0] + so[..., 20]) * 64.0) * alive).sum(axis=1) / denom
    sb_y_mean = (((so[..., 1] + so[..., 21]) * 64.0) * alive).sum(axis=1) / denom
    sax_i = np.floor(sa_x_mean).astype(np.int64)
    say_i = np.floor(sa_y_mean).astype(np.int64)
    sbx_i = np.floor(sb_x_mean).astype(np.int64)
    sby_i = np.floor(sb_y_mean).astype(np.int64)
    site_hash = (
        (sax_i * 73856093)
        ^ (say_i * 19349663)
        ^ (sbx_i * 83492791)
        ^ (sby_i * 2971215073)
    )

    if team == 0:
        da = (np.hypot(so[..., 17], so[..., 18]) * alive).sum(axis=1) / denom
        db = (np.hypot(so[..., 20], so[..., 21]) * alive).sum(axis=1) / denom
        b_parity = (site_hash >> 3) & 1
        bias = np.where(b_parity == 1, 0.08, -0.08).astype(np.float32)
        pref = (db < (da + bias)).astype(np.uint8)
        if getattr(bot, "_round_site_pref", None) is None or bot._round_site_pref.shape[0] != n_sub:
            bot._round_site_pref = pref
        else:
            bot._round_site_pref[:] = pref
    else:
        r_parity = ((site_hash >> 5) & 1).astype(np.uint8)
        if getattr(bot, "_round_site_pref", None) is None or bot._round_site_pref.shape[0] != n_sub:
            bot._round_site_pref = r_parity
        else:
            bot._round_site_pref[:] = r_parity


def _partition_bot_slices(
    start_env: int,
    count: int,
    mix: Sequence[tuple[str, float]],
    team_size: int,
    seed_base: int,
    *,
    use_nav_obs_avoid: bool = False,
    fine_aim: bool = False,
    ammo_cqb: bool = False,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> list[tuple[ScriptedSquadBot, slice]]:
    """Partition ``count`` contiguous env slots into fixed dedicated bot instances."""
    if count <= 0:
        return []
    entries = [(str(name), float(w)) for name, w in mix if float(w) > 0.0]
    if not entries:
        raise ValueError(f"Bot mix must contain at least one positive weight, got {mix!r}")

    total_w = sum(w for _, w in entries)
    raw = [count * (w / total_w) for _, w in entries]
    alloc = [int(math.floor(q)) for q in raw]
    rem = count - sum(alloc)
    if rem > 0:
        order = sorted(
            range(len(entries)),
            key=lambda i: (raw[i] - alloc[i], entries[i][1]),
            reverse=True,
        )
        for i in order[:rem]:
            alloc[i] += 1

    slices: list[tuple[ScriptedSquadBot, slice]] = []
    cur = start_env
    for idx, ((name, _), k) in enumerate(zip(entries, alloc)):
        if k <= 0:
            continue
        bot_kw: dict[str, Any] = {"seed": seed_base + idx}
        if use_nav_obs_avoid:
            bot_kw["use_nav_obs_avoid"] = True
        if fine_aim:
            bot_kw["fine_aim"] = True
        if ammo_cqb:
            bot_kw["ammo_cqb"] = True
        bot = make_bot(name, vision_range=vision_range, **bot_kw)
        bot.reset(n_envs=k, team_size=team_size)
        slices.append((bot, slice(cur, cur + k)))
        cur += k
    assert cur == start_env + count
    return slices


def _cosine_lr(step_idx: int, total_steps: int, lr_start: float, lr_end: float) -> float:
    if total_steps <= 1:
        return float(lr_start)
    frac = min(max(float(step_idx) / float(total_steps - 1), 0.0), 1.0)
    return float(lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac)))


# ---------------------------------------------------------------------------
# Content-Addressed BC Warm-Start Cache & Fast-BC Resolvers
# ---------------------------------------------------------------------------

BC_CACHE_SCHEMA_VERSION: int = 1

_REQUIRED_BC_SUMMARY_KEYS: tuple[str, ...] = (
    "bc_wall_sec",
    "bc_total_steps",
    "bc_loss",
    "bc_acc_move",
    "bc_acc_aim",
    "bc_acc_stance",
    "bc_masked_teacher_frac",
    "bc_rounds",
)


_BC_REPO_ROOT = Path(__file__).resolve().parent.parent
_BC_FINGERPRINT_FILES: tuple[str, ...] = (
    "src/bc_warmstart.py",
    "src/bots.py",
    "src/model.py",
    "sim/contract.py",
    "sim/env.py",
    "sim/tactiswarm_core.h",
    "sim/tactiswarm_comms.h",
    "sim/tactiswarm_core.c",
    *sorted(
        p.relative_to(_BC_REPO_ROOT).as_posix()
        for p in (_BC_REPO_ROOT / "sim").glob("core_*.inc")
    ),
)


def _estimate_bc_dataset_bytes(
    *,
    max_trajs: int,
    chunk_len: int,
    amp_enabled: bool,
    use_nav: bool,
    use_smap: bool,
    use_mb: bool,
    use_stance_mask: bool,
    num_stance_acts: int,
    move_mask_active: bool,
    clone_callouts: bool,
    num_callout_acts: int,
    use_jepa: bool,
    num_ghosts: int,
    st_pool_reserve_bytes: int = 0,
) -> int:
    """Compute exact byte size of BC dataset buffers (plus optional static-tiles pool allowance)."""
    obs_b = 2 if amp_enabled else 4
    steps = int(max_trajs) * int(chunk_len)
    per_step = (
        SELF_OBS_DIM * 4
        + NUM_RAYS * RAY_FEAT_DIM * obs_b
        + (NAV_OBS_DIM * obs_b if use_nav else 0)
        + (4 if use_smap else 0)
        + (MATCH_BRIEF_DIM * 4 if use_mb else 0)
        + MAX_TOKENS * TOKEN_DIM * obs_b
        + MAX_TOKENS
        + RULE_CARD_DIM * 4
        + (int(num_stance_acts) if use_stance_mask else 0)
        + (NUM_MOVE_DIRS if move_mask_active else 0)
        + 4
        + ACTION_OH_DIM * obs_b
        + 6
        + ((1 + int(num_callout_acts)) if clone_callouts else 0)
        + 3
        + (int(num_ghosts) * 5 if use_jepa else 0)
    )
    return steps * per_step + int(max_trajs) + (int(st_pool_reserve_bytes) if use_smap else 0)


@functools.lru_cache(maxsize=1)
def _bc_source_fingerprint() -> str:
    """Short 16-char SHA-256 over BC warmstart, scripted teacher, and sim contract/C core sources."""
    repo_root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel_path in _BC_FINGERPRINT_FILES:
        h.update(rel_path.encode("utf-8"))
        h.update(b"\x00")
        h.update((repo_root / rel_path).read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def resolve_bc_n_envs(
    n_envs: int,
    *,
    total_steps: int,
    chunk_len: int,
    device_type: str,
    bc_n_envs: int | None = None,
    team_size: int = 5,
) -> int:
    """Resolve effective BC collection env count (scales up on CUDA for large runs)."""
    if bc_n_envs is not None:
        val = int(bc_n_envs)
        if val <= 0:
            raise ValueError(f"bc_n_envs must be positive, got {bc_n_envs}")
        return val
    n_e = int(n_envs)
    if n_e <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    if str(device_type) == "cuda" and int(total_steps) >= 200_000:
        base = max(n_e, 256)
        max_safe = max(n_e, int(total_steps) // max(1, 6 * int(chunk_len) * int(team_size)))
        return min(base, max_safe)
    return n_e


def resolve_bc_minibatch_streams(device_type: str, minibatch_streams: int | None = None) -> int:
    """Resolve effective BC minibatch stream count (defaults to 160 to preserve full BC accuracy)."""
    del device_type
    if minibatch_streams is not None:
        val = int(minibatch_streams)
        if val <= 0:
            raise ValueError(f"minibatch_streams must be positive, got {minibatch_streams}")
        return val
    return 160


def resolve_bc_amp_mode(device: torch.device | str, use_amp: bool) -> str:
    """Resolve canonical BC precision mode string: ``'bf16'``, ``'fp16'``, or ``'fp32'``."""
    dev = torch.device(device)
    if bool(use_amp) and dev.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def resolve_bc_lr(
    minibatch_streams: int,
    lr: float | None = None,
    lr_final: float | None = None,
) -> tuple[float, float]:
    """Resolve effective ``(lr, lr_final)`` with capped sqrt-batch scaling when auto (``None``)."""
    mb = int(minibatch_streams)
    lr_scale = min(math.sqrt(max(1, mb) / 160.0), 1.75) if mb > 160 else 1.0
    lr_eff = float(lr) if lr is not None else float(3e-3 * lr_scale)
    lr_final_eff = float(lr_final) if lr_final is not None else float(1e-4 * lr_scale)
    return lr_eff, lr_final_eff


def _default_stance_class_weights(num_stance_acts: int) -> tuple[float, ...]:
    """Default BC stance class weights: 5 legacy, +MELEE/SWITCH (CQB), +EVADE (RFC #188, rare teacher label)."""
    if int(num_stance_acts) == int(NUM_STANCE_ACTS_DYN):
        return (1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.5, 2.0)
    if int(num_stance_acts) == int(NUM_STANCE_ACTS_CQB):
        return (1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.5)
    return (1.0, 1.0, 2.0, 1.0, 1.0)


def resolve_bc_num_stance_acts(raw_num_stance: int | None, *, ammo_cqb: bool, dynamic_movement: bool) -> int:
    """Resolve the BC ``--num-stance-acts``: default 8 with ammo-CQB + dynamic movement, 7 with ammo-CQB, else 5.

    7 and 8 need ``--ammo-cqb`` (MELEE / SWITCH); 8 also needs ``--dynamic-movement`` (EVADE, RFC #188).
    """
    if raw_num_stance is None:
        if ammo_cqb and dynamic_movement:
            return int(NUM_STANCE_ACTS_DYN)
        return int(NUM_STANCE_ACTS_CQB) if ammo_cqb else int(NUM_STANCE_ACTS)
    n = int(raw_num_stance)
    if n not in (int(NUM_STANCE_ACTS), int(NUM_STANCE_ACTS_CQB), int(NUM_STANCE_ACTS_DYN)):
        raise ValueError(f"--num-stance-acts must be 5, 7 or 8, got {n}")
    if n >= int(NUM_STANCE_ACTS_CQB) and not ammo_cqb:
        raise ValueError(f"--num-stance-acts {n} requires --ammo-cqb so sim enables TS_RULE_AMMO_CQB")
    if n == int(NUM_STANCE_ACTS_DYN) and not dynamic_movement:
        raise ValueError("--num-stance-acts 8 requires --dynamic-movement so sim enables TS_RULE_DYNAMIC_MOVEMENT")
    return n


def build_bc_cache_schema(
    agent: TactiSwarmAgent,
    *,
    preset_id: int,
    mutator_mix: bool,
    fixed_map_seed: int | None,
    map_pool: str,
    map_id: int | None,
    n_envs: int,
    chunk_len: int,
    total_steps: int,
    dagger_rounds: int,
    label_smoothing: float,
    use_jepa: bool,
    jepa_horizon: int,
    sigreg_weight: float,
    belief_weight: float,
    max_grad_norm: float,
    device_type: str,
    amp_mode: str,
    minibatch_streams: int | None = None,
    radio_anchor_hash: str | None = None,
    lr: float | None = None,
    lr_final: float | None = None,
    round_step_fracs: tuple[float, ...] | None = None,
    epochs_per_round: tuple[int, ...] | None = None,
    teacher_mix_blue: tuple[tuple[str, float], ...] = (("tactical", 1.0),),
    teacher_mix_red: tuple[tuple[str, float], ...] = (("hold", 0.50), ("tactical", 0.50)),
    opp_mix: tuple[tuple[str, float], ...] = (("tactical", 0.50), ("hold", 0.30), ("rush", 0.20)),
    stance_label_smoothing: float = 0.0,
    prev_act_dropout: float = 0.85,
    stance_class_weights: tuple[float, ...] | None = None,
    stance_loss_weight: float = 1.5,
    combat_tick_boost: float = 3.0,
    objective_tick_boost: float = 3.0,
    stagger_warmup_ticks: int = 256,
    dagger_deterministic: bool = True,
    jepa_coef: float = 0.15,
    burn_in_ticks: int = 8,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    teacher_nav_obs_avoid: bool = False,
    teacher_fine_aim: bool = False,
    teacher_ammo_cqb: bool = False,
) -> dict[str, Any]:
    """Build deterministic JSON-serializable schema capturing all BC-relevant config & source state."""
    agent_num_stance = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
    if bool(teacher_ammo_cqb) and agent_num_stance < NUM_STANCE_ACTS_CQB:
        raise ValueError(
            f"teacher_ammo_cqb=True requires agent.num_stance_acts >= {NUM_STANCE_ACTS_CQB}, got {agent_num_stance}"
        )
    if stance_class_weights is None:
        resolved_stance_weights: tuple[float, ...] = _default_stance_class_weights(agent_num_stance)
    else:
        resolved_stance_weights = tuple(float(x) for x in stance_class_weights)
    if len(resolved_stance_weights) != agent_num_stance:
        raise ValueError(
            f"stance_class_weights must have length {agent_num_stance}, got {len(resolved_stance_weights)}"
        )

    dagger_r = max(0, int(dagger_rounds))
    resolved_fracs = (
        _default_round_step_fracs(dagger_r)
        if round_step_fracs is None
        else tuple(float(x) for x in round_step_fracs)
    )
    resolved_epochs = (
        _default_epochs_per_round(dagger_r)
        if epochs_per_round is None
        else tuple(int(x) for x in epochs_per_round)
    )
    mb_eff = resolve_bc_minibatch_streams(device_type, minibatch_streams)
    lr_eff, lr_final_eff = resolve_bc_lr(mb_eff, lr, lr_final)
    use_j = bool(use_jepa)

    if radio_anchor_hash is not None:
        resolved_radio_hash: str | None = str(radio_anchor_hash)
    elif agent.use_vq_radio and agent.vq_radio is not None:
        cb_bytes = agent.vq_radio.codebook.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        resolved_radio_hash = hashlib.sha256(cb_bytes).hexdigest()[:16]
    else:
        resolved_radio_hash = None

    resolved_map_id = None if map_id is None else int(map_id)
    resolved_map_pool = None if resolved_map_id is not None else str(map_pool)
    resolved_map_pool_ids = (
        [resolved_map_id]
        if resolved_map_id is not None
        else [int(x) for x in MAP_POOLS[str(map_pool)]]
    )

    return {
        "schema_version": int(BC_CACHE_SCHEMA_VERSION),
        "source_fingerprint": _bc_source_fingerprint(),
        "contract": {
            "GLOBAL_STATE_DIM": int(GLOBAL_STATE_DIM),
            "MAX_TOKENS": int(MAX_TOKENS),
            "NUM_AIM_DELTAS": int(NUM_AIM_DELTAS),
            "NUM_MOVE_DIRS": int(NUM_MOVE_DIRS),
            "NUM_RAYS": int(NUM_RAYS),
            "NUM_STANCE_ACTS": int(NUM_STANCE_ACTS),
            "RAY_FEAT_DIM": int(RAY_FEAT_DIM),
            "RULE_CARD_DIM": int(RULE_CARD_DIM),
            "SELF_OBS_DIM": int(SELF_OBS_DIM),
            "TOKEN_DIM": int(TOKEN_DIM),
            "NAV_OBS_DIM": int(NAV_OBS_DIM),
        },
        "agent_config": agent.config_dict(),
        "ego_move_frame": bool(getattr(agent, "ego_move_frame", False)),
        "use_local_geo_skip": bool(getattr(agent, "use_local_geo_skip", False)),
        "use_dir_move_head": bool(getattr(agent, "use_dir_move_head", False)),
        "use_structured_rays": bool(getattr(agent, "use_structured_rays", False)),
        "use_callout_head": bool(getattr(agent, "use_callout_head", False)),
        "radio_anchor_hash": resolved_radio_hash,
        "preset_id": int(preset_id),
        "mutator_mix": bool(mutator_mix),
        "fixed_map_seed": None if fixed_map_seed is None else int(fixed_map_seed),
        "map_id": resolved_map_id,
        "map_pool": resolved_map_pool,
        "map_pool_ids": resolved_map_pool_ids,
        "rule_flags_or": int(rule_flags_or),
        **({"rule_flags_clear": int(rule_flags_clear)} if int(rule_flags_clear) else {}),
        "teacher_nav_obs_avoid": bool(teacher_nav_obs_avoid),
        "teacher_fine_aim": bool(teacher_fine_aim),
        "teacher_ammo_cqb": bool(teacher_ammo_cqb),
        "agent_num_stance_acts": int(agent_num_stance),
        "n_envs": int(n_envs),
        "chunk_len": int(chunk_len),
        "total_steps": int(total_steps),
        "dagger_rounds": int(dagger_r),
        "round_step_fracs": [float(x) for x in resolved_fracs],
        "epochs_per_round": [int(x) for x in resolved_epochs],
        "teacher_mix_blue": [[str(k), float(v)] for k, v in teacher_mix_blue],
        "teacher_mix_red": [[str(k), float(v)] for k, v in teacher_mix_red],
        "opp_mix": [[str(k), float(v)] for k, v in opp_mix],
        "minibatch_streams": int(mb_eff),
        "lr": float(lr_eff),
        "lr_final": float(lr_final_eff),
        "label_smoothing": float(label_smoothing),
        "stance_label_smoothing": float(stance_label_smoothing),
        "prev_act_dropout": float(prev_act_dropout),
        "stance_class_weights": [float(x) for x in resolved_stance_weights],
        "stance_loss_weight": float(stance_loss_weight),
        "combat_tick_boost": float(combat_tick_boost),
        "objective_tick_boost": float(objective_tick_boost),
        "stagger_warmup_ticks": int(stagger_warmup_ticks),
        "dagger_deterministic": bool(dagger_deterministic),
        "use_jepa": use_j,
        "jepa_coef": float(jepa_coef) if use_j else 0.0,
        "jepa_horizon": int(jepa_horizon) if use_j else 0,
        "sigreg_weight": float(sigreg_weight) if use_j else 0.0,
        "belief_weight": float(belief_weight) if use_j else 0.0,
        "burn_in_ticks": int(burn_in_ticks),
        "max_grad_norm": float(max_grad_norm),
        "device_type": str(device_type),
        "amp_mode": str(amp_mode),
    }


def compute_bc_cache_key(schema: dict[str, Any]) -> str:
    """Compute canonical 16-char SHA-256 cache key for a BC schema dict."""
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def bc_cache_path(cache_dir: str | Path, cache_key: str, seed: int) -> Path:
    """Return content-addressed BC cache file path ``<cache_dir>/<key>_s<seed>.pt``."""
    return Path(cache_dir) / f"{cache_key}_s{int(seed)}.pt"


def save_bc_cache(
    cache_path: str | Path,
    agent: TactiSwarmAgent,
    *,
    cache_key: str,
    schema: dict[str, Any],
    seed: int,
    bc_summary: dict[str, Any],
) -> None:
    """Atomically save a validated content-addressed BC warmstart cache artifact."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": int(BC_CACHE_SCHEMA_VERSION),
        "bc_cache_key": str(cache_key),
        "seed": int(seed),
        "bc_cache_schema": dict(schema),
        "agent_config": agent.config_dict(),
        "agent_state_dict": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
        "bc_summary": dict(bc_summary),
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


class _CorruptCacheError(ValueError):
    """Raised when a BC cache payload is structurally corrupt and safe to unlink."""


def _is_corrupt_archive_error(exc: BaseException) -> bool:
    """Return True only for file/archive corruption errors (never OOM, device, or config errors)."""
    if isinstance(exc, (EOFError, pickle.UnpicklingError, zipfile.BadZipFile, zlib.error)):
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", ())
    if isinstance(exc, RuntimeError) and not isinstance(exc, cuda_oom):
        msg = str(exc).lower()
        if any(tok in msg for tok in ("cuda", "out of memory", "device")):
            return False
        return any(
            tok in msg
            for tok in (
                "pytorchstreamreader",
                "zip archive",
                "central directory",
                "invalid load key",
                "unexpected end",
                "corrupt",
            )
        )
    return False


def load_bc_cache(
    cache_path: str | Path,
    agent: TactiSwarmAgent,
    *,
    expected_key: str,
    expected_seed: int,
    device: torch.device | str,
) -> dict[str, Any] | None:
    """Load and strictly validate a BC cache artifact into ``agent`` without partial mutation on error."""
    p = Path(cache_path)
    if not p.is_file():
        return None

    t0 = time.perf_counter()
    try:
        payload = torch.load(p, map_location=device, weights_only=False)
    except Exception as exc:
        if _is_corrupt_archive_error(exc):
            print(f"[bc_cache] WARNING: removing corrupt BC cache archive {p}: {exc}", file=sys.stderr)
            try:
                p.unlink()
            except OSError:
                pass
        else:
            print(
                f"[bc_cache] WARNING: could not load BC cache {p} (leaving file intact): {exc}",
                file=sys.stderr,
            )
        return None

    try:
        if not isinstance(payload, dict):
            raise _CorruptCacheError(f"Expected dict payload, got {type(payload).__name__}")

        sv = payload.get("schema_version")
        if isinstance(sv, bool) or sv != BC_CACHE_SCHEMA_VERSION:
            raise ValueError(f"schema_version mismatch: got {sv!r}, expected {BC_CACHE_SCHEMA_VERSION}")

        got_key = payload.get("bc_cache_key")
        if got_key != str(expected_key):
            raise ValueError(f"bc_cache_key mismatch: got {got_key!r}, expected {expected_key!r}")

        got_seed = payload.get("seed")
        if isinstance(got_seed, bool) or not isinstance(got_seed, int) or got_seed != int(expected_seed):
            raise ValueError(f"seed mismatch: got {got_seed!r}, expected {int(expected_seed)}")

        got_cfg = payload.get("agent_config")
        exp_cfg = agent.config_dict()
        if got_cfg != exp_cfg:
            raise ValueError("agent_config mismatch between cache artifact and target agent")

        sd = payload.get("agent_state_dict")
        if not isinstance(sd, dict):
            raise _CorruptCacheError(f"Expected dict agent_state_dict, got {type(sd).__name__}")

        expected_sd = agent.state_dict()
        if set(sd.keys()) != set(expected_sd.keys()):
            missing = sorted(set(expected_sd.keys()) - set(sd.keys()))
            extra = sorted(set(sd.keys()) - set(expected_sd.keys()))
            raise ValueError(f"agent_state_dict key mismatch (missing={missing[:4]}, extra={extra[:4]})")

        for k, exp_t in expected_sd.items():
            v = sd[k]
            if not isinstance(v, torch.Tensor):
                raise _CorruptCacheError(f"State entry {k!r} is not a Tensor")
            if tuple(v.shape) != tuple(exp_t.shape):
                raise ValueError(f"Shape mismatch for {k!r}: got {tuple(v.shape)}, expected {tuple(exp_t.shape)}")
            if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                raise _CorruptCacheError(f"Non-finite values in cached tensor {k!r}")

        orig_summary = payload.get("bc_summary")
        if not isinstance(orig_summary, dict):
            raise _CorruptCacheError(f"Expected dict bc_summary, got {type(orig_summary).__name__}")
        missing_summary = [k for k in _REQUIRED_BC_SUMMARY_KEYS if k not in orig_summary]
        if missing_summary:
            raise _CorruptCacheError(f"Missing required bc_summary keys: {missing_summary}")
        if not isinstance(orig_summary.get("bc_rounds"), list):
            raise _CorruptCacheError("bc_summary['bc_rounds'] must be a list")

        # All validations passed — only now mutate agent weights.
        agent.load_state_dict(sd, strict=True)
    except _CorruptCacheError as exc:
        print(f"[bc_cache] WARNING: removing malformed BC cache {p}: {exc}", file=sys.stderr)
        try:
            p.unlink()
        except OSError:
            pass
        return None
    except Exception as exc:
        print(
            f"[bc_cache] WARNING: ignoring incompatible/unloadable BC cache {p} (leaving file intact): {exc}",
            file=sys.stderr,
        )
        return None

    load_sec = time.perf_counter() - t0
    out_summary = dict(orig_summary)
    out_summary.update(
        {
            "bc_cache_hit": True,
            "bc_cache_enabled": True,
            "bc_cache_key": str(expected_key),
            "bc_cache_path": str(p),
            "bc_cache_schema_version": int(BC_CACHE_SCHEMA_VERSION),
            "bc_origin_wall_sec": float(orig_summary.get("bc_wall_sec", 0.0)),
            "bc_wall_sec": float(load_sec),
            "bc_stagger_sec": 0.0,
            "bc_collect_sec": 0.0,
            "bc_train_sec": 0.0,
        }
    )
    return out_summary


BC_UNSUPPORTED_AGENT_FLAGS: tuple[str, ...] = (
    "use_slam_obs",
    "use_spatial_mem",
    "use_revisit_mem",
    "use_grid_prop",
    "use_proprio_slip",
    "use_audio_stem",
    "use_pixel_stem",
    "use_macro_manager",
    "use_macro_radio",
    "use_vq_radio",
)


def run_bc_warmstart(
    agent: TactiSwarmAgent,
    *,
    total_steps: int = 500_000,
    device: torch.device | str = "cuda",
    seed: int = 42,
    preset_id: int = 0,
    mutator_mix: bool = False,
    fixed_map_seed: int | None = None,
    map_pool: str = "classic",
    map_id: int | None = None,
    n_envs: int = 64,
    chunk_len: int = 64,
    dagger_rounds: int = 2,
    round_step_fracs: tuple[float, ...] | None = None,
    teacher_mix: tuple[tuple[str, float], ...] | None = None,
    teacher_mix_blue: tuple[tuple[str, float], ...] = (("tactical", 1.0),),
    teacher_mix_red: tuple[tuple[str, float], ...] = (("hold", 0.50), ("tactical", 0.50)),
    opp_mix: tuple[tuple[str, float], ...] = (("tactical", 0.50), ("hold", 0.30), ("rush", 0.20)),
    epochs_per_round: tuple[int, ...] | None = None,
    minibatch_streams: int | None = None,
    lr: float | None = None,
    lr_final: float | None = None,
    label_smoothing: float = 0.005,
    stance_label_smoothing: float = 0.0,
    prev_act_dropout: float = 0.85,
    stance_class_weights: tuple[float, ...] | None = None,
    stance_loss_weight: float = 1.5,
    combat_tick_boost: float = 3.0,
    objective_tick_boost: float = 3.0,
    stagger_warmup_ticks: int = 256,
    dagger_deterministic: bool = True,
    use_jepa: bool | None = None,
    jepa_coef: float = 0.15,
    jepa_horizon: int = 3,
    sigreg_weight: float = 0.10,
    belief_weight: float = 0.25,
    burn_in_ticks: int = 8,
    use_amp: bool = True,
    max_grad_norm: float = 0.5,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    teacher_nav_obs_avoid: bool = False,
    teacher_fine_aim: bool = False,
    teacher_ammo_cqb: bool = False,
) -> dict[str, Any]:
    """Run BC + online shadow-step DAgger warm-start directly on ``agent`` in-place."""
    active_unsupported = [
        flag for flag in BC_UNSUPPORTED_AGENT_FLAGS if bool(getattr(agent, flag, False))
    ]
    if active_unsupported:
        raise ValueError(
            "run_bc_warmstart does not yet wire rollout/Phase-B support for agent flags: "
            + ", ".join(active_unsupported)
        )
    # Lazy import from src.train avoids any circular import when src.train imports this module.
    from src.train import (
        clip_disjoint_grad_norms_,
        extract_belief_ghost_targets,
        sample_mutator_spec,
        split_agent_param_groups,
    )

    t_wall_start = time.perf_counter()

    if n_envs <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be positive, got {chunk_len}")
    agent_num_stance = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS))
    if bool(teacher_ammo_cqb) and agent_num_stance < NUM_STANCE_ACTS_CQB:
        raise ValueError(
            f"teacher_ammo_cqb=True requires agent.num_stance_acts >= {NUM_STANCE_ACTS_CQB}, got {agent_num_stance}"
        )
    if stance_class_weights is None:
        resolved_stance_weights: tuple[float, ...] = _default_stance_class_weights(agent_num_stance)
    else:
        resolved_stance_weights = tuple(float(x) for x in stance_class_weights)
    if len(resolved_stance_weights) != agent_num_stance:
        raise ValueError(
            f"stance_class_weights must have length {agent_num_stance}, got {len(resolved_stance_weights)}"
        )

    dagger_r = max(0, int(dagger_rounds))
    n_rounds = dagger_r + 1

    fracs = _default_round_step_fracs(dagger_r) if round_step_fracs is None else tuple(float(x) for x in round_step_fracs)
    if len(fracs) != n_rounds:
        raise ValueError(
            f"round_step_fracs length ({len(fracs)}) must match dagger_rounds + 1 ({n_rounds})"
        )

    epochs_list = (
        _default_epochs_per_round(dagger_r)
        if epochs_per_round is None
        else tuple(int(x) for x in epochs_per_round)
    )
    if len(epochs_list) != n_rounds:
        raise ValueError(
            f"epochs_per_round length ({len(epochs_list)}) must match dagger_rounds + 1 ({n_rounds})"
        )

    dev = torch.device(device)
    was_training = agent.training
    agent.to(dev)

    mb_streams_eff = resolve_bc_minibatch_streams(dev.type, minibatch_streams)
    lr_eff, lr_final_eff = resolve_bc_lr(mb_streams_eff, lr, lr_final)

    amp_enabled = bool(use_amp) and (dev.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_enabled else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ds_obs_dtype = amp_dtype if amp_enabled else torch.float32

    use_jepa_eff = bool(agent.use_jepa) if use_jepa is None else bool(use_jepa)
    stance_w_t = torch.tensor(resolved_stance_weights, dtype=torch.float32, device=dev)

    bc_seed = int(seed) + 50_000
    rng = np.random.default_rng(bc_seed)

    map_kw: dict[str, Any] = {}
    if map_pool != "classic" or map_id is not None:
        map_kw["map_pool"] = map_pool
        map_kw["map_id"] = map_id
    if rule_flags_or:
        map_kw["rule_flags_or"] = int(rule_flags_or)
    if rule_flags_clear:
        map_kw["rule_flags_clear"] = int(rule_flags_clear)
    specs = [
        sample_mutator_spec(
            preset_id=preset_id,
            rng=rng,
            mutator_mix=mutator_mix,
            fixed_map_seed=fixed_map_seed,
            **map_kw,
        )
        for _ in range(n_envs)
    ]

    ego_move_active = bool(getattr(agent, "ego_move_frame", False))
    move_mask_active = bool(getattr(agent, "use_move_mask", False) and ego_move_active)
    use_nav = bool(
        getattr(agent, "use_nav_obs", False)
        or getattr(agent, "use_dir_move_head", False)
        or move_mask_active
    )
    agent_num_aim = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS))
    if bool(teacher_fine_aim) and agent_num_aim < NUM_AIM_DELTAS_FINE:
        raise ValueError(
            f"teacher_fine_aim=True requires agent.num_aim_deltas >= {NUM_AIM_DELTAS_FINE}, got {agent_num_aim}"
        )
    resolved_rule_flags = (int(DEFAULT_RULE_FLAGS) | int(rule_flags_or)) & ~int(rule_flags_clear)
    env_dyn_eff = bool(resolved_rule_flags & int(RULE_DYNAMIC_MOVEMENT))
    env_realism_eff = bool(resolved_rule_flags & int(RULE_TACTICAL_REALISM))
    use_smap = bool(
        getattr(agent, "use_static_map_obs", False)
        and getattr(agent, "static_map_encoder", None) is not None
    )
    use_mb = bool(
        getattr(agent, "use_match_brief", False)
        and getattr(agent, "match_brief_mlp", None) is not None
    )
    use_dmp = bool(
        getattr(agent, "use_dynamic_map_planner", False)
        and getattr(agent, "dynamic_map_planner", None) is not None
    )
    if use_dmp and not use_smap:
        raise ValueError("use_dynamic_map_planner=True requires use_static_map_obs=True")
    if use_dmp and (int(resolved_rule_flags) & int(RULE_COMMS_VOICE_ONLY)):
        raise ValueError(
            "use_dynamic_map_planner=True cannot run with TS_RULE_COMMS_VOICE_ONLY (bit 28 is not "
            "represented in rule_card[0..15])"
        )
    use_acm = bool(
        getattr(agent, "use_aim_comp_move", False)
        and getattr(agent, "aim_comp_move_proj", None) is not None
        and ego_move_active
        and use_nav
    )
    clone_callouts = bool(
        getattr(agent, "use_callout_head", False)
        and getattr(agent, "callout_head", None) is not None
        and (resolved_rule_flags & int(RULE_TEAM_COMMS)) != 0
    )
    agent_num_callout = int(getattr(agent, "num_callout_acts", NUM_CALLOUT_ACTS))
    prev_env_dyn = getattr(agent, "env_dynamic_movement", None)
    prev_env_realism = getattr(agent, "env_realism_rules", None)
    env = TactiSwarmVecEnv(
        n_envs=n_envs,
        preset_id=preset_id,
        seed=bc_seed,
        auto_reset=False,
        specs=specs,
        include_nav_obs=bool(use_nav or teacher_nav_obs_avoid),
        include_callout_mask=clone_callouts,
    )

    try:
        agent.env_dynamic_movement = env_dyn_eff
        agent.env_realism_rules = env_realism_eff
        team_size = env.team_size
        n_active = 2 * team_size
        half_envs = max(1, n_envs // 2)
        n_blue_envs = half_envs
        n_red_envs = n_envs - half_envs
        n_streams = n_envs * team_size
        n_b_streams = n_blue_envs * team_size

        total_chunks_target = max(1, math.ceil(max(1, int(total_steps)) / (chunk_len * n_streams)))
        chunks_per_round = [max(1, round(total_chunks_target * f)) for f in fracs]
        total_planned_chunks = sum(chunks_per_round)
        max_trajs = total_planned_chunks * n_streams

        # Plan exact total grad steps for smooth cosine LR schedule across the entire run.
        total_planned_grad_steps = 0
        cum_chunks_plan = 0
        for n_ch_r, n_ep_r in zip(chunks_per_round, epochs_list):
            cum_chunks_plan += n_ch_r
            n_traj_r = cum_chunks_plan * n_streams
            if use_dmp:
                mb_q_r = max(1, min(max(1, mb_streams_eff) // team_size, n_traj_r // team_size))
                mb_r = mb_q_r * team_size
            else:
                mb_r = min(max(1, mb_streams_eff), n_traj_r)
            total_planned_grad_steps += max(0, n_ep_r) * math.ceil(n_traj_r / mb_r)

        # Dedicated fixed contiguous bot slices (never shared across teams or resized).
        eff_t_blue = teacher_mix if teacher_mix is not None else teacher_mix_blue
        eff_t_red = teacher_mix if teacher_mix is not None else teacher_mix_red
        opp_ammo_cqb = bool(resolved_rule_flags & int(RULE_AMMO_CQB))
        raw_bc_vr = float(getattr(specs[0], "vision_range", DEFAULT_VISION_RANGE)) if specs else float(DEFAULT_VISION_RANGE)
        bc_vision_range = float(DEFAULT_VISION_RANGE) if raw_bc_vr <= 1.0 else raw_bc_vr
        teacher_blue_slices = _partition_bot_slices(
            0,
            n_blue_envs,
            eff_t_blue,
            team_size,
            bc_seed + 101,
            use_nav_obs_avoid=bool(teacher_nav_obs_avoid),
            fine_aim=bool(teacher_fine_aim),
            ammo_cqb=bool(teacher_ammo_cqb),
            vision_range=bc_vision_range,
        )
        opp_red_slices = _partition_bot_slices(
            0,
            n_blue_envs,
            opp_mix,
            team_size,
            bc_seed + 201,
            ammo_cqb=opp_ammo_cqb,
            vision_range=bc_vision_range,
        )
        teacher_red_slices = _partition_bot_slices(
            half_envs,
            n_red_envs,
            eff_t_red,
            team_size,
            bc_seed + 301,
            use_nav_obs_avoid=bool(teacher_nav_obs_avoid),
            fine_aim=bool(teacher_fine_aim),
            ammo_cqb=bool(teacher_ammo_cqb),
            vision_range=bc_vision_range,
        )
        opp_blue_slices = _partition_bot_slices(
            half_envs,
            n_red_envs,
            opp_mix,
            team_size,
            bc_seed + 401,
            ammo_cqb=opp_ammo_cqb,
            vision_range=bc_vision_range,
        )
        all_bot_slices = teacher_blue_slices + teacher_red_slices + opp_red_slices + opp_blue_slices

        stream_team_ids_np = np.empty((n_streams,), dtype=np.int64)
        stream_team_ids_np[:n_b_streams] = 0
        if n_red_envs > 0:
            stream_team_ids_np[n_b_streams:] = 1
        stream_team_ids_t = torch.from_numpy(stream_team_ids_np).to(dev)

        # Memory-compact dataset buffers, trajectory-major: (max_trajs, T, ...).
        # Keep dataset GPU-resident when CUDA has >= 2.5 GB free VRAM (~720 MB for 512k steps)
        # to eliminate ~30k CPU index_select + pageable H2D transfers (~3-4x faster BC training).
        ds_dev = torch.device("cpu")
        if dev.type == "cuda":
            est_bytes = _estimate_bc_dataset_bytes(
                max_trajs=max_trajs,
                chunk_len=chunk_len,
                amp_enabled=amp_enabled,
                use_nav=use_nav,
                use_smap=use_smap,
                use_mb=use_mb,
                use_stance_mask=bool(agent.use_stance_mask),
                num_stance_acts=agent_num_stance,
                move_mask_active=move_mask_active,
                clone_callouts=clone_callouts,
                num_callout_acts=agent_num_callout,
                use_jepa=use_jepa_eff,
                num_ghosts=int(agent.num_ghosts),
                st_pool_reserve_bytes=2 * int(n_envs) * 16_384,
            )
            headroom_bytes = 3_300_000_000 if use_dmp else 1_800_000_000
            try:
                free_vram, _ = torch.cuda.mem_get_info(dev)
                if free_vram > max(est_bytes + headroom_bytes, 2_500_000_000):
                    ds_dev = dev
            except Exception:
                ds_dev = torch.device("cpu")

        ds_self = torch.empty((max_trajs, chunk_len, SELF_OBS_DIM), dtype=torch.float32, device=ds_dev)
        ds_ray = torch.empty((max_trajs, chunk_len, NUM_RAYS, RAY_FEAT_DIM), dtype=ds_obs_dtype, device=ds_dev)
        ds_nav = (
            torch.empty((max_trajs, chunk_len, NAV_OBS_DIM), dtype=ds_obs_dtype, device=ds_dev)
            if use_nav
            else None
        )
        ds_st_idx = (
            torch.empty((max_trajs, chunk_len), dtype=torch.int32, device=ds_dev)
            if use_smap
            else None
        )
        ds_mb = (
            torch.empty((max_trajs, chunk_len, MATCH_BRIEF_DIM), dtype=torch.float32, device=ds_dev)
            if use_mb
            else None
        )
        st_pool_list: list[np.ndarray] = []
        st_pool_hash_to_slot: dict[tuple[bytes, float], int] = {}
        ed_pool_list: list[float] = []
        last_st_gen = np.full((n_envs,), -1, dtype=np.int64)
        last_st_slot = np.full((n_envs,), -1, dtype=np.int32)
        ds_st_pool: torch.Tensor | None = None
        ds_ed_pool: torch.Tensor | None = None
        ds_st_pool_len = 0
        dagger_bp_cache = StaticBlueprintCache() if use_smap else None
        all_env_ids_np = np.arange(n_envs, dtype=np.int64) if (use_smap or use_mb) else None
        all_teams_np = (
            np.where(all_env_ids_np < half_envs, 0, 1).astype(np.int64)
            if all_env_ids_np is not None
            else None
        )
        ds_tok = torch.empty((max_trajs, chunk_len, MAX_TOKENS, TOKEN_DIM), dtype=ds_obs_dtype, device=ds_dev)
        ds_tmask = torch.empty((max_trajs, chunk_len, MAX_TOKENS), dtype=torch.uint8, device=ds_dev)
        ds_rc = torch.empty((max_trajs, chunk_len, RULE_CARD_DIM), dtype=torch.float32, device=ds_dev)
        ds_sm = (
            torch.empty((max_trajs, chunk_len, agent_num_stance), dtype=torch.bool, device=ds_dev)
            if agent.use_stance_mask
            else None
        )
        ds_mm = (
            torch.empty((max_trajs, chunk_len, NUM_MOVE_DIRS), dtype=torch.bool, device=ds_dev)
            if move_mask_active
            else None
        )
        ds_tick_w = torch.empty((max_trajs, chunk_len), dtype=torch.float32, device=ds_dev)
        ds_prev_act_oh = torch.empty((max_trajs, chunk_len, ACTION_OH_DIM), dtype=ds_obs_dtype, device=ds_dev)
        # Packed actions: [exec_m, exec_a, exec_s, tgt_m, tgt_a, tgt_s]
        ds_acts = torch.empty((max_trajs, chunk_len, 6), dtype=torch.uint8, device=ds_dev)
        ds_callout_tgt = (
            torch.zeros((max_trajs, chunk_len), dtype=torch.uint8, device=ds_dev)
            if clone_callouts
            else None
        )
        ds_callout_mask = (
            torch.zeros((max_trajs, chunk_len, agent_num_callout), dtype=torch.bool, device=ds_dev)
            if clone_callouts
            else None
        )
        # Packed flags: [alive, done, done_prev]
        ds_flags = torch.empty((max_trajs, chunk_len, 3), dtype=torch.bool, device=ds_dev)
        ds_fresh = torch.empty((max_trajs,), dtype=torch.bool, device=ds_dev)
        ds_ghost_tgt = (
            torch.empty((max_trajs, chunk_len, agent.num_ghosts, 2), dtype=torch.float16, device=ds_dev)
            if use_jepa_eff
            else None
        )
        ds_ghost_val = (
            torch.empty((max_trajs, chunk_len, agent.num_ghosts), dtype=torch.bool, device=ds_dev)
            if use_jepa_eff
            else None
        )

        # Reusable per-chunk staging buffers (T, n_streams, ...) on CPU (fp32 avoids slow CPU fp16 casts).
        ch_self = np.empty((chunk_len, n_streams, SELF_OBS_DIM), dtype=np.float32)
        ch_ray = np.empty((chunk_len, n_streams, NUM_RAYS, RAY_FEAT_DIM), dtype=np.float32)
        ch_tok = np.empty((chunk_len, n_streams, MAX_TOKENS, TOKEN_DIM), dtype=np.float32)
        ch_tmask = np.empty((chunk_len, n_streams, MAX_TOKENS), dtype=np.uint8)
        ch_rc = np.empty((chunk_len, n_streams, RULE_CARD_DIM), dtype=np.float32)
        ch_nav = np.empty((chunk_len, n_streams, NAV_OBS_DIM), dtype=np.float32) if use_nav else None
        ch_st_idx = np.empty((chunk_len, n_streams), dtype=np.int32) if use_smap else None
        ch_mb = np.empty((chunk_len, n_streams, MATCH_BRIEF_DIM), dtype=np.float32) if use_mb else None
        ch_acts = np.empty((chunk_len, n_streams, 6), dtype=np.uint8)
        ch_callout_tgt = np.zeros((chunk_len, n_streams), dtype=np.uint8) if clone_callouts else None
        ch_callout_mask = (
            np.zeros((chunk_len, n_streams, agent_num_callout), dtype=bool)
            if clone_callouts
            else None
        )
        ch_flags = np.empty((chunk_len, n_streams, 3), dtype=bool)
        ch_prev_acts = np.empty((chunk_len, n_streams, 3), dtype=np.uint8)

        # Reusable per-tick rollout scratch buffers.
        tgt_m_t = np.empty((n_streams,), dtype=np.uint8)
        tgt_a_t = np.empty((n_streams,), dtype=np.uint8)
        tgt_s_t = np.empty((n_streams,), dtype=np.uint8)
        tgt_c_t = np.zeros((n_streams,), dtype=np.uint8) if clone_callouts else None
        world_tgt_m_t = np.empty((n_streams,), dtype=np.uint8) if ego_move_active else None
        move_full = np.zeros((n_envs, n_active), dtype=np.uint8)
        aim_full = np.full((n_envs, n_active), 3, dtype=np.uint8)
        act_full = np.zeros((n_envs, n_active), dtype=np.uint8)
        callout_full = np.zeros((n_envs, n_active), dtype=np.uint8) if clone_callouts else None
        bc_teacher_calls_total = 0
        bc_teacher_team_ticks = 0
        env_realism = np.array(
            [(int(s.rule_flags) & int(RULE_TACTICAL_REALISM)) != 0 for s in specs],
            dtype=bool,
        )
        env_dyn = np.array(
            [(int(s.rule_flags) & int(RULE_DYNAMIC_MOVEMENT)) != 0 for s in specs],
            dtype=bool,
        )

        # Optimizer & disjoint gradient clipping groups.
        use_fused = (dev.type == "cuda") and ("fused" in inspect.signature(torch.optim.Adam).parameters)
        adam_kwargs: dict[str, Any] = {"lr": float(lr_eff), "eps": 1e-5}
        if use_fused:
            adam_kwargs["fused"] = True
        optimizer = torch.optim.Adam(agent.parameters(), **adam_kwargs)
        core_params, jepa_params, radio_params = split_agent_param_groups(agent)
        clip_groups = [g for g in (core_params, jepa_params, radio_params) if g]

        burn_t_mask = (torch.arange(chunk_len, device=dev) < int(burn_in_ticks)).unsqueeze(1)
        use_burnin = int(burn_in_ticks) > 0 and chunk_len > int(burn_in_ticks)

        stagger_sec = 0.0
        total_collect_sec = 0.0
        total_train_sec = 0.0
        filled_chunks = 0
        grad_steps = 0
        last_lr = float(lr_eff)
        round_summaries: list[dict[str, Any]] = []
        final_metrics: dict[str, float] = {
            "bc_loss": 0.0,
            "bc_loss_move": 0.0,
            "bc_loss_aim": 0.0,
            "bc_loss_stance": 0.0,
            "bc_acc_move": 0.0,
            "bc_acc_aim": 0.0,
            "bc_acc_stance": 0.0,
            "bc_acc_fire": 0.0,
            "bc_acc_util": 0.0,
            "bc_ent_move": 0.0,
            "bc_ent_aim": 0.0,
            "bc_ent_stance": 0.0,
            "bc_jepa_loss": 0.0,
            "bc_jepa_sigreg": 0.0,
            "bc_jepa_belief": 0.0,
            "bc_masked_teacher_frac": 0.0,
        }

        def _extract_supervised_obs(obs_in: BatchObs, t_idx: int) -> None:
            ch_self[t_idx, :n_b_streams] = obs_in.self_obs[:half_envs, :team_size].reshape(n_b_streams, SELF_OBS_DIM)
            ch_ray[t_idx, :n_b_streams] = obs_in.ray_obs[:half_envs, :team_size].reshape(
                n_b_streams, NUM_RAYS, RAY_FEAT_DIM
            )
            ch_tok[t_idx, :n_b_streams] = obs_in.tokens[:half_envs, :team_size].reshape(
                n_b_streams, MAX_TOKENS, TOKEN_DIM
            )
            ch_tmask[t_idx, :n_b_streams] = obs_in.token_mask[:half_envs, :team_size].reshape(n_b_streams, MAX_TOKENS)
            if ch_nav is not None and obs_in.nav_obs is not None:
                ch_nav[t_idx, :n_b_streams] = obs_in.nav_obs[:half_envs, :team_size].reshape(n_b_streams, NAV_OBS_DIM)
            if n_red_envs > 0:
                n_r_streams = n_streams - n_b_streams
                ch_self[t_idx, n_b_streams:] = obs_in.self_obs[half_envs:, team_size:n_active].reshape(
                    n_r_streams, SELF_OBS_DIM
                )
                ch_ray[t_idx, n_b_streams:] = obs_in.ray_obs[half_envs:, team_size:n_active].reshape(
                    n_r_streams, NUM_RAYS, RAY_FEAT_DIM
                )
                ch_tok[t_idx, n_b_streams:] = obs_in.tokens[half_envs:, team_size:n_active].reshape(
                    n_r_streams, MAX_TOKENS, TOKEN_DIM
                )
                ch_tmask[t_idx, n_b_streams:] = obs_in.token_mask[half_envs:, team_size:n_active].reshape(
                    n_r_streams, MAX_TOKENS
                )
                if ch_nav is not None and obs_in.nav_obs is not None:
                    ch_nav[t_idx, n_b_streams:] = obs_in.nav_obs[half_envs:, team_size:n_active].reshape(
                        n_r_streams, NAV_OBS_DIM
                    )
            ch_rc[t_idx] = np.repeat(obs_in.rule_card, team_size, axis=0)
            if use_smap and ch_st_idx is not None:
                st_all = (
                    env.ensure_static_nav_cache()[0]
                    if hasattr(env, "ensure_static_nav_cache")
                    else env.get_static_tiles()
                )
                gens = getattr(env, "_static_tiles_gen", None)
                ed_all = getattr(env, "env_dims", None)
                if ed_all is None:
                    ed_all = getattr(obs_in, "env_dims", None)
                if gens is not None:
                    gens_np = np.asarray(gens, dtype=np.int64)
                    dirty = np.flatnonzero((last_st_slot < 0) | (gens_np != last_st_gen))
                else:
                    fallback_g = int(getattr(env, "static_tiles_version", 0))
                    dirty = np.flatnonzero((last_st_slot < 0) | (last_st_gen != fallback_g))
                for e_i in dirty.tolist():
                    arr_e = np.ascontiguousarray(st_all[e_i], dtype=np.uint8)
                    ed_val = float(ed_all[e_i]) if ed_all is not None else float(OBS_POS_SCALE)
                    dedup_key = (hashlib.blake2b(arr_e.tobytes(), digest_size=16).digest(), ed_val)
                    slot = st_pool_hash_to_slot.get(dedup_key)
                    if slot is None:
                        slot = len(st_pool_list)
                        st_pool_hash_to_slot[dedup_key] = slot
                        st_pool_list.append(arr_e.copy())
                        ed_pool_list.append(ed_val)
                    last_st_gen[e_i] = (
                        int(gens_np[e_i]) if gens is not None else int(getattr(env, "static_tiles_version", 0))
                    )
                    last_st_slot[e_i] = np.int32(slot)
                ch_st_idx[t_idx, :n_b_streams] = np.repeat(last_st_slot[:half_envs], team_size)
                if n_red_envs > 0:
                    ch_st_idx[t_idx, n_b_streams:] = np.repeat(last_st_slot[half_envs:], team_size)
            if use_mb and ch_mb is not None:
                mb_all = env.get_match_brief_base()
                ch_mb[t_idx, :n_b_streams] = np.repeat(
                    np.ascontiguousarray(mb_all[:half_envs, 0], dtype=np.float32), team_size, axis=0
                )
                if n_red_envs > 0:
                    ch_mb[t_idx, n_b_streams:] = np.repeat(
                        np.ascontiguousarray(mb_all[half_envs:, 1], dtype=np.float32), team_size, axis=0
                    )

        # Reset once at start and stagger env phases mildly across rounds by keeping live
        # episodes running seamlessly into DAgger rounds (avoiding tick-0 horizon starvation).
        init_round_specs = [
            sample_mutator_spec(
                preset_id=preset_id,
                rng=rng,
                mutator_mix=mutator_mix,
                fixed_map_seed=fixed_map_seed,
                **map_kw,
            )
            for _ in range(n_envs)
        ]
        obs = env.reset(specs=init_round_specs)
        env_realism[:] = [
            (int(s.rule_flags) & int(RULE_TACTICAL_REALISM)) != 0 for s in init_round_specs
        ]
        env_dyn[:] = [
            (int(s.rule_flags) & int(RULE_DYNAMIC_MOVEMENT)) != 0 for s in init_round_specs
        ]
        for bot, sl in all_bot_slices:
            bot.reset(n_envs=sl.stop - sl.start, team_size=team_size)
        cur_done_prev = np.ones((n_streams,), dtype=bool)
        cur_prev_m = np.zeros((n_streams,), dtype=np.uint8)
        cur_prev_a = np.zeros((n_streams,), dtype=np.uint8)
        cur_prev_s = np.zeros((n_streams,), dtype=np.uint8)

        # Pre-stagger env episode phases with fast teacher ticks so Round 0 and DAgger
        # immediately sample early, mid-round combat, plant, and post-plant retake states
        # simultaneously (avoiding tick-0 synchronization horizon starvation).
        t_stagger_start = time.perf_counter()
        n_stagger = int(stagger_warmup_ticks) if (n_envs >= 8 and int(total_steps) >= 50_000) else 0
        if n_stagger > 0:
            stagger_reset_tick = np.linspace(0, n_stagger - 1, n_envs, dtype=np.int64)
            stagger_ego_m = np.empty((n_streams,), dtype=np.uint8) if ego_move_active else None
            for t_w in range(n_stagger):
                is_last_stagger = t_w == (n_stagger - 1)
                for bot, sl in teacher_blue_slices:
                    sub_w = _slice_batch_obs_honest(obs, sl)
                    _align_teacher_plan(bot, sub_w, team=0, team_size=team_size)
                    bm, ba, bs = bot.act_batch(sub_w, team=0, team_size=team_size)
                    move_full[sl, :team_size] = bm
                    aim_full[sl, :team_size] = ba
                    act_full[sl, :team_size] = bs
                    if is_last_stagger and stagger_ego_m is not None:
                        sub_so = sub_w.self_obs[:, :team_size]
                        ego_bm = world_to_ego_move_dir(
                            bm,
                            sub_so[..., 4],
                            sub_so[..., 5],
                            ba,
                            stance_acts=bs,
                            stamina=sub_so[..., 7],
                            suppression=sub_so[..., 35],
                            realism=env_realism[sl, None],
                            dynamic_movement=env_dyn[sl, None],
                            posture=sub_so[..., SO_POSTURE],
                            evade_ticks=sub_so[..., SO_EVADE_TICKS],
                            evade_kind=sub_so[..., SO_EVADE_KIND],
                            fine_aim=bool(teacher_fine_aim or getattr(bot, "fine_aim", False)),
                        )
                        stagger_ego_m[sl.start * team_size : sl.stop * team_size] = ego_bm.reshape(-1)
                for bot, sl in teacher_red_slices:
                    sub_w = _slice_batch_obs_honest(obs, sl)
                    _align_teacher_plan(bot, sub_w, team=1, team_size=team_size)
                    bm, ba, bs = bot.act_batch(sub_w, team=1, team_size=team_size)
                    move_full[sl, team_size:n_active] = bm
                    aim_full[sl, team_size:n_active] = ba
                    act_full[sl, team_size:n_active] = bs
                    if is_last_stagger and stagger_ego_m is not None:
                        sub_so = sub_w.self_obs[:, team_size:n_active]
                        ego_bm = world_to_ego_move_dir(
                            bm,
                            sub_so[..., 4],
                            sub_so[..., 5],
                            ba,
                            stance_acts=bs,
                            stamina=sub_so[..., 7],
                            suppression=sub_so[..., 35],
                            realism=env_realism[sl, None],
                            dynamic_movement=env_dyn[sl, None],
                            posture=sub_so[..., SO_POSTURE],
                            evade_ticks=sub_so[..., SO_EVADE_TICKS],
                            evade_kind=sub_so[..., SO_EVADE_KIND],
                            fine_aim=bool(teacher_fine_aim or getattr(bot, "fine_aim", False)),
                        )
                        stagger_ego_m[sl.start * team_size : sl.stop * team_size] = ego_bm.reshape(-1)
                for bot, sl in opp_red_slices:
                    bm, ba, bs = bot.act_batch(_slice_batch_obs_honest(obs, sl), team=1, team_size=team_size)
                    move_full[sl, team_size:n_active] = bm
                    aim_full[sl, team_size:n_active] = ba
                    act_full[sl, team_size:n_active] = bs
                for bot, sl in opp_blue_slices:
                    bm, ba, bs = bot.act_batch(_slice_batch_obs_honest(obs, sl), team=0, team_size=team_size)
                    move_full[sl, :team_size] = bm
                    aim_full[sl, :team_size] = ba
                    act_full[sl, :team_size] = bs
                obs, _rw, d_w = env.step(move_full, aim_full, act_full, auto_reset=False)
                rst_w = np.asarray(d_w, dtype=bool).reshape(n_envs) | (stagger_reset_tick == t_w)
                if rst_w.any():
                    for bot, sl in all_bot_slices:
                        if rst_w[sl].any():
                            bot.reset_envs(rst_w[sl])
                    for idx in np.flatnonzero(rst_w):
                        new_spec = sample_mutator_spec(
                            preset_id=preset_id,
                            rng=rng,
                            mutator_mix=mutator_mix,
                            fixed_map_seed=fixed_map_seed,
                            **map_kw,
                        )
                        env._specs[int(idx)] = new_spec
                        env_realism[int(idx)] = (int(new_spec.rule_flags) & int(RULE_TACTICAL_REALISM)) != 0
                        env_dyn[int(idx)] = (int(new_spec.rule_flags) & int(RULE_DYNAMIC_MOVEMENT)) != 0
                    obs = env.reset(reset_mask=rst_w.astype(np.uint8))
                if is_last_stagger:
                    done_st_w = np.repeat(rst_w, team_size)
                    cur_done_prev = done_st_w
                    if stagger_ego_m is not None:
                        ex_m_w = stagger_ego_m
                    else:
                        ex_m_w = np.concatenate(
                            [move_full[:half_envs, :team_size].reshape(-1)]
                            + ([move_full[half_envs:, team_size:n_active].reshape(-1)] if n_red_envs > 0 else [])
                        )
                    ex_a_w = np.concatenate(
                        [aim_full[:half_envs, :team_size].reshape(-1)]
                        + ([aim_full[half_envs:, team_size:n_active].reshape(-1)] if n_red_envs > 0 else [])
                    )
                    ex_s_w = np.concatenate(
                        [act_full[:half_envs, :team_size].reshape(-1)]
                        + ([act_full[half_envs:, team_size:n_active].reshape(-1)] if n_red_envs > 0 else [])
                    )
                    cur_prev_m = np.where(done_st_w, np.uint8(0), ex_m_w)
                    cur_prev_a = np.where(done_st_w, np.uint8(0), ex_a_w)
                    cur_prev_s = np.where(done_st_w, np.uint8(0), ex_s_w)
        stagger_sec = time.perf_counter() - t_stagger_start

        for r in range(n_rounds):
            n_chunks_r = chunks_per_round[r]
            n_epochs_r = epochs_list[r]
            is_dagger = r >= 1

            # --- Phase A: Collect n_chunks_r chunks (Pure Teacher or Shadow-Step DAgger) ---
            t_col_start = time.perf_counter()

            # Continue live episodes seamlessly into DAgger so student rollouts immediately
            # cover mid-round combat, plants, and post-plant retakes instead of only ticks 0..320.
            student_state: AgentState | None = (
                agent.init_state(n_streams, device=dev, dtype=torch.float32) if is_dagger else None
            )
            if is_dagger:
                agent.eval()
                if dagger_bp_cache is not None:
                    # Weights updated in the previous round's Phase B; re-encode fresh blueprints.
                    dagger_bp_cache.clear()

            for _ in range(n_chunks_r):
                gs_env_tmp = (
                    np.empty((chunk_len, n_envs, GLOBAL_STATE_DIM), dtype=np.float32)
                    if use_jepa_eff
                    else None
                )
                chunk_fresh_np = cur_done_prev.copy()

                for t in range(chunk_len):
                    _extract_supervised_obs(obs, t)

                    ch_flags[t, :, 0] = ch_self[t, :, 8] > 0.5
                    ch_flags[t, :, 2] = cur_done_prev
                    ch_prev_acts[t, :, 0] = cur_prev_m
                    ch_prev_acts[t, :, 1] = cur_prev_a
                    ch_prev_acts[t, :, 2] = cur_prev_s
                    if gs_env_tmp is not None:
                        gs_env_tmp[t] = obs.global_state

                    # 1. Shadow teacher actions on the EXACT SAME BatchObs before env.step.
                    for bot, sl in teacher_blue_slices:
                        sub_o = _slice_batch_obs_honest(obs, sl)
                        _align_teacher_plan(bot, sub_o, team=0, team_size=team_size)
                        bm, ba, bs = bot.act_batch(sub_o, team=0, team_size=team_size)
                        s0 = sl.start * team_size
                        s1 = sl.stop * team_size
                        if ego_move_active:
                            assert world_tgt_m_t is not None
                            world_tgt_m_t[s0:s1] = bm.reshape(-1)
                            sub_so = sub_o.self_obs[:, :team_size]
                            ego_bm = world_to_ego_move_dir(
                                bm,
                                sub_so[..., 4],
                                sub_so[..., 5],
                                ba,
                                stance_acts=bs,
                                stamina=sub_so[..., 7],
                                suppression=sub_so[..., 35],
                                realism=env_realism[sl, None],
                                dynamic_movement=env_dyn[sl, None],
                                posture=sub_so[..., SO_POSTURE],
                                evade_ticks=sub_so[..., SO_EVADE_TICKS],
                                evade_kind=sub_so[..., SO_EVADE_KIND],
                                fine_aim=bool(teacher_fine_aim or getattr(bot, "fine_aim", False)),
                            )
                            tgt_m_t[s0:s1] = ego_bm.reshape(-1)
                        else:
                            tgt_m_t[s0:s1] = bm.reshape(-1)
                        tgt_a_t[s0:s1] = ba.reshape(-1)
                        tgt_s_t[s0:s1] = bs.reshape(-1)
                        if clone_callouts and tgt_c_t is not None:
                            lc = bot.last_callouts
                            tgt_c_t[s0:s1] = (
                                lc.reshape(-1) if lc is not None else np.uint8(0)
                            )
                    for bot, sl in teacher_red_slices:
                        sub_o = _slice_batch_obs_honest(obs, sl)
                        _align_teacher_plan(bot, sub_o, team=1, team_size=team_size)
                        bm, ba, bs = bot.act_batch(sub_o, team=1, team_size=team_size)
                        s0 = sl.start * team_size
                        s1 = sl.stop * team_size
                        if ego_move_active:
                            assert world_tgt_m_t is not None
                            world_tgt_m_t[s0:s1] = bm.reshape(-1)
                            sub_so = sub_o.self_obs[:, team_size:n_active]
                            ego_bm = world_to_ego_move_dir(
                                bm,
                                sub_so[..., 4],
                                sub_so[..., 5],
                                ba,
                                stance_acts=bs,
                                stamina=sub_so[..., 7],
                                suppression=sub_so[..., 35],
                                realism=env_realism[sl, None],
                                dynamic_movement=env_dyn[sl, None],
                                posture=sub_so[..., SO_POSTURE],
                                evade_ticks=sub_so[..., SO_EVADE_TICKS],
                                evade_kind=sub_so[..., SO_EVADE_KIND],
                                fine_aim=bool(teacher_fine_aim or getattr(bot, "fine_aim", False)),
                            )
                            tgt_m_t[s0:s1] = ego_bm.reshape(-1)
                        else:
                            tgt_m_t[s0:s1] = bm.reshape(-1)
                        tgt_a_t[s0:s1] = ba.reshape(-1)
                        tgt_s_t[s0:s1] = bs.reshape(-1)
                        if clone_callouts and tgt_c_t is not None:
                            lc = bot.last_callouts
                            tgt_c_t[s0:s1] = (
                                lc.reshape(-1) if lc is not None else np.uint8(0)
                            )

                    ch_acts[t, :, 3] = tgt_m_t
                    ch_acts[t, :, 4] = tgt_a_t
                    ch_acts[t, :, 5] = tgt_s_t
                    if (
                        clone_callouts
                        and tgt_c_t is not None
                        and ch_callout_tgt is not None
                        and ch_callout_mask is not None
                    ):
                        ch_callout_tgt[t] = tgt_c_t
                        if obs.callout_mask is not None:
                            ch_callout_mask[t, :n_b_streams] = obs.callout_mask[
                                :half_envs, :team_size, :agent_num_callout
                            ].reshape(n_b_streams, agent_num_callout).astype(bool, copy=False)
                            if n_red_envs > 0:
                                ch_callout_mask[t, n_b_streams:] = obs.callout_mask[
                                    half_envs:, team_size:n_active, :agent_num_callout
                                ].reshape(n_streams - n_b_streams, agent_num_callout).astype(bool, copy=False)
                        else:
                            ch_callout_mask[t] = False
                            ch_callout_mask[t, :, 0] = True
                        bc_teacher_calls_total += int((tgt_c_t > 0).sum())
                        bc_teacher_team_ticks += int(n_envs)

                    # 2. Executed supervised actions (Teacher in Round 0, Student in DAgger >= 1).
                    if is_dagger:
                        assert student_state is not None
                        with torch.inference_mode():
                            so_t = torch.from_numpy(ch_self[t]).to(dev, non_blocking=True)
                            ro_t = torch.from_numpy(ch_ray[t]).to(dev, non_blocking=True)
                            tk_t = torch.from_numpy(ch_tok[t]).to(dev, non_blocking=True)
                            tm_t = torch.from_numpy(ch_tmask[t]).to(dev, non_blocking=True)
                            rc_t = torch.from_numpy(ch_rc[t]).to(dev, non_blocking=True)
                            nav_t = (
                                torch.from_numpy(ch_nav[t]).to(dev, non_blocking=True)
                                if ch_nav is not None
                                else None
                            )
                            act_km_kw: dict[str, Any] = {}
                            if use_smap and dagger_bp_cache is not None and all_env_ids_np is not None and all_teams_np is not None:
                                bp_ev = dagger_bp_cache.get_batch(
                                    agent, env, all_env_ids_np, all_teams_np, device=dev
                                )
                                act_km_kw["static_blueprint"] = (
                                    bp_ev.unsqueeze(1)
                                    .expand(n_envs, team_size, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
                                    .reshape(n_streams, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
                                    .contiguous()
                                )
                                ed_all_d = getattr(env, "env_dims", None)
                                if ed_all_d is None:
                                    ed_all_d = getattr(obs, "env_dims", None)
                                if ed_all_d is not None:
                                    if isinstance(ed_all_d, torch.Tensor):
                                        act_km_kw["env_dims"] = (
                                            ed_all_d.detach()
                                            .to(device=dev, dtype=torch.float32)
                                            .repeat_interleave(team_size)
                                        )
                                    else:
                                        act_km_kw["env_dims"] = torch.from_numpy(
                                            np.repeat(np.asarray(ed_all_d, dtype=np.float32), team_size)
                                        ).to(dev, non_blocking=True)
                            if use_mb and ch_mb is not None:
                                act_km_kw["match_brief_base"] = torch.from_numpy(ch_mb[t]).to(
                                    dev, non_blocking=True
                                )
                            with amp_ctx:
                                out = agent.act(
                                    so_t,
                                    ro_t,
                                    tk_t,
                                    tm_t,
                                    rc_t,
                                    state=student_state,
                                    deterministic=bool(dagger_deterministic),
                                    return_beliefs=False,
                                    nav_obs=nav_t,
                                    team_size=team_size,
                                    callout_mask=(
                                        torch.from_numpy(ch_callout_mask[t]).to(dev, non_blocking=True)
                                        if (clone_callouts and ch_callout_mask is not None)
                                        else None
                                    ),
                                    **act_km_kw,
                                )
                            ns = out["state"]
                            student_state = dataclasses.replace(
                                ns,
                                h_phys=ns.h_phys.float(),
                                h_social=ns.h_social.float(),
                                prev_h=ns.prev_h.float(),
                                prev_act=ns.prev_act.float(),
                                h_macro=ns.h_macro.float() if ns.h_macro is not None else None,
                            )
                            acts_np = (
                                torch.stack(
                                    [out["move_dir"], out["aim_delta"], out["stance_act"]],
                                    dim=-1,
                                )
                                .to(torch.uint8)
                                .cpu()
                                .numpy()
                            )
                        exec_m_t = acts_np[:, 0]
                        exec_a_t = acts_np[:, 1]
                        exec_s_t = acts_np[:, 2]
                        exec_c_t = (
                            out["callout_act"].to(torch.uint8).cpu().numpy()
                            if (clone_callouts and "callout_act" in out)
                            else None
                        )
                        sim_exec_m_t = (
                            encode_sim_move_dir(exec_m_t, True) if ego_move_active else exec_m_t
                        )
                    else:
                        exec_m_t = tgt_m_t
                        exec_a_t = tgt_a_t
                        exec_s_t = tgt_s_t
                        exec_c_t = tgt_c_t if clone_callouts else None
                        sim_exec_m_t = (
                            world_tgt_m_t if (ego_move_active and world_tgt_m_t is not None) else exec_m_t
                        )

                    ch_acts[t, :, 0] = exec_m_t
                    ch_acts[t, :, 1] = exec_a_t
                    ch_acts[t, :, 2] = exec_s_t

                    # 3. Assemble full-env actions (supervised executed side + fixed opponent slices).
                    move_full[:half_envs, :team_size] = sim_exec_m_t[:n_b_streams].reshape(half_envs, team_size)
                    aim_full[:half_envs, :team_size] = exec_a_t[:n_b_streams].reshape(half_envs, team_size)
                    act_full[:half_envs, :team_size] = exec_s_t[:n_b_streams].reshape(half_envs, team_size)
                    if clone_callouts and callout_full is not None and exec_c_t is not None:
                        callout_full[:half_envs, :team_size] = exec_c_t[:n_b_streams].reshape(half_envs, team_size)
                    if n_red_envs > 0:
                        move_full[half_envs:, team_size:n_active] = sim_exec_m_t[n_b_streams:].reshape(
                            n_red_envs, team_size
                        )
                        aim_full[half_envs:, team_size:n_active] = exec_a_t[n_b_streams:].reshape(
                            n_red_envs, team_size
                        )
                        act_full[half_envs:, team_size:n_active] = exec_s_t[n_b_streams:].reshape(
                            n_red_envs, team_size
                        )
                        if clone_callouts and callout_full is not None and exec_c_t is not None:
                            callout_full[half_envs:, team_size:n_active] = exec_c_t[n_b_streams:].reshape(
                                n_red_envs, team_size
                            )

                    for bot, sl in opp_red_slices:
                        bm, ba, bs = bot.act_batch(_slice_batch_obs_honest(obs, sl), team=1, team_size=team_size)
                        move_full[sl, team_size:n_active] = bm
                        aim_full[sl, team_size:n_active] = ba
                        act_full[sl, team_size:n_active] = bs
                        if clone_callouts and callout_full is not None:
                            callout_full[sl, team_size:n_active] = (
                                bot.last_callouts if bot.last_callouts is not None else 0
                            )
                    for bot, sl in opp_blue_slices:
                        bm, ba, bs = bot.act_batch(_slice_batch_obs_honest(obs, sl), team=0, team_size=team_size)
                        move_full[sl, :team_size] = bm
                        aim_full[sl, :team_size] = ba
                        act_full[sl, :team_size] = bs
                        if clone_callouts and callout_full is not None:
                            callout_full[sl, :team_size] = (
                                bot.last_callouts if bot.last_callouts is not None else 0
                            )

                    # 4. Step simulator & atomically reset finished episodes across env, student, and bots.
                    if clone_callouts and callout_full is not None:
                        next_obs, _rew, dones_u8 = env.step(
                            move_full, aim_full, act_full, callouts=callout_full, auto_reset=False
                        )
                    else:
                        next_obs, _rew, dones_u8 = env.step(move_full, aim_full, act_full, auto_reset=False)
                    dones_bool = np.asarray(dones_u8, dtype=bool).reshape(n_envs)
                    done_streams = np.repeat(dones_bool, team_size)
                    ch_flags[t, :, 1] = done_streams

                    cur_done_prev = done_streams
                    cur_prev_m = np.where(done_streams, np.uint8(0), exec_m_t)
                    cur_prev_a = np.where(done_streams, np.uint8(0), exec_a_t)
                    cur_prev_s = np.where(done_streams, np.uint8(0), exec_s_t)

                    if dones_bool.any():
                        if student_state is not None:
                            done_streams_t = torch.from_numpy(done_streams).to(dev)
                            student_state = student_state.reset_where(done_streams_t)
                        for bot, sl in all_bot_slices:
                            if dones_bool[sl].any():
                                bot.reset_envs(dones_bool[sl])
                        for idx in np.flatnonzero(dones_bool):
                            new_spec = sample_mutator_spec(
                                preset_id=preset_id,
                                rng=rng,
                                mutator_mix=mutator_mix,
                                fixed_map_seed=fixed_map_seed,
                                **map_kw,
                            )
                            env._specs[int(idx)] = new_spec
                            env_realism[int(idx)] = (int(new_spec.rule_flags) & int(RULE_TACTICAL_REALISM)) != 0
                            env_dyn[int(idx)] = (int(new_spec.rule_flags) & int(RULE_DYNAMIC_MOVEMENT)) != 0
                        next_obs = env.reset(reset_mask=dones_u8)

                    obs = next_obs

                # Commit chunk into trajectory-major storage [tr0:tr1, T, ...].
                # Transfer contiguous CPU chunk buffers to dev once and precompute static
                # per-chunk tensors (stance mask, tick weights, prev_act_oh, belief ghosts).
                tr0 = filled_chunks * n_streams
                tr1 = tr0 + n_streams
                with torch.no_grad():
                    so_ch_t = torch.from_numpy(ch_self).to(dev, non_blocking=True)
                    ro_ch_t = torch.from_numpy(ch_ray).to(dev, non_blocking=True)
                    nav_ch_t = (
                        torch.from_numpy(ch_nav).to(dev, non_blocking=True)
                        if ch_nav is not None
                        else None
                    )
                    tk_ch_t = torch.from_numpy(ch_tok).to(dev, non_blocking=True)
                    tm_ch_t = torch.from_numpy(ch_tmask).to(dev, non_blocking=True)
                    rc_ch_t = torch.from_numpy(ch_rc).to(dev, non_blocking=True)
                    acts_ch_t = torch.from_numpy(ch_acts).to(dev, non_blocking=True)
                    flags_ch_t = torch.from_numpy(ch_flags).to(dev, non_blocking=True)
                    prev_ch_t = torch.from_numpy(ch_prev_acts).to(dev, non_blocking=True)

                    prev_oh_t = encode_factored_action(
                        prev_ch_t[..., 0],
                        prev_ch_t[..., 1],
                        prev_ch_t[..., 2],
                        dtype=torch.float32,
                        num_aim_deltas=agent_num_aim,
                    ) * (~flags_ch_t[..., 2]).float().unsqueeze(-1)

                    # Strictly honest-view combat & objective tick upweighting so the ~3%
                    # enemy-visible gunfight ticks and post-plant retake ticks drive strong
                    # aim/fire/defuse gradients instead of being diluted by spawn walking.
                    tick_w_t = torch.ones((chunk_len, n_streams), dtype=torch.float32, device=dev)
                    if combat_tick_boost > 0.0:
                        has_vis_enemy = ((tm_ch_t > 0) & (tk_ch_t[..., 1] > 0.5)).any(dim=-1)
                        tick_w_t = tick_w_t + float(combat_tick_boost) * has_vis_enemy.float()
                    if objective_tick_boost > 0.0:
                        is_armed = (so_ch_t[..., 23] > 0.5) | (so_ch_t[..., 24] > 0.5)
                        in_site = so_ch_t[..., 30].abs() > 0.5
                        tick_w_t = tick_w_t + float(objective_tick_boost) * (is_armed | in_site).float()

                    ds_self[tr0:tr1].copy_(so_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_ray[tr0:tr1].copy_(ro_ch_t.to(dtype=ds_obs_dtype).transpose(0, 1).to(ds_dev), non_blocking=True)
                    if ds_nav is not None and nav_ch_t is not None:
                        ds_nav[tr0:tr1].copy_(nav_ch_t.to(dtype=ds_obs_dtype).transpose(0, 1).to(ds_dev), non_blocking=True)
                    if ds_st_idx is not None and ch_st_idx is not None:
                        ds_st_idx[tr0:tr1].copy_(
                            torch.from_numpy(ch_st_idx).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                    if ds_mb is not None and ch_mb is not None:
                        ds_mb[tr0:tr1].copy_(
                            torch.from_numpy(ch_mb).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                    ds_tok[tr0:tr1].copy_(tk_ch_t.to(dtype=ds_obs_dtype).transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_tmask[tr0:tr1].copy_(tm_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_rc[tr0:tr1].copy_(rc_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_acts[tr0:tr1].copy_(acts_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    if (
                        clone_callouts
                        and ds_callout_tgt is not None
                        and ds_callout_mask is not None
                        and ch_callout_tgt is not None
                        and ch_callout_mask is not None
                    ):
                        ds_callout_tgt[tr0:tr1].copy_(
                            torch.from_numpy(ch_callout_tgt).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                        ds_callout_mask[tr0:tr1].copy_(
                            torch.from_numpy(ch_callout_mask).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                    ds_flags[tr0:tr1].copy_(flags_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_prev_act_oh[tr0:tr1].copy_(
                        prev_oh_t.to(dtype=ds_obs_dtype).transpose(0, 1).to(ds_dev), non_blocking=True
                    )
                    ds_tick_w[tr0:tr1].copy_(tick_w_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    ds_fresh[tr0:tr1].copy_(torch.from_numpy(chunk_fresh_np).to(ds_dev), non_blocking=True)

                    if ds_sm is not None:
                        sm_ch_t = compute_stance_mask(
                            so_ch_t,
                            rc_ch_t,
                            num_stance_acts=agent_num_stance,
                            dynamic_movement=env_dyn_eff,
                        )
                        ds_sm[tr0:tr1].copy_(sm_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)
                    if ds_mm is not None and nav_ch_t is not None:
                        mm_ch_t = compute_move_mask(nav_ch_t, rc_ch_t)
                        ds_mm[tr0:tr1].copy_(mm_ch_t.transpose(0, 1).to(ds_dev), non_blocking=True)

                    # Pre-extract compact Belief Ghosts once per chunk reusing GPU so_ch_t/tk_ch_t/tm_ch_t.
                    if use_jepa_eff and gs_env_tmp is not None and ds_ghost_tgt is not None and ds_ghost_val is not None:
                        gs_t = (
                            torch.from_numpy(gs_env_tmp)
                            .to(dev, non_blocking=True)
                            .unsqueeze(2)
                            .expand(chunk_len, n_envs, team_size, GLOBAL_STATE_DIM)
                            .reshape(chunk_len, n_streams, GLOBAL_STATE_DIM)
                        )
                        gt_t, gv_t = extract_belief_ghost_targets(
                            gs_t,
                            so_ch_t,
                            tk_ch_t,
                            tm_ch_t,
                            stream_team_ids_t,
                            team_size=team_size,
                            num_ghosts=agent.num_ghosts,
                        )
                        ds_ghost_tgt[tr0:tr1].copy_(
                            gt_t.to(dtype=torch.float16).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                        ds_ghost_val[tr0:tr1].copy_(
                            (gv_t > 0.5).transpose(0, 1).to(ds_dev), non_blocking=True
                        )
                        del gs_env_tmp

                filled_chunks += 1

            r_collect_sec = time.perf_counter() - t_col_start
            total_collect_sec += r_collect_sec

            if use_smap and len(st_pool_list) > ds_st_pool_len:
                ds_st_pool = None
                ds_st_pool = torch.from_numpy(np.stack(st_pool_list, axis=0)).to(ds_dev)
                ds_ed_pool = torch.tensor(ed_pool_list, dtype=torch.float32, device=dev)
                ds_st_pool_len = len(st_pool_list)

            # --- Phase B: Train over aggregated dataset D_0 U ... U D_r ---
            t_trn_start = time.perf_counter()
            agent.train()
            n_traj = filled_chunks * n_streams
            if use_dmp:
                n_squad_trajs = n_traj // team_size
                mb_q_size = max(1, min(max(1, mb_streams_eff) // team_size, n_squad_trajs))
                mb_size = mb_q_size * team_size
                team_offsets_t = torch.arange(team_size, dtype=torch.int64, device=ds_dev)
            else:
                n_squad_trajs = 0
                mb_q_size = 0
                mb_size = min(max(1, mb_streams_eff), n_traj)
                team_offsets_t = None
            round_grad_steps = 0
            round_ep_metrics = dict(final_metrics)

            for _ep in range(max(0, n_epochs_r)):
                is_last_ep = _ep == (n_epochs_r - 1)
                if use_dmp and team_offsets_t is not None:
                    sq_perm = torch.from_numpy(rng.permutation(n_squad_trajs).astype(np.int64)).to(ds_dev)
                    perm = (sq_perm.unsqueeze(1) * team_size + team_offsets_t.unsqueeze(0)).reshape(-1)
                else:
                    perm = torch.from_numpy(rng.permutation(n_traj).astype(np.int64)).to(ds_dev)
                # Device-resident epoch accumulators on final epoch only (zero host syncs inside loop).
                ep_acc = torch.zeros((24,), dtype=torch.float32, device=dev) if is_last_ep else None
                n_mb = 0

                for start in range(0, n_traj, mb_size):
                    mb_idx = perm[start : start + mb_size]
                    mb_b = int(mb_idx.numel())
                    tb = chunk_len * mb_b

                    cur_lr = _cosine_lr(grad_steps, total_planned_grad_steps, lr_eff, lr_final_eff)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    last_lr = cur_lr

                    # Keep big observation tensors in contiguous (mb_b, chunk_len, ...) layout for
                    # zero-transpose encode_obs; transpose only compact output h_seq afterward.
                    mb_self_bt = ds_self.index_select(0, mb_idx).to(dev, non_blocking=True)
                    mb_ray_bt = ds_ray.index_select(0, mb_idx).to(dev, non_blocking=True)
                    mb_nav_bt = (
                        ds_nav.index_select(0, mb_idx).to(dev, non_blocking=True)
                        if ds_nav is not None
                        else None
                    )
                    mb_tok_bt = ds_tok.index_select(0, mb_idx).to(dev, non_blocking=True)
                    mb_tmask_bt = ds_tmask.index_select(0, mb_idx).to(dev, non_blocking=True)
                    mb_rc_bt = ds_rc.index_select(0, mb_idx).to(dev, non_blocking=True)

                    mb_acts = ds_acts.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                    mb_flags = ds_flags.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                    mb_alive = mb_flags[..., 0]
                    mb_done = mb_flags[..., 1]
                    mb_done_prev = mb_flags[..., 2]
                    mb_exec_m = mb_acts[..., 0]
                    mb_exec_a = mb_acts[..., 1]
                    mb_exec_s = mb_acts[..., 2]
                    mb_tgt_m = mb_acts[..., 3].long()
                    mb_tgt_a = mb_acts[..., 4].long()
                    mb_tgt_s = mb_acts[..., 5].long()
                    mb_prev_act_exec = (
                        ds_prev_act_oh.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                    )
                    mb_tick_w = ds_tick_w.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                    mb_sm = (
                        ds_sm.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                        if ds_sm is not None
                        else None
                    )
                    mb_mm = (
                        ds_mm.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                        if ds_mm is not None
                        else None
                    )
                    mb_tgt_c = (
                        ds_callout_tgt.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1).long()
                        if (clone_callouts and ds_callout_tgt is not None)
                        else None
                    )
                    mb_cm = (
                        ds_callout_mask.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                        if (clone_callouts and ds_callout_mask is not None)
                        else None
                    )
                    mb_fresh = ds_fresh.index_select(0, mb_idx).to(dev, non_blocking=True)
                    mb_st_idx_seq = (
                        ds_st_idx.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                        if (use_smap and ds_st_idx is not None)
                        else None
                    )
                    mb_br_seq = (
                        ds_mb.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                        if (use_mb and ds_mb is not None)
                        else None
                    )

                    if use_jepa_eff and ds_ghost_tgt is not None and ds_ghost_val is not None:
                        mb_gt = (
                            ds_ghost_tgt.index_select(0, mb_idx)
                            .to(dev, dtype=torch.float32, non_blocking=True)
                            .transpose(0, 1)
                        )
                        mb_gv = ds_ghost_val.index_select(0, mb_idx).to(dev, non_blocking=True).transpose(0, 1)
                    else:
                        mb_gt = None
                        mb_gv = None

                    # Corrupt prev_act with random valid 1-hot actions via single scatter_ (preserving
                    # exact 3-hot norm seen in closed-loop agent.act()) to prevent copycat causal confusion.
                    if r == 0:
                        eff_pa_drop = float(prev_act_dropout)
                    elif r == 1:
                        eff_pa_drop = min(float(prev_act_dropout), 0.50)
                    else:
                        eff_pa_drop = min(float(prev_act_dropout), 0.35)
                    if eff_pa_drop > 0.0:
                        pa_dtype = mb_prev_act_exec.dtype
                        if agent_num_aim > NUM_AIM_DELTAS or agent_num_stance > NUM_STANCE_ACTS:
                            rand_m = torch.randint(0, NUM_MOVE_DIRS, (chunk_len, mb_b), device=dev)
                            rand_a = torch.randint(0, agent_num_aim, (chunk_len, mb_b), device=dev)
                            rand_s = torch.randint(0, agent_num_stance, (chunk_len, mb_b), device=dev)
                            rand_pa = encode_factored_action(
                                rand_m,
                                rand_a,
                                rand_s,
                                dtype=pa_dtype,
                                num_aim_deltas=agent_num_aim,
                            ) * (~mb_done_prev).to(pa_dtype).unsqueeze(-1)
                        else:
                            rand_pa = torch.zeros((chunk_len, mb_b, ACTION_OH_DIM), dtype=pa_dtype, device=dev)
                            ones_pa = (~mb_done_prev).to(pa_dtype).unsqueeze(-1).expand(-1, -1, 3)
                            rand_m = torch.randint(0, NUM_MOVE_DIRS, (chunk_len, mb_b, 1), device=dev)
                            rand_a = torch.randint(0, NUM_AIM_DELTAS, (chunk_len, mb_b, 1), device=dev) + NUM_MOVE_DIRS
                            rand_s = (
                                torch.randint(0, NUM_STANCE_ACTS, (chunk_len, mb_b, 1), device=dev)
                                + (NUM_MOVE_DIRS + NUM_AIM_DELTAS)
                            )
                            rand_pa.scatter_(-1, torch.cat((rand_m, rand_a, rand_s), dim=-1), ones_pa)
                        if eff_pa_drop >= 1.0:
                            mb_prev_act_in = rand_pa
                        else:
                            corrupt = torch.rand((chunk_len, mb_b, 1), device=dev) < eff_pa_drop
                            mb_prev_act_in = torch.where(corrupt, rand_pa, mb_prev_act_exec)
                    else:
                        mb_prev_act_in = mb_prev_act_exec

                    with amp_ctx:
                        h_flat = agent.encode_obs(
                            mb_self_bt.reshape(tb, SELF_OBS_DIM),
                            mb_ray_bt.reshape(tb, NUM_RAYS, RAY_FEAT_DIM),
                            mb_tok_bt.reshape(tb, MAX_TOKENS, TOKEN_DIM),
                            mb_tmask_bt.reshape(tb, MAX_TOKENS),
                            mb_rc_bt.reshape(tb, RULE_CARD_DIM),
                            nav_obs=mb_nav_bt.reshape(tb, NAV_OBS_DIM) if mb_nav_bt is not None else None,
                        )
                        h_seq = h_flat.view(mb_b, chunk_len, agent.d_model).transpose(0, 1).contiguous()
                        init_state = agent.init_state(mb_b, device=dev, dtype=h_seq.dtype)
                        z_phys, z_team, z_opp = agent.unroll_context(
                            h_seq,
                            mb_prev_act_in.to(h_seq.dtype),
                            mb_done_prev,
                            init_state,
                        )
                        z_macro = None
                        if getattr(agent, "use_macro_mingru", False):
                            z_macro, _ = agent.unroll_macro_context(h_seq, mb_done_prev, init_state)
                        actor_kw: dict[str, Any] = {
                            "self_obs": mb_self_bt.transpose(0, 1),
                            "stance_mask": mb_sm,
                            "prev_act": mb_prev_act_in,
                        }
                        if mb_mm is not None:
                            actor_kw["move_mask"] = mb_mm
                        if z_macro is not None:
                            actor_kw["z_macro"] = z_macro
                        if mb_nav_bt is not None:
                            actor_kw["nav_obs"] = mb_nav_bt.transpose(0, 1)
                        if use_smap and mb_st_idx_seq is not None and ds_st_pool is not None:
                            # Encode each unique (snapshot, is_defend) once with exact autograd via index_select.
                            mb_def_bit = (
                                ((mb_idx.to(dev) % n_streams) >= n_b_streams)
                                .to(dtype=torch.long)
                                .unsqueeze(0)
                                .expand(chunk_len, mb_b)
                            )
                            st_keys = mb_st_idx_seq.long() * 2 + mb_def_bit
                            u_keys, u_inv = torch.unique(st_keys.reshape(-1), return_inverse=True)
                            u_st_idx = torch.div(u_keys, 2, rounding_mode="floor")
                            u_def = (u_keys & 1).to(dtype=torch.float32)
                            u_st = ds_st_pool.index_select(0, u_st_idx.to(ds_dev)).to(dev, non_blocking=True)
                            u_ed = ds_ed_pool.index_select(0, u_st_idx) if ds_ed_pool is not None else None
                            u_bp = agent.encode_static_blueprint(u_st, u_def, env_dims=u_ed)
                            mb_bp_s = u_bp.index_select(0, u_inv).reshape(
                                chunk_len, mb_b, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID
                            )
                            mb_ed_s = (
                                ds_ed_pool.index_select(0, mb_st_idx_seq.long().reshape(-1)).reshape(chunk_len, mb_b)
                                if ds_ed_pool is not None
                                else None
                            )
                            actor_kw["static_blueprint"] = mb_bp_s
                            if mb_ed_s is not None:
                                actor_kw["env_dims"] = mb_ed_s
                            if use_dmp and agent.dynamic_map_planner is not None:
                                mb_q = mb_b // team_size
                                mb_bp_sq = mb_bp_s.reshape(
                                    chunk_len, mb_q, team_size, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID
                                )[:, :, 0]
                                mb_ed_sq = mb_ed_s.reshape(chunk_len, mb_q, team_size)[:, :, 0] if mb_ed_s is not None else None
                                mb_dyn_sq = build_team_dynamic_overlay_grid(
                                    mb_self_bt.transpose(0, 1).reshape(chunk_len, mb_q, team_size, SELF_OBS_DIM),
                                    mb_tok_bt.transpose(0, 1).reshape(chunk_len, mb_q, team_size, MAX_TOKENS, TOKEN_DIM),
                                    mb_tmask_bt.transpose(0, 1).reshape(chunk_len, mb_q, team_size, MAX_TOKENS),
                                    rule_card=mb_rc_bt.transpose(0, 1).reshape(chunk_len, mb_q, team_size, RULE_CARD_DIM),
                                    env_dims=mb_ed_sq,
                                    grid_size=agent.dynamic_map_planner.bp_grid,
                                    pool_mode=agent.static_map_pool_mode,
                                )
                                mb_plan_sq = agent.dynamic_map_planner.plan_team(
                                    mb_bp_sq, mb_dyn_sq, env_dims=mb_ed_sq
                                )
                                actor_kw["dynamic_map_plan"] = (
                                    mb_plan_sq.unsqueeze(2)
                                    .expand(chunk_len, mb_q, team_size, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
                                    .reshape(chunk_len, mb_b, STATIC_BP_CHANNELS, STATIC_BP_GRID, STATIC_BP_GRID)
                                )
                        if use_mb and mb_br_seq is not None:
                            actor_kw["match_brief_base"] = mb_br_seq
                        if use_acm:
                            # Joint MLE factorizes p(a*, m* | s) = p(a* | s) * p(m* | s, a*).
                            actor_kw["aim_action"] = mb_tgt_a
                        c_logits: torch.Tensor | None = None
                        if clone_callouts and mb_cm is not None:
                            actor_kw["callout_mask"] = mb_cm
                            actor_kw["return_callout"] = True
                            m_logits, a_logits, s_logits, c_logits = agent.actor_logits(
                                h_seq,
                                z_phys,
                                z_team,
                                z_opp,
                                **actor_kw,
                            )
                        else:
                            m_logits, a_logits, s_logits = agent.actor_logits(
                                h_seq,
                                z_phys,
                                z_team,
                                z_opp,
                                **actor_kw,
                            )

                        if use_jepa_eff:
                            j_out = agent.compute_jepa_losses(
                                z_seq=h_seq,
                                move_seq=mb_exec_m,
                                aim_seq=mb_exec_a,
                                stance_seq=mb_exec_s,
                                done_seq=mb_done,
                                z_phys_seq=z_phys,
                                z_opp_seq=z_opp,
                                alive_seq=mb_alive,
                                ghost_targets=mb_gt,
                                ghost_valid=mb_gv,
                                horizon=jepa_horizon,
                                tc_sigreg=True,
                                dyn_weight=1.0,
                                sigreg_weight=sigreg_weight,
                                belief_weight=belief_weight,
                            )
                            loss_jepa_total = j_out["total"].float()
                            loss_jepa_sigreg = j_out["sigreg"].float()
                            loss_jepa_belief = j_out["belief"].float()
                        else:
                            loss_jepa_total = torch.zeros((), dtype=torch.float32, device=dev)
                            loss_jepa_sigreg = loss_jepa_total
                            loss_jepa_belief = loss_jepa_total

                    if use_burnin:
                        mid_ep_burnin = burn_t_mask & (~mb_fresh).unsqueeze(0)
                        bc_mask = mb_alive & (~mid_ep_burnin)
                    else:
                        bc_mask = mb_alive

                    bc_f = bc_mask.float()
                    bc_w = bc_f * mb_tick_w
                    bc_w_denom = bc_w.sum().clamp_min(1.0)

                    ce_m, valid_m = masked_label_smoothed_ce(
                        m_logits, mb_tgt_m, mask=mb_mm, smoothing=label_smoothing
                    )
                    ce_a, _ = masked_label_smoothed_ce(
                        a_logits, mb_tgt_a, mask=None, smoothing=label_smoothing
                    )
                    ce_s, valid_s = masked_label_smoothed_ce(
                        s_logits,
                        mb_tgt_s,
                        mask=mb_sm,
                        smoothing=stance_label_smoothing,
                        class_weights=stance_w_t,
                    )

                    move_bc_mask = (bc_mask & valid_m) if mb_mm is not None else bc_mask
                    move_bc_w = move_bc_mask.float() * mb_tick_w
                    loss_move = (ce_m * move_bc_w).sum() / move_bc_w.sum().clamp_min(1.0)
                    loss_aim = (ce_a * bc_w).sum() / bc_w_denom
                    stance_bc_mask = bc_mask & valid_s
                    stance_bc_f = stance_bc_mask.float()
                    stance_bc_w = stance_bc_f * mb_tick_w
                    loss_stance = (ce_s * stance_bc_w).sum() / stance_bc_w.sum().clamp_min(1.0)
                    loss_callout = loss_stance.new_zeros(())
                    loss_listener = loss_stance.new_zeros(())
                    c_bc_mask = bc_mask.new_zeros(bc_mask.shape)
                    pred_c_nonzero = bc_mask.new_zeros(bc_mask.shape)
                    c_correct_sum = loss_stance.new_zeros(())
                    if clone_callouts and c_logits is not None and mb_tgt_c is not None and mb_cm is not None:
                        mb_self_seq = mb_self_bt.transpose(0, 1)
                        comms_active_bc = (mb_self_seq[..., 66] > 0.5) if mb_self_seq.shape[-1] > 66 else bc_mask.new_zeros(bc_mask.shape)
                        # Weight non-silent callouts modestly so sparse speech isn't drowned out by SILENT ticks
                        c_cls_w = torch.ones((agent_num_callout,), dtype=torch.float32, device=dev)
                        c_cls_w[1:] = 3.0
                        ce_c, valid_c = masked_label_smoothed_ce(
                            c_logits, mb_tgt_c, mask=mb_cm, smoothing=0.0, class_weights=c_cls_w
                        )
                        c_bc_mask = bc_mask & comms_active_bc & valid_c
                        c_w = c_bc_mask.float()
                        loss_callout = (ce_c * c_w).sum() / c_w.sum().clamp_min(1.0)
                        loss_listener = compute_call_listener_loss(
                            agent,
                            h_seq,
                            mb_tok_bt.transpose(0, 1),
                            mb_tmask_bt.transpose(0, 1),
                            mb_self_seq,
                            bc_mask,
                        )
                        with torch.no_grad():
                            c_eval = apply_callout_mask(c_logits.detach().float(), mb_cm)
                            pred_c = c_eval.argmax(dim=-1)
                            pred_c_nonzero = (pred_c > 0) & c_bc_mask
                            c_correct_sum = ((pred_c == mb_tgt_c) & c_bc_mask).float().sum()
                    loss_bc = (
                        loss_move
                        + loss_aim
                        + float(stance_loss_weight) * loss_stance
                        + loss_callout
                        + 0.05 * loss_listener
                    )

                    if use_jepa_eff:
                        loss = loss_bc + float(jepa_coef) * loss_jepa_total
                    else:
                        loss = loss_bc

                    optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        clip_disjoint_grad_norms_(clip_groups, max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        clip_disjoint_grad_norms_(clip_groups, max_grad_norm)
                        optimizer.step()

                    grad_steps += 1
                    round_grad_steps += 1
                    n_mb += 1

                    if is_last_ep and ep_acc is not None:
                        with torch.no_grad():
                            s_logits_eval = (
                                apply_stance_mask(s_logits.float(), mb_sm)
                                if mb_sm is not None
                                else s_logits.float()
                            )
                            pred_m = m_logits.detach().argmax(dim=-1)
                            pred_a = a_logits.detach().argmax(dim=-1)
                            pred_s = s_logits_eval.detach().argmax(dim=-1)

                            ent_m = masked_categorical_entropy(m_logits.detach(), mb_mm)
                            ent_a = masked_categorical_entropy(a_logits.detach(), None)
                            ent_s = masked_categorical_entropy(s_logits.detach(), mb_sm)

                            is_fire_tgt = stance_bc_mask & (mb_tgt_s == 2)
                            is_util_tgt = stance_bc_mask & (mb_tgt_s == 3)

                            ep_acc.add_(
                                torch.stack(
                                    [
                                        loss_bc.detach(),
                                        loss_move.detach(),
                                        loss_aim.detach(),
                                        loss_stance.detach(),
                                        loss_jepa_total.detach(),
                                        loss_jepa_sigreg.detach(),
                                        loss_jepa_belief.detach(),
                                        bc_f.sum(),
                                        stance_bc_f.sum(),
                                        (bc_mask & (~valid_s)).float().sum(),
                                        ((pred_m == mb_tgt_m) & bc_mask).float().sum(),
                                        ((pred_a == mb_tgt_a) & bc_mask).float().sum(),
                                        ((pred_s == mb_tgt_s) & stance_bc_mask).float().sum(),
                                        is_fire_tgt.float().sum(),
                                        ((pred_s == 2) & is_fire_tgt).float().sum(),
                                        is_util_tgt.float().sum(),
                                        ((pred_s == 3) & is_util_tgt).float().sum(),
                                        (ent_m * bc_f).sum(),
                                        (ent_a * bc_f).sum(),
                                        (ent_s * bc_f).sum(),
                                        loss_callout.detach(),
                                        c_bc_mask.float().sum(),
                                        c_correct_sum,
                                        pred_c_nonzero.float().sum(),
                                    ]
                                )
                            )

                if is_last_ep and ep_acc is not None:
                    # Single host sync at final epoch boundary of this round.
                    v = ep_acc.cpu().tolist()
                    inv_mb = 1.0 / float(max(1, n_mb))
                    bc_cnt = float(v[7])
                    st_cnt = float(v[8])
                    fire_cnt = float(v[13])
                    util_cnt = float(v[15])
                    c_cnt = float(v[21])
                    round_ep_metrics = {
                        "bc_loss": float(v[0] * inv_mb),
                        "bc_loss_move": float(v[1] * inv_mb),
                        "bc_loss_aim": float(v[2] * inv_mb),
                        "bc_loss_stance": float(v[3] * inv_mb),
                        "bc_loss_callout": float(v[20] * inv_mb),
                        "bc_acc_move": float(v[10] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_acc_aim": float(v[11] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_acc_stance": float(v[12] / st_cnt) if st_cnt > 0.0 else 0.0,
                        "bc_acc_callout": float(v[22] / c_cnt) if c_cnt > 0.0 else 0.0,
                        "bc_acc_fire": float(v[14] / fire_cnt) if fire_cnt > 0.0 else 0.0,
                        "bc_acc_util": float(v[16] / util_cnt) if util_cnt > 0.0 else 0.0,
                        "bc_ent_move": float(v[17] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_ent_aim": float(v[18] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_ent_stance": float(v[19] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_jepa_loss": float(v[4] * inv_mb),
                        "bc_jepa_sigreg": float(v[5] * inv_mb),
                        "bc_jepa_belief": float(v[6] * inv_mb),
                        "bc_masked_teacher_frac": float(v[9] / bc_cnt) if bc_cnt > 0.0 else 0.0,
                        "bc_teacher_calls_per_min": (
                            float(bc_teacher_calls_total) / max(1e-6, float(bc_teacher_team_ticks) / 1200.0)
                            if clone_callouts
                            else 0.0
                        ),
                        "bc_student_calls_per_min": (
                            float(v[23]) / max(1e-6, (c_cnt / float(max(1, team_size))) / 1200.0)
                            if (clone_callouts and c_cnt > 0.0)
                            else 0.0
                        ),
                    }
                    final_metrics = round_ep_metrics

            r_train_sec = time.perf_counter() - t_trn_start
            total_train_sec += r_train_sec

            round_summaries.append(
                {
                    "round": int(r),
                    "mode": "dagger" if is_dagger else "teacher",
                    "chunks_added": int(n_chunks_r),
                    "total_chunks": int(filled_chunks),
                    "steps_added": int(n_chunks_r * chunk_len * n_streams),
                    "epochs": int(n_epochs_r),
                    "grad_steps": int(round_grad_steps),
                    "collect_sec": float(r_collect_sec),
                    "train_sec": float(r_train_sec),
                    "lr_end": float(last_lr),
                    **round_ep_metrics,
                }
            )
    finally:
        env.close()
        agent.env_dynamic_movement = prev_env_dyn
        agent.env_realism_rules = prev_env_realism
        agent.train(was_training)

    bc_wall_sec = time.perf_counter() - t_wall_start
    return {
        "bc_wall_sec": float(bc_wall_sec),
        "bc_origin_wall_sec": float(bc_wall_sec),
        "bc_stagger_sec": float(stagger_sec),
        "bc_collect_sec": float(total_collect_sec),
        "bc_train_sec": float(total_train_sec),
        "bc_n_envs": int(n_envs),
        "bc_minibatch_streams": int(mb_streams_eff),
        "bc_lr_eff": float(lr_eff),
        "bc_lr_final_eff": float(lr_final_eff),
        "bc_total_steps": int(filled_chunks * chunk_len * n_streams),
        "bc_chunks": int(filled_chunks),
        "bc_grad_steps": int(grad_steps),
        "bc_loss": float(final_metrics["bc_loss"]),
        "bc_loss_move": float(final_metrics["bc_loss_move"]),
        "bc_loss_aim": float(final_metrics["bc_loss_aim"]),
        "bc_loss_stance": float(final_metrics["bc_loss_stance"]),
        "bc_loss_callout": float(final_metrics.get("bc_loss_callout", 0.0)),
        "bc_acc_move": float(final_metrics["bc_acc_move"]),
        "bc_acc_aim": float(final_metrics["bc_acc_aim"]),
        "bc_acc_stance": float(final_metrics["bc_acc_stance"]),
        "bc_acc_callout": float(final_metrics.get("bc_acc_callout", 0.0)),
        "bc_acc_fire": float(final_metrics["bc_acc_fire"]),
        "bc_acc_util": float(final_metrics["bc_acc_util"]),
        "bc_ent_move": float(final_metrics["bc_ent_move"]),
        "bc_ent_aim": float(final_metrics["bc_ent_aim"]),
        "bc_ent_stance": float(final_metrics["bc_ent_stance"]),
        "bc_jepa_loss": float(final_metrics["bc_jepa_loss"]),
        "bc_jepa_sigreg": float(final_metrics["bc_jepa_sigreg"]),
        "bc_jepa_belief": float(final_metrics["bc_jepa_belief"]),
        "bc_masked_teacher_frac": float(final_metrics["bc_masked_teacher_frac"]),
        "bc_teacher_calls_per_min": float(final_metrics.get("bc_teacher_calls_per_min", 0.0)),
        "bc_student_calls_per_min": float(final_metrics.get("bc_student_calls_per_min", 0.0)),
        "bc_rounds": round_summaries,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone BC + Shadow-Step DAgger warm-start for TactiSwarmAgent.")
    p.add_argument("--out", type=str, default="checkpoints/bc_warmstart.pt", help="Output checkpoint path.")
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preset", type=int, default=0)
    p.add_argument("--mutator-mix", action="store_true")
    p.add_argument("--fixed-map-seed", type=int, default=None)
    p.add_argument("--map-pool", type=str, default="classic", choices=sorted(MAP_POOLS.keys()))
    p.add_argument("--map-id", type=int, default=None)
    p.add_argument("--balanced-spawns", action="store_true")
    p.add_argument(
        "--realism-rules",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_TACTICAL_REALISM (bit 12) during standalone BC warm-start.",
    )
    p.add_argument(
        "--rule-flags-or",
        type=int,
        default=0,
        help="Optional bitmask OR'd into sim rule flags (combined with --balanced-spawns / --realism-rules).",
    )
    p.add_argument(
        "--use-vq-radio",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Semantically-Anchored VQ-Radio on TactiSwarmAgent.",
    )
    p.add_argument(
        "--radio-anchor-backend",
        type=str,
        default="auto",
        choices=("auto", "ollama", "hash"),
        help="Backend for 24 grounded VQ-Radio anchor embeddings when --use-vq-radio is enabled.",
    )
    p.add_argument(
        "--use-nav-obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable 28-D Honest-View corridor navigation features on TactiSwarmAgent.",
    )
    p.add_argument(
        "--ego-move-frame",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable egocentric heading-frame move_dir execution & teacher relabeling (Spatial R3).",
    )
    p.add_argument(
        "--use-local-geo-skip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable zero-init local geometry residual skip from nav_obs into actor_trunk (Spatial R3).",
    )
    p.add_argument(
        "--use-dir-move-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="RFC #120 N2 (A1): add zero-initialized ego-aligned per-direction DirectionalMoveHead residual (implies --use-nav-obs; requires --ego-move-frame).",
    )
    p.add_argument(
        "--use-aim-comp-move",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Slice A2: Aim-Compensated Aim -> Move ordering rotating nav/BFS frame by post-clamp d_aim_rad (requires --use-dir-move-head --ego-move-frame).",
    )
    p.add_argument(
        "--use-static-map-obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="KM-1: enable team-canonical static blueprint encoder on TactiSwarmAgent.",
    )
    p.add_argument(
        "--static-map-pool-mode",
        type=str,
        default="adaptive",
        choices=sorted(VALID_STATIC_MAP_POOL_MODES),
        help="KM-1/KM-2 blueprint pooling mode (default: adaptive).",
    )
    p.add_argument(
        "--use-match-brief",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="KM-1: enable ego-relative 12-D match brief MLP on TactiSwarmAgent.",
    )
    p.add_argument(
        "--use-dynamic-map-planner",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="KM-2: enable team-shared dynamic map planner over static blueprint (requires --use-static-map-obs).",
    )
    p.add_argument(
        "--use-structured-rays",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable StructuredRayMLP ray encoder with 7-class one-hot hit types & depth edges (Spatial R3).",
    )
    p.add_argument(
        "--live-swept-nav",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable RULE_LIVE_SWEPT_NAV (bit 15) swept-body nav_obs + FOV-gated live doors (Spatial R3).",
    )
    p.add_argument(
        "--legacy-defuse",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restore legacy 12s (240t) fuse and uncapped 3s (60t) defuse via TS_RULE_LEGACY_DEFUSE (bit 17).",
    )
    p.add_argument(
        "--smooth-nav",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable RULE_SMOOTH_NAV (bit 18) LOW_COVER-blocked BFS, corner-safe BFS gradients, and Honest-View ally-swept nav_obs.",
    )
    p.add_argument(
        "--teacher-nav-obs-avoid",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable nav_obs local obstacle avoidance ONLY on BC teacher bots (default: False).",
    )
    p.add_argument(
        "--fine-aim",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable 11-bin fine aim (num_aim_deltas=11, RULE_FINE_AIM, and fine-aim teacher labels).",
    )
    p.add_argument(
        "--smoke-cqb-los",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_SMOKE_CQB_LOS (bit 21) optical-depth smoke chord LOS and physical-contact tactile bump.",
    )
    p.add_argument(
        "--ammo-cqb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_AMMO_CQB (bit 22) reserve ammo, sidearm draw, and melee lunge (defaults --num-stance-acts to 7).",
    )
    p.add_argument(
        "--num-stance-acts",
        type=int,
        default=None,
        choices=(5, 7, 8),
        help="Policy stance_head output dimension (default: 8 with --ammo-cqb --dynamic-movement, 7 with --ammo-cqb, else 5).",
    )
    p.add_argument(
        "--dynamic-movement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TS_RULE_DYNAMIC_MOVEMENT (bit 24, RFC #188) incl. the EVADE stance (teach it with a tactical_dyn teacher).",
    )
    p.add_argument(
        "--he-grenades",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable TS_RULE_HE_GRENADES (bit 23, default: ON matching ts_default_mutator; pass --no-he-grenades to strip bit 23).",
    )
    p.add_argument(
        "--use-callout-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attach optional 20-way Team Communication RFC v7 M2 callout action head (auto-enabled when --team-comms is on).",
    )
    p.add_argument(
        "--team-comms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable TS_RULE_TEAM_COMMS (bit 26, default: ON matching ts_default_mutator; pass --no-team-comms to strip bit 26): auto-enables --use-callout-head and marks checkpoint comms_trained=True.",
    )
    p.add_argument(
        "--bc-cache-dir",
        type=str,
        default=os.environ.get("TACTISWARM_BC_CACHE_DIR", ""),
        help="Directory for content-addressed BC cache (default: $TACTISWARM_BC_CACHE_DIR or disabled if empty).",
    )
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--chunk-len", type=int, default=64)
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--minibatch-streams", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-final", type=float, default=None)
    p.add_argument("--label-smoothing", type=float, default=0.005)
    p.add_argument("--stance-label-smoothing", type=float, default=0.0)
    p.add_argument("--prev-act-dropout", type=float, default=0.85)
    p.add_argument("--stance-loss-weight", type=float, default=1.5)
    p.add_argument("--use-jepa", dest="use_jepa", action="store_true", default=True)
    p.add_argument("--no-jepa", dest="use_jepa", action="store_false")
    p.add_argument("--jepa-coef", type=float, default=0.15)
    p.add_argument("--jepa-horizon", type=int, default=3)
    p.add_argument("--sigreg-weight", type=float, default=0.10)
    p.add_argument("--belief-weight", type=float, default=0.25)
    p.add_argument("--burn-in-ticks", type=int, default=8)
    p.add_argument("--use-stance-mask", dest="use_stance_mask", action="store_true", default=True)
    p.add_argument("--no-stance-mask", dest="use_stance_mask", action="store_false")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _build_arg_parser().parse_args(argv)
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dev = torch.device(dev_str)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    smoke_cqb_los_arg = bool(getattr(args, "smoke_cqb_los", False))
    ammo_cqb_arg = bool(getattr(args, "ammo_cqb", False))
    dynamic_movement_arg = bool(getattr(args, "dynamic_movement", False))
    num_stance_acts_arg = resolve_bc_num_stance_acts(
        getattr(args, "num_stance_acts", None), ammo_cqb=ammo_cqb_arg, dynamic_movement=dynamic_movement_arg
    )
    teacher_ammo_cqb_eff = bool(ammo_cqb_arg and num_stance_acts_arg >= NUM_STANCE_ACTS_CQB)
    team_comms_arg = bool(getattr(args, "team_comms", True))
    use_callout_head_arg = bool(getattr(args, "use_callout_head", False)) or team_comms_arg

    agent = TactiSwarmAgent(
        use_jepa=bool(args.use_jepa),
        use_stance_mask=bool(args.use_stance_mask),
        use_vq_radio=bool(args.use_vq_radio),
        use_nav_obs=bool(args.use_nav_obs or args.use_local_geo_skip or args.use_dir_move_head),
        ego_move_frame=bool(args.ego_move_frame),
        use_local_geo_skip=bool(args.use_local_geo_skip),
        use_dir_move_head=bool(args.use_dir_move_head),
        use_aim_comp_move=bool(args.use_aim_comp_move),
        use_static_map_obs=bool(args.use_static_map_obs),
        static_map_pool_mode=str(args.static_map_pool_mode),
        use_match_brief=bool(args.use_match_brief),
        use_dynamic_map_planner=bool(args.use_dynamic_map_planner),
        use_structured_rays=bool(args.use_structured_rays),
        num_aim_deltas=NUM_AIM_DELTAS_FINE if bool(args.fine_aim) else NUM_AIM_DELTAS,
        num_stance_acts=num_stance_acts_arg,
        use_callout_head=use_callout_head_arg,
        comms_trained=team_comms_arg,
    ).to(dev)

    use_vq_radio_active = bool(agent.use_vq_radio and agent.vq_radio is not None)
    radio_anchor_embs: torch.Tensor | None = None
    radio_anchor_hash: str | None = None
    if use_vq_radio_active:
        from src.vq_radio import build_radio_anchor_embeddings

        assert agent.vq_radio is not None
        if args.radio_anchor_backend == "auto":
            try:
                radio_anchor_embs = build_radio_anchor_embeddings(backend="ollama")
            except Exception:
                radio_anchor_embs = build_radio_anchor_embeddings(backend="hash")
        else:
            radio_anchor_embs = build_radio_anchor_embeddings(backend=args.radio_anchor_backend)
        radio_anchor_embs = radio_anchor_embs.to(dev)
        agent.vq_radio.init_from_anchors(radio_anchor_embs)
        radio_anchor_hash = hashlib.sha256(
            radio_anchor_embs.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        ).hexdigest()[:16]

    from src.eval_v2 import resolve_checkpoint_rule_flags

    he_grenades_arg = bool(getattr(args, "he_grenades", True))
    raw_cli_or = int(args.rule_flags_or)
    caller_rf_or = (
        raw_cli_or
        | (int(RULE_BALANCED_SPAWNS) if args.balanced_spawns else 0)
        | (int(RULE_TACTICAL_REALISM) if args.realism_rules else 0)
        | (int(RULE_LIVE_SWEPT_NAV) if args.live_swept_nav else 0)
        | (int(RULE_SMOOTH_NAV) if args.smooth_nav else 0)
        | (int(RULE_FINE_AIM) if args.fine_aim else 0)
        | (int(RULE_SMOKE_CQB_LOS) if smoke_cqb_los_arg else 0)
        | (int(RULE_AMMO_CQB) if ammo_cqb_arg else 0)
        | (int(RULE_DYNAMIC_MOVEMENT) if dynamic_movement_arg else 0)
    )
    cli_clear_cfg = {
        "balanced_spawns": bool(args.balanced_spawns),
        "realism_rules": bool(args.realism_rules),
        "live_swept_nav": bool(args.live_swept_nav),
        "smooth_nav": bool(args.smooth_nav),
        "smoke_cqb_los": bool(smoke_cqb_los_arg),
    }
    rf_res = resolve_checkpoint_rule_flags(
        agent,
        cli_clear_cfg,
        caller_rule_flags_or=caller_rf_or,
        fine_aim=True if args.fine_aim else (None if (raw_cli_or & int(RULE_FINE_AIM)) else False),
        ammo_cqb=True if ammo_cqb_arg else (None if (raw_cli_or & int(RULE_AMMO_CQB)) else False),
        team_comms=team_comms_arg,
        he_grenades=he_grenades_arg,
        legacy_defuse=bool(args.legacy_defuse),
    )
    rule_flags_or = rf_res.rule_flags_or
    rule_flags_clear = rf_res.rule_flags_clear
    resolved_rule_flags = rf_res.resolved
    agent.env_dynamic_movement = bool(resolved_rule_flags & int(RULE_DYNAMIC_MOVEMENT))
    agent.env_realism_rules = bool(resolved_rule_flags & int(RULE_TACTICAL_REALISM))
    use_amp_eff = (not args.no_amp) and (dev.type == "cuda")
    cache_dir_raw = str(args.bc_cache_dir or "").strip()

    summary: dict[str, Any] | None = None
    schema: dict[str, Any] | None = None
    cache_key: str | None = None
    cache_file: Path | None = None
    if cache_dir_raw:
        bc_mb_eff = resolve_bc_minibatch_streams(dev.type, args.minibatch_streams)
        bc_amp_mode = resolve_bc_amp_mode(dev, use_amp_eff)
        schema = build_bc_cache_schema(
            agent,
            preset_id=args.preset,
            mutator_mix=args.mutator_mix,
            fixed_map_seed=args.fixed_map_seed,
            map_pool=args.map_pool,
            map_id=args.map_id,
            n_envs=args.n_envs,
            chunk_len=args.chunk_len,
            total_steps=args.total_steps,
            dagger_rounds=args.dagger_rounds,
            label_smoothing=args.label_smoothing,
            stance_label_smoothing=args.stance_label_smoothing,
            prev_act_dropout=args.prev_act_dropout,
            stance_loss_weight=args.stance_loss_weight,
            use_jepa=args.use_jepa,
            jepa_coef=args.jepa_coef,
            jepa_horizon=args.jepa_horizon,
            sigreg_weight=args.sigreg_weight,
            belief_weight=args.belief_weight,
            burn_in_ticks=args.burn_in_ticks,
            max_grad_norm=args.max_grad_norm,
            device_type=dev.type,
            amp_mode=bc_amp_mode,
            minibatch_streams=bc_mb_eff,
            lr=args.lr,
            lr_final=args.lr_final,
            radio_anchor_hash=radio_anchor_hash,
            rule_flags_or=rule_flags_or,
            **({"rule_flags_clear": rule_flags_clear} if rule_flags_clear else {}),
            teacher_nav_obs_avoid=bool(args.teacher_nav_obs_avoid),
            teacher_fine_aim=bool(args.fine_aim),
            teacher_ammo_cqb=teacher_ammo_cqb_eff,
        )
        cache_key = compute_bc_cache_key(schema)
        cache_file = bc_cache_path(cache_dir_raw, cache_key, args.seed)
        summary = load_bc_cache(
            cache_file,
            agent,
            expected_key=cache_key,
            expected_seed=args.seed,
            device=dev,
        )
        if summary is not None:
            # load_bc_cache() already restores the trained vq_radio.codebook; do not overwrite it.
            print(
                f"[BC Cache] HIT {cache_file} "
                f"(key={cache_key}, load={float(summary.get('bc_wall_sec', 0.0)):.3f}s)",
                file=sys.stderr,
            )

    if summary is None:
        summary = run_bc_warmstart(
            agent,
            total_steps=args.total_steps,
            device=dev,
            seed=args.seed,
            preset_id=args.preset,
            mutator_mix=args.mutator_mix,
            fixed_map_seed=args.fixed_map_seed,
            map_pool=args.map_pool,
            map_id=args.map_id,
            n_envs=args.n_envs,
            chunk_len=args.chunk_len,
            dagger_rounds=args.dagger_rounds,
            minibatch_streams=args.minibatch_streams,
            lr=args.lr,
            lr_final=args.lr_final,
            label_smoothing=args.label_smoothing,
            stance_label_smoothing=args.stance_label_smoothing,
            prev_act_dropout=args.prev_act_dropout,
            stance_loss_weight=args.stance_loss_weight,
            use_jepa=args.use_jepa,
            jepa_coef=args.jepa_coef,
            jepa_horizon=args.jepa_horizon,
            sigreg_weight=args.sigreg_weight,
            belief_weight=args.belief_weight,
            burn_in_ticks=args.burn_in_ticks,
            use_amp=use_amp_eff,
            max_grad_norm=args.max_grad_norm,
            rule_flags_or=rule_flags_or,
            **({"rule_flags_clear": rule_flags_clear} if rule_flags_clear else {}),
            teacher_nav_obs_avoid=bool(args.teacher_nav_obs_avoid),
            teacher_fine_aim=bool(args.fine_aim),
            teacher_ammo_cqb=teacher_ammo_cqb_eff,
        )
        if cache_file is not None and cache_key is not None and schema is not None:
            summary["bc_cache_hit"] = False
            summary["bc_cache_enabled"] = True
            summary["bc_cache_key"] = cache_key
            summary["bc_cache_path"] = str(cache_file)
            summary["bc_cache_schema_version"] = BC_CACHE_SCHEMA_VERSION
            save_bc_cache(
                cache_file,
                agent,
                cache_key=cache_key,
                schema=schema,
                seed=args.seed,
                bc_summary=summary,
            )
            print(
                f"[BC Cache] MISS -> saved {cache_file} "
                f"(key={cache_key}, wall={float(summary.get('bc_wall_sec', 0.0)):.1f}s)",
                file=sys.stderr,
            )

    if args.out:
        out_path = Path(args.out)
        save_cfg = dict(vars(args))
        save_cfg["rule_flags_or"] = int(rule_flags_or)
        save_cfg["rule_flags_or_resolved"] = int(rule_flags_or)
        if rule_flags_clear:
            save_cfg["rule_flags_clear_resolved"] = int(rule_flags_clear)
        save_cfg["smoke_cqb_los"] = bool(smoke_cqb_los_arg)
        save_cfg["ammo_cqb"] = bool(ammo_cqb_arg)
        save_cfg["dynamic_movement"] = bool(resolved_rule_flags & int(RULE_DYNAMIC_MOVEMENT))
        save_cfg["realism_rules"] = bool(resolved_rule_flags & int(RULE_TACTICAL_REALISM))
        save_cfg["num_stance_acts_resolved"] = int(num_stance_acts_arg)
        save_cfg["he_grenades"] = bool(resolved_rule_flags & int(RULE_HE_GRENADES))
        save_cfg["team_comms"] = bool(resolved_rule_flags & int(RULE_TEAM_COMMS))
        save_cfg["use_callout_head_resolved"] = bool(
            getattr(agent, "use_callout_head", False)
            and getattr(agent, "callout_head", None) is not None
        )
        save_cfg["comms_trained"] = bool(
            getattr(agent, "use_callout_head", False)
            and (resolved_rule_flags & int(RULE_TEAM_COMMS))
        )
        save_checkpoint(
            out_path,
            agent,
            critic=None,
            config=save_cfg,
            step=0,
            meta={"phase": "bc_warmstart", **summary},
        )

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
