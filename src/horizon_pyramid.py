"""Unbounded Hierarchical Multi-Horizon Anticipation Pyramid — Slices 1–3.

Pure, vectorized PyTorch target builder, calibration harness, spatial-temporal
pyramid heads, and counterfactual macro planner for TactiSwarm's log-spaced +
gamma-discounted Successor Feature + ``H = round_end`` forecast pyramid
(see ``docs/rfc-horizon-pyramid.md``).

Design invariants:
  - Strictly training-only privileged target computation from ``global_state``
    (``sim/core_obs.inc:909-936``); zero changes to ``sim/``, ``TSEnv``, or
    honest-view inference inputs.
  - Zero arbitrary horizon cliff: combines fixed physical clocks
    ``{0.2s, 1.0s, 2.5s, 5.0s, 12.0s fuse, 30.0s}`` with unbounded reverse-EMA
    discounted occupancy/event distributions (``gamma in {0.95, 0.988, 0.996,
    0.999, 1.0}``), log-spaced survival-hazard bins, and exact ``H = round_end``
    terminal distributions. Works identically on 35 s, 50 s, or multi-minute
    rounds.
  - Zero mode collapse: every target is a probability distribution or
    categorical/HL-Gauss bin vector scored with proper rules (CE / BCE / KL /
    Brier).
  - Zero Conv2d assumptions: spatial targets are flat ``grid_size * grid_size``
    sector distributions (default 8x8 = 64 cells) compatible with pure-Linear
    prediction heads and honest-FoW Auto-Camera overlays.
  - Convention: ``global_state[t]`` at ``done[t] == True`` is the **post-step
    terminal state** (matches recorded battle bundles). PPO rollout callers
    using pre-step observations must supply the terminal snapshot for the final
    transition of each round (see ``assemble_post_step_global_state``).
  - Note on ``TS_RULE_SYMMETRIC_SITES``: win-by-defuse without an armed bomb
    keeps ``defuse_future=0`` because ``def_step`` requires ``armed_any``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PYRAMID_TICK_HZ = 20
PYRAMID_FIXED_HORIZONS: tuple[int, ...] = (4, 20, 50, 100, 240, 600)
PYRAMID_GAMMAS: tuple[float, ...] = (0.95, 0.988, 0.996, 0.999, 1.0)
SURVIVAL_BIN_EDGES_TICKS: tuple[int, ...] = (20, 50, 100, 240, 600)
PYRAMID_NUM_SURVIVAL_BINS = len(SURVIVAL_BIN_EDGES_TICKS) + 2  # +[600+, never]
PYRAMID_GRID_SIZE = 8
PYRAMID_DELTA_RADIUS = 5  # alive_delta clamped to [-5..+5] -> 11 bins
PYRAMID_DELTA_BINS = 2 * PYRAMID_DELTA_RADIUS + 1
PYRAMID_HP_BINS = 8
PYRAMID_SITE_MAJ_CLASSES = 3  # 0=A, 1=B, 2=Split/Even
PYRAMID_ENEMY_INTENT_CLASSES = 7
PYRAMID_OUTCOME_REASON_CLASSES = 4  # 0=elim, 1=detonate, 2=defuse, 3=timeout
QUADTREE16_LEVELS = 3               # 4x4 -> 4x4 -> 4x4 == 64x64 (4096 cells in 48 logits!)
QUADTREE16_BRANCHING = 16
FOVEAL_RING_EDGES_M: tuple[float, ...] = (3.0, 8.0, 18.0, 36.0)
FOVEAL_NUM_RINGS = len(FOVEAL_RING_EDGES_M) + 1  # +[36m, +inf) unbounded outer ring
FOVEAL_NUM_SECTORS = 12             # 30 deg heading-aligned wedges (sector 0 = ahead)
FOVEAL_NUM_CELLS = FOVEAL_NUM_RINGS * FOVEAL_NUM_SECTORS  # 60
FOVEAL_HORIZON_TICKS = 20           # +1.0 s heading-aligned future threat map
TILE_WALL_VALUE = 1                 # matches sim/contract.py:TILE_WALL
PYRAMID_LATENT_DIM = 32
PYRAMID_SUMMARY_VEC_DIM = (
    PYRAMID_SITE_MAJ_CLASSES + 1
    + PYRAMID_ENEMY_INTENT_CLASSES + 1
    + PYRAMID_NUM_SURVIVAL_BINS + 1
    + 1 + 1
)  # 22: softmax/sigmoid probs + normalized Shannon entropies
DEFAULT_INTENT_CLASS_WEIGHTS: tuple[float, ...] = (3.0, 1.0, 1.0, 1.5, 1.2, 1.2, 1.2)
PYRAMID_LOSS_TERM_NAMES: tuple[str, ...] = (
    "enemy_occ",
    "ally_occ",
    "combat_heat",
    "site_maj_fixed",
    "site_maj_5s",
    "tte_contact",
    "tte_kill",
    "tte_ally_death",
    "alive_delta",
    "enemy_hp",
    "team_hp",
    "obj_future",
    "tte_plant",
    "enemy_intent",
    "terminal_win",
    "terminal_reason",
    "next_kill_q16",
    "next_contact_q16",
    "next_plant_q16",
    "enemy_foveal_1s",
)
NUM_PYRAMID_LOSS_TERMS = len(PYRAMID_LOSS_TERM_NAMES)

# Slice 3: Counterfactual 8-branch Q^M_dist(s, o) & abstract macro rollout constants
CF_NUM_OPTIONS = 8
CF_NUM_OPP_INTENTS = PYRAMID_ENEMY_INTENT_CLASSES
CF_LATENT_DIM = 32
CF_OPT_EMB_DIM = 8
CF_Q_BINS = 15
CF_Q_VMIN = -3.0  # Legacy checkpoint fallback matching pre-#850 persisted q_bin_centers
CF_Q_VMAX = 3.0
CF_Q_DEFAULT_VMIN = -1.5  # Tight default for newly initialized/attached planners (post846 range [-1.43, +1.35])
CF_Q_DEFAULT_VMAX = 1.5
CF_ROLLOUT_STEPS = 3
CF_SUMMARY_DIM = CF_NUM_OPTIONS * 3  # [q_exp_norm (8), win_prob (8), q_ent (8)]
CF_LOSS_TERM_NAMES: tuple[str, ...] = (
    "q_dist",
    "win_prob",
    "opp_intent",
    "latent_dyn",
    "fut_site_maj",
    "fut_win",
)
NUM_CF_LOSS_TERMS = len(CF_LOSS_TERM_NAMES)

INTENT_HOLD_SPLIT = 0
INTENT_EXEC_A = 1
INTENT_EXEC_B = 2
INTENT_SPLIT_PUSH = 3
INTENT_FAKE_OR_ROTATE = 4
INTENT_POST_PLANT_DEF = 5
INTENT_RETAKE = 6

INTENT_NAMES: tuple[str, ...] = (
    "HOLD_SPLIT",
    "EXEC_A",
    "EXEC_B",
    "SPLIT_PUSH",
    "FAKE_OR_ROTATE",
    "POST_PLANT_DEF",
    "RETAKE",
)

REASON_ELIM = 0
REASON_DETONATE = 1
REASON_DEFUSE = 2
REASON_TIMEOUT = 3


@dataclass(frozen=True)
class StepSignals:
    """Per-tick privileged signals unpacked from ``global_state`` ``(T, E, 128)``."""

    enemy_grid: torch.Tensor         # (T, E, G*G) normalized distribution across alive enemies
    ally_grid: torch.Tensor          # (T, E, G*G) normalized distribution across alive allies
    combat_grid: torch.Tensor        # (T, E, G*G) normalized HP-loss / death heat (0 when quiet)
    combat_event: torch.Tensor       # (T, E) bool: any HP drop or death this tick
    kill_event: torch.Tensor         # (T, E) bool: any operator died this tick
    enemy_death_event: torch.Tensor  # (T, E) bool: any enemy operator died this tick
    ally_death_event: torch.Tensor   # (T, E) bool: any learner-team operator died this tick
    plant_a_event: torch.Tensor      # (T, E) bool: plant transition onto Site A
    plant_b_event: torch.Tensor      # (T, E) bool: plant transition onto Site B
    any_plant_event: torch.Tensor    # (T, E) bool
    armed_a: torch.Tensor            # (T, E) bool
    armed_b: torch.Tensor            # (T, E) bool
    defuse_active: torch.Tensor      # (T, E) bool
    enemy_site_maj: torch.Tensor     # (T, E) long {0=A, 1=B, 2=Split}
    enemy_valid: torch.Tensor        # (T, E) bool: >=1 alive enemy
    ally_valid: torch.Tensor         # (T, E) bool: >=1 alive ally
    alive_delta_bin: torch.Tensor    # (T, E) long in [0, 10] representing [-5..+5]
    team_hp_ratio: torch.Tensor      # (T, E) float in [0, 1]
    enemy_hp_ratio: torch.Tensor     # (T, E) float in [0, 1]
    kill_xy_norm: torch.Tensor       # (T, E, 2) world-norm [0, 1] enemy death coords
    contact_xy_norm: torch.Tensor    # (T, E, 2) world-norm [0, 1] peak combat coords
    plant_xy_norm: torch.Tensor      # (T, E, 2) world-norm [0, 1] planted site coords


@dataclass(frozen=True)
class HorizonPyramidTargets:
    """Complete multi-horizon distributional target pyramid for a rollout/episode batch."""

    horizons: tuple[int, ...]
    gammas: tuple[float, ...]
    grid_size: int
    # Family 1: Spatial & tactical presence (unbounded gamma-discounted successor distributions)
    enemy_occ_succ: torch.Tensor       # (G, T, E, C) normalized prob dist (sum=1 where mass>0)
    enemy_occ_valid: torch.Tensor      # (G, T, E) bool
    ally_occ_succ: torch.Tensor        # (G, T, E, C) normalized prob dist
    ally_occ_valid: torch.Tensor       # (G, T, E) bool
    combat_heat_succ: torch.Tensor     # (G, T, E, C) normalized prob dist (sum=1 where combat>0)
    combat_heat_valid: torch.Tensor    # (G, T, E) bool
    # Family 1b: Fixed-horizon enemy site majority {0=A, 1=B, 2=Split}
    site_maj_fixed: torch.Tensor       # (H, T, E) long
    site_maj_valid: torch.Tensor       # (H, T, E) bool
    # Family 2: Combat & attrition
    tte_contact_bin: torch.Tensor      # (T, E) long in [0, PYRAMID_NUM_SURVIVAL_BINS-1]
    tte_contact_valid: torch.Tensor    # (T, E) bool
    tte_kill_bin: torch.Tensor         # (T, E) long
    tte_kill_valid: torch.Tensor       # (T, E) bool
    tte_ally_death_bin: torch.Tensor   # (T, E) long
    tte_ally_death_valid: torch.Tensor # (T, E) bool
    alive_delta_fixed: torch.Tensor    # (H, T, E) long in [0, 10] (headcount diff clamped to [-5..+5])
    alive_delta_valid: torch.Tensor    # (H, T, E) bool
    enemy_hp_hl: torch.Tensor          # (H, T, E, PYRAMID_HP_BINS) HL-Gauss prob dist (0 where ~hp_valid)
    team_hp_hl: torch.Tensor           # (H, T, E, PYRAMID_HP_BINS) HL-Gauss prob dist (0 where ~hp_valid)
    hp_valid: torch.Tensor             # (H, T, E) bool (no episode boundary in [t, t+h-1])
    # Family 3: Objective & economy
    plant_a_future: torch.Tensor       # (T, E) float {0, 1} within remaining round
    plant_b_future: torch.Tensor       # (T, E) float {0, 1} within remaining round
    defuse_future: torch.Tensor        # (T, E) float {0, 1} within remaining round
    obj_valid: torch.Tensor            # (T, E) bool (False if censored tail with no done)
    tte_plant_bin: torch.Tensor        # (T, E) long
    tte_plant_valid: torch.Tensor      # (T, E) bool
    # Family 4: Self-supervised enemy strategic intent posterior target
    enemy_intent: torch.Tensor         # (T, E) long in [0, PYRAMID_ENEMY_INTENT_CLASSES-1]
    enemy_intent_valid: torch.Tensor   # (T, E) bool
    # Family 5: Unbounded H = round_end terminal outcome (optional external labels)
    terminal_win: torch.Tensor | None
    terminal_win_valid: torch.Tensor   # (T, E) bool (False for draws / missing winner / truncated tail)
    terminal_reason: torch.Tensor | None
    terminal_reason_valid: torch.Tensor # (T, E) bool (False for invalid/missing reason / truncated tail)
    terminal_valid: torch.Tensor       # (T, E) bool (both provided heads valid)
    # Family 6 (Spatial Point Pyramid): Quadtree-16 (4x4 -> 4x4 -> 4x4) exact 64x64 targets
    next_kill_q16: torch.Tensor        # (T, E, 3) long in [0, 15]
    next_kill_q16_valid: torch.Tensor  # (T, E) bool
    next_contact_q16: torch.Tensor     # (T, E, 3) long in [0, 15]
    next_contact_q16_valid: torch.Tensor # (T, E) bool
    next_plant_q16: torch.Tensor       # (T, E, 3) long in [0, 15]
    next_plant_q16_valid: torch.Tensor # (T, E) bool


def _coerce_team_env(team_env: torch.Tensor | int, n_envs: int, device: torch.device) -> torch.Tensor:
    if isinstance(team_env, int):
        if team_env not in (0, 1):
            raise ValueError(f"team_env must be 0 (Blue) or 1 (Red), got {team_env}")
        return torch.full((n_envs,), team_env, dtype=torch.long, device=device)
    t = team_env.to(device=device, dtype=torch.long)
    if t.ndim == 0:
        t = t.expand(n_envs).contiguous()
    if t.shape != (n_envs,):
        raise ValueError(f"team_env must have shape ({n_envs},), got {tuple(t.shape)}")
    if n_envs > 0 and bool(((t != 0) & (t != 1)).any().item()):
        raise ValueError("team_env entries must be 0 (Blue) or 1 (Red)")
    return t


def map_sim_win_reason(sim_reason: torch.Tensor) -> torch.Tensor:
    """Map C99 ``stats.win_reason`` (1,2=elim, 3=detonate, 4=defuse, 5=timeout) to ``[0..3]`` (``-1`` if invalid)."""
    r = sim_reason.to(torch.long)
    out = torch.full_like(r, -1)
    out = torch.where((r == 1) | (r == 2), torch.zeros_like(out), out)
    out = torch.where(r == 3, torch.ones_like(out), out)
    out = torch.where(r == 4, torch.full_like(out, REASON_DEFUSE), out)
    out = torch.where(r == 5, torch.full_like(out, REASON_TIMEOUT), out)
    return out


def map_sim_winner_to_learner(winner: torch.Tensor, team_env: torch.Tensor | int) -> tuple[torch.Tensor, torch.Tensor]:
    """Map C99 ``winner`` (0=Blue, 1=Red, -1=draw) to learner-relative ``(won float, valid bool)``."""
    n_envs = winner.shape[-1] if winner.ndim >= 1 else 1
    w = winner.to(torch.long)
    teams = _coerce_team_env(team_env, n_envs, w.device)
    if w.ndim == 2:
        teams_b = teams.unsqueeze(0).expand_as(w)
    else:
        teams_b = teams
    valid = (w == 0) | (w == 1)
    won = (w == teams_b).to(torch.float32)
    return won, valid


def _scatter_grid(
    xy_norm: torch.Tensor,
    weights: torch.Tensor,
    grid_size: int,
) -> torch.Tensor:
    """Scatter ``(T, E, N, 2)`` coords in ``[0, 1]`` with ``(T, E, N)`` weights onto ``(T, E, G*G)``."""
    t_len, n_envs, n_act, _ = xy_norm.shape
    g = int(grid_size)
    n_cells = g * g
    gx = (xy_norm[..., 0].clamp(0.0, 1.0 - 1e-6) * g).long()
    gy = (xy_norm[..., 1].clamp(0.0, 1.0 - 1e-6) * g).long()
    idx = (gy * g + gx).reshape(t_len, n_envs, n_act)
    out = xy_norm.new_zeros((t_len, n_envs, n_cells))
    out.scatter_add_(2, idx, weights.clamp_min(0.0))
    return out


def assemble_post_step_global_state(
    pre_gs_seq: torch.Tensor,
    next_last_gs: torch.Tensor,
    done_seq: torch.Tensor,
    terminal_gs_seq: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert pre-step PPO rollout ``global_state`` into post-step convention.

    At step ``t``:
      - If ``~done[t]``, the post-step state is ``pre_gs_seq[t + 1]`` (or
        ``next_last_gs`` at ``t == T - 1``).
      - If ``done[t]``, the post-step state is ``terminal_gs_seq[t]`` when
        captured right before auto-reset (never leaking the next round's reset
        state). When ``terminal_gs_seq`` is omitted, falls back to
        ``pre_gs_seq[t]`` on ``done`` ticks.
    """
    if pre_gs_seq.ndim != 3:
        raise ValueError(f"pre_gs_seq must be (T, E, D), got {tuple(pre_gs_seq.shape)}")
    t_len, n_envs, gs_dim = pre_gs_seq.shape
    if next_last_gs.shape != (n_envs, gs_dim):
        raise ValueError(
            f"next_last_gs must have shape ({n_envs}, {gs_dim}), got {tuple(next_last_gs.shape)}"
        )
    if t_len == 0:
        return pre_gs_seq.clone()
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    if d_env.shape != (t_len, n_envs):
        raise ValueError(f"done_seq must match ({t_len}, {n_envs}), got {tuple(d_env.shape)}")
    next_gs = torch.cat([pre_gs_seq[1:], next_last_gs.unsqueeze(0)], dim=0)
    if terminal_gs_seq is not None:
        if terminal_gs_seq.shape != pre_gs_seq.shape:
            raise ValueError(
                f"terminal_gs_seq must match {tuple(pre_gs_seq.shape)}, got {tuple(terminal_gs_seq.shape)}"
            )
        term_src = terminal_gs_seq.to(device=pre_gs_seq.device, dtype=pre_gs_seq.dtype)
    else:
        term_src = pre_gs_seq
    return torch.where(d_env.unsqueeze(-1), term_src, next_gs)


def _resolve_inv_scale(
    map_size_norm: float | torch.Tensor,
    t_len: int,
    n_envs: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(map_size_norm, torch.Tensor):
        ms = map_size_norm.to(device=device, dtype=torch.float32)
        if ms.ndim == 2:
            if ms.shape != (t_len, n_envs):
                raise ValueError(
                    f"2D map_size_norm tensor must have shape ({t_len}, {n_envs}), got {tuple(ms.shape)}"
                )
            if ms.numel() > 0 and bool(((~torch.isfinite(ms)) | (ms <= 0.0)).any().item()):
                raise ValueError("map_size_norm entries must be finite and > 0")
            return (1.0 / ms).unsqueeze(-1)
        ms = ms.reshape(-1)
        if ms.shape == (1,):
            ms = ms.expand(n_envs)
        if ms.shape != (n_envs,):
            raise ValueError(
                f"map_size_norm tensor must have shape ({n_envs},) or ({t_len}, {n_envs}), got {tuple(ms.shape)}"
            )
        if n_envs > 0 and bool(((~torch.isfinite(ms)) | (ms <= 0.0)).any().item()):
            raise ValueError("map_size_norm entries must be finite and > 0")
        return (1.0 / ms).view(1, n_envs, 1)
    val = float(map_size_norm)
    if val <= 0.0 or not math.isfinite(val):
        raise ValueError(f"map_size_norm must be finite and > 0, got {map_size_norm}")
    return torch.full((1, max(1, n_envs), 1), 1.0 / val, dtype=torch.float32, device=device)[:, :n_envs, :]


def extract_step_signals(
    global_state_seq: torch.Tensor,
    team_env: torch.Tensor | int,
    team_size: int,
    *,
    map_size_norm: float | torch.Tensor = 1.0,
    grid_size: int = PYRAMID_GRID_SIZE,
    done_seq: torch.Tensor | None = None,
) -> StepSignals:
    """Extract per-tick privileged signals from ``global_state`` (``sim/core_obs.inc:909-936``)."""
    if global_state_seq.ndim != 3 or global_state_seq.shape[-1] < 112:
        raise ValueError(f"global_state_seq must be (T, E, >=112), got {tuple(global_state_seq.shape)}")
    t_len, n_envs, _ = global_state_seq.shape
    device = global_state_seq.device
    ts = int(team_size)
    if ts < 1 or 16 + 2 * ts * 4 > 112:
        raise ValueError(f"team_size must be in [1, 12], got {team_size}")
    inv_scale = _resolve_inv_scale(map_size_norm, t_len, n_envs, device)
    n_act = 2 * ts
    gs = global_state_seq.float()
    teams = _coerce_team_env(team_env, n_envs, device)

    sa_xy = gs[:, :, 1:3] * inv_scale
    sb_xy = gs[:, :, 4:6] * inv_scale
    armed_a = gs[:, :, 7] > 0.5
    armed_b = gs[:, :, 8] > 0.5
    def_prog = gs[:, :, 9]
    armed_any = armed_a | armed_b

    ag = gs[:, :, 16 : 16 + n_act * 4].reshape(t_len, n_envs, n_act, 4)
    ag_xy = ag[..., 0:2] * inv_scale.unsqueeze(2)
    ag_hp = ag[..., 2].clamp(0.0, 1.0)
    ag_sign = ag[..., 3]  # +1=Blue, -1=Red, 0=dead

    ally_sign = torch.where(teams == 0, 1.0, -1.0).view(1, n_envs, 1)
    enemy_sign = -ally_sign
    ally_alive = (ag_sign * ally_sign) > 0.5
    enemy_alive = (ag_sign * enemy_sign) > 0.5
    any_alive = ally_alive | enemy_alive

    # Occupancy distributions (normalized per tick when >=1 alive)
    enemy_raw = _scatter_grid(ag_xy, enemy_alive.float(), grid_size)
    enemy_cnt = enemy_alive.sum(dim=-1)
    enemy_valid = enemy_cnt > 0
    enemy_grid = enemy_raw / enemy_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)

    ally_raw = _scatter_grid(ag_xy, ally_alive.float(), grid_size)
    ally_cnt = ally_alive.sum(dim=-1)
    ally_valid = ally_cnt > 0
    ally_grid = ally_raw / ally_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)

    # Frame-to-frame deltas (masked across done_prev so resets never generate fake deaths/damage!)
    if t_len > 1:
        if done_seq is not None:
            reset_mask = done_seq[:-1].bool()
            if reset_mask.ndim == 3:
                reset_mask = reset_mask.any(dim=-1)
            keep_prev = (~reset_mask).unsqueeze(-1)  # (T-1, E, 1)
        else:
            keep_prev = torch.ones((t_len - 1, n_envs, 1), dtype=torch.bool, device=device)

        hp_drop = (ag_hp[:-1] - ag_hp[1:]).clamp_min(0.0) * any_alive[:-1].float() * keep_prev.float()
        died_any = any_alive[:-1] & (~any_alive[1:]) & keep_prev
        died_enemy = enemy_alive[:-1] & (~enemy_alive[1:]) & keep_prev
        died_ally = ally_alive[:-1] & (~ally_alive[1:]) & keep_prev
        heat_step = hp_drop + died_any.float() * 0.8

        pad_f = torch.zeros((1, n_envs, n_act), dtype=torch.float32, device=device)
        pad_b = torch.zeros((1, n_envs, n_act), dtype=torch.bool, device=device)
        heat_all = torch.cat([pad_f, heat_step], dim=0)
        kill_event = torch.cat([pad_b.any(dim=-1), died_any.any(dim=-1)], dim=0)
        enemy_death_event = torch.cat([pad_b.any(dim=-1), died_enemy.any(dim=-1)], dim=0)
        ally_death_event = torch.cat([pad_b.any(dim=-1), died_ally.any(dim=-1)], dim=0)

        keep_e = keep_prev.squeeze(-1)
        plant_a_step = (~armed_a[:-1]) & armed_a[1:] & keep_e
        plant_b_step = (~armed_b[:-1]) & armed_b[1:] & keep_e
        # True active defuse: progress increasing while bomb is armed (avoids sticky prog & pre-plant symmetric sites).
        def_step = armed_any[1:] & (def_prog[1:] > def_prog[:-1] + 1e-4) & keep_e
        pad_e = torch.zeros((1, n_envs), dtype=torch.bool, device=device)
        plant_a_event = torch.cat([pad_e, plant_a_step], dim=0)
        plant_b_event = torch.cat([pad_e, plant_b_step], dim=0)
        defuse_active = torch.cat([armed_any[:1] & (def_prog[:1] > 0.04), def_step], dim=0)
    else:
        heat_all = torch.zeros((t_len, n_envs, n_act), dtype=torch.float32, device=device)
        kill_event = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
        enemy_death_event = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
        ally_death_event = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
        plant_a_event = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
        plant_b_event = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
        defuse_active = armed_any & (def_prog > 0.04)

    combat_raw = _scatter_grid(ag_xy, heat_all, grid_size)
    combat_mass = combat_raw.sum(dim=-1)
    combat_event = (heat_all > 0.015).any(dim=-1) | kill_event
    combat_grid = combat_raw / combat_mass.unsqueeze(-1).clamp_min(1e-6)
    combat_grid = torch.where((combat_mass > 1e-6).unsqueeze(-1), combat_grid, torch.zeros_like(combat_grid))

    # Enemy site majority {0=A, 1=B, 2=Split}
    da2 = ((ag_xy - sa_xy.unsqueeze(2)) ** 2).sum(dim=-1)
    db2 = ((ag_xy - sb_xy.unsqueeze(2)) ** 2).sum(dim=-1)
    cnt_a = (enemy_alive & (da2 <= db2)).sum(dim=-1)
    cnt_b = (enemy_alive & (db2 < da2)).sum(dim=-1)
    enemy_site_maj = torch.full((t_len, n_envs), 2, dtype=torch.long, device=device)
    enemy_site_maj = torch.where(cnt_a > cnt_b, torch.zeros_like(enemy_site_maj), enemy_site_maj)
    enemy_site_maj = torch.where(cnt_b > cnt_a, torch.ones_like(enemy_site_maj), enemy_site_maj)

    # Headcount delta clamped to [-5..+5]; HP normalized by per-env team size (gs[13]*12) when present.
    delta = (ally_cnt - enemy_cnt).clamp(-PYRAMID_DELTA_RADIUS, PYRAMID_DELTA_RADIUS)
    alive_delta_bin = (delta + PYRAMID_DELTA_RADIUS).long()
    ts_per_env = gs[:, :, 13] * 12.0
    ts_denom = torch.where(ts_per_env > 0.5, ts_per_env, torch.full_like(ts_per_env, float(ts))).clamp_min(1.0)
    team_hp_ratio = ((ag_hp * ally_alive.float()).sum(dim=-1) / ts_denom).clamp(0.0, 1.0)
    enemy_hp_ratio = ((ag_hp * enemy_alive.float()).sum(dim=-1) / ts_denom).clamp(0.0, 1.0)

    # Point-event normalized coordinates for Quadtree-16 (4x4 -> 4x4 -> 4x4) localization.
    ag_xy_c = ag_xy.clamp(0.0, 1.0 - 1e-6)
    kill_xy_norm = torch.zeros((t_len, n_envs, 2), dtype=torch.float32, device=device)
    contact_xy_norm = torch.zeros((t_len, n_envs, 2), dtype=torch.float32, device=device)
    if t_len > 1:
        died_enemy_full = torch.cat([torch.zeros((1, n_envs, n_act), dtype=torch.bool, device=device), died_enemy], dim=0)
        en_die_idx = died_enemy_full.float().argmax(dim=-1, keepdim=True)
        kill_xy_norm = torch.gather(ag_xy_c, 2, en_die_idx.unsqueeze(-1).expand(t_len, n_envs, 1, 2)).squeeze(2)
        kill_xy_norm = torch.where(enemy_death_event.unsqueeze(-1), kill_xy_norm, torch.zeros_like(kill_xy_norm))

        hit_idx = heat_all.argmax(dim=-1, keepdim=True)
        contact_xy_norm = torch.gather(ag_xy_c, 2, hit_idx.unsqueeze(-1).expand(t_len, n_envs, 1, 2)).squeeze(2)
        contact_xy_norm = torch.where(combat_event.unsqueeze(-1), contact_xy_norm, torch.zeros_like(contact_xy_norm))

    plant_xy_norm = torch.where(
        plant_a_event.unsqueeze(-1),
        sa_xy.clamp(0.0, 1.0 - 1e-6),
        torch.where(plant_b_event.unsqueeze(-1), sb_xy.clamp(0.0, 1.0 - 1e-6), torch.zeros_like(sa_xy)),
    )

    return StepSignals(
        enemy_grid=enemy_grid,
        ally_grid=ally_grid,
        combat_grid=combat_grid,
        combat_event=combat_event,
        kill_event=kill_event,
        enemy_death_event=enemy_death_event,
        ally_death_event=ally_death_event,
        plant_a_event=plant_a_event,
        plant_b_event=plant_b_event,
        any_plant_event=plant_a_event | plant_b_event,
        armed_a=armed_a,
        armed_b=armed_b,
        defuse_active=defuse_active,
        enemy_site_maj=enemy_site_maj,
        enemy_valid=enemy_valid,
        ally_valid=ally_valid,
        alive_delta_bin=alive_delta_bin,
        team_hp_ratio=team_hp_ratio,
        enemy_hp_ratio=enemy_hp_ratio,
        kill_xy_norm=kill_xy_norm,
        contact_xy_norm=contact_xy_norm,
        plant_xy_norm=plant_xy_norm,
    )


def compute_discounted_successor_targets(
    signal_seq: torch.Tensor,
    done_seq: torch.Tensor,
    gammas: tuple[float, ...] = PYRAMID_GAMMAS,
    *,
    normalize_dist: bool = True,
    censored_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unbounded reverse-EMA discounted future histograms in ``O(T)``.

    For each ``t`` and ``gamma``:
        ``S_g[t] = signal[t] + gamma * (1 - done[t]) * S_g[t + 1]``

    Strictly resets at every ``done[t] == True`` so zero future mass leaks across
    episode boundaries. Supports ``gamma == 1.0`` (entire remaining round).

    Args:
        signal_seq: ``(T, E, C)`` non-negative per-tick signal/distribution.
        done_seq: ``(T, E)`` or ``(T, E, A)`` bool episode-end mask (True on final tick).
        gammas: tuple of discounts in ``[0.0, 1.0]``.
        normalize_dist: if True, normalize each ``(t, e)`` slice to sum to 1.0 where mass > 0.
    Returns:
        ``(targets (G, T, E, C), valid (G, T, E) bool)``.
    """
    if signal_seq.ndim != 3:
        raise ValueError(f"signal_seq must be (T, E, C), got {tuple(signal_seq.shape)}")
    t_len, n_envs, n_ch = signal_seq.shape
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    if d_env.shape != (t_len, n_envs):
        raise ValueError(f"done_seq must match ({t_len}, {n_envs}), got {tuple(d_env.shape)}")

    n_g = len(gammas)
    out = signal_seq.new_zeros((n_g, t_len, n_envs, n_ch), dtype=torch.float32)
    valid = torch.zeros((n_g, t_len, n_envs), dtype=torch.bool, device=signal_seq.device)
    if t_len == 0:
        return out, valid

    sig_f = signal_seq.to(torch.float32)
    cont = (~d_env).to(torch.float32).unsqueeze(-1)  # (T, E, 1)
    saw_done_seq = torch.zeros((t_len, n_envs), dtype=torch.bool, device=signal_seq.device)
    if censored_tail:
        sd = torch.zeros((n_envs,), dtype=torch.bool, device=signal_seq.device)
        for t in range(t_len - 1, -1, -1):
            sd = sd | d_env[t]
            saw_done_seq[t] = sd
    rem_ticks = (t_len - torch.arange(t_len, device=signal_seq.device)).unsqueeze(1).expand(t_len, n_envs)
    for gi, gamma in enumerate(gammas):
        g = float(gamma)
        if not (0.0 <= g <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        acc = torch.zeros((n_envs, n_ch), dtype=torch.float32, device=signal_seq.device)
        for t in range(t_len - 1, -1, -1):
            acc = sig_f[t] + g * cont[t] * acc
            out[gi, t] = acc
        mass = out[gi].sum(dim=-1)
        v_mask = mass > 1e-6
        if censored_tail:
            # Per-gamma right-censoring: gamma=1.0 needs round end; gamma in (0, 1)
            # needs either an observed episode end or >= ceil(2.0 / (1 - gamma)) ticks
            # (~86.5% of geometric tail mass) before chunk truncation.
            if g >= 1.0:
                v_mask = v_mask & saw_done_seq
            elif g > 0.0:
                req_ticks = int(math.ceil(2.0 / (1.0 - g)))
                v_mask = v_mask & (saw_done_seq | (rem_ticks >= req_ticks))
        valid[gi] = v_mask
        if normalize_dist:
            out[gi] = torch.where(
                v_mask.unsqueeze(-1),
                out[gi] / mass.unsqueeze(-1).clamp_min(1e-6),
                torch.zeros_like(out[gi]),
            )
    return out, valid


def compute_time_to_event_bins(
    event_seq: torch.Tensor,
    done_seq: torch.Tensor,
    edges: tuple[int, ...] = SURVIVAL_BIN_EDGES_TICKS,
    *,
    censored_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute discrete unbounded time-to-next-event survival bins in ``O(T)``.

    Bins:
      - ``0``: ``0 <= dt < edges[0]``
      - ``k``: ``edges[k-1] <= dt < edges[k]``
      - ``len(edges)``: ``dt >= edges[-1]`` (still observed before episode end!)
      - ``len(edges) + 1``: ``never`` (no event occurred before episode end)

    If ``censored_tail=True``, positions whose episode does NOT end with
    ``done=True`` before the chunk ends and saw no event are marked invalid
    (right-censored) instead of falsely labeled ``never``.
    """
    t_len, n_envs = event_seq.shape
    device = event_seq.device
    ev = event_seq.bool()
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    n_edges = len(edges)
    never_bin = n_edges + 1

    bins = torch.full((t_len, n_envs), never_bin, dtype=torch.long, device=device)
    valid = torch.ones((t_len, n_envs), dtype=torch.bool, device=device)
    if t_len == 0:
        return bins, valid

    big = t_len + 1
    next_dist = torch.full((n_envs,), big, dtype=torch.long, device=device)
    saw_done = torch.zeros((n_envs,), dtype=torch.bool, device=device)

    for t in range(t_len - 1, -1, -1):
        dt = d_env[t]
        # Episode boundary: future events past done[t] belong to the next round.
        next_dist = torch.where(dt, torch.full_like(next_dist, big), next_dist + 1)
        saw_done = torch.where(dt, torch.ones_like(saw_done), saw_done)
        next_dist = torch.where(ev[t], torch.zeros_like(next_dist), next_dist)

        has_ev = next_dist < big
        ev_cls = torch.full((n_envs,), n_edges, dtype=torch.long, device=device)
        for k in range(n_edges - 1, -1, -1):
            ev_cls = torch.where(next_dist < int(edges[k]), torch.full_like(ev_cls, k), ev_cls)
        bins[t] = torch.where(has_ev, ev_cls, torch.full_like(ev_cls, never_bin))
        if censored_tail:
            valid[t] = has_ev | saw_done
    return bins, valid


def compute_hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = PYRAMID_HP_BINS,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Compute HL-Gauss smooth categorical target distributions (Farebrother et al., 2024)."""
    k = int(num_bins)
    if k < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    span = float(vmax) - float(vmin)
    if span <= 0:
        raise ValueError(f"vmax ({vmax}) must exceed vmin ({vmin})")
    v = values.to(torch.float32).clamp(float(vmin), float(vmax))
    edges = torch.linspace(float(vmin), float(vmax), k + 1, device=v.device, dtype=torch.float32)
    bin_w = span / float(k)
    sigma = max(1e-5, float(sigma_ratio) * bin_w)
    inv_denom = 1.0 / (math.sqrt(2.0) * sigma)

    cdf = 0.5 * (1.0 + torch.erf((edges - v.unsqueeze(-1)) * inv_denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def infer_enemy_intent_labels(
    signals: StepSignals,
    done_seq: torch.Tensor,
    team_env: torch.Tensor | int = 0,
    lookahead_ticks: int = 240,
    *,
    censored_tail: bool = False,
    min_window_ticks: int = 20,
    min_censored_window: int = 60,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Role-aware self-supervised enemy macro-intent labels from future episode trace.

    In TactiSwarm, engine-blue / displayed Red-T (team 0) attacks/plants and
    engine-red / displayed Blue-CT (team 1) defends/defuses (``sim/core_step.inc``):
      - Learner **team 0** (enemy = engine-red / displayed Blue-CT defender): plant
        events belong to learner, so defender ``EXEC_A/B`` derives strictly from
        defender site majority; once armed, defender is in ``RETAKE``.
      - Learner **team 1** (enemy = engine-blue / displayed Red-T attacker): attacker
        ``EXEC_A/B`` may use plant events + site majority; once armed, attacker is in
        ``POST_PLANT_DEF`` (never ``RETAKE``, even while defenders defuse).
    """
    if int(lookahead_ticks) < 1:
        raise ValueError(f"lookahead_ticks must be >= 1, got {lookahead_ticks}")
    if int(min_window_ticks) < 1:
        raise ValueError(f"min_window_ticks must be >= 1, got {min_window_ticks}")
    t_len, n_envs = signals.enemy_site_maj.shape
    device = signals.enemy_site_maj.device
    teams = _coerce_team_env(team_env, n_envs, device)
    enemy_is_attacker = (teams == 1).view(1, n_envs)
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    labels = torch.zeros((t_len, n_envs), dtype=torch.long, device=device)
    valid = signals.enemy_valid.clone()
    if t_len == 0:
        return labels, valid

    maj = signals.enemy_site_maj  # 0=A, 1=B, 2=Split
    pa_cs = F.pad(signals.plant_a_event.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    pb_cs = F.pad(signals.plant_b_event.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    cb_cs = F.pad(signals.combat_event.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    ma_cs = F.pad((maj == 0).to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    mb_cs = F.pad((maj == 1).to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))

    # Precompute episode end index (inclusive) and whether an actual done occurs.
    ep_end = torch.empty((t_len, n_envs), dtype=torch.long, device=device)
    saw_done_seq = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
    cur_end = torch.full((n_envs,), t_len - 1, dtype=torch.long, device=device)
    cur_saw = torch.zeros((n_envs,), dtype=torch.bool, device=device)
    for t in range(t_len - 1, -1, -1):
        dt = d_env[t]
        cur_end = torch.where(dt, torch.full_like(cur_end, t), cur_end)
        cur_saw = cur_saw | dt
        ep_end[t] = cur_end
        saw_done_seq[t] = cur_saw

    idx_t = torch.arange(t_len, device=device).unsqueeze(1).expand(t_len, n_envs)
    win_end = torch.minimum(ep_end, idx_t + int(lookahead_ticks))  # inclusive
    e_arange = torch.arange(n_envs, device=device).unsqueeze(0).expand(t_len, n_envs)

    def _win_sum(cs: torch.Tensor) -> torch.Tensor:
        return cs[win_end + 1, e_arange] - cs[idx_t, e_arange]

    n_pa = _win_sum(pa_cs)
    n_pb = _win_sum(pb_cs)
    n_cb = _win_sum(cb_cs)
    n_ma = _win_sum(ma_cs)
    n_mb = _win_sum(mb_cs)
    win_len = (win_end - idx_t + 1).float()
    # Require >=min_window_ticks (default 20 = 1.0s) of future trace so short tail stubs
    # don't emit overconfident EXEC labels; if chunk lacks done and censored_tail=True,
    # require >= min(lookahead_ticks, max(min_window_ticks, min_censored_window)).
    valid = valid & (win_len >= float(min_window_ticks))
    if censored_tail:
        cens_req = float(min(int(lookahead_ticks), max(int(min_window_ticks), int(min_censored_window))))
        valid = valid & (saw_done_seq | (win_len >= cens_req))
    armed_now = signals.armed_a | signals.armed_b

    # Both A and B held substantial share (>=15% each) within window -> fake/rotate.
    flipped = (n_ma.float() >= 0.15 * win_len) & (n_mb.float() >= 0.15 * win_len) & (n_ma >= 6) & (n_mb >= 6)
    enemy_plant_a = enemy_is_attacker & (n_pa > 0)
    enemy_plant_b = enemy_is_attacker & (n_pb > 0)
    exec_a = enemy_plant_a | ((n_ma > n_mb) & (n_ma.float() >= 0.55 * win_len))
    exec_b = enemy_plant_b | ((n_mb > n_ma) & (n_mb.float() >= 0.55 * win_len))
    split_push = (~exec_a) & (~exec_b) & (n_cb > 0)

    cls = torch.full((t_len, n_envs), INTENT_HOLD_SPLIT, dtype=torch.long, device=device)
    cls = torch.where(split_push, torch.full_like(cls, INTENT_SPLIT_PUSH), cls)
    cls = torch.where(exec_a, torch.full_like(cls, INTENT_EXEC_A), cls)
    cls = torch.where(exec_b, torch.full_like(cls, INTENT_EXEC_B), cls)
    cls = torch.where(flipped, torch.full_like(cls, INTENT_FAKE_OR_ROTATE), cls)
    armed_cls = torch.where(
        enemy_is_attacker,
        torch.full_like(cls, INTENT_POST_PLANT_DEF),
        torch.full_like(cls, INTENT_RETAKE),
    )
    cls = torch.where(armed_now, armed_cls, cls)
    return cls, valid


def _future_any_in_episode(
    event_seq: torch.Tensor,
    done_seq: torch.Tensor,
    *,
    censored_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(occurred_before_round_end float {0,1}, valid bool)`` in ``O(T)``."""
    t_len, n_envs = event_seq.shape
    device = event_seq.device
    ev = event_seq.bool()
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    out = torch.zeros((t_len, n_envs), dtype=torch.float32, device=device)
    valid = torch.ones((t_len, n_envs), dtype=torch.bool, device=device)
    seen = torch.zeros((n_envs,), dtype=torch.bool, device=device)
    saw_done = torch.zeros((n_envs,), dtype=torch.bool, device=device)
    for t in range(t_len - 1, -1, -1):
        dt = d_env[t]
        seen = torch.where(dt, ev[t], seen | ev[t])
        saw_done = torch.where(dt, torch.ones_like(saw_done), saw_done)
        out[t] = seen.float()
        if censored_tail:
            valid[t] = seen | saw_done
    return out, valid


def build_horizon_pyramid_targets(
    global_state_seq: torch.Tensor,
    done_seq: torch.Tensor,
    team_env: torch.Tensor | int,
    team_size: int,
    *,
    map_size_norm: float | torch.Tensor = 1.0,
    grid_size: int = PYRAMID_GRID_SIZE,
    horizons: tuple[int, ...] = PYRAMID_FIXED_HORIZONS,
    gammas: tuple[float, ...] = PYRAMID_GAMMAS,
    win_seq: torch.Tensor | None = None,
    win_valid_seq: torch.Tensor | None = None,
    reason_seq: torch.Tensor | None = None,
    raw_winner_seq: torch.Tensor | None = None,
    raw_reason_seq: torch.Tensor | None = None,
    static_tiles: torch.Tensor | None = None,
    walkable_mask: torch.Tensor | None = None,
    censored_tail: bool = True,
) -> HorizonPyramidTargets:
    """Build all multi-horizon distributional targets (Families 1–6) from ``global_state``.

    Terminal labels accept either pre-mapped learner-relative ``win_seq`` +
    required ``win_valid_seq`` and mapped ``reason_seq`` (``[0..3]`` or ``-1``),
    OR raw C99 sim codes via ``raw_winner_seq`` (``0=Blue, 1=Red, -1=draw``) and
    ``raw_reason_seq`` (``1,2=elim, 3=detonate, 4=defuse, 5=timeout``).
    When ``walkable_mask`` (``(E, G*G)`` or ``(T, E, G*G)`` bool) is supplied,
    geodesic diffusion reuses it directly without pooling ``static_tiles``.
    """
    if win_seq is not None and raw_winner_seq is not None:
        raise ValueError("Pass either win_seq or raw_winner_seq, not both")
    if reason_seq is not None and raw_reason_seq is not None:
        raise ValueError("Pass either reason_seq or raw_reason_seq, not both")
    if win_seq is not None and win_valid_seq is None:
        raise ValueError(
            "win_valid_seq is required whenever win_seq is provided (prevents silent draw-as-loss bugs)"
        )
    t_len, n_envs, _ = global_state_seq.shape
    device = global_state_seq.device
    teams = _coerce_team_env(team_env, n_envs, device)
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    if raw_winner_seq is not None:
        win_seq, win_valid_seq = map_sim_winner_to_learner(raw_winner_seq.to(device=device), teams)
    if raw_reason_seq is not None:
        reason_seq = map_sim_win_reason(raw_reason_seq.to(device=device))

    signals = extract_step_signals(
        global_state_seq,
        teams,
        team_size,
        map_size_norm=map_size_norm,
        grid_size=grid_size,
        done_seq=d_env,
    )

    # Family 1: unbounded discounted spatial & combat successor distributions
    enemy_occ_succ, enemy_occ_valid = compute_discounted_successor_targets(
        signals.enemy_grid, d_env, gammas, censored_tail=censored_tail
    )
    ally_occ_succ, ally_occ_valid = compute_discounted_successor_targets(
        signals.ally_grid, d_env, gammas, censored_tail=censored_tail
    )
    combat_heat_succ, combat_heat_valid = compute_discounted_successor_targets(
        signals.combat_grid, d_env, gammas, censored_tail=censored_tail
    )
    # Optional wall-respecting geodesic diffusion (spatial twin of Reverse-EMA).
    if (walkable_mask is not None or static_tiles is not None) and t_len > 0 and n_envs > 0:
        if walkable_mask is not None:
            walk_mask = walkable_mask.to(device=device, dtype=torch.bool)
        else:
            assert static_tiles is not None
            # Crop padded tile buffers (e.g. 128x128 simulator arrays) to each env's logical
            # map size (64/96/112/128) so wall masks align cell-for-cell with occupancy grids.
            st_dev = static_tiles.to(device=device)
            if st_dev.ndim == 2:
                st_dev = st_dev.unsqueeze(0).unsqueeze(0).expand(t_len, n_envs, -1, -1)
            elif st_dev.ndim == 3:
                if st_dev.shape[0] == 1 and n_envs > 1:
                    st_dev = st_dev.unsqueeze(0).expand(t_len, n_envs, -1, -1)
                elif st_dev.shape[0] == n_envs:
                    st_dev = st_dev.unsqueeze(0).expand(t_len, n_envs, -1, -1)
                elif st_dev.shape[0] == t_len and n_envs == 1:
                    st_dev = st_dev.unsqueeze(1)
            if isinstance(map_size_norm, torch.Tensor):
                ms_d = map_size_norm.to(device=device, dtype=torch.float32)
                if ms_d.ndim != 2:
                    ms_d = ms_d.reshape(-1)
                    if ms_d.shape == (1,):
                        ms_d = ms_d.expand(n_envs)
                logical_dims = (ms_d * 64.0).round().long()
            else:
                logical_dims = int(round(float(map_size_norm) * 64.0))
            walk_mask = build_episode_walkable_mask(
                st_dev,
                d_env,
                grid_size=grid_size,
                logical_dims=logical_dims,
            )
        if walk_mask.ndim == 1:
            walk_mask = walk_mask.view(1, 1, grid_size * grid_size).expand(t_len, n_envs, grid_size * grid_size)
        elif walk_mask.ndim == 2:
            walk_mask = walk_mask.unsqueeze(0).expand(t_len, n_envs, grid_size * grid_size)
        enemy_occ_succ = enemy_occ_succ.clone()
        combat_heat_succ = combat_heat_succ.clone()
        for gi, g in enumerate(gammas):
            diff_steps = 1 if g < 0.97 else (2 if g < 0.992 else (3 if g < 0.998 else 4))
            enemy_occ_succ[gi] = torch.where(
                enemy_occ_valid[gi].unsqueeze(-1),
                diffuse_geodesic_grid(enemy_occ_succ[gi], walk_mask, steps=diff_steps, alpha=0.35),
                enemy_occ_succ[gi],
            )
            combat_heat_succ[gi] = torch.where(
                combat_heat_valid[gi].unsqueeze(-1),
                diffuse_geodesic_grid(combat_heat_succ[gi], walk_mask, steps=diff_steps, alpha=0.35),
                combat_heat_succ[gi],
            )

    # Fixed-horizon targets masked strictly across episode boundaries via O(1) prefix sum
    d_cs = F.pad(d_env.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
    n_h = len(horizons)
    site_maj_fixed = torch.full((n_h, t_len, n_envs), 2, dtype=torch.long, device=device)
    site_maj_valid = torch.zeros((n_h, t_len, n_envs), dtype=torch.bool, device=device)
    alive_delta_fixed = torch.full((n_h, t_len, n_envs), PYRAMID_DELTA_RADIUS, dtype=torch.long, device=device)
    alive_delta_valid = torch.zeros((n_h, t_len, n_envs), dtype=torch.bool, device=device)
    enemy_hp_hl = torch.zeros((n_h, t_len, n_envs, PYRAMID_HP_BINS), dtype=torch.float32, device=device)
    team_hp_hl = torch.zeros((n_h, t_len, n_envs, PYRAMID_HP_BINS), dtype=torch.float32, device=device)
    hp_valid = torch.zeros((n_h, t_len, n_envs), dtype=torch.bool, device=device)

    all_enemy_hp = compute_hl_gauss_targets(signals.enemy_hp_ratio, PYRAMID_HP_BINS)
    all_team_hp = compute_hl_gauss_targets(signals.team_hp_ratio, PYRAMID_HP_BINS)

    for hi, h in enumerate(horizons):
        hh = int(h)
        if hh < 1:
            raise ValueError(f"horizon must be >= 1, got {h}")
        if hh >= t_len:
            continue
        n_s = t_len - hh
        no_done = (d_cs[hh : hh + n_s] - d_cs[:n_s]) == 0
        no_done_u = no_done.unsqueeze(-1)
        site_maj_fixed[hi, :n_s] = signals.enemy_site_maj[hh : hh + n_s]
        site_maj_valid[hi, :n_s] = no_done & signals.enemy_valid[hh : hh + n_s]
        alive_delta_fixed[hi, :n_s] = signals.alive_delta_bin[hh : hh + n_s]
        alive_delta_valid[hi, :n_s] = no_done
        hp_valid[hi, :n_s] = no_done
        enemy_hp_hl[hi, :n_s] = torch.where(no_done_u, all_enemy_hp[hh : hh + n_s], torch.zeros_like(enemy_hp_hl[hi, :n_s]))
        team_hp_hl[hi, :n_s] = torch.where(no_done_u, all_team_hp[hh : hh + n_s], torch.zeros_like(team_hp_hl[hi, :n_s]))

    # Family 2: unbounded time-to-event survival hazard bins
    tte_contact_bin, tte_contact_valid = compute_time_to_event_bins(
        signals.combat_event, d_env, censored_tail=censored_tail
    )
    tte_kill_bin, tte_kill_valid = compute_time_to_event_bins(
        signals.enemy_death_event, d_env, censored_tail=censored_tail
    )
    tte_ally_death_bin, tte_ally_death_valid = compute_time_to_event_bins(
        signals.ally_death_event, d_env, censored_tail=censored_tail
    )

    # Family 3: objective future occurrences & time-to-plant survival bins
    plant_a_future, v_pa = _future_any_in_episode(signals.plant_a_event, d_env, censored_tail=censored_tail)
    plant_b_future, v_pb = _future_any_in_episode(signals.plant_b_event, d_env, censored_tail=censored_tail)
    defuse_future, v_df = _future_any_in_episode(signals.defuse_active, d_env, censored_tail=censored_tail)
    obj_valid = v_pa & v_pb & v_df
    tte_plant_bin, tte_plant_valid = compute_time_to_event_bins(
        signals.any_plant_event, d_env, censored_tail=censored_tail
    )

    # Family 4: role-aware self-supervised enemy strategic intent
    enemy_intent, enemy_intent_valid = infer_enemy_intent_labels(
        signals, d_env, team_env=teams, censored_tail=censored_tail
    )

    # Family 5: unbounded H = round_end terminal outcome (propagated backward from done ticks)
    # Track win and reason validity independently so draws (winner=-1/2) or missing reasons (-1)
    # never become confident fake losses or REASON_ELIM (0) labels!
    terminal_win_valid = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
    terminal_reason_valid = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
    terminal_win: torch.Tensor | None = None
    terminal_reason: torch.Tensor | None = None
    if win_seq is not None:
        terminal_win = torch.zeros((t_len, n_envs), dtype=torch.float32, device=device)
    if reason_seq is not None:
        r_chk = reason_seq.to(torch.long)
        if r_chk.numel() > 0 and bool(((r_chk < -1) | (r_chk >= PYRAMID_OUTCOME_REASON_CLASSES)).any().item()):
            raise ValueError("reason_seq must use mapped classes [0..3] (or -1 invalid); use map_sim_win_reason()")
        terminal_reason = torch.zeros((t_len, n_envs), dtype=torch.long, device=device)
    if win_seq is not None or reason_seq is not None:
        cur_w = torch.zeros((n_envs,), dtype=torch.float32, device=device)
        cur_wv = torch.zeros((n_envs,), dtype=torch.bool, device=device)
        cur_r = torch.zeros((n_envs,), dtype=torch.long, device=device)
        cur_rv = torch.zeros((n_envs,), dtype=torch.bool, device=device)
        for t in range(t_len - 1, -1, -1):
            dt = d_env[t]
            if win_seq is not None:
                wv_t = win_valid_seq[t].bool() if win_valid_seq is not None else torch.ones((n_envs,), dtype=torch.bool, device=device)
                cur_wv = torch.where(dt, wv_t, cur_wv)
                cur_w = torch.where(dt, torch.where(wv_t, win_seq[t].to(torch.float32), torch.zeros_like(cur_w)), cur_w)
                terminal_win[t] = cur_w
                terminal_win_valid[t] = cur_wv
            if reason_seq is not None:
                rt = reason_seq[t].to(torch.long)
                rv_t = rt >= 0
                cur_rv = torch.where(dt, rv_t, cur_rv)
                cur_r = torch.where(dt, torch.where(rv_t, rt, torch.zeros_like(cur_r)), cur_r)
                terminal_reason[t] = cur_r
                terminal_reason_valid[t] = cur_rv
    if win_seq is not None and reason_seq is not None:
        terminal_valid = terminal_win_valid & terminal_reason_valid
    elif win_seq is not None:
        terminal_valid = terminal_win_valid
    else:
        terminal_valid = terminal_reason_valid

    next_kill_q16, next_kill_q16_valid = compute_next_event_quadtree16(
        signals.enemy_death_event, signals.kill_xy_norm, d_env
    )
    next_contact_q16, next_contact_q16_valid = compute_next_event_quadtree16(
        signals.combat_event, signals.contact_xy_norm, d_env
    )
    next_plant_q16, next_plant_q16_valid = compute_next_event_quadtree16(
        signals.any_plant_event, signals.plant_xy_norm, d_env
    )

    return HorizonPyramidTargets(
        horizons=horizons,
        gammas=gammas,
        grid_size=grid_size,
        enemy_occ_succ=enemy_occ_succ,
        enemy_occ_valid=enemy_occ_valid,
        ally_occ_succ=ally_occ_succ,
        ally_occ_valid=ally_occ_valid,
        combat_heat_succ=combat_heat_succ,
        combat_heat_valid=combat_heat_valid,
        site_maj_fixed=site_maj_fixed,
        site_maj_valid=site_maj_valid,
        tte_contact_bin=tte_contact_bin,
        tte_contact_valid=tte_contact_valid,
        tte_kill_bin=tte_kill_bin,
        tte_kill_valid=tte_kill_valid,
        tte_ally_death_bin=tte_ally_death_bin,
        tte_ally_death_valid=tte_ally_death_valid,
        alive_delta_fixed=alive_delta_fixed,
        alive_delta_valid=alive_delta_valid,
        enemy_hp_hl=enemy_hp_hl,
        team_hp_hl=team_hp_hl,
        hp_valid=hp_valid,
        plant_a_future=plant_a_future,
        plant_b_future=plant_b_future,
        defuse_future=defuse_future,
        obj_valid=obj_valid,
        tte_plant_bin=tte_plant_bin,
        tte_plant_valid=tte_plant_valid,
        enemy_intent=enemy_intent,
        enemy_intent_valid=enemy_intent_valid,
        terminal_win=terminal_win,
        terminal_win_valid=terminal_win_valid,
        terminal_reason=terminal_reason,
        terminal_reason_valid=terminal_reason_valid,
        terminal_valid=terminal_valid,
        next_kill_q16=next_kill_q16,
        next_kill_q16_valid=next_kill_q16_valid,
        next_contact_q16=next_contact_q16,
        next_contact_q16_valid=next_contact_q16_valid,
        next_plant_q16=next_plant_q16,
        next_plant_q16_valid=next_plant_q16_valid,
    )


def compute_calibration_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    num_ece_bins: int = 10,
) -> dict[str, float]:
    """Compute proper calibration metrics for categorical predictions.

    Supports integer class labels ``targets (...,)`` OR soft probability target
    distributions ``targets (..., K)`` matching ``probs (..., K)`` (for soft
    targets, ``nll`` is cross-entropy).
    """
    p = probs.detach().to(torch.float32)
    k = p.shape[-1]
    p_flat = p.reshape(-1, k).clamp_min(1e-8)
    p_flat = p_flat / p_flat.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    if mask is not None:
        m = mask.detach().bool().reshape(-1)
        if not m.any():
            return {"n": 0.0, "nll": 0.0, "brier": 0.0, "top1": 0.0, "ece": 0.0, "entropy_bits": 0.0}
        p_flat = p_flat[m]
        if targets.ndim == probs.ndim:
            t_soft = targets.detach().to(torch.float32).reshape(-1, k)[m]
            t_idx = t_soft.argmax(dim=-1)
        else:
            t_idx = targets.detach().to(torch.long).reshape(-1)[m]
            if bool(((t_idx < 0) | (t_idx >= k)).any().item()):
                raise ValueError(f"target class indices out of range [0, {k - 1}]")
            t_soft = F.one_hot(t_idx, num_classes=k).to(torch.float32)
    else:
        if p_flat.shape[0] == 0:
            return {"n": 0.0, "nll": 0.0, "brier": 0.0, "top1": 0.0, "ece": 0.0, "entropy_bits": 0.0}
        if targets.ndim == probs.ndim:
            t_soft = targets.detach().to(torch.float32).reshape(-1, k)
            t_idx = t_soft.argmax(dim=-1)
        else:
            t_idx = targets.detach().to(torch.long).reshape(-1)
            if bool(((t_idx < 0) | (t_idx >= k)).any().item()):
                raise ValueError(f"target class indices out of range [0, {k - 1}]")
            t_soft = F.one_hot(t_idx, num_classes=k).to(torch.float32)

    nll = float((-(t_soft * p_flat.log()).sum(dim=-1)).mean().item())
    brier = float(((p_flat - t_soft) ** 2).sum(dim=-1).mean().item())
    conf, pred = p_flat.max(dim=-1)
    correct = (pred == t_idx).to(torch.float32)
    top1 = float(correct.mean().item())
    entropy_bits = float((-(p_flat * (p_flat.log() / math.log(2.0))).sum(dim=-1)).mean().item())

    ece = 0.0
    n_tot = float(p_flat.shape[0])
    edges = torch.linspace(0.0, 1.0, int(num_ece_bins) + 1, device=p_flat.device)
    for b in range(int(num_ece_bins)):
        lo = edges[b]
        hi = edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi if b == int(num_ece_bins) - 1 else conf < hi)
        if in_bin.any():
            ece += float(in_bin.sum().item()) / n_tot * abs(float(correct[in_bin].mean().item() - conf[in_bin].mean().item()))

    return {
        "n": n_tot,
        "nll": nll,
        "brier": brier,
        "top1": top1,
        "ece": ece,
        "entropy_bits": entropy_bits,
    }


def build_targets_from_battle_bundle(
    bundle: dict[str, Any],
    *,
    team: int = 0,
    grid_size: int = PYRAMID_GRID_SIZE,
    horizons: tuple[int, ...] = PYRAMID_FIXED_HORIZONS,
    gammas: tuple[float, ...] = PYRAMID_GAMMAS,
) -> HorizonPyramidTargets:
    """Adapter converting a recorded battle bundle into ``HorizonPyramidTargets``.

    Deduplicates trailing end-of-round hold frames (first frame per tick wins) so
    recorded battles produce exact physical time horizons.
    """
    im = bundle.get("init_map") or {}
    map_w = float(im.get("width") or im.get("w") or 64.0)
    map_h = float(im.get("height") or im.get("h") or 64.0)
    map_size_norm = max(1.0, max(map_w, map_h) / 64.0)
    sa_raw = im.get("site_a") or [map_w * 0.25, map_h * 0.25]
    sb_raw = im.get("site_b") or [map_w * 0.75, map_h * 0.75]

    raw_steps = bundle.get("steps") or []
    steps: list[dict[str, Any]] = []
    last_tick = None
    for st in raw_steps:
        f = st.get("frame") or {}
        tk = int(f.get("tick", len(steps)))
        # Dedupe consecutive identical hold ticks while preserving multi-round tick resets.
        if last_tick is None or tk != last_tick:
            steps.append(st)
            last_tick = tk

    if not steps:
        empty_gs = torch.zeros((0, 1, 128), dtype=torch.float32)
        empty_d = torch.zeros((0, 1), dtype=torch.bool)
        return build_horizon_pyramid_targets(
            empty_gs, empty_d, team, 1, map_size_norm=map_size_norm, grid_size=grid_size, horizons=horizons, gammas=gammas
        )

    # Prefer explicit frame.team_size when present; fall back to counting roster.
    first_frame = steps[0].get("frame") or {}
    first_agents = first_frame.get("agents") or []
    explicit_ts = int(first_frame.get("team_size") or 0)
    if 1 <= explicit_ts <= 12:
        team_size = explicit_ts
    else:
        blue_cnt = sum(1 for a in first_agents if int(a.get("team", 0)) == 0)
        red_cnt = sum(1 for a in first_agents if int(a.get("team", 0)) == 1)
        team_size = max(1, min(12, max(blue_cnt, red_cnt, 1)))
    max_t = max(1, len(steps))

    gs = torch.zeros((len(steps), 1, 128), dtype=torch.float32)
    done = torch.zeros((len(steps), 1), dtype=torch.bool)
    raw_winner = torch.full((len(steps), 1), -1, dtype=torch.long)
    raw_reason = torch.full((len(steps), 1), -1, dtype=torch.long)
    has_outcome = False
    for t, st in enumerate(steps):
        f = st.get("frame") or {}
        sa = f.get("site_a") or sa_raw
        sb = f.get("site_b") or sb_raw
        armed = int(f.get("armed_site") or 0)
        fuse_total = float(f.get("plant_fuse_ticks") or 240.0)
        gs[t, 0, 0] = float(f.get("tick", t)) / float(max_t)
        gs[t, 0, 1] = float(sa[0]) / 64.0
        gs[t, 0, 2] = float(sa[1]) / 64.0
        gs[t, 0, 3] = float(f.get("site_a_prog") or 0.0)
        gs[t, 0, 4] = float(sb[0]) / 64.0
        gs[t, 0, 5] = float(sb[1]) / 64.0
        gs[t, 0, 6] = float(f.get("site_b_prog") or 0.0)
        gs[t, 0, 7] = 1.0 if (f.get("site_a_armed") or armed == 1) else 0.0
        gs[t, 0, 8] = 1.0 if (f.get("site_b_armed") or armed == 2) else 0.0
        gs[t, 0, 9] = float(f.get("defuse_prog") or 0.0)
        gs[t, 0, 10] = float(f.get("fuse_remaining") or 0.0) / max(1.0, fuse_total)
        agents = f.get("agents") or []
        b_alive = 0
        r_alive = 0
        for idx_a, ag in enumerate(agents[: 2 * team_size]):
            alive = bool(ag.get("alive")) and not bool(ag.get("downed"))
            tm = int(ag.get("team", 0))
            if alive:
                if tm == 0:
                    b_alive += 1
                else:
                    r_alive += 1
            off = 16 + idx_a * 4
            gs[t, 0, off + 0] = float(ag.get("x", 0.0)) / 64.0
            gs[t, 0, off + 1] = float(ag.get("y", 0.0)) / 64.0
            max_hp = max(1.0, float(ag.get("max_hp") or 100.0))
            gs[t, 0, off + 2] = (float(ag.get("hp") or 0.0) / max_hp) if alive else 0.0
            gs[t, 0, off + 3] = (1.0 if tm == 0 else -1.0) if alive else 0.0
        gs[t, 0, 11] = float(b_alive) / float(team_size)
        gs[t, 0, 12] = float(r_alive) / float(team_size)
        gs[t, 0, 13] = float(team_size) / 12.0
        if f.get("done"):
            done[t, 0] = True
            if "winner" in f and f["winner"] is not None:
                raw_winner[t, 0] = int(f["winner"])
                has_outcome = True
            if "win_reason" in f and f["win_reason"] is not None:
                raw_reason[t, 0] = int(f["win_reason"])
                has_outcome = True

    win_seq = None
    win_valid_seq = None
    if has_outcome:
        win_seq, win_valid_seq = map_sim_winner_to_learner(raw_winner, team)
    static_tiles: torch.Tensor | None = None
    raw_tiles = im.get("tiles")
    if isinstance(raw_tiles, list) and len(raw_tiles) == int(map_w) * int(map_h):
        static_tiles = torch.tensor(raw_tiles, dtype=torch.uint8).view(1, int(map_h), int(map_w))
    return build_horizon_pyramid_targets(
        gs,
        done,
        team,
        team_size,
        map_size_norm=map_size_norm,
        grid_size=grid_size,
        horizons=horizons,
        gammas=gammas,
        win_seq=win_seq,
        win_valid_seq=win_valid_seq,
        raw_reason_seq=raw_reason if has_outcome else None,
        static_tiles=static_tiles,
        censored_tail=True,
    )


# =============================================================================
# Spatial Pyramid Primitives: Cone Pooling, Quadtree-16, Foveal, Geodesic Diff
# =============================================================================


def resolve_cone_grids(
    grid_size: int,
    gammas: tuple[float, ...] = PYRAMID_GAMMAS,
) -> tuple[int, ...]:
    """Couple spatial resolution to discount horizon (no wasted fine logits at long horizons)."""
    g_hi = int(grid_size)
    if g_hi < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")
    if g_hi >= 4 and g_hi % 2 == 0:
        g_lo = max(4, g_hi // 2) if g_hi >= 8 else g_hi // 2
    else:
        g_lo = g_hi
    return tuple(g_hi if float(gam) <= 0.99 else g_lo for gam in gammas)


def pool_grid_distribution(dist_flat: torch.Tensor, src_g: int, dst_g: int) -> torch.Tensor:
    """Exact mass-conserving block-sum pooling from ``src_g x src_g`` to ``dst_g x dst_g``."""
    sg = int(src_g)
    dg = int(dst_g)
    if sg == dg:
        return dist_flat
    if sg % dg != 0:
        raise ValueError(f"src_g ({sg}) must be divisible by dst_g ({dg})")
    f = sg // dg
    lead = dist_flat.shape[:-1]
    return dist_flat.view(*lead, dg, f, dg, f).sum(dim=(-1, -3)).reshape(*lead, dg * dg)


def encode_quadtree16(xy_norm: torch.Tensor) -> torch.Tensor:
    """Decompose normalized ``[..., 2]`` coords in ``[0, 1]`` into 3-level 4x4 codes ``[..., 3]`` (64x64 exact)."""
    xy = xy_norm.to(torch.float32).clamp(0.0, 1.0 - 1e-6)
    ix = (xy[..., 0] * 64.0).long().clamp(0, 63)
    iy = (xy[..., 1] * 64.0).long().clamp(0, 63)
    c0 = (iy // 16) * 4 + (ix // 16)
    c1 = ((iy // 4) % 4) * 4 + ((ix // 4) % 4)
    c2 = (iy % 4) * 4 + (ix % 4)
    return torch.stack([c0, c1, c2], dim=-1)


def decode_quadtree16_xy(codes: torch.Tensor) -> torch.Tensor:
    """Invert 3-level 4x4 codes ``[..., 3]`` back to cell-center normalized ``[..., 2]`` coords."""
    c0, c1, c2 = codes[..., 0].long(), codes[..., 1].long(), codes[..., 2].long()
    ix = (c0 % 4) * 16 + (c1 % 4) * 4 + (c2 % 4)
    iy = (c0 // 4) * 16 + (c1 // 4) * 4 + (c2 // 4)
    return torch.stack([(ix.float() + 0.5) / 64.0, (iy.float() + 0.5) / 64.0], dim=-1)


def compute_next_event_quadtree16(
    event_seq: torch.Tensor,
    event_xy_norm: torch.Tensor,
    done_seq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(next_event_codes (T, E, 3) long, valid (T, E) bool)`` in ``O(T)`` with zero episode leakage."""
    t_len, n_envs = event_seq.shape
    device = event_seq.device
    ev = event_seq.bool()
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    codes_all = encode_quadtree16(event_xy_norm)
    out = torch.zeros((t_len, n_envs, QUADTREE16_LEVELS), dtype=torch.long, device=device)
    valid = torch.zeros((t_len, n_envs), dtype=torch.bool, device=device)
    if t_len == 0:
        return out, valid
    cur_code = torch.zeros((n_envs, QUADTREE16_LEVELS), dtype=torch.long, device=device)
    cur_valid = torch.zeros((n_envs,), dtype=torch.bool, device=device)
    for t in range(t_len - 1, -1, -1):
        dt = d_env[t]
        cur_valid = torch.where(dt, torch.zeros_like(cur_valid), cur_valid)
        cur_code = torch.where(dt.unsqueeze(-1), torch.zeros_like(cur_code), cur_code)
        et = ev[t]
        cur_valid = cur_valid | et
        cur_code = torch.where(et.unsqueeze(-1), codes_all[t], cur_code)
        out[t] = cur_code
        valid[t] = cur_valid
    return out, valid


def _downsample_walk_mask_single(walk: torch.Tensor, g: int) -> torch.Tensor:
    lead = walk.shape[:-2]
    h, w = int(walk.shape[-2]), int(walk.shape[-1])
    if h == g and w == g:
        return (walk > 0.0).reshape(*lead, g * g)
    if h % g == 0 and w % g == 0:
        fh, fw = h // g, w // g
        return (walk.view(*lead, g, fh, g, fw).sum(dim=(-1, -3)) > 0.0).reshape(*lead, g * g)
    flat = walk.reshape(-1, 1, h, w)
    pooled = F.adaptive_max_pool2d(flat, (g, g))
    return (pooled > 0.0).reshape(*lead, g * g)


def build_walkable_coarse_mask(
    static_tiles: torch.Tensor,
    grid_size: int = PYRAMID_GRID_SIZE,
    *,
    wall_value: int = TILE_WALL_VALUE,
    logical_dims: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Downsample ``(..., H, W)`` tile grid to ``(..., G*G)`` bool walkable mask (open if any tile != wall).

    When ``logical_dims`` is provided (scalar, ``(E,)``, or ``(T, E)`` logical map
    side lengths in tiles), each entry is cropped to ``[:d, :d]`` before pooling
    so padded simulator buffers (e.g. 128x128 holding a 64/96/112 map) align
    exactly with normalized occupancy grids.
    """
    g = int(grid_size)
    if static_tiles.ndim < 2:
        raise ValueError(f"static_tiles must have shape (..., H, W), got {tuple(static_tiles.shape)}")
    lead = static_tiles.shape[:-2]
    h, w = int(static_tiles.shape[-2]), int(static_tiles.shape[-1])
    walk = (static_tiles != int(wall_value)).to(torch.float32)
    if logical_dims is None:
        return _downsample_walk_mask_single(walk, g)

    max_d = min(h, w)
    if isinstance(logical_dims, int):
        d = max(1, min(max_d, int(logical_dims)))
        if d >= h and d >= w:
            return _downsample_walk_mask_single(walk, g)
        return _downsample_walk_mask_single(walk[..., :d, :d], g)

    dims_t = logical_dims.to(device=walk.device, dtype=torch.long).clamp(1, max_d)
    while dims_t.ndim < len(lead):
        dims_t = dims_t.unsqueeze(0)
    if dims_t.shape != lead:
        dims_t = dims_t.expand(*lead)
    out = torch.zeros((*lead, g * g), dtype=torch.bool, device=walk.device)
    for d_val in dims_t.unique().tolist():
        d_i = int(d_val)
        sel = dims_t == d_i
        if not bool(sel.any().item()):
            continue
        sub = walk[sel] if d_i >= h and d_i >= w else walk[sel][..., :d_i, :d_i]
        out[sel] = _downsample_walk_mask_single(sub, g)
    return out


def build_episode_walkable_mask(
    static_tiles: torch.Tensor,
    done_env: torch.Tensor,
    grid_size: int = PYRAMID_GRID_SIZE,
    *,
    wall_value: int = TILE_WALL_VALUE,
    logical_dims: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool ``(T, E, H, W)`` static tiles once per episode segment instead of per tick.

    Avoids allocating a ``(T, E, 128, 128)`` float32 transient at high ``n_envs``
    by pooling only ``t == 0`` and post-``done`` ticks, then propagating each
    segment's ``(G*G,)`` bool mask across its episode via ``cummax``.
    """
    if static_tiles.ndim != 4:
        return build_walkable_coarse_mask(
            static_tiles,
            grid_size=grid_size,
            wall_value=wall_value,
            logical_dims=logical_dims,
        )
    t_len, n_envs = int(static_tiles.shape[0]), int(static_tiles.shape[1])
    g = int(grid_size)
    device = static_tiles.device
    if t_len == 0 or n_envs == 0:
        return torch.zeros((t_len, n_envs, g * g), dtype=torch.bool, device=device)

    d_env = done_env.to(device=device, dtype=torch.bool)
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    if t_len > 1:
        seg_start = torch.cat(
            [torch.ones((1, n_envs), dtype=torch.bool, device=device), d_env[:-1]],
            dim=0,
        )
    else:
        seg_start = torch.ones((1, n_envs), dtype=torch.bool, device=device)

    st_t, st_e = torch.nonzero(seg_start, as_tuple=True)
    seg_tiles = static_tiles[st_t, st_e]  # (M, H, W)
    seg_dims: int | torch.Tensor | None
    if isinstance(logical_dims, torch.Tensor):
        ld = logical_dims.to(device=device)
        if ld.ndim == 0:
            seg_dims = int(ld.item())
        elif ld.ndim == 1:
            if ld.numel() == 1:
                seg_dims = int(ld[0].item())
            else:
                seg_dims = ld[st_e]
        elif ld.ndim == 2:
            seg_dims = ld[st_t, st_e]
        else:
            seg_dims = ld
    else:
        seg_dims = logical_dims

    seg_walk = build_walkable_coarse_mask(
        seg_tiles,
        grid_size=g,
        wall_value=wall_value,
        logical_dims=seg_dims,
    )  # (M, G*G)
    seg_id = torch.zeros((t_len, n_envs), dtype=torch.long, device=device)
    seg_id[st_t, st_e] = torch.arange(seg_walk.shape[0], dtype=torch.long, device=device)
    if t_len > 1:
        seg_id = seg_id.cummax(dim=0).values
    return seg_walk[seg_id]


def slice_horizon_pyramid_targets(
    targets: HorizonPyramidTargets,
    env_idx: torch.Tensor,
) -> HorizonPyramidTargets:
    """Slice precomputed env/squad ``HorizonPyramidTargets`` along dim ``E`` in ``O(1)``."""
    return HorizonPyramidTargets(
        horizons=targets.horizons,
        gammas=targets.gammas,
        grid_size=targets.grid_size,
        enemy_occ_succ=targets.enemy_occ_succ.index_select(2, env_idx),
        enemy_occ_valid=targets.enemy_occ_valid.index_select(2, env_idx),
        ally_occ_succ=targets.ally_occ_succ.index_select(2, env_idx),
        ally_occ_valid=targets.ally_occ_valid.index_select(2, env_idx),
        combat_heat_succ=targets.combat_heat_succ.index_select(2, env_idx),
        combat_heat_valid=targets.combat_heat_valid.index_select(2, env_idx),
        site_maj_fixed=targets.site_maj_fixed.index_select(2, env_idx),
        site_maj_valid=targets.site_maj_valid.index_select(2, env_idx),
        tte_contact_bin=targets.tte_contact_bin.index_select(1, env_idx),
        tte_contact_valid=targets.tte_contact_valid.index_select(1, env_idx),
        tte_kill_bin=targets.tte_kill_bin.index_select(1, env_idx),
        tte_kill_valid=targets.tte_kill_valid.index_select(1, env_idx),
        tte_ally_death_bin=targets.tte_ally_death_bin.index_select(1, env_idx),
        tte_ally_death_valid=targets.tte_ally_death_valid.index_select(1, env_idx),
        alive_delta_fixed=targets.alive_delta_fixed.index_select(2, env_idx),
        alive_delta_valid=targets.alive_delta_valid.index_select(2, env_idx),
        enemy_hp_hl=targets.enemy_hp_hl.index_select(2, env_idx),
        team_hp_hl=targets.team_hp_hl.index_select(2, env_idx),
        hp_valid=targets.hp_valid.index_select(2, env_idx),
        plant_a_future=targets.plant_a_future.index_select(1, env_idx),
        plant_b_future=targets.plant_b_future.index_select(1, env_idx),
        defuse_future=targets.defuse_future.index_select(1, env_idx),
        obj_valid=targets.obj_valid.index_select(1, env_idx),
        tte_plant_bin=targets.tte_plant_bin.index_select(1, env_idx),
        tte_plant_valid=targets.tte_plant_valid.index_select(1, env_idx),
        enemy_intent=targets.enemy_intent.index_select(1, env_idx),
        enemy_intent_valid=targets.enemy_intent_valid.index_select(1, env_idx),
        terminal_win=(
            targets.terminal_win.index_select(1, env_idx)
            if targets.terminal_win is not None
            else None
        ),
        terminal_win_valid=targets.terminal_win_valid.index_select(1, env_idx),
        terminal_reason=(
            targets.terminal_reason.index_select(1, env_idx)
            if targets.terminal_reason is not None
            else None
        ),
        terminal_reason_valid=targets.terminal_reason_valid.index_select(1, env_idx),
        terminal_valid=targets.terminal_valid.index_select(1, env_idx),
        next_kill_q16=targets.next_kill_q16.index_select(1, env_idx),
        next_kill_q16_valid=targets.next_kill_q16_valid.index_select(1, env_idx),
        next_contact_q16=targets.next_contact_q16.index_select(1, env_idx),
        next_contact_q16_valid=targets.next_contact_q16_valid.index_select(1, env_idx),
        next_plant_q16=targets.next_plant_q16.index_select(1, env_idx),
        next_plant_q16_valid=targets.next_plant_q16_valid.index_select(1, env_idx),
    )


def diffuse_geodesic_grid(
    heat_flat: torch.Tensor,
    walkable_mask: torch.Tensor,
    *,
    steps: int = 2,
    alpha: float = 0.35,
) -> torch.Tensor:
    """Wall-respecting 4-neighbor masked heat diffusion strictly conserving probability mass.

    Zero heat enters solid wall cells and zero heat jumps across solid walls.
    """
    if int(steps) <= 0 or float(alpha) <= 0.0:
        return heat_flat
    n_cells = heat_flat.shape[-1]
    g = int(round(math.sqrt(float(n_cells))))
    if g * g != n_cells:
        raise ValueError(f"heat_flat last dim ({n_cells}) must be a square G*G")
    lead = heat_flat.shape[:-1]
    a = float(min(1.0, max(0.0, alpha)))
    h = heat_flat.to(torch.float32).reshape(*lead, g, g)
    w = walkable_mask.to(device=h.device, dtype=torch.float32).reshape(*lead, g, g)
    # Zero initial mass only if cell is wall? Keep mass strictly inside source walkable cells if
    # walkable mask disagrees with a coarse agent position, only forbid leaking INTO solid walls.
    for _ in range(int(steps)):
        # Compute 4-neighbor walkable degree per source cell so outflow splits evenly without wall loss.
        w_pad = F.pad(w, (1, 1, 1, 1), value=0.0)
        up_w = w_pad[..., :-2, 1:-1]
        dn_w = w_pad[..., 2:, 1:-1]
        lt_w = w_pad[..., 1:-1, :-2]
        rt_w = w_pad[..., 1:-1, 2:]
        deg = up_w + dn_w + lt_w + rt_w
        out_unit = torch.where(deg > 0.0, (a * h) / deg.clamp_min(1.0), torch.zeros_like(h))
        stay = torch.where(deg > 0.0, (1.0 - a) * h, h)
        o_pad = F.pad(out_unit, (1, 1, 1, 1), value=0.0)
        inflow = w * (
            o_pad[..., 2:, 1:-1]     # from cell below -> moving up
            + o_pad[..., :-2, 1:-1]  # from cell above -> moving down
            + o_pad[..., 1:-1, 2:]   # from cell right -> moving left
            + o_pad[..., 1:-1, :-2]  # from cell left -> moving right
        )
        h = stay + inflow
    out = h.reshape(*lead, n_cells)
    mass = out.sum(dim=-1, keepdim=True)
    orig_mass = heat_flat.to(torch.float32).sum(dim=-1, keepdim=True)
    return torch.where(
        mass > 1e-8,
        out * (orig_mass / mass.clamp_min(1e-8)),
        heat_flat.to(torch.float32),
    )


def compute_foveal_enemy_targets(
    global_state_seq: torch.Tensor,
    self_obs_seq: torch.Tensor,
    done_seq: torch.Tensor,
    team_env: torch.Tensor | int,
    team_size: int,
    *,
    horizon_ticks: int = FOVEAL_HORIZON_TICKS,
    ring_edges_m: tuple[float, ...] = FOVEAL_RING_EDGES_M,
    num_sectors: int = FOVEAL_NUM_SECTORS,
    post_step_gs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build unbounded heading-aligned log-polar future enemy presence targets (multi-label BCE).

    Uses physical meters (``* 64.0``) from ``self_obs[0,1,4,5,8]`` and
    ``global_state[16+4i]`` so rings ``[0-3m, 3-8m, 8-18m, 18-36m, 36m+inf)``
    remain exact across 64x64, 96x96, and larger maps. Sector 0 is centered on
    the agent's forward heading.

    When ``post_step_gs=True`` (PPO rollout pairing pre-step ``self_obs[t]``
    with post-step ``global_state[t]``), samples ``global_state[t + H - 1]``
    so exactly ``H`` ticks elapse instead of ``H + 1``, and allows ``done`` on
    the target tick itself (whose snapshot is the round's terminal state).

    Returns ``(targets (T, E*ts, R*S) float {0,1}, valid (T, E*ts) bool)``.
    """
    t_len, n_envs, _ = global_state_seq.shape
    ts = int(team_size)
    n_streams = n_envs * ts
    n_rings = len(ring_edges_m) + 1
    n_cells = n_rings * int(num_sectors)
    device = global_state_seq.device
    out = torch.zeros((t_len, n_streams, n_cells), dtype=torch.float32, device=device)
    valid = torch.zeros((t_len, n_streams), dtype=torch.bool, device=device)
    hh = int(horizon_ticks)
    if hh < 0 or n_envs == 0:
        return out, valid
    gs_off = max(0, hh - 1) if post_step_gs else hh
    if t_len <= gs_off:
        return out, valid

    teams = _coerce_team_env(team_env, n_envs, device)
    d_env = done_seq.bool()
    if d_env.ndim == 3:
        d_env = d_env.any(dim=-1)
    n_s = t_len - gs_off
    if gs_off == 0:
        no_done = torch.ones((n_s, n_envs), dtype=torch.bool, device=device)
    else:
        d_cs = F.pad(d_env.to(torch.int32).cumsum(dim=0), (0, 0, 1, 0))
        no_done = (d_cs[gs_off : gs_off + n_s] - d_cs[:n_s]) == 0

    so = self_obs_seq[:n_s].float().view(n_s, n_envs, ts, -1)
    self_x = so[..., 0] * 64.0
    self_y = so[..., 1] * 64.0
    cos_h = so[..., 4]
    sin_h = so[..., 5]
    self_alive = so[..., 8] > 0.5

    n_act = 2 * ts
    gs_f = global_state_seq[gs_off : gs_off + n_s].float()
    ag = gs_f[:, :, 16 : 16 + n_act * 4].reshape(n_s, n_envs, n_act, 4)
    en_x = ag[..., 0] * 64.0  # (n_s, E, n_act)
    en_y = ag[..., 1] * 64.0
    en_sign = ag[..., 3]
    enemy_sign = torch.where(teams == 0, -1.0, 1.0).view(1, n_envs, 1)
    en_alive = (en_sign * enemy_sign) > 0.5  # (n_s, E, n_act)

    # Pairwise displacement in world meters: (n_s, E, ts, n_act)
    dx = en_x.unsqueeze(2) - self_x.unsqueeze(3)
    dy = en_y.unsqueeze(2) - self_y.unsqueeze(3)
    dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
    fwd = dx * cos_h.unsqueeze(3) + dy * sin_h.unsqueeze(3)
    right = -dx * sin_h.unsqueeze(3) + dy * cos_h.unsqueeze(3)

    ang = torch.atan2(right, fwd)  # [-pi, pi), 0 = straight ahead
    n_sec = int(num_sectors)
    sec_w = (2.0 * math.pi) / float(n_sec)
    sector = torch.floor(((ang + 0.5 * sec_w) % (2.0 * math.pi)) / sec_w).long().clamp(0, n_sec - 1)
    edges_t = torch.tensor(ring_edges_m, dtype=torch.float32, device=device)
    ring = torch.bucketize(dist, edges_t).clamp(0, n_rings - 1)
    cell_idx = ring * n_sec + sector  # (n_s, E, ts, n_act)

    pair_valid = en_alive.unsqueeze(2) & self_alive.unsqueeze(3) & no_done.unsqueeze(-1).unsqueeze(-1)
    grid = torch.zeros((n_s, n_envs, ts, n_cells), dtype=torch.float32, device=device)
    grid.scatter_add_(3, cell_idx, pair_valid.float())
    out[:n_s] = (grid > 0.0).float().reshape(n_s, n_streams, n_cells)
    valid[:n_s] = (self_alive & no_done.unsqueeze(-1)).reshape(n_s, n_streams)
    return out, valid


class Quadtree16Head(nn.Module):
    """Exact conditional 4x4 -> 4x4 -> 4x4 Hierarchical Softmax head (48 logits for 64x64!)."""

    def __init__(self, in_dim: int, emb_dim: int = 16) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.emb_dim = int(emb_dim)
        self.head_c0 = _ortho_linear(self.in_dim, QUADTREE16_BRANCHING, std=0.01)
        self.emb_c0 = nn.Embedding(QUADTREE16_BRANCHING, self.emb_dim)
        self.head_c1 = _ortho_linear(self.in_dim + self.emb_dim, QUADTREE16_BRANCHING, std=0.01)
        self.emb_c1 = nn.Embedding(QUADTREE16_BRANCHING, self.emb_dim)
        self.head_c2 = _ortho_linear(self.in_dim + 2 * self.emb_dim, QUADTREE16_BRANCHING, std=0.01)

    def teacher_forced_loss(
        self,
        feat: torch.Tensor,
        target_codes: torch.Tensor,
        valid: torch.Tensor,
        *,
        alive_mask: torch.Tensor | None = None,
        eff_mask: torch.Tensor | None = None,
        has_any: bool | None = None,
        return_count: bool = True,
    ) -> tuple[torch.Tensor | None, float | torch.Tensor]:
        if eff_mask is None:
            eff_mask = valid.bool()
            if alive_mask is not None:
                eff_mask = eff_mask & alive_mask.bool()
        if has_any is None:
            has_any = bool(eff_mask.any().item())
        if not has_any:
            return None, 0.0
        codes = torch.where(eff_mask.unsqueeze(-1), target_codes.long(), torch.zeros_like(target_codes.long()))
        c0, c1, c2 = codes[..., 0], codes[..., 1], codes[..., 2]
        l0 = self.head_c0(feat).float()
        e0 = self.emb_c0(c0).to(dtype=feat.dtype)
        l1 = self.head_c1(torch.cat([feat, e0], dim=-1)).float()
        e1 = self.emb_c1(c1).to(dtype=feat.dtype)
        l2 = self.head_c2(torch.cat([feat, e0, e1], dim=-1)).float()

        count_t = eff_mask.sum()
        denom = count_t.float().clamp_min(1.0)
        ce0 = F.cross_entropy(l0.reshape(-1, 16), c0.reshape(-1), reduction="none").reshape_as(eff_mask)
        ce1 = F.cross_entropy(l1.reshape(-1, 16), c1.reshape(-1), reduction="none").reshape_as(eff_mask)
        ce2 = F.cross_entropy(l2.reshape(-1, 16), c2.reshape(-1), reduction="none").reshape_as(eff_mask)
        loss = (
            torch.where(eff_mask, ce0, torch.zeros_like(ce0)).sum()
            + torch.where(eff_mask, ce1, torch.zeros_like(ce1)).sum()
            + torch.where(eff_mask, ce2, torch.zeros_like(ce2)).sum()
        ) / (3.0 * denom)
        return loss, (float(count_t.item()) if return_count else count_t.detach().float())

    @torch.no_grad()
    def decode_topk(self, feat: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """Heuristic beam-search Top-K 64x64 cells for multi-front decoding.

        Note: greedy beam pruning at widths ``k0 = min(k, 16)`` and
        ``k1 = min(k, k0 * 16)`` is approximate — it is NOT guaranteed to
        recover the global Top-K across all 4,096 cells when a lower-ranked
        coarse prefix dominates at finer levels.

        Args:
            feat: ``(B, in_dim)`` decoder latent.
            k: number of beam hypotheses to return.
        Returns:
            ``(codes (B, K, 3) long, log_probs (B, K) float)``.
        """
        bsz = feat.shape[0]
        kk = max(1, min(int(k), 16 * 16 * 16))
        lp0 = F.log_softmax(self.head_c0(feat).float(), dim=-1)  # (B, 16)
        k0 = min(kk, 16)
        top_lp0, top_c0 = lp0.topk(k0, dim=-1)  # (B, k0)

        feat_0 = feat.unsqueeze(1).expand(bsz, k0, self.in_dim)
        e0 = self.emb_c0(top_c0).to(dtype=feat.dtype)
        lp1 = F.log_softmax(self.head_c1(torch.cat([feat_0, e0], dim=-1)).float(), dim=-1)  # (B, k0, 16)
        cand_lp1 = (top_lp0.unsqueeze(-1) + lp1).reshape(bsz, k0 * 16)
        k1 = min(kk, k0 * 16)
        top_lp1, idx1 = cand_lp1.topk(k1, dim=-1)
        par0 = idx1 // 16
        c0_sel = torch.gather(top_c0, 1, par0)
        c1_sel = idx1 % 16

        feat_1 = feat.unsqueeze(1).expand(bsz, k1, self.in_dim)
        e0_sel = self.emb_c0(c0_sel).to(dtype=feat.dtype)
        e1_sel = self.emb_c1(c1_sel).to(dtype=feat.dtype)
        lp2 = F.log_softmax(self.head_c2(torch.cat([feat_1, e0_sel, e1_sel], dim=-1)).float(), dim=-1)
        cand_lp2 = (top_lp1.unsqueeze(-1) + lp2).reshape(bsz, k1 * 16)
        top_lp2, idx2 = cand_lp2.topk(kk, dim=-1)
        par1 = idx2 // 16
        c0_fin = torch.gather(c0_sel, 1, par1)
        c1_fin = torch.gather(c1_sel, 1, par1)
        c2_fin = idx2 % 16
        return torch.stack([c0_fin, c1_fin, c2_fin], dim=-1), top_lp2


def _ortho_linear(in_dim: int, out_dim: int, std: float = math.sqrt(2.0), *, bias: bool = True) -> nn.Linear:
    lin = nn.Linear(int(in_dim), int(out_dim), bias=bias)
    nn.init.orthogonal_(lin.weight, gain=std)
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)
    return lin


def _norm_entropy_cat(logits_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(softmax_probs, normalized_entropy in [0, 1])`` in fp32."""
    k = logits_f.shape[-1]
    log_p = F.log_softmax(logits_f, dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum(dim=-1, keepdim=True) / math.log(float(max(2, k)))
    return p, ent.clamp(0.0, 1.0)


def _norm_entropy_bin(logit_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sigmoid_prob, normalized_binary_entropy in [0, 1])`` in fp32."""
    p = torch.sigmoid(logit_f).clamp(1e-6, 1.0 - 1e-6)
    ent = -(p * p.log() + (1.0 - p) * (1.0 - p).log()) / math.log(2.0)
    return p, ent.clamp(0.0, 1.0)


class _TensorGradScale(torch.autograd.Function):
    """Branchless, NaN-safe gradient scaling by a 0-D tensor without Dynamo recompiles."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(s)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (s,) = ctx.saved_tensors
        s_g = s.to(device=grad_output.device, dtype=grad_output.dtype)
        return torch.where(s_g > 0.0, grad_output * s_g, torch.zeros_like(grad_output)), None


def _scale_grad(x: torch.Tensor, grad_scale: float | torch.Tensor) -> torch.Tensor:
    if isinstance(grad_scale, torch.Tensor):
        s = grad_scale.detach().to(device=x.device, dtype=x.dtype).reshape(()).clamp(0.0, 1.0)
        return _TensorGradScale.apply(x, s)
    s = float(grad_scale)
    if s >= 1.0:
        return x
    if s <= 0.0:
        return x.detach()
    return x.detach() + s * (x - x.detach())


_C99_PYR_RT_CACHE: Any = False


def _get_c99_pyr_rt() -> Any:
    """Lazily resolve C99 pyramid bottleneck symbol + ctypes helpers (cached)."""
    global _C99_PYR_RT_CACHE
    if _C99_PYR_RT_CACHE is False:
        try:
            import ctypes
            import numpy as np
            from src.macro import _get_c99_fast_lib

            lib = _get_c99_fast_lib()
            if lib is not None and hasattr(lib, "ts_horizon_pyramid_bottleneck_cpu"):
                c_float_p = ctypes.POINTER(ctypes.c_float)
                dummy_arr = np.zeros((1,), dtype=np.float32)
                _C99_PYR_RT_CACHE = (
                    lib,
                    np,
                    ctypes,
                    c_float_p,
                    c_float_p(),
                    dummy_arr,
                    dummy_arr.ctypes.data_as(c_float_p),
                )
            else:
                _C99_PYR_RT_CACHE = None
        except Exception:
            _C99_PYR_RT_CACHE = None
    return _C99_PYR_RT_CACHE


class HorizonPyramidBottleneck(nn.Module):
    """Compact deployed ``z_forecast`` bottleneck + zero-init actor residual adapter.

    Reads only honest agent latents ``[h_t, z_opp, z_team, (z_macro)]`` (never
    ``global_state``), emits compressed distributional summary logits + normalized
    Shannon entropies, and injects a zero-initialized bias-free residual into
    ``actor_trunk`` output so step-0 logits are bit-identical when attached or
    upgraded.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        *,
        pyramid_dim: int = PYRAMID_LATENT_DIM,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.pyramid_dim = int(pyramid_dim)
        self.hidden_dim = int(hidden_dim)
        self.summary_dim = self.pyramid_dim + PYRAMID_SUMMARY_VEC_DIM

        self.encoder = nn.Sequential(
            _ortho_linear(self.in_dim, self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, self.pyramid_dim),
            nn.LayerNorm(self.pyramid_dim),
            nn.SiLU(),
        )
        # Compact summary heads calibrated by MultiHorizonPyramidDecoders.
        self.site_maj_5s_head = _ortho_linear(self.pyramid_dim, PYRAMID_SITE_MAJ_CLASSES, std=0.01)
        self.enemy_intent_head = _ortho_linear(self.pyramid_dim, PYRAMID_ENEMY_INTENT_CLASSES, std=0.01)
        self.tte_contact_head = _ortho_linear(self.pyramid_dim, PYRAMID_NUM_SURVIVAL_BINS, std=0.01)
        self.terminal_win_head = _ortho_linear(self.pyramid_dim, 1, std=0.01)

        # Zero-init bias-free actor residual adapter -> exact identity at initialization.
        self.to_actor = nn.Linear(self.summary_dim, self.d_model, bias=False)
        nn.init.zeros_(self.to_actor.weight)
        self._c99_cache: tuple[Any, ...] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Strip unpicklable ctypes pointer cache so copy.deepcopy / pickle succeed cleanly.
        st = self.__dict__.copy()
        st["_c99_cache"] = None
        return st

    def _has_submodule_hooks(self) -> bool:
        nn_mod = torch.nn.modules.module
        if nn_mod._global_forward_hooks or nn_mod._global_forward_pre_hooks:
            return True
        if self._forward_hooks or self._forward_pre_hooks:
            return True
        mods = self._modules
        enc = mods.get("encoder")
        if enc is None or enc._forward_hooks or enc._forward_pre_hooks or type(enc) is not nn.Sequential:
            return True
        for m in enc._modules.values():
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        for name in (
            "site_maj_5s_head",
            "enemy_intent_head",
            "tte_contact_head",
            "terminal_win_head",
            "to_actor",
        ):
            m = mods.get(name)
            if m is not None and (m._forward_hooks or m._forward_pre_hooks):
                return True
        return False

    def _get_c99_packed(self) -> tuple[Any, ...] | None:
        """Pack and cache CPU fp32 ctypes pointers for all 15 bottleneck weight/bias tensors."""
        mods = self._modules
        enc = mods.get("encoder")
        if enc is None:
            self._c99_cache = None
            return None
        cached = self.__dict__.get("_c99_cache")
        if cached is not None:
            try:
                (
                    r_enc, r_e0, r_e1, r_e2, r_e3, r_e4,
                    r_sm, r_ei, r_tc, r_tw, r_ta,
                    p_e0w, p_e0b, p_e2w, p_e2b, p_lnw, p_lnb,
                    p_smw, p_smb, p_eiw, p_eib, p_tcw, p_tcb,
                    p_tww, p_twb, p_taw,
                    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14,
                    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14,
                ) = cached[0]
                em = enc._modules
                if (
                    enc is r_enc
                    and len(em) == 5
                    and em.get("0") is r_e0
                    and em.get("1") is r_e1
                    and em.get("2") is r_e2
                    and em.get("3") is r_e3
                    and em.get("4") is r_e4
                    and mods.get("site_maj_5s_head") is r_sm
                    and mods.get("enemy_intent_head") is r_ei
                    and mods.get("tte_contact_head") is r_tc
                    and mods.get("terminal_win_head") is r_tw
                    and mods.get("to_actor") is r_ta
                    and r_e0._parameters.get("weight") is p_e0w and p_e0w._version == v0 and p_e0w.data_ptr() == d0
                    and r_e0._parameters.get("bias") is p_e0b and p_e0b._version == v1 and p_e0b.data_ptr() == d1
                    and r_e2._parameters.get("weight") is p_e2w and p_e2w._version == v2 and p_e2w.data_ptr() == d2
                    and r_e2._parameters.get("bias") is p_e2b and p_e2b._version == v3 and p_e2b.data_ptr() == d3
                    and r_e3._parameters.get("weight") is p_lnw and p_lnw._version == v4 and p_lnw.data_ptr() == d4
                    and r_e3._parameters.get("bias") is p_lnb and p_lnb._version == v5 and p_lnb.data_ptr() == d5
                    and r_sm._parameters.get("weight") is p_smw and p_smw._version == v6 and p_smw.data_ptr() == d6
                    and r_sm._parameters.get("bias") is p_smb and p_smb._version == v7 and p_smb.data_ptr() == d7
                    and r_ei._parameters.get("weight") is p_eiw and p_eiw._version == v8 and p_eiw.data_ptr() == d8
                    and r_ei._parameters.get("bias") is p_eib and p_eib._version == v9 and p_eib.data_ptr() == d9
                    and r_tc._parameters.get("weight") is p_tcw and p_tcw._version == v10 and p_tcw.data_ptr() == d10
                    and r_tc._parameters.get("bias") is p_tcb and p_tcb._version == v11 and p_tcb.data_ptr() == d11
                    and r_tw._parameters.get("weight") is p_tww and p_tww._version == v12 and p_tww.data_ptr() == d12
                    and r_tw._parameters.get("bias") is p_twb and p_twb._version == v13 and p_twb.data_ptr() == d13
                    and r_ta._parameters.get("weight") is p_taw and p_taw._version == v14 and p_taw.data_ptr() == d14
                    and r_ta._parameters.get("bias") is None
                ):
                    return cached[1]
            except (AttributeError, IndexError, TypeError, ValueError):
                self._c99_cache = None
                return None

        rt = _get_c99_pyr_rt()
        if rt is None:
            return None
        _lib, np, _ctypes, c_float_p, _null_f32, _dummy_arr, _dummy_ptr = rt

        if (
            type(enc) is not nn.Sequential
            or len(enc) != 5
            or type(enc[0]) is not nn.Linear
            or type(enc[1]) is not nn.SiLU
            or type(enc[2]) is not nn.Linear
            or type(enc[3]) is not nn.LayerNorm
            or type(enc[4]) is not nn.SiLU
            or type(self.site_maj_5s_head) is not nn.Linear
            or type(self.enemy_intent_head) is not nn.Linear
            or type(self.tte_contact_head) is not nn.Linear
            or type(self.terminal_win_head) is not nn.Linear
            or type(self.to_actor) is not nn.Linear
            or self.to_actor.bias is not None
        ):
            self._c99_cache = None
            return None
        if (
            PYRAMID_SITE_MAJ_CLASSES != 3
            or PYRAMID_ENEMY_INTENT_CLASSES != 7
            or PYRAMID_NUM_SURVIVAL_BINS != 7
            or self.summary_dim != self.pyramid_dim + 22
        ):
            self._c99_cache = None
            return None

        e0_w, e0_b = enc[0].weight, enc[0].bias
        e2_w, e2_b = enc[2].weight, enc[2].bias
        ln_w, ln_b = enc[3].weight, enc[3].bias
        sm_w, sm_b = self.site_maj_5s_head.weight, self.site_maj_5s_head.bias
        ei_w, ei_b = self.enemy_intent_head.weight, self.enemy_intent_head.bias
        tc_w, tc_b = self.tte_contact_head.weight, self.tte_contact_head.bias
        tw_w, tw_b = self.terminal_win_head.weight, self.terminal_win_head.bias
        ta_w = self.to_actor.weight
        if (
            e0_b is None
            or e2_b is None
            or ln_w is None
            or ln_b is None
            or sm_b is None
            or ei_b is None
            or tc_b is None
            or tw_b is None
        ):
            self._c99_cache = None
            return None

        params = (
            e0_w,
            e0_b,
            e2_w,
            e2_b,
            ln_w,
            ln_b,
            sm_w,
            sm_b,
            ei_w,
            ei_b,
            tc_w,
            tc_b,
            tw_w,
            tw_b,
            ta_w,
        )
        if any(
            p.device.type != "cpu"
            or p.dtype != torch.float32
            or not p.is_contiguous()
            or p.is_inference()
            for p in params
        ):
            self._c99_cache = None
            return None

        key = (
            enc, enc[0], enc[1], enc[2], enc[3], enc[4],
            self.site_maj_5s_head, self.enemy_intent_head,
            self.tte_contact_head, self.terminal_win_head, self.to_actor,
            e0_w, e0_b, e2_w, e2_b, ln_w, ln_b,
            sm_w, sm_b, ei_w, ei_b, tc_w, tc_b,
            tw_w, tw_b, ta_w,
            e0_w._version, e0_b._version, e2_w._version, e2_b._version, ln_w._version, ln_b._version,
            sm_w._version, sm_b._version, ei_w._version, ei_b._version, tc_w._version, tc_b._version,
            tw_w._version, tw_b._version, ta_w._version,
            e0_w.data_ptr(), e0_b.data_ptr(), e2_w.data_ptr(), e2_b.data_ptr(), ln_w.data_ptr(), ln_b.data_ptr(),
            sm_w.data_ptr(), sm_b.data_ptr(), ei_w.data_ptr(), ei_b.data_ptr(), tc_w.data_ptr(), tc_b.data_ptr(),
            tw_w.data_ptr(), tw_b.data_ptr(), ta_w.data_ptr(),
        )

        if (
            tuple(e0_w.shape) != (self.hidden_dim, self.in_dim)
            or tuple(e0_b.shape) != (self.hidden_dim,)
            or tuple(e2_w.shape) != (self.pyramid_dim, self.hidden_dim)
            or tuple(e2_b.shape) != (self.pyramid_dim,)
            or tuple(ln_w.shape) != (self.pyramid_dim,)
            or tuple(ln_b.shape) != (self.pyramid_dim,)
            or tuple(sm_w.shape) != (3, self.pyramid_dim)
            or tuple(sm_b.shape) != (3,)
            or tuple(ei_w.shape) != (7, self.pyramid_dim)
            or tuple(ei_b.shape) != (7,)
            or tuple(tc_w.shape) != (7, self.pyramid_dim)
            or tuple(tc_b.shape) != (7,)
            or tuple(tw_w.shape) != (1, self.pyramid_dim)
            or tuple(tw_b.shape) != (1,)
            or tuple(ta_w.shape) != (self.d_model, self.summary_dim)
        ):
            self._c99_cache = None
            return None

        e0_w_np = e0_w.detach().numpy()
        e0_b_np = e0_b.detach().numpy()
        e2_w_np = e2_w.detach().numpy()
        e2_b_np = e2_b.detach().numpy()
        ln_w_np = ln_w.detach().numpy()
        ln_b_np = ln_b.detach().numpy()
        sm_w_np = sm_w.detach().numpy()
        sm_b_np = sm_b.detach().numpy()
        ei_w_np = ei_w.detach().numpy()
        ei_b_np = ei_b.detach().numpy()
        tc_w_np = tc_w.detach().numpy()
        tc_b_np = tc_b.detach().numpy()
        tw_w_np = tw_w.detach().numpy()
        tw_b_np = tw_b.detach().numpy()
        ta_w_np = ta_w.detach().numpy()
        kept_refs = (
            e0_w_np,
            e0_b_np,
            e2_w_np,
            e2_b_np,
            ln_w_np,
            ln_b_np,
            sm_w_np,
            sm_b_np,
            ei_w_np,
            ei_b_np,
            tc_w_np,
            tc_b_np,
            tw_w_np,
            tw_b_np,
            ta_w_np,
        )
        ptrs = (
            int(e0_w_np.ctypes.data),
            int(e0_b_np.ctypes.data),
            int(e2_w_np.ctypes.data),
            int(e2_b_np.ctypes.data),
            int(ln_w_np.ctypes.data),
            int(ln_b_np.ctypes.data),
            int(sm_w_np.ctypes.data),
            int(sm_b_np.ctypes.data),
            int(ei_w_np.ctypes.data),
            int(ei_b_np.ctypes.data),
            int(tc_w_np.ctypes.data),
            int(tc_b_np.ctypes.data),
            int(tw_w_np.ctypes.data),
            int(tw_b_np.ctypes.data),
            int(ta_w_np.ctypes.data),
        )
        self._c99_cache = (key, ptrs, kept_refs)
        return ptrs

    def forward_fast_cpu(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        z_team: torch.Tensor,
        z_macro: torch.Tensor | None = None,
        *,
        grad_scale: float | torch.Tensor = 1.0,
        need_summary: bool = False,
        need_actor_res: bool = False,
    ) -> dict[str, Any] | None:
        """Single-call fused C99 CPU inference path; returns ``None`` when ineligible."""
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled("cpu")
            or isinstance(grad_scale, torch.Tensor)
            or float(grad_scale) != 1.0
            or self._has_submodule_hooks()
        ):
            return None
        if (
            h_t.ndim != 2
            or z_opp.ndim != 2
            or z_team.ndim != 2
            or (z_macro is not None and z_macro.ndim != 2)
        ):
            return None
        bsz = int(h_t.shape[0])
        h_dim = int(h_t.shape[1])
        opp_dim = int(z_opp.shape[1])
        team_dim = int(z_team.shape[1])
        macro_dim = 0 if z_macro is None else int(z_macro.shape[1])
        if (
            bsz <= 0
            or h_dim <= 0
            or int(z_opp.shape[0]) != bsz
            or int(z_team.shape[0]) != bsz
            or (z_macro is not None and int(z_macro.shape[0]) != bsz)
            or self.in_dim != h_dim + opp_dim + team_dim + macro_dim
            or not (0 < self.hidden_dim <= 256)
            or not (0 < self.pyramid_dim <= 128)
            or self.d_model <= 0
        ):
            return None
        if (
            h_t.device.type != "cpu"
            or h_t.dtype != torch.float32
            or h_t.stride(1) != 1
            or h_t.stride(0) < 0
            or (bsz > 1 and h_t.stride(0) < h_dim)
            or z_opp.device.type != "cpu"
            or z_opp.dtype != torch.float32
            or z_opp.stride(1) != 1
            or z_opp.stride(0) < 0
            or (bsz > 1 and opp_dim > 0 and z_opp.stride(0) < opp_dim)
            or z_team.device.type != "cpu"
            or z_team.dtype != torch.float32
            or z_team.stride(1) != 1
            or z_team.stride(0) < 0
            or (bsz > 1 and team_dim > 0 and z_team.stride(0) < team_dim)
            or (
                z_macro is not None
                and (
                    z_macro.device.type != "cpu"
                    or z_macro.dtype != torch.float32
                    or z_macro.stride(1) != 1
                    or z_macro.stride(0) < 0
                    or (bsz > 1 and macro_dim > 0 and z_macro.stride(0) < macro_dim)
                )
            )
        ):
            return None

        h_stride = 0 if bsz == 1 else int(h_t.stride(0))
        opp_stride = 0 if (bsz == 1 or opp_dim == 0) else int(z_opp.stride(0))
        team_stride = 0 if (bsz == 1 or team_dim == 0) else int(z_team.stride(0))
        macro_stride = 0 if (z_macro is None or bsz == 1 or macro_dim == 0) else int(z_macro.stride(0))

        rt = _get_c99_pyr_rt()
        if rt is None:
            return None
        ptrs = self._get_c99_packed()
        if ptrs is None:
            return None
        lib, _np, _ctypes, _c_float_p, _null_f32, dummy_arr, _dummy_ptr = rt
        (
            e0_w_ptr,
            e0_b_ptr,
            e2_w_ptr,
            e2_b_ptr,
            ln_w_ptr,
            ln_b_ptr,
            sm_w_ptr,
            sm_b_ptr,
            ei_w_ptr,
            ei_b_ptr,
            tc_w_ptr,
            tc_b_ptr,
            tw_w_ptr,
            tw_b_ptr,
            ta_w_ptr,
        ) = ptrs

        opp_ptr = z_opp.data_ptr() if opp_dim > 0 else int(dummy_arr.ctypes.data)
        team_ptr = z_team.data_ptr() if team_dim > 0 else int(dummy_arr.ctypes.data)
        macro_ptr = (
            z_macro.data_ptr()
            if (z_macro is not None and macro_dim > 0)
            else 0
        )

        z_lat_t = torch.empty((bsz, self.pyramid_dim), dtype=torch.float32)
        ent_t = torch.empty((bsz, 4), dtype=torch.float32)
        if need_summary:
            summary_t: torch.Tensor | None = torch.empty((bsz, self.summary_dim), dtype=torch.float32)
            out_summary_ptr = summary_t.data_ptr()
        else:
            summary_t = None
            out_summary_ptr = 0
        if need_actor_res:
            actor_res_t: torch.Tensor | None = torch.empty((bsz, self.d_model), dtype=torch.float32)
            out_actor_res_ptr = actor_res_t.data_ptr()
            use_ta_w_ptr = ta_w_ptr
        else:
            actor_res_t = None
            out_actor_res_ptr = 0
            use_ta_w_ptr = 0

        rc = lib.ts_horizon_pyramid_bottleneck_cpu(
            bsz,
            h_t.data_ptr(),
            h_dim,
            h_stride,
            opp_ptr,
            opp_dim,
            opp_stride,
            team_ptr,
            team_dim,
            team_stride,
            macro_ptr,
            macro_dim,
            macro_stride,
            self.in_dim,
            self.hidden_dim,
            self.pyramid_dim,
            e0_w_ptr,
            e0_b_ptr,
            e2_w_ptr,
            e2_b_ptr,
            ln_w_ptr,
            ln_b_ptr,
            float(self.encoder[3].eps),
            sm_w_ptr,
            sm_b_ptr,
            ei_w_ptr,
            ei_b_ptr,
            tc_w_ptr,
            tc_b_ptr,
            tw_w_ptr,
            tw_b_ptr,
            use_ta_w_ptr,
            self.d_model,
            z_lat_t.data_ptr(),
            ent_t.data_ptr(),
            out_summary_ptr,
            out_actor_res_ptr,
        )
        if rc != 0:
            return None

        res: dict[str, Any] = {
            "z_lat": z_lat_t,
            "entropies": {
                "site_maj_5s": ent_t[:, 0],
                "enemy_intent": ent_t[:, 1],
                "tte_contact": ent_t[:, 2],
                "terminal_win": ent_t[:, 3],
            },
        }
        if summary_t is not None:
            res["summary"] = summary_t
        if actor_res_t is not None:
            res["actor_residual"] = actor_res_t
        return res

    def forward(
        self,
        h_t: torch.Tensor,
        z_opp: torch.Tensor,
        z_team: torch.Tensor,
        z_macro: torch.Tensor | None = None,
        *,
        grad_scale: float | torch.Tensor = 1.0,
    ) -> dict[str, Any]:
        parts = [h_t, z_opp, z_team]
        if z_macro is not None:
            parts.append(z_macro.to(dtype=h_t.dtype) if z_macro.dtype != h_t.dtype else z_macro)
        x_cat = torch.cat(parts, dim=-1)
        if x_cat.shape[-1] < self.in_dim:
            pad = h_t.new_zeros((*x_cat.shape[:-1], self.in_dim - x_cat.shape[-1]))
            x_cat = torch.cat([x_cat, pad], dim=-1)
        # PPO summary path stays unscaled (1.0x into backbone + bottleneck); when grad_scale
        # may be < 1.0 under grad tracking, run a separate scaled-input aux pass so bottleneck
        # encoder + summary heads keep 1.0x aux grad (including during warmup=0.0) while
        # [h_t, z_opp, z_team, z_macro] receive grad_scale * aux_grad (zero Dynamo recompiles).
        z_lat = self.encoder(x_cat)

        sm_l = self.site_maj_5s_head(z_lat)
        ei_l = self.enemy_intent_head(z_lat)
        tc_l = self.tte_contact_head(z_lat)
        tw_l = self.terminal_win_head(z_lat)

        sm_p, sm_h = _norm_entropy_cat(sm_l.float())
        ei_p, ei_h = _norm_entropy_cat(ei_l.float())
        tc_p, tc_h = _norm_entropy_cat(tc_l.float())
        tw_p, tw_h = _norm_entropy_bin(tw_l.float())

        summary_stats = torch.cat([sm_p, sm_h, ei_p, ei_h, tc_p, tc_h, tw_p, tw_h], dim=-1).to(dtype=z_lat.dtype)
        summary = torch.cat([z_lat, summary_stats], dim=-1)
        if torch.is_grad_enabled() and (isinstance(grad_scale, torch.Tensor) or float(grad_scale) < 1.0):
            z_lat_aux = self.encoder(_scale_grad(x_cat, grad_scale))
            sm_l_aux = self.site_maj_5s_head(z_lat_aux)
            ei_l_aux = self.enemy_intent_head(z_lat_aux)
            tc_l_aux = self.tte_contact_head(z_lat_aux)
            tw_l_aux = self.terminal_win_head(z_lat_aux)
        else:
            z_lat_aux, sm_l_aux, ei_l_aux, tc_l_aux, tw_l_aux = z_lat, sm_l, ei_l, tc_l, tw_l
        return {
            "z_lat": z_lat_aux,
            "summary": summary,
            "summary_logits": {
                "site_maj_5s": sm_l_aux,
                "enemy_intent": ei_l_aux,
                "tte_contact": tc_l_aux,
                "terminal_win": tw_l_aux.squeeze(-1),
            },
            "entropies": {
                "site_maj_5s": sm_h.squeeze(-1),
                "enemy_intent": ei_h.squeeze(-1),
                "tte_contact": tc_h.squeeze(-1),
                "terminal_win": tw_h.squeeze(-1),
            },
        }

    def actor_residual(self, summary: torch.Tensor) -> torch.Tensor:
        return self.to_actor(summary.to(dtype=self.to_actor.weight.dtype))


def _expand_target_to_streams(t: torch.Tensor, team_size: int) -> torch.Tensor:
    """Expand ``(T, E, ...)`` env/squad target to ``(T, E * ts, ...)``."""
    if team_size <= 1:
        return t
    return t.repeat_interleave(int(team_size), dim=1)


def _masked_soft_ce_per_slice(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    valid: torch.Tensor,
    *,
    slice_dim: int = 0,
    alive_mask: torch.Tensor | None = None,
    eff_mask: torch.Tensor | None = None,
    slice_flags: list[bool] | None = None,
    return_count: bool = True,
) -> tuple[torch.Tensor | None, float | torch.Tensor]:
    """Compute mean soft cross-entropy balanced equally across valid slices (horizons/gammas)."""
    if eff_mask is None:
        eff_mask = valid.bool()
        if alive_mask is not None:
            eff_mask = eff_mask & alive_mask.bool().unsqueeze(slice_dim)
    if slice_flags is None:
        if not bool(eff_mask.any().item()):
            return None, 0.0
    elif not any(slice_flags):
        return None, 0.0
    n_slices = logits.shape[slice_dim]
    slice_losses: list[torch.Tensor] = []
    tot_n_t: torch.Tensor | None = None
    for si in range(n_slices):
        ms = eff_mask.select(slice_dim, si)
        flag_s = slice_flags[si] if slice_flags is not None else bool(ms.any().item())
        if not flag_s:
            continue
        n_s = ms.sum()
        lg_s = logits.select(slice_dim, si).float()
        tg_s = target_probs.select(slice_dim, si).float()
        log_p = F.log_softmax(lg_s, dim=-1)
        tg_safe = torch.where(ms.unsqueeze(-1), tg_s, torch.zeros_like(tg_s))
        ce = -(tg_safe * log_p).sum(dim=-1)
        ce_safe = torch.where(ms, ce, torch.zeros_like(ce))
        slice_losses.append(ce_safe.sum() / n_s.float().clamp_min(1.0))
        tot_n_t = n_s if tot_n_t is None else (tot_n_t + n_s)
    if not slice_losses:
        return None, 0.0
    if return_count:
        return torch.stack(slice_losses).mean(), float(tot_n_t.item()) if tot_n_t is not None else 0.0
    return torch.stack(slice_losses).mean(), (
        tot_n_t.detach().float() if tot_n_t is not None else logits.new_zeros(())
    )


def _masked_hard_ce_per_slice(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    valid: torch.Tensor,
    *,
    slice_dim: int = 0,
    alive_mask: torch.Tensor | None = None,
    eff_mask: torch.Tensor | None = None,
    slice_flags: list[bool] | None = None,
    return_count: bool = True,
) -> tuple[torch.Tensor | None, float | torch.Tensor]:
    if eff_mask is None:
        eff_mask = valid.bool()
        if alive_mask is not None:
            eff_mask = eff_mask & alive_mask.bool().unsqueeze(slice_dim)
    if slice_flags is None:
        if not bool(eff_mask.any().item()):
            return None, 0.0
    elif not any(slice_flags):
        return None, 0.0
    n_slices = logits.shape[slice_dim]
    slice_losses: list[torch.Tensor] = []
    tot_n_t: torch.Tensor | None = None
    for si in range(n_slices):
        ms = eff_mask.select(slice_dim, si)
        flag_s = slice_flags[si] if slice_flags is not None else bool(ms.any().item())
        if not flag_s:
            continue
        n_s = ms.sum()
        lg_s = logits.select(slice_dim, si).float()
        ti_s = target_idx.select(slice_dim, si).long()
        tg_s = torch.where(ms, ti_s, torch.zeros_like(ti_s))
        ce = F.cross_entropy(lg_s.reshape(-1, lg_s.shape[-1]), tg_s.reshape(-1), reduction="none").reshape_as(ms)
        ce_safe = torch.where(ms, ce, torch.zeros_like(ce))
        slice_losses.append(ce_safe.sum() / n_s.float().clamp_min(1.0))
        tot_n_t = n_s if tot_n_t is None else (tot_n_t + n_s)
    if not slice_losses:
        return None, 0.0
    if return_count:
        return torch.stack(slice_losses).mean(), float(tot_n_t.item()) if tot_n_t is not None else 0.0
    return torch.stack(slice_losses).mean(), (
        tot_n_t.detach().float() if tot_n_t is not None else logits.new_zeros(())
    )


def _masked_ce(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    valid: torch.Tensor,
    *,
    alive_mask: torch.Tensor | None = None,
    class_weight: torch.Tensor | None = None,
    eff_mask: torch.Tensor | None = None,
    has_any: bool | None = None,
    return_count: bool = True,
) -> tuple[torch.Tensor | None, float | torch.Tensor]:
    if eff_mask is None:
        eff_mask = valid.bool()
        if alive_mask is not None:
            eff_mask = eff_mask & alive_mask.bool()
    if has_any is None:
        has_any = bool(eff_mask.any().item())
    if not has_any:
        return None, 0.0
    lg = logits.float()
    tg = torch.where(eff_mask, target_idx.long(), torch.zeros_like(target_idx.long()))
    w = class_weight.to(device=lg.device, dtype=torch.float32) if class_weight is not None else None
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), weight=w, reduction="none").reshape_as(eff_mask)
    ce_safe = torch.where(eff_mask, ce, torch.zeros_like(ce))
    if w is not None:
        denom = w.index_select(0, tg.reshape(-1)).reshape_as(eff_mask)
        denom = torch.where(eff_mask, denom, torch.zeros_like(denom)).sum().clamp_min(1e-6)
        count_t = eff_mask.sum() if return_count else None
    else:
        count_t = eff_mask.sum()
        denom = count_t.float().clamp_min(1.0)
    if return_count:
        return ce_safe.sum() / denom, float(count_t.item()) if count_t is not None else float(eff_mask.sum().item())
    return ce_safe.sum() / denom, (
        count_t.detach().float() if count_t is not None else eff_mask.sum().detach().float()
    )


def _masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    alive_mask: torch.Tensor | None = None,
    eff_mask: torch.Tensor | None = None,
    has_any: bool | None = None,
    return_count: bool = True,
) -> tuple[torch.Tensor | None, float | torch.Tensor]:
    if eff_mask is None:
        eff_mask = valid.bool()
        if alive_mask is not None:
            eff_mask = eff_mask & alive_mask.bool()
    if has_any is None:
        has_any = bool(eff_mask.any().item())
    if not has_any:
        return None, 0.0
    lg = logits.float()
    tg = torch.where(eff_mask, targets.float(), torch.zeros_like(targets.float()))
    bce = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
    bce_safe = torch.where(eff_mask, bce, torch.zeros_like(bce))
    count_t = eff_mask.sum()
    return bce_safe.sum() / count_t.float().clamp_min(1.0), (
        float(count_t.item()) if return_count else count_t.detach().float()
    )


class MultiHorizonPyramidDecoders(nn.Module):
    """Export-strippable pure-Linear supervision decoders for Families 1–7 (0 deployed params).

    Uses Kendall & Gal homoscedastic uncertainty weighting (clamped ``log_vars`` in
    ``[-4, 4]``) across 20 distributional loss terms (``NUM_PYRAMID_LOSS_TERMS``),
    skipping absent terms so their uncertainty weights never drift, and balancing
    per-horizon/per-gamma losses equally so fast ``0.2s`` signals cannot drown out
    ``30s`` / ``round_end``.
    """

    def __init__(
        self,
        pyramid_dim: int = PYRAMID_LATENT_DIM,
        hidden_dim: int = 128,
        *,
        grid_size: int = PYRAMID_GRID_SIZE,
        horizons: tuple[int, ...] = PYRAMID_FIXED_HORIZONS,
        gammas: tuple[float, ...] = PYRAMID_GAMMAS,
        intent_class_weights: tuple[float, ...] = DEFAULT_INTENT_CLASS_WEIGHTS,
    ) -> None:
        super().__init__()
        self.pyramid_dim = int(pyramid_dim)
        self.hidden_dim = int(hidden_dim)
        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.horizons = tuple(int(h) for h in horizons)
        self.gammas = tuple(float(g) for g in gammas)
        self.cone_grids = resolve_cone_grids(self.grid_size, self.gammas)
        self._cone_offsets: list[tuple[int, int, int]] = []
        off = 0
        for cg in self.cone_grids:
            nc = cg * cg
            self._cone_offsets.append((off, off + nc, cg))
            off += nc
        self.cone_total_cells = off
        n_g = len(self.gammas)
        n_h = len(self.horizons)
        if len(intent_class_weights) != PYRAMID_ENEMY_INTENT_CLASSES:
            raise ValueError(
                f"intent_class_weights must have length {PYRAMID_ENEMY_INTENT_CLASSES}, got {len(intent_class_weights)}"
            )
        self.register_buffer(
            "intent_class_weights",
            torch.tensor(intent_class_weights, dtype=torch.float32),
            persistent=True,
        )

        self.trunk = nn.Sequential(
            _ortho_linear(self.pyramid_dim, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
        )
        # Family 1: Coupled Spatio-Temporal Cone flat distributions (zero Conv2d; e.g. 8x8 -> 4x4 at long gamma)
        self.enemy_occ_head = _ortho_linear(self.hidden_dim, self.cone_total_cells, std=0.01)
        self.ally_occ_head = _ortho_linear(self.hidden_dim, self.cone_total_cells, std=0.01)
        self.combat_heat_head = _ortho_linear(self.hidden_dim, self.cone_total_cells, std=0.01)
        # Family 1b: fixed-horizon site majority
        self.site_maj_head = _ortho_linear(self.hidden_dim, n_h * PYRAMID_SITE_MAJ_CLASSES, std=0.01)
        # Family 2: survival hazards, alive delta, HL-Gauss HP
        self.tte_kill_head = _ortho_linear(self.hidden_dim, PYRAMID_NUM_SURVIVAL_BINS, std=0.01)
        self.tte_ally_death_head = _ortho_linear(self.hidden_dim, PYRAMID_NUM_SURVIVAL_BINS, std=0.01)
        self.alive_delta_head = _ortho_linear(self.hidden_dim, n_h * PYRAMID_DELTA_BINS, std=0.01)
        self.enemy_hp_head = _ortho_linear(self.hidden_dim, n_h * PYRAMID_HP_BINS, std=0.01)
        self.team_hp_head = _ortho_linear(self.hidden_dim, n_h * PYRAMID_HP_BINS, std=0.01)
        # Family 3: objective future occurrences & plant hazard
        self.obj_future_head = _ortho_linear(self.hidden_dim, 3, std=0.01)
        self.tte_plant_head = _ortho_linear(self.hidden_dim, PYRAMID_NUM_SURVIVAL_BINS, std=0.01)
        # Family 5: terminal win reason (terminal_win, enemy_intent, tte_contact, site_maj_5s live in bottleneck)
        self.terminal_reason_head = _ortho_linear(self.hidden_dim, PYRAMID_OUTCOME_REASON_CLASSES, std=0.01)
        # Family 6: Quadtree-16 (4x4 -> 4x4 -> 4x4) exact 64x64 point-event heads (48 logits each)
        self.next_kill_q16_head = Quadtree16Head(self.hidden_dim)
        self.next_contact_q16_head = Quadtree16Head(self.hidden_dim)
        self.next_plant_q16_head = Quadtree16Head(self.hidden_dim)
        # Family 7: Unbounded heading-aligned log-polar foveal +1.0s enemy presence (5 rings x 12 sectors = 60)
        self.enemy_foveal_head = _ortho_linear(self.hidden_dim, FOVEAL_NUM_CELLS, std=0.01)

        # Per-term Kendall homoscedastic uncertainty log-variances (separate Parameters
        # so absent terms have grad=None and Adam never steps/drifts them).
        self.log_vars = nn.ParameterList(
            [nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in range(NUM_PYRAMID_LOSS_TERMS)]
        )

    def _masked_cone_soft_ce(
        self,
        logits_flat: torch.Tensor,
        target_succ: torch.Tensor,
        valid_succ: torch.Tensor,
        *,
        alive_mask: torch.Tensor | None = None,
        eff_mask: torch.Tensor | None = None,
        slice_flags: list[bool] | None = None,
        return_count: bool = True,
    ) -> tuple[torch.Tensor | None, float | torch.Tensor]:
        """Soft CE across coupled spatio-temporal cone slices with mass-conserving target pooling."""
        if slice_flags is not None and not any(slice_flags):
            return None, 0.0
        slice_losses: list[torch.Tensor] = []
        tot_n_t: torch.Tensor | None = None
        for gi, (lo, hi, cg) in enumerate(self._cone_offsets):
            if eff_mask is not None:
                ms = eff_mask[gi]
            else:
                ms = valid_succ[gi].bool()
                if alive_mask is not None:
                    ms = ms & alive_mask.bool()
            flag_g = slice_flags[gi] if slice_flags is not None else bool(ms.any().item())
            if not flag_g:
                continue
            lg = logits_flat[..., lo:hi].float()
            tg_raw = target_succ[gi].float()
            tg = pool_grid_distribution(tg_raw, self.grid_size, cg)
            log_p = F.log_softmax(lg, dim=-1)
            tg_safe = torch.where(ms.unsqueeze(-1), tg, torch.zeros_like(tg))
            ce = -(tg_safe * log_p).sum(dim=-1)
            ce_safe = torch.where(ms, ce, torch.zeros_like(ce))
            n_s = ms.sum()
            slice_losses.append(ce_safe.sum() / n_s.float().clamp_min(1.0))
            tot_n_t = n_s if tot_n_t is None else (tot_n_t + n_s)
        if not slice_losses:
            return None, 0.0
        if return_count:
            return torch.stack(slice_losses).mean(), float(tot_n_t.item()) if tot_n_t is not None else 0.0
        return torch.stack(slice_losses).mean(), (
            tot_n_t.detach().float() if tot_n_t is not None else logits_flat.new_zeros(())
        )

    def forward_logits(self, z_lat: torch.Tensor) -> dict[str, torch.Tensor]:
        lead = z_lat.shape[:-1]
        u = self.trunk(z_lat)
        n_h = len(self.horizons)
        return {
            "trunk_feat": u,
            "enemy_occ_cone": self.enemy_occ_head(u),
            "ally_occ_cone": self.ally_occ_head(u),
            "combat_heat_cone": self.combat_heat_head(u),
            "site_maj_fixed": self.site_maj_head(u).view(*lead, n_h, PYRAMID_SITE_MAJ_CLASSES),
            "tte_kill": self.tte_kill_head(u),
            "tte_ally_death": self.tte_ally_death_head(u),
            "alive_delta": self.alive_delta_head(u).view(*lead, n_h, PYRAMID_DELTA_BINS),
            "enemy_hp": self.enemy_hp_head(u).view(*lead, n_h, PYRAMID_HP_BINS),
            "team_hp": self.team_hp_head(u).view(*lead, n_h, PYRAMID_HP_BINS),
            "obj_future": self.obj_future_head(u),
            "tte_plant": self.tte_plant_head(u),
            "terminal_reason": self.terminal_reason_head(u),
            "enemy_foveal_1s": self.enemy_foveal_head(u),
        }

    def compute_loss(
        self,
        z_lat: torch.Tensor,
        summary_logits: dict[str, torch.Tensor],
        targets: HorizonPyramidTargets,
        *,
        alive_mask: torch.Tensor | None = None,
        team_size: int = 1,
        foveal_targets: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute balanced uncertainty-weighted multi-horizon + spatial pyramid loss in fp32."""
        if targets.grid_size != self.grid_size:
            raise ValueError(f"grid_size mismatch: decoder={self.grid_size}, targets={targets.grid_size}")
        if tuple(targets.horizons) != self.horizons:
            raise ValueError(f"horizons mismatch: decoder={self.horizons}, targets={targets.horizons}")
        if tuple(float(g) for g in targets.gammas) != self.gammas:
            raise ValueError(f"gammas mismatch: decoder={self.gammas}, targets={targets.gammas}")

        ts = max(1, int(team_size))
        dec = self.forward_logits(z_lat)
        u_feat = dec["trunk_feat"]
        alive_b = alive_mask.bool() if alive_mask is not None else None

        def _exp_g(x: torch.Tensor) -> torch.Tensor:
            return x if ts <= 1 else x.repeat_interleave(ts, dim=2)

        def _exp_e(x: torch.Tensor) -> torch.Tensor:
            return _expand_target_to_streams(x, ts)

        site_maj_l = dec["site_maj_fixed"].permute(2, 0, 1, 3)
        alive_delta_l = dec["alive_delta"].permute(2, 0, 1, 3)
        enemy_hp_l = dec["enemy_hp"].permute(2, 0, 1, 3)
        team_hp_l = dec["team_hp"].permute(2, 0, 1, 3)

        # Precompute all effective masks & batch every validity flag into ONE D2H read
        # (replaces ~108 per-slice .item() CUDA stream drains while keeping grad=None skips).
        alive_slice = alive_b.unsqueeze(0) if alive_b is not None else None
        m_enemy_occ = _exp_g(targets.enemy_occ_valid).bool()
        m_ally_occ = _exp_g(targets.ally_occ_valid).bool()
        m_combat_heat = _exp_g(targets.combat_heat_valid).bool()
        m_site_maj_all = _exp_g(targets.site_maj_valid).bool()
        m_alive_delta = _exp_g(targets.alive_delta_valid).bool()
        m_hp = _exp_g(targets.hp_valid).bool()
        if alive_slice is not None:
            m_enemy_occ = m_enemy_occ & alive_slice
            m_ally_occ = m_ally_occ & alive_slice
            m_combat_heat = m_combat_heat & alive_slice
            m_site_maj_all = m_site_maj_all & alive_slice
            m_alive_delta = m_alive_delta & alive_slice
            m_hp = m_hp & alive_slice

        has_h5 = 100 in self.horizons
        h5_idx = self.horizons.index(100) if has_h5 else -1
        m_sm5 = m_site_maj_all[h5_idx] if has_h5 else None

        m_tte_c = _exp_e(targets.tte_contact_valid).bool()
        m_tte_k = _exp_e(targets.tte_kill_valid).bool()
        m_tte_ad = _exp_e(targets.tte_ally_death_valid).bool()
        m_obj = _exp_e(targets.obj_valid).bool().unsqueeze(-1).expand(-1, -1, 3)
        m_tte_p = _exp_e(targets.tte_plant_valid).bool()
        m_ei = _exp_e(targets.enemy_intent_valid).bool()
        m_tw = _exp_e(targets.terminal_win_valid).bool() if targets.terminal_win is not None else None
        m_tr = _exp_e(targets.terminal_reason_valid).bool() if targets.terminal_reason is not None else None
        m_nk = _exp_e(targets.next_kill_q16_valid).bool()
        m_nc = _exp_e(targets.next_contact_q16_valid).bool()
        m_np = _exp_e(targets.next_plant_q16_valid).bool()
        m_fov = (
            foveal_targets[1].bool().unsqueeze(-1).expand(-1, -1, FOVEAL_NUM_CELLS)
            if foveal_targets is not None
            else None
        )
        if alive_b is not None:
            m_tte_c = m_tte_c & alive_b
            m_tte_k = m_tte_k & alive_b
            m_tte_ad = m_tte_ad & alive_b
            m_obj = m_obj & alive_b.unsqueeze(-1)
            m_tte_p = m_tte_p & alive_b
            m_ei = m_ei & alive_b
            if m_tw is not None:
                m_tw = m_tw & alive_b
            if m_tr is not None:
                m_tr = m_tr & alive_b
            m_nk = m_nk & alive_b
            m_nc = m_nc & alive_b
            m_np = m_np & alive_b
            if m_fov is not None:
                m_fov = m_fov & alive_b.unsqueeze(-1)

        n_g = len(self.gammas)
        n_h = len(self.horizons)
        flag_chunks: list[torch.Tensor] = [
            m_enemy_occ.flatten(1).any(dim=1),
            m_ally_occ.flatten(1).any(dim=1),
            m_combat_heat.flatten(1).any(dim=1),
            m_site_maj_all.flatten(1).any(dim=1),
            m_alive_delta.flatten(1).any(dim=1),
            m_hp.flatten(1).any(dim=1),
        ]
        scalar_masks: list[torch.Tensor] = []
        if m_sm5 is not None:
            scalar_masks.append(m_sm5.any())
        scalar_masks.extend([m_tte_c.any(), m_tte_k.any(), m_tte_ad.any(), m_obj.any(), m_tte_p.any(), m_ei.any()])
        if m_tw is not None:
            scalar_masks.append(m_tw.any())
        if m_tr is not None:
            scalar_masks.append(m_tr.any())
        scalar_masks.extend([m_nk.any(), m_nc.any(), m_np.any()])
        if m_fov is not None:
            scalar_masks.append(m_fov.any())
        flag_chunks.append(torch.stack(scalar_masks))
        all_flags = torch.cat(flag_chunks, dim=0).tolist()

        cur = 0
        fl_enemy_occ = all_flags[cur : cur + n_g]; cur += n_g
        fl_ally_occ = all_flags[cur : cur + n_g]; cur += n_g
        fl_combat_heat = all_flags[cur : cur + n_g]; cur += n_g
        fl_site_maj = all_flags[cur : cur + n_h]; cur += n_h
        fl_alive_delta = all_flags[cur : cur + n_h]; cur += n_h
        fl_hp = all_flags[cur : cur + n_h]; cur += n_h
        fl_sm5 = bool(all_flags[cur]) if m_sm5 is not None else False; cur += (1 if m_sm5 is not None else 0)
        fl_tte_c = bool(all_flags[cur]); cur += 1
        fl_tte_k = bool(all_flags[cur]); cur += 1
        fl_tte_ad = bool(all_flags[cur]); cur += 1
        fl_obj = bool(all_flags[cur]); cur += 1
        fl_tte_p = bool(all_flags[cur]); cur += 1
        fl_ei = bool(all_flags[cur]); cur += 1
        fl_tw = bool(all_flags[cur]) if m_tw is not None else False; cur += (1 if m_tw is not None else 0)
        fl_tr = bool(all_flags[cur]) if m_tr is not None else False; cur += (1 if m_tr is not None else 0)
        fl_nk = bool(all_flags[cur]); cur += 1
        fl_nc = bool(all_flags[cur]); cur += 1
        fl_np = bool(all_flags[cur]); cur += 1
        fl_fov = bool(all_flags[cur]) if m_fov is not None else False

        term_losses: list[tuple[int, torch.Tensor]] = []
        metrics: dict[str, float] = {}
        pending_metrics: list[tuple[str, torch.Tensor, torch.Tensor]] = []

        def _record(idx: int, name: str, loss_val: torch.Tensor | None, n_val: float | torch.Tensor) -> None:
            if loss_val is not None:
                term_losses.append((idx, loss_val))
                if return_metrics:
                    n_t = n_val if isinstance(n_val, torch.Tensor) else loss_val.new_tensor(float(n_val))
                    pending_metrics.append((name, loss_val.detach().float(), n_t.detach().float()))

        # Family 1 (Coupled Spatio-Temporal Cone)
        l, n = self._masked_cone_soft_ce(
            dec["enemy_occ_cone"], _exp_g(targets.enemy_occ_succ), _exp_g(targets.enemy_occ_valid),
            eff_mask=m_enemy_occ, slice_flags=fl_enemy_occ, return_count=False,
        )
        _record(0, "enemy_occ", l, n)
        l, n = self._masked_cone_soft_ce(
            dec["ally_occ_cone"], _exp_g(targets.ally_occ_succ), _exp_g(targets.ally_occ_valid),
            eff_mask=m_ally_occ, slice_flags=fl_ally_occ, return_count=False,
        )
        _record(1, "ally_occ", l, n)
        l, n = self._masked_cone_soft_ce(
            dec["combat_heat_cone"], _exp_g(targets.combat_heat_succ), _exp_g(targets.combat_heat_valid),
            eff_mask=m_combat_heat, slice_flags=fl_combat_heat, return_count=False,
        )
        _record(2, "combat_heat", l, n)
        # Family 1b
        l, n = _masked_hard_ce_per_slice(
            site_maj_l, _exp_g(targets.site_maj_fixed), _exp_g(targets.site_maj_valid),
            eff_mask=m_site_maj_all, slice_flags=fl_site_maj, return_count=False,
        )
        _record(3, "site_maj_fixed", l, n)
        if m_sm5 is not None:
            l, n = _masked_ce(
                summary_logits["site_maj_5s"], _exp_e(targets.site_maj_fixed[h5_idx]), _exp_e(targets.site_maj_valid[h5_idx]),
                eff_mask=m_sm5, has_any=fl_sm5, return_count=False,
            )
            _record(4, "site_maj_5s", l, n)
        # Family 2
        l, n = _masked_ce(
            summary_logits["tte_contact"], _exp_e(targets.tte_contact_bin), _exp_e(targets.tte_contact_valid),
            eff_mask=m_tte_c, has_any=fl_tte_c, return_count=False,
        )
        _record(5, "tte_contact", l, n)
        l, n = _masked_ce(
            dec["tte_kill"], _exp_e(targets.tte_kill_bin), _exp_e(targets.tte_kill_valid),
            eff_mask=m_tte_k, has_any=fl_tte_k, return_count=False,
        )
        _record(6, "tte_kill", l, n)
        l, n = _masked_ce(
            dec["tte_ally_death"], _exp_e(targets.tte_ally_death_bin), _exp_e(targets.tte_ally_death_valid),
            eff_mask=m_tte_ad, has_any=fl_tte_ad, return_count=False,
        )
        _record(7, "tte_ally_death", l, n)
        l, n = _masked_hard_ce_per_slice(
            alive_delta_l, _exp_g(targets.alive_delta_fixed), _exp_g(targets.alive_delta_valid),
            eff_mask=m_alive_delta, slice_flags=fl_alive_delta, return_count=False,
        )
        _record(8, "alive_delta", l, n)
        l, n = _masked_soft_ce_per_slice(
            enemy_hp_l, _exp_g(targets.enemy_hp_hl), _exp_g(targets.hp_valid),
            eff_mask=m_hp, slice_flags=fl_hp, return_count=False,
        )
        _record(9, "enemy_hp", l, n)
        l, n = _masked_soft_ce_per_slice(
            team_hp_l, _exp_g(targets.team_hp_hl), _exp_g(targets.hp_valid),
            eff_mask=m_hp, slice_flags=fl_hp, return_count=False,
        )
        _record(10, "team_hp", l, n)
        # Family 3
        obj_tgt = torch.stack([targets.plant_a_future, targets.plant_b_future, targets.defuse_future], dim=-1)
        l, n = _masked_bce(
            dec["obj_future"], _exp_e(obj_tgt), m_obj,
            eff_mask=m_obj, has_any=fl_obj, return_count=False,
        )
        _record(11, "obj_future", l, n)
        l, n = _masked_ce(
            dec["tte_plant"], _exp_e(targets.tte_plant_bin), _exp_e(targets.tte_plant_valid),
            eff_mask=m_tte_p, has_any=fl_tte_p, return_count=False,
        )
        _record(12, "tte_plant", l, n)
        # Family 4 (weighted CE for rare HOLD_SPLIT / SPLIT_PUSH)
        l, n = _masked_ce(
            summary_logits["enemy_intent"], _exp_e(targets.enemy_intent), _exp_e(targets.enemy_intent_valid),
            eff_mask=m_ei, has_any=fl_ei, class_weight=self.intent_class_weights, return_count=False,
        )
        _record(13, "enemy_intent", l, n)
        # Family 5 (independent validity masks for draws vs missing win reasons)
        tw_brier_t: torch.Tensor | None = None
        if m_tw is not None and targets.terminal_win is not None:
            l, n = _masked_bce(
                summary_logits["terminal_win"], _exp_e(targets.terminal_win), _exp_e(targets.terminal_win_valid),
                eff_mask=m_tw, has_any=fl_tw, return_count=False,
            )
            _record(14, "terminal_win", l, n)
            if return_metrics and l is not None and fl_tw:
                wp = torch.sigmoid(summary_logits["terminal_win"].detach().float())
                wt = _exp_e(targets.terminal_win).float()
                tw_sq = torch.where(m_tw, (wp - wt) ** 2, torch.zeros_like(wp))
                tw_brier_t = tw_sq.sum() / m_tw.sum().float().clamp_min(1.0)
        if m_tr is not None and targets.terminal_reason is not None:
            l, n = _masked_ce(
                dec["terminal_reason"], _exp_e(targets.terminal_reason), _exp_e(targets.terminal_reason_valid),
                eff_mask=m_tr, has_any=fl_tr, return_count=False,
            )
            _record(15, "terminal_reason", l, n)
        # Family 6: Quadtree-16 (4x4 -> 4x4 -> 4x4) conditional point-event heads
        l, n = self.next_kill_q16_head.teacher_forced_loss(
            u_feat, _exp_e(targets.next_kill_q16), _exp_e(targets.next_kill_q16_valid),
            eff_mask=m_nk, has_any=fl_nk, return_count=False,
        )
        _record(16, "next_kill_q16", l, n)
        l, n = self.next_contact_q16_head.teacher_forced_loss(
            u_feat, _exp_e(targets.next_contact_q16), _exp_e(targets.next_contact_q16_valid),
            eff_mask=m_nc, has_any=fl_nc, return_count=False,
        )
        _record(17, "next_contact_q16", l, n)
        l, n = self.next_plant_q16_head.teacher_forced_loss(
            u_feat, _exp_e(targets.next_plant_q16), _exp_e(targets.next_plant_q16_valid),
            eff_mask=m_np, has_any=fl_np, return_count=False,
        )
        _record(18, "next_plant_q16", l, n)
        # Family 7: Unbounded heading-aligned log-polar foveal +1.0s enemy presence (multi-label BCE)
        if m_fov is not None and foveal_targets is not None:
            l, n = _masked_bce(
                dec["enemy_foveal_1s"], foveal_targets[0], m_fov,
                eff_mask=m_fov, has_any=fl_fov, return_count=False,
            )
            _record(19, "enemy_foveal_1s", l, n)

        if not term_losses:
            zero = z_lat.new_zeros((), dtype=torch.float32)
            return (zero, metrics) if return_metrics else zero

        weighted = []
        for idx, lt in term_losses:
            lv_i = self.log_vars[idx].clamp(-4.0, 4.0)
            weighted.append(torch.exp(-lv_i) * lt + 0.5 * lv_i)
        total = torch.stack(weighted).mean()
        if return_metrics:
            scalars: list[torch.Tensor] = [
                total.detach().float(),
                torch.stack([lt.detach().float() for _, lt in term_losses]).mean(),
            ]
            if tw_brier_t is not None:
                scalars.append(tw_brier_t.detach().float())
            for _, lv_t, nv_t in pending_metrics:
                scalars.append(lv_t)
                scalars.append(nv_t)
            vals = torch.stack(scalars).tolist()
            pos = 0
            metrics["total_loss"] = float(vals[pos]); pos += 1
            metrics["active_terms"] = float(len(term_losses))
            metrics["raw_mean_loss"] = float(vals[pos]); pos += 1
            if tw_brier_t is not None:
                metrics["terminal_win_brier"] = float(vals[pos]); pos += 1
            for name, _, _ in pending_metrics:
                metrics[f"{name}_loss"] = float(vals[pos]); pos += 1
                metrics[f"{name}_n"] = float(vals[pos]); pos += 1
            return total, metrics
        return total


# =============================================================================
# Slice 3: Counterfactual 8-Branch Q^M_dist(s, o) & Abstract Macro Rollout
# =============================================================================


class CounterfactualMacroPlanner(nn.Module):
    """Deployed pure-Linear 8-branch counterfactual ``Q^M_dist(s, o)`` + abstract macro rollout.

    Evaluates strictly honest latents ``[h_t, z_opp, z_team, (z_macro), (z_forecast)]``
    (never ``global_state``) at ``MacroManager`` trigger cadence (0.5–1 Hz):
      - Projects honest latents to a compact abstract macro state ``z_m0`` (32d).
      - Estimates calibrated 7-class opponent strategic intent ``o_opp_hat`` from ``z_m``.
      - Rolls out ``K in [2, 4]`` steps of a bounded residual gated transition model
        ``z_m' = M(z_m, o_team, o_opp_hat)`` strictly in abstract latent space across
        all 8 candidate team options in parallel (never rolling ``jepa_dyn`` open-loop).
      - Evaluates all 8 option return distributions ``Q^M_dist(s, o)`` in ONE pure-Linear
        GEMM (``q_dist_gemm``) plus a zero-init rollout refinement residual (``q_roll_head``)
        and one pure-Linear win-probability GEMM (``win_gemm``) plus a zero-init rollout
        refinement residual (``win_roll_head``), zero ``Conv2d``.
      - Creates zero-init ``to_macro`` residual logit adapter ONLY when ``use_to_macro=True``
        so no dead weights are ever instantiated when live SMDP gradients are absent.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        planner_dim: int = CF_LATENT_DIM,
        hidden_dim: int = 64,
        num_options: int = CF_NUM_OPTIONS,
        num_opp_intents: int = CF_NUM_OPP_INTENTS,
        opt_emb_dim: int = CF_OPT_EMB_DIM,
        q_bins: int = CF_Q_BINS,
        q_vmin: float = CF_Q_VMIN,
        q_vmax: float = CF_Q_VMAX,
        rollout_steps: int = CF_ROLLOUT_STEPS,
        use_to_macro: bool = False,
    ) -> None:
        super().__init__()
        if int(planner_dim) < 8:
            raise ValueError(f"planner_dim must be >= 8, got {planner_dim}")
        if int(num_options) < 2:
            raise ValueError(f"num_options must be >= 2, got {num_options}")
        if int(q_bins) < 3:
            raise ValueError(f"q_bins must be >= 3, got {q_bins}")
        if float(q_vmax) <= float(q_vmin):
            raise ValueError(f"q_vmax ({q_vmax}) must exceed q_vmin ({q_vmin})")
        if not (2 <= int(rollout_steps) <= 4):
            raise ValueError(f"rollout_steps must be in [2, 4], got {rollout_steps}")

        self.in_dim = int(in_dim)
        self.planner_dim = int(planner_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_options = int(num_options)
        self.num_opp_intents = int(num_opp_intents)
        self.opt_emb_dim = int(opt_emb_dim)
        self.q_bins = int(q_bins)
        self.q_vmin = float(q_vmin)
        self.q_vmax = float(q_vmax)
        self.rollout_steps = int(rollout_steps)
        self.use_to_macro = bool(use_to_macro)
        self.summary_dim = self.num_options * 3

        self.state_enc = nn.Sequential(
            _ortho_linear(self.in_dim, self.hidden_dim),
            nn.SiLU(),
            _ortho_linear(self.hidden_dim, self.planner_dim, std=1.0),
            nn.LayerNorm(self.planner_dim),
        )
        self.opp_intent_head = _ortho_linear(self.planner_dim, self.num_opp_intents, std=0.01)

        # Tiny bounded abstract transition model M(z_m, o_team, o_opp_hat)
        self.team_opt_emb = nn.Embedding(2 * self.num_options, self.opt_emb_dim)
        nn.init.normal_(self.team_opt_emb.weight, mean=0.0, std=0.05)
        self.opp_opt_proj = nn.Linear(self.num_opp_intents, self.opt_emb_dim, bias=False)
        nn.init.orthogonal_(self.opp_opt_proj.weight, gain=0.5)
        self.trans_proj = _ortho_linear(
            self.planner_dim + 2 * self.opt_emb_dim,
            2 * self.planner_dim,
            std=1.0,
        )
        with torch.no_grad():
            assert self.trans_proj.bias is not None
            self.trans_proj.bias[: self.planner_dim].fill_(-1.0)
        self.trans_norm = nn.LayerNorm(self.planner_dim)

        # Single pure-Linear GEMM evaluating all 8 option branches simultaneously (zero Conv2d).
        self.q_dist_gemm = _ortho_linear(self.planner_dim, self.num_options * self.q_bins, std=0.01)
        self.q_roll_head = nn.Linear(self.planner_dim, self.q_bins, bias=True)
        nn.init.zeros_(self.q_roll_head.weight)
        nn.init.zeros_(self.q_roll_head.bias)
        self.win_gemm = _ortho_linear(self.planner_dim, self.num_options, std=0.01)
        self.win_roll_head = nn.Linear(self.planner_dim, 1, bias=True)
        nn.init.zeros_(self.win_roll_head.weight)
        nn.init.zeros_(self.win_roll_head.bias)

        # Side-specific zero-init logit residual into MacroManager ONLY when live SMDP trains it.
        if self.use_to_macro:
            self.to_macro: nn.Linear | None = nn.Linear(self.summary_dim, 2 * self.num_options, bias=False)
            nn.init.zeros_(self.to_macro.weight)
        else:
            self.to_macro = None

        bin_edges = torch.linspace(self.q_vmin, self.q_vmax, self.q_bins + 1, dtype=torch.float32)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        self.register_buffer("q_bin_centers", centers, persistent=True)

    def encode_state(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.shape[-1] != self.in_dim:
            raise ValueError(f"Expected cf input dim {self.in_dim}, got {x_in.shape[-1]}")
        return self.state_enc(x_in)

    def transition_step(
        self,
        z_m: torch.Tensor,
        o_team: torch.Tensor,
        o_opp_probs: torch.Tensor,
        is_red: torch.Tensor,
    ) -> torch.Tensor:
        """One mathematically bounded abstract macro step ``z_m' = M(z_m, o_team, o_opp_hat)``."""
        opt_l = o_team.long().clamp(0, self.num_options - 1)
        side_off = is_red.long().clamp(0, 1) * self.num_options
        e_team = self.team_opt_emb(opt_l + side_off).to(dtype=z_m.dtype)
        e_opp = self.opp_opt_proj(o_opp_probs.to(dtype=z_m.dtype))
        gate, cand = self.trans_proj(torch.cat([z_m, e_team, e_opp], dim=-1)).chunk(2, dim=-1)
        # Convex combination with tanh candidate keeps open-loop rollouts bounded and NaN-free.
        g = torch.sigmoid(gate.float()).to(dtype=z_m.dtype)
        z_next = (1.0 - g) * z_m + g * torch.tanh(cand)
        return self.trans_norm(z_next)

    def rollout_all_options(
        self,
        z_m0: torch.Tensor,
        is_red: torch.Tensor,
        *,
        steps: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Vectorized parallel abstract rollout across all ``num_options`` candidate plans."""
        n_steps = self.rollout_steps if steps is None else int(steps)
        if n_steps < 1:
            raise ValueError(f"rollout steps must be >= 1, got {n_steps}")
        lead = z_m0.shape[:-1]
        z_m = z_m0.unsqueeze(-2).expand(*lead, self.num_options, self.planner_dim)
        opt_ids = torch.arange(self.num_options, device=z_m0.device, dtype=torch.long)
        opt_ids = opt_ids.view(*([1] * len(lead)), self.num_options).expand(*lead, self.num_options)
        is_red_b = is_red.bool().unsqueeze(-1).expand(*lead, self.num_options)

        traj: list[torch.Tensor] = []
        for _ in range(n_steps):
            o_opp_hat = F.softmax(self.opp_intent_head(z_m).float(), dim=-1)
            z_m = self.transition_step(z_m, opt_ids, o_opp_hat, is_red_b)
            traj.append(z_m)
        return z_m, traj

    def macro_logit_residual(self, cf_summary: torch.Tensor, is_red: torch.Tensor) -> torch.Tensor:
        """Compute side-specific option logit residual ``(..., num_options)`` from counterfactual summary."""
        if self.to_macro is None:
            return cf_summary.new_zeros((*cf_summary.shape[:-1], self.num_options))
        raw = self.to_macro(cf_summary.to(dtype=self.to_macro.weight.dtype))
        blue = raw[..., : self.num_options]
        red = raw[..., self.num_options :]
        return torch.where(is_red.bool().unsqueeze(-1), red, blue)

    def forward(
        self,
        x_in: torch.Tensor,
        is_red: torch.Tensor,
        *,
        rollout_steps: int | None = None,
        grad_scale: float = 1.0,
        detach_summary: bool = False,
    ) -> dict[str, Any]:
        lead = x_in.shape[:-1]
        z_m0 = self.encode_state(_scale_grad(x_in, grad_scale))
        opp_logits = self.opp_intent_head(z_m0)
        z_m_final, _ = self.rollout_all_options(z_m0, is_red, steps=rollout_steps)

        q_base = self.q_dist_gemm(z_m0).view(*lead, self.num_options, self.q_bins)
        q_roll = self.q_roll_head(z_m_final)
        q_logits = q_base + q_roll
        q_probs, q_ent = _norm_entropy_cat(q_logits.float())
        q_exp = (q_probs * self.q_bin_centers.float()).sum(dim=-1)

        win_roll = self.win_roll_head(z_m_final).squeeze(-1)
        win_logits = self.win_gemm(z_m0) + win_roll
        win_probs, win_ent = _norm_entropy_bin(win_logits.float())

        q_scale = max(abs(self.q_vmin), abs(self.q_vmax), 1.0)
        q_exp_norm = (q_exp / q_scale).clamp(-1.0, 1.0)
        cf_summary = torch.cat([q_exp_norm, win_probs, q_ent.squeeze(-1)], dim=-1).to(dtype=z_m0.dtype)
        macro_logit_bias = (
            self.macro_logit_residual(cf_summary.detach() if detach_summary else cf_summary, is_red)
            if self.to_macro is not None
            else None
        )
        return {
            "z_m0": z_m0,
            "z_m_final": z_m_final,
            "q_logits": q_logits,
            "q_probs": q_probs,
            "q_expected": q_exp,
            "q_entropy": q_ent.squeeze(-1),
            "win_logits": win_logits,
            "win_probs": win_probs,
            "win_entropy": win_ent,
            "opp_intent_logits": opp_logits,
            "opp_intent_probs": F.softmax(opp_logits.float(), dim=-1),
            "cf_summary": cf_summary,
            "macro_logit_bias": macro_logit_bias,
        }


class CounterfactualMacroDecoders(nn.Module):
    """Export-strippable anti-collapse supervision decoders for ``CounterfactualMacroPlanner``."""

    def __init__(self, planner_dim: int = CF_LATENT_DIM) -> None:
        super().__init__()
        self.planner_dim = int(planner_dim)
        self.fut_site_maj_head = _ortho_linear(self.planner_dim, PYRAMID_SITE_MAJ_CLASSES, std=0.01)
        self.fut_win_head = _ortho_linear(self.planner_dim, 1, std=0.01)
        self.log_vars = nn.ParameterList(
            [nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in range(NUM_CF_LOSS_TERMS)]
        )

    def compute_loss(
        self,
        planner: CounterfactualMacroPlanner,
        cf_in: torch.Tensor,
        is_red: torch.Tensor,
        taken_opt: torch.Tensor,
        smdp_return: torch.Tensor,
        term_win: torch.Tensor,
        term_win_valid: torch.Tensor,
        opp_intent: torch.Tensor,
        opp_intent_valid: torch.Tensor,
        fut_in: torch.Tensor,
        fut_opt: torch.Tensor,
        fut_valid: torch.Tensor,
        fut_site_maj: torch.Tensor,
        fut_site_maj_valid: torch.Tensor,
        *,
        fut_opp_intent: torch.Tensor | None = None,
        fut_opp_intent_valid: torch.Tensor | None = None,
        grad_scale: float = 0.25,
        macro_mingru: nn.Module | None = None,
        h_det: torch.Tensor | None = None,
        h_macro_prev: torch.Tensor | None = None,
        z_macro_offset: int = 0,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute Kendall-weighted distributional counterfactual & rollout loss in fp32.

        When ``macro_mingru``, ``h_det``, and ``h_macro_prev`` are supplied with
        ``grad_scale > 0``, recomputes ``z_macro`` live from the captain's detached
        ``(h_det, h_macro_prev)`` snapshot and splices it into ``cf_in`` at
        ``[z_macro_offset : z_macro_offset + hidden_dim]`` so ``planner(..., grad_scale)``
        propagates a bounded auxiliary gradient (scaled exactly by ``grad_scale``, never
        ``grad_scale**2``) back into ``macro_mingru``. ``fut_in`` stays detached.
        """
        bsz = cf_in.shape[0]
        if bsz == 0:
            zero = cf_in.new_zeros((), dtype=torch.float32)
            return (zero, {}) if return_metrics else zero

        gs = float(grad_scale)
        if (
            macro_mingru is not None
            and gs > 0.0
            and h_det is not None
            and h_macro_prev is not None
            and int(getattr(macro_mingru, "hidden_dim", 0)) > 0
        ):
            z_live, _ = macro_mingru.step(h_det, h_macro_prev)
            s = int(z_macro_offset)
            e = s + int(z_live.shape[-1])
            if 0 <= s and e <= cf_in.shape[-1]:
                parts: list[torch.Tensor] = []
                if s > 0:
                    parts.append(cf_in[:, :s].detach())
                parts.append(z_live.to(dtype=cf_in.dtype))
                if e < cf_in.shape[-1]:
                    parts.append(cf_in[:, e:].detach())
                cf_in = torch.cat(parts, dim=-1)

        out = planner(cf_in, is_red, grad_scale=gs)
        opt_idx = taken_opt.long().clamp(0, planner.num_options - 1)
        b_ar = torch.arange(bsz, device=cf_in.device, dtype=torch.long)

        term_losses: list[tuple[int, torch.Tensor]] = []
        metrics: dict[str, float] = {}

        def _rec(idx: int, name: str, val: torch.Tensor | None) -> None:
            if val is not None:
                term_losses.append((idx, val))
                if return_metrics:
                    metrics[f"cf_{name}_loss"] = float(val.detach().item())

        # 0. Q^M_dist(s, o_taken) HL-Gauss cross-entropy against realized SMDP return
        q_taken_logits = out["q_logits"][b_ar, opt_idx].float()
        q_tgt = compute_hl_gauss_targets(
            smdp_return.float(),
            planner.q_bins,
            vmin=planner.q_vmin,
            vmax=planner.q_vmax,
        )
        q_log_p = F.log_softmax(q_taken_logits, dim=-1)
        q_loss = (-(q_tgt * q_log_p).sum(dim=-1)).mean()
        _rec(0, "q_dist", q_loss)

        # 1. Calibrated win probability BCE (draws masked invalid)
        win_taken_logits = out["win_logits"][b_ar, opt_idx].float()
        w_l, _ = _masked_bce(win_taken_logits, term_win, term_win_valid)
        _rec(1, "win_prob", w_l)

        # 2. Opponent strategic intent posterior CE (k=0 plus rolled-out k>=1 when supplied)
        oi_l, _ = _masked_ce(out["opp_intent_logits"], opp_intent, opp_intent_valid)

        # 3-5. Autoregressive K-step abstract macro rollout consistency & semantic anti-collapse
        n_steps = min(planner.rollout_steps, int(fut_in.shape[1]))
        z_pred = out["z_m0"]
        dyn_steps: list[torch.Tensor] = []
        sm_steps: list[torch.Tensor] = []
        fw_steps: list[torch.Tensor] = []
        oi_fut_steps: list[torch.Tensor] = []
        for k in range(n_steps):
            fv_k = fut_valid[:, k].bool()
            if not bool(fv_k.any().item()):
                break
            o_step = opt_idx if k == 0 else fut_opt[:, k - 1].long().clamp(0, planner.num_options - 1)
            o_opp_k = F.softmax(planner.opp_intent_head(z_pred).float(), dim=-1)
            z_pred = planner.transition_step(z_pred, o_step, o_opp_k, is_red)
            if fut_opp_intent is not None and fut_opp_intent_valid is not None:
                oi_k, _ = _masked_ce(
                    planner.opp_intent_head(z_pred),
                    fut_opp_intent[:, k],
                    fv_k & fut_opp_intent_valid[:, k].bool(),
                )
                if oi_k is not None:
                    oi_fut_steps.append(oi_k)
            with torch.no_grad():
                z_tgt = planner.encode_state(fut_in[:, k]).detach().float()
            cos_err = 1.0 - F.cosine_similarity(z_pred.float(), z_tgt, dim=-1)
            dyn_k = torch.where(fv_k, cos_err, torch.zeros_like(cos_err)).sum() / fv_k.sum().float().clamp_min(1.0)
            dyn_steps.append(dyn_k)

            sm_l, _ = _masked_ce(
                self.fut_site_maj_head(z_pred),
                fut_site_maj[:, k],
                fv_k & fut_site_maj_valid[:, k].bool(),
            )
            if sm_l is not None:
                sm_steps.append(sm_l)
            fw_l, _ = _masked_bce(
                self.fut_win_head(z_pred).squeeze(-1),
                term_win,
                fv_k & term_win_valid.bool(),
            )
            if fw_l is not None:
                fw_steps.append(fw_l)

        oi_fut_mean = torch.stack(oi_fut_steps).mean() if oi_fut_steps else None
        if oi_fut_mean is not None:
            if return_metrics:
                metrics["cf_fut_opp_intent_loss"] = float(oi_fut_mean.detach().item())
            oi_combined = 0.5 * (oi_l + oi_fut_mean) if oi_l is not None else oi_fut_mean
            _rec(2, "opp_intent", oi_combined)
        else:
            _rec(2, "opp_intent", oi_l)
        _rec(3, "latent_dyn", torch.stack(dyn_steps).mean() if dyn_steps else None)
        _rec(4, "fut_site_maj", torch.stack(sm_steps).mean() if sm_steps else None)
        _rec(5, "fut_win", torch.stack(fw_steps).mean() if fw_steps else None)

        if not term_losses:
            zero = cf_in.new_zeros((), dtype=torch.float32)
            return (zero, metrics) if return_metrics else zero

        weighted = []
        for idx, lt in term_losses:
            lv_i = self.log_vars[idx].clamp(-4.0, 4.0)
            weighted.append(torch.exp(-lv_i) * lt + 0.5 * lv_i)
        total = torch.stack(weighted).mean()
        if return_metrics:
            metrics["cf_total_loss"] = float(total.detach().item())
            metrics["cf_active_terms"] = float(len(term_losses))
            metrics["cf_q_entropy"] = float(out["q_entropy"].detach().mean().item())
            metrics["cf_n"] = float(bsz)
            sr_f = smdp_return.detach().float()
            oob = (sr_f < planner.q_vmin) | (sr_f > planner.q_vmax)
            metrics["cf_q_oob_frac"] = float(oob.float().mean().item())
            return total, metrics
        return total


def horizon_pyramid_bottleneck_param_count(
    in_dim: int,
    d_model: int = 128,
    *,
    pyramid_dim: int = PYRAMID_LATENT_DIM,
    hidden_dim: int = 64,
) -> int:
    """Closed-form parameter count for ``HorizonPyramidBottleneck``."""
    in_d = int(in_dim)
    dm = int(d_model)
    p = int(pyramid_dim)
    h = int(hidden_dim)
    summary_logits = (
        PYRAMID_SITE_MAJ_CLASSES + PYRAMID_ENEMY_INTENT_CLASSES + PYRAMID_NUM_SURVIVAL_BINS + 1
    )
    encoder_params = h * (in_d + p + 1) + 3 * p
    summary_head_params = summary_logits * (p + 1)
    to_actor_params = (p + PYRAMID_SUMMARY_VEC_DIM) * dm
    return encoder_params + summary_head_params + to_actor_params


def horizon_pyramid_decoders_param_count(
    pyramid_dim: int = PYRAMID_LATENT_DIM,
    *,
    grid_size: int = PYRAMID_GRID_SIZE,
    hidden_dim: int = 128,
    horizons: tuple[int, ...] = PYRAMID_FIXED_HORIZONS,
    gammas: tuple[float, ...] = PYRAMID_GAMMAS,
    q16_emb_dim: int = 16,
) -> int:
    """Closed-form parameter count for export-strippable ``MultiHorizonPyramidDecoders``."""
    p = int(pyramid_dim)
    h = int(hidden_dim)
    n_h = len(horizons)
    cone_total = sum(cg * cg for cg in resolve_cone_grids(int(grid_size), gammas))
    trunk_params = p * h + 3 * h
    lin_out = (
        3 * cone_total
        + n_h * (PYRAMID_SITE_MAJ_CLASSES + PYRAMID_DELTA_BINS + 2 * PYRAMID_HP_BINS)
        + 3 * PYRAMID_NUM_SURVIVAL_BINS
        + 3
        + PYRAMID_OUTCOME_REASON_CLASSES
        + FOVEAL_NUM_CELLS
    )
    q16_single = QUADTREE16_BRANCHING * (3 * h + 5 * int(q16_emb_dim) + 3)
    return trunk_params + lin_out * (h + 1) + 3 * q16_single + NUM_PYRAMID_LOSS_TERMS


def macro_cf_planner_param_count(
    in_dim: int,
    *,
    planner_dim: int = CF_LATENT_DIM,
    hidden_dim: int = 64,
    num_options: int = CF_NUM_OPTIONS,
    num_opp_intents: int = CF_NUM_OPP_INTENTS,
    opt_emb_dim: int = CF_OPT_EMB_DIM,
    q_bins: int = CF_Q_BINS,
    use_to_macro: bool = False,
) -> int:
    """Closed-form parameter count for ``CounterfactualMacroPlanner``."""
    in_d = int(in_dim)
    p = int(planner_dim)
    h = int(hidden_dim)
    k = int(num_options)
    n_i = int(num_opp_intents)
    e = int(opt_emb_dim)
    qb = int(q_bins)
    state_enc = h * (in_d + p + 1) + 3 * p
    opp_head = n_i * (p + 1)
    transition = (2 * k + n_i) * e + 2 * p * (p + 2 * e + 2)
    q_and_win = (k * qb + qb + k + 1) * (p + 1)
    to_macro = (3 * k) * (2 * k) if use_to_macro else 0
    return state_enc + opp_head + transition + q_and_win + to_macro


def macro_cf_decoders_param_count(planner_dim: int = CF_LATENT_DIM) -> int:
    """Closed-form parameter count for export-strippable ``CounterfactualMacroDecoders``."""
    p = int(planner_dim)
    return (PYRAMID_SITE_MAJ_CLASSES + 1) * (p + 1) + NUM_CF_LOSS_TERMS
