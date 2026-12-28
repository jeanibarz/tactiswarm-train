"""Optional Layer-1/3 shooter-specific fast credit for aiming (``--aim-credit-coef``, issue #1441).

Modularity note (Rule #6): this module is a **shooter-specific training adapter**, NOT part of the
game-agnostic Tier-2 world-model core. Non-shooter games leave ``--aim-credit-coef 0.0`` (default).

A win or a loss arrives hundreds of ticks after an action, so looking the wrong way when an enemy appears is
drowned in everything else. This module judges each action by how the player's own aim error to the nearest
enemy on a clear, unsmoked, unblinded line evolves over the next 3 seconds, weighted by what that error was
measured to cost (125 fights, 8 replays each, t46 against c3e).

Fixes over the earlier prototype (``fcac3988``):
- ``src/train.py`` refreshes ``buf_live_tiles_env`` on **100%** of updates when ``--aim-credit-coef > 0``
  (previously refreshed only on ``run_jepa_this_update``, leaving 75% of updates raycasting stale maps).
- Masks contact to ``False`` when the player is flash-blind (``SO_BLIND > 0.05``) or inside smoke
  (``SO_IN_SMOKE > 0.5``), and blocks LOS segments intersecting visible ``TOK_SMOKE`` clouds.
- Clamps ray X to ``w - 1`` and Y to ``h - 1`` using ``sim.contract.TILE_*`` constants.

Only aiming is credited. The credit is a biased, short-horizon advantage added to the usual one, not a
potential: losing contact, killing the enemy, and staying hidden are all worth exactly 0.
"""

from __future__ import annotations

import math

import torch

from sim.contract import (
    MAX_AGENTS,
    SO_AIM_COS,
    SO_AIM_SIN,
    SO_ALIVE,
    SO_BLIND,
    SO_IN_SMOKE,
    SO_TEAM,
    TILE_DOOR,
    TILE_THIN_COVER,
    TILE_WALL,
    TOK_SMOKE,
)

# Aim error (degrees) -> players lost.
AIM_DEG = (10.0, 30.0, 55.0, 65.0, 120.0)
AIM_COST = (0.0, 0.14, 0.21, 0.32, 0.33)

CONTACT_RANGE_M = 40.0  # 90% of the measured fights were closer than this
LOS_SAMPLES = 64
HORIZON_TICKS = 60  # 3 seconds
DECAY = 0.95
POS_SCALE_M = 64.0  # observations divide positions by this (``inv_map`` in sim/core_obs.inc)
TOK_REL_POS_SCALE_M = 32.0  # ``push_token`` stores (tx - ax) / 32.0 in slots [6, 7]
TOK_SMOKE_RADIUS_SCALE_M = 10.0  # ``ts_obs_push_smoke_if_near`` stores radius * 0.1 in slot 11
BLIND_CONTACT_THRESH = 0.05
_BLOCKING_TILES = (TILE_WALL, TILE_THIN_COVER, TILE_DOOR)


def validate_aim_credit_coef(coef: float | None) -> float:
    """Return the coefficient as a float, or raise if it is negative or not finite."""
    c = 0.0 if coef is None else float(coef)
    if not math.isfinite(c) or c < 0.0:
        raise ValueError(f"--aim-credit-coef must be finite and >= 0.0, got {coef!r}")
    return c


def _aim_cost(err_deg: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear cost of an aim error, flat outside the measured range."""
    out = torch.zeros_like(err_deg)
    for x0, x1, y0, y1 in zip(AIM_DEG[:-1], AIM_DEG[1:], AIM_COST[:-1], AIM_COST[1:], strict=True):
        out = out + (y1 - y0) * ((err_deg - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return out


def _smoke_occludes_segments(
    who: torch.Tensor,
    delta_xy: torch.Tensor,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Return ``(K,)`` bool indicating whether any valid ``TOK_SMOKE`` circle intersects segment ``0 -> delta_xy``."""
    sm_valid = (token_mask[who] > 0.5) & (tokens[who, :, TOK_SMOKE] > 0.5)  # (K, M)
    sx = tokens[who, :, 6].float() * TOK_REL_POS_SCALE_M
    sy = tokens[who, :, 7].float() * TOK_REL_POS_SCALE_M
    sr = (tokens[who, :, 11].float() * TOK_SMOKE_RADIUS_SCALE_M).clamp_min(0.0)
    dx = delta_xy[:, 0:1].float()
    dy = delta_xy[:, 1:2].float()
    d_sq = (dx * dx + dy * dy).clamp_min(1e-6)
    t_proj = ((dx * sx + dy * sy) / d_sq).clamp(0.0, 1.0)
    dist_sq = (t_proj * dx - sx) ** 2 + (t_proj * dy - sy) ** 2
    return (sm_valid & (dist_sq <= sr * sr)).any(dim=-1)


@torch.no_grad()
def nearest_threat(
    self_obs: torch.Tensor,
    global_state: torch.Tensor,
    tiles: torch.Tensor,
    tile_row: torch.Tensor | None = None,
    max_range_m: float = CONTACT_RANGE_M,
    *,
    tokens: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per player: is a living enemy within range on a clear unsmoked line, and the aim error to the nearest one.

    ``self_obs`` (N, D) and ``global_state`` (N, G) are per player. ``tiles`` is (M, H, W), 1 m cells indexed
    [y][x], and ``tile_row`` (N,) says which map each player is on (default: one map per player).
    """
    n, (_, h, w) = self_obs.shape[0], tiles.shape
    row = torch.arange(n, device=self_obs.device) if tile_row is None else tile_row
    agents = global_state[:, 16 : 16 + 4 * MAX_AGENTS].reshape(n, MAX_AGENTS, 4)
    me = self_obs[:, None, :2] * POS_SCALE_M
    my_side = torch.where(self_obs[:, SO_TEAM] > 0.5, -1.0, 1.0)  # global state: +1 team 0, -1 team 1
    delta = agents[..., :2] * POS_SCALE_M - me
    dist = delta.norm(dim=-1)
    ok = (agents[..., 3] * my_side[:, None] < -0.5) & (dist <= max_range_m)
    who, foe = ok.nonzero(as_tuple=True)  # cast rays only for living enemies in range
    if who.numel() > 0:
        frac = torch.linspace(0.0, 1.0, LOS_SAMPLES, device=self_obs.device)[None, :, None]
        pts = (me[who, 0][:, None] + delta[who, foe][:, None] * frac).long()
        cx = pts[..., 0].clamp_(0, w - 1)
        cy = pts[..., 1].clamp_(0, h - 1)
        hit = tiles.reshape(-1)[(row[who, None] * h + cy) * w + cx]
        blocked = torch.zeros_like(hit, dtype=torch.bool)
        for tile in _BLOCKING_TILES:
            blocked |= hit == tile
        clear = ~blocked.any(dim=-1)
        if tokens is not None and token_mask is not None:
            clear = clear & (~_smoke_occludes_segments(who, delta[who, foe], tokens, token_mask))
        ok[who, foe] = clear
    best = torch.where(ok, dist, torch.full_like(dist, float("inf"))).argmin(dim=1, keepdim=True)
    contact = ok.gather(1, best).squeeze(1)
    d = delta.gather(1, best[..., None].expand(-1, -1, 2)).squeeze(1)
    cos = (d[:, 0] * self_obs[:, SO_AIM_COS] + d[:, 1] * self_obs[:, SO_AIM_SIN]) / d.norm(dim=-1).clamp_min(1e-6)
    return contact, torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0)))


@torch.no_grad()
def aim_cost_in_contact(
    self_obs: torch.Tensor,
    global_state: torch.Tensor,
    tiles: torch.Tensor,
    tile_row: torch.Tensor | None = None,
    *,
    tokens: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per player: players lost because of the current aim error, and whether a seeing living player is in contact."""
    contact, err = nearest_threat(
        self_obs, global_state, tiles, tile_row, tokens=tokens, token_mask=token_mask
    )
    can_see = self_obs[:, SO_ALIVE] > 0.5
    if self_obs.shape[1] > SO_BLIND:
        can_see = can_see & (self_obs[:, SO_BLIND] <= BLIND_CONTACT_THRESH)
    if self_obs.shape[1] > SO_IN_SMOKE:
        can_see = can_see & (self_obs[:, SO_IN_SMOKE] <= 0.5)
    contact = contact & can_see
    return _aim_cost(err) * contact, contact


@torch.no_grad()
def aim_credit(cost: torch.Tensor, contact: torch.Tensor, alive: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
    """How much each action improved the aim: cost before it minus the average cost of the contact ticks after it.

    ``cost``, ``contact`` and ``alive`` are (T+1, N) before each step; ``done`` (T, N) ends the round after step
    t. Before contact the reference is the average cost in contact, so meeting an enemy is worth 0 on average:
    more when already aiming at them, less when looking away. The average looks ``HORIZON_TICKS`` ahead with
    weight ``DECAY`` per tick and stops at death, at the end of the round and at the end of the rollout. An
    action followed by no contact gets 0.
    """
    t_len = done.shape[0]
    seen = contact.to(cost.dtype)
    before = torch.where(contact, cost, (cost * seen).sum() / seen.sum().clamp_min(1.0))[:-1]
    link = (~done.bool() & alive[1:].bool()).to(cost.dtype)  # step t leads to a living player in the same round
    open_ = torch.ones_like(before)
    total, weight = torch.zeros_like(before), torch.zeros_like(before)
    for k in range(1, min(HORIZON_TICKS, t_len) + 1):
        m = t_len - k + 1  # steps that still have k ticks after them
        open_ = open_[:m] * link[k - 1 :]
        w = DECAY ** (k - 1) * open_ * seen[k:]
        total[:m] += w * cost[k:]
        weight[:m] += w
    return (before - total / weight.clamp_min(1e-6)) * (weight > 0) * alive[:-1].to(cost.dtype)
