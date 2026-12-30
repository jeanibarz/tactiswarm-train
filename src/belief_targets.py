"""Standalone GPU-vectorized belief-ghost target extraction (extracted from src/train.py, #1095).

Lives outside src/train.py so src/eval_v2.py and src/bc_warmstart.py never need upward
lazy imports from the trainer monolith.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
