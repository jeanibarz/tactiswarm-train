"""Bot-gated safe utility-tick auxiliary BC for escaping the zero-throw basin.

Reuses the existing safety masks in ``src.bots`` (``_breacher_flashbang_mask`` and
``_scout_utility_mask``) evaluated strictly on the **learner's own current heading**
(zero aim hijacking, zero teammate-in-blast/point-blank/spawn-spam throws, Smokers
excluded because smoke usage is already healthy).

Loss is normalized by ``alive_denom`` (never ``mask.sum()``) so rare-tick minibatches
cannot spike policy gradients, and decays linearly to ``0.0`` by ``decay_frac`` so PPO
and CTDE flash/HE outcome shaping take full control.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from sim.contract import (
    DEFAULT_VISION_RANGE,
    SO_AIM_COS as OBS_AIM_COS,
    SO_AIM_SIN as OBS_AIM_SIN,
    SO_ALIVE as OBS_ALIVE,
    SO_ARMED_A as OBS_ARMED_A,
    SO_ARMED_B as OBS_ARMED_B,
    SO_BLIND as OBS_BLIND,
    SO_RELOAD_FRAC as OBS_RELOAD,
    SO_ROLE_BREACHER as OBS_ROLE_BREACHER,
    SO_ROLE_SCOUT as OBS_ROLE_SCOUT,
    SO_SITE_A_DX as OBS_SITE_A_DX,
    SO_SITE_A_DY as OBS_SITE_A_DY,
    SO_SITE_B_DX as OBS_SITE_B_DX,
    SO_SITE_B_DY as OBS_SITE_B_DY,
    SO_SMOKE_CD as OBS_SMOKE_CD,
    SO_SMOKE_CHARGES as OBS_SMOKES,
    SO_TICK_NORM as OBS_TIME,
    SO_UTIL_KIND as OBS_UTIL_TYPE,
    TOK_ENEMY_MEM,
    TOK_ENEMY_VIS,
)
from src.bots import (
    BLIND_EVADE_THRESH,
    HE_MIN_ROUND_TIME,
    _DEFUSE_CHANNEL_R2,
    _MAP_H_F,
    _MAP_W_F,
    _RUSH_IN_SITE_R2,
    _TokenIndex,
    _all_enemies_dead_mask,
    _breacher_flashbang_mask,
    _scout_utility_mask,
)
from src.model import apply_stance_mask

UTIL_STANCE_IDX = 3

_F01 = np.float32(0.1)
_F05 = np.float32(0.5)
_FM05 = np.float32(-0.5)
_F1E_3 = np.float32(1e-3)


def util_bc_schedule(frac: float, coef_init: float, decay_frac: float = 0.60) -> float:
    """Linearly decay auxiliary utility BC coefficient from ``coef_init`` to ``0.0``."""
    c0 = float(coef_init)
    df = float(decay_frac)
    if not math.isfinite(c0) or c0 <= 0.0:
        return 0.0
    if not math.isfinite(df) or df <= 0.0:
        return 0.0
    p = max(0.0, min(1.0, float(frac)))
    if p >= df:
        return 0.0
    return c0 * (1.0 - p / df)


def _safe_util_mask_for_team(
    self_obs: np.ndarray,
    ray_obs: np.ndarray,
    tokens: np.ndarray,
    token_mask: np.ndarray,
    *,
    team: int,
    flash_safety: float,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> np.ndarray:
    """Evaluate Breacher flash and Scout HE safety masks for a single team ``(M,)``."""
    m = int(self_obs.shape[0])
    if m == 0:
        return np.zeros((0,), dtype=bool)

    so = self_obs[:, None, :]
    ro = ray_obs[:, None, :, :]
    tk = tokens[:, None, :, :]
    tm = np.asarray(token_mask, dtype=np.uint8)[:, None, :]

    alive = so[..., OBS_ALIVE] > _F05
    is_breacher = alive & (so[..., OBS_ROLE_BREACHER] > _F05)
    is_scout = alive & (so[..., OBS_ROLE_SCOUT] > _F05) & (~is_breacher)
    if so.shape[-1] > OBS_UTIL_TYPE:
        # Strictly guard utility kind: flashbang (+1) for Breacher, HE (-1) for Scout.
        util_type = so[..., OBS_UTIL_TYPE]
        is_breacher = is_breacher & (util_type > _F05)
        is_scout = is_scout & (util_type < _FM05)

    if not (bool(is_breacher.any()) or bool(is_scout.any())):
        return np.zeros((m,), dtype=bool)

    util_ready = (so[..., OBS_SMOKE_CD] <= _F1E_3) & (so[..., OBS_SMOKES] > _F01)
    if not bool(((is_breacher | is_scout) & util_ready).any()):
        return np.zeros((m,), dtype=bool)

    is_reloading = so[..., OBS_RELOAD] > _F1E_3
    blinded = so[..., OBS_BLIND] > BLIND_EVADE_THRESH
    all_enemies_dead = _all_enemies_dead_mask(so)
    time_norm = so[..., OBS_TIME]

    site_a_dx = so[..., OBS_SITE_A_DX] * _MAP_W_F
    site_a_dy = so[..., OBS_SITE_A_DY] * _MAP_H_F
    site_b_dx = so[..., OBS_SITE_B_DX] * _MAP_W_F
    site_b_dy = so[..., OBS_SITE_B_DY] * _MAP_H_F
    site_a_dist2 = site_a_dx * site_a_dx + site_a_dy * site_a_dy
    site_b_dist2 = site_b_dx * site_b_dx + site_b_dy * site_b_dy

    armed_a = so[..., OBS_ARMED_A] > _F05
    armed_b = so[..., OBS_ARMED_B] > _F05
    any_armed = armed_a | armed_b
    red_retake = any_armed if team == 1 else np.zeros((m, 1), dtype=bool)

    # Armed site takes priority; otherwise evaluate toward whichever site is nearer.
    go_b = np.where(armed_a, False, np.where(armed_b, True, site_b_dist2 < site_a_dist2))
    goal_dx = np.where(go_b, site_b_dx, site_a_dx)
    goal_dy = np.where(go_b, site_b_dy, site_a_dy)
    site_dist2 = goal_dx * goal_dx + goal_dy * goal_dy
    site_dist = np.sqrt(site_dist2)

    in_site_r2 = np.where(red_retake, _DEFUSE_CHANNEL_R2, _RUSH_IN_SITE_R2)
    channeling = site_dist2 < in_site_r2

    aim_rad = np.arctan2(so[..., OBS_AIM_SIN], so[..., OBS_AIM_COS])
    tok_idx = _TokenIndex(tk, tm)
    enemy_vis = tok_idx.nearest(TOK_ENEMY_VIS, include_vis_attrs=True)
    enemy_mem = tok_idx.nearest(TOK_ENEMY_MEM)
    sound = tok_idx.nearest_threat_sound()

    out = np.zeros((m, 1), dtype=bool)
    if bool((is_breacher & util_ready).any()):
        out |= _breacher_flashbang_mask(
            is_breacher,
            util_ready,
            is_reloading,
            blinded,
            channeling,
            red_retake,
            all_enemies_dead,
            team,
            time_norm,
            goal_dx,
            goal_dy,
            site_dist,
            enemy_vis,
            enemy_mem,
            sound,
            aim_rad,
            tok_idx,
            any_armed=any_armed,
            flash_safety=float(flash_safety),
        )
    if bool((is_scout & util_ready).any()):
        out |= _scout_utility_mask(
            so,
            is_scout,
            util_ready,
            is_reloading,
            blinded,
            channeling,
            red_retake,
            all_enemies_dead,
            team,
            go_b,
            goal_dx,
            goal_dy,
            site_dist,
            any_armed,
            enemy_vis,
            enemy_mem,
            sound,
            aim_rad,
            aim_rad,
            ro,
            tok_idx,
            enemy_vis_raw=enemy_vis,
            allow_emergency_smoke=False,
            vision_range=vision_range,
        )
    return out[:, 0]


def compute_safe_util_bc_mask(
    self_obs: np.ndarray,
    ray_obs: np.ndarray,
    tokens: np.ndarray,
    token_mask: np.ndarray,
    *,
    flash_safety: float = 0.5,
    out: np.ndarray | None = None,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> np.ndarray:
    """Compute flat ``(N,)`` bool mask of safe Breacher-flash / Scout-HE ticks.

    Splits streams by ``self_obs[:, 9]`` (``0.0`` = Blue, ``1.0`` = Red) so mixed
    side-split and dual-self-play batches are handled identically. Smokers and dead
    agents are strictly excluded.
    """
    n = int(self_obs.shape[0])
    result = out if out is not None else np.zeros((n,), dtype=bool)
    if result.shape != (n,) or result.dtype != np.bool_:
        raise ValueError(f"out must have shape ({n},) and dtype bool, got {result.shape}/{result.dtype}")
    result.fill(False)
    if n == 0:
        return result

    is_red = self_obs[:, 9] > _F05
    alive = self_obs[:, OBS_ALIVE] > _F05
    is_br = alive & (self_obs[:, OBS_ROLE_BREACHER] > _F05)
    is_sc = alive & (self_obs[:, OBS_ROLE_SCOUT] > _F05) & (~is_br)
    if self_obs.shape[1] > OBS_UTIL_TYPE:
        util_type = self_obs[:, OBS_UTIL_TYPE]
        is_br = is_br & (util_type > _F05)
        is_sc = is_sc & (util_type < _FM05)
    # Cheap pre-filter before slicing tokens/ray_obs or constructing _TokenIndex.
    # Matches _breacher_flashbang_mask (allows early visible-enemy flashes) and
    # _scout_utility_mask (strictly gates HE on time_norm > HE_MIN_ROUND_TIME).
    role_ok = is_br | (is_sc & (self_obs[:, OBS_TIME] > HE_MIN_ROUND_TIME))
    ready = (
        role_ok
        & (self_obs[:, OBS_SMOKE_CD] <= _F1E_3)
        & (self_obs[:, OBS_SMOKES] > _F01)
        & (self_obs[:, OBS_RELOAD] <= _F1E_3)
        & (self_obs[:, OBS_BLIND] <= BLIND_EVADE_THRESH)
    )
    if not bool(ready.any()):
        return result

    b_idx = np.flatnonzero(ready & (~is_red))
    if b_idx.size > 0:
        result[b_idx] = _safe_util_mask_for_team(
            self_obs[b_idx],
            ray_obs[b_idx],
            tokens[b_idx],
            token_mask[b_idx],
            team=0,
            flash_safety=flash_safety,
            vision_range=vision_range,
        )
    r_idx = np.flatnonzero(ready & is_red)
    if r_idx.size > 0:
        result[r_idx] = _safe_util_mask_for_team(
            self_obs[r_idx],
            ray_obs[r_idx],
            tokens[r_idx],
            token_mask[r_idx],
            team=1,
            flash_safety=flash_safety,
            vision_range=vision_range,
        )
    return result


def compute_util_bc_loss(
    s_logits: torch.Tensor,
    stance_mask: torch.Tensor | None,
    util_bc_mask: torch.Tensor,
    alive_mask_f: torch.Tensor,
    *,
    util_idx: int = UTIL_STANCE_IDX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked CE nudging ``UTIL`` strictly on safe ticks, normalized by ``alive_denom``.

    Returns ``(loss, active_frac)`` in fp32. ``torch.compile``-safe and NaN-free even
    when ``util_bc_mask`` is empty or coincides with a masked-out ``UTIL`` action.
    """
    alive_f = alive_mask_f.to(torch.float32)
    alive_denom = alive_f.sum().clamp_min(1.0)
    valid = util_bc_mask.bool() & (alive_f > 0.5)
    if stance_mask is not None:
        sm = stance_mask.bool()
        valid = valid & sm[..., util_idx]
        s_f = apply_stance_mask(s_logits.float(), sm)
    else:
        s_f = s_logits.float()

    lp_u = F.log_softmax(s_f, dim=-1)[..., util_idx]
    nll_u = torch.where(valid, -lp_u, torch.zeros_like(lp_u))
    loss = nll_u.sum() / alive_denom
    frac = valid.to(torch.float32).sum() / alive_denom
    return loss, frac
