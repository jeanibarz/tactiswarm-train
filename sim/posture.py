"""Vectorized PyTorch (CPU / CUDA) AutoPosture controller for Issue #119 Slice P0.

Matches ``viewer/auto_posture.py:AutoPosture`` + ``viewer/server.py`` maneuver/temp-posture
skip semantics tick-for-tick with zero host-device synchronization and zero ``TSAgent`` ABI
bloat, emitting ``TS_POSTURE_ACT_*`` uint8 action codes (``0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE``)
directly consumable by ``TactiSwarmVecEnv.step(..., postures=...)`` and
``TactiSwarmCudaVecEnv.step(..., postures=...)``.
"""

from __future__ import annotations

import numpy as np
import torch

from .contract import (
    AUTO_POSTURE_CROUCH_HOLD_TICKS,
    AUTO_POSTURE_FLAG_EVADE,
    AUTO_POSTURE_FLAG_IN_COVER,
    AUTO_POSTURE_FLAG_TEMP_POSTURE,
    AUTO_POSTURE_PRONE_HOLD_TICKS,
    AUTO_POSTURE_PRONE_RELEASE_MOVE_TICKS,
    AUTO_POSTURE_PRONE_SUPPRESSION,
    MAX_AGENTS,
    POSTURE_ACT_KEEP,
    POSTURE_CROUCH,
    POSTURE_PRONE,
    POSTURE_STAND,
)

_OBS_ALIVE = 8
_OBS_ROLE_BREACHER = 10
_OBS_IN_SITE = 30
_OBS_SUPPRESSION = 35
_OBS_CROUCH = 36
_OBS_WEAPON_SHOTGUN = 43
_OBS_SHIELD_HP = 48
_OBS_IS_PISTOL = 50
_OBS_IS_KNIFE = 51
_OBS_EVADE_TICKS = 56


class GpuBatchAutoPosture:
    """Zero-sync vectorized PyTorch parity runner for ``viewer/auto_posture.py:AutoPosture``.

    Intended as the Arm 1 heuristic control on both CPU and CUDA vectorized rollouts
    without adding heuristic counters to ``TSAgent``.
    """

    def __init__(
        self,
        n_envs: int,
        n_agents: int = MAX_AGENTS,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_envs = int(n_envs)
        self.n_agents = int(n_agents)
        self.device = torch.device(device)
        self.still_ticks = torch.zeros((self.n_envs, self.n_agents), dtype=torch.int32, device=self.device)
        self.moving_ticks = torch.zeros((self.n_envs, self.n_agents), dtype=torch.int32, device=self.device)
        self.posture = torch.full(
            (self.n_envs, self.n_agents), POSTURE_STAND, dtype=torch.uint8, device=self.device
        )
        # Fallback cover latch used only when ``state_flags`` is omitted (synthetic obs-only tests).
        self._latched_in_cover = torch.zeros((self.n_envs, self.n_agents), dtype=torch.bool, device=self.device)

    def reset(self, env_mask: torch.Tensor | np.ndarray | None = None) -> None:
        """Reset all environments (``env_mask is None``) or only masked environments (e.g. ``dones``)."""
        if self.n_envs == 0:
            return
        if env_mask is None:
            self.still_ticks.zero_()
            self.moving_ticks.zero_()
            self.posture.fill_(POSTURE_STAND)
            self._latched_in_cover.zero_()
            return
        if isinstance(env_mask, torch.Tensor):
            m = env_mask.to(device=self.device) != 0
        else:
            m = torch.as_tensor(np.asarray(env_mask) != 0, dtype=torch.bool, device=self.device)
        m = m.reshape(self.n_envs, 1)
        keep = ~m
        self.still_ticks.mul_(keep)
        self.moving_ticks.mul_(keep)
        self.posture = torch.where(m, torch.full_like(self.posture, POSTURE_STAND), self.posture)
        self._latched_in_cover = self._latched_in_cover & keep

    def reset_done(self, dones: torch.Tensor | np.ndarray) -> None:
        """Alias for ``reset(env_mask=dones)`` for ``auto_reset=True`` training loops."""
        self.reset(env_mask=dones)

    @torch.no_grad()
    def decide(
        self,
        self_obs: torch.Tensor | np.ndarray,
        move_dirs: torch.Tensor | np.ndarray,
        *,
        state_flags: torch.Tensor | np.ndarray | None = None,
        live_mask: torch.Tensor | np.ndarray | None = None,
        seat_mask: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        """Compute ``uint8 [N, A]`` posture action codes (``0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE``).

        Parameters
        ----------
        self_obs:
            Agent self observations ``[N, A, D]`` float32 (CPU or GPU).
        move_dirs:
            Chosen movement directions ``[N, A]`` uint8 (bit 7 ``MOVE_EGO_FLAG`` is masked out).
        state_flags:
            Optional ``[N, A]`` uint8 tensor from ``env.get_auto_posture_flags()`` carrying exact
            ``in_cover`` (bit 0), ``TS_DYN_TEMP_POSTURE_BIT`` (bit 1), and ``evade_ticks > 0`` (bit 2).
            Recommended for exact parity with ``viewer/auto_posture.py`` + ``viewer/server.py``.
            When omitted, falls back to latching ``so[36] >= 0.25`` while standing and reading
            ``so[56] > 0`` for evades (no ``temp_posture`` visibility).
        live_mask:
            Optional ``[N]`` bool/uint8 mask of active environments (inactive envs emit ``KEEP``).
        seat_mask:
            Optional ``[N, A]`` bool/uint8 mask enabling AutoPosture on a subset of seats
            (disabled seats emit ``KEEP`` and keep their state untouched).
        """
        so = (
            self_obs.to(device=self.device, dtype=torch.float32)
            if isinstance(self_obs, torch.Tensor)
            else torch.as_tensor(np.asarray(self_obs), dtype=torch.float32, device=self.device)
        )
        if so.ndim != 3 or so.shape[0] != self.n_envs:
            raise ValueError(f"self_obs must have shape ({self.n_envs}, A, D), got {tuple(so.shape)}")
        n_a = int(so.shape[1])
        if n_a > self.n_agents:
            raise ValueError(f"self_obs agent dim {n_a} exceeds n_agents={self.n_agents}")
        dim = int(so.shape[2])

        md = (
            move_dirs.to(device=self.device, dtype=torch.uint8)
            if isinstance(move_dirs, torch.Tensor)
            else torch.as_tensor(np.asarray(move_dirs), dtype=torch.uint8, device=self.device)
        )
        if md.ndim != 2 or md.shape[0] != self.n_envs or md.shape[1] < n_a:
            raise ValueError(
                f"move_dirs must have shape ({self.n_envs}, >= {n_a}), got {tuple(md.shape)}"
            )
        md = md[:, :n_a]

        if self.n_envs == 0 or n_a == 0:
            return torch.zeros((self.n_envs, n_a), dtype=torch.uint8, device=self.device)

        still_t = self.still_ticks[:, :n_a]
        move_t = self.moving_ticks[:, :n_a]
        post_t = self.posture[:, :n_a]

        alive = so[..., _OBS_ALIVE] > 0.5
        on_site = so[..., _OBS_IN_SITE].abs() > 0.5

        if state_flags is not None:
            sf = (
                state_flags.to(device=self.device, dtype=torch.uint8)
                if isinstance(state_flags, torch.Tensor)
                else torch.as_tensor(np.asarray(state_flags), dtype=torch.uint8, device=self.device)
            )
            if sf.ndim != 2 or sf.shape[0] != self.n_envs or sf.shape[1] < n_a:
                raise ValueError(
                    f"state_flags must have shape ({self.n_envs}, >= {n_a}), got {tuple(sf.shape)}"
                )
            sf = sf[:, :n_a]
            in_cover = (sf & AUTO_POSTURE_FLAG_IN_COVER) != 0
            temp_post = (sf & AUTO_POSTURE_FLAG_TEMP_POSTURE) != 0
            evading = (sf & AUTO_POSTURE_FLAG_EVADE) != 0
        else:
            evading = (
                (so[..., _OBS_EVADE_TICKS] > 0.0)
                if dim > _OBS_EVADE_TICKS
                else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
            )
            temp_post = torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
            so_cov = (
                (so[..., _OBS_CROUCH] >= 0.25)
                if dim > _OBS_CROUCH
                else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
            )
            latched = self._latched_in_cover[:, :n_a]
            stand_or_dead = (post_t == POSTURE_STAND) | (~alive)
            in_cover = torch.where(stand_or_dead, so_cov & alive, latched)

        skip = evading | (temp_post & (~on_site))
        if live_mask is not None:
            lm = (
                live_mask.to(device=self.device) != 0
                if isinstance(live_mask, torch.Tensor)
                else torch.as_tensor(np.asarray(live_mask) != 0, dtype=torch.bool, device=self.device)
            ).reshape(self.n_envs, 1)
            skip = skip | (~lm)
        if seat_mask is not None:
            sm = (
                seat_mask.to(device=self.device) != 0
                if isinstance(seat_mask, torch.Tensor)
                else torch.as_tensor(np.asarray(seat_mask) != 0, dtype=torch.bool, device=self.device)
            )
            if sm.ndim != 2 or sm.shape[0] != self.n_envs or sm.shape[1] < n_a:
                raise ValueError(
                    f"seat_mask must have shape ({self.n_envs}, >= {n_a}), got {tuple(sm.shape)}"
                )
            skip = skip | (~sm[:, :n_a])

        active = ~skip
        if state_flags is None:
            self._latched_in_cover[:, :n_a] = torch.where(active, in_cover, latched)
        upd = active & alive
        dead_act = active & (~alive)

        # Strip MOVE_EGO_FLAG (bit 7) before testing idle vs moving.
        is_still = (md & 0x7F) == 0
        next_still = torch.where(is_still, still_t + 1, torch.zeros_like(still_t))
        next_move = torch.where(is_still, torch.zeros_like(move_t), move_t + 1)

        # Active weapon check: under AMMO_CQB so[43] stays 1.0 for primary shotgun even when pistol/knife is out.
        primary_shotgun = (
            (so[..., _OBS_WEAPON_SHOTGUN] > 0.5)
            if dim > _OBS_WEAPON_SHOTGUN
            else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
        )
        is_pistol = (
            (so[..., _OBS_IS_PISTOL] > 0.5)
            if dim > _OBS_IS_PISTOL
            else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
        )
        is_knife = (
            (so[..., _OBS_IS_KNIFE] > 0.5)
            if dim > _OBS_IS_KNIFE
            else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
        )
        has_shotgun = primary_shotgun & (~is_pistol) & (~is_knife)

        is_breacher = so[..., _OBS_ROLE_BREACHER] > 0.5
        shield_hp_pos = (
            (so[..., _OBS_SHIELD_HP] > 0.0)
            if dim > _OBS_SHIELD_HP
            else torch.zeros((self.n_envs, n_a), dtype=torch.bool, device=self.device)
        )
        shielded = is_breacher & has_shotgun & shield_hp_pos

        suppression = (
            so[..., _OBS_SUPPRESSION]
            if dim > _OBS_SUPPRESSION
            else torch.zeros((self.n_envs, n_a), dtype=torch.float32, device=self.device)
        )
        pinned = suppression >= AUTO_POSTURE_PRONE_SUPPRESSION
        may_prone = (~has_shotgun) & (~in_cover) & (~on_site)
        want_prone = may_prone & (pinned | (next_still >= AUTO_POSTURE_PRONE_HOLD_TICKS))

        was_prone = post_t == POSTURE_PRONE
        prone_next = torch.where(
            next_move >= AUTO_POSTURE_PRONE_RELEASE_MOVE_TICKS,
            torch.full_like(post_t, POSTURE_STAND),
            torch.where(
                on_site,
                torch.full_like(post_t, POSTURE_CROUCH),
                torch.full_like(post_t, POSTURE_PRONE),
            ),
        )
        non_prone_next = torch.where(
            next_still < AUTO_POSTURE_CROUCH_HOLD_TICKS,
            torch.full_like(post_t, POSTURE_STAND),
            torch.where(
                want_prone,
                torch.full_like(post_t, POSTURE_PRONE),
                torch.full_like(post_t, POSTURE_CROUCH),
            ),
        )
        cand_post = torch.where(
            shielded,
            torch.full_like(post_t, POSTURE_STAND),
            torch.where(was_prone, prone_next, non_prone_next),
        )

        # Commit updated state only on active seats; dead active seats reset to STAND.
        zero_i32 = torch.zeros_like(still_t)
        stand_u8 = torch.full_like(post_t, POSTURE_STAND)
        self.still_ticks[:, :n_a] = torch.where(upd, next_still, torch.where(dead_act, zero_i32, still_t))
        self.moving_ticks[:, :n_a] = torch.where(upd, next_move, torch.where(dead_act, zero_i32, move_t))
        new_post = torch.where(upd, cand_post, torch.where(dead_act, stand_u8, post_t))
        self.posture[:, :n_a] = new_post

        # Emit TS_POSTURE_ACT_* (1=STAND, 2=CROUCH, 3=PRONE) on active alive seats, KEEP (0) on skip/dead.
        # Never diff-gate active ticks to KEEP so on-site Dive temp_posture always clears via STAND/CROUCH.
        keep_u8 = torch.full_like(new_post, POSTURE_ACT_KEEP)
        return torch.where(upd, new_post + 1, keep_u8)


_GpuBatchAutoPosture = GpuBatchAutoPosture

__all__ = ["GpuBatchAutoPosture", "_GpuBatchAutoPosture"]
