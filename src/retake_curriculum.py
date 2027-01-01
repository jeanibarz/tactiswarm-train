"""Phase 3 Slice 3B / RFC #128 C3b: Post-Plant Retake Bank & CTDE Utility Credit.

Training-only utilities (0 deployed Arena parameters, 0 runtime simulator changes):
1. ``PostPlantRetakeBank``: Rolling FIFO ring buffer that harvests live bit-exact
   ``TSEnv`` snapshots on exact ``0 -> 1|2`` armed-site transitions (classic
   ``DEFAULT_RULE_FLAGS`` / legacy ``rule_flags == 0`` by default, with live engine-red (displayed Blue-CT) defenders, non-terminal, non-retake
   source episodes) so PPO can sample post-plant retake starts on demand.
2. Throw-tick CTDE flashbang credit assignment: aligns pop-tick blind outcomes
   (``t_pop = t_throw + FLASH_FUSE_TICKS``) back to the thrower's exact throw tick
   ``t_throw`` within the same episode, adding a shaping delta into ``REW_UTILITY``.
3. Throw-tick CTDE HE grenade credit assignment (RFC explosive-grenades §5.2 item 4):
   aligns 22-tick detonation outcomes (``t_pop = t_throw + HE_FUSE_TICKS``) back to
   the Scout's exact throw tick ``t_throw`` in ``REW_UTILITY`` using sparse 1-tick
   ``TSEpisodeStats`` deltas and gated per-agent self-damage (zero gunfire or
   cross-team aliasing, zero door-breach farming).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

from sim.contract import (
    DEFAULT_RULE_FLAGS,
    EV_FLASH_ENEMY_BLIND,
    EV_FLASH_FRIENDLY_BLIND,
    EV_FLASH_SELF_BLIND,
    EV_FLASH_THROWN,
    EV_FRIENDLY_FIRE,
    EVD_HE,
    GS_DEFUSE_PROG,
    GS_FUSE_NORM,
    GS_SITE_A_ARMED,
    GS_SITE_B_ARMED,
    GS_TEAM0_ALIVE_FRAC,
    GS_TEAM1_ALIVE_FRAC,
    GS_TEAM_SIZE_NORM,
    MAX_AGENTS,
)

# Matches ``#define TS_FLASH_FUSE_TICKS 12u`` in ``sim/tactiswarm_core.c``.
FLASH_FUSE_TICKS: int = 12
# Matches ``#define TS_HE_FUSE_TICKS 22u`` in ``sim/tactiswarm_core.c``.
HE_FUSE_TICKS: int = 22
# Matches ``ROLE_BASE_HP[TS_ROLE_SCOUT] = 90.0f`` in ``sim/tactiswarm_core.c``.
SCOUT_BASE_HP: float = 90.0

# Named presets for ``compute_flash_credit_shaping``. ``"legacy"`` preserves exact
# historical defaults pinned by ``tests/test_slice3b.py``; ``"calibrated"`` lowers
# whiff cost and lifts ``eb_cap`` to 2 while keeping whiff, 1EB+1FB, and 1EB+1SB
# strictly negative; ``"disciplined"`` enables ``clean_eb_only=True`` so ANY
# friendly-blind or self-blind zeroes enemy-blind credit (closing the 2EB+1FB > 0
# loophole) and pairs strong ``fb_penalty=-1.20`` with clean 1-EB (+0.20) / 2-EB
# (+0.50) payoffs so the friendly-blind breakeven probability stays <= 13.3% (1-EB).
FLASH_CREDIT_PRESETS: dict[str, dict[str, float | int | bool]] = {
    "legacy": {
        "throw_cost": -0.18,
        "eb_bonus": 0.35,
        "eb_cap": 1,
        "fb_penalty": -0.45,
        "sb_penalty": -0.25,
        "clean_eb_only": False,
    },
    "calibrated": {
        "throw_cost": -0.08,
        "eb_bonus": 0.35,
        "eb_cap": 2,
        "fb_penalty": -0.35,
        "sb_penalty": -0.30,
        "clean_eb_only": False,
    },
    "disciplined": {
        "throw_cost": -0.10,
        "eb_bonus": 0.30,
        "eb_cap": 2,
        "fb_penalty": -1.20,
        "sb_penalty": -0.50,
        "clean_eb_only": True,
    },
    # Slice C3e: lifts clean 1-EB (+0.33) / 2-EB (+0.73) payoffs while preserving
    # clean_eb_only=True, throw_cost <= -0.06, and |fb_penalty| >= 3.0 * eb_bonus
    # so exploratory clean flashes survive holster cooldowns without friendly-blind spam.
    "tactical": {
        "throw_cost": -0.07,
        "eb_bonus": 0.40,
        "eb_cap": 2,
        "fb_penalty": -1.20,
        "sb_penalty": -0.45,
        "clean_eb_only": True,
    },
}

# Named presets for ``compute_he_credit_shaping``. ``"legacy"`` matches C3b defaults
# bit-exact; ``"disciplined"`` enables ``clean_he_only=True`` (zeroing enemy dmg/kill
# credit on any teammate FF or lethal self-kill) and raises the 0-kill breakeven
# from 10.0 HP to ~14.3 HP while amplifying high-impact >= 20 HP / finisher throws.
HE_CREDIT_PRESETS: dict[str, dict[str, float | int | bool]] = {
    "legacy": {
        "throw_cost": -0.06,
        "dmg_ref": 80.0,
        "dmg_bonus": 0.48,
        "dmg_cap": 0.72,
        "kill_bonus": 0.12,
        "kill_cap": 2,
        "self_dmg_penalty": -0.60,
        "self_dmg_cap": 0.75,
        "self_kill_penalty": -0.35,
        "ff_penalty": -0.45,
        "clean_he_only": False,
    },
    "disciplined": {
        "throw_cost": -0.10,
        "dmg_ref": 80.0,
        "dmg_bonus": 0.56,
        "dmg_cap": 0.84,
        "kill_bonus": 0.16,
        "kill_cap": 2,
        "self_dmg_penalty": -0.60,
        "self_dmg_cap": 0.75,
        "self_kill_penalty": -0.35,
        "ff_penalty": -0.45,
        "clean_he_only": True,
    },
    # Slice C3e: keeps clean_he_only=True, 0-kill breakeven 11.58 HP (>= 10 HP),
    # and strictly negative FF/self-kill payoffs while amplifying 20-40+ HP tactical hits.
    "tactical": {
        "throw_cost": -0.11,
        "dmg_ref": 80.0,
        "dmg_bonus": 0.76,
        "dmg_cap": 1.14,
        "kill_bonus": 0.24,
        "kill_cap": 2,
        "self_dmg_penalty": -0.60,
        "self_dmg_cap": 0.75,
        "self_kill_penalty": -0.40,
        "ff_penalty": -0.55,
        "clean_he_only": True,
    },
}

# Verified global_state indices from ``observe_env`` in ``sim/tactiswarm_core.c``:
#   global_state[7]  = (env->armed_site == 1u) ? 1.0f : 0.0f
#   global_state[8]  = (env->armed_site == 2u) ? 1.0f : 0.0f
#   global_state[9]  = env->defuse_prog
#   global_state[10] = fuse_norm (fuse_remaining / plant_fuse_ticks)
#   global_state[11] = (float)blue_alive * inv_ts (C-core team 0 = Red T-Attack, attackers)
#   global_state[12] = (float)red_alive * inv_ts  (C-core team 1 = Blue CT-Defend, defenders)


class PostPlantRetakeBank:
    """Rolling FIFO ring buffer of live post-plant ``TSEnv`` state snapshots.

    Supports optional Tier 2B winnable-state filtering (``min_red_alive``,
    ``max_red_deficit``), Site A/B stratified sampling (``stratify_sites``),
    and optional per-snapshot recurrent hidden-state preservation so restored
    retake agents do not wake up with zeroed memory.
    """

    def __init__(
        self,
        capacity: int = 2048,
        min_size: int = 32,
        *,
        min_red_alive: int = 1,
        max_red_deficit: int | None = None,
        stratify_sites: bool = False,
        cleared_sample_prob: float = 0.0,
        cleared_min_fuse_norm: float = 0.45,
        cleared_max_defuse_prog: float = 0.50,
    ) -> None:
        cap = int(capacity)
        ms = int(min_size)
        mra = int(min_red_alive)
        csp = float(cleared_sample_prob)
        cmf = float(cleared_min_fuse_norm)
        cmd = float(cleared_max_defuse_prog)
        if cap <= 0:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if bool(stratify_sites) and cap < 2:
            raise ValueError(f"capacity must be >= 2 when stratify_sites=True, got {capacity}")
        if ms < 0:
            raise ValueError(f"min_size must be >= 0, got {min_size}")
        if mra < 1:
            raise ValueError(f"min_red_alive must be >= 1, got {min_red_alive}")
        if max_red_deficit is not None and int(max_red_deficit) < 0:
            raise ValueError(f"max_red_deficit must be >= 0 or None, got {max_red_deficit}")
        if not np.isfinite(csp) or not (0.0 <= csp <= 1.0):
            raise ValueError(f"cleared_sample_prob must be in [0.0, 1.0], got {cleared_sample_prob}")
        if not np.isfinite(cmf) or not (0.0 <= cmf <= 1.0):
            raise ValueError(f"cleared_min_fuse_norm must be in [0.0, 1.0], got {cleared_min_fuse_norm}")
        if not np.isfinite(cmd) or not (0.0 < cmd <= 1.0):
            raise ValueError(f"cleared_max_defuse_prog must be in (0.0, 1.0], got {cleared_max_defuse_prog}")
        self._capacity: int = cap
        self._min_size: int = ms
        self._min_red_alive: int = mra
        self._max_red_deficit: int | None = None if max_red_deficit is None else int(max_red_deficit)
        self._stratify_sites: bool = bool(stratify_sites)
        self._cleared_sample_prob: float = csp
        self._cleared_min_fuse_norm: float = cmf
        self._cleared_max_defuse_prog: float = cmd
        self._buf: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head: int = 0
        # Site-stratified ring buffers (Site A = 1, Site B = 2) when stratify_sites=True.
        # Split capacity exactly so len(_buf_a) + len(_buf_b) <= capacity for all cap >= 2.
        self._cap_a: int = (cap + 1) // 2
        self._cap_b: int = cap - self._cap_a
        self._buf_a: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head_a: int = 0
        self._buf_b: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head_b: int = 0
        # Slice C3e optional cleared-site sub-bank (t_alive: >0 -> 0 while bomb armed with ample fuse).
        # Sampled ONLY on single-defender (non-dual) envs so dual self-play never trains dead T streams.
        # When stratify_sites=True, enforce >= 2 so both Site A and Site B rings get >= 1 slot even
        # for small capacities (e.g. cap=5 in unit tests).
        cap_cl = max(2, cap // 4) if self._stratify_sites else max(1, cap // 4)
        self._cap_cleared: int = cap_cl
        self._cap_cleared_a: int = (cap_cl + 1) // 2
        self._cap_cleared_b: int = cap_cl - self._cap_cleared_a
        self._buf_cleared: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head_cleared: int = 0
        self._buf_cleared_a: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head_cleared_a: int = 0
        self._buf_cleared_b: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]] = []
        self._head_cleared_b: int = 0
        self.total_harvested: int = 0
        self.total_cleared_harvested: int = 0
        self.total_rejected_unwinnable: int = 0
        self.total_restored: int = 0
        self.total_cleared_restored: int = 0

    @property
    def size(self) -> int:
        if self._stratify_sites:
            return len(self._buf_a) + len(self._buf_b)
        return len(self._buf)

    @property
    def size_a(self) -> int:
        return len(self._buf_a)

    @property
    def size_b(self) -> int:
        return len(self._buf_b)

    @property
    def size_cleared(self) -> int:
        if self._stratify_sites:
            return len(self._buf_cleared_a) + len(self._buf_cleared_b)
        return len(self._buf_cleared)

    @property
    def size_cleared_a(self) -> int:
        return len(self._buf_cleared_a)

    @property
    def size_cleared_b(self) -> int:
        return len(self._buf_cleared_b)

    @property
    def cleared_enabled(self) -> bool:
        return self._cleared_sample_prob > 0.0

    @property
    def cleared_min_fuse_norm(self) -> float:
        return self._cleared_min_fuse_norm

    @property
    def cleared_max_defuse_prog(self) -> float:
        return self._cleared_max_defuse_prog

    @property
    def can_sample(self) -> bool:
        n = self.size
        return n >= self._min_size and n > 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def min_size(self) -> int:
        return self._min_size

    @staticmethod
    def _push_ring(
        buf: list[tuple[np.ndarray, float, dict[str, np.ndarray] | None]],
        head: int,
        cap: int,
        item: tuple[np.ndarray, float, dict[str, np.ndarray] | None],
    ) -> int:
        if len(buf) < cap:
            buf.append(item)
            return head
        buf[head] = item
        return (head + 1) % cap

    def _push(
        self,
        state_bytes: np.ndarray,
        radio_range: float,
        *,
        armed_site: int = 1,
        hidden_state: dict[str, np.ndarray] | None = None,
    ) -> None:
        hs_copy = (
            {k: np.array(v, copy=True) for k, v in hidden_state.items()}
            if hidden_state is not None
            else None
        )
        item = (state_bytes, float(radio_range), hs_copy)
        if self._stratify_sites:
            if armed_site == 2:
                self._head_b = self._push_ring(self._buf_b, self._head_b, self._cap_b, item)
            else:
                self._head_a = self._push_ring(self._buf_a, self._head_a, self._cap_a, item)
        else:
            self._head = self._push_ring(self._buf, self._head, self._capacity, item)

    @staticmethod
    def find_eligible_envs(
        gs_prev: np.ndarray,
        gs_next: np.ndarray,
        dones_bool: np.ndarray,
        env_is_retake: np.ndarray,
    ) -> np.ndarray:
        """Return 1-D int64 indices of envs on a base-eligible ``0 -> 1|2`` armed transition."""
        gs_p = np.asarray(gs_prev)
        gs_n = np.asarray(gs_next)
        dones = np.asarray(dones_bool, dtype=bool)
        is_retake = np.asarray(env_is_retake, dtype=bool)
        prev_armed = (gs_p[:, GS_SITE_A_ARMED] > 0.5) | (gs_p[:, GS_SITE_B_ARMED] > 0.5)
        next_armed = (gs_n[:, GS_SITE_A_ARMED] > 0.5) | (gs_n[:, GS_SITE_B_ARMED] > 0.5)
        red_alive_any = gs_n[:, GS_TEAM1_ALIVE_FRAC] > 0.0
        base_eligible = (~prev_armed) & next_armed & (~dones) & (~is_retake) & red_alive_any
        return np.flatnonzero(base_eligible)

    @staticmethod
    def find_cleared_eligible_envs(
        gs_prev: np.ndarray,
        gs_next: np.ndarray,
        dones_bool: np.ndarray,
        env_is_retake: np.ndarray,
        *,
        min_fuse_norm: float = 0.45,
        max_defuse_prog: float = 0.50,
    ) -> np.ndarray:
        """Return 1-D int64 indices of envs where last T-attacker died post-plant with ample fuse."""
        gs_p = np.asarray(gs_prev)
        gs_n = np.asarray(gs_next)
        dones = np.asarray(dones_bool, dtype=bool)
        is_retake = np.asarray(env_is_retake, dtype=bool)
        prev_armed = (gs_p[:, GS_SITE_A_ARMED] > 0.5) | (gs_p[:, GS_SITE_B_ARMED] > 0.5)
        next_armed = (gs_n[:, GS_SITE_A_ARMED] > 0.5) | (gs_n[:, GS_SITE_B_ARMED] > 0.5)
        cleared_trans = (gs_p[:, GS_TEAM0_ALIVE_FRAC] > 0.0) & (gs_n[:, GS_TEAM0_ALIVE_FRAC] <= 0.0)
        red_alive_any = gs_n[:, GS_TEAM1_ALIVE_FRAC] > 0.0
        ample_fuse = gs_n[:, GS_FUSE_NORM] >= float(min_fuse_norm)
        low_defuse = gs_n[:, GS_DEFUSE_PROG] < float(max_defuse_prog)
        elig = prev_armed & next_armed & cleared_trans & red_alive_any & ample_fuse & low_defuse & (~dones) & (~is_retake)
        return np.flatnonzero(elig)

    def find_all_harvest_envs(
        self,
        gs_prev: np.ndarray,
        gs_next: np.ndarray,
        dones_bool: np.ndarray,
        env_is_retake: np.ndarray,
    ) -> np.ndarray:
        """Return sorted unique indices of all envs eligible for either plant or cleared harvest."""
        plant_idxs = self.find_eligible_envs(gs_prev, gs_next, dones_bool, env_is_retake)
        if not self.cleared_enabled:
            return plant_idxs
        cleared_idxs = self.find_cleared_eligible_envs(
            gs_prev,
            gs_next,
            dones_bool,
            env_is_retake,
            min_fuse_norm=self._cleared_min_fuse_norm,
            max_defuse_prog=self._cleared_max_defuse_prog,
        )
        if cleared_idxs.size == 0:
            return plant_idxs
        if plant_idxs.size == 0:
            return cleared_idxs
        return np.union1d(plant_idxs, cleared_idxs)

    def _push_cleared(
        self,
        state_bytes: np.ndarray,
        radio_range: float,
        *,
        armed_site: int = 1,
        hidden_state: dict[str, np.ndarray] | None = None,
    ) -> None:
        hs_copy = (
            {k: np.array(v, copy=True) for k, v in hidden_state.items()}
            if hidden_state is not None
            else None
        )
        item = (state_bytes, float(radio_range), hs_copy)
        if self._stratify_sites:
            if armed_site == 2:
                self._head_cleared_b = self._push_ring(
                    self._buf_cleared_b, self._head_cleared_b, self._cap_cleared_b, item
                )
            else:
                self._head_cleared_a = self._push_ring(
                    self._buf_cleared_a, self._head_cleared_a, self._cap_cleared_a, item
                )
        else:
            self._head_cleared = self._push_ring(self._buf_cleared, self._head_cleared, self._cap_cleared, item)

    def harvest(
        self,
        env: Any,
        gs_prev: np.ndarray,
        gs_next: np.ndarray,
        dones_bool: np.ndarray,
        env_is_retake: np.ndarray,
        *,
        allow_non_classic: bool = False,
        allowed_rule_flags_mask: int = 0,
        hidden_snapshots: dict[int, dict[str, np.ndarray]] | None = None,
    ) -> int:
        """Harvest live post-plant snapshots on exact ``0 -> 1|2`` armed transitions
        (and optional cleared-site transitions when ``cleared_sample_prob > 0``).

        Only non-terminal, non-retake environments with ``red_alive >= min_red_alive``
        and (when set) ``red_alive >= blue_alive - max_red_deficit`` are eligible.
        Unless ``allow_non_classic=True``, environments with rule flags outside
        ``allowed_rule_flags_mask | DEFAULT_RULE_FLAGS`` (default classic rules) are skipped to
        prevent OOD mutator contamination.
        """
        gs_p = np.asarray(gs_prev)
        gs_n = np.asarray(gs_next)
        dones = np.asarray(dones_bool, dtype=bool)
        is_retake = np.asarray(env_is_retake, dtype=bool)

        eligible_idxs = self.find_eligible_envs(gs_p, gs_n, dones, is_retake)
        cleared_idxs = (
            self.find_cleared_eligible_envs(
                gs_p,
                gs_n,
                dones,
                is_retake,
                min_fuse_norm=self._cleared_min_fuse_norm,
                max_defuse_prog=self._cleared_max_defuse_prog,
            )
            if self.cleared_enabled
            else np.empty((0,), dtype=np.int64)
        )
        if eligible_idxs.size == 0 and cleared_idxs.size == 0:
            return 0

        harvested = 0
        specs = env._specs
        use_winnable_filter = (self._min_red_alive > 1) or (self._max_red_deficit is not None)
        allowed_mask = int(allowed_rule_flags_mask) | int(DEFAULT_RULE_FLAGS)
        for e_np in eligible_idxs:
            e = int(e_np)
            spec = specs[e]
            if not allow_non_classic and (int(spec.rule_flags) & ~allowed_mask) != 0:
                continue
            if use_winnable_filter:
                ts_spec = int(getattr(spec, "team_size", 0) or 0)
                if ts_spec <= 0 and gs_n.shape[1] > GS_TEAM_SIZE_NORM:
                    ts_spec = max(1, int(round(float(gs_n[e, GS_TEAM_SIZE_NORM]) * 12.0)))
                if ts_spec <= 0:
                    ts_spec = 5
                # C-core team 1 (GS_TEAM1_ALIVE_FRAC, defuse defenders) vs team 0 (GS_TEAM0_ALIVE_FRAC, attackers).
                red_cnt = int(round(float(gs_n[e, GS_TEAM1_ALIVE_FRAC]) * ts_spec))
                blue_cnt = int(round(float(gs_n[e, GS_TEAM0_ALIVE_FRAC]) * ts_spec))
                if red_cnt < self._min_red_alive:
                    self.total_rejected_unwinnable += 1
                    continue
                if self._max_red_deficit is not None and red_cnt < (blue_cnt - self._max_red_deficit):
                    self.total_rejected_unwinnable += 1
                    continue
            state_bytes = np.array(env.get_env_state(e), dtype=np.uint8, copy=True)
            rr = float(spec.radio_range)
            site_id = 2 if bool(gs_n[e, GS_SITE_B_ARMED] > 0.5) else 1
            h_snap = hidden_snapshots.get(e) if hidden_snapshots is not None else None
            self._push(state_bytes, rr, armed_site=site_id, hidden_state=h_snap)
            self.total_harvested += 1
            harvested += 1
        for e_np in cleared_idxs:
            e = int(e_np)
            spec = specs[e]
            if not allow_non_classic and (int(spec.rule_flags) & ~allowed_mask) != 0:
                continue
            is_a = bool(gs_n[e, GS_SITE_A_ARMED] > 0.5)
            is_b = bool(gs_n[e, GS_SITE_B_ARMED] > 0.5)
            if not (is_a or is_b):
                continue
            # Intentionally skip winnable_filter here: blue_alive == 0 guarantees red_cnt >= blue_cnt,
            # and 1v0 cleared snapshots are the primary free-defuse conversion scenario.
            state_bytes = np.array(env.get_env_state(e), dtype=np.uint8, copy=True)
            rr = float(spec.radio_range)
            site_id = 2 if is_b else 1
            h_snap = hidden_snapshots.get(e) if hidden_snapshots is not None else None
            self._push_cleared(state_bytes, rr, armed_site=site_id, hidden_state=h_snap)
            self.total_cleared_harvested += 1
            harvested += 1
        return harvested

    def sample_with_state(
        self,
        rng: np.random.Generator,
        *,
        allow_cleared: bool = True,
    ) -> tuple[np.ndarray, float, dict[str, np.ndarray] | None]:
        """Sample ``(state_bytes, radio_range, optional_hidden_state)`` from the bank."""
        if (
            allow_cleared
            and self._cleared_sample_prob > 0.0
            and self.size_cleared > 0
            and float(rng.random()) < self._cleared_sample_prob
        ):
            if self._stratify_sites:
                nca, ncb = len(self._buf_cleared_a), len(self._buf_cleared_b)
                if nca > 0 and ncb > 0:
                    buf = self._buf_cleared_a if int(rng.integers(0, 2)) == 0 else self._buf_cleared_b
                else:
                    buf = self._buf_cleared_a if nca > 0 else self._buf_cleared_b
            else:
                buf = self._buf_cleared
            idx = int(rng.integers(0, len(buf)))
            self.total_cleared_restored += 1
            self.total_restored += 1
            return buf[idx]
        if self._stratify_sites:
            na, nb = len(self._buf_a), len(self._buf_b)
            if na == 0 and nb == 0:
                raise RuntimeError("PostPlantRetakeBank is empty; cannot sample.")
            if na > 0 and nb > 0:
                buf = self._buf_a if int(rng.integers(0, 2)) == 0 else self._buf_b
            else:
                buf = self._buf_a if na > 0 else self._buf_b
            idx = int(rng.integers(0, len(buf)))
            self.total_restored += 1
            return buf[idx]
        if len(self._buf) == 0:
            raise RuntimeError("PostPlantRetakeBank is empty; cannot sample.")
        idx = int(rng.integers(0, len(self._buf)))
        self.total_restored += 1
        return self._buf[idx]

    def sample(self, rng: np.random.Generator, *, allow_cleared: bool = True) -> tuple[np.ndarray, float]:
        """Sample a uniform ``(state_bytes, radio_range)`` snapshot from the bank."""
        sb, rr, _hs = self.sample_with_state(rng, allow_cleared=allow_cleared)
        return sb, rr

    def clear(self) -> None:
        """Remove all stored snapshots from the ring buffer."""
        self._buf.clear()
        self._head = 0
        self._buf_a.clear()
        self._head_a = 0
        self._buf_b.clear()
        self._head_b = 0
        self._buf_cleared.clear()
        self._head_cleared = 0
        self._buf_cleared_a.clear()
        self._head_cleared_a = 0
        self._buf_cleared_b.clear()
        self._head_cleared_b = 0


def accumulate_flash_events_step(
    ev_np: np.ndarray,
    ev_cnt: np.ndarray,
    t: int,
    n_envs: int,
    half_envs: int,
    team_size: int,
    symmetric_self_play: bool,
    out_thrown: np.ndarray,
    out_eb: np.ndarray,
    out_fb: np.ndarray,
    out_sb: np.ndarray,
    *,
    slot_to_stream: np.ndarray | None = None,
) -> None:
    """Accumulate per-tick flashbang events into ``(T, n_streams)`` learner buffers.

    Maps ``(env_idx, actor_agent_idx)`` to the learner stream index:
    - When ``slot_to_stream`` is provided (shape ``(n_envs, MAX_AGENTS)`` with ``-1``
      for non-learner slots): looks up ``stream = int(slot_to_stream[e, actor])`` directly
      (supports arbitrary single-team / dual-team partitioned layouts).
    - Legacy fallback (``slot_to_stream is None``):
      - ``symmetric_self_play=True``: ``0 <= actor < 2 * team_size`` ->
        ``stream = env_idx * (2 * team_size) + actor``.
      - ``symmetric_self_play=False``:
        - ``env_idx < half_envs`` (learner is Blue): ``0 <= actor < team_size`` ->
          ``stream = env_idx * team_size + actor``.
        - ``env_idx >= half_envs`` (learner is Red): ``team_size <= actor < 2 * team_size`` ->
          ``stream = env_idx * team_size + (actor - team_size)``.
    """
    cnt = ev_cnt[:n_envs]
    active_envs = np.flatnonzero(cnt > 0)
    if active_envs.size == 0:
        return

    max_ev_cols = int(ev_np.shape[1])
    two_ts = 2 * int(team_size)
    ts = int(team_size)
    sts_cols = int(slot_to_stream.shape[1]) if slot_to_stream is not None else 0
    row_thrown = out_thrown[t]
    row_eb = out_eb[t]
    row_fb = out_fb[t]
    row_sb = out_sb[t]

    for e_np in active_envs:
        e = int(e_np)
        c = min(int(cnt[e]), max_ev_cols)
        if c <= 0:
            continue
        evs = ev_np[e, :c]
        kinds = evs["kind"]
        # Flash events occupy kind IDs 0..3; skip immediately if none occurred in this env.
        if not np.any(kinds <= EV_FLASH_SELF_BLIND):
            continue
        actors = evs["actor"]
        for k_idx in range(c):
            kind = int(kinds[k_idx])
            if kind < EV_FLASH_THROWN or kind > EV_FLASH_SELF_BLIND:
                continue
            actor = int(actors[k_idx])
            if slot_to_stream is not None:
                if actor < 0 or actor >= sts_cols:
                    continue
                stream = int(slot_to_stream[e, actor])
                if stream < 0:
                    continue
            elif symmetric_self_play:
                if actor < 0 or actor >= two_ts:
                    continue
                stream = e * two_ts + actor
            else:
                if e < half_envs:
                    if actor < 0 or actor >= ts:
                        continue
                    stream = e * ts + actor
                else:
                    if actor < ts or actor >= two_ts:
                        continue
                    stream = e * ts + (actor - ts)

            if kind == EV_FLASH_THROWN:
                row_thrown[stream] += 1
            elif kind == EV_FLASH_ENEMY_BLIND:
                row_eb[stream] += 1
            elif kind == EV_FLASH_FRIENDLY_BLIND:
                row_fb[stream] += 1
            elif kind == EV_FLASH_SELF_BLIND:
                row_sb[stream] += 1


def compute_flash_credit_shaping(
    flash_thrown: np.ndarray,
    flash_eb: np.ndarray,
    flash_fb: np.ndarray,
    flash_sb: np.ndarray,
    done_cpu: np.ndarray,
    *,
    fuse_ticks: int = FLASH_FUSE_TICKS,
    scale: float = 1.0,
    throw_cost: float = -0.18,
    eb_bonus: float = 0.35,
    eb_cap: int = 1,
    fb_penalty: float = -0.45,
    sb_penalty: float = -0.25,
    clean_eb_only: bool = False,
) -> np.ndarray:
    """Compute throw-tick CTDE flashbang shaping delta ``(T, B)`` for ``REW_UTILITY``.

    Aligns pop outcomes at ``t_pop = t_throw + fuse_ticks`` back to ``t_throw`` iff
    no episode boundary occurred in ``done_cpu[t_throw:t_pop]``. Throws in the last
    ``fuse_ticks`` ticks (``t_throw >= T - fuse_ticks``) receive ``0.0`` to keep the
    rollout chunk tail unbiased. When ``clean_eb_only=True``, enemy-blind credit is
    awarded only when ``fb == 0`` and ``sb == 0`` on the pop tick.
    """
    if fuse_ticks <= 0:
        raise ValueError(f"fuse_ticks must be >= 1, got {fuse_ticks}")

    th = np.asarray(flash_thrown)
    eb_arr = np.asarray(flash_eb)
    fb_arr = np.asarray(flash_fb)
    sb_arr = np.asarray(flash_sb)
    done_b = np.asarray(done_cpu, dtype=bool)

    if th.ndim != 2:
        raise ValueError(f"Expected 2D (T, B) arrays, got shape {th.shape}")
    if not (th.shape == eb_arr.shape == fb_arr.shape == sb_arr.shape == done_b.shape):
        raise ValueError(
            "All input arrays must share identical (T, B) shape; got "
            f"thrown={th.shape}, eb={eb_arr.shape}, fb={fb_arr.shape}, "
            f"sb={sb_arr.shape}, done={done_b.shape}"
        )

    t_len, bsz = th.shape
    out = np.zeros((t_len, bsz), dtype=np.float32)
    valid_t = t_len - fuse_ticks
    if valid_t <= 0 or bsz == 0 or scale == 0.0:
        return out

    throw_ticks = np.flatnonzero(np.any(th[:valid_t] > 0, axis=1))
    if throw_ticks.size == 0:
        return out

    sc = float(scale)
    tc = float(throw_cost)
    eb_w = float(eb_bonus)
    cap_f = float(eb_cap)
    fb_w = float(fb_penalty)
    sb_w = float(sb_penalty)
    clean_only = bool(clean_eb_only)

    for t_np in throw_ticks:
        t_throw = int(t_np)
        t_pop = t_throw + fuse_ticks
        same_ep = ~np.any(done_b[t_throw:t_pop], axis=0)
        mask = (th[t_throw] > 0) & same_ep
        if not np.any(mask):
            continue
        n_th = th[t_throw, mask].astype(np.float32)
        eb = np.minimum(np.maximum(0.0, eb_arr[t_pop, mask].astype(np.float32)), cap_f * n_th)
        fb = np.maximum(0.0, fb_arr[t_pop, mask].astype(np.float32))
        sb = np.maximum(0.0, sb_arr[t_pop, mask].astype(np.float32))
        if clean_only:
            eb = np.where((fb <= 0.0) & (sb <= 0.0), eb, np.float32(0.0))
        delta = sc * (tc * n_th + eb_w * eb + fb_w * fb + sb_w * sb)
        out[t_throw, mask] = delta.astype(np.float32)

    return out


def accumulate_he_ff_events_step(
    ev_np: np.ndarray,
    ev_cnt: np.ndarray,
    t: int,
    n_envs: int,
    slot_to_stream: np.ndarray,
    out_ff_hits: np.ndarray,
    out_self_kills: np.ndarray,
) -> None:
    """Accumulate per-tick HE friendly-fire & lethal self-kill events into ``(T, n_streams)``.

    Reads ``TS_EV_FRIENDLY_FIRE`` entries with ``detail == TS_EVD_HE``:
    - ``actor == target`` -> lethal HE self-kill (``out_self_kills[t, stream] += 1``)
    - ``actor != target`` -> teammate HE FF hit (``out_ff_hits[t, stream] += 1``)
    Zero cross-team aliasing because ``actor`` is the exact throwing agent index.
    """
    cnt = ev_cnt[:n_envs]
    active_envs = np.flatnonzero(cnt > 0)
    if active_envs.size == 0:
        return

    max_ev_cols = int(ev_np.shape[1])
    sts_cols = int(slot_to_stream.shape[1])
    row_ff = out_ff_hits[t]
    row_sk = out_self_kills[t]

    for e_np in active_envs:
        e = int(e_np)
        c = min(int(cnt[e]), max_ev_cols)
        if c <= 0:
            continue
        evs = ev_np[e, :c]
        kinds = evs["kind"]
        if not np.any(kinds == EV_FRIENDLY_FIRE):
            continue
        details = evs["detail"]
        actors = evs["actor"]
        targets = evs["target"]
        for k_idx in range(c):
            if int(kinds[k_idx]) != EV_FRIENDLY_FIRE or int(details[k_idx]) != EVD_HE:
                continue
            actor = int(actors[k_idx])
            if actor < 0 or actor >= sts_cols:
                continue
            stream = int(slot_to_stream[e, actor])
            if stream < 0:
                continue
            target = int(targets[k_idx])
            if actor == target:
                row_sk[stream] += 1
            else:
                row_ff[stream] += 1


def compute_he_credit_shaping(
    he_thrown: np.ndarray,
    he_enemy_dmg: np.ndarray,
    he_self_dmg: np.ndarray,
    done_cpu: np.ndarray,
    *,
    he_kills: np.ndarray | None = None,
    he_ff_hits: np.ndarray | None = None,
    he_self_kills: np.ndarray | None = None,
    fuse_ticks: int = HE_FUSE_TICKS,
    scale: float = 1.0,
    throw_cost: float = -0.06,
    dmg_ref: float = 80.0,
    dmg_bonus: float = 0.48,
    dmg_cap: float = 0.72,
    kill_bonus: float = 0.12,
    kill_cap: int = 2,
    self_dmg_penalty: float = -0.60,
    self_dmg_cap: float = 0.75,
    self_kill_penalty: float = -0.35,
    ff_penalty: float = -0.45,
    clean_he_only: bool = False,
) -> np.ndarray:
    """Compute throw-tick CTDE HE grenade shaping delta ``(T, B)`` for ``REW_UTILITY``.

    Aligns detonation outcomes at ``t_pop = t_throw + fuse_ticks`` back to ``t_throw``
    iff no episode boundary occurred in ``done_cpu[t_throw:t_pop]`` (preserving
    detonations that end the round on ``t_pop``). Throws in the last ``fuse_ticks``
    ticks (``t_throw >= T - fuse_ticks``) receive ``0.0`` to keep the chunk tail
    unbiased. Door breaches are intentionally excluded (zero spawn-door farming).
    When ``clean_he_only=True``, enemy damage and kill bonuses are zeroed on any
    throw that causes teammate friendly-fire (``he_ff_hits > 0``) or a lethal
    self-kill (``he_self_kills > 0``).
    """
    if fuse_ticks <= 0:
        raise ValueError(f"fuse_ticks must be >= 1, got {fuse_ticks}")
    if dmg_ref <= 0.0:
        raise ValueError(f"dmg_ref must be > 0, got {dmg_ref}")

    th = np.asarray(he_thrown)
    ed_arr = np.asarray(he_enemy_dmg)
    sd_arr = np.asarray(he_self_dmg)
    done_b = np.asarray(done_cpu, dtype=bool)

    if th.ndim != 2:
        raise ValueError(f"Expected 2D (T, B) arrays, got shape {th.shape}")
    if not (th.shape == ed_arr.shape == sd_arr.shape == done_b.shape):
        raise ValueError(
            "All input arrays must share identical (T, B) shape; got "
            f"thrown={th.shape}, enemy_dmg={ed_arr.shape}, self_dmg={sd_arr.shape}, done={done_b.shape}"
        )

    kills_arr = np.asarray(he_kills) if he_kills is not None else None
    ff_arr = np.asarray(he_ff_hits) if he_ff_hits is not None else None
    sk_arr = np.asarray(he_self_kills) if he_self_kills is not None else None
    for name, opt in (("he_kills", kills_arr), ("he_ff_hits", ff_arr), ("he_self_kills", sk_arr)):
        if opt is not None and opt.shape != th.shape:
            raise ValueError(f"{name} shape {opt.shape} does not match thrown shape {th.shape}")

    t_len, bsz = th.shape
    out = np.zeros((t_len, bsz), dtype=np.float32)
    valid_t = t_len - fuse_ticks
    if valid_t <= 0 or bsz == 0 or scale == 0.0:
        return out

    throw_ticks = np.flatnonzero(np.any(th[:valid_t] > 0, axis=1))
    if throw_ticks.size == 0:
        return out

    sc = float(scale)
    tc = float(throw_cost)
    inv_ref = 1.0 / float(dmg_ref)
    db_w = float(dmg_bonus)
    dc_f = float(dmg_cap)
    kb_w = float(kill_bonus)
    kc_f = float(kill_cap)
    sd_w = float(self_dmg_penalty)
    sdc_f = float(self_dmg_cap)
    sk_w = float(self_kill_penalty)
    ff_w = float(ff_penalty)
    clean_only = bool(clean_he_only)

    for t_np in throw_ticks:
        t_throw = int(t_np)
        t_pop = t_throw + fuse_ticks
        same_ep = ~np.any(done_b[t_throw:t_pop], axis=0)
        mask = (th[t_throw] > 0) & same_ep
        if not np.any(mask):
            continue
        n_th = th[t_throw, mask].astype(np.float32)
        ed = np.maximum(0.0, ed_arr[t_pop, mask].astype(np.float32))
        sd = np.maximum(0.0, sd_arr[t_pop, mask].astype(np.float32))
        ff_v = (
            np.maximum(0.0, ff_arr[t_pop, mask].astype(np.float32))
            if ff_arr is not None
            else None
        )
        sk_v = (
            np.maximum(0.0, sk_arr[t_pop, mask].astype(np.float32))
            if sk_arr is not None
            else None
        )
        dmg_term = np.minimum(db_w * (ed * inv_ref), dc_f * n_th)
        kill_term = (
            kb_w * np.minimum(np.maximum(0.0, kills_arr[t_pop, mask].astype(np.float32)), kc_f * n_th)
            if kills_arr is not None
            else None
        )
        if clean_only:
            clean_he = np.ones_like(n_th, dtype=bool)
            if ff_v is not None:
                clean_he &= ff_v <= 0.0
            if sk_v is not None:
                clean_he &= sk_v <= 0.0
            dmg_term = np.where(clean_he, dmg_term, np.float32(0.0))
            if kill_term is not None:
                kill_term = np.where(clean_he, kill_term, np.float32(0.0))
        self_term = np.maximum(sd_w * (sd * inv_ref), -sdc_f * n_th)
        delta = tc * n_th + dmg_term + self_term
        if kill_term is not None:
            delta = delta + kill_term
        if ff_v is not None:
            delta = delta + ff_w * ff_v
        if sk_v is not None:
            delta = delta + sk_w * sk_v
        out[t_throw, mask] = (sc * delta).astype(np.float32)

    return out


class SparseHeCreditTracker:
    """Rollout-scoped sparse tracker for CTDE HE grenade throw-tick credit assignment.

    Only queries ``TSEpisodeStats`` on the sparse subset of environments with an HE
    detonation due at tick ``t`` (``t_pop``) or ``t + 1`` (pre-pop baseline ``t_base``).
    Computes exact 1-tick deltas (safe under retake-bank mid-round restores and multi-Scout
    6v6+ squads) and gates per-agent self-damage with ``min(agent_hp_armor_drop,
    delta_env_he_self_dmg)`` to prevent both gunfire false-positives and cross-team
    scalar aliasing. When two or more due pops in the same env-tick both show positive
    HP/armor drops, the scalar env-wide ``he_self_dmg`` delta cannot identify which drop
    was HE vs gunfire, so self-damage attribution is skipped for that env-tick (exact
    per-agent attribution would require a per-actor C99 event).
    """

    def __init__(
        self,
        t_len: int,
        n_streams: int,
        *,
        fuse_ticks: int = HE_FUSE_TICKS,
    ) -> None:
        if t_len <= 0:
            raise ValueError(f"t_len must be >= 1, got {t_len}")
        if n_streams < 0:
            raise ValueError(f"n_streams must be >= 0, got {n_streams}")
        if fuse_ticks <= 0:
            raise ValueError(f"fuse_ticks must be >= 1, got {fuse_ticks}")
        self.t_len: int = int(t_len)
        self.n_streams: int = int(n_streams)
        self.fuse_ticks: int = int(fuse_ticks)
        self.buf_thrown: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.uint8)
        self.buf_enemy_dmg: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.float32)
        self.buf_self_dmg: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.float32)
        self.buf_kills: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.float32)
        self.buf_ff_hits: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.uint8)
        self.buf_self_kills: np.ndarray = np.zeros((self.t_len, self.n_streams), dtype=np.uint8)
        # t_pop -> list of (t_throw, stream, env_idx, team)
        self._pending_by_pop: dict[int, list[tuple[int, int, int, int]]] = {}
        # (env_idx, team) -> (enemy_dmg, kills) baseline captured at t_pop - 1
        self._pre_team_stats: dict[tuple[int, int], tuple[float, float]] = {}
        # env_idx -> env-wide he_self_dmg baseline captured at t_pop - 1
        self._pre_self_dmg: dict[int, float] = {}

    def reset(self) -> None:
        self.buf_thrown.fill(0)
        self.buf_enemy_dmg.fill(0.0)
        self.buf_self_dmg.fill(0.0)
        self.buf_kills.fill(0.0)
        self.buf_ff_hits.fill(0)
        self.buf_self_kills.fill(0)
        self._pending_by_pop.clear()
        self._pre_team_stats.clear()
        self._pre_self_dmg.clear()

    def record_throws(
        self,
        t: int,
        throw_streams: np.ndarray | list[int],
        stream_to_env: np.ndarray,
        stream_team_ids: np.ndarray,
    ) -> None:
        """Record confirmed learner HE throws at tick ``t``.

        Skips chunk-tail throws with ``t + fuse_ticks >= t_len`` so the tail stays
        unbiased at ``0.0`` without querying useless baselines.
        """
        t_pop = int(t) + self.fuse_ticks
        if t_pop >= self.t_len:
            return
        if len(throw_streams) == 0:
            return
        bucket = self._pending_by_pop.setdefault(t_pop, [])
        t_i = int(t)
        for s_raw in throw_streams:
            s = int(s_raw)
            e = int(stream_to_env[s])
            team = int(stream_team_ids[s])
            bucket.append((t_i, s, e, team))

    def active_pop_entries(self, t: int) -> list[tuple[int, int, int, int]]:
        """Return ``(t_throw, stream, env_idx, team)`` entries scheduled to detonate at ``t``."""
        return list(self._pending_by_pop.get(int(t), ()))

    def needed_stats_envs(self, t: int, dones_bool: np.ndarray) -> set[int]:
        """Return sparse set of env indices needing ``get_stats`` at post-step tick ``t``."""
        t_i = int(t)
        out: set[int] = set()
        for rec in self._pending_by_pop.get(t_i, ()):
            out.add(rec[2])
        for rec in self._pending_by_pop.get(t_i + 1, ()):
            if not bool(dones_bool[rec[2]]):
                out.add(rec[2])
        return out

    def on_step(
        self,
        t: int,
        stats_by_env: dict[int, Any],
        dones_bool: np.ndarray,
        *,
        pre_hp_armor: np.ndarray | None = None,
        post_hp_armor: np.ndarray | None = None,
        hp_mult: np.ndarray | None = None,
    ) -> None:
        """Process HE detonations due at ``t``, snapshot baselines for ``t + 1``, and evict done envs.

        Must be called AFTER ``env.step(..., auto_reset=False)`` and BEFORE ``env.reset``.
        ``pre_hp_armor`` / ``post_hp_armor`` (shape ``(K, 2)``, columns ``[so[6], so[38]]``)
        and ``hp_mult`` (shape ``(K,)``) align 1:1 with ``active_pop_entries(t)``.
        """
        t_i = int(t)
        due_pop = self._pending_by_pop.pop(t_i, [])
        if due_pop:
            # Group by (env_idx, team) so multi-Scout same-tick pops divide team deltas cleanly.
            team_groups: dict[tuple[int, int], list[int]] = {}
            for k_idx, rec in enumerate(due_pop):
                team_groups.setdefault((rec[2], rec[3]), []).append(k_idx)

            env_delta_self: dict[int, float] = {}
            for e_i in {rec[2] for rec in due_pop}:
                st = stats_by_env.get(e_i)
                pre_sd = self._pre_self_dmg.pop(e_i, 0.0)
                if st is not None:
                    env_delta_self[e_i] = max(0.0, float(getattr(st, "he_self_dmg", 0.0)) - pre_sd)
                else:
                    env_delta_self[e_i] = 0.0

            agent_drops: dict[int, float] = {}
            drops_per_env: dict[int, int] = {}
            if pre_hp_armor is not None and post_hp_armor is not None:
                for k_idx, rec in enumerate(due_pop):
                    hm = float(hp_mult[k_idx]) if hp_mult is not None else 1.0
                    max_hp = max(1.0, SCOUT_BASE_HP * max(0.1, hm))
                    hp_drop = max(0.0, float(pre_hp_armor[k_idx, 0]) - float(post_hp_armor[k_idx, 0])) * max_hp
                    ar_drop = max(0.0, float(pre_hp_armor[k_idx, 1]) - float(post_hp_armor[k_idx, 1])) * 60.0
                    drop = hp_drop + ar_drop
                    agent_drops[k_idx] = drop
                    if drop > 1e-6:
                        e_i = rec[2]
                        drops_per_env[e_i] = drops_per_env.get(e_i, 0) + 1
            ambiguous_self_envs = {e_i for e_i, cnt in drops_per_env.items() if cnt > 1}

            for (e_i, team), idxs in team_groups.items():
                st = stats_by_env.get(e_i)
                pre_dmg, pre_kills = self._pre_team_stats.pop((e_i, team), (0.0, 0.0))
                if st is not None:
                    post_dmg = float(st.he_enemy_dmg_blue if team == 0 else st.he_enemy_dmg_red)
                    post_kills = float(st.he_kills_blue if team == 0 else st.he_kills_red)
                    delta_dmg = max(0.0, post_dmg - pre_dmg)
                    delta_kills = max(0.0, post_kills - pre_kills)
                else:
                    delta_dmg = 0.0
                    delta_kills = 0.0
                inv_n = 1.0 / float(len(idxs))
                share_dmg = delta_dmg * inv_n
                share_kills = delta_kills * inv_n

                for k_idx in idxs:
                    t_throw, stream, _, _ = due_pop[k_idx]
                    self.buf_thrown[t_throw, stream] = np.uint8(min(255, int(self.buf_thrown[t_throw, stream]) + 1))
                    self.buf_enemy_dmg[t_i, stream] += np.float32(share_dmg)
                    self.buf_kills[t_i, stream] += np.float32(share_kills)
                    if pre_hp_armor is not None and post_hp_armor is not None and e_i not in ambiguous_self_envs:
                        gated_sd = min(agent_drops[k_idx], env_delta_self[e_i])
                        self.buf_self_dmg[t_i, stream] += np.float32(gated_sd)

        # Snapshot pre-pop baselines for throws detonating at t + 1 (skipping done envs).
        due_pre = self._pending_by_pop.get(t_i + 1, [])
        if due_pre:
            for _, _, e_i, team in due_pre:
                if bool(dones_bool[e_i]):
                    continue
                st = stats_by_env.get(e_i)
                if st is None:
                    continue
                cur_dmg = float(st.he_enemy_dmg_blue if team == 0 else st.he_enemy_dmg_red)
                cur_kills = float(st.he_kills_blue if team == 0 else st.he_kills_red)
                self._pre_team_stats[(e_i, team)] = (cur_dmg, cur_kills)
                self._pre_self_dmg[e_i] = float(getattr(st, "he_self_dmg", 0.0))

        # Evict any still-in-flight throws (t_pop > t) belonging to environments that ended on tick t.
        if np.any(dones_bool):
            done_set = {int(e) for e in np.flatnonzero(dones_bool)}
            if self._pending_by_pop:
                empty_keys: list[int] = []
                for pop_tick, recs in self._pending_by_pop.items():
                    kept = [r for r in recs if r[2] not in done_set]
                    if kept:
                        self._pending_by_pop[pop_tick] = kept
                    else:
                        empty_keys.append(pop_tick)
                for k in empty_keys:
                    del self._pending_by_pop[k]
            for e_i in done_set:
                self._pre_self_dmg.pop(e_i, None)
                self._pre_team_stats.pop((e_i, 0), None)
                self._pre_team_stats.pop((e_i, 1), None)

    def compute_shaping(
        self,
        done_cpu: np.ndarray,
        *,
        scale: float = 1.0,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute final ``(T, B)`` float32 throw-tick HE credit shaping tensor."""
        return compute_he_credit_shaping(
            self.buf_thrown,
            self.buf_enemy_dmg,
            self.buf_self_dmg,
            done_cpu,
            he_kills=self.buf_kills,
            he_ff_hits=self.buf_ff_hits,
            he_self_kills=self.buf_self_kills,
            fuse_ticks=self.fuse_ticks,
            scale=scale,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Slice C3e: Individual Monotonic Defuse-Channeling Credit (Zero-Exploit)
# ---------------------------------------------------------------------------

# Matches ``#define TS_CHANNEL_MAX_SPEED 2.0f`` in ``sim/tactiswarm_core.c``.
# Not mirrored: the sim's posture gate (#269, no channeling while prone, dropping prone or getting
# up). Training policies cannot request a posture (only a Dive under the opt-in
# TS_RULE_DYNAMIC_MOVEMENT ends prone), and the ``raw_site_prog_rew > 0`` term still requires
# that some teammate really advanced the defuse.
DEFUSE_CHANNEL_MAX_SPEED: float = 2.0


def compute_defuse_credit_shaping_np(
    so_seq: np.ndarray,
    stance_seq: np.ndarray,
    raw_site_prog_rew: np.ndarray,
    done_seq: np.ndarray,
    max_defuse_prog: np.ndarray,
    *,
    retake_mask: np.ndarray | None = None,
    scale: float = 0.0,
    channel_max_speed: float = DEFUSE_CHANNEL_MAX_SPEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential NumPy reference for monotonic individual CT defuse-channeling credit.

    Credits ONLY alive, in-armed-site, calm-channeling Blue (CT-Defend, engine team 1)
    operators on strictly monotonic high-watermark advances of ``defuse_prog``.

    Zero-exploit properties:
    - Monotonic high-watermark ``max_defuse_prog`` resets on ``done | ~armed_next`` and
      initializes to ``def_prev`` on fresh arming or restored retake snapshots (so neither
      decay/re-tap oscillation nor pre-progressed restored snapshots can be farmed).
    - Uses ``def_next = clamp(def_prev + raw_site_prog_rew, 0, 1)`` so the terminal
      ``defuse_prog -> 1.0`` completion tick is credited accurately even when ``so_seq[t+1]``
      already reflects post-reset observations.
    - When ``retake_mask`` is supplied (e.g. ``retake_only=True``), credit is gated strictly
      to retake episodes, guaranteeing zero intentional-plant incentive on full rounds.
    """
    so = np.asarray(so_seq, dtype=np.float32)
    st = np.asarray(stance_seq)
    rsp = np.asarray(raw_site_prog_rew, dtype=np.float32)
    done_b = np.asarray(done_seq, dtype=bool)
    wm = np.asarray(max_defuse_prog, dtype=np.float32).copy()

    t_len, bsz = done_b.shape
    bonus = np.zeros((t_len, bsz), dtype=np.float32)
    if t_len == 0 or bsz == 0:
        return bonus, wm

    sc = float(scale)
    rm_b = np.asarray(retake_mask, dtype=bool) if retake_mask is not None else None
    max_spd_eps = float(channel_max_speed) + 1e-4

    for t in range(t_len):
        so_p = so[t]
        so_n = so[t + 1]
        is_ct = so_p[:, 9] > 0.5
        alive_p = so_p[:, 8] > 0.5
        alive_n = done_b[t] | (so_n[:, 8] > 0.5)
        armed_p = (so_p[:, 23] > 0.5) | (so_p[:, 24] > 0.5)
        armed_n = (so_n[:, 23] > 0.5) | (so_n[:, 24] > 0.5)
        def_p = np.clip(so_p[:, 25], 0.0, 1.0)

        # Initialize watermark to current defuse_prog on chunk start or post-reset/retake restore
        # so pre-progressed restored snapshots never re-credit already-completed progress.
        reset_before = np.ones((bsz,), dtype=bool) if t == 0 else (done_b[t - 1] | (~((so[t - 1, :, 23] > 0.5) | (so[t - 1, :, 24] > 0.5))))
        if t == 0:
            wm_pre = np.where(armed_p, np.maximum(wm, def_p), np.float32(0.0))
        else:
            wm_pre = np.where(armed_p, np.where(reset_before, def_p, wm), np.float32(0.0))

        dd_raw = np.where(is_ct & armed_p, rsp[t], np.float32(0.0))
        def_n = np.clip(def_p + dd_raw, 0.0, 1.0)
        mono_dd = np.maximum(np.float32(0.0), def_n - wm_pre)

        if sc != 0.0:
            in_armed_site = (
                ((so_p[:, 23] > 0.5) & (so_p[:, 30] > 0.5))
                | ((so_p[:, 24] > 0.5) & (so_p[:, 30] < -0.5))
            )
            st_t = st[t]
            calm_act = (st_t != 1) & (st_t != 2) & (st_t != 5) & (st_t != 6)
            not_vault = so_p[:, 37] < 0.5
            vx = np.where(~done_b[t], so_n[:, 2], so_p[:, 2]) * 10.0
            vy = np.where(~done_b[t], so_n[:, 3], so_p[:, 3]) * 10.0
            calm_spd = np.hypot(vx, vy) <= max_spd_eps
            is_defuser = (
                is_ct
                & alive_p
                & alive_n
                & armed_p
                & in_armed_site
                & calm_act
                & not_vault
                & calm_spd
                & (rsp[t] > 0.0)
            )
            if rm_b is not None:
                is_defuser = is_defuser & rm_b[t]
            bonus[t] = np.where(is_defuser, np.float32(sc) * mono_dd, np.float32(0.0))

        wm = np.where(done_b[t] | (~armed_n), np.float32(0.0), np.maximum(wm_pre, def_n))

    return bonus, wm


def compute_defuse_credit_shaping_gpu(
    so_seq: Any,
    stance_seq: Any,
    raw_site_prog_rew: Any,
    done_seq: Any,
    max_defuse_prog: Any,
    *,
    retake_mask: Any | None = None,
    scale: float = 0.0,
    channel_max_speed: float = DEFUSE_CHANNEL_MAX_SPEED,
) -> tuple[Any, Any]:
    """Vectorized ``O(log T)`` Torch GPU/CPU rollout defuse credit matching NumPy to ``< 1e-6``."""
    import torch

    t_len = int(done_seq.shape[0])
    bsz = int(done_seq.shape[1])
    device = so_seq.device
    init_wm = max_defuse_prog.to(dtype=torch.float32, device=device)
    if t_len == 0 or bsz == 0:
        return torch.zeros((t_len, bsz), dtype=torch.float32, device=device), init_wm.clone()

    so_prev = so_seq[:t_len]
    so_next = so_seq[1 : t_len + 1]
    done_b = done_seq.bool()
    is_ct = so_prev[..., 9] > 0.5
    alive_p = so_prev[..., 8] > 0.5
    alive_n = done_b | (so_next[..., 8] > 0.5)
    armed_p = (so_prev[..., 23] > 0.5) | (so_prev[..., 24] > 0.5)
    armed_n = (so_next[..., 23] > 0.5) | (so_next[..., 24] > 0.5)
    def_p = so_prev[..., 25].clamp(0.0, 1.0)
    rsp = raw_site_prog_rew.to(dtype=torch.float32, device=device)
    zero_tb = torch.zeros((t_len, bsz), dtype=torch.float32, device=device)
    dd_raw = torch.where(is_ct & armed_p, rsp, zero_tb)
    def_n = (def_p + dd_raw).clamp(0.0, 1.0)

    # Parallel Hillis-Steele prefix max-scan for monotonic defuse watermark.
    # For each tick t:
    #   reset_after[t] = done[t] | (~armed_next[t]) -> wm_out[t] = 0.0
    #   reset_before[t] = True if t==0 else (done[t-1] | ~armed_p[t-1])
    #   At t==0: wm_pre[0] = armed_p[0] ? max(init_wm, def_p[0]) : 0.0
    #   At t>0:  wm_pre[t] = armed_p[t] ? (reset_before[t] ? def_p[t] : wm_out[t-1]) : 0.0
    #   wm_out[t] = reset_after[t] ? 0.0 : max(wm_pre[t], def_n[t])
    reset_after = done_b | (~armed_n)
    if t_len > 1:
        reset_before = torch.cat(
            [torch.ones((1, bsz), dtype=torch.bool, device=device), done_b[:-1] | (~armed_p[:-1])],
            dim=0,
        )
    else:
        reset_before = torch.ones((1, bsz), dtype=torch.bool, device=device)

    # Operator at step t: wm_out[t] = (p_op[t] ? max(wm_in[t], c_op[t]) : c_op[t])
    # where wm_in[0] = init_wm and wm_in[t] = wm_out[t-1] for t > 0.
    is_t0 = torch.zeros((t_len, bsz), dtype=torch.bool, device=device)
    is_t0[0] = True
    seed_val = torch.where(armed_p & (is_t0 | reset_before), torch.maximum(def_p, def_n), def_n)
    p_op = (~reset_after) & armed_p & (is_t0 | (~reset_before))
    c_op = torch.where(reset_after, zero_tb, seed_val)

    p_scan = p_op
    c_scan = c_op
    stride = 1
    while stride < t_len:
        p_prev = p_scan[:-stride]
        c_prev = c_scan[:-stride]
        p_cur = p_scan[stride:]
        c_cur = c_scan[stride:]
        p_next = p_prev & p_cur
        c_next = torch.where(p_cur, torch.maximum(c_prev, c_cur), c_cur)
        p_scan = torch.cat([p_scan[:stride], p_next], dim=0)
        c_scan = torch.cat([c_scan[:stride], c_next], dim=0)
        stride <<= 1

    wm_out = torch.where(p_scan, torch.maximum(init_wm.unsqueeze(0), c_scan), c_scan)
    if t_len > 1:
        wm_in = torch.cat([init_wm.unsqueeze(0), wm_out[:-1]], dim=0)
    else:
        wm_in = init_wm.unsqueeze(0)

    wm_pre_t0 = torch.where(armed_p[0], torch.maximum(init_wm, def_p[0]), torch.zeros_like(init_wm))
    if t_len > 1:
        wm_pre_rest = torch.where(
            armed_p[1:],
            torch.where(reset_before[1:], def_p[1:], wm_in[1:]),
            zero_tb[1:],
        )
        wm_pre = torch.cat([wm_pre_t0.unsqueeze(0), wm_pre_rest], dim=0)
    else:
        wm_pre = wm_pre_t0.unsqueeze(0)

    sc = float(scale)
    if sc == 0.0:
        return zero_tb, wm_out[-1]

    mono_dd = (def_n - wm_pre).clamp_min(0.0)
    in_armed_site = (
        ((so_prev[..., 23] > 0.5) & (so_prev[..., 30] > 0.5))
        | ((so_prev[..., 24] > 0.5) & (so_prev[..., 30] < -0.5))
    )
    calm_act = (stance_seq != 1) & (stance_seq != 2) & (stance_seq != 5) & (stance_seq != 6)
    not_vault = so_prev[..., 37] < 0.5
    vx = torch.where(~done_b, so_next[..., 2], so_prev[..., 2]) * 10.0
    vy = torch.where(~done_b, so_next[..., 3], so_prev[..., 3]) * 10.0
    calm_spd = torch.hypot(vx, vy) <= (float(channel_max_speed) + 1e-4)
    is_defuser = (
        is_ct & alive_p & alive_n & armed_p & in_armed_site & calm_act & not_vault & calm_spd & (rsp > 0.0)
    )
    if retake_mask is not None:
        is_defuser = is_defuser & retake_mask.bool()
    bonus = torch.where(is_defuser, float(sc) * mono_dd, zero_tb)
    return bonus, wm_out[-1]


# ---------------------------------------------------------------------------
# Slice C3f: free-defuse states (every Red (T-Attack) attacker dead post-plant)
# ---------------------------------------------------------------------------

_ATTACKER_TEAM = 0  # C-core team 0 = Red (T-Attack); team 1 = Blue (CT-Defend)


def clear_attackers(state: np.ndarray, *, fuse_frac: float | None = None) -> np.ndarray:
    """Return a copy of a post-plant ``TSEnv`` snapshot with every Red (T-Attack) attacker dead.

    ``fuse_frac`` (in ``(0, 1]``), when given, sets the remaining fuse to that fraction of the
    plant fuse. Raises ``ValueError`` if the snapshot has no armed bomb or no living
    Blue (CT-Defend) defender, because the result would not be a free-defuse state.
    """
    from sim.env import _TSEnvRaw

    buf = np.ascontiguousarray(np.asarray(state, dtype=np.uint8)).copy()
    nbytes = ctypes.sizeof(_TSEnvRaw)
    if buf.size < nbytes:
        raise ValueError(f"state must hold >= {nbytes} bytes, got {buf.size}")
    raw = _TSEnvRaw()
    ctypes.memmove(ctypes.byref(raw), buf.ctypes.data, nbytes)
    if int(raw.done) != 0:
        raise ValueError(f"snapshot is already terminal (done={int(raw.done)})")
    if int(raw.armed_site) not in (1, 2):
        raise ValueError(f"snapshot has no armed bomb (armed_site={int(raw.armed_site)})")
    if fuse_frac is None and int(raw.fuse_remaining) <= 0:
        raise ValueError("snapshot has no remaining bomb fuse (fuse_remaining=0)")
    n_agents = min(int(raw.n_agents), MAX_AGENTS)
    defenders_alive = 0
    for i in range(n_agents):
        ag = raw.agents[i]
        if int(ag.team) == _ATTACKER_TEAM:
            ag.alive = 0
            ag.hp = 0.0
            ag.vx = 0.0
            ag.vy = 0.0
        elif int(ag.alive):
            defenders_alive += 1
    if defenders_alive == 0:
        raise ValueError("snapshot has no living Blue (CT-Defend) defender")
    if fuse_frac is not None:
        f = float(fuse_frac)
        if not math.isfinite(f) or not (0.0 < f <= 1.0):
            raise ValueError(f"fuse_frac must be in (0, 1], got {fuse_frac}")
        full = int(raw.spec.plant_fuse_ticks)
        raw.fuse_remaining = max(1, min(full, int(round(f * full))))
    ctypes.memmove(buf.ctypes.data, ctypes.byref(raw), nbytes)
    return buf
