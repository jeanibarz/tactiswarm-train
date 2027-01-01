"""Anti-Collapse & Emergent Cooperation Telemetry Suite for TactiSwarm 2D.

Tracks round outcomes, objective completion (anti-TDM Syte-80M gate), tactical
cooperation signals (flank hit ratio, crossfire assists, smoke LOS denial, pings,
friendly fire, spatial spread), and provides a teammate-masking ablation harness
that zeros out ``TS_TOK_ALLY`` tokens to measure true coordination lift.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import inspect
from typing import Any, Callable, Mapping

import numpy as np

from sim.contract import (
    MAX_AGENTS,
    OBS_POS_SCALE,
    TOK_ALLY,
    BatchObs,
    TSEpisodeStats,
)

# Win reason codes from tactiswarm_core.h
WIN_REASON_ONGOING = 0
WIN_REASON_ELIM_BLUE = 1
WIN_REASON_ELIM_RED = 2
WIN_REASON_DETONATE = 3
WIN_REASON_DEFUSE = 4
WIN_REASON_TIMEOUT = 5


@dataclass
class CooperationMetrics:
    """Aggregated anti-collapse & tactical cooperation telemetry across episodes."""

    num_episodes: int = 0
    blue_win_rate: float = 0.0
    red_win_rate: float = 0.0
    draw_rate: float = 0.0
    double_loss_rate: float = 0.0

    # Objective / Anti-TDM gates
    arm_rate: float = 0.0
    detonate_rate: float = 0.0
    defuse_rate: float = 0.0
    capture_or_defuse_rate: float = 0.0

    # Tactical combat & cooperation quality
    flank_hit_ratio: float = 0.0
    crossfire_assist_rate: float = 0.0
    suppression_assists_per_round: float = 0.0
    cover_blocks_per_round: float = 0.0
    smokes_per_round: float = 0.0
    smoke_los_blocks_per_round: float = 0.0
    pings_per_round: float = 0.0
    friendly_fire_per_round: float = 0.0

    # Cycle-3 compound mechanics & utility telemetry
    doors_breached_per_round: float = 0.0
    flashes_per_round: float = 0.0
    enemies_blinded_per_round: float = 0.0
    helmet_dinks_per_round: float = 0.0
    hp_healed_per_round: float = 0.0
    weapons_scavenged_per_round: float = 0.0
    vaults_per_round: float = 0.0
    shield_blocks_per_round: float = 0.0

    # Phase R0 per-team block counters (safe 0.0 default for legacy structs/dicts)
    smoke_los_blocks_blue_per_round: float = 0.0
    smoke_los_blocks_red_per_round: float = 0.0
    cover_blocks_blue_per_round: float = 0.0
    cover_blocks_red_per_round: float = 0.0
    shield_blocks_blue_per_round: float = 0.0
    shield_blocks_red_per_round: float = 0.0

    # Phase 2 flashbang credit-assignment telemetry (per team; "ratio" = per flash thrown)
    friendly_blinds_per_round: float = 0.0
    friendly_blinds_blue_per_round: float = 0.0
    friendly_blinds_red_per_round: float = 0.0
    self_blinds_per_round: float = 0.0
    flashes_blue_per_round: float = 0.0
    flashes_red_per_round: float = 0.0
    enemies_blinded_by_blue_per_round: float = 0.0
    enemies_blinded_by_red_per_round: float = 0.0
    friendly_blind_ratio_blue: float = 0.0
    friendly_blind_ratio_red: float = 0.0

    # Formation / anti-clumping telemetry (meters)
    spatial_spread: float = 0.0
    blue_spatial_spread: float = 0.0
    red_spatial_spread: float = 0.0

    # Extra combat & pacing diagnostics
    mean_episode_ticks: float = 0.0
    shots_per_round: float = 0.0
    hits_per_round: float = 0.0
    kills_blue_per_round: float = 0.0
    kills_red_per_round: float = 0.0

    # Slice H3a HE grenade telemetry (safe defaults for legacy structs/dicts)
    he_thrown_blue_per_round: float = 0.0
    he_thrown_red_per_round: float = 0.0
    he_enemy_dmg_blue_per_throw: float = 0.0
    he_enemy_dmg_red_per_throw: float = 0.0
    he_kills_blue_per_round: float = 0.0
    he_kills_red_per_round: float = 0.0
    firearm_kill_share_blue: float = 1.0
    firearm_kill_share_red: float = 1.0
    he_self_dmg_per_round: float = 0.0
    he_self_kills_per_round: float = 0.0
    he_ff_dmg_per_round: float = 0.0
    he_team_kills_per_round: float = 0.0
    he_doors_breached_per_round: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"n={self.num_episodes} | "
            f"Win B/R/D={self.blue_win_rate*100:.1f}%/{self.red_win_rate*100:.1f}%/{self.draw_rate*100:.1f}% | "
            f"Obj arm={self.arm_rate*100:.1f}% det={self.detonate_rate*100:.1f}% "
            f"def={self.defuse_rate*100:.1f}% cap/def={self.capture_or_defuse_rate*100:.1f}% | "
            f"Flank={self.flank_hit_ratio*100:.1f}% XFire={self.crossfire_assist_rate*100:.1f}% "
            f"Supp={self.suppression_assists_per_round:.2f} Cover={self.cover_blocks_per_round:.2f} | "
            f"Smoke={self.smokes_per_round:.2f} (LOS={self.smoke_los_blocks_per_round:.2f}) "
            f"Flash={self.flashes_per_round:.2f} (Blind={self.enemies_blinded_per_round:.2f}) "
            f"Door={self.doors_breached_per_round:.2f} Dink={self.helmet_dinks_per_round:.2f} "
            f"Shield={self.shield_blocks_per_round:.2f} "
            f"FBlind={self.friendly_blinds_per_round:.2f} "
            f"Heal={self.hp_healed_per_round:.1f} Scav={self.weapons_scavenged_per_round:.2f} "
            f"Vault={self.vaults_per_round:.2f} "
            f"Ping={self.pings_per_round:.2f} FF={self.friendly_fire_per_round:.2f} "
            f"Spread={self.spatial_spread:.2f}m"
        )


def compute_team_spatial_spread(
    positions: np.ndarray,
    alive: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean pairwise Euclidean distance among alive teammates.

    Args:
        positions: Float array of shape ``[N, team_size, 2]`` (or ``[team_size, 2]``)
            in world meters.
        alive: Boolean/numeric mask of shape ``[N, team_size]`` (or ``[team_size]``).

    Returns:
        ``(spread, valid)`` arrays of shape ``[N]`` (or scalar 0-d arrays if 2D input),
        where ``valid`` is True whenever at least 2 teammates are alive so single-survivor
        endgames do not artificially pull spatial spread toward zero.
    """
    pos = np.asarray(positions, dtype=np.float32)
    alv = np.asarray(alive, dtype=bool)
    unbatched = pos.ndim == 2
    if unbatched:
        pos = pos[None, ...]
        alv = alv[None, ...]

    n_envs, team_size, _ = pos.shape
    if team_size < 2:
        spread = np.zeros(n_envs, dtype=np.float32)
        valid = np.zeros(n_envs, dtype=bool)
        return (spread[0], valid[0]) if unbatched else (spread, valid)

    # Pairwise distances [N, T, T]
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)

    # Strict upper triangle (i < j) among alive pairs
    tri_i, tri_j = np.triu_indices(team_size, k=1)
    pair_dist = dist[:, tri_i, tri_j]
    pair_alive = alv[:, tri_i] & alv[:, tri_j]

    pair_counts = pair_alive.sum(axis=-1)
    valid = pair_counts > 0
    spread = np.where(
        valid,
        (pair_dist * pair_alive).sum(axis=-1) / np.maximum(pair_counts, 1),
        0.0,
    ).astype(np.float32)

    if unbatched:
        return spread[0], valid[0]
    return spread, valid


def _get_stat(stats: Any, name: str, default: int = 0) -> int:
    if isinstance(stats, Mapping):
        return int(stats.get(name, default))
    return int(getattr(stats, name, default))


def _get_stat_float(stats: Any, name: str, default: float = 0.0) -> float:
    if isinstance(stats, Mapping):
        return float(stats.get(name, default))
    return float(getattr(stats, name, default))


class EpisodeAccumulator:
    """Streaming accumulator for completed TactiSwarm episodes."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.num_episodes: int = 0
        self.blue_wins: int = 0
        self.red_wins: int = 0
        self.draws: int = 0
        self.double_losses: int = 0

        self.armed_rounds: int = 0
        self.detonated_rounds: int = 0
        self.defused_rounds: int = 0
        self.capture_or_defuse_rounds: int = 0

        self.shots_fired: int = 0
        self.hits_landed: int = 0
        self.flank_hits: int = 0
        self.crossfire_assists: int = 0
        self.suppression_assists: int = 0
        self.cover_blocks: int = 0
        self.kills_blue: int = 0
        self.kills_red: int = 0
        self.smokes_thrown: int = 0
        self.smoke_los_blocks: int = 0
        self.pings_sent: int = 0
        self.friendly_fire_hits: int = 0
        self.doors_breached: int = 0
        self.flashes_thrown: int = 0
        self.enemies_blinded: int = 0
        self.helmet_dinks: int = 0
        self.hp_healed: float = 0.0
        self.weapons_scavenged: int = 0
        self.vaults_performed: int = 0
        self.shield_blocks: int = 0
        self.smoke_los_blocks_blue: int = 0
        self.smoke_los_blocks_red: int = 0
        self.cover_blocks_blue: int = 0
        self.cover_blocks_red: int = 0
        self.shield_blocks_blue: int = 0
        self.shield_blocks_red: int = 0
        self.friendly_blinds: int = 0
        self.friendly_blinds_blue: int = 0
        self.friendly_blinds_red: int = 0
        self.self_blinds: int = 0
        self.flashes_blue: int = 0
        self.flashes_red: int = 0
        self.enemies_blinded_by_blue: int = 0
        self.enemies_blinded_by_red: int = 0
        self.he_thrown_blue: int = 0
        self.he_thrown_red: int = 0
        self.he_enemy_dmg_blue: float = 0.0
        self.he_enemy_dmg_red: float = 0.0
        self.he_kills_blue: int = 0
        self.he_kills_red: int = 0
        self.he_self_dmg: float = 0.0
        self.he_self_kills: int = 0
        self.he_ff_dmg: float = 0.0
        self.he_team_kills: int = 0
        self.he_doors_breached: int = 0

        self._blue_spread_sum: float = 0.0
        self._blue_spread_count: int = 0
        self._red_spread_sum: float = 0.0
        self._red_spread_count: int = 0
        self._combined_spread_sum: float = 0.0
        self._combined_spread_count: int = 0
        self._ticks_sum: int = 0
        self._ticks_count: int = 0

    def add_episode(
        self,
        stats: TSEpisodeStats | Mapping[str, Any] | Any,
        *,
        spatial_spread: float | None = None,
        blue_spatial_spread: float | None = None,
        red_spatial_spread: float | None = None,
        episode_ticks: int | None = None,
    ) -> None:
        """Record one completed episode's ``TSEpisodeStats`` and optional spread."""
        self.num_episodes += 1

        winner = _get_stat(stats, "winner", -1)
        win_reason = _get_stat(stats, "win_reason", WIN_REASON_ONGOING)
        if winner == 0:
            self.blue_wins += 1
        elif winner == 1:
            self.red_wins += 1
        elif winner == 2:
            self.double_losses += 1
            self.draws += 1
        else:
            self.draws += 1

        armed_site = _get_stat(stats, "armed_site", 0)
        detonated = _get_stat(stats, "detonated", 0) or int(win_reason == WIN_REASON_DETONATE)
        defused = _get_stat(stats, "defused", 0) or int(win_reason == WIN_REASON_DEFUSE)
        was_armed = bool(armed_site != 0 or detonated or defused)

        if was_armed:
            self.armed_rounds += 1
        if detonated:
            self.detonated_rounds += 1
        if defused:
            self.defused_rounds += 1
        if detonated or defused:
            self.capture_or_defuse_rounds += 1

        self.shots_fired += _get_stat(stats, "shots_fired", 0)
        self.hits_landed += _get_stat(stats, "hits_landed", 0)
        self.flank_hits += _get_stat(stats, "flank_hits", 0)
        self.crossfire_assists += _get_stat(stats, "crossfire_assists", 0)
        self.suppression_assists += _get_stat(stats, "suppression_assists", 0)
        self.cover_blocks += _get_stat(stats, "cover_blocks", 0)
        self.kills_blue += _get_stat(stats, "kills_blue", 0)
        self.kills_red += _get_stat(stats, "kills_red", 0)
        self.smokes_thrown += _get_stat(stats, "smokes_thrown", 0)
        self.smoke_los_blocks += _get_stat(stats, "smoke_los_blocks", 0)
        self.pings_sent += _get_stat(stats, "pings_sent", 0)
        self.friendly_fire_hits += _get_stat(stats, "friendly_fire_hits", 0)
        self.doors_breached += _get_stat(stats, "doors_breached", 0)
        self.flashes_thrown += _get_stat(stats, "flashes_thrown", 0)
        self.enemies_blinded += _get_stat(stats, "enemies_blinded", 0)
        self.helmet_dinks += _get_stat(stats, "helmet_dinks", 0)
        self.hp_healed += _get_stat_float(stats, "hp_healed", 0.0)
        self.weapons_scavenged += _get_stat(stats, "weapons_scavenged", 0)
        self.vaults_performed += _get_stat(stats, "vaults_performed", 0)
        self.shield_blocks += _get_stat(stats, "shield_blocks", 0)
        self.smoke_los_blocks_blue += _get_stat(stats, "smoke_los_blocks_blue", 0)
        self.smoke_los_blocks_red += _get_stat(stats, "smoke_los_blocks_red", 0)
        self.cover_blocks_blue += _get_stat(stats, "cover_blocks_blue", 0)
        self.cover_blocks_red += _get_stat(stats, "cover_blocks_red", 0)
        self.shield_blocks_blue += _get_stat(stats, "shield_blocks_blue", 0)
        self.shield_blocks_red += _get_stat(stats, "shield_blocks_red", 0)
        self.friendly_blinds += _get_stat(stats, "friendly_blinds", 0)
        self.friendly_blinds_blue += _get_stat(stats, "friendly_blinds_blue", 0)
        self.friendly_blinds_red += _get_stat(stats, "friendly_blinds_red", 0)
        self.self_blinds += _get_stat(stats, "self_blinds", 0)
        self.flashes_blue += _get_stat(stats, "flashes_blue", 0)
        self.flashes_red += _get_stat(stats, "flashes_red", 0)
        self.enemies_blinded_by_blue += _get_stat(stats, "enemies_blinded_by_blue", 0)
        self.enemies_blinded_by_red += _get_stat(stats, "enemies_blinded_by_red", 0)
        self.he_thrown_blue += _get_stat(stats, "he_thrown_blue", 0)
        self.he_thrown_red += _get_stat(stats, "he_thrown_red", 0)
        self.he_enemy_dmg_blue += _get_stat_float(stats, "he_enemy_dmg_blue", 0.0)
        self.he_enemy_dmg_red += _get_stat_float(stats, "he_enemy_dmg_red", 0.0)
        self.he_kills_blue += _get_stat(stats, "he_kills_blue", 0)
        self.he_kills_red += _get_stat(stats, "he_kills_red", 0)
        self.he_self_dmg += _get_stat_float(stats, "he_self_dmg", 0.0)
        self.he_self_kills += _get_stat(stats, "he_self_kills", 0)
        self.he_ff_dmg += _get_stat_float(stats, "he_ff_dmg", 0.0)
        self.he_team_kills += _get_stat(stats, "he_team_kills", 0)
        self.he_doors_breached += _get_stat(stats, "he_doors_breached", 0)

        if blue_spatial_spread is not None and np.isfinite(blue_spatial_spread):
            self._blue_spread_sum += float(blue_spatial_spread)
            self._blue_spread_count += 1
        if red_spatial_spread is not None and np.isfinite(red_spatial_spread):
            self._red_spread_sum += float(red_spatial_spread)
            self._red_spread_count += 1

        if spatial_spread is not None and np.isfinite(spatial_spread):
            self._combined_spread_sum += float(spatial_spread)
            self._combined_spread_count += 1
        else:
            vals = [
                v
                for v in (blue_spatial_spread, red_spatial_spread)
                if v is not None and np.isfinite(v)
            ]
            if vals:
                self._combined_spread_sum += float(np.mean(vals))
                self._combined_spread_count += 1

        if episode_ticks is not None:
            self._ticks_sum += int(episode_ticks)
            self._ticks_count += 1

    def compute(self) -> CooperationMetrics:
        """Finalize accumulated episodes into a ``CooperationMetrics`` snapshot."""
        n = self.num_episodes
        if n == 0:
            return CooperationMetrics()

        hits_denom = max(1, self.hits_landed)
        blue_spread = (
            self._blue_spread_sum / self._blue_spread_count
            if self._blue_spread_count > 0
            else 0.0
        )
        red_spread = (
            self._red_spread_sum / self._red_spread_count
            if self._red_spread_count > 0
            else 0.0
        )
        combined_spread = (
            self._combined_spread_sum / self._combined_spread_count
            if self._combined_spread_count > 0
            else 0.0
        )

        return CooperationMetrics(
            num_episodes=n,
            blue_win_rate=self.blue_wins / n,
            red_win_rate=self.red_wins / n,
            draw_rate=self.draws / n,
            double_loss_rate=self.double_losses / n,
            arm_rate=self.armed_rounds / n,
            detonate_rate=self.detonated_rounds / n,
            defuse_rate=self.defused_rounds / n,
            capture_or_defuse_rate=self.capture_or_defuse_rounds / n,
            flank_hit_ratio=self.flank_hits / hits_denom,
            crossfire_assist_rate=self.crossfire_assists / hits_denom,
            suppression_assists_per_round=self.suppression_assists / n,
            cover_blocks_per_round=self.cover_blocks / n,
            smokes_per_round=self.smokes_thrown / n,
            smoke_los_blocks_per_round=self.smoke_los_blocks / n,
            pings_per_round=self.pings_sent / n,
            friendly_fire_per_round=self.friendly_fire_hits / n,
            doors_breached_per_round=self.doors_breached / n,
            flashes_per_round=self.flashes_thrown / n,
            enemies_blinded_per_round=self.enemies_blinded / n,
            helmet_dinks_per_round=self.helmet_dinks / n,
            hp_healed_per_round=self.hp_healed / n,
            weapons_scavenged_per_round=self.weapons_scavenged / n,
            vaults_per_round=self.vaults_performed / n,
            shield_blocks_per_round=self.shield_blocks / n,
            smoke_los_blocks_blue_per_round=self.smoke_los_blocks_blue / n,
            smoke_los_blocks_red_per_round=self.smoke_los_blocks_red / n,
            cover_blocks_blue_per_round=self.cover_blocks_blue / n,
            cover_blocks_red_per_round=self.cover_blocks_red / n,
            shield_blocks_blue_per_round=self.shield_blocks_blue / n,
            shield_blocks_red_per_round=self.shield_blocks_red / n,
            friendly_blinds_per_round=self.friendly_blinds / n,
            friendly_blinds_blue_per_round=self.friendly_blinds_blue / n,
            friendly_blinds_red_per_round=self.friendly_blinds_red / n,
            self_blinds_per_round=self.self_blinds / n,
            flashes_blue_per_round=self.flashes_blue / n,
            flashes_red_per_round=self.flashes_red / n,
            enemies_blinded_by_blue_per_round=self.enemies_blinded_by_blue / n,
            enemies_blinded_by_red_per_round=self.enemies_blinded_by_red / n,
            friendly_blind_ratio_blue=self.friendly_blinds_blue / max(1, self.flashes_blue),
            friendly_blind_ratio_red=self.friendly_blinds_red / max(1, self.flashes_red),
            spatial_spread=combined_spread,
            blue_spatial_spread=blue_spread,
            red_spatial_spread=red_spread,
            mean_episode_ticks=(
                self._ticks_sum / self._ticks_count if self._ticks_count > 0 else 0.0
            ),
            shots_per_round=self.shots_fired / n,
            hits_per_round=self.hits_landed / n,
            kills_blue_per_round=self.kills_blue / n,
            kills_red_per_round=self.kills_red / n,
            he_thrown_blue_per_round=self.he_thrown_blue / n,
            he_thrown_red_per_round=self.he_thrown_red / n,
            he_enemy_dmg_blue_per_throw=(
                self.he_enemy_dmg_blue / self.he_thrown_blue if self.he_thrown_blue > 0 else 0.0
            ),
            he_enemy_dmg_red_per_throw=(
                self.he_enemy_dmg_red / self.he_thrown_red if self.he_thrown_red > 0 else 0.0
            ),
            he_kills_blue_per_round=self.he_kills_blue / n,
            he_kills_red_per_round=self.he_kills_red / n,
            firearm_kill_share_blue=(
                max(0.0, self.kills_blue - self.he_kills_blue) / self.kills_blue
                if self.kills_blue > 0
                else 1.0
            ),
            firearm_kill_share_red=(
                max(0.0, self.kills_red - self.he_kills_red) / self.kills_red
                if self.kills_red > 0
                else 1.0
            ),
            he_self_dmg_per_round=self.he_self_dmg / n,
            he_self_kills_per_round=self.he_self_kills / n,
            he_ff_dmg_per_round=self.he_ff_dmg / n,
            he_team_kills_per_round=self.he_team_kills / n,
            he_doors_breached_per_round=self.he_doors_breached / n,
        )


def mask_ally_tokens(
    obs: BatchObs,
    team: int | None = None,
    team_size: int | None = None,
    zero_features: bool = True,
) -> BatchObs:
    """Return a copy of ``obs`` with ``TS_TOK_ALLY`` tokens masked out in ``token_mask``.

    Used for the teammate-masking ablation (``run_teammate_mask_ablation``): if a
    trained squad truly reads teammate tokens to coordinate crossfires, flanks, or
    pushes, masking ``TS_TOK_ALLY`` should produce a measurable win-rate drop.

    Args:
        obs: Input ``BatchObs`` (not mutated in place).
        team: If ``0`` (Blue) or ``1`` (Red) and ``team_size`` is provided, only
            mask ally tokens seen by that team. If ``None``, mask for all agents.
        team_size: Active agents per team (required when ``team`` is 0 or 1).
        zero_features: Also zero the masked token feature vectors so models that
            forget to multiply by ``token_mask`` cannot leak ally coordinates.
    """
    tokens = np.asarray(obs.tokens)
    token_mask = np.asarray(obs.token_mask).copy()
    tokens_out = tokens.copy() if zero_features else tokens

    if team is not None:
        if (
            isinstance(team, bool)
            or not isinstance(team, (int, np.integer))
            or int(team) not in (0, 1)
        ):
            raise ValueError(f"team must be 0 (Blue), 1 (Red), or None, got {team!r}")
        if team_size is None:
            raise ValueError("team_size is required when masking a single team")
        start = 0 if int(team) == 0 else team_size
        end = start + team_size
        agent_slice = slice(start, end)
    else:
        agent_slice = slice(None)

    # One-hot token type is in token[..., 0:6]; TS_TOK_ALLY == 0
    is_ally = tokens[:, agent_slice, :, TOK_ALLY] > 0.5
    token_mask[:, agent_slice, :][is_ally] = 0
    if zero_features:
        tokens_out[:, agent_slice, :][is_ally] = 0.0

    return replace(
        obs,
        tokens=tokens_out,
        token_mask=token_mask,
    )


def _invoke_policy(
    policy: Any,
    obs: BatchObs,
    team: int,
    team_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call either a ``ScriptedSquadBot``-style object (``.act_batch``) or callable."""
    if hasattr(policy, "act_batch"):
        return policy.act_batch(obs, team=team, team_size=team_size)
    return policy(obs, team, team_size)


def _reset_policy_if_supported(policy: Any, n_envs: int, team_size: int) -> None:
    if hasattr(policy, "reset") and callable(policy.reset):
        try:
            policy.reset(n_envs=n_envs, team_size=team_size)
        except TypeError:
            try:
                policy.reset()
            except TypeError:
                pass


def _reset_policy_envs_if_supported(policy: Any, done_mask: np.ndarray) -> None:
    if hasattr(policy, "reset_envs") and callable(policy.reset_envs):
        policy.reset_envs(done_mask)


def _extract_positions_and_alive(
    env: Any,
    obs: BatchObs,
    n_envs: int,
    team_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract world positions ``[N, 2*team_size, 2]`` and alive flags ``[N, 2*team_size]``.

    Uses zero-copy ``obs.self_obs`` (``[0]=x/64, [1]=y/64, [6]=hp_norm, [8]=alive``
    matching ``sim/tactiswarm_core.c``) by default for fast batched evaluation, or
    ``env.get_agent_positions_and_alive()`` if a custom env overrides it.
    """
    n_active = 2 * team_size

    if hasattr(env, "get_agent_positions_and_alive") and callable(
        env.get_agent_positions_and_alive
    ):
        return env.get_agent_positions_and_alive()

    self_obs = np.asarray(obs.self_obs, dtype=np.float32)[:, :n_active, :]
    pos = np.empty((n_envs, n_active, 2), dtype=np.float32)
    pos[..., 0] = self_obs[..., 0] * float(OBS_POS_SCALE)
    pos[..., 1] = self_obs[..., 1] * float(OBS_POS_SCALE)
    alive = (self_obs[..., 8] > 0.5) | (self_obs[..., 6] > 1e-4)
    return pos, alive


def _supports_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _extract_done_stats(
    env: Any,
    info: Any,
    env_idx: int,
) -> TSEpisodeStats | Mapping[str, Any]:
    """Read completed-episode ``TSEpisodeStats`` from step ``info`` or ``env``."""
    if isinstance(info, Mapping):
        if "episode_stats" in info and info["episode_stats"] is not None:
            ep_stats = info["episode_stats"]
            if isinstance(ep_stats, Mapping) and env_idx in ep_stats:
                return ep_stats[env_idx]
            if isinstance(ep_stats, (list, tuple)) and env_idx < len(ep_stats):
                if ep_stats[env_idx] is not None:
                    return ep_stats[env_idx]
        if "stats" in info and info["stats"] is not None:
            st = info["stats"]
            if isinstance(st, (list, tuple)) and env_idx < len(st):
                return st[env_idx]
    if hasattr(env, "get_stats") and callable(env.get_stats):
        try:
            return env.get_stats(env_idx)
        except TypeError:
            all_stats = env.get_stats()
            if isinstance(all_stats, (list, tuple)) and env_idx < len(all_stats):
                return all_stats[env_idx]
            return all_stats
    if hasattr(env, "get_render_snapshot") and callable(env.get_render_snapshot):
        return env.get_render_snapshot(env_idx).stats
    raise RuntimeError(
        "Environment must return episode_stats in step info or expose get_stats(env_idx)."
    )


def evaluate_matchup(
    env_factory: Callable[[], Any],
    blue_policy: Any,
    red_policy: Any,
    num_episodes: int = 32,
    mask_allies: bool | str = False,
    *,
    mask_team: int | None = 0,
    max_steps_per_episode: int = 2000,
    spread_sample_stride: int = 4,
) -> CooperationMetrics:
    """Evaluate ``blue_policy`` vs ``red_policy`` for ``num_episodes`` completed rounds.

    Works with any ``TactiSwarmVecEnv``-compatible vectorized environment created by
    ``env_factory()`` (both ``auto_reset=True`` and ``auto_reset=False``).

    Args:
        env_factory: Zero-argument callable returning a fresh vectorized environment.
        blue_policy: Engine-blue (team 0, displayed Red-T Attackers) policy with ``.act_batch(obs, team, team_size)``
            or callable ``(obs, team, team_size) -> (move, aim, act)``.
        red_policy: Engine-red (team 1, displayed Blue-CT Defenders) policy.
        num_episodes: Exact number of completed episodes to aggregate.
        mask_allies: If ``True``, mask ``TS_TOK_ALLY`` for ``mask_team`` (default engine-blue=0).
            May also be ``"blue"``, ``"red"``, or ``"both"``.
        mask_team: Which team to mask when ``mask_allies=True`` (``0``=engine-blue / displayed Red-T,
            ``1``=engine-red / displayed Blue-CT, ``None``=both). Ignored when ``mask_allies`` is a string or ``False``.
        max_steps_per_episode: Safety cap to prevent infinite loops on buggy custom envs.
        spread_sample_stride: Sample spatial spread every K ticks for speed (default 4).
    """
    if num_episodes <= 0:
        return CooperationMetrics()

    # Resolve masking target cleanly
    do_mask = bool(mask_allies)
    resolved_mask_team: int | None = mask_team
    if isinstance(mask_allies, str):
        key = mask_allies.lower()
        if key in ("none", "false", "off"):
            do_mask = False
        elif key == "blue":
            do_mask = True
            resolved_mask_team = 0
        elif key == "red":
            do_mask = True
            resolved_mask_team = 1
        elif key == "both":
            do_mask = True
            resolved_mask_team = None
        else:
            raise ValueError(f"Unknown mask_allies mode: {mask_allies!r}")
    elif do_mask and resolved_mask_team is not None:
        if (
            isinstance(resolved_mask_team, bool)
            or not isinstance(resolved_mask_team, (int, np.integer))
            or int(resolved_mask_team) not in (0, 1)
        ):
            raise ValueError(
                f"mask_team must be 0 (Blue), 1 (Red), or None, got {mask_team!r}"
            )
        resolved_mask_team = int(resolved_mask_team)

    env = env_factory()
    try:
        obs = env.reset()
        n_envs = int(getattr(env, "n_envs", np.asarray(obs.self_obs).shape[0]))
        team_size = int(getattr(env, "team_size", 5))
        n_active = 2 * team_size

        _reset_policy_if_supported(blue_policy, n_envs, team_size)
        _reset_policy_if_supported(red_policy, n_envs, team_size)

        acc = EpisodeAccumulator()
        blue_spread_sum = np.zeros(n_envs, dtype=np.float64)
        blue_spread_cnt = np.zeros(n_envs, dtype=np.int32)
        red_spread_sum = np.zeros(n_envs, dtype=np.float64)
        red_spread_cnt = np.zeros(n_envs, dtype=np.int32)
        ep_ticks = np.zeros(n_envs, dtype=np.int32)

        move_full = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)
        aim_full = np.full((n_envs, MAX_AGENTS), 3, dtype=np.uint8)  # 3 = 0 deg
        act_full = np.zeros((n_envs, MAX_AGENTS), dtype=np.uint8)

        # Prefer stepping with auto_reset=False when supported so TSEpisodeStats are
        # read BEFORE the environment resets done slots (TactiSwarmVecEnv wipes stats
        # inside ts_batch_step when auto_reset=True).
        step_supports_auto_reset = _supports_kwarg(env.step, "auto_reset")
        reset_supports_mask = _supports_kwarg(env.reset, "reset_mask")

        total_steps = 0
        max_total_steps = max(max_steps_per_episode * max(1, (num_episodes + n_envs - 1) // n_envs) * 2, 1000)

        while acc.num_episodes < num_episodes and total_steps < max_total_steps:
            # Sample spatial spread periodically before stepping
            if spread_sample_stride <= 1 or (total_steps % spread_sample_stride == 0):
                pos, alive = _extract_positions_and_alive(env, obs, n_envs, team_size)
                b_sp, b_val = compute_team_spatial_spread(
                    pos[:, :team_size, :], alive[:, :team_size]
                )
                r_sp, r_val = compute_team_spatial_spread(
                    pos[:, team_size:n_active, :], alive[:, team_size:n_active]
                )
                blue_spread_sum += np.where(b_val, b_sp, 0.0)
                blue_spread_cnt += b_val.astype(np.int32)
                red_spread_sum += np.where(r_val, r_sp, 0.0)
                red_spread_cnt += r_val.astype(np.int32)

            if do_mask:
                obs_blue = (
                    mask_ally_tokens(obs, team=0, team_size=team_size)
                    if resolved_mask_team in (0, None)
                    else obs
                )
                obs_red = (
                    mask_ally_tokens(obs, team=1, team_size=team_size)
                    if resolved_mask_team in (1, None)
                    else obs
                )
            else:
                obs_blue = obs
                obs_red = obs

            b_move, b_aim, b_act = _invoke_policy(blue_policy, obs_blue, 0, team_size)
            r_move, r_aim, r_act = _invoke_policy(red_policy, obs_red, 1, team_size)

            move_full[:, :team_size] = np.asarray(b_move, dtype=np.uint8)
            aim_full[:, :team_size] = np.asarray(b_aim, dtype=np.uint8)
            act_full[:, :team_size] = np.asarray(b_act, dtype=np.uint8)

            move_full[:, team_size:n_active] = np.asarray(r_move, dtype=np.uint8)
            aim_full[:, team_size:n_active] = np.asarray(r_aim, dtype=np.uint8)
            act_full[:, team_size:n_active] = np.asarray(r_act, dtype=np.uint8)

            if step_supports_auto_reset:
                step_out = env.step(move_full, aim_full, act_full, auto_reset=False)
            else:
                step_out = env.step(move_full, aim_full, act_full)
            if len(step_out) == 4:
                next_obs, _rewards, dones, info = step_out
            elif len(step_out) == 3:
                next_obs, _rewards, dones = step_out
                info = {}
            else:
                raise ValueError(f"Unexpected env.step return tuple length: {len(step_out)}")

            dones_arr = np.asarray(dones, dtype=bool).reshape(n_envs)
            ep_ticks += 1
            total_steps += 1

            if np.any(dones_arr):
                done_indices = np.flatnonzero(dones_arr)
                for idx in done_indices:
                    if acc.num_episodes >= num_episodes:
                        break
                    ep_stats = _extract_done_stats(env, info, int(idx))
                    b_mean = (
                        float(blue_spread_sum[idx] / blue_spread_cnt[idx])
                        if blue_spread_cnt[idx] > 0
                        else None
                    )
                    r_mean = (
                        float(red_spread_sum[idx] / red_spread_cnt[idx])
                        if red_spread_cnt[idx] > 0
                        else None
                    )
                    acc.add_episode(
                        ep_stats,
                        blue_spatial_spread=b_mean,
                        red_spatial_spread=r_mean,
                        episode_ticks=int(ep_ticks[idx]),
                    )
                    blue_spread_sum[idx] = 0.0
                    blue_spread_cnt[idx] = 0
                    red_spread_sum[idx] = 0.0
                    red_spread_cnt[idx] = 0
                    ep_ticks[idx] = 0

                _reset_policy_envs_if_supported(blue_policy, dones_arr)
                _reset_policy_envs_if_supported(red_policy, dones_arr)

                # Reset done slots explicitly when we stepped with auto_reset=False
                # or when the env itself has auto_reset=False.
                need_manual_reset = step_supports_auto_reset or (
                    not getattr(env, "auto_reset", True)
                )
                if need_manual_reset and acc.num_episodes < num_episodes:
                    if reset_supports_mask:
                        next_obs = env.reset(reset_mask=dones_arr.astype(np.uint8))
                    elif hasattr(env, "reset_envs") and callable(env.reset_envs):
                        next_obs = env.reset_envs(dones_arr)
                    elif bool(dones_arr.all()):
                        next_obs = env.reset()
                    else:
                        raise RuntimeError(
                            "Environment lacks reset(reset_mask=...) and reset_envs(done_mask); "
                            "cannot call full env.reset() when only a subset of slots are done."
                        )

            obs = next_obs

        if acc.num_episodes < num_episodes:
            raise RuntimeError(
                f"evaluate_matchup timed out after {total_steps} steps "
                f"({acc.num_episodes}/{num_episodes} episodes completed)"
            )
        return acc.compute()
    finally:
        if hasattr(env, "close") and callable(env.close):
            env.close()


@dataclass
class TeammateMaskAblationResult:
    """Result of comparing normal play vs ``TS_TOK_ALLY``-masked play."""

    baseline: CooperationMetrics
    masked: CooperationMetrics
    evaluated_team: int  # 0=Blue, 1=Red
    baseline_win_rate: float
    masked_win_rate: float
    coordination_lift_pp: float  # (baseline_win_rate - masked_win_rate) * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_team": self.evaluated_team,
            "baseline_win_rate": self.baseline_win_rate,
            "masked_win_rate": self.masked_win_rate,
            "coordination_lift_pp": self.coordination_lift_pp,
            "baseline": self.baseline.to_dict(),
            "masked": self.masked.to_dict(),
        }

    def summary(self) -> str:
        side = "Blue" if self.evaluated_team == 0 else "Red"
        return (
            f"Teammate-Mask Ablation ({side}): "
            f"full={self.baseline_win_rate*100:.1f}% vs masked={self.masked_win_rate*100:.1f}% "
            f"=> coordination_lift_pp={self.coordination_lift_pp:+.1f} pp"
        )


def run_teammate_mask_ablation(
    env_factory: Callable[[], Any],
    blue_policy: Any,
    red_policy: Any,
    num_episodes: int = 32,
    evaluated_team: int = 0,
    *,
    max_steps_per_episode: int = 2000,
    spread_sample_stride: int = 4,
) -> TeammateMaskAblationResult:
    """Quantify true teammate coordination by zeroing out ``TS_TOK_ALLY`` tokens.

    Runs two matched evaluations with fresh environments from ``env_factory``:
      1. ``baseline``: unmasked observations.
      2. ``masked``: ``TS_TOK_ALLY`` tokens zeroed out in ``token_mask`` (and token
         features) for ``evaluated_team`` (default ``0`` = Blue).

    Returns ``TeammateMaskAblationResult`` containing ``coordination_lift_pp`` =
    ``(baseline_win_rate - masked_win_rate) * 100.0``. Positive values prove the
    policy genuinely relies on teammate observations to win rounds.
    """
    if evaluated_team not in (0, 1):
        raise ValueError(f"evaluated_team must be 0 (Blue) or 1 (Red), got {evaluated_team}")

    baseline = evaluate_matchup(
        env_factory=env_factory,
        blue_policy=blue_policy,
        red_policy=red_policy,
        num_episodes=num_episodes,
        mask_allies=False,
        max_steps_per_episode=max_steps_per_episode,
        spread_sample_stride=spread_sample_stride,
    )
    masked = evaluate_matchup(
        env_factory=env_factory,
        blue_policy=blue_policy,
        red_policy=red_policy,
        num_episodes=num_episodes,
        mask_allies=True,
        mask_team=evaluated_team,
        max_steps_per_episode=max_steps_per_episode,
        spread_sample_stride=spread_sample_stride,
    )

    base_wr = baseline.blue_win_rate if evaluated_team == 0 else baseline.red_win_rate
    mask_wr = masked.blue_win_rate if evaluated_team == 0 else masked.red_win_rate
    lift_pp = (base_wr - mask_wr) * 100.0

    return TeammateMaskAblationResult(
        baseline=baseline,
        masked=masked,
        evaluated_team=evaluated_team,
        baseline_win_rate=base_wr,
        masked_win_rate=mask_wr,
        coordination_lift_pp=lift_pp,
    )
