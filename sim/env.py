"""Python ctypes wrapper, vectorized environment, and compact replay tools for TactiSwarm 2D."""

from __future__ import annotations

import base64
import ctypes
import json
import struct
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .contract import (
    ABI_VERSION,
    AIM_IDX_ZERO,
    AUDIO_DIM,
    AUDIO_EARS,
    CRITIC_MAP_DIM,
    GLOBAL_STATE_DIM,
    MAP_CELLS,
    MAP_H,
    MAP_W,
    MATCH_BRIEF_DIM,
    MATCH_BRIEF_RULE_BITS_HI_DIM,
    MAX_AGENTS,
    MAX_BULLETS,
    MAX_DROPS,
    MAX_FLASHES,
    MAX_PER_TEAM,
    MAX_PINGS,
    MAX_SMOKES,
    MAX_SOUNDS,
    MAX_TOKENS,
    MAX_TRACERS,
    NAV_OBS_DIM,
    NUM_CALLOUT_ACTS,
    NUM_CUSTOM_MAPS,
    default_max_ticks,
    NUM_RAYS,
    NUM_REW_COMPS,
    POSTURE_ACT_KEEP,
    POSTURE_PRONE,
    POSTURE_STAND,
    OBS_POS_SCALE,
    RAY_FEAT_DIM,
    RELOAD_ACT_AUTO,
    DEFAULT_RULE_FLAGS,
    RULE_AMMO_CQB,
    RULE_CARD_DIM,
    RULE_DYNAMIC_MOVEMENT,
    SELF_OBS_DIM,
    SLAM_CHANNELS,
    SLAM_GRID,
    TILE_SPAWN_BLUE,
    TILE_SPAWN_RED,
    TOK_ALLY as TOK_ALLY,
    TOK_ENEMY_MEM as TOK_ENEMY_MEM,
    TOK_ENEMY_VIS as TOK_ENEMY_VIS,
    TOK_PING as TOK_PING,
    TOK_SMOKE as TOK_SMOKE,
    TOK_SOUND as TOK_SOUND,
    TOKEN_DIM,
    VIS_C,
    VIS_H,
    VIS_W,
    EVENT_DTYPE_FIELDS,
    COMMS_EVENT_DTYPE_FIELDS,
    MAX_COMMS_EVENTS,
    MAX_EVENTS,
    VOICE_MAX_HEARD_TRACK,
    VOICE_MAX_NETS,
    VOICE_MAX_REPEAT_TRACK,
    VOICE_MAX_RX_CALLS,
    BatchObs,
    TSCommsEvent,
    TSCommsStats,
    TSEpisodeStats,
    TSEvent,
    TSMutatorSpec,
    TSRenderSnapshot,
    decode_canister_kind,
    map_dims,
)

EVENT_DTYPE = np.dtype(EVENT_DTYPE_FIELDS)
assert EVENT_DTYPE.itemsize == 16
COMMS_EVENT_DTYPE = np.dtype(COMMS_EVENT_DTYPE_FIELDS)
assert COMMS_EVENT_DTYPE.itemsize == 24

# Geodesic BFS unreachable sentinel mirroring TS_BFS_UNREACHABLE in tactiswarm_core.h
BFS_UNREACHABLE = 255


def compute_reload_mask_from_self_obs(
    self_obs: Any,
    rule_flags: int | None = None,
) -> np.ndarray:
    """Conservative honest-view manual-reload legality mask from ``self_obs`` (default mag_mult == 1).

    Mirrors ``ts_can_manual_reload`` in ``sim/core_events.inc`` without inspecting privileged state:
    returns a bool array matching ``self_obs.shape[:-1]`` (True = manual reload legal).
    Caveats: (1) under ``TS_RULE_DYNAMIC_MOVEMENT``, ``so[58]`` carries the *projected* sprint-out
    lock while sprinting (so this mask conservatively returns ``False`` for sprinting agents even
    though keeping sprint leaves ``gun_ready_cd == 0``; stopping sprint arms the lock before manual
    reload runs); (2) pre-step masks reflect pre-decrement cooldowns; (3) for mutators that scale
    magazine/reserve sizes (``mag_mult != 1``), prefer ``env.compute_reload_mask()``.
    """
    so = np.asarray(self_obs, dtype=np.float32)
    alive = so[..., 8] > 0.5
    reloading = so[..., 33] > 0.0
    mag_full = so[..., 32] >= (1.0 - 1e-5)
    legal = alive & (~reloading) & (~mag_full)
    flags = int(DEFAULT_RULE_FLAGS if rule_flags is None else rule_flags)
    if (flags & int(RULE_DYNAMIC_MOVEMENT)) != 0 and so.shape[-1] > 58:
        evade_active = so[..., 56] > 0.0
        gun_ready_cd = so[..., 58] > 0.0
        legal = legal & (~evade_active) & (~gun_ready_cd)
    if (flags & int(RULE_AMMO_CQB)) != 0 and so.shape[-1] > 54:
        is_pistol = so[..., 50] > 0.5
        is_knife = so[..., 51] > 0.5
        draw_cd = so[..., 54] > 0.0
        # Default mag / init reserve sizes (mag_mult == 1): Shotgun 8/16, Carbine 24/24, DMR 8/12, Pistol 12/12
        is_carbine = so[..., 44] > 0.5
        is_dmr = so[..., 45] > 0.5
        p_mag = np.where(is_carbine, 24.0, 8.0)
        p_tot_init = np.where(is_carbine, 48.0, np.where(is_dmr, 20.0, 24.0))
        p_mag_cur = np.round(so[..., 32] * p_mag)
        p_res = np.round(so[..., 52] * p_tot_init) - p_mag_cur
        s_mag_cur = np.round(so[..., 32] * 12.0)
        s_res = np.round(so[..., 53] * 24.0) - s_mag_cur
        has_reserve = np.where(is_pistol, s_res > 0.0, p_res > 0.0)
        legal = legal & (~is_knife) & (~draw_cd) & has_reserve
    return np.asarray(legal, dtype=bool)


def extract_rule_bits_hi(specs: Sequence[TSMutatorSpec]) -> np.ndarray:
    """Return ``[n_envs, 24]`` float32 for ``rule_flags`` bits ``8..31``.

    Strictly zeroed when ``spec.protocol_b_card == 0`` so blind-rule presets (4-5)
    never leak active mutators.
    """
    n_envs = len(specs)
    out = np.zeros((n_envs, MATCH_BRIEF_RULE_BITS_HI_DIM), dtype=np.float32)
    for e, sp in enumerate(specs):
        if int(sp.protocol_b_card) == 0:
            continue
        flags = int(sp.rule_flags)
        for j in range(MATCH_BRIEF_RULE_BITS_HI_DIM):
            if (flags >> (8 + j)) & 1:
                out[e, j] = 1.0
    return out


def build_match_brief_base(
    static_tiles: np.ndarray,
    specs: Sequence[TSMutatorSpec],
    env_dims_wh: np.ndarray,
    site_radii: np.ndarray,
    *,
    known_map: bool = True,
) -> np.ndarray:
    """Build per-``(env, team)`` unprojected match brief ``[n_envs, 2, 12]`` float32.

    Slots:
      ``0`` team_size / MAX_PER_TEAM (clamped to [0, 1])
      ``1`` is_defend (0.0 = internal blue / Attack / Red-T, 1.0 = internal red / Defend / Blue-CT)
      ``2`` map_w / MAP_W
      ``3`` map_h / MAP_H
      ``4`` site_a_r / 16.0
      ``5`` site_b_r / 16.0
      ``6`` clamp(max_ticks / 1500.0, 0.0, 2.0)
      ``7..8`` own_spawn centroid (cx, cy) in world meters (projected ego-relative inside the actor)
      ``9..10`` enemy_spawn centroid (cx, cy) in world meters (projected ego-relative inside the actor)
      ``11`` known_map_flag (1.0 default, 0.0 for opt-in unknown-map research mode)

    Spawn centroids are computed strictly from in-bounds ``static_tiles[e, :mh, :mw]``
    using tile centers ``(x + 0.5, y + 0.5)``, falling back to ``(mw * 0.5, mh * 0.5)``
    if a synthetic arena paints no spawn pad tiles. Zero dynamic state is read.
    """
    n_envs = len(specs)
    out = np.zeros((n_envs, 2, MATCH_BRIEF_DIM), dtype=np.float32)
    km_f = np.float32(1.0 if known_map else 0.0)
    inv_ts = np.float32(1.0 / float(MAX_PER_TEAM))
    inv_mw = np.float32(1.0 / float(MAP_W))
    inv_mh = np.float32(1.0 / float(MAP_H))
    inv_sr = np.float32(1.0 / 16.0)
    inv_mt = np.float32(1.0 / 1500.0)
    for e in range(n_envs):
        sp = specs[e]
        ts_n = float(min(max(int(sp.team_size), 0), MAX_PER_TEAM)) * inv_ts
        mw = max(1, min(int(env_dims_wh[e, 0]), MAP_W))
        mh = max(1, min(int(env_dims_wh[e, 1]), MAP_H))
        ra = float(site_radii[e, 0]) * inv_sr
        rb = float(site_radii[e, 1]) * inv_sr
        mt = float(np.clip(float(sp.max_ticks) * inv_mt, 0.0, 2.0))
        if known_map:
            st_in = static_tiles[e, :mh, :mw]
            by, bx = np.nonzero(st_in == TILE_SPAWN_BLUE)
            if by.size > 0:
                b_cx = float(bx.mean()) + 0.5
                b_cy = float(by.mean()) + 0.5
            else:
                b_cx, b_cy = 0.5 * float(mw), 0.5 * float(mh)
            ry, rx = np.nonzero(st_in == TILE_SPAWN_RED)
            if ry.size > 0:
                r_cx = float(rx.mean()) + 0.5
                r_cy = float(ry.mean()) + 0.5
            else:
                r_cx, r_cy = 0.5 * float(mw), 0.5 * float(mh)
        else:
            ra, rb = np.float32(0.0), np.float32(0.0)
            b_cx, b_cy, r_cx, r_cy = 0.0, 0.0, 0.0, 0.0
        # team 0 = internal blue / Attack (displayed Red-T)
        out[e, 0, 0] = ts_n
        out[e, 0, 1] = 0.0
        out[e, 0, 2] = float(mw) * inv_mw
        out[e, 0, 3] = float(mh) * inv_mh
        out[e, 0, 4] = ra
        out[e, 0, 5] = rb
        out[e, 0, 6] = mt
        out[e, 0, 7] = b_cx
        out[e, 0, 8] = b_cy
        out[e, 0, 9] = r_cx
        out[e, 0, 10] = r_cy
        out[e, 0, 11] = km_f
        # team 1 = internal red / Defend (displayed Blue-CT)
        out[e, 1, 0] = ts_n
        out[e, 1, 1] = 1.0
        out[e, 1, 2] = float(mw) * inv_mw
        out[e, 1, 3] = float(mh) * inv_mh
        out[e, 1, 4] = ra
        out[e, 1, 5] = rb
        out[e, 1, 6] = mt
        out[e, 1, 7] = r_cx
        out[e, 1, 8] = r_cy
        out[e, 1, 9] = b_cx
        out[e, 1, 10] = b_cy
        out[e, 1, 11] = km_f
    return out


def project_match_brief_ego(
    match_brief_base: np.ndarray,
    self_obs: np.ndarray,
) -> np.ndarray:
    """Project slots ``7..10`` from world-meter spawn centroids to ego-relative ``(dx/64, dy/64)``."""
    out = np.array(match_brief_base, dtype=np.float32, copy=True)
    known = out[..., 11:12] > np.float32(0.5)
    ego_xy = self_obs[..., 0:2].astype(np.float32, copy=False) * np.float32(OBS_POS_SCALE)
    inv_scale = np.float32(1.0 / OBS_POS_SCALE)
    own_rel = (out[..., 7:9] - ego_xy) * inv_scale
    en_rel = (out[..., 9:11] - ego_xy) * inv_scale
    out[..., 7:9] = np.where(known, own_rel, np.float32(0.0))
    out[..., 9:11] = np.where(known, en_rel, np.float32(0.0))
    return out

# ---------------------------------------------------------------------------
# Private ctypes mirror of TSEnv solely to compute the exact 64-byte-aligned
# element stride of TSEnv* arrays when indexing env_idx > 0.
# ---------------------------------------------------------------------------


class _TSAction(ctypes.Structure):
    _fields_ = [
        ("move_dir", ctypes.c_uint8),
        ("aim_idx", ctypes.c_uint8),
        ("act_idx", ctypes.c_uint8),
        ("aux", ctypes.c_uint8),
    ]


class _TSAgent(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("aim_rad", ctypes.c_float),
        ("hp", ctypes.c_float),
        ("max_hp", ctypes.c_float),
        ("stamina", ctypes.c_float),
        ("team", ctypes.c_uint8),
        ("role", ctypes.c_uint8),
        ("alive", ctypes.c_uint8),
        ("smoke_charges", ctypes.c_uint8),
        ("fire_cd", ctypes.c_uint8),
        ("smoke_cd", ctypes.c_uint8),
        ("ping_cd", ctypes.c_uint8),
        ("last_act", ctypes.c_uint8),
        ("weapon", ctypes.c_uint8),
        ("ammo", ctypes.c_uint8),
        ("max_ammo", ctypes.c_uint8),
        ("reload_cd", ctypes.c_uint8),
        ("max_reload", ctypes.c_uint8),
        ("in_cover", ctypes.c_uint8),
        ("idle_no_fire_ticks", ctypes.c_uint16),
        ("recoil_bloom", ctypes.c_float),
        ("turn_bloom", ctypes.c_float),
        ("spread_rad", ctypes.c_float),
        ("suppression", ctypes.c_float),
        ("last_suppress_tick", ctypes.c_uint16),
        ("suppress_calm_ticks", ctypes.c_uint8),
        ("last_suppressor", ctypes.c_uint8),
        ("armor", ctypes.c_float),
        ("max_armor", ctypes.c_float),
        ("med_pool", ctypes.c_float),
        ("vault_start_x", ctypes.c_float),
        ("vault_start_y", ctypes.c_float),
        ("vault_end_x", ctypes.c_float),
        ("vault_end_y", ctypes.c_float),
        ("calm_ticks", ctypes.c_uint16),
        ("has_helmet", ctypes.c_uint8),
        ("crouched", ctypes.c_uint8),
        ("manual_crouch", ctypes.c_uint8),
        ("vault_ticks", ctypes.c_uint8),
        ("blind_ticks", ctypes.c_uint8),
        ("healing_target", ctypes.c_int8),
        ("shield_hp", ctypes.c_float),
        ("max_shield_hp", ctypes.c_float),
        ("shield_up", ctypes.c_uint8),
        ("shield_fire_cd", ctypes.c_uint8),
        ("scavenge_cd", ctypes.c_uint8),
        ("exhaust_slew_pack", ctypes.c_uint8),
        ("radio_x", ctypes.c_float),
        ("radio_y", ctypes.c_float),
        ("mem_enemy_x", ctypes.c_float * MAX_PER_TEAM),
        ("mem_enemy_y", ctypes.c_float * MAX_PER_TEAM),
        ("mem_enemy_age", ctypes.c_uint16 * MAX_PER_TEAM),
        ("delay_q", _TSAction * 4),
        ("delay_head", ctypes.c_uint8),
        ("shield_raise_cd", ctypes.c_uint8),
        ("prev_vis_mask", ctypes.c_uint16),
        ("active_slot", ctypes.c_uint8),
        ("primary_weapon", ctypes.c_uint8),
        ("stowed_mag", ctypes.c_uint8),
        ("primary_reserve", ctypes.c_uint8),
        ("pistol_reserve", ctypes.c_uint8),
        ("draw_cd", ctypes.c_uint8),
        ("melee_anim_ticks", ctypes.c_uint8),
        ("rustle_cd", ctypes.c_uint8),
        # RFC #188 ABI v3 dynamic movement (offsets 272..287)
        ("evade_kind", ctypes.c_uint8),
        ("evade_ticks", ctypes.c_uint8),
        ("evade_cd", ctypes.c_uint8),
        ("gun_ready_cd", ctypes.c_uint8),
        ("steady_focus_q8", ctypes.c_uint8),
        ("dyn_flags", ctypes.c_uint8),
        ("temp_posture_ticks", ctypes.c_uint8),
        ("prone_reveal_ticks", ctypes.c_uint8),  # [2:0] prone muzzle reveal (0..4); [7:3] post-fire conceal cd (0..30)
        ("evade_dx", ctypes.c_float),
        ("evade_dy", ctypes.c_float),
        # Team Communication RFC v7 (ABI v4): K2 shared contacts, K3 status, K6 site knowledge (offsets 288..351, total 352 B)
        ("mem_enemy_hp_q8", ctypes.c_uint8 * MAX_PER_TEAM),
        ("mem_enemy_spd_q8", ctypes.c_uint8 * MAX_PER_TEAM),
        ("mem_enemy_src_mask", ctypes.c_uint16),
        ("mem_enemy_dead_mask", ctypes.c_uint16),
        ("k2_tick_death_mask", ctypes.c_uint16),
        ("comms_flags", ctypes.c_uint8),
        ("_pad_comms0", ctypes.c_uint8),
        ("site_know_age", ctypes.c_uint16 * 2),
        ("site_know_state", ctypes.c_uint8 * 2),
        ("site_quiet_ticks", ctypes.c_uint8 * 2),
        ("site_vis_age", (ctypes.c_uint8 * 9) * 2),
        ("last_hit_angle_q8", ctypes.c_uint8),
        ("last_hit_ttl", ctypes.c_uint8),
        ("death_alert_ttl", ctypes.c_uint8),
        ("he_charges", ctypes.c_uint8),
        ("_pad_comms1", ctypes.c_uint8 * 2),
    ]


class _TSSmoke(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("ttl", ctypes.c_uint16),
        ("team", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
    ]


class _TSSound(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("ttl", ctypes.c_uint16),
        ("team", ctypes.c_uint8),
        ("kind", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
        ("owner", ctypes.c_uint8),
    ]


class _TSPing(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("ttl", ctypes.c_uint16),
        ("team", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
    ]


class _TSFlash(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("ttl", ctypes.c_uint16),
        ("team", ctypes.c_uint8),
        ("bounces", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
        ("popped", ctypes.c_uint8),
        ("owner", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class _TSDroppedWeapon(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("weapon", ctypes.c_uint8),
        ("ammo", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
        ("reserve_ammo", ctypes.c_uint8),
    ]


class _TSTracer(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float),
        ("y0", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("hit_kind", ctypes.c_uint8),
        ("weapon", ctypes.c_uint8),
        ("team", ctypes.c_uint8),
        ("owner", ctypes.c_uint8),
    ]


class _TSCallPayload(ctypes.Structure):
    _fields_ = [
        ("anchor_x", ctypes.c_float),
        ("anchor_y", ctypes.c_float),
        ("sender_x", ctypes.c_float),
        ("sender_y", ctypes.c_float),
        ("age_ticks", ctypes.c_uint16),
        ("ttl", ctypes.c_uint16),
        ("kind", ctypes.c_uint8),
        ("payload", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("extra_hp_q8", ctypes.c_uint8),
    ]


class _TSPendingCall(ctypes.Structure):
    _fields_ = [
        ("call", _TSCallPayload),
        ("queued_tick", ctypes.c_uint16),
        ("expire_tick", ctypes.c_uint16),
        ("active", ctypes.c_uint8),
        ("priority", ctypes.c_uint8),
        ("air_ticks", ctypes.c_uint8),
        ("addressee", ctypes.c_uint8),
    ]


class _TSVoiceNet(ctypes.Structure):
    _fields_ = [
        ("active_call", _TSCallPayload),
        ("keyup_start_tick", ctypes.c_uint16),
        ("tx_active", ctypes.c_uint8),
        ("tx_rem_ticks", ctypes.c_uint8),
        ("tx_speaker", ctypes.c_uint8),
        ("tx_addressee", ctypes.c_uint8),
        ("tx_direct_done", ctypes.c_uint8),
        ("keyup_active", ctypes.c_uint8),
        ("keyup_mask", ctypes.c_uint32),
        ("_pad", ctypes.c_uint8 * 4),
    ]


class _TSRepeatEntry(ctypes.Structure):
    _fields_ = [
        ("tick", ctypes.c_uint16),
        ("subj_key", ctypes.c_uint16),
        ("kind", ctypes.c_uint8),
        ("count", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class _TSCommsState(ctypes.Structure):
    _fields_ = [
        ("nets", _TSVoiceNet * VOICE_MAX_NETS),
        ("pending", _TSPendingCall * MAX_AGENTS),
        ("caller_extra_pending", _TSPendingCall * VOICE_MAX_NETS),
        ("rx_calls", (_TSCallPayload * VOICE_MAX_RX_CALLS) * MAX_AGENTS),
        ("standing_cmd", _TSCallPayload * 2),
        ("voice_sounds", _TSSound * 2),
        ("death_seen_x", ctypes.c_float * MAX_AGENTS),
        ("death_seen_y", ctypes.c_float * MAX_AGENTS),
        ("death_seen_tick", ctypes.c_uint16 * MAX_AGENTS),
        ("last_delivered_tick", ctypes.c_uint16 * MAX_AGENTS),
        ("lockout_ticks", ctypes.c_uint8 * MAX_AGENTS),
        ("last_outcome", ctypes.c_uint8 * MAX_AGENTS),
        ("rx_call_count", ctypes.c_uint8 * MAX_AGENTS),
        ("dead_auto_queued", ctypes.c_uint8 * MAX_AGENTS),
        ("heard_x", (ctypes.c_float * VOICE_MAX_HEARD_TRACK) * MAX_AGENTS),
        ("heard_y", (ctypes.c_float * VOICE_MAX_HEARD_TRACK) * MAX_AGENTS),
        ("heard_tick", (ctypes.c_uint16 * VOICE_MAX_HEARD_TRACK) * MAX_AGENTS),
        ("heard_head", ctypes.c_uint8 * MAX_AGENTS),
        ("repeat_hist", (_TSRepeatEntry * VOICE_MAX_REPEAT_TRACK) * MAX_AGENTS),
        ("repeat_head", ctypes.c_uint8 * MAX_AGENTS),
        ("caller_idx", ctypes.c_uint8 * 2),
        ("_pad_caller", ctypes.c_uint8 * 2),
        ("human_seat_mask", ctypes.c_uint32),
        ("human_caller_optin_mask", ctypes.c_uint32),
        ("events", TSCommsEvent * MAX_COMMS_EVENTS),
        ("event_count", ctypes.c_uint8),
        ("event_overflow", ctypes.c_uint8),
        ("_pad_ce", ctypes.c_uint8 * 2),
        ("stats", TSCommsStats),
        ("_pad_tail", ctypes.c_uint8 * 8),
    ]


class _TSEnvRaw(ctypes.Structure):
    _fields_ = [
        ("spec", TSMutatorSpec),
        ("rng_state", ctypes.c_uint64 * 2),
        ("tiles", ctypes.c_uint8 * MAP_CELLS),
        ("door_hp", ctypes.c_uint8 * MAP_CELLS),
        ("site_a_x", ctypes.c_float),
        ("site_a_y", ctypes.c_float),
        ("site_a_r", ctypes.c_float),
        ("site_b_x", ctypes.c_float),
        ("site_b_y", ctypes.c_float),
        ("site_b_r", ctypes.c_float),
        ("site_a_prog", ctypes.c_float),
        ("site_b_prog", ctypes.c_float),
        ("defuse_prog", ctypes.c_float),
        ("armed_site", ctypes.c_uint8),
        ("done", ctypes.c_uint8),
        ("tick", ctypes.c_uint16),
        ("fuse_remaining", ctypes.c_uint16),
        ("n_agents", ctypes.c_uint8),
        ("map_dirty", ctypes.c_uint8),
        ("agents", _TSAgent * MAX_AGENTS),
        ("smokes", _TSSmoke * MAX_SMOKES),
        ("sounds", _TSSound * MAX_SOUNDS),
        ("pings", _TSPing * MAX_PINGS),
        ("flashes", _TSFlash * MAX_FLASHES),
        ("drops", _TSDroppedWeapon * MAX_DROPS),
        ("tracers", _TSTracer * MAX_TRACERS),
        ("tracer_count", ctypes.c_uint8),
        ("drop_head", ctypes.c_uint8),
        ("has_active_drops", ctypes.c_uint8),
        ("_pad_tr", ctypes.c_uint8),
        ("stats", TSEpisodeStats),
        ("hist_x", (ctypes.c_float * MAX_AGENTS) * 10),
        ("hist_y", (ctypes.c_float * MAX_AGENTS) * 10),
        ("hist_idx", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8 * 3),
        ("events", TSEvent * MAX_EVENTS),
        ("event_count", ctypes.c_uint8),
        ("event_overflow", ctypes.c_uint8),
        ("_pad_ev", ctypes.c_uint8 * 2),
        # Team Communication RFC v7 (ABI v4): K2 10-tick contact ring + K6 bomb coords & reserved beep slot
        ("hist_hp_q8", (ctypes.c_uint8 * MAX_AGENTS) * 10),
        ("hist_spd_q8", (ctypes.c_uint8 * MAX_AGENTS) * 10),
        ("k2_vis_ring", (ctypes.c_uint16 * MAX_AGENTS) * 10),
        ("k2_death_ring", (ctypes.c_uint16 * MAX_AGENTS) * 10),
        ("armed_x", ctypes.c_float),
        ("armed_y", ctypes.c_float),
        ("bomb_beep_sound", _TSSound),
        ("_pad_k6", ctypes.c_uint8 * 4),
        # Team Communication RFC v7 (ABI v5): K4/K5 voice net, callout state, comms events & stats
        ("comms", _TSCommsState),
    ]


# TSEnv inherits 64-byte alignment from TSMutatorSpec (__attribute__((aligned(64)))).
_TS_ENV_STRIDE = ((ctypes.sizeof(_TSEnvRaw) + 63) // 64) * 64

_LIB: ctypes.CDLL | None = None
_LIB_PATH = Path(__file__).resolve().parent / "libtactiswarm.so"


def load_lib() -> ctypes.CDLL:
    """Load libtactiswarm.so once, bind prototypes, and assert exact ABI struct sizes."""
    global _LIB
    if _LIB is not None:
        return _LIB

    if not _LIB_PATH.exists():
        raise FileNotFoundError(
            f"Shared library not found at {_LIB_PATH}. Run `make -C {_LIB_PATH.parent}` first."
        )

    lib = ctypes.CDLL(str(_LIB_PATH))

    # ABI version check
    if not hasattr(lib, "ts_abi_version"):
        raise RuntimeError(
            f"Shared library {_LIB_PATH} is missing ts_abi_version (expected ABI_VERSION={ABI_VERSION}). "
            f"Rebuild with `make -C {_LIB_PATH.parent}`."
        )
    lib.ts_abi_version.argtypes = []
    lib.ts_abi_version.restype = ctypes.c_int
    c_abi = int(lib.ts_abi_version())
    if c_abi != ABI_VERSION:
        raise RuntimeError(
            f"ABI version mismatch for {_LIB_PATH}: C={c_abi}, Python={ABI_VERSION}. "
            f"Rebuild with `make -C {_LIB_PATH.parent}`."
        )

    # Mutator helpers
    lib.ts_default_mutator.argtypes = [ctypes.POINTER(TSMutatorSpec), ctypes.c_uint32]
    lib.ts_default_mutator.restype = None

    lib.ts_preset_mutator.argtypes = [ctypes.POINTER(TSMutatorSpec), ctypes.c_int, ctypes.c_uint32]
    lib.ts_preset_mutator.restype = None

    # Map registry helpers
    lib.ts_num_maps.argtypes = []
    lib.ts_num_maps.restype = ctypes.c_int

    lib.ts_num_small_maps.argtypes = []
    lib.ts_num_small_maps.restype = ctypes.c_int

    if hasattr(lib, "ts_num_large_maps"):
        lib.ts_num_large_maps.argtypes = []
        lib.ts_num_large_maps.restype = ctypes.c_int

    if not hasattr(lib, "ts_num_custom_maps"):
        raise RuntimeError(
            f"Shared library {_LIB_PATH} is missing ts_num_custom_maps. "
            f"Rebuild with `make -C {_LIB_PATH.parent}`."
        )
    lib.ts_num_custom_maps.argtypes = []
    lib.ts_num_custom_maps.restype = ctypes.c_int
    c_custom_maps = int(lib.ts_num_custom_maps())
    if c_custom_maps != NUM_CUSTOM_MAPS:
        raise RuntimeError(
            f"Custom map count mismatch for {_LIB_PATH}: C={c_custom_maps}, "
            f"Python={NUM_CUSTOM_MAPS}. Rebuild with `make -C {_LIB_PATH.parent}`."
        )

    if hasattr(lib, "ts_map_dim"):
        lib.ts_map_dim.argtypes = [ctypes.c_uint8]
        lib.ts_map_dim.restype = ctypes.c_int

    if hasattr(lib, "ts_map_max_ticks"):
        lib.ts_map_max_ticks.argtypes = [ctypes.c_uint8]
        lib.ts_map_max_ticks.restype = ctypes.c_uint16

    lib.ts_resolve_map_id.argtypes = [ctypes.POINTER(TSMutatorSpec)]
    lib.ts_resolve_map_id.restype = ctypes.c_uint8

    # Batch lifecycle
    lib.ts_batch_create.argtypes = [ctypes.c_int]
    lib.ts_batch_create.restype = ctypes.c_void_p

    lib.ts_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.ts_batch_destroy.restype = None

    # OpenMP per-call thread control
    lib.ts_set_num_threads.argtypes = [ctypes.c_int]
    lib.ts_set_num_threads.restype = None

    lib.ts_get_max_threads.argtypes = []
    lib.ts_get_max_threads.restype = ctypes.c_int

    # Reset / step / observe
    lib.ts_batch_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(TSMutatorSpec),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_reset.restype = None

    lib.ts_batch_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint8,
    ]
    lib.ts_batch_step.restype = None

    lib.ts_batch_step_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint8,
    ]
    lib.ts_batch_step_ex.restype = None

    lib.ts_batch_step_ex2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint8,
    ]
    lib.ts_batch_step_ex2.restype = None

    lib.ts_batch_compute_reload_mask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_compute_reload_mask.restype = None

    lib.ts_batch_compute_callout_mask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_compute_callout_mask.restype = None

    lib.ts_batch_observe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_observe.restype = None

    lib.ts_batch_observe_masked.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_observe_masked.restype = None

    # Inspection helpers
    lib.ts_get_render_snapshot.argtypes = [ctypes.c_void_p, ctypes.POINTER(TSRenderSnapshot)]
    lib.ts_get_render_snapshot.restype = None

    lib.ts_get_map_tiles.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.ts_get_map_tiles.restype = None

    lib.ts_batch_get_map_tiles.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_get_map_tiles.restype = None

    lib.ts_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(TSEpisodeStats)]
    lib.ts_get_stats.restype = None

    lib.ts_request_manual_reload.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ts_request_manual_reload.restype = None

    lib.ts_request_vault.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ts_request_vault.restype = None

    lib.ts_set_manual_crouch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8]
    lib.ts_set_manual_crouch.restype = None

    lib.ts_set_manual_posture.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8]
    lib.ts_set_manual_posture.restype = None

    lib.ts_request_weapon_swap.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ts_request_weapon_swap.restype = None

    # ABI sizeof checks
    lib.ts_sizeof_mutator_spec.argtypes = []
    lib.ts_sizeof_mutator_spec.restype = ctypes.c_int

    lib.ts_sizeof_render_snapshot.argtypes = []
    lib.ts_sizeof_render_snapshot.restype = ctypes.c_int

    lib.ts_sizeof_episode_stats.argtypes = []
    lib.ts_sizeof_episode_stats.restype = ctypes.c_int

    lib.ts_sizeof_env.argtypes = []
    lib.ts_sizeof_env.restype = ctypes.c_int

    lib.ts_sizeof_event.argtypes = []
    lib.ts_sizeof_event.restype = ctypes.c_int

    lib.ts_sizeof_comms_event.argtypes = []
    lib.ts_sizeof_comms_event.restype = ctypes.c_int

    lib.ts_sizeof_comms_stats.argtypes = []
    lib.ts_sizeof_comms_stats.restype = ctypes.c_int

    # Phase 2: CTDE event export + bit-exact LDCB snapshot/restore
    lib.ts_batch_get_events.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_get_events.restype = None

    lib.ts_batch_get_comms_events.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_get_comms_events.restype = None

    lib.ts_batch_get_comms_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(TSCommsStats),
    ]
    lib.ts_batch_get_comms_stats.restype = None

    lib.ts_set_human_caller_seat.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.ts_set_human_caller_seat.restype = None
    lib.ts_batch_get_agent_posture.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_get_agent_posture.restype = None
    lib.ts_batch_get_auto_posture_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_get_auto_posture_flags.restype = None
    lib.ts_get_env_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
    lib.ts_get_env_state.restype = ctypes.c_int
    lib.ts_set_env_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
    lib.ts_set_env_state.restype = ctypes.c_int

    # Phase 3 Slice 3B: retake snapshot helpers, targeted observe & sidecar geodesic BFS
    lib.ts_reseed_env_rng.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.ts_reseed_env_rng.restype = ctypes.c_int

    lib.ts_prepare_retake_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.ts_prepare_retake_state.restype = ctypes.c_int

    lib.ts_get_env_spec.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(TSMutatorSpec)]
    lib.ts_get_env_spec.restype = ctypes.c_int

    lib.ts_observe_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_observe_env.restype = None

    lib.ts_compute_site_bfs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_compute_site_bfs.restype = ctypes.c_int

    lib.ts_batch_compute_site_bfs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_compute_site_bfs.restype = None

    lib.ts_batch_query_site_bfs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_query_site_bfs.restype = None

    lib.ts_compute_static_nav_cache.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_compute_static_nav_cache.restype = ctypes.c_int

    lib.ts_batch_compute_static_nav_cache.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_compute_static_nav_cache.restype = None

    lib.ts_batch_compute_nav_obs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_compute_nav_obs.restype = None

    lib.ts_batch_compute_critic_map_feats.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_compute_critic_map_feats.restype = None

    lib.ts_batch_compute_rollout_extras.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_compute_rollout_extras.restype = None

    lib.ts_batch_compute_rollout_extras_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.ts_batch_compute_rollout_extras_v2.restype = None

    lib.ts_batch_compute_multimodal_obs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ts_batch_compute_multimodal_obs.restype = None

    # Spatial R4: Honest-View Geometric SLAM Ledger & 16-Region Nav Cache BFS
    lib.ts_batch_update_slam_ledger.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_batch_update_slam_ledger.restype = None

    lib.ts_reset_slam_ledger_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_reset_slam_ledger_env.restype = None

    lib.ts_bilinear_stencil_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_bilinear_stencil_sample.restype = None

    lib.ts_spatial_mem_step_write_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_spatial_mem_step_write_cpu.restype = None

    lib.ts_spatial_mem_step_write_cpu_scaled.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ts_spatial_mem_step_write_cpu_scaled.restype = None

    lib.ts_spatial_mem_read_actor_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_spatial_mem_read_actor_cpu.restype = ctypes.c_int

    lib.ts_spatial_mem_write_actor_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_spatial_mem_write_actor_cpu.restype = ctypes.c_int

    lib.ts_revisit_mem_step_write_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_revisit_mem_step_write_cpu.restype = ctypes.c_int

    lib.ts_revisit_mem_read_actor_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_revisit_mem_read_actor_cpu.restype = ctypes.c_int

    lib.ts_revisit_mem_step_encode_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_revisit_mem_step_encode_cpu.restype = ctypes.c_int

    lib.ts_fast_fire_ctx_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_fast_fire_ctx_cpu.restype = ctypes.c_int

    lib.ts_fast_aim_scorer_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_fast_aim_scorer_cpu.restype = ctypes.c_int

    lib.ts_fast_augment_tokens_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_fast_augment_tokens_cpu.restype = ctypes.c_int

    lib.ts_fast_encode_rays_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_fast_encode_rays_cpu.restype = ctypes.c_int

    lib.ts_fast_split_nav_obs_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_fast_split_nav_obs_cpu.restype = ctypes.c_int

    lib.ts_grid_prop_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_grid_prop_cpu.restype = ctypes.c_int

    lib.ts_proprio_slip_skip_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_proprio_slip_skip_cpu.restype = ctypes.c_int

    lib.ts_horizon_pyramid_bottleneck_cpu.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_horizon_pyramid_bottleneck_cpu.restype = ctypes.c_int

    c_spec = lib.ts_sizeof_mutator_spec()
    py_spec = ctypes.sizeof(TSMutatorSpec)
    if c_spec != py_spec or c_spec != 64:
        raise RuntimeError(f"ABI mismatch for TSMutatorSpec: C={c_spec}, Python={py_spec}, expected=64")

    c_snap = lib.ts_sizeof_render_snapshot()
    py_snap = ctypes.sizeof(TSRenderSnapshot)
    if c_snap != py_snap:
        raise RuntimeError(f"ABI mismatch for TSRenderSnapshot: C={c_snap}, Python={py_snap}")

    c_stats = lib.ts_sizeof_episode_stats()
    py_stats = ctypes.sizeof(TSEpisodeStats)
    if c_stats != py_stats:
        raise RuntimeError(f"ABI mismatch for TSEpisodeStats: C={c_stats}, Python={py_stats}")

    c_ev = lib.ts_sizeof_event()
    if c_ev != ctypes.sizeof(TSEvent) or c_ev != EVENT_DTYPE.itemsize:
        raise RuntimeError(f"ABI mismatch for TSEvent: C={c_ev}, Python={ctypes.sizeof(TSEvent)}")

    c_cev = lib.ts_sizeof_comms_event()
    if c_cev != ctypes.sizeof(TSCommsEvent) or c_cev != COMMS_EVENT_DTYPE.itemsize:
        raise RuntimeError(f"ABI mismatch for TSCommsEvent: C={c_cev}, Python={ctypes.sizeof(TSCommsEvent)}")

    c_cst = lib.ts_sizeof_comms_stats()
    if c_cst != ctypes.sizeof(TSCommsStats):
        raise RuntimeError(f"ABI mismatch for TSCommsStats: C={c_cst}, Python={ctypes.sizeof(TSCommsStats)}")

    c_env = lib.ts_sizeof_env()
    if c_env != _TS_ENV_STRIDE:
        raise RuntimeError(f"ABI mismatch for TSEnv stride: C={c_env}, Python={_TS_ENV_STRIDE}")

    _LIB = lib
    return lib


def ts_set_num_threads(n_threads: int) -> None:
    """Set per-call OpenMP thread count for C99 batch loops (0 = auto/default; no global libgomp mutation)."""
    load_lib().ts_set_num_threads(ctypes.c_int(int(n_threads)))


def ts_get_max_threads() -> int:
    """Return effective OpenMP thread count for C99 batch loops."""
    return int(load_lib().ts_get_max_threads())


def _aligned_mutator_spec() -> TSMutatorSpec:
    """Allocate a single 64-byte-aligned TSMutatorSpec matching C alignof(TSMutatorSpec) == 64."""
    sz = ctypes.sizeof(TSMutatorSpec)
    buf = np.zeros(sz + 63, dtype=np.uint8)
    off = (-int(buf.ctypes.data)) & 63
    return TSMutatorSpec.from_buffer(buf, off)


def _aligned_mutator_spec_array(n: int) -> tuple[np.ndarray, Any]:
    """Allocate a 64-byte-aligned ctypes array of n TSMutatorSpec structs (caller retains backing buf)."""
    sz = ctypes.sizeof(TSMutatorSpec)
    buf = np.zeros(sz * n + 63, dtype=np.uint8)
    off = (-int(buf.ctypes.data)) & 63
    return buf, (TSMutatorSpec * n).from_buffer(buf, off)


def default_mutator(
    map_seed: int = 0,
    map_id: int = 0,
    map_select: int = 0,
    map_flags: int = 0,
) -> TSMutatorSpec:
    """Return a default TSMutatorSpec populated by the C99 core."""
    lib = load_lib()
    spec = _aligned_mutator_spec()
    lib.ts_default_mutator(ctypes.byref(spec), ctypes.c_uint32(map_seed))
    spec.map_id = int(map_id) & 0xFF
    spec.map_select = int(map_select) & 0xFF
    spec.map_flags = int(map_flags) & 0xFFFF
    if spec.max_ticks == 0 and spec.map_select == 0:
        spec.max_ticks = default_max_ticks(spec.map_id)
    return spec


def preset_mutator(
    preset_id: int = 0,
    map_seed: int = 0,
    map_id: int = 0,
    map_select: int = 0,
    map_flags: int = 0,
    **overrides: Any,
) -> TSMutatorSpec:
    """Return a preset TSMutatorSpec with optional field overrides."""
    lib = load_lib()
    spec = _aligned_mutator_spec()
    lib.ts_preset_mutator(ctypes.byref(spec), ctypes.c_int(preset_id), ctypes.c_uint32(map_seed))
    spec.map_id = int(map_id) & 0xFF
    spec.map_select = int(map_select) & 0xFF
    spec.map_flags = int(map_flags) & 0xFFFF
    for k, v in overrides.items():
        if k == "bullet_speed_mult":
            continue
        if not hasattr(spec, k):
            raise AttributeError(f"TSMutatorSpec has no field {k!r}")
        setattr(spec, k, v)
    if "max_ticks" not in overrides and spec.max_ticks == 0 and spec.map_select == 0:
        spec.max_ticks = default_max_ticks(spec.map_id)
    return spec


def resolve_map_id(spec: TSMutatorSpec) -> int:
    """Resolve the active map_id (0..NUM_MAPS-1) deterministically via the C99 core."""
    if (ctypes.addressof(spec) & 63) != 0:
        aligned = _aligned_mutator_spec()
        ctypes.memmove(ctypes.byref(aligned), ctypes.byref(spec), ctypes.sizeof(TSMutatorSpec))
        spec = aligned
    return int(load_lib().ts_resolve_map_id(ctypes.byref(spec)))


def clone_mutator(spec: TSMutatorSpec) -> TSMutatorSpec:
    """Create a deep byte-exact copy of a TSMutatorSpec."""
    copy = _aligned_mutator_spec()
    ctypes.memmove(ctypes.byref(copy), ctypes.byref(spec), ctypes.sizeof(TSMutatorSpec))
    return copy


def _f32_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_float]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u8_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_uint8]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _u64_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_uint64]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


class TactiSwarmVecEnv:
    """Zero-copy NumPy vectorized environment backed by OpenMP C99 libtactiswarm.so."""

    def __init__(
        self,
        n_envs: int = 1,
        preset_id: int = 0,
        map_seed: int = 0,
        seed: int = 42,
        auto_reset: bool = True,
        spec: TSMutatorSpec | None = None,
        specs: Sequence[TSMutatorSpec] | None = None,
        map_id: int = 0,
        map_select: int = 0,
        include_nav_obs: bool = False,
        include_audio_obs: bool = False,
        include_vis_obs: bool = False,
        include_slam_obs: bool = False,
        include_callout_mask: bool = False,
        vis_refresh_stride: int = 1,
    ) -> None:
        if n_envs <= 0:
            raise ValueError(f"n_envs must be positive, got {n_envs}")

        self._lib = load_lib()
        self.n_envs = int(n_envs)
        self.auto_reset = bool(auto_reset)
        self.include_nav_obs = bool(include_nav_obs)
        self.include_audio_obs = bool(include_audio_obs)
        self.include_vis_obs = bool(include_vis_obs)
        self.include_slam_obs = bool(include_slam_obs)
        self.include_callout_mask = bool(include_callout_mask)
        # Pixel stagger (CT-4): ``reset`` / ``step`` render only the frames ``act`` reads this tick.
        # ``_vis_tick`` mirrors the agent's ``vis_tick`` (ticks since episode start); ``_vis_team_size``
        # is the team size each env was last reset with (auto-reset keeps it).
        self.vis_refresh_stride = 1
        self.set_vis_refresh_stride(vis_refresh_stride)
        self._vis_tick = np.zeros((self.n_envs,), dtype=np.int64)
        self._vis_team_size = np.zeros((self.n_envs,), dtype=np.int64)
        self._defer_nav_obs = False
        self._base_seed = int(seed)
        self._reset_counter = 0

        ptr = self._lib.ts_batch_create(self.n_envs)
        if not ptr:
            raise MemoryError(f"ts_batch_create({self.n_envs}) failed")
        self._envs: int | None = int(ptr)

        # Per-env 64-byte-aligned TSMutatorSpec C arrays: live active _specs vs staged _pending_specs
        self._specs_array_type = TSMutatorSpec * self.n_envs
        self._specs_buf, self._specs = _aligned_mutator_spec_array(self.n_envs)
        self._pending_specs_buf, self._pending_specs = _aligned_mutator_spec_array(self.n_envs)
        self._pending_dirty = np.zeros((self.n_envs,), dtype=np.uint8)
        if specs is not None:
            self.set_mutators(specs)
        elif spec is not None:
            self.set_mutators(spec)
        else:
            default_spec = preset_mutator(
                preset_id=preset_id,
                map_seed=map_seed,
                map_id=map_id,
                map_select=map_select,
            )
            self.set_mutators(default_spec)
        self._commit_pending_specs(None)
        self._vis_team_size[:] = [int(sp.team_size) for sp in self._specs]
        self._env_dims = np.full((self.n_envs,), OBS_POS_SCALE, dtype=np.float32)
        self._sync_env_dims()

        # Contiguous C-order observation & reward buffers
        self.self_obs = np.zeros((self.n_envs, MAX_AGENTS, SELF_OBS_DIM), dtype=np.float32)
        self.ray_obs = np.zeros((self.n_envs, MAX_AGENTS, NUM_RAYS, RAY_FEAT_DIM), dtype=np.float32)
        self.tokens = np.zeros((self.n_envs, MAX_AGENTS, MAX_TOKENS, TOKEN_DIM), dtype=np.float32)
        self.token_mask = np.zeros((self.n_envs, MAX_AGENTS, MAX_TOKENS), dtype=np.uint8)
        self.rule_card = np.zeros((self.n_envs, RULE_CARD_DIM), dtype=np.float32)
        self.global_state = np.zeros((self.n_envs, GLOBAL_STATE_DIM), dtype=np.float32)
        self.rewards = np.zeros((self.n_envs, MAX_AGENTS, NUM_REW_COMPS), dtype=np.float32)
        self.dones = np.zeros((self.n_envs,), dtype=np.uint8)

        # Reusable action scratch buffers (for padding active n_agents -> MAX_AGENTS)
        self._move_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._aim_buf = np.full((self.n_envs, MAX_AGENTS), AIM_IDX_ZERO, dtype=np.uint8)
        self._act_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._callout_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._posture_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._reload_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._reload_mask_buf = np.zeros((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        self._callout_mask: np.ndarray | None = None

        # Phase 2 per-tick event export buffers ([n_envs, MAX_EVENTS] structured + counts)
        self.events = np.zeros((self.n_envs, MAX_EVENTS), dtype=EVENT_DTYPE)
        self.event_counts = np.zeros((self.n_envs,), dtype=np.uint8)
        self.comms_events = np.zeros((self.n_envs, MAX_COMMS_EVENTS), dtype=COMMS_EVENT_DTYPE)
        self.comms_event_counts = np.zeros((self.n_envs,), dtype=np.uint8)

        # Phase 3 Slice 3B + Tier 2A / Phase 4 Slice 4.1 lazy out-of-TSEnv sidecar buffers
        self._site_bfs: np.ndarray | None = None
        self._static_tiles: np.ndarray | None = None
        self._site_bfs_dirty = np.ones((self.n_envs,), dtype=np.uint8)
        self._static_tiles_dirty = np.ones((self.n_envs,), dtype=np.uint8)
        self._any_bfs_dirty: bool = True
        self._any_static_tiles_dirty: bool = True
        self._static_tiles_version: int = 0
        self._static_tiles_gen = np.zeros((self.n_envs,), dtype=np.int64)
        self._site_radii: np.ndarray | None = None
        self._site_radii_dirty = np.ones((self.n_envs,), dtype=np.uint8)
        self._match_brief_base: np.ndarray | None = None
        self._match_brief_dirty = np.ones((self.n_envs,), dtype=np.uint8)
        self._bfs_dist_a = np.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=np.uint8)
        self._bfs_dist_b = np.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=np.uint8)
        self._bfs_armed_dist = np.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=np.uint8)
        self._nav_obs: np.ndarray | None = None
        self._critic_map_feats: np.ndarray | None = None
        self._audio_obs: np.ndarray | None = None
        self._vis_obs: np.ndarray | None = None

        # Spatial R4a lazy out-of-TSEnv sidecar buffer (SLAM ledger)
        self._slam_obs: np.ndarray | None = None
        self._slam_ones: np.ndarray | None = None

        if self.include_slam_obs:
            self._ensure_slam_buffers()

        self._obs_view = BatchObs(
            self_obs=self.self_obs,
            ray_obs=self.ray_obs,
            tokens=self.tokens,
            token_mask=self.token_mask,
            rule_card=self.rule_card,
            global_state=self.global_state,
            nav_obs=None,
            audio_obs=None,
            vis_obs=None,
            slam_obs=self._slam_obs if self.include_slam_obs else None,
            env_dims=self._env_dims,
        )

    def enable_multimodal_obs(
        self,
        *,
        audio: bool | None = None,
        vis: bool | None = None,
    ) -> None:
        """Toggle opt-in Honest-View audio (2x32) and/or visual (64x64x3 patch-major) observations."""
        if audio is not None:
            self.include_audio_obs = bool(audio)
        if vis is not None:
            self.include_vis_obs = bool(vis)
        if not self.include_audio_obs:
            self._obs_view.audio_obs = None
        if not self.include_vis_obs:
            self._obs_view.vis_obs = None
        if self._envs is not None and (self.include_audio_obs or self.include_vis_obs):
            self._refresh_multimodal_view()

    def _refresh_multimodal_view(
        self,
        vis_agent_mask: np.ndarray | None = None,
    ) -> None:
        if not self.include_audio_obs and not self.include_vis_obs:
            return
        vis_out, aud_out = self.compute_multimodal_obs(
            need_vis=self.include_vis_obs,
            need_audio=self.include_audio_obs,
            vis_agent_mask=vis_agent_mask,
        )
        self._obs_view.vis_obs = vis_out if self.include_vis_obs else None
        self._obs_view.audio_obs = aud_out if self.include_audio_obs else None

    def set_vis_refresh_stride(self, stride: int) -> None:
        """Render each agent's visual crop only on its pixel-stagger tick (``1`` renders every tick).

        With ``stride > 1``, ``reset`` and ``step`` render agent ``i`` of env ``e`` only when
        ``(i % team_size) % stride == tick % stride``, where ``tick`` counts steps since that env's
        last reset. This is the refresh rule of ``TactiSwarmAgent.act`` for ``visual_refresh_stride
        == stride`` when the agent's streams are the env's active agents in order (team 0 then team 1,
        so the batch is a multiple of ``team_size``, not padded to ``MAX_AGENTS``), ``act`` gets
        ``team_size``, and the agent state is reset whenever the env is (``reset``, auto-reset,
        ``set_env_state``, ``prepare_retake_state``). Rows not due keep their previous frame, which
        ``act`` does not read. ``observe`` / ``observe_env`` always render every agent. Audio
        envelopes are computed for every agent on every tick either way.
        """
        s = int(stride)
        if s < 1:
            raise ValueError(f"vis_refresh_stride must be >= 1, got {stride}")
        self.vis_refresh_stride = s

    def vis_due_mask(self, ticks: np.ndarray | None = None) -> np.ndarray | None:
        """Pixel-stagger render mask ``[n_envs, MAX_AGENTS]`` uint8 that ``reset`` / ``step`` pass on.

        ``None`` when ``vis_refresh_stride == 1`` (render all). ``ticks`` ``(n_envs,)`` overrides the
        env's own per-env tick counter. Agent rows past ``2 * team_size`` are due on tick 0 only, so
        the rasterizer zeroes any frame a larger team left there when the env was reset.
        """
        s = self.vis_refresh_stride
        if s <= 1:
            return None
        t = self._vis_tick if ticks is None else np.asarray(ticks, dtype=np.int64)
        if t.shape != (self.n_envs,):
            raise ValueError(f"ticks must have shape ({self.n_envs},), got {t.shape}")
        ts = np.clip(self._vis_team_size, 1, MAX_PER_TEAM)[:, None]  # as the C sanitize_spec clamps it
        idx = np.arange(MAX_AGENTS, dtype=np.int64)[None, :]
        in_team = idx < 2 * ts
        due = in_team & (((idx % ts) % s) == (t % s)[:, None])
        due |= ~in_team & (t == 0)[:, None]
        return due.view(np.uint8)

    def _staggered_vis_mask(self) -> np.ndarray | None:
        return self.vis_due_mask() if self.include_vis_obs else None

    def enable_nav_obs(self, enabled: bool = True, *, defer: bool = False) -> None:
        """Toggle automatic population of ``BatchObs.nav_obs`` on reset/observe/step.

        When ``defer=True``, callers compute ``nav_obs`` alongside ``critic_map_feats``
        and ``armed_geo_dist`` in a single fused OpenMP pass via ``compute_rollout_extras()``.
        """
        self.include_nav_obs = bool(enabled)
        self._defer_nav_obs = bool(enabled and defer)
        if not self.include_nav_obs or self._defer_nav_obs:
            self._obs_view.nav_obs = None
        elif self._envs is not None:
            self._obs_view.nav_obs = self.compute_nav_obs()

    def _ensure_slam_buffers(self) -> np.ndarray:
        if self._slam_obs is None:
            self._slam_obs = np.zeros(
                (self.n_envs, MAX_AGENTS, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                dtype=np.float32,
            )
            self._slam_ones = np.ones((self.n_envs,), dtype=np.uint8)
        return self._slam_obs

    def enable_slam_obs(self, enabled: bool = True) -> None:
        """Toggle opt-in Honest-View 16x16x3 geometric SLAM ledger population on reset/step."""
        was_enabled = self.include_slam_obs
        self.include_slam_obs = bool(enabled)
        if not self.include_slam_obs:
            self._obs_view.slam_obs = None
            return
        slam = self._ensure_slam_buffers()
        self._obs_view.slam_obs = slam
        if not was_enabled and self._envs is not None:
            assert self._slam_ones is not None
            null_u8 = ctypes.POINTER(ctypes.c_uint8)()
            self._lib.ts_batch_update_slam_ledger(
                ctypes.c_void_p(self._envs),
                self.n_envs,
                _u8_ptr(self._slam_ones),
                null_u8,
                _f32_ptr(slam),
            )

    def wipe_slam_ledger(self, env_mask: Any = None, agent_mask: Any = None) -> None:
        """Zero selected ``[e, i, :, :, :]`` SLAM ledger slots without re-stamping."""
        if self._slam_obs is None:
            return
        if env_mask is None and agent_mask is None:
            self._slam_obs.fill(0.0)
            return
        e_bool: np.ndarray | None = None
        if env_mask is not None:
            raw_e = env_mask.detach().cpu().numpy() if hasattr(env_mask, "detach") else np.asarray(env_mask)
            if raw_e.shape != (self.n_envs,):
                raise ValueError(f"env_mask must have shape ({self.n_envs},), got {raw_e.shape}")
            e_bool = np.asarray(raw_e != 0, dtype=np.bool_)
        a_bool: np.ndarray | None = None
        if agent_mask is not None:
            raw_a = agent_mask.detach().cpu().numpy() if hasattr(agent_mask, "detach") else np.asarray(agent_mask)
            if raw_a.shape not in ((MAX_AGENTS,), (self.n_envs, MAX_AGENTS)):
                raise ValueError(
                    f"agent_mask must have shape ({MAX_AGENTS},) or ({self.n_envs}, {MAX_AGENTS}), got {raw_a.shape}"
                )
            a_bool = np.asarray(raw_a != 0, dtype=np.bool_)
        if e_bool is not None and a_bool is None:
            self._slam_obs[e_bool] = 0.0
        elif e_bool is None and a_bool is not None:
            if a_bool.ndim == 1:
                self._slam_obs[:, a_bool] = 0.0
            else:
                self._slam_obs[a_bool] = 0.0
        else:
            assert e_bool is not None and a_bool is not None
            sel = (
                (e_bool[:, np.newaxis] & a_bool[np.newaxis, :])
                if a_bool.ndim == 1
                else (e_bool[:, np.newaxis] & a_bool)
            )
            self._slam_obs[sel] = 0.0

    @property
    def team_size(self) -> int:
        return int(self._specs[0].team_size)

    @property
    def n_agents(self) -> int:
        return 2 * self.team_size

    @property
    def env_dims(self) -> np.ndarray:
        """Per-environment logical map dimension in meters, shape ``[n_envs]`` float32 (do not mutate)."""
        return self._env_dims

    def _ensure_open(self) -> int:
        if self._envs is None:
            raise RuntimeError("TactiSwarmVecEnv is already closed")
        return self._envs

    def _env_ptr(self, env_idx: int) -> ctypes.c_void_p:
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        return ctypes.c_void_p(base + env_idx * _TS_ENV_STRIDE)

    def _sync_env_dims(self, mask: np.ndarray | None = None) -> None:
        if mask is None:
            for i in range(self.n_envs):
                self._env_dims[i] = float(map_dims(resolve_map_id(self._specs[i]))[0])
            return
        for i_nz in np.flatnonzero(mask):
            idx = int(i_nz)
            self._env_dims[idx] = float(map_dims(resolve_map_id(self._specs[idx]))[0])

    def _stage_mutators(
        self,
        specs: TSMutatorSpec | Sequence[TSMutatorSpec],
        mask: np.ndarray | None = None,
    ) -> None:
        """Stage mutator specs into ``_pending_specs`` without modifying live ``_specs``."""
        if isinstance(specs, TSMutatorSpec):
            targets = range(self.n_envs) if mask is None else np.flatnonzero(mask)
            for i in targets:
                idx = int(i)
                ctypes.memmove(
                    ctypes.byref(self._pending_specs[idx]),
                    ctypes.byref(specs),
                    ctypes.sizeof(TSMutatorSpec),
                )
                self._pending_dirty[idx] = 1
        else:
            if len(specs) != self.n_envs:
                raise ValueError(f"Expected {self.n_envs} mutator specs, got {len(specs)}")
            targets = range(self.n_envs) if mask is None else np.flatnonzero(mask)
            for i in targets:
                idx = int(i)
                ctypes.memmove(
                    ctypes.byref(self._pending_specs[idx]),
                    ctypes.byref(specs[idx]),
                    ctypes.sizeof(TSMutatorSpec),
                )
                self._pending_dirty[idx] = 1

    def _commit_pending_specs(self, mask: np.ndarray | None = None) -> None:
        """Copy dirty staged specs into active ``_specs`` for slots being reset."""
        if not bool(self._pending_dirty.any()):
            return
        dirty = (
            self._pending_dirty != 0
            if mask is None
            else ((self._pending_dirty != 0) & (mask != 0))
        )
        for i in np.flatnonzero(dirty):
            idx = int(i)
            ctypes.memmove(
                ctypes.byref(self._specs[idx]),
                ctypes.byref(self._pending_specs[idx]),
                ctypes.sizeof(TSMutatorSpec),
            )
            self._pending_dirty[idx] = 0

    def set_mutators(self, specs: TSMutatorSpec | Sequence[TSMutatorSpec]) -> None:
        """Stage per-environment mutator specs (takes effect on each env's next reset)."""
        self._stage_mutators(specs, None)

    def _normalize_mask(self, mask: Any, name: str) -> np.ndarray:
        """Validate shape (n_envs,) and return a contiguous uint8 mask without wraparound."""
        arr = np.asarray(mask)
        if arr.shape != (self.n_envs,):
            raise ValueError(f"{name} must have shape ({self.n_envs},), got {arr.shape}")
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr)
        if arr.dtype == np.bool_:
            return np.ascontiguousarray(arr).view(np.uint8)
        return np.ascontiguousarray(arr != 0, dtype=np.uint8)

    def reset(
        self,
        seeds: np.ndarray | Sequence[int] | int | None = None,
        reset_mask: np.ndarray | Sequence[bool | int] | None = None,
        specs: TSMutatorSpec | Sequence[TSMutatorSpec] | None = None,
    ) -> BatchObs:
        """Reset all (or masked) environments and return BatchObs.

        When ``reset_mask`` is provided, only slots with ``reset_mask[i] != 0`` are reset
        and re-observed; unmasked observation slots are left untouched in-place.
        """
        base = self._ensure_open()

        mask_arr: np.ndarray | None = None
        if reset_mask is not None:
            mask_arr = self._normalize_mask(reset_mask, "reset_mask")

        seed_arr: np.ndarray | None = None
        if seeds is not None and not isinstance(seeds, (int, np.integer)):
            seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
            if seed_arr.shape != (self.n_envs,):
                raise ValueError(f"seeds must have shape ({self.n_envs},), got {seed_arr.shape}")

        if specs is not None:
            self._stage_mutators(specs, mask_arr)

        s0: int | None = None
        if seeds is None:
            s0 = self._base_seed + self._reset_counter * self.n_envs
            self._reset_counter += 1
        elif isinstance(seeds, (int, np.integer)):
            s0 = int(seeds)

        if mask_arr is not None and not mask_arr.any():
            return self._obs_view

        self._commit_pending_specs(mask_arr)

        if seed_arr is None:
            assert s0 is not None
            seed_arr = np.arange(s0, s0 + self.n_envs, dtype=np.uint64)

        mask_ptr = _u8_ptr(mask_arr) if mask_arr is not None else ctypes.POINTER(ctypes.c_uint8)()

        self._lib.ts_batch_reset(
            ctypes.c_void_p(base),
            self.n_envs,
            self._specs,
            _u64_ptr(seed_arr),
            mask_ptr,
        )
        reset_rows = slice(None) if mask_arr is None else (mask_arr != 0)
        self._vis_tick[reset_rows] = 0
        self._vis_team_size[reset_rows] = np.array(
            [int(sp.team_size) for sp in self._specs], dtype=np.int64
        )[reset_rows]
        if mask_arr is None:
            self._sync_env_dims()
            self._site_bfs_dirty.fill(1)
            self._static_tiles_dirty.fill(1)
            self._any_bfs_dirty = True
            self._any_static_tiles_dirty = True
            self.invalidate_static_blueprint_cache()
            if self.include_slam_obs:
                slam = self._ensure_slam_buffers()
                assert self._slam_ones is not None
                null_u8 = ctypes.POINTER(ctypes.c_uint8)()
                self._lib.ts_batch_update_slam_ledger(
                    ctypes.c_void_p(base),
                    self.n_envs,
                    _u8_ptr(self._slam_ones),
                    null_u8,
                    _f32_ptr(slam),
                )
                self._obs_view.slam_obs = slam
            return self._observe_all(self._staggered_vis_mask())

        m_nz = mask_arr != 0
        self._sync_env_dims(m_nz)
        self._site_bfs_dirty[m_nz] = 1
        self._static_tiles_dirty[m_nz] = 1
        self._any_bfs_dirty = True
        self._any_static_tiles_dirty = True
        self.invalidate_static_blueprint_cache(m_nz)
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            self._lib.ts_batch_update_slam_ledger(
                ctypes.c_void_p(base),
                self.n_envs,
                _u8_ptr(mask_arr),
                _u8_ptr(mask_arr),
                _f32_ptr(slam),
            )
            self._obs_view.slam_obs = slam
        vis_mask = self._staggered_vis_mask()
        if vis_mask is not None:
            vis_mask[~m_nz] = 0  # envs not reset keep their frames untouched
        return self._observe_masked(mask_arr, vis_mask)

    def _observe_masked(
        self, mask_arr: np.ndarray, vis_agent_mask: np.ndarray | None = None
    ) -> BatchObs:
        base = self._ensure_open()
        self._lib.ts_batch_observe_masked(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(mask_arr),
            _f32_ptr(self.self_obs),
            _f32_ptr(self.ray_obs),
            _f32_ptr(self.tokens),
            _u8_ptr(self.token_mask),
            _f32_ptr(self.rule_card),
            _f32_ptr(self.global_state),
        )
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view(vis_agent_mask)
        self._refresh_callout_mask_view()
        return self._obs_view

    def observe(self, observe_mask: np.ndarray | Sequence[bool | int] | None = None) -> BatchObs:
        """Recompute observations for all (or masked) environments without advancing physics.

        When ``observe_mask`` is provided, only slots with ``observe_mask[i] != 0`` are
        recomputed; unmasked slots are left untouched in-place.
        """
        self._ensure_open()
        if observe_mask is not None:
            mask_arr = self._normalize_mask(observe_mask, "observe_mask")
            if not mask_arr.any():
                return self._obs_view
            return self._observe_masked(mask_arr)
        return self._observe_all()

    def _observe_all(self, vis_agent_mask: np.ndarray | None = None) -> BatchObs:
        base = self._ensure_open()
        self._lib.ts_batch_observe(
            ctypes.c_void_p(base),
            self.n_envs,
            _f32_ptr(self.self_obs),
            _f32_ptr(self.ray_obs),
            _f32_ptr(self.tokens),
            _u8_ptr(self.token_mask),
            _f32_ptr(self.rule_card),
            _f32_ptr(self.global_state),
        )
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view(vis_agent_mask)
        self._refresh_callout_mask_view()
        return self._obs_view

    def observe_env(self, env_idx: int) -> BatchObs:
        """Recompute observations for a single environment slot in-place and return BatchObs."""
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        self._lib.ts_observe_env(
            ctypes.c_void_p(base),
            int(env_idx),
            _f32_ptr(self.self_obs[env_idx]),
            _f32_ptr(self.ray_obs[env_idx]),
            _f32_ptr(self.tokens[env_idx]),
            _u8_ptr(self.token_mask[env_idx]),
            _f32_ptr(self.rule_card[env_idx]),
            _f32_ptr(self.global_state[env_idx]),
        )
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view()
        self._refresh_callout_mask_view()
        return self._obs_view

    def enable_callout_mask(self, enabled: bool = True) -> None:
        """Toggle automatic population of ``BatchObs.callout_mask`` on reset/observe/step."""
        self.include_callout_mask = bool(enabled)
        if not self.include_callout_mask:
            self._obs_view.callout_mask = None
        elif self._envs is not None:
            self._obs_view.callout_mask = self.compute_callout_mask()

    def _ensure_callout_mask_buffer(self) -> np.ndarray:
        if self._callout_mask is None:
            self._callout_mask = np.zeros(
                (self.n_envs, MAX_AGENTS, NUM_CALLOUT_ACTS), dtype=np.uint8
            )
        return self._callout_mask

    def compute_callout_mask(self) -> np.ndarray:
        """Compute per-agent callout masks ``[n_envs, MAX_AGENTS, NUM_CALLOUT_ACTS]`` uint8."""
        base = self._ensure_open()
        buf = self._ensure_callout_mask_buffer()
        self._lib.ts_batch_compute_callout_mask(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(buf),
        )
        return buf

    def _refresh_callout_mask_view(self) -> None:
        if self.include_callout_mask:
            self._obs_view.callout_mask = self.compute_callout_mask()
        else:
            self._obs_view.callout_mask = None

    def _prepare_action(self, arr: Any, buf: np.ndarray, default_val: int) -> np.ndarray:
        raw = np.asarray(arr)
        if raw.dtype == np.uint8:
            a = raw
        elif np.issubdtype(raw.dtype, np.integer):
            if raw.size > 0:
                lo = int(raw.min())
                hi = int(raw.max())
                if lo < 0 or hi > 255:
                    raise ValueError(f"Action values must be in [0, 255], got [{lo}, {hi}]")
            a = raw.astype(np.uint8, copy=False)
        else:
            raise ValueError(f"Action array must have an integer dtype, got {raw.dtype}")
        if a.ndim == 1 and self.n_envs == 1:
            a = a[np.newaxis, :]
        if a.ndim != 2 or a.shape[0] != self.n_envs:
            raise ValueError(f"Action array must have shape ({self.n_envs}, A), got {a.shape}")
        if a.shape[1] == MAX_AGENTS and a.flags.c_contiguous:
            return a
        if a.shape[1] > MAX_AGENTS:
            raise ValueError(f"Action agent dim {a.shape[1]} exceeds MAX_AGENTS={MAX_AGENTS}")
        buf.fill(default_val)
        buf[:, : a.shape[1]] = a
        return buf

    def compute_reload_mask(self) -> np.ndarray:
        """Return ``[n_envs, MAX_AGENTS]`` uint8 manual-reload legality mask (1 = legal, 0 = masked)."""
        base = self._ensure_open()
        self._lib.ts_batch_compute_reload_mask(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(self._reload_mask_buf),
        )
        return self._reload_mask_buf

    def step(
        self,
        move_dirs: Any,
        aim_deltas: Any,
        stance_acts: Any,
        callouts: Any | None = None,
        auto_reset: bool | None = None,
        postures: Any | None = None,
        reloads: Any | None = None,
    ) -> tuple[BatchObs, np.ndarray, np.ndarray]:
        """Advance all environments by one 20 Hz tick (3x 60 Hz physics substeps).

        ``callouts`` is an optional 4th uint8 action array ``[n_envs, A]`` (Team Comms RFC v7 M2);
        omitting it or passing ``None`` defaults to all silent (0).
        ``postures`` is an optional 5th uint8 action array ``[n_envs, A]`` (RFC #119 P0:
        ``0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE``); omitting it or passing ``None`` defaults to all KEEP (0).
        ``reloads`` is an optional 6th uint8 action array ``[n_envs, A]`` (Issue #1447:
        ``0=AUTO, 1=HOLD, 2=RELOAD``); omitting it or passing ``None`` defaults to all AUTO (0).
        """
        base = self._ensure_open()
        m_arr = self._prepare_action(move_dirs, self._move_buf, 0)
        a_arr = self._prepare_action(aim_deltas, self._aim_buf, AIM_IDX_ZERO)
        s_arr = self._prepare_action(stance_acts, self._act_buf, 0)
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()
        # Keep c_arr/p_arr/r_arr alive across the C99 FFI call when _prepare_action allocates a contiguous copy.
        c_arr = self._prepare_action(callouts, self._callout_buf, 0) if callouts is not None else None
        c_ptr = _u8_ptr(c_arr) if c_arr is not None else null_u8
        p_arr = (
            self._prepare_action(postures, self._posture_buf, POSTURE_ACT_KEEP)
            if postures is not None
            else None
        )
        p_ptr = _u8_ptr(p_arr) if p_arr is not None else null_u8
        r_arr = (
            self._prepare_action(reloads, self._reload_buf, RELOAD_ACT_AUTO)
            if reloads is not None
            else None
        )
        r_ptr = _u8_ptr(r_arr) if r_arr is not None else null_u8
        if self.include_callout_mask:
            cm_buf = self._ensure_callout_mask_buffer()
            cm_ptr = _u8_ptr(cm_buf)
        else:
            cm_buf = None
            cm_ptr = null_u8
        ar = self.auto_reset if auto_reset is None else bool(auto_reset)

        self._lib.ts_batch_step_ex2(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(m_arr),
            _u8_ptr(a_arr),
            _u8_ptr(s_arr),
            c_ptr,
            p_ptr,
            r_ptr,
            _f32_ptr(self.self_obs),
            _f32_ptr(self.ray_obs),
            _f32_ptr(self.tokens),
            _u8_ptr(self.token_mask),
            _f32_ptr(self.rule_card),
            _f32_ptr(self.global_state),
            _f32_ptr(self.rewards),
            _u8_ptr(self.dones),
            cm_ptr,
            ctypes.c_uint8(1 if ar else 0),
        )
        self._obs_view.callout_mask = cm_buf
        self._vis_tick += 1
        if ar:
            self._vis_tick[self.dones != 0] = 0
        if ar and bool(self.dones.any()):
            done_m = self.dones != 0
            self._site_bfs_dirty[done_m] = 1
            self._static_tiles_dirty[done_m] = 1
            self._any_bfs_dirty = True
            self._any_static_tiles_dirty = True
            self.invalidate_static_blueprint_cache(done_m)
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            null_u8 = ctypes.POINTER(ctypes.c_uint8)()
            reset_ptr = _u8_ptr(self.dones) if ar else null_u8
            self._lib.ts_batch_update_slam_ledger(
                ctypes.c_void_p(base),
                self.n_envs,
                reset_ptr,
                null_u8,
                _f32_ptr(slam),
            )
            self._obs_view.slam_obs = slam
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view(self._staggered_vis_mask())
        return self._obs_view, self.rewards, self.dones

    def get_events(self) -> tuple[np.ndarray, np.ndarray]:
        """Return this tick's privileged CTDE events ``(events [N, MAX_EVENTS], counts [N])``.

        Events are cleared at the start of every step, so call this right after ``step()``.
        Only ``events[e, :counts[e]]`` is valid; the arrays are reused between calls.
        """
        base = self._ensure_open()
        self._lib.ts_batch_get_events(
            ctypes.c_void_p(base),
            self.n_envs,
            ctypes.c_void_p(self.events.ctypes.data),
            _u8_ptr(self.event_counts),
        )
        return self.events, self.event_counts

    def get_comms_events(self) -> tuple[np.ndarray, np.ndarray]:
        """Return this tick's K4/K5 voice-net comms events ``(events [N, MAX_COMMS_EVENTS], counts [N])``."""
        base = self._ensure_open()
        self._lib.ts_batch_get_comms_events(
            ctypes.c_void_p(base),
            self.n_envs,
            ctypes.c_void_p(self.comms_events.ctypes.data),
            _u8_ptr(self.comms_event_counts),
        )
        return self.comms_events, self.comms_event_counts

    def get_comms_stats(self) -> list[TSCommsStats]:
        """Return per-env cumulative ``TSCommsStats`` for all ``n_envs``."""
        base = self._ensure_open()
        arr = (TSCommsStats * self.n_envs)()
        self._lib.ts_batch_get_comms_stats(ctypes.c_void_p(base), self.n_envs, arr)
        return [arr[i] for i in range(self.n_envs)]

    def set_human_caller_seat(
        self, env_idx: int, agent_idx: int, is_human: bool = True, opt_in_caller: bool = False
    ) -> None:
        """Configure human seat & caller opt-in on ``env_idx`` (RFC §6.5)."""
        base = self._ensure_open()
        if not (0 <= env_idx < self.n_envs):
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        env_ptr = ctypes.c_void_p(base + int(env_idx) * _TS_ENV_STRIDE)
        self._lib.ts_set_human_caller_seat(
            env_ptr,
            ctypes.c_int(int(agent_idx)),
            ctypes.c_uint8(1 if is_human else 0),
            ctypes.c_uint8(1 if opt_in_caller else 0),
        )

    def get_agent_posture(self, out: np.ndarray | None = None) -> np.ndarray:
        """Return per-agent posture flags ``[n_envs, MAX_AGENTS]`` uint8.

        Bit layout matches ``TSRenderSnapshot.acrouched``:
        bit0=crouched or prone, bit1=lean_left, bit2=lean_right, bit3=prone,
        bit4=dropping prone or getting up, bit5=prone firing muzzle-flash reveal,
        bit6=stationary non-firing prone distance concealment;
        0 for dead/inactive slots.
        """
        base = self._ensure_open()
        if out is None:
            out = np.empty((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        elif (
            not isinstance(out, np.ndarray)
            or out.shape != (self.n_envs, MAX_AGENTS)
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            raise ValueError(
                f"out must be a C-contiguous uint8 numpy array with shape ({self.n_envs}, {MAX_AGENTS}), "
                f"got type={type(out).__name__}, shape={getattr(out, 'shape', None)}, "
                f"dtype={getattr(out, 'dtype', None)}"
            )
        self._lib.ts_batch_get_agent_posture(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(out),
        )
        return out

    def get_auto_posture_flags(self, out: np.ndarray | None = None) -> np.ndarray:
        """Return read-only AutoPosture state flags ``[n_envs, MAX_AGENTS]`` uint8.

        Bit layout: bit0=``in_cover``, bit1=``TS_DYN_TEMP_POSTURE_BIT``, bit2=``evade_ticks > 0``;
        0 for dead/inactive slots.
        """
        base = self._ensure_open()
        if out is None:
            out = np.empty((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        elif (
            not isinstance(out, np.ndarray)
            or out.shape != (self.n_envs, MAX_AGENTS)
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            raise ValueError(
                f"out must be a C-contiguous uint8 numpy array with shape ({self.n_envs}, {MAX_AGENTS}), "
                f"got type={type(out).__name__}, shape={getattr(out, 'shape', None)}, "
                f"dtype={getattr(out, 'dtype', None)}"
            )
        self._lib.ts_batch_get_auto_posture_flags(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(out),
        )
        return out

    def get_agent_tag_ticks(self) -> np.ndarray:
        """Return per-agent B2 bullet-tag ticks ``[n_envs, MAX_AGENTS]`` uint8 (copy).

        Read-only view of ``TSAgent.prev_vis_mask[15:12]`` (``ts_get_tag_ticks``): non-zero while
        an agent is still slowed by an earlier bullet hit. Zero when tagging is off (no
        ``TS_RULE_TACTICAL_REALISM``). Used by the RFC #188 M0 eval audit; no ABI change.
        """
        base = self._ensure_open()
        off = _TSEnvRaw.agents.offset + _TSAgent.prev_vis_mask.offset
        raw: np.ndarray[Any, Any] = np.ndarray(
            shape=(self.n_envs, MAX_AGENTS),
            dtype=np.uint16,
            buffer=memoryview((ctypes.c_uint8 * (self.n_envs * _TS_ENV_STRIDE)).from_address(base)),
            offset=off,
            strides=(_TS_ENV_STRIDE, ctypes.sizeof(_TSAgent)),
        )
        return ((raw >> 12) & 0x0F).astype(np.uint8)

    @property
    def env_state_bytes(self) -> int:
        """Exact ``sizeof(TSEnv)`` snapshot size in bytes."""
        return int(self._lib.ts_sizeof_env())

    def get_env_state(self, env_idx: int = 0, out: np.ndarray | None = None) -> np.ndarray:
        """Bit-exact snapshot of one environment's full ``TSEnv`` (map, agents, RNG, stats)."""
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        nbytes = self.env_state_bytes
        if out is None:
            out = np.empty((nbytes,), dtype=np.uint8)
        if out.dtype != np.uint8 or out.size < nbytes or not out.flags.c_contiguous:
            raise ValueError(f"out must be a contiguous uint8 array of >= {nbytes} bytes")
        rc = self._lib.ts_get_env_state(ctypes.c_void_p(base), int(env_idx), _u8_ptr(out), int(out.size))
        if rc != nbytes:
            raise RuntimeError(f"ts_get_env_state failed (rc={rc})")
        return out

    def set_env_state(self, env_idx: int, state: np.ndarray | bytes, *, refresh_obs: bool = False) -> None:
        """Restore a snapshot from ``get_env_state`` into slot ``env_idx`` (any slot, any VecEnv).

        Syncs ``self._specs[env_idx]`` from the restored ``TSEnv`` and marks the sidecar BFS slot dirty.
        Pass ``refresh_obs=True`` to immediately refresh ``env_idx`` observations in-place.
        """
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        if isinstance(state, (bytes, bytearray, memoryview)):
            buf = np.ascontiguousarray(np.frombuffer(state, dtype=np.uint8))
        else:
            arr = np.asarray(state)
            if arr.dtype != np.uint8:
                raise ValueError(f"state must have dtype uint8, got {arr.dtype}")
            if arr.ndim != 1:
                raise ValueError(f"state must be a 1D uint8 array, got shape {arr.shape}")
            buf = np.ascontiguousarray(arr)
        nbytes = self.env_state_bytes
        if buf.size < nbytes:
            raise ValueError(f"state must hold >= {nbytes} bytes, got {buf.size}")
        rc = self._lib.ts_set_env_state(ctypes.c_void_p(base), int(env_idx), _u8_ptr(buf), int(buf.size))
        if rc != nbytes:
            raise RuntimeError(f"ts_set_env_state failed (rc={rc})")
        spec_rc = self._lib.ts_get_env_spec(
            ctypes.c_void_p(base),
            int(env_idx),
            ctypes.byref(self._specs[env_idx]),
        )
        if spec_rc != 0:
            raise RuntimeError(f"ts_get_env_spec failed (rc={spec_rc})")
        ctypes.memmove(
            ctypes.byref(self._pending_specs[env_idx]),
            ctypes.byref(self._specs[env_idx]),
            ctypes.sizeof(TSMutatorSpec),
        )
        self._pending_dirty[env_idx] = 0
        # A restored state starts a new pixel-stagger phase, as the retake callers reset the agent state.
        self.dones[env_idx] = np.uint8(buf[_TSEnvRaw.done.offset] != 0)
        self._env_dims[env_idx] = float(map_dims(resolve_map_id(self._specs[env_idx]))[0])
        self._vis_team_size[env_idx] = int(self._specs[env_idx].team_size)
        self._vis_tick[env_idx] = 0
        self._site_bfs_dirty[env_idx] = 1
        self._static_tiles_dirty[env_idx] = 1
        self._any_bfs_dirty = True
        self._any_static_tiles_dirty = True
        inv_m = np.zeros((self.n_envs,), dtype=bool)
        inv_m[env_idx] = True
        self.invalidate_static_blueprint_cache(inv_m)
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            self._lib.ts_reset_slam_ledger_env(
                ctypes.c_void_p(base),
                int(env_idx),
                _f32_ptr(slam),
            )
            self._obs_view.slam_obs = slam
        if refresh_obs:
            self.observe_env(env_idx)

    def reseed_env_rng(self, env_idx: int, seed: int) -> None:
        """Re-seed one environment's PRNG without altering map, agents, or stats."""
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        rc = self._lib.ts_reseed_env_rng(
            ctypes.c_void_p(base),
            int(env_idx),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        )
        if rc != 0:
            raise RuntimeError(f"ts_reseed_env_rng failed (rc={rc})")

    def prepare_retake_state(self, env_idx: int, seed: int) -> None:
        """Prepare a restored post-plant snapshot for a fresh retake episode."""
        base = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        rc = self._lib.ts_prepare_retake_state(
            ctypes.c_void_p(base),
            int(env_idx),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        )
        if rc != 0:
            raise RuntimeError(f"ts_prepare_retake_state failed (rc={rc})")
        self._vis_tick[env_idx] = 0  # a fresh retake episode restarts the pixel stagger
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            self._lib.ts_reset_slam_ledger_env(
                ctypes.c_void_p(base),
                int(env_idx),
                _f32_ptr(slam),
            )
            self._obs_view.slam_obs = slam

    def ensure_site_bfs(self) -> np.ndarray:
        """Lazily allocate and update sidecar geodesic BFS grids for dirty slots."""
        base = self._ensure_open()
        if self._site_bfs is None:
            self._site_bfs = np.full((self.n_envs, 2, MAP_H, MAP_W), BFS_UNREACHABLE, dtype=np.uint8)
            self._site_bfs_dirty.fill(1)
            self._any_bfs_dirty = True
        if self._any_bfs_dirty:
            self._lib.ts_batch_compute_site_bfs(
                ctypes.c_void_p(base),
                self.n_envs,
                _u8_ptr(self._site_bfs_dirty),
                _u8_ptr(self._site_bfs),
            )
            self._site_bfs_dirty.fill(0)
            self._any_bfs_dirty = False
        return self._site_bfs

    def ensure_static_nav_cache(self) -> tuple[np.ndarray, np.ndarray]:
        """Lazily allocate and update pre-mutator static tiles & geodesic BFS sidecars.

        Invariant: ``self._site_bfs`` is safely shared with ``ensure_site_bfs()`` because
        ``tile_blocks_bfs_doors_open`` ignores breachable doors and current mutators (e.g.
        ``RULE_PAPER_WALLS``) do not mutate ``env->tiles``. Any future mutator that alters
        ``env->tiles`` must separate static vs live BFS buffers to preserve Honest-View.
        """
        base = self._ensure_open()
        if self._static_tiles is None:
            self._static_tiles = np.zeros((self.n_envs, MAP_H, MAP_W), dtype=np.uint8)
            self._static_tiles_dirty.fill(1)
            self._any_static_tiles_dirty = True
        if self._site_bfs is None:
            self._site_bfs = np.full((self.n_envs, 2, MAP_H, MAP_W), BFS_UNREACHABLE, dtype=np.uint8)
            self._site_bfs_dirty.fill(1)
            self._any_bfs_dirty = True
        if self._any_static_tiles_dirty or self._any_bfs_dirty:
            dirty = (self._static_tiles_dirty | self._site_bfs_dirty).astype(np.uint8, copy=False)
            self._lib.ts_batch_compute_static_nav_cache(
                ctypes.c_void_p(base),
                self.n_envs,
                _u8_ptr(dirty),
                _u8_ptr(self._static_tiles),
                _u8_ptr(self._site_bfs),
            )
            self._static_tiles_dirty.fill(0)
            self._site_bfs_dirty.fill(0)
            self._any_static_tiles_dirty = False
            self._any_bfs_dirty = False
        return self._static_tiles, self._site_bfs

    @property
    def static_tiles_version(self) -> int:
        """Monotonic counter bumped whenever static tiles / blueprint metadata are invalidated."""
        return int(self._static_tiles_version)

    def invalidate_static_blueprint_cache(self, env_mask: np.ndarray | None = None) -> int:
        """Invalidate cached static blueprint & match-brief metadata (all or masked envs)."""
        self._static_tiles_version += 1
        if env_mask is None:
            self._static_tiles_gen += 1
            self._site_radii_dirty.fill(1)
            self._match_brief_dirty.fill(1)
        else:
            m = np.asarray(env_mask, dtype=bool).reshape(-1)
            if m.shape[0] != self.n_envs:
                raise ValueError(f"env_mask length {m.shape[0]} != n_envs {self.n_envs}")
            if bool(m.any()):
                self._static_tiles_gen[m] += 1
                self._site_radii_dirty[m] = 1
                self._match_brief_dirty[m] = 1
        return int(self._static_tiles_version)

    def get_site_radii(self) -> np.ndarray:
        """Return cached ``[n_envs, 2]`` float32 ``(site_a_r, site_b_r)`` in world meters."""
        self._ensure_open()
        if self._site_radii is None:
            self._site_radii = np.zeros((self.n_envs, 2), dtype=np.float32)
            self._site_radii_dirty.fill(1)
        dirty_idx = np.flatnonzero(self._site_radii_dirty != 0)
        if dirty_idx.size > 0:
            for e in dirty_idx:
                addr = self._env_ptr(int(e)).value
                if not addr:
                    raise RuntimeError(f"null env pointer for env_idx={int(e)}")
                raw = _TSEnvRaw.from_address(addr)
                self._site_radii[int(e), 0] = float(raw.site_a_r)
                self._site_radii[int(e), 1] = float(raw.site_b_r)
            self._site_radii_dirty[dirty_idx] = 0
        return self._site_radii

    def get_match_brief_base(self, *, known_map: bool = True) -> np.ndarray:
        """Return cached per-``(env, team)`` unprojected match brief ``[n_envs, 2, 12]`` float32.

        Slots ``7..10`` are world-meter spawn centroids; the actor projects them into
        ego-relative ``(dx / 64, dy / 64)`` so no world-origin fingerprint enters the policy.
        """
        if not known_map:
            dims_wh = np.asarray([map_dims(resolve_map_id(sp)) for sp in self._specs], dtype=np.int32)
            radii = np.zeros((self.n_envs, 2), dtype=np.float32)
            empty_st = np.empty((self.n_envs, 0, 0), dtype=np.uint8)
            return build_match_brief_base(empty_st, self._specs, dims_wh, radii, known_map=False)
        st, _ = self.ensure_static_nav_cache()
        if self._match_brief_base is None:
            self._match_brief_base = np.zeros((self.n_envs, 2, MATCH_BRIEF_DIM), dtype=np.float32)
            self._match_brief_dirty.fill(1)
        dirty_idx = np.flatnonzero(self._match_brief_dirty != 0)
        if dirty_idx.size > 0:
            radii = self.get_site_radii()
            dims_wh = np.asarray(
                [map_dims(resolve_map_id(self._specs[int(e)])) for e in dirty_idx],
                dtype=np.int32,
            )
            sub_specs = [self._specs[int(e)] for e in dirty_idx]
            self._match_brief_base[dirty_idx] = build_match_brief_base(
                st[dirty_idx], sub_specs, dims_wh, radii[dirty_idx], known_map=True
            )
            self._match_brief_dirty[dirty_idx] = 0
        return self._match_brief_base

    def get_rule_bits_hi(self) -> np.ndarray:
        """Return ``[n_envs, 24]`` float32 for ``rule_flags`` bits ``8..31`` (zero if blind-rule)."""
        return extract_rule_bits_hi(self._specs)

    def compute_nav_obs(self) -> np.ndarray:
        """Compute per-agent honest navigation features ``[n_envs, MAX_AGENTS, 32]`` float32."""
        base = self._ensure_open()
        static_tiles, bfs = self.ensure_static_nav_cache()
        if self._nav_obs is None:
            self._nav_obs = np.zeros((self.n_envs, MAX_AGENTS, NAV_OBS_DIM), dtype=np.float32)
        self._lib.ts_batch_compute_nav_obs(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(static_tiles),
            _u8_ptr(bfs),
            _f32_ptr(self._nav_obs),
        )
        return self._nav_obs

    def compute_multimodal_obs(
        self,
        *,
        need_vis: bool = True,
        need_audio: bool = True,
        vis_agent_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute Honest-View 64x64x3 patch-major visual crops and/or 2x32 binaural audio envelopes."""
        base = self._ensure_open()
        if not need_vis and not need_audio:
            return None, None
        null_f32 = ctypes.POINTER(ctypes.c_float)()
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()

        vis_ptr = null_f32
        aud_ptr = null_f32
        mask_ptr = null_u8

        if need_vis:
            if self._vis_obs is None:
                self._vis_obs = np.zeros(
                    (self.n_envs, MAX_AGENTS, VIS_H, VIS_W, VIS_C), dtype=np.float32
                )
            vis_ptr = _f32_ptr(self._vis_obs)
            if vis_agent_mask is not None:
                m_arr = np.ascontiguousarray(vis_agent_mask, dtype=np.uint8)
                if m_arr.shape != (self.n_envs, MAX_AGENTS):
                    raise ValueError(
                        f"vis_agent_mask must have shape ({self.n_envs}, {MAX_AGENTS}), got {m_arr.shape}"
                    )
                mask_ptr = _u8_ptr(m_arr)

        if need_audio:
            if self._audio_obs is None:
                self._audio_obs = np.zeros(
                    (self.n_envs, MAX_AGENTS, AUDIO_EARS, AUDIO_DIM), dtype=np.float32
                )
            aud_ptr = _f32_ptr(self._audio_obs)

        self._lib.ts_batch_compute_multimodal_obs(
            ctypes.c_void_p(base),
            self.n_envs,
            vis_ptr,
            aud_ptr,
            mask_ptr,
        )
        return (
            self._vis_obs if need_vis else None,
            self._audio_obs if need_audio else None,
        )

    def compute_audio_obs(self) -> np.ndarray:
        """Compute per-agent 2x32 binaural audio envelopes ``[n_envs, MAX_AGENTS, 2, 32]`` float32."""
        _, aud = self.compute_multimodal_obs(need_vis=False, need_audio=True)
        assert aud is not None
        return aud

    def compute_vis_obs(self, vis_agent_mask: np.ndarray | None = None) -> np.ndarray:
        """Compute Honest-View patch-major visual crops ``[n_envs, MAX_AGENTS, 64, 64, 3]`` float32."""
        vis, _ = self.compute_multimodal_obs(
            need_vis=True, need_audio=False, vis_agent_mask=vis_agent_mask
        )
        assert vis is not None
        return vis

    def compute_critic_map_feats(self, out: np.ndarray | None = None) -> np.ndarray:
        """Compute map-aware CTDECritic v3 sidecar features ``[n_envs, 54]`` float32."""
        base = self._ensure_open()
        bfs = self.ensure_site_bfs()
        if out is None:
            if self._critic_map_feats is None:
                self._critic_map_feats = np.zeros((self.n_envs, CRITIC_MAP_DIM), dtype=np.float32)
            dst = self._critic_map_feats
        else:
            if out.shape != (self.n_envs, CRITIC_MAP_DIM) or out.dtype != np.float32 or not out.flags.c_contiguous:
                raise ValueError(
                    f"out must be C-contiguous float32 with shape ({self.n_envs}, {CRITIC_MAP_DIM}), "
                    f"got shape={out.shape}, dtype={out.dtype}, c_contiguous={out.flags.c_contiguous}"
                )
            dst = out
        self._lib.ts_batch_compute_critic_map_feats(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(bfs),
            _f32_ptr(dst),
        )
        return dst

    def compute_rollout_extras(
        self,
        *,
        need_nav: bool = False,
        out_cmap: np.ndarray | None = None,
        out_geo: np.ndarray | None = None,
        unclipped_bfs: bool = False,
        ally_distinct_flag: bool = False,
        smooth_graze: bool = False,
    ) -> np.ndarray | None:
        """Compute any subset of ``(nav_obs, critic_map_feats, armed_geo_dist)`` in ONE fused OpenMP pass."""
        base = self._ensure_open()
        if not need_nav and out_cmap is None and out_geo is None:
            return None
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()
        null_f32 = ctypes.POINTER(ctypes.c_float)()
        if need_nav:
            static_tiles, bfs = self.ensure_static_nav_cache()
            if self._nav_obs is None:
                self._nav_obs = np.zeros((self.n_envs, MAX_AGENTS, NAV_OBS_DIM), dtype=np.float32)
            st_ptr = _u8_ptr(static_tiles)
            nav_ptr = _f32_ptr(self._nav_obs)
        else:
            bfs = self.ensure_site_bfs()
            st_ptr = null_u8
            nav_ptr = null_f32

        if out_cmap is not None:
            if (
                out_cmap.shape != (self.n_envs, CRITIC_MAP_DIM)
                or out_cmap.dtype != np.float32
                or not out_cmap.flags.c_contiguous
            ):
                raise ValueError(
                    f"out_cmap must be C-contiguous float32 with shape ({self.n_envs}, {CRITIC_MAP_DIM}), "
                    f"got shape={out_cmap.shape}, dtype={out_cmap.dtype}, c_contiguous={out_cmap.flags.c_contiguous}"
                )
            cm_ptr = _f32_ptr(out_cmap)
        else:
            cm_ptr = null_f32

        if out_geo is not None:
            if (
                out_geo.shape != (self.n_envs, MAX_AGENTS)
                or out_geo.dtype != np.float32
                or not out_geo.flags.c_contiguous
            ):
                raise ValueError(
                    f"out_geo must be C-contiguous float32 with shape ({self.n_envs}, {MAX_AGENTS}), "
                    f"got shape={out_geo.shape}, dtype={out_geo.dtype}, c_contiguous={out_geo.flags.c_contiguous}"
                )
            geo_ptr = _f32_ptr(out_geo)
        else:
            geo_ptr = null_f32

        if unclipped_bfs or ally_distinct_flag or smooth_graze:
            self._lib.ts_batch_compute_rollout_extras_v2(
                ctypes.c_void_p(base),
                self.n_envs,
                st_ptr,
                _u8_ptr(bfs),
                nav_ptr,
                cm_ptr,
                geo_ptr,
                int(bool(unclipped_bfs)),
                int(bool(ally_distinct_flag)),
                int(bool(smooth_graze)),
            )
        else:
            self._lib.ts_batch_compute_rollout_extras(
                ctypes.c_void_p(base),
                self.n_envs,
                st_ptr,
                _u8_ptr(bfs),
                nav_ptr,
                cm_ptr,
                geo_ptr,
            )
        if need_nav:
            self._obs_view.nav_obs = self._nav_obs
            return self._nav_obs
        return None

    def get_site_bfs_maps(self) -> np.ndarray:
        """Return sidecar geodesic BFS distance grids ``[n_envs, 2, MAP_H, MAP_W]`` uint8."""
        return self.ensure_site_bfs()

    def query_site_bfs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Query per-agent geodesic distances ``(dist_a, dist_b, armed_dist)`` uint8 ``[n_envs, MAX_AGENTS]``."""
        base = self._ensure_open()
        bfs = self.ensure_site_bfs()
        self._lib.ts_batch_query_site_bfs(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(bfs),
            _u8_ptr(self._bfs_dist_a),
            _u8_ptr(self._bfs_dist_b),
            _u8_ptr(self._bfs_armed_dist),
        )
        return self._bfs_dist_a, self._bfs_dist_b, self._bfs_armed_dist

    def query_armed_geo_dist(self, out: np.ndarray | None = None) -> np.ndarray:
        """Query normalized armed-site geodesic distance ``[n_envs, MAX_AGENTS]`` float32 (``nan`` if unarmed/dead)."""
        base = self._ensure_open()
        bfs = self.ensure_site_bfs()
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()
        self._lib.ts_batch_query_site_bfs(
            ctypes.c_void_p(base),
            self.n_envs,
            _u8_ptr(bfs),
            null_u8,
            null_u8,
            _u8_ptr(self._bfs_armed_dist),
        )
        if out is None:
            out = np.empty((self.n_envs, MAX_AGENTS), dtype=np.float32)
        elif out.shape != (self.n_envs, MAX_AGENTS) or out.dtype != np.float32:
            raise ValueError(
                f"out must have shape ({self.n_envs}, {MAX_AGENTS}) and dtype float32, "
                f"got shape={out.shape}, dtype={out.dtype}"
            )
        np.multiply(self._bfs_armed_dist, np.float32(1.0 / OBS_POS_SCALE), out=out, casting="unsafe")
        out[self._bfs_armed_dist == BFS_UNREACHABLE] = np.nan
        return out

    def get_render_snapshot(self, env_idx: int = 0) -> TSRenderSnapshot:
        """Copy flat 60 FPS render snapshot from C engine for env_idx."""
        snap = TSRenderSnapshot()
        self._lib.ts_get_render_snapshot(self._env_ptr(env_idx), ctypes.byref(snap))
        return snap

    def get_map_tiles(self, env_idx: int = 0) -> np.ndarray:
        """Return (MAP_H, MAP_W) uint8 tile map for env_idx."""
        tiles = np.empty((MAP_H, MAP_W), dtype=np.uint8)
        self._lib.ts_get_map_tiles(self._env_ptr(env_idx), _u8_ptr(tiles))
        return tiles

    def get_batch_map_tiles(self, out: np.ndarray | None = None) -> np.ndarray:
        """Copy live ``(n_envs, MAP_H, MAP_W)`` uint8 tile maps (including breached doors).

        Read-only snapshot of live ``env->tiles``; leaves pre-breach ``self._static_tiles``
        and ``self._site_bfs`` untouched so Honest-View ``nav_obs`` remains isolated.
        """
        base = self._ensure_open()
        if out is None:
            out = np.empty((self.n_envs, MAP_H, MAP_W), dtype=np.uint8)
        elif (
            out.shape != (self.n_envs, MAP_H, MAP_W)
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            raise ValueError(
                f"out must be C-contiguous uint8 ndarray with shape ({self.n_envs}, {MAP_H}, {MAP_W}), "
                f"got shape={out.shape} dtype={out.dtype} c_contiguous={out.flags.c_contiguous}"
            )
        self._lib.ts_batch_get_map_tiles(ctypes.c_void_p(base), self.n_envs, _u8_ptr(out))
        return out

    def get_logical_map_tiles(self, env_idx: int = 0) -> np.ndarray:
        """Return active logical ``(map_h, map_w)`` uint8 tile map cropped from ``(MAP_H, MAP_W)``."""
        tiles = self.get_map_tiles(env_idx)
        w, h = map_dims(resolve_map_id(self._specs[env_idx]))
        return np.ascontiguousarray(tiles[:h, :w])

    def get_stats(self, env_idx: int = 0) -> TSEpisodeStats:
        """Return episode telemetry struct for env_idx."""
        stats = TSEpisodeStats()
        self._lib.ts_get_stats(self._env_ptr(env_idx), ctypes.byref(stats))
        return stats

    def request_manual_reload(self, env_idx: int = 0, agent_idx: int = 0) -> None:
        """Trigger an immediate manual tactical reload for any non-full alive agent (Human R hook)."""
        self._lib.ts_request_manual_reload(self._env_ptr(env_idx), ctypes.c_int(int(agent_idx)))

    def request_vault(self, env_idx: int = 0, agent_idx: int = 0) -> None:
        """Trigger a safe cardinal vault-jump over adjacent LOW_COVER (Human Space hook)."""
        self._lib.ts_request_vault(self._env_ptr(env_idx), ctypes.c_int(int(agent_idx)))

    def set_manual_crouch(self, env_idx: int = 0, agent_idx: int = 0, enabled: bool = True) -> None:
        """Toggle human manual crouch-brace state (Human C hook)."""
        self._lib.ts_set_manual_crouch(
            self._env_ptr(env_idx), ctypes.c_int(int(agent_idx)), ctypes.c_uint8(1 if enabled else 0)
        )

    def set_manual_posture(self, env_idx: int = 0, agent_idx: int = 0, posture: int = POSTURE_STAND) -> None:
        """Request a voluntary posture: ``POSTURE_STAND``, ``POSTURE_CROUCH`` or ``POSTURE_PRONE``.

        Crouch applies at once. Prone takes 8 ticks to reach and 10 ticks to leave; until then the
        agent crawls and shoots wide.
        """
        self._lib.ts_set_manual_posture(
            self._env_ptr(env_idx),
            ctypes.c_int(int(agent_idx)),
            ctypes.c_uint8(min(max(int(posture), POSTURE_STAND), POSTURE_PRONE)),
        )

    def request_weapon_swap(self, env_idx: int = 0, agent_idx: int = 0) -> None:
        """Swap agent's weapon with closest active dropped weapon within 1.5 m (Human F hook)."""
        self._lib.ts_request_weapon_swap(self._env_ptr(env_idx), ctypes.c_int(int(agent_idx)))

    def close(self) -> None:
        if self._envs is not None:
            self._lib.ts_batch_destroy(ctypes.c_void_p(self._envs))
            self._envs = None

    def __enter__(self) -> TactiSwarmVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def ts_request_vault(env: TactiSwarmVecEnv | ctypes.c_void_p | int, agent_idx: int, env_idx: int = 0) -> None:
    """Trigger a safe cardinal vault-jump over adjacent LOW_COVER (Human Space hook)."""
    if isinstance(env, TactiSwarmVecEnv):
        env.request_vault(env_idx=env_idx, agent_idx=agent_idx)
    else:
        load_lib().ts_request_vault(
            env if isinstance(env, ctypes.c_void_p) else ctypes.c_void_p(int(env)),
            ctypes.c_int(int(agent_idx)),
        )


def ts_set_manual_posture(
    env: TactiSwarmVecEnv | ctypes.c_void_p | int, agent_idx: int, posture: int, env_idx: int = 0
) -> None:
    """Request a voluntary posture (``POSTURE_STAND`` / ``POSTURE_CROUCH`` / ``POSTURE_PRONE``)."""
    if isinstance(env, TactiSwarmVecEnv):
        env.set_manual_posture(env_idx=env_idx, agent_idx=agent_idx, posture=int(posture))
    else:
        load_lib().ts_set_manual_posture(
            env if isinstance(env, ctypes.c_void_p) else ctypes.c_void_p(int(env)),
            ctypes.c_int(int(agent_idx)),
            ctypes.c_uint8(min(max(int(posture), POSTURE_STAND), POSTURE_PRONE)),
        )


def ts_set_manual_crouch(
    env: TactiSwarmVecEnv | ctypes.c_void_p | int, agent_idx: int, enabled: bool | int, env_idx: int = 0
) -> None:
    """Toggle human manual crouch-brace state (Human C hook)."""
    if isinstance(env, TactiSwarmVecEnv):
        env.set_manual_crouch(env_idx=env_idx, agent_idx=agent_idx, enabled=bool(enabled))
    else:
        load_lib().ts_set_manual_crouch(
            env if isinstance(env, ctypes.c_void_p) else ctypes.c_void_p(int(env)),
            ctypes.c_int(int(agent_idx)),
            ctypes.c_uint8(1 if enabled else 0),
        )


def ts_request_weapon_swap(env: TactiSwarmVecEnv | ctypes.c_void_p | int, agent_idx: int, env_idx: int = 0) -> None:
    """Swap agent's weapon with closest active dropped weapon within 1.5 m (Human F hook)."""
    if isinstance(env, TactiSwarmVecEnv):
        env.request_weapon_swap(env_idx=env_idx, agent_idx=agent_idx)
    else:
        load_lib().ts_request_weapon_swap(
            env if isinstance(env, ctypes.c_void_p) else ctypes.c_void_p(int(env)),
            ctypes.c_int(int(agent_idx)),
        )


def snapshot_to_dict(snap: TSRenderSnapshot) -> dict[str, Any]:
    """Convert a TSRenderSnapshot ctypes struct into a compact JSON-serializable dict."""
    n = int(snap.n_agents)
    agents = []
    for i in range(n):
        r0 = i * NUM_RAYS
        r1 = r0 + NUM_RAYS
        agents.append(
            {
                "id": i,
                "x": round(float(snap.ax[i]), 3),
                "y": round(float(snap.ay[i]), 3),
                "aim": round(float(snap.aaim[i]), 4),
                "hp": round(float(snap.ahp[i]), 2),
                "max_hp": round(float(snap.amax_hp[i]), 2),
                "stamina": round(float(snap.astamina[i]), 3),
                "team": int(snap.ateam[i]),
                "role": int(snap.arole[i]),
                "alive": bool(snap.aalive[i]),
                "smokes": int(snap.asmokes[i]),
                "he_charges": int(snap.ahe_charges[i]),
                "last_act": int(snap.alast_act[i]),
                "spread_rad": round(float(snap.aaim_spread[i]), 4),
                "ammo": int(snap.aammo[i]),
                "max_ammo": int(snap.amax_ammo[i]),
                "reload_prog": round(float(snap.areload_prog[i]), 3),
                "weapon": int(snap.aweapon[i]),
                "suppression": round(float(snap.asuppression[i]), 3),
                "in_cover": bool(snap.ain_cover[i]),
                "armor": round(float(snap.aarmor[i]), 2),
                "max_armor": round(float(snap.amax_armor[i]), 2),
                "has_helmet": bool(snap.ahas_helmet[i]),
                "crouched": bool(int(snap.acrouched[i]) & 1),
                "prone": bool(int(snap.acrouched[i]) & 8),
                "posture_shift": bool(int(snap.acrouched[i]) & 16),
                "prone_revealed": bool(int(snap.acrouched[i]) & 32),
                "prone_concealed": bool(int(snap.acrouched[i]) & 64),
                "lean": -1 if (int(snap.acrouched[i]) & 2) else (1 if (int(snap.acrouched[i]) & 4) else 0),
                "vaulting": bool(snap.avaulting[i]),
                "blind_ticks": int(snap.ablind_ticks[i]),
                "healing_target": int(snap.ahealing_target[i]),
                "med_pool": round(float(snap.amed_pool[i]), 2),
                "shield_hp": round(float(snap.ashield_hp[i]), 2),
                "max_shield_hp": round(float(snap.amax_shield_hp[i]), 2),
                "shield_up": bool(snap.ashield_up[i]),
                "active_slot": int(snap.aactive_slot[i]),
                "primary_weapon": int(snap.aprimary_weapon[i]),
                "primary_mag": int(snap.aprimary_mag[i]),
                "primary_reserve": int(snap.aprimary_reserve[i]),
                "pistol_mag": int(snap.apistol_mag[i]),
                "pistol_reserve": int(snap.apistol_reserve[i]),
                "melee_anim": int(snap.amelee_anim[i]),
                "draw_cd": int(snap.adraw_cd[i]),
                "in_smoke": bool(snap.ain_smoke[i]),
                "evade_kind": int(snap.aevade_kind[i]),
                "evade_ticks": int(snap.aevade_ticks[i]),
                "gun_ready_cd": int(snap.agun_ready_cd[i]),
                "steady_focus": round(int(snap.asteady_focus_q8[i]) / 255.0, 3),
                "rays_x": [round(float(snap.ray_end_x[k]), 2) for k in range(r0, r1)] if snap.aalive[i] else [],
                "rays_y": [round(float(snap.ray_end_y[k]), 2) for k in range(r0, r1)] if snap.aalive[i] else [],
            }
        )

    smokes = [
        {
            "x": round(float(snap.smoke_xyr[s * 3 + 0]), 2),
            "y": round(float(snap.smoke_xyr[s * 3 + 1]), 2),
            "r": round(float(snap.smoke_xyr[s * 3 + 2]), 2),
            "ttl": int(snap.smoke_ttl[s]),
        }
        for s in range(MAX_SMOKES)
        if snap.smoke_active[s]
    ]
    sounds = [
        {
            "x": round(float(snap.sound_xyr[s * 3 + 0]), 2),
            "y": round(float(snap.sound_xyr[s * 3 + 1]), 2),
            "r": round(float(snap.sound_xyr[s * 3 + 2]), 2),
            "ttl": int(snap.sound_ttl[s]),
            "kind": int(snap.sound_kind[s]),
        }
        for s in range(MAX_SOUNDS)
        if snap.sound_active[s]
    ]
    pings = [
        {
            "x": round(float(snap.ping_xy[p * 2 + 0]), 2),
            "y": round(float(snap.ping_xy[p * 2 + 1]), 2),
            "team": int(snap.ping_team[p]),
        }
        for p in range(MAX_PINGS)
        if snap.ping_active[p]
    ]
    bullets = [
        {
            "x": round(float(snap.bullet_xy[b * 2 + 0]), 2),
            "y": round(float(snap.bullet_xy[b * 2 + 1]), 2),
            "team": int(snap.bullet_team[b]),
        }
        for b in range(MAX_BULLETS)
        if snap.bullet_active[b]
    ]
    n_tracers = min(int(snap.tracer_count), MAX_TRACERS)
    tracers = [
        {
            "x0": round(float(snap.tracer_xy[t * 4 + 0]), 2),
            "y0": round(float(snap.tracer_xy[t * 4 + 1]), 2),
            "x1": round(float(snap.tracer_xy[t * 4 + 2]), 2),
            "y1": round(float(snap.tracer_xy[t * 4 + 3]), 2),
            "hit_kind": int(snap.tracer_hit_kind[t]),
            "weapon": int(snap.tracer_weapon[t]),
            "team": int(snap.tracer_team[t]),
            "owner": int(snap.tracer_owner[t]),
        }
        for t in range(n_tracers)
    ]
    flashes = [
        {
            "id": f,
            "x": round(float(snap.flash_xy[f * 2 + 0]), 2),
            "y": round(float(snap.flash_xy[f * 2 + 1]), 2),
            "ttl": int(snap.flash_ttl[f]),
            "popped": bool(snap.flash_popped[f]),
            "team": int(snap.flash_team[f]),
            "kind": decode_canister_kind(int(snap.flash_active[f])),
        }
        for f in range(MAX_FLASHES)
        if int(snap.flash_active[f]) & 1
    ]
    drops = [
        {
            "x": round(float(snap.drop_xy[d * 2 + 0]), 2),
            "y": round(float(snap.drop_xy[d * 2 + 1]), 2),
            "weapon": int(snap.drop_weapon[d]),
            "ammo": int(snap.drop_ammo[d]),
            "reserve_ammo": int(snap.drop_reserve[d]),
        }
        for d in range(MAX_DROPS)
        if snap.drop_active[d]
    ]

    st = snap.stats
    return {
        "tick": int(snap.tick),
        "max_ticks": int(snap.max_ticks),
        "fuse_remaining": int(snap.fuse_remaining),
        "plant_fuse_ticks": int(snap.plant_fuse_ticks),
        "defuse_ticks": int(snap.defuse_ticks),
        "armed_site": int(snap.armed_site),
        "done": bool(snap.done),
        "winner": int(snap.winner),
        "win_reason": int(snap.win_reason),
        "team_size": int(snap.team_size),
        "n_agents": n,
        "site_a": [round(float(snap.site_a[0]), 2), round(float(snap.site_a[1]), 2), round(float(snap.site_a[2]), 2)],
        "site_b": [round(float(snap.site_b[0]), 2), round(float(snap.site_b[1]), 2), round(float(snap.site_b[2]), 2)],
        "site_a_prog": round(float(snap.site_a_prog), 4),
        "site_b_prog": round(float(snap.site_b_prog), 4),
        "defuse_prog": round(float(snap.defuse_prog), 4),
        "fov_deg": float(snap.fov_deg),
        "vision_range": float(snap.vision_range),
        "rule_flags": int(snap.rule_flags),
        "map_dirty": bool(snap.map_dirty),
        "map_id": int(snap.map_id),
        "agents": agents,
        "smokes": smokes,
        "sounds": sounds,
        "pings": pings,
        "bullets": bullets,
        "tracers": tracers,
        "flashes": flashes,
        "drops": drops,
        "stats": {
            "shots_fired": int(st.shots_fired),
            "hits_landed": int(st.hits_landed),
            "flank_hits": int(st.flank_hits),
            "kills_blue": int(st.kills_blue),
            "kills_red": int(st.kills_red),
            "smokes_thrown": int(st.smokes_thrown),
            "smoke_los_blocks": int(st.smoke_los_blocks),
            "crossfire_assists": int(st.crossfire_assists),
            "pings_sent": int(st.pings_sent),
            "friendly_fire_hits": int(st.friendly_fire_hits),
            "reloads_started": int(st.reloads_started),
            "suppression_assists": int(st.suppression_assists),
            "cover_blocks": int(st.cover_blocks),
            "doors_breached": int(st.doors_breached),
            "flashes_thrown": int(st.flashes_thrown),
            "enemies_blinded": int(st.enemies_blinded),
            "helmet_dinks": int(st.helmet_dinks),
            "hp_healed": round(float(st.hp_healed), 2),
            "weapons_scavenged": int(st.weapons_scavenged),
            "vaults_performed": int(st.vaults_performed),
            "shield_blocks": int(st.shield_blocks),
            "friendly_blinds": int(st.friendly_blinds),
            "friendly_blinds_blue": int(st.friendly_blinds_blue),
            "friendly_blinds_red": int(st.friendly_blinds_red),
            "self_blinds": int(st.self_blinds),
            "flashes_blue": int(st.flashes_blue),
            "flashes_red": int(st.flashes_red),
            "enemies_blinded_by_blue": int(st.enemies_blinded_by_blue),
            "enemies_blinded_by_red": int(st.enemies_blinded_by_red),
            "smoke_los_blocks_blue": int(st.smoke_los_blocks_blue),
            "smoke_los_blocks_red": int(st.smoke_los_blocks_red),
            "cover_blocks_blue": int(st.cover_blocks_blue),
            "cover_blocks_red": int(st.cover_blocks_red),
            "shield_blocks_blue": int(st.shield_blocks_blue),
            "shield_blocks_red": int(st.shield_blocks_red),
            "armed_site": int(st.armed_site),
            "defused": bool(st.defused),
            "detonated": bool(st.detonated),
            "win_reason": int(st.win_reason),
            "winner": int(st.winner),
            "he_enemy_dmg_blue": round(float(st.he_enemy_dmg_blue), 2),
            "he_enemy_dmg_red": round(float(st.he_enemy_dmg_red), 2),
            "he_self_dmg": round(float(st.he_self_dmg), 2),
            "he_ff_dmg": round(float(st.he_ff_dmg), 2),
            "he_thrown_blue": int(st.he_thrown_blue),
            "he_thrown_red": int(st.he_thrown_red),
            "he_kills_blue": int(st.he_kills_blue),
            "he_kills_red": int(st.he_kills_red),
            "he_doors_breached": int(st.he_doors_breached),
            "he_self_kills": int(st.he_self_kills),
            "he_team_kills": int(st.he_team_kills),
        },
    }


# ---------------------------------------------------------------------------
# Compact Deterministic Replay Recording & Playback (~3-6 KB per 5v5 match!)
# TSRP3 packs (move_dir[3:0], stance_act[6:4], ego[7], aim_delta[15:8],
# callout[20:16], posture[22:21], reload[24:23], stance_act_hi[25], reserved[31:26]) into exact uint32
# (4 bytes / agent / tick), compressed with zlib (zeros compress nearly free).
# Preserves full aim_idx in 0..255 (7-bin, 11-bin fine aim, and 64..244 human
# 0.5-deg quantized aim), stance in 0..15 (0..8 live incl. ACT_HE=8), move in 0..15 + MOVE_EGO_FLAG,
# Team Communication RFC v7 callout in 0..31 (0..19 live), RFC #119
# voluntary posture action in 0..3 (0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE), and
# Issue #1447 reload command in 0..3 (0=AUTO, 1=HOLD, 2=RELOAD).
# Legacy TSRP1, TSRP2, and pre-#1447/#1561 TSRP3 blobs remain 100% readable via ReplayPlayer.from_bytes()
# (decoding with callouts = 0, postures = 0, reloads = 0, stance_act_hi = 0).
# ---------------------------------------------------------------------------

_REPLAY_MAGIC_V1 = b"TSRP1"
_REPLAY_MAGIC_V2 = b"TSRP2"
_REPLAY_MAGIC = b"TSRP3"


def _pack_actions_v1(move_dirs: np.ndarray, aim_deltas: np.ndarray, stance_acts: np.ndarray) -> np.ndarray:
    """Legacy TSRP1 uint16 layout: move[3:0] | aim[6:4] | stance[9:7] | ego[10]."""
    m_raw = np.asarray(move_dirs, dtype=np.uint16)
    m = m_raw & 0x0F
    ego = ((m_raw & 0x80) != 0).astype(np.uint16) << 10
    a = np.asarray(aim_deltas, dtype=np.uint16) & 0x07
    s = np.asarray(stance_acts, dtype=np.uint16) & 0x07
    return (m | (a << 4) | (s << 7) | ego).astype("<u2", copy=False)


def _unpack_actions_v1(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack legacy TSRP1 uint16 action codes back into (move_dirs, aim_deltas, stance_acts)."""
    p = np.asarray(packed, dtype=np.uint16)
    ego = ((p >> 10) & 0x01) << 7
    move_dirs = ((p & 0x0F) | ego).astype(np.uint8)
    aim_deltas = ((p >> 4) & 0x07).astype(np.uint8)
    stance_acts = ((p >> 7) & 0x07).astype(np.uint8)
    return move_dirs, aim_deltas, stance_acts


def _pack_actions_v2(move_dirs: np.ndarray, aim_deltas: np.ndarray, stance_acts: np.ndarray) -> np.ndarray:
    """Legacy TSRP2 uint16 layout: move[3:0] | stance[6:4] | ego[7] | aim[15:8]."""
    m_raw = np.asarray(move_dirs, dtype=np.uint16)
    m = m_raw & 0x0F
    ego = m_raw & 0x80
    s = np.asarray(stance_acts, dtype=np.uint16) & 0x07
    a = np.asarray(aim_deltas, dtype=np.uint16) & 0xFF
    return (m | (s << 4) | ego | (a << 8)).astype("<u2", copy=False)


def _unpack_actions_v2(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack legacy TSRP2 uint16 action codes back into (move_dirs, aim_deltas, stance_acts) uint8 arrays."""
    p = np.asarray(packed, dtype=np.uint16)
    move_dirs = (p & 0x8F).astype(np.uint8)
    aim_deltas = ((p >> 8) & 0xFF).astype(np.uint8)
    stance_acts = ((p >> 4) & 0x07).astype(np.uint8)
    return move_dirs, aim_deltas, stance_acts


def pack_actions(
    move_dirs: np.ndarray,
    aim_deltas: np.ndarray,
    stance_acts: np.ndarray,
    callouts: np.ndarray | None = None,
    postures: np.ndarray | None = None,
    reloads: np.ndarray | None = None,
) -> np.ndarray:
    """Pack action tuples into TSRP3 uint32: move[3:0] | stance[6:4] | ego[7] | aim[15:8] | callout[20:16] | posture[22:21] | reload[24:23] | stance_hi[25]."""
    m_raw = np.asarray(move_dirs, dtype=np.uint32)
    m = m_raw & 0x0F
    ego = m_raw & 0x80
    s_raw = np.asarray(stance_acts, dtype=np.uint32)
    s_lo = s_raw & np.uint32(0x07)
    s_hi = (s_raw >> np.uint32(3)) & np.uint32(0x01)
    a = np.asarray(aim_deltas, dtype=np.uint32) & 0xFF
    if callouts is None:
        c = np.zeros_like(m_raw, dtype=np.uint32)
    else:
        c = np.asarray(callouts, dtype=np.uint32) & np.uint32(0x1F)
    if postures is None:
        p = np.zeros_like(m_raw, dtype=np.uint32)
    else:
        p = np.asarray(postures, dtype=np.uint32) & np.uint32(0x03)
    if reloads is None:
        r = np.zeros_like(m_raw, dtype=np.uint32)
    else:
        r = np.asarray(reloads, dtype=np.uint32) & np.uint32(0x03)
    return (m | (s_lo << 4) | ego | (a << 8) | (c << 16) | (p << 21) | (r << 23) | (s_hi << 25)).astype("<u4", copy=False)


def unpack_actions(
    packed: np.ndarray,
    *,
    return_postures: bool = False,
    return_reloads: bool = False,
) -> tuple[np.ndarray, ...]:
    """Unpack TSRP3 uint32 (or legacy uint16 TSRP2) codes into actions.

    Returns the pinned 4-tuple ``(move_dirs, aim_deltas, stance_acts, callouts)`` by default.
    When ``return_postures=True``, appends ``postures`` from bits ``[22:21]``.
    When ``return_reloads=True``, appends ``reloads`` from bits ``[24:23]``.
    Stance bit 3 is decoded from bit ``25`` (0 in pre-#1561 TSRP3 blobs).
    """
    p = np.asarray(packed, dtype=np.uint32)
    move_dirs = (p & 0x8F).astype(np.uint8)
    aim_deltas = ((p >> 8) & 0xFF).astype(np.uint8)
    stance_acts = (((p >> 4) & 0x07) | (((p >> 25) & 0x01) << 3)).astype(np.uint8)
    callouts = ((p >> 16) & 0x1F).astype(np.uint8)
    out: list[np.ndarray] = [move_dirs, aim_deltas, stance_acts, callouts]
    if return_postures:
        out.append(((p >> 21) & 0x03).astype(np.uint8))
    if return_reloads:
        out.append(((p >> 23) & 0x03).astype(np.uint8))
    return tuple(out)


_MAX_REPLAY_RAW_BYTES = 64 * 1024 * 1024


def _coerce_replay_tick_vec(
    values: Sequence[int] | np.ndarray, expected: int, label: str
) -> np.ndarray:
    raw = np.asarray(values).reshape(-1)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} agent {label} per tick, got {raw.size}")
    if raw.dtype == np.uint8:
        return raw
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"Agent {label} must have an integer dtype, got {raw.dtype}")
    if raw.size > 0:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < 0 or hi > 255:
            raise ValueError(f"Agent {label} values must be in [0, 255], got [{lo}, {hi}]")
    return raw.astype(np.uint8, copy=False)


class ReplayRecorder:
    """Records a deterministic single-match action log (TSRP3: 4 bytes/agent/tick, zlib-compressed)."""

    def __init__(self, spec: TSMutatorSpec, seed: int, preset_id: int = 0) -> None:
        self.spec = clone_mutator(spec)
        self.seed = int(seed)
        self.preset_id = int(preset_id)
        self.n_agents = 2 * int(self.spec.team_size)
        self._ticks: list[np.ndarray] = []

    def record_tick(
        self,
        move_dirs: Sequence[int] | np.ndarray,
        aim_deltas: Sequence[int] | np.ndarray,
        stance_acts: Sequence[int] | np.ndarray,
        callouts: Sequence[int] | np.ndarray | None = None,
        postures: Sequence[int] | np.ndarray | None = None,
        reloads: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        m = _coerce_replay_tick_vec(move_dirs, self.n_agents, "actions")
        a = _coerce_replay_tick_vec(aim_deltas, self.n_agents, "actions")
        s = _coerce_replay_tick_vec(stance_acts, self.n_agents, "actions")
        c = (
            np.zeros((self.n_agents,), dtype=np.uint8)
            if callouts is None
            else _coerce_replay_tick_vec(callouts, self.n_agents, "callouts")
        )
        p = (
            np.zeros((self.n_agents,), dtype=np.uint8)
            if postures is None
            else _coerce_replay_tick_vec(postures, self.n_agents, "postures")
        )
        r = (
            np.zeros((self.n_agents,), dtype=np.uint8)
            if reloads is None
            else _coerce_replay_tick_vec(reloads, self.n_agents, "reloads")
        )
        self._ticks.append(pack_actions(m, a, s, c, p, r))

    @property
    def n_ticks(self) -> int:
        return len(self._ticks)

    def to_bytes(self) -> bytes:
        meta = {
            "seed": self.seed,
            "preset_id": self.preset_id,
            "n_ticks": self.n_ticks,
            "n_agents": self.n_agents,
            "spec_b64": base64.b64encode(bytes(self.spec)).decode("ascii"),
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        if self._ticks:
            packed = np.stack(self._ticks, axis=0).astype("<u4", copy=False)
            raw_actions = packed.tobytes()
        else:
            raw_actions = b""
        comp_actions = zlib.compress(raw_actions, level=6)
        return _REPLAY_MAGIC + struct.pack("<I", len(meta_bytes)) + meta_bytes + comp_actions

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p


class ReplayPlayer:
    """Replays a compact zlib-compressed TactiSwarm action log (TSRP3, TSRP2, or legacy TSRP1) bit-exactly."""

    def __init__(
        self,
        spec: TSMutatorSpec,
        seed: int,
        preset_id: int,
        packed_actions: np.ndarray,
        version: int = 3,
    ) -> None:
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported TactiSwarm replay version: {version}")
        self.spec = clone_mutator(spec)
        self.seed = int(seed)
        self.preset_id = int(preset_id)
        word_dtype = "<u4" if version == 3 else "<u2"
        self.packed_actions = np.ascontiguousarray(packed_actions, dtype=word_dtype)
        self.n_ticks = int(self.packed_actions.shape[0])
        self.n_agents = int(self.packed_actions.shape[1])
        self.version = int(version)

    def _unpack_actions(
        self, *, return_postures: bool = False, return_reloads: bool = False
    ) -> tuple[np.ndarray, ...]:
        if self.version == 1:
            m, a, s = _unpack_actions_v1(self.packed_actions)
            z = np.zeros_like(m, dtype=np.uint8)
            out: list[np.ndarray] = [m, a, s, z]
            if return_postures:
                out.append(z.copy())
            if return_reloads:
                out.append(z.copy())
            return tuple(out)
        if self.version == 2:
            m, a, s = _unpack_actions_v2(self.packed_actions)
            z = np.zeros_like(m, dtype=np.uint8)
            out = [m, a, s, z]
            if return_postures:
                out.append(z.copy())
            if return_reloads:
                out.append(z.copy())
            return tuple(out)
        return unpack_actions(
            self.packed_actions, return_postures=return_postures, return_reloads=return_reloads
        )

    @classmethod
    def from_bytes(cls, blob: bytes) -> ReplayPlayer:
        if blob.startswith(_REPLAY_MAGIC):
            version = 3
            off = len(_REPLAY_MAGIC)
        elif blob.startswith(_REPLAY_MAGIC_V2):
            version = 2
            off = len(_REPLAY_MAGIC_V2)
        elif blob.startswith(_REPLAY_MAGIC_V1):
            version = 1
            off = len(_REPLAY_MAGIC_V1)
        else:
            raise ValueError("Invalid TactiSwarm replay magic header")
        if off + 4 > len(blob):
            raise ValueError("Truncated TactiSwarm replay metadata length")
        (meta_len,) = struct.unpack("<I", blob[off : off + 4])
        off += 4
        if off + meta_len > len(blob):
            raise ValueError("Truncated TactiSwarm replay metadata payload")
        meta = json.loads(blob[off : off + meta_len].decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Corrupt TactiSwarm replay metadata object")
        off += meta_len

        required_keys = ("spec_b64", "n_ticks", "n_agents", "seed", "preset_id")
        missing = [k for k in required_keys if k not in meta]
        if missing:
            raise ValueError(f"Missing required replay metadata key(s): {', '.join(missing)}")

        raw_spec_b64 = meta["spec_b64"]
        if not isinstance(raw_spec_b64, str):
            raise ValueError(f"Invalid replay spec_b64: expected str, got {type(raw_spec_b64).__name__}")
        spec_bytes = base64.b64decode(raw_spec_b64)
        if len(spec_bytes) != ctypes.sizeof(TSMutatorSpec):
            raise ValueError("Corrupt TSMutatorSpec payload in replay")
        spec = TSMutatorSpec.from_buffer_copy(spec_bytes)
        # Normalize legacy little-endian float 1.0f (0x3F800000 -> map_flags=0x3F80)
        if spec.map_flags == 0x3F80:
            spec.map_flags = 0

        raw_n_ticks = meta["n_ticks"]
        raw_n_agents = meta["n_agents"]
        if isinstance(raw_n_ticks, bool) or not isinstance(raw_n_ticks, int):
            raise ValueError(f"Invalid replay n_ticks: {raw_n_ticks!r}")
        if isinstance(raw_n_agents, bool) or not isinstance(raw_n_agents, int):
            raise ValueError(f"Invalid replay n_agents: {raw_n_agents!r}")
        n_ticks = raw_n_ticks
        n_agents = raw_n_agents
        if n_ticks < 0:
            raise ValueError(f"Invalid negative replay n_ticks: {n_ticks}")
        if not (1 <= n_agents <= MAX_AGENTS):
            raise ValueError(f"Invalid replay n_agents: {n_agents} (expected 1..{MAX_AGENTS})")
        expected_agents = 2 * int(spec.team_size)
        if n_agents != expected_agents:
            raise ValueError(
                f"Replay n_agents ({n_agents}) does not match spec 2*team_size ({expected_agents})"
            )

        word_dtype = "<u4" if version == 3 else "<u2"
        word_bytes = 4 if version == 3 else 2
        expected_bytes = n_ticks * n_agents * word_bytes
        if expected_bytes > _MAX_REPLAY_RAW_BYTES:
            raise ValueError(
                f"Replay payload exceeds max size ({expected_bytes} > {_MAX_REPLAY_RAW_BYTES} bytes)"
            )
        decomp = zlib.decompressobj()
        raw = decomp.decompress(blob[off:], max_length=expected_bytes + 1)
        if not decomp.eof or decomp.unconsumed_tail or decomp.unused_data:
            raise ValueError("Corrupt or oversized compressed replay payload")
        raw += decomp.flush()
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Replay action payload size mismatch: got {len(raw)} bytes, expected {expected_bytes}"
            )
        if n_ticks == 0:
            arr = np.zeros((0, n_agents), dtype=word_dtype)
        else:
            arr = np.frombuffer(raw, dtype=word_dtype).reshape(n_ticks, n_agents).copy()
        raw_seed = meta["seed"]
        raw_preset_id = meta["preset_id"]
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(f"Invalid replay seed: {raw_seed!r}")
        if isinstance(raw_preset_id, bool) or not isinstance(raw_preset_id, int):
            raise ValueError(f"Invalid replay preset_id: {raw_preset_id!r}")
        return cls(
            spec=spec,
            seed=raw_seed,
            preset_id=raw_preset_id,
            packed_actions=arr,
            version=version,
        )

    @classmethod
    def load(cls, path: str | Path) -> ReplayPlayer:
        return cls.from_bytes(Path(path).read_bytes())

    def iter_snapshots(self) -> Iterator[TSRenderSnapshot]:
        """Yield initial snapshot (tick 0) followed by one snapshot per recorded tick."""
        with TactiSwarmVecEnv(n_envs=1, spec=self.spec, seed=self.seed, auto_reset=False) as env:
            env.reset(seeds=self.seed)
            yield env.get_render_snapshot(0)
            moves, aims, acts, callouts, postures, reloads = self._unpack_actions(
                return_postures=True, return_reloads=True
            )
            for t in range(self.n_ticks):
                env.step(
                    moves[t], aims[t], acts[t], callouts[t],
                    auto_reset=False, postures=postures[t], reloads=reloads[t],
                )
                yield env.get_render_snapshot(0)

    def replay_all(self) -> tuple[np.ndarray, list[TSRenderSnapshot]]:
        """Return (map_tiles, snapshots) for the entire recorded match."""
        snaps: list[TSRenderSnapshot] = []
        with TactiSwarmVecEnv(n_envs=1, spec=self.spec, seed=self.seed, auto_reset=False) as env:
            env.reset(seeds=self.seed)
            tiles = env.get_map_tiles(0)
            snaps.append(env.get_render_snapshot(0))
            moves, aims, acts, callouts, postures, reloads = self._unpack_actions(
                return_postures=True, return_reloads=True
            )
            for t in range(self.n_ticks):
                env.step(
                    moves[t], aims[t], acts[t], callouts[t],
                    auto_reset=False, postures=postures[t], reloads=reloads[t],
                )
                snaps.append(env.get_render_snapshot(0))
        return tiles, snaps
