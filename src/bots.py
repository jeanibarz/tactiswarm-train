"""Vectorized Honest-View Tactical Scripted Squad Bots for TactiSwarm 2D.

All bots strictly obey the ``BatchObs`` honest-view contract (``self_obs``,
``ray_obs``, ``tokens``, ``token_mask``) with zero access to ``global_state``
or hidden opponent state. Every bot is fully vectorized in NumPy for arbitrary
batch size ``N`` and arbitrary ``team_size`` (``1..12``, e.g. 3v3, 5v5, 8v8,
12v12), running in ``< 1 ms`` per batch at ``N=64, team_size=5``.

Included tactical archetypes:
  - ``RushBot`` (``"rush"``): Aggressive site rusher with 24-ray reactive wall
    avoidance, sprinting site executes, and snappy same-tick aim + fire.
  - ``SiteHoldBot`` (``"hold"``): Disciplined anchor & retaker splitting across
    Sites A and B, holding crossfire angles, reacting to acoustic sound rings,
    pinging spotted enemies, and rotating immediately on pings or armed sites.
  - ``TacticalFlankBot`` (``"tactical"``): Role-specialized squad where Smokers
    pop smoke on contact/chokepoints, Scouts sprint wide flanking lanes and ping
    targets for 2x flank damage, and Breachers push behind smoke to arm/defuse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Type

import numpy as np

from src import bots_native as _bn
from sim.contract import (
    AIM_IDX_ZERO,
    CALLOUT_BOMB,
    CALLOUT_CONTACT,
    CALLOUT_COVER_ME,
    CALLOUT_ENEMY_DOWN,
    CALLOUT_FALL_BACK,
    CALLOUT_GO,
    CALLOUT_HOLD,
    CALLOUT_NEED_FLASH,
    CALLOUT_NEED_HEAL,
    CALLOUT_NEED_SMOKE,
    CALLOUT_NOT_HERE,
    CALLOUT_ROTATE,
    CALLOUT_SILENT,
    CALLOUT_UTIL_OUT,
    CALLOUT_YES,
    DEFAULT_VISION_RANGE,
    EGO_DIR_COS,
    EGO_DIR_SIN,
    EVADE_SHIELD_RUSH,
    EVADE_VAULT,
    MAP_H,
    MAP_W,
    NUM_AIM_DELTAS,
    NUM_AIM_DELTAS_FINE,
    NUM_CALLOUT_ACTS,
    NUM_MOVE_DIRS,
    NUM_RAYS,
    NUM_STANCE_ACTS,
    OBS_POS_SCALE,
    POSTURE_ACT_CROUCH,
    POSTURE_ACT_KEEP,
    POSTURE_ACT_PRONE,
    POSTURE_ACT_STAND,
    ROLE_BREACHER,
    ROLE_SCOUT,
    ROLE_SMOKER,
    SO_AIM_COS,
    SO_AIM_SIN,
    SO_ALIVE,
    SO_ALLIES_ALIVE,
    SO_AMMO_FRAC,
    SO_ARMED_A,
    SO_ARMED_B,
    SO_ARMOR,
    SO_BLIND,
    SO_COVER,
    SO_DEFUSE_PROG,
    SO_DRAW_CD,
    SO_ENEMIES_ALIVE,
    SO_EVADE_CD,
    SO_EVADE_TICKS,
    SO_FIRE_CD,
    SO_FUSE_NORM,
    SO_GUN_READY,
    SO_HAS_HELMET,
    SO_HEALING,
    SO_HP_FRAC,
    SO_IN_SITE,
    SO_IN_SMOKE,
    SO_IS_KNIFE,
    SO_IS_PISTOL,
    SO_LAST_ACT,
    SO_MED_POOL,
    SO_NEARBY_DROP,
    SO_PING_CD,
    SO_PISTOL_AMMO_FRAC,
    SO_PRIMARY_AMMO_FRAC,
    SO_RELOAD_FRAC,
    SO_ROLE_BREACHER,
    SO_ROLE_SCOUT,
    SO_ROLE_SMOKER,
    SO_SHIELD_HP,
    SO_SHIELD_UP,
    SO_SITE_A_DX,
    SO_SITE_A_DY,
    SO_SITE_A_PROG,
    SO_SITE_B_DX,
    SO_SITE_B_DY,
    SO_SITE_B_PROG,
    SO_SMOKE_CD,
    SO_SMOKE_CHARGES,
    SO_SPREAD,
    SO_STAMINA,
    SO_SUPPRESSION,
    SO_TEAM,
    SO_TICK_NORM,
    SO_UTIL_KIND,
    SO_VAULTING,
    SO_VX,
    SO_VY,
    SO_WEAPON_CARBINE,
    SO_WEAPON_DMR,
    SO_WEAPON_SHOTGUN,
    SO_X,
    SO_Y,
    TOK_ALLY,
    TOK_ENEMY_MEM,
    TOK_ENEMY_VIS,
    TOK_PING,
    TOK_SMOKE,
    TOK_SOUND,
    BatchObs,
    slice_batch_obs,
)

# ---------------------------------------------------------------------------
# Exact Observation Schema (bit-exact with sim/tactiswarm_core.c observe_env)
# ---------------------------------------------------------------------------
# self_obs[..., idx] (aliases of canonical sim.contract.SO_* indices)
OBS_X = SO_X                    # a->x / 64.0
OBS_Y = SO_Y                    # a->y / 64.0
OBS_VX = SO_VX                  # a->vx * 0.1
OBS_VY = SO_VY                  # a->vy * 0.1
OBS_AIM_COS = SO_AIM_COS        # cos(aim_rad)
OBS_AIM_SIN = SO_AIM_SIN        # sin(aim_rad)
OBS_HP = SO_HP_FRAC             # hp / max_hp
OBS_STAMINA = SO_STAMINA        # 0..1
OBS_ALIVE = SO_ALIVE            # 1.0 if alive else 0.0
OBS_TEAM = SO_TEAM              # 0.0=C-core team 0 / Red (T-Attack), 1.0=C-core team 1 / Blue (CT-Defend)
OBS_ROLE_BREACHER = SO_ROLE_BREACHER  # one-hot role [10:13]
OBS_ROLE_SMOKER = SO_ROLE_SMOKER
OBS_ROLE_SCOUT = SO_ROLE_SCOUT
OBS_SMOKES = SO_SMOKE_CHARGES   # smoke_charges * 0.5
OBS_FIRE_CD = SO_FIRE_CD        # fire_cd / 6.0
OBS_SMOKE_CD = SO_SMOKE_CD      # smoke_cd * 0.1
OBS_PING_CD = SO_PING_CD        # ping_cd * 0.05
OBS_SITE_A_DX = SO_SITE_A_DX    # (site_a_x - x) / 64.0
OBS_SITE_A_DY = SO_SITE_A_DY    # (site_a_y - y) / 64.0
OBS_SITE_A_PROG = SO_SITE_A_PROG  # 0..1
OBS_SITE_B_DX = SO_SITE_B_DX    # (site_b_x - x) / 64.0
OBS_SITE_B_DY = SO_SITE_B_DY    # (site_b_y - y) / 64.0
OBS_SITE_B_PROG = SO_SITE_B_PROG  # 0..1
OBS_ARMED_A = SO_ARMED_A        # 1.0 if armed_site == 1
OBS_ARMED_B = SO_ARMED_B        # 1.0 if armed_site == 2
OBS_DEFUSE_PROG = SO_DEFUSE_PROG  # 0..1
OBS_FUSE = SO_FUSE_NORM         # fuse_remaining / plant_fuse_ticks
OBS_TIME = SO_TICK_NORM         # tick / max_ticks
OBS_ALLY_ALIVE = SO_ALLIES_ALIVE  # ally_alive / team_size
OBS_ENEMY_ALIVE = SO_ENEMIES_ALIVE  # enemy_alive / team_size
OBS_IN_SITE = SO_IN_SITE        # +1.0 in Site A, -1.0 in Site B, 0.0 else
OBS_LAST_ACT = SO_LAST_ACT      # last_act * 0.25
# Cycle-1 firearm / dispersion & Cycle-2 suppression extensions (SELF_OBS_DIM >= 36)
OBS_AMMO = SO_AMMO_FRAC         # ammo / max_ammo (0..1)
OBS_RELOAD = SO_RELOAD_FRAC     # reload_prog (0..1, >0 while auto-reloading)
OBS_SPREAD = SO_SPREAD          # spread_rad normalized (0..1)
OBS_SUPPRESSION = SO_SUPPRESSION  # suppression level (0..1)
OBS_RESERVED_35 = OBS_SUPPRESSION  # backward-compat alias
# Cycle-3 compound mechanics extensions (SELF_OBS_DIM >= 48)
OBS_CROUCH = SO_COVER           # 1.0 if crouched else 0.0
OBS_VAULT = SO_VAULTING         # 1.0 if vaulting else 0.0
OBS_ARMOR = SO_ARMOR            # armor / max_armor (0..1)
OBS_HELMET = SO_HAS_HELMET      # 1.0 if has_helmet else 0.0
OBS_BLIND = SO_BLIND            # blind_ticks normalized (0..1, >0 when flash-blinded)
OBS_MED_POOL = SO_MED_POOL      # remaining buddy field-heal med_pool (0..1)
OBS_HEALING = SO_HEALING        # 1.0 if currently channeling buddy field-heal
OBS_WEAPON_SHOTGUN = SO_WEAPON_SHOTGUN  # active weapon one-hot [43:46] (tracks scavenged weapons)
OBS_WEAPON_CARBINE = SO_WEAPON_CARBINE
OBS_WEAPON_DMR = SO_WEAPON_DMR
OBS_UTIL_TYPE = SO_UTIL_KIND    # utility type (+1.0=flashbang, 0.0=smoke, -1.0=HE grenade)
OBS_NEARBY_DROP = SO_NEARBY_DROP  # 1.0 if standing over a scavengable weapon drop
# Cycle-5 ballistic shield extensions (SELF_OBS_DIM >= 50)
OBS_SHIELD_HP = SO_SHIELD_HP    # shield_hp / max_shield_hp (0..1)
OBS_SHIELD_UP = SO_SHIELD_UP    # 1.0 if ballistic shield is raised else 0.0
# RFC #128 Slice C2b: ammo economy & CQB secondary/melee extensions (SELF_OBS_DIM >= 56)
OBS_IS_PISTOL = SO_IS_PISTOL    # 1.0 if sidearm pistol equipped else 0.0
OBS_IS_KNIFE = SO_IS_KNIFE      # 1.0 if dry knife equipped else 0.0
OBS_PRIMARY_TOTAL = SO_PRIMARY_AMMO_FRAC  # (primary_ammo + primary_reserve) / primary_initial_total (0..1)
OBS_PISTOL_TOTAL = SO_PISTOL_AMMO_FRAC  # (pistol_ammo + pistol_reserve) / pistol_initial_total (0..1)
OBS_DRAW_CD = SO_DRAW_CD        # draw_cd / 8.0 (0..1)
OBS_IN_SMOKE = SO_IN_SMOKE      # 1.0 if standing inside active smoke cloud else 0.0
# RFC #188 dynamic movement extensions (SELF_OBS_DIM >= 62)
OBS_EVADE_TICKS = SO_EVADE_TICKS  # evade_ticks / 12.0 (>0 during active maneuver)
OBS_EVADE_CD = SO_EVADE_CD      # evade_cd / 32.0
OBS_GUN_READY = SO_GUN_READY    # gun_ready_cd / 8.0

# Issue #119 Slice P0: vectorized posture action codes (stored in bot.last_postures)
_PACT_KEEP = np.uint8(POSTURE_ACT_KEEP)
_PACT_STAND = np.uint8(POSTURE_ACT_STAND)
_PACT_CROUCH = np.uint8(POSTURE_ACT_CROUCH)
_PACT_PRONE = np.uint8(POSTURE_ACT_PRONE)
_PRONE_FIRE_BLOCKED_TICKS = np.uint8(6)

# Weapon-class tactical engagement envelopes (meters)
BREACHER_FIRE_RANGE = np.float32(11.0)       # Shotgun: close gap < 11 m before firing
SCOUT_COUNTER_STRAFE_DIST = np.float32(8.0)  # DMR: pause (move_dir=0) to settle spread at >= 8 m
CARBINE_FIRE_RANGE = np.float32(25.0)        # Carbine: steady walking bursts on lanes
DMR_FIRE_RANGE = np.float32(34.0)            # DMR: long-range precision marksman

# Cycle-2 tactical suppression & pin-and-flank thresholds
SUPPRESSION_EVADE_THRESH = np.float32(0.45)    # self suppression > 0.45 -> strafe / step to cover
ENEMY_SUPPRESSED_THRESH = np.float32(0.30)     # token[15] > 0.30 -> Breacher/Scout swing target
SMOKER_SUPPRESS_MEM_MAX_AGE = np.float32(0.35) # recent memory enemy age_norm for Carbine pinning
DEFUSE_CHANNEL_RADIUS = np.float32(2.4)        # step well inside armed site circle (~4.5m radius)
# Cycle-3 flash/heal/breach thresholds
BLIND_EVADE_THRESH = np.float32(0.02)          # blind_norm > 0.02 -> defensive retreat & strafe
HEAL_ALLY_MAX_HP = np.float32(0.80)            # wounded ally HP threshold for Smoker buddy heal
HEAL_ALLY_SEARCH_DIST = np.float32(5.5)        # Smoker buddy-heal awareness radius (meters)
HEAL_ALLY_PAUSE_DIST = np.float32(2.4)         # pause inside buddy-heal tether range (meters)
HEAL_ALLY_STALL_TICKS = 30                     # drop buddy heal after 30 paused ticks with no med_pool drop (>20 calm_ticks)
HEAL_ALLY_STALL_COOLDOWN = 60                  # initial post-stall cooldown (3.0s); doubles on consecutive stalls
HEAL_ALLY_STALL_MAX_COOLDOWN = 960             # cap exponential backoff cooldown at 960 ticks (48.0s)
HEAL_ALLY_STALL_MAX_SHIFT = 4                  # 60 << 4 == 960 (bounds uint8 streak & shift)
HEAL_ALLY_BLOCKED_SLOTS = 4                    # per-Smoker cache of stalled ally world positions
HEAL_ALLY_BLOCKED_RADIUS = np.float32(0.75)    # match blocked spot within 0.75m (absorbs jitter, frees moved/other allies)
HEAL_MED_DROP_EPS = np.float32(1e-3)           # OBS_MED_POOL drops by 0.025/tick (0.75/30.0) while healing
# Cycle-5 smart flash discipline & ballistic shield-lead thresholds
FLASH_TARGET_MIN_DIST = np.float32(5.5)        # min enemy/memory/sound dist for flashbang (m)
FLASH_TARGET_MAX_DIST = np.float32(15.5)       # max enemy/memory/sound dist for flashbang (m)
FLASH_SITE_MAX_DIST = np.float32(12.5)         # max dist to contested site for entry flash (m)
FLASH_MIN_ROUND_TIME = np.float32(40.0 / 700.0) # tick > 40 (>2s) before site-entry flash
FLASH_MEM_MAX_AGE = np.float32(0.65)           # ignore stale enemy memory for flashes
FLASH_LANDING_DIST = np.float32(8.0)           # projected flashbang pop distance along aim (m)
FLASH_ALLY_SAFE_RADIUS = np.float32(6.5)       # keep teammates >= 6.5m from flash pop point
SHIELD_LEAD_MIN_HP = np.float32(0.15)          # min shield_hp_norm to lead behind shield
SHIELD_LEAD_MIN_DIST = np.float32(7.0)         # min medium-range distance for shield-lead walk
SHIELD_LEAD_MAX_DIST = np.float32(18.0)        # max medium-range distance for shield-lead walk
SHIELD_LETHAL_RANGE = np.float32(7.5)          # drop shield & fire shotgun inside <= 7.5m
# Slice H2a: Scout HE grenade targeting & live HE dodge thresholds
HE_TARGET_MIN_DIST = np.float32(6.5)           # min target dist for Scout HE throw (m)
HE_TARGET_MAX_DIST = np.float32(13.5)          # max target dist for Scout HE throw (m)
HE_MIN_ROUND_TIME = np.float32(40.0 / 700.0)   # tick > 40 (>2s) before Scout HE throw
HE_MEM_MAX_AGE = np.float32(0.35)              # fresh enemy memory age_norm limit for HE
HE_LANDING_DIST = np.float32(9.5)              # projected HE landing distance along aim (m)
HE_ALLY_SAFE_RADIUS = np.float32(6.5)          # keep teammates >= 6.5m from HE landing point
HE_MIN_WALL_CLEAR_M = np.float32(5.0)          # min clear wall distance along aim (m)
HE_DODGE_TRIGGER_DIST = np.float32(6.5)        # sprint radially away when live HE <= 6.5m

# tokens[..., idx] (16 floats; one-hot type in 0..5, relative coords scaled by 1/32)
TOK_DX = 6              # (tx - ax) / 32.0
TOK_DY = 7              # (ty - ay) / 32.0
TOK_EGO_FWD = 8         # (dx*ca + dy*sa) / 32.0
TOK_EGO_RIGHT = 9       # (-dx*sa + dy*ca) / 32.0
TOK_DIST = 10           # dist / 32.0
TOK_ATTR_11 = 11        # hp_norm (agent) / radius*0.1 (smoke) / radius/30 (sound)
TOK_ATTR_12 = 12        # vx*0.1 (vis agent)
TOK_ATTR_13 = 13        # vy*0.1 (vis agent)
TOK_ATTR_14 = 14        # cos(aim_diff) / ttl_norm / sound_kind*0.5
TOK_ATTR_15 = 15        # suppression (vis enemy/ally) / age_norm (mem) / team_sign (smoke) / ttl
TOK_SUPPRESSION = TOK_ATTR_15
TOK_MEM_AGE = TOK_ATTR_15
TOK_POS_SCALE = np.float32(32.0)

# Action constants (bit-exact with tactiswarm_core.c)
# move_dir: 0=idle, 1=E, 2=NE, 3=N, 4=NW, 5=W, 6=SW, 7=S, 8=SE
ACT_WALK = np.uint8(0)
ACT_SPRINT = np.uint8(1)
ACT_FIRE = np.uint8(2)
ACT_SMOKE = np.uint8(3)
ACT_FLASH = ACT_SMOKE  # Breacher utility action (bouncing flashbang)
ACT_UTIL = ACT_SMOKE
ACT_PING = np.uint8(4)
ACT_MELEE = np.uint8(5)
ACT_EVADE = np.uint8(7)  # RFC #188 M2: context maneuver, only under RULE_DYNAMIC_MOVEMENT
ACT_SWITCH_SIDEARM = np.uint8(6)

AIM_CENTER_IDX = np.uint8(3)
AIM_DELTAS_DEG = np.array([-45.0, -15.0, -5.0, 0.0, 5.0, 15.0, 45.0], dtype=np.float32)
AIM_DELTAS_RAD = np.deg2rad(AIM_DELTAS_DEG).astype(np.float32)
# Exact midpoints between adjacent discrete aim deltas for O(1) bin selection
_AIM_BIN_EDGES = np.deg2rad([-30.0, -10.0, -2.5, 2.5, 10.0, 30.0]).astype(np.float32)

# RFC #128 C1a append-order 11-bin fine-aim tables (0..6 legacy verbatim; 7..10 fine)
AIM_DELTAS_FINE_DEG = np.array(
    [-45.0, -15.0, -5.0, 0.0, 5.0, 15.0, 45.0, -2.0, -0.5, 0.5, 2.0],
    dtype=np.float32,
)
AIM_DELTAS_FINE_RAD = np.deg2rad(AIM_DELTAS_FINE_DEG).astype(np.float32)
_AIM_BIN_EDGES_FINE = np.deg2rad(
    [-30.0, -10.0, -3.5, -1.25, -0.25, 0.25, 1.25, 3.5, 10.0, 30.0]
).astype(np.float32)
_FINE_AIM_SORTED_TO_IDX = np.array([0, 1, 2, 7, 8, 3, 9, 10, 4, 5, 6], dtype=np.uint8)

# Exact MOVE_DX / MOVE_DY from sim/tactiswarm_core.c (top-down screen coords: +x=E, -y=N)
_INV_SQRT2 = np.float32(0.70710678)
MOVE_VECS = np.array(
    [
        [0.0, 0.0],                 # 0: idle
        [1.0, 0.0],                 # 1: E
        [_INV_SQRT2, -_INV_SQRT2],  # 2: NE
        [0.0, -1.0],                # 3: N
        [-_INV_SQRT2, -_INV_SQRT2], # 4: NW
        [-1.0, 0.0],                # 5: W
        [-_INV_SQRT2, _INV_SQRT2],  # 6: SW
        [0.0, 1.0],                 # 7: S
        [_INV_SQRT2, _INV_SQRT2],   # 8: SE
    ],
    dtype=np.float32,
)

# 24-ray ego-centric angles across the agent's forward vision cone (100 deg default)
DEFAULT_RAY_FOV_RAD = np.deg2rad(100.0)
RAY_REL_ANGLES = np.linspace(
    -0.5 * DEFAULT_RAY_FOV_RAD,
    0.5 * DEFAULT_RAY_FOV_RAD,
    NUM_RAYS,
    dtype=np.float32,
)
RAY_REL_COS = np.cos(RAY_REL_ANGLES).astype(np.float32)
RAY_REL_SIN = np.sin(RAY_REL_ANGLES).astype(np.float32)
_HALF_RAYS = NUM_RAYS // 2
_INV_NUM_RAYS = np.float32(1.0 / NUM_RAYS)
_INV_HALF_RAYS = np.float32(1.0 / _HALF_RAYS)
_INV_CENTER_RAYS = np.float32(1.0 / 6.0)
_RAY_PROJ = np.ascontiguousarray(np.column_stack((RAY_REL_COS, RAY_REL_SIN)), dtype=np.float32)
_CLR_MAT2 = np.zeros((NUM_RAYS, 2), dtype=np.float32)
_CLR_MAT2[:_HALF_RAYS, 0] = -_INV_HALF_RAYS
_CLR_MAT2[_HALF_RAYS:, 0] = _INV_HALF_RAYS
_CLR_MAT2[_HALF_RAYS - 3 : _HALF_RAYS + 3, 1] = _INV_CENTER_RAYS
_EGO_COS_F32 = np.asarray(EGO_DIR_COS, dtype=np.float32)
_EGO_SIN_F32 = np.asarray(EGO_DIR_SIN, dtype=np.float32)
# Opt-in nav_obs (use_nav_obs_avoid=True) LOW_COVER pocket handling (issue #234):
# - ticks without 0.9 m net progress (the stall escape's oscillation counter) that mark a bot as pinned;
_OSC_PINNED_TICKS = np.uint8(6)
# - lowest goal alignment a cardinal vault may have (slightly sideways vaults still leave a pocket);
_VAULT_MIN_PROG = np.float32(-0.2)
# - ticks before a cardinal vault attempt that did not start a vault may be retried;
_VAULT_RETRY_TICKS = np.uint8(15)
# - the stall escape's "blocked" bar as a fraction of the widest opening, when that opening is narrow;
_ESC_REL_BAR = np.float32(0.75)
# - sectors under 0.05 clearance that make a bot "boxed in", so it escapes after 3 stalled ticks, not 6.
_ESC_BOXED_SECTORS = 6
# World-frame cardinal unit vectors and their discrete move_dir (see _vector_to_move_dir:
# 1=E (+x), 3=N (-y), 5=W (-x), 7=S (+y)); the sim auto-vaults LOW_COVER only along these.
_CARDINAL_VAULT_DIRS = (
    (np.float32(1.0), np.float32(0.0), np.uint8(1)),
    (np.float32(0.0), np.float32(-1.0), np.uint8(3)),
    (np.float32(-1.0), np.float32(0.0), np.uint8(5)),
    (np.float32(0.0), np.float32(1.0), np.uint8(7)),
)
_NAV_EGO_DIRS = np.ascontiguousarray(np.column_stack((_EGO_COS_F32, _EGO_SIN_F32)), dtype=np.float32)

_PI = np.float32(np.pi)
_TWO_PI = np.float32(2.0 * np.pi)
_PI_OVER_8 = np.float32(np.pi / 8.0)
_FOUR_OVER_PI = np.float32(4.0 / np.pi)
_MAP_W_F = np.float32(OBS_POS_SCALE)
_MAP_H_F = np.float32(OBS_POS_SCALE)
_INF_D2 = np.float32(1e12)
_FOUND_D2_THRESH = np.float32(1e11)
_DEG_5 = np.float32(np.deg2rad(5.0))
_DEG_9 = np.float32(np.deg2rad(9.0))
_DEG_10 = np.float32(np.deg2rad(10.0))
_DEG_15 = np.float32(np.deg2rad(15.0))
_COS_DEG_15 = np.float32(np.cos(np.deg2rad(15.0)))
_DEG_40 = np.float32(np.deg2rad(40.0))
_DEG_50 = np.float32(np.deg2rad(50.0))
_COS_DEG_50 = np.float32(np.cos(np.deg2rad(50.0)))
# RFC #128 Slice C2b opt-in CQB thresholds
_CQB_DRAW_CD_THRESH = np.float32(1.5 / 8.0)
_CQB_PISTOL_MAX_RANGE = np.float32(18.0)
_CQB_MELEE_RANGE = np.float32(2.05)
_CQB_MELEE_BLIND_RANGE = np.float32(1.50)
_CQB_BACKSTAB_DOT = np.float32(0.70)
_NAV_MAX_CLEAR_M = np.float32(8.0)

# Hoisted scalar constants to avoid per-tick np.float32 / np.uint8 wrapper allocations
_F0 = np.float32(0.0)
_F1 = np.float32(1.0)
_FM05 = np.float32(-0.5)
_FM1 = np.float32(-1.0)
_HE_SOUND_ATTR14_MIN = np.float32(5.25)        # TS_SOUND_HE_WARN (5.5) & TS_SOUND_HE_BLAST (6.0)
_HE_WARN_ATTR14_MAX = np.float32(5.75)         # TS_SOUND_HE_WARN (5.5) upper bound
_DEFAULT_VR_F = float(DEFAULT_VISION_RANGE)
_RAY_SCALE_FROM_26 = float(26.0 / _DEFAULT_VR_F)
_HE_MIN_WALL_CLEAR_NORM = np.float32(float(HE_MIN_WALL_CLEAR_M) / _DEFAULT_VR_F)
_DOOR_AHEAD_NORM = np.float32(0.16 * _RAY_SCALE_FROM_26)
_SHORT_OBS_NORM = np.float32(0.12 * _RAY_SCALE_FROM_26)
_WALL_IN_FACE_NORM = np.float32(0.11 * _RAY_SCALE_FROM_26)
_RAY_CLEAR_DIFF_THRESH = np.float32(0.03 * _RAY_SCALE_FROM_26)
_AVOID_DIST_DEFAULT = float(0.24 * _RAY_SCALE_FROM_26)
_AVOID_DIST_NAV = float(0.09 * _RAY_SCALE_FROM_26)


def _effective_vision_range(vision_range: float = DEFAULT_VISION_RANGE) -> float:
    """Clamp vision range to match C99 ``fmaxf(1.0f, env->spec.vision_range)``."""
    return max(1.0, float(vision_range))


_HE_SCOUT_RAY_SCALE = np.float32(23.0 / np.deg2rad(120.0))
_F001 = np.float32(0.01)
_F002 = np.float32(0.02)
_F003 = np.float32(0.03)
_F005 = np.float32(0.05)
_F01 = np.float32(0.1)
_F011 = np.float32(0.11)
_F012 = np.float32(0.12)
_F015 = np.float32(0.15)
_F016 = np.float32(0.16)
_F02 = np.float32(0.20)
_F022 = np.float32(0.22)
_F025 = np.float32(0.25)
_F03 = np.float32(0.30)
_F035 = np.float32(0.35)
_F04 = np.float32(0.4)
_F045 = np.float32(0.45)
_F05 = np.float32(0.5)
_F055 = np.float32(0.55)
_F065 = np.float32(0.65)
_F085 = np.float32(0.85)
_F1_35 = np.float32(1.35)
_F1_5 = np.float32(1.5)
_F2 = np.float32(2.0)
_F2_1 = np.float32(2.1)
_F2_2 = np.float32(2.2)
_F2_5 = np.float32(2.5)
_F3 = np.float32(3.0)
_F3_2 = np.float32(3.2)
_F3_5 = np.float32(3.5)
_F3_8 = np.float32(3.8)
_F4 = np.float32(4.0)
_F4_3 = np.float32(4.3)
_F4_4 = np.float32(4.4)
_F4_5 = np.float32(4.5)
_F5 = np.float32(5.0)
_F5_5 = np.float32(5.5)
_F6 = np.float32(6.0)
_F6_25 = np.float32(6.25)
_F6_5 = np.float32(6.5)
_F7 = np.float32(7.0)
_F8 = np.float32(8.0)
_F9 = np.float32(9.0)
_F10 = np.float32(10.0)
_F10_5 = np.float32(10.5)
_F11 = np.float32(11.0)
_F12 = np.float32(12.0)
_F13 = np.float32(13.0)
_F14 = np.float32(14.0)
_F15 = np.float32(15.0)
_F16 = np.float32(16.0)
_F25 = np.float32(25.0)
_FM2_6 = np.float32(-2.6)
_FM3_5 = np.float32(-3.5)
_F1E_3 = np.float32(1e-3)
_F1E_4 = np.float32(1e-4)
_F1E_6 = np.float32(1e-6)
_F1E_8 = np.float32(1e-8)
_F1E6 = np.float32(1e6)
_F_SPEED2_STALL = np.float32(0.0064)
_F_SPEED2_LOW_COVER = np.float32(0.005)
_F_MOVED2_LOW_COVER = np.float32(0.06 * 0.06)
_F_WANT_MOVE2 = np.float32(1.5 * 1.5)
_F_SCOUT_SPEED2 = np.float32(0.0225)
_DEFUSE_CHANNEL_R2 = np.float32(float(DEFUSE_CHANNEL_RADIUS) * float(DEFUSE_CHANNEL_RADIUS))
_RUSH_IN_SITE_R2 = np.float32(2.2 * 2.2)
_HOLD_ANCHOR_R2 = np.float32(1.8 * 1.8)
_STEER_MIN_D2 = np.float32(0.15 * 0.15)
_INV_TOK_POS_SCALE = np.float32(1.0 / 32.0)
_ALLY_LOF_MIN_FWD_N = np.float32(0.2 / 32.0)
_ALLY_LOF_DEFAULT_LAT_N = np.float32(0.85 / 32.0)
_U8_0 = np.uint8(0)
_U8_1 = np.uint8(1)
_U8_2 = np.uint8(2)
_U16_0 = np.uint16(0)
_U16_1 = np.uint16(1)
_STALL_WRAP_AT = np.uint8(32)
_STALL_WRAP_TO = np.uint8(16)
_HEAL_BLK_R2 = np.float32(float(HEAL_ALLY_BLOCKED_RADIUS) * float(HEAL_ALLY_BLOCKED_RADIUS))
_F_BLK_UNSET = np.float32(np.nan)

# Small shape-keyed caches for read-only static arrays
_EMPTY_TOK_CACHE: dict[tuple[int, int], _NearestToken] = {}
_FLAT_BASE_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_FALSE_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}
_TEAM_STATIC_CACHE: dict[int, tuple] = {}


def _get_false_mask(n: int, t: int) -> np.ndarray:
    key = (n, t)
    arr = _FALSE_MASK_CACHE.get(key)
    if arr is None:
        arr = np.zeros(key, dtype=bool)
        arr.flags.writeable = False
        if len(_FALSE_MASK_CACHE) < 64:
            _FALSE_MASK_CACHE[key] = arr
    return arr


def _get_empty_token(n: int, t: int) -> _NearestToken:
    key = (n, t)
    tok = _EMPTY_TOK_CACHE.get(key)
    if tok is None:
        z = np.zeros(key, dtype=np.float32)
        z.flags.writeable = False
        d = np.full(key, _F1E6, dtype=np.float32)
        d.flags.writeable = False
        tok = _NearestToken(
            found=_get_false_mask(n, t),
            dx=z,
            dy=z,
            dist=d,
            attr15=z,
            attr14=z,
            attr11=z,
        )
        if len(_EMPTY_TOK_CACHE) < 64:
            _EMPTY_TOK_CACHE[key] = tok
    return tok


def _get_flat_base(n: int, t: int, max_k: int) -> np.ndarray:
    key = (n, t, max_k)
    arr = _FLAT_BASE_CACHE.get(key)
    if arr is None:
        arr = (np.arange(n * t, dtype=np.intp) * max_k).reshape(n, t)
        arr.flags.writeable = False
        if len(_FLAT_BASE_CACHE) < 256:
            _FLAT_BASE_CACHE[key] = arr
    return arr


def _get_team_static(team_size: int) -> tuple:
    """Return cached read-only per-team_size static arrays."""
    entry = _TEAM_STATIC_CACHE.get(team_size)
    if entry is None:
        slots_i = np.arange(team_size, dtype=np.int32)
        even_mask = (slots_i & 1) == 0
        slot_alt = np.where(even_mask, _F1, _FM1)[None, :]
        fb = (slots_i % 3)[None, :]
        fb_b = fb == ROLE_BREACHER
        fb_sm = fb == ROLE_SMOKER
        fb_sc = fb == ROLE_SCOUT
        per_site_rank = (slots_i // 2).astype(np.float32)
        hold_arc = (
            np.float32(-1.15)
            + per_site_rank * np.float32(1.15)
            + np.where(even_mask, _F0, _F035)
        ).astype(np.float32)
        hold_arc_cos = np.cos(hold_arc)[None, :]
        hold_arc_sin = np.sin(hold_arc)[None, :]
        tac_arc = (
            np.float32(-1.20)
            + per_site_rank * np.float32(1.20)
            + np.where(even_mask, _F0, _F035)
        ).astype(np.float32)
        tac_arc_cos = np.cos(tac_arc)[None, :]
        tac_arc_sin = np.sin(tac_arc)[None, :]
        sc_dir = np.where(even_mask, _F1, np.float32(-0.55))[None, :]
        sm_even = even_mask[None, :]
        slot_frac = (
            ((slots_i.astype(np.float32) + _F05) / np.float32(max(1, team_size))) - _F05
        )[None, :]
        entry = (
            slots_i,
            slot_alt,
            fb_b,
            fb_sm,
            fb_sc,
            hold_arc_cos,
            hold_arc_sin,
            tac_arc_cos,
            tac_arc_sin,
            sc_dir,
            sm_even,
            slot_frac,
        )
        for a in entry:
            a.flags.writeable = False
        if len(_TEAM_STATIC_CACHE) < 32:
            _TEAM_STATIC_CACHE[team_size] = entry
    return entry


def _wrap_angle(ang: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to ``[-pi, pi]``."""
    return (ang + _PI) % _TWO_PI - _PI


def _select_aim_idx(delta_rad: np.ndarray, *, fine_aim: bool = False) -> np.ndarray:
    """Pick the closest discrete ``aim_idx`` (0..6, or 0..10 when ``fine_aim=True``) via exact midpoint bins."""
    if fine_aim:
        return _FINE_AIM_SORTED_TO_IDX[np.searchsorted(_AIM_BIN_EDGES_FINE, delta_rad)]
    return np.searchsorted(_AIM_BIN_EDGES, delta_rad).astype(np.uint8)


def _vector_to_move_dir(
    dx: np.ndarray,
    dy: np.ndarray,
    deadzone: float = 0.15,
) -> np.ndarray:
    """Map desired world movement vector ``(dx, dy)`` to discrete ``move_dir`` (0..8)."""
    mag2 = dx * dx + dy * dy
    active = mag2 > np.float32(deadzone * deadzone)
    if not active.any():
        return np.zeros(dx.shape, dtype=np.uint8)
    ang = np.arctan2(-dy, dx)
    best_dir = ((np.floor((ang + _PI_OVER_8) * _FOUR_OVER_PI).astype(np.int32) & 7) + 1).astype(
        np.uint8
    )
    if active.all():
        return best_dir
    return np.where(active, best_dir, _U8_0)


def world_to_ego_move_dir(
    move_dirs: np.ndarray,
    aim_cos: np.ndarray,
    aim_sin: np.ndarray,
    aim_deltas: np.ndarray,
    *,
    stance_acts: np.ndarray | None = None,
    stamina: np.ndarray | None = None,
    suppression: np.ndarray | None = None,
    realism: bool | np.ndarray = False,
    dynamic_movement: bool | np.ndarray = False,
    posture: np.ndarray | None = None,
    evade_ticks: np.ndarray | None = None,
    evade_kind: np.ndarray | None = None,
    fine_aim: bool = False,
) -> np.ndarray:
    """Convert world-frame discrete ``move_dir`` (0..8) to egocentric heading-frame ``move_dir`` (0..8).

    Exact inverse of ``sim/tactiswarm_core.c`` post-turn ego rotation
    ``R(post_aim) * [EGO_DIR_COS, EGO_DIR_SIN]^T``. Mirrors ``sim/core_step.inc`` turn caps:
    when ``realism`` is active, ``±15 deg`` on forward sprinting
    (``stance == ACT_SPRINT``, ``stamina > 0.05``, ``pre_align >= 0.5``) and heavy suppression
    (``suppression >= 0.50``); when ``dynamic_movement`` is active, ``±15 deg`` on heavy
    suppression and prone posture (``posture >= 0.75``), and during active evade maneuvers
    (``evade_ticks > 0``) ``±15 deg`` for shield_rush/vault or ``±5 deg`` for other evades.
    """
    m_raw = np.asarray(move_dirs, dtype=np.uint8)
    m_safe = np.where(m_raw < np.uint8(NUM_MOVE_DIRS), m_raw, _U8_0)
    ca = np.asarray(aim_cos, dtype=np.float32)
    sa = np.asarray(aim_sin, dtype=np.float32)
    ad_raw = np.asarray(aim_deltas, dtype=np.int64)
    n_aim = NUM_AIM_DELTAS_FINE if fine_aim else NUM_AIM_DELTAS
    aim_table = AIM_DELTAS_FINE_RAD if fine_aim else AIM_DELTAS_RAD
    ad_safe = np.where((ad_raw >= 0) & (ad_raw < n_aim), ad_raw, AIM_IDX_ZERO)

    wx = MOVE_VECS[m_safe, 0]
    wy = MOVE_VECS[m_safe, 1]
    d_aim = aim_table[ad_safe]

    if isinstance(realism, (bool, np.bool_)):
        realism_mask: np.ndarray | None = None
        realism_on = bool(realism)
    else:
        realism_mask = np.asarray(realism, dtype=bool)
        realism_on = bool(np.any(realism_mask))

    if isinstance(dynamic_movement, (bool, np.bool_)):
        dyn_mask: np.ndarray | None = None
        dyn_on = bool(dynamic_movement)
    else:
        dyn_mask = np.asarray(dynamic_movement, dtype=bool)
        dyn_on = bool(np.any(dyn_mask))

    if realism_on or dyn_on:
        cap_15 = np.zeros(
            np.broadcast_shapes(m_safe.shape, ca.shape, sa.shape, ad_safe.shape),
            dtype=bool,
        )
        if realism_on and stance_acts is not None and stamina is not None:
            st_u8 = np.asarray(stance_acts, dtype=np.uint8)
            stam_f = np.asarray(stamina, dtype=np.float32)
            pre_align = wx * ca + wy * sa
            want_fwd_sprint = (
                (st_u8 == ACT_SPRINT)
                & (m_safe != _U8_0)
                & (stam_f > _F005)
                & (pre_align >= _F05)
            )
            if realism_mask is not None:
                want_fwd_sprint = want_fwd_sprint & realism_mask
            cap_15 = cap_15 | want_fwd_sprint
        if suppression is not None:
            supp_hit = np.asarray(suppression, dtype=np.float32) >= _F05
            if realism_on and dyn_on:
                if realism_mask is not None and dyn_mask is not None:
                    supp_hit = supp_hit & (realism_mask | dyn_mask)
            elif realism_on and realism_mask is not None:
                supp_hit = supp_hit & realism_mask
            elif dyn_on and dyn_mask is not None:
                supp_hit = supp_hit & dyn_mask
            cap_15 = cap_15 | supp_hit
        if dyn_on and posture is not None:
            prone_hit = np.asarray(posture, dtype=np.float32) >= np.float32(0.75)
            if dyn_mask is not None:
                prone_hit = prone_hit & dyn_mask
            cap_15 = cap_15 | prone_hit
        if np.any(cap_15):
            d_aim = np.where(cap_15, np.clip(d_aim, -_DEG_15, _DEG_15), d_aim)
        if dyn_on and evade_ticks is not None and evade_kind is not None:
            ev_on = np.asarray(evade_ticks, dtype=np.float32) > np.float32(0.0)
            if dyn_mask is not None:
                ev_on = ev_on & dyn_mask
            if np.any(ev_on):
                ev_k = np.rint(np.asarray(evade_kind, dtype=np.float32) * np.float32(6.0))
                wide_ev = (ev_k == np.float32(EVADE_SHIELD_RUSH)) | (ev_k == np.float32(EVADE_VAULT))
                ev_cap = np.where(wide_ev, _DEG_15, _DEG_5)
                d_aim = np.where(ev_on, np.clip(d_aim, -ev_cap, ev_cap), d_aim)

    post_aim = np.arctan2(sa, ca) + d_aim
    pc = np.cos(post_aim)
    ps = np.sin(post_aim)
    efwd = wx * pc + wy * ps
    eright = -wx * ps + wy * pc
    rel_ang = np.arctan2(eright, efwd)
    ego = ((np.floor((rel_ang + _PI_OVER_8) * _FOUR_OVER_PI).astype(np.int32) & 7) + 1).astype(
        np.uint8
    )
    return np.where(m_safe == _U8_0, _U8_0, ego).astype(np.uint8, copy=False)


@dataclass(slots=True)
class _NearestToken:
    found: np.ndarray   # [N, T] bool
    dx: np.ndarray      # [N, T] float32 (meters)
    dy: np.ndarray      # [N, T] float32 (meters)
    dist: np.ndarray    # [N, T] float32 (meters)
    attr15: np.ndarray  # [N, T] float32 (suppression for vis enemy / age_norm for mem)
    any_found: bool = False
    all_found: bool = False
    attr14: np.ndarray | None = None  # [N, T] float32 (sound_kind*0.5 or enemy aim dot when populated)
    attr11: np.ndarray | None = None  # [N, T] float32 (enemy hp_norm when populated)


class _TokenIndex:
    """Single-pass precomputed distance index over active prefix ``tokens[N, T, :max_k]``."""

    __slots__ = (
        "tokens",
        "active",
        "_all_active",
        "shape_nt",
        "max_k",
        "_d2_m",
        "_dx_m",
        "_dy_m",
        "_dx_m_flat",
        "_dy_m_flat",
        "_a15_flat",
        "_a14_flat",
        "_a11_flat",
        "_flat_base",
        "_is_ally",
        "_has_ally",
        "_is_enemy_vis",
        "_has_enemy_vis",
        "_empty",
        "_nat",
        "_raw",
    )

    def __init__(self, tokens: np.ndarray, token_mask: np.ndarray) -> None:
        n, t = tokens.shape[0], tokens.shape[1]
        self.shape_nt = (n, t)
        self._empty = _get_empty_token(n, t)
        # Native kernels (src/bots_native.py) answer the nearest-token queries straight from the raw arrays; the
        # NumPy state below is then built only if a NumPy-path method needs it (_init_np).
        self._nat = _bn.tok_index(tokens, token_mask) if _bn.LIB is not None else None
        self._raw = (tokens, token_mask)
        self.max_k = -1
        if self._nat is None:
            self._init_np()

    def _init_np(self) -> None:
        tokens, token_mask = self._raw
        used_k = np.flatnonzero(token_mask.any(axis=(0, 1)))
        if used_k.size == 0:
            self.max_k = 0
            self.tokens = tokens[:, :, :0, :]
            self.active = token_mask[:, :, :0] != 0
            self._all_active = False
        else:
            self.max_k = int(used_k[-1]) + 1
            self.tokens = tokens[:, :, : self.max_k, :]
            self.active = token_mask[:, :, : self.max_k] != 0
            self._all_active = bool(self.active.all())
        self._d2_m: np.ndarray | None = None
        self._dx_m: np.ndarray | None = None
        self._dy_m: np.ndarray | None = None
        self._dx_m_flat: np.ndarray | None = None
        self._dy_m_flat: np.ndarray | None = None
        self._a15_flat: np.ndarray | None = None
        self._a14_flat: np.ndarray | None = None
        self._a11_flat: np.ndarray | None = None
        self._flat_base: np.ndarray | None = None
        self._is_ally: np.ndarray | None = None
        self._has_ally: bool | None = None
        self._is_enemy_vis: np.ndarray | None = None
        self._has_enemy_vis: bool | None = None

    def _ensure_geom(self) -> None:
        if self.max_k < 0:
            self._init_np()
        if self._d2_m is not None:
            return
        dx_m = self.tokens[..., TOK_DX] * TOK_POS_SCALE
        dy_m = self.tokens[..., TOK_DY] * TOK_POS_SCALE
        self._dx_m = dx_m
        self._dy_m = dy_m
        self._dx_m_flat = dx_m.ravel()
        self._dy_m_flat = dy_m.ravel()
        self._d2_m = dx_m * dx_m + dy_m * dy_m
        self._a15_flat = np.ascontiguousarray(self.tokens[..., TOK_ATTR_15]).ravel()
        n, t = self.shape_nt
        self._flat_base = _get_flat_base(n, t, self.max_k)

    def _ensure_ally(self) -> bool:
        if self.max_k < 0:
            self._init_np()
        if self._has_ally is None:
            if self.max_k == 0:
                self._has_ally = False
            else:
                is_ally = self.tokens[..., TOK_ALLY] > _F05
                if not self._all_active:
                    is_ally = self.active & is_ally
                self._is_ally = is_ally
                self._has_ally = bool(is_ally.any())
        return self._has_ally

    def _select_nearest_from_mask(
        self,
        valid: np.ndarray,
        *,
        known_any: bool = False,
        include_vis_attrs: bool = False,
    ) -> _NearestToken:
        if not known_any and not valid.any():
            return self._empty
        self._ensure_geom()
        masked_d2 = np.where(valid, self._d2_m, _INF_D2)
        best_k = masked_d2.argmin(axis=-1)
        flat_idx = self._flat_base + best_k
        best_d2 = masked_d2.ravel()[flat_idx]
        found = best_d2 < _FOUND_D2_THRESH
        best_a14: np.ndarray | None = None
        best_a11: np.ndarray | None = None
        if include_vis_attrs:
            if self._a14_flat is None:
                self._a14_flat = np.ascontiguousarray(self.tokens[..., TOK_ATTR_14]).ravel()
            if self._a11_flat is None:
                self._a11_flat = np.ascontiguousarray(self.tokens[..., TOK_ATTR_11]).ravel()
            best_a14 = self._a14_flat[flat_idx]
            best_a11 = self._a11_flat[flat_idx]
        if found.all():
            return _NearestToken(
                found=found,
                dx=self._dx_m_flat[flat_idx],
                dy=self._dy_m_flat[flat_idx],
                dist=np.sqrt(best_d2),
                attr15=self._a15_flat[flat_idx],
                any_found=True,
                all_found=True,
                attr14=best_a14,
                attr11=best_a11,
            )
        best_dx = np.where(found, self._dx_m_flat[flat_idx], _F0)
        best_dy = np.where(found, self._dy_m_flat[flat_idx], _F0)
        best_dist = np.where(found, np.sqrt(np.minimum(best_d2, _FOUND_D2_THRESH)), _F1E6)
        best_attr15 = np.where(found, self._a15_flat[flat_idx], _F0)
        if include_vis_attrs:
            assert best_a14 is not None and best_a11 is not None
            best_a14 = np.where(found, best_a14, _F0)
            best_a11 = np.where(found, best_a11, _F0)
        return _NearestToken(
            found=found,
            dx=best_dx,
            dy=best_dy,
            dist=best_dist,
            attr15=best_attr15,
            any_found=True,
            all_found=False,
            attr14=best_a14,
            attr11=best_a11,
        )

    def _nat_query(self, q: int, *, a14: bool = False, a11: bool = False) -> _NearestToken:
        """Wrap slot ``q`` of the native index like the NumPy method's result (same values and flags)."""
        n_valid, found_all, out_all = self._nat
        if n_valid[q] == 0:
            return self._empty
        found = found_all[q]
        out = out_all[q]
        return _NearestToken(
            found=found,
            dx=out[0],
            dy=out[1],
            dist=out[2],
            attr15=out[3],
            any_found=True,
            all_found=bool(found.all()),
            attr14=out[4] if a14 else None,
            attr11=out[5] if a11 else None,
        )

    def nearest(self, tok_type: int, *, include_vis_attrs: bool = False) -> _NearestToken:
        tok_type = int(tok_type)
        if not 0 <= tok_type <= _bn.TYPE_MAX:  # a native slot past TYPE_MAX is a different query
            raise ValueError(f"nearest() takes a token type in 0..{_bn.TYPE_MAX}, got {tok_type}")
        if self._nat is not None:
            return self._nat_query(tok_type, a14=include_vis_attrs, a11=include_vis_attrs)
        if self.max_k == 0:
            return self._empty
        valid = self.tokens[..., tok_type] > _F05
        if tok_type == TOK_PING:
            # RFC Team Communication §6.6: received calls share TOK_PING slot with f11 == 0.5;
            # genuine tactical pings always have f11 == 1.0.
            valid = valid & (self.tokens[..., TOK_ATTR_11] > np.float32(0.75))
        if not self._all_active:
            valid = self.active & valid
        if tok_type == TOK_ENEMY_VIS:
            self._is_enemy_vis = valid
            has_ev = bool(valid.any())
            self._has_enemy_vis = has_ev
            if not has_ev:
                return self._empty
            return self._select_nearest_from_mask(
                valid, known_any=True, include_vis_attrs=include_vis_attrs
            )
        return self._select_nearest_from_mask(valid, include_vis_attrs=include_vis_attrs)

    def nearest_threat_sound(self) -> _NearestToken:
        """Return nearest credible enemy sound token, filtering own/ally footsteps & proximity sounds.

        Filters out:
          - Own self-proximity footsteps (``attr14 < 0.25`` and ``dist < 2.5m``) and
            own self-proximity non-footstep sounds (``attr14 >= 0.25`` and ``dist < 2.0m``).
          - Ally-colocated footsteps within ``<= 5.0m`` of any active ``TOK_ALLY`` token
            (covering radio lag + Scout sprint drift) and ally-colocated non-footstep
            sounds within ``<= 2.5m`` of any active ``TOK_ALLY`` token.

        Populates ``attr14`` (``sound_kind * 0.5``) on the returned ``_NearestToken``.
        """
        if self._nat is not None:
            return self._nat_query(_bn.Q_THREAT_SOUND, a14=True)
        if self.max_k == 0:
            return self._empty
        # Exclude HE_WARN (11 -> 5.5) and HE_BLAST (12 -> 6.0) so bots never aim at,
        # rotate toward, or flashbang live HE grenades.
        is_snd = (self.tokens[..., TOK_SOUND] > _F05) & (
            self.tokens[..., TOK_ATTR_14] < _HE_SOUND_ATTR14_MIN
        )
        if not self._all_active:
            is_snd = self.active & is_snd
        snd_k = np.flatnonzero(is_snd.any(axis=(0, 1)))
        if snd_k.size == 0:
            return self._empty
        self._ensure_geom()
        assert self._d2_m is not None and self._dx_m is not None and self._dy_m is not None

        if snd_k.size == 1:
            ks = int(snd_k[0])
            s_valid = is_snd[:, :, ks]
            s_dx = self._dx_m[:, :, ks]
            s_dy = self._dy_m[:, :, ks]
            s_d2 = self._d2_m[:, :, ks]
            s_a14 = self.tokens[:, :, ks, TOK_ATTR_14]
            s_step = s_a14 < _F025
            s_valid = s_valid & np.where(s_step, s_d2 >= _F6_25, s_d2 >= _F4)
            if not s_valid.any():
                return self._empty
            if self._ensure_ally():
                assert self._is_ally is not None
                adx = self._dx_m - s_dx[..., None]
                ady = self._dy_m - s_dy[..., None]
                ally_r2 = np.where(s_step, _F25, _F6_25)[..., None]
                near_ally = (self._is_ally & ((adx * adx + ady * ady) <= ally_r2)).any(axis=-1)
                s_valid = s_valid & (~near_ally)
                if not s_valid.any():
                    return self._empty
            s_a15 = self.tokens[:, :, ks, TOK_ATTR_15]
            # Same cutoff as the argmin paths: a sound at least sqrt(1e11) m away (or at ±inf) is a candidate but
            # not found, so the result stays non-empty, as in the multi-column branch and the native kernel.
            found = s_valid & (s_d2 < _FOUND_D2_THRESH)
            if found.all():
                return _NearestToken(
                    found=found,
                    dx=s_dx,
                    dy=s_dy,
                    dist=np.sqrt(s_d2),
                    attr15=s_a15,
                    any_found=True,
                    all_found=True,
                    attr14=s_a14,
                )
            return _NearestToken(
                found=found,
                dx=np.where(found, s_dx, _F0),
                dy=np.where(found, s_dy, _F0),
                dist=np.where(found, np.sqrt(s_d2), _F1E6),
                attr15=np.where(found, s_a15, _F0),
                any_found=True,
                all_found=False,
                attr14=np.where(found, s_a14, _F0),
            )

        s_valid = is_snd[:, :, snd_k]
        s_d2 = self._d2_m[:, :, snd_k]
        s_a14 = self.tokens[:, :, snd_k, TOK_ATTR_14]
        s_step = s_a14 < _F025
        # Drop own self-proximity sounds (<2.5m for footsteps, <2.0m for non-footsteps)
        s_valid = s_valid & np.where(s_step, s_d2 >= _F6_25, s_d2 >= _F4)
        if not s_valid.any():
            return self._empty
        s_dx_sub = self._dx_m[:, :, snd_k]
        s_dy_sub = self._dy_m[:, :, snd_k]
        # Drop sounds colocated with any active ally token (<=5.0m footsteps, <=2.5m non-footsteps)
        if self._ensure_ally():
            assert self._is_ally is not None
            ally_k = np.flatnonzero(self._is_ally.any(axis=(0, 1)))
            diff_x = s_dx_sub[..., None] - self._dx_m[:, :, None, ally_k]
            diff_y = s_dy_sub[..., None] - self._dy_m[:, :, None, ally_k]
            d2_sa = diff_x * diff_x + diff_y * diff_y
            ally_r2 = np.where(s_step, _F25, _F6_25)[..., None]
            near_ally = (self._is_ally[:, :, None, ally_k] & (d2_sa <= ally_r2)).any(axis=-1)
            s_valid = s_valid & (~near_ally)
            if not s_valid.any():
                return self._empty

        n, t = self.shape_nt
        s_cnt = int(snd_k.size)
        masked_d2 = np.where(s_valid, s_d2, _INF_D2)
        best_s = masked_d2.argmin(axis=-1)
        flat_idx = _get_flat_base(n, t, s_cnt) + best_s
        best_d2 = masked_d2.ravel()[flat_idx]
        found = best_d2 < _FOUND_D2_THRESH
        s_a15 = self.tokens[:, :, snd_k, TOK_ATTR_15]
        dx_pick = s_dx_sub.ravel()[flat_idx]
        dy_pick = s_dy_sub.ravel()[flat_idx]
        a14_pick = s_a14.ravel()[flat_idx]
        a15_pick = s_a15.ravel()[flat_idx]
        if found.all():
            return _NearestToken(
                found=found,
                dx=dx_pick,
                dy=dy_pick,
                dist=np.sqrt(best_d2),
                attr15=a15_pick,
                any_found=True,
                all_found=True,
                attr14=a14_pick,
            )
        return _NearestToken(
            found=found,
            dx=np.where(found, dx_pick, _F0),
            dy=np.where(found, dy_pick, _F0),
            dist=np.where(found, np.sqrt(np.minimum(best_d2, _FOUND_D2_THRESH)), _F1E6),
            attr15=np.where(found, a15_pick, _F0),
            any_found=True,
            all_found=False,
            attr14=np.where(found, a14_pick, _F0),
        )

    def nearest_he_warning(self) -> _NearestToken:
        """Return nearest live HE grenade warning token (TS_TOK_SOUND, 5.25 <= attr14 <= 5.75).

        Applies zero self-proximity (<2.0m) or ally-proximity (<=2.5m) drop so a live
        HE grenade at a bot's own feet or beside a teammate is always detected.
        """
        if self._nat is not None:
            return self._nat_query(_bn.Q_HE_WARNING)
        if self.max_k == 0:
            return self._empty
        a14 = self.tokens[..., TOK_ATTR_14]
        valid = (
            (self.tokens[..., TOK_SOUND] > _F05)
            & (a14 >= _HE_SOUND_ATTR14_MIN)
            & (a14 <= _HE_WARN_ATTR14_MAX)
        )
        if not self._all_active:
            valid = self.active & valid
        if not valid.any():
            return self._empty
        return self._select_nearest_from_mask(valid, known_any=True)

    def nearest_suppressed_enemy(
        self, min_supp: float = 0.30, *, include_vis_attrs: bool = False
    ) -> _NearestToken:
        """Return nearest visible enemy whose suppression ``token[15]`` exceeds ``min_supp``."""
        if self._nat is not None and float(np.float32(min_supp)) == _bn.TOK_INDEX_PARAMS[0]:
            return self._nat_query(_bn.Q_SUPP_ENEMY, a14=include_vis_attrs, a11=include_vis_attrs)
        if self.max_k < 0:
            self._init_np()
        if self.max_k == 0:
            return self._empty
        if self._has_enemy_vis is False:
            return self._empty
        is_ev = self._is_enemy_vis
        if is_ev is None:
            is_ev = self.tokens[..., TOK_ENEMY_VIS] > _F05
            if not self._all_active:
                is_ev = self.active & is_ev
            self._is_enemy_vis = is_ev
            self._has_enemy_vis = bool(is_ev.any())
            if not self._has_enemy_vis:
                return self._empty
        valid = is_ev & (self.tokens[..., TOK_SUPPRESSION] > np.float32(min_supp))
        return self._select_nearest_from_mask(valid, include_vis_attrs=include_vis_attrs)

    def nearest_wounded_ally(
        self,
        min_hp: float = 0.01,
        max_hp: float = 0.80,
        max_dist: float = 5.5,
    ) -> _NearestToken:
        """Return nearest live wounded teammate within ``max_dist`` meters for buddy field-heal."""
        if self._nat is not None and (
            float(np.float32(min_hp)),
            float(np.float32(max_hp)),
            float(np.float32(max_dist * float(_INV_TOK_POS_SCALE))),
        ) == _bn.TOK_INDEX_PARAMS[1:]:
            return self._nat_query(_bn.Q_WOUNDED_ALLY)
        if not self._ensure_ally():
            return self._empty
        hp_norm = self.tokens[..., TOK_ATTR_11]
        valid = (
            self._is_ally
            & (hp_norm > np.float32(min_hp))
            & (hp_norm < np.float32(max_hp))
            & (self.tokens[..., TOK_DIST] <= np.float32(max_dist * float(_INV_TOK_POS_SCALE)))
        )
        return self._select_nearest_from_mask(valid)

    def nearest_wounded_ally_unblocked(
        self,
        self_x: np.ndarray,
        self_y: np.ndarray,
        blk_x: np.ndarray,
        blk_y: np.ndarray,
        blk_cd: np.ndarray,
        *,
        row_mask: np.ndarray | None = None,
        min_hp: float = 0.01,
        max_hp: float = 0.80,
        max_dist: float = 5.5,
    ) -> _NearestToken:
        """Return nearest wounded ally not within ``HEAL_ALLY_BLOCKED_RADIUS`` of active blocked spots.

        Evaluates on the lazy NumPy token state so native mode stays bit-exact with the NumPy
        reference path without changing the ``ts_bot_tok_index`` C ABI. When ``row_mask`` is
        given, only those ``[N, T]`` rows are considered.
        """
        if not self._ensure_ally():
            return self._empty
        hp_norm = self.tokens[..., TOK_ATTR_11]
        valid = (
            self._is_ally
            & (hp_norm > np.float32(min_hp))
            & (hp_norm < np.float32(max_hp))
            & (self.tokens[..., TOK_DIST] <= np.float32(max_dist * float(_INV_TOK_POS_SCALE)))
        )
        if row_mask is not None:
            valid = valid & row_mask[..., None]
        if not valid.any():
            return self._empty
        self._ensure_geom()
        assert self._dx_m is not None and self._dy_m is not None
        active_blk = (blk_cd > _U16_0) & np.isfinite(blk_x) & np.isfinite(blk_y)
        check_rows = valid.any(axis=-1) & active_blk.any(axis=-1)
        if check_rows.any():
            rr, cc = np.nonzero(check_rows)
            v_sub = valid[rr, cc]
            ab_sub = active_blk[rr, cc]
            cwx = self_x[rr, cc, None] + self._dx_m[rr, cc]
            cwy = self_y[rr, cc, None] + self._dy_m[rr, cc]
            c_fin = v_sub & np.isfinite(cwx) & np.isfinite(cwy)
            safe_cx = np.where(c_fin, cwx, _F0)[..., None]
            safe_cy = np.where(c_fin, cwy, _F0)[..., None]
            safe_bx = np.where(ab_sub, blk_x[rr, cc], _F0)[:, None, :]
            safe_by = np.where(ab_sub, blk_y[rr, cc], _F0)[:, None, :]
            dx = safe_cx - safe_bx
            dy = safe_cy - safe_by
            blocked_sub = (
                c_fin[..., None] & ab_sub[:, None, :] & ((dx * dx + dy * dy) < _HEAL_BLK_R2)
            ).any(axis=-1)
            if blocked_sub.any():
                valid[rr, cc] = v_sub & (~blocked_sub)
        return self._select_nearest_from_mask(valid)

    def ally_in_line_of_fire(
        self,
        enemy_found: np.ndarray,
        target_dist: np.ndarray,
        corridor_m: float = 0.85,
    ) -> np.ndarray:
        """Return ``[N, T]`` bool mask where a teammate lies directly between self and target."""
        if not enemy_found.any() or not self._ensure_ally():
            return self._empty.found
        fwd_n = self.tokens[..., TOK_EGO_FWD]
        lat_n = np.abs(self.tokens[..., TOK_EGO_RIGHT])
        lat_lim = (
            _ALLY_LOF_DEFAULT_LAT_N
            if corridor_m == 0.85
            else np.float32(corridor_m * float(_INV_TOK_POS_SCALE))
        )
        blocking = (
            self._is_ally
            & (fwd_n > _ALLY_LOF_MIN_FWD_N)
            & (fwd_n < (target_dist * _INV_TOK_POS_SCALE)[..., None])
            & (lat_n < lat_lim)
        )
        return blocking.any(axis=-1)

    def ally_near_point(
        self,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        radius_m: float = 6.5,
    ) -> np.ndarray:
        """Return ``[N, T]`` bool mask where any teammate lies within ``radius_m`` of ``(rel_x, rel_y)``."""
        if not self._ensure_ally():
            return self._empty.found
        self._ensure_geom()
        adx = self._dx_m - rel_x[..., None]
        ady = self._dy_m - rel_y[..., None]
        r2 = np.float32(radius_m * radius_m)
        return (self._is_ally & ((adx * adx + ady * ady) <= r2)).any(axis=-1)

    def ally_closer_to_point(
        self,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        self_dist: np.ndarray,
        max_dist: float = 5.0,
        margin: float = 0.20,
    ) -> np.ndarray:
        """Return ``[N, T]`` bool mask where an alive ally token is strictly closer to ``(rel_x, rel_y)``."""
        if not self._ensure_ally():
            return self._empty.found
        is_alive_ally = self._is_ally & (self.tokens[..., TOK_ATTR_11] > _F001)
        if not is_alive_ally.any():
            return self._empty.found
        self._ensure_geom()
        adx = self._dx_m - rel_x[..., None]
        ady = self._dy_m - rel_y[..., None]
        thresh = np.minimum(self_dist - np.float32(margin), np.float32(max_dist))
        t2 = (thresh * thresh)[..., None]
        return (is_alive_ally & (thresh[..., None] > _F0) & ((adx * adx + ady * ady) < t2)).any(axis=-1)

    def ping_near_point(
        self, tx_m: np.ndarray, ty_m: np.ndarray, radius_m: float = 6.0
    ) -> np.ndarray:
        """Return bool ``[N, T]`` where any active team TS_TOK_PING is within ``radius_m`` of ``(tx_m, ty_m)``."""
        if self.max_k < 0:
            self._init_np()
        if self.max_k == 0:
            return self._empty.found
        is_ping = (self.tokens[..., TOK_PING] > _F05) & (
            self.tokens[..., TOK_ATTR_11] > np.float32(0.75)
        )
        if not self._all_active:
            is_ping = self.active & is_ping
        if not is_ping.any():
            return self._empty.found
        self._ensure_geom()
        assert self._dx_m is not None and self._dy_m is not None
        ex = self._dx_m - tx_m[..., None]
        ey = self._dy_m - ty_m[..., None]
        return (is_ping & ((ex * ex + ey * ey) <= np.float32(radius_m * radius_m))).any(axis=-1)

    def count_enemy_cues_per_site(
        self,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        *,
        vis_radius: float = 20.0,
        sound_radius: float = 16.0,
        ping_radius: float = 18.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Count per-agent Honest-View enemy cues closer to Site A vs Site B.

        Returns ``(vis_a, vis_b, total_a, total_b)`` of shape ``[N, T]`` (int32),
        where ``total_*`` counts distinct ``TOK_ENEMY_VIS``, ``TOK_SOUND``, and
        ``TOK_PING`` tokens within their respective site radii.
        """
        n, t = self.shape_nt
        if self.max_k < 0:
            self._init_np()
        if self.max_k == 0:
            z = np.zeros((n, t), dtype=np.int32)
            return z, z, z, z
        is_vis = self.tokens[..., TOK_ENEMY_VIS] > _F05
        is_snd = self.tokens[..., TOK_SOUND] > _F05
        is_png = (self.tokens[..., TOK_PING] > _F05) & (
            self.tokens[..., TOK_ATTR_11] > np.float32(0.75)
        )
        if not self._all_active:
            is_vis = self.active & is_vis
            is_snd = self.active & is_snd
            is_png = self.active & is_png
        any_cue = is_vis | is_snd | is_png
        if not any_cue.any():
            z = np.zeros((n, t), dtype=np.int32)
            return z, z, z, z
        self._ensure_geom()
        assert self._dx_m is not None and self._dy_m is not None
        # Exclude footsteps (sound_kind==0, TOK_ATTR_14 < 0.25), HE sounds (attr14 >= 5.25),
        # self-colocated sounds (<2.0m), and sounds colocated with any visible/nearby ally
        # token (<=2.5m) so own-team sprinting and HE warnings never false-trigger rotations.
        if is_snd.any():
            a14 = self.tokens[..., TOK_ATTR_14]
            is_snd = (
                is_snd
                & (a14 >= _F025)
                & (a14 < _HE_SOUND_ATTR14_MIN)
                & (self._d2_m >= _F4)
            )
            if is_snd.any() and self._ensure_ally():
                assert self._is_ally is not None
                # Check if each sound token sits within 2.5m of any active ally token
                s_dx = self._dx_m[..., :, None] - self._dx_m[..., None, :]
                s_dy = self._dy_m[..., :, None] - self._dy_m[..., None, :]
                near_ally = (
                    self._is_ally[..., None, :]
                    & ((s_dx * s_dx + s_dy * s_dy) <= np.float32(6.25))
                ).any(axis=-1)
                is_snd = is_snd & (~near_ally)
        da2 = (self._dx_m - site_a_dx[..., None]) ** 2 + (self._dy_m - site_a_dy[..., None]) ** 2
        db2 = (self._dx_m - site_b_dx[..., None]) ** 2 + (self._dy_m - site_b_dy[..., None]) ** 2
        near_a = da2 <= db2
        near_b = ~near_a
        vr2 = np.float32(vis_radius * vis_radius)
        sr2 = np.float32(sound_radius * sound_radius)
        pr2 = np.float32(ping_radius * ping_radius)
        vis_a = (is_vis & near_a & (da2 <= vr2)).sum(axis=-1, dtype=np.int32)
        vis_b = (is_vis & near_b & (db2 <= vr2)).sum(axis=-1, dtype=np.int32)
        snd_a = (is_snd & near_a & (da2 <= sr2)).sum(axis=-1, dtype=np.int32)
        snd_b = (is_snd & near_b & (db2 <= sr2)).sum(axis=-1, dtype=np.int32)
        png_a = (is_png & near_a & (da2 <= pr2)).sum(axis=-1, dtype=np.int32)
        png_b = (is_png & near_b & (db2 <= pr2)).sum(axis=-1, dtype=np.int32)
        return vis_a, vis_b, vis_a + snd_a + png_a, vis_b + snd_b + png_b


def nearest_he_warning(tokens: np.ndarray, token_mask: np.ndarray) -> _NearestToken:
    """Return nearest live HE grenade warning token (5.25 <= attr14 <= 5.75) with zero proximity drop."""
    return _TokenIndex(tokens, token_mask).nearest_he_warning()


def _sound_aim_mask(
    sound: _NearestToken,
    transiting: np.ndarray,
    steer_x: np.ndarray,
    steer_y: np.ndarray,
) -> np.ndarray:
    """Return ``[N, T]`` bool mask of sound tokens permitted to snap agent aim.

    Stationary/holding agents (``~transiting``) snap 360 deg to any threat sound.
    Actively transiting agents snap to forward-hemisphere sounds (``dot >= 0``), and only
    snap backward to close direct combat cues (gunshot/reload/breach/site-channel within
    ``12.0m``) — never spinning 180 deg while sprinting away to stare at footsteps, smoke
    pops, flash pops, radio callouts, distant rear gunshots, or HE warnings/blasts.
    """
    if not sound.any_found or sound.attr14 is None:
        return sound.found
    a14 = sound.attr14
    not_he_snd = a14 < _HE_SOUND_ATTR14_MIN
    # Direct positional combat sounds: kind 1 (0.5), 3 (1.5), 4 (2.0), 7 (3.5)
    is_direct_combat = (
        ((a14 >= _F025) & (a14 < np.float32(0.75)))
        | ((a14 >= np.float32(1.25)) & (a14 < np.float32(2.25)))
        | ((a14 >= np.float32(3.25)) & not_he_snd)
    )
    fwd_hemi = (sound.dx * steer_x + sound.dy * steer_y) >= _F0
    close_rear_combat = is_direct_combat & (sound.dist <= np.float32(12.0))
    return sound.found & not_he_snd & ((~transiting) | fwd_hemi | close_rear_combat)


def _transit_cue_aim_mask(
    tok: _NearestToken,
    transiting: np.ndarray,
    steer_x: np.ndarray,
    steer_y: np.ndarray,
    *,
    fresh_age_lim: float | None = None,
) -> np.ndarray:
    """Restrict rear aim-snaps on memory/ping cues during active transit to fresh or forward cues."""
    if not tok.any_found:
        return tok.found
    fwd_hemi = (tok.dx * steer_x + tok.dy * steer_y) >= _F0
    allow = (~transiting) | fwd_hemi
    if fresh_age_lim is not None:
        allow = allow | (tok.attr15 < np.float32(fresh_age_lim))
    return tok.found & allow


def _extract_roles(
    self_obs: np.ndarray,
    team_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks ``(is_breacher, is_smoker, is_scout)`` of shape ``[N, T]``."""
    r_b = self_obs[..., OBS_ROLE_BREACHER]
    r_sm = self_obs[..., OBS_ROLE_SMOKER]
    r_sc = self_obs[..., OBS_ROLE_SCOUT]
    has_role = (r_b + r_sm + r_sc) > _F05
    is_b = (r_b >= r_sm) & (r_b >= r_sc)
    is_sm = (~is_b) & (r_sm >= r_sc)
    is_sc = (~is_b) & (~is_sm)
    if has_role.all():
        return is_b, is_sm, is_sc
    _, _, fb_b, fb_sm, fb_sc, *_ = _get_team_static(team_size)
    return (
        np.where(has_role, is_b, fb_b),
        np.where(has_role, is_sm, fb_sm),
        np.where(has_role, is_sc, fb_sc),
    )


def _extract_weapon_state(
    self_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Defensively read Cycle-1/2 firearm & suppression obs.

    Returns ``(ammo, reload, spread, is_reloading, suppression)``. Inspects
    ``self_obs.shape[-1]`` so bots work seamlessly on both legacy 32-dim and
    36-dim observations without ever indexing out of bounds.
    """
    dim = self_obs.shape[-1]
    if dim > OBS_SUPPRESSION:
        ammo_norm = self_obs[..., OBS_AMMO]
        reload_norm = self_obs[..., OBS_RELOAD]
        spread_norm = self_obs[..., OBS_SPREAD]
        suppression = self_obs[..., OBS_SUPPRESSION]
    elif dim > OBS_SPREAD:
        shape_nt = self_obs.shape[:2]
        ammo_norm = self_obs[..., OBS_AMMO]
        reload_norm = self_obs[..., OBS_RELOAD]
        spread_norm = self_obs[..., OBS_SPREAD]
        suppression = np.zeros(shape_nt, dtype=np.float32)
    elif dim > OBS_RELOAD:
        shape_nt = self_obs.shape[:2]
        ammo_norm = self_obs[..., OBS_AMMO]
        reload_norm = self_obs[..., OBS_RELOAD]
        spread_norm = np.zeros(shape_nt, dtype=np.float32)
        suppression = np.zeros(shape_nt, dtype=np.float32)
    else:
        shape_nt = self_obs.shape[:2]
        ammo_norm = np.ones(shape_nt, dtype=np.float32)
        reload_norm = np.zeros(shape_nt, dtype=np.float32)
        spread_norm = np.zeros(shape_nt, dtype=np.float32)
        suppression = np.zeros(shape_nt, dtype=np.float32)
    is_reloading = reload_norm > _F1E_3
    return ammo_norm, reload_norm, spread_norm, is_reloading, suppression


def _extract_cycle3_state(
    self_obs: np.ndarray,
    is_breacher: np.ndarray,
    is_smoker: np.ndarray,
    is_scout: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Defensively read Cycle-3 blind, med-pool, and active weapon class obs.

    Works seamlessly across 32-, 36-, and 48-dim ``self_obs`` arrays.
    Returns ``(blind_norm, med_ready, has_shotgun, has_carbine, has_dmr)``.
    """
    dim = self_obs.shape[-1]
    if dim > OBS_WEAPON_DMR:
        blind_norm = self_obs[..., OBS_BLIND]
        med_ready = self_obs[..., OBS_MED_POOL] > _F005
        w_b = self_obs[..., OBS_WEAPON_SHOTGUN]
        w_sm = self_obs[..., OBS_WEAPON_CARBINE]
        w_sc = self_obs[..., OBS_WEAPON_DMR]
        has_w = (w_b + w_sm + w_sc) > _F05
        if has_w.any():
            is_w0 = (w_b >= w_sm) & (w_b >= w_sc)
            is_w1 = (~is_w0) & (w_sm >= w_sc)
            is_w2 = (~is_w0) & (~is_w1)
            if has_w.all():
                return blind_norm, med_ready, is_w0, is_w1, is_w2
            return (
                blind_norm,
                med_ready,
                np.where(has_w, is_w0, is_breacher),
                np.where(has_w, is_w1, is_smoker),
                np.where(has_w, is_w2, is_scout),
            )
        return blind_norm, med_ready, is_breacher, is_smoker, is_scout

    shape_nt = self_obs.shape[:2]
    if dim > OBS_BLIND:
        blind_norm = self_obs[..., OBS_BLIND]
    else:
        blind_norm = np.zeros(shape_nt, dtype=np.float32)

    if dim > OBS_MED_POOL:
        med_ready = self_obs[..., OBS_MED_POOL] > _F005
    else:
        med_ready = np.ones(shape_nt, dtype=bool)

    return blind_norm, med_ready, is_breacher, is_smoker, is_scout


def _extract_shield_state(
    self_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Defensively read Cycle-5 Ballistic Shield obs across 32/36/48/50-dim arrays.

    Returns ``(shield_hp_norm, shield_up)``.
    """
    dim = self_obs.shape[-1]
    if dim > OBS_SHIELD_UP:
        return self_obs[..., OBS_SHIELD_HP], self_obs[..., OBS_SHIELD_UP] > _F05
    if dim > OBS_SHIELD_HP:
        hp_n = self_obs[..., OBS_SHIELD_HP]
        return hp_n, hp_n > _F005
    shape_nt = self_obs.shape[:2]
    return np.zeros(shape_nt, dtype=np.float32), _get_false_mask(shape_nt[0], shape_nt[1])


def _all_enemies_dead_mask(self_obs: np.ndarray) -> np.ndarray:
    """Detect post-wipe state safely (True only when real sim populated ally/enemy alive counts)."""
    return (self_obs[..., OBS_ALLY_ALIVE] > _F001) & (
        self_obs[..., OBS_ENEMY_ALIVE] <= _F001
    )


def _breacher_shield_lead_mask(
    is_breacher: np.ndarray,
    has_shotgun: np.ndarray,
    shield_hp_norm: np.ndarray,
    is_reloading: np.ndarray,
    blinded: np.ndarray,
    channeling: np.ndarray,
    red_retake: np.ndarray,
    team: int,
    site_dist: np.ndarray,
    enemy_vis: _NearestToken,
    enemy_mem: _NearestToken,
) -> np.ndarray:
    """Return ``[N, T]`` bool mask where Breachers walk behind their Ballistic Shield (act=0).

    When a Breacher carries an intact shield (``shield_hp_norm > 0.15``) and shotgun,
    walking forward at medium range (``7m..18m``) keeps the frontal shield raised until
    inside lethal shotgun range (``<= 7.5m``), while Smokers & Scouts shoot behind them.
    Disabled during urgent Red bomb-retake sprints so defenders sprint straight to defuse.
    """
    can_shield = (
        is_breacher
        & has_shotgun
        & (shield_hp_norm > SHIELD_LEAD_MIN_HP)
        & (~is_reloading)
        & (~blinded)
        & (~channeling)
        & (~red_retake)
    )
    if not can_shield.any():
        return can_shield
    vis_any = enemy_vis.any_found
    mem_any = enemy_mem.any_found
    closing = None
    if vis_any:
        closing = (
            enemy_vis.found
            & (enemy_vis.dist > SHIELD_LETHAL_RANGE)
            & (enemy_vis.dist < SHIELD_LEAD_MAX_DIST)
        )
    if mem_any:
        closing_mem = (
            (~enemy_vis.found)
            & enemy_mem.found
            & (enemy_mem.dist >= SHIELD_LEAD_MIN_DIST)
            & (enemy_mem.dist <= SHIELD_LEAD_MAX_DIST)
        )
        closing = closing_mem if closing is None else (closing | closing_mem)
    if team == 0 and not enemy_vis.all_found:
        no_enemy = ~enemy_vis.found
        if mem_any:
            no_enemy = no_enemy & (~enemy_mem.found)
        closing_site = (
            no_enemy
            & (site_dist >= SHIELD_LEAD_MIN_DIST)
            & (site_dist <= SHIELD_LEAD_MAX_DIST)
        )
        closing = closing_site if closing is None else (closing | closing_site)
    if closing is None:
        return _get_false_mask(*can_shield.shape)
    return can_shield & closing


def _breacher_flashbang_mask(
    is_breacher: np.ndarray,
    util_ready: np.ndarray,
    is_reloading: np.ndarray,
    blinded: np.ndarray,
    channeling: np.ndarray,
    red_retake: np.ndarray,
    all_enemies_dead: np.ndarray,
    team: int,
    time_norm: np.ndarray,
    site_dx: np.ndarray,
    site_dy: np.ndarray,
    site_dist: np.ndarray,
    enemy_vis: _NearestToken,
    enemy_mem: _NearestToken,
    sound: _NearestToken,
    post_aim_rad: np.ndarray,
    tok_idx: _TokenIndex,
    any_armed: np.ndarray | None = None,
    flash_safety: float = 0.0,
) -> np.ndarray:
    """Return ``[N, T]`` bool mask where Breachers throw disciplined flashbangs (act=3).

    Eliminates spawn flash spam and team-flashing by requiring:
      (a) a visible enemy, recent enemy memory, or acoustic sound at 5.5m..15.5m
          within ±50 deg of aim (or approaching a contested site within 12.5m
          after tick > 40 / round_time > 2s), AND
      (b) no alive teammate within 6.5m of the projected landing point (~8m ahead).
    """
    can_util = (
        is_breacher
        & util_ready
        & (~is_reloading)
        & (~blinded)
        & (~channeling)
        & (~all_enemies_dead)
    )
    if not can_util.any():
        return can_util

    # Don't waste a flashbang / self-flash when an enemy is already point-blank (< 5.5m)
    if enemy_vis.any_found:
        eligible = can_util & ((~enemy_vis.found) | (enemy_vis.dist >= FLASH_TARGET_MIN_DIST))
        if not eligible.any():
            return eligible
        vis_cand = eligible & enemy_vis.found & (enemy_vis.dist <= FLASH_TARGET_MAX_DIST)
        has_vis_cand = bool(vis_cand.any())
    else:
        eligible = can_util
        has_vis_cand = False

    has_mem_cand = False
    has_snd_cand = False
    has_site_cand = False

    if flash_safety < 0.75:
        if enemy_mem.any_found:
            mem_cand = (
                eligible
                & enemy_mem.found
                & (enemy_mem.attr15 <= FLASH_MEM_MAX_AGE)
                & (enemy_mem.dist >= FLASH_TARGET_MIN_DIST)
                & (enemy_mem.dist <= FLASH_TARGET_MAX_DIST)
            )
            has_mem_cand = bool(mem_cand.any())
        if sound.any_found:
            snd_cand = (
                eligible
                & sound.found
                & (sound.dist >= FLASH_TARGET_MIN_DIST)
                & (sound.dist <= FLASH_TARGET_MAX_DIST)
                & ((~red_retake) | (site_dist < _F14))
            )
            has_snd_cand = bool(snd_cand.any())
        if not enemy_vis.all_found and (time_norm > FLASH_MIN_ROUND_TIME).any():
            if team == 0:
                site_ctx = (~any_armed) if any_armed is not None else True
            else:
                site_ctx = red_retake
            site_cand = (
                eligible
                & site_ctx
                & (time_norm > FLASH_MIN_ROUND_TIME)
                & (~enemy_vis.found)
                & (site_dist >= _F4)
                & (site_dist <= FLASH_SITE_MAX_DIST)
            )
            has_site_cand = bool(site_cand.any())

    if not (has_vis_cand or has_mem_cand or has_snd_cand or has_site_cand):
        return _get_false_mask(*can_util.shape)

    post_cos = np.cos(post_aim_rad)
    post_sin = np.sin(post_aim_rad)

    want_flash = None
    if has_vis_cand:
        vis_ok = vis_cand & (
            (enemy_vis.dx * post_cos + enemy_vis.dy * post_sin) >= (enemy_vis.dist * _COS_DEG_50)
        )
        want_flash = vis_ok
    if has_mem_cand:
        mem_ok = mem_cand & (
            (enemy_mem.dx * post_cos + enemy_mem.dy * post_sin) >= (enemy_mem.dist * _COS_DEG_50)
        )
        want_flash = mem_ok if want_flash is None else (want_flash | mem_ok)
    if has_snd_cand:
        snd_ok = snd_cand & (
            (sound.dx * post_cos + sound.dy * post_sin) >= (sound.dist * _COS_DEG_50)
        )
        want_flash = snd_ok if want_flash is None else (want_flash | snd_ok)
    if has_site_cand:
        site_ok = site_cand & (
            (site_dx * post_cos + site_dy * post_sin) >= (site_dist * _COS_DEG_50)
        )
        want_flash = site_ok if want_flash is None else (want_flash | site_ok)

    if want_flash is None or not want_flash.any():
        return _get_false_mask(*can_util.shape)

    land_dx = post_cos * FLASH_LANDING_DIST
    land_dy = post_sin * FLASH_LANDING_DIST
    if flash_safety >= 0.25:
        base_r = float(FLASH_ALLY_SAFE_RADIUS)
        safe_radius = base_r + (12.0 - base_r) * min(1.0, float(flash_safety))
    else:
        safe_radius = float(FLASH_ALLY_SAFE_RADIUS)
    ally_in_blast = tok_idx.ally_near_point(
        land_dx, land_dy, radius_m=safe_radius
    )
    if flash_safety >= 0.75:
        zeros = np.zeros_like(land_dx)
        ally_near_self = tok_idx.ally_near_point(
            zeros, zeros, radius_m=min(safe_radius, 8.0)
        )
        ally_in_blast = ally_in_blast | ally_near_self
    return want_flash & (~ally_in_blast)


def _scout_utility_mask(
    self_obs: np.ndarray,
    is_scout: np.ndarray,
    util_ready: np.ndarray,
    is_reloading: np.ndarray,
    blinded: np.ndarray,
    channeling: np.ndarray,
    red_retake: np.ndarray,
    all_enemies_dead: np.ndarray,
    team: int,
    go_b: np.ndarray,
    site_dx: np.ndarray,
    site_dy: np.ndarray,
    site_dist: np.ndarray,
    any_armed: np.ndarray,
    enemy_vis: _NearestToken,
    enemy_mem: _NearestToken,
    sound: _NearestToken,
    aim_rad: np.ndarray,
    post_aim_rad: np.ndarray,
    ray_obs: np.ndarray,
    tok_idx: _TokenIndex,
    *,
    enemy_vis_raw: _NearestToken | None = None,
    no_nearby_smoke: np.ndarray | None = None,
    allow_emergency_smoke: bool = True,
    block_smoke_while_channeling: bool = False,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> np.ndarray:
    """Unified Scout utility helper keyed strictly on ``OBS_UTIL_TYPE`` (``so[46]``).

    - When ``util_type >= -0.5`` (non-HE): preserves exact existing ``emergency_smoke``
      / ``hold_scout_smoke`` behavior (bit-exact across all bot classes).
    - When ``util_type < -0.5`` (HE grenade under ``TS_RULE_HE_GRENADES``): disables
      ``emergency_smoke`` completely and throws HE (``act_idx == 3``) only when Scout
      has ``smoke_charges > 0``, ``smoke_cd == 0``, is not reloading/blinded/channeling,
      ``round_time > 40 / 700``, a visible enemy / fresh memory (``age < 0.35``) /
      heard enemy combat sound / armed-or-contested site lies in ``[6.5 m, 13.5 m]``
      within ``±15 deg`` of ``post_aim_rad``, no alive teammate lies within ``6.5 m``
      of the projected ``9.5 m`` landing point, and clear wall distance along aim is
      ``>= 5.0 m``.
    """
    shape_nt = is_scout.shape
    false_nt = _get_false_mask(*shape_nt)
    if not is_scout.any() or not util_ready.any():
        return false_nt

    if self_obs.shape[-1] > OBS_UTIL_TYPE:
        is_he_scout = is_scout & (self_obs[..., OBS_UTIL_TYPE] < _FM05)
        has_he = bool(is_he_scout.any())
    else:
        is_he_scout = false_nt
        has_he = False

    # 1) Non-HE branch: exact legacy emergency_smoke / hold_scout_smoke behavior
    is_smoke_scout = (is_scout & (~is_he_scout)) if has_he else is_scout
    if allow_emergency_smoke and enemy_vis.any_found and is_smoke_scout.any():
        hp = self_obs[..., OBS_HP]
        em_smoke = is_smoke_scout & util_ready & enemy_vis.found & (hp < _F045)
        if block_smoke_while_channeling:
            em_smoke = em_smoke & (~channeling)
        if blinded.any():
            em_smoke = em_smoke & (~blinded)
        if no_nearby_smoke is not None:
            em_smoke = em_smoke & no_nearby_smoke
    else:
        em_smoke = false_nt

    if not has_he:
        return em_smoke

    # 2) HE branch: emergency_smoke disabled; disciplined mid-range frag throws only
    time_norm = self_obs[..., OBS_TIME]
    he_all_dead = all_enemies_dead & _all_enemies_dead_mask(self_obs)
    can_he = (
        is_he_scout
        & util_ready
        & (~is_reloading)
        & (~blinded)
        & (~channeling)
        & (~he_all_dead)
        & (time_norm > HE_MIN_ROUND_TIME)
    )
    if not can_he.any():
        return em_smoke

    # Never throw HE when ANY visible enemy (true nearest, not priority-swapped) is point-blank (< 6.5m)
    nearest_ev = enemy_vis_raw if enemy_vis_raw is not None else enemy_vis
    if nearest_ev.any_found:
        eligible = can_he & ((~nearest_ev.found) | (nearest_ev.dist >= HE_TARGET_MIN_DIST))
        if not eligible.any():
            return em_smoke
    else:
        eligible = can_he

    if enemy_vis.any_found:
        vis_cand = (
            eligible
            & enemy_vis.found
            & (enemy_vis.dist >= HE_TARGET_MIN_DIST)
            & (enemy_vis.dist <= HE_TARGET_MAX_DIST)
        )
        has_vis_cand = bool(vis_cand.any())
    else:
        has_vis_cand = False

    has_mem_cand = False
    if enemy_mem.any_found:
        mem_cand = (
            eligible
            & enemy_mem.found
            & (enemy_mem.attr15 < HE_MEM_MAX_AGE)
            & (enemy_mem.dist >= HE_TARGET_MIN_DIST)
            & (enemy_mem.dist <= HE_TARGET_MAX_DIST)
        )
        has_mem_cand = bool(mem_cand.any())

    has_snd_cand = False
    if sound.any_found:
        snd_cand = (
            eligible
            & sound.found
            & (sound.dist >= HE_TARGET_MIN_DIST)
            & (sound.dist <= HE_TARGET_MAX_DIST)
        )
        if sound.attr14 is not None:
            a14 = sound.attr14
            not_he_snd = a14 < _HE_SOUND_ATTR14_MIN
            is_combat_snd = (
                ((a14 >= _F025) & (a14 < np.float32(0.75)))
                | ((a14 >= np.float32(1.25)) & (a14 < np.float32(2.25)))
                | ((a14 >= np.float32(3.25)) & not_he_snd)
            )
            snd_cand = snd_cand & is_combat_snd
        has_snd_cand = bool(snd_cand.any())

    has_site_cand = False
    if not enemy_vis.all_found:
        if team == 0:
            defuse_active = any_armed & (self_obs[..., OBS_DEFUSE_PROG] > _F002)
            site_ctx = (~any_armed) | defuse_active
        else:
            target_prog = np.where(
                go_b, self_obs[..., OBS_SITE_B_PROG], self_obs[..., OBS_SITE_A_PROG]
            )
            site_ctx = red_retake | ((~any_armed) & (target_prog > _F002))
        site_cand = (
            eligible
            & site_ctx
            & (~enemy_vis.found)
            & (site_dist >= HE_TARGET_MIN_DIST)
            & (site_dist <= HE_TARGET_MAX_DIST)
        )
        has_site_cand = bool(site_cand.any())

    if not (has_vis_cand or has_mem_cand or has_snd_cand or has_site_cand):
        return em_smoke

    post_cos = np.cos(post_aim_rad)
    post_sin = np.sin(post_aim_rad)
    want_he: np.ndarray | None = None
    if has_vis_cand:
        vis_ok = vis_cand & (
            (enemy_vis.dx * post_cos + enemy_vis.dy * post_sin) >= (enemy_vis.dist * _COS_DEG_15)
        )
        want_he = vis_ok
    if has_mem_cand:
        mem_ok = mem_cand & (
            (enemy_mem.dx * post_cos + enemy_mem.dy * post_sin) >= (enemy_mem.dist * _COS_DEG_15)
        )
        want_he = mem_ok if want_he is None else (want_he | mem_ok)
    if has_snd_cand:
        snd_ok = snd_cand & (
            (sound.dx * post_cos + sound.dy * post_sin) >= (sound.dist * _COS_DEG_15)
        )
        want_he = snd_ok if want_he is None else (want_he | snd_ok)
    if has_site_cand:
        site_ok = site_cand & (
            (site_dx * post_cos + site_dy * post_sin) >= (site_dist * _COS_DEG_15)
        )
        want_he = site_ok if want_he is None else (want_he | site_ok)

    if want_he is None or not want_he.any():
        return em_smoke

    # Teammate clearance: no alive ally within 6.5m of projected 9.5m landing point
    land_dx = post_cos * HE_LANDING_DIST
    land_dy = post_sin * HE_LANDING_DIST
    ally_in_blast = tok_idx.ally_near_point(land_dx, land_dy, radius_m=float(HE_ALLY_SAFE_RADIUS))
    want_he = want_he & (~ally_in_blast)
    if not want_he.any():
        return em_smoke

    # Wall clearance along post_aim_rad >= 5.0m (prevents ricochet back into thrower's face)
    eff_vr = _effective_vision_range(vision_range)
    he_min_wall_clear = (
        _HE_MIN_WALL_CLEAR_NORM
        if eff_vr == _DEFAULT_VR_F
        else np.float32(float(HE_MIN_WALL_CLEAR_M) / eff_vr)
    )
    d_aim = _wrap_angle(post_aim_rad - aim_rad)
    r_pos = np.float32(11.5) + d_aim * _HE_SCOUT_RAY_SCALE
    r_lo = np.clip(np.floor(r_pos).astype(np.intp), 0, NUM_RAYS - 2)
    r_hi = r_lo + 1
    d_lo = np.take_along_axis(ray_obs[..., 0], r_lo[..., None], axis=-1)[..., 0]
    ht_lo = np.take_along_axis(ray_obs[..., 1], r_lo[..., None], axis=-1)[..., 0]
    d_hi = np.take_along_axis(ray_obs[..., 0], r_hi[..., None], axis=-1)[..., 0]
    ht_hi = np.take_along_axis(ray_obs[..., 1], r_hi[..., None], axis=-1)[..., 0]
    wall_blocked = ((ht_lo < _F055) & (d_lo < he_min_wall_clear)) | (
        (ht_hi < _F055) & (d_hi < he_min_wall_clear)
    )
    want_he = want_he & (~wall_blocked)
    return em_smoke | want_he


def _apply_he_dodge_nav(
    nav_dx: np.ndarray,
    nav_dy: np.ndarray,
    he_warn: _NearestToken,
    aim_cos: np.ndarray,
    aim_sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Override navigation radially away from any live HE warning within 6.5m."""
    if not he_warn.any_found:
        return nav_dx, nav_dy, _get_false_mask(*nav_dx.shape), None, None
    he_dodge = he_warn.found & (he_warn.dist <= HE_DODGE_TRIGGER_DIST)
    if not he_dodge.any():
        return nav_dx, nav_dy, he_dodge, None, None
    inv_hd = _F1 / np.maximum(he_warn.dist, _F1E_3)
    away_x = np.where(he_warn.dist > _F1E_3, -he_warn.dx * inv_hd, -aim_cos) * _F8
    away_y = np.where(he_warn.dist > _F1E_3, -he_warn.dy * inv_hd, -aim_sin) * _F8
    nav_dx = np.where(he_dodge, away_x, nav_dx)
    nav_dy = np.where(he_dodge, away_y, nav_dy)
    return nav_dx, nav_dy, he_dodge, away_x, away_y


def _apply_he_dodge_look(
    look_ang: np.ndarray,
    he_dodge: np.ndarray,
    steer_x: np.ndarray,
    steer_y: np.ndarray,
    dodge_move_dirs: np.ndarray,
    away_x: np.ndarray,
    away_y: np.ndarray,
) -> np.ndarray:
    """Align look direction along the exact escape vector selected by dodge movement."""
    has_st = dodge_move_dirs > _U8_0
    esc_x = np.where(has_st, steer_x, away_x)
    esc_y = np.where(has_st, steer_y, away_y)
    return np.where(he_dodge, np.arctan2(esc_y, esc_x), look_ang)


def _apply_he_dodge_action(
    move_dirs: np.ndarray,
    stance_acts: np.ndarray,
    he_dodge: np.ndarray,
    dodge_move_dirs: np.ndarray,
    away_x: np.ndarray,
    away_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce radial sprint escape for agents within 6.5m of a live HE warning."""
    eff_dodge_move = dodge_move_dirs
    stuck_dodge = he_dodge & (eff_dodge_move == _U8_0)
    if stuck_dodge.any():
        raw_away_dir = _vector_to_move_dir(away_x, away_y, deadzone=0.01)
        eff_dodge_move = np.where(stuck_dodge, raw_away_dir, eff_dodge_move)
    move_out = np.where(he_dodge, eff_dodge_move, move_dirs)
    stance_out = np.where(he_dodge & (move_out > _U8_0), ACT_SPRINT, stance_acts)
    return move_out, stance_out


_DYN_EVADE_STAMINA = np.float32(0.25)


def _dyn_nav_ahead(
    nav_obs: np.ndarray | None,
    steer_x: np.ndarray,
    steer_y: np.ndarray,
    aim_cos: np.ndarray,
    aim_sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(door_ahead, low_cover_ahead)`` masks along the steering direction from the 8-sector nav_obs."""
    if nav_obs is None or nav_obs.shape[-1] < 16:
        return None
    s2 = steer_x * steer_x + steer_y * steer_y
    has_s = s2 > _F1E_8
    if not has_s.any():
        return None
    inv_s = _F1 / np.sqrt(np.maximum(s2, _F1E_8))
    sx = steer_x * inv_s
    sy = steer_y * inv_s
    s_fwd = sx * aim_cos + sy * aim_sin
    s_right = -sx * aim_sin + sy * aim_cos
    dots = s_fwd[..., None] * _EGO_COS_F32 + s_right[..., None] * _EGO_SIN_F32
    k_best = np.argmax(dots, axis=-1)
    clr_k = np.take_along_axis(nav_obs[..., :8], k_best[..., None], axis=-1)[..., 0]
    flag_k = np.take_along_axis(nav_obs[..., 8:16], k_best[..., None], axis=-1)[..., 0]
    door = has_s & (flag_k > _F025) & (flag_k < _F065) & (clr_k < np.float32(0.30))
    low_cover = has_s & (flag_k > np.float32(0.75)) & (clr_k < np.float32(0.35))
    return door, low_cover


def _apply_dyn_evade(
    self_obs: np.ndarray,
    move_dirs: np.ndarray,
    stance_acts: np.ndarray,
    alive: np.ndarray,
    *,
    he_dodge: np.ndarray | None,
    enemy_vis: "_NearestToken",
    is_breacher: np.ndarray,
    nav_ahead: tuple[np.ndarray, np.ndarray] | None,
    stall_ticks: np.ndarray | None,
) -> np.ndarray:
    """RFC #188 M2 bot use of TS_ACT_EVADE (only call when the env runs RULE_DYNAMIC_MOVEMENT).

    * Dive away from a live HE warning (prone bodies take 0.60x blast damage).
    * Breacher with the shield up and an intact door ahead: Shield Bull-Rush (busts it, splinters defenders).
    * Stalled against LOW_COVER: Omni-Vault (works on diagonal approaches too).
    * Sprinting into LOW_COVER with an enemy in view: Knee-Slide into cover (smaller hit radius).
    """
    if self_obs.shape[-1] <= OBS_GUN_READY:
        return stance_acts
    ready = (
        alive
        & (self_obs[..., OBS_EVADE_TICKS] <= _F0)
        & (self_obs[..., OBS_EVADE_CD] <= _F0)
        & (self_obs[..., OBS_STAMINA] >= _DYN_EVADE_STAMINA)
        & (move_dirs > _U8_0)
    )
    if not ready.any():
        return stance_acts
    want = np.zeros_like(ready)
    if he_dodge is not None:
        want |= he_dodge
    if nav_ahead is not None:
        door_ahead, lc_ahead = nav_ahead
        _, shield_up = _extract_shield_state(self_obs)
        want |= is_breacher & shield_up & door_ahead
        if stall_ticks is not None:
            want |= lc_ahead & (stall_ticks >= np.uint8(2))
        want |= lc_ahead & (stance_acts == ACT_SPRINT) & enemy_vis.found
    want &= ready
    if not want.any():
        return stance_acts
    return np.where(want, ACT_EVADE, stance_acts).astype(np.uint8)


def _enemy_blocked_by_nav_low_cover(
    enemy_vis: _NearestToken,
    nav_obs: np.ndarray | None,
    aim_cos: np.ndarray | None,
    aim_sin: np.ndarray | None,
) -> np.ndarray | None:
    """Return bool mask where honest-view ``nav_obs`` shows ``LOW_COVER`` closer than ``enemy_vis``.

    ``nav_obs[0..7]`` holds ego-relative move-clearance normalized over 8.0 m and
    ``nav_obs[8..15]`` flags ``TS_TILE_LOW_COVER`` (1.0) within 4.0 m. Checking
    ``flag_k > 0.75`` avoids false positives on allies (0.0 under
    ``LIVE_SWEPT_NAV | SMOOTH_NAV``) and doors (0.5, which already block vision).
    When ``nav_obs`` is unavailable there is no directional honest-view
    ``LOW_COVER`` signal (``ray_obs`` ignores ``LOW_COVER``), so return ``None``.

    Accepted conservative trade-off (issue #629): each check reads one 8-sector
    ray (up to 22.5 deg off the enemy bearing), and under ``TS_RULE_LIVE_SWEPT_NAV``
    that ray is swept with the 0.65 m body radius (``raycast_swept_disk_tiles``),
    whereas the simulator's melee hit test is a thin center-to-center segment
    (``segment_clear_of_move_tiles_ex``). Hugging a parallel ``LOW_COVER`` row or
    grazing an offset corner can therefore cancel a swing that would have landed.
    Those false cancels produce the same ``(k-1, k, k+1)`` flag signature and
    overlapping clearances as true diagonal blocks (and ``obs.rule_card`` is zeroed
    under Protocol A), so no 8-sector ``nav_obs`` threshold or neighbor consensus
    can separate them. We keep the conservative cancel rather than changing the
    ``sim/`` observation contract or probing with a whiffed swing (which incurs
    the 9-tick ``fire_cd``, 5 m sound cue, shield drop, and reload reset on real
    ``LOW_COVER`` blocks); primary/sidearm fire still clears ``LOW_COVER``, and
    stepping clear of the swept radius restores ``ACT_MELEE``.
    """
    if nav_obs is None or aim_cos is None or aim_sin is None or nav_obs.shape[-1] < 16:
        return None
    inv_d = _F1 / np.maximum(enemy_vis.dist, _F1E_6)
    ex = enemy_vis.dx * inv_d
    ey = enemy_vis.dy * inv_d
    e_fwd = ex * aim_cos + ey * aim_sin
    e_right = -ex * aim_sin + ey * aim_cos
    dots = e_fwd[..., None] * _EGO_COS_F32 + e_right[..., None] * _EGO_SIN_F32
    k_best = np.argmax(dots, axis=-1)
    clr_k = np.take_along_axis(nav_obs[..., :8], k_best[..., None], axis=-1)[..., 0]
    flag_k = np.take_along_axis(nav_obs[..., 8:16], k_best[..., None], axis=-1)[..., 0]
    return (flag_k > np.float32(0.75)) & ((clr_k * _NAV_MAX_CLEAR_M) < (enemy_vis.dist - _F001))


def _apply_ammo_cqb_decisions(
    self_obs: np.ndarray,
    move_dirs: np.ndarray,
    stance_acts: np.ndarray,
    enemy_vis: _NearestToken,
    post_aim_err: np.ndarray,
    fire_ready: np.ndarray,
    is_reloading: np.ndarray,
    ammo_norm: np.ndarray,
    blinded: np.ndarray,
    channeling: np.ndarray,
    has_shotgun: np.ndarray,
    he_dodge: np.ndarray,
    smoker_suppress_fire: np.ndarray,
    base_can_fire: np.ndarray,
    want_sprint: np.ndarray,
    *,
    nav_obs: np.ndarray | None = None,
    aim_cos: np.ndarray | None = None,
    aim_sin: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Opt-in RFC #128 Slice C2b ammo-economy, sidearm toggle, and opportunistic quick-knife."""
    is_pistol = self_obs[..., OBS_IS_PISTOL] > _F05
    is_knife = self_obs[..., OBS_IS_KNIFE] > _F05
    is_primary = (~is_pistol) & (~is_knife)
    primary_tot = self_obs[..., OBS_PRIMARY_TOTAL]
    pistol_tot = self_obs[..., OBS_PISTOL_TOTAL]
    draw_active = self_obs[..., OBS_DRAW_CD] > _CQB_DRAW_CD_THRESH
    vaulting = self_obs[..., OBS_VAULT] > _F05

    move_out = move_dirs
    stance_out = stance_acts

    # 1) Mask ACT_FIRE off while draw_cd active, on dry knife, on Pistol > 18m (or blind fire),
    #    or Carbine memory suppressive bursts while on Pistol or primary_total < 0.45.
    is_fire = stance_out == ACT_FIRE
    if is_fire.any():
        cancel_fire = is_fire & (
            draw_active
            | is_knife
            | (is_pistol & ((~enemy_vis.found) | (enemy_vis.dist > _CQB_PISTOL_MAX_RANGE)))
            | (smoker_suppress_fire & (is_pistol | (primary_tot < _F045)))
        )
        if cancel_fire.any():
            fallback_st = np.where(want_sprint, ACT_SPRINT, ACT_WALK)
            stance_out = np.where(cancel_fire, fallback_st, stance_out)

    # Allow Pistol holders (e.g. Breacher on sidearm at 11..18m) to fire Pistol <= 18m
    if is_pistol.any() and enemy_vis.any_found:
        pistol_fire = (
            is_pistol
            & (~draw_active)
            & (~is_reloading)
            & (~blinded)
            & (~he_dodge)
            & base_can_fire
            & (enemy_vis.dist <= _CQB_PISTOL_MAX_RANGE)
            & (stance_out <= ACT_SPRINT)
        )
        if pistol_fire.any():
            stance_out = np.where(pistol_fire, ACT_FIRE, stance_out)

    # 2) Dry knife chase: sprint toward visible enemy > 2.0m when not blinded/channeling/HE-dodging
    if is_knife.any() and enemy_vis.any_found:
        knife_chase = (
            is_knife
            & enemy_vis.found
            & (enemy_vis.dist > _F2)
            & (~blinded)
            & (~channeling)
            & (~he_dodge)
        )
        if knife_chase.any():
            chase_dir = _vector_to_move_dir(enemy_vis.dx, enemy_vis.dy, deadzone=0.15)
            do_chase = knife_chase & (chase_dir > _U8_0)
            if do_chase.any():
                move_out = np.where(do_chase, chase_dir, move_out)
                stance_out = np.where(do_chase, ACT_SPRINT, stance_out)

    # 3) Opportunistic Quick-Knife (ACT_MELEE = 5)
    want_melee: np.ndarray | None = None
    if enemy_vis.any_found:
        melee_range = np.where(blinded, _CQB_MELEE_BLIND_RANGE, _CQB_MELEE_RANGE)
        melee_base = (
            enemy_vis.found
            & (~vaulting)
            & fire_ready
            & (~he_dodge)
            & (enemy_vis.dist <= melee_range)
            & (np.abs(post_aim_err) <= _DEG_40)
        )
        if melee_base.any():
            trigger = is_knife | is_reloading | draw_active
            if enemy_vis.attr14 is not None:
                trigger = trigger | ((~blinded) & (enemy_vis.attr14 >= _CQB_BACKSTAB_DOT))
            if enemy_vis.attr11 is not None:
                trigger = trigger | (((~has_shotgun) | is_pistol) & (enemy_vis.attr11 <= _F045))
            want_melee = melee_base & trigger
            if want_melee.any():
                blocked_lc = _enemy_blocked_by_nav_low_cover(enemy_vis, nav_obs, aim_cos, aim_sin)
                if blocked_lc is not None:
                    want_melee = want_melee & (~blocked_lc)
                if want_melee.any():
                    stance_out = np.where(want_melee, ACT_MELEE, stance_out)

    # 4) Smart Sidearm Toggle (ACT_SWITCH_SIDEARM = 6)
    switch_elig = (~draw_active) & (~vaulting) & (~he_dodge)
    if want_melee is not None and want_melee.any():
        switch_elig = switch_elig & (~want_melee)
    if switch_elig.any():
        to_pistol = (
            is_primary
            & (pistol_tot > _F1E_4)
            & is_reloading
            & (ammo_norm <= _F005)
            & enemy_vis.found
            & (enemy_vis.dist <= _F16)
        )
        to_primary = (
            is_pistol
            & (primary_tot > _F1E_4)
            & ((~enemy_vis.found) | (enemy_vis.dist > _CQB_PISTOL_MAX_RANGE))
        )
        want_switch = switch_elig & (to_pistol | to_primary)
        if want_switch.any():
            stance_out = np.where(want_switch, ACT_SWITCH_SIDEARM, stance_out)

    return move_out, stance_out


def _breacher_door_breach_mask(
    has_shotgun: np.ndarray,
    fire_ready: np.ndarray,
    is_reloading: np.ndarray,
    blinded: np.ndarray,
    channeling: np.ndarray,
    ammo_norm: np.ndarray,
    enemy_vis: _NearestToken,
    ray_obs: np.ndarray,
    tok_idx: _TokenIndex,
    extra_stalled: np.ndarray,
    *,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> np.ndarray:
    """Return ``[N, T]`` bool mask where Shotgun Breachers blast wooden doors blocking their path."""
    if enemy_vis.all_found or not has_shotgun.any():
        return _get_false_mask(*has_shotgun.shape)
    cand = (
        has_shotgun
        & fire_ready
        & (~is_reloading)
        & (~blinded)
        & (~channeling)
        & (~enemy_vis.found)
        & (ammo_norm > _F02)
    )
    if not cand.any():
        return cand
    eff_vr = _effective_vision_range(vision_range)
    if eff_vr == _DEFAULT_VR_F:
        door_ahead_norm = _DOOR_AHEAD_NORM
        short_obs_norm = _SHORT_OBS_NORM
    else:
        ray_scale = float(26.0 / eff_vr)
        door_ahead_norm = np.float32(0.16 * ray_scale)
        short_obs_norm = np.float32(0.12 * ray_scale)
    center_d = ray_obs[..., _HALF_RAYS - 2 : _HALF_RAYS + 2, 0]
    center_ht = ray_obs[..., _HALF_RAYS - 2 : _HALF_RAYS + 2, 1]
    # Door / thin destructible obstacle directly ahead (~4.16m):
    # in tactiswarm_core.c, DOOR rays stop short (d < 0.16 * 26 / vision_range) with hit_type 0.0 (or 0.3..0.5),
    # whereas open space has d == 1.0 and solid WALL has hit_type == 0.2.
    door_ahead = (
        (center_d < door_ahead_norm)
        & ((center_ht < _F005) | ((center_ht > _F025) & (center_ht < _F055)))
    ).any(axis=-1)
    if extra_stalled.any():
        short_obstacle = extra_stalled & ((center_ht < _F055) & (center_d < short_obs_norm)).any(axis=-1)
        want_breach = cand & (door_ahead | short_obstacle)
    else:
        want_breach = cand & door_ahead
    if not want_breach.any():
        return want_breach
    ally_in_door = tok_idx.ally_in_line_of_fire(
        want_breach, np.full(want_breach.shape, _F3_8, dtype=np.float32)
    )
    return want_breach & (~ally_in_door)


def _match_heal_blocked_cd(
    blk_x: np.ndarray,
    blk_y: np.ndarray,
    blk_cd: np.ndarray,
    wounded_found: np.ndarray,
    cur_wx: np.ndarray,
    cur_wy: np.ndarray,
) -> np.ndarray:
    """Return max active cooldown ``[N, T]`` among blocked spots within ``HEAL_ALLY_BLOCKED_RADIUS``."""
    active = (blk_cd > _U16_0) & wounded_found[..., None] & np.isfinite(blk_x) & np.isfinite(blk_y)
    if not active.any():
        return np.zeros(wounded_found.shape, dtype=np.uint16)
    safe_bx = np.where(active, blk_x, _F0)
    safe_by = np.where(active, blk_y, _F0)
    safe_wx = np.where(wounded_found, cur_wx, _F0)[..., None]
    safe_wy = np.where(wounded_found, cur_wy, _F0)[..., None]
    dx = safe_wx - safe_bx
    dy = safe_wy - safe_by
    hit = active & ((dx * dx + dy * dy) < _HEAL_BLK_R2)
    if not hit.any():
        return np.zeros(wounded_found.shape, dtype=np.uint16)
    return np.where(hit, blk_cd, _U16_0).max(axis=-1).astype(np.uint16, copy=False)


def _merge_wounded_tokens(
    base: _NearestToken, alt: _NearestToken, use_alt: np.ndarray
) -> _NearestToken:
    """Return a new ``_NearestToken`` replacing ``use_alt`` rows (never mutates read-only native views)."""
    merged_found = np.where(use_alt, alt.found, base.found)
    return _NearestToken(
        found=merged_found,
        dx=np.where(use_alt, alt.dx, base.dx),
        dy=np.where(use_alt, alt.dy, base.dy),
        dist=np.where(use_alt, alt.dist, base.dist),
        attr15=np.where(use_alt, alt.attr15, base.attr15),
        any_found=True,
        all_found=bool(merged_found.all()),
        attr14=None,
        attr11=None,
    )


def _apply_smoker_buddy_heal(
    nav_dx: np.ndarray,
    nav_dy: np.ndarray,
    is_smoker: np.ndarray,
    med_ready: np.ndarray,
    enemy_vis: _NearestToken,
    suppression: np.ndarray,
    blinded: np.ndarray,
    red_retake: np.ndarray,
    channeling: np.ndarray,
    tok_idx: _TokenIndex,
    heal_blocked: np.ndarray | None = None,
    wounded: _NearestToken | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Let calm Smokers step toward / pause beside wounded teammates to trigger Buddy Field-Heal."""
    if enemy_vis.all_found or not is_smoker.any() or not tok_idx._ensure_ally():
        return nav_dx, nav_dy, _get_false_mask(*nav_dx.shape)
    calm_smoker = (
        is_smoker
        & med_ready
        & (~enemy_vis.found)
        & (suppression < _F025)
        & (~blinded)
        & (~red_retake)
        & (~channeling)
    )
    if heal_blocked is not None:
        calm_smoker = calm_smoker & (~heal_blocked)
    if not calm_smoker.any():
        return nav_dx, nav_dy, _get_false_mask(*nav_dx.shape)
    if wounded is None:
        wounded = tok_idx.nearest_wounded_ally(
            min_hp=0.01, max_hp=float(HEAL_ALLY_MAX_HP), max_dist=float(HEAL_ALLY_SEARCH_DIST)
        )
    if not wounded.any_found:
        return nav_dx, nav_dy, _get_false_mask(*nav_dx.shape)
    want_heal = calm_smoker & wounded.found
    if not want_heal.any():
        return nav_dx, nav_dy, want_heal
    pause_to_heal = want_heal & (wounded.dist <= HEAL_ALLY_PAUSE_DIST)
    step_to_heal = want_heal & (~pause_to_heal)
    nav_dx = np.where(pause_to_heal, _F0, np.where(step_to_heal, wounded.dx, nav_dx))
    nav_dy = np.where(pause_to_heal, _F0, np.where(step_to_heal, wounded.dy, nav_dy))
    return nav_dx, nav_dy, pause_to_heal


def _select_priority_enemy(
    enemy_vis: _NearestToken,
    enemy_vis_supp: _NearestToken,
    prioritize_mask: np.ndarray,
) -> tuple[_NearestToken, np.ndarray]:
    """Let Breachers & Scouts prioritize swinging on suppressed enemies (``token[15] > 0.3``)."""
    if not enemy_vis_supp.any_found:
        return enemy_vis, enemy_vis_supp.found
    use_supp = prioritize_mask & enemy_vis_supp.found
    if not use_supp.any():
        return enemy_vis, use_supp
    merged_found = enemy_vis.found | use_supp
    merged_a14 = (
        np.where(use_supp, enemy_vis_supp.attr14, enemy_vis.attr14)
        if (enemy_vis.attr14 is not None and enemy_vis_supp.attr14 is not None)
        else enemy_vis.attr14
    )
    merged_a11 = (
        np.where(use_supp, enemy_vis_supp.attr11, enemy_vis.attr11)
        if (enemy_vis.attr11 is not None and enemy_vis_supp.attr11 is not None)
        else enemy_vis.attr11
    )
    return (
        _NearestToken(
            found=merged_found,
            dx=np.where(use_supp, enemy_vis_supp.dx, enemy_vis.dx),
            dy=np.where(use_supp, enemy_vis_supp.dy, enemy_vis.dy),
            dist=np.where(use_supp, enemy_vis_supp.dist, enemy_vis.dist),
            attr15=np.where(use_supp, enemy_vis_supp.attr15, enemy_vis.attr15),
            any_found=True,
            all_found=enemy_vis.all_found or bool(merged_found.all()),
            attr14=merged_a14,
            attr11=merged_a11,
        ),
        use_supp,
    )


def _apply_weapon_nav_overrides(
    nav_dx: np.ndarray,
    nav_dy: np.ndarray,
    enemy_vis: _NearestToken,
    is_breacher: np.ndarray,
    is_reloading: np.ndarray,
    slot_sign: np.ndarray,
    channeling: np.ndarray,
    *,
    suppression: np.ndarray | None = None,
    blind_norm: np.ndarray | None = None,
    enemy_mem: _NearestToken | None = None,
    sound: _NearestToken | None = None,
    aim_cos: np.ndarray | None = None,
    aim_sin: np.ndarray | None = None,
    swing_suppressed: np.ndarray | None = None,
    suppress_closing: np.ndarray | None = None,
    breacher_fire_range: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Adjust navigation for shotgun closing, suppressed-target swings, suppression/blind evasion & reload retreat.

    Returns ``(nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded)``.
    """
    shape_nt = nav_dx.shape
    false_nt = _get_false_mask(*shape_nt)
    not_ch = ~channeling
    if suppression is not None:
        heavily_suppressed = (suppression > SUPPRESSION_EVADE_THRESH) & not_ch
        has_supp = bool(heavily_suppressed.any())
    else:
        heavily_suppressed = false_nt
        has_supp = False

    if blind_norm is not None:
        blinded = (blind_norm > BLIND_EVADE_THRESH) & not_ch
        has_blind = bool(blinded.any())
    else:
        blinded = false_nt
        has_blind = False

    has_evade = has_supp or has_blind
    if has_evade:
        evade_threat = heavily_suppressed | blinded
        allow_close = ~evade_threat
        if suppress_closing is not None:
            allow_close = allow_close & (~suppress_closing)
    else:
        evade_threat = false_nt
        allow_close = (~suppress_closing) if suppress_closing is not None else None

    ev_any = enemy_vis.any_found
    not_rel = ~is_reloading

    # Breachers close aggressively into shotgun range (and Scouts/Breachers swing on suppressed foes)
    if ev_any and is_breacher.any():
        close_thresh = BREACHER_FIRE_RANGE if breacher_fire_range is None else breacher_fire_range
        breacher_closing = (
            is_breacher
            & not_rel
            & not_ch
            & enemy_vis.found
            & (enemy_vis.dist >= close_thresh)
        )
        if allow_close is not None:
            breacher_closing = breacher_closing & allow_close
        if breacher_closing.any():
            inv_ed = _F1 / np.maximum(enemy_vis.dist, _F1E_3)
            close_dx = enemy_vis.dx - enemy_vis.dy * inv_ed * _F1_5 * slot_sign
            close_dy = enemy_vis.dy + enemy_vis.dx * inv_ed * _F1_5 * slot_sign
            nav_dx = np.where(breacher_closing, close_dx, nav_dx)
            nav_dy = np.where(breacher_closing, close_dy, nav_dy)
    else:
        breacher_closing = false_nt

    # Scout aggressive lateral swing on a pinned/suppressed defender
    if swing_suppressed is not None and swing_suppressed.any():
        scout_swing = (
            swing_suppressed
            & (~is_breacher)
            & not_rel
            & not_ch
            & (enemy_vis.dist > _F6)
        )
        if allow_close is not None:
            scout_swing = scout_swing & allow_close
        if scout_swing.any():
            inv_ed = _F1 / np.maximum(enemy_vis.dist, _F1E_3)
            swing_dx = enemy_vis.dx * _F055 - enemy_vis.dy * inv_ed * _F4 * slot_sign
            swing_dy = enemy_vis.dy * _F055 + enemy_vis.dx * inv_ed * _F4 * slot_sign
            nav_dx = np.where(scout_swing, swing_dx, nav_dx)
            nav_dy = np.where(scout_swing, swing_dy, nav_dy)

    # Heavy suppression (> 0.45) or Flash-blinded (blind > 0): retreat & strafe laterally toward cover
    if has_evade:
        evade_supp = evade_threat & not_rel
        if evade_supp.any():
            th_dx = np.where(enemy_vis.found, enemy_vis.dx, _F0)
            th_dy = np.where(enemy_vis.found, enemy_vis.dy, _F0)
            has_th = enemy_vis.found
            if enemy_mem is not None and enemy_mem.any_found:
                use_m = (~has_th) & enemy_mem.found
                th_dx = np.where(use_m, enemy_mem.dx, th_dx)
                th_dy = np.where(use_m, enemy_mem.dy, th_dy)
                has_th = has_th | enemy_mem.found
            if sound is not None and sound.any_found:
                use_s = (~has_th) & sound.found
                th_dx = np.where(use_s, sound.dx, th_dx)
                th_dy = np.where(use_s, sound.dy, th_dy)
                has_th = has_th | sound.found
            if aim_cos is not None and aim_sin is not None:
                th_dx = np.where(has_th, th_dx, aim_cos)
                th_dy = np.where(has_th, th_dy, aim_sin)
            inv_th = _F1 / np.sqrt(np.maximum(th_dx * th_dx + th_dy * th_dy, _F1E_4))
            ux = th_dx * inv_th
            uy = th_dy * inv_th
            # Pull back from incoming fire/flash + brisk lateral strafe toward cover
            ev_dx = (-ux * _F065 - uy * _F085 * slot_sign) * _F7
            ev_dy = (-uy * _F065 + ux * _F085 * slot_sign) * _F7
            nav_dx = np.where(evade_supp, ev_dx, nav_dx)
            nav_dy = np.where(evade_supp, ev_dy, nav_dy)

    if ev_any and is_reloading.any():
        reload_retreat = is_reloading & enemy_vis.found
        if reload_retreat.any():
            inv_ed = _F1 / np.maximum(enemy_vis.dist, _F1E_3)
            # Pull directly away from threat with a slight lateral sidestep toward cover
            ret_dx = (-enemy_vis.dx * inv_ed - enemy_vis.dy * inv_ed * _F045 * slot_sign) * _F8
            ret_dy = (-enemy_vis.dy * inv_ed + enemy_vis.dx * inv_ed * _F045 * slot_sign) * _F8
            nav_dx = np.where(reload_retreat, ret_dx, nav_dx)
            nav_dy = np.where(reload_retreat, ret_dy, nav_dy)

    return nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded


def _apply_weapon_combat_discipline(
    move_dirs: np.ndarray,
    enemy_vis: _NearestToken,
    vx_norm: np.ndarray,
    vy_norm: np.ndarray,
    spread_norm: np.ndarray,
    is_reloading: np.ndarray,
    is_breacher: np.ndarray,
    is_smoker: np.ndarray,
    is_scout: np.ndarray,
    base_can_fire: np.ndarray,
    *,
    heavily_suppressed: np.ndarray | None = None,
    blinded: np.ndarray | None = None,
    keep_advancing: np.ndarray | None = None,
    breacher_fire_range: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce Scout DMR counter-strafing, Breacher shotgun range, Smoker bursts, and reload/blind gating."""
    move_out = move_dirs
    if enemy_vis.any_found:
        base_stop = (~is_reloading) & enemy_vis.found
        if heavily_suppressed is not None and heavily_suppressed.any():
            base_stop = base_stop & (~heavily_suppressed)
        if blinded is not None and blinded.any():
            base_stop = base_stop & (~blinded)
        if keep_advancing is not None and keep_advancing.any():
            base_stop = base_stop & (~keep_advancing)

        # 1) Scout (DMR): counter-strafe (move_dir=0) at medium/long range so spread collapses!
        scout_counter_strafe = (
            is_scout & base_stop & (enemy_vis.dist >= SCOUT_COUNTER_STRAFE_DIST)
        )
        # Smoker (Carbine): briefly steady when heavily bloomed at long range for accurate bursts
        smoker_steady = (
            is_smoker
            & base_stop
            & (enemy_vis.dist > _F16)
            & (spread_norm > _F065)
        )
        stop_mask = scout_counter_strafe | smoker_steady
        if stop_mask.any():
            move_out = np.where(stop_mask, _U8_0, move_dirs)

    # 2) Weapon-class effective range & spread-settle gating
    if not base_can_fire.any():
        return move_out, base_can_fire

    can_fire = base_can_fire & (~is_reloading)
    if blinded is not None and blinded.any():
        can_fire = can_fire & (~blinded)
    if not can_fire.any():
        return move_out, can_fire

    b_range = BREACHER_FIRE_RANGE if breacher_fire_range is None else breacher_fire_range
    breacher_in_range = enemy_vis.dist < b_range
    smoker_in_range = enemy_vis.dist <= CARBINE_FIRE_RANGE
    # Scout holds fire only during the brief 1-2 tick settle if still moving fast with high bloom
    if (can_fire & is_scout).any():
        speed2 = vx_norm * vx_norm + vy_norm * vy_norm
        scout_settling = (
            (enemy_vis.dist > _F14)
            & (spread_norm > _F045)
            & (speed2 > _F_SCOUT_SPEED2)
        )
        scout_in_range = (enemy_vis.dist <= DMR_FIRE_RANGE) & (~scout_settling)
    else:
        scout_in_range = enemy_vis.dist <= DMR_FIRE_RANGE

    weapon_ready = np.where(
        is_breacher,
        breacher_in_range,
        np.where(is_scout, scout_in_range, smoker_in_range),
    )
    return move_out, can_fire & weapon_ready


def _smoker_suppressive_burst_mask(
    is_smoker: np.ndarray,
    is_reloading: np.ndarray,
    ammo_norm: np.ndarray,
    fire_ready: np.ndarray,
    enemy_vis: _NearestToken,
    enemy_mem: _NearestToken,
    ray_obs: np.ndarray,
    tok_idx: _TokenIndex,
    post_aim_err: np.ndarray,
    *,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> np.ndarray:
    """Return ``[N, T]`` bool mask where Carbine Smokers lay suppressive bursts on recent memory."""
    if not enemy_mem.any_found or enemy_vis.all_found:
        return _get_false_mask(*is_smoker.shape)
    recent_mem = (
        is_smoker
        & (~is_reloading)
        & (~enemy_vis.found)
        & enemy_mem.found
        & (enemy_mem.attr15 < SMOKER_SUPPRESS_MEM_MAX_AGE)
        & (enemy_mem.dist <= CARBINE_FIRE_RANGE)
        & (enemy_mem.dist > _F2)
        & (ammo_norm > _F025)
        & fire_ready
    )
    if not recent_mem.any():
        return recent_mem
    # Do not shoot point-blank into an adjacent solid wall/cover (< ~2.86m straight ahead)
    eff_vr = _effective_vision_range(vision_range)
    wall_in_face_norm = (
        _WALL_IN_FACE_NORM
        if eff_vr == _DEFAULT_VR_F
        else np.float32(0.11 * float(26.0 / eff_vr))
    )
    center_d = ray_obs[..., _HALF_RAYS - 2 : _HALF_RAYS + 2, 0]
    center_ht = ray_obs[..., _HALF_RAYS - 2 : _HALF_RAYS + 2, 1]
    wall_in_face = ((center_ht < _F055) & (center_d < wall_in_face_norm)).any(axis=-1)
    ally_blocking_mem = tok_idx.ally_in_line_of_fire(recent_mem, enemy_mem.dist)
    return recent_mem & (~wall_in_face) & (~ally_blocking_mem) & (np.abs(post_aim_err) <= _DEG_10)


def _reactive_wall_avoidance(
    goal_dx: np.ndarray,
    goal_dy: np.ndarray,
    aim_cos: np.ndarray,
    aim_sin: np.ndarray,
    ray_obs: np.ndarray,
    *,
    vx_norm: np.ndarray | None = None,
    vy_norm: np.ndarray | None = None,
    slide_bias: np.ndarray | None = None,
    extra_stalled: np.ndarray | None = None,
    nav_obs: np.ndarray | None = None,
    avoid_dist: float | None = None,
    repulse_gain: float = 2.8,
    slide_gain: float = 1.45,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 24-ray (+ optional 360-deg 8-dir ``nav_obs``) reactive obstacle-avoidance & corner-sliding field.

    Uses the 24-ray fan (``dist_norm`` and ``hit_type_norm``) to push bots away
    from solid walls (``0.2``) and thin cover (``0.4``) while ignoring smoke
    (``0.6``) and agents (``0.8``/``1.0``). When ``nav_obs`` is provided (opt-in
    ``use_nav_obs_avoid=True``), augments the forward vision fan with 360-deg
    swept-disk clearances (catching ``LOW_COVER`` and side/rear obstacles while
    ignoring closed breachable doors) plus a goal-aligned tangential slide.
    """
    n, t = goal_dx.shape
    g_norm2 = goal_dx * goal_dx + goal_dy * goal_dy
    has_goal = g_norm2 > _F1E_8
    all_goal = bool(has_goal.all())
    if not all_goal and not has_goal.any():
        z = np.zeros((n, t), dtype=np.float32)
        return z, z.copy()

    inv_g = _F1 / np.sqrt(np.maximum(g_norm2, _F1E_8))
    if all_goal:
        gx = goal_dx * inv_g
        gy = goal_dy * inv_g
    else:
        gx = np.where(has_goal, goal_dx * inv_g, _F0)
        gy = np.where(has_goal, goal_dy * inv_g, _F0)

    ray_d = ray_obs[..., 0]
    ray_ht = ray_obs[..., 1]
    not_passable = ray_ht < _F055

    has_extra = extra_stalled is not None and bool(extra_stalled.any())
    has_not_passable = bool(not_passable.any())
    if not has_not_passable and nav_obs is None:
        if not has_extra:
            return gx, gy
        stalled = has_goal & extra_stalled
        if not stalled.any():
            return gx, gy
        turn_sign = slide_bias if slide_bias is not None else _F1
        steer_x = np.where(stalled, gx - gy * turn_sign * _F1_35, gx)
        steer_y = np.where(stalled, gy + gx * turn_sign * _F1_35, gy)
        return steer_x, steer_y

    eff_vr = _effective_vision_range(vision_range)
    if eff_vr == _DEFAULT_VR_F:
        avoid_dist_default = _AVOID_DIST_DEFAULT
        avoid_dist_nav = _AVOID_DIST_NAV
        clear_diff_thresh = _RAY_CLEAR_DIFF_THRESH
    else:
        ray_scale = float(26.0 / eff_vr)
        avoid_dist_default = float(0.24 * ray_scale)
        avoid_dist_nav = float(0.09 * ray_scale)
        clear_diff_thresh = np.float32(0.03 * ray_scale)
    eff_avoid_dist = avoid_dist_default if avoid_dist is None else float(avoid_dist)

    steer_x = gx
    steer_y = gy
    if nav_obs is not None:
        # When 360-deg swept-disk nav_obs + C99 geodesic BFS are active, tighten the
        # forward 24-ray repulsion radius (2.34m vs 6.24m) so tight indoor corridors
        # do not ping-pong against the geodesic path.
        eff_avoid_dist = min(eff_avoid_dist, avoid_dist_nav)
        repulse_gain = repulse_gain * 0.32
        slide_gain = slide_gain * 0.50
    if has_not_passable:
        eff_d = np.where(not_passable, ray_d, _F1)

        # Smooth quadratic barrier for any solid/cover ray closer than eff_avoid_dist
        avoid_f = np.float32(eff_avoid_dist)
        pen = np.maximum(_F0, avoid_f - eff_d)
        if eff_avoid_dist > 1.0:
            pen *= not_passable

        if pen.any():
            pen *= np.float32(1.0 / max(eff_avoid_dist, 1e-4))
            pen *= pen
            # Ego-frame repulsive sum rotated once by aim_rad (2D matmul against precomputed (24, 2))
            w = (pen.reshape(-1, NUM_RAYS) @ _RAY_PROJ).reshape(n, t, 2)
            scale_rep = np.float32(-repulse_gain * float(_INV_NUM_RAYS))
            w_fwd = w[..., 0] * scale_rep
            w_lat = w[..., 1] * scale_rep
            steer_x = steer_x + (aim_cos * w_fwd - aim_sin * w_lat)
            steer_y = steer_y + (aim_sin * w_fwd + aim_cos * w_lat)

        # Clearance comparison between the two halves of the ray fan via single 2D matmul
        clr = (eff_d.reshape(-1, NUM_RAYS) @ _CLR_MAT2).reshape(n, t, 2)
        clear_diff = clr[..., 0]
        center_clear = clr[..., 1]

        front_lim = np.float32(eff_avoid_dist * 1.35)
        front_blocked = np.maximum(_F0, front_lim - center_clear) * np.float32(
            1.0 / max(float(front_lim), 1e-4)
        )
        has_front = bool(front_blocked.any())
    else:
        clear_diff = np.zeros((n, t), dtype=np.float32)
        front_blocked = clear_diff
        has_front = False

    if (has_front or (has_extra and nav_obs is None)):
        if slide_bias is not None:
            turn_sign = np.where(
                np.abs(clear_diff) > clear_diff_thresh,
                np.where(clear_diff >= _F0, _F1, _FM1),
                slide_bias,
            )
        else:
            turn_sign = np.where(clear_diff >= _F0, _F1, _FM1)

        if has_front:
            slide_mag = turn_sign * front_blocked * np.float32(slide_gain)
            steer_x = steer_x - aim_sin * slide_mag
            steer_y = steer_y + aim_cos * slide_mag

        stalled: np.ndarray | None = None
        if vx_norm is not None and vy_norm is not None and has_front:
            speed2 = vx_norm * vx_norm + vy_norm * vy_norm
            stalled = has_goal & (speed2 < _F_SPEED2_STALL) & (front_blocked > _F005)
            if has_extra and nav_obs is None:
                stalled = stalled | (has_goal & extra_stalled)
        elif has_extra and nav_obs is None:
            stalled = has_goal & extra_stalled

        if stalled is not None and stalled.any():
            steer_x = np.where(stalled, steer_x - gy * turn_sign * _F1_5 - gx * _F035, steer_x)
            steer_y = np.where(stalled, steer_y + gx * turn_sign * _F1_5 - gy * _F035, steer_y)

    if nav_obs is not None:
        nav_clr = nav_obs[..., :8]
        if nav_obs.shape[-1] >= 16:
            nav_flags = nav_obs[..., 8:16]
            is_door = (nav_flags > _F025) & (nav_flags < _F065)
            if is_door.any():
                nav_clr = np.where(is_door, _F1, nav_clr)

        # 360-deg goal-aligned obstacle check (never repels away from cover/allies behind or beside
        # a close-range defensive anchor, preventing anchor-ring limit-cycle oscillation).
        g_ego_fwd = gx * aim_cos + gy * aim_sin
        g_ego_right = -gx * aim_sin + gy * aim_cos
        align_k = g_ego_fwd[..., None] * _EGO_COS_F32 + g_ego_right[..., None] * _EGO_SIN_F32
        align_pos = np.maximum(_F0, align_k)

        # Smooth quadratic swept-clearance repulsion within 0.64m (0.08 * 8.0m) along desired motion
        nav_rep_lim = np.float32(0.08)
        nav_pen = np.maximum(_F0, nav_rep_lim - nav_clr) * np.float32(1.0 / 0.08) * align_pos
        if nav_pen.any():
            nav_pen2 = nav_pen * nav_pen
            nw = (nav_pen2.reshape(-1, 8) @ _NAV_EGO_DIRS).reshape(n, t, 2)
            nav_scale_rep = np.float32(-0.42 * repulse_gain)
            nw_fwd = nw[..., 0] * nav_scale_rep
            nw_lat = nw[..., 1] * nav_scale_rep
            steer_x = steer_x + (aim_cos * nw_fwd - aim_sin * nw_lat)
            steer_y = steer_y + (aim_sin * nw_fwd + aim_cos * nw_lat)

        # 360-deg goal-aligned tangential slide toward the side of (gx, gy) with higher nav_clr
        nav_slide_lim = np.float32(0.15)  # 1.20m lookahead along desired 360-deg movement vector
        nav_goal_blocked = (
            align_pos * np.maximum(_F0, nav_slide_lim - nav_clr) * np.float32(1.0 / 0.15)
        ).max(axis=-1)
        has_nav_block = bool(nav_goal_blocked.any())
        if has_nav_block or has_extra:
            side_k = -g_ego_right[..., None] * _EGO_COS_F32 + g_ego_fwd[..., None] * _EGO_SIN_F32
            w_side = side_k * np.maximum(_F0, align_k + _F035)
            nav_clear_diff = (nav_clr * w_side).sum(axis=-1)
            if slide_bias is not None:
                nav_turn_sign = np.where(
                    np.abs(nav_clear_diff) > _F002,
                    np.where(nav_clear_diff >= _F0, _F1, _FM1),
                    slide_bias,
                )
            else:
                nav_turn_sign = np.where(nav_clear_diff >= _F0, _F1, _FM1)

            if has_nav_block:
                nav_slide_mag = nav_turn_sign * nav_goal_blocked * np.float32(slide_gain * 1.15)
                steer_x = steer_x - gy * nav_slide_mag
                steer_y = steer_y + gx * nav_slide_mag

            nav_stalled: np.ndarray | None = None
            if vx_norm is not None and vy_norm is not None and has_nav_block:
                speed2_n = vx_norm * vx_norm + vy_norm * vy_norm
                nav_stalled = has_goal & (speed2_n < _F_SPEED2_STALL) & (nav_goal_blocked > _F005)
                if has_extra:
                    nav_stalled = nav_stalled | (has_goal & extra_stalled)
            elif has_extra:
                nav_stalled = has_goal & extra_stalled

            if nav_stalled is not None and nav_stalled.any():
                steer_x = np.where(
                    nav_stalled, steer_x - gy * nav_turn_sign * _F1_5 - gx * _F035, steer_x
                )
                steer_y = np.where(
                    nav_stalled, steer_y + gx * nav_turn_sign * _F1_5 - gy * _F035, steer_y
                )

    if not all_goal:
        steer_x = np.where(has_goal, steer_x, _F0)
        steer_y = np.where(has_goal, steer_y, _F0)
    return steer_x, steer_y


class ScriptedSquadBot:
    """Base class for honest-view vectorized scripted tactical squad bots."""

    name: str = "base"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        self.seed = int(seed)
        self.use_nav_obs_avoid = bool(use_nav_obs_avoid)
        self.fine_aim = bool(fine_aim)
        self.ammo_cqb = bool(ammo_cqb)
        self.vision_range = _effective_vision_range(vision_range)
        # RFC #188 M2: emit TS_ACT_EVADE only when the env runs RULE_DYNAMIC_MOVEMENT (the sim maps 7 -> 0 otherwise,
        # which would cancel an HE escape sprint).
        self.dynamic_movement = False
        self.rng = np.random.default_rng(self.seed)
        self._n_envs: int = 0
        self._round_site_pref: np.ndarray | None = None  # [N] uint8 (0=A, 1=B)
        self._flank_sign: np.ndarray | None = None       # [N] float32 (-1 or +1)
        self._last_xy: np.ndarray | None = None          # [N, T, 2] float32
        self._last_time: np.ndarray | None = None        # [N, T] float32
        self._stall_ticks: np.ndarray | None = None      # [N, T] uint8
        self._heal_stall_ticks: np.ndarray | None = None # [N, T] uint8 (paused ticks without OBS_MED_POOL drop)
        self._heal_cooldown: np.ndarray | None = None    # [N, T] uint16 (active cooldown for current wounded ally)
        self._heal_stall_streak: np.ndarray | None = None # [N, T] uint8 (consecutive stalls since last med_pool drop)
        self._heal_prev_paused: np.ndarray | None = None # [N, T] bool (paused for heal on previous tick)
        self._heal_prev_med: np.ndarray | None = None    # [N, T] float32 (previous OBS_MED_POOL value)
        self._heal_last_time: np.ndarray | None = None   # [N, T] float32 (heal-stall episode tracker)
        self._heal_prev_x: np.ndarray | None = None      # [N, T] float32 (world x of ally paused on prev tick)
        self._heal_prev_y: np.ndarray | None = None      # [N, T] float32 (world y of ally paused on prev tick)
        self._heal_blk_x: np.ndarray | None = None       # [N, T, K] float32 (world x of stalled ally spots)
        self._heal_blk_y: np.ndarray | None = None       # [N, T, K] float32 (world y of stalled ally spots)
        self._heal_blk_cd: np.ndarray | None = None      # [N, T, K] uint16 (remaining cooldown per stalled spot)
        self._ticks_since_vis: np.ndarray | None = None  # [N, T] int32 (A3 new-contact ping gate)
        self._ping_last_time: np.ndarray | None = None   # [N, T] float32 (episode boundary detector)
        self._fresh_ping_grace: np.ndarray | None = None # [N, T] int8 (turn-to-align grace ticks)
        self._escape_ticks: np.ndarray | None = None     # [N, T] uint8 (opt-in nav_obs stall escape)
        self._escape_vec: np.ndarray | None = None       # [N, T, 2] float32 (world-frame escape dir)
        self._escape_origin: np.ndarray | None = None    # [N, T, 2] float32 (escape start xy)
        self._escape_last_time: np.ndarray | None = None # [N, T] float32 (escape episode tracker)
        self._osc_ref_xy: np.ndarray | None = None       # [N, T, 2] float32 (12-tick net progress ref)
        self._osc_ticks: np.ndarray | None = None        # [N, T] uint8 (active ticks since ref reset)
        self._vault_cd: np.ndarray | None = None         # [N, T] uint8 (opt-in nav_obs cardinal vault retry cooldown)
        # Issue #119 Slice P0: honest-view scripted-bot posture decisions (0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE)
        self.last_postures: np.ndarray | None = None
        # Team Communication RFC v7 Slice K7: honest-view bot voice callouts (0..19) & state
        self.last_callouts: np.ndarray | None = None
        self._comms_prev_vis: np.ndarray | None = None
        self._comms_sent_bomb: np.ndarray | None = None
        self._comms_sent_not_here: np.ndarray | None = None
        self._comms_cd: np.ndarray | None = None
        self._comms_caller_cd: np.ndarray | None = None
        self._comms_last_time: np.ndarray | None = None
        self._posture_still_ticks: np.ndarray | None = None
        self._posture_prone_fire_blocked: np.ndarray | None = None
        self._posture_prone_banned: np.ndarray | None = None
        self._posture_open_spot: np.ndarray | None = None
        self._posture_prev_req: np.ndarray | None = None
        self._posture_prev_fired: np.ndarray | None = None
        self._posture_prev_ammo: np.ndarray | None = None
        self._posture_prev_en_hp: np.ndarray | None = None
        self._posture_prev_en_supp: np.ndarray | None = None
        self._posture_prev_en_alive: np.ndarray | None = None
        self._posture_last_time: np.ndarray | None = None
        self._coach_axes: dict[str, float] = {
            "aggression": 0.0,
            "flank_b": 0.0,
            "flash_safety": 0.0,
            "cohesion": 0.0,
        }

    def set_coach_axes(self, axes: dict[str, float] | None) -> None:
        """Set optional System-2 tactical coach steering axes clamped to ``[-1.0, 1.0]``."""
        if axes is None:
            self._coach_axes = {
                "aggression": 0.0,
                "flank_b": 0.0,
                "flash_safety": 0.0,
                "cohesion": 0.0,
            }
            return
        updated: dict[str, float] = {}
        for key in ("aggression", "flank_b", "flash_safety", "cohesion"):
            val = float(axes.get(key, 0.0))
            if not np.isfinite(val):
                val = 0.0
            updated[key] = float(np.clip(val, -1.0, 1.0))
        self._coach_axes = updated

    @staticmethod
    def _apply_coach_cohesion_nav(
        nav_dx: np.ndarray,
        nav_dy: np.ndarray,
        tok_idx: _TokenIndex,
        cohesion: float,
        channeling: np.ndarray,
        red_retake: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Honest-view teammate grouping (cohesion >= 0.25) or split spread (cohesion <= -0.25)."""
        if abs(cohesion) < 0.25:
            return nav_dx, nav_dy
        ally = tok_idx.nearest(TOK_ALLY)
        if not ally.found.any():
            return nav_dx, nav_dy
        eligible = ally.found & (~channeling) & (~red_retake)
        if not eligible.any():
            return nav_dx, nav_dy
        if cohesion >= 0.25:
            max_gap = np.float32(max(4.5, 10.0 - 4.5 * cohesion))
            pull = eligible & (ally.dist > max_gap)
            if pull.any():
                w = np.float32(0.30 + 0.25 * cohesion)
                nav_dx = np.where(pull, nav_dx * (_F1 - w) + ally.dx * w, nav_dx)
                nav_dy = np.where(pull, nav_dy * (_F1 - w) + ally.dy * w, nav_dy)
        else:
            split_strength = -cohesion
            min_sep = np.float32(4.0 + 3.0 * split_strength)
            push_apart = eligible & (ally.dist < min_sep) & (ally.dist > _F1E_3)
            if push_apart.any():
                inv_d = _F1 / np.maximum(ally.dist, _F1E_3)
                rep_mag = np.float32(3.5 * split_strength)
                nav_dx = np.where(push_apart, nav_dx - ally.dx * inv_d * rep_mag, nav_dx)
                nav_dy = np.where(push_apart, nav_dy - ally.dy * inv_d * rep_mag, nav_dy)
        return nav_dx, nav_dy

    def reset(self, n_envs: int | None = None, team_size: int | None = None) -> None:
        """Reset per-round randomized tactical plans."""
        if n_envs is not None and n_envs > 0:
            self._n_envs = int(n_envs)
            self._round_site_pref = self.rng.integers(0, 2, size=self._n_envs, dtype=np.uint8)
            self._flank_sign = np.where(
                self.rng.integers(0, 2, size=self._n_envs) == 0, -1.0, 1.0
            ).astype(np.float32)
        else:
            self._n_envs = 0
            self._round_site_pref = None
            self._flank_sign = None
        self._last_xy = None
        self._last_time = None
        self._stall_ticks = None
        self._heal_stall_ticks = None
        self._heal_cooldown = None
        self._heal_stall_streak = None
        self._heal_prev_paused = None
        self._heal_prev_med = None
        self._heal_last_time = None
        self._heal_prev_x = None
        self._heal_prev_y = None
        self._heal_blk_x = None
        self._heal_blk_y = None
        self._heal_blk_cd = None
        self._ticks_since_vis = None
        self._ping_last_time = None
        self._fresh_ping_grace = None
        self._escape_ticks = None
        self._escape_vec = None
        self._escape_origin = None
        self._escape_last_time = None
        self._osc_ref_xy = None
        self._osc_ticks = None
        self._vault_cd = None
        self.last_postures = None
        self.last_callouts = None
        self._comms_prev_vis = None
        self._comms_sent_bomb = None
        self._comms_sent_not_here = None
        self._comms_cd = None
        self._comms_caller_cd = None
        self._comms_last_time = None
        self._posture_still_ticks = None
        self._posture_prone_fire_blocked = None
        self._posture_prone_banned = None
        self._posture_open_spot = None
        self._posture_prev_req = None
        self._posture_prev_fired = None
        self._posture_prev_ammo = None
        self._posture_prev_en_hp = None
        self._posture_prev_en_supp = None
        self._posture_prev_en_alive = None
        self._posture_last_time = None

    def reset_envs(self, done_mask: np.ndarray) -> None:
        """Resample tactical plans only for environments that just finished."""
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        if self._round_site_pref is None or self._round_site_pref.shape[0] != done.shape[0]:
            self.reset(n_envs=done.shape[0])
            return
        k = int(done.sum())
        if k > 0:
            self._round_site_pref[done] = self.rng.integers(0, 2, size=k, dtype=np.uint8)
            self._flank_sign[done] = np.where(
                self.rng.integers(0, 2, size=k) == 0, -1.0, 1.0
            ).astype(np.float32)
            if self._stall_ticks is not None and self._stall_ticks.shape[0] == done.shape[0]:
                self._stall_ticks[done] = 0
                if self._last_xy is not None:
                    self._last_xy[done] = _FM1
                if self._last_time is not None:
                    self._last_time[done] = _FM1
            if self._heal_stall_ticks is not None and self._heal_stall_ticks.shape[0] == done.shape[0]:
                self._heal_stall_ticks[done] = 0
                if self._heal_cooldown is not None:
                    self._heal_cooldown[done] = 0
                if self._heal_stall_streak is not None:
                    self._heal_stall_streak[done] = 0
                if self._heal_prev_paused is not None:
                    self._heal_prev_paused[done] = False
                if self._heal_prev_med is not None:
                    self._heal_prev_med[done] = _FM1
                if self._heal_last_time is not None:
                    self._heal_last_time[done] = _FM1
                if self._heal_prev_x is not None:
                    self._heal_prev_x[done] = _F_BLK_UNSET
                if self._heal_prev_y is not None:
                    self._heal_prev_y[done] = _F_BLK_UNSET
                if self._heal_blk_x is not None:
                    self._heal_blk_x[done] = _F_BLK_UNSET
                if self._heal_blk_y is not None:
                    self._heal_blk_y[done] = _F_BLK_UNSET
                if self._heal_blk_cd is not None:
                    self._heal_blk_cd[done] = 0
            if self._ticks_since_vis is not None and self._ticks_since_vis.shape[0] == done.shape[0]:
                self._ticks_since_vis[done] = 40
            if self._ping_last_time is not None and self._ping_last_time.shape[0] == done.shape[0]:
                self._ping_last_time[done] = _FM1
            if self._fresh_ping_grace is not None and self._fresh_ping_grace.shape[0] == done.shape[0]:
                self._fresh_ping_grace[done] = 0
            if self._escape_ticks is not None and self._escape_ticks.shape[0] == done.shape[0]:
                self._escape_ticks[done] = 0
                if self._escape_last_time is not None:
                    self._escape_last_time[done] = _FM1
                if self._osc_ticks is not None:
                    self._osc_ticks[done] = 0
            if self._vault_cd is not None and self._vault_cd.shape[0] == done.shape[0]:
                self._vault_cd[done] = 0
            if self._posture_still_ticks is not None and self._posture_still_ticks.shape[0] == done.shape[0]:
                self._posture_still_ticks[done] = 0
                if self._posture_prone_fire_blocked is not None:
                    self._posture_prone_fire_blocked[done] = 0
                if self._posture_prone_banned is not None:
                    self._posture_prone_banned[done] = False
                if self._posture_open_spot is not None:
                    self._posture_open_spot[done] = True
                if self._posture_prev_req is not None:
                    self._posture_prev_req[done] = _PACT_KEEP
                if self._posture_prev_fired is not None:
                    self._posture_prev_fired[done] = False
                if self._posture_prev_ammo is not None:
                    self._posture_prev_ammo[done] = _F1
                if self._posture_prev_en_hp is not None:
                    self._posture_prev_en_hp[done] = _FM1
                if self._posture_prev_en_supp is not None:
                    self._posture_prev_en_supp[done] = _FM1
                if self._posture_prev_en_alive is not None:
                    self._posture_prev_en_alive[done] = _FM1
                if self._posture_last_time is not None:
                    self._posture_last_time[done] = _FM1
            if self._comms_prev_vis is not None and self._comms_prev_vis.shape[0] == done.shape[0]:
                self._comms_prev_vis[done] = False
                if self._comms_sent_bomb is not None:
                    self._comms_sent_bomb[done] = False
                if self._comms_sent_not_here is not None:
                    self._comms_sent_not_here[done] = False
                if self._comms_cd is not None:
                    self._comms_cd[done] = 0
                if self._comms_caller_cd is not None:
                    self._comms_caller_cd[done] = 0
                if self._comms_last_time is not None:
                    self._comms_last_time[done] = _FM1

    def _consume_fresh_ping_grace(
        self, emitted_mask: np.ndarray, *, env_indices: np.ndarray | None = None
    ) -> None:
        """Clear the fresh-contact grace window on agents that just emitted a ping."""
        if self._fresh_ping_grace is None or not emitted_mask.any():
            return
        if env_indices is None:
            if self._fresh_ping_grace.shape == emitted_mask.shape:
                self._fresh_ping_grace[emitted_mask] = 0
        else:
            sub = self._fresh_ping_grace[env_indices]
            if sub.shape == emitted_mask.shape:
                sub[emitted_mask] = 0
                self._fresh_ping_grace[env_indices] = sub

    def _update_new_contact_ping_gate(
        self,
        enemy_vis: _NearestToken,
        tok_idx: _TokenIndex,
        time_norm: np.ndarray,
        rule_card: np.ndarray | None,
        *,
        env_indices: np.ndarray | None = None,
        compute_gate: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | np.bool_]:
        """A3 disciplined bot pinging: allow ping only on fresh contact (>= 40 ticks since last
        visible enemy, with a 4-tick turn-to-align grace window) OR when nearest visible enemy
        is > 6.0 m from every active team ping."""
        n_envs, team_size = time_norm.shape
        if env_indices is None:
            if self._ticks_since_vis is None or self._ticks_since_vis.shape != (n_envs, team_size):
                self._ticks_since_vis = np.full((n_envs, team_size), 40, dtype=np.int32)
                self._ping_last_time = np.full((n_envs, team_size), _FM1, dtype=np.float32)
                self._fresh_ping_grace = np.zeros((n_envs, team_size), dtype=np.int8)
            tsv = self._ticks_since_vis
            prev_t = self._ping_last_time
            grace = self._fresh_ping_grace
        else:
            max_idx = int(env_indices.max()) + 1 if env_indices.size > 0 else n_envs
            if (
                self._ticks_since_vis is None
                or self._ticks_since_vis.shape[0] < max_idx
                or self._ticks_since_vis.shape[1] != team_size
            ):
                rows = max(self._n_envs, max_idx)
                self._ticks_since_vis = np.full((rows, team_size), 40, dtype=np.int32)
                self._ping_last_time = np.full((rows, team_size), _FM1, dtype=np.float32)
                self._fresh_ping_grace = np.zeros((rows, team_size), dtype=np.int8)
            tsv = self._ticks_since_vis[env_indices]
            prev_t = self._ping_last_time[env_indices]
            grace = self._fresh_ping_grace[env_indices]

        assert prev_t is not None and grace is not None
        # Reset on episode boundaries / retake restores where time regresses.
        new_round = (prev_t >= _F0) & (time_norm < (prev_t - np.float32(1e-6)))
        if new_round.any():
            tsv = np.where(new_round, np.int32(40), tsv)
            grace = np.where(new_round, np.int8(0), grace)

        # Grant a 4-tick grace window on fresh contact so off-axis turns (e.g. ±15° sprint cap)
        # still ping once aligned within _DEG_15, cleared immediately when a ping fires.
        fresh_onset = enemy_vis.found & (tsv >= 40)
        grace_active = np.where(fresh_onset, np.int8(4), np.where(enemy_vis.found, grace, np.int8(0)))
        was_fresh = grace_active > 0
        grace_next = np.where(
            enemy_vis.found,
            np.maximum(grace_active - np.int8(1), np.int8(0)),
            np.int8(0),
        )
        tsv_next = np.where(enemy_vis.found, np.int32(0), np.minimum(tsv + np.int32(1), np.int32(1000)))
        if env_indices is None:
            self._ticks_since_vis = tsv_next
            self._ping_last_time = time_norm.astype(np.float32, copy=True)
            self._fresh_ping_grace = grace_next
        else:
            self._ticks_since_vis[env_indices] = tsv_next
            self._ping_last_time[env_indices] = time_norm
            self._fresh_ping_grace[env_indices] = grace_next

        if not compute_gate:
            return _get_false_mask(n_envs, team_size), np.bool_(False)

        if enemy_vis.any_found:
            ping_tok = tok_idx.nearest(TOK_PING)
            ping_near = tok_idx.ping_near_point(enemy_vis.dx, enemy_vis.dy, radius_m=6.0)
            gate = (~ping_near) & (was_fresh | ping_tok.found)
        else:
            gate = _get_false_mask(n_envs, team_size)

        if rule_card is not None:
            rc_arr = np.asarray(rule_card)
            if rc_arr.ndim == 2 and rc_arr.shape[0] == n_envs and rc_arr.shape[1] > 9:
                prox_radio: np.ndarray | np.bool_ = (rc_arr[:, 9] > _F05)[:, None]
            else:
                prox_radio = np.bool_(False)
        else:
            prox_radio = np.bool_(False)
        return gate, prox_radio

    def _detect_low_cover_stall(
        self,
        self_obs: np.ndarray,
        nav_dx: np.ndarray,
        nav_dy: np.ndarray,
        env_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Detect agents blocked by vision-transparent low cover across consecutive sim ticks."""
        n, t = nav_dx.shape
        cur_time = self_obs[..., OBS_TIME]
        if env_indices is None:
            if self._last_xy is None or self._last_xy.shape != (n, t, 2):
                self._last_xy = np.stack(
                    [self_obs[..., OBS_X] * _MAP_W_F, self_obs[..., OBS_Y] * _MAP_H_F], axis=-1
                )
                self._last_time = cur_time.copy()
                self._stall_ticks = np.zeros((n, t), dtype=np.uint8)
                return _get_false_mask(n, t)
            time_advanced = cur_time > (self._last_time + _F1E_6)
            if not time_advanced.any():
                reset_ep = cur_time < (self._last_time - _F1E_6)
                if not reset_ep.any():
                    return self._stall_ticks >= _U8_2
                x = self_obs[..., OBS_X] * _MAP_W_F
                y = self_obs[..., OBS_Y] * _MAP_H_F
                self._stall_ticks = np.where(reset_ep, _U8_0, self._stall_ticks)
                self._last_xy[..., 0] = np.where(reset_ep, x, self._last_xy[..., 0])
                self._last_xy[..., 1] = np.where(reset_ep, y, self._last_xy[..., 1])
                self._last_time = np.where(reset_ep, cur_time, self._last_time)
                return self._stall_ticks >= _U8_2
            x = self_obs[..., OBS_X] * _MAP_W_F
            y = self_obs[..., OBS_Y] * _MAP_H_F
            vx = self_obs[..., OBS_VX]
            vy = self_obs[..., OBS_VY]
            want_move = (nav_dx * nav_dx + nav_dy * nav_dy) > _F_WANT_MOVE2
            dx = x - self._last_xy[..., 0]
            dy = y - self._last_xy[..., 1]
            moved2 = dx * dx + dy * dy
            speed2 = vx * vx + vy * vy
            stuck_now = (
                time_advanced
                & (self._last_time >= _F0)
                & want_move
                & (moved2 < _F_MOVED2_LOW_COVER)
                & (speed2 < _F_SPEED2_LOW_COVER)
            )
            if time_advanced.all():
                if stuck_now.any():
                    nxt_st = self._stall_ticks + _U8_1
                    nxt_st = np.where(nxt_st >= _STALL_WRAP_AT, _STALL_WRAP_TO, nxt_st)
                    self._stall_ticks = np.where(stuck_now, nxt_st, _U8_0)
                else:
                    self._stall_ticks.fill(0)
                self._last_xy[..., 0] = x
                self._last_xy[..., 1] = y
                np.copyto(self._last_time, cur_time)
                return self._stall_ticks >= _U8_2
            reset_ep = cur_time < (self._last_time - _F1E_6)
            nxt_st = self._stall_ticks + _U8_1
            nxt_st = np.where(nxt_st >= _STALL_WRAP_AT, _STALL_WRAP_TO, nxt_st)
            self._stall_ticks = np.where(
                reset_ep,
                _U8_0,
                np.where(
                    time_advanced,
                    np.where(
                        stuck_now,
                        nxt_st,
                        _U8_0,
                    ),
                    self._stall_ticks,
                ),
            )
            upd = time_advanced | reset_ep
            self._last_xy[..., 0] = np.where(upd, x, self._last_xy[..., 0])
            self._last_xy[..., 1] = np.where(upd, y, self._last_xy[..., 1])
            self._last_time = np.where(upd, cur_time, self._last_time)
            return self._stall_ticks >= _U8_2

        if n == 0:
            return _get_false_mask(0, t)
        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._round_site_pref.shape[0] if self._round_site_pref is not None else 0,
            int(idx.max()) + 1,
        )
        if (
            self._last_xy is None
            or self._last_time is None
            or self._stall_ticks is None
            or self._last_xy.shape[0] < n_full
            or self._last_xy.shape[1] != t
        ):
            self._last_xy = np.full((n_full, t, 2), _FM1, dtype=np.float32)
            self._last_time = np.full((n_full, t), _FM1, dtype=np.float32)
            self._stall_ticks = np.zeros((n_full, t), dtype=np.uint8)

        last_xy = self._last_xy[idx]
        last_time = self._last_time[idx]
        stall_ticks = self._stall_ticks[idx]

        time_advanced = cur_time > (last_time + _F1E_6)
        if not time_advanced.any():
            reset_ep = cur_time < (last_time - _F1E_6)
            if not reset_ep.any():
                return stall_ticks >= _U8_2
            x = self_obs[..., OBS_X] * _MAP_W_F
            y = self_obs[..., OBS_Y] * _MAP_H_F
            new_stall = np.where(reset_ep, _U8_0, stall_ticks)
            new_xy = np.empty_like(last_xy)
            new_xy[..., 0] = np.where(reset_ep, x, last_xy[..., 0])
            new_xy[..., 1] = np.where(reset_ep, y, last_xy[..., 1])
            new_time = np.where(reset_ep, cur_time, last_time)
            self._stall_ticks[idx] = new_stall
            self._last_xy[idx] = new_xy
            self._last_time[idx] = new_time
            return new_stall >= _U8_2

        x = self_obs[..., OBS_X] * _MAP_W_F
        y = self_obs[..., OBS_Y] * _MAP_H_F
        vx = self_obs[..., OBS_VX]
        vy = self_obs[..., OBS_VY]
        want_move = (nav_dx * nav_dx + nav_dy * nav_dy) > _F_WANT_MOVE2
        dx = x - last_xy[..., 0]
        dy = y - last_xy[..., 1]
        moved2 = dx * dx + dy * dy
        speed2 = vx * vx + vy * vy
        stuck_now = (
            time_advanced
            & (last_time >= _F0)
            & want_move
            & (moved2 < _F_MOVED2_LOW_COVER)
            & (speed2 < _F_SPEED2_LOW_COVER)
        )
        if time_advanced.all():
            if stuck_now.any():
                nxt_st = stall_ticks + _U8_1
                nxt_st = np.where(nxt_st >= _STALL_WRAP_AT, _STALL_WRAP_TO, nxt_st)
                new_stall = np.where(stuck_now, nxt_st, _U8_0)
            else:
                new_stall = np.zeros((n, t), dtype=np.uint8)
            self._stall_ticks[idx] = new_stall
            self._last_xy[idx] = np.stack((x, y), axis=-1)
            self._last_time[idx] = cur_time
            return new_stall >= _U8_2

        reset_ep = cur_time < (last_time - _F1E_6)
        nxt_st = stall_ticks + _U8_1
        nxt_st = np.where(nxt_st >= _STALL_WRAP_AT, _STALL_WRAP_TO, nxt_st)
        new_stall = np.where(
            reset_ep,
            _U8_0,
            np.where(
                time_advanced,
                np.where(
                    stuck_now,
                    nxt_st,
                    _U8_0,
                ),
                stall_ticks,
            ),
        )
        upd = time_advanced | reset_ep
        new_xy = np.empty_like(last_xy)
        new_xy[..., 0] = np.where(upd, x, last_xy[..., 0])
        new_xy[..., 1] = np.where(upd, y, last_xy[..., 1])
        new_time = np.where(upd, cur_time, last_time)
        self._stall_ticks[idx] = new_stall
        self._last_xy[idx] = new_xy
        self._last_time[idx] = new_time
        return new_stall >= _U8_2

    def _ensure_heal_stall_state(
        self, n_batch: int, team_size: int, env_indices: np.ndarray | None
    ) -> np.ndarray | None:
        """Ensure per-(env, agent) Smoker heal-stall arrays cover ``env_indices`` (or full ``n_batch``)."""
        k_blk = HEAL_ALLY_BLOCKED_SLOTS
        if env_indices is None:
            if (
                self._heal_stall_ticks is None
                or self._heal_stall_ticks.shape != (n_batch, team_size)
            ):
                self._heal_stall_ticks = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._heal_cooldown = np.zeros((n_batch, team_size), dtype=np.uint16)
                self._heal_stall_streak = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._heal_prev_paused = np.zeros((n_batch, team_size), dtype=bool)
                self._heal_prev_med = np.full((n_batch, team_size), _FM1, dtype=np.float32)
                self._heal_last_time = np.full((n_batch, team_size), _FM1, dtype=np.float32)
                self._heal_prev_x = np.full((n_batch, team_size), _F_BLK_UNSET, dtype=np.float32)
                self._heal_prev_y = np.full((n_batch, team_size), _F_BLK_UNSET, dtype=np.float32)
                self._heal_blk_x = np.full((n_batch, team_size, k_blk), _F_BLK_UNSET, dtype=np.float32)
                self._heal_blk_y = np.full((n_batch, team_size, k_blk), _F_BLK_UNSET, dtype=np.float32)
                self._heal_blk_cd = np.zeros((n_batch, team_size, k_blk), dtype=np.uint16)
            return None

        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._heal_stall_ticks.shape[0] if self._heal_stall_ticks is not None else 0,
            int(idx.max()) + 1 if idx.size > 0 else 0,
        )
        if (
            self._heal_stall_ticks is None
            or self._heal_stall_ticks.shape[0] < n_full
            or self._heal_stall_ticks.shape[1] != team_size
        ):
            old_ok = (
                self._heal_stall_ticks is not None
                and self._heal_stall_ticks.shape[1] == team_size
            )
            m = min(self._heal_stall_ticks.shape[0], n_full) if old_ok else 0

            def _grow_h(
                old: np.ndarray | None, dtype: Any, fill: Any, shape_tail: tuple[int, ...] = ()
            ) -> np.ndarray:
                arr = np.full((n_full, team_size, *shape_tail), fill, dtype=dtype)
                if old_ok and old is not None and m > 0:
                    arr[:m] = old[:m]
                return arr

            self._heal_stall_ticks = _grow_h(self._heal_stall_ticks, np.uint8, 0)
            self._heal_cooldown = _grow_h(self._heal_cooldown, np.uint16, 0)
            self._heal_stall_streak = _grow_h(self._heal_stall_streak, np.uint8, 0)
            self._heal_prev_paused = _grow_h(self._heal_prev_paused, bool, False)
            self._heal_prev_med = _grow_h(self._heal_prev_med, np.float32, _FM1)
            self._heal_last_time = _grow_h(self._heal_last_time, np.float32, _FM1)
            self._heal_prev_x = _grow_h(self._heal_prev_x, np.float32, _F_BLK_UNSET)
            self._heal_prev_y = _grow_h(self._heal_prev_y, np.float32, _F_BLK_UNSET)
            self._heal_blk_x = _grow_h(self._heal_blk_x, np.float32, _F_BLK_UNSET, (k_blk,))
            self._heal_blk_y = _grow_h(self._heal_blk_y, np.float32, _F_BLK_UNSET, (k_blk,))
            self._heal_blk_cd = _grow_h(self._heal_blk_cd, np.uint16, 0, (k_blk,))
        return idx

    def _apply_smoker_buddy_heal_tracked(
        self,
        self_obs: np.ndarray,
        nav_dx: np.ndarray,
        nav_dy: np.ndarray,
        is_smoker: np.ndarray,
        med_ready: np.ndarray,
        enemy_vis: _NearestToken,
        suppression: np.ndarray,
        blinded: np.ndarray,
        red_retake: np.ndarray,
        channeling: np.ndarray,
        tok_idx: _TokenIndex,
        *,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Wrap buddy field-heal with an honest-view stall guard keyed on ``OBS_MED_POOL``.

        If a Smoker pauses beside a wounded ally for ``HEAL_ALLY_STALL_TICKS`` consecutive
        ticks without ``OBS_MED_POOL`` decreasing (e.g. ally is behind a wall, closed door,
        or cover after #542), record that ally's world position in a small per-Smoker cache
        (``HEAL_ALLY_BLOCKED_SLOTS``) with exponential cooldown backoff
        (``HEAL_ALLY_STALL_COOLDOWN`` doubling up to ``HEAL_ALLY_STALL_MAX_COOLDOWN``).
        Cooldown blocks only wounded allies within ``HEAL_ALLY_BLOCKED_RADIUS`` of an active
        stalled spot, so a newly wounded reachable ally or a moved ally resumes healing
        promptly while stationary or wall-pacing blocked pairs still back off. Any real
        ``OBS_MED_POOL`` drop clears stall, blocked spots, cooldown, and backoff streak.
        """
        n, t = nav_dx.shape
        if n == 0 or self_obs.shape[-1] <= OBS_MED_POOL:
            return _apply_smoker_buddy_heal(
                nav_dx,
                nav_dy,
                is_smoker,
                med_ready,
                enemy_vis,
                suppression,
                blinded,
                red_retake,
                channeling,
                tok_idx,
            )

        cur_med = self_obs[..., OBS_MED_POOL]
        cur_time = self_obs[..., OBS_TIME]
        heal_blocked: np.ndarray | None = None
        wounded: _NearestToken | None = None
        cur_wx: np.ndarray | None = None
        cur_wy: np.ndarray | None = None
        upd_mask: np.ndarray | None = None
        idx: np.ndarray | None = None

        if self._heal_stall_ticks is not None:
            idx = self._ensure_heal_stall_state(n, t, env_indices)
            if idx is None:
                stall = self._heal_stall_ticks
                cooldown = self._heal_cooldown
                streak = self._heal_stall_streak
                prev_paused = self._heal_prev_paused
                prev_med = self._heal_prev_med
                last_time = self._heal_last_time
                prev_x = self._heal_prev_x
                prev_y = self._heal_prev_y
                blk_x = self._heal_blk_x
                blk_y = self._heal_blk_y
                blk_cd = self._heal_blk_cd
            else:
                stall = self._heal_stall_ticks[idx]
                cooldown = self._heal_cooldown[idx]
                streak = self._heal_stall_streak[idx]
                prev_paused = self._heal_prev_paused[idx]
                prev_med = self._heal_prev_med[idx]
                last_time = self._heal_last_time[idx]
                prev_x = self._heal_prev_x[idx]
                prev_y = self._heal_prev_y[idx]
                blk_x = self._heal_blk_x[idx]
                blk_y = self._heal_blk_y[idx]
                blk_cd = self._heal_blk_cd[idx]
            assert (
                cooldown is not None
                and streak is not None
                and prev_paused is not None
                and prev_med is not None
                and last_time is not None
                and prev_x is not None
                and prev_y is not None
                and blk_x is not None
                and blk_y is not None
                and blk_cd is not None
            )

            first_init = last_time < _F0
            reset_ep = (~first_init) & (cur_time < (last_time - _F1E_6))
            time_advanced = (~first_init) & (cur_time > (last_time + _F1E_6))
            upd_mask = first_init | reset_ep | time_advanced

            if first_init.any() or reset_ep.any():
                clr = first_init | reset_ep
                clr3 = clr[..., None]
                stall = np.where(clr, _U8_0, stall)
                cooldown = np.where(clr, _U16_0, cooldown)
                streak = np.where(clr, _U8_0, streak)
                prev_paused = np.where(clr, False, prev_paused)
                prev_med = np.where(clr, cur_med, prev_med)
                last_time = np.where(clr, cur_time, last_time)
                prev_x = np.where(clr, _F_BLK_UNSET, prev_x)
                prev_y = np.where(clr, _F_BLK_UNSET, prev_y)
                blk_x = np.where(clr3, _F_BLK_UNSET, blk_x)
                blk_y = np.where(clr3, _F_BLK_UNSET, blk_y)
                blk_cd = np.where(clr3, _U16_0, blk_cd)

            med_dropped = np.zeros((n, t), dtype=bool)
            if time_advanced.any():
                med_dropped = (
                    time_advanced & (prev_med >= _F0) & (cur_med < (prev_med - HEAL_MED_DROP_EPS))
                )
                dec_blk = time_advanced[..., None] & (~med_dropped[..., None]) & (blk_cd > _U16_0)
                if med_dropped.any():
                    md3 = med_dropped[..., None]
                    stall = np.where(med_dropped, _U8_0, stall)
                    streak = np.where(med_dropped, _U8_0, streak)
                    blk_x = np.where(md3, _F_BLK_UNSET, blk_x)
                    blk_y = np.where(md3, _F_BLK_UNSET, blk_y)
                    blk_cd = np.where(md3, _U16_0, blk_cd)
                if dec_blk.any():
                    blk_cd = np.where(dec_blk, blk_cd - _U16_1, blk_cd)

            has_active_blk = bool((blk_cd > _U16_0).any())
            need_wounded = bool((time_advanced & prev_paused).any() or has_active_blk)
            matched_cd: np.ndarray | None = None
            if need_wounded and is_smoker.any() and tok_idx._ensure_ally():
                wounded = tok_idx.nearest_wounded_ally(
                    min_hp=0.01,
                    max_hp=float(HEAL_ALLY_MAX_HP),
                    max_dist=float(HEAL_ALLY_SEARCH_DIST),
                )
                if wounded.any_found:
                    self_wx = self_obs[..., OBS_X] * _MAP_W_F
                    self_wy = self_obs[..., OBS_Y] * _MAP_H_F
                    cur_wx = self_wx + wounded.dx
                    cur_wy = self_wy + wounded.dy
                    if has_active_blk:
                        matched_cd = _match_heal_blocked_cd(
                            blk_x, blk_y, blk_cd, wounded.found, cur_wx, cur_wy
                        )
                        cand_rows = (matched_cd > _U16_0) & is_smoker
                        if cand_rows.any():
                            alt = tok_idx.nearest_wounded_ally_unblocked(
                                self_wx,
                                self_wy,
                                blk_x,
                                blk_y,
                                blk_cd,
                                row_mask=cand_rows,
                                min_hp=0.01,
                                max_hp=float(HEAL_ALLY_MAX_HP),
                                max_dist=float(HEAL_ALLY_SEARCH_DIST),
                            )
                            use_alt = cand_rows & alt.found
                            if use_alt.any():
                                wounded = _merge_wounded_tokens(wounded, alt, use_alt)
                                cur_wx = self_wx + wounded.dx
                                cur_wy = self_wy + wounded.dy
                                matched_cd = np.where(use_alt, _U16_0, matched_cd)

            if time_advanced.any():
                if (
                    wounded is not None
                    and wounded.any_found
                    and cur_wx is not None
                    and cur_wy is not None
                    and prev_paused.any()
                ):
                    has_prev = np.isfinite(prev_x) & np.isfinite(prev_y)
                    sw_cand = time_advanced & (~med_dropped) & prev_paused & has_prev & wounded.found
                    safe_px = np.where(sw_cand, prev_x, _F0)
                    safe_py = np.where(sw_cand, prev_y, _F0)
                    dx_sw = np.where(sw_cand, cur_wx, _F0) - safe_px
                    dy_sw = np.where(sw_cand, cur_wy, _F0) - safe_py
                    target_switched = sw_cand & ((dx_sw * dx_sw + dy_sw * dy_sw) >= _HEAL_BLK_R2)
                else:
                    target_switched = np.zeros((n, t), dtype=bool)
                inc_stall = time_advanced & (~med_dropped) & prev_paused & (~target_switched)
                clr_stall = time_advanced & (~med_dropped) & ((~prev_paused) | target_switched)

                if inc_stall.any():
                    nxt_stall = stall + _U8_1
                    trip = inc_stall & (nxt_stall >= np.uint8(HEAL_ALLY_STALL_TICKS))
                    stall = np.where(trip, _U8_0, np.where(inc_stall, nxt_stall, stall))
                    if trip.any():
                        cd_backoff = np.minimum(
                            np.uint16(HEAL_ALLY_STALL_COOLDOWN) << streak.astype(np.uint16),
                            np.uint16(HEAL_ALLY_STALL_MAX_COOLDOWN),
                        ).astype(np.uint16, copy=False)
                        blk_x = blk_x.copy()
                        blk_y = blk_y.copy()
                        blk_cd = blk_cd.copy()
                        tr, tc = np.nonzero(trip)
                        slot = blk_cd[tr, tc].argmin(axis=-1)
                        tx = prev_x[tr, tc]
                        ty = prev_y[tr, tc]
                        if cur_wx is not None and cur_wy is not None and wounded is not None:
                            miss = (~np.isfinite(tx) | ~np.isfinite(ty)) & wounded.found[tr, tc]
                            if miss.any():
                                tx = np.where(miss, cur_wx[tr, tc], tx)
                                ty = np.where(miss, cur_wy[tr, tc], ty)
                        blk_x[tr, tc, slot] = tx
                        blk_y[tr, tc, slot] = ty
                        blk_cd[tr, tc, slot] = cd_backoff[tr, tc]
                        nxt_streak = np.minimum(
                            streak + _U8_1, np.uint8(HEAL_ALLY_STALL_MAX_SHIFT)
                        )
                        streak = np.where(trip, nxt_streak, streak)
                        if (
                            wounded is not None
                            and wounded.any_found
                            and cur_wx is not None
                            and cur_wy is not None
                        ):
                            if matched_cd is None:
                                matched_cd = np.zeros((n, t), dtype=np.uint16)
                            matched_cd[tr, tc] = _match_heal_blocked_cd(
                                blk_x[tr, tc],
                                blk_y[tr, tc],
                                blk_cd[tr, tc],
                                wounded.found[tr, tc],
                                cur_wx[tr, tc],
                                cur_wy[tr, tc],
                            )
                if clr_stall.any():
                    stall = np.where(clr_stall, _U8_0, stall)

                prev_med = np.where(time_advanced, cur_med, prev_med)
                last_time = np.where(time_advanced, cur_time, last_time)

            if matched_cd is not None and (matched_cd > _U16_0).any():
                heal_blocked = matched_cd > _U16_0

            if upd_mask.any():
                new_cd = matched_cd if matched_cd is not None else np.zeros((n, t), dtype=np.uint16)
                cooldown = np.where(upd_mask, new_cd, cooldown)
                if idx is None:
                    self._heal_stall_ticks = stall
                    self._heal_cooldown = cooldown
                    self._heal_stall_streak = streak
                    self._heal_prev_paused = prev_paused
                    self._heal_prev_med = prev_med
                    self._heal_last_time = last_time
                    self._heal_blk_x = blk_x
                    self._heal_blk_y = blk_y
                    self._heal_blk_cd = blk_cd
                else:
                    self._heal_stall_ticks[idx] = stall
                    self._heal_cooldown[idx] = cooldown
                    self._heal_stall_streak[idx] = streak
                    self._heal_prev_paused[idx] = prev_paused
                    self._heal_prev_med[idx] = prev_med
                    self._heal_last_time[idx] = last_time
                    self._heal_blk_x[idx] = blk_x
                    self._heal_blk_y[idx] = blk_y
                    self._heal_blk_cd[idx] = blk_cd

        nav_dx, nav_dy, healing_pause = _apply_smoker_buddy_heal(
            nav_dx,
            nav_dy,
            is_smoker,
            med_ready,
            enemy_vis,
            suppression,
            blinded,
            red_retake,
            channeling,
            tok_idx,
            heal_blocked=heal_blocked,
            wounded=wounded,
        )

        if healing_pause.any() and (cur_wx is None or cur_wy is None):
            wounded = tok_idx.nearest_wounded_ally(
                min_hp=0.01,
                max_hp=float(HEAL_ALLY_MAX_HP),
                max_dist=float(HEAL_ALLY_SEARCH_DIST),
            )
            cur_wx = self_obs[..., OBS_X] * _MAP_W_F + wounded.dx
            cur_wy = self_obs[..., OBS_Y] * _MAP_H_F + wounded.dy

        if self._heal_stall_ticks is None:
            if healing_pause.any():
                assert cur_wx is not None and cur_wy is not None
                idx = self._ensure_heal_stall_state(n, t, env_indices)
                assert (
                    self._heal_prev_paused is not None
                    and self._heal_prev_med is not None
                    and self._heal_last_time is not None
                    and self._heal_prev_x is not None
                    and self._heal_prev_y is not None
                )
                new_px = np.where(healing_pause, cur_wx, _F_BLK_UNSET)
                new_py = np.where(healing_pause, cur_wy, _F_BLK_UNSET)
                if idx is None:
                    self._heal_prev_paused = healing_pause.copy()
                    self._heal_prev_med = cur_med.copy()
                    self._heal_last_time = cur_time.copy()
                    self._heal_prev_x = new_px
                    self._heal_prev_y = new_py
                else:
                    self._heal_prev_paused[idx] = healing_pause
                    self._heal_prev_med[idx] = cur_med
                    self._heal_last_time[idx] = cur_time
                    self._heal_prev_x[idx] = new_px
                    self._heal_prev_y[idx] = new_py
        elif upd_mask is not None and upd_mask.any():
            assert (
                self._heal_prev_paused is not None
                and self._heal_prev_x is not None
                and self._heal_prev_y is not None
            )
            if healing_pause.any():
                assert cur_wx is not None and cur_wy is not None
                new_px = np.where(healing_pause, cur_wx, _F_BLK_UNSET)
                new_py = np.where(healing_pause, cur_wy, _F_BLK_UNSET)
            else:
                new_px = _F_BLK_UNSET
                new_py = _F_BLK_UNSET
            if idx is None:
                self._heal_prev_paused = np.where(upd_mask, healing_pause, self._heal_prev_paused)
                self._heal_prev_x = np.where(upd_mask, new_px, self._heal_prev_x)
                self._heal_prev_y = np.where(upd_mask, new_py, self._heal_prev_y)
            else:
                self._heal_prev_paused[idx] = np.where(
                    upd_mask, healing_pause, self._heal_prev_paused[idx]
                )
                self._heal_prev_x[idx] = np.where(upd_mask, new_px, self._heal_prev_x[idx])
                self._heal_prev_y[idx] = np.where(upd_mask, new_py, self._heal_prev_y[idx])

        return nav_dx, nav_dy, healing_pause

    def _ensure_state(self, n_envs: int) -> None:
        if self._round_site_pref is None or self._round_site_pref.shape[0] != n_envs:
            self.reset(n_envs=n_envs)

    def _resolve_round_state(
        self,
        n_batch: int,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Resolve per-env ``(round_site_pref, flank_sign, idx)`` for full or active-subset batches."""
        if env_indices is None:
            if n_batch == 0:
                return (
                    np.empty((0,), dtype=np.uint8),
                    np.empty((0,), dtype=np.float32),
                    None,
                )
            self._ensure_state(n_batch)
            assert self._round_site_pref is not None and self._flank_sign is not None
            return self._round_site_pref, self._flank_sign, None

        idx_raw = np.asarray(env_indices)
        if idx_raw.dtype == np.bool_:
            raise TypeError("env_indices must be integer indices, not a boolean mask")
        idx = idx_raw.astype(np.intp, copy=False)
        if idx.ndim != 1:
            raise ValueError(f"env_indices must be 1D, got shape {idx.shape}")
        if idx.shape[0] != n_batch:
            raise ValueError(
                f"env_indices length {idx.shape[0]} does not match batch size {n_batch}"
            )
        if n_batch == 0:
            return (
                np.empty((0,), dtype=np.uint8),
                np.empty((0,), dtype=np.float32),
                idx,
            )
        if int(idx.min()) < 0:
            raise ValueError(f"env_indices must be non-negative, got min={int(idx.min())}")
        max_idx = int(idx.max())
        if self._round_site_pref is None or max_idx >= self._round_site_pref.shape[0]:
            self.reset(n_envs=max_idx + 1)
        assert self._round_site_pref is not None and self._flank_sign is not None
        return self._round_site_pref[idx], self._flank_sign[idx], idx

    def _slice_team_obs(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract team views ``[N, team_size, ...]`` from ``BatchObs`` without redundant copies."""
        if team not in (0, 1):
            raise ValueError(f"team must be 0 (Blue) or 1 (Red), got {team}")
        if team_size < 1:
            raise ValueError(f"team_size must be >= 1, got {team_size}")
        start = 0 if team == 0 else team_size
        end = start + team_size

        raw_self = obs.self_obs if type(obs.self_obs) is np.ndarray else np.asarray(obs.self_obs)
        raw_ray = obs.ray_obs if type(obs.ray_obs) is np.ndarray else np.asarray(obs.ray_obs)
        raw_tok = obs.tokens if type(obs.tokens) is np.ndarray else np.asarray(obs.tokens)
        raw_tmask = (
            obs.token_mask if type(obs.token_mask) is np.ndarray else np.asarray(obs.token_mask)
        )
        if raw_self.shape[1] == team_size:
            self_obs = raw_self
            ray_obs = raw_ray
            tokens = raw_tok
            token_mask = raw_tmask
        else:
            self_obs = raw_self[:, start:end, :]
            ray_obs = raw_ray[:, start:end, :, :]
            tokens = raw_tok[:, start:end, :, :]
            token_mask = raw_tmask[:, start:end, :]
        if self_obs.dtype != np.float32:
            self_obs = self_obs.astype(np.float32)
        if ray_obs.dtype != np.float32:
            ray_obs = ray_obs.astype(np.float32)
        if tokens.dtype != np.float32:
            tokens = tokens.astype(np.float32)
        return self_obs, ray_obs, tokens, token_mask

    def _slice_team_nav_obs(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
    ) -> np.ndarray | None:
        """Extract optional team ``nav_obs`` ``[N, team_size, ...]`` when ``use_nav_obs_avoid=True``."""
        if not self.use_nav_obs_avoid or obs.nav_obs is None:
            return None
        raw_nav = obs.nav_obs if type(obs.nav_obs) is np.ndarray else np.asarray(obs.nav_obs)
        if raw_nav.shape[0] == 0:
            return None
        if raw_nav.shape[1] == team_size:
            nav = raw_nav
        else:
            start = 0 if team == 0 else team_size
            nav = raw_nav[:, start : start + team_size, :]
        if nav.dtype != np.float32:
            nav = nav.astype(np.float32)
        return nav

    @staticmethod
    def _extract_team_nav_obs(
        obs: BatchObs,
        team: int,
        team_size: int,
    ) -> np.ndarray | None:
        """Read optional team ``nav_obs`` ``[N, team_size, ...]`` regardless of ``use_nav_obs_avoid``."""
        if obs.nav_obs is None:
            return None
        raw_nav = obs.nav_obs if type(obs.nav_obs) is np.ndarray else np.asarray(obs.nav_obs)
        if raw_nav.ndim != 3 or raw_nav.shape[0] == 0:
            return None
        if raw_nav.shape[1] == team_size:
            nav = raw_nav
        else:
            start = 0 if team == 0 else team_size
            if raw_nav.shape[1] < start + team_size:
                return None
            nav = raw_nav[:, start : start + team_size, :]
        if nav.dtype != np.float32:
            nav = nav.astype(np.float32)
        return nav

    def _ensure_posture_state(
        self, n_batch: int, team_size: int, env_indices: np.ndarray | None
    ) -> np.ndarray | None:
        """Ensure per-(env, agent) posture state arrays cover ``env_indices`` (or full ``n_batch``)."""
        if env_indices is None:
            if (
                self._posture_still_ticks is None
                or self._posture_still_ticks.shape != (n_batch, team_size)
            ):
                self._posture_still_ticks = np.zeros((n_batch, team_size), dtype=np.uint16)
                self._posture_prone_fire_blocked = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._posture_prone_banned = np.zeros((n_batch, team_size), dtype=bool)
                self._posture_open_spot = np.ones((n_batch, team_size), dtype=bool)
                self._posture_prev_req = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._posture_prev_fired = np.zeros((n_batch, team_size), dtype=bool)
                self._posture_prev_ammo = np.ones((n_batch, team_size), dtype=np.float32)
                self._posture_prev_en_hp = np.full((n_batch, team_size), _FM1, dtype=np.float32)
                self._posture_prev_en_supp = np.full((n_batch, team_size), _FM1, dtype=np.float32)
                self._posture_prev_en_alive = np.full((n_batch, team_size), _FM1, dtype=np.float32)
                self._posture_last_time = np.full((n_batch, team_size), _FM1, dtype=np.float32)
            return None

        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._posture_still_ticks.shape[0] if self._posture_still_ticks is not None else 0,
            int(idx.max()) + 1 if idx.size > 0 else 0,
        )
        if (
            self._posture_still_ticks is None
            or self._posture_still_ticks.shape[0] < n_full
            or self._posture_still_ticks.shape[1] != team_size
        ):
            old_ok = (
                self._posture_still_ticks is not None
                and self._posture_still_ticks.shape[1] == team_size
            )
            m = min(self._posture_still_ticks.shape[0], n_full) if old_ok else 0

            def _grow(old: np.ndarray | None, shape: tuple[int, int], dtype: Any, fill: Any) -> np.ndarray:
                arr = np.full(shape, fill, dtype=dtype)
                if old_ok and old is not None and m > 0:
                    arr[:m] = old[:m]
                return arr

            sh = (n_full, team_size)
            self._posture_still_ticks = _grow(self._posture_still_ticks, sh, np.uint16, 0)
            self._posture_prone_fire_blocked = _grow(self._posture_prone_fire_blocked, sh, np.uint8, 0)
            self._posture_prone_banned = _grow(self._posture_prone_banned, sh, bool, False)
            self._posture_open_spot = _grow(self._posture_open_spot, sh, bool, True)
            self._posture_prev_req = _grow(self._posture_prev_req, sh, np.uint8, 0)
            self._posture_prev_fired = _grow(self._posture_prev_fired, sh, bool, False)
            self._posture_prev_ammo = _grow(self._posture_prev_ammo, sh, np.float32, 1.0)
            self._posture_prev_en_hp = _grow(self._posture_prev_en_hp, sh, np.float32, -1.0)
            self._posture_prev_en_supp = _grow(self._posture_prev_en_supp, sh, np.float32, -1.0)
            self._posture_prev_en_alive = _grow(self._posture_prev_en_alive, sh, np.float32, -1.0)
            self._posture_last_time = _grow(self._posture_last_time, sh, np.float32, -1.0)
        return idx

    def _decide_bot_posture(
        self,
        *,
        archetype: str,
        obs: BatchObs,
        self_obs: np.ndarray,
        team: int,
        team_size: int,
        alive: np.ndarray,
        move_dirs: np.ndarray,
        stance_acts: np.ndarray,
        is_breacher: np.ndarray,
        is_smoker: np.ndarray,
        is_scout: np.ndarray,
        has_shotgun: np.ndarray,
        has_carbine: np.ndarray,
        has_dmr: np.ndarray,
        is_reloading: np.ndarray,
        enemy_vis: _NearestToken,
        enemy_mem: _NearestToken,
        he_dodge: np.ndarray,
        channeling: np.ndarray,
        at_anchor: np.ndarray | None = None,
        brace_hold: np.ndarray | None = None,
        site_dist: np.ndarray | None = None,
        fast_push_mask: np.ndarray | None = None,
        rotate_mask: np.ndarray | None = None,
        env_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute honest-view posture commands ``uint8 [N, T]`` in ``{0=KEEP,1=STAND,2=CROUCH,3=PRONE}``.

        Stores the result in ``self.last_postures`` without altering ``(move_dirs, aim_deltas, stance_acts)``.
        Reads strictly honest-view inputs (``self_obs``, ``tokens``, optional ``nav_obs``); never ``global_state``.
        """
        n_envs = self_obs.shape[0]
        if n_envs == 0:
            self.last_postures = np.zeros((0, team_size), dtype=np.uint8)
            return self.last_postures

        idx = self._ensure_posture_state(n_envs, team_size, env_indices)
        assert self._posture_still_ticks is not None
        assert self._posture_prone_fire_blocked is not None
        assert self._posture_prone_banned is not None
        assert self._posture_open_spot is not None
        assert self._posture_prev_req is not None
        assert self._posture_prev_fired is not None
        assert self._posture_prev_ammo is not None
        assert self._posture_prev_en_hp is not None
        assert self._posture_prev_en_supp is not None
        assert self._posture_prev_en_alive is not None
        assert self._posture_last_time is not None

        if idx is None:
            still = self._posture_still_ticks
            pfb = self._posture_prone_fire_blocked
            banned = self._posture_prone_banned
            open_spot = self._posture_open_spot
            prev_req = self._posture_prev_req
            prev_fired = self._posture_prev_fired
            prev_ammo = self._posture_prev_ammo
            prev_en_hp = self._posture_prev_en_hp
            prev_en_supp = self._posture_prev_en_supp
            prev_en_alive = self._posture_prev_en_alive
            last_t = self._posture_last_time
        else:
            still = self._posture_still_ticks[idx]
            pfb = self._posture_prone_fire_blocked[idx]
            banned = self._posture_prone_banned[idx]
            open_spot = self._posture_open_spot[idx]
            prev_req = self._posture_prev_req[idx]
            prev_fired = self._posture_prev_fired[idx]
            prev_ammo = self._posture_prev_ammo[idx]
            prev_en_hp = self._posture_prev_en_hp[idx]
            prev_en_supp = self._posture_prev_en_supp[idx]
            prev_en_alive = self._posture_prev_en_alive[idx]
            last_t = self._posture_last_time[idx]

        false_nt = _get_false_mask(n_envs, team_size)
        dim = self_obs.shape[-1]
        cur_time = self_obs[..., OBS_TIME]
        reset_ep = (cur_time < (last_t - _F1E_6)) | (last_t < _F0) | (~alive)
        time_adv = (~reset_ep) & (cur_time > (last_t + _F1E_6))

        if reset_ep.any():
            still = np.where(reset_ep, np.uint16(0), still)
            pfb = np.where(reset_ep, _U8_0, pfb)
            banned = np.where(reset_ep, False, banned)
            open_spot = np.where(reset_ep, True, open_spot)
            prev_req = np.where(reset_ep, _PACT_KEEP, prev_req)
            prev_fired = np.where(reset_ep, False, prev_fired)
            prev_ammo = np.where(reset_ep, _F1, prev_ammo)
            prev_en_hp = np.where(reset_ep, _FM1, prev_en_hp)
            prev_en_supp = np.where(reset_ep, _FM1, prev_en_supp)
            prev_en_alive = np.where(reset_ep, _FM1, prev_en_alive)

        is_still = (move_dirs & np.uint8(0x7F)) == _U8_0
        moving = ~is_still

        # Track uncontaminated open-spot cover check while standing so own CROUCH/PRONE does not poison so[36].
        so_cover = (self_obs[..., OBS_CROUCH] >= _F025) if dim > OBS_CROUCH else false_nt
        standing_obs = reset_ep | (prev_req <= _PACT_STAND)
        open_spot = np.where(standing_obs, ~so_cover, np.where(moving, False, open_spot))

        # Advance stationary hold counter (idempotent on repeated same-tick calls).
        still_next = np.minimum(still.astype(np.int32) + 1, 65535).astype(np.uint16)
        still = np.where(moving, np.uint16(0), np.where(time_adv, still_next, still))

        # Clear prone-blocked-fire ban once the agent relocates or dies.
        if banned.any() and moving.any():
            banned = banned & (~moving)

        # 6-tick prone-blocked-fire release: firing prone without HP/suppression/elim feedback releases to CROUCH.
        was_prone = prev_req == _PACT_PRONE
        cur_ammo = self_obs[..., OBS_AMMO] if dim > OBS_AMMO else np.ones((n_envs, team_size), dtype=np.float32)
        cur_en_alive = self_obs[..., OBS_ENEMY_ALIVE]
        cur_en_hp = (
            enemy_vis.attr11
            if (enemy_vis.found.any() and enemy_vis.attr11 is not None)
            else np.full((n_envs, team_size), _FM1, dtype=np.float32)
        )
        cur_en_supp = (
            enemy_vis.attr15
            if (enemy_vis.found.any() and enemy_vis.attr15 is not None)
            else np.full((n_envs, team_size), _FM1, dtype=np.float32)
        )

        if (was_prone.any() or pfb.any()) and time_adv.any():
            fire_cd_pos = self_obs[..., OBS_FIRE_CD] > _F1E_3
            ammo_dropped = (cur_ammo < (prev_ammo - _F1E_4)) if dim > OBS_AMMO else fire_cd_pos
            shot_happened = was_prone & prev_fired & (ammo_dropped | fire_cd_pos)
            en_alive_dropped = (prev_en_alive >= _F0) & (cur_en_alive < (prev_en_alive - _F1E_4))
            en_hp_dropped = (
                enemy_vis.found & (prev_en_hp >= _F0) & (cur_en_hp >= _F0) & (cur_en_hp < (prev_en_hp - _F1E_4))
            )
            en_supp_rose = (
                enemy_vis.found & (prev_en_supp >= _F0) & (cur_en_supp > (prev_en_supp + _F002))
            )
            got_feedback = en_alive_dropped | en_hp_dropped | en_supp_rose
            has_target = enemy_vis.found | enemy_mem.found
            track_block = time_adv & was_prone & is_still & has_target & (~got_feedback) & (shot_happened | (pfb > _U8_0))
            pfb_inc = np.minimum(pfb.astype(np.uint16) + np.uint16(1), np.uint16(255)).astype(np.uint8)
            pfb = np.where(track_block, pfb_inc, np.where(time_adv, _U8_0, pfb))
            hit_limit = pfb >= _PRONE_FIRE_BLOCKED_TICKS
            if hit_limit.any():
                banned = banned | hit_limit
                pfb = np.where(hit_limit, _U8_0, pfb)
        elif moving.any():
            pfb = np.where(moving, _U8_0, pfb)

        # Honest-view state extraction
        evade_active = (self_obs[..., OBS_EVADE_TICKS] > _F0) if dim > OBS_EVADE_TICKS else false_nt
        keep_mask = (~alive) | (stance_acts == ACT_EVADE) | evade_active

        is_pistol = (self_obs[..., OBS_IS_PISTOL] > _F05) if dim > OBS_IS_PISTOL else false_nt
        is_knife = (self_obs[..., OBS_IS_KNIFE] > _F05) if dim > OBS_IS_KNIFE else false_nt
        active_shotgun = has_shotgun & (~is_pistol) & (~is_knife)
        shield_hp_pos = (self_obs[..., OBS_SHIELD_HP] > _F0) if dim > OBS_SHIELD_HP else false_nt
        shielded = is_breacher & active_shotgun & shield_hp_pos

        vaulting = (self_obs[..., OBS_VAULT] > _F05) if dim > OBS_VAULT else false_nt
        knife_or_melee = is_knife | (stance_acts == ACT_MELEE)
        cqb_close = enemy_vis.found & (enemy_vis.dist <= _F3_5)
        on_site = np.abs(self_obs[..., OBS_IN_SITE]) > _F05
        any_armed = (self_obs[..., OBS_ARMED_A] > _F05) | (self_obs[..., OBS_ARMED_B] > _F05)
        red_retake_transit = any_armed & (~on_site) if team == 1 else false_nt

        scout_he_prone = (
            (archetype in ("tactical", "adaptive"))
            and (not self.dynamic_movement)
            and bool(he_dodge.any())
        )
        if scout_he_prone:
            scout_he_mask = (
                is_scout
                & he_dodge
                & (~on_site)
                & (~red_retake_transit)
                & (~active_shotgun)
                & (~knife_or_melee)
                & (~vaulting)
                & (~shielded)
            )
        else:
            scout_he_mask = false_nt

        sprinting = (stance_acts == ACT_SPRINT) & (~scout_he_mask)
        hard_stand = shielded | sprinting | vaulting | knife_or_melee | cqb_close | red_retake_transit
        if rotate_mask is not None:
            hard_stand = hard_stand | rotate_mask

        # Bore-clear PRONE gate: open_spot (so[36] < 0.25 latched standing) + forward nav_obs sectors {0, 1, 7}
        defuse_prog = self_obs[..., OBS_DEFUSE_PROG]
        fuse_norm = self_obs[..., OBS_FUSE]
        no_fuse_urgency = (~any_armed) | (
            (defuse_prog <= _F1E_3) & (fuse_norm > _F015) if team == 0 else false_nt
        )
        if team == 0:
            no_fuse_urgency = no_fuse_urgency & (any_armed | (cur_time < np.float32(0.80)))
        nav_t = self._extract_team_nav_obs(obs, team, team_size)
        if nav_t is not None and nav_t.shape[-1] >= 16:
            nav_bore_clear = (
                (nav_t[..., 8] < np.float32(0.75))
                & (nav_t[..., 9] < np.float32(0.75))
                & (nav_t[..., 15] < np.float32(0.75))
            )
        else:
            nav_bore_clear = True

        prone_ok = (
            (~hard_stand)
            & (~on_site)
            & (~active_shotgun)
            & no_fuse_urgency
            & open_spot
            & nav_bore_clear
            & (~banned)
        )

        anc_m = at_anchor if at_anchor is not None else false_nt
        br_m = brace_hold if brace_hold is not None else false_nt
        chan_crouch = (on_site & is_still) | (channeling & on_site)

        if archetype == "rush":
            want_crouch = chan_crouch | (
                is_still & (has_carbine | has_dmr) & enemy_vis.found & (enemy_vis.dist >= _F10) & (~is_reloading)
            )
            want_prone = false_nt
        elif archetype == "hold":
            cover_peek = so_cover & (enemy_vis.found | (anc_m & is_still))
            dmr_cs = has_dmr & enemy_vis.found & (enemy_vis.dist >= _F8) & is_still
            want_crouch = chan_crouch | br_m | anc_m | cover_peek | dmr_cs
            want_prone = (
                prone_ok
                & is_still
                & (still >= np.uint16(20))
                & anc_m
                & (has_carbine | has_dmr)
                & ((~enemy_vis.found) | (enemy_vis.dist >= _F14))
            )
        elif archetype == "tactical":
            b_crouch = is_breacher & (~shielded) & enemy_vis.found & (enemy_vis.dist > _F8) & (~is_reloading)
            sm_crouch = is_smoker & ((enemy_vis.found & (enemy_vis.dist >= _F8)) | br_m | anc_m)
            sc_crouch = is_scout & ((enemy_vis.found & (enemy_vis.dist >= _F8) & is_still) | br_m | anc_m)
            want_crouch = chan_crouch | b_crouch | sm_crouch | sc_crouch
            sc_lane = (
                anc_m | (enemy_vis.found & (enemy_vis.dist >= _F16)) | (site_dist >= _F12)
                if site_dist is not None
                else (anc_m | (enemy_vis.found & (enemy_vis.dist >= _F16)))
            )
            sc_overwatch = (
                is_scout
                & prone_ok
                & is_still
                & (still >= np.uint16(15))
                & ((~enemy_vis.found) | (enemy_vis.dist >= _F16))
                & sc_lane
            )
            want_prone = sc_overwatch | scout_he_mask
        else:
            # AdaptiveCounterBot & subclasses (including Held-Out EvalStackA/B):
            # fast-split/fake pushes use Rush posture; slow-probe/anchor/post-plant holds use Tactical/Hold posture.
            rush_crouch = chan_crouch | (
                is_still & (has_carbine | has_dmr) & enemy_vis.found & (enemy_vis.dist >= _F10) & (~is_reloading)
            )
            b_crouch = is_breacher & (~shielded) & enemy_vis.found & (enemy_vis.dist > _F8) & (~is_reloading)
            sm_crouch = is_smoker & ((enemy_vis.found & (enemy_vis.dist >= _F8)) | br_m | anc_m)
            sc_crouch = is_scout & ((enemy_vis.found & (enemy_vis.dist >= _F8) & is_still) | br_m | anc_m)
            tac_crouch = chan_crouch | b_crouch | sm_crouch | sc_crouch | anc_m
            hold_prone = (
                prone_ok
                & is_still
                & (still >= np.uint16(20))
                & anc_m
                & (has_carbine | has_dmr)
                & ((~enemy_vis.found) | (enemy_vis.dist >= _F14))
            )
            sc_lane = (
                anc_m | (enemy_vis.found & (enemy_vis.dist >= _F16)) | (site_dist >= _F12)
                if site_dist is not None
                else (anc_m | (enemy_vis.found & (enemy_vis.dist >= _F16)))
            )
            sc_overwatch = (
                is_scout
                & prone_ok
                & is_still
                & (still >= np.uint16(15))
                & ((~enemy_vis.found) | (enemy_vis.dist >= _F16))
                & sc_lane
            )
            tac_prone = hold_prone | sc_overwatch | scout_he_mask
            if fast_push_mask is not None:
                want_crouch = np.where(fast_push_mask, rush_crouch, tac_crouch)
                want_prone = np.where(fast_push_mask, False, tac_prone)
            else:
                want_crouch = tac_crouch
                want_prone = tac_prone

        postures = np.full((n_envs, team_size), _PACT_STAND, dtype=np.uint8)
        crouch_eff = want_crouch & (~hard_stand) & (~keep_mask)
        if crouch_eff.any():
            postures = np.where(crouch_eff, _PACT_CROUCH, postures)
        prone_eff = want_prone & (~hard_stand) & (~on_site) & (~keep_mask)
        if prone_eff.any():
            postures = np.where(prone_eff, _PACT_PRONE, postures)
        if keep_mask.any():
            postures = np.where(keep_mask, _PACT_KEEP, postures)

        # Commit tracked state (preserve prior req on KEEP ticks so open_spot / was_prone remain coherent)
        next_prev_req = np.where(keep_mask, np.where(alive, prev_req, _PACT_KEEP), postures)
        next_prev_fired = (stance_acts == ACT_FIRE) & alive
        next_last_t = np.where(alive, cur_time, _FM1)
        if idx is None:
            self._posture_still_ticks = still
            self._posture_prone_fire_blocked = pfb
            self._posture_prone_banned = banned
            self._posture_open_spot = open_spot
            self._posture_prev_req = next_prev_req
            self._posture_prev_fired = next_prev_fired
            self._posture_prev_ammo = cur_ammo.astype(np.float32, copy=True)
            self._posture_prev_en_hp = np.where(enemy_vis.found, cur_en_hp, _FM1).astype(np.float32, copy=False)
            self._posture_prev_en_supp = np.where(enemy_vis.found, cur_en_supp, _FM1).astype(np.float32, copy=False)
            self._posture_prev_en_alive = cur_en_alive.astype(np.float32, copy=True)
            self._posture_last_time = next_last_t
        else:
            self._posture_still_ticks[idx] = still
            self._posture_prone_fire_blocked[idx] = pfb
            self._posture_prone_banned[idx] = banned
            self._posture_open_spot[idx] = open_spot
            self._posture_prev_req[idx] = next_prev_req
            self._posture_prev_fired[idx] = next_prev_fired
            self._posture_prev_ammo[idx] = cur_ammo
            self._posture_prev_en_hp[idx] = np.where(enemy_vis.found, cur_en_hp, _FM1)
            self._posture_prev_en_supp[idx] = np.where(enemy_vis.found, cur_en_supp, _FM1)
            self._posture_prev_en_alive[idx] = cur_en_alive
            self._posture_last_time[idx] = next_last_t

        self.last_postures = postures
        return postures

    @staticmethod
    def _settle_blocked_offset_anchor(
        nav_dx: np.ndarray,
        nav_dy: np.ndarray,
        aim_cos: np.ndarray,
        aim_sin: np.ndarray,
        nav_obs: np.ndarray | None,
        site_dist: np.ndarray,
        anchor_mode_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """When a defender/post-plant nominal anchor falls inside cover/wall or on an ally,
        settle cleanly in cover nearby instead of grinding/oscillating against the obstacle."""
        n, t = nav_dx.shape
        if nav_obs is None or nav_obs.shape[-1] < 8 or not anchor_mode_mask.any():
            return nav_dx, nav_dy, _get_false_mask(n, t)
        nav_n2 = nav_dx * nav_dx + nav_dy * nav_dy
        near = anchor_mode_mask & (site_dist <= np.float32(6.5)) & (nav_n2 > _F1E_8) & (nav_n2 <= np.float32(10.24))
        if not near.any():
            return nav_dx, nav_dy, _get_false_mask(n, t)
        inv_m = _F1 / np.sqrt(np.maximum(nav_n2, _F1E_8))
        ux = nav_dx * inv_m
        uy = nav_dy * inv_m
        u_fwd = ux * aim_cos + uy * aim_sin
        u_right = -ux * aim_sin + uy * aim_cos
        dots = u_fwd[..., None] * _EGO_COS_F32 + u_right[..., None] * _EGO_SIN_F32
        k_best = np.argmax(dots, axis=-1)
        clr_k = np.take_along_axis(nav_obs[..., :8], k_best[..., None], axis=-1)[..., 0]
        if nav_obs.shape[-1] >= 16:
            flag_k = np.take_along_axis(nav_obs[..., 8:16], k_best[..., None], axis=-1)[..., 0]
            is_door = (flag_k > _F025) & (flag_k < _F065)
            clr_k = np.where(is_door, _F1, clr_k)
        settled = near & (clr_k < np.float32(0.08))
        if not settled.any():
            return nav_dx, nav_dy, settled
        return np.where(settled, _F0, nav_dx), np.where(settled, _F0, nav_dy), settled

    @staticmethod
    def _blend_nav_obs_geodesic(
        nav_dx: np.ndarray,
        nav_dy: np.ndarray,
        nav_obs: np.ndarray | None,
        go_b: np.ndarray,
        site_dist: np.ndarray,
        eligible_mask: np.ndarray,
        stalled_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend site navigation with exact C99 geodesic BFS gradients when ``use_nav_obs_avoid=True``."""
        if nav_obs is None or nav_obs.shape[-1] < 26:
            return nav_dx, nav_dy
        geo_x = np.where(go_b, nav_obs[..., 22], nav_obs[..., 17])
        geo_y = np.where(go_b, nav_obs[..., 23], nav_obs[..., 18])
        geo_n2 = geo_x * geo_x + geo_y * geo_y
        nav_n2 = nav_dx * nav_dx + nav_dy * nav_dy
        elig = (
            eligible_mask
            & (nav_n2 > _F1E_8)
            & (geo_n2 > np.float32(0.04))
            & (site_dist > np.float32(2.0))
        )
        if not elig.any():
            return nav_dx, nav_dy
        inv_geo = _F1 / np.sqrt(np.maximum(geo_n2, _F1E_8))
        gx = geo_x * inv_geo
        gy = geo_y * inv_geo
        nav_mag = np.sqrt(np.maximum(nav_n2, _F1E_8))
        ux = nav_dx / nav_mag
        uy = nav_dy / nav_mag
        # Never let site-center BFS hijack close-range offset-anchor positioning (e.g. defenders
        # stepping outward onto 3.8m crossfire arcs around the site).
        align_goal_geo = ux * gx + uy * gy
        near_anchor_override = (site_dist <= np.float32(6.5)) & (align_goal_geo < np.float32(0.25))
        elig = elig & (~near_anchor_override)
        if not elig.any():
            return nav_dx, nav_dy
        w_geo = np.float32(0.82)
        w_eu = np.float32(0.18)
        bx = gx * w_geo + ux * w_eu
        by = gy * w_geo + uy * w_eu
        if stalled_mask is not None and stalled_mask.any():
            pure = elig & stalled_mask
            bx = np.where(pure, gx, bx)
            by = np.where(pure, gy, by)
        b_mag = np.sqrt(np.maximum(bx * bx + by * by, _F1E_8))
        scale = np.maximum(nav_mag, _F1) / b_mag
        out_dx = np.where(elig, bx * scale, nav_dx)
        out_dy = np.where(elig, by * scale, nav_dy)
        return out_dx, out_dy

    def _apply_nav_obs_stall_escape(
        self,
        self_obs: np.ndarray,
        steer_x: np.ndarray,
        steer_y: np.ndarray,
        aim_cos: np.ndarray,
        aim_sin: np.ndarray,
        nav_obs: np.ndarray | None,
        goal_dx: np.ndarray,
        goal_dy: np.ndarray,
        stall_ticks: np.ndarray | None,
        active_mask: np.ndarray,
        flank_sign: np.ndarray,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Committed 20-tick escape along the clearest open 8-dir vector when a bot stalls or oscillates."""
        if nav_obs is None or nav_obs.shape[-1] < 8 or stall_ticks is None:
            return steer_x, steer_y
        n, t = steer_x.shape
        if n == 0:
            return steer_x, steer_y
        cur_time = self_obs[..., OBS_TIME]
        x = self_obs[..., OBS_X] * _MAP_W_F
        y = self_obs[..., OBS_Y] * _MAP_H_F

        if env_indices is None:
            if self._escape_ticks is None or self._escape_ticks.shape != (n, t):
                self._escape_ticks = np.zeros((n, t), dtype=np.uint8)
                self._escape_vec = np.zeros((n, t, 2), dtype=np.float32)
                self._escape_origin = np.zeros((n, t, 2), dtype=np.float32)
                self._escape_last_time = cur_time.copy()
                self._osc_ref_xy = np.stack([x, y], axis=-1).copy()
                self._osc_ticks = np.zeros((n, t), dtype=np.uint8)
            esc_t = self._escape_ticks
            esc_v = self._escape_vec
            esc_o = self._escape_origin
            esc_lt = self._escape_last_time
            osc_ref = self._osc_ref_xy
            osc_t = self._osc_ticks
        else:
            need_n = max(int(env_indices.max()) + 1, self._n_envs, n)
            if (
                self._escape_ticks is None
                or self._escape_ticks.shape[0] < need_n
                or self._escape_ticks.shape[1] != t
            ):
                self._escape_ticks = np.zeros((need_n, t), dtype=np.uint8)
                self._escape_vec = np.zeros((need_n, t, 2), dtype=np.float32)
                self._escape_origin = np.zeros((need_n, t, 2), dtype=np.float32)
                self._escape_last_time = np.full((need_n, t), -1.0, dtype=np.float32)
                self._osc_ref_xy = np.zeros((need_n, t, 2), dtype=np.float32)
                self._osc_ticks = np.zeros((need_n, t), dtype=np.uint8)
            esc_t = self._escape_ticks[env_indices]
            esc_v = self._escape_vec[env_indices]
            esc_o = self._escape_origin[env_indices]
            esc_lt = self._escape_last_time[env_indices]
            osc_ref = self._osc_ref_xy[env_indices]
            osc_t = self._osc_ticks[env_indices]

        reset_ep = (cur_time < (esc_lt - _F1E_6)) | (esc_lt < _F0)
        time_adv = cur_time > (esc_lt + _F1E_6)
        disp2 = (x - esc_o[..., 0]) ** 2 + (y - esc_o[..., 1]) ** 2
        cleared = (esc_t > _U8_0) & (disp2 >= np.float32(4.0))  # 2.0m net escape
        cancel = reset_ep | (~active_mask) | cleared
        esc_t = np.where(cancel, _U8_0, esc_t)
        esc_t = np.where((esc_t > _U8_0) & time_adv, esc_t - _U8_1, esc_t)

        # Rolling 12-tick net-displacement check catches gap-bounce oscillation (e.g., impassable
        # 1-tile gaps where single-tick speed > 0 so stall_ticks stays 0).
        want_mv = active_mask & ((goal_dx * goal_dx + goal_dy * goal_dy) > _F_WANT_MOVE2) & (esc_t == _U8_0)
        osc_disp2 = (x - osc_ref[..., 0]) ** 2 + (y - osc_ref[..., 1]) ** 2
        osc_progressed = osc_disp2 >= np.float32(0.81)  # >= 0.9m net progress
        osc_reset = reset_ep | (~want_mv) | osc_progressed
        osc_t = np.where(
            osc_reset,
            _U8_0,
            np.where(time_adv, np.minimum(osc_t + _U8_1, np.uint8(25)), osc_t),
        )
        cur_xy = np.stack([x, y], axis=-1)
        osc_ref = np.where(osc_reset[..., None] | (osc_t == _U8_0)[..., None], cur_xy, osc_ref)
        osc_trapped = want_mv & (osc_t >= np.uint8(12))

        # A bot boxed in on most sides (issue #234 pockets) escapes after 3 stalled ticks, not 6.
        boxed = (nav_obs[..., :8] < np.float32(0.05)).sum(axis=-1) >= _ESC_BOXED_SECTORS
        stall_bar = np.where(boxed, np.uint8(3), np.uint8(6))
        trigger = active_mask & (esc_t == _U8_0) & ((stall_ticks >= stall_bar) | osc_trapped)
        if trigger.any():
            nav_clr = nav_obs[..., :8]
            if nav_obs.shape[-1] >= 16:
                nf = nav_obs[..., 8:16]
                is_door = (nf > _F025) & (nf < _F065)
                if is_door.any():
                    nav_clr = np.where(is_door, _F1, nav_clr)
            gn2 = goal_dx * goal_dx + goal_dy * goal_dy
            inv_g = _F1 / np.sqrt(np.maximum(gn2, _F1E_8))
            gx = np.where(gn2 > _F1E_8, goal_dx * inv_g, aim_cos)
            gy = np.where(gn2 > _F1E_8, goal_dy * inv_g, aim_sin)
            g_fwd = gx * aim_cos + gy * aim_sin
            g_right = -gx * aim_sin + gy * aim_cos
            align_k = g_fwd[..., None] * _EGO_COS_F32 + g_right[..., None] * _EGO_SIN_F32
            side_k = -g_right[..., None] * _EGO_COS_F32 + g_fwd[..., None] * _EGO_SIN_F32
            # In an enclosed pocket every sector can sit under the 0.16 "blocked" bar (issue #234:
            # 0.11 was the only opening). A fixed bar then penalises all sectors equally and goal
            # alignment alone picks the escape, steering straight back into the obstacle, so the
            # bar drops to 75% of the widest opening when that opening is itself narrow.
            max_clr = np.max(nav_clr, axis=-1, keepdims=True)
            pocket = boxed[..., None] & (max_clr >= np.float32(0.05))
            blocked_bar = np.where(pocket, np.minimum(np.float32(0.16), max_clr * _ESC_REL_BAR), np.float32(0.16))
            blocked_pen = np.where(nav_clr < blocked_bar, np.float32(-2.0), _F0)
            score_k = nav_clr + np.float32(0.45) * align_k + np.float32(0.15) * flank_sign[..., None] * side_k + blocked_pen
            best_k = np.argmax(score_k, axis=-1)
            ec = _EGO_COS_F32[best_k]
            es = _EGO_SIN_F32[best_k]
            wx = aim_cos * ec - aim_sin * es
            wy = aim_sin * ec + aim_cos * es
            esc_v = np.where(trigger[..., None], np.stack([wx, wy], axis=-1), esc_v)
            esc_o = np.where(trigger[..., None], cur_xy, esc_o)
            esc_t = np.where(trigger, np.uint8(20), esc_t)
            osc_t = np.where(trigger, _U8_0, osc_t)
            osc_ref = np.where(trigger[..., None], cur_xy, osc_ref)

        if env_indices is None:
            self._escape_ticks = esc_t
            self._escape_vec = esc_v
            self._escape_origin = esc_o
            self._escape_last_time = cur_time.copy()
            self._osc_ref_xy = osc_ref
            self._osc_ticks = osc_t
        else:
            self._escape_ticks[env_indices] = esc_t
            self._escape_vec[env_indices] = esc_v
            self._escape_origin[env_indices] = esc_o
            self._escape_last_time[env_indices] = cur_time
            self._osc_ref_xy[env_indices] = osc_ref
            self._osc_ticks[env_indices] = osc_t

        in_esc = esc_t > _U8_0
        if in_esc.any():
            steer_x = np.where(in_esc, esc_v[..., 0], steer_x)
            steer_y = np.where(in_esc, esc_v[..., 1], steer_y)
        return steer_x, steer_y

    @staticmethod
    def _nav_obs_breach_or_vault_mask(
        nav_obs: np.ndarray | None,
        steer_x: np.ndarray,
        steer_y: np.ndarray,
        aim_cos: np.ndarray,
        aim_sin: np.ndarray,
        stamina: np.ndarray,
        stall_ticks: np.ndarray | None,
        can_fire: np.ndarray,
    ) -> np.ndarray | None:
        """Sprint-trigger door kick-breach & stalled LOW_COVER auto-vault when ``use_nav_obs_avoid=True``."""
        if nav_obs is None or nav_obs.shape[-1] < 16:
            return None
        s2 = steer_x * steer_x + steer_y * steer_y
        has_s = s2 > _F1E_8
        if not has_s.any():
            return None
        inv_s = _F1 / np.sqrt(np.maximum(s2, _F1E_8))
        sx = steer_x * inv_s
        sy = steer_y * inv_s
        s_fwd = sx * aim_cos + sy * aim_sin
        s_right = -sx * aim_sin + sy * aim_cos
        fwd_ok = has_s & (s_fwd >= _F05) & (~can_fire)
        if not fwd_ok.any():
            return None
        dots = s_fwd[..., None] * _EGO_COS_F32 + s_right[..., None] * _EGO_SIN_F32
        k_best = np.argmax(dots, axis=-1)
        clr_k = np.take_along_axis(nav_obs[..., :8], k_best[..., None], axis=-1)[..., 0]
        flag_k = np.take_along_axis(nav_obs[..., 8:16], k_best[..., None], axis=-1)[..., 0]
        kick_door = (flag_k > _F025) & (flag_k < _F065) & (clr_k < np.float32(0.24)) & (stamina > np.float32(0.06))
        if stall_ticks is not None:
            vault_lc = (flag_k > np.float32(0.75)) & (clr_k < np.float32(0.20)) & (stall_ticks >= np.uint8(3)) & (stamina >= np.float32(0.25))
            mask = fwd_ok & (kick_door | vault_lc)
        else:
            mask = fwd_ok & kick_door
        return mask if mask.any() else None

    def _apply_nav_obs_breach_or_vault(
        self,
        nav_obs: np.ndarray,
        steer_x: np.ndarray,
        steer_y: np.ndarray,
        goal_dx: np.ndarray,
        goal_dy: np.ndarray,
        aim_cos: np.ndarray,
        aim_sin: np.ndarray,
        stamina: np.ndarray,
        stall_ticks: np.ndarray | None,
        can_fire: np.ndarray,
        move_dirs: np.ndarray,
        want_sprint: np.ndarray,
        bv_elig: np.ndarray | bool,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Opt-in nav_obs sprint overrides: door kick-breach and LOW_COVER vaults.

        Returns updated ``(move_dirs, want_sprint)``: the steer-sector breach/vault mask only adds a
        sprint, while the cardinal vault plan also snaps ``move_dir`` to the vault axis.
        """
        moving = move_dirs > _U8_0
        nav_bv = self._nav_obs_breach_or_vault_mask(
            nav_obs, steer_x, steer_y, aim_cos, aim_sin, stamina, stall_ticks, can_fire
        )
        if nav_bv is not None:
            want_sprint = want_sprint | (moving & bv_elig & nav_bv)
        # A bot pinned against LOW_COVER often jitters a few cm per tick, which keeps stall_ticks at 0;
        # the escape's no-net-progress counter still sees it, so it also marks the bot as pinned.
        pinned = (stall_ticks >= np.uint8(3)) if stall_ticks is not None else np.zeros(move_dirs.shape, dtype=bool)
        osc = self._osc_ticks
        if osc is not None:
            osc_cur = osc if env_indices is None else osc[env_indices]
            if osc_cur.shape == pinned.shape:
                pinned = pinned | (osc_cur >= _OSC_PINNED_TICKS)
        # Not every flagged sector is vaultable (the landing tile may be blocked, or the cover sits
        # off-axis), so a committed stall escape keeps the move and the plan only retries after it.
        esc = self._escape_ticks
        if esc is not None:
            esc_cur = esc if env_indices is None else esc[env_indices]
            if esc_cur.shape == pinned.shape:
                pinned = pinned & (esc_cur == _U8_0)
        # A feasible vault starts on the first sprint tick. A failed attempt (cover off-axis, landing
        # blocked) still nudges the bot, which resets stall_ticks and would starve the stall escape if
        # retried every few ticks, so each attempt starts a cooldown.
        n_full = self._n_envs if env_indices is not None else move_dirs.shape[0]
        n_full = max(n_full, int(env_indices.max()) + 1 if env_indices is not None and env_indices.size else 0)
        if self._vault_cd is None or self._vault_cd.shape != (n_full, move_dirs.shape[1]):
            self._vault_cd = np.zeros((n_full, move_dirs.shape[1]), dtype=np.uint8)
        cd = self._vault_cd if env_indices is None else self._vault_cd[env_indices]
        cd = np.where(cd > _U8_0, cd - _U8_1, cd)
        plan = self._nav_obs_cardinal_vault_plan(
            nav_obs, aim_cos, aim_sin, goal_dx, goal_dy, stamina, pinned & (cd == _U8_0), can_fire
        )
        if plan is not None:
            p_mask = plan[0] & moving & bv_elig
            if p_mask.any():
                move_dirs = np.where(p_mask, plan[1], move_dirs)
                want_sprint = want_sprint | p_mask
                cd = np.where(p_mask, _VAULT_RETRY_TICKS, cd)
        if env_indices is None:
            self._vault_cd = cd
        else:
            self._vault_cd[env_indices] = cd
        return move_dirs, want_sprint

    @staticmethod
    def _nav_obs_cardinal_vault_plan(
        nav_obs: np.ndarray | None,
        aim_cos: np.ndarray,
        aim_sin: np.ndarray,
        goal_dx: np.ndarray,
        goal_dy: np.ndarray,
        stamina: np.ndarray,
        pinned: np.ndarray,
        can_fire: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Pick a cardinal LOW_COVER vault for a pinned bot whose steer sector is not the low cover.

        The sim only vaults on a cardinal (E/N/W/S) move while sprinting within 60 deg of the aim,
        over LOW_COVER adjacent on that axis. A bot wedged in a pocket often steers into a plain
        wall or a diagonal while LOW_COVER sits on another side (issue #234), so the steer-sector
        gate in ``_nav_obs_breach_or_vault_mask`` never fires. This plan looks at the four
        cardinals instead: one qualifies when its nav_obs sector and both 45 deg neighbours are
        flagged LOW_COVER with clearance under 0.20, it lies within 60 deg of the aim, and it does
        not point away from the goal (``_VAULT_MIN_PROG``); the best goal-aligned one wins. Only
        ``pinned`` bots with vault stamina (>= 0.25) that cannot fire are considered. Returns ``(mask, move_dir)`` with the world-frame cardinal ``move_dir`` (1=E, 3=N, 5=W,
        7=S) to sprint along, or ``None`` when no bot qualifies.
        """
        if nav_obs is None or nav_obs.shape[-1] < 16:
            return None
        elig = pinned & (stamina >= _F025) & (~can_fire)
        if not elig.any():
            return None
        lc_low = (nav_obs[..., 8:16] > np.float32(0.75)) & (nav_obs[..., :8] < np.float32(0.20))
        lc_low = lc_low & elig[..., None]
        if not lc_low.any():
            return None
        gn2 = goal_dx * goal_dx + goal_dy * goal_dy
        inv_g = _F1 / np.sqrt(np.maximum(gn2, _F1E_8))
        has_g = gn2 > _F1E_8
        gx = np.where(has_g, goal_dx * inv_g, _F0)
        gy = np.where(has_g, goal_dy * inv_g, _F0)
        best_score = np.full(aim_cos.shape, -np.inf, dtype=np.float32)
        best_md = np.zeros(aim_cos.shape, dtype=np.uint8)
        for cx, cy, md in _CARDINAL_VAULT_DIRS:
            c_fwd = cx * aim_cos + cy * aim_sin
            c_right = -cx * aim_sin + cy * aim_cos
            k = np.argmax(c_fwd[..., None] * _EGO_COS_F32 + c_right[..., None] * _EGO_SIN_F32, axis=-1)
            # Cover on the vault axis also blocks both 45 deg neighbour sectors; a corner off to one side
            # (which the sim's axis-aligned vault check misses) blocks only one of them.
            k3 = np.stack(((k + 7) & 7, k, (k + 1) & 7), axis=-1)
            lc_k = np.take_along_axis(lc_low, k3, axis=-1).all(axis=-1)
            prog = cx * gx + cy * gy
            ok = lc_k & (c_fwd >= _F05) & (prog >= _VAULT_MIN_PROG)
            score = np.where(ok, prog + _F05 * c_fwd, -np.inf).astype(np.float32)
            better = score > best_score
            best_score = np.where(better, score, best_score)
            best_md = np.where(better, md, best_md)
        mask = best_md > _U8_0
        return (mask, best_md) if mask.any() else None

    def _apply_team_comms_listen_and_talk(
        self,
        *,
        obs: BatchObs,
        self_obs: np.ndarray,
        team: int,
        team_size: int,
        alive: np.ndarray,
        move_dirs: np.ndarray,
        aim_deltas: np.ndarray,
        stance_acts: np.ndarray,
        enemy_vis: _NearestToken,
        he_dodge: np.ndarray,
        channeling: np.ndarray,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Team Communication RFC v7 Slice K7: scripted bots talk & listen honestly when bit 26 is ON.

        Zero-change fast-path when ``TS_RULE_TEAM_COMMS`` is OFF (``self_obs[..., 66] <= 0.5``).
        Populates ``self.last_callouts`` of shape ``[N, team_size]`` uint8.
        """
        n = int(self_obs.shape[0])
        if n == 0 or int(self_obs.shape[-1]) <= 66:
            self.last_callouts = np.zeros((n, team_size), dtype=np.uint8)
            return move_dirs, aim_deltas, stance_acts
        comms_on = (self_obs[..., 66] > _F05) & alive
        if not comms_on.any():
            self.last_callouts = np.zeros((n, team_size), dtype=np.uint8)
            return move_dirs, aim_deltas, stance_acts

        lo = 0 if team == 0 else team_size
        hi = lo + team_size
        buf_n = (
            max(self._n_envs, int(env_indices.max()) + 1)
            if (env_indices is not None and env_indices.size > 0)
            else max(self._n_envs, n)
        )
        if (
            self._comms_prev_vis is None
            or self._comms_sent_bomb is None
            or self._comms_sent_not_here is None
            or self._comms_prev_vis.shape != (buf_n, team_size)
        ):
            self._comms_prev_vis = np.zeros((buf_n, team_size), dtype=bool)
            self._comms_sent_bomb = np.zeros((buf_n, team_size), dtype=bool)
            self._comms_sent_not_here = np.zeros((buf_n, team_size), dtype=bool)
            self._comms_cd = np.zeros((buf_n, team_size), dtype=np.int16)
            self._comms_caller_cd = np.zeros((buf_n, team_size), dtype=np.int16)
            self._comms_last_time = np.full((buf_n, team_size), _FM1, dtype=np.float32)

        assert (
            self._comms_cd is not None
            and self._comms_caller_cd is not None
            and self._comms_last_time is not None
            and self._comms_sent_bomb is not None
            and self._comms_sent_not_here is not None
        )
        rows = env_indices if env_indices is not None else np.arange(n, dtype=np.int64)
        cur_time = self_obs[..., OBS_TIME]
        prev_time = self._comms_last_time[rows]
        ep_rst = (prev_time < _F0) | (cur_time + np.float32(1e-4) < prev_time)
        prev_vis = np.where(ep_rst, False, self._comms_prev_vis[rows])
        cd = np.where(ep_rst, np.int16(0), np.maximum(self._comms_cd[rows] - np.int16(1), np.int16(0)))
        caller_cd = np.where(
            ep_rst, np.int16(20), np.maximum(self._comms_caller_cd[rows] - np.int16(1), np.int16(0))
        )

        # ---- 1. LISTEN: obey received voice callouts (TOK_PING slot 5 with 0.25 < f11 < 0.75) ----
        m_new = move_dirs.copy()
        a_new = aim_deltas.copy()
        s_new = stance_acts.copy()
        toks = obs.tokens if int(obs.tokens.shape[1]) == team_size else obs.tokens[:, lo:hi]
        tmask = (obs.token_mask if int(obs.token_mask.shape[1]) == team_size else obs.token_mask[:, lo:hi]) > 0
        is_call = (
            tmask
            & (toks[..., TOK_PING] > _F05)
            & (toks[..., TOK_ATTR_11] > np.float32(0.25))
            & (toks[..., TOK_ATTR_11] < np.float32(0.75))
        )
        if is_call.any():
            aim_cos = self_obs[..., OBS_AIM_COS]
            aim_sin = self_obs[..., OBS_AIM_SIN]
            util_charges = self_obs[..., OBS_SMOKES]
            util_cd = self_obs[..., OBS_SMOKE_CD]
            free_to_obey = comms_on & (~enemy_vis.found) & (~he_dodge) & (~channeling)
            nz_e, nz_a = np.nonzero(comms_on & is_call.any(axis=-1))
            for ei, ai in zip(nz_e, nz_a):
                e_i = int(ei)
                a_i = int(ai)
                ks = np.flatnonzero(is_call[e_i, a_i])
                if ks.size == 0:
                    continue
                def_moving = (team == 1) and (int(move_dirs[e_i, a_i]) > 0)
                best_k = -1
                best_prio = 99
                best_kind = 0
                best_for_me = False
                for k_i in ks:
                    tk = toks[e_i, a_i, int(k_i)]
                    kd = int(round(float(tk[12]) * 19.0))
                    fm = float(tk[18]) > 0.5
                    # Preserve active defender routes/retakes: standing HOLD/ROTATE
                    # and moving/stale CONTACT overrides break formation and FOV.
                    if def_moving and kd in (CALLOUT_HOLD, CALLOUT_ROTATE):
                        continue
                    if (
                        team == 1
                        and kd == CALLOUT_CONTACT
                        and (def_moving or (int(tk.shape[0]) > 22 and float(tk[22]) > 0.5))
                    ):
                        continue
                    if fm and kd in (CALLOUT_NEED_SMOKE, CALLOUT_NEED_FLASH, CALLOUT_COVER_ME):
                        pr = 0
                    elif kd in (CALLOUT_FALL_BACK, CALLOUT_GO, CALLOUT_HOLD, CALLOUT_ROTATE):
                        pr = 1
                    elif kd == CALLOUT_COVER_ME:
                        pr = 2
                    elif kd == CALLOUT_CONTACT:
                        pr = 3
                    else:
                        continue
                    if pr < best_prio:
                        best_prio = pr
                        best_k = int(k_i)
                        best_kind = kd
                        best_for_me = fm
                if best_k < 0:
                    continue
                tk = toks[e_i, a_i, best_k]
                cdx = float(tk[6]) * 32.0
                cdy = float(tk[7]) * 32.0
                cdist = float(np.hypot(cdx, cdy))
                ca_i = float(aim_cos[e_i, a_i])
                sa_i = float(aim_sin[e_i, a_i])
                aim_ang = float(np.arctan2(sa_i, ca_i))
                tgt_ang = float(np.arctan2(cdy, cdx)) if cdist > 0.1 else aim_ang
                err = float(((tgt_ang - aim_ang + np.pi) % (2.0 * np.pi)) - np.pi)

                if best_for_me and best_kind in (CALLOUT_NEED_SMOKE, CALLOUT_NEED_FLASH):
                    if (
                        float(util_charges[e_i, a_i]) > 0.05
                        and float(util_cd[e_i, a_i]) <= 0.01
                        and not bool(he_dodge[e_i, a_i])
                    ):
                        a_new[e_i, a_i] = int(_select_aim_idx(np.float32(err), fine_aim=self.fine_aim))
                        if abs(err) < 0.40 and cdist <= 22.0:
                            s_new[e_i, a_i] = ACT_UTIL
                elif best_kind == CALLOUT_COVER_ME:
                    if not bool(enemy_vis.found[e_i, a_i]) and cdist > 0.5:
                        a_new[e_i, a_i] = int(_select_aim_idx(np.float32(err), fine_aim=self.fine_aim))
                        if bool(free_to_obey[e_i, a_i]) and cdist > 6.5:
                            md = int(_vector_to_move_dir(np.float32(cdx), np.float32(cdy)))
                            if md > 0:
                                m_new[e_i, a_i] = md
                elif best_kind == CALLOUT_FALL_BACK:
                    if not bool(he_dodge[e_i, a_i]) and not bool(channeling[e_i, a_i]):
                        ax_f = float(enemy_vis.dx[e_i, a_i]) if bool(enemy_vis.found[e_i, a_i]) else cdx
                        ay_f = float(enemy_vis.dy[e_i, a_i]) if bool(enemy_vis.found[e_i, a_i]) else cdy
                        if abs(ax_f) + abs(ay_f) > 0.2:
                            md = int(_vector_to_move_dir(np.float32(-ax_f), np.float32(-ay_f)))
                            if md > 0:
                                m_new[e_i, a_i] = md
                elif best_kind in (CALLOUT_GO, CALLOUT_ROTATE):
                    if bool(free_to_obey[e_i, a_i]) and cdist > 3.5:
                        md = int(_vector_to_move_dir(np.float32(cdx), np.float32(cdy)))
                        if md > 0:
                            m_new[e_i, a_i] = md
                elif best_kind == CALLOUT_HOLD:
                    if bool(free_to_obey[e_i, a_i]) and cdist < 10.0:
                        m_new[e_i, a_i] = 0
                        if int(s_new[e_i, a_i]) == ACT_SPRINT:
                            s_new[e_i, a_i] = ACT_WALK
                elif best_kind == CALLOUT_CONTACT:
                    can_look = (
                        bool(free_to_obey[e_i, a_i])
                        if team == 1
                        else not bool(enemy_vis.found[e_i, a_i])
                    )
                    if can_look and cdist > 1.0:
                        a_new[e_i, a_i] = int(_select_aim_idx(np.float32(err), fine_aim=self.fine_aim))

        # ---- 2. TALK: emit honest callouts paced inside 15-30 calls/min ----
        callouts = np.zeros((n, team_size), dtype=np.uint8)
        cm = (
            (obs.callout_mask if int(obs.callout_mask.shape[1]) == team_size else obs.callout_mask[:, lo:hi])
            if obs.callout_mask is not None
            else None
        )
        is_caller = self_obs[..., 65] > _F05
        hp = self_obs[..., OBS_HP]
        any_armed_known = (self_obs[..., OBS_ARMED_A] > _F05) | (self_obs[..., OBS_ARMED_B] > _F05)
        bomb_armed_anywhere = self_obs[..., 68] > _F05
        not_here_now = bomb_armed_anywhere & (~any_armed_known)
        net_busy = self_obs[..., 62] > _F05
        new_contact = enemy_vis.found & (~prev_vis)
        sent_bomb = np.where(ep_rst | (~any_armed_known), False, self._comms_sent_bomb[rows])
        sent_not_here = np.where(ep_rst | (~not_here_now), False, self._comms_sent_not_here[rows])

        def _can(kind: int) -> np.ndarray:
            if cm is None:
                return comms_on
            return comms_on & (cm[..., kind] > 0)

        def _pick(cond: np.ndarray, kind: int, set_cd: int = 50, *, urgent: bool = False) -> np.ndarray:
            # Always gate on cd == 0 so urgent callouts override busy-net traffic without spamming every tick.
            elig = cond & (callouts == 0) & (cd == 0) & _can(kind)
            if not urgent:
                elig = elig & (~net_busy)
            if elig.any():
                callouts[elig] = np.uint8(kind)
                cd[elig] = np.int16(set_cd)
            return elig

        if team == 1:
            sent_bomb |= _pick(any_armed_known & (~sent_bomb), CALLOUT_BOMB, set_cd=65, urgent=True)
            sent_not_here |= _pick(not_here_now & (~sent_not_here), CALLOUT_NOT_HERE, set_cd=65, urgent=True)
        _pick(
            (s_new == ACT_UTIL)
            & (self_obs[..., OBS_SMOKES] > np.float32(0.75))
            & (self_obs[..., OBS_SMOKE_CD] <= _F001),
            CALLOUT_UTIL_OUT,
            set_cd=45,
            urgent=True,
        )
        _pick(new_contact, CALLOUT_CONTACT, set_cd=65, urgent=False)
        _pick(comms_on, CALLOUT_ENEMY_DOWN, set_cd=55, urgent=False)
        _pick(hp < np.float32(0.40), CALLOUT_NEED_HEAL, set_cd=80, urgent=False)
        _pick(comms_on, CALLOUT_YES, set_cd=40, urgent=False)

        caller_ready = is_caller & (caller_cd == 0) & (callouts == 0) & (~net_busy)
        if caller_ready.any():
            if team == 1:
                elig_rot = caller_ready & any_armed_known & _can(CALLOUT_ROTATE)
                if elig_rot.any():
                    callouts[elig_rot] = np.uint8(CALLOUT_ROTATE)
                    caller_cd[elig_rot] = np.int16(150)
                    cd[elig_rot] = np.int16(55)
                elig_hold = caller_ready & (~any_armed_known) & (callouts == 0) & _can(CALLOUT_HOLD)
                if elig_hold.any():
                    callouts[elig_hold] = np.uint8(CALLOUT_HOLD)
                    caller_cd[elig_hold] = np.int16(180)
                    cd[elig_hold] = np.int16(55)
            else:
                elig_go = caller_ready & (~any_armed_known) & _can(CALLOUT_GO)
                if elig_go.any():
                    callouts[elig_go] = np.uint8(CALLOUT_GO)
                    caller_cd[elig_go] = np.int16(160)
                    cd[elig_go] = np.int16(55)
                elig_hold = caller_ready & any_armed_known & (callouts == 0) & _can(CALLOUT_HOLD)
                if elig_hold.any():
                    callouts[elig_hold] = np.uint8(CALLOUT_HOLD)
                    caller_cd[elig_hold] = np.int16(180)
                    cd[elig_hold] = np.int16(55)

        self._comms_prev_vis[rows] = enemy_vis.found & alive
        self._comms_sent_bomb[rows] = sent_bomb & alive
        self._comms_sent_not_here[rows] = sent_not_here & alive
        self._comms_cd[rows] = cd
        self._comms_caller_cd[rows] = caller_cd
        self._comms_last_time[rows] = cur_time
        self.last_callouts = np.where(comms_on, callouts, _U8_0)
        return self._sanitize_actions(m_new, a_new, s_new, alive)

    def act_batch(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute discrete ``(move_dirs, aim_deltas, stance_acts)`` of shape ``[N, team_size]``."""
        raise NotImplementedError

    def act_single(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
        env_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-environment helper for the 60 FPS live viewer.

        Accepts either batched ``BatchObs`` (extracting ``env_idx``) or unbatched
        2D/3D arrays (automatically adding a leading batch dimension of 1).
        Returns ``(move_dirs, aim_deltas, stance_acts)`` each of shape ``[team_size]``
        with dtype ``uint8``.
        """
        self_arr = np.asarray(obs.self_obs)
        if self_arr.ndim == 2:
            single_obs = BatchObs(
                self_obs=self_arr[None, ...],
                ray_obs=np.asarray(obs.ray_obs)[None, ...],
                tokens=np.asarray(obs.tokens)[None, ...],
                token_mask=np.asarray(obs.token_mask)[None, ...],
                rule_card=(
                    None
                    if obs.rule_card is None
                    else np.asarray(obs.rule_card)[None, ...]
                ),
                global_state=(
                    None
                    if obs.global_state is None
                    else np.asarray(obs.global_state)[None, ...]
                ),
                nav_obs=(
                    None
                    if obs.nav_obs is None
                    else np.asarray(obs.nav_obs)[None, ...]
                ),
                audio_obs=(
                    None
                    if obs.audio_obs is None
                    else np.asarray(obs.audio_obs)[None, ...]
                ),
                vis_obs=(
                    None
                    if obs.vis_obs is None
                    else np.asarray(obs.vis_obs)[None, ...]
                ),
                slam_obs=(
                    None
                    if obs.slam_obs is None
                    else np.asarray(obs.slam_obs)[None, ...]
                ),
                callout_mask=(
                    None
                    if obs.callout_mask is None
                    else np.asarray(obs.callout_mask)[None, ...]
                ),
                env_dims=(
                    None
                    if obs.env_dims is None
                    else np.asarray(obs.env_dims)[None, ...]
                ),
            )
        else:
            sl = slice(env_idx, env_idx + 1)
            if obs.rule_card is None:
                # Preserve the scripted-bot rule_card=None contract; slice_batch_obs subscripts rule_card directly.
                dummy_rc = np.empty((self_arr.shape[0], 0), dtype=np.float32)
                single_obs = replace(slice_batch_obs(replace(obs, rule_card=dummy_rc), sl), rule_card=None)
            else:
                single_obs = slice_batch_obs(obs, sl)
        m, a, s = self.act_batch(single_obs, team=team, team_size=team_size)
        return m[0], a[0], s[0]

    def act(
        self,
        obs: BatchObs,
        team: int = 0,
        team_size: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unified entry point compatible with both ``viewer/server.py`` and batched loops."""
        if np.asarray(obs.self_obs).ndim == 2:
            return self.act_single(obs, team=team, team_size=team_size)
        return self.act_batch(obs, team=team, team_size=team_size)

    def __call__(
        self,
        obs: BatchObs,
        team: int = 0,
        team_size: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.act(obs, team=team, team_size=team_size)

    def _sanitize_actions(
        self,
        move_dirs: np.ndarray,
        aim_deltas: np.ndarray,
        stance_acts: np.ndarray,
        alive: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero out actions for dead agents and guarantee strict uint8 contract ranges."""
        s_u8 = stance_acts.astype(np.uint8, copy=False)
        max_stance = np.uint8(7 if self.ammo_cqb else NUM_STANCE_ACTS)
        if s_u8.size > 0 and s_u8.max() >= max_stance:
            valid = s_u8 < max_stance
            if self.dynamic_movement:
                valid = valid | (s_u8 == ACT_EVADE)
            s_u8 = np.where(valid, s_u8, ACT_WALK)
        if alive.all():
            return (
                move_dirs.astype(np.uint8, copy=False),
                aim_deltas.astype(np.uint8, copy=False),
                s_u8,
            )
        m = np.where(alive, move_dirs, _U8_0)
        a = np.where(alive, aim_deltas, AIM_CENTER_IDX)
        s = np.where(alive, s_u8, ACT_WALK)
        return m, a, s


class RushBot(ScriptedSquadBot):
    """Aggressive Site Rusher: picks Site A/B per round, wall-avoids, sprints & fires."""

    name = "rush"

    def act_batch(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self_obs, ray_obs, tokens, token_mask = self._slice_team_obs(obs, team, team_size)
        n_envs = self_obs.shape[0]
        round_site_pref, env_flank_sign, idx = self._resolve_round_state(n_envs, env_indices)
        if n_envs == 0:
            self.last_postures = np.zeros((0, team_size), dtype=np.uint8)
            return (
                np.zeros((0, team_size), dtype=np.uint8),
                np.full((0, team_size), AIM_CENTER_IDX, dtype=np.uint8),
                np.zeros((0, team_size), dtype=np.uint8),
            )
        false_nt = _get_false_mask(n_envs, team_size)
        _, slot_sign, *_ = _get_team_static(team_size)

        vx_norm = self_obs[..., OBS_VX]
        vy_norm = self_obs[..., OBS_VY]
        aim_cos = self_obs[..., OBS_AIM_COS]
        aim_sin = self_obs[..., OBS_AIM_SIN]
        aim_rad = np.arctan2(aim_sin, aim_cos)
        hp = self_obs[..., OBS_HP]
        stamina = self_obs[..., OBS_STAMINA]
        alive = (self_obs[..., OBS_ALIVE] > _F05) | (hp > _F1E_4)
        fire_ready = self_obs[..., OBS_FIRE_CD] <= _F1E_3
        util_ready = (self_obs[..., OBS_SMOKE_CD] <= _F1E_3) & (
            self_obs[..., OBS_SMOKES] > _F01
        )
        is_breacher, is_smoker, is_scout = _extract_roles(self_obs, team_size)
        ammo_norm, _reload_norm, spread_norm, is_reloading, suppression = _extract_weapon_state(
            self_obs
        )
        blind_norm, med_ready, has_shotgun, has_carbine, has_dmr = _extract_cycle3_state(
            self_obs, is_breacher, is_smoker, is_scout
        )
        shield_hp_norm, _shield_up = _extract_shield_state(self_obs)
        all_enemies_dead = _all_enemies_dead_mask(self_obs)
        time_norm = self_obs[..., OBS_TIME]
        blinded_raw = blind_norm > BLIND_EVADE_THRESH

        site_a_dx = self_obs[..., OBS_SITE_A_DX] * _MAP_W_F
        site_a_dy = self_obs[..., OBS_SITE_A_DY] * _MAP_H_F
        site_b_dx = self_obs[..., OBS_SITE_B_DX] * _MAP_W_F
        site_b_dy = self_obs[..., OBS_SITE_B_DY] * _MAP_H_F
        armed_a = self_obs[..., OBS_ARMED_A] > _F05
        armed_b = self_obs[..., OBS_ARMED_B] > _F05
        any_armed = armed_a | armed_b
        has_armed = bool(any_armed.any())
        has_red_retake = (team == 1) and has_armed
        red_retake = any_armed if has_red_retake else false_nt

        c_aggr = self._coach_axes["aggression"]
        c_flank_b = self._coach_axes["flank_b"]
        c_flash = self._coach_axes["flash_safety"]
        c_cohesion = self._coach_axes["cohesion"]

        if c_flank_b >= 0.25:
            pref_b = np.ones((n_envs, 1), dtype=bool)
        elif c_flank_b <= -0.25:
            pref_b = np.zeros((n_envs, 1), dtype=bool)
        else:
            pref_b = round_site_pref[:, None] == 1
        if has_armed:
            go_b = np.where(armed_a, False, np.where(armed_b, True, pref_b))
        else:
            go_b = pref_b

        goal_dx = np.where(go_b, site_b_dx, site_a_dx)
        goal_dy = np.where(go_b, site_b_dy, site_a_dy)
        site_dist2 = goal_dx * goal_dx + goal_dy * goal_dy
        site_dist = np.sqrt(site_dist2)

        cqb_active = self.ammo_cqb and self_obs.shape[-1] >= 56
        tok_idx = _TokenIndex(tokens, token_mask)
        enemy_vis_raw = tok_idx.nearest(TOK_ENEMY_VIS, include_vis_attrs=True)
        if enemy_vis_raw.any_found:
            enemy_vis_supp = tok_idx.nearest_suppressed_enemy(
                float(ENEMY_SUPPRESSED_THRESH), include_vis_attrs=True
            )
            if enemy_vis_supp.any_found:
                enemy_vis, swing_suppressed = _select_priority_enemy(
                    enemy_vis_raw, enemy_vis_supp, has_shotgun | has_dmr
                )
            else:
                enemy_vis = enemy_vis_raw
                swing_suppressed = false_nt
        else:
            enemy_vis = enemy_vis_raw
            swing_suppressed = false_nt
        enemy_mem = tok_idx.nearest(TOK_ENEMY_MEM)
        sound = tok_idx.nearest_threat_sound()

        if has_red_retake:
            in_site_r2 = np.where(red_retake, _DEFUSE_CHANNEL_R2, _RUSH_IN_SITE_R2)
            in_site = site_dist2 < in_site_r2
        else:
            in_site = site_dist2 < _RUSH_IN_SITE_R2
        if in_site.any():
            nav_dx = np.where(in_site, _F0, goal_dx)
            nav_dy = np.where(in_site, _F0, goal_dy)
        else:
            nav_dx = goal_dx
            nav_dy = goal_dy

        if abs(c_cohesion) >= 0.25:
            if c_cohesion <= -0.25:
                inv_sd = _F1 / np.maximum(site_dist, _F1E_3)
                lat_w = np.float32(4.5 * (-c_cohesion)) * slot_sign
                widen = (~in_site) & (~red_retake) & (site_dist > _F5)
                if widen.any():
                    nav_dx = np.where(widen, nav_dx - goal_dy * inv_sd * lat_w, nav_dx)
                    nav_dy = np.where(widen, nav_dy + goal_dx * inv_sd * lat_w, nav_dy)
            nav_dx, nav_dy = self._apply_coach_cohesion_nav(
                nav_dx, nav_dy, tok_idx, c_cohesion, in_site, red_retake
            )

        nav_dx, nav_dy, healing_pause = self._apply_smoker_buddy_heal_tracked(
            self_obs,
            nav_dx,
            nav_dy,
            is_smoker,
            med_ready,
            enemy_vis,
            suppression,
            blinded_raw,
            red_retake,
            in_site,
            tok_idx,
            env_indices=idx,
        )

        ev_any = enemy_vis.any_found
        if ev_any:
            fighting_close = (
                enemy_vis.found
                & (enemy_vis.dist < _F14)
                & (~has_dmr)
                & (~in_site)
            )
            if has_red_retake:
                fighting_close = fighting_close & (~red_retake)
            if fighting_close.any():
                inv_ed = _F4 / np.maximum(enemy_vis.dist, _F1E_3)
                strafe_x = -enemy_vis.dy * inv_ed * slot_sign
                strafe_y = enemy_vis.dx * inv_ed * slot_sign
                push_w = np.float32(0.45 + 0.35 * c_aggr) if c_aggr >= 0.25 else _F045
                nav_dx = np.where(fighting_close, nav_dx * push_w + strafe_x, nav_dx)
                nav_dy = np.where(fighting_close, nav_dy * push_w + strafe_y, nav_dy)

        # During Red retake, do not chase distant enemies away from the armed site
        suppress_closing = (red_retake & (site_dist2 > _F16)) if has_red_retake else None
        shield_b = is_breacher & has_shotgun & (shield_hp_norm > SHIELD_LEAD_MIN_HP)
        if has_red_retake:
            shield_b = shield_b & (~red_retake)
        breacher_fire_range = (
            np.where(shield_b, SHIELD_LETHAL_RANGE, BREACHER_FIRE_RANGE) if shield_b.any() else None
        )
        sw_any = bool(swing_suppressed.any())
        swing_arg = (
            (swing_suppressed & (~red_retake))
            if (has_red_retake and sw_any)
            else swing_suppressed
        )
        nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded = _apply_weapon_nav_overrides(
            nav_dx,
            nav_dy,
            enemy_vis,
            has_shotgun,
            is_reloading,
            slot_sign,
            in_site,
            suppression=suppression,
            blind_norm=blind_norm,
            enemy_mem=enemy_mem,
            sound=sound,
            aim_cos=aim_cos,
            aim_sin=aim_sin,
            swing_suppressed=swing_arg,
            suppress_closing=suppress_closing,
            breacher_fire_range=breacher_fire_range,
        )

        he_warn = tok_idx.nearest_he_warning()
        nav_dx, nav_dy, he_dodge, he_away_x, he_away_y = _apply_he_dodge_nav(
            nav_dx, nav_dy, he_warn, aim_cos, aim_sin
        )
        he_dodge_any = bool(he_dodge.any())

        nav_obs_t = self._slice_team_nav_obs(obs, team, team_size)
        extra_stalled = self._detect_low_cover_stall(self_obs, nav_dx, nav_dy, env_indices=idx)
        st_cur = (
            (self._stall_ticks if idx is None else self._stall_ticks[idx])
            if self._stall_ticks is not None
            else None
        )
        if nav_obs_t is not None:
            geo_elig = (~in_site) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~heavily_suppressed) & (~blinded)
            if has_red_retake:
                geo_elig = geo_elig | (red_retake & (~in_site) & (~healing_pause) & (~he_dodge))
            nav_dx, nav_dy = self._blend_nav_obs_geodesic(
                nav_dx, nav_dy, nav_obs_t, go_b, site_dist, geo_elig, stalled_mask=extra_stalled
            )
            slide_bias = env_flank_sign[:, None] * slot_sign
        else:
            flip_sign = np.where((st_cur & np.uint8(8)) != 0, _FM1, _F1) if st_cur is not None else _F1
            slide_bias = env_flank_sign[:, None] * slot_sign * flip_sign
        steer_x, steer_y = _reactive_wall_avoidance(
            nav_dx,
            nav_dy,
            aim_cos,
            aim_sin,
            ray_obs,
            vx_norm=vx_norm,
            vy_norm=vy_norm,
            slide_bias=slide_bias,
            extra_stalled=extra_stalled,
            nav_obs=nav_obs_t,
            vision_range=self.vision_range,
        )
        if nav_obs_t is not None:
            esc_active = (~in_site) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~blinded)
            steer_x, steer_y = self._apply_nav_obs_stall_escape(
                self_obs, steer_x, steer_y, aim_cos, aim_sin, nav_obs_t,
                nav_dx, nav_dy, st_cur, esc_active, env_flank_sign[:, None] * slot_sign, env_indices=idx,
            )
        move_dirs = _vector_to_move_dir(steer_x, steer_y, deadzone=0.18)
        he_dodge_move = move_dirs if he_dodge_any else None

        if enemy_vis.all_found:
            look_ang = np.arctan2(enemy_vis.dy, enemy_vis.dx)
        else:
            has_steer = (steer_x * steer_x + steer_y * steer_y) > _STEER_MIN_D2
            look_dx = steer_x
            look_dy = steer_y
            has_target = false_nt
            if sound.any_found:
                snd_aim = _sound_aim_mask(sound, has_steer, steer_x, steer_y)
                if snd_aim.any():
                    look_dx = np.where(snd_aim, sound.dx, look_dx)
                    look_dy = np.where(snd_aim, sound.dy, look_dy)
                    has_target = snd_aim
            if enemy_mem.any_found:
                mem_aim = _transit_cue_aim_mask(
                    enemy_mem, has_steer, steer_x, steer_y, fresh_age_lim=0.15
                )
                if mem_aim.any():
                    look_dx = np.where(mem_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(mem_aim, enemy_mem.dy, look_dy)
                    has_target = has_target | mem_aim
            if ev_any:
                look_dx = np.where(enemy_vis.found, enemy_vis.dx, look_dx)
                look_dy = np.where(enemy_vis.found, enemy_vis.dy, look_dy)
                has_target = has_target | enemy_vis.found
            valid_look = has_target | has_steer
            if valid_look.all():
                look_ang = np.arctan2(look_dy, look_dx)
            else:
                look_ang = np.where(
                    valid_look,
                    np.arctan2(look_dy, look_dx),
                    aim_rad + _F035 * slot_sign,
                )
        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            look_ang = _apply_he_dodge_look(
                look_ang, he_dodge, steer_x, steer_y, he_dodge_move, he_away_x, he_away_y
            )
        aim_err = _wrap_angle(look_ang - aim_rad)
        aim_deltas = _select_aim_idx(aim_err, fine_aim=self.fine_aim)
        aim_table = AIM_DELTAS_FINE_RAD if self.fine_aim else AIM_DELTAS_RAD
        post_aim_rad = _wrap_angle(aim_rad + aim_table[aim_deltas])
        post_aim_err = _wrap_angle(look_ang - post_aim_rad)

        if ev_any:
            ally_blocking = tok_idx.ally_in_line_of_fire(enemy_vis.found, enemy_vis.dist)
            base_can_fire = (
                enemy_vis.found
                & fire_ready
                & (~ally_blocking)
                & (np.abs(post_aim_err) <= _DEG_10)
            )
        else:
            base_can_fire = false_nt
        # During Red retake, keep pushing into the armed site unless clearing a close threat
        keep_advancing = (
            (red_retake & (~in_site) & (site_dist2 > _F25) & (enemy_vis.dist > _F12))
            if (has_red_retake and ev_any)
            else None
        )
        bl_any = bool(blinded.any())
        move_dirs, can_fire = _apply_weapon_combat_discipline(
            move_dirs,
            enemy_vis,
            vx_norm,
            vy_norm,
            spread_norm,
            is_reloading,
            has_shotgun,
            has_carbine,
            has_dmr,
            base_can_fire,
            heavily_suppressed=heavily_suppressed,
            blinded=blinded if bl_any else None,
            keep_advancing=keep_advancing,
            breacher_fire_range=breacher_fire_range,
        )
        smoker_suppress_fire = _smoker_suppressive_burst_mask(
            has_carbine & (~blinded) if bl_any else has_carbine,
            is_reloading,
            ammo_norm,
            fire_ready,
            enemy_vis,
            enemy_mem,
            ray_obs,
            tok_idx,
            post_aim_err,
            vision_range=self.vision_range,
        )
        door_breach_fire = _breacher_door_breach_mask(
            has_shotgun,
            fire_ready,
            is_reloading,
            blinded,
            in_site,
            ammo_norm,
            enemy_vis,
            ray_obs,
            tok_idx,
            extra_stalled,
            vision_range=self.vision_range,
        )
        if smoker_suppress_fire.any():
            can_fire = can_fire | smoker_suppress_fire
        if door_breach_fire.any():
            can_fire = can_fire | door_breach_fire

        breacher_flash = _breacher_flashbang_mask(
            is_breacher,
            util_ready,
            is_reloading,
            blinded,
            in_site,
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
            post_aim_rad,
            tok_idx,
            flash_safety=c_flash,
        )
        scout_util = _scout_utility_mask(
            self_obs,
            is_scout,
            util_ready,
            is_reloading,
            blinded,
            in_site,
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
            post_aim_rad,
            ray_obs,
            tok_idx,
            enemy_vis_raw=enemy_vis_raw,
            allow_emergency_smoke=False,
            vision_range=self.vision_range,
        )
        shield_lead = _breacher_shield_lead_mask(
            is_breacher,
            has_shotgun,
            shield_hp_norm,
            is_reloading,
            blinded,
            in_site,
            red_retake,
            team,
            site_dist,
            enemy_vis,
            enemy_mem,
        )

        sprint_elig = (~in_site) & (move_dirs > _U8_0)
        if bl_any:
            sprint_elig = sprint_elig & (~blinded)
        if healing_pause.any():
            sprint_elig = sprint_elig & (~healing_pause)
        if shield_lead.any():
            sprint_elig = sprint_elig & (~shield_lead)

        if c_aggr <= -0.25:
            sprint_cond = heavily_suppressed & (stamina > _F015)
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (stamina > _F005) & (~can_fire))
            want_sprint = sprint_elig & sprint_cond
        elif c_aggr >= 0.25:
            rush_stam = np.float32(max(0.06, 0.22 - 0.14 * c_aggr))
            aggr_push = (~enemy_vis.found) | breacher_closing | swing_suppressed
            if c_aggr >= 0.5:
                aggr_push = aggr_push | ((~can_fire) & (~has_dmr))
            sprint_cond = (stamina > rush_stam) & aggr_push
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (stamina > _F005) & (~can_fire))
            want_sprint = sprint_elig & sprint_cond
        else:
            push_mask = breacher_closing if enemy_vis.all_found else (~enemy_vis.found)
            if not enemy_vis.all_found and breacher_closing.any():
                push_mask = push_mask | breacher_closing
            if sw_any:
                push_mask = push_mask | swing_suppressed
            sprint_cond = (stamina > _F022) & push_mask
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (stamina > _F005) & (~can_fire))
            want_sprint = sprint_elig & sprint_cond
        if nav_obs_t is not None:
            move_dirs, want_sprint = self._apply_nav_obs_breach_or_vault(
                nav_obs_t, steer_x, steer_y, nav_dx, nav_dy, aim_cos, aim_sin, stamina, st_cur, can_fire,
                move_dirs, want_sprint, (~blinded if bl_any else True) & (~healing_pause),
                env_indices=idx,
            )

        if want_sprint.any():
            stance_acts = np.where(want_sprint, ACT_SPRINT, ACT_WALK)
        else:
            stance_acts = np.zeros((n_envs, team_size), dtype=np.uint8)
        if can_fire.any():
            stance_acts[can_fire] = ACT_FIRE
        if breacher_flash.any():
            stance_acts[breacher_flash] = ACT_FLASH
        if scout_util.any():
            stance_acts[scout_util] = ACT_UTIL
        if cqb_active:
            move_dirs, stance_acts = _apply_ammo_cqb_decisions(
                self_obs,
                move_dirs,
                stance_acts,
                enemy_vis,
                post_aim_err,
                fire_ready,
                is_reloading,
                ammo_norm,
                blinded,
                in_site,
                has_shotgun,
                he_dodge,
                smoker_suppress_fire,
                base_can_fire,
                want_sprint,
                nav_obs=(
                    nav_obs_t
                    if nav_obs_t is not None
                    else (
                        self._extract_team_nav_obs(obs, team, team_size)
                        if enemy_vis.any_found
                        else None
                    )
                ),
                aim_cos=aim_cos,
                aim_sin=aim_sin,
            )
        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            move_dirs, stance_acts = _apply_he_dodge_action(
                move_dirs, stance_acts, he_dodge, he_dodge_move, he_away_x, he_away_y
            )

        m_out, a_out, s_out = self._sanitize_actions(move_dirs, aim_deltas, stance_acts, alive)
        m_out, a_out, s_out = self._apply_team_comms_listen_and_talk(
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            aim_deltas=a_out,
            stance_acts=s_out,
            enemy_vis=enemy_vis,
            he_dodge=he_dodge,
            channeling=in_site,
            env_indices=idx,
        )
        self._decide_bot_posture(
            archetype="rush",
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            stance_acts=s_out,
            is_breacher=is_breacher,
            is_smoker=is_smoker,
            is_scout=is_scout,
            has_shotgun=has_shotgun,
            has_carbine=has_carbine,
            has_dmr=has_dmr,
            is_reloading=is_reloading,
            enemy_vis=enemy_vis,
            enemy_mem=enemy_mem,
            he_dodge=he_dodge,
            channeling=in_site,
            site_dist=site_dist,
            env_indices=idx,
        )
        return m_out, a_out, s_out


class SiteHoldBot(ScriptedSquadBot):
    """Disciplined Anchor & Retaker: splits A/B crossfires, hears sounds, pings & rotates."""

    name = "hold"

    def act_batch(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self_obs, ray_obs, tokens, token_mask = self._slice_team_obs(obs, team, team_size)
        n_envs = self_obs.shape[0]
        round_site_pref, env_flank_sign, idx = self._resolve_round_state(n_envs, env_indices)
        if n_envs == 0:
            self.last_postures = np.zeros((0, team_size), dtype=np.uint8)
            return (
                np.zeros((0, team_size), dtype=np.uint8),
                np.full((0, team_size), AIM_CENTER_IDX, dtype=np.uint8),
                np.zeros((0, team_size), dtype=np.uint8),
            )
        false_nt = _get_false_mask(n_envs, team_size)
        slots_i, slot_sign, _, _, _, hold_arc_cos, hold_arc_sin, *_ = _get_team_static(team_size)

        vx_norm = self_obs[..., OBS_VX]
        vy_norm = self_obs[..., OBS_VY]
        aim_cos = self_obs[..., OBS_AIM_COS]
        aim_sin = self_obs[..., OBS_AIM_SIN]
        aim_rad = np.arctan2(aim_sin, aim_cos)
        hp = self_obs[..., OBS_HP]
        stamina = self_obs[..., OBS_STAMINA]
        alive = (self_obs[..., OBS_ALIVE] > _F05) | (hp > _F1E_4)
        fire_ready = self_obs[..., OBS_FIRE_CD] <= _F1E_3
        util_ready = (self_obs[..., OBS_SMOKE_CD] <= _F1E_3) & (
            self_obs[..., OBS_SMOKES] > _F01
        )
        ping_ready = self_obs[..., OBS_PING_CD] <= _F1E_3
        is_breacher, is_smoker, is_scout = _extract_roles(self_obs, team_size)
        ammo_norm, _reload_norm, spread_norm, is_reloading, suppression = _extract_weapon_state(
            self_obs
        )
        blind_norm, med_ready, has_shotgun, has_carbine, has_dmr = _extract_cycle3_state(
            self_obs, is_breacher, is_smoker, is_scout
        )
        shield_hp_norm, _shield_up = _extract_shield_state(self_obs)
        all_enemies_dead = _all_enemies_dead_mask(self_obs)
        time_norm = self_obs[..., OBS_TIME]
        blinded_raw = blind_norm > BLIND_EVADE_THRESH

        site_a_dx = self_obs[..., OBS_SITE_A_DX] * _MAP_W_F
        site_a_dy = self_obs[..., OBS_SITE_A_DY] * _MAP_H_F
        site_b_dx = self_obs[..., OBS_SITE_B_DX] * _MAP_W_F
        site_b_dy = self_obs[..., OBS_SITE_B_DY] * _MAP_H_F
        armed_a = self_obs[..., OBS_ARMED_A] > _F05
        armed_b = self_obs[..., OBS_ARMED_B] > _F05
        any_armed = armed_a | armed_b
        has_armed = bool(any_armed.any())
        has_red_retake = (team == 1) and has_armed
        red_retake = any_armed if has_red_retake else false_nt

        cqb_active = self.ammo_cqb and self_obs.shape[-1] >= 56
        tok_idx = _TokenIndex(tokens, token_mask)
        enemy_vis_raw = tok_idx.nearest(TOK_ENEMY_VIS, include_vis_attrs=True)
        if enemy_vis_raw.any_found:
            enemy_vis_supp = tok_idx.nearest_suppressed_enemy(
                float(ENEMY_SUPPRESSED_THRESH), include_vis_attrs=True
            )
            if enemy_vis_supp.any_found:
                enemy_vis, swing_suppressed = _select_priority_enemy(
                    enemy_vis_raw, enemy_vis_supp, has_shotgun | has_dmr
                )
            else:
                enemy_vis = enemy_vis_raw
                swing_suppressed = false_nt
        else:
            enemy_vis = enemy_vis_raw
            swing_suppressed = false_nt
        enemy_mem = tok_idx.nearest(TOK_ENEMY_MEM)
        sound = tok_idx.nearest_threat_sound()
        ping = tok_idx.nearest(TOK_PING)

        c_aggr = self._coach_axes["aggression"]
        c_flank_b = self._coach_axes["flank_b"]
        c_flash = self._coach_axes["flash_safety"]
        c_cohesion = self._coach_axes["cohesion"]

        # Clean A/B split before plant (randomized 3-2 / 2-3 parity per round)
        if c_flank_b >= 0.25:
            if team == 0 or c_flank_b >= 0.8 or team_size <= 2:
                base_go_b = np.ones((n_envs, team_size), dtype=bool)
            else:
                base_go_b = np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
        elif c_flank_b <= -0.25:
            if team == 0 or c_flank_b <= -0.8 or team_size <= 2:
                base_go_b = np.zeros((n_envs, team_size), dtype=bool)
            else:
                base_go_b = np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))
        else:
            base_go_b = (((slots_i[None, :] + round_site_pref[:, None].astype(np.int32)) & 1) == 1)

        # Wide crossfire arc around assigned site, oriented outward from map center (works on all map orientations!)
        if team == 1:
            # Anchor slightly behind site (outward from map center) to hold crossfire angles behind low cover
            hold_radius = _F3_8
            if c_cohesion >= 0.25:
                hold_radius = np.float32(max(2.2, 3.8 * (1.0 - 0.40 * c_cohesion)))
            elif c_cohesion <= -0.25:
                hold_radius = np.float32(3.8 * (1.0 + 0.45 * (-c_cohesion)))
            eff_radius = np.where(any_armed, _F0, hold_radius) if has_armed else hold_radius
        else:
            hold_radius = _F5
            if c_cohesion >= 0.25:
                hold_radius = np.float32(max(2.5, 5.0 * (1.0 - 0.40 * c_cohesion)))
            elif c_cohesion <= -0.25:
                hold_radius = np.float32(5.0 * (1.0 + 0.45 * (-c_cohesion)))
            push_time = _F03
            if c_aggr >= 0.25:
                push_time = np.float32(max(0.0, 0.30 - 0.30 * c_aggr))
            elif c_aggr <= -0.25:
                push_time = np.float32(min(0.65, 0.30 - 0.25 * c_aggr))
            push_now = (time_norm > push_time) | any_armed if has_armed else (time_norm > push_time)
            eff_radius = np.where(push_now, _F04, hold_radius) if push_now.any() else hold_radius

        ping_any = ping.any_found
        if ping_any:
            pa_dx = ping.dx - site_a_dx
            pa_dy = ping.dy - site_a_dy
            pb_dx = ping.dx - site_b_dx
            pb_dy = ping.dy - site_b_dy
            ping_prefers_b = (pb_dx * pb_dx + pb_dy * pb_dy) < (pa_dx * pa_dx + pa_dy * pa_dy)
            if has_armed:
                go_b = np.where(
                    armed_a, False, np.where(armed_b, True, np.where(ping.found, ping_prefers_b, base_go_b))
                )
            else:
                go_b = np.where(ping.found, ping_prefers_b, base_go_b)
        else:
            go_b = np.where(armed_a, False, np.where(armed_b, True, base_go_b)) if has_armed else base_go_b

        site_dx = np.where(go_b, site_b_dx, site_a_dx)
        site_dy = np.where(go_b, site_b_dy, site_a_dy)
        site_dist = np.sqrt(site_dx * site_dx + site_dy * site_dy)
        # Honest-view site axis: Red anchors on outward side (+out_u), Blue stages on approach side (-out_u)
        _sa_x = self_obs[..., OBS_X] * _MAP_W_F + site_a_dx
        _sa_y = self_obs[..., OBS_Y] * _MAP_H_F + site_a_dy
        _sb_x = self_obs[..., OBS_X] * _MAP_W_F + site_b_dx
        _sb_y = self_obs[..., OBS_Y] * _MAP_H_F + site_b_dy
        _is_lg = np.maximum(np.maximum(_sa_x, _sb_x), np.maximum(_sa_y, _sb_y)) > _MAP_W_F
        _ctr_x = np.where(_is_lg, np.float32(0.5) * (_sa_x + _sb_x), np.float32(32.0))
        _ctr_y = np.where(_is_lg, np.float32(0.5) * (_sa_y + _sb_y), np.float32(32.0))
        out_x = (self_obs[..., OBS_X] * _MAP_W_F + site_dx) - _ctr_x
        out_y = (self_obs[..., OBS_Y] * _MAP_H_F + site_dy) - _ctr_y
        out_len = np.hypot(out_x, out_y)
        inv_out = _F1 / np.maximum(out_len, _F1E_3)
        out_ux = np.where(out_len > _F1, out_x * inv_out, _F1)
        out_uy = np.where(out_len > _F1, out_y * inv_out, _F0)
        anchor_ux = out_ux if team == 1 else -out_ux
        anchor_uy = out_uy if team == 1 else -out_uy
        off_x = (anchor_ux * hold_arc_cos - anchor_uy * hold_arc_sin) * eff_radius
        off_y = (anchor_uy * hold_arc_cos + anchor_ux * hold_arc_sin) * eff_radius
        target_dx = site_dx + off_x
        target_dy = site_dy + off_y

        if ping_any:
            rotating_to_ping = ping.found & (~any_armed) & (ping.dist > _F5) if has_armed else (ping.found & (ping.dist > _F5))
            has_rot_ping = bool(rotating_to_ping.any())
            if has_rot_ping:
                target_dx = np.where(
                    rotating_to_ping, _F065 * target_dx + _F035 * ping.dx, target_dx
                )
                target_dy = np.where(
                    rotating_to_ping, _F065 * target_dy + _F035 * ping.dy, target_dy
                )
        else:
            rotating_to_ping = false_nt
            has_rot_ping = False

        dist2_anchor = target_dx * target_dx + target_dy * target_dy
        if has_red_retake:
            anchor_r2 = np.where(red_retake, _DEFUSE_CHANNEL_R2, _HOLD_ANCHOR_R2)
            at_anchor = dist2_anchor < anchor_r2
        else:
            at_anchor = dist2_anchor < _HOLD_ANCHOR_R2

        if at_anchor.any():
            nav_dx = np.where(at_anchor, _F0, target_dx)
            nav_dy = np.where(at_anchor, _F0, target_dy)
        else:
            nav_dx = target_dx
            nav_dy = target_dy
        channeling = (any_armed & at_anchor) if has_armed else false_nt
        if abs(c_cohesion) >= 0.25:
            nav_dx, nav_dy = self._apply_coach_cohesion_nav(
                nav_dx, nav_dy, tok_idx, c_cohesion, channeling | at_anchor, red_retake
            )
        nav_dx, nav_dy, healing_pause = self._apply_smoker_buddy_heal_tracked(
            self_obs,
            nav_dx,
            nav_dy,
            is_smoker,
            med_ready,
            enemy_vis,
            suppression,
            blinded_raw,
            red_retake,
            channeling,
            tok_idx,
            env_indices=idx,
        )
        suppress_closing = (red_retake & (dist2_anchor > _F16)) if has_red_retake else None
        shield_b = is_breacher & has_shotgun & (shield_hp_norm > SHIELD_LEAD_MIN_HP)
        if has_red_retake:
            shield_b = shield_b & (~red_retake)
        breacher_fire_range = (
            np.where(shield_b, SHIELD_LETHAL_RANGE, BREACHER_FIRE_RANGE) if shield_b.any() else None
        )
        swing_arg = (
            (swing_suppressed & (~red_retake))
            if (has_red_retake and swing_suppressed.any())
            else swing_suppressed
        )
        nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded = _apply_weapon_nav_overrides(
            nav_dx,
            nav_dy,
            enemy_vis,
            has_shotgun,
            is_reloading,
            slot_sign,
            channeling,
            suppression=suppression,
            blind_norm=blind_norm,
            enemy_mem=enemy_mem,
            sound=sound,
            aim_cos=aim_cos,
            aim_sin=aim_sin,
            swing_suppressed=swing_arg,
            suppress_closing=suppress_closing,
            breacher_fire_range=breacher_fire_range,
        )
        # M8/A3 cover-seeking brace: when holding/exchanging fire near cover (so[36] >= 0.5), hold cover
        if enemy_vis.any_found and self_obs.shape[-1] > 36 and bool((self_obs[..., 36] >= _F05).any()):
            cover_brace = (
                (self_obs[..., 36] >= _F05)
                & enemy_vis.found
                & (~has_shotgun)
                & (~is_reloading)
                & (~heavily_suppressed)
                & (~blinded)
                & (~red_retake)
                & (enemy_vis.dist >= _F5)
                & (dist2_anchor < np.float32(36.0))
            )
            if cover_brace.any():
                nav_dx = np.where(cover_brace, _F0, nav_dx)
                nav_dy = np.where(cover_brace, _F0, nav_dy)

        he_warn = tok_idx.nearest_he_warning()
        nav_dx, nav_dy, he_dodge, he_away_x, he_away_y = _apply_he_dodge_nav(
            nav_dx, nav_dy, he_warn, aim_cos, aim_sin
        )
        he_dodge_any = bool(he_dodge.any())

        nav_obs_t = self._slice_team_nav_obs(obs, team, team_size)
        extra_stalled = self._detect_low_cover_stall(self_obs, nav_dx, nav_dy, env_indices=idx)
        st_cur = (
            (self._stall_ticks if idx is None else self._stall_ticks[idx])
            if self._stall_ticks is not None
            else None
        )
        if nav_obs_t is not None:
            hold_near_anchor = (~red_retake) & (site_dist <= np.float32(7.5))
            nav_dx, nav_dy, anc_settled = self._settle_blocked_offset_anchor(
                nav_dx, nav_dy, aim_cos, aim_sin, nav_obs_t, site_dist,
                (~at_anchor) & (~channeling) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~red_retake),
            )
            if anc_settled.any():
                at_anchor = at_anchor | anc_settled
            geo_elig = (~at_anchor) & (~channeling) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~heavily_suppressed) & (~blinded) & (~hold_near_anchor)
            if has_red_retake:
                geo_elig = geo_elig | (red_retake & (~channeling) & (~healing_pause) & (~he_dodge))
            nav_dx, nav_dy = self._blend_nav_obs_geodesic(
                nav_dx, nav_dy, nav_obs_t, go_b, site_dist, geo_elig, stalled_mask=extra_stalled
            )
            hold_slide_bias = env_flank_sign[:, None] * slot_sign
        else:
            flip_sign = np.where((st_cur & np.uint8(8)) != 0, _FM1, _F1) if st_cur is not None else _F1
            hold_slide_bias = env_flank_sign[:, None] * slot_sign * flip_sign
        steer_x, steer_y = _reactive_wall_avoidance(
            nav_dx,
            nav_dy,
            aim_cos,
            aim_sin,
            ray_obs,
            vx_norm=vx_norm,
            vy_norm=vy_norm,
            slide_bias=hold_slide_bias,
            extra_stalled=extra_stalled,
            nav_obs=nav_obs_t,
            vision_range=self.vision_range,
        )
        if nav_obs_t is not None:
            esc_active = (~at_anchor) & (~channeling) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~blinded)
            steer_x, steer_y = self._apply_nav_obs_stall_escape(
                self_obs, steer_x, steer_y, aim_cos, aim_sin, nav_obs_t,
                nav_dx, nav_dy, st_cur, esc_active, env_flank_sign[:, None] * slot_sign, env_indices=idx,
            )
        move_dirs = _vector_to_move_dir(steer_x, steer_y, deadzone=0.20)
        he_dodge_move = move_dirs if he_dodge_any else None

        ev_any = enemy_vis.any_found
        if enemy_vis.all_found:
            look_ang = np.arctan2(enemy_vis.dy, enemy_vis.dx)
        else:
            moving = move_dirs > _U8_0
            if moving.all():
                look_dx = steer_x
                look_dy = steer_y
            else:
                has_off = (np.abs(off_x) + np.abs(off_y)) > _F01
                watch_dx = np.where(
                    has_off,
                    (-off_x - anchor_ux * _F2),
                    -anchor_ux,
                )
                watch_dy = np.where(
                    has_off,
                    (-off_y - anchor_uy * _F2),
                    -anchor_uy,
                )
                look_dx = np.where(moving, steer_x, watch_dx)
                look_dy = np.where(moving, steer_y, watch_dy)
            mem_any = enemy_mem.any_found
            if mem_any:
                look_dx = np.where(enemy_mem.found, enemy_mem.dx, look_dx)
                look_dy = np.where(enemy_mem.found, enemy_mem.dy, look_dy)
            if ping_any:
                look_dx = np.where(ping.found, ping.dx, look_dx)
                look_dy = np.where(ping.found, ping.dy, look_dy)
            if sound.any_found:
                look_dx = np.where(sound.found, sound.dx, look_dx)
                look_dy = np.where(sound.found, sound.dy, look_dy)
            if mem_any:
                smoker_pin_aim = (
                    has_carbine
                    & (~enemy_vis.found)
                    & enemy_mem.found
                    & (enemy_mem.attr15 < SMOKER_SUPPRESS_MEM_MAX_AGE)
                    & (enemy_mem.dist <= CARBINE_FIRE_RANGE)
                )
                if smoker_pin_aim.any():
                    look_dx = np.where(smoker_pin_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(smoker_pin_aim, enemy_mem.dy, look_dy)
            if ev_any:
                look_dx = np.where(enemy_vis.found, enemy_vis.dx, look_dx)
                look_dy = np.where(enemy_vis.found, enemy_vis.dy, look_dy)
            look_ang = np.arctan2(look_dy, look_dx)

        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            look_ang = _apply_he_dodge_look(
                look_ang, he_dodge, steer_x, steer_y, he_dodge_move, he_away_x, he_away_y
            )
        aim_err = _wrap_angle(look_ang - aim_rad)
        aim_deltas = _select_aim_idx(aim_err, fine_aim=self.fine_aim)
        aim_table = AIM_DELTAS_FINE_RAD if self.fine_aim else AIM_DELTAS_RAD
        post_aim_rad = _wrap_angle(aim_rad + aim_table[aim_deltas])
        post_aim_err = _wrap_angle(look_ang - post_aim_rad)

        if ev_any:
            abs_post_err = np.abs(post_aim_err)
            ally_blocking = tok_idx.ally_in_line_of_fire(enemy_vis.found, enemy_vis.dist)
            base_can_fire = (
                enemy_vis.found
                & fire_ready
                & (~ally_blocking)
                & (abs_post_err <= _DEG_9)
            )
        else:
            abs_post_err = None
            base_can_fire = false_nt
        keep_advancing = (
            (red_retake & (~at_anchor) & (dist2_anchor > _F25) & (enemy_vis.dist > _F12))
            if (has_red_retake and ev_any)
            else None
        )
        bl_any = bool(blinded.any())
        move_dirs, can_fire = _apply_weapon_combat_discipline(
            move_dirs,
            enemy_vis,
            vx_norm,
            vy_norm,
            spread_norm,
            is_reloading,
            has_shotgun,
            has_carbine,
            has_dmr,
            base_can_fire,
            heavily_suppressed=heavily_suppressed,
            blinded=blinded if bl_any else None,
            keep_advancing=keep_advancing,
            breacher_fire_range=breacher_fire_range,
        )
        smoker_suppress_fire = _smoker_suppressive_burst_mask(
            has_carbine & (~blinded) if bl_any else has_carbine,
            is_reloading,
            ammo_norm,
            fire_ready,
            enemy_vis,
            enemy_mem,
            ray_obs,
            tok_idx,
            post_aim_err,
            vision_range=self.vision_range,
        )
        door_breach_fire = _breacher_door_breach_mask(
            has_shotgun,
            fire_ready,
            is_reloading,
            blinded,
            channeling,
            ammo_norm,
            enemy_vis,
            ray_obs,
            tok_idx,
            extra_stalled,
            vision_range=self.vision_range,
        )
        if smoker_suppress_fire.any():
            can_fire = can_fire | smoker_suppress_fire
        if door_breach_fire.any():
            can_fire = can_fire | door_breach_fire

        breacher_flash = _breacher_flashbang_mask(
            is_breacher,
            util_ready,
            is_reloading,
            blinded,
            channeling,
            red_retake,
            all_enemies_dead,
            team,
            time_norm,
            site_dx,
            site_dy,
            site_dist,
            enemy_vis,
            enemy_mem,
            sound,
            post_aim_rad,
            tok_idx,
            flash_safety=c_flash,
        )
        shield_lead = _breacher_shield_lead_mask(
            is_breacher,
            has_shotgun,
            shield_hp_norm,
            is_reloading,
            blinded,
            channeling,
            red_retake,
            team,
            site_dist,
            enemy_vis,
            enemy_mem,
        )
        sl_any = bool(shield_lead.any())

        if ev_any and ping_ready.any():
            new_contact_gate, prox_radio = self._update_new_contact_ping_gate(
                enemy_vis, tok_idx, time_norm, obs.rule_card, env_indices=idx
            )
            close_duel = can_fire & (enemy_vis.dist < _F12) & (~prox_radio)
            want_ping = (
                enemy_vis.found
                & ping_ready
                & new_contact_gate
                & (~close_duel)
                & (abs_post_err <= _DEG_15)
                & ((~can_fire) | (enemy_vis.dist > _F14) | prox_radio)
            )
            if bl_any:
                want_ping = want_ping & (~blinded)
            if has_red_retake:
                want_ping = want_ping & (~red_retake)
            if sl_any:
                want_ping = want_ping & (~shield_lead)
            if he_dodge_any:
                want_ping = want_ping & (~he_dodge)
            if want_ping.any():
                self._consume_fresh_ping_grace(want_ping, env_indices=idx)
        else:
            self._update_new_contact_ping_gate(
                enemy_vis, tok_idx, time_norm, obs.rule_card, env_indices=idx, compute_gate=False
            )
            prox_radio = np.bool_(False)
            want_ping = false_nt

        # A3: Defensive choke & retake smoke for SiteHoldBot Smokers/Scouts (eliminates Red smoke desert)
        if util_ready.any():
            smoke_tok = tok_idx.nearest(TOK_SMOKE)
            no_nearby_smoke = ((~smoke_tok.found) | (smoke_tok.dist > _F5)) if smoke_tok.any_found else None
            sm_base = is_smoker & util_ready & (~is_reloading) & (~channeling) & (~all_enemies_dead)
            if bl_any:
                sm_base = sm_base & (~blinded)
            if no_nearby_smoke is not None:
                sm_base = sm_base & no_nearby_smoke
            if sm_base.any():
                sm_trig = false_nt
                if ev_any:
                    sm_trig = enemy_vis.found & (enemy_vis.dist > _F5) & (time_norm > np.float32(0.04))
                if has_red_retake:
                    sm_trig = sm_trig | (red_retake & (site_dist > _F3) & (site_dist < _F12))
                hold_smoker_smoke = sm_base & sm_trig
            else:
                hold_smoker_smoke = false_nt
            hold_scout_util = _scout_utility_mask(
                self_obs,
                is_scout,
                util_ready,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                all_enemies_dead,
                team,
                go_b,
                site_dx,
                site_dy,
                site_dist,
                any_armed,
                enemy_vis,
                enemy_mem,
                sound,
                aim_rad,
                post_aim_rad,
                ray_obs,
                tok_idx,
                enemy_vis_raw=enemy_vis_raw,
                no_nearby_smoke=no_nearby_smoke,
                allow_emergency_smoke=True,
                block_smoke_while_channeling=True,
                vision_range=self.vision_range,
            )
            hold_smoke = hold_smoker_smoke | hold_scout_util
        else:
            hold_smoke = false_nt

        # A3: Cover-brace micro-step — hold braced cover position while exchanging fire
        crouched_cover = (self_obs[..., 36] >= _F05) if self_obs.shape[-1] > 36 else false_nt
        brace_hold = false_nt
        if can_fire.any() and crouched_cover.any():
            brace_hold = can_fire & crouched_cover & (~heavily_suppressed)
            if keep_advancing is not None:
                brace_hold = brace_hold & (~keep_advancing)
            if bl_any:
                brace_hold = brace_hold & (~blinded)
            if sl_any:
                brace_hold = brace_hold & (~shield_lead)
            if brace_hold.any():
                move_dirs = np.where(brace_hold, _U8_0, move_dirs)

        sprint_elig = move_dirs > _U8_0
        if bl_any:
            sprint_elig = sprint_elig & (~blinded)
        if healing_pause.any():
            sprint_elig = sprint_elig & (~healing_pause)
        if sl_any:
            sprint_elig = sprint_elig & (~shield_lead)

        if c_aggr <= -0.25:
            rot_cond = heavily_suppressed & (stamina > _F015)
            if has_red_retake:
                rot_cond = rot_cond | (red_retake & (~at_anchor) & (stamina > _F005))
            want_sprint = sprint_elig & rot_cond
        elif c_aggr >= 0.25:
            hold_stam = np.float32(max(0.08, 0.25 - 0.15 * c_aggr))
            arm_or_rot = (any_armed | rotating_to_ping) if (has_armed and has_rot_ping) else (
                any_armed if has_armed else rotating_to_ping
            )
            rot_cond = (
                (
                    ((arm_or_rot & (dist2_anchor > _F25)) | breacher_closing)
                    | ((~at_anchor) & (dist2_anchor > _F16) & (~enemy_vis.found))
                )
                & (stamina > hold_stam)
            )
            if has_red_retake:
                rot_cond = rot_cond | (red_retake & (~at_anchor) & (stamina > _F005))
            want_sprint = sprint_elig & rot_cond
        else:
            rot_base = breacher_closing
            if has_armed or has_rot_ping:
                arm_or_rot = (any_armed | rotating_to_ping) if (has_armed and has_rot_ping) else (
                    any_armed if has_armed else rotating_to_ping
                )
                rot_base = (arm_or_rot & (dist2_anchor > _F25)) | rot_base
            rot_cond = rot_base & (stamina > _F025)
            if has_red_retake:
                rot_cond = rot_cond | (red_retake & (~at_anchor) & (stamina > _F005))
            want_sprint = sprint_elig & rot_cond
        if nav_obs_t is not None:
            move_dirs, want_sprint = self._apply_nav_obs_breach_or_vault(
                nav_obs_t, steer_x, steer_y, nav_dx, nav_dy, aim_cos, aim_sin, stamina, st_cur, can_fire,
                move_dirs, want_sprint, (~blinded if bl_any else True) & (~healing_pause),
                env_indices=idx,
            )

        if want_sprint.any():
            stance_acts = np.where(want_sprint, ACT_SPRINT, ACT_WALK)
        else:
            stance_acts = np.zeros((n_envs, team_size), dtype=np.uint8)
        want_ping_any = bool(want_ping.any())
        if want_ping_any:
            stance_acts[want_ping] = ACT_PING
        if can_fire.any():
            fire_mask = (
                (can_fire & (~(want_ping & ((enemy_vis.dist > _F14) | prox_radio))))
                if want_ping_any
                else can_fire
            )
            stance_acts[fire_mask] = ACT_FIRE
        if hold_smoke.any():
            stance_acts[hold_smoke] = ACT_UTIL
        if breacher_flash.any():
            stance_acts[breacher_flash] = ACT_FLASH
        if cqb_active:
            move_dirs, stance_acts = _apply_ammo_cqb_decisions(
                self_obs,
                move_dirs,
                stance_acts,
                enemy_vis,
                post_aim_err,
                fire_ready,
                is_reloading,
                ammo_norm,
                blinded,
                channeling,
                has_shotgun,
                he_dodge,
                smoker_suppress_fire,
                base_can_fire,
                want_sprint,
                nav_obs=(
                    nav_obs_t
                    if nav_obs_t is not None
                    else (
                        self._extract_team_nav_obs(obs, team, team_size)
                        if enemy_vis.any_found
                        else None
                    )
                ),
                aim_cos=aim_cos,
                aim_sin=aim_sin,
            )
        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            move_dirs, stance_acts = _apply_he_dodge_action(
                move_dirs, stance_acts, he_dodge, he_dodge_move, he_away_x, he_away_y
            )

        m_out, a_out, s_out = self._sanitize_actions(move_dirs, aim_deltas, stance_acts, alive)
        m_out, a_out, s_out = self._apply_team_comms_listen_and_talk(
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            aim_deltas=a_out,
            stance_acts=s_out,
            enemy_vis=enemy_vis,
            he_dodge=he_dodge,
            channeling=channeling,
            env_indices=idx,
        )
        self._decide_bot_posture(
            archetype="hold",
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            stance_acts=s_out,
            is_breacher=is_breacher,
            is_smoker=is_smoker,
            is_scout=is_scout,
            has_shotgun=has_shotgun,
            has_carbine=has_carbine,
            has_dmr=has_dmr,
            is_reloading=is_reloading,
            enemy_vis=enemy_vis,
            enemy_mem=enemy_mem,
            he_dodge=he_dodge,
            channeling=channeling,
            at_anchor=at_anchor,
            brace_hold=brace_hold,
            env_indices=idx,
        )
        return m_out, a_out, s_out


class TacticalFlankBot(ScriptedSquadBot):
    """Smart Smoke + Flank Squad: Smokers deny LOS, Scouts flank & ping, Breachers arm/defuse."""

    name = "tactical"

    def act_batch(
        self,
        obs: BatchObs,
        team: int,
        team_size: int,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self_obs, ray_obs, tokens, token_mask = self._slice_team_obs(obs, team, team_size)
        n_envs = self_obs.shape[0]
        round_site_pref, env_flank_sign, idx = self._resolve_round_state(n_envs, env_indices)
        if n_envs == 0:
            self.last_postures = np.zeros((0, team_size), dtype=np.uint8)
            return (
                np.zeros((0, team_size), dtype=np.uint8),
                np.full((0, team_size), AIM_CENTER_IDX, dtype=np.uint8),
                np.zeros((0, team_size), dtype=np.uint8),
            )
        false_nt = _get_false_mask(n_envs, team_size)
        (
            slots_i,
            slot_alt,
            _,
            _,
            _,
            _,
            _,
            tac_arc_cos,
            tac_arc_sin,
            sc_dir,
            sm_even,
            slot_frac,
        ) = _get_team_static(team_size)

        vx_norm = self_obs[..., OBS_VX]
        vy_norm = self_obs[..., OBS_VY]
        aim_cos = self_obs[..., OBS_AIM_COS]
        aim_sin = self_obs[..., OBS_AIM_SIN]
        aim_rad = np.arctan2(aim_sin, aim_cos)
        hp = self_obs[..., OBS_HP]
        stamina = self_obs[..., OBS_STAMINA]
        alive = (self_obs[..., OBS_ALIVE] > _F05) | (hp > _F1E_4)

        is_breacher, is_smoker, is_scout = _extract_roles(self_obs, team_size)
        ammo_norm, _reload_norm, spread_norm, is_reloading, suppression = _extract_weapon_state(
            self_obs
        )
        blind_norm, med_ready, has_shotgun, has_carbine, has_dmr = _extract_cycle3_state(
            self_obs, is_breacher, is_smoker, is_scout
        )
        shield_hp_norm, _shield_up = _extract_shield_state(self_obs)
        all_enemies_dead = _all_enemies_dead_mask(self_obs)
        time_norm = self_obs[..., OBS_TIME]
        blinded_raw = blind_norm > BLIND_EVADE_THRESH

        has_smoke = self_obs[..., OBS_SMOKES] > _F01
        fire_ready = self_obs[..., OBS_FIRE_CD] <= _F1E_3
        smoke_ready = (self_obs[..., OBS_SMOKE_CD] <= _F1E_3) & has_smoke
        ping_ready = self_obs[..., OBS_PING_CD] <= _F1E_3

        site_a_dx = self_obs[..., OBS_SITE_A_DX] * _MAP_W_F
        site_a_dy = self_obs[..., OBS_SITE_A_DY] * _MAP_H_F
        site_b_dx = self_obs[..., OBS_SITE_B_DX] * _MAP_W_F
        site_b_dy = self_obs[..., OBS_SITE_B_DY] * _MAP_H_F
        armed_a = self_obs[..., OBS_ARMED_A] > _F05
        armed_b = self_obs[..., OBS_ARMED_B] > _F05
        any_armed = armed_a | armed_b
        has_armed = bool(any_armed.any())
        has_red_retake = (team == 1) and has_armed
        has_blue_post = (team == 0) and has_armed
        red_retake = any_armed if has_red_retake else false_nt
        blue_post_plant = any_armed if has_blue_post else false_nt
        if has_blue_post:
            defuse_contest = blue_post_plant & (self_obs[..., OBS_DEFUSE_PROG] > _F002)
            has_defuse_contest = bool(defuse_contest.any())
        else:
            defuse_contest = false_nt
            has_defuse_contest = False

        cqb_active = self.ammo_cqb and self_obs.shape[-1] >= 56
        tok_idx = _TokenIndex(tokens, token_mask)
        enemy_vis_raw = tok_idx.nearest(TOK_ENEMY_VIS, include_vis_attrs=True)
        if enemy_vis_raw.found.any():
            enemy_vis_supp = tok_idx.nearest_suppressed_enemy(
                float(ENEMY_SUPPRESSED_THRESH), include_vis_attrs=True
            )
            if enemy_vis_supp.found.any():
                enemy_vis, swing_suppressed = _select_priority_enemy(
                    enemy_vis_raw, enemy_vis_supp, has_shotgun | has_dmr
                )
            else:
                enemy_vis = enemy_vis_raw
                swing_suppressed = false_nt
        else:
            enemy_vis = enemy_vis_raw
            swing_suppressed = false_nt
        enemy_mem = tok_idx.nearest(TOK_ENEMY_MEM)
        smoke_tok = tok_idx.nearest(TOK_SMOKE)
        sound = tok_idx.nearest_threat_sound()
        ping = tok_idx.nearest(TOK_PING)

        c_aggr = self._coach_axes["aggression"]
        c_flank_b = self._coach_axes["flank_b"]
        c_flash = self._coach_axes["flash_safety"]
        c_cohesion = self._coach_axes["cohesion"]

        flank_sign = env_flank_sign[:, None] * slot_alt
        ping_any = ping.any_found

        if team == 1:
            # Engine-red (displayed Blue-CT) defenders split cleanly across Site A & Site B before plant (no 5-man dogpile!),
            # and rotate their defensive crossfire anchors to whichever site a teammate pings!
            if c_flank_b >= 0.25:
                if c_flank_b >= 0.8 or team_size <= 2:
                    split_go_b = np.ones((n_envs, team_size), dtype=bool)
                else:
                    split_go_b = np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
            elif c_flank_b <= -0.25:
                if c_flank_b <= -0.8 or team_size <= 2:
                    split_go_b = np.zeros((n_envs, team_size), dtype=bool)
                else:
                    split_go_b = np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))
            else:
                split_go_b = (
                    ((slots_i[None, :] + round_site_pref[:, None].astype(np.int32)) & 1) == 1
                )
            if ping_any:
                pa_dx = ping.dx - site_a_dx
                pa_dy = ping.dy - site_a_dy
                pb_dx = ping.dx - site_b_dx
                pb_dy = ping.dy - site_b_dy
                ping_prefers_b = (pb_dx * pb_dx + pb_dy * pb_dy) < (pa_dx * pa_dx + pa_dy * pa_dy)
                base_go_b = np.where(ping.found, ping_prefers_b, split_go_b)
            else:
                base_go_b = split_go_b
            go_b = np.where(armed_a, False, np.where(armed_b, True, base_go_b)) if has_armed else base_go_b
        else:
            if c_flank_b >= 0.25:
                pref_b = np.ones((n_envs, 1), dtype=bool)
            elif c_flank_b <= -0.25:
                pref_b = np.zeros((n_envs, 1), dtype=bool)
            else:
                pref_b = round_site_pref[:, None] == 1
            go_b = np.where(armed_a, False, np.where(armed_b, True, pref_b)) if has_armed else pref_b

        site_dx = np.where(go_b, site_b_dx, site_a_dx)
        site_dy = np.where(go_b, site_b_dy, site_a_dy)
        site_dist = np.sqrt(site_dx * site_dx + site_dy * site_dy)
        smoke_any = smoke_tok.any_found
        # Honest-view outward defense axis: (site_pos - map_center) normalized (32,32 on 64x64; site midpoint on large maps)
        _sa_x = self_obs[..., OBS_X] * _MAP_W_F + site_a_dx
        _sa_y = self_obs[..., OBS_Y] * _MAP_H_F + site_a_dy
        _sb_x = self_obs[..., OBS_X] * _MAP_W_F + site_b_dx
        _sb_y = self_obs[..., OBS_Y] * _MAP_H_F + site_b_dy
        _is_lg = np.maximum(np.maximum(_sa_x, _sb_x), np.maximum(_sa_y, _sb_y)) > _MAP_W_F
        _ctr_x = np.where(_is_lg, np.float32(0.5) * (_sa_x + _sb_x), np.float32(32.0))
        _ctr_y = np.where(_is_lg, np.float32(0.5) * (_sa_y + _sb_y), np.float32(32.0))
        out_x = (self_obs[..., OBS_X] * _MAP_W_F + site_dx) - _ctr_x
        out_y = (self_obs[..., OBS_Y] * _MAP_H_F + site_dy) - _ctr_y
        out_len = np.hypot(out_x, out_y)
        inv_out = _F1 / np.maximum(out_len, _F1E_3)
        out_ux = np.where(out_len > _F1, out_x * inv_out, _F1)
        out_uy = np.where(out_len > _F1, out_y * inv_out, _F0)

        if team == 1:
            # Pre-plant: hold wide crossfire arcs behind low cover on assigned A/B site,
            # and rotate immediately when an off-site teammate pings contact!
            anchor_r = _F3_8
            if c_cohesion >= 0.25:
                anchor_r = np.float32(max(2.4, 3.8 * (1.0 - 0.40 * c_cohesion)))
            elif c_cohesion <= -0.25:
                anchor_r = np.float32(3.8 * (1.0 + 0.45 * (-c_cohesion)))
            anc_dx = site_dx + (out_ux * tac_arc_cos - out_uy * tac_arc_sin) * anchor_r
            anc_dy = site_dy + (out_uy * tac_arc_cos + out_ux * tac_arc_sin) * anchor_r
            at_pre_anchor = (anc_dx * anc_dx + anc_dy * anc_dy) < _HOLD_ANCHOR_R2
            if at_pre_anchor.any():
                pre_nav_dx = np.where(at_pre_anchor, _F0, anc_dx)
                pre_nav_dy = np.where(at_pre_anchor, _F0, anc_dy)
            else:
                pre_nav_dx = anc_dx
                pre_nav_dy = anc_dy

            if ping_any:
                red_ping_rotate = (~red_retake) & ping.found & (~at_pre_anchor) & (site_dist > _F8)
                has_red_ping_rot = bool(red_ping_rotate.any())
            else:
                red_ping_rotate = false_nt
                has_red_ping_rot = False

            if has_red_retake:
                # Armed retake: ALL roles abandon anchor/flank offsets and rush directly inside armed site!
                in_armed_site = red_retake & (site_dist < DEFUSE_CHANNEL_RADIUS)
                retake_dx = np.where(in_armed_site, _F0, site_dx)
                retake_dy = np.where(in_armed_site, _F0, site_dy)
                nav_dx = np.where(red_retake, retake_dx, pre_nav_dx)
                nav_dy = np.where(red_retake, retake_dy, pre_nav_dy)
                channeling = in_armed_site
                holding_anchor = (~red_retake) & at_pre_anchor
            else:
                nav_dx = pre_nav_dx
                nav_dy = pre_nav_dy
                channeling = false_nt
                holding_anchor = at_pre_anchor
        else:
            inv_sd = _F1 / np.maximum(site_dist, _F1E_3)
            site_dir_x = site_dx * inv_sd
            site_dir_y = site_dy * inv_sd

            # Orient perpendicular pinch axis inward toward map center / Mid (works on all map orientations!)
            perp_dot = (-site_dir_y) * (-out_x) + site_dir_x * (-out_y)
            mid_sign = np.where(perp_dot >= _F0, _F1, _FM1)
            perp_mid_x = -site_dir_y * mid_sign
            perp_mid_y = site_dir_x * mid_sign
            if c_cohesion >= 0.25:
                flank_scale = np.float32(max(0.35, 1.0 - 0.55 * c_cohesion))
            elif c_cohesion <= -0.25:
                flank_scale = np.float32(1.0 + 0.55 * (-c_cohesion))
            else:
                flank_scale = None

            # Combine role-specific perpendicular offsets (Scouts / Smokers / Breachers) into one vector op
            sc_off = np.where(site_dist > _F11, _F10_5, _F3_8) * sc_dir
            b_off = np.where(site_dist > _F7, -mid_sign * _F2 * slot_alt, _F0)
            sm_off = np.where(
                sm_even,
                np.where(site_dist > _F8, _FM3_5, _FM2_6),
                np.where(site_dist > _F10, _F8, _F3_5),
            )
            role_off = np.where(is_scout, sc_off, np.where(is_smoker, sm_off, b_off))
            if flank_scale is not None:
                role_off = role_off * flank_scale
            pre_nav_dx = site_dx + perp_mid_x * role_off
            pre_nav_dy = site_dy + perp_mid_y * role_off

            # Breachers hug active smoke cover along the site axis
            if smoke_any:
                use_smoke_cover = (
                    (~is_scout)
                    & (~is_smoker)
                    & smoke_tok.found
                    & (smoke_tok.dist < _F10)
                    & (site_dist > _F4)
                    & ((smoke_tok.dx * site_dir_x + smoke_tok.dy * site_dir_y) > _F0)
                )
                if use_smoke_cover.any():
                    pre_nav_dx = np.where(
                        use_smoke_cover, _F055 * site_dx + _F045 * smoke_tok.dx, pre_nav_dx
                    )
                    pre_nav_dy = np.where(
                        use_smoke_cover, _F055 * site_dy + _F045 * smoke_tok.dy, pre_nav_dy
                    )

            # Smart honest-view fallback planter: if site is clear & no ally is closer, Smoker/Scout steps in to arm
            close_for_fallback = (~is_breacher) & (site_dist < _F6_5)
            if has_armed:
                close_for_fallback = close_for_fallback & (~any_armed)
            if close_for_fallback.any():
                need_fallback_check = (
                    close_for_fallback
                    & (~enemy_vis.found)
                    & (~is_reloading)
                    & (~blinded_raw)
                    & (suppression <= SUPPRESSION_EVADE_THRESH)
                )
                if need_fallback_check.any():
                    ally_closer = tok_idx.ally_closer_to_point(
                        site_dx, site_dy, site_dist, max_dist=5.0, margin=0.20
                    )
                    fallback_step_in = need_fallback_check & (~ally_closer)
                    if fallback_step_in.any():
                        pre_nav_dx = np.where(fallback_step_in, site_dx, pre_nav_dx)
                        pre_nav_dy = np.where(fallback_step_in, site_dy, pre_nav_dy)
                else:
                    fallback_step_in = false_nt
            else:
                fallback_step_in = false_nt

            in_plant_r = site_dist < _F2_2
            if in_plant_r.any():
                channeling = (is_breacher | fallback_step_in) & in_plant_r
                if has_armed:
                    channeling = (~any_armed) & channeling
                if channeling.any():
                    pre_nav_dx = np.where(channeling, _F0, pre_nav_dx)
                    pre_nav_dy = np.where(channeling, _F0, pre_nav_dy)
            else:
                channeling = false_nt

            if has_blue_post:
                # Post-plant defense: fan onto safe interior-side crossfire arcs (r<=4.3m) & collapse on defuse!
                site_y_flip = np.where(armed_b, _FM1, _F1)
                post_ang = -site_y_flip * (slot_frac * _F2_1 + _F015)
                pa_c = np.cos(post_ang)
                pa_s = np.sin(post_ang)
                post_r = np.where(
                    defuse_contest,
                    _F1_5,
                    np.where(
                        is_breacher,
                        _F3_2,
                        np.where(is_smoker, _F3_8, _F4_3),
                    ),
                )
                # Rotate around inward axis (-out_ux, -out_uy) so Blue defends from the approach side on every map
                in_ux = -out_ux
                in_uy = -out_uy
                post_anc_dx = site_dx + (in_ux * pa_c - in_uy * pa_s) * post_r
                post_anc_dy = site_dy + (in_uy * pa_c + in_ux * pa_s) * post_r
                at_post_anc = (~defuse_contest) & (
                    (post_anc_dx * post_anc_dx + post_anc_dy * post_anc_dy) < _RUSH_IN_SITE_R2
                )
                post_nav_dx = np.where(at_post_anc, _F0, post_anc_dx)
                post_nav_dy = np.where(at_post_anc, _F0, post_anc_dy)

                nav_dx = np.where(blue_post_plant, post_nav_dx, pre_nav_dx)
                nav_dy = np.where(blue_post_plant, post_nav_dy, pre_nav_dy)
                holding_anchor = blue_post_plant & at_post_anc
            else:
                nav_dx = pre_nav_dx
                nav_dy = pre_nav_dy
                holding_anchor = false_nt
            red_ping_rotate = false_nt
            has_red_ping_rot = False

        if abs(c_cohesion) >= 0.25:
            nav_dx, nav_dy = self._apply_coach_cohesion_nav(
                nav_dx, nav_dy, tok_idx, c_cohesion, channeling | holding_anchor, red_retake
            )

        nav_dx, nav_dy, healing_pause = self._apply_smoker_buddy_heal_tracked(
            self_obs,
            nav_dx,
            nav_dy,
            is_smoker,
            med_ready,
            enemy_vis,
            suppression,
            blinded_raw,
            red_retake,
            channeling,
            tok_idx,
            env_indices=idx,
        )

        if has_red_retake:
            suppress_closing = red_retake & (site_dist > _F4)
        elif has_blue_post:
            suppress_closing = blue_post_plant & (
                (defuse_contest & (site_dist > _F4)) | (site_dist > _F9)
            )
        else:
            suppress_closing = None

        shield_b = is_breacher & has_shotgun & (shield_hp_norm > SHIELD_LEAD_MIN_HP)
        if has_red_retake:
            shield_b = shield_b & (~red_retake)
        breacher_fire_range = (
            np.where(shield_b, SHIELD_LETHAL_RANGE, BREACHER_FIRE_RANGE) if shield_b.any() else None
        )
        swing_arg = (
            (swing_suppressed & (~red_retake))
            if (has_red_retake and swing_suppressed.any())
            else swing_suppressed
        )
        nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded = _apply_weapon_nav_overrides(
            nav_dx,
            nav_dy,
            enemy_vis,
            has_shotgun,
            is_reloading,
            slot_alt,
            channeling,
            suppression=suppression,
            blind_norm=blind_norm,
            enemy_mem=enemy_mem,
            sound=sound,
            aim_cos=aim_cos,
            aim_sin=aim_sin,
            swing_suppressed=swing_arg,
            suppress_closing=suppress_closing,
            breacher_fire_range=breacher_fire_range,
        )

        # M8/A3 cover-seeking brace: non-shotgun operators adjacent to cover hold cover during ranged duels
        if enemy_vis.any_found and self_obs.shape[-1] > 36 and bool((self_obs[..., 36] >= _F05).any()):
            cover_brace = (
                (self_obs[..., 36] >= _F05)
                & enemy_vis.found
                & (~has_shotgun)
                & (~is_reloading)
                & (~heavily_suppressed)
                & (~blinded)
                & (~red_retake)
                & (~channeling)
                & (enemy_vis.dist >= _F5)
            )
            if cover_brace.any():
                nav_dx = np.where(cover_brace, _F0, nav_dx)
                nav_dy = np.where(cover_brace, _F0, nav_dy)

        he_warn = tok_idx.nearest_he_warning()
        nav_dx, nav_dy, he_dodge, he_away_x, he_away_y = _apply_he_dodge_nav(
            nav_dx, nav_dy, he_warn, aim_cos, aim_sin
        )
        he_dodge_any = bool(he_dodge.any())

        nav_obs_t = self._slice_team_nav_obs(obs, team, team_size)
        extra_stalled = self._detect_low_cover_stall(self_obs, nav_dx, nav_dy, env_indices=idx)
        st_cur = (
            (self._stall_ticks if idx is None else self._stall_ticks[idx])
            if self._stall_ticks is not None
            else None
        )
        if nav_obs_t is not None:
            is_offset_anchor_role = ((team == 1) & (~red_retake)) | blue_post_plant
            nav_dx, nav_dy, anc_settled = self._settle_blocked_offset_anchor(
                nav_dx, nav_dy, aim_cos, aim_sin, nav_obs_t, site_dist,
                is_offset_anchor_role & (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found),
            )
            if anc_settled.any():
                holding_anchor = holding_anchor | anc_settled
            off_anchor_zone = is_offset_anchor_role & (site_dist <= np.float32(7.5))
            geo_elig = (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~heavily_suppressed) & (~blinded) & (~off_anchor_zone)
            if has_red_retake:
                geo_elig = geo_elig | (red_retake & (~channeling) & (~healing_pause) & (~he_dodge))
            nav_dx, nav_dy = self._blend_nav_obs_geodesic(
                nav_dx, nav_dy, nav_obs_t, go_b, site_dist, geo_elig, stalled_mask=extra_stalled
            )
            tac_slide_bias = flank_sign
        else:
            flip_sign = np.where((st_cur & np.uint8(8)) != 0, _FM1, _F1) if st_cur is not None else _F1
            tac_slide_bias = flank_sign * flip_sign
        steer_x, steer_y = _reactive_wall_avoidance(
            nav_dx,
            nav_dy,
            aim_cos,
            aim_sin,
            ray_obs,
            vx_norm=vx_norm,
            vy_norm=vy_norm,
            slide_bias=tac_slide_bias,
            extra_stalled=extra_stalled,
            nav_obs=nav_obs_t,
            vision_range=self.vision_range,
        )
        if nav_obs_t is not None:
            esc_active = (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~blinded)
            steer_x, steer_y = self._apply_nav_obs_stall_escape(
                self_obs, steer_x, steer_y, aim_cos, aim_sin, nav_obs_t,
                nav_dx, nav_dy, st_cur, esc_active, flank_sign, env_indices=idx,
            )
        move_dirs = _vector_to_move_dir(steer_x, steer_y, deadzone=0.18)
        he_dodge_move = move_dirs if he_dodge_any else None

        ev_any = enemy_vis.any_found
        if enemy_vis.all_found:
            look_ang = np.arctan2(enemy_vis.dy, enemy_vis.dx)
        else:
            has_steer = (steer_x * steer_x + steer_y * steer_y) > _STEER_MIN_D2
            if team == 1:
                if has_steer.all():
                    look_dx = steer_x
                    look_dy = steer_y
                else:
                    look_dx = np.where(has_steer, steer_x, -out_ux)
                    look_dy = np.where(has_steer, steer_y, -out_uy)
            else:
                if has_blue_post and not has_steer.all():
                    post_idle = blue_post_plant & (~has_steer)
                    look_dx = np.where(post_idle, site_dx + out_ux * _F2_5, steer_x)
                    look_dy = np.where(post_idle, site_dy + out_uy * _F2_5, steer_y)
                else:
                    look_dx = steer_x
                    look_dy = steer_y

            has_target = false_nt
            transiting = has_steer & (~holding_anchor)
            mem_any = enemy_mem.any_found
            if mem_any:
                mem_aim = _transit_cue_aim_mask(
                    enemy_mem, transiting, steer_x, steer_y, fresh_age_lim=0.15
                )
                if mem_aim.any():
                    look_dx = np.where(mem_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(mem_aim, enemy_mem.dy, look_dy)
                    has_target = mem_aim
            if ping_any:
                ping_aim = _transit_cue_aim_mask(ping, transiting, steer_x, steer_y)
                if ping_aim.any():
                    look_dx = np.where(ping_aim, ping.dx, look_dx)
                    look_dy = np.where(ping_aim, ping.dy, look_dy)
                    has_target = has_target | ping_aim
            if sound.any_found:
                snd_aim = _sound_aim_mask(sound, transiting, steer_x, steer_y)
                if snd_aim.any():
                    look_dx = np.where(snd_aim, sound.dx, look_dx)
                    look_dy = np.where(snd_aim, sound.dy, look_dy)
                    has_target = has_target | snd_aim
            if mem_any:
                smoker_pin_aim = (
                    has_carbine
                    & (~enemy_vis.found)
                    & enemy_mem.found
                    & (enemy_mem.attr15 < SMOKER_SUPPRESS_MEM_MAX_AGE)
                    & (enemy_mem.dist <= CARBINE_FIRE_RANGE)
                )
                if smoker_pin_aim.any():
                    look_dx = np.where(smoker_pin_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(smoker_pin_aim, enemy_mem.dy, look_dy)
            if ev_any:
                look_dx = np.where(enemy_vis.found, enemy_vis.dx, look_dx)
                look_dy = np.where(enemy_vis.found, enemy_vis.dy, look_dy)
                has_target = has_target | enemy_vis.found
            valid_look = has_target | has_steer
            if holding_anchor.any():
                valid_look = valid_look | holding_anchor
            if valid_look.all():
                look_ang = np.arctan2(look_dy, look_dx)
            else:
                look_ang = np.where(
                    valid_look,
                    np.arctan2(look_dy, look_dx),
                    aim_rad + _F025 * slot_alt,
                )

        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            look_ang = _apply_he_dodge_look(
                look_ang, he_dodge, steer_x, steer_y, he_dodge_move, he_away_x, he_away_y
            )
        aim_err = _wrap_angle(look_ang - aim_rad)
        aim_deltas = _select_aim_idx(aim_err, fine_aim=self.fine_aim)
        aim_table = AIM_DELTAS_FINE_RAD if self.fine_aim else AIM_DELTAS_RAD
        post_aim_rad = _wrap_angle(aim_rad + aim_table[aim_deltas])
        post_aim_err = _wrap_angle(look_ang - post_aim_rad)

        bl_any = bool(blinded.any())
        smoke_ready_any = bool(smoke_ready.any())
        if smoke_ready_any:
            no_nearby_smoke = ((~smoke_tok.found) | (smoke_tok.dist > _F6_5)) if smoke_any else None
            # Smoker smoke trigger
            sm_base = is_smoker & smoke_ready & (~all_enemies_dead)
            if bl_any:
                sm_base = sm_base & (~blinded)
            if no_nearby_smoke is not None:
                sm_base = sm_base & no_nearby_smoke
            if sm_base.any():
                sm_trig = false_nt
                if ev_any:
                    ev_smoke = enemy_vis.found & (enemy_vis.dist > _F5)
                    if has_blue_post:
                        ev_smoke = (~blue_post_plant) & ev_smoke
                    sm_trig = ev_smoke
                if team == 0:
                    blue_entry_smoke = (site_dist > _F5) & (site_dist < _F16)
                    if has_armed:
                        blue_entry_smoke = (~any_armed) & blue_entry_smoke
                    sm_trig = sm_trig | blue_entry_smoke
                    if has_blue_post:
                        post_contact = false_nt
                        if ev_any:
                            post_contact = enemy_vis.found & (enemy_vis.dist > _F5_5)
                        if sound.any_found:
                            post_contact = post_contact | (sound.found & (sound.dist < _F15))
                        if enemy_mem.any_found:
                            post_contact = post_contact | (enemy_mem.found & (enemy_mem.dist < _F14))
                        blue_post_denial_smoke = (
                            blue_post_plant
                            & (site_dist <= _F9)
                            & (~defuse_contest)
                            & post_contact
                        )
                        sm_trig = sm_trig | blue_post_denial_smoke
                elif has_red_retake:
                    sm_trig = sm_trig | (red_retake & (site_dist > _F3) & (site_dist < _F12))
                smoker_wants_smoke = sm_base & sm_trig
            else:
                smoker_wants_smoke = false_nt

            scout_util = _scout_utility_mask(
                self_obs,
                is_scout,
                smoke_ready,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                all_enemies_dead,
                team,
                go_b,
                site_dx,
                site_dy,
                site_dist,
                any_armed,
                enemy_vis,
                enemy_mem,
                sound,
                aim_rad,
                post_aim_rad,
                ray_obs,
                tok_idx,
                enemy_vis_raw=enemy_vis_raw,
                no_nearby_smoke=no_nearby_smoke,
                allow_emergency_smoke=True,
                block_smoke_while_channeling=False,
                vision_range=self.vision_range,
            )

            breacher_flash = _breacher_flashbang_mask(
                is_breacher,
                smoke_ready,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                all_enemies_dead,
                team,
                time_norm,
                site_dx,
                site_dy,
                site_dist,
                enemy_vis,
                enemy_mem,
                sound,
                post_aim_rad,
                tok_idx,
                any_armed=any_armed,
                flash_safety=c_flash,
            )
            want_util = smoker_wants_smoke
            if scout_util.any():
                want_util = want_util | scout_util
            if breacher_flash.any():
                want_util = want_util | breacher_flash
        else:
            want_util = false_nt

        shield_lead = _breacher_shield_lead_mask(
            is_breacher,
            has_shotgun,
            shield_hp_norm,
            is_reloading,
            blinded,
            channeling,
            red_retake,
            team,
            site_dist,
            enemy_vis,
            enemy_mem,
        )
        sl_any = bool(shield_lead.any())

        abs_post_err = np.abs(post_aim_err) if ev_any else None

        new_contact_gate, prox_radio = self._update_new_contact_ping_gate(
            enemy_vis, tok_idx, time_norm, obs.rule_card, env_indices=idx
        )
        if ev_any and ping_ready.any():
            ping_base = enemy_vis.found & ping_ready & new_contact_gate & (abs_post_err <= _DEG_15)
            if bl_any:
                ping_base = ping_base & (~blinded)
            if has_red_retake:
                ping_base = ping_base & (~red_retake)
            scout_wants_ping = ping_base & is_scout & (enemy_vis.dist > _F7)
            if team == 1:
                red_callout_ping = ping_base & (~is_scout)
                if sl_any:
                    red_callout_ping = red_callout_ping & (~shield_lead)
            else:
                red_callout_ping = false_nt
        else:
            scout_wants_ping = false_nt
            red_callout_ping = false_nt

        if ev_any:
            ally_blocking = tok_idx.ally_in_line_of_fire(enemy_vis.found, enemy_vis.dist)
            base_can_fire = (
                enemy_vis.found
                & fire_ready
                & (~ally_blocking)
                & (abs_post_err <= _DEG_10)
            )
        else:
            base_can_fire = false_nt
        keep_advancing = (
            (red_retake & (~channeling) & (site_dist > _F5) & (enemy_vis.dist > _F12))
            if (has_red_retake and ev_any)
            else None
        )
        move_dirs, can_fire = _apply_weapon_combat_discipline(
            move_dirs,
            enemy_vis,
            vx_norm,
            vy_norm,
            spread_norm,
            is_reloading,
            has_shotgun,
            has_carbine,
            has_dmr,
            base_can_fire,
            heavily_suppressed=heavily_suppressed,
            blinded=blinded if bl_any else None,
            keep_advancing=keep_advancing,
            breacher_fire_range=breacher_fire_range,
        )
        smoker_suppress_fire = _smoker_suppressive_burst_mask(
            has_carbine & (~blinded) if bl_any else has_carbine,
            is_reloading,
            ammo_norm,
            fire_ready,
            enemy_vis,
            enemy_mem,
            ray_obs,
            tok_idx,
            post_aim_err,
            vision_range=self.vision_range,
        )
        door_breach_fire = _breacher_door_breach_mask(
            has_shotgun,
            fire_ready,
            is_reloading,
            blinded,
            channeling,
            ammo_norm,
            enemy_vis,
            ray_obs,
            tok_idx,
            extra_stalled,
            vision_range=self.vision_range,
        )
        if smoker_suppress_fire.any():
            can_fire = can_fire | smoker_suppress_fire
        if door_breach_fire.any():
            can_fire = can_fire | door_breach_fire

        sprint_elig = move_dirs > _U8_0
        if bl_any:
            sprint_elig = sprint_elig & (~blinded)
        if healing_pause.any():
            sprint_elig = sprint_elig & (~healing_pause)
        if sl_any:
            sprint_elig = sprint_elig & (~shield_lead)

        if c_aggr <= -0.25:
            sprint_cond = heavily_suppressed & (stamina > _F015)
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (~channeling) & (stamina > _F005) & (~can_fire))
            if has_defuse_contest:
                sprint_cond = sprint_cond | (defuse_contest & (site_dist > _F2) & (~can_fire) & (stamina > _F005))
            want_sprint = sprint_elig & sprint_cond
        elif c_aggr >= 0.25:
            tac_stam = np.float32(max(0.06, 0.20 - 0.14 * c_aggr))
            sc_dist = np.float32(max(2.0, 5.0 - 2.5 * c_aggr))
            sq_dist = np.float32(max(2.5, 7.0 - 4.0 * c_aggr))
            sc_push = is_scout & (site_dist > sc_dist)
            if has_blue_post:
                sc_push = sc_push & (~blue_post_plant)
            aggr_engage = (
                ((~enemy_vis.found) & (sc_push | (site_dist > sq_dist)))
                | breacher_closing
                | swing_suppressed
            )
            if c_aggr >= 0.5:
                aggr_engage = aggr_engage | (enemy_vis.found & (~can_fire) & (~has_dmr))
            sprint_cond = (stamina > tac_stam) & aggr_engage
            if has_red_ping_rot:
                sprint_cond = sprint_cond | (red_ping_rotate & (stamina > _F012))
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (~channeling) & (stamina > _F005) & (~can_fire))
            if has_defuse_contest:
                sprint_cond = sprint_cond | (defuse_contest & (site_dist > _F2) & (~can_fire) & (stamina > _F005))
            want_sprint = sprint_elig & sprint_cond
        else:
            if enemy_vis.all_found:
                engage_mask = breacher_closing
            else:
                sc_push = is_scout & (site_dist > _F5)
                if has_blue_post:
                    sc_push = sc_push & (~blue_post_plant)
                engage_mask = (~enemy_vis.found) & (sc_push | (site_dist > _F7))
                if breacher_closing.any():
                    engage_mask = engage_mask | breacher_closing
            if swing_suppressed.any():
                engage_mask = engage_mask | swing_suppressed
            sprint_cond = (stamina > _F02) & engage_mask
            if has_red_ping_rot:
                sprint_cond = sprint_cond | (red_ping_rotate & (stamina > _F025))
            if has_red_retake:
                sprint_cond = sprint_cond | (red_retake & (~channeling) & (stamina > _F005) & (~can_fire))
            if has_defuse_contest:
                sprint_cond = sprint_cond | (defuse_contest & (site_dist > _F2) & (~can_fire) & (stamina > _F005))
            want_sprint = sprint_elig & sprint_cond
        if nav_obs_t is not None:
            move_dirs, want_sprint = self._apply_nav_obs_breach_or_vault(
                nav_obs_t, steer_x, steer_y, nav_dx, nav_dy, aim_cos, aim_sin, stamina, st_cur, can_fire,
                move_dirs, want_sprint, (~blinded if bl_any else True) & (~healing_pause),
                env_indices=idx,
            )
        # RFC #188 M1: a weapon-ready lock (so[58] under TS_RULE_DYNAMIC_MOVEMENT: gun_ready_cd / 8, or the pending
        # sprint-out lock while sprinting) must never re-trigger a sprint while an enemy is visible, or the bot loops
        # sprint -> sprint_out -> sprint; a sprinting bot that sees an enemy therefore drops to a walk.
        if ev_any and self_obs.shape[-1] > OBS_GUN_READY:
            gun_locked = self_obs[..., OBS_GUN_READY] > _F0
            if gun_locked.any():
                want_sprint = want_sprint & (~(gun_locked & enemy_vis.found))

        if team == 1 and red_callout_ping.any():
            want_ping = scout_wants_ping | (
                red_callout_ping & ((~can_fire) | (enemy_vis.dist > _F13))
            )
        else:
            want_ping = scout_wants_ping
        if want_ping.any() and ev_any:
            close_duel = can_fire & (enemy_vis.dist < _F12) & (~prox_radio)
            want_ping = want_ping & (~close_duel)
        if he_dodge_any and want_ping.any():
            want_ping = want_ping & (~he_dodge)
        if want_ping.any():
            self._consume_fresh_ping_grace(want_ping, env_indices=idx)

        # A3: Cover-brace micro-step — hold braced cover position while exchanging fire
        crouched_cover = (self_obs[..., 36] >= _F05) if self_obs.shape[-1] > 36 else false_nt
        brace_hold = false_nt
        if can_fire.any() and crouched_cover.any():
            brace_hold = can_fire & crouched_cover & (~heavily_suppressed)
            if keep_advancing is not None:
                brace_hold = brace_hold & (~keep_advancing)
            if bl_any:
                brace_hold = brace_hold & (~blinded)
            if sl_any:
                brace_hold = brace_hold & (~shield_lead)
            if brace_hold.any():
                move_dirs = np.where(brace_hold, _U8_0, move_dirs)
                want_sprint = want_sprint & (~brace_hold)

        if want_sprint.any():
            stance_acts = np.where(want_sprint, ACT_SPRINT, ACT_WALK)
        else:
            stance_acts = np.zeros((n_envs, team_size), dtype=np.uint8)
        if can_fire.any():
            stance_acts[can_fire] = ACT_FIRE
        if want_ping.any():
            stance_acts[want_ping] = ACT_PING
        if want_util.any():
            stance_acts[want_util] = ACT_UTIL
        if cqb_active:
            move_dirs, stance_acts = _apply_ammo_cqb_decisions(
                self_obs,
                move_dirs,
                stance_acts,
                enemy_vis,
                post_aim_err,
                fire_ready,
                is_reloading,
                ammo_norm,
                blinded,
                channeling,
                has_shotgun,
                he_dodge,
                smoker_suppress_fire,
                base_can_fire,
                want_sprint,
                nav_obs=(
                    nav_obs_t
                    if nav_obs_t is not None
                    else (
                        self._extract_team_nav_obs(obs, team, team_size)
                        if enemy_vis.any_found
                        else None
                    )
                ),
                aim_cos=aim_cos,
                aim_sin=aim_sin,
            )
        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            move_dirs, stance_acts = _apply_he_dodge_action(
                move_dirs, stance_acts, he_dodge, he_dodge_move, he_away_x, he_away_y
            )
        if self.dynamic_movement:
            stance_acts = _apply_dyn_evade(
                self_obs,
                move_dirs,
                stance_acts,
                alive,
                he_dodge=he_dodge if he_dodge_any else None,
                enemy_vis=enemy_vis,
                is_breacher=is_breacher,
                nav_ahead=_dyn_nav_ahead(nav_obs_t, steer_x, steer_y, aim_cos, aim_sin),
                stall_ticks=st_cur,
            )

        m_out, a_out, s_out = self._sanitize_actions(move_dirs, aim_deltas, stance_acts, alive)
        m_out, a_out, s_out = self._apply_team_comms_listen_and_talk(
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            aim_deltas=a_out,
            stance_acts=s_out,
            enemy_vis=enemy_vis,
            he_dodge=he_dodge,
            channeling=channeling,
            env_indices=idx,
        )
        self._decide_bot_posture(
            archetype="tactical",
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            stance_acts=s_out,
            is_breacher=is_breacher,
            is_smoker=is_smoker,
            is_scout=is_scout,
            has_shotgun=has_shotgun,
            has_carbine=has_carbine,
            has_dmr=has_dmr,
            is_reloading=is_reloading,
            enemy_vis=enemy_vis,
            enemy_mem=enemy_mem,
            he_dodge=he_dodge,
            channeling=channeling,
            at_anchor=holding_anchor,
            brace_hold=brace_hold,
            site_dist=site_dist,
            rotate_mask=red_ping_rotate | defuse_contest,
            env_indices=idx,
        )
        return m_out, a_out, s_out


class AdaptiveCounterBot(ScriptedSquadBot):
    """Reactive, deceptive, strictly Honest-View scripted opponent (Tier 3B).

    Unlike static site-committing bots, ``AdaptiveCounterBot`` mixes five per-round
    tactical plans (fake-A-pivot-B, fake-B-pivot-A, fast-split A/B, and slow default
    probe-to-weak-site) on Offense, and uses anchor+flex sound/ping-reactive rotation
    with multi-angle post-plant retake pinches on Defense.

    All state is strictly decentralized per agent (``[N, T]``) and derived solely from
    each agent's Honest-View ``BatchObs`` (zero ``global_state`` access).
    """

    name = "adaptive"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )
        self._plan: np.ndarray | None = None
        self._contact_site: np.ndarray | None = None
        self._contact_ttl: np.ndarray | None = None
        self._contact_last_time: np.ndarray | None = None

    def reset(self, n_envs: int | None = None, team_size: int | None = None) -> None:
        super().reset(n_envs=n_envs, team_size=team_size)
        if n_envs is not None and n_envs > 0:
            self._plan = self.rng.integers(0, 5, size=int(n_envs), dtype=np.uint8)
        else:
            self._plan = None
        self._contact_site = None
        self._contact_ttl = None
        self._contact_last_time = None

    def reset_envs(self, done_mask: np.ndarray) -> None:
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        prev_plan_ok = self._plan is not None and self._plan.shape[0] == done.shape[0]
        was_uninit = self._round_site_pref is None or self._round_site_pref.shape[0] != done.shape[0]
        super().reset_envs(done)
        if was_uninit:
            # super().reset_envs already called self.reset(n_envs=done.shape[0]).
            return
        if not prev_plan_ok or self._plan is None or self._plan.shape[0] != done.shape[0]:
            self._plan = self.rng.integers(0, 5, size=done.shape[0], dtype=np.uint8)
            self._contact_site = None
            self._contact_ttl = None
            self._contact_last_time = None
            return
        k = int(done.sum())
        if k > 0:
            self._plan[done] = self.rng.integers(0, 5, size=k, dtype=np.uint8)
            if self._contact_site is not None and self._contact_site.shape[0] == done.shape[0]:
                self._contact_site[done] = -1
            if self._contact_ttl is not None and self._contact_ttl.shape[0] == done.shape[0]:
                self._contact_ttl[done] = 0
            if self._contact_last_time is not None and self._contact_last_time.shape[0] == done.shape[0]:
                self._contact_last_time[done] = _FM1

    def _resolve_adaptive_state(
        self,
        n_batch: int,
        team_size: int,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(plan[n_batch], contact_site[n_batch, T], contact_ttl[n_batch, T], last_t[n_batch, T])``."""
        if n_batch == 0:
            return (
                np.empty((0,), dtype=np.uint8),
                np.empty((0, team_size), dtype=np.int8),
                np.empty((0, team_size), dtype=np.uint8),
                np.empty((0, team_size), dtype=np.float32),
            )
        if env_indices is None:
            if self._plan is None or self._plan.shape[0] != n_batch:
                self._plan = self.rng.integers(0, 5, size=n_batch, dtype=np.uint8)
            if (
                self._contact_site is None
                or self._contact_site.shape != (n_batch, team_size)
                or self._contact_ttl is None
                or self._contact_last_time is None
            ):
                self._contact_site = np.full((n_batch, team_size), -1, dtype=np.int8)
                self._contact_ttl = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._contact_last_time = np.full((n_batch, team_size), _FM1, dtype=np.float32)
            return self._plan, self._contact_site, self._contact_ttl, self._contact_last_time

        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._plan.shape[0] if self._plan is not None else 0,
            int(idx.max()) + 1 if idx.size > 0 else 0,
        )
        if self._plan is None or self._plan.shape[0] < n_full:
            new_plan = self.rng.integers(0, 5, size=n_full, dtype=np.uint8)
            if self._plan is not None:
                new_plan[: self._plan.shape[0]] = self._plan
            self._plan = new_plan
        if (
            self._contact_site is None
            or self._contact_site.shape[0] < n_full
            or self._contact_site.shape[1] != team_size
            or self._contact_ttl is None
            or self._contact_last_time is None
        ):
            new_cs = np.full((n_full, team_size), -1, dtype=np.int8)
            new_ct = np.zeros((n_full, team_size), dtype=np.uint8)
            new_lt = np.full((n_full, team_size), _FM1, dtype=np.float32)
            if self._contact_site is not None and self._contact_site.shape[1] == team_size:
                m = min(self._contact_site.shape[0], n_full)
                new_cs[:m] = self._contact_site[:m]
                new_ct[:m] = self._contact_ttl[:m]
                new_lt[:m] = self._contact_last_time[:m]
            self._contact_site = new_cs
            self._contact_ttl = new_ct
            self._contact_last_time = new_lt
        return self._plan[idx], self._contact_site[idx], self._contact_ttl[idx], self._contact_last_time[idx]

    def act_batch(
        self,
        obs: BatchObs,
        team: int,
        team_size: int = 5,
        env_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self_obs, ray_obs, tokens, token_mask = self._slice_team_obs(obs, team, team_size)
        n_envs = self_obs.shape[0]
        round_site_pref, env_flank_sign, idx = self._resolve_round_state(n_envs, env_indices)
        if n_envs == 0:
            self.last_postures = np.zeros((0, team_size), dtype=np.uint8)
            return (
                np.zeros((0, team_size), dtype=np.uint8),
                np.full((0, team_size), AIM_CENTER_IDX, dtype=np.uint8),
                np.zeros((0, team_size), dtype=np.uint8),
            )
        plan, c_site, c_ttl, c_last_t = self._resolve_adaptive_state(n_envs, team_size, idx)

        (
            slots_i,
            slot_alt,
            fb_b,
            fb_sm,
            fb_sc,
            _hold_arc_cos,
            _hold_arc_sin,
            tac_arc_cos,
            tac_arc_sin,
            sc_dir,
            sm_even,
            slot_frac,
        ) = _get_team_static(team_size)
        false_nt = _get_false_mask(n_envs, team_size)

        alive = self_obs[..., OBS_ALIVE] > _F05
        aim_cos = self_obs[..., OBS_AIM_COS]
        aim_sin = self_obs[..., OBS_AIM_SIN]
        aim_rad = np.arctan2(aim_sin, aim_cos)
        vx_norm = self_obs[..., OBS_VX]
        vy_norm = self_obs[..., OBS_VY]
        hp = self_obs[..., OBS_HP]
        stamina = self_obs[..., OBS_STAMINA]
        fire_ready = self_obs[..., OBS_FIRE_CD] <= _F001
        smoke_ready = (self_obs[..., OBS_SMOKES] >= _F025) & (self_obs[..., OBS_SMOKE_CD] <= _F001)
        ping_ready = self_obs[..., OBS_PING_CD] <= _F001
        time_norm = self_obs[..., OBS_TIME]
        fuse_norm = self_obs[..., OBS_FUSE]

        ammo_norm, _reload_norm, spread_norm, is_reloading, suppression = _extract_weapon_state(
            self_obs
        )
        has_c3 = self_obs.shape[-1] > OBS_NEARBY_DROP
        blind_norm = self_obs[..., OBS_BLIND] if has_c3 else None
        blinded_raw = (blind_norm > BLIND_EVADE_THRESH) if blind_norm is not None else false_nt
        med_ready = (self_obs[..., OBS_MED_POOL] > _F003) if has_c3 else false_nt
        shield_hp_norm = (
            self_obs[..., OBS_SHIELD_HP] if self_obs.shape[-1] > OBS_SHIELD_UP else None
        )

        is_breacher = self_obs[..., OBS_ROLE_BREACHER] > _F05
        is_smoker = self_obs[..., OBS_ROLE_SMOKER] > _F05
        is_scout = self_obs[..., OBS_ROLE_SCOUT] > _F05
        has_role = is_breacher | is_smoker | is_scout
        if not has_role.all():
            is_breacher = np.where(has_role, is_breacher, fb_b)
            is_smoker = np.where(has_role, is_smoker, fb_sm)
            is_scout = np.where(has_role, is_scout, fb_sc)
        if has_c3:
            has_shotgun = self_obs[..., OBS_WEAPON_SHOTGUN] > _F05
            has_carbine = self_obs[..., OBS_WEAPON_CARBINE] > _F05
            has_dmr = self_obs[..., OBS_WEAPON_DMR] > _F05
            has_wep = has_shotgun | has_carbine | has_dmr
            if not has_wep.all():
                has_shotgun = np.where(has_wep, has_shotgun, is_breacher)
                has_carbine = np.where(has_wep, has_carbine, is_smoker)
                has_dmr = np.where(has_wep, has_dmr, is_scout)
        else:
            has_shotgun = is_breacher
            has_carbine = is_smoker
            has_dmr = is_scout

        site_a_dx = self_obs[..., OBS_SITE_A_DX] * _MAP_W_F
        site_a_dy = self_obs[..., OBS_SITE_A_DY] * _MAP_H_F
        site_b_dx = self_obs[..., OBS_SITE_B_DX] * _MAP_W_F
        site_b_dy = self_obs[..., OBS_SITE_B_DY] * _MAP_H_F
        armed_a = self_obs[..., OBS_ARMED_A] > _F05
        armed_b = self_obs[..., OBS_ARMED_B] > _F05
        any_armed = armed_a | armed_b
        has_armed = bool(any_armed.any())
        defuse_prog = self_obs[..., OBS_DEFUSE_PROG]
        all_enemies_dead = self_obs[..., OBS_ENEMY_ALIVE] <= _F001

        red_retake = any_armed if (team == 1 and has_armed) else false_nt
        has_red_retake = bool(red_retake.any())
        blue_post_plant = any_armed if (team == 0 and has_armed) else false_nt
        has_blue_post = bool(blue_post_plant.any())
        defuse_contest = (
            blue_post_plant & (defuse_prog > _F001) if has_blue_post else false_nt
        )
        has_defuse_contest = bool(defuse_contest.any())

        cqb_active = self.ammo_cqb and self_obs.shape[-1] >= 56
        tok_idx = _TokenIndex(tokens, token_mask)
        enemy_vis_raw = tok_idx.nearest(TOK_ENEMY_VIS, include_vis_attrs=True)
        if enemy_vis_raw.found.any():
            enemy_vis_supp = tok_idx.nearest_suppressed_enemy(
                float(ENEMY_SUPPRESSED_THRESH), include_vis_attrs=True
            )
            if enemy_vis_supp.found.any():
                enemy_vis, swing_suppressed = _select_priority_enemy(
                    enemy_vis_raw, enemy_vis_supp, has_shotgun | has_dmr
                )
            else:
                enemy_vis = enemy_vis_raw
                swing_suppressed = false_nt
        else:
            enemy_vis = enemy_vis_raw
            swing_suppressed = false_nt
        enemy_mem = tok_idx.nearest(TOK_ENEMY_MEM)
        smoke_tok = tok_idx.nearest(TOK_SMOKE)
        sound = tok_idx.nearest_threat_sound()
        ping = tok_idx.nearest(TOK_PING)

        # Update strictly per-agent decentralized Honest-View contact memory (site A=0, site B=1).
        time_advanced = time_norm > (c_last_t + _F1E_6)
        reset_ep = time_norm < (c_last_t - _F1E_6)
        if reset_ep.any():
            c_site = np.where(reset_ep, np.int8(-1), c_site)
            c_ttl = np.where(reset_ep, _U8_0, c_ttl)
        if time_advanced.any():
            c_ttl = np.where(time_advanced & (c_ttl > _U8_0), c_ttl - _U8_1, c_ttl)
            c_site = np.where(c_ttl == _U8_0, np.int8(-1), c_site)

        # Determine site closest to high-confidence Honest-View intel cue (vis > ping > close sound < 14m).
        has_cue = false_nt
        cue_dx = np.zeros((n_envs, team_size), dtype=np.float32)
        cue_dy = np.zeros((n_envs, team_size), dtype=np.float32)
        if sound.any_found:
            snd_close = sound.found & (sound.dist < np.float32(14.0))
            if snd_close.any():
                cue_dx = np.where(snd_close, sound.dx, cue_dx)
                cue_dy = np.where(snd_close, sound.dy, cue_dy)
                has_cue = snd_close
        if ping.any_found:
            cue_dx = np.where(ping.found, ping.dx, cue_dx)
            cue_dy = np.where(ping.found, ping.dy, cue_dy)
            has_cue = has_cue | ping.found
        if enemy_vis.any_found:
            cue_dx = np.where(enemy_vis.found, enemy_vis.dx, cue_dx)
            cue_dy = np.where(enemy_vis.found, enemy_vis.dy, cue_dy)
            has_cue = has_cue | enemy_vis.found

        if has_cue.any():
            ca_dx = cue_dx - site_a_dx
            ca_dy = cue_dy - site_a_dy
            cb_dx = cue_dx - site_b_dx
            cb_dy = cue_dy - site_b_dy
            cue_is_b = (cb_dx * cb_dx + cb_dy * cb_dy) < (ca_dx * ca_dx + ca_dy * ca_dy)
            c_site = np.where(has_cue, np.where(cue_is_b, np.int8(1), np.int8(0)), c_site)
            c_ttl = np.where(has_cue, np.uint8(50), c_ttl)

        upd_t = time_advanced | reset_ep | (c_last_t < _F0)
        new_last_t = np.where(upd_t, time_norm, c_last_t)
        assert self._contact_site is not None and self._contact_ttl is not None and self._contact_last_time is not None
        if idx is None:
            self._contact_site = c_site
            self._contact_ttl = c_ttl
            self._contact_last_time = new_last_t
        else:
            self._contact_site[idx] = c_site
            self._contact_ttl[idx] = c_ttl
            self._contact_last_time[idx] = new_last_t

        c_aggr = self._coach_axes["aggression"]
        c_flank_b = self._coach_axes["flank_b"]
        c_flash = self._coach_axes["flash_safety"]
        c_cohesion = self._coach_axes["cohesion"]
        flank_sign = env_flank_sign[:, None] * slot_alt
        ping_any = ping.any_found
        plan_2d = plan[:, None]

        # ---- Tactical site assignment (go_b) ----
        is_decoy_probe = false_nt
        extra_def_ping = false_nt
        if team == 1:
            base_go_b, extra_def_ping = self._assign_defense_sites(
                n_envs=n_envs,
                team_size=team_size,
                slots_i=slots_i,
                round_site_pref=round_site_pref,
                c_flank_b=c_flank_b,
                c_site=c_site,
                ping=ping,
                tok_idx=tok_idx,
                site_a_dx=site_a_dx,
                site_a_dy=site_a_dy,
                site_b_dx=site_b_dx,
                site_b_dy=site_b_dy,
                armed_a=armed_a,
                armed_b=armed_b,
                time_norm=time_norm,
                env_indices=idx,
            )
            go_b = np.where(armed_a, False, np.where(armed_b, True, base_go_b)) if has_armed else base_go_b
        else:
            base_go_b, is_decoy_probe = self._assign_offense_sites(
                n_envs=n_envs,
                team_size=team_size,
                slots_i=slots_i,
                round_site_pref=round_site_pref,
                plan_2d=plan_2d,
                c_flank_b=c_flank_b,
                c_site=c_site,
                is_scout=is_scout,
                any_armed=any_armed,
                site_a_dx=site_a_dx,
                site_a_dy=site_a_dy,
                site_b_dx=site_b_dx,
                site_b_dy=site_b_dy,
                time_norm=time_norm,
                false_nt=false_nt,
            )
            go_b = np.where(armed_a, False, np.where(armed_b, True, base_go_b)) if has_armed else base_go_b

        site_dx = np.where(go_b, site_b_dx, site_a_dx)
        site_dy = np.where(go_b, site_b_dy, site_a_dy)
        site_dist = np.sqrt(site_dx * site_dx + site_dy * site_dy)
        smoke_any = smoke_tok.any_found

        _sa_x = self_obs[..., OBS_X] * _MAP_W_F + site_a_dx
        _sa_y = self_obs[..., OBS_Y] * _MAP_H_F + site_a_dy
        _sb_x = self_obs[..., OBS_X] * _MAP_W_F + site_b_dx
        _sb_y = self_obs[..., OBS_Y] * _MAP_H_F + site_b_dy
        _is_lg = np.maximum(np.maximum(_sa_x, _sb_x), np.maximum(_sa_y, _sb_y)) > _MAP_W_F
        _ctr_x = np.where(_is_lg, np.float32(0.5) * (_sa_x + _sb_x), np.float32(32.0))
        _ctr_y = np.where(_is_lg, np.float32(0.5) * (_sa_y + _sb_y), np.float32(32.0))
        out_x = (self_obs[..., OBS_X] * _MAP_W_F + site_dx) - _ctr_x
        out_y = (self_obs[..., OBS_Y] * _MAP_H_F + site_dy) - _ctr_y
        out_len = np.hypot(out_x, out_y)
        inv_out = _F1 / np.maximum(out_len, _F1E_3)
        out_ux = np.where(out_len > _F1, out_x * inv_out, _F1)
        out_uy = np.where(out_len > _F1, out_y * inv_out, _F0)

        inv_sd = _F1 / np.maximum(site_dist, _F1E_3)
        site_dir_x = site_dx * inv_sd
        site_dir_y = site_dy * inv_sd
        perp_dot = (-site_dir_y) * (-out_x) + site_dir_x * (-out_y)
        mid_sign = np.where(perp_dot >= _F0, _F1, _FM1)
        perp_mid_x = -site_dir_y * mid_sign
        perp_mid_y = site_dir_x * mid_sign

        if team == 1:
            anchor_r, arc_cos, arc_sin = self._defense_anchor_geometry(
                tac_arc_cos, tac_arc_sin, c_cohesion
            )
            anc_dx = site_dx + (out_ux * arc_cos - out_uy * arc_sin) * anchor_r
            anc_dy = site_dy + (out_uy * arc_cos + out_ux * arc_sin) * anchor_r
            at_pre_anchor = (anc_dx * anc_dx + anc_dy * anc_dy) < _HOLD_ANCHOR_R2
            pre_nav_dx = np.where(at_pre_anchor, _F0, anc_dx) if at_pre_anchor.any() else anc_dx
            pre_nav_dy = np.where(at_pre_anchor, _F0, anc_dy) if at_pre_anchor.any() else anc_dy

            red_fast_rotate = (~red_retake) & (c_site >= 0) & (~at_pre_anchor) & (site_dist > _F7)
            has_red_fast_rot = bool(red_fast_rotate.any())

            if has_red_retake:
                in_armed_site = red_retake & (site_dist < DEFUSE_CHANNEL_RADIUS)
                # Subtle Scout retake pinch only while fuse has plenty of margin (>35%) & far (>10m)
                retake_pinch = (
                    red_retake
                    & is_scout
                    & (fuse_norm > np.float32(0.35))
                    & (site_dist > _F10)
                )
                pinch_off = np.where(retake_pinch, slot_alt * _F3, _F0)
                retake_dx = np.where(in_armed_site, _F0, site_dx + perp_mid_x * pinch_off)
                retake_dy = np.where(in_armed_site, _F0, site_dy + perp_mid_y * pinch_off)
                nav_dx = np.where(red_retake, retake_dx, pre_nav_dx)
                nav_dy = np.where(red_retake, retake_dy, pre_nav_dy)
                channeling = in_armed_site
                holding_anchor = (~red_retake) & at_pre_anchor
            else:
                nav_dx = pre_nav_dx
                nav_dy = pre_nav_dy
                channeling = false_nt
                holding_anchor = at_pre_anchor
        else:
            sc_off = np.where(site_dist > _F11, _F10_5, _F3_8) * sc_dir
            b_off = np.where(site_dist > _F7, -mid_sign * _F2 * slot_alt, _F0)
            sm_off = np.where(
                sm_even,
                np.where(site_dist > _F8, _FM3_5, _FM2_6),
                np.where(site_dist > _F10, _F8, _F3_5),
            )
            role_off = np.where(is_scout, sc_off, np.where(is_smoker, sm_off, b_off))
            if c_cohesion >= 0.25:
                role_off = role_off * np.float32(max(0.35, 1.0 - 0.55 * c_cohesion))
            elif c_cohesion <= -0.25:
                role_off = role_off * np.float32(1.0 + 0.55 * (-c_cohesion))
            pre_nav_dx = site_dx + perp_mid_x * role_off
            pre_nav_dy = site_dy + perp_mid_y * role_off

            if smoke_any:
                use_smoke_cover = (
                    (~is_scout)
                    & (~is_smoker)
                    & smoke_tok.found
                    & (smoke_tok.dist < _F10)
                    & (site_dist > _F4)
                    & ((smoke_tok.dx * site_dir_x + smoke_tok.dy * site_dir_y) > _F0)
                )
                if use_smoke_cover.any():
                    pre_nav_dx = np.where(
                        use_smoke_cover, _F055 * site_dx + _F045 * smoke_tok.dx, pre_nav_dx
                    )
                    pre_nav_dy = np.where(
                        use_smoke_cover, _F055 * site_dy + _F045 * smoke_tok.dy, pre_nav_dy
                    )

            # Fallback planter when site is clear and no ally is closer
            close_for_fallback = (~is_breacher) & (site_dist < _F6_5) & (~is_decoy_probe)
            if has_armed:
                close_for_fallback = close_for_fallback & (~any_armed)
            if close_for_fallback.any():
                need_fb = (
                    close_for_fallback
                    & (~enemy_vis.found)
                    & (~is_reloading)
                    & (~blinded_raw)
                    & (suppression <= SUPPRESSION_EVADE_THRESH)
                )
                if need_fb.any():
                    ally_closer = tok_idx.ally_closer_to_point(
                        site_dx, site_dy, site_dist, max_dist=5.0, margin=0.20
                    )
                    fallback_step_in = need_fb & (~ally_closer)
                    if fallback_step_in.any():
                        pre_nav_dx = np.where(fallback_step_in, site_dx, pre_nav_dx)
                        pre_nav_dy = np.where(fallback_step_in, site_dy, pre_nav_dy)
                else:
                    fallback_step_in = false_nt
            else:
                fallback_step_in = false_nt

            in_plant_r = site_dist < _F2_2
            if in_plant_r.any():
                channeling = (is_breacher | fallback_step_in) & in_plant_r & (~is_decoy_probe)
                if has_armed:
                    channeling = (~any_armed) & channeling
                if channeling.any():
                    pre_nav_dx = np.where(channeling, _F0, pre_nav_dx)
                    pre_nav_dy = np.where(channeling, _F0, pre_nav_dy)
            else:
                channeling = false_nt

            if has_blue_post:
                site_y_flip = np.where(armed_b, _FM1, _F1)
                post_ang = -site_y_flip * (slot_frac * _F2_1 + _F015)
                pa_c = np.cos(post_ang)
                pa_s = np.sin(post_ang)
                post_r = np.where(
                    defuse_contest,
                    _F1_5,
                    np.where(is_breacher, _F3_2, np.where(is_smoker, _F3_8, _F4_3)),
                )
                in_ux = -out_ux
                in_uy = -out_uy
                post_anc_dx = site_dx + (in_ux * pa_c - in_uy * pa_s) * post_r
                post_anc_dy = site_dy + (in_uy * pa_c + in_ux * pa_s) * post_r
                at_post_anc = (~defuse_contest) & (
                    (post_anc_dx * post_anc_dx + post_anc_dy * post_anc_dy) < _RUSH_IN_SITE_R2
                )
                post_nav_dx = np.where(at_post_anc, _F0, post_anc_dx)
                post_nav_dy = np.where(at_post_anc, _F0, post_anc_dy)
                nav_dx = np.where(blue_post_plant, post_nav_dx, pre_nav_dx)
                nav_dy = np.where(blue_post_plant, post_nav_dy, pre_nav_dy)
                holding_anchor = blue_post_plant & at_post_anc
            else:
                nav_dx = pre_nav_dx
                nav_dy = pre_nav_dy
                holding_anchor = false_nt
            red_fast_rotate = false_nt
            has_red_fast_rot = False

        if abs(c_cohesion) >= 0.25:
            nav_dx, nav_dy = self._apply_coach_cohesion_nav(
                nav_dx, nav_dy, tok_idx, c_cohesion, channeling | holding_anchor, red_retake
            )

        nav_dx, nav_dy, healing_pause = self._apply_smoker_buddy_heal_tracked(
            self_obs,
            nav_dx,
            nav_dy,
            is_smoker,
            med_ready,
            enemy_vis,
            suppression,
            blinded_raw,
            red_retake,
            channeling,
            tok_idx,
            env_indices=idx,
        )

        if has_red_retake:
            suppress_closing = red_retake & (site_dist > _F4)
        elif has_blue_post:
            suppress_closing = blue_post_plant & (
                (defuse_contest & (site_dist > _F4)) | (site_dist > _F9)
            )
        else:
            suppress_closing = None

        shield_b = is_breacher & has_shotgun & (
            (shield_hp_norm > SHIELD_LEAD_MIN_HP) if shield_hp_norm is not None else False
        )
        if has_red_retake:
            shield_b = shield_b & (~red_retake)
        breacher_fire_range = (
            np.where(shield_b, SHIELD_LETHAL_RANGE, BREACHER_FIRE_RANGE) if shield_b.any() else None
        )
        swing_arg = (
            (swing_suppressed & (~red_retake))
            if (has_red_retake and swing_suppressed.any())
            else swing_suppressed
        )
        nav_dx, nav_dy, breacher_closing, heavily_suppressed, blinded = _apply_weapon_nav_overrides(
            nav_dx,
            nav_dy,
            enemy_vis,
            has_shotgun,
            is_reloading,
            slot_alt,
            channeling,
            suppression=suppression,
            blind_norm=blind_norm,
            enemy_mem=enemy_mem,
            sound=sound,
            aim_cos=aim_cos,
            aim_sin=aim_sin,
            swing_suppressed=swing_arg,
            suppress_closing=suppress_closing,
            breacher_fire_range=breacher_fire_range,
        )

        # M8/A3 cover-seeking brace: non-shotgun operators adjacent to cover hold cover during ranged duels
        if enemy_vis.any_found and self_obs.shape[-1] > 36 and bool((self_obs[..., 36] >= _F05).any()):
            cover_brace = (
                (self_obs[..., 36] >= _F05)
                & enemy_vis.found
                & (~has_shotgun)
                & (~is_reloading)
                & (~heavily_suppressed)
                & (~blinded)
                & (~red_retake)
                & (~channeling)
                & (enemy_vis.dist >= _F5)
            )
            if cover_brace.any():
                nav_dx = np.where(cover_brace, _F0, nav_dx)
                nav_dy = np.where(cover_brace, _F0, nav_dy)

        he_warn = tok_idx.nearest_he_warning()
        nav_dx, nav_dy, he_dodge, he_away_x, he_away_y = _apply_he_dodge_nav(
            nav_dx, nav_dy, he_warn, aim_cos, aim_sin
        )
        he_dodge_any = bool(he_dodge.any())

        nav_obs_t = self._slice_team_nav_obs(obs, team, team_size)
        extra_stalled = self._detect_low_cover_stall(self_obs, nav_dx, nav_dy, env_indices=idx)
        st_cur = (
            (self._stall_ticks if idx is None else self._stall_ticks[idx])
            if self._stall_ticks is not None
            else None
        )
        if nav_obs_t is not None:
            is_offset_anchor_role = ((team == 1) & (~red_retake)) | blue_post_plant
            nav_dx, nav_dy, anc_settled = self._settle_blocked_offset_anchor(
                nav_dx, nav_dy, aim_cos, aim_sin, nav_obs_t, site_dist,
                is_offset_anchor_role & (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found),
            )
            if anc_settled.any():
                holding_anchor = holding_anchor | anc_settled
            off_anchor_zone = is_offset_anchor_role & (site_dist <= np.float32(7.5))
            geo_elig = (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~heavily_suppressed) & (~blinded) & (~off_anchor_zone)
            if has_red_retake:
                geo_elig = geo_elig | (red_retake & (~channeling) & (~healing_pause) & (~he_dodge))
            nav_dx, nav_dy = self._blend_nav_obs_geodesic(
                nav_dx, nav_dy, nav_obs_t, go_b, site_dist, geo_elig, stalled_mask=extra_stalled
            )
            tac_slide_bias = flank_sign
        else:
            flip_sign = np.where((st_cur & np.uint8(8)) != 0, _FM1, _F1) if st_cur is not None else _F1
            tac_slide_bias = flank_sign * flip_sign
        steer_x, steer_y = _reactive_wall_avoidance(
            nav_dx,
            nav_dy,
            aim_cos,
            aim_sin,
            ray_obs,
            vx_norm=vx_norm,
            vy_norm=vy_norm,
            slide_bias=tac_slide_bias,
            extra_stalled=extra_stalled,
            nav_obs=nav_obs_t,
            vision_range=self.vision_range,
        )
        if nav_obs_t is not None:
            esc_active = (~channeling) & (~holding_anchor) & (~healing_pause) & (~he_dodge) & (~enemy_vis.found) & (~blinded)
            steer_x, steer_y = self._apply_nav_obs_stall_escape(
                self_obs, steer_x, steer_y, aim_cos, aim_sin, nav_obs_t,
                nav_dx, nav_dy, st_cur, esc_active, flank_sign, env_indices=idx,
            )
        move_dirs = _vector_to_move_dir(steer_x, steer_y, deadzone=0.18)
        he_dodge_move = move_dirs if he_dodge_any else None

        ev_any = enemy_vis.any_found
        if enemy_vis.all_found:
            look_ang = np.arctan2(enemy_vis.dy, enemy_vis.dx)
        else:
            has_steer = (steer_x * steer_x + steer_y * steer_y) > _STEER_MIN_D2
            if team == 1:
                look_dx = steer_x if has_steer.all() else np.where(has_steer, steer_x, -out_ux)
                look_dy = steer_y if has_steer.all() else np.where(has_steer, steer_y, -out_uy)
            else:
                if has_blue_post and not has_steer.all():
                    post_idle = blue_post_plant & (~has_steer)
                    look_dx = np.where(post_idle, site_dx + out_ux * _F2_5, steer_x)
                    look_dy = np.where(post_idle, site_dy + out_uy * _F2_5, steer_y)
                else:
                    look_dx = steer_x
                    look_dy = steer_y
            has_target = false_nt
            transiting = has_steer & (~holding_anchor)
            mem_any = enemy_mem.any_found
            if mem_any:
                mem_aim = _transit_cue_aim_mask(
                    enemy_mem, transiting, steer_x, steer_y, fresh_age_lim=0.15
                )
                if mem_aim.any():
                    look_dx = np.where(mem_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(mem_aim, enemy_mem.dy, look_dy)
                    has_target = mem_aim
            if ping_any:
                ping_aim = _transit_cue_aim_mask(ping, transiting, steer_x, steer_y)
                if ping_aim.any():
                    look_dx = np.where(ping_aim, ping.dx, look_dx)
                    look_dy = np.where(ping_aim, ping.dy, look_dy)
                    has_target = has_target | ping_aim
            if sound.any_found:
                snd_aim = _sound_aim_mask(sound, transiting, steer_x, steer_y)
                if snd_aim.any():
                    look_dx = np.where(snd_aim, sound.dx, look_dx)
                    look_dy = np.where(snd_aim, sound.dy, look_dy)
                    has_target = has_target | snd_aim
            if mem_any:
                smoker_pin_aim = (
                    has_carbine
                    & (~enemy_vis.found)
                    & enemy_mem.found
                    & (enemy_mem.attr15 < SMOKER_SUPPRESS_MEM_MAX_AGE)
                    & (enemy_mem.dist <= CARBINE_FIRE_RANGE)
                )
                if smoker_pin_aim.any():
                    look_dx = np.where(smoker_pin_aim, enemy_mem.dx, look_dx)
                    look_dy = np.where(smoker_pin_aim, enemy_mem.dy, look_dy)
            if ev_any:
                look_dx = np.where(enemy_vis.found, enemy_vis.dx, look_dx)
                look_dy = np.where(enemy_vis.found, enemy_vis.dy, look_dy)
                has_target = has_target | enemy_vis.found
            valid_look = has_target | has_steer | holding_anchor
            look_ang = (
                np.arctan2(look_dy, look_dx)
                if valid_look.all()
                else np.where(valid_look, np.arctan2(look_dy, look_dx), aim_rad + _F025 * slot_alt)
            )

        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            look_ang = _apply_he_dodge_look(
                look_ang, he_dodge, steer_x, steer_y, he_dodge_move, he_away_x, he_away_y
            )
        aim_err = _wrap_angle(look_ang - aim_rad)
        aim_deltas = _select_aim_idx(aim_err, fine_aim=self.fine_aim)
        aim_table = AIM_DELTAS_FINE_RAD if self.fine_aim else AIM_DELTAS_RAD
        post_aim_rad = _wrap_angle(aim_rad + aim_table[aim_deltas])
        post_aim_err = _wrap_angle(look_ang - post_aim_rad)

        bl_any = bool(blinded.any())
        if smoke_ready.any():
            no_nearby_smoke = ((~smoke_tok.found) | (smoke_tok.dist > _F6_5)) if smoke_any else None
            sm_base = is_smoker & smoke_ready & (~all_enemies_dead)
            if bl_any:
                sm_base = sm_base & (~blinded)
            if no_nearby_smoke is not None:
                sm_base = sm_base & no_nearby_smoke
            if sm_base.any():
                sm_trig = false_nt
                if ev_any:
                    ev_smoke = enemy_vis.found & (enemy_vis.dist > _F5)
                    if has_blue_post:
                        ev_smoke = (~blue_post_plant) & ev_smoke
                    sm_trig = ev_smoke
                if team == 0:
                    # Decoy probe smokes fake site cleanly at <=15m; execute core smokes entry
                    blue_entry_smoke = (site_dist > _F5) & (site_dist < _F16)
                    if has_armed:
                        blue_entry_smoke = (~any_armed) & blue_entry_smoke
                    sm_trig = sm_trig | blue_entry_smoke
                    if has_blue_post:
                        post_contact = false_nt
                        if ev_any:
                            post_contact = enemy_vis.found & (enemy_vis.dist > _F5_5)
                        if sound.any_found:
                            post_contact = post_contact | (sound.found & (sound.dist < _F15))
                        sm_trig = sm_trig | (
                            blue_post_plant & (site_dist <= _F9) & (~defuse_contest) & post_contact
                        )
                else:
                    # Red anti-rush choke delay smoke when enemy is close (<12m) near defended site
                    if sound.any_found:
                        sm_trig = sm_trig | (
                            (~red_retake) & (site_dist < _F8) & sound.found & (sound.dist < _F12)
                        )
                    if has_red_retake:
                        sm_trig = sm_trig | (red_retake & (site_dist > _F3) & (site_dist < _F12))
                smoker_wants_smoke = sm_base & sm_trig
            else:
                smoker_wants_smoke = false_nt

            scout_util = _scout_utility_mask(
                self_obs,
                is_scout,
                smoke_ready,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                all_enemies_dead,
                team,
                go_b,
                site_dx,
                site_dy,
                site_dist,
                any_armed,
                enemy_vis,
                enemy_mem,
                sound,
                aim_rad,
                post_aim_rad,
                ray_obs,
                tok_idx,
                enemy_vis_raw=enemy_vis_raw,
                no_nearby_smoke=no_nearby_smoke,
                allow_emergency_smoke=True,
                block_smoke_while_channeling=False,
                vision_range=self.vision_range,
            )

            breacher_flash = _breacher_flashbang_mask(
                is_breacher,
                smoke_ready,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                all_enemies_dead,
                team,
                time_norm,
                site_dx,
                site_dy,
                site_dist,
                enemy_vis,
                enemy_mem,
                sound,
                post_aim_rad,
                tok_idx,
                any_armed=any_armed,
                flash_safety=c_flash,
            )
            want_util = smoker_wants_smoke | scout_util | breacher_flash
        else:
            want_util = false_nt

        shield_lead = (
            _breacher_shield_lead_mask(
                is_breacher,
                has_shotgun,
                shield_hp_norm,
                is_reloading,
                blinded,
                channeling,
                red_retake,
                team,
                site_dist,
                enemy_vis,
                enemy_mem,
            )
            if shield_hp_norm is not None
            else false_nt
        )
        sl_any = bool(shield_lead.any())

        abs_post_err = np.abs(post_aim_err) if ev_any else None
        if ev_any and ping_ready.any():
            ping_base = enemy_vis.found & ping_ready & (abs_post_err <= _DEG_15)
            if bl_any:
                ping_base = ping_base & (~blinded)
            if has_red_retake:
                ping_base = ping_base & (~red_retake)
            if sl_any:
                ping_base = ping_base & (~shield_lead)
            callout_ping = ping_base & ((enemy_vis.dist > _F7) | extra_def_ping)
        else:
            callout_ping = false_nt

        if ev_any:
            ally_blocking = tok_idx.ally_in_line_of_fire(enemy_vis.found, enemy_vis.dist)
            base_can_fire = (
                enemy_vis.found & fire_ready & (~ally_blocking) & (abs_post_err <= _DEG_10)
            )
        else:
            base_can_fire = false_nt
        keep_advancing = (
            (red_retake & (~channeling) & (site_dist > _F5) & (enemy_vis.dist > _F12))
            if (has_red_retake and ev_any)
            else None
        )
        move_dirs, can_fire = _apply_weapon_combat_discipline(
            move_dirs,
            enemy_vis,
            vx_norm,
            vy_norm,
            spread_norm,
            is_reloading,
            has_shotgun,
            has_carbine,
            has_dmr,
            base_can_fire,
            heavily_suppressed=heavily_suppressed,
            blinded=blinded if bl_any else None,
            keep_advancing=keep_advancing,
            breacher_fire_range=breacher_fire_range,
        )
        smoker_suppress_fire = _smoker_suppressive_burst_mask(
            has_carbine & (~blinded) if bl_any else has_carbine,
            is_reloading,
            ammo_norm,
            fire_ready,
            enemy_vis,
            enemy_mem,
            ray_obs,
            tok_idx,
            post_aim_err,
            vision_range=self.vision_range,
        )
        door_breach_fire = _breacher_door_breach_mask(
            has_shotgun,
            fire_ready,
            is_reloading,
            blinded,
            channeling,
            ammo_norm,
            enemy_vis,
            ray_obs,
            tok_idx,
            extra_stalled,
            vision_range=self.vision_range,
        )
        if smoker_suppress_fire.any():
            can_fire = can_fire | smoker_suppress_fire
        if door_breach_fire.any():
            can_fire = can_fire | door_breach_fire

        sprint_elig = move_dirs > _U8_0
        if bl_any:
            sprint_elig = sprint_elig & (~blinded)
        if healing_pause.any():
            sprint_elig = sprint_elig & (~healing_pause)
        if sl_any:
            sprint_elig = sprint_elig & (~shield_lead)

        if c_aggr <= -0.25:
            sprint_cond = heavily_suppressed & (stamina > _F015)
        else:
            sprint_cond = (stamina > _F02) & (
                ((~enemy_vis.found) & ((site_dist > _F6) | is_decoy_probe))
                | breacher_closing
                | swing_suppressed
            )
        if has_red_fast_rot:
            sprint_cond = sprint_cond | (red_fast_rotate & (stamina > _F015))
        if has_red_retake:
            sprint_cond = sprint_cond | (
                red_retake & (~channeling) & (stamina > _F005) & (~can_fire)
            )
        if has_defuse_contest:
            sprint_cond = sprint_cond | (
                defuse_contest & (site_dist > _F2) & (~can_fire) & (stamina > _F005)
            )
        want_sprint = sprint_elig & sprint_cond
        if nav_obs_t is not None:
            move_dirs, want_sprint = self._apply_nav_obs_breach_or_vault(
                nav_obs_t, steer_x, steer_y, nav_dx, nav_dy, aim_cos, aim_sin, stamina, st_cur, can_fire,
                move_dirs, want_sprint, (~blinded if bl_any else True) & (~healing_pause),
                env_indices=idx,
            )

        want_ping = callout_ping & ((~can_fire) | (enemy_vis.dist > _F12))
        stance_acts = np.where(want_sprint, ACT_SPRINT, ACT_WALK) if want_sprint.any() else np.zeros((n_envs, team_size), dtype=np.uint8)
        if can_fire.any():
            stance_acts[can_fire] = ACT_FIRE
        if want_ping.any():
            stance_acts[want_ping] = ACT_PING
        if want_util.any():
            stance_acts[want_util] = ACT_UTIL
        if cqb_active:
            move_dirs, stance_acts = _apply_ammo_cqb_decisions(
                self_obs,
                move_dirs,
                stance_acts,
                enemy_vis,
                post_aim_err,
                fire_ready,
                is_reloading,
                ammo_norm,
                blinded,
                channeling,
                has_shotgun,
                he_dodge,
                smoker_suppress_fire,
                base_can_fire,
                want_sprint,
                nav_obs=(
                    nav_obs_t
                    if nav_obs_t is not None
                    else (
                        self._extract_team_nav_obs(obs, team, team_size)
                        if enemy_vis.any_found
                        else None
                    )
                ),
                aim_cos=aim_cos,
                aim_sin=aim_sin,
            )
        if he_dodge_any:
            assert he_dodge_move is not None and he_away_x is not None and he_away_y is not None
            move_dirs, stance_acts = _apply_he_dodge_action(
                move_dirs, stance_acts, he_dodge, he_dodge_move, he_away_x, he_away_y
            )
        m_out, a_out, s_out = self._sanitize_actions(move_dirs, aim_deltas, stance_acts, alive)
        m_out, a_out, s_out = self._apply_team_comms_listen_and_talk(
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            aim_deltas=a_out,
            stance_acts=s_out,
            enemy_vis=enemy_vis,
            he_dodge=he_dodge,
            channeling=channeling,
            env_indices=idx,
        )
        fast_push_m = ((~any_armed) & (plan_2d < 4)) if team == 0 else false_nt
        self._decide_bot_posture(
            archetype="adaptive",
            obs=obs,
            self_obs=self_obs,
            team=team,
            team_size=team_size,
            alive=alive,
            move_dirs=m_out,
            stance_acts=s_out,
            is_breacher=is_breacher,
            is_smoker=is_smoker,
            is_scout=is_scout,
            has_shotgun=has_shotgun,
            has_carbine=has_carbine,
            has_dmr=has_dmr,
            is_reloading=is_reloading,
            enemy_vis=enemy_vis,
            enemy_mem=enemy_mem,
            he_dodge=he_dodge,
            channeling=channeling,
            at_anchor=holding_anchor,
            site_dist=site_dist,
            fast_push_mask=fast_push_m,
            rotate_mask=red_fast_rotate | defuse_contest,
            env_indices=idx,
        )
        return m_out, a_out, s_out

    def _defense_anchor_geometry(
        self,
        tac_arc_cos: np.ndarray,
        tac_arc_sin: np.ndarray,
        c_cohesion: float,
    ) -> tuple[np.float32, np.ndarray, np.ndarray]:
        anchor_r = _F3_8
        if c_cohesion >= 0.25:
            anchor_r = np.float32(max(2.4, 3.8 * (1.0 - 0.40 * c_cohesion)))
        elif c_cohesion <= -0.25:
            anchor_r = np.float32(3.8 * (1.0 + 0.45 * (-c_cohesion)))
        return anchor_r, tac_arc_cos, tac_arc_sin

    def _assign_defense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        ping: _NearestToken,
        tok_idx: _TokenIndex,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        armed_a: np.ndarray,
        armed_b: np.ndarray,
        time_norm: np.ndarray,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if c_flank_b >= 0.25:
            split_go_b = (
                np.ones((n_envs, team_size), dtype=bool)
                if (c_flank_b >= 0.8 or team_size <= 2)
                else np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
            )
        elif c_flank_b <= -0.25:
            split_go_b = (
                np.zeros((n_envs, team_size), dtype=bool)
                if (c_flank_b <= -0.8 or team_size <= 2)
                else np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))
            )
        else:
            split_go_b = (
                ((slots_i[None, :] + round_site_pref[:, None].astype(np.int32)) & 1) == 1
            )
        is_flex = slots_i[None, :] >= 2
        has_confirmed = ping.found | (is_flex & (c_site >= 0))
        contact_is_b = np.where(
            ping.found,
            ((ping.dx - site_b_dx) ** 2 + (ping.dy - site_b_dy) ** 2)
            < ((ping.dx - site_a_dx) ** 2 + (ping.dy - site_a_dy) ** 2),
            c_site == 1,
        )
        base_go_b = np.where(has_confirmed, contact_is_b, split_go_b)
        return base_go_b, _get_false_mask(n_envs, team_size)

    def _assign_offense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        plan_2d: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        is_scout: np.ndarray,
        any_armed: np.ndarray,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        time_norm: np.ndarray,
        false_nt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if c_flank_b >= 0.25:
            return np.ones((n_envs, team_size), dtype=bool), false_nt
        if c_flank_b <= -0.25:
            return np.zeros((n_envs, team_size), dtype=bool), false_nt
        is_fake_a = plan_2d == 0
        is_fake_b = plan_2d == 1
        is_fast_a = plan_2d == 2
        is_fast_b = plan_2d == 3

        is_decoy_slot = is_scout & (slots_i[None, :] == 2)
        piv_fa = (time_norm >= np.float32(0.14)) | (c_site == 0)
        go_b_fa = np.where(is_decoy_slot, piv_fa, True)
        piv_fb = (time_norm >= np.float32(0.14)) | (c_site == 1)
        go_b_fb = np.where(is_decoy_slot, ~piv_fb, False)

        pref_b = round_site_pref[:, None] == 1
        pref_dist = np.where(pref_b, np.hypot(site_b_dx, site_b_dy), np.hypot(site_a_dx, site_a_dy))
        pref_contested = (
            (c_site == np.where(pref_b, np.int8(1), np.int8(0)))
            & (pref_dist > _F14)
            & (time_norm < np.float32(0.22))
        )
        go_b_counter = np.where(pref_contested, ~pref_b, pref_b)

        base_go_b = np.where(
            is_fake_a,
            go_b_fa,
            np.where(
                is_fake_b,
                go_b_fb,
                np.where(is_fast_b, True, np.where(is_fast_a, False, go_b_counter)),
            ),
        )
        is_decoy_probe = (
            (~any_armed)
            & is_decoy_slot
            & ((is_fake_a & (~piv_fa)) | (is_fake_b & (~piv_fb)))
        )
        return base_go_b, is_decoy_probe


class ReactiveTacticalBot(AdaptiveCounterBot):
    """Phase 4 Slice 4.0 reactive defender that rotates k=2 opposite-site defenders on >=2 attackers.

    Strictly Honest-View: counts per-agent visible enemies, close acoustic cues, and team pings
    near Site A vs Site B. When >=2 attackers are spotted/heard at site X (or an anchor pings a
    multi-attacker push), the k=2 highest-slot defenders initially assigned to the opposite site
    commit a 6.0 s (120-tick) rotation to reinforce site X — crushing blind single-site rushes
    while making coordinated fakes/rotations genuinely profitable.
    """

    name = "reactive_tactical"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )
        self._react_site: np.ndarray | None = None
        self._react_ttl: np.ndarray | None = None
        self._react_last_t: np.ndarray | None = None

    def reset(self, n_envs: int | None = None, team_size: int | None = None) -> None:
        super().reset(n_envs=n_envs, team_size=team_size)
        self._react_site = None
        self._react_ttl = None
        self._react_last_t = None

    def reset_envs(self, done_mask: np.ndarray) -> None:
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        super().reset_envs(done)
        if self._react_site is not None and self._react_site.shape[0] == done.shape[0]:
            self._react_site[done] = -1
        if self._react_ttl is not None and self._react_ttl.shape[0] == done.shape[0]:
            self._react_ttl[done] = 0
        if self._react_last_t is not None and self._react_last_t.shape[0] == done.shape[0]:
            self._react_last_t[done] = _FM1

    def _resolve_react_state(
        self, n_batch: int, team_size: int, env_indices: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if env_indices is None:
            if (
                self._react_site is None
                or self._react_site.shape != (n_batch, team_size)
                or self._react_ttl is None
                or self._react_last_t is None
            ):
                self._react_site = np.full((n_batch, team_size), -1, dtype=np.int8)
                self._react_ttl = np.zeros((n_batch, team_size), dtype=np.uint8)
                self._react_last_t = np.full((n_batch, team_size), _FM1, dtype=np.float32)
            return self._react_site, self._react_ttl, self._react_last_t
        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._react_site.shape[0] if self._react_site is not None else 0,
            int(idx.max()) + 1 if idx.size > 0 else 0,
        )
        if (
            self._react_site is None
            or self._react_site.shape[0] < n_full
            or self._react_site.shape[1] != team_size
            or self._react_ttl is None
            or self._react_last_t is None
        ):
            new_rs = np.full((n_full, team_size), -1, dtype=np.int8)
            new_rt = np.zeros((n_full, team_size), dtype=np.uint8)
            new_lt = np.full((n_full, team_size), _FM1, dtype=np.float32)
            if self._react_site is not None and self._react_site.shape[1] == team_size:
                m = min(self._react_site.shape[0], n_full)
                new_rs[:m] = self._react_site[:m]
                new_rt[:m] = self._react_ttl[:m]
                new_lt[:m] = self._react_last_t[:m]
            self._react_site = new_rs
            self._react_ttl = new_rt
            self._react_last_t = new_lt
        return self._react_site[idx], self._react_ttl[idx], self._react_last_t[idx]

    def _assign_defense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        ping: _NearestToken,
        tok_idx: _TokenIndex,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        armed_a: np.ndarray,
        armed_b: np.ndarray,
        time_norm: np.ndarray,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if c_flank_b >= 0.25:
            split_go_b = (
                np.ones((n_envs, team_size), dtype=bool)
                if (c_flank_b >= 0.8 or team_size <= 2)
                else np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
            )
        elif c_flank_b <= -0.25:
            split_go_b = (
                np.zeros((n_envs, team_size), dtype=bool)
                if (c_flank_b <= -0.8 or team_size <= 2)
                else np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))
            )
        else:
            split_go_b = (
                ((slots_i[None, :] + round_site_pref[:, None].astype(np.int32)) & 1) == 1
            )

        r_site, r_ttl, r_last_t = self._resolve_react_state(n_envs, team_size, env_indices)
        time_adv = time_norm > (r_last_t + _F1E_6)
        ep_rst = time_norm < (r_last_t - _F1E_6)
        if ep_rst.any():
            r_site = np.where(ep_rst, np.int8(-1), r_site)
            r_ttl = np.where(ep_rst, _U8_0, r_ttl)
        if time_adv.any():
            r_ttl = np.where(time_adv & (r_ttl > _U8_0), r_ttl - _U8_1, r_ttl)
            r_site = np.where(r_ttl == _U8_0, np.int8(-1), r_site)

        vis_a, vis_b, tot_a, tot_b = tok_idx.count_enemy_cues_per_site(
            site_a_dx, site_a_dy, site_b_dx, site_b_dy
        )
        ping_is_b = (
            ((ping.dx - site_b_dx) ** 2 + (ping.dy - site_b_dy) ** 2)
            < ((ping.dx - site_a_dx) ** 2 + (ping.dy - site_a_dy) ** 2)
        )
        # Trigger >=2 attackers detected at site X (vis/sound/ping >= 2, or confirmed team ping)
        trig_a = (tot_a >= 2) | (ping.found & (~ping_is_b))
        trig_b = (tot_b >= 2) | (ping.found & ping_is_b)
        trig_both = trig_a & trig_b
        if trig_both.any():
            prefer_b = tot_b > tot_a
            trig_a = np.where(trig_both, ~prefer_b, trig_a)
            trig_b = np.where(trig_both, prefer_b, trig_b)
        if trig_a.any():
            r_site = np.where(trig_a, np.int8(0), r_site)
            r_ttl = np.where(trig_a, np.uint8(120), r_ttl)
        if trig_b.any():
            r_site = np.where(trig_b, np.int8(1), r_site)
            r_ttl = np.where(trig_b, np.uint8(120), r_ttl)

        upd_t = time_adv | ep_rst | (r_last_t < _F0)
        new_lt = np.where(upd_t, time_norm, r_last_t)
        assert self._react_site is not None and self._react_ttl is not None and self._react_last_t is not None
        if env_indices is None:
            self._react_site = r_site
            self._react_ttl = r_ttl
            self._react_last_t = new_lt
        else:
            self._react_site[env_indices] = r_site
            self._react_ttl[env_indices] = r_ttl
            self._react_last_t[env_indices] = new_lt

        # Shift k=2 highest-slot opposite-site defenders when >=2 attackers detected at site X
        # Rank each slot from highest index downward among defenders initially assigned to each site.
        a_init = ~split_go_b
        b_init = split_go_b
        # Cumulative count from right (highest slot index) within each initial site group
        b_rev_rank = np.cumsum(b_init[:, ::-1].astype(np.int32), axis=1)[:, ::-1]
        a_rev_rank = np.cumsum(a_init[:, ::-1].astype(np.int32), axis=1)[:, ::-1]
        k_shift = 2 if team_size >= 3 else 1
        # Keep at least 1 anchor if opposite site has >=3 defenders, shift k=2 defenders otherwise
        shift_b_to_a = b_init & (b_rev_rank <= k_shift) & (r_site == 0)
        shift_a_to_b = a_init & (a_rev_rank <= k_shift) & (r_site == 1)

        base_go_b = np.where(shift_b_to_a, False, np.where(shift_a_to_b, True, split_go_b))
        # Urgent ping when spotting >=2 attackers so opposite-site rotators hear the callout immediately
        urgent_ping = (vis_a >= 2) | (vis_b >= 2) | (tot_a >= 2) | (tot_b >= 2)
        return base_go_b, urgent_ping


class AdaptiveStackBot(AdaptiveCounterBot):
    """Phase 4 Slice 4.0 EXP3-bandit 4-1 / 1-4 stacker over Blue's last 5 armed sites.

    Observes ``OBS_ARMED_A`` / ``OBS_ARMED_B`` strictly from Honest-View observations during
    each round. On episode completion (``reset_envs``), updates a per-env length-5 rolling
    window of Blue's armed sites and re-samples ``stack_a`` (4A-1B) vs ``stack_b`` (1A-4B)
    via EXP3 so any fixed-site rush is rapidly countered by a 4-defender stack.
    """

    name = "adaptive_stack"
    HISTORY_LEN = 5
    EXP3_GAMMA = 0.12
    EXP3_ETA = 0.85

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )
        self._stack_arm: np.ndarray | None = None          # [N] uint8: 0=stack_a, 1=stack_b
        self._stack_prob: np.ndarray | None = None         # [N] float32: P(arm chosen)
        self._armed_hist: np.ndarray | None = None         # [N, 5] int8: -1 empty, 0=A, 1=B
        self._hist_ptr: np.ndarray | None = None           # [N] int32
        self._round_armed: np.ndarray | None = None        # [N] int8: -1 none, 0=A, 1=B

    def _init_bandit_arrays(self, n: int) -> None:
        self._stack_arm = self.rng.integers(0, 2, size=n, dtype=np.uint8)
        self._stack_prob = np.full((n,), 0.5, dtype=np.float32)
        self._armed_hist = np.full((n, self.HISTORY_LEN), -1, dtype=np.int8)
        self._hist_ptr = np.zeros((n,), dtype=np.int32)
        self._round_armed = np.full((n,), -1, dtype=np.int8)

    def reset(self, n_envs: int | None = None, team_size: int | None = None) -> None:
        super().reset(n_envs=n_envs, team_size=team_size)
        if n_envs is not None and n_envs > 0:
            self._init_bandit_arrays(int(n_envs))
        else:
            self._stack_arm = None
            self._stack_prob = None
            self._armed_hist = None
            self._hist_ptr = None
            self._round_armed = None

    def _sample_exp3_arms(self, env_ids: np.ndarray) -> None:
        assert (
            self._stack_arm is not None
            and self._stack_prob is not None
            and self._armed_hist is not None
        )
        g = float(self.EXP3_GAMMA)
        eta = float(self.EXP3_ETA)
        for e in env_ids:
            e_i = int(e)
            ah = self._armed_hist[e_i]
            # Full-information exponential weights (Hedge + gamma exploration) over Blue's last 5
            # observed armed sites: unbiased, bounded, and immune to importance-weight minority lock-in.
            counts = np.zeros(2, dtype=np.float64)
            for j in range(self.HISTORY_LEN):
                site_j = int(ah[j])
                if site_j in (0, 1):
                    counts[site_j] += 1.0
            counts -= counts.max()
            w = np.exp(np.clip(eta * counts, -12.0, 0.0))
            p = (1.0 - g) * (w / max(float(w.sum()), 1e-12)) + 0.5 * g
            arm = 0 if float(self.rng.random()) < float(p[0]) else 1
            self._stack_arm[e_i] = np.uint8(arm)
            self._stack_prob[e_i] = np.float32(p[arm])

    def record_armed_site(self, env_idx: int, armed_site: int) -> None:
        """Explicitly record an observed armed site (0=A, 1=B) and update bandit arm for ``env_idx``."""
        idx_arr = np.array([int(env_idx)], dtype=np.intp)
        # Snapshot existing bandit state before _resolve_round_state (which may call reset() on growth)
        saved = (
            self._stack_arm,
            self._stack_prob,
            self._armed_hist,
            self._hist_ptr,
            self._round_armed,
        )
        self._resolve_round_state(1, idx_arr)
        if saved[0] is not None:
            (
                self._stack_arm,
                self._stack_prob,
                self._armed_hist,
                self._hist_ptr,
                self._round_armed,
            ) = saved
        self._resolve_stack_arm(1, idx_arr)
        assert (
            self._armed_hist is not None
            and self._hist_ptr is not None
            and self._stack_arm is not None
            and self._stack_prob is not None
            and self._round_armed is not None
        )
        if armed_site in (0, 1):
            ptr = int(self._hist_ptr[env_idx]) % self.HISTORY_LEN
            self._armed_hist[env_idx, ptr] = np.int8(armed_site)
            self._hist_ptr[env_idx] = ptr + 1
        self._round_armed[env_idx] = -1
        self._sample_exp3_arms(idx_arr)

    def reset_envs(self, done_mask: np.ndarray) -> None:
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        prev_ok = (
            self._stack_arm is not None
            and self._stack_arm.shape[0] == done.shape[0]
            and self._round_site_pref is not None
            and self._round_site_pref.shape[0] == done.shape[0]
        )
        if prev_ok and done.any():
            assert (
                self._armed_hist is not None
                and self._hist_ptr is not None
                and self._stack_arm is not None
                and self._stack_prob is not None
                and self._round_armed is not None
            )
            done_ids = np.flatnonzero(done)
            for e in done_ids:
                e_i = int(e)
                s_arm = int(self._round_armed[e_i])
                if s_arm in (0, 1):
                    ptr = int(self._hist_ptr[e_i]) % self.HISTORY_LEN
                    self._armed_hist[e_i, ptr] = np.int8(s_arm)
                    self._hist_ptr[e_i] = ptr + 1
                self._round_armed[e_i] = -1
        super().reset_envs(done)
        if not prev_ok:
            if self._stack_arm is None or self._stack_arm.shape[0] != done.shape[0]:
                self._init_bandit_arrays(done.shape[0])
            return
        if done.any():
            self._sample_exp3_arms(np.flatnonzero(done))

    def _resolve_stack_arm(self, n_batch: int, env_indices: np.ndarray | None) -> np.ndarray:
        if env_indices is None:
            if self._stack_arm is None or self._stack_arm.shape[0] != n_batch:
                self._init_bandit_arrays(n_batch)
            assert self._stack_arm is not None
            return self._stack_arm
        idx = np.asarray(env_indices, dtype=np.intp)
        n_full = max(
            self._n_envs,
            self._stack_arm.shape[0] if self._stack_arm is not None else 0,
            int(idx.max()) + 1 if idx.size > 0 else 0,
        )
        if self._stack_arm is None or self._stack_arm.shape[0] < n_full:
            old_arm = self._stack_arm
            old_prob = self._stack_prob
            old_ah = self._armed_hist
            old_ptr = self._hist_ptr
            old_ra = self._round_armed
            self._init_bandit_arrays(n_full)
            if old_arm is not None:
                m = old_arm.shape[0]
                assert (
                    self._stack_arm is not None
                    and self._stack_prob is not None
                    and self._armed_hist is not None
                    and self._hist_ptr is not None
                    and self._round_armed is not None
                )
                self._stack_arm[:m] = old_arm
                if old_prob is not None:
                    self._stack_prob[:m] = old_prob
                if old_ah is not None:
                    self._armed_hist[:m] = old_ah
                if old_ptr is not None:
                    self._hist_ptr[:m] = old_ptr
                if old_ra is not None:
                    self._round_armed[:m] = old_ra
        assert self._stack_arm is not None
        return self._stack_arm[idx]

    def _defense_anchor_geometry(
        self,
        tac_arc_cos: np.ndarray,
        tac_arc_sin: np.ndarray,
        c_cohesion: float,
    ) -> tuple[np.float32, np.ndarray, np.ndarray]:
        anchor_r = np.float32(3.4)
        if c_cohesion >= 0.25:
            anchor_r = np.float32(max(2.2, 3.4 * (1.0 - 0.35 * c_cohesion)))
        elif c_cohesion <= -0.25:
            anchor_r = np.float32(3.4 * (1.0 + 0.40 * (-c_cohesion)))
        return anchor_r, tac_arc_cos, tac_arc_sin

    def _assign_defense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        ping: _NearestToken,
        tok_idx: _TokenIndex,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        armed_a: np.ndarray,
        armed_b: np.ndarray,
        time_norm: np.ndarray,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        arm = self._resolve_stack_arm(n_envs, env_indices)
        # Honestly observe which site was armed this round for EXP3 history on reset_envs
        if self._round_armed is not None:
            env_arm_a = armed_a.any(axis=1)
            env_arm_b = armed_b.any(axis=1)
            if env_indices is None:
                if env_arm_a.any():
                    self._round_armed[env_arm_a] = 0
                if env_arm_b.any():
                    self._round_armed[env_arm_b] = 1
            else:
                if env_arm_a.any():
                    self._round_armed[env_indices[env_arm_a]] = 0
                if env_arm_b.any():
                    self._round_armed[env_indices[env_arm_b]] = 1

        stack_b = (arm == 1)[:, None]
        if team_size <= 1:
            split_go_b = np.broadcast_to(stack_b, (n_envs, team_size))
        else:
            # Role-symmetric 4-1 stack: slot 0 always anchors weak site, slots 1..T-1 stack strong site
            go_b_a = np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))
            go_b_b = np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
            split_go_b = np.where(stack_b, go_b_b, go_b_a)

        is_flex = slots_i[None, :] >= 2
        has_confirmed = ping.found | (is_flex & (c_site >= 0))
        contact_is_b = np.where(
            ping.found,
            ((ping.dx - site_b_dx) ** 2 + (ping.dy - site_b_dy) ** 2)
            < ((ping.dx - site_a_dx) ** 2 + (ping.dy - site_a_dy) ** 2),
            c_site == 1,
        )
        base_go_b = np.where(has_confirmed, contact_is_b, split_go_b)
        return base_go_b, _get_false_mask(n_envs, team_size)


class _HeldOutEvalStackBase(AdaptiveCounterBot):
    """Held-out symmetric 4-1 / 1-4 stacker with anchor geometry & timing disjoint from training bots."""

    STACK_SITE_B: bool = False
    _PHASE_SHIFT_RAD = np.float32(0.45)
    _COS_SHIFT = np.float32(np.cos(0.45))
    _SIN_SHIFT = np.float32(np.sin(0.45))
    _ANCHOR_R = np.float32(4.6)

    def _defense_anchor_geometry(
        self,
        tac_arc_cos: np.ndarray,
        tac_arc_sin: np.ndarray,
        c_cohesion: float,
    ) -> tuple[np.float32, np.ndarray, np.ndarray]:
        rot_cos = tac_arc_cos * self._COS_SHIFT - tac_arc_sin * self._SIN_SHIFT
        rot_sin = tac_arc_sin * self._COS_SHIFT + tac_arc_cos * self._SIN_SHIFT
        return self._ANCHOR_R, rot_cos, rot_sin

    def _assign_defense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        ping: _NearestToken,
        tok_idx: _TokenIndex,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        armed_a: np.ndarray,
        armed_b: np.ndarray,
        time_norm: np.ndarray,
        env_indices: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if team_size <= 1:
            split_go_b = np.full((n_envs, team_size), self.STACK_SITE_B, dtype=bool)
        elif self.STACK_SITE_B:
            # Role-symmetric 1A - 4B stack (slot 0 anchors weak Site A, slots 1..T-1 stack Site B)
            split_go_b = np.broadcast_to(slots_i[None, :] != 0, (n_envs, team_size))
        else:
            # Role-symmetric 4A - 1B stack (slot 0 anchors weak Site B, slots 1..T-1 stack Site A)
            split_go_b = np.broadcast_to(slots_i[None, :] == 0, (n_envs, team_size))

        # Disjoint delayed rotation timing: hold stacked site until armed or late confirmed ping (t >= 0.35)
        late_ping = ping.found & (time_norm >= np.float32(0.35)) & (slots_i[None, :] >= 2)
        ping_is_b = (
            ((ping.dx - site_b_dx) ** 2 + (ping.dy - site_b_dy) ** 2)
            < ((ping.dx - site_a_dx) ** 2 + (ping.dy - site_a_dy) ** 2)
        )
        base_go_b = np.where(late_ping, ping_is_b, split_go_b)
        return base_go_b, _get_false_mask(n_envs, team_size)

    def _assign_offense_sites(
        self,
        *,
        n_envs: int,
        team_size: int,
        slots_i: np.ndarray,
        round_site_pref: np.ndarray,
        plan_2d: np.ndarray,
        c_flank_b: float,
        c_site: np.ndarray,
        is_scout: np.ndarray,
        any_armed: np.ndarray,
        site_a_dx: np.ndarray,
        site_a_dy: np.ndarray,
        site_b_dx: np.ndarray,
        site_b_dy: np.ndarray,
        time_norm: np.ndarray,
        false_nt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.full((n_envs, team_size), self.STACK_SITE_B, dtype=bool), false_nt


class EvalStackABot(_HeldOutEvalStackBase):
    """Held-out 4A-1B symmetric stack defender (weak site = Site B)."""

    name = "eval_stack_a"
    STACK_SITE_B = False


class EvalStackBBot(_HeldOutEvalStackBase):
    """Held-out 1A-4B symmetric stack defender (weak site = Site A)."""

    name = "eval_stack_b"
    STACK_SITE_B = True


class RushFineBot(RushBot):
    """Opt-in 11-bin fine-aim variant of ``RushBot`` (RFC #128 C1a)."""

    name = "rush_fine"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class SiteHoldFineBot(SiteHoldBot):
    """Opt-in 11-bin fine-aim variant of ``SiteHoldBot`` (RFC #128 C1a)."""

    name = "hold_fine"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class TacticalFlankFineBot(TacticalFlankBot):
    """Opt-in 11-bin fine-aim variant of ``TacticalFlankBot`` (RFC #128 C1a)."""

    name = "tactical_fine"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class RushCQBBot(RushBot):
    """Opt-in CQB ammo/sidearm/melee variant of ``RushBot`` (RFC #128 C2b)."""

    name = "rush_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class SiteHoldCQBBot(SiteHoldBot):
    """Opt-in CQB ammo/sidearm/melee variant of ``SiteHoldBot`` (RFC #128 C2b)."""

    name = "hold_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class TacticalFlankCQBBot(TacticalFlankBot):
    """Opt-in CQB ammo/sidearm/melee variant of ``TacticalFlankBot`` (RFC #128 C2b)."""

    name = "tactical_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = False,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class TacticalFlankDynBot(TacticalFlankBot):
    """RFC #188 M2 variant of ``TacticalFlankBot`` that uses TS_ACT_EVADE (needs RULE_DYNAMIC_MOVEMENT)."""

    name = "tactical_dyn"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = True,
        fine_aim: bool = False,
        ammo_cqb: bool = False,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )
        self.dynamic_movement = True


class AdaptiveCounterCQBBot(AdaptiveCounterBot):
    """Opt-in 11-bin fine-aim + CQB ammo/sidearm/melee variant of ``AdaptiveCounterBot``."""

    name = "adaptive_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class ReactiveTacticalCQBBot(ReactiveTacticalBot):
    """Opt-in 11-bin fine-aim + CQB ammo/sidearm/melee variant of ``ReactiveTacticalBot``."""

    name = "reactive_tactical_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


class AdaptiveStackCQBBot(AdaptiveStackBot):
    """Opt-in 11-bin fine-aim + CQB ammo/sidearm/melee variant of ``AdaptiveStackBot``."""

    name = "adaptive_stack_cqb"

    def __init__(
        self,
        seed: int = 0,
        use_nav_obs_avoid: bool = False,
        fine_aim: bool = True,
        ammo_cqb: bool = True,
        vision_range: float = DEFAULT_VISION_RANGE,
    ) -> None:
        super().__init__(
            seed=seed,
            use_nav_obs_avoid=use_nav_obs_avoid,
            fine_aim=fine_aim,
            ammo_cqb=ammo_cqb,
            vision_range=vision_range,
        )


BOT_REGISTRY: dict[str, Type[ScriptedSquadBot]] = {
    "rush": RushBot,
    "hold": SiteHoldBot,
    "tactical": TacticalFlankBot,
    "rush_fine": RushFineBot,
    "hold_fine": SiteHoldFineBot,
    "tactical_fine": TacticalFlankFineBot,
    "rush_cqb": RushCQBBot,
    "hold_cqb": SiteHoldCQBBot,
    "tactical_cqb": TacticalFlankCQBBot,
    "tactical_dyn": TacticalFlankDynBot,
    "adaptive": AdaptiveCounterBot,
    "reactive_tactical": ReactiveTacticalBot,
    "adaptive_stack": AdaptiveStackBot,
    "adaptive_cqb": AdaptiveCounterCQBBot,
    "reactive_tactical_cqb": ReactiveTacticalCQBBot,
    "adaptive_stack_cqb": AdaptiveStackCQBBot,
    "eval_stack_a": EvalStackABot,
    "eval_stack_b": EvalStackBBot,
}

_FINE_AIM_BOT_NAMES: frozenset[str] = frozenset(
    {
        "rush_fine",
        "hold_fine",
        "tactical_fine",
        "adaptive_cqb",
        "reactive_tactical_cqb",
        "adaptive_stack_cqb",
    }
)
_AMMO_CQB_BOT_NAMES: frozenset[str] = frozenset(
    {
        "rush_cqb",
        "hold_cqb",
        "tactical_cqb",
        "adaptive_cqb",
        "reactive_tactical_cqb",
        "adaptive_stack_cqb",
    }
)

_DYNAMIC_MOVEMENT_BOT_NAMES: frozenset[str] = frozenset({"tactical_dyn"})


def make_bot(
    name: str,
    seed: int = 0,
    use_nav_obs_avoid: bool = False,
    fine_aim: bool = False,
    ammo_cqb: bool = False,
    vision_range: float = DEFAULT_VISION_RANGE,
) -> ScriptedSquadBot:
    """Instantiate a registered scripted tactical squad bot by name."""
    key = name.strip().lower()
    if key not in BOT_REGISTRY:
        valid = ", ".join(sorted(BOT_REGISTRY))
        raise KeyError(f"Unknown bot {name!r}. Valid bots: {valid}")
    eff_fine_aim = bool(fine_aim) or (key in _FINE_AIM_BOT_NAMES)
    eff_ammo_cqb = bool(ammo_cqb) or (key in _AMMO_CQB_BOT_NAMES)
    # RFC #188 M2: the evade bots read nav_obs to find doors / LOW_COVER ahead.
    eff_nav_avoid = bool(use_nav_obs_avoid) or (key in _DYNAMIC_MOVEMENT_BOT_NAMES)
    return BOT_REGISTRY[key](
        seed=seed,
        use_nav_obs_avoid=eff_nav_avoid,
        fine_aim=eff_fine_aim,
        ammo_cqb=eff_ammo_cqb,
        vision_range=vision_range,
    )
