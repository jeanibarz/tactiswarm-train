"""Shared Python constants, preset mutators, and ctypes ABI structs for TactiSwarm 2D."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from typing import Any

ABI_VERSION = 5

MAP_W = 128
MAP_H = 128
MAP_CELLS = MAP_W * MAP_H
OBS_POS_SCALE = 64.0
DEFAULT_VISION_RANGE = 200.0
NUM_SMALL_MAPS = 10
NUM_LARGE_MAPS = 10
NUM_MAPS = 20

MAP_SELECT_EXPLICIT = 0
MAP_SELECT_POOL_SMALL = 1
MAP_SELECT_POOL_ALL = 2
MAP_FLAG_CANONICAL = 1 << 0
MAP_FLAG_FLIP_X = 1 << 1
MAP_FLAG_FLIP_Y = 1 << 2
MAP_FLAG_TRANSPOSE = 1 << 3
MAP_FLAG_D4_MASK = MAP_FLAG_FLIP_X | MAP_FLAG_FLIP_Y | MAP_FLAG_TRANSPOSE
MAP_FLAG_PROC_TOPOLOGY = 1 << 4
MAP_FLAG_SWAP_SITES = 1 << 5
MAP_FLAG_PROC_HARD = 1 << 6
MAP_FLAG_LEGACY_1F = 0x3F80
MAX_PER_TEAM = 12
MAX_AGENTS = MAX_PER_TEAM * 2
MAX_SMOKES = 12
MAX_SOUNDS = 16
MAX_PINGS = 8
MAX_BULLETS = 32
MAX_TRACERS = 48
MAX_FLASHES = 16
MAX_DROPS = 24

PHYSICS_HZ = 60
POLICY_HZ = 20
DEFAULT_MAX_TICKS = 700

SELF_OBS_DIM = 70
# Canonical self_obs slot indices (0..SELF_OBS_DIM-1); mirrors sim/core_obs.inc and sim/tactiswarm_core.cu.
SO_X = 0
SO_Y = 1
SO_VX = 2
SO_VY = 3
SO_AIM_COS = 4
SO_AIM_SIN = 5
SO_HP_FRAC = 6
SO_STAMINA = 7
SO_ALIVE = 8
SO_TEAM = 9
SO_ROLE_BREACHER = 10
SO_ROLE_SMOKER = 11
SO_ROLE_SCOUT = 12
SO_SMOKE_CHARGES = 13
SO_FIRE_CD = 14
SO_SMOKE_CD = 15
SO_PING_CD = 16
SO_SITE_A_DX = 17
SO_SITE_A_DY = 18
SO_SITE_A_PROG = 19
SO_SITE_B_DX = 20
SO_SITE_B_DY = 21
SO_SITE_B_PROG = 22
SO_ARMED_A = 23
SO_ARMED_B = 24
SO_DEFUSE_PROG = 25
SO_FUSE_NORM = 26
SO_TICK_NORM = 27
SO_ALLIES_ALIVE = 28
SO_ENEMIES_ALIVE = 29
SO_IN_SITE = 30
SO_LAST_ACT = 31
SO_AMMO_FRAC = 32
SO_RELOAD_FRAC = 33
SO_SPREAD = 34
SO_SUPPRESSION = 35
SO_COVER = 36
SO_VAULTING = 37
SO_ARMOR = 38
SO_HAS_HELMET = 39
SO_BLIND = 40
SO_MED_POOL = 41
SO_HEALING = 42
SO_WEAPON_SHOTGUN = 43
SO_WEAPON_CARBINE = 44
SO_WEAPON_DMR = 45
SO_UTIL_KIND = 46
SO_NEARBY_DROP = 47
SO_SHIELD_HP = 48
SO_SHIELD_UP = 49
# Slice C2b self_obs slots [50..55] (zero when RULE_AMMO_CQB is off; ts_fill_cqb_self_obs)
SO_IS_PISTOL = 50
SO_IS_KNIFE = 51
SO_PRIMARY_AMMO_FRAC = 52
SO_PISTOL_AMMO_FRAC = 53
SO_DRAW_CD = 54
SO_IN_SMOKE = 55
# RFC #188 dynamic-movement self_obs slots [56..61] (zero when RULE_DYNAMIC_MOVEMENT is off; ts_fill_dyn_self_obs)
SO_EVADE_TICKS = 56
SO_EVADE_CD = 57
SO_GUN_READY = 58
SO_STEADY_FOCUS = 59
SO_POSTURE = 60
SO_EVADE_KIND = 61
# Team comms RFC v7 self_obs slots [62..68] (zero when RULE_TEAM_COMMS is off; ts_fill_comms_self_obs)
SO_COMMS_TX_REM = 62
SO_COMMS_TX_SELF = 63
SO_COMMS_LAST_OUTCOME = 64
SO_COMMS_IS_CALLER = 65
SO_COMMS_ENABLED = 66
SO_COMMS_SINCE_TX = 67
SO_ARMED_ANY = 68
# RFC #1561 dual-utility HE slot (zero when RULE_LEGACY_LOADOUT or !RULE_HE_GRENADES)
SO_HE_CHARGES = 69
NUM_RAYS = 24
RAY_FEAT_DIM = 2
MAX_TOKENS = 32
TOKEN_DIM = 25
# Token type indices mirroring TS_TOK_* in tactiswarm_core.h
TOK_ALLY = 0
TOK_ENEMY_VIS = 1
TOK_ENEMY_MEM = 2
TOK_SMOKE = 3
TOK_SOUND = 4
TOK_PING = 5
TOK_PING_MANUAL = 1.0
TOK_PING_CALLOUT = 0.5
TOK_PING_HIT_DIR = 0.20
TOK_PING_ALLY_DOWN = 0.10
HIT_DIR_TTL = 16
DEATH_ALERT_TTL = 100
MELEE_MISS_REW_PEN = 0.02  # Once-per-slash REW_UTILITY penalty on TRACER_MELEE_MISS
WALL_SHOT_PEN_DIST = 1.50
WALL_SHOT_REW_PEN = 0.02   # Once-per-shot REW_UTILITY penalty for firing <1.5m into solid WALL
ALLY_BLOCK_REW_PEN = 0.02  # Once-per-shot REW_UTILITY penalty on unproductive seg-0 ally block (!FF)
ALLY_BLOCK_COMBAT_PEN_BULLET = 0.015  # Per-bullet REW_COMBAT penalty on non-FF ally block
ALLY_BLOCK_COMBAT_PEN_PELLET = 0.004  # Per-pellet shotgun REW_COMBAT penalty (5 pellets = 0.020)
# RFC #1561 Slice 4a: mirrors TS_HE_UTIL_* / TS_HE_SMOKE_DISP_* in sim/tactiswarm_core.c.
HE_UTIL_DMG_REW = 0.25
HE_UTIL_KILL_REW = 0.50
HE_UTIL_SELF_FLAT = 0.10
HE_UTIL_SELF_DMG_REW = 0.30
HE_UTIL_SELF_KILL_PEN = 0.65
HE_UTIL_FF_FLAT = 0.25
HE_UTIL_FF_DMG_REW = 0.25
HE_UTIL_TK_PEN = 0.50
HE_UTIL_SMOKE_DISP_REW = 0.08
HE_SMOKE_DISP_MIN_CUT = 40
HE_SMOKE_DISP_ENEMY_R = 5.0
HE_SMOKE_DISP_SITE_MARGIN = 2.0
RULE_CARD_DIM = 16
GLOBAL_STATE_DIM = 128
# Canonical global_state slot indices (0..GLOBAL_STATE_DIM-1); mirrors sim/core_obs.inc.
# Team numbering follows C-core team IDs: team 0 = engine/internal blue (displayed Red,
# T-Attack; arms) and team 1 = engine/internal red (displayed Blue, CT-Defend; defuses);
# see TEAM NAMING in sim/tactiswarm_core.c and sim/core_obs.inc:162,297-298.
GS_TICK_NORM = 0
GS_SITE_A_X = 1
GS_SITE_A_Y = 2
GS_SITE_A_PROG = 3
GS_SITE_B_X = 4
GS_SITE_B_Y = 5
GS_SITE_B_PROG = 6
GS_SITE_A_ARMED = 7
GS_SITE_B_ARMED = 8
GS_DEFUSE_PROG = 9
GS_FUSE_NORM = 10
GS_TEAM0_ALIVE_FRAC = 11
GS_TEAM1_ALIVE_FRAC = 12
GS_TEAM_SIZE_NORM = 13
GS_SMOKES_NORM = 14
GS_TRACERS_NORM = 15
GS_AGENTS_OFFSET = 16
GS_AGENTS_STRIDE = 4
GS_RULE_CARD_OFFSET = 112
NAV_OBS_DIM = 32
CRITIC_MAP_DIM = 54
NUM_REW_COMPS = 6

# Known-Map Static Blueprint & Match Brief sidecar dimensions (zero TSEnv / SELF_OBS_DIM ABI break)
STATIC_MAP_CHANNELS = 10
STATIC_MAP_GRID = 32
MATCH_BRIEF_DIM = 12
MATCH_BRIEF_RULE_BITS_HI_DIM = 24  # rule_flags bits 8..31 (zeroed when protocol_b_card == 0)

# Slice CT-4: Opt-in Honest-View Multimodal Sensor Dimensions
VIS_H = 64
VIS_W = 64
VIS_C = 3
VIS_PATCH_SIZE = 8
VIS_NUM_PATCHES = 64
VIS_PATCH_DIM = VIS_PATCH_SIZE * VIS_PATCH_SIZE * VIS_C  # 192
VIS_NUM_TOKENS = 16  # 4x4 spatial merge of 8x8 patches
AUDIO_EARS = 2
AUDIO_BANDS = 8
AUDIO_FRAMES = 4
AUDIO_DIM = AUDIO_BANDS * AUDIO_FRAMES  # 32

# Spatial R4a: Honest-View Geometric SLAM Ledger
SLAM_GRID = 16
SLAM_CELLS = 256
SLAM_CHANNELS = 3
SLAM_DECAY_VISITED = 0.9965
SLAM_DECAY_CLEARED = 0.990

NUM_MOVE_DIRS = 9
MOVE_EGO_FLAG = 0x80
NUM_AIM_DELTAS = 7
NUM_AIM_DELTAS_FINE = 11
AIM_IDX_ZERO = 3
AIM_QUANT_BASE = 64
AIM_QUANT_ZERO = 154
AIM_QUANT_MAX = 244
AIM_DELTAS_DEG = (-45.0, -15.0, -5.0, 0.0, 5.0, 15.0, 45.0)
AIM_DELTAS_FINE_DEG = (-45.0, -15.0, -5.0, 0.0, 5.0, 15.0, 45.0, -2.0, -0.5, 0.5, 2.0)
NUM_STANCE_ACTS = 5
NUM_STANCE_ACTS_CQB = 7
ACT_MELEE = 5
ACT_SWITCH_SIDEARM = 6
# RFC #188 M2: TS_ACT_EVADE (only under RULE_DYNAMIC_MOVEMENT) and the maneuver kinds in TSAgent.evade_kind
NUM_STANCE_ACTS_DYN = 8
ACT_EVADE = 7
# RFC #1561: TS_ACT_HE (only under RULE_HE_GRENADES && !RULE_LEGACY_LOADOUT)
NUM_STANCE_ACTS_HE = 9
ACT_HE = 8
EVADE_NONE = 0
EVADE_SHIELD_RUSH = 1
EVADE_VAULT = 2
EVADE_PRONE_ROLL = 3
EVADE_SLIDE = 4
EVADE_CROUCH_ROLL = 5
EVADE_DIVE = 6
EVADE_NAMES = ("none", "shield_rush", "vault", "prone_roll", "slide", "crouch_roll", "dive")

# Team Communication RFC v7 Slice M2: 4th action head (callout, 20 values: 0=silent + 19 calls)
NUM_CALLOUT_ACTS = 20
CALLOUT_SILENT = 0
CALLOUT_CONTACT = 1
CALLOUT_HEARD = 2
CALLOUT_ENEMY_DOWN = 3
CALLOUT_CLEAR = 4
CALLOUT_BOMB = 5
CALLOUT_NOT_HERE = 6
CALLOUT_GO = 7
CALLOUT_HOLD = 8
CALLOUT_FALL_BACK = 9
CALLOUT_ROTATE = 10
CALLOUT_REGROUP = 11
CALLOUT_NEED_HEAL = 12
CALLOUT_NEED_SMOKE = 13
CALLOUT_NEED_FLASH = 14
CALLOUT_COVER_ME = 15
CALLOUT_UTIL_OUT = 16
CALLOUT_I_TAKE = 17
CALLOUT_YES = 18
CALLOUT_NO = 19
CALLOUT_NAMES = (
    "silent",
    "contact",
    "heard",
    "enemy_down",
    "clear",
    "bomb",
    "not_here",
    "go",
    "hold",
    "fall_back",
    "rotate",
    "regroup",
    "need_heal",
    "need_smoke",
    "need_flash",
    "cover_me",
    "util_out",
    "i_take",
    "yes",
    "no",
)

# Agent postures (ts_set_manual_posture); mirrors TS_POSTURE_* in tactiswarm_core.h
POSTURE_STAND = 0
POSTURE_CROUCH = 1
POSTURE_PRONE = 2

# Vectorized posture action codes carried in TSAction.aux[1:0] & TSRP3[22:21] (Issue #119 Slice P0)
POSTURE_ACT_KEEP = 0
POSTURE_ACT_STAND = 1
POSTURE_ACT_CROUCH = 2
POSTURE_ACT_PRONE = 3
NUM_POSTURE_ACTS = 4
POSTURE_ACT_NAMES = ("keep", "stand", "crouch", "prone")

# Vectorized reload action codes carried in TSAction.aux[3:2] & TSRP3[24:23] (Issue #1447)
RELOAD_ACT_AUTO = 0    # Legacy default: ammo==0 OR calm <75% mag auto-reload
RELOAD_ACT_HOLD = 1    # Manual mode: suppress calm <75% auto-reload (keep ammo==0)
RELOAD_ACT_RELOAD = 2  # Manual mode: request manual reload now (parity w/ human hook)
NUM_RELOAD_ACTS = 3
RELOAD_ACT_SHIFT = 2
RELOAD_ACT_MASK = 0x0C
RELOAD_ACT_NAMES = ("auto", "hold", "reload")

# Read-only AutoPosture state bits returned by ts_batch_get_auto_posture_flags (zero ABI change)
AUTO_POSTURE_FLAG_IN_COVER = 1
AUTO_POSTURE_FLAG_TEMP_POSTURE = 2
AUTO_POSTURE_FLAG_EVADE = 4
# dyn_flags bit of a post-evade posture released automatically by the sim (mirrors TS_DYN_TEMP_POSTURE_BIT)
DYN_TEMP_POSTURE_BIT = 0x02

# Shared AutoPosture heuristic thresholds (viewer/auto_posture.py & sim/posture.py)
AUTO_POSTURE_CROUCH_HOLD_TICKS = 4
AUTO_POSTURE_PRONE_HOLD_TICKS = 30
AUTO_POSTURE_PRONE_SUPPRESSION = 0.5
AUTO_POSTURE_PRONE_RELEASE_MOVE_TICKS = 3

# Egocentric heading-frame unit vectors for move_dir 1..8 (indices 0..7):
# 0 deg (fwd), +45 deg, +90 deg (right), +135 deg, 180 deg (back), -135 deg, -90 deg (left), -45 deg.
# Matches nav_obs[0..7] 1:1.
EGO_DIR_COS = (
    1.0,
    0.70710678,
    0.0,
    -0.70710678,
    -1.0,
    -0.70710678,
    0.0,
    0.70710678,
)
EGO_DIR_SIN = (
    0.0,
    0.70710678,
    1.0,
    0.70710678,
    0.0,
    -0.70710678,
    -1.0,
    -0.70710678,
)

TILE_EMPTY = 0
TILE_WALL = 1
TILE_THIN_COVER = 2
TILE_SITE_A = 3
TILE_SITE_B = 4
TILE_SPAWN_BLUE = 5
TILE_SPAWN_RED = 6
TILE_LOW_COVER = 7
TILE_DOOR = 8

ROLE_BREACHER = 0
ROLE_SMOKER = 1
ROLE_SCOUT = 2
ROLE_NAMES = ("Breacher", "Smoker", "Scout")

WEAPON_SHOTGUN = 0
WEAPON_CARBINE = 1
WEAPON_DMR = 2
WEAPON_PISTOL = 3
WEAPON_KNIFE = 4
NUM_WEAPONS = 5
WEAPON_NAMES = ("Shotgun", "Carbine", "DMR", "Pistol", "Knife")
WEAPON_SHORT_CODES: dict[int, str] = {
    WEAPON_SHOTGUN: "SG",
    WEAPON_CARBINE: "AR",
    WEAPON_DMR: "DMR",
    WEAPON_PISTOL: "PIS",
    WEAPON_KNIFE: "KNIFE",
}
SLOT_PRIMARY = 0
SLOT_PISTOL = 1
SLOT_KNIFE = 2

TRACER_MISS = 0
TRACER_WALL = 1
TRACER_THIN_COVER = 2
TRACER_FLESH = 3
TRACER_FLANK_FLESH = 4
TRACER_RICOCHET_WALL = 5
TRACER_HELMET_DINK = 6
TRACER_SHIELD_CLANG = 7
TRACER_ALLY_BLOCK = 8
TRACER_MELEE_SLASH = 9
TRACER_MELEE_BACKSTAB = 10
TRACER_MELEE_MISS = 11

SOUND_SPRINT = 0
SOUND_GUNSHOT = 1
SOUND_SMOKE_POP = 2
SOUND_RELOAD_CLICK = 3
SOUND_DOOR_BREACH = 4
SOUND_FLASH_POP = 5
SOUND_RADIO_CALLOUT = 6
SOUND_SITE_CHANNEL = 7
SOUND_CQB_RUSTLE = 8
SOUND_MELEE = 9
SOUND_WEAPON_DRAW = 10
SOUND_HE_WARN = 11
SOUND_HE_BLAST = 12
SOUND_BOMB_BEEP = 13
SOUND_VOICE = 14

# Team Communication RFC v7 K4/K5/K6 constants
SITE_KNOW_UNKNOWN = 0
SITE_KNOW_PLANTING = 1
SITE_KNOW_ARMED = 2
SITE_KNOW_CLEAR = 3
BOMB_BEEP_PERIOD = 20
BOMB_BEEP_RADIUS = 15.0
BOMB_BEEP_TTL = 6
VOICE_MAX_NETS = 4
VOICE_MAX_RX_CALLS = 6
VOICE_MAX_HEARD_TRACK = 4
VOICE_MAX_REPEAT_TRACK = 6
MAX_COMMS_EVENTS = 16
CALLF_FOR_ME = 1 << 0
CALLF_CALLER = 1 << 1
CALLF_MOVING = 1 << 2
CALLF_CONTACT_ENGAGED = 1 << 3
CALLF_REPLIED = 1 << 4
COMMS_EV_QUEUED = 0
COMMS_EV_DELIVERED = 1
COMMS_EV_COVERED = 2
COMMS_EV_DROPPED = 3
COMMS_EV_COLLISION_LOST = 4
COMMS_EV_DIRECT = 5
COMMS_EV_MASK_FAILED = 6
COMMS_EV_NAMES = (
    "queued",
    "delivered",
    "covered",
    "dropped",
    "collision_lost",
    "direct",
    "mask_failed",
)

CANISTER_FLASH = 0
CANISTER_SMOKE = 1
CANISTER_HE = 2
_CANISTER_KIND_BY_CODE: tuple[str, ...] = ("flash", "smoke", "he")


def decode_canister_kind(raw_active: int) -> str:
    """Decode canister kind from TSRenderSnapshot.flash_active bits 1..2 (0=flash, 1=smoke, 2=he)."""
    code = (int(raw_active) >> 1) & 3
    return _CANISTER_KIND_BY_CODE[code] if code < len(_CANISTER_KIND_BY_CODE) else "flash"


def normalize_canister_kind(val: Any) -> str:
    """Normalize a canister kind string or numeric code into {'flash', 'smoke', 'he'}."""
    if isinstance(val, str):
        s = val.strip().lower()
        return s if s in ("flash", "smoke", "he") else "flash"
    if isinstance(val, int) and not isinstance(val, bool):
        return _CANISTER_KIND_BY_CODE[val] if 0 <= val < len(_CANISTER_KIND_BY_CODE) else "flash"
    return "flash"

RULE_NONE = 0
RULE_PAPER_WALLS = 1 << 0
RULE_PROXIMITY_RADIO = 1 << 1
RULE_COMMS_BLACKOUT = 1 << 2
RULE_RICOCHET = 1 << 3
RULE_FRIENDLY_FIRE = 1 << 4
RULE_DOUBLE_LOSS_TIME = 1 << 5
RULE_SYMMETRIC_SITES = 1 << 6
RULE_SILENT_STEPS = 1 << 7
RULE_NO_SPREAD = 1 << 8
RULE_REALISM_ONETAP = 1 << 9
RULE_HEAVY_SUPPRESS = 1 << 10
RULE_BALANCED_SPAWNS = 1 << 11
RULE_TACTICAL_REALISM = 1 << 12
RULE_EGO_MOVE_TEAM0 = 1 << 13
RULE_EGO_MOVE_TEAM1 = 1 << 14
RULE_EGO_MOVE_FRAME = RULE_EGO_MOVE_TEAM0 | RULE_EGO_MOVE_TEAM1
RULE_LIVE_SWEPT_NAV = 1 << 15
RULE_SHOTGUN_SHELL_RELOAD = 1 << 16
RULE_LEGACY_DEFUSE = 1 << 17
RULE_SMOOTH_NAV = 1 << 18
RULE_FINE_AIM = 1 << 19
RULE_HUMAN_CONT_AIM = 1 << 20
RULE_SMOKE_CQB_LOS = 1 << 21
RULE_AMMO_CQB = 1 << 22
RULE_HE_GRENADES = 1 << 23  # Breachers carry 2 HE frags alongside 2 flashes (ACT_HE=8); Scouts carry 1 smoke
RULE_DYNAMIC_MOVEMENT = 1 << 24  # RFC #188 move-vs-shoot fire discipline (opt-in)
# Bit 25 reserved for RULE_BLIND_FIRE; bit 27 reserved for RULE_POSTURE_CONTROL
RULE_TEAM_COMMS = 1 << 26  # Team Communication RFC v7 (default ON)
RULE_COMMS_VOICE_ONLY = 1 << 28  # RFC v7 §8 Q1: voice-only preset (disables K2 auto contact sharing)
RULE_LEGACY_ACOUSTICS = 1 << 29  # Opt-out: restore unoccluded omnidirectional sound hearing through walls and closed doors
RULE_LEGACY_FLASH = 1 << 30  # Opt-out: restore legacy binary flashbang cone (40t/18t) and flat 3.0m blind range
RULE_LEGACY_LOADOUT = 1 << 31  # Opt-out: restore legacy Scout 1-HE / Breacher Flash-only loadout (disables ACT_HE=8)
# Opt-out bits that revert live simulator physics to an earlier era (excluded from current-era showcase rankings).
LEGACY_PHYSICS_MASK = RULE_LEGACY_DEFUSE | RULE_LEGACY_ACOUSTICS | RULE_LEGACY_FLASH | RULE_LEGACY_LOADOUT
# Monotonic default-ON physics era stamped onto eval_v2 JSON reports so stale evals never silently
# outrank evaluations run on newer default-ON mechanics:
#   0 = pre-stamp evals (missing field) or any eval with LEGACY_PHYSICS_MASK set
#   2 = default-ON realism stack (#467 acoustics, #474 flash, #478 aim punch, #479 door wallbang)
#   3 = finalized door/HE/flash realism stack (#485) + Era-3 default rule set
#   4 = Era-3 + default-ON TS_RULE_TEAM_COMMS (RFC v7 Slice 8b, #319)
#   5 = Era-4 + map-wide vision (200.0 m) & firearm range (400.0 m), no prone distance cap at default range
#   6 = Era-5 + physical-scale ballistics (#841): aerodynamic drag (E ~ exp(-2kd)), 2D shotgun cone + vertical silhouette, unified ke over-penetration & energy-scaled suppression
#   7 = Era-6 + Breacher dual utility (2 Flash + 2 HE via TS_ACT_HE=8), Scout 1 Smoke default loadout (RFC #1561)
CURRENT_PHYSICS_ERA = 7
# Default rule_flags set by C99 ts_default_mutator (matches Era-4 flagship checkpoints;
# explicit rule_flags=RULE_NONE restores legacy behavior).
DEFAULT_RULE_FLAGS = (
    RULE_BALANCED_SPAWNS
    | RULE_TACTICAL_REALISM
    | RULE_LIVE_SWEPT_NAV
    | RULE_SMOOTH_NAV
    | RULE_FINE_AIM
    | RULE_SMOKE_CQB_LOS
    | RULE_AMMO_CQB
    | RULE_HE_GRENADES
    | RULE_TEAM_COMMS
)

SHOTGUN_SHELL_TICKS = 9
SHOTGUN_RACK_TICKS = 8

DEFAULT_FUSE_TICKS = 440
DEFAULT_DEFUSE_TICKS = 180
DEFUSE_MIN_TICKS = 100
LEGACY_FUSE_TICKS = 240
LEGACY_DEFUSE_TICKS = 60

REW_ROUND_WIN = 0
REW_SITE_PROG = 1
REW_PLANT_DEFUSE = 2
REW_ANTI_STALL = 3
REW_UTILITY = 4
REW_COMBAT = 5

# Default Syte-proof reward weights: 0.0 for raw combat kills!
DEFAULT_REWARD_WEIGHTS = (
    1.0,    # round_win
    0.45,   # site_progress (dense shaping toward arm/defuse)
    0.35,   # plant_defuse completion bonus
    0.05,   # anti_stall
    0.02,   # tiny smoke LOS denial signal
    0.0,    # combat = ZERO (prevents Syte-80M TDM collapse!)
)

# Curated Tactical Map Catalog (IDs 0..9 = small 64x64 pool; IDs 10..19 = large 96x96..128x128 pool)
MAP_CATALOG: dict[int, dict[str, object]] = {
    0: {
        "id": "outpost",
        "name": "Outpost",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Classic Compound",
        "orientation": "SW → NE",
        "spotlight": "Balanced",
        "desc": "Classic 3-lane compound with A-Long, Mid Plaza, B-Tunnel and three breachable rooms.",
        "theme": {
            "floor": "#272c34",
            "floorIndoor": "#373a43",
            "wall": "#253147",
            "wallSide": "#3a3f47",
            "wallTop": "#8d949c",
            "coverWood": "#8b6a45",
            "coverStone": "#6b7079",
            "door": "#7c5c3e",
            "grid": "rgba(56, 189, 248, 0.055)",
            "accent": "#38bdf8",
            "keyLight": "#ffe6c4",
            "skyFill": "#9cc4ff",
            "groundBounce": "#2a2622",
            "shadowTint": [0.22, 0.28, 0.42],
            "tableTop": "#181c24",
            "style": "asphalt",
        },
        "callouts": [
            {"label": "A-SITE", "x": 46, "y": 21},
            {"label": "B-WAREHOUSE", "x": 46, "y": 43},
            {"label": "MID-COURT", "x": 32, "y": 31},
            {"label": "A-LONG", "x": 24, "y": 8},
            {"label": "B-TUNNEL", "x": 24, "y": 55},
            {"label": "CONNECTOR", "x": 32, "y": 19},
        ],
    },
    1: {
        "id": "sandgate",
        "name": "Sandgate",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Dust2 Trident",
        "orientation": "S → N",
        "spotlight": "Scout / Smoker",
        "desc": "South-to-North trident featuring smokeable Mid Doors, X-Box, Long A flash-bank and B Tunnels.",
        "theme": {
            "floor": "#9a8262",
            "floorIndoor": "#7a664d",
            "wall": "#6d573d",
            "wallSide": "#8d7456",
            "wallTop": "#c4b092",
            "coverWood": "#92673d",
            "coverStone": "#a8967d",
            "door": "#7c502b",
            "grid": "rgba(245, 198, 120, 0.06)",
            "accent": "#f59e0b",
            "keyLight": "#fff0d0",
            "skyFill": "#9fc5ff",
            "groundBounce": "#5f4c35",
            "shadowTint": [0.28, 0.26, 0.38],
            "tableTop": "#241d15",
            "style": "sandstone",
        },
        "callouts": [
            {"label": "A-PLAZA", "x": 50, "y": 23},
            {"label": "B-CITADEL", "x": 13, "y": 10},
            {"label": "MID-DOORS", "x": 29, "y": 27},
            {"label": "X-BOX", "x": 31, "y": 39},
            {"label": "A-LONG", "x": 54, "y": 41},
            {"label": "CATWALK", "x": 40, "y": 22},
            {"label": "B-TUNNELS", "x": 11, "y": 35},
        ],
    },
    2: {
        "id": "bazaar",
        "name": "Bazaar",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Mirage Market",
        "orientation": "E → W",
        "spotlight": "Smoker / Scout",
        "desc": "Carved East-to-West market plaza with a Watchtower room, Mid pillar and Jungle/Palace splits.",
        "theme": {
            "floor": "#a38361",
            "floorIndoor": "#81664c",
            "wall": "#785842",
            "wallSide": "#9d7a5e",
            "wallTop": "#cfb396",
            "coverWood": "#946238",
            "coverStone": "#b5a085",
            "door": "#7d4f2d",
            "grid": "rgba(251, 146, 60, 0.06)",
            "accent": "#fb923c",
            "keyLight": "#ffebd1",
            "skyFill": "#8fb8f5",
            "groundBounce": "#624632",
            "shadowTint": [0.27, 0.24, 0.37],
            "tableTop": "#241a15",
            "style": "sandstone",
        },
        "callouts": [
            {"label": "A-COURT", "x": 30, "y": 43},
            {"label": "B-MARKET", "x": 16, "y": 9},
            {"label": "MID-COURT", "x": 37, "y": 24},
            {"label": "WINDOW", "x": 21, "y": 28},
            {"label": "PALACE", "x": 44, "y": 44},
            {"label": "A-RAMP", "x": 44, "y": 53},
            {"label": "APARTMENTS", "x": 37, "y": 9},
        ],
    },
    3: {
        "id": "old_town",
        "name": "Old Town",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Inferno Banana",
        "orientation": "W → E",
        "spotlight": "Breacher",
        "desc": "Curved North Banana choke with vaultable Car versus a breachable Boiler, Library Closet and South Apartments wing.",
        "theme": {
            "floor": "#6d625a",
            "floorIndoor": "#5a4d47",
            "wall": "#6b4d44",
            "wallSide": "#8d6a5c",
            "wallTop": "#b58b75",
            "coverWood": "#865d3b",
            "coverStone": "#8c847c",
            "door": "#6f492d",
            "grid": "rgba(244, 114, 182, 0.05)",
            "accent": "#f472b6",
            "keyLight": "#ffd8b2",
            "skyFill": "#98b4e8",
            "groundBounce": "#49382e",
            "shadowTint": [0.25, 0.24, 0.36],
            "tableTop": "#21191a",
            "style": "cobble",
        },
        "callouts": [
            {"label": "B-FOUNTAIN", "x": 42, "y": 9},
            {"label": "A-PIAZZA", "x": 39, "y": 42},
            {"label": "BANANA", "x": 18, "y": 11},
            {"label": "BELL-MID", "x": 24, "y": 35},
            {"label": "BOILER", "x": 36, "y": 35},
            {"label": "APARTMENTS", "x": 24, "y": 52},
        ],
    },
    4: {
        "id": "reactor",
        "name": "Reactor",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Nuke / R6 Fortress",
        "orientation": "NW → SE",
        "spotlight": "Breacher / Smoker",
        "desc": "Diagonal fortress around a 2-door Central Reactor hub and two soft-wall drywall bomb chambers.",
        "theme": {
            "floor": "#3b4651",
            "floorIndoor": "#4a5663",
            "wall": "#2c3c4c",
            "wallSide": "#495d70",
            "wallTop": "#8ea1b3",
            "coverWood": "#78664e",
            "coverStone": "#6d7885",
            "door": "#526578",
            "grid": "rgba(34, 211, 238, 0.06)",
            "accent": "#22d3ee",
            "keyLight": "#e6f5ff",
            "skyFill": "#8ac6f2",
            "groundBounce": "#252f38",
            "shadowTint": [0.19, 0.27, 0.40],
            "tableTop": "#141d26",
            "style": "steel",
        },
        "callouts": [
            {"label": "A-HALL", "x": 46, "y": 11},
            {"label": "B-VAULT", "x": 19, "y": 40},
            {"label": "REACTOR", "x": 30, "y": 25},
            {"label": "NORTH-YARD", "x": 30, "y": 8},
            {"label": "WEST-YARD", "x": 8, "y": 30},
            {"label": "SILO", "x": 20, "y": 16},
        ],
    },
    5: {
        "id": "depot",
        "name": "Depot",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Cache Pinwheel",
        "orientation": "N → S",
        "spotlight": "Smoker / Scout",
        "desc": "Inverted North-to-South logistics yard with a CW/CCW pinwheel container mid, Squeaky and Vent flanks.",
        "theme": {
            "floor": "#343b42",
            "floorIndoor": "#434b54",
            "wall": "#313942",
            "wallSide": "#4c5661",
            "wallTop": "#8e98a3",
            "coverWood": "#856542",
            "coverStone": "#6e7780",
            "door": "#645748",
            "grid": "rgba(148, 163, 184, 0.06)",
            "accent": "#94a3b8",
            "keyLight": "#f2ede4",
            "skyFill": "#9db8dc",
            "groundBounce": "#292e33",
            "shadowTint": [0.22, 0.26, 0.36],
            "tableTop": "#171c22",
            "style": "asphalt",
        },
        "callouts": [
            {"label": "A-YARD", "x": 47, "y": 33},
            {"label": "B-CHECKERS", "x": 16, "y": 29},
            {"label": "PINWHEEL", "x": 31, "y": 24},
            {"label": "SQUEAKY", "x": 44, "y": 15},
            {"label": "VENT-ROOM", "x": 16, "y": 23},
            {"label": "A-MAIN", "x": 53, "y": 20},
        ],
    },
    6: {
        "id": "carousel",
        "name": "Carousel",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Ancient Sanctum Ring",
        "orientation": "S → N",
        "spotlight": "Breacher / Scout",
        "desc": "Continuous outer ring road around a 2-door breachable central Sanctum that cuts rotation time in half.",
        "theme": {
            "floor": "#414e44",
            "floorIndoor": "#333f37",
            "wall": "#2c4036",
            "wallSide": "#475c50",
            "wallTop": "#7f9484",
            "coverWood": "#786244",
            "coverStone": "#67786a",
            "door": "#5b5139",
            "grid": "rgba(52, 211, 153, 0.06)",
            "accent": "#34d399",
            "keyLight": "#eef5d8",
            "skyFill": "#8ac9be",
            "groundBounce": "#263329",
            "shadowTint": [0.19, 0.29, 0.30],
            "tableTop": "#14201b",
            "style": "moss",
        },
        "callouts": [
            {"label": "A-SHRINE", "x": 14, "y": 16},
            {"label": "B-RUINS", "x": 50, "y": 27},
            {"label": "SANCTUM", "x": 31, "y": 26},
            {"label": "WEST-RING", "x": 7, "y": 38},
            {"label": "EAST-RING", "x": 55, "y": 46},
            {"label": "NORTH-ARCH", "x": 33, "y": 13},
        ],
    },
    7: {
        "id": "switchyard",
        "name": "Switchyard",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Train Freight Yard",
        "orientation": "E → W",
        "spotlight": "Scout / Breacher",
        "desc": "Two parallel boxcar tracks extended by 1-tile vaultable flatcars, Pop-Dog Switch House and Signal Cabin.",
        "theme": {
            "floor": "#353642",
            "floorIndoor": "#424452",
            "wall": "#313244",
            "wallSide": "#4b4d63",
            "wallTop": "#8f92ab",
            "coverWood": "#7c6148",
            "coverStone": "#6f7185",
            "door": "#595566",
            "grid": "rgba(167, 139, 250, 0.055)",
            "accent": "#a78bfa",
            "keyLight": "#ede8ff",
            "skyFill": "#9ca6f2",
            "groundBounce": "#282733",
            "shadowTint": [0.23, 0.24, 0.40],
            "tableTop": "#181822",
            "style": "steel",
        },
        "callouts": [
            {"label": "A-DEPOT", "x": 29, "y": 8},
            {"label": "B-YARD", "x": 21, "y": 43},
            {"label": "POP-DOG", "x": 22, "y": 38},
            {"label": "SIGNAL", "x": 14, "y": 33},
            {"label": "NORTH-RAIL", "x": 44, "y": 11},
            {"label": "SOUTH-RAIL", "x": 43, "y": 52},
        ],
    },
    8: {
        "id": "canal",
        "name": "Canal",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Overpass Trench",
        "orientation": "SW → NE",
        "spotlight": "Scout / Smoker",
        "desc": "Vaultable drained canal trench with three bridges, Lockhouse hub, open A-Plaza and CQB B-Sluice.",
        "theme": {
            "floor": "#2d3b46",
            "floorIndoor": "#394854",
            "wall": "#22394a",
            "wallSide": "#3c5669",
            "wallTop": "#7f9aad",
            "coverWood": "#7b644a",
            "coverStone": "#697a85",
            "door": "#5c574d",
            "grid": "rgba(56, 189, 248, 0.065)",
            "accent": "#0ea5e9",
            "keyLight": "#e6f2ff",
            "skyFill": "#89c4f0",
            "groundBounce": "#212e36",
            "shadowTint": [0.18, 0.27, 0.39],
            "tableTop": "#131d26",
            "style": "asphalt",
        },
        "callouts": [
            {"label": "A-PLAZA", "x": 17, "y": 9},
            {"label": "B-SLUICE", "x": 46, "y": 39},
            {"label": "LOCKHOUSE", "x": 31, "y": 25},
            {"label": "W-BRIDGE", "x": 13, "y": 26},
            {"label": "E-BRIDGE", "x": 49, "y": 26},
            {"label": "CANAL", "x": 28, "y": 32},
        ],
    },
    9: {
        "id": "killhouse",
        "name": "Killhouse",
        "pool": "small",
        "width": 64,
        "height": 64,
        "inspiration": "Pool Day / Shoothouse",
        "orientation": "SE → NW",
        "spotlight": "Breacher CQB",
        "desc": "Compact 52×52 CQB training house with murder-window rooms, 4 breach doors and electric 2.5s first contact.",
        "theme": {
            "floor": "#31303f",
            "floorIndoor": "#3f3e52",
            "wall": "#33334c",
            "wallSide": "#4f4e6d",
            "wallTop": "#9291ad",
            "coverWood": "#946f49",
            "coverStone": "#73728a",
            "door": "#78583e",
            "grid": "rgba(251, 113, 133, 0.06)",
            "accent": "#fb7185",
            "keyLight": "#ffecee",
            "skyFill": "#a0b0ed",
            "groundBounce": "#2b2530",
            "shadowTint": [0.24, 0.23, 0.38],
            "tableTop": "#191826",
            "style": "asphalt",
        },
        "callouts": [
            {"label": "A-SHOOTHOUSE", "x": 42, "y": 10},
            {"label": "B-POOL-DECK", "x": 16, "y": 36},
            {"label": "KILLHOUSE", "x": 31, "y": 22},
            {"label": "N-RUNWAY", "x": 26, "y": 10},
            {"label": "S-RUNWAY", "x": 32, "y": 54},
            {"label": "MID-BREACH", "x": 31, "y": 36},
        ],
    },
    10: {
        "id": "bella_italia",
        "name": "Bella Italia",
        "pool": "large",
        "width": 128,
        "height": 128,
        "max_ticks": 1300,
        "inspiration": "CS Italy Market",
        "orientation": "S → N",
        "spotlight": "Scout / Breacher",
        "desc": "Sun-drenched 128×128 Tuscan market village with cobblestone alleys, cellar arches, terracotta roofs and grand piazza fights.",
        "theme": {
            "floor": "#8f8574",
            "floorIndoor": "#756756",
            "wall": "#9e7b5e",
            "wallSide": "#c49f7b",
            "wallTop": "#b55d40",
            "coverWood": "#7d5535",
            "coverStone": "#9e9484",
            "door": "#69442a",
            "grid": "rgba(217, 155, 82, 0.065)",
            "accent": "#d97706",
            "keyLight": "#ffdfa8",
            "skyFill": "#9cc4ff",
            "groundBounce": "#5e4a35",
            "shadowTint": [0.27, 0.25, 0.40],
            "tableTop": "#241d17",
            "style": "cobble",
        },
        "callouts": [
            {"label": "A-PIAZZA", "x": 93, "y": 54},
            {"label": "B-CELLAR", "x": 32, "y": 35},
            {"label": "BELL-TOWER", "x": 57, "y": 58},
            {"label": "W-APTS", "x": 34, "y": 76},
            {"label": "EAST-ST", "x": 96, "y": 46},
            {"label": "WINE-VAULT", "x": 14, "y": 41},
            {"label": "VILLA", "x": 108, "y": 109},
        ],
    },
    11: {
        "id": "corporate",
        "name": "Corporate",
        "pool": "large",
        "width": 112,
        "height": 112,
        "max_ticks": 1300,
        "inspiration": "CS Office Complex",
        "orientation": "W → E",
        "spotlight": "Breacher CQB",
        "desc": "Sprawling 112×112 corporate floorplan with blue-grey carpet wings, cubicle bays, mahogany desks, conference suites and breachable doors.",
        "theme": {
            "floor": "#4a5868",
            "floorIndoor": "#59697a",
            "wall": "#788591",
            "wallSide": "#a8b3bd",
            "wallTop": "#d5dde5",
            "coverWood": "#6b3c28",
            "coverStone": "#7e8a96",
            "door": "#5c3624",
            "grid": "rgba(125, 211, 252, 0.06)",
            "accent": "#0ea5e9",
            "keyLight": "#e8f8ff",
            "skyFill": "#a8d8f0",
            "groundBounce": "#2c3844",
            "shadowTint": [0.20, 0.27, 0.39],
            "tableTop": "#16202b",
            "style": "office",
        },
        "callouts": [
            {"label": "A-BOARDROOM", "x": 89, "y": 61},
            {"label": "B-PROJECTOR", "x": 68, "y": 20},
            {"label": "COURTYARD", "x": 15, "y": 56},
            {"label": "CUBICLES", "x": 64, "y": 63},
            {"label": "CONF-NW", "x": 22, "y": 27},
            {"label": "BREAKROOM", "x": 38, "y": 74},
            {"label": "DOCK", "x": 79, "y": 99},
        ],
    },
    12: {
        "id": "mirage_grand",
        "name": "Mirage Grand",
        "pool": "large",
        "width": 128,
        "height": 128,
        "max_ticks": 1400,
        "inspiration": "CS Mirage Full",
        "orientation": "E → W",
        "spotlight": "Smoker / Scout",
        "desc": "Full-scale 128×128 desert stronghold with golden sandstone courts, carved limestone facades, sniper nest, palace and cobalt trim.",
        "theme": {
            "floor": "#b0926a",
            "floorIndoor": "#8c7252",
            "wall": "#8d704e",
            "wallSide": "#b5966f",
            "wallTop": "#d9c2a0",
            "coverWood": "#8c5c33",
            "coverStone": "#baa688",
            "door": "#754b28",
            "grid": "rgba(59, 130, 246, 0.06)",
            "accent": "#2563eb",
            "keyLight": "#ffebd0",
            "skyFill": "#84b6fa",
            "groundBounce": "#665038",
            "shadowTint": [0.24, 0.26, 0.42],
            "tableTop": "#241d15",
            "style": "sandstone",
        },
        "callouts": [
            {"label": "A-SITE", "x": 53, "y": 84},
            {"label": "B-SITE", "x": 33, "y": 18},
            {"label": "WINDOW", "x": 38, "y": 62},
            {"label": "CONNECTOR", "x": 53, "y": 77},
            {"label": "PALACE", "x": 77, "y": 87},
            {"label": "B-APTS", "x": 68, "y": 19},
            {"label": "MARKET", "x": 23, "y": 43},
            {"label": "UNDERPASS", "x": 41, "y": 45},
        ],
    },
    13: {
        "id": "dust_valley",
        "name": "Dust Valley",
        "pool": "large",
        "width": 128,
        "height": 128,
        "max_ticks": 1500,
        "inspiration": "CS Dust2 Full",
        "orientation": "S → N",
        "spotlight": "Scout / Smoker",
        "desc": "Expansive 128×128 sun-bleached desert basin with sweeping A-Long duels, mid double-doors, short catwalk and deep B-tunnels.",
        "theme": {
            "floor": "#bd9f74",
            "floorIndoor": "#967d59",
            "wall": "#947451",
            "wallSide": "#bd9970",
            "wallTop": "#dec6a4",
            "coverWood": "#94643a",
            "coverStone": "#bfa989",
            "door": "#7a522d",
            "grid": "rgba(245, 158, 11, 0.06)",
            "accent": "#ea580c",
            "keyLight": "#fff4d9",
            "skyFill": "#92c0fa",
            "groundBounce": "#70593e",
            "shadowTint": [0.27, 0.25, 0.39],
            "tableTop": "#261f16",
            "style": "sandstone",
        },
        "callouts": [
            {"label": "A-SITE", "x": 102, "y": 38},
            {"label": "B-SITE", "x": 24, "y": 19},
            {"label": "MID-DOORS", "x": 57, "y": 49},
            {"label": "X-BOX", "x": 60, "y": 66},
            {"label": "A-LONG", "x": 110, "y": 72},
            {"label": "CATWALK", "x": 80, "y": 42},
            {"label": "UPPER-B", "x": 22, "y": 58},
            {"label": "LOWER-B", "x": 42, "y": 60},
        ],
    },
    14: {
        "id": "inferno_manor",
        "name": "Inferno Manor",
        "pool": "large",
        "width": 112,
        "height": 112,
        "max_ticks": 1400,
        "inspiration": "CS Inferno Full",
        "orientation": "W → E",
        "spotlight": "Breacher / Smoker",
        "desc": "Dusk-lit 112×112 brick manor featuring a contested Banana choke, cozy cobblestone lanes, boiler apartments and fountain ruins.",
        "theme": {
            "floor": "#7a685b",
            "floorIndoor": "#635147",
            "wall": "#7d4a3a",
            "wallSide": "#a3634e",
            "wallTop": "#ba7252",
            "coverWood": "#7d5333",
            "coverStone": "#94887c",
            "door": "#633e25",
            "grid": "rgba(251, 146, 60, 0.06)",
            "accent": "#f97316",
            "keyLight": "#ffcca0",
            "skyFill": "#8ca6e0",
            "groundBounce": "#4d362a",
            "shadowTint": [0.24, 0.22, 0.37],
            "tableTop": "#211714",
            "style": "cobble",
        },
        "callouts": [
            {"label": "A-PIAZZA", "x": 67, "y": 74},
            {"label": "B-FOUNTAIN", "x": 75, "y": 17},
            {"label": "BANANA", "x": 36, "y": 16},
            {"label": "BOILER", "x": 63, "y": 61},
            {"label": "LIBRARY", "x": 97, "y": 72},
            {"label": "APARTMENTS", "x": 41, "y": 94},
            {"label": "PIT", "x": 77, "y": 91},
        ],
    },
    15: {
        "id": "overpass_park",
        "name": "Overpass Park",
        "pool": "large",
        "width": 128,
        "height": 128,
        "max_ticks": 1300,
        "inspiration": "CS Overpass Full",
        "orientation": "SW → NE",
        "spotlight": "Scout / Smoker",
        "desc": "Layered 128×128 civic park & canal viaduct pairing crisp urban asphalt walkways, mossy concrete embankments and teal accents.",
        "theme": {
            "floor": "#41484d",
            "floorIndoor": "#4d575c",
            "wall": "#3c5459",
            "wallSide": "#587075",
            "wallTop": "#8ea3a6",
            "coverWood": "#785e42",
            "coverStone": "#6e7d7b",
            "door": "#4c5c5e",
            "grid": "rgba(20, 184, 166, 0.06)",
            "accent": "#14b8a6",
            "keyLight": "#e6f5f2",
            "skyFill": "#92c4e0",
            "groundBounce": "#283635",
            "shadowTint": [0.19, 0.28, 0.34],
            "tableTop": "#141f21",
            "style": "asphalt",
        },
        "callouts": [
            {"label": "A-TRUCK", "x": 42, "y": 21},
            {"label": "B-SLUICE", "x": 88, "y": 69},
            {"label": "RESTROOMS", "x": 45, "y": 48},
            {"label": "CONNECTOR", "x": 66, "y": 62},
            {"label": "BANK", "x": 64, "y": 34},
            {"label": "MONSTER", "x": 57, "y": 112},
            {"label": "PLAYGROUND", "x": 18, "y": 74},
        ],
    },
    16: {
        "id": "vertigo_deck",
        "name": "Vertigo Deck",
        "pool": "large",
        "width": 96,
        "height": 96,
        "max_ticks": 1200,
        "inspiration": "CS Vertigo Highrise",
        "orientation": "S → N",
        "spotlight": "Breacher / Scout",
        "desc": "High-altitude 96×96 skyscraper construction deck with brushed steel plates, unfinished drywall shafts and hazard-yellow barricades.",
        "theme": {
            "floor": "#454d56",
            "floorIndoor": "#575f69",
            "wall": "#5b626b",
            "wallSide": "#7c848f",
            "wallTop": "#b0b8c2",
            "coverWood": "#9e733b",
            "coverStone": "#757d87",
            "door": "#b58518",
            "grid": "rgba(250, 204, 21, 0.06)",
            "accent": "#eab308",
            "keyLight": "#fff6e0",
            "skyFill": "#91c9ff",
            "groundBounce": "#2e353d",
            "shadowTint": [0.21, 0.27, 0.40],
            "tableTop": "#171d24",
            "style": "steel",
        },
        "callouts": [
            {"label": "A-CRANE", "x": 74, "y": 36},
            {"label": "B-STAIRS", "x": 22, "y": 21},
            {"label": "W-ELEVATOR", "x": 30, "y": 45},
            {"label": "E-ELEVATOR", "x": 60, "y": 45},
            {"label": "CRANE-PAD", "x": 48, "y": 59},
            {"label": "A-RAMP", "x": 80, "y": 66},
            {"label": "B-SCAFFOLD", "x": 12, "y": 60},
        ],
    },
    17: {
        "id": "cobblestone",
        "name": "Cobblestone",
        "pool": "large",
        "width": 128,
        "height": 128,
        "max_ticks": 1300,
        "inspiration": "CS Cbble Castle",
        "orientation": "NW → SE",
        "spotlight": "Scout / Breacher",
        "desc": "Fortified 128×128 medieval castle keep with ashlar limestone ramparts, flagstone courtyards, dark oak timbers and long sightlines.",
        "theme": {
            "floor": "#7a766d",
            "floorIndoor": "#5f5b53",
            "wall": "#5d5a53",
            "wallSide": "#7f7b71",
            "wallTop": "#a8a296",
            "coverWood": "#5c3f26",
            "coverStone": "#8c877c",
            "door": "#4a321e",
            "grid": "rgba(214, 180, 128, 0.055)",
            "accent": "#c08457",
            "keyLight": "#ffebd2",
            "skyFill": "#9cb9e3",
            "groundBounce": "#3d3a33",
            "shadowTint": [0.23, 0.25, 0.36],
            "tableTop": "#1b1a17",
            "style": "cobble",
        },
        "callouts": [
            {"label": "A-CLOISTER", "x": 95, "y": 33},
            {"label": "B-PLATFORM", "x": 44, "y": 82},
            {"label": "DROP-ROOM", "x": 63, "y": 55},
            {"label": "GATEHOUSE", "x": 52, "y": 23},
            {"label": "TOWER", "x": 112, "y": 72},
            {"label": "CHICKEN-COOP", "x": 20, "y": 58},
            {"label": "LONG-A", "x": 68, "y": 16},
        ],
    },
    18: {
        "id": "ziggurat",
        "name": "Ziggurat",
        "pool": "large",
        "width": 112,
        "height": 112,
        "max_ticks": 1300,
        "inspiration": "CS Aztec / Ancient",
        "orientation": "N → S",
        "spotlight": "Smoker / Breacher",
        "desc": "Overgrown 112×112 jungle temple complex crafted from mossy weathered basalt, carved jade water channels and sunlit stone plazas.",
        "theme": {
            "floor": "#4e5c4d",
            "floorIndoor": "#3c473c",
            "wall": "#384d3f",
            "wallSide": "#526957",
            "wallTop": "#829980",
            "coverWood": "#6b5438",
            "coverStone": "#697d6e",
            "door": "#4f4631",
            "grid": "rgba(16, 185, 129, 0.06)",
            "accent": "#10b981",
            "keyLight": "#e9f5d5",
            "skyFill": "#7ec9be",
            "groundBounce": "#28382a",
            "shadowTint": [0.18, 0.30, 0.28],
            "tableTop": "#132118",
            "style": "moss",
        },
        "callouts": [
            {"label": "A-ALTAR", "x": 84, "y": 62},
            {"label": "B-SHRINE", "x": 29, "y": 65},
            {"label": "SANCTUM", "x": 56, "y": 56},
            {"label": "W-BRIDGE", "x": 22, "y": 43},
            {"label": "MID-BRIDGE", "x": 56, "y": 43},
            {"label": "E-BRIDGE", "x": 87, "y": 43},
            {"label": "TEMPLE", "x": 54, "y": 22},
        ],
    },
    19: {
        "id": "agency",
        "name": "Agency",
        "pool": "large",
        "width": 96,
        "height": 96,
        "max_ticks": 1000,
        "inspiration": "CS Agency Penthouse",
        "orientation": "E → W",
        "spotlight": "Breacher / Scout",
        "desc": "Sleek 96×96 glass-and-marble executive penthouse featuring dark polished stone floors, frosted slate partitions and warm brass trim.",
        "theme": {
            "floor": "#2b3038",
            "floorIndoor": "#383f4a",
            "wall": "#3c4654",
            "wallSide": "#5d6a7a",
            "wallTop": "#a3b0bf",
            "coverWood": "#6b472b",
            "coverStone": "#586270",
            "door": "#8c6f3e",
            "grid": "rgba(212, 175, 55, 0.06)",
            "accent": "#d4af37",
            "keyLight": "#fff2d9",
            "skyFill": "#94bdf5",
            "groundBounce": "#21252c",
            "shadowTint": [0.19, 0.23, 0.35],
            "tableTop": "#12151a",
            "style": "marble",
        },
        "callouts": [
            {"label": "A-HELIPAD", "x": 41, "y": 13},
            {"label": "B-ARCHIVE", "x": 37, "y": 63},
            {"label": "ATRIUM", "x": 50, "y": 41},
            {"label": "SECURITY", "x": 75, "y": 24},
            {"label": "EXECUTIVE", "x": 75, "y": 79},
            {"label": "VAULTS", "x": 12, "y": 72},
            {"label": "GALLERY", "x": 34, "y": 88},
        ],
    },
}

# maps-editor: custom maps and built-in overrides. sim/custom_maps.py is generated and
# absent in a clean checkout (0 custom maps). Custom ids start at NUM_MAPS and are only
# reachable by explicit map_id or the "custom" pool: "small"/"all" stay on built-in maps.
BUILTIN_MAP_CATALOG: dict[int, dict[str, object]] = dict(MAP_CATALOG)
try:
    from sim.custom_maps import BUILTIN_MAP_OVERRIDES, CUSTOM_MAP_CATALOG
except ModuleNotFoundError as exc:  # clean checkout, or sim/ imported outside the package
    if exc.name not in ("sim.custom_maps", "sim"):
        raise
    BUILTIN_MAP_OVERRIDES: dict[int, dict[str, object]] = {}
    CUSTOM_MAP_CATALOG: dict[int, dict[str, object]] = {}
MAP_CATALOG.update(BUILTIN_MAP_OVERRIDES)
MAP_CATALOG.update(CUSTOM_MAP_CATALOG)
NUM_CUSTOM_MAPS = len(CUSTOM_MAP_CATALOG)
NUM_TOTAL_MAPS = NUM_MAPS + NUM_CUSTOM_MAPS


def map_dims(map_id: int) -> tuple[int, int]:
    """Return active logical (width, height) dimensions for ``map_id`` (default 64x64)."""
    meta = MAP_CATALOG.get(int(map_id))
    if meta is not None:
        return (int(meta.get("width", 64)), int(meta.get("height", 64)))
    return (64, 64)


def default_max_ticks_for_dim(dim: int) -> int:
    """Fallback pre-plant round clock for unauthored maps (mirrors C99 ``ts_map_default_max_ticks_for_dim``)."""
    d = int(dim)
    if d <= 64:
        return DEFAULT_MAX_TICKS
    raw = DEFAULT_MAX_TICKS + 10 * (d - 64)
    return ((raw + 99) // 100) * 100


def default_max_ticks(map_id: int) -> int:
    """Default pre-plant round clock (20 Hz ticks) for ``map_id`` (mirrors C99 ``ts_map_default_max_ticks``)."""
    mid = int(map_id)
    meta = MAP_CATALOG.get(mid)
    if meta is not None and meta.get("max_ticks") is not None:
        return int(meta["max_ticks"])
    builtin = BUILTIN_MAP_CATALOG.get(mid)
    if builtin is not None and builtin.get("max_ticks") is not None:
        return int(builtin["max_ticks"])
    w, h = map_dims(mid)
    return default_max_ticks_for_dim(max(w, h))


def spec_max_ticks_bound(spec: object) -> int:
    """Upper bound on ``spec``'s resolved pre-plant ``max_ticks`` (mirrors C99 ``sanitize_spec``)."""
    mt = int(getattr(spec, "max_ticks", 0) or 0)
    if mt > 0:
        return mt
    sel = int(getattr(spec, "map_select", MAP_SELECT_EXPLICIT) or 0)
    if sel == MAP_SELECT_POOL_SMALL:
        return DEFAULT_MAX_TICKS
    if sel == MAP_SELECT_POOL_ALL:
        return max(default_max_ticks(m) for m in range(NUM_MAPS))
    return default_max_ticks(int(getattr(spec, "map_id", 0) or 0))


MAP_POOLS: dict[str, tuple[int, ...]] = {
    "classic": (0,),
    "small": tuple(range(NUM_SMALL_MAPS)),
    "large": tuple(range(NUM_SMALL_MAPS, NUM_MAPS)),
    "all": tuple(range(NUM_MAPS)),
    "spatial_train": (0, 2, 4, 5, 6, 7, 9),
    "spatial_heldout": (1, 3, 8),
    "large_train": (10, 11, 12, 13, 14, 15, 16),
    "large_heldout": (17, 18, 19),
    "nav_train": (0, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16),
}
if NUM_CUSTOM_MAPS:
    MAP_POOLS["custom"] = tuple(range(NUM_MAPS, NUM_TOTAL_MAPS))

# Disjoint held-out 128x128 hard-maze procedural evaluation benchmark (arch8..10).
PROC_EVAL_128_MAP_ID = 10
PROC_EVAL_128_SEED_START = 2_000_000_001
PROC_EVAL_128_SEED_END = 2_000_000_256


def predict_proc_hard_arch(map_seed: int, map_id: int = PROC_EVAL_128_MAP_ID) -> int:
    """Mirror ``ts_generate_proc_hard_topology`` SplitMix64 + xoroshiro128+ arch draw -> {8, 9, 10}."""
    m64 = 0xFFFFFFFFFFFFFFFF

    def _splitmix64(x: int) -> tuple[int, int]:
        x = (x + 0x9E3779B97F4A7C15) & m64
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
        return (z ^ (z >> 31)) & m64, x

    key = (
        ((int(map_seed) & 0xFFFFFFFF) << 32)
        ^ (((int(map_id) + 1) * 0x9E3779B97F4A7C15) & m64)
        ^ 0xB7E151628AED2A6A
    ) & m64
    s = (key ^ 0x517CC1B727220A95) & m64
    s0, s = _splitmix64(s)
    s1, _ = _splitmix64(s)
    if s0 == 0 and s1 == 0:
        s0 = 1
    return 8 + int(((s0 + s1) & m64) % 3)


def proc_eval_128_specs(
    *,
    count: int = 256,
    map_id: int = PROC_EVAL_128_MAP_ID,
    team_size: int = 5,
    extra_map_flags: int = 0,
    rule_flags: int | None = None,
) -> list[TSMutatorSpec]:
    """Return disjoint held-out ``proc_eval_128`` specs (seeds ``2_000_000_001..2_000_000_256``)."""
    max_n = PROC_EVAL_128_SEED_END - PROC_EVAL_128_SEED_START + 1
    if count <= 0 or count > max_n:
        raise ValueError(f"count must be in [1, {max_n}], got {count}")
    if int(extra_map_flags) & ~int(MAP_FLAG_D4_MASK | MAP_FLAG_SWAP_SITES):
        raise ValueError(f"extra_map_flags may only contain D4/SWAP bits, got {extra_map_flags:#x}")
    rf = int(DEFAULT_RULE_FLAGS) if rule_flags is None else int(rule_flags)
    specs: list[TSMutatorSpec] = []
    for offset in range(int(count)):
        specs.append(
            TSMutatorSpec(
                rule_flags=rf,
                team_size=int(team_size),
                map_id=int(map_id),
                map_select=MAP_SELECT_EXPLICIT,
                map_seed=PROC_EVAL_128_SEED_START + offset,
                map_flags=int(MAP_FLAG_PROC_HARD) | int(extra_map_flags),
            )
        )
    return specs


# PoE-style Map-Modifier Presets (id -> name, description, protocol)
MUTATOR_PRESETS: dict[int, dict[str, str]] = {
    0: {
        "id": "classic_5v5",
        "name": "Classic 5v5",
        "protocol": "Canonical",
        "desc": "5v5 tactical site assault & defense. 100° vision cones, 2× flank damage, smokes, HE frag grenades & sound rings.",
    },
    1: {
        "id": "total_blackout",
        "name": "Total Blackout",
        "protocol": "Protocol A/B",
        "desc": "Narrow 60° flashlight cones + 1.6× louder footstep ripples. Pure acoustic swarm stalking.",
    },
    2: {
        "id": "paper_walls",
        "name": "Paper Walls",
        "protocol": "Protocol B (Rule-Card)",
        "desc": "Thin cover blocks sightlines, but bullets pierce at 50% damage for wall-bang ambushes.",
    },
    3: {
        "id": "proximity_radio",
        "name": "Proximity Radio",
        "protocol": "Protocol B/C",
        "desc": "Teammate radar muted beyond 14 m unless actively pinged. Forces squad comms discipline.",
    },
    4: {
        "id": "ricochet_arena",
        "name": "Ricochet Breach",
        "protocol": "Protocol C (JEPA-TTT)",
        "desc": "Projectiles ricochet once off solid walls — unlocks bank-shot corner clears.",
    },
    5: {
        "id": "glass_cannon",
        "name": "Glass Cannon",
        "protocol": "Protocol A (Blind)",
        "desc": "0.35× HP, 1.25× speed, slippery 0.45 friction — ultra-fast lethal tactical duels.",
    },
    6: {
        "id": "friendly_fire",
        "name": "Friendly Fire ON",
        "protocol": "Protocol B (Rule-Card)",
        "desc": "Teammate bullets deal full damage — punishes sloppy stacking & forces clean crossfires.",
    },
    7: {
        "id": "swarm_8v8",
        "name": "Swarm 8v8",
        "protocol": "Zero-Shot Scale",
        "desc": "16 live agents contesting both sites simultaneously — stress-tests permutation-invariant policy.",
    },
    8: {
        "id": "explosive_breach",
        "name": "Explosive Breach",
        "protocol": "Protocol B (Rule-Card)",
        "desc": "HE frag grenades (ON by default in Classic 5v5): each Breacher carries 2 bouncing explosive frags alongside 2 flashes (ACT_HE=8); Scouts carry 1 smoke.",
    },
}

# Exact rule_flags mirror of C99 ts_preset_mutator(spec, preset_id, map_seed) for presets 0..8.
PRESET_RULE_FLAGS: dict[int, int] = {
    0: DEFAULT_RULE_FLAGS,
    1: DEFAULT_RULE_FLAGS,
    2: DEFAULT_RULE_FLAGS | RULE_PAPER_WALLS,
    3: DEFAULT_RULE_FLAGS | RULE_PROXIMITY_RADIO,
    4: DEFAULT_RULE_FLAGS | RULE_RICOCHET,
    5: DEFAULT_RULE_FLAGS,
    6: DEFAULT_RULE_FLAGS | RULE_FRIENDLY_FIRE,
    7: DEFAULT_RULE_FLAGS,
    8: DEFAULT_RULE_FLAGS | RULE_HE_GRENADES,
}

# Canonical zero-shot benchmark presets (0..7); opt-in modifier presets (>= 8) stay excluded from eval_v2 baselines.
BENCHMARK_PRESET_IDS: tuple[int, ...] = tuple(range(8))


class TSMutatorSpec(ctypes.Structure):
    _fields_ = [
        ("speed_mult", ctypes.c_float),
        ("hp_mult", ctypes.c_float),
        ("flank_dmg_mult", ctypes.c_float),
        ("fov_deg", ctypes.c_float),
        ("vision_range", ctypes.c_float),
        ("sound_range_mult", ctypes.c_float),
        ("radio_range", ctypes.c_float),
        ("rule_flags", ctypes.c_uint32),
        ("map_seed", ctypes.c_uint32),
        ("max_ticks", ctypes.c_uint16),
        ("capture_ticks", ctypes.c_uint16),
        ("defuse_ticks", ctypes.c_uint16),
        ("plant_fuse_ticks", ctypes.c_uint16),
        ("team_size", ctypes.c_uint8),
        ("action_delay_ticks", ctypes.c_uint8),
        ("smoke_duration_s", ctypes.c_uint8),
        ("protocol_b_card", ctypes.c_uint8),
        ("friction", ctypes.c_float),
        ("map_id", ctypes.c_uint8),
        ("map_select", ctypes.c_uint8),
        ("map_flags", ctypes.c_uint16),
        ("smoke_radius", ctypes.c_float),
        ("spread_mult_q4", ctypes.c_uint8),
        ("suppress_mult_q4", ctypes.c_uint8),
        ("mag_mult_q4", ctypes.c_uint8),
        ("weapon_lock", ctypes.c_uint8),
    ]


# Phase 2 per-tick privileged CTDE event ring (training-only; see TS_EV_* in tactiswarm_core.h)
MAX_EVENTS = 48
EV_NONE_AGENT = 0xFF
EV_FLASH_THROWN = 0
EV_FLASH_ENEMY_BLIND = 1
EV_FLASH_FRIENDLY_BLIND = 2
EV_FLASH_SELF_BLIND = 3
EV_KILL = 4
EV_SHIELD_BLOCK = 5
EV_DOOR_BREACH = 6
EV_HEAL_START = 7
EV_SCAVENGE = 8
EV_SUPPRESS_ASSIST = 9
EV_SMOKE_THROWN = 10
EV_SITE_ARMED = 11
EV_SITE_DEFUSED = 12
EV_FRIENDLY_FIRE = 13
EV_HELMET_DINK = 14
EV_VAULT = 15
EV_RELOAD_START = 16
NUM_EVENT_KINDS = 17
EVENT_KIND_NAMES = (
    "flash_thrown",
    "flash_enemy_blind",
    "flash_friendly_blind",
    "flash_self_blind",
    "kill",
    "shield_block",
    "door_breach",
    "heal_start",
    "scavenge",
    "suppress_assist",
    "smoke_thrown",
    "site_armed",
    "site_defused",
    "friendly_fire",
    "helmet_dink",
    "vault",
    "reload_start",
)
EVF_FLANK = 1 << 0
EVF_CROSSFIRE = 1 << 1
EVF_VICTIM_RELOADING = 1 << 2
EVF_VICTIM_BLINDED = 1 << 3
EVF_VICTIM_SUPPRESSED = 1 << 4
EVF_MELEE = 1 << 5
EVF_BACKSTAB = 1 << 6
EVF_PISTOL = 1 << 7
EVF_EXPOSED = 1 << 0
EVD_NONE = 0
EVD_HE = 1
EVD_SHIELD_RUSH = 2

# NumPy structured dtype mirroring the 16-byte C ``TSEvent``.
EVENT_DTYPE_FIELDS = [
    ("x", "<f4"),
    ("y", "<f4"),
    ("tick", "<u2"),
    ("kind", "u1"),
    ("actor", "u1"),
    ("target", "u1"),
    ("flags", "u1"),
    ("team", "u1"),
    ("detail", "u1"),
]


class TSEvent(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("tick", ctypes.c_uint16),
        ("kind", ctypes.c_uint8),
        ("actor", ctypes.c_uint8),
        ("target", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("team", ctypes.c_uint8),
        ("detail", ctypes.c_uint8),
    ]


COMMS_EVENT_DTYPE_FIELDS: list[tuple[str, str]] = [
    ("anchor_x", "<f4"),
    ("anchor_y", "<f4"),
    ("receiver_mask", "<u4"),
    ("tick", "<u2"),
    ("speaker", "u1"),
    ("team", "u1"),
    ("kind", "u1"),
    ("outcome", "u1"),
    ("payload", "u1"),
    ("flags", "u1"),
    ("addressee", "u1"),
    ("net_id", "u1"),
    ("_pad0", "u1"),
    ("_pad1", "u1"),
]


class TSCommsEvent(ctypes.Structure):
    _fields_ = [
        ("anchor_x", ctypes.c_float),
        ("anchor_y", ctypes.c_float),
        ("receiver_mask", ctypes.c_uint32),
        ("tick", ctypes.c_uint16),
        ("speaker", ctypes.c_uint8),
        ("team", ctypes.c_uint8),
        ("kind", ctypes.c_uint8),
        ("outcome", ctypes.c_uint8),
        ("payload", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("addressee", ctypes.c_uint8),
        ("net_id", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class TSCommsStats(ctypes.Structure):
    _fields_ = [
        ("calls_requested", ctypes.c_uint32 * 2),
        ("calls_delivered", ctypes.c_uint32 * 2),
        ("calls_direct", ctypes.c_uint32 * 2),
        ("calls_covered", ctypes.c_uint32 * 2),
        ("calls_expired", ctypes.c_uint32 * 2),
        ("calls_replaced", ctypes.c_uint32 * 2),
        ("calls_mask_failed", ctypes.c_uint32 * 2),
        ("collisions_lost", ctypes.c_uint32 * 2),
        ("net_busy_ticks", ctypes.c_uint32 * 2),
        ("voice_sound_drops", ctypes.c_uint32 * 2),
        ("token_drops", ctypes.c_uint32 * 2),
        ("k2_token_drops", ctypes.c_uint32 * 2),
        ("flank_kills", ctypes.c_uint32 * 2),
        ("total_kills", ctypes.c_uint32 * 2),
        ("calls_during_duel", ctypes.c_uint32 * 2),
        ("calls_in_clutch", ctypes.c_uint32 * 2),
    ]


class TSEpisodeStats(ctypes.Structure):
    _fields_ = [
        ("shots_fired", ctypes.c_uint32),
        ("hits_landed", ctypes.c_uint32),
        ("flank_hits", ctypes.c_uint32),
        ("kills_blue", ctypes.c_uint32),
        ("kills_red", ctypes.c_uint32),
        ("smokes_thrown", ctypes.c_uint32),
        ("smoke_los_blocks", ctypes.c_uint32),
        ("crossfire_assists", ctypes.c_uint32),
        ("pings_sent", ctypes.c_uint32),
        ("friendly_fire_hits", ctypes.c_uint32),
        ("reloads_started", ctypes.c_uint32),
        ("suppression_assists", ctypes.c_uint32),
        ("cover_blocks", ctypes.c_uint32),
        ("doors_breached", ctypes.c_uint32),
        ("flashes_thrown", ctypes.c_uint32),
        ("enemies_blinded", ctypes.c_uint32),
        ("helmet_dinks", ctypes.c_uint32),
        ("hp_healed", ctypes.c_float),
        ("weapons_scavenged", ctypes.c_uint32),
        ("vaults_performed", ctypes.c_uint32),
        ("shield_blocks", ctypes.c_uint32),
        ("friendly_blinds", ctypes.c_uint32),
        ("friendly_blinds_blue", ctypes.c_uint32),
        ("friendly_blinds_red", ctypes.c_uint32),
        ("self_blinds", ctypes.c_uint32),
        ("flashes_blue", ctypes.c_uint32),
        ("flashes_red", ctypes.c_uint32),
        ("enemies_blinded_by_blue", ctypes.c_uint32),
        ("enemies_blinded_by_red", ctypes.c_uint32),
        ("smoke_los_blocks_blue", ctypes.c_uint32),
        ("smoke_los_blocks_red", ctypes.c_uint32),
        ("cover_blocks_blue", ctypes.c_uint32),
        ("cover_blocks_red", ctypes.c_uint32),
        ("shield_blocks_blue", ctypes.c_uint32),
        ("shield_blocks_red", ctypes.c_uint32),
        ("armed_site", ctypes.c_uint8),
        ("defused", ctypes.c_uint8),
        ("detonated", ctypes.c_uint8),
        ("win_reason", ctypes.c_uint8),
        ("winner", ctypes.c_int8),
        ("_pad", ctypes.c_uint8 * 3),
        ("he_enemy_dmg_blue", ctypes.c_float),
        ("he_enemy_dmg_red", ctypes.c_float),
        ("he_self_dmg", ctypes.c_float),
        ("he_ff_dmg", ctypes.c_float),
        ("he_thrown_blue", ctypes.c_uint16),
        ("he_thrown_red", ctypes.c_uint16),
        ("he_kills_blue", ctypes.c_uint16),
        ("he_kills_red", ctypes.c_uint16),
        ("he_doors_breached", ctypes.c_uint16),
        ("he_self_kills", ctypes.c_uint16),
        ("he_team_kills", ctypes.c_uint16),
        ("_pad_he", ctypes.c_uint16),
    ]


class TSRenderSnapshot(ctypes.Structure):
    _fields_ = [
        ("tick", ctypes.c_uint16),
        ("max_ticks", ctypes.c_uint16),
        ("fuse_remaining", ctypes.c_uint16),
        ("plant_fuse_ticks", ctypes.c_uint16),
        ("defuse_ticks", ctypes.c_uint16),
        ("armed_site", ctypes.c_uint8),
        ("done", ctypes.c_uint8),
        ("winner", ctypes.c_int8),
        ("win_reason", ctypes.c_uint8),
        ("team_size", ctypes.c_uint8),
        ("n_agents", ctypes.c_uint8),
        ("site_a", ctypes.c_float * 3),
        ("site_b", ctypes.c_float * 3),
        ("site_a_prog", ctypes.c_float),
        ("site_b_prog", ctypes.c_float),
        ("defuse_prog", ctypes.c_float),
        ("fov_deg", ctypes.c_float),
        ("vision_range", ctypes.c_float),
        ("rule_flags", ctypes.c_uint32),
        ("ax", ctypes.c_float * MAX_AGENTS),
        ("ay", ctypes.c_float * MAX_AGENTS),
        ("aaim", ctypes.c_float * MAX_AGENTS),
        ("ahp", ctypes.c_float * MAX_AGENTS),
        ("amax_hp", ctypes.c_float * MAX_AGENTS),
        ("astamina", ctypes.c_float * MAX_AGENTS),
        ("ateam", ctypes.c_uint8 * MAX_AGENTS),
        ("arole", ctypes.c_uint8 * MAX_AGENTS),
        ("aalive", ctypes.c_uint8 * MAX_AGENTS),
        ("asmokes", ctypes.c_uint8 * MAX_AGENTS),
        ("alast_act", ctypes.c_uint8 * MAX_AGENTS),
        ("aaim_spread", ctypes.c_float * MAX_AGENTS),
        ("areload_prog", ctypes.c_float * MAX_AGENTS),
        ("aammo", ctypes.c_uint8 * MAX_AGENTS),
        ("amax_ammo", ctypes.c_uint8 * MAX_AGENTS),
        ("aweapon", ctypes.c_uint8 * MAX_AGENTS),
        ("asuppression", ctypes.c_float * MAX_AGENTS),
        ("ain_cover", ctypes.c_uint8 * MAX_AGENTS),
        ("aarmor", ctypes.c_float * MAX_AGENTS),
        ("amax_armor", ctypes.c_float * MAX_AGENTS),
        ("amed_pool", ctypes.c_float * MAX_AGENTS),
        ("ahas_helmet", ctypes.c_uint8 * MAX_AGENTS),
        ("acrouched", ctypes.c_uint8 * MAX_AGENTS),
        ("avaulting", ctypes.c_uint8 * MAX_AGENTS),
        ("ablind_ticks", ctypes.c_uint8 * MAX_AGENTS),
        ("ahealing_target", ctypes.c_int8 * MAX_AGENTS),
        ("ashield_hp", ctypes.c_float * MAX_AGENTS),
        ("amax_shield_hp", ctypes.c_float * MAX_AGENTS),
        ("ashield_up", ctypes.c_uint8 * MAX_AGENTS),
        ("ray_end_x", ctypes.c_float * (MAX_AGENTS * NUM_RAYS)),
        ("ray_end_y", ctypes.c_float * (MAX_AGENTS * NUM_RAYS)),
        ("smoke_xyr", ctypes.c_float * (MAX_SMOKES * 3)),
        ("smoke_ttl", ctypes.c_uint16 * MAX_SMOKES),
        ("smoke_active", ctypes.c_uint8 * MAX_SMOKES),
        ("sound_xyr", ctypes.c_float * (MAX_SOUNDS * 3)),
        ("sound_ttl", ctypes.c_uint16 * MAX_SOUNDS),
        ("sound_kind", ctypes.c_uint8 * MAX_SOUNDS),
        ("sound_active", ctypes.c_uint8 * MAX_SOUNDS),
        ("ping_xy", ctypes.c_float * (MAX_PINGS * 2)),
        ("ping_team", ctypes.c_uint8 * MAX_PINGS),
        ("ping_active", ctypes.c_uint8 * MAX_PINGS),
        ("bullet_xy", ctypes.c_float * (MAX_BULLETS * 2)),
        ("bullet_team", ctypes.c_uint8 * MAX_BULLETS),
        ("bullet_active", ctypes.c_uint8 * MAX_BULLETS),
        ("tracer_xy", ctypes.c_float * (MAX_TRACERS * 4)),
        ("tracer_hit_kind", ctypes.c_uint8 * MAX_TRACERS),
        ("tracer_weapon", ctypes.c_uint8 * MAX_TRACERS),
        ("tracer_team", ctypes.c_uint8 * MAX_TRACERS),
        ("tracer_count", ctypes.c_uint8),
        ("map_dirty", ctypes.c_uint8),
        ("map_id", ctypes.c_uint8),
        ("_pad_snap", ctypes.c_uint8),
        ("flash_xy", ctypes.c_float * (MAX_FLASHES * 2)),
        ("flash_ttl", ctypes.c_uint16 * MAX_FLASHES),
        ("flash_popped", ctypes.c_uint8 * MAX_FLASHES),
        ("flash_team", ctypes.c_uint8 * MAX_FLASHES),
        ("flash_active", ctypes.c_uint8 * MAX_FLASHES),
        ("drop_xy", ctypes.c_float * (MAX_DROPS * 2)),
        ("drop_weapon", ctypes.c_uint8 * MAX_DROPS),
        ("drop_ammo", ctypes.c_uint8 * MAX_DROPS),
        ("drop_active", ctypes.c_uint8 * MAX_DROPS),
        ("stats", TSEpisodeStats),
        ("aactive_slot", ctypes.c_uint8 * MAX_AGENTS),
        ("aprimary_weapon", ctypes.c_uint8 * MAX_AGENTS),
        ("aprimary_mag", ctypes.c_uint8 * MAX_AGENTS),
        ("aprimary_reserve", ctypes.c_uint8 * MAX_AGENTS),
        ("apistol_mag", ctypes.c_uint8 * MAX_AGENTS),
        ("apistol_reserve", ctypes.c_uint8 * MAX_AGENTS),
        ("amelee_anim", ctypes.c_uint8 * MAX_AGENTS),
        ("adraw_cd", ctypes.c_uint8 * MAX_AGENTS),
        ("ain_smoke", ctypes.c_uint8 * MAX_AGENTS),
        ("drop_reserve", ctypes.c_uint8 * MAX_DROPS),
        ("tracer_owner", ctypes.c_uint8 * MAX_TRACERS),
        ("aevade_kind", ctypes.c_uint8 * MAX_AGENTS),
        ("aevade_ticks", ctypes.c_uint8 * MAX_AGENTS),
        ("agun_ready_cd", ctypes.c_uint8 * MAX_AGENTS),
        ("asteady_focus_q8", ctypes.c_uint8 * MAX_AGENTS),
        ("adyn_flags", ctypes.c_uint8 * MAX_AGENTS),
        ("ahe_charges", ctypes.c_uint8 * MAX_AGENTS),
    ]


@dataclass
class BatchObs:
    """Zero-copy structured observation batch returned by TactiSwarmVecEnv."""
    self_obs: object        # np.ndarray [N, MAX_AGENTS, 70] float32
    ray_obs: object         # np.ndarray [N, MAX_AGENTS, 24, 2] float32
    tokens: object          # np.ndarray [N, MAX_AGENTS, 32, 25] float32
    token_mask: object      # np.ndarray [N, MAX_AGENTS, 32] uint8
    rule_card: object       # np.ndarray [N, 16] float32
    global_state: object    # np.ndarray [N, 128] float32
    nav_obs: object = None  # optional np.ndarray [N, MAX_AGENTS, 32] float32 (Tier 2A + Spatial R3 + Comms M1)
    audio_obs: object = None  # optional np.ndarray [N, MAX_AGENTS, 2, 32] float32 (Slice CT-4)
    vis_obs: object = None    # optional np.ndarray [N, MAX_AGENTS, 64, 64, 3] float32 patch-major (Slice CT-4)
    slam_obs: object = None   # optional [N, MAX_AGENTS, 16, 16, 3] float32 (Spatial R4a)
    callout_mask: object = None  # optional [N, MAX_AGENTS, 20] uint8 (Team Comms RFC M2)
    env_dims: object = None  # optional [N] float32 logical map dim in meters (64/96/112/128)


def slice_batch_obs(
    obs: BatchObs,
    idx: Any,
    *,
    drop_global_state: bool = False,
) -> BatchObs:
    """Zero-copy env-axis slice of ``BatchObs`` via ``dataclasses.replace`` (preserves all optional fields)."""
    return replace(
        obs,
        self_obs=obs.self_obs[idx],
        ray_obs=obs.ray_obs[idx],
        tokens=obs.tokens[idx],
        token_mask=obs.token_mask[idx],
        rule_card=obs.rule_card[idx],
        global_state=None if (drop_global_state or obs.global_state is None) else obs.global_state[idx],
        nav_obs=None if obs.nav_obs is None else obs.nav_obs[idx],
        audio_obs=None if obs.audio_obs is None else obs.audio_obs[idx],
        vis_obs=None if obs.vis_obs is None else obs.vis_obs[idx],
        slam_obs=None if obs.slam_obs is None else obs.slam_obs[idx],
        callout_mask=None if obs.callout_mask is None else obs.callout_mask[idx],
        env_dims=None if obs.env_dims is None else obs.env_dims[idx],
    )


def encode_sim_move_dir(move_dir: Any, ego_move_frame: bool) -> Any:
    """Encode ``move_dir`` action(s) with ``MOVE_EGO_FLAG`` (0x80) when ``ego_move_frame`` is True.

    Supports Python ``int``, NumPy scalars/arrays, and ``torch.Tensor`` without importing torch.
    Idle (0) and out-of-range values remain 0; nonzero directions 1..8 have ``0x80`` ORed.
    When ``ego_move_frame`` is False, returns ``move_dir`` unchanged.
    """
    if not ego_move_frame:
        return move_dir
    if isinstance(move_dir, bool):
        return 0
    if isinstance(move_dir, int):
        if move_dir < 0 or move_dir > 0xFF:
            return 0
        d = move_dir & 0x7F
        return (d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0
    # Duck-typed torch.Tensor branch (avoids top-level torch import)
    if hasattr(move_dir, "bitwise_or") and hasattr(move_dir, "to"):
        if str(getattr(move_dir, "dtype", "")) == "torch.bool":
            return move_dir.to(dtype=move_dir.dtype) & False
        in_range = (move_dir >= 0) & (move_dir <= 0xFF)
        d = move_dir & 0x7F
        valid = in_range & (d >= 1) & (d < NUM_MOVE_DIRS)
        valid_t = valid.to(dtype=d.dtype)
        return (d * valid_t).bitwise_or(valid_t * MOVE_EGO_FLAG)
    # Duck-typed NumPy scalar or ndarray branch
    if hasattr(move_dir, "dtype") and hasattr(move_dir, "astype"):
        dtype = move_dir.dtype
        if type(move_dir).__name__ != "ndarray" and getattr(move_dir, "ndim", -1) == 0:
            if dtype.kind == "b":
                return dtype.type(0)
            val = int(move_dir)
            if val < 0 or val > 0xFF:
                return dtype.type(0)
            d = val & 0x7F
            return dtype.type((d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0)
        if dtype.kind == "b":
            return move_dir * dtype.type(0)
        in_range = (move_dir >= 0) & (move_dir <= 0xFF)
        d = move_dir & dtype.type(0x7F)
        valid = in_range & (d >= 1) & (d < NUM_MOVE_DIRS)
        valid_a = valid.astype(dtype, copy=False)
        return (d * valid_a) | (valid_a * dtype.type(MOVE_EGO_FLAG))
    val = int(move_dir)
    if val < 0 or val > 0xFF:
        return 0
    d = val & 0x7F
    return (d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0


def clamp_human_move_dir(raw_move_dir: int) -> int:
    """Sanitize a human ``move_dir`` while preserving ``MOVE_EGO_FLAG`` (0x80) on nonzero directions.

    Matches ``viewer/live_frame_builder.js:clampHumanMoveDir``: values outside ``0..0xFF`` or
    non-integers collapse to ``0``; nonzero directions are clamped to ``1..8`` with ``0x80`` kept.
    """
    if not isinstance(raw_move_dir, int) or isinstance(raw_move_dir, bool):
        return 0
    if raw_move_dir < 0 or raw_move_dir > 0xFF:
        return 0
    ego_bit = MOVE_EGO_FLAG if (raw_move_dir & MOVE_EGO_FLAG) != 0 else 0
    d = max(0, min(NUM_MOVE_DIRS - 1, raw_move_dir & 0x7F))
    return (d | ego_bit) if d > 0 else 0
