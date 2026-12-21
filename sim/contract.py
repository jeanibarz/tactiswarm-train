"""Shared Python constants, preset mutators, and ctypes ABI structs for TactiSwarm 2D."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from typing import Any

ABI_VERSION = 5

MAP_W = 64
MAP_H = 64
MAP_CELLS = MAP_W * MAP_H
NUM_SMALL_MAPS = 10
NUM_MAPS = 10

MAP_SELECT_EXPLICIT = 0
MAP_SELECT_POOL_SMALL = 1
MAP_SELECT_POOL_ALL = 2
MAP_FLAG_CANONICAL = 1 << 0
MAP_FLAG_LEGACY_1F = 0x3F80
MAX_PER_TEAM = 12
MAX_AGENTS = MAX_PER_TEAM * 2
MAX_SMOKES = 12
MAX_SOUNDS = 16
MAX_PINGS = 8
MAX_BULLETS = 32
MAX_TRACERS = 48
MAX_FLASHES = 8
MAX_DROPS = 24

PHYSICS_HZ = 60
POLICY_HZ = 20
DEFAULT_MAX_TICKS = 700

SELF_OBS_DIM = 69
NUM_RAYS = 24
RAY_FEAT_DIM = 2
MAX_TOKENS = 32
TOKEN_DIM = 24
RULE_CARD_DIM = 16
GLOBAL_STATE_DIM = 128
NAV_OBS_DIM = 32
CRITIC_MAP_DIM = 54
NUM_REW_COMPS = 6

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

# Spatial R4: Honest-View Geometric SLAM Ledger & 16-Region Nav Cache
SLAM_GRID = 16
SLAM_CELLS = 256
SLAM_CHANNELS = 3
SLAM_DECAY_VISITED = 0.9965
SLAM_DECAY_CLEARED = 0.990
SUBGOAL_GRID = 4
NUM_SUBGOAL_REGIONS = 16
SUBGOAL_COMPASS_DIM = 6
REGION_STATIC_DIM = 6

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

# Read-only AutoPosture state bits returned by ts_batch_get_auto_posture_flags (zero ABI change)
AUTO_POSTURE_FLAG_IN_COVER = 1
AUTO_POSTURE_FLAG_TEMP_POSTURE = 2
AUTO_POSTURE_FLAG_EVADE = 4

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
RULE_HE_GRENADES = 1 << 23
RULE_DYNAMIC_MOVEMENT = 1 << 24  # RFC #188 move-vs-shoot fire discipline (opt-in)
# Bit 25 reserved for RULE_BLIND_FIRE; bit 27 reserved for RULE_POSTURE_CONTROL
RULE_TEAM_COMMS = 1 << 26  # Team Communication RFC v7 (opt-in until Slice 8b)
RULE_COMMS_VOICE_ONLY = 1 << 28  # RFC v7 §8 Q1: voice-only preset (disables K2 auto contact sharing)
RULE_LEGACY_ACOUSTICS = 1 << 29  # Opt-out: restore unoccluded omnidirectional sound hearing through walls and closed doors
RULE_LEGACY_FLASH = 1 << 30  # Opt-out: restore legacy binary flashbang cone (40t/18t) and flat 3.0m blind range
# Opt-out bits that revert live simulator physics to an earlier era (excluded from current-era showcase rankings).
LEGACY_PHYSICS_MASK = RULE_LEGACY_DEFUSE | RULE_LEGACY_ACOUSTICS | RULE_LEGACY_FLASH
# Monotonic default-ON physics era stamped onto eval_v2 JSON reports so stale evals never silently
# outrank evaluations run on newer default-ON mechanics:
#   0 = pre-stamp evals (missing field) or any eval with LEGACY_PHYSICS_MASK set
#   2 = 2026-12-20 default-ON realism stack (#467 acoustics, #474 flash, #478 aim punch, #479 door wallbang)
CURRENT_PHYSICS_ERA = 3
# Default rule_flags set by C99 ts_default_mutator (Slice H2c: HE grenades ON by default;
# callers passing explicit rule_flags=RULE_NONE still get bit-exact legacy non-HE behavior).
DEFAULT_RULE_FLAGS = RULE_HE_GRENADES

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

# Curated Tactical Map Catalog (IDs 0..9 = small pool; room for 10..19 large later)
MAP_CATALOG: dict[int, dict[str, object]] = {
    0: {
        "id": "outpost",
        "name": "Outpost",
        "pool": "small",
        "inspiration": "Classic Compound",
        "orientation": "SW → NE",
        "spotlight": "Balanced",
        "desc": "Classic 3-lane compound with A-Long, Mid Plaza, B-Tunnel and three breachable rooms.",
        "theme": {"floor": "#101929", "wall": "#253147", "grid": "rgba(56, 189, 248, 0.055)", "accent": "#38bdf8"},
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
        "inspiration": "Dust2 Trident",
        "orientation": "S → N",
        "spotlight": "Scout / Smoker",
        "desc": "South-to-North trident featuring smokeable Mid Doors, X-Box, Long A flash-bank and B Tunnels.",
        "theme": {"floor": "#1d1914", "wall": "#403528", "grid": "rgba(245, 198, 120, 0.06)", "accent": "#f59e0b"},
        "callouts": [
            {"label": "A-PLAZA", "x": 51, "y": 22},
            {"label": "B-CITADEL", "x": 12, "y": 22},
            {"label": "MID-DOORS", "x": 32, "y": 28},
            {"label": "A-LONG", "x": 53, "y": 43},
            {"label": "CATWALK", "x": 41, "y": 23},
            {"label": "B-TUNNELS", "x": 11, "y": 40},
        ],
    },
    2: {
        "id": "bazaar",
        "name": "Bazaar",
        "pool": "small",
        "inspiration": "Mirage Market",
        "orientation": "E → W",
        "spotlight": "Smoker / Scout",
        "desc": "Open East-to-West market plaza overlooked by a 6m vaultable Watchtower Window and Jungle/Palace splits.",
        "theme": {"floor": "#1d1715", "wall": "#43312b", "grid": "rgba(251, 146, 60, 0.06)", "accent": "#fb923c"},
        "callouts": [
            {"label": "A-COURT", "x": 27, "y": 42},
            {"label": "B-MARKET", "x": 16, "y": 21},
            {"label": "MID-FOUNTAIN", "x": 36, "y": 24},
            {"label": "WINDOW", "x": 22, "y": 31},
            {"label": "PALACE", "x": 41, "y": 47},
            {"label": "APARTMENTS", "x": 37, "y": 8},
        ],
    },
    3: {
        "id": "old_town",
        "name": "Old Town",
        "pool": "small",
        "inspiration": "Inferno Banana",
        "orientation": "W → E",
        "spotlight": "Breacher",
        "desc": "Curved North Banana choke with vaultable Car versus a 3-door breachable South Apartments wing.",
        "theme": {"floor": "#1b1619", "wall": "#3f2f35", "grid": "rgba(244, 114, 182, 0.05)", "accent": "#f472b6"},
        "callouts": [
            {"label": "B-FOUNTAIN", "x": 46, "y": 20},
            {"label": "A-PIAZZA", "x": 46, "y": 44},
            {"label": "BANANA", "x": 26, "y": 7},
            {"label": "BELL-MID", "x": 22, "y": 32},
            {"label": "BOILER", "x": 38, "y": 32},
            {"label": "APARTMENTS", "x": 27, "y": 47},
        ],
    },
    4: {
        "id": "reactor",
        "name": "Reactor",
        "pool": "small",
        "inspiration": "Nuke / R6 Fortress",
        "orientation": "NW → SE",
        "spotlight": "Breacher / Smoker",
        "desc": "Diagonal fortress around a 4-door Central Reactor hub and two soft-wall drywall bomb chambers.",
        "theme": {"floor": "#101a22", "wall": "#263848", "grid": "rgba(34, 211, 238, 0.06)", "accent": "#22d3ee"},
        "callouts": [
            {"label": "A-HALL", "x": 50, "y": 15},
            {"label": "B-VAULT", "x": 21, "y": 57},
            {"label": "REACTOR", "x": 31, "y": 26},
            {"label": "NORTH-YARD", "x": 38, "y": 13},
            {"label": "WEST-YARD", "x": 14, "y": 36},
            {"label": "SILO", "x": 18, "y": 19},
        ],
    },
    5: {
        "id": "depot",
        "name": "Depot",
        "pool": "small",
        "inspiration": "Cache Pinwheel",
        "orientation": "N → S",
        "spotlight": "Smoker / Scout",
        "desc": "Inverted North-to-South logistics yard with a CW/CCW pinwheel container mid, Squeaky and Vent flanks.",
        "theme": {"floor": "#15191d", "wall": "#313942", "grid": "rgba(148, 163, 184, 0.06)", "accent": "#94a3b8"},
        "callouts": [
            {"label": "A-YARD", "x": 49, "y": 34},
            {"label": "B-CHECKERS", "x": 13, "y": 39},
            {"label": "PINWHEEL", "x": 31, "y": 25},
            {"label": "SQUEAKY", "x": 54, "y": 21},
            {"label": "VENT-ROOM", "x": 16, "y": 31},
            {"label": "A-MAIN", "x": 47, "y": 21},
        ],
    },
    6: {
        "id": "carousel",
        "name": "Carousel",
        "pool": "small",
        "inspiration": "Ancient Sanctum Ring",
        "orientation": "S → N",
        "spotlight": "Breacher / Scout",
        "desc": "Continuous outer ring road around a 4-door breachable central Sanctum that cuts rotation time in half.",
        "theme": {"floor": "#101c18", "wall": "#253e35", "grid": "rgba(52, 211, 153, 0.06)", "accent": "#34d399"},
        "callouts": [
            {"label": "A-SHRINE", "x": 11, "y": 16},
            {"label": "B-RUINS", "x": 52, "y": 16},
            {"label": "SANCTUM", "x": 31, "y": 25},
            {"label": "WEST-RING", "x": 12, "y": 42},
            {"label": "EAST-RING", "x": 52, "y": 42},
            {"label": "NORTH-ARCH", "x": 31, "y": 14},
        ],
    },
    7: {
        "id": "switchyard",
        "name": "Switchyard",
        "pool": "small",
        "inspiration": "Train Freight Yard",
        "orientation": "E → W",
        "spotlight": "Scout / Breacher",
        "desc": "Four parallel boxcar tracks extended by 1-tile vaultable flatcars, Pop-Dog Switch House and Signal Cabin.",
        "theme": {"floor": "#16161e", "wall": "#313244", "grid": "rgba(167, 139, 250, 0.055)", "accent": "#a78bfa"},
        "callouts": [
            {"label": "A-DEPOT", "x": 18, "y": 20},
            {"label": "B-YARD", "x": 18, "y": 43},
            {"label": "POP-DOG", "x": 49, "y": 31},
            {"label": "SIGNAL", "x": 14, "y": 31},
            {"label": "NORTH-RAIL", "x": 35, "y": 10},
            {"label": "SOUTH-RAIL", "x": 35, "y": 53},
        ],
    },
    8: {
        "id": "canal",
        "name": "Canal",
        "pool": "small",
        "inspiration": "Overpass Trench",
        "orientation": "SW → NE",
        "spotlight": "Scout / Smoker",
        "desc": "Vaultable drained canal trench with two 1-smoke bridges, Lockhouse hub, open A-Plaza and CQB B-Sluice.",
        "theme": {"floor": "#0f1b24", "wall": "#22394a", "grid": "rgba(56, 189, 248, 0.065)", "accent": "#0ea5e9"},
        "callouts": [
            {"label": "A-PLAZA", "x": 22, "y": 21},
            {"label": "B-SLUICE", "x": 49, "y": 50},
            {"label": "LOCKHOUSE", "x": 31, "y": 23},
            {"label": "W-BRIDGE", "x": 16, "y": 31},
            {"label": "E-BRIDGE", "x": 46, "y": 31},
            {"label": "CANAL", "x": 10, "y": 31},
        ],
    },
    9: {
        "id": "killhouse",
        "name": "Killhouse",
        "pool": "small",
        "inspiration": "Pool Day / Shoothouse",
        "orientation": "SE → NW",
        "spotlight": "Breacher CQB",
        "desc": "Compact 52×52 CQB training house with murder-window rooms, 8 breach doors and electric 2.5s first contact.",
        "theme": {"floor": "#151521", "wall": "#33334c", "grid": "rgba(251, 113, 133, 0.06)", "accent": "#fb7185"},
        "callouts": [
            {"label": "A-SHOOTHOUSE", "x": 46, "y": 23},
            {"label": "B-POOL-DECK", "x": 16, "y": 39},
            {"label": "KILLHOUSE", "x": 31, "y": 27},
            {"label": "N-RUNWAY", "x": 25, "y": 14},
            {"label": "S-RUNWAY", "x": 38, "y": 49},
            {"label": "MID-BREACH", "x": 37, "y": 36},
        ],
    },
}

MAP_POOLS: dict[str, tuple[int, ...]] = {
    "classic": (0,),
    "small": tuple(range(NUM_SMALL_MAPS)),
    "all": tuple(range(NUM_MAPS)),
    "spatial_train": (0, 2, 4, 5, 6, 7, 9),
    "spatial_heldout": (1, 3, 8),
}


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
        "desc": "HE frag grenades (ON by default in Classic 5v5): each Scout carries 1 bouncing explosive frag that flushes cover & shatters doors.",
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
    ]


@dataclass
class BatchObs:
    """Zero-copy structured observation batch returned by TactiSwarmVecEnv."""
    self_obs: object        # np.ndarray [N, MAX_AGENTS, 69] float32
    ray_obs: object         # np.ndarray [N, MAX_AGENTS, 24, 2] float32
    tokens: object          # np.ndarray [N, MAX_AGENTS, 32, 24] float32
    token_mask: object      # np.ndarray [N, MAX_AGENTS, 32] uint8
    rule_card: object       # np.ndarray [N, 16] float32
    global_state: object    # np.ndarray [N, 128] float32
    nav_obs: object = None  # optional np.ndarray [N, MAX_AGENTS, 32] float32 (Tier 2A + Spatial R3 + Comms M1)
    audio_obs: object = None  # optional np.ndarray [N, MAX_AGENTS, 2, 32] float32 (Slice CT-4)
    vis_obs: object = None    # optional np.ndarray [N, MAX_AGENTS, 64, 64, 3] float32 patch-major (Slice CT-4)
    slam_obs: object = None   # optional [N, MAX_AGENTS, 16, 16, 3] float32 (Spatial R4a)
    region_bfs: object = None  # optional [N, 16, 64, 64] uint8 (Spatial R4)
    region_static_feats: object = None  # optional [N, 16, 6] float32 (Spatial R4)
    callout_mask: object = None  # optional [N, MAX_AGENTS, 20] uint8 (Team Comms RFC M2)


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
        region_bfs=None if obs.region_bfs is None else obs.region_bfs[idx],
        region_static_feats=None if obs.region_static_feats is None else obs.region_static_feats[idx],
        callout_mask=None if obs.callout_mask is None else obs.callout_mask[idx],
    )


def encode_sim_move_dir(move_dir: Any, ego_move_frame: bool) -> Any:
    """Encode ``move_dir`` action(s) with ``MOVE_EGO_FLAG`` (0x80) when ``ego_move_frame`` is True.

    Supports Python ``int``, NumPy scalars/arrays, and ``torch.Tensor`` without importing torch.
    Idle (0) and out-of-range values remain 0; nonzero directions 1..8 have ``0x80`` ORed.
    When ``ego_move_frame`` is False, returns ``move_dir`` unchanged.
    """
    if not ego_move_frame:
        return move_dir
    if isinstance(move_dir, int):
        d = move_dir & 0x7F
        return (d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0
    # Duck-typed torch.Tensor branch (avoids top-level torch import)
    if hasattr(move_dir, "bitwise_or") and hasattr(move_dir, "to"):
        d = move_dir & 0x7F
        valid = (d >= 1) & (d < NUM_MOVE_DIRS)
        valid_t = valid.to(dtype=d.dtype)
        return (d * valid_t).bitwise_or(valid_t * MOVE_EGO_FLAG)
    # Duck-typed NumPy scalar or ndarray branch
    if hasattr(move_dir, "dtype") and hasattr(move_dir, "astype"):
        dtype = move_dir.dtype
        if type(move_dir).__name__ != "ndarray" and getattr(move_dir, "ndim", -1) == 0:
            d = int(move_dir) & 0x7F
            return dtype.type((d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0)
        d = move_dir & dtype.type(0x7F)
        valid = (d >= 1) & (d < NUM_MOVE_DIRS)
        valid_a = valid.astype(dtype, copy=False)
        return (d * valid_a) | (valid_a * dtype.type(MOVE_EGO_FLAG))
    d = int(move_dir) & 0x7F
    return (d | MOVE_EGO_FLAG) if (1 <= d < NUM_MOVE_DIRS) else 0
