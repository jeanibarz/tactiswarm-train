#ifndef TACTISWARM_CORE_H
#define TACTISWARM_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * TactiSwarm 2D — Shared C99 Simulation Contract
 *
 * Bit-deterministic, L1-cache-resident 2D tactical swarm engine powering:
 *   - 5v5 Syte-proof top-down tactical site-control (default)
 *   - 3v3 -> 12v12 zero-shot swarm scaling via MutatorSpec.team_size
 *   - Zero-recompile PoE-style Map-Modifier Cups (Protocols A, B, C)
 *   - 16-core OpenMP headless training + single-instance 60 FPS browser viewer
 * ============================================================================ */

#define TS_ABI_VERSION      5

#define TS_MAP_W            128
#define TS_MAP_H            128
#define TS_MAP_CELLS        (TS_MAP_W * TS_MAP_H)   /* 16384 bytes */
#define TS_NUM_SMALL_MAPS   10                      /* Map 0 (Outpost) + 9 small tactical maps (64x64) */
#define TS_NUM_LARGE_MAPS   10                      /* Maps 10..19 large tactical maps (96..128) */
#define TS_NUM_MAPS         20                      /* Built-in maps (0..9 small + 10..19 large); pool bound */

/* maps-editor: custom maps get ids TS_NUM_MAPS.. (explicit map_id only, never in the
 * seed-picked pools). The generated headers are absent in a clean checkout: 0 maps.
 * Define TS_NO_CUSTOM_MAPS to build the engine without them. */
#if !defined(TS_NO_CUSTOM_MAPS) && defined(__has_include)
#if __has_include("tactiswarm_maps_custom_meta.h")
#include "tactiswarm_maps_custom_meta.h"
#endif
#endif
#ifndef TS_NUM_CUSTOM_MAPS
#define TS_NUM_CUSTOM_MAPS  0
#endif
#ifndef TS_CUSTOM_MAP_DIM_CASES
#define TS_CUSTOM_MAP_DIM_CASES
#endif
#ifndef TS_CUSTOM_MAP_MAX_TICKS_CASES
#define TS_CUSTOM_MAP_MAX_TICKS_CASES
#endif
#define TS_NUM_TOTAL_MAPS   (TS_NUM_MAPS + TS_NUM_CUSTOM_MAPS) /* Valid explicit map_id bound */

#ifdef __CUDACC__
#define TS_MAP_DIM_HD __host__ __device__
#else
#define TS_MAP_DIM_HD
#endif
TS_MAP_DIM_HD static inline int ts_map_logical_dim(uint8_t map_id) {
    switch (map_id) {
        TS_CUSTOM_MAP_DIM_CASES
        case 10u: return 128; /* Bella Italia */
        case 11u: return 112; /* Corporate */
        case 12u: return 128; /* Mirage Grand */
        case 13u: return 128; /* Dust Valley */
        case 14u: return 112; /* Inferno Manor */
        case 15u: return 128; /* Overpass Park */
        case 16u: return 96;  /* Vertigo Deck */
        case 17u: return 128; /* Cobblestone */
        case 18u: return 112; /* Ziggurat */
        case 19u: return 96;  /* Agency */
        default:  return 64;  /* Maps 0..9 */
    }
}

/* Map selection modes in TSMutatorSpec.map_select */
#define TS_MAPSEL_EXPLICIT   0u                     /* Use spec.map_id verbatim (default) */
#define TS_MAPSEL_POOL_SMALL 1u                     /* Deterministically pick 0..TS_NUM_SMALL_MAPS-1 from map_seed */
#define TS_MAPSEL_POOL_ALL   2u                     /* Deterministically pick 0..TS_NUM_MAPS-1 from map_seed */

/* Map flags in TSMutatorSpec.map_flags */
#define TS_MAPF_CANONICAL    (1u << 0)              /* Suppress seed cover jitter on maps >= 1 */
#define TS_MAPF_FLIP_X       (1u << 1)              /* D4 dihedral: mirror X within logical [0..dim) */
#define TS_MAPF_FLIP_Y       (1u << 2)              /* D4 dihedral: mirror Y within logical [0..dim) */
#define TS_MAPF_TRANSPOSE    (1u << 3)              /* D4 dihedral: transpose (x,y) within logical [0..dim) */
#define TS_MAPF_D4_MASK      (TS_MAPF_FLIP_X | TS_MAPF_FLIP_Y | TS_MAPF_TRANSPOSE)
#define TS_MAPF_PROC_TOPOLOGY (1u << 4)             /* Training-only procedural multi-archetype topology (from map_seed) */
#define TS_MAPF_SWAP_SITES   (1u << 5)              /* Exchange Site A <-> Site B labels, coords, and site tiles */
#define TS_MAPF_PROC_HARD    (1u << 6)              /* Hard-maze 128x128 procedural archetypes arch8..10 (from map_seed) */
#define TS_MAPF_LEGACY_1F    0x3F80u                /* Legacy IEEE-754 1.0f upper half from old bullet_speed_mult */
#define TS_MAX_PER_TEAM     12
#define TS_MAX_AGENTS       (TS_MAX_PER_TEAM * 2)   /* 24 max active agents */
#define TS_MAX_SMOKES       12
#define TS_MAX_SOUNDS       16
#define TS_MAX_PINGS        8
#define TS_MAX_BULLETS      32
#define TS_MAX_TRACERS      48
#define TS_MAX_FLASHES      16
#define TS_MAX_DROPS        24

#define TS_PHYSICS_HZ       60
#define TS_POLICY_HZ        20
#define TS_SUBSTEPS         3                       /* 60 / 20 = 3 substeps per tick */
#define TS_DEFAULT_MAX_TICKS 700                    /* 35.0 s default on 64x64 maps at 20 Hz */

/* Per-map default pre-plant round clock (20 Hz). Small 64x64 maps stay at 700 ticks (35 s);
 * large 96x96..128x128 maps scale with walkable spawn-to-site and A<->B rotate distance
 * (fallback for unauthored custom maps: 700 + 10 * (dim - 64), rounded up to 100-tick / 5 s). */
TS_MAP_DIM_HD static inline uint16_t ts_map_default_max_ticks_for_dim(int dim) {
    if (dim <= 64) return (uint16_t)TS_DEFAULT_MAX_TICKS;
    int raw = TS_DEFAULT_MAX_TICKS + 10 * (dim - 64);
    return (uint16_t)(((raw + 99) / 100) * 100);
}

TS_MAP_DIM_HD static inline uint16_t ts_map_default_max_ticks(uint8_t map_id) {
    switch (map_id) {
        TS_CUSTOM_MAP_MAX_TICKS_CASES
        case 10u: return 1300u; /* Bella Italia (128x128, 65 s) */
        case 11u: return 1300u; /* Corporate (112x112, 65 s) */
        case 12u: return 1400u; /* Mirage Grand (128x128, 70 s) */
        case 13u: return 1500u; /* Dust Valley (128x128, 75 s) */
        case 14u: return 1400u; /* Inferno Manor (112x112, 70 s; 84 m A<->B) */
        case 15u: return 1300u; /* Overpass Park (128x128, 65 s) */
        case 16u: return 1200u; /* Vertigo Deck (96x96, 60 s) */
        case 17u: return 1300u; /* Cobblestone (128x128, 65 s) */
        case 18u: return 1300u; /* Ziggurat (112x112, 65 s) */
        case 19u: return 1000u; /* Agency (96x96, 50 s) */
        default:  return ts_map_default_max_ticks_for_dim(ts_map_logical_dim(map_id));
    }
}

/* Observation dimensions (STRICT FIXED CONTRACT for Open-Weights Arena)
 * RFC team-communication v7 Slice M1 widens self_obs (62->69), tokens (16->24) and nav_obs (28->32)
 * with all appended slots zeroed until TS_RULE_TEAM_COMMS is active.
 * RFC #1561 widens self_obs (69->70) with SO_HE_CHARGES = 69 (zero when legacy loadout or HE disabled). */
#define TS_SELF_OBS_DIM     70
#define TS_NUM_RAYS         24
#define TS_RAY_FEAT_DIM     2                       /* [dist_norm, hit_type_norm] */
#define TS_MAX_TOKENS       32
#define TS_TOKEN_DIM        25
#define TS_RULE_CARD_DIM    16
#define TS_GLOBAL_STATE_DIM 128
#define TS_NUM_REW_COMPS    6                       /* Decomposed CTDE reward heads */

/* Tile IDs */
#define TS_TILE_EMPTY       0
#define TS_TILE_WALL        1
#define TS_TILE_THIN_COVER  2   /* Blocks vision; pierced at 50% dmg under RULE_PAPER_WALLS */
#define TS_TILE_SITE_A      3
#define TS_TILE_SITE_B      4
#define TS_TILE_SPAWN_BLUE  5
#define TS_TILE_SPAWN_RED   6
#define TS_TILE_LOW_COVER   7   /* Waist-high cover: blocks movement, transparent to vision/bullets, directional dmg cut */
#define TS_TILE_DOOR        8   /* Breachable wooden door: blocks movement/vision/bullets until HP=0 or sprint-kicked */
#define TS_TILE_ALLY_SENTINEL 255u /* Internal ray-hit sentinel (never stored in tiles); used by opt-in ally_distinct_flag */

/* Agent Roles */
#define TS_ROLE_BREACHER    0   /* 120 HP, 60 armor, 80 frontal shield, 1.00x speed, 2 flashes, Shotgun */
#define TS_ROLE_SMOKER      1   /* 100 HP, 40 armor, 30 med_pool, 1.00x speed, 2 smokes, Carbine */
#define TS_ROLE_SCOUT       2   /*  90 HP, 25 armor, 1.15x speed, +20 deg FOV, 1 smoke, DMR */

/* Role Firearms & CQB Weapons (1 tile = 1.0 m; aerodynamic drag + 2D buckshot cone) */
#define TS_WEAPON_SHOTGUN   0   /* Breacher: 5 pellets x 13->0.65 dmg (drag 0..100m), mag 8, cd 10 */
#define TS_WEAPON_CARBINE   1   /* Smoker:   1 round x 22->14.3 dmg (drag 0..180m), mag 24, cd 3 */
#define TS_WEAPON_DMR       2   /* Scout:    1 round x 46->37.7 dmg (drag 0..180m), mag 8, cd 9 */
#define TS_WEAPON_PISTOL    3   /* Sidearm:  1 round x 17->6.2 dmg (drag 0..180m), mag 12, cd 5 */
#define TS_WEAPON_KNIFE     4   /* CQB:      45 front / 120 backstab, reach 2.15m, cd 9 */
#define TS_NUM_WEAPONS      5
#define TS_SLOT_PRIMARY     0u
#define TS_SLOT_PISTOL      1u
#define TS_SLOT_KNIFE       2u

/* Instant Hitscan Tracer Hit Kinds */
#define TS_TRACER_MISS           0
#define TS_TRACER_WALL           1
#define TS_TRACER_THIN_COVER     2
#define TS_TRACER_FLESH          3
#define TS_TRACER_FLANK_FLESH    4
#define TS_TRACER_RICOCHET_WALL  5
#define TS_TRACER_HELMET_DINK    6
#define TS_TRACER_SHIELD_CLANG   7
#define TS_TRACER_ALLY_BLOCK     8
#define TS_TRACER_MELEE_SLASH    9
#define TS_TRACER_MELEE_BACKSTAB 10
#define TS_TRACER_MELEE_MISS     11  /* knife slash that struck no operator (9/10 always landed) */

/* Agent postures (TSAgent.crouched, ts_set_manual_posture) */
#define TS_POSTURE_STAND    0u
#define TS_POSTURE_CROUCH   1u
#define TS_POSTURE_PRONE    2u

/* Vectorized posture action codes carried in TSAction.aux[1:0] & TSRP3[22:21] (Issue #119 Slice P0) */
#define TS_POSTURE_ACT_KEEP    0u
#define TS_POSTURE_ACT_STAND   1u
#define TS_POSTURE_ACT_CROUCH  2u
#define TS_POSTURE_ACT_PRONE   3u
#define TS_NUM_POSTURE_ACTS    4
#define TS_POSTURE_ACT_MASK    0x03u

/* Vectorized reload action codes carried in TSAction.aux[3:2] & TSRP3[24:23] (Issue #1447) */
#define TS_RELOAD_ACT_AUTO     0u   /* Legacy default: ammo==0 OR calm <75% mag auto-reload */
#define TS_RELOAD_ACT_HOLD     1u   /* Manual mode: suppress calm <75% auto-reload (keep ammo==0) */
#define TS_RELOAD_ACT_RELOAD   2u   /* Manual mode: request manual reload now (parity w/ human hook) */
#define TS_NUM_RELOAD_ACTS     3
#define TS_RELOAD_ACT_SHIFT    2u
#define TS_RELOAD_ACT_MASK     0x0Cu

/* Read-only AutoPosture state bits returned by ts_batch_get_auto_posture_flags (zero ABI change) */
#define TS_AUTO_POSTURE_FLAG_IN_COVER     1u
#define TS_AUTO_POSTURE_FLAG_TEMP_POSTURE 2u
#define TS_AUTO_POSTURE_FLAG_EVADE        4u

/* Action encoding (2 bytes/agent/tick -> ~3-5 KB compressed 5v5 replay!) */
/* move_dir: 0=idle, 1=E, 2=NE, 3=N, 4=NW, 5=W, 6=SW, 7=S, 8=SE (9 choices; bit 7 = ego frame) */
/* aim_idx:  0..6 = {-45,-15,-5,0,+5,+15,+45}d (7 legacy); 7..10 = {-2,-0.5,+0.5,+2}d (RULE_FINE_AIM);
 *           64..244 = 0.5d quant [-45,+45]d with 154=0d (RULE_HUMAN_CONT_AIM) */
/* act_idx:  0=walk(quiet), 1=sprint(fast+loud), 2=fire, 3=smoke, 4=ping (5 choices) */
#define TS_NUM_MOVE_DIRS        9
#define TS_MOVE_EGO_FLAG        0x80u   /* High bit on move_dir selects egocentric heading-frame execution */
#define TS_NUM_AIM_DELTAS       7
#define TS_NUM_AIM_DELTAS_FINE  11
#define TS_AIM_IDX_ZERO         3u
#define TS_AIM_QUANT_BASE       64u
#define TS_AIM_QUANT_ZERO       154u
#define TS_AIM_QUANT_MAX        244u
#define TS_NUM_STANCE_ACTS      5
#define TS_NUM_STANCE_ACTS_CQB  7
#define TS_NUM_STANCE_ACTS_DYN  8   /* RFC #188: + TS_ACT_EVADE under TS_RULE_DYNAMIC_MOVEMENT */
#define TS_NUM_STANCE_ACTS_HE   9   /* RFC #1561: + TS_ACT_HE under TS_RULE_HE_GRENADES && !TS_RULE_LEGACY_LOADOUT */
#define TS_ACT_EVADE            7u
#define TS_ACT_HE               8u
/* RFC #188 M2 evade maneuvers (TSAgent.evade_kind) */
#define TS_EVADE_NONE           0u
#define TS_EVADE_SHIELD_RUSH    1u
#define TS_EVADE_VAULT          2u
#define TS_EVADE_PRONE_ROLL     3u
#define TS_EVADE_SLIDE          4u
#define TS_EVADE_CROUCH_ROLL    5u
#define TS_EVADE_DIVE           6u
#define TS_ACT_MELEE            5u
#define TS_ACT_SWITCH_SIDEARM   6u

/* Team Communication RFC v7 Slice M2: 4th action head (callout, 20 values: 0=silent + 19 calls) */
#define TS_NUM_CALLOUT_ACTS     20
#define TS_CALLOUT_SILENT       0u
#define TS_CALLOUT_CONTACT      1u
#define TS_CALLOUT_HEARD        2u
#define TS_CALLOUT_ENEMY_DOWN   3u
#define TS_CALLOUT_CLEAR        4u
#define TS_CALLOUT_BOMB         5u
#define TS_CALLOUT_NOT_HERE     6u
#define TS_CALLOUT_GO           7u
#define TS_CALLOUT_HOLD         8u
#define TS_CALLOUT_FALL_BACK    9u
#define TS_CALLOUT_ROTATE       10u
#define TS_CALLOUT_REGROUP      11u
#define TS_CALLOUT_NEED_HEAL    12u
#define TS_CALLOUT_NEED_SMOKE   13u
#define TS_CALLOUT_NEED_FLASH   14u
#define TS_CALLOUT_COVER_ME     15u
#define TS_CALLOUT_UTIL_OUT     16u
#define TS_CALLOUT_I_TAKE       17u
#define TS_CALLOUT_YES          18u
#define TS_CALLOUT_NO           19u

/* Mutator rule_flags bitmask (compiled once, branchless/masked in step) */
#define TS_RULE_NONE               0u
#define TS_RULE_PAPER_WALLS        (1u << 0)  /* Shots pierce THIN_COVER @ 50% dmg */
#define TS_RULE_PROXIMITY_RADIO    (1u << 1)  /* Ally positions hidden beyond radio_range unless pinged */
#define TS_RULE_COMMS_BLACKOUT     (1u << 2)  /* Ally telemetry muted completely */
#define TS_RULE_RICOCHET           (1u << 3)  /* Bullets bounce once off solid walls */
#define TS_RULE_FRIENDLY_FIRE      (1u << 4)  /* Team shots deal full damage */
#define TS_RULE_DOUBLE_LOSS_TIME   (1u << 5)  /* Timeout penalizes both teams (-0.5) */
#define TS_RULE_SYMMETRIC_SITES    (1u << 6)  /* Both teams contest neutral sites (king-of-the-hill) */
#define TS_RULE_SILENT_STEPS       (1u << 7)  /* Suppresses sprint sound rings */
#define TS_RULE_NO_SPREAD          (1u << 8)  /* Zeroes dynamic firearm dispersion */
#define TS_RULE_REALISM_ONETAP     (1u << 9)  /* 1.8x damage when spread_rad < 2.0 deg */
#define TS_RULE_HEAVY_SUPPRESS     (1u << 10) /* 1.5x suppression buildup & 2.4m near-miss radius */
#define TS_RULE_BALANCED_SPAWNS    (1u << 11) /* Center/equalize both teams' spawn-to-site distances on all 10 maps */
#define TS_RULE_TACTICAL_REALISM   (1u << 12) /* Behavioral realism & anti-exploit mechanics (RFC #31) */
#define TS_RULE_EGO_MOVE_TEAM0     (1u << 13) /* Team 0 (Attack) interprets move_dir in egocentric heading frame */
#define TS_RULE_EGO_MOVE_TEAM1     (1u << 14) /* Team 1 (Defend) interprets move_dir in egocentric heading frame */
#define TS_RULE_EGO_MOVE_FRAME     (TS_RULE_EGO_MOVE_TEAM0 | TS_RULE_EGO_MOVE_TEAM1)
#define TS_RULE_LIVE_SWEPT_NAV     (1u << 15) /* Swept-body (r=0.65m) nav_obs + FOV-gated live doors */
#define TS_RULE_SHOTGUN_SHELL_RELOAD (1u << 16) /* Pump shotgun reloads shell-by-shell (9t/shell + 8t empty rack), interruptible */
#define TS_RULE_LEGACY_DEFUSE        (1u << 17) /* Opt-out: restore legacy 12s (240t) fuse & uncapped 3s (60t) defuse */
#define TS_RULE_SMOOTH_NAV           (1u << 18) /* LOW_COVER-blocked BFS, corner-safe BFS grad & Honest-View ally-swept nav_obs */
#define TS_RULE_FINE_AIM             (1u << 19) /* Append-order 11-bin fine aim (7..10 = {-2.0, -0.5, +0.5, +2.0} deg) */
#define TS_RULE_HUMAN_CONT_AIM       (1u << 20) /* Human Drop-In 0.5-deg quantized aim codes 64..244 (154 = 0 deg) */
#define TS_RULE_SMOKE_CQB_LOS        (1u << 21) /* Optical-depth smoke chord LOS (<= 2.20 m) + physical-contact tactile bump */
#define TS_RULE_AMMO_CQB             (1u << 22) /* Finite primary reserves, Pistol sidearm, Quick-Knife CQB & reserve-preserving scavenging */
#define TS_RULE_HE_GRENADES          (1u << 23) /* Breachers carry 2 bouncing HE frag grenades alongside 2 flashes (TS_ACT_HE=8); Scouts carry 1 smoke */
#define TS_RULE_DYNAMIC_MOVEMENT     (1u << 24) /* RFC #188: move-vs-shoot fire discipline (sprint-out / post-vault gun_ready_cd, 3-zone dispersion, steady_focus_q8, scoped DMR shot), 4 t tagging & snappier stamina */
/* Bit 25 reserved for TS_RULE_BLIND_FIRE; bit 27 reserved for TS_RULE_POSTURE_CONTROL */
#define TS_RULE_TEAM_COMMS           (1u << 26) /* Team Communication RFC v7: K2 shared contacts, K3 ally status, K6 site knowledge & bomb beep, K4/K5 voice net (default ON) */
#define TS_RULE_COMMS_VOICE_ONLY     (1u << 28) /* Team Communication RFC v7 §8 Q1: voice-only preset (disables K2 auto-shared contacts; contacts spread via spoken CONTACT only) */
#define TS_RULE_LEGACY_ACOUSTICS     (1u << 29) /* Opt-out: restore unoccluded omnidirectional sound hearing through walls and closed doors */
#define TS_RULE_LEGACY_FLASH         (1u << 30) /* Opt-out: restore legacy binary flashbang cone (40t/18t) and flat 3.0m blind range */
#define TS_RULE_LEGACY_LOADOUT       (1u << 31) /* Opt-out: restore legacy Scout 1-HE / Breacher Flash-only loadout (disables TS_ACT_HE=8) */

/* Default rule_flags applied by ts_default_mutator (explicit rule_flags=0 restores legacy rules). */
#define TS_DEFAULT_RULE_FLAGS ( \
    TS_RULE_BALANCED_SPAWNS |   \
    TS_RULE_TACTICAL_REALISM |  \
    TS_RULE_LIVE_SWEPT_NAV |    \
    TS_RULE_SMOOTH_NAV |        \
    TS_RULE_FINE_AIM |          \
    TS_RULE_SMOKE_CQB_LOS |     \
    TS_RULE_AMMO_CQB |          \
    TS_RULE_HE_GRENADES |       \
    TS_RULE_TEAM_COMMS)

#define TS_ACOUSTIC_MAX_OCC          3.0f
#define TS_ACOUSTIC_STOP_SHORT       0.35f
#define TS_ACOUSTIC_MIN_DIST         0.50f

#define TS_SOUND_RELOAD_CLICK        3u  /* Reload click cue (sounds[16], ttl=10, radius=8.0m; self-filtered) */
#define TS_SOUND_CQB_RUSTLE          8u  /* Physical enemy body-bump tactile cue (sounds[16], ttl=4, radius=2.20m) */
#define TS_SOUND_MELEE               9u  /* Quick-Knife / melee slash sound cue (sounds[16], ttl=8, radius=5.0m) */
#define TS_SOUND_WEAPON_DRAW         10u /* Weapon draw/holster sound cue (sounds[16], ttl=8, radius=6.0m) */
#define TS_SOUND_HE_WARN             11u /* Live HE terminal/post-bounce warning (emitted directly from flashes[16]) */
#define TS_SOUND_HE_BLAST            12u /* HE detonation blast cue (sounds[16], ttl=16, radius=30m) */
#define TS_SOUND_BOMB_BEEP           13u /* K6 armed bomb beep (reserved slot in TSEnv, period=20t, radius=15m) */
#define TS_SOUND_VOICE               14u /* K4 spoken voice callout (reserved per-team slot in TSEnv, radius=6m) */

#define TS_HIT_DIR_TTL               16u /* 0.80 s incoming-hit directional cue (TOK_PING f11=0.20) */
#define TS_DEATH_ALERT_TTL           100u /* 5.00 s fallen-teammate alert cue (TOK_PING f11=0.10) */
#define TS_HITCONF_HIT_BIT           0x01u /* Packed in TSAgent._pad_comms1[0]: valid outgoing hit confirm (cleared each tick) */
#define TS_HITCONF_CRIT_BIT          0x02u /* Packed in TSAgent._pad_comms1[0]: flank or helmet-dink crit confirm */
#define TS_HITCONF_ACOUSTIC_DIST     12.0f /* Max distance (m) for non-LOS acoustic dink/kill hit-confirm parity */
#define TS_TOK_PING_MANUAL           1.0f
#define TS_TOK_PING_CALLOUT          0.5f
#define TS_TOK_PING_HIT_DIR          0.20f
#define TS_TOK_PING_ALLY_DOWN        0.10f
#define TS_MELEE_MISS_REW_PEN        0.02f /* Once-per-slash REW_UTILITY penalty on TS_TRACER_MELEE_MISS */
#define TS_WALL_SHOT_PEN_DIST        1.50f /* Point-blank solid-wall shot distance from shooter center (m) */
#define TS_WALL_SHOT_REW_PEN         0.02f /* Once-per-shot REW_UTILITY penalty for firing <1.5m into solid WALL */
#define TS_ALLY_BLOCK_REW_PEN        0.02f /* Once-per-shot REW_UTILITY penalty on unproductive seg-0 ally block (!FF) */
#define TS_ALLY_BLOCK_COMBAT_PEN_BULLET 0.015f /* Per-bullet REW_COMBAT penalty on non-FF ally block */
#define TS_ALLY_BLOCK_COMBAT_PEN_PELLET 0.004f /* Per-pellet shotgun REW_COMBAT penalty (5 pellets = 0.020f) */

/* Team Communication RFC v7 K3/K4/K5/K6 constants */
#define TS_BOMB_BEEP_PERIOD          20u
#define TS_BOMB_BEEP_RADIUS          15.0f
#define TS_BOMB_BEEP_TTL             6u
#define TS_SITE_KNOW_UNKNOWN         0u
#define TS_SITE_KNOW_PLANTING        1u
#define TS_SITE_KNOW_ARMED           2u
#define TS_SITE_KNOW_CLEAR           3u
#define TS_SITE_CLEAR_SIGHT_RANGE    20.0f
#define TS_SITE_CLEAR_SIGHT_TICKS    60u
#define TS_SITE_CLEAR_QUIET_TICKS    30u
#define TS_COMMS_FLAG_CHANNELING     (1u << 0)

#define TS_VOICE_MAX_NETS            4
#define TS_VOICE_KEYUP_WINDOW        5u
#define TS_VOICE_LOCKOUT_TICKS       10u
#define TS_VOICE_REPEAT_CD_TICKS     60u
#define TS_VOICE_DIRECT_RANGE        6.0f
#define TS_VOICE_SOUND_TTL           10u
#define TS_VOICE_HEAR_DULL_MULT      0.7f
#define TS_VOICE_MAX_RX_CALLS        6
#define TS_VOICE_CALL_TTL            60u
#define TS_VOICE_SITE_CALL_TTL       100u
#define TS_VOICE_GO_STANDING_TTL     40u
#define TS_VOICE_ANCHOR_CELL         4.0f
#define TS_VOICE_EXPIRY_ALERT        40u
#define TS_VOICE_EXPIRY_REQ          30u
#define TS_VOICE_EXPIRY_REPLY        20u
#define TS_VOICE_MAX_REPEAT_TRACK    6
#define TS_VOICE_MAX_HEARD_TRACK     4
#define TS_MAX_COMMS_EVENTS          16

/* Call payload flags (TSCallPayload.flags) */
#define TS_CALLF_FOR_ME              (1u << 0)
#define TS_CALLF_CALLER              (1u << 1)
#define TS_CALLF_MOVING              (1u << 2)
#define TS_CALLF_CONTACT_ENGAGED     (1u << 3)
#define TS_CALLF_REPLIED             (1u << 4)

/* Speaker last-call outcome codes (comms.last_outcome -> self_obs[64]) */
#define TS_OUTCOME_NONE              0u
#define TS_OUTCOME_DELIVERED         1u  /* self_obs[64] = 1.00f */
#define TS_OUTCOME_COVERED           2u  /* self_obs[64] = 0.75f */
#define TS_OUTCOME_DROPPED           3u  /* self_obs[64] = 0.50f */

/* Per-tick comms event outcome codes (TSCommsEvent.outcome) */
#define TS_COMMS_EV_QUEUED           0u
#define TS_COMMS_EV_DELIVERED        1u
#define TS_COMMS_EV_COVERED          2u
#define TS_COMMS_EV_DROPPED          3u
#define TS_COMMS_EV_COLLISION_LOST   4u
#define TS_COMMS_EV_DIRECT           5u
#define TS_COMMS_EV_MASK_FAILED      6u

/* Pump shotgun shell-by-shell reload timing (under TS_RULE_SHOTGUN_SHELL_RELOAD) */
#define TS_SHOTGUN_SHELL_TICKS     9u   /* 0.45 s per shell inserted into tube */
#define TS_SHOTGUN_RACK_TICKS      8u   /* 0.40 s pump rack at end when reload started empty */

/* Default longer contested defuse timing (legacy 240t / 60t restored under TS_RULE_LEGACY_DEFUSE) */
#define TS_DEFAULT_FUSE_TICKS      440u /* 22.0 s fuse after arm */
#define TS_DEFAULT_DEFUSE_TICKS    180u /* 9.0 s uncontested 1-defender defuse */
#define TS_DEFUSE_MIN_TICKS        100u /* 5.0 s floor with multiple defenders */
#define TS_LEGACY_FUSE_TICKS       240u /* 12.0 s legacy fuse (TS_RULE_LEGACY_DEFUSE) */
#define TS_LEGACY_DEFUSE_TICKS     60u  /* 3.0 s legacy defuse (TS_RULE_LEGACY_DEFUSE) */

/* Entity token type IDs (one-hot in token[0..5]) */
#define TS_TOK_ALLY         0
#define TS_TOK_ENEMY_VIS    1
#define TS_TOK_ENEMY_MEM    2
#define TS_TOK_SMOKE        3
#define TS_TOK_SOUND        4
#define TS_TOK_PING         5

/* Reward component indices */
#define TS_REW_ROUND_WIN    0   /* +1.0 win / -1.0 loss / -0.5 double-loss */
#define TS_REW_SITE_PROG    1   /* Dense site capture/defuse progress delta */
#define TS_REW_PLANT_DEFUSE 2   /* Bonus on completing arm or defuse */
#define TS_REW_ANTI_STALL   3   /* Mild penalty for zero progress / stall */
#define TS_REW_UTILITY      4   /* Smoke LOS denial / ping & suppression assist / shot-hygiene penalties (default weight 0.02) */
#define TS_REW_COMBAT       5   /* Diagnostic: damage / flank / kill (default weight 0.0 -> Syte-proof!) */

#define TS_DEFAULT_VISION_RANGE    200.0f /* Strictly > 128x128 diagonal (181.02 m): map-wide LOS */

/* 64-byte zero-recompile MutatorSpec (natural 4-byte alignment so external FFI/ctypes callers avoid alignment UB) */
typedef struct {
    /* Physics & Core Scalars (28 B) */
    float speed_mult;           /* Default 1.0f */
    float hp_mult;              /* Default 1.0f */
    float flank_dmg_mult;       /* Default 2.0f (outside target front 120 deg cone) */
    float fov_deg;              /* Default 100.0f (60.0f under Total Blackout) */
    float vision_range;         /* Default 200.0f meters (map-wide) */
    float sound_range_mult;     /* Default 1.0f */
    float radio_range;          /* Default 14.0f (active when PROXIMITY_RADIO set) */

    /* Rules & Timing (20 B) */
    uint32_t rule_flags;        /* Bitmask of TS_RULE_* */
    uint32_t map_seed;          /* Deterministic procedural 3-lane tactical map seed */
    uint16_t max_ticks;         /* 0 = resolve per-map default (700 on 64x64; 1000..1500 on large) */
    uint16_t capture_ticks;     /* Default 80 (4.0 s uncontested arm) */
    uint16_t defuse_ticks;      /* Default 180 (9.0 s uncontested defuse; 60 under TS_RULE_LEGACY_DEFUSE) */
    uint16_t plant_fuse_ticks;  /* Default 440 (22.0 s fuse after arm; 240 under TS_RULE_LEGACY_DEFUSE) */
    uint8_t team_size;          /* Default 5 (supports 1..12 per team!) */
    uint8_t action_delay_ticks; /* Default 0 (1..3 for lag mutator) */
    uint8_t smoke_duration_s;   /* Default 8 seconds */
    uint8_t protocol_b_card;    /* 1 = expose continuous rule_card obs, 0 = Protocol A blind */

    /* Ballistics & Environment Scalars to exact 64 bytes (16 B) */
    float friction;             /* Default 1.0f (<0.4 = slippery ice tactical floor) */
    uint8_t map_id;             /* 0=Outpost (classic), 1..9=Small tactical maps, 10..19=Large tactical maps (replaces unused bullet_speed_mult) */
    uint8_t map_select;         /* TS_MAPSEL_EXPLICIT=0, POOL_SMALL=1, POOL_ALL=2 */
    uint16_t map_flags;         /* TS_MAPF_* (legacy 1.0f places 0x3F80 here -> sanitized to 0) */
    float smoke_radius;         /* Default 4.5f meters */
    uint8_t spread_mult_q4;     /* Default 16 (= 1.0x; 0 treated as 16) */
    uint8_t suppress_mult_q4;   /* Default 16 (= 1.0x; 0 treated as 16) */
    uint8_t mag_mult_q4;        /* Default 16 (= 1.0x; 0 treated as 16) */
    uint8_t weapon_lock;        /* 0=role default, 1=Shotgun, 2=Carbine, 3=DMR */
} TSMutatorSpec;

typedef struct {
    uint8_t move_dir;   /* 0..8 (bit 7 = TS_MOVE_EGO_FLAG) */
    uint8_t aim_idx;    /* 0..6 (legacy), 0..10 (RULE_FINE_AIM), 64..244 (RULE_HUMAN_CONT_AIM) */
    uint8_t act_idx;    /* 0..4 */
    uint8_t aux;        /* [1:0]=TS_POSTURE_ACT_* (0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE); [3:2]=TS_RELOAD_ACT_* (0=AUTO, 1=HOLD, 2=RELOAD); [7:4] reserved */
} TSAction;

typedef struct {
    float x, y;
    float vx, vy;
    float aim_rad;
    float hp;
    float max_hp;
    float stamina;              /* 0..1 */
    uint8_t team;               /* engine-keyed: 0=engine-blue=displayed Red (Attack), 1=engine-red=displayed Blue (Defend); see TEAM NAMING in tactiswarm_core.c */
    uint8_t role;               /* 0=Breacher, 1=Smoker, 2=Scout */
    uint8_t alive;
    uint8_t smoke_charges;
    uint8_t fire_cd;
    uint8_t smoke_cd;
    uint8_t ping_cd;
    uint8_t last_act;
    /* Cycle-1 firearms, dynamic dispersion & magazine state */
    uint8_t weapon;             /* 0=Shotgun, 1=Carbine, 2=DMR */
    uint8_t ammo;               /* Rounds remaining in current magazine */
    uint8_t max_ammo;           /* Magazine capacity (scaled by mag_mult_q4) */
    uint8_t reload_cd;          /* Remaining reload ticks (0 = ready) */
    uint8_t max_reload;         /* Weapon reload duration in ticks */
    uint8_t in_cover;           /* 1 if any LOW_COVER tile center is within 1.45 m */
    uint16_t idle_no_fire_ticks;/* Consecutive ticks without firing */
    float recoil_bloom;         /* Accumulated recoil dispersion (rad) */
    float turn_bloom;           /* Accumulated turn-rate dispersion (rad) */
    float spread_rad;           /* Effective dispersion half-angle (rad) */
    /* Cycle-2 tactical suppression / pinning state */
    float suppression;          /* 0..1 tactical suppression level */
    uint16_t last_suppress_tick;/* Tick of most recent enemy suppression */
    uint8_t suppress_calm_ticks;/* Calm ticks since last suppression (decays after 10) */
    uint8_t last_suppressor;    /* Agent index of most recent suppressor (0xFF = none) */
    /* Cycle-3 armor, helmet, crouch/vault, blindness & buddy-heal state */
    float armor;
    float max_armor;
    float med_pool;             /* Smoker field medkit pool (starts at 30 HP) */
    float vault_start_x;
    float vault_start_y;
    float vault_end_x;
    float vault_end_y;
    uint16_t calm_ticks;        /* Consecutive ticks without firing or taking damage */
    uint8_t has_helmet;         /* 1 = breakable helmet intact */
    uint8_t crouched;           /* Effective posture: TS_POSTURE_STAND / _CROUCH (cover-brace or manual) / _PRONE */
    uint8_t manual_crouch;      /* Bits 0..1: voluntary posture request (TS_POSTURE_*); bits 2..7: prone shift ticks left */
    uint8_t vault_ticks;        /* >0 = cardinal vault-jump ticks remaining (6 -> 0; 8 for a Low Roll-Over) */
    uint8_t blind_ticks;        /* >0 = flashbang blindness ticks remaining (40 -> 0) */
    int8_t healing_target;      /* -1 = not healing, else ally agent idx being healed */
    /* Cycle-5 Breacher ballistic shield & hot-swap scavenge cooldown */
    float shield_hp;            /* Breacher frontal ballistic shield HP (80 * hp_mult) */
    float max_shield_hp;        /* Breacher max shield HP (0 for non-Breacher) */
    uint8_t shield_up;          /* 1 = ballistic shield raised & intercepting frontal shots */
    uint8_t shield_fire_cd;     /* Raise delay after firing (10 ticks = 0.5s) */
    uint8_t scavenge_cd;        /* Anti-ping-pong cooldown after weapon scavenge (20 ticks) */
    uint8_t exhaust_slew_pack;  /* Low nibble: sprint_exhausted (0..15); high nibble: turn_slew_ticks (0..15) */
    /* Delayed teammate telemetry (10-tick ring or smoothed snapshot) */
    float radio_x, radio_y;
    /* Last-seen memory of each enemy slot (honest view, 10s decay) */
    float mem_enemy_x[TS_MAX_PER_TEAM];
    float mem_enemy_y[TS_MAX_PER_TEAM];
    uint16_t mem_enemy_age[TS_MAX_PER_TEAM]; /* 0xFFFF = unseen */
    /* Action delay FIFO (up to 4 ticks) */
    TSAction delay_q[4];
    uint8_t delay_head;
    uint8_t shield_raise_cd;    /* Low nibble [3:0]: Breacher shield raise cd (M5); high nibble [7:4]: muzzle_reveal_ticks 0..4 (B4) */
    uint16_t prev_vis_mask;     /* Low 12 bits: enemy visibility mask (M2); high 4 bits [15:12]: tag_ticks 0..8 (B2) */
    /* Slice C2b: Finite ammo reserves, Pistol sidearm & Quick-Knife CQB (offsets 264..271, total 272 B) */
    uint8_t active_slot;
    uint8_t primary_weapon;
    uint8_t stowed_mag;
    uint8_t primary_reserve;
    uint8_t pistol_reserve;
    uint8_t draw_cd;
    uint8_t melee_anim_ticks;
    uint8_t rustle_cd;
    /* RFC #188 (ABI v3): dynamic movement & fire discipline (offsets 272..287, total 288 B).
     * Dynamic-movement fields stay zero unless TS_RULE_DYNAMIC_MOVEMENT is set; offset 279
     * (prone_reveal_ticks) packs #269 prone firing timers active in all rule sets:
     * low 3 bits [2:0] = over-cover muzzle-flash reveal (0..4, prone fire only),
     * high 5 bits [7:3] = post-fire prone concealment cooldown (0..30, any firearm shot). */
    uint8_t evade_kind;         /* 0=none, 1=rush, 2=omni_vault, 3=prone_roll, 4=slide, 5=crouch_roll, 6=dive (M2) */
    uint8_t evade_ticks;        /* Remaining maneuver ticks (0..12) (M2) */
    uint8_t evade_cd;           /* Anti-spam cooldown ticks (0..32) (M2) */
    uint8_t gun_ready_cd;       /* Hard weapon-ready fire-lock ticks (sprint-out / post-vault / stagger) */
    uint8_t steady_focus_q8;    /* Progressive steady-aim accumulator (0..255 -> [0, 1]) */
    uint8_t dyn_flags;          /* bit0: sprint_prev; bit1: temp_posture_auto_release (M2); bit2: low vault;
                                 * bits3..4: posture request to release to; bits5..7 reserved */
    uint8_t temp_posture_ticks; /* RFC #188 M2: consecutive move ticks toward releasing a post-evade posture */
    uint8_t prone_reveal_ticks; /* #269: [2:0] prone muzzle-flash plume (0..4); [7:3] post-fire conceal cd (0..30) */
    float evade_dx;             /* Locked unit direction X of the active maneuver (M2) */
    float evade_dy;             /* Locked unit direction Y of the active maneuver (M2) */
    /* Team Communication RFC v7 (ABI v4): K2 shared contacts, K3 status, K6 site knowledge (offsets 288..351, total 352 B) */
    uint8_t mem_enemy_hp_q8[TS_MAX_PER_TEAM];  /* HP fraction [0..255] when last seen */
    uint8_t mem_enemy_spd_q8[TS_MAX_PER_TEAM]; /* Speed * 0.1f [0..255] when last seen */
    uint16_t mem_enemy_src_mask;               /* Bit k = 1 if mem_enemy[k] came from teammate (K2), 0 = own sight */
    uint16_t mem_enemy_dead_mask;              /* Bit k = 1 if agent knows enemy k died (first-hand or K2 death clear) */
    uint16_t k2_tick_death_mask;               /* Scratch: deaths seen first-hand on current tick -> written into k2_death_ring */
    uint8_t comms_flags;                       /* Bit 0: actively channeling (planting/defusing) this tick (K3 f22) */
    uint8_t _pad_comms0;                       /* Reserved (future decoupled he_cd once self_obs + compute_stance_mask expose it); ABI unchanged */
    uint16_t site_know_age[2];                 /* K6 ticks since site_know_state[s] was set/refreshed */
    uint8_t site_know_state[2];                /* K6 per-site knowledge: 0=UNKNOWN, 1=PLANTING, 2=ARMED, 3=CLEAR */
    uint8_t site_quiet_ticks[2];               /* K6 consecutive ticks within hearing-clear radius without bomb beep */
    uint8_t site_vis_age[2][9];                /* K6 ticks since last LOS to site center [0] + 8 ring pts [1..8] (255=unseen) */
    uint8_t last_hit_angle_q8;                 /* Direction toward last enemy/non-self hit [0..255 -> 0..2pi) */
    uint8_t last_hit_ttl;                      /* Decaying ticks remaining for hit-direction cue (0..16) */
    uint8_t death_alert_ttl;                   /* Decaying ticks remaining after death for ally-down alert (0..100) */
    uint8_t he_charges;                        /* RFC #1561: Breacher HE charges (2 default, 0 legacy/!HE) */
    uint8_t _pad_comms1[2];                    /* [0]: outgoing hit/crit confirm bits; [1]: last_blinder_idx + 1 (0=none). Exact 352 B total */
} TSAgent;

typedef struct {
    float x, y, radius;
    uint16_t ttl;
    uint8_t team;
    uint8_t active;
} TSSmoke;

typedef struct {
    float x, y, radius;
    uint16_t ttl;
    uint8_t team;
    uint8_t kind;   /* 0=sprint, 1=gunshot, 2=smoke_pop, 3=reload_click, 4=door_breach, 5=flash_pop, 6=radio_callout, 7=site_channel, 8=cqb_rustle, 11=he_warn, 12=he_blast */
    uint8_t active;
    uint8_t owner;  /* Emitting agent index (0..TS_MAX_AGENTS-1), or 0xFFu = none / world event */
} TSSound;

typedef struct {
    float x, y;
    uint16_t ttl;
    uint8_t team;
    uint8_t active;
} TSPing;

typedef struct {
    float x, y;
    float vx, vy;
    uint16_t ttl;
    uint8_t team;
    uint8_t bounces;            /* Wall bounces remaining before stopping (1 for flash/smoke, 2 for HE) */
    uint8_t active;
    uint8_t popped;             /* 1 on the pop/detonation tick for rendering */
    uint8_t owner;              /* Thrower agent index (Phase 2 attribution) */
    uint8_t _pad;               /* Canister kind: 0=flashbang, 1=smoke canister (B3), 2=HE grenade (H1) */
} TSFlash;

typedef struct {
    float x, y;
    uint8_t weapon;
    uint8_t ammo;
    uint8_t active;
    uint8_t reserve_ammo;
} TSDroppedWeapon;

typedef struct {
    float x0, y0, x1, y1;
    uint8_t hit_kind;   /* 0=miss, 1=wall, 2=thin_cover, 3=flesh, 4=flank_flesh, 5=ricochet_wall, 6=helmet_dink, 7=shield_clang, 8=ally_block */
    uint8_t weapon;     /* 0=Shotgun, 1=Carbine, 2=DMR */
    uint8_t team;       /* engine-keyed: 0=engine-blue (displayed Red), 1=engine-red (displayed Blue) */
    uint8_t owner;      /* Shooter agent index */
} TSTracer;

/* Phase 2 per-tick CTDE event ring (privileged, training-only: semantic captions & LDCB triggers).
 * Cleared at the start of every step_env tick; read with ts_batch_get_events() after stepping. */
#define TS_MAX_EVENTS               48
#define TS_EV_NONE_AGENT            0xFFu
#define TS_EV_FLASH_THROWN          0   /* actor = thrower */
#define TS_EV_FLASH_ENEMY_BLIND     1   /* actor = thrower, target = blinded enemy */
#define TS_EV_FLASH_FRIENDLY_BLIND  2   /* actor = thrower, target = blinded teammate */
#define TS_EV_FLASH_SELF_BLIND      3   /* actor = target = thrower */
#define TS_EV_KILL                  4   /* actor = shooter, target = victim, flags = TS_EVF_* */
#define TS_EV_SHIELD_BLOCK          5   /* actor = shield holder, target = shooter */
#define TS_EV_DOOR_BREACH           6   /* actor = breaching agent */
#define TS_EV_HEAL_START            7   /* actor = Smoker medic, target = healed ally */
#define TS_EV_SCAVENGE              8   /* actor = agent picking up a dropped weapon */
#define TS_EV_SUPPRESS_ASSIST       9   /* actor = suppressor, target = victim */
#define TS_EV_SMOKE_THROWN          10  /* actor = Smoker/Scout */
#define TS_EV_SITE_ARMED            11  /* actor = none, flags = site (1=A, 2=B) */
#define TS_EV_SITE_DEFUSED          12  /* actor = none */
#define TS_EV_FRIENDLY_FIRE         13  /* actor = shooter, target = hit teammate */
#define TS_EV_HELMET_DINK           14  /* actor = victim whose helmet broke, target = shooter */
#define TS_EV_VAULT                 15  /* actor = vaulting agent */
#define TS_EV_RELOAD_START          16  /* actor = reloading agent, flags bit0 = enemy had LOS on actor */
#define TS_NUM_EVENT_KINDS          17
#define TS_EVF_FLANK                (1u << 0)
#define TS_EVF_CROSSFIRE            (1u << 1)
#define TS_EVF_VICTIM_RELOADING     (1u << 2)
#define TS_EVF_VICTIM_BLINDED       (1u << 3)
#define TS_EVF_VICTIM_SUPPRESSED    (1u << 4)
#define TS_EVF_MELEE                (1u << 5)
#define TS_EVF_BACKSTAB             (1u << 6)
#define TS_EVF_PISTOL               (1u << 7)
#define TS_EVF_EXPOSED              (1u << 0)   /* TS_EV_RELOAD_START: enemy LOS on actor */

/* TSEvent.detail sub-source codes (offset 15; keeps sizeof(TSEvent) == 16 & TS_NUM_EVENT_KINDS == 17) */
#define TS_EVD_NONE                 0u
#define TS_EVD_SHIELD_RUSH          2u          /* RFC #188 M2 Breacher Shield Bull-Rush body hit / kill */
#define TS_EVD_HE                   1u          /* Explosive (HE) grenade kill / FF / self-kill / door breach / shield block */

typedef struct {
    float x, y;         /* World position of the actor (or event) in meters */
    uint16_t tick;
    uint8_t kind;       /* TS_EV_* */
    uint8_t actor;      /* Agent index or TS_EV_NONE_AGENT */
    uint8_t target;     /* Agent index or TS_EV_NONE_AGENT */
    uint8_t flags;      /* TS_EVF_* */
    uint8_t team;       /* Actor team (or site owner team) */
    uint8_t detail;     /* TS_EVD_* sub-source code (0=NONE, 1=HE) */
} TSEvent;              /* 16 bytes */

/* Compact episode metrics for anti-collapse & cooperation telemetry */
typedef struct {
    uint32_t shots_fired;
    uint32_t hits_landed;
    uint32_t flank_hits;
    uint32_t kills_blue;
    uint32_t kills_red;
    uint32_t smokes_thrown;
    uint32_t smoke_los_blocks;     /* Enemy sightlines broken by smoke */
    uint32_t crossfire_assists;    /* Hits while >=2 allies have LOS on target */
    uint32_t pings_sent;
    uint32_t friendly_fire_hits;
    uint32_t reloads_started;
    uint32_t suppression_assists;  /* Hits/kills on teammate-suppressed enemy (>=0.30 within 3s) */
    uint32_t cover_blocks;         /* Enemy hits reduced by waist-high directional LOW_COVER */
    uint32_t doors_breached;       /* Wooden doors shattered by gunfire or sprint kick */
    uint32_t flashes_thrown;       /* Breacher flashbangs popped */
    uint32_t enemies_blinded;      /* Enemies blinded by flashbang pop */
    uint32_t helmet_dinks;         /* High-caliber shots absorbed by breakable helmet */
    float hp_healed;               /* Total HP restored by Smoker buddy field-heal */
    uint32_t weapons_scavenged;    /* Dropped weapons picked up / swapped */
    uint32_t vaults_performed;     /* Cardinal vault-jumps completed over LOW_COVER */
    uint32_t shield_blocks;        /* Frontal shots intercepted by Breacher ballistic shield */
    /* Phase 2 per-team flashbang credit-assignment telemetry.
     * All _blue / _red fields below are engine-keyed (blue=team 0=displayed Red,
     * red=team 1=displayed Blue); see TEAM NAMING in tactiswarm_core.c. */
    uint32_t friendly_blinds;      /* Teammates (excluding thrower) blinded by an ally's flashbang */
    uint32_t friendly_blinds_blue; /* ... thrown by engine-blue (displayed Red) */
    uint32_t friendly_blinds_red;  /* ... thrown by engine-red (displayed Blue) */
    uint32_t self_blinds;          /* Throwers blinded by their own flashbang */
    uint32_t flashes_blue;         /* Flashbangs popped, thrown by engine-blue (displayed Red) */
    uint32_t flashes_red;          /* Flashbangs popped, thrown by engine-red (displayed Blue) */
    uint32_t enemies_blinded_by_blue;
    uint32_t enemies_blinded_by_red;
    /* Phase R0 per-team smoke/cover/shield attribution */
    uint32_t smoke_los_blocks_blue;
    uint32_t smoke_los_blocks_red;
    uint32_t cover_blocks_blue;
    uint32_t cover_blocks_red;
    uint32_t shield_blocks_blue;
    uint32_t shield_blocks_red;
    uint8_t armed_site;            /* 0=none, 1=A, 2=B */
    uint8_t defused;
    uint8_t detonated;
    uint8_t win_reason;            /* 0=ongoing, 1=elim_blue (engine-red/displayed Blue wiped: engine-blue elim win, or the mutual-wipe draw), 2=elim_red (engine-blue/displayed Red wiped), 3=detonate, 4=defuse, 5=timeout.
                                    * elim tokens name the eliminating ENGINE team, matching viewer WIN_REASONS blue_eliminated/red_eliminated. */
    int8_t winner;                 /* engine-keyed: -1=ongoing/draw, 0=engine-blue (displayed Red, Attack), 1=engine-red (displayed Blue, Defend), 2=DoubleLoss */
    uint8_t _pad[3];
    /* Explosive (HE) grenade telemetry (+32 B packed) */
    float    he_enemy_dmg_blue;    /* clamped actual HP+armor enemy dmg by team 0 HE (excl. shield) */
    float    he_enemy_dmg_red;     /* clamped actual HP+armor enemy dmg by team 1 HE (excl. shield) */
    float    he_self_dmg;          /* clamped actual self-damage by HE */
    float    he_ff_dmg;            /* clamped actual teammate FF damage by HE */
    uint16_t he_thrown_blue;       /* incremented on throw (matches smokes_thrown) */
    uint16_t he_thrown_red;
    uint16_t he_kills_blue;        /* enemy kills by team 0 HE */
    uint16_t he_kills_red;         /* enemy kills by team 1 HE */
    uint16_t he_doors_breached;    /* doorways shattered by HE (counted once per 2-tile doorway) */
    uint16_t he_self_kills;        /* lethal self-eliminations by HE */
    uint16_t he_team_kills;        /* lethal teammate FF kills by HE */
    uint16_t _pad_he;              /* exact 32 B total, 4-byte aligned */
} TSEpisodeStats;

/* Team Communication RFC v7 K4/K5: Voice-net & Callout ABI v5 structs */
typedef struct {
    float anchor_x;          /* World anchor X (rounded to 4 m cell center on delivery) */
    float anchor_y;          /* World anchor Y */
    float sender_x;          /* Speaker world X at queue/transmit */
    float sender_y;          /* Speaker world Y at queue/transmit */
    uint16_t age_ticks;      /* Frozen info age at queue + queue wait */
    uint16_t ttl;            /* Remaining receiver TTL (0xFFFF = permanent standing order) */
    uint8_t kind;            /* TS_CALLOUT_* (1..19; 0 = inactive) */
    uint8_t payload;         /* CONTACT count (1..3), site (1=A,2=B), util kind (0..2), answered kind */
    uint8_t flags;           /* TS_CALLF_* */
    uint8_t extra_hp_q8;     /* CONTACT weakest enemy HP [0..255] */
} TSCallPayload;             /* 24 bytes */

typedef struct {
    TSCallPayload call;      /* 0..23 */
    uint16_t queued_tick;    /* 24..25 */
    uint16_t expire_tick;    /* 26..27 */
    uint8_t active;          /* 28: 1 = queued */
    uint8_t priority;        /* 29: 1=alert/caller .. 5=reply */
    uint8_t air_ticks;       /* 30: 4 + 5 * words */
    uint8_t addressee;       /* 31: target agent idx or 0xFF */
} TSPendingCall;             /* 32 bytes */

typedef struct {
    TSCallPayload active_call; /* 0..23 */
    uint16_t keyup_start_tick; /* 24..25 */
    uint8_t tx_active;         /* 26 */
    uint8_t tx_rem_ticks;      /* 27 */
    uint8_t tx_speaker;        /* 28 */
    uint8_t tx_addressee;      /* 29 */
    uint8_t tx_direct_done;    /* 30 */
    uint8_t keyup_active;      /* 31 */
    uint32_t keyup_mask;       /* 32..35 */
    uint8_t _pad[4];           /* 36..39 -> 40 bytes */
} TSVoiceNet;

typedef struct {
    uint16_t tick;             /* 0..1 (0xFFFF = unused) */
    uint16_t subj_key;         /* 2..3: (cell_x << 8) | cell_y or site id */
    uint8_t kind;              /* 4: TS_CALLOUT_* */
    uint8_t count;             /* 5: CONTACT count */
    uint8_t _pad[2];           /* 6..7 -> 8 bytes */
} TSRepeatEntry;

typedef struct {
    float anchor_x;            /* 0..3 */
    float anchor_y;            /* 4..7 */
    uint32_t receiver_mask;    /* 8..11 */
    uint16_t tick;             /* 12..13 */
    uint8_t speaker;           /* 14 */
    uint8_t team;              /* 15 */
    uint8_t kind;              /* 16 */
    uint8_t outcome;           /* 17: TS_COMMS_EV_* */
    uint8_t payload;           /* 18 */
    uint8_t flags;             /* 19: TS_CALLF_* */
    uint8_t addressee;         /* 20 */
    uint8_t net_id;            /* 21 */
    uint8_t _pad[2];           /* 22..23 -> 24 bytes */
} TSCommsEvent;

typedef struct {
    uint32_t calls_requested[2];
    uint32_t calls_delivered[2];
    uint32_t calls_direct[2];
    uint32_t calls_covered[2];
    uint32_t calls_expired[2];
    uint32_t calls_replaced[2];
    uint32_t calls_mask_failed[2];
    uint32_t collisions_lost[2];
    uint32_t net_busy_ticks[2];
    uint32_t voice_sound_drops[2];
    uint32_t token_drops[2];
    uint32_t k2_token_drops[2];
    uint32_t flank_kills[2];
    uint32_t total_kills[2];
    uint32_t calls_during_duel[2];
    uint32_t calls_in_clutch[2];
} TSCommsStats;                /* 128 bytes */

typedef struct {
    TSVoiceNet nets[TS_VOICE_MAX_NETS];                            /*  160 B */
    TSPendingCall pending[TS_MAX_AGENTS];                          /*  768 B */
    TSPendingCall caller_extra_pending[TS_VOICE_MAX_NETS];         /*  128 B */
    TSCallPayload rx_calls[TS_MAX_AGENTS][TS_VOICE_MAX_RX_CALLS];  /* 3456 B */
    TSCallPayload standing_cmd[2];                                 /*   48 B */
    TSSound voice_sounds[2];                                       /*   40 B */
    float death_seen_x[TS_MAX_AGENTS];                             /*   96 B */
    float death_seen_y[TS_MAX_AGENTS];                             /*   96 B */
    uint16_t death_seen_tick[TS_MAX_AGENTS];                       /*   48 B */
    uint16_t last_delivered_tick[TS_MAX_AGENTS];                   /*   48 B */
    uint8_t lockout_ticks[TS_MAX_AGENTS];                          /*   24 B */
    uint8_t last_outcome[TS_MAX_AGENTS];                           /*   24 B */
    uint8_t rx_call_count[TS_MAX_AGENTS];                          /*   24 B */
    uint8_t dead_auto_queued[TS_MAX_AGENTS];                       /*   24 B */
    float heard_x[TS_MAX_AGENTS][TS_VOICE_MAX_HEARD_TRACK];        /*  384 B */
    float heard_y[TS_MAX_AGENTS][TS_VOICE_MAX_HEARD_TRACK];        /*  384 B */
    uint16_t heard_tick[TS_MAX_AGENTS][TS_VOICE_MAX_HEARD_TRACK];  /*  192 B */
    uint8_t heard_head[TS_MAX_AGENTS];                             /*   24 B */
    TSRepeatEntry repeat_hist[TS_MAX_AGENTS][TS_VOICE_MAX_REPEAT_TRACK]; /* 1152 B */
    uint8_t repeat_head[TS_MAX_AGENTS];                            /*   24 B */
    uint8_t caller_idx[2];                                         /*    2 B */
    uint8_t _pad_caller[2];                                        /*    2 B */
    uint32_t human_seat_mask;                                      /*    4 B */
    uint32_t human_caller_optin_mask;                              /*    4 B */
    TSCommsEvent events[TS_MAX_COMMS_EVENTS];                      /*  384 B */
    uint8_t event_count;                                           /*    1 B */
    uint8_t event_overflow;                                        /*    1 B */
    uint8_t _pad_ce[2];                                            /*    2 B */
    TSCommsStats stats;                                            /*  128 B */
    uint8_t _pad_tail[8];                                          /*    8 B -> exact 7680 B (64-byte aligned) */
} TSCommsState;

/* 64-byte L1-cache-line-aligned environment state (spec stays at offset 0; tiles stay 16-byte aligned) */
typedef struct __attribute__((aligned(64))) {
    TSMutatorSpec spec;
    uint64_t rng_state[2];         /* xoshiro128+ deterministic PRNG */
    uint8_t tiles[TS_MAP_CELLS];   /* 128x128 padded tile map (logical dim 64..128) */
    uint8_t door_hp[TS_MAP_CELLS]; /* Per-cell door HP (3 on TS_TILE_DOOR, 0 elsewhere) */
    float site_a_x, site_a_y, site_a_r;
    float site_b_x, site_b_y, site_b_r;
    float site_a_prog;             /* 0..1 */
    float site_b_prog;             /* 0..1 */
    float defuse_prog;             /* 0..1 */
    uint8_t armed_site;            /* 0=none, 1=A, 2=B */
    uint8_t done;
    uint16_t tick;
    uint16_t fuse_remaining;
    uint8_t n_agents;              /* 2 * spec.team_size */
    uint8_t map_dirty;             /* 1 on any tick a door shattered (viewer refreshes tiles) */

    TSAgent agents[TS_MAX_AGENTS];
    TSSmoke smokes[TS_MAX_SMOKES];
    TSSound sounds[TS_MAX_SOUNDS];
    TSPing pings[TS_MAX_PINGS];
    TSFlash flashes[TS_MAX_FLASHES];
    TSDroppedWeapon drops[TS_MAX_DROPS];
    TSTracer tracers[TS_MAX_TRACERS];
    uint8_t tracer_count;
    uint8_t drop_head;             /* Ring buffer write cursor for drops[TS_MAX_DROPS] */
    uint8_t has_active_drops;      /* Fast-path flag: 1 once any drop is active */
    uint8_t _pad_tr;
    TSEpisodeStats stats;

    /* Ring buffer for 10-tick delayed ally radio positions */
    float hist_x[10][TS_MAX_AGENTS];
    float hist_y[10][TS_MAX_AGENTS];
    uint8_t hist_idx;
    uint8_t _pad1[3];
    /* Phase 2 per-tick event ring (cleared every tick) */
    TSEvent events[TS_MAX_EVENTS];
    uint8_t event_count;
    uint8_t event_overflow;        /* 1 if events were dropped this tick */
    uint8_t _pad_ev[2];
    /* Team Communication RFC v7 (ABI v4): K2 10-tick contact ring + K6 bomb coords & reserved beep slot (+1472 B -> 23168 B) */
    uint8_t hist_hp_q8[10][TS_MAX_AGENTS];
    uint8_t hist_spd_q8[10][TS_MAX_AGENTS];
    uint16_t k2_vis_ring[10][TS_MAX_AGENTS];
    uint16_t k2_death_ring[10][TS_MAX_AGENTS];
    float armed_x;
    float armed_y;
    TSSound bomb_beep_sound;
    uint8_t _pad_k6[4];
    /* Team Communication RFC v7 (ABI v5): K4/K5 voice net, callout state & telemetry (+7680 B -> 30848 B) */
    TSCommsState comms;
} TSEnv;

/* Compact flat render snapshot for 60 FPS WebGL/Canvas viewer (zero-copy ctypes!) */
typedef struct {
    uint16_t tick;
    uint16_t max_ticks;
    uint16_t fuse_remaining;
    uint16_t plant_fuse_ticks;
    uint16_t defuse_ticks;
    uint8_t armed_site;
    uint8_t done;
    int8_t winner;
    uint8_t win_reason;
    uint8_t team_size;
    uint8_t n_agents;
    float site_a[3];               /* x, y, r */
    float site_b[3];               /* x, y, r */
    float site_a_prog;
    float site_b_prog;
    float defuse_prog;
    float fov_deg;
    float vision_range;
    uint32_t rule_flags;

    /* Per-agent render state (max 24) */
    float ax[TS_MAX_AGENTS];
    float ay[TS_MAX_AGENTS];
    float aaim[TS_MAX_AGENTS];
    float ahp[TS_MAX_AGENTS];
    float amax_hp[TS_MAX_AGENTS];
    float astamina[TS_MAX_AGENTS];
    uint8_t ateam[TS_MAX_AGENTS];
    uint8_t arole[TS_MAX_AGENTS];
    uint8_t aalive[TS_MAX_AGENTS];
    uint8_t asmokes[TS_MAX_AGENTS];
    uint8_t alast_act[TS_MAX_AGENTS];
    /* Cycle-1 per-agent dispersion, magazine & weapon state */
    float aaim_spread[TS_MAX_AGENTS];
    float areload_prog[TS_MAX_AGENTS];
    uint8_t aammo[TS_MAX_AGENTS];
    uint8_t amax_ammo[TS_MAX_AGENTS];
    uint8_t aweapon[TS_MAX_AGENTS];
    /* Cycle-2 per-agent tactical suppression & waist-high cover status */
    float asuppression[TS_MAX_AGENTS];
    uint8_t ain_cover[TS_MAX_AGENTS];
    /* Cycle-3 per-agent armor, helmet, crouch/vault, blindness & buddy-heal */
    float aarmor[TS_MAX_AGENTS];
    float amax_armor[TS_MAX_AGENTS];
    float amed_pool[TS_MAX_AGENTS];
    uint8_t ahas_helmet[TS_MAX_AGENTS];
    uint8_t acrouched[TS_MAX_AGENTS];
    uint8_t avaulting[TS_MAX_AGENTS];
    uint8_t ablind_ticks[TS_MAX_AGENTS];
    int8_t ahealing_target[TS_MAX_AGENTS];
    /* Cycle-5 per-agent Breacher ballistic shield */
    float ashield_hp[TS_MAX_AGENTS];
    float amax_shield_hp[TS_MAX_AGENTS];
    uint8_t ashield_up[TS_MAX_AGENTS];
    /* Precomputed 24-ray visibility polygon endpoints for crisp 60 FPS viewer cones! */
    float ray_end_x[TS_MAX_AGENTS * TS_NUM_RAYS];
    float ray_end_y[TS_MAX_AGENTS * TS_NUM_RAYS];

    /* Smokes, sounds, pings, bullets */
    float smoke_xyr[TS_MAX_SMOKES * 3];
    uint16_t smoke_ttl[TS_MAX_SMOKES];
    uint8_t smoke_active[TS_MAX_SMOKES];

    float sound_xyr[TS_MAX_SOUNDS * 3];
    uint16_t sound_ttl[TS_MAX_SOUNDS];
    uint8_t sound_kind[TS_MAX_SOUNDS];
    uint8_t sound_active[TS_MAX_SOUNDS];

    float ping_xy[TS_MAX_PINGS * 2];
    uint8_t ping_team[TS_MAX_PINGS];
    uint8_t ping_active[TS_MAX_PINGS];

    float bullet_xy[TS_MAX_BULLETS * 2];
    uint8_t bullet_team[TS_MAX_BULLETS];
    uint8_t bullet_active[TS_MAX_BULLETS];

    /* Cycle-1 instant hitscan tracers emitted on this tick */
    float tracer_xy[TS_MAX_TRACERS * 4];
    uint8_t tracer_hit_kind[TS_MAX_TRACERS];
    uint8_t tracer_weapon[TS_MAX_TRACERS];
    uint8_t tracer_team[TS_MAX_TRACERS];
    uint8_t tracer_count;
    uint8_t map_dirty;
    uint8_t map_id;             /* Resolved map_id (0..TS_NUM_MAPS-1); reuses 1 of 2 padding bytes */
    uint8_t _pad_snap;

    /* Cycle-3 bouncing flashbangs & dropped weapons */
    float flash_xy[TS_MAX_FLASHES * 2];
    uint16_t flash_ttl[TS_MAX_FLASHES];
    uint8_t flash_popped[TS_MAX_FLASHES];
    uint8_t flash_team[TS_MAX_FLASHES];
    uint8_t flash_active[TS_MAX_FLASHES]; /* bit 0=active, bits 1..2=canister kind (0=flash, 1=smoke, 2=he) */

    float drop_xy[TS_MAX_DROPS * 2];
    uint8_t drop_weapon[TS_MAX_DROPS];
    uint8_t drop_ammo[TS_MAX_DROPS];
    uint8_t drop_active[TS_MAX_DROPS];

    TSEpisodeStats stats;

    /* Slice C2b: per-agent loadout/ammo/CQB state, dropped reserves & tracer attribution (+288 B -> 8964 B) */
    uint8_t aactive_slot[TS_MAX_AGENTS];
    uint8_t aprimary_weapon[TS_MAX_AGENTS];
    uint8_t aprimary_mag[TS_MAX_AGENTS];
    uint8_t aprimary_reserve[TS_MAX_AGENTS];
    uint8_t apistol_mag[TS_MAX_AGENTS];
    uint8_t apistol_reserve[TS_MAX_AGENTS];
    uint8_t amelee_anim[TS_MAX_AGENTS];
    uint8_t adraw_cd[TS_MAX_AGENTS];
    uint8_t ain_smoke[TS_MAX_AGENTS];
    uint8_t drop_reserve[TS_MAX_DROPS];
    uint8_t tracer_owner[TS_MAX_TRACERS];
    /* RFC #188 (ABI v3): dynamic movement render state */
    uint8_t aevade_kind[TS_MAX_AGENTS];
    uint8_t aevade_ticks[TS_MAX_AGENTS];
    uint8_t agun_ready_cd[TS_MAX_AGENTS];
    uint8_t asteady_focus_q8[TS_MAX_AGENTS];
    uint8_t adyn_flags[TS_MAX_AGENTS];
    /* RFC #1561: per-agent HE frag grenade charges (+24 B -> 9108 B; 9212 B w/ TS_MAX_FLASHES=16) */
    uint8_t ahe_charges[TS_MAX_AGENTS];
} TSRenderSnapshot;

/* ============================================================================
 * Public C99 API (Single-env & Batched OpenMP)
 * ============================================================================ */

void ts_default_mutator(TSMutatorSpec *spec, uint32_t map_seed);
void ts_preset_mutator(TSMutatorSpec *spec, int preset_id, uint32_t map_seed);

/* Map registry helpers */
int ts_num_maps(void);
int ts_num_small_maps(void);
int ts_num_large_maps(void);
int ts_num_custom_maps(void);
int ts_map_dim(uint8_t map_id);
uint16_t ts_map_max_ticks(uint8_t map_id);
uint8_t ts_resolve_map_id(const TSMutatorSpec *spec);

/* Batch lifecycle */
TSEnv *ts_batch_create(int n_envs);
void ts_batch_destroy(TSEnv *envs);

/* Per-call OpenMP thread control (0 = default/auto; never mutates global libgomp state) */
void ts_set_num_threads(int n_threads);
int ts_get_max_threads(void);

/* Reset all or selected environments (deterministic from seed + env_idx) */
void ts_batch_reset(
    TSEnv *envs,
    int n_envs,
    const TSMutatorSpec *specs,    /* length n_envs */
    const uint64_t *seeds,         /* length n_envs */
    const uint8_t *reset_mask      /* NULL = reset all; else reset where mask[i] != 0 */
);

/* Step all environments in parallel via OpenMP and populate observation & reward tensors */
void ts_batch_step(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,      /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *aim_deltas,     /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *stance_acts,    /* [n_envs, TS_MAX_AGENTS] */
    float *out_self_obs,           /* [n_envs, TS_MAX_AGENTS, TS_SELF_OBS_DIM] */
    float *out_ray_obs,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_RAYS, TS_RAY_FEAT_DIM] */
    float *out_tokens,             /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS, TS_TOKEN_DIM] */
    uint8_t *out_token_mask,       /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS] */
    float *out_rule_card,          /* [n_envs, TS_RULE_CARD_DIM] */
    float *out_global_state,       /* [n_envs, TS_GLOBAL_STATE_DIM] */
    float *out_rewards,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_REW_COMPS] */
    uint8_t *out_dones,            /* [n_envs] */
    uint8_t auto_reset             /* 1 = immediately reset done envs (writing post-reset obs) */
);

/* Team Communication RFC v7 Slice M2 + Posture Control RFC #119 Slice P0: extended step accepting
 * optional 4th action array (callouts, NULL = all silent 0), optional 5th action array (postures,
 * NULL = all TS_POSTURE_ACT_KEEP 0), and optional post-step out_callout_mask
 * [n_envs, TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] (NULL = skipped). ts_batch_step delegates here with
 * callouts=NULL, postures=NULL, out_callout_mask=NULL. */
void ts_batch_step_ex(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,      /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *aim_deltas,     /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *stance_acts,    /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *callouts,       /* [n_envs, TS_MAX_AGENTS] or NULL (all silent) */
    const uint8_t *postures,       /* [n_envs, TS_MAX_AGENTS] or NULL (all KEEP=0) */
    float *out_self_obs,           /* [n_envs, TS_MAX_AGENTS, TS_SELF_OBS_DIM] */
    float *out_ray_obs,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_RAYS, TS_RAY_FEAT_DIM] */
    float *out_tokens,             /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS, TS_TOKEN_DIM] */
    uint8_t *out_token_mask,       /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS] */
    float *out_rule_card,          /* [n_envs, TS_RULE_CARD_DIM] */
    float *out_global_state,       /* [n_envs, TS_GLOBAL_STATE_DIM] */
    float *out_rewards,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_REW_COMPS] */
    uint8_t *out_dones,            /* [n_envs] */
    uint8_t *out_callout_mask,     /* [n_envs, TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] or NULL */
    uint8_t auto_reset             /* 1 = immediately reset done envs (writing post-reset obs) */
);

/* Issue #1447: extended step accepting optional 6th uint8 action array (reloads, NULL = all AUTO=0).
 * ts_batch_step_ex delegates here with reloads=NULL so existing ABI callers stay unchanged. */
void ts_batch_step_ex2(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,      /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *aim_deltas,     /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *stance_acts,    /* [n_envs, TS_MAX_AGENTS] */
    const uint8_t *callouts,       /* [n_envs, TS_MAX_AGENTS] or NULL (all silent) */
    const uint8_t *postures,       /* [n_envs, TS_MAX_AGENTS] or NULL (all KEEP=0) */
    const uint8_t *reloads,        /* [n_envs, TS_MAX_AGENTS] or NULL (all AUTO=0) */
    float *out_self_obs,           /* [n_envs, TS_MAX_AGENTS, TS_SELF_OBS_DIM] */
    float *out_ray_obs,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_RAYS, TS_RAY_FEAT_DIM] */
    float *out_tokens,             /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS, TS_TOKEN_DIM] */
    uint8_t *out_token_mask,       /* [n_envs, TS_MAX_AGENTS, TS_MAX_TOKENS] */
    float *out_rule_card,          /* [n_envs, TS_RULE_CARD_DIM] */
    float *out_global_state,       /* [n_envs, TS_GLOBAL_STATE_DIM] */
    float *out_rewards,            /* [n_envs, TS_MAX_AGENTS, TS_NUM_REW_COMPS] */
    uint8_t *out_dones,            /* [n_envs] */
    uint8_t *out_callout_mask,     /* [n_envs, TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] or NULL */
    uint8_t auto_reset             /* 1 = immediately reset done envs (writing post-reset obs) */
);

/* Compute per-agent manual reload legality masks [n_envs, TS_MAX_AGENTS] (1 = legal, 0 = masked). */
void ts_batch_compute_reload_mask(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_reload_mask       /* [n_envs, TS_MAX_AGENTS] */
);

/* Compute per-agent callout action masks [n_envs, TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] without stepping. */
void ts_batch_compute_callout_mask(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_callout_mask      /* [n_envs, TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] */
);

/* Compute observations without stepping (used right after initial reset) */
void ts_batch_observe(
    const TSEnv *envs,
    int n_envs,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state
);

/* Compute observations for all (observe_mask == NULL) or masked (observe_mask[i] != 0) envs.
 * Unmasked slots in the output buffers are left untouched. */
void ts_batch_observe_masked(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *observe_mask,   /* NULL = observe all; else observe where mask[i] != 0 */
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state
);

/* Extract render snapshot & tile map for 60 FPS browser viewer */
void ts_get_render_snapshot(const TSEnv *env, TSRenderSnapshot *snap);
void ts_get_map_tiles(const TSEnv *env, uint8_t *out_tiles);
/* Copy live env->tiles (incl. breached doors) for [n_envs, TS_MAP_CELLS]; leaves static cache untouched. */
void ts_batch_get_map_tiles(const TSEnv *envs, int n_envs, uint8_t *out_tiles);
void ts_get_stats(const TSEnv *env, TSEpisodeStats *out_stats);

/* Human manual tactical hooks (R=reload, Space=vault, C=crouch toggle, F=weapon swap) */
void ts_request_manual_reload(TSEnv *env, int agent_idx);
void ts_request_vault(TSEnv *env, int agent_idx);
void ts_set_manual_crouch(TSEnv *env, int agent_idx, uint8_t enabled);
/* Voluntary posture request (TS_POSTURE_STAND / _CROUCH / _PRONE). Crouch applies at once; prone
 * takes 8 ticks to reach and 10 ticks to leave, during which the agent crawls and shoots wide. */
void ts_set_manual_posture(TSEnv *env, int agent_idx, uint8_t posture);
void ts_request_weapon_swap(TSEnv *env, int agent_idx);

/* Phase 2: copy every env's per-tick events (out_events [n_envs, TS_MAX_EVENTS], out_counts [n_envs]) */
void ts_batch_get_events(const TSEnv *envs, int n_envs, TSEvent *out_events, uint8_t *out_counts);

/* Team Communication RFC v7 K4/K5: per-tick comms event log, cumulative comms stats & human caller opt-in */
void ts_batch_get_comms_events(const TSEnv *envs, int n_envs, TSCommsEvent *out_events, uint8_t *out_counts);
void ts_batch_get_comms_stats(const TSEnv *envs, int n_envs, TSCommsStats *out_stats);
void ts_set_human_caller_seat(TSEnv *env, int agent_idx, uint8_t is_human, uint8_t opt_in_caller);

/* Phase R0: lightweight per-agent posture flags (bit0=crouched or prone, bit1=lean_left, bit2=lean_right,
 * bit3=prone, bit4=dropping prone or getting up, bit5=prone firing muzzle-flash reveal active;
 * 0 for dead/inactive).
 * Writes uint8 [n_envs, TS_MAX_AGENTS]. */
void ts_batch_get_agent_posture(const TSEnv *envs, int n_envs, uint8_t *out_posture);

/* Issue #119 Slice P0: read-only per-agent AutoPosture state flags (bit0=in_cover,
 * bit1=TS_DYN_TEMP_POSTURE_BIT, bit2=evade_ticks>0; 0 for dead/inactive).
 * Writes uint8 [n_envs, TS_MAX_AGENTS]. */
void ts_batch_get_auto_posture_flags(const TSEnv *envs, int n_envs, uint8_t *out_flags);

/* Validation & backend error codes (ts_validate_env_state / ts_*_set_env_state) */
#define TS_ERR_INVALID_ARG      (-1)  /* NULL pointer, bad env_idx, or undersized buffer */
#define TS_ERR_DEVICE           (-2)  /* CUDA device or memcpy failure */
#define TS_ERR_LAUNCH           (-3)  /* CUDA kernel launch failure */
#define TS_ERR_INVALID_STATE    (-4)  /* Invalid/corrupted TSEnv state snapshot */

/* Phase 2 LDCB: bit-exact TSEnv snapshot/restore (plain memcpy of sizeof(TSEnv); TSEnv holds no pointers).
 * Returns bytes copied, or TS_ERR_INVALID_ARG (-1) / TS_ERR_INVALID_STATE (-4). */
int ts_get_env_state(const TSEnv *envs, int env_idx, uint8_t *dst, int dst_bytes);
int ts_set_env_state(TSEnv *envs, int env_idx, const uint8_t *src, int src_bytes);

#define TS_BFS_UNREACHABLE 255u
#define TS_NAV_OBS_DIM 32
#define TS_CRITIC_MAP_DIM 54

/* Slice CT-4: Opt-in Honest-View Multimodal Sensor Contract */
#define TS_VIS_H            64
#define TS_VIS_W            64
#define TS_VIS_C            3
#define TS_VIS_PATCH_SIZE   8
#define TS_VIS_NUM_PATCHES  64
#define TS_VIS_PATCH_DIM    (TS_VIS_PATCH_SIZE * TS_VIS_PATCH_SIZE * TS_VIS_C) /* 192 */
#define TS_VIS_NUM_TOKENS   16  /* 4x4 spatial merge of 8x8 patches */
#define TS_AUDIO_EARS       2
#define TS_AUDIO_BANDS      8
#define TS_AUDIO_FRAMES     4
#define TS_AUDIO_DIM        (TS_AUDIO_BANDS * TS_AUDIO_FRAMES) /* 32 */

/* Spatial R4a: Deterministic Honest-View Geometric SLAM Ledger */
#define TS_SLAM_GRID            16
#define TS_SLAM_CELLS           256
#define TS_SLAM_CHANNELS        3
#define TS_SLAM_CELL_TILES      4
#define TS_SLAM_DECAY_VISITED   0.9965f
#define TS_SLAM_DECAY_CLEARED   0.990f

/* Slice 3B: Re-seed an env's PRNG after snapshot restore (returns 0 on success, -1 on error) */
int ts_reseed_env_rng(TSEnv *envs, int env_idx, uint64_t seed);

/* Slice 3B: Prepare a restored post-plant snapshot for a fresh retake episode:
 * re-seeds rng_state, clears stale events/tracers, and resets stats (preserving armed_site, winner=-1). */
int ts_prepare_retake_state(TSEnv *envs, int env_idx, uint64_t seed);

/* Slice 3B: Read back embedded TSMutatorSpec of env_idx (for syncing Python _specs after set_env_state). */
int ts_get_env_spec(const TSEnv *envs, int env_idx, TSMutatorSpec *out_spec);

/* Slice 3B: Recompute observations for a single env slot (used after targeted snapshot restore). */
void ts_observe_env(
    const TSEnv *envs, int env_idx,
    float *out_self_obs, float *out_ray_obs, float *out_tokens,
    uint8_t *out_token_mask, float *out_rule_card, float *out_global_state
);

/* Slice 3B: Out-of-TSEnv sidecar geodesic BFS distance-to-site (uint8[TS_MAP_CELLS] per site).
 * Uses tile_blocks_bfs_doors_open (doors passable), seeds all walkable cells inside site_r at dist 0,
 * runs 4-connected BFS capped at 254 (255 = unreachable), then fills LOW_COVER cells with
 * min(valid 4-neighbors < 255) + 1 (capped at 254) so vaulting never jumps to sentinel 255. */
int ts_compute_site_bfs(const TSEnv *env, uint8_t *out_dist_a, uint8_t *out_dist_b);

/* Batch sidecar BFS: out_dists layout [n_envs, 2, TS_MAP_CELLS]; dirty_mask NULL = recompute all. */
void ts_batch_compute_site_bfs(
    const TSEnv *envs, int n_envs, const uint8_t *dirty_mask, uint8_t *out_dists
);

/* Query agent geodesic distances from sidecar BFS (NULL output pointers allowed).
 * Writes uint8 [n_envs, TS_MAX_AGENTS]; dead/inactive/unarmed -> 255.
 * Uses vault_end_x/y fallback when d == 255 && a->vault_ticks > 0. */
void ts_batch_query_site_bfs(
    const TSEnv *envs, int n_envs, const uint8_t *site_bfs,
    uint8_t *out_dist_a, uint8_t *out_dist_b, uint8_t *out_armed_dist
);

/* Tier 2A / Phase 4 Slice 4.1: Pre-mutator static tiles + geodesic BFS sidecar cache.
 * Reconstructs pre-breach, pre-mutator (rule_flags=0) tiles from env->spec alone so
 * nav_obs is strictly honest-view invariant to unobserved door breaches and Paper Walls.
 * out_static_tiles: [n_envs, TS_MAP_CELLS] uint8 (may be NULL).
 * out_dists: [n_envs, 2, TS_MAP_CELLS] uint8 (may be NULL). */
int ts_compute_static_nav_cache(
    const TSEnv *env, uint8_t *out_static_tiles, uint8_t *out_dist_a, uint8_t *out_dist_b
);
void ts_batch_compute_static_nav_cache(
    const TSEnv *envs, int n_envs, const uint8_t *dirty_mask,
    uint8_t *out_static_tiles, uint8_t *out_dists
);

/* Tier 2A / Phase 4 Slice 4.1 + Spatial R3 + RFC Team Comms M1: Per-agent honest navigation features.
 * Writes float32 [n_envs, TS_MAX_AGENTS, TS_NAV_OBS_DIM (32)]:
 *   [0..7]   8-dir ego-relative move-clearance (0..1 over 8.0m; swept r=0.65m + FOV-gated live doors if TS_RULE_LIVE_SWEPT_NAV)
 *   [8..15]  8-dir obstacle type flags within 4.0m (1.0 LOW_COVER, 0.5 DOOR, 0.0 else)
 *   [16..20] Site A: [geo_dist/64 (reachable>=64 -> 63/64, unreachable -> 1.0), gx, gy, ego_fwd, ego_right]
 *   [21..25] Site B: [geo_dist/64 (reachable>=64 -> 63/64, unreachable -> 1.0), gx, gy, ego_fwd, ego_right]
 *   [26..27] Posture: [crouched (0/1), lean_side (-1/0/+1)]
 *   [28..31] Reserved for K6 site knowledge [site_A_state, site_A_age, site_B_state, site_B_age] (0.0f otherwise) */
void ts_batch_compute_nav_obs(
    const TSEnv *envs, int n_envs,
    const uint8_t *static_tiles, const uint8_t *site_bfs,
    float *out_nav_obs
);

/* Tier 2A / Phase 4 Slice 4.1: Map-aware CTDECritic v3 sidecar features (0 deployed params).
 * Writes float32 [n_envs, TS_CRITIC_MAP_DIM (54)]:
 *   [0..47]  per-agent [geo_dist_A/64, geo_dist_B/64] (reachable>=64 -> 63/64, unreachable -> 1.0; 0.0 dead/inactive)
 *   [48..53] 3-lane alive fractions [blue_y0, blue_y1, blue_y2, red_y0, red_y1, red_y2] */
void ts_batch_compute_critic_map_feats(
    const TSEnv *envs, int n_envs, const uint8_t *site_bfs, float *out_critic_map
);

/* Tier 3 Speed: Fused single-OpenMP-pass rollout sidecar kernel.
 * Computes any non-NULL subset of:
 *   - out_nav_obs:        float32 [n_envs, TS_MAX_AGENTS, TS_NAV_OBS_DIM (32)] (requires static_tiles & site_bfs)
 *   - out_critic_map:     float32 [n_envs, TS_CRITIC_MAP_DIM (54)]             (requires site_bfs)
 *   - out_armed_geo_dist: float32 [n_envs, TS_MAX_AGENTS] (da/64 or db/64; NAN if unarmed/dead/unreachable) */
void ts_batch_compute_rollout_extras(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *static_tiles,
    const uint8_t *site_bfs,
    float *out_nav_obs,
    float *out_critic_map,
    float *out_armed_geo_dist
);

/* Opt-in extended rollout sidecar helper (zero TS_RULE_* bit mutation; leaves defaults bit-exact):
 *   unclipped_bfs != 0      -> da_n = (da == 255) ? 1.0f : clampf(da/255.0f, 0.0f, 254.0f/255.0f)
 *                              and env_geo = (dg == 255) ? NAN : (dg / 255.0f)
 *   ally_distinct_flag != 0 -> nav[8+k] = -0.5f when swept ray stops on a visible ally within 4.0m
 *   smooth_graze != 0       -> flush wall-contact only returns 0.0 when dot < -cos(60 deg) (<= 30 deg from wall plane) */
void ts_batch_compute_rollout_extras_v2(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *static_tiles,
    const uint8_t *site_bfs,
    float *out_nav_obs,
    float *out_critic_map,
    float *out_armed_geo_dist,
    int unclipped_bfs,
    int ally_distinct_flag,
    int smooth_graze
);

void ts_batch_compute_rollout_extras_ex(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *static_tiles,
    const uint8_t *site_bfs,
    float *out_nav_obs,
    float *out_critic_map,
    float *out_armed_geo_dist,
    int unclipped_bfs,
    int ally_distinct_flag
);

/* Slice CT-4: Opt-in Honest-View 64x64x3 patch-major egocentric rasterizer & 2x32 binaural audio.
 * Either output pointer may be NULL to compute only the requested modality.
 * Optional vis_agent_mask [n_envs, TS_MAX_AGENTS] uint8: when non-NULL, only agents with mask != 0
 * are rasterized into out_vis (unmasked slots are left untouched for staggered 5 Hz refresh). */
void ts_batch_compute_multimodal_obs(
    const TSEnv *envs,
    int n_envs,
    float *out_vis,                /* NULL or float32 [n_envs, TS_MAX_AGENTS, 64, 64, 3] patch-major */
    float *out_audio,              /* NULL or float32 [n_envs, TS_MAX_AGENTS, 2, 32] */
    const uint8_t *vis_agent_mask  /* NULL = all agents, else [n_envs, TS_MAX_AGENTS] */
);

/* Spatial R4a: Deterministic Honest-View 16x16x3 Geometric SLAM Ledger sidecar.
 * Layout: float32 [n_envs, TS_MAX_AGENTS, TS_SLAM_GRID, TS_SLAM_GRID, TS_SLAM_CHANNELS].
 * Channels: [visited_recency, cleared_fov_recency, seen_wall_density] from own pose & 24 FOV rays only. */
void ts_batch_update_slam_ledger(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *reset_mask,     /* NULL = no reset; else reset_mask[e] != 0 zeroes prior before stamping */
    const uint8_t *active_mask,    /* NULL = update all envs; else skip envs where active_mask[e] == 0 */
    float *slam_ledger             /* float32 [n_envs, TS_MAX_AGENTS, 16, 16, 3] */
);

void ts_reset_slam_ledger_env(
    const TSEnv *envs,
    int env_idx,
    float *slam_ledger             /* float32 [n_envs, TS_MAX_AGENTS, 16, 16, 3] */
);

/* Utility: fast CPU B=5 inference helpers (bit-exact with PyTorch reference, 0 TSEnv ABI impact) */
void ts_bilinear_stencil_sample(
    const float *grid_bhwc,
    int bsz,
    int h_sz,
    int w_sz,
    int c_sz,
    const float *self_obs,
    int so_stride,
    const float *fwd_flat,
    const float *lat_flat,
    int n_pts,
    int include_max,
    float *out_feats,
    const float *env_dims
);

void ts_spatial_mem_step_write_cpu(
    const float *prev_mem,
    const float *wn_out,
    const float *gamma,
    const float *self_obs,
    int so_stride,
    int bsz,
    int grid_size,
    int mem_dim,
    float rho,
    float *out_mem
);

void ts_spatial_mem_step_write_cpu_scaled(
    const float *prev_mem,
    const float *wn_out,
    const float *gamma,
    const float *self_obs,
    int so_stride,
    int bsz,
    int grid_size,
    int mem_dim,
    float rho,
    float *out_mem,
    const float *env_dims
);

#ifndef TS_CUDA_CORE_ONLY
int ts_spatial_mem_read_actor_cpu(
    const float *grid_bhwc,
    int bsz,
    int h_sz,
    int w_sz,
    int c_sz,
    const float *self_obs,
    int so_stride,
    const float *fwd_flat,
    const float *lat_flat,
    int n_pts,
    const float *env_dims,
    int read_in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    float *out_actor
);

int ts_spatial_mem_write_actor_cpu(
    const float *prev_mem,
    const float *h_t,
    int h_dim,
    int h_stride,
    const float *self_obs,
    int so_stride,
    int bsz,
    int grid_size,
    int mem_dim,
    int hid_dim,
    float rho,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    const float *b1,
    const float *decay_logit,
    const float *env_dims,
    float *out_mem
);

/* Nav Loop T11 (#1011 Backlog #4): fused CPU B=5 kernels for RevisitGridMemory.
 * Thread-safe and re-entrant; borrows all input pointers without retaining them.
 * out_mem == prev_mem aliasing is safe in ts_revisit_mem_step_write_cpu. Returns 0 on success, -1 on invalid args. */
int ts_revisit_mem_step_write_cpu(
    const float *prev_mem,
    const float *self_obs,
    int so_stride,
    const float *prev_act,      /* nullable */
    int pa_stride,
    const uint8_t *has_prev,    /* nullable: 0 skips slip write for row b */
    const float *prev_xy,       /* nullable: [bsz, 2] world meters */
    const float *rule_card,     /* nullable: [rc_rows, rc_stride] */
    int rc_rows,                /* 0=unused, 1=broadcast, bsz=per-row */
    int rc_stride,
    int ego_move_frame,         /* non-zero=ego heading frame, 0=world frame */
    int bsz,
    int grid_size,
    int mem_dim,
    float rho,
    const float *base_gamma,    /* length 5 */
    const float *base_alpha,    /* length >= 3: [v0, v1, slip_base, ...] */
    const float *env_dims,      /* nullable: [bsz] meters */
    float *out_mem
);

int ts_revisit_mem_read_actor_cpu(
    const float *grid_bhwc,
    int bsz,
    int h_sz,
    int w_sz,
    int c_sz,
    const float *self_obs,
    int so_stride,
    const float *fwd_flat,
    const float *lat_flat,
    int n_pts,
    const float *env_dims,
    int read_in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    float *out_actor
);

/* Fused single-call CPU write+read kernel for RevisitGridMemory (revisit_step_encode).
 * Eliminates Python prev_act/prev_xy/h_in allocations and intermediate mem round-trip.
 * prev_mem, prev_move_dir, delta_xy_m, done_prev, rule_card, env_dims are all nullable.
 * pmv_kind: 0=none, 1=int64, 2=int32, 3=uint8, 4=int8, 5=int16.
 * out_mem == prev_mem aliasing is safe. Returns 0 on success, -1 on invalid args. */
int ts_revisit_mem_step_encode_cpu(
    const float *prev_mem,
    const float *self_obs,
    int so_stride,
    const void *prev_move_dir,
    int pmv_kind,
    const float *delta_xy_m,
    const uint8_t *done_prev,
    const float *rule_card,
    int rc_rows,
    int rc_stride,
    int ego_move_frame,
    int bsz,
    int grid_size,
    int mem_dim,
    float rho,
    const float *base_gamma,
    const float *base_alpha,
    const float *env_dims,
    const float *fwd_flat,
    const float *lat_flat,
    int n_pts,
    int read_in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    float *out_mem,
    float *out_actor
);

/* Track B PR 2: fused CPU B=5 kernels for SelfSpatialMemory (32x32x9, polar-33)
 * and EgoLocalBPRead (32x32x10 NCHW float32/uint8, polar-25). Thread-safe, re-entrant,
 * zero heap allocations. out_mem == prev_mem aliasing is safe in ts_self_spatial_step_encode_cpu.
 * Returns 0 on success, -1 on invalid args. */
int ts_self_spatial_step_encode_cpu(
    const float *prev_mem,
    const float *prev_scalars,  /* nullable: [bsz, 7] [alive,he_chg,smk_chg,ammo,fire_cd,hp,armor] */
    const float *self_obs,
    int so_stride,
    const float *ray_obs,       /* nullable: [bsz, n_rays, ray_stride] */
    int n_rays,
    int ray_stride,
    const void *prev_move_dir,  /* nullable */
    int pmv_kind,
    const float *delta_xy_m,    /* nullable: [bsz, 2] */
    const uint8_t *done_prev,   /* nullable: [bsz] */
    const float *rule_card,     /* nullable: [rc_rows, rc_stride] */
    int rc_rows,
    int rc_stride,
    int ego_move_frame,
    int bsz,
    int grid_size,
    int mem_dim,
    float rho,
    float vision_range,
    const float *base_gamma,    /* length 9 */
    const float *base_alpha,    /* length 9 */
    const float *env_dims,      /* nullable: [bsz] meters */
    const float *fwd_flat,      /* length n_pts */
    const float *lat_flat,      /* length n_pts */
    int n_pts,
    int read_in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    float *out_mem,
    float *out_scalars,         /* nullable: [bsz, 7] */
    float *out_actor
);

int ts_ego_bp_read_cpu(
    const void *bp_nchw,        /* [bsz, c_sz, h_sz, w_sz] float32 (is_u8==0) or uint8 (is_u8!=0) */
    int is_u8,
    int bsz,
    int c_sz,
    int h_sz,
    int w_sz,
    const float *self_obs,
    int so_stride,
    const float *fwd_flat,      /* length n_pts */
    const float *lat_flat,      /* length n_pts */
    int n_pts,
    const float *env_dims,      /* nullable: [bsz] meters */
    int read_in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    float *out_actor
);

/* Fused CPU inference kernels for src/fast/ (EquivariantFireContext, EquivariantAimScorer,
 * _augment_tokens, _encode_rays, _split_nav_obs). Thread-safe, zero heap allocations. */
int ts_fast_fire_ctx_cpu(
    const float *feat_in,
    const float *self_obs,
    int so_stride,
    const float *ray_obs,
    int n_rays,
    int ray_stride,
    const float *tokens,
    int n_tok,
    int tk_stride,
    const uint8_t *token_mask,
    int bsz,
    int d_model,
    int hid_dim,
    int out_dim,
    float wall_close_norm,
    float ally_close_norm,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    const float *b1,
    float *out_logits
);

int ts_fast_aim_scorer_cpu(
    const float *feat_in,
    const float *tokens,
    int n_tok,
    int tk_stride,
    const uint8_t *token_mask,
    const float *aim_deltas_deg,
    int bsz,
    int d_model,
    int num_aim,
    int hid_dim,
    const float *w0,
    const float *b0,
    const float *w1,
    const float *b1,
    float *out_logits
);

int ts_fast_fire_ctx_nonvis_cpu(
    const float *feat_in,
    const float *self_obs,
    int so_stride,
    const float *ray_obs,
    int n_rays,
    int ray_stride,
    const float *tokens,
    int n_tok,
    int tk_stride,
    const uint8_t *token_mask,
    int bsz,
    int d_model,
    int hid_dim,
    int nv_hid_dim,
    int out_dim,
    float vision_range,
    float wall_close_norm,
    float ally_close_norm,
    const float *w0,
    const float *b0,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *w1,
    const float *b1,
    const float *nv_w0,
    const float *nv_b0,
    const float *nv_ln_w,
    const float *nv_ln_b,
    float nv_ln_eps,
    const float *nv_w1,
    const float *nv_b1,
    float *out_logits
);

int ts_fast_aim_scorer_nonvis_cpu(
    const float *feat_in,
    const float *tokens,
    int n_tok,
    int tk_stride,
    const uint8_t *token_mask,
    const float *aim_deltas_deg,
    int bsz,
    int d_model,
    int num_aim,
    int hid_dim,
    int nv_hid_dim,
    const float *w0,
    const float *b0,
    const float *w1,
    const float *b1,
    const float *nv_w0,
    const float *nv_b0,
    const float *nv_w1,
    const float *nv_b1,
    float *out_logits
);

int ts_fast_augment_tokens_cpu(
    const float *tokens,
    int bsz,
    int n_tok,
    int tk_stride,
    int token_dim,
    float *out_aug,
    int64_t *out_sub
);

int ts_fast_encode_rays_cpu(
    const float *ray_obs,
    const float *centers,
    int n_rows,
    int num_classes,
    float *out_enc
);

int ts_fast_split_nav_obs_cpu(
    const float *nav_obs,
    int n_rows,
    int nav_dim,
    float *out_nav
);

int ts_fast_split_nav_obs_ex_cpu(
    const float *nav_obs,
    int n_rows,
    int nav_dim,
    int preserve_ally_flag,
    float *out_nav
);

/* Turn 31 (#1011 Priority 2): fused CPU B=5 kernel for GridPropPlanner min-plus Bellman
 * propagation + heading-aligned ring/gradient readout + bias-free Linear(21->hid)->SiLU->Linear.
 * Thread-safe and re-entrant; zero heap allocations; inactive/dead rows emit exact 0.0f. */
int ts_grid_prop_cpu(
    const float *self_obs,
    int so_stride,
    const float *revisit_bhwc,
    const float *slam_bhwc,
    const float *ever_clr_bhw,
    const float *env_dims,
    int bsz,
    int g_sz,
    int num_steps,
    const float *cost_w,
    float cost_bias,
    float w_orth,
    float w_diag,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *w1,
    float *out_actor
);

/* Nav Loop T19 (#1011 Backlog #2): fused CPU B=5 kernel for proprioceptive slip features
 * (realized Δpos * 20 Hz vs prev_act) + bias-free Linear(10->hid)->SiLU->Linear(hid->d_model)
 * + optional residual add (out_feat[b,d] = (in_feat ? in_feat[b,d] : 0) + mlp(slip)).
 * Thread-safe and re-entrant; borrows all pointers without retaining them.
 * out_feat == in_feat aliasing is safe. Returns 0 on success, -1 on invalid args. */
int ts_proprio_slip_skip_cpu(
    const float *self_obs,
    int so_stride,
    const float *prev_act,
    int pa_stride,
    const float *prev_xy,
    int pxy_stride,
    const float *rule_card,     /* nullable: [rc_rows, rc_stride] */
    int rc_rows,                /* 0=unused, 1=broadcast, bsz=per-row */
    int rc_stride,
    int ego_move_frame,         /* non-zero=ego heading frame, 0=world frame */
    int bsz,
    int in_dim,                 /* must be 10 (PROPRIO_SLIP_DIM) */
    int hid_dim,                /* 1..128 */
    int d_model,                /* >0 */
    const float *w0,            /* [hid_dim, in_dim] row-major */
    const float *w1,            /* [d_model, hid_dim] row-major */
    const float *in_feat,       /* nullable: [bsz, d_model] */
    float *out_feat             /* [bsz, d_model] */
);

int ts_horizon_pyramid_bottleneck_cpu(
    int bsz,
    const float *h_t,
    int h_dim,
    int h_stride,
    const float *z_opp,
    int opp_dim,
    int opp_stride,
    const float *z_team,
    int team_dim,
    int team_stride,
    const float *z_macro,
    int macro_dim,
    int macro_stride,
    int in_dim,
    int hidden_dim,
    int pyr_dim,
    const float *enc0_w,
    const float *enc0_b,
    const float *enc2_w,
    const float *enc2_b,
    const float *ln_w,
    const float *ln_b,
    float ln_eps,
    const float *sm_w,
    const float *sm_b,
    const float *ei_w,
    const float *ei_b,
    const float *tc_w,
    const float *tc_b,
    const float *tw_w,
    const float *tw_b,
    const float *to_actor_w,
    int d_model,
    float *out_z_lat,
    float *out_entropies,
    float *out_summary,
    float *out_actor_res
);
#endif

/* #269 Items 5 + 6: Lowest unoccluded height z_min at (x1, y1) seen from (x0, y0, z0) over LOW_COVER.
 * Optional out_hit_t receives distance to occluding/shadowing sandbag; out_occluded receives 1 iff
 * the 3D segment to (x1, y1, z_top) dips below LOW_COVER. */
float ts_low_cover_min_z_tiles(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z_top,
    float *out_hit_t,
    int *out_occluded
);

#ifndef TS_CUDA_CORE_ONLY
/* Symmetric frequency-dependent acoustic occlusion between (x0, y0) and (x1, y1) over TS_MAP_CELLS
 * tiles. Thread-safe and re-entrant; borrows tiles and optional out_attenuation without retaining
 * pointers. If tiles is NULL (or coords are NaN), returns 0.0f and sets *out_attenuation = 1.0f. */
float ts_acoustic_occlusion_tiles(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    uint8_t sound_kind,
    float *out_attenuation
);
#endif

/* Utility: sizeof checks for ctypes ABI verification */
int ts_sizeof_mutator_spec(void);
int ts_sizeof_render_snapshot(void);
int ts_sizeof_episode_stats(void);
int ts_sizeof_env(void);
int ts_sizeof_event(void);
int ts_sizeof_comms_event(void);
int ts_sizeof_comms_stats(void);
int ts_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* TACTISWARM_CORE_H */
