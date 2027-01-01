/* ============================================================================
 * TactiSwarm 2D — High-Performance Bit-Deterministic C99 Tactical Engine
 *
 * Implements the shared contract in tactiswarm_core.h:
 *   - Procedural 3-lane tactical map generator (Site A, Site B, 3 lanes + cover)
 *   - 60 Hz substepped physics (3 substeps per 20 Hz tick), circle-vs-AABB & soft
 *     body separation, friction-scaled velocity integration
 *   - Swept projectile ballistics with PAPER_WALLS piercing, RICOCHET bouncing,
 *     2x flank cone damage, FRIENDLY_FIRE, and crossfire assist detection
 *   - 2D DDA raycaster (24 rays + exact LOS + smoke LOS blocking telemetry)
 *   - Auto-channel site arm/defuse + Syte-proof 6-component decomposed rewards
 *   - Strictly honest-view token observations + CTDE global state + 60 FPS snap
 *   - OpenMP parallel batching across environments with zero shared mutable state
 *
 * TEAM NAMING — ENGINE vs DISPLAY (read before touching any blue_ / red_ name):
 *   The engine's internal blue/red naming predates the displayed faction
 *   convention and is INVERTED relative to what the viewer renders:
 *     engine team 0 = internal "blue" (blue_*, kills_blue, ...)
 *                   = displayed RED  = Terrorists / Attack  (arms the site)
 *     engine team 1 = internal "red"  (red_*, kills_red, ...)
 *                   = displayed BLUE = Counter-Terrorists / Defend (defuses)
 *   stats.winner is engine-keyed: winner 0 = engine team 0 = displayed Red.
 *   The display swap happens downstream (viewer team rendering and
 *   present_win_reason in tools/record_match_video.py); everything in this
 *   file, tactiswarm_core.cu, tactiswarm_core.h and sim/contract.py stays
 *   engine-keyed. Guarded by tests/test_mechanics_docs.py.
 * ============================================================================ */

#include "tactiswarm_core.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP) && !defined(TS_CUDA_CORE_ONLY)
#include <omp.h>
#endif

#ifdef __CUDACC__
#define TS_HD                        __device__
#define TS_HD_BOTH                   __host__ __device__
#define TS_NOINLINE                  __noinline__
#define TS_STATIC_CONST              __device__ __constant__ static const
#define TS_LOCAL_CONST               static constexpr
#define TS_STATIC_ASSERT(cond, msg)  static_assert(cond, msg)
#define TS_ALIGNOF(T)                alignof(T)
#else
#define TS_HD
#define TS_HD_BOTH
#define TS_NOINLINE
#define TS_STATIC_CONST              static const
#define TS_LOCAL_CONST               static const
#define TS_STATIC_ASSERT(cond, msg)  _Static_assert(cond, msg)
#define TS_ALIGNOF(T)                _Alignof(T)
#endif

/* Correctly rounded FP32 sin/cos via FP64 so C99 (glibc libm) and CUDA (libdevice)
 * agree bit-for-bit across exact trigonometric thresholds (e.g. cos(60 deg) == 0.5f,
 * where CUDA cosf() differs by 1 ULP on ~21% of angles). Kept __noinline__ on CUDA
 * to avoid inflating register pressure in step_env (193 regs on sm_86). */
#ifdef __CUDACC__
__device__ __noinline__ static float ts_cosf(float x) {
    return (float)cos((double)x);
}
__device__ __noinline__ static float ts_sinf(float x) {
    return (float)sin((double)x);
}
__device__ __noinline__ static float ts_expf(float x) {
    return (float)exp((double)x);
}
#else
static inline float ts_cosf(float x) {
    return (float)cos((double)x);
}
static inline float ts_sinf(float x) {
    return (float)sin((double)x);
}
static inline float ts_expf(float x) {
    return (float)exp((double)x);
}
#endif

TS_STATIC_ASSERT(sizeof(TSMutatorSpec) == 64, "TSMutatorSpec must be exactly 64 bytes");
TS_STATIC_ASSERT(TS_ALIGNOF(TSMutatorSpec) == 4, "TSMutatorSpec must keep natural 4-byte alignment");
TS_STATIC_ASSERT(sizeof(TSAction) == 4, "TSAction must be exactly 4 bytes");
TS_STATIC_ASSERT(sizeof(TSAgent) == 352, "TSAgent must be exactly 352 bytes (ABI v5)");
TS_STATIC_ASSERT(offsetof(TSAgent, exhaust_slew_pack) == 115, "exhaust_slew_pack must be at offset 115");
TS_STATIC_ASSERT(offsetof(TSAgent, shield_raise_cd) == 261, "shield_raise_cd must be at offset 261");
TS_STATIC_ASSERT(offsetof(TSAgent, prev_vis_mask) == 262, "prev_vis_mask must be at offset 262");
TS_STATIC_ASSERT(offsetof(TSAgent, active_slot) == 264, "active_slot must be at offset 264");
TS_STATIC_ASSERT(offsetof(TSAgent, rustle_cd) == 271, "rustle_cd must be at offset 271");
TS_STATIC_ASSERT(offsetof(TSAgent, evade_kind) == 272, "evade_kind must be at offset 272");
TS_STATIC_ASSERT(offsetof(TSAgent, gun_ready_cd) == 275, "gun_ready_cd must be at offset 275");
TS_STATIC_ASSERT(offsetof(TSAgent, prone_reveal_ticks) == 279, "prone_reveal_ticks must be at offset 279");
TS_STATIC_ASSERT(offsetof(TSAgent, evade_dx) == 280, "evade_dx must be at offset 280");
TS_STATIC_ASSERT(sizeof(TSDroppedWeapon) == 12, "TSDroppedWeapon must be exactly 12 bytes");
TS_STATIC_ASSERT(offsetof(TSDroppedWeapon, reserve_ammo) == 11, "reserve_ammo must be at offset 11");
TS_STATIC_ASSERT(sizeof(TSCommsEvent) == 24, "TSCommsEvent must be exactly 24 bytes (ABI v5)");
TS_STATIC_ASSERT(sizeof(TSCommsStats) == 128, "TSCommsStats must be exactly 128 bytes (ABI v5)");
TS_STATIC_ASSERT(sizeof(TSCommsState) == 7680, "TSCommsState must be exactly 7680 bytes (ABI v5)");
TS_STATIC_ASSERT(sizeof(TSEnv) == 55616, "TSEnv must be exactly 55616 bytes (ABI v5, TS_MAX_FLASHES=16)");
TS_STATIC_ASSERT(sizeof(TSEnv) % 64 == 0, "TSEnv size must be 64-byte aligned");
TS_STATIC_ASSERT(TS_ALIGNOF(TSEnv) == 64, "TSEnv must be 64-byte aligned");
TS_STATIC_ASSERT(offsetof(TSEnv, spec) == 0, "TSEnv::spec must remain at offset 0");
TS_STATIC_ASSERT(sizeof(TSEvent) == 16, "TSEvent must be exactly 16 bytes");
TS_STATIC_ASSERT(sizeof(TSEpisodeStats) == 180, "TSEpisodeStats must be exactly 180 bytes");
TS_STATIC_ASSERT(TS_NUM_EVENT_KINDS == 17, "TS_NUM_EVENT_KINDS must remain 17");
TS_STATIC_ASSERT(sizeof(TSRenderSnapshot) == 9212, "TSRenderSnapshot must be exactly 9212 bytes (RFC #1561, TS_MAX_FLASHES=16)");

#define TS_PI             3.14159265358979323846f
#define TS_TWO_PI         6.28318530717958647692f
#define TS_DEG2RAD        (TS_PI / 180.0f)
#define TS_RAD2DEG        57.29578f

#define TS_AGENT_RADIUS   0.65f
#define TS_DT_TICK        (1.0f / (float)TS_POLICY_HZ)
#define TS_DT_SUB         (1.0f / (float)TS_PHYSICS_HZ)
#define TS_WALK_SPEED     4.5f
#define TS_SPRINT_SPEED   7.2f
#define TS_FLANK_COS_LIM  0.5f        /* cos(60 deg): outside front 120 deg cone */
#define TS_MEM_MAX_AGE          200   /* 10.0 seconds @ 20 Hz (legacy) */
#define TS_MEM_MAX_AGE_REALISM  100   /* 5.0 seconds @ 20 Hz (M2 realism) */
#define TS_ONETAP_SPREAD_RAD    (2.0f * TS_DEG2RAD)
#define TS_ONETAP_DMG_MULT      1.8f
#define TS_SPREAD_OBS_MAX       (30.0f * TS_DEG2RAD)
#define TS_LOW_COVER_TARGET_R   1.45f
#define TS_LOW_COVER_SHOOTER_R  1.50f
#define TS_SUPPRESS_RADIUS      1.80f
#define TS_SUPPRESS_HEAVY_RAD   2.40f
#define TS_SUPPRESS_SPREAD_RAD  (8.0f * TS_DEG2RAD)
#define TS_SUPPRESS_CALM_TICKS  10u
#define TS_SUPPRESS_DECAY       0.025f
#define TS_SUPPRESS_ASSIST_MIN  0.30f
#define TS_SUPPRESS_ASSIST_WIN  60u
#define TS_DOOR_INIT_HP         3u
#define TS_SHOTGUN_DOOR_BREACH_RANGE 8.0f
#define TS_DOOR_PEN_MULT_SHOTGUN 0.40f
#define TS_DOOR_PEN_MULT_CARBINE 0.50f
#define TS_DOOR_PEN_MULT_DMR     0.65f
#define TS_DOOR_PEN_MULT_PISTOL  0.35f
#define TS_VAULT_TICKS          6u
#define TS_LOW_VAULT_TICKS      8u     /* RFC #188 §3.2 Low Roll-Over (EVADE from a crouch) */
#define TS_VAULT_STAMINA        0.25f
#define TS_VAULT_ADJ_DIST       1.10f
#define TS_CROUCH_SPREAD_MULT   0.70f
#define TS_VAULT_SPREAD_MULT    1.50f
#define TS_HELMET_MIN_DMG       38.0f
#define TS_COVER_ARMOR_FLOOR    0.45f
#define TS_MED_POOL_INIT        30.0f
#define TS_HEAL_CALM_TICKS      20u
#define TS_HEAL_RANGE           2.40f
#define TS_HEAL_RATE            0.75f
#define TS_HEAL_MAX_HP_FRAC     0.85f
#define TS_FLASH_SPEED          18.0f
#define TS_FLASH_FUSE_TICKS     12u
#define TS_FLASH_RADIUS         14.0f
#define TS_FLASH_COS_LIM        0.17364818f /* cos(80 deg) */
#define TS_FLASH_CONCUSS_RADIUS 5.0f
#define TS_BLIND_TICKS          40u
#define TS_CONCUSS_BLIND_TICKS  18u
#define TS_BLIND_VISION_RANGE      3.0f
#define TS_FLASH_COS_FULL          0.60181502f /* cos(53 deg) */
#define TS_FLASH_COS_PERIPH       -0.25881905f /* cos(105 deg) */
#define TS_FLASH_FULL_DIST         3.5f
#define TS_FLASH_FAR_FLOOR         0.30f       /* 13.5 m @ 0 deg -> 13 t */
#define TS_FLASH_MIN_BLIND_TICKS   6u          /* 0.30 s floor against glance spam */
#define TS_FLASH_SHIELD_DROP_TICKS 8u          /* 0.40 s min blind to drop shield */
#define TS_FLASH_CONCUSS_SUPPRESS  0.55f       /* peak M84 shockwave suppression (enemy only) */
#define TS_BLIND_RECOVER_TICKS     12u         /* 0.60 s quadratic vision recovery */
#define TS_DROP_PICKUP_RANGE    1.50f
#define TS_SCAVENGE_CD          20u
/* TS_RULE_AMMO_CQB scavenge: a picked-up primary is ready after 5 ticks whatever its class, and
 * fire_cd is clamped to the same value. RFC #128 section 2 specifies this ("re-equipping Primary
 * with draw_cd = 5"); the class draw times in WEAPON_DRAW_TICKS (8 for a primary) apply only to
 * SWITCH_SIDEARM and the dry-weapon cascade. */
#define TS_SCAVENGE_DRAW_TICKS  5u
#define TS_SHIELD_BASE_HP       80.0f
#define TS_SHIELD_COS_LIM       0.66913061f /* cos(48 deg) */
#define TS_SHIELD_ABSORB_FRAC   0.65f
#define TS_SHIELD_FIRE_CD       10u
#define TS_SHIELD_RAISE_CD      8u
#define TS_SHIELD_THROW_CD      10u
#define TS_SHIELD_PING_CD       6u
#define TS_SHIELD_SPEED_MULT    0.85f
#define TS_SPRINT_STAMINA_MIN   0.05f
#define TS_SPRINT_EXHAUST_TICKS 12u
#define TS_ALLY_SHOOTOVER_DIST  2.5f
#define TS_STRAFE_SPEED_MULT    0.85f
#define TS_BACKPEDAL_SPEED_MULT 0.72f
#define TS_SPRINT_TURN_CAP_RAD  (15.0f * TS_DEG2RAD)
#define TS_WHIP_TURN_RAD        (40.0f * TS_DEG2RAD)
#define TS_WHIP_TURN_STAMINA    0.02f
#define TS_SLEW_BLUR_START_RAD  0.45f
#define TS_SLEW_BLUR_SPAN_RAD   1.20f
#define TS_SLEW_BLUR_MAX_CUT    0.65f
#define TS_TURN_BLOOM_COEFF_REALISM 0.45f
#define TS_TURN_BLOOM_DECAY_MOVE    0.86f
#define TS_TURN_BLOOM_DECAY_STILL   0.76f
#define TS_PING_CD_REALISM      100u
#define TS_PING_DEDUP_RADIUS    4.0f
#define TS_PING_ASSIST_RADIUS   4.0f
#define TS_PING_FIRE_CD         4u
#define TS_PING_SOUND_RADIUS    6.0f
#define TS_PING_SOUND_TTL       8u
#define TS_SOUND_RADIO_CALLOUT  6u
#define TS_SMOKE_CD_REALISM     40u
#define TS_UTIL_HOLSTER_CD      8u
#define TS_FLASH_UTIL_BLIND_REW        0.08f /* Added enemy blind credit in REW_UTILITY (scaled by delta_blind/40) */
#define TS_FLASH_UTIL_ASSIST_KILL_REW  0.06f /* Teammate flash-assist kill credit in REW_UTILITY */
/* Slice R4 (M8 + Tier 1 Quick Wins B1, B2, B5, B7, B8; gated under TS_RULE_TACTICAL_REALISM) */
#define TS_COVER_DMG_STAND_REALISM   0.70f /* HE blast shielding over LOW_COVER */
#define TS_COVER_DMG_CROUCH_REALISM  0.55f /* HE blast shielding over LOW_COVER */
/* #269 Items 5 + 6: Geometry-derived exposed-fraction hitbox, damage & z_min over LOW_COVER */
#define TS_COVER_EXPOSED_MIN_OCCLUDE 0.10f /* ignore < 10% shin/ankle shadows (f > 0.90) */
#define TS_COVER_HIT_R_MIN           0.26f /* head-only crown hit radius floor (r = 0.26 + 0.39*f) */
#define TS_COVER_DMG_BASE_MIN        0.40f /* base exposed-fraction floor before head mult */
#define TS_COVER_HEAD_RAMP_F         0.32f /* torso hidden -> head multiplier ramps in */
#define TS_COVER_HEAD_BOOST          0.25f /* modest up-to-1.25x head-only multiplier */
#define TS_COVER_HEAD_ONLY_F         0.28f /* head-only threshold for breakable helmet trigger */
#define TS_COVER_DMR_MITIGATION      0.60f /* DMR retains 60% of standard cover reduction (ignores 40%) */
#define TS_AIM_Z_MARGIN              0.05f /* #269 Item 6: visible aim height margin above z_min */
#define TS_LEAN_OFFSET              0.35f
#define TS_LEAN_HIT_R               0.40f
#define TS_LEAN_MAX_SPEED           3.0f
#define TS_LEAN_BRACE_SPEED         1.5f
#define TS_LEAN_SPREAD_MULT         0.75f
#define TS_SUPPRESS_OPEN_MULT       1.35f
#define TS_SUPPRESS_COVER_MULT      0.65f
#define TS_FIRST_SHOT_FOCUS_MULT    0.55f
#define TS_FIRST_SHOT_IDLE_TICKS    8u
#define TS_FIRST_SHOT_MAX_SPEED     0.5f
#define TS_FIRST_SHOT_MAX_BLOOM     0.05f
#define TS_TAG_SPEED_MULT           0.65f
#define TS_TAG_TICKS                8u
/* Default-ON ballistic aim punch, armor/shield mitigation & helmet-dink concussion */
#define TS_AIM_PUNCH_BASE_DEG         7.0f
#define TS_AIM_PUNCH_REF_DMG          40.0f
#define TS_AIM_PUNCH_SEV_MIN          0.20f
#define TS_AIM_PUNCH_SEV_MAX          1.40f
#define TS_AIM_PUNCH_ARMOR_MULT       0.22f
#define TS_AIM_PUNCH_ARMOR_BREAK_MULT 0.80f
#define TS_AIM_PUNCH_SHIELD_MULT      0.15f
#define TS_AIM_PUNCH_SHIELD_MAX_RAD   (1.5f * TS_DEG2RAD)
#define TS_AIM_PUNCH_SHIELD_BREAK_MIN (7.0f * TS_DEG2RAD)
#define TS_AIM_PUNCH_DINK_MIN_RAD     (9.0f * TS_DEG2RAD)
#define TS_AIM_PUNCH_FF_MULT          0.50f
#define TS_AIM_PUNCH_MAX_SHOT_RAD     (12.0f * TS_DEG2RAD)
#define TS_AIM_PUNCH_MAX_TICK_RAD     (14.0f * TS_DEG2RAD)
#define TS_RECOIL_BLOOM_MAX_RAD       (20.0f * TS_DEG2RAD)
#define TS_AIM_PUNCH_LIGHT_HP_THRESH  15.0f
#define TS_DINK_SUPPRESS              0.35f
#define TS_ARMOR_BREAK_SUPPRESS       0.15f
#define TS_SHIELD_BREAK_SUPPRESS      0.30f
/* RFC #188 TS_RULE_DYNAMIC_MOVEMENT: move-vs-shoot fire discipline & pacing (M1) */
#define TS_DYN_TAG_TICKS            4u     /* softer bullet tagging: 0.20 s */
#define TS_DYN_TAG_SPEED_MULT       0.72f
#define TS_DYN_STAMINA_REGEN        0.022f /* vs legacy 0.015/tick */
#define TS_DYN_EXHAUST_TICKS        8u     /* winded lockout 0.40 s (vs 12 t) */
#define TS_DYN_CROUCH_SPEED_MULT    0.48f  /* slicing-the-pie crouch-walk (vs 0.60) */
#define TS_DYN_PIE_MAX_FRAC         0.56f  /* pie_max_spd = 0.56 * role walk speed */
#define TS_DYN_PLANTED_SPEED        0.5f
#define TS_DYN_PLANTED_MAX_BLOOM    0.05f
#define TS_DYN_PIE_MAX_DAIM         (5.0f * TS_DEG2RAD)
#define TS_DYN_PIE_MOVE_MULT        0.60f
#define TS_DYN_PIE_FOCUS_CAP        128u
#define TS_DYN_FOCUS_STEP_STAND     43u    /* 6 t to full focus */
#define TS_DYN_FOCUS_STEP_BRACED    64u    /* 4 t (crouched / prone / wall-braced) */
#define TS_DYN_SCOPE_STEP_STAND     20u    /* 7 t to steady (0.35 s), 13 t to settled scope (0.65 s) */
#define TS_DYN_SCOPE_STEP_BRACED    30u    /* 5 t (0.25 s) and 9 t (0.45 s) crouched, prone or wall-braced */
#define TS_DYN_SCOPE_TURN_COST      8.0f   /* focus lost per degree the gun turns */
#define TS_DYN_SCOPE_KEEP_SHIFT     2u     /* a shot keeps a quarter of the focus */
#define TS_DYN_SCOPE_STEADY_Q8      128u   /* spread is fully tight from here on */
#define TS_DYN_SCOPE_BONUS_Q8       64u    /* damage bonus starts above this and is full at 255 */
#define TS_DYN_SCOPE_PINNED_SUPP    0.35f  /* suppression at or above this holds focus low */
#define TS_DYN_SCOPE_PINNED_Q8      96u    /* focus ceiling while pinned by fire */
#define TS_DYN_SCOPE_RANGE_MIN      15.0f  /* metres; closer than this a settled scope adds nothing */
#define TS_DYN_SCOPE_RANGE_FULL     25.0f  /* metres; full bonus */
#define TS_DYN_SCOPE_DMG_BONUS      2.05f  /* up to 3.05x: settled hit drops an unhurt rifleman at 25-45 m */
#define TS_DYN_VAULT_READY_TICKS    3u     /* post-vault weapon-ready lock */
#define TS_DYN_VAULT_SETTLE_RAD     0.105f /* +6 deg post-vault settle bloom */
#define TS_DYN_SPRINT_PREV_BIT      0x01u
/* RFC #188 M2: TS_ACT_EVADE */
#define TS_DYN_TEMP_POSTURE_BIT     0x02u   /* dyn_flags: end posture of a maneuver, auto-released */
#define TS_DYN_LOW_VAULT_BIT        0x04u   /* dyn_flags: crouched Low Roll-Over vault */
/* dyn_flags bits 3-4: the posture request held before the maneuver that left a temporary posture.
 * The release returns to it, so a chosen crouch / prone outlives an evade. Meaningful only with
 * TS_DYN_TEMP_POSTURE_BIT set or an evade running; STAND (0) otherwise. */
#define TS_DYN_PRE_POSTURE_SHIFT    3u
#define TS_DYN_PRE_POSTURE_MASK     0x18u
#define TS_DYN_EVADE_STAMINA        0.25f
#define TS_DYN_TICK_DT              0.05f
#define TS_DYN_ICE_FRICTION         0.5f
#define TS_DYN_SLIDE_MIN_SPEED      5.0f
#define TS_DYN_SLIDE_MIN_ALIGN      0.45f
#define TS_DYN_EVADE_MIN_PROGRESS   0.20f
#define TS_DYN_POSTURE_RELEASE_TICKS 4u
#define TS_DYN_RUSH_DMG             25.0f
#define TS_DYN_RUSH_END_LOCK        4u
#define TS_DYN_RUSH_KNOCK_SPEED     9.0f
#define TS_DYN_STAGGER_TICKS        6u
#define TS_DYN_SPLINTER_R           3.0f
#define TS_DYN_SPLINTER_SUPP        0.45f
#define TS_DYN_HE_PRONE_MULT        0.60f
#define TS_CHANNEL_SOUND_RADIUS     14.0f
#define TS_CHANNEL_SOUND_PERIOD     15u
#define TS_SOUND_SITE_CHANNEL       7u
#define TS_CHANNEL_MAX_SPEED        2.0f
#define TS_SUPPRESS_TURN_THRESH     0.50f
/* Slice R5 (B3 bouncing smoke canisters + bloom, B4 smoke fog cap + muzzle reveal; gated under bit 12) */
#define TS_CANISTER_FLASH              0u
#define TS_CANISTER_SMOKE              1u
#define TS_CANISTER_HE                 2u
#define TS_SMOKE_CANISTER_SPEED        12.0f
#define TS_SMOKE_CANISTER_CROUCH_SPEED 6.4f
#define TS_SMOKE_CANISTER_FUSE_TICKS   14u
#define TS_SMOKE_BLOOM_INIT_R          1.0f
#define TS_SMOKE_BLOOM_TICKS           10u
#define TS_SMOKE_INTERIOR_VISION_RANGE 2.5f
#define TS_SMOKE_CQB_VIS_RANGE         2.20f
#define TS_CQB_RUSTLE_RADIUS           2.20f
#define TS_CQB_RUSTLE_TTL              4u
#define TS_MUZZLE_REVEAL_TICKS         4u
/* Explosive (HE) Grenades (TS_RULE_HE_GRENADES, bit 23 — ON by default in ts_default_mutator) */
#define TS_HE_SPEED                    18.0f
#define TS_HE_CROUCH_SPEED             10.0f
#define TS_HE_FUSE_TICKS               22u
#define TS_HE_WARN_TICKS               15u
#define TS_HE_WARN_RADIUS              7.5f
#define TS_HE_BLAST_SOUND_RADIUS       30.0f
#define TS_HE_BLAST_SOUND_TTL          16u
#define TS_HE_RADIUS                   5.5f
#define TS_HE_INNER_RADIUS             1.5f
#define TS_HE_MAX_DMG                  80.0f
#define TS_HE_MIN_DMG                  15.0f
#define TS_HE_DOOR_RADIUS              3.0f
#define TS_HE_RESTITUTION              0.65f
#define TS_HE_SUBSTEP_DRAG             0.976f
#define TS_HE_STOP_SPEED2              0.25f
#define TS_HE_SHIELD_ABSORB_FRAC       0.50f
#define TS_HE_SUPPRESS_MAX             0.45f
#define TS_HE_SMOKE_TTL_CORE           8u    /* HE blast-dispersed smoke core ttl (<= 1.5 m; 0.40 s dissolve) */
#define TS_HE_SMOKE_TTL_EDGE           20u   /* HE blast-dispersed smoke edge ttl (at 5.5 m; 1.00 s dissolve) */
#define TS_HE_BLAST_Z                  0.15f /* #269 Item 7: floor-detonating HE blast center height */
#define TS_HE_PRONE_COVER_REALISM      0.35f /* #269 Item 7: prone/diving hugging LOW_COVER (<= 1.45 m) */
#define TS_HE_PRONE_FAR_COVER_REALISM  0.55f /* #269 Item 7: prone/diving shrapnel-blocked >= 3.0 m behind cover */
#define TS_HE_PRONE_COVER_LEGACY       0.25f /* #269 Item 7: prone/diving hugging LOW_COVER (!realism) */
#define TS_HE_PRONE_FAR_COVER_LEGACY   0.45f /* #269 Item 7: prone/diving shrapnel-blocked >= 3.0 m behind cover (!realism) */
#define TS_HE_COVER_WRAP_DIST          3.0f  /* #269 Item 7: behind-cover distance where blast wave wraps down */
/* RFC #1561 Slice 4a: non-farmable HE outcome & smoke-dispersion credit routed to TS_REW_UTILITY
 * (keeps TS_REW_COMBAT untouched and empty throws/door breaches strictly 0.0; Syte-proof at w_u=0.02). */
#define TS_HE_UTIL_DMG_REW             0.25f /* Per clamped enemy HP frac lost (actual hp_lost / max_hp) */
#define TS_HE_UTIL_KILL_REW            0.50f /* Per enemy HE elimination */
#define TS_HE_UTIL_SELF_FLAT           0.10f /* Flat penalty on any self-damage */
#define TS_HE_UTIL_SELF_DMG_REW        0.30f /* Per clamped self HP frac lost */
#define TS_HE_UTIL_SELF_KILL_PEN       0.65f /* Lethal HE self-kill penalty (dominates single-kill trade) */
#define TS_HE_UTIL_FF_FLAT             0.25f /* Flat penalty on teammate FF hit (when FF active) */
#define TS_HE_UTIL_FF_DMG_REW          0.25f /* Per clamped teammate HP frac lost */
#define TS_HE_UTIL_TK_PEN              0.50f /* Teammate HE kill penalty */
#define TS_HE_UTIL_SMOKE_DISP_REW      0.08f /* Once-per-HE bonus for dispersing tactical enemy smoke */
#define TS_HE_UTIL_DOOR_BREACH_REW     0.04f /* Once-per-HE bonus for breaching a door on enemy/site path */
#define TS_HE_SMOKE_DISP_MIN_CUT       40u   /* Min TTL ticks removed (2.0 s) to earn dispersion credit */
#define TS_HE_SMOKE_DISP_ENEMY_R       5.0f  /* Extra margin past smoke radius for nearby/hidden enemy */
#define TS_HE_SMOKE_DISP_SITE_MARGIN   2.0f  /* Extra margin past site_r + smoke_r for site-blocking smoke */
#define TS_HE_DOOR_SITE_MARGIN         6.0f  /* Extra margin past site_r for tactical site-path door breach */
#define TS_HE_DOOR_ENEMY_R             10.0f /* Max distance from breached door to unoccluded alive enemy */
/* Posture system: stand / crouch / prone, adopted voluntarily through ts_set_manual_posture.
 * Lower postures trade movement speed for accuracy and a smaller bullet hitbox. The automatic
 * cover-brace crouch keeps its legacy effects only (spread + LOW_COVER bonuses): the speed and
 * open-ground hitbox modifiers below apply to a voluntarily adopted posture. */
#define TS_PRONE_SPREAD_MULT           0.45f /* vs 0.70x crouched, 1.00x standing */
#define TS_POSTURE_SHIFT_SPREAD_MULT   1.60f /* while dropping prone or getting back up */
#define TS_CROUCH_SPEED_MULT           0.60f /* crouch-walk: 2.7 m/s */
#define TS_PRONE_SPEED_MULT            0.25f /* prone crawl: ~1.1 m/s, also while shifting posture */
#define TS_CROUCH_HIT_R                0.52f /* bullet hit radius, vs 0.65 m standing */
#define TS_PRONE_HIT_R                 0.38f
#define TS_POSTURE_CLOSE_RANGE         3.0f  /* a shooter this close looks down on the body: full hitbox */
#define TS_PRONE_DOWN_TICKS            8u    /* 0.40 s to drop prone */
#define TS_PRONE_UP_TICKS              10u   /* 0.50 s to get back up */
#define TS_PRONE_TURN_CAP_RAD          (15.0f * TS_DEG2RAD)
#define TS_PRONE_REVEAL_TICKS          4u    /* #269 Item 3: 0.20 s muzzle-flash reveal over LOW_COVER when firing prone */
#define TS_PRONE_CONCEAL_CD_TICKS      30u   /* #269 Item 2/9: 1.50 s post-fire cooldown before 0.45x prone concealment re-engages */
#define TS_PRONE_CRAWL_SOUND_RADIUS    4.0f  /* #269 Item 8: quiet 4 m movement ring while crawling prone */
#define TS_PRONE_CRAWL_SOUND_TTL       8u    /* 0.40 s crawl sound ring TTL */
#define TS_PRONE_CRAWL_MIN_DIST2       (0.005f * 0.005f) /* 5 mm/tick net displacement gate */
#define TS_PRONE_CONCEAL_RANGE_MULT    0.45f /* #269 Item 9: spotting range mult vs stationary, non-firing prone enemy */
#define TS_PRONE_CONCEAL_MAX_SPEED     0.20f /* m/s; prone crawl (~0.65..1.13 m/s) breaks concealment on tick 1 */
#define TS_PRONE_CONCEAL_MAX_SPEED2    (TS_PRONE_CONCEAL_MAX_SPEED * TS_PRONE_CONCEAL_MAX_SPEED)
TS_STATIC_ASSERT(TS_PRONE_REVEAL_TICKS <= 7u, "TS_PRONE_REVEAL_TICKS must fit in [2:0]");
TS_STATIC_ASSERT(TS_PRONE_CONCEAL_CD_TICKS <= 31u, "TS_PRONE_CONCEAL_CD_TICKS must fit in [7:3]");
/* Slice C2b: Finite reserves, Pistol sidearm & Quick-Knife CQB constants */
#define TS_MELEE_RANGE                 2.15f
#define TS_MELEE_BLIND_RANGE           1.60f
#define TS_MELEE_COS_LIM               0.70710678f
#define TS_MELEE_BACKSTAB_COS         -0.5f
#define TS_MELEE_FRONT_DMG             45.0f
#define TS_MELEE_BLIND_DMG             22.5f
#define TS_MELEE_BACKSTAB_DMG          120.0f
#define TS_MELEE_SHIELD_ABSORB         22.5f
#define TS_MELEE_ANIM_TICKS            6u
#define TS_MELEE_SOUND_RADIUS          5.0f
#define TS_MELEE_SOUND_TTL             8u
#define TS_WEAPON_DRAW_SOUND_RADIUS    6.0f
#define TS_WEAPON_DRAW_SOUND_TTL       8u

TS_HD static inline uint8_t ts_get_shield_raise_cd(const TSAgent *a) {
    return (uint8_t)(a->shield_raise_cd & 0x0Fu);
}

TS_HD static inline void ts_set_shield_raise_cd(TSAgent *a, uint8_t v) {
    a->shield_raise_cd = (uint8_t)((a->shield_raise_cd & 0xF0u) | (v & 0x0Fu));
}

TS_HD static inline uint8_t ts_get_muzzle_reveal(const TSAgent *a) {
    return (uint8_t)((a->shield_raise_cd >> 4u) & 0x0Fu);
}

TS_HD static inline void ts_set_muzzle_reveal(TSAgent *a, uint8_t v) {
    a->shield_raise_cd = (uint8_t)((a->shield_raise_cd & 0x0Fu) | ((v & 0x0Fu) << 4u));
}

/* Packed #269 prone firing timers in TSAgent::prone_reveal_ticks (offset 279):
 *   [2:0] = over-cover muzzle-flash plume (0..4, prone fire only)
 *   [7:3] = post-fire distance-concealment cooldown (0..30, any firearm shot) */
TS_HD_BOTH static inline uint8_t ts_get_prone_reveal(const TSAgent *a) {
    return (uint8_t)(a->prone_reveal_ticks & 0x07u);
}

TS_HD_BOTH static inline void ts_set_prone_reveal(TSAgent *a, uint8_t v) {
    a->prone_reveal_ticks = (uint8_t)((a->prone_reveal_ticks & 0xF8u) | (v & 0x07u));
}

TS_HD_BOTH static inline uint8_t ts_get_prone_conceal_cd(const TSAgent *a) {
    return (uint8_t)((a->prone_reveal_ticks >> 3u) & 0x1Fu);
}

TS_HD_BOTH static inline void ts_set_prone_conceal_cd(TSAgent *a, uint8_t v) {
    a->prone_reveal_ticks = (uint8_t)((a->prone_reveal_ticks & 0x07u) | ((uint8_t)((v & 0x1Fu) << 3u)));
}

TS_HD static inline uint16_t ts_get_prev_vis(const TSAgent *a) {
    return (uint16_t)(a->prev_vis_mask & 0x0FFFu);
}

TS_HD static inline void ts_set_prev_vis(TSAgent *a, uint16_t mask) {
    a->prev_vis_mask = (uint16_t)((a->prev_vis_mask & 0xF000u) | (mask & 0x0FFFu));
}

TS_HD static inline uint8_t ts_get_tag_ticks(const TSAgent *a) {
    return (uint8_t)((a->prev_vis_mask >> 12u) & 0x0Fu);
}

TS_HD static inline void ts_set_tag_ticks(TSAgent *a, uint8_t ticks) {
    a->prev_vis_mask = (uint16_t)((a->prev_vis_mask & 0x0FFFu) | (((uint16_t)(ticks & 0x0Fu)) << 12u));
}

TS_HD static inline uint8_t ts_get_sprint_exhausted(const TSAgent *a) {
    return (uint8_t)(a->exhaust_slew_pack & 0x0Fu);
}

TS_HD static inline void ts_set_sprint_exhausted(TSAgent *a, uint8_t v) {
    a->exhaust_slew_pack = (uint8_t)((a->exhaust_slew_pack & 0xF0u) | (v & 0x0Fu));
}

TS_HD static inline uint8_t ts_get_turn_slew(const TSAgent *a) {
    return (uint8_t)((a->exhaust_slew_pack >> 4u) & 0x0Fu);
}

TS_HD static inline void ts_set_turn_slew(TSAgent *a, uint8_t v) {
    a->exhaust_slew_pack = (uint8_t)((a->exhaust_slew_pack & 0x0Fu) | ((v & 0x0Fu) << 4u));
}

/* Shared sound self-filter & utility-kind helpers (single source across C99 & CUDA) */
TS_HD static inline int ts_sound_is_self_filtered(uint8_t kind) {
    return (kind == 0u || kind == TS_SOUND_RELOAD_CLICK || kind == TS_SOUND_CQB_RUSTLE ||
            kind == TS_SOUND_MELEE || kind == TS_SOUND_WEAPON_DRAW); /* HE_WARN (11) & HE_BLAST (12) are NEVER self-filtered */
}

TS_HD static inline uint8_t ts_agent_util_kind(uint8_t role, uint32_t flags) {
    if (role == TS_ROLE_BREACHER) return TS_CANISTER_FLASH;
    if (role == TS_ROLE_SCOUT &&
        (flags & TS_RULE_HE_GRENADES) != 0u &&
        (flags & TS_RULE_LEGACY_LOADOUT) != 0u) return TS_CANISTER_HE;
    return TS_CANISTER_SMOKE;
}

TS_HD static inline float ts_util_kind_obs(uint8_t uk) {
    return (uk == TS_CANISTER_FLASH) ? 1.0f : ((uk == TS_CANISTER_HE) ? -1.0f : 0.0f);
}

/* Posture state. `crouched` holds the effective posture (TS_POSTURE_*), so every legacy
 * `a->crouched ?` test reads prone as a low posture too. `manual_crouch` packs the voluntary
 * request in bits 0..1 and the remaining prone shift ticks in bits 2..7. */
TS_HD static inline uint8_t ts_posture_request(const TSAgent *a) {
    uint8_t req = (uint8_t)(a->manual_crouch & 0x03u);
    return (req > TS_POSTURE_PRONE) ? (uint8_t)TS_POSTURE_PRONE : req;
}

TS_HD static inline uint8_t ts_posture_shift_ticks(const TSAgent *a) {
    return (uint8_t)(a->manual_crouch >> 2u);
}

/* 1 while prone, dropping prone or getting up: no sprint, vault or lean, capped turn rate. */
TS_HD static inline int ts_posture_locked(const TSAgent *a) {
    return a->crouched >= TS_POSTURE_PRONE || ts_posture_shift_ticks(a) != 0u ||
           ts_posture_request(a) == TS_POSTURE_PRONE;
}

/* #269: planting and defusing need an operator up on its knees or feet. While prone, dropping prone
 * or getting up it still counts as present on a site (it contests it) but does not channel, so it
 * cannot plant or defuse while hidden from far shooters behind sandbags. All rule sets. */
TS_HD static inline int ts_posture_can_channel(const TSAgent *a) {
    return !ts_posture_locked(a);
}

/* Posture the agent adopted on purpose: an automatic cover-brace crouch reads as standing. */
TS_HD static inline uint8_t ts_voluntary_posture(const TSAgent *a) {
    if (a->crouched >= TS_POSTURE_PRONE) return (uint8_t)TS_POSTURE_PRONE;
    if (a->crouched && ts_posture_request(a) != TS_POSTURE_STAND) return (uint8_t)TS_POSTURE_CROUCH;
    return (uint8_t)TS_POSTURE_STAND;
}

/* Walk-speed multiplier of the current posture (sprinting is impossible in the slowed states). */
TS_HD static inline float ts_posture_speed_mult(const TSAgent *a) {
    if (a->crouched >= TS_POSTURE_PRONE || ts_posture_shift_ticks(a) != 0u) return TS_PRONE_SPEED_MULT;
    return (ts_voluntary_posture(a) == TS_POSTURE_CROUCH) ? TS_CROUCH_SPEED_MULT : 1.0f;
}

/* RFC #188: posture walk multiplier with the 0.48x slicing-the-pie crouch under TS_RULE_DYNAMIC_MOVEMENT. */
TS_HD static inline float ts_posture_speed_mult_rule(const TSAgent *a, int dyn_move) {
    if (dyn_move && a->crouched < TS_POSTURE_PRONE && ts_posture_shift_ticks(a) == 0u &&
        ts_voluntary_posture(a) == TS_POSTURE_CROUCH) {
        return TS_DYN_CROUCH_SPEED_MULT;
    }
    return ts_posture_speed_mult(a);
}

/* RFC #188 M2 */
/* Maneuver parameters. Switches, not TS_STATIC_CONST tables, so they are safe from host and device code. */
TS_HD static inline uint8_t ts_dyn_evade_dur(uint8_t kind, float friction) {
    switch (kind) {
        case TS_EVADE_SHIELD_RUSH: return 11u;
        case TS_EVADE_VAULT:       return (uint8_t)TS_VAULT_TICKS;
        case TS_EVADE_PRONE_ROLL:  return 6u;
        case TS_EVADE_SLIDE:       return (friction < TS_DYN_ICE_FRICTION) ? 12u : 8u;
        case TS_EVADE_CROUCH_ROLL: return 7u;
        case TS_EVADE_DIVE:        return 7u;
        default:                   return 0u;
    }
}

/* Ticks a vault takes: the Low Roll-Over (TS_DYN_LOW_VAULT_BIT, set for the whole vault) is slower.
 * vault_ticks, the TS_ACT_EVADE evade_ticks and the per-substep interpolation all use it. */
TS_HD static inline uint8_t ts_vault_total_ticks(const TSAgent *a) {
    return ((a->dyn_flags & TS_DYN_LOW_VAULT_BIT) != 0u) ? (uint8_t)TS_LOW_VAULT_TICKS : (uint8_t)TS_VAULT_TICKS;
}

/* The posture request to release a temporary end posture to (see TS_DYN_PRE_POSTURE_MASK). */
TS_HD static inline uint8_t ts_dyn_pre_posture(const TSAgent *a) {
    return (uint8_t)((a->dyn_flags & TS_DYN_PRE_POSTURE_MASK) >> TS_DYN_PRE_POSTURE_SHIFT);
}

/* Drop a temporary end posture's bookkeeping (the posture itself stays as the request). */
TS_HD static inline void ts_dyn_clear_temp_posture(TSAgent *a) {
    a->dyn_flags = (uint8_t)(a->dyn_flags & (uint8_t)~(TS_DYN_TEMP_POSTURE_BIT | TS_DYN_PRE_POSTURE_MASK));
    a->temp_posture_ticks = 0u;
}

/* An explicit posture choice (ts_set_manual_posture). Mid-maneuver the end posture still overrides the
 * request, so the choice becomes the posture its release returns to; otherwise it ends any temporary posture. */
TS_HD static inline void ts_dyn_note_posture_choice(TSAgent *a, uint8_t req) {
    if (a->evade_ticks > 0u) {
        a->dyn_flags = (uint8_t)((a->dyn_flags & (uint8_t)~TS_DYN_PRE_POSTURE_MASK) |
                                 (uint8_t)(req << TS_DYN_PRE_POSTURE_SHIFT));
    } else {
        ts_dyn_clear_temp_posture(a);
    }
}

TS_HD static inline float ts_dyn_evade_dist(uint8_t kind) {
    switch (kind) {
        case TS_EVADE_SHIELD_RUSH: return 3.50f;
        case TS_EVADE_PRONE_ROLL:  return 1.50f;
        case TS_EVADE_SLIDE:       return 2.50f;
        case TS_EVADE_CROUCH_ROLL: return 2.30f;
        case TS_EVADE_DIVE:        return 2.45f;
        default:                   return 0.0f;
    }
}

TS_HD static inline uint8_t ts_dyn_evade_cd(uint8_t kind) {
    switch (kind) {
        case TS_EVADE_SHIELD_RUSH: return 32u;
        case TS_EVADE_VAULT:       return 10u;
        case TS_EVADE_PRONE_ROLL:  return 20u;
        case TS_EVADE_SLIDE:       return 24u;
        case TS_EVADE_CROUCH_ROLL: return 26u;
        case TS_EVADE_DIVE:        return 28u;
        default:                   return 0u;
    }
}

TS_HD static inline float ts_dyn_evade_sound_r(uint8_t kind, int low) {
    switch (kind) {
        case TS_EVADE_SHIELD_RUSH: return 14.0f;
        case TS_EVADE_VAULT:       return low ? 6.0f : 12.0f;
        case TS_EVADE_PRONE_ROLL:  return 6.0f;
        case TS_EVADE_SLIDE:       return 14.0f;
        default:                   return 10.0f;
    }
}

/* Bullet hit radius while a maneuver runs (the body collision radius never shrinks). */
TS_HD static inline float ts_dyn_evade_hit_r(const TSAgent *v) {
    switch (v->evade_kind) {
        case TS_EVADE_VAULT:
            return ((v->dyn_flags & TS_DYN_LOW_VAULT_BIT) != 0u) ? 0.46f : TS_AGENT_RADIUS;
        case TS_EVADE_SLIDE:
            return v->in_cover ? 0.36f : 0.46f;
        case TS_EVADE_PRONE_ROLL:
        case TS_EVADE_CROUCH_ROLL:
        case TS_EVADE_DIVE:
            return 0.38f;
        default:
            return TS_AGENT_RADIUS;
    }
}

/* World-frame 8-way move direction (1..8) nearest to a unit vector. */
TS_HD static inline uint8_t ts_dyn_world_md(float mdx, float mdy) {
    float ang = atan2f(-mdy, mdx); /* MOVE_DY is +y = south, so N (md 3) is -y */
    int oct = (int)floorf(ang / (0.25f * TS_PI) + 0.5f);
    oct = ((oct % 8) + 8) % 8;
    return (uint8_t)(oct + 1);
}

/* RFC #188 gun lock: the weapon-ready cooldown, or any TS_ACT_EVADE maneuver in progress. */
TS_HD static inline int ts_dyn_gun_locked(const TSAgent *a) {
    return a->gun_ready_cd > 0u || a->evade_ticks > 0u;
}

/* RFC #188: zero the ABI v3 dynamic-movement fields (reset, death). */
TS_HD static inline void ts_clear_dyn_state(TSAgent *a) {
    a->evade_kind = 0u;
    a->evade_ticks = 0u;
    a->evade_cd = 0u;
    a->gun_ready_cd = 0u;
    a->steady_focus_q8 = 0u;
    a->dyn_flags = 0u;
    a->temp_posture_ticks = 0u;
    a->prone_reveal_ticks = 0u;
    a->evade_dx = 0.0f;
    a->evade_dy = 0.0f;
}

/* RFC #188 sprint-to-fire (sprint_out_cd) by weapon: Shotgun 3, Carbine 3, DMR 4, Pistol 2, Knife 0. */
TS_HD static inline uint8_t ts_dyn_sprint_out_ticks(uint8_t weapon) {
    switch (weapon) {
        case 0u: return 3u;
        case 1u: return 3u;
        case 2u: return 4u;
        case 3u: return 2u;
        default: return 0u;
    }
}

/* Bullet hit radius of a target given the squared distance to the shot origin. */
TS_HD static inline float ts_posture_hit_radius(const TSAgent *v, float shooter_d2) {
    if (shooter_d2 <= TS_POSTURE_CLOSE_RANGE * TS_POSTURE_CLOSE_RANGE) return TS_AGENT_RADIUS;
    uint8_t vol = ts_voluntary_posture(v);
    if (vol == TS_POSTURE_PRONE) return TS_PRONE_HIT_R;
    return (vol == TS_POSTURE_CROUCH) ? TS_CROUCH_HIT_R : TS_AGENT_RADIUS;
}

/* Resolve the effective posture. `base_crouch` is the crouch condition that applies when the agent
 * is not prone (cover-brace or manual crouch). Crouching is instant; dropping prone and getting up
 * take TS_PRONE_DOWN_TICKS / TS_PRONE_UP_TICKS, counted once per step by the `advance` caller.
 * The agent reads as crouched while it drops and as prone until it is back up. */
TS_HD static inline void ts_update_posture(TSAgent *a, int base_crouch, int advance) {
    const uint8_t req = ts_posture_request(a);
    if (a->vault_ticks > 0u) {
        a->crouched = (uint8_t)TS_POSTURE_STAND;
        a->manual_crouch = req;
        return;
    }
    uint8_t ticks = ts_posture_shift_ticks(a);
    const int was_prone = (a->crouched >= TS_POSTURE_PRONE);
    const int want_prone = (req == TS_POSTURE_PRONE);
    const uint8_t upright = base_crouch ? (uint8_t)TS_POSTURE_CROUCH : (uint8_t)TS_POSTURE_STAND;
    uint8_t eff;
    if (want_prone == was_prone) {
        ticks = 0u;
        eff = was_prone ? (uint8_t)TS_POSTURE_PRONE : upright;
    } else {
        int done = 0;
        if (advance) {
            if (ticks == 0u) ticks = want_prone ? (uint8_t)TS_PRONE_DOWN_TICKS : (uint8_t)TS_PRONE_UP_TICKS;
            ticks--;
            done = (ticks == 0u);
        }
        if (want_prone) {
            eff = done ? (uint8_t)TS_POSTURE_PRONE : (uint8_t)TS_POSTURE_CROUCH;
        } else {
            eff = done ? upright : (uint8_t)TS_POSTURE_PRONE;
        }
    }
    a->crouched = eff;
    a->manual_crouch = (uint8_t)(req | (uint8_t)(ticks << 2u));
}

/* Shared voluntary posture request applier used by both in-step TSAction.aux[1:0] (Slice P0)
 * and ts_set_manual_posture. Calls ts_update_posture(..., advance=0) so prone shift ticks still
 * decrement exactly once per step in step_env. */
TS_HD static inline void ts_apply_posture_req(TSEnv *env, TSAgent *a, uint8_t req) {
    if (req > TS_POSTURE_PRONE) req = (uint8_t)TS_POSTURE_PRONE;
    /* Repeating the current request does not re-trigger the crouch side effects below (shield drop and
     * its raise delay), so a caller may send it every tick. It still makes a post-evade temporary posture
     * the agent's choice: picking the posture it already holds (prone after a dive) must not be released. */
    if (req == ts_posture_request(a)) {
        ts_dyn_note_posture_choice(a, req);
        return;
    }
    /* Changing posture loses all focus on a DMR. */
    if ((env->spec.rule_flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u &&
        a->weapon == TS_WEAPON_DMR) {
        a->steady_focus_q8 = 0u;
    }
    a->manual_crouch = (uint8_t)((a->manual_crouch & 0xFCu) | req);
    /* RFC #188: an explicit posture choice is never auto-released like the post-evade one */
    ts_dyn_note_posture_choice(a, req);
    /* Crouch applies at once; a prone request starts its shift on the step's posture advance pass */
    ts_update_posture(a, req != TS_POSTURE_STAND || a->in_cover, 0);
    if (a->crouched) {
        a->shield_up = 0u;
        if ((env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) &&
            a->role == TS_ROLE_BREACHER && ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
            ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
        }
    }
}

TS_HD static inline uint8_t ts_agent_auto_posture_flags(const TSAgent *a) {
    if (!a->alive) return 0u;
    return (uint8_t)((a->in_cover ? TS_AUTO_POSTURE_FLAG_IN_COVER : 0u) |
                     (((a->dyn_flags & TS_DYN_TEMP_POSTURE_BIT) != 0u) ? TS_AUTO_POSTURE_FLAG_TEMP_POSTURE : 0u) |
                     ((a->evade_ticks > 0u) ? TS_AUTO_POSTURE_FLAG_EVADE : 0u));
}

TS_HD static inline int ally_crouch_shootover(const TSAgent *shooter, const TSAgent *ally) {
    if (!ally->crouched) return 0;
    float dx = ally->x - shooter->x;
    float dy = ally->y - shooter->y;
    return (dx * dx + dy * dy) <= (TS_ALLY_SHOOTOVER_DIST * TS_ALLY_SHOOTOVER_DIST);
}

/* Move direction unit vectors: 0=idle, 1=E, 2=NE, 3=N, 4=NW, 5=W, 6=SW, 7=S, 8=SE */
TS_STATIC_CONST float MOVE_DX[TS_NUM_MOVE_DIRS] = {
    0.0f, 1.0f, 0.70710678f, 0.0f, -0.70710678f, -1.0f, -0.70710678f, 0.0f, 0.70710678f
};
TS_STATIC_CONST float MOVE_DY[TS_NUM_MOVE_DIRS] = {
    0.0f, 0.0f, -0.70710678f, -1.0f, -0.70710678f, 0.0f, 0.70710678f, 1.0f, 0.70710678f
};

/* Egocentric heading-frame unit vectors for move_dir 1..8 (indices 0..7):
 * 0 deg (fwd), +45 deg, +90 deg (right), +135 deg, 180 deg (back), -135 deg, -90 deg (left), -45 deg.
 * Matches nav_obs[0..7] 1:1. */
TS_STATIC_CONST float EGO_DIR_COS[8] = {
    1.0f, 0.70710678f, 0.0f, -0.70710678f,
    -1.0f, -0.70710678f, 0.0f, 0.70710678f
};
TS_STATIC_CONST float EGO_DIR_SIN[8] = {
    0.0f, 0.70710678f, 1.0f, 0.70710678f,
    0.0f, -0.70710678f, -1.0f, -0.70710678f
};

/* Team Communication RFC v7 K6: 8 ring directions for positive sight-clear checks */
TS_STATIC_CONST float TS_SITE_RING_COS[8] = {
    1.0f, 0.70710678f, 0.0f, -0.70710678f,
    -1.0f, -0.70710678f, 0.0f, 0.70710678f
};
TS_STATIC_CONST float TS_SITE_RING_SIN[8] = {
    0.0f, 0.70710678f, 1.0f, 0.70710678f,
    0.0f, -0.70710678f, -1.0f, -0.70710678f
};

/* Aim rotation deltas in radians:
 *   0..6:  {-45, -15, -5, 0, +5, +15, +45} deg (legacy 7-bin; index 3 == 0 deg invariant)
 *   7..10: {-2.0, -0.5, +0.5, +2.0} deg (appended under TS_RULE_FINE_AIM) */
TS_STATIC_CONST float AIM_DELTAS_RAD[TS_NUM_AIM_DELTAS_FINE] = {
    -45.0f * TS_DEG2RAD,
    -15.0f * TS_DEG2RAD,
     -5.0f * TS_DEG2RAD,
      0.0f,
      5.0f * TS_DEG2RAD,
     15.0f * TS_DEG2RAD,
     45.0f * TS_DEG2RAD,
     -2.0f * TS_DEG2RAD,
     -0.5f * TS_DEG2RAD,
      0.5f * TS_DEG2RAD,
      2.0f * TS_DEG2RAD
};

/* Sanitize raw aim_idx against active rule_flags.
 * Checks TS_RULE_HUMAN_CONT_AIM quantized range [64..244] BEFORE clamping against
 * discrete table size so continuous human codes survive when FINE_AIM is off. */
TS_HD_BOTH static inline uint8_t ts_sanitize_aim_idx(uint8_t raw_aim, uint32_t flags) {
    if ((flags & TS_RULE_HUMAN_CONT_AIM) != 0u &&
        raw_aim >= TS_AIM_QUANT_BASE &&
        raw_aim <= TS_AIM_QUANT_MAX) {
        return raw_aim;
    }
    const uint8_t max_aim = ((flags & TS_RULE_FINE_AIM) != 0u)
        ? (uint8_t)TS_NUM_AIM_DELTAS_FINE
        : (uint8_t)TS_NUM_AIM_DELTAS;
    return (raw_aim < max_aim) ? raw_aim : (uint8_t)TS_AIM_IDX_ZERO;
}

/* Decode aim_idx to radians (TS_HD only: reads __constant__ AIM_DELTAS_RAD on CUDA).
 * Re-sanitizes at dequeue so tampered or flag-toggled delay_q snapshots never OOB-read. */
TS_HD static inline float ts_decode_aim_delta_rad(uint8_t aim_idx, uint32_t flags) {
    const uint8_t idx = ts_sanitize_aim_idx(aim_idx, flags);
    if ((flags & TS_RULE_HUMAN_CONT_AIM) != 0u &&
        idx >= TS_AIM_QUANT_BASE &&
        idx <= TS_AIM_QUANT_MAX) {
        return ((float)((int)idx - (int)TS_AIM_QUANT_ZERO) * 0.5f) * TS_DEG2RAD;
    }
    return AIM_DELTAS_RAD[idx];
}

/* Per-bit stance sanitization: 0..4 always, 5..6 iff TS_RULE_AMMO_CQB,
 * 7 (EVADE) iff TS_RULE_DYNAMIC_MOVEMENT, 8 (HE) iff TS_RULE_HE_GRENADES && !TS_RULE_LEGACY_LOADOUT. */
TS_HD_BOTH static inline uint8_t ts_sanitize_stance_act(uint8_t raw_act, uint32_t flags) {
    if (raw_act < (uint8_t)TS_NUM_STANCE_ACTS) return raw_act;
    if (raw_act < (uint8_t)TS_NUM_STANCE_ACTS_CQB) return ((flags & TS_RULE_AMMO_CQB) != 0u) ? raw_act : 0u;
    if (raw_act == TS_ACT_EVADE) return ((flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u) ? raw_act : 0u;
    if (raw_act == TS_ACT_HE) {
        return ((flags & TS_RULE_HE_GRENADES) != 0u &&
                (flags & TS_RULE_LEGACY_LOADOUT) == 0u) ? raw_act : 0u;
    }
    return 0u;
}

/* Role parameters: Breacher (0), Smoker (1), Scout (2) */
TS_STATIC_CONST float ROLE_BASE_HP[3]     = { 120.0f, 100.0f,  90.0f };
TS_STATIC_CONST float ROLE_BASE_ARMOR[3]  = {  60.0f,  40.0f,  25.0f };
TS_STATIC_CONST float ROLE_SPEED_MULT[3]  = {   1.0f,   1.0f,  1.15f };
TS_STATIC_CONST float ROLE_FOV_BONUS[3]   = {   0.0f,   0.0f,  20.0f };
TS_STATIC_CONST uint8_t ROLE_SMOKES[3]    = {     2u,     2u,     1u }; /* Breacher: 2 flashes; Smoker/Scout: smokes */

/* Distinct role firearm specs indexed by weapon 0..2 */
typedef struct {
    uint8_t pellets;
    uint8_t fire_cd;
    uint8_t mag_size;
    uint8_t reload_ticks;
    float dmg_close;
    float dmg_far;
    float falloff_start;
    float falloff_end;
    float max_range;
    float base_rad;
    float move_rad;
    float recoil_step_rad;
    float recoil_decay;
} TSWeaponSpec;

TS_STATIC_CONST TSWeaponSpec WEAPONS[5] = {
    /* 0 = Shotgun (Breacher): 5 pellets x 13 -> 0.65 dmg (drag 0..100m, k=0.015/m), max 400m (map-wide), cd 10, mag 8, reload 36 */
    {
        5u, 10u, 8u, 36u,
        13.0f, 0.65f, 0.0f, 100.0f, 400.0f,
        0.8f * TS_DEG2RAD, 6.0f * TS_DEG2RAD, 2.8f * TS_DEG2RAD, 0.78f
    },
    /* 1 = Carbine (Smoker/Support): 1 round x 22 -> 14.3 dmg (drag 0..180m, k=0.0012/m), max 400m (map-wide), cd 3, mag 24, reload 40 */
    {
        1u, 3u, 24u, 40u,
        22.0f, 14.3f, 0.0f, 180.0f, 400.0f,
        0.75f * TS_DEG2RAD, 12.0f * TS_DEG2RAD, 1.8f * TS_DEG2RAD, 0.78f
    },
    /* 2 = DMR (Scout/Marksman): 1 round x 46 -> 37.7 dmg (drag 0..180m, k=0.00055/m), max 400m (map-wide), cd 9, mag 8, reload 34 */
    {
        1u, 9u, 8u, 34u,
        46.0f, 37.7f, 0.0f, 180.0f, 400.0f,
        0.35f * TS_DEG2RAD, 20.0f * TS_DEG2RAD, 6.0f * TS_DEG2RAD, 0.82f
    },
    /* 3 = Pistol (Sidearm): 1 round x 17 -> 6.2 dmg (drag 0..180m, k=0.0028/m), max 400m (map-wide), cd 5, mag 12, reload 24 */
    {
        1u, 5u, 12u, 24u,
        17.0f, 6.2f, 0.0f, 180.0f, 400.0f,
        1.25f * TS_DEG2RAD, 9.0f * TS_DEG2RAD, 2.8f * TS_DEG2RAD, 0.78f
    },
    /* 4 = Knife (Quick-Knife CQB): 0 pellets, cd 9, mag 1, reload 0, 45 dmg, 2.15m reach */
    {
        0u, 9u, 1u, 0u,
        45.0f, 45.0f, 0.0f, 2.15f, 2.15f,
        0.0f, 0.0f, 0.0f, 0.78f
    }
};

/* Weapon-weighted auxiliary C2b tables indexed by weapon 0..4 */
TS_STATIC_CONST float   WEAPON_SUPPRESS[5]     = { 0.22f, 0.11f, 0.28f, 0.07f, 0.00f };
TS_STATIC_CONST uint8_t WEAPON_DRAW_TICKS[5]   = { 8u, 8u, 8u, 5u, 4u };
TS_STATIC_CONST float   WEAPON_SPEED_MULT[5]   = { 1.00f, 1.00f, 1.00f, 1.05f, 1.10f };
TS_STATIC_CONST float   WEAPON_SOUND_RADIUS[5] = { 42.0f, 42.0f, 46.0f, 28.0f, 5.0f };
TS_STATIC_CONST uint8_t WEAPON_INIT_RESERVE[5] = { 16u, 24u, 12u, 12u, 0u };

/* Physical-scale ballistics tables (Era 6, 1 tile = 1.0 m; zero ABI struct change).
 * Aerodynamic drag: v(d)/v0 = exp(-k*d), E(d)/E0 = exp(-2*k*d).
 * Mechanical dispersion (WEAPON_MECH_RAD) is sampled as a uniform 2D disk per projectile,
 * separated from operator sway/bloom (WEAPONS[i].base_rad).
 * Over-penetration unifies drag, shield, helmet, cover, armor & tissue loss under one ke fraction. */
#define TS_SILHOUETTE_H_STAND    1.70f
#define TS_SILHOUETTE_H_CROUCH   1.10f
#define TS_SILHOUETTE_H_PRONE    0.45f
#define TS_COVER_MIN_SILHOUETTE  0.25f
#define TS_KE_EXIT_THRESH        0.25f

TS_STATIC_CONST float WEAPON_DRAG_K[5]         = { 0.015f, 0.0012f, 0.00055f, 0.0028f, 0.0f };
TS_STATIC_CONST float WEAPON_MECH_RAD[5]       = {
    5.0f * TS_DEG2RAD,   /* 12-ga 00 buck: 2D disk cone (scaled to 1.30m width, ~1.9 deg on 0.50m torso) */
    0.05f * TS_DEG2RAD,  /* 5.56 mm carbine: ~3 MOA */
    0.03f * TS_DEG2RAD,  /* 7.62 mm DMR: ~1.8 MOA */
    0.12f * TS_DEG2RAD,  /* 9 mm service pistol: ~7 MOA */
    0.0f
};
TS_STATIC_CONST float WEAPON_ARMOR_PASS[5]     = { 0.55f, 0.70f, 0.75f, 0.50f, 1.00f };
TS_STATIC_CONST float WEAPON_TISSUE_KE_COST[5] = { 0.85f, 0.65f, 0.42f, 0.85f, 1.00f };

TS_HD static inline float weapon_ke_drag(uint8_t weapon, float dist) {
    if (dist <= 0.0f || weapon >= TS_NUM_WEAPONS) return 1.0f;
    float k = WEAPON_DRAG_K[weapon];
    return (k > 0.0f) ? ts_expf(-2.0f * k * dist) : 1.0f;
}

TS_HD static inline float ts_posture_silhouette_h(const TSAgent *v) {
    if (v->crouched >= TS_POSTURE_PRONE) return TS_SILHOUETTE_H_PRONE;
    return v->crouched ? TS_SILHOUETTE_H_CROUCH : TS_SILHOUETTE_H_STAND;
}

/* Vertical LOS / bore height constants kept in tactiswarm_core.c so
 * tests/test_mechanics_docs.py parses all authoritative engine #defines in-file. */
#define TS_LOW_COVER_HEIGHT_M     0.90f /* matches the 0.9 m barrier drawn by viewer/diorama/env_bake.js LOW_H */
#define TS_SIGHT_Z_STAND          1.60f
#define TS_SIGHT_Z_CROUCH         1.15f
#define TS_SIGHT_Z_PRONE          0.35f
#define TS_BORE_Z_OFFSET          0.08f /* muzzle sits 8 cm below the eye/optic */
#define TS_BORE_Z_STAND           1.52f /* TS_SIGHT_Z_STAND  - TS_BORE_Z_OFFSET */
#define TS_BORE_Z_CROUCH          1.07f /* TS_SIGHT_Z_CROUCH - TS_BORE_Z_OFFSET */
#define TS_BORE_Z_PRONE           0.27f /* TS_SIGHT_Z_PRONE  - TS_BORE_Z_OFFSET */
#define TS_SIGHT_Z_OVERHEAD       9.0f  /* height-free legacy callers: never below the cover */
#define TS_FLASH_BURST_Z          1.00f /* flashbang pops about a metre off the floor */
#define TS_PRONE_MUZZLE_FLASH_Z   1.05f /* #269 Item 3: rising muzzle-flash / dust plume above 0.90 m LOW_COVER */
#define TS_SIGHT_Z_EPS            1e-3f

/* Record incoming hit direction (honest unit vector toward attacker/impact origin; never distance). */
TS_HD static inline void ts_record_hit_dir(TSAgent *v, float src_x, float src_y) {
    float dx = src_x - v->x;
    float dy = src_y - v->y;
    if (dx * dx + dy * dy <= 1e-8f) return;
    float ang = (float)atan2((double)dy, (double)dx);
    if (ang < 0.0f) ang += 2.0f * TS_PI;
    int q = (int)floorf(ang * (256.0f / (2.0f * TS_PI)) + 0.5f);
    v->last_hit_angle_q8 = (uint8_t)(q & 255);
    v->last_hit_ttl = (uint8_t)TS_HIT_DIR_TTL;
}

TS_HD static inline void ts_mark_death_alert(TSAgent *v) {
    v->last_hit_ttl = 0u;
    v->death_alert_ttl = (uint8_t)TS_DEATH_ALERT_TTL;
}

TS_STATIC_ASSERT(TS_MAX_AGENTS <= 254, "last_blinder_plus1 must fit in uint8_t");

TS_HD_BOTH static inline uint8_t ts_get_hit_confirm(const TSAgent *a) {
    return (uint8_t)(a->_pad_comms1[0] & (TS_HITCONF_HIT_BIT | TS_HITCONF_CRIT_BIT));
}

TS_HD_BOTH static inline void ts_set_hit_confirm(TSAgent *a, uint8_t bits) {
    a->_pad_comms1[0] = (uint8_t)(bits & (TS_HITCONF_HIT_BIT | TS_HITCONF_CRIT_BIT));
}

TS_HD_BOTH static inline int ts_get_last_blinder(const TSAgent *a) {
    uint8_t p1 = a->_pad_comms1[1];
    return (p1 == 0u) ? -1 : ((int)p1 - 1);
}

TS_HD_BOTH static inline void ts_set_last_blinder(TSAgent *a, int agent_idx) {
    a->_pad_comms1[1] = (agent_idx >= 0 && agent_idx < TS_MAX_AGENTS)
        ? (uint8_t)(agent_idx + 1) : 0u;
}

TS_HD static inline void ts_award_flash_assist(
    const TSEnv *env, float *env_rew, int killer_idx, const TSAgent *victim
) {
    if (victim->blind_ticks == 0u) return;
    int blinder = ts_get_last_blinder(victim);
    if (blinder < 0 || blinder >= (int)env->n_agents || blinder == killer_idx) return;
    const TSAgent *b = &env->agents[blinder];
    if (!b->alive || b->team == victim->team) return;
    env_rew[blinder * TS_NUM_REW_COMPS + TS_REW_UTILITY] += TS_FLASH_UTIL_ASSIST_KILL_REW;
}

#include "core_rng_mutators.inc"
#include "core_los_acoustics.inc"
#include "core_events.inc"
#include "core_grenades.inc"
#include "core_ballistics.inc"
#include "core_reset.inc"

/* Kept directly in tactiswarm_core.c (alongside add_team_reward) so the
 * win_reason = 2u engine/display comment check in tests/test_display_modes.py
 * resolves in-file without altering behavior or splitting step_env mid-body. */
TS_HD static void add_team_reward(
    float *env_rew,
    const TSEnv *env,
    uint8_t team,
    int comp,
    float val
) {
    if (val == 0.0f) return;
    for (int i = 0; i < (int)env->n_agents; ++i) {
        if (env->agents[i].team == team) {
            env_rew[i * TS_NUM_REW_COMPS + comp] += val;
        }
    }
}

TS_HD static void add_team_reward_alive(
    float *env_rew,
    const TSEnv *env,
    uint8_t team,
    int comp,
    float val
) {
    if (val == 0.0f) return;
    for (int i = 0; i < (int)env->n_agents; ++i) {
        if (env->agents[i].alive && env->agents[i].team == team) {
            env_rew[i * TS_NUM_REW_COMPS + comp] += val;
        }
    }
}

TS_HD static inline void ts_resolve_round_end(
    TSEnv *env, float *env_rew, int blue_alive, int red_alive, uint32_t flags
) {
    /* Team elimination check */
    if (!env->done) {
        if (blue_alive == 0 && red_alive == 0) {
            env->done = 1u;
            if (env->armed_site != 0u) {
                env->stats.detonated = 1u;
                env->stats.winner = 0;
                env->stats.win_reason = 3u;
                add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, 1.0f);
                add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, -1.0f);
            } else {
                env->stats.winner = -1;
                env->stats.win_reason = 1u;
            }
        } else if (red_alive == 0) {
            env->done = 1u;
            env->stats.winner = 0;
            env->stats.win_reason = 1u; /* engine-blue attackers (displayed Red) eliminated engine-red defenders (displayed Blue) */
            add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, 1.0f);
            add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, -1.0f);
        } else if (blue_alive == 0 && env->armed_site == 0u) {
            env->done = 1u;
            env->stats.winner = 1;
            env->stats.win_reason = 2u; /* engine-red defenders (displayed Blue) eliminated engine-blue attackers (displayed Red) */
            add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, 1.0f);
            add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, -1.0f);
        }
    }

    /* Timeout check: round timer never expires while a site is armed (fuse_remaining owns clock) */
    if (!env->done && env->armed_site == 0u && env->tick >= env->spec.max_ticks) {
        env->done = 1u;
        env->stats.win_reason = 5u;
        if (flags & TS_RULE_DOUBLE_LOSS_TIME) {
            env->stats.winner = 2; /* DoubleLoss */
            add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, -0.5f);
            add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, -0.5f);
        } else {
            env->stats.winner = 1; /* defender win: engine team 1 "red", displayed BLUE (Counter-Terrorists) */
            add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, 1.0f);
            add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, -1.0f);
        }
    }
}

#include "core_step.inc"
#include "core_obs.inc"
#include "core_batch_api.inc"
#include "core_nav.inc"
#include "core_sensors.inc"
#include "core_slam.inc"
