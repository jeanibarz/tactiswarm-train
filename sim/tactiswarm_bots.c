/*
 * Native kernels for the scripted bots in src/bots.py.
 *
 * Each function replaces a run of small NumPy calls in one bot helper with one call over the whole batch of
 * agents, to cut the per-call Python/NumPy dispatch cost that dominates the bots (issue #202).
 *
 * Contract: bit-exact with the NumPy reference path in src/bots.py (kept in-tree and selected with
 * TACTISWARM_BOT_NATIVE=0). To keep it exact:
 *   - every float operation is float32, in the same order as the NumPy expression it mirrors;
 *   - the library is built with -ffp-contract=off -fno-fast-math (no FMA contraction, no reassociation);
 *   - only operations that are correctly rounded in both NumPy and C are used here (+ - * /, sqrtf, compares,
 *     min/max, argmin). Transcendentals (NumPy's SIMD sinf/cosf differ from glibc) and BLAS matmuls stay in
 *     NumPy, and their results are passed in.
 *
 * Thread-safety: the functions are pure. They read only their inputs, write only their outputs, keep no
 * global state and are re-entrant. The caller owns every buffer; nothing is retained after return.
 * Array layout: an agent row (n, t) of a [N, T, K, F] token tensor starts at base + n*sn + t*st elements;
 * the (K, F) block of a row must be contiguous.
 */

#include "tactiswarm_core.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define TS_TOK_DIM_MIN 16
#define TOK_ALLY TS_TOK_ALLY
#define TOK_ENEMY_VIS TS_TOK_ENEMY_VIS
#define TOK_SOUND TS_TOK_SOUND
#define TOK_PING TS_TOK_PING
#define TOK_DX 6
#define TOK_DY 7
#define TOK_DIST 10
#define TOK_ATTR_11 11
#define TOK_ATTR_14 14
#define TOK_ATTR_15 15

/* Queries answered by ts_bot_tok_index, one slot each (mirrors the _TokenIndex methods). */
#define TS_BOTQ_TYPE_MAX 5      /* 0..5: nearest(tok_type) */
#define TS_BOTQ_THREAT_SOUND 6  /* nearest_threat_sound() */
#define TS_BOTQ_HE_WARNING 7    /* nearest_he_warning() */
#define TS_BOTQ_SUPP_ENEMY 8    /* nearest_suppressed_enemy(min_supp = p[0]) */
#define TS_BOTQ_WOUNDED_ALLY 9  /* nearest_wounded_ally(min_hp = p[1], max_hp = p[2], max_dist / 32 = p[3]) */
#define TS_BOTQ_COUNT 10
#define TS_BOTQ_OUT_CH 6        /* dx_m, dy_m, dist_m, attr15, attr14, attr11 */
#define TS_BOTQ_MAX_TOK 64      /* largest token count K a row may have */
#define TS_BOTQ_N_DIMS 8        /* entries of ts_bot_tok_index's dims argument */
#define TS_BOTQ_N_PARAMS 4      /* entries of ts_bot_tok_index's p argument */
/* ts_bot_tok_index_layout reports the constants above; src/bots_native.py (_LAYOUT) checks them at load. */
#define TS_BOTQ_LAYOUT_LEN 10

_Static_assert(TS_TOKEN_DIM >= TS_TOK_DIM_MIN, "TS_TOKEN_DIM must satisfy TS_TOK_DIM_MIN");
_Static_assert(TS_MAX_TOKENS <= TS_BOTQ_MAX_TOK, "TS_MAX_TOKENS must fit TS_BOTQ_MAX_TOK");
_Static_assert(TS_BOTQ_TYPE_MAX == TS_TOK_PING, "TS_BOTQ_TYPE_MAX must match TS_TOK_PING");
_Static_assert(TS_BOTQ_THREAT_SOUND == TS_BOTQ_TYPE_MAX + 1, "TS_BOTQ_THREAT_SOUND must follow token types");

static const float F_POS_SCALE = 32.0f;
static const float F_INF_D2 = 1e12f;
static const float F_FOUND_D2 = 1e11f;
static const float F_NOT_FOUND_DIST = 1e6f;

typedef struct {
    float best_v;
    int best_k;
    int nan_seen;
    int any_valid;
} ts_argmin_t;

/* Argmin with NumPy semantics over the candidates offered in increasing k: first minimum wins, and a NaN wins
 * at its first occurrence. Non-candidates are NumPy's 1e12 fill, which a candidate only beats when smaller. */
static inline void ts_argmin_offer(ts_argmin_t *a, float v, int k) {
    a->any_valid = 1;
    if (a->nan_seen) return;
    if (isnan(v)) {
        a->nan_seen = 1;
        a->best_v = v;
        a->best_k = k;
        return;
    }
    if (v < a->best_v) {
        a->best_v = v;
        a->best_k = k;
    }
}

/* Is the sound token at (dx, dy) within sqrt(r2) of an active ally token of this row? */
static int ts_sound_near_ally(const float *row, const uint8_t *m, int max_tok, int64_t tok_dim, float dx, float dy,
                              float r2) {
    for (int a = 0; a < max_tok; ++a) {
        if (m[a] == 0) continue;
        const float *ta = row + (int64_t)a * tok_dim;
        if (!(ta[TOK_ALLY] > 0.5f)) continue;
        const float adx = ta[TOK_DX] * F_POS_SCALE - dx;
        const float ady = ta[TOK_DY] * F_POS_SCALE - dy;
        if (adx * adx + ady * ady <= r2) return 1;
    }
    return 0;
}

/*
 * All nearest-token queries of _TokenIndex over every agent row of a [N, T, K, F] (F >= 16) token block, in one pass.
 *
 * Inputs: dims = {n, t, sn, st, mn, mt, k, tok_dim} as int64 (element strides of tok's N and T axes, byte strides of
 * mask's, token count k, and per-token width tok_dim >= 16);
 * p = {min_supp, min_hp, max_hp, max_dist_norm} as float32.
 * Outputs, with R = n*t and Q = TS_BOTQ_COUNT:
 *   n_valid[q]                rows that had at least one candidate for query q (0: the caller returns its
 *                             shared empty result, as the NumPy path does);
 *   found[q*R + r]            0/1;
 *   out[(q*6 + c)*R + r]      c = dx_m, dy_m, dist_m, attr15, attr14, attr11, with the NumPy not-found fill
 *                             (0, 0, 1e6, 0, 0, 0).
 * Returns 0, or -1 on a bad argument (outputs untouched).
 */
int ts_bot_tok_index(const float *tok, const uint8_t *mask, const int64_t *dims, const float *p, int32_t *n_valid,
                     uint8_t *found, float *out) {
    if (!tok || !mask || !dims || !p || !n_valid || !found || !out) return -1;
    if (dims[0] < 0 || dims[1] < 0 || dims[0] > INT32_MAX || dims[1] > INT32_MAX) return -1;
    if (dims[6] < 0 || dims[6] > TS_BOTQ_MAX_TOK) return -1;
    if (dims[7] < TS_TOK_DIM_MIN || dims[7] > INT32_MAX) return -1;
    const int n = (int)dims[0], t = (int)dims[1], max_tok = (int)dims[6];
    const int64_t sn = dims[2], st = dims[3], mn = dims[4], mt = dims[5], tok_dim = dims[7];
    const int64_t rows = (int64_t)n * (int64_t)t;
    const float min_supp = p[0], min_hp = p[1], max_hp = p[2], max_dist_norm = p[3];
    for (int q = 0; q < TS_BOTQ_COUNT; ++q) n_valid[q] = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < t; ++j) {
            const int64_t r = (int64_t)i * t + j;
            const float *row = tok + (int64_t)i * sn + (int64_t)j * st;
            const uint8_t *m = mask + (int64_t)i * mn + (int64_t)j * mt;
            ts_argmin_t am[TS_BOTQ_COUNT];
            for (int q = 0; q < TS_BOTQ_COUNT; ++q) {
                am[q].best_v = F_INF_D2;
                am[q].best_k = -1;
                am[q].nan_seen = 0;
                am[q].any_valid = 0;
            }
            for (int k = 0; k < max_tok; ++k) {
                if (m[k] == 0) continue;
                const float *tk = row + (int64_t)k * tok_dim;
                const float dx = tk[TOK_DX] * F_POS_SCALE;
                const float dy = tk[TOK_DY] * F_POS_SCALE;
                const float d2 = dx * dx + dy * dy;
                for (int q = 0; q <= TS_BOTQ_TYPE_MAX; ++q) {
                    if (tk[q] > 0.5f) {
                        /* RFC Team Communication §6.6: TOK_PING shares slot 5 with received callouts
                         * (f11 == 0.5); only genuine tactical pings (f11 == 1.0) match the PING query. */
                        if (q == TOK_PING && tk[TOK_ATTR_11] <= 0.75f) continue;
                        ts_argmin_offer(&am[q], d2, k);
                    }
                }
                const float a14 = tk[TOK_ATTR_14];
                if (tk[TOK_SOUND] > 0.5f) {
                    if (a14 < 5.25f) {
                        /* Threat sound: drop own self-proximity sounds (< 2.5 m footsteps with attr14 < 0.25,
                         * < 2.0 m otherwise) and sounds colocated with an active ally token (<= 5.0 m footsteps,
                         * <= 2.5 m otherwise). */
                        const int step = a14 < 0.25f;
                        if ((step ? (d2 >= 6.25f) : (d2 >= 4.0f)) &&
                            !ts_sound_near_ally(row, m, max_tok, tok_dim, dx, dy, step ? 25.0f : 6.25f))
                            ts_argmin_offer(&am[TS_BOTQ_THREAT_SOUND], d2, k);
                    } else if (a14 <= 5.75f) {
                        ts_argmin_offer(&am[TS_BOTQ_HE_WARNING], d2, k);
                    }
                }
                if (tk[TOK_ENEMY_VIS] > 0.5f && tk[TOK_ATTR_15] > min_supp)
                    ts_argmin_offer(&am[TS_BOTQ_SUPP_ENEMY], d2, k);
                if (tk[TOK_ALLY] > 0.5f && tk[TOK_ATTR_11] > min_hp && tk[TOK_ATTR_11] < max_hp &&
                    tk[TOK_DIST] <= max_dist_norm)
                    ts_argmin_offer(&am[TS_BOTQ_WOUNDED_ALLY], d2, k);
            }
            for (int q = 0; q < TS_BOTQ_COUNT; ++q) {
                float *o = out + (int64_t)q * TS_BOTQ_OUT_CH * rows + r;
                const ts_argmin_t *a = &am[q];
                n_valid[q] += a->any_valid;
                const int f = (a->best_k >= 0) && (a->best_v < F_FOUND_D2);
                found[(int64_t)q * rows + r] = (uint8_t)f;
                if (f) {
                    const float *tk = row + (int64_t)a->best_k * tok_dim;
                    o[0] = tk[TOK_DX] * F_POS_SCALE;
                    o[rows] = tk[TOK_DY] * F_POS_SCALE;
                    o[2 * rows] = sqrtf(a->best_v);
                    o[3 * rows] = tk[TOK_ATTR_15];
                    o[4 * rows] = tk[TOK_ATTR_14];
                    o[5 * rows] = tk[TOK_ATTR_11];
                } else {
                    o[0] = 0.0f;
                    o[rows] = 0.0f;
                    o[2 * rows] = F_NOT_FOUND_DIST;
                    o[3 * rows] = 0.0f;
                    o[4 * rows] = 0.0f;
                    o[5 * rows] = 0.0f;
                }
            }
        }
    }
    return 0;
}

/*
 * The calling convention of ts_bot_tok_index, for src/bots_native.py to check at load time instead of trusting
 * its own copy of these constants: query slots, slot count, output channels, token cap, and the sizes of the
 * dims and p arguments. Writes min(cap, TS_BOTQ_LAYOUT_LEN) entries and returns TS_BOTQ_LAYOUT_LEN.
 */
int ts_bot_tok_index_layout(int32_t *out, int cap) {
    const int32_t layout[TS_BOTQ_LAYOUT_LEN] = {
        TS_BOTQ_TYPE_MAX, TS_BOTQ_THREAT_SOUND, TS_BOTQ_HE_WARNING, TS_BOTQ_SUPP_ENEMY, TS_BOTQ_WOUNDED_ALLY,
        TS_BOTQ_COUNT,    TS_BOTQ_OUT_CH,       TS_BOTQ_MAX_TOK,    TS_BOTQ_N_DIMS,      TS_BOTQ_N_PARAMS,
    };
    for (int i = 0; out && i < cap && i < TS_BOTQ_LAYOUT_LEN; ++i) out[i] = layout[i];
    return TS_BOTQ_LAYOUT_LEN;
}
