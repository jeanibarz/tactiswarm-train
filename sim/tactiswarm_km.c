/* Pure C99 CPU inference kernels for KM-1/KM-2 (src/km_native.py).
 * Matches KnownMapBlueprintEncoder.read_actor, MatchBriefMLP.forward,
 * build_team_dynamic_overlay_grid, and TeamMapPlanner.{plan_team,read_actor}
 * to float32 parity (~1e-8..3e-6) with zero TSEnv ABI changes.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define TS_KM_BP_C       16
#define TS_KM_BP_G       16
#define TS_KM_BP_HW      (TS_KM_BP_G * TS_KM_BP_G)
#define TS_KM_DYN_C      5
#define TS_KM_STENCIL_N  25
#define TS_KM_READ_PTS   27
#define TS_KM_READ_IN    ((TS_KM_READ_PTS + 1) * TS_KM_BP_C)
#define TS_KM_HIDDEN     32
#define TS_KM_BRIEF_DIM  12
#define TS_KM_GN_GROUPS  4
#define TS_KM_LAYOUT_LEN 8

#define TS_DMH_DIRS             8
#define TS_DMH_MOVE_DIRS        9
#define TS_DMH_IN_DIM           11
#define TS_DMH_MAX_CTX          64
#define TS_DMH_MAX_HID          64
#define TS_DMH_NAV_MIN          26
#define TS_DMH_LAYOUT_LEN       11
#define TS_DMH_INV_PI           0.3183098861837907f
#define TS_DMH_INV_45_DEG       1.2732395447351628f
#define TS_DMH_AIM_CAP_15       0.2617993877991494f
#define TS_DMH_AIM_CAP_5        0.08726646259971647f
#define TS_DMH_SUPPRESS_THRESH  0.50f
#define TS_DMH_SO_SUPPRESSION   35
#define TS_DMH_SO_EVADE_TICKS   56
#define TS_DMH_SO_POSTURE       60
#define TS_DMH_SO_EVADE_KIND    61
#define TS_DMH_EVADE_SHIELD_RUSH 1
#define TS_DMH_EVADE_VAULT      2
#define TS_DMH_MOVE_CLR_MIN     0.015f

static inline float ts_km_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline void ts_km_ln_silu_32(float *h, const float *lw, const float *lb) {
    float mu = 0.0f;
    for (int i = 0; i < TS_KM_HIDDEN; ++i) mu += h[i];
    mu *= (1.0f / (float)TS_KM_HIDDEN);
    float var = 0.0f;
    for (int i = 0; i < TS_KM_HIDDEN; ++i) {
        float d = h[i] - mu;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var * (1.0f / (float)TS_KM_HIDDEN) + 1e-5f);
    for (int i = 0; i < TS_KM_HIDDEN; ++i) {
        h[i] = ts_km_silu((h[i] - mu) * inv * lw[i] + lb[i]);
    }
}

static inline void ts_km_gn4_silu_16x256(float *h, const float *gw, const float *gb) {
    const int cpg = TS_KM_BP_C / TS_KM_GN_GROUPS;
    const int n_grp = cpg * TS_KM_BP_HW;
    const float inv_n = 1.0f / (float)n_grp;
    for (int g = 0; g < TS_KM_GN_GROUPS; ++g) {
        const float *base = h + g * n_grp;
        float mu = 0.0f;
        for (int i = 0; i < n_grp; ++i) mu += base[i];
        mu *= inv_n;
        float var = 0.0f;
        for (int i = 0; i < n_grp; ++i) {
            float d = base[i] - mu;
            var += d * d;
        }
        float inv = 1.0f / sqrtf(var * inv_n + 1e-5f);
        for (int c = 0; c < cpg; ++c) {
            int ci = g * cpg + c;
            float *p = h + ci * TS_KM_BP_HW;
            float w = gw[ci];
            float b = gb[ci];
            for (int i = 0; i < TS_KM_BP_HW; ++i) {
                p[i] = ts_km_silu((p[i] - mu) * inv * w + b);
            }
        }
    }
}

static inline void ts_km_conv1x1(const float *x, int cin, const float *w, int cout, float *y) {
    for (int oc = 0; oc < cout; ++oc) {
        float *yo = y + oc * TS_KM_BP_HW;
        const float *wo = w + oc * cin;
        float w0 = wo[0];
        for (int i = 0; i < TS_KM_BP_HW; ++i) yo[i] = w0 * x[i];
        for (int ic = 1; ic < cin; ++ic) {
            float wi = wo[ic];
            const float *xi = x + ic * TS_KM_BP_HW;
            for (int i = 0; i < TS_KM_BP_HW; ++i) yo[i] += wi * xi[i];
        }
    }
}

static inline void ts_km_dw3x3(const float *h, const float *dw, float *out) {
    for (int c = 0; c < TS_KM_BP_C; ++c) {
        const float *hc = h + c * TS_KM_BP_HW;
        const float *wc = dw + c * 9;
        float *oc = out + c * TS_KM_BP_HW;
        memset(oc, 0, (size_t)TS_KM_BP_HW * sizeof(float));
        for (int dy = -1; dy <= 1; ++dy) {
            int y0 = dy < 0 ? 1 : 0;
            int y1 = dy > 0 ? TS_KM_BP_G - 1 : TS_KM_BP_G;
            for (int dx = -1; dx <= 1; ++dx) {
                float wv = wc[(dy + 1) * 3 + (dx + 1)];
                int x0 = dx < 0 ? 1 : 0;
                int x1 = dx > 0 ? TS_KM_BP_G - 1 : TS_KM_BP_G;
                for (int y = y0; y < y1; ++y) {
                    const float *src = hc + (y + dy) * TS_KM_BP_G;
                    float *dst = oc + y * TS_KM_BP_G;
                    for (int x = x0; x < x1; ++x) dst[x] += wv * src[x + dx];
                }
            }
        }
    }
}

static inline void ts_km_sample_grid(
    const float *grid,
    const float *wx,
    const float *wy,
    float sc,
    float *dst
) {
    for (int p = 0; p < TS_KM_READ_PTS; ++p) {
        float px = wx[p] * sc - 0.5f;
        float py = wy[p] * sc - 0.5f;
        /* Guard against float-cast-overflow UB on huge or non-finite coordinates. */
        if (!(px > -1.0f && px < (float)TS_KM_BP_G && py > -1.0f && py < (float)TS_KM_BP_G)) {
            for (int c = 0; c < TS_KM_BP_C; ++c) {
                dst[c * TS_KM_READ_PTS + p] = 0.0f;
            }
            continue;
        }
        int x0 = (int)floorf(px);
        int y0 = (int)floorf(py);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        float fx = px - (float)x0;
        float fy = py - (float)y0;
        float w00 = (x0 >= 0 && x0 < TS_KM_BP_G && y0 >= 0 && y0 < TS_KM_BP_G) ? (1.0f - fx) * (1.0f - fy) : 0.0f;
        float w01 = (x1 >= 0 && x1 < TS_KM_BP_G && y0 >= 0 && y0 < TS_KM_BP_G) ? fx * (1.0f - fy) : 0.0f;
        float w10 = (x0 >= 0 && x0 < TS_KM_BP_G && y1 >= 0 && y1 < TS_KM_BP_G) ? (1.0f - fx) * fy : 0.0f;
        float w11 = (x1 >= 0 && x1 < TS_KM_BP_G && y1 >= 0 && y1 < TS_KM_BP_G) ? fx * fy : 0.0f;
        int xc0 = x0 < 0 ? 0 : (x0 >= TS_KM_BP_G ? TS_KM_BP_G - 1 : x0);
        int xc1 = x1 < 0 ? 0 : (x1 >= TS_KM_BP_G ? TS_KM_BP_G - 1 : x1);
        int yc0 = y0 < 0 ? 0 : (y0 >= TS_KM_BP_G ? TS_KM_BP_G - 1 : y0);
        int yc1 = y1 < 0 ? 0 : (y1 >= TS_KM_BP_G ? TS_KM_BP_G - 1 : y1);
        int i00 = yc0 * TS_KM_BP_G + xc0;
        int i01 = yc0 * TS_KM_BP_G + xc1;
        int i10 = yc1 * TS_KM_BP_G + xc0;
        int i11 = yc1 * TS_KM_BP_G + xc1;
        for (int c = 0; c < TS_KM_BP_C; ++c) {
            const float *ch = grid + c * TS_KM_BP_HW;
            dst[c * TS_KM_READ_PTS + p] = ch[i00] * w00 + ch[i01] * w01 + ch[i10] * w10 + ch[i11] * w11;
        }
    }
}

static inline void ts_km_read_mlp_add(
    const float *feat,
    int in_dim,
    const float *w0,
    const float *lw,
    const float *lb,
    const float *w3,
    int d_model,
    float *dst
) {
    float h[TS_KM_HIDDEN];
    for (int r = 0; r < TS_KM_HIDDEN; ++r) {
        const float *wr = w0 + (size_t)r * (size_t)in_dim;
        float acc = 0.0f;
        for (int j = 0; j < in_dim; ++j) acc += feat[j] * wr[j];
        h[r] = acc;
    }
    ts_km_ln_silu_32(h, lw, lb);
    for (int r = 0; r < d_model; ++r) {
        const float *wr = w3 + (size_t)r * (size_t)TS_KM_HIDDEN;
        float acc = 0.0f;
        for (int j = 0; j < TS_KM_HIDDEN; ++j) acc += h[j] * wr[j];
        dst[r] += acc;
    }
}

static inline float ts_km_clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static inline void ts_km_max_inplace(float *dst, float v) {
    if (isnan(v) || v > *dst) *dst = v;
}

int ts_km_layout(int32_t *out, int cap) {
    const int32_t layout[TS_KM_LAYOUT_LEN] = {
        TS_KM_BP_C, TS_KM_BP_G, TS_KM_DYN_C, TS_KM_STENCIL_N,
        TS_KM_READ_PTS, TS_KM_HIDDEN, TS_KM_BRIEF_DIM, TS_KM_GN_GROUPS,
    };
    for (int i = 0; out && i < cap && i < TS_KM_LAYOUT_LEN; ++i) out[i] = layout[i];
    return TS_KM_LAYOUT_LEN;
}

int ts_km_forward_1team(
    int B, int K, int d_tok, int so_stride, int d_model,
    const float *bp, const float *precomp_plan,
    const float *so, const float *tk, const uint8_t *tm,
    const float *rc, int rc_d,
    const float *mb, int mb_rows, int mb_is_ego,
    const float *fwd_o, const float *lat_o,
    float smap_inv_span, float dmp_inv_span, float dim_m, int fixed4m,
    int has_smap, const float *sw0, const float *slw, const float *slb, const float *sw3,
    int has_mb, const float *mw0, const float *mlw, const float *mlb, const float *mw3,
    int has_dmp,
    const float *fw, const float *fgw, const float *fgb,
    const float *dw1, const float *pw1, const float *g1w, const float *g1b,
    const float *dw2, const float *pw2, const float *g2w, const float *g2b,
    const float *dw0, const float *dlw, const float *dlb, const float *dw3,
    float *out
) {
    if (B <= 0 || d_model <= 0 || so_stride <= 0 || !so || !out) return -1;
    if (!has_smap && !has_mb && !has_dmp) return -6;
    if (has_smap && (so_stride < 6 || !bp || !fwd_o || !lat_o || !(smap_inv_span > 0.0f) || !sw0 || !slw || !slb || !sw3)) {
        return -2;
    }
    if (has_dmp && (so_stride < 6 || !fwd_o || !lat_o || !(dmp_inv_span > 0.0f) || !dw0 || !dlw || !dlb || !dw3)) {
        return -3;
    }
    if (has_dmp && !precomp_plan) {
        if (!bp || fixed4m || !fw || !fgw || !fgb || !dw1 || !pw1 || !g1w || !g1b || !dw2 || !pw2 || !g2w || !g2b) {
            return -4;
        }
    }
    if (has_mb && (!mb || (mb_rows != 1 && mb_rows != B) || (!mb_is_ego && so_stride < 2) || !mw0 || !mlw || !mlb || !mw3)) {
        return -5;
    }

    float plan_buf[TS_KM_BP_C * TS_KM_BP_HW];
    const float *plan_ptr = precomp_plan;
    float bp_gmean[TS_KM_BP_C];
    float pg_gmean[TS_KM_BP_C];

    if (has_dmp) {
        if (!plan_ptr) {
            float x_cat[(TS_KM_BP_C + TS_KM_DYN_C) * TS_KM_BP_HW];
            memcpy(x_cat, bp, (size_t)(TS_KM_BP_C * TS_KM_BP_HW) * sizeof(float));
            float *dyn = x_cat + TS_KM_BP_C * TS_KM_BP_HW;
            memset(dyn, 0, (size_t)(TS_KM_DYN_C * TS_KM_BP_HW) * sizeof(float));
            if (tk && tm && K > 0 && d_tok >= 16 && so_stride >= 9 &&
                rc && rc_d > 10 && rc[0] > 0.0f && rc[9] <= 0.5f && rc[10] <= 0.5f) {
                float lim = dim_m < 1.0f ? 1.0f : (dim_m > 128.0f ? 128.0f : dim_m);
                float sc_ov = (float)TS_KM_BP_G / lim;
                for (int a = 0; a < B; ++a) {
                    const float *s = so + (size_t)a * (size_t)so_stride;
                    if (!(s[8] > 0.5f)) continue;
                    float ax = s[0] * 64.0f;
                    float ay = s[1] * 64.0f;
                    const float *tka = tk + (size_t)a * (size_t)K * (size_t)d_tok;
                    const uint8_t *tma = tm + (size_t)a * (size_t)K;
                    for (int k = 0; k < K; ++k) {
                        if (!tma[k]) continue;
                        const float *t = tka + (size_t)k * (size_t)d_tok;
                        float tx = ax + t[6] * 32.0f;
                        float ty = ay + t[7] * 32.0f;
                        if (!(tx >= 0.0f && tx < lim && ty >= 0.0f && ty < lim)) continue;
                        int gx = (int)floorf(tx * sc_ov);
                        int gy = (int)floorf(ty * sc_ov);
                        if (gx < 0 || gx >= TS_KM_BP_G || gy < 0 || gy >= TS_KM_BP_G) continue;
                        int idx = gy * TS_KM_BP_G + gx;
                        if (t[0] > 0.5f) {
                            ts_km_max_inplace(&dyn[idx], ts_km_clamp01(t[11]));
                        }
                        if (t[1] > 0.5f) {
                            ts_km_max_inplace(&dyn[TS_KM_BP_HW + idx], ts_km_clamp01(t[11]));
                        }
                        if (t[2] > 0.5f) {
                            ts_km_max_inplace(&dyn[2 * TS_KM_BP_HW + idx], ts_km_clamp01(1.0f - t[15]));
                        }
                        if (t[3] > 0.5f) {
                            ts_km_max_inplace(&dyn[3 * TS_KM_BP_HW + idx], ts_km_clamp01(t[14]));
                        }
                        if (t[4] > 0.5f) {
                            ts_km_max_inplace(&dyn[4 * TS_KM_BP_HW + idx], ts_km_clamp01(t[15]));
                        }
                    }
                }
            }
            float tmp[TS_KM_BP_C * TS_KM_BP_HW];
            float tmp2[TS_KM_BP_C * TS_KM_BP_HW];
            ts_km_conv1x1(x_cat, TS_KM_BP_C + TS_KM_DYN_C, fw, TS_KM_BP_C, plan_buf);
            ts_km_gn4_silu_16x256(plan_buf, fgw, fgb);
            ts_km_dw3x3(plan_buf, dw1, tmp);
            ts_km_conv1x1(tmp, TS_KM_BP_C, pw1, TS_KM_BP_C, tmp2);
            ts_km_gn4_silu_16x256(tmp2, g1w, g1b);
            for (int i = 0; i < TS_KM_BP_C * TS_KM_BP_HW; ++i) plan_buf[i] += tmp2[i];
            ts_km_dw3x3(plan_buf, dw2, tmp);
            ts_km_conv1x1(tmp, TS_KM_BP_C, pw2, TS_KM_BP_C, tmp2);
            ts_km_gn4_silu_16x256(tmp2, g2w, g2b);
            for (int i = 0; i < TS_KM_BP_C * TS_KM_BP_HW; ++i) plan_buf[i] += tmp2[i];
            plan_ptr = plan_buf;
        }
        for (int c = 0; c < TS_KM_BP_C; ++c) {
            float s0 = 0.0f;
            const float *p0 = plan_ptr + c * TS_KM_BP_HW;
            for (int i = 0; i < TS_KM_BP_HW; ++i) s0 += p0[i];
            pg_gmean[c] = s0 * (1.0f / (float)TS_KM_BP_HW);
        }
    }
    if (has_smap) {
        for (int c = 0; c < TS_KM_BP_C; ++c) {
            float s0 = 0.0f;
            const float *p0 = bp + c * TS_KM_BP_HW;
            for (int i = 0; i < TS_KM_BP_HW; ++i) s0 += p0[i];
            bp_gmean[c] = s0 * (1.0f / (float)TS_KM_BP_HW);
        }
    }

    const float sc_smap = smap_inv_span * (float)TS_KM_BP_G;
    const float sc_dmp = dmp_inv_span * (float)TS_KM_BP_G;

    for (int b = 0; b < B; ++b) {
        float *dst = out + (size_t)b * (size_t)d_model;
        memset(dst, 0, (size_t)d_model * sizeof(float));
        const float *s = so + (size_t)b * (size_t)so_stride;
        if (so_stride > 8 && !(s[8] > 0.5f)) continue;
        if (so_stride >= 2 && !(fabsf(s[0]) <= 1e6f && fabsf(s[1]) <= 1e6f)) return -7;

        if (has_smap || has_dmp) {
            float wx[TS_KM_READ_PTS];
            float wy[TS_KM_READ_PTS];
            float ex = s[0] * 64.0f;
            float ey = s[1] * 64.0f;
            float ca = s[4];
            float sa = s[5];
            for (int p = 0; p < TS_KM_STENCIL_N; ++p) {
                wx[p] = ex + ca * fwd_o[p] - sa * lat_o[p];
                wy[p] = ey + sa * fwd_o[p] + ca * lat_o[p];
                if (!isfinite(wx[p]) || !isfinite(wy[p])) return -7;
            }
            if (so_stride > 21) {
                wx[TS_KM_STENCIL_N] = ex + s[17] * 64.0f;
                wy[TS_KM_STENCIL_N] = ey + s[18] * 64.0f;
                wx[TS_KM_STENCIL_N + 1] = ex + s[20] * 64.0f;
                wy[TS_KM_STENCIL_N + 1] = ey + s[21] * 64.0f;
                if (!isfinite(wx[TS_KM_STENCIL_N]) || !isfinite(wy[TS_KM_STENCIL_N]) ||
                    !isfinite(wx[TS_KM_STENCIL_N + 1]) || !isfinite(wy[TS_KM_STENCIL_N + 1])) {
                    return -7;
                }
            } else {
                wx[TS_KM_STENCIL_N] = ex;
                wy[TS_KM_STENCIL_N] = ey;
                wx[TS_KM_STENCIL_N + 1] = ex;
                wy[TS_KM_STENCIL_N + 1] = ey;
            }
            if (has_smap) {
                float fs[TS_KM_READ_IN];
                ts_km_sample_grid(bp, wx, wy, sc_smap, fs);
                memcpy(fs + TS_KM_READ_PTS * TS_KM_BP_C, bp_gmean, (size_t)TS_KM_BP_C * sizeof(float));
                ts_km_read_mlp_add(fs, TS_KM_READ_IN, sw0, slw, slb, sw3, d_model, dst);
            }
            if (has_dmp) {
                float fd[TS_KM_READ_IN];
                ts_km_sample_grid(plan_ptr, wx, wy, sc_dmp, fd);
                memcpy(fd + TS_KM_READ_PTS * TS_KM_BP_C, pg_gmean, (size_t)TS_KM_BP_C * sizeof(float));
                ts_km_read_mlp_add(fd, TS_KM_READ_IN, dw0, dlw, dlb, dw3, d_model, dst);
            }
        }
        if (has_mb) {
            const float *m = mb + (mb_rows == 1 ? (size_t)0 : (size_t)b * (size_t)TS_KM_BRIEF_DIM);
            float x[TS_KM_BRIEF_DIM];
            memcpy(x, m, (size_t)TS_KM_BRIEF_DIM * sizeof(float));
            if (!mb_is_ego) {
                float sx = s[0] * 64.0f;
                float sy = s[1] * 64.0f;
                float kn = (m[11] > 0.5f) ? (1.0f / 64.0f) : 0.0f;
                x[7] = (m[7] - sx) * kn;
                x[8] = (m[8] - sy) * kn;
                x[9] = (m[9] - sx) * kn;
                x[10] = (m[10] - sy) * kn;
            }
            ts_km_read_mlp_add(x, TS_KM_BRIEF_DIM, mw0, mlw, mlb, mw3, d_model, dst);
        }
    }
    return 0;
}

static inline float ts_dmh_clamp(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int ts_dmh_eval_row(
    int d_model, int ctx_dim, int hidden_dim,
    const float *feat, const float *nav, int nav_stride,
    const float *so, int so_stride,
    const float *pa, int pa_stride,
    const float *w_ctx, const float *b_ctx,
    const float *w_c2h,
    const float *w_dir, const float *b_dir,
    const float *w_out,
    const float *geo_cos, const float *geo_sin,
    float *out8
) {
    if (nav_stride < TS_DMH_NAV_MIN) return -2;
    float ctx[TS_DMH_MAX_CTX];
    for (int j = 0; j < ctx_dim; ++j) {
        const float *wr = w_ctx + (size_t)j * (size_t)d_model;
        float acc = b_ctx ? b_ctx[j] : 0.0f;
        for (int i = 0; i < d_model; ++i) acc += feat[i] * wr[i];
        ctx[j] = acc;
    }
    float h_ctx[TS_DMH_MAX_HID];
    for (int h = 0; h < hidden_dim; ++h) {
        const float *wr = w_c2h + (size_t)h * (size_t)ctx_dim;
        float acc = 0.0f;
        for (int j = 0; j < ctx_dim; ++j) acc += ctx[j] * wr[j];
        h_ctx[h] = acc;
    }

    int vault_ok = (so && so_stride > 7 && so[7] >= 0.25f) ? 1 : 0;
    int has_pa = (pa && pa_stride >= 9) ? 1 : 0;
    int has_slip = (has_pa && so && so_stride >= 4) ? 1 : 0;
    float inst_slip = 0.0f;
    if (has_slip) {
        float spd = hypotf(so[2], so[3]) * 10.0f;
        float not_vault = (so_stride > 37) ? (1.0f - so[37]) : 1.0f;
        inst_slip = ts_dmh_clamp(1.0f - spd / 2.2f, 0.0f, 1.0f) * not_vault;
    }

    float delta[TS_DMH_DIRS];
    float sum_d = 0.0f;
    for (int k = 0; k < TS_DMH_DIRS; ++k) {
        float clr = nav[k];
        float clr_l = nav[(k + 7) & 7];
        float clr_r = nav[(k + 1) & 7];
        float tile = nav[8 + k];
        float is_lc = (tile > 0.75f) ? 1.0f : 0.0f;
        float is_door = (tile > 0.25f && tile < 0.75f) ? 1.0f : 0.0f;
        float vr = (vault_ok && (k == 0 || k == 1 || k == 7)) ? is_lc : 0.0f;
        float ga = nav[19] * geo_cos[k] + nav[20] * geo_sin[k];
        float gb = nav[24] * geo_cos[k] + nav[25] * geo_sin[k];
        float wpd = has_pa ? pa[1 + k] : 0.0f;
        float pds = has_slip ? (wpd * inst_slip) : 0.0f;
        float u[TS_DMH_IN_DIM] = {clr, clr_l, clr_r, is_lc, is_door, vr, ga, gb, 0.0f, wpd, pds};
        float acc_out = 0.0f;
        for (int h = 0; h < hidden_dim; ++h) {
            const float *wr = w_dir + (size_t)h * (size_t)TS_DMH_IN_DIM;
            float z = (b_dir ? b_dir[h] : 0.0f) + h_ctx[h];
            for (int m = 0; m < TS_DMH_IN_DIM; ++m) z += u[m] * wr[m];
            float zc = ts_dmh_clamp(z, -80.0f, 80.0f);
            float act = z / (1.0f + expf(-zc));
            acc_out += act * w_out[h];
        }
        delta[k] = acc_out;
        sum_d += acc_out;
    }
    float mean_d = sum_d * (1.0f / (float)TS_DMH_DIRS);
    for (int k = 0; k < TS_DMH_DIRS; ++k) out8[k] = delta[k] - mean_d;
    return 0;
}

int ts_dmh_layout(int32_t *out, int cap) {
    const int32_t layout[TS_DMH_LAYOUT_LEN] = {
        TS_DMH_DIRS, TS_DMH_IN_DIM, TS_DMH_MAX_CTX, TS_DMH_MAX_HID, TS_DMH_MOVE_DIRS,
        TS_DMH_SO_SUPPRESSION, TS_DMH_SO_EVADE_TICKS, TS_DMH_SO_POSTURE, TS_DMH_SO_EVADE_KIND,
        TS_DMH_EVADE_SHIELD_RUSH, TS_DMH_EVADE_VAULT,
    };
    for (int i = 0; out && i < cap && i < TS_DMH_LAYOUT_LEN; ++i) out[i] = layout[i];
    return TS_DMH_LAYOUT_LEN;
}

int ts_dmh_forward(
    int B, int d_model, int ctx_dim, int hidden_dim,
    const float *feat,
    const float *nav, int nav_stride,
    const float *so, int so_stride,
    const float *pa, int pa_stride,
    const float *w_ctx, const float *b_ctx,
    const float *w_c2h,
    const float *w_dir, const float *b_dir,
    const float *w_out,
    const float *geo_cos, const float *geo_sin,
    float *out
) {
    if (B <= 0 || d_model <= 0 || !feat || !nav || !out) return -1;
    if (ctx_dim <= 0 || ctx_dim > TS_DMH_MAX_CTX || hidden_dim <= 0 || hidden_dim > TS_DMH_MAX_HID) return -2;
    if (nav_stride < TS_DMH_NAV_MIN) return -3;
    if (!w_ctx || !w_c2h || !w_dir || !w_out || !geo_cos || !geo_sin) return -4;
    if (so && so_stride <= 0) return -5;
    if (pa && pa_stride <= 0) return -5;
    for (int b = 0; b < B; ++b) {
        int rc = ts_dmh_eval_row(
            d_model, ctx_dim, hidden_dim,
            feat + (size_t)b * (size_t)d_model,
            nav + (size_t)b * (size_t)nav_stride, nav_stride,
            so ? (so + (size_t)b * (size_t)so_stride) : NULL, so_stride,
            pa ? (pa + (size_t)b * (size_t)pa_stride) : NULL, pa_stride,
            w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin,
            out + (size_t)b * (size_t)TS_DMH_DIRS
        );
        if (rc != 0) return rc;
    }
    return 0;
}

/* out_nav_rot (if non-NULL) must not alias nav_dir. */
int ts_acm_prep_cpu(
    int B, int d_model,
    const float *feat,
    const int64_t *aim_idx, const float *aim_tbl, int num_aim,
    int realism_on, int dyn_on,
    const float *w_acm, const float *b_acm,
    const float *nav_dir, int nav_dir_stride,
    const float *so, int so_stride,
    float *out_fm,
    float *out_nav_rot
) {
    if (B <= 0 || d_model <= 0) return -1;
    if (!feat || !aim_idx || !aim_tbl || num_aim <= 0 || !w_acm || !out_fm) return -2;
    if (out_nav_rot && (!nav_dir || nav_dir_stride < TS_DMH_NAV_MIN)) return -3;
    if (so && so_stride <= 0) return -5;

    for (int b = 0; b < B; ++b) {
        const float *f_in = feat + (size_t)b * (size_t)d_model;
        float *fm_b = out_fm + (size_t)b * (size_t)d_model;
        const float *so_b = so ? (so + (size_t)b * (size_t)so_stride) : NULL;
        int64_t idx = aim_idx[b];
        if (idx < 0) idx = 0;
        else if (idx >= (int64_t)num_aim) idx = (int64_t)(num_aim - 1);
        float d = aim_tbl[idx];
        if (so_b) {
            if ((realism_on || dyn_on) && so_stride > TS_DMH_SO_SUPPRESSION &&
                so_b[TS_DMH_SO_SUPPRESSION] >= TS_DMH_SUPPRESS_THRESH) {
                d = ts_dmh_clamp(d, -TS_DMH_AIM_CAP_15, TS_DMH_AIM_CAP_15);
            }
            if (dyn_on && so_stride > TS_DMH_SO_POSTURE && so_b[TS_DMH_SO_POSTURE] >= 0.75f) {
                d = ts_dmh_clamp(d, -TS_DMH_AIM_CAP_15, TS_DMH_AIM_CAP_15);
            }
            if (dyn_on && so_stride > TS_DMH_SO_EVADE_KIND && so_b[TS_DMH_SO_EVADE_TICKS] > 0.0f) {
                float ev_k = rintf(so_b[TS_DMH_SO_EVADE_KIND] * 6.0f);
                float ev_cap = (ev_k == (float)TS_DMH_EVADE_SHIELD_RUSH || ev_k == (float)TS_DMH_EVADE_VAULT)
                    ? TS_DMH_AIM_CAP_15
                    : TS_DMH_AIM_CAP_5;
                d = ts_dmh_clamp(d, -ev_cap, ev_cap);
            }
        }
        if (!isfinite(d)) return -7;
        float sd = sinf(d);
        float cd = cosf(d);
        float a0 = sd;
        float a1 = cd - 1.0f;
        float a2 = d * TS_DMH_INV_PI;
        for (int i = 0; i < d_model; ++i) {
            const float *wr = w_acm + (size_t)i * 3u;
            float lin = (a0 * wr[0] + a1 * wr[1] + a2 * wr[2]) + (b_acm ? b_acm[i] : 0.0f);
            fm_b[i] = f_in[i] + lin;
        }
        if (out_nav_rot) {
            const float *nav_eff = nav_dir + (size_t)b * (size_t)nav_dir_stride;
            float *nr = out_nav_rot + (size_t)b * (size_t)TS_DMH_NAV_MIN;
            float d_bins = d * TS_DMH_INV_45_DEG;
            for (int k = 0; k < TS_DMH_DIRS; ++k) {
                float u = fmodf((float)k + d_bins, 8.0f);
                if (u < 0.0f) u += 8.0f;
                if (u >= 8.0f) u -= 8.0f;
                if (!isfinite(u) || u < 0.0f || u >= 8.0f) return -7;
                float uf = floorf(u);
                int i0 = ((int)uf) & 7;
                int i1 = (i0 + 1) & 7;
                float w = u - uf;
                int i_nn = ((int)floorf(u + 0.5f)) & 7;
                nr[k] = (1.0f - w) * nav_eff[i0] + w * nav_eff[i1];
                nr[8 + k] = nav_eff[8 + i_nn];
            }
            nr[16] = nav_eff[16];
            nr[17] = nav_eff[17];
            nr[18] = nav_eff[18];
            float ga_x = nav_eff[19];
            float ga_y = nav_eff[20];
            nr[19] = ga_x * cd + ga_y * sd;
            nr[20] = -ga_x * sd + ga_y * cd;
            nr[21] = nav_eff[21];
            nr[22] = nav_eff[22];
            nr[23] = nav_eff[23];
            float gb_x = nav_eff[24];
            float gb_y = nav_eff[25];
            nr[24] = gb_x * cd + gb_y * sd;
            nr[25] = -gb_x * sd + gb_y * cd;
        }
    }
    return 0;
}

int ts_dmh_add_and_mask_cpu(
    int B, int d_model,
    const float *feat,
    int has_dmh, int ctx_dim, int hidden_dim,
    const float *w_ctx, const float *b_ctx,
    const float *w_c2h,
    const float *w_dir, const float *b_dir,
    const float *w_out,
    const float *geo_cos, const float *geo_sin,
    const float *nav_dir, int nav_dir_stride,
    const float *so, int so_stride,
    const float *pa, int pa_stride,
    int apply_mask,
    const uint8_t *explicit_mask,
    const float *nav_orig, int nav_orig_stride,
    const float *rc, int rc_stride, int rc_rows,
    float mask_fill,
    float *out
) {
    if (B <= 0 || d_model <= 0 || !feat || !out) return -1;
    if (has_dmh) {
        if (ctx_dim <= 0 || ctx_dim > TS_DMH_MAX_CTX || hidden_dim <= 0 || hidden_dim > TS_DMH_MAX_HID) return -2;
        if (!nav_dir || nav_dir_stride < TS_DMH_NAV_MIN) return -3;
        if (!w_ctx || !w_c2h || !w_dir || !w_out || !geo_cos || !geo_sin) return -4;
    }
    if (so && so_stride <= 0) return -5;
    if (pa && pa_stride <= 0) return -5;
    if (apply_mask && !explicit_mask && nav_orig) {
        if (nav_orig_stride < TS_DMH_DIRS) return -6;
        if (rc && (rc_stride < 8 || (rc_rows != 1 && rc_rows != B))) return -6;
    }

    float delta[TS_DMH_DIRS];
    for (int b = 0; b < B; ++b) {
        float *ob = out + (size_t)b * (size_t)TS_DMH_MOVE_DIRS;
        if (has_dmh) {
            int rcode = ts_dmh_eval_row(
                d_model, ctx_dim, hidden_dim,
                feat + (size_t)b * (size_t)d_model,
                nav_dir + (size_t)b * (size_t)nav_dir_stride, nav_dir_stride,
                so ? (so + (size_t)b * (size_t)so_stride) : NULL, so_stride,
                pa ? (pa + (size_t)b * (size_t)pa_stride) : NULL, pa_stride,
                w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin,
                delta
            );
            if (rcode != 0) return rcode;
            for (int k = 0; k < TS_DMH_DIRS; ++k) ob[1 + k] += delta[k];
        }
        if (apply_mask) {
            if (explicit_mask) {
                const uint8_t *mb = explicit_mask + (size_t)b * (size_t)TS_DMH_MOVE_DIRS;
                for (int r = 0; r < TS_DMH_MOVE_DIRS; ++r) {
                    if (!mb[r]) ob[r] = mask_fill;
                }
            } else if (nav_orig) {
                float delay = 0.0f;
                if (rc) {
                    const float *rc_b = (rc_rows == 1) ? rc : (rc + (size_t)b * (size_t)rc_stride);
                    delay = ts_dmh_clamp(rintf(rc_b[7] * 3.0f), 0.0f, 3.0f);
                }
                if (!(delay > 0.5f)) {
                    const float *no_b = nav_orig + (size_t)b * (size_t)nav_orig_stride;
                    for (int k = 0; k < TS_DMH_DIRS; ++k) {
                        int is_door = (nav_orig_stride >= 16 && fabsf(no_b[8 + k] - 0.5f) < 0.2f);
                        if (!(no_b[k] >= TS_DMH_MOVE_CLR_MIN || is_door)) ob[1 + k] = mask_fill;
                    }
                }
            }
        }
    }
    return 0;
}
