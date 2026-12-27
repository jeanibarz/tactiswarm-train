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
