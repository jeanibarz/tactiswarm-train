/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Slice CT-4: Opt-in Honest-View 64x64x3 Patch-Major Rasterizer & 2x32 Binaural Audio
 * Shared TS_HD implementation compiled into both C99 and CUDA for bit-exact parity.
 * ============================================================================ */

#define TS_VIS_ANG_BINS 128

typedef struct {
    float eye_x, eye_y;
    float ca, sa;
    float half_fov;
    float cos_half_fov;
    float inv_fov;
    float eff_vr;
    float eff_vr2;
    float inv_vr;
    float flash_alpha;
    uint8_t alive;
    uint8_t team;
    uint8_t armed_site;
    uint8_t smoke_cqb_los;
    float wall_dist[TS_VIS_ANG_BINS];
    float vis_dist[TS_VIS_ANG_BINS];
    int n_vis_ent;
    float ent_right[TS_MAX_AGENTS];
    float ent_fwd[TS_MAX_AGENTS];
    float ent_r[TS_MAX_AGENTS];
    float ent_g[TS_MAX_AGENTS];
    float ent_b[TS_MAX_AGENTS];
    int n_smokes;
    float sm_right[TS_MAX_SMOKES];
    float sm_fwd[TS_MAX_SMOKES];
    float sm_rad2[TS_MAX_SMOKES];
} TSVisAgentCtx;

/* Map (gx, gy) in [0..63]x[0..63] to 2x2-super-patch patch-major [64, 64, 3] float offset.
 * Layout ensures both (64, 64, 3) -> (64, 192) patch extraction AND (64, 64) -> (16, 256)
 * 2x2 spatial merge are 100% zero-copy reshapes in NanoPatchPixelStem. */
TS_HD static inline int ts_vis_patch_offset(int gx, int gy) {
    int px = gx >> 3;
    int py = gy >> 3;
    int lx = gx & 7;
    int ly = gy & 7;
    int sp_x = px >> 1;
    int sp_y = py >> 1;
    int sub_x = px & 1;
    int sub_y = py & 1;
    int p_idx = (((sp_y << 2) | sp_x) << 2) | ((sub_y << 1) | sub_x);
    int local_pix = (ly << 3) | lx;
    return ((p_idx << 6) | local_pix) * TS_VIS_C;
}

TS_HD static void ts_vis_prepare_agent(
    const TSEnv *env,
    const uint8_t *tiles,
    int agent_idx,
    TSVisAgentCtx *ctx
) {
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    if (agent_idx < 0 || agent_idx >= n_agents || !env->agents[agent_idx].alive) {
        ctx->alive = 0u;
        ctx->smoke_cqb_los = 0u;
        ctx->flash_alpha = 0.0f;
        ctx->n_vis_ent = 0;
        ctx->n_smokes = 0;
        return;
    }

    const TSAgent *a = &env->agents[agent_idx];
    float eye_x = a->x;
    float eye_y = a->y;
    int lean_side = 0;
    compute_lean_pose_agent(env, tiles, a, &eye_x, &eye_y, &lean_side);

    float ca = ts_cosf(a->aim_rad);
    float sa = ts_sinf(a->aim_rad);
    float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u];
    float fov_rad = clampf(fov_deg, 10.0f, 360.0f) * TS_DEG2RAD;
    float half_fov = 0.5f * fov_rad;
    float eff_vr = compute_eff_vision_range(env, a);
    float eff_vr2 = eff_vr * eff_vr;

    ctx->eye_x = eye_x;
    ctx->eye_y = eye_y;
    ctx->ca = ca;
    ctx->sa = sa;
    ctx->half_fov = half_fov;
    ctx->cos_half_fov = ts_cosf(half_fov);
    ctx->inv_fov = 1.0f / fmaxf(fov_rad, 1e-4f);
    ctx->eff_vr = eff_vr;
    ctx->eff_vr2 = eff_vr2;
    ctx->inv_vr = 1.0f / fmaxf(eff_vr, 1e-4f);
    ctx->flash_alpha = clampf((float)a->blind_ticks * (1.0f / 20.0f), 0.0f, 1.0f);
    ctx->alive = 1u;
    ctx->team = a->team;
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) != 0u && a->team == 1u) {
        ctx->armed_site = (a->site_know_state[0] == TS_SITE_KNOW_ARMED) ? 1u
                        : ((a->site_know_state[1] == TS_SITE_KNOW_ARMED) ? 2u : 0u);
    } else {
        ctx->armed_site = env->armed_site;
    }
    ctx->smoke_cqb_los = (env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) ? 1u : 0u;

    /* Active smokes projected into egocentric frame (public occlusion clouds, independent of enemies) */
    int n_sm = 0;
    int act_sm_idx[TS_MAX_SMOKES];
    for (int s = 0; s < TS_MAX_SMOKES; ++s) {
        const TSSmoke *sm = &env->smokes[s];
        if (!sm->active) continue;
        float dx = sm->x - eye_x;
        float dy = sm->y - eye_y;
        float lim = eff_vr + sm->radius + 2.0f;
        if (dx * dx + dy * dy > lim * lim) continue;
        act_sm_idx[n_sm] = s;
        ctx->sm_fwd[n_sm] = dx * ca + dy * sa;
        ctx->sm_right[n_sm] = -dx * sa + dy * ca;
        ctx->sm_rad2[n_sm] = sm->radius * sm->radius;
        n_sm++;
    }
    ctx->n_smokes = n_sm;

    /* 128-bin polar wall & smoke shadow-casting buffer across [-half_fov, +half_fov] */
    float start_ang = a->aim_rad - half_fov;
    float step_ang = fov_rad / (float)(TS_VIS_ANG_BINS - 1);
    float rdx = ts_cosf(start_ang);
    float rdy = ts_sinf(start_ang);
    float step_c = ts_cosf(step_ang);
    float step_s = ts_sinf(step_ang);
    for (int b = 0; b < TS_VIS_ANG_BINS; ++b) {
        uint8_t ht = TS_TILE_EMPTY;
        float wd = raycast_tiles(tiles, eye_x, eye_y, rdx, rdy, eff_vr, &ht, NULL, NULL);
        float vd = wd;
        if (ctx->smoke_cqb_los) {
            if (n_sm > 0) {
                float ts_hit = ts_ray_smoke_cutoff_list(
                    env, act_sm_idx, n_sm, eye_x, eye_y, rdx, rdy,
                    vd, TS_SMOKE_CQB_VIS_RANGE, 0, NULL
                );
                if (ts_hit >= 0.0f && ts_hit < vd) {
                    vd = ts_hit;
                }
            }
        } else {
            for (int si = 0; si < n_sm; ++si) {
                const TSSmoke *sm = &env->smokes[act_sm_idx[si]];
                float ts_hit = ray_circle_intersect(eye_x, eye_y, rdx, rdy, sm->x, sm->y, sm->radius, vd, 1);
                if (ts_hit >= 0.0f && ts_hit < vd) {
                    vd = ts_hit;
                }
            }
        }
        ctx->wall_dist[b] = wd;
        ctx->vis_dist[b] = vd;
        float nrdx = rdx * step_c - rdy * step_s;
        float nrdy = rdx * step_s + rdy * step_c;
        rdx = nrdx;
        rdy = nrdy;
    }

    /* Strictly Honest-View visible entity filter: an agent is added ONLY if alive, inside
     * eff_vr + FOV cone, and passes exact has_los_tiles (strict wall + dense smoke occlusion).
     * Hidden enemies behind walls or dense smoke are NEVER added -> bit-exact zero leakage. */
    int n_ent = 0;
    for (int j = 0; j < n_agents; ++j) {
        if (j == agent_idx) continue;
        const TSAgent *o = &env->agents[j];
        if (!o->alive) continue;
        float ox = o->x;
        float oy = o->y;
        int o_lean = 0;
        compute_lean_pose_agent(env, tiles, o, &ox, &oy, &o_lean);
        float dx = ox - eye_x;
        float dy = oy - eye_y;
        float d2 = dx * dx + dy * dy;
        const float spot_vr = ts_target_spot_range(env, a, o, eff_vr);
        if (d2 > spot_vr * spot_vr) continue;
        float fwd = dx * ca + dy * sa;
        float right = -dx * sa + dy * ca;
        if (d2 >= 1e-6f) {
            float inv_d = 1.0f / sqrtf(d2);
            if (fwd * inv_d < ctx->cos_half_fov) continue;
            if (!has_los_tiles_z(env, tiles, eye_x, eye_y, ts_agent_sight_z(a), ox, oy, ts_agent_sight_z(o),
                                 NULL, NULL) &&
                !(o->team != a->team && ts_prone_muzzle_flash_visible(env, tiles, a, o, eye_x, eye_y, ox, oy))) {
                continue;
            }
        }
        float hp_f = clampf(o->hp / fmaxf(1.0f, o->max_hp), 0.0f, 1.0f);
        float bright = 0.45f + 0.55f * hp_f;
        ctx->ent_fwd[n_ent] = fwd;
        ctx->ent_right[n_ent] = right;
        if (o->team == a->team) {
            ctx->ent_r[n_ent] = 0.15f * bright;
            ctx->ent_g[n_ent] = 0.72f * bright;
            ctx->ent_b[n_ent] = 1.00f * bright;
        } else {
            ctx->ent_r[n_ent] = 1.00f * bright;
            ctx->ent_g[n_ent] = 0.22f * bright;
            ctx->ent_b[n_ent] = 0.15f * bright;
        }
        n_ent++;
    }
    ctx->n_vis_ent = n_ent;
}

TS_HD static inline void ts_vis_eval_pixel(
    const uint8_t *tiles,
    const TSVisAgentCtx *ctx,
    int gx,
    int gy,
    float *out_rgb
) {
    if (!ctx->alive) {
        out_rgb[0] = 0.0f;
        out_rgb[1] = 0.0f;
        out_rgb[2] = 0.0f;
        return;
    }
    if (ctx->flash_alpha >= 0.9999f) {
        out_rgb[0] = 1.0f;
        out_rgb[1] = 1.0f;
        out_rgb[2] = 1.0f;
        return;
    }

    const float right = ((float)gx + 0.5f - 32.0f) * 0.5f;
    const float fwd = (52.0f - ((float)gy + 0.5f)) * 0.5f;
    const float dist2 = right * right + fwd * fwd;

    float r = 0.0f, g = 0.0f, b = 0.0f;

    if (dist2 <= 0.36f) {
        /* Agent's own center marker */
        r = 0.20f; g = 0.95f; b = 0.45f;
    } else if (dist2 <= ctx->eff_vr2) {
        int in_fov = 1;
        if (ctx->cos_half_fov >= 0.0f) {
            if (fwd <= 0.0f || (fwd * fwd < dist2 * ctx->cos_half_fov * ctx->cos_half_fov)) {
                in_fov = 0;
            }
        }
        if (in_fov) {
            float dist = sqrtf(dist2);
            float ang = atan2f(right, fwd);
            if (ang >= -ctx->half_fov && ang <= ctx->half_fov) {
                float bf = (ang + ctx->half_fov) * ctx->inv_fov * (float)(TS_VIS_ANG_BINS - 1);
                int bi = (int)(bf + 0.5f);
                if (bi < 0) bi = 0;
                if (bi >= TS_VIS_ANG_BINS) bi = TS_VIS_ANG_BINS - 1;
                float wd = ctx->wall_dist[bi];
                float vd = ctx->vis_dist[bi];

                if (dist <= wd + 0.55f) {
                    /* Check dense smoke fog first (visible up to front wall boundary) */
                    int in_smoke = 0;
                    for (int si = 0; si < ctx->n_smokes; ++si) {
                        float sr = right - ctx->sm_right[si];
                        float sf = fwd - ctx->sm_fwd[si];
                        if (sr * sr + sf * sf <= ctx->sm_rad2[si]) {
                            in_smoke = 1;
                            break;
                        }
                    }

                    int render_world = ctx->smoke_cqb_los
                        ? (dist <= vd + 0.55f)
                        : (!in_smoke && dist <= vd + 0.55f);
                    if (render_world) {
                        /* Visible world tile */
                        float wx = ctx->eye_x + fwd * ctx->ca - right * ctx->sa;
                        float wy = ctx->eye_y + fwd * ctx->sa + right * ctx->ca;
                        uint8_t tile = tile_at(tiles, (int)floorf(wx), (int)floorf(wy));
                        float shade = 1.0f - 0.35f * clampf(dist * ctx->inv_vr, 0.0f, 1.0f);
                        switch (tile) {
                            case TS_TILE_WALL:
                                r = 0.28f * shade; g = 0.34f * shade; b = 0.45f * shade; break;
                            case TS_TILE_THIN_COVER:
                                r = 0.45f * shade; g = 0.38f * shade; b = 0.28f * shade; break;
                            case TS_TILE_DOOR:
                                r = 0.60f * shade; g = 0.38f * shade; b = 0.20f * shade; break;
                            case TS_TILE_LOW_COVER:
                                r = 0.36f * shade; g = 0.48f * shade; b = 0.40f * shade; break;
                            case TS_TILE_SITE_A:
                                if (ctx->armed_site == 1u) {
                                    r = 0.80f * shade; g = 0.28f * shade; b = 0.22f * shade;
                                } else {
                                    r = 0.20f * shade; g = 0.34f * shade; b = 0.52f * shade;
                                }
                                break;
                            case TS_TILE_SITE_B:
                                if (ctx->armed_site == 2u) {
                                    r = 0.80f * shade; g = 0.28f * shade; b = 0.22f * shade;
                                } else {
                                    r = 0.20f * shade; g = 0.44f * shade; b = 0.36f * shade;
                                }
                                break;
                            default:
                                r = 0.12f * shade; g = 0.15f * shade; b = 0.20f * shade; break;
                        }
                        if (ctx->smoke_cqb_los && in_smoke) {
                            r = 0.45f * 0.55f + 0.55f * r;
                            g = 0.45f * 0.60f + 0.55f * g;
                            b = 0.45f * 0.65f + 0.55f * b;
                        }

                        /* Paint strictly LOS-verified visible entities */
                        for (int k = 0; k < ctx->n_vis_ent; ++k) {
                            float er = right - ctx->ent_right[k];
                            float ef = fwd - ctx->ent_fwd[k];
                            if (er * er + ef * ef <= 0.5625f) { /* radius 0.75 m */
                                r = ctx->ent_r[k];
                                g = ctx->ent_g[k];
                                b = ctx->ent_b[k];
                                break;
                            }
                        }
                    } else if (in_smoke) {
                        r = 0.55f; g = 0.60f; b = 0.65f;
                    }
                }
            }
        }
    }

    if (ctx->flash_alpha > 0.0f) {
        float inv_fa = 1.0f - ctx->flash_alpha;
        r = r * inv_fa + ctx->flash_alpha;
        g = g * inv_fa + ctx->flash_alpha;
        b = b * inv_fa + ctx->flash_alpha;
    }

    out_rgb[0] = r;
    out_rgb[1] = g;
    out_rgb[2] = b;
}

/* Spectral 8-band templates per sound kind (0..14):
 * 0=sprint, 1=gunshot, 2=smoke_pop, 3=reload_click, 4=door_breach, 5=flash_pop, 6=radio, 7=site,
 * 8=cqb_rustle, 9=melee, 10=weapon_draw, 11=he_warn, 12=he_blast, 13=bomb_beep, 14=voice */
TS_STATIC_CONST float TS_AUDIO_BAND_TMPL[15][TS_AUDIO_BANDS] = {
    { 0.45f, 0.90f, 0.75f, 0.40f, 0.15f, 0.05f, 0.02f, 0.01f }, /* 0: sprint footsteps */
    { 0.35f, 0.55f, 0.85f, 1.00f, 0.95f, 0.90f, 0.80f, 0.65f }, /* 1: gunshot */
    { 0.20f, 0.35f, 0.55f, 0.80f, 0.90f, 0.85f, 0.65f, 0.40f }, /* 2: smoke pop/hiss */
    { 0.05f, 0.10f, 0.20f, 0.40f, 0.65f, 0.95f, 0.90f, 0.70f }, /* 3: reload click */
    { 1.00f, 0.95f, 0.80f, 0.60f, 0.35f, 0.20f, 0.10f, 0.05f }, /* 4: door breach */
    { 0.30f, 0.40f, 0.60f, 0.85f, 1.00f, 1.00f, 0.95f, 0.90f }, /* 5: flash pop */
    { 0.10f, 0.35f, 0.80f, 0.95f, 0.85f, 0.50f, 0.20f, 0.05f }, /* 6: radio callout */
    { 0.05f, 0.10f, 0.25f, 0.55f, 0.95f, 0.95f, 0.85f, 0.30f }, /* 7: site channel */
    { 0.55f, 0.60f, 0.40f, 0.25f, 0.30f, 0.50f, 0.55f, 0.35f }, /* 8: CQB tactile bump/rustle */
    { 0.30f, 0.70f, 0.90f, 0.55f, 0.30f, 0.65f, 0.85f, 0.50f }, /* 9: melee slash/hit */
    { 0.02f, 0.05f, 0.15f, 0.30f, 0.55f, 0.80f, 1.00f, 0.95f }, /* 10: metallic weapon draw */
    { 0.10f, 0.20f, 0.45f, 0.75f, 0.95f, 1.00f, 0.85f, 0.55f }, /* 11: HE bounce/fuse warning */
    { 1.00f, 1.00f, 0.95f, 0.90f, 0.80f, 0.65f, 0.45f, 0.30f }, /* 12: HE detonation blast */
    { 0.02f, 0.03f, 0.05f, 0.15f, 0.45f, 0.90f, 1.00f, 0.85f }, /* 13: K6 armed bomb beep */
    { 0.10f, 0.45f, 0.90f, 1.00f, 0.85f, 0.45f, 0.15f, 0.05f }, /* 14: K4 voice callout */
};

TS_HD static inline float ts_audio_band_occ_atten(int band, float occ) {
    if (occ <= 0.0f) return 1.0f;
    float k;
    switch (band) {
        case 0: k = 0.16f; break;
        case 1: k = 0.25f; break;
        case 2: k = 0.38f; break;
        case 3: k = 0.56f; break;
        case 4: k = 0.85f; break;
        case 5: k = 1.25f; break;
        case 6: k = 1.80f; break;
        case 7: k = 2.50f; break;
        default: k = 0.85f; break;
    }
    return 1.0f / (1.0f + k * occ);
}

TS_HD static inline void ts_accum_audio_source(
    const uint8_t *tiles,
    const TSAgent *a,
    float ca,
    float sa,
    float src_x,
    float src_y,
    float radius,
    float ttl_w,
    int kind,
    float pre_occ, /* < 0.0f: legacy binary wall_occl path; >= 0.0f: continuous per-band low-pass */
    float accum[TS_AUDIO_EARS][TS_AUDIO_DIM]
) {
    float dx = src_x - a->x;
    float dy = src_y - a->y;
    float d2 = dx * dx + dy * dy;
    float rad;
    if (pre_occ < 0.0f) {
        rad = fmaxf(radius, 1.0f);
        if (d2 > rad * rad) return;
    } else {
        if (radius <= 0.0f || d2 > radius * radius) return;
        rad = fmaxf(radius, 1e-4f);
    }

    float dist = sqrtf(d2);
    float atten = clampf(1.0f - dist / rad, 0.0f, 1.0f);
    atten = atten * atten;
    float base_amp = atten * ttl_w;

    float fwd = dx * ca + dy * sa;
    float right = -dx * sa + dy * ca;
    float sin_az = (dist > 1e-4f) ? clampf(right / dist, -1.0f, 1.0f) : 0.0f;
    float cos_az = (dist > 1e-4f) ? clampf(fwd / dist, -1.0f, 1.0f) : 1.0f;

    /* Binaural Interaural Level Difference (ILD) + front-back pinna brightness cue */
    float gain_ear[2];
    gain_ear[0] = clampf(0.5f * (1.0f - 0.75f * sin_az), 0.10f, 1.0f);
    gain_ear[1] = clampf(0.5f * (1.0f + 0.75f * sin_az), 0.10f, 1.0f);
    float pinna_hi = 0.85f + 0.15f * cos_az;

    /* Legacy binary wall low-pass acoustic muffling (smoke does not block sound) */
    int wall_occl = 0;
    if (pre_occ < 0.0f && dist > 0.5f) {
        uint8_t ht = TS_TILE_EMPTY;
        float inv_d = 1.0f / dist;
        float tw = raycast_tiles(tiles, a->x, a->y, dx * inv_d, dy * inv_d, dist, &ht, NULL, NULL);
        if (ht != TS_TILE_EMPTY && tw < dist - 1e-3f) {
            wall_occl = 1;
        }
    }

    int impulsive = (kind == 1 || kind == 3 || kind == 4 || kind == 5 ||
                     kind == (int)TS_SOUND_CQB_RUSTLE ||
                     kind == (int)TS_SOUND_MELEE ||
                     kind == (int)TS_SOUND_WEAPON_DRAW ||
                     kind == (int)TS_SOUND_HE_BLAST);
    float env_base[TS_AUDIO_FRAMES];
    if (impulsive) {
        env_base[0] = 1.00f; env_base[1] = 0.72f; env_base[2] = 0.45f; env_base[3] = 0.25f;
    } else {
        env_base[0] = 0.65f; env_base[1] = 0.88f; env_base[2] = 0.92f; env_base[3] = 0.70f;
    }

    /* Sub-tick Interaural Time Delay (ITD) phase shift between left & right ears */
    float itd = 0.35f * sin_az; /* >0 => right ear leads, left ear delayed */
    for (int ear = 0; ear < TS_AUDIO_EARS; ++ear) {
        float shift = (ear == 0) ? itd : -itd; /* positive shift delays envelope */
        float f_env[TS_AUDIO_FRAMES];
        for (int f = 0; f < TS_AUDIO_FRAMES; ++f) {
            float pos = clampf((float)f - shift, 0.0f, (float)(TS_AUDIO_FRAMES - 1));
            int i0 = (int)floorf(pos);
            int i1 = (i0 + 1 < TS_AUDIO_FRAMES) ? (i0 + 1) : (TS_AUDIO_FRAMES - 1);
            float frac = pos - (float)i0;
            f_env[f] = env_base[i0] * (1.0f - frac) + env_base[i1] * frac;
        }
        float ear_amp = base_amp * gain_ear[ear];
        for (int band = 0; band < TS_AUDIO_BANDS; ++band) {
            float b_w = TS_AUDIO_BAND_TMPL[kind][band];
            if (band >= 4) b_w *= pinna_hi;
            if (pre_occ < 0.0f) {
                if (wall_occl) {
                    b_w *= (band < 4) ? 0.70f : 0.35f;
                }
            } else if (pre_occ > 0.0f) {
                b_w *= ts_audio_band_occ_atten(band, pre_occ);
            }
            float b_amp = ear_amp * b_w;
            int row = band * TS_AUDIO_FRAMES;
            for (int f = 0; f < TS_AUDIO_FRAMES; ++f) {
                accum[ear][row + f] += b_amp * f_env[f];
            }
        }
    }
}

TS_HD static void ts_compute_agent_audio_env(
    const TSEnv *env,
    const uint8_t *tiles,
    int agent_idx,
    float *out_audio /* [2, 32] = [2 ears, 8 bands * 4 frames] */
) {
    for (int i = 0; i < TS_AUDIO_EARS * TS_AUDIO_DIM; ++i) {
        out_audio[i] = 0.0f;
    }
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    if (agent_idx < 0 || agent_idx >= n_agents || !env->agents[agent_idx].alive) {
        return;
    }
    const TSAgent *a = &env->agents[agent_idx];
    const float ca = ts_cosf(a->aim_rad);
    const float sa = ts_sinf(a->aim_rad);
    const uint32_t flags = env->spec.rule_flags;
    const int legacy = ((flags & TS_RULE_LEGACY_ACOUSTICS) != 0u);

    float accum[TS_AUDIO_EARS][TS_AUDIO_DIM];
    for (int e = 0; e < TS_AUDIO_EARS; ++e) {
        for (int k = 0; k < TS_AUDIO_DIM; ++k) {
            accum[e][k] = 0.0f;
        }
    }

    for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
        const TSSound *sn = &env->sounds[s];
        if (!sn->active) continue;
        if (ts_sound_is_self_filtered(sn->kind) && sn->owner == (uint8_t)agent_idx) continue;
        float ttl_w = (sn->kind == TS_SOUND_CQB_RUSTLE)
            ? clampf((float)sn->ttl * (1.0f / (float)TS_CQB_RUSTLE_TTL), 0.25f, 1.0f)
            : clampf((float)sn->ttl * (1.0f / 16.0f), 0.15f, 1.0f);
        int kind = (sn->kind < 15u) ? (int)sn->kind : 0;
        float hr = ts_agent_hear_radius(env, agent_idx, sn->kind, sn->radius);
        if (legacy) {
            ts_accum_audio_source(tiles, a, ca, sa, sn->x, sn->y, hr, ttl_w, kind, -1.0f, accum);
        } else {
            float eff_r = 0.0f, occ = 0.0f;
            if (ts_acoustic_hear_check(tiles, flags, a->x, a->y, sn->x, sn->y,
                                       sn->kind, hr, &eff_r, &occ)) {
                ts_accum_audio_source(tiles, a, ca, sa, sn->x, sn->y, eff_r, ttl_w, kind, occ, accum);
            }
        }
    }

    if ((flags & TS_RULE_TEAM_COMMS) && env->bomb_beep_sound.active) {
        const TSSound *bs = &env->bomb_beep_sound;
        float ttl_w = clampf((float)bs->ttl * (1.0f / (float)TS_BOMB_BEEP_TTL), 0.25f, 1.0f);
        if (legacy) {
            ts_accum_audio_source(
                tiles, a, ca, sa, bs->x, bs->y, bs->radius, ttl_w, (int)TS_SOUND_BOMB_BEEP, -1.0f, accum
            );
        } else {
            float eff_r = 0.0f, occ = 0.0f;
            if (ts_acoustic_hear_check(tiles, flags, a->x, a->y, bs->x, bs->y,
                                       bs->kind, bs->radius, &eff_r, &occ)) {
                ts_accum_audio_source(
                    tiles, a, ca, sa, bs->x, bs->y, eff_r, ttl_w, (int)TS_SOUND_BOMB_BEEP, occ, accum
                );
            }
        }
    }
    if ((flags & TS_RULE_TEAM_COMMS) != 0u) {
        for (int tm = 0; tm < 2; ++tm) {
            const TSSound *vs = &env->comms.voice_sounds[tm];
            if (!vs->active || vs->owner == (uint8_t)agent_idx) continue;
            float ttl_w = clampf((float)vs->ttl * (1.0f / (float)TS_VOICE_SOUND_TTL), 0.25f, 1.0f);
            if (legacy) {
                ts_accum_audio_source(
                    tiles, a, ca, sa, vs->x, vs->y, vs->radius, ttl_w, (int)TS_SOUND_VOICE, -1.0f, accum
                );
            } else {
                float eff_r = 0.0f, occ = 0.0f;
                if (ts_acoustic_hear_check(tiles, flags, a->x, a->y, vs->x, vs->y,
                                           vs->kind, vs->radius, &eff_r, &occ)) {
                    ts_accum_audio_source(
                        tiles, a, ca, sa, vs->x, vs->y, eff_r, ttl_w, (int)TS_SOUND_VOICE, occ, accum
                    );
                }
            }
        }
    }

    /* Direct flashes[TS_MAX_FLASHES] scan for live HE terminal/post-bounce warning (steady 1.0f amplitude) */
    if (flags & TS_RULE_HE_GRENADES) {
        const float warn_r = TS_HE_WARN_RADIUS * env->spec.sound_range_mult;
        for (int f = 0; f < TS_MAX_FLASHES; ++f) {
            const TSFlash *fl = &env->flashes[f];
            if (!fl->active || fl->popped || fl->_pad != TS_CANISTER_HE) continue;
            if (fl->ttl > TS_HE_WARN_TICKS && fl->bounces >= 2u) continue;
            if (legacy) {
                ts_accum_audio_source(
                    tiles, a, ca, sa, fl->x, fl->y, warn_r, 1.0f, (int)TS_SOUND_HE_WARN, -1.0f, accum
                );
            } else {
                float eff_r = 0.0f, occ = 0.0f;
                if (ts_acoustic_hear_check(tiles, flags, a->x, a->y, fl->x, fl->y,
                                           (uint8_t)TS_SOUND_HE_WARN, warn_r, &eff_r, &occ)) {
                    ts_accum_audio_source(
                        tiles, a, ca, sa, fl->x, fl->y, eff_r, 1.0f, (int)TS_SOUND_HE_WARN, occ, accum
                    );
                }
            }
        }
    }

    const float inv_log_scale = 1.0f / log1pf(4.0f);
    for (int ear = 0; ear < TS_AUDIO_EARS; ++ear) {
        float *dst = &out_audio[ear * TS_AUDIO_DIM];
        for (int k = 0; k < TS_AUDIO_DIM; ++k) {
            dst[k] = log1pf(4.0f * accum[ear][k]) * inv_log_scale;
        }
    }
}

