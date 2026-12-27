/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * 2D Grid DDA Raycaster, Analytic Circle Intersections & LOS
 * ============================================================================ */

/* Fast Amanatides & Woo 2D DDA against WALL, THIN_COVER & DOOR tiles.
 * Returns hit distance in [0, max_dist]. Sets hit_tile (0 if no hit), normal & hit cell. */
TS_HD static inline float raycast_tiles_ex(
    const uint8_t *tiles,
    float x0, float y0,
    float dx, float dy,
    float max_dist,
    uint8_t *out_tile,
    float *out_nx, float *out_ny,
    int *out_mx, int *out_my
) {
    int map_x = (int)floorf(x0);
    int map_y = (int)floorf(y0);

    float delta_x = (fabsf(dx) > 1e-7f) ? fabsf(1.0f / dx) : 1e30f;
    float delta_y = (fabsf(dy) > 1e-7f) ? fabsf(1.0f / dy) : 1e30f;

    int step_x, step_y;
    float side_x, side_y;

    if (dx < 0.0f) {
        step_x = -1;
        side_x = (x0 - (float)map_x) * delta_x;
    } else {
        step_x = 1;
        side_x = ((float)(map_x + 1) - x0) * delta_x;
    }

    if (dy < 0.0f) {
        step_y = -1;
        side_y = (y0 - (float)map_y) * delta_y;
    } else {
        step_y = 1;
        side_y = ((float)(map_y + 1) - y0) * delta_y;
    }

    float t = 0.0f;
    int hit_side = 0;

    for (int iter = 0; iter < 280; ++iter) {
        if (side_x < side_y) {
            t = side_x;
            side_x += delta_x;
            map_x += step_x;
            hit_side = 0;
        } else {
            t = side_y;
            side_y += delta_y;
            map_y += step_y;
            hit_side = 1;
        }

        if (t >= max_dist) {
            break;
        }

        uint8_t tile = tile_at(tiles, map_x, map_y);
        if (tile_blocks_vision(tile)) {
            if (out_tile) *out_tile = tile;
            if (out_mx) *out_mx = map_x;
            if (out_my) *out_my = map_y;
            if (out_nx && out_ny) {
                if (hit_side == 0) {
                    *out_nx = (step_x > 0) ? -1.0f : 1.0f;
                    *out_ny = 0.0f;
                } else {
                    *out_nx = 0.0f;
                    *out_ny = (step_y > 0) ? -1.0f : 1.0f;
                }
            }
            return t;
        }
    }

    if (out_tile) *out_tile = TS_TILE_EMPTY;
    if (out_mx) *out_mx = -1;
    if (out_my) *out_my = -1;
    if (out_nx) *out_nx = 0.0f;
    if (out_ny) *out_ny = 0.0f;
    return max_dist;
}

TS_HD static inline float raycast_tiles(
    const uint8_t *tiles,
    float x0, float y0,
    float dx, float dy,
    float max_dist,
    uint8_t *out_tile,
    float *out_nx, float *out_ny
) {
    return raycast_tiles_ex(tiles, x0, y0, dx, dy, max_dist, out_tile, out_nx, out_ny, NULL, NULL);
}

/* ============================================================================
 * Frequency-Dependent Acoustic Wall & Door Occlusion (C99 == CUDA bit-exact)
 * Uses strictly IEEE-754 + - * / fabsf floorf sqrtf fminf fmaxf (no expf/powf).
 * ============================================================================ */

TS_HD static inline float ts_acoustic_tile_occ(uint8_t tile) {
    switch (tile) {
        case TS_TILE_WALL:       return 1.0f;
        case TS_TILE_DOOR:       return 0.7f;
        case TS_TILE_THIN_COVER: return 0.5f;
        default:                 return 0.0f;
    }
}

TS_HD static inline float ts_acoustic_kind_k(uint8_t sound_kind) {
    switch (sound_kind) {
        case TS_SOUND_HE_BLAST:     return 0.20f;
        case 4u:                    return 0.30f; /* door breach */
        case TS_SOUND_HE_WARN:      return 0.35f;
        case 1u:                    return 0.40f; /* gunshot */
        case 5u:                    return 0.50f; /* flash pop */
        case TS_SOUND_BOMB_BEEP:    return 0.55f;
        case 2u:                    return 0.70f; /* smoke pop/hiss */
        case TS_SOUND_SITE_CHANNEL: return 0.70f;
        case 0u:                    return 1.00f; /* sprint/crawl/vault/evade */
        case 6u:                    return 1.00f; /* radio callout */
        case TS_SOUND_VOICE:        return 1.00f;
        case TS_SOUND_MELEE:        return 1.30f;
        case TS_SOUND_CQB_RUSTLE:   return 1.50f;
        case 3u:                    return 1.60f; /* reload click */
        case TS_SOUND_WEAPON_DRAW:  return 1.80f;
        default:                    return 0.70f;
    }
}

TS_HD static inline float ts_acoustic_attenuation(float occ, uint8_t sound_kind) {
    if (occ <= 0.0f) return 1.0f;
    return 1.0f / (1.0f + ts_acoustic_kind_k(sound_kind) * occ);
}

/* Outlined DDA pass (issue #781): scalar-in / float-out with zero pointer
 * out-params, collapsing 410+ inlined acoustic flush blocks across
 * k_batch_observe, k_observe_single_env, k_batch_compute_audio_obs,
 * ts_update_k6_site_knowledge, and ts_comms_step_voice_net.
 * TS_NOINLINE is empty on C99 host builds, so CPU codegen is unchanged. */
TS_HD TS_NOINLINE static float ts_acoustic_occlusion_pass(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    float dist,
    float bail_occ
) {
    if (dist <= TS_ACOUSTIC_MIN_DIST) return 0.0f;

    float max_t = dist - TS_ACOUSTIC_STOP_SHORT;
    float inv_d = 1.0f / dist;
    float dx = (x1 - x0) * inv_d;
    float dy = (y1 - y0) * inv_d;

    int map_x = (int)floorf(x0);
    int map_y = (int)floorf(y0);
    if ((unsigned)map_x >= TS_MAP_W || (unsigned)map_y >= TS_MAP_H) {
        return TS_ACOUSTIC_MAX_OCC;
    }

    float delta_x = (fabsf(dx) > 1e-7f) ? fabsf(1.0f / dx) : 1e30f;
    float delta_y = (fabsf(dy) > 1e-7f) ? fabsf(1.0f / dy) : 1e30f;

    int step_x = (dx > 1e-7f) ? 1 : ((dx < -1e-7f) ? -1 : 0);
    int step_y = (dy > 1e-7f) ? 1 : ((dy < -1e-7f) ? -1 : 0);
    float side_x = (step_x > 0) ? ((float)(map_x + 1) - x0) * delta_x
                 : (step_x < 0) ? (x0 - (float)map_x) * delta_x : 1e30f;
    float side_y = (step_y > 0) ? ((float)(map_y + 1) - y0) * delta_y
                 : (step_y < 0) ? (y0 - (float)map_y) * delta_y : 1e30f;

    float occ = 0.0f;
    int run_active = 0;
    float run_max = 0.0f;
    float run_start_t = 0.0f;
    float t = 0.0f;

    for (int iter = 0; iter < 280; ++iter) {
        if (side_x < side_y) {
            t = side_x;
            side_x += delta_x;
            map_x += step_x;
        } else {
            t = side_y;
            side_y += delta_y;
            map_y += step_y;
        }

        if (t >= max_t) {
            break;
        }

        if ((unsigned)map_x >= TS_MAP_W || (unsigned)map_y >= TS_MAP_H) {
            return TS_ACOUSTIC_MAX_OCC;
        }

        float w = ts_acoustic_tile_occ(tiles[map_y * TS_MAP_W + map_x]);
        if (w > 0.0f) {
            if (!run_active) {
                run_active = 1;
                run_max = w;
                run_start_t = t;
            } else if (w > run_max) {
                run_max = w;
            }
            /* Exact lower bound: flushing this run adds >= run_max. */
            if (occ + run_max > bail_occ) {
                return fminf(occ + run_max, TS_ACOUSTIC_MAX_OCC);
            }
        } else if (run_active) {
            float run_len = fmaxf(0.0f, t - run_start_t);
            occ += run_max * (1.0f + 0.25f * fmaxf(0.0f, run_len - 1.0f));
            run_active = 0;
            if (occ >= TS_ACOUSTIC_MAX_OCC) return TS_ACOUSTIC_MAX_OCC;
            if (occ > bail_occ) return occ;
        }
    }

    if (run_active) {
        float run_len = fmaxf(0.0f, max_t - run_start_t);
        occ += run_max * (1.0f + 0.25f * fmaxf(0.0f, run_len - 1.0f));
    }
    return fminf(occ, TS_ACOUSTIC_MAX_OCC);
}

TS_HD static inline float ts_acoustic_occlusion_bail(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    float dist,
    float bail_occ
) {
    if (dist <= TS_ACOUSTIC_MIN_DIST) return 0.0f;
    /* Canonical endpoint ordering guarantees bit-exact symmetry occ(A,B)==occ(B,A) in 1 pass. */
    if (x1 < x0 || (x1 == x0 && y1 < y0)) {
        float tx = x0; x0 = x1; x1 = tx;
        float ty = y0; y0 = y1; y1 = ty;
    }
    return ts_acoustic_occlusion_pass(tiles, x0, y0, x1, y1, dist, bail_occ);
}

TS_HD static inline float ts_acoustic_occlusion(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    float dist
) {
    return ts_acoustic_occlusion_bail(tiles, x0, y0, x1, y1, dist, TS_ACOUSTIC_MAX_OCC);
}

TS_HD static inline int ts_acoustic_hear_check(
    const uint8_t *tiles,
    uint32_t rule_flags,
    float ax, float ay,
    float sx, float sy,
    uint8_t sound_kind,
    float base_r,
    float *out_eff_r,
    float *out_occ
) {
    float dx = sx - ax;
    float dy = sy - ay;
    float d2 = dx * dx + dy * dy;
    if (base_r <= 0.0f || d2 > base_r * base_r) {
        return 0;
    }
    if ((rule_flags & TS_RULE_LEGACY_ACOUSTICS) != 0u) {
        if (out_eff_r) *out_eff_r = base_r;
        if (out_occ) *out_occ = 0.0f;
        return 1;
    }
    float dist = sqrtf(d2);
    float k = ts_acoustic_kind_k(sound_kind);
    float occ_bail = TS_ACOUSTIC_MAX_OCC;
    if (dist > TS_ACOUSTIC_MIN_DIST && k > 0.0f) {
        float ratio = (base_r / dist) - 1.0f;
        occ_bail = fminf(TS_ACOUSTIC_MAX_OCC, (ratio / k) + 1e-4f);
    }
    float occ = ts_acoustic_occlusion_bail(tiles, ax, ay, sx, sy, dist, occ_bail);
    if (occ > occ_bail) {
        /* Guaranteed inaudible: verify lower bound strictly excludes dist. */
        float eff_lb = base_r * ts_acoustic_attenuation(occ, sound_kind);
        if (d2 > eff_lb * eff_lb) return 0;
        /* Ultra-rare float-edge fallback: finish exact untruncated trace. */
        occ = ts_acoustic_occlusion(tiles, ax, ay, sx, sy, dist);
    }
    float eff_r = base_r * ts_acoustic_attenuation(occ, sound_kind);
    if (d2 > eff_r * eff_r) return 0;
    if (out_eff_r) *out_eff_r = eff_r;
    if (out_occ) *out_occ = occ;
    return 1;
}

/* Analytic ray-circle intersection for unit direction (dx, dy).
 * Returns distance in [0, max_t) or -1.0f if no hit. */
TS_HD static inline float ray_circle_intersect(
    float x0, float y0, float dx, float dy,
    float cx, float cy, float r, float max_t,
    int inside_blocks
) {
    float ox = x0 - cx;
    float oy = y0 - cy;
    float c = ox * ox + oy * oy - r * r;
    if (c <= 0.0f) {
        return inside_blocks ? (0.4f < max_t ? 0.4f : max_t) : -1.0f;
    }
    float b = ox * dx + oy * dy;
    if (b >= 0.0f) return -1.0f;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float t = -b - sqrtf(disc);
    if (t >= 0.0f && t < max_t) return t;
    return -1.0f;
}

/* Analytic ray-circle hit for instant hitscan pellets (returns 0.0f if muzzle overlaps target). */
TS_HD static inline float ray_agent_hit(
    float x0, float y0, float dx, float dy,
    float cx, float cy, float r, float max_t
) {
    float ox = x0 - cx;
    float oy = y0 - cy;
    float c = ox * ox + oy * oy - r * r;
    if (c <= 0.0f) {
        return (0.0f < max_t) ? 0.0f : -1.0f;
    }
    float b = ox * dx + oy * dy;
    if (b >= 0.0f) return -1.0f;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float t = -b - sqrtf(disc);
    if (t >= 0.0f && t < max_t) return t;
    return -1.0f;
}

/* Optical-depth smoke chord cutoff along unit ray (ux, uy) over [0, max_t].
 * Merges overlapping smoke intervals so double-smoke overlap never blinds below max_depth,
 * while disjoint smoke chords still accumulate. Returns cutoff distance in [0, max_t]
 * or -1.0f when total merged optical depth stays within threshold. */
TS_HD static inline float ts_ray_smoke_cutoff_list(
    const TSEnv *env,
    const int *sm_idxs,
    int n_sm,
    float x0, float y0,
    float ux, float uy,
    float max_t,
    float max_depth,
    int strict_gt,
    int *out_sm_idx
) {
    if (max_t <= 0.0f || n_sm <= 0) return -1.0f;

    float t_enter[TS_MAX_SMOKES];
    float t_exit[TS_MAX_SMOKES];
    int sm_id[TS_MAX_SMOKES];
    int m = 0;

    /* Prevent CUDA cicc from unrolling O(TS_MAX_SMOKES^2) .local insertion sort
     * into every caller of has_los_z / can_see_agent_fast (issue #781). */
#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int i = 0; i < n_sm; ++i) {
        int s = sm_idxs ? sm_idxs[i] : i;
        const TSSmoke *sm = &env->smokes[s];
        if (!sm->active) continue;
        float cx = sm->x - x0;
        float cy = sm->y - y0;
        float perp = cx * uy - cy * ux;
        float disc = sm->radius * sm->radius - perp * perp;
        if (disc <= 0.0f) continue;
        float proj = cx * ux + cy * uy;
        float half = sqrtf(disc);
        float a = fmaxf(0.0f, proj - half);
        float b = fminf(max_t, proj + half);
        if (b > a && m < TS_MAX_SMOKES) {
            t_enter[m] = a;
            t_exit[m] = b;
            sm_id[m] = s;
            m++;
        }
    }

    if (m == 0) return -1.0f;
    if (m == 1) {
        float seg = t_exit[0] - t_enter[0];
        int hit = strict_gt ? (seg > max_depth) : (seg >= max_depth - 1e-5f);
        if (hit) {
            if (out_sm_idx) *out_sm_idx = sm_id[0];
            return fminf(max_t, t_enter[0] + max_depth);
        }
        return -1.0f;
    }

#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int k = 1; k < m; ++k) {
        float ke = t_enter[k];
        float kx = t_exit[k];
        int ks = sm_id[k];
        int j = k - 1;
#if defined(__CUDACC__)
        #pragma unroll 1
#endif
        while (j >= 0 && (t_enter[j] > ke || (t_enter[j] == ke && sm_id[j] > ks))) {
            t_enter[j + 1] = t_enter[j];
            t_exit[j + 1] = t_exit[j];
            sm_id[j + 1] = sm_id[j];
            --j;
        }
        t_enter[j + 1] = ke;
        t_exit[j + 1] = kx;
        sm_id[j + 1] = ks;
    }

    float cur_end = 0.0f;
    float accum = 0.0f;
#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int k = 0; k < m; ++k) {
        float eff_t0 = fmaxf(t_enter[k], cur_end);
        if (t_exit[k] <= eff_t0) continue;
        float seg = t_exit[k] - eff_t0;
        int hit = strict_gt ? (accum + seg > max_depth) : (accum + seg >= max_depth - 1e-5f);
        if (hit) {
            if (out_sm_idx) *out_sm_idx = sm_id[k];
            float t_hit = eff_t0 + fmaxf(0.0f, max_depth - accum);
            return (t_hit < max_t) ? t_hit : max_t;
        }
        accum += seg;
        cur_end = t_exit[k];
    }

    return -1.0f;
}

TS_HD static inline float ts_ray_smoke_cutoff(
    const TSEnv *env,
    float x0, float y0,
    float ux, float uy,
    float max_t,
    float max_depth,
    int strict_gt,
    int *out_sm_idx
) {
    return ts_ray_smoke_cutoff_list(
        env, NULL, TS_MAX_SMOKES, x0, y0, ux, uy, max_t, max_depth, strict_gt, out_sm_idx
    );
}

/* ============================================================================
 * Vertical line of sight and bore height over waist-high LOW_COVER
 * ============================================================================
 * The grid is 2D, but sightlines and shots have a height. Each agent has one sight height per
 * effective posture (its eye/head: where it looks from and the highest part an enemy can see or
 * hit), a weapon bore height TS_BORE_Z_OFFSET (0.08 m) below the eye for outgoing hitscan shots,
 * and LOW_COVER is TS_LOW_COVER_HEIGHT_M (0.90 m) tall. A 3D segment is blocked when, inside any
 * LOW_COVER cell it crosses, it runs below the cover top. The segment is linear, so its lowest
 * point inside a cell is at the cell entry or exit, and only those two heights are tested.
 *
 * Sightlines use eye height at both ends so vision stays strictly reciprocal (A sees B iff B sees
 * A). Outgoing bullets trace from bore height (1.52 m standing, 1.07 m crouched, 0.27 m prone) to
 * the target's head height: standing and crouched bores still clear 0.90 m cover against upright
 * targets, while a grazing sightline involving a prone end can clear the sandbag at eye height
 * yet bury the round in the cover ("head up to shoot").
 * TS_LOW_COVER_HEIGHT_M / TS_SIGHT_Z_* / TS_BORE_Z_* / TS_PRONE_MUZZLE_FLASH_Z are defined in
 * sim/tactiswarm_core.c so tests/test_mechanics_docs.py verifies them directly. */

/* Sight height of an agent from its effective posture. Dropping prone reads as crouched and
 * getting up reads as prone (ts_update_posture); a vaulting agent stands on top of the cover. */
TS_HD static inline float ts_agent_sight_z(const TSAgent *a) {
    if (a->vault_ticks > 0u) return TS_SIGHT_Z_STAND;
    if (a->crouched >= TS_POSTURE_PRONE) return TS_SIGHT_Z_PRONE;
    return a->crouched ? TS_SIGHT_Z_CROUCH : TS_SIGHT_Z_STAND;
}

/* Muzzle height for outgoing hitscan shots: TS_BORE_Z_OFFSET below sight height. */
TS_HD static inline float ts_agent_bore_z(const TSAgent *a) {
    if (a->vault_ticks > 0u) return TS_BORE_Z_STAND;
    if (a->crouched >= TS_POSTURE_PRONE) return TS_BORE_Z_PRONE;
    return a->crouched ? TS_BORE_Z_CROUCH : TS_BORE_Z_STAND;
}

/* 1 iff the 3D segment (x0, y0, z0) -> (x1, y1, z1) passes below the top of a LOW_COVER cell
 * it crosses. The start cell is tested from t = 0, so an agent on (vaulting over) a cover cell
 * is checked too; heights are compared with a small epsilon so a ray grazing the exact top
 * reads the same on CPU and GPU. When want_exit is 0, *out_t receives t_in (cell entry); when
 * non-zero, *out_t receives t_out (cell exit, used by the reverse pass to recover exact entry). */
TS_HD static int low_cover_occludes_dir(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    float *out_t,
    int want_exit
) {
    if (out_t) *out_t = 0.0f;
    const float h = TS_LOW_COVER_HEIGHT_M - TS_SIGHT_Z_EPS;
    if (z0 >= h && z1 >= h) return 0; /* both ends above the cover: the segment is too */

    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist2 = dx * dx + dy * dy;
    if (dist2 < 1e-8f) return 0;
    float dist = sqrtf(dist2);
    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;
    float dz_per_m = (z1 - z0) * inv_d;

    int map_x = (int)floorf(x0);
    int map_y = (int)floorf(y0);
    float delta_x = (fabsf(ux) > 1e-7f) ? fabsf(1.0f / ux) : 1e30f;
    float delta_y = (fabsf(uy) > 1e-7f) ? fabsf(1.0f / uy) : 1e30f;
    int step_x, step_y;
    float side_x, side_y;
    if (ux < 0.0f) {
        step_x = -1;
        side_x = (x0 - (float)map_x) * delta_x;
    } else {
        step_x = 1;
        side_x = ((float)(map_x + 1) - x0) * delta_x;
    }
    if (uy < 0.0f) {
        step_y = -1;
        side_y = (y0 - (float)map_y) * delta_y;
    } else {
        step_y = 1;
        side_y = ((float)(map_y + 1) - y0) * delta_y;
    }

    float t_in = 0.0f;
    for (int iter = 0; iter < 280; ++iter) {
        float t_out = fminf(fminf(side_x, side_y), dist);
        if (tile_at(tiles, map_x, map_y) == TS_TILE_LOW_COVER) {
            float z_in = z0 + dz_per_m * t_in;
            float z_out = z0 + dz_per_m * t_out;
            if (fminf(z_in, z_out) < h) {
                if (out_t) *out_t = want_exit ? t_out : t_in;
                return 1;
            }
        }
        if (t_out >= dist) break;
        t_in = t_out;
        if (side_x < side_y) {
            side_x += delta_x;
            map_x += step_x;
        } else {
            side_y += delta_y;
            map_y += step_y;
        }
    }
    return 0;
}

/* Symmetric occlusion test. A line through an exact cell corner visits different corner cells
 * depending on the direction of traversal, so the segment is walked both ways: A sees B iff B
 * sees A. *out_t (optional) is the distance from (x0, y0) to the occluding cell's entry face. */
TS_HD static int low_cover_occludes_z_ex(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    float *out_t
) {
    if (low_cover_occludes_dir(tiles, x0, y0, z0, x1, y1, z1, out_t, 0)) return 1;
    float t_rev_exit = 0.0f;
    if (low_cover_occludes_dir(tiles, x1, y1, z1, x0, y0, z0, &t_rev_exit, 1)) {
        if (out_t) {
            float dx = x1 - x0;
            float dy = y1 - y0;
            *out_t = fmaxf(0.0f, sqrtf(dx * dx + dy * dy) - t_rev_exit);
        }
        return 1;
    }
    return 0;
}

TS_HD static inline int low_cover_occludes_z(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1
) {
    return low_cover_occludes_z_ex(tiles, x0, y0, z0, x1, y1, z1, NULL);
}

/* #269 Items 5 + 6: Single-direction DDA pass for combined full-occlusion & partial-exposure
 * shadow height over LOW_COVER. Full occlusion matches low_cover_occludes_dir bit-for-bit;
 * partial-exposure skips zero-chord corner grazes (<= 1e-4 m) and exempts upright shooters
 * (orig_z0 >= TS_LOW_COVER_HEIGHT_M) shooting over their own cover (< TS_LOW_COVER_SHOOTER_R). */
TS_HD static void ts_low_cover_min_z_dir(
    const uint8_t *tiles,
    float ax, float ay, float za,
    float bx, float by, float zb,
    float orig_x0, float orig_y0, float orig_z0,
    float dist,
    int is_reverse,
    int check_occ,
    int allow_own_cover_exempt,
    float dist_prior,
    int *io_occ_hit,
    float *io_occ_t,
    int *io_has_shadow,
    float *io_z_min,
    float *io_best_t
) {
    const float H = TS_LOW_COVER_HEIGHT_M;
    const float h = H - TS_SIGHT_Z_EPS;
    const float min_shooter_d2 = TS_LOW_COVER_SHOOTER_R * TS_LOW_COVER_SHOOTER_R;

    float dx = bx - ax;
    float dy = by - ay;
    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;
    float dz_per_m = (zb - za) * inv_d;

    int map_x = (int)floorf(ax);
    int map_y = (int)floorf(ay);
    float delta_x = (fabsf(ux) > 1e-7f) ? fabsf(1.0f / ux) : 1e30f;
    float delta_y = (fabsf(uy) > 1e-7f) ? fabsf(1.0f / uy) : 1e30f;
    int step_x, step_y;
    float side_x, side_y;
    if (ux < 0.0f) {
        step_x = -1;
        side_x = (ax - (float)map_x) * delta_x;
    } else {
        step_x = 1;
        side_x = ((float)(map_x + 1) - ax) * delta_x;
    }
    if (uy < 0.0f) {
        step_y = -1;
        side_y = (ay - (float)map_y) * delta_y;
    } else {
        step_y = 1;
        side_y = ((float)(map_y + 1) - ay) * delta_y;
    }

    float t_in = 0.0f;
    for (int iter = 0; iter < 280; ++iter) {
        float t_out = fminf(fminf(side_x, side_y), dist);
        if (tile_at(tiles, map_x, map_y) == TS_TILE_LOW_COVER) {
            if (check_occ && !(*io_occ_hit)) {
                float z_in = za + dz_per_m * t_in;
                float z_out = za + dz_per_m * t_out;
                if (fminf(z_in, z_out) < h) {
                    *io_occ_hit = 1;
                    *io_occ_t = is_reverse ? fmaxf(0.0f, dist - t_out) : t_in;
                }
            }

            float t_fwd_in = is_reverse ? fmaxf(0.0f, dist - t_out) : t_in;
            float t_fwd_out = is_reverse ? fmaxf(0.0f, dist - t_in) : t_out;
            if ((t_fwd_out - t_fwd_in) > 1e-4f) {
                int exempt = 0;
                if (allow_own_cover_exempt && orig_z0 >= H) {
                    float cx = (float)map_x + 0.5f;
                    float cy = (float)map_y + 0.5f;
                    float dsx = cx - orig_x0;
                    float dsy = cy - orig_y0;
                    if (dsx * dsx + dsy * dsy < min_shooter_d2) {
                        exempt = 1;
                    }
                }
                if (!exempt) {
                    float full_dist = dist_prior + dist;
                    float u_in = dist_prior + t_fwd_in;
                    float u_out = dist_prior + t_fwd_out;
                    float z_cell;
                    if (orig_z0 < H) {
                        z_cell = (u_in <= 1e-12f) ? 1e9f : (orig_z0 + (H - orig_z0) * (full_dist / u_in));
                    } else {
                        z_cell = (u_out <= 1e-12f) ? 0.0f : (orig_z0 + (H - orig_z0) * (full_dist / u_out));
                    }
                    if (z_cell > 0.0f) {
                        if (!(*io_has_shadow) || z_cell > (*io_z_min) + 1e-5f) {
                            *io_has_shadow = 1;
                            *io_z_min = z_cell;
                            *io_best_t = t_fwd_in;
                        } else if (z_cell >= (*io_z_min) - 1e-5f) {
                            if (z_cell > *io_z_min) *io_z_min = z_cell;
                            if (t_fwd_in < *io_best_t) *io_best_t = t_fwd_in;
                        }
                    }
                }
            }
        }
        if (t_out >= dist) break;
        t_in = t_out;
        if (side_x < side_y) {
            side_x += delta_x;
            map_x += step_x;
        } else {
            side_y += delta_y;
            map_y += step_y;
        }
    }
}

/* #269 Items 5 + 6: Two-pass symmetric DDA returning lowest unoccluded height z_min at (x1, y1)
 * seen from (x0, y0, z0) over LOW_COVER. Optionally writes *out_occluded (bit-exact with
 * low_cover_occludes_z_ex to z_top) and *out_hit_t (distance to occluding or shadowing sandbag). */
TS_HD static float ts_low_cover_min_z_seg(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z_top,
    float *out_hit_t,
    int *out_occluded,
    int allow_own_cover_exempt,
    float dist_prior
) {
    if (out_hit_t) *out_hit_t = 0.0f;
    if (out_occluded) *out_occluded = 0;

    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist2 = dx * dx + dy * dy;
    if (dist2 < 1e-8f) return 0.0f;

    float dist = sqrtf(dist2);
    const float h = TS_LOW_COVER_HEIGHT_M - TS_SIGHT_Z_EPS;
    const int check_occ = (out_occluded != NULL) && (z0 < h || z_top < h);
    const float full_dist = dist_prior + dist;
    const float z_seg0 = (dist_prior > 0.0f)
        ? (z0 + (z_top - z0) * (dist_prior / full_dist))
        : z0;

    int occ_hit = 0;
    float occ_t = 0.0f;
    int has_shadow = 0;
    float z_min = 0.0f;
    float best_t = 0.0f;

    ts_low_cover_min_z_dir(
        tiles, x0, y0, z_seg0, x1, y1, z_top,
        x0, y0, z0, dist, 0, check_occ,
        allow_own_cover_exempt, dist_prior,
        &occ_hit, &occ_t, &has_shadow, &z_min, &best_t
    );
    ts_low_cover_min_z_dir(
        tiles, x1, y1, z_top, x0, y0, z_seg0,
        x0, y0, z0, dist, 1, check_occ,
        allow_own_cover_exempt, dist_prior,
        &occ_hit, &occ_t, &has_shadow, &z_min, &best_t
    );

    if (out_occluded) *out_occluded = occ_hit;
    if (out_hit_t) *out_hit_t = occ_hit ? occ_t : (has_shadow ? best_t : 0.0f);
    return z_min;
}

TS_HD static inline float ts_low_cover_min_z_ex(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z_top,
    float *out_hit_t,
    int *out_occluded
) {
    return ts_low_cover_min_z_seg(tiles, x0, y0, z0, x1, y1, z_top, out_hit_t, out_occluded, 1, 0.0f);
}

TS_HD static inline float ts_low_cover_min_z(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1
) {
    return ts_low_cover_min_z_ex(tiles, x0, y0, z0, x1, y1, TS_SIGHT_Z_OVERHEAD, NULL, NULL);
}

TS_HD static inline float ts_visible_aim_z(float z_min, float z_chest, float z_top) {
    if (z_min > z_top) return -1.0f;
    return fminf(fmaxf(z_min + TS_AIM_Z_MARGIN, z_chest), z_top);
}

TS_HD static inline float ts_cover_exposed_frac(float z_min, float z_top) {
    if (z_top <= 1e-6f) return 0.0f;
    float raw_f = clampf((z_top - z_min) / z_top, 0.0f, 1.0f);
    return (raw_f > (1.0f - TS_COVER_EXPOSED_MIN_OCCLUDE)) ? 1.0f : raw_f;
}

TS_HD static inline float ts_cover_hit_radius(float f) {
    return TS_COVER_HIT_R_MIN + (TS_AGENT_RADIUS - TS_COVER_HIT_R_MIN) * clampf(f, 0.0f, 1.0f);
}

TS_HD static inline float ts_cover_dmg_mult_realism(float f, uint8_t weapon) {
    f = clampf(f, 0.0f, 1.0f);
    if (f >= 1.0f) return 1.0f;
    float base = TS_COVER_DMG_BASE_MIN + (1.0f - TS_COVER_DMG_BASE_MIN) * f;
    float head_u = clampf((TS_COVER_HEAD_RAMP_F - f) / TS_COVER_HEAD_RAMP_F, 0.0f, 1.0f);
    float std_m = base * (1.0f + TS_COVER_HEAD_BOOST * head_u);
    if (weapon == TS_WEAPON_DMR) return 1.0f - TS_COVER_DMR_MITIGATION * (1.0f - std_m);
    return std_m;
}

typedef struct TSLosResult {
    int visible;
    int smoke_blocked;
    int blocking_smoke_idx;
} TSLosResult;

/* Outlined LOS check (issue #781): returning by value avoids pointer out-param
 * .local spills in callers while stopping cicc from cloning raycast_tiles,
 * low_cover_occludes_z, and ts_ray_smoke_cutoff_list's 144 B .local array across
 * every visibility/flash/HE/comms/step caller. TS_NOINLINE is empty on C99 host
 * builds, so CPU codegen is unchanged. */
TS_HD TS_NOINLINE static TSLosResult ts_has_los_tiles_z_impl(
    const TSEnv *env,
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1
) {
    TSLosResult res;
    res.visible = 0;
    res.smoke_blocked = 0;
    res.blocking_smoke_idx = -1;

    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1e-4f) {
        res.visible = 1;
        return res;
    }

    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;

    uint8_t ht = TS_TILE_EMPTY;
    float t_wall = raycast_tiles(tiles, x0, y0, ux, uy, dist, &ht, NULL, NULL);
    if (ht != TS_TILE_EMPTY && t_wall < dist - 1e-3f) {
        return res;
    }
    if (low_cover_occludes_z(tiles, x0, y0, z0, x1, y1, z1)) {
        return res;
    }

    if ((env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) != 0u) {
        int sm_idx = -1;
        if (ts_ray_smoke_cutoff(
                env, x0, y0, ux, uy, dist, TS_SMOKE_CQB_VIS_RANGE, 1, &sm_idx) >= 0.0f) {
            res.smoke_blocked = 1;
            res.blocking_smoke_idx = sm_idx;
            return res;
        }
        res.visible = 1;
        return res;
    }

    for (int s = 0; s < TS_MAX_SMOKES; ++s) {
        const TSSmoke *sm = &env->smokes[s];
        if (!sm->active) continue;
        float proj = (sm->x - x0) * ux + (sm->y - y0) * uy;
        proj = clampf(proj, 0.0f, dist);
        float px = x0 + proj * ux;
        float py = y0 + proj * uy;
        float ex = px - sm->x;
        float ey = py - sm->y;
        if (ex * ex + ey * ey <= sm->radius * sm->radius) {
            res.smoke_blocked = 1;
            res.blocking_smoke_idx = s;
            return res;
        }
    }

    res.visible = 1;
    return res;
}

/* Exact line-of-sight test between (x0, y0, z0) and (x1, y1, z1).
 * Walls, thin cover and doors block at any height; LOW_COVER blocks the segment when it runs
 * below the cover top (low_cover_occludes_z). Sets *smoke_blocked = 1 (and optionally
 * *blocking_smoke_idx) if solids are clear but an active smoke cloud breaks the sightline. */
TS_HD static inline int has_los_tiles_z(
    const TSEnv *env,
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    int *smoke_blocked,
    int *blocking_smoke_idx
) {
    TSLosResult res = ts_has_los_tiles_z_impl(env, tiles, x0, y0, z0, x1, y1, z1);
    if (smoke_blocked) *smoke_blocked = res.smoke_blocked;
    if (blocking_smoke_idx) *blocking_smoke_idx = res.blocking_smoke_idx;
    return res.visible;
}

/* Height-free sightline: walls, thin cover, doors and smoke only (LOW_COVER stays transparent). */
TS_HD static inline int has_los_tiles(
    const TSEnv *env,
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    int *smoke_blocked,
    int *blocking_smoke_idx
) {
    return has_los_tiles_z(env, tiles, x0, y0, TS_SIGHT_Z_OVERHEAD, x1, y1, TS_SIGHT_Z_OVERHEAD,
                           smoke_blocked, blocking_smoke_idx);
}

TS_HD static inline int has_los(
    const TSEnv *env,
    float x0, float y0,
    float x1, float y1,
    int *smoke_blocked,
    int *blocking_smoke_idx
) {
    return has_los_tiles(env, env->tiles, x0, y0, x1, y1, smoke_blocked, blocking_smoke_idx);
}

/* Sightline between two points at given heights over the live tiles. */
TS_HD static inline int has_los_z(
    const TSEnv *env,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    int *smoke_blocked,
    int *blocking_smoke_idx
) {
    return has_los_tiles_z(env, env->tiles, x0, y0, z0, x1, y1, z1, smoke_blocked, blocking_smoke_idx);
}

/* #269 Item 3: Firing a firearm while prone raises a muzzle-flash / dust plume above waist-high
 * LOW_COVER (TS_PRONE_MUZZLE_FLASH_Z = 1.05 m) visible in clear air for TS_PRONE_REVEAL_TICKS (4 t).
 * Walls, doors, thin cover, smoke, and a second prone observer tucked behind their own cover still block it. */
TS_HD static inline int ts_prone_muzzle_flash_visible(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *viewer,
    const TSAgent *target,
    float vx, float vy,
    float tx, float ty
) {
    if (ts_get_prone_reveal(target) == 0u) return 0;
    return has_los_tiles_z(
        env, tiles,
        vx, vy, ts_agent_sight_z(viewer),
        tx, ty, TS_PRONE_MUZZLE_FLASH_Z,
        NULL, NULL
    );
}

/* #269 Item 9 + post-fire cooldown: 1 when a living agent holds a stationary, non-firing prone
 * silhouette. Moving (crawling, sliding, diving, vaulting), rising from prone (posture shift), or
 * recent firearm shots (prone_reveal_ticks / prone_conceal_cd / muzzle_reveal) break concealment. */
TS_HD static inline int ts_is_prone_concealed(const TSAgent *target) {
    if (!target->alive) return 0;
    if (target->crouched < TS_POSTURE_PRONE) return 0;
    if (ts_posture_shift_ticks(target) != 0u) return 0;
    if (target->vault_ticks > 0u || target->evade_ticks > 0u) return 0;
    if (ts_get_prone_reveal(target) > 0u || ts_get_prone_conceal_cd(target) > 0u ||
        ts_get_muzzle_reveal(target) > 0u) {
        return 0;
    }
    if (target->vx * target->vx + target->vy * target->vy > TS_PRONE_CONCEAL_MAX_SPEED2) return 0;
    return 1;
}

TS_HD static inline int point_inside_smoke(const TSEnv *env, float x, float y) {
    for (int s = 0; s < TS_MAX_SMOKES; ++s) {
        const TSSmoke *sm = &env->smokes[s];
        if (!sm->active) continue;
        float dx = x - sm->x;
        float dy = y - sm->y;
        if (dx * dx + dy * dy <= sm->radius * sm->radius) return 1;
    }
    return 0;
}

/* Effective spotting range from viewer to target: shortens to 0.45x against a stationary,
 * non-firing enemy prone silhouette when bounded by a finite base vision range (< TS_DEFAULT_VISION_RANGE),
 * flash blindness, or inside-smoke fog; unblinded clear-air map-wide vision (including slew blur),
 * friendly IFF, and upright/moving/firing targets keep eff_vr with zero discontinuity. */
TS_HD static inline float ts_target_spot_range(
    const TSEnv *env,
    const TSAgent *viewer,
    const TSAgent *target,
    float eff_vr
) {
    if (env->spec.vision_range >= TS_DEFAULT_VISION_RANGE &&
        viewer->blind_ticks == 0u &&
        !((env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) != 0u &&
          point_inside_smoke(env, viewer->x, viewer->y))) {
        return eff_vr;
    }
    if (viewer->team != target->team && ts_is_prone_concealed(target)) {
        return eff_vr * TS_PRONE_CONCEAL_RANGE_MULT;
    }
    return eff_vr;
}

/* Pre-Era-5 tactical sight ceiling for quadratic flash recovery so lifting open-air vision_range
 * to TS_DEFAULT_VISION_RANGE (200 m) does not make flashes clear to 52-168 m inside the last 0.60 s. */
#define TS_BLIND_RECOVER_MAX_VR 26.0f

/* Quadratic blind vision recovery over the final 12 ticks (0.60 s) when realistic flash is active. */
TS_HD static inline float ts_blind_vision_range(const TSEnv *env, const TSAgent *a) {
    if (a->blind_ticks == 0u) return env->spec.vision_range;
    if ((env->spec.rule_flags & TS_RULE_LEGACY_FLASH) != 0u || a->blind_ticks >= TS_BLIND_RECOVER_TICKS) {
        return TS_BLIND_VISION_RANGE;
    }
    float t = (float)(TS_BLIND_RECOVER_TICKS - a->blind_ticks) * (1.0f / (float)TS_BLIND_RECOVER_TICKS);
    float base_vr = env->spec.vision_range;
    if (base_vr > TS_BLIND_RECOVER_MAX_VR) base_vr = TS_BLIND_RECOVER_MAX_VR;
    if (base_vr <= TS_BLIND_VISION_RANGE) return base_vr;
    return TS_BLIND_VISION_RANGE + (base_vr - TS_BLIND_VISION_RANGE) * (t * t);
}

/* Shared effective vision range (M2 slew blur, B4 inside-smoke 2.5m fog cap, blindness clamp)
 * used across all 4 vision paths: can_see_agent_fast, observe_env (CPU/CUDA), and ts_get_render_snapshot. */
TS_HD static inline float compute_eff_vision_range(const TSEnv *env, const TSAgent *a) {
    float vr = env->spec.vision_range;
    if (env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) {
        float excess = clampf((a->turn_bloom - TS_SLEW_BLUR_START_RAD) / TS_SLEW_BLUR_SPAN_RAD, 0.0f, 1.0f);
        vr *= (1.0f - TS_SLEW_BLUR_MAX_CUT * excess);
        float smk_cap = (env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS)
            ? TS_SMOKE_CQB_VIS_RANGE
            : TS_SMOKE_INTERIOR_VISION_RANGE;
        if (point_inside_smoke(env, a->x, a->y) && vr > smk_cap) {
            vr = smk_cap;
        }
    }
    float bvr = ts_blind_vision_range(env, a);
    if (a->blind_ticks > 0u && vr > bvr) {
        vr = bvr;
    }
    return vr;
}

TS_HD static inline int tile_is_solid_cover(uint8_t t) {
    return (t == TS_TILE_WALL || t == TS_TILE_THIN_COVER);
}

TS_HD static inline int lean_point_clear(const uint8_t *tiles, float x, float y) {
    const float m = 0.25f;
    if (x < 0.5f || x > (float)TS_MAP_W - 0.5f || y < 0.5f || y > (float)TS_MAP_H - 0.5f) {
        return 0;
    }
    if (tile_blocks_move(tile_at(tiles, (int)floorf(x), (int)floorf(y)))) return 0;
    if (tile_blocks_move(tile_at(tiles, (int)floorf(x - m), (int)floorf(y - m)))) return 0;
    if (tile_blocks_move(tile_at(tiles, (int)floorf(x + m), (int)floorf(y - m)))) return 0;
    if (tile_blocks_move(tile_at(tiles, (int)floorf(x - m), (int)floorf(y + m)))) return 0;
    if (tile_blocks_move(tile_at(tiles, (int)floorf(x + m), (int)floorf(y + m)))) return 0;
    return 1;
}

TS_HD static inline uint8_t agent_adjacent_to_solid_cover(const uint8_t *tiles, float x, float y) {
    int cx = (int)floorf(x);
    int cy = (int)floorf(y);
    const float max_d2 = TS_LOW_COVER_TARGET_R * TS_LOW_COVER_TARGET_R;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            uint8_t t = tile_at(tiles, cx + dx, cy + dy);
            if (tile_is_solid_cover(t)) {
                float tcx = (float)(cx + dx) + 0.5f;
                float tcy = (float)(cy + dy) + 0.5f;
                float ex = tcx - x;
                float ey = tcy - y;
                if (ex * ex + ey * ey <= max_d2) return 1u;
            }
        }
    }
    return 0u;
}

/* M8.2: Stateless reciprocal-LOS automatic wall-corner lean pose (0 bytes in TSAgent).
 * Returns out_lean_side = -1 (lean left), +1 (lean right), or 0 (not leaning).
 * Both outgoing vision/muzzle and incoming enemy LOS/hitscan use (lx, ly) so one-way
 * wall-glitches are mathematically impossible. */
typedef struct TSLeanPose {
    float lx;
    float ly;
    int lean_side;
} TSLeanPose;

/* Outlined slow path (issue #781): returning by value avoids pointer out-param
 * .local spills in callers (e.g. ag_hx[24]/ag_hy[24]/ag_lean[24] in hitscan)
 * while stopping cicc from cloning 8 raycast_tiles DDA loops per call site.
 * TS_NOINLINE is empty on C99 host builds, so CPU codegen is unchanged. */
TS_HD TS_NOINLINE static TSLeanPose ts_compute_lean_pose_impl(
    const uint8_t *tiles,
    float ax,
    float ay,
    float aim_rad
) {
    TSLeanPose res;
    res.lx = ax;
    res.ly = ay;
    res.lean_side = 0;

    float fx = ts_cosf(aim_rad);
    float fy = ts_sinf(aim_rad);
    float px = -fy;
    float py = fx;

#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int tuck_side = -1; tuck_side <= 1; tuck_side += 2) {
        float ts_f = (float)tuck_side;
        uint8_t ht_side = TS_TILE_EMPTY;
        float d_side = raycast_tiles(tiles, ax, ay, ts_f * px, ts_f * py, 1.05f, &ht_side, NULL, NULL);
        int side_sheltered = tile_is_solid_cover(ht_side);

        /* Forward ray from tucked shoulder must hit WALL/THIN_COVER within 1.5 m (1.05 m if freestanding pillar/jamb) */
        float sh_off = side_sheltered ? fminf(0.30f, fmaxf(0.0f, d_side - 0.05f)) : 0.30f;
        float sh_x = ax + ts_f * px * sh_off;
        float sh_y = ay + ts_f * py * sh_off;
        uint8_t ht_tuck_fwd = TS_TILE_EMPTY;
        float d_tuck_fwd = raycast_tiles(tiles, sh_x, sh_y, fx, fy, 1.5f, &ht_tuck_fwd, NULL, NULL);
        if (!tile_is_solid_cover(ht_tuck_fwd)) continue;
        if (!side_sheltered && d_tuck_fwd > 1.05f) continue;

        /* Opposite open shoulder must NOT be walled within 1.05 m */
        int opp_side = -tuck_side;
        float os_f = (float)opp_side;
        uint8_t ht_opp = TS_TILE_EMPTY;
        (void)raycast_tiles(tiles, ax, ay, os_f * px, os_f * py, 1.05f, &ht_opp, NULL, NULL);
        if (tile_is_solid_cover(ht_opp)) continue;

        float lx = ax + os_f * px * TS_LEAN_OFFSET;
        float ly = ay + os_f * py * TS_LEAN_OFFSET;
        if (!lean_point_clear(tiles, lx, ly)) continue;

        /* Require clear forward LOS >= 3.0 m from the exposed lean point */
        uint8_t ht_fwd = TS_TILE_EMPTY;
        float d_fwd = raycast_tiles(tiles, lx, ly, fx, fy, 3.0f, &ht_fwd, NULL, NULL);
        if (ht_fwd != TS_TILE_EMPTY && d_fwd < 3.0f - 1e-3f) continue;

        res.lx = lx;
        res.ly = ly;
        res.lean_side = opp_side;
        return res;
    }
    return res;
}

TS_HD static inline void compute_lean_pose_agent(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *a,
    float *out_lx,
    float *out_ly,
    int *out_lean_side
) {
    *out_lx = a->x;
    *out_ly = a->y;
    *out_lean_side = 0;

    /* M8 corner lean: TS_RULE_TACTICAL_REALISM, or TS_RULE_DYNAMIC_MOVEMENT on its own (RFC #188 §5.1). */
    if (!(env->spec.rule_flags & (TS_RULE_TACTICAL_REALISM | TS_RULE_DYNAMIC_MOVEMENT))) return;
    if (!a->alive || a->vault_ticks > 0u || a->blind_ticks > 0u || a->shield_up) return;
    if (a->crouched >= TS_POSTURE_PRONE || ts_posture_shift_ticks(a) != 0u) return; /* no corner-lean while prone */
    if (a->vx * a->vx + a->vy * a->vy > TS_LEAN_MAX_SPEED * TS_LEAN_MAX_SPEED) return;

    TSLeanPose res = ts_compute_lean_pose_impl(tiles, a->x, a->y, a->aim_rad);
    *out_lx = res.lx;
    *out_ly = res.ly;
    *out_lean_side = res.lean_side;
}

/* Phase R0: Lightweight per-agent posture flags matching TSRenderSnapshot.acrouched
 * (bit0=crouched or prone, bit1=lean_left, bit2=lean_right, bit3=prone, bit4=dropping prone or
 * getting up, bit5=prone firing muzzle-flash reveal active, bit6=stationary non-firing prone
 * distance concealment active; 0u for dead agents). */
TS_HD static inline uint8_t ts_agent_posture_flags(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *a
) {
    if (!a->alive) return 0u;
    float lx = a->x, ly = a->y;
    int lean_side = 0;
    compute_lean_pose_agent(env, tiles, a, &lx, &ly, &lean_side);
    return (uint8_t)((a->crouched ? 1u : 0u) |
                     (lean_side < 0 ? 2u : (lean_side > 0 ? 4u : 0u)) |
                     (a->crouched >= TS_POSTURE_PRONE ? 8u : 0u) |
                     (ts_posture_shift_ticks(a) != 0u ? 16u : 0u) |
                     (ts_get_prone_reveal(a) > 0u ? 32u : 0u) |
                     (ts_is_prone_concealed(a) ? 64u : 0u));
}

TS_HD static inline float compute_cover_obs(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *a,
    int lean_side
) {
    if (!(env->spec.rule_flags & (TS_RULE_TACTICAL_REALISM | TS_RULE_DYNAMIC_MOVEMENT))) {
        return a->crouched ? 1.0f : 0.0f;
    }
    if (a->crouched || lean_side != 0) return 1.0f;
    if (a->in_cover || agent_adjacent_to_solid_cover(tiles, a->x, a->y)) return 0.5f;
    return 0.0f;
}

/* Check if agent i has agent j in its FOV cone + effective vision range + clear LOS. */
TS_HD static inline int can_see_agent_fast(
    const TSEnv *env,
    int i, int j,
    float ca, float sa, float chf,
    int *out_smoke_blocked,
    int *out_smoke_idx
) {
    if (out_smoke_blocked) *out_smoke_blocked = 0;
    if (out_smoke_idx) *out_smoke_idx = -1;

    const TSAgent *a = &env->agents[i];
    const TSAgent *b = &env->agents[j];
    if (!a->alive || !b->alive) return 0;

    float ax, ay, bx, by;
    int la_side, lb_side;
    compute_lean_pose_agent(env, env->tiles, a, &ax, &ay, &la_side);
    compute_lean_pose_agent(env, env->tiles, b, &bx, &by, &lb_side);

    float dx = bx - ax;
    float dy = by - ay;
    float d2 = dx * dx + dy * dy;
    float vr = ts_target_spot_range(env, a, b, compute_eff_vision_range(env, a));
    if (d2 > vr * vr) return 0;
    if (d2 < 1e-6f) return 1;

    float inv_d = 1.0f / sqrtf(d2);
    float dot = ca * (dx * inv_d) + sa * (dy * inv_d);
    if (dot < chf) return 0;

    int sm_blk = 0;
    int sm_idx = -1;
    int vis = has_los_z(env, ax, ay, ts_agent_sight_z(a), bx, by, ts_agent_sight_z(b), &sm_blk, &sm_idx);
    if (!vis && (env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) &&
        sm_blk && ts_get_muzzle_reveal(b) > 0u) {
        /* B4: Firing inside/out of smoke reveals operator's muzzle flash through smoke for 4 ticks */
        vis = 1;
        sm_blk = 0;
        sm_idx = -1;
    }
    if (!vis && ts_prone_muzzle_flash_visible(env, env->tiles, a, b, ax, ay, bx, by)) {
        vis = 1;
        sm_blk = 0;
        sm_idx = -1;
    }
    if (out_smoke_blocked) *out_smoke_blocked = sm_blk;
    if (out_smoke_idx) *out_smoke_idx = sm_idx;
    return vis;
}

