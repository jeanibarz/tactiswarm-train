/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Tier 2A / Phase 4 Slice 4.1: Pre-Mutator Static Nav Compass & Critic Map Feats
 * ============================================================================ */

TS_HD static float raycast_move_tiles(
    const uint8_t *tiles,
    float x0, float y0,
    float dx, float dy,
    float max_dist,
    uint8_t *out_tile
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
    for (int iter = 0; iter < 32; ++iter) {
        if (side_x < side_y) {
            t = side_x;
            side_x += delta_x;
            map_x += step_x;
        } else {
            t = side_y;
            side_y += delta_y;
            map_y += step_y;
        }
        if (t >= max_dist) {
            break;
        }
        uint8_t tile = tile_at(tiles, map_x, map_y);
        if (tile_blocks_move(tile)) {
            if (out_tile) *out_tile = tile;
            return t;
        }
    }
    if (out_tile) *out_tile = TS_TILE_EMPTY;
    return max_dist;
}

/* Spatial R3: Deterministic swept-body (r = TS_AGENT_RADIUS = 0.65m) tile raycaster.
 * Exact Minkowski rounded-tile intersection with t=0 convex grazing-slide exemption
 * and deterministic tie priority: WALL/THIN_COVER/OOB (3) > DOOR (2) > LOW_COVER (1). */
TS_HD static inline int tile_nav_priority(uint8_t tile) {
    if (tile == TS_TILE_LOW_COVER) return 1;
    if (tile == TS_TILE_DOOR) return 2;
    return 3;
}

TS_HD static inline int ray_aabb_enter(
    float x0, float y0, float dx, float dy,
    float inv_dx, float inv_dy,
    float xmin, float xmax, float ymin, float ymax,
    float max_t, float *out_t
) {
    float tmin = 0.0f;
    float tmax = max_t;
    if (fabsf(dx) > 1e-7f) {
        float tx1 = (xmin - x0) * inv_dx;
        float tx2 = (xmax - x0) * inv_dx;
        float tlo = fminf(tx1, tx2);
        float thi = fmaxf(tx1, tx2);
        if (tlo > tmin) tmin = tlo;
        if (thi < tmax) tmax = thi;
        if (tmin > tmax) return 0;
    } else {
        if (x0 < xmin || x0 > xmax) return 0;
    }
    if (fabsf(dy) > 1e-7f) {
        float ty1 = (ymin - y0) * inv_dy;
        float ty2 = (ymax - y0) * inv_dy;
        float tlo = fminf(ty1, ty2);
        float thi = fmaxf(ty1, ty2);
        if (tlo > tmin) tmin = tlo;
        if (thi < tmax) tmax = thi;
        if (tmin > tmax) return 0;
    } else {
        if (y0 < ymin || y0 > ymax) return 0;
    }
    *out_t = tmin;
    return 1;
}

TS_HD static float intersect_ray_rounded_tile(
    float x0, float y0, float dx, float dy,
    float inv_dx, float inv_dy,
    int tx, int ty,
    float r, float r_sweep,
    float max_t,
    int smooth_graze
) {
    const float xmin = (float)tx;
    const float xmax = (float)(tx + 1);
    const float ymin = (float)ty;
    const float ymax = (float)(ty + 1);

    /* Convex distance at t=0: exempt grazing/retreating rays when touching or slightly overlapping.
     * Opt-in smooth_graze widens the exemption from 0.057 deg (-1e-3) to dot < -cos(60 deg)
     * (<= 30 deg into the wall plane / >= 60 deg from inward normal) so shallow slides stay open.
     * Note: applies tile-level exemption on flush walls/doors when tilted <= 30 deg into them. */
    float cx0 = clampf(x0, xmin, xmax);
    float cy0 = clampf(y0, ymin, ymax);
    float qx0 = x0 - cx0;
    float qy0 = y0 - cy0;
    float d2_0 = qx0 * qx0 + qy0 * qy0;
    if (d2_0 <= r * r) {
        if (d2_0 <= 1e-8f) {
            return 0.0f;
        }
        const float graze_thresh = smooth_graze ? (-0.5f * sqrtf(d2_0)) : (-1e-3f * r);
        if ((qx0 * dx + qy0 * dy) < graze_thresh) {
            return 0.0f;
        }
        return -1.0f;
    }

    float t_outer = 0.0f;
    if (!ray_aabb_enter(x0, y0, dx, dy, inv_dx, inv_dy,
                        xmin - r_sweep, xmax + r_sweep,
                        ymin - r_sweep, ymax + r_sweep,
                        max_t, &t_outer)) {
        return -1.0f;
    }

    float best = max_t + 1.0f;
    float t_hit = 0.0f;

    /* Horizontal expanded slab: [xmin, xmax] x [ymin - r_sweep, ymax + r_sweep] */
    if (ray_aabb_enter(x0, y0, dx, dy, inv_dx, inv_dy,
                       xmin, xmax, ymin - r_sweep, ymax + r_sweep,
                       max_t, &t_hit)) {
        if (t_hit < best) best = t_hit;
    }

    /* Vertical expanded slab: [xmin - r_sweep, xmax + r_sweep] x [ymin, ymax] */
    if (ray_aabb_enter(x0, y0, dx, dy, inv_dx, inv_dy,
                       xmin - r_sweep, xmax + r_sweep, ymin, ymax,
                       max_t, &t_hit)) {
        if (t_hit < best) best = t_hit;
    }

    /* Four rounded corners of radius r_sweep */
    const float rs2 = r_sweep * r_sweep;
    float cx_arr[4] = { xmin, xmax, xmin, xmax };
    float cy_arr[4] = { ymin, ymin, ymax, ymax };
    for (int c = 0; c < 4; ++c) {
        float ox = x0 - cx_arr[c];
        float oy = y0 - cy_arr[c];
        float b = ox * dx + oy * dy;
        if (b >= 0.0f) continue;
        float c_val = ox * ox + oy * oy - rs2;
        if (c_val <= 0.0f) {
            if (0.0f < best) best = 0.0f;
            continue;
        }
        float disc = b * b - c_val;
        if (disc >= 0.0f) {
            float tc = -b - sqrtf(disc);
            if (tc < 0.0f) tc = 0.0f;
            if (tc <= max_t && tc < best) {
                best = tc;
            }
        }
    }

    return (best <= max_t) ? best : -1.0f;
}

TS_HD static float raycast_swept_disk_tiles(
    const uint8_t *tiles,
    float x0, float y0,
    float dx, float dy,
    float max_dist,
    uint8_t *out_tile,
    int smooth_graze
) {
    const float r = TS_AGENT_RADIUS;
    const float r_sweep = TS_AGENT_RADIUS - 1e-3f;
    const float r_pad = TS_AGENT_RADIUS + 1e-3f;
    const float tie_eps = 1e-4f;

    float len2 = dx * dx + dy * dy;
    if (!(len2 >= 1e-12f) || !(max_dist > 0.0f) || !(x0 == x0) || !(y0 == y0)) {
        if (out_tile) *out_tile = TS_TILE_EMPTY;
        return (max_dist > 0.0f) ? max_dist : 0.0f;
    }

    float inv_dx = (fabsf(dx) > 1e-7f) ? (1.0f / dx) : 0.0f;
    float inv_dy = (fabsf(dy) > 1e-7f) ? (1.0f / dy) : 0.0f;

    float best_t = max_dist;
    uint8_t best_tile = TS_TILE_EMPTY;
    int best_prio = 0;

    if (fabsf(dx) >= fabsf(dy)) {
        int step_x = (dx >= 0.0f) ? 1 : -1;
        int tx_start = (step_x > 0) ? (int)floorf(x0 - r_pad) : (int)floorf(x0 + r_pad);
        int tx_end   = (step_x > 0) ? (int)floorf(x0 + max_dist * dx + r_pad)
                                    : (int)floorf(x0 + max_dist * dx - r_pad);
        for (int tx = tx_start; (step_x > 0) ? (tx <= tx_end) : (tx >= tx_end); tx += step_x) {
            float x_near = (step_x > 0) ? ((float)tx - r_pad) : ((float)(tx + 1) + r_pad);
            float x_far  = (step_x > 0) ? ((float)(tx + 1) + r_pad) : ((float)tx - r_pad);
            float t_lo = fmaxf(0.0f, (x_near - x0) * inv_dx);
            float t_cap = fminf(max_dist, best_t + tie_eps);
            if (t_lo > t_cap) break;
            float t_hi = fminf(t_cap, (x_far - x0) * inv_dx);
            if (t_hi >= t_lo) {
                float ya = y0 + t_lo * dy;
                float yb = y0 + t_hi * dy;
                int ty_min = (int)floorf(fminf(ya, yb) - r_pad);
                int ty_max = (int)floorf(fmaxf(ya, yb) + r_pad);
                for (int ty = ty_min; ty <= ty_max; ++ty) {
                    uint8_t tile = tile_at(tiles, tx, ty);
                    if (!tile_blocks_move(tile)) continue;
                    float cur_cap = fminf(max_dist, best_t + tie_eps);
                    float th = intersect_ray_rounded_tile(
                        x0, y0, dx, dy, inv_dx, inv_dy, tx, ty, r, r_sweep, cur_cap, smooth_graze
                    );
                    if (th >= 0.0f && th < max_dist) {
                        int prio = tile_nav_priority(tile);
                        if (th < best_t - tie_eps) {
                            best_t = th;
                            best_tile = tile;
                            best_prio = prio;
                        } else if (th <= best_t + tie_eps && prio > best_prio) {
                            if (th < best_t) best_t = th;
                            best_tile = tile;
                            best_prio = prio;
                        }
                    }
                }
            }
        }
    } else {
        int step_y = (dy >= 0.0f) ? 1 : -1;
        int ty_start = (step_y > 0) ? (int)floorf(y0 - r_pad) : (int)floorf(y0 + r_pad);
        int ty_end   = (step_y > 0) ? (int)floorf(y0 + max_dist * dy + r_pad)
                                    : (int)floorf(y0 + max_dist * dy - r_pad);
        for (int ty = ty_start; (step_y > 0) ? (ty <= ty_end) : (ty >= ty_end); ty += step_y) {
            float y_near = (step_y > 0) ? ((float)ty - r_pad) : ((float)(ty + 1) + r_pad);
            float y_far  = (step_y > 0) ? ((float)(ty + 1) + r_pad) : ((float)ty - r_pad);
            float t_lo = fmaxf(0.0f, (y_near - y0) * inv_dy);
            float t_cap = fminf(max_dist, best_t + tie_eps);
            if (t_lo > t_cap) break;
            float t_hi = fminf(t_cap, (y_far - y0) * inv_dy);
            if (t_hi >= t_lo) {
                float xa = x0 + t_lo * dx;
                float xb = x0 + t_hi * dx;
                int tx_min = (int)floorf(fminf(xa, xb) - r_pad);
                int tx_max = (int)floorf(fmaxf(xa, xb) + r_pad);
                for (int tx = tx_min; tx <= tx_max; ++tx) {
                    uint8_t tile = tile_at(tiles, tx, ty);
                    if (!tile_blocks_move(tile)) continue;
                    float cur_cap = fminf(max_dist, best_t + tie_eps);
                    float th = intersect_ray_rounded_tile(
                        x0, y0, dx, dy, inv_dx, inv_dy, tx, ty, r, r_sweep, cur_cap, smooth_graze
                    );
                    if (th >= 0.0f && th < max_dist) {
                        int prio = tile_nav_priority(tile);
                        if (th < best_t - tie_eps) {
                            best_t = th;
                            best_tile = tile;
                            best_prio = prio;
                        } else if (th <= best_t + tie_eps && prio > best_prio) {
                            if (th < best_t) best_t = th;
                            best_tile = tile;
                            best_prio = prio;
                        }
                    }
                }
            }
        }
    }

    if (out_tile) *out_tile = best_tile;
    return best_t;
}

#define TS_ALLY_SWEPT_R_COMB  (2.0f * TS_AGENT_RADIUS - 0.05f)
#define TS_ALLY_TACTILE_DIST2 4.0f
#define TS_ALLY_MAX_C_DIST    (8.0f + TS_ALLY_SWEPT_R_COMB)

TS_HD static inline float ray_ally_swept_hit(
    float x0, float y0,
    float dx, float dy,
    float ax, float ay,
    float r_comb,
    float max_t
) {
    float ox = x0 - ax;
    float oy = y0 - ay;
    float b = ox * dx + oy * dy;
    if (b >= 0.0f) return -1.0f;
    float c = ox * ox + oy * oy - r_comb * r_comb;
    if (c <= 0.0f) return 0.0f;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float t = -b - sqrtf(disc);
    return (t >= 0.0f && t < max_t) ? t : -1.0f;
}

TS_HD static inline uint32_t compute_honest_ally_nav_mask(
    const TSEnv *env,
    const uint8_t *live_tiles,
    int n_agents,
    int i,
    float ca,
    float sa,
    float eff_fov_cos,
    const float *eye_x,
    const float *eye_y
) {
    const TSAgent *a = &env->agents[i];
    const float eff_vr = compute_eff_vision_range(env, a);
    const float eff_vr2 = eff_vr * eff_vr;
    const float max_c2 = TS_ALLY_MAX_C_DIST * TS_ALLY_MAX_C_DIST;
    uint32_t mask = 0u;

    for (int j = 0; j < n_agents; ++j) {
        if (j == i) continue;
        const TSAgent *ally = &env->agents[j];
        if (!ally->alive || ally->team != a->team || ally->vault_ticks != 0u) continue;
        float cdx = ally->x - a->x;
        float cdy = ally->y - a->y;
        float cd2 = cdx * cdx + cdy * cdy;
        if (cd2 > max_c2) continue;

        int sensed = 0;
        if (cd2 <= TS_ALLY_TACTILE_DIST2) {
            sensed = 1;
        } else if (a->blind_ticks == 0u) {
            float edx = eye_x[j] - eye_x[i];
            float edy = eye_y[j] - eye_y[i];
            float ed2 = edx * edx + edy * edy;
            if (ed2 <= eff_vr2) {
                if (ed2 < 1e-6f) {
                    sensed = 1;
                } else if (((ca * edx + sa * edy) / sqrtf(ed2)) >= eff_fov_cos &&
                           has_los_tiles_z(env, live_tiles, eye_x[i], eye_y[i], ts_agent_sight_z(a),
                                           eye_x[j], eye_y[j], ts_agent_sight_z(ally), NULL, NULL)) {
                    sensed = 1;
                }
            }
        }
        if (sensed) {
            mask |= (1u << j);
        }
    }
    return mask;
}

TS_HD static void compute_bfs_descent_grad(
    const TSAgent *a, const uint8_t *bfs_map, uint8_t d_self,
    const uint8_t *bfs_tiles, int smooth_nav, float *out_gx, float *out_gy
) {
    *out_gx = 0.0f;
    *out_gy = 0.0f;
    if (d_self == 0u || d_self == TS_BFS_UNREACHABLE) return;

    int tx = (int)floorf(a->x);
    int ty = (int)floorf(a->y);
    if ((unsigned)tx >= TS_MAP_W || (unsigned)ty >= TS_MAP_H) return;
    if (bfs_map[ty * TS_MAP_W + tx] == TS_BFS_UNREACHABLE && a->vault_ticks > 0u) {
        tx = (int)floorf(a->vault_end_x);
        ty = (int)floorf(a->vault_end_y);
        if ((unsigned)tx >= TS_MAP_W || (unsigned)ty >= TS_MAP_H) return;
    }

    const int cur_idx = ty * TS_MAP_W + tx;
    const int cur_interior = (tx >= 1 && tx < TS_MAP_W - 1 && ty >= 1 && ty < TS_MAP_H - 1);
    const int check_pinch = (smooth_nav && bfs_tiles != NULL && cur_interior &&
                             !tile_blocks_bfs_doors_open(bfs_tiles[cur_idx]));

    TS_LOCAL_CONST int k_dx[8] = { 1, -1, 0, 0,  1,  1, -1, -1 };
    TS_LOCAL_CONST int k_dy[8] = { 0,  0, 1, -1, 1, -1,  1, -1 };
    TS_LOCAL_CONST float k_inv[8] = {
        1.0f, 1.0f, 1.0f, 1.0f,
        0.70710678f, 0.70710678f, 0.70710678f, 0.70710678f
    };

    float gx = 0.0f;
    float gy = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int nx = tx + k_dx[k];
        int ny = ty + k_dy[k];
        if ((unsigned)nx >= TS_MAP_W || (unsigned)ny >= TS_MAP_H) continue;
        if (smooth_nav && k >= 4 &&
            (bfs_map[ty * TS_MAP_W + nx] == TS_BFS_UNREACHABLE ||
             bfs_map[ny * TS_MAP_W + tx] == TS_BFS_UNREACHABLE)) {
            continue;
        }
        int nidx = ny * TS_MAP_W + nx;
        if (check_pinch && nx >= 1 && nx < TS_MAP_W - 1 && ny >= 1 && ny < TS_MAP_H - 1) {
            if (k < 4) {
                if (bfs_edge_pinched_idx(bfs_tiles, cur_idx, nidx, k_dx[k])) continue;
            } else {
                int fx_idx = ty * TS_MAP_W + nx;
                int fy_idx = ny * TS_MAP_W + tx;
                if (bfs_edge_pinched_idx(bfs_tiles, cur_idx, fx_idx, k_dx[k]) ||
                    bfs_edge_pinched_idx(bfs_tiles, cur_idx, fy_idx, 0) ||
                    bfs_edge_pinched_idx(bfs_tiles, fx_idx, nidx, 0) ||
                    bfs_edge_pinched_idx(bfs_tiles, fy_idx, nidx, k_dx[k])) {
                    continue;
                }
            }
        }
        uint8_t nd = bfs_map[nidx];
        if (nd < d_self) {
            float gain = (float)(d_self - nd) * k_inv[k];
            gx += (float)k_dx[k] * gain;
            gy += (float)k_dy[k] * gain;
        }
    }
    float norm = sqrtf(gx * gx + gy * gy);
    if (norm > 1e-6f) {
        float inv_n = 1.0f / norm;
        *out_gx = gx * inv_n;
        *out_gy = gy * inv_n;
    }
}

