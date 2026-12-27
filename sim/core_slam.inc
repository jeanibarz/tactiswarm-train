/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Spatial R4a: Deterministic Honest-View Geometric SLAM Ledger (16x16x3)
 * Shared TS_HD for C99 == CUDA
 * ============================================================================ */

TS_HD static inline int ts_popcount64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll(static_cast<unsigned long long>(x));
#else
    return __builtin_popcountll((unsigned long long)x);
#endif
}

TS_HD static inline void ts_slam_or_u64(uint64_t *dst, uint64_t bit) {
#ifdef __CUDACC__
    atomicOr(reinterpret_cast<unsigned long long *>(dst), static_cast<unsigned long long>(bit));
#else
    *dst |= bit;
#endif
}

TS_HD static inline int ts_slam_own_cell(const TSAgent *a, int dim) {
    const int cell_tiles = dim / 16;
    int tx = (int)floorf(a->x);
    int ty = (int)floorf(a->y);
    if (tx < 0) tx = 0;
    if (tx >= dim) tx = dim - 1;
    if (ty < 0) ty = 0;
    if (ty >= dim) ty = dim - 1;
    int gx = tx / cell_tiles;
    int gy = ty / cell_tiles;
    if (gx > 15) gx = 15;
    if (gy > 15) gy = 15;
    return (gy << 4) | gx;
}

TS_HD static inline void ts_slam_compute_ray_dirs(
    const TSEnv *env,
    const TSAgent *a,
    float *out_rdx,
    float *out_rdy
) {
    float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u];
    float fov_rad = clampf(fov_deg, 10.0f, 360.0f) * TS_DEG2RAD;
    float start_ang = a->aim_rad - 0.5f * fov_rad;
    float step_ang = fov_rad / (float)(TS_NUM_RAYS - 1);
    float rdx = ts_cosf(start_ang);
    float rdy = ts_sinf(start_ang);
    float step_c = ts_cosf(step_ang);
    float step_s = ts_sinf(step_ang);
    for (int r = 0; r < TS_NUM_RAYS; ++r) {
        out_rdx[r] = rdx;
        out_rdy[r] = rdy;
        float nrdx = rdx * step_c - rdy * step_s;
        float nrdy = rdx * step_s + rdy * step_c;
        rdx = nrdx;
        rdy = nrdy;
    }
}

TS_HD static inline void ts_slam_trace_ray(
    const TSEnv *env,
    const uint8_t *tiles,
    float eye_x,
    float eye_y,
    float rdx,
    float rdy,
    float eff_vr,
    uint64_t *clr_bits,
    uint64_t *wall_bits
) {
    const int dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    const int cell_tiles = dim / 16;

    float max_d = eff_vr;
    if ((env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) != 0u) {
        float ts_hit = ts_ray_smoke_cutoff(
            env, eye_x, eye_y, rdx, rdy, max_d, TS_SMOKE_CQB_VIS_RANGE, 0, NULL
        );
        if (ts_hit >= 0.0f && ts_hit < max_d) {
            max_d = ts_hit;
        }
    } else {
        for (int s = 0; s < TS_MAX_SMOKES; ++s) {
            const TSSmoke *sm = &env->smokes[s];
            if (!sm->active) continue;
            float ts_hit = ray_circle_intersect(eye_x, eye_y, rdx, rdy, sm->x, sm->y, sm->radius, max_d, 1);
            if (ts_hit >= 0.0f && ts_hit < max_d) {
                max_d = ts_hit;
            }
        }
    }

    int map_x = (int)floorf(eye_x);
    int map_y = (int)floorf(eye_y);

    if ((unsigned)map_x < (unsigned)dim && (unsigned)map_y < (unsigned)dim) {
        uint8_t t0 = tiles[map_y * TS_MAP_W + map_x];
        if (!tile_blocks_vision(t0)) {
            int gx0 = map_x / cell_tiles;
            int gy0 = map_y / cell_tiles;
            int lx0 = map_x % cell_tiles;
            int ly0 = map_y % cell_tiles;
            int c0 = (gy0 << 4) | gx0;
            uint64_t bit0 = 1ULL << (uint32_t)(ly0 * cell_tiles + lx0);
            ts_slam_or_u64(&clr_bits[c0], bit0);
        }
    }

    float delta_x = (fabsf(rdx) > 1e-7f) ? fabsf(1.0f / rdx) : 1e30f;
    float delta_y = (fabsf(rdy) > 1e-7f) ? fabsf(1.0f / rdy) : 1e30f;

    int step_x, step_y;
    float side_x, side_y;

    if (rdx < 0.0f) {
        step_x = -1;
        side_x = (eye_x - (float)map_x) * delta_x;
    } else {
        step_x = 1;
        side_x = ((float)(map_x + 1) - eye_x) * delta_x;
    }

    if (rdy < 0.0f) {
        step_y = -1;
        side_y = (eye_y - (float)map_y) * delta_y;
    } else {
        step_y = 1;
        side_y = ((float)(map_y + 1) - eye_y) * delta_y;
    }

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
        if (t >= max_d) {
            break;
        }
        if ((unsigned)map_x >= (unsigned)dim || (unsigned)map_y >= (unsigned)dim) {
            break;
        }
        uint8_t tile = tiles[map_y * TS_MAP_W + map_x];
        int gx = map_x / cell_tiles;
        int gy = map_y / cell_tiles;
        int lx = map_x % cell_tiles;
        int ly = map_y % cell_tiles;
        int c = (gy << 4) | gx;
        uint64_t bit = 1ULL << (uint32_t)(ly * cell_tiles + lx);
        if (tile_blocks_vision(tile)) {
            ts_slam_or_u64(&wall_bits[c], bit);
            break;
        } else {
            ts_slam_or_u64(&clr_bits[c], bit);
        }
    }
}

TS_HD static inline void ts_slam_update_cell(
    float *cell_ptr,
    int c,
    int own_c,
    int do_reset,
    uint64_t clr_mask,
    uint64_t wall_mask
) {
    float prev0 = do_reset ? 0.0f : cell_ptr[0];
    float prev1 = do_reset ? 0.0f : cell_ptr[1];
    float prev2 = do_reset ? 0.0f : cell_ptr[2];
    float cl_now = fminf(1.0f, 0.25f * (float)ts_popcount64(clr_mask));
    float w_now  = fminf(1.0f, 0.25f * (float)ts_popcount64(wall_mask));
    cell_ptr[0] = (c == own_c) ? 1.0f : (prev0 * TS_SLAM_DECAY_VISITED);
    cell_ptr[1] = fmaxf(prev1 * TS_SLAM_DECAY_CLEARED, cl_now);
    cell_ptr[2] = fmaxf(prev2, w_now);
}

#ifndef TS_CUDA_CORE_ONLY
int ts_compute_static_nav_cache(
    const TSEnv *env, uint8_t *out_static_tiles, uint8_t *out_dist_a, uint8_t *out_dist_b
) {
    if (!env) return -1;
    const int smooth_nav = ((env->spec.rule_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
    TSEnv tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.spec = env->spec;
    /* Strip dynamic/rule mutators so static geometry is strictly pre-mutator & honest-view,
     * preserving BALANCED_SPAWNS so static spawn pads match live spawn zones and CUDA parity. */
    tmp.spec.rule_flags = env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS;
    TSMapSpawns spawns;
    memset(&spawns, 0, sizeof(spawns));
    generate_map(&tmp, &spawns);

    if (out_static_tiles) {
        memcpy(out_static_tiles, tmp.tiles, TS_MAP_CELLS);
    }
    const int dim = ts_map_logical_dim(ts_resolve_map_id_impl(&tmp.spec));
    if (out_dist_a) {
        compute_single_site_bfs(tmp.tiles, dim, tmp.site_a_x, tmp.site_a_y, tmp.site_a_r, smooth_nav, out_dist_a);
    }
    if (out_dist_b) {
        compute_single_site_bfs(tmp.tiles, dim, tmp.site_b_x, tmp.site_b_y, tmp.site_b_r, smooth_nav, out_dist_b);
    }
    return 0;
}

void ts_batch_compute_static_nav_cache(
    const TSEnv *envs, int n_envs, const uint8_t *dirty_mask,
    uint8_t *out_static_tiles, uint8_t *out_dists
) {
    if (!envs || n_envs <= 0 || (!out_static_tiles && !out_dists)) return;

    TSActiveIndices active;
    ts_collect_active_indices(&active, n_envs, dirty_mask);
    if (active.count == 0) return;
    if (active.count < 0) {
        for (int e = 0; e < n_envs; ++e) {
            if (dirty_mask[e] != 0u) {
                uint8_t *st = out_static_tiles ? &out_static_tiles[(size_t)e * TS_MAP_CELLS] : NULL;
                uint8_t *da = out_dists ? &out_dists[(size_t)e * 2u * TS_MAP_CELLS] : NULL;
                uint8_t *db = out_dists ? (da + TS_MAP_CELLS) : NULL;
                ts_compute_static_nav_cache(&envs[e], st, da, db);
            }
        }
        return;
    }

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > active.count) nt = active.count;
    #pragma omp parallel for schedule(static) if (active.count >= TS_OMP_MIN_BFS && nt > 1) num_threads(nt)
#endif
    for (int i = 0; i < active.count; ++i) {
        int e = active.idx ? active.idx[i] : i;
        uint8_t *st = out_static_tiles ? &out_static_tiles[(size_t)e * TS_MAP_CELLS] : NULL;
        uint8_t *da = out_dists ? &out_dists[(size_t)e * 2u * TS_MAP_CELLS] : NULL;
        uint8_t *db = out_dists ? (da + TS_MAP_CELLS) : NULL;
        ts_compute_static_nav_cache(&envs[e], st, da, db);
    }

    ts_release_active_indices(&active);
}

void ts_batch_compute_rollout_extras(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *static_tiles,
    const uint8_t *site_bfs,
    float *out_nav_obs,
    float *out_critic_map,
    float *out_armed_geo_dist
) {
    if (!envs || !site_bfs || n_envs <= 0) return;
    if (out_nav_obs && !static_tiles) out_nav_obs = NULL;
    if (!out_nav_obs && !out_critic_map && !out_armed_geo_dist) return;

    const float max_clear = 8.0f;
    const float inv_clear = 1.0f / 8.0f;
    const float flag_dist = 4.0f;

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > n_envs) nt = n_envs;
    #pragma omp parallel for schedule(static) if (n_envs >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        const float dim_f = (float)ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
        const float lane_y1 = dim_f * (1.0f / 3.0f);
        const float lane_y2 = dim_f * (2.0f / 3.0f);
        const uint8_t *st = (out_nav_obs && static_tiles) ? &static_tiles[(size_t)e * TS_MAP_CELLS] : NULL;
        const uint8_t *bfs_a = &site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
        const uint8_t *bfs_b = bfs_a + TS_MAP_CELLS;
        const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
        const float inv_ts = 1.0f / (float)(env->spec.team_size > 0u ? env->spec.team_size : 1u);
        const uint8_t armed = env->armed_site;
        const int use_live_swept = ((env->spec.rule_flags & TS_RULE_LIVE_SWEPT_NAV) != 0u) ? 1 : 0;
        const int smooth_nav = ((env->spec.rule_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
        const int use_ally_swept = ((env->spec.rule_flags & (TS_RULE_LIVE_SWEPT_NAV | TS_RULE_SMOOTH_NAV)) ==
                                    (TS_RULE_LIVE_SWEPT_NAV | TS_RULE_SMOOTH_NAV)) ? 1 : 0;

        float *env_nav = out_nav_obs ? &out_nav_obs[(size_t)e * TS_MAX_AGENTS * TS_NAV_OBS_DIM] : NULL;
        float *env_cm = out_critic_map ? &out_critic_map[(size_t)e * TS_CRITIC_MAP_DIM] : NULL;
        float *env_geo = out_armed_geo_dist ? &out_armed_geo_dist[(size_t)e * TS_MAX_AGENTS] : NULL;

        if (env_cm) {
            memset(env_cm, 0, sizeof(float) * TS_CRITIC_MAP_DIM);
        }
        int lane_cnt[6] = { 0, 0, 0, 0, 0, 0 };

        if (!env_nav && !env_cm && env_geo && armed == 0u) {
            for (int i = 0; i < TS_MAX_AGENTS; ++i) {
                env_geo[i] = NAN;
            }
            continue;
        }

        float eye_x[TS_MAX_AGENTS];
        float eye_y[TS_MAX_AGENTS];
        int lean_sides[TS_MAX_AGENTS];
        if (env_nav) {
            for (int i = 0; i < n_agents; ++i) {
                const TSAgent *ag = &env->agents[i];
                if (!ag->alive) {
                    eye_x[i] = 0.0f;
                    eye_y[i] = 0.0f;
                    lean_sides[i] = 0;
                    continue;
                }
                float lx = ag->x, ly = ag->y;
                int ls = 0;
                compute_lean_pose_agent(env, env->tiles, ag, &lx, &ly, &ls);
                eye_x[i] = lx;
                eye_y[i] = ly;
                lean_sides[i] = ls;
            }
        }

        for (int i = 0; i < TS_MAX_AGENTS; ++i) {
            if (i >= n_agents || !env->agents[i].alive) {
                if (env_nav) {
                    memset(&env_nav[(size_t)i * TS_NAV_OBS_DIM], 0, sizeof(float) * TS_NAV_OBS_DIM);
                }
                if (env_geo) {
                    env_geo[i] = NAN;
                }
                continue;
            }
            const TSAgent *a = &env->agents[i];
            uint8_t da = sample_agent_bfs(a, bfs_a);
            uint8_t db = sample_agent_bfs(a, bfs_b);
            /* Reserve 1.0f strictly for TS_BFS_UNREACHABLE; keep da <= 63 bit-identical. */
            float da_n = (da == TS_BFS_UNREACHABLE) ? 1.0f : clampf((float)da * (1.0f / 64.0f), 0.0f, 63.0f / 64.0f);
            float db_n = (db == TS_BFS_UNREACHABLE) ? 1.0f : clampf((float)db * (1.0f / 64.0f), 0.0f, 63.0f / 64.0f);

            if (env_nav) {
                float *nav = &env_nav[(size_t)i * TS_NAV_OBS_DIM];
                float ca = ts_cosf(a->aim_rad);
                float sa = ts_sinf(a->aim_rad);
                float fov_deg = clampf(env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u], 10.0f, 360.0f);
                float eff_fov_cos = ts_cosf(0.5f * fov_deg * TS_DEG2RAD);
                uint32_t ally_mask = use_ally_swept
                    ? compute_honest_ally_nav_mask(env, env->tiles, n_agents, i, ca, sa, eff_fov_cos, eye_x, eye_y)
                    : 0u;
                for (int k = 0; k < 8; ++k) {
                    float rdx = ca * EGO_DIR_COS[k] - sa * EGO_DIR_SIN[k];
                    float rdy = sa * EGO_DIR_COS[k] + ca * EGO_DIR_SIN[k];
                    uint8_t ht = TS_TILE_EMPTY;
                    float dist;
                    if (use_live_swept) {
                        const uint8_t *ray_tiles = (a->blind_ticks == 0u && EGO_DIR_COS[k] >= eff_fov_cos)
                            ? env->tiles
                            : st;
                        dist = raycast_swept_disk_tiles(ray_tiles, a->x, a->y, rdx, rdy, max_clear, &ht);
                    } else {
                        dist = raycast_move_tiles(st, a->x, a->y, rdx, rdy, max_clear, &ht);
                    }
                    if (use_ally_swept && ally_mask != 0u) {
                        uint32_t m = ally_mask;
                        while (m != 0u) {
                            int j = __builtin_ctz(m);
                            m &= (m - 1u);
                            const TSAgent *ally = &env->agents[j];
                            float ta = ray_ally_swept_hit(
                                a->x, a->y, rdx, rdy, ally->x, ally->y, TS_ALLY_SWEPT_R_COMB, dist
                            );
                            if (ta >= 0.0f && ta < dist) {
                                dist = ta;
                                ht = TS_TILE_EMPTY;
                            }
                        }
                    }
                    nav[k] = clampf(dist * inv_clear, 0.0f, 1.0f);
                    if (dist <= flag_dist) {
                        nav[8 + k] = (ht == TS_TILE_LOW_COVER) ? 1.0f
                                   : ((ht == TS_TILE_DOOR) ? 0.5f : 0.0f);
                    } else {
                        nav[8 + k] = 0.0f;
                    }
                }
                float gx_a = 0.0f, gy_a = 0.0f;
                compute_bfs_descent_grad(a, bfs_a, da, st, smooth_nav, &gx_a, &gy_a);
                nav[16] = da_n;
                nav[17] = gx_a;
                nav[18] = gy_a;
                nav[19] = gx_a * ca + gy_a * sa;
                nav[20] = -gx_a * sa + gy_a * ca;

                float gx_b = 0.0f, gy_b = 0.0f;
                compute_bfs_descent_grad(a, bfs_b, db, st, smooth_nav, &gx_b, &gy_b);
                nav[21] = db_n;
                nav[22] = gx_b;
                nav[23] = gy_b;
                nav[24] = gx_b * ca + gy_b * sa;
                nav[25] = -gx_b * sa + gy_b * ca;

                nav[26] = a->crouched ? 1.0f : 0.0f;
                nav[27] = (float)lean_sides[i];
                ts_fill_k6_nav_obs(env, a, nav);
            }

            if (env_cm) {
                env_cm[2 * i + 0] = da_n;
                env_cm[2 * i + 1] = db_n;
                int lane = (a->y < lane_y1) ? 0 : ((a->y < lane_y2) ? 1 : 2);
                int team_off = (a->team == 0u) ? 0 : 3;
                lane_cnt[team_off + lane] += 1;
            }

            if (env_geo) {
                uint8_t dg = (armed == 1u) ? da : ((armed == 2u) ? db : TS_BFS_UNREACHABLE);
                env_geo[i] = (dg == TS_BFS_UNREACHABLE) ? NAN : ((float)dg * (1.0f / 64.0f));
            }
        }

        if (env_cm) {
            for (int k = 0; k < 6; ++k) {
                env_cm[48 + k] = (float)lane_cnt[k] * inv_ts;
            }
        }
    }
}

void ts_batch_compute_nav_obs(
    const TSEnv *envs, int n_envs,
    const uint8_t *static_tiles, const uint8_t *site_bfs,
    float *out_nav_obs
) {
    ts_batch_compute_rollout_extras(envs, n_envs, static_tiles, site_bfs, out_nav_obs, NULL, NULL);
}

void ts_batch_compute_critic_map_feats(
    const TSEnv *envs, int n_envs, const uint8_t *site_bfs, float *out_critic_map
) {
    ts_batch_compute_rollout_extras(envs, n_envs, NULL, site_bfs, NULL, out_critic_map, NULL);
}

void ts_batch_compute_multimodal_obs(
    const TSEnv *envs,
    int n_envs,
    float *out_vis,
    float *out_audio,
    const uint8_t *vis_agent_mask
) {
    if (!envs || n_envs <= 0) return;
    if (!out_vis && !out_audio) return;

    const size_t vis_agent_stride = (size_t)TS_VIS_H * TS_VIS_W * TS_VIS_C;
    const size_t vis_env_stride = (size_t)TS_MAX_AGENTS * vis_agent_stride;
    const size_t aud_agent_stride = (size_t)TS_AUDIO_EARS * TS_AUDIO_DIM;
    const size_t aud_env_stride = (size_t)TS_MAX_AGENTS * aud_agent_stride;

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > n_envs) nt = n_envs;
    #pragma omp parallel for schedule(static) if (n_envs >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;

        if (out_audio) {
            float *env_aud = &out_audio[(size_t)e * aud_env_stride];
            for (int i = 0; i < TS_MAX_AGENTS; ++i) {
                ts_compute_agent_audio_env(env, env->tiles, i, &env_aud[(size_t)i * aud_agent_stride]);
            }
        }

        if (out_vis) {
            float *env_vis = &out_vis[(size_t)e * vis_env_stride];
            const uint8_t *env_mask = vis_agent_mask ? &vis_agent_mask[(size_t)e * TS_MAX_AGENTS] : NULL;
            for (int i = 0; i < TS_MAX_AGENTS; ++i) {
                if (env_mask && !env_mask[i]) continue;
                float *dst = &env_vis[(size_t)i * vis_agent_stride];
                if (i >= n_agents || !env->agents[i].alive) {
                    memset(dst, 0, sizeof(float) * vis_agent_stride);
                    continue;
                }
                TSVisAgentCtx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ts_vis_prepare_agent(env, env->tiles, i, &ctx);
                if (!ctx.alive) {
                    memset(dst, 0, sizeof(float) * vis_agent_stride);
                    continue;
                }
                if (ctx.flash_alpha >= 0.9999f) {
                    for (size_t k = 0; k < vis_agent_stride; ++k) {
                        dst[k] = 1.0f;
                    }
                    continue;
                }
                for (int gy = 0; gy < TS_VIS_H; ++gy) {
                    for (int gx = 0; gx < TS_VIS_W; ++gx) {
                        ts_vis_eval_pixel(env->tiles, &ctx, gx, gy, &dst[ts_vis_patch_offset(gx, gy)]);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Spatial R4a: C99 Honest-View Geometric SLAM Ledger
 * ============================================================================ */

static void ts_update_slam_ledger_env(
    const TSEnv *env,
    int do_reset,
    float *env_slam
) {
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    const size_t agent_stride = (size_t)TS_SLAM_CELLS * TS_SLAM_CHANNELS;

    for (int i = 0; i < TS_MAX_AGENTS; ++i) {
        float *L = &env_slam[(size_t)i * agent_stride];
        if (i >= n_agents || !env->agents[i].alive) {
            memset(L, 0, sizeof(float) * agent_stride);
            continue;
        }

        const TSAgent *a = &env->agents[i];
        uint64_t clr_bits[TS_SLAM_CELLS];
        uint64_t wall_bits[TS_SLAM_CELLS];
        memset(clr_bits, 0, sizeof(clr_bits));
        memset(wall_bits, 0, sizeof(wall_bits));

        float eye_x = a->x;
        float eye_y = a->y;
        int lean_side = 0;
        compute_lean_pose_agent(env, env->tiles, a, &eye_x, &eye_y, &lean_side);
        float eff_vr = compute_eff_vision_range(env, a);
        int own_c = ts_slam_own_cell(a, ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec)));

        if (a->blind_ticks == 0u) {
            float rdx_arr[TS_NUM_RAYS];
            float rdy_arr[TS_NUM_RAYS];
            ts_slam_compute_ray_dirs(env, a, rdx_arr, rdy_arr);
            for (int r = 0; r < TS_NUM_RAYS; ++r) {
                ts_slam_trace_ray(
                    env, env->tiles, eye_x, eye_y,
                    rdx_arr[r], rdy_arr[r], eff_vr,
                    clr_bits, wall_bits
                );
            }
        }

        for (int c = 0; c < TS_SLAM_CELLS; ++c) {
            ts_slam_update_cell(&L[c * TS_SLAM_CHANNELS], c, own_c, do_reset, clr_bits[c], wall_bits[c]);
        }
    }
}

void ts_batch_update_slam_ledger(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *reset_mask,
    const uint8_t *active_mask,
    float *slam_ledger
) {
    if (!envs || !slam_ledger || n_envs <= 0) return;
    const size_t env_stride = (size_t)TS_MAX_AGENTS * TS_SLAM_CELLS * TS_SLAM_CHANNELS;

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > n_envs) nt = n_envs;
    #pragma omp parallel for schedule(static) if (n_envs >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int e = 0; e < n_envs; ++e) {
        if (active_mask != NULL && active_mask[e] == 0u) continue;
        int do_reset = (reset_mask != NULL && reset_mask[e] != 0u) ? 1 : 0;
        ts_update_slam_ledger_env(&envs[e], do_reset, &slam_ledger[(size_t)e * env_stride]);
    }
}

void ts_reset_slam_ledger_env(
    const TSEnv *envs,
    int env_idx,
    float *slam_ledger
) {
    if (!envs || !slam_ledger || env_idx < 0) return;
    const size_t env_stride = (size_t)TS_MAX_AGENTS * TS_SLAM_CELLS * TS_SLAM_CHANNELS;
    ts_update_slam_ledger_env(&envs[env_idx], 1, &slam_ledger[(size_t)env_idx * env_stride]);
}

static inline void ts_bilinear_stencil_sample_one(
    const float *g,
    int h_sz,
    int w_sz,
    int c_sz,
    const float *so,
    const float *fwd_flat,
    const float *lat_flat,
    int n_pts,
    int include_max,
    float dim_b,
    float *dst
) {
    const size_t hw = (size_t)h_sz * (size_t)w_sz;
    const float inv_hw = 1.0f / (float)hw;
    const float ego_x_m = so[0] * 64.0f;
    const float ego_y_m = so[1] * 64.0f;
    const float ca_raw = so[4];
    const float sa_raw = so[5];
    int head_ok = isfinite(ca_raw) && isfinite(sa_raw);
    float h_norm = head_ok ? hypotf(ca_raw, sa_raw) : 0.0f;
    head_ok = head_ok && isfinite(h_norm);
    if (!head_ok) {
        h_norm = 1.0f;
    } else if (h_norm < 1e-6f) {
        h_norm = 1e-6f;
    }
    const float ca = head_ok ? (ca_raw / h_norm) : 0.0f;
    const float sa = head_ok ? (sa_raw / h_norm) : 0.0f;

    for (int p = 0; p < n_pts; ++p) {
        const float fp = fwd_flat[p];
        const float lp = lat_flat[p];
        const float wx_n = (ego_x_m + (ca * fp - sa * lp)) / dim_b;
        const float wy_n = (ego_y_m + (sa * fp + ca * lp)) / dim_b;
        const float ix_raw = wx_n * (float)w_sz - 0.5f;
        const float iy_raw = wy_n * (float)h_sz - 0.5f;
        /* Clamp out-of-bounds/non-finite coords (and all points under non-finite heading)
         * before float->int to avoid UB and x0+1 overflow. */
        const float ix = (head_ok && isfinite(ix_raw)) ? clampf(ix_raw, -2.0f, (float)w_sz + 1.0f) : -2.0f;
        const float iy = (head_ok && isfinite(iy_raw)) ? clampf(iy_raw, -2.0f, (float)h_sz + 1.0f) : -2.0f;
        const int x0 = (int)floorf(ix);
        const int y0 = (int)floorf(iy);
        const int x1 = x0 + 1;
        const int y1 = y0 + 1;
        const float dx = ix - (float)x0;
        const float dy = iy - (float)y0;
        const float omx = 1.0f - dx;
        const float omy = 1.0f - dy;

        const int ok00 = (x0 >= 0 && x0 < w_sz && y0 >= 0 && y0 < h_sz);
        const int ok10 = (x1 >= 0 && x1 < w_sz && y0 >= 0 && y0 < h_sz);
        const int ok01 = (x0 >= 0 && x0 < w_sz && y1 >= 0 && y1 < h_sz);
        const int ok11 = (x1 >= 0 && x1 < w_sz && y1 >= 0 && y1 < h_sz);

        const float w00 = ok00 ? (omx * omy) : 0.0f;
        const float w10 = ok10 ? (dx * omy) : 0.0f;
        const float w01 = ok01 ? (omx * dy) : 0.0f;
        const float w11 = ok11 ? (dx * dy) : 0.0f;

        const float *p00 = ok00 ? &g[((size_t)y0 * (size_t)w_sz + (size_t)x0) * (size_t)c_sz] : NULL;
        const float *p10 = ok10 ? &g[((size_t)y0 * (size_t)w_sz + (size_t)x1) * (size_t)c_sz] : NULL;
        const float *p01 = ok01 ? &g[((size_t)y1 * (size_t)w_sz + (size_t)x0) * (size_t)c_sz] : NULL;
        const float *p11 = ok11 ? &g[((size_t)y1 * (size_t)w_sz + (size_t)x1) * (size_t)c_sz] : NULL;

        for (int c = 0; c < c_sz; ++c) {
            float v = 0.0f;
            if (p00) v += p00[c] * w00;
            if (p10) v += p10[c] * w10;
            if (p01) v += p01[c] * w01;
            if (p11) v += p11[c] * w11;
            dst[(size_t)c * (size_t)n_pts + (size_t)p] = v;
        }
    }

    float *mean_dst = &dst[(size_t)c_sz * (size_t)n_pts];
    float *max_dst = include_max ? &mean_dst[c_sz] : NULL;
    for (int c = 0; c < c_sz; ++c) {
        mean_dst[c] = 0.0f;
        if (max_dst) max_dst[c] = g[c];
    }
    for (size_t i = 0; i < hw; ++i) {
        const float *gc = &g[i * (size_t)c_sz];
        for (int c = 0; c < c_sz; ++c) {
            const float v = gc[c];
            mean_dst[c] += v;
            if (max_dst && v > max_dst[c]) max_dst[c] = v;
        }
    }
    for (int c = 0; c < c_sz; ++c) {
        mean_dst[c] *= inv_hw;
    }
}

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
) {
    if (!grid_bhwc || !self_obs || !fwd_flat || !lat_flat || !out_feats) return;
    if (bsz <= 0 || h_sz <= 0 || w_sz <= 0 || c_sz <= 0 || n_pts <= 0 || so_stride < 6) return;
    const size_t hw = (size_t)h_sz * (size_t)w_sz;
    const int out_stride = c_sz * n_pts + c_sz * (include_max ? 2 : 1);

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        const float raw_dim = env_dims ? env_dims[b] : 64.0f;
        const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
        const float *g = &grid_bhwc[(size_t)b * hw * (size_t)c_sz];
        float *dst = &out_feats[(size_t)b * (size_t)out_stride];
        ts_bilinear_stencil_sample_one(
            g, h_sz, w_sz, c_sz, so, fwd_flat, lat_flat, n_pts, include_max, dim_b, dst
        );
    }
}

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
) {
    if (!prev_mem || !wn_out || !gamma || !self_obs || !out_mem
        || bsz <= 0 || grid_size <= 0 || mem_dim <= 0 || so_stride < 9) {
        return;
    }
    const int n_cells = grid_size * grid_size;
    const size_t stride_b = (size_t)n_cells * (size_t)mem_dim;
    const float scale_pg = 64.0f * (float)grid_size;
    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *dst = &out_mem[(size_t)b * stride_b];
        if (!(so[8] > 0.5f)) {
            memset(dst, 0, stride_b * sizeof(float));
            continue;
        }
        const float *src = &prev_mem[(size_t)b * stride_b];
        for (int c = 0; c < n_cells; ++c) {
            const float *sc = &src[(size_t)c * (size_t)mem_dim];
            float *dc = &dst[(size_t)c * (size_t)mem_dim];
            for (int d = 0; d < mem_dim; ++d) {
                dc[d] = sc[d] * gamma[d];
            }
        }
        float fx;
        float fy;
        if (env_dims != NULL) {
            const float raw_dim = env_dims[b];
            const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
            fx = (so[0] * scale_pg) / dim_b;
            fy = (so[1] * scale_pg) / dim_b;
        } else {
            fx = so[0] * (float)grid_size;
            fy = so[1] * (float)grid_size;
        }
        int ex = 0;
        int ey = 0;
        if (isfinite(fx)) {
            if (fx < 0.0f) ex = 0;
            else if (fx >= (float)grid_size) ex = grid_size - 1;
            else ex = (int)floorf(fx);
        }
        if (isfinite(fy)) {
            if (fy < 0.0f) ey = 0;
            else if (fy >= (float)grid_size) ey = grid_size - 1;
            else ey = (int)floorf(fy);
        }
        const int cell = ey * grid_size + ex;
        const float *w_b = &wn_out[(size_t)b * (size_t)(2 * mem_dim)];
        const float *sc = &src[(size_t)cell * (size_t)mem_dim];
        float *dc = &dst[(size_t)cell * (size_t)mem_dim];
        for (int d = 0; d < mem_dim; ++d) {
            float gl = w_b[d];
            if (gl > 80.0f) gl = 80.0f; else if (gl < -80.0f) gl = -80.0f;
            float gt = 1.0f / (1.0f + expf(-gl));
            if (rho != 1.0f) {
                float gc = (gt > 1.0f - 1e-7f) ? (1.0f - 1e-7f) : gt;
                gt = -expm1f(rho * log1pf(-gc));
            }
            const float vt = tanhf(w_b[mem_dim + d]);
            dc[d] = (1.0f - gt) * sc[d] + gt * vt;
        }
    }
}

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
) {
    ts_spatial_mem_step_write_cpu_scaled(
        prev_mem,
        wn_out,
        gamma,
        self_obs,
        so_stride,
        bsz,
        grid_size,
        mem_dim,
        rho,
        out_mem,
        NULL
    );
}

static inline float ts_silu_f32(float x) {
    return (x <= -88.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

/* Safe in-place when out == x. */
static inline void ts_layernorm_f32(
    const float *x,
    const float *w,
    const float *b,
    int dim,
    float eps,
    float *out
) {
    const float inv_d = 1.0f / (float)dim;
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += x[i];
    mean *= inv_d;
    float var = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float diff = x[i] - mean;
        var += diff * diff;
    }
    var *= inv_d;
    const float inv_std = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = ((x[i] - mean) * inv_std) * w[i] + b[i];
    }
}

static inline float ts_softmax_norm_ent_f32(const float *lg, int k, float *out_p) {
    float m = lg[0];
    for (int i = 1; i < k; ++i) {
        if (lg[i] > m) m = lg[i];
    }
    float sum_e = 0.0f;
    for (int i = 0; i < k; ++i) sum_e += expf(lg[i] - m);
    const float lse = m + logf(sum_e);
    float ent = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float lp = lg[i] - lse;
        const float p = expf(lp);
        out_p[i] = p;
        ent -= p * lp;
    }
    ent /= logf((float)k);
    if (ent < 0.0f) ent = 0.0f;
    else if (ent > 1.0f) ent = 1.0f;
    return ent;
}

static inline float ts_sigmoid_norm_ent_f32(float x, float *out_p) {
    float p;
    if (x >= 0.0f) {
        p = 1.0f / (1.0f + expf(-x));
    } else {
        const float ex = expf(x);
        p = ex / (1.0f + ex);
    }
    if (p < 1e-6f) p = 1e-6f;
    else if (p > 1.0f - 1e-6f) p = 1.0f - 1e-6f;
    *out_p = p;
    float ent = -(p * logf(p) + (1.0f - p) * logf(1.0f - p)) / logf(2.0f);
    if (ent < 0.0f) ent = 0.0f;
    else if (ent > 1.0f) ent = 1.0f;
    return ent;
}

/* Deterministic 8-accumulator dot product: breaks serial FP32 add dependency chain
 * under -ffp-contract=off -fno-fast-math for ~4-6x faster tiny-batch GEMVs. */
static inline float ts_dot_f32_8(const float *a, const float *b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    int i = 0;
    for (; i + 7 < n; i += 8) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    float acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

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
) {
    if (!grid_bhwc || !self_obs || !fwd_flat || !lat_flat
        || !w0 || !b0 || !ln_w || !ln_b || !w1 || !out_actor) {
        return -1;
    }
    if (bsz <= 0 || h_sz <= 0 || w_sz <= 0 || c_sz <= 0 || n_pts <= 0
        || so_stride < 6 || read_in_dim <= 0 || read_in_dim > 512
        || hid_dim <= 0 || hid_dim > 128 || d_model <= 0) {
        return -1;
    }
    if (n_pts > 510 || c_sz > 512 / (n_pts + 2) || read_in_dim != c_sz * (n_pts + 2)) {
        return -1;
    }

    const size_t hw = (size_t)h_sz * (size_t)w_sz;
    float feat_buf[512];
    float hid_buf[128];
    float norm_buf[128];

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *out_b = &out_actor[(size_t)b * (size_t)d_model];
        if (so_stride > 8 && !(so[8] > 0.5f)) {
            memset(out_b, 0, (size_t)d_model * sizeof(float));
            continue;
        }
        const float raw_dim = env_dims ? env_dims[b] : 64.0f;
        const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
        const float *g = &grid_bhwc[(size_t)b * hw * (size_t)c_sz];
        ts_bilinear_stencil_sample_one(
            g, h_sz, w_sz, c_sz, so, fwd_flat, lat_flat, n_pts, 1, dim_b, feat_buf
        );
        for (int o = 0; o < hid_dim; ++o) {
            const float *w_row = &w0[(size_t)o * (size_t)read_in_dim];
            hid_buf[o] = b0[o] + ts_dot_f32_8(w_row, feat_buf, read_in_dim);
        }
        ts_layernorm_f32(hid_buf, ln_w, ln_b, hid_dim, ln_eps, norm_buf);
        for (int o = 0; o < hid_dim; ++o) norm_buf[o] = ts_silu_f32(norm_buf[o]);
        for (int d = 0; d < d_model; ++d) {
            const float *w_row = &w1[(size_t)d * (size_t)hid_dim];
            out_b[d] = ts_dot_f32_8(w_row, norm_buf, hid_dim);
        }
    }
    return 0;
}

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
) {
    if (!prev_mem || !h_t || !self_obs || !w0 || !b0 || !ln_w || !ln_b
        || !w1 || !b1 || !decay_logit || !out_mem) {
        return -1;
    }
    if (bsz <= 0 || grid_size <= 0 || grid_size > 64 || mem_dim <= 0 || mem_dim > 32
        || h_dim <= 0 || h_dim > 512 || (bsz > 1 && h_stride < h_dim) || h_stride < 0
        || hid_dim <= 0 || hid_dim > 128 || so_stride < 9
        || !isfinite(rho) || rho <= 0.0f) {
        return -1;
    }

    const size_t n_cells = (size_t)grid_size * (size_t)grid_size;
    const size_t stride_b = n_cells * (size_t)mem_dim;
    const float scale_pg = 64.0f * (float)grid_size;
    const int wn_dim = 2 * mem_dim;

    float gamma_buf[32];
    for (int d = 0; d < mem_dim; ++d) {
        float dl = decay_logit[d];
        if (dl > 80.0f) dl = 80.0f; else if (dl < -80.0f) dl = -80.0f;
        float gm = 1.0f / (1.0f + expf(-dl));
        if (rho != 1.0f) gm = powf(gm, rho);
        gamma_buf[d] = gm;
    }

    float hid_buf[128];
    float norm_buf[128];
    float wn_buf[64];

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *dst = &out_mem[(size_t)b * stride_b];
        if (!(so[8] > 0.5f)) {
            memset(dst, 0, stride_b * sizeof(float));
            continue;
        }
        const float *ht_b = &h_t[(size_t)b * (size_t)h_stride];
        for (int o = 0; o < hid_dim; ++o) {
            const float *w_row = &w0[(size_t)o * (size_t)h_dim];
            hid_buf[o] = b0[o] + ts_dot_f32_8(w_row, ht_b, h_dim);
        }
        ts_layernorm_f32(hid_buf, ln_w, ln_b, hid_dim, ln_eps, norm_buf);
        for (int o = 0; o < hid_dim; ++o) norm_buf[o] = ts_silu_f32(norm_buf[o]);
        for (int k = 0; k < wn_dim; ++k) {
            const float *w_row = &w1[(size_t)k * (size_t)hid_dim];
            wn_buf[k] = b1[k] + ts_dot_f32_8(w_row, norm_buf, hid_dim);
        }

        const float *src = &prev_mem[(size_t)b * stride_b];
        for (size_t c = 0; c < n_cells; ++c) {
            const float *sc = &src[c * (size_t)mem_dim];
            float *dc = &dst[c * (size_t)mem_dim];
            for (int d = 0; d < mem_dim; ++d) {
                dc[d] = sc[d] * gamma_buf[d];
            }
        }
        float fx;
        float fy;
        if (env_dims != NULL) {
            const float raw_dim = env_dims[b];
            const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
            fx = (so[0] * scale_pg) / dim_b;
            fy = (so[1] * scale_pg) / dim_b;
        } else {
            fx = so[0] * (float)grid_size;
            fy = so[1] * (float)grid_size;
        }
        int ex = 0;
        int ey = 0;
        if (isfinite(fx)) {
            if (fx < 0.0f) ex = 0;
            else if (fx >= (float)grid_size) ex = grid_size - 1;
            else ex = (int)floorf(fx);
        }
        if (isfinite(fy)) {
            if (fy < 0.0f) ey = 0;
            else if (fy >= (float)grid_size) ey = grid_size - 1;
            else ey = (int)floorf(fy);
        }
        const size_t cell = (size_t)ey * (size_t)grid_size + (size_t)ex;
        const float *sc = &src[cell * (size_t)mem_dim];
        float *dc = &dst[cell * (size_t)mem_dim];
        for (int d = 0; d < mem_dim; ++d) {
            float gl = wn_buf[d];
            if (gl > 80.0f) gl = 80.0f; else if (gl < -80.0f) gl = -80.0f;
            float gt = 1.0f / (1.0f + expf(-gl));
            if (rho != 1.0f) {
                float gc = (gt > 1.0f - 1e-7f) ? (1.0f - 1e-7f) : gt;
                gt = -expm1f(rho * log1pf(-gc));
            }
            const float vt = tanhf(wn_buf[mem_dim + d]);
            dc[d] = (1.0f - gt) * sc[d] + gt * vt;
        }
    }
    return 0;
}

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
) {
    if (!h_t || !z_opp || !z_team || !enc0_w || !enc0_b || !enc2_w || !enc2_b
        || !ln_w || !ln_b || !sm_w || !sm_b || !ei_w || !ei_b
        || !tc_w || !tc_b || !tw_w || !tw_b || !out_z_lat || !out_entropies) {
        return -1;
    }
    if (bsz <= 0 || h_dim <= 0 || opp_dim < 0 || team_dim < 0 || macro_dim < 0
        || hidden_dim <= 0 || hidden_dim > 256 || pyr_dim <= 0 || pyr_dim > 128) {
        return -1;
    }
    if (h_stride < 0 || opp_stride < 0 || team_stride < 0 || macro_stride < 0) {
        return -1;
    }
    if (bsz > 1) {
        if (h_stride < h_dim) return -1;
        if (opp_dim > 0 && opp_stride < opp_dim) return -1;
        if (team_dim > 0 && team_stride < team_dim) return -1;
        if (macro_dim > 0 && macro_stride < macro_dim) return -1;
    }
    if (macro_dim > 0 && !z_macro) return -1;
    if ((int64_t)h_dim + (int64_t)opp_dim + (int64_t)team_dim + (int64_t)macro_dim != (int64_t)in_dim) {
        return -1;
    }
    if (to_actor_w != NULL && (d_model <= 0 || out_actor_res == NULL)) {
        return -1;
    }

    const int off_opp = h_dim;
    const int off_team = off_opp + opp_dim;
    const int off_macro = off_team + team_dim;
    const int sum_dim = pyr_dim + 22;

    float hid_buf[256];
    float z_buf[128];
    float sum_buf[128 + 22];
    float logits[18];

    for (int b = 0; b < bsz; ++b) {
        const float *ht_b = &h_t[(size_t)b * (size_t)h_stride];
        const float *zo_b = (opp_dim > 0) ? &z_opp[(size_t)b * (size_t)opp_stride] : NULL;
        const float *zt_b = (team_dim > 0) ? &z_team[(size_t)b * (size_t)team_stride] : NULL;
        const float *zm_b = (macro_dim > 0) ? &z_macro[(size_t)b * (size_t)macro_stride] : NULL;

        for (int o = 0; o < hidden_dim; ++o) {
            const float *w_row = &enc0_w[(size_t)o * (size_t)in_dim];
            float acc = enc0_b[o] + ts_dot_f32_8(w_row, ht_b, h_dim);
            if (opp_dim > 0) {
                acc += ts_dot_f32_8(w_row + off_opp, zo_b, opp_dim);
            }
            if (team_dim > 0) {
                acc += ts_dot_f32_8(w_row + off_team, zt_b, team_dim);
            }
            if (macro_dim > 0) {
                acc += ts_dot_f32_8(w_row + off_macro, zm_b, macro_dim);
            }
            hid_buf[o] = ts_silu_f32(acc);
        }

        for (int o = 0; o < pyr_dim; ++o) {
            const float *w_row = &enc2_w[(size_t)o * (size_t)hidden_dim];
            z_buf[o] = enc2_b[o] + ts_dot_f32_8(w_row, hid_buf, hidden_dim);
        }
        ts_layernorm_f32(z_buf, ln_w, ln_b, pyr_dim, ln_eps, z_buf);
        for (int o = 0; o < pyr_dim; ++o) z_buf[o] = ts_silu_f32(z_buf[o]);
        memcpy(&out_z_lat[(size_t)b * (size_t)pyr_dim], z_buf, (size_t)pyr_dim * sizeof(float));

        for (int k = 0; k < 3; ++k) {
            logits[k] = sm_b[k] + ts_dot_f32_8(&sm_w[(size_t)k * (size_t)pyr_dim], z_buf, pyr_dim);
        }
        for (int k = 0; k < 7; ++k) {
            logits[3 + k] = ei_b[k] + ts_dot_f32_8(&ei_w[(size_t)k * (size_t)pyr_dim], z_buf, pyr_dim);
        }
        for (int k = 0; k < 7; ++k) {
            logits[10 + k] = tc_b[k] + ts_dot_f32_8(&tc_w[(size_t)k * (size_t)pyr_dim], z_buf, pyr_dim);
        }
        logits[17] = tw_b[0] + ts_dot_f32_8(tw_w, z_buf, pyr_dim);

        memcpy(sum_buf, z_buf, (size_t)pyr_dim * sizeof(float));
        float *p_cur = sum_buf + pyr_dim;
        const float sm_h = ts_softmax_norm_ent_f32(&logits[0], 3, p_cur);
        p_cur[3] = sm_h;
        p_cur += 4;
        const float ei_h = ts_softmax_norm_ent_f32(&logits[3], 7, p_cur);
        p_cur[7] = ei_h;
        p_cur += 8;
        const float tc_h = ts_softmax_norm_ent_f32(&logits[10], 7, p_cur);
        p_cur[7] = tc_h;
        p_cur += 8;
        float tw_p = 0.0f;
        const float tw_h = ts_sigmoid_norm_ent_f32(logits[17], &tw_p);
        p_cur[0] = tw_p;
        p_cur[1] = tw_h;

        float *ent_b = &out_entropies[(size_t)b * 4u];
        ent_b[0] = sm_h;
        ent_b[1] = ei_h;
        ent_b[2] = tc_h;
        ent_b[3] = tw_h;

        if (out_summary != NULL) {
            memcpy(&out_summary[(size_t)b * (size_t)sum_dim], sum_buf, (size_t)sum_dim * sizeof(float));
        }
        if (to_actor_w != NULL && out_actor_res != NULL) {
            float *ar_b = &out_actor_res[(size_t)b * (size_t)d_model];
            for (int d = 0; d < d_model; ++d) {
                const float *w_row = &to_actor_w[(size_t)d * (size_t)sum_dim];
                ar_b[d] = ts_dot_f32_8(w_row, sum_buf, sum_dim);
            }
        }
    }
    return 0;
}

int ts_revisit_mem_step_write_cpu(
    const float *prev_mem,
    const float *self_obs,
    int so_stride,
    const float *prev_act,
    int pa_stride,
    const uint8_t *has_prev,
    const float *prev_xy,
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
    float *out_mem
) {
    if (!prev_mem || !self_obs || !base_gamma || !base_alpha || !out_mem) {
        return -1;
    }
    if (bsz <= 0 || grid_size <= 0 || grid_size > 64 || mem_dim != 5 || so_stride < 9
        || !isfinite(rho) || rho <= 0.0f) {
        return -1;
    }
    if (rc_rows != 0 && rc_rows != 1 && rc_rows != bsz) {
        return -1;
    }
    if ((rule_card != NULL && rc_rows > 0 && rc_stride < 0)
        || (prev_act != NULL && pa_stride < 0)) {
        return -1;
    }

    float gm[5];
    float al[3];
    for (int d = 0; d < 5; ++d) {
        if (!isfinite(base_gamma[d]) || base_gamma[d] < 0.0f) return -1;
        gm[d] = (rho != 1.0f) ? powf(base_gamma[d], rho) : base_gamma[d];
    }
    for (int k = 0; k < 3; ++k) {
        if (!isfinite(base_alpha[k])) return -1;
        if (rho != 1.0f) {
            float ac = base_alpha[k];
            if (ac < 0.0f) ac = 0.0f;
            else if (ac > 1.0f - 1e-7f) ac = 1.0f - 1e-7f;
            al[k] = -expm1f(rho * log1pf(-ac));
        } else {
            al[k] = base_alpha[k];
        }
    }

    const float gm0 = gm[0], gm1 = gm[1], gm2 = gm[2], gm3 = gm[3], gm4 = gm[4];
    const float a_v0 = al[0], a_v1 = al[1], a_sl_base = al[2];
    const float om_v0 = 1.0f - a_v0;
    const float om_v1 = 1.0f - a_v1;
    const float grid_f = (float)grid_size;
    const float scale_pg = 64.0f * grid_f;
    const size_t n_cells = (size_t)grid_size * (size_t)grid_size;
    const size_t stride_b = n_cells * 5u;
    const int slip_eligible = (prev_act != NULL && prev_xy != NULL && pa_stride >= 9);
    const int has_rc = (rule_card != NULL && rc_rows > 0 && rc_stride > 7);
    const int rc_single = (rc_rows == 1);
    const float sin_sign = ego_move_frame ? 1.0f : -1.0f;

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *dst = &out_mem[(size_t)b * stride_b];
        if (!(so[8] > 0.5f)) {
            memset(dst, 0, stride_b * sizeof(float));
            continue;
        }
        const float *src = &prev_mem[(size_t)b * stride_b];
        for (size_t c = 0; c < n_cells; ++c) {
            const float *sc = &src[c * 5u];
            float *dc = &dst[c * 5u];
            dc[0] = sc[0] * gm0;
            dc[1] = sc[1] * gm1;
            dc[2] = sc[2] * gm2;
            dc[3] = sc[3] * gm3;
            dc[4] = sc[4] * gm4;
        }

        float fx, fy;
        if (env_dims != NULL) {
            const float raw_dim = env_dims[b];
            const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
            fx = (so[0] * scale_pg) / dim_b;
            fy = (so[1] * scale_pg) / dim_b;
        } else {
            fx = so[0] * grid_f;
            fy = so[1] * grid_f;
        }
        int ex = 0;
        int ey = 0;
        if (isfinite(fx)) {
            if (fx < 0.0f) ex = 0;
            else if (fx >= grid_f) ex = grid_size - 1;
            else ex = (int)floorf(fx);
        }
        if (isfinite(fy)) {
            if (fy < 0.0f) ey = 0;
            else if (fy >= grid_f) ey = grid_size - 1;
            else ey = (int)floorf(fy);
        }
        float *dc = &dst[((size_t)ey * (size_t)grid_size + (size_t)ex) * 5u];
        dc[0] = om_v0 * dc[0] + a_v0;
        dc[1] = om_v1 * dc[1] + a_v1;

        if (!slip_eligible) continue;
        if (has_prev != NULL && has_prev[b] == 0u) continue;
        if (so_stride > 37 && !(so[37] <= 0.5f)) continue;
        if (so_stride > 56 && !(so[56] <= 1e-4f)) continue;
        if (has_rc && !(rule_card[(size_t)(rc_single ? 0 : b) * (size_t)rc_stride + 7u] <= 1e-4f)) {
            continue;
        }

        const float *pa_b = &prev_act[(size_t)b * (size_t)pa_stride];
        float wm = 0.0f;
        float c0 = 0.0f;
        float c1 = 0.0f;
        int pa_bad = 0;
        for (int k = 0; k < 8; ++k) {
            const float v = pa_b[1 + k];
            if (!isfinite(v)) {
                pa_bad = 1;
                break;
            }
            if (v != 0.0f) {
                wm += v;
                c0 += v * EGO_DIR_COS[k];
                c1 += v * (EGO_DIR_SIN[k] * sin_sign);
            }
        }
        if (pa_bad || !(wm > 0.0f) || !isfinite(wm) || !isfinite(c0) || !isfinite(c1)) continue;
        if (wm > 1.0f) wm = 1.0f;

        const float *pxy_b = &prev_xy[(size_t)b * 2u];
        const float vx = (so[0] * 64.0f - pxy_b[0]) * 20.0f;
        const float vy = (so[1] * 64.0f - pxy_b[1]) * 20.0f;
        const float spd = hypotf(vx, vy);
        if (!isfinite(vx) || !isfinite(vy) || !isfinite(spd)) continue;
        float sm = 1.0f - spd * (1.0f / 2.2f);
        if (!(sm > 0.0f)) continue;
        if (sm > 1.0f) sm = 1.0f;
        sm *= wm;

        float cmd_wx;
        float cmd_wy;
        if (ego_move_frame) {
            const float ca_raw = so[4];
            const float sa_raw = so[5];
            const float hn_raw = hypotf(ca_raw, sa_raw);
            if (!isfinite(ca_raw) || !isfinite(sa_raw) || !isfinite(hn_raw)) continue;
            const float hn = (hn_raw < 1e-6f) ? 1e-6f : hn_raw;
            const float ca = ca_raw / hn;
            const float sa = sa_raw / hn;
            cmd_wx = (c0 * ca - c1 * sa) * wm;
            cmd_wy = (c0 * sa + c1 * ca) * wm;
        } else {
            cmd_wx = c0 * wm;
            cmd_wy = c1 * wm;
        }
        if (!isfinite(cmd_wx) || !isfinite(cmd_wy)) continue;
        const float a_sl = a_sl_base * sm;
        const float om_sl = 1.0f - a_sl;
        dc[2] = om_sl * dc[2] + a_sl * cmd_wx;
        dc[3] = om_sl * dc[3] + a_sl * cmd_wy;
        dc[4] = om_sl * dc[4] + a_sl;
    }
    return 0;
}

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
) {
    if (!grid_bhwc || !self_obs || !fwd_flat || !lat_flat
        || !w0 || !b0 || !ln_w || !ln_b || !w1 || !out_actor) {
        return -1;
    }
    if (bsz <= 0 || h_sz <= 0 || w_sz <= 0 || c_sz != 5 || n_pts <= 0 || n_pts > 100
        || so_stride < 6 || read_in_dim != n_pts * 5 + 8 || read_in_dim + 2 > 512
        || hid_dim <= 0 || hid_dim > 128 || d_model <= 0
        || !isfinite(ln_eps) || ln_eps < 0.0f) {
        return -1;
    }

    const size_t hw = (size_t)h_sz * (size_t)w_sz;
    const int n_st = n_pts * 5;
    float raw_buf[512];
    float hid_buf[128];
    float norm_buf[128];

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *out_b = &out_actor[(size_t)b * (size_t)d_model];
        if (so_stride > 8 && !(so[8] > 0.5f)) {
            memset(out_b, 0, (size_t)d_model * sizeof(float));
            continue;
        }
        const float raw_dim = env_dims ? env_dims[b] : 64.0f;
        const float dim_b = (isfinite(raw_dim) && raw_dim > 0.0f) ? raw_dim : 64.0f;
        const float *g = &grid_bhwc[(size_t)b * hw * 5u];
        ts_bilinear_stencil_sample_one(
            g, h_sz, w_sz, 5, so, fwd_flat, lat_flat, n_pts, 1, dim_b, raw_buf
        );

        const float ca_raw = so[4];
        const float sa_raw = so[5];
        int head_ok = isfinite(ca_raw) && isfinite(sa_raw);
        float h_norm = head_ok ? hypotf(ca_raw, sa_raw) : 0.0f;
        head_ok = head_ok && isfinite(h_norm);
        if (!head_ok) {
            h_norm = 1.0f;
        } else if (h_norm < 1e-6f) {
            h_norm = 1e-6f;
        }
        const float ca = head_ok ? (ca_raw / h_norm) : 0.0f;
        const float sa = head_ok ? (sa_raw / h_norm) : 0.0f;

        /* Rotate world-frame slip stencil (ch2, ch3) into heading frame (fwd, lat). */
        float *sx = &raw_buf[2 * n_pts];
        float *sy = &raw_buf[3 * n_pts];
        for (int p = 0; p < n_pts; ++p) {
            const float vx = sx[p];
            const float vy = sy[p];
            sx[p] = vx * ca + vy * sa;
            sy[p] = -vx * sa + vy * ca;
        }
        /* Rotate gmean[2:4] and drop non-invariant gmax[2:3], keeping gmax[0,1,4]. */
        const float gm2 = raw_buf[n_st + 2];
        const float gm3 = raw_buf[n_st + 3];
        raw_buf[n_st + 2] = gm2 * ca + gm3 * sa;
        raw_buf[n_st + 3] = -gm2 * sa + gm3 * ca;
        raw_buf[n_st + 7] = raw_buf[n_st + 9];

        for (int o = 0; o < hid_dim; ++o) {
            const float *w_row = &w0[(size_t)o * (size_t)read_in_dim];
            hid_buf[o] = b0[o] + ts_dot_f32_8(w_row, raw_buf, read_in_dim);
        }
        ts_layernorm_f32(hid_buf, ln_w, ln_b, hid_dim, ln_eps, norm_buf);
        for (int o = 0; o < hid_dim; ++o) norm_buf[o] = ts_silu_f32(norm_buf[o]);
        for (int d = 0; d < d_model; ++d) {
            const float *w_row = &w1[(size_t)d * (size_t)hid_dim];
            out_b[d] = ts_dot_f32_8(w_row, norm_buf, hid_dim);
        }
    }
    return 0;
}

static inline float ts_clamp_f32(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int ts_proprio_slip_skip_cpu(
    const float *self_obs,
    int so_stride,
    const float *prev_act,
    int pa_stride,
    const float *prev_xy,
    int pxy_stride,
    const float *rule_card,
    int rc_rows,
    int rc_stride,
    int ego_move_frame,
    int bsz,
    int in_dim,
    int hid_dim,
    int d_model,
    const float *w0,
    const float *w1,
    const float *in_feat,
    float *out_feat
) {
    if (!self_obs || !prev_act || !prev_xy || !w0 || !w1 || !out_feat) {
        return -1;
    }
    if (bsz <= 0 || so_stride < 9 || pa_stride < 9 || pxy_stride < 2
        || in_dim != 10 || hid_dim <= 0 || hid_dim > 128 || d_model <= 0) {
        return -1;
    }
    if (rc_rows != 0 && rc_rows != 1 && rc_rows != bsz) {
        return -1;
    }
    if (rc_rows > 0 && (rule_card == NULL || rc_stride < 0)) {
        return -1;
    }

    const int has_rc = (rule_card != NULL && rc_rows > 0 && rc_stride > 7);
    const int rc_single = (rc_rows == 1);
    const float pos_scale = 64.0f;
    const float tick_hz = 20.0f;
    const float inv_vn = 1.0f / 5.0f;
    const float inv_vr = 1.0f / 2.2f;
    const float inv_sr = 1.0f / 1.5f;
    const float rev_thresh = -0.2f;

    float feat_buf[10];
    float hid_buf[128];

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        const float *pa_b = &prev_act[(size_t)b * (size_t)pa_stride];
        const float *in_b = in_feat ? &in_feat[(size_t)b * (size_t)d_model] : NULL;
        float *out_b = &out_feat[(size_t)b * (size_t)d_model];

        int masked = !(so[8] > 0.5f)
            || (so_stride > 37 && !(so[37] <= 0.5f))
            || (so_stride > 56 && !(so[56] <= 1e-4f))
            || (has_rc && !(rule_card[(size_t)(rc_single ? 0 : b) * (size_t)rc_stride + 7u] <= 1e-4f));

        float valid = 0.0f;
        if (!masked) {
            float wm = 0.0f;
            for (int k = 0; k < 8; ++k) wm += pa_b[1 + k];
            if (isfinite(wm)) {
                valid = ts_clamp_f32(wm, 0.0f, 1.0f);
            }
        }
        if (!(valid > 0.0f)) {
            if (in_b != NULL) {
                if (out_b != in_b) {
                    memcpy(out_b, in_b, (size_t)d_model * sizeof(float));
                }
            } else {
                memset(out_b, 0, (size_t)d_model * sizeof(float));
            }
            continue;
        }

        const float *pxy_b = &prev_xy[(size_t)b * (size_t)pxy_stride];
        const float vx = (so[0] * pos_scale - pxy_b[0]) * tick_hz;
        const float vy = (so[1] * pos_scale - pxy_b[1]) * tick_hz;
        const float ca = so[4];
        const float sa = so[5];

        float cmd_fwd;
        float cmd_lat;
        float v_along;
        float v_perp;
        if (ego_move_frame) {
            float cf = 0.0f;
            float cl = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = pa_b[1 + k];
                if (v != 0.0f) {
                    cf += v * EGO_DIR_COS[k];
                    cl += v * EGO_DIR_SIN[k];
                }
            }
            const float v_fwd = vx * ca + vy * sa;
            const float v_lat = -vx * sa + vy * ca;
            cmd_fwd = cf;
            cmd_lat = cl;
            v_along = cf * v_fwd + cl * v_lat;
            v_perp = cf * v_lat - cl * v_fwd;
        } else {
            float mx = 0.0f;
            float my = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = pa_b[1 + k];
                if (v != 0.0f) {
                    mx += v * MOVE_DX[1 + k];
                    my += v * MOVE_DY[1 + k];
                }
            }
            cmd_fwd = mx * ca + my * sa;
            cmd_lat = -mx * sa + my * ca;
            v_along = mx * vx + my * vy;
            v_perp = mx * vy - my * vx;
        }
        const float spd = hypotf(vx, vy);
        const float va_pos = (v_along > 0.0f) ? v_along : 0.0f;
        const float stall_a = ts_clamp_f32(1.0f - va_pos, 0.0f, 1.0f);
        const float stall_s = ts_clamp_f32(1.0f - spd * inv_sr, 0.0f, 1.0f);

        feat_buf[0] = valid;
        feat_buf[1] = cmd_fwd * valid;
        feat_buf[2] = cmd_lat * valid;
        feat_buf[3] = ts_clamp_f32(v_along * inv_vn, -2.0f, 2.0f) * valid;
        feat_buf[4] = ts_clamp_f32(v_perp * inv_vn, -2.0f, 2.0f) * valid;
        feat_buf[5] = ts_clamp_f32(spd * inv_vn, 0.0f, 2.0f) * valid;
        feat_buf[6] = ts_clamp_f32(1.0f - v_along * inv_vr, 0.0f, 2.0f) * valid;
        feat_buf[7] = ts_clamp_f32(1.0f - spd * inv_vr, 0.0f, 1.0f) * valid;
        feat_buf[8] = (v_along < rev_thresh) ? valid : 0.0f;
        feat_buf[9] = stall_a * stall_s * valid;

        for (int o = 0; o < hid_dim; ++o) {
            const float *w_row = &w0[(size_t)o * 10u];
            hid_buf[o] = ts_silu_f32(ts_dot_f32_8(w_row, feat_buf, 10));
        }
        if (in_b != NULL) {
            for (int d = 0; d < d_model; ++d) {
                const float *w_row = &w1[(size_t)d * (size_t)hid_dim];
                out_b[d] = in_b[d] + ts_dot_f32_8(w_row, hid_buf, hid_dim);
            }
        } else {
            for (int d = 0; d < d_model; ++d) {
                const float *w_row = &w1[(size_t)d * (size_t)hid_dim];
                out_b[d] = ts_dot_f32_8(w_row, hid_buf, hid_dim);
            }
        }
    }
    return 0;
}

/* Turn 31 (#1011 Priority 2): fused CPU B=5 kernel for GridPropPlanner min-plus Bellman
 * propagation on up to 16x16 grids + heading-aligned ring/gradient readout + bias-free
 * Linear(21->hid)->SiLU->Linear(hid->d_model). Zero heap allocations, thread-safe,
 * re-entrant; inactive/dead rows emit exact 0.0f. */
static inline int ts_gp_clamp_floor(float raw, int g_sz) {
    /* Clamp out-of-bounds/non-finite coords before float->int to avoid UB and x0+1 overflow. */
    const float safe = isfinite(raw) ? clampf(raw, -2.0f, (float)g_sz + 1.0f) : -2.0f;
    return (int)floorf(safe);
}

static inline float ts_gp_sample_border(const float *u, float gx, float gy, int g_sz) {
    const float fx_raw = gx - 0.5f;
    const float fy_raw = gy - 0.5f;
    const float fx = isfinite(fx_raw) ? clampf(fx_raw, -2.0f, (float)g_sz + 1.0f) : -2.0f;
    const float fy = isfinite(fy_raw) ? clampf(fy_raw, -2.0f, (float)g_sz + 1.0f) : -2.0f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    const float wx = fx - (float)x0;
    const float wy = fy - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    const int gm = g_sz - 1;
    if (x0 < 0) x0 = 0; else if (x0 > gm) x0 = gm;
    if (y0 < 0) y0 = 0; else if (y0 > gm) y0 = gm;
    if (x1 < 0) x1 = 0; else if (x1 > gm) x1 = gm;
    if (y1 < 0) y1 = 0; else if (y1 > gm) y1 = gm;
    const float v00 = u[y0 * g_sz + x0];
    const float v01 = u[y0 * g_sz + x1];
    const float v10 = u[y1 * g_sz + x0];
    const float v11 = u[y1 * g_sz + x1];
    const float top = v00 * (1.0f - wx) + v01 * wx;
    const float bot = v10 * (1.0f - wx) + v11 * wx;
    return top * (1.0f - wy) + bot * wy;
}

int ts_grid_prop_cpu(
    const float *self_obs,
    int so_stride,
    const float *revisit_bhwc,  /* nullable: [bsz, g_sz*g_sz, 5] */
    const float *slam_bhwc,     /* nullable: [bsz, g_sz*g_sz, 3] */
    const float *ever_clr_bhw,  /* nullable: [bsz, g_sz*g_sz] persistent max_t slam_clr */
    const float *env_dims,      /* nullable: [bsz] */
    int bsz,
    int g_sz,
    int num_steps,
    const float *cost_w,        /* [7] */
    float cost_bias,
    float w_orth,
    float w_diag,
    int hid_dim,
    int d_model,
    const float *w0,            /* [hid_dim, 21] */
    const float *w1,            /* [d_model, hid_dim] */
    float *out_actor            /* [bsz, d_model] */
) {
    if (!self_obs || !cost_w || !w0 || !w1 || !out_actor) return -1;
    if (bsz <= 0 || so_stride <= 30 || g_sz <= 0 || g_sz > 16 || num_steps <= 0 || num_steps > 64) return -1;
    if (hid_dim <= 0 || hid_dim > 128 || d_model <= 0 || d_model > 512) return -1;

    static const float GP_COS[8] = {
        1.0f, 0.70710678f, 0.0f, -0.70710678f, -1.0f, -0.70710678f, 0.0f, 0.70710678f
    };
    static const float GP_SIN[8] = {
        0.0f, 0.70710678f, 1.0f, 0.70710678f, 0.0f, -0.70710678f, -1.0f, -0.70710678f
    };
    const int n_cells = g_sz * g_sz;
    const int pad_w = g_sz + 2;
    const float neg_inf = -96.0f;
    const float pos_scale = 64.0f;
    const float inv_wo = 1.0f / (w_orth > 1e-3f ? w_orth : 1e-3f);
    const float inv_gsz = 1.0f / (float)g_sz;

    float c_buf[256];
    float co_buf[256];
    float cd_buf[256];
    float u_cur[256];
    float u_nxt[256];
    float u_pad[324]; /* 18 * 18 */
    float feat_buf[21];
    float hid_buf[128];

    const float cw0 = cost_w[0], cw1 = cost_w[1], cw2 = cost_w[2];
    const float cw3 = cost_w[3], cw4 = cost_w[4], cw5 = cost_w[5], cw6 = cost_w[6];

    for (int b = 0; b < bsz; ++b) {
        const float *so = &self_obs[(size_t)b * (size_t)so_stride];
        float *out_b = &out_actor[(size_t)b * (size_t)d_model];
        const int alive = (so[8] > 0.5f) ? 1 : 0;
        const int arm_a = (so[23] > 0.5f) ? 1 : 0;
        const int arm_b = (so[24] > 0.5f && !arm_a) ? 1 : 0;
        if (!alive || (!arm_a && !arm_b)) {
            memset(out_b, 0, (size_t)d_model * sizeof(float));
            continue;
        }

        const float dx = arm_a ? so[17] : so[20];
        const float dy = arm_a ? so[18] : so[21];
        const float dim = (env_dims != NULL && env_dims[b] > 1e-6f) ? env_dims[b] : pos_scale;
        const float inv_cell = (float)g_sz / dim;
        const float ego_xm = so[0] * pos_scale;
        const float ego_ym = so[1] * pos_scale;
        const float goal_xm = ego_xm + dx * pos_scale;
        const float goal_ym = ego_ym + dy * pos_scale;
        const float ego_gx = ego_xm * inv_cell;
        const float ego_gy = ego_ym * inv_cell;
        int goal_ix = ts_gp_clamp_floor(goal_xm * inv_cell, g_sz);
        int goal_iy = ts_gp_clamp_floor(goal_ym * inv_cell, g_sz);
        if (goal_ix < 0) goal_ix = 0; else if (goal_ix >= g_sz) goal_ix = g_sz - 1;
        if (goal_iy < 0) goal_iy = 0; else if (goal_iy >= g_sz) goal_iy = g_sz - 1;
        const int goal_idx = goal_iy * g_sz + goal_ix;

        const float *rm_b = (revisit_bhwc != NULL) ? &revisit_bhwc[(size_t)b * (size_t)n_cells * 5u] : NULL;
        const float *sl_b = (slam_bhwc != NULL) ? &slam_bhwc[(size_t)b * (size_t)n_cells * 3u] : NULL;
        const float *ec_b = (ever_clr_bhw != NULL) ? &ever_clr_bhw[(size_t)b * (size_t)n_cells] : NULL;
        for (int idx = 0; idx < n_cells; ++idx) {
            float cr = cost_bias;
            if (rm_b != NULL) {
                const float *r = &rm_b[idx * 5];
                cr += cw0 * r[0] + cw1 * r[1] + cw2 * r[4];
            }
            if (sl_b != NULL) {
                const float *s = &sl_b[idx * 3];
                const float sc = ts_clamp_f32(s[1], 0.0f, 1.0f);
                const float ec = (ec_b != NULL && isfinite(ec_b[idx])) ? ts_clamp_f32(ec_b[idx], 0.0f, 1.0f) : 0.0f;
                const float sc_eff = (ec > sc) ? ec : sc;
                const float wall_only = s[2] * (1.0f - sc_eff);
                cr += cw3 * s[0] + cw4 * s[1] + cw5 * s[2] + cw6 * wall_only;
            }
            if (!isfinite(cr)) cr = cost_bias;
            const float sp = (cr > 20.0f) ? cr : log1pf(expf(cr < -40.0f ? -40.0f : cr));
            const float cv = sp + 0.25f;
            c_buf[idx] = cv;
            co_buf[idx] = w_orth * cv;
            cd_buf[idx] = w_diag * cv;
            u_cur[idx] = (idx == goal_idx) ? 0.0f : neg_inf;
        }

        const int pad_cells = pad_w * pad_w;
        for (int i = 0; i < pad_cells; ++i) u_pad[i] = neg_inf;
        for (int step = 0; step < num_steps; ++step) {
            for (int y = 0; y < g_sz; ++y) {
                memcpy(&u_pad[(y + 1) * pad_w + 1], &u_cur[y * g_sz], (size_t)g_sz * sizeof(float));
            }
            for (int y = 0; y < g_sz; ++y) {
                const float *r0 = &u_pad[y * pad_w];
                const float *r1 = &u_pad[(y + 1) * pad_w];
                const float *r2 = &u_pad[(y + 2) * pad_w];
                const int row_off = y * g_sz;
                for (int x = 0; x < g_sz; ++x) {
                    const int idx = row_off + x;
                    if (idx == goal_idx) {
                        u_nxt[idx] = 0.0f;
                        continue;
                    }
                    const float mo1 = (r0[x + 1] > r2[x + 1]) ? r0[x + 1] : r2[x + 1];
                    const float mo2 = (r1[x] > r1[x + 2]) ? r1[x] : r1[x + 2];
                    const float m_orth = (mo1 > mo2) ? mo1 : mo2;
                    const float md1 = (r0[x] > r0[x + 2]) ? r0[x] : r0[x + 2];
                    const float md2 = (r2[x] > r2[x + 2]) ? r2[x] : r2[x + 2];
                    const float m_diag = (md1 > md2) ? md1 : md2;
                    const float vo = m_orth - co_buf[idx];
                    const float vd = m_diag - cd_buf[idx];
                    float cand = (vo > vd) ? vo : vd;
                    if (cand < neg_inf) cand = neg_inf;
                    u_nxt[idx] = cand;
                }
            }
            memcpy(u_cur, u_nxt, (size_t)n_cells * sizeof(float));
        }

        const float ca_r = so[4], sa_r = so[5];
        const float hn = hypotf(ca_r, sa_r);
        const int head_ok = isfinite(ca_r) && isfinite(sa_r) && isfinite(hn);
        const float inv_hn = head_ok ? (1.0f / (hn > 1e-6f ? hn : 1e-6f)) : 0.0f;
        const float ca = head_ok ? (ca_r * inv_hn) : 0.0f;
        const float sa = head_ok ? (sa_r * inv_hn) : 0.0f;

        int ego_ix = ts_gp_clamp_floor(ego_gx, g_sz);
        int ego_iy = ts_gp_clamp_floor(ego_gy, g_sz);
        if (ego_ix < 0) ego_ix = 0; else if (ego_ix >= g_sz) ego_ix = g_sz - 1;
        if (ego_iy < 0) ego_iy = 0; else if (ego_iy >= g_sz) ego_iy = g_sz - 1;
        const float u_ego = ts_gp_sample_border(u_cur, ego_gx, ego_gy, g_sz);
        const float c_ego = c_buf[ego_iy * g_sz + ego_ix];

        float raw_logits[8];
        float max_l = -1e30f;
        for (int k = 0; k < 8; ++k) {
            const float ddx = GP_COS[k] * ca - GP_SIN[k] * sa;
            const float ddy = GP_COS[k] * sa + GP_SIN[k] * ca;
            const float qx1 = head_ok ? (ego_gx + ddx) : -1.5f;
            const float qy1 = head_ok ? (ego_gy + ddy) : -1.5f;
            const float qx2 = head_ok ? (ego_gx + 2.0f * ddx) : -1.5f;
            const float qy2 = head_ok ? (ego_gy + 2.0f * ddy) : -1.5f;
            const float u1 = ts_gp_sample_border(u_cur, qx1, qy1, g_sz);
            const float u2 = ts_gp_sample_border(u_cur, qx2, qy2, g_sz);
            const float diff1 = (u1 - u_ego) * inv_wo;
            const float diff2 = (u2 - u_ego) * inv_wo;
            feat_buf[k] = ts_clamp_f32(diff1, -8.0f, 8.0f) * 0.25f;
            feat_buf[8 + k] = ts_clamp_f32(diff2, -8.0f, 8.0f) * 0.25f;
            const float lv = 2.0f * diff1;
            raw_logits[k] = lv;
            if (lv > max_l) max_l = lv;
        }
        float p_sum = 0.0f;
        float g_fwd = 0.0f;
        float g_lat = 0.0f;
        float probs[8];
        for (int k = 0; k < 8; ++k) {
            const float e = expf(raw_logits[k] - max_l);
            probs[k] = e;
            p_sum += e;
        }
        const float inv_ps = 1.0f / (p_sum > 1e-6f ? p_sum : 1e-6f);
        for (int k = 0; k < 8; ++k) {
            const float pk = probs[k] * inv_ps;
            g_fwd += pk * GP_COS[k];
            g_lat += pk * GP_SIN[k];
        }
        feat_buf[16] = ts_clamp_f32(c_ego * inv_wo, 0.0f, 8.0f) * 0.25f;
        feat_buf[17] = ts_clamp_f32((-u_ego * inv_wo) * inv_gsz, 0.0f, 4.0f);
        feat_buf[18] = g_fwd;
        feat_buf[19] = g_lat;
        feat_buf[20] = 1.0f;

        for (int o = 0; o < hid_dim; ++o) {
            const float *w_row = &w0[(size_t)o * 21u];
            hid_buf[o] = ts_silu_f32(ts_dot_f32_8(w_row, feat_buf, 21));
        }
        for (int d = 0; d < d_model; ++d) {
            const float *w_row = &w1[(size_t)d * (size_t)hid_dim];
            out_b[d] = ts_dot_f32_8(w_row, hid_buf, hid_dim);
        }
    }
    return 0;
}

#endif /* !TS_CUDA_CORE_ONLY */
