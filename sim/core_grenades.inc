/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* TS_NOINLINE keeps the canister slot-priority scan out of step_env; empty on C99. */
TS_HD TS_NOINLINE static void spawn_canister(
    TSEnv *env, float x, float y, float vx, float vy,
    uint8_t team, uint8_t owner, uint8_t kind, uint16_t fuse_ticks
) {
    int slot = -1;
    int popped_slot = -1;
    if ((env->spec.rule_flags & TS_RULE_HE_GRENADES) != 0u) {
        /* HE-preserving priority: inactive -> popped -> non-HE lowest ttl -> HE lowest ttl */
        int non_he_slot = -1;
        uint16_t non_he_min_ttl = 0xFFFFu;
        int he_slot = -1;
        uint16_t he_min_ttl = 0xFFFFu;
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int i = 0; i < TS_MAX_FLASHES; ++i) {
            if (!env->flashes[i].active) {
                slot = i;
                break;
            }
            if (env->flashes[i].popped) {
                if (popped_slot < 0) popped_slot = i;
            } else if (env->flashes[i]._pad != TS_CANISTER_HE) {
                if (env->flashes[i].ttl < non_he_min_ttl) {
                    non_he_min_ttl = env->flashes[i].ttl;
                    non_he_slot = i;
                }
            } else {
                if (env->flashes[i].ttl < he_min_ttl) {
                    he_min_ttl = env->flashes[i].ttl;
                    he_slot = i;
                }
            }
        }
        if (slot < 0) {
            if (popped_slot >= 0) slot = popped_slot;
            else if (non_he_slot >= 0) slot = non_he_slot;
            else if (he_slot >= 0) slot = he_slot;
            else slot = 0;
        }
    } else {
        uint16_t min_ttl = 0xFFFFu;
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int i = 0; i < TS_MAX_FLASHES; ++i) {
            if (!env->flashes[i].active) {
                slot = i;
                break;
            }
            if (env->flashes[i].popped) {
                if (popped_slot < 0) popped_slot = i;
            } else if (env->flashes[i].ttl < min_ttl) {
                min_ttl = env->flashes[i].ttl;
                slot = i;
            }
        }
        if (slot < 0 || (env->flashes[slot].active && popped_slot >= 0)) {
            slot = (popped_slot >= 0) ? popped_slot : (slot >= 0 ? slot : 0);
        }
    }
    TSFlash *fl = &env->flashes[slot];
    fl->x = x;
    fl->y = y;
    fl->vx = vx;
    fl->vy = vy;
    fl->ttl = fuse_ticks;
    fl->team = team;
    fl->bounces = (kind == TS_CANISTER_HE) ? 2u : 1u;
    fl->active = 1u;
    fl->popped = 0u;
    fl->owner = owner;
    fl->_pad = kind;
}

TS_HD static inline void spawn_flash(TSEnv *env, float x, float y, float vx, float vy, uint8_t team, uint8_t owner) {
    spawn_canister(env, x, y, vx, vy, team, owner, TS_CANISTER_FLASH, TS_FLASH_FUSE_TICKS);
}

TS_HD TS_NOINLINE static void pop_flash(TSEnv *env, TSFlash *fl, float *env_rew) {
    fl->ttl = 0u;
    fl->vx = 0.0f;
    fl->vy = 0.0f;
    fl->popped = 1u;
    env->stats.flashes_thrown++;
    if (fl->team == 0u) env->stats.flashes_blue++;
    else env->stats.flashes_red++;
    const int owner = (fl->owner < env->n_agents) ? (int)fl->owner : -1;
    emit_sound(env, fl->x, fl->y, 20.0f * env->spec.sound_range_mult, 16u, fl->team, 5u, fl->owner);

    const uint32_t flags = env->spec.rule_flags;
    const int legacy_flash = (flags & TS_RULE_LEGACY_FLASH) != 0u;
    const float r2 = TS_FLASH_RADIUS * TS_FLASH_RADIUS;
    const float concuss_r2 = TS_FLASH_CONCUSS_RADIUS * TS_FLASH_CONCUSS_RADIUS;
    const int n_agents = (int)env->n_agents;
    for (int j = 0; j < n_agents; ++j) {
        TSAgent *a = &env->agents[j];
        if (!a->alive) continue;
        float dx = fl->x - a->x;
        float dy = fl->y - a->y;
        float d2 = dx * dx + dy * dy;
        if (d2 > r2) continue;

        uint8_t new_blind = 0u;
        const uint8_t prev_blind = a->blind_ticks;
        float rew_scale = 1.0f;
        if (legacy_flash) {
            int in_cone = 1;
            if (d2 >= 1e-6f) {
                float inv_d = 1.0f / sqrtf(d2);
                float dot = ts_cosf(a->aim_rad) * (dx * inv_d) + ts_sinf(a->aim_rad) * (dy * inv_d);
                in_cone = (dot >= TS_FLASH_COS_LIM);
            }
            int in_concuss = (d2 <= concuss_r2);
            if (!in_cone && !in_concuss) continue;
            /* A flash popping beyond sandbags does not reach the eyes of an operator prone behind them */
            if (!has_los_z(env, fl->x, fl->y, TS_FLASH_BURST_Z, a->x, a->y, ts_agent_sight_z(a), NULL, NULL)) continue;

            new_blind = in_cone ? (uint8_t)TS_BLIND_TICKS : (uint8_t)TS_CONCUSS_BLIND_TICKS;
            if (new_blind > a->blind_ticks) {
                a->blind_ticks = new_blind;
            }
            a->shield_up = 0u;
        } else {
            int sm_blk = 0;
            int los = has_los_z(env, fl->x, fl->y, TS_FLASH_BURST_Z, a->x, a->y, ts_agent_sight_z(a), &sm_blk, NULL);
            if (!los && !sm_blk) continue;

            float d = (d2 >= 1e-6f) ? sqrtf(d2) : 0.0f;
            if (!los && sm_blk && d >= TS_FLASH_CONCUSS_RADIUS) continue;

            float dot = (d2 >= 1e-6f)
                ? clampf((ts_cosf(a->aim_rad) * dx + ts_sinf(a->aim_rad) * dy) / d, -1.0f, 1.0f)
                : 1.0f;
            float ua = clampf((dot - TS_FLASH_COS_PERIPH) / (TS_FLASH_COS_FULL - TS_FLASH_COS_PERIPH), 0.0f, 1.0f);
            float fa = ua * ua * (3.0f - 2.0f * ua);
            float ud = clampf((d - TS_FLASH_FULL_DIST) / (TS_FLASH_RADIUS - TS_FLASH_FULL_DIST), 0.0f, 1.0f);
            float fd = 1.0f - (1.0f - TS_FLASH_FAR_FLOOR) * ud;
            float vis = los ? ((float)TS_BLIND_TICKS * fa * fd) : 0.0f;
            float conc = (d < TS_FLASH_CONCUSS_RADIUS)
                ? ((float)TS_CONCUSS_BLIND_TICKS * (1.0f - d / TS_FLASH_CONCUSS_RADIUS))
                : 0.0f;
            uint8_t raw = (uint8_t)fminf((float)TS_BLIND_TICKS, fmaxf(vis, conc) + 0.5f);
            new_blind = (raw >= TS_FLASH_MIN_BLIND_TICKS) ? raw : 0u;

            /* Close M84 concussion shockwave applies suppression to enemies only (no turn_bloom injection). */
            if (d < TS_FLASH_CONCUSS_RADIUS && a->team != fl->team) {
                float s = 1.0f - d / TS_FLASH_CONCUSS_RADIUS;
                float suppress_mult =
                    (env->spec.suppress_mult_q4 == 0u ? 16.0f : (float)env->spec.suppress_mult_q4) * (1.0f / 16.0f);
                float heavy_sup = (flags & TS_RULE_HEAVY_SUPPRESS) ? 1.5f : 1.0f;
                float delta_sup = TS_FLASH_CONCUSS_SUPPRESS * s * suppress_mult * heavy_sup;
                a->suppression = fminf(1.0f, a->suppression + delta_sup);
                a->suppress_calm_ticks = 0u;
                a->steady_focus_q8 = 0u;
                if (owner >= 0) {
                    a->last_suppressor = (uint8_t)owner;
                    a->last_suppress_tick = env->tick;
                }
            }

            if (new_blind == 0u) continue;
            a->steady_focus_q8 = 0u;
            if (new_blind > a->blind_ticks) {
                a->blind_ticks = new_blind;
            }
            if (a->blind_ticks >= TS_FLASH_SHIELD_DROP_TICKS) {
                a->shield_up = 0u;
                if (a->role == TS_ROLE_BREACHER && ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
                    ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
                }
            }
            rew_scale = (float)new_blind * (1.0f / (float)TS_BLIND_TICKS);
        }

        if (a->team != fl->team) {
            env->stats.enemies_blinded++;
            if (fl->team == 0u) env->stats.enemies_blinded_by_blue++;
            else env->stats.enemies_blinded_by_red++;
            emit_event(env, TS_EV_FLASH_ENEMY_BLIND, owner, j, 0u);
            /* Diagnostic combat-channel shaping (weight 0 by default -> Syte-proof) */
            if (owner >= 0) {
                env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.10f * rew_scale;
                if (new_blind > prev_blind && env->agents[owner].alive) {
                    ts_set_last_blinder(a, owner);
                    float added_scale = (float)(new_blind - prev_blind) * (1.0f / (float)TS_BLIND_TICKS);
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] +=
                        TS_FLASH_UTIL_BLIND_REW * added_scale;
                }
            }
        } else if (j == owner) {
            env->stats.self_blinds++;
            emit_event(env, TS_EV_FLASH_SELF_BLIND, owner, j, 0u);
            env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.15f * rew_scale;
        } else {
            env->stats.friendly_blinds++;
            if (fl->team == 0u) env->stats.friendly_blinds_blue++;
            else env->stats.friendly_blinds_red++;
            emit_event(env, TS_EV_FLASH_FRIENDLY_BLIND, owner, j, 0u);
            if (owner >= 0) env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.30f * rew_scale;
        }
    }
}

TS_HD static void spawn_dropped_weapon(
    TSEnv *env, float x, float y, uint8_t weapon, uint8_t ammo, uint8_t reserve_ammo
) {
    TSDroppedWeapon *dw = &env->drops[env->drop_head % TS_MAX_DROPS];
    env->drop_head = (uint8_t)((env->drop_head + 1u) % TS_MAX_DROPS);
    dw->x = x;
    dw->y = y;
    dw->weapon = weapon;
    dw->ammo = ammo;
    dw->active = 1u;
    dw->reserve_ammo = reserve_ammo;
    env->has_active_drops = 1u;
}

TS_HD static inline int ts_ctz32(uint32_t m) {
#ifdef __CUDA_ARCH__
    return __ffs((int)m) - 1;
#else
    return __builtin_ctz(m);
#endif
}

TS_HD static inline uint8_t ts_quant_hp_q8(float hp, float max_hp) {
    float frac = clampf(hp / fmaxf(1.0f, max_hp), 0.0f, 1.0f);
    int v = (int)floorf(frac * 255.0f + 0.5f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

TS_HD static inline uint8_t ts_quant_spd_q8(float vx, float vy) {
    float spd_norm = clampf(sqrtf(vx * vx + vy * vy) * 0.1f, 0.0f, 1.0f);
    int v = (int)floorf(spd_norm * 255.0f + 0.5f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/* K2: Record first-hand observed death for all alive opposing agents that currently see victim_idx.
 * Must be called immediately BEFORE setting victim->alive = 0u. */
TS_HD static inline void ts_record_observed_death(TSEnv *env, int victim_idx) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) return;
    const int n_agents = (int)env->n_agents;
    const int ts = (int)env->spec.team_size;
    if (victim_idx < 0 || victim_idx >= n_agents) return;
    const TSAgent *v = &env->agents[victim_idx];
    if (!v->alive) return;
    const int k = (v->team == 0u) ? victim_idx : (victim_idx - ts);
    if (k < 0 || k >= ts) return;
    const uint16_t kbit = (uint16_t)(1u << (uint32_t)k);
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *obs = &env->agents[i];
        if (!obs->alive || obs->team == v->team) continue;
        float ca = ts_cosf(obs->aim_rad);
        float sa = ts_sinf(obs->aim_rad);
        float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[obs->role < 3u ? obs->role : 0u];
        float chf = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
        if (can_see_agent_fast(env, i, victim_idx, ca, sa, chf, NULL, NULL)) {
            obs->mem_enemy_age[k] = 0xFFFFu;
            obs->mem_enemy_src_mask &= (uint16_t)~kbit;
            obs->mem_enemy_dead_mask |= kbit;
            obs->k2_tick_death_mask |= kbit;
            env->comms.death_seen_x[i] = v->x;
            env->comms.death_seen_y[i] = v->y;
            env->comms.death_seen_tick[i] = env->tick;
        }
    }
}

TS_HD static inline void ts_drop_weapon_on_death(TSEnv *env, const TSAgent *v) {
    if ((env->spec.rule_flags & TS_RULE_AMMO_CQB) == 0u) {
        uint8_t half_mag = (uint8_t)(v->max_ammo / 2u);
        if (half_mag < 1u && v->max_ammo > 0u) half_mag = 1u;
        uint8_t drop_ammo = (v->ammo > half_mag) ? v->ammo : half_mag;
        spawn_dropped_weapon(env, v->x, v->y, v->weapon, drop_ammo, 0u);
        return;
    }
    uint8_t pw = (v->primary_weapon < 3u) ? v->primary_weapon : 0u;
    uint8_t p_mag = ts_get_primary_mag(v);
    uint8_t p_res = v->primary_reserve;
    if (p_mag > 0u || p_res > 0u) {
        spawn_dropped_weapon(env, v->x, v->y, pw, p_mag, p_res);
    }
}

TS_HD static inline void push_tracer(
    TSEnv *env,
    float x0, float y0, float x1, float y1,
    uint8_t hit_kind, uint8_t weapon, uint8_t team, uint8_t owner
) {
    if (env->tracer_count >= TS_MAX_TRACERS) return;
    TSTracer *tr = &env->tracers[env->tracer_count++];
    tr->x0 = x0;
    tr->y0 = y0;
    tr->x1 = x1;
    tr->y1 = y1;
    tr->hit_kind = hit_kind;
    tr->weapon = weapon;
    tr->team = team;
    tr->owner = owner;
}

TS_HD static inline float weapon_damage_at_dist(uint8_t weapon, float dist) {
    if (weapon >= TS_NUM_WEAPONS) return 0.0f;
    return WEAPONS[weapon].dmg_close * weapon_ke_drag(weapon, dist);
}

TS_HD static inline uint8_t compute_agent_in_cover(const uint8_t *tiles, float x, float y) {
    int tx0 = (int)floorf(x - 2.0f);
    int tx1 = (int)floorf(x + 1.0f);
    int ty0 = (int)floorf(y - 2.0f);
    int ty1 = (int)floorf(y + 1.0f);
    const float r2 = TS_LOW_COVER_TARGET_R * TS_LOW_COVER_TARGET_R;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            if (tile_at(tiles, tx, ty) != TS_TILE_LOW_COVER) continue;
            float cx = (float)tx + 0.5f;
            float cy = (float)ty + 0.5f;
            float dx = cx - x;
            float dy = cy - y;
            if (dx * dx + dy * dy <= r2) {
                return 1u;
            }
        }
    }
    return 0u;
}

/* Single-rule directional waist-high cover check:
 * Returns 1 iff segment (shooter -> target) crosses a LOW_COVER tile whose center is
 * <= 1.45 m from target AND >= 1.50 m from shooter (zero reduction if flanked!).
 * Optionally writes the ray entry distance to the intervening LOW_COVER tile into out_hit_t. */
TS_HD static int segment_crosses_low_cover_ex(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    float *out_hit_t
) {
    if (out_hit_t) *out_hit_t = 0.0f;
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist2 = dx * dx + dy * dy;
    if (dist2 < 1e-8f) return 0;

    float dist = sqrtf(dist2);
    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;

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

    const float max_target_d2 = TS_LOW_COVER_TARGET_R * TS_LOW_COVER_TARGET_R;
    const float min_shooter_d2 = TS_LOW_COVER_SHOOTER_R * TS_LOW_COVER_SHOOTER_R;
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
        if (t >= dist) {
            break;
        }
        if (tile_at(tiles, map_x, map_y) == TS_TILE_LOW_COVER) {
            float cx = (float)map_x + 0.5f;
            float cy = (float)map_y + 0.5f;
            float dtx = cx - x1;
            float dty = cy - y1;
            float dsx = cx - x0;
            float dsy = cy - y0;
            if (dtx * dtx + dty * dty <= max_target_d2 &&
                dsx * dsx + dsy * dsy >= min_shooter_d2) {
                if (out_hit_t) *out_hit_t = t;
                return 1;
            }
        }
    }
    return 0;
}

TS_HD static inline int segment_crosses_low_cover(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1
) {
    return segment_crosses_low_cover_ex(tiles, x0, y0, x1, y1, NULL);
}

/* Deterministic ejection of a stopped or detonating HE grenade resting inside a LOW_COVER cell:
 * snaps 0.05 m outside the barrier onto an open (!tile_blocks_move) neighbor, preferring the
 * incoming (-prev_vx, -prev_vy) side when moving, falling back to nearest 4-cardinal then
 * 8-diagonal neighbor so wall-tucked LOW_COVER corners always resolve cleanly.
 * TS_NOINLINE keeps the rare fallback loops out of step_env and detonate_he; empty on C99. */
TS_HD TS_NOINLINE static void eject_from_low_cover(
    const uint8_t *tiles,
    float *x,
    float *y,
    float prev_vx,
    float prev_vy
) {
    int cx = (int)floorf(*x);
    int cy = (int)floorf(*y);
    if (tile_at(tiles, cx, cy) != TS_TILE_LOW_COVER) return;

    const float px = *x;
    const float py = *y;
    const int has_vel = (prev_vx * prev_vx + prev_vy * prev_vy > 1e-6f);
    const float in_x = -prev_vx;
    const float in_y = -prev_vy;

    TS_LOCAL_CONST int CDX[4] = { -1, 1, 0, 0 };
    TS_LOCAL_CONST int CDY[4] = { 0, 0, -1, 1 };

    int found_in = 0;
    float best_in_dot = -1.0f;
    float best_in_d2 = 1e30f;
    float best_in_x = px, best_in_y = py;

    int found_near = 0;
    float best_near_d2 = 1e30f;
    float best_near_x = px, best_near_y = py;

#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int k = 0; k < 4; ++k) {
        int nx = cx + CDX[k];
        int ny = cy + CDY[k];
        if (tile_blocks_move(tile_at(tiles, nx, ny))) continue;

        float sx = (CDX[k] < 0) ? ((float)cx - 0.05f)
                 : ((CDX[k] > 0) ? ((float)(cx + 1) + 0.05f)
                 : clampf(px, (float)cx + 0.05f, (float)cx + 0.95f));
        float sy = (CDY[k] < 0) ? ((float)cy - 0.05f)
                 : ((CDY[k] > 0) ? ((float)(cy + 1) + 0.05f)
                 : clampf(py, (float)cy + 0.05f, (float)cy + 0.95f));
        float d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);

        if (has_vel) {
            float dot = (float)CDX[k] * in_x + (float)CDY[k] * in_y;
            if (dot > 1e-6f) {
                if (!found_in || dot > best_in_dot + 1e-6f ||
                    (fabsf(dot - best_in_dot) <= 1e-6f && d2 < best_in_d2)) {
                    found_in = 1;
                    best_in_dot = dot;
                    best_in_d2 = d2;
                    best_in_x = sx;
                    best_in_y = sy;
                }
            }
        }
        if (!found_near || d2 < best_near_d2) {
            found_near = 1;
            best_near_d2 = d2;
            best_near_x = sx;
            best_near_y = sy;
        }
    }

    if (found_in) {
        *x = best_in_x;
        *y = best_in_y;
        return;
    }
    if (found_near) {
        *x = best_near_x;
        *y = best_near_y;
        return;
    }

    /* 8-neighbor diagonal fallback for wall-tucked LOW_COVER corners */
    TS_LOCAL_CONST int DDX[4] = { -1, 1, -1, 1 };
    TS_LOCAL_CONST int DDY[4] = { -1, -1, 1, 1 };
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int k = 0; k < 4; ++k) {
        int nx = cx + DDX[k];
        int ny = cy + DDY[k];
        if (tile_blocks_move(tile_at(tiles, nx, ny))) continue;

        float sx = (DDX[k] < 0) ? ((float)cx - 0.05f) : ((float)(cx + 1) + 0.05f);
        float sy = (DDY[k] < 0) ? ((float)cy - 0.05f) : ((float)(cy + 1) + 0.05f);
        float d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);

        if (has_vel) {
            float dot = (float)DDX[k] * in_x + (float)DDY[k] * in_y;
            if (dot > 1e-6f) {
                if (!found_in || dot > best_in_dot + 1e-6f ||
                    (fabsf(dot - best_in_dot) <= 1e-6f && d2 < best_in_d2)) {
                    found_in = 1;
                    best_in_dot = dot;
                    best_in_d2 = d2;
                    best_in_x = sx;
                    best_in_y = sy;
                }
            }
        }
        if (!found_near || d2 < best_near_d2) {
            found_near = 1;
            best_near_d2 = d2;
            best_near_x = sx;
            best_near_y = sy;
        }
    }

    if (found_in) {
        *x = best_in_x;
        *y = best_in_y;
        return;
    }
    if (found_near) {
        *x = best_near_x;
        *y = best_near_y;
        return;
    }

    /* Final radius-2..3 safety fallback for dense custom LOW_COVER clusters */
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int rad = 2; rad <= 3; ++rad) {
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int dy = -rad; dy <= rad; ++dy) {
#ifdef __CUDACC__
            #pragma unroll 1
#endif
            for (int dx = -rad; dx <= rad; ++dx) {
                if (dx > -rad && dx < rad && dy > -rad && dy < rad) continue;
                int nx = cx + dx;
                int ny = cy + dy;
                if (tile_blocks_move(tile_at(tiles, nx, ny))) continue;
                float sx = (float)nx + 0.5f;
                float sy = (float)ny + 0.5f;
                float d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
                if (!found_near || d2 < best_near_d2) {
                    found_near = 1;
                    best_near_d2 = d2;
                    best_near_x = sx;
                    best_near_y = sy;
                }
            }
        }
        if (found_near) {
            *x = best_near_x;
            *y = best_near_y;
            return;
        }
    }
}

/* Smoke-transparent HE blast occlusion multiplier:
 * WALL or intact DOOR -> 0.0f; THIN_COVER -> 0.0f (or 0.50f once under TS_RULE_PAPER_WALLS). */
TS_HD static float blast_path_mult(
    const TSEnv *env,
    float x0, float y0,
    float x1, float y1
) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1e-4f) return 1.0f;

    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;
    const int paper_walls = (env->spec.rule_flags & TS_RULE_PAPER_WALLS) != 0u;
    int pierces_left = paper_walls ? 1 : 0;
    float mult = 1.0f;
    float cur_x = x0;
    float cur_y = y0;
    float rem = dist;

    for (int iter = 0; iter < 12 && rem > 1e-3f; ++iter) {
        uint8_t ht = TS_TILE_EMPTY;
        float tw = raycast_tiles(env->tiles, cur_x, cur_y, ux, uy, rem, &ht, NULL, NULL);
        if (ht == TS_TILE_EMPTY || tw >= rem - 1e-3f) {
            return mult;
        }
        if (ht == TS_TILE_THIN_COVER) {
            float pre_t = fmaxf(0.0f, tw - 1e-3f);
            uint8_t pre_tile = tile_at(
                env->tiles,
                (int)floorf(cur_x + ux * pre_t),
                (int)floorf(cur_y + uy * pre_t)
            );
            if (paper_walls && (pre_tile == TS_TILE_THIN_COVER || pierces_left > 0)) {
                if (pre_tile != TS_TILE_THIN_COVER) {
                    pierces_left--;
                    mult *= 0.5f;
                }
                float step_d = tw + 1e-3f;
                cur_x += ux * step_d;
                cur_y += uy * step_d;
                rem -= step_d;
                continue;
            }
            return 0.0f;
        }
        return 0.0f;
    }
    return 0.0f;
}

/* Floor-blast waist-high cover check (NO TS_LOW_COVER_SHOOTER_R exemption!):
 * Returns 1 iff segment (blast -> victim) traverses a LOW_COVER cell (strictly after the
 * blast origin cell) whose center is within TS_LOW_COVER_TARGET_R (1.45 m) of the victim. */
TS_HD static int blast_crosses_low_cover(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1
) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist2 = dx * dx + dy * dy;
    if (dist2 < 1e-8f) return 0;

    float dist = sqrtf(dist2);
    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;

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

    const float max_target_d2 = TS_LOW_COVER_TARGET_R * TS_LOW_COVER_TARGET_R;
    float t = 0.0f;

    for (int iter = 0; iter < 64; ++iter) {
        if (side_x < side_y) {
            t = side_x;
            side_x += delta_x;
            map_x += step_x;
        } else {
            t = side_y;
            side_y += delta_y;
            map_y += step_y;
        }
        if (t >= dist) {
            break;
        }
        if (tile_at(tiles, map_x, map_y) == TS_TILE_LOW_COVER) {
            float cx = (float)map_x + 0.5f;
            float cy = (float)map_y + 0.5f;
            float dtx = cx - x1;
            float dty = cy - y1;
            if (dtx * dtx + dty * dty <= max_target_d2) {
                return 1;
            }
        }
    }
    return 0;
}

/* #269 Item 7: 3D floor-blast vertical occlusion over LOW_COVER (height TS_LOW_COVER_HEIGHT_M = 0.90 m).
 * Returns 1 iff the 3D segment (x0, y0, z0) -> (x1, y1, z1) traverses at least one LOW_COVER cell
 * strictly after the blast origin cell (chord > 1e-4 m so exact-corner grazes and endpoint FP drift
 * never trigger false cover) where the segment dips below the barrier top. Writes the minimum
 * distance from (x1, y1) to any occluding LOW_COVER tile center into *out_min_dist. */
TS_HD static int blast_low_cover_occludes_z(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    float *out_min_dist
) {
    if (out_min_dist) *out_min_dist = 0.0f;
    const float h = TS_LOW_COVER_HEIGHT_M - TS_SIGHT_Z_EPS;
    if (z0 >= h && z1 >= h) return 0;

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

    int hit = 0;
    float best_d2 = 1e30f;
    float t_in = 0.0f;

    for (int iter = 0; iter < 280; ++iter) {
        float t_out = fminf(fminf(side_x, side_y), dist);
        if (iter > 0 && (t_out - t_in) > 1e-4f &&
            tile_at(tiles, map_x, map_y) == TS_TILE_LOW_COVER) {
            float z_in = z0 + dz_per_m * t_in;
            float z_out = z0 + dz_per_m * t_out;
            if (fminf(z_in, z_out) < h) {
                float cx = (float)map_x + 0.5f;
                float cy = (float)map_y + 0.5f;
                float dtx = cx - x1;
                float dty = cy - y1;
                float d2 = dtx * dtx + dty * dty;
                if (!hit || d2 < best_d2) {
                    best_d2 = d2;
                    hit = 1;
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

    if (hit && out_min_dist) *out_min_dist = sqrtf(best_d2);
    return hit;
}

TS_HD static inline int ts_seg_intersects_circle(
    float ax, float ay, float bx, float by, float cx, float cy, float r
) {
    float dx = bx - ax;
    float dy = by - ay;
    float len2 = dx * dx + dy * dy;
    float t = 0.0f;
    if (len2 > 1e-8f) {
        t = clampf(((cx - ax) * dx + (cy - ay) * dy) / len2, 0.0f, 1.0f);
    }
    float px = ax + dx * t - cx;
    float py = ay + dy * t - cy;
    return (px * px + py * py) <= (r * r);
}

/* CTDE reward-only gate (never exposed in observations): returns 1 when an enemy smoke
 * sits on/near a bomb site, hides a nearby unoccluded enemy, or intersects an unobstructed
 * sightline between an alive ally and alive enemy (prevents empty-corner HE farming). */
TS_HD TS_NOINLINE static int ts_he_smoke_is_tactical(
    const TSEnv *env, const TSSmoke *sm, uint8_t thrower_team
) {
    /* Use full bloom footprint so freshly popped mid-bloom enemy smokes aren't under-counted. */
    const float sm_r = fmaxf(sm->radius, env->spec.smoke_radius);
    const float ra = env->site_a_r + sm_r + TS_HE_SMOKE_DISP_SITE_MARGIN;
    float dax = sm->x - env->site_a_x;
    float day = sm->y - env->site_a_y;
    if (dax * dax + day * day <= ra * ra) return 1;

    const float rb = env->site_b_r + sm_r + TS_HE_SMOKE_DISP_SITE_MARGIN;
    float dbx = sm->x - env->site_b_x;
    float dby = sm->y - env->site_b_y;
    if (dbx * dbx + dby * dby <= rb * rb) return 1;

    const float er = sm_r + TS_HE_SMOKE_DISP_ENEMY_R;
    const float er2 = er * er;
    const int n_agents = (int)env->n_agents;
    for (int j = 0; j < n_agents; ++j) {
        const TSAgent *e = &env->agents[j];
        if (!e->alive || e->team == thrower_team) continue;
        float dx = e->x - sm->x;
        float dy = e->y - sm->y;
        float d2 = dx * dx + dy * dy;
        if (d2 <= er2) {
            if (d2 < 1e-8f) return 1;
            float d = sqrtf(d2);
            uint8_t ht = TS_TILE_EMPTY;
            raycast_tiles(env->tiles, sm->x, sm->y, dx / d, dy / d, d, &ht, NULL, NULL);
            if (ht == TS_TILE_EMPTY) return 1;
        }
    }

    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (!a->alive || a->team != thrower_team) continue;
        for (int j = 0; j < n_agents; ++j) {
            const TSAgent *e = &env->agents[j];
            if (!e->alive || e->team == thrower_team) continue;
            if (!ts_seg_intersects_circle(a->x, a->y, e->x, e->y, sm->x, sm->y, sm_r)) continue;
            float dx = e->x - a->x;
            float dy = e->y - a->y;
            float d2 = dx * dx + dy * dy;
            if (d2 < 1e-8f) return 1;
            float d = sqrtf(d2);
            uint8_t ht = TS_TILE_EMPTY;
            raycast_tiles(env->tiles, a->x, a->y, dx / d, dy / d, d, &ht, NULL, NULL);
            if (ht == TS_TILE_EMPTY) return 1;
        }
    }
    return 0;
}

/* CTDE reward-only gate (never exposed in observations): returns 1 when a breached door lies
 * on a bomb-site approach (within site_r + 6.0 m) or has an unoccluded alive enemy within 10.0 m
 * (evaluated against intact tiles BEFORE damage_door_cell shatters the doorway). */
TS_HD TS_NOINLINE static int ts_he_door_is_tactical(
    const TSEnv *env, float cx, float cy, int dtx, int dty, uint8_t thrower_team
) {
    const float ra = env->site_a_r + TS_HE_DOOR_SITE_MARGIN;
    float dax = cx - env->site_a_x;
    float day = cy - env->site_a_y;
    if (dax * dax + day * day <= ra * ra) return 1;

    const float rb = env->site_b_r + TS_HE_DOOR_SITE_MARGIN;
    float dbx = cx - env->site_b_x;
    float dby = cy - env->site_b_y;
    if (dbx * dbx + dby * dby <= rb * rb) return 1;

    const float er2 = TS_HE_DOOR_ENEMY_R * TS_HE_DOOR_ENEMY_R;
    const int n_agents = (int)env->n_agents;
    for (int j = 0; j < n_agents; ++j) {
        const TSAgent *e = &env->agents[j];
        if (!e->alive || e->team == thrower_team) continue;
        float dx = cx - e->x;
        float dy = cy - e->y;
        float d2 = dx * dx + dy * dy;
        if (d2 > er2) continue;
        if (d2 < 1e-8f) return 1;
        float d = sqrtf(d2);
        float inv_d = 1.0f / d;
        uint8_t ht = TS_TILE_EMPTY;
        int hit_mx = -1, hit_my = -1;
        raycast_tiles_ex(
            env->tiles, e->x, e->y, dx * inv_d, dy * inv_d,
            d + 0.05f, &ht, NULL, NULL, &hit_mx, &hit_my
        );
        if (ht == TS_TILE_EMPTY) return 1;
        if (ht == TS_TILE_DOOR) {
            int adx = hit_mx - dtx;
            if (adx < 0) adx = -adx;
            int ady = hit_my - dty;
            if (ady < 0) ady = -ady;
            if (adx + ady <= 1) return 1;
        }
    }
    return 0;
}

TS_HD TS_NOINLINE static void detonate_he(TSEnv *env, TSFlash *fl, float *env_rew) {
    const float prev_vx = fl->vx;
    const float prev_vy = fl->vy;
    fl->ttl = 0u;
    fl->vx = 0.0f;
    fl->vy = 0.0f;
    fl->popped = 1u;

    /* Ensure detonation origin is never trapped inside a waist-high Jersey barrier */
    eject_from_low_cover(env->tiles, &fl->x, &fl->y, prev_vx, prev_vy);

    const int owner = (fl->owner < env->n_agents) ? (int)fl->owner : -1;
    const uint32_t flags = env->spec.rule_flags;
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const int ff_on = (flags & TS_RULE_FRIENDLY_FIRE) != 0u;
    const float suppress_mult =
        (env->spec.suppress_mult_q4 == 0u ? 16.0f : (float)env->spec.suppress_mult_q4) * (1.0f / 16.0f);
    const float heavy_sup = (flags & TS_RULE_HEAVY_SUPPRESS) ? 1.5f : 1.0f;

    /* Pass A1 (read-only against unmodified env->tiles): scan-order-invariant door collection */
    int breach_tx[36];
    int breach_ty[36];
    int n_breach = 0;
    const float door_r2 = TS_HE_DOOR_RADIUS * TS_HE_DOOR_RADIUS;
    int tx0 = (int)floorf(fl->x - TS_HE_DOOR_RADIUS);
    int tx1 = (int)floorf(fl->x + TS_HE_DOOR_RADIUS);
    int ty0 = (int)floorf(fl->y - TS_HE_DOOR_RADIUS);
    int ty1 = (int)floorf(fl->y + TS_HE_DOOR_RADIUS);
    const int he_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    if (tx0 < 0) tx0 = 0;
    if (tx1 >= he_dim) tx1 = he_dim - 1;
    if (ty0 < 0) ty0 = 0;
    if (ty1 >= he_dim) ty1 = he_dim - 1;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            if (env->tiles[ty * TS_MAP_W + tx] != TS_TILE_DOOR) continue;
            float cx = (float)tx + 0.5f;
            float cy = (float)ty + 0.5f;
            float ddx = cx - fl->x;
            float ddy = cy - fl->y;
            float d2 = ddx * ddx + ddy * ddy;
            if (d2 > door_r2) continue;

            int eligible = 0;
            if (d2 < 1e-8f) {
                eligible = 1;
            } else {
                float d = sqrtf(d2);
                float inv_d = 1.0f / d;
                uint8_t ht = TS_TILE_EMPTY;
                int hit_mx = -1, hit_my = -1;
                raycast_tiles_ex(
                    env->tiles, fl->x, fl->y, ddx * inv_d, ddy * inv_d,
                    d + 0.05f, &ht, NULL, NULL, &hit_mx, &hit_my
                );
                if (ht == TS_TILE_DOOR) {
                    int adx = hit_mx - tx;
                    if (adx < 0) adx = -adx;
                    int ady = hit_my - ty;
                    if (ady < 0) ady = -ady;
                    if (adx + ady <= 1) {
                        eligible = 1;
                    }
                }
            }
            if (eligible && n_breach < 36) {
                breach_tx[n_breach] = tx;
                breach_ty[n_breach] = ty;
                n_breach++;
            }
        }
    }

    /* Pass B: smoke-transparent blast damage, shield/cover/armor, suppression & eliminations
     * resolved against intact wooden doors BEFORE Pass A2 shatters them (docs/mechanics-guide.md). */
    const float r_outer2 = TS_HE_RADIUS * TS_HE_RADIUS;
    const int n_agents = (int)env->n_agents;
    for (int j = 0; j < n_agents; ++j) {
        TSAgent *v = &env->agents[j];
        if (!v->alive) continue;
        float dx = v->x - fl->x;
        float dy = v->y - fl->y;
        float d2 = dx * dx + dy * dy;
        if (d2 > r_outer2) continue;

        const int is_self = (j == owner);
        const int is_teammate = (v->team == fl->team && !is_self);
        if (is_teammate && !ff_on) continue;

        float path_mult = blast_path_mult(env, fl->x, fl->y, v->x, v->y);
        if (path_mult <= 0.0f) continue;

        float dist = sqrtf(d2);
        float t_fo = clampf(
            (dist - TS_HE_INNER_RADIUS) / (TS_HE_RADIUS - TS_HE_INNER_RADIUS),
            0.0f, 1.0f
        );
        float raw_dmg = (TS_HE_MAX_DMG - (TS_HE_MAX_DMG - TS_HE_MIN_DMG) * t_fo) * path_mult;

        /* 1. Breacher Frontal Ballistic Shield (±48 deg, 50% absorb + concussive stagger) */
        float dmg_after_shield = raw_dmg;
        int shield_hit = 0;
        if (v->shield_up && v->shield_hp > 0.0f) {
            int frontal_shield = 1;
            if (d2 > 1e-8f) {
                float inv_d = 1.0f / dist;
                float sdot = ts_cosf(v->aim_rad) * (-dx * inv_d) + ts_sinf(v->aim_rad) * (-dy * inv_d);
                frontal_shield = (sdot >= TS_SHIELD_COS_LIM);
            }
            if (frontal_shield) {
                shield_hit = 1;
                float s_absorb = raw_dmg * TS_HE_SHIELD_ABSORB_FRAC;
                if (s_absorb > v->shield_hp) s_absorb = v->shield_hp;
                v->shield_hp -= s_absorb;
                if (v->shield_hp < 0.0f) v->shield_hp = 0.0f;
                dmg_after_shield = raw_dmg - s_absorb;
                if (!is_self) {
                    env->stats.shield_blocks++;
                    if (v->team == 0u) env->stats.shield_blocks_blue++;
                    else env->stats.shield_blocks_red++;
                    emit_event_detail(env, TS_EV_SHIELD_BLOCK, j, owner, 0u, TS_EVD_HE);
                }
                /* Concussive stagger: drop shield & update low nibble ONLY (preserve muzzle_reveal) */
                v->shield_up = 0u;
                if (realism && ts_get_shield_raise_cd(v) < TS_SHIELD_RAISE_CD) {
                    ts_set_shield_raise_cd(v, TS_SHIELD_RAISE_CD);
                }
            }
        }

        /* 2. Waist-high directional LOW_COVER (floor-blast check, mutually exclusive with shield) */
        const int dyn_move = (flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
        const int is_diving = dyn_move && v->evade_ticks > 0u && v->evade_kind == TS_EVADE_DIVE;
        const int is_prone_profile = (v->crouched >= TS_POSTURE_PRONE) || is_diving;
        float cover_mult = 1.0f;
        if (!shield_hit) {
            if (is_prone_profile) {
                /* #269 Item 7: geometry-derived 3D blast occlusion for prone/diving bodies (0.35 m)
                 * behind 0.90 m LOW_COVER. Direct shrapnel is stopped across the full blast radius,
                 * while diffracted overpressure wraps from near pocket (<= 1.45 m) to far (>= 3.0 m). */
                float min_cov_d = 0.0f;
                if (v->vault_ticks == 0u &&
                    blast_low_cover_occludes_z(env->tiles, fl->x, fl->y, TS_HE_BLAST_Z,
                                               v->x, v->y, TS_SIGHT_Z_PRONE, &min_cov_d)) {
                    float u = clampf(
                        (min_cov_d - TS_LOW_COVER_TARGET_R) /
                        (TS_HE_COVER_WRAP_DIST - TS_LOW_COVER_TARGET_R),
                        0.0f, 1.0f
                    );
                    float near_m = realism ? TS_HE_PRONE_COVER_REALISM : TS_HE_PRONE_COVER_LEGACY;
                    float far_m = realism ? TS_HE_PRONE_FAR_COVER_REALISM : TS_HE_PRONE_FAR_COVER_LEGACY;
                    cover_mult = near_m + (far_m - near_m) * u;
                    env->stats.cover_blocks++;
                    if (v->team == 0u) env->stats.cover_blocks_blue++;
                    else env->stats.cover_blocks_red++;
                }
            } else if (blast_crosses_low_cover(env->tiles, fl->x, fl->y, v->x, v->y)) {
                if (realism) {
                    cover_mult = v->crouched ? TS_COVER_DMG_CROUCH_REALISM : TS_COVER_DMG_STAND_REALISM;
                } else {
                    cover_mult = v->crouched ? 0.35f : 0.50f;
                }
                env->stats.cover_blocks++;
                if (v->team == 0u) env->stats.cover_blocks_blue++;
                else env->stats.cover_blocks_red++;
            }
        }
        /* RFC #188 M2: in the open, prone or diving bodies sit under the upward frag cone (0.60x);
         * behind LOW_COVER, 3D sandbag shielding already supersedes it without double-stacking. */
        if (dyn_move && is_prone_profile) {
            cover_mult = fminf(cover_mult, TS_DYN_HE_PRONE_MULT);
        }

        /* 3. Kevlar Armor (helmet untouched; no flank mult; clamp cover * 0.70 >= TS_COVER_ARMOR_FLOOR,
         * never exceeding cover_mult so wearing Kevlar behind deep cover cannot increase HP damage). */
        const float prev_hp = v->hp;
        const float prev_armor = v->armor;
        float dmg;
        if (v->armor > 0.0f) {
            float eff_mult = cover_mult * 0.70f;
            if (eff_mult < TS_COVER_ARMOR_FLOOR) eff_mult = TS_COVER_ARMOR_FLOOR;
            if (eff_mult > cover_mult) eff_mult = cover_mult;
            float unarmored = dmg_after_shield * cover_mult;
            float hp_target = dmg_after_shield * eff_mult;
            float armor_absorb = (unarmored > hp_target) ? (unarmored - hp_target) : 0.0f;
            if (armor_absorb > v->armor) {
                armor_absorb = v->armor;
                dmg = unarmored - armor_absorb;
            } else {
                dmg = hp_target;
            }
            v->armor = fmaxf(0.0f, v->armor - armor_absorb);
        } else {
            dmg = dmg_after_shield * cover_mult;
        }

        const float armor_lost = prev_armor - v->armor;
        const float hp_lost = fminf(prev_hp, dmg);
        const float actual_dmg = hp_lost + armor_lost;
        const float util_dmg_frac = hp_lost / fmaxf(1.0f, v->max_hp);
        const uint8_t was_suppressed = (v->suppression >= TS_SUPPRESS_ASSIST_MIN) ? 1u : 0u;

        if (dmg > 0.0f) {
            v->calm_ticks = 0u;
            float dmg_frac = dmg / fmaxf(1.0f, v->max_hp);
            if (is_self) {
                env->stats.he_self_dmg += actual_dmg;
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= (0.15f + 0.20f * dmg_frac);
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] -=
                        (TS_HE_UTIL_SELF_FLAT + TS_HE_UTIL_SELF_DMG_REW * util_dmg_frac);
                }
            } else if (is_teammate) {
                env->stats.he_ff_dmg += actual_dmg;
                env->stats.friendly_fire_hits++;
                emit_event_detail(env, TS_EV_FRIENDLY_FIRE, owner, j, 0u, TS_EVD_HE);
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.25f;
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] -=
                        (TS_HE_UTIL_FF_FLAT + TS_HE_UTIL_FF_DMG_REW * util_dmg_frac);
                }
                float delta_sup = TS_HE_SUPPRESS_MAX * (raw_dmg / TS_HE_MAX_DMG) * suppress_mult * heavy_sup;
                v->suppression = fminf(1.0f, v->suppression + delta_sup);
                v->suppress_calm_ticks = 0u;
            } else {
                if (fl->team == 0u) env->stats.he_enemy_dmg_blue += actual_dmg;
                else env->stats.he_enemy_dmg_red += actual_dmg;
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.25f * dmg_frac;
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] += TS_HE_UTIL_DMG_REW * util_dmg_frac;
                }
                env_rew[j * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.20f * dmg_frac;
                float delta_sup = TS_HE_SUPPRESS_MAX * (raw_dmg / TS_HE_MAX_DMG) * suppress_mult * heavy_sup;
                v->suppression = fminf(1.0f, v->suppression + delta_sup);
                v->suppress_calm_ticks = 0u;
                if (owner >= 0) {
                    v->last_suppressor = (uint8_t)owner;
                    v->last_suppress_tick = env->tick;
                }
                ts_record_hit_dir(v, fl->x, fl->y);
            }
        }

        v->hp -= dmg;
        if (v->hp <= 0.0f) {
            if (v->team != fl->team) {
                uint8_t kf = 0u;
                if (v->reload_cd > 0u) kf |= TS_EVF_VICTIM_RELOADING;
                if (v->blind_ticks > 0u) kf |= TS_EVF_VICTIM_BLINDED;
                if (was_suppressed) kf |= TS_EVF_VICTIM_SUPPRESSED;
                emit_event_detail(env, TS_EV_KILL, owner, j, kf, TS_EVD_HE);
                if (fl->team == 0u) {
                    env->stats.kills_blue++;
                    env->stats.he_kills_blue++;
                } else {
                    env->stats.kills_red++;
                    env->stats.he_kills_red++;
                }
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.50f;
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] += TS_HE_UTIL_KILL_REW;
                }
                ts_award_flash_assist(env, env_rew, owner, v);
            } else if (is_self) {
                emit_event_detail(env, TS_EV_FRIENDLY_FIRE, owner, owner, 0u, TS_EVD_HE);
                env->stats.he_self_kills++;
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.50f;
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] -= TS_HE_UTIL_SELF_KILL_PEN;
                }
            } else {
                env->stats.he_team_kills++;
                if (owner >= 0) {
                    env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] -= TS_HE_UTIL_TK_PEN;
                }
            }

            ts_record_observed_death(env, j);
            ts_mark_death_alert(v);
            ts_set_last_blinder(v, -1);
            v->blind_ticks = 0u;
            v->hp = 0.0f;
            v->alive = 0u;
            v->vault_ticks = 0u;
            v->crouched = 0u;
            v->shield_up = 0u;
            v->healing_target = -1;
            v->draw_cd = 0u;
            v->melee_anim_ticks = 0u;
            v->rustle_cd = 0u;
            ts_clear_dyn_state(v);
            ts_set_tag_ticks(v, 0u);
            ts_set_muzzle_reveal(v, 0u);
            ts_drop_weapon_on_death(env, v);
        }
    }

    /* Pass C: CS2-style blast-dispersed smoke clouds (after Pass B, strictly BEFORE Pass A2
     * so closed wooden doors and solid walls block shockwave dispersal on the breach tick).
     * Distance-graded TTL truncation (core 8 t / 0.40 s -> edge 20 t / 1.00 s) triggers the
     * viewer's ragged smoke dissolve with zero ABI delta and zero post-blast canister embers. */
    if ((flags & TS_RULE_HE_GRENADES) != 0u) {
        const float r_smoke2 = TS_HE_RADIUS * TS_HE_RADIUS;
        int smoke_disp_rewarded = 0;
        for (int s = 0; s < TS_MAX_SMOKES; ++s) {
            TSSmoke *sm = &env->smokes[s];
            if (!sm->active) continue;
            float sdx = sm->x - fl->x;
            float sdy = sm->y - fl->y;
            float sd2 = sdx * sdx + sdy * sdy;
            if (sd2 > r_smoke2) continue;
            float path_mult = blast_path_mult(env, fl->x, fl->y, sm->x, sm->y);
            if (path_mult <= 0.0f) continue;
            float sd = sqrtf(sd2);
            float t_sm = clampf(
                (sd - TS_HE_INNER_RADIUS) / (TS_HE_RADIUS - TS_HE_INNER_RADIUS),
                0.0f, 1.0f
            );
            uint16_t target_ttl = (uint16_t)(
                (float)TS_HE_SMOKE_TTL_CORE +
                (float)(TS_HE_SMOKE_TTL_EDGE - TS_HE_SMOKE_TTL_CORE) * t_sm + 0.5f
            );
            if (sm->ttl <= target_ttl) continue;
            uint16_t cut = (uint16_t)floorf((float)(sm->ttl - target_ttl) * path_mult + 0.5f);
            if (cut > sm->ttl) cut = sm->ttl;
            sm->ttl = (uint16_t)(sm->ttl - cut);
            /* Non-farmable CTDE utility credit: enemy smoke only, >= 2.0 s cut, tactical
             * site/enemy/sightline gate, and strictly once per HE detonation. */
            if (owner >= 0 && !smoke_disp_rewarded &&
                sm->team != fl->team && cut >= TS_HE_SMOKE_DISP_MIN_CUT &&
                ts_he_smoke_is_tactical(env, sm, fl->team)) {
                env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] += TS_HE_UTIL_SMOKE_DISP_REW;
                smoke_disp_rewarded = 1;
            }
        }
    }

    /* Pass A2 (deferred): evaluate tactical flags against intact doors BEFORE shattering any
     * collected doorway (scan-order-invariant), then shatter after Pass B (each 2-tile doorway once). */
    uint8_t door_tactical[36];
    for (int b = 0; b < n_breach; ++b) {
        door_tactical[b] = (owner >= 0 && env->agents[owner].alive)
            ? (uint8_t)ts_he_door_is_tactical(
                env, (float)breach_tx[b] + 0.5f, (float)breach_ty[b] + 0.5f,
                breach_tx[b], breach_ty[b], fl->team
            )
            : 0u;
    }
    int door_breach_rewarded = 0;
    for (int b = 0; b < n_breach; ++b) {
        int breached = damage_door_cell(
            env, breach_tx[b], breach_ty[b], TS_DOOR_INIT_HP, fl->team, owner, TS_EVD_HE
        );
        env->stats.he_doors_breached += (uint16_t)breached;
        if (breached && door_tactical[b] && !door_breach_rewarded) {
            env_rew[owner * TS_NUM_REW_COMPS + TS_REW_UTILITY] += TS_HE_UTIL_DOOR_BREACH_REW;
            door_breach_rewarded = 1;
        }
    }

    emit_sound(
        env, fl->x, fl->y,
        TS_HE_BLAST_SOUND_RADIUS * env->spec.sound_range_mult,
        TS_HE_BLAST_SOUND_TTL, fl->team, TS_SOUND_HE_BLAST, fl->owner
    );
}

