/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Collision Resolution & Event Spawners
 * ============================================================================ */

TS_HD static void resolve_tile_collision_dim(
    const uint8_t *tiles, int dim, float *px, float *py, float *vx, float *vy
) {
    const float r = TS_AGENT_RADIUS;
    float x = *px;
    float y = *py;

    int tx0 = (int)floorf(x - r);
    int tx1 = (int)floorf(x + r);
    int ty0 = (int)floorf(y - r);
    int ty1 = (int)floorf(y + r);

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            if (!tile_blocks_move(tile_at(tiles, tx, ty))) continue;
            float cx = clampf(x, (float)tx, (float)(tx + 1));
            float cy = clampf(y, (float)ty, (float)(ty + 1));
            float dx = x - cx;
            float dy = y - cy;
            float d2 = dx * dx + dy * dy;
            if (d2 < r * r) {
                if (d2 > 1e-8f) {
                    float d = sqrtf(d2);
                    float nx = dx / d;
                    float ny = dy / d;
                    float push = r - d;
                    x += nx * push;
                    y += ny * push;
                    float vn = (*vx) * nx + (*vy) * ny;
                    if (vn < 0.0f) {
                        *vx -= vn * nx;
                        *vy -= vn * ny;
                    }
                } else {
                    /* Center inside tile: push out along nearest edge */
                    float dl = x - (float)tx;
                    float dr = (float)(tx + 1) - x;
                    float dt = y - (float)ty;
                    float db = (float)(ty + 1) - y;
                    float m = dl;
                    int side = 0;
                    if (dr < m) { m = dr; side = 1; }
                    if (dt < m) { m = dt; side = 2; }
                    if (db < m) { side = 3; }
                    if (side == 0) { x = (float)tx - r; if (*vx > 0.0f) *vx = 0.0f; }
                    else if (side == 1) { x = (float)(tx + 1) + r; if (*vx < 0.0f) *vx = 0.0f; }
                    else if (side == 2) { y = (float)ty - r; if (*vy > 0.0f) *vy = 0.0f; }
                    else { y = (float)(ty + 1) + r; if (*vy < 0.0f) *vy = 0.0f; }
                }
            }
        }
    }

    *px = clampf(x, 1.0f + r, (float)(dim - 1) - r);
    *py = clampf(y, 1.0f + r, (float)(dim - 1) - r);
}

TS_HD static inline void resolve_tile_collision(const uint8_t *tiles, float *px, float *py, float *vx, float *vy) {
    resolve_tile_collision_dim(tiles, TS_MAP_W, px, py, vx, vy);
}

/* S3.1 Smooth Navigation: CS/Source-style tangential corner-bevel slide.
 * Invoked ONLY under TS_RULE_SMOOTH_NAV when tile collision pushes back against
 * an actively moving agent (exec_move != 0) and stalls forward progress.
 * Probes laterally in two wall-safe steps (+0.65m for doorframes/corners, +1.05m
 * for 1-tile LOW_COVER pillars) so it never tunnels through thin walls and never
 * jitters along flat walls (>= 3 tiles wide). Always finishes with resolve_tile_collision.
 * TS_NOINLINE keeps the cold stall-only corner-slide (and its 5 tile-collision probes)
 * out of step_env; empty on C99 host builds so CPU codegen is unchanged. */
TS_HD TS_NOINLINE static void apply_smooth_nav_corner_slide_dim(
    const uint8_t *tiles,
    int dim,
    float pre_x, float pre_y,
    float mdx, float mdy,
    float want_step,
    int agent_idx,
    float *px, float *py,
    float *vx, float *vy
) {
    if (want_step <= 1e-4f) return;
    const float tx = -mdy;
    const float ty = mdx;
    const float cur_x = *px;
    const float cur_y = *py;

    float best_side = 0.0f;
    float l1x = cur_x, l1y = cur_y;
    float l2x = cur_x, l2y = cur_y;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int p = 0; p < 2; ++p) {
        float step_lat = (p == 0) ? 0.65f : 0.40f; /* cumulative: 0.65m, 1.05m */
        float dvx = 0.0f, dvy = 0.0f;

        /* Wall-safe incremental lateral step before probing +0.30m forward */
        l1x += tx * step_lat;
        l1y += ty * step_lat;
        resolve_tile_collision_dim(tiles, dim, &l1x, &l1y, &dvx, &dvy);
        float p1x = l1x + mdx * 0.30f;
        float p1y = l1y + mdy * 0.30f;
        dvx = 0.0f; dvy = 0.0f;
        resolve_tile_collision_dim(tiles, dim, &p1x, &p1y, &dvx, &dvy);
        float fwd1 = (p1x - pre_x) * mdx + (p1y - pre_y) * mdy;

        l2x -= tx * step_lat;
        l2y -= ty * step_lat;
        dvx = 0.0f; dvy = 0.0f;
        resolve_tile_collision_dim(tiles, dim, &l2x, &l2y, &dvx, &dvy);
        float p2x = l2x + mdx * 0.30f;
        float p2y = l2y + mdy * 0.30f;
        dvx = 0.0f; dvy = 0.0f;
        resolve_tile_collision_dim(tiles, dim, &p2x, &p2y, &dvx, &dvy);
        float fwd2 = (p2x - pre_x) * mdx + (p2y - pre_y) * mdy;

        if (fwd1 > 0.08f || fwd2 > 0.08f) {
            if (fwd1 > fwd2 + 0.02f) {
                best_side = 1.0f;
            } else if (fwd2 > fwd1 + 0.02f) {
                best_side = -1.0f;
            } else {
                float vt = (*vx) * tx + (*vy) * ty;
                if (vt > 0.15f) best_side = 1.0f;
                else if (vt < -0.15f) best_side = -1.0f;
                else best_side = ((agent_idx & 1) == 0) ? 1.0f : -1.0f;
            }
            break;
        }
    }

    if (best_side == 0.0f) return;

    float sx = best_side * tx;
    float sy = best_side * ty;
    float slide_step = 0.85f * want_step;
    *px += sx * slide_step;
    *py += sy * slide_step;
    float slide_spd = 0.85f * (want_step * (float)TS_PHYSICS_HZ);
    *vx = (*vx) * 0.5f + sx * slide_spd * 0.5f;
    *vy = (*vy) * 0.5f + sy * slide_spd * 0.5f;
    resolve_tile_collision_dim(tiles, dim, px, py, vx, vy);
}

TS_HD static inline void apply_smooth_nav_corner_slide(
    const uint8_t *tiles,
    float pre_x, float pre_y,
    float mdx, float mdy,
    float want_step,
    int agent_idx,
    float *px, float *py,
    float *vx, float *vy
) {
    apply_smooth_nav_corner_slide_dim(tiles, TS_MAP_W, pre_x, pre_y, mdx, mdy, want_step, agent_idx, px, py, vx, vy);
}

TS_HD static inline uint8_t ts_sound_priority_tier(uint8_t kind) {
    switch (kind) {
        case 1u:
        case 4u:
        case 5u:
        case TS_SOUND_HE_WARN:
        case TS_SOUND_HE_BLAST:
            return 2u;
        case 0u:
        case 2u:
        case 3u:
        case TS_SOUND_SITE_CHANNEL:
        case TS_SOUND_WEAPON_DRAW:
            return 1u;
        case 6u:
        case TS_SOUND_CQB_RUSTLE:
        case TS_SOUND_MELEE:
        default:
            return 0u;
    }
}

/* TS_NOINLINE keeps the sound-slot scan out of 20+ step_env/combat call sites; empty on C99. */
TS_HD TS_NOINLINE static void emit_sound(
    TSEnv *env, float x, float y, float radius,
    uint16_t ttl, uint8_t team, uint8_t kind, uint8_t owner
) {
    if (radius <= 0.0f) return;
    int slot = -1;
    if ((env->spec.rule_flags & (TS_RULE_SMOKE_CQB_LOS | TS_RULE_AMMO_CQB)) != 0u) {
        const uint8_t new_tier = ts_sound_priority_tier(kind);
        uint8_t best_tier = 0xFFu;
        uint16_t best_ttl = 0xFFFFu;
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int i = 0; i < TS_MAX_SOUNDS; ++i) {
            if (!env->sounds[i].active) {
                slot = i;
                break;
            }
            uint8_t cand_tier = ts_sound_priority_tier(env->sounds[i].kind);
            uint16_t cand_ttl = env->sounds[i].ttl;
            if (cand_tier < new_tier || (cand_tier == new_tier && cand_ttl < ttl)) {
                if (slot < 0 || cand_tier < best_tier ||
                    (cand_tier == best_tier && cand_ttl < best_ttl)) {
                    best_tier = cand_tier;
                    best_ttl = cand_ttl;
                    slot = i;
                }
            }
        }
        if (slot < 0) return;
    } else {
        uint16_t min_ttl = 0xFFFFu;
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int i = 0; i < TS_MAX_SOUNDS; ++i) {
            if (!env->sounds[i].active) {
                slot = i;
                break;
            }
            if (env->sounds[i].ttl < min_ttl) {
                min_ttl = env->sounds[i].ttl;
                slot = i;
            }
        }
    }
    if (slot >= 0) {
        TSSound *s = &env->sounds[slot];
        s->x = x;
        s->y = y;
        s->radius = radius;
        s->ttl = ttl;
        s->team = team;
        s->kind = kind;
        s->active = 1;
        s->owner = owner;
    }
}

/* TS_NOINLINE keeps the smoke-slot scan out of step_env; empty on C99. */
TS_HD TS_NOINLINE static void spawn_smoke(TSEnv *env, float x, float y, float radius, uint16_t ttl, uint8_t team) {
    int slot = -1;
    uint16_t min_ttl = 0xFFFFu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int i = 0; i < TS_MAX_SMOKES; ++i) {
        if (!env->smokes[i].active) {
            slot = i;
            break;
        }
        if (env->smokes[i].ttl < min_ttl) {
            min_ttl = env->smokes[i].ttl;
            slot = i;
        }
    }
    if (slot >= 0) {
        TSSmoke *sm = &env->smokes[slot];
        sm->x = x;
        sm->y = y;
        sm->radius = radius;
        sm->ttl = ttl;
        sm->team = team;
        sm->active = 1;
    }
}

/* TS_NOINLINE keeps the ping dedup/slot scan out of step_env; empty on C99. */
TS_HD TS_NOINLINE static void spawn_ping(TSEnv *env, float x, float y, uint16_t ttl, uint8_t team) {
    int start = 0;
    int end = TS_MAX_PINGS;
    if (env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) {
        /* M4: Partition 4 ping slots per team (0..3 engine-blue/displayed Red, 4..7 engine-red/displayed Blue) & 4m spatial deduplication */
        int half = TS_MAX_PINGS / 2;
        start = (team == 0u) ? 0 : half;
        end = start + half;
        const float dedup_r2 = TS_PING_DEDUP_RADIUS * TS_PING_DEDUP_RADIUS;
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int i = start; i < end; ++i) {
            TSPing *p = &env->pings[i];
            if (!p->active || p->team != team) continue;
            float dx = p->x - x;
            float dy = p->y - y;
            if (dx * dx + dy * dy <= dedup_r2) {
                p->x = x;
                p->y = y;
                p->ttl = ttl;
                return;
            }
        }
    }
    int slot = -1;
    uint16_t min_ttl = 0xFFFFu;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int i = start; i < end; ++i) {
        if (!env->pings[i].active) {
            slot = i;
            break;
        }
        if (env->pings[i].ttl < min_ttl) {
            min_ttl = env->pings[i].ttl;
            slot = i;
        }
    }
    if (slot >= 0) {
        TSPing *p = &env->pings[slot];
        p->x = x;
        p->y = y;
        p->ttl = ttl;
        p->team = team;
        p->active = 1;
    }
}

TS_HD static inline uint8_t scaled_mag_for_weapon(const TSMutatorSpec *spec, uint8_t weapon) {
    if (weapon == TS_WEAPON_KNIFE) return 1u;
    const TSWeaponSpec *w = &WEAPONS[weapon < TS_NUM_WEAPONS ? weapon : 0u];
    uint8_t mq4 = (spec->mag_mult_q4 == 0u) ? 16u : spec->mag_mult_q4;
    int scaled_mag = ((int)w->mag_size * (int)mq4 + 8) / 16;
    if (scaled_mag < 1) scaled_mag = 1;
    if (scaled_mag > 255) scaled_mag = 255;
    return (uint8_t)scaled_mag;
}

TS_HD static inline uint8_t scaled_reserve_for_weapon(const TSMutatorSpec *spec, uint8_t weapon) {
    if (weapon >= TS_WEAPON_KNIFE) return 0u;
    uint8_t mq4 = (spec->mag_mult_q4 == 0u) ? 16u : spec->mag_mult_q4;
    int scaled_res = ((int)WEAPON_INIT_RESERVE[weapon] * (int)mq4 + 8) / 16;
    if (scaled_res < 1) scaled_res = 1;
    if (scaled_res > 255) scaled_res = 255;
    return (uint8_t)scaled_res;
}

TS_HD static inline uint8_t ts_active_reserve(const TSAgent *a) {
    if (a->active_slot == TS_SLOT_PRIMARY) return a->primary_reserve;
    if (a->active_slot == TS_SLOT_PISTOL) return a->pistol_reserve;
    return 0u;
}

TS_HD static inline uint8_t ts_get_primary_mag(const TSAgent *a) {
    if (a->active_slot == TS_SLOT_PRIMARY) return a->ammo;
    if (a->active_slot == TS_SLOT_PISTOL) return a->stowed_mag;
    return 0u;
}

TS_HD static inline uint8_t ts_get_pistol_mag(const TSAgent *a) {
    if (a->active_slot == TS_SLOT_PISTOL) return a->ammo;
    if (a->active_slot == TS_SLOT_PRIMARY) return a->stowed_mag;
    return 0u;
}

/* Start a weapon reload. Under TS_RULE_SHOTGUN_SHELL_RELOAD, the Breacher's pump
 * shotgun loads one shell every TS_SHOTGUN_SHELL_TICKS (9t) plus a final
 * TS_SHOTGUN_RACK_TICKS (8t) pump rack only when the gun started empty.
 * max_reload is set to the planned reload duration so so[33] = reload_cd / max_reload
 * stays normalized in (0, 1] and max_reload % 9 uniquely encodes rack (0 or 8). */
TS_HD static inline void ts_begin_reload(const TSEnv *env, TSAgent *a, const TSWeaponSpec *w) {
    const int ammo_cqb = ((env->spec.rule_flags & TS_RULE_AMMO_CQB) != 0u);
    if (ammo_cqb) {
        if (a->weapon == TS_WEAPON_KNIFE || a->draw_cd > 0u || ts_active_reserve(a) == 0u) {
            return;
        }
    }
    if ((env->spec.rule_flags & TS_RULE_SHOTGUN_SHELL_RELOAD) != 0u &&
        a->weapon == TS_WEAPON_SHOTGUN &&
        a->ammo < a->max_ammo) {
        uint32_t missing = (uint32_t)(a->max_ammo - a->ammo);
        if (ammo_cqb && missing > (uint32_t)a->primary_reserve) {
            missing = (uint32_t)a->primary_reserve;
        }
        if (missing == 0u) return;
        uint32_t rack = (a->ammo == 0u) ? TS_SHOTGUN_RACK_TICKS : 0u;
        uint32_t max_shells = (rack > 0u)
            ? ((255u - TS_SHOTGUN_RACK_TICKS) / TS_SHOTGUN_SHELL_TICKS)
            : (255u / TS_SHOTGUN_SHELL_TICKS);
        if (missing > max_shells) missing = max_shells;
        uint8_t total = (uint8_t)(missing * TS_SHOTGUN_SHELL_TICKS + rack);
        a->reload_cd = total;
        a->max_reload = total;
    } else {
        a->reload_cd = w->reload_ticks;
        a->max_reload = w->reload_ticks;
    }
}

/* Issue #1447: shared manual-reload legality check used by ts_request_manual_reload,
 * in-step TS_RELOAD_ACT_RELOAD, and ts_batch_compute_reload_mask (CPU & CUDA). */
TS_HD static inline int ts_can_manual_reload(const TSEnv *env, const TSAgent *a) {
    if (!a->alive) return 0;
    if (a->reload_cd > 0u || a->ammo >= a->max_ammo) return 0;
    /* RFC #188: no reload initiation while the weapon-ready lock is active */
    if ((env->spec.rule_flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u && ts_dyn_gun_locked(a)) return 0;
    if ((env->spec.rule_flags & TS_RULE_AMMO_CQB) != 0u) {
        if (a->weapon == TS_WEAPON_KNIFE || a->draw_cd > 0u || ts_active_reserve(a) == 0u) {
            return 0;
        }
    }
    return 1;
}

/* Phase 2: append one privileged CTDE event to this tick's ring (dropped + flagged when full). */
TS_HD static void emit_event_detail(
    TSEnv *env, uint8_t kind, int actor, int target, uint8_t flags, uint8_t detail
) {
    if (env->event_count >= TS_MAX_EVENTS) {
        env->event_overflow = 1u;
        return;
    }
    TSEvent *ev = &env->events[env->event_count++];
    ev->kind = kind;
    ev->tick = env->tick;
    ev->actor = (actor >= 0 && actor < (int)env->n_agents) ? (uint8_t)actor : TS_EV_NONE_AGENT;
    ev->target = (target >= 0 && target < (int)env->n_agents) ? (uint8_t)target : TS_EV_NONE_AGENT;
    ev->flags = flags;
    if (ev->actor != TS_EV_NONE_AGENT) {
        const TSAgent *a = &env->agents[ev->actor];
        ev->x = a->x;
        ev->y = a->y;
        ev->team = a->team;
    } else {
        ev->x = 0.0f;
        ev->y = 0.0f;
        ev->team = 0xFFu;
    }
    ev->detail = detail;
    /* §6.10 stealth telemetry: count flank kills (outside victim's prev_vis_mask) */
    if (kind == TS_EV_KILL && (env->spec.rule_flags & TS_RULE_TEAM_COMMS) != 0u &&
        ev->actor != TS_EV_NONE_AGENT && ev->target != TS_EV_NONE_AGENT) {
        const TSAgent *killer = &env->agents[ev->actor];
        const TSAgent *victim = &env->agents[ev->target];
        if (killer->team != victim->team) {
            uint8_t ktm = killer->team & 1u;
            env->comms.stats.total_kills[ktm]++;
            int ts_v = (int)env->spec.team_size;
            int kslot = (killer->team == 0u) ? (int)ev->actor : ((int)ev->actor - ts_v);
            if (kslot >= 0 && kslot < ts_v &&
                (((ts_get_prev_vis(victim) >> (uint32_t)kslot) & 1u) == 0u)) {
                env->comms.stats.flank_kills[ktm]++;
            }
        }
    }
}

TS_HD static inline void emit_event(TSEnv *env, uint8_t kind, int actor, int target, uint8_t flags) {
    emit_event_detail(env, kind, actor, target, flags, TS_EVD_NONE);
}

TS_HD static void emit_site_event(TSEnv *env, uint8_t kind, uint8_t site_id, uint8_t team, uint16_t tick) {
    if (env->event_count >= TS_MAX_EVENTS) {
        env->event_overflow = 1u;
        return;
    }
    TSEvent *ev = &env->events[env->event_count++];
    ev->kind = kind;
    ev->tick = tick;
    ev->actor = TS_EV_NONE_AGENT;
    ev->target = TS_EV_NONE_AGENT;
    ev->flags = site_id;
    ev->team = team;
    if (site_id == 1u) {
        ev->x = env->site_a_x;
        ev->y = env->site_a_y;
    } else if (site_id == 2u) {
        ev->x = env->site_b_x;
        ev->y = env->site_b_y;
    } else {
        ev->x = 0.0f;
        ev->y = 0.0f;
    }
    ev->detail = TS_EVD_NONE;
}

/* Returns 1 if the doorway shattered on this call (0 if already shattered or still intact).
 * TS_NOINLINE keeps the bounded flood-fill door sync out of step_env/ballistics/HE; empty on C99. */
TS_HD TS_NOINLINE static int damage_door_cell(
    TSEnv *env, int tx, int ty, uint8_t dmg, uint8_t team, int actor, uint8_t ev_detail
) {
    if ((unsigned)tx >= TS_MAP_W || (unsigned)ty >= TS_MAP_H) return 0;
    int idx = ty * TS_MAP_W + tx;
    if (env->tiles[idx] != TS_TILE_DOOR) return 0;

    uint8_t hp = env->door_hp[idx];
    uint8_t next_hp = (hp > dmg) ? (uint8_t)(hp - dmg) : 0u;

    /* Bounded 4-connected flood-fill (<= 8 contiguous TS_TILE_DOOR cells, zero heap alloc)
     * so 1x2 and 2x2 doorways sync HP and shatter completely with zero diagonal orphan tile. */
    TS_LOCAL_CONST int DX[4] = { 1, -1, 0, 0 };
    TS_LOCAL_CONST int DY[4] = { 0, 0, 1, -1 };
    int qx[8];
    int qy[8];
    int q_head = 0;
    int q_tail = 1;
    qx[0] = tx;
    qy[0] = ty;
    while (q_head < q_tail && q_tail < 8) {
        int cx = qx[q_head];
        int cy = qy[q_head];
        q_head++;
        for (int k = 0; k < 4 && q_tail < 8; ++k) {
            int nx = cx + DX[k];
            int ny = cy + DY[k];
            if ((unsigned)nx >= TS_MAP_W || (unsigned)ny >= TS_MAP_H) continue;
            if (env->tiles[ny * TS_MAP_W + nx] != TS_TILE_DOOR) continue;
            int seen = 0;
            for (int j = 0; j < q_tail; ++j) {
                if (qx[j] == nx && qy[j] == ny) {
                    seen = 1;
                    break;
                }
            }
            if (!seen) {
                qx[q_tail] = nx;
                qy[q_tail] = ny;
                q_tail++;
            }
        }
    }

    for (int j = 0; j < q_tail; ++j) {
        int jidx = qy[j] * TS_MAP_W + qx[j];
        env->door_hp[jidx] = next_hp;
        if (next_hp == 0u) {
            env->tiles[jidx] = TS_TILE_EMPTY;
        }
    }

    if (next_hp == 0u) {
        env->stats.doors_breached++;
        emit_event_detail(env, TS_EV_DOOR_BREACH, actor, -1, 0u, ev_detail);
        env->map_dirty = 1u;
        emit_sound(
            env, (float)tx + 0.5f, (float)ty + 0.5f,
            16.0f * env->spec.sound_range_mult, 16u, team, 4u,
            (actor >= 0 && actor < TS_MAX_AGENTS) ? (uint8_t)actor : 0xFFu
        );
        return 1;
    }
    return 0;
}

