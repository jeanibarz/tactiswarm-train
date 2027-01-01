/* Included by sim/tactiswarm_core.c — do not compile standalone. */

TS_HD static inline float ts_door_pen_mult(uint8_t weapon) {
    switch (weapon) {
        case TS_WEAPON_SHOTGUN: return TS_DOOR_PEN_MULT_SHOTGUN;
        case TS_WEAPON_CARBINE: return TS_DOOR_PEN_MULT_CARBINE;
        case TS_WEAPON_DMR:     return TS_DOOR_PEN_MULT_DMR;
        case TS_WEAPON_PISTOL:  return TS_DOOR_PEN_MULT_PISTOL;
        default:                return 0.0f;
    }
}

/* Returns 1 if a solid wall (or second distinct door / opaque THIN_COVER without PAPER_WALLS)
 * blocks shooter -> target. Smoke, waist-high LOW_COVER, and 1 contiguous wooden DOOR span
 * do NOT block suppression (matches hitscan door wallbang). */
TS_HD static int wall_blocks_suppression(const TSEnv *env, float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1e-4f) return 0;

    float inv_d = 1.0f / dist;
    float ux = dx * inv_d;
    float uy = dy * inv_d;
    const int paper_walls = (env->spec.rule_flags & TS_RULE_PAPER_WALLS) != 0u;

    float cx = x0;
    float cy = y0;
    float rem = dist;
    int door_used = 0;
    int thin_used = 0;
    for (int iter = 0; iter < 16 && rem > 1e-3f; ++iter) {
        uint8_t ht = TS_TILE_EMPTY;
        float t_hit = raycast_tiles(env->tiles, cx, cy, ux, uy, rem, &ht, NULL, NULL);
        if (ht == TS_TILE_EMPTY || t_hit >= rem - 1e-3f) {
            return 0;
        }
        float back = fminf(t_hit * 0.5f, 2e-3f);
        uint8_t pre_tile = tile_at(env->tiles, (int)floorf(cx + ux * (t_hit - back)),
                                   (int)floorf(cy + uy * (t_hit - back)));
        if (ht == TS_TILE_DOOR && (pre_tile == TS_TILE_DOOR || !door_used)) {
            if (pre_tile != TS_TILE_DOOR) door_used = 1;
        } else if (ht == TS_TILE_THIN_COVER && paper_walls &&
                   (pre_tile == TS_TILE_THIN_COVER || !thin_used)) {
            if (pre_tile != TS_TILE_THIN_COVER) thin_used = 1;
        } else {
            return 1;
        }
        float sd = t_hit + 1e-3f;
        cx += ux * sd;
        cy += uy * sd;
        rem -= sd;
    }
    return 1;
}

/* RFC #188 role walk speed (m/s) and slicing-the-pie ceiling. */
TS_HD static inline float ts_dyn_role_walk_speed(const TSEnv *env, const TSAgent *a) {
    return TS_WALK_SPEED * ROLE_SPEED_MULT[a->role < 3 ? a->role : 0] * env->spec.speed_mult;
}

/* 1 when the agent is braced for steady aim: crouched, prone or leaning on a wall corner (M8). */
TS_HD static inline int ts_dyn_braced(const TSEnv *env, const TSAgent *a, float spd) {
    if (a->crouched) return 1;
    if (spd > TS_LEAN_BRACE_SPEED) return 0;
    float lx, ly;
    int lean_side = 0;
    compute_lean_pose_agent(env, env->tiles, a, &lx, &ly, &lean_side);
    return lean_side != 0;
}

/* Steady-aim fraction for dispersion: a DMR is fully tight from TS_DYN_SCOPE_STEADY_Q8 on while
 * the rest of the bar settles the scope for extra damage at range. */
TS_HD static inline float ts_dyn_steadiness(const TSAgent *a) {
    if (a->weapon == TS_WEAPON_DMR) {
        return fminf(1.0f, (float)a->steady_focus_q8 * (1.0f / (float)TS_DYN_SCOPE_STEADY_Q8));
    }
    return (float)a->steady_focus_q8 * (1.0f / 255.0f);
}

/* DMR focus update: settles between shots when planted, not reloading or shifting posture.
 * Turning subtracts focus per degree and pinning holds focus at or below TS_DYN_SCOPE_PINNED_Q8.
 * Stopping it while the rifle cycles was tried and measured: nobody ever reached the bonus in real
 * matches. */
TS_HD static inline uint32_t ts_dyn_scope_focus(
    const TSEnv *env, const TSAgent *a, float spd, float d_aim_rad
) {
    if (spd > TS_DYN_PLANTED_SPEED || a->reload_cd > 0u || ts_posture_shift_ticks(a) != 0u) {
        return 0u;
    }
    float q = (float)a->steady_focus_q8;
    if (a->turn_bloom < TS_DYN_PLANTED_MAX_BLOOM) {
        q += (float)(ts_dyn_braced(env, a, spd) ? TS_DYN_SCOPE_STEP_BRACED : TS_DYN_SCOPE_STEP_STAND);
    }
    q -= TS_DYN_SCOPE_TURN_COST * fabsf(d_aim_rad) * TS_RAD2DEG;
    if (q < 0.0f) q = 0.0f;
    const float cap = (a->suppression >= TS_DYN_SCOPE_PINNED_SUPP)
        ? (float)TS_DYN_SCOPE_PINNED_Q8
        : 255.0f;
    return (uint32_t)fminf(q, cap);
}

/* Scoped DMR payoff in [0, 1]: zero at or below BONUS_Q8 or closer than RANGE_MIN. */
TS_HD static inline float ts_dyn_scope_payoff(uint8_t focus_q8, float range_m) {
    if ((uint32_t)focus_q8 <= TS_DYN_SCOPE_BONUS_Q8) return 0.0f;
    const float settle = (float)((uint32_t)focus_q8 - TS_DYN_SCOPE_BONUS_Q8) /
                         (float)(255u - TS_DYN_SCOPE_BONUS_Q8);
    const float dist = clampf(
        (range_m - TS_DYN_SCOPE_RANGE_MIN) / (TS_DYN_SCOPE_RANGE_FULL - TS_DYN_SCOPE_RANGE_MIN),
        0.0f, 1.0f
    );
    return settle * dist;
}

/* RFC #188 §3.2 three-zone movement dispersion with progressive steady-aim focus.
 * Displacement zone (spd > pie_max): steeper speed_term = r * (0.55 + 0.80 r).
 * Slicing-the-pie zone (0.5 < spd <= pie_max): 0.60x move spread.
 * Steady-aim stance multiplier: standing lerp(1.00, 0.55, f), crouched / wall-braced lerp(0.70, 0.45, f),
 * prone lerp(0.45, 0.35, f) with f = ts_dyn_steadiness(a) (q / 255, or min(1, q / 128) on the DMR so
 * spread finishes tightening before the scope settles). */
TS_HD static inline float ts_dyn_spread_rad(
    const TSEnv *env, const TSAgent *a, const TSWeaponSpec *w, float sm, float spd, float speed_ratio
) {
    const float pie_max = TS_DYN_PIE_MAX_FRAC * ts_dyn_role_walk_speed(env, a);
    float move_term;
    if (spd > pie_max) {
        move_term = w->move_rad * (speed_ratio * (0.55f + 0.80f * speed_ratio));
    } else {
        move_term = w->move_rad * (speed_ratio * (0.35f + 0.65f * speed_ratio)) * TS_DYN_PIE_MOVE_MULT;
    }
    float base_spread = (w->base_rad + move_term + a->recoil_bloom + a->turn_bloom) * sm;
    const float f = ts_dyn_steadiness(a);
    float stance_mult;
    if (a->vault_ticks > 0u) {
        stance_mult = TS_VAULT_SPREAD_MULT;
    } else if (ts_posture_shift_ticks(a) != 0u) {
        stance_mult = TS_POSTURE_SHIFT_SPREAD_MULT;
    } else if (a->crouched >= TS_POSTURE_PRONE) {
        stance_mult = 0.45f + (0.35f - 0.45f) * f;
    } else if (ts_dyn_braced(env, a, spd)) {
        stance_mult = 0.70f + (0.45f - 0.70f) * f;
    } else {
        stance_mult = 1.00f + (0.55f - 1.00f) * f;
    }
    return (base_spread + a->suppression * TS_SUPPRESS_SPREAD_RAD) * stance_mult;
}

/* RFC #188 progressive steady-aim focus (once per tick, before the tick's spread refresh).
 * Displacement zone or a weapon-ready lock resets focus to 0. A DMR uses ts_dyn_scope_focus (it keeps
 * settling between shots and loses focus with turn angle). Other weapons hold at most 128 in the pie
 * zone (reset when turning > 5 deg/t) and ramp +43/t standing or +64/t braced when planted and calm
 * (turn_bloom < 0.05 rad). Firing updates focus in the fire pass. */
TS_HD static inline void ts_dyn_update_steady_focus(const TSEnv *env, TSAgent *a, float d_aim_rad) {
    const float spd = sqrtf(a->vx * a->vx + a->vy * a->vy);
    const float pie_max = TS_DYN_PIE_MAX_FRAC * ts_dyn_role_walk_speed(env, a);
    uint32_t q = a->steady_focus_q8;
    if (ts_dyn_gun_locked(a) || a->draw_cd > 0u || a->vault_ticks > 0u || spd > pie_max) {
        q = 0u;
    } else if (a->weapon == TS_WEAPON_DMR) {
        q = ts_dyn_scope_focus(env, a, spd, d_aim_rad);
    } else if (spd > TS_DYN_PLANTED_SPEED) {
        if (fabsf(d_aim_rad) > TS_DYN_PIE_MAX_DAIM) {
            q = 0u;
        } else {
            uint32_t step = ts_dyn_braced(env, a, spd) ? TS_DYN_FOCUS_STEP_BRACED : TS_DYN_FOCUS_STEP_STAND;
            q = q + step;
            if (q > TS_DYN_PIE_FOCUS_CAP) q = TS_DYN_PIE_FOCUS_CAP;
        }
    } else if (a->turn_bloom < TS_DYN_PLANTED_MAX_BLOOM) {
        uint32_t step = ts_dyn_braced(env, a, spd) ? TS_DYN_FOCUS_STEP_BRACED : TS_DYN_FOCUS_STEP_STAND;
        q = q + step;
        if (q > 255u) q = 255u;
    }
    a->steady_focus_q8 = (uint8_t)q;
}

TS_HD static inline float compute_spread_rad(const TSEnv *env, const TSAgent *a) {
    if (env->spec.rule_flags & TS_RULE_NO_SPREAD) {
        return 0.0f;
    }
    if (a->weapon == TS_WEAPON_KNIFE) {
        return 0.0f;
    }
    const int realism = (env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
    float sm = (env->spec.spread_mult_q4 == 0u ? 16.0f : (float)env->spec.spread_mult_q4) * (1.0f / 16.0f);
    float max_spd = fmaxf(0.1f, TS_SPRINT_SPEED * env->spec.speed_mult);
    float spd = sqrtf(a->vx * a->vx + a->vy * a->vy);
    float speed_ratio = fminf(1.0f, spd / max_spd);
    float speed_term = realism
        ? (speed_ratio * (0.35f + 0.65f * speed_ratio))
        : (speed_ratio * speed_ratio);
    const int dyn_move = (env->spec.rule_flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
    if (dyn_move) {
        return ts_dyn_spread_rad(env, a, w, sm, spd, speed_ratio);
    }
    float base_spread = (w->base_rad + w->move_rad * speed_term + a->recoil_bloom + a->turn_bloom) * sm;
    float stance_mult = (a->vault_ticks > 0u) ? TS_VAULT_SPREAD_MULT
                      : (ts_posture_shift_ticks(a) != 0u) ? TS_POSTURE_SHIFT_SPREAD_MULT
                      : (a->crouched >= TS_POSTURE_PRONE) ? TS_PRONE_SPREAD_MULT
                      : (a->crouched ? TS_CROUCH_SPREAD_MULT : 1.0f);
    if (realism && a->vault_ticks == 0u) {
        /* M8.2: Wall-braced accuracy when leaning while stationary/slow (<= 1.5 m/s) */
        if (spd <= TS_LEAN_BRACE_SPEED && stance_mult > TS_LEAN_SPREAD_MULT) {
            float lx, ly;
            int lean_side = 0;
            compute_lean_pose_agent(env, env->tiles, a, &lx, &ly, &lean_side);
            if (lean_side != 0) {
                stance_mult = TS_LEAN_SPREAD_MULT;
            }
        }
        /* B1: Sight-settled first-shot focus (0.55x spread after >= 8 calm idle ticks) */
        if (spd <= TS_FIRST_SHOT_MAX_SPEED &&
            a->turn_bloom < TS_FIRST_SHOT_MAX_BLOOM &&
            a->idle_no_fire_ticks >= TS_FIRST_SHOT_IDLE_TICKS) {
            stance_mult *= TS_FIRST_SHOT_FOCUS_MULT;
        }
    }
    return (base_spread + a->suppression * TS_SUPPRESS_SPREAD_RAD) * stance_mult;
}

TS_HD static void ts_equip_slot(
    TSEnv *env, int agent_idx, uint8_t target_slot, uint8_t draw_ticks, int emit_draw_sound
) {
    TSAgent *a = &env->agents[agent_idx];
    if (target_slot >= 3u || target_slot == a->active_slot) return;

    const uint8_t prev_slot = a->active_slot;
    a->reload_cd = 0u;

    if (target_slot == TS_SLOT_PRIMARY) {
        uint8_t pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
        uint8_t new_mag = a->stowed_mag;
        a->stowed_mag = (prev_slot == TS_SLOT_PISTOL) ? a->ammo : 0u;
        a->active_slot = TS_SLOT_PRIMARY;
        a->weapon = pw;
        a->max_ammo = scaled_mag_for_weapon(&env->spec, pw);
        a->ammo = (new_mag <= a->max_ammo) ? new_mag : a->max_ammo;
        a->max_reload = WEAPONS[pw].reload_ticks;
    } else if (target_slot == TS_SLOT_PISTOL) {
        uint8_t new_mag = a->stowed_mag;
        a->stowed_mag = (prev_slot == TS_SLOT_PRIMARY) ? a->ammo : 0u;
        a->active_slot = TS_SLOT_PISTOL;
        a->weapon = TS_WEAPON_PISTOL;
        a->max_ammo = scaled_mag_for_weapon(&env->spec, TS_WEAPON_PISTOL);
        a->ammo = (new_mag <= a->max_ammo) ? new_mag : a->max_ammo;
        a->max_reload = WEAPONS[TS_WEAPON_PISTOL].reload_ticks;
    } else {
        a->stowed_mag = 0u;
        a->active_slot = TS_SLOT_KNIFE;
        a->weapon = TS_WEAPON_KNIFE;
        a->ammo = 1u;
        a->max_ammo = 1u;
        a->max_reload = 0u;
    }

    a->draw_cd = draw_ticks;
    if (a->fire_cd > draw_ticks) a->fire_cd = draw_ticks;
    a->recoil_bloom = 0.0f;
    a->idle_no_fire_ticks = 0u;
    a->steady_focus_q8 = 0u;
    a->shield_up = 0u;
    a->spread_rad = compute_spread_rad(env, a);

    if (emit_draw_sound) {
        emit_sound(
            env, a->x, a->y,
            TS_WEAPON_DRAW_SOUND_RADIUS * env->spec.sound_range_mult,
            TS_WEAPON_DRAW_SOUND_TTL, a->team, TS_SOUND_WEAPON_DRAW, (uint8_t)agent_idx
        );
    }
}

TS_HD static int try_scavenge_drop(TSEnv *env, int agent_idx, int is_auto) {
    TSAgent *a = &env->agents[agent_idx];
    if (!a->alive) return 0;
    const int ammo_cqb = ((env->spec.rule_flags & TS_RULE_AMMO_CQB) != 0u);
    if (ammo_cqb) {
        if (is_auto && (a->scavenge_cd > 0u || ts_get_primary_mag(a) > 0u || a->primary_reserve > 0u)) {
            return 0;
        }
    } else {
        if (is_auto && (a->scavenge_cd > 0u || (a->ammo != 0u && a->reload_cd <= 8u))) return 0;
    }
    if (!env->has_active_drops) return 0;

    int best = -1;
    float best_d2 = TS_DROP_PICKUP_RANGE * TS_DROP_PICKUP_RANGE;
    for (int d = 0; d < TS_MAX_DROPS; ++d) {
        const TSDroppedWeapon *dw = &env->drops[d];
        if (!dw->active || (dw->ammo == 0u && dw->reserve_ammo == 0u)) continue;
        float dx = dw->x - a->x;
        float dy = dw->y - a->y;
        float d2 = dx * dx + dy * dy;
        if (d2 <= best_d2) {
            best_d2 = d2;
            best = d;
        }
    }
    if (best < 0) return 0;

    TSDroppedWeapon *dw = &env->drops[best];
    uint8_t new_weapon = (dw->weapon < 3u) ? dw->weapon : 0u;

    if (!ammo_cqb) {
        uint8_t new_ammo = dw->ammo;
        uint8_t old_weapon = a->weapon;
        uint8_t old_ammo = a->ammo;

        if (old_ammo > 0u) {
            dw->x = a->x;
            dw->y = a->y;
            dw->weapon = old_weapon;
            dw->ammo = old_ammo;
            dw->reserve_ammo = 0u;
            dw->active = 1u;
        } else {
            dw->active = 0u;
            dw->ammo = 0u;
            dw->reserve_ammo = 0u;
        }

        uint8_t new_max_ammo = scaled_mag_for_weapon(&env->spec, new_weapon);
        a->weapon = new_weapon;
        a->max_ammo = new_max_ammo;
        a->ammo = (new_ammo <= new_max_ammo) ? new_ammo : new_max_ammo;
        a->reload_cd = 0u;
        a->max_reload = WEAPONS[new_weapon].reload_ticks;
        a->fire_cd = 0u;
        a->scavenge_cd = TS_SCAVENGE_CD;
        if (new_weapon != TS_WEAPON_SHOTGUN) {
            a->shield_up = 0u;
        }
        a->recoil_bloom = 0.0f;
        a->idle_no_fire_ticks = 0u;
        a->steady_focus_q8 = 0u;
        a->spread_rad = compute_spread_rad(env, a);
        env->stats.weapons_scavenged++;
        emit_event(env, TS_EV_SCAVENGE, agent_idx, -1, 0u);

        uint8_t any = 0u;
        for (int d = 0; d < TS_MAX_DROPS; ++d) {
            if (env->drops[d].active) { any = 1u; break; }
        }
        env->has_active_drops = any;
        return 1;
    }

    /* Slice C2b reserve-preserving scavenge */
    uint8_t old_pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
    uint8_t old_pmag = ts_get_primary_mag(a);
    uint8_t old_pres = a->primary_reserve;
    uint8_t new_ammo = dw->ammo;
    uint8_t new_res = dw->reserve_ammo;

    if (new_weapon == old_pw) {
        uint8_t max_pmag = scaled_mag_for_weapon(&env->spec, new_weapon);
        uint8_t max_pres = scaled_reserve_for_weapon(&env->spec, new_weapon);
        if (old_pmag == 0u && old_pres == 0u) {
            uint8_t p_mag = (new_ammo <= max_pmag) ? new_ammo : max_pmag;
            uint8_t p_res = (new_res <= max_pres) ? new_res : max_pres;
            a->primary_reserve = p_res;
            dw->active = 0u;
            dw->ammo = 0u;
            dw->reserve_ammo = 0u;
            if (a->active_slot == TS_SLOT_PRIMARY) {
                a->weapon = new_weapon;
                a->ammo = p_mag;
                a->max_ammo = max_pmag;
                a->reload_cd = 0u;
                a->max_reload = WEAPONS[new_weapon].reload_ticks;
                a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
                if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
                a->recoil_bloom = 0.0f;
                a->idle_no_fire_ticks = 0u;
                a->steady_focus_q8 = 0u;
                a->shield_up = 0u;
            } else if (a->active_slot == TS_SLOT_PISTOL) {
                a->stowed_mag = p_mag;
            } else {
                a->active_slot = TS_SLOT_PRIMARY;
                a->weapon = new_weapon;
                a->ammo = p_mag;
                a->max_ammo = max_pmag;
                a->max_reload = WEAPONS[new_weapon].reload_ticks;
                a->stowed_mag = 0u;
                a->reload_cd = 0u;
                a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
                if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
                a->recoil_bloom = 0.0f;
                a->idle_no_fire_ticks = 0u;
                a->steady_focus_q8 = 0u;
                a->shield_up = 0u;
                emit_sound(
                    env, a->x, a->y,
                    TS_WEAPON_DRAW_SOUND_RADIUS * env->spec.sound_range_mult,
                    TS_WEAPON_DRAW_SOUND_TTL, a->team, TS_SOUND_WEAPON_DRAW, (uint8_t)agent_idx
                );
            }
        } else {
            uint32_t avail = (uint32_t)dw->ammo + (uint32_t)dw->reserve_ammo;
            if (a->primary_reserve < max_pres && avail > 0u) {
                uint32_t need = (uint32_t)(max_pres - a->primary_reserve);
                uint32_t take = (avail < need) ? avail : need;
                a->primary_reserve = (uint8_t)(a->primary_reserve + take);
                uint32_t from_res = (take <= (uint32_t)dw->reserve_ammo) ? take : (uint32_t)dw->reserve_ammo;
                dw->reserve_ammo = (uint8_t)(dw->reserve_ammo - from_res);
                uint32_t rem = take - from_res;
                if (rem > 0u) {
                    dw->ammo = (dw->ammo > rem) ? (uint8_t)(dw->ammo - rem) : 0u;
                }
                if (dw->ammo == 0u && dw->reserve_ammo == 0u) {
                    dw->active = 0u;
                }
            } else if (dw->ammo > old_pmag) {
                uint8_t put_mag = (new_ammo <= max_pmag) ? new_ammo : max_pmag;
                dw->ammo = old_pmag;
                if (dw->ammo == 0u && dw->reserve_ammo == 0u) {
                    dw->active = 0u;
                }
                if (a->active_slot == TS_SLOT_PRIMARY) {
                    a->ammo = put_mag;
                    a->reload_cd = 0u;
                    a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
                    if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
                    a->recoil_bloom = 0.0f;
                    a->idle_no_fire_ticks = 0u;
                    a->steady_focus_q8 = 0u;
                    a->shield_up = 0u;
                } else if (a->active_slot == TS_SLOT_PISTOL) {
                    a->stowed_mag = put_mag;
                } else {
                    a->active_slot = TS_SLOT_PRIMARY;
                    a->weapon = new_weapon;
                    a->ammo = put_mag;
                    a->max_ammo = max_pmag;
                    a->max_reload = WEAPONS[new_weapon].reload_ticks;
                    a->stowed_mag = 0u;
                    a->reload_cd = 0u;
                    a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
                    if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
                    a->recoil_bloom = 0.0f;
                    a->idle_no_fire_ticks = 0u;
                    a->steady_focus_q8 = 0u;
                    a->shield_up = 0u;
                    emit_sound(
                        env, a->x, a->y,
                        TS_WEAPON_DRAW_SOUND_RADIUS * env->spec.sound_range_mult,
                        TS_WEAPON_DRAW_SOUND_TTL, a->team, TS_SOUND_WEAPON_DRAW, (uint8_t)agent_idx
                    );
                }
            } else {
                return 0;
            }
        }
    } else {
        /* Different-weapon drop */
        if (old_pmag > 0u || old_pres > 0u) {
            dw->x = a->x;
            dw->y = a->y;
            dw->weapon = old_pw;
            dw->ammo = old_pmag;
            dw->reserve_ammo = old_pres;
            dw->active = 1u;
        } else {
            dw->ammo = 0u;
            dw->reserve_ammo = 0u;
            dw->active = 0u;
        }

        uint8_t max_new_mag = scaled_mag_for_weapon(&env->spec, new_weapon);
        uint8_t max_new_res = scaled_reserve_for_weapon(&env->spec, new_weapon);
        uint8_t clamped_mag = (new_ammo <= max_new_mag) ? new_ammo : max_new_mag;
        a->primary_weapon = new_weapon;
        a->primary_reserve = (new_res <= max_new_res) ? new_res : max_new_res;

        if (a->active_slot == TS_SLOT_PRIMARY) {
            a->weapon = new_weapon;
            a->ammo = clamped_mag;
            a->max_ammo = max_new_mag;
            a->reload_cd = 0u;
            a->max_reload = WEAPONS[new_weapon].reload_ticks;
            a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
            if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
            a->recoil_bloom = 0.0f;
            a->idle_no_fire_ticks = 0u;
            a->steady_focus_q8 = 0u;
            a->shield_up = 0u;
        } else if (a->active_slot == TS_SLOT_PISTOL) {
            a->stowed_mag = clamped_mag;
        } else {
            a->active_slot = TS_SLOT_PRIMARY;
            a->weapon = new_weapon;
            a->ammo = clamped_mag;
            a->max_ammo = max_new_mag;
            a->max_reload = WEAPONS[new_weapon].reload_ticks;
            a->stowed_mag = 0u;
            a->reload_cd = 0u;
            a->draw_cd = TS_SCAVENGE_DRAW_TICKS;
            if (a->fire_cd > TS_SCAVENGE_DRAW_TICKS) a->fire_cd = TS_SCAVENGE_DRAW_TICKS;
            a->recoil_bloom = 0.0f;
            a->idle_no_fire_ticks = 0u;
            a->steady_focus_q8 = 0u;
            a->shield_up = 0u;
            emit_sound(
                env, a->x, a->y,
                TS_WEAPON_DRAW_SOUND_RADIUS * env->spec.sound_range_mult,
                TS_WEAPON_DRAW_SOUND_TTL, a->team, TS_SOUND_WEAPON_DRAW, (uint8_t)agent_idx
            );
        }
    }

    a->scavenge_cd = TS_SCAVENGE_CD;
    a->spread_rad = compute_spread_rad(env, a);
    env->stats.weapons_scavenged++;
    emit_event(env, TS_EV_SCAVENGE, agent_idx, -1, 0u);

    uint8_t any = 0u;
    for (int d = 0; d < TS_MAX_DROPS; ++d) {
        if (env->drops[d].active) { any = 1u; break; }
    }
    env->has_active_drops = any;
    return 1;
}

TS_HD static int try_start_cardinal_vault(TSEnv *env, int agent_idx, uint8_t move_dir) {
    /* Cardinal directions ONLY: E=1, N=3, W=5, S=7 (never diagonals!) */
    int cdx = 0, cdy = 0;
    if (move_dir == 1u) { cdx = 1; }
    else if (move_dir == 3u) { cdy = -1; }
    else if (move_dir == 5u) { cdx = -1; }
    else if (move_dir == 7u) { cdy = 1; }
    else return 0;

    TSAgent *a = &env->agents[agent_idx];
    if (!a->alive || a->vault_ticks > 0u || a->stamina < TS_VAULT_STAMINA) return 0;

    int cur_tx = (int)floorf(a->x);
    int cur_ty = (int)floorf(a->y);
    int cov_x = (int)floorf(a->x + (float)cdx * TS_VAULT_ADJ_DIST);
    int cov_y = (int)floorf(a->y + (float)cdy * TS_VAULT_ADJ_DIST);
    if (cov_x == cur_tx && cov_y == cur_ty) return 0;
    if (tile_at(env->tiles, cov_x, cov_y) != TS_TILE_LOW_COVER) return 0;

    /* Ensure agent center is <= 1.10 m from the LOW_COVER tile AABB */
    float cx = clampf(a->x, (float)cov_x, (float)(cov_x + 1));
    float cy = clampf(a->y, (float)cov_y, (float)(cov_y + 1));
    float adx = a->x - cx;
    float ady = a->y - cy;
    if (adx * adx + ady * ady > TS_VAULT_ADJ_DIST * TS_VAULT_ADJ_DIST) return 0;

    /* Landing cell +2 tiles ahead (immediately beyond LOW_COVER) must be in-bounds, walkable & unoccupied */
    int land_x = cov_x + cdx;
    int land_y = cov_y + cdy;
    if (land_x <= 0 || land_x >= TS_MAP_W - 1 || land_y <= 0 || land_y >= TS_MAP_H - 1) return 0;
    if (tile_blocks_move(tile_at(env->tiles, land_x, land_y))) return 0;

    float land_cx = (float)land_x + 0.5f;
    float land_cy = (float)land_y + 0.5f;
    const float occ_r2 = 1.15f * 1.15f;
    const int n_agents = (int)env->n_agents;
    for (int j = 0; j < n_agents; ++j) {
        if (j == agent_idx || !env->agents[j].alive) continue;
        float odx = env->agents[j].x - land_cx;
        float ody = env->agents[j].y - land_cy;
        if (odx * odx + ody * ody < occ_r2) return 0;
    }

    a->vault_ticks = TS_VAULT_TICKS;
    a->vault_start_x = a->x;
    a->vault_start_y = a->y;
    a->vault_end_x = land_cx;
    a->vault_end_y = land_cy;
    a->stamina = fmaxf(0.0f, a->stamina - TS_VAULT_STAMINA);
    a->crouched = 0u;
    a->shield_up = 0u;
    if ((env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) &&
        a->role == TS_ROLE_BREACHER && ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
        ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
    }
    a->spread_rad = compute_spread_rad(env, a);
    env->stats.vaults_performed++;
    emit_event(env, TS_EV_VAULT, agent_idx, -1, 0u);
    if (!(env->spec.rule_flags & TS_RULE_SILENT_STEPS)) {
        emit_sound(env, a->x, a->y, 12.0f * env->spec.sound_range_mult, 12u, a->team, 0u, (uint8_t)agent_idx);
    }
    return 1;
}

typedef struct TSHitPunchBuf {
    float punch_rad[TS_MAX_AGENTS];
    float sup_add[TS_MAX_AGENTS];
    float best_sup_add[TS_MAX_AGENTS];
    uint8_t focus_cut[TS_MAX_AGENTS]; /* 0=keep, 1=halve steady_focus, 2=zero steady_focus+idle_no_fire_ticks */
    uint8_t sup_owner[TS_MAX_AGENTS]; /* TS_EV_NONE_AGENT if none/FF */
    uint32_t shield_break_mask;
} TSHitPunchBuf;

TS_HD TS_NOINLINE static void fire_hitscan_weapon(
    TSEnv *env, int owner_idx, float *env_rew, TSHitPunchBuf *punch_buf, uint8_t shot_focus_q8
) {
    const uint32_t flags = env->spec.rule_flags;
    const int n_agents = (int)env->n_agents;
    const TSAgent *shooter = &env->agents[owner_idx];
    const uint8_t weapon = (shooter->weapon < TS_NUM_WEAPONS) ? shooter->weapon : 0u;
    if (weapon >= TS_WEAPON_KNIFE) return;
    const TSWeaponSpec *w = &WEAPONS[weapon];
    const float spread_rad = shooter->spread_rad;
    const float onetap_mult =
        ((flags & TS_RULE_REALISM_ONETAP) &&
         (spread_rad + WEAPON_MECH_RAD[weapon]) < TS_ONETAP_SPREAD_RAD)
        ? TS_ONETAP_DMG_MULT : 1.0f;
    const uint8_t team = shooter->team;
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const int dyn_tag = (flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
    const int ally_block = realism && ((flags & TS_RULE_FRIENDLY_FIRE) == 0u);

    /* M8.2: Precompute reciprocal-LOS lean pose for shooter and all alive agents once per shot */
    float ag_hx[TS_MAX_AGENTS];
    float ag_hy[TS_MAX_AGENTS];
    int ag_lean[TS_MAX_AGENTS];
    for (int j = 0; j < n_agents; ++j) {
        compute_lean_pose_agent(env, env->tiles, &env->agents[j], &ag_hx[j], &ag_hy[j], &ag_lean[j]);
    }
    const float sx_eye = ag_hx[owner_idx];
    const float sy_eye = ag_hy[owner_idx];
    /* Vertical LOS & bore height (#269): shots trace from the shooter's muzzle (TS_BORE_Z_OFFSET
     * below sight height) to the target's head. A grazing sightline over LOW_COVER can see the
     * target while the lower bore buries the round in the sandbags ("head up to shoot"). */
    const float sz_bore = ts_agent_bore_z(shooter);

    /* Per-shot bitmasks so shotgun blasts evaluate/count cover, shield & suppression assists ONCE */
    uint32_t cover_checked_mask = 0u;
    uint32_t cover_active_mask = 0u;
    uint32_t cover_counted_mask = 0u;
    uint32_t shield_counted_mask = 0u;
    uint32_t suppress_assist_mask = 0u;
    uint32_t seg0_cov_mask = 0u;
    uint32_t seg0_occ_mask = 0u;
    float seg0_z_min[TS_MAX_AGENTS] = { 0.0f };
    float seg0_hit_t[TS_MAX_AGENTS] = { 0.0f };

    /* Per-victim per-shot aggregates so multi-pellet shotgun pulls emit ONE aim-punch impulse */
    uint32_t shot_hit_mask = 0u;
    uint32_t shot_flank_mask = 0u;
    uint32_t shot_shield_mask = 0u;
    uint32_t shot_dink_mask = 0u;
    uint32_t shot_ff_mask = 0u;
    float shot_hp_dmg[TS_MAX_AGENTS] = { 0.0f };
    float shot_prev_armor[TS_MAX_AGENTS] = { 0.0f };
    float shot_prev_shield[TS_MAX_AGENTS] = { 0.0f };

    /* Per-shot deferred door-damage buffer so all Shotgun pellets trace against the intact door
     * before a single post-pellet flush shatters the doorway (zero pellet-order exploit). */
    int door_hit_tx[16];
    int door_hit_ty[16];
    uint8_t door_hit_dmg[16];
    int door_hit_count = 0;

    /* Finite hitscan ray segment(s) [p0, p_hit] used for post-shot suppression:
     * Shotgun uses its single center ray (split on door pierce); Carbine/DMR/Pistol
     * use their actual traced segment(s) (split on door/thin pierce, ricochet & over-penetration). */
    float sup_segs[4][4];
    float sup_seg_ox[4];
    float sup_seg_oy[4];
    float sup_seg_ke[4];
    int n_sup_segs = 0;

    if (weapon == TS_WEAPON_SHOTGUN) {
        float cdx = ts_cosf(shooter->aim_rad);
        float cdy = ts_sinf(shooter->aim_rad);
        float p0_off = 0.35f;
        float p0x = sx_eye + cdx * p0_off;
        float p0y = sy_eye + cdy * p0_off;
        uint8_t p0_tile = tile_at(env->tiles, (int)floorf(p0x), (int)floorf(p0y));
        if (p0_tile == TS_TILE_DOOR || (realism && tile_blocks_vision(p0_tile))) {
            p0x = sx_eye;
            p0y = sy_eye;
            p0_off = 0.0f;
        }
        float best_t = w->max_range;
        float sdoor_t = -1.0f;
        {
            float scx = p0x, scy = p0y, srem = w->max_range, strav = 0.0f;
            int sdoor_used = 0;
            for (int sit = 0; sit < 16 && srem > 1e-3f; ++sit) {
                uint8_t ht = TS_TILE_EMPTY;
                float t_h = raycast_tiles(env->tiles, scx, scy, cdx, cdy, srem, &ht, NULL, NULL);
                if (ht == TS_TILE_EMPTY) break;
                if (ht == TS_TILE_DOOR) {
                    float back = fminf(t_h * 0.5f, 2e-3f);
                    uint8_t pre_t = tile_at(env->tiles, (int)floorf(scx + cdx * (t_h - back)),
                                            (int)floorf(scy + cdy * (t_h - back)));
                    if (pre_t == TS_TILE_DOOR || !sdoor_used) {
                        if (pre_t != TS_TILE_DOOR) {
                            sdoor_used = 1;
                            sdoor_t = strav + t_h;
                        }
                        float sd = t_h + 1e-3f;
                        scx += cdx * sd;
                        scy += cdy * sd;
                        strav += sd;
                        srem -= sd;
                        continue;
                    }
                }
                best_t = strav + t_h;
                break;
            }
        }
        uint32_t hid_mask = 0u;
        float hid_ta[TS_MAX_AGENTS] = { 0.0f };
        float hid_gt[TS_MAX_AGENTS] = { 0.0f };
        for (int j = 0; j < n_agents; ++j) {
            const TSAgent *v = &env->agents[j];
            if (!v->alive || j == owner_idx) continue;
            if (v->team == team && !(flags & TS_RULE_FRIENDLY_FIRE)) {
                if (!ally_block) continue;
                if (ally_crouch_shootover(shooter, v)) continue;
            }
            float pdx = ag_hx[j] - sx_eye;
            float pdy = ag_hy[j] - sy_eye;
            float hit_r = ts_posture_hit_radius(v, pdx * pdx + pdy * pdy);
            float occ_t = 0.0f;
            if (low_cover_occludes_z_ex(env->tiles, sx_eye, sy_eye, sz_bore, ag_hx[j], ag_hy[j],
                                        ts_agent_sight_z(v), &occ_t)) {
                /* #269 PR #270 follow-up: stop the shotgun suppression ray on the sandbag that
                 * catches pellets aimed at a hidden enemy, resolved order-independently below. */
                if (v->team != team) {
                    float ta_full = ray_agent_hit(p0x, p0y, cdx, cdy, ag_hx[j], ag_hy[j], hit_r, best_t);
                    if (ta_full >= 0.0f) {
                        hid_mask |= (1u << (uint32_t)j);
                        hid_ta[j] = ta_full;
                        hid_gt[j] = clampf(fmaxf(0.0f, occ_t - p0_off), 0.0f, ta_full);
                    }
                }
                continue;
            }
            float ta = ray_agent_hit(p0x, p0y, cdx, cdy, ag_hx[j], ag_hy[j], hit_r, best_t);
            if (ta >= 0.0f && ta < best_t) {
                best_t = ta;
            }
        }
        if (hid_mask != 0u) {
            float min_gt = best_t;
            for (int j = 0; j < n_agents; ++j) {
                if ((hid_mask & (1u << (uint32_t)j)) && hid_ta[j] < best_t && hid_gt[j] < min_gt) {
                    min_gt = hid_gt[j];
                }
            }
            best_t = min_gt;
        }
        if (sdoor_t >= 0.0f && sdoor_t < best_t - 1e-3f) {
            float d0x = p0x + cdx * sdoor_t;
            float d0y = p0y + cdy * sdoor_t;
            float d1x = p0x + cdx * (sdoor_t + 1e-3f);
            float d1y = p0y + cdy * (sdoor_t + 1e-3f);
            sup_segs[0][0] = p0x;
            sup_segs[0][1] = p0y;
            sup_segs[0][2] = d0x;
            sup_segs[0][3] = d0y;
            sup_seg_ox[0] = sx_eye;
            sup_seg_oy[0] = sy_eye;
            sup_seg_ke[0] = 1.0f;
            sup_segs[1][0] = d1x;
            sup_segs[1][1] = d1y;
            sup_segs[1][2] = p0x + cdx * best_t;
            sup_segs[1][3] = p0y + cdy * best_t;
            sup_seg_ox[1] = sx_eye;
            sup_seg_oy[1] = sy_eye;
            sup_seg_ke[1] = weapon_ke_drag(weapon, sdoor_t + 1e-3f) * TS_DOOR_PEN_MULT_SHOTGUN;
            n_sup_segs = 2;
        } else {
            sup_segs[0][0] = p0x;
            sup_segs[0][1] = p0y;
            sup_segs[0][2] = p0x + cdx * best_t;
            sup_segs[0][3] = p0y + cdy * best_t;
            sup_seg_ox[0] = sx_eye;
            sup_seg_oy[0] = sy_eye;
            sup_seg_ke[0] = 1.0f;
            n_sup_segs = 1;
        }
    }

    /* Operator bore sway sampled once per trigger pull (zero under TS_RULE_NO_SPREAD),
     * separated from per-projectile 2D mechanical dispersion (WEAPON_MECH_RAD). */
    const int no_spread = (flags & TS_RULE_NO_SPREAD) != 0u;
    float bore_az = shooter->aim_rad;
    if (!no_spread && spread_rad > 0.0f) {
        float su1 = rng_f01(env->rng_state);
        float su2 = rng_f01(env->rng_state);
        bore_az += (su1 + su2 - 1.0f) * spread_rad;
    }
    const float mech_r = no_spread ? 0.0f : WEAPON_MECH_RAD[weapon];
    int shot_wall_close = 0;
    int shot_ally_blocked = 0;

    for (int pel = 0; pel < (int)w->pellets; ++pel) {
        /* Uniform 2D circular pattern disk (area ~ d^2 -> 1/d^2 hit fraction vs target silhouette). */
        float ang = bore_az;
        float pel_el = 0.0f;
        if (mech_r > 0.0f) {
            float rho = sqrtf(rng_f01(env->rng_state)) * mech_r;
            float theta = rng_f01(env->rng_state) * TS_TWO_PI;
            ang += rho * ts_cosf(theta);
            pel_el = rho * ts_sinf(theta);
        }
        float dx = ts_cosf(ang);
        float dy = ts_sinf(ang);
        const float pel_sin_el = (pel_el != 0.0f) ? fabsf(ts_sinf(pel_el)) : 0.0f;
        const float pel_cos_el = (pel_el != 0.0f) ? ts_cosf(pel_el) : 1.0f;

        float muzzle_off = 0.35f;
        float cur_x = sx_eye + dx * muzzle_off;
        float cur_y = sy_eye + dy * muzzle_off;
        uint8_t muzzle_tile = tile_at(env->tiles, (int)floorf(cur_x), (int)floorf(cur_y));
        if (muzzle_tile == TS_TILE_DOOR || (realism && tile_blocks_vision(muzzle_tile))) {
            cur_x = sx_eye;
            cur_y = sy_eye;
            muzzle_off = 0.0f;
        }
        float seg_x0 = cur_x;
        float seg_y0 = cur_y;
        float sup_seg_x0 = cur_x;
        float sup_seg_y0 = cur_y;
        float sup_ox = sx_eye;
        float sup_oy = sy_eye;
        float rem_range = w->max_range;
        float total_dist = 0.0f;
        /* Unified kinetic-energy fraction relative to muzzle energy (drag, door, thin, ricochet, armor & tissue). */
        float ke = 1.0f;
        float sup_ke = 1.0f;
        uint32_t hit_agents_mask = 0u;
        int bounces_left = (flags & TS_RULE_RICOCHET) ? 1 : 0;
        int pierces_left = (flags & TS_RULE_PAPER_WALLS) ? 1 : 0;
        int door_pierces_left = 1;
        int emitted = 0;
        int track_sup = (weapon != TS_WEAPON_SHOTGUN && pel == 0);

        /* Multi-segment instant DDA (handles door wallbang, THIN_COVER pierce, WALL ricochet & body over-penetration) */
        for (int seg = 0; seg < 16 && rem_range > 1e-3f; ++seg) {
            uint8_t hit_tile = TS_TILE_EMPTY;
            float nx = 0.0f, ny = 0.0f;
            int hit_mx = -1, hit_my = -1;
            float t_tile = raycast_tiles_ex(
                env->tiles, cur_x, cur_y, dx, dy, rem_range, &hit_tile, &nx, &ny, &hit_mx, &hit_my
            );

            float best_t = t_tile;
            int hit_agent = -1;
            float hit_exposed_f = 1.0f;
            uint32_t graze_mask = 0u;
            float graze_ta[TS_MAX_AGENTS] = { 0.0f };
            float graze_t_arr[TS_MAX_AGENTS] = { 0.0f };
            uint32_t lean_graze_mask = 0u;
            float lean_graze_t[TS_MAX_AGENTS] = { 0.0f };
            const float cov_ox = (seg == 0) ? sx_eye : cur_x;
            const float cov_oy = (seg == 0) ? sy_eye : cur_y;
            for (int j = 0; j < n_agents; ++j) {
                uint32_t jbit = 1u << (uint32_t)j;
                if ((hit_agents_mask & jbit) != 0u) continue;
                const TSAgent *v = &env->agents[j];
                if (!v->alive) continue;
                if (j == owner_idx) continue;
                if (v->team == team && !(flags & TS_RULE_FRIENDLY_FIRE)) {
                    if (!ally_block) continue;
                    if (seg == 0 && ally_crouch_shootover(shooter, v)) continue;
                }
                /* Lossless bounding-circle pre-filter: all hit/graze radii <= TS_AGENT_RADIUS */
                if (ray_agent_hit(cur_x, cur_y, dx, dy, ag_hx[j], ag_hy[j], TS_AGENT_RADIUS, best_t) < 0.0f) {
                    continue;
                }

                float z_min_j = 0.0f;
                float cov_hit_t = 0.0f;
                int is_occ = 0;
                if (seg == 0) {
                    if (!(seg0_cov_mask & jbit)) {
                        seg0_cov_mask |= jbit;
                        int occ_j = 0;
                        float ht_j = 0.0f;
                        float zm_j = ts_low_cover_min_z_ex(
                            env->tiles, cov_ox, cov_oy, sz_bore, ag_hx[j], ag_hy[j],
                            ts_agent_sight_z(v), &ht_j, &occ_j
                        );
                        seg0_z_min[j] = zm_j;
                        seg0_hit_t[j] = ht_j;
                        if (occ_j) seg0_occ_mask |= jbit;
                    }
                    z_min_j = seg0_z_min[j];
                    cov_hit_t = seg0_hit_t[j];
                    is_occ = (seg0_occ_mask & jbit) != 0u;
                } else {
                    z_min_j = ts_low_cover_min_z_seg(
                        env->tiles, cov_ox, cov_oy, sz_bore, ag_hx[j], ag_hy[j],
                        ts_agent_sight_z(v), &cov_hit_t, &is_occ, 0, muzzle_off + total_dist
                    );
                }
                if (is_occ) {
                    /* Hidden under the sandbag line (or bore clipped cover): a round that would have
                     * struck the body buries itself in the cover instead (sandbag spark + cover_blocks). */
                    float ta_full = (v->team == team)
                        ? -1.0f /* a hidden ally is no sandbag hit for us to count */
                        : ray_agent_hit(cur_x, cur_y, dx, dy, ag_hx[j], ag_hy[j],
                                        ts_posture_hit_radius(v, (ag_hx[j] - sx_eye) * (ag_hx[j] - sx_eye) +
                                                                 (ag_hy[j] - sy_eye) * (ag_hy[j] - sy_eye)),
                                        best_t);
                    if (ta_full >= 0.0f &&
                        (pel_sin_el == 0.0f ||
                         (total_dist + ta_full) * pel_sin_el <= 0.5f * ts_posture_silhouette_h(v) * pel_cos_el)) {
                        float gt_cur = (seg == 0) ? fmaxf(0.0f, cov_hit_t - muzzle_off) : cov_hit_t;
                        graze_mask |= jbit;
                        graze_ta[j] = ta_full;
                        graze_t_arr[j] = clampf(gt_cur, 0.0f, ta_full);
                    }
                    continue;
                }

                /* Posture hitbox: a voluntarily crouched or prone target is a smaller mark beyond close range.
                 * Range is taken from the shooter, also on a pierced or ricocheted segment. */
                float pdx = ag_hx[j] - sx_eye;
                float pdy = ag_hy[j] - sy_eye;
                float r_pre_cov = ts_posture_hit_radius(v, pdx * pdx + pdy * pdy);
                if (dyn_tag && v->evade_ticks > 0u) {
                    r_pre_cov = fminf(r_pre_cov, ts_dyn_evade_hit_r(v)); /* RFC #188 M2: low maneuver silhouette */
                }
                float exposed_f = 1.0f;
                if (realism && v->team != team && v->vault_ticks == 0u) {
                    exposed_f = ts_cover_exposed_frac(z_min_j, ts_agent_sight_z(v));
                }
                float r_after_cov = r_pre_cov;
                float r_final = r_pre_cov;
                int low_cov_shrank = 0;
                int has_lean_cov = 0;
                if (realism && v->team != team) {
                    /* Mutual exclusivity: frontal active Breacher shield does NOT stack with LOW_COVER hitbox shrink */
                    int v_frontal_shield = 0;
                    if (v->shield_up && v->shield_hp > 0.0f) {
                        float vdot = ts_cosf(v->aim_rad) * (-dx) + ts_sinf(v->aim_rad) * (-dy);
                        if (vdot >= TS_FLANK_COS_LIM) {
                            float fsx = cov_ox - ag_hx[j];
                            float fsy = cov_oy - ag_hy[j];
                            float fsd2 = fsx * fsx + fsy * fsy;
                            if (fsd2 <= 1e-8f) {
                                v_frontal_shield = 1;
                            } else {
                                float inv_fsd = 1.0f / sqrtf(fsd2);
                                float sdot = ts_cosf(v->aim_rad) * (fsx * inv_fsd) + ts_sinf(v->aim_rad) * (fsy * inv_fsd);
                                v_frontal_shield = (sdot >= TS_SHIELD_COS_LIM);
                            }
                        }
                    }
                    /* #269 Item 5: Geometry-derived exposed-fraction LOW_COVER hit radius */
                    if (!v_frontal_shield) {
                        if (exposed_f < 1.0f) {
                            float r_cov = ts_cover_hit_radius(exposed_f);
                            if (r_cov < r_after_cov) {
                                r_after_cov = r_cov;
                                low_cov_shrank = 1;
                            }
                        }
                        r_final = r_after_cov;
                        /* M8.2: Sheltered wall-corner lean hitbox (0.40m) iff tucked shoulder is occluded */
                        if (ag_lean[j] != 0) {
                            float v_px = -ts_sinf(v->aim_rad);
                            float v_py = ts_cosf(v->aim_rad);
                            float tx = v->x - (float)ag_lean[j] * v_px * TS_LEAN_OFFSET;
                            float ty = v->y - (float)ag_lean[j] * v_py * TS_LEAN_OFFSET;
                            float sdx = tx - cov_ox;
                            float sdy = ty - cov_oy;
                            float sdist = sqrtf(sdx * sdx + sdy * sdy);
                            if (sdist > 1e-4f) {
                                uint8_t ht_sh = TS_TILE_EMPTY;
                                float t_sh = raycast_tiles(
                                    env->tiles, cov_ox, cov_oy, sdx / sdist, sdy / sdist, sdist, &ht_sh, NULL, NULL
                                );
                                if (tile_is_solid_cover(ht_sh) && t_sh < sdist - 1e-3f) {
                                    if (TS_LEAN_HIT_R < r_after_cov) {
                                        r_final = TS_LEAN_HIT_R;
                                        has_lean_cov = 1;
                                    }
                                }
                            }
                        }
                    }
                }

                const float base_h = ts_posture_silhouette_h(v);
                const float eff_h = (exposed_f < 1.0f)
                    ? fmaxf(TS_COVER_MIN_SILHOUETTE, base_h * exposed_f)
                    : base_h;
                float ta = ray_agent_hit(cur_x, cur_y, dx, dy, ag_hx[j], ag_hy[j], r_final, best_t);
                const int vert_ok = (ta >= 0.0f) &&
                    (pel_sin_el == 0.0f || (total_dist + ta) * pel_sin_el <= 0.5f * eff_h * pel_cos_el);
                if (vert_ok && ta < best_t) {
                    best_t = ta;
                    hit_agent = j;
                    hit_exposed_f = exposed_f;
                } else {
                    float ta_lean = has_lean_cov
                        ? ray_agent_hit(cur_x, cur_y, dx, dy, ag_hx[j], ag_hy[j], r_after_cov, best_t)
                        : -1.0f;
                    if (ta_lean >= 0.0f &&
                        (pel_sin_el == 0.0f || (total_dist + ta_lean) * pel_sin_el <= 0.5f * eff_h * pel_cos_el)) {
                        /* M8.2: Wall-corner lean grazing miss -> record without stopping ray in mid-air */
                        lean_graze_mask |= jbit;
                        lean_graze_t[j] = ta_lean;
                    } else if (low_cov_shrank) {
                        /* #269 Item 5: Grazing miss on shrunk LOW_COVER hitbox -> sandbag deflection spark */
                        float ta_full = ray_agent_hit(cur_x, cur_y, dx, dy, ag_hx[j], ag_hy[j], r_pre_cov, best_t);
                        if (ta_full >= 0.0f &&
                            (pel_sin_el == 0.0f || (total_dist + ta_full) * pel_sin_el <= 0.5f * base_h * pel_cos_el)) {
                            float gt_cur = (seg == 0) ? fmaxf(0.0f, cov_hit_t - muzzle_off) : cov_hit_t;
                            graze_mask |= jbit;
                            graze_ta[j] = ta_full;
                            graze_t_arr[j] = clampf(gt_cur, 0.0f, ta_full);
                        }
                    }
                }
            }

            float graze_t = best_t;
            int graze_agent = -1;
            if (graze_mask != 0u) {
                for (int j = 0; j < n_agents; ++j) {
                    uint32_t gbit = 1u << (uint32_t)j;
                    if ((graze_mask & gbit) && graze_ta[j] < best_t && graze_t_arr[j] < graze_t) {
                        graze_t = graze_t_arr[j];
                        graze_agent = j;
                    }
                }
            }

            if (lean_graze_mask != 0u) {
                float stop_t = (graze_agent >= 0 && graze_t < best_t) ? graze_t : best_t;
                for (int j = 0; j < n_agents; ++j) {
                    uint32_t lbit = 1u << (uint32_t)j;
                    if ((lean_graze_mask & lbit) && lean_graze_t[j] < stop_t && !(cover_counted_mask & lbit)) {
                        cover_counted_mask |= lbit;
                        env->stats.cover_blocks++;
                        if (env->agents[j].team == 0u) env->stats.cover_blocks_blue++;
                        else env->stats.cover_blocks_red++;
                    }
                }
            }

            if (graze_agent >= 0 && graze_t < best_t) {
                float gx = cur_x + dx * graze_t;
                float gy = cur_y + dy * graze_t;
                uint32_t gbit = 1u << (uint32_t)graze_agent;
                if (!(cover_counted_mask & gbit)) {
                    cover_counted_mask |= gbit;
                    env->stats.cover_blocks++;
                    if (env->agents[graze_agent].team == 0u) env->stats.cover_blocks_blue++;
                    else env->stats.cover_blocks_red++;
                }
                push_tracer(env, seg_x0, seg_y0, gx, gy, TS_TRACER_THIN_COVER, weapon, team, (uint8_t)owner_idx);
                if (track_sup && n_sup_segs < 4) {
                    sup_segs[n_sup_segs][0] = sup_seg_x0;
                    sup_segs[n_sup_segs][1] = sup_seg_y0;
                    sup_segs[n_sup_segs][2] = gx;
                    sup_segs[n_sup_segs][3] = gy;
                    sup_seg_ox[n_sup_segs] = sup_ox;
                    sup_seg_oy[n_sup_segs] = sup_oy;
                    sup_seg_ke[n_sup_segs] = sup_ke;
                    n_sup_segs++;
                }
                emitted = 1;
                break;
            }

            if (hit_agent >= 0) {
                float hx = cur_x + dx * best_t;
                float hy = cur_y + dy * best_t;
                TSAgent *v = &env->agents[hit_agent];
                if (v->team == team && !(flags & TS_RULE_FRIENDLY_FIRE)) {
                    /* M6: Allied-body bullet block (zero dmg, no calm_ticks reset, stops suppression ray) */
                    if (seg == 0) shot_ally_blocked = 1;
                    /* Gentle proportional line-of-fire penalty on REW_COMBAT (0.015 bullet, 0.004 SG pellet). */
                    env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_COMBAT] -=
                        (weapon == TS_WEAPON_SHOTGUN) ? TS_ALLY_BLOCK_COMBAT_PEN_PELLET : TS_ALLY_BLOCK_COMBAT_PEN_BULLET;
                    push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_ALLY_BLOCK, weapon, team, (uint8_t)owner_idx);
                    if (track_sup && n_sup_segs < 4) {
                        sup_segs[n_sup_segs][0] = sup_seg_x0;
                        sup_segs[n_sup_segs][1] = sup_seg_y0;
                        sup_segs[n_sup_segs][2] = hx;
                        sup_segs[n_sup_segs][3] = hy;
                        sup_seg_ox[n_sup_segs] = sup_ox;
                        sup_seg_oy[n_sup_segs] = sup_oy;
                        sup_seg_ke[n_sup_segs] = sup_ke;
                        n_sup_segs++;
                    }
                    emitted = 1;
                    break;
                }

                float ke_at_hit = ke * weapon_ke_drag(weapon, best_t);
                float raw_dmg = w->dmg_close * ke_at_hit * onetap_mult;
                float dmg = raw_dmg;
                uint8_t hit_kind = TS_TRACER_FLESH;

                float shield_pass = 1.0f;
                float cover_mult = 1.0f;
                float helmet_mult = 1.0f;
                float armor_pass_eff = 1.0f;
                uint8_t kill_flags_xfire = 0u;
                int shield_hit_flag = 0;
                int is_flank_hit = 0;
                int dink_hit = 0;
                const uint32_t hbit = 1u << (uint32_t)hit_agent;
                const float prev_hp = v->hp;
                const float prev_armor_hit = v->armor;
                const float prev_shield_hit = v->shield_hp;
                const int is_ff_hit = (v->team == team);
                if (v->team == team) {
                    env->stats.friendly_fire_hits++;
                    emit_event(env, TS_EV_FRIENDLY_FIRE, owner_idx, hit_agent, 0u);
                    env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.25f;
                } else {
                    env->stats.hits_landed++;

                    uint32_t tbit = 1u << (uint32_t)hit_agent;

                    /* 1. Flank multiplier outside target's front 120 deg cone */
                    float dot = ts_cosf(v->aim_rad) * (-dx) + ts_sinf(v->aim_rad) * (-dy);
                    int is_flank = (dot < TS_FLANK_COS_LIM);
                    is_flank_hit = is_flank;
                    float flank_mult = 1.0f;
                    if (is_flank) {
                        flank_mult = env->spec.flank_dmg_mult;
                        env->stats.flank_hits++;
                        hit_kind = TS_TRACER_FLANK_FLESH;
                    }

                    /* 2. Breacher Frontal Ballistic Shield (±48 deg, 65% absorb, mutually exclusive with cover) */
                    float dmg_after_shield = raw_dmg;
                    int shield_hit = 0;
                    if (v->shield_up && !is_flank && v->shield_hp > 0.0f) {
                        float sdx = cov_ox - ag_hx[hit_agent];
                        float sdy = cov_oy - ag_hy[hit_agent];
                        float sd2 = sdx * sdx + sdy * sdy;
                        int frontal_shield = 1;
                        if (sd2 > 1e-8f) {
                            float inv_sd = 1.0f / sqrtf(sd2);
                            float sdot = ts_cosf(v->aim_rad) * (sdx * inv_sd) + ts_sinf(v->aim_rad) * (sdy * inv_sd);
                            frontal_shield = (sdot >= TS_SHIELD_COS_LIM);
                        }
                        if (frontal_shield) {
                            shield_hit = 1;
                            shield_hit_flag = 1;
                            float absorb = raw_dmg * TS_SHIELD_ABSORB_FRAC;
                            if (absorb > v->shield_hp) absorb = v->shield_hp;
                            v->shield_hp -= absorb;
                            dmg_after_shield = raw_dmg - absorb;
                            shield_pass = (raw_dmg > 1e-6f) ? clampf(dmg_after_shield / raw_dmg, 0.0f, 1.0f) : 0.0f;
                            hit_kind = TS_TRACER_SHIELD_CLANG;
                            if (!(shield_counted_mask & tbit)) {
                                shield_counted_mask |= tbit;
                                env->stats.shield_blocks++;
                                if (v->team == 0u) env->stats.shield_blocks_blue++;
                                else env->stats.shield_blocks_red++;
                                emit_event(env, TS_EV_SHIELD_BLOCK, hit_agent, owner_idx, 0u);
                            }
                            if (v->shield_hp <= 0.0f) {
                                v->shield_hp = 0.0f;
                                v->shield_up = 0u;
                            }
                        }
                    }

                    /* Scoped DMR shot: direct unshielded hits reward a settled scope at range.
                     * Takes the larger of one-tap and scope multipliers so bit 9 never multiplies it. */
                    float scope_s = 0.0f;
                    if (dyn_tag && weapon == TS_WEAPON_DMR && seg == 0 && !shield_hit) {
                        const float sc_dx = ag_hx[hit_agent] - sx_eye;
                        const float sc_dy = ag_hy[hit_agent] - sy_eye;
                        scope_s = ts_dyn_scope_payoff(shot_focus_q8, sqrtf(sc_dx * sc_dx + sc_dy * sc_dy));
                        if (scope_s > 0.0f) {
                            const float scope_mult = fmaxf(onetap_mult, 1.0f + TS_DYN_SCOPE_DMG_BONUS * scope_s);
                            dmg_after_shield = w->dmg_close * ke_at_hit * scope_mult;
                        }
                    }

                    /* 3. Waist-high directional LOW_COVER multiplier (mutually exclusive with shield!) */
                    int head_only_hit = 0;
                    if (!shield_hit) {
                        if (realism) {
                            if (hit_exposed_f < 1.0f) {
                                cover_mult = ts_cover_dmg_mult_realism(hit_exposed_f, weapon);
                                head_only_hit = (hit_exposed_f <= TS_COVER_HEAD_ONLY_F);
                                if (!(cover_counted_mask & tbit)) {
                                    cover_counted_mask |= tbit;
                                    env->stats.cover_blocks++;
                                    if (v->team == 0u) env->stats.cover_blocks_blue++;
                                    else env->stats.cover_blocks_red++;
                                }
                            }
                        } else {
                            int seg_cov = 0;
                            if (seg == 0) {
                                if (!(cover_checked_mask & tbit)) {
                                    cover_checked_mask |= tbit;
                                    if (segment_crosses_low_cover(env->tiles, cov_ox, cov_oy, ag_hx[hit_agent], ag_hy[hit_agent])) {
                                        cover_active_mask |= tbit;
                                    }
                                }
                                seg_cov = (cover_active_mask & tbit) != 0u;
                            } else {
                                seg_cov = segment_crosses_low_cover(env->tiles, cov_ox, cov_oy, ag_hx[hit_agent], ag_hy[hit_agent]);
                            }
                            if (seg_cov) {
                                cover_mult = (weapon == TS_WEAPON_DMR) ? 0.65f
                                           : (v->crouched ? 0.35f : 0.50f);
                                if (!(cover_counted_mask & tbit)) {
                                    cover_counted_mask |= tbit;
                                    env->stats.cover_blocks++;
                                    if (v->team == 0u) env->stats.cover_blocks_blue++;
                                    else env->stats.cover_blocks_red++;
                                }
                            }
                        }
                    }

                    /* 4. Breakable Helmet check (per-projectile, NEVER shotgun pellets; applies to dmg_after_shield) */
                    if (weapon != TS_WEAPON_SHOTGUN && v->has_helmet &&
                        ((dmg_after_shield * flank_mult) >= TS_HELMET_MIN_DMG || head_only_hit)) {
                        helmet_mult = 0.50f;
                        dink_hit = 1;
                        v->has_helmet = 0u;
                        env->stats.helmet_dinks++;
                        emit_event(env, TS_EV_HELMET_DINK, hit_agent, owner_idx, 0u);
                        hit_kind = TS_TRACER_HELMET_DINK;
                    }

                    /* 5. Kevlar Armor check (ignored on flanks; per-weapon passthrough; clamp cover * armor >= 0.45f) */
                    /* A settled scope bypasses the dink damage cut; helmet_mult stays 0.50f for ke_exit. */
                    const float helmet_dmg_mult = dink_hit ? (helmet_mult + (1.0f - helmet_mult) * scope_s) : helmet_mult;
                    float pre_armor = dmg_after_shield * flank_mult * helmet_dmg_mult;
                    if (!is_flank && v->armor > 0.0f) {
                        float eff_mult = cover_mult * WEAPON_ARMOR_PASS[weapon];
                        if (eff_mult < TS_COVER_ARMOR_FLOOR) eff_mult = TS_COVER_ARMOR_FLOOR;
                        if (realism && eff_mult > cover_mult) eff_mult = cover_mult;
                        float unarmored = pre_armor * cover_mult;
                        float hp_target = pre_armor * eff_mult;
                        float absorb = (unarmored > hp_target) ? (unarmored - hp_target) : 0.0f;
                        if (absorb > v->armor) {
                            absorb = v->armor;
                            dmg = unarmored - absorb;
                        } else {
                            dmg = hp_target;
                        }
                        armor_pass_eff = (unarmored > 1e-6f) ? clampf(dmg / unarmored, 0.0f, 1.0f) : 0.0f;
                        v->armor = fmaxf(0.0f, v->armor - absorb);
                    } else {
                        dmg = pre_armor * cover_mult;
                    }

                    /* Suppression assist: hit/kill on enemy pinned by a teammate within 3.0s */
                    if (v->suppression >= TS_SUPPRESS_ASSIST_MIN &&
                        v->last_suppressor < (uint8_t)n_agents &&
                        (int)v->last_suppressor != owner_idx &&
                        env->agents[v->last_suppressor].team == team &&
                        (uint16_t)(env->tick - v->last_suppress_tick) <= TS_SUPPRESS_ASSIST_WIN &&
                        !(suppress_assist_mask & tbit)) {
                        suppress_assist_mask |= tbit;
                        env->stats.suppression_assists++;
                        emit_event(env, TS_EV_SUPPRESS_ASSIST, (int)v->last_suppressor, hit_agent, 0u);
                        if (env->agents[v->last_suppressor].alive) {
                            env_rew[(int)v->last_suppressor * TS_NUM_REW_COMPS + TS_REW_UTILITY] += 0.03f;
                        }
                    }

                    /* Crossfire assist: >= 2 alive allies of shooter have LOS on victim (lean-aware) */
                    int ally_los_cnt = 0;
                    for (int k = 0; k < n_agents; ++k) {
                        const TSAgent *ally = &env->agents[k];
                        if (!ally->alive || ally->team != team) continue;
                        if (has_los_z(env, ag_hx[k], ag_hy[k], ts_agent_sight_z(ally),
                                      ag_hx[hit_agent], ag_hy[hit_agent], ts_agent_sight_z(&env->agents[hit_agent]),
                                      NULL, NULL)) {
                            ally_los_cnt++;
                            if (ally_los_cnt >= 2) break;
                        }
                    }
                    if (ally_los_cnt >= 2) {
                        env->stats.crossfire_assists++;
                        kill_flags_xfire = TS_EVF_CROSSFIRE;
                    }
                    if (is_flank) kill_flags_xfire |= TS_EVF_FLANK;

                    float dmg_frac = dmg / fmaxf(1.0f, v->max_hp);
                    env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.25f * dmg_frac;
                    env_rew[hit_agent * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.20f * dmg_frac;
                }

                if (dmg > 0.0f) {
                    v->calm_ticks = 0u;
                    /* B2: Bullet tagging (-35% speed for 8 ticks); Breacher shield blocks absorb tagging! */
                    if ((realism || dyn_tag) && v->team != team && !shield_hit_flag) {
                        ts_set_tag_ticks(v, dyn_tag ? TS_DYN_TAG_TICKS : TS_TAG_TICKS);
                    }
                }
                if (v->team != team && (dmg > 0.0f || shield_hit_flag)) {
                    ts_record_hit_dir(v, seg_x0, seg_y0);
                }
                if (!(shot_hit_mask & hbit)) {
                    shot_hit_mask |= hbit;
                    shot_prev_armor[hit_agent] = prev_armor_hit;
                    shot_prev_shield[hit_agent] = prev_shield_hit;
                }
                if (is_ff_hit) shot_ff_mask |= hbit;
                if (is_flank_hit) shot_flank_mask |= hbit;
                if (shield_hit_flag) shot_shield_mask |= hbit;
                if (dink_hit) shot_dink_mask |= hbit;
                if (dmg > 0.0f) {
                    shot_hp_dmg[hit_agent] += fminf(dmg, fmaxf(0.0f, prev_hp));
                }

                v->hp -= dmg;
                /* CS2-realistic hybrid hit-confirm parity (mirrored in viewer/app/sfx_engine.js):
                 * direct LOS OR close acoustic dink/kill (dist <= 12.0 m). Evaluated while v->alive == 1. */
                if (v->team != team && dmg > 0.0f &&
                    (hit_kind == TS_TRACER_FLESH ||
                     hit_kind == TS_TRACER_FLANK_FLESH ||
                     hit_kind == TS_TRACER_HELMET_DINK)) {
                    const int is_kill_hit = (v->hp <= 0.0f);
                    const float hdx = v->x - shooter->x;
                    const float hdy = v->y - shooter->y;
                    const int close_acoustic =
                        (hdx * hdx + hdy * hdy <= TS_HITCONF_ACOUSTIC_DIST * TS_HITCONF_ACOUSTIC_DIST) &&
                        (dink_hit || is_kill_hit);
                    int allow_confirm = close_acoustic;
                    if (!allow_confirm) {
                        float s_fov = env->spec.fov_deg + ROLE_FOV_BONUS[shooter->role < 3u ? shooter->role : 0u];
                        float s_chf = ts_cosf(clampf(s_fov, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
                        allow_confirm = can_see_agent_fast(
                            env, owner_idx, hit_agent, ts_cosf(shooter->aim_rad), ts_sinf(shooter->aim_rad),
                            s_chf, NULL, NULL
                        );
                    }
                    if (allow_confirm) {
                        uint8_t hc = (uint8_t)(ts_get_hit_confirm(&env->agents[owner_idx]) | TS_HITCONF_HIT_BIT);
                        if (is_flank_hit || dink_hit) hc |= TS_HITCONF_CRIT_BIT;
                        ts_set_hit_confirm(&env->agents[owner_idx], hc);
                    }
                }
                if (v->hp <= 0.0f && v->team != team) {
                    uint8_t kf = kill_flags_xfire;
                    if (weapon == TS_WEAPON_PISTOL) kf |= TS_EVF_PISTOL;
                    if (v->reload_cd > 0u) kf |= TS_EVF_VICTIM_RELOADING;
                    if (v->blind_ticks > 0u) kf |= TS_EVF_VICTIM_BLINDED;
                    if (v->suppression >= TS_SUPPRESS_ASSIST_MIN) kf |= TS_EVF_VICTIM_SUPPRESSED;
                    emit_event(env, TS_EV_KILL, owner_idx, hit_agent, kf);
                    ts_award_flash_assist(env, env_rew, owner_idx, v);
                }
                if (v->hp <= 0.0f) {
                    ts_record_observed_death(env, hit_agent);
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
                    if (v->team != team) {
                        if (team == 0u) env->stats.kills_blue++;
                        else env->stats.kills_red++;
                        env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.50f;
                    }
                }

                push_tracer(env, seg_x0, seg_y0, hx, hy, hit_kind, weapon, team, (uint8_t)owner_idx);
                if (track_sup && n_sup_segs < 4) {
                    sup_segs[n_sup_segs][0] = sup_seg_x0;
                    sup_segs[n_sup_segs][1] = sup_seg_y0;
                    sup_segs[n_sup_segs][2] = hx;
                    sup_segs[n_sup_segs][3] = hy;
                    sup_seg_ox[n_sup_segs] = sup_ox;
                    sup_seg_oy[n_sup_segs] = sup_oy;
                    sup_seg_ke[n_sup_segs] = sup_ke;
                    n_sup_segs++;
                }
                /* Unified over-penetration check: retain drag + shield + helmet + cover + armor + tissue loss in one ke. */
                float ke_exit = ke_at_hit * shield_pass * helmet_mult * cover_mult * armor_pass_eff
                              - WEAPON_TISSUE_KE_COST[weapon];
                float exit_step = best_t + 1e-3f;
                if (ke_exit > TS_KE_EXIT_THRESH && t_tile - best_t > 1e-3f && rem_range > exit_step) {
                    hit_agents_mask |= hbit;
                    ke = ke_exit;
                    cur_x = hx + dx * 1e-3f;
                    cur_y = hy + dy * 1e-3f;
                    seg_x0 = cur_x;
                    seg_y0 = cur_y;
                    sup_seg_x0 = cur_x;
                    sup_seg_y0 = cur_y;
                    sup_ke = ke;
                    total_dist += exit_step;
                    rem_range -= exit_step;
                    emitted = 0;
                    continue;
                }
                emitted = 1;
                break;
            }

            if (hit_tile != TS_TILE_EMPTY) {
                float hx = cur_x + dx * t_tile;
                float hy = cur_y + dy * t_tile;

                if (hit_tile == TS_TILE_DOOR) {
                    /* Default-ON wooden-door ballistic penetration: pierce 1 contiguous doorway span
                     * at weapon-weighted attenuated damage while buffering door damage post-pellet. */
                    float back = fminf(t_tile * 0.5f, 2e-3f);
                    uint8_t pre_tile = tile_at(env->tiles, (int)floorf(hx - dx * back),
                                               (int)floorf(hy - dy * back));
                    if (pre_tile == TS_TILE_DOOR || door_pierces_left > 0) {
                        float step_d = t_tile + 1e-3f;
                        int entered_door = (pre_tile != TS_TILE_DOOR);
                        if (entered_door) {
                            float d_door = total_dist + t_tile;
                            uint8_t door_dmg = (weapon == TS_WEAPON_SHOTGUN)
                                ? ((d_door <= TS_SHOTGUN_DOOR_BREACH_RANGE) ? 1u : 0u)
                                : 1u;
                            if (door_dmg > 0u) {
                                int dup_d = 0;
                                for (int dk = 0; dk < door_hit_count; ++dk) {
                                    if (door_hit_tx[dk] == hit_mx && door_hit_ty[dk] == hit_my) {
                                        uint16_t sum = (uint16_t)door_hit_dmg[dk] + door_dmg;
                                        door_hit_dmg[dk] = (uint8_t)(sum > TS_DOOR_INIT_HP ? TS_DOOR_INIT_HP : sum);
                                        dup_d = 1;
                                        break;
                                    }
                                }
                                if (!dup_d && door_hit_count < 16) {
                                    door_hit_tx[door_hit_count] = hit_mx;
                                    door_hit_ty[door_hit_count] = hit_my;
                                    door_hit_dmg[door_hit_count] = door_dmg;
                                    door_hit_count++;
                                }
                            }
                            if (track_sup && n_sup_segs < 4) {
                                sup_segs[n_sup_segs][0] = sup_seg_x0;
                                sup_segs[n_sup_segs][1] = sup_seg_y0;
                                sup_segs[n_sup_segs][2] = hx;
                                sup_segs[n_sup_segs][3] = hy;
                                sup_seg_ox[n_sup_segs] = sup_ox;
                                sup_seg_oy[n_sup_segs] = sup_oy;
                                sup_seg_ke[n_sup_segs] = sup_ke;
                                n_sup_segs++;
                            }
                            door_pierces_left--;
                            ke *= weapon_ke_drag(weapon, step_d) * ts_door_pen_mult(weapon);
                            sup_seg_x0 = cur_x + dx * step_d;
                            sup_seg_y0 = cur_y + dy * step_d;
                            sup_ke = ke;
                        } else {
                            ke *= weapon_ke_drag(weapon, step_d);
                        }
                        cur_x += dx * step_d;
                        cur_y += dy * step_d;
                        total_dist += step_d;
                        rem_range -= step_d;
                    } else {
                        push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_THIN_COVER, weapon, team, (uint8_t)owner_idx);
                        if (track_sup && n_sup_segs < 4) {
                            sup_segs[n_sup_segs][0] = sup_seg_x0;
                            sup_segs[n_sup_segs][1] = sup_seg_y0;
                            sup_segs[n_sup_segs][2] = hx;
                            sup_segs[n_sup_segs][3] = hy;
                            sup_seg_ox[n_sup_segs] = sup_ox;
                            sup_seg_oy[n_sup_segs] = sup_oy;
                            sup_seg_ke[n_sup_segs] = sup_ke;
                            n_sup_segs++;
                        }
                        emitted = 1;
                        break;
                    }
                } else if (hit_tile == TS_TILE_WALL) {
                    if (bounces_left > 0) {
                        push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_RICOCHET_WALL, weapon, team, (uint8_t)owner_idx);
                        if (track_sup && n_sup_segs < 4) {
                            sup_segs[n_sup_segs][0] = sup_seg_x0;
                            sup_segs[n_sup_segs][1] = sup_seg_y0;
                            sup_segs[n_sup_segs][2] = hx;
                            sup_segs[n_sup_segs][3] = hy;
                            sup_seg_ox[n_sup_segs] = sup_ox;
                            sup_seg_oy[n_sup_segs] = sup_oy;
                            sup_seg_ke[n_sup_segs] = sup_ke;
                            n_sup_segs++;
                        }
                        bounces_left--;
                        ke *= weapon_ke_drag(weapon, t_tile) * 0.75f;
                        if (nx != 0.0f) dx = -dx;
                        if (ny != 0.0f) dy = -dy;
                        cur_x = hx + nx * 1e-3f;
                        cur_y = hy + ny * 1e-3f;
                        seg_x0 = cur_x;
                        seg_y0 = cur_y;
                        sup_seg_x0 = cur_x;
                        sup_seg_y0 = cur_y;
                        sup_ox = cur_x;
                        sup_oy = cur_y;
                        sup_ke = ke;
                        total_dist += t_tile;
                        rem_range -= t_tile;
                        emitted = 0;
                    } else {
                        if (seg == 0 && (muzzle_off + t_tile) < TS_WALL_SHOT_PEN_DIST) {
                            shot_wall_close = 1;
                        }
                        push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_WALL, weapon, team, (uint8_t)owner_idx);
                        if (track_sup && n_sup_segs < 4) {
                            sup_segs[n_sup_segs][0] = sup_seg_x0;
                            sup_segs[n_sup_segs][1] = sup_seg_y0;
                            sup_segs[n_sup_segs][2] = hx;
                            sup_segs[n_sup_segs][3] = hy;
                            sup_seg_ox[n_sup_segs] = sup_ox;
                            sup_seg_oy[n_sup_segs] = sup_oy;
                            sup_seg_ke[n_sup_segs] = sup_ke;
                            n_sup_segs++;
                        }
                        emitted = 1;
                        break;
                    }
                } else if (hit_tile == TS_TILE_THIN_COVER) {
                    float back = fminf(t_tile * 0.5f, 2e-3f);
                    uint8_t pre_tile = tile_at(env->tiles, (int)floorf(hx - dx * back),
                                               (int)floorf(hy - dy * back));
                    if ((flags & TS_RULE_PAPER_WALLS) && (pre_tile == TS_TILE_THIN_COVER || pierces_left > 0)) {
                        /* Pierce contiguous THIN_COVER block once at 0.5x remaining energy */
                        float step_d = t_tile + 1e-3f;
                        if (pre_tile != TS_TILE_THIN_COVER) {
                            if (track_sup && n_sup_segs < 4) {
                                sup_segs[n_sup_segs][0] = sup_seg_x0;
                                sup_segs[n_sup_segs][1] = sup_seg_y0;
                                sup_segs[n_sup_segs][2] = hx;
                                sup_segs[n_sup_segs][3] = hy;
                                sup_seg_ox[n_sup_segs] = sup_ox;
                                sup_seg_oy[n_sup_segs] = sup_oy;
                                sup_seg_ke[n_sup_segs] = sup_ke;
                                n_sup_segs++;
                            }
                            pierces_left--;
                            ke *= weapon_ke_drag(weapon, step_d) * 0.5f;
                            sup_seg_x0 = cur_x + dx * step_d;
                            sup_seg_y0 = cur_y + dy * step_d;
                            sup_ke = ke;
                        } else {
                            ke *= weapon_ke_drag(weapon, step_d);
                        }
                        cur_x += dx * step_d;
                        cur_y += dy * step_d;
                        total_dist += step_d;
                        rem_range -= step_d;
                    } else {
                        push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_THIN_COVER, weapon, team, (uint8_t)owner_idx);
                        if (track_sup && n_sup_segs < 4) {
                            sup_segs[n_sup_segs][0] = sup_seg_x0;
                            sup_segs[n_sup_segs][1] = sup_seg_y0;
                            sup_segs[n_sup_segs][2] = hx;
                            sup_segs[n_sup_segs][3] = hy;
                            sup_seg_ox[n_sup_segs] = sup_ox;
                            sup_seg_oy[n_sup_segs] = sup_oy;
                            sup_seg_ke[n_sup_segs] = sup_ke;
                            n_sup_segs++;
                        }
                        emitted = 1;
                        break;
                    }
                } else {
                    push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_WALL, weapon, team, (uint8_t)owner_idx);
                    if (track_sup && n_sup_segs < 4) {
                        sup_segs[n_sup_segs][0] = sup_seg_x0;
                        sup_segs[n_sup_segs][1] = sup_seg_y0;
                        sup_segs[n_sup_segs][2] = hx;
                        sup_segs[n_sup_segs][3] = hy;
                        sup_seg_ox[n_sup_segs] = sup_ox;
                        sup_seg_oy[n_sup_segs] = sup_oy;
                        sup_seg_ke[n_sup_segs] = sup_ke;
                        n_sup_segs++;
                    }
                    emitted = 1;
                    break;
                }
            } else {
                float hx = cur_x + dx * rem_range;
                float hy = cur_y + dy * rem_range;
                push_tracer(env, seg_x0, seg_y0, hx, hy, TS_TRACER_MISS, weapon, team, (uint8_t)owner_idx);
                if (track_sup && n_sup_segs < 4) {
                    sup_segs[n_sup_segs][0] = sup_seg_x0;
                    sup_segs[n_sup_segs][1] = sup_seg_y0;
                    sup_segs[n_sup_segs][2] = hx;
                    sup_segs[n_sup_segs][3] = hy;
                    sup_seg_ox[n_sup_segs] = sup_ox;
                    sup_seg_oy[n_sup_segs] = sup_oy;
                    sup_seg_ke[n_sup_segs] = sup_ke;
                    n_sup_segs++;
                }
                emitted = 1;
                break;
            }
        }

        if (!emitted) {
            push_tracer(env, seg_x0, seg_y0, cur_x, cur_y, TS_TRACER_MISS, weapon, team, (uint8_t)owner_idx);
            if (track_sup && n_sup_segs < 4) {
                sup_segs[n_sup_segs][0] = sup_seg_x0;
                sup_segs[n_sup_segs][1] = sup_seg_y0;
                sup_segs[n_sup_segs][2] = cur_x;
                sup_segs[n_sup_segs][3] = cur_y;
                sup_seg_ox[n_sup_segs] = sup_ox;
                sup_seg_oy[n_sup_segs] = sup_oy;
                sup_seg_ke[n_sup_segs] = sup_ke;
                n_sup_segs++;
            }
        }
    }

    /* Deferred door-damage flush: all pellets traced against the intact doorway. */
    for (int dk = 0; dk < door_hit_count; ++dk) {
        damage_door_cell(
            env, door_hit_tx[dk], door_hit_ty[dk], door_hit_dmg[dk], team, owner_idx, TS_EVD_NONE
        );
    }

    /* Shot-hygiene micro-penalties (once per trigger pull, zero pellet overcounting):
     * first-segment unproductive (<1.50 m from shooter center) solid-wall shot or non-FF ally block. */
    if (shot_hit_mask == 0u) {
        if (shot_ally_blocked) {
            env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_UTILITY] -= TS_ALLY_BLOCK_REW_PEN;
        } else if (shot_wall_close) {
            env_rew[owner_idx * TS_NUM_REW_COMPS + TS_REW_UTILITY] -= TS_WALL_SHOT_REW_PEN;
        }
    }

    const float suppress_mult =
        (env->spec.suppress_mult_q4 == 0u ? 16.0f : (float)env->spec.suppress_mult_q4) * (1.0f / 16.0f);
    const float heavy_sup = (flags & TS_RULE_HEAVY_SUPPRESS) ? 1.5f : 1.0f;

    /* Deferred per-shot aim punch, focus disruption & concussion suppression (once per trigger pull) */
    if (punch_buf != NULL && shot_hit_mask != 0u) {
        for (int j = 0; j < n_agents; ++j) {
            const uint32_t jbit = 1u << (uint32_t)j;
            if (!(shot_hit_mask & jbit) || !env->agents[j].alive) continue;

            const float hp_dmg = shot_hp_dmg[j];
            const float prev_armor = shot_prev_armor[j];
            const float prev_shield = shot_prev_shield[j];
            const int is_ff = (shot_ff_mask & jbit) != 0u;
            const int is_shield = (shot_shield_mask & jbit) != 0u;
            const int is_dink = (shot_dink_mask & jbit) != 0u;
            const int is_flank = (shot_flank_mask & jbit) != 0u;

            const float raw_sev = clampf(hp_dmg / TS_AIM_PUNCH_REF_DMG, TS_AIM_PUNCH_SEV_MIN, TS_AIM_PUNCH_SEV_MAX);
            const float base_rad = (TS_AIM_PUNCH_BASE_DEG * TS_DEG2RAD) * raw_sev;
            float punch = 0.0f;
            float sup_d = 0.0f;
            uint8_t fcut = 0u;

            if (is_ff) {
                if (hp_dmg <= 0.0f) continue;
                punch = base_rad * ((is_flank || prev_armor <= 0.0f) ? 1.0f : TS_AIM_PUNCH_ARMOR_MULT) * TS_AIM_PUNCH_FF_MULT;
                fcut = (hp_dmg < TS_AIM_PUNCH_LIGHT_HP_THRESH && !is_flank && prev_armor > 0.0f) ? 1u : 2u;
                sup_d = 0.0f;
            } else if (is_shield) {
                if (prev_shield > 0.0f && env->agents[j].shield_hp <= 0.0f) {
                    punch = fmaxf(base_rad, TS_AIM_PUNCH_SHIELD_BREAK_MIN);
                    fcut = 2u;
                    sup_d = TS_SHIELD_BREAK_SUPPRESS * suppress_mult * heavy_sup;
                    punch_buf->shield_break_mask |= jbit;
                } else {
                    punch = fminf(base_rad * TS_AIM_PUNCH_SHIELD_MULT, TS_AIM_PUNCH_SHIELD_MAX_RAD);
                    fcut = 0u;
                    sup_d = 0.0f;
                }
                if (is_dink) {
                    punch = fmaxf(punch, fmaxf(base_rad, TS_AIM_PUNCH_DINK_MIN_RAD));
                    fcut = 2u;
                    sup_d = fmaxf(sup_d, TS_DINK_SUPPRESS * suppress_mult * heavy_sup);
                }
            } else if (is_dink) {
                punch = fmaxf(base_rad, TS_AIM_PUNCH_DINK_MIN_RAD);
                fcut = 2u;
                sup_d = TS_DINK_SUPPRESS * suppress_mult * heavy_sup;
            } else if (is_flank || prev_armor <= 0.0f) {
                if (hp_dmg <= 0.0f) continue;
                punch = base_rad;
                fcut = 2u;
                sup_d = 0.0f;
            } else if (env->agents[j].armor <= 0.0f) {
                punch = base_rad * TS_AIM_PUNCH_ARMOR_BREAK_MULT;
                fcut = 2u;
                sup_d = TS_ARMOR_BREAK_SUPPRESS * suppress_mult * heavy_sup;
            } else {
                punch = base_rad * TS_AIM_PUNCH_ARMOR_MULT;
                fcut = (hp_dmg < TS_AIM_PUNCH_LIGHT_HP_THRESH) ? 1u : 2u;
                sup_d = 0.0f;
            }

            punch = fminf(punch, TS_AIM_PUNCH_MAX_SHOT_RAD);
            if (!(flags & TS_RULE_NO_SPREAD)) {
                punch_buf->punch_rad[j] = fminf(TS_AIM_PUNCH_MAX_TICK_RAD, punch_buf->punch_rad[j] + punch);
            }
            if (fcut > punch_buf->focus_cut[j]) {
                punch_buf->focus_cut[j] = fcut;
            }
            if (sup_d > 0.0f) {
                punch_buf->sup_add[j] += sup_d;
                if (sup_d > punch_buf->best_sup_add[j]) {
                    punch_buf->best_sup_add[j] = sup_d;
                    punch_buf->sup_owner[j] = (uint8_t)owner_idx;
                }
            }
        }
    }

    /* Post-shot finite-segment tactical suppression (evaluated ONCE per shot/blast, scaled by remaining ke) */
    if (n_sup_segs > 0) {
        const float sup_rad = (flags & TS_RULE_HEAVY_SUPPRESS) ? TS_SUPPRESS_HEAVY_RAD : TS_SUPPRESS_RADIUS;
        const float sup_rad2 = sup_rad * sup_rad;
        const float base_sup = WEAPON_SUPPRESS[weapon] * suppress_mult * heavy_sup;

        for (int j = 0; j < n_agents; ++j) {
            TSAgent *v = &env->agents[j];
            if (!v->alive || v->team == team) continue;

            float best_pass_ke = 0.0f;
            int suppressed_by_seg = 0;
            for (int si = 0; si < n_sup_segs; ++si) {
                float sx0 = sup_segs[si][0];
                float sy0 = sup_segs[si][1];
                float sdx = sup_segs[si][2] - sx0;
                float sdy = sup_segs[si][3] - sy0;
                float seg_len2 = sdx * sdx + sdy * sdy;
                float px, py;
                if (seg_len2 > 1e-8f) {
                    float t_proj = ((ag_hx[j] - sx0) * sdx + (ag_hy[j] - sy0) * sdy) / seg_len2;
                    t_proj = clampf(t_proj, 0.0f, 1.0f);
                    px = sx0 + sdx * t_proj;
                    py = sy0 + sdy * t_proj;
                } else {
                    px = sx0;
                    py = sy0;
                }
                float ex = ag_hx[j] - px;
                float ey = ag_hy[j] - py;
                if (ex * ex + ey * ey <= sup_rad2 &&
                    !wall_blocks_suppression(env, sup_seg_ox[si], sup_seg_oy[si], ag_hx[j], ag_hy[j])) {
                    float d_along = sqrtf((px - sx0) * (px - sx0) + (py - sy0) * (py - sy0));
                    float pass_ke = sup_seg_ke[si] * weapon_ke_drag(weapon, d_along);
                    if (pass_ke > best_pass_ke) best_pass_ke = pass_ke;
                    suppressed_by_seg = 1;
                }
            }

            if (suppressed_by_seg) {
                float add_sup = base_sup * best_pass_ke;
                if (add_sup > 1e-4f) {
                    float posture_sup_mult = 1.0f;
                    if (realism) {
                        if (v->crouched || ag_lean[j] != 0) {
                            posture_sup_mult = TS_SUPPRESS_COVER_MULT;
                        } else if (!v->in_cover) {
                            posture_sup_mult = TS_SUPPRESS_OPEN_MULT;
                        }
                    }
                    v->suppression = fminf(1.0f, v->suppression + add_sup * posture_sup_mult);
                    v->suppress_calm_ticks = 0u;
                    v->last_suppressor = (uint8_t)owner_idx;
                    v->last_suppress_tick = env->tick;
                }
            }
        }
    }
}

