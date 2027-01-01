/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Single Environment Step (Physics, Ballistics, Sites, Win Conditions, Rewards)
 * ============================================================================ */

/* Bit-exact swap-invariant short-segment clear check against movement-blocking tiles
 * (WALL, THIN_COVER, LOW_COVER, DOOR) to prevent tactile contact cues through walls.
 * When allow_tx >= 0, skips blocking checks for that single endpoint tile (used by melee
 * to keep mid-vault victims whose center crosses LOW_COVER reachable). */
TS_HD static int segment_clear_of_move_tiles_ex(
    const uint8_t *tiles, float x0, float y0, float x1, float y1,
    int allow_tx, int allow_ty
) {
    if (x1 < x0 || (x1 == x0 && y1 < y0)) {
        float tx = x0; x0 = x1; x1 = tx;
        float ty = y0; y0 = y1; y1 = ty;
    }
    int mx = (int)floorf(x0);
    int my = (int)floorf(y0);
    int ex = (int)floorf(x1);
    int ey = (int)floorf(y1);
    if (!(allow_tx >= 0 && mx == allow_tx && my == allow_ty) &&
        tile_blocks_move(tile_at(tiles, mx, my))) return 0;
    if (!(allow_tx >= 0 && ex == allow_tx && ey == allow_ty) &&
        tile_blocks_move(tile_at(tiles, ex, ey))) return 0;
    if (mx == ex && my == ey) return 1;

    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 1e-6f) return 1;
    float ux = dx / dist;
    float uy = dy / dist;

    float delta_x = (fabsf(ux) > 1e-7f) ? fabsf(1.0f / ux) : 1e30f;
    float delta_y = (fabsf(uy) > 1e-7f) ? fabsf(1.0f / uy) : 1e30f;

    int step_x, step_y;
    float side_x, side_y;
    if (ux < 0.0f) {
        step_x = -1;
        side_x = (x0 - (float)mx) * delta_x;
    } else {
        step_x = 1;
        side_x = ((float)(mx + 1) - x0) * delta_x;
    }
    if (uy < 0.0f) {
        step_y = -1;
        side_y = (y0 - (float)my) * delta_y;
    } else {
        step_y = 1;
        side_y = ((float)(my + 1) - y0) * delta_y;
    }

    const float limit = dist - 1e-5f;
    for (int iter = 0; iter < 8; ++iter) {
        if (mx == ex && my == ey) return 1;
        float t_next = (side_x < side_y) ? side_x : side_y;
        if (t_next >= limit) break;
        if (fabsf(side_x - side_y) <= 1e-6f) {
            if (tile_blocks_move(tile_at(tiles, mx + step_x, my))) return 0;
            if (tile_blocks_move(tile_at(tiles, mx, my + step_y))) return 0;
            side_x += delta_x;
            side_y += delta_y;
            mx += step_x;
            my += step_y;
        } else if (side_x < side_y) {
            side_x += delta_x;
            mx += step_x;
        } else {
            side_y += delta_y;
            my += step_y;
        }
        if (!(allow_tx >= 0 && mx == allow_tx && my == allow_ty) &&
            tile_blocks_move(tile_at(tiles, mx, my))) return 0;
    }
    return 1;
}

TS_HD static int segment_clear_of_move_tiles(
    const uint8_t *tiles, float x0, float y0, float x1, float y1
) {
    return segment_clear_of_move_tiles_ex(tiles, x0, y0, x1, y1, -1, -1);
}

TS_HD static inline int ts_agent_has_active_rustle(const TSEnv *env, uint8_t owner) {
    for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
        const TSSound *sn = &env->sounds[s];
        if (sn->active && sn->kind == TS_SOUND_CQB_RUSTLE && sn->owner == owner) {
            return 1;
        }
    }
    return 0;
}

typedef struct {
    uint8_t active;
    uint8_t hit;
    uint8_t target;
    uint8_t is_backstab;
    uint8_t hit_shield;
    float raw_dmg;
    float end_x;
    float end_y;
} TSMeleeHit;

typedef struct {
    uint8_t active;
    uint8_t target;
    float ux;
    float uy;
    float start_x;
    float start_y;
    float end_x;
    float end_y;
} TSRushHit;

/* ============================================================================
 * RFC #188 M2: context-sensitive TS_ACT_EVADE (TS_RULE_DYNAMIC_MOVEMENT only)
 * ============================================================================ */

/* Temporary end posture (Knee-Slide / Crouch-Roll crouch, Dive prone) written straight into manual_crouch
 * so ts_update_posture keeps it; released by SPRINT or by sustained upright movement. */
TS_HD static inline void ts_dyn_set_temp_posture(TSAgent *a, uint8_t posture) {
    a->crouched = posture;
    a->manual_crouch = posture;
    a->dyn_flags = (uint8_t)(a->dyn_flags | TS_DYN_TEMP_POSTURE_BIT);
    a->temp_posture_ticks = 0u;
}

/* B6 kinetic door-buster splinter: 6-tick stagger + 0.45 suppression on enemies with clear post-breach LOS. */
TS_HD static void ts_dyn_door_splinter(TSEnv *env, int actor, float cx, float cy) {
    const TSAgent *a = &env->agents[actor];
    for (int j = 0; j < (int)env->n_agents; ++j) {
        TSAgent *v = &env->agents[j];
        if (!v->alive || v->team == a->team) continue;
        float dx = v->x - cx;
        float dy = v->y - cy;
        if (dx * dx + dy * dy >= TS_DYN_SPLINTER_R * TS_DYN_SPLINTER_R) continue;
        if (!segment_clear_of_move_tiles(env->tiles, cx, cy, v->x, v->y)) continue;
        if (v->gun_ready_cd < TS_DYN_STAGGER_TICKS) v->gun_ready_cd = TS_DYN_STAGGER_TICKS;
        if (ts_get_tag_ticks(v) < TS_DYN_STAGGER_TICKS) ts_set_tag_ticks(v, TS_DYN_STAGGER_TICKS);
        v->suppression = fmaxf(v->suppression, TS_DYN_SPLINTER_SUPP);
        v->steady_focus_q8 = 0u;
    }
}

/* Smash an intact door 0.85 m / 1.15 m ahead (Bull-Rush or sprint-kick); returns 1 when one was breached. */
TS_HD static int ts_dyn_door_bust(TSEnv *env, int i, float mdx, float mdy) {
    TSAgent *a = &env->agents[i];
    for (int k = 0; k < 2; ++k) {
        float reach = (k == 0) ? 0.85f : 1.15f;
        int tx = (int)floorf(a->x + mdx * reach);
        int ty = (int)floorf(a->y + mdy * reach);
        if (tile_at(env->tiles, tx, ty) != TS_TILE_DOOR) continue;
        if (damage_door_cell(env, tx, ty, 255u, a->team, i, TS_EVD_NONE)) {
            ts_dyn_door_splinter(env, i, (float)tx + 0.5f, (float)ty + 0.5f);
            return 1;
        }
        return 0;
    }
    return 0;
}

/* Start TS_ACT_EVADE; the context picks one of six maneuvers. Returns the kind started (0 = refused). */
TS_HD static uint8_t ts_dyn_try_start_evade(
    TSEnv *env, int i, uint8_t md, float mdx, float mdy, float post_align, int sprint_prev
) {
    TSAgent *a = &env->agents[i];
    if (!a->alive || a->evade_ticks > 0u || a->evade_cd > 0u || a->vault_ticks > 0u) return 0u;
    if (a->stamina < TS_DYN_EVADE_STAMINA) return 0u;
    /* EVADE interrupts a prone drop / stand-up (so the policy-side mask stays exact from self_obs alone):
     * the shift restarts from the current posture afterwards. */
    a->manual_crouch = ts_posture_request(a);
    /* The posture a temporary end posture releases to: the request held now, unless the agent is still in
     * an earlier maneuver's temporary posture (a chain keeps the posture from before the first one). */
    const uint8_t pre_bits = (uint8_t)(((a->dyn_flags & TS_DYN_TEMP_POSTURE_BIT) != 0u
                                            ? ts_dyn_pre_posture(a)
                                            : ts_posture_request(a)) << TS_DYN_PRE_POSTURE_SHIFT);

    const float fx = ts_cosf(a->aim_rad);
    const float fy = ts_sinf(a->aim_rad);
    float dx = (md != 0u) ? mdx : fx;
    float dy = (md != 0u) ? mdy : fy;
    const float spd = sqrtf(a->vx * a->vx + a->vy * a->vy);
    uint8_t kind;
    int low = 0;

    if (a->role == TS_ROLE_BREACHER && a->shield_up && a->shield_hp > 0.0f && md != 0u && post_align >= 0.5f) {
        kind = TS_EVADE_SHIELD_RUSH;
    } else if (md != 0u && a->crouched < TS_POSTURE_PRONE) {
        /* 8-way Omni-Vault: diagonals try their two cardinal components (E/W first, then N/S). */
        uint8_t wmd = ts_dyn_world_md(mdx, mdy);
        uint8_t cand[2];
        int n_cand = 0;
        if ((wmd & 1u) != 0u) {
            cand[n_cand++] = wmd;
        } else {
            cand[n_cand++] = (mdx >= 0.0f) ? 1u : 5u;
            cand[n_cand++] = (mdy >= 0.0f) ? 7u : 3u;
        }
        low = (a->crouched == TS_POSTURE_CROUCH);
        kind = TS_EVADE_NONE;
        for (int c = 0; c < n_cand; ++c) {
            if (try_start_cardinal_vault(env, i, cand[c])) {
                kind = TS_EVADE_VAULT;
                break;
            }
        }
        if (kind == TS_EVADE_VAULT) {
            /* try_start_cardinal_vault already paid TS_VAULT_STAMINA (== TS_DYN_EVADE_STAMINA) and its sound. */
            a->evade_kind = TS_EVADE_VAULT;
            a->evade_cd = ts_dyn_evade_cd(TS_EVADE_VAULT);
            a->evade_dx = 0.0f;
            a->evade_dy = 0.0f;
            a->dyn_flags = (uint8_t)((a->dyn_flags & (uint8_t)~(TS_DYN_LOW_VAULT_BIT | TS_DYN_PRE_POSTURE_MASK)) |
                                     (low ? TS_DYN_LOW_VAULT_BIT : 0u) | pre_bits);
            /* RFC #188 §3.2: 8 t for the Low Roll-Over (vs 6 t); the vault and the maneuver end on the same tick. */
            a->vault_ticks = ts_vault_total_ticks(a);
            a->evade_ticks = a->vault_ticks;
            a->steady_focus_q8 = 0u;
            return TS_EVADE_VAULT;
        }
        if (sprint_prev && spd > TS_DYN_SLIDE_MIN_SPEED && (a->vx * fx + a->vy * fy) >= TS_DYN_SLIDE_MIN_ALIGN * spd) {
            kind = TS_EVADE_SLIDE;
            dx = a->vx / spd;
            dy = a->vy / spd;
        } else if (a->crouched == TS_POSTURE_CROUCH) {
            kind = TS_EVADE_CROUCH_ROLL;
        } else {
            kind = TS_EVADE_DIVE;
        }
    } else if (a->crouched >= TS_POSTURE_PRONE) {
        /* Prone Side-Roll: lateral to the aim, toward the move side (default: right of the aim). */
        float px = -fy;
        float py = fx;
        float side = (md != 0u && (mdx * px + mdy * py) < 0.0f) ? -1.0f : 1.0f;
        kind = TS_EVADE_PRONE_ROLL;
        dx = side * px;
        dy = side * py;
    } else if (a->crouched == TS_POSTURE_CROUCH) {
        kind = TS_EVADE_CROUCH_ROLL;
    } else {
        kind = TS_EVADE_DIVE;
    }

    const uint8_t dur = ts_dyn_evade_dur(kind, env->spec.friction);
    /* Constant travel speed dist / dur <= TS_SPRINT_SPEED, scaled only by the map's speed_mult (never the role). */
    const float v = ts_dyn_evade_dist(kind) / ((float)dur * TS_DYN_TICK_DT) * env->spec.speed_mult;
    a->evade_kind = kind;
    a->evade_ticks = dur;
    a->evade_cd = ts_dyn_evade_cd(kind);
    a->evade_dx = dx * v;
    a->evade_dy = dy * v;
    a->stamina = fmaxf(0.0f, a->stamina - TS_DYN_EVADE_STAMINA);
    a->steady_focus_q8 = 0u;
    /* An earlier maneuver's temporary posture stays temporary (as on the vault path): a maneuver with an end
     * posture re-sets it at the end, and one without (Prone Side-Roll, Bull-Rush) leaves it releasable, so a
     * Dive then Side-Roll is still released by SPRINT or moving instead of staying prone for the round. */
    a->dyn_flags = (uint8_t)((a->dyn_flags & (uint8_t)~(TS_DYN_LOW_VAULT_BIT | TS_DYN_PRE_POSTURE_MASK)) | pre_bits);
    a->temp_posture_ticks = 0u;
    if (!(env->spec.rule_flags & TS_RULE_SILENT_STEPS)) {
        emit_sound(env, a->x, a->y, ts_dyn_evade_sound_r(kind, low) * env->spec.sound_range_mult, 12u,
                   a->team, 0u, (uint8_t)i);
    }
    return kind;
}

/* End a maneuver: clear it and apply the end posture. */
/* RFC #188 §3.1 post-maneuver weapon-ready recovery ticks and settle bloom (vaults use the M1 landing lock). */
TS_HD static inline uint8_t ts_dyn_evade_recovery(uint8_t kind) {
    switch (kind) {
        case TS_EVADE_DIVE: return 5u;
        case TS_EVADE_CROUCH_ROLL: return 5u;
        case TS_EVADE_PRONE_ROLL: return 4u;
        case TS_EVADE_SLIDE: return 4u;
        case TS_EVADE_SHIELD_RUSH: return TS_DYN_RUSH_END_LOCK;
        default: return 0u;
    }
}

TS_HD static inline float ts_dyn_evade_settle_rad(uint8_t kind) {
    switch (kind) {
        case TS_EVADE_DIVE: return 0.140f;
        case TS_EVADE_CROUCH_ROLL: return 0.157f;
        case TS_EVADE_PRONE_ROLL: return 0.105f;
        case TS_EVADE_SLIDE: return 0.122f;
        case TS_EVADE_SHIELD_RUSH: return 0.087f;
        default: return 0.0f;
    }
}

TS_HD static void ts_dyn_end_evade(TSAgent *a) {
    const uint8_t kind = a->evade_kind;
    const int low = (a->dyn_flags & TS_DYN_LOW_VAULT_BIT) != 0u;
    /* Ends after this tick's fire pass: +1 so the next `rec` firing passes stay locked (as the vault landing). */
    const uint8_t rec = ts_dyn_evade_recovery(kind);
    if (rec > 0u && a->gun_ready_cd < (uint8_t)(rec + 1u)) a->gun_ready_cd = (uint8_t)(rec + 1u);
    a->turn_bloom += ts_dyn_evade_settle_rad(kind);
    a->evade_kind = TS_EVADE_NONE;
    a->evade_ticks = 0u;
    a->evade_dx = 0.0f;
    a->evade_dy = 0.0f;
    a->dyn_flags = (uint8_t)(a->dyn_flags & (uint8_t)~TS_DYN_LOW_VAULT_BIT);
    if (kind == TS_EVADE_SLIDE || kind == TS_EVADE_CROUCH_ROLL || (kind == TS_EVADE_VAULT && low)) {
        ts_dyn_set_temp_posture(a, (uint8_t)TS_POSTURE_CROUCH);
    } else if (kind == TS_EVADE_DIVE) {
        ts_dyn_set_temp_posture(a, (uint8_t)TS_POSTURE_PRONE);
    } else if ((a->dyn_flags & TS_DYN_TEMP_POSTURE_BIT) == 0u) {
        a->dyn_flags = (uint8_t)(a->dyn_flags & (uint8_t)~TS_DYN_PRE_POSTURE_MASK);
    }
}

/* Shield Bull-Rush body hit: up to 25 dmg (frontal shield 65% absorb + non-flank Kevlar 30% cut),
 * 6-tick stagger unless absorbed by an intact shield, knockback applied in Phase 2a. */
TS_HD static void ts_dyn_rush_hit(TSEnv *env, int i, const TSRushHit *rh, float *env_rew) {
    TSAgent *a = &env->agents[i];
    const int j = (int)rh->target;
    TSAgent *v = &env->agents[j];
    if (v->alive) {
        const int realism = (env->spec.rule_flags & TS_RULE_TACTICAL_REALISM) != 0u;
        float vdx = rh->start_x - rh->end_x;
        float vdy = rh->start_y - rh->end_y;
        float vd2 = vdx * vdx + vdy * vdy;
        float dot_victim = 1.0f;
        if (vd2 > 1e-8f) {
            float inv_vd = 1.0f / sqrtf(vd2);
            dot_victim = ts_cosf(v->aim_rad) * (vdx * inv_vd) + ts_sinf(v->aim_rad) * (vdy * inv_vd);
        }
        int is_flank = (vd2 > 1e-8f && dot_victim < TS_FLANK_COS_LIM);
        int frontal_shield = (vd2 <= 1e-8f || dot_victim >= TS_SHIELD_COS_LIM);

        float dmg_after_shield = TS_DYN_RUSH_DMG;
        int shield_absorbed = 0;
        int shield_broke = 0;
        if (v->shield_up && v->shield_hp > 0.0f && frontal_shield) {
            float s_absorb = fminf(dmg_after_shield * TS_SHIELD_ABSORB_FRAC, v->shield_hp);
            if (s_absorb > 0.0f) {
                shield_absorbed = 1;
                v->shield_hp = fmaxf(0.0f, v->shield_hp - s_absorb);
                dmg_after_shield -= s_absorb;
                env->stats.shield_blocks++;
                if (v->team == 0u) env->stats.shield_blocks_blue++;
                else env->stats.shield_blocks_red++;
                emit_event_detail(env, TS_EV_SHIELD_BLOCK, j, i, 0u, TS_EVD_SHIELD_RUSH);
                if (v->shield_hp <= 0.0f) {
                    shield_broke = 1;
                    v->shield_hp = 0.0f;
                    v->shield_up = 0u;
                    if (realism && ts_get_shield_raise_cd(v) < TS_SHIELD_RAISE_CD) {
                        ts_set_shield_raise_cd(v, TS_SHIELD_RAISE_CD);
                    }
                }
            }
        }

        float dmg = dmg_after_shield;
        if (!is_flank && v->armor > 0.0f) {
            float armor_absorb = fminf(dmg_after_shield * 0.30f, v->armor);
            dmg = dmg_after_shield - armor_absorb;
            v->armor = fmaxf(0.0f, v->armor - armor_absorb);
        }

        if (!shield_absorbed || shield_broke) {
            if (v->gun_ready_cd < TS_DYN_STAGGER_TICKS) v->gun_ready_cd = TS_DYN_STAGGER_TICKS;
            if (ts_get_tag_ticks(v) < TS_DYN_STAGGER_TICKS) ts_set_tag_ticks(v, TS_DYN_STAGGER_TICKS);
        }
        if (dmg > 0.0f) {
            v->calm_ticks = 0u;
        }
        if (dmg > 0.0f || shield_broke) {
            v->steady_focus_q8 = 0u;
        }
        if (v->team != a->team && (dmg > 0.0f || shield_absorbed)) {
            ts_record_hit_dir(v, a->x, a->y);
        }
        push_tracer(env, rh->start_x, rh->start_y, v->x, v->y, TS_TRACER_SHIELD_CLANG, a->weapon, a->team, (uint8_t)i);

        float dmg_frac = dmg / fmaxf(1.0f, v->max_hp);
        env_rew[i * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.25f * dmg_frac;
        env_rew[j * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.20f * dmg_frac;
        v->hp -= dmg;
        if (v->hp <= 0.0f) {
            uint8_t kf = 0u;
            if (v->reload_cd > 0u) kf |= TS_EVF_VICTIM_RELOADING;
            if (v->blind_ticks > 0u) kf |= TS_EVF_VICTIM_BLINDED;
            if (v->suppression >= TS_SUPPRESS_ASSIST_MIN) kf |= TS_EVF_VICTIM_SUPPRESSED;
            emit_event_detail(env, TS_EV_KILL, i, j, kf, TS_EVD_SHIELD_RUSH);
            if (a->team == 0u) env->stats.kills_blue++;
            else env->stats.kills_red++;
            env_rew[i * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.50f;
            ts_award_flash_assist(env, env_rew, i, v);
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

    if (a->alive) {
        ts_dyn_end_evade(a);
    }
}

/* Team Communication RFC v7 K6: site sample point (0 = site center, 1..8 = radius ring inset 0.5m) */
TS_HD static inline void ts_site_sample_point(
    const TSEnv *env, int site_idx, int pt_idx, float *ox, float *oy
) {
    float sx = (site_idx == 0) ? env->site_a_x : env->site_b_x;
    float sy = (site_idx == 0) ? env->site_a_y : env->site_b_y;
    float sr = (site_idx == 0) ? env->site_a_r : env->site_b_r;
    if (pt_idx <= 0) {
        *ox = sx;
        *oy = sy;
        return;
    }
    float rr = fmaxf(0.5f, sr - 0.5f);
    int ri = (pt_idx - 1) & 7;
    const float dim_f = (float)ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    *ox = clampf(sx + rr * TS_SITE_RING_COS[ri], 1.0f, dim_f - 1.0f);
    *oy = clampf(sy + rr * TS_SITE_RING_SIN[ri], 1.0f, dim_f - 1.0f);
}

/* K6: On public "bomb armed somewhere" transition, clear defenders' stale pre-plant CLEAR/sight cache
 * so defenders must verify sites after the bomb is armed. */
TS_HD static inline void ts_k6_on_bomb_armed(TSEnv *env) {
    const int n_agents = (int)env->n_agents;
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (a->team != 1u) continue;
        a->site_quiet_ticks[0] = 0u;
        a->site_quiet_ticks[1] = 0u;
        for (int s = 0; s < 2; ++s) {
            if (a->site_know_state[s] == TS_SITE_KNOW_CLEAR) {
                a->site_know_state[s] = TS_SITE_KNOW_UNKNOWN;
                a->site_know_age[s] = 0u;
            }
            for (int p = 0; p < 9; ++p) {
                a->site_vis_age[s][p] = 255u;
            }
        }
    }
}

/* K6: Per-tick honest bomb-site knowledge update (attackers always know; defenders need positive evidence). */
TS_HD TS_NOINLINE static void ts_update_k6_site_knowledge(TSEnv *env) {
    const int n_agents = (int)env->n_agents;
    const float eff_beep_r = TS_BOMB_BEEP_RADIUS * env->spec.sound_range_mult;

    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive) continue;

        if (a->team == 0u) {
            /* Attackers always know which site they armed (or are planting). */
            if (env->armed_site == 1u) {
                a->site_know_state[0] = TS_SITE_KNOW_ARMED;
                a->site_know_age[0] = 0u;
                a->site_know_state[1] = TS_SITE_KNOW_CLEAR;
                a->site_know_age[1] = 0u;
            } else if (env->armed_site == 2u) {
                a->site_know_state[0] = TS_SITE_KNOW_CLEAR;
                a->site_know_age[0] = 0u;
                a->site_know_state[1] = TS_SITE_KNOW_ARMED;
                a->site_know_age[1] = 0u;
            } else {
                a->site_know_state[0] = (env->site_a_prog > 0.0f) ? TS_SITE_KNOW_PLANTING : TS_SITE_KNOW_UNKNOWN;
                a->site_know_state[1] = (env->site_b_prog > 0.0f) ? TS_SITE_KNOW_PLANTING : TS_SITE_KNOW_UNKNOWN;
                a->site_know_age[0] = 0u;
                a->site_know_age[1] = 0u;
            }
            continue;
        }

        /* Defender: age existing knowledge and sight sample points */
        for (int s = 0; s < 2; ++s) {
            if (a->site_know_state[s] != TS_SITE_KNOW_UNKNOWN && a->site_know_age[s] < 0xFFFFu) {
                a->site_know_age[s]++;
            }
            for (int p = 0; p < 9; ++p) {
                if (a->site_vis_age[s][p] < 255u) a->site_vis_age[s][p]++;
            }
        }

        /* 1. Planting: heard an attacker's TS_SOUND_SITE_CHANNEL sound */
        int heard_plant_site[2] = { 0, 0 };
        for (int si = 0; si < TS_MAX_SOUNDS; ++si) {
            const TSSound *sn = &env->sounds[si];
            if (!sn->active || sn->kind != TS_SOUND_SITE_CHANNEL || sn->team != 0u) continue;
            if (ts_acoustic_hear_check(env->tiles, env->spec.rule_flags,
                                       a->x, a->y, sn->x, sn->y,
                                       sn->kind, sn->radius, NULL, NULL)) {
                float dxa = sn->x - env->site_a_x, dya = sn->y - env->site_a_y;
                float dxb = sn->x - env->site_b_x, dyb = sn->y - env->site_b_y;
                int s = (dxa * dxa + dya * dya <= dxb * dxb + dyb * dyb) ? 0 : 1;
                heard_plant_site[s] = 1;
                a->site_quiet_ticks[s] = 0u;
                if (a->site_know_state[s] != TS_SITE_KNOW_ARMED) {
                    a->site_know_state[s] = TS_SITE_KNOW_PLANTING;
                    a->site_know_age[s] = 0u;
                }
            }
        }

        /* 2. Armed by bomb beep (reserved slot, never dropped) */
        int heard_beep_site = -1;
        if (env->bomb_beep_sound.active) {
            float bx = env->bomb_beep_sound.x;
            float by = env->bomb_beep_sound.y;
            float br = env->bomb_beep_sound.radius;
            if (ts_acoustic_hear_check(env->tiles, env->spec.rule_flags,
                                       a->x, a->y, bx, by,
                                       env->bomb_beep_sound.kind, br, NULL, NULL)) {
                float dxa = bx - env->site_a_x, dya = by - env->site_a_y;
                float dxb = bx - env->site_b_x, dyb = by - env->site_b_y;
                int s = (dxa * dxa + dya * dya <= dxb * dxb + dyb * dyb) ? 0 : 1;
                heard_beep_site = s;
                a->site_know_state[s] = TS_SITE_KNOW_ARMED;
                a->site_know_age[s] = 0u;
                a->site_quiet_ticks[s] = 0u;
            }
        }

        /* 3. Armed by sight of (armed_x, armed_y) within 20 m + positive sight-clear (centre + 8 ring pts) */
        if (a->blind_ticks == 0u) {
            float eye_x = a->x, eye_y = a->y;
            int lean_side = 0;
            compute_lean_pose_agent(env, env->tiles, a, &eye_x, &eye_y, &lean_side);
            float sight_z = ts_agent_sight_z(a);
            float eff_vr = compute_eff_vision_range(env, a);
            float sight_lim = fminf(TS_SITE_CLEAR_SIGHT_RANGE, eff_vr);
            float sight_lim2 = sight_lim * sight_lim;
            float ca = ts_cosf(a->aim_rad);
            float sa = ts_sinf(a->aim_rad);
            float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u];
            float chf = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);

            if (env->armed_site != 0u) {
                float bdx = env->armed_x - eye_x;
                float bdy = env->armed_y - eye_y;
                float bd2 = bdx * bdx + bdy * bdy;
                if (bd2 <= sight_lim2) {
                    int in_fov = (bd2 < 1e-6f);
                    if (!in_fov) {
                        float inv_d = 1.0f / sqrtf(bd2);
                        in_fov = ((ca * bdx + sa * bdy) * inv_d >= chf);
                    }
                    if (in_fov && has_los_z(env, eye_x, eye_y, sight_z,
                                            env->armed_x, env->armed_y, 0.35f, NULL, NULL)) {
                        int as = (int)env->armed_site - 1;
                        a->site_know_state[as] = TS_SITE_KNOW_ARMED;
                        a->site_know_age[as] = 0u;
                        a->site_quiet_ticks[as] = 0u;
                    }
                }
            }

#if defined(__CUDACC__)
            #pragma unroll 1
#endif
            for (int s = 0; s < 2; ++s) {
                if (a->site_know_state[s] == TS_SITE_KNOW_ARMED) continue;
                int all_seen_recent = 1;
#if defined(__CUDACC__)
                #pragma unroll 1
#endif
                for (int p = 0; p < 9; ++p) {
                    float px, py;
                    ts_site_sample_point(env, s, p, &px, &py);
                    uint8_t tile = tile_at(env->tiles, (int)px, (int)py);
                    if (tile == TS_TILE_WALL || tile == TS_TILE_THIN_COVER ||
                        tile == TS_TILE_DOOR || tile == TS_TILE_LOW_COVER) {
                        a->site_vis_age[s][p] = 0u;
                        continue;
                    }
                    float dx = px - eye_x;
                    float dy = py - eye_y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 <= sight_lim2) {
                        int in_fov = (d2 < 1e-6f);
                        if (!in_fov) {
                            float inv_d = 1.0f / sqrtf(d2);
                            in_fov = ((ca * dx + sa * dy) * inv_d >= chf);
                        }
                        if (in_fov && has_los_z(env, eye_x, eye_y, sight_z, px, py, 0.35f, NULL, NULL)) {
                            a->site_vis_age[s][p] = 0u;
                        }
                    }
                    if (a->site_vis_age[s][p] > TS_SITE_CLEAR_SIGHT_TICKS) {
                        all_seen_recent = 0;
                    }
                }
                if (all_seen_recent && !heard_plant_site[s]) {
                    a->site_know_state[s] = TS_SITE_KNOW_CLEAR;
                    a->site_know_age[s] = 0u;
                }
            }
        }

        /* 4. Hearing-clear: within (beep_r - site_r) of site center for 30 ticks with no beep
         * once a bomb is publicly announced armed. With wall/door occlusion active, require an
         * unoccluded path to every non-solid sample point in the site so a bomb planted behind
         * interior cover cannot stay inaudible and poison the site to CLEAR. */
        if (env->armed_site != 0u) {
#if defined(__CUDACC__)
            #pragma unroll 1
#endif
            for (int s = 0; s < 2; ++s) {
                if (a->site_know_state[s] == TS_SITE_KNOW_ARMED || heard_plant_site[s]) {
                    a->site_quiet_ticks[s] = 0u;
                    continue;
                }
                float sx = (s == 0) ? env->site_a_x : env->site_b_x;
                float sy = (s == 0) ? env->site_a_y : env->site_b_y;
                float sr = (s == 0) ? env->site_a_r : env->site_b_r;
                float clear_r = fmaxf(0.0f, eff_beep_r - sr);
                float dx = a->x - sx;
                float dy = a->y - sy;
                float d2 = dx * dx + dy * dy;
                if (clear_r > 0.0f && d2 <= clear_r * clear_r && heard_beep_site != s) {
                    int site_acoustic_clear = 1;
                    if ((env->spec.rule_flags & TS_RULE_LEGACY_ACOUSTICS) == 0u) {
#if defined(__CUDACC__)
                        #pragma unroll 1
#endif
                        for (int p = 0; p < 9; ++p) {
                            float px, py;
                            ts_site_sample_point(env, s, p, &px, &py);
                            uint8_t pt = tile_at(env->tiles, (int)px, (int)py);
                            if (pt == TS_TILE_WALL || pt == TS_TILE_THIN_COVER ||
                                pt == TS_TILE_DOOR || pt == TS_TILE_LOW_COVER) {
                                continue;
                            }
                            float pdx = px - a->x;
                            float pdy = py - a->y;
                            float pd = sqrtf(pdx * pdx + pdy * pdy);
                            if (ts_acoustic_occlusion_bail(
                                    env->tiles, a->x, a->y, px, py, pd, 0.0f) != 0.0f) {
                                site_acoustic_clear = 0;
                                break;
                            }
                        }
                    }
                    if (site_acoustic_clear) {
                        if (a->site_quiet_ticks[s] < 255u) a->site_quiet_ticks[s]++;
                        if (a->site_quiet_ticks[s] >= TS_SITE_CLEAR_QUIET_TICKS) {
                            a->site_know_state[s] = TS_SITE_KNOW_CLEAR;
                            a->site_know_age[s] = 0u;
                        }
                    } else {
                        a->site_quiet_ticks[s] = 0u;
                    }
                } else {
                    a->site_quiet_ticks[s] = 0u;
                }
            }
        }
    }
}

#include "tactiswarm_comms.h"

/* Outlined whole-phase helpers (issue #781): keep cold/opt-in stack frames
 * (TSMeleeHit[24], TSRushHit[24], knock_*) and branchy CFGs out of step_env().
 * Call sites are loop-free top-level phases to avoid nvcc 12.8 UR loop-counter
 * hoisting bugs across divergent CALL.REL.NOINC branches. TS_NOINLINE is empty
 * on C99 host builds, so CPU codegen is unchanged. */
TS_HD TS_NOINLINE static uint32_t ts_step_melee_pass(
    TSEnv *env, const uint8_t *exec_act, float *env_rew
) {
    const int n_agents = (int)env->n_agents;
    const uint32_t flags = env->spec.rule_flags;
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const int dyn_move = (flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
    const int realism_core = realism || dyn_move;
    uint32_t meleed_mask = 0u;
    TSMeleeHit melee_hits[TS_MAX_AGENTS];
    for (int i = 0; i < n_agents; ++i) {
        melee_hits[i].active = 0u;
    }

    /* Phase 1: symmetric scan over all swinging agents before any damage is applied */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive || a->vault_ticks > 0u || a->fire_cd > 0u) continue;
        if (dyn_move && ts_dyn_gun_locked(a)) continue;
        int want_melee = (exec_act[i] == TS_ACT_MELEE) ||
                         (exec_act[i] == 2u && a->weapon == TS_WEAPON_KNIFE && a->draw_cd == 0u);
        if (!want_melee) continue;

        meleed_mask |= (1u << (uint32_t)i);
        a->reload_cd = 0u;
        a->fire_cd = WEAPONS[TS_WEAPON_KNIFE].fire_cd;
        a->melee_anim_ticks = (uint8_t)TS_MELEE_ANIM_TICKS;
        a->steady_focus_q8 = 0u;
        a->shield_fire_cd = TS_SHIELD_FIRE_CD;
        a->shield_up = 0u;
        a->idle_no_fire_ticks = 0u;
        a->calm_ticks = 0u;
        emit_sound(
            env, a->x, a->y,
            TS_MELEE_SOUND_RADIUS * env->spec.sound_range_mult,
            TS_MELEE_SOUND_TTL, a->team, TS_SOUND_MELEE, (uint8_t)i
        );

        const float max_r = (a->blind_ticks > 0u) ? TS_MELEE_BLIND_RANGE : TS_MELEE_RANGE;
        const float max_r2 = max_r * max_r;
        const float ca = ts_cosf(a->aim_rad);
        const float sa = ts_sinf(a->aim_rad);

        int best_j = -1;
        float best_d2 = max_r2 + 1.0f;
        float best_dot = -2.0f;

        for (int j = 0; j < n_agents; ++j) {
            if (j == i) continue;
            const TSAgent *v = &env->agents[j];
            if (!v->alive) continue;
            if (v->team == a->team && !(flags & TS_RULE_FRIENDLY_FIRE)) continue;

            float dx = v->x - a->x;
            float dy = v->y - a->y;
            float d2 = dx * dx + dy * dy;
            if (d2 > max_r2) continue;

            float dot_att = 1.0f;
            if (d2 > 1e-8f) {
                float dist = sqrtf(d2);
                float inv_d = 1.0f / dist;
                dot_att = ca * (dx * inv_d) + sa * (dy * inv_d);
                if (dot_att < TS_MELEE_COS_LIM) continue;
                int allow_tx = -1, allow_ty = -1;
                if (v->vault_ticks > 0u) {
                    int vtx = (int)floorf(v->x);
                    int vty = (int)floorf(v->y);
                    if (tile_at(env->tiles, vtx, vty) == TS_TILE_LOW_COVER) {
                        int atx = (int)floorf(a->x);
                        int aty = (int)floorf(a->y);
                        if (atx != vtx || aty != vty) {
                            allow_tx = vtx;
                            allow_ty = vty;
                        }
                    }
                }
                if (!segment_clear_of_move_tiles_ex(env->tiles, a->x, a->y, v->x, v->y, allow_tx, allow_ty)) continue;
            }

            if (best_j < 0 || d2 < best_d2 - 1e-6f ||
                (fabsf(d2 - best_d2) <= 1e-6f && dot_att > best_dot)) {
                best_j = j;
                best_d2 = d2;
                best_dot = dot_att;
            }
        }

        TSMeleeHit *mh = &melee_hits[i];
        mh->active = 1u;
        if (best_j >= 0) {
            const TSAgent *v = &env->agents[best_j];
            mh->hit = 1u;
            mh->target = (uint8_t)best_j;
            mh->is_backstab = 0u;
            mh->hit_shield = 0u;
            mh->end_x = v->x;
            mh->end_y = v->y;

            float vdx = a->x - v->x;
            float vdy = a->y - v->y;
            float vd2 = vdx * vdx + vdy * vdy;
            float dot_victim = 1.0f;
            if (vd2 > 1e-8f) {
                float inv_vd = 1.0f / sqrtf(vd2);
                dot_victim = ts_cosf(v->aim_rad) * (vdx * inv_vd) + ts_sinf(v->aim_rad) * (vdy * inv_vd);
            }

            if (v->team != a->team && a->blind_ticks == 0u &&
                vd2 > 1e-8f && dot_victim <= TS_MELEE_BACKSTAB_COS) {
                mh->is_backstab = 1u;
                mh->raw_dmg = fmaxf(TS_MELEE_BACKSTAB_DMG * env->spec.hp_mult, v->max_hp);
            } else {
                mh->raw_dmg = (a->blind_ticks > 0u) ? TS_MELEE_BLIND_DMG : TS_MELEE_FRONT_DMG;
                if (v->team != a->team && v->shield_up && v->shield_hp > 0.0f &&
                    (vd2 <= 1e-8f || dot_victim >= TS_SHIELD_COS_LIM)) {
                    mh->hit_shield = 1u;
                }
            }
        } else {
            mh->hit = 0u;
            mh->target = TS_EV_NONE_AGENT;
            mh->is_backstab = 0u;
            mh->hit_shield = 0u;
            mh->raw_dmg = 0.0f;
            uint8_t ht = TS_TILE_EMPTY;
            float tw = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 1.60f, &ht, NULL, NULL);
            mh->end_x = a->x + ca * tw;
            mh->end_y = a->y + sa * tw;
        }
    }

    /* Phase 2: simultaneous application of melee hits & kills */
    for (int i = 0; i < n_agents; ++i) {
        const TSMeleeHit *mh = &melee_hits[i];
        if (!mh->active) continue;
        const TSAgent *a = &env->agents[i];
        if (!mh->hit) {
            push_tracer(
                env, a->x, a->y, mh->end_x, mh->end_y,
                TS_TRACER_MELEE_MISS, TS_WEAPON_KNIFE, a->team, (uint8_t)i
            );
            env_rew[i * TS_NUM_REW_COMPS + TS_REW_UTILITY] -= TS_MELEE_MISS_REW_PEN;
            continue;
        }
        int j = (int)mh->target;
        TSAgent *v = &env->agents[j];

        float absorb = 0.0f;
        int shield_absorbed = 0;
        if (mh->hit_shield && v->shield_hp > 0.0f) {
            absorb = fminf(mh->raw_dmg, fminf(TS_MELEE_SHIELD_ABSORB, v->shield_hp));
            if (absorb > 0.0f) {
                shield_absorbed = 1;
                v->shield_hp = fmaxf(0.0f, v->shield_hp - absorb);
                if (v->shield_hp <= 0.0f) {
                    v->shield_up = 0u;
                }
                env->stats.shield_blocks++;
                if (v->team == 0u) env->stats.shield_blocks_blue++;
                else env->stats.shield_blocks_red++;
                emit_event(env, TS_EV_SHIELD_BLOCK, j, i, 0u);
            }
        }

        float dmg = fmaxf(0.0f, mh->raw_dmg - absorb);
        uint8_t hit_kind = shield_absorbed
            ? (uint8_t)TS_TRACER_SHIELD_CLANG
            : (mh->is_backstab ? (uint8_t)TS_TRACER_MELEE_BACKSTAB : (uint8_t)TS_TRACER_MELEE_SLASH);
        push_tracer(
            env, a->x, a->y, mh->end_x, mh->end_y,
            hit_kind, TS_WEAPON_KNIFE, a->team, (uint8_t)i
        );

        if (v->team == a->team) {
            env->stats.friendly_fire_hits++;
            emit_event(env, TS_EV_FRIENDLY_FIRE, i, j, TS_EVF_MELEE);
            env_rew[i * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.15f;
        } else {
            if (mh->is_backstab) {
                env->stats.flank_hits++;
            }
            float dmg_frac = dmg / fmaxf(1.0f, v->max_hp);
            env_rew[i * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.25f * dmg_frac;
            env_rew[j * TS_NUM_REW_COMPS + TS_REW_COMBAT] -= 0.20f * dmg_frac;
        }

        if (dmg > 0.0f) {
            v->calm_ticks = 0u;
            if (realism_core && v->team != a->team && !shield_absorbed) {
                ts_set_tag_ticks(v, dyn_move ? TS_DYN_TAG_TICKS : TS_TAG_TICKS);
            }
        }
        if (v->alive) {
            if (v->team != a->team && (dmg > 0.0f || shield_absorbed)) {
                ts_record_hit_dir(v, a->x, a->y);
            }
            v->hp -= dmg;
            if (v->hp <= 0.0f) {
                if (v->team != a->team) {
                    uint8_t kf = TS_EVF_MELEE;
                    if (mh->is_backstab) kf |= (uint8_t)(TS_EVF_BACKSTAB | TS_EVF_FLANK);
                    if (v->reload_cd > 0u) kf |= TS_EVF_VICTIM_RELOADING;
                    if (v->blind_ticks > 0u) kf |= TS_EVF_VICTIM_BLINDED;
                    if (v->suppression >= TS_SUPPRESS_ASSIST_MIN) kf |= TS_EVF_VICTIM_SUPPRESSED;
                    emit_event(env, TS_EV_KILL, i, j, kf);
                    if (a->team == 0u) env->stats.kills_blue++;
                    else env->stats.kills_red++;
                    env_rew[i * TS_NUM_REW_COMPS + TS_REW_COMBAT] += 0.50f;
                    ts_award_flash_assist(env, env_rew, i, v);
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
    }
    return meleed_mask;
}

TS_HD TS_NOINLINE static void ts_step_dyn_maneuvers(
    TSEnv *env, const float *evade_x0, const float *evade_y0, float *env_rew, int map_dim
) {
    const int n_agents = (int)env->n_agents;
    const float rush_r = 2.0f * TS_AGENT_RADIUS + 0.10f;
    TSRushHit rush_hits[TS_MAX_AGENTS];
    for (int i = 0; i < TS_MAX_AGENTS; ++i) {
        rush_hits[i].active = 0u;
    }
    /* Phase 1: snapshot all Bull-Rush contacts against pre-hit state (order-independent). */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive || a->evade_ticks == 0u) continue;
        if (a->evade_kind == TS_EVADE_VAULT) {
            a->evade_ticks--;
            if (a->evade_ticks == 0u) ts_dyn_end_evade(a);
            continue;
        }
        float sp = sqrtf(a->evade_dx * a->evade_dx + a->evade_dy * a->evade_dy);
        float ux = (sp > 1e-6f) ? a->evade_dx / sp : 0.0f;
        float uy = (sp > 1e-6f) ? a->evade_dy / sp : 0.0f;
        if (a->evade_kind == TS_EVADE_SHIELD_RUSH) {
            if (!a->shield_up || a->shield_hp <= 0.0f) {
                ts_dyn_end_evade(a);
                continue;
            }
            int hit = -1;
            float best = rush_r * rush_r;
            for (int j = 0; j < n_agents; ++j) {
                const TSAgent *v = &env->agents[j];
                if (j == i || !v->alive || v->team == a->team) continue;
                float dx = v->x - a->x;
                float dy = v->y - a->y;
                float d2 = dx * dx + dy * dy;
                if (d2 >= best) continue;
                if (d2 > 1e-8f && (dx * ux + dy * uy) < 0.5f * sqrtf(d2)) continue;
                best = d2;
                hit = j;
            }
            if (hit >= 0) {
                TSRushHit *rh = &rush_hits[i];
                rh->active = 1u;
                rh->target = (uint8_t)hit;
                rh->ux = (sp > 1e-6f) ? ux : ts_cosf(a->aim_rad);
                rh->uy = (sp > 1e-6f) ? uy : ts_sinf(a->aim_rad);
                rh->start_x = a->x;
                rh->start_y = a->y;
                rh->end_x = env->agents[hit].x;
                rh->end_y = env->agents[hit].y;
                continue;
            }
        }
        float progress = (a->x - evade_x0[i]) * ux + (a->y - evade_y0[i]) * uy;
        a->evade_ticks--;
        if (a->evade_ticks == 0u || progress < TS_DYN_EVADE_MIN_PROGRESS * sp * TS_DYN_TICK_DT) {
            ts_dyn_end_evade(a);
        }
    }
    /* Phase 2a: accumulate and apply knockback symmetrically (order-independent). */
    float knock_vx[TS_MAX_AGENTS];
    float knock_vy[TS_MAX_AGENTS];
    uint8_t knock_cnt[TS_MAX_AGENTS];
    for (int j = 0; j < TS_MAX_AGENTS; ++j) {
        knock_vx[j] = 0.0f;
        knock_vy[j] = 0.0f;
        knock_cnt[j] = 0u;
    }
    for (int i = 0; i < n_agents; ++i) {
        const TSRushHit *rh = &rush_hits[i];
        if (!rh->active) continue;
        int j = (int)rh->target;
        knock_vx[j] += rh->ux * TS_DYN_RUSH_KNOCK_SPEED;
        knock_vy[j] += rh->uy * TS_DYN_RUSH_KNOCK_SPEED;
        knock_cnt[j] = 1u;
    }
    for (int j = 0; j < n_agents; ++j) {
        if (!knock_cnt[j]) continue;
        TSAgent *v = &env->agents[j];
        for (int s = 0; s < TS_SUBSTEPS; ++s) {
            float kvx = knock_vx[j];
            float kvy = knock_vy[j];
            v->x += kvx * TS_DT_SUB;
            v->y += kvy * TS_DT_SUB;
            resolve_tile_collision_dim(env->tiles, map_dim, &v->x, &v->y, &kvx, &kvy);
        }
    }
    /* Phase 2b: resolve shield, Kevlar armor, stagger, damage, kills & end rush. */
    for (int i = 0; i < n_agents; ++i) {
        const TSRushHit *rh = &rush_hits[i];
        if (!rh->active) continue;
        ts_dyn_rush_hit(env, i, rh, env_rew);
    }
}

/* step_env Phase 1 (1, 1b, 1c): timed-entity decay, suppression/blindness, two-pass canisters.
 * TS_HD static inline preserves step_env()'s outlined CUDA frame & zero-spill register allocation. */
TS_HD static inline void ts_step_decay_and_canisters(
    TSEnv *env,
    float *env_rew,
    int n_agents,
    uint32_t flags,
    float map_dim_f
) {
    /* 1. Decay timed entities (smokes + B3 0.5s billowing bloom, sounds, pings, popped flashes) */
    const int realism_s1 = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const uint16_t sm_init_ttl = (uint16_t)(env->spec.smoke_duration_s * TS_POLICY_HZ);
    const float sm_target_r = env->spec.smoke_radius;
    const float sm_min_r = fminf(TS_SMOKE_BLOOM_INIT_R, sm_target_r);
    for (int i = 0; i < TS_MAX_SMOKES; ++i) {
        if (env->smokes[i].active) {
            if (env->smokes[i].ttl <= 1u) {
                env->smokes[i].active = 0;
            } else {
                env->smokes[i].ttl--;
                if (realism_s1) {
                    uint16_t elapsed = (sm_init_ttl > env->smokes[i].ttl)
                        ? (uint16_t)(sm_init_ttl - env->smokes[i].ttl) : 0u;
                    if (elapsed <= TS_SMOKE_BLOOM_TICKS) {
                        float frac = (float)elapsed / (float)TS_SMOKE_BLOOM_TICKS;
                        env->smokes[i].radius = sm_min_r + (sm_target_r - sm_min_r) * frac;
                    }
                }
            }
        }
    }
    for (int i = 0; i < TS_MAX_SOUNDS; ++i) {
        if (env->sounds[i].active) {
            if (env->sounds[i].ttl <= 1u) env->sounds[i].active = 0;
            else env->sounds[i].ttl--;
        }
    }
    if (env->bomb_beep_sound.active) {
        if (env->bomb_beep_sound.ttl <= 1u) env->bomb_beep_sound.active = 0u;
        else env->bomb_beep_sound.ttl--;
    }
    for (int i = 0; i < TS_MAX_PINGS; ++i) {
        if (env->pings[i].active) {
            if (env->pings[i].ttl <= 1u) env->pings[i].active = 0;
            else env->pings[i].ttl--;
        }
    }
    for (int i = 0; i < TS_MAX_FLASHES; ++i) {
        if (env->flashes[i].active && env->flashes[i].popped) {
            env->flashes[i].active = 0u;
            env->flashes[i].popped = 0u;
        }
    }

    /* 1b. Symmetric per-tick suppression decay, blindness decay, hit-confirm clear & calm timer */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        a->k2_tick_death_mask = 0u;
        a->comms_flags &= (uint8_t)~TS_COMMS_FLAG_CHANNELING;
        ts_set_hit_confirm(a, 0u);
        if (!a->alive) {
            a->blind_ticks = 0u;
            ts_set_last_blinder(a, -1);
            if (a->death_alert_ttl > 0u) a->death_alert_ttl--;
            continue;
        }
        if (a->last_hit_ttl > 0u) a->last_hit_ttl--;
        if (a->blind_ticks > 0u) {
            a->blind_ticks--;
            if (a->blind_ticks == 0u) ts_set_last_blinder(a, -1);
        } else {
            ts_set_last_blinder(a, -1);
        }
        if (a->calm_ticks < 0xFFFFu) a->calm_ticks++;
        if (a->suppression > 0.0f) {
            if (a->suppress_calm_ticks < TS_SUPPRESS_CALM_TICKS) {
                a->suppress_calm_ticks++;
            } else {
                a->suppression = fmaxf(0.0f, a->suppression - TS_SUPPRESS_DECAY);
            }
        }
    }

    /* 1c. Tick active canisters in two passes so same-tick smoke spawns resolve before HEs
     * regardless of flashes[] slot order. */
    for (int i = 0; i < TS_MAX_FLASHES; ++i) {
        TSFlash *fl = &env->flashes[i];
        if (!fl->active || fl->popped || fl->_pad != TS_CANISTER_SMOKE) continue;
        if (fl->ttl <= 1u) {
            float sx = clampf(fl->x, 1.5f, map_dim_f - 1.5f);
            float sy = clampf(fl->y, 1.5f, map_dim_f - 1.5f);
            spawn_smoke(env, sx, sy, sm_min_r, sm_init_ttl, fl->team);
            emit_sound(env, sx, sy, 16.0f * env->spec.sound_range_mult, 14u, fl->team, 2u, fl->owner);
            fl->ttl = 0u;
            fl->vx = 0.0f;
            fl->vy = 0.0f;
            fl->active = 0u;
            fl->popped = 0u;
        } else {
            fl->ttl--;
        }
    }
    for (int i = 0; i < TS_MAX_FLASHES; ++i) {
        TSFlash *fl = &env->flashes[i];
        if (!fl->active || fl->popped || fl->_pad == TS_CANISTER_SMOKE) continue;
        if (fl->ttl <= 1u) {
            if (fl->_pad == TS_CANISTER_HE) {
                detonate_he(env, fl, env_rew);
            } else {
                pop_flash(env, fl, env_rew);
            }
        } else {
            fl->ttl--;
        }
    }
}

/* Shared HE frag grenade throw helper (legacy Scout act_idx==3 and RFC #1561 Breacher TS_ACT_HE==8).
 * Keeps smoke_cd shared until self_obs and src/model.py:compute_stance_mask expose a second cooldown. */
TS_HD static inline void ts_throw_he(TSEnv *env, int i, TSAgent *a, float map_dim_f, int realism) {
    a->smoke_cd = realism ? TS_SMOKE_CD_REALISM : 10u;
    if (realism && a->fire_cd < TS_UTIL_HOLSTER_CD) {
        a->fire_cd = TS_UTIL_HOLSTER_CD;
    }
    float ca = ts_cosf(a->aim_rad);
    float sa = ts_sinf(a->aim_rad);
    uint8_t ht = TS_TILE_EMPTY;
    float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 0.55f, &ht, NULL, NULL);
    float sp_d = (ht != TS_TILE_EMPTY) ? fmaxf(0.0f, d - 0.1f) : 0.40f;
    float fx = clampf(a->x + ca * sp_d, 1.1f, map_dim_f - 1.1f);
    float fy = clampf(a->y + sa * sp_d, 1.1f, map_dim_f - 1.1f);
    float throw_spd = (ts_voluntary_posture(a) != TS_POSTURE_STAND)
        ? TS_HE_CROUCH_SPEED : TS_HE_SPEED;
    spawn_canister(
        env, fx, fy, ca * throw_spd, sa * throw_spd,
        a->team, (uint8_t)i, TS_CANISTER_HE, TS_HE_FUSE_TICKS
    );
    if (a->team == 0u) env->stats.he_thrown_blue++;
    else env->stats.he_thrown_red++;
}

/* Issue #1447: shared enemy-LOS exposure check for TS_EV_RELOAD_START (auto & AI manual reload). */
TS_HD static inline uint8_t ts_reload_is_exposed(const TSEnv *env, const TSAgent *a, int n_agents) {
    for (int j = 0; j < n_agents; ++j) {
        const TSAgent *e = &env->agents[j];
        if (!e->alive || e->team == a->team) continue;
        float edx = e->x - a->x, edy = e->y - a->y;
        float spot_vr = ts_target_spot_range(env, e, a, env->spec.vision_range);
        if (edx * edx + edy * edy > spot_vr * spot_vr) continue;
        if (has_los_z(env, e->x, e->y, ts_agent_sight_z(e), a->x, a->y, ts_agent_sight_z(a), NULL, NULL)) {
            return 1u;
        }
    }
    return 0u;
}

/* step_env Phase 2 (2a, 2b Pass 1 & Pass 2): site pre-check, action decode, firearms/utility & melee. */
TS_HD static inline void ts_step_decode_and_actions(
    TSEnv *env,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    const uint8_t *postures,
    const uint8_t *reloads,
    float *env_rew,
    int n_agents,
    int ts,
    uint32_t flags,
    float map_dim_f,
    uint8_t *exec_move,
    uint8_t *exec_act,
    uint8_t *is_sprinting,
    uint8_t *tagged_active,
    float *dir_speed_mult,
    float *exec_daim,
    float *exec_mdx,
    float *exec_mdy,
    uint32_t *out_fired_mask,
    uint32_t *out_meleed_mask,
    uint32_t *out_focus_cut_hi_mask,
    uint32_t *out_no_idle_auto_reload_mask
) {
    uint32_t fired_mask = 0u;
    uint32_t meleed_mask = 0u;
    uint32_t no_idle_auto_mask = 0u;
    uint8_t exec_reload[TS_MAX_AGENTS];
    for (int i = 0; i < TS_MAX_AGENTS; ++i) exec_reload[i] = (uint8_t)TS_RELOAD_ACT_AUTO;
    /* 2a. Pre-compute site occupancy so channeling_site drops Breacher shield before movement & combat */
    int pre_blue_in_a = 0, pre_red_in_a = 0;
    int pre_blue_in_b = 0, pre_red_in_b = 0;
    const float pre_ra2 = env->site_a_r * env->site_a_r;
    const float pre_rb2 = env->site_b_r * env->site_b_r;
    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        float dxa = a->x - env->site_a_x, dya = a->y - env->site_a_y;
        if (dxa * dxa + dya * dya <= pre_ra2) {
            if (a->team == 0u) pre_blue_in_a++;
            else pre_red_in_a++;
        }
        float dxb = a->x - env->site_b_x, dyb = a->y - env->site_b_y;
        if (dxb * dxb + dyb * dyb <= pre_rb2) {
            if (a->team == 0u) pre_blue_in_b++;
            else pre_red_in_b++;
        }
    }

    /* Decode actions symmetrically, update aim/crouch/vault/shield/sprint-breach BEFORE firing */
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const int ammo_cqb = (flags & TS_RULE_AMMO_CQB) != 0u;
    /* RFC #188: TS_RULE_DYNAMIC_MOVEMENT also enables B2 tagging and the B8 suppressed turn clamp on its own. */
    const int dyn_move = (flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
    const int realism_core = realism || dyn_move;
    uint8_t delay = env->spec.action_delay_ticks;

    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        exec_move[i] = 0;
        exec_act[i] = 0;
        is_sprinting[i] = 0;
        tagged_active[i] = 0;
        dir_speed_mult[i] = 1.0f;
        exec_daim[i] = 0.0f;
        exec_mdx[i] = 0.0f;
        exec_mdy[i] = 0.0f;
        if (!a->alive) continue;

        const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];

        if (a->fire_cd > 0) a->fire_cd--;
        if (a->smoke_cd > 0) a->smoke_cd--;
        if (a->ping_cd > 0) a->ping_cd--;
        if (a->shield_fire_cd > 0u) a->shield_fire_cd--;
        if (a->draw_cd > 0u) a->draw_cd--;
        if (a->melee_anim_ticks > 0u) a->melee_anim_ticks--;
        if (a->rustle_cd > 0u) a->rustle_cd--;
        if (a->gun_ready_cd > 0u) a->gun_ready_cd--;
        if (a->evade_cd > 0u) a->evade_cd--;
        {
            uint8_t srcd = ts_get_shield_raise_cd(a);
            if (srcd > 0u) ts_set_shield_raise_cd(a, (uint8_t)(srcd - 1u));
            uint8_t mrev = ts_get_muzzle_reveal(a);
            if (mrev > 0u) ts_set_muzzle_reveal(a, (uint8_t)(mrev - 1u));
        }
        {
            uint8_t prev = ts_get_prone_reveal(a);
            if (prev > 0u) ts_set_prone_reveal(a, (uint8_t)(prev - 1u));
            uint8_t pcd = ts_get_prone_conceal_cd(a);
            if (pcd > 0u) ts_set_prone_conceal_cd(a, (uint8_t)(pcd - 1u));
        }
        if (a->scavenge_cd > 0u) a->scavenge_cd--;
        int tagged_pre = 0;
        if (realism_core) {
            uint8_t cur_tag = ts_get_tag_ticks(a);
            if (cur_tag > 0u) {
                tagged_pre = 1;
                tagged_active[i] = 1u;
                ts_set_tag_ticks(a, (uint8_t)(cur_tag - 1u));
            }
        }
        if (a->reload_cd > 0u) {
            a->reload_cd--;
            if ((flags & TS_RULE_SHOTGUN_SHELL_RELOAD) != 0u && a->weapon == TS_WEAPON_SHOTGUN) {
                uint8_t rack = (uint8_t)(a->max_reload % TS_SHOTGUN_SHELL_TICKS);
                if (a->reload_cd >= rack && a->ammo < a->max_ammo) {
                    uint8_t rem_after_rack = (uint8_t)(a->reload_cd - rack);
                    if ((rem_after_rack % TS_SHOTGUN_SHELL_TICKS) == 0u) {
                        if (ammo_cqb) {
                            if (a->primary_reserve > 0u) {
                                a->ammo++;
                                a->primary_reserve--;
                            }
                        } else {
                            a->ammo++;
                        }
                    }
                }
                if (a->reload_cd == 0u) {
                    a->idle_no_fire_ticks = 0u;
                }
            } else if (a->reload_cd == 0u) {
                if (ammo_cqb) {
                    uint8_t *res_p = (a->active_slot == TS_SLOT_PRIMARY) ? &a->primary_reserve
                                   : ((a->active_slot == TS_SLOT_PISTOL) ? &a->pistol_reserve : NULL);
                    if (res_p != NULL && a->ammo < a->max_ammo) {
                        uint8_t need = (uint8_t)(a->max_ammo - a->ammo);
                        uint8_t take = (*res_p < need) ? *res_p : need;
                        a->ammo = (uint8_t)(a->ammo + take);
                        *res_p = (uint8_t)(*res_p - take);
                    }
                } else {
                    a->ammo = a->max_ammo;
                }
                a->idle_no_fire_ticks = 0u;
            }
        }

        TSAction incoming;
        uint8_t raw_md = move_dirs[i];
        uint8_t ego_bit = ((raw_md & TS_MOVE_EGO_FLAG) != 0u) ? TS_MOVE_EGO_FLAG : 0u;
        uint8_t md_in = raw_md & 0x7Fu;
        incoming.move_dir = (md_in > 0u && md_in < TS_NUM_MOVE_DIRS) ? (uint8_t)(md_in | ego_bit) : 0u;
        incoming.aim_idx  = ts_sanitize_aim_idx(aim_deltas[i], flags);
        incoming.act_idx  = ts_sanitize_stance_act(stance_acts[i], flags);
        uint8_t pact_in = (postures != NULL && postures[i] < (uint8_t)TS_NUM_POSTURE_ACTS)
                        ? postures[i]
                        : (uint8_t)TS_POSTURE_ACT_KEEP;
        uint8_t ract_in = (reloads != NULL && reloads[i] < (uint8_t)TS_NUM_RELOAD_ACTS)
                        ? reloads[i]
                        : (uint8_t)TS_RELOAD_ACT_AUTO;
        incoming.aux      = (uint8_t)(pact_in | (uint8_t)(ract_in << TS_RELOAD_ACT_SHIFT));

        TSAction act;
        if (delay == 0u) {
            act = incoming;
        } else {
            uint8_t wr = (uint8_t)((a->delay_head + delay) & 3u);
            a->delay_q[wr] = incoming;
            act = a->delay_q[a->delay_head];
            a->delay_head = (uint8_t)((a->delay_head + 1u) & 3u);
        }
        act.act_idx = ts_sanitize_stance_act(act.act_idx, flags);
        const uint8_t pact = (uint8_t)(act.aux & TS_POSTURE_ACT_MASK);
        if (pact != TS_POSTURE_ACT_KEEP) {
            ts_apply_posture_req(env, a, (uint8_t)(pact - 1u));
        }
        const uint8_t ract = (uint8_t)((act.aux & TS_RELOAD_ACT_MASK) >> TS_RELOAD_ACT_SHIFT);
        exec_reload[i] = (ract < (uint8_t)TS_NUM_RELOAD_ACTS) ? ract : (uint8_t)TS_RELOAD_ACT_AUTO;
        if (exec_reload[i] != TS_RELOAD_ACT_AUTO) {
            no_idle_auto_mask |= (1u << (uint32_t)i);
        }

        uint8_t md = act.move_dir & 0x7Fu;
        if (md >= TS_NUM_MOVE_DIRS) md = 0u;
        int ego_move = ((act.move_dir & TS_MOVE_EGO_FLAG) != 0u) ||
                       (((a->team == 0u) ? (flags & TS_RULE_EGO_MOVE_TEAM0)
                                         : (flags & TS_RULE_EGO_MOVE_TEAM1)) != 0u);

        exec_move[i] = md;
        exec_act[i] = act.act_idx;
        a->last_act = act.act_idx;

        /* Step A (M1): Pre-turn forward alignment for non-circular sprint turn cap */
        float pre_align = 0.0f;
        if (md != 0u) {
            if (ego_move) {
                pre_align = EGO_DIR_COS[md - 1u];
            } else {
                pre_align = MOVE_DX[md] * ts_cosf(a->aim_rad) + MOVE_DY[md] * ts_sinf(a->aim_rad);
            }
        }
        /* Prone (or shifting to/from prone): no sprint, kick-breach or vault, and a slow body turn */
        const int low_lock = ts_posture_locked(a);
        int want_forward_sprint = (act.act_idx == 1u && md != 0u && a->vault_ticks == 0u && !low_lock &&
                                   !tagged_pre && a->stamina > TS_SPRINT_STAMINA_MIN && pre_align >= 0.5f);

        /* Step B (M2/M7/B8): Sprint & heavy-suppression turn cap (±15 deg/t), aim update & bloom */
        float d_aim_rad = ts_decode_aim_delta_rad(act.aim_idx, flags);
        if ((realism && (want_forward_sprint || a->suppression >= TS_SUPPRESS_TURN_THRESH)) ||
            (dyn_move && a->suppression >= TS_SUPPRESS_TURN_THRESH)) {
            d_aim_rad = clampf(d_aim_rad, -TS_SPRINT_TURN_CAP_RAD, TS_SPRINT_TURN_CAP_RAD);
        }
        if (low_lock) {
            d_aim_rad = clampf(d_aim_rad, -TS_PRONE_TURN_CAP_RAD, TS_PRONE_TURN_CAP_RAD);
        }
        /* RFC #188 §3.1: aim slew cap during a maneuver (no 360 degree spins mid-roll). */
        if (dyn_move && a->evade_ticks > 0u) {
            const float cap = (a->evade_kind == TS_EVADE_VAULT || a->evade_kind == TS_EVADE_SHIELD_RUSH)
                ? TS_SPRINT_TURN_CAP_RAD : TS_DYN_PIE_MAX_DAIM;
            d_aim_rad = clampf(d_aim_rad, -cap, cap);
        }
        exec_daim[i] = d_aim_rad;
        a->aim_rad = wrap_angle(a->aim_rad + d_aim_rad);
        if (realism) {
            float tb_decay = (md != 0u) ? TS_TURN_BLOOM_DECAY_MOVE : TS_TURN_BLOOM_DECAY_STILL;
            a->turn_bloom = a->turn_bloom * tb_decay + TS_TURN_BLOOM_COEFF_REALISM * fabsf(d_aim_rad);
        } else {
            a->turn_bloom = a->turn_bloom * 0.82f + 0.25f * fabsf(d_aim_rad);
        }
        a->recoil_bloom *= w->recoil_decay;

        uint8_t turn_slew = 0u;
        if (realism) {
            if (fabsf(d_aim_rad) >= TS_WHIP_TURN_RAD) {
                uint8_t cur_slew = ts_get_turn_slew(a);
                turn_slew = (cur_slew < 15u) ? (uint8_t)(cur_slew + 1u) : 15u;
            }
            ts_set_turn_slew(a, turn_slew);
        }

        /* Step C (M1): Post-turn directional alignment, forward-only sprint & directional walk speed */
        float post_align = 0.0f;
        if (md != 0u) {
            if (ego_move) {
                float ca_p = ts_cosf(a->aim_rad);
                float sa_p = ts_sinf(a->aim_rad);
                float ec = EGO_DIR_COS[md - 1u];
                float es = EGO_DIR_SIN[md - 1u];
                exec_mdx[i] = ca_p * ec - sa_p * es;
                exec_mdy[i] = sa_p * ec + ca_p * es;
                post_align = ec;
            } else {
                exec_mdx[i] = MOVE_DX[md];
                exec_mdy[i] = MOVE_DY[md];
                post_align = MOVE_DX[md] * ts_cosf(a->aim_rad) + MOVE_DY[md] * ts_sinf(a->aim_rad);
            }
        }
        int sprint_align_ok = (!realism || post_align >= 0.5f);
        if (!realism || md == 0u || post_align >= 0.5f) {
            dir_speed_mult[i] = 1.0f;
        } else if (post_align >= -0.2f) {
            dir_speed_mult[i] = TS_STRAFE_SPEED_MULT;
        } else {
            dir_speed_mult[i] = TS_BACKPEDAL_SPEED_MULT;
        }

        /* RFC #188 M2: TS_ACT_EVADE starts a context maneuver; a running Bull-Rush busts doors ahead. */
        int evading_now = 0;
        if (dyn_move) {
            if (act.act_idx == TS_ACT_EVADE) {
                (void)ts_dyn_try_start_evade(env, i, md, exec_mdx[i], exec_mdy[i], post_align,
                                             (a->dyn_flags & TS_DYN_SPRINT_PREV_BIT) != 0u);
            }
            if (a->evade_ticks > 0u && a->evade_kind == TS_EVADE_SHIELD_RUSH) {
                float rs = sqrtf(a->evade_dx * a->evade_dx + a->evade_dy * a->evade_dy);
                if (rs > 1e-6f) (void)ts_dyn_door_bust(env, i, a->evade_dx / rs, a->evade_dy / rs);
            }
            evading_now = (a->evade_ticks > 0u);
        }

        /* Sprint kick-breach against adjacent wooden doors + cardinal auto-vault over LOW_COVER */
        int vaulted_now = 0;
        if (act.act_idx == 1u && md != 0u && a->vault_ticks == 0u && !low_lock && !evading_now &&
            !tagged_pre && a->stamina > TS_SPRINT_STAMINA_MIN && sprint_align_ok) {
            float mdx = exec_mdx[i];
            float mdy = exec_mdy[i];
            int dtx1 = (int)floorf(a->x + mdx * 0.85f);
            int dty1 = (int)floorf(a->y + mdy * 0.85f);
            if (tile_at(env->tiles, dtx1, dty1) == TS_TILE_DOOR) {
                if (damage_door_cell(env, dtx1, dty1, 255u, a->team, i, TS_EVD_NONE) && dyn_move) {
                    ts_dyn_door_splinter(env, i, (float)dtx1 + 0.5f, (float)dty1 + 0.5f);
                }
            } else {
                int dtx2 = (int)floorf(a->x + mdx * 1.15f);
                int dty2 = (int)floorf(a->y + mdy * 1.15f);
                if (tile_at(env->tiles, dtx2, dty2) == TS_TILE_DOOR) {
                    if (damage_door_cell(env, dtx2, dty2, 255u, a->team, i, TS_EVD_NONE) && dyn_move) {
                        ts_dyn_door_splinter(env, i, (float)dtx2 + 0.5f, (float)dty2 + 0.5f);
                    }
                }
            }
            if (a->stamina >= TS_VAULT_STAMINA) {
                uint8_t vault_md = md;
                if (ego_move) {
                    if (fabsf(mdx) >= fabsf(mdy)) {
                        vault_md = (mdx >= 0.0f) ? 1u : 5u;
                    } else {
                        vault_md = (mdy >= 0.0f) ? 7u : 3u;
                    }
                }
                vaulted_now = try_start_cardinal_vault(env, i, vault_md);
            }
        }

        /* M3 + M2.4 + B2: Unified stamina threshold (> 0.05f), winded lockout, tagging & whip-turn */
        is_sprinting[i] = (!vaulted_now && !evading_now && a->vault_ticks == 0u && !low_lock && !tagged_pre && act.act_idx == 1u &&
                           md != 0u && a->stamina > TS_SPRINT_STAMINA_MIN && sprint_align_ok)
                          ? 1u : 0u;
        if (is_sprinting[i]) {
            a->stamina = fmaxf(0.0f, a->stamina - 0.025f);
            if (a->stamina <= TS_SPRINT_STAMINA_MIN) {
                a->stamina = 0.0f;
                ts_set_sprint_exhausted(a, dyn_move ? TS_DYN_EXHAUST_TICKS : TS_SPRINT_EXHAUST_TICKS);
            }
            if (!(flags & TS_RULE_SILENT_STEPS) && (((env->tick + (uint16_t)i) & 7u) == 0u)) {
                emit_sound(env, a->x, a->y, 12.0f * env->spec.sound_range_mult, 12u, a->team, 0u, (uint8_t)i);
            }
        } else if (a->vault_ticks == 0u && !evading_now) {
            uint8_t exh = ts_get_sprint_exhausted(a);
            if (exh > 0u) {
                ts_set_sprint_exhausted(a, (uint8_t)(exh - 1u));
                a->stamina = 0.0f;
            } else if (realism && turn_slew >= 2u) {
                a->stamina = fmaxf(0.0f, a->stamina - TS_WHIP_TURN_STAMINA);
            } else {
                a->stamina = fminf(1.0f, a->stamina + (dyn_move ? TS_DYN_STAMINA_REGEN : 0.015f));
            }
        }

        /* RFC #188 sprint-to-fire: leaving full sprint locks the weapon for 2/3/4 ticks (by weapon). */
        if (dyn_move) {
            if ((a->dyn_flags & TS_DYN_SPRINT_PREV_BIT) != 0u && !is_sprinting[i]) {
                uint8_t so_cd = ts_dyn_sprint_out_ticks(a->weapon);
                if (a->gun_ready_cd < so_cd) a->gun_ready_cd = so_cd;
            }
            a->dyn_flags = (uint8_t)((a->dyn_flags & (uint8_t)~TS_DYN_SPRINT_PREV_BIT) |
                                     (is_sprinting[i] ? TS_DYN_SPRINT_PREV_BIT : 0u));
        }

        /* Auto-crouch / brace in cover (M8: relaxed < 1.5 m/s in-cover crouch excluding shield-capable Breachers) */
        int shield_capable_breacher = (a->role == TS_ROLE_BREACHER &&
                                       a->weapon == TS_WEAPON_SHOTGUN &&
                                       a->shield_hp > 0.0f);
        int relaxed_cover_crouch = (realism && a->in_cover && !is_sprinting[i] &&
                                    !shield_capable_breacher &&
                                    (a->vx * a->vx + a->vy * a->vy < TS_LEAN_BRACE_SPEED * TS_LEAN_BRACE_SPEED));
        /* RFC #188 M2: SPRINT or 4 ticks of sustained movement release a post-evade crouch / prone, back to
         * the posture requested before the evade (STAND unless one was chosen, so a held crouch never blips). */
        if (dyn_move && !evading_now && (a->dyn_flags & TS_DYN_TEMP_POSTURE_BIT) != 0u) {
            int release = (act.act_idx == 1u);
            if (!release && md != 0u) {
                if (a->temp_posture_ticks < 255u) a->temp_posture_ticks++;
                release = (a->temp_posture_ticks >= TS_DYN_POSTURE_RELEASE_TICKS);
            } else if (md == 0u) {
                a->temp_posture_ticks = 0u;
            }
            if (release) {
                a->manual_crouch = (uint8_t)((a->manual_crouch & (uint8_t)~0x03u) | ts_dyn_pre_posture(a));
                ts_dyn_clear_temp_posture(a);
            }
        }
        ts_update_posture(a,
                          (md == 0u && a->in_cover) || relaxed_cover_crouch ||
                          (ts_posture_request(a) != TS_POSTURE_STAND && !is_sprinting[i]),
                          1);
        dir_speed_mult[i] *= ts_posture_speed_mult_rule(a, dyn_move);

        /* Issue #1447: AI manual reload (parity with ts_request_manual_reload).
         * Hoisted into Section 2a BEFORE shield_up & Pass 1 firing so both teams drop shield
         * and suppress fire/melee/switch/channeling symmetrically prior to any shot resolution.
         * (Bull-Rush / evade_ticks > 0 already fails ts_can_manual_reload via ts_dyn_gun_locked.) */
        if (exec_reload[i] == TS_RELOAD_ACT_RELOAD && ts_can_manual_reload(env, a)) {
            const TSWeaponSpec *rw = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
            ts_begin_reload(env, a, rw);
            if (a->reload_cd > 0u) {
                a->idle_no_fire_ticks = 0u;
                env->stats.reloads_started++;
                uint8_t exposed = ts_reload_is_exposed(env, a, n_agents);
                emit_event(env, TS_EV_RELOAD_START, i, -1, exposed ? TS_EVF_EXPOSED : 0u);
                emit_sound(env, a->x, a->y, 8.0f * env->spec.sound_range_mult, 10u, a->team, TS_SOUND_RELOAD_CLICK, (uint8_t)i);
                if (act.act_idx == 2u || act.act_idx == TS_ACT_MELEE || act.act_idx == TS_ACT_SWITCH_SIDEARM) {
                    act.act_idx = 0u;
                    exec_act[i] = 0u;
                    a->last_act = 0u;
                }
            }
        }

        /* M5 + M4: Breacher shield raise hysteresis (under TS_RULE_TACTICAL_REALISM).
         * Hoisted into Section 2a so both teams drop shield symmetrically BEFORE 2b firing. */
        const int rushing_now = (dyn_move && a->evade_ticks > 0u && a->evade_kind == TS_EVADE_SHIELD_RUSH);
        int throwing_flash = (!rushing_now && !(dyn_move && ts_dyn_gun_locked(a)) &&
                              a->role == TS_ROLE_BREACHER &&
                              ((act.act_idx == 3u && a->smoke_charges > 0u) ||
                               (act.act_idx == TS_ACT_HE && a->he_charges > 0u)) &&
                              a->smoke_cd == 0u);
        int keying_ping = (!rushing_now && act.act_idx == 4u && a->ping_cd == 0u);
        if (realism && a->role == TS_ROLE_BREACHER) {
            if (throwing_flash && ts_get_shield_raise_cd(a) < TS_SHIELD_THROW_CD) {
                ts_set_shield_raise_cd(a, TS_SHIELD_THROW_CD);
            }
            if ((is_sprinting[i] || vaulted_now || a->vault_ticks > 0u || a->crouched) &&
                ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
                ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
            }
            if (keying_ping && ts_get_shield_raise_cd(a) < TS_SHIELD_PING_CD) {
                ts_set_shield_raise_cd(a, TS_SHIELD_PING_CD);
            }
        }

        /* Breacher frontal ballistic shield state BEFORE movement & combat (strictly anti-exploit) */
        int channeling_site = 0;
        if (a->role == TS_ROLE_BREACHER) {
            /* No posture term here (unlike can_chan below): shield_up already needs !crouched */
            int hands_off_ok = (!realism ||
                                (!is_sprinting[i] &&
                                 act.act_idx != 2u && act.act_idx != TS_ACT_MELEE && act.act_idx != TS_ACT_SWITCH_SIDEARM &&
                                 a->vault_ticks == 0u &&
                                 a->reload_cd == 0u &&
                                 (a->vx * a->vx + a->vy * a->vy <= TS_CHANNEL_MAX_SPEED * TS_CHANNEL_MAX_SPEED)));
            if (hands_off_ok) {
                float dxa = a->x - env->site_a_x, dya = a->y - env->site_a_y;
                int in_a = (dxa * dxa + dya * dya <= pre_ra2);
                float dxb = a->x - env->site_b_x, dyb = a->y - env->site_b_y;
                int in_b = (dxb * dxb + dyb * dyb <= pre_rb2);
                if (env->armed_site == 0u) {
                    if (a->team == 0u) {
                        channeling_site = (in_a && pre_red_in_a == 0) || (in_b && pre_red_in_b == 0);
                    } else if (flags & TS_RULE_SYMMETRIC_SITES) {
                        channeling_site = (in_a && pre_blue_in_a == 0) || (in_b && pre_blue_in_b == 0);
                    }
                } else if (a->team == 1u) {
                    channeling_site = (env->armed_site == 1u) ? (in_a && pre_blue_in_a == 0)
                                                              : (in_b && pre_blue_in_b == 0);
                }
            }
        }
        a->shield_up = (a->alive &&
                        a->role == TS_ROLE_BREACHER &&
                        a->weapon == TS_WEAPON_SHOTGUN &&
                        a->shield_hp > 0.0f &&
                        (rushing_now || (act.act_idx != 2u &&
                                         act.act_idx != TS_ACT_MELEE &&
                                         act.act_idx != TS_ACT_SWITCH_SIDEARM)) &&
                        (realism ? (!is_sprinting[i] && ts_get_shield_raise_cd(a) == 0u)
                                 : (rushing_now || act.act_idx != 1u)) &&
                        a->reload_cd == 0u &&
                        a->draw_cd == 0u &&
                        !a->crouched &&
                        a->vault_ticks == 0u &&
                        ((flags & TS_RULE_LEGACY_FLASH) ? (a->blind_ticks == 0u) : (a->blind_ticks < TS_FLASH_SHIELD_DROP_TICKS && ts_get_shield_raise_cd(a) == 0u)) &&
                        a->shield_fire_cd == 0u &&
                        !(dyn_move && ts_dyn_gun_locked(a) && a->evade_kind != TS_EVADE_SHIELD_RUSH) &&
                        !channeling_site)
                       ? 1u : 0u;
        /* Abort Bull-Rush cleanly if flashbang, channeling, crouch, swap, reload, or shield break dropped the shield. */
        if (rushing_now && !a->shield_up) {
            ts_dyn_end_evade(a);
        }

        if (dyn_move) {
            ts_dyn_update_steady_focus(env, a, d_aim_rad);
        }
        a->spread_rad = compute_spread_rad(env, a);
    }

    /* 2b. Discrete actions — Pass 1: 2=fire (firearms), 3=util, 4=ping, 6=switch_sidearm */
    TSHitPunchBuf punch_buf;
    for (int i = 0; i < TS_MAX_AGENTS; ++i) {
        punch_buf.punch_rad[i] = 0.0f;
        punch_buf.sup_add[i] = 0.0f;
        punch_buf.best_sup_add[i] = 0.0f;
        punch_buf.focus_cut[i] = 0u;
        punch_buf.sup_owner[i] = TS_EV_NONE_AGENT;
    }
    punch_buf.shield_break_mask = 0u;
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive) continue;

        const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
        uint8_t act_idx = exec_act[i];
        /* RFC #188 hard weapon-ready lock: no firing, utility throw or sidearm switch while gun_ready_cd > 0. */
        if (dyn_move && ts_dyn_gun_locked(a) &&
            (act_idx == 2u || act_idx == 3u || act_idx == TS_ACT_SWITCH_SIDEARM || act_idx == TS_ACT_HE)) {
            act_idx = 0u;
        }

        const int sg_shell_rule = ((flags & TS_RULE_SHOTGUN_SHELL_RELOAD) != 0u &&
                                   a->weapon == TS_WEAPON_SHOTGUN);
        const uint8_t sg_rack = (sg_shell_rule && a->reload_cd > 0u)
            ? (uint8_t)(a->max_reload % TS_SHOTGUN_SHELL_TICKS)
            : 0u;
        const int sg_interrupt_fire = (sg_shell_rule && a->reload_cd > 0u && sg_rack == 0u);
        if (act_idx == 2u && a->weapon != TS_WEAPON_KNIFE &&
            !(ammo_cqb && a->draw_cd > 0u) &&
            a->vault_ticks == 0u && a->fire_cd == 0u &&
            (a->reload_cd == 0u || sg_interrupt_fire) && a->ammo > 0u) {
            if (sg_interrupt_fire) {
                a->reload_cd = 0u;
            }
            fired_mask |= (1u << (uint32_t)i);
            a->fire_cd = w->fire_cd;
            a->shield_fire_cd = TS_SHIELD_FIRE_CD;
            a->shield_up = 0u;
            a->ammo--;
            a->idle_no_fire_ticks = 0u;
            a->calm_ticks = 0u;
            const uint8_t shot_focus_q8 = a->steady_focus_q8;
            a->steady_focus_q8 = (dyn_move && a->weapon == TS_WEAPON_DMR)
                ? (uint8_t)(shot_focus_q8 >> TS_DYN_SCOPE_KEEP_SHIFT) : 0u;
            ts_set_prone_conceal_cd(a, TS_PRONE_CONCEAL_CD_TICKS);
            if (a->crouched >= TS_POSTURE_PRONE) {
                ts_set_prone_reveal(a, TS_PRONE_REVEAL_TICKS);
            }
            if (realism) {
                float flx, fly;
                int f_lean = 0;
                compute_lean_pose_agent(env, env->tiles, a, &flx, &fly, &f_lean);
                if (point_inside_smoke(env, a->x, a->y) || point_inside_smoke(env, flx, fly)) {
                    /* B4: Firing inside/out of smoke (or leaning into smoke edge) reveals muzzle flash for 4 ticks */
                    ts_set_muzzle_reveal(a, TS_MUZZLE_REVEAL_TICKS);
                }
            }
            env->stats.shots_fired++;
            float gun_snd_r = WEAPON_SOUND_RADIUS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
            emit_sound(env, a->x, a->y, gun_snd_r * env->spec.sound_range_mult, 16u, a->team, 1u, (uint8_t)i);
            fire_hitscan_weapon(env, i, env_rew, &punch_buf, shot_focus_q8);
            a->recoil_bloom += w->recoil_step_rad;
            if (ammo_cqb && a->alive && a->ammo == 0u) {
                if (a->active_slot == TS_SLOT_PRIMARY && a->primary_reserve == 0u) {
                    if (a->stowed_mag > 0u || a->pistol_reserve > 0u) {
                        ts_equip_slot(env, i, TS_SLOT_PISTOL, WEAPON_DRAW_TICKS[TS_WEAPON_PISTOL], 1);
                    } else {
                        ts_equip_slot(env, i, TS_SLOT_KNIFE, WEAPON_DRAW_TICKS[TS_WEAPON_KNIFE], 1);
                    }
                } else if (a->active_slot == TS_SLOT_PISTOL && a->pistol_reserve == 0u) {
                    if (a->stowed_mag > 0u || a->primary_reserve > 0u) {
                        uint8_t pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
                        ts_equip_slot(env, i, TS_SLOT_PRIMARY, WEAPON_DRAW_TICKS[pw], 1);
                    } else {
                        ts_equip_slot(env, i, TS_SLOT_KNIFE, WEAPON_DRAW_TICKS[TS_WEAPON_KNIFE], 1);
                    }
                }
            }
        } else if (act_idx == 2u && sg_shell_rule && !(ammo_cqb && a->draw_cd > 0u) &&
                   a->vault_ticks == 0u && sg_rack > 0u && a->reload_cd > sg_rack && a->ammo > 0u) {
            /* Interrupt empty-start shotgun reload once >=1 shell is loaded: stop inserting
             * more shells and immediately enter the 8-tick pump rack to chamber a round. */
            a->reload_cd = sg_rack;
        } else if (act_idx == 3u && a->smoke_charges > 0u && a->smoke_cd == 0u) {
            a->smoke_charges--;
            a->smoke_cd = realism ? TS_SMOKE_CD_REALISM : 10u;
            const uint8_t uk = ts_agent_util_kind(a->role, flags);
            if (realism && a->fire_cd < TS_UTIL_HOLSTER_CD) {
                a->fire_cd = TS_UTIL_HOLSTER_CD;
            }
            float ca = ts_cosf(a->aim_rad);
            float sa = ts_sinf(a->aim_rad);
            if (uk == TS_CANISTER_FLASH) {
                /* Breacher signature utility: bouncing flashbang (18 m/s, 1 wall bounce, 12-tick fuse) */
                uint8_t ht = TS_TILE_EMPTY;
                float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 0.55f, &ht, NULL, NULL);
                float sp_d = (ht != TS_TILE_EMPTY) ? fmaxf(0.0f, d - 0.1f) : 0.40f;
                float fx = clampf(a->x + ca * sp_d, 1.1f, map_dim_f - 1.1f);
                float fy = clampf(a->y + sa * sp_d, 1.1f, map_dim_f - 1.1f);
                spawn_flash(env, fx, fy, ca * TS_FLASH_SPEED, sa * TS_FLASH_SPEED, a->team, (uint8_t)i);
                emit_event(env, TS_EV_FLASH_THROWN, i, -1, 0u);
            } else if (uk == TS_CANISTER_HE) {
                /* Legacy Scout HE frag grenade (TS_RULE_LEGACY_LOADOUT && TS_RULE_HE_GRENADES) */
                ts_throw_he(env, i, a, map_dim_f, realism);
            } else if (realism) {
                /* B3: Physics-thrown 1-bounce smoke canister (12 m/s, 14t fuse; crouched = 6.4 m/s ~4.5 m drop) */
                uint8_t ht = TS_TILE_EMPTY;
                float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 0.55f, &ht, NULL, NULL);
                float sp_d = (ht != TS_TILE_EMPTY) ? fmaxf(0.0f, d - 0.1f) : 0.40f;
                float fx = clampf(a->x + ca * sp_d, 1.1f, map_dim_f - 1.1f);
                float fy = clampf(a->y + sa * sp_d, 1.1f, map_dim_f - 1.1f);
                float throw_spd = a->crouched ? TS_SMOKE_CANISTER_CROUCH_SPEED : TS_SMOKE_CANISTER_SPEED;
                spawn_canister(
                    env, fx, fy, ca * throw_spd, sa * throw_spd,
                    a->team, (uint8_t)i, TS_CANISTER_SMOKE, TS_SMOKE_CANISTER_FUSE_TICKS
                );
                env->stats.smokes_thrown++;
                emit_event(env, TS_EV_SMOKE_THROWN, i, -1, 0u);
            } else {
                uint8_t ht = TS_TILE_EMPTY;
                float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 4.0f, &ht, NULL, NULL);
                float place_d = (ht != TS_TILE_EMPTY) ? fmaxf(0.0f, d - 0.5f) : 4.0f;
                float sx = clampf(a->x + ca * place_d, 1.5f, map_dim_f - 1.5f);
                float sy = clampf(a->y + sa * place_d, 1.5f, map_dim_f - 1.5f);
                uint16_t sm_ttl = (uint16_t)(env->spec.smoke_duration_s * TS_POLICY_HZ);
                spawn_smoke(env, sx, sy, env->spec.smoke_radius, sm_ttl, a->team);
                emit_sound(env, sx, sy, 16.0f * env->spec.sound_range_mult, 14u, a->team, 2u, (uint8_t)i);
                env->stats.smokes_thrown++;
                emit_event(env, TS_EV_SMOKE_THROWN, i, -1, 0u);
            }
        } else if (act_idx == TS_ACT_HE &&
                   (flags & TS_RULE_HE_GRENADES) != 0u &&
                   (flags & TS_RULE_LEGACY_LOADOUT) == 0u &&
                   a->he_charges > 0u && a->smoke_cd == 0u) {
            a->he_charges--;
            ts_throw_he(env, i, a, map_dim_f, realism);
        } else if (act_idx == 4u && a->ping_cd == 0u) {
            a->ping_cd = realism ? TS_PING_CD_REALISM : 20u;
            if (realism) {
                if (a->fire_cd < TS_PING_FIRE_CD) a->fire_cd = TS_PING_FIRE_CD;
                emit_sound(env, a->x, a->y, TS_PING_SOUND_RADIUS * env->spec.sound_range_mult,
                           TS_PING_SOUND_TTL, a->team, TS_SOUND_RADIO_CALLOUT, (uint8_t)i);
            }
            float ca = ts_cosf(a->aim_rad);
            float sa = ts_sinf(a->aim_rad);
            uint8_t ht = TS_TILE_EMPTY;
            float max_p = 22.0f;
            float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, max_p, &ht, NULL, NULL);
            float p_fov = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
            float p_chf = ts_cosf(clampf(p_fov, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
            /* K1 (honest pings): stop on an enemy body only when the pinger can see it
             * (FOV, effective vision range / blind radius / smoke fog, smoke LOS, and vertical LOW_COVER LOS). */
            for (int j = 0; j < n_agents; ++j) {
                const TSAgent *e = &env->agents[j];
                if (!e->alive || e->team == a->team) continue;
                float te = ray_circle_intersect(a->x, a->y, ca, sa, e->x, e->y, TS_AGENT_RADIUS, d, 0);
                if (te >= 0.0f && te < d && can_see_agent_fast(env, i, j, ca, sa, p_chf, NULL, NULL)) {
                    d = te;
                }
            }
            float px = clampf(a->x + ca * d, 1.5f, map_dim_f - 1.5f);
            float py = clampf(a->y + sa * d, 1.5f, map_dim_f - 1.5f);
            spawn_ping(env, px, py, 80u, a->team);
            env->stats.pings_sent++;
            if (realism) {
                /* M4.4: LOS-gated semantic ping assist (+0.02 REW_UTILITY when pinging an enemy
                 * the pinger knows about and no teammate currently sees in LOS) */
                int enemy_base = (a->team == 0u) ? ts : 0;
                const float assist_r2 = TS_PING_ASSIST_RADIUS * TS_PING_ASSIST_RADIUS;
                for (int k = 0; k < ts; ++k) {
                    int ej = enemy_base + k;
                    const TSAgent *en = &env->agents[ej];
                    if (!en->alive) continue;
                    float pdx = en->x - px;
                    float pdy = en->y - py;
                    if (pdx * pdx + pdy * pdy > assist_r2) continue;
                    int pinger_knows = (a->mem_enemy_age[k] < 20u &&
                                        (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) == 0u)) ||
                                       can_see_agent_fast(env, i, ej, ca, sa, p_chf, NULL, NULL);
                    if (!pinger_knows) continue;
                    int ally_sees = 0;
                    for (int t = 0; t < n_agents; ++t) {
                        if (t == i) continue;
                        const TSAgent *al = &env->agents[t];
                        if (!al->alive || al->team != a->team) continue;
                        float al_ca = ts_cosf(al->aim_rad), al_sa = ts_sinf(al->aim_rad);
                        float al_fov = env->spec.fov_deg + ROLE_FOV_BONUS[al->role < 3 ? al->role : 0];
                        float al_chf = ts_cosf(clampf(al_fov, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
                        if (can_see_agent_fast(env, t, ej, al_ca, al_sa, al_chf, NULL, NULL)) {
                            ally_sees = 1;
                            break;
                        }
                    }
                    if (!ally_sees) {
                        env_rew[i * TS_NUM_REW_COMPS + TS_REW_UTILITY] += 0.02f;
                        break;
                    }
                }
            }
        } else if (act_idx == TS_ACT_SWITCH_SIDEARM && ammo_cqb &&
                   a->vault_ticks == 0u && a->draw_cd == 0u) {
            if (a->active_slot == TS_SLOT_PRIMARY) {
                if (a->stowed_mag > 0u || a->pistol_reserve > 0u) {
                    ts_equip_slot(env, i, TS_SLOT_PISTOL, WEAPON_DRAW_TICKS[TS_WEAPON_PISTOL], 1);
                }
            } else if (a->active_slot == TS_SLOT_PISTOL) {
                if (a->stowed_mag > 0u || a->primary_reserve > 0u) {
                    uint8_t pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
                    ts_equip_slot(env, i, TS_SLOT_PRIMARY, WEAPON_DRAW_TICKS[pw], 1);
                }
            } else if (a->active_slot == TS_SLOT_KNIFE) {
                if (a->primary_reserve > 0u) {
                    uint8_t pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
                    ts_equip_slot(env, i, TS_SLOT_PRIMARY, WEAPON_DRAW_TICKS[pw], 1);
                } else if (a->pistol_reserve > 0u) {
                    ts_equip_slot(env, i, TS_SLOT_PISTOL, WEAPON_DRAW_TICKS[TS_WEAPON_PISTOL], 1);
                }
            }
        }
    }

    /* Flush deferred hit-induced aim punch, focus disruption & concussion suppression symmetrically */
    for (int j = 0; j < n_agents; ++j) {
        TSAgent *a = &env->agents[j];
        if (!a->alive) continue;
        if (punch_buf.punch_rad[j] > 0.0f && a->recoil_bloom < TS_RECOIL_BLOOM_MAX_RAD) {
            a->recoil_bloom = fminf(TS_RECOIL_BLOOM_MAX_RAD, a->recoil_bloom + punch_buf.punch_rad[j]);
        }
        if (punch_buf.focus_cut[j] == 1u) {
            a->steady_focus_q8 = (uint8_t)(a->steady_focus_q8 / 2u);
        } else if (punch_buf.focus_cut[j] >= 2u) {
            a->steady_focus_q8 = 0u;
            a->idle_no_fire_ticks = 0u;
        }
        if (punch_buf.sup_add[j] > 0.0f) {
            a->suppression = fminf(1.0f, a->suppression + punch_buf.sup_add[j]);
            a->suppress_calm_ticks = 0u;
            if (punch_buf.sup_owner[j] != TS_EV_NONE_AGENT) {
                a->last_suppressor = punch_buf.sup_owner[j];
                a->last_suppress_tick = env->tick;
            }
        }
        if ((punch_buf.shield_break_mask & (1u << (uint32_t)j)) && realism &&
            ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
            ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
        }
    }

    /* 2b. Discrete actions — Pass 2: Two-Phase Symmetric Melee Pass (Quick-Knife & Knife FIRE) */
    if (ammo_cqb) {
        meleed_mask = ts_step_melee_pass(env, exec_act, env_rew);
    }
    uint32_t focus_cut_hi_mask = 0u;
    for (int i = 0; i < n_agents; ++i) {
        if (punch_buf.focus_cut[i] >= 2u) focus_cut_hi_mask |= (1u << (uint32_t)i);
    }
    *out_fired_mask = fired_mask;
    *out_meleed_mask = meleed_mask;
    *out_focus_cut_hi_mask = focus_cut_hi_mask;
    *out_no_idle_auto_reload_mask = no_idle_auto_mask;
}

/* step_env Phase 3 (3, 3b): 60 Hz 3-substep movement, grenade flight, dyn maneuvers & medic heal. */
TS_HD static inline void ts_step_movement_and_heal(
    TSEnv *env,
    float *env_rew,
    int n_agents,
    uint32_t flags,
    int map_dim,
    const uint8_t *exec_move,
    const uint8_t *exec_act,
    const uint8_t *is_sprinting,
    const uint8_t *tagged_active,
    const float *dir_speed_mult,
    const float *exec_mdx,
    const float *exec_mdy,
    uint32_t fired_mask,
    uint32_t meleed_mask,
    uint32_t focus_cut_hi_mask,
    uint32_t no_idle_auto_reload_mask
) {
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    const int ammo_cqb = (flags & TS_RULE_AMMO_CQB) != 0u;
    const int dyn_move = (flags & TS_RULE_DYNAMIC_MOVEMENT) != 0u;
    /* 3. Movement & flashbang flight physics at 60 Hz (3 substeps per 20 Hz tick) */
    const float blend = clampf(18.0f * fmaxf(0.1f, env->spec.friction) * TS_DT_SUB, 0.02f, 1.0f);
    const int smooth_nav = ((flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
    const int smoke_cqb_los = ((flags & TS_RULE_SMOKE_CQB_LOS) != 0u) ? 1 : 0;
    uint32_t cqb_contact_bits = 0u;
    float pre_x[TS_MAX_AGENTS];
    float pre_y[TS_MAX_AGENTS];
    float want_step[TS_MAX_AGENTS];
    float evade_x0[TS_MAX_AGENTS];
    float evade_y0[TS_MAX_AGENTS];
    for (int i = 0; i < n_agents; ++i) {
        evade_x0[i] = env->agents[i].x;
        evade_y0[i] = env->agents[i].y;
    }

    for (int sub = 0; sub < TS_SUBSTEPS; ++sub) {
        /* Integrate agent velocities & positions (or smooth vault interpolation) */
        for (int i = 0; i < n_agents; ++i) {
            TSAgent *a = &env->agents[i];
            if (!a->alive) continue;
            if (smooth_nav) {
                pre_x[i] = a->x;
                pre_y[i] = a->y;
                want_step[i] = 0.0f;
            }

            if (dyn_move && a->evade_ticks > 0u && a->evade_kind != TS_EVADE_VAULT) {
                /* RFC #188 M2 maneuver: fixed velocity, still body-separated and tile-collided every substep */
                a->vx = a->evade_dx;
                a->vy = a->evade_dy;
                a->x += a->vx * TS_DT_SUB;
                a->y += a->vy * TS_DT_SUB;
            } else if (a->vault_ticks > 0u) {
                const float inv_vault_substeps = 1.0f / (float)(ts_vault_total_ticks(a) * TS_SUBSTEPS);
                float step_x = (a->vault_end_x - a->vault_start_x) * inv_vault_substeps;
                float step_y = (a->vault_end_y - a->vault_start_y) * inv_vault_substeps;
                a->vx = step_x * (float)TS_PHYSICS_HZ;
                a->vy = step_y * (float)TS_PHYSICS_HZ;
                a->x += step_x;
                a->y += step_y;
            } else {
                int tagged_now = (tagged_active[i] != 0u);
                float base_spd = is_sprinting[i]
                    ? TS_SPRINT_SPEED
                    : (TS_WALK_SPEED * dir_speed_mult[i]);
                float spd = base_spd * ROLE_SPEED_MULT[a->role < 3 ? a->role : 0] * env->spec.speed_mult *
                            (1.0f - 0.15f * a->suppression) * (a->shield_up ? TS_SHIELD_SPEED_MULT : 1.0f) *
                            (tagged_now ? (dyn_move ? TS_DYN_TAG_SPEED_MULT : TS_TAG_SPEED_MULT) : 1.0f);
                if (ammo_cqb && a->weapon < TS_NUM_WEAPONS) {
                    spd *= WEAPON_SPEED_MULT[a->weapon];
                }
                float tvx = exec_mdx[i] * spd;
                float tvy = exec_mdy[i] * spd;

                a->vx += (tvx - a->vx) * blend;
                a->vy += (tvy - a->vy) * blend;
                a->x += a->vx * TS_DT_SUB;
                a->y += a->vy * TS_DT_SUB;
                if (smooth_nav) {
                    want_step[i] = spd * TS_DT_SUB;
                }
            }
        }

        /* Soft circle-vs-circle body separation (skip mid-vault agents) */
        const float min_sep = 2.0f * TS_AGENT_RADIUS;
        const float min_sep2 = min_sep * min_sep;
        for (int i = 0; i < n_agents; ++i) {
            TSAgent *ai = &env->agents[i];
            if (!ai->alive || ai->vault_ticks > 0u) continue;
            for (int j = i + 1; j < n_agents; ++j) {
                TSAgent *aj = &env->agents[j];
                if (!aj->alive || aj->vault_ticks > 0u) continue;
                float dx = aj->x - ai->x;
                float dy = aj->y - ai->y;
                float d2 = dx * dx + dy * dy;
                if (d2 < min_sep2) {
                    if (smoke_cqb_los && ai->team != aj->team &&
                        segment_clear_of_move_tiles(env->tiles, ai->x, ai->y, aj->x, aj->y)) {
                        cqb_contact_bits |= (1u << (unsigned)i) | (1u << (unsigned)j);
                    }
                    float d, nx, ny;
                    if (d2 > 1e-8f) {
                        d = sqrtf(d2);
                        nx = dx / d;
                        ny = dy / d;
                    } else {
                        d = 0.0f;
                        nx = 1.0f;
                        ny = 0.0f;
                    }
                    float push = 0.35f * (min_sep - d);
                    ai->x -= nx * push;
                    ai->y -= ny * push;
                    aj->x += nx * push;
                    aj->y += ny * push;
                    /* Smooth-nav doorway ally soft-yield: swap-invariant right-hand pass nudge */
                    if (smooth_nav && ai->team == aj->team && (exec_move[i] != 0u || exec_move[j] != 0u)) {
                        float lat_push = 0.22f * (min_sep - d);
                        float lx = -ny;
                        float ly = nx;
                        ai->x += lx * lat_push;
                        ai->y += ly * lat_push;
                        aj->x -= lx * lat_push;
                        aj->y -= ly * lat_push;
                    }
                }
            }
        }

        /* Tile AABB collision resolution (skipped mid-vault so agents clear LOW_COVER smoothly) */
        for (int i = 0; i < n_agents; ++i) {
            TSAgent *a = &env->agents[i];
            if (!a->alive || a->vault_ticks > 0u) continue;
            float col_pre_x = a->x;
            float col_pre_y = a->y;
            resolve_tile_collision_dim(env->tiles, map_dim, &a->x, &a->y, &a->vx, &a->vy);
            if (smooth_nav && exec_move[i] != 0u && want_step[i] > 1e-4f) {
                float pbx = a->x - col_pre_x;
                float pby = a->y - col_pre_y;
                float push_against = -(pbx * exec_mdx[i] + pby * exec_mdy[i]);
                if (push_against > 1e-4f) {
                    float step_fwd = (col_pre_x - pre_x[i]) * exec_mdx[i] + (col_pre_y - pre_y[i]) * exec_mdy[i];
                    float res_fwd = (a->x - pre_x[i]) * exec_mdx[i] + (a->y - pre_y[i]) * exec_mdy[i];
                    if (res_fwd < 0.50f * fmaxf(step_fwd, want_step[i] * 0.25f)) {
                        apply_smooth_nav_corner_slide_dim(
                            env->tiles, map_dim, pre_x[i], pre_y[i], exec_mdx[i], exec_mdy[i],
                            want_step[i], i, &a->x, &a->y, &a->vx, &a->vy
                        );
                    }
                }
            }
        }

        /* Advance bouncing flashbang, B3 smoke, and HE grenade projectiles */
        for (int f = 0; f < TS_MAX_FLASHES; ++f) {
            TSFlash *fl = &env->flashes[f];
            if (!fl->active || fl->popped) continue;
            if (fl->vx == 0.0f && fl->vy == 0.0f) continue;

            const int is_he = (fl->_pad == TS_CANISTER_HE);
            const float prev_vx = fl->vx;
            const float prev_vy = fl->vy;
            if (is_he) {
                fl->vx *= TS_HE_SUBSTEP_DRAG;
                fl->vy *= TS_HE_SUBSTEP_DRAG;
                if (fl->vx * fl->vx + fl->vy * fl->vy < TS_HE_STOP_SPEED2) {
                    fl->vx = 0.0f;
                    fl->vy = 0.0f;
                    eject_from_low_cover(env->tiles, &fl->x, &fl->y, prev_vx, prev_vy);
                    continue;
                }
            }

            float nx_pos = fl->x + fl->vx * TS_DT_SUB;
            float ny_pos = fl->y + fl->vy * TS_DT_SUB;
            if (!tile_blocks_vision(tile_at(env->tiles, (int)floorf(nx_pos), (int)floorf(ny_pos)))) {
                fl->x = nx_pos;
                fl->y = ny_pos;
            } else if (fl->bounces > 0u) {
                int hit_x = tile_blocks_vision(tile_at(env->tiles, (int)floorf(nx_pos), (int)floorf(fl->y)));
                int hit_y = tile_blocks_vision(tile_at(env->tiles, (int)floorf(fl->x), (int)floorf(ny_pos)));
                if (hit_x) {
                    fl->vx = -fl->vx;
                } else {
                    fl->x = nx_pos;
                }
                if (hit_y) {
                    fl->vy = -fl->vy;
                } else {
                    fl->y = ny_pos;
                }
                if (!hit_x && !hit_y) {
                    fl->vx = -fl->vx;
                    fl->vy = -fl->vy;
                }
                float rest = is_he ? TS_HE_RESTITUTION : 0.75f;
                fl->vx *= rest;
                fl->vy *= rest;
                fl->bounces--;
                if (is_he && (fl->vx * fl->vx + fl->vy * fl->vy < TS_HE_STOP_SPEED2)) {
                    fl->vx = 0.0f;
                    fl->vy = 0.0f;
                    eject_from_low_cover(env->tiles, &fl->x, &fl->y, prev_vx, prev_vy);
                }
            } else {
                fl->vx = 0.0f;
                fl->vy = 0.0f;
                if (is_he) {
                    eject_from_low_cover(env->tiles, &fl->x, &fl->y, prev_vx, prev_vy);
                }
            }
        }
    }

    if (cqb_contact_bits != 0u && env->spec.sound_range_mult > 0.0f) {
        const float rustle_r = fmaxf(TS_CQB_RUSTLE_RADIUS, TS_CQB_RUSTLE_RADIUS * env->spec.sound_range_mult);
        for (int i = 0; i < n_agents; ++i) {
            if ((cqb_contact_bits & (1u << (unsigned)i)) == 0u) continue;
            const TSAgent *a = &env->agents[i];
            if (!a->alive) continue;
            if (ts_agent_has_active_rustle(env, (uint8_t)i)) continue;
            emit_sound(env, a->x, a->y, rustle_r, TS_CQB_RUSTLE_TTL,
                       a->team, TS_SOUND_CQB_RUSTLE, (uint8_t)i);
        }
    }

    /* #269 Item 8: Prone crawling emits a quiet 4 m movement ring to counter prone ambushes. */
    if (!(flags & TS_RULE_SILENT_STEPS)) {
        const float crawl_r = TS_PRONE_CRAWL_SOUND_RADIUS * env->spec.sound_range_mult;
        if (crawl_r > 0.0f) {
            for (int i = 0; i < n_agents; ++i) {
                const TSAgent *a = &env->agents[i];
                if (!a->alive || a->vault_ticks > 0u || a->evade_ticks > 0u) continue;
                if (a->crouched < TS_POSTURE_PRONE) continue;
                if (exec_move[i] == 0u) continue;
                if ((((env->tick + (uint16_t)i) & 7u) != 0u)) continue;
                float cdx = a->x - evade_x0[i];
                float cdy = a->y - evade_y0[i];
                if (cdx * cdx + cdy * cdy <= TS_PRONE_CRAWL_MIN_DIST2) continue;
                emit_sound(env, a->x, a->y, crawl_r, TS_PRONE_CRAWL_SOUND_TTL, a->team, 0u, (uint8_t)i);
            }
        }
    }

    /* RFC #188 M2: advance maneuvers (2-pass simultaneous Bull-Rush contact, wall stop, end posture) */
    if (dyn_move) {
        ts_step_dyn_maneuvers(env, evade_x0, evade_y0, env_rew, map_dim);
    }

    /* Finalize vault completion, refresh cover/crouch/spread, run scavenge & auto-reload */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive) {
            a->in_cover = 0u;
            a->crouched = 0u;
            a->vault_ticks = 0u;
            a->shield_up = 0u;
            a->healing_target = -1;
            a->draw_cd = 0u;
            a->melee_anim_ticks = 0u;
            a->rustle_cd = 0u;
            ts_clear_dyn_state(a);
            continue;
        }
        if (a->vault_ticks > 0u) {
            a->vault_ticks--;
            if (a->vault_ticks == 0u) {
                a->x = a->vault_end_x;
                a->y = a->vault_end_y;
                a->vx = 0.0f;
                a->vy = 0.0f;
                resolve_tile_collision_dim(env->tiles, map_dim, &a->x, &a->y, &a->vx, &a->vy);
                if (dyn_move) {
                    /* RFC #188 post-vault recovery: the next TS_DYN_VAULT_READY_TICKS firing passes are locked
                     * (+1 because this runs after the current tick's fire pass and the cd ticks down first). */
                    if (a->gun_ready_cd < TS_DYN_VAULT_READY_TICKS + 1u) a->gun_ready_cd = TS_DYN_VAULT_READY_TICKS + 1u;
                    a->turn_bloom += TS_DYN_VAULT_SETTLE_RAD;
                    a->steady_focus_q8 = 0u;
                }
            }
        }
        a->in_cover = compute_agent_in_cover(env->tiles, a->x, a->y);
        int shield_capable_post = (a->role == TS_ROLE_BREACHER &&
                                   a->weapon == TS_WEAPON_SHOTGUN &&
                                   a->shield_hp > 0.0f);
        int relaxed_cover_post = (realism && a->in_cover && !is_sprinting[i] &&
                                  !shield_capable_post &&
                                  (a->vx * a->vx + a->vy * a->vy < TS_LEAN_BRACE_SPEED * TS_LEAN_BRACE_SPEED));
        ts_update_posture(a,
                          (exec_move[i] == 0u && a->in_cover) || relaxed_cover_post ||
                          (ts_posture_request(a) != TS_POSTURE_STAND && !is_sprinting[i]),
                          0);

        /* Hot-swap auto-scavenge when empty or mid-reload (under AMMO_CQB: only when primary is 0/0) */
        if (ammo_cqb) {
            if (env->has_active_drops && a->scavenge_cd == 0u &&
                ts_get_primary_mag(a) == 0u && a->primary_reserve == 0u) {
                try_scavenge_drop(env, i, 1);
            }
        } else {
            if (env->has_active_drops && a->scavenge_cd == 0u && (a->ammo == 0u || a->reload_cd > 8u)) {
                try_scavenge_drop(env, i, 1);
            }
        }

        /* Automatic reload when empty or walking calmly out of combat (>=0.8s, <75% mag) */
        const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
        int fired = (fired_mask & (1u << (uint32_t)i)) != 0u;
        int meleed = (meleed_mask & (1u << (uint32_t)i)) != 0u;
        if (a->reload_cd == 0u) {
            if (!fired && ((focus_cut_hi_mask & (1u << (uint32_t)i)) == 0u) && a->draw_cd == 0u && a->idle_no_fire_ticks < 0xFFFFu) a->idle_no_fire_ticks++;
            int can_auto_reload = !(ammo_cqb && (a->weapon == TS_WEAPON_KNIFE || a->draw_cd > 0u ||
                                                 ts_active_reserve(a) == 0u || meleed));
            int allow_idle_auto = ((no_idle_auto_reload_mask & (1u << (uint32_t)i)) == 0u);
            if (can_auto_reload && !(dyn_move && ts_dyn_gun_locked(a)) &&
                (a->ammo == 0u ||
                 (allow_idle_auto && !fired &&
                  a->ammo < a->max_ammo &&
                  a->idle_no_fire_ticks >= 16u &&
                  exec_act[i] == 0u &&
                  (uint32_t)a->ammo * 4u < (uint32_t)a->max_ammo * 3u))) {
                ts_begin_reload(env, a, w);
                if (a->reload_cd > 0u) {
                    env->stats.reloads_started++;
                    emit_sound(env, a->x, a->y, 8.0f * env->spec.sound_range_mult, 10u, a->team, TS_SOUND_RELOAD_CLICK, (uint8_t)i);
                    uint8_t exposed = ts_reload_is_exposed(env, a, n_agents);
                    emit_event(env, TS_EV_RELOAD_START, i, -1, exposed ? TS_EVF_EXPOSED : 0u);
                }
            }
        }

        if (a->crouched || a->reload_cd > 0u || a->draw_cd > 0u || a->weapon != TS_WEAPON_SHOTGUN || a->shield_hp <= 0.0f) {
            a->shield_up = 0u;
            if (realism && a->crouched && a->role == TS_ROLE_BREACHER && ts_get_shield_raise_cd(a) < TS_SHIELD_RAISE_CD) {
                ts_set_shield_raise_cd(a, TS_SHIELD_RAISE_CD);
            }
        }

        a->spread_rad = compute_spread_rad(env, a);
    }

    /* 3b. Smoker Buddy Field-Heal (teamwork-forcing, zero solo cheese!) */
    const float heal_r2 = TS_HEAL_RANGE * TS_HEAL_RANGE;
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        const int8_t prev_heal_target = a->healing_target;
        a->healing_target = -1;
        if (!a->alive || a->role != TS_ROLE_SMOKER) continue;
        if (a->med_pool <= 0.0f || a->calm_ticks < TS_HEAL_CALM_TICKS) continue;

        int best_j = -1;
        float best_d2 = heal_r2;
        for (int j = 0; j < n_agents; ++j) {
            if (j == i) continue;
            const TSAgent *ally = &env->agents[j];
            if (!ally->alive || ally->team != a->team) continue;
            if (ally->calm_ticks < TS_HEAL_CALM_TICKS) continue;
            if (ally->hp >= TS_HEAL_MAX_HP_FRAC * ally->max_hp) continue;
            float dx = ally->x - a->x;
            float dy = ally->y - a->y;
            float d2 = dx * dx + dy * dy;
            if (d2 <= best_d2) {
                if (!segment_clear_of_move_tiles(env->tiles, a->x, a->y, ally->x, ally->y)) continue;
                best_d2 = d2;
                best_j = j;
            }
        }
        if (best_j >= 0) {
            TSAgent *ally = &env->agents[best_j];
            float heal = fminf(TS_HEAL_RATE, fminf(a->med_pool, ally->max_hp - ally->hp));
            if (heal > 0.0f) {
                ally->hp += heal;
                a->med_pool = fmaxf(0.0f, a->med_pool - heal);
                a->healing_target = (int8_t)best_j;
                env->stats.hp_healed += heal;
                if (prev_heal_target != (int8_t)best_j) {
                    emit_event(env, TS_EV_HEAL_START, i, best_j, 0u);
                }
            }
        }
    }
}

/* step_env Phases 4 & 5 (4a, 4b, 4c, 5): radio ring, enemy memory, smoke blocks, sites, voice net & round end. */
TS_HD static inline void ts_step_radio_memory_and_sites(
    TSEnv *env,
    const uint8_t *callouts,
    float *env_rew,
    int n_agents,
    int ts,
    uint32_t flags,
    const uint8_t *exec_act,
    const uint8_t *is_sprinting,
    const float *exec_daim
) {
    const int realism = (flags & TS_RULE_TACTICAL_REALISM) != 0u;
    /* 4. Update delayed ally radio ring buffer & honest-view enemy memory + K2 contact sharing + smoke LOS blocks */
    const int team_comms = (flags & TS_RULE_TEAM_COMMS) != 0u;
    const uint16_t mem_max_age = realism ? (uint16_t)TS_MEM_MAX_AGE_REALISM : (uint16_t)TS_MEM_MAX_AGE;
    uint8_t read_idx = env->hist_idx;

    /* 4a. Age existing memories first so t-10 K2 deliveries compare cleanly against current age */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        for (int k = 0; k < ts; ++k) {
            if (a->mem_enemy_age[k] < 0xFFFFu) {
                a->mem_enemy_age[k]++;
                if (a->mem_enemy_age[k] >= mem_max_age) {
                    a->mem_enemy_age[k] = 0xFFFFu;
                    a->mem_enemy_src_mask &= (uint16_t)~(1u << (uint32_t)k);
                }
            }
        }
    }

    /* 4b. K2: Deliver t-10 first-hand sightings and observed deaths from ring slot read_idx.
     * Dead reporters still deliver; blackout, PROXIMITY_RADIO (with 6m ping relay) & receiver blindness apply.
     * Disabled under TS_RULE_COMMS_VOICE_ONLY (RFC v7 §8 Q1: contacts spread via spoken CONTACT only). */
    if (team_comms && !(flags & TS_RULE_COMMS_VOICE_ONLY) && !(flags & TS_RULE_COMMS_BLACKOUT)) {
        const float rr2 = env->spec.radio_range * env->spec.radio_range;
        for (int r = 0; r < n_agents; ++r) {
            uint16_t vis_m = env->k2_vis_ring[read_idx][r];
            uint16_t dth_m = env->k2_death_ring[read_idx][r];
            if ((vis_m | dth_m) == 0u) continue;
            uint8_t r_team = (r < ts) ? 0u : 1u;
            int enemy_base = (r_team == 0u) ? ts : 0;
            float rx = env->hist_x[read_idx][r];
            float ry = env->hist_y[read_idx][r];
            int team_start = (r_team == 0u) ? 0 : ts;
            int team_end = team_start + ts;
            for (int rcv_i = team_start; rcv_i < team_end; ++rcv_i) {
                if (rcv_i == r) continue;
                TSAgent *rcv = &env->agents[rcv_i];
                if (!rcv->alive || rcv->blind_ticks > 0u) continue;
                if (flags & TS_RULE_PROXIMITY_RADIO) {
                    float ddx = rx - rcv->x;
                    float ddy = ry - rcv->y;
                    int radio_ok = (ddx * ddx + ddy * ddy <= rr2);
                    if (!radio_ok) {
                        for (int pi = 0; pi < TS_MAX_PINGS; ++pi) {
                            const TSPing *pg = &env->pings[pi];
                            if (!pg->active || pg->team != r_team) continue;
                            float px = pg->x - rx;
                            float py = pg->y - ry;
                            if (px * px + py * py <= 36.0f) {
                                radio_ok = 1;
                                break;
                            }
                        }
                    }
                    if (!radio_ok) continue;
                }
                /* Observed deaths delivered at 10-tick radio delay */
                uint16_t dm = dth_m;
                while (dm != 0u) {
                    int k = ts_ctz32((uint32_t)dm);
                    dm &= (uint16_t)(dm - 1u);
                    if (k >= ts) break;
                    uint16_t kbit = (uint16_t)(1u << (uint32_t)k);
                    rcv->mem_enemy_dead_mask |= kbit;
                    if (rcv->mem_enemy_age[k] >= 10u) {
                        rcv->mem_enemy_age[k] = 0xFFFFu;
                        rcv->mem_enemy_src_mask &= (uint16_t)~kbit;
                    }
                }
                /* First-hand sightings merged unless receiver has fresher memory or already knows enemy died */
                if (10u < mem_max_age) {
                    uint16_t vm = (uint16_t)(vis_m & (uint16_t)~dth_m);
                    while (vm != 0u) {
                        int k = ts_ctz32((uint32_t)vm);
                        vm &= (uint16_t)(vm - 1u);
                        if (k >= ts) break;
                        uint16_t kbit = (uint16_t)(1u << (uint32_t)k);
                        if ((rcv->mem_enemy_dead_mask & kbit) != 0u) continue;
                        if (rcv->mem_enemy_age[k] > 10u) {
                            int ej = enemy_base + k;
                            rcv->mem_enemy_x[k] = env->hist_x[read_idx][ej];
                            rcv->mem_enemy_y[k] = env->hist_y[read_idx][ej];
                            rcv->mem_enemy_age[k] = 10u;
                            rcv->mem_enemy_hp_q8[k] = env->hist_hp_q8[read_idx][ej];
                            rcv->mem_enemy_spd_q8[k] = env->hist_spd_q8[read_idx][ej];
                            rcv->mem_enemy_src_mask |= kbit;
                        }
                    }
                }
            }
        }
    }

    /* 4c. Advance delayed ally radio positions & record current tick's ground-truth state into ring slot */
    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        a->radio_x = env->hist_x[read_idx][i];
        a->radio_y = env->hist_y[read_idx][i];
        env->hist_x[read_idx][i] = a->x;
        env->hist_y[read_idx][i] = a->y;
        env->hist_hp_q8[read_idx][i] = ts_quant_hp_q8(a->hp, a->max_hp);
        env->hist_spd_q8[read_idx][i] = ts_quant_spd_q8(a->vx, a->vy);
        env->k2_vis_ring[read_idx][i] = 0u;
        env->k2_death_ring[read_idx][i] = team_comms ? a->k2_tick_death_mask : 0u;
    }

    for (int i = 0; i < n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        float ca = ts_cosf(a->aim_rad);
        float sa = ts_sinf(a->aim_rad);
        float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
        float chf = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
        int enemy_base = (a->team == 0u) ? ts : 0;
        uint16_t new_vis_mask = 0u;
        uint16_t k2_tick_vis = 0u;
        int calm_aim = (!realism || fabsf(exec_daim[i]) <= (TS_SPRINT_TURN_CAP_RAD + 1e-4f));
        for (int k = 0; k < ts; ++k) {
            int j = enemy_base + k;
            if (!env->agents[j].alive) continue;

            int smoke_blk = 0;
            int smoke_idx = -1;
            if (can_see_agent_fast(env, i, j, ca, sa, chf, &smoke_blk, &smoke_idx)) {
                uint16_t kbit = (uint16_t)(1u << (uint32_t)k);
                new_vis_mask |= kbit;
                if (calm_aim || ((ts_get_prev_vis(a) >> (uint32_t)k) & 1u)) {
                    a->mem_enemy_x[k] = env->agents[j].x;
                    a->mem_enemy_y[k] = env->agents[j].y;
                    a->mem_enemy_age[k] = 0u;
                    a->mem_enemy_hp_q8[k] = env->hist_hp_q8[read_idx][j];
                    a->mem_enemy_spd_q8[k] = env->hist_spd_q8[read_idx][j];
                    a->mem_enemy_src_mask &= (uint16_t)~kbit;
                    if (team_comms) k2_tick_vis |= kbit;
                }
            } else if (smoke_blk && smoke_idx >= 0) {
                env->stats.smoke_los_blocks++;
                uint8_t sm_team = env->smokes[smoke_idx].team;
                if (sm_team == 0u) env->stats.smoke_los_blocks_blue++;
                else env->stats.smoke_los_blocks_red++;
                add_team_reward_alive(env_rew, env, sm_team, TS_REW_UTILITY, 0.02f / (float)ts);
            }
        }
        if (team_comms) env->k2_vis_ring[read_idx][i] = k2_tick_vis;
        ts_set_prev_vis(a, new_vis_mask);
    }
    env->hist_idx = (uint8_t)((read_idx + 1u) % 10u);

    /* 5. Auto-channel sites & win conditions */
    env->tick++;

    int blue_alive = 0, red_alive = 0;
    int blue_in_a = 0, red_in_a = 0;
    int blue_in_b = 0, red_in_b = 0;
    int blue_chan_a = 0, red_chan_a = 0;
    int blue_chan_b = 0, red_chan_b = 0;
    uint32_t chan_mask_blue_a = 0u, chan_mask_blue_b = 0u;
    uint32_t chan_mask_red_a = 0u, chan_mask_red_b = 0u;
    int arm_agent_a = -1, arm_agent_b = -1;
    const float ra2 = env->site_a_r * env->site_a_r;
    const float rb2 = env->site_b_r * env->site_b_r;

    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        if (a->team == 0u) blue_alive++;
        else red_alive++;

        /* B7: Under TS_RULE_TACTICAL_REALISM, site progress advances only on calm hands-off ticks */
        int can_chan = ts_posture_can_channel(a) && (!realism ||
                        (!is_sprinting[i] &&
                         exec_act[i] != 2u && exec_act[i] != TS_ACT_MELEE && exec_act[i] != TS_ACT_SWITCH_SIDEARM &&
                         a->vault_ticks == 0u &&
                         a->reload_cd == 0u &&
                         (a->vx * a->vx + a->vy * a->vy <= TS_CHANNEL_MAX_SPEED * TS_CHANNEL_MAX_SPEED)));

        float dxa = a->x - env->site_a_x;
        float dya = a->y - env->site_a_y;
        if (dxa * dxa + dya * dya <= ra2) {
            if (a->team == 0u) {
                blue_in_a++;
                if (can_chan) {
                    blue_chan_a++;
                    chan_mask_blue_a |= (1u << (uint32_t)i);
                    if (arm_agent_a < 0) arm_agent_a = i;
                }
            } else {
                red_in_a++;
                if (can_chan) {
                    red_chan_a++;
                    chan_mask_red_a |= (1u << (uint32_t)i);
                }
            }
        }
        float dxb = a->x - env->site_b_x;
        float dyb = a->y - env->site_b_y;
        if (dxb * dxb + dyb * dyb <= rb2) {
            if (a->team == 0u) {
                blue_in_b++;
                if (can_chan) {
                    blue_chan_b++;
                    chan_mask_blue_b |= (1u << (uint32_t)i);
                    if (arm_agent_b < 0) arm_agent_b = i;
                }
            } else {
                red_in_b++;
                if (can_chan) {
                    red_chan_b++;
                    chan_mask_red_b |= (1u << (uint32_t)i);
                }
            }
        }
    }

    int site_prog_happened = 0;
    int just_armed_tick = 0;

    if (env->armed_site == 0u) {
        if (blue_chan_a > 0 && red_in_a == 0) {
            float scale = 1.0f + 0.35f * (float)(blue_chan_a - 1);
            float old_p = env->site_a_prog;
            env->site_a_prog = fminf(1.0f, old_p + scale / (float)env->spec.capture_ticks);
            float dp = env->site_a_prog - old_p;
            if (dp > 0.0f) {
                site_prog_happened = 1;
                for (int ci = 0; ci < n_agents; ++ci) {
                    if (chan_mask_blue_a & (1u << (uint32_t)ci)) {
                        env->agents[ci].comms_flags |= TS_COMMS_FLAG_CHANNELING;
                    }
                }
                if ((realism || team_comms) && (old_p <= 0.0f || (env->tick % TS_CHANNEL_SOUND_PERIOD) == 0u)) {
                    emit_sound(env, env->site_a_x, env->site_a_y,
                               TS_CHANNEL_SOUND_RADIUS * env->spec.sound_range_mult,
                               14u, 0u, TS_SOUND_SITE_CHANNEL, 0xFFu);
                }
                add_team_reward(env_rew, env, 0u, TS_REW_SITE_PROG, dp);
                add_team_reward(env_rew, env, 1u, TS_REW_SITE_PROG, -dp);
            }
            if (env->site_a_prog >= 1.0f) {
                env->armed_site = 1u;
                env->stats.armed_site = 1u;
                env->armed_x = (arm_agent_a >= 0) ? env->agents[arm_agent_a].x : env->site_a_x;
                env->armed_y = (arm_agent_a >= 0) ? env->agents[arm_agent_a].y : env->site_a_y;
                just_armed_tick = 1;
                emit_site_event(env, TS_EV_SITE_ARMED, 1u, 0u, (uint16_t)(env->tick - 1u));
                env->fuse_remaining = env->spec.plant_fuse_ticks;
                env->defuse_prog = 0.0f;
                add_team_reward(env_rew, env, 0u, TS_REW_PLANT_DEFUSE, 1.0f);
                add_team_reward(env_rew, env, 1u, TS_REW_PLANT_DEFUSE, -1.0f);
            }
        }
        if (env->armed_site == 0u && blue_chan_b > 0 && red_in_b == 0) {
            float scale = 1.0f + 0.35f * (float)(blue_chan_b - 1);
            float old_p = env->site_b_prog;
            env->site_b_prog = fminf(1.0f, old_p + scale / (float)env->spec.capture_ticks);
            float dp = env->site_b_prog - old_p;
            if (dp > 0.0f) {
                site_prog_happened = 1;
                for (int ci = 0; ci < n_agents; ++ci) {
                    if (chan_mask_blue_b & (1u << (uint32_t)ci)) {
                        env->agents[ci].comms_flags |= TS_COMMS_FLAG_CHANNELING;
                    }
                }
                if ((realism || team_comms) && (old_p <= 0.0f || (env->tick % TS_CHANNEL_SOUND_PERIOD) == 0u)) {
                    emit_sound(env, env->site_b_x, env->site_b_y,
                               TS_CHANNEL_SOUND_RADIUS * env->spec.sound_range_mult,
                               14u, 0u, TS_SOUND_SITE_CHANNEL, 0xFFu);
                }
                add_team_reward(env_rew, env, 0u, TS_REW_SITE_PROG, dp);
                add_team_reward(env_rew, env, 1u, TS_REW_SITE_PROG, -dp);
            }
            if (env->site_b_prog >= 1.0f) {
                env->armed_site = 2u;
                env->stats.armed_site = 2u;
                env->armed_x = (arm_agent_b >= 0) ? env->agents[arm_agent_b].x : env->site_b_x;
                env->armed_y = (arm_agent_b >= 0) ? env->agents[arm_agent_b].y : env->site_b_y;
                just_armed_tick = 1;
                emit_site_event(env, TS_EV_SITE_ARMED, 2u, 0u, (uint16_t)(env->tick - 1u));
                env->fuse_remaining = env->spec.plant_fuse_ticks;
                env->defuse_prog = 0.0f;
                add_team_reward(env_rew, env, 0u, TS_REW_PLANT_DEFUSE, 1.0f);
                add_team_reward(env_rew, env, 1u, TS_REW_PLANT_DEFUSE, -1.0f);
            }
        }
        /* Symmetric sites rule: engine-red defenders (displayed Blue) can also contest neutral Site A/B to lock win */
        if ((flags & TS_RULE_SYMMETRIC_SITES) && env->armed_site == 0u) {
            int red_uncont = 0;
            uint32_t sym_mask = 0u;
            if (red_chan_a > 0 && blue_in_a == 0) {
                red_uncont += red_chan_a;
                sym_mask |= chan_mask_red_a;
            }
            if (red_chan_b > 0 && blue_in_b == 0) {
                red_uncont += red_chan_b;
                sym_mask |= chan_mask_red_b;
            }
            if (red_uncont > 0) {
                float scale = 1.0f + 0.35f * (float)(red_uncont - 1);
                float old_d = env->defuse_prog;
                env->defuse_prog = fminf(1.0f, old_d + scale / (float)env->spec.capture_ticks);
                float dd = env->defuse_prog - old_d;
                if (dd > 0.0f) {
                    site_prog_happened = 1;
                    for (int ci = 0; ci < n_agents; ++ci) {
                        if (sym_mask & (1u << (uint32_t)ci)) {
                            env->agents[ci].comms_flags |= TS_COMMS_FLAG_CHANNELING;
                        }
                    }
                    if ((realism || team_comms) && (old_d <= 0.0f || (env->tick % TS_CHANNEL_SOUND_PERIOD) == 0u)) {
                        int on_a = (red_chan_a > 0 && blue_in_a == 0);
                        emit_sound(env, on_a ? env->site_a_x : env->site_b_x,
                                   on_a ? env->site_a_y : env->site_b_y,
                                   TS_CHANNEL_SOUND_RADIUS * env->spec.sound_range_mult,
                                   14u, 1u, TS_SOUND_SITE_CHANNEL, 0xFFu);
                    }
                    add_team_reward(env_rew, env, 1u, TS_REW_SITE_PROG, dd);
                    add_team_reward(env_rew, env, 0u, TS_REW_SITE_PROG, -dd);
                }
                if (env->defuse_prog >= 1.0f) {
                    uint8_t def_site = (red_chan_a > 0 && blue_in_a == 0) ? 1u : ((red_chan_b > 0 && blue_in_b == 0) ? 2u : 0u);
                    env->stats.defused = 1u;
                    emit_site_event(env, TS_EV_SITE_DEFUSED, def_site, 1u, (uint16_t)(env->tick - 1u));
                    env->done = 1u;
                    env->stats.winner = 1;
                    env->stats.win_reason = 4u;
                    add_team_reward(env_rew, env, 1u, TS_REW_PLANT_DEFUSE, 1.0f);
                    add_team_reward(env_rew, env, 0u, TS_REW_PLANT_DEFUSE, -1.0f);
                    add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, 1.0f);
                    add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, -1.0f);
                }
            }
        }
    } else {
        /* Site is armed: tick fuse and allow engine-red defenders (displayed Blue) uncontested defuse */
        if (env->fuse_remaining > 0u) {
            env->fuse_remaining--;
        }
        int n_red = (env->armed_site == 1u) ? red_chan_a : red_chan_b;
        int n_blue = (env->armed_site == 1u) ? blue_in_a : blue_in_b;
        uint32_t def_mask = (env->armed_site == 1u) ? chan_mask_red_a : chan_mask_red_b;
        if (n_red > 0 && n_blue == 0) {
            float scale = 1.0f + 0.35f * (float)(n_red - 1);
            float def_ticks = (float)env->spec.defuse_ticks;
            float old_d = env->defuse_prog;
            if (!(flags & TS_RULE_LEGACY_DEFUSE)) {
                /* Default rule: cap multi-defender speed-up so defuse never takes fewer than
                 * TS_DEFUSE_MIN_TICKS (100t / 5.0s) when def_ticks >= TS_DEFUSE_MIN_TICKS,
                 * and snap tiny float32 drift at exact 0.5 / 1.0 boundaries. */
                float min_ticks = fminf(def_ticks, (float)TS_DEFUSE_MIN_TICKS);
                float max_scale = def_ticks / fmaxf(1.0f, min_ticks);
                if (scale > max_scale) scale = max_scale;
                float new_d = old_d + scale / def_ticks;
                if (new_d >= 1.0f - 1e-5f) {
                    new_d = 1.0f;
                } else if (old_d < 0.5f && new_d >= 0.5f - 1e-5f && new_d < 0.5f) {
                    new_d = 0.5f;
                }
                env->defuse_prog = fminf(1.0f, new_d);
            } else {
                env->defuse_prog = fminf(1.0f, old_d + scale / def_ticks);
            }
            float dd = env->defuse_prog - old_d;
            if (dd > 0.0f) {
                site_prog_happened = 1;
                for (int ci = 0; ci < n_agents; ++ci) {
                    if (def_mask & (1u << (uint32_t)ci)) {
                        env->agents[ci].comms_flags |= TS_COMMS_FLAG_CHANNELING;
                    }
                }
                if ((realism || team_comms) && (old_d <= 0.0f || fabsf(old_d - 0.5f) < 1e-4f ||
                                                (env->tick % TS_CHANNEL_SOUND_PERIOD) == 0u)) {
                    float sx = (env->armed_site == 1u) ? env->site_a_x : env->site_b_x;
                    float sy = (env->armed_site == 1u) ? env->site_a_y : env->site_b_y;
                    emit_sound(env, sx, sy, TS_CHANNEL_SOUND_RADIUS * env->spec.sound_range_mult,
                               14u, 1u, TS_SOUND_SITE_CHANNEL, 0xFFu);
                }
                add_team_reward(env_rew, env, 1u, TS_REW_SITE_PROG, dd);
                add_team_reward(env_rew, env, 0u, TS_REW_SITE_PROG, -dd);
            }
            if (env->defuse_prog >= 1.0f) {
                env->stats.defused = 1u;
                emit_site_event(env, TS_EV_SITE_DEFUSED, env->armed_site, 1u, (uint16_t)(env->tick - 1u));
                env->done = 1u;
                env->stats.winner = 1;
                env->stats.win_reason = 4u;
                add_team_reward(env_rew, env, 1u, TS_REW_PLANT_DEFUSE, 1.0f);
                add_team_reward(env_rew, env, 0u, TS_REW_PLANT_DEFUSE, -1.0f);
                add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, 1.0f);
                add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, -1.0f);
            }
        } else if (realism && env->defuse_prog > 0.0f) {
            /* B7: Halfway 50% defuse checkpoint (floor at 0.50 once reached, gentle decay below)
             * with symmetric potential-based reward delta to prevent TS_REW_SITE_PROG farming. */
            float floor_d = (env->defuse_prog >= 0.5f) ? 0.5f : 0.0f;
            float decay = 0.5f / fmaxf(1.0f, (float)env->spec.defuse_ticks);
            float old_d = env->defuse_prog;
            float new_d = fmaxf(floor_d, old_d - decay);
            float dd_loss = old_d - new_d;
            env->defuse_prog = new_d;
            if (dd_loss > 0.0f) {
                add_team_reward(env_rew, env, 1u, TS_REW_SITE_PROG, -dd_loss);
                add_team_reward(env_rew, env, 0u, TS_REW_SITE_PROG, dd_loss);
            }
        }
        if (!env->done && env->fuse_remaining == 0u) {
            env->stats.detonated = 1u;
            env->done = 1u;
            env->stats.winner = 0;
            env->stats.win_reason = 3u;
            add_team_reward(env_rew, env, 0u, TS_REW_ROUND_WIN, 1.0f);
            add_team_reward(env_rew, env, 1u, TS_REW_ROUND_WIN, -1.0f);
        }
    }

    /* K6: Bomb beep (reserved slot, every 20 ticks, 15 m) & honest bomb-site knowledge update */
    if (team_comms) {
        if (just_armed_tick) {
            ts_k6_on_bomb_armed(env);
        }
        if (env->armed_site != 0u && !env->done) {
            uint32_t elapsed = (env->spec.plant_fuse_ticks >= env->fuse_remaining)
                ? (uint32_t)(env->spec.plant_fuse_ticks - env->fuse_remaining)
                : 0u;
            if ((elapsed % TS_BOMB_BEEP_PERIOD) == 0u) {
                env->bomb_beep_sound.x = env->armed_x;
                env->bomb_beep_sound.y = env->armed_y;
                env->bomb_beep_sound.radius = TS_BOMB_BEEP_RADIUS * env->spec.sound_range_mult;
                env->bomb_beep_sound.ttl = (uint16_t)TS_BOMB_BEEP_TTL;
                env->bomb_beep_sound.team = 0u;
                env->bomb_beep_sound.kind = TS_SOUND_BOMB_BEEP;
                env->bomb_beep_sound.active = 1u;
                env->bomb_beep_sound.owner = 0xFFu;
            }
        }
        ts_update_k6_site_knowledge(env);
        ts_comms_step_voice_net(env, callouts);
    }

    /* Anti-stall shaping */
    if (!env->done && !site_prog_happened) {
        float stall_pen = -1.0f / (float)env->spec.max_ticks;
        if (env->armed_site == 0u) {
            add_team_reward(env_rew, env, 0u, TS_REW_ANTI_STALL, stall_pen);
        } else {
            add_team_reward(env_rew, env, 1u, TS_REW_ANTI_STALL, stall_pen);
        }
    }

    ts_resolve_round_end(env, env_rew, blue_alive, red_alive, flags);
}

TS_HD static void step_env(
    TSEnv *env,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    const uint8_t *callouts,
    const uint8_t *postures,
    const uint8_t *reloads,
    float *env_rew
) {
    memset(env_rew, 0, sizeof(float) * TS_MAX_AGENTS * TS_NUM_REW_COMPS);
    env->tracer_count = 0u;
    env->map_dirty = 0u;
    env->event_count = 0u;
    env->event_overflow = 0u;
    if (env->done) return;

    const int n_agents = (int)env->n_agents;
    const int ts = (int)env->spec.team_size;
    const uint32_t flags = env->spec.rule_flags;
    const int map_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    const float map_dim_f = (float)map_dim;

    ts_step_decay_and_canisters(env, env_rew, n_agents, flags, map_dim_f);

    uint8_t exec_move[TS_MAX_AGENTS];
    uint8_t exec_act[TS_MAX_AGENTS];
    uint8_t is_sprinting[TS_MAX_AGENTS];
    uint8_t tagged_active[TS_MAX_AGENTS];
    float dir_speed_mult[TS_MAX_AGENTS];
    float exec_daim[TS_MAX_AGENTS];
    float exec_mdx[TS_MAX_AGENTS];
    float exec_mdy[TS_MAX_AGENTS];
    uint32_t fired_mask = 0u;
    uint32_t meleed_mask = 0u;
    uint32_t focus_cut_hi_mask = 0u;
    uint32_t no_idle_auto_reload_mask = 0u;

    ts_step_decode_and_actions(
        env, move_dirs, aim_deltas, stance_acts, postures, reloads, env_rew,
        n_agents, ts, flags, map_dim_f,
        exec_move, exec_act, is_sprinting, tagged_active,
        dir_speed_mult, exec_daim, exec_mdx, exec_mdy,
        &fired_mask, &meleed_mask, &focus_cut_hi_mask, &no_idle_auto_reload_mask
    );

    ts_step_movement_and_heal(
        env, env_rew, n_agents, flags, map_dim,
        exec_move, exec_act, is_sprinting, tagged_active,
        dir_speed_mult, exec_mdx, exec_mdy,
        fired_mask, meleed_mask, focus_cut_hi_mask, no_idle_auto_reload_mask
    );

    ts_step_radio_memory_and_sites(
        env, callouts, env_rew, n_agents, ts, flags,
        exec_act, is_sprinting, exec_daim
    );
}
