/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Single Environment Reset
 * ============================================================================ */

TS_HD static void sanitize_spec(TSMutatorSpec *s) {
    if (!isfinite(s->speed_mult) || s->speed_mult <= 0.05f) s->speed_mult = 1.0f;
    if (!isfinite(s->hp_mult) || s->hp_mult <= 0.05f) s->hp_mult = 1.0f;
    if (!isfinite(s->flank_dmg_mult) || s->flank_dmg_mult < 1.0f) s->flank_dmg_mult = 1.0f;
    if (!isfinite(s->fov_deg) || s->fov_deg <= 5.0f) s->fov_deg = 100.0f;
    if (!isfinite(s->vision_range) || s->vision_range <= 1.0f) s->vision_range = TS_DEFAULT_VISION_RANGE;
    if (!isfinite(s->sound_range_mult) || s->sound_range_mult < 0.0f) s->sound_range_mult = 1.0f;
    if (!isfinite(s->radio_range) || s->radio_range <= 0.0f) s->radio_range = 14.0f;
    if (s->capture_ticks == 0) s->capture_ticks = 80;
    if (s->rule_flags & TS_RULE_LEGACY_DEFUSE) {
        if (s->defuse_ticks == 0u || s->defuse_ticks == (uint16_t)TS_DEFAULT_DEFUSE_TICKS) {
            s->defuse_ticks = (uint16_t)TS_LEGACY_DEFUSE_TICKS;
        }
        if (s->plant_fuse_ticks == 0u || s->plant_fuse_ticks == (uint16_t)TS_DEFAULT_FUSE_TICKS) {
            s->plant_fuse_ticks = (uint16_t)TS_LEGACY_FUSE_TICKS;
        }
    } else {
        if (s->defuse_ticks == 0u) s->defuse_ticks = (uint16_t)TS_DEFAULT_DEFUSE_TICKS;
        if (s->plant_fuse_ticks == 0u) s->plant_fuse_ticks = (uint16_t)TS_DEFAULT_FUSE_TICKS;
    }
    if (s->team_size < 1) s->team_size = 1;
    if (s->team_size > TS_MAX_PER_TEAM) s->team_size = TS_MAX_PER_TEAM;
    if (s->action_delay_ticks > 3) s->action_delay_ticks = 3;
    if (s->smoke_duration_s == 0) s->smoke_duration_s = 8;
    if (s->protocol_b_card > 1u) s->protocol_b_card = 1u;
    if (!isfinite(s->friction) || s->friction <= 0.05f) s->friction = 1.0f;
    if (s->map_flags == TS_MAPF_LEGACY_1F) s->map_flags = 0u;
    if (s->map_select > TS_MAPSEL_POOL_ALL) s->map_select = TS_MAPSEL_EXPLICIT;
    if (s->map_id >= TS_NUM_TOTAL_MAPS) s->map_id = 0u;
    if (s->max_ticks == 0) s->max_ticks = ts_map_default_max_ticks(ts_resolve_map_id_impl(s));
    if (!isfinite(s->smoke_radius) || s->smoke_radius <= 0.5f) s->smoke_radius = 4.5f;
    if (s->spread_mult_q4 == 0u) s->spread_mult_q4 = 16u;
    if (s->suppress_mult_q4 == 0u) s->suppress_mult_q4 = 16u;
    if (s->mag_mult_q4 == 0u) s->mag_mult_q4 = 16u;
    uint8_t max_wl = ((s->rule_flags & TS_RULE_AMMO_CQB) != 0u) ? 5u : 3u;
    if (s->weapon_lock > max_wl) s->weapon_lock = 0u;
}

TS_HD TS_NOINLINE static void reset_env(TSEnv *env, const TSMutatorSpec *spec, uint64_t seed) {
    TSMutatorSpec local_spec = *spec;
    sanitize_spec(&local_spec);

    memset(env, 0, sizeof(*env));
    env->spec = local_spec;
    rng_seed(env->rng_state, seed);

    TSMapSpawns spawns;
    memset(&spawns, 0, sizeof(spawns));
    generate_map(env, &spawns);

    env->n_agents = (uint8_t)(2u * env->spec.team_size);
    env->stats.winner = -1;
    env->stats.win_reason = 0;

    int ts = (int)env->spec.team_size;
    int rows = (ts + 1) / 2;
    if (rows < 1) rows = 1;
    const int map_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));

    for (int i = 0; i < (int)env->n_agents; ++i) {
        TSAgent *a = &env->agents[i];
        uint8_t team = (i < ts) ? 0u : 1u;
        int slot = (i < ts) ? i : (i - ts);
        uint8_t role = (uint8_t)(slot % 3);

        float sx, sy, aim;
        if (spawns.use_legacy_map0) {
            int col = slot % 2;
            int row = slot / 2;
            float row_frac = (rows > 1) ? ((float)row / (float)(rows - 1)) : 0.5f;
            if (team == 0u) {
                /* Engine-blue (team 0, displayed Red) attacker spawn: west / bottom-west x in [5.5 .. 8.5], y in [36.5 .. 53.5] */
                sx = 5.5f + (float)col * 3.0f + (rng_f01(env->rng_state) - 0.5f) * 0.4f;
                sy = 37.0f + row_frac * 16.0f + (rng_f01(env->rng_state) - 0.5f) * 0.4f;
                aim = 0.0f; /* Face East */
            } else {
                /* Engine-red (team 1, displayed Blue) defender spawn: east / top-east x in [54.5 .. 57.5], y in [10.5 .. 27.5] */
                sx = 54.5f + (float)col * 3.0f + (rng_f01(env->rng_state) - 0.5f) * 0.4f;
                sy = 11.0f + row_frac * 16.0f + (rng_f01(env->rng_state) - 0.5f) * 0.4f;
                aim = TS_PI; /* Face West */
            }
            uint16_t d4_flags = (uint16_t)(env->spec.map_flags & TS_MAPF_D4_MASK);
            if (d4_flags != 0u) {
                ts_d4_transform_point_aim((float)map_dim, d4_flags, &sx, &sy, &aim);
            }
        } else {
            ts_compute_spawn_pose(&spawns, team, slot, ts, env->rng_state, &sx, &sy, &aim);
        }

        a->x = sx;
        a->y = sy;
        a->vx = 0.0f;
        a->vy = 0.0f;
        resolve_tile_collision_dim(env->tiles, map_dim, &a->x, &a->y, &a->vx, &a->vy);

        a->aim_rad = aim;
        a->max_hp = fmaxf(1.0f, ROLE_BASE_HP[role] * env->spec.hp_mult);
        a->hp = a->max_hp;
        a->stamina = 1.0f;
        a->team = team;
        a->role = role;
        a->alive = 1u;
        a->smoke_charges = ROLE_SMOKES[role];
        a->he_charges = (role == TS_ROLE_BREACHER &&
                         (env->spec.rule_flags & TS_RULE_HE_GRENADES) != 0u &&
                         (env->spec.rule_flags & TS_RULE_LEGACY_LOADOUT) == 0u) ? 2u : 0u;
        a->fire_cd = 0;
        a->smoke_cd = 0;
        a->ping_cd = 0;
        a->last_act = 0;

        /* Role firearm & C2b loadout (overridable via spec.weapon_lock 1..3, or 4=Pistol / 5=Knife under AMMO_CQB) */
        const int ammo_cqb = ((env->spec.rule_flags & TS_RULE_AMMO_CQB) != 0u);
        uint8_t wl = env->spec.weapon_lock;
        uint8_t primary_w = (wl >= 1u && wl <= 3u) ? (uint8_t)(wl - 1u) : role;
        a->primary_weapon = primary_w;
        a->draw_cd = 0u;
        a->melee_anim_ticks = 0u;
        a->rustle_cd = 0u;

        if (ammo_cqb && wl == 4u) {
            a->active_slot = TS_SLOT_PISTOL;
            a->weapon = TS_WEAPON_PISTOL;
            a->max_ammo = scaled_mag_for_weapon(&env->spec, TS_WEAPON_PISTOL);
            a->ammo = a->max_ammo;
            a->reload_cd = 0u;
            a->max_reload = WEAPONS[TS_WEAPON_PISTOL].reload_ticks;
            a->stowed_mag = 0u;
            a->primary_reserve = 0u;
            a->pistol_reserve = scaled_reserve_for_weapon(&env->spec, TS_WEAPON_PISTOL);
        } else if (ammo_cqb && wl == 5u) {
            a->active_slot = TS_SLOT_KNIFE;
            a->weapon = TS_WEAPON_KNIFE;
            a->max_ammo = 1u;
            a->ammo = 1u;
            a->reload_cd = 0u;
            a->max_reload = 0u;
            a->stowed_mag = 0u;
            a->primary_reserve = 0u;
            a->pistol_reserve = 0u;
        } else {
            const TSWeaponSpec *w = &WEAPONS[primary_w];
            a->active_slot = TS_SLOT_PRIMARY;
            a->weapon = primary_w;
            a->max_ammo = scaled_mag_for_weapon(&env->spec, primary_w);
            a->ammo = a->max_ammo;
            a->reload_cd = 0u;
            a->max_reload = w->reload_ticks;
            if (ammo_cqb) {
                a->primary_reserve = scaled_reserve_for_weapon(&env->spec, primary_w);
                a->stowed_mag = scaled_mag_for_weapon(&env->spec, TS_WEAPON_PISTOL);
                a->pistol_reserve = scaled_reserve_for_weapon(&env->spec, TS_WEAPON_PISTOL);
            } else {
                a->stowed_mag = 0u;
                a->primary_reserve = 0u;
                a->pistol_reserve = 0u;
            }
        }
        uint8_t weapon = a->weapon;
        a->in_cover = compute_agent_in_cover(env->tiles, a->x, a->y);
        a->idle_no_fire_ticks = 0u;
        a->recoil_bloom = 0.0f;
        a->turn_bloom = 0.0f;
        a->suppression = 0.0f;
        a->last_suppress_tick = 0u;
        a->suppress_calm_ticks = 0u;
        a->last_suppressor = 0xFFu;
        /* Cycle-3 armor, helmet, crouch/vault, blindness & buddy-heal */
        a->max_armor = fmaxf(0.0f, ROLE_BASE_ARMOR[role] * env->spec.hp_mult);
        a->armor = a->max_armor;
        a->med_pool = (role == TS_ROLE_SMOKER) ? TS_MED_POOL_INIT : 0.0f;
        a->vault_start_x = 0.0f;
        a->vault_start_y = 0.0f;
        a->vault_end_x = 0.0f;
        a->vault_end_y = 0.0f;
        a->calm_ticks = 0u;
        a->has_helmet = 1u;
        a->crouched = 0u;
        a->manual_crouch = 0u;
        a->vault_ticks = 0u;
        a->blind_ticks = 0u;
        a->healing_target = -1;
        /* Cycle-5 Breacher ballistic shield & hot-swap scavenge cooldown */
        a->max_shield_hp = (role == TS_ROLE_BREACHER) ? fmaxf(0.0f, TS_SHIELD_BASE_HP * env->spec.hp_mult) : 0.0f;
        a->shield_hp = a->max_shield_hp;
        a->shield_up = (role == TS_ROLE_BREACHER && weapon == TS_WEAPON_SHOTGUN && a->shield_hp > 0.0f) ? 1u : 0u;
        a->shield_fire_cd = 0u;
        a->scavenge_cd = 0u;
        a->spread_rad = compute_spread_rad(env, a);

        a->radio_x = a->x;
        a->radio_y = a->y;

        for (int k = 0; k < TS_MAX_PER_TEAM; ++k) {
            a->mem_enemy_x[k] = 0.0f;
            a->mem_enemy_y[k] = 0.0f;
            a->mem_enemy_age[k] = 0xFFFFu;
            a->mem_enemy_hp_q8[k] = 0u;
            a->mem_enemy_spd_q8[k] = 0u;
        }
        a->mem_enemy_src_mask = 0u;
        a->mem_enemy_dead_mask = 0u;
        a->k2_tick_death_mask = 0u;
        a->comms_flags = 0u;
        a->_pad_comms0 = 0u;
        a->last_hit_angle_q8 = 0u;
        a->last_hit_ttl = 0u;
        a->death_alert_ttl = 0u;
        a->site_know_age[0] = 0u;
        a->site_know_age[1] = 0u;
        a->site_know_state[0] = TS_SITE_KNOW_UNKNOWN;
        a->site_know_state[1] = TS_SITE_KNOW_UNKNOWN;
        a->site_quiet_ticks[0] = 0u;
        a->site_quiet_ticks[1] = 0u;
        for (int s = 0; s < 2; ++s) {
            for (int p = 0; p < 9; ++p) {
                a->site_vis_age[s][p] = 255u;
            }
        }
        for (int q = 0; q < 4; ++q) {
            a->delay_q[q].move_dir = 0;
            a->delay_q[q].aim_idx = (uint8_t)TS_AIM_IDX_ZERO;
            a->delay_q[q].act_idx = 0;
            a->delay_q[q].aux = (uint8_t)TS_POSTURE_ACT_KEEP;
        }
        a->delay_head = 0;

        for (int h = 0; h < 10; ++h) {
            env->hist_x[h][i] = a->x;
            env->hist_y[h][i] = a->y;
            env->hist_hp_q8[h][i] = 255u;
            env->hist_spd_q8[h][i] = 0u;
            env->k2_vis_ring[h][i] = 0u;
            env->k2_death_ring[h][i] = 0u;
        }
    }
    env->hist_idx = 0;
    env->armed_x = 0.0f;
    env->armed_y = 0.0f;
    memset(&env->bomb_beep_sound, 0, sizeof(env->bomb_beep_sound));
    /* Reset K4/K5 voice net & callout state cleanly */
    memset(&env->comms, 0, sizeof(env->comms));
    env->comms.caller_idx[0] = (ts > 0) ? 0u : 0xFFu;
    env->comms.caller_idx[1] = (ts > 0) ? (uint8_t)ts : 0xFFu;
    for (int ci = 0; ci < TS_MAX_AGENTS; ++ci) {
        env->comms.death_seen_tick[ci] = 0xFFFFu;
        env->comms.last_delivered_tick[ci] = 0xFFFFu;
        for (int ch = 0; ch < TS_VOICE_MAX_HEARD_TRACK; ++ch) {
            env->comms.heard_tick[ci][ch] = 0xFFFFu;
        }
        for (int cr = 0; cr < TS_VOICE_MAX_REPEAT_TRACK; ++cr) {
            env->comms.repeat_hist[ci][cr].tick = 0xFFFFu;
        }
    }
    for (int cn = 0; cn < TS_VOICE_MAX_NETS; ++cn) {
        env->comms.nets[cn].tx_speaker = 0xFFu;
        env->comms.nets[cn].tx_addressee = 0xFFu;
    }
}

