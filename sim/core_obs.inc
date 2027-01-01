/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Observation & Global State Builder (Strictly Honest-View for Policies)
 * ============================================================================ */

TS_HD static void fill_rule_card(const TSMutatorSpec *spec, float *out_card, int force_visible) {
    if (!force_visible && spec->protocol_b_card == 0u) {
        memset(out_card, 0, sizeof(float) * TS_RULE_CARD_DIM);
        return;
    }
    out_card[0]  = spec->speed_mult;
    out_card[1]  = spec->hp_mult;
    out_card[2]  = spec->flank_dmg_mult * 0.5f;
    out_card[3]  = spec->fov_deg * 0.01f;
    out_card[4]  = spec->sound_range_mult;
    out_card[5]  = spec->friction;
    out_card[6]  = (spec->spread_mult_q4 == 0u ? 16.0f : (float)spec->spread_mult_q4) * (1.0f / 16.0f);
    out_card[7]  = (float)spec->action_delay_ticks / 3.0f;
    for (int b = 0; b < 8; ++b) {
        out_card[8 + b] = (spec->rule_flags & (1u << b)) ? 1.0f : 0.0f;
    }
}

TS_HD static inline void push_token(
    float *tok_base,
    uint8_t *mask_base,
    int *tok_cnt,
    int type_id,
    float ax, float ay, float ca, float sa,
    float tx, float ty,
    float f11, float f12, float f13, float f14, float f15
) {
    if (*tok_cnt >= TS_MAX_TOKENS) return;
    float *t = &tok_base[(*tok_cnt) * TS_TOKEN_DIM];
    memset(t, 0, sizeof(float) * TS_TOKEN_DIM);
    if (type_id >= 0 && type_id < 6) t[type_id] = 1.0f;
    float dx = tx - ax;
    float dy = ty - ay;
    float dist = sqrtf(dx * dx + dy * dy);
    t[6]  = dx * (1.0f / 32.0f);
    t[7]  = dy * (1.0f / 32.0f);
    t[8]  = (dx * ca + dy * sa) * (1.0f / 32.0f);
    t[9]  = (-dx * sa + dy * ca) * (1.0f / 32.0f);
    t[10] = dist * (1.0f / 32.0f);
    t[11] = f11;
    t[12] = f12;
    t[13] = f13;
    t[14] = f14;
    t[15] = f15;
    mask_base[*tok_cnt] = 1u;
    (*tok_cnt)++;
}

TS_HD static inline void ts_fill_cqb_self_obs(const TSEnv *env, const TSAgent *a, float *so) {
    if ((env->spec.rule_flags & TS_RULE_AMMO_CQB) == 0u) return;
    so[50] = (a->active_slot == TS_SLOT_PISTOL) ? 1.0f : 0.0f;
    so[51] = (a->active_slot == TS_SLOT_KNIFE) ? 1.0f : 0.0f;
    uint8_t pw = (a->primary_weapon < 3u) ? a->primary_weapon : 0u;
    uint32_t p_tot = (uint32_t)ts_get_primary_mag(a) + (uint32_t)a->primary_reserve;
    uint32_t p_init = (uint32_t)scaled_mag_for_weapon(&env->spec, pw) +
                      (uint32_t)scaled_reserve_for_weapon(&env->spec, pw);
    so[52] = clampf((float)p_tot / fmaxf(1.0f, (float)p_init), 0.0f, 1.0f);
    uint32_t s_tot = (uint32_t)ts_get_pistol_mag(a) + (uint32_t)a->pistol_reserve;
    uint32_t s_init = (uint32_t)scaled_mag_for_weapon(&env->spec, TS_WEAPON_PISTOL) +
                      (uint32_t)scaled_reserve_for_weapon(&env->spec, TS_WEAPON_PISTOL);
    so[53] = clampf((float)s_tot / fmaxf(1.0f, (float)s_init), 0.0f, 1.0f);
    so[54] = clampf((float)a->draw_cd * (1.0f / 8.0f), 0.0f, 1.0f);
    so[55] = point_inside_smoke(env, a->x, a->y) ? 1.0f : 0.0f;
}

/* RFC #188 self observation slots [56..61] (zero when TS_RULE_DYNAMIC_MOVEMENT is off); shared by C99 & CUDA. */
TS_HD static inline void ts_fill_dyn_self_obs(const TSEnv *env, const TSAgent *a, float *so) {
    if ((env->spec.rule_flags & TS_RULE_DYNAMIC_MOVEMENT) == 0u) return;
    so[56] = (float)a->evade_ticks * (1.0f / 12.0f);
    so[57] = (float)a->evade_cd * (1.0f / 32.0f);
    /* Weapon-ready lock the next non-sprint action would meet: a sprinting agent shows the sprint-out lock it
     * arms on leaving sprint (+1: it is armed after this tick's cooldown decrement), so stance masks stay exact. */
    uint32_t gr = a->gun_ready_cd;
    if ((a->dyn_flags & TS_DYN_SPRINT_PREV_BIT) != 0u) {
        uint32_t pend = (uint32_t)ts_dyn_sprint_out_ticks(a->weapon) + 1u;
        if (pend > gr) gr = pend;
    }
    so[58] = clampf((float)gr * (1.0f / 8.0f), 0.0f, 1.0f);
    so[59] = (float)a->steady_focus_q8 * (1.0f / 255.0f);
    so[60] = (a->crouched >= TS_POSTURE_PRONE) ? 1.0f : (a->crouched ? 0.5f : 0.0f);
    so[61] = (float)a->evade_kind * (1.0f / 6.0f);
}

/* Push a received callout token (TS_TOK_PING with f11 = 0.5f, f12..f22 per RFC §6.6). */
TS_HD static inline void ts_comms_push_call_token(
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt,
    const TSAgent *a,
    float ca,
    float sa,
    const TSCallPayload *c
) {
    if (c->kind == 0u || *tok_cnt >= TS_MAX_TOKENS) return;
    int slot = *tok_cnt;
    float f12 = (float)c->kind * (1.0f / 19.0f);
    float f13 = 0.0f;
    if (c->kind == TS_CALLOUT_CONTACT) {
        f13 = (float)c->payload * (1.0f / 3.0f);
    } else if (c->kind == TS_CALLOUT_BOMB || c->kind == TS_CALLOUT_NOT_HERE || c->kind == TS_CALLOUT_ROTATE) {
        f13 = (float)c->payload * 0.5f;
    } else if (c->kind == TS_CALLOUT_UTIL_OUT) {
        f13 = (float)(c->payload + 1u) * (1.0f / 3.0f);
    } else if (c->kind == TS_CALLOUT_YES || c->kind == TS_CALLOUT_NO) {
        f13 = (float)c->payload * (1.0f / 19.0f);
    }
    float f14 = (c->kind == TS_CALLOUT_CONTACT)
        ? (((c->flags & TS_CALLF_CONTACT_ENGAGED) != 0u) ? 1.0f : 0.5f)
        : 0.0f;
    float max_ttl = (c->ttl == 0xFFFFu)
        ? 1.0f
        : (ts_comms_is_site_call(c->kind) ? (float)TS_VOICE_SITE_CALL_TTL : (float)TS_VOICE_CALL_TTL);
    float f15 = (c->ttl == 0xFFFFu) ? 1.0f : clampf((float)c->ttl / max_ttl, 0.0f, 1.0f);

    push_token(
        tok_base, msk_base, tok_cnt, TS_TOK_PING,
        a->x, a->y, ca, sa, c->anchor_x, c->anchor_y,
        TS_TOK_PING_CALLOUT, f12, f13, f14, f15
    );
    if (*tok_cnt > slot) {
        float *t = &tok_base[slot * TS_TOKEN_DIM];
        t[16] = (c->sender_x - a->x) * (1.0f / 32.0f);
        t[17] = (c->sender_y - a->y) * (1.0f / 32.0f);
        t[18] = ((c->flags & TS_CALLF_FOR_ME) != 0u) ? 1.0f : 0.0f;
        t[19] = ((c->flags & TS_CALLF_CALLER) != 0u) ? 1.0f : 0.0f;
        t[20] = (c->kind == TS_CALLOUT_CONTACT && (c->flags & TS_CALLF_MOVING) != 0u) ? 1.0f : 0.0f;
        t[21] = (c->kind == TS_CALLOUT_CONTACT) ? ((float)c->extra_hp_q8 * (1.0f / 255.0f)) : 0.0f;
        t[22] = clampf((float)c->age_ticks * (1.0f / 60.0f), 0.0f, 1.0f);
        t[23] = 0.0f;
    }
}

/* Team Communication RFC v7 self_obs slots [62..68] + K6 defender bomb-state gating; shared by C99 & CUDA. */
TS_HD static inline void ts_fill_comms_self_obs(const TSEnv *env, int agent_idx, const TSAgent *a, float *so) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) return;
    const int net_id = ts_comms_agent_net_id(env, agent_idx);
    const TSVoiceNet *net = &env->comms.nets[net_id];
    so[62] = net->tx_active ? clampf((float)net->tx_rem_ticks * (1.0f / 40.0f), 0.0f, 1.0f) : 0.0f;
    if (net->tx_active && net->tx_speaker == (uint8_t)agent_idx) {
        so[63] = 1.0f;
    } else if (env->comms.pending[agent_idx].active) {
        so[63] = 0.5f;
    } else {
        so[63] = 0.0f;
    }
    uint8_t oc = env->comms.last_outcome[agent_idx];
    so[64] = (oc == TS_OUTCOME_DELIVERED) ? 1.0f
           : ((oc == TS_OUTCOME_COVERED) ? 0.75f
           : ((oc == TS_OUTCOME_DROPPED) ? 0.5f : 0.0f));
    so[65] = (env->comms.caller_idx[a->team & 1u] == (uint8_t)agent_idx) ? 1.0f : 0.0f;
    so[66] = 1.0f;
    uint16_t ldt = env->comms.last_delivered_tick[agent_idx];
    so[67] = (ldt == 0xFFFFu) ? 1.0f
           : clampf((float)((env->tick >= ldt) ? ((uint32_t)env->tick - (uint32_t)ldt) : 0u) * (1.0f / 60.0f), 0.0f, 1.0f);
    so[68] = (env->armed_site != 0u) ? 1.0f : 0.0f;
    if (a->team == 1u) {
        /* K6: Hide global plant progress & armed site from defenders; expose only K6 knowledge */
        so[19] = (a->site_know_state[0] == TS_SITE_KNOW_PLANTING && env->armed_site == 0u)
            ? env->site_a_prog : 0.0f;
        so[22] = (a->site_know_state[1] == TS_SITE_KNOW_PLANTING && env->armed_site == 0u)
            ? env->site_b_prog : 0.0f;
        so[23] = (a->site_know_state[0] == TS_SITE_KNOW_ARMED) ? 1.0f : 0.0f;
        so[24] = (a->site_know_state[1] == TS_SITE_KNOW_ARMED) ? 1.0f : 0.0f;
    }
}

/* Team Communication RFC v7 K3: ally status fields f16..f23 on both visible and radio ally tokens. */
TS_HD static inline void ts_fill_k3_ally_extras(const TSEnv *env, const TSAgent *ally, float *tok) {
    const uint32_t flags = env->spec.rule_flags;
    if ((flags & TS_RULE_TEAM_COMMS) == 0u) return;
    const uint8_t uk = ts_agent_util_kind(ally->role, flags);
    tok[16] = (ally->reload_cd > 0u) ? 1.0f : 0.0f;
    tok[17] = (ally->blind_ticks > 0u) ? 1.0f : 0.0f;
    tok[18] = (ally->smoke_charges > 0u && uk == TS_CANISTER_SMOKE) ? 1.0f : 0.0f;
    tok[19] = (ally->smoke_charges > 0u && uk == TS_CANISTER_FLASH) ? 1.0f : 0.0f;
    tok[20] = (ally->he_charges > 0u || (ally->smoke_charges > 0u && uk == TS_CANISTER_HE)) ? 1.0f : 0.0f;
    if ((flags & TS_RULE_AMMO_CQB) != 0u) {
        uint8_t pw = (ally->primary_weapon < 3u) ? ally->primary_weapon : 0u;
        uint8_t pmag_cap = scaled_mag_for_weapon(&env->spec, pw);
        tok[21] = (ally->primary_reserve < pmag_cap) ? 1.0f : 0.0f;
    } else {
        tok[21] = 0.0f;
    }
    tok[22] = ((ally->comms_flags & TS_COMMS_FLAG_CHANNELING) != 0u) ? 1.0f : 0.0f;
    tok[23] = (ally->role == TS_ROLE_SMOKER) ? 1.0f : 0.0f;
}

/* Issue #1448: signed sin(theta_ally - theta_self) in f24 on visible and radio ally tokens (under TS_RULE_TEAM_COMMS). */
TS_HD static inline void ts_fill_ally_heading_sin(
    float *tok, float ally_cos, float ally_sin, float self_cos, float self_sin
) {
    tok[24] = ally_sin * self_cos - ally_cos * self_sin;
}

/* Team Communication RFC v7 K2: ENEMY_MEM extra fields f12 (HP), f13 (source: 0=own, 1=teammate), f16 (speed). */
TS_HD static inline void ts_fill_k2_mem_extras(const TSAgent *a, int k, float *tok) {
    tok[12] = (float)a->mem_enemy_hp_q8[k] * (1.0f / 255.0f);
    tok[13] = (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) ? 1.0f : 0.0f;
    tok[16] = (float)a->mem_enemy_spd_q8[k] * (1.0f / 255.0f);
}

/* Team Communication RFC v7 K6: nav_obs[28..31] per-site knowledge [A_state, A_age, B_state, B_age]. */
TS_HD static inline void ts_fill_k6_nav_obs(const TSEnv *env, const TSAgent *a, float *nav) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) {
        nav[28] = 0.0f;
        nav[29] = 0.0f;
        nav[30] = 0.0f;
        nav[31] = 0.0f;
        return;
    }
    nav[28] = (float)a->site_know_state[0] * (1.0f / 3.0f);
    nav[29] = (a->site_know_state[0] != TS_SITE_KNOW_UNKNOWN)
        ? clampf((float)a->site_know_age[0] * (1.0f / 200.0f), 0.0f, 1.0f) : 0.0f;
    nav[30] = (float)a->site_know_state[1] * (1.0f / 3.0f);
    nav[31] = (a->site_know_state[1] != TS_SITE_KNOW_UNKNOWN)
        ? clampf((float)a->site_know_age[1] * (1.0f / 200.0f), 0.0f, 1.0f) : 0.0f;
}

/* Per-agent callout mask row (shared by C99 compute_callout_mask_env and CUDA
 * k_batch_compute_callout_mask, which keeps 1 thread per (env, agent) slot to avoid
 * nvcc 12.8 UR loop-counter UISETP issues; see tactiswarm_core.cu). */
TS_HD static inline void ts_fill_callout_mask_row(
    const TSEnv *env,
    int agent_idx,
    uint8_t *row                   /* [TS_NUM_CALLOUT_ACTS] */
) {
    row[TS_CALLOUT_SILENT] = 1u;
    const int comms_on = ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) != 0u);
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    if (!comms_on || agent_idx < 0 || agent_idx >= n_agents || !env->agents[agent_idx].alive) {
        for (int c = 1; c < TS_NUM_CALLOUT_ACTS; ++c) {
            row[c] = 0u;
        }
        return;
    }
    for (int c = 1; c < TS_NUM_CALLOUT_ACTS; ++c) {
        row[c] = (uint8_t)ts_comms_build_call_candidate(
            env, agent_idx, (uint8_t)c, NULL, NULL, NULL, NULL, NULL, NULL
        );
    }
}

/* Per-agent self_obs[0..69] builder shared by C99 observe_env and CUDA observe_env_block.
 * Caller MUST pre-zero so[0..TS_SELF_OBS_DIM-1] (role and weapon one-hots write only the active index). */
TS_HD static inline void ts_fill_self_obs_agent(
    const TSEnv *env,
    const uint8_t *tiles,
    int agent_idx,
    const TSAgent *a,
    float ca,
    float sa,
    int lean_side,
    int blue_alive,
    int red_alive,
    float inv_map,
    float inv_ts,
    float inv_max_ticks,
    float fuse_norm,
    float ra2,
    float rb2,
    float *so                      /* [TS_SELF_OBS_DIM], pre-zeroed */
) {
    const uint32_t flags = env->spec.rule_flags;
    so[0] = a->x * inv_map;
    so[1] = a->y * inv_map;
    so[2] = a->vx * 0.1f;
    so[3] = a->vy * 0.1f;
    so[4] = ca;
    so[5] = sa;
    so[6] = a->hp / fmaxf(1.0f, a->max_hp);
    so[7] = a->stamina;
    so[8] = 1.0f;
    so[9] = (float)a->team;
    if (a->role < 3u) so[10 + a->role] = 1.0f;
    const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
    so[13] = (float)a->smoke_charges * 0.5f;
    so[14] = (float)a->fire_cd / fmaxf(1.0f, (float)w->fire_cd);
    so[15] = fminf(1.0f, (float)a->smoke_cd * 0.1f);
    so[16] = fminf(1.0f, (float)a->ping_cd * 0.05f);
    so[17] = (env->site_a_x - a->x) * inv_map;
    so[18] = (env->site_a_y - a->y) * inv_map;
    so[19] = env->site_a_prog;
    so[20] = (env->site_b_x - a->x) * inv_map;
    so[21] = (env->site_b_y - a->y) * inv_map;
    so[22] = env->site_b_prog;
    so[23] = (env->armed_site == 1u) ? 1.0f : 0.0f;
    so[24] = (env->armed_site == 2u) ? 1.0f : 0.0f;
    so[25] = env->defuse_prog;
    so[26] = fuse_norm;
    so[27] = (float)env->tick * inv_max_ticks;
    so[28] = (float)((a->team == 0u) ? blue_alive : red_alive) * inv_ts;
    so[29] = (float)((a->team == 0u) ? red_alive : blue_alive) * inv_ts;

    float dxa = a->x - env->site_a_x, dya = a->y - env->site_a_y;
    float dxb = a->x - env->site_b_x, dyb = a->y - env->site_b_y;
    so[30] = (dxa * dxa + dya * dya <= ra2) ? 1.0f : ((dxb * dxb + dyb * dyb <= rb2) ? -1.0f : 0.0f);
    so[31] = (float)a->last_act * 0.25f;
    so[32] = (a->max_ammo > 0u) ? ((float)a->ammo / (float)a->max_ammo) : 0.0f;
    so[33] = (a->max_reload > 0u) ? ((float)a->reload_cd / (float)a->max_reload) : 0.0f;
    so[34] = fminf(1.0f, a->spread_rad / TS_SPREAD_OBS_MAX);
    so[35] = a->suppression;
    /* Cycle-3 self observation slots [36..47] (M8 tri-state cover/lean in so[36]) */
    so[36] = compute_cover_obs(env, tiles, a, lean_side);
    so[37] = (a->vault_ticks > 0u) ? 1.0f : 0.0f;
    so[38] = a->armor * (1.0f / 60.0f);
    so[39] = a->has_helmet ? 1.0f : 0.0f;
    so[40] = (float)a->blind_ticks * (1.0f / (float)TS_BLIND_TICKS);
    so[41] = a->med_pool * (1.0f / TS_MED_POOL_INIT);
    so[42] = (a->healing_target >= 0) ? 1.0f : 0.0f;
    uint8_t obs_w = ((flags & TS_RULE_AMMO_CQB) != 0u) ? a->primary_weapon : a->weapon;
    if (obs_w < 3u) so[43 + obs_w] = 1.0f;
    so[46] = ts_util_kind_obs(ts_agent_util_kind(a->role, flags));
    float nearby_drop = 0.0f;
    if (env->has_active_drops) {
        const float pick_r2 = TS_DROP_PICKUP_RANGE * TS_DROP_PICKUP_RANGE;
        for (int d = 0; d < TS_MAX_DROPS; ++d) {
            const TSDroppedWeapon *dw = &env->drops[d];
            if (!dw->active || (dw->ammo == 0u && dw->reserve_ammo == 0u)) continue;
            float ddx = dw->x - a->x;
            float ddy = dw->y - a->y;
            if (ddx * ddx + ddy * ddy <= pick_r2) {
                nearby_drop = 1.0f;
                break;
            }
        }
    }
    so[47] = nearby_drop;
    /* Cycle-5 Breacher ballistic shield observation slots [48..49] */
    so[48] = (a->max_shield_hp > 0.0f) ? (a->shield_hp / a->max_shield_hp) : 0.0f;
    so[49] = a->shield_up ? 1.0f : 0.0f;
    /* Slice C2b self observation slots [50..55] (zero when TS_RULE_AMMO_CQB is off) */
    ts_fill_cqb_self_obs(env, a, so);
    ts_fill_dyn_self_obs(env, a, so);
    ts_fill_comms_self_obs(env, agent_idx, a, so);
    /* RFC #1561: Breacher HE charges (0.0 when TS_RULE_LEGACY_LOADOUT or !TS_RULE_HE_GRENADES). */
    so[69] = ((flags & TS_RULE_HE_GRENADES) != 0u && (flags & TS_RULE_LEGACY_LOADOUT) == 0u)
        ? ((float)a->he_charges * 0.5f) : 0.0f;
}

/* Privileged CTDE global state [0..127] builder shared by C99 observe_env and CUDA observe_env_block.
 * Caller MUST pre-zero global_state[0..TS_GLOBAL_STATE_DIM-1]. */
TS_HD static inline void ts_fill_global_state(
    const TSEnv *env,
    int n_agents,
    int ts,
    int blue_alive,
    int red_alive,
    int n_act_smokes,
    float inv_map,
    float inv_ts,
    float inv_max_ticks,
    float fuse_norm,
    float *global_state            /* [TS_GLOBAL_STATE_DIM], pre-zeroed */
) {
    global_state[0]  = (float)env->tick * inv_max_ticks;
    global_state[1]  = env->site_a_x * inv_map;
    global_state[2]  = env->site_a_y * inv_map;
    global_state[3]  = env->site_a_prog;
    global_state[4]  = env->site_b_x * inv_map;
    global_state[5]  = env->site_b_y * inv_map;
    global_state[6]  = env->site_b_prog;
    global_state[7]  = (env->armed_site == 1u) ? 1.0f : 0.0f;
    global_state[8]  = (env->armed_site == 2u) ? 1.0f : 0.0f;
    global_state[9]  = env->defuse_prog;
    global_state[10] = fuse_norm;
    global_state[11] = (float)blue_alive * inv_ts;
    global_state[12] = (float)red_alive * inv_ts;
    global_state[13] = (float)ts * (1.0f / (float)TS_MAX_PER_TEAM);
    global_state[14] = (float)n_act_smokes * (1.0f / (float)TS_MAX_SMOKES);
    global_state[15] = (float)env->tracer_count * (1.0f / (float)TS_MAX_TRACERS);

    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        int off = 16 + i * 4;
        global_state[off + 0] = a->x * inv_map;
        global_state[off + 1] = a->y * inv_map;
        global_state[off + 2] = a->alive ? (a->hp / fmaxf(1.0f, a->max_hp)) : 0.0f;
        global_state[off + 3] = a->alive ? ((a->team == 0u) ? 1.0f : -1.0f) : 0.0f;
    }

    fill_rule_card(&env->spec, &global_state[112], 1);
}

typedef struct TSObsRayHit {
    float best_d;
    float hit_type;
} TSObsRayHit;

/* Shared tile + smoke ray trace for observation rays; returns by value to avoid pointer out-param spills. */
TS_HD static inline TSObsRayHit ts_trace_obs_ray_env(
    const TSEnv *env,
    const uint8_t *tiles,
    const int *act_smokes,
    int n_act_smokes,
    float eye_x,
    float eye_y,
    float rdx,
    float rdy,
    float eff_vr
) {
    uint8_t ht = TS_TILE_EMPTY;
    float best_d = raycast_tiles(tiles, eye_x, eye_y, rdx, rdy, eff_vr, &ht, NULL, NULL);
    float hit_type = (ht == TS_TILE_WALL) ? 0.2f
                   : ((ht == TS_TILE_THIN_COVER) ? 0.4f
                   : ((ht == TS_TILE_DOOR) ? 0.5f : 0.0f));

    if ((env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) != 0u) {
        if (n_act_smokes > 0) {
            float ts_hit = ts_ray_smoke_cutoff_list(
                env, act_smokes, n_act_smokes, eye_x, eye_y, rdx, rdy,
                best_d, TS_SMOKE_CQB_VIS_RANGE, 0, NULL
            );
            if (ts_hit >= 0.0f &&
                (ts_hit < best_d || (ts_hit <= best_d + 1e-5f && ht == TS_TILE_EMPTY))) {
                best_d = ts_hit;
                hit_type = 0.6f;
            }
        }
    } else {
        for (int si = 0; si < n_act_smokes; ++si) {
            const TSSmoke *sm = &env->smokes[act_smokes[si]];
            float ts_hit = ray_circle_intersect(eye_x, eye_y, rdx, rdy, sm->x, sm->y, sm->radius, best_d, 1);
            if (ts_hit >= 0.0f && ts_hit < best_d) {
                best_d = ts_hit;
                hit_type = 0.6f;
            }
        }
    }
    TSObsRayHit res;
    res.best_d = best_d;
    res.hit_type = hit_type;
    return res;
}

/* Shared inner entity-token helpers (#1096 P1b). Outer n_alive / ts / n_act_* loops stay in
 * observe_env and observe_env_block so CUDA preserves __shared__ addressing & uniform registers. */
TS_HD static inline int ts_obs_ally_visible(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *a,
    const TSAgent *ally,
    float eye_x,
    float eye_y,
    float ally_ex,
    float ally_ey,
    float ca,
    float sa,
    float chf,
    float eff_vr2
) {
    float dx = ally_ex - eye_x;
    float dy = ally_ey - eye_y;
    float d2 = dx * dx + dy * dy;
    if (d2 > eff_vr2) return 0;
    if (d2 < 1e-6f) return 1;
    float inv_d = 1.0f / sqrtf(d2);
    if ((ca * dx + sa * dy) * inv_d < chf) return 0;
    return has_los_tiles_z(env, tiles, eye_x, eye_y, ts_agent_sight_z(a),
                           ally_ex, ally_ey, ts_agent_sight_z(ally), NULL, NULL);
}

TS_HD static inline int ts_obs_enemy_visible(
    const TSEnv *env,
    const uint8_t *tiles,
    const TSAgent *a,
    const TSAgent *en,
    float eye_x,
    float eye_y,
    float en_ex,
    float en_ey,
    float ca,
    float sa,
    float chf,
    float eff_vr,
    uint32_t flags
) {
    if (!en->alive) return 0;
    float dx = en_ex - eye_x;
    float dy = en_ey - eye_y;
    float d2 = dx * dx + dy * dy;
    const float spot_vr = ts_target_spot_range(env, a, en, eff_vr);
    if (d2 > spot_vr * spot_vr) return 0;
    if (d2 < 1e-6f) return 1;
    float inv_d = 1.0f / sqrtf(d2);
    if ((ca * dx + sa * dy) * inv_d < chf) return 0;
    int sm_blk = 0;
    int vis = has_los_tiles_z(env, tiles, eye_x, eye_y, ts_agent_sight_z(a),
                              en_ex, en_ey, ts_agent_sight_z(en), &sm_blk, NULL);
    if (!vis && (flags & TS_RULE_TACTICAL_REALISM) &&
        sm_blk && ts_get_muzzle_reveal(en) > 0u) {
        vis = 1;
    }
    if (!vis && ts_prone_muzzle_flash_visible(
            env, tiles, a, en, eye_x, eye_y, en_ex, en_ey)) {
        vis = 1;
    }
    return vis;
}

TS_HD static inline void ts_obs_push_he_warn_if_heard(
    const uint8_t *tiles,
    uint32_t flags,
    const TSAgent *a,
    const TSFlash *fl,
    float ca,
    float sa,
    float warn_r,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    if (!fl->active || fl->popped || fl->_pad != TS_CANISTER_HE) return;
    if (fl->ttl > TS_HE_WARN_TICKS && fl->bounces >= 2u) return;
    float eff_r = 0.0f;
    if (ts_acoustic_hear_check(
            tiles, flags, a->x, a->y, fl->x, fl->y,
            (uint8_t)TS_SOUND_HE_WARN, warn_r, &eff_r, NULL)) {
        push_token(
            tok_base, msk_base, tok_cnt, TS_TOK_SOUND,
            a->x, a->y, ca, sa, fl->x, fl->y,
            eff_r * (1.0f / 30.0f),
            fl->vx * 0.1f, fl->vy * 0.1f,
            (float)TS_SOUND_HE_WARN * 0.5f,
            (float)fl->ttl / (float)TS_HE_FUSE_TICKS
        );
    }
}

TS_HD static inline void ts_obs_push_enemy_mem_if_valid(
    const TSAgent *a,
    int k,
    float ca,
    float sa,
    uint16_t obs_mem_max,
    int blinded,
    float blind_r2,
    int with_k2_extras,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    if (a->mem_enemy_age[k] >= obs_mem_max) return;
    if (blinded) {
        float mdx = a->mem_enemy_x[k] - a->x;
        float mdy = a->mem_enemy_y[k] - a->y;
        if (mdx * mdx + mdy * mdy > blind_r2) return;
    }
    int slot_idx = *tok_cnt;
    push_token(
        tok_base, msk_base, tok_cnt, TS_TOK_ENEMY_MEM,
        a->x, a->y, ca, sa, a->mem_enemy_x[k], a->mem_enemy_y[k],
        0.5f, 0.0f, 0.0f, 0.0f,
        (float)a->mem_enemy_age[k] / (float)obs_mem_max
    );
    if (with_k2_extras && *tok_cnt > slot_idx) {
        ts_fill_k2_mem_extras(a, k, &tok_base[slot_idx * TS_TOKEN_DIM]);
    }
}

TS_HD static inline void ts_obs_push_smoke_if_near(
    const TSAgent *a,
    const TSSmoke *sm,
    float ca,
    float sa,
    float eff_vr,
    float sm_max_ttl,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    float dx = sm->x - a->x;
    float dy = sm->y - a->y;
    float lim = eff_vr + sm->radius;
    if (dx * dx + dy * dy <= lim * lim) {
        push_token(
            tok_base, msk_base, tok_cnt, TS_TOK_SMOKE,
            a->x, a->y, ca, sa, sm->x, sm->y,
            sm->radius * 0.1f, 0.0f, 0.0f,
            (float)sm->ttl / sm_max_ttl,
            (sm->team == a->team) ? 1.0f : -1.0f
        );
    }
}

TS_HD static inline void ts_obs_push_ping_if_team(
    const TSAgent *a,
    const TSPing *pg,
    float ca,
    float sa,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    if (pg->team != a->team) return;
    push_token(
        tok_base, msk_base, tok_cnt, TS_TOK_PING,
        a->x, a->y, ca, sa, pg->x, pg->y,
        TS_TOK_PING_MANUAL, 0.0f, 0.0f, 0.0f,
        (float)pg->ttl * (1.0f / 80.0f)
    );
}

/* Honest directional hit indicator (unit vector toward incoming damage/shield hit, fixed 4m proxy, f11=0.20). */
TS_HD static inline void ts_obs_push_hit_dir_if_active(
    const TSAgent *a,
    float ca,
    float sa,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    if (a->last_hit_ttl == 0u) return;
    float ang = (float)a->last_hit_angle_q8 * ((2.0f * TS_PI) / 256.0f);
    float tx = a->x + ts_cosf(ang) * 4.0f;
    float ty = a->y + ts_sinf(ang) * 4.0f;
    push_token(
        tok_base, msk_base, tok_cnt, TS_TOK_PING,
        a->x, a->y, ca, sa, tx, ty,
        TS_TOK_PING_HIT_DIR, 0.0f, 0.0f, 0.0f,
        (float)a->last_hit_ttl * (1.0f / (float)TS_HIT_DIR_TTL)
    );
}

/* Honest fallen-teammate alert at dead ally's (x, y) only (never killer position, f11=0.10). */
TS_HD static inline void ts_obs_push_ally_down_alerts(
    const TSEnv *env,
    uint32_t flags,
    const TSAgent *a,
    int ts,
    float ca,
    float sa,
    int blinded,
    float blind_r2,
    const int *act_pings,
    int n_act_pings,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    const int team_base = (a->team == 0u) ? 0 : ts;
    for (int k = 0; k < ts && *tok_cnt < TS_MAX_TOKENS; ++k) {
        const TSAgent *ally = &env->agents[team_base + k];
        if (ally->alive || ally->death_alert_ttl == 0u || ally->team != a->team) continue;
        float dx = ally->x - a->x;
        float dy = ally->y - a->y;
        float d2 = dx * dx + dy * dy;
        if (blinded && d2 > blind_r2) continue;
        /* Check radio rules first to skip raytrace when radio already grants the alert;
         * under blackout/out-of-range, require <= 8 m AND clear wall/door/thin-cover/low-cover/smoke LOS. */
        int ok = 0;
        if (!(flags & TS_RULE_COMMS_BLACKOUT)) {
            if (flags & TS_RULE_PROXIMITY_RADIO) {
                ok = (d2 <= env->spec.radio_range * env->spec.radio_range);
                if (!ok) {
                    for (int pi = 0; pi < n_act_pings; ++pi) {
                        const TSPing *pg = &env->pings[act_pings[pi]];
                        if (pg->team != a->team) continue;
                        float px = pg->x - ally->x;
                        float py = pg->y - ally->y;
                        if (px * px + py * py <= 36.0f) {
                            ok = 1;
                            break;
                        }
                    }
                }
            } else {
                ok = 1;
            }
        }
        if (!ok && d2 <= 64.0f) {
            ok = has_los_z(env, a->x, a->y, ts_agent_sight_z(a), ally->x, ally->y, TS_SIGHT_Z_STAND, NULL, NULL);
        }
        if (!ok) continue;
        push_token(
            tok_base, msk_base, tok_cnt, TS_TOK_PING,
            a->x, a->y, ca, sa, ally->x, ally->y,
            TS_TOK_PING_ALLY_DOWN, 0.0f, 0.0f, 0.0f,
            (float)ally->death_alert_ttl * (1.0f / (float)TS_DEATH_ALERT_TTL)
        );
    }
}

TS_HD static inline void ts_obs_push_sound_if_heard(
    const uint8_t *tiles,
    uint32_t flags,
    const TSAgent *a,
    const TSSound *sn,
    float hear_r,
    float ca,
    float sa,
    float *tok_base,
    uint8_t *msk_base,
    int *tok_cnt
) {
    float eff_r = 0.0f;
    if (ts_acoustic_hear_check(
            tiles, flags, a->x, a->y, sn->x, sn->y,
            sn->kind, hear_r, &eff_r, NULL)) {
        push_token(
            tok_base, msk_base, tok_cnt, TS_TOK_SOUND,
            a->x, a->y, ca, sa, sn->x, sn->y,
            eff_r * (1.0f / 30.0f), 0.0f, 0.0f,
            (float)sn->kind * 0.5f,
            (float)sn->ttl * (1.0f / 16.0f)
        );
    }
}

/* Team Communication RFC v7 Slice K5: callout mask builder called only from C99
 * (keeps an outer agent loop; CUDA calls ts_fill_callout_mask_row directly from its
 * 1-thread-per-(env, agent) kernel to avoid nvcc 12.8 UR loop-counter UISETP regressions).
 * When TS_RULE_TEAM_COMMS is off (or agent is dead/inactive), emits all-silent [1, 0, ..., 0]. */
TS_HD static void compute_callout_mask_env(
    const TSEnv *env,
    uint8_t *out_callout_mask      /* [TS_MAX_AGENTS, TS_NUM_CALLOUT_ACTS] */
) {
    if (!out_callout_mask) return;
    for (int i = 0; i < TS_MAX_AGENTS; ++i) {
        ts_fill_callout_mask_row(env, i, &out_callout_mask[(size_t)i * TS_NUM_CALLOUT_ACTS]);
    }
}

#ifndef TS_CUDA_CORE_ONLY
static void observe_env(
    const TSEnv *env,
    float *self_obs,        /* [TS_MAX_AGENTS, TS_SELF_OBS_DIM] */
    float *ray_obs,         /* [TS_MAX_AGENTS, TS_NUM_RAYS, TS_RAY_FEAT_DIM] */
    float *tokens,          /* [TS_MAX_AGENTS, TS_MAX_TOKENS, TS_TOKEN_DIM] */
    uint8_t *token_mask,    /* [TS_MAX_AGENTS, TS_MAX_TOKENS] */
    float *rule_card,       /* [TS_RULE_CARD_DIM] */
    float *global_state     /* [TS_GLOBAL_STATE_DIM] */
) {
    const int n_agents = (int)env->n_agents;
    const int ts = (int)env->spec.team_size;
    const uint32_t flags = env->spec.rule_flags;

    memset(self_obs, 0, sizeof(float) * TS_MAX_AGENTS * TS_SELF_OBS_DIM);
    memset(ray_obs, 0, sizeof(float) * TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM);
    memset(tokens, 0, sizeof(float) * (size_t)n_agents * TS_MAX_TOKENS * TS_TOKEN_DIM);
    memset(token_mask, 0, sizeof(uint8_t) * TS_MAX_AGENTS * TS_MAX_TOKENS);
    memset(global_state, 0, sizeof(float) * TS_GLOBAL_STATE_DIM);

    fill_rule_card(&env->spec, rule_card, 0);

    int blue_alive = 0, red_alive = 0;
    float a_cos[TS_MAX_AGENTS];
    float a_sin[TS_MAX_AGENTS];
    float a_chf[TS_MAX_AGENTS];
    float a_eye_x[TS_MAX_AGENTS];
    float a_eye_y[TS_MAX_AGENTS];
    int a_lean[TS_MAX_AGENTS];
    int alive_ids[TS_MAX_AGENTS];
    int n_alive = 0;

    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (a->alive) {
            if (a->team == 0u) blue_alive++;
            else red_alive++;
            a_cos[i] = ts_cosf(a->aim_rad);
            a_sin[i] = ts_sinf(a->aim_rad);
            float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
            a_chf[i] = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
            compute_lean_pose_agent(env, env->tiles, a, &a_eye_x[i], &a_eye_y[i], &a_lean[i]);
            alive_ids[n_alive++] = i;
        }
    }

    int act_smokes[TS_MAX_SMOKES];
    int n_act_smokes = 0;
    for (int s = 0; s < TS_MAX_SMOKES; ++s) {
        if (env->smokes[s].active) act_smokes[n_act_smokes++] = s;
    }

    int act_sounds[TS_MAX_SOUNDS];
    int n_act_sounds = 0;
    for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
        if (env->sounds[s].active) act_sounds[n_act_sounds++] = s;
    }

    int act_pings[TS_MAX_PINGS];
    int n_act_pings = 0;
    for (int p = 0; p < TS_MAX_PINGS; ++p) {
        if (env->pings[p].active) act_pings[n_act_pings++] = p;
    }

    const float inv_map = 1.0f / 64.0f;
    const float vr = env->spec.vision_range;
    const float inv_vr = 1.0f / fmaxf(1.0f, vr);
    const float inv_ts = 1.0f / (float)ts;
    const float inv_max_ticks = 1.0f / (float)env->spec.max_ticks;
    const float fuse_norm = (env->armed_site != 0u && env->spec.plant_fuse_ticks > 0u)
        ? ((float)env->fuse_remaining / (float)env->spec.plant_fuse_ticks)
        : 0.0f;
    const float ra2 = env->site_a_r * env->site_a_r;
    const float rb2 = env->site_b_r * env->site_b_r;

    for (int ai = 0; ai < n_alive; ++ai) {
        int i = alive_ids[ai];
        const TSAgent *a = &env->agents[i];

        float *so = &self_obs[i * TS_SELF_OBS_DIM];
        float ca = a_cos[i];
        float sa = a_sin[i];

        ts_fill_self_obs_agent(
            env, env->tiles, i, a, ca, sa, a_lean[i], blue_alive, red_alive,
            inv_map, inv_ts, inv_max_ticks, fuse_norm, ra2, rb2, so
        );

        /* Shared effective vision range (M2 slew blur + blindness clamp to 3.0 m) */
        const int blinded = (a->blind_ticks > 0u);
        const float eff_vr = compute_eff_vision_range(env, a);
        const float eff_vr2 = eff_vr * eff_vr;
        const float bvr = ts_blind_vision_range(env, a);
        const float blind_r2 = bvr * bvr;

        /* Pre-filter candidate agents within eff_vr + agent radius for the 24-ray fan */
        const float eye_x = a_eye_x[i];
        const float eye_y = a_eye_y[i];
        int cand_agents[TS_MAX_AGENTS];
        int n_cand_agents = 0;
        for (int aj = 0; aj < n_alive; ++aj) {
            int j = alive_ids[aj];
            if (j == i) continue;
            const TSAgent *other = &env->agents[j];
            const float spot_vr = ts_target_spot_range(env, a, other, eff_vr);
            const float lim_j = (spot_vr < eff_vr) ? spot_vr : (eff_vr + TS_AGENT_RADIUS);
            float dx = a_eye_x[j] - eye_x;
            float dy = a_eye_y[j] - eye_y;
            if (dx * dx + dy * dy <= lim_j * lim_j &&
                !low_cover_occludes_z(env->tiles, eye_x, eye_y, ts_agent_sight_z(a),
                                      a_eye_x[j], a_eye_y[j], ts_agent_sight_z(other))) {
                cand_agents[n_cand_agents++] = j; /* hidden under sandbags or prone-concealed beyond spot_vr */
            }
        }

        /* 24-ray DDA + smoke + agent fan (fast rotation recurrence: 2 trig calls instead of 48) */
        float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
        float fov_rad = clampf(fov_deg, 10.0f, 360.0f) * TS_DEG2RAD;
        float start_ang = a->aim_rad - 0.5f * fov_rad;
        float step_ang = fov_rad / (float)(TS_NUM_RAYS - 1);
        float rdx = ts_cosf(start_ang);
        float rdy = ts_sinf(start_ang);
        float step_c = ts_cosf(step_ang);
        float step_s = ts_sinf(step_ang);
        float *ro = &ray_obs[i * TS_NUM_RAYS * TS_RAY_FEAT_DIM];

        for (int r = 0; r < TS_NUM_RAYS; ++r) {
            TSObsRayHit rhit = ts_trace_obs_ray_env(
                env, env->tiles, act_smokes, n_act_smokes, eye_x, eye_y, rdx, rdy, eff_vr
            );
            float best_d = rhit.best_d;
            float hit_type = rhit.hit_type;

            for (int ci = 0; ci < n_cand_agents; ++ci) {
                int j = cand_agents[ci];
                float ta = ray_circle_intersect(
                    eye_x, eye_y, rdx, rdy, a_eye_x[j], a_eye_y[j], TS_AGENT_RADIUS, best_d, 0
                );
                if (ta >= 0.0f && ta < best_d) {
                    best_d = ta;
                    hit_type = (env->agents[j].team == a->team) ? 0.8f : 1.0f;
                }
            }

            ro[r * TS_RAY_FEAT_DIM + 0] = best_d * inv_vr;
            ro[r * TS_RAY_FEAT_DIM + 1] = hit_type;

            float nrdx = rdx * step_c - rdy * step_s;
            float nrdy = rdx * step_s + rdy * step_c;
            rdx = nrdx;
            rdy = nrdy;
        }

        /* Honest-view permutation-invariant entity tokens */
        float *tok_base = &tokens[i * TS_MAX_TOKENS * TS_TOKEN_DIM];
        uint8_t *msk_base = &token_mask[i * TS_MAX_TOKENS];
        int tok_cnt = 0;

        /* 1. Allies (direct LOS or radio, respecting COMMS_BLACKOUT, PROXIMITY_RADIO & blindness) */
        for (int aj = 0; aj < n_alive; ++aj) {
            int j = alive_ids[aj];
            if (j == i) continue;
            const TSAgent *ally = &env->agents[j];
            if (ally->team != a->team) continue;

            int visible = ts_obs_ally_visible(
                env, env->tiles, a, ally, eye_x, eye_y, a_eye_x[j], a_eye_y[j], ca, sa, a_chf[i], eff_vr2
            );

            if (visible) {
                int slot_idx = tok_cnt;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_ALLY,
                    eye_x, eye_y, ca, sa, a_eye_x[j], a_eye_y[j],
                    ally->hp / fmaxf(1.0f, ally->max_hp),
                    ally->vx * 0.1f, ally->vy * 0.1f,
                    a_cos[j] * ca + a_sin[j] * sa, ally->suppression
                );
                if ((flags & TS_RULE_TEAM_COMMS) && tok_cnt > slot_idx) {
                    float *ally_tok = &tok_base[slot_idx * TS_TOKEN_DIM];
                    ts_fill_k3_ally_extras(env, ally, ally_tok);
                    ts_fill_ally_heading_sin(ally_tok, a_cos[j], a_sin[j], ca, sa);
                }
            } else if (!(flags & TS_RULE_COMMS_BLACKOUT)) {
                float rdx_a = ally->radio_x - a->x;
                float rdy_a = ally->radio_y - a->y;
                float rd2 = rdx_a * rdx_a + rdy_a * rdy_a;
                if (blinded && rd2 > blind_r2) continue;
                int radio_ok = 1;
                if (flags & TS_RULE_PROXIMITY_RADIO) {
                    radio_ok = (rd2 <= env->spec.radio_range * env->spec.radio_range);
                    if (!radio_ok) {
                        for (int pi = 0; pi < n_act_pings; ++pi) {
                            const TSPing *pg = &env->pings[act_pings[pi]];
                            if (pg->team != a->team) continue;
                            float px = pg->x - ally->x;
                            float py = pg->y - ally->y;
                            if (px * px + py * py <= 36.0f) {
                                radio_ok = 1;
                                break;
                            }
                        }
                    }
                }
                if (radio_ok) {
                    int slot_idx = tok_cnt;
                    float radio_f14 = (flags & TS_RULE_TEAM_COMMS)
                        ? (a_cos[j] * ca + a_sin[j] * sa) : 0.0f;
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ALLY,
                        a->x, a->y, ca, sa, ally->radio_x, ally->radio_y,
                        ally->hp / fmaxf(1.0f, ally->max_hp),
                        0.0f, 0.0f, radio_f14, ally->suppression
                    );
                    if ((flags & TS_RULE_TEAM_COMMS) && tok_cnt > slot_idx) {
                        float *ally_tok = &tok_base[slot_idx * TS_TOKEN_DIM];
                        ts_fill_k3_ally_extras(env, ally, ally_tok);
                        ts_fill_ally_heading_sin(ally_tok, a_cos[j], a_sin[j], ca, sa);
                    }
                }
            }
        }

        /* 2. Enemies, HE warnings, calls, smokes, sounds & pings */
        const uint16_t obs_mem_max = (flags & TS_RULE_TACTICAL_REALISM)
            ? (uint16_t)TS_MEM_MAX_AGE_REALISM
            : (uint16_t)TS_MEM_MAX_AGE;
        const float sm_max_ttl = fmaxf(1.0f, (float)(env->spec.smoke_duration_s * TS_POLICY_HZ));
        int enemy_base = (a->team == 0u) ? ts : 0;

        if ((flags & TS_RULE_TEAM_COMMS) != 0u) {
            /* RFC Team Communication v7 §6.6 explicit token priority order (11 tiers with 3b):
             * 1. Allies (done above)
             * 2. Live HE warnings
             * 3. Visible enemies
             * 3b. Incoming-hit direction (f11=0.20) + fallen-teammate alert (f11=0.10)
             * 4. Standing command + newest 3 calls
             * 5. Own memory
             * 6. Teammate memory
             * 7. Smokes
             * 8. Other calls (3..5)
             * 9. Pings
             * 10. Heard sounds (bomb beep, voice sounds, regular sounds with 0.7x dulling) */
            if (flags & TS_RULE_HE_GRENADES) {
                const float warn_r = TS_HE_WARN_RADIUS * env->spec.sound_range_mult;
                for (int f = 0; f < TS_MAX_FLASHES; ++f) {
                    ts_obs_push_he_warn_if_heard(
                        env->tiles, flags, a, &env->flashes[f], ca, sa, warn_r, tok_base, msk_base, &tok_cnt
                    );
                }
            }

            uint16_t vis_k_mask = 0u;
            for (int k = 0; k < ts; ++k) {
                int j = enemy_base + k;
                const TSAgent *en = &env->agents[j];
                int visible = ts_obs_enemy_visible(
                    env, env->tiles, a, en, eye_x, eye_y, a_eye_x[j], a_eye_y[j], ca, sa, a_chf[i], eff_vr, flags
                );
                if (visible) {
                    vis_k_mask |= (uint16_t)(1u << (uint32_t)k);
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_VIS,
                        eye_x, eye_y, ca, sa, a_eye_x[j], a_eye_y[j],
                        en->hp / fmaxf(1.0f, en->max_hp),
                        en->vx * 0.1f, en->vy * 0.1f,
                        a_cos[j] * ca + a_sin[j] * sa, en->suppression
                    );
                }
            }

            /* 3b. Honest incoming-hit directional cue (f11=0.20) & fallen-teammate alert (f11=0.10) */
            ts_obs_push_hit_dir_if_active(a, ca, sa, tok_base, msk_base, &tok_cnt);
            ts_obs_push_ally_down_alerts(
                env, flags, a, ts, ca, sa, blinded, blind_r2, act_pings, n_act_pings, tok_base, msk_base, &tok_cnt
            );

            /* 4. Standing command + newest 3 received calls */
            const TSCallPayload *sc = &env->comms.standing_cmd[a->team & 1u];
            if (sc->kind != 0u) {
                ts_comms_push_call_token(tok_base, msk_base, &tok_cnt, a, ca, sa, sc);
            }
            int rx_n = (int)env->comms.rx_call_count[i];
            if (rx_n > TS_VOICE_MAX_RX_CALLS) rx_n = TS_VOICE_MAX_RX_CALLS;
            int top_rx = (rx_n < 3) ? rx_n : 3;
            for (int r = 0; r < top_rx; ++r) {
                ts_comms_push_call_token(tok_base, msk_base, &tok_cnt, a, ca, sa, &env->comms.rx_calls[i][r]);
            }

            /* 5. Own enemy memory (src == 0) */
            for (int k = 0; k < ts; ++k) {
                if ((vis_k_mask & (1u << (uint32_t)k)) != 0u) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) continue;
                ts_obs_push_enemy_mem_if_valid(
                    a, k, ca, sa, obs_mem_max, blinded, blind_r2, 1, tok_base, msk_base, &tok_cnt
                );
            }

            /* 6. Teammate shared enemy memory (src == 1) */
            for (int k = 0; k < ts; ++k) {
                if ((vis_k_mask & (1u << (uint32_t)k)) != 0u) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) == 0u) continue;
                ts_obs_push_enemy_mem_if_valid(
                    a, k, ca, sa, obs_mem_max, blinded, blind_r2, 1, tok_base, msk_base, &tok_cnt
                );
            }

            /* 7. Nearby active smokes */
            for (int si = 0; si < n_act_smokes; ++si) {
                ts_obs_push_smoke_if_near(
                    a, &env->smokes[act_smokes[si]], ca, sa, eff_vr, sm_max_ttl, tok_base, msk_base, &tok_cnt
                );
            }

            /* 8. Other received calls (3..5) */
            for (int r = 3; r < rx_n; ++r) {
                ts_comms_push_call_token(tok_base, msk_base, &tok_cnt, a, ca, sa, &env->comms.rx_calls[i][r]);
            }

            /* 9. Team pings (f11 = 1.0f) */
            for (int pi = 0; pi < n_act_pings; ++pi) {
                ts_obs_push_ping_if_team(a, &env->pings[act_pings[pi]], ca, sa, tok_base, msk_base, &tok_cnt);
            }

            /* 10. Heard sound rings (bomb beep, voice sounds, regular sounds with 0.7x traffic dulling) */
            if (env->bomb_beep_sound.active) {
                ts_obs_push_sound_if_heard(
                    env->tiles, flags, a, &env->bomb_beep_sound, env->bomb_beep_sound.radius,
                    ca, sa, tok_base, msk_base, &tok_cnt
                );
            }
            for (int tm = 0; tm < 2; ++tm) {
                const TSSound *vs = &env->comms.voice_sounds[tm];
                if (!vs->active || vs->owner == (uint8_t)i) continue;
                ts_obs_push_sound_if_heard(
                    env->tiles, flags, a, vs, vs->radius, ca, sa, tok_base, msk_base, &tok_cnt
                );
            }
            for (int si = 0; si < n_act_sounds && tok_cnt < TS_MAX_TOKENS; ++si) {
                const TSSound *sn = &env->sounds[act_sounds[si]];
                if (ts_sound_is_self_filtered(sn->kind) && sn->owner == (uint8_t)i) continue;
                float hr = ts_agent_hear_radius(env, i, sn->kind, sn->radius);
                ts_obs_push_sound_if_heard(
                    env->tiles, flags, a, sn, hr, ca, sa, tok_base, msk_base, &tok_cnt
                );
            }
        } else {
            /* Pre-comms emission order when TS_RULE_TEAM_COMMS is OFF (plus hit-dir/ally-down after he_warn) */
            for (int k = 0; k < ts; ++k) {
                int j = enemy_base + k;
                const TSAgent *en = &env->agents[j];
                int visible = ts_obs_enemy_visible(
                    env, env->tiles, a, en, eye_x, eye_y, a_eye_x[j], a_eye_y[j], ca, sa, a_chf[i], eff_vr, flags
                );

                if (visible) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_VIS,
                        eye_x, eye_y, ca, sa, a_eye_x[j], a_eye_y[j],
                        en->hp / fmaxf(1.0f, en->max_hp),
                        en->vx * 0.1f, en->vy * 0.1f,
                        a_cos[j] * ca + a_sin[j] * sa, en->suppression
                    );
                } else {
                    ts_obs_push_enemy_mem_if_valid(
                        a, k, ca, sa, obs_mem_max, blinded, blind_r2, 0, tok_base, msk_base, &tok_cnt
                    );
                }
            }

            if (flags & TS_RULE_HE_GRENADES) {
                const float warn_r = TS_HE_WARN_RADIUS * env->spec.sound_range_mult;
                for (int f = 0; f < TS_MAX_FLASHES; ++f) {
                    ts_obs_push_he_warn_if_heard(
                        env->tiles, flags, a, &env->flashes[f], ca, sa, warn_r, tok_base, msk_base, &tok_cnt
                    );
                }
            }

            ts_obs_push_hit_dir_if_active(a, ca, sa, tok_base, msk_base, &tok_cnt);
            ts_obs_push_ally_down_alerts(
                env, flags, a, ts, ca, sa, blinded, blind_r2, act_pings, n_act_pings, tok_base, msk_base, &tok_cnt
            );

            for (int si = 0; si < n_act_smokes; ++si) {
                ts_obs_push_smoke_if_near(
                    a, &env->smokes[act_smokes[si]], ca, sa, eff_vr, sm_max_ttl, tok_base, msk_base, &tok_cnt
                );
            }

            for (int si = 0; si < n_act_sounds && tok_cnt < TS_MAX_TOKENS; ++si) {
                const TSSound *sn = &env->sounds[act_sounds[si]];
                if (ts_sound_is_self_filtered(sn->kind) && sn->owner == (uint8_t)i) continue;
                ts_obs_push_sound_if_heard(
                    env->tiles, flags, a, sn, sn->radius, ca, sa, tok_base, msk_base, &tok_cnt
                );
            }

            for (int pi = 0; pi < n_act_pings; ++pi) {
                ts_obs_push_ping_if_team(a, &env->pings[act_pings[pi]], ca, sa, tok_base, msk_base, &tok_cnt);
            }
        }
    }

    /* Privileged CTDE global state (128 floats: 16 match + 96 agents + 16 true rule card) */
    ts_fill_global_state(
        env, n_agents, ts, blue_alive, red_alive, n_act_smokes,
        inv_map, inv_ts, inv_max_ticks, fuse_norm, global_state
    );
}

#endif /* !TS_CUDA_CORE_ONLY */
