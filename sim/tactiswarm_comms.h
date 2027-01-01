/* ============================================================================
 * TactiSwarm 2D — Team Communication RFC v7 Slices K4 & K5
 * (Half-Duplex Team Voice Net + 19 Structured Callouts)
 *
 * Included by sim/tactiswarm_core.c inside the shared TS_HD section so both
 * C99 (libtactiswarm.so) and CUDA (libtactiswarm_cuda.so) run bit-exact
 * identical voice-net arbitration, speaker-held masks, anchors, routing,
 * hearing dulling, and call-token emission.
 * ============================================================================ */

#ifndef TACTISWARM_COMMS_H
#define TACTISWARM_COMMS_H

/* 30-degree half-cone cosine for callout anchor snapping (RFC §6.6) */
#define TS_VOICE_SNAP_COS 0.8660254f

TS_HD static inline int ts_comms_agent_slot(const TSEnv *env, int agent_idx) {
    const int ts = (int)env->spec.team_size;
    return (agent_idx < ts) ? agent_idx : (agent_idx - ts);
}

TS_HD static inline int ts_comms_agent_net_id(const TSEnv *env, int agent_idx) {
    const int ts = (int)env->spec.team_size;
    const int team = (agent_idx < ts) ? 0 : 1;
    const int slot = (team == 0) ? agent_idx : (agent_idx - ts);
    return team * 2 + ((slot >= 6) ? 1 : 0);
}

TS_HD static inline float ts_comms_round_anchor_dim(float coord, int max_dim) {
    float c = floorf(coord / TS_VOICE_ANCHOR_CELL) * TS_VOICE_ANCHOR_CELL + 0.5f * TS_VOICE_ANCHOR_CELL;
    return clampf(c, 2.0f, (float)max_dim - 2.0f);
}

TS_HD static inline float ts_comms_round_anchor(float coord, int is_y) {
    return ts_comms_round_anchor_dim(coord, is_y ? TS_MAP_H : TS_MAP_W);
}

TS_HD static inline uint16_t ts_comms_subject_key(uint8_t kind, float ax, float ay, uint8_t payload) {
    switch (kind) {
        case TS_CALLOUT_BOMB:
        case TS_CALLOUT_NOT_HERE:
        case TS_CALLOUT_ROTATE:
            return (uint16_t)payload;
        case TS_CALLOUT_HOLD:
        case TS_CALLOUT_FALL_BACK:
        case TS_CALLOUT_REGROUP:
        case TS_CALLOUT_NEED_HEAL:
        case TS_CALLOUT_COVER_ME:
        case TS_CALLOUT_YES:
        case TS_CALLOUT_NO:
            return 0u;
        default: {
            int cx = (int)floorf(ax / TS_VOICE_ANCHOR_CELL);
            int cy = (int)floorf(ay / TS_VOICE_ANCHOR_CELL);
            const int max_cx = (TS_MAP_W / 4) - 1;
            const int max_cy = (TS_MAP_H / 4) - 1;
            if (cx < 0) cx = 0; else if (cx > max_cx) cx = max_cx;
            if (cy < 0) cy = 0; else if (cy > max_cy) cy = max_cy;
            return (uint16_t)(((uint32_t)cx << 8) | (uint32_t)cy);
        }
    }
}

TS_HD static inline int ts_comms_is_info_call(uint8_t kind) {
    return (kind == TS_CALLOUT_CONTACT || kind == TS_CALLOUT_HEARD ||
            kind == TS_CALLOUT_ENEMY_DOWN || kind == TS_CALLOUT_CLEAR ||
            kind == TS_CALLOUT_BOMB || kind == TS_CALLOUT_NOT_HERE);
}

TS_HD static inline int ts_comms_is_command_call(uint8_t kind) {
    return (kind == TS_CALLOUT_GO || kind == TS_CALLOUT_HOLD ||
            kind == TS_CALLOUT_FALL_BACK || kind == TS_CALLOUT_ROTATE ||
            kind == TS_CALLOUT_REGROUP);
}

TS_HD static inline int ts_comms_is_request_call(uint8_t kind) {
    return (kind == TS_CALLOUT_NEED_HEAL || kind == TS_CALLOUT_NEED_SMOKE ||
            kind == TS_CALLOUT_NEED_FLASH || kind == TS_CALLOUT_COVER_ME);
}

TS_HD static inline int ts_comms_is_site_call(uint8_t kind) {
    return (kind == TS_CALLOUT_BOMB || kind == TS_CALLOUT_NOT_HERE || kind == TS_CALLOUT_ROTATE);
}

/* Shared helper: true iff agent_idx is currently talking or actively receiving a voice transmission.
 * Used for 0.7x hearing dulling on footsteps (kind 0) and reloads (kind 3) across C99, CUDA, audio & K6. */
TS_HD static inline int ts_agent_voice_traffic_active(const TSEnv *env, int agent_idx) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) return 0;
    if (agent_idx < 0 || agent_idx >= (int)env->n_agents) return 0;
    const TSAgent *a = &env->agents[agent_idx];
    if (!a->alive) return 0;
    const int net_id = ts_comms_agent_net_id(env, agent_idx);
    const TSVoiceNet *net = &env->comms.nets[net_id];
    if (!net->tx_active) return 0;
    if (net->tx_speaker == (uint8_t)agent_idx) return 1;
    const uint32_t flags = env->spec.rule_flags;
    float dx = net->active_call.sender_x - a->x;
    float dy = net->active_call.sender_y - a->y;
    float d2 = dx * dx + dy * dy;
    if (d2 <= TS_VOICE_DIRECT_RANGE * TS_VOICE_DIRECT_RANGE &&
        has_los_z(env, a->x, a->y, ts_agent_sight_z(a),
                  net->active_call.sender_x, net->active_call.sender_y, TS_SIGHT_Z_STAND, NULL, NULL)) {
        return 1;
    }
    if ((flags & TS_RULE_COMMS_BLACKOUT) != 0u) return 0;
    if ((flags & TS_RULE_PROXIMITY_RADIO) != 0u) {
        float rr = env->spec.radio_range;
        return (d2 <= rr * rr) ? 1 : 0;
    }
    return 1;
}

TS_HD static inline float ts_agent_hear_radius(
    const TSEnv *env, int agent_idx, uint8_t sound_kind, float base_radius
) {
    if ((sound_kind == 0u || sound_kind == 3u) && ts_agent_voice_traffic_active(env, agent_idx)) {
        return base_radius * TS_VOICE_HEAR_DULL_MULT;
    }
    return base_radius;
}

TS_HD static inline void ts_comms_log_event(
    TSEnv *env,
    uint8_t speaker,
    uint8_t team,
    uint8_t kind,
    uint8_t outcome,
    uint8_t payload,
    uint8_t flags,
    uint8_t addressee,
    uint8_t net_id,
    float anchor_x,
    float anchor_y,
    uint32_t receiver_mask
) {
    if (env->comms.event_count >= TS_MAX_COMMS_EVENTS) {
        env->comms.event_overflow = 1u;
        return;
    }
    TSCommsEvent *ev = &env->comms.events[env->comms.event_count++];
    ev->anchor_x = anchor_x;
    ev->anchor_y = anchor_y;
    ev->receiver_mask = receiver_mask;
    ev->tick = env->tick;
    ev->speaker = speaker;
    ev->team = team;
    ev->kind = kind;
    ev->outcome = outcome;
    ev->payload = payload;
    ev->flags = flags;
    ev->addressee = addressee;
    ev->net_id = net_id;
    ev->_pad[0] = 0u;
    ev->_pad[1] = 0u;
}

TS_HD static inline void ts_comms_reset_state(TSEnv *env, int preserve_human_masks) {
    uint32_t keep_h = preserve_human_masks ? env->comms.human_seat_mask : 0u;
    uint32_t keep_o = preserve_human_masks ? env->comms.human_caller_optin_mask : 0u;
    memset(&env->comms, 0, sizeof(env->comms));
    env->comms.human_seat_mask = keep_h;
    env->comms.human_caller_optin_mask = keep_o;
    env->comms.caller_idx[0] = 0xFFu;
    env->comms.caller_idx[1] = 0xFFu;
    for (int i = 0; i < TS_MAX_AGENTS; ++i) {
        env->comms.death_seen_tick[i] = 0xFFFFu;
        env->comms.last_delivered_tick[i] = 0xFFFFu;
        for (int h = 0; h < TS_VOICE_MAX_HEARD_TRACK; ++h) {
            env->comms.heard_tick[i][h] = 0xFFFFu;
        }
        for (int r = 0; r < TS_VOICE_MAX_REPEAT_TRACK; ++r) {
            env->comms.repeat_hist[i][r].tick = 0xFFFFu;
        }
    }
    for (int n = 0; n < TS_VOICE_MAX_NETS; ++n) {
        env->comms.nets[n].tx_speaker = 0xFFu;
        env->comms.nets[n].tx_addressee = 0xFFu;
    }
}

TS_HD static inline void ts_comms_update_callers(TSEnv *env) {
    const int ts = (int)env->spec.team_size;
    for (int team = 0; team < 2; ++team) {
        int start = (team == 0) ? 0 : ts;
        int end = start + ts;
        uint8_t optin_human = 0xFFu;
        uint8_t lowest_ai = 0xFFu;
        for (int i = start; i < end; ++i) {
            if (!env->agents[i].alive) continue;
            uint32_t bit = 1u << (uint32_t)i;
            int is_human = (env->comms.human_seat_mask & bit) != 0u;
            if (is_human) {
                if ((env->comms.human_caller_optin_mask & bit) != 0u && optin_human == 0xFFu) {
                    optin_human = (uint8_t)i;
                }
            } else if (lowest_ai == 0xFFu) {
                lowest_ai = (uint8_t)i;
            }
        }
        env->comms.caller_idx[team] = (optin_human != 0xFFu) ? optin_human : lowest_ai;
    }
}

TS_HD static inline int ts_comms_is_on_repeat_cd(
    const TSEnv *env, int agent_idx, uint8_t kind, uint16_t subj_key, uint8_t contact_count
) {
    for (int r = 0; r < TS_VOICE_MAX_REPEAT_TRACK; ++r) {
        const TSRepeatEntry *e = &env->comms.repeat_hist[agent_idx][r];
        if (e->tick == 0xFFFFu) continue;
        uint32_t age = (env->tick >= e->tick) ? (uint32_t)(env->tick - e->tick) : 0u;
        if (age >= TS_VOICE_REPEAT_CD_TICKS) continue;
        if (e->kind == kind && e->subj_key == subj_key) {
            if (kind == TS_CALLOUT_CONTACT && contact_count > e->count) {
                continue; /* Higher CONTACT count is a new subject (RFC §6.5) */
            }
            return 1;
        }
    }
    return 0;
}

TS_HD static inline void ts_comms_record_repeat_cd(
    TSEnv *env, int agent_idx, uint8_t kind, float ax, float ay, uint8_t payload
) {
    uint16_t subj = ts_comms_subject_key(kind, ax, ay, payload);
    uint8_t head = env->comms.repeat_head[agent_idx];
    if (head >= TS_VOICE_MAX_REPEAT_TRACK) head = 0u;
    TSRepeatEntry *e = &env->comms.repeat_hist[agent_idx][head];
    e->tick = env->tick;
    e->subj_key = subj;
    e->kind = kind;
    e->count = (kind == TS_CALLOUT_CONTACT) ? payload : 0u;
    e->_pad[0] = 0u;
    e->_pad[1] = 0u;
    env->comms.repeat_head[agent_idx] = (uint8_t)((head + 1u) % TS_VOICE_MAX_REPEAT_TRACK);
}

/* Honest speaker-held check: does speaker i currently observe ally j (either visible or via radio)?
 * Writes the ally position known to speaker i into (*out_x, *out_y) when non-NULL. */
TS_HD TS_NOINLINE static int ts_comms_speaker_knows_ally(
    const TSEnv *env, int i, int j, float *out_x, float *out_y
) {
    if (i == j || j < 0 || j >= (int)env->n_agents) return 0;
    const TSAgent *a = &env->agents[i];
    const TSAgent *ally = &env->agents[j];
    if (!a->alive || !ally->alive || ally->team != a->team) return 0;

    const uint32_t flags = env->spec.rule_flags;
    float ca = ts_cosf(a->aim_rad);
    float sa = ts_sinf(a->aim_rad);
    float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u];
    float chf = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
    if (can_see_agent_fast(env, i, j, ca, sa, chf, NULL, NULL)) {
        if (out_x) *out_x = ally->x;
        if (out_y) *out_y = ally->y;
        return 1;
    }
    if ((flags & TS_RULE_COMMS_BLACKOUT) != 0u) return 0;
    float rdx = ally->radio_x - a->x;
    float rdy = ally->radio_y - a->y;
    float rd2 = rdx * rdx + rdy * rdy;
    const float bvr = ts_blind_vision_range(env, a);
    if (a->blind_ticks > 0u && rd2 > bvr * bvr) return 0;
    if ((flags & TS_RULE_PROXIMITY_RADIO) != 0u) {
        if (rd2 > env->spec.radio_range * env->spec.radio_range) {
            int ping_ok = 0;
            for (int p = 0; p < TS_MAX_PINGS; ++p) {
                const TSPing *pg = &env->pings[p];
                if (!pg->active || pg->team != a->team) continue;
                float px = pg->x - ally->x;
                float py = pg->y - ally->y;
                if (px * px + py * py <= 36.0f) {
                    ping_ok = 1;
                    break;
                }
            }
            if (!ping_ok) return 0;
        }
    }
    if (out_x) *out_x = ally->radio_x;
    if (out_y) *out_y = ally->radio_y;
    return 1;
}

/* K1 honest aim ray (max 22 m, stops on wall or visible enemy only). */
TS_HD TS_NOINLINE static float ts_comms_aim_ray(
    const TSEnv *env, int i, float ca, float sa, float chf, float *out_x, float *out_y
) {
    const TSAgent *a = &env->agents[i];
    const int n_agents = (int)env->n_agents;
    uint8_t ht = TS_TILE_EMPTY;
    float d = raycast_tiles(env->tiles, a->x, a->y, ca, sa, 22.0f, &ht, NULL, NULL);
    for (int j = 0; j < n_agents; ++j) {
        const TSAgent *e = &env->agents[j];
        if (!e->alive || e->team == a->team) continue;
        float te = ray_circle_intersect(a->x, a->y, ca, sa, e->x, e->y, TS_AGENT_RADIUS, d, 0);
        if (te >= 0.0f && te < d && can_see_agent_fast(env, i, j, ca, sa, chf, NULL, NULL)) {
            d = te;
        }
    }
    const float dim_f = (float)ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    *out_x = clampf(a->x + ca * d, 1.5f, dim_f - 1.5f);
    *out_y = clampf(a->y + sa * d, 1.5f, dim_f - 1.5f);
    return d;
}

/* Snap to site A or B if within 30 deg of aim (returns 1=A, 2=B, 0=neither). */
TS_HD static inline uint8_t ts_comms_snap_site(
    const TSEnv *env, const TSAgent *a, float ca, float sa, int force_nearest_dir
) {
    float dxa = env->site_a_x - a->x, dya = env->site_a_y - a->y;
    float dxb = env->site_b_x - a->x, dyb = env->site_b_y - a->y;
    float da = sqrtf(dxa * dxa + dya * dya);
    float db = sqrtf(dxb * dxb + dyb * dyb);
    float cosa = (da > 1e-4f) ? ((ca * dxa + sa * dya) / da) : 1.0f;
    float cosb = (db > 1e-4f) ? ((ca * dxb + sa * dyb) / db) : 1.0f;
    if (force_nearest_dir) {
        return (cosa >= cosb) ? 1u : 2u;
    }
    if (cosa >= TS_VOICE_SNAP_COS && cosa >= cosb) return 1u;
    if (cosb >= TS_VOICE_SNAP_COS) return 2u;
    return 0u;
}

/* Pick speaker-owned canister payload for TS_CALLOUT_UTIL_OUT (0=Flash, 1=Smoke, 2=HE).
 * Under Era-7 dual-utility Breacher loadouts, prefer the speaker's most recently thrown
 * active unpopped canister (elapsed == 0 first, then smallest elapsed >= 1); only when no
 * speaker-owned canister is in flight, fall back to the commanded utility action or remaining
 * charge pool. Under legacy / non-HE loadouts, keep the role default. */
TS_HD static inline uint8_t ts_comms_util_out_payload(
    const TSEnv *env, int agent_idx, const TSAgent *a, uint32_t flags
) {
    const uint8_t def_uk = ts_agent_util_kind(a->role, flags);
    const int he_dual = ((flags & TS_RULE_HE_GRENADES) != 0u &&
                         (flags & TS_RULE_LEGACY_LOADOUT) == 0u);
    if (!he_dual) return def_uk;

    int best_elapsed = 0x7FFFFFFF;
    uint8_t best_kind = def_uk;
    for (int f = 0; f < TS_MAX_FLASHES; ++f) {
        const TSFlash *fl = &env->flashes[f];
        if (!fl->active || fl->popped || fl->owner != (uint8_t)agent_idx) continue;
        const uint8_t k = fl->_pad;
        if (k > TS_CANISTER_HE) continue;
        uint16_t fuse = (k == TS_CANISTER_HE)
            ? (uint16_t)TS_HE_FUSE_TICKS
            : ((k == TS_CANISTER_SMOKE) ? (uint16_t)TS_SMOKE_CANISTER_FUSE_TICKS
                                        : (uint16_t)TS_FLASH_FUSE_TICKS);
        int elapsed = (fuse >= fl->ttl) ? (int)(fuse - fl->ttl) : 0x7FFFFFFF;
        if (elapsed == 0) return k;
        if (elapsed < best_elapsed) {
            best_elapsed = elapsed;
            best_kind = k;
        }
    }
    if (best_elapsed < 0x7FFFFFFF) return best_kind;
    if (a->last_act == TS_ACT_HE && a->he_charges > 0u) return TS_CANISTER_HE;
    if (a->last_act == 3u && a->smoke_charges > 0u) return def_uk;
    if (a->smoke_charges == 0u && a->he_charges > 0u) return TS_CANISTER_HE;
    if (a->smoke_charges > 0u && a->he_charges == 0u) return def_uk;
    return def_uk;
}

/* Single source of truth for K5 callout masks, anchor snapping, payload construction & routing.
 * Strictly reads ONLY speaker-held state (zero hidden ground truth).
 * Returns 1 if legal, 0 if masked out. */
TS_HD TS_NOINLINE static int ts_comms_build_call_candidate(
    const TSEnv *env,
    int i,
    uint8_t kind,
    TSCallPayload *out_call,
    uint8_t *out_addressee,
    uint8_t *out_priority,
    uint8_t *out_air_ticks,
    uint16_t *out_expiry,
    int *out_replied_rx_slot
) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) return 0;
    if (kind == TS_CALLOUT_SILENT || kind >= (uint8_t)TS_NUM_CALLOUT_ACTS) return 0;
    if (i < 0 || i >= (int)env->n_agents) return 0;
    const TSAgent *a = &env->agents[i];
    if (!a->alive) return 0;
    if (env->comms.lockout_ticks[i] > 0u) return 0;

    const int ts = (int)env->spec.team_size;
    const uint32_t flags = env->spec.rule_flags;
    const float ca = ts_cosf(a->aim_rad);
    const float sa = ts_sinf(a->aim_rad);
    const float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u];
    const float chf = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);

    float ax = a->x, ay = a->y;
    uint8_t payload = 0u;
    uint8_t cflags = 0u;
    uint8_t extra_hp = 255u;
    uint16_t info_age = 0u;
    uint8_t addressee = 0xFFu;
    uint8_t priority = 4u;
    uint8_t words = 2u;
    uint16_t expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
    int replied_slot = -1;

    switch (kind) {
        case TS_CALLOUT_CONTACT: {
            /* Snap within 30 deg of aim to speaker's own recent memory (<= 1s / 20t, first-hand). */
            int best_k = -1;
            float best_cos = TS_VOICE_SNAP_COS - 1e-4f;
            float ray_x = a->x, ray_y = a->y;
            ts_comms_aim_ray(env, i, ca, sa, chf, &ray_x, &ray_y);
            for (int k = 0; k < ts; ++k) {
                if (a->mem_enemy_age[k] > 20u) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) continue;
                float dx = a->mem_enemy_x[k] - a->x;
                float dy = a->mem_enemy_y[k] - a->y;
                float d = sqrtf(dx * dx + dy * dy);
                float c = (d > 1e-4f) ? ((ca * dx + sa * dy) / d) : 1.0f;
                if (c >= TS_VOICE_SNAP_COS && c > best_cos) {
                    best_cos = c;
                    best_k = k;
                }
            }
            if (best_k < 0) {
                /* Also check within 5 m of aim ray point */
                float best_d2 = 25.0f + 1e-4f;
                for (int k = 0; k < ts; ++k) {
                    if (a->mem_enemy_age[k] > 20u) continue;
                    if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) continue;
                    float dx = a->mem_enemy_x[k] - ray_x;
                    float dy = a->mem_enemy_y[k] - ray_y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 <= 25.0f && d2 < best_d2) {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
            }
            if (best_k < 0) return 0;
            ax = a->mem_enemy_x[best_k];
            ay = a->mem_enemy_y[best_k];
            int cnt = 0;
            int any_moving = 0;
            uint8_t min_hp = 255u;
            uint16_t min_age = 20u;
            for (int k = 0; k < ts; ++k) {
                if (a->mem_enemy_age[k] > 20u) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) continue;
                float dx = a->mem_enemy_x[k] - ax;
                float dy = a->mem_enemy_y[k] - ay;
                if (dx * dx + dy * dy <= 25.0f) {
                    if (cnt < 3) cnt++;
                    if (a->mem_enemy_spd_q8[k] >= 26u) any_moving = 1;
                    if (a->mem_enemy_hp_q8[k] < min_hp) min_hp = a->mem_enemy_hp_q8[k];
                    if (a->mem_enemy_age[k] < min_age) min_age = a->mem_enemy_age[k];
                }
            }
            if (cnt <= 0) return 0;
            payload = (uint8_t)cnt;
            if (any_moving) cflags |= TS_CALLF_MOVING;
            if (a->calm_ticks < 20u || a->suppression > 0.1f) cflags |= TS_CALLF_CONTACT_ENGAGED;
            extra_hp = min_hp;
            info_age = min_age;
            words = (uint8_t)(4u + (any_moving ? 1u : 0u) + ((min_hp < 128u) ? 1u : 0u));
            priority = 1u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_ALERT;
            break;
        }
        case TS_CALLOUT_HEARD: {
            /* Snap within 30 deg of aim to a sound heard in last 1 s NOT within 3 m of any known teammate. */
            int best_h = -1;
            float best_cos = TS_VOICE_SNAP_COS - 1e-4f;
            int team_start = (a->team == 0u) ? 0 : ts;
            int team_end = team_start + ts;
            for (int h = 0; h < TS_VOICE_MAX_HEARD_TRACK; ++h) {
                uint16_t ht = env->comms.heard_tick[i][h];
                if (ht == 0xFFFFu) continue;
                uint32_t age = (env->tick >= ht) ? (uint32_t)(env->tick - ht) : 0u;
                if (age > 20u) continue;
                float hx = env->comms.heard_x[i][h];
                float hy = env->comms.heard_y[i][h];
                float dx = hx - a->x, dy = hy - a->y;
                float d = sqrtf(dx * dx + dy * dy);
                float c = (d > 1e-4f) ? ((ca * dx + sa * dy) / d) : 1.0f;
                if (c < TS_VOICE_SNAP_COS) continue;
                int near_ally = 0;
                for (int j = team_start; j < team_end; ++j) {
                    float alx = 0.0f, aly = 0.0f;
                    if (!ts_comms_speaker_knows_ally(env, i, j, &alx, &aly)) continue;
                    float adx = hx - alx, ady = hy - aly;
                    if (adx * adx + ady * ady <= 9.0f) {
                        near_ally = 1;
                        break;
                    }
                }
                if (near_ally) continue;
                if (c > best_cos) {
                    best_cos = c;
                    best_h = h;
                }
            }
            if (best_h < 0) return 0;
            ax = env->comms.heard_x[i][best_h];
            ay = env->comms.heard_y[i][best_h];
            info_age = (env->tick >= env->comms.heard_tick[i][best_h])
                ? (uint16_t)(env->tick - env->comms.heard_tick[i][best_h]) : 0u;
            words = 3u;
            priority = 1u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_ALERT;
            break;
        }
        case TS_CALLOUT_ENEMY_DOWN: {
            uint16_t dt = env->comms.death_seen_tick[i];
            if (dt == 0xFFFFu) return 0;
            uint32_t age = (env->tick >= dt) ? (uint32_t)(env->tick - dt) : 0u;
            if (age > 40u) return 0;
            ax = env->comms.death_seen_x[i];
            ay = env->comms.death_seen_y[i];
            info_age = (uint16_t)age;
            words = 3u;
            priority = 4u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_CLEAR: {
            if (a->blind_ticks > 0u) return 0;
            float ray_d = ts_comms_aim_ray(env, i, ca, sa, chf, &ax, &ay);
            float eff_vr = compute_eff_vision_range(env, a);
            if (ray_d > eff_vr + 1e-3f) return 0;
            /* No enemy visible or remembered (< 1 s) within 5 m of anchor */
            for (int k = 0; k < ts; ++k) {
                if (a->mem_enemy_age[k] <= 20u) {
                    float dx = a->mem_enemy_x[k] - ax;
                    float dy = a->mem_enemy_y[k] - ay;
                    if (dx * dx + dy * dy <= 25.0f) return 0;
                }
            }
            words = 3u;
            priority = 4u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_BOMB: {
            int a_arm = (a->site_know_state[0] == TS_SITE_KNOW_ARMED);
            int b_arm = (a->site_know_state[1] == TS_SITE_KNOW_ARMED);
            if (!a_arm && !b_arm) return 0;
            uint8_t site = (a_arm && b_arm) ? ts_comms_snap_site(env, a, ca, sa, 1)
                         : (a_arm ? 1u : 2u);
            payload = site;
            ax = (site == 1u) ? env->site_a_x : env->site_b_x;
            ay = (site == 1u) ? env->site_a_y : env->site_b_y;
            info_age = a->site_know_age[site - 1u];
            words = 2u;
            priority = 4u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_NOT_HERE: {
            int a_clr = (a->site_know_state[0] == TS_SITE_KNOW_CLEAR && a->site_know_age[0] <= 60u);
            int b_clr = (a->site_know_state[1] == TS_SITE_KNOW_CLEAR && a->site_know_age[1] <= 60u);
            if (!a_clr && !b_clr) return 0;
            uint8_t site = 0u;
            if (a_clr && b_clr) {
                uint8_t sn = ts_comms_snap_site(env, a, ca, sa, 0);
                site = (sn != 0u) ? sn : ((a->site_know_age[0] <= a->site_know_age[1]) ? 1u : 2u);
            } else {
                site = a_clr ? 1u : 2u;
            }
            payload = site;
            ax = (site == 1u) ? env->site_a_x : env->site_b_x;
            ay = (site == 1u) ? env->site_a_y : env->site_b_y;
            info_age = a->site_know_age[site - 1u];
            words = 2u;
            priority = 4u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_GO:
        case TS_CALLOUT_HOLD:
        case TS_CALLOUT_FALL_BACK:
        case TS_CALLOUT_ROTATE:
        case TS_CALLOUT_REGROUP: {
            int is_caller = (env->comms.caller_idx[a->team] == (uint8_t)i);
            if (is_caller) cflags |= TS_CALLF_CALLER;
            priority = is_caller ? 1u : 2u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_ALERT;
            if (kind == TS_CALLOUT_GO) {
                uint8_t sn = ts_comms_snap_site(env, a, ca, sa, 0);
                if (sn == 1u) { ax = env->site_a_x; ay = env->site_a_y; }
                else if (sn == 2u) { ax = env->site_b_x; ay = env->site_b_y; }
                else { ts_comms_aim_ray(env, i, ca, sa, chf, &ax, &ay); }
                words = 3u;
            } else if (kind == TS_CALLOUT_ROTATE) {
                uint8_t sn = ts_comms_snap_site(env, a, ca, sa, 1);
                payload = sn;
                ax = (sn == 1u) ? env->site_a_x : env->site_b_x;
                ay = (sn == 1u) ? env->site_a_y : env->site_b_y;
                words = 2u;
            } else if (kind == TS_CALLOUT_HOLD) {
                words = 1u;
            } else {
                words = 2u;
            }
            break;
        }
        case TS_CALLOUT_NEED_HEAL:
        case TS_CALLOUT_NEED_SMOKE:
        case TS_CALLOUT_NEED_FLASH:
        case TS_CALLOUT_COVER_ME: {
            if (kind == TS_CALLOUT_NEED_HEAL && a->hp >= a->max_hp - 0.5f) return 0;
            if (kind == TS_CALLOUT_NEED_SMOKE || kind == TS_CALLOUT_NEED_FLASH) {
                uint8_t sn = ts_comms_snap_site(env, a, ca, sa, 0);
                if (sn == 1u) { ax = env->site_a_x; ay = env->site_a_y; }
                else if (sn == 2u) { ax = env->site_b_x; ay = env->site_b_y; }
                else { ts_comms_aim_ray(env, i, ca, sa, chf, &ax, &ay); }
                words = 3u;
            } else {
                words = 2u;
            }
            int team_start = (a->team == 0u) ? 0 : ts;
            int team_end = team_start + ts;
            int best_j = -1;
            float best_d2 = 1e9f;
            for (int j = team_start; j < team_end; ++j) {
                float alx = 0.0f, aly = 0.0f;
                if (!ts_comms_speaker_knows_ally(env, i, j, &alx, &aly)) continue;
                const TSAgent *ally = &env->agents[j];
                if (kind == TS_CALLOUT_NEED_HEAL) {
                    if (ally->role != TS_ROLE_SMOKER) continue;
                } else if (kind == TS_CALLOUT_NEED_SMOKE) {
                    if (ally->smoke_charges == 0u || ts_agent_util_kind(ally->role, flags) != TS_CANISTER_SMOKE) continue;
                } else if (kind == TS_CALLOUT_NEED_FLASH) {
                    if (ally->smoke_charges == 0u || ts_agent_util_kind(ally->role, flags) != TS_CANISTER_FLASH) continue;
                }
                float dx = alx - ax, dy = aly - ay;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            if (kind != TS_CALLOUT_COVER_ME && best_j < 0) return 0;
            if (best_j >= 0) addressee = (uint8_t)best_j;
            priority = 3u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_UTIL_OUT: {
            if (a->smoke_charges == 0u && a->he_charges == 0u) return 0;
            ts_comms_aim_ray(env, i, ca, sa, chf, &ax, &ay);
            payload = (out_call != NULL)
                ? ts_comms_util_out_payload(env, i, a, flags)
                : ts_agent_util_kind(a->role, flags);
            /* 1 word -> 4 + 5*1 = 9 ticks air time (13t total incl. 4t key-up wait, down from 18t = 0.90 s). */
            words = 1u;
            priority = 1u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_ALERT;
            break;
        }
        case TS_CALLOUT_I_TAKE: {
            uint8_t sn = ts_comms_snap_site(env, a, ca, sa, 0);
            if (sn == 1u) { ax = env->site_a_x; ay = env->site_a_y; }
            else if (sn == 2u) { ax = env->site_b_x; ay = env->site_b_y; }
            else { ts_comms_aim_ray(env, i, ca, sa, chf, &ax, &ay); }
            int team_start = (a->team == 0u) ? 0 : ts;
            int team_end = team_start + ts;
            int best_j = -1;
            float best_d2 = 1e9f;
            for (int j = team_start; j < team_end; ++j) {
                float alx = 0.0f, aly = 0.0f;
                if (!ts_comms_speaker_knows_ally(env, i, j, &alx, &aly)) continue;
                float dx = alx - ax, dy = aly - ay;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            if (best_j >= 0) addressee = (uint8_t)best_j;
            words = 3u;
            priority = 3u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REQ;
            break;
        }
        case TS_CALLOUT_YES:
        case TS_CALLOUT_NO: {
            /* Only for an unanswered request addressed to speaker received in the last 2 s (40t). */
            int n_rx = (int)env->comms.rx_call_count[i];
            if (n_rx > TS_VOICE_MAX_RX_CALLS) n_rx = TS_VOICE_MAX_RX_CALLS;
            for (int r = 0; r < n_rx; ++r) {
                const TSCallPayload *rc = &env->comms.rx_calls[i][r];
                if (rc->kind == 0u) continue;
                if ((rc->flags & TS_CALLF_FOR_ME) == 0u) continue;
                if ((rc->flags & TS_CALLF_REPLIED) != 0u) continue;
                if (!ts_comms_is_request_call(rc->kind)) continue;
                uint16_t max_ttl = (uint16_t)TS_VOICE_CALL_TTL;
                if (rc->ttl + 40u < max_ttl) continue;
                replied_slot = r;
                ax = rc->anchor_x;
                ay = rc->anchor_y;
                payload = rc->kind;
                break;
            }
            if (replied_slot < 0) return 0;
            words = 1u;
            priority = 5u;
            expiry = (uint16_t)TS_VOICE_EXPIRY_REPLY;
            break;
        }
        default:
            return 0;
    }

    uint16_t subj = ts_comms_subject_key(kind, ax, ay, payload);
    if (ts_comms_is_on_repeat_cd(env, i, kind, subj, payload)) {
        return 0;
    }

    if (out_call) {
        out_call->anchor_x = ax;
        out_call->anchor_y = ay;
        out_call->sender_x = a->x;
        out_call->sender_y = a->y;
        out_call->age_ticks = info_age;
        out_call->ttl = ts_comms_is_site_call(kind) ? (uint16_t)TS_VOICE_SITE_CALL_TTL : (uint16_t)TS_VOICE_CALL_TTL;
        out_call->kind = kind;
        out_call->payload = payload;
        out_call->flags = cflags;
        out_call->extra_hp_q8 = extra_hp;
    }
    if (out_addressee) *out_addressee = addressee;
    if (out_priority) *out_priority = priority;
    if (out_air_ticks) *out_air_ticks = (uint8_t)(4u + 5u * words);
    if (out_expiry) *out_expiry = expiry;
    if (out_replied_rx_slot) *out_replied_rx_slot = replied_slot;
    return 1;
}

TS_HD TS_NOINLINE static void ts_comms_push_rx_call(TSEnv *env, int rcv_i, const TSCallPayload *c, int for_me) {
    /* Insert newest call at index 0, shifting older calls down (max TS_VOICE_MAX_RX_CALLS = 6). */
    int cnt = (int)env->comms.rx_call_count[rcv_i];
    if (cnt > TS_VOICE_MAX_RX_CALLS) cnt = TS_VOICE_MAX_RX_CALLS;
    int move_n = (cnt < TS_VOICE_MAX_RX_CALLS) ? cnt : (TS_VOICE_MAX_RX_CALLS - 1);
    for (int k = move_n; k > 0; --k) {
        env->comms.rx_calls[rcv_i][k] = env->comms.rx_calls[rcv_i][k - 1];
    }
    TSCallPayload dst = *c;
    if (for_me) dst.flags |= TS_CALLF_FOR_ME;
    else dst.flags &= (uint8_t)~TS_CALLF_FOR_ME;
    dst.flags &= (uint8_t)~TS_CALLF_REPLIED;
    env->comms.rx_calls[rcv_i][0] = dst;
    if (cnt < TS_VOICE_MAX_RX_CALLS) {
        env->comms.rx_call_count[rcv_i] = (uint8_t)(cnt + 1);
    }

    /* K6: BOMB and NOT_HERE calls spread bomb-site knowledge across defenders */
    TSAgent *rcv = &env->agents[rcv_i];
    if (rcv->team == 1u) {
        if (dst.kind == TS_CALLOUT_BOMB && (dst.payload == 1u || dst.payload == 2u)) {
            int s = (int)dst.payload - 1;
            if (rcv->site_know_state[s] != TS_SITE_KNOW_ARMED || dst.age_ticks < rcv->site_know_age[s]) {
                rcv->site_know_state[s] = TS_SITE_KNOW_ARMED;
                rcv->site_know_age[s] = dst.age_ticks;
                rcv->site_quiet_ticks[s] = 0u;
            }
        } else if (dst.kind == TS_CALLOUT_NOT_HERE && (dst.payload == 1u || dst.payload == 2u)) {
            int s = (int)dst.payload - 1;
            if (rcv->site_know_state[s] != TS_SITE_KNOW_ARMED &&
                (rcv->site_know_state[s] == TS_SITE_KNOW_UNKNOWN || dst.age_ticks < rcv->site_know_age[s])) {
                rcv->site_know_state[s] = TS_SITE_KNOW_CLEAR;
                rcv->site_know_age[s] = dst.age_ticks;
            }
        }
    }
}

TS_HD static inline void ts_comms_emit_voice_sound(TSEnv *env, int speaker_idx, uint8_t team) {
    const TSAgent *sp = &env->agents[speaker_idx];
    TSSound *vs = &env->comms.voice_sounds[team & 1u];
    if (vs->active) {
        env->comms.stats.voice_sound_drops[team & 1u]++;
    }
    vs->x = sp->x;
    vs->y = sp->y;
    vs->radius = TS_VOICE_DIRECT_RANGE * env->spec.sound_range_mult;
    vs->ttl = (uint16_t)TS_VOICE_SOUND_TTL;
    vs->team = team;
    vs->kind = TS_SOUND_VOICE;
    vs->active = 1u;
    vs->owner = (uint8_t)speaker_idx;
}

TS_HD static inline void ts_comms_apply_covered(
    TSEnv *env, uint8_t team, uint8_t kind, float ax, float ay, uint8_t payload
) {
    if (!ts_comms_is_info_call(kind)) return;
    const int ts = (int)env->spec.team_size;
    const int start = (team == 0u) ? 0 : ts;
    const int end = start + ts;
    const uint16_t subj = ts_comms_subject_key(kind, ax, ay, payload);
    for (int j = start; j < end; ++j) {
        TSPendingCall *pj = &env->comms.pending[j];
        if (!pj->active || pj->call.kind != kind) continue;
        uint16_t psubj = ts_comms_subject_key(pj->call.kind, pj->call.anchor_x, pj->call.anchor_y, pj->call.payload);
        if (psubj != subj) continue;
        if (kind == TS_CALLOUT_CONTACT && payload < pj->call.payload) continue;
        pj->active = 0u;
        env->comms.last_outcome[j] = TS_OUTCOME_COVERED;
        ts_comms_record_repeat_cd(env, j, kind, pj->call.anchor_x, pj->call.anchor_y, pj->call.payload);
        env->comms.stats.calls_covered[team]++;
        ts_comms_log_event(
            env, (uint8_t)j, team, kind, TS_COMMS_EV_COVERED, pj->call.payload,
            pj->call.flags, pj->addressee, (uint8_t)ts_comms_agent_net_id(env, j),
            pj->call.anchor_x, pj->call.anchor_y, 0u
        );
    }
}

TS_HD static inline void ts_comms_record_heard_sound_agent(TSEnv *env, int i, float x, float y) {
    uint8_t head = env->comms.heard_head[i];
    if (head >= TS_VOICE_MAX_HEARD_TRACK) head = 0u;
    /* Deduplicate exact same-tick same-cell entry */
    for (int h = 0; h < TS_VOICE_MAX_HEARD_TRACK; ++h) {
        if (env->comms.heard_tick[i][h] == env->tick) {
            float dx = env->comms.heard_x[i][h] - x;
            float dy = env->comms.heard_y[i][h] - y;
            if (dx * dx + dy * dy <= 4.0f) return;
        }
    }
    env->comms.heard_x[i][head] = x;
    env->comms.heard_y[i][head] = y;
    env->comms.heard_tick[i][head] = env->tick;
    env->comms.heard_head[i] = (uint8_t)((head + 1u) % TS_VOICE_MAX_HEARD_TRACK);
}

TS_HD TS_NOINLINE static void ts_comms_step_voice_net(TSEnv *env, const uint8_t *callouts) {
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) == 0u) return;

    const int n_agents = (int)env->n_agents;
    const int ts = (int)env->spec.team_size;
    const uint32_t flags = env->spec.rule_flags;

    /* Clear per-tick comms event ring */
    env->comms.event_count = 0u;
    env->comms.event_overflow = 0u;

    /* 1. Decay reserved voice sounds, receiver call buffers, standing commands & speaker lockouts */
    for (int tm = 0; tm < 2; ++tm) {
        if (env->comms.voice_sounds[tm].active) {
            if (env->comms.voice_sounds[tm].ttl <= 1u) env->comms.voice_sounds[tm].active = 0u;
            else env->comms.voice_sounds[tm].ttl--;
        }
        TSCallPayload *sc = &env->comms.standing_cmd[tm];
        if (sc->kind != 0u && sc->ttl != 0xFFFFu) {
            if (sc->ttl <= 1u) {
                memset(sc, 0, sizeof(*sc));
            } else {
                sc->ttl--;
                if (sc->age_ticks < 0xFFFFu) sc->age_ticks++;
            }
        } else if (sc->kind != 0u && sc->age_ticks < 0xFFFFu) {
            sc->age_ticks++;
        }
    }

    for (int i = 0; i < n_agents; ++i) {
        if (env->comms.lockout_ticks[i] > 0u) env->comms.lockout_ticks[i]--;
        int cnt = (int)env->comms.rx_call_count[i];
        if (cnt > TS_VOICE_MAX_RX_CALLS) cnt = TS_VOICE_MAX_RX_CALLS;
        int out_n = 0;
        for (int r = 0; r < cnt; ++r) {
            TSCallPayload c = env->comms.rx_calls[i][r];
            if (c.kind == 0u || c.ttl <= 1u) continue;
            c.ttl--;
            if (c.age_ticks < 0xFFFFu) c.age_ticks++;
            env->comms.rx_calls[i][out_n++] = c;
        }
        for (int r = out_n; r < TS_VOICE_MAX_RX_CALLS; ++r) {
            memset(&env->comms.rx_calls[i][r], 0, sizeof(TSCallPayload));
        }
        env->comms.rx_call_count[i] = (uint8_t)out_n;
    }

    /* 2. Update callers (lowest living non-human slot, or opted-in human) */
    ts_comms_update_callers(env);

    /* 3. Update per-agent heard sound ring for honest HEARD masks */
    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        for (int si = 0; si < TS_MAX_SOUNDS; ++si) {
            const TSSound *sn = &env->sounds[si];
            if (!sn->active) continue;
            if (sn->owner == (uint8_t)i) continue;
            float hr = ts_agent_hear_radius(env, i, sn->kind, sn->radius);
            if (ts_acoustic_hear_check(
                    env->tiles, env->spec.rule_flags,
                    a->x, a->y, sn->x, sn->y, sn->kind, hr, NULL, NULL)) {
                ts_comms_record_heard_sound_agent(env, i, sn->x, sn->y);
            }
        }
        for (int tm = 0; tm < 2; ++tm) {
            const TSSound *vs = &env->comms.voice_sounds[tm];
            if (!vs->active || vs->owner == (uint8_t)i) continue;
            if (ts_acoustic_hear_check(
                    env->tiles, env->spec.rule_flags,
                    a->x, a->y, vs->x, vs->y, vs->kind, vs->radius, NULL, NULL)) {
                ts_comms_record_heard_sound_agent(env, i, vs->x, vs->y);
            }
        }
    }

    /* Count alive per team for clutch telemetry */
    int alive_cnt[2] = { 0, 0 };
    for (int i = 0; i < n_agents; ++i) {
        if (env->agents[i].alive) alive_cnt[env->agents[i].team & 1u]++;
    }

    /* 4. Speaker death automatic last CONTACT (RFC §6.5 & §8 Q2): built from frozen knowledge at death */
    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (a->alive || env->comms.dead_auto_queued[i]) continue;
        env->comms.dead_auto_queued[i] = 1u;
        if (env->comms.pending[i].active) continue; /* Existing queued call still airs */
        /* Find freshest first-hand enemy memory within last 1 s (20 ticks) */
        int best_k = -1;
        uint16_t best_age = 21u;
        for (int k = 0; k < ts; ++k) {
            if (a->mem_enemy_age[k] <= 20u && ((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) == 0u) {
                if (a->mem_enemy_age[k] < best_age) {
                    best_age = a->mem_enemy_age[k];
                    best_k = k;
                }
            }
        }
        if (best_k >= 0) {
            float ax = a->mem_enemy_x[best_k];
            float ay = a->mem_enemy_y[best_k];
            int cnt = 0;
            int any_mov = 0;
            uint8_t min_hp = 255u;
            for (int k = 0; k < ts; ++k) {
                if (a->mem_enemy_age[k] <= 20u && ((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) == 0u) {
                    float dx = a->mem_enemy_x[k] - ax;
                    float dy = a->mem_enemy_y[k] - ay;
                    if (dx * dx + dy * dy <= 25.0f) {
                        if (cnt < 3) cnt++;
                        if (a->mem_enemy_spd_q8[k] >= 26u) any_mov = 1;
                        if (a->mem_enemy_hp_q8[k] < min_hp) min_hp = a->mem_enemy_hp_q8[k];
                    }
                }
            }
            if (cnt > 0) {
                uint8_t words = (uint8_t)(4u + (any_mov ? 1u : 0u) + ((min_hp < 128u) ? 1u : 0u));
                TSPendingCall *pc = &env->comms.pending[i];
                pc->call.anchor_x = ax;
                pc->call.anchor_y = ay;
                pc->call.sender_x = a->x;
                pc->call.sender_y = a->y;
                pc->call.age_ticks = best_age;
                pc->call.ttl = (uint16_t)TS_VOICE_CALL_TTL;
                pc->call.kind = TS_CALLOUT_CONTACT;
                pc->call.payload = (uint8_t)cnt;
                pc->call.flags = (uint8_t)(TS_CALLF_CONTACT_ENGAGED | (any_mov ? TS_CALLF_MOVING : 0u));
                pc->call.extra_hp_q8 = min_hp;
                pc->queued_tick = env->tick;
                pc->expire_tick = (uint16_t)(env->tick + TS_VOICE_EXPIRY_ALERT);
                pc->active = 1u;
                pc->priority = 1u;
                pc->air_ticks = (uint8_t)(4u + 5u * words);
                pc->addressee = 0xFFu;
                env->comms.stats.calls_requested[a->team & 1u]++;
                ts_comms_log_event(
                    env, (uint8_t)i, a->team, TS_CALLOUT_CONTACT, TS_COMMS_EV_QUEUED,
                    pc->call.payload, pc->call.flags, 0xFFu,
                    (uint8_t)ts_comms_agent_net_id(env, i), ax, ay, 0u
                );
            }
        }
    }

    /* 5. Enqueue new callout requests from alive agents (or direct-voice bypass on busy net) */
    if (callouts != NULL) {
        for (int i = 0; i < n_agents; ++i) {
            uint8_t kind = callouts[i];
            if (kind == TS_CALLOUT_SILENT) continue;
            const TSAgent *a = &env->agents[i];
            if (!a->alive) continue;
            const uint8_t team = a->team & 1u;
            env->comms.stats.calls_requested[team]++;

            TSCallPayload cand;
            uint8_t addressee = 0xFFu;
            uint8_t prio = 4u;
            uint8_t air_t = 14u;
            uint16_t exp_t = (uint16_t)TS_VOICE_EXPIRY_REQ;
            int replied_slot = -1;
            if (!ts_comms_build_call_candidate(
                    env, i, kind, &cand, &addressee, &prio, &air_t, &exp_t, &replied_slot)) {
                env->comms.stats.calls_mask_failed[team]++;
                ts_comms_log_event(
                    env, (uint8_t)i, team, kind, TS_COMMS_EV_MASK_FAILED, 0u, 0u, 0xFFu,
                    (uint8_t)ts_comms_agent_net_id(env, i), a->x, a->y, 0u
                );
                continue;
            }
            if (replied_slot >= 0 && replied_slot < TS_VOICE_MAX_RX_CALLS) {
                env->comms.rx_calls[i][replied_slot].flags |= TS_CALLF_REPLIED;
            }
            if (ts_get_prev_vis(a) != 0u || a->calm_ticks < 20u) {
                env->comms.stats.calls_during_duel[team]++;
            }
            if (alive_cnt[team] <= 2) {
                env->comms.stats.calls_in_clutch[team]++;
            }

            const int net_id = ts_comms_agent_net_id(env, i);
            /* Direct voice bypasses a busy net for requests whose addressee is within 6m + LOS (RFC §6.5) */
            if (ts_comms_is_request_call(kind) && addressee != 0xFFu && env->comms.nets[net_id].tx_active) {
                const TSAgent *adr = &env->agents[addressee];
                if (adr->alive) {
                    float dx = adr->x - a->x, dy = adr->y - a->y;
                    if (dx * dx + dy * dy <= TS_VOICE_DIRECT_RANGE * TS_VOICE_DIRECT_RANGE &&
                        has_los_z(env, a->x, a->y, ts_agent_sight_z(a),
                                  adr->x, adr->y, ts_agent_sight_z(adr), NULL, NULL)) {
                        const int comms_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
                        cand.anchor_x = ts_comms_round_anchor_dim(cand.anchor_x, comms_dim);
                        cand.anchor_y = ts_comms_round_anchor_dim(cand.anchor_y, comms_dim);
                        ts_comms_push_rx_call(env, (int)addressee, &cand, 1);
                        ts_comms_emit_voice_sound(env, i, team);
                        env->comms.last_outcome[i] = TS_OUTCOME_DELIVERED;
                        env->comms.last_delivered_tick[i] = env->tick;
                        env->comms.lockout_ticks[i] = (uint8_t)TS_VOICE_LOCKOUT_TICKS;
                        ts_comms_record_repeat_cd(env, i, kind, cand.anchor_x, cand.anchor_y, cand.payload);
                        env->comms.stats.calls_direct[team]++;
                        env->comms.stats.calls_delivered[team]++;
                        ts_comms_log_event(
                            env, (uint8_t)i, team, kind, TS_COMMS_EV_DIRECT, cand.payload,
                            cand.flags, addressee, (uint8_t)net_id, cand.anchor_x, cand.anchor_y,
                            (1u << (uint32_t)addressee)
                        );
                        continue;
                    }
                }
            }

            TSPendingCall *pc = &env->comms.pending[i];
            if (pc->active) {
                env->comms.stats.calls_replaced[team]++;
            }
            pc->call = cand;
            pc->queued_tick = env->tick;
            pc->expire_tick = (uint16_t)(env->tick + exp_t);
            pc->active = 1u;
            pc->priority = prio;
            pc->air_ticks = air_t;
            pc->addressee = addressee;
            ts_comms_log_event(
                env, (uint8_t)i, team, kind, TS_COMMS_EV_QUEUED, cand.payload,
                cand.flags, addressee, (uint8_t)net_id, cand.anchor_x, cand.anchor_y, 0u
            );

            /* 12v12 multi-net caller broadcast: queue independent copy on the team's other fireteam net */
            if (ts > 6 && (cand.flags & TS_CALLF_CALLER) != 0u && ts_comms_is_command_call(kind)) {
                int other_net = (int)team * 2 + (((net_id & 1) == 0) ? 1 : 0);
                TSPendingCall *ec = &env->comms.caller_extra_pending[other_net];
                *ec = *pc;
            }
        }
    }

    /* 6. Expire pending calls that exceeded their class-based expiry */
    for (int i = 0; i < n_agents; ++i) {
        TSPendingCall *pc = &env->comms.pending[i];
        if (pc->active && env->tick >= pc->expire_tick) {
            uint8_t team = env->agents[i].team & 1u;
            pc->active = 0u;
            env->comms.last_outcome[i] = TS_OUTCOME_DROPPED;
            env->comms.stats.calls_expired[team]++;
            ts_comms_log_event(
                env, (uint8_t)i, team, pc->call.kind, TS_COMMS_EV_DROPPED, pc->call.payload,
                pc->call.flags, pc->addressee, (uint8_t)ts_comms_agent_net_id(env, i),
                pc->call.anchor_x, pc->call.anchor_y, 0u
            );
        }
    }
    for (int n = 0; n < TS_VOICE_MAX_NETS; ++n) {
        TSPendingCall *ec = &env->comms.caller_extra_pending[n];
        if (ec->active && env->tick >= ec->expire_tick) {
            ec->active = 0u;
        }
    }

    /* 7. Per-net half-duplex transmission & 5-tick key-up collision arbitration */
    for (int net_id = 0; net_id < TS_VOICE_MAX_NETS; ++net_id) {
        const uint8_t team = (uint8_t)(net_id >> 1);
        const int ft = net_id & 1;
        if (ft == 1 && ts <= 6) continue;
        const int team_base = (team == 0u) ? 0 : ts;
        const int ft_start = team_base + ft * 6;
        const int ft_end = (ft == 0) ? (team_base + (ts < 6 ? ts : 6)) : (team_base + ts);
        TSVoiceNet *net = &env->comms.nets[net_id];

        if (net->tx_active) {
            env->comms.stats.net_busy_ticks[team]++;
            if (net->tx_rem_ticks > 0u) net->tx_rem_ticks--;
            if (net->tx_rem_ticks == 0u) {
                /* Deliver completed transmission to living members on this fireteam net */
                TSCallPayload deliv = net->active_call;
                float raw_ax = deliv.anchor_x;
                float raw_ay = deliv.anchor_y;
                const int comms_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
                deliv.anchor_x = ts_comms_round_anchor_dim(raw_ax, comms_dim);
                deliv.anchor_y = ts_comms_round_anchor_dim(raw_ay, comms_dim);
                uint32_t rx_mask = 0u;
                const float rr2 = env->spec.radio_range * env->spec.radio_range;
                const float dr2 = TS_VOICE_DIRECT_RANGE * TS_VOICE_DIRECT_RANGE;
                for (int j = ft_start; j < ft_end; ++j) {
                    if (j == (int)net->tx_speaker) continue;
                    const TSAgent *rcv = &env->agents[j];
                    if (!rcv->alive) continue;
                    float dx = deliv.sender_x - rcv->x;
                    float dy = deliv.sender_y - rcv->y;
                    float d2 = dx * dx + dy * dy;
                    int direct_ok = (d2 <= dr2 &&
                        has_los_z(env, rcv->x, rcv->y, ts_agent_sight_z(rcv),
                                  deliv.sender_x, deliv.sender_y, TS_SIGHT_Z_STAND, NULL, NULL));
                    int radio_ok = ((flags & TS_RULE_COMMS_BLACKOUT) == 0u) &&
                                   (((flags & TS_RULE_PROXIMITY_RADIO) == 0u) || (d2 <= rr2));
                    if (!direct_ok && !radio_ok) continue;
                    int for_me = (net->tx_addressee == (uint8_t)j);
                    ts_comms_push_rx_call(env, j, &deliv, for_me);
                    rx_mask |= (1u << (uint32_t)j);
                }

                /* Update standing-command slot if caller issued GO/HOLD/FALL_BACK/ROTATE/REGROUP */
                if ((deliv.flags & TS_CALLF_CALLER) != 0u && ts_comms_is_command_call(deliv.kind)) {
                    TSCallPayload sc = deliv;
                    sc.ttl = (deliv.kind == TS_CALLOUT_GO)
                        ? (uint16_t)TS_VOICE_GO_STANDING_TTL : 0xFFFFu;
                    env->comms.standing_cmd[team] = sc;
                }

                if (net->tx_speaker < (uint8_t)n_agents) {
                    int sp_i = (int)net->tx_speaker;
                    env->comms.last_outcome[sp_i] = TS_OUTCOME_DELIVERED;
                    env->comms.last_delivered_tick[sp_i] = env->tick;
                    env->comms.lockout_ticks[sp_i] = (uint8_t)TS_VOICE_LOCKOUT_TICKS;
                    ts_comms_record_repeat_cd(env, sp_i, deliv.kind, raw_ax, raw_ay, deliv.payload);
                }
                ts_comms_apply_covered(env, team, deliv.kind, raw_ax, raw_ay, deliv.payload);
                env->comms.stats.calls_delivered[team]++;
                ts_comms_log_event(
                    env, net->tx_speaker, team, deliv.kind, TS_COMMS_EV_DELIVERED, deliv.payload,
                    deliv.flags, net->tx_addressee, (uint8_t)net_id, deliv.anchor_x, deliv.anchor_y, rx_mask
                );
                net->tx_active = 0u;
                net->tx_speaker = 0xFFu;
                net->tx_addressee = 0xFFu;
            }
        }

        if (!net->tx_active) {
            uint32_t cand_mask = 0u;
            for (int j = ft_start; j < ft_end; ++j) {
                if (env->comms.pending[j].active && env->comms.lockout_ticks[j] == 0u) {
                    cand_mask |= (1u << (uint32_t)j);
                }
            }
            int has_extra = (env->comms.caller_extra_pending[net_id].active != 0u);
            if (cand_mask != 0u || has_extra) {
                if (!net->keyup_active) {
                    net->keyup_active = 1u;
                    net->keyup_start_tick = env->tick;
                    net->keyup_mask = cand_mask;
                } else {
                    net->keyup_mask |= cand_mask;
                }
                uint32_t waited = (env->tick >= net->keyup_start_tick)
                    ? (uint32_t)(env->tick - net->keyup_start_tick) : 0u;
                if (waited >= (TS_VOICE_KEYUP_WINDOW - 1u)) {
                    /* Resolve collision: lowest priority wins, tie-break by (slot + tick) % ts */
                    int win_is_extra = 0;
                    int win_idx = -1;
                    uint8_t win_prio = 255u;
                    uint32_t win_tie = 0xFFFFFFFFu;
                    int n_comp = 0;

                    for (int j = ft_start; j < ft_end; ++j) {
                        if (!env->comms.pending[j].active || env->comms.lockout_ticks[j] > 0u) continue;
                        n_comp++;
                        uint8_t pr = env->comms.pending[j].priority;
                        uint32_t slot = (uint32_t)(j - team_base);
                        uint32_t tie = (slot + (uint32_t)env->tick) % (uint32_t)ts;
                        if (pr < win_prio || (pr == win_prio && tie < win_tie)) {
                            win_prio = pr;
                            win_tie = tie;
                            win_idx = j;
                            win_is_extra = 0;
                        }
                    }
                    if (has_extra) {
                        n_comp++;
                        uint8_t pr = env->comms.caller_extra_pending[net_id].priority;
                        uint32_t tie = (uint32_t)env->tick % (uint32_t)ts;
                        if (pr < win_prio || (pr == win_prio && tie < win_tie)) {
                            win_prio = pr;
                            win_tie = tie;
                            win_idx = (int)env->comms.caller_idx[team];
                            win_is_extra = 1;
                        }
                    }

                    /* Log collision losers (they stay queued in pending[]) */
                    if (n_comp > 1) {
                        for (int j = ft_start; j < ft_end; ++j) {
                            if (!env->comms.pending[j].active || env->comms.lockout_ticks[j] > 0u) continue;
                            if (!win_is_extra && j == win_idx) continue;
                            env->comms.stats.collisions_lost[team]++;
                            ts_comms_log_event(
                                env, (uint8_t)j, team, env->comms.pending[j].call.kind,
                                TS_COMMS_EV_COLLISION_LOST, env->comms.pending[j].call.payload,
                                env->comms.pending[j].call.flags, env->comms.pending[j].addressee,
                                (uint8_t)net_id, env->comms.pending[j].call.anchor_x,
                                env->comms.pending[j].call.anchor_y, 0u
                            );
                        }
                    }

                    TSPendingCall *wp = win_is_extra
                        ? &env->comms.caller_extra_pending[net_id]
                        : ((win_idx >= 0) ? &env->comms.pending[win_idx] : NULL);
                    if (wp != NULL && wp->active) {
                        uint16_t wait_t = (env->tick >= wp->queued_tick)
                            ? (uint16_t)(env->tick - wp->queued_tick) : 0u;
                        net->active_call = wp->call;
                        if ((uint32_t)net->active_call.age_ticks + (uint32_t)wait_t < 65535u) {
                            net->active_call.age_ticks = (uint16_t)(net->active_call.age_ticks + wait_t);
                        }
                        net->tx_active = 1u;
                        net->tx_rem_ticks = (wp->air_ticks > 0u) ? wp->air_ticks : 1u;
                        net->tx_speaker = (win_idx >= 0 && win_idx < n_agents) ? (uint8_t)win_idx : 0xFFu;
                        net->tx_addressee = wp->addressee;
                        wp->active = 0u;
                        if (net->tx_speaker < (uint8_t)n_agents) {
                            ts_comms_emit_voice_sound(env, (int)net->tx_speaker, team);
                        }
                    }
                    net->keyup_active = 0u;
                    net->keyup_mask = 0u;
                }
            } else {
                net->keyup_active = 0u;
                net->keyup_mask = 0u;
            }
        }
    }

    /* 8. Track token-cap (TS_MAX_TOKENS = 32) drops & K2 memory drops in TSCommsStats (RFC §6.6) */
    const uint16_t obs_mem_max = (flags & TS_RULE_TACTICAL_REALISM)
        ? (uint16_t)TS_MEM_MAX_AGE_REALISM : (uint16_t)TS_MEM_MAX_AGE;
    int act_smokes = 0, act_pings_t[2] = { 0, 0 }, act_sounds = 0;
    for (int s = 0; s < TS_MAX_SMOKES; ++s) { if (env->smokes[s].active) act_smokes++; }
    for (int p = 0; p < TS_MAX_PINGS; ++p) {
        if (env->pings[p].active) act_pings_t[env->pings[p].team & 1u]++;
    }
    for (int s = 0; s < TS_MAX_SOUNDS; ++s) { if (env->sounds[s].active) act_sounds++; }
    int act_he = 0;
    if (flags & TS_RULE_HE_GRENADES) {
        for (int f = 0; f < TS_MAX_FLASHES; ++f) {
            const TSFlash *fl = &env->flashes[f];
            if (fl->active && !fl->popped && fl->_pad == TS_CANISTER_HE &&
                (fl->ttl <= TS_HE_WARN_TICKS || fl->bounces < 2u)) {
                act_he++;
            }
        }
    }
    for (int i = 0; i < n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        if (!a->alive) continue;
        const uint8_t team = a->team & 1u;
        int n_allies = (alive_cnt[team] > 0) ? (alive_cnt[team] - 1) : 0;
        int n_vis_e = 0;
        uint32_t vm = ts_get_prev_vis(a);
        while (vm != 0u) { n_vis_e++; vm &= (vm - 1u); }
        int n_stand = (env->comms.standing_cmd[team].kind != 0u) ? 1 : 0;
        int rx_n = (int)env->comms.rx_call_count[i];
        if (rx_n > TS_VOICE_MAX_RX_CALLS) rx_n = TS_VOICE_MAX_RX_CALLS;
        int n_top_rx = (rx_n < 3) ? rx_n : 3;
        int n_own_mem = 0, n_k2_mem = 0;
        for (int k = 0; k < ts; ++k) {
            if (((ts_get_prev_vis(a) >> (uint32_t)k) & 1u) != 0u) continue;
            if (a->mem_enemy_age[k] >= obs_mem_max) continue;
            if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) n_k2_mem++;
            else n_own_mem++;
        }
        int tier1_6 = n_allies + act_he + n_vis_e + n_stand + n_top_rx + n_own_mem + n_k2_mem;
        if (tier1_6 > TS_MAX_TOKENS) {
            int dropped_k2 = tier1_6 - TS_MAX_TOKENS;
            if (dropped_k2 > n_k2_mem) dropped_k2 = n_k2_mem;
            env->comms.stats.k2_token_drops[team] += (uint32_t)dropped_k2;
        }
        int total_est = tier1_6 + act_smokes + ((rx_n > 3) ? (rx_n - 3) : 0) +
                        act_pings_t[team] + act_sounds +
                        (env->bomb_beep_sound.active ? 1 : 0) +
                        (env->comms.voice_sounds[0].active ? 1 : 0) +
                        (env->comms.voice_sounds[1].active ? 1 : 0);
        if (total_est > TS_MAX_TOKENS) {
            env->comms.stats.token_drops[team] += (uint32_t)(total_est - TS_MAX_TOKENS);
        }
    }
}

#endif /* TACTISWARM_COMMS_H */
