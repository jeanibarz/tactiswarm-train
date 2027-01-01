/* Included by sim/tactiswarm_core.c — do not compile standalone. */

#ifndef TS_CUDA_CORE_ONLY
/* ============================================================================
 * Public Batched OpenMP API
 * ============================================================================ */

TSEnv *ts_batch_create(int n_envs) {
    if (n_envs <= 0) return NULL;
    size_t bytes = (size_t)n_envs * sizeof(TSEnv);
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) {
        return NULL;
    }
    memset(ptr, 0, bytes);
    return (TSEnv *)ptr;
}

void ts_batch_destroy(TSEnv *envs) {
    free(envs);
}

static int g_ts_num_threads = 0;

void ts_set_num_threads(int n_threads) {
    g_ts_num_threads = (n_threads > 0) ? n_threads : 0;
}

int ts_get_max_threads(void) {
#ifdef _OPENMP
    return (g_ts_num_threads > 0) ? g_ts_num_threads : omp_get_max_threads();
#else
    (void)g_ts_num_threads;
    return 1;
#endif
}

#define TS_ACTIVE_STACK_CAP 1024
#define TS_OMP_MIN_RESET    16
#define TS_OMP_MIN_OBSERVE  16
#define TS_OMP_MIN_BFS      16

typedef struct {
    int *idx;       /* NULL => identity (e = i) when count >= 0, or OOM serial fallback when count < 0 */
    int  count;     /* number of active envs; -1 => malloc failed, fall back to serial masked scan */
    int  heap_alloc;
    int  stack_buf[TS_ACTIVE_STACK_CAP];
} TSActiveIndices;

static void ts_collect_active_indices(
    TSActiveIndices *a,
    int n_envs,
    const uint8_t *mask
) {
    a->idx = NULL;
    a->count = 0;
    a->heap_alloc = 0;
    if (n_envs <= 0) return;

    if (!mask) {
        a->count = n_envs;
        return;
    }

    if (n_envs <= TS_ACTIVE_STACK_CAP) {
        int k = 0;
        for (int e = 0; e < n_envs; ++e) {
            if (mask[e] != 0u) {
                a->stack_buf[k++] = e;
            }
        }
        a->idx = a->stack_buf;
        a->count = k;
        return;
    }

    int k = 0;
    for (int e = 0; e < n_envs; ++e) {
        if (mask[e] != 0u) k++;
    }
    if (k == 0) {
        return;
    }
    if (k <= TS_ACTIVE_STACK_CAP) {
        int p = 0;
        for (int e = 0; e < n_envs; ++e) {
            if (mask[e] != 0u) {
                a->stack_buf[p++] = e;
            }
        }
        a->idx = a->stack_buf;
        a->count = k;
        return;
    }

    int *buf = (int *)malloc((size_t)k * sizeof(int));
    if (!buf) {
        a->count = -1;
        return;
    }
    int p = 0;
    for (int e = 0; e < n_envs; ++e) {
        if (mask[e] != 0u) {
            buf[p++] = e;
        }
    }
    a->idx = buf;
    a->count = k;
    a->heap_alloc = 1;
}

static inline void ts_release_active_indices(TSActiveIndices *a) {
    if (a->heap_alloc) {
        free(a->idx);
        a->idx = NULL;
        a->heap_alloc = 0;
    }
}

void ts_batch_reset(
    TSEnv *envs,
    int n_envs,
    const TSMutatorSpec *specs,
    const uint64_t *seeds,
    const uint8_t *reset_mask
) {
    if (!envs || !specs || !seeds || n_envs <= 0) return;

    TSActiveIndices active;
    ts_collect_active_indices(&active, n_envs, reset_mask);
    if (active.count == 0) return;
    if (active.count < 0) {
        for (int e = 0; e < n_envs; ++e) {
            if (reset_mask[e] != 0u) {
                reset_env(&envs[e], &specs[e], seeds[e]);
            }
        }
        return;
    }

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > active.count) nt = active.count;
    #pragma omp parallel for schedule(static) if (active.count >= TS_OMP_MIN_RESET && nt > 1) num_threads(nt)
#endif
    for (int i = 0; i < active.count; ++i) {
        int e = active.idx ? active.idx[i] : i;
        reset_env(&envs[e], &specs[e], seeds[e]);
    }

    ts_release_active_indices(&active);
}

void ts_batch_observe_masked(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *observe_mask,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state
) {
    if (!envs || n_envs <= 0 ||
        !out_self_obs || !out_ray_obs || !out_tokens ||
        !out_token_mask || !out_rule_card || !out_global_state) {
        return;
    }

    TSActiveIndices active;
    ts_collect_active_indices(&active, n_envs, observe_mask);
    if (active.count == 0) return;
    if (active.count < 0) {
        for (int e = 0; e < n_envs; ++e) {
            if (observe_mask[e] != 0u) {
                observe_env(
                    &envs[e],
                    &out_self_obs[(size_t)e * TS_MAX_AGENTS * TS_SELF_OBS_DIM],
                    &out_ray_obs[(size_t)e * TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM],
                    &out_tokens[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS * TS_TOKEN_DIM],
                    &out_token_mask[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS],
                    &out_rule_card[(size_t)e * TS_RULE_CARD_DIM],
                    &out_global_state[(size_t)e * TS_GLOBAL_STATE_DIM]
                );
            }
        }
        return;
    }

#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > active.count) nt = active.count;
    #pragma omp parallel for schedule(static) if (active.count >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int i = 0; i < active.count; ++i) {
        int e = active.idx ? active.idx[i] : i;
        observe_env(
            &envs[e],
            &out_self_obs[(size_t)e * TS_MAX_AGENTS * TS_SELF_OBS_DIM],
            &out_ray_obs[(size_t)e * TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM],
            &out_tokens[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS * TS_TOKEN_DIM],
            &out_token_mask[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS],
            &out_rule_card[(size_t)e * TS_RULE_CARD_DIM],
            &out_global_state[(size_t)e * TS_GLOBAL_STATE_DIM]
        );
    }

    ts_release_active_indices(&active);
}

void ts_batch_observe(
    const TSEnv *envs,
    int n_envs,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state
) {
    ts_batch_observe_masked(
        envs,
        n_envs,
        NULL,
        out_self_obs,
        out_ray_obs,
        out_tokens,
        out_token_mask,
        out_rule_card,
        out_global_state
    );
}

void ts_batch_compute_callout_mask(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_callout_mask
) {
    if (!envs || n_envs <= 0 || !out_callout_mask) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_envs >= 16) num_threads(g_ts_num_threads > 0 ? g_ts_num_threads : omp_get_max_threads())
#endif
    for (int e = 0; e < n_envs; ++e) {
        compute_callout_mask_env(
            &envs[e],
            &out_callout_mask[(size_t)e * TS_MAX_AGENTS * TS_NUM_CALLOUT_ACTS]
        );
    }
}

void ts_batch_compute_reload_mask(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_reload_mask
) {
    if (!envs || n_envs <= 0 || !out_reload_mask) return;
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        uint8_t *row = &out_reload_mask[(size_t)e * TS_MAX_AGENTS];
        memset(row, 0, TS_MAX_AGENTS);
        if (env->done) continue;
        for (int i = 0; i < (int)env->n_agents; ++i) {
            row[i] = ts_can_manual_reload(env, &env->agents[i]) ? 1u : 0u;
        }
    }
}

void ts_batch_step_ex2(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    const uint8_t *callouts,
    const uint8_t *postures,
    const uint8_t *reloads,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state,
    float *out_rewards,
    uint8_t *out_dones,
    uint8_t *out_callout_mask,
    uint8_t auto_reset
) {
    (void)callouts;
    if (!envs || n_envs <= 0) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_envs >= 16) num_threads(g_ts_num_threads > 0 ? g_ts_num_threads : omp_get_max_threads())
#endif
    for (int e = 0; e < n_envs; ++e) {
        TSEnv *env = &envs[e];
        float *rew = &out_rewards[(size_t)e * TS_MAX_AGENTS * TS_NUM_REW_COMPS];

        step_env(
            env,
            &move_dirs[(size_t)e * TS_MAX_AGENTS],
            &aim_deltas[(size_t)e * TS_MAX_AGENTS],
            &stance_acts[(size_t)e * TS_MAX_AGENTS],
            (callouts != NULL) ? &callouts[(size_t)e * TS_MAX_AGENTS] : NULL,
            (postures != NULL) ? &postures[(size_t)e * TS_MAX_AGENTS] : NULL,
            (reloads != NULL) ? &reloads[(size_t)e * TS_MAX_AGENTS] : NULL,
            rew
        );

        out_dones[e] = env->done;

        if (auto_reset && env->done) {
            TSMutatorSpec keep_spec = env->spec;
            uint64_t next_seed = rng_next(env->rng_state);
            TSEvent saved_events[TS_MAX_EVENTS];
            uint8_t saved_count = (env->event_count <= TS_MAX_EVENTS) ? env->event_count : (uint8_t)TS_MAX_EVENTS;
            uint8_t saved_overflow = env->event_overflow;
            if (saved_count > 0u) {
                memcpy(saved_events, env->events, (size_t)saved_count * sizeof(TSEvent));
            }
            TSCommsEvent saved_ce[TS_MAX_COMMS_EVENTS];
            uint8_t saved_ce_cnt = (env->comms.event_count <= TS_MAX_COMMS_EVENTS)
                ? env->comms.event_count : (uint8_t)TS_MAX_COMMS_EVENTS;
            uint8_t saved_ce_ov = env->comms.event_overflow;
            uint32_t keep_hmask = env->comms.human_seat_mask;
            uint32_t keep_omask = env->comms.human_caller_optin_mask;
            if (saved_ce_cnt > 0u) {
                memcpy(saved_ce, env->comms.events, (size_t)saved_ce_cnt * sizeof(TSCommsEvent));
            }
            reset_env(env, &keep_spec, next_seed);
            env->event_count = saved_count;
            env->event_overflow = saved_overflow;
            if (saved_count > 0u) {
                memcpy(env->events, saved_events, (size_t)saved_count * sizeof(TSEvent));
            }
            env->comms.human_seat_mask = keep_hmask;
            env->comms.human_caller_optin_mask = keep_omask;
            ts_comms_update_callers(env);
            env->comms.event_count = saved_ce_cnt;
            env->comms.event_overflow = saved_ce_ov;
            if (saved_ce_cnt > 0u) {
                memcpy(env->comms.events, saved_ce, (size_t)saved_ce_cnt * sizeof(TSCommsEvent));
            }
        }

        observe_env(
            env,
            &out_self_obs[(size_t)e * TS_MAX_AGENTS * TS_SELF_OBS_DIM],
            &out_ray_obs[(size_t)e * TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM],
            &out_tokens[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS * TS_TOKEN_DIM],
            &out_token_mask[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS],
            &out_rule_card[(size_t)e * TS_RULE_CARD_DIM],
            &out_global_state[(size_t)e * TS_GLOBAL_STATE_DIM]
        );
        if (out_callout_mask) {
            compute_callout_mask_env(
                env,
                &out_callout_mask[(size_t)e * TS_MAX_AGENTS * TS_NUM_CALLOUT_ACTS]
            );
        }
    }
}

void ts_batch_step_ex(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    const uint8_t *callouts,
    const uint8_t *postures,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state,
    float *out_rewards,
    uint8_t *out_dones,
    uint8_t *out_callout_mask,
    uint8_t auto_reset
) {
    ts_batch_step_ex2(
        envs,
        n_envs,
        move_dirs,
        aim_deltas,
        stance_acts,
        callouts,
        postures,
        NULL,
        out_self_obs,
        out_ray_obs,
        out_tokens,
        out_token_mask,
        out_rule_card,
        out_global_state,
        out_rewards,
        out_dones,
        out_callout_mask,
        auto_reset
    );
}

void ts_batch_step(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    float *out_self_obs,
    float *out_ray_obs,
    float *out_tokens,
    uint8_t *out_token_mask,
    float *out_rule_card,
    float *out_global_state,
    float *out_rewards,
    uint8_t *out_dones,
    uint8_t auto_reset
) {
    ts_batch_step_ex(
        envs,
        n_envs,
        move_dirs,
        aim_deltas,
        stance_acts,
        NULL,
        NULL,
        out_self_obs,
        out_ray_obs,
        out_tokens,
        out_token_mask,
        out_rule_card,
        out_global_state,
        out_rewards,
        out_dones,
        NULL,
        auto_reset
    );
}

/* ============================================================================
 * Render Snapshot, Map Export & ABI Verification
 * ============================================================================ */

void ts_get_render_snapshot(const TSEnv *env, TSRenderSnapshot *snap) {
    if (!env || !snap) return;
    memset(snap, 0, sizeof(*snap));

    snap->tick = env->tick;
    snap->max_ticks = env->spec.max_ticks;
    snap->fuse_remaining = env->fuse_remaining;
    snap->plant_fuse_ticks = env->spec.plant_fuse_ticks;
    snap->defuse_ticks = env->spec.defuse_ticks;
    snap->armed_site = env->armed_site;
    snap->done = env->done;
    snap->winner = env->stats.winner;
    snap->win_reason = env->stats.win_reason;
    snap->team_size = env->spec.team_size;
    snap->n_agents = env->n_agents;

    snap->site_a[0] = env->site_a_x;
    snap->site_a[1] = env->site_a_y;
    snap->site_a[2] = env->site_a_r;
    snap->site_b[0] = env->site_b_x;
    snap->site_b[1] = env->site_b_y;
    snap->site_b[2] = env->site_b_r;

    snap->site_a_prog = env->site_a_prog;
    snap->site_b_prog = env->site_b_prog;
    snap->defuse_prog = env->defuse_prog;
    snap->fov_deg = env->spec.fov_deg;
    snap->vision_range = env->spec.vision_range;
    snap->rule_flags = env->spec.rule_flags;

    for (int i = 0; i < (int)env->n_agents; ++i) {
        const TSAgent *a = &env->agents[i];
        snap->ax[i] = a->x;
        snap->ay[i] = a->y;
        snap->aaim[i] = a->aim_rad;
        snap->ahp[i] = a->hp;
        snap->amax_hp[i] = a->max_hp;
        snap->astamina[i] = a->stamina;
        snap->ateam[i] = a->team;
        snap->arole[i] = a->role;
        snap->aalive[i] = a->alive;
        snap->asmokes[i] = a->smoke_charges;
        snap->ahe_charges[i] = a->he_charges;
        snap->alast_act[i] = a->last_act;
        snap->aaim_spread[i] = a->spread_rad;
        snap->areload_prog[i] = (a->reload_cd > 0u && a->max_reload > 0u)
            ? ((float)(a->max_reload - a->reload_cd + 1u) / (float)(a->max_reload + 1u))
            : 0.0f;
        snap->aammo[i] = a->ammo;
        snap->amax_ammo[i] = a->max_ammo;
        snap->aweapon[i] = a->weapon;
        snap->asuppression[i] = a->suppression;
        snap->ain_cover[i] = a->in_cover;
        snap->aarmor[i] = a->armor;
        snap->amax_armor[i] = a->max_armor;
        snap->amed_pool[i] = a->med_pool;
        snap->ahas_helmet[i] = a->has_helmet;
        float lx = a->x, ly = a->y;
        int lean_side = 0;
        compute_lean_pose_agent(env, env->tiles, a, &lx, &ly, &lean_side);
        snap->acrouched[i] = a->alive
            ? (uint8_t)((a->crouched ? 1u : 0u) |
                        (lean_side < 0 ? 2u : (lean_side > 0 ? 4u : 0u)) |
                        (a->crouched >= TS_POSTURE_PRONE ? 8u : 0u) |
                        (ts_posture_shift_ticks(a) != 0u ? 16u : 0u) |
                        (ts_get_prone_reveal(a) > 0u ? 32u : 0u) |
                        (ts_is_prone_concealed(a) ? 64u : 0u))
            : 0u;
        snap->avaulting[i] = (a->vault_ticks > 0u) ? 1u : 0u;
        snap->ablind_ticks[i] = a->blind_ticks;
        snap->ahealing_target[i] = a->healing_target;
        snap->ashield_hp[i] = a->shield_hp;
        snap->amax_shield_hp[i] = a->max_shield_hp;
        snap->ashield_up[i] = a->shield_up;
        snap->aactive_slot[i] = a->active_slot;
        snap->aprimary_weapon[i] = a->primary_weapon;
        snap->aprimary_mag[i] = ts_get_primary_mag(a);
        snap->aprimary_reserve[i] = a->primary_reserve;
        snap->apistol_mag[i] = ts_get_pistol_mag(a);
        snap->apistol_reserve[i] = a->pistol_reserve;
        snap->amelee_anim[i] = a->melee_anim_ticks;
        snap->adraw_cd[i] = a->draw_cd;
        snap->ain_smoke[i] = (a->alive && point_inside_smoke(env, a->x, a->y)) ? 1u : 0u;
        snap->aevade_kind[i] = a->evade_kind;
        snap->aevade_ticks[i] = a->evade_ticks;
        snap->agun_ready_cd[i] = a->gun_ready_cd;
        snap->asteady_focus_q8[i] = a->steady_focus_q8;
        snap->adyn_flags[i] = a->dyn_flags;

        if (!a->alive) continue;

        float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
        float fov_rad = clampf(fov_deg, 10.0f, 360.0f) * TS_DEG2RAD;
        float start_ang = a->aim_rad - 0.5f * fov_rad;
        float step_ang = fov_rad / (float)(TS_NUM_RAYS - 1);
        float eff_vr = compute_eff_vision_range(env, a);

        for (int r = 0; r < TS_NUM_RAYS; ++r) {
            float ang = start_ang + (float)r * step_ang;
            float rdx = ts_cosf(ang);
            float rdy = ts_sinf(ang);
            uint8_t ht = TS_TILE_EMPTY;
            float best_d = raycast_tiles(env->tiles, lx, ly, rdx, rdy, eff_vr, &ht, NULL, NULL);
            if ((env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) != 0u) {
                float ts_hit = ts_ray_smoke_cutoff(
                    env, lx, ly, rdx, rdy, best_d, TS_SMOKE_CQB_VIS_RANGE, 0, NULL
                );
                if (ts_hit >= 0.0f && ts_hit < best_d) best_d = ts_hit;
            } else {
                for (int s = 0; s < TS_MAX_SMOKES; ++s) {
                    const TSSmoke *sm = &env->smokes[s];
                    if (!sm->active) continue;
                    float ts_hit = ray_circle_intersect(lx, ly, rdx, rdy, sm->x, sm->y, sm->radius, best_d, 1);
                    if (ts_hit >= 0.0f && ts_hit < best_d) best_d = ts_hit;
                }
            }
            int idx = i * TS_NUM_RAYS + r;
            snap->ray_end_x[idx] = lx + rdx * best_d;
            snap->ray_end_y[idx] = ly + rdy * best_d;
        }
    }

    for (int s = 0; s < TS_MAX_SMOKES; ++s) {
        snap->smoke_xyr[s * 3 + 0] = env->smokes[s].x;
        snap->smoke_xyr[s * 3 + 1] = env->smokes[s].y;
        snap->smoke_xyr[s * 3 + 2] = env->smokes[s].radius;
        snap->smoke_ttl[s] = env->smokes[s].ttl;
        snap->smoke_active[s] = env->smokes[s].active;
    }

    for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
        snap->sound_xyr[s * 3 + 0] = env->sounds[s].x;
        snap->sound_xyr[s * 3 + 1] = env->sounds[s].y;
        snap->sound_xyr[s * 3 + 2] = env->sounds[s].radius;
        snap->sound_ttl[s] = env->sounds[s].ttl;
        snap->sound_kind[s] = env->sounds[s].kind;
        snap->sound_active[s] = env->sounds[s].active;
    }
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) && env->bomb_beep_sound.active) {
        for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
            if (!snap->sound_active[s]) {
                snap->sound_xyr[s * 3 + 0] = env->bomb_beep_sound.x;
                snap->sound_xyr[s * 3 + 1] = env->bomb_beep_sound.y;
                snap->sound_xyr[s * 3 + 2] = env->bomb_beep_sound.radius;
                snap->sound_ttl[s] = env->bomb_beep_sound.ttl;
                snap->sound_kind[s] = env->bomb_beep_sound.kind;
                snap->sound_active[s] = 1u;
                break;
            }
        }
    }
    if ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) != 0u) {
        for (int tm = 0; tm < 2; ++tm) {
            const TSSound *vs = &env->comms.voice_sounds[tm];
            if (!vs->active) continue;
            for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
                if (!snap->sound_active[s]) {
                    snap->sound_xyr[s * 3 + 0] = vs->x;
                    snap->sound_xyr[s * 3 + 1] = vs->y;
                    snap->sound_xyr[s * 3 + 2] = vs->radius;
                    snap->sound_ttl[s] = vs->ttl;
                    snap->sound_kind[s] = vs->kind;
                    snap->sound_active[s] = 1u;
                    break;
                }
            }
        }
    }

    for (int p = 0; p < TS_MAX_PINGS; ++p) {
        snap->ping_xy[p * 2 + 0] = env->pings[p].x;
        snap->ping_xy[p * 2 + 1] = env->pings[p].y;
        snap->ping_team[p] = env->pings[p].team;
        snap->ping_active[p] = env->pings[p].active;
    }

    uint8_t n_tr = (env->tracer_count <= TS_MAX_TRACERS) ? env->tracer_count : TS_MAX_TRACERS;
    snap->tracer_count = n_tr;
    snap->map_dirty = env->map_dirty;
    snap->map_id = ts_resolve_map_id(&env->spec);
    for (int t = 0; t < (int)n_tr; ++t) {
        const TSTracer *tr = &env->tracers[t];
        snap->tracer_xy[t * 4 + 0] = tr->x0;
        snap->tracer_xy[t * 4 + 1] = tr->y0;
        snap->tracer_xy[t * 4 + 2] = tr->x1;
        snap->tracer_xy[t * 4 + 3] = tr->y1;
        snap->tracer_hit_kind[t] = tr->hit_kind;
        snap->tracer_weapon[t] = tr->weapon;
        snap->tracer_team[t] = tr->team;
        snap->tracer_owner[t] = tr->owner;
    }

    for (int f = 0; f < TS_MAX_FLASHES; ++f) {
        snap->flash_xy[f * 2 + 0] = env->flashes[f].x;
        snap->flash_xy[f * 2 + 1] = env->flashes[f].y;
        snap->flash_ttl[f] = env->flashes[f].ttl;
        snap->flash_popped[f] = env->flashes[f].popped;
        snap->flash_team[f] = env->flashes[f].team;
        snap->flash_active[f] = env->flashes[f].active
            ? (uint8_t)(1u | (((uint8_t)(env->flashes[f]._pad & 3u)) << 1u))
            : 0u;
    }

    for (int d = 0; d < TS_MAX_DROPS; ++d) {
        snap->drop_xy[d * 2 + 0] = env->drops[d].x;
        snap->drop_xy[d * 2 + 1] = env->drops[d].y;
        snap->drop_weapon[d] = env->drops[d].weapon;
        snap->drop_ammo[d] = env->drops[d].ammo;
        snap->drop_active[d] = env->drops[d].active;
        snap->drop_reserve[d] = env->drops[d].reserve_ammo;
    }

    snap->stats = env->stats;
}

void ts_get_map_tiles(const TSEnv *env, uint8_t *out_tiles) {
    if (!env || !out_tiles) return;
    memcpy(out_tiles, env->tiles, TS_MAP_CELLS);
}

void ts_batch_get_map_tiles(const TSEnv *envs, int n_envs, uint8_t *out_tiles) {
    if (!envs || n_envs <= 0 || !out_tiles) return;
    for (int e = 0; e < n_envs; ++e) {
        memcpy(&out_tiles[(size_t)e * TS_MAP_CELLS], envs[e].tiles, TS_MAP_CELLS);
    }
}

void ts_get_stats(const TSEnv *env, TSEpisodeStats *out_stats) {
    if (!env || !out_stats) return;
    *out_stats = env->stats;
}

void ts_request_manual_reload(TSEnv *env, int agent_idx) {
    if (!env || env->done) return;
    if (agent_idx < 0 || agent_idx >= (int)env->n_agents) return;
    TSAgent *a = &env->agents[agent_idx];
    if (!ts_can_manual_reload(env, a)) return;
    const TSWeaponSpec *w = &WEAPONS[a->weapon < TS_NUM_WEAPONS ? a->weapon : 0u];
    ts_begin_reload(env, a, w);
    if (a->reload_cd == 0u) return;
    a->idle_no_fire_ticks = 0u;
    a->shield_up = 0u;
    env->stats.reloads_started++;
    uint8_t exposed = ts_reload_is_exposed(env, a, (int)env->n_agents);
    emit_event(env, TS_EV_RELOAD_START, agent_idx, -1, exposed ? TS_EVF_EXPOSED : 0u);
    emit_sound(env, a->x, a->y, 8.0f * env->spec.sound_range_mult, 10u, a->team, TS_SOUND_RELOAD_CLICK, (uint8_t)agent_idx);
}

void ts_request_vault(TSEnv *env, int agent_idx) {
    if (!env || env->done) return;
    if (agent_idx < 0 || agent_idx >= (int)env->n_agents) return;
    const TSAgent *a = &env->agents[agent_idx];
    if (!a->alive || a->vault_ticks > 0u || ts_posture_locked(a)) return;
    /* Map aim_rad to nearest cardinal move_dir (E=1, N=3, W=5, S=7) */
    float ca = ts_cosf(a->aim_rad);
    float sa = ts_sinf(a->aim_rad);
    uint8_t md;
    if (fabsf(ca) >= fabsf(sa)) {
        md = (ca >= 0.0f) ? 1u : 5u;
    } else {
        md = (sa >= 0.0f) ? 7u : 3u;
    }
    try_start_cardinal_vault(env, agent_idx, md);
}

void ts_set_manual_posture(TSEnv *env, int agent_idx, uint8_t posture) {
    if (!env || env->done) return;
    if (agent_idx < 0 || agent_idx >= (int)env->n_agents) return;
    TSAgent *a = &env->agents[agent_idx];
    if (!a->alive) return;
    ts_apply_posture_req(env, a, posture);
    a->spread_rad = compute_spread_rad(env, a);
}

void ts_set_manual_crouch(TSEnv *env, int agent_idx, uint8_t enabled) {
    ts_set_manual_posture(env, agent_idx, enabled ? (uint8_t)TS_POSTURE_CROUCH : (uint8_t)TS_POSTURE_STAND);
}

void ts_request_weapon_swap(TSEnv *env, int agent_idx) {
    if (!env || env->done) return;
    if (agent_idx < 0 || agent_idx >= (int)env->n_agents) return;
    try_scavenge_drop(env, agent_idx, 0);
}

float ts_low_cover_min_z_tiles(
    const uint8_t *tiles,
    float x0, float y0, float z0,
    float x1, float y1, float z_top,
    float *out_hit_t,
    int *out_occluded
) {
    if (!tiles) {
        if (out_hit_t) *out_hit_t = 0.0f;
        if (out_occluded) *out_occluded = 0;
        return 0.0f;
    }
    return ts_low_cover_min_z_ex(tiles, x0, y0, z0, x1, y1, z_top, out_hit_t, out_occluded);
}

float ts_acoustic_occlusion_tiles(
    const uint8_t *tiles,
    float x0, float y0,
    float x1, float y1,
    uint8_t sound_kind,
    float *out_attenuation
) {
    if (!tiles || !(isfinite(x0) && isfinite(y0) && isfinite(x1) && isfinite(y1))) {
        if (out_attenuation) *out_attenuation = 1.0f;
        return 0.0f;
    }
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    float occ = ts_acoustic_occlusion(tiles, x0, y0, x1, y1, dist);
    if (out_attenuation) *out_attenuation = ts_acoustic_attenuation(occ, sound_kind);
    return occ;
}

int ts_sizeof_mutator_spec(void) {
    return (int)sizeof(TSMutatorSpec);
}

int ts_sizeof_render_snapshot(void) {
    return (int)sizeof(TSRenderSnapshot);
}

int ts_sizeof_episode_stats(void) {
    return (int)sizeof(TSEpisodeStats);
}

int ts_sizeof_env(void) {
    return (int)sizeof(TSEnv);
}

int ts_sizeof_event(void) {
    return (int)sizeof(TSEvent);
}

int ts_sizeof_comms_event(void) {
    return (int)sizeof(TSCommsEvent);
}

int ts_sizeof_comms_stats(void) {
    return (int)sizeof(TSCommsStats);
}

int ts_abi_version(void) {
    return TS_ABI_VERSION;
}

/* ============================================================================
 * Phase 2: CTDE event export & bit-exact LDCB snapshot/restore
 * ============================================================================ */

void ts_batch_get_events(const TSEnv *envs, int n_envs, TSEvent *out_events, uint8_t *out_counts) {
    if (!envs || !out_events || !out_counts || n_envs <= 0) return;
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        uint8_t cnt = (env->event_count <= TS_MAX_EVENTS) ? env->event_count : (uint8_t)TS_MAX_EVENTS;
        out_counts[e] = cnt;
        if (cnt > 0u) {
            memcpy(&out_events[(size_t)e * TS_MAX_EVENTS], env->events, (size_t)cnt * sizeof(TSEvent));
        }
    }
}

void ts_batch_get_comms_events(const TSEnv *envs, int n_envs, TSCommsEvent *out_events, uint8_t *out_counts) {
    if (!envs || !out_events || !out_counts || n_envs <= 0) return;
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        uint8_t cnt = (env->comms.event_count <= TS_MAX_COMMS_EVENTS)
            ? env->comms.event_count : (uint8_t)TS_MAX_COMMS_EVENTS;
        out_counts[e] = cnt;
        if (cnt > 0u) {
            memcpy(&out_events[(size_t)e * TS_MAX_COMMS_EVENTS], env->comms.events, (size_t)cnt * sizeof(TSCommsEvent));
        }
    }
}

void ts_batch_get_comms_stats(const TSEnv *envs, int n_envs, TSCommsStats *out_stats) {
    if (!envs || !out_stats || n_envs <= 0) return;
    for (int e = 0; e < n_envs; ++e) {
        out_stats[e] = envs[e].comms.stats;
    }
}

void ts_set_human_caller_seat(TSEnv *env, int agent_idx, uint8_t is_human, uint8_t opt_in_caller) {
    if (!env || agent_idx < 0 || agent_idx >= TS_MAX_AGENTS) return;
    uint32_t bit = 1u << (uint32_t)agent_idx;
    if (is_human) env->comms.human_seat_mask |= bit;
    else env->comms.human_seat_mask &= ~bit;
    if (is_human && opt_in_caller) env->comms.human_caller_optin_mask |= bit;
    else env->comms.human_caller_optin_mask &= ~bit;
    ts_comms_update_callers(env);
}

void ts_batch_get_agent_posture(const TSEnv *envs, int n_envs, uint8_t *out_posture) {
    if (!envs || !out_posture || n_envs <= 0) return;
#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > n_envs) nt = n_envs;
    #pragma omp parallel for schedule(static) if (n_envs >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
        uint8_t *row = &out_posture[(size_t)e * TS_MAX_AGENTS];
        for (int i = 0; i < n_agents; ++i) {
            row[i] = ts_agent_posture_flags(env, env->tiles, &env->agents[i]);
        }
        if (n_agents < TS_MAX_AGENTS) {
            memset(&row[n_agents], 0, (size_t)(TS_MAX_AGENTS - n_agents));
        }
    }
}

void ts_batch_get_auto_posture_flags(const TSEnv *envs, int n_envs, uint8_t *out_flags) {
    if (!envs || !out_flags || n_envs <= 0) return;
#ifdef _OPENMP
    int nt = ts_get_max_threads();
    if (nt > n_envs) nt = n_envs;
    #pragma omp parallel for schedule(static) if (n_envs >= TS_OMP_MIN_OBSERVE && nt > 1) num_threads(nt)
#endif
    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
        uint8_t *row = &out_flags[(size_t)e * TS_MAX_AGENTS];
        for (int i = 0; i < n_agents; ++i) {
            row[i] = ts_agent_auto_posture_flags(&env->agents[i]);
        }
        if (n_agents < TS_MAX_AGENTS) {
            memset(&row[n_agents], 0, (size_t)(TS_MAX_AGENTS - n_agents));
        }
    }
}

int ts_get_env_state(const TSEnv *envs, int env_idx, uint8_t *dst, int dst_bytes) {
    if (!envs || !dst || env_idx < 0 || dst_bytes < (int)sizeof(TSEnv)) return TS_ERR_INVALID_ARG;
    memcpy(dst, &envs[env_idx], sizeof(TSEnv));
    return (int)sizeof(TSEnv);
}

#endif /* !TS_CUDA_CORE_ONLY */

TS_HD_BOTH static inline int ts_validate_call_payload(const TSCallPayload *c) {
    if (c->kind >= TS_NUM_CALLOUT_ACTS) return TS_ERR_INVALID_STATE;
    if (!isfinite(c->anchor_x) || !isfinite(c->anchor_y) ||
        !isfinite(c->sender_x) || !isfinite(c->sender_y)) {
        return TS_ERR_INVALID_STATE;
    }
    return 0;
}

TS_HD_BOTH static inline int ts_validate_env_state(const TSEnv *tmp) {
    if (!tmp) return TS_ERR_INVALID_ARG;
    /* Spec scalars, timers & enum bounds */
    if (!isfinite(tmp->spec.speed_mult) || !isfinite(tmp->spec.hp_mult) ||
        !isfinite(tmp->spec.flank_dmg_mult) || !isfinite(tmp->spec.fov_deg) ||
        !isfinite(tmp->spec.vision_range) || !isfinite(tmp->spec.sound_range_mult) ||
        !isfinite(tmp->spec.radio_range) || !isfinite(tmp->spec.friction) ||
        !isfinite(tmp->spec.smoke_radius)) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->spec.speed_mult <= 0.0f || tmp->spec.hp_mult <= 0.0f ||
        tmp->spec.flank_dmg_mult < 1.0f || tmp->spec.fov_deg <= 0.0f ||
        tmp->spec.vision_range <= 0.0f || tmp->spec.sound_range_mult < 0.0f ||
        tmp->spec.radio_range <= 0.0f || tmp->spec.friction <= 0.0f ||
        tmp->spec.smoke_radius <= 0.0f) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->spec.team_size < 1u || tmp->spec.team_size > TS_MAX_PER_TEAM) return TS_ERR_INVALID_STATE;
    if (tmp->spec.max_ticks == 0u || tmp->spec.capture_ticks == 0u ||
        tmp->spec.defuse_ticks == 0u || tmp->spec.plant_fuse_ticks == 0u) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->spec.action_delay_ticks > 3u || tmp->spec.smoke_duration_s == 0u ||
        tmp->spec.protocol_b_card > 1u || tmp->spec.map_select > TS_MAPSEL_POOL_ALL ||
        tmp->spec.map_id >= TS_NUM_TOTAL_MAPS || tmp->spec.weapon_lock > 5u) {
        return TS_ERR_INVALID_STATE;
    }

    /* Core environment counts, flags, sites & progress */
    if (tmp->n_agents > TS_MAX_AGENTS || tmp->n_agents != 2u * tmp->spec.team_size) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->hist_idx >= 10u || tmp->drop_head >= TS_MAX_DROPS ||
        tmp->event_count > TS_MAX_EVENTS || tmp->event_overflow > 1u ||
        tmp->tracer_count > TS_MAX_TRACERS || tmp->has_active_drops > 1u ||
        tmp->map_dirty > 1u || tmp->done > 1u || tmp->armed_site > 2u) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->fuse_remaining > tmp->spec.plant_fuse_ticks) return TS_ERR_INVALID_STATE;
    if (!isfinite(tmp->site_a_x) || !isfinite(tmp->site_a_y) || !isfinite(tmp->site_a_r) ||
        !isfinite(tmp->site_b_x) || !isfinite(tmp->site_b_y) || !isfinite(tmp->site_b_r) ||
        !isfinite(tmp->site_a_prog) || !isfinite(tmp->site_b_prog) || !isfinite(tmp->defuse_prog) ||
        !isfinite(tmp->armed_x) || !isfinite(tmp->armed_y)) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->site_a_r < 0.0f || tmp->site_b_r < 0.0f ||
        tmp->site_a_prog < 0.0f || tmp->site_a_prog > 1.0f ||
        tmp->site_b_prog < 0.0f || tmp->site_b_prog > 1.0f ||
        tmp->defuse_prog < 0.0f || tmp->defuse_prog > 1.0f) {
        return TS_ERR_INVALID_STATE;
    }
    for (uint32_t c = 0; c < TS_MAP_CELLS; ++c) {
        if (tmp->tiles[c] > TS_TILE_DOOR) return TS_ERR_INVALID_STATE;
    }

    /* Agents: finite floats, vitals/timers, enums & indices */
    for (uint32_t i = 0; i < tmp->n_agents; ++i) {
        const TSAgent *a = &tmp->agents[i];
        if (!isfinite(a->x) || !isfinite(a->y) || !isfinite(a->vx) || !isfinite(a->vy) ||
            !isfinite(a->aim_rad) || !isfinite(a->hp) || !isfinite(a->max_hp) ||
            !isfinite(a->stamina) || !isfinite(a->recoil_bloom) || !isfinite(a->turn_bloom) ||
            !isfinite(a->spread_rad) || !isfinite(a->suppression) || !isfinite(a->armor) ||
            !isfinite(a->max_armor) || !isfinite(a->med_pool) ||
            !isfinite(a->vault_start_x) || !isfinite(a->vault_start_y) ||
            !isfinite(a->vault_end_x) || !isfinite(a->vault_end_y) ||
            !isfinite(a->shield_hp) || !isfinite(a->max_shield_hp) ||
            !isfinite(a->radio_x) || !isfinite(a->radio_y) ||
            !isfinite(a->evade_dx) || !isfinite(a->evade_dy)) {
            return TS_ERR_INVALID_STATE;
        }
        if (a->hp < 0.0f || a->max_hp <= 0.0f || a->hp > a->max_hp + 1e-3f ||
            (a->alive && a->hp <= 0.0f) ||
            a->armor < 0.0f || a->max_armor < 0.0f || a->armor > a->max_armor + 1e-3f ||
            a->shield_hp < 0.0f || a->max_shield_hp < 0.0f || a->shield_hp > a->max_shield_hp + 1e-3f ||
            a->med_pool < 0.0f ||
            a->stamina < -1e-5f || a->stamina > 1.0f + 1e-5f ||
            a->suppression < -1e-5f || a->suppression > 1.0f + 1e-5f) {
            return TS_ERR_INVALID_STATE;
        }
        if (a->team > 1u || a->role > 2u || a->alive > 1u || a->crouched > TS_POSTURE_PRONE ||
            a->has_helmet > 1u || a->in_cover > 1u || a->shield_up > 1u) {
            return TS_ERR_INVALID_STATE;
        }
        if (a->ammo > a->max_ammo || a->delay_head >= 4u) return TS_ERR_INVALID_STATE;
        if (a->weapon >= TS_NUM_WEAPONS || a->primary_weapon >= 3u || a->active_slot >= 3u) {
            return TS_ERR_INVALID_STATE;
        }
        if (a->last_suppressor != 0xFFu && a->last_suppressor >= tmp->n_agents) {
            return TS_ERR_INVALID_STATE;
        }
        if (a->healing_target != -1 &&
            (a->healing_target < 0 || a->healing_target >= (int8_t)tmp->n_agents)) {
            return TS_ERR_INVALID_STATE;
        }
        /* RFC #188 ABI v3 dynamic-movement bounds */
        if (a->evade_kind > 6u || a->evade_ticks > 12u || a->evade_cd > 32u) {
            return TS_ERR_INVALID_STATE;
        }
        /* Team Communication RFC v7 ABI v4 bounds */
        if (a->site_know_state[0] > TS_SITE_KNOW_CLEAR ||
            a->site_know_state[1] > TS_SITE_KNOW_CLEAR ||
            a->last_hit_ttl > TS_HIT_DIR_TTL ||
            a->death_alert_ttl > TS_DEATH_ALERT_TTL) {
            return TS_ERR_INVALID_STATE;
        }
        for (uint32_t k = 0; k < TS_MAX_PER_TEAM; ++k) {
            if (!isfinite(a->mem_enemy_x[k]) || !isfinite(a->mem_enemy_y[k])) {
                return TS_ERR_INVALID_STATE;
            }
        }
    }

    /* World entities: smokes, sounds, pings, flashes, drops, tracers, events & history rings */
    for (uint32_t s = 0; s < TS_MAX_SMOKES; ++s) {
        const TSSmoke *sm = &tmp->smokes[s];
        if (!isfinite(sm->x) || !isfinite(sm->y) || !isfinite(sm->radius)) return TS_ERR_INVALID_STATE;
        if (sm->active > 1u || sm->team > 1u || (sm->active && sm->radius < 0.0f)) return TS_ERR_INVALID_STATE;
    }
    for (uint32_t s = 0; s < TS_MAX_SOUNDS; ++s) {
        const TSSound *sn = &tmp->sounds[s];
        if (!isfinite(sn->x) || !isfinite(sn->y) || !isfinite(sn->radius)) return TS_ERR_INVALID_STATE;
        if (sn->active > 1u || sn->team > 1u || (sn->owner != 0xFFu && sn->owner >= TS_MAX_AGENTS)) {
            return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t p = 0; p < TS_MAX_PINGS; ++p) {
        const TSPing *pg = &tmp->pings[p];
        if (!isfinite(pg->x) || !isfinite(pg->y)) return TS_ERR_INVALID_STATE;
        if (pg->active > 1u || pg->team > 1u) return TS_ERR_INVALID_STATE;
    }
    for (uint32_t f = 0; f < TS_MAX_FLASHES; ++f) {
        const TSFlash *fl = &tmp->flashes[f];
        if (!isfinite(fl->x) || !isfinite(fl->y) || !isfinite(fl->vx) || !isfinite(fl->vy)) {
            return TS_ERR_INVALID_STATE;
        }
        if (fl->active > 1u || fl->popped > 1u || fl->team > 1u || fl->_pad > 2u ||
            (fl->owner != 0xFFu && fl->owner >= TS_MAX_AGENTS)) {
            return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t d = 0; d < TS_MAX_DROPS; ++d) {
        const TSDroppedWeapon *dr = &tmp->drops[d];
        if (!isfinite(dr->x) || !isfinite(dr->y)) return TS_ERR_INVALID_STATE;
        if (dr->active > 1u || (dr->active && dr->weapon >= 3u)) return TS_ERR_INVALID_STATE;
    }
    for (uint32_t t = 0; t < tmp->tracer_count; ++t) {
        const TSTracer *tr = &tmp->tracers[t];
        if (!isfinite(tr->x0) || !isfinite(tr->y0) || !isfinite(tr->x1) || !isfinite(tr->y1)) {
            return TS_ERR_INVALID_STATE;
        }
        if (tr->hit_kind > TS_TRACER_MELEE_MISS || tr->weapon >= TS_NUM_WEAPONS ||
            tr->team > 1u || (tr->owner != 0xFFu && tr->owner >= TS_MAX_AGENTS)) {
            return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t h = 0; h < 10u; ++h) {
        for (uint32_t i = 0; i < TS_MAX_AGENTS; ++i) {
            if (!isfinite(tmp->hist_x[h][i]) || !isfinite(tmp->hist_y[h][i])) return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t e = 0; e < tmp->event_count; ++e) {
        const TSEvent *ev = &tmp->events[e];
        if (!isfinite(ev->x) || !isfinite(ev->y) || ev->kind >= TS_NUM_EVENT_KINDS) {
            return TS_ERR_INVALID_STATE;
        }
    }
    if (!isfinite(tmp->bomb_beep_sound.x) || !isfinite(tmp->bomb_beep_sound.y) ||
        !isfinite(tmp->bomb_beep_sound.radius) || tmp->bomb_beep_sound.active > 1u ||
        tmp->bomb_beep_sound.team > 1u ||
        (tmp->bomb_beep_sound.owner != 0xFFu && tmp->bomb_beep_sound.owner >= TS_MAX_AGENTS)) {
        return TS_ERR_INVALID_STATE;
    }

    /* Stats & terminal-state consistency */
    if (!isfinite(tmp->stats.hp_healed) || !isfinite(tmp->stats.he_enemy_dmg_blue) ||
        !isfinite(tmp->stats.he_enemy_dmg_red) || !isfinite(tmp->stats.he_self_dmg) ||
        !isfinite(tmp->stats.he_ff_dmg)) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->stats.armed_site != tmp->armed_site) return TS_ERR_INVALID_STATE;
    if (tmp->stats.defused > 1u || tmp->stats.detonated > 1u ||
        (tmp->stats.defused && tmp->stats.detonated)) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->stats.win_reason > 5u || tmp->stats.winner < -1 || tmp->stats.winner > 2) {
        return TS_ERR_INVALID_STATE;
    }
    if (!tmp->done) {
        if (tmp->stats.winner != -1 || tmp->stats.win_reason != 0u ||
            tmp->stats.defused || tmp->stats.detonated) {
            return TS_ERR_INVALID_STATE;
        }
    } else if (tmp->stats.win_reason == 0u) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->stats.defused && (!tmp->done || tmp->stats.winner != 1 || tmp->stats.win_reason != 4u)) {
        return TS_ERR_INVALID_STATE;
    }
    if (tmp->stats.detonated && (!tmp->done || tmp->stats.winner != 0 || tmp->stats.win_reason != 3u)) {
        return TS_ERR_INVALID_STATE;
    }

    /* Team Communication RFC v7 ABI v5: TSCommsState ring indices, speakers & payloads */
    const TSCommsState *cs = &tmp->comms;
    if (cs->event_count > TS_MAX_COMMS_EVENTS || cs->event_overflow > 1u) return TS_ERR_INVALID_STATE;
    if ((cs->caller_idx[0] != 0xFFu && cs->caller_idx[0] >= tmp->n_agents) ||
        (cs->caller_idx[1] != 0xFFu && cs->caller_idx[1] >= tmp->n_agents)) {
        return TS_ERR_INVALID_STATE;
    }
    for (uint32_t n = 0; n < TS_VOICE_MAX_NETS; ++n) {
        const TSVoiceNet *net = &cs->nets[n];
        if (net->tx_active > 1u || net->tx_direct_done > 1u || net->keyup_active > 1u) {
            return TS_ERR_INVALID_STATE;
        }
        if ((net->tx_speaker != 0xFFu && net->tx_speaker >= tmp->n_agents) ||
            (net->tx_addressee != 0xFFu && net->tx_addressee >= tmp->n_agents)) {
            return TS_ERR_INVALID_STATE;
        }
        if (ts_validate_call_payload(&net->active_call) != 0) return TS_ERR_INVALID_STATE;
        const TSPendingCall *ep = &cs->caller_extra_pending[n];
        if (ep->active > 1u || (ep->addressee != 0xFFu && ep->addressee >= tmp->n_agents)) {
            return TS_ERR_INVALID_STATE;
        }
        if (ts_validate_call_payload(&ep->call) != 0) return TS_ERR_INVALID_STATE;
    }
    for (uint32_t i = 0; i < TS_MAX_AGENTS; ++i) {
        if (cs->rx_call_count[i] > TS_VOICE_MAX_RX_CALLS ||
            cs->heard_head[i] >= TS_VOICE_MAX_HEARD_TRACK ||
            cs->repeat_head[i] >= TS_VOICE_MAX_REPEAT_TRACK ||
            cs->last_outcome[i] > TS_OUTCOME_DROPPED ||
            cs->dead_auto_queued[i] > 1u) {
            return TS_ERR_INVALID_STATE;
        }
        if (!isfinite(cs->death_seen_x[i]) || !isfinite(cs->death_seen_y[i])) {
            return TS_ERR_INVALID_STATE;
        }
        const TSPendingCall *pc = &cs->pending[i];
        if (pc->active > 1u || (pc->addressee != 0xFFu && pc->addressee >= tmp->n_agents)) {
            return TS_ERR_INVALID_STATE;
        }
        if (ts_validate_call_payload(&pc->call) != 0) return TS_ERR_INVALID_STATE;
        for (uint32_t r = 0; r < TS_VOICE_MAX_RX_CALLS; ++r) {
            if (ts_validate_call_payload(&cs->rx_calls[i][r]) != 0) return TS_ERR_INVALID_STATE;
        }
        for (uint32_t h = 0; h < TS_VOICE_MAX_HEARD_TRACK; ++h) {
            if (!isfinite(cs->heard_x[i][h]) || !isfinite(cs->heard_y[i][h])) {
                return TS_ERR_INVALID_STATE;
            }
        }
        for (uint32_t r = 0; r < TS_VOICE_MAX_REPEAT_TRACK; ++r) {
            if (cs->repeat_hist[i][r].kind >= TS_NUM_CALLOUT_ACTS) return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t t = 0; t < 2u; ++t) {
        if (ts_validate_call_payload(&cs->standing_cmd[t]) != 0) return TS_ERR_INVALID_STATE;
        const TSSound *vs = &cs->voice_sounds[t];
        if (!isfinite(vs->x) || !isfinite(vs->y) || !isfinite(vs->radius)) return TS_ERR_INVALID_STATE;
        if (vs->active > 1u || vs->team > 1u || (vs->owner != 0xFFu && vs->owner >= TS_MAX_AGENTS)) {
            return TS_ERR_INVALID_STATE;
        }
    }
    for (uint32_t e = 0; e < cs->event_count; ++e) {
        const TSCommsEvent *ce = &cs->events[e];
        if (!isfinite(ce->anchor_x) || !isfinite(ce->anchor_y)) return TS_ERR_INVALID_STATE;
        if (ce->kind >= TS_NUM_CALLOUT_ACTS || ce->outcome > TS_COMMS_EV_MASK_FAILED ||
            ce->team > 1u || ce->net_id >= TS_VOICE_MAX_NETS ||
            (ce->speaker != 0xFFu && ce->speaker >= TS_MAX_AGENTS) ||
            (ce->addressee != 0xFFu && ce->addressee >= TS_MAX_AGENTS)) {
            return TS_ERR_INVALID_STATE;
        }
    }
    return 0;
}

TS_HD static inline void ts_prepare_retake_state_env(TSEnv *env, uint64_t seed) {
    rng_seed(env->rng_state, seed);
    env->event_count = 0u;
    env->event_overflow = 0u;
    memset(env->events, 0, sizeof(env->events));
    env->tracer_count = 0u;
    memset(env->tracers, 0, sizeof(env->tracers));
    memset(&env->stats, 0, sizeof(env->stats));
    env->stats.armed_site = env->armed_site;
    env->stats.winner = -1;
    env->stats.win_reason = 0u;
    /* Team Communication RFC v7 §6.9: clear K2 ring, bomb beep & K4/K5 voice net, and set defenders' K6 armed-site knowledge. */
    memset(env->k2_vis_ring, 0, sizeof(env->k2_vis_ring));
    memset(env->k2_death_ring, 0, sizeof(env->k2_death_ring));
    memset(&env->bomb_beep_sound, 0, sizeof(env->bomb_beep_sound));
    ts_comms_reset_state(env, 1);
    ts_comms_update_callers(env);
    if (env->armed_site != 0u && env->armed_x == 0.0f && env->armed_y == 0.0f) {
        env->armed_x = (env->armed_site == 1u) ? env->site_a_x : env->site_b_x;
        env->armed_y = (env->armed_site == 1u) ? env->site_a_y : env->site_b_y;
    }
    const int n_ag = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    for (int i = 0; i < n_ag; ++i) {
        TSAgent *a = &env->agents[i];
        a->k2_tick_death_mask = 0u;
        a->site_quiet_ticks[0] = 0u;
        a->site_quiet_ticks[1] = 0u;
        for (int s = 0; s < 2; ++s) {
            a->site_know_state[s] = TS_SITE_KNOW_UNKNOWN;
            a->site_know_age[s] = 0u;
            for (int p = 0; p < 9; ++p) a->site_vis_age[s][p] = 255u;
        }
        if (env->armed_site == 1u) {
            a->site_know_state[0] = TS_SITE_KNOW_ARMED;
            a->site_know_age[0] = 0u;
            if (a->team == 0u) a->site_know_state[1] = TS_SITE_KNOW_CLEAR;
        } else if (env->armed_site == 2u) {
            a->site_know_state[1] = TS_SITE_KNOW_ARMED;
            a->site_know_age[1] = 0u;
            if (a->team == 0u) a->site_know_state[0] = TS_SITE_KNOW_CLEAR;
        }
    }
}

#ifndef TS_CUDA_CORE_ONLY
int ts_set_env_state(TSEnv *envs, int env_idx, const uint8_t *src, int src_bytes) {
    if (!envs || !src || env_idx < 0 || src_bytes < (int)sizeof(TSEnv)) return TS_ERR_INVALID_ARG;
    TSEnv tmp;
    memcpy(&tmp, src, sizeof(TSEnv));
    int vrc = ts_validate_env_state(&tmp);
    if (vrc != 0) return vrc;
    memcpy(&envs[env_idx], &tmp, sizeof(TSEnv));
    return (int)sizeof(TSEnv);
}

/* ============================================================================
 * Phase 3 Slice 3B: Snapshot Retake Helpers, Targeted Observe & Sidecar BFS
 * ============================================================================ */

int ts_reseed_env_rng(TSEnv *envs, int env_idx, uint64_t seed) {
    if (!envs || env_idx < 0) return -1;
    rng_seed(envs[env_idx].rng_state, seed);
    return 0;
}

int ts_prepare_retake_state(TSEnv *envs, int env_idx, uint64_t seed) {
    if (!envs || env_idx < 0) return -1;
    ts_prepare_retake_state_env(&envs[env_idx], seed);
    return 0;
}

int ts_get_env_spec(const TSEnv *envs, int env_idx, TSMutatorSpec *out_spec) {
    if (!envs || !out_spec || env_idx < 0) return -1;
    memcpy(out_spec, &envs[env_idx].spec, sizeof(TSMutatorSpec));
    return 0;
}

void ts_observe_env(
    const TSEnv *envs, int env_idx,
    float *out_self_obs, float *out_ray_obs, float *out_tokens,
    uint8_t *out_token_mask, float *out_rule_card, float *out_global_state
) {
    if (!envs || env_idx < 0 ||
        !out_self_obs || !out_ray_obs || !out_tokens ||
        !out_token_mask || !out_rule_card || !out_global_state) {
        return;
    }
    observe_env(
        &envs[env_idx],
        out_self_obs,
        out_ray_obs,
        out_tokens,
        out_token_mask,
        out_rule_card,
        out_global_state
    );
}

static void compute_single_site_bfs_with_q(
    const uint8_t *tiles,
    int dim,
    float site_x,
    float site_y,
    float site_r,
    int smooth_nav,
    uint8_t *out_dist,
    uint16_t *bfs_q
) {
    memset(out_dist, TS_BFS_UNREACHABLE, TS_MAP_CELLS);
    int qh = 0, qt = 0;

    const float r2 = site_r * site_r;
    for (int y = 1; y < dim - 1; ++y) {
        float cy = (float)y + 0.5f;
        float dy = cy - site_y;
        float dy2 = dy * dy;
        if (dy2 > r2) continue;
        int row = y * TS_MAP_W;
        for (int x = 1; x < dim - 1; ++x) {
            if (ts_bfs_cell_in_site_seed(tiles, x, y, site_x, site_y, r2)) {
                int idx = row + x;
                out_dist[idx] = 0u;
                bfs_q[qt++] = (uint16_t)idx;
            }
        }
    }

    if (qt == 0) {
        int idx = ts_bfs_fallback_seed_idx(dim, site_x, site_y);
        out_dist[idx] = 0u;
        bfs_q[qt++] = (uint16_t)idx;
    }

    while (qh < qt) {
        int cur = (int)bfs_q[qh++];
        uint8_t d = out_dist[cur];
        uint8_t nd = (d < 254u) ? (uint8_t)(d + 1u) : 254u;
        int cx = cur % TS_MAP_W;
        int cy = cur / TS_MAP_W;
        const int nxs[4] = { cx + 1, cx - 1, cx, cx };
        const int nys[4] = { cy, cy, cy + 1, cy - 1 };
        for (int k = 0; k < 4; ++k) {
            int nx = nxs[k];
            int ny = nys[k];
            if (nx < 1 || nx >= dim - 1 || ny < 1 || ny >= dim - 1) continue;
            int nidx = ny * TS_MAP_W + nx;
            if (out_dist[nidx] != TS_BFS_UNREACHABLE) continue;
            if (!ts_bfs_can_step_cardinal(tiles, cur, nidx, nx - cx, smooth_nav)) continue;
            out_dist[nidx] = nd;
            bfs_q[qt++] = (uint16_t)nidx;
        }
    }

    /* Single pass over interior LOW_COVER cells: min of valid (non-LOW_COVER) 4-neighbors < 255 + 1 */
    if (!smooth_nav) {
        for (int y = 1; y < dim - 1; ++y) {
            int row = y * TS_MAP_W;
            for (int x = 1; x < dim - 1; ++x) {
                int idx = row + x;
                if (tiles[idx] != TS_TILE_LOW_COVER) continue;
                uint8_t nd = ts_bfs_low_cover_neighbor_dist(tiles, out_dist, idx);
                if (nd < TS_BFS_UNREACHABLE) {
                    out_dist[idx] = nd;
                }
            }
        }
    }
}

static void compute_single_site_bfs(
    const uint8_t *tiles,
    int dim,
    float site_x,
    float site_y,
    float site_r,
    int smooth_nav,
    uint8_t *out_dist
) {
    uint16_t bfs_q[TS_MAP_CELLS];
    compute_single_site_bfs_with_q(tiles, dim, site_x, site_y, site_r, smooth_nav, out_dist, bfs_q);
}

int ts_compute_site_bfs(const TSEnv *env, uint8_t *out_dist_a, uint8_t *out_dist_b) {
    if (!env || !out_dist_a || !out_dist_b) return -1;
    const int smooth_nav = ((env->spec.rule_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
    const int dim = ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    compute_single_site_bfs(env->tiles, dim, env->site_a_x, env->site_a_y, env->site_a_r, smooth_nav, out_dist_a);
    compute_single_site_bfs(env->tiles, dim, env->site_b_x, env->site_b_y, env->site_b_r, smooth_nav, out_dist_b);
    return 0;
}

void ts_batch_compute_site_bfs(
    const TSEnv *envs, int n_envs, const uint8_t *dirty_mask, uint8_t *out_dists
) {
    if (!envs || !out_dists || n_envs <= 0) return;

    TSActiveIndices active;
    ts_collect_active_indices(&active, n_envs, dirty_mask);
    if (active.count == 0) return;
    if (active.count < 0) {
        for (int e = 0; e < n_envs; ++e) {
            if (dirty_mask[e] != 0u) {
                uint8_t *base = &out_dists[(size_t)e * 2u * TS_MAP_CELLS];
                ts_compute_site_bfs(&envs[e], base, base + TS_MAP_CELLS);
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
        uint8_t *base = &out_dists[(size_t)e * 2u * TS_MAP_CELLS];
        ts_compute_site_bfs(&envs[e], base, base + TS_MAP_CELLS);
    }

    ts_release_active_indices(&active);
}

#endif /* !TS_CUDA_CORE_ONLY */

TS_HD static inline uint8_t sample_agent_bfs(const TSAgent *a, const uint8_t *bfs_map) {
    int tx = (int)floorf(a->x);
    int ty = (int)floorf(a->y);
    uint8_t d = TS_BFS_UNREACHABLE;
    if ((unsigned)tx < TS_MAP_W && (unsigned)ty < TS_MAP_H) {
        d = bfs_map[ty * TS_MAP_W + tx];
    }
    if (d == TS_BFS_UNREACHABLE && a->vault_ticks > 0u) {
        int vx = (int)floorf(a->vault_end_x);
        int vy = (int)floorf(a->vault_end_y);
        if ((unsigned)vx < TS_MAP_W && (unsigned)vy < TS_MAP_H) {
            d = bfs_map[vy * TS_MAP_W + vx];
        }
    }
    if (d == TS_BFS_UNREACHABLE && (unsigned)tx < TS_MAP_W && (unsigned)ty < TS_MAP_H) {
        TS_LOCAL_CONST int c_dx[4] = { 1, -1, 0, 0 };
        TS_LOCAL_CONST int c_dy[4] = { 0,  0, 1, -1 };
        uint8_t min_n = TS_BFS_UNREACHABLE;
        for (int k = 0; k < 4; ++k) {
            int nx = tx + c_dx[k];
            int ny = ty + c_dy[k];
            if ((unsigned)nx >= TS_MAP_W || (unsigned)ny >= TS_MAP_H) continue;
            uint8_t nd = bfs_map[ny * TS_MAP_W + nx];
            if (nd < min_n) min_n = nd;
        }
        if (min_n < TS_BFS_UNREACHABLE) {
            d = (min_n < 254u) ? (uint8_t)(min_n + 1u) : 254u;
        }
    }
    return d;
}

#ifndef TS_CUDA_CORE_ONLY
void ts_batch_query_site_bfs(
    const TSEnv *envs, int n_envs, const uint8_t *site_bfs,
    uint8_t *out_dist_a, uint8_t *out_dist_b, uint8_t *out_armed_dist
) {
    if (!envs || !site_bfs || n_envs <= 0) return;
    if (!out_dist_a && !out_dist_b && !out_armed_dist) return;

    for (int e = 0; e < n_envs; ++e) {
        const TSEnv *env = &envs[e];
        const uint8_t *bfs_a = &site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
        const uint8_t *bfs_b = bfs_a + TS_MAP_CELLS;
        const uint8_t armed = env->armed_site;
        const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
        const size_t row_off = (size_t)e * TS_MAX_AGENTS;

        if (!out_dist_a && !out_dist_b && armed != 1u && armed != 2u) {
            memset(&out_armed_dist[row_off], TS_BFS_UNREACHABLE, TS_MAX_AGENTS);
            continue;
        }

        for (int i = 0; i < TS_MAX_AGENTS; ++i) {
            if (i >= n_agents || !env->agents[i].alive) {
                if (out_dist_a) out_dist_a[row_off + (size_t)i] = TS_BFS_UNREACHABLE;
                if (out_dist_b) out_dist_b[row_off + (size_t)i] = TS_BFS_UNREACHABLE;
                if (out_armed_dist) out_armed_dist[row_off + (size_t)i] = TS_BFS_UNREACHABLE;
                continue;
            }
            const TSAgent *a = &env->agents[i];
            uint8_t da = (out_dist_a || (out_armed_dist && armed == 1u))
                ? sample_agent_bfs(a, bfs_a) : TS_BFS_UNREACHABLE;
            uint8_t db = (out_dist_b || (out_armed_dist && armed == 2u))
                ? sample_agent_bfs(a, bfs_b) : TS_BFS_UNREACHABLE;
            if (out_dist_a) out_dist_a[row_off + (size_t)i] = da;
            if (out_dist_b) out_dist_b[row_off + (size_t)i] = db;
            if (out_armed_dist) {
                out_armed_dist[row_off + (size_t)i] =
                    (armed == 1u) ? da : ((armed == 2u) ? db : TS_BFS_UNREACHABLE);
            }
        }
    }
}

#endif /* !TS_CUDA_CORE_ONLY */
