/* ============================================================================
 * TactiSwarm 2D — CUDA-Resident Vectorized Tactical Engine (libtactiswarm_cuda.so)
 *
 * Includes the single authoritative single-env core from sim/tactiswarm_core.c
 * (with TS_CUDA_CORE_ONLY) so constants, ABI structs, map generators (Maps 0..9),
 * 60 Hz substepped physics, ballistics, flashes, doors, shields, vision/LOS,
 * geodesic BFS, and static navigation features stay strictly aligned with C99.
 *
 * Compiled with strict IEEE-754 FP determinism (--fmad=false --prec-div=true
 * --prec-sqrt=true; no --use_fast_math) matching C99 -ffp-contract=off -fno-fast-math.
 *
 * All hot-path kernels accept the caller's PyTorch cudaStream_t directly and write
 * straight into preallocated PyTorch CUDA tensors with zero host round-trips.
 * ============================================================================ */

#define TS_CUDA_CORE_ONLY
#include "tactiswarm_core.c"

#include <cuda_runtime.h>
#include <stdio.h>

static_assert(sizeof(TSMutatorSpec) == 64, "CUDA TSMutatorSpec must be exactly 64 bytes");
static_assert(sizeof(TSAgent) == 352, "CUDA TSAgent must be exactly 352 bytes");
static_assert(sizeof(TSDroppedWeapon) == 12, "CUDA TSDroppedWeapon must be exactly 12 bytes");
static_assert(TS_SELF_OBS_DIM == 69, "CUDA TS_SELF_OBS_DIM must be 69");
static_assert(TS_TOKEN_DIM == 24, "CUDA TS_TOKEN_DIM must be 24");
static_assert(TS_NAV_OBS_DIM == 32, "CUDA TS_NAV_OBS_DIM must be 32");
static_assert(sizeof(TSCommsEvent) == 24, "CUDA TSCommsEvent must be exactly 24 bytes");
static_assert(sizeof(TSCommsStats) == 128, "CUDA TSCommsStats must be exactly 128 bytes");
static_assert(sizeof(TSCommsState) == 7680, "CUDA TSCommsState must be exactly 7680 bytes");
static_assert(sizeof(TSEnv) == 55424, "CUDA TSEnv must be exactly 55424 bytes");
static_assert(sizeof(TSEnv) % 64 == 0, "CUDA TSEnv must be 64-byte aligned");
static_assert(offsetof(TSEnv, spec) == 0, "TSEnv::spec must be at offset 0 for zero-D2H spec sync");
static_assert(offsetof(TSEnv, tiles) % 16 == 0, "TSEnv::tiles must be 16-byte aligned for uint4 shared loads");
static_assert(sizeof(TSEvent) == 16, "CUDA TSEvent must be exactly 16 bytes");
static_assert(sizeof(TSEpisodeStats) == 180, "CUDA TSEpisodeStats must be exactly 180 bytes");
static_assert(TS_NUM_EVENT_KINDS == 17, "CUDA TS_NUM_EVENT_KINDS must remain 17");
static_assert(TS_MAP_CELLS == 128 * 128 && (TS_MAP_CELLS % 128 == 0), "BFS saturation handles 128 cells per thread across 128 threads");
static_assert(TS_MAX_AGENTS <= 32, "k_batch_compute_audio_obs uses 32 threads (1 thread per agent)");

struct ScopedCudaDevice {
    int prev_dev;
    bool switched;
    cudaError_t err;
    explicit ScopedCudaDevice(int target_dev) : prev_dev(-1), switched(false), err(cudaSuccess) {
        err = cudaGetDevice(&prev_dev);
        if (err == cudaSuccess && prev_dev != target_dev) {
            err = cudaSetDevice(target_dev);
            if (err == cudaSuccess) switched = true;
        }
    }
    ~ScopedCudaDevice() {
        if (switched && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }
    bool ok() const { return err == cudaSuccess; }
};

#define TS_CUDA_SCRATCH_CAP 512

struct TSCudaBatch {
    int n_envs;
    int device_id;
    TSEnv *d_envs;                  /* [n_envs] */
    TSMutatorSpec *d_specs;         /* [n_envs] */
    uint64_t *d_seeds;              /* [n_envs] */
    uint8_t *d_mask;                /* [n_envs] */
    int *d_idx_buf;                 /* [n_envs] for batched stats gather */
    TSEpisodeStats *d_stats_buf;    /* [n_envs] for batched stats gather */
    TSEvent *d_events_buf;          /* [n_envs * TS_MAX_EVENTS] lazy */
    uint8_t *d_event_counts_buf;    /* [n_envs] lazy */
    TSCommsEvent *d_comms_events_buf;    /* [n_envs * TS_MAX_COMMS_EVENTS] lazy */
    uint8_t *d_comms_event_counts_buf;   /* [n_envs] lazy */
    TSCommsStats *d_comms_stats_buf;     /* [n_envs] lazy */
    uint8_t *d_posture_buf;         /* [n_envs * TS_MAX_AGENTS] lazy */
    uint8_t *d_static_tiles;        /* [n_envs * TS_MAP_CELLS] lazy */
    uint8_t *d_site_bfs;            /* [n_envs * 2 * TS_MAP_CELLS] lazy */
    uint8_t *d_bfs_dirty;           /* [n_envs] on device */
    uint8_t *d_static_dirty;        /* [n_envs] on device */
    uint8_t *d_region_bfs_dirty;    /* [n_envs] on device */
    TSEnv *d_scratch_envs;          /* [n_scratch_envs] lazy, capped at TS_CUDA_SCRATCH_CAP */
    int n_scratch_envs;
};

static inline cudaStream_t to_stream(void *cuda_stream) {
    return reinterpret_cast<cudaStream_t>(cuda_stream);
}

/* ============================================================================
 * Device Kernels
 * ============================================================================ */

/* Per-env reset kernel: 1 block of 1 thread per env (skips unmasked slots immediately). */
__global__ void k_batch_reset(
    TSEnv *envs,
    int n_envs,
    const TSMutatorSpec *specs,
    const uint64_t *seeds,
    const uint8_t *reset_mask,
    uint8_t *bfs_dirty,
    uint8_t *static_dirty,
    uint8_t *region_bfs_dirty
) {
    int e = blockIdx.x;
    if (e >= n_envs) return;
    if (reset_mask != nullptr && reset_mask[e] == 0u) return;
    if (threadIdx.x == 0) {
        reset_env(&envs[e], &specs[e], seeds[e]);
        if (bfs_dirty != nullptr) bfs_dirty[e] = 1u;
        if (static_dirty != nullptr) static_dirty[e] = 1u;
        if (region_bfs_dirty != nullptr) region_bfs_dirty[e] = 1u;
    }
}

__global__ void k_batch_step_physics(
    TSEnv *envs,
    int n_envs,
    const uint8_t *move_dirs,
    const uint8_t *aim_deltas,
    const uint8_t *stance_acts,
    const uint8_t *callouts,
    const uint8_t *postures,
    float *out_rewards,
    uint8_t *out_dones,
    uint8_t auto_reset,
    uint8_t *bfs_dirty,
    uint8_t *static_dirty,
    uint8_t *region_bfs_dirty
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;

    TSEnv *env = &envs[e];
    float *rew = &out_rewards[(size_t)e * TS_MAX_AGENTS * TS_NUM_REW_COMPS];

    step_env(
        env,
        &move_dirs[(size_t)e * TS_MAX_AGENTS],
        &aim_deltas[(size_t)e * TS_MAX_AGENTS],
        &stance_acts[(size_t)e * TS_MAX_AGENTS],
        (callouts != nullptr) ? &callouts[(size_t)e * TS_MAX_AGENTS] : nullptr,
        (postures != nullptr) ? &postures[(size_t)e * TS_MAX_AGENTS] : nullptr,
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
        if (bfs_dirty != nullptr) bfs_dirty[e] = 1u;
        if (static_dirty != nullptr) static_dirty[e] = 1u;
        if (region_bfs_dirty != nullptr) region_bfs_dirty[e] = 1u;
    }
}

/* 1 thread per (env, agent) slot: eliminates the outer agent loop so nvcc 12.8 cannot
 * hoist the loop counter into a warp-uniform register (UR) across divergent alive/dead
 * CALL.REL.NOINC branches (which caused UISETP.NE to skip past 24 and walk OOB), and
 * runs up to 24x faster on GPU. */
__global__ void k_batch_compute_callout_mask(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_callout_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_envs * TS_MAX_AGENTS;
    if (idx >= total || out_callout_mask == nullptr) return;
    int e = idx / TS_MAX_AGENTS;
    int i = idx % TS_MAX_AGENTS;
    const TSEnv *env = &envs[e];
    uint8_t *row = &out_callout_mask[(size_t)idx * TS_NUM_CALLOUT_ACTS];
    row[TS_CALLOUT_SILENT] = 1u;
    const int comms_on = ((env->spec.rule_flags & TS_RULE_TEAM_COMMS) != 0u);
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    if (!comms_on || i >= n_agents || !env->agents[i].alive) {
        for (int c = 1; c < TS_NUM_CALLOUT_ACTS; ++c) {
            row[c] = 0u;
        }
        return;
    }
    for (int c = 1; c < TS_NUM_CALLOUT_ACTS; ++c) {
        row[c] = (uint8_t)ts_comms_build_call_candidate(
            env, i, (uint8_t)c, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
        );
    }
}

/* Block-parallel observation kernel: 1 block of 256 threads per environment.
 * Caches the 4 KB tile grid in shared memory, precomputes exact CPU rotation-recurrence
 * ray directions, casts all n_alive * 24 DDA rays in parallel, and builds per-agent
 * honest-view self_obs & entity tokens in parallel using shared-memory LOS. */
__device__ static void observe_env_block(
    const TSEnv *env,
    float *self_obs,        /* [TS_MAX_AGENTS, TS_SELF_OBS_DIM] */
    float *ray_obs,         /* [TS_MAX_AGENTS, TS_NUM_RAYS, TS_RAY_FEAT_DIM] */
    float *tokens,          /* [TS_MAX_AGENTS, TS_MAX_TOKENS, TS_TOKEN_DIM] */
    uint8_t *token_mask,    /* [TS_MAX_AGENTS, TS_MAX_TOKENS] */
    float *rule_card,       /* [TS_RULE_CARD_DIM] */
    float *global_state     /* [TS_GLOBAL_STATE_DIM] */
) {
    const int tid = threadIdx.x;
    const int n_agents = (int)env->n_agents;
    const int ts = (int)env->spec.team_size;
    const uint32_t flags = env->spec.rule_flags;

    __shared__ alignas(16) uint8_t s_tiles[TS_MAP_CELLS];
    __shared__ float s_a_cos[TS_MAX_AGENTS];
    __shared__ float s_a_sin[TS_MAX_AGENTS];
    __shared__ float s_a_chf[TS_MAX_AGENTS];
    __shared__ float s_eff_vr[TS_MAX_AGENTS];
    __shared__ int s_alive_ids[TS_MAX_AGENTS];
    __shared__ int s_n_alive;
    /* Engine-keyed team naming (blue=team 0=displayed Red attackers, red=team 1=
     * displayed Blue defenders); see TEAM NAMING in tactiswarm_core.c. */
    __shared__ int s_blue_alive;
    __shared__ int s_red_alive;
    __shared__ int s_act_smokes[TS_MAX_SMOKES];
    __shared__ int s_n_act_smokes;
    __shared__ int s_act_sounds[TS_MAX_SOUNDS];
    __shared__ int s_n_act_sounds;
    __shared__ int s_act_pings[TS_MAX_PINGS];
    __shared__ int s_n_act_pings;
    __shared__ float s_eye_x[TS_MAX_AGENTS];
    __shared__ float s_eye_y[TS_MAX_AGENTS];
    __shared__ int s_lean[TS_MAX_AGENTS];
    __shared__ float s_rdx[TS_MAX_AGENTS * TS_NUM_RAYS];
    __shared__ float s_rdy[TS_MAX_AGENTS * TS_NUM_RAYS];

    /* 1. Coalesced 128-bit load of TS_MAP_CELLS-byte tile grid */
    for (int k = tid; k < (TS_MAP_CELLS / 16); k += 256) {
        reinterpret_cast<uint4 *>(s_tiles)[k] = reinterpret_cast<const uint4 *>(env->tiles)[k];
    }
    __syncthreads();

    /* 2. Parallel zeroing of output slices matching C99 observe_env */
    for (int idx = tid; idx < TS_MAX_AGENTS * TS_SELF_OBS_DIM; idx += 256) {
        self_obs[idx] = 0.0f;
    }
    for (int idx = tid; idx < TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM; idx += 256) {
        ray_obs[idx] = 0.0f;
    }
    const int tok_floats = n_agents * TS_MAX_TOKENS * TS_TOKEN_DIM;
    for (int idx = tid; idx < tok_floats; idx += 256) {
        tokens[idx] = 0.0f;
    }
    for (int idx = tid; idx < TS_MAX_AGENTS * TS_MAX_TOKENS; idx += 256) {
        token_mask[idx] = 0u;
    }
    if (tid < TS_GLOBAL_STATE_DIM) {
        global_state[tid] = 0.0f;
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

    if (tid == 0) {
        fill_rule_card(&env->spec, rule_card, 0);

        int blue_alive = 0, red_alive = 0, n_alive = 0;
        for (int i = 0; i < n_agents; ++i) {
            const TSAgent *a = &env->agents[i];
            if (a->alive) {
                if (a->team == 0u) blue_alive++;
                else red_alive++;
                s_a_cos[i] = ts_cosf(a->aim_rad);
                s_a_sin[i] = ts_sinf(a->aim_rad);
                float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
                s_a_chf[i] = ts_cosf(clampf(fov_deg, 10.0f, 360.0f) * 0.5f * TS_DEG2RAD);
                s_eff_vr[i] = compute_eff_vision_range(env, a);
                compute_lean_pose_agent(env, s_tiles, a, &s_eye_x[i], &s_eye_y[i], &s_lean[i]);
                s_alive_ids[n_alive++] = i;
            }
        }
        s_n_alive = n_alive;
        s_blue_alive = blue_alive;
        s_red_alive = red_alive;

        int n_sm = 0;
        for (int s = 0; s < TS_MAX_SMOKES; ++s) {
            if (env->smokes[s].active) s_act_smokes[n_sm++] = s;
        }
        s_n_act_smokes = n_sm;

        int n_sn = 0;
        for (int s = 0; s < TS_MAX_SOUNDS; ++s) {
            if (env->sounds[s].active) s_act_sounds[n_sn++] = s;
        }
        s_n_act_sounds = n_sn;

        int n_pg = 0;
        for (int p = 0; p < TS_MAX_PINGS; ++p) {
            if (env->pings[p].active) s_act_pings[n_pg++] = p;
        }
        s_n_act_pings = n_pg;
    }

    __syncthreads();

    const int n_alive = s_n_alive;
    const int blue_alive = s_blue_alive;
    const int red_alive = s_red_alive;
    const int n_act_smokes = s_n_act_smokes;
    const int n_act_sounds = s_n_act_sounds;
    const int n_act_pings = s_n_act_pings;

    /* 3. Per-alive-agent self_obs + exact rotation-recurrence ray directions + global_state */
    if (tid < n_alive) {
        const int ai = tid;
        const int i = s_alive_ids[ai];
        const TSAgent *a = &env->agents[i];
        float *so = &self_obs[i * TS_SELF_OBS_DIM];
        const float ca = s_a_cos[i];
        const float sa = s_a_sin[i];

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
        so[36] = compute_cover_obs(env, s_tiles, a, s_lean[i]);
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
        so[48] = (a->max_shield_hp > 0.0f) ? (a->shield_hp / a->max_shield_hp) : 0.0f;
        so[49] = a->shield_up ? 1.0f : 0.0f;
        ts_fill_cqb_self_obs(env, a, so);
        ts_fill_dyn_self_obs(env, a, so);
        ts_fill_comms_self_obs(env, i, a, so);

        /* Precompute exact rotation-recurrence ray directions matching C99 observe_env */
        float fov_deg = env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3 ? a->role : 0];
        float fov_rad = clampf(fov_deg, 10.0f, 360.0f) * TS_DEG2RAD;
        float start_ang = a->aim_rad - 0.5f * fov_rad;
        float step_ang = fov_rad / (float)(TS_NUM_RAYS - 1);
        float rdx = ts_cosf(start_ang);
        float rdy = ts_sinf(start_ang);
        float step_c = ts_cosf(step_ang);
        float step_s = ts_sinf(step_ang);
        const int rbase = ai * TS_NUM_RAYS;
        for (int r = 0; r < TS_NUM_RAYS; ++r) {
            s_rdx[rbase + r] = rdx;
            s_rdy[rbase + r] = rdy;
            float nrdx = rdx * step_c - rdy * step_s;
            float nrdy = rdx * step_s + rdy * step_c;
            rdx = nrdx;
            rdy = nrdy;
        }
    } else if (tid == 32) {
        /* Write privileged CTDE global_state concurrently with self_obs */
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

    __syncthreads();

    /* 4. Massively parallel 24-ray DDA + smoke + agent fan (240 rays in parallel for 5v5) */
    const int total_rays = n_alive * TS_NUM_RAYS;
    for (int idx = tid; idx < total_rays; idx += 256) {
        const int ai = idx / TS_NUM_RAYS;
        const int r = idx - ai * TS_NUM_RAYS;
        const int i = s_alive_ids[ai];
        const TSAgent *a = &env->agents[i];
        const float eff_vr = s_eff_vr[i];
        const float eye_x = s_eye_x[i];
        const float eye_y = s_eye_y[i];
        const float rdx = s_rdx[idx];
        const float rdy = s_rdy[idx];

        uint8_t ht = TS_TILE_EMPTY;
        float best_d = raycast_tiles(s_tiles, eye_x, eye_y, rdx, rdy, eff_vr, &ht, nullptr, nullptr);
        float hit_type = (ht == TS_TILE_WALL) ? 0.2f
                       : ((ht == TS_TILE_THIN_COVER) ? 0.4f
                       : ((ht == TS_TILE_DOOR) ? 0.5f : 0.0f));

        if ((env->spec.rule_flags & TS_RULE_SMOKE_CQB_LOS) != 0u) {
            if (n_act_smokes > 0) {
                float ts_hit = ts_ray_smoke_cutoff_list(
                    env, s_act_smokes, n_act_smokes, eye_x, eye_y, rdx, rdy,
                    best_d, TS_SMOKE_CQB_VIS_RANGE, 0, nullptr
                );
                if (ts_hit >= 0.0f &&
                    (ts_hit < best_d || (ts_hit <= best_d + 1e-5f && ht == TS_TILE_EMPTY))) {
                    best_d = ts_hit;
                    hit_type = 0.6f;
                }
            }
        } else {
            for (int si = 0; si < n_act_smokes; ++si) {
                const TSSmoke *sm = &env->smokes[s_act_smokes[si]];
                float ts_hit = ray_circle_intersect(eye_x, eye_y, rdx, rdy, sm->x, sm->y, sm->radius, best_d, 1);
                if (ts_hit >= 0.0f && ts_hit < best_d) {
                    best_d = ts_hit;
                    hit_type = 0.6f;
                }
            }
        }

        for (int aj = 0; aj < n_alive; ++aj) {
            int j = s_alive_ids[aj];
            if (j == i) continue;
            const TSAgent *other = &env->agents[j];
            const float spot_vr = ts_target_spot_range(env, a, other, eff_vr);
            const float lim_j = (spot_vr < eff_vr) ? spot_vr : (eff_vr + TS_AGENT_RADIUS);
            float dx = s_eye_x[j] - eye_x;
            float dy = s_eye_y[j] - eye_y;
            if (dx * dx + dy * dy > lim_j * lim_j) continue;
            if (low_cover_occludes_z(s_tiles, eye_x, eye_y, ts_agent_sight_z(a),
                                     s_eye_x[j], s_eye_y[j], ts_agent_sight_z(other))) {
                continue; /* hidden under sandbags or prone-concealed beyond spot_vr */
            }
            float ta = ray_circle_intersect(
                eye_x, eye_y, rdx, rdy, s_eye_x[j], s_eye_y[j], TS_AGENT_RADIUS, best_d, 0
            );
            if (ta >= 0.0f && ta < best_d) {
                best_d = ta;
                hit_type = (other->team == a->team) ? 0.8f : 1.0f;
            }
        }

        float *ro = &ray_obs[i * TS_NUM_RAYS * TS_RAY_FEAT_DIM];
        ro[r * TS_RAY_FEAT_DIM + 0] = best_d * inv_vr;
        ro[r * TS_RAY_FEAT_DIM + 1] = hit_type;
    }

    /* 5. Parallel per-alive-agent honest-view entity tokens (using shared-memory LOS) */
    if (tid < n_alive) {
        const int i = s_alive_ids[tid];
        const TSAgent *a = &env->agents[i];
        const float ca = s_a_cos[i];
        const float sa = s_a_sin[i];
        const int blinded = (a->blind_ticks > 0u);
        const float eff_vr = s_eff_vr[i];
        const float eff_vr2 = eff_vr * eff_vr;
        const float bvr = ts_blind_vision_range(env, a);
        const float blind_r2 = bvr * bvr;
        const float eye_x = s_eye_x[i];
        const float eye_y = s_eye_y[i];

        float *tok_base = &tokens[i * TS_MAX_TOKENS * TS_TOKEN_DIM];
        uint8_t *msk_base = &token_mask[i * TS_MAX_TOKENS];
        int tok_cnt = 0;

        /* 5.1 Allies */
        for (int aj = 0; aj < n_alive; ++aj) {
            int j = s_alive_ids[aj];
            if (j == i) continue;
            const TSAgent *ally = &env->agents[j];
            if (ally->team != a->team) continue;

            int visible = 0;
            float dx = s_eye_x[j] - eye_x;
            float dy = s_eye_y[j] - eye_y;
            float d2 = dx * dx + dy * dy;
            if (d2 <= eff_vr2) {
                if (d2 < 1e-6f) {
                    visible = 1;
                } else {
                    float inv_d = 1.0f / sqrtf(d2);
                    if ((ca * dx + sa * dy) * inv_d >= s_a_chf[i]) {
                        visible = has_los_tiles_z(env, s_tiles, eye_x, eye_y, ts_agent_sight_z(a),
                                                  s_eye_x[j], s_eye_y[j], ts_agent_sight_z(ally), nullptr, nullptr);
                    }
                }
            }

            if (visible) {
                int slot_idx = tok_cnt;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_ALLY,
                    eye_x, eye_y, ca, sa, s_eye_x[j], s_eye_y[j],
                    ally->hp / fmaxf(1.0f, ally->max_hp),
                    ally->vx * 0.1f, ally->vy * 0.1f,
                    s_a_cos[j] * ca + s_a_sin[j] * sa, ally->suppression
                );
                if ((flags & TS_RULE_TEAM_COMMS) && tok_cnt > slot_idx) {
                    ts_fill_k3_ally_extras(env, ally, &tok_base[slot_idx * TS_TOKEN_DIM]);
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
                            const TSPing *pg = &env->pings[s_act_pings[pi]];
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
                        ? (s_a_cos[j] * ca + s_a_sin[j] * sa) : 0.0f;
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ALLY,
                        a->x, a->y, ca, sa, ally->radio_x, ally->radio_y,
                        ally->hp / fmaxf(1.0f, ally->max_hp),
                        0.0f, 0.0f, radio_f14, ally->suppression
                    );
                    if ((flags & TS_RULE_TEAM_COMMS) && tok_cnt > slot_idx) {
                        ts_fill_k3_ally_extras(env, ally, &tok_base[slot_idx * TS_TOKEN_DIM]);
                    }
                }
            }
        }

        /* 5.2 Enemies, HE warnings, calls, smokes, sounds & pings */
        const uint16_t obs_mem_max = (flags & TS_RULE_TACTICAL_REALISM)
            ? (uint16_t)TS_MEM_MAX_AGE_REALISM
            : (uint16_t)TS_MEM_MAX_AGE;
        const float sm_max_ttl = fmaxf(1.0f, (float)(env->spec.smoke_duration_s * TS_POLICY_HZ));
        const int enemy_base = (a->team == 0u) ? ts : 0;

        if ((flags & TS_RULE_TEAM_COMMS) != 0u) {
            /* RFC Team Communication v7 §6.6 explicit 10-tier token priority order */
            if (flags & TS_RULE_HE_GRENADES) {
                const float warn_r = TS_HE_WARN_RADIUS * env->spec.sound_range_mult;
                for (int f = 0; f < TS_MAX_FLASHES; ++f) {
                    const TSFlash *fl = &env->flashes[f];
                    if (!fl->active || fl->popped || fl->_pad != TS_CANISTER_HE) continue;
                    if (fl->ttl > TS_HE_WARN_TICKS && fl->bounces >= 2u) continue;
                    float eff_r = 0.0f;
                    if (ts_acoustic_hear_check(
                            s_tiles, flags, a->x, a->y, fl->x, fl->y,
                            (uint8_t)TS_SOUND_HE_WARN, warn_r, &eff_r, nullptr)) {
                        push_token(
                            tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                            a->x, a->y, ca, sa, fl->x, fl->y,
                            eff_r * (1.0f / 30.0f),
                            fl->vx * 0.1f, fl->vy * 0.1f,
                            (float)TS_SOUND_HE_WARN * 0.5f,
                            (float)fl->ttl / (float)TS_HE_FUSE_TICKS
                        );
                    }
                }
            }

            uint16_t vis_k_mask = 0u;
            for (int k = 0; k < ts; ++k) {
                int j = enemy_base + k;
                const TSAgent *en = &env->agents[j];
                int visible = 0;
                if (en->alive) {
                    float dx = s_eye_x[j] - eye_x;
                    float dy = s_eye_y[j] - eye_y;
                    float d2 = dx * dx + dy * dy;
                    const float spot_vr = ts_target_spot_range(env, a, en, eff_vr);
                    if (d2 <= spot_vr * spot_vr) {
                        if (d2 < 1e-6f) {
                            visible = 1;
                        } else {
                            float inv_d = 1.0f / sqrtf(d2);
                            if ((ca * dx + sa * dy) * inv_d >= s_a_chf[i]) {
                                int sm_blk = 0;
                                visible = has_los_tiles_z(env, s_tiles, eye_x, eye_y, ts_agent_sight_z(a),
                                                          s_eye_x[j], s_eye_y[j], ts_agent_sight_z(en), &sm_blk, nullptr);
                                if (!visible && (flags & TS_RULE_TACTICAL_REALISM) &&
                                    sm_blk && ts_get_muzzle_reveal(en) > 0u) {
                                    visible = 1;
                                }
                                if (!visible && ts_prone_muzzle_flash_visible(
                                        env, s_tiles, a, en, eye_x, eye_y, s_eye_x[j], s_eye_y[j])) {
                                    visible = 1;
                                }
                            }
                        }
                    }
                }
                if (visible) {
                    vis_k_mask |= (uint16_t)(1u << (uint32_t)k);
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_VIS,
                        eye_x, eye_y, ca, sa, s_eye_x[j], s_eye_y[j],
                        en->hp / fmaxf(1.0f, en->max_hp),
                        en->vx * 0.1f, en->vy * 0.1f,
                        s_a_cos[j] * ca + s_a_sin[j] * sa, en->suppression
                    );
                }
            }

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
                if (a->mem_enemy_age[k] >= obs_mem_max) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) != 0u) continue;
                if (blinded) {
                    float mdx = a->mem_enemy_x[k] - a->x;
                    float mdy = a->mem_enemy_y[k] - a->y;
                    if (mdx * mdx + mdy * mdy > blind_r2) continue;
                }
                int slot_idx = tok_cnt;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_MEM,
                    a->x, a->y, ca, sa, a->mem_enemy_x[k], a->mem_enemy_y[k],
                    0.5f, 0.0f, 0.0f, 0.0f,
                    (float)a->mem_enemy_age[k] / (float)obs_mem_max
                );
                if (tok_cnt > slot_idx) ts_fill_k2_mem_extras(a, k, &tok_base[slot_idx * TS_TOKEN_DIM]);
            }

            /* 6. Teammate shared enemy memory (src == 1) */
            for (int k = 0; k < ts; ++k) {
                if ((vis_k_mask & (1u << (uint32_t)k)) != 0u) continue;
                if (a->mem_enemy_age[k] >= obs_mem_max) continue;
                if (((a->mem_enemy_src_mask >> (uint32_t)k) & 1u) == 0u) continue;
                if (blinded) {
                    float mdx = a->mem_enemy_x[k] - a->x;
                    float mdy = a->mem_enemy_y[k] - a->y;
                    if (mdx * mdx + mdy * mdy > blind_r2) continue;
                }
                int slot_idx = tok_cnt;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_MEM,
                    a->x, a->y, ca, sa, a->mem_enemy_x[k], a->mem_enemy_y[k],
                    0.5f, 0.0f, 0.0f, 0.0f,
                    (float)a->mem_enemy_age[k] / (float)obs_mem_max
                );
                if (tok_cnt > slot_idx) ts_fill_k2_mem_extras(a, k, &tok_base[slot_idx * TS_TOKEN_DIM]);
            }

            /* 7. Nearby active smokes */
            for (int si = 0; si < n_act_smokes; ++si) {
                const TSSmoke *sm = &env->smokes[s_act_smokes[si]];
                float dx = sm->x - a->x;
                float dy = sm->y - a->y;
                float lim = eff_vr + sm->radius;
                if (dx * dx + dy * dy <= lim * lim) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SMOKE,
                        a->x, a->y, ca, sa, sm->x, sm->y,
                        sm->radius * 0.1f, 0.0f, 0.0f,
                        (float)sm->ttl / sm_max_ttl,
                        (sm->team == a->team) ? 1.0f : -1.0f
                    );
                }
            }

            /* 8. Other received calls (3..5) */
            for (int r = 3; r < rx_n; ++r) {
                ts_comms_push_call_token(tok_base, msk_base, &tok_cnt, a, ca, sa, &env->comms.rx_calls[i][r]);
            }

            /* 9. Team pings (f11 = 1.0f) */
            for (int pi = 0; pi < n_act_pings; ++pi) {
                const TSPing *pg = &env->pings[s_act_pings[pi]];
                if (pg->team != a->team) continue;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_PING,
                    a->x, a->y, ca, sa, pg->x, pg->y,
                    1.0f, 0.0f, 0.0f, 0.0f,
                    (float)pg->ttl * (1.0f / 80.0f)
                );
            }

            /* 10. Heard sound rings (bomb beep, voice sounds, regular sounds with 0.7x traffic dulling) */
            if (env->bomb_beep_sound.active) {
                const TSSound *bs = &env->bomb_beep_sound;
                float eff_r = 0.0f;
                if (ts_acoustic_hear_check(
                        s_tiles, flags, a->x, a->y, bs->x, bs->y,
                        bs->kind, bs->radius, &eff_r, nullptr)) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                        a->x, a->y, ca, sa, bs->x, bs->y,
                        eff_r * (1.0f / 30.0f), 0.0f, 0.0f,
                        (float)bs->kind * 0.5f,
                        (float)bs->ttl * (1.0f / 16.0f)
                    );
                }
            }
            for (int tm = 0; tm < 2; ++tm) {
                const TSSound *vs = &env->comms.voice_sounds[tm];
                if (!vs->active || vs->owner == (uint8_t)i) continue;
                float eff_r = 0.0f;
                if (ts_acoustic_hear_check(
                        s_tiles, flags, a->x, a->y, vs->x, vs->y,
                        vs->kind, vs->radius, &eff_r, nullptr)) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                        a->x, a->y, ca, sa, vs->x, vs->y,
                        eff_r * (1.0f / 30.0f), 0.0f, 0.0f,
                        (float)vs->kind * 0.5f,
                        (float)vs->ttl * (1.0f / 16.0f)
                    );
                }
            }
            for (int si = 0; si < n_act_sounds && tok_cnt < TS_MAX_TOKENS; ++si) {
                const TSSound *sn = &env->sounds[s_act_sounds[si]];
                if (ts_sound_is_self_filtered(sn->kind) && sn->owner == (uint8_t)i) continue;
                float hr = ts_agent_hear_radius(env, i, sn->kind, sn->radius);
                float eff_r = 0.0f;
                if (ts_acoustic_hear_check(
                        s_tiles, flags, a->x, a->y, sn->x, sn->y,
                        sn->kind, hr, &eff_r, nullptr)) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                        a->x, a->y, ca, sa, sn->x, sn->y,
                        eff_r * (1.0f / 30.0f), 0.0f, 0.0f,
                        (float)sn->kind * 0.5f,
                        (float)sn->ttl * (1.0f / 16.0f)
                    );
                }
            }
        } else {
            /* Legacy token order when TS_RULE_TEAM_COMMS is off (bit-identical to pre-comms engine) */
            for (int k = 0; k < ts; ++k) {
                int j = enemy_base + k;
                const TSAgent *en = &env->agents[j];
                int visible = 0;
                if (en->alive) {
                    float dx = s_eye_x[j] - eye_x;
                    float dy = s_eye_y[j] - eye_y;
                    float d2 = dx * dx + dy * dy;
                    const float spot_vr = ts_target_spot_range(env, a, en, eff_vr);
                    if (d2 <= spot_vr * spot_vr) {
                        if (d2 < 1e-6f) {
                            visible = 1;
                        } else {
                            float inv_d = 1.0f / sqrtf(d2);
                            if ((ca * dx + sa * dy) * inv_d >= s_a_chf[i]) {
                                int sm_blk = 0;
                                visible = has_los_tiles_z(env, s_tiles, eye_x, eye_y, ts_agent_sight_z(a),
                                                          s_eye_x[j], s_eye_y[j], ts_agent_sight_z(en), &sm_blk, nullptr);
                                if (!visible && (flags & TS_RULE_TACTICAL_REALISM) &&
                                    sm_blk && ts_get_muzzle_reveal(en) > 0u) {
                                    visible = 1;
                                }
                                if (!visible && ts_prone_muzzle_flash_visible(
                                        env, s_tiles, a, en, eye_x, eye_y, s_eye_x[j], s_eye_y[j])) {
                                    visible = 1;
                                }
                            }
                        }
                    }
                }

                if (visible) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_VIS,
                        eye_x, eye_y, ca, sa, s_eye_x[j], s_eye_y[j],
                        en->hp / fmaxf(1.0f, en->max_hp),
                        en->vx * 0.1f, en->vy * 0.1f,
                        s_a_cos[j] * ca + s_a_sin[j] * sa, en->suppression
                    );
                } else if (a->mem_enemy_age[k] < obs_mem_max) {
                    if (blinded) {
                        float mdx = a->mem_enemy_x[k] - a->x;
                        float mdy = a->mem_enemy_y[k] - a->y;
                        if (mdx * mdx + mdy * mdy > blind_r2) continue;
                    }
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_ENEMY_MEM,
                        a->x, a->y, ca, sa, a->mem_enemy_x[k], a->mem_enemy_y[k],
                        0.5f, 0.0f, 0.0f, 0.0f,
                        (float)a->mem_enemy_age[k] / (float)obs_mem_max
                    );
                }
            }

            if (flags & TS_RULE_HE_GRENADES) {
                const float warn_r = TS_HE_WARN_RADIUS * env->spec.sound_range_mult;
                for (int f = 0; f < TS_MAX_FLASHES; ++f) {
                    const TSFlash *fl = &env->flashes[f];
                    if (!fl->active || fl->popped || fl->_pad != TS_CANISTER_HE) continue;
                    if (fl->ttl > TS_HE_WARN_TICKS && fl->bounces >= 2u) continue;
                    float eff_r = 0.0f;
                    if (ts_acoustic_hear_check(
                            s_tiles, flags, a->x, a->y, fl->x, fl->y,
                            (uint8_t)TS_SOUND_HE_WARN, warn_r, &eff_r, nullptr)) {
                        push_token(
                            tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                            a->x, a->y, ca, sa, fl->x, fl->y,
                            eff_r * (1.0f / 30.0f),
                            fl->vx * 0.1f, fl->vy * 0.1f,
                            (float)TS_SOUND_HE_WARN * 0.5f,
                            (float)fl->ttl / (float)TS_HE_FUSE_TICKS
                        );
                    }
                }
            }

            for (int si = 0; si < n_act_smokes; ++si) {
                const TSSmoke *sm = &env->smokes[s_act_smokes[si]];
                float dx = sm->x - a->x;
                float dy = sm->y - a->y;
                float lim = eff_vr + sm->radius;
                if (dx * dx + dy * dy <= lim * lim) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SMOKE,
                        a->x, a->y, ca, sa, sm->x, sm->y,
                        sm->radius * 0.1f, 0.0f, 0.0f,
                        (float)sm->ttl / sm_max_ttl,
                        (sm->team == a->team) ? 1.0f : -1.0f
                    );
                }
            }

            for (int si = 0; si < n_act_sounds && tok_cnt < TS_MAX_TOKENS; ++si) {
                const TSSound *sn = &env->sounds[s_act_sounds[si]];
                if (ts_sound_is_self_filtered(sn->kind) && sn->owner == (uint8_t)i) continue;
                float eff_r = 0.0f;
                if (ts_acoustic_hear_check(
                        s_tiles, flags, a->x, a->y, sn->x, sn->y,
                        sn->kind, sn->radius, &eff_r, nullptr)) {
                    push_token(
                        tok_base, msk_base, &tok_cnt, TS_TOK_SOUND,
                        a->x, a->y, ca, sa, sn->x, sn->y,
                        eff_r * (1.0f / 30.0f), 0.0f, 0.0f,
                        (float)sn->kind * 0.5f,
                        (float)sn->ttl * (1.0f / 16.0f)
                    );
                }
            }

            for (int pi = 0; pi < n_act_pings; ++pi) {
                const TSPing *pg = &env->pings[s_act_pings[pi]];
                if (pg->team != a->team) continue;
                push_token(
                    tok_base, msk_base, &tok_cnt, TS_TOK_PING,
                    a->x, a->y, ca, sa, pg->x, pg->y,
                    1.0f, 0.0f, 0.0f, 0.0f,
                    (float)pg->ttl * (1.0f / 80.0f)
                );
            }
        }
    }
}

__global__ void k_batch_observe(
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
    int e = blockIdx.x;
    if (e >= n_envs) return;
    if (observe_mask != nullptr && observe_mask[e] == 0u) return;

    observe_env_block(
        &envs[e],
        &out_self_obs[(size_t)e * TS_MAX_AGENTS * TS_SELF_OBS_DIM],
        &out_ray_obs[(size_t)e * TS_MAX_AGENTS * TS_NUM_RAYS * TS_RAY_FEAT_DIM],
        &out_tokens[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS * TS_TOKEN_DIM],
        &out_token_mask[(size_t)e * TS_MAX_AGENTS * TS_MAX_TOKENS],
        &out_rule_card[(size_t)e * TS_RULE_CARD_DIM],
        &out_global_state[(size_t)e * TS_GLOBAL_STATE_DIM]
    );
}

__global__ void k_observe_single_env(
    const TSEnv *envs,
    int env_idx,
    float *out_self_obs_slot,
    float *out_ray_obs_slot,
    float *out_tokens_slot,
    uint8_t *out_token_mask_slot,
    float *out_rule_card_slot,
    float *out_global_state_slot
) {
    observe_env_block(
        &envs[env_idx],
        out_self_obs_slot,
        out_ray_obs_slot,
        out_tokens_slot,
        out_token_mask_slot,
        out_rule_card_slot,
        out_global_state_slot
    );
}

/* Level-synchronous 128-thread block-parallel geodesic BFS in shared memory.
 * Bit-identical to C99 compute_single_site_bfs (exact 4-connected shortest path
 * capped at 254 + interior LOW_COVER 4-neighbor pass), ~75x faster on GPU than 1 thread. */
__device__ static void compute_single_site_bfs_block(
    const uint8_t *s_tiles,
    int dim,
    float site_x,
    float site_y,
    float site_r,
    int smooth_nav,
    uint8_t *s_dist,
    int *s_changed,
    uint8_t *out_dist
) {
    const int tid = threadIdx.x;
    const float r2 = site_r * site_r;
    const int max_idx = dim * TS_MAP_W;

    /* 1. Initialize s_dist to 255 and seed walkable cells inside site_r at distance 0 */
    if (tid == 0) *s_changed = 0;
    __syncthreads();
    for (int idx = tid; idx < TS_MAP_CELLS; idx += 128) {
        uint8_t d = TS_BFS_UNREACHABLE;
        if (idx < max_idx) {
            int x = idx & (TS_MAP_W - 1);
            int y = idx >> 7;
            if (x >= 1 && x < dim - 1 && y >= 1 && y < dim - 1) {
                float dx = ((float)x + 0.5f) - site_x;
                float dy = ((float)y + 0.5f) - site_y;
                if (dx * dx + dy * dy <= r2 && !tile_blocks_bfs_doors_open(s_tiles[idx])) {
                    d = 0u;
                    atomicExch(s_changed, 1);
                }
            }
        }
        s_dist[idx] = d;
    }
    __syncthreads();

    /* Fallback if no walkable cell fell inside site_r (mirrors C99 compute_single_site_bfs_with_q) */
    if (*s_changed == 0) {
        if (tid == 0) {
            int sx = (int)floorf(site_x);
            int sy = (int)floorf(site_y);
            if (sx < 1) sx = 1;
            if (sx > dim - 2) sx = dim - 2;
            if (sy < 1) sy = 1;
            if (sy > dim - 2) sy = dim - 2;
            s_dist[sy * TS_MAP_W + sx] = 0u;
        }
        __syncthreads();
    }

    /* 2. Level-synchronous wave expansion across 128 threads in shared memory */
    for (uint32_t level = 0u; level < 254u; ++level) {
        if (tid == 0) *s_changed = 0;
        __syncthreads();

        const uint8_t cur_d = (uint8_t)level;
        const uint8_t nxt_d = (uint8_t)(level + 1u);
        int local_changed = 0;

        for (int idx = tid; idx < max_idx; idx += 128) {
            if (s_dist[idx] != TS_BFS_UNREACHABLE) continue;
            int x = idx & (TS_MAP_W - 1);
            int y = idx >> 7;
            if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
            if (tile_blocks_bfs_doors_open(s_tiles[idx])) continue;
            if ((s_dist[idx + 1] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + 1, 1))) ||
                (s_dist[idx - 1] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - 1, -1))) ||
                (s_dist[idx + TS_MAP_W] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + TS_MAP_W, 0))) ||
                (s_dist[idx - TS_MAP_W] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - TS_MAP_W, 0)))) {
                s_dist[idx] = nxt_d;
                local_changed = 1;
            }
        }
        if (local_changed) {
            atomicExch(s_changed, 1);
        }
        __syncthreads();
        if (*s_changed == 0) break;
    }

    /* If any frontier remained at level 254, saturate remaining reachable interior cells to 254.
     * Two-phase register-buffered expansion (128 cells/thread -> 4 x 32-bit masks) avoids shared-memory
     * read/write races and handles arbitrary maze path lengths up to TS_MAP_CELLS. */
    if (*s_changed != 0) {
        constexpr int MASK_WORDS = (TS_MAP_CELLS / 128) / 32;
        for (int pass = 0; pass < TS_MAP_CELLS; ++pass) {
            if (tid == 0) *s_changed = 0;
            __syncthreads();
            uint32_t mark_mask[MASK_WORDS];
            #pragma unroll 1
            for (int w = 0; w < MASK_WORDS; ++w) mark_mask[w] = 0u;
            #pragma unroll 1
            for (int w = 0; w < MASK_WORDS; ++w) {
                #pragma unroll 1
                for (int bit = 0; bit < 32; ++bit) {
                    int idx = tid + (w * 32 + bit) * 128;
                    if (idx >= max_idx) break;
                    if (s_dist[idx] != TS_BFS_UNREACHABLE) continue;
                    int x = idx & (TS_MAP_W - 1);
                    int y = idx >> 7;
                    if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
                    if (tile_blocks_bfs_doors_open(s_tiles[idx])) continue;
                    if ((s_dist[idx + 1] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + 1, 1))) ||
                        (s_dist[idx - 1] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - 1, -1))) ||
                        (s_dist[idx + TS_MAP_W] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + TS_MAP_W, 0))) ||
                        (s_dist[idx - TS_MAP_W] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - TS_MAP_W, 0)))) {
                        mark_mask[w] |= (1u << bit);
                    }
                }
            }
            __syncthreads();
            int any = 0;
            #pragma unroll 1
            for (int w = 0; w < MASK_WORDS; ++w) {
                uint32_t m = mark_mask[w];
                if (m != 0u) {
                    any = 1;
                    while (m != 0u) {
                        int bit = __ffs((int)m) - 1;
                        s_dist[tid + (w * 32 + bit) * 128] = 254u;
                        m &= (m - 1u);
                    }
                }
            }
            if (any) atomicExch(s_changed, 1);
            __syncthreads();
            if (*s_changed == 0) break;
        }
    }

    /* 3. Parallel LOW_COVER pass: min of valid non-LOW_COVER 4-neighbors < 255 + 1 */
    if (!smooth_nav) {
        for (int idx = tid; idx < max_idx; idx += 128) {
            if (s_tiles[idx] != TS_TILE_LOW_COVER) continue;
            int x = idx & (TS_MAP_W - 1);
            int y = idx >> 7;
            if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
            uint8_t min_n = TS_BFS_UNREACHABLE;
            const int nidxs[4] = { idx + 1, idx - 1, idx + TS_MAP_W, idx - TS_MAP_W };
            for (int k = 0; k < 4; ++k) {
                int nidx = nidxs[k];
                if (s_tiles[nidx] == TS_TILE_LOW_COVER) continue;
                uint8_t nd = s_dist[nidx];
                if (nd < min_n) min_n = nd;
            }
            if (min_n < TS_BFS_UNREACHABLE) {
                s_dist[idx] = (min_n < 254u) ? (uint8_t)(min_n + 1u) : 254u;
            }
        }
        __syncthreads();
    }

    /* 4. Coalesced 128-bit store s_dist -> out_dist */
    for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
        reinterpret_cast<uint4 *>(out_dist)[k] = reinterpret_cast<const uint4 *>(s_dist)[k];
    }
    __syncthreads();
}

/* Block-parallel BFS & pre-mutator static nav cache kernel (128 threads/block). */
__global__ void k_batch_update_nav_cache(
    const TSEnv *envs,
    int n_envs,
    int need_static_tiles,
    int need_site_bfs,
    uint8_t *bfs_dirty,
    uint8_t *static_dirty,
    uint8_t *out_static_tiles,
    uint8_t *out_site_bfs,
    TSEnv *scratch_envs,
    int strict_static_tiles
) {
    __shared__ alignas(16) uint8_t s_tiles[TS_MAP_CELLS];
    __shared__ alignas(16) uint8_t s_dist[TS_MAP_CELLS];
    __shared__ int s_changed;
    __shared__ float s_site_params[6];
    const int tid = threadIdx.x;

    for (int e = blockIdx.x; e < n_envs; e += gridDim.x) {
        const uint32_t e_flags = envs[e].spec.rule_flags;
        const int smooth_nav = ((e_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
        const int e_dim = ts_map_logical_dim(ts_resolve_map_id_impl(&envs[e].spec));
        bool do_static = (need_static_tiles != 0) && (
            static_dirty == nullptr ||
            static_dirty[e] != 0u ||
            (strict_static_tiles != 0 && (e_flags & TS_RULE_BALANCED_SPAWNS) != 0u)
        );
        bool do_bfs = (need_site_bfs != 0) && (bfs_dirty == nullptr || bfs_dirty[e] != 0u);
        if (!do_static && !do_bfs) continue;

        if (need_static_tiles != 0) {
            const TSEnv *env = &envs[e];
            /* Fast path: when env is freshly reset (tick==0, !map_dirty) and only
             * non-obstacle rule flags are set (BALANCED_SPAWNS only moves spawn pads,
             * TACTICAL_REALISM leaves tiles untouched), env->tiles has identical
             * obstacle geometry & site coords/radii for raycast_move_tiles and BFS.
             * Diagnostic ts_cuda_get_static_tiles passes strict_static_tiles=1 so
             * spawn-pad tiles match CPU rule_flags=0 bit-for-bit. */
            /* Both BALANCED_SPAWNS and TACTICAL_REALISM preserve walls/cover/doors/sites/BFS,
             * and static cache reconstruction also preserves TS_RULE_BALANCED_SPAWNS so live
             * tick==0 tiles match reconstructed static tiles bit-for-bit across CPU/CUDA/retake. */
            (void)strict_static_tiles;
            const uint32_t non_obstacle_mask =
                TS_RULE_BALANCED_SPAWNS | TS_RULE_TACTICAL_REALISM |
                TS_RULE_EGO_MOVE_FRAME | TS_RULE_LIVE_SWEPT_NAV |
                TS_RULE_SHOTGUN_SHELL_RELOAD | TS_RULE_LEGACY_DEFUSE |
                TS_RULE_SMOOTH_NAV | TS_RULE_FINE_AIM | TS_RULE_HUMAN_CONT_AIM |
                TS_RULE_SMOKE_CQB_LOS | TS_RULE_AMMO_CQB | TS_RULE_HE_GRENADES |
                TS_RULE_DYNAMIC_MOVEMENT | TS_RULE_TEAM_COMMS | TS_RULE_COMMS_VOICE_ONLY |
                TS_RULE_LEGACY_ACOUSTICS | TS_RULE_LEGACY_FLASH;
            const bool can_reuse_live =
                (env->tick == 0u) &&
                (env->map_dirty == 0u) &&
                ((env->spec.rule_flags & ~non_obstacle_mask) == 0u);

            if (can_reuse_live) {
                for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
                    uint4 v = reinterpret_cast<const uint4 *>(env->tiles)[k];
                    reinterpret_cast<uint4 *>(s_tiles)[k] = v;
                    if (out_static_tiles != nullptr) {
                        reinterpret_cast<uint4 *>(&out_static_tiles[(size_t)e * TS_MAP_CELLS])[k] = v;
                    }
                }
                if (tid == 0) {
                    s_site_params[0] = env->site_a_x;
                    s_site_params[1] = env->site_a_y;
                    s_site_params[2] = env->site_a_r;
                    s_site_params[3] = env->site_b_x;
                    s_site_params[4] = env->site_b_y;
                    s_site_params[5] = env->site_b_r;
                }
                __syncthreads();
            } else {
                /* Reconstruct pre-mutator (rule_flags=0) static tiles in block's scratch TSEnv */
                TSEnv *tmp = &scratch_envs[blockIdx.x];
                uint32_t *tmp_u32 = reinterpret_cast<uint32_t *>(tmp);
                constexpr int n_u32 = (int)(sizeof(TSEnv) / sizeof(uint32_t));
                for (int k = tid; k < n_u32; k += 128) {
                    tmp_u32[k] = 0u;
                }
                __syncthreads();

                if (tid == 0) {
                    tmp->spec = env->spec;
                    tmp->spec.rule_flags = env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS;
                    TSMapSpawns spawns;
                    memset(&spawns, 0, sizeof(spawns));
                    generate_map(tmp, &spawns);
                    s_site_params[0] = tmp->site_a_x;
                    s_site_params[1] = tmp->site_a_y;
                    s_site_params[2] = tmp->site_a_r;
                    s_site_params[3] = tmp->site_b_x;
                    s_site_params[4] = tmp->site_b_y;
                    s_site_params[5] = tmp->site_b_r;
                }
                __syncthreads();

                for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
                    uint4 v = reinterpret_cast<const uint4 *>(tmp->tiles)[k];
                    reinterpret_cast<uint4 *>(s_tiles)[k] = v;
                    if (out_static_tiles != nullptr) {
                        reinterpret_cast<uint4 *>(&out_static_tiles[(size_t)e * TS_MAP_CELLS])[k] = v;
                    }
                }
                __syncthreads();
            }

            if (out_site_bfs != nullptr && (do_bfs || do_static)) {
                uint8_t *da = &out_site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
                uint8_t *db = da + TS_MAP_CELLS;
                compute_single_site_bfs_block(s_tiles, e_dim, s_site_params[0], s_site_params[1], s_site_params[2], smooth_nav, s_dist, &s_changed, da);
                compute_single_site_bfs_block(s_tiles, e_dim, s_site_params[3], s_site_params[4], s_site_params[5], smooth_nav, s_dist, &s_changed, db);
            }
            if (tid == 0) {
                if (static_dirty != nullptr) static_dirty[e] = 0u;
                if (out_site_bfs != nullptr && bfs_dirty != nullptr) bfs_dirty[e] = 0u;
            }
            __syncthreads();
        } else if (out_site_bfs != nullptr && do_bfs) {
            const TSEnv *env = &envs[e];
            for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
                reinterpret_cast<uint4 *>(s_tiles)[k] = reinterpret_cast<const uint4 *>(env->tiles)[k];
            }
            __syncthreads();
            uint8_t *da = &out_site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
            uint8_t *db = da + TS_MAP_CELLS;
            compute_single_site_bfs_block(s_tiles, e_dim, env->site_a_x, env->site_a_y, env->site_a_r, smooth_nav, s_dist, &s_changed, da);
            compute_single_site_bfs_block(s_tiles, e_dim, env->site_b_x, env->site_b_y, env->site_b_r, smooth_nav, s_dist, &s_changed, db);
            if (tid == 0 && bfs_dirty != nullptr) bfs_dirty[e] = 0u;
            __syncthreads();
        }
    }
}

/* Fused block-parallel rollout extras kernel: 1 block of 128 threads per env.
 * Computes any non-NULL subset of (out_nav_obs, out_critic_map, out_armed_geo_dist). */
__global__ void k_batch_compute_rollout_extras(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *static_tiles,
    const uint8_t *site_bfs,
    float *out_nav_obs,
    float *out_critic_map,
    float *out_armed_geo_dist
) {
    const int e = blockIdx.x;
    if (e >= n_envs) return;
    const int tid = threadIdx.x;

    const TSEnv *env = &envs[e];
    const float dim_f = (float)ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec));
    const float max_clear = 8.0f;
    const float inv_clear = 1.0f / 8.0f;
    const float flag_dist = 4.0f;
    const float lane_y1 = dim_f * (1.0f / 3.0f);
    const float lane_y2 = dim_f * (2.0f / 3.0f);
    const uint8_t *bfs_a = &site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
    const uint8_t *bfs_b = bfs_a + TS_MAP_CELLS;
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    const float inv_ts = 1.0f / (float)(env->spec.team_size > 0u ? env->spec.team_size : 1u);
    const uint8_t armed = env->armed_site;
    const int use_live_swept = ((env->spec.rule_flags & TS_RULE_LIVE_SWEPT_NAV) != 0u) ? 1 : 0;
    const int smooth_nav = ((env->spec.rule_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;
    const int use_ally_swept = ((env->spec.rule_flags & (TS_RULE_LIVE_SWEPT_NAV | TS_RULE_SMOOTH_NAV)) ==
                                (TS_RULE_LIVE_SWEPT_NAV | TS_RULE_SMOOTH_NAV)) ? 1 : 0;

    float *env_nav = (out_nav_obs != nullptr && static_tiles != nullptr)
        ? &out_nav_obs[(size_t)e * TS_MAX_AGENTS * TS_NAV_OBS_DIM]
        : nullptr;
    float *env_cm = (out_critic_map != nullptr)
        ? &out_critic_map[(size_t)e * TS_CRITIC_MAP_DIM]
        : nullptr;
    float *env_geo = (out_armed_geo_dist != nullptr)
        ? &out_armed_geo_dist[(size_t)e * TS_MAX_AGENTS]
        : nullptr;

    __shared__ alignas(16) uint8_t s_st[TS_MAP_CELLS];
    __shared__ alignas(16) uint8_t s_live[TS_MAP_CELLS];
    __shared__ float s_ca[TS_MAX_AGENTS];
    __shared__ float s_sa[TS_MAX_AGENTS];
    __shared__ float s_eff_fov_cos[TS_MAX_AGENTS];
    __shared__ float s_eye_x[TS_MAX_AGENTS];
    __shared__ float s_eye_y[TS_MAX_AGENTS];
    __shared__ uint32_t s_ally_mask[TS_MAX_AGENTS];
    __shared__ uint8_t s_alive[TS_MAX_AGENTS];

    if (env_nav != nullptr) {
        const uint8_t *st = &static_tiles[(size_t)e * TS_MAP_CELLS];
        for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
            reinterpret_cast<uint4 *>(s_st)[k] = reinterpret_cast<const uint4 *>(st)[k];
            if (use_live_swept) {
                reinterpret_cast<uint4 *>(s_live)[k] = reinterpret_cast<const uint4 *>(env->tiles)[k];
            }
        }
        for (int idx = tid; idx < TS_MAX_AGENTS * TS_NAV_OBS_DIM; idx += 128) {
            env_nav[idx] = 0.0f;
        }
    }
    if (env_cm != nullptr && tid < TS_CRITIC_MAP_DIM) {
        env_cm[tid] = 0.0f;
    }

    __syncthreads();

    /* Per-agent BFS lookups, gradients, posture, critic distances & armed_geo_dist (threads 0..23) */
    if (tid < TS_MAX_AGENTS) {
        const int i = tid;
        if (i >= n_agents || !env->agents[i].alive) {
            s_alive[i] = 0u;
            s_eye_x[i] = 0.0f;
            s_eye_y[i] = 0.0f;
            s_ally_mask[i] = 0u;
            if (env_geo != nullptr) {
                env_geo[i] = __int_as_float(0x7fc00000);
            }
        } else {
            s_alive[i] = 1u;
            s_ally_mask[i] = 0u;
            const TSAgent *a = &env->agents[i];
            uint8_t da = sample_agent_bfs(a, bfs_a);
            uint8_t db = sample_agent_bfs(a, bfs_b);
            float da_n = (da == TS_BFS_UNREACHABLE) ? 1.0f : clampf((float)da * (1.0f / 64.0f), 0.0f, 1.0f);
            float db_n = (db == TS_BFS_UNREACHABLE) ? 1.0f : clampf((float)db * (1.0f / 64.0f), 0.0f, 1.0f);

            if (env_nav != nullptr) {
                float ca = ts_cosf(a->aim_rad);
                float sa = ts_sinf(a->aim_rad);
                s_ca[i] = ca;
                s_sa[i] = sa;
                float fov_deg = clampf(env->spec.fov_deg + ROLE_FOV_BONUS[a->role < 3u ? a->role : 0u], 10.0f, 360.0f);
                s_eff_fov_cos[i] = ts_cosf(0.5f * fov_deg * TS_DEG2RAD);

                float *nav = &env_nav[(size_t)i * TS_NAV_OBS_DIM];
                float gx_a = 0.0f, gy_a = 0.0f;
                compute_bfs_descent_grad(a, bfs_a, da, s_st, smooth_nav, &gx_a, &gy_a);
                nav[16] = da_n;
                nav[17] = gx_a;
                nav[18] = gy_a;
                nav[19] = gx_a * ca + gy_a * sa;
                nav[20] = -gx_a * sa + gy_a * ca;

                float gx_b = 0.0f, gy_b = 0.0f;
                compute_bfs_descent_grad(a, bfs_b, db, s_st, smooth_nav, &gx_b, &gy_b);
                nav[21] = db_n;
                nav[22] = gx_b;
                nav[23] = gy_b;
                nav[24] = gx_b * ca + gy_b * sa;
                nav[25] = -gx_b * sa + gy_b * ca;

                float lx = a->x, ly = a->y;
                int lean_side = 0;
                compute_lean_pose_agent(env, use_live_swept ? s_live : env->tiles, a, &lx, &ly, &lean_side);
                s_eye_x[i] = lx;
                s_eye_y[i] = ly;
                nav[26] = a->crouched ? 1.0f : 0.0f;
                nav[27] = (float)lean_side;
                ts_fill_k6_nav_obs(env, a, nav);
            }
            if (env_cm != nullptr) {
                env_cm[2 * i + 0] = da_n;
                env_cm[2 * i + 1] = db_n;
            }
            if (env_geo != nullptr) {
                uint8_t dg = (armed == 1u) ? da : ((armed == 2u) ? db : TS_BFS_UNREACHABLE);
                env_geo[i] = (dg == TS_BFS_UNREACHABLE) ? __int_as_float(0x7fc00000) : ((float)dg * (1.0f / 64.0f));
            }
        }
    }

    __syncthreads();

    if (env_nav != nullptr && use_ally_swept) {
        if (tid < TS_MAX_AGENTS && s_alive[tid]) {
            s_ally_mask[tid] = compute_honest_ally_nav_mask(
                env, s_live, n_agents, tid, s_ca[tid], s_sa[tid], s_eff_fov_cos[tid], s_eye_x, s_eye_y
            );
        }
        __syncthreads();
    }

    /* Parallel 8-dir move-clearance rays across all active agents (n_agents * 8 rays in parallel) */
    if (env_nav != nullptr) {
        const int total_nav_rays = n_agents * 8;
        for (int idx = tid; idx < total_nav_rays; idx += 128) {
            const int i = idx >> 3;
            const int k = idx & 7;
            if (!s_alive[i]) continue;
            const TSAgent *a = &env->agents[i];
            const float ca = s_ca[i];
            const float sa = s_sa[i];
            float rdx = ca * EGO_DIR_COS[k] - sa * EGO_DIR_SIN[k];
            float rdy = sa * EGO_DIR_COS[k] + ca * EGO_DIR_SIN[k];
            uint8_t ht = TS_TILE_EMPTY;
            float dist;
            if (use_live_swept) {
                const uint8_t *ray_tiles = (a->blind_ticks == 0u && EGO_DIR_COS[k] >= s_eff_fov_cos[i])
                    ? s_live
                    : s_st;
                dist = raycast_swept_disk_tiles(ray_tiles, a->x, a->y, rdx, rdy, max_clear, &ht);
            } else {
                dist = raycast_move_tiles(s_st, a->x, a->y, rdx, rdy, max_clear, &ht);
            }
            if (use_ally_swept) {
                uint32_t m = s_ally_mask[i];
                while (m != 0u) {
                    int j = __ffs((int)m) - 1;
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
            float *nav = &env_nav[(size_t)i * TS_NAV_OBS_DIM];
            nav[k] = clampf(dist * inv_clear, 0.0f, 1.0f);
            if (dist <= flag_dist) {
                nav[8 + k] = (ht == TS_TILE_LOW_COVER) ? 1.0f
                           : ((ht == TS_TILE_DOOR) ? 0.5f : 0.0f);
            } else {
                nav[8 + k] = 0.0f;
            }
        }
    }

    /* 3-lane alive fractions for critic_map_feats[48..53] */
    if (env_cm != nullptr && tid == 0) {
        int lane_cnt[6] = { 0, 0, 0, 0, 0, 0 };
        for (int i = 0; i < n_agents; ++i) {
            if (!s_alive[i]) continue;
            const TSAgent *a = &env->agents[i];
            int lane = (a->y < lane_y1) ? 0 : ((a->y < lane_y2) ? 1 : 2);
            int team_off = (a->team == 0u) ? 0 : 3;
            lane_cnt[team_off + lane] += 1;
        }
        for (int k = 0; k < 6; ++k) {
            env_cm[48 + k] = (float)lane_cnt[k] * inv_ts;
        }
    }
}

__global__ void k_batch_query_site_bfs(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *site_bfs,
    uint8_t *out_dist_a,
    uint8_t *out_dist_b,
    uint8_t *out_armed_dist
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;

    const TSEnv *env = &envs[e];
    const uint8_t *bfs_a = &site_bfs[(size_t)e * 2u * TS_MAP_CELLS];
    const uint8_t *bfs_b = bfs_a + TS_MAP_CELLS;
    const uint8_t armed = env->armed_site;
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    const size_t row_off = (size_t)e * TS_MAX_AGENTS;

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

__global__ void k_reseed_env_rng(TSEnv *envs, int env_idx, uint64_t seed) {
    rng_seed(envs[env_idx].rng_state, seed);
}

__global__ void k_prepare_retake_state(TSEnv *envs, int env_idx, uint64_t seed, uint8_t *region_bfs_dirty) {
    ts_prepare_retake_state_env(&envs[env_idx], seed);
    if (region_bfs_dirty != nullptr) region_bfs_dirty[env_idx] = 1u;
}

__global__ void k_mark_dirty_single(
    uint8_t *bfs_dirty,
    uint8_t *static_dirty,
    uint8_t *region_bfs_dirty,
    int env_idx
) {
    if (bfs_dirty != nullptr) bfs_dirty[env_idx] = 1u;
    if (static_dirty != nullptr) static_dirty[env_idx] = 1u;
    if (region_bfs_dirty != nullptr) region_bfs_dirty[env_idx] = 1u;
}

__global__ void k_gather_stats(
    const TSEnv *envs,
    const int *env_idxs,
    int count,
    TSEpisodeStats *out_stats
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int e = env_idxs[k];
    out_stats[k] = envs[e].stats;
}

__global__ void k_gather_events(
    const TSEnv *envs,
    int n_envs,
    TSEvent *out_events,
    uint8_t *out_counts
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;
    const TSEnv *env = &envs[e];
    uint8_t cnt = (env->event_count <= TS_MAX_EVENTS) ? env->event_count : (uint8_t)TS_MAX_EVENTS;
    out_counts[e] = cnt;
    if (cnt > 0u) {
        memcpy(&out_events[(size_t)e * TS_MAX_EVENTS], env->events, (size_t)cnt * sizeof(TSEvent));
    }
}

__global__ void k_gather_agent_posture(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_posture
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;
    const TSEnv *env = &envs[e];
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    uint8_t *row = &out_posture[(size_t)e * TS_MAX_AGENTS];
    for (int i = 0; i < n_agents; ++i) {
        row[i] = ts_agent_posture_flags(env, env->tiles, &env->agents[i]);
    }
    for (int i = n_agents; i < TS_MAX_AGENTS; ++i) {
        row[i] = 0u;
    }
}

__global__ void k_gather_auto_posture_flags(
    const TSEnv *envs,
    int n_envs,
    uint8_t *out_flags
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;
    const TSEnv *env = &envs[e];
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    uint8_t *row = &out_flags[(size_t)e * TS_MAX_AGENTS];
    for (int i = 0; i < n_agents; ++i) {
        row[i] = ts_agent_auto_posture_flags(&env->agents[i]);
    }
    for (int i = n_agents; i < TS_MAX_AGENTS; ++i) {
        row[i] = 0u;
    }
}

/* Slice CT-4: Honest-View 64x64x3 patch-major rasterizer kernel (1 block of 256 threads per (env, agent)). */
__global__ void k_batch_compute_vis_obs(
    const TSEnv *envs,
    int n_envs,
    float *out_vis,
    const uint8_t *vis_agent_mask
) {
    const int e = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (e >= n_envs || i >= TS_MAX_AGENTS) return;

    if (vis_agent_mask != nullptr && vis_agent_mask[(size_t)e * TS_MAX_AGENTS + (size_t)i] == 0u) {
        return;
    }

    const TSEnv *env = &envs[e];
    const size_t vis_agent_stride = (size_t)TS_VIS_H * TS_VIS_W * TS_VIS_C;
    float *dst = &out_vis[((size_t)e * TS_MAX_AGENTS + (size_t)i) * vis_agent_stride];

    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;
    if (i >= n_agents || !env->agents[i].alive) {
        for (int k = tid; k < (int)vis_agent_stride; k += (int)blockDim.x) {
            dst[k] = 0.0f;
        }
        return;
    }

    __shared__ uint8_t s_tiles[TS_MAP_CELLS];
    __shared__ TSVisAgentCtx s_ctx;

    const uint4 *src4 = reinterpret_cast<const uint4 *>(env->tiles);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_tiles);
    for (int k = tid; k < TS_MAP_CELLS / 16; k += (int)blockDim.x) {
        dst4[k] = src4[k];
    }
    __syncthreads();

    if (tid == 0) {
        ts_vis_prepare_agent(env, s_tiles, i, &s_ctx);
    }
    __syncthreads();

    if (s_ctx.flash_alpha >= 0.9999f) {
        for (int k = tid; k < (int)vis_agent_stride; k += (int)blockDim.x) {
            dst[k] = 1.0f;
        }
        return;
    }

    const int n_pix = TS_VIS_H * TS_VIS_W;
    for (int p = tid; p < n_pix; p += (int)blockDim.x) {
        int gy = p >> 6;
        int gx = p & 63;
        ts_vis_eval_pixel(s_tiles, &s_ctx, gx, gy, &dst[ts_vis_patch_offset(gx, gy)]);
    }
}

/* Slice CT-4: 2x32 binaural audio envelope kernel (1 block of 32 threads per env, 1 thread per agent). */
__global__ void k_batch_compute_audio_obs(
    const TSEnv *envs,
    int n_envs,
    float *out_audio
) {
    const int e = (int)blockIdx.x;
    const int i = (int)threadIdx.x;
    if (e >= n_envs || i >= TS_MAX_AGENTS) return;
    const TSEnv *env = &envs[e];
    const size_t aud_agent_stride = (size_t)TS_AUDIO_EARS * TS_AUDIO_DIM;
    float *dst = &out_audio[((size_t)e * TS_MAX_AGENTS + (size_t)i) * aud_agent_stride];
    ts_compute_agent_audio_env(env, env->tiles, i, dst);
}

/* Spatial R4a: 32-thread warp-per-agent Honest-View Geometric SLAM Ledger update.
 * Lane 0 computes exact 24-ray rotation recurrence into shared memory, lanes 0..23 trace
 * rays in parallel with atomicOr on s_clr/s_wall, and all 32 lanes update 256 cells. */
__device__ static void slam_update_agent_warp(
    const TSEnv *env,
    int i,
    int do_reset,
    float *L
) {
    const int lane = (int)threadIdx.x;
    const size_t agent_stride = (size_t)TS_SLAM_CELLS * TS_SLAM_CHANNELS;
    const int n_agents = (env->n_agents <= TS_MAX_AGENTS) ? (int)env->n_agents : TS_MAX_AGENTS;

    if (i >= n_agents || !env->agents[i].alive) {
        for (int k = lane; k < (int)agent_stride; k += 32) {
            L[k] = 0.0f;
        }
        return;
    }

    __shared__ uint64_t s_clr[TS_SLAM_CELLS];
    __shared__ uint64_t s_wall[TS_SLAM_CELLS];
    __shared__ float s_rdx[TS_NUM_RAYS];
    __shared__ float s_rdy[TS_NUM_RAYS];
    __shared__ float s_eye_x;
    __shared__ float s_eye_y;
    __shared__ float s_eff_vr;
    __shared__ int s_own_c;
    __shared__ int s_blind;

    for (int c = lane; c < TS_SLAM_CELLS; c += 32) {
        s_clr[c] = 0ULL;
        s_wall[c] = 0ULL;
    }

    const TSAgent *a = &env->agents[i];
    if (lane == 0) {
        float ex = a->x;
        float ey = a->y;
        int lean_side = 0;
        compute_lean_pose_agent(env, env->tiles, a, &ex, &ey, &lean_side);
        s_eye_x = ex;
        s_eye_y = ey;
        s_eff_vr = compute_eff_vision_range(env, a);
        s_own_c = ts_slam_own_cell(a, ts_map_logical_dim(ts_resolve_map_id_impl(&env->spec)));
        s_blind = (a->blind_ticks > 0u) ? 1 : 0;
        if (!s_blind) {
            ts_slam_compute_ray_dirs(env, a, s_rdx, s_rdy);
        }
    }
    __syncthreads();

    if (!s_blind && lane < TS_NUM_RAYS) {
        ts_slam_trace_ray(
            env, env->tiles, s_eye_x, s_eye_y,
            s_rdx[lane], s_rdy[lane], s_eff_vr,
            s_clr, s_wall
        );
    }
    __syncthreads();

    const int own_c = s_own_c;
    for (int c = lane; c < TS_SLAM_CELLS; c += 32) {
        ts_slam_update_cell(&L[c * TS_SLAM_CHANNELS], c, own_c, do_reset, s_clr[c], s_wall[c]);
    }
}

__global__ void k_batch_update_slam_ledger(
    const TSEnv *envs,
    int n_envs,
    const uint8_t *reset_mask,
    const uint8_t *active_mask,
    float *slam_ledger
) {
    const int e = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    if (e >= n_envs || i >= TS_MAX_AGENTS) return;
    if (active_mask != nullptr && active_mask[e] == 0u) return;

    const int do_reset = (reset_mask != nullptr && reset_mask[e] != 0u) ? 1 : 0;
    const size_t agent_stride = (size_t)TS_SLAM_CELLS * TS_SLAM_CHANNELS;
    float *L = &slam_ledger[((size_t)e * TS_MAX_AGENTS + (size_t)i) * agent_stride];
    slam_update_agent_warp(&envs[e], i, do_reset, L);
}

__global__ void k_reset_slam_ledger_env(
    const TSEnv *envs,
    int env_idx,
    float *slam_ledger
) {
    const int i = (int)blockIdx.y;
    if (i >= TS_MAX_AGENTS) return;
    const size_t agent_stride = (size_t)TS_SLAM_CELLS * TS_SLAM_CHANNELS;
    float *L = &slam_ledger[((size_t)env_idx * TS_MAX_AGENTS + (size_t)i) * agent_stride];
    slam_update_agent_warp(&envs[env_idx], i, 1, L);
}

/* Spatial R4: Block-parallel 16-Region (4x4) static nav cache BFS + static geometry kernel.
 * Grid: (n_envs, 16), Block: 128 threads. Bit-identical to C99 ts_batch_compute_region_bfs. */
__global__ void k_batch_compute_region_bfs(
    const uint8_t *static_tiles,
    const TSEnv *envs,
    int n_envs,
    const uint8_t *region_bfs_dirty,
    uint8_t *out_region_bfs,
    uint8_t *out_region_walkable,
    float *out_region_static_feats
) {
    const int e = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (e >= n_envs || r >= TS_NUM_SUBGOAL_REGIONS) return;
    if (region_bfs_dirty != nullptr && region_bfs_dirty[e] == 0u) return;

    __shared__ alignas(16) uint8_t s_tiles[TS_MAP_CELLS];
    __shared__ alignas(16) uint8_t s_dist[TS_MAP_CELLS];
    __shared__ int s_changed;
    const int smooth_nav = ((envs[e].spec.rule_flags & TS_RULE_SMOOTH_NAV) != 0u) ? 1 : 0;

    const uint8_t *st = &static_tiles[(size_t)e * TS_MAP_CELLS];
    for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
        reinterpret_cast<uint4 *>(s_tiles)[k] = reinterpret_cast<const uint4 *>(st)[k];
    }
    if (tid == 0) s_changed = 0;
    __syncthreads();

    const int dim = ts_map_logical_dim(ts_resolve_map_id_impl(&envs[e].spec));
    const int reg_sz = dim / 4;
    const int max_idx = dim * TS_MAP_W;
    const int ry = r >> 2;
    const int rx = r & 3;
    const int x0 = (rx * reg_sz < 1) ? 1 : (rx * reg_sz);
    const int x1 = (rx * reg_sz + reg_sz - 1 > dim - 2) ? (dim - 2) : (rx * reg_sz + reg_sz - 1);
    const int y0 = (ry * reg_sz < 1) ? 1 : (ry * reg_sz);
    const int y1 = (ry * reg_sz + reg_sz - 1 > dim - 2) ? (dim - 2) : (ry * reg_sz + reg_sz - 1);

    /* 1. Initialize s_dist to 255 and seed interior walkable cells of region r at dist 0 */
    for (int idx = tid; idx < TS_MAP_CELLS; idx += 128) {
        uint8_t d = TS_BFS_UNREACHABLE;
        if (idx < max_idx) {
            int x = idx & (TS_MAP_W - 1);
            int y = idx >> 7;
            if (x >= x0 && x <= x1 && y >= y0 && y <= y1 && !tile_blocks_bfs_doors_open(s_tiles[idx])) {
                d = 0u;
                atomicExch(&s_changed, 1);
            }
        }
        s_dist[idx] = d;
    }
    __syncthreads();

    const int has_seed = (s_changed != 0) ? 1 : 0;
    if (tid == 0) {
        out_region_walkable[(size_t)e * TS_NUM_SUBGOAL_REGIONS + (size_t)r] = has_seed ? 1u : 0u;
        float *dst_f = &out_region_static_feats[
            ((size_t)e * TS_NUM_SUBGOAL_REGIONS + (size_t)r) * TS_REGION_STATIC_DIM
        ];
        ts_compute_region_static_feats_1(s_tiles, &envs[e], r, dst_f);
    }

    if (has_seed) {
        /* 2. Level-synchronous wave expansion across 128 threads in shared memory */
        for (uint32_t level = 0u; level < 254u; ++level) {
            if (tid == 0) s_changed = 0;
            __syncthreads();

            const uint8_t cur_d = (uint8_t)level;
            const uint8_t nxt_d = (uint8_t)(level + 1u);
            int local_changed = 0;

            for (int idx = tid; idx < max_idx; idx += 128) {
                if (s_dist[idx] != TS_BFS_UNREACHABLE) continue;
                int x = idx & (TS_MAP_W - 1);
                int y = idx >> 7;
                if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
                if (tile_blocks_bfs_doors_open(s_tiles[idx])) continue;
                if ((s_dist[idx + 1] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + 1, 1))) ||
                    (s_dist[idx - 1] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - 1, -1))) ||
                    (s_dist[idx + TS_MAP_W] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + TS_MAP_W, 0))) ||
                    (s_dist[idx - TS_MAP_W] == cur_d && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - TS_MAP_W, 0)))) {
                    s_dist[idx] = nxt_d;
                    local_changed = 1;
                }
            }
            if (local_changed) {
                atomicExch(&s_changed, 1);
            }
            __syncthreads();
            if (s_changed == 0) break;
        }

        /* Saturate remaining reachable cells at distance 254 if frontier reached level 254 */
        if (s_changed != 0) {
            constexpr int MASK_WORDS = (TS_MAP_CELLS / 128) / 32;
            for (int pass = 0; pass < TS_MAP_CELLS; ++pass) {
                if (tid == 0) s_changed = 0;
                __syncthreads();
                uint32_t mark_mask[MASK_WORDS];
                #pragma unroll 1
                for (int w = 0; w < MASK_WORDS; ++w) mark_mask[w] = 0u;
                #pragma unroll 1
                for (int w = 0; w < MASK_WORDS; ++w) {
                    #pragma unroll 1
                    for (int bit = 0; bit < 32; ++bit) {
                        int idx = tid + (w * 32 + bit) * 128;
                        if (idx >= max_idx) break;
                        if (s_dist[idx] != TS_BFS_UNREACHABLE) continue;
                        int x = idx & (TS_MAP_W - 1);
                        int y = idx >> 7;
                        if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
                        if (tile_blocks_bfs_doors_open(s_tiles[idx])) continue;
                        if ((s_dist[idx + 1] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + 1, 1))) ||
                            (s_dist[idx - 1] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - 1, -1))) ||
                            (s_dist[idx + TS_MAP_W] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx + TS_MAP_W, 0))) ||
                            (s_dist[idx - TS_MAP_W] == 254u && (!smooth_nav || !bfs_edge_pinched_idx(s_tiles, idx, idx - TS_MAP_W, 0)))) {
                            mark_mask[w] |= (1u << bit);
                        }
                    }
                }
                __syncthreads();
                int any = 0;
                #pragma unroll 1
                for (int w = 0; w < MASK_WORDS; ++w) {
                    uint32_t m = mark_mask[w];
                    if (m != 0u) {
                        any = 1;
                        while (m != 0u) {
                            int bit = __ffs((int)m) - 1;
                            s_dist[tid + (w * 32 + bit) * 128] = 254u;
                            m &= (m - 1u);
                        }
                    }
                }
                if (any) atomicExch(&s_changed, 1);
                __syncthreads();
                if (s_changed == 0) break;
            }
        }

        /* 3. Parallel LOW_COVER pass: min of valid non-LOW_COVER 4-neighbors < 255 + 1 */
        if (!smooth_nav) {
            for (int idx = tid; idx < max_idx; idx += 128) {
                if (s_tiles[idx] != TS_TILE_LOW_COVER) continue;
                int x = idx & (TS_MAP_W - 1);
                int y = idx >> 7;
                if (x < 1 || x >= dim - 1 || y < 1 || y >= dim - 1) continue;
                uint8_t min_n = TS_BFS_UNREACHABLE;
                const int nidxs[4] = { idx + 1, idx - 1, idx + TS_MAP_W, idx - TS_MAP_W };
                for (int k = 0; k < 4; ++k) {
                    int nidx = nidxs[k];
                    if (s_tiles[nidx] == TS_TILE_LOW_COVER) continue;
                    uint8_t nd = s_dist[nidx];
                    if (nd < min_n) min_n = nd;
                }
                if (min_n < TS_BFS_UNREACHABLE) {
                    s_dist[idx] = (min_n < 254u) ? (uint8_t)(min_n + 1u) : 254u;
                }
            }
            __syncthreads();
        }
    }

    /* 4. Coalesced 128-bit store s_dist -> out_region_bfs[e, r, :] */
    uint8_t *dst_bfs = &out_region_bfs[((size_t)e * TS_NUM_SUBGOAL_REGIONS + (size_t)r) * TS_MAP_CELLS];
    for (int k = tid; k < (TS_MAP_CELLS / 16); k += 128) {
        reinterpret_cast<uint4 *>(dst_bfs)[k] = reinterpret_cast<const uint4 *>(s_dist)[k];
    }
}

/* ============================================================================
 * Public C-ABI for Python ctypes (sim/cuda_env.py)
 * ============================================================================ */

extern "C" {

int ts_cuda_sizeof_mutator_spec(void) { return (int)sizeof(TSMutatorSpec); }
int ts_cuda_sizeof_episode_stats(void) { return (int)sizeof(TSEpisodeStats); }
int ts_cuda_sizeof_env(void) { return (int)sizeof(TSEnv); }
int ts_cuda_sizeof_event(void) { return (int)sizeof(TSEvent); }
int ts_cuda_abi_version(void) { return TS_ABI_VERSION; }

TSCudaBatch *ts_cuda_batch_create(int n_envs, int device_id) {
    if (n_envs <= 0) return nullptr;
    ScopedCudaDevice dev_guard(device_id);
    if (!dev_guard.ok()) return nullptr;

    TSCudaBatch *b = static_cast<TSCudaBatch *>(calloc(1, sizeof(TSCudaBatch)));
    if (!b) return nullptr;
    b->n_envs = n_envs;
    b->device_id = device_id;

    cudaError_t err = cudaSuccess;
    err = cudaMalloc(&b->d_envs, (size_t)n_envs * sizeof(TSEnv));
    if (err != cudaSuccess) goto fail;
    err = cudaMemset(b->d_envs, 0, (size_t)n_envs * sizeof(TSEnv));
    if (err != cudaSuccess) goto fail;

    err = cudaMalloc(&b->d_specs, (size_t)n_envs * sizeof(TSMutatorSpec));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&b->d_seeds, (size_t)n_envs * sizeof(uint64_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&b->d_mask, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&b->d_idx_buf, (size_t)n_envs * sizeof(int));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&b->d_stats_buf, (size_t)n_envs * sizeof(TSEpisodeStats));
    if (err != cudaSuccess) goto fail;

    err = cudaMalloc(&b->d_bfs_dirty, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMemset(b->d_bfs_dirty, 1, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;

    err = cudaMalloc(&b->d_static_dirty, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMemset(b->d_static_dirty, 1, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;

    err = cudaMalloc(&b->d_region_bfs_dirty, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMemset(b->d_region_bfs_dirty, 1, (size_t)n_envs * sizeof(uint8_t));
    if (err != cudaSuccess) goto fail;

    return b;

fail:
    if (b->d_envs) cudaFree(b->d_envs);
    if (b->d_specs) cudaFree(b->d_specs);
    if (b->d_seeds) cudaFree(b->d_seeds);
    if (b->d_mask) cudaFree(b->d_mask);
    if (b->d_idx_buf) cudaFree(b->d_idx_buf);
    if (b->d_stats_buf) cudaFree(b->d_stats_buf);
    if (b->d_bfs_dirty) cudaFree(b->d_bfs_dirty);
    if (b->d_static_dirty) cudaFree(b->d_static_dirty);
    if (b->d_region_bfs_dirty) cudaFree(b->d_region_bfs_dirty);
    free(b);
    return nullptr;
}

void ts_cuda_batch_destroy(TSCudaBatch *b) {
    if (!b) return;
    ScopedCudaDevice dev_guard(b->device_id);
    if (b->d_envs) cudaFree(b->d_envs);
    if (b->d_specs) cudaFree(b->d_specs);
    if (b->d_seeds) cudaFree(b->d_seeds);
    if (b->d_mask) cudaFree(b->d_mask);
    if (b->d_idx_buf) cudaFree(b->d_idx_buf);
    if (b->d_stats_buf) cudaFree(b->d_stats_buf);
    if (b->d_events_buf) cudaFree(b->d_events_buf);
    if (b->d_event_counts_buf) cudaFree(b->d_event_counts_buf);
    if (b->d_comms_events_buf) cudaFree(b->d_comms_events_buf);
    if (b->d_comms_event_counts_buf) cudaFree(b->d_comms_event_counts_buf);
    if (b->d_comms_stats_buf) cudaFree(b->d_comms_stats_buf);
    if (b->d_posture_buf) cudaFree(b->d_posture_buf);
    if (b->d_static_tiles) cudaFree(b->d_static_tiles);
    if (b->d_site_bfs) cudaFree(b->d_site_bfs);
    if (b->d_bfs_dirty) cudaFree(b->d_bfs_dirty);
    if (b->d_static_dirty) cudaFree(b->d_static_dirty);
    if (b->d_region_bfs_dirty) cudaFree(b->d_region_bfs_dirty);
    if (b->d_scratch_envs) cudaFree(b->d_scratch_envs);
    free(b);
}

int ts_cuda_batch_reset(
    TSCudaBatch *b,
    const TSMutatorSpec *h_specs,
    const uint64_t *h_seeds,
    const uint8_t *h_reset_mask,
    void *cuda_stream
) {
    if (!b || !h_specs || !h_seeds) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    cudaError_t err = cudaMemcpyAsync(
        b->d_specs, h_specs, (size_t)b->n_envs * sizeof(TSMutatorSpec), cudaMemcpyHostToDevice, stream
    );
    if (err != cudaSuccess) return -2;

    err = cudaMemcpyAsync(
        b->d_seeds, h_seeds, (size_t)b->n_envs * sizeof(uint64_t), cudaMemcpyHostToDevice, stream
    );
    if (err != cudaSuccess) return -2;

    const uint8_t *mask_dev = nullptr;
    if (h_reset_mask != nullptr) {
        err = cudaMemcpyAsync(
            b->d_mask, h_reset_mask, (size_t)b->n_envs * sizeof(uint8_t), cudaMemcpyHostToDevice, stream
        );
        if (err != cudaSuccess) return -2;
        mask_dev = b->d_mask;
    }

    k_batch_reset<<<b->n_envs, 1, 0, stream>>>(
        b->d_envs, b->n_envs, b->d_specs, b->d_seeds, mask_dev,
        b->d_bfs_dirty, b->d_static_dirty, b->d_region_bfs_dirty
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_batch_observe(
    TSCudaBatch *b,
    const uint8_t *h_observe_mask,
    float *d_self_obs,
    float *d_ray_obs,
    float *d_tokens,
    uint8_t *d_token_mask,
    float *d_rule_card,
    float *d_global_state,
    void *cuda_stream
) {
    if (!b || !d_self_obs || !d_ray_obs || !d_tokens || !d_token_mask || !d_rule_card || !d_global_state) {
        return -1;
    }
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    const uint8_t *mask_dev = nullptr;
    if (h_observe_mask != nullptr) {
        cudaError_t err = cudaMemcpyAsync(
            b->d_mask, h_observe_mask, (size_t)b->n_envs * sizeof(uint8_t), cudaMemcpyHostToDevice, stream
        );
        if (err != cudaSuccess) return -2;
        mask_dev = b->d_mask;
    }

    k_batch_observe<<<b->n_envs, 256, 0, stream>>>(
        b->d_envs, b->n_envs, mask_dev,
        d_self_obs, d_ray_obs, d_tokens, d_token_mask, d_rule_card, d_global_state
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_observe_env(
    TSCudaBatch *b,
    int env_idx,
    float *d_self_obs_slot,
    float *d_ray_obs_slot,
    float *d_tokens_slot,
    uint8_t *d_token_mask_slot,
    float *d_rule_card_slot,
    float *d_global_state_slot,
    void *cuda_stream
) {
    if (!b || env_idx < 0 || env_idx >= b->n_envs) return -1;
    if (!d_self_obs_slot || !d_ray_obs_slot || !d_tokens_slot || !d_token_mask_slot ||
        !d_rule_card_slot || !d_global_state_slot) {
        return -1;
    }
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    k_observe_single_env<<<1, 256, 0, stream>>>(
        b->d_envs, env_idx,
        d_self_obs_slot, d_ray_obs_slot, d_tokens_slot,
        d_token_mask_slot, d_rule_card_slot, d_global_state_slot
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_batch_compute_callout_mask(
    TSCudaBatch *b,
    uint8_t *d_callout_mask,
    void *cuda_stream
) {
    if (!b || !d_callout_mask) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int total = b->n_envs * TS_MAX_AGENTS;
    int threads = 128;
    int blocks = (total + threads - 1) / threads;
    k_batch_compute_callout_mask<<<blocks, threads, 0, stream>>>(
        b->d_envs, b->n_envs, d_callout_mask
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_batch_step_ex(
    TSCudaBatch *b,
    const uint8_t *d_move_dirs,
    const uint8_t *d_aim_deltas,
    const uint8_t *d_stance_acts,
    const uint8_t *d_callouts,
    const uint8_t *d_postures,
    float *d_self_obs,
    float *d_ray_obs,
    float *d_tokens,
    uint8_t *d_token_mask,
    float *d_rule_card,
    float *d_global_state,
    float *d_rewards,
    uint8_t *d_dones,
    uint8_t *d_callout_mask,
    uint8_t auto_reset,
    void *cuda_stream
) {
    if (!b || !d_move_dirs || !d_aim_deltas || !d_stance_acts ||
        !d_self_obs || !d_ray_obs || !d_tokens || !d_token_mask ||
        !d_rule_card || !d_global_state || !d_rewards || !d_dones) {
        return -1;
    }
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_batch_step_physics<<<blocks, threads, 0, stream>>>(
        b->d_envs, b->n_envs,
        d_move_dirs, d_aim_deltas, d_stance_acts, d_callouts, d_postures,
        d_rewards, d_dones, auto_reset,
        b->d_bfs_dirty, b->d_static_dirty, b->d_region_bfs_dirty
    );
    if (cudaGetLastError() != cudaSuccess) return -3;

    k_batch_observe<<<b->n_envs, 256, 0, stream>>>(
        b->d_envs, b->n_envs, nullptr,
        d_self_obs, d_ray_obs, d_tokens, d_token_mask, d_rule_card, d_global_state
    );
    if (cudaGetLastError() != cudaSuccess) return -3;

    if (d_callout_mask != nullptr) {
        int cm_total = b->n_envs * TS_MAX_AGENTS;
        int cm_threads = 128;
        int cm_blocks = (cm_total + cm_threads - 1) / cm_threads;
        k_batch_compute_callout_mask<<<cm_blocks, cm_threads, 0, stream>>>(
            b->d_envs, b->n_envs, d_callout_mask
        );
        if (cudaGetLastError() != cudaSuccess) return -3;
    }
    return 0;
}

int ts_cuda_batch_step(
    TSCudaBatch *b,
    const uint8_t *d_move_dirs,
    const uint8_t *d_aim_deltas,
    const uint8_t *d_stance_acts,
    float *d_self_obs,
    float *d_ray_obs,
    float *d_tokens,
    uint8_t *d_token_mask,
    float *d_rule_card,
    float *d_global_state,
    float *d_rewards,
    uint8_t *d_dones,
    uint8_t auto_reset,
    void *cuda_stream
) {
    return ts_cuda_batch_step_ex(
        b,
        d_move_dirs,
        d_aim_deltas,
        d_stance_acts,
        nullptr,
        nullptr,
        d_self_obs,
        d_ray_obs,
        d_tokens,
        d_token_mask,
        d_rule_card,
        d_global_state,
        d_rewards,
        d_dones,
        nullptr,
        auto_reset,
        cuda_stream
    );
}

static int ensure_cache_buffers(
    TSCudaBatch *b, int need_static_tiles, int need_site_bfs, cudaStream_t stream
) {
    if (need_static_tiles && b->d_static_tiles == nullptr) {
        if (cudaMalloc(&b->d_static_tiles, (size_t)b->n_envs * TS_MAP_CELLS) != cudaSuccess) return -2;
        if (cudaMemsetAsync(b->d_static_dirty, 1, (size_t)b->n_envs, stream) != cudaSuccess) return -2;
    }
    if (need_static_tiles && b->d_scratch_envs == nullptr) {
        int n_sc = (b->n_envs < TS_CUDA_SCRATCH_CAP) ? b->n_envs : TS_CUDA_SCRATCH_CAP;
        if (cudaMalloc(&b->d_scratch_envs, (size_t)n_sc * sizeof(TSEnv)) != cudaSuccess) return -2;
        b->n_scratch_envs = n_sc;
    }
    if (need_site_bfs && b->d_site_bfs == nullptr) {
        if (cudaMalloc(&b->d_site_bfs, (size_t)b->n_envs * 2u * TS_MAP_CELLS) != cudaSuccess) return -2;
        if (cudaMemsetAsync(b->d_bfs_dirty, 1, (size_t)b->n_envs, stream) != cudaSuccess) return -2;
    }
    return 0;
}

int ts_cuda_ensure_nav_cache(
    TSCudaBatch *b,
    int need_static_tiles,
    int need_site_bfs,
    void *cuda_stream
) {
    if (!b) return -1;
    if (!need_static_tiles && !need_site_bfs) return 0;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int rc = ensure_cache_buffers(b, need_static_tiles, need_site_bfs, stream);
    if (rc != 0) return rc;

    int grid = need_static_tiles ? b->n_scratch_envs : b->n_envs;
    k_batch_update_nav_cache<<<grid, 128, 0, stream>>>(
        b->d_envs, b->n_envs,
        need_static_tiles, need_site_bfs,
        b->d_bfs_dirty, b->d_static_dirty,
        b->d_static_tiles, b->d_site_bfs,
        b->d_scratch_envs,
        0
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_batch_compute_rollout_extras(
    TSCudaBatch *b,
    float *d_nav_obs,
    float *d_critic_map,
    float *d_armed_geo_dist,
    int refresh_cache,
    void *cuda_stream
) {
    if (!b) return -1;
    if (!d_nav_obs && !d_critic_map && !d_armed_geo_dist) return 0;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;

    cudaStream_t stream = to_stream(cuda_stream);
    int need_static = (d_nav_obs != nullptr) ? 1 : 0;
    int need_bfs = 1;
    int rc = ensure_cache_buffers(b, need_static, need_bfs, stream);
    if (rc != 0) return rc;

    if (refresh_cache) {
        int grid = need_static ? b->n_scratch_envs : b->n_envs;
        k_batch_update_nav_cache<<<grid, 128, 0, stream>>>(
            b->d_envs, b->n_envs,
            need_static, need_bfs,
            b->d_bfs_dirty, b->d_static_dirty,
            b->d_static_tiles, b->d_site_bfs,
            b->d_scratch_envs,
            0
        );
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    k_batch_compute_rollout_extras<<<b->n_envs, 128, 0, stream>>>(
        b->d_envs, b->n_envs,
        b->d_static_tiles, b->d_site_bfs,
        d_nav_obs, d_critic_map, d_armed_geo_dist
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_batch_query_site_bfs(
    TSCudaBatch *b,
    uint8_t *d_dist_a,
    uint8_t *d_dist_b,
    uint8_t *d_armed_dist,
    int refresh_cache,
    void *cuda_stream
) {
    if (!b) return -1;
    if (!d_dist_a && !d_dist_b && !d_armed_dist) return 0;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int rc = ensure_cache_buffers(b, 0, 1, stream);
    if (rc != 0) return rc;

    if (refresh_cache) {
        k_batch_update_nav_cache<<<b->n_envs, 128, 0, stream>>>(
            b->d_envs, b->n_envs, 0, 1,
            b->d_bfs_dirty, b->d_static_dirty,
            b->d_static_tiles, b->d_site_bfs,
            b->d_scratch_envs,
            0
        );
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_batch_query_site_bfs<<<blocks, threads, 0, stream>>>(
        b->d_envs, b->n_envs, b->d_site_bfs, d_dist_a, d_dist_b, d_armed_dist
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_get_env_state(
    TSCudaBatch *b, int env_idx, uint8_t *h_dst, int dst_bytes, void *cuda_stream
) {
    if (!b || !h_dst || env_idx < 0 || env_idx >= b->n_envs || dst_bytes < (int)sizeof(TSEnv)) {
        return -1;
    }
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(
        h_dst, &b->d_envs[env_idx], sizeof(TSEnv), cudaMemcpyDeviceToHost, stream
    );
    if (err != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return (int)sizeof(TSEnv);
}

int ts_cuda_set_env_state(
    TSCudaBatch *b, int env_idx, const uint8_t *h_src, int src_bytes, void *cuda_stream
) {
    if (!b || !h_src || env_idx < 0 || env_idx >= b->n_envs || src_bytes < (int)sizeof(TSEnv)) {
        return -1;
    }
    TSEnv tmp;
    memcpy(&tmp, h_src, sizeof(TSEnv));
    int vrc = ts_validate_env_state(&tmp);
    if (vrc != 0) return vrc;

    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(
        &b->d_envs[env_idx], &tmp, sizeof(TSEnv), cudaMemcpyHostToDevice, stream
    );
    if (err != cudaSuccess) return -2;
    k_mark_dirty_single<<<1, 1, 0, stream>>>(
        b->d_bfs_dirty, b->d_static_dirty, b->d_region_bfs_dirty, env_idx
    );
    if (cudaGetLastError() != cudaSuccess) return -3;
    return (int)sizeof(TSEnv);
}

int ts_cuda_reseed_env_rng(TSCudaBatch *b, int env_idx, uint64_t seed, void *cuda_stream) {
    if (!b || env_idx < 0 || env_idx >= b->n_envs) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    k_reseed_env_rng<<<1, 1, 0, stream>>>(b->d_envs, env_idx, seed);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_prepare_retake_state(TSCudaBatch *b, int env_idx, uint64_t seed, void *cuda_stream) {
    if (!b || env_idx < 0 || env_idx >= b->n_envs) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    k_prepare_retake_state<<<1, 1, 0, stream>>>(b->d_envs, env_idx, seed, b->d_region_bfs_dirty);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_get_env_spec(TSCudaBatch *b, int env_idx, TSMutatorSpec *h_out_spec, void *cuda_stream) {
    if (!b || !h_out_spec || env_idx < 0 || env_idx >= b->n_envs) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(
        h_out_spec, &b->d_envs[env_idx].spec, sizeof(TSMutatorSpec), cudaMemcpyDeviceToHost, stream
    );
    if (err != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_get_stats(TSCudaBatch *b, int env_idx, TSEpisodeStats *h_out_stats, void *cuda_stream) {
    if (!b || !h_out_stats || env_idx < 0 || env_idx >= b->n_envs) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(
        h_out_stats, &b->d_envs[env_idx].stats, sizeof(TSEpisodeStats), cudaMemcpyDeviceToHost, stream
    );
    if (err != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_get_stats_batch(
    TSCudaBatch *b,
    const int *h_env_idxs,
    int count,
    TSEpisodeStats *h_out_stats,
    void *cuda_stream
) {
    if (!b || !h_env_idxs || !h_out_stats || count < 0 || count > b->n_envs) return -1;
    if (count == 0) return 0;
    for (int k = 0; k < count; ++k) {
        if (h_env_idxs[k] < 0 || h_env_idxs[k] >= b->n_envs) return -1;
    }
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    cudaError_t err = cudaMemcpyAsync(
        b->d_idx_buf, h_env_idxs, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, stream
    );
    if (err != cudaSuccess) return -2;

    int threads = 64;
    int blocks = (count + threads - 1) / threads;
    k_gather_stats<<<blocks, threads, 0, stream>>>(b->d_envs, b->d_idx_buf, count, b->d_stats_buf);
    if (cudaGetLastError() != cudaSuccess) return -3;

    err = cudaMemcpyAsync(
        h_out_stats, b->d_stats_buf, (size_t)count * sizeof(TSEpisodeStats), cudaMemcpyDeviceToHost, stream
    );
    if (err != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_get_map_tiles(TSCudaBatch *b, int env_idx, uint8_t *h_out_tiles, void *cuda_stream) {
    if (!b || !h_out_tiles || env_idx < 0 || env_idx >= b->n_envs) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(
        h_out_tiles, b->d_envs[env_idx].tiles, TS_MAP_CELLS, cudaMemcpyDeviceToHost, stream
    );
    if (err != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_batch_get_events(
    TSCudaBatch *b,
    TSEvent *h_out_events,
    uint8_t *h_out_counts,
    void *cuda_stream
) {
    if (!b || !h_out_events || !h_out_counts) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    if (b->d_events_buf == nullptr) {
        size_t ev_bytes = (size_t)b->n_envs * TS_MAX_EVENTS * sizeof(TSEvent);
        if (cudaMalloc(&b->d_events_buf, ev_bytes) != cudaSuccess) {
            return -2;
        }
        if (cudaMemsetAsync(b->d_events_buf, 0, ev_bytes, stream) != cudaSuccess) {
            return -2;
        }
    }
    if (b->d_event_counts_buf == nullptr) {
        if (cudaMalloc(&b->d_event_counts_buf, (size_t)b->n_envs * sizeof(uint8_t)) != cudaSuccess) {
            return -2;
        }
    }

    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_gather_events<<<blocks, threads, 0, stream>>>(b->d_envs, b->n_envs, b->d_events_buf, b->d_event_counts_buf);
    if (cudaGetLastError() != cudaSuccess) return -3;

    if (cudaMemcpyAsync(
            h_out_counts, b->d_event_counts_buf, (size_t)b->n_envs * sizeof(uint8_t),
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaMemcpyAsync(
            h_out_events, b->d_events_buf, (size_t)b->n_envs * TS_MAX_EVENTS * sizeof(TSEvent),
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_batch_get_agent_posture(
    TSCudaBatch *b,
    uint8_t *h_out_posture,
    void *cuda_stream
) {
    if (!b || !h_out_posture) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    size_t bytes = (size_t)b->n_envs * TS_MAX_AGENTS * sizeof(uint8_t);
    if (b->d_posture_buf == nullptr) {
        if (cudaMalloc(&b->d_posture_buf, bytes) != cudaSuccess) {
            return -2;
        }
    }

    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_gather_agent_posture<<<blocks, threads, 0, stream>>>(b->d_envs, b->n_envs, b->d_posture_buf);
    if (cudaGetLastError() != cudaSuccess) return -3;

    if (cudaMemcpyAsync(
            h_out_posture, b->d_posture_buf, bytes,
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_batch_get_auto_posture_flags(
    TSCudaBatch *b,
    uint8_t *d_out_flags,
    void *cuda_stream
) {
    if (!b || !d_out_flags) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_gather_auto_posture_flags<<<blocks, threads, 0, stream>>>(
        b->d_envs, b->n_envs, d_out_flags
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ts_cuda_get_site_bfs_maps(TSCudaBatch *b, uint8_t *h_out_bfs, void *cuda_stream) {
    if (!b || !h_out_bfs) return -1;
    int rc = ts_cuda_ensure_nav_cache(b, 0, 1, cuda_stream);
    if (rc != 0) return rc;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    if (cudaMemcpyAsync(
            h_out_bfs, b->d_site_bfs, (size_t)b->n_envs * 2u * TS_MAP_CELLS,
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_get_static_tiles(TSCudaBatch *b, uint8_t *h_out_tiles, void *cuda_stream) {
    if (!b || !h_out_tiles) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int rc = ensure_cache_buffers(b, 1, 0, stream);
    if (rc != 0) return rc;
    k_batch_update_nav_cache<<<b->n_scratch_envs, 128, 0, stream>>>(
        b->d_envs, b->n_envs,
        1, 0,
        nullptr, b->d_static_dirty,
        b->d_static_tiles, nullptr,
        b->d_scratch_envs,
        1
    );
    if (cudaGetLastError() != cudaSuccess) return -3;
    if (cudaMemcpyAsync(
            h_out_tiles, b->d_static_tiles, (size_t)b->n_envs * TS_MAP_CELLS,
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_batch_compute_multimodal_obs(
    TSCudaBatch *b,
    float *d_vis,
    float *d_audio,
    const uint8_t *d_vis_mask,
    void *cuda_stream
) {
    if (!b) return -1;
    if (!d_vis && !d_audio) return 0;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);

    if (d_audio != nullptr) {
        k_batch_compute_audio_obs<<<b->n_envs, 32, 0, stream>>>(b->d_envs, b->n_envs, d_audio);
        if (cudaGetLastError() != cudaSuccess) return -3;
    }
    if (d_vis != nullptr) {
        dim3 grid((unsigned int)b->n_envs, (unsigned int)TS_MAX_AGENTS, 1u);
        k_batch_compute_vis_obs<<<grid, 256, 0, stream>>>(b->d_envs, b->n_envs, d_vis, d_vis_mask);
        if (cudaGetLastError() != cudaSuccess) return -3;
    }
    return 0;
}

int ts_cuda_copy_static_tiles_device(
    TSCudaBatch *b,
    uint8_t *d_out_tiles,
    int refresh_cache,
    void *cuda_stream
) {
    if (!b || !d_out_tiles) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    int rc = ensure_cache_buffers(b, 1, 0, stream);
    if (rc != 0) return rc;
    if (refresh_cache != 0) {
        k_batch_update_nav_cache<<<b->n_scratch_envs, 128, 0, stream>>>(
            b->d_envs, b->n_envs,
            1, 0,
            nullptr, b->d_static_dirty,
            b->d_static_tiles, nullptr,
            b->d_scratch_envs,
            0
        );
        if (cudaGetLastError() != cudaSuccess) return -3;
    }
    if (cudaMemcpyAsync(
            d_out_tiles, b->d_static_tiles, (size_t)b->n_envs * TS_MAP_CELLS,
            cudaMemcpyDeviceToDevice, stream
        ) != cudaSuccess) {
        return -2;
    }
    return 0;
}

void ts_cuda_batch_update_slam_ledger(
    TSCudaBatch *batch,
    const uint8_t *d_reset_mask,
    const uint8_t *d_active_mask,
    float *d_slam_ledger,
    void *stream
) {
    if (!batch || !d_slam_ledger || batch->n_envs <= 0) return;
    ScopedCudaDevice dev_guard(batch->device_id);
    if (!dev_guard.ok()) return;
    cudaStream_t s = to_stream(stream);
    dim3 grid((unsigned int)batch->n_envs, (unsigned int)TS_MAX_AGENTS, 1u);
    k_batch_update_slam_ledger<<<grid, 32, 0, s>>>(
        batch->d_envs, batch->n_envs, d_reset_mask, d_active_mask, d_slam_ledger
    );
}

void ts_cuda_reset_slam_ledger_env(
    TSCudaBatch *batch,
    int env_idx,
    float *d_slam_ledger,
    void *stream
) {
    if (!batch || !d_slam_ledger || env_idx < 0 || env_idx >= batch->n_envs) return;
    ScopedCudaDevice dev_guard(batch->device_id);
    if (!dev_guard.ok()) return;
    cudaStream_t s = to_stream(stream);
    dim3 grid(1u, (unsigned int)TS_MAX_AGENTS, 1u);
    k_reset_slam_ledger_env<<<grid, 32, 0, s>>>(batch->d_envs, env_idx, d_slam_ledger);
}

void ts_cuda_batch_ensure_region_bfs(
    TSCudaBatch *batch,
    uint8_t *d_out_region_bfs,
    uint8_t *d_out_region_walkable,
    float *d_out_region_static_feats,
    void *stream
) {
    if (!batch || !d_out_region_bfs || !d_out_region_walkable || !d_out_region_static_feats || batch->n_envs <= 0) {
        return;
    }
    ScopedCudaDevice dev_guard(batch->device_id);
    if (!dev_guard.ok()) return;
    cudaStream_t s = to_stream(stream);

    /* Ensure d_static_tiles is allocated and up-to-date before computing 16-region BFS */
    int rc = ensure_cache_buffers(batch, 1, 0, s);
    if (rc != 0) return;
    k_batch_update_nav_cache<<<batch->n_scratch_envs, 128, 0, s>>>(
        batch->d_envs, batch->n_envs,
        1, 0,
        nullptr, batch->d_static_dirty,
        batch->d_static_tiles, nullptr,
        batch->d_scratch_envs,
        0
    );
    if (cudaGetLastError() != cudaSuccess) return;

    dim3 grid((unsigned int)batch->n_envs, (unsigned int)TS_NUM_SUBGOAL_REGIONS, 1u);
    k_batch_compute_region_bfs<<<grid, 128, 0, s>>>(
        batch->d_static_tiles,
        batch->d_envs,
        batch->n_envs,
        batch->d_region_bfs_dirty,
        d_out_region_bfs,
        d_out_region_walkable,
        d_out_region_static_feats
    );
    if (cudaGetLastError() != cudaSuccess) return;

    (void)cudaMemsetAsync(batch->d_region_bfs_dirty, 0, (size_t)batch->n_envs * sizeof(uint8_t), s);
}

} /* extern "C" */

__global__ void k_gather_comms_events(
    const TSEnv *envs,
    int n_envs,
    TSCommsEvent *out_events,
    uint8_t *out_counts
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;
    const TSEnv *env = &envs[e];
    uint8_t cnt = (env->comms.event_count <= TS_MAX_COMMS_EVENTS)
        ? env->comms.event_count : (uint8_t)TS_MAX_COMMS_EVENTS;
    out_counts[e] = cnt;
    TSCommsEvent *dst = &out_events[(size_t)e * TS_MAX_COMMS_EVENTS];
    for (uint8_t k = 0u; k < cnt; ++k) {
        dst[k] = env->comms.events[k];
    }
}

__global__ void k_gather_comms_stats(
    const TSEnv *envs,
    int n_envs,
    TSCommsStats *out_stats
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_envs) return;
    out_stats[e] = envs[e].comms.stats;
}

__global__ void k_set_human_caller_seat(
    TSEnv *envs,
    int env_idx,
    int agent_idx,
    uint8_t is_human,
    uint8_t opt_in_caller
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (agent_idx < 0 || agent_idx >= TS_MAX_AGENTS) return;
    TSEnv *env = &envs[env_idx];
    uint32_t bit = 1u << (uint32_t)agent_idx;
    if (is_human) env->comms.human_seat_mask |= bit;
    else env->comms.human_seat_mask &= ~bit;
    if (is_human && opt_in_caller) env->comms.human_caller_optin_mask |= bit;
    else env->comms.human_caller_optin_mask &= ~bit;
    ts_comms_update_callers(env);
}

extern "C" {

int ts_cuda_batch_get_comms_events(
    TSCudaBatch *b,
    TSCommsEvent *h_out_events,
    uint8_t *h_out_counts,
    void *cuda_stream
) {
    if (!b || !h_out_events || !h_out_counts) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    if (b->d_comms_events_buf == nullptr) {
        size_t ev_bytes = (size_t)b->n_envs * TS_MAX_COMMS_EVENTS * sizeof(TSCommsEvent);
        if (cudaMalloc(&b->d_comms_events_buf, ev_bytes) != cudaSuccess) return -2;
        if (cudaMemsetAsync(b->d_comms_events_buf, 0, ev_bytes, stream) != cudaSuccess) return -2;
    }
    if (b->d_comms_event_counts_buf == nullptr) {
        if (cudaMalloc(&b->d_comms_event_counts_buf, (size_t)b->n_envs * sizeof(uint8_t)) != cudaSuccess) return -2;
    }
    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_gather_comms_events<<<blocks, threads, 0, stream>>>(
        b->d_envs, b->n_envs, b->d_comms_events_buf, b->d_comms_event_counts_buf
    );
    if (cudaGetLastError() != cudaSuccess) return -3;
    if (cudaMemcpyAsync(
            h_out_counts, b->d_comms_event_counts_buf, (size_t)b->n_envs * sizeof(uint8_t),
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) return -2;
    if (cudaMemcpyAsync(
            h_out_events, b->d_comms_events_buf, (size_t)b->n_envs * TS_MAX_COMMS_EVENTS * sizeof(TSCommsEvent),
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_batch_get_comms_stats(
    TSCudaBatch *b,
    TSCommsStats *h_out_stats,
    void *cuda_stream
) {
    if (!b || !h_out_stats) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    if (b->d_comms_stats_buf == nullptr) {
        if (cudaMalloc(&b->d_comms_stats_buf, (size_t)b->n_envs * sizeof(TSCommsStats)) != cudaSuccess) return -2;
    }
    int threads = 64;
    int blocks = (b->n_envs + threads - 1) / threads;
    k_gather_comms_stats<<<blocks, threads, 0, stream>>>(b->d_envs, b->n_envs, b->d_comms_stats_buf);
    if (cudaGetLastError() != cudaSuccess) return -3;
    if (cudaMemcpyAsync(
            h_out_stats, b->d_comms_stats_buf, (size_t)b->n_envs * sizeof(TSCommsStats),
            cudaMemcpyDeviceToHost, stream
        ) != cudaSuccess) return -2;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;
    return 0;
}

int ts_cuda_set_human_caller_seat(
    TSCudaBatch *b,
    int env_idx,
    int agent_idx,
    uint8_t is_human,
    uint8_t opt_in_caller,
    void *cuda_stream
) {
    if (!b || env_idx < 0 || env_idx >= b->n_envs || agent_idx < 0 || agent_idx >= TS_MAX_AGENTS) return -1;
    ScopedCudaDevice dev_guard(b->device_id);
    if (!dev_guard.ok()) return -2;
    cudaStream_t stream = to_stream(cuda_stream);
    k_set_human_caller_seat<<<1, 1, 0, stream>>>(b->d_envs, env_idx, agent_idx, is_human, opt_in_caller);
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;
}

} /* extern "C" */
