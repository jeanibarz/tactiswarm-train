/* Included by sim/tactiswarm_core.c — do not compile standalone. */

/* ============================================================================
 * Deterministic PRNG (SplitMix64 seeding + xoroshiro128+)
 * ============================================================================ */

TS_HD static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

TS_HD static inline void rng_seed(uint64_t state[2], uint64_t seed) {
    uint64_t s = seed ^ 0x517cc1b727220a95ULL;
    state[0] = splitmix64(&s);
    state[1] = splitmix64(&s);
    if (state[0] == 0ULL && state[1] == 0ULL) {
        state[0] = 1ULL;
    }
}

TS_HD static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

TS_HD static inline uint64_t rng_next(uint64_t s[2]) {
    const uint64_t s0 = s[0];
    uint64_t s1 = s[1];
    const uint64_t result = s0 + s1;
    s1 ^= s0;
    s[0] = rotl64(s0, 24) ^ s1 ^ (s1 << 16);
    s[1] = rotl64(s1, 37);
    return result;
}

TS_HD static inline float rng_f01(uint64_t s[2]) {
    return (float)(rng_next(s) >> 40) * (1.0f / 16777216.0f);
}

TS_HD static inline int rng_range(uint64_t s[2], int lo, int hi) {
    if (hi <= lo) return lo;
    return lo + (int)(rng_next(s) % (uint64_t)(hi - lo + 1));
}

TS_HD static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

TS_HD static inline float wrap_angle(float a) {
    while (a > TS_PI) a -= TS_TWO_PI;
    while (a < -TS_PI) a += TS_TWO_PI;
    return a;
}

TS_HD static inline uint8_t tile_at(const uint8_t *tiles, int tx, int ty) {
    if ((unsigned)tx >= TS_MAP_W || (unsigned)ty >= TS_MAP_H) {
        return TS_TILE_WALL;
    }
    return tiles[ty * TS_MAP_W + tx];
}

/* Vision/hitscan occlusion: LOW_COVER is transparent; DOOR blocks sightlines & bullets */
TS_HD static inline int tile_blocks_vision(uint8_t t) {
    return (t == TS_TILE_WALL || t == TS_TILE_THIN_COVER || t == TS_TILE_DOOR);
}

/* Movement/spawn collision: LOW_COVER and closed DOOR block movement */
TS_HD static inline int tile_blocks_move(uint8_t t) {
    return (t == TS_TILE_WALL || t == TS_TILE_THIN_COVER || t == TS_TILE_LOW_COVER || t == TS_TILE_DOOR);
}

/* BFS reachability predicate treating breachable doors as passable */
TS_HD static inline int tile_blocks_bfs_doors_open(uint8_t t) {
    return (t == TS_TILE_WALL || t == TS_TILE_THIN_COVER || t == TS_TILE_LOW_COVER);
}

/* Clearance-aware cardinal edge test for TS_AGENT_RADIUS = 0.65m (diameter 1.30m > 1.0m tile).
 * Blocks both 1-tile-wide corridors and staggered 1-tile corner pinches (e.g. diagonal walls
 * separated by a 1.0m offset gap). Callers must guarantee both idx and nidx are strictly interior
 * (1 <= x, y <= dim - 2 <= TS_MAP_W - 2) so +/-1 and +/-TS_MAP_W stay in bounds. Symmetric. */
TS_HD static inline int bfs_edge_pinched_idx(
    const uint8_t *tiles, int idx, int nidx, int dx
) {
    if (dx != 0) {
        int blk_n = tile_blocks_bfs_doors_open(tiles[idx - TS_MAP_W]) ||
                    tile_blocks_bfs_doors_open(tiles[nidx - TS_MAP_W]);
        int blk_s = tile_blocks_bfs_doors_open(tiles[idx + TS_MAP_W]) ||
                    tile_blocks_bfs_doors_open(tiles[nidx + TS_MAP_W]);
        return blk_n && blk_s;
    }
    int blk_w = tile_blocks_bfs_doors_open(tiles[idx - 1]) ||
                tile_blocks_bfs_doors_open(tiles[nidx - 1]);
    int blk_e = tile_blocks_bfs_doors_open(tiles[idx + 1]) ||
                tile_blocks_bfs_doors_open(tiles[nidx + 1]);
    return blk_w && blk_e;
}

/* Shared C99/CUDA geodesic BFS inner predicates (#1096 P2). */
TS_HD static inline int ts_bfs_cell_in_site_seed(
    const uint8_t *tiles, int x, int y, float site_x, float site_y, float r2
) {
    float dx = ((float)x + 0.5f) - site_x;
    float dy = ((float)y + 0.5f) - site_y;
    return (dx * dx + dy * dy <= r2) && !tile_blocks_bfs_doors_open(tiles[y * TS_MAP_W + x]);
}

TS_HD static inline int ts_bfs_fallback_seed_idx(int dim, float site_x, float site_y) {
    int sx = (int)floorf(site_x);
    int sy = (int)floorf(site_y);
    if (sx < 1) sx = 1;
    if (sx > dim - 2) sx = dim - 2;
    if (sy < 1) sy = 1;
    if (sy > dim - 2) sy = dim - 2;
    return sy * TS_MAP_W + sx;
}

/* Cardinal BFS step guard: checks walkability of to_idx + smooth_nav pinch check.
 * Callers must guarantee both from_idx and to_idx are strictly interior
 * (1 <= x, y <= dim - 2 <= TS_MAP_W - 2) so +/-1 and +/-TS_MAP_W stay in bounds.
 * On CUDA pull-style calls, from_idx is guaranteed interior indirectly because border
 * cells remain 255 and s_dist[nbr] == level (<= 254) runs before this helper — do not
 * reorder the && operands. Because bfs_edge_pinched_idx() is symmetric in its cell pair
 * and checks only dx != 0, CUDA (neighbor -> cur) matches C99 (cur -> neighbor). */
TS_HD static inline int ts_bfs_can_step_cardinal(
    const uint8_t *tiles, int from_idx, int to_idx, int dx, int smooth_nav
) {
    if (tile_blocks_bfs_doors_open(tiles[to_idx])) return 0;
    if (smooth_nav && bfs_edge_pinched_idx(tiles, from_idx, to_idx, dx)) return 0;
    return 1;
}

/* Post-BFS interior LOW_COVER 4-neighbor minimum-plus-one distance (caller guards !smooth_nav,
 * tiles[idx] == TS_TILE_LOW_COVER, and 1 <= x, y < dim - 1). */
TS_HD static inline uint8_t ts_bfs_low_cover_neighbor_dist(
    const uint8_t *tiles, const uint8_t *dist, int idx
) {
    uint8_t min_n = TS_BFS_UNREACHABLE;
    const int nidxs[4] = { idx + 1, idx - 1, idx + TS_MAP_W, idx - TS_MAP_W };
    for (int k = 0; k < 4; ++k) {
        int nidx = nidxs[k];
        if (tiles[nidx] == TS_TILE_LOW_COVER) continue;
        uint8_t nd = dist[nidx];
        if (nd < min_n) min_n = nd;
    }
    if (min_n < TS_BFS_UNREACHABLE) {
        return (min_n < 254u) ? (uint8_t)(min_n + 1u) : 254u;
    }
    return TS_BFS_UNREACHABLE;
}

/* ============================================================================
 * Mutator Defaults & Presets
 * ============================================================================ */

#ifndef TS_CUDA_CORE_ONLY
void ts_default_mutator(TSMutatorSpec *spec, uint32_t map_seed) {
    if (!spec) return;
    memset(spec, 0, sizeof(*spec));
    spec->speed_mult = 1.0f;
    spec->hp_mult = 1.0f;
    spec->flank_dmg_mult = 2.0f;
    spec->fov_deg = 100.0f;
    spec->vision_range = TS_DEFAULT_VISION_RANGE;
    spec->sound_range_mult = 1.0f;
    spec->radio_range = 14.0f;
    spec->rule_flags = TS_DEFAULT_RULE_FLAGS;
    spec->map_seed = map_seed;
    spec->max_ticks = 0u; /* 0 = resolve per-map default in sanitize_spec() */
    spec->capture_ticks = 80;
    spec->defuse_ticks = (uint16_t)TS_DEFAULT_DEFUSE_TICKS;
    spec->plant_fuse_ticks = (uint16_t)TS_DEFAULT_FUSE_TICKS;
    spec->team_size = 5;
    spec->action_delay_ticks = 0;
    spec->smoke_duration_s = 8;
    spec->protocol_b_card = 1;
    spec->friction = 1.0f;
    spec->map_id = 0u;
    spec->map_select = TS_MAPSEL_EXPLICIT;
    spec->map_flags = 0u;
    spec->smoke_radius = 4.5f;
    spec->spread_mult_q4 = 16u;
    spec->suppress_mult_q4 = 16u;
    spec->mag_mult_q4 = 16u;
    spec->weapon_lock = 0u;
}

void ts_preset_mutator(TSMutatorSpec *spec, int preset_id, uint32_t map_seed) {
    ts_default_mutator(spec, map_seed);
    switch (preset_id) {
        case 0: /* classic_5v5 */
            break;
        case 1: /* total_blackout */
            spec->fov_deg = 60.0f;
            spec->sound_range_mult = 1.6f;
            spec->protocol_b_card = 1;
            break;
        case 2: /* paper_walls */
            spec->rule_flags |= TS_RULE_PAPER_WALLS;
            spec->protocol_b_card = 1;
            break;
        case 3: /* proximity_radio */
            spec->rule_flags |= TS_RULE_PROXIMITY_RADIO;
            spec->radio_range = 14.0f;
            spec->protocol_b_card = 1;
            break;
        case 4: /* ricochet_arena */
            spec->rule_flags |= TS_RULE_RICOCHET;
            spec->protocol_b_card = 0;
            break;
        case 5: /* glass_cannon */
            spec->hp_mult = 0.35f;
            spec->speed_mult = 1.25f;
            spec->friction = 0.45f;
            spec->protocol_b_card = 0;
            break;
        case 6: /* friendly_fire */
            spec->rule_flags |= TS_RULE_FRIENDLY_FIRE;
            spec->protocol_b_card = 1;
            break;
        case 7: /* swarm_8v8 */
            spec->team_size = 8;
            spec->protocol_b_card = 1;
            break;
        case 8: /* explosive_breach */
            spec->rule_flags |= TS_RULE_HE_GRENADES;
            spec->protocol_b_card = 1;
            break;
        default:
            break;
    }
}
#endif /* !TS_CUDA_CORE_ONLY */

/* ============================================================================
 * Curated Multi-Map Registry & Procedural Map Generators (Maps 0..19)
 * ============================================================================ */
TS_HD static inline uint8_t ts_resolve_map_id_impl(const TSMutatorSpec *spec) {
    if (!spec) return 0u;
    switch (spec->map_select) {
        case TS_MAPSEL_POOL_SMALL:
        case TS_MAPSEL_POOL_ALL: {
            uint64_t x = ((uint64_t)spec->map_seed ^ 0xD1B54A32D192ED03ULL) + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31);
            uint64_t denom = (spec->map_select == TS_MAPSEL_POOL_SMALL)
                                 ? (uint64_t)TS_NUM_SMALL_MAPS
                                 : (uint64_t)TS_NUM_MAPS;
            return (uint8_t)(x % denom);
        }
        case TS_MAPSEL_EXPLICIT:
        default:
            return (spec->map_id < TS_NUM_TOTAL_MAPS) ? spec->map_id : 0u;
    }
}

#ifndef TS_CUDA_CORE_ONLY
/* Public C99 map-pool API (defined in TU, matches sanitize_spec() on invalid map_select) */
uint8_t ts_resolve_map_id(const TSMutatorSpec *spec) {
    return ts_resolve_map_id_impl(spec);
}

int ts_num_maps(void) {
    return TS_NUM_MAPS;
}

int ts_num_small_maps(void) {
    return TS_NUM_SMALL_MAPS;
}

int ts_num_large_maps(void) {
    return TS_NUM_LARGE_MAPS;
}

int ts_num_custom_maps(void) {
    return TS_NUM_CUSTOM_MAPS;
}

int ts_map_dim(uint8_t map_id) {
    return ts_map_logical_dim(map_id);
}

uint16_t ts_map_max_ticks(uint8_t map_id) {
    return ts_map_default_max_ticks(map_id);
}
#endif

#include "tactiswarm_maps.h"

