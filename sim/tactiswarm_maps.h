#ifndef TACTISWARM_MAPS_H
#define TACTISWARM_MAPS_H

/* ============================================================================
 * TactiSwarm 2D — Curated Tactical Map Pool (20 Maps: IDs 0..19)
 *
 * Small Pool (64x64, IDs 0..9):
 *   Map 0: Outpost        (Classic 3-lane compound, SW->NE)
 *   Map 1: Sandgate       (Dust2-inspired trident + smokeable Mid Doors, S->N)
 *   Map 2: Bazaar         (Mirage-inspired market + Watchtower room, E->W)
 *   Map 3: Old Town       (Inferno-inspired North Banana + Apartments, W->E)
 *   Map 4: Reactor        (Nuke/R6-inspired 2-door Reactor + soft-wall sites, NW->SE)
 *   Map 5: Depot          (Cache-inspired CW/CCW Pinwheel Yard + Vent flank, N->S)
 *   Map 6: Carousel       (Ancient/Ring-inspired Outer Ring + 2-door Sanctum, S->N)
 *   Map 7: Switchyard     (Train-inspired parallel boxcars + vault flatcars, E->W)
 *   Map 8: Canal          (Overpass-inspired drained trench + 3 bridges, SW->NE)
 *   Map 9: Killhouse      (Pool Day/Shoothouse compact 52x52 CQB murder-grid, SE->NW)
 *
 * Large Pool (96..128, IDs 10..19, defined in tactiswarm_maps_large.h):
 *   Map 10: Bella Italia  (128x128, CS Italy inspired market & wine cellar, S->N)
 *   Map 11: Corporate     (112x112, CS Office inspired room grid & cubicles, W->E)
 *   Map 12: Mirage Grand  (128x128, full-scale Mirage, E->W)
 *   Map 13: Dust Valley   (128x128, full-scale Dust2, S->N)
 *   Map 14: Inferno Manor (112x112, full-scale Inferno, W->E)
 *   Map 15: Overpass Park (128x128, full-scale Overpass, SW->NE)
 *   Map 16: Vertigo Deck  (96x96,   CS Vertigo construction deck, S->N)
 *   Map 17: Cobblestone   (128x128, CS Cbble castle & courtyard, NW->SE)
 *   Map 18: Ziggurat      (112x112, CS Aztec/Ancient 3 bridges & sanctum, N->S)
 *   Map 19: Agency        (96x96,   CS Agency skylight atrium & penthouse, E->W)
 *
 * Hard invariants obeyed by ALL 20 maps across all map_seed values:
 *   - Logical square arena [0..dim-1, 0..dim-1] with solid WALL border; padding
 *     outside dim is filled with TS_TILE_WALL (buffer stride is always TS_MAP_W)
 *   - 0 tick-0 spawn-to-spawn LOS
 *   - 100% reachability between spawns and both sites with doors CLOSED and OPEN
 *     at full swept operator radius r = 0.65m
 *   - ZERO 1-tile walkable gaps, ZERO diagonal corner pinches, ZERO 2-tile non-door
 *     corridors (all non-door clearances >= 3 tiles wide)
 *   - Every DOOR is 2-tile wide (1-hop leaf sync) & framed by WALL on both ends
 *   - Every vaultable LOW_COVER is 1-tile thick with walkable floor on both sides
 *   - Spawn pads >= 90 walkable tiles per team (fits up to 12v12 cleanly)
 *   - BFS shortest path <= 240 steps (fits uint8_t site_bfs)
 *
 * All Blue/Red mentions in this file are ENGINE-keyed and inverted vs display:
 * engine Blue = team 0 = displayed Red (Terrorists / Attack), engine Red =
 * team 1 = displayed Blue (Counter-Terrorists / Defend); see TEAM NAMING in
 * tactiswarm_core.c.
 * ============================================================================ */

/* Included by sim/core_rng_mutators.inc after sim/tactiswarm_core.h. */
#include <math.h>
#include <string.h>

#ifndef TS_HD
#define TS_HD
#endif
#ifndef TS_NOINLINE
#define TS_NOINLINE
#endif

typedef struct {
    int blue_x0, blue_y0, blue_x1, blue_y1;
    float blue_aim;
    int red_x0, red_y0, red_x1, red_y1;
    float red_aim;
    uint8_t use_legacy_map0;
} TSMapSpawns;

/* ----------------------------------------------------------------------------
 * Shared Map-Building Primitives (buffer stride = TS_MAP_W, clamped to dim)
 * ---------------------------------------------------------------------------- */

TS_HD static void ts_fill_rect_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1, uint8_t val) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= dim) x1 = dim - 1;
    if (y1 >= dim) y1 = dim - 1;
    for (int y = y0; y <= y1; ++y) {
        uint8_t *row = &tiles[y * TS_MAP_W];
        for (int x = x0; x <= x1; ++x) {
            row[x] = val;
        }
    }
}

TS_HD static void ts_fill_rect(uint8_t *tiles, int x0, int y0, int x1, int y1, uint8_t val) {
    ts_fill_rect_dim(tiles, TS_MAP_W, x0, y0, x1, y1, val);
}

TS_HD static inline void ts_place_low_if_empty_dim(uint8_t *tiles, int dim, int x, int y) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x <= 1 || x >= dim - 2 || y <= 1 || y >= dim - 2) return;
    if (tiles[y * TS_MAP_W + x] == TS_TILE_EMPTY) {
        tiles[y * TS_MAP_W + x] = TS_TILE_LOW_COVER;
    }
}

TS_HD static inline void ts_place_low_if_empty(uint8_t *tiles, int x, int y) {
    ts_place_low_if_empty_dim(tiles, 64, x, y);
}

TS_HD static void ts_low_hline_dim(uint8_t *tiles, int dim, int x0, int x1, int y) {
    for (int x = x0; x <= x1; ++x) {
        ts_place_low_if_empty_dim(tiles, dim, x, y);
    }
}

TS_HD static void ts_low_hline(uint8_t *tiles, int x0, int x1, int y) {
    ts_low_hline_dim(tiles, 64, x0, x1, y);
}

TS_HD static void ts_low_vline_dim(uint8_t *tiles, int dim, int x, int y0, int y1) {
    for (int y = y0; y <= y1; ++y) {
        ts_place_low_if_empty_dim(tiles, dim, x, y);
    }
}

TS_HD static void ts_low_vline(uint8_t *tiles, int x, int y0, int y1) {
    ts_low_vline_dim(tiles, 64, x, y0, y1);
}

TS_HD static void ts_thin_if_empty_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x0 < 2) x0 = 2;
    if (y0 < 2) y0 = 2;
    if (x1 > dim - 3) x1 = dim - 3;
    if (y1 > dim - 3) y1 = dim - 3;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            if (tiles[y * TS_MAP_W + x] == TS_TILE_EMPTY) {
                tiles[y * TS_MAP_W + x] = TS_TILE_THIN_COVER;
            }
        }
    }
}

TS_HD static void ts_thin_if_empty(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_thin_if_empty_dim(tiles, 64, x0, y0, x1, y1);
}

TS_HD static void ts_hollow_room_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1) {
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, TS_TILE_WALL);
    if (x1 - x0 >= 2 && y1 - y0 >= 2) {
        ts_fill_rect_dim(tiles, dim, x0 + 1, y0 + 1, x1 - 1, y1 - 1, TS_TILE_EMPTY);
    }
}

TS_HD static void ts_hollow_room(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_hollow_room_dim(tiles, 64, x0, y0, x1, y1);
}

/* Carved solid-mass helpers: start from all TS_TILE_WALL, then carve rooms/corridors.
 * Always clamp inside [1..dim-2] so the outer perimeter wall stays sealed. */
TS_HD static void ts_fill_solid_dim(uint8_t *tiles, int dim) {
    (void)dim; /* Entire backing buffer is sealed with TS_TILE_WALL. */
    memset(tiles, TS_TILE_WALL, TS_MAP_CELLS);
}

TS_HD static void ts_carve_rect_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x0 < 1) x0 = 1;
    if (y0 < 1) y0 = 1;
    if (x1 > dim - 2) x1 = dim - 2;
    if (y1 > dim - 2) y1 = dim - 2;
    if (x0 > x1 || y0 > y1) return;
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, TS_TILE_EMPTY);
}

TS_HD static void ts_carve_rect(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_carve_rect_dim(tiles, 64, x0, y0, x1, y1);
}

/* Fill a rectangular wall block [x0..x1, y0..y1] clamped to [0..dim-1] */
TS_HD static void ts_wall_rect_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1) {
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, TS_TILE_WALL);
}

TS_HD static void ts_wall_rect(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_fill_rect_dim(tiles, 64, x0, y0, x1, y1, TS_TILE_WALL);
}

/* Place a thin cover box strictly inside an already-carved EMPTY region */
TS_HD static void ts_place_crate_dim(uint8_t *tiles, int dim, int x0, int y0, int x1, int y1) {
    ts_thin_if_empty_dim(tiles, dim, x0, y0, x1, y1);
}

TS_HD static void ts_place_crate(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_thin_if_empty_dim(tiles, 64, x0, y0, x1, y1);
}

/* 2-tile horizontal doorway at (x, y) & (x+1, y) framed by WALL on W/E, cleared N/S */
TS_HD static void ts_place_h_door_dim(uint8_t *tiles, int dim, int x, int y) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x < 2 || x + 2 >= dim - 1 || y < 2 || y >= dim - 2) return;
    tiles[y * TS_MAP_W + (x - 1)] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + x]       = TS_TILE_DOOR;
    tiles[y * TS_MAP_W + (x + 1)] = TS_TILE_DOOR;
    tiles[y * TS_MAP_W + (x + 2)] = TS_TILE_WALL;
    tiles[(y - 1) * TS_MAP_W + x]       = TS_TILE_EMPTY;
    tiles[(y - 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + x]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
}

TS_HD static void ts_place_h_door(uint8_t *tiles, int x, int y) {
    ts_place_h_door_dim(tiles, 64, x, y);
}

/* 2-tile vertical doorway at (x, y) & (x, y+1) framed by WALL on N/S, cleared W/E */
TS_HD static void ts_place_v_door_dim(uint8_t *tiles, int dim, int x, int y) {
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    if (x < 2 || x >= dim - 2 || y < 2 || y + 2 >= dim - 1) return;
    tiles[(y - 1) * TS_MAP_W + x] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + x]       = TS_TILE_DOOR;
    tiles[(y + 1) * TS_MAP_W + x] = TS_TILE_DOOR;
    tiles[(y + 2) * TS_MAP_W + x] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + (x - 1)]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x - 1)] = TS_TILE_EMPTY;
    tiles[y * TS_MAP_W + (x + 1)]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
}

TS_HD static void ts_place_v_door(uint8_t *tiles, int x, int y) {
    ts_place_v_door_dim(tiles, 64, x, y);
}

TS_HD static void ts_init_map_rng(uint64_t mrng[2], uint32_t map_seed, uint8_t map_id) {
    uint64_t key = ((uint64_t)map_seed << 32) ^ ((uint64_t)(map_id + 1u) * 0x9E3779B97F4A7C15ULL) ^ 0x51A7F00D91827364ULL;
    rng_seed(mrng, key);
}

TS_HD static inline int ts_allow_jitter(const TSMutatorSpec *spec) {
    return (spec->map_seed != 0u) && ((spec->map_flags & TS_MAPF_CANONICAL) == 0u);
}

/* Finalize any map of logical square dimension `dim` (<= TS_MAP_W, TS_MAP_H):
 * clear site cores, paint spawn/site pads, seal [0..dim-1] border, fill padding
 * (x >= dim || y >= dim) with TS_TILE_WALL, and initialize per-cell door HP.
 * TS_NOINLINE keeps CUDA cicc from specializing constant `dim` into 112x112
 * maps and unrolling ~1,800 padding st.global.u8 stores per map (which blew
 * ptxas compile time to ~85 min across the 3 callers of generate_map). */
TS_HD TS_NOINLINE static void ts_finalize_map_dim(TSEnv *env, const TSMapSpawns *sp, int dim) {
    if (dim < 8) dim = 8;
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;

    uint8_t *tiles = env->tiles;

    /* 1. Guarantee spawn pads are clean and painted inside [1..dim-2] */
    ts_fill_rect_dim(tiles, dim, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1, TS_TILE_SPAWN_BLUE);
    ts_fill_rect_dim(tiles, dim, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1, TS_TILE_SPAWN_RED);

    /* 2. Guarantee site cores (radius 2.6m) are walkable & paint SITE_A / SITE_B floor discs */
    for (int y = 1; y < dim - 1; ++y) {
        for (int x = 1; x < dim - 1; ++x) {
            float cx = (float)x + 0.5f;
            float cy = (float)y + 0.5f;
            float da2 = (cx - env->site_a_x) * (cx - env->site_a_x) +
                        (cy - env->site_a_y) * (cy - env->site_a_y);
            float db2 = (cx - env->site_b_x) * (cx - env->site_b_x) +
                        (cy - env->site_b_y) * (cy - env->site_b_y);
            if (da2 <= 6.76f) {
                tiles[y * TS_MAP_W + x] = TS_TILE_SITE_A;
                continue;
            }
            if (db2 <= 6.76f) {
                tiles[y * TS_MAP_W + x] = TS_TILE_SITE_B;
                continue;
            }
            if (tiles[y * TS_MAP_W + x] == TS_TILE_EMPTY) {
                if (da2 <= env->site_a_r * env->site_a_r) {
                    tiles[y * TS_MAP_W + x] = TS_TILE_SITE_A;
                } else if (db2 <= env->site_b_r * env->site_b_r) {
                    tiles[y * TS_MAP_W + x] = TS_TILE_SITE_B;
                }
            }
        }
    }

    /* 3. Seal solid outer border of [0..dim-1, 0..dim-1] */
    for (int i = 0; i < dim; ++i) {
        tiles[0 * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[(dim - 1) * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + 0] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + (dim - 1)] = TS_TILE_WALL;
    }

    /* 4. Fill unused padding zone outside [0..dim-1, 0..dim-1] with TS_TILE_WALL */
    for (int y = 0; y < TS_MAP_H; ++y) {
        uint8_t *row = &tiles[y * TS_MAP_W];
        if (y >= dim) {
            memset(row, TS_TILE_WALL, TS_MAP_W);
        } else if (dim < TS_MAP_W) {
            memset(row + dim, TS_TILE_WALL, (size_t)(TS_MAP_W - dim));
        }
    }

    /* 5. Initialize per-cell door HP */
    for (int i = 0; i < TS_MAP_CELLS; ++i) {
        env->door_hp[i] = (tiles[i] == TS_TILE_DOOR) ? TS_DOOR_INIT_HP : 0u;
    }
}

/* Finalize Maps 0..9 (64x64 logical arena) */
TS_HD static void ts_finalize_map(TSEnv *env, const TSMapSpawns *sp) {
    ts_finalize_map_dim(env, sp, 64);
}

/* ============================================================================
 * MAP 0 — OUTPOST (Classic 3-Lane Compound, SW -> NE, Pinch-Free)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_0_outpost(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    rng_seed(mrng, ((uint64_t)env->spec.map_seed << 32) ^ 0xA5A5F00D12345678ULL);

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    int sax = 45 + rng_range(mrng, -2, 2);
    int say = 14 + rng_range(mrng, -2, 2);
    int sbx = 45 + rng_range(mrng, -2, 2);
    int sby = 50 + rng_range(mrng, -2, 2);

    env->site_a_x = (float)sax + 0.5f;
    env->site_a_y = (float)say + 0.5f;
    env->site_a_r = 5.0f;

    env->site_b_x = (float)sbx + 0.5f;
    env->site_b_y = (float)sby + 0.5f;
    env->site_b_r = 5.0f;

    /* Upper & Lower Breachable Compound Wings (clean >= 3-tile aisles everywhere) */
    int uw_x0 = 16 + rng_range(mrng, 0, 2);
    int uw_x1 = 26;
    int uw_y0 = 15 + rng_range(mrng, 0, 1);
    int uw_y1 = 25;
    ts_hollow_room(tiles, uw_x0, uw_y0, uw_x1, uw_y1);
    ts_place_h_door(tiles, uw_x0 + 3, uw_y0);
    ts_place_h_door(tiles, uw_x0 + 3, uw_y1);

    int lw_x0 = 16 + rng_range(mrng, 0, 2);
    int lw_x1 = 26;
    int lw_y0 = 38;
    int lw_y1 = 48 + rng_range(mrng, -1, 0);
    ts_hollow_room(tiles, lw_x0, lw_y0, lw_x1, lw_y1);
    ts_place_h_door(tiles, lw_x0 + 3, lw_y0);
    ts_place_h_door(tiles, lw_x0 + 3, lw_y1);

    /* Central Mid-East Pillars & South-East Breachable Guardhouse (blocks SW->NE SpLOS) */
    ts_fill_rect(tiles, 35, 19, 37, 25, TS_TILE_WALL);
    ts_fill_rect(tiles, 35, 38, 37, 44, TS_TILE_WALL);

    /* Mid-North double breach door (x=31..32, y=15) framed cleanly with >= 3-tile flanks */
    ts_place_h_door(tiles, 31, 15);

    /* East Wing Blocks & Breachable Guardhouse */
    ts_fill_rect(tiles, 44, 24, 50, 27, TS_TILE_WALL);
    ts_hollow_room(tiles, 43, 35, 50, 42);
    ts_place_h_door(tiles, 46, 35);
    ts_place_h_door(tiles, 46, 42);

    /* A-Long & B-Tunnel outer lane cover (kept >= 3 tiles from walls/border) */
    int al_cx = 21 + rng_range(mrng, -2, 3);
    ts_fill_rect(tiles, al_cx, 4, al_cx + 1, 5, TS_TILE_THIN_COVER);
    int bt_cx = 21 + rng_range(mrng, -2, 3);
    ts_fill_rect(tiles, bt_cx, 58, bt_cx + 1, 59, TS_TILE_THIN_COVER);

    /* Mid-court & Site tactical THIN_COVER crates (>= 3 tiles clear on all sides;
     * keeps y=27..30 and x=31..34 north of y=30 open for clear Mid sightlines). */
    ts_thin_if_empty(tiles, 30, 31, 31, 33);
    ts_thin_if_empty(tiles, 40, 31, 41, 33);
    ts_thin_if_empty(tiles, 54, 46, 55, 47);

    /* Clean straight vaultable LOW_COVER rails (zero diagonal stair-steps & >= 3 tiles clear!) */
    ts_low_vline(tiles, sax - 4, say - 1, say + 1);
    ts_low_hline(tiles, sax + 1, sax + 3, say - 4);
    ts_low_vline(tiles, sbx - 4, sby - 1, sby + 1);
    ts_low_hline(tiles, sbx + 1, sbx + 3, sby + 4);
    ts_low_vline(tiles, 14, 33, 34);
    ts_low_hline(tiles, 22, 25, 34);
    ts_low_hline(tiles, 45, 48, 31);
    ts_low_hline(tiles, 31, 34, 10);
    ts_low_hline(tiles, 31, 34, 53);

    /* Guarantee site cores walkable */
    for (int y = 1; y < 63; ++y) {
        for (int x = 1; x < 63; ++x) {
            float cx = (float)x + 0.5f;
            float cy = (float)y + 0.5f;
            float da2 = (cx - env->site_a_x) * (cx - env->site_a_x) +
                        (cy - env->site_a_y) * (cy - env->site_a_y);
            float db2 = (cx - env->site_b_x) * (cx - env->site_b_x) +
                        (cy - env->site_b_y) * (cy - env->site_b_y);
            if (da2 <= 9.0f || db2 <= 9.0f) {
                tiles[y * TS_MAP_W + x] = TS_TILE_EMPTY;
            }
        }
    }

    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->blue_x0 = 4; sp->blue_y0 = 21; sp->blue_x1 = 10; sp->blue_y1 = 43; sp->blue_aim = 0.0f;
        sp->red_x0 = 53; sp->red_y0 = 21;  sp->red_x1 = 59;  sp->red_y1 = 43;  sp->red_aim = TS_PI;
        sp->use_legacy_map0 = 0u;
    } else {
        sp->blue_x0 = 4; sp->blue_y0 = 34; sp->blue_x1 = 10; sp->blue_y1 = 56; sp->blue_aim = 0.0f;
        sp->red_x0 = 53; sp->red_y0 = 8;   sp->red_x1 = 59;  sp->red_y1 = 30;  sp->red_aim = TS_PI;
        sp->use_legacy_map0 = 1u;
    }

    /* Small 64x64-sized fallback BFS (safe for CUDA per-thread stack!) */
    {
        uint8_t vis[64 * 64];
        uint16_t bfs_q[64 * 64];
        memset(vis, 0, sizeof(vis));
        int start_idx = 45 * 64 + 7;
        int qh = 0, qt = 0;
        vis[start_idx] = 1u;
        bfs_q[qt++] = (uint16_t)start_idx;
        while (qh < qt) {
            int cur = (int)bfs_q[qh++];
            int cx = cur % 64;
            int cy = cur / 64;
            const int nxs[4] = { cx + 1, cx - 1, cx, cx };
            const int nys[4] = { cy, cy, cy + 1, cy - 1 };
            for (int k = 0; k < 4; ++k) {
                int nx = nxs[k], ny = nys[k];
                if (nx <= 0 || nx >= 63 || ny <= 0 || ny >= 63) continue;
                int vidx = ny * 64 + nx;
                if (vis[vidx] || tile_blocks_bfs_doors_open(tiles[ny * TS_MAP_W + nx])) continue;
                vis[vidx] = 1u;
                bfs_q[qt++] = (uint16_t)vidx;
            }
        }
        if (!vis[say * 64 + sax]) {
            ts_fill_rect_dim(tiles, 64, 7, 7, sax, 9, TS_TILE_EMPTY);
            ts_fill_rect_dim(tiles, 64, sax - 1, 7, sax + 1, say, TS_TILE_EMPTY);
        }
        if (!vis[sby * 64 + sbx]) {
            ts_fill_rect_dim(tiles, 64, 7, 54, sbx, 56, TS_TILE_EMPTY);
            ts_fill_rect_dim(tiles, 64, sbx - 1, sby, sbx + 1, 56, TS_TILE_EMPTY);
        }
        if (!vis[19 * 64 + 56]) {
            ts_fill_rect_dim(tiles, 64, 7, 28, 57, 30, TS_TILE_EMPTY);
            ts_fill_rect_dim(tiles, 64, 55, 19, 57, 30, TS_TILE_EMPTY);
        }
    }

    /* Paint spawns/sites, seal border + padding, and init door_hp via the shared
     * TS_NOINLINE finalizer after the fallback BFS (avoids unrolled byte stores). */
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 1 — SANDGATE (64x64 Asymmetric Dust2-Style 3-Lane, S -> N)
 * Deliberately asymmetric:
 *   Site A (SE-mid): pushed SOUTH off Long A & Catwalk -> fierce fast clash!
 *   Site B (NW-deep): tucked behind B-Tunnels & Mid Door -> classic CT anchor!
 * Site A: 3+ CT-retake entrances (Long A S, Catwalk W, CT Ramp N)
 * Site B: 3+ CT-retake entrances (Upper Tunnel S, Mid-to-B Door E, CT Back NE)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_1_sandgate(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 1u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric bomb sites: A pushed farther from CT (y=28), B tucked deeper NW (y=15) */
    env->site_a_x = 50.5f; env->site_a_y = 28.5f; env->site_a_r = 5.0f;
    env->site_b_x = 13.5f; env->site_b_y = 15.5f; env->site_b_r = 5.0f;

    /* T-Spawn shifted slightly W-of-center (authentic Dust2 T-Spawn asymmetry) */
    ts_carve_rect(tiles, 12, 53, 38, 60);

    /* CT-Spawn tucked slightly N-center-left behind solid Mid baffle */
    ts_carve_rect(tiles, 21, 3, 44, 8);
    /* CT-to-B Back Ramp (NW) */
    ts_carve_rect(tiles, 13, 5, 21, 9);
    /* CT-to-A Long Upper Ramp (curves east & south down to Site A!) */
    ts_carve_rect(tiles, 44, 5, 55, 11);
    ts_carve_rect(tiles, 46, 12, 54, 21);

    /* CT-to-Mid asymmetric gallery (zero S<->N SpLOS at all angles) */
    ts_carve_rect(tiles, 22, 9, 25, 14);
    ts_carve_rect(tiles, 35, 9, 39, 14);
    ts_carve_rect(tiles, 22, 12, 39, 14);
    ts_carve_rect(tiles, 28, 14, 33, 18);     /* Off-center drop into CT Mid */

    /* Site B (NW deep vault: 3 solid-separated entrances: S, E, NE) */
    ts_carve_rect(tiles, 5, 9, 21, 22);
    /* Site A (SE-mid plaza: 3+ solid-separated entrances: S, W, N) */
    ts_carve_rect(tiles, 43, 22, 58, 35);

    /* WEST LANE: T-Spawn -> Outer B -> Upper B Tunnels -> Site B (S) */
    ts_carve_rect(tiles, 5, 38, 11, 58);      /* Steep West B climb */
    ts_carve_rect(tiles, 11, 53, 14, 58);     /* Join T-Spawn smoothly */
    ts_carve_rect(tiles, 5, 30, 18, 38);      /* Upper B hall */
    ts_carve_rect(tiles, 9, 23, 14, 29);      /* Upper B mouth (S -> B) */

    /* LOWER B TUNNEL CONNECTOR (Upper B <-> Mid, angled lower!) */
    ts_carve_rect(tiles, 19, 33, 27, 37);
    ts_wall_rect(tiles, 22, 33, 22, 37);
    ts_place_v_door(tiles, 22, 34);

    /* CENTER LANE: Offset Suicide -> Lower Mid -> Mid Doors -> CT Mid */
    ts_carve_rect(tiles, 22, 46, 35, 52);     /* Asymmetric T-Mid exit */
    ts_wall_rect(tiles, 26, 46, 29, 48);      /* Staggered baffle (kills SpLOS) */
    ts_carve_rect(tiles, 23, 29, 36, 45);     /* Lower Mid plaza (3-tile overlap x=23..25 at y=45..46) */
    /* Smokeable 5-tile Mid Doors shifted slightly W (x=27..31) */
    ts_carve_rect(tiles, 27, 25, 31, 28);
    ts_carve_rect(tiles, 25, 18, 37, 24);     /* CT Mid crossroads */

    /* MID-TO-B CORRIDOR (E -> B w/ B-Door, 3w clear on east side) */
    ts_carve_rect(tiles, 22, 16, 26, 20);
    ts_wall_rect(tiles, 23, 16, 23, 20);
    ts_place_v_door(tiles, 23, 17);

    /* CATWALK / SHORT A (Mid drops south-east into Site A W!) */
    ts_carve_rect(tiles, 37, 23, 42, 30);     /* Short A ramp curving into A (W) */
    ts_carve_rect(tiles, 37, 19, 42, 23);     /* CT Mid -> Short link */

    /* EAST LANE: T-Spawn -> Long Doors House -> Long A -> Site A (S) */
    ts_carve_rect(tiles, 38, 53, 57, 58);     /* Long dogleg from T-Spawn */
    ts_carve_rect(tiles, 47, 45, 58, 53);     /* Long Doors House */
    ts_wall_rect(tiles, 47, 48, 58, 48);
    ts_place_h_door(tiles, 50, 48);           /* Long Double Door */
    ts_carve_rect(tiles, 54, 48, 57, 48);     /* Wide open arch bypass */
    ts_carve_rect(tiles, 48, 36, 58, 44);     /* Compact Long A Pit -> Site A (S) */

    /* Flank Connector: Long Doors House <-> Lower Mid (gives T dynamic split!) */
    ts_carve_rect(tiles, 37, 42, 46, 46);
    ts_wall_rect(tiles, 42, 42, 42, 46);
    ts_place_v_door(tiles, 42, 43);

    /* Asymmetric Tactical Cover (flush or >= 3 tiles clear!) */
    int xbox_dx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_place_crate(tiles, 30 + xbox_dx, 35, 32 + xbox_dx, 37); /* Mid X-Box */
    ts_low_hline(tiles, 48, 51, 39);                            /* Long A Pit rail (flush W) */
    ts_place_crate(tiles, 53, 26, 54, 27);                      /* A-Site default */
    ts_low_hline(tiles, 43, 46, 29);                            /* A-Short rail (flush W, zero diag) */
    ts_low_vline(tiles, 51, 14, 17);                            /* CT-A Ramp cover (3w clear E) */
    ts_low_hline(tiles, 5, 8, 17);                              /* B-Car rail (flush W) */
    ts_low_hline(tiles, 16, 19, 12);                            /* B-Platform rail */
    ts_place_crate(tiles, 10, 12, 11, 13);                      /* B-Site crate */
    ts_place_crate(tiles, 14, 33, 15, 34);                      /* Upper B box */

    /* Guarantee clean T-spawn pad (15..34, 54..59) */
    ts_fill_rect_dim(tiles, 64, 15, 54, 34, 59, TS_TILE_EMPTY);

    sp->blue_x0 = 15; sp->blue_y0 = 54; sp->blue_x1 = 34; sp->blue_y1 = 59; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 22; sp->red_y0 = 3; sp->red_x1 = 41; sp->red_y1 = 8; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->red_x0 = 24; sp->red_y0 = 3; sp->red_x1 = 43; sp->red_y1 = 8; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 2 — BAZAAR (64x64 Asymmetric Diagonal Mirage-Style Market, E -> W)
 * Deliberately asymmetric:
 *   Site A (SE-mid): pushed EAST toward T/Mid -> fast contested A-execute!
 *   Site B (NW-deep): tucked behind Market & Apts -> deep CT anchor site!
 * Features crooked Sniper Window, curved Palace, and angled Underpass!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_2_bazaar(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 2u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Strong diagonal asymmetry: B deep NW (16,13), A pushed EAST toward Mid/T (30,48)! */
    env->site_b_x = 16.5f; env->site_b_y = 13.5f; env->site_b_r = 5.0f;
    env->site_a_x = 30.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;

    /* T-Spawn tucked slightly north-east (E -> W) */
    ts_carve_rect(tiles, 52, 16, 59, 39);
    /* CT-Spawn tucked slightly south-west (longer route to B & A!) */
    ts_carve_rect(tiles, 3, 25, 10, 46);

    /* Site B (NW Market Vault) & Site A (S-Mid Courtyard) */
    ts_carve_rect(tiles, 8, 6, 24, 20);
    ts_carve_rect(tiles, 23, 42, 38, 57);

    /* CT-to-B Market Alley (NW long stair climb — B isn't instant!) */
    ts_carve_rect(tiles, 4, 10, 9, 25);
    /* CT-to-A Jungle Corridor (long east-west stretch -> A farther from CT!) */
    ts_carve_rect(tiles, 11, 41, 22, 47);
    /* CT Back Gallery linking CT -> Window -> B-Market */
    ts_carve_rect(tiles, 11, 21, 15, 34);

    /* Sniper Watchtower Room (offset slightly N; 4m vaultable east window into Mid) */
    ts_carve_rect(tiles, 11, 24, 25, 32);
    ts_wall_rect(tiles, 25, 24, 25, 32);
    ts_carve_rect(tiles, 25, 26, 25, 29);
    ts_low_vline(tiles, 25, 26, 29);            /* 4m vaultable Watchtower Window */
    ts_wall_rect(tiles, 18, 24, 18, 32);
    ts_place_v_door(tiles, 18, 30);             /* Shifted 3m S to block post-breach SpLOS (#830) */

    /* Crooked Mid Market Courtyard (shifted east-south for asymmetric lanes!) */
    ts_carve_rect(tiles, 26, 22, 46, 37);
    /* Solid T-Mid archway divider (split N/S, zero E<->W SpLOS!) */
    ts_carve_rect(tiles, 46, 20, 52, 25);
    ts_carve_rect(tiles, 46, 32, 52, 37);
    /* Off-center Market Pillar (expanded NW 1m to block post-breach Watchtower SpLOS, #830) */
    ts_wall_rect(tiles, 35, 25, 39, 30);

    /* North Lane: Long winding B-Apartments -> Site B (East) */
    ts_carve_rect(tiles, 41, 6, 56, 15);      /* T-Apts high corner */
    ts_carve_rect(tiles, 25, 6, 41, 12);      /* B-Apartments hall */
    ts_wall_rect(tiles, 33, 6, 33, 12);
    ts_place_v_door(tiles, 33, 7);
    ts_carve_rect(tiles, 33, 10, 33, 12);

    /* Short / Catwalk (Mid -> SE corner of Site B) */
    ts_carve_rect(tiles, 25, 16, 31, 22);

    /* South Lane: T-Spawn -> Diagonal Palace & Ramp -> Site A (E & SE) */
    ts_carve_rect(tiles, 49, 40, 57, 56);     /* T-to-Palace turn */
    ts_carve_rect(tiles, 39, 50, 50, 56);     /* A-Ramp street */
    ts_carve_rect(tiles, 39, 41, 48, 46);     /* Compact Palace room */
    ts_wall_rect(tiles, 43, 41, 43, 46);
    ts_place_v_door(tiles, 43, 42);

    /* Connector (Mid -> N edge of Site A, wide & contested!) */
    ts_carve_rect(tiles, 28, 37, 34, 41);

    /* Side Underpass Tunnel (CT-Jungle <-> Mid south) */
    ts_carve_rect(tiles, 16, 36, 25, 40);
    ts_wall_rect(tiles, 20, 36, 20, 40);
    ts_place_v_door(tiles, 20, 37);

    /* Market Stalls & Cover (strictly flush or >= 3 tiles clear!) */
    int stall_dy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_place_crate(tiles, 30, 32 + stall_dy, 31, 33 + stall_dy); /* Mid cart */
    ts_low_hline(tiles, 19, 22, 10);                             /* B-Van rail */
    ts_place_crate(tiles, 12, 11, 13, 12);                       /* B-Site crate */
    ts_low_vline(tiles, 35, 47, 50);                             /* A-Site edge rail */
    ts_place_crate(tiles, 26, 46, 27, 47);                       /* A-Triple crate */
    ts_place_crate(tiles, 32, 53, 33, 54);                       /* A-Default crate */
    ts_low_vline(tiles, 43, 27, 30);                             /* Mid East cover (3w clear) */

    /* Clear Market back-wall breach door between CT & B */
    ts_wall_rect(tiles, 8, 13, 8, 17);
    ts_place_v_door(tiles, 8, 14);

    sp->blue_x0 = 53; sp->blue_y0 = 18; sp->blue_x1 = 59; sp->blue_y1 = 37; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 3; sp->red_y0 = 26; sp->red_x1 = 9; sp->red_y1 = 45; sp->red_aim = 0.0f;
    } else {
        sp->red_x0 = 3; sp->red_y0 = 25; sp->red_x1 = 9; sp->red_y1 = 40; sp->red_aim = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 3 — OLD TOWN (64x64 Asymmetric Carved Inferno-Style Village, W -> E)
 *   T-Spawn (W-south) -> Banana (N curved alley w/ Car), Mid / Bell-Tower,
 *                        or South breachable Apartments wing
 *   Site B (NE-high): deeper CT Banana anchor (3+ entrances: Banana W, CT E, Garden S)
 *   Site A (SE-mid):  pushed WEST toward Mid -> faster A clash! (Apts S, Boiler N, CT E)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_3_old_town(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 3u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric: B tucked NE-high (42,14), A pushed slightly closer to CT E (39,48) */
    env->site_b_x = 42.5f; env->site_b_y = 14.5f; env->site_b_r = 5.0f;
    env->site_a_x = 39.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;

    /* T-Spawn (W-south) & CT-Spawn (E-north) */
    ts_carve_rect(tiles, 4, 24, 10, 48);
    ts_carve_rect(tiles, 53, 12, 60, 36);

    /* Site B (NE Fountain Plaza) & Site A (SE-mid Piazza) */
    ts_carve_rect(tiles, 35, 7, 49, 21);
    ts_carve_rect(tiles, 32, 41, 47, 56);

    /* NORTH LANE: Wide smooth curved Banana alley -> Site B (W, zero snag elbows!) */
    ts_carve_rect(tiles, 5, 11, 15, 24);       /* Wide T-Ramp to Banana */
    ts_carve_rect(tiles, 5, 6, 34, 15);        /* Wide curved Banana street */
    /* Flash-bank alcove wall on north edge of Banana */
    ts_wall_rect(tiles, 18, 6, 21, 8);

    /* CT Arch -> Site B (E) & CT Spine south -> Library -> Site A (E) */
    ts_carve_rect(tiles, 50, 12, 53, 19);      /* CT Arch into B (E) */
    ts_carve_rect(tiles, 50, 36, 58, 52);      /* Direct CT Library run */
    ts_carve_rect(tiles, 47, 44, 52, 52);      /* Library mouth into A (E) */

    /* Mid-to-B Garden / Coffins (S entry into B + CT Arch connector) */
    ts_carve_rect(tiles, 39, 22, 46, 32);      /* Wide Garden mouth (S -> B) */
    ts_carve_rect(tiles, 45, 24, 52, 30);      /* CT-Mid <-> Garden link */

    /* CENTRAL MID & BELL-TOWER (separates Banana & Second Mid, kills SpLOS!) */
    ts_carve_rect(tiles, 11, 28, 22, 38);      /* T-Mid ramp */
    ts_wall_rect(tiles, 14, 28, 17, 32);       /* Mid baffle kills W<->E SpLOS */
    ts_carve_rect(tiles, 22, 22, 38, 38);      /* Open Bell-Tower courtyard (zero NE corner snag!) */
    ts_wall_rect(tiles, 26, 25, 30, 34);       /* Fountain pillar (kills W<->E SpLOS) */
    /* Mid -> Boiler / Short A (S into Site A N, flush framed 2-tile breach door) */
    ts_carve_rect(tiles, 31, 33, 38, 41);
    ts_wall_rect(tiles, 31, 39, 38, 39);
    ts_wall_rect(tiles, 31, 40, 31, 41); /* Align flush with Site A west wall (x=31) */
    ts_place_h_door(tiles, 34, 39);

    /* SOUTH SECOND MID & 2-ROOM BREACH APARTMENTS -> Site A (S-W & S!) */
    ts_carve_rect(tiles, 6, 48, 21, 58);       /* Second Mid entry */
    ts_carve_rect(tiles, 18, 42, 28, 52);      /* Apartments west room */
    ts_carve_rect(tiles, 22, 52, 29, 59);      /* Lower Apt balcony -> A (SW!) */
    ts_carve_rect(tiles, 30, 52, 30, 56);      /* Balcony vestibule flush with Site A west wall (x=31) */
    ts_place_v_door(tiles, 31, 54);            /* Framed SW balcony breach door -> Site A (#993) */
    ts_wall_rect(tiles, 21, 42, 21, 52);
    ts_place_v_door(tiles, 21, 46);
    ts_carve_rect(tiles, 21, 42, 21, 44);      /* Open bypass north */

    /* Breachable Library Closet joining Mid <-> Site A (E-N) */
    ts_carve_rect(tiles, 42, 32, 49, 40);
    ts_wall_rect(tiles, 42, 35, 49, 35);
    ts_place_h_door(tiles, 45, 35);

    /* Iconic Cover: Banana Car, Coffins, B-Fountain, A-Pit & Balcony rails */
    int car_dx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline(tiles, 26 + car_dx, 29 + car_dx, 10); /* Banana Car (clear r=0.65m margin!) */
    ts_low_hline(tiles, 40, 44, 18);                   /* B-Fountain curb */
    ts_place_crate(tiles, 48, 7, 49, 8);               /* Coffins crate (flush NE) */
    ts_low_hline(tiles, 37, 41, 44);                   /* A-Piazza N rail */
    ts_low_vline(tiles, 44, 48, 51);                   /* A-Pit rail */
    ts_place_crate(tiles, 35, 52, 36, 53);             /* A-Site crate */
    ts_place_crate(tiles, 14, 52, 15, 53);             /* Second Mid crate */

    /* Clear spawn pads */
    ts_fill_rect_dim(tiles, 64, 4, 24, 10, 46, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 54, 12, 60, 34, TS_TILE_EMPTY);

    sp->blue_x0 = 4; sp->blue_y0 = 24; sp->blue_x1 = 10; sp->blue_y1 = 44; sp->blue_aim = 0.0f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 54; sp->red_y0 = 14; sp->red_x1 = 60; sp->red_y1 = 34; sp->red_aim = TS_PI;
    } else {
        sp->red_x0 = 54; sp->red_y0 = 12; sp->red_x1 = 60; sp->red_y1 = 28; sp->red_aim = TS_PI;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 4 — REACTOR (64x64 Asymmetric Nuke/R6 Bunker, NW -> SE)
 *   2-Door Central Reactor Hall slightly shifted NW
 *   Site A (NE Outside Bay) & Site B (SW Sub-Vault) BOTH pushed far from CT SE!
 *   Soft drywall breach bulkheads (THIN_COVER) + 4 distinct entrances per site!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_4_reactor(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 4u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Both sites pulled slightly closer to T/Mid so CT SE has meaningful distance */
    env->site_a_x = 46.5f; env->site_a_y = 17.5f; env->site_a_r = 5.0f;
    env->site_b_x = 19.5f; env->site_b_y = 46.5f; env->site_b_r = 5.0f;

    /* T-Spawn (NW) & CT-Spawn (SE) */
    ts_carve_rect(tiles, 5, 5, 16, 16);
    ts_carve_rect(tiles, 48, 48, 58, 58);

    /* Site A (NE Containment Bay) & Site B (SW Sub-Level Vault) */
    ts_carve_rect(tiles, 39, 9, 55, 25);
    ts_carve_rect(tiles, 10, 39, 27, 55);

    /* Central 2-Door Reactor Core (shifted slightly NW: x=22..38, y=22..38) */
    ts_carve_rect(tiles, 22, 22, 38, 38);
    ts_wall_rect(tiles, 29, 29, 31, 31);       /* Turbine pillar */
    /* North Lobby -> Reactor N (breach door!) */
    ts_carve_rect(tiles, 28, 13, 33, 22);
    ts_wall_rect(tiles, 28, 18, 33, 18);
    ts_place_h_door(tiles, 30, 18);
    /* West Lobby -> Reactor W (breach door!) */
    ts_carve_rect(tiles, 13, 28, 22, 33);
    ts_wall_rect(tiles, 18, 28, 18, 33);
    ts_place_v_door(tiles, 18, 30);
    /* Reactor E -> Site A (W-S!) & East Yard */
    ts_carve_rect(tiles, 39, 26, 46, 33);
    ts_carve_rect(tiles, 43, 26, 49, 26);      /* Clean mouth up into A (S!) */
    /* Reactor S -> Site B (N-E!) & South Yard */
    ts_carve_rect(tiles, 26, 39, 33, 46);
    ts_carve_rect(tiles, 28, 44, 33, 50);

    /* OUTER SILO & YARD CORRIDORS (door-free reachability + multi-axis flanks!) */
    /* North Outside Catwalk: T -> North Silo -> Site A (N/W!) */
    ts_carve_rect(tiles, 17, 6, 44, 13);
    ts_carve_rect(tiles, 17, 13, 25, 21);      /* Silo junction */
    /* East Perimeter Heaven: CT -> East Outside -> Site A (E!) */
    ts_carve_rect(tiles, 52, 26, 59, 47);
    /* Mid-East Connector (Reactor E -> CT-A) */
    ts_carve_rect(tiles, 39, 34, 52, 41);

    /* West Outside Ramp: T -> West Yard -> Site B (W/N!) */
    ts_carve_rect(tiles, 6, 17, 13, 44);
    /* South Tunnel: CT -> South Lane -> Site B (S/E!) */
    ts_carve_rect(tiles, 28, 52, 47, 59);
    /* Mid-South Connector (Reactor S -> CT-B) */
    ts_carve_rect(tiles, 34, 42, 42, 52);

    /* Open North Silo Apron & West Exterior Yard (reduces IoU vs Killhouse & feels like Nuke!) */
    ts_carve_rect(tiles, 17, 2, 57, 13);
    ts_carve_rect(tiles, 2, 17, 13, 57);
    ts_carve_rect(tiles, 54, 17, 61, 47);
    ts_carve_rect(tiles, 17, 54, 47, 61);
    ts_fill_rect_dim(tiles, 64, 34, 6, 36, 8, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 6, 34, 8, 36, TS_TILE_EMPTY);

    /* Asymmetric Reactor Consoles & R6 Soft-Wall Drywall (THIN_COVER) */
    int cs = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_vline(tiles, 25, 28, 32);           /* Console W */
    ts_low_vline(tiles, 35, 28, 32);           /* Console E */
    ts_place_crate(tiles, 44 + cs, 12, 46 + cs, 13); /* A-Site crate */
    ts_low_hline(tiles, 43, 48, 21);           /* A blast shield */
    ts_place_crate(tiles, 13, 44 - cs, 14, 46 - cs); /* B-Site crate */
    ts_low_vline(tiles, 23, 44, 49);           /* B blast shield */
    ts_place_crate(tiles, 34, 2, 36, 4);       /* North Silo crate (flush N border) */
    ts_place_crate(tiles, 2, 34, 4, 36);       /* West Yard crate (flush W border) */

    /* Soft drywall bulkheads inside wide mid connectors (3w clear around!) */
    ts_place_crate(tiles, 44, 36, 46, 37);
    ts_place_crate(tiles, 37, 46, 38, 48);

    /* Guarantee clean spawn pads */
    ts_fill_rect_dim(tiles, 64, 6, 6, 15, 15, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 48, 48, 57, 57, TS_TILE_EMPTY);

    sp->blue_x0 = 6; sp->blue_y0 = 6; sp->blue_x1 = 15; sp->blue_y1 = 15; sp->blue_aim = TS_PI * 0.25f;
    sp->red_x0 = 48; sp->red_y0 = 48; sp->red_x1 = 57; sp->red_y1 = 57; sp->red_aim = -TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 5 — DEPOT (64x64 Asymmetric Carved Cache-Style Yard, N -> S)
 *   T-Spawn (N-east) <-> CT-Spawn (S-west)
 *   Site A (E-mid):  pushed NORTH-east closer to T/Mid (fast A-Main / Squeaky!)
 *   Site B (W-south): deeper SW anchor (Checkers / Vent / B-Main / CT Tree!)
 *   Pinwheel Shipping Containers in Central Yard!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_5_depot(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 5u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;
    int flip = (jit && rng_range(mrng, 0, 1)) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric Cache: A pushed SW toward CT (47,39), B mid-west (16,35) */
    env->site_a_x = 47.5f; env->site_a_y = 39.5f; env->site_a_r = 5.0f;
    env->site_b_x = 16.5f; env->site_b_y = 35.5f; env->site_b_r = 5.0f;

    /* T-Spawn (N-east) & CT-Spawn (S-center-west) */
    ts_carve_rect(tiles, 24, 4, 47, 11);
    ts_carve_rect(tiles, 12, 52, 38, 59);

    /* Site A (East Forklift Yard) & Site B (SW Checkers Bay) */
    ts_carve_rect(tiles, 40, 32, 56, 47);
    ts_carve_rect(tiles, 9, 28, 24, 43);

    /* CENTRAL PINWHEEL CONTAINER YARD (solid White-Box core kills N<->S SpLOS!) */
    ts_carve_rect(tiles, 21, 18, 40, 39);
    ts_wall_rect(tiles, 28, 27, 35, 31);       /* Solid Cache White-Box */
    /* T-Mid Garage entrance (east baffle kills diagonal E->CT SpLOS!) */
    ts_carve_rect(tiles, 28, 12, 38, 18);
    ts_wall_rect(tiles, 33, 12, 38, 15);
    /* Open NW loading apron to push silhouette IoU well below 0.60 vs Bazaar */
    ts_carve_rect(tiles, 3, 2, 23, 7);
    /* CT-Mid Highway exit (S, clean >= 3w aisles, flush west edge at x=25) */
    ts_carve_rect(tiles, 25, 40, 39, 48);
    ts_wall_rect(tiles, 28, 44, 35, 47);
    ts_carve_rect(tiles, 25, 48, 39, 57);

    /* EAST LANE: A-Main & Squeaky Garage -> Site A (N & NW!) */
    ts_carve_rect(tiles, 48, 12, 59, 31);      /* Longer A-Main dogleg */
    ts_carve_rect(tiles, 40, 12, 48, 19);      /* Squeaky room (3w clear W/E) */
    ts_wall_rect(tiles, 43, 12, 43, 19);
    ts_place_v_door(tiles, 43, 14);
    /* Mid-to-A Highway connector (W -> A) */
    ts_carve_rect(tiles, 39, 34, 42, 39);
    /* CT Back-Truck Alley (S -> A, fast CT rotation!) */
    ts_carve_rect(tiles, 46, 48, 56, 54);
    ts_carve_rect(tiles, 34, 48, 46, 57);      /* Direct CT -> A Truck lane */

    /* WEST LANE: B-Main & Checkers / Vent -> Site B (N & E!) */
    ts_carve_rect(tiles, 6, 8, 24, 15);        /* T-to-B Main alley */
    ts_carve_rect(tiles, 5, 16, 12, 31);       /* B-Main lane (W -> B) */
    ts_carve_rect(tiles, 12, 20, 20, 27);      /* Checkers & Vent Room */
    ts_wall_rect(tiles, 16, 20, 16, 27);
    ts_place_v_door(tiles, 16, 22);            /* Vent breach door */
    ts_carve_rect(tiles, 16, 25, 16, 27);      /* Open bypass */
    /* CT Tree / Heaven mouth (S -> B!) */
    ts_carve_rect(tiles, 12, 44, 19, 52);
    /* Mid-to-B Sunroom connector (E -> B) */
    ts_carve_rect(tiles, 25, 36, 30, 42);      /* Joins Highway <-> B-East */

    /* Pinwheel Shipping Containers (THIN_COVER, >= 3w gaps across flip, blocks E diagonal SpLOS!) */
    ts_place_crate(tiles, 39, 26, 40, 31);     /* East shipping container (flush E, 3w clear W) */
    if (!flip) {
        ts_place_crate(tiles, 24, 21, 28, 22);
        ts_place_crate(tiles, 31, 35, 35, 36);
    } else {
        ts_place_crate(tiles, 26, 21, 30, 22); /* Blocks NW->CT diagonal SpLOS on flip=1 (#824) */
        ts_place_crate(tiles, 25, 35, 29, 36);
    }
    ts_low_hline(tiles, 46, 50, 35);           /* A-Site jersey rail */
    ts_place_crate(tiles, 50, 41, 51, 42);     /* A-Forklift crate */
    ts_low_hline(tiles, 13, 17, 32);           /* B-Site barrier */
    ts_place_crate(tiles, 9, 38, 10, 39);      /* B-Site crate (flush W) */

    /* Clear spawn pads */
    ts_fill_rect_dim(tiles, 64, 26, 5, 45, 10, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 16, 53, 35, 58, TS_TILE_EMPTY);

    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->blue_x0 = 26; sp->blue_y0 = 5; sp->blue_x1 = 45; sp->blue_y1 = 10; sp->blue_aim = TS_PI * 0.5f;
        sp->red_x0 = 16; sp->red_y0 = 53; sp->red_x1 = 35; sp->red_y1 = 58; sp->red_aim = -TS_PI * 0.5f;
    } else {
        sp->blue_x0 = 26; sp->blue_y0 = 5; sp->blue_x1 = 45; sp->blue_y1 = 10; sp->blue_aim = TS_PI * 0.5f;
        sp->red_x0 = 14; sp->red_y0 = 53; sp->red_x1 = 33; sp->red_y1 = 58; sp->red_aim = -TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 6 — CAROUSEL (64x64 Asymmetric Ancient Ring Sanctum, S -> N)
 *   Continuous carved outer ring road around solid temple ruin cliffs
 *   2-Door Central Sanctum cuts rotations sharply
 *   Site A (NW-high) vs Site B (E-mid pushed south!) — asymmetric distances!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_6_carousel(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 6u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric ring: A tucked NW (14,22), B pushed east-south (50,33)! */
    env->site_a_x = 14.5f; env->site_a_y = 22.5f; env->site_a_r = 5.0f;
    env->site_b_x = 50.5f; env->site_b_y = 33.5f; env->site_b_r = 5.0f;

    /* T-Spawn (S-west) & CT-Spawn (N-east) */
    ts_carve_rect(tiles, 16, 53, 39, 59);
    ts_carve_rect(tiles, 28, 4, 51, 10);

    /* Site A (NW Shrine) & Site B (E-mid Ruins) */
    ts_carve_rect(tiles, 7, 15, 22, 30);
    ts_carve_rect(tiles, 43, 26, 57, 41);

    /* CONTINUOUS OUTER RING ROAD (sweeping 7-9 tile ancient outer ring!) */
    ts_carve_rect(tiles, 3, 46, 16, 58);       /* SW ring corner */
    ts_carve_rect(tiles, 3, 31, 12, 46);       /* West ring -> A (S!) */
    ts_carve_rect(tiles, 3, 4, 27, 14);        /* NW ring arch -> A (N!) */
    ts_carve_rect(tiles, 14, 10, 20, 15);
    ts_carve_rect(tiles, 48, 8, 60, 26);       /* NE ring ramp -> B (N!) */
    ts_carve_rect(tiles, 40, 46, 60, 58);      /* SE ring corner */
    ts_carve_rect(tiles, 51, 42, 60, 49);      /* East ring -> B (S!) */

    /* CENTRAL 2-DOOR SANCTUM HUB (cuts A <-> B rotation in half!) */
    ts_carve_rect(tiles, 24, 22, 39, 39);
    ts_wall_rect(tiles, 30, 29, 33, 32);       /* Sanctum Altar */
    /* North Arch -> CT (offset screen kills S<->N SpLOS!) */
    ts_carve_rect(tiles, 30, 11, 37, 22);
    ts_wall_rect(tiles, 30, 16, 37, 16);
    ts_place_h_door(tiles, 32, 16);
    /* South Arch -> T-Spawn */
    ts_carve_rect(tiles, 25, 40, 32, 52);
    ts_wall_rect(tiles, 25, 46, 32, 46);
    ts_place_h_door(tiles, 27, 46);
    /* West Spoke -> Site A (E!) */
    ts_carve_rect(tiles, 20, 22, 24, 28);
    /* East Spoke -> Site B (W!) */
    ts_carve_rect(tiles, 39, 31, 43, 37);

    /* Diagonal ring bypasses so doors-closed stays super fluid */
    ts_carve_rect(tiles, 13, 38, 24, 43);      /* West Ring <-> S-Mid */
    ts_carve_rect(tiles, 33, 44, 42, 49);      /* S-Mid <-> SE Ring */
    ts_carve_rect(tiles, 40, 14, 48, 20);      /* CT <-> NE Ring */

    /* Stone ruin cover (flush or >= 3w clear across ALL seeds!) */
    int rj = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline(tiles, 11, 15, 26);           /* A-Shrine rail (fixed, 3w clear) */
    ts_place_crate(tiles, 10, 18 + rj, 11, 19 + rj); /* A ruin pillar */
    ts_low_hline(tiles, 47, 51, 30);           /* B-Ruins rail (fixed, 3w clear) */
    ts_place_crate(tiles, 52, 36 - rj, 53, 37 - rj); /* B ruin pillar */
    ts_low_hline(tiles, 30, 33, 25);           /* Sanctum north rail (3w clear) */
    ts_low_hline(tiles, 30, 33, 36);           /* Sanctum south rail (3w clear) */
    ts_place_crate(tiles, 3, 39, 4, 41);       /* West ring stone (flush W) */
    ts_place_crate(tiles, 54, 17, 55, 19);     /* East ring stone */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, 64, 18, 53, 37, 58, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 29, 5, 48, 10, TS_TILE_EMPTY);

    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->blue_x0 = 18; sp->blue_y0 = 53; sp->blue_x1 = 37; sp->blue_y1 = 58; sp->blue_aim = -TS_PI * 0.5f;
        sp->red_x0 = 29; sp->red_y0 = 5; sp->red_x1 = 48; sp->red_y1 = 10; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->blue_x0 = 18; sp->blue_y0 = 53; sp->blue_x1 = 37; sp->blue_y1 = 58; sp->blue_aim = -TS_PI * 0.5f;
        sp->red_x0 = 31; sp->red_y0 = 5; sp->red_x1 = 50; sp->red_y1 = 10; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 7 — SWITCHYARD (64x64 Asymmetric Train Freight Yard, E -> W)
 *   Thick depot walls separating Ivy (N), Freight Tracks (C), and South Rail (S)
 *   Parallel boxcar WALL blocks + vaultable flatcar LOW_COVER bridges
 *   Site A (N-mid, x=28): pushed east farther from CT W!
 *   Site B (SW, x=21):    tucked south-west off Pop-Dog & Signal Cabin!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_7_switchyard(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 7u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;
    int tshift = jit ? rng_range(mrng, -1, 1) : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric Train: A pushed east (29,14), B deeper south-west (21,49)! */
    env->site_a_x = 29.5f; env->site_a_y = 14.5f; env->site_a_r = 5.0f;
    env->site_b_x = 21.5f; env->site_b_y = 49.5f; env->site_b_r = 5.0f;

    /* T-Spawn (E-south) & CT-Spawn (W-north) */
    ts_carve_rect(tiles, 53, 24, 60, 48);
    ts_carve_rect(tiles, 3, 12, 10, 35);

    /* Site A (North Freight Depot) & Site B (SW Yard) */
    ts_carve_rect(tiles, 21, 6, 38, 22);
    ts_carve_rect(tiles, 13, 41, 30, 57);

    /* MAIN FREIGHT YARD (staggered parallel tracks w/ boxcars & flatcars!) */
    ts_carve_rect(tiles, 21, 23, 48, 40);
    /* Boxcar 1 (North track, solid wall + vault flatcar) */
    ts_wall_rect(tiles, 30 + tshift, 27, 37 + tshift, 29);
    ts_low_hline(tiles, 26 + tshift, 29 + tshift, 28);
    /* Boxcar 2 (South track, offset!) */
    ts_wall_rect(tiles, 33 - tshift, 35, 40 - tshift, 37);
    ts_low_hline(tiles, 41 - tshift, 44 - tshift, 36);

    /* NORTH LANE: Ivy Corridor -> Site A (E!) */
    ts_carve_rect(tiles, 39, 7, 58, 15);
    ts_carve_rect(tiles, 52, 15, 59, 24);
    /* Freight Shed door joining T-Spawn -> Main Yard */
    ts_carve_rect(tiles, 49, 26, 52, 34);
    ts_wall_rect(tiles, 50, 26, 50, 34);
    ts_place_v_door(tiles, 50, 29);

    /* SOUTH LANE: South Rail -> Site B (E!) */
    ts_carve_rect(tiles, 31, 47, 56, 56);
    ts_carve_rect(tiles, 52, 47, 59, 52);
    /* Pop-Dog Switch House (Main Yard -> Site B N!) */
    ts_carve_rect(tiles, 19, 36, 26, 41);

    /* WEST SIGNAL CABIN & CT ALLEYS (kills E<->W SpLOS completely!) */
    ts_carve_rect(tiles, 11, 12, 20, 18);      /* CT-to-A Alley (W -> A) */
    ts_carve_rect(tiles, 4, 36, 12, 53);       /* CT-to-B West Rail (W -> B) */
    ts_carve_rect(tiles, 11, 24, 17, 35);      /* Signal Cabin room */
    ts_wall_rect(tiles, 14, 24, 14, 35);
    ts_place_v_door(tiles, 14, 28);
    ts_carve_rect(tiles, 14, 32, 14, 35);      /* Open bypass */
    ts_carve_rect(tiles, 17, 26, 20, 33);      /* Cabin -> Main Yard */

    /* Open North-East & South-West Freight Aprons (boosts silhouette diversity vs Bazaar) */
    ts_carve_rect(tiles, 39, 2, 60, 15);
    ts_carve_rect(tiles, 3, 46, 20, 60);
    ts_carve_rect(tiles, 4, 2, 20, 11);

    /* Extra Site cover */
    ts_low_hline(tiles, 26, 31, 19);           /* A platform rail */
    ts_place_crate(tiles, 33, 10, 34, 11);     /* A depot box */
    ts_low_hline(tiles, 18, 23, 44);           /* B platform rail */
    ts_place_crate(tiles, 16, 51, 17, 52);     /* B yard box */
    ts_place_crate(tiles, 45, 7, 46, 9);       /* Ivy box (3w clear N/S/E/W) */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, 64, 54, 25, 60, 46, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 3, 13, 9, 34, TS_TILE_EMPTY);

    sp->blue_x0 = 54; sp->blue_y0 = 25; sp->blue_x1 = 60; sp->blue_y1 = 46; sp->blue_aim = TS_PI;
    sp->red_x0 = 3; sp->red_y0 = 13; sp->red_x1 = 9; sp->red_y1 = 34; sp->red_aim = 0.0f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 8 — CANAL (64x64 Asymmetric Overpass Trench + 3 Bridges, SW -> NE)
 *   Drained east-west Canal Trench w/ vaultable parapets & 3 bridges
 *   Site A (NW Plaza): pushed west-north off CT NE
 *   Site B (SE Sluice): pushed far south off CT NE (Monster Tunnel!)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_8_canal(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 8u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Asymmetric Overpass: A NW-park (17,15), B pushed far south-east (46,45)! */
    env->site_a_x = 17.5f; env->site_a_y = 15.5f; env->site_a_r = 5.0f;
    env->site_b_x = 46.5f; env->site_b_y = 45.5f; env->site_b_r = 5.0f;

    /* T-Spawn (SW) & CT-Spawn (NE) */
    ts_carve_rect(tiles, 6, 46, 17, 57);
    ts_carve_rect(tiles, 46, 6, 57, 17);

    /* Site A (NW Park Plaza) & Site B (SE B-Sluice Dock) */
    ts_carve_rect(tiles, 9, 8, 26, 23);
    ts_carve_rect(tiles, 38, 37, 55, 53);

    /* DRAINED CANAL TRENCH (runs W->E across y=28..35 with 3 carved bridges!) */
    ts_carve_rect(tiles, 6, 29, 58, 34);
    /* West Bridge -> Fountain / Site A (S!) */
    ts_carve_rect(tiles, 10, 24, 17, 28);
    ts_carve_rect(tiles, 10, 35, 17, 45);
    /* Central Lockhouse straddling Canal (breach door + open side!) */
    ts_carve_rect(tiles, 26, 22, 36, 41);
    ts_wall_rect(tiles, 26, 28, 36, 28);
    ts_place_h_door(tiles, 29, 28);
    ts_carve_rect(tiles, 33, 28, 36, 28);      /* Wide open bypass */
    /* East Bridge -> B-Sluice (N!) */
    ts_carve_rect(tiles, 46, 18, 53, 28);
    ts_carve_rect(tiles, 46, 35, 53, 36);

    /* North Bank / CT-to-A Long Park Street (E -> A!) */
    ts_carve_rect(tiles, 27, 9, 45, 16);
    /* South Monster Tunnel: T-Spawn -> Site B (W!) */
    ts_carve_rect(tiles, 18, 49, 37, 56);
    /* Diagonal Connector: Lockhouse S <-> Site B (W-N!) & Lockhouse N <-> Site A (E!) */
    ts_carve_rect(tiles, 35, 38, 38, 44);      /* Lockhouse -> B */
    ts_carve_rect(tiles, 25, 18, 28, 23);      /* Lockhouse -> A */

    /* Extra Outer East Sluice Back Stair (CT -> SE flank of B!) */
    ts_carve_rect(tiles, 54, 18, 59, 49);

    /* Open Upper Park Lawn & Lower Dock Yard to boost map diversity vs Killhouse */
    ts_carve_rect(tiles, 27, 17, 45, 23);
    ts_wall_rect(tiles, 37, 17, 42, 20);       /* Park Fountain baffle (kills SW<->NE SpLOS, flush N) */
    ts_carve_rect(tiles, 18, 37, 25, 48);
    ts_carve_rect(tiles, 38, 54, 58, 59);
    ts_carve_rect(tiles, 5, 5, 26, 7);

    /* Parapet low-cover rails along Canal edges & site cover */
    int cj = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline(tiles, 18, 22, 29);           /* Canal N rail W */
    ts_low_hline(tiles, 39, 43, 34);           /* Canal S rail E */
    ts_low_hline(tiles, 15, 19, 19);           /* A-Plaza rail */
    ts_place_crate(tiles, 13 + cj, 12, 14 + cj, 13); /* A truck crate */
    ts_low_hline(tiles, 44, 48, 41);           /* B-Sluice rail */
    ts_place_crate(tiles, 49, 47, 50, 48);     /* B dock crate */
    ts_place_crate(tiles, 31, 12, 33, 13);     /* Bank crate */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, 64, 7, 47, 16, 56, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 47, 7, 56, 16, TS_TILE_EMPTY);

    sp->blue_x0 = 7; sp->blue_y0 = 47; sp->blue_x1 = 16; sp->blue_y1 = 56; sp->blue_aim = -TS_PI * 0.25f;
    sp->red_x0 = 47; sp->red_y0 = 7; sp->red_x1 = 56; sp->red_y1 = 16; sp->red_aim = TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 9 — KILLHOUSE (64x64 / 52x52 Asymmetric CQB Shoothouse, SE -> NW)
 *   Compact 52x52 arena (solid 6-tile outer frame)
 *   Offset 2x2 Breachable Killhouse Core w/ framed doors & murder windows
 *   Site A (NE Shoothouse) & Site B (SW Pool Deck) — BOTH far from CT NW!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_9_killhouse(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 9u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, 64);

    /* Compact 52x52 playable inner arena (x=6..57, y=6..57) */
    env->site_a_x = 42.5f; env->site_a_y = 16.5f; env->site_a_r = 4.5f;
    env->site_b_x = 16.5f; env->site_b_y = 42.5f; env->site_b_r = 4.5f;

    /* T-Spawn (SE) & CT-Spawn (NW) — 10x10 pads = 100 tiles each */
    ts_carve_rect(tiles, 46, 46, 57, 57);
    ts_carve_rect(tiles, 6, 6, 17, 17);

    /* Site A (NE Shoothouse) & Site B (SW Pool Deck) */
    ts_carve_rect(tiles, 35, 9, 50, 23);
    ts_carve_rect(tiles, 9, 35, 23, 50);

    /* Outer Perimeter Runways (clean 5-tile CQB flanking lanes!) */
    ts_carve_rect(tiles, 18, 7, 34, 13);       /* North Runway: CT -> A (W!) */
    ts_carve_rect(tiles, 51, 18, 57, 45);      /* East Runway: T -> A (E!) */
    ts_carve_rect(tiles, 7, 18, 13, 34);       /* West Runway: CT -> B (N!) */
    ts_carve_rect(tiles, 19, 51, 45, 57);      /* South Runway: T -> B (S, no diag at 23,50) */

    /* Central Asymmetric 2x2 Breachable Killhouse Compound (x=21..41, y=21..41) */
    ts_carve_rect(tiles, 21, 21, 41, 41);
    ts_wall_rect(tiles, 31, 21, 31, 41);       /* Inner vertical partition */
    ts_wall_rect(tiles, 21, 31, 41, 31);       /* Inner horizontal partition */
    /* 4 Interior 2-tile breach doors + door-free corner archways so closed doors never trap */
    ts_place_v_door(tiles, 31, 25);
    ts_place_v_door(tiles, 31, 35);
    ts_place_h_door(tiles, 25, 31);
    ts_place_h_door(tiles, 35, 31);
    ts_carve_rect(tiles, 31, 21, 31, 23);      /* Open N arch inside compound */
    ts_carve_rect(tiles, 21, 31, 23, 31);      /* Open W arch inside compound */

    /* Open 3-tile mouths linking Killhouse <-> all 4 quadrants (doors-closed safe!) */
    ts_carve_rect(tiles, 24, 14, 28, 20);      /* N-W -> N Runway */
    ts_carve_rect(tiles, 36, 19, 40, 24);      /* N-E -> Site A (S-W!) */
    ts_carve_rect(tiles, 19, 36, 24, 40);      /* S-W -> Site B (N-E!) */
    ts_carve_rect(tiles, 42, 35, 50, 39);      /* S-E -> E Runway */
    ts_carve_rect(tiles, 35, 42, 39, 50);      /* S-E -> S Runway */
    ts_carve_rect(tiles, 14, 24, 20, 28);      /* N-W -> W Runway */
    /* Extra open diagonals connecting Killhouse S-W/N-E to outer lanes */
    ts_carve_rect(tiles, 42, 23, 47, 27);      /* East flank -> Site A (S!) */
    ts_carve_rect(tiles, 23, 42, 27, 47);      /* South flank -> Site B (E!) */

    /* Interior CQB Plywood Cover & Murder-Window rails */
    int cj = jit ? rng_range(mrng, 0, 1) : 0;
    ts_place_crate(tiles, 25, 25 + cj, 26, 26 + cj);
    ts_place_crate(tiles, 36, 25, 37, 26);
    ts_place_crate(tiles, 25, 36, 26, 37);
    ts_place_crate(tiles, 36, 36 - cj, 37, 37 - cj);
    ts_low_hline(tiles, 39, 43, 19);           /* A shoothouse rail */
    ts_low_vline(tiles, 19, 39, 43);           /* B pool deck rail */

    /* Clear 10x10 spawn pads */
    ts_fill_rect_dim(tiles, 64, 47, 47, 56, 56, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, 64, 7, 7, 16, 16, TS_TILE_EMPTY);

    sp->blue_x0 = 47; sp->blue_y0 = 47; sp->blue_x1 = 56; sp->blue_y1 = 56; sp->blue_aim = -TS_PI * 0.75f;
    sp->red_x0 = 7; sp->red_y0 = 7; sp->red_x1 = 16; sp->red_y1 = 16; sp->red_aim = TS_PI * 0.25f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

#include "tactiswarm_maps_large.h"
#include "tactiswarm_maps_proc.h"

/* maps-editor: custom maps and built-in overrides (generated, optional). */
#if !defined(TS_NO_CUSTOM_MAPS) && defined(__has_include)
#if __has_include("tactiswarm_maps_custom.h")
#include "tactiswarm_maps_custom.h"
#define TS_HAVE_CUSTOM_MAP_GENERATORS 1
#endif
#endif

/* ============================================================================
 * D4 Dihedral Map Symmetry Helpers (canonical order: TRANSPOSE -> FLIP_X -> FLIP_Y)
 * ============================================================================ */

TS_HD static inline void ts_d4_transform_point_aim(
    float dim_f, uint16_t d4_flags, float *io_x, float *io_y, float *io_aim
) {
    float x = *io_x;
    float y = *io_y;
    if ((d4_flags & TS_MAPF_TRANSPOSE) != 0u) {
        float t = x;
        x = y;
        y = t;
    }
    if ((d4_flags & TS_MAPF_FLIP_X) != 0u) {
        x = dim_f - x;
    }
    if ((d4_flags & TS_MAPF_FLIP_Y) != 0u) {
        y = dim_f - y;
    }
    *io_x = x;
    *io_y = y;

    if (io_aim) {
        /* Exact angle algebra matching TRANSPOSE -> FLIP_X -> FLIP_Y (no trig, zero ULP drift). */
        float a = *io_aim;
        if (a > TS_PI) a -= 2.0f * TS_PI;
        if (a <= -TS_PI) a += 2.0f * TS_PI;
        if ((d4_flags & TS_MAPF_TRANSPOSE) != 0u) a = TS_PI * 0.5f - a;
        if ((d4_flags & TS_MAPF_FLIP_X) != 0u) a = TS_PI - a;
        if ((d4_flags & TS_MAPF_FLIP_Y) != 0u) a = -a;
        if (a > TS_PI) a -= 2.0f * TS_PI;
        if (a <= -TS_PI) a += 2.0f * TS_PI;
        if (a == 0.0f) a = 0.0f;
        *io_aim = a;
    }
}

TS_HD static inline void ts_d4_transform_box(
    int dim, uint16_t d4_flags, int *io_x0, int *io_y0, int *io_x1, int *io_y1
) {
    int x0 = *io_x0, y0 = *io_y0, x1 = *io_x1, y1 = *io_y1;
    if ((d4_flags & TS_MAPF_TRANSPOSE) != 0u) {
        int t0 = x0; x0 = y0; y0 = t0;
        int t1 = x1; x1 = y1; y1 = t1;
    }
    if ((d4_flags & TS_MAPF_FLIP_X) != 0u) {
        int nx0 = (dim - 1) - x1;
        int nx1 = (dim - 1) - x0;
        x0 = nx0;
        x1 = nx1;
    }
    if ((d4_flags & TS_MAPF_FLIP_Y) != 0u) {
        int ny0 = (dim - 1) - y1;
        int ny1 = (dim - 1) - y0;
        y0 = ny0;
        y1 = ny1;
    }
    *io_x0 = x0;
    *io_y0 = y0;
    *io_x1 = x1;
    *io_y1 = y1;
}

/* In-place O(1)-stack D4 symmetry over logical [0..dim) x [0..dim); padding stays WALL/0. */
TS_HD TS_NOINLINE static void ts_apply_d4_map_transform(
    TSEnv *env, TSMapSpawns *sp, int dim, uint16_t d4_flags
) {
    if (d4_flags == 0u) return;
    if (dim < 8) dim = 8;
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;

    uint8_t *tiles = env->tiles;
    uint8_t *door_hp = env->door_hp;

    if ((d4_flags & TS_MAPF_TRANSPOSE) != 0u) {
        for (int y = 0; y < dim; ++y) {
            for (int x = y + 1; x < dim; ++x) {
                int i0 = y * TS_MAP_W + x;
                int i1 = x * TS_MAP_W + y;
                uint8_t tt = tiles[i0];
                tiles[i0] = tiles[i1];
                tiles[i1] = tt;
                uint8_t td = door_hp[i0];
                door_hp[i0] = door_hp[i1];
                door_hp[i1] = td;
            }
        }
    }
    if ((d4_flags & TS_MAPF_FLIP_X) != 0u) {
        int half_x = dim / 2;
        for (int y = 0; y < dim; ++y) {
            int row = y * TS_MAP_W;
            for (int x = 0; x < half_x; ++x) {
                int i0 = row + x;
                int i1 = row + (dim - 1 - x);
                uint8_t tt = tiles[i0];
                tiles[i0] = tiles[i1];
                tiles[i1] = tt;
                uint8_t td = door_hp[i0];
                door_hp[i0] = door_hp[i1];
                door_hp[i1] = td;
            }
        }
    }
    if ((d4_flags & TS_MAPF_FLIP_Y) != 0u) {
        int half_y = dim / 2;
        for (int y = 0; y < half_y; ++y) {
            int row0 = y * TS_MAP_W;
            int row1 = (dim - 1 - y) * TS_MAP_W;
            for (int x = 0; x < dim; ++x) {
                int i0 = row0 + x;
                int i1 = row1 + x;
                uint8_t tt = tiles[i0];
                tiles[i0] = tiles[i1];
                tiles[i1] = tt;
                uint8_t td = door_hp[i0];
                door_hp[i0] = door_hp[i1];
                door_hp[i1] = td;
            }
        }
    }

    float dim_f = (float)dim;
    ts_d4_transform_point_aim(dim_f, d4_flags, &env->site_a_x, &env->site_a_y, NULL);
    ts_d4_transform_point_aim(dim_f, d4_flags, &env->site_b_x, &env->site_b_y, NULL);
    if (sp) {
        ts_d4_transform_box(dim, d4_flags, &sp->blue_x0, &sp->blue_y0, &sp->blue_x1, &sp->blue_y1);
        ts_d4_transform_box(dim, d4_flags, &sp->red_x0, &sp->red_y0, &sp->red_x1, &sp->red_y1);
        float dummy_x = 0.0f, dummy_y = 0.0f;
        ts_d4_transform_point_aim(dim_f, d4_flags, &dummy_x, &dummy_y, &sp->blue_aim);
        ts_d4_transform_point_aim(dim_f, d4_flags, &dummy_x, &dummy_y, &sp->red_aim);
    }
}

/* Swap Site A <-> Site B coordinates, radii, and tile labels within logical [0..dim).
 * Commutes with D4 transforms and leaves walls, cover, doors, and spawns untouched. */
TS_HD static void ts_apply_site_swap(TSEnv *env, int dim) {
    float tx = env->site_a_x, ty = env->site_a_y, tr = env->site_a_r;
    env->site_a_x = env->site_b_x;
    env->site_a_y = env->site_b_y;
    env->site_a_r = env->site_b_r;
    env->site_b_x = tx;
    env->site_b_y = ty;
    env->site_b_r = tr;
    if (dim < 0) dim = 0;
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;
    for (int y = 0; y < dim; ++y) {
        uint8_t *row = &env->tiles[y * TS_MAP_W];
        for (int x = 0; x < dim; ++x) {
            if (row[x] == TS_TILE_SITE_A) {
                row[x] = TS_TILE_SITE_B;
            } else if (row[x] == TS_TILE_SITE_B) {
                row[x] = TS_TILE_SITE_A;
            }
        }
    }
}

/* ============================================================================
 * Map Dispatcher & Multi-Orientation Spawn Placement
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map(TSEnv *env, TSMapSpawns *sp) {
    uint8_t mid = ts_resolve_map_id_impl(&env->spec);
    const int map_dim = ts_map_logical_dim(mid);
    int handled = 0;
    if ((env->spec.map_flags & TS_MAPF_PROC_HARD) != 0u) {
        ts_generate_proc_hard_topology(env, sp, map_dim);
        handled = 1;
    } else if ((env->spec.map_flags & TS_MAPF_PROC_TOPOLOGY) != 0u) {
        ts_generate_proc_topology(env, sp, map_dim);
        handled = 1;
    }
#ifdef TS_HAVE_CUSTOM_MAP_GENERATORS
    if (!handled) {
        handled = ts_generate_custom_map(env, sp, mid);
    }
#endif
    if (!handled) {
        switch (mid) {
            case 1u:  generate_map_1_sandgate(env, sp);       break;
            case 2u:  generate_map_2_bazaar(env, sp);         break;
            case 3u:  generate_map_3_old_town(env, sp);       break;
            case 4u:  generate_map_4_reactor(env, sp);        break;
            case 5u:  generate_map_5_depot(env, sp);          break;
            case 6u:  generate_map_6_carousel(env, sp);       break;
            case 7u:  generate_map_7_switchyard(env, sp);     break;
            case 8u:  generate_map_8_canal(env, sp);          break;
            case 9u:  generate_map_9_killhouse(env, sp);      break;
            case 10u: generate_map_10_bella_italia(env, sp);  break;
            case 11u: generate_map_11_corporate(env, sp);     break;
            case 12u: generate_map_12_mirage_grand(env, sp);  break;
            case 13u: generate_map_13_dust_valley(env, sp);   break;
            case 14u: generate_map_14_inferno_manor(env, sp); break;
            case 15u: generate_map_15_overpass_park(env, sp); break;
            case 16u: generate_map_16_vertigo_deck(env, sp);  break;
            case 17u: generate_map_17_cobblestone(env, sp);   break;
            case 18u: generate_map_18_ziggurat(env, sp);      break;
            case 19u: generate_map_19_agency(env, sp);        break;
            case 0u:
            default:  generate_map_0_outpost(env, sp);        break;
        }
    }
    uint16_t d4_flags = (uint16_t)(env->spec.map_flags & TS_MAPF_D4_MASK);
    if (d4_flags != 0u) {
        ts_apply_d4_map_transform(env, sp, map_dim, d4_flags);
    }
    if ((env->spec.map_flags & TS_MAPF_SWAP_SITES) != 0u) {
        ts_apply_site_swap(env, map_dim);
    }
}

/* Place agent slot (0..team_size-1) cleanly inside an arbitrary rectangular spawn pad */
TS_HD static void ts_compute_spawn_pose(
    const TSMapSpawns *sp,
    uint8_t team,
    int slot,
    int ts,
    uint64_t rng_state[2],
    float *out_x,
    float *out_y,
    float *out_aim
) {
    int x0 = (team == 0u) ? sp->blue_x0 : sp->red_x0;
    int y0 = (team == 0u) ? sp->blue_y0 : sp->red_y0;
    int x1 = (team == 0u) ? sp->blue_x1 : sp->red_x1;
    int y1 = (team == 0u) ? sp->blue_y1 : sp->red_y1;
    *out_aim = (team == 0u) ? sp->blue_aim : sp->red_aim;

    /* Inset 0.85m from tile box edges so agent circle (r=0.65m) never clips boundary walls */
    float fx0 = (float)x0 + 0.85f;
    float fx1 = (float)(x1 + 1) - 0.85f;
    float fy0 = (float)y0 + 0.85f;
    float fy1 = (float)(y1 + 1) - 0.85f;
    float span_x = fx1 - fx0;
    float span_y = fy1 - fy0;

    int cols, rows;
    if (span_x >= span_y * 1.4f) {
        rows = (ts <= 2) ? 1 : (ts <= 8 ? 2 : 3);
        cols = (ts + rows - 1) / rows;
    } else if (span_y >= span_x * 1.4f) {
        cols = (ts <= 2) ? 1 : (ts <= 8 ? 2 : 3);
        rows = (ts + cols - 1) / cols;
    } else {
        cols = (ts <= 1) ? 1 : (ts <= 4 ? 2 : (ts <= 9 ? 3 : 4));
        rows = (ts + cols - 1) / cols;
    }

    int c = slot % cols;
    int r = slot / cols;
    float cf = (cols > 1) ? ((float)c / (float)(cols - 1)) : 0.5f;
    float rf = (rows > 1) ? ((float)r / (float)(rows - 1)) : 0.5f;

    float sx = fx0 + cf * span_x + (rng_f01(rng_state) - 0.5f) * 0.30f;
    float sy = fy0 + rf * span_y + (rng_f01(rng_state) - 0.5f) * 0.30f;
    *out_x = clampf(sx, fx0, fx1);
    *out_y = clampf(sy, fy0, fy1);
}

#endif /* TACTISWARM_MAPS_H */
