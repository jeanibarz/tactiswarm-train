#ifndef TACTISWARM_MAPS_H
#define TACTISWARM_MAPS_H

/* ============================================================================
 * TactiSwarm 2D — Curated Tactical Map Pool (20 Maps: IDs 0..19)
 *
 * Small Pool (64x64, IDs 0..9):
 *   Map 0: Outpost        (Classic 3-lane compound, SW->NE)
 *   Map 1: Sandgate       (Dust2-inspired trident + smokeable Mid Doors, S->N)
 *   Map 2: Bazaar         (Mirage-inspired open market + vaultable Window, E->W)
 *   Map 3: Old Town       (Inferno-inspired North Banana + 3-door Apartments, W->E)
 *   Map 4: Reactor        (Nuke/R6-inspired 4-door Reactor + soft-wall sites, NW->SE)
 *   Map 5: Depot          (Cache-inspired CW/CCW Pinwheel Yard + Vent flank, N->S)
 *   Map 6: Carousel       (Ancient/Ring-inspired Outer Ring + 4-door Sanctum, S->N)
 *   Map 7: Switchyard     (Train-inspired parallel boxcars + vault flatcars, E->W)
 *   Map 8: Canal          (Overpass-inspired drained trench + twin bridges, SW->NE)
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
 *   Map 18: Ziggurat      (112x112, CS Aztec/Ancient twin bridges & sanctum, N->S)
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
 *   - BFS shortest path <= 240 steps (fits uint8_t site_bfs / region_bfs)
 *
 * All Blue/Red mentions in this file are ENGINE-keyed and inverted vs display:
 * engine Blue = team 0 = displayed Red (Terrorists / Attack), engine Red =
 * team 1 = displayed Blue (Counter-Terrorists / Defend); see TEAM NAMING in
 * tactiswarm_core.c.
 * ============================================================================ */

#include "tactiswarm_core.h"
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
 * (x >= dim || y >= dim) with TS_TILE_WALL, and initialize per-cell door HP. */
TS_HD static void ts_finalize_map_dim(TSEnv *env, const TSMapSpawns *sp, int dim) {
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

/* Finalize Maps 1..9 (64x64 logical arena) */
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

    ts_fill_rect_dim(tiles, 64, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1, TS_TILE_SPAWN_BLUE);
    ts_fill_rect_dim(tiles, 64, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1, TS_TILE_SPAWN_RED);

    for (int y = 1; y < 63; ++y) {
        for (int x = 1; x < 63; ++x) {
            uint8_t cur = tiles[y * TS_MAP_W + x];
            if (cur != TS_TILE_EMPTY) continue;
            float cx = (float)x + 0.5f;
            float cy = (float)y + 0.5f;
            float da2 = (cx - env->site_a_x) * (cx - env->site_a_x) +
                        (cy - env->site_a_y) * (cy - env->site_a_y);
            if (da2 <= env->site_a_r * env->site_a_r) {
                tiles[y * TS_MAP_W + x] = TS_TILE_SITE_A;
                continue;
            }
            float db2 = (cx - env->site_b_x) * (cx - env->site_b_x) +
                        (cy - env->site_b_y) * (cy - env->site_b_y);
            if (db2 <= env->site_b_r * env->site_b_r) {
                tiles[y * TS_MAP_W + x] = TS_TILE_SITE_B;
            }
        }
    }

    /* Seal 64x64 outer border & fill padding */
    for (int i = 0; i < 64; ++i) {
        tiles[0 * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[63 * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + 0] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + 63] = TS_TILE_WALL;
    }
    for (int y = 0; y < TS_MAP_H; ++y) {
        uint8_t *row = &tiles[y * TS_MAP_W];
        if (y >= 64) {
            memset(row, TS_TILE_WALL, TS_MAP_W);
        } else if (64 < TS_MAP_W) {
            memset(row + 64, TS_TILE_WALL, (size_t)(TS_MAP_W - 64));
        }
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

    for (int i = 0; i < TS_MAP_CELLS; ++i) {
        env->door_hp[i] = (tiles[i] == TS_TILE_DOOR) ? TS_DOOR_INIT_HP : 0u;
    }
}

/* ============================================================================
 * MAP 1 — SANDGATE (Dust2-Inspired Trident + Smokeable Mid Doors, S -> N)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_1_sandgate(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 1u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 49.5f; env->site_a_y = 20.5f; env->site_a_r = 5.0f;
    env->site_b_x = 14.5f; env->site_b_y = 23.5f; env->site_b_r = 5.0f;

    /* T-Mid & CT-Mid baffles (wide 6+ tile exits, zero S<->N SpLOS) */
    ts_fill_rect(tiles, 22, 44, 38, 46, TS_TILE_WALL);
    ts_fill_rect(tiles, 23, 12, 40, 14, TS_TILE_WALL);

    /* West Upper-Tunnel room */
    ts_hollow_room(tiles, 18, 31, 24, 39);
    ts_place_v_door(tiles, 24, 34);
    ts_place_v_door(tiles, 18, 34);

    /* East Long-House room */
    ts_hollow_room(tiles, 39, 30, 45, 39);
    ts_place_v_door(tiles, 39, 34);
    ts_place_v_door(tiles, 45, 34);

    /* Iconic Mid Doors pillars (6-tile smokeable gap x=30..35; 3+ tiles clear of B-Citadel) */
    ts_fill_rect(tiles, 25, 23, 29, 25, TS_TILE_WALL);
    ts_fill_rect(tiles, 36, 23, 40, 25, TS_TILE_WALL);

    /* A-Long Gatehouse wall (1-tile thick -> clean flush 2-tile door) */
    ts_fill_rect(tiles, 45, 38, 52, 38, TS_TILE_WALL);
    ts_place_h_door(tiles, 47, 38);
    /* Long A flash-bank corner wall */
    ts_fill_rect(tiles, 58, 26, 62, 34, TS_TILE_WALL);

    /* B-Site Citadel divider (1-tile thick -> clean flush 2-tile door, 3 tiles clear of Mid pillar) */
    ts_fill_rect(tiles, 21, 18, 21, 26, TS_TILE_WALL);
    ts_place_v_door(tiles, 21, 21);

    /* B-Tunnels entrance bend */
    ts_fill_rect(tiles, 1, 31, 9, 33, TS_TILE_WALL);
    /* Mid-East screen killing Red NE -> Blue SW corner peek */
    ts_fill_rect(tiles, 41, 13, 44, 15, TS_TILE_WALL);

    /* Catwalk / Short A ledge & Site A/B vaultable LOW_COVER (>= 3 tiles clear everywhere) */
    ts_low_hline(tiles, 40, 43, 25);
    ts_low_vline(tiles, 44, 19, 22);
    ts_low_hline(tiles, 48, 51, 26);
    ts_low_hline(tiles, 12, 15, 29);
    ts_low_vline(tiles, 17, 21, 24);
    ts_low_hline(tiles, 30, 33, 19);

    /* Mid X-Box & site crates (THIN_COVER, subtle seed jitter) */
    int xbox_dx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty(tiles, 31 + xbox_dx, 33, 32 + xbox_dx, 34);
    int a_box = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 53, 16 + a_box, 54, 17 + a_box);
    ts_thin_if_empty(tiles, 48, 13, 49, 14);
    ts_thin_if_empty(tiles, 15, 16, 16, 17);
    ts_thin_if_empty(tiles, 9,  24, 10, 25);
    if (!jit || rng_range(mrng, 0, 1)) {
        ts_thin_if_empty(tiles, 54, 45, 55, 46);
    }

    sp->blue_x0 = 22; sp->blue_y0 = 53; sp->blue_x1 = 41; sp->blue_y1 = 59; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0  = 22; sp->red_y0  = 3;  sp->red_x1  = 41; sp->red_y1  = 8;  sp->red_aim  =  TS_PI * 0.5f;
    } else {
        sp->red_x0  = 34; sp->red_y0  = 3;  sp->red_x1  = 52; sp->red_y1  = 8;  sp->red_aim  =  TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 2 — BAZAAR (Mirage-Inspired Open Market + Vaultable Window, E -> W)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_2_bazaar(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 2u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 27.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;
    env->site_b_x = 20.5f; env->site_b_y = 15.5f; env->site_b_r = 5.0f;

    /* Open-sided Bazaar Archway screen (blocks E<->W SpLOS, wide N/S flanks!) */
    ts_fill_rect(tiles, 45, 20, 47, 41, TS_TILE_WALL);

    /* Central Market Fountain core (breaks mid sightlines) + vaultable curb arcs (3-tile gap!) */
    ts_fill_rect(tiles, 34, 27, 38, 34, TS_TILE_WALL);
    ts_low_hline(tiles, 34, 38, 23);
    ts_low_hline(tiles, 34, 38, 38);

    /* Sniper Watchtower / Window Room (1-tile thick N/S walls, clean 7m vaultable Window) */
    ts_fill_rect(tiles, 17, 27, 24, 27, TS_TILE_WALL);
    ts_fill_rect(tiles, 17, 35, 24, 35, TS_TILE_WALL);
    ts_low_vline(tiles, 24, 28, 34);
    ts_place_h_door(tiles, 20, 27);

    /* North Market-to-B Apartments room */
    ts_hollow_room(tiles, 32, 11, 41, 19);
    ts_place_h_door(tiles, 36, 11);
    ts_place_h_door(tiles, 36, 19);

    /* South Market-to-A Palace room (3+ tiles clear of East pier & Fountain!) */
    ts_hollow_room(tiles, 36, 45, 44, 53);
    ts_place_v_door(tiles, 36, 48);
    ts_place_v_door(tiles, 44, 48);

    /* Compact West CT pillars (kill E->W spawn sightline cracks) */
    ts_fill_rect(tiles, 10, 20, 13, 26, TS_TILE_WALL);
    ts_fill_rect(tiles, 10, 30, 13, 42, TS_TILE_WALL);

    /* Site A & B vaultable cover & Market stalls */
    ts_low_vline(tiles, 32, 47, 50);
    ts_low_hline(tiles, 26, 29, 43);
    ts_low_vline(tiles, 26, 14, 17);
    ts_low_hline(tiles, 19, 22, 21);

    int stall_dy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_fill_rect(tiles, 25, 22, 28, 25, TS_TILE_WALL);
    ts_thin_if_empty(tiles, 29, 36 + stall_dy, 30, 38 + stall_dy);
    ts_thin_if_empty(tiles, 23, 53, 24, 54);
    ts_thin_if_empty(tiles, 15, 11, 16, 12);
    ts_thin_if_empty(tiles, 34, 57, 35, 58);

    sp->blue_x0 = 51; sp->blue_y0 = 23; sp->blue_x1 = 57; sp->blue_y1 = 42; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0  = 3;  sp->red_y0  = 22; sp->red_x1  = 9;  sp->red_y1  = 42; sp->red_aim  = 0.0f;
    } else {
        sp->red_x0  = 3;  sp->red_y0  = 9;  sp->red_x1  = 9;  sp->red_y1  = 29; sp->red_aim  = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 3 — OLD TOWN (Inferno-Inspired North Banana + 3-Door Apts, W -> E)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_3_old_town(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 3u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_b_x = 42.5f; env->site_b_y = 15.5f; env->site_b_r = 5.0f;
    env->site_a_x = 41.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;

    /* Midfield Fountain Pillar + angled baffles */
    ts_fill_rect(tiles, 18, 28, 21, 35, TS_TILE_WALL);
    ts_fill_rect(tiles, 14, 23, 17, 26, TS_TILE_WALL);
    ts_fill_rect(tiles, 14, 39, 17, 43, TS_TILE_WALL);
    ts_fill_rect(tiles, 23, 47, 26, 50, TS_TILE_WALL);

    /* Central Bell Tower splitting Mid into North Arch & South Boiler (blocks W<->E SpLOS) */
    ts_fill_rect(tiles, 26, 23, 32, 43, TS_TILE_WALL);
    ts_hollow_room(tiles, 29, 23, 34, 43);
    ts_place_h_door(tiles, 31, 23);
    ts_place_h_door(tiles, 31, 43);

    /* North Banana curved corridor wall (extended east & south to seal diagonal SpLOS!) */
    ts_fill_rect(tiles, 16, 14, 34, 19, TS_TILE_WALL);
    ts_fill_rect(tiles, 15, 1,  19, 6,  TS_TILE_WALL);
    ts_fill_rect(tiles, 29, 1,  33, 6,  TS_TILE_WALL);

    /* East Arch / Library divider (>= 3 tiles clear from site LOW_COVER rails!) */
    ts_fill_rect(tiles, 38, 19, 40, 22, TS_TILE_WALL);
    ts_fill_rect(tiles, 42, 24, 46, 26, TS_TILE_WALL);
    ts_fill_rect(tiles, 40, 37, 46, 39, TS_TILE_WALL);

    /* South 3-Door Breach Apartments Wing (flush with south border wall -> zero dead strip!) */
    ts_hollow_room(tiles, 16, 54, 35, 62);
    ts_fill_rect(tiles, 25, 54, 25, 62, TS_TILE_WALL);
    ts_place_v_door(tiles, 16, 57);
    ts_place_v_door(tiles, 25, 57);
    ts_place_v_door(tiles, 35, 57);

    /* Iconic Banana Car (1-tile vaultable LOW_COVER) */
    int car_dx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline(tiles, 23 + car_dx, 25 + car_dx, 9);
    /* Site B Fountain & Sandbags */
    ts_low_hline(tiles, 40, 43, 20);
    ts_low_vline(tiles, 39, 12, 15);
    /* Site A Pit & Balcony rails */
    ts_low_hline(tiles, 40, 43, 43);
    ts_low_vline(tiles, 36, 47, 50);
    ts_low_vline(tiles, 47, 47, 50);

    /* Coffins, Apartment Drywall (centered 3 tiles from N/S walls!) & Mid cover */
    ts_thin_if_empty(tiles, 46, 10, 47, 12);
    ts_thin_if_empty(tiles, 20, 58, 21, 58);
    ts_thin_if_empty(tiles, 29, 58, 30, 58);
    ts_thin_if_empty(tiles, 45, 54, 46, 55);

    sp->blue_x0 = 4;  sp->blue_y0 = 24; sp->blue_x1 = 10; sp->blue_y1 = 44; sp->blue_aim = 0.0f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0  = 54; sp->red_y0  = 22; sp->red_x1  = 60; sp->red_y1  = 42; sp->red_aim  = TS_PI;
    } else {
        sp->red_x0  = 54; sp->red_y0  = 9;  sp->red_x1  = 60; sp->red_y1  = 29; sp->red_aim  = TS_PI;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 4 — REACTOR (Nuke / R6 Killhouse 4-Door Reactor + Soft-Wall Sites, NW->SE)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_4_reactor(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 4u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 43.5f; env->site_a_y = 20.5f; env->site_a_r = 5.0f;
    env->site_b_x = 20.5f; env->site_b_y = 43.5f; env->site_b_r = 5.0f;

    /* Expanded 18x18 4-Door Central Reactor Core (x=23..40, y=23..40) with 3-tile aisles! */
    ts_hollow_room(tiles, 23, 23, 40, 40);
    ts_place_h_door(tiles, 31, 23);
    ts_place_h_door(tiles, 31, 40);
    ts_place_v_door(tiles, 23, 31);
    ts_place_v_door(tiles, 40, 31);

    /* Central 2x2 Turbine Pillar + spaced vaultable LOW_COVER consoles (3-tile aisles N/S/E/W!) */
    ts_fill_rect(tiles, 31, 31, 32, 32, TS_TILE_WALL);
    ts_low_vline(tiles, 27, 30, 33);
    ts_low_vline(tiles, 36, 30, 33);

    /* Outer Yard Silo Baffles (>= 3 tiles clear of Reactor walls 23/40!) */
    ts_fill_rect(tiles, 24, 10, 28, 19, TS_TILE_WALL);
    ts_fill_rect(tiles, 10, 24, 19, 28, TS_TILE_WALL);
    ts_fill_rect(tiles, 44, 34, 48, 38, TS_TILE_WALL);
    ts_fill_rect(tiles, 34, 44, 38, 48, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  45, 7,  54, TS_TILE_WALL);
    ts_fill_rect(tiles, 45, 1,  54, 7,  TS_TILE_WALL);

    /* R6 Soft-Wall (THIN_COVER) Bulkheads shielding Site A & Site B */
    ts_thin_if_empty(tiles, 37, 13, 38, 16);
    ts_thin_if_empty(tiles, 41, 24, 42, 26);
    ts_thin_if_empty(tiles, 13, 37, 16, 38);
    ts_thin_if_empty(tiles, 24, 41, 26, 42);

    /* Site A/B blast shields (>= 3 tiles clear of soft walls & Reactor!) */
    ts_low_hline(tiles, 46, 49, 26);
    ts_low_vline(tiles, 42, 16, 19);
    ts_low_vline(tiles, 26, 46, 49);
    ts_low_hline(tiles, 16, 19, 42);

    /* Seeded yard containers (THIN_COVER, safe margin from walls & Reactor) */
    int c_shift = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty(tiles, 17 + c_shift, 17, 18 + c_shift, 18);
    ts_thin_if_empty(tiles, 49, 14 + c_shift, 51, 15 + c_shift);
    ts_thin_if_empty(tiles, 14 + c_shift, 49, 15 + c_shift, 51);

    sp->blue_x0 = 7;  sp->blue_y0 = 7;  sp->blue_x1 = 16; sp->blue_y1 = 16; sp->blue_aim =  TS_PI * 0.25f;
    sp->red_x0  = 47; sp->red_y0  = 47; sp->red_x1  = 56; sp->red_y1  = 56; sp->red_aim  = -TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 5 — DEPOT (Cache-Inspired Pinwheel Container Mid + Vent Flank, N -> S)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_5_depot(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 5u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;
    int flip = (jit && rng_range(mrng, 0, 1)) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 48.5f; env->site_a_y = 34.5f; env->site_a_r = 5.0f;
    env->site_b_x = 15.5f; env->site_b_y = 40.5f; env->site_b_r = 5.0f;

    /* Central White-Box WALL + West Mid pillar + South divider (seals N<->S SpLOS!) */
    ts_fill_rect(tiles, 27, 27, 35, 32, TS_TILE_WALL);
    ts_fill_rect(tiles, 16, 16, 25, 18, TS_TILE_WALL);
    ts_fill_rect(tiles, 9,  47, 43, 49, TS_TILE_WALL);

    /* 4 Spaced Pinwheel Shipping Containers (THIN_COVER) around Mid Yard */
    if (!flip) {
        ts_thin_if_empty(tiles, 26, 20, 31, 21);
        ts_thin_if_empty(tiles, 39, 25, 40, 30);
        ts_thin_if_empty(tiles, 32, 37, 37, 38);
        ts_thin_if_empty(tiles, 22, 29, 23, 34);
    } else {
        ts_thin_if_empty(tiles, 32, 20, 37, 21);
        ts_thin_if_empty(tiles, 39, 29, 40, 34);
        ts_thin_if_empty(tiles, 26, 37, 31, 38);
        ts_thin_if_empty(tiles, 22, 25, 23, 30);
    }

    /* East Squeaky Garage */
    ts_hollow_room(tiles, 51, 18, 57, 25);
    ts_place_h_door(tiles, 53, 18);
    ts_place_h_door(tiles, 53, 25);

    /* West Checkers & Vent Room */
    ts_hollow_room(tiles, 11, 22, 18, 31);
    ts_place_v_door(tiles, 18, 26);
    ts_place_h_door(tiles, 14, 31);

    /* Outer Highway cover walls framing A-Main & B-Main */
    ts_fill_rect(tiles, 1,  13, 5,  20, TS_TILE_WALL);
    ts_fill_rect(tiles, 58, 12, 62, 18, TS_TILE_WALL);

    /* Highway & Site LOW_COVER jersey barriers (3+ tiles clear of walls!) */
    ts_low_hline(tiles, 44, 47, 24);
    ts_low_hline(tiles, 4,  7,  24);
    ts_low_hline(tiles, 46, 49, 30);
    ts_low_vline(tiles, 44, 33, 36);
    ts_low_hline(tiles, 14, 17, 35);
    ts_low_vline(tiles, 21, 39, 42);

    /* Site crates (THIN_COVER) */
    int sc = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 52, 38 + sc, 53, 39 + sc);
    ts_thin_if_empty(tiles, 8,  41 - sc, 9,  42 - sc);

    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->blue_x0 = 22; sp->blue_y0 = 6;  sp->blue_x1 = 41; sp->blue_y1 = 11; sp->blue_aim =  TS_PI * 0.5f;
        sp->red_x0  = 22; sp->red_y0  = 54; sp->red_x1  = 41; sp->red_y1  = 59; sp->red_aim  = -TS_PI * 0.5f;
    } else {
        sp->blue_x0 = 25; sp->blue_y0 = 6;  sp->blue_x1 = 44; sp->blue_y1 = 11; sp->blue_aim =  TS_PI * 0.5f;
        sp->red_x0  = 8;  sp->red_y0  = 54; sp->red_x1  = 27; sp->red_y1  = 59; sp->red_aim  = -TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 6 — CAROUSEL (Ancient / Ring Sanctum Outer Ring + 4-Door Hub, S -> N)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_6_carousel(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 6u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 13.5f; env->site_a_y = 28.5f; env->site_a_r = 5.0f;
    env->site_b_x = 50.5f; env->site_b_y = 25.5f; env->site_b_r = 5.0f;

    /* Expanded Central Sanctum Core (x=22..41, y=20..41) -> 3+ tile aisles inside! */
    ts_hollow_room(tiles, 22, 20, 41, 41);
    ts_place_h_door(tiles, 31, 20);
    ts_place_h_door(tiles, 31, 41);
    ts_place_v_door(tiles, 22, 30);
    ts_place_v_door(tiles, 41, 30);

    /* Central 2x2 Sanctum Altar + spaced vaultable rails (>= 3 tiles clear N/S/E/W!) */
    ts_fill_rect(tiles, 31, 29, 32, 32, TS_TILE_WALL);
    ts_low_vline(tiles, 26, 29, 32);
    ts_low_vline(tiles, 37, 29, 32);

    /* Ring Sightline Baffles (kill diagonal SpLOS!) */
    ts_fill_rect(tiles, 10, 42, 16, 44, TS_TILE_WALL);
    ts_fill_rect(tiles, 45, 39, 53, 41, TS_TILE_WALL);
    ts_fill_rect(tiles, 27, 46, 36, 48, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  12, 7,  15, TS_TILE_WALL);
    ts_fill_rect(tiles, 56, 12, 62, 15, TS_TILE_WALL);

    /* Ring Road vaultable LOW_COVER ruins */
    int rj = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline(tiles, 11, 13, 36 + rj);
    ts_low_hline(tiles, 50, 52, 34 - rj);
    ts_low_hline(tiles, 27, 29, 14);
    ts_low_hline(tiles, 34, 36, 14);
    ts_low_vline(tiles, 18, 27, 30);
    ts_low_vline(tiles, 45, 24, 27);

    /* Stone Ruin Pillars (THIN_COVER) */
    ts_thin_if_empty(tiles, 6,  31, 7,  32);
    ts_thin_if_empty(tiles, 56, 28, 57, 29);
    ts_thin_if_empty(tiles, 9,  49, 10, 50);
    ts_thin_if_empty(tiles, 49, 48, 50, 49);

    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->blue_x0 = 22; sp->blue_y0 = 53; sp->blue_x1 = 41; sp->blue_y1 = 59; sp->blue_aim = -TS_PI * 0.5f;
        sp->red_x0  = 22; sp->red_y0  = 4;  sp->red_x1  = 41; sp->red_y1  = 9;  sp->red_aim  =  TS_PI * 0.5f;
    } else {
        sp->blue_x0 = 15; sp->blue_y0 = 53; sp->blue_x1 = 34; sp->blue_y1 = 59; sp->blue_aim = -TS_PI * 0.5f;
        sp->red_x0  = 34; sp->red_y0  = 4;  sp->red_x1  = 53; sp->red_y1  = 9;  sp->red_aim  =  TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 7 — SWITCHYARD (Train-Inspired Parallel Boxcars + Vault Flatcars, E -> W)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_7_switchyard(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 7u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;
    int tshift = jit ? rng_range(mrng, -1, 1) : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 24.5f; env->site_a_y = 14.5f; env->site_a_r = 5.0f;
    env->site_b_x = 24.5f; env->site_b_y = 49.5f; env->site_b_r = 5.0f;

    /* 4 Parallel Freight Tracks: staggered Boxcars + Flatcars (>= 3-tile clear gaps across all tshift!) */
    ts_fill_rect(tiles, 33 + tshift, 14, 41 + tshift, 17, TS_TILE_WALL);
    ts_low_hline(tiles, 29 + tshift, 32 + tshift, 15);
    ts_fill_rect(tiles, 47, 10, 49, 15, TS_TILE_WALL);

    ts_fill_rect(tiles, 34 - tshift, 25, 42 - tshift, 28, TS_TILE_WALL);
    ts_low_hline(tiles, 30 - tshift, 33 - tshift, 26);
    ts_thin_if_empty(tiles, 21, 25, 25, 27);

    ts_fill_rect(tiles, 25 + tshift, 35, 33 + tshift, 38, TS_TILE_WALL);
    ts_low_hline(tiles, 34 + tshift, 37 + tshift, 36);
    ts_thin_if_empty(tiles, 42, 35, 44, 37);

    ts_fill_rect(tiles, 33 - tshift, 46, 41 - tshift, 49, TS_TILE_WALL);
    ts_low_hline(tiles, 29 - tshift, 32 - tshift, 47);
    ts_fill_rect(tiles, 47, 48, 49, 53, TS_TILE_WALL);

    /* Mid-East Freight Sheds (>= 3 tiles clear from Stoppers & Boxcars!) */
    ts_hollow_room(tiles, 47, 19, 51, 25);
    ts_place_h_door(tiles, 48, 19);
    ts_place_h_door(tiles, 48, 25);

    ts_hollow_room(tiles, 47, 38, 51, 44);
    ts_place_h_door(tiles, 48, 38);
    ts_place_h_door(tiles, 48, 44);

    /* West Signal Cabin (clean hollow 2-door corridor killing E<->W SpLOS, zero interior pinch!) */
    ts_hollow_room(tiles, 12, 23, 17, 44);
    ts_place_h_door(tiles, 14, 23);
    ts_place_h_door(tiles, 14, 44);

    /* Outer Ivy / Rail stoppers */
    ts_fill_rect(tiles, 35, 1,  38, 7,  TS_TILE_WALL);
    ts_fill_rect(tiles, 35, 56, 38, 62, TS_TILE_WALL);

    /* Site A & B platform cover */
    ts_low_hline(tiles, 22, 26, 20);
    ts_low_hline(tiles, 22, 26, 43);
    ts_thin_if_empty(tiles, 18, 10, 19, 12);
    ts_thin_if_empty(tiles, 18, 51, 19, 53);

    sp->blue_x0 = 54; sp->blue_y0 = 20; sp->blue_x1 = 60; sp->blue_y1 = 43; sp->blue_aim = TS_PI;
    sp->red_x0  = 3;  sp->red_y0  = 19; sp->red_x1  = 9;  sp->red_y1  = 44; sp->red_aim  = 0.0f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 8 — CANAL (Overpass-Inspired Vaultable Trench + Bridges, SW -> NE)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_8_canal(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 8u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 24.5f; env->site_a_y = 18.5f; env->site_a_r = 5.5f;
    env->site_b_x = 44.5f; env->site_b_y = 40.5f; env->site_b_r = 5.0f;

    /* Expanded Central Lockhouse straddling Canal (x=27..36, y=26..37) -> 3-tile inner aisles! */
    ts_hollow_room(tiles, 27, 26, 36, 37);
    ts_place_h_door(tiles, 31, 26);
    ts_place_h_door(tiles, 31, 37);
    ts_fill_rect(tiles, 27, 30, 27, 33, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 36, 30, 36, 33, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 31, 31, 32, 32, TS_TILE_WALL);

    /* Drained Canal Trench (y=29..34) with 4-tile vaultable parapets & 4 wide bridges */
    ts_low_hline(tiles, 6,  10, 28);
    ts_low_hline(tiles, 18, 21, 28);
    ts_low_hline(tiles, 42, 45, 28);
    ts_low_hline(tiles, 53, 57, 28);

    ts_low_hline(tiles, 6,  10, 35);
    ts_low_hline(tiles, 18, 21, 35);
    ts_low_hline(tiles, 42, 45, 35);
    ts_low_hline(tiles, 53, 57, 35);

    /* Diagonal Sightline Baffles (>= 3 tiles clear of trench parapets!) */
    ts_fill_rect(tiles, 11, 39, 21, 43, TS_TILE_WALL);
    ts_fill_rect(tiles, 38, 17, 44, 22, TS_TILE_WALL);
    ts_fill_rect(tiles, 26, 46, 33, 50, TS_TILE_WALL);

    /* SE B-Sluice CQB Enclosure (1-tile thick divider -> clean flush 2-tile door) */
    ts_fill_rect(tiles, 38, 38, 38, 45, TS_TILE_WALL);
    ts_place_v_door(tiles, 38, 41);
    ts_fill_rect(tiles, 45, 51, 54, 54, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  1,  8,  10, TS_TILE_WALL);

    /* NW A-Plaza Boathouse & Park Cover */
    ts_thin_if_empty(tiles, 17, 20, 19, 21);
    ts_thin_if_empty(tiles, 30, 19, 32, 20);
    ts_low_hline(tiles, 22, 25, 24);
    ts_low_vline(tiles, 31, 15, 18);
    /* Site B Dock bollards & crates */
    ts_low_hline(tiles, 43, 46, 46);
    ts_thin_if_empty(tiles, 49, 37, 50, 39);

    /* Seeded canal trench pillars (THIN_COVER) */
    int cp = jit ? rng_range(mrng, -2, 2) : 0;
    ts_thin_if_empty(tiles, 13 + cp, 31, 14 + cp, 32);
    ts_thin_if_empty(tiles, 49 - cp, 31, 50 - cp, 32);

    sp->blue_x0 = 9;  sp->blue_y0 = 46; sp->blue_x1 = 18; sp->blue_y1 = 55; sp->blue_aim = -TS_PI * 0.25f;
    sp->red_x0  = 48; sp->red_y0  = 6;  sp->red_x1  = 57; sp->red_y1  = 15; sp->red_aim  =  TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * MAP 9 — KILLHOUSE (Pool Day / R6 House Compact 52x52 CQB Arena, SE -> NW)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_9_killhouse(TSEnv *env, TSMapSpawns *sp) {
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 9u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    /* Compact 52x52 playable inner arena (x=6..57, y=6..57) */
    ts_fill_rect(tiles, 0,  0,  63, 5,  TS_TILE_WALL);
    ts_fill_rect(tiles, 0,  58, 63, 63, TS_TILE_WALL);
    ts_fill_rect(tiles, 0,  0,  5,  63, TS_TILE_WALL);
    ts_fill_rect(tiles, 58, 0,  63, 63, TS_TILE_WALL);

    env->site_a_x = 41.5f; env->site_a_y = 14.5f; env->site_a_r = 4.5f;
    env->site_b_x = 14.5f; env->site_b_y = 41.5f; env->site_b_r = 4.5f;

    /* Central 2x2 Breachable Killhouse Compound (x=22..41, y=22..41) -> 1-tile inner walls! */
    ts_hollow_room(tiles, 22, 22, 41, 41);
    ts_fill_rect(tiles, 31, 22, 31, 41, TS_TILE_WALL);
    ts_fill_rect(tiles, 22, 31, 41, 31, TS_TILE_WALL);

    /* 4 Outer 2-tile Breach Doors (N, S, W, E) */
    ts_place_h_door(tiles, 26, 22);
    ts_place_h_door(tiles, 35, 41);
    ts_place_v_door(tiles, 22, 35);
    ts_place_v_door(tiles, 41, 26);

    /* 4 Interior 2-tile Breach Doors linking the 4 CQB rooms (clean 1-tile frame!) */
    ts_place_v_door(tiles, 31, 26);
    ts_place_v_door(tiles, 31, 35);
    ts_place_h_door(tiles, 26, 31);
    ts_place_h_door(tiles, 35, 31);

    /* Crisp 2-tile vaultable LOW_COVER "Murder Windows" framed by solid WALL */
    ts_fill_rect(tiles, 35, 22, 36, 22, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 26, 41, 27, 41, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 22, 26, 22, 27, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 41, 35, 41, 36, TS_TILE_LOW_COVER);

    /* Mid-runway pillars (wide clearances inside & out) */
    ts_fill_rect(tiles, 47, 29, 51, 32, TS_TILE_WALL);
    ts_fill_rect(tiles, 29, 47, 32, 51, TS_TILE_WALL);
    ts_fill_rect(tiles, 24, 10, 27, 13, TS_TILE_WALL);
    ts_fill_rect(tiles, 10, 24, 13, 27, TS_TILE_WALL);

    /* Site A & B Pool-Curb / Shoothouse Cover (>= 3 tiles clear of Killhouse!) */
    ts_low_hline(tiles, 39, 42, 18);
    ts_low_vline(tiles, 46, 13, 16);
    ts_low_vline(tiles, 18, 39, 42);
    ts_low_hline(tiles, 13, 16, 46);

    /* Interior CQB Plywood Cover (1x1 centered >= 3 tiles from walls!) */
    int cj = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 27, 27 - cj, 27, 27 - cj);
    ts_thin_if_empty(tiles, 36, 26,      36, 26);
    ts_thin_if_empty(tiles, 26, 36,      26, 36);
    ts_thin_if_empty(tiles, 36, 36 + cj, 36, 36 + cj);
    ts_thin_if_empty(tiles, 50, 11,      51, 12);
    ts_thin_if_empty(tiles, 11, 50,      12, 51);

    /* 10x10 spawn pads = 100 walkable tiles per team (>= 90 invariant) */
    sp->blue_x0 = 47; sp->blue_y0 = 47; sp->blue_x1 = 56; sp->blue_y1 = 56; sp->blue_aim = -TS_PI * 0.75f;
    sp->red_x0  = 7;  sp->red_y0  = 7;  sp->red_x1  = 16; sp->red_y1  = 16; sp->red_aim  =  TS_PI * 0.25f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

#include "tactiswarm_maps_large.h"

/* ============================================================================
 * Map Dispatcher & Multi-Orientation Spawn Placement
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map(TSEnv *env, TSMapSpawns *sp) {
    uint8_t mid = ts_resolve_map_id_impl(&env->spec);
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
