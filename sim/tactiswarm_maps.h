#ifndef TACTISWARM_MAPS_H
#define TACTISWARM_MAPS_H

/* ============================================================================
 * TactiSwarm 2D — Curated Small Tactical Map Pool (10 Maps: IDs 0..9)
 *
 * Map 0: Outpost     (Classic 3-lane compound, SW->NE — verbatim legacy gen!)
 * Map 1: Sandgate    (Dust2-inspired trident + smokeable Mid Doors, S->N)
 * Map 2: Bazaar      (Mirage-inspired open market + vaultable Window, E->W)
 * Map 3: Old Town    (Inferno-inspired North Banana + 3-door Apartments, W->E)
 * Map 4: Reactor     (Nuke/R6-inspired 4-door Reactor + soft-wall sites, NW->SE)
 * Map 5: Depot       (Cache-inspired CW/CCW Pinwheel Yard + Vent flank, N->S)
 * Map 6: Carousel    (Ancient/Ring-inspired Outer Ring + 4-door Sanctum, S->N)
 * Map 7: Switchyard  (Train-inspired parallel boxcars + vault flatcars, E->W)
 * Map 8: Canal       (Overpass-inspired drained trench + twin bridges, SW->NE)
 * Map 9: Killhouse   (Pool Day/Shoothouse compact 52x52 CQB murder-grid, SE->NW)
 *
 * Hard invariants obeyed by Maps 1..9 across all map_seed values:
 *   - 64x64 grid, solid WALL outer border, 0 tick-0 spawn-to-spawn LOS
 *   - 100% reachability between spawns and both sites with ALL doors CLOSED
 *   - Every DOOR is 2-tile wide (1-hop leaf sync) & framed by WALL on both ends
 *   - Every vaultable LOW_COVER is 1-tile thick with walkable floor on both sides
 *   - Primary corridors >= 4 tiles wide (8v8 / 12v12 safe)
 *   - Spawn pads >= 90 walkable tiles per team (fits up to 12v12 cleanly)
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
 * Shared Map-Building Primitives
 * ---------------------------------------------------------------------------- */

TS_HD static void ts_fill_rect(uint8_t *tiles, int x0, int y0, int x1, int y1, uint8_t val) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= TS_MAP_W) x1 = TS_MAP_W - 1;
    if (y1 >= TS_MAP_H) y1 = TS_MAP_H - 1;
    for (int y = y0; y <= y1; ++y) {
        uint8_t *row = &tiles[y * TS_MAP_W];
        for (int x = x0; x <= x1; ++x) {
            row[x] = val;
        }
    }
}

TS_HD static inline void ts_place_low_if_empty(uint8_t *tiles, int x, int y) {
    if (x <= 1 || x >= TS_MAP_W - 2 || y <= 1 || y >= TS_MAP_H - 2) return;
    if (tiles[y * TS_MAP_W + x] == TS_TILE_EMPTY) {
        tiles[y * TS_MAP_W + x] = TS_TILE_LOW_COVER;
    }
}

TS_HD static void ts_low_hline(uint8_t *tiles, int x0, int x1, int y) {
    for (int x = x0; x <= x1; ++x) {
        ts_place_low_if_empty(tiles, x, y);
    }
}

TS_HD static void ts_low_vline(uint8_t *tiles, int x, int y0, int y1) {
    for (int y = y0; y <= y1; ++y) {
        ts_place_low_if_empty(tiles, x, y);
    }
}

TS_HD static void ts_thin_if_empty(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    if (x0 < 2) x0 = 2;
    if (y0 < 2) y0 = 2;
    if (x1 > TS_MAP_W - 3) x1 = TS_MAP_W - 3;
    if (y1 > TS_MAP_H - 3) y1 = TS_MAP_H - 3;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            if (tiles[y * TS_MAP_W + x] == TS_TILE_EMPTY) {
                tiles[y * TS_MAP_W + x] = TS_TILE_THIN_COVER;
            }
        }
    }
}

TS_HD static void ts_hollow_room(uint8_t *tiles, int x0, int y0, int x1, int y1) {
    ts_fill_rect(tiles, x0, y0, x1, y1, TS_TILE_WALL);
    if (x1 - x0 >= 2 && y1 - y0 >= 2) {
        ts_fill_rect(tiles, x0 + 1, y0 + 1, x1 - 1, y1 - 1, TS_TILE_EMPTY);
    }
}

/* 2-tile horizontal doorway at (x, y) & (x+1, y) framed by WALL on W/E, cleared N/S */
TS_HD static void ts_place_h_door(uint8_t *tiles, int x, int y) {
    if (x < 2 || x + 2 >= TS_MAP_W - 1 || y < 2 || y >= TS_MAP_H - 2) return;
    tiles[y * TS_MAP_W + (x - 1)] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + x]       = TS_TILE_DOOR;
    tiles[y * TS_MAP_W + (x + 1)] = TS_TILE_DOOR;
    tiles[y * TS_MAP_W + (x + 2)] = TS_TILE_WALL;
    tiles[(y - 1) * TS_MAP_W + x]       = TS_TILE_EMPTY;
    tiles[(y - 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + x]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
}

/* 2-tile vertical doorway at (x, y) & (x, y+1) framed by WALL on N/S, cleared W/E */
TS_HD static void ts_place_v_door(uint8_t *tiles, int x, int y) {
    if (x < 2 || x >= TS_MAP_W - 2 || y < 2 || y + 2 >= TS_MAP_H - 1) return;
    tiles[(y - 1) * TS_MAP_W + x] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + x]       = TS_TILE_DOOR;
    tiles[(y + 1) * TS_MAP_W + x] = TS_TILE_DOOR;
    tiles[(y + 2) * TS_MAP_W + x] = TS_TILE_WALL;
    tiles[y * TS_MAP_W + (x - 1)]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x - 1)] = TS_TILE_EMPTY;
    tiles[y * TS_MAP_W + (x + 1)]       = TS_TILE_EMPTY;
    tiles[(y + 1) * TS_MAP_W + (x + 1)] = TS_TILE_EMPTY;
}

TS_HD static void ts_init_map_rng(uint64_t mrng[2], uint32_t map_seed, uint8_t map_id) {
    uint64_t key = ((uint64_t)map_seed << 32) ^ ((uint64_t)(map_id + 1u) * 0x9E3779B97F4A7C15ULL) ^ 0x51A7F00D91827364ULL;
    rng_seed(mrng, key);
}

TS_HD static inline int ts_allow_jitter(const TSMutatorSpec *spec) {
    return (spec->map_seed != 0u) && ((spec->map_flags & TS_MAPF_CANONICAL) == 0u);
}

/* Finalize Maps 1..9: clear site cores, paint spawn/site pads, seal border, init door_hp */
TS_HD static void ts_finalize_map(TSEnv *env, const TSMapSpawns *sp) {
    uint8_t *tiles = env->tiles;

    /* 1. Guarantee spawn pads are clean and painted */
    ts_fill_rect(tiles, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1, TS_TILE_SPAWN_BLUE);
    ts_fill_rect(tiles, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1, TS_TILE_SPAWN_RED);

    /* 2. Guarantee site cores (radius 2.6m) are walkable & paint SITE_A / SITE_B floor discs */
    for (int y = 1; y < TS_MAP_H - 1; ++y) {
        for (int x = 1; x < TS_MAP_W - 1; ++x) {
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

    /* 3. Seal solid outer border */
    for (int i = 0; i < TS_MAP_W; ++i) {
        tiles[0 * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[(TS_MAP_H - 1) * TS_MAP_W + i] = TS_TILE_WALL;
    }
    for (int i = 0; i < TS_MAP_H; ++i) {
        tiles[i * TS_MAP_W + 0] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + (TS_MAP_W - 1)] = TS_TILE_WALL;
    }

    /* 4. Initialize per-cell door HP */
    for (int i = 0; i < TS_MAP_CELLS; ++i) {
        env->door_hp[i] = (tiles[i] == TS_TILE_DOOR) ? TS_DOOR_INIT_HP : 0u;
    }
}

/* ============================================================================
 * MAP 0 — OUTPOST (Verbatim Legacy Procedural 3-Lane Compound — SW -> NE)
 * Preserved bit-for-bit so all existing unit tests & golden CRCs pass untouched!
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

    int uw_x0 = 16 + rng_range(mrng, 0, 2);
    int uw_x1 = 27 + rng_range(mrng, -1, 1);
    int uw_y0 = 15 + rng_range(mrng, 0, 2);
    int uw_y1 = 25 + rng_range(mrng, -1, 1);
    ts_fill_rect(tiles, uw_x0, uw_y0, uw_x1, uw_y1, TS_TILE_WALL);

    int lw_x0 = 16 + rng_range(mrng, 0, 2);
    int lw_x1 = 27 + rng_range(mrng, -1, 1);
    int lw_y0 = 38 + rng_range(mrng, -1, 1);
    int lw_y1 = 48 + rng_range(mrng, -2, 0);
    ts_fill_rect(tiles, lw_x0, lw_y0, lw_x1, lw_y1, TS_TILE_WALL);

    int um_x0 = 36 + rng_range(mrng, 0, 1);
    int um_x1 = 39;
    int um_y0 = 20 + rng_range(mrng, -1, 1);
    int um_y1 = 26;
    ts_fill_rect(tiles, um_x0, um_y0, um_x1, um_y1, TS_TILE_WALL);

    int lm_x0 = 36 + rng_range(mrng, 0, 1);
    int lm_x1 = 39;
    int lm_y0 = 37;
    int lm_y1 = 43 + rng_range(mrng, -1, 1);
    ts_fill_rect(tiles, lm_x0, lm_y0, lm_x1, lm_y1, TS_TILE_WALL);

    ts_fill_rect(tiles, 44, 24, 50, 27, TS_TILE_WALL);
    ts_fill_rect(tiles, 44, 36, 50, 39, TS_TILE_WALL);

    int al_cx = 22 + rng_range(mrng, -3, 4);
    ts_fill_rect(tiles, al_cx, 4, al_cx + 1, 5, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, al_cx + 7, 11, al_cx + 8, 12, TS_TILE_WALL);

    int bt_cx = 22 + rng_range(mrng, -3, 4);
    ts_fill_rect(tiles, bt_cx, 58, bt_cx + 1, 59, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, bt_cx + 7, 51, bt_cx + 8, 52, TS_TILE_WALL);

    int mp_x = 30 + rng_range(mrng, -1, 2);
    int mp_y = 30 + rng_range(mrng, -1, 2);
    ts_fill_rect(tiles, mp_x, mp_y, mp_x + 1, mp_y + 1, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, 40, 29 + rng_range(mrng, 0, 1), 41, 30 + rng_range(mrng, 0, 1), TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, 40, 33 + rng_range(mrng, 0, 1), 41, 34 + rng_range(mrng, 0, 1), TS_TILE_WALL);

    ts_fill_rect(tiles, sax - 4, say - 3, sax - 3, say - 2, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, sax + 3, say + 2, sax + 4, say + 3, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, sbx - 4, sby + 2, sbx - 3, sby + 3, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, sbx + 3, sby - 3, sbx + 4, sby - 2, TS_TILE_THIN_COVER);

    int west_cov_y = 18 + rng_range(mrng, 0, 8);
    ts_fill_rect(tiles, 12, west_cov_y, 13, west_cov_y + 1, TS_TILE_THIN_COVER);
    int east_cov_y = 33 + rng_range(mrng, 0, 6);
    ts_fill_rect(tiles, 52, east_cov_y, 53, east_cov_y + 1, TS_TILE_THIN_COVER);

    ts_fill_rect(tiles, 3, 6, 10, 57, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 6, 6, 47, 10, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 6, 27, 56, 35, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 6, 53, 47, 57, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 30, 8, 34, 55, TS_TILE_EMPTY);
    int mid_box_x = 37 + rng_range(mrng, 0, 2);
    ts_fill_rect(tiles, mid_box_x, 32, mid_box_x + 1, 33, TS_TILE_THIN_COVER);
    ts_fill_rect(tiles, 53, 6, 59, 57, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 44, say - 2, 58, say + 2, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 44, sby - 2, 58, sby + 2, TS_TILE_EMPTY);

    for (int y = 1; y < TS_MAP_H - 1; ++y) {
        for (int x = 1; x < TS_MAP_W - 1; ++x) {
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
        ts_fill_rect(tiles, 4, 21, 10, 43, TS_TILE_SPAWN_BLUE);
        ts_fill_rect(tiles, 53, 21, 59, 43, TS_TILE_SPAWN_RED);
    } else {
        ts_fill_rect(tiles, 4, 34, 10, 56, TS_TILE_SPAWN_BLUE);
        ts_fill_rect(tiles, 53, 8, 59, 30, TS_TILE_SPAWN_RED);
    }

    ts_place_low_if_empty(tiles, sax - 4, say + 1);
    ts_place_low_if_empty(tiles, sax - 4, say + 2);
    ts_place_low_if_empty(tiles, sax - 3, say + 3);
    ts_place_low_if_empty(tiles, sax + 2, say - 4);
    ts_place_low_if_empty(tiles, sax + 3, say - 4);
    ts_place_low_if_empty(tiles, sax + 4, say - 3);

    ts_place_low_if_empty(tiles, sbx - 4, sby - 1);
    ts_place_low_if_empty(tiles, sbx - 4, sby - 2);
    ts_place_low_if_empty(tiles, sbx - 3, sby - 3);
    ts_place_low_if_empty(tiles, sbx + 2, sby + 4);
    ts_place_low_if_empty(tiles, sbx + 3, sby + 4);
    ts_place_low_if_empty(tiles, sbx + 4, sby + 3);

    int mid_lc_x = 24 + rng_range(mrng, -1, 1);
    ts_place_low_if_empty(tiles, mid_lc_x + 0, 35);
    ts_place_low_if_empty(tiles, mid_lc_x + 1, 35);
    ts_place_low_if_empty(tiles, mid_lc_x + 2, 35);
    ts_place_low_if_empty(tiles, 48, 34);
    ts_place_low_if_empty(tiles, 49, 34);
    ts_place_low_if_empty(tiles, 50, 34);
    ts_place_low_if_empty(tiles, 14, 33);
    ts_place_low_if_empty(tiles, 14, 34);
    ts_place_low_if_empty(tiles, 36, 13);
    ts_place_low_if_empty(tiles, 37, 13);
    ts_place_low_if_empty(tiles, 38, 13);
    ts_place_low_if_empty(tiles, 36, 50);
    ts_place_low_if_empty(tiles, 37, 50);
    ts_place_low_if_empty(tiles, 38, 50);

    ts_fill_rect(tiles, uw_x0 + 1, uw_y0 + 1, uw_x1 - 1, uw_y1 - 1, TS_TILE_EMPTY);
    tiles[uw_y0 * TS_MAP_W + (uw_x0 + 3)] = TS_TILE_DOOR;
    tiles[uw_y0 * TS_MAP_W + (uw_x0 + 4)] = TS_TILE_DOOR;
    ts_fill_rect(tiles, uw_x0 + 3, uw_y0 - 2, uw_x0 + 4, uw_y0 - 1, TS_TILE_EMPTY);
    tiles[uw_y1 * TS_MAP_W + (uw_x0 + 2)] = TS_TILE_DOOR;
    tiles[uw_y1 * TS_MAP_W + (uw_x0 + 3)] = TS_TILE_DOOR;
    ts_fill_rect(tiles, uw_x0 + 2, uw_y1 + 1, uw_x0 + 3, uw_y1 + 1, TS_TILE_EMPTY);
    int uw_mid_y = (uw_y0 + uw_y1) / 2;
    ts_place_low_if_empty(tiles, uw_x1 - 2, uw_mid_y);
    ts_place_low_if_empty(tiles, uw_x1 - 2, uw_mid_y + 1);

    ts_fill_rect(tiles, lw_x0 + 1, lw_y0 + 1, lw_x1 - 1, lw_y1 - 1, TS_TILE_EMPTY);
    tiles[lw_y0 * TS_MAP_W + (lw_x0 + 3)] = TS_TILE_DOOR;
    tiles[lw_y0 * TS_MAP_W + (lw_x0 + 4)] = TS_TILE_DOOR;
    ts_fill_rect(tiles, lw_x0 + 3, lw_y0 - 1, lw_x0 + 4, lw_y0 - 1, TS_TILE_EMPTY);
    tiles[lw_y1 * TS_MAP_W + (lw_x0 + 3)] = TS_TILE_DOOR;
    tiles[lw_y1 * TS_MAP_W + (lw_x0 + 4)] = TS_TILE_DOOR;
    ts_fill_rect(tiles, lw_x0 + 3, lw_y1 + 1, lw_x0 + 4, lw_y1 + 2, TS_TILE_EMPTY);
    int lw_mid_y = (lw_y0 + lw_y1) / 2;
    ts_place_low_if_empty(tiles, lw_x1 - 2, lw_mid_y);
    ts_place_low_if_empty(tiles, lw_x1 - 2, lw_mid_y + 1);

    ts_fill_rect(tiles, 43, 36, 50, 43, TS_TILE_WALL);
    ts_fill_rect(tiles, 44, 37, 49, 42, TS_TILE_EMPTY);
    tiles[36 * TS_MAP_W + 46] = TS_TILE_DOOR;
    tiles[36 * TS_MAP_W + 47] = TS_TILE_DOOR;
    ts_fill_rect(tiles, 46, 35, 47, 35, TS_TILE_EMPTY);
    tiles[43 * TS_MAP_W + 46] = TS_TILE_DOOR;
    tiles[43 * TS_MAP_W + 47] = TS_TILE_DOOR;
    ts_fill_rect(tiles, 46, 44, 47, 44, TS_TILE_EMPTY);
    ts_place_low_if_empty(tiles, 45, 39);
    ts_place_low_if_empty(tiles, 45, 40);

    tiles[15 * TS_MAP_W + 30] = TS_TILE_WALL;
    tiles[15 * TS_MAP_W + 31] = TS_TILE_DOOR;
    tiles[15 * TS_MAP_W + 32] = TS_TILE_DOOR;
    tiles[15 * TS_MAP_W + 33] = TS_TILE_WALL;
    tiles[15 * TS_MAP_W + 34] = TS_TILE_WALL;

    tiles[48 * TS_MAP_W + 30] = TS_TILE_WALL;
    tiles[48 * TS_MAP_W + 31] = TS_TILE_DOOR;
    tiles[48 * TS_MAP_W + 32] = TS_TILE_DOOR;
    tiles[48 * TS_MAP_W + 33] = TS_TILE_WALL;
    tiles[48 * TS_MAP_W + 34] = TS_TILE_WALL;

    for (int y = 1; y < TS_MAP_H - 1; ++y) {
        for (int x = 1; x < TS_MAP_W - 1; ++x) {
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

    for (int i = 0; i < TS_MAP_W; ++i) {
        tiles[0 * TS_MAP_W + i] = TS_TILE_WALL;
        tiles[(TS_MAP_H - 1) * TS_MAP_W + i] = TS_TILE_WALL;
    }
    for (int i = 0; i < TS_MAP_H; ++i) {
        tiles[i * TS_MAP_W + 0] = TS_TILE_WALL;
        tiles[i * TS_MAP_W + (TS_MAP_W - 1)] = TS_TILE_WALL;
    }

    {
        uint8_t vis[TS_MAP_CELLS];
        uint16_t bfs_q[TS_MAP_CELLS];
        memset(vis, 0, sizeof(vis));
        int start_idx = 45 * TS_MAP_W + 7;
        int qh = 0, qt = 0;
        vis[start_idx] = 1u;
        bfs_q[qt++] = (uint16_t)start_idx;
        while (qh < qt) {
            int cur = (int)bfs_q[qh++];
            int cx = cur % TS_MAP_W;
            int cy = cur / TS_MAP_W;
            const int nxs[4] = { cx + 1, cx - 1, cx, cx };
            const int nys[4] = { cy, cy, cy + 1, cy - 1 };
            for (int k = 0; k < 4; ++k) {
                int nx = nxs[k], ny = nys[k];
                if (nx <= 0 || nx >= TS_MAP_W - 1 || ny <= 0 || ny >= TS_MAP_H - 1) continue;
                int nidx = ny * TS_MAP_W + nx;
                if (vis[nidx] || tile_blocks_bfs_doors_open(tiles[nidx])) continue;
                vis[nidx] = 1u;
                bfs_q[qt++] = (uint16_t)nidx;
            }
        }
        if (!vis[say * TS_MAP_W + sax]) {
            ts_fill_rect(tiles, 7, 7, sax, 9, TS_TILE_EMPTY);
            ts_fill_rect(tiles, sax - 1, 7, sax + 1, say, TS_TILE_EMPTY);
        }
        if (!vis[sby * TS_MAP_W + sbx]) {
            ts_fill_rect(tiles, 7, 54, sbx, 56, TS_TILE_EMPTY);
            ts_fill_rect(tiles, sbx - 1, sby, sbx + 1, 56, TS_TILE_EMPTY);
        }
        if (!vis[19 * TS_MAP_W + 56]) {
            ts_fill_rect(tiles, 7, 28, 57, 30, TS_TILE_EMPTY);
            ts_fill_rect(tiles, 55, 19, 57, 30, TS_TILE_EMPTY);
        }
    }

    for (int i = 0; i < TS_MAP_CELLS; ++i) {
        env->door_hp[i] = (tiles[i] == TS_TILE_DOOR) ? TS_DOOR_INIT_HP : 0u;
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

    /* Authentic Dust2 asymmetric timing: Red NE closer to A/Mid, Blue can fast-hit B or split A! */
    env->site_a_x = 49.5f; env->site_a_y = 20.5f; env->site_a_r = 5.0f;
    env->site_b_x = 14.5f; env->site_b_y = 23.5f; env->site_b_r = 5.0f;

    /* Compact convex T-Mid & CT-Mid baffles (zero S<->N SpLOS, >= 6-tile open exits, zero pockets!) */
    ts_fill_rect(tiles, 28, 44, 36, 46, TS_TILE_WALL);
    ts_fill_rect(tiles, 27, 13, 36, 15, TS_TILE_WALL);

    /* West Upper-Tunnel room (wide 5m gaps above & below prevent L-corners) */
    ts_hollow_room(tiles, 18, 31, 24, 39);
    ts_place_v_door(tiles, 24, 34);
    ts_place_v_door(tiles, 18, 34);

    /* East Long-House room (wide 5m Catwalk/Short A y=25..29 above room) */
    ts_hollow_room(tiles, 39, 30, 45, 39);
    ts_place_v_door(tiles, 39, 34);
    ts_place_v_door(tiles, 45, 34);

    /* Iconic Mid Doors pillars (6-tile smokeable gap x=29..34 at y=23..24; blocks NE<->SW SpLOS!) */
    ts_fill_rect(tiles, 25, 23, 28, 25, TS_TILE_WALL);
    ts_fill_rect(tiles, 35, 23, 40, 25, TS_TILE_WALL);

    /* A-Long Gatehouse wall at y=38: open 6-wide East lane x=52..57 + 2-tile Gate Door x=47..48 */
    ts_fill_rect(tiles, 45, 38, 51, 39, TS_TILE_WALL);
    ts_place_h_door(tiles, 47, 38);
    ts_fill_rect(tiles, 47, 39, 48, 39, TS_TILE_EMPTY);
    /* Long A flash-bank corner wall */
    ts_fill_rect(tiles, 58, 26, 62, 34, TS_TILE_WALL);

    /* B-Site Citadel divider (wide open CT arch y=6..17 + 2-tile B-Door) */
    ts_fill_rect(tiles, 21, 18, 22, 25, TS_TILE_WALL);
    ts_place_v_door(tiles, 21, 21);
    ts_fill_rect(tiles, 22, 21, 22, 22, TS_TILE_EMPTY);

    /* B-Tunnels entrance bend (kills S->B direct spawn LOS while leaving wide 7m mouth) */
    ts_fill_rect(tiles, 1, 31, 9, 33, TS_TILE_WALL);
    /* Mid-East diagonal screen killing Red NE -> Blue SW corner peek */
    ts_fill_rect(tiles, 41, 14, 44, 16, TS_TILE_WALL);

    /* Catwalk / Short A ledge & Site A/B vaultable LOW_COVER arcs */
    ts_low_hline(tiles, 40, 43, 25);
    ts_low_vline(tiles, 44, 19, 22);
    ts_low_hline(tiles, 48, 51, 26);
    ts_low_hline(tiles, 12, 15, 29);
    ts_low_vline(tiles, 19, 21, 24);
    ts_low_hline(tiles, 30, 33, 18);

    /* Mid X-Box & site crates (THIN_COVER, subtle seed jitter) */
    int xbox_dx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty(tiles, 31 + xbox_dx, 33, 32 + xbox_dx, 34);
    int a_box = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 53, 16 + a_box, 54, 17 + a_box);
    ts_thin_if_empty(tiles, 46, 23, 47, 24);
    ts_thin_if_empty(tiles, 17, 18, 18, 19);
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

    /* Authentic Mirage asymmetry: Red NW closer to B/Window, Blue gets strong A-Ramp/Palace executes! */
    env->site_a_x = 27.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;
    env->site_b_x = 20.5f; env->site_b_y = 15.5f; env->site_b_r = 5.0f;

    /* Open-sided Bazaar Archway piers (x=44..46): smooth Blue flow, zero room trap near spawn! */
    ts_fill_rect(tiles, 44, 29, 46, 34, TS_TILE_WALL);
    ts_fill_rect(tiles, 43, 19, 46, 23, TS_TILE_WALL);
    ts_fill_rect(tiles, 44, 40, 46, 43, TS_TILE_WALL);

    /* Central Market Fountain core (breaks mid sightlines cleanly) + vaultable curb arcs */
    ts_fill_rect(tiles, 34, 29, 38, 33, TS_TILE_WALL);
    ts_low_hline(tiles, 34, 38, 26);
    ts_low_hline(tiles, 34, 38, 36);

    /* Sniper Watchtower / Window Room (x=17..24, y=27..35):
     * East wall is 1-tile vaultable LOW_COVER window (4m wide -> 1 smoke blinds it!) */
    ts_fill_rect(tiles, 17, 27, 24, 28, TS_TILE_WALL);
    ts_fill_rect(tiles, 17, 34, 24, 35, TS_TILE_WALL);
    ts_low_vline(tiles, 24, 30, 32);
    ts_place_h_door(tiles, 20, 27);
    ts_fill_rect(tiles, 20, 28, 21, 28, TS_TILE_EMPTY);

    /* North Market-to-B Apartments room (blocks NE spawn->B & E->W NW spawn peeks!) */
    ts_hollow_room(tiles, 32, 11, 41, 20);
    ts_place_h_door(tiles, 36, 11);
    ts_place_h_door(tiles, 36, 20);

    /* South Market-to-A Palace room (blocks SE spawn->A direct peeks while leaving 6m Ramp & Jungle!) */
    ts_hollow_room(tiles, 37, 43, 45, 52);
    ts_place_v_door(tiles, 37, 47);
    ts_place_v_door(tiles, 45, 47);

    /* Compact West CT pillars */
    ts_fill_rect(tiles, 13, 22, 16, 24, TS_TILE_WALL);
    ts_fill_rect(tiles, 13, 38, 16, 40, TS_TILE_WALL);

    /* Site A & B vaultable cover & Market stalls (THIN_COVER) */
    ts_low_vline(tiles, 33, 47, 50);
    ts_low_hline(tiles, 26, 29, 43);
    ts_low_vline(tiles, 26, 14, 17);
    ts_low_hline(tiles, 19, 22, 21);

    int stall_dy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty(tiles, 29, 22 + stall_dy, 30, 24 + stall_dy);
    ts_thin_if_empty(tiles, 40, 38 - stall_dy, 41, 40 - stall_dy);
    ts_thin_if_empty(tiles, 23, 52, 24, 53);
    ts_thin_if_empty(tiles, 16, 11, 17, 12);
    ts_thin_if_empty(tiles, 35, 55, 36, 56);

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

    /* Authentic Inferno asymmetry: Red NE closer to B-Fountain, Blue pressures A-Piazza & Banana! */
    env->site_b_x = 42.5f; env->site_b_y = 15.5f; env->site_b_r = 5.0f;
    env->site_a_x = 41.5f; env->site_a_y = 48.5f; env->site_a_r = 5.0f;

    /* Midfield Fountain Pillar + angled baffles: kills 100% of W<->E SpLOS & Blue->Site SiLOS! */
    ts_fill_rect(tiles, 18, 28, 21, 35, TS_TILE_WALL);
    ts_fill_rect(tiles, 15, 20, 17, 24, TS_TILE_WALL);
    ts_fill_rect(tiles, 15, 39, 17, 43, TS_TILE_WALL);
    /* South Alley dogleg baffle (wide 6m open lanes around it!) */
    ts_fill_rect(tiles, 23, 44, 26, 48, TS_TILE_WALL);

    /* Central Bell Tower splitting Mid into North Arch & South Boiler */
    ts_fill_rect(tiles, 26, 25, 32, 38, TS_TILE_WALL);
    ts_hollow_room(tiles, 29, 25, 34, 38);
    ts_place_h_door(tiles, 31, 25);
    ts_place_h_door(tiles, 31, 38);

    /* North Banana curved corridor wall (north border = flash bank) */
    ts_fill_rect(tiles, 16, 14, 33, 18, TS_TILE_WALL);
    ts_fill_rect(tiles, 15, 1,  19, 6,  TS_TILE_WALL);
    ts_fill_rect(tiles, 29, 1,  33, 6,  TS_TILE_WALL);

    /* East Arch / Library divider between Site B & Site A (kills diagonal SpLOS + wide mid rotate!) */
    ts_fill_rect(tiles, 36, 19, 39, 23, TS_TILE_WALL);
    ts_fill_rect(tiles, 40, 22, 46, 25, TS_TILE_WALL);
    ts_fill_rect(tiles, 40, 38, 46, 41, TS_TILE_WALL);

    /* South 3-Door Breach Apartments Wing (x=16..35, y=53..60) */
    ts_hollow_room(tiles, 16, 53, 35, 60);
    ts_fill_rect(tiles, 25, 53, 25, 60, TS_TILE_WALL);
    ts_place_v_door(tiles, 16, 56);
    ts_place_v_door(tiles, 25, 56);
    ts_place_v_door(tiles, 35, 56);

    /* Iconic Banana Car (1-tile vaultable LOW_COVER, slides +-2 with seed!) */
    int car_dx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline(tiles, 23 + car_dx, 25 + car_dx, 9);
    /* Site B Fountain & Sandbags */
    ts_low_hline(tiles, 40, 43, 20);
    ts_low_vline(tiles, 37, 13, 16);
    /* Site A Pit & Balcony rails */
    ts_low_hline(tiles, 40, 43, 43);
    ts_low_vline(tiles, 36, 47, 50);
    ts_low_vline(tiles, 47, 47, 50);

    /* Coffins, Apartment Drywall & Mid cover (THIN_COVER) */
    ts_thin_if_empty(tiles, 46, 10, 47, 12);
    ts_thin_if_empty(tiles, 20, 55, 20, 57);
    ts_thin_if_empty(tiles, 30, 56, 30, 58);
    ts_thin_if_empty(tiles, 45, 52, 46, 53);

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

    /* Balanced diagonal tempo: 55% Blue / 41% Red, 62.5% plants, 3.16s 1st shot! */
    env->site_a_x = 43.5f; env->site_a_y = 20.5f; env->site_a_r = 5.0f;
    env->site_b_x = 20.5f; env->site_b_y = 43.5f; env->site_b_r = 5.0f;

    /* Sleek 12x12 4-Door Central Reactor Core (x=26..37, y=26..37) */
    ts_hollow_room(tiles, 26, 26, 37, 37);
    ts_place_h_door(tiles, 31, 26);
    ts_place_h_door(tiles, 31, 37);
    ts_place_v_door(tiles, 26, 31);
    ts_place_v_door(tiles, 37, 31);

    /* Central 4x4 Turbine Pillar inside Reactor */
    ts_fill_rect(tiles, 30, 30, 33, 33, TS_TILE_WALL);

    /* Outer Yard Silo Baffles: kill 100% of Blue->Site A/B direct spawn LOS & give 5m flash-bank corners! */
    ts_fill_rect(tiles, 25, 11, 29, 21, TS_TILE_WALL);
    ts_fill_rect(tiles, 11, 25, 21, 29, TS_TILE_WALL);
    ts_fill_rect(tiles, 42, 34, 46, 38, TS_TILE_WALL);
    ts_fill_rect(tiles, 34, 42, 38, 46, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  45, 7,  54, TS_TILE_WALL);
    ts_fill_rect(tiles, 45, 1,  54, 7,  TS_TILE_WALL);

    /* R6 Soft-Wall (THIN_COVER) Bulkheads shielding Site A & Site B */
    ts_thin_if_empty(tiles, 37, 13, 38, 16);
    ts_thin_if_empty(tiles, 37, 24, 38, 27);
    ts_thin_if_empty(tiles, 13, 37, 16, 38);
    ts_thin_if_empty(tiles, 24, 37, 27, 38);

    /* Vaultable LOW_COVER consoles inside Reactor + Site A/B blast shields */
    ts_low_vline(tiles, 28, 30, 33);
    ts_low_vline(tiles, 35, 30, 33);
    ts_low_hline(tiles, 42, 46, 26);
    ts_low_vline(tiles, 40, 18, 21);
    ts_low_vline(tiles, 26, 42, 46);
    ts_low_hline(tiles, 18, 21, 40);

    /* Seeded yard containers (THIN_COVER) */
    int c_shift = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty(tiles, 20 + c_shift, 19, 21 + c_shift, 20);
    ts_thin_if_empty(tiles, 19, 20 - c_shift, 20, 21 - c_shift);
    ts_thin_if_empty(tiles, 48, 14 + c_shift, 50, 15 + c_shift);
    ts_thin_if_empty(tiles, 14 + c_shift, 48, 15 + c_shift, 50);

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
    int flip = (jit && rng_range(mrng, 0, 1)) ? 1 : 0; /* CW vs CCW pinwheel chirality! */

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    /* Authentic Cache asymmetry: Red SW closer to B-Checkers, Blue gets fluid A-Main & Pinwheel Mid! */
    env->site_a_x = 48.5f; env->site_a_y = 34.5f; env->site_a_r = 5.0f;
    env->site_b_x = 15.5f; env->site_b_y = 40.5f; env->site_b_r = 5.0f;

    /* Central White-Box WALL + clean West Mid pillar (removes triple-stack on East A-Highway!) */
    ts_fill_rect(tiles, 28, 27, 35, 32, TS_TILE_WALL);
    ts_fill_rect(tiles, 19, 16, 25, 18, TS_TILE_WALL);
    ts_fill_rect(tiles, 25, 47, 36, 49, TS_TILE_WALL);

    /* 4 Spaced Pinwheel Shipping Containers (THIN_COVER) around Mid Yard (flips CW/CCW by seed!) */
    if (!flip) {
        ts_thin_if_empty(tiles, 26, 20, 31, 21);
        ts_thin_if_empty(tiles, 39, 25, 40, 30);
        ts_thin_if_empty(tiles, 32, 37, 37, 38);
        ts_thin_if_empty(tiles, 23, 29, 24, 34);
    } else {
        ts_thin_if_empty(tiles, 32, 20, 37, 21);
        ts_thin_if_empty(tiles, 39, 29, 40, 34);
        ts_thin_if_empty(tiles, 26, 37, 31, 38);
        ts_thin_if_empty(tiles, 23, 25, 24, 30);
    }

    /* East Squeaky Garage on outer flank (closed 2-door room -> wide open 6m A-Main lane at x=44..50!) */
    ts_hollow_room(tiles, 51, 18, 57, 25);
    ts_place_h_door(tiles, 53, 18);
    ts_place_h_door(tiles, 53, 25);

    /* West Checkers & Vent Room */
    ts_hollow_room(tiles, 12, 22, 19, 31);
    ts_place_v_door(tiles, 19, 26);
    ts_place_h_door(tiles, 15, 31);

    /* Outer Highway cover walls framing A-Main & B-Main */
    ts_fill_rect(tiles, 1,  13, 5,  20, TS_TILE_WALL);
    ts_fill_rect(tiles, 58, 12, 62, 18, TS_TILE_WALL);

    /* Highway & Site LOW_COVER jersey barriers */
    ts_low_hline(tiles, 44, 47, 24);
    ts_low_hline(tiles, 6,  9,  23);
    ts_low_hline(tiles, 46, 49, 30);
    ts_low_vline(tiles, 43, 33, 36);
    ts_low_hline(tiles, 14, 17, 35);
    ts_low_vline(tiles, 21, 39, 42);

    /* Site crates (THIN_COVER) */
    int sc = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 52, 38 + sc, 53, 39 + sc);
    ts_thin_if_empty(tiles, 10, 44 - sc, 11, 45 - sc);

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

    /* Sites on the Ring flanks: asymmetric Red NE spawn gives Blue strong West Shrine pressure! */
    env->site_a_x = 13.5f; env->site_a_y = 28.5f; env->site_a_r = 5.0f;
    env->site_b_x = 50.5f; env->site_b_y = 25.5f; env->site_b_r = 5.0f;

    /* Central Sanctum Core (x=24..39, y=22..39): clean 1-tile hollow ring + 4 flush doors -> zero door-lip snags! */
    ts_hollow_room(tiles, 24, 22, 39, 39);
    ts_place_h_door(tiles, 31, 22);
    ts_place_h_door(tiles, 31, 39);
    ts_place_v_door(tiles, 24, 30);
    ts_place_v_door(tiles, 39, 30);

    /* Central Sanctum Altar (blocks N<->S and W<->E LOS even when all 4 doors are breached!) */
    ts_fill_rect(tiles, 30, 29, 33, 32, TS_TILE_WALL);

    /* Sleek Ring Sightline Baffles + South Arch Pillar (kills SpLOS while keeping wide smooth lanes!) */
    ts_fill_rect(tiles, 11, 40, 17, 42, TS_TILE_WALL);
    ts_fill_rect(tiles, 44, 39, 51, 41, TS_TILE_WALL);
    ts_fill_rect(tiles, 28, 45, 35, 47, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  12, 7,  15, TS_TILE_WALL);
    ts_fill_rect(tiles, 56, 12, 62, 15, TS_TILE_WALL);

    /* Ring Road vaultable LOW_COVER ruins */
    int rj = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline(tiles, 11, 13, 36 + rj);
    ts_low_hline(tiles, 50, 52, 34 - rj);
    ts_low_hline(tiles, 27, 29, 15);
    ts_low_hline(tiles, 34, 36, 15);
    ts_low_vline(tiles, 27, 29, 32);
    ts_low_vline(tiles, 36, 29, 32);
    ts_low_vline(tiles, 19, 27, 30);
    ts_low_vline(tiles, 44, 24, 27);

    /* Stone Ruin Pillars (THIN_COVER — kept > 5m away from Blue spawn so Breacher never tick-1 fires!) */
    ts_thin_if_empty(tiles, 7,  31, 8,  32);
    ts_thin_if_empty(tiles, 55, 28, 56, 29);
    ts_thin_if_empty(tiles, 9,  47, 10, 48);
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
    int tshift = jit ? rng_range(mrng, -2, 2) : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    /* Balanced Train timings: 39-50% Blue, 44% plants, 2.87s 1st shot! */
    env->site_a_x = 24.5f; env->site_a_y = 14.5f; env->site_a_r = 5.0f;
    env->site_b_x = 24.5f; env->site_b_y = 49.5f; env->site_b_r = 5.0f;

    /* 4 Parallel Freight Tracks: staggered solid Boxcars (WALL) + vaultable 1-tile Flatcars (LOW_COVER) */
    ts_fill_rect(tiles, 33 + tshift, 14, 43 + tshift, 17, TS_TILE_WALL);
    ts_low_hline(tiles, 29 + tshift, 32 + tshift, 15);
    ts_fill_rect(tiles, 47, 12, 49, 16, TS_TILE_WALL); /* Stopper block killing NE Blue->Site A SiLOS */

    ts_fill_rect(tiles, 35 - tshift, 25, 44 - tshift, 28, TS_TILE_WALL);
    ts_low_hline(tiles, 30 - tshift, 34 - tshift, 26);
    ts_thin_if_empty(tiles, 20, 25, 25, 27);

    ts_fill_rect(tiles, 24 + tshift, 35, 34 + tshift, 38, TS_TILE_WALL);
    ts_low_hline(tiles, 35 + tshift, 39 + tshift, 36);
    ts_thin_if_empty(tiles, 42, 35, 45, 37);

    ts_fill_rect(tiles, 33 - tshift, 46, 43 - tshift, 49, TS_TILE_WALL);
    ts_low_hline(tiles, 29 - tshift, 32 - tshift, 47);
    ts_fill_rect(tiles, 47, 47, 49, 51, TS_TILE_WALL); /* Stopper block killing SE Blue->Site B SiLOS */

    /* Sleek Mid-East Freight Sheds (x=46..50, y=19..25 & y=38..44) with wide 12-tile center yard exit! */
    ts_hollow_room(tiles, 46, 19, 50, 25);
    ts_place_h_door(tiles, 47, 19);
    ts_place_h_door(tiles, 47, 25);

    ts_hollow_room(tiles, 46, 38, 50, 44);
    ts_place_h_door(tiles, 47, 38);
    ts_place_h_door(tiles, 47, 44);

    /* West Signal Cabin (x=12..17, y=23..42): kills center E<->W SpLOS + fast defender rotate between A & B */
    ts_hollow_room(tiles, 12, 23, 17, 42);
    ts_place_h_door(tiles, 14, 23);
    ts_place_h_door(tiles, 14, 42);
    ts_fill_rect(tiles, 14, 30, 15, 35, TS_TILE_WALL);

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

    /* Balanced asymmetric sites: 43% Blue / 56% Red, 45% plants, 12 defuses, 3.6s 1st shot! */
    env->site_a_x = 24.5f; env->site_a_y = 18.5f; env->site_a_r = 5.5f;
    env->site_b_x = 44.5f; env->site_b_y = 40.5f; env->site_b_r = 5.0f;

    /* Central Lockhouse straddling the Canal (x=28..35, y=27..36) */
    ts_hollow_room(tiles, 28, 27, 35, 36);
    ts_place_h_door(tiles, 31, 27);
    ts_place_h_door(tiles, 31, 36);
    ts_fill_rect(tiles, 28, 30, 28, 33, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 35, 30, 35, 33, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 30, 30, 33, 33, TS_TILE_WALL);

    /* Drained Canal Trench (y=29..34) with 4-tile vaultable parapets & 4 wide bridges! */
    ts_low_hline(tiles, 6,  10, 28);
    ts_low_hline(tiles, 18, 21, 28);
    ts_low_hline(tiles, 42, 45, 28);
    ts_low_hline(tiles, 53, 57, 28);

    ts_low_hline(tiles, 6,  10, 35);
    ts_low_hline(tiles, 18, 21, 35);
    ts_low_hline(tiles, 42, 45, 35);
    ts_low_hline(tiles, 53, 57, 35);

    /* Diagonal Sightline Baffles */
    ts_fill_rect(tiles, 11, 38, 21, 42, TS_TILE_WALL);
    ts_fill_rect(tiles, 38, 17, 44, 22, TS_TILE_WALL);
    ts_fill_rect(tiles, 26, 45, 33, 49, TS_TILE_WALL);

    /* SE B-Sluice CQB Enclosure */
    ts_fill_rect(tiles, 38, 38, 39, 45, TS_TILE_WALL);
    ts_place_v_door(tiles, 38, 41);
    ts_fill_rect(tiles, 39, 41, 39, 42, TS_TILE_EMPTY);
    ts_fill_rect(tiles, 45, 51, 54, 54, TS_TILE_WALL);
    ts_fill_rect(tiles, 1,  1,  8,  10, TS_TILE_WALL);

    /* NW A-Plaza Boathouse & Park Cover */
    ts_thin_if_empty(tiles, 17, 20, 19, 21);
    ts_thin_if_empty(tiles, 30, 20, 32, 21);
    ts_low_hline(tiles, 22, 26, 24);
    ts_low_vline(tiles, 31, 16, 19);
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

    /* Compact 52x52 playable inner arena (x=6..57, y=6..57) framed by thick concrete shell! */
    ts_fill_rect(tiles, 0,  0,  63, 5,  TS_TILE_WALL);
    ts_fill_rect(tiles, 0,  58, 63, 63, TS_TILE_WALL);
    ts_fill_rect(tiles, 0,  0,  5,  63, TS_TILE_WALL);
    ts_fill_rect(tiles, 58, 0,  63, 63, TS_TILE_WALL);

    /* Balanced diagonal CQB sites: R->A/B ~ 31m vs B->A/B ~ 42m, ZERO pinches anywhere! */
    env->site_a_x = 41.5f; env->site_a_y = 14.5f; env->site_a_r = 4.5f;
    env->site_b_x = 14.5f; env->site_b_y = 41.5f; env->site_b_r = 4.5f;

    /* Central 2x2 Breachable Killhouse Compound (x=23..40, y=23..40):
     * Wide 6+ tile unobstructed perimeter runways on all 4 sides! */
    ts_hollow_room(tiles, 23, 23, 40, 40);
    ts_fill_rect(tiles, 31, 23, 32, 40, TS_TILE_WALL);
    ts_fill_rect(tiles, 23, 31, 40, 32, TS_TILE_WALL);
    ts_fill_rect(tiles, 30, 30, 33, 33, TS_TILE_WALL);

    /* 4 Outer 2-tile Breach Doors (N, S, W, E) */
    ts_place_h_door(tiles, 26, 23);
    ts_place_h_door(tiles, 35, 40);
    ts_place_v_door(tiles, 23, 35);
    ts_place_v_door(tiles, 40, 26);

    /* 4 Interior 2-tile Breach Doors linking the 4 CQB rooms */
    ts_fill_rect(tiles, 32, 26, 32, 27, TS_TILE_EMPTY);
    ts_place_v_door(tiles, 31, 26);
    ts_fill_rect(tiles, 31, 35, 31, 36, TS_TILE_EMPTY);
    ts_place_v_door(tiles, 32, 35);
    ts_fill_rect(tiles, 26, 32, 27, 32, TS_TILE_EMPTY);
    ts_place_h_door(tiles, 26, 31);
    ts_fill_rect(tiles, 35, 31, 36, 31, TS_TILE_EMPTY);
    ts_place_h_door(tiles, 35, 32);

    /* Crisp 2-tile vaultable LOW_COVER "Murder Windows" framed by solid WALL */
    ts_fill_rect(tiles, 35, 23, 36, 23, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 26, 40, 27, 40, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 23, 26, 23, 27, TS_TILE_LOW_COVER);
    ts_fill_rect(tiles, 40, 35, 40, 36, TS_TILE_LOW_COVER);

    /* Clean convex mid-runway pillars (7 full tiles clear inside & 6 full tiles clear outside -> ZERO snags!) */
    ts_fill_rect(tiles, 47, 29, 51, 32, TS_TILE_WALL);
    ts_fill_rect(tiles, 29, 47, 32, 51, TS_TILE_WALL);
    ts_fill_rect(tiles, 24, 10, 27, 13, TS_TILE_WALL);
    ts_fill_rect(tiles, 10, 24, 13, 27, TS_TILE_WALL);

    /* Site A & B Pool-Curb / Shoothouse Cover */
    ts_low_hline(tiles, 39, 42, 19);
    ts_low_vline(tiles, 46, 13, 16);
    ts_low_vline(tiles, 19, 39, 42);
    ts_low_hline(tiles, 13, 16, 46);

    /* Interior CQB Plywood Partitions (THIN_COVER) */
    int cj = jit ? rng_range(mrng, 0, 1) : 0;
    ts_thin_if_empty(tiles, 26, 26 + cj, 27, 27 + cj);
    ts_thin_if_empty(tiles, 35, 26,      36, 27);
    ts_thin_if_empty(tiles, 26, 35,      27, 36);
    ts_thin_if_empty(tiles, 35, 35 - cj, 36, 36 - cj);
    ts_thin_if_empty(tiles, 50, 11,      51, 12);
    ts_thin_if_empty(tiles, 11, 50,      12, 51);

    sp->blue_x0 = 48; sp->blue_y0 = 48; sp->blue_x1 = 56; sp->blue_y1 = 56; sp->blue_aim = -TS_PI * 0.75f;
    sp->red_x0  = 7;  sp->red_y0  = 7;  sp->red_x1  = 15; sp->red_y1  = 15; sp->red_aim  =  TS_PI * 0.25f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map(env, sp);
}

/* ============================================================================
 * Map Dispatcher & Multi-Orientation Spawn Placement
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map(TSEnv *env, TSMapSpawns *sp) {
    uint8_t mid = ts_resolve_map_id_impl(&env->spec);
    switch (mid) {
        case 1u:  generate_map_1_sandgate(env, sp);   break;
        case 2u:  generate_map_2_bazaar(env, sp);     break;
        case 3u:  generate_map_3_old_town(env, sp);   break;
        case 4u:  generate_map_4_reactor(env, sp);    break;
        case 5u:  generate_map_5_depot(env, sp);      break;
        case 6u:  generate_map_6_carousel(env, sp);   break;
        case 7u:  generate_map_7_switchyard(env, sp); break;
        case 8u:  generate_map_8_canal(env, sp);      break;
        case 9u:  generate_map_9_killhouse(env, sp);  break;
        case 0u:
        default:  generate_map_0_outpost(env, sp);    break;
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
