#ifndef TACTISWARM_MAPS_PROC_H
#define TACTISWARM_MAPS_PROC_H

/* ============================================================================
 * TactiSwarm 2D — Procedural Multi-Archetype Topology Generator (Opt-In)
 *
 * Activated strictly when (env->spec.map_flags & TS_MAPF_PROC_TOPOLOGY) != 0u.
 * Leaves all authored maps 0..19 and custom maps untouched when the flag is 0.
 * Never inspects or copies any held-out layout ({1, 3, 8, 17, 18, 19, 20}).
 *
 * Eight deterministic, O(1)-stack, multi-scale (dim in {64, 96, 112, 128})
 * tactical archetypes driven solely by env->spec.map_seed and map_id
 * (24 buckets: arch0..3 at 4.2% each [16.7% total], arch4 at 20.8%,
 *  arch5 at 12.5%, arch6 at 20.8%, arch7 at 29.2%):
 *   0: Compound & Breachable Side Rooms (central spine + T/L wings + 2-door rooms)
 *   1: U-Pocket Courtyard & Flanking Rooms (concave detour baffles + 2-door flank rooms)
 *   2: Partitioned Multi-Room Building (3x3 / 4x3 interior CQB grid + archways + doors)
 *   3: Zig-Zag Switchback Complex (offset lane baffles forcing perpendicular detours)
 *   4: Carved Dense Blocks (solid perimeter-carved mass + 3-5m alleys + alcoves + doors)
 *   5: Colonnade & Wall-Attached Cover (staggered 1x1/2x2 pillars + wall-attached cover)
 *   6: Border-Pocket & Tight Corridors (3-wall border-pushed site alcoves, 3-tile
 *      multi-bend corridors, split-throat spawn baffles & 1-tile door partitions)
 *   7: High-Detour Pocket Labyrinth (long 20-30m continuous barrier walls, 3-wall
 *      border & 4-wall interior site pockets with interior cover pillars, 3-4 tile
 *      multi-bend corridors, and 2-3 framed breachable doors)
 *
 * Structural invariants:
 *   - By construction: sealed outer border [0..dim-1] & solid padding outside dim,
 *     zero tick-0 spawn-to-spawn LOS even with all doors open, 2-tile framed doors
 *     in 1-tile-thick spans with >= 3 empty tiles on both perpendicular sides,
 *     3-tile EMPTY halo around every freestanding LOW_COVER / THIN_COVER strip,
 *     spawn pads >= 90 tiles per team (12v12), and exact CPU / CUDA determinism
 *     (no heap, small bounded stack arrays, TS_NOINLINE per archetype for ptxas).
 *   - Empirically verified across 256+ tested layouts (64+ seeds x 4 dims): zero
 *     1-tile / 2-tile / diagonal / 3x2 / 2x3 staggered pinches, doors-closed
 *     reachability, >= 2 distinct closed-door retake portals per site, and
 *     spawn-to-site BFS <= 240. (TS_RULE_BALANCED_SPAWNS is unused here.)
 *
 * Included by sim/tactiswarm_maps.h before generate_map().
 * ============================================================================ */

TS_HD static inline int ts_proc_clamp(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

TS_HD static inline int ts_proc_rect_all_empty(
    const uint8_t *tiles, int dim, int x0, int y0, int x1, int y1
) {
    if (x0 < 1 || y0 < 1 || x1 > dim - 2 || y1 > dim - 2) return 0;
    for (int y = y0; y <= y1; ++y) {
        const uint8_t *row = &tiles[y * TS_MAP_W];
        for (int x = x0; x <= x1; ++x) {
            if (row[x] != TS_TILE_EMPTY) return 0;
        }
    }
    return 1;
}

/* Check whether a 1-tile-thick horizontal wall can hold a clean 2-tile door at
 * (x, y) & (x+1, y) with framing WALLs at x-1 and x+2 and 3 empty rows N/S. */
TS_HD static inline int ts_proc_can_place_h_door(const uint8_t *tiles, int dim, int x, int y) {
    if (x < 3 || x + 3 >= dim - 1 || y < 4 || y >= dim - 4) return 0;
    if (tiles[y * TS_MAP_W + (x - 1)] != TS_TILE_WALL) return 0;
    if (tiles[y * TS_MAP_W + x]       != TS_TILE_WALL) return 0;
    if (tiles[y * TS_MAP_W + (x + 1)] != TS_TILE_WALL) return 0;
    if (tiles[y * TS_MAP_W + (x + 2)] != TS_TILE_WALL) return 0;
    for (int dy = 1; dy <= 3; ++dy) {
        for (int dx = -2; dx <= 3; ++dx) {
            if (tiles[(y - dy) * TS_MAP_W + (x + dx)] != TS_TILE_EMPTY) return 0;
            if (tiles[(y + dy) * TS_MAP_W + (x + dx)] != TS_TILE_EMPTY) return 0;
        }
    }
    return 1;
}

/* Check whether a 1-tile-thick vertical wall can hold a clean 2-tile door at
 * (x, y) & (x, y+1) with framing WALLs at y-1 and y+2 and 3 empty cols W/E. */
TS_HD static inline int ts_proc_can_place_v_door(const uint8_t *tiles, int dim, int x, int y) {
    if (x < 4 || x >= dim - 4 || y < 3 || y + 3 >= dim - 1) return 0;
    if (tiles[(y - 1) * TS_MAP_W + x] != TS_TILE_WALL) return 0;
    if (tiles[y * TS_MAP_W + x]       != TS_TILE_WALL) return 0;
    if (tiles[(y + 1) * TS_MAP_W + x] != TS_TILE_WALL) return 0;
    if (tiles[(y + 2) * TS_MAP_W + x] != TS_TILE_WALL) return 0;
    for (int dx = 1; dx <= 3; ++dx) {
        for (int dy = -2; dy <= 3; ++dy) {
            if (tiles[(y + dy) * TS_MAP_W + (x - dx)] != TS_TILE_EMPTY) return 0;
            if (tiles[(y + dy) * TS_MAP_W + (x + dx)] != TS_TILE_EMPTY) return 0;
        }
    }
    return 1;
}

/* Reserve check: keep spawn pads (padded) and site zones (site_r + site_pad, or
 * core_r=3 when site_core_only=1) unobstructed. */
TS_HD static inline int ts_proc_clear_of_zones_ex(
    const TSEnv *env, const TSMapSpawns *sp,
    int x0, int y0, int x1, int y1, int spawn_pad, int site_radius_pad, int site_core_only
) {
    int bx0 = sp->blue_x0 - spawn_pad, by0 = sp->blue_y0 - spawn_pad;
    int bx1 = sp->blue_x1 + spawn_pad, by1 = sp->blue_y1 + spawn_pad;
    if (!(x1 < bx0 || x0 > bx1 || y1 < by0 || y0 > by1)) return 0;
    int rx0 = sp->red_x0 - spawn_pad, ry0 = sp->red_y0 - spawn_pad;
    int rx1 = sp->red_x1 + spawn_pad, ry1 = sp->red_y1 + spawn_pad;
    if (!(x1 < rx0 || x0 > rx1 || y1 < ry0 || y0 > ry1)) return 0;
    int sar = (site_core_only ? 3 : (int)env->site_a_r) + site_radius_pad;
    int ax = (int)env->site_a_x, ay = (int)env->site_a_y;
    if (!(x1 < ax - sar || x0 > ax + sar || y1 < ay - sar || y0 > ay + sar)) return 0;
    int sbr = (site_core_only ? 3 : (int)env->site_b_r) + site_radius_pad;
    int bx = (int)env->site_b_x, by = (int)env->site_b_y;
    if (!(x1 < bx - sbr || x0 > bx + sbr || y1 < by - sbr || y0 > by + sbr)) return 0;
    return 1;
}

TS_HD static inline int ts_proc_clear_of_zones(
    const TSEnv *env, const TSMapSpawns *sp, int x0, int y0, int x1, int y1, int pad
) {
    return ts_proc_clear_of_zones_ex(env, sp, x0, y0, x1, y1, pad, pad, 0);
}

/* Place a horizontal 1-tile-thick LOW_COVER strip only if a 3-tile halo is EMPTY.
 * Uses site core clearance (r=3) so perimeter cover strips at +-4..5 tiles sit on
 * the outer site ring without blocking the cleared r=2.6m plant/defuse core. */
TS_HD static int ts_proc_safe_low_h(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int x1, int y
) {
    if (x0 > x1) return 0;
    if (x0 < 4 || x1 > dim - 5 || y < 4 || y > dim - 5) return 0;
    if (!ts_proc_clear_of_zones_ex(env, sp, x0, y, x1, y, 1, 0, 1)) return 0;
    if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y - 3, x1 + 3, y + 3)) return 0;
    for (int x = x0; x <= x1; ++x) tiles[y * TS_MAP_W + x] = TS_TILE_LOW_COVER;
    return 1;
}

/* Place a vertical 1-tile-thick LOW_COVER strip only if a 3-tile halo is EMPTY. */
TS_HD static int ts_proc_safe_low_v(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x, int y0, int y1
) {
    if (y0 > y1) return 0;
    if (x < 4 || x > dim - 5 || y0 < 4 || y1 > dim - 5) return 0;
    if (!ts_proc_clear_of_zones_ex(env, sp, x, y0, x, y1, 1, 0, 1)) return 0;
    if (!ts_proc_rect_all_empty(tiles, dim, x - 3, y0 - 3, x + 3, y1 + 3)) return 0;
    for (int y = y0; y <= y1; ++y) tiles[y * TS_MAP_W + x] = TS_TILE_LOW_COVER;
    return 1;
}

/* Place a 2x2+ THIN_COVER crate strictly inside a 3-tile EMPTY halo. */
TS_HD static int ts_proc_safe_crate(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int y0, int x1, int y1
) {
    if (x0 < 4 || y0 < 4 || x1 > dim - 5 || y1 > dim - 5 || x0 > x1 || y0 > y1) return 0;
    if (!ts_proc_clear_of_zones(env, sp, x0, y0, x1, y1, 2)) return 0;
    if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0 - 3, x1 + 3, y1 + 3)) return 0;
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, TS_TILE_THIN_COVER);
    return 1;
}

/* Place a solid WALL block strictly inside a 3-tile EMPTY halo. */
TS_HD static int ts_proc_safe_wall_ex(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int y0, int x1, int y1, int spawn_pad, int site_pad
) {
    if (x0 < 4 || y0 < 4 || x1 > dim - 5 || y1 > dim - 5 || x0 > x1 || y0 > y1) return 0;
    if (!ts_proc_clear_of_zones_ex(env, sp, x0, y0, x1, y1, spawn_pad, site_pad, 0)) return 0;
    if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0 - 3, x1 + 3, y1 + 3)) return 0;
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, TS_TILE_WALL);
    return 1;
}

TS_HD static int ts_proc_safe_wall(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int y0, int x1, int y1, int zone_pad
) {
    return ts_proc_safe_wall_ex(tiles, env, sp, dim, x0, y0, x1, y1, zone_pad, zone_pad);
}

/* Place a freestanding hollow tactical room (1-tile-thick walls) with 2 opposite
 * doors (door_axis=0: N/S, door_axis=1: E/W) only when a 3-tile halo is EMPTY. */
TS_HD static int ts_proc_safe_door_room(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int y0, int x1, int y1, int door_axis, uint64_t mrng[2]
) {
    if (x1 - x0 < 7 || y1 - y0 < 7) return 0;
    if (x0 < 4 || y0 < 4 || x1 > dim - 5 || y1 > dim - 5) return 0;
    if (!ts_proc_clear_of_zones(env, sp, x0, y0, x1, y1, 2)) return 0;
    if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0 - 3, x1 + 3, y1 + 3)) return 0;
    /* Pick axis whose interior span clears the +-2..+3 door corner margin (span >= 9). */
    if (door_axis == 0 && (x1 - x0 < 9) && (y1 - y0 >= 9)) door_axis = 1;
    if (door_axis == 1 && (y1 - y0 < 9) && (x1 - x0 >= 9)) door_axis = 0;
    ts_hollow_room_dim(tiles, dim, x0, y0, x1, y1);
    if (door_axis == 0) {
        int lo = (x1 - x0 >= 9) ? (x0 + 3) : (x0 + 2);
        int hi = (x1 - x0 >= 9) ? (x1 - 4) : (x1 - 3);
        if (hi >= lo) {
            int dx_n = rng_range(mrng, lo, hi);
            int dx_s = rng_range(mrng, lo, hi);
            if (ts_proc_can_place_h_door(tiles, dim, dx_n, y0)) ts_place_h_door_dim(tiles, dim, dx_n, y0);
            if (ts_proc_can_place_h_door(tiles, dim, dx_s, y1)) ts_place_h_door_dim(tiles, dim, dx_s, y1);
        }
    } else {
        int lo = (y1 - y0 >= 9) ? (y0 + 3) : (y0 + 2);
        int hi = (y1 - y0 >= 9) ? (y1 - 4) : (y1 - 3);
        if (hi >= lo) {
            int dy_w = rng_range(mrng, lo, hi);
            int dy_e = rng_range(mrng, lo, hi);
            if (ts_proc_can_place_v_door(tiles, dim, x0, dy_w)) ts_place_v_door_dim(tiles, dim, x0, dy_w);
            if (ts_proc_can_place_v_door(tiles, dim, x1, dy_e)) ts_place_v_door_dim(tiles, dim, x1, dy_e);
        }
    }
    return 1;
}

/* Compute exact Y-interval [out_ylo, out_yhi] covered by all straight corner rays
 * between blue spawn [bx0..bx1+1, by0..by1+1] and red spawn [rx0..rx1+1, ry0..ry1+1]
 * across the vertical column [xw0 .. xw1+1], with +1 tile safety margin. */
TS_HD static void ts_proc_splos_y_band(
    const TSMapSpawns *sp, int xw0, int xw1, int dim, int *out_ylo, int *out_yhi
) {
    float bxs[2] = { (float)sp->blue_x0, (float)(sp->blue_x1 + 1) };
    float bys[2] = { (float)sp->blue_y0, (float)(sp->blue_y1 + 1) };
    float rxs[2] = { (float)sp->red_x0,  (float)(sp->red_x1 + 1) };
    float rys[2] = { (float)sp->red_y0,  (float)(sp->red_y1 + 1) };
    float xcs[2] = { (float)xw0, (float)(xw1 + 1) };
    float ymin = (float)dim;
    float ymax = 0.0f;
    for (int xc_i = 0; xc_i < 2; ++xc_i) {
        float xc = xcs[xc_i];
        for (int bi = 0; bi < 2; ++bi) {
            for (int ri = 0; ri < 2; ++ri) {
                float dx = rxs[ri] - bxs[bi];
                if (dx <= 1e-3f) continue;
                float t = (xc - bxs[bi]) / dx;
                if (t < 0.0f) t = 0.0f;
                if (t > 1.0f) t = 1.0f;
                for (int byi = 0; byi < 2; ++byi) {
                    for (int ryi = 0; ryi < 2; ++ryi) {
                        float y = bys[byi] + (rys[ryi] - bys[byi]) * t;
                        if (y < ymin) ymin = y;
                        if (y > ymax) ymax = y;
                    }
                }
            }
        }
    }
    *out_ylo = ts_proc_clamp((int)floorf(ymin) - 1, 5, dim - 6);
    *out_yhi = ts_proc_clamp((int)ceilf(ymax) + 1, 5, dim - 6);
}

/* Place site-ring LOW_COVER strips & scattered mid THIN_COVER crates strictly
 * honoring the 3-tile EMPTY halo so cover never introduces a pinch. */
TS_HD TS_NOINLINE static void ts_proc_scatter_cover(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    int sax = (int)env->site_a_x, say = (int)env->site_a_y;
    int sbx = (int)env->site_b_x, sby = (int)env->site_b_y;
    int clen = (dim >= 96) ? 3 : 2; /* 3..4 tiles long */

    /* Site A directional low-cover strips (outside core r=2.6m, >=4m from center) */
    int sa_off = 4 + rng_range(mrng, 0, 1);
    ts_proc_safe_low_v(tiles, env, sp, dim, sax - sa_off, say - 1, say - 1 + clen);
    ts_proc_safe_low_v(tiles, env, sp, dim, sax + sa_off, say - 1, say - 1 + clen);
    ts_proc_safe_low_h(tiles, env, sp, dim, sax - 1, sax - 1 + clen, say + sa_off);
    ts_proc_safe_low_h(tiles, env, sp, dim, sax - 1, sax - 1 + clen, say - sa_off);

    /* Site B directional low-cover strips */
    int sb_off = 4 + rng_range(mrng, 0, 1);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx - sb_off, sby - 1, sby - 1 + clen);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx + sb_off, sby - 1, sby - 1 + clen);
    ts_proc_safe_low_h(tiles, env, sp, dim, sbx - 1, sbx - 1 + clen, sby - sb_off);
    ts_proc_safe_low_h(tiles, env, sp, dim, sbx - 1, sbx - 1 + clen, sby + sb_off);

    /* Candidate mid / lane LOW_COVER rails & THIN_COVER crates (try until target placed). */
    int low_cap = (dim >= 96) ? 14 : 7;
    int low_placed = 0;
    for (int i = 0; i < 40 && low_placed < low_cap; ++i) {
        int horiz = rng_range(mrng, 0, 1);
        int x = rng_range(mrng, 6, dim - 10);
        int y = rng_range(mrng, 5, dim - 9);
        int len = rng_range(mrng, 2, (dim >= 96) ? 4 : 3);
        if (horiz) {
            low_placed += ts_proc_safe_low_h(tiles, env, sp, dim, x, x + len, y);
        } else {
            low_placed += ts_proc_safe_low_v(tiles, env, sp, dim, x, y, y + len);
        }
    }
    int crate_cap = (dim >= 96) ? 12 : 6;
    int crate_placed = 0;
    for (int i = 0; i < 36 && crate_placed < crate_cap; ++i) {
        int x = rng_range(mrng, 7, dim - 11);
        int y = rng_range(mrng, 5, dim - 9);
        int cw = rng_range(mrng, 1, 2);
        int ch = rng_range(mrng, 1, 2);
        crate_placed += ts_proc_safe_crate(tiles, env, sp, dim, x, y, x + cw, y + ch);
    }
}

/* Shared spawn & site setup across archetypes 0..3 and 5. */
TS_HD static void ts_proc_init_spawns_and_sites(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    int mid = dim / 2;
    int sw = (dim / 10 > 6) ? (dim / 10) : 6;   /* width = sw + 1 >= 7 */
    int sh = (dim / 4 > 14) ? (dim / 4) : 14;   /* height = sh + 1 >= 15 -> >=105 tiles */
    int skew = rng_range(mrng, 0, 2);           /* 0=W->E, 1=SW->NE, 2=NW->SE */
    int y_shift = (dim >= 96) ? rng_range(mrng, 4, dim / 10) : rng_range(mrng, 3, 5);
    int b_cy = mid;
    int r_cy = mid;
    if (skew == 1) {
        b_cy = mid + y_shift;
        r_cy = mid - y_shift;
    } else if (skew == 2) {
        b_cy = mid - y_shift;
        r_cy = mid + y_shift;
    }

    sp->blue_x0 = 3;
    sp->blue_x1 = 3 + sw;
    sp->blue_y0 = ts_proc_clamp(b_cy - sh / 2, 4, dim - sh - 5);
    sp->blue_y1 = sp->blue_y0 + sh;
    sp->blue_aim = 0.0f;

    sp->red_x1 = dim - 4;
    sp->red_x0 = sp->red_x1 - sw;
    sp->red_y0 = ts_proc_clamp(r_cy - sh / 2, 4, dim - sh - 5);
    sp->red_y1 = sp->red_y0 + sh;
    sp->red_aim = TS_PI;
    sp->use_legacy_map0 = 0u;

    /* Sites sit in upper and lower lanes with wide clearance from border & spine. */
    int sx_lo = (dim * 44) / 100;
    int sx_hi = (dim * 68) / 100;
    int say_lo = (dim * 16) / 100;
    int say_hi = (dim * 21) / 100;
    if (say_lo < 8) say_lo = 8;
    if (say_hi < say_lo) say_hi = say_lo;

    int sax = rng_range(mrng, sx_lo, sx_hi);
    int say = rng_range(mrng, say_lo, say_hi);
    int sbx = rng_range(mrng, sx_lo, sx_hi);
    int sby = rng_range(mrng, dim - 1 - say_hi, dim - 1 - say_lo);

    env->site_a_x = (float)sax + 0.5f;
    env->site_a_y = (float)say + 0.5f;
    env->site_a_r = 5.0f;
    env->site_b_x = (float)sbx + 0.5f;
    env->site_b_y = (float)sby + 0.5f;
    env->site_b_r = 5.0f;
}

/* Archetype 0: Asymmetric Compound with central anti-SpLOS spine, optional T-wing,
 * and 2-3 breachable 2-door side rooms. */
TS_HD TS_NOINLINE static void ts_proc_arch0_compound(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);
    ts_proc_init_spawns_and_sites(env, sp, dim, mrng);

    int xm = dim / 2 + rng_range(mrng, -dim / 24, dim / 24);
    int sw_half = (dim >= 96) ? 2 : 1;
    int xw0 = xm - sw_half;
    int xw1 = xm + 1;
    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, xw0, xw1, dim, &ylo, &yhi);
    /* Clamp spine so upper/lower lanes around sites stay >= 6 tiles wide. */
    ts_fill_rect_dim(tiles, dim, xw0, ylo, xw1, yhi, TS_TILE_WALL);

    /* Optional perpendicular wing protruding west or east from the central spine. */
    int wing_len = rng_range(mrng, 4, (dim >= 96) ? 10 : 6);
    int wing_y = rng_range(mrng, ylo + 2, yhi - 4);
    if (rng_range(mrng, 0, 1) == 0) {
        ts_fill_rect_dim(tiles, dim, xw0 - wing_len, wing_y, xw0, wing_y + 1, TS_TILE_WALL);
    } else {
        ts_fill_rect_dim(tiles, dim, xw1, wing_y, xw1 + wing_len, wing_y + 1, TS_TILE_WALL);
    }

    /* 2 breachable compound rooms (west-upper, west-lower) + optional east guardhouse. */
    int rw = (dim >= 96) ? rng_range(mrng, 11, 16) : rng_range(mrng, 9, 11);
    int rh = (dim >= 96) ? rng_range(mrng, 9, 13) : rng_range(mrng, 8, 9);
    int ux0 = ts_proc_clamp(sp->blue_x1 + 4 + rng_range(mrng, 0, 2), 4, xw0 - rw - 4);
    int uy0 = rng_range(mrng, 6, (dim * 22) / 100);
    ts_proc_safe_door_room(tiles, env, sp, dim, ux0, uy0, ux0 + rw, uy0 + rh,
                           rng_range(mrng, 0, 1), mrng);

    int lx0 = ts_proc_clamp(sp->blue_x1 + 4 + rng_range(mrng, 0, 2), 4, xw0 - rw - 4);
    int ly1 = dim - 1 - rng_range(mrng, 6, (dim * 22) / 100);
    ts_proc_safe_door_room(tiles, env, sp, dim, lx0, ly1 - rh, lx0 + rw, ly1,
                           rng_range(mrng, 0, 1), mrng);

    /* Optional east flank rooms (especially rich on 96..128 large maps). */
    int ex0 = xw1 + 5 + rng_range(mrng, 0, dim / 24);
    if (ex0 + rw < sp->red_x0 - 4) {
        ts_proc_safe_door_room(tiles, env, sp, dim, ex0, dim / 2 - rh / 2,
                               ex0 + rw, dim / 2 + rh - rh / 2, 0, mrng);
    }

    /* Extra flanking wall pillars spaced >= 4 tiles from everything else. */
    int n_pil = (dim >= 96) ? 6 : 3;
    for (int i = 0; i < n_pil; ++i) {
        int px = rng_range(mrng, sp->blue_x1 + 5, sp->red_x0 - 9);
        int py = rng_range(mrng, 6, dim - 12);
        int pw = rng_range(mrng, 2, (dim >= 96) ? 5 : 3);
        int ph = rng_range(mrng, 3, (dim >= 96) ? 7 : 5);
        ts_proc_safe_wall(tiles, env, sp, dim, px, py, px + pw, py + ph, 3);
    }

    ts_proc_scatter_cover(tiles, env, sp, dim, mrng);
}

/* Archetype 1: U-Pocket Courtyard & Flanking Breachable Rooms
 * (concave barriers forcing detour-around-wall recovery when BFS is ablated). */
TS_HD TS_NOINLINE static void ts_proc_arch1_upockets(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);
    ts_proc_init_spawns_and_sites(env, sp, dim, mrng);

    int xm = dim / 2;
    int xw0 = xm - 1, xw1 = xm + 1;
    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, xw0, xw1, dim, &ylo, &yhi);

    /* Central U-shaped pocket built around the solid anti-SpLOS spine:
     * back wall covers [ylo..yhi], arms extend W or E forming a concave trap. */
    int arm = (dim >= 96) ? rng_range(mrng, 8, 14) : rng_range(mrng, 6, 9);
    int open_east = rng_range(mrng, 0, 1);
    ts_fill_rect_dim(tiles, dim, xw0, ylo, xw1, yhi, TS_TILE_WALL);
    if (open_east) {
        ts_fill_rect_dim(tiles, dim, xw1, ylo, xw1 + arm, ylo + 1, TS_TILE_WALL);
        ts_fill_rect_dim(tiles, dim, xw1, yhi - 1, xw1 + arm, yhi, TS_TILE_WALL);
    } else {
        ts_fill_rect_dim(tiles, dim, xw0 - arm, ylo, xw0, ylo + 1, TS_TILE_WALL);
        ts_fill_rect_dim(tiles, dim, xw0 - arm, yhi - 1, xw0, yhi, TS_TILE_WALL);
    }

    /* Place breachable flank rooms on the side opposite the U-pocket mouth so they
     * reliably appear regardless of open_east, plus secondary L-baffles near sites. */
    int rw = (dim >= 96) ? rng_range(mrng, 11, 15) : rng_range(mrng, 9, 10);
    int rh = (dim >= 96) ? rng_range(mrng, 9, 12) : rng_range(mrng, 9, 10);
    int room_x = open_east
        ? (sp->blue_x1 + 4)
        : (sp->red_x0 - 4 - rw);
    int uy0 = rng_range(mrng, 5, ylo - rh - 4 > 5 ? ylo - rh - 4 : 5);
    ts_proc_safe_door_room(tiles, env, sp, dim, room_x, uy0, room_x + rw, uy0 + rh, 0, mrng);
    int ly1 = dim - 6;
    ts_proc_safe_door_room(tiles, env, sp, dim, room_x, ly1 - rh, room_x + rw, ly1, 0, mrng);
    /* Fallback opposite-side flank room if the primary upper/lower corner hit a site disc. */
    int alt_x = open_east ? (sp->red_x0 - 4 - rw) : (sp->blue_x1 + 4);
    ts_proc_safe_door_room(tiles, env, sp, dim, alt_x, 5, alt_x + rw, 5 + rh, 1, mrng);
    ts_proc_safe_door_room(tiles, env, sp, dim, alt_x, dim - 6 - rh, alt_x + rw, dim - 6, 1, mrng);

    /* Secondary L-baffles near sites (strictly >= 4 tiles clear from borders/spine/zones). */
    int n_u = (dim >= 96) ? 6 : 3;
    for (int i = 0; i < n_u; ++i) {
        int bx = rng_range(mrng, sp->blue_x1 + 5, sp->red_x0 - 12);
        int by = rng_range(mrng, 5, dim - 13);
        int bw = rng_range(mrng, 6, (dim >= 96) ? 10 : 7);
        int bh = rng_range(mrng, 6, (dim >= 96) ? 10 : 7);
        int orient = rng_range(mrng, 0, 3);
        if (ts_proc_clear_of_zones(env, sp, bx, by, bx + bw, by + bh, 3) &&
            ts_proc_rect_all_empty(tiles, dim, bx - 3, by - 3, bx + bw + 3, by + bh + 3)) {
            /* Draw 3 sides of an open U-pocket (guaranteed wide interior & >=4m halo). */
            if (orient != 0) ts_fill_rect_dim(tiles, dim, bx, by, bx + bw, by, TS_TILE_WALL);           /* N */
            if (orient != 1) ts_fill_rect_dim(tiles, dim, bx, by + bh, bx + bw, by + bh, TS_TILE_WALL); /* S */
            if (orient != 2) ts_fill_rect_dim(tiles, dim, bx, by, bx, by + bh, TS_TILE_WALL);           /* W */
            if (orient != 3) ts_fill_rect_dim(tiles, dim, bx + bw, by, bx + bw, by + bh, TS_TILE_WALL); /* E */
        }
    }

    ts_proc_scatter_cover(tiles, env, sp, dim, mrng);
}

/* Archetype 2: Partitioned Multi-Room Building (3x3 interior CQB grid with wide
 * 4..6-tile open archways forming cycles + breachable 2-tile doors). */
TS_HD TS_NOINLINE static void ts_proc_arch2_roomgrid(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);
    ts_proc_init_spawns_and_sites(env, sp, dim, mrng);

    /* Keep site centers safely centered inside the upper-mid/east and lower-mid/east rooms. */
    int mid = dim / 2;
    int xw1 = sp->blue_x1 + 5 + rng_range(mrng, 0, (dim >= 96) ? 4 : 1);
    int xw2 = mid + rng_range(mrng, -2, 2);
    int xw3 = sp->red_x0 - 5 - rng_range(mrng, 0, (dim >= 96) ? 4 : 1);

    /* Ensure center column keeps >= 10 tiles on each side of xw2. */
    if (xw2 - xw1 < 11) xw1 = xw2 - 11;
    if (xw3 - xw2 < 11) xw3 = xw2 + 11;

    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, xw2, xw2, dim, &ylo, &yhi);

    /* Horizontal room dividers strictly outside spawn-ray band and site discs. */
    int yh1 = ts_proc_clamp(ylo - 2, (dim * 27) / 100, ylo - 1);
    int yh2 = ts_proc_clamp(yhi + 2, yhi + 1, (dim * 73) / 100);

    /* Reposition Site A & B cleanly into upper & lower bays (avoiding divider overlap). */
    int sa_x_lo = xw1 + 6, sa_x_hi = xw3 - 6;
    if (sa_x_hi < sa_x_lo) { sa_x_lo = mid; sa_x_hi = mid; }
    int say = ts_proc_clamp(yh1 / 2 + 1, 7, yh1 - 6);
    int sby = ts_proc_clamp((yh2 + dim - 1) / 2, yh2 + 6, dim - 8);
    int sax = rng_range(mrng, sa_x_lo, sa_x_hi);
    int sbx = rng_range(mrng, sa_x_lo, sa_x_hi);
    /* Nudge site centers >= 5 tiles from xw2 so site cores never clip the center divider. */
    if (sax > xw2 - 5 && sax < xw2 + 5) sax = (sax < xw2) ? (xw2 - 6) : (xw2 + 6);
    if (sbx > xw2 - 5 && sbx < xw2 + 5) sbx = (sbx < xw2) ? (xw2 - 6) : (xw2 + 6);
    env->site_a_x = (float)sax + 0.5f;
    env->site_a_y = (float)say + 0.5f;
    env->site_b_x = (float)sbx + 0.5f;
    env->site_b_y = (float)sby + 0.5f;

    /* Draw full 1-tile-thick grid walls between xw1..xw3 and top..bottom. */
    ts_fill_rect_dim(tiles, dim, xw1, 1, xw1, dim - 2, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, xw2, 1, xw2, dim - 2, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, xw3, 1, xw3, dim - 2, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, xw1, yh1, xw3, yh1, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, xw1, yh2, xw3, yh2, TS_TILE_WALL);

    /* Wide open archways (>= 5 tiles wide) keeping [ylo..yhi] on xw2 SOLID for zero SpLOS! */
    int gw = (dim >= 96) ? 6 : 5;
    /* Upper-row crossings across xw1, xw2, xw3 */
    if (yh1 - 5 >= 5) {
        int gy_top = rng_range(mrng, 4, yh1 - gw - 3 > 4 ? yh1 - gw - 3 : 4);
        int gy_mid_top = ts_proc_clamp(gy_top + rng_range(mrng, -2, 2), 4, yh1 - gw - 2 > 4 ? yh1 - gw - 2 : 4);
        ts_carve_rect_dim(tiles, dim, xw1, gy_top, xw1, gy_top + gw - 1);
        ts_carve_rect_dim(tiles, dim, xw2, gy_mid_top, xw2, gy_mid_top + gw - 1);
        ts_carve_rect_dim(tiles, dim, xw3, gy_top, xw3, gy_top + gw - 1);
    }
    /* Lower-row crossings across xw1, xw2, xw3 */
    if (dim - 5 - (yh2 + 3) >= gw) {
        int gy_bot_lo = yh2 + 3;
        int gy_bot_hi = dim - 4 - gw;
        int gy_bot = rng_range(mrng, gy_bot_lo, gy_bot_hi > gy_bot_lo ? gy_bot_hi : gy_bot_lo);
        int gy_mid_bot = ts_proc_clamp(gy_bot + rng_range(mrng, -2, 2), gy_bot_lo, gy_bot_hi > gy_bot_lo ? gy_bot_hi : gy_bot_lo);
        ts_carve_rect_dim(tiles, dim, xw1, gy_bot, xw1, gy_bot + gw - 1);
        ts_carve_rect_dim(tiles, dim, xw2, gy_mid_bot, xw2, gy_mid_bot + gw - 1);
        ts_carve_rect_dim(tiles, dim, xw3, gy_bot, xw3, gy_bot + gw - 1);
    }
    /* Mid-row entries into west/east foyer (NOT through xw2, keeping central SpLOS 0!) */
    if (yh2 - yh1 - 6 >= gw) {
        int gy_w = rng_range(mrng, yh1 + 3, yh2 - gw - 2);
        int gy_e = rng_range(mrng, yh1 + 3, yh2 - gw - 2);
        ts_carve_rect_dim(tiles, dim, xw1, gy_w, xw1, gy_w + gw - 1);
        ts_carve_rect_dim(tiles, dim, xw3, gy_e, xw3, gy_e + gw - 1);
    }

    /* Horizontal connectors between Top<->Mid and Mid<->Bottom in both bays
     * (creates cycles -> >= 2 distinct doors-closed retake portals per site!). */
    int cols_x0[2] = { xw1 + 4, xw2 + 4 };
    int cols_x1[2] = { xw2 - 4 - gw, xw3 - 4 - gw };
    for (int b = 0; b < 2; ++b) {
        if (cols_x1[b] >= cols_x0[b]) {
            int gx_n = rng_range(mrng, cols_x0[b], cols_x1[b]);
            int gx_s = rng_range(mrng, cols_x0[b], cols_x1[b]);
            ts_carve_rect_dim(tiles, dim, gx_n, yh1, gx_n + gw - 1, yh1);
            ts_carve_rect_dim(tiles, dim, gx_s, yh2, gx_s + gw - 1, yh2);
        }
    }

    /* Scan remaining straight divider walls to reliably place 2-tile breachable doors
     * (never inside [ylo..yhi] on xw2 so doors-open SpLOS stays strictly 0!). */
    int v_walls[2] = { xw1, xw3 };
    for (int wi = 0; wi < 2; ++wi) {
        int wx = v_walls[wi];
        int placed = 0;
        for (int y = 4; y < dim - 5 && placed < 2; ++y) {
            if (ts_proc_can_place_v_door(tiles, dim, wx, y)) {
                ts_place_v_door_dim(tiles, dim, wx, y);
                ++placed;
                y += 8;
            }
        }
    }
    int h_walls[2] = { yh1, yh2 };
    for (int hi = 0; hi < 2; ++hi) {
        int wy = h_walls[hi];
        int placed = 0;
        for (int x = xw1 + 3; x < xw3 - 4 && placed < 2; ++x) {
            if (ts_proc_can_place_h_door(tiles, dim, x, wy)) {
                ts_place_h_door_dim(tiles, dim, x, wy);
                ++placed;
                x += 8;
            }
        }
    }

    /* Re-assert zero SpLOS on central spine [ylo..yhi] across xw2 (defense in depth). */
    ts_fill_rect_dim(tiles, dim, xw2, ylo, xw2, yhi, TS_TILE_WALL);

    ts_proc_scatter_cover(tiles, env, sp, dim, mrng);
}

/* Archetype 3: Zig-Zag Switchback Complex (non-collinear lane baffles forcing
 * perpendicular detours away from direct bomb/site line-of-sight). */
TS_HD TS_NOINLINE static void ts_proc_arch3_switchback(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);
    ts_proc_init_spawns_and_sites(env, sp, dim, mrng);

    int mid = dim / 2;
    int xa = (dim * 34) / 100 + rng_range(mrng, -2, 2);
    int xb = (dim * 66) / 100 + rng_range(mrng, -2, 2);
    int flip = rng_range(mrng, 0, 1);

    /* Ensure anti-SpLOS spine across mid column xm blocks 100% of direct rays. */
    int xm = dim / 2;
    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, xm - 1, xm, dim, &ylo, &yhi);
    ts_fill_rect_dim(tiles, dim, xm - 1, ylo, xm, yhi, TS_TILE_WALL);

    /* Two staggered vertical switchback baffles on xa and xb (each leaving wide
     * >= 6-tile outer bypasses and >= 4-tile clearance from the central spine). */
    int bar_h = (dim >= 96) ? rng_range(mrng, 16, 26) : rng_range(mrng, 12, 16);
    if (flip == 0) {
        int ya0 = 5, ya1 = ts_proc_clamp(5 + bar_h, 12, ylo + 4);
        int yb1 = dim - 6, yb0 = ts_proc_clamp(dim - 6 - bar_h, yhi - 4, dim - 13);
        if (ts_proc_clear_of_zones(env, sp, xa, ya0, xa + 1, ya1, 3) &&
            ts_proc_rect_all_empty(tiles, dim, xa - 3, ya0 - 3, xa + 4, ya1 + 3)) {
            ts_fill_rect_dim(tiles, dim, xa, ya0, xa + 1, ya1, TS_TILE_WALL);
        }
        if (ts_proc_clear_of_zones(env, sp, xb, yb0, xb + 1, yb1, 3) &&
            ts_proc_rect_all_empty(tiles, dim, xb - 3, yb0 - 3, xb + 4, yb1 + 3)) {
            ts_fill_rect_dim(tiles, dim, xb, yb0, xb + 1, yb1, TS_TILE_WALL);
        }
    } else {
        int ya1 = dim - 6, ya0 = ts_proc_clamp(dim - 6 - bar_h, yhi - 4, dim - 13);
        int yb0 = 5, yb1 = ts_proc_clamp(5 + bar_h, 12, ylo + 4);
        if (ts_proc_clear_of_zones(env, sp, xa, ya0, xa + 1, ya1, 3) &&
            ts_proc_rect_all_empty(tiles, dim, xa - 3, ya0 - 3, xa + 4, ya1 + 3)) {
            ts_fill_rect_dim(tiles, dim, xa, ya0, xa + 1, ya1, TS_TILE_WALL);
        }
        if (ts_proc_clear_of_zones(env, sp, xb, yb0, xb + 1, yb1, 3) &&
            ts_proc_rect_all_empty(tiles, dim, xb - 3, yb0 - 3, xb + 4, yb1 + 3)) {
            ts_fill_rect_dim(tiles, dim, xb, yb0, xb + 1, yb1, TS_TILE_WALL);
        }
    }

    /* Horizontal switchback shelves just outside site rings (r=5) blocking greedy
     * straight runs to Site A / Site B while keeping spawn pads padded by 3 tiles.
     * On large maps (dim >= 96), anchor a divider fin from the outer border down to
     * r=6 behind each site (symmetric with the +-6 shelf) so the site splits cleanly
     * into distinct West/East retake portals while keeping >= 4 rows clear of site-ring
     * side LOW_COVER strips (placed later by scatter_cover). */
    int shelf_w = (dim >= 96) ? rng_range(mrng, 10, 16) : rng_range(mrng, 7, 11);
    int shelf_off = (dim >= 96) ? 9 : 6;
    int sax = (int)env->site_a_x, say = (int)env->site_a_y;
    int sbx = (int)env->site_b_x, sby = (int)env->site_b_y;
    ts_proc_safe_wall_ex(tiles, env, sp, dim, sax - shelf_w / 2, say + shelf_off, sax + shelf_w / 2, say + shelf_off + 1, 3, 0);
    ts_proc_safe_wall_ex(tiles, env, sp, dim, sbx - shelf_w / 2, sby - shelf_off - 1, sbx + shelf_w / 2, sby - shelf_off, 3, 0);
    if (dim >= 96) {
        int fin_a_y1 = say - 6;
        if (fin_a_y1 >= 4 && ts_proc_rect_all_empty(tiles, dim, sax - 4, 1, sax + 4, fin_a_y1 + 3)) {
            ts_fill_rect_dim(tiles, dim, sax - 1, 1, sax + 1, fin_a_y1, TS_TILE_WALL);
        }
        int fin_b_y0 = sby + 6;
        if (fin_b_y0 <= dim - 5 && ts_proc_rect_all_empty(tiles, dim, sbx - 4, fin_b_y0 - 3, sbx + 4, dim - 2)) {
            ts_fill_rect_dim(tiles, dim, sbx - 1, fin_b_y0, sbx + 1, dim - 2, TS_TILE_WALL);
        }
    }

    /* Breachable mid-flank shortcut rooms (>=9x9 so both N/S doors pass corner clearance). */
    int rw = (dim >= 96) ? 12 : 9;
    int rh = (dim >= 96) ? 10 : 9;
    int rx_w = sp->blue_x1 + 4;
    ts_proc_safe_door_room(tiles, env, sp, dim, rx_w, mid - rh / 2, rx_w + rw, mid - rh / 2 + rh, 0, mrng);
    int rx_e = sp->red_x0 - 4 - rw;
    ts_proc_safe_door_room(tiles, env, sp, dim, rx_e, mid - rh / 2, rx_e + rw, mid - rh / 2 + rh, 0, mrng);

    ts_proc_scatter_cover(tiles, env, sp, dim, mrng);
}

/* ============================================================================
 * Shared Helpers for Dense Archetypes (4: Carved Blocks, 5: Colonnade Cover)
 * ============================================================================ */

/* Check whether a wall-attached cover rect [x0..x1, y0..y1] touching a solid
 * WALL face on `side` (0=N wall at y0-1, 1=S wall at y1+1, 2=W wall at x0-1,
 * 3=E wall at x1+1) is completely clear of doors, zones, and pinches (3-tile
 * EMPTY halo on all 3 open sides + solid WALL backing spanning 1 tile past ends).
 * For LOW_COVER, enforces perpendicular 1-tile thickness so every tile stays
 * vaultable on the axis parallel to the backing wall. */
TS_HD static int ts_proc_safe_wall_cover(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, int x0, int y0, int x1, int y1, int side, uint8_t tile_val
) {
    if (x0 > x1 || y0 > y1) return 0;
    if (tile_val == TS_TILE_LOW_COVER) {
        if ((side == 0 || side == 1) && x0 != x1) return 0;
        if ((side == 2 || side == 3) && y0 != y1) return 0;
    }
    int sp_pad = (tile_val == TS_TILE_LOW_COVER) ? 1 : 2;
    int st_pad = (tile_val == TS_TILE_LOW_COVER) ? 0 : 1;
    int core_only = (tile_val == TS_TILE_LOW_COVER) ? 1 : 0;
    if (!ts_proc_clear_of_zones_ex(env, sp, x0, y0, x1, y1, sp_pad, st_pad, core_only)) return 0;

    if (side == 0) {
        if (y0 < 2 || x0 < 4 || x1 > dim - 5 || y1 > dim - 5) return 0;
        int wy = y0 - 1;
        for (int x = x0 - 1; x <= x1 + 1; ++x) {
            if (tiles[wy * TS_MAP_W + x] != TS_TILE_WALL) return 0;
        }
        for (int x = x0 - 3; x <= x1 + 3; ++x) {
            if (tiles[wy * TS_MAP_W + x] == TS_TILE_DOOR) return 0;
        }
        if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0, x1 + 3, y1 + 3)) return 0;
    } else if (side == 1) {
        if (y1 > dim - 3 || x0 < 4 || x1 > dim - 5 || y0 < 4) return 0;
        int wy = y1 + 1;
        for (int x = x0 - 1; x <= x1 + 1; ++x) {
            if (tiles[wy * TS_MAP_W + x] != TS_TILE_WALL) return 0;
        }
        for (int x = x0 - 3; x <= x1 + 3; ++x) {
            if (tiles[wy * TS_MAP_W + x] == TS_TILE_DOOR) return 0;
        }
        if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0 - 3, x1 + 3, y1)) return 0;
    } else if (side == 2) {
        if (x0 < 2 || y0 < 4 || y1 > dim - 5 || x1 > dim - 5) return 0;
        int wx = x0 - 1;
        for (int y = y0 - 1; y <= y1 + 1; ++y) {
            if (tiles[y * TS_MAP_W + wx] != TS_TILE_WALL) return 0;
        }
        for (int y = y0 - 3; y <= y1 + 3; ++y) {
            if (tiles[y * TS_MAP_W + wx] == TS_TILE_DOOR) return 0;
        }
        if (!ts_proc_rect_all_empty(tiles, dim, x0, y0 - 3, x1 + 3, y1 + 3)) return 0;
    } else {
        if (x1 > dim - 3 || y0 < 4 || y1 > dim - 5 || x0 < 4) return 0;
        int wx = x1 + 1;
        for (int y = y0 - 1; y <= y1 + 1; ++y) {
            if (tiles[y * TS_MAP_W + wx] != TS_TILE_WALL) return 0;
        }
        for (int y = y0 - 3; y <= y1 + 3; ++y) {
            if (tiles[y * TS_MAP_W + wx] == TS_TILE_DOOR) return 0;
        }
        if (!ts_proc_rect_all_empty(tiles, dim, x0 - 3, y0 - 3, x1, y1 + 3)) return 0;
    }
    ts_fill_rect_dim(tiles, dim, x0, y0, x1, y1, tile_val);
    return 1;
}

/* Scan valid interior WALL faces and attach THIN_COVER stacks (1..3 along wall,
 * 1..2 deep) and vaultable LOW_COVER buttresses/spurs (1 wide, 1..2 deep). */
TS_HD TS_NOINLINE static int ts_proc_attach_wall_cover(
    uint8_t *tiles, const TSEnv *env, const TSMapSpawns *sp,
    int dim, uint64_t mrng[2], int target_low, int target_thin
) {
    int low_placed = 0;
    int thin_placed = 0;
    int max_tries = (dim >= 96) ? 1400 : 800;
    for (int t = 0; t < max_tries && (low_placed < target_low || thin_placed < target_thin); ++t) {
        int x = rng_range(mrng, 4, dim - 5);
        int y = rng_range(mrng, 4, dim - 5);
        if (tiles[y * TS_MAP_W + x] != TS_TILE_EMPTY) continue;
        int side = -1;
        if (tiles[(y - 1) * TS_MAP_W + x] == TS_TILE_WALL)      side = 0;
        else if (tiles[(y + 1) * TS_MAP_W + x] == TS_TILE_WALL) side = 1;
        else if (tiles[(y) * TS_MAP_W + (x - 1)] == TS_TILE_WALL) side = 2;
        else if (tiles[(y) * TS_MAP_W + (x + 1)] == TS_TILE_WALL) side = 3;
        if (side < 0) continue;

        int want_low = (low_placed < target_low) &&
                       (thin_placed >= target_thin || rng_range(mrng, 0, 1) == 0);
        if (want_low) {
            int depth = (dim >= 96 && rng_range(mrng, 0, 2) == 0) ? 2 : 1;
            int x0 = x, y0 = y, x1 = x, y1 = y;
            if (side == 0)      y1 = y + depth - 1;
            else if (side == 1) y0 = y - depth + 1;
            else if (side == 2) x1 = x + depth - 1;
            else                x0 = x - depth + 1;
            if (ts_proc_safe_wall_cover(tiles, env, sp, dim, x0, y0, x1, y1, side, TS_TILE_LOW_COVER)) {
                low_placed += depth;
            }
        } else {
            int len = rng_range(mrng, 1, (dim >= 96) ? 3 : 2);
            int depth = (dim >= 96 && rng_range(mrng, 0, 3) == 0) ? 2 : 1;
            int x0 = x, y0 = y, x1 = x, y1 = y;
            if (side == 0)      { x1 = x + len - 1; y1 = y + depth - 1; }
            else if (side == 1) { x1 = x + len - 1; y0 = y - depth + 1; }
            else if (side == 2) { y1 = y + len - 1; x1 = x + depth - 1; }
            else                { y1 = y + len - 1; x0 = x - depth + 1; }
            if (ts_proc_safe_wall_cover(tiles, env, sp, dim, x0, y0, x1, y1, side, TS_TILE_THIN_COVER)) {
                thin_placed += len * depth;
            }
        }
    }
    return low_placed + thin_placed;
}

/* Partition [lo..hi] into alternating [Block, Alley, Block, ..., Block] slots.
 * Even indices are solid blocks (width >= min_b); odd indices are alleys (3..5).
 * Returns total slot count (2 * n_alleys + 1). */
TS_HD static int ts_proc_build_axis_slots(
    int lo, int hi, int n_alleys, int min_b, int min_outer_b,
    int out_s0[], int out_s1[], uint64_t mrng[2]
) {
    if (n_alleys < 1) n_alleys = 1;
    if (n_alleys > 10) n_alleys = 10;
    int span = hi - lo + 1;
    int n_blocks = n_alleys + 1;
    int n_slots = n_alleys + n_blocks;
    int alley_w[10];
    int block_w[11];
    int sum_a = 0;
    for (int i = 0; i < n_alleys; ++i) {
        int r = rng_range(mrng, 0, 4);
        int w = (r <= 1) ? 3 : ((r <= 3) ? 4 : 5);
        alley_w[i] = w;
        sum_a += w;
    }
    int min_sum_b = 2 * min_outer_b + (n_blocks - 2) * min_b;
    while (sum_a > span - min_sum_b) {
        int shrunk = 0;
        for (int i = 0; i < n_alleys; ++i) {
            if (alley_w[i] > 3) { alley_w[i]--; sum_a--; shrunk = 1; break; }
        }
        if (!shrunk) break;
    }
    int rem = span - sum_a - min_sum_b;
    if (rem < 0) rem = 0;
    for (int i = 0; i < n_blocks; ++i) {
        block_w[i] = (i == 0 || i == n_blocks - 1) ? min_outer_b : min_b;
    }
    for (int k = 0; k < rem; ++k) {
        int bi = rng_range(mrng, 0, n_blocks - 1);
        /* Lightly discourage over-wide outer walls so mass spreads across interior blocks. */
        if ((bi == 0 || bi == n_blocks - 1) && block_w[bi] >= min_outer_b + 4 && n_blocks > 2) {
            bi = rng_range(mrng, 1, n_blocks - 2);
        }
        block_w[bi]++;
    }
    int cur = lo;
    for (int s = 0; s < n_slots; ++s) {
        int w = (s % 2 == 0) ? block_w[s / 2] : alley_w[s / 2];
        out_s0[s] = cur;
        out_s1[s] = cur + w - 1;
        cur += w;
    }
    return n_slots;
}

/* BFS reachability check on coarse slot grid (n_sy x n_sx <= 21x21). */
TS_HD TS_NOINLINE static int ts_proc_coarse_reachable(
    const uint8_t open_cell[21][21], int n_sx, int n_sy,
    int sx, int sy, uint8_t vis[21][21]
) {
    int count = 0;
    for (int r = 0; r < n_sy; ++r) {
        for (int c = 0; c < n_sx; ++c) vis[r][c] = 0u;
    }
    if (!open_cell[sy][sx]) return 0;
    uint16_t q[441];
    int qh = 0, qt = 0;
    vis[sy][sx] = 1u;
    q[qt++] = (uint16_t)((sy << 5) | sx);
    while (qh < qt) {
        uint16_t code = q[qh++];
        int cy = (int)(code >> 5);
        int cx = (int)(code & 31u);
        count++;
        const int dx[4] = { 1, -1, 0, 0 };
        const int dy[4] = { 0, 0, 1, -1 };
        for (int d = 0; d < 4; ++d) {
            int nx = cx + dx[d];
            int ny = cy + dy[d];
            if (nx >= 0 && nx < n_sx && ny >= 0 && ny < n_sy &&
                !vis[ny][nx] && open_cell[ny][nx]) {
                vis[ny][nx] = 1u;
                q[qt++] = (uint16_t)((ny << 5) | nx);
            }
        }
    }
    return count;
}

/* Archetype 4: Carved Dense Blocks
 * Starts completely solid (TS_TILE_WALL), carves a multi-scale grid of 3..5-tile
 * alleys between border-fused and interior solid blocks (~30-46% wall density),
 * preserves a solid anti-SpLOS spine across the direct spawn-to-spawn ray band,
 * carves spawn alcoves + varied-radius site plazas + flanking alcoves + embedded
 * 2-door rooms inside large blocks, and finishes with wall-attached cover. */
TS_HD TS_NOINLINE static void ts_proc_arch4_carved_blocks(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    int n_ax = (dim <= 64) ? 5 : ((dim <= 96) ? 7 : ((dim <= 112) ? 9 : 10));
    int n_ay = (dim <= 64) ? 5 : ((dim <= 96) ? 7 : ((dim <= 112) ? 9 : 10));
    int min_b = (dim <= 64) ? 4 : 5;
    int min_ob = (dim <= 64) ? 3 : 4;

    int sx0[21], sx1[21], sy0[21], sy1[21];
    int n_sx = ts_proc_build_axis_slots(1, dim - 2, n_ax, min_b, min_ob, sx0, sx1, mrng);
    int n_sy = ts_proc_build_axis_slots(1, dim - 2, n_ay, min_b, min_ob, sy0, sy1, mrng);

    /* Ensure the central vertical block column (spine) has a solid span blocking rays. */
    int sc_mid = 2 * ((n_sx / 2) / 2); /* even index near center */
    if (sc_mid < 2) sc_mid = 2;
    if (sc_mid > n_sx - 3) sc_mid = n_sx - 3;

    /* Spawn alcoves snapped cleanly to exact grid block/alley boundaries so no
     * sliver gap exists beside border mass (>= 90 tiles each). */
    int skew = rng_range(mrng, 0, 2);
    int mid = dim / 2;
    int sh = (dim / 4 > 14) ? (dim / 4) : 14;
    if (sh > 20) sh = 20;
    int y_shift = (dim >= 96) ? rng_range(mrng, 3, dim / 12) : rng_range(mrng, 0, 2);
    int b_cy = mid + (skew == 1 ? y_shift : (skew == 2 ? -y_shift : 0));
    int r_cy = mid + (skew == 1 ? -y_shift : (skew == 2 ? y_shift : 0));

    int bx0 = 3;
    int bx1 = sx1[0];
    if (bx1 - bx0 + 1 < 7) {
        bx0 = sx0[0];
        bx1 = (sx1[0] - sx0[0] + 1 >= 7) ? sx1[0] : sx1[1];
    }
    int rx1 = dim - 4;
    int rx0 = sx0[n_sx - 1];
    if (rx1 - rx0 + 1 < 7) {
        rx1 = sx1[n_sx - 1];
        rx0 = (sx1[n_sx - 1] - sx0[n_sx - 1] + 1 >= 7) ? sx0[n_sx - 1] : sx0[n_sx - 2];
    }

    /* Pick vertical row span [by0..by1] strictly inside [3 .. n_sy - 4] so
     * outermost alleys ry=1 and ry=n_sy-2 sit >= 4 tiles outside [ylo..yhi]
     * (guaranteed by block rows r=2 and r=n_sy-3 having width >= min_b >= 4). */
    int b_ry0 = 3, b_ry1 = n_sy - 4;
    int best_bd = 9999;
    for (int r0 = 3; r0 <= n_sy - 4; ++r0) {
        for (int r1 = r0; r1 <= n_sy - 4; ++r1) {
            int h = sy1[r1] - sy0[r0] + 1;
            if (h < sh + 1 || h > sh + 12) continue;
            if ((bx1 - bx0 + 1) * h < 105) continue;
            int cy = (sy0[r0] + sy1[r1]) / 2;
            int d = (cy > b_cy) ? (cy - b_cy) : (b_cy - cy);
            if (d < best_bd) { best_bd = d; b_ry0 = r0; b_ry1 = r1; }
        }
    }
    if (best_bd == 9999) { b_ry0 = 3; b_ry1 = n_sy - 4; }

    int r_ry0 = 3, r_ry1 = n_sy - 4;
    int best_rd = 9999;
    for (int r0 = 3; r0 <= n_sy - 4; ++r0) {
        for (int r1 = r0; r1 <= n_sy - 4; ++r1) {
            int h = sy1[r1] - sy0[r0] + 1;
            if (h < sh + 1 || h > sh + 12) continue;
            if ((rx1 - rx0 + 1) * h < 105) continue;
            int cy = (sy0[r0] + sy1[r1]) / 2;
            int d = (cy > r_cy) ? (cy - r_cy) : (r_cy - cy);
            if (d < best_rd) { best_rd = d; r_ry0 = r0; r_ry1 = r1; }
        }
    }
    if (best_rd == 9999) { r_ry0 = 3; r_ry1 = n_sy - 4; }

    sp->blue_x0 = bx0;
    sp->blue_x1 = bx1;
    sp->blue_y0 = sy0[b_ry0];
    sp->blue_y1 = sy1[b_ry1];
    sp->blue_aim = 0.0f;
    sp->red_x0 = rx0;
    sp->red_x1 = rx1;
    sp->red_y0 = sy0[r_ry0];
    sp->red_y1 = sy1[r_ry1];
    sp->red_aim = TS_PI;
    sp->use_legacy_map0 = 0u;

    /* Exact anti-SpLOS band across the central spine block column sc_mid. */
    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, sx0[sc_mid], sx1[sc_mid], dim, &ylo, &yhi);

    /* Ensure at least one horizontal alley above ylo and below yhi stays outside spine. */
    int spine_r0 = n_sy - 1, spine_r1 = 0;
    for (int r = 1; r < n_sy - 1; r += 2) {
        if (sy1[r] >= ylo && sy0[r] <= yhi) {
            if (r < spine_r0) spine_r0 = r;
            if (r > spine_r1) spine_r1 = r;
        }
    }
    /* Never block the outermost horizontal alleys ry=1 or ry=n_sy-2. */
    if (spine_r0 < 3) spine_r0 = 3;
    if (spine_r1 > n_sy - 4) spine_r1 = n_sy - 4;
    /* Fallback: if rays still touch ry=1 or n_sy-2, pull spawns symmetrically inside [3 .. n_sy - 4]. */
    if (sy1[1] >= ylo || sy0[n_sy - 2] <= yhi) {
        int m_ry0 = (n_sy / 2) - 1;
        int m_ry1 = (n_sy / 2) + 1;
        if (m_ry0 < 3) m_ry0 = 3;
        if (m_ry1 > n_sy - 4) m_ry1 = n_sy - 4;
        while (sy1[m_ry1] - sy0[m_ry0] + 1 < 15 && (m_ry0 > 3 || m_ry1 < n_sy - 4)) {
            if (m_ry0 > 3) m_ry0--;
            if (sy1[m_ry1] - sy0[m_ry0] + 1 >= 15) break;
            if (m_ry1 < n_sy - 4) m_ry1++;
        }
        sp->blue_y0 = sy0[m_ry0]; sp->blue_y1 = sy1[m_ry1];
        sp->red_y0  = sy0[m_ry0]; sp->red_y1  = sy1[m_ry1];
        b_ry0 = r_ry0 = m_ry0;
        b_ry1 = r_ry1 = m_ry1;
        ts_proc_splos_y_band(sp, sx0[sc_mid], sx1[sc_mid], dim, &ylo, &yhi);
        spine_r0 = n_sy - 1; spine_r1 = 0;
        for (int r = 1; r < n_sy - 1; r += 2) {
            if (sy1[r] >= ylo && sy0[r] <= yhi) {
                if (r < spine_r0) spine_r0 = r;
                if (r > spine_r1) spine_r1 = r;
            }
        }
        if (spine_r0 < 3) spine_r0 = 3;
        if (spine_r1 > n_sy - 4) spine_r1 = n_sy - 4;
    }

    /* Choose varied site radii (4.5..6.5m) and wider asymmetric site plazas aligned
     * to exact grid slots [ca0..ca1] x [ra0..ra1] strictly above/below spine. */
    float site_a_r = 4.5f + 0.5f * (float)rng_range(mrng, 0, 4);
    float site_b_r = 4.5f + 0.5f * (float)rng_range(mrng, 0, 4);

    /* Site plazas: pick a block row & col in upper (Site A) and lower (Site B) lanes,
     * expanding to consecutive slots until width & height >= min_sa_w (fitting
     * r=4.5..6.5 and the 2.6m force-cleared core without clipping surrounding walls). */
    int min_sa_w = (int)ceilf(site_a_r * 2.0f) + 1;
    int min_sb_w = (int)ceilf(site_b_r * 2.0f) + 1;
    int ca_lo = 2;
    int ca_hi = (n_sx >= 13) ? (n_sx - 5) : (n_sx - 3);
    int ca0 = rng_range(mrng, ca_lo, ca_hi);
    if (ca0 % 2 == 1) ca0 = (ca0 + 1 <= ca_hi) ? ca0 + 1 : ca0 - 1;
    int ca1 = ca0;
    while (sx1[ca1] - sx0[ca0] + 1 < min_sa_w && ca1 + 1 <= n_sx - 2) ca1++;
    while (sx1[ca1] - sx0[ca0] + 1 < min_sa_w && ca0 - 1 >= 2) ca0--;
    int ra0 = 1;
    int ra1 = 1;
    int mid_r = (n_sy / 2);
    if (mid_r % 2 == 0) mid_r = (mid_r + 1 <= n_sy - 2) ? mid_r + 1 : mid_r - 1;
    int ca_hits_spine = (ca0 <= sc_mid && sc_mid <= ca1);
    while (sy1[ra1] - sy0[ra0] + 1 < min_sa_w && ra1 + 1 <= n_sy - 4) {
        if (ca_hits_spine && sy1[ra1 + 1] >= ylo) break;
        if (!ca_hits_spine && ra1 + 1 >= mid_r) break;
        ra1++;
    }
    if (sy1[ra1] - sy0[ra0] + 1 < 7 && ra1 + 1 <= n_sy - 4 && sy1[ra1 + 1] < ylo) ra1++;
    /* If Site A still sits tightly under a low spine on 64m, slide it off the spine
     * column and expand height to guarantee the r=2.6m core stays strictly inside. */
    if (sy1[ra1] - sy0[ra0] + 1 < 7) {
        if (ca_hits_spine) {
            if (ca0 >= 4) { ca1 = ca0 - 2; ca0 = ca1; }
            else if (ca1 + 2 <= n_sx - 3) { ca0 = ca1 + 2; ca1 = ca0; }
            while (sx1[ca1] - sx0[ca0] + 1 < min_sa_w && ca1 + 1 < sc_mid) ca1++;
            while (sx1[ca1] - sx0[ca0] + 1 < min_sa_w && ca0 - 1 > sc_mid && ca0 - 1 >= 2) ca0--;
        }
        while (sy1[ra1] - sy0[ra0] + 1 < 7 && ra1 + 1 < mid_r && ra1 + 1 <= n_sy - 4) ra1++;
    }
    int pa_h = sy1[ra1] - sy0[ra0] + 1;
    int pa_w = sx1[ca1] - sx0[ca0] + 1;
    int pa_min = (pa_h < pa_w) ? pa_h : pa_w;
    float max_ar = 0.5f * floorf((float)pa_min);
    if (max_ar < 4.5f) max_ar = 4.5f;
    if (site_a_r > max_ar) site_a_r = max_ar;

    int cb0 = rng_range(mrng, ca_lo, ca_hi);
    if (cb0 % 2 == 1) cb0 = (cb0 + 1 <= ca_hi) ? cb0 + 1 : cb0 - 1;
    int cb1 = cb0;
    while (sx1[cb1] - sx0[cb0] + 1 < min_sb_w && cb1 + 1 <= n_sx - 2) cb1++;
    while (sx1[cb1] - sx0[cb0] + 1 < min_sb_w && cb0 - 1 >= 2) cb0--;
    int rb1 = n_sy - 2;
    int rb0 = rb1;
    int cb_hits_spine = (cb0 <= sc_mid && sc_mid <= cb1);
    while (sy1[rb1] - sy0[rb0] + 1 < min_sb_w && rb0 - 1 >= 3) {
        if (cb_hits_spine && sy0[rb0 - 1] <= yhi) break;
        if (!cb_hits_spine && rb0 - 1 <= mid_r) break;
        rb0--;
    }
    if (sy1[rb1] - sy0[rb0] + 1 < 7 && rb0 - 1 >= 3 && sy0[rb0 - 1] > yhi) rb0--;
    if (sy1[rb1] - sy0[rb0] + 1 < 7) {
        if (cb_hits_spine) {
            if (cb0 >= 4) { cb1 = cb0 - 2; cb0 = cb1; }
            else if (cb1 + 2 <= n_sx - 3) { cb0 = cb1 + 2; cb1 = cb0; }
            while (sx1[cb1] - sx0[cb0] + 1 < min_sb_w && cb1 + 1 < sc_mid) cb1++;
            while (sx1[cb1] - sx0[cb0] + 1 < min_sb_w && cb0 - 1 > sc_mid && cb0 - 1 >= 2) cb0--;
        }
        while (sy1[rb1] - sy0[rb0] + 1 < 7 && rb0 - 1 > mid_r && rb0 - 1 >= 3) rb0--;
    }
    int pb_h = sy1[rb1] - sy0[rb0] + 1;
    int pb_w = sx1[cb1] - sx0[cb0] + 1;
    int pb_min = (pb_h < pb_w) ? pb_h : pb_w;
    float max_br = 0.5f * floorf((float)pb_min);
    if (max_br < 4.5f) max_br = 4.5f;
    if (site_b_r > max_br) site_b_r = max_br;

    env->site_a_x = 0.5f * (float)(sx0[ca0] + sx1[ca1] + 1);
    env->site_a_y = 0.5f * (float)(sy0[ra0] + sy1[ra1] + 1);
    env->site_a_r = site_a_r;
    env->site_b_x = 0.5f * (float)(sx0[cb0] + sx1[cb1] + 1);
    env->site_b_y = 0.5f * (float)(sy0[rb0] + sy1[rb1] + 1);
    env->site_b_r = site_b_r;

    /* Build coarse open mask: all alley intersections & alley segments initially open. */
    uint8_t open_cell[21][21];
    uint8_t locked_open[21][21];
    uint8_t spine_cell[21][21];
    for (int r = 0; r < n_sy; ++r) {
        for (int c = 0; c < n_sx; ++c) {
            open_cell[r][c] = (uint8_t)((r % 2 == 1) || (c % 2 == 1));
            locked_open[r][c] = 0u;
            spine_cell[r][c] = 0u;
        }
    }

    /* Carve spawn alcoves & site plazas into coarse mask and lock them open. */
    int b_cx_max = (bx1 > sx1[0]) ? 1 : 0;
    for (int r = b_ry0; r <= b_ry1; ++r) {
        for (int c = 0; c <= b_cx_max; ++c) { open_cell[r][c] = 1u; locked_open[r][c] = 1u; }
    }
    int r_cx_min = (rx0 < sx0[n_sx - 1]) ? (n_sx - 2) : (n_sx - 1);
    for (int r = r_ry0; r <= r_ry1; ++r) {
        for (int c = r_cx_min; c < n_sx; ++c) { open_cell[r][c] = 1u; locked_open[r][c] = 1u; }
    }
    for (int r = ra0; r <= ra1; ++r) {
        for (int c = ca0; c <= ca1; ++c) { open_cell[r][c] = 1u; locked_open[r][c] = 1u; }
    }
    for (int r = rb0; r <= rb1; ++r) {
        for (int c = cb0; c <= cb1; ++c) { open_cell[r][c] = 1u; locked_open[r][c] = 1u; }
    }

    /* Seal the central anti-SpLOS spine across all rows touching [ylo..yhi]. */
    for (int r = spine_r0; r <= spine_r1; ++r) {
        open_cell[r][sc_mid] = 0u;
        spine_cell[r][sc_mid] = 1u;
    }

    /* Lock primary retake backbone loops open:
     * upper alley (ry=1), lower alley (ry=n_sy-2), west/east connectors (cx=1, cx=n_sx-2),
     * plus vertical connectors down from Site A/B side alleys toward the center. */
    for (int c = 1; c <= n_sx - 2; ++c) {
        if (!spine_cell[1][c])        { open_cell[1][c] = 1u;        locked_open[1][c] = 1u; }
        if (!spine_cell[n_sy - 2][c]) { open_cell[n_sy - 2][c] = 1u; locked_open[n_sy - 2][c] = 1u; }
    }
    for (int r = 1; r <= n_sy - 2; ++r) {
        open_cell[r][1] = 1u;        locked_open[r][1] = 1u;
        open_cell[r][n_sx - 2] = 1u; locked_open[r][n_sx - 2] = 1u;
    }
    /* Secondary mid-horizontal east/west loop linking spawns into inner columns. */
    for (int c = sc_mid + 1; c <= n_sx - 2; ++c) {
        open_cell[mid_r][c] = 1u; locked_open[mid_r][c] = 1u;
    }
    for (int c = 1; c <= sc_mid - 1; ++c) {
        open_cell[mid_r][c] = 1u; locked_open[mid_r][c] = 1u;
    }
    /* Lock vertical alleys adjacent to Site A and Site B leading to mid_r (2nd retake path!). */
    int sa_vc = (ca1 + 1 <= n_sx - 2) ? (ca1 + 1) : (ca0 - 1);
    if (sa_vc % 2 == 0) sa_vc = (sa_vc + 1 <= n_sx - 2) ? sa_vc + 1 : sa_vc - 1;
    for (int r = ra0; r <= mid_r; ++r) {
        if (!spine_cell[r][sa_vc]) { open_cell[r][sa_vc] = 1u; locked_open[r][sa_vc] = 1u; }
    }
    int sb_vc = (cb1 + 1 <= n_sx - 2) ? (cb1 + 1) : (cb0 - 1);
    if (sb_vc % 2 == 0) sb_vc = (sb_vc + 1 <= n_sx - 2) ? sb_vc + 1 : sb_vc - 1;
    for (int r = mid_r; r <= rb1; ++r) {
        if (!spine_cell[r][sb_vc]) { open_cell[r][sb_vc] = 1u; locked_open[r][sb_vc] = 1u; }
    }
    /* Also keep the opposite side vertical alley flanking each site open to upper/lower lane. */
    if (ca0 - 1 >= 1 && ca0 - 1 <= n_sx - 2) {
        int vc = ((ca0 - 1) % 2 == 1) ? (ca0 - 1) : (ca0 - 2);
        if (vc >= 1) {
            for (int r = 1; r <= mid_r; ++r) {
                if (!spine_cell[r][vc]) { open_cell[r][vc] = 1u; locked_open[r][vc] = 1u; }
            }
        }
    }
    if (cb0 - 1 >= 1 && cb0 - 1 <= n_sx - 2) {
        int vc = ((cb0 - 1) % 2 == 1) ? (cb0 - 1) : (cb0 - 2);
        if (vc >= 1) {
            for (int r = mid_r; r <= n_sy - 2; ++r) {
                if (!spine_cell[r][vc]) { open_cell[r][vc] = 1u; locked_open[r][vc] = 1u; }
            }
        }
    }

    /* Randomly merge adjacent blocks by sealing ~12-18% of unlocked interior alley segments
     * (never disconnecting the coarse graph), keeping density inside ~28-48%. */
    uint8_t vis[21][21];
    int total_open = ts_proc_coarse_reachable(open_cell, n_sx, n_sy, 1, 1, vis);
    int inner_close_prob = (dim >= 96) ? 12 : 18;
    int outer_close_prob = 42;
    for (int r = 0; r < n_sy; ++r) {
        for (int c = 0; c < n_sx; ++c) {
            if (!open_cell[r][c] || locked_open[r][c]) continue;
            int is_seg = ((r % 2 == 0) && (c % 2 == 1)) || ((r % 2 == 1) && (c % 2 == 0));
            if (!is_seg) continue;
            int close_prob = (r == 0 || r == n_sy - 1 || c == 0 || c == n_sx - 1) ? outer_close_prob : inner_close_prob;
            if (rng_range(mrng, 0, 99) >= close_prob) continue;
            open_cell[r][c] = 0u;
            int reach = ts_proc_coarse_reachable(open_cell, n_sx, n_sy, 1, 1, vis);
            if (reach != total_open - 1) {
                open_cell[r][c] = 1u;
            } else {
                total_open--;
            }
        }
    }
    /* Close any outer-border dead-end spurs that touch no locked cell (boosts border mass). */
    ts_proc_coarse_reachable(open_cell, n_sx, n_sy, 1, 1, vis);
    for (int r = 0; r < n_sy; ++r) {
        for (int c = 0; c < n_sx; ++c) {
            if (open_cell[r][c] && !vis[r][c]) open_cell[r][c] = 0u;
        }
    }

    /* Materialize carved cells onto the tile grid! */
    for (int r = 0; r < n_sy; ++r) {
        for (int c = 0; c < n_sx; ++c) {
            if (open_cell[r][c]) {
                ts_carve_rect_dim(tiles, dim, sx0[c], sy0[r], sx1[c], sy1[r]);
            }
        }
    }
    /* Ensure exact spawn pad interiors are carved cleanly (in case x0=3 left x=1..2 wall). */
    ts_carve_rect_dim(tiles, dim, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1);
    ts_carve_rect_dim(tiles, dim, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1);

    /* Ensure solid walls remain intact inside central anti-SpLOS band (defense in depth). */
    ts_fill_rect_dim(tiles, dim, sx0[sc_mid], ylo, sx1[sc_mid], yhi, TS_TILE_WALL);

    /* Carve breachable 2-door rooms inside eligible untouched solid blocks
     * (bw>=8 && bh>=5 for N/S opposing doors, bh>=8 && bw>=5 for E/W opposing doors,
     * plus adjacent-face corner doors if doors_placed < 2). */
    int doors_placed = 0;
    for (int r = 2; r < n_sy - 2; r += 2) {
        for (int c = 2; c < n_sx - 2; c += 2) {
            if (open_cell[r][c] || spine_cell[r][c]) continue;
            if (c == sc_mid) continue;
            int bx_lo = sx0[c], bx_hi = sx1[c];
            int by_lo = sy0[r], by_hi = sy1[r];
            int bw = bx_hi - bx_lo + 1;
            int bh = by_hi - by_lo + 1;
            int can_ns = (bw >= 8 && bh >= 5) && open_cell[r - 1][c] && open_cell[r + 1][c];
            int can_ew = (bh >= 8 && bw >= 5) && open_cell[r][c - 1] && open_cell[r][c + 1];
            int can_corner = (bw >= 8 && bh >= 8) &&
                             (open_cell[r - 1][c] || open_cell[r + 1][c]) &&
                             (open_cell[r][c - 1] || open_cell[r][c + 1]);
            if (!can_ns && !can_ew && !(doors_placed < 2 && can_corner)) continue;
            if (doors_placed >= ((dim >= 96) ? 10 : 6)) continue;
            if (doors_placed >= 4 && rng_range(mrng, 0, 1) == 0) continue;

            /* Hollow interior leaving 1-tile perimeter walls flush with surrounding alleys. */
            ts_carve_rect_dim(tiles, dim, bx_lo + 1, by_lo + 1, bx_hi - 1, by_hi - 1);
            int room_doors = 0;
            if (can_ns) {
                int lo = bx_lo + 3, hi = bx_hi - 4;
                if (hi >= lo) {
                    int dn = rng_range(mrng, lo, hi);
                    int ds = rng_range(mrng, lo, hi);
                    if (ts_proc_can_place_h_door(tiles, dim, dn, by_lo)) {
                        ts_place_h_door_dim(tiles, dim, dn, by_lo); room_doors++;
                    }
                    if (ts_proc_can_place_h_door(tiles, dim, ds, by_hi)) {
                        ts_place_h_door_dim(tiles, dim, ds, by_hi); room_doors++;
                    }
                }
            }
            if (can_ew && room_doors < 2) {
                int lo = by_lo + 3, hi = by_hi - 4;
                if (hi >= lo) {
                    int dw = rng_range(mrng, lo, hi);
                    int de = rng_range(mrng, lo, hi);
                    if (ts_proc_can_place_v_door(tiles, dim, bx_lo, dw)) {
                        ts_place_v_door_dim(tiles, dim, bx_lo, dw); room_doors++;
                    }
                    if (ts_proc_can_place_v_door(tiles, dim, bx_hi, de)) {
                        ts_place_v_door_dim(tiles, dim, bx_hi, de); room_doors++;
                    }
                }
            }
            if (can_corner && room_doors < 2) {
                int hx_lo = bx_lo + 3, hx_hi = bx_hi - 4;
                int vy_lo = by_lo + 3, vy_hi = by_hi - 4;
                if (hx_hi >= hx_lo && room_doors < 2 && open_cell[r - 1][c]) {
                    int dn = rng_range(mrng, hx_lo, hx_hi);
                    if (ts_proc_can_place_h_door(tiles, dim, dn, by_lo)) {
                        ts_place_h_door_dim(tiles, dim, dn, by_lo); room_doors++;
                    }
                } else if (hx_hi >= hx_lo && room_doors < 2 && open_cell[r + 1][c]) {
                    int ds = rng_range(mrng, hx_lo, hx_hi);
                    if (ts_proc_can_place_h_door(tiles, dim, ds, by_hi)) {
                        ts_place_h_door_dim(tiles, dim, ds, by_hi); room_doors++;
                    }
                }
                if (vy_hi >= vy_lo && room_doors < 2 && open_cell[r][c - 1]) {
                    int dw = rng_range(mrng, vy_lo, vy_hi);
                    if (ts_proc_can_place_v_door(tiles, dim, bx_lo, dw)) {
                        ts_place_v_door_dim(tiles, dim, bx_lo, dw); room_doors++;
                    }
                } else if (vy_hi >= vy_lo && room_doors < 2 && open_cell[r][c + 1]) {
                    int de = rng_range(mrng, vy_lo, vy_hi);
                    if (ts_proc_can_place_v_door(tiles, dim, bx_hi, de)) {
                        ts_place_v_door_dim(tiles, dim, bx_hi, de); room_doors++;
                    }
                }
            }
            if (room_doors < 2) {
                /* Revert if clean opposing/corner framed doors did not fit. */
                ts_fill_rect_dim(tiles, dim, bx_lo, by_lo, bx_hi, by_hi, TS_TILE_WALL);
            } else {
                doors_placed += room_doors;
                /* Protect hollow room perimeter & doors from subsequent alcove carving. */
                open_cell[r][c] = 1u;
            }
        }
    }

    /* Carve flanking alcoves (3..4 wide, 3 deep) inside remaining solid blocks. */
    for (int r = 0; r < n_sy; r += 2) {
        for (int c = 2; c < n_sx - 2; c += 2) {
            if (open_cell[r][c] || c == sc_mid) continue;
            if (rng_range(mrng, 0, 1) != 0) continue;
            int bx_lo = sx0[c], bx_hi = sx1[c];
            int by_lo = sy0[r], by_hi = sy1[r];
            int bw = bx_hi - bx_lo + 1;
            int bh = by_hi - by_lo + 1;
            if (bw < 6 || bh < 6) continue;
            /* Check which side borders an open alley (avoid carving into closed wall). */
            if (r > 0 && open_cell[r - 1][c] && bh >= 6) {
                int aw = rng_range(mrng, 3, (bw - 2 >= 4) ? 4 : 3);
                if (bx_hi - bx_lo + 1 >= aw + 2) {
                    int ax0 = rng_range(mrng, bx_lo + 1, bx_hi - aw);
                    ts_carve_rect_dim(tiles, dim, ax0, by_lo, ax0 + aw - 1, by_lo + 2);
                }
            } else if (r + 1 < n_sy && open_cell[r + 1][c] && bh >= 6) {
                int aw = rng_range(mrng, 3, (bw - 2 >= 4) ? 4 : 3);
                if (bx_hi - bx_lo + 1 >= aw + 2) {
                    int ax0 = rng_range(mrng, bx_lo + 1, bx_hi - aw);
                    ts_carve_rect_dim(tiles, dim, ax0, by_hi - 2, ax0 + aw - 1, by_hi);
                }
            }
        }
    }

    /* Wall-attached LOW_COVER buttresses/spurs & THIN_COVER stacks along wide alleys. */
    int target_low  = (dim >= 96) ? 28 : 16;
    int target_thin = (dim >= 96) ? 40 : 20;
    ts_proc_attach_wall_cover(tiles, env, sp, dim, mrng, target_low, target_thin);

    /* Add a small number of clean freestanding site-ring LOW_COVER strips. */
    int sax = (int)env->site_a_x, say = (int)env->site_a_y;
    int sbx = (int)env->site_b_x, sby = (int)env->site_b_y;
    ts_proc_safe_low_v(tiles, env, sp, dim, sax - 4, say - 1, say + 1);
    ts_proc_safe_low_v(tiles, env, sp, dim, sax + 4, say - 1, say + 1);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx - 4, sby - 1, sby + 1);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx + 4, sby - 1, sby + 1);
}

/* Archetype 5: Colonnade & Wall-Attached Cover
 * Thick border-carved perimeter mass & buttresses framing an open tactical hall
 * populated with staggered 1x1/2x2 pillar grids (>= 3-tile bypass clearance),
 * anti-SpLOS central gallery spine, 2 breachable framed-door side rooms, and
 * dense wall-attached LOW_COVER / THIN_COVER stacks along non-choke wall faces. */
TS_HD TS_NOINLINE static void ts_proc_arch5_colonnade_cover(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);
    ts_proc_init_spawns_and_sites(env, sp, dim, mrng);

    /* Varied site radii (4.5..6.5m) with mild asymmetric X offsets. */
    env->site_a_r = 4.5f + 0.5f * (float)rng_range(mrng, 0, 4);
    env->site_b_r = 4.5f + 0.5f * (float)rng_range(mrng, 0, 4);

    /* Perimeter border-carved mass (recessed N/S wall bastions + W/E corner piers)
     * strictly leaving spawn pads and site discs clear. */
    int edge_d = (dim >= 96) ? rng_range(mrng, 3, 6) : rng_range(mrng, 2, 4);
    int n_bastions = (dim >= 96) ? 6 : 4;
    for (int i = 0; i < n_bastions; ++i) {
        int seg_w = rng_range(mrng, (dim >= 96) ? 8 : 6, (dim >= 96) ? 16 : 10);
        int bx0 = rng_range(mrng, sp->blue_x1 + 4, sp->red_x0 - 4 - seg_w);
        int d_top = rng_range(mrng, edge_d, edge_d + ((dim >= 96) ? 5 : 3));
        if (ts_proc_clear_of_zones_ex(env, sp, bx0, 1, bx0 + seg_w, d_top, 3, 7, 0) &&
            ts_proc_rect_all_empty(tiles, dim, bx0 - 3, 1, bx0 + seg_w + 3, d_top + 3)) {
            ts_fill_rect_dim(tiles, dim, bx0, 1, bx0 + seg_w, d_top, TS_TILE_WALL);
        }
        int bx1 = rng_range(mrng, sp->blue_x1 + 4, sp->red_x0 - 4 - seg_w);
        int d_bot = rng_range(mrng, edge_d, edge_d + ((dim >= 96) ? 5 : 3));
        if (ts_proc_clear_of_zones_ex(env, sp, bx1, dim - 2 - d_bot, bx1 + seg_w, dim - 2, 3, 7, 0) &&
            ts_proc_rect_all_empty(tiles, dim, bx1 - 3, dim - 2 - d_bot - 3, bx1 + seg_w + 3, dim - 2)) {
            ts_fill_rect_dim(tiles, dim, bx1, dim - 2 - d_bot, bx1 + seg_w, dim - 2, TS_TILE_WALL);
        }
    }
    /* Solid corner blocks fused into W/E borders above and below spawns. */
    if (sp->blue_y0 >= 9) {
        ts_fill_rect_dim(tiles, dim, 1, 1, sp->blue_x1, sp->blue_y0 - 4, TS_TILE_WALL);
    }
    if (sp->blue_y1 <= dim - 10) {
        ts_fill_rect_dim(tiles, dim, 1, sp->blue_y1 + 4, sp->blue_x1, dim - 2, TS_TILE_WALL);
    }
    if (sp->red_y0 >= 9) {
        ts_fill_rect_dim(tiles, dim, sp->red_x0, 1, dim - 2, sp->red_y0 - 4, TS_TILE_WALL);
    }
    if (sp->red_y1 <= dim - 10) {
        ts_fill_rect_dim(tiles, dim, sp->red_x0, sp->red_y1 + 4, dim - 2, dim - 2, TS_TILE_WALL);
    }

    /* Central anti-SpLOS gallery spine with flanking colonnade piers. */
    int xm = dim / 2 + rng_range(mrng, -dim / 32, dim / 32);
    int xw0 = xm - ((dim >= 96) ? 2 : 1);
    int xw1 = xm + 1;
    int ylo = 0, yhi = 0;
    ts_proc_splos_y_band(sp, xw0, xw1, dim, &ylo, &yhi);
    ts_fill_rect_dim(tiles, dim, xw0, ylo, xw1, yhi, TS_TILE_WALL);
    /* Clamp enlarged site radii so the central spine never enters either site disc. */
    {
        float dxa = (env->site_a_x < (float)xw0) ? ((float)xw0 - env->site_a_x)
                  : ((env->site_a_x > (float)(xw1 + 1)) ? (env->site_a_x - (float)(xw1 + 1)) : 0.0f);
        float dya = (env->site_a_y < (float)ylo) ? ((float)ylo - env->site_a_y)
                  : ((env->site_a_y > (float)(yhi + 1)) ? (env->site_a_y - (float)(yhi + 1)) : 0.0f);
        float da = 0.5f * floorf(2.0f * sqrtf(dxa * dxa + dya * dya));
        if (da < 4.5f) da = 4.5f;
        if (env->site_a_r > da) env->site_a_r = da;

        float dxb = (env->site_b_x < (float)xw0) ? ((float)xw0 - env->site_b_x)
                  : ((env->site_b_x > (float)(xw1 + 1)) ? (env->site_b_x - (float)(xw1 + 1)) : 0.0f);
        float dyb = (env->site_b_y < (float)ylo) ? ((float)ylo - env->site_b_y)
                  : ((env->site_b_y > (float)(yhi + 1)) ? (env->site_b_y - (float)(yhi + 1)) : 0.0f);
        float db = 0.5f * floorf(2.0f * sqrtf(dxb * dxb + dyb * dyb));
        if (db < 4.5f) db = 4.5f;
        if (env->site_b_r > db) env->site_b_r = db;
    }

    /* Two breachable 2-door guardhouse rooms flanking mid (or upper/lower west/east). */
    int rw = (dim >= 96) ? rng_range(mrng, 10, 13) : 9;
    int rh = (dim >= 96) ? rng_range(mrng, 9, 11) : 9;
    int ux0 = ts_proc_clamp(sp->blue_x1 + 4, 4, xw0 - rw - 4);
    int uy0 = ts_proc_clamp(dim / 2 - rh / 2, 5, dim - rh - 6);
    int d_placed = 0;
    if (ts_proc_safe_door_room(tiles, env, sp, dim, ux0, uy0, ux0 + rw, uy0 + rh, 0, mrng)) d_placed++;
    int ex0 = xw1 + 5;
    if (ex0 + rw < sp->red_x0 - 4) {
        if (ts_proc_safe_door_room(tiles, env, sp, dim, ex0, uy0, ex0 + rw, uy0 + rh, 0, mrng)) d_placed++;
    }
    if (d_placed < 2) {
        int alt_y0 = 5;
        ts_proc_safe_door_room(tiles, env, sp, dim, sp->blue_x1 + 4, alt_y0,
                               sp->blue_x1 + 4 + rw, alt_y0 + rh, 1, mrng);
        ts_proc_safe_door_room(tiles, env, sp, dim, sp->red_x0 - 4 - rw, dim - 6 - rh,
                               sp->red_x0 - 4, dim - 6, 1, mrng);
    }

    /* Staggered 1x1 / 2x2 pillar colonnade across the remaining open hall.
     * Enforces >= 3 empty tiles on every side (via ts_proc_rect_all_empty halo=3)
     * so staggering NEVER introduces 1-tile, 2-tile, diagonal, or corner pinches. */
    int psize_mode = rng_range(mrng, 0, 2); /* 0=1x1, 1=2x2, 2=mixed */
    int gap_x = (dim >= 96) ? rng_range(mrng, 4, 6) : rng_range(mrng, 3, 5);
    int gap_y = (dim >= 96) ? rng_range(mrng, 4, 6) : rng_range(mrng, 3, 5);
    int base_ps = (psize_mode == 1) ? 2 : 1;
    int stride_x = base_ps + gap_x;
    int stride_y = base_ps + gap_y;
    int row_idx = 0;
    for (int py = 5; py < dim - 6; py += stride_y, ++row_idx) {
        int x_off = (row_idx % 2 == 1) ? (stride_x / 2) : 0;
        for (int px = sp->blue_x1 + 5 + x_off; px < sp->red_x0 - 6; px += stride_x) {
            if (rng_range(mrng, 0, 4) == 0) continue; /* keep occasional tactical clearings */
            int ps = (psize_mode == 2) ? rng_range(mrng, 1, 2) : base_ps;
            int px1 = px + ps - 1;
            int py1 = py + ps - 1;
            ts_proc_safe_wall_ex(tiles, env, sp, dim, px, py, px1, py1, 3, 2);
        }
    }

    /* Attach dense wall-attached LOW_COVER buttresses/spurs & THIN_COVER stacks
     * along perimeter bastions, corner piers, central spine, and room walls. */
    int target_low  = (dim >= 96) ? 30 : 18;
    int target_thin = (dim >= 96) ? 44 : 24;
    ts_proc_attach_wall_cover(tiles, env, sp, dim, mrng, target_low, target_thin);

    /* Minimal clean site-ring LOW_COVER strips where 3-tile halo fits. */
    int sax = (int)env->site_a_x, say = (int)env->site_a_y;
    int sbx = (int)env->site_b_x, sby = (int)env->site_b_y;
    int clen = (dim >= 96) ? 3 : 2;
    ts_proc_safe_low_v(tiles, env, sp, dim, sax - 4, say - 1, say - 1 + clen);
    ts_proc_safe_low_v(tiles, env, sp, dim, sax + 4, say - 1, say - 1 + clen);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx - 4, sby - 1, sby - 1 + clen);
    ts_proc_safe_low_v(tiles, env, sp, dim, sbx + 4, sby - 1, sby - 1 + clen);
}

/* Archetype 6: Border-Pocket & Tight Corridors
 * Starts solid, pushes 3-wall site alcoves flush against opposite outer borders,
 * routes strictly 3-tile-wide multi-bend corridors around a thick central bastion
 * (zero SpLOS by construction, >=2 doors-closed retake portals per site via the
 * upper/lower cross-connectors), shields spawns behind split-throat baffles, and
 * punches 2-door breachable vestibules with 1-tile door partitions through the
 * bastion flanks. Scales generally across dim in {64, 96, 112, 128} + D4 flips. */
TS_HD TS_NOINLINE static void ts_proc_arch6_border_pocket(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    const int mid = dim / 2;
    const int pa_h = (dim >= 96) ? rng_range(mrng, 11, 13) : 11;
    const int pb_h = (dim >= 96) ? rng_range(mrng, 11, 13) : 11;
    const int pa_w = (dim >= 96) ? rng_range(mrng, 13, 17) : rng_range(mrng, 13, 15);
    const int pb_w = (dim >= 96) ? rng_range(mrng, 13, 17) : rng_range(mrng, 13, 15);

    /* Site A pushed flush against North border (y=1..ay1), Site B against South border (by0..dim-2). */
    const int ay0 = 1;
    const int ay1 = ay0 + pa_h - 1;
    const int by1 = dim - 2;
    const int by0 = by1 - pb_h + 1;

    /* 3-tile-wide horizontal cross-corridors separated from pockets by >=2 solid wall rows. */
    const int u_extra = (dim >= 96) ? rng_range(mrng, 0, dim / 16) : 0;
    const int l_extra = (dim >= 96) ? rng_range(mrng, 0, dim / 16) : 0;
    const int r_u0 = ay1 + 3 + u_extra;
    const int r_u1 = r_u0 + 2;
    const int r_l1 = by0 - 3 - l_extra;
    const int r_l0 = r_l1 - 2;

    /* Split-throat spawn pads (7x15 = 105 tiles) strictly between r_u1+4 and r_l0-4. */
    const int sw = 6; /* width = 7 */
    const int sh = (dim >= 96) ? 16 : 14; /* height = 15..17 -> >=105 tiles */
    const int y_lo_pad = r_u1 + 4;
    const int y_hi_pad = r_l0 - 4 - sh;
    const int skew_max = (y_hi_pad - y_lo_pad) / 2;
    const int skew = (skew_max > 0) ? rng_range(mrng, -skew_max, skew_max) : 0;
    const int b_y0 = ts_proc_clamp(mid - sh / 2 + skew, y_lo_pad, y_hi_pad);
    const int r_y0 = ts_proc_clamp(mid - sh / 2 - skew, y_lo_pad, y_hi_pad);

    sp->blue_x0 = 3;
    sp->blue_x1 = 3 + sw; /* 9 */
    sp->blue_y0 = b_y0;
    sp->blue_y1 = b_y0 + sh;
    sp->blue_aim = 0.0f;

    sp->red_x1 = dim - 4;
    sp->red_x0 = sp->red_x1 - sw;
    sp->red_y0 = r_y0;
    sp->red_y1 = r_y0 + sh;
    sp->red_aim = TS_PI;
    sp->use_legacy_map0 = 0u;

    /* Asymmetric site X centers keeping >=6 tiles west/east of outer vertical corridor legs. */
    const int min_ax0 = sp->blue_x1 + 10; /* leaves room for c_bu(7..9) + 3 wall + c_a_w(3) + 3 wall */
    const int max_ax1 = sp->red_x0 - 10;
    int ax_c_lo = min_ax0 + pa_w / 2;
    int ax_c_hi = max_ax1 - (pa_w - pa_w / 2 - 1);
    if (ax_c_hi < ax_c_lo) ax_c_lo = ax_c_hi = mid;
    int ax_c = rng_range(mrng, ax_c_lo, ax_c_hi);
    int bx_c_lo = min_ax0 + pb_w / 2;
    int bx_c_hi = max_ax1 - (pb_w - pb_w / 2 - 1);
    if (bx_c_hi < bx_c_lo) bx_c_lo = bx_c_hi = mid;
    int bx_c = rng_range(mrng, bx_c_lo, bx_c_hi);
    /* Nudge sites modestly apart horizontally when space allows. */
    if (dim >= 96 && abs(ax_c - bx_c) < dim / 10) {
        if (ax_c < mid && bx_c + dim / 10 <= bx_c_hi) bx_c += dim / 10;
        else if (ax_c >= mid && bx_c - dim / 10 >= bx_c_lo) bx_c -= dim / 10;
    }

    const int ax0 = ts_proc_clamp(ax_c - pa_w / 2, sp->blue_x1 + 8, sp->red_x0 - 8 - pa_w + 1);
    const int ax1 = ax0 + pa_w - 1;
    const int bx0 = ts_proc_clamp(bx_c - pb_w / 2, sp->blue_x1 + 8, sp->red_x0 - 8 - pb_w + 1);
    const int bx1 = bx0 + pb_w - 1;

    float max_ar = (float)((pa_h < pa_w) ? pa_h : pa_w) * 0.5f;
    float max_br = (float)((pb_h < pb_w) ? pb_h : pb_w) * 0.5f;
    float sr_a = (max_ar >= 5.0f && rng_range(mrng, 0, 1) == 1) ? 5.0f : 4.5f;
    float sr_b = (max_br >= 5.0f && rng_range(mrng, 0, 1) == 1) ? 5.0f : 4.5f;
    if (sr_a > 0.5f * floorf(2.0f * max_ar)) sr_a = 4.5f;
    if (sr_b > 0.5f * floorf(2.0f * max_br)) sr_b = 4.5f;

    env->site_a_x = 0.5f * (float)(ax0 + ax1 + 1);
    env->site_a_y = 0.5f * (float)(ay0 + ay1 + 1);
    env->site_a_r = sr_a;
    env->site_b_x = 0.5f * (float)(bx0 + bx1 + 1);
    env->site_b_y = 0.5f * (float)(by0 + by1 + 1);
    env->site_b_r = sr_b;

    /* Carve spawns and 3-wall border-pushed site alcoves. */
    ts_carve_rect_dim(tiles, dim, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1);
    ts_carve_rect_dim(tiles, dim, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1);
    ts_carve_rect_dim(tiles, dim, ax0, ay0, ax1, ay1);
    ts_carve_rect_dim(tiles, dim, bx0, by0, bx1, by1);

    /* Split-throat vertical spawn exits (East/West faces stay sealed as anti-SpLOS baffles). */
    const int c_bu0 = sp->blue_x1 - 2, c_bu1 = sp->blue_x1;
    const int c_ru0 = sp->red_x0,      c_ru1 = sp->red_x0 + 2;
    ts_carve_rect_dim(tiles, dim, c_bu0, r_u0, c_bu1, sp->blue_y0 - 1);
    ts_carve_rect_dim(tiles, dim, c_bu0, sp->blue_y1 + 1, c_bu1, r_l1);
    ts_carve_rect_dim(tiles, dim, c_ru0, r_u0, c_ru1, sp->red_y0 - 1);
    ts_carve_rect_dim(tiles, dim, c_ru0, sp->red_y1 + 1, c_ru1, r_l1);

    /* 3-tile upper & lower cross-corridors (guaranteed above/below spawn-to-spawn ray band). */
    ts_carve_rect_dim(tiles, dim, c_bu0, r_u0, c_ru1, r_u1);
    ts_carve_rect_dim(tiles, dim, c_bu0, r_l0, c_ru1, r_l1);

    /* Multi-bend 3-tile entries flanking Site A (West & East) and Site B (West & East).
     * West/East legs keep >=2 solid wall tiles from Site A/B walls and spawn legs. */
    const int c_aw0 = ax0 - 5, c_aw1 = ax0 - 3;
    const int c_ae0 = ax1 + 3, c_ae1 = ax1 + 5;
    ts_carve_rect_dim(tiles, dim, c_aw0, ay1 - 2, c_aw1, r_u0 - 1);
    ts_carve_rect_dim(tiles, dim, c_aw1 + 1, ay1 - 2, ax0 - 1, ay1);
    ts_carve_rect_dim(tiles, dim, c_ae0, ay1 - 2, c_ae1, r_u0 - 1);
    ts_carve_rect_dim(tiles, dim, ax1 + 1, ay1 - 2, c_ae0 - 1, ay1);

    const int c_bw0 = bx0 - 5, c_bw1 = bx0 - 3;
    const int c_be0 = bx1 + 3, c_be1 = bx1 + 5;
    ts_carve_rect_dim(tiles, dim, c_bw0, r_l1 + 1, c_bw1, by0 + 2);
    ts_carve_rect_dim(tiles, dim, c_bw1 + 1, by0, bx0 - 1, by0 + 2);
    ts_carve_rect_dim(tiles, dim, c_be0, r_l1 + 1, c_be1, by0 + 2);
    ts_carve_rect_dim(tiles, dim, bx1 + 1, by0, c_be0 - 1, by0 + 2);

    /* West & East 2-door breachable vestibules piercing the central bastion (1-tile door partitions).
     * Kept strictly separated from the outer spawn columns (x=sp->blue_x1+3) and the central
     * anti-SpLOS spine ([mid-3..mid+3]). */
    const int vy0 = r_u1 + 2;
    const int vy1 = r_l0 - 2;
    if (vy1 - vy0 >= 8) {
        const int w_rx0 = sp->blue_x1 + 3;
        const int w_rx1 = ts_proc_clamp(mid - 5, w_rx0 + 9, mid - 5);
        if (w_rx1 - w_rx0 >= 8) {
            ts_carve_rect_dim(tiles, dim, w_rx0, vy0, w_rx1, vy1);
            int dx_n = rng_range(mrng, w_rx0 + 2, w_rx1 - 3);
            int dx_s = rng_range(mrng, w_rx0 + 2, w_rx1 - 3);
            if (ts_proc_can_place_h_door(tiles, dim, dx_n, vy0 - 1)) ts_place_h_door_dim(tiles, dim, dx_n, vy0 - 1);
            if (ts_proc_can_place_h_door(tiles, dim, dx_s, vy1 + 1)) ts_place_h_door_dim(tiles, dim, dx_s, vy1 + 1);
        }
        const int e_rx1 = sp->red_x0 - 3;
        const int e_rx0 = ts_proc_clamp(mid + 5, mid + 5, e_rx1 - 9);
        if (e_rx1 - e_rx0 >= 8) {
            ts_carve_rect_dim(tiles, dim, e_rx0, vy0, e_rx1, vy1);
            int dx_n = rng_range(mrng, e_rx0 + 2, e_rx1 - 3);
            int dx_s = rng_range(mrng, e_rx0 + 2, e_rx1 - 3);
            if (ts_proc_can_place_h_door(tiles, dim, dx_n, vy0 - 1)) ts_place_h_door_dim(tiles, dim, dx_n, vy0 - 1);
            if (ts_proc_can_place_h_door(tiles, dim, dx_s, vy1 + 1)) ts_place_h_door_dim(tiles, dim, dx_s, vy1 + 1);
        }
    }

    /* Optional outer-flank tight 3-tile side alcoves on larger maps (1-turn ambush pockets). */
    if (dim >= 96) {
        if (r_u0 >= 12) {
            int ox_w = ts_proc_clamp(c_bu0 + rng_range(mrng, 0, 2), 3, ax0 - 11);
            if (ox_w + 2 <= ax0 - 9) {
                ts_carve_rect_dim(tiles, dim, ox_w, r_u0 - 6, ox_w + 2, r_u0 - 1);
            }
            int ox_e = ts_proc_clamp(c_ru0 - rng_range(mrng, 0, 2), ax1 + 9, dim - 6);
            if (ox_e >= ax1 + 9) {
                ts_carve_rect_dim(tiles, dim, ox_e, r_u0 - 6, ox_e + 2, r_u0 - 1);
            }
        }
        if (dim - 2 - r_l1 >= 11) {
            int ox_w = ts_proc_clamp(c_bu0 + rng_range(mrng, 0, 2), 3, bx0 - 11);
            if (ox_w + 2 <= bx0 - 9) {
                ts_carve_rect_dim(tiles, dim, ox_w, r_l1 + 1, ox_w + 2, r_l1 + 6);
            }
            int ox_e = ts_proc_clamp(c_ru0 - rng_range(mrng, 0, 2), bx1 + 9, dim - 6);
            if (ox_e >= bx1 + 9) {
                ts_carve_rect_dim(tiles, dim, ox_e, r_l1 + 1, ox_e + 2, r_l1 + 6);
            }
        }
    }

    /* Re-assert solid central anti-SpLOS band across [mid-2..mid+2] (defense in depth). */
    {
        int ylo_s = 0, yhi_s = 0;
        ts_proc_splos_y_band(sp, mid - 2, mid + 2, dim, &ylo_s, &yhi_s);
        ts_fill_rect_dim(tiles, dim, mid - 2, ylo_s, mid + 2, yhi_s, TS_TILE_WALL);
    }

    /* Wall-attached LOW_COVER / THIN_COVER inside vestibules & wide pocket walls (pinch-free). */
    int target_low  = (dim >= 96) ? 20 : 12;
    int target_thin = (dim >= 96) ? 28 : 16;
    ts_proc_attach_wall_cover(tiles, env, sp, dim, mrng, target_low, target_thin);
}

/* Archetype 7: High-Detour Pocket Labyrinth
 * Pure generic architectural grammar (zero held-out inspection): starts solid,
 * builds long continuous 20-30m barrier slabs separating upper/lower halves
 * (high detour ratio dtAB ~ 1.4-1.8), carves 3-wall border pockets and (on
 * dim >= 96) 4-wall interior pockets with non-blocking interior pillars/cover
 * nubs (siteW = 2..4), routes 3-4 tile multi-bend offset corridors via inner
 * vertical switchback shafts, and inserts only 2-3 framed doors inside a single
 * flank vestibule (plus optional interior cross-partition) keeping doors-closed
 * reachability, >=2 retake portals per site, and zero tick-0 SpLOS intact. */
TS_HD TS_NOINLINE static void ts_proc_arch7_pocket_labyrinth(
    TSEnv *env, TSMapSpawns *sp, int dim, uint64_t mrng[2]
) {
    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    const int mid = dim / 2;
    const int cw = (dim >= 96 && rng_range(mrng, 0, 1) == 1) ? 4 : 3;

    /* Independently choose 3-wall border vs 4-wall interior pockets on dim >= 96. */
    const int a_interior = (dim >= 96) ? rng_range(mrng, 0, 1) : 0;
    const int b_interior = (dim >= 96) ? rng_range(mrng, 0, 1) : 0;

    const int pa_h = (dim >= 96) ? rng_range(mrng, 13, 16) : rng_range(mrng, 11, 12);
    const int pb_h = (dim >= 96) ? rng_range(mrng, 13, 16) : rng_range(mrng, 11, 12);
    const int pa_w = (dim >= 96) ? rng_range(mrng, 17, 21) : rng_range(mrng, 13, 15);
    const int pb_w = (dim >= 96) ? rng_range(mrng, 17, 21) : rng_range(mrng, 13, 15);

    const int a_back_wall = a_interior ? rng_range(mrng, 3, 5) : 0;
    const int b_back_wall = b_interior ? rng_range(mrng, 3, 5) : 0;

    const int ay0 = 1 + a_back_wall;
    const int ay1 = ay0 + pa_h - 1;
    const int by1 = dim - 2 - b_back_wall;
    const int by0 = by1 - pb_h + 1;

    /* Offset West & East horizontal ring corridors for multi-bend geometry. */
    const int u_base = ay1 + 3 + ((dim >= 96) ? rng_range(mrng, 0, dim / 24) : 0);
    const int l_base = by0 - 3 - ((dim >= 96) ? rng_range(mrng, 0, dim / 24) : 0);
    const int max_off = (dim >= 96) ? 4 : 0;
    const int r_uw0 = u_base + rng_range(mrng, 0, max_off);
    const int r_ue0 = u_base + rng_range(mrng, 0, max_off);
    const int r_uw1 = r_uw0 + cw - 1;
    const int r_ue1 = r_ue0 + cw - 1;
    const int r_u1_max = (r_uw1 > r_ue1) ? r_uw1 : r_ue1;

    const int r_lw1 = l_base - rng_range(mrng, 0, max_off);
    const int r_le1 = l_base - rng_range(mrng, 0, max_off);
    const int r_lw0 = r_lw1 - cw + 1;
    const int r_le0 = r_le1 - cw + 1;
    const int r_l0_min = (r_lw0 < r_le0) ? r_lw0 : r_le0;

    /* Split-throat spawn pads (7x15..17 >= 105 tiles) between ring corridors. */
    const int sw = 6;
    const int sh = (dim >= 96) ? 16 : 14;
    const int y_lo_pad = r_u1_max + 4;
    const int y_hi_pad = r_l0_min - 4 - sh;
    const int skew_max = (y_hi_pad - y_lo_pad) / 2;
    const int skew = (skew_max > 0) ? rng_range(mrng, -skew_max, skew_max) : 0;
    const int b_y0 = ts_proc_clamp(mid - sh / 2 + skew, y_lo_pad, y_hi_pad);
    const int r_y0 = ts_proc_clamp(mid - sh / 2 - skew, y_lo_pad, y_hi_pad);

    sp->blue_x0 = 3;
    sp->blue_x1 = 3 + sw;
    sp->blue_y0 = b_y0;
    sp->blue_y1 = b_y0 + sh;
    sp->blue_aim = 0.0f;

    sp->red_x1 = dim - 4;
    sp->red_x0 = sp->red_x1 - sw;
    sp->red_y0 = r_y0;
    sp->red_y1 = r_y0 + sh;
    sp->red_aim = TS_PI;
    sp->use_legacy_map0 = 0u;

    /* Vertical cross-bastion switchback shafts placed inward on dim >= 96 to tune
     * dtAB into ~1.4-1.8 while maintaining long 20-30m continuous central barriers. */
    const int max_in = (dim >= 96) ? ((dim >= 120) ? 18 : 10) : 0;
    const int x_shift_w = (max_in > 0) ? rng_range(mrng, 4, max_in) : 0;
    const int x_shift_e = (max_in > 0) ? rng_range(mrng, 4, max_in) : 0;
    const int s_w0 = (dim >= 96) ? (sp->blue_x1 + 1 + x_shift_w) : (sp->blue_x1 - cw + 1);
    const int s_w1 = s_w0 + cw - 1;
    const int s_e1 = (dim >= 96) ? (sp->red_x0 - 1 - x_shift_e) : (sp->red_x0 + cw - 1);
    const int s_e0 = s_e1 - cw + 1;

    /* Site X placement biased inside [s_w1 + 6 .. s_e0 - 6] for strong detour around spine. */
    const int site_min_x = ((s_w1 + cw + 4) > (sp->blue_x1 + 10)) ? (s_w1 + cw + 4) : (sp->blue_x1 + 10);
    const int site_max_x = ((s_e0 - cw - 4) < (sp->red_x0 - 10)) ? (s_e0 - cw - 4) : (sp->red_x0 - 10);
    int ax_lo = site_min_x;
    int ax_hi = site_max_x - pa_w + 1;
    if (ax_hi < ax_lo) {
        ax_lo = sp->blue_x1 + 8;
        ax_hi = sp->red_x0 - 8 - pa_w + 1;
    }
    int bx_lo = site_min_x;
    int bx_hi = site_max_x - pb_w + 1;
    if (bx_hi < bx_lo) {
        bx_lo = sp->blue_x1 + 8;
        bx_hi = sp->red_x0 - 8 - pb_w + 1;
    }
    int ax0 = rng_range(mrng, ax_lo, ax_hi);
    int bx0 = rng_range(mrng, bx_lo, bx_hi);
    if (ax_hi - ax_lo >= 10 && abs(ax0 - bx0) < 6) {
        if (ax0 < mid - pa_w / 2 && bx0 + 8 <= bx_hi) bx0 += 8;
        else if (bx0 - 8 >= bx_lo) bx0 -= 8;
    }
    const int ax1 = ax0 + pa_w - 1;
    const int bx1 = bx0 + pb_w - 1;

    /* Keep site radius within pocket bounds so 2.6m core stays clear of interior pillars. */
    float max_ar = (float)((pa_h < pa_w) ? pa_h : pa_w) * 0.5f;
    float max_br = (float)((pb_h < pb_w) ? pb_h : pb_w) * 0.5f;
    float sr_a = (max_ar >= 5.5f && rng_range(mrng, 0, 1) == 1) ? 5.5f : ((max_ar >= 5.0f) ? 5.0f : 4.5f);
    float sr_b = (max_br >= 5.5f && rng_range(mrng, 0, 1) == 1) ? 5.5f : ((max_br >= 5.0f) ? 5.0f : 4.5f);
    if (sr_a > 0.5f * floorf(2.0f * max_ar)) sr_a = 4.5f;
    if (sr_b > 0.5f * floorf(2.0f * max_br)) sr_b = 4.5f;

    env->site_a_x = 0.5f * (float)(ax0 + ax1 + 1);
    env->site_a_y = 0.5f * (float)(ay0 + ay1 + 1);
    env->site_a_r = sr_a;
    env->site_b_x = 0.5f * (float)(bx0 + bx1 + 1);
    env->site_b_y = 0.5f * (float)(by0 + by1 + 1);
    env->site_b_r = sr_b;

    /* Carve spawn pads and site pockets. */
    ts_carve_rect_dim(tiles, dim, sp->blue_x0, sp->blue_y0, sp->blue_x1, sp->blue_y1);
    ts_carve_rect_dim(tiles, dim, sp->red_x0, sp->red_y0, sp->red_x1, sp->red_y1);
    ts_carve_rect_dim(tiles, dim, ax0, ay0, ax1, ay1);
    ts_carve_rect_dim(tiles, dim, bx0, by0, bx1, by1);

    /* Non-blocking interior site pillars / cover nubs (THIN_COVER keeps structural-wall
     * radius clean for retake-portal geometry while staying >=3 tiles from every pocket wall
     * and outside the r=2.6m force-cleared core -> zero pinches!). */
    if (pa_w >= 17 && pa_h >= 13) {
        int px_l = ax0 + 3, px_r = ax1 - 4;
        int py_p = ay0 + 3;
        float scx = env->site_a_x, scy = env->site_a_y;
        int p1_ok = (fabsf((float)(px_l + 2) - scx) >= 3.2f || fabsf((float)(py_p + 2) - scy) >= 3.2f);
        if (p1_ok && rng_range(mrng, 0, 3) != 0) {
            ts_fill_rect_dim(tiles, dim, px_l, py_p, px_l + 1, py_p + 1, TS_TILE_THIN_COVER);
        }
        int p2_ok = (fabsf((float)px_r - scx) >= 3.2f || fabsf((float)(py_p + 2) - scy) >= 3.2f);
        if (p2_ok && rng_range(mrng, 0, 2) == 0) {
            ts_fill_rect_dim(tiles, dim, px_r, py_p, px_r + 1, py_p + 1, TS_TILE_THIN_COVER);
        }
    }
    if (pb_w >= 17 && pb_h >= 13) {
        int px_l = bx0 + 3, px_r = bx1 - 4;
        int py_p = by1 - 4;
        float scx = env->site_b_x, scy = env->site_b_y;
        int p1_ok = (fabsf((float)(px_l + 2) - scx) >= 3.2f || fabsf((float)py_p - scy) >= 3.2f);
        if (p1_ok && rng_range(mrng, 0, 3) != 0) {
            ts_fill_rect_dim(tiles, dim, px_l, py_p, px_l + 1, py_p + 1, TS_TILE_THIN_COVER);
        }
        int p2_ok = (fabsf((float)px_r - scx) >= 3.2f || fabsf((float)py_p - scy) >= 3.2f);
        if (p2_ok && rng_range(mrng, 0, 2) == 0) {
            ts_fill_rect_dim(tiles, dim, px_r, py_p, px_r + 1, py_p + 1, TS_TILE_THIN_COVER);
        }
    }

    /* Spawn exits into West/East shafts and offset multi-bend upper/lower rings. */
    const int c_bu0 = sp->blue_x1 - cw + 1, c_bu1 = sp->blue_x1;
    const int c_ru0 = sp->red_x0,           c_ru1 = sp->red_x0 + cw - 1;
    if (dim >= 96) {
        /* Blue exits horizontally from its spawn edge into the inward West shaft. */
        const int b_ex_y0 = sp->blue_y0;
        const int b_ex_y1 = sp->blue_y0 + cw - 1;
        const int b_ex2_y1 = sp->blue_y1;
        const int b_ex2_y0 = b_ex2_y1 - cw + 1;
        ts_carve_rect_dim(tiles, dim, sp->blue_x1 + 1, b_ex_y0, s_w1, b_ex_y1);
        ts_carve_rect_dim(tiles, dim, sp->blue_x1 + 1, b_ex2_y0, s_w1, b_ex2_y1);
        ts_carve_rect_dim(tiles, dim, s_w0, r_uw0, s_w1, r_lw1);

        const int r_ex_y0 = sp->red_y0;
        const int r_ex_y1 = sp->red_y0 + cw - 1;
        const int r_ex2_y1 = sp->red_y1;
        const int r_ex2_y0 = r_ex2_y1 - cw + 1;
        ts_carve_rect_dim(tiles, dim, s_e0, r_ex_y0, sp->red_x0 - 1, r_ex_y1);
        ts_carve_rect_dim(tiles, dim, s_e0, r_ex2_y0, sp->red_x0 - 1, r_ex2_y1);
        ts_carve_rect_dim(tiles, dim, s_e0, r_ue0, s_e1, r_le1);
    } else {
        ts_carve_rect_dim(tiles, dim, c_bu0, r_uw0, c_bu1, sp->blue_y0 - 1);
        ts_carve_rect_dim(tiles, dim, c_bu0, sp->blue_y1 + 1, c_bu1, r_lw1);
        ts_carve_rect_dim(tiles, dim, c_ru0, r_ue0, c_ru1, sp->red_y0 - 1);
        ts_carve_rect_dim(tiles, dim, c_ru0, sp->red_y1 + 1, c_ru1, r_le1);
    }

    /* Multi-bend approach legs flanking Site A (West & East).
     * West ring stops at Site A's West wall leg; East ring stops at Site A's East leg,
     * with both legs entering the pocket flush at [ay1 - cw + 1 .. ay1]. */
    const int c_aw0 = ax0 - cw - 2, c_aw1 = ax0 - 3;
    const int c_ae0 = ax1 + 3,      c_ae1 = ax1 + cw + 2;
    ts_carve_rect_dim(tiles, dim, s_w0, r_uw0, c_aw1, r_uw1);
    ts_carve_rect_dim(tiles, dim, c_aw0, ay1 - cw + 1, c_aw1, r_uw1);
    ts_carve_rect_dim(tiles, dim, c_aw1 + 1, ay1 - cw + 1, ax0 - 1, ay1);

    ts_carve_rect_dim(tiles, dim, c_ae0, r_ue0, s_e1, r_ue1);
    ts_carve_rect_dim(tiles, dim, c_ae0, ay1 - cw + 1, c_ae1, r_ue1);
    ts_carve_rect_dim(tiles, dim, ax1 + 1, ay1 - cw + 1, c_ae0 - 1, ay1);

    /* Multi-bend approach legs flanking Site B (West & East). */
    const int c_bw0 = bx0 - cw - 2, c_bw1 = bx0 - 3;
    const int c_be0 = bx1 + 3,      c_be1 = bx1 + cw + 2;
    ts_carve_rect_dim(tiles, dim, s_w0, r_lw0, c_bw1, r_lw1);
    ts_carve_rect_dim(tiles, dim, c_bw0, r_lw0, c_bw1, by0 + cw - 1);
    ts_carve_rect_dim(tiles, dim, c_bw1 + 1, by0, bx0 - 1, by0 + cw - 1);

    ts_carve_rect_dim(tiles, dim, c_be0, r_le0, s_e1, r_le1);
    ts_carve_rect_dim(tiles, dim, c_be0, r_le0, c_be1, by0 + cw - 1);
    ts_carve_rect_dim(tiles, dim, bx1 + 1, by0, c_be0 - 1, by0 + cw - 1);

    /* Single breachable 2-door vestibule piercing one flank of the thick central barrier
     * (2-3 doors total instead of 4-8 shortcut doors!). Pre-scans valid north & south
     * door slots BEFORE carving so zero 0-door caverns or 1-door dead-end chambers can
     * ever be created. Tries primary random side, then opposite flank if needed. */
    const int v_side0 = rng_range(mrng, 0, 1); /* 0 = west flank, 1 = east flank */
    const int add_3rd_door = (dim >= 96 && rng_range(mrng, 0, 2) == 0);
    for (int s_try = 0; s_try < 2; ++s_try) {
        const int v_side = (s_try == 0) ? v_side0 : (1 - v_side0);
        const int vy0 = (v_side == 0) ? (r_uw1 + 2) : (r_ue1 + 2);
        const int vy1 = (v_side == 0) ? (r_lw0 - 2) : (r_le0 - 2);
        int vx0 = (v_side == 0) ? (s_w1 + 3) : (mid + 5);
        int vx1 = (v_side == 0) ? (mid - 5)  : (s_e0 - 3);
        if (vy1 - vy0 < 8 || (vy0 - 1) < 4 || (vy1 + 1) >= dim - 4) continue;
        /* Shrink away from any offset corridor/pocket corner so 2-tile outer wall margins stay solid. */
        while (vx1 - vx0 >= 8) {
            int ok_l = 1;
            for (int y = vy0 - 1; y <= vy1 + 1 && ok_l; ++y) {
                for (int x = vx0 - 2; x <= vx0 - 1; ++x) {
                    if (x < 0 || x >= dim || y < 0 || y >= dim || tiles[y * TS_MAP_W + x] != TS_TILE_WALL) {
                        ok_l = 0; break;
                    }
                }
            }
            if (ok_l) break;
            ++vx0;
        }
        while (vx1 - vx0 >= 8) {
            int ok_r = 1;
            for (int y = vy0 - 1; y <= vy1 + 1 && ok_r; ++y) {
                for (int x = vx1 + 1; x <= vx1 + 2; ++x) {
                    if (x < 0 || x >= dim || y < 0 || y >= dim || tiles[y * TS_MAP_W + x] != TS_TILE_WALL) {
                        ok_r = 0; break;
                    }
                }
            }
            if (ok_r) break;
            --vx1;
        }
        int vest_solid = (vx1 - vx0 >= 8);
        for (int y = vy0; y <= vy1 && vest_solid; ++y) {
            for (int x = vx0; x <= vx1; ++x) {
                if (tiles[y * TS_MAP_W + x] != TS_TILE_WALL) { vest_solid = 0; break; }
            }
        }
        if (!vest_solid) continue;

        /* Pre-scan valid outer H-door candidates on vy0-1 (north) and vy1+1 (south) before carving. */
        int cand_n[64], cand_s[64];
        int n_cand_n = 0, n_cand_s = 0;
        int x_hi = vx1 - 3;
        for (int x = vx0 + 2; x <= x_hi; ++x) {
            if (x < 3 || x + 3 >= dim - 1) continue;
            if (tiles[(vy0 - 1) * TS_MAP_W + (x - 1)] == TS_TILE_WALL &&
                tiles[(vy0 - 1) * TS_MAP_W + x]       == TS_TILE_WALL &&
                tiles[(vy0 - 1) * TS_MAP_W + (x + 1)] == TS_TILE_WALL &&
                tiles[(vy0 - 1) * TS_MAP_W + (x + 2)] == TS_TILE_WALL &&
                ts_proc_rect_all_empty(tiles, dim, x - 2, vy0 - 4, x + 3, vy0 - 2) &&
                n_cand_n < 64) {
                cand_n[n_cand_n++] = x;
            }
            if (tiles[(vy1 + 1) * TS_MAP_W + (x - 1)] == TS_TILE_WALL &&
                tiles[(vy1 + 1) * TS_MAP_W + x]       == TS_TILE_WALL &&
                tiles[(vy1 + 1) * TS_MAP_W + (x + 1)] == TS_TILE_WALL &&
                tiles[(vy1 + 1) * TS_MAP_W + (x + 2)] == TS_TILE_WALL &&
                ts_proc_rect_all_empty(tiles, dim, x - 2, vy1 + 2, x + 3, vy1 + 4) &&
                n_cand_s < 64) {
                cand_s[n_cand_s++] = x;
            }
        }
        if (n_cand_n == 0 || n_cand_s == 0) continue;

        ts_carve_rect_dim(tiles, dim, vx0, vy0, vx1, vy1);
        int dx_n = cand_n[rng_range(mrng, 0, n_cand_n - 1)];
        int dx_s = cand_s[rng_range(mrng, 0, n_cand_s - 1)];
        int placed_n = 0, placed_s = 0;
        if (ts_proc_can_place_h_door(tiles, dim, dx_n, vy0 - 1)) {
            ts_place_h_door_dim(tiles, dim, dx_n, vy0 - 1);
            placed_n = 1;
        }
        if (ts_proc_can_place_h_door(tiles, dim, dx_s, vy1 + 1)) {
            ts_place_h_door_dim(tiles, dim, dx_s, vy1 + 1);
            placed_s = 1;
        }
        if (!(placed_n && placed_s)) {
            /* Defensive rollback (unreachable after exact pre-scan). */
            if (placed_n) ts_fill_rect_dim(tiles, dim, dx_n, vy0 - 1, dx_n + 1, vy0 - 1, TS_TILE_WALL);
            if (placed_s) ts_fill_rect_dim(tiles, dim, dx_s, vy1 + 1, dx_s + 1, vy1 + 1, TS_TILE_WALL);
            ts_fill_rect_dim(tiles, dim, vx0, vy0, vx1, vy1, TS_TILE_WALL);
            continue;
        }
        if (add_3rd_door && vy1 - vy0 >= 16) {
            int part_y = (vy0 + vy1) / 2;
            ts_fill_rect_dim(tiles, dim, vx0, part_y, vx1, part_y, TS_TILE_WALL);
            int cand_m[64];
            int n_cand_m = 0;
            for (int x = vx0 + 2; x <= x_hi && n_cand_m < 64; ++x) {
                if (ts_proc_can_place_h_door(tiles, dim, x, part_y)) cand_m[n_cand_m++] = x;
            }
            if (n_cand_m > 0) {
                ts_place_h_door_dim(tiles, dim, cand_m[rng_range(mrng, 0, n_cand_m - 1)], part_y);
            } else {
                ts_carve_rect_dim(tiles, dim, vx0, part_y, vx1, part_y);
            }
        }
        break;
    }

    /* Re-assert solid central anti-SpLOS barrier across [mid-2..mid+2] (defense in depth). */
    {
        int ylo_s = 0, yhi_s = 0;
        ts_proc_splos_y_band(sp, mid - 2, mid + 2, dim, &ylo_s, &yhi_s);
        ts_fill_rect_dim(tiles, dim, mid - 2, ylo_s, mid + 2, yhi_s, TS_TILE_WALL);
    }

    /* Wall-attached LOW_COVER / THIN_COVER along vestibule and pocket edges (pinch-free). */
    int target_low  = (dim >= 96) ? 18 : 10;
    int target_thin = (dim >= 96) ? 24 : 14;
    ts_proc_attach_wall_cover(tiles, env, sp, dim, mrng, target_low, target_thin);
}

TS_HD TS_NOINLINE static void ts_generate_proc_topology(TSEnv *env, TSMapSpawns *sp, int dim) {
    if (dim < 64) dim = 64;
    if (dim > TS_MAP_W) dim = TS_MAP_W;
    if (dim > TS_MAP_H) dim = TS_MAP_H;

    uint64_t mrng[2];
    uint8_t mid = ts_resolve_map_id_impl(&env->spec);
    uint64_t key = ((uint64_t)env->spec.map_seed << 32)
                 ^ ((uint64_t)(mid + 1u) * 0x9E3779B97F4A7C15ULL)
                 ^ 0xD1B54A32D192ED03ULL;
    rng_seed(mrng, key);

    /* 24 buckets: arch0..3 (4.2% each, 16.7% total), arch4 (20.8%),
     * arch5 (12.5%), arch6 (20.8%), arch7 (29.2%). */
    int arch = rng_range(mrng, 0, 23);
    switch (arch) {
        case 0:  ts_proc_arch0_compound(env, sp, dim, mrng);         break;
        case 1:  ts_proc_arch1_upockets(env, sp, dim, mrng);         break;
        case 2:  ts_proc_arch2_roomgrid(env, sp, dim, mrng);         break;
        case 3:  ts_proc_arch3_switchback(env, sp, dim, mrng);       break;
        case 4:
        case 5:
        case 6:
        case 7:
        case 8:  ts_proc_arch4_carved_blocks(env, sp, dim, mrng);    break;
        case 9:
        case 10:
        case 11: ts_proc_arch5_colonnade_cover(env, sp, dim, mrng);  break;
        case 12:
        case 13:
        case 14:
        case 15:
        case 16: ts_proc_arch6_border_pocket(env, sp, dim, mrng);    break;
        default: ts_proc_arch7_pocket_labyrinth(env, sp, dim, mrng); break;
    }
    ts_finalize_map_dim(env, sp, dim);
}

#endif /* TACTISWARM_MAPS_PROC_H */
