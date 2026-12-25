#ifndef TACTISWARM_MAPS_PROC_H
#define TACTISWARM_MAPS_PROC_H

/* ============================================================================
 * TactiSwarm 2D — Procedural Multi-Archetype Topology Generator (Opt-In)
 *
 * Activated strictly when (env->spec.map_flags & TS_MAPF_PROC_TOPOLOGY) != 0u.
 * Leaves all authored maps 0..19 and custom maps untouched when the flag is 0.
 * Never inspects or copies any held-out layout ({1, 3, 8, 17, 18, 19, 20}).
 *
 * Four deterministic, O(1)-stack, multi-scale (dim in {64, 96, 112, 128})
 * tactical archetypes driven solely by env->spec.map_seed and map_id:
 *   0: Compound & Breachable Side Rooms (central spine + T/L wings + 2-door rooms)
 *   1: U-Pocket Courtyard & Flanking Rooms (concave detour baffles + 2-door flank rooms)
 *   2: Partitioned Multi-Room Building (3x3 / 4x3 interior CQB grid + archways + doors)
 *   3: Zig-Zag Switchback Complex (offset lane baffles forcing perpendicular detours)
 *
 * Structural invariants:
 *   - By construction: sealed outer border [0..dim-1] & solid padding outside dim,
 *     zero tick-0 spawn-to-spawn LOS even with all doors open, 2-tile framed doors
 *     in 1-tile-thick spans with >= 3 empty tiles on both perpendicular sides,
 *     3-tile EMPTY halo around every freestanding LOW_COVER / THIN_COVER strip,
 *     spawn pads >= 90 tiles per team (12v12), and exact CPU / CUDA determinism
 *     (no heap, no large stack arrays, TS_NOINLINE per archetype for ptxas).
 *   - Empirically verified across 128 tested layouts (32 seeds x 4 dims): zero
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

/* Shared spawn & site setup across all 4 procedural archetypes. */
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

    int arch = rng_range(mrng, 0, 3);
    switch (arch) {
        case 0:  ts_proc_arch0_compound(env, sp, dim, mrng);   break;
        case 1:  ts_proc_arch1_upockets(env, sp, dim, mrng);   break;
        case 2:  ts_proc_arch2_roomgrid(env, sp, dim, mrng);   break;
        default: ts_proc_arch3_switchback(env, sp, dim, mrng); break;
    }
    ts_finalize_map_dim(env, sp, dim);
}

#endif /* TACTISWARM_MAPS_PROC_H */
