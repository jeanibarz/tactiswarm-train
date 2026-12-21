/* ============================================================================
 * TactiSwarm 2D — Curated Large Tactical Map Pool (10 Maps: IDs 10..19)
 *
 * Included by sim/tactiswarm_maps.h before generate_map().
 * Uses buffer stride TS_MAP_W and logical arena dimension `dim` (96/112/128).
 * Padding outside [0..dim-1, 0..dim-1] is sealed as TS_TILE_WALL by
 * ts_finalize_map_dim().
 *
 * Map 10: Bella Italia  (128x128, CS Italy market & wine cellar, S->N)
 * Map 11: Corporate     (112x112, CS Office rooms & cubicles, W->E)
 * Map 12: Mirage Grand  (128x128, full-scale Mirage, E->W)
 * Map 13: Dust Valley   (128x128, full-scale Dust2, S->N)
 * Map 14: Inferno Manor (112x112, full-scale Inferno, W->E)
 * Map 15: Overpass Park (128x128, full-scale Overpass, SW->NE)
 * Map 16: Vertigo Deck  (96x96,   CS Vertigo construction deck, S->N)
 * Map 17: Cobblestone   (128x128, CS Cbble castle & courtyard, NW->SE)
 * Map 18: Ziggurat      (112x112, CS Aztec/Ancient twin bridges, N->S)
 * Map 19: Agency        (96x96,   CS Agency skylight atrium & penthouse, E->W)
 *
 * All Blue/Red mentions are ENGINE-keyed (engine Blue = team 0 = displayed
 * Red / Attack, engine Red = team 1 = displayed Blue / Defend).
 * ============================================================================ */

#ifndef TACTISWARM_MAPS_LARGE_H
#define TACTISWARM_MAPS_LARGE_H

/* ============================================================================
 * MAP 10 — BELLA ITALIA (128x128, CS Italy Inspired, S -> N)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_10_bella_italia(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 10u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 92.5f; env->site_a_y = 42.5f; env->site_a_r = 6.5f;
    env->site_b_x = 36.5f; env->site_b_y = 46.5f; env->site_b_r = 6.5f;

    /* South T-Mid & North CT-Arch baffles (kill S<->N SpLOS cleanly) */
    ts_fill_rect_dim(tiles, dim, 48, 96, 80, 102, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 46, 22, 82, 27, TS_TILE_WALL);

    /* Central Bell-Tower / Piazza Hub (4 doors + interior pillar, >= 5m aisles) */
    ts_hollow_room_dim(tiles, dim, 54, 56, 74, 72);
    ts_place_h_door_dim(tiles, dim, 63, 56);
    ts_place_h_door_dim(tiles, dim, 63, 72);
    ts_place_v_door_dim(tiles, dim, 54, 63);
    ts_place_v_door_dim(tiles, dim, 74, 63);
    ts_fill_rect_dim(tiles, dim, 62, 62, 66, 66, TS_TILE_WALL);

    /* Twin Apartment Wings flanking Mid */
    ts_hollow_room_dim(tiles, dim, 18, 68, 38, 90);
    ts_place_h_door_dim(tiles, dim, 27, 68);
    ts_place_h_door_dim(tiles, dim, 27, 90);
    ts_place_v_door_dim(tiles, dim, 38, 78);
    ts_thin_if_empty_dim(tiles, dim, 26, 78, 29, 80);

    ts_hollow_room_dim(tiles, dim, 90, 68, 110, 90);
    ts_place_h_door_dim(tiles, dim, 99, 68);
    ts_place_h_door_dim(tiles, dim, 99, 90);
    ts_place_v_door_dim(tiles, dim, 90, 78);
    ts_thin_if_empty_dim(tiles, dim, 98, 78, 101, 80);

    /* West Wine Cellar Vault (tunnel loop into Site B) */
    ts_hollow_room_dim(tiles, dim, 12, 34, 26, 56);
    ts_place_h_door_dim(tiles, dim, 18, 34);
    ts_place_h_door_dim(tiles, dim, 18, 56);
    ts_place_v_door_dim(tiles, dim, 26, 44);

    /* East Long Cobblestone flank walls & Piazza framing */
    ts_fill_rect_dim(tiles, dim, 112, 32, 120, 48, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 80, 52, 86, 58, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 42, 34, 48, 40, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 1, 16, 14, 22, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 114, 16, 126, 22, TS_TILE_WALL);

    /* Grand Market Piazza Fountain curbs & Mid stalls (vaultable LOW_COVER) */
    int jx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline_dim(tiles, dim, 90, 98, 52);
    ts_low_vline_dim(tiles, dim, 82, 39, 46);
    ts_low_hline_dim(tiles, dim, 88, 96, 33);
    ts_low_hline_dim(tiles, dim, 32, 40, 56);
    ts_low_vline_dim(tiles, dim, 47, 44, 50);
    ts_low_hline_dim(tiles, dim, 60 + jx, 68 + jx, 42);
    ts_low_hline_dim(tiles, dim, 60 - jx, 68 - jx, 84);

    /* Soft market crates & carts (THIN_COVER) */
    ts_thin_if_empty_dim(tiles, dim, 102, 42 + (jit ? rng_range(mrng, -1, 1) : 0), 104, 44 + (jit ? rng_range(mrng, -1, 1) : 0));
    ts_thin_if_empty_dim(tiles, dim, 44, 78, 46, 80);
    ts_thin_if_empty_dim(tiles, dim, 82, 78, 84, 80);
    ts_thin_if_empty_dim(tiles, dim, 34, 26, 37, 28);
    ts_thin_if_empty_dim(tiles, dim, 91, 26, 94, 28);

    sp->blue_x0 = 48; sp->blue_y0 = 113; sp->blue_x1 = 79; sp->blue_y1 = 122; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 48; sp->red_y0 = 5; sp->red_x1 = 79; sp->red_y1 = 14; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->red_x0 = 64; sp->red_y0 = 5; sp->red_x1 = 95; sp->red_y1 = 14; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 11 — CORPORATE (112x112, CS Office Inspired Room Grid, W -> E)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_11_corporate(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 11u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 78.5f; env->site_a_y = 33.5f; env->site_a_r = 6.0f;
    env->site_b_x = 78.5f; env->site_b_y = 79.5f; env->site_b_r = 6.0f;

    /* Reception Lobby (West hub, 4 doors + vaultable reception desk) */
    ts_hollow_room_dim(tiles, dim, 22, 38, 38, 74);
    ts_place_v_door_dim(tiles, dim, 22, 55);
    ts_place_v_door_dim(tiles, dim, 38, 55);
    ts_place_h_door_dim(tiles, dim, 29, 38);
    ts_place_h_door_dim(tiles, dim, 29, 74);
    ts_low_vline_dim(tiles, dim, 30, 50, 62);

    /* Open Cubicle Floor (Center: spaced LOW_COVER desk banks, >= 5m aisles!) */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 46, 52, 44);
    ts_low_hline_dim(tiles, dim, 58, 64, 44);
    ts_low_hline_dim(tiles, dim, 46, 52, 56 + jy);
    ts_low_hline_dim(tiles, dim, 58, 64, 56 - jy);
    ts_low_hline_dim(tiles, dim, 46, 52, 68);
    ts_low_hline_dim(tiles, dim, 58, 64, 68);

    /* Conference Suite (North Mid) */
    ts_hollow_room_dim(tiles, dim, 34, 10, 58, 26);
    ts_place_v_door_dim(tiles, dim, 34, 17);
    ts_place_v_door_dim(tiles, dim, 58, 17);
    ts_place_h_door_dim(tiles, dim, 45, 26);
    ts_thin_if_empty_dim(tiles, dim, 44, 17, 48, 19);

    /* Server Room (Site A North) */
    ts_hollow_room_dim(tiles, dim, 68, 8, 88, 22);
    ts_place_h_door_dim(tiles, dim, 77, 22);
    ts_place_v_door_dim(tiles, dim, 68, 14);
    ts_place_v_door_dim(tiles, dim, 88, 14);
    ts_thin_if_empty_dim(tiles, dim, 76, 13, 80, 16);

    /* Projector Room (Site B South) */
    ts_hollow_room_dim(tiles, dim, 68, 90, 88, 104);
    ts_place_h_door_dim(tiles, dim, 77, 90);
    ts_place_v_door_dim(tiles, dim, 68, 96);
    ts_place_v_door_dim(tiles, dim, 88, 96);
    ts_thin_if_empty_dim(tiles, dim, 76, 95, 80, 98);

    /* Garage Courtyard Room (South West) */
    ts_hollow_room_dim(tiles, dim, 22, 86, 44, 102);
    ts_place_h_door_dim(tiles, dim, 32, 86);
    ts_place_v_door_dim(tiles, dim, 22, 93);
    ts_place_v_door_dim(tiles, dim, 44, 93);
    ts_thin_if_empty_dim(tiles, dim, 31, 93, 35, 95);

    /* North-West Breakroom (balances North lane) */
    ts_hollow_room_dim(tiles, dim, 14, 10, 26, 26);
    ts_place_h_door_dim(tiles, dim, 19, 26);
    ts_place_v_door_dim(tiles, dim, 26, 17);

    /* East Security Core (kills W<->E SpLOS cleanly + creates Site A/B anchor rooms) */
    ts_fill_rect_dim(tiles, dim, 88, 42, 92, 70, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 68, 50, 74, 62, TS_TILE_WALL);

    /* Soft drywall office partitions (THIN_COVER, wide gaps!) */
    ts_thin_if_empty_dim(tiles, dim, 76, 42, 81, 43);
    ts_thin_if_empty_dim(tiles, dim, 76, 69, 81, 70);
    ts_low_vline_dim(tiles, dim, 70, 30, 37);
    ts_low_vline_dim(tiles, dim, 70, 75, 82);
    ts_thin_if_empty_dim(tiles, dim, 52, 88, 56, 92);
    ts_thin_if_empty_dim(tiles, dim, 54, 30, 58, 32);

    sp->blue_x0 = 5; sp->blue_y0 = 42; sp->blue_x1 = 14; sp->blue_y1 = 70; sp->blue_aim = 0.0f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 97; sp->red_y0 = 42; sp->red_x1 = 106; sp->red_y1 = 70; sp->red_aim = TS_PI;
    } else {
        sp->red_x0 = 97; sp->red_y0 = 24; sp->red_x1 = 106; sp->red_y1 = 52; sp->red_aim = TS_PI;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 12 — MIRAGE GRAND (128x128, Full-Scale Mirage, E -> W)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_12_mirage_grand(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 12u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 46.5f; env->site_a_y = 92.5f; env->site_a_r = 6.5f;
    env->site_b_x = 40.5f; env->site_b_y = 32.5f; env->site_b_r = 6.5f;

    /* T-Mid Archway piers */
    ts_fill_rect_dim(tiles, dim, 94, 48, 98, 56, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 94, 66, 98, 74, TS_TILE_WALL);

    /* Sniper Window Room (east face is vaultable 6-tile LOW_COVER Window!) */
    ts_fill_rect_dim(tiles, dim, 34, 54, 48, 54, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 34, 69, 48, 69, TS_TILE_WALL);
    ts_low_vline_dim(tiles, dim, 48, 58, 65);
    ts_place_h_door_dim(tiles, dim, 40, 54);
    ts_place_h_door_dim(tiles, dim, 40, 69);

    /* Connector Room (Mid -> A-Site) */
    ts_hollow_room_dim(tiles, dim, 56, 72, 70, 82);
    ts_place_h_door_dim(tiles, dim, 62, 72);
    ts_place_h_door_dim(tiles, dim, 62, 82);
    ts_place_v_door_dim(tiles, dim, 56, 76);

    /* Underpass / Short Room (Mid -> B Short/Catwalk) */
    ts_hollow_room_dim(tiles, dim, 56, 38, 72, 48);
    ts_place_h_door_dim(tiles, dim, 63, 38);
    ts_place_h_door_dim(tiles, dim, 63, 48);
    ts_place_v_door_dim(tiles, dim, 56, 42);

    /* A-Palace (South-East multi-door wing) */
    ts_hollow_room_dim(tiles, dim, 76, 88, 102, 106);
    ts_place_v_door_dim(tiles, dim, 76, 96);
    ts_place_v_door_dim(tiles, dim, 102, 96);
    ts_place_h_door_dim(tiles, dim, 88, 88);
    ts_thin_if_empty_dim(tiles, dim, 87, 96, 91, 98);

    /* B-Apartments (North-East multi-door wing) */
    ts_hollow_room_dim(tiles, dim, 66, 14, 96, 30);
    ts_place_v_door_dim(tiles, dim, 66, 21);
    ts_place_v_door_dim(tiles, dim, 96, 21);
    ts_place_h_door_dim(tiles, dim, 80, 30);
    ts_thin_if_empty_dim(tiles, dim, 79, 21, 83, 23);

    /* B-Market (West of B-Site) */
    ts_hollow_room_dim(tiles, dim, 18, 42, 30, 56);
    ts_place_h_door_dim(tiles, dim, 23, 42);
    ts_place_h_door_dim(tiles, dim, 23, 56);
    ts_place_v_door_dim(tiles, dim, 30, 48);

    /* West CT screens (kill E<->W SpLOS cleanly!) */
    ts_fill_rect_dim(tiles, dim, 20, 20, 26, 36, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 20, 60, 26, 92, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 72, 56, 78, 67, TS_TILE_WALL); /* Top-Mid Boxes pillar */

    /* Iconic Tetris / Triple / Van / Catwalk cover */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty_dim(tiles, dim, 58, 90 + jy, 61, 93 + jy); /* Tetris */
    ts_thin_if_empty_dim(tiles, dim, 38, 84, 41, 87);           /* Triple */
    ts_low_hline_dim(tiles, dim, 50, 58, 25);                   /* B-Van */
    ts_low_hline_dim(tiles, dim, 74, 82, 50);                   /* Short / Catwalk rail */
    ts_low_vline_dim(tiles, dim, 54, 89, 95);                   /* A-Site edge */
    ts_low_vline_dim(tiles, dim, 49, 29, 36);                   /* B-Site edge */
    ts_thin_if_empty_dim(tiles, dim, 84, 58, 87, 63);           /* Mid-Cart */
    ts_thin_if_empty_dim(tiles, dim, 34, 104, 38, 107);
    ts_thin_if_empty_dim(tiles, dim, 36, 16, 40, 19);

    sp->blue_x0 = 112; sp->blue_y0 = 46; sp->blue_x1 = 121; sp->blue_y1 = 78; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 6; sp->red_y0 = 46; sp->red_x1 = 15; sp->red_y1 = 78; sp->red_aim = 0.0f;
    } else {
        sp->red_x0 = 6; sp->red_y0 = 22; sp->red_x1 = 15; sp->red_y1 = 54; sp->red_aim = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 13 — DUST VALLEY (128x128, Full-Scale Dust2, S -> N)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_13_dust_valley(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 13u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 96.5f; env->site_a_y = 36.5f; env->site_a_r = 6.5f;
    env->site_b_x = 28.5f; env->site_b_y = 36.5f; env->site_b_r = 6.5f;

    /* T-Spawn & CT-Spawn Suicide/Mid screens (zero S<->N SpLOS!) */
    ts_fill_rect_dim(tiles, dim, 48, 92, 80, 98, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 48, 22, 98, 28, TS_TILE_WALL);

    /* Iconic Mid Double-Doors (8-wide smokeable gap x=60..67!) */
    ts_fill_rect_dim(tiles, dim, 42, 52, 59, 57, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 68, 52, 86, 57, TS_TILE_WALL);

    /* Long A Gatehouse (SE) */
    ts_hollow_room_dim(tiles, dim, 88, 72, 104, 88);
    ts_place_h_door_dim(tiles, dim, 95, 72);
    ts_place_h_door_dim(tiles, dim, 95, 88);
    ts_place_v_door_dim(tiles, dim, 88, 79);

    /* Long A Pit corner wall & parapet */
    ts_fill_rect_dim(tiles, dim, 114, 56, 122, 74, TS_TILE_WALL);
    ts_low_vline_dim(tiles, dim, 106, 56, 65);

    /* Upper B Tunnel (SW) */
    ts_hollow_room_dim(tiles, dim, 16, 64, 34, 80);
    ts_place_h_door_dim(tiles, dim, 24, 64);
    ts_place_h_door_dim(tiles, dim, 24, 80);
    ts_place_v_door_dim(tiles, dim, 34, 71);

    /* Lower B Tunnel Connector (links Upper B & Mid X-Box) */
    ts_hollow_room_dim(tiles, dim, 38, 62, 50, 74);
    ts_place_v_door_dim(tiles, dim, 38, 67);
    ts_place_v_door_dim(tiles, dim, 50, 67);

    /* B-Site Divider with 2-tile B-Door + vaultable B-Window */
    ts_fill_rect_dim(tiles, dim, 39, 26, 39, 48, TS_TILE_WALL);
    ts_place_v_door_dim(tiles, dim, 39, 36);
    ts_low_vline_dim(tiles, dim, 39, 29, 32);

    /* Outer B Tunnel dogleg & A-Ramp flash wall */
    ts_fill_rect_dim(tiles, dim, 1, 48, 12, 56, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 110, 26, 118, 34, TS_TILE_WALL);

    /* Mid X-Box, CT Ramp, Catwalk / Short A, Goose & Ninja */
    int jx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_thin_if_empty_dim(tiles, dim, 62 + jx, 68, 66 + jx, 71); /* X-Box */
    ts_low_hline_dim(tiles, dim, 56, 72, 36);                   /* CT Mid Ramp */
    ts_low_hline_dim(tiles, dim, 78, 86, 46);                   /* Catwalk / Short A */
    ts_low_vline_dim(tiles, dim, 88, 34, 41);                   /* A-Site curb */
    ts_thin_if_empty_dim(tiles, dim, 102, 24, 105, 27);         /* Goose */
    ts_thin_if_empty_dim(tiles, dim, 92, 46, 95, 48);           /* Ninja */
    ts_low_hline_dim(tiles, dim, 18, 26, 46);                   /* B-Car */
    ts_low_hline_dim(tiles, dim, 22, 30, 26);                   /* B-Platform */
    ts_thin_if_empty_dim(tiles, dim, 16, 30, 19, 33);           /* B-Back box */
    ts_thin_if_empty_dim(tiles, dim, 106, 96, 110, 99);

    sp->blue_x0 = 44; sp->blue_y0 = 113; sp->blue_x1 = 82; sp->blue_y1 = 122; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 44; sp->red_y0 = 5; sp->red_x1 = 82; sp->red_y1 = 14; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->red_x0 = 64; sp->red_y0 = 5; sp->red_x1 = 102; sp->red_y1 = 14; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 14 — INFERNO MANOR (112x112, Full-Scale Inferno, W -> E)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_14_inferno_manor(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 14u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_b_x = 76.5f; env->site_b_y = 28.5f; env->site_b_r = 6.0f;
    env->site_a_x = 76.5f; env->site_a_y = 82.5f; env->site_a_r = 6.0f;

    /* T-Ramp / Mid split baffles (kill W<->E SpLOS cleanly!) */
    ts_fill_rect_dim(tiles, dim, 22, 46, 28, 66, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 24, 30, 58, 36, TS_TILE_WALL); /* Banana south retaining wall */

    /* North Banana flash-bank pockets & iconic Banana Car */
    ts_fill_rect_dim(tiles, dim, 24, 1, 32, 10, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 48, 1, 56, 10, TS_TILE_WALL);
    int car_dx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline_dim(tiles, dim, 38 + car_dx, 43 + car_dx, 18);

    /* Central Bell Tower / Boiler Room (4 doors + interior pillar, extended S to block SpLOS) */
    ts_hollow_room_dim(tiles, dim, 42, 46, 60, 72);
    ts_place_h_door_dim(tiles, dim, 50, 46);
    ts_place_h_door_dim(tiles, dim, 50, 72);
    ts_place_v_door_dim(tiles, dim, 42, 58);
    ts_place_v_door_dim(tiles, dim, 60, 58);
    ts_fill_rect_dim(tiles, dim, 50, 57, 53, 61, TS_TILE_WALL);

    /* CT Arch & Library Room */
    ts_fill_rect_dim(tiles, dim, 66, 34, 76, 46, TS_TILE_WALL);
    ts_hollow_room_dim(tiles, dim, 80, 48, 94, 64);
    ts_place_h_door_dim(tiles, dim, 86, 48);
    ts_place_h_door_dim(tiles, dim, 86, 64);
    ts_place_v_door_dim(tiles, dim, 80, 55);

    /* South Breachable Apartments Wing (flush with south border -> zero dead strip!) */
    ts_hollow_room_dim(tiles, dim, 26, 90, 64, 110);
    ts_fill_rect_dim(tiles, dim, 45, 90, 45, 110, TS_TILE_WALL);
    ts_place_v_door_dim(tiles, dim, 26, 99);
    ts_place_v_door_dim(tiles, dim, 45, 99);
    ts_place_v_door_dim(tiles, dim, 64, 99);
    ts_place_h_door_dim(tiles, dim, 35, 90);
    ts_place_h_door_dim(tiles, dim, 54, 90);
    ts_thin_if_empty_dim(tiles, dim, 34, 99, 37, 101);
    ts_thin_if_empty_dim(tiles, dim, 53, 99, 56, 101);

    /* Site B Fountain/Coffins & Site A Piazza/Pit cover */
    ts_low_hline_dim(tiles, dim, 72, 80, 19);
    ts_low_vline_dim(tiles, dim, 66, 24, 30);
    ts_thin_if_empty_dim(tiles, dim, 86, 18, 89, 21); /* Coffins */
    ts_low_hline_dim(tiles, dim, 72, 80, 72);
    ts_low_vline_dim(tiles, dim, 66, 78, 85);
    ts_low_vline_dim(tiles, dim, 87, 79, 86);         /* Pit curb */
    ts_thin_if_empty_dim(tiles, dim, 86, 94, 90, 97); /* Graveyard */
    ts_thin_if_empty_dim(tiles, dim, 30, 78, 34, 81);

    sp->blue_x0 = 5; sp->blue_y0 = 42; sp->blue_x1 = 14; sp->blue_y1 = 70; sp->blue_aim = 0.0f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 97; sp->red_y0 = 42; sp->red_x1 = 106; sp->red_y1 = 70; sp->red_aim = TS_PI;
    } else {
        sp->red_x0 = 97; sp->red_y0 = 20; sp->red_x1 = 106; sp->red_y1 = 48; sp->red_aim = TS_PI;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 15 — OVERPASS PARK (128x128, Full-Scale Overpass, SW -> NE)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_15_overpass_park(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 15u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 48.5f; env->site_a_y = 34.5f; env->site_a_r = 6.5f;
    env->site_b_x = 84.5f; env->site_b_y = 82.5f; env->site_b_r = 6.5f;

    /* Park Playground Fountain & Restrooms (4-door) */
    ts_fill_rect_dim(tiles, dim, 26, 56, 34, 64, TS_TILE_WALL);
    ts_hollow_room_dim(tiles, dim, 46, 48, 62, 64);
    ts_place_h_door_dim(tiles, dim, 53, 48);
    ts_place_h_door_dim(tiles, dim, 53, 64);
    ts_place_v_door_dim(tiles, dim, 46, 55);
    ts_place_v_door_dim(tiles, dim, 62, 55);

    /* Connector Room (Park/A <-> B-Canal) */
    ts_hollow_room_dim(tiles, dim, 68, 54, 84, 68);
    ts_place_h_door_dim(tiles, dim, 75, 54);
    ts_place_h_door_dim(tiles, dim, 75, 68);
    ts_place_v_door_dim(tiles, dim, 68, 60);
    ts_place_v_door_dim(tiles, dim, 84, 60);

    /* Bank Building behind A-Site */
    ts_hollow_room_dim(tiles, dim, 24, 12, 42, 26);
    ts_place_h_door_dim(tiles, dim, 32, 26);
    ts_place_v_door_dim(tiles, dim, 42, 18);

    /* Monster Tunnel retaining walls (South lane into B-Sluice) */
    ts_fill_rect_dim(tiles, dim, 38, 86, 62, 92, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 38, 108, 62, 114, TS_TILE_WALL);

    /* Diagonal SW<->NE SpLOS screens & NE/SW corners */
    ts_fill_rect_dim(tiles, dim, 80, 32, 96, 42, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 1, 1, 16, 18, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 108, 106, 126, 126, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 98, 76, 106, 86, TS_TILE_WALL);

    /* Drained Canal Parapets (broken by wide twin bridges!) */
    ts_low_hline_dim(tiles, dim, 10, 22, 74);
    ts_low_hline_dim(tiles, dim, 38, 50, 74);
    ts_low_hline_dim(tiles, dim, 90, 102, 72);
    ts_low_hline_dim(tiles, dim, 112, 122, 72);

    ts_low_hline_dim(tiles, dim, 70, 82, 94);
    ts_low_hline_dim(tiles, dim, 96, 110, 94);

    /* A-Site Truck / Flowerbed & Park cover */
    int jx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_thin_if_empty_dim(tiles, dim, 56 + jx, 26, 61 + jx, 30); /* Truck */
    ts_low_hline_dim(tiles, dim, 44, 54, 42);                   /* Flowerbed */
    ts_low_vline_dim(tiles, dim, 60, 34, 40);
    ts_thin_if_empty_dim(tiles, dim, 78, 86 + (jit ? rng_range(mrng, -1, 1) : 0), 80, 88 + (jit ? rng_range(mrng, -1, 1) : 0));
    ts_thin_if_empty_dim(tiles, dim, 20, 78, 24, 82);
    ts_thin_if_empty_dim(tiles, dim, 100, 48, 104, 52);

    sp->blue_x0 = 10; sp->blue_y0 = 98; sp->blue_x1 = 28; sp->blue_y1 = 116; sp->blue_aim = -TS_PI * 0.25f;
    sp->red_x0  = 98; sp->red_y0  = 10; sp->red_x1  = 116; sp->red_y1 = 28;  sp->red_aim  =  TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 16 — VERTIGO DECK (96x96, CS Vertigo Construction Deck, S -> N)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_16_vertigo_deck(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 96;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 16u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 72.5f; env->site_a_y = 35.5f; env->site_a_r = 5.5f;
    env->site_b_x = 23.5f; env->site_b_y = 35.5f; env->site_b_r = 5.5f;

    /* Central Crane Pad Base (kills S<->N SpLOS!) */
    ts_fill_rect_dim(tiles, dim, 43, 21, 52, 29, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 36, 68, 59, 73, TS_TILE_WALL);

    /* Dual Elevator Shafts (4-tile wide center corridor between them!) */
    ts_hollow_room_dim(tiles, dim, 32, 42, 44, 56);
    ts_place_h_door_dim(tiles, dim, 37, 42);
    ts_place_h_door_dim(tiles, dim, 37, 56);

    ts_hollow_room_dim(tiles, dim, 51, 42, 63, 56);
    ts_place_h_door_dim(tiles, dim, 56, 42);
    ts_place_h_door_dim(tiles, dim, 56, 56);

    /* Perimeter Scaffolding Wing Guardrails (vaultable LOW_COVER) */
    ts_low_vline_dim(tiles, dim, 10, 42, 56);
    ts_low_vline_dim(tiles, dim, 85, 42, 56);
    ts_low_hline_dim(tiles, dim, 18, 28, 43);
    ts_low_hline_dim(tiles, dim, 67, 77, 43);
    ts_low_hline_dim(tiles, dim, 43, 52, 34);

    /* Soft-Wall Drywall Mazes around A-Ramp & B-Stairs (THIN_COVER, >= 4m aisles!) */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty_dim(tiles, dim, 67, 58 + jy, 80, 59 + jy);
    ts_thin_if_empty_dim(tiles, dim, 68, 66, 80, 67);
    ts_thin_if_empty_dim(tiles, dim, 15, 58 - jy, 28, 59 - jy);
    ts_thin_if_empty_dim(tiles, dim, 15, 66, 27, 67);

    /* Corner safety bulkheads (kill diagonal S->N peeks) */
    ts_fill_rect_dim(tiles, dim, 1, 14, 12, 22, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 83, 14, 94, 22, TS_TILE_WALL);
    ts_thin_if_empty_dim(tiles, dim, 70, 22, 74, 25);
    ts_thin_if_empty_dim(tiles, dim, 21, 22, 25, 25);

    sp->blue_x0 = 32; sp->blue_y0 = 81; sp->blue_x1 = 63; sp->blue_y1 = 90; sp->blue_aim = -TS_PI * 0.5f;
    sp->red_x0  = 32; sp->red_y0  = 5;  sp->red_x1  = 63; sp->red_y1  = 14; sp->red_aim  =  TS_PI * 0.5f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 17 — COBBLESTONE (128x128, CS Cbble Castle & Courtyard, NW -> SE)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_17_cobblestone(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 17u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 92.5f; env->site_a_y = 36.5f; env->site_a_r = 6.5f;
    env->site_b_x = 36.5f; env->site_b_y = 92.5f; env->site_b_r = 6.5f;

    /* Central Drop Room (4-door castle keep + interior pillar) */
    ts_hollow_room_dim(tiles, dim, 54, 54, 74, 74);
    ts_place_h_door_dim(tiles, dim, 63, 54);
    ts_place_h_door_dim(tiles, dim, 63, 74);
    ts_place_v_door_dim(tiles, dim, 54, 63);
    ts_place_v_door_dim(tiles, dim, 74, 63);
    ts_fill_rect_dim(tiles, dim, 62, 62, 66, 66, TS_TILE_WALL);

    /* Castle Gatehouse Courtyard (NW) */
    ts_hollow_room_dim(tiles, dim, 30, 28, 48, 44);
    ts_place_h_door_dim(tiles, dim, 38, 28);
    ts_place_h_door_dim(tiles, dim, 38, 44);
    ts_place_v_door_dim(tiles, dim, 30, 35);
    ts_place_v_door_dim(tiles, dim, 48, 35);

    /* NE Cloister Tower (behind A-Site) */
    ts_hollow_room_dim(tiles, dim, 102, 12, 118, 26);
    ts_place_h_door_dim(tiles, dim, 109, 26);
    ts_place_v_door_dim(tiles, dim, 102, 18);

    /* SW Chicken Coop (B-Platform entry) */
    ts_hollow_room_dim(tiles, dim, 12, 70, 26, 86);
    ts_place_h_door_dim(tiles, dim, 18, 70);
    ts_place_h_door_dim(tiles, dim, 18, 86);
    ts_place_v_door_dim(tiles, dim, 26, 77);

    /* Outer Long-A Bastions & SE CT Keep baffles (kill NW<->SE SpLOS!) */
    ts_fill_rect_dim(tiles, dim, 64, 10, 76, 20, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 80, 78, 94, 90, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 106, 56, 120, 68, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 54, 108, 68, 120, TS_TILE_WALL);

    /* Battlement crenellations, B-Platform Statue & Site cover */
    int js = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline_dim(tiles, dim, 80, 90, 16);                   /* Long-A parapet */
    ts_low_hline_dim(tiles, dim, 88, 96, 46);                   /* A-Site curb */
    ts_low_vline_dim(tiles, dim, 82, 32, 40);
    ts_fill_rect_dim(tiles, dim, 48, 86, 52, 90, TS_TILE_WALL); /* B-Platform Statue */
    ts_low_hline_dim(tiles, dim, 32, 40, 82);
    ts_low_vline_dim(tiles, dim, 46, 95, 102);
    ts_thin_if_empty_dim(tiles, dim, 73 + js, 30, 76 + js, 33);
    ts_thin_if_empty_dim(tiles, dim, 26, 98, 30, 101);
    ts_thin_if_empty_dim(tiles, dim, 48, 18, 52, 21);
    ts_thin_if_empty_dim(tiles, dim, 92, 66, 96, 70);

    sp->blue_x0 = 10; sp->blue_y0 = 10; sp->blue_x1 = 28; sp->blue_y1 = 28; sp->blue_aim =  TS_PI * 0.25f;
    sp->red_x0  = 98; sp->red_y0  = 98; sp->red_x1  = 116; sp->red_y1 = 116; sp->red_aim = -TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 18 — ZIGGURAT (112x112, CS Aztec/Ancient Twin Bridges, N -> S)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_18_ziggurat(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 18u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 82.5f; env->site_a_y = 64.5f; env->site_a_r = 6.0f;
    env->site_b_x = 29.5f; env->site_b_y = 64.5f; env->site_b_r = 6.0f;

    /* Stepped Temple Courtyard (North) & South Temple Arch (kill N<->S SpLOS!) */
    ts_fill_rect_dim(tiles, dim, 34, 22, 70, 32, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 26, 82, 72, 90, TS_TILE_WALL);

    /* 4-Door Inner Sanctum Shrine (center) */
    ts_hollow_room_dim(tiles, dim, 46, 54, 66, 74);
    ts_place_h_door_dim(tiles, dim, 55, 54);
    ts_place_h_door_dim(tiles, dim, 55, 74);
    ts_place_v_door_dim(tiles, dim, 46, 63);
    ts_place_v_door_dim(tiles, dim, 66, 63);
    ts_fill_rect_dim(tiles, dim, 54, 62, 58, 66, TS_TILE_WALL);

    /* Central Chasm / Water Trench Parapets framing 3 wide Stone Bridges!
     * Bridges at x=19..29 (West), x=45..67 (Center), x=83..93 (East) */
    ts_low_hline_dim(tiles, dim, 4, 18, 40);
    ts_low_hline_dim(tiles, dim, 30, 44, 40);
    ts_low_hline_dim(tiles, dim, 68, 82, 40);
    ts_low_hline_dim(tiles, dim, 94, 108, 40);
    ts_fill_rect_dim(tiles, dim, 108, 40, 110, 40, TS_TILE_WALL);

    ts_low_hline_dim(tiles, dim, 4, 18, 48);
    ts_low_hline_dim(tiles, dim, 30, 44, 48);
    ts_low_hline_dim(tiles, dim, 68, 82, 48);
    ts_low_hline_dim(tiles, dim, 94, 108, 48);
    ts_fill_rect_dim(tiles, dim, 108, 48, 110, 48, TS_TILE_WALL);

    /* Outer corner stone bastions (kill diagonal flank SpLOS) */
    ts_fill_rect_dim(tiles, dim, 1, 18, 12, 26, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 99, 18, 110, 26, TS_TILE_WALL);

    /* Ruined Pillars (THIN_COVER) flanking both sites */
    int jr = jit ? rng_range(mrng, -1, 1) : 0;
    ts_thin_if_empty_dim(tiles, dim, 14, 58 + jr, 17, 61 + jr);
    ts_thin_if_empty_dim(tiles, dim, 14, 72, 17, 75);
    ts_thin_if_empty_dim(tiles, dim, 94, 58 - jr, 97, 61 - jr);
    ts_thin_if_empty_dim(tiles, dim, 94, 72, 97, 75);
    ts_thin_if_empty_dim(tiles, dim, 22, 24, 25, 27);
    ts_thin_if_empty_dim(tiles, dim, 86, 24, 89, 27);

    /* Site A & B altar curbs */
    ts_low_hline_dim(tiles, dim, 78, 87, 56);
    ts_low_hline_dim(tiles, dim, 78, 87, 73);
    ts_low_hline_dim(tiles, dim, 25, 34, 56);
    ts_low_hline_dim(tiles, dim, 25, 34, 73);

    sp->blue_x0 = 38; sp->blue_y0 = 5; sp->blue_x1 = 73; sp->blue_y1 = 14; sp->blue_aim = TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 38; sp->red_y0 = 97; sp->red_x1 = 73; sp->red_y1 = 106; sp->red_aim = -TS_PI * 0.5f;
    } else {
        sp->red_x0 = 20; sp->red_y0 = 97; sp->red_x1 = 55; sp->red_y1 = 106; sp->red_aim = -TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 19 — AGENCY (96x96, CS Agency Skylight Atrium & Penthouse, E -> W)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_19_agency(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 96;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 19u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 30.5f; env->site_a_y = 22.5f; env->site_a_r = 5.5f;
    env->site_b_x = 30.5f; env->site_b_y = 72.5f; env->site_b_r = 5.5f;

    /* Central Skylight Atrium core pillar (kills E<->W SpLOS!) + 4 marble pillars */
    ts_fill_rect_dim(tiles, dim, 45, 26, 51, 56, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 38, 34, 41, 37, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 55, 34, 58, 37, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 38, 58, 41, 61, TS_TILE_WALL);
    ts_fill_rect_dim(tiles, dim, 55, 58, 58, 61, TS_TILE_WALL);

    /* Security Lobby (NE room) */
    ts_hollow_room_dim(tiles, dim, 60, 10, 76, 29);
    ts_place_h_door_dim(tiles, dim, 67, 29);
    ts_place_v_door_dim(tiles, dim, 60, 18);
    ts_place_v_door_dim(tiles, dim, 76, 18);

    /* Executive Suite (SE room) */
    ts_hollow_room_dim(tiles, dim, 60, 69, 76, 85);
    ts_place_h_door_dim(tiles, dim, 67, 69);
    ts_place_v_door_dim(tiles, dim, 60, 76);
    ts_place_v_door_dim(tiles, dim, 76, 76);

    /* Archive Vaults (SW near B-Site) */
    ts_hollow_room_dim(tiles, dim, 12, 78, 24, 90);
    ts_place_h_door_dim(tiles, dim, 17, 78);
    ts_place_v_door_dim(tiles, dim, 24, 83);

    /* West Helipad Guard Wall & B-Site Entry screen (kills diagonal peeks) */
    ts_fill_rect_dim(tiles, dim, 18, 30, 22, 65, TS_TILE_WALL);

    /* Glass-walled Gallery Wings (LOW_COVER balustrades & THIN_COVER partitions) */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 44, 52, 69);
    ts_low_vline_dim(tiles, dim, 38, 19, 26);
    ts_low_vline_dim(tiles, dim, 38, 69, 76);
    ts_low_hline_dim(tiles, dim, 26, 34, 14); /* Helipad north rail */
    ts_thin_if_empty_dim(tiles, dim, 67, 45 + jy, 70, 49 + jy);
    ts_thin_if_empty_dim(tiles, dim, 20, 14, 22, 16);
    ts_thin_if_empty_dim(tiles, dim, 47, 14, 50, 16);
    ts_thin_if_empty_dim(tiles, dim, 47, 79, 50, 81);

    sp->blue_x0 = 81; sp->blue_y0 = 32; sp->blue_x1 = 90; sp->blue_y1 = 63; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 5; sp->red_y0 = 32; sp->red_x1 = 14; sp->red_y1 = 63; sp->red_aim = 0.0f;
    } else {
        sp->red_x0 = 5; sp->red_y0 = 18; sp->red_x1 = 14; sp->red_y1 = 49; sp->red_aim = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

#endif /* TACTISWARM_MAPS_LARGE_H */
