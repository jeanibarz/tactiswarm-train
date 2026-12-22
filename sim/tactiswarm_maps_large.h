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
 * Map 18: Ziggurat      (112x112, CS Aztec/Ancient 3 bridges, N->S)
 * Map 19: Agency        (96x96,   CS Agency skylight atrium & penthouse, E->W)
 *
 * All Blue/Red mentions are ENGINE-keyed (engine Blue = team 0 = displayed
 * Red / Attack, engine Red = team 1 = displayed Blue / Defend).
 * ============================================================================ */

#ifndef TACTISWARM_MAPS_LARGE_H
#define TACTISWARM_MAPS_LARGE_H

/* ============================================================================
 * MAP 10 — BELLA ITALIA (128x128, Asymmetric CS Italy Hill-Town, S -> N)
 * Strongly asymmetric layout directly echoing cs_italy:
 *   Site B (NW Wine Cellar, y=41.5): mid-north-west vault off West Long Alley
 *   Site A (SE Villa Piazza, y=62.5): pushed FAR south-east from CT Spawn!
 *   Winding S-curve central Market/Cellar house + side apartments + outer alleys
 *   4 distinct CT-retake entrances per site (no mirror symmetry!)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_10_bella_italia(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 10u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Wild diagonal asymmetry: B NW-high (32,41), A SE-low pushed FAR from CT (93,62)! */
    env->site_b_x = 32.5f; env->site_b_y = 41.5f; env->site_b_r = 6.5f;
    env->site_a_x = 93.5f; env->site_a_y = 62.5f; env->site_a_r = 6.5f;

    /* T-Spawn South-West Piazza (shifted slightly W like cs_italy!) */
    ts_carve_rect_dim(tiles, dim, 34, 109, 68, 122);

    /* CT-Spawn North-Center Archway (shifted slightly N-NW!) */
    ts_carve_rect_dim(tiles, dim, 48, 5, 82, 15);
    /* Upper North Market Loop -> West to B-North & East to East-Street */
    ts_carve_rect_dim(tiles, dim, 28, 10, 48, 18);
    ts_carve_rect_dim(tiles, dim, 27, 18, 36, 31);     /* CT-to-B North Arch */
    ts_carve_rect_dim(tiles, dim, 82, 10, 104, 18);
    ts_carve_rect_dim(tiles, dim, 94, 18, 104, 34);    /* Long East CT approach */
    ts_carve_rect_dim(tiles, dim, 90, 34, 102, 58);    /* Long East Cobble down to A (N) */

    /* Bomb Site B (NW Wine Cellar Market) */
    ts_carve_rect_dim(tiles, dim, 22, 32, 42, 50);
    /* Bomb Site A (SE Villa Piazza — classic lower-right cs_italy court, Red strictly faster!) */
    ts_carve_rect_dim(tiles, dim, 81, 52, 106, 73);

    /* Winding Asymmetric S-Curve Central Connector (no straight mirror axis!) */
    /* CT Courtyard (offset E) -> Upper Bridge -> Bell-Tower -> Market Stairs -> Cellar */
    ts_carve_rect_dim(tiles, dim, 56, 16, 72, 28);
    ts_wall_rect_dim(tiles, dim, 60, 16, 68, 19);      /* Baffle kills spawn peek */
    ts_carve_rect_dim(tiles, dim, 52, 28, 76, 40);     /* Upper Bazaar Plaza */
    ts_carve_rect_dim(tiles, dim, 43, 36, 52, 44);     /* B-East Archway into B */
    ts_wall_rect_dim(tiles, dim, 47, 36, 47, 44);
    ts_place_v_door_dim(tiles, dim, 47, 39);           /* Framed Bell-Door to B */

    /* Mid-East Stairs descending from Upper Bazaar -> Site A (NW corner!) */
    ts_carve_rect_dim(tiles, dim, 72, 41, 86, 51);
    ts_carve_rect_dim(tiles, dim, 80, 48, 89, 53);     /* NW entrance into A */

    /* Central Crooked Wine House / Bell-Tower (connects West Alley <-> Mid <-> A!) */
    ts_carve_rect_dim(tiles, dim, 48, 52, 66, 71);
    ts_wall_rect_dim(tiles, dim, 55, 60, 59, 64);      /* Off-center bell pillar */
    ts_carve_rect_dim(tiles, dim, 58, 41, 65, 51);     /* N link -> Upper Bazaar */
    ts_carve_rect_dim(tiles, dim, 67, 60, 80, 67);     /* E link -> Site A (W!) */

    /* DRAMATIC WEST STREET (steep cs_italy long left climb into Site B!) */
    ts_carve_rect_dim(tiles, dim, 16, 108, 34, 117);   /* T-to-West turn */
    ts_carve_rect_dim(tiles, dim, 14, 58, 26, 108);    /* West Wine Street */
    ts_carve_rect_dim(tiles, dim, 25, 51, 34, 62);     /* West Upper bend -> B (S!) */
    ts_carve_rect_dim(tiles, dim, 27, 56, 47, 62);     /* Link West St <-> Bell-Tower */

    /* Far-West Side Wine Vault Flank (enters Site B from W!) */
    ts_carve_rect_dim(tiles, dim, 7, 37, 21, 44);
    ts_carve_rect_dim(tiles, dim, 7, 45, 13, 68);
    ts_wall_rect_dim(tiles, dim, 14, 37, 14, 44);
    ts_place_v_door_dim(tiles, dim, 14, 40);

    /* Side Apartments Wing off West Street (organic CQB room w/ breach door!) */
    ts_carve_rect_dim(tiles, dim, 27, 70, 41, 90);
    ts_carve_rect_dim(tiles, dim, 26, 74, 28, 79);
    ts_carve_rect_dim(tiles, dim, 41, 79, 48, 86);
    ts_wall_rect_dim(tiles, dim, 27, 81, 41, 81);
    ts_place_h_door_dim(tiles, dim, 33, 81);
    ts_carve_rect_dim(tiles, dim, 38, 81, 41, 81);     /* Open bypass */

    /* DRAMATIC SOUTH-EAST APPROACH (T-Spawn -> Winding Market -> Site A S & E!) */
    ts_carve_rect_dim(tiles, dim, 68, 106, 98, 116);   /* T-to-East lower alley */
    ts_carve_rect_dim(tiles, dim, 48, 92, 70, 108);    /* T-Mid Cellar entrance */
    ts_wall_rect_dim(tiles, dim, 54, 98, 63, 101);     /* Off-axis Mid screen */
    ts_carve_rect_dim(tiles, dim, 49, 72, 62, 91);     /* Mid Ramp up to Bell-Tower */
    ts_carve_rect_dim(tiles, dim, 71, 91, 92, 100);    /* Lower Market cross-lane */
    ts_carve_rect_dim(tiles, dim, 88, 74, 96, 90);     /* South entrance into A (S!) */

    /* Far-East Outer Back Alley Loop (flanks Site A from East/NE!) */
    ts_carve_rect_dim(tiles, dim, 107, 58, 119, 66);   /* East doorway into A (E!) */
    ts_carve_rect_dim(tiles, dim, 113, 38, 119, 66);   /* Outer East Street */
    ts_carve_rect_dim(tiles, dim, 103, 38, 113, 45);   /* Links back to CT-East! */
    ts_wall_rect_dim(tiles, dim, 112, 58, 112, 66);
    ts_place_v_door_dim(tiles, dim, 112, 61);

    /* East Villa South Garden Loop (T-East flank to East Outer Alley) */
    ts_carve_rect_dim(tiles, dim, 99, 98, 119, 112);
    ts_carve_rect_dim(tiles, dim, 113, 67, 119, 97);
    ts_wall_rect_dim(tiles, dim, 106, 103, 110, 107);  /* Villa fountain pillar */

    /* Tactical cover: Fountain curbs, stalls & crates (flush or >= 3w clear!) */
    int jx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 28, 35, 36);           /* B-Cellar N rail */
    ts_low_vline_dim(tiles, dim, 38, 40, 45);           /* B-Cellar E rail */
    ts_place_crate_dim(tiles, dim, 26, 44 + jx, 28, 46 + jx);
    ts_low_hline_dim(tiles, dim, 88, 96, 56);           /* A-Piazza N rail */
    ts_low_vline_dim(tiles, dim, 85, 60, 66);           /* A-Piazza W rail */
    ts_place_crate_dim(tiles, dim, 98, 65 - jx, 101, 68 - jx);
    ts_place_crate_dim(tiles, dim, 18, 82, 21, 85);     /* West St wine cart */
    ts_low_hline_dim(tiles, dim, 60, 68, 34);           /* Upper Bazaar curb */
    ts_place_crate_dim(tiles, dim, 97, 25, 100, 28);    /* East CT lane crate (3w clear W/E) */
    ts_place_crate_dim(tiles, dim, 54, 78, 57, 81);     /* Mid ramp box */

    /* Guarantee clean T-Spawn pad (36..66, 112..120) */
    ts_fill_rect_dim(tiles, dim, 36, 112, 66, 120, TS_TILE_EMPTY);

    sp->blue_x0 = 36; sp->blue_y0 = 112; sp->blue_x1 = 66; sp->blue_y1 = 120; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 50; sp->red_y0 = 5; sp->red_x1 = 80; sp->red_y1 = 13; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->red_x0 = 52; sp->red_y0 = 5; sp->red_x1 = 82; sp->red_y1 = 13; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 11 — CORPORATE (112x112, Asymmetric CS Office Complex, W -> E)
 * Directly inspired by the annotated cs_office layout:
 *   T-Spawn Garage (SW)  <->  CT-Spawn Executive Lobby (NE)
 *   Site B (North-Mid Projector): mid-close to CT, 4 entrances (blue arrow mid!)
 *   Site A (South-East Boardroom): pushed FAR south from CT, 4 distinct entrances!
 *   Organic irregular room grid (Courtyard, Front Office, Cubicles, Paper, Breakroom)
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_11_corporate(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 11u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* True cs_office asymmetry: B tucked upper-mid (68,26), A far SE-east (89,68)! */
    env->site_b_x = 68.5f; env->site_b_y = 26.5f; env->site_b_r = 6.0f;
    env->site_a_x = 89.5f; env->site_a_y = 68.5f; env->site_a_r = 6.0f;

    /* T-Spawn Garage & Loading Dock (South-West corner, echoes Ref #2!) */
    ts_carve_rect_dim(tiles, dim, 5, 76, 23, 104);

    /* CT-Spawn Executive Lobby (North-East corner, echoes Ref #2!) */
    ts_carve_rect_dim(tiles, dim, 88, 9, 106, 32);

    /* Site B (North Projector Wing — 4 entrances: W hall, S Mid-arrow, E CT hall, N loop!) */
    ts_carve_rect_dim(tiles, dim, 58, 17, 79, 36);
    /* Site A (SE Boardroom — FAR from CT, 4 entrances: W Mid, S Main, N CT hall, E Annex!) */
    ts_carve_rect_dim(tiles, dim, 79, 58, 100, 79);

    /* WEST EXTERIOR COURTYARD & SNOW YARD (NW wing of cs_office!) */
    ts_carve_rect_dim(tiles, dim, 6, 40, 24, 75);       /* West Courtyard */
    ts_carve_rect_dim(tiles, dim, 10, 12, 32, 39);      /* NW Conference & Side Room */
    ts_carve_rect_dim(tiles, dim, 33, 16, 48, 34);      /* Upper West Office Suite */
    ts_carve_rect_dim(tiles, dim, 48, 22, 57, 29);      /* W Main Hall -> Site B (W!) */
    /* Door inside Upper West Office Suite */
    ts_wall_rect_dim(tiles, dim, 40, 16, 40, 34);
    ts_place_v_door_dim(tiles, dim, 40, 23);
    ts_carve_rect_dim(tiles, dim, 40, 17, 40, 20);      /* Open bypass */

    /* North Back Corridor linking NW <-> Site B (N) <-> CT Spawn */
    ts_carve_rect_dim(tiles, dim, 30, 7, 87, 13);
    ts_carve_rect_dim(tiles, dim, 65, 13, 72, 16);      /* North loop entry into B! */
    ts_wall_rect_dim(tiles, dim, 65, 14, 72, 14);
    ts_place_h_door_dim(tiles, dim, 68, 14);

    /* CT-to-B East Hall (straight E into Site B) */
    ts_carve_rect_dim(tiles, dim, 80, 22, 88, 29);

    /* CENTRAL HALLWAY SPINE (exact cs_office double cross-grid!) */
    ts_carve_rect_dim(tiles, dim, 25, 48, 49, 58);      /* West-Mid Hall */
    ts_carve_rect_dim(tiles, dim, 46, 35, 57, 74);      /* West Vertical Spine (3-tile overlap x=46..48 at y=34..35) */
    ts_carve_rect_dim(tiles, dim, 64, 37, 73, 47);      /* Blue-Arrow Mid -> Site B (S!) */
    ts_carve_rect_dim(tiles, dim, 49, 44, 78, 52);      /* Central Cubicle Corridor */
    ts_carve_rect_dim(tiles, dim, 58, 53, 70, 74);      /* Open Cubicle Bay */
    ts_carve_rect_dim(tiles, dim, 71, 64, 78, 72);      /* Mid-East Conn -> Site A (W!) */

    /* CT-to-A North Hall (long run down from NE CT Spawn -> Site A N!) */
    ts_carve_rect_dim(tiles, dim, 88, 33, 96, 57);
    /* Solid security baffle between CT-Spawn & Mid corridor */
    ts_wall_rect_dim(tiles, dim, 79, 42, 87, 50);

    /* East Outer Annex Loop (far-east flank behind Site A w/ breach door!) */
    ts_carve_rect_dim(tiles, dim, 97, 36, 106, 44);
    ts_carve_rect_dim(tiles, dim, 101, 44, 107, 88);
    ts_carve_rect_dim(tiles, dim, 100, 66, 103, 72);    /* Doorway into A (E!) */
    ts_wall_rect_dim(tiles, dim, 102, 66, 102, 72);
    ts_place_v_door_dim(tiles, dim, 102, 68);

    /* SOUTH GARAGE HALLWAY & LOADING BAY (T-Spawn -> SE -> Site A S!) */
    ts_carve_rect_dim(tiles, dim, 24, 92, 66, 102);     /* Long South Hall */
    ts_carve_rect_dim(tiles, dim, 28, 70, 48, 91);      /* Breakroom / Lobby */
    ts_wall_rect_dim(tiles, dim, 35, 77, 41, 83);       /* Breakroom table pillar */
    ts_carve_rect_dim(tiles, dim, 67, 85, 92, 102);     /* SE Loading Dock */
    ts_wall_rect_dim(tiles, dim, 76, 91, 82, 96);       /* Delivery truck block */
    ts_carve_rect_dim(tiles, dim, 86, 80, 94, 86);      /* South entrance into A (S!) */
    ts_carve_rect_dim(tiles, dim, 93, 88, 106, 95);     /* Join SE dock to East Annex */

    /* Breachable interior office doors for Breacher CQB flavor */
    ts_wall_rect_dim(tiles, dim, 54, 44, 54, 52);
    ts_place_v_door_dim(tiles, dim, 54, 47);
    ts_wall_rect_dim(tiles, dim, 60, 92, 60, 102);
    ts_place_v_door_dim(tiles, dim, 60, 95);
    ts_carve_rect_dim(tiles, dim, 60, 99, 60, 102);     /* Open bypass */

    /* Office Cover: Reception desks, cubicle partitions, server racks */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 61, 67, 59 + jy);      /* Cubicle row N */
    ts_low_hline_dim(tiles, dim, 61, 67, 68 - jy);      /* Cubicle row S */
    ts_low_vline_dim(tiles, dim, 14, 52, 60);           /* Courtyard planter rail */
    ts_place_crate_dim(tiles, dim, 62, 21, 65, 24);     /* Projector rack B */
    ts_low_hline_dim(tiles, dim, 71, 76, 30);           /* B-Table rail */
    ts_place_crate_dim(tiles, dim, 83, 62, 86, 65);     /* Boardroom pillar A */
    ts_low_vline_dim(tiles, dim, 94, 62, 69);           /* A-Desk rail */
    ts_place_crate_dim(tiles, dim, 19, 20, 23, 23);     /* NW conf desk */
    ts_place_crate_dim(tiles, dim, 91, 43, 93, 46);     /* CT-A hallway box */

    /* Clear T-Spawn (7..20, 78..101) & CT-Spawn (90..104, 11..29) */
    ts_fill_rect_dim(tiles, dim, 7, 78, 20, 101, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 90, 11, 104, 29, TS_TILE_EMPTY);

    sp->blue_x0 = 7; sp->blue_y0 = 78; sp->blue_x1 = 20; sp->blue_y1 = 101; sp->blue_aim = -TS_PI * 0.2f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 90; sp->red_y0 = 11; sp->red_x1 = 104; sp->red_y1 = 29; sp->red_aim = TS_PI * 0.8f;
    } else {
        sp->red_x0 = 90; sp->red_y0 = 11; sp->red_x1 = 104; sp->red_y1 = 26; sp->red_aim = TS_PI * 0.8f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 12 — MIRAGE GRAND (128x128, Full-Scale Asymmetric Mirage, E -> W)
 *   T-Spawn (E-south) <-> CT-Spawn (W-north)
 *   Site B (NW): deep Apartments + Market (door!) + Short/Catwalk + CT Back
 *   Site A (S-mid): pushed EAST toward Mid/T -> Palace + Ramp + Conn + Jungle
 *   Mid Courtyard w/ Sniper Window (LOW_COVER) & Underpass connector!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_12_mirage_grand(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 12u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric Mirage: B deep NW (33,26), A pushed east-south (53,94)! */
    env->site_b_x = 33.5f; env->site_b_y = 26.5f; env->site_b_r = 6.5f;
    env->site_a_x = 53.5f; env->site_a_y = 94.5f; env->site_a_r = 6.5f;

    /* T-Spawn (E-south) & CT-Spawn (W-north) */
    ts_carve_rect_dim(tiles, dim, 110, 52, 122, 86);
    ts_carve_rect_dim(tiles, dim, 6, 36, 17, 72);

    /* Site B (NW) & Site A (S-Mid) */
    ts_carve_rect_dim(tiles, dim, 20, 14, 46, 39);
    ts_carve_rect_dim(tiles, dim, 40, 81, 67, 108);

    /* CT-to-B Market Wing (S-W & W!) */
    ts_carve_rect_dim(tiles, dim, 7, 19, 19, 36);
    ts_carve_rect_dim(tiles, dim, 17, 40, 29, 54);      /* Market Kitchen room */
    ts_wall_rect_dim(tiles, dim, 17, 46, 29, 46);
    ts_place_h_door_dim(tiles, dim, 22, 46);
    ts_carve_rect_dim(tiles, dim, 26, 46, 29, 46);      /* Open Market Window bypass */
    ts_carve_rect_dim(tiles, dim, 21, 39, 28, 41);

    /* CT-to-A Long Jungle & Ticket Booth (W -> A) */
    ts_carve_rect_dim(tiles, dim, 10, 73, 24, 98);
    ts_carve_rect_dim(tiles, dim, 25, 88, 39, 98);

    /* SNIPER WINDOW ROOM (vaultable LOW_COVER east face into Mid!) */
    ts_carve_rect_dim(tiles, dim, 30, 56, 47, 68);
    ts_wall_rect_dim(tiles, dim, 47, 56, 47, 68);
    ts_carve_rect_dim(tiles, dim, 47, 59, 47, 64);
    ts_low_vline_dim(tiles, dim, 47, 59, 64);
    ts_carve_rect_dim(tiles, dim, 18, 59, 29, 66);      /* CT -> Window rear */
    ts_wall_rect_dim(tiles, dim, 28, 59, 28, 66);
    ts_place_v_door_dim(tiles, dim, 28, 62);

    /* CENTRAL MID PLAZA & T-MID ARCHWAYS (kills E<->W SpLOS!) */
    ts_carve_rect_dim(tiles, dim, 48, 46, 92, 74);
    ts_wall_rect_dim(tiles, dim, 70, 54, 75, 64);       /* Top-Mid Boxes pillar */
    ts_carve_rect_dim(tiles, dim, 93, 52, 109, 60);     /* T-Mid North arch */
    ts_carve_rect_dim(tiles, dim, 93, 72, 109, 80);     /* T-Mid South arch */

    /* SHORT / CATWALK & UNDERPASS (Mid -> Site B SE!) */
    ts_carve_rect_dim(tiles, dim, 48, 30, 62, 46);      /* Catwalk -> B (E-S!) */
    ts_carve_rect_dim(tiles, dim, 47, 29, 51, 35);
    /* Underpass loop connecting Window/CT to Short */
    ts_carve_rect_dim(tiles, dim, 35, 42, 47, 49);
    ts_wall_rect_dim(tiles, dim, 40, 42, 40, 49);
    ts_place_v_door_dim(tiles, dim, 40, 44);

    /* CONNECTOR (Mid -> Site A N!) */
    ts_carve_rect_dim(tiles, dim, 48, 74, 59, 81);

    /* NORTH LANE: T-Spawn -> B-Apartments (long elevated wing!) -> Site B (E!) */
    ts_carve_rect_dim(tiles, dim, 94, 14, 118, 51);     /* T-to-Apts stairs */
    ts_carve_rect_dim(tiles, dim, 47, 14, 94, 24);      /* B-Apartments hall */
    ts_wall_rect_dim(tiles, dim, 72, 14, 72, 24);
    ts_place_v_door_dim(tiles, dim, 72, 17);
    ts_carve_rect_dim(tiles, dim, 72, 21, 72, 24);      /* Open bypass */

    /* SOUTH LANE: T-Spawn -> A-Ramp & Breachable Palace -> Site A (E!) */
    ts_carve_rect_dim(tiles, dim, 94, 87, 118, 114);    /* T-to-A stairs */
    ts_carve_rect_dim(tiles, dim, 68, 98, 94, 110);     /* A-Ramp wide street */
    ts_carve_rect_dim(tiles, dim, 68, 82, 93, 92);      /* A-Palace wing */
    ts_wall_rect_dim(tiles, dim, 80, 82, 80, 92);
    ts_place_v_door_dim(tiles, dim, 80, 85);

    /* Mirage Tactical Cover: Tetris, Triple, Van, Cart, Bench */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_place_crate_dim(tiles, dim, 60, 87 + jy, 63, 90 + jy); /* Tetris (3w clear S) */
    ts_place_crate_dim(tiles, dim, 48, 88, 51, 91);           /* Triple */
    ts_low_vline_dim(tiles, dim, 60, 97, 102);                /* A-Site edge */
    ts_low_hline_dim(tiles, dim, 35, 42, 21);                 /* B-Van */
    ts_place_crate_dim(tiles, dim, 26, 22, 29, 25);           /* B-Site crate */
    ts_low_vline_dim(tiles, dim, 42, 26, 33);                 /* B-Site edge */
    ts_place_crate_dim(tiles, dim, 82, 56, 85, 60);           /* Mid-Cart */
    ts_low_hline_dim(tiles, dim, 55, 64, 53);                 /* Top-Mid rail */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 112, 54, 121, 84, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 6, 38, 15, 70, TS_TILE_EMPTY);

    sp->blue_x0 = 112; sp->blue_y0 = 54; sp->blue_x1 = 121; sp->blue_y1 = 84; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 6; sp->red_y0 = 38; sp->red_x1 = 15; sp->red_y1 = 70; sp->red_aim = 0.0f;
    } else {
        sp->red_x0 = 6; sp->red_y0 = 36; sp->red_x1 = 15; sp->red_y1 = 62; sp->red_aim = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 13 — DUST VALLEY (128x128, Authentic Asymmetric Dust2, S -> N)
 * Faithful de_dust2 asymmetry from Ref #3:
 *   CT-Spawn shifted right-of-center (closer to A!), T-Spawn left-of-center!
 *   Site B (NW corner, y=26.5): MUCH farther from CT -> deep B-retake challenge!
 *   Site A (NE-east, y=45.5):   pushed south along Long A + Catwalk / Short A!
 *   Winding Upper/Lower B Tunnels, dogleg Long Doors, angled Mid Doors!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_13_dust_valley(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 13u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Authentic Dust2 asymmetry: CT shifted right, Site B deep NW, Site A farther south-east */
    env->site_b_x = 24.5f;  env->site_b_y = 26.5f; env->site_b_r = 6.5f;
    env->site_a_x = 102.5f; env->site_a_y = 45.5f; env->site_a_r = 6.5f;

    /* T-Spawn shifted LEFT-of-center (authentic Ref #3 green spawn box!) */
    ts_carve_rect_dim(tiles, dim, 26, 109, 72, 122);
    /* CT-Spawn shifted RIGHT-of-center (authentic Ref #3 CT spawn!) */
    ts_carve_rect_dim(tiles, dim, 58, 12, 92, 23);

    /* Site B (far NW corner — deep retake!) */
    ts_carve_rect_dim(tiles, dim, 10, 12, 36, 38);
    /* Site A (pushed down-east — farther from CT, crisp 3-portal walls!) */
    ts_carve_rect_dim(tiles, dim, 89, 34, 116, 57);

    /* CT-to-B Back Ramp (long straight run from CT spawn west -> B!) */
    ts_carve_rect_dim(tiles, dim, 37, 12, 57, 20);
    /* CT-to-A Ramp (clean 8-wide neck curving down into A from N!) */
    ts_carve_rect_dim(tiles, dim, 93, 12, 106, 22);
    ts_carve_rect_dim(tiles, dim, 98, 22, 105, 33);

    /* CT-Mid drop (staggered behind solid baffle -> zero tick-0 SpLOS!) */
    ts_carve_rect_dim(tiles, dim, 49, 21, 58, 30);
    ts_carve_rect_dim(tiles, dim, 49, 29, 76, 36);
    ts_wall_rect_dim(tiles, dim, 60, 24, 82, 28);      /* Solid CT backwall */

    /* WEST LANE: Winding B-Tunnels -> Upper B -> Site B (S) */
    ts_carve_rect_dim(tiles, dim, 8, 96, 25, 116);     /* T-to-B wide court */
    ts_carve_rect_dim(tiles, dim, 8, 66, 21, 95);      /* Dark B alley */
    ts_carve_rect_dim(tiles, dim, 10, 50, 34, 66);     /* Upper B Tunnels */
    ts_carve_rect_dim(tiles, dim, 16, 39, 25, 49);     /* Upper B mouth (S -> B) */

    /* LOWER B TUNNEL (Upper B <-> Mid, diagonal step!) */
    ts_carve_rect_dim(tiles, dim, 35, 56, 50, 65);
    ts_wall_rect_dim(tiles, dim, 42, 56, 42, 65);
    ts_place_v_door_dim(tiles, dim, 42, 59);
    ts_carve_rect_dim(tiles, dim, 42, 63, 42, 65);     /* Open bypass */

    /* CENTER LANE: Suicide (left-shifted!) -> Lower Mid -> Mid Doors -> CT Mid */
    ts_carve_rect_dim(tiles, dim, 48, 95, 68, 108);    /* Suicide */
    ts_wall_rect_dim(tiles, dim, 54, 97, 61, 101);     /* Suicide baffle (0 SpLOS) */
    ts_carve_rect_dim(tiles, dim, 50, 54, 71, 94);     /* Lower Mid */
    /* Iconic Mid Double-Doors (slightly left-of-center x=55..67) */
    ts_carve_rect_dim(tiles, dim, 55, 46, 67, 53);
    ts_wall_rect_dim(tiles, dim, 60, 47, 62, 51);
    ts_carve_rect_dim(tiles, dim, 47, 37, 74, 45);     /* CT Mid Crossroads */

    /* MID-TO-B CORRIDOR (Door + vaultable B-Window!) */
    ts_carve_rect_dim(tiles, dim, 37, 26, 48, 36);
    ts_wall_rect_dim(tiles, dim, 40, 26, 40, 36);
    ts_place_v_door_dim(tiles, dim, 40, 31);
    ts_carve_rect_dim(tiles, dim, 40, 27, 40, 29);
    ts_low_vline_dim(tiles, dim, 40, 27, 29);

    /* CATWALK / SHORT A (Mid rises east & turns straight into Site A W!) */
    ts_carve_rect_dim(tiles, dim, 72, 46, 84, 56);
    ts_carve_rect_dim(tiles, dim, 76, 40, 88, 50);

    /* EAST LANE: Long Dogleg -> Long Doors House -> Wide Long A / Pit -> Site A */
    ts_carve_rect_dim(tiles, dim, 73, 105, 114, 116);  /* T-to-Long run */
    ts_carve_rect_dim(tiles, dim, 92, 82, 117, 104);   /* Long A Gatehouse */
    ts_wall_rect_dim(tiles, dim, 92, 91, 117, 93);     /* Solid 3-thick pier */
    ts_carve_rect_dim(tiles, dim, 97, 91, 102, 93);
    ts_wall_rect_dim(tiles, dim, 97, 92, 102, 92);
    ts_place_h_door_dim(tiles, dim, 99, 92);           /* Long Double Door */
    ts_carve_rect_dim(tiles, dim, 108, 91, 114, 93);   /* Open arch bypass */
    ts_carve_rect_dim(tiles, dim, 100, 58, 119, 81);   /* Wide Long A Street + Pit */

    /* Extra Long-to-Mid Side Connector (T flank!) */
    ts_carve_rect_dim(tiles, dim, 72, 81, 91, 88);
    ts_wall_rect_dim(tiles, dim, 81, 81, 81, 88);
    ts_place_v_door_dim(tiles, dim, 81, 84);

    /* Iconic Dust2 Cover: X-Box, Pit, Catwalk rail, Goose, B-Car, B-Plat */
    int jx = jit ? rng_range(mrng, -1, 1) : 0;
    ts_place_crate_dim(tiles, dim, 58 + jx, 64, 62 + jx, 68);  /* X-Box */
    ts_low_hline_dim(tiles, dim, 104, 111, 70);                /* Long A Pit rail */
    ts_place_crate_dim(tiles, dim, 106, 61, 109, 64);          /* A-Long corner box */
    ts_low_hline_dim(tiles, dim, 89, 95, 49);                  /* Short A rail */
    ts_place_crate_dim(tiles, dim, 99, 38, 103, 41);           /* A-Site default */
    ts_place_crate_dim(tiles, dim, 109, 37, 111, 39);          /* Goose */
    ts_low_hline_dim(tiles, dim, 10, 17, 32);                  /* B-Car (flush W) */
    ts_low_hline_dim(tiles, dim, 18, 25, 17);                  /* B-Platform */
    ts_place_crate_dim(tiles, dim, 17, 23, 20, 26);            /* B-Default box */
    ts_place_crate_dim(tiles, dim, 29, 28, 32, 31);            /* B-Window box */

    /* Extra Long-A & Upper-B micro-cover crates (clear >= 3w aisles) */
    ts_place_crate_dim(tiles, dim, 112, 73, 115, 76);          /* Pit wall crate */
    ts_place_crate_dim(tiles, dim, 13, 78, 16, 81);            /* Dark B alley box */

    /* Clear spawn pads */
    ts_fill_rect_dim(tiles, dim, 30, 112, 68, 120, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 60, 13, 90, 21, TS_TILE_EMPTY);

    sp->blue_x0 = 30; sp->blue_y0 = 112; sp->blue_x1 = 68; sp->blue_y1 = 120; sp->blue_aim = -TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 60; sp->red_y0 = 13; sp->red_x1 = 90; sp->red_y1 = 21; sp->red_aim = TS_PI * 0.5f;
    } else {
        sp->red_x0 = 62; sp->red_y0 = 13; sp->red_x1 = 90; sp->red_y1 = 21; sp->red_aim = TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 14 — INFERNO MANOR (112x112, Asymmetric Full-Scale Inferno, W -> E)
 *   T-Spawn (W-south) <-> CT-Spawn (E-north)
 *   Site B (NE): curved Banana w/ Car & Coffins + CT Arch + Garden Back
 *   Site A (S-mid): pushed WEST farther from CT -> Apts + Boiler + Library!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_14_inferno_manor(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 14u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric Inferno: B NE (75,25), A pushed west-south (67,83)! */
    env->site_b_x = 75.5f; env->site_b_y = 25.5f; env->site_b_r = 6.0f;
    env->site_a_x = 67.5f; env->site_a_y = 83.5f; env->site_a_r = 6.0f;

    /* T-Spawn (W-south) & CT-Spawn (E-north) */
    ts_carve_rect_dim(tiles, dim, 5, 48, 16, 78);
    ts_carve_rect_dim(tiles, dim, 95, 22, 106, 52);

    /* Site B (NE Fountain) & Site A (S-mid Piazza) */
    ts_carve_rect_dim(tiles, dim, 63, 13, 87, 37);
    ts_carve_rect_dim(tiles, dim, 55, 71, 79, 95);

    /* NORTH BANANA (iconic curved alley w/ Car & flash pockets!) */
    ts_carve_rect_dim(tiles, dim, 8, 22, 20, 48);       /* T-Ramp to Banana */
    ts_carve_rect_dim(tiles, dim, 10, 10, 62, 22);      /* Curved Banana street */
    ts_wall_rect_dim(tiles, dim, 31, 10, 36, 13);       /* Half-wall pocket */

    /* CT Arch -> B (E) & CT Back-Coffins (N) */
    ts_carve_rect_dim(tiles, dim, 88, 22, 95, 31);      /* CT Arch into B (E) */
    ts_carve_rect_dim(tiles, dim, 80, 6, 104, 12);      /* Back Construction / Coffins */
    ts_carve_rect_dim(tiles, dim, 96, 12, 104, 21);

    /* CT Spine -> Library -> Site A (E!) */
    ts_carve_rect_dim(tiles, dim, 92, 53, 103, 89);     /* Long CT Library run */
    ts_carve_rect_dim(tiles, dim, 80, 80, 91, 89);      /* Library mouth into A (E) */

    /* CENTRAL MID, BELL-TOWER & BOILER */
    ts_carve_rect_dim(tiles, dim, 17, 50, 34, 66);      /* T-Mid ramp */
    ts_wall_rect_dim(tiles, dim, 22, 50, 27, 57);       /* Off-center screen (flush N, 0 SpLOS) */
    ts_carve_rect_dim(tiles, dim, 34, 38, 56, 65);      /* Bell-Tower plaza */
    ts_wall_rect_dim(tiles, dim, 43, 48, 48, 54);       /* Tower pillar */
    /* Mid -> Arch/Garden (S -> B!) */
    ts_carve_rect_dim(tiles, dim, 67, 38, 76, 51);
    ts_carve_rect_dim(tiles, dim, 57, 44, 66, 52);      /* Link Bell-Tower -> Garden */
    /* Garden -> CT Spawn (E) */
    ts_carve_rect_dim(tiles, dim, 77, 44, 94, 52);
    /* Mid -> Boiler -> Site A (N!) */
    ts_carve_rect_dim(tiles, dim, 58, 58, 69, 70);
    ts_wall_rect_dim(tiles, dim, 58, 64, 69, 64);
    ts_place_h_door_dim(tiles, dim, 62, 64);
    ts_carve_rect_dim(tiles, dim, 67, 64, 69, 64);      /* Open bypass */

    /* SOUTH SECOND MID & BREACHABLE APARTMENTS WING -> Site A (W & S!) */
    ts_carve_rect_dim(tiles, dim, 10, 79, 28, 103);     /* Second Mid court */
    ts_carve_rect_dim(tiles, dim, 29, 86, 54, 104);     /* Apartments wing */
    ts_wall_rect_dim(tiles, dim, 41, 86, 41, 104);
    ts_place_v_door_dim(tiles, dim, 41, 93);
    ts_carve_rect_dim(tiles, dim, 41, 98, 41, 102);     /* Open balcony bypass */
    /* Extra Balcony stair rising to Site A S! */
    ts_carve_rect_dim(tiles, dim, 59, 96, 70, 105);
    ts_carve_rect_dim(tiles, dim, 46, 98, 58, 105);
    /* Doorway joining Bell-Tower <-> Apartments */
    ts_carve_rect_dim(tiles, dim, 35, 66, 43, 85);
    ts_wall_rect_dim(tiles, dim, 35, 76, 43, 76);
    ts_place_h_door_dim(tiles, dim, 38, 76);

    /* Iconic Inferno cover: Banana Car, B-Fountain, Coffins, Pit & Piazza rails */
    int car_dx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline_dim(tiles, dim, 40 + car_dx, 45 + car_dx, 17);
    ts_low_hline_dim(tiles, dim, 71, 79, 32);           /* B-Fountain rail */
    ts_place_crate_dim(tiles, dim, 81, 17, 84, 20);     /* Coffins */
    ts_low_hline_dim(tiles, dim, 63, 71, 77);           /* A-Piazza N rail */
    ts_low_vline_dim(tiles, dim, 75, 81, 87);           /* A-Pit rail */
    ts_place_crate_dim(tiles, dim, 61, 86, 64, 89);     /* A-Default box */
    ts_place_crate_dim(tiles, dim, 17, 90, 20, 93);     /* Second Mid crate */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 6, 50, 15, 76, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 96, 24, 105, 50, TS_TILE_EMPTY);

    sp->blue_x0 = 6; sp->blue_y0 = 50; sp->blue_x1 = 15; sp->blue_y1 = 76; sp->blue_aim = 0.0f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 96; sp->red_y0 = 24; sp->red_x1 = 105; sp->red_y1 = 50; sp->red_aim = TS_PI;
    } else {
        sp->red_x0 = 96; sp->red_y0 = 22; sp->red_x1 = 105; sp->red_y1 = 44; sp->red_aim = TS_PI;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 15 — OVERPASS PARK (128x128, Full-Scale Asymmetric Overpass, SW -> NE)
 *   Site A (NW Park): far west from CT NE -> Fountain/Long, Restrooms, Bank
 *   Site B (SE Canal): far south from CT NE -> Monster, Short Water, Connector, CT Back
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_15_overpass_park(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 15u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Both sites farther from CT NE for active mid-park & canal fights (CT < T strictly!) */
    env->site_a_x = 42.5f; env->site_a_y = 30.5f; env->site_a_r = 6.5f;
    env->site_b_x = 88.5f; env->site_b_y = 78.5f; env->site_b_r = 6.5f;

    /* T-Spawn (SW) & CT-Spawn (NE) */
    ts_carve_rect_dim(tiles, dim, 10, 96, 30, 118);
    ts_carve_rect_dim(tiles, dim, 96, 10, 118, 30);

    /* Site A (NW Park Plaza) & Site B (SE B-Sluice, pushed closer to CT than T) */
    ts_carve_rect_dim(tiles, dim, 28, 17, 56, 44);
    ts_carve_rect_dim(tiles, dim, 74, 65, 102, 92);

    /* WEST PARK & PLAYGROUND -> Site A (S & W!) */
    ts_carve_rect_dim(tiles, dim, 11, 56, 26, 95);      /* Playground climb */
    ts_carve_rect_dim(tiles, dim, 11, 30, 27, 56);      /* Long A park avenue */
    ts_carve_rect_dim(tiles, dim, 18, 22, 27, 30);      /* Long A -> Site A (W!) */

    /* RESTROOMS & CENTRAL CONNECTOR (linking Park <-> Canal <-> B!) */
    ts_carve_rect_dim(tiles, dim, 34, 45, 56, 63);      /* Restrooms plaza */
    ts_wall_rect_dim(tiles, dim, 43, 52, 49, 57);       /* Restrooms core pillar */
    ts_carve_rect_dim(tiles, dim, 27, 58, 33, 66);      /* Playground -> Restrooms */
    /* Central Connector Room (Restrooms -> Water/B!) */
    ts_carve_rect_dim(tiles, dim, 57, 54, 78, 71);
    ts_wall_rect_dim(tiles, dim, 67, 54, 67, 71);
    ts_place_v_door_dim(tiles, dim, 67, 60);
    ts_carve_rect_dim(tiles, dim, 67, 66, 67, 70);      /* Open bypass */

    /* BANK & NORTH OVERPASS (CT -> Site A E!) */
    ts_carve_rect_dim(tiles, dim, 57, 15, 95, 29);      /* CT-to-A Long Road */
    ts_carve_rect_dim(tiles, dim, 57, 30, 74, 40);      /* Bank wing -> A (E!) */
    ts_wall_rect_dim(tiles, dim, 65, 30, 65, 40);
    ts_place_v_door_dim(tiles, dim, 65, 34);

    /* SOUTH MONSTER TUNNEL (longer dogleg -> T arrives after CT!) */
    ts_carve_rect_dim(tiles, dim, 31, 106, 78, 118);
    ts_carve_rect_dim(tiles, dim, 72, 93, 82, 110);
    ts_wall_rect_dim(tiles, dim, 45, 109, 54, 113);     /* Tunnel divider */

    /* DRAINED CANAL WATER (diagonal trench connecting T-side -> B N!) */
    ts_carve_rect_dim(tiles, dim, 31, 74, 73, 86);      /* Short Water */
    ts_carve_rect_dim(tiles, dim, 27, 67, 35, 74);      /* Join Restrooms -> Water */
    ts_carve_rect_dim(tiles, dim, 72, 56, 91, 65);      /* Water -> B (N, zero DIAG at 88,56!) */

    /* EAST CT OVERPASS VIADUCT (CT -> Site B E-N!) */
    ts_carve_rect_dim(tiles, dim, 103, 31, 117, 88);
    ts_carve_rect_dim(tiles, dim, 102, 76, 106, 84);    /* East viaduct mouth -> B (E!) */
    /* Cross-link from Viaduct -> Bank/Connector */
    ts_carve_rect_dim(tiles, dim, 79, 44, 102, 56);
    ts_wall_rect_dim(tiles, dim, 88, 44, 88, 56);
    ts_place_v_door_dim(tiles, dim, 88, 49);

    /* Park/Truck/Canal Cover */
    int jx = jit ? rng_range(mrng, -2, 2) : 0;
    ts_place_crate_dim(tiles, dim, 46 + jx, 23, 50 + jx, 26); /* A-Truck */
    ts_low_hline_dim(tiles, dim, 35, 44, 38);                 /* A-Flowerbed */
    ts_low_hline_dim(tiles, dim, 79, 88, 73);                 /* B-Canal parapet */
    ts_place_crate_dim(tiles, dim, 91, 82, 95, 85);           /* B-Pillar */
    ts_low_hline_dim(tiles, dim, 46, 56, 78);                 /* Water rail */
    ts_place_crate_dim(tiles, dim, 16, 68, 19, 71);           /* Playground box */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 12, 98, 28, 116, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 98, 12, 116, 28, TS_TILE_EMPTY);

    sp->blue_x0 = 12; sp->blue_y0 = 98; sp->blue_x1 = 28; sp->blue_y1 = 116; sp->blue_aim = -TS_PI * 0.25f;
    sp->red_x0 = 98; sp->red_y0 = 12; sp->red_x1 = 116; sp->red_y1 = 28; sp->red_aim = TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 16 — VERTIGO DECK (96x96, Asymmetric Construction Deck, S -> N)
 *   T-Spawn (S-west) <-> CT-Spawn (N-east)
 *   Solid Elevator Shaft Cores carving A-Ramp (E), Mid Hall, B-Stairs (W)
 *   Site A (E-mid): pushed south off CT; Site B (NW): far west off CT!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_16_vertigo_deck(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 96;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 16u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric Vertigo: A pushed south-east (74,44), B far NW (22,29)! */
    env->site_a_x = 74.5f; env->site_a_y = 44.5f; env->site_a_r = 5.5f;
    env->site_b_x = 22.5f; env->site_b_y = 29.5f; env->site_b_r = 5.5f;

    /* T-Spawn (S-west) & CT-Spawn (N-east) */
    ts_carve_rect_dim(tiles, dim, 16, 80, 48, 90);
    ts_carve_rect_dim(tiles, dim, 46, 5, 78, 15);

    /* Site A (East Crane Deck) & Site B (NW Scaffolding Deck) */
    ts_carve_rect_dim(tiles, dim, 63, 33, 86, 56);
    ts_carve_rect_dim(tiles, dim, 10, 18, 34, 41);

    /* CENTRAL ELEVATOR SHAFTS & CORRIDOR (thick structural concrete cores!) */
    ts_carve_rect_dim(tiles, dim, 35, 42, 62, 62);      /* Main Elevator Hall */
    ts_wall_rect_dim(tiles, dim, 44, 47, 52, 56);       /* Solid crane core */
    /* East Elevator Doorway -> Site A (W!) */
    ts_carve_rect_dim(tiles, dim, 58, 42, 62, 49);
    /* West Elevator -> Site B (S-E!) */
    ts_carve_rect_dim(tiles, dim, 26, 42, 34, 49);
    /* Mid North Drop (joins CT -> Elevator Hall via staggered baffle, 0 SpLOS!) */
    ts_carve_rect_dim(tiles, dim, 42, 16, 56, 36);
    ts_wall_rect_dim(tiles, dim, 46, 16, 52, 21);       /* CT screen */
    ts_carve_rect_dim(tiles, dim, 44, 37, 52, 41);

    /* EAST LANE: A-Ramp / Scaffolding (S-east -> Site A S & E!) */
    ts_carve_rect_dim(tiles, dim, 49, 76, 86, 86);      /* T-to-A Ramp hall */
    ts_carve_rect_dim(tiles, dim, 72, 57, 88, 76);      /* A-Ramp climb (S -> A!) */
    /* CT-to-A North Crane Lane (N -> A!) */
    ts_carve_rect_dim(tiles, dim, 68, 16, 82, 32);

    /* WEST LANE: B-Stairs (T -> W -> Site B S & W!) */
    ts_carve_rect_dim(tiles, dim, 7, 42, 17, 85);       /* West Scaffolding stairs */
    ts_carve_rect_dim(tiles, dim, 17, 74, 24, 80);      /* Join T-Spawn W */
    ts_carve_rect_dim(tiles, dim, 14, 42, 22, 46);      /* B-Stairs mouth -> B (S!) */
    /* CT-to-B Back Hall (N-east -> B N!) */
    ts_carve_rect_dim(tiles, dim, 16, 8, 45, 16);
    ts_carve_rect_dim(tiles, dim, 16, 16, 26, 18);

    /* Breachable drywall elevator service doors */
    ts_wall_rect_dim(tiles, dim, 38, 22, 41, 31);
    ts_carve_rect_dim(tiles, dim, 35, 22, 41, 31);      /* Mid-to-B upper connector */
    ts_wall_rect_dim(tiles, dim, 38, 22, 38, 31);
    ts_place_v_door_dim(tiles, dim, 38, 26);

    ts_carve_rect_dim(tiles, dim, 57, 25, 67, 32);      /* Mid-to-A upper connector */
    ts_wall_rect_dim(tiles, dim, 62, 25, 62, 32);
    ts_place_v_door_dim(tiles, dim, 62, 28);

    /* Scaffolding guardrails & unfinished drywall cover */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 69, 77, 48);           /* A-Crane rail */
    ts_place_crate_dim(tiles, dim, 77, 39 + jy, 80, 42 + jy);
    ts_low_hline_dim(tiles, dim, 17, 25, 34);           /* B-Stairs rail */
    ts_place_crate_dim(tiles, dim, 22, 22 - jy, 25, 25 - jy);
    ts_low_vline_dim(tiles, dim, 76, 62, 69);           /* A-Ramp rail */
    ts_place_crate_dim(tiles, dim, 11, 60, 13, 64);     /* West Scaffold box */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 18, 81, 46, 89, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 47, 6, 76, 14, TS_TILE_EMPTY);

    sp->blue_x0 = 18; sp->blue_y0 = 81; sp->blue_x1 = 46; sp->blue_y1 = 89; sp->blue_aim = -TS_PI * 0.5f;
    sp->red_x0 = 47; sp->red_y0 = 6; sp->red_x1 = 76; sp->red_y1 = 14; sp->red_aim = TS_PI * 0.5f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 17 — COBBLESTONE (128x128, Asymmetric Castle Keep, NW -> SE)
 *   Thick masonry ramparts, Gatehouse, Central Drop Room Keep, Cloister Tower
 *   Site A (NE Cloister) & Site B (SW Courtyard) — balanced far from CT SE!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_17_cobblestone(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 128;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 17u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric castle sites: pulled closer to CT SE so CT arrives strictly before T */
    env->site_a_x = 95.5f; env->site_a_y = 42.5f; env->site_a_r = 6.5f;
    env->site_b_x = 44.5f; env->site_b_y = 92.5f; env->site_b_r = 6.5f;

    /* T-Spawn (NW) & CT-Spawn (SE, slightly tighter inside castle keep) */
    ts_carve_rect_dim(tiles, dim, 10, 10, 29, 29);
    ts_carve_rect_dim(tiles, dim, 94, 94, 117, 117);

    /* Site A (NE Cloister) & Site B (SW Courtyard) */
    ts_carve_rect_dim(tiles, dim, 82, 29, 109, 56);
    ts_carve_rect_dim(tiles, dim, 30, 79, 58, 106);

    /* CASTLE GATEHOUSE & LONG A BATTLEMENT (T -> A W!) */
    ts_carve_rect_dim(tiles, dim, 30, 10, 88, 28);
    ts_wall_rect_dim(tiles, dim, 48, 13, 55, 19);       /* Gatehouse pier */
    ts_carve_rect_dim(tiles, dim, 72, 22, 81, 34);      /* Long A mouth -> A (W!) */

    /* B-LONG & CHICKEN COOP (T -> B N!) */
    ts_carve_rect_dim(tiles, dim, 10, 30, 26, 86);
    ts_carve_rect_dim(tiles, dim, 10, 52, 34, 66);      /* Chicken Coop hall */
    ts_wall_rect_dim(tiles, dim, 24, 52, 24, 66);
    ts_place_v_door_dim(tiles, dim, 24, 57);
    ts_carve_rect_dim(tiles, dim, 24, 62, 24, 66);      /* Open bypass */
    ts_carve_rect_dim(tiles, dim, 20, 79, 30, 88);      /* B-Long mouth -> B (W!) */

    /* CENTRAL DROP ROOM KEEP (4-way castle hub connecting everything!) */
    ts_carve_rect_dim(tiles, dim, 52, 50, 74, 72);
    ts_wall_rect_dim(tiles, dim, 60, 58, 66, 64);       /* Central keep pillar */
    ts_carve_rect_dim(tiles, dim, 29, 29, 48, 46);      /* NW Courtyard (flush, zero DIAG!) */
    ts_carve_rect_dim(tiles, dim, 42, 46, 51, 56);      /* Courtyard -> Drop */
    ts_carve_rect_dim(tiles, dim, 75, 48, 86, 62);      /* Drop -> Site A (S-W!) */
    ts_carve_rect_dim(tiles, dim, 49, 73, 62, 84);      /* Drop -> Site B (E-N!) */

    /* EAST CLOISTER / TOWER -> CT (CT -> A S & E!) */
    ts_carve_rect_dim(tiles, dim, 107, 57, 119, 97);    /* Outer East Rampart */
    ts_carve_rect_dim(tiles, dim, 96, 57, 108, 72);     /* South-A entry */
    ts_carve_rect_dim(tiles, dim, 80, 69, 97, 86);      /* Mid-CT cross hall */
    ts_wall_rect_dim(tiles, dim, 88, 69, 88, 86);
    ts_place_v_door_dim(tiles, dim, 88, 75);

    /* SOUTH RAMP -> CT (CT -> B E & S!) */
    ts_carve_rect_dim(tiles, dim, 59, 99, 97, 117);     /* South CT wall road */
    /* Open Castle NE terrace & Outer West yard for lower IoU vs Overpass */
    ts_carve_rect_dim(tiles, dim, 92, 8, 120, 28);
    ts_carve_rect_dim(tiles, dim, 96, 22, 104, 29);

    /* Battlements, Statue & Courtyard cover */
    int js = jit ? rng_range(mrng, -2, 2) : 0;
    ts_low_hline_dim(tiles, dim, 90, 99, 50);           /* A-Site curb */
    ts_place_crate_dim(tiles, dim, 96 + js, 35, 99 + js, 38); /* Cloister crate */
    ts_low_hline_dim(tiles, dim, 38, 47, 85);           /* B-Platform rail */
    ts_wall_rect_dim(tiles, dim, 50, 93, 53, 97);       /* B-Statue pillar */
    ts_place_crate_dim(tiles, dim, 36, 98, 39, 101);    /* B-Default crate */
    ts_place_crate_dim(tiles, dim, 35, 36, 39, 39);     /* Courtyard fountain */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 11, 11, 27, 27, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 96, 96, 112, 112, TS_TILE_EMPTY);

    sp->blue_x0 = 11; sp->blue_y0 = 11; sp->blue_x1 = 27; sp->blue_y1 = 27; sp->blue_aim = TS_PI * 0.25f;
    sp->red_x0 = 96; sp->red_y0 = 96; sp->red_x1 = 112; sp->red_y1 = 112; sp->red_aim = -TS_PI * 0.75f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 18 — ZIGGURAT (112x112, Asymmetric Jungle Temple & 3 Bridges, N -> S)
 *   T-Spawn (N-west) <-> CT-Spawn (S-east)
 *   Central Water Trench spanned by 3 distinct Stone Bridges (W, Mid, E)
 *   Site B (W-mid): far NW from CT SE; Site A (E-south): pushed south-east!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_18_ziggurat(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 112;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 18u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric temple: BOTH sites strictly closer to CT SE than T NW! */
    env->site_b_x = 29.5f; env->site_b_y = 74.5f; env->site_b_r = 6.0f;
    env->site_a_x = 84.5f; env->site_a_y = 70.5f; env->site_a_r = 6.0f;

    /* T-Spawn (N-west) & CT-Spawn (S-east) */
    ts_carve_rect_dim(tiles, dim, 20, 5, 56, 15);
    ts_carve_rect_dim(tiles, dim, 56, 97, 92, 106);

    /* NORTH TEMPLE COURTYARD (leading to 3 stone bridges!) */
    ts_carve_rect_dim(tiles, dim, 14, 16, 96, 36);
    ts_wall_rect_dim(tiles, dim, 34, 21, 48, 28);       /* Temple block W */
    ts_wall_rect_dim(tiles, dim, 64, 21, 78, 28);       /* Temple block E */

    /* CENTRAL CHASM / WATER TRENCH (solid edges framing 3 distinct bridges!) */
    ts_carve_rect_dim(tiles, dim, 18, 37, 27, 61);      /* West Bridge (longer climb to B!) */
    ts_carve_rect_dim(tiles, dim, 49, 37, 63, 49);      /* Center Sanctum Bridge */
    ts_carve_rect_dim(tiles, dim, 83, 37, 92, 57);      /* East Long Bridge */
    /* Vaultable parapet edges in central trench rooms */
    ts_low_vline_dim(tiles, dim, 49, 41, 45);
    ts_low_vline_dim(tiles, dim, 63, 41, 45);

    /* Site B (SW Shrine) & Site A (East Altar) */
    ts_carve_rect_dim(tiles, dim, 17, 62, 42, 87);
    ts_carve_rect_dim(tiles, dim, 72, 58, 98, 84);

    /* 1-DOOR INNER SANCTUM SHRINE (fast central rotation hub!) */
    ts_carve_rect_dim(tiles, dim, 46, 50, 66, 76);
    ts_wall_rect_dim(tiles, dim, 54, 61, 58, 65);       /* Inner altar */
    ts_carve_rect_dim(tiles, dim, 43, 66, 46, 74);      /* Sanctum -> B (E!) */
    ts_carve_rect_dim(tiles, dim, 67, 66, 71, 73);      /* Sanctum -> A (W!) */
    /* South Sanctum corridor -> CT */
    ts_carve_rect_dim(tiles, dim, 51, 77, 61, 90);
    ts_wall_rect_dim(tiles, dim, 51, 83, 61, 83);
    ts_place_h_door_dim(tiles, dim, 55, 83);

    /* SOUTH CT TEMPLE STEPS (direct fast CT -> B S & CT -> A S!) */
    ts_carve_rect_dim(tiles, dim, 28, 88, 55, 102);     /* Straight CT-to-B South road */
    ts_carve_rect_dim(tiles, dim, 78, 85, 92, 96);      /* CT-to-A Steps -> A (S!) */
    /* Outer East Temple Flank -> A (E!) */
    ts_carve_rect_dim(tiles, dim, 99, 64, 106, 94);
    ts_carve_rect_dim(tiles, dim, 93, 90, 104, 96);
    ts_wall_rect_dim(tiles, dim, 99, 77, 106, 77);
    ts_place_h_door_dim(tiles, dim, 101, 77);

    /* Ruined stone pillars & altar cover */
    int jr = jit ? rng_range(mrng, -1, 1) : 0;
    ts_place_crate_dim(tiles, dim, 23, 70 + jr, 26, 73 + jr);
    ts_low_hline_dim(tiles, dim, 29, 37, 81);           /* B altar rail */
    ts_place_crate_dim(tiles, dim, 88, 66 - jr, 91, 69 - jr);
    ts_low_hline_dim(tiles, dim, 78, 86, 77);           /* A altar rail */
    ts_place_crate_dim(tiles, dim, 53, 21, 57, 25);     /* N-Court pillar */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 22, 6, 54, 14, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 58, 97, 90, 105, TS_TILE_EMPTY);

    sp->blue_x0 = 22; sp->blue_y0 = 6; sp->blue_x1 = 54; sp->blue_y1 = 14; sp->blue_aim = TS_PI * 0.5f;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 58; sp->red_y0 = 97; sp->red_x1 = 90; sp->red_y1 = 105; sp->red_aim = -TS_PI * 0.5f;
    } else {
        sp->red_x0 = 56; sp->red_y0 = 97; sp->red_x1 = 88; sp->red_y1 = 105; sp->red_aim = -TS_PI * 0.5f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* ============================================================================
 * MAP 19 — AGENCY (96x96, Asymmetric Penthouse Complex, E -> W)
 *   T-Spawn (E-south) <-> CT-Spawn (W-north)
 *   Site A (NW Helipad): closer to CT NW, 4 entrances
 *   Site B (SE-mid Archive): pushed FAR east-south from CT NW!
 * ============================================================================ */

TS_HD TS_NOINLINE static void generate_map_19_agency(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 96;
    uint64_t mrng[2];
    ts_init_map_rng(mrng, env->spec.map_seed, 19u);
    int jit = ts_allow_jitter(&env->spec) ? 1 : 0;

    uint8_t *tiles = env->tiles;
    ts_fill_solid_dim(tiles, dim);

    /* Asymmetric penthouse: BOTH sites strictly closer to CT W than T E! */
    env->site_a_x = 41.5f; env->site_a_y = 21.5f; env->site_a_r = 5.5f;
    env->site_b_x = 37.5f; env->site_b_y = 72.5f; env->site_b_r = 5.5f;

    /* T-Spawn (E-south) & CT-Spawn (W-center) */
    ts_carve_rect_dim(tiles, dim, 80, 38, 90, 72);
    ts_carve_rect_dim(tiles, dim, 5, 28, 15, 62);

    /* Site A (NW-mid Helipad) & Site B (SW-mid Archive Gallery) */
    ts_carve_rect_dim(tiles, dim, 29, 9, 53, 33);
    ts_carve_rect_dim(tiles, dim, 25, 60, 50, 84);

    /* CENTRAL SKYLIGHT ATRIUM (marble pillar court + glass balustrades!) */
    ts_carve_rect_dim(tiles, dim, 34, 38, 68, 56);
    ts_wall_rect_dim(tiles, dim, 47, 44, 53, 50);       /* Skylight core pillar */
    /* Atrium -> Site A (N) */
    ts_carve_rect_dim(tiles, dim, 36, 33, 44, 37);
    /* Atrium -> Site B (S) */
    ts_carve_rect_dim(tiles, dim, 39, 57, 47, 60);
    /* T-Spawn -> Atrium (E) */
    ts_carve_rect_dim(tiles, dim, 67, 44, 79, 52);

    /* NORTH WING: T-Spawn -> Security Lobby -> Site A (E!) */
    ts_carve_rect_dim(tiles, dim, 66, 12, 86, 37);      /* Security Lobby */
    ts_carve_rect_dim(tiles, dim, 54, 14, 65, 23);      /* North Gallery -> A (E!) */
    ts_wall_rect_dim(tiles, dim, 59, 14, 59, 23);
    ts_place_v_door_dim(tiles, dim, 59, 17);
    ts_carve_rect_dim(tiles, dim, 59, 21, 59, 23);      /* Open bypass */

    /* CT-to-A West Helipad Hall (W -> A) */
    ts_carve_rect_dim(tiles, dim, 7, 11, 28, 27);

    /* SOUTH WING: T-Spawn -> Executive Suite -> Site B (E!) */
    ts_carve_rect_dim(tiles, dim, 64, 73, 88, 86);      /* Executive Suite */
    ts_carve_rect_dim(tiles, dim, 51, 68, 63, 80);      /* East mouth -> B (E!) */
    ts_wall_rect_dim(tiles, dim, 57, 68, 57, 80);
    ts_place_v_door_dim(tiles, dim, 57, 72);

    /* WEST ARCHIVE VAULTS (CT -> Site B W & S!) */
    ts_carve_rect_dim(tiles, dim, 6, 63, 18, 84);       /* West Archive stair */
    ts_carve_rect_dim(tiles, dim, 16, 68, 24, 78);      /* Archive mouth -> B (W!) */
    ts_wall_rect_dim(tiles, dim, 20, 68, 20, 78);
    ts_place_v_door_dim(tiles, dim, 20, 72);
    /* Back South Gallery linking Archive -> Site B S! */
    ts_carve_rect_dim(tiles, dim, 16, 85, 48, 91);
    ts_carve_rect_dim(tiles, dim, 35, 84, 42, 86);

    /* Glass balustrades & executive desks */
    int jy = jit ? rng_range(mrng, -1, 1) : 0;
    ts_low_hline_dim(tiles, dim, 36, 46, 27);           /* A-Helipad rail */
    ts_place_crate_dim(tiles, dim, 39, 14 + jy, 42, 17 + jy);
    ts_low_hline_dim(tiles, dim, 33, 43, 66);           /* B-Gallery rail */
    ts_place_crate_dim(tiles, dim, 35, 76 - jy, 38, 79 - jy);
    ts_place_crate_dim(tiles, dim, 72, 22, 75, 25);     /* Security desk */
    ts_place_crate_dim(tiles, dim, 74, 77, 77, 80);     /* Executive desk */

    /* Clear spawns */
    ts_fill_rect_dim(tiles, dim, 81, 40, 89, 70, TS_TILE_EMPTY);
    ts_fill_rect_dim(tiles, dim, 6, 30, 14, 60, TS_TILE_EMPTY);

    sp->blue_x0 = 81; sp->blue_y0 = 40; sp->blue_x1 = 89; sp->blue_y1 = 70; sp->blue_aim = TS_PI;
    if ((env->spec.rule_flags & TS_RULE_BALANCED_SPAWNS) != 0u) {
        sp->red_x0 = 6; sp->red_y0 = 30; sp->red_x1 = 14; sp->red_y1 = 60; sp->red_aim = 0.0f;
    } else {
        sp->red_x0 = 6; sp->red_y0 = 28; sp->red_x1 = 14; sp->red_y1 = 54; sp->red_aim = 0.0f;
    }
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

#endif /* TACTISWARM_MAPS_LARGE_H */
