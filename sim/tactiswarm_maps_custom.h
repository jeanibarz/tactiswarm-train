/* Imported from maps-editor (horizon_64.zip) and compacted by hand to a
 * TS_STATIC_CONST rect table + single loop to keep CUDA ptxas memory/time small.
 * Tile layout matches horizon_64.json (82 rectangles, 64x64).
 *
 * Custom map generators and built-in overrides, included by sim/tactiswarm_maps.h
 * after tactiswarm_maps_large.h. Each one draws rectangles then calls
 * ts_finalize_map_dim(), exactly like the hand-written generators. */
#ifndef TACTISWARM_MAPS_CUSTOM_H
#define TACTISWARM_MAPS_CUSTOM_H

#ifndef TS_STATIC_CONST
#ifdef __CUDACC__
#define TS_STATIC_CONST __device__ __constant__ static const
#else
#define TS_STATIC_CONST static const
#endif
#endif

TS_STATIC_CONST uint8_t TS_CUSTOM_MAP_20_RECTS[][5] = {
    { 0,  0, 63,  0, TS_TILE_WALL},
    { 0,  1, 22,  7, TS_TILE_WALL},
    {39,  1, 63,  7, TS_TILE_WALL},
    { 0,  8, 13, 13, TS_TILE_WALL},
    {47,  8, 63, 11, TS_TILE_WALL},
    {39, 11, 39, 12, TS_TILE_WALL},
    {51, 12, 63, 12, TS_TILE_WALL},
    {20, 13, 39, 14, TS_TILE_WALL},
    {51, 13, 54, 14, TS_TILE_WALL},
    {59, 13, 59, 13, TS_TILE_THIN_COVER},
    {63, 13, 63, 19, TS_TILE_WALL},
    { 0, 14, 15, 14, TS_TILE_WALL},
    {43, 14, 43, 18, TS_TILE_WALL},
    { 0, 15,  5, 26, TS_TILE_WALL},
    {20, 15, 20, 22, TS_TILE_WALL},
    {47, 15, 48, 16, TS_TILE_WALL},
    {26, 19, 27, 31, TS_TILE_WALL},
    {33, 19, 43, 19, TS_TILE_WALL},
    {56, 19, 56, 19, TS_TILE_THIN_COVER},
    {28, 20, 28, 20, TS_TILE_THIN_COVER},
    {33, 20, 57, 20, TS_TILE_WALL},
    {61, 20, 63, 20, TS_TILE_WALL},
    {13, 21, 13, 21, TS_TILE_THIN_COVER},
    {33, 21, 43, 25, TS_TILE_WALL},
    {53, 21, 53, 21, TS_TILE_WALL},
    {63, 21, 63, 25, TS_TILE_WALL},
    {13, 22, 13, 25, TS_TILE_WALL},
    {47, 24, 47, 26, TS_TILE_WALL},
    {51, 25, 51, 35, TS_TILE_WALL},
    {13, 26, 22, 26, TS_TILE_WALL},
    {39, 26, 39, 27, TS_TILE_WALL},
    {43, 26, 43, 31, TS_TILE_WALL},
    {52, 26, 53, 26, TS_TILE_LOW_COVER},
    {56, 26, 56, 26, TS_TILE_WALL},
    {58, 26, 58, 26, TS_TILE_WALL},
    {62, 26, 63, 38, TS_TILE_WALL},
    { 0, 27,  0, 38, TS_TILE_WALL},
    { 5, 27,  5, 27, TS_TILE_WALL},
    {19, 27, 22, 28, TS_TILE_WALL},
    {56, 27, 58, 35, TS_TILE_WALL},
    {19, 29, 20, 35, TS_TILE_WALL},
    { 5, 31, 14, 31, TS_TILE_WALL},
    {15, 31, 15, 31, TS_TILE_THIN_COVER},
    {34, 31, 37, 31, TS_TILE_WALL},
    { 5, 32,  5, 45, TS_TILE_WALL},
    {43, 32, 43, 33, TS_TILE_DOOR},
    { 9, 34,  9, 34, TS_TILE_WALL},
    {43, 34, 43, 39, TS_TILE_WALL},
    { 8, 35,  8, 35, TS_TILE_WALL},
    {19, 36, 27, 44, TS_TILE_WALL},
    {48, 36, 51, 36, TS_TILE_WALL},
    {52, 36, 53, 36, TS_TILE_LOW_COVER},
    {48, 37, 48, 43, TS_TILE_WALL},
    { 0, 39,  1, 41, TS_TILE_WALL},
    {63, 39, 63, 43, TS_TILE_WALL},
    {39, 40, 43, 43, TS_TILE_WALL},
    {49, 40, 49, 40, TS_TILE_THIN_COVER},
    { 0, 42,  0, 48, TS_TILE_WALL},
    {12, 42, 14, 44, TS_TILE_WALL},
    {59, 43, 59, 43, TS_TILE_THIN_COVER},
    {34, 44, 43, 44, TS_TILE_WALL},
    {48, 44, 53, 44, TS_TILE_WALL},
    {57, 44, 63, 44, TS_TILE_WALL},
    {12, 45, 13, 49, TS_TILE_WALL},
    {19, 45, 19, 45, TS_TILE_WALL},
    {43, 45, 43, 48, TS_TILE_WALL},
    {50, 45, 50, 46, TS_TILE_THIN_COVER},
    {51, 45, 52, 45, TS_TILE_WALL},
    {58, 45, 63, 51, TS_TILE_WALL},
    {51, 46, 51, 46, TS_TILE_WALL},
    {52, 46, 52, 46, TS_TILE_THIN_COVER},
    {51, 47, 51, 47, TS_TILE_THIN_COVER},
    { 0, 49,  7, 51, TS_TILE_WALL},
    {23, 49, 39, 52, TS_TILE_WALL},
    {12, 50, 19, 51, TS_TILE_WALL},
    { 0, 52,  5, 55, TS_TILE_WALL},
    {12, 52, 12, 52, TS_TILE_THIN_COVER},
    {43, 52, 63, 53, TS_TILE_WALL},
    {45, 54, 63, 62, TS_TILE_WALL},
    {19, 55, 19, 55, TS_TILE_WALL},
    { 0, 56, 19, 62, TS_TILE_WALL},
    { 0, 63, 63, 63, TS_TILE_WALL},
};

/* ----------------------------------------------------------------------------
 * Map 20: Horizon-64 (custom map, 64x64, slug 'horizon_64')
 * ---------------------------------------------------------------------------- */
TS_HD TS_NOINLINE static void ts_custom_map_20_horizon_64(TSEnv *env, TSMapSpawns *sp) {
    const int dim = 64;
    uint8_t *tiles = env->tiles;
    memset(tiles, TS_TILE_EMPTY, TS_MAP_CELLS);

    env->site_a_x = 10.5f; env->site_a_y = 36.5f; env->site_a_r = 4.5f;
    env->site_b_x = 58.5f; env->site_b_y = 26.5f; env->site_b_r = 4.5f;

    /* 82 rectangles drawn in maps-editor (table-driven to avoid CUDA loop blowup) */
    const int n_rects = (int)(sizeof(TS_CUSTOM_MAP_20_RECTS) / sizeof(TS_CUSTOM_MAP_20_RECTS[0]));
    for (int i = 0; i < n_rects; ++i) {
        const uint8_t *r = TS_CUSTOM_MAP_20_RECTS[i];
        ts_fill_rect_dim(tiles, dim, r[0], r[1], r[2], r[3], r[4]);
    }

    /* Spawn pads: engine blue = team 0 = Attack (T), engine red = team 1 = Defend (CT) */
    sp->blue_x0 = 23; sp->blue_y0 = 1; sp->blue_x1 = 38; sp->blue_y1 = 7; sp->blue_aim = 1.57079637f;
    sp->red_x0  = 23; sp->red_y0  = 56; sp->red_x1  = 38; sp->red_y1  = 62; sp->red_aim  = -1.57079637f;
    sp->use_legacy_map0 = 0u;
    ts_finalize_map_dim(env, sp, dim);
}

/* Returns 1 when map `mid` is generated here (custom map or overridden built-in). */
TS_HD static int ts_generate_custom_map(TSEnv *env, TSMapSpawns *sp, uint8_t mid) {
    switch (mid) {
        case 20u: ts_custom_map_20_horizon_64(env, sp); return 1;
        default:
            (void)env;
            (void)sp;
            return 0;
    }
}

#endif /* TACTISWARM_MAPS_CUSTOM_H */
