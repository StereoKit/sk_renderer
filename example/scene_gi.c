// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "scene.h"
#include "tools/scene_util.h"
#include "app.h"

#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <math.h>

#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#include <cimgui.h>

// GI scene - GLTF model with environment skybox and shadow mapping
// Desktop:  WASD+QE fly camera
// Android:  Arc rotation camera (touch drag to orbit, pinch to zoom)

///////////////////////////////////////////
// Shadow configuration
///////////////////////////////////////////

static const float   SHADOW_MAP_SIZE       = 20.0f;
static const int32_t SHADOW_MAP_RESOLUTION = 2048;
static const float   SHADOW_MAP_NEAR       = 0.01f;
static const float   SHADOW_MAP_FAR        = 50.0f;

///////////////////////////////////////////
// GI probe configuration
///////////////////////////////////////////

#define GI_GRID_SIZE       32
#define GI_VOXELS          64  // per axis of a cube; gi_voxel.hlsli matches
#define GI_BRICKS          (GI_VOXELS / 4)
#define GI_OCC_WORDS       (2 * GI_BRICKS * GI_BRICKS * GI_BRICKS + (GI_BRICKS * GI_BRICKS * GI_BRICKS) / 32)
#define GI_MAX_RAYS        32
#define GI_HISTORY         16  // frames the probe mean covers, see gi_trace.hlsl
#define GI_CAM_NEAR        0.000f

///////////////////////////////////////////
// Shadow buffer (matches ShadowBuffer in pbr_shadow.hlsl / shadow_receiver.hlsl)
///////////////////////////////////////////

typedef struct {
	float4x4 shadow_transform;
	float3   light_direction;
	float    shadow_bias;
	float3   light_color;
	float    shadow_pixel_size;
} shadow_buffer_data_t;

///////////////////////////////////////////
// GI buffer (matches GIBuffer in pbr_gi.hlsl)
///////////////////////////////////////////

typedef struct {
	float3 gi_volume_min;
	float  gi_intensity;
	float3 gi_volume_inv; // 1.0 / (volume_max - volume_min)
	float  gi_bounce;     // multi-bounce scale, 0 on frame 0 before probes exist
} gi_buffer_data_t;

typedef enum {
	gi_mode_per_pixel,
	gi_mode_per_vertex,
	gi_mode_cubemap,
} gi_mode_;

///////////////////////////////////////////
// Scene state
///////////////////////////////////////////

typedef struct {
	scene_t        base;

	// GLTF model
	su_gltf_t*     model;
	char*          model_path;
	skr_shader_t   shader;            // pbr_gi shader (per-pixel GI)
	skr_shader_t   shader_vertex_gi;  // pbr_gi_vertex shader (per-vertex GI)
	skr_shader_t   shader_cubemap;    // pbr_cubemap shader (cubemap irradiance, no GI)
	gi_mode_       gi_mode;
	float          model_scale;

	// Placeholder while loading
	skr_mesh_t     placeholder_mesh;
	skr_material_t placeholder_material;
	skr_tex_t      white_texture;
	skr_tex_t      black_texture;

	// Skybox / environment cubemap
	skr_tex_t      cubemap_texture;
	skr_tex_t      equirect_texture;
	skr_material_t equirect_convert_material;
	skr_shader_t   equirect_to_cubemap_shader;
	skr_shader_t   mipgen_shader;
	skr_shader_t   skybox_shader;
	skr_material_t skybox_material;
	skr_mesh_t     skybox_mesh;
	bool           cubemap_ready;
	char*          skybox_path;

	// Shadow mapping
	skr_tex_t          shadow_map;
	skr_shader_t       shadow_caster_shader;
	skr_material_t     shadow_caster_material;
	skr_render_list_t  shadow_list;
	skr_buffer_t       shadow_buffer;
	float              light_angle;     // degrees, 0-360
	float              light_elevation; // 0 = horizontal, 1 = straight down
	float3             light_dir;       // computed from angle/elevation
	float3             light_color;

	// Floor
	skr_mesh_t     floor_mesh;
	skr_material_t floor_material;
	skr_material_t floor_material_vtx;      // per-vertex GI variant
	skr_material_t floor_material_cubemap;  // cubemap irradiance variant
	skr_tex_t      floor_texture;

	// GI probes: 32^3 L1 SH, rebuilt every frame from the voxels
	skr_tex_t          gi_l0;                // L0 color, see gi_probe.hlsli
	skr_tex_t          gi_dir;               // the direction all channels share, 8-bit
	skr_buffer_t       gi_hist;              // GI_HISTORY slots per probe, see gi_trace.hlsl
	skr_buffer_t       gi_sum;               // the slots' fixed-point running sum
	skr_shader_t       gi_trace_shader;
	skr_compute_t      gi_trace;
	skr_buffer_t       gi_const_buffer;      // GI constant buffer (b12)
	float              gi_intensity;
	uint32_t           gi_total_frames;
	double             gi_scope_ms[2];       // Summed GPU time of the GI scopes, voxelize and probes
	uint32_t           gi_scope_frames;
	int32_t            gi_ray_count;         // Rays per probe per frame
	float              gi_env_blur;          // Normalized cubemap blur [0, 1] -> [0, mip_levels - 1]
	float              gi_env_strength;      // Multiplier for environment contribution
	float3             gi_volume_min;
	float3             gi_volume_max;
	bool               gi_volume_computed;   // Volume bounds computed from model?
	float              gi_prev_model_scale;  // Track for recompute

	// Voxels: 64^3, written by one raster pass, see gi_voxel.hlsli
	skr_buffer_t       gi_vox;               // a word per voxel: radiance and face bits
	skr_buffer_t       gi_occ;               // level-0 voxel bits + linear level-1 brick bits
	skr_buffer_t       gi_rays;              // precomputed per-frame rays + cubemap taps
	skr_tex_t          gi_vox_target;        // 64^2 x3 throwaway the voxelizer rasterizes into
	skr_shader_t       gi_voxelize_shader;
	skr_material_t     gi_voxelize_material; // the floor's; the model's come from its shader set 1
	skr_render_list_t  gi_voxelize_list;
	skr_shader_t       gi_clear_shader;
	skr_compute_t      gi_clear;
	skr_shader_t       gi_occupancy_shader;
	skr_compute_t      gi_occupancy;

	// GI debug visualization
	skr_shader_t       gi_debug_shader;
	skr_material_t     gi_debug_material;
	skr_mesh_t         gi_debug_mesh;
	bool               gi_show_probes;
	bool               gi_show_voxels;
	int32_t            gi_debug_mode;    // 0=irradiance, 1=L0 color, 2=direction
	skr_shader_t       gi_debug_voxel_shader;
	skr_material_t     gi_debug_voxel_material;
	skr_mesh_t         gi_debug_voxel_mesh;     // the volume's box, eye rays march from it
	bool               show_floor;

	// Camera state
	float  time;
	float  delta_time;
#ifdef __ANDROID__
	// Arc rotation camera (touch)
	float  cam_yaw;
	float  cam_pitch;
	float  cam_distance;
	float  cam_yaw_vel;
	float  cam_pitch_vel;
	float  cam_distance_vel;
	float3 cam_target;
	float3 cam_target_vel;
#else
	// Fly camera (WASD+QE)
	float3 cam_pos;
	float  cam_yaw;
	float  cam_pitch;
#endif
} scene_gi_t;

///////////////////////////////////////////
// Shadow map helpers
///////////////////////////////////////////

static float3 _quantize_light_pos(float3 pos, float4x4 view_matrix, float texel_size) {
	float4 view_pos = float4x4_transform_float4(view_matrix, (float4){pos.x, pos.y, pos.z, 1.0f});
	view_pos.x = roundf(view_pos.x / texel_size) * texel_size;
	view_pos.y = roundf(view_pos.y / texel_size) * texel_size;
	float4x4 view_inv  = float4x4_invert(view_matrix);
	float4   world_pos = float4x4_transform_float4(view_inv, view_pos);
	return (float3){world_pos.x, world_pos.y, world_pos.z};
}

///////////////////////////////////////////
// Skybox loading (mirrors scene_gltf pattern)
///////////////////////////////////////////

static void _destroy_skybox(scene_gi_t* scene) {
	if (!scene->cubemap_ready) return;

	skr_mesh_destroy    (&scene->skybox_mesh);
	skr_material_destroy(&scene->skybox_material);
	skr_shader_destroy  (&scene->skybox_shader);
	skr_shader_destroy  (&scene->mipgen_shader);
	skr_shader_destroy  (&scene->equirect_to_cubemap_shader);
	skr_tex_destroy     (&scene->cubemap_texture);

	free(scene->skybox_path);
	scene->skybox_path   = NULL;
	scene->cubemap_ready = false;
}

static void _load_skybox(scene_gi_t* scene, const char* path) {
	_destroy_skybox(scene);

	int32_t      equirect_width  = 0;
	int32_t      equirect_height = 0;
	skr_tex_fmt_ equirect_format = skr_tex_fmt_rgba32_srgb;
	void*        equirect_data   = su_image_load(path, &equirect_width, &equirect_height, &equirect_format, 4);

	if (!equirect_data || equirect_width <= 0 || equirect_height <= 0) {
		su_log(su_log_warning, "Failed to load skybox: %s", path);
		return;
	}

	skr_tex_create(
		equirect_format,
		skr_tex_flags_readable,
		su_sampler_linear_wrap,
		(skr_vec3i_t){equirect_width, equirect_height, 1},
		1, 0,
		&(skr_tex_data_t){.data = equirect_data, .mip_count = 1, .layer_count = 1},
		&scene->equirect_texture
	);
	skr_tex_set_name(&scene->equirect_texture, "gi_equirect_source");
	su_image_free(equirect_data);

	const int32_t cube_size = equirect_height / 2;
	skr_tex_create(
		equirect_format,
		skr_tex_flags_readable | skr_tex_flags_writeable | skr_tex_flags_cubemap | skr_tex_flags_gen_mips,
		su_sampler_linear_clamp,
		(skr_vec3i_t){cube_size, cube_size, 6},
		1, 0, NULL, &scene->cubemap_texture
	);
	skr_tex_set_name(&scene->cubemap_texture, "gi_environment_cubemap");

	scene->equirect_to_cubemap_shader = su_shader_load("shaders/equirect_to_cubemap.hlsl.sks", "equirect_to_cubemap");
	skr_material_create((skr_material_info_t){
		.shader     = &scene->equirect_to_cubemap_shader,
		.write_mask = skr_write_rgba,
		.cull       = skr_cull_none,
	}, &scene->equirect_convert_material);
	skr_material_set_tex(&scene->equirect_convert_material, "equirect_tex", &scene->equirect_texture);

	skr_renderer_blit(&scene->equirect_convert_material, &scene->cubemap_texture, (skr_recti_t){0, 0, cube_size, cube_size});

	skr_material_destroy(&scene->equirect_convert_material);
	skr_tex_destroy(&scene->equirect_texture);

	scene->mipgen_shader = su_shader_load("shaders/cubemap_mipgen.hlsl.sks", "cubemap_mipgen");
	skr_tex_generate_mips(&scene->cubemap_texture, &scene->mipgen_shader);

	scene->skybox_shader = su_shader_load("shaders/cubemap_skybox.hlsl.sks", "gi_skybox_shader");
	skr_material_create((skr_material_info_t){
		.shader       = &scene->skybox_shader,
		.write_mask   = skr_write_rgba,
		.depth_test   = skr_compare_less_or_eq,
		.cull         = skr_cull_none,
		.queue_offset = 100,
	}, &scene->skybox_material);
	skr_material_set_tex(&scene->skybox_material, "cubemap", &scene->cubemap_texture);

	scene->skybox_mesh = su_mesh_create_fullscreen_quad();
	skr_mesh_set_name(&scene->skybox_mesh, "gi_skybox_quad");

	scene->cubemap_ready = true;
	scene->skybox_path   = strdup(path);

	su_log(su_log_info, "GI: Loaded skybox: %s (%dx%d)", path, cube_size, cube_size);
}

///////////////////////////////////////////
// Model loading
///////////////////////////////////////////

static void _load_model(scene_gi_t* scene, const char* path) {
	if (scene->model) {
		su_gltf_destroy(scene->model);
	}
	free(scene->model_path);

	skr_material_info_t infos[] = {
		{ .shader = &scene->shader,             .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
		{ .shader = &scene->gi_voxelize_shader, .cull = skr_cull_none, .write_mask = skr_write_none,    .depth_test = skr_compare_none },
		{ .shader = &scene->shader_vertex_gi,   .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
		{ .shader = &scene->shader_cubemap,     .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
	};
	scene->model      = su_gltf_load_ex(path, infos, 4);
	scene->model_path = strdup(path);
	scene->gi_volume_computed = false;

	su_log(su_log_info, "GI: Loading model: %s", path);
}

///////////////////////////////////////////
// Create / Destroy
///////////////////////////////////////////

static scene_t* _scene_gi_create(void) {
	scene_gi_t* scene = calloc(1, sizeof(scene_gi_t));
	if (!scene) return NULL;

	scene->base.size   = sizeof(scene_gi_t);
	scene->model_scale = 1.0f;
	scene->time        = 0.0f;
	scene->light_angle     = 240.0f;
	scene->light_elevation = 0.2f;
	scene->light_color     = (float3){.83f, .49f, .38f};

	// Camera defaults
#ifdef __ANDROID__
	scene->cam_yaw      = 0.4f;
	scene->cam_pitch    = 0.3f;
	scene->cam_distance = 8.0f;
	scene->cam_target   = (float3){0.0f, 1.0f, 0.0f};
#else
	scene->cam_pos   = (float3){0.0f, 3.0f, 6.0f};
	scene->cam_yaw   = 0.0f;
	scene->cam_pitch = -0.2f;
#endif

	// Fallback textures
	scene->white_texture = su_tex_create_solid_color(0xFFFFFFFF);
	scene->black_texture = su_tex_create_solid_color(0xFF000000);
	skr_tex_set_name(&scene->white_texture, "gi_white_fallback");
	skr_tex_set_name(&scene->black_texture, "gi_black_fallback");

	// Placeholder mesh
	skr_vec4_t gray = {0.5f, 0.5f, 0.5f, 1.0f};
	scene->placeholder_mesh = su_mesh_create_sphere(16, 12, 1.0f, gray);
	skr_mesh_set_name(&scene->placeholder_mesh, "gi_placeholder_sphere");

	// PBR shaders (per-pixel GI, per-vertex GI, cubemap-only)
	scene->shader            = su_shader_load("shaders/pbr_gi.hlsl.sks",        "pbr_gi");
	scene->shader_vertex_gi  = su_shader_load("shaders/pbr_gi_vertex.hlsl.sks", "pbr_gi_vertex");
	scene->shader_cubemap    = su_shader_load("shaders/pbr_cubemap.hlsl.sks",   "pbr_cubemap");

	// Placeholder material
	skr_material_create((skr_material_info_t){
		.shader     = &scene->shader,
		.cull       = skr_cull_back,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->placeholder_material);
	skr_material_set_tex  (&scene->placeholder_material, "albedo_tex",   &scene->white_texture);
	skr_material_set_tex  (&scene->placeholder_material, "emission_tex", &scene->black_texture);
	skr_vec4_t mat_color = {0.5f, 0.5f, 0.5f, 1.0f};
	skr_material_set_param(&scene->placeholder_material, "color",            sksc_shader_var_float, 4, &mat_color);
	skr_vec4_t emission = {0.0f, 0.0f, 0.0f, 1.0f};
	skr_material_set_param(&scene->placeholder_material, "emission_factor",  sksc_shader_var_float, 4, &emission);
	skr_vec4_t tex_trans = {0.0f, 0.0f, 1.0f, 1.0f};
	skr_material_set_param(&scene->placeholder_material, "tex_trans",        sksc_shader_var_float, 4, &tex_trans);

	// Shadow map
	skr_tex_create(
		skr_tex_fmt_depth16,
		skr_tex_flags_writeable | skr_tex_flags_readable,
		(skr_tex_sampler_t){
			.sample         = skr_tex_sample_linear,
			.address        = skr_tex_address_clamp,
			.sample_compare = skr_compare_less_or_eq,
			.anisotropy     = 1,
		},
		(skr_vec3i_t){SHADOW_MAP_RESOLUTION, SHADOW_MAP_RESOLUTION, 1},
		1, 0, NULL, &scene->shadow_map
	);
	skr_tex_set_name(&scene->shadow_map, "gi_shadow_map");

	// Shadow caster shader + material
	scene->shadow_caster_shader = su_shader_load("shaders/shadow_caster.hlsl.sks", "gi_shadow_caster");
	skr_material_create((skr_material_info_t){
		.shader      = &scene->shadow_caster_shader,
		.write_mask  = skr_write_depth,
		.depth_test  = skr_compare_less,
		.depth_clamp = true,
		.cull        = skr_cull_none,
	}, &scene->shadow_caster_material);

	skr_render_list_create(&scene->shadow_list);

	// Shadow constant buffer
	shadow_buffer_data_t shadow_data = {0};
	skr_buffer_create(&shadow_data, sizeof(shadow_buffer_data_t), 1, skr_buffer_type_constant, skr_use_dynamic, &scene->shadow_buffer);
	skr_buffer_set_name(&scene->shadow_buffer, "gi_shadow_constants");

	// Floor
	skr_vec4_t white = {1.0f, 1.0f, 1.0f, 1.0f};
	scene->floor_mesh = su_mesh_create_quad(20.0f, 20.0f, (skr_vec3_t){0, 1, 0}, false, white);
	skr_mesh_set_name(&scene->floor_mesh, "gi_floor");

	skr_material_create((skr_material_info_t){
		.shader     = &scene->shader,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->floor_material);
	scene->floor_texture = su_tex_create_checkerboard(512, 32, 0xFFFFFFFF, 0xFF888888, true);
	skr_tex_set_name(&scene->floor_texture, "gi_floor_checker");
	skr_material_set_tex  (&scene->floor_material, "albedo_tex",   &scene->floor_texture);
	skr_material_set_tex  (&scene->floor_material, "emission_tex", &scene->black_texture);
	skr_vec4_t floor_color     = {1.0f, 1.0f, 1.0f, 1.0f};
	skr_vec4_t floor_emission  = {0.0f, 0.0f, 0.0f, 0.0f};
	skr_vec4_t floor_tex_trans = {0.0f, 0.0f, 1.0f, 1.0f};
	skr_material_set_param(&scene->floor_material, "color",            sksc_shader_var_float, 4, &floor_color);
	skr_material_set_param(&scene->floor_material, "emission_factor",  sksc_shader_var_float, 4, &floor_emission);
	skr_material_set_param(&scene->floor_material, "tex_trans",        sksc_shader_var_float, 4, &floor_tex_trans);

	// Floor material (per-vertex GI variant)
	skr_material_create((skr_material_info_t){
		.shader     = &scene->shader_vertex_gi,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->floor_material_vtx);
	skr_material_set_tex  (&scene->floor_material_vtx, "albedo_tex",      &scene->floor_texture);
	skr_material_set_tex  (&scene->floor_material_vtx, "emission_tex",    &scene->black_texture);
	skr_material_set_param(&scene->floor_material_vtx, "color",           sksc_shader_var_float, 4, &floor_color);
	skr_material_set_param(&scene->floor_material_vtx, "emission_factor", sksc_shader_var_float, 4, &floor_emission);
	skr_material_set_param(&scene->floor_material_vtx, "tex_trans",       sksc_shader_var_float, 4, &floor_tex_trans);

	// Floor material (cubemap irradiance variant)
	skr_material_create((skr_material_info_t){
		.shader     = &scene->shader_cubemap,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->floor_material_cubemap);
	skr_material_set_tex  (&scene->floor_material_cubemap, "albedo_tex",      &scene->floor_texture);
	skr_material_set_tex  (&scene->floor_material_cubemap, "emission_tex",    &scene->black_texture);
	skr_material_set_param(&scene->floor_material_cubemap, "color",           sksc_shader_var_float, 4, &floor_color);
	skr_material_set_param(&scene->floor_material_cubemap, "emission_factor", sksc_shader_var_float, 4, &floor_emission);
	skr_material_set_param(&scene->floor_material_cubemap, "tex_trans",       sksc_shader_var_float, 4, &floor_tex_trans);

	// GI probe system (volume bounds computed dynamically from model + floor)
	scene->gi_intensity  = 1.0f;
	scene->gi_volume_min = (float3){-10.0f, -10.0f, -10.0f};
	scene->gi_volume_max = (float3){ 10.0f,  10.0f,  10.0f};
	scene->gi_total_frames  = 0;
	scene->gi_ray_count     = 16;
	scene->gi_env_blur      = 0.38f;
	scene->gi_env_strength  = 1.0f;
	scene->gi_mode          = gi_mode_per_pixel;

	// The probes as lit shaders read them: 8 bytes each in two 32-bit textures,
	// an r11g11b10f L0 color and one shared 8-bit direction (gi_probe.hlsli)
	skr_tex_sampler_t gi_sampler = { .sample = skr_tex_sample_linear, .address = skr_tex_address_clamp };
	skr_vec3i_t       gi_dims    = { GI_GRID_SIZE, GI_GRID_SIZE, GI_GRID_SIZE };
	skr_tex_create(skr_tex_fmt_rg11b10uf, skr_tex_flags_3d | skr_tex_flags_readable | skr_tex_flags_compute, gi_sampler, gi_dims, 1, 1, NULL, &scene->gi_l0);
	skr_tex_create(skr_tex_fmt_rgba32,    skr_tex_flags_3d | skr_tex_flags_readable | skr_tex_flags_compute, gi_sampler, gi_dims, 1, 1, NULL, &scene->gi_dir);
	skr_tex_set_name(&scene->gi_l0,  "gi_l0");
	skr_tex_set_name(&scene->gi_dir, "gi_dir");

	// Voxels and their occupancy pyramid. Words start zeroed: empty.
	skr_buffer_create(NULL, GI_VOXELS * GI_VOXELS * GI_VOXELS, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->gi_vox);
	skr_buffer_create(NULL, GI_OCC_WORDS, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->gi_occ);
	skr_buffer_create(NULL, GI_MAX_RAYS,  64,               skr_buffer_type_storage, skr_use_compute_readwrite, &scene->gi_rays);
	skr_buffer_set_name(&scene->gi_vox,  "gi_vox");
	skr_buffer_set_name(&scene->gi_occ,  "gi_occ");
	skr_buffer_set_name(&scene->gi_rays, "gi_rays");
	skr_tex_create(skr_tex_fmt_r8, skr_tex_flags_writeable | skr_tex_flags_array, (skr_tex_sampler_t){0},
		(skr_vec3i_t){GI_VOXELS, GI_VOXELS, 3}, 1, 1, NULL, &scene->gi_vox_target);
	skr_tex_set_name(&scene->gi_vox_target, "gi_vox_target");

	// The voxelizer: no depth test and no culling, since every triangle
	// crossing a voxel counts, and no color, since it writes through atomics
	scene->gi_voxelize_shader = su_shader_load("shaders/gi_voxelize.hlsl.sks", "gi_voxelize");
	skr_material_create((skr_material_info_t){
		.shader     = &scene->gi_voxelize_shader,
		.cull       = skr_cull_none,
		.write_mask = skr_write_none,
		.depth_test = skr_compare_none,
	}, &scene->gi_voxelize_material);
	skr_material_set_tex  (&scene->gi_voxelize_material, "albedo_tex",      &scene->floor_texture);
	skr_material_set_tex  (&scene->gi_voxelize_material, "emission_tex",    &scene->black_texture);
	skr_material_set_param(&scene->gi_voxelize_material, "color",           sksc_shader_var_float, 4, &(skr_vec4_t){1, 1, 1, 1});
	skr_material_set_param(&scene->gi_voxelize_material, "emission_factor", sksc_shader_var_float, 4, &(skr_vec4_t){0, 0, 0, 0});
	skr_material_set_param(&scene->gi_voxelize_material, "tex_trans",       sksc_shader_var_float, 4, &(skr_vec4_t){0, 0, 1, 1});
	skr_render_list_create(&scene->gi_voxelize_list);

	scene->gi_clear_shader = su_shader_load("shaders/gi_voxel_clear.hlsl.sks", "gi_voxel_clear");
	skr_compute_create(&scene->gi_clear_shader, (skr_compute_info_t){0}, &scene->gi_clear);
	skr_compute_set_buffer(&scene->gi_clear, "gi_vox", &scene->gi_vox);
	skr_compute_set_buffer(&scene->gi_clear, "gi_occ", &scene->gi_occ);

	scene->gi_occupancy_shader = su_shader_load("shaders/gi_occupancy.hlsl.sks", "gi_occupancy");
	skr_compute_create(&scene->gi_occupancy_shader, (skr_compute_info_t){0}, &scene->gi_occupancy);
	skr_compute_set_buffer(&scene->gi_occupancy, "gi_occ",  &scene->gi_occ);
	skr_compute_set_buffer(&scene->gi_occupancy, "gi_rays", &scene->gi_rays);
	skr_compute_set_param (&scene->gi_occupancy, "history", sksc_shader_var_uint, 1, &(uint32_t){GI_HISTORY});

	// Probe update and its history: per probe, GI_HISTORY slots packed into 2
	// words (shared-exponent L0 + signed L1), and their 6 fixed-point sums
	int32_t probes = GI_GRID_SIZE * GI_GRID_SIZE * GI_GRID_SIZE;
	skr_buffer_create(NULL, probes * GI_HISTORY * 2, sizeof(uint32_t),    skr_buffer_type_storage, skr_use_compute_readwrite, &scene->gi_hist);
	skr_buffer_create(NULL, probes * 3,              2 * sizeof(int32_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->gi_sum);
	skr_buffer_set_name(&scene->gi_hist, "gi_hist");
	skr_buffer_set_name(&scene->gi_sum,  "gi_sum");
	scene->gi_trace_shader = su_shader_load("shaders/gi_trace.hlsl.sks", "gi_trace");
	skr_compute_create(&scene->gi_trace_shader, (skr_compute_info_t){0}, &scene->gi_trace);
	skr_compute_set_buffer(&scene->gi_trace, "gi_vox",  &scene->gi_vox);
	skr_compute_set_buffer(&scene->gi_trace, "gi_occ",  &scene->gi_occ);
	skr_compute_set_buffer(&scene->gi_trace, "gi_rays", &scene->gi_rays);
	skr_compute_set_buffer(&scene->gi_trace, "gi_hist", &scene->gi_hist);
	skr_compute_set_buffer(&scene->gi_trace, "gi_sum",  &scene->gi_sum);
	skr_compute_set_tex   (&scene->gi_trace, "gi_l0",   &scene->gi_l0);
	skr_compute_set_tex   (&scene->gi_trace, "gi_dir",  &scene->gi_dir);
	skr_compute_set_param (&scene->gi_trace, "history", sksc_shader_var_uint, 1, &(uint32_t){GI_HISTORY});

	// GI constant buffer
	gi_buffer_data_t gi_data = {0};
	skr_buffer_create(&gi_data, sizeof(gi_buffer_data_t), 1, skr_buffer_type_constant, skr_use_dynamic, &scene->gi_const_buffer);
	skr_buffer_set_name(&scene->gi_const_buffer, "gi_constants");

	// GI debug visualization
	scene->gi_show_probes  = false;
	scene->show_floor      = false;
	scene->gi_debug_shader = su_shader_load("shaders/gi_debug.hlsl.sks", "gi_debug");
	skr_material_create((skr_material_info_t){
		.shader     = &scene->gi_debug_shader,
		.cull       = skr_cull_back,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->gi_debug_material);
	scene->gi_debug_mesh = su_mesh_create_sphere(8, 6, 1.0f, (skr_vec4_t){1, 1, 1, 1});
	skr_mesh_set_name(&scene->gi_debug_mesh, "gi_debug_probe_sphere");

	// Voxel debug view: the volume's box, unculled so it draws from inside
	// too, marching an eye ray per pixel. It always passes and writes the
	// box's depth, which keeps the skybox off it.
	scene->gi_show_voxels = false;
	scene->gi_debug_voxel_shader = su_shader_load("shaders/gi_debug_voxel.hlsl.sks", "gi_debug_voxel");
	skr_material_create((skr_material_info_t){
		.shader     = &scene->gi_debug_voxel_shader,
		.cull       = skr_cull_none,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_always,
	}, &scene->gi_debug_voxel_material);
	scene->gi_debug_voxel_mesh = su_mesh_create_cube(1.0f, NULL);
	skr_mesh_set_name(&scene->gi_debug_voxel_mesh, "gi_debug_voxel_box");

	// /home/koujaku/Art/Modeling/BounceRoom.glb
	// Load default assets (shader 0=per-pixel, 1=voxelize, 2=per-vertex, 3=cubemap)
	skr_material_info_t model_infos[] = {
		{ .shader = &scene->shader,             .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
		{ .shader = &scene->gi_voxelize_shader, .cull = skr_cull_none, .write_mask = skr_write_none,    .depth_test = skr_compare_none },
		{ .shader = &scene->shader_vertex_gi,   .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
		{ .shader = &scene->shader_cubemap,     .cull = skr_cull_back, .write_mask = skr_write_default, .depth_test = skr_compare_less },
	};
	scene->model      = su_gltf_load_ex("LightingRoom.glb", model_infos, 4);
	scene->model_path = strdup("LightingRoom.glb");
	_load_skybox(scene, "cubemap.jpg");

	return (scene_t*)scene;
}

static void _scene_gi_destroy(scene_t* base) {
	scene_gi_t* scene = (scene_gi_t*)base;
	if (scene->gi_scope_frames > 0)
		su_log(su_log_info, "gi: voxelize %.3f ms, probes %.3f ms (GPU, mean of %u frames)",
			scene->gi_scope_ms[0] / scene->gi_scope_frames, scene->gi_scope_ms[1] / scene->gi_scope_frames, scene->gi_scope_frames);

	// Globals outlive the scene, so don't leave them pointing at its resources
	const char* global_texs[] = { "environment_map", "gi_l0", "gi_dir", "shadow_map" };
	for (int32_t i = 0; i < (int32_t)(sizeof(global_texs) / sizeof(global_texs[0])); i++)
		skr_renderer_set_global_tex(global_texs[i], NULL);
	skr_renderer_set_global_buffer("GIBuffer",     NULL);
	skr_renderer_set_global_buffer("ShadowBuffer", NULL);
	skr_renderer_set_global_buffer("gi_vox",       NULL);
	skr_renderer_set_global_buffer("gi_occ",       NULL);

	// Model
	su_gltf_destroy(scene->model);
	free(scene->model_path);

	// Placeholder
	skr_mesh_destroy    (&scene->placeholder_mesh);
	skr_material_destroy(&scene->placeholder_material);
	skr_tex_destroy     (&scene->white_texture);
	skr_tex_destroy     (&scene->black_texture);

	// Skybox
	_destroy_skybox(scene);

	// Shadow
	skr_render_list_destroy(&scene->shadow_list);
	skr_material_destroy   (&scene->shadow_caster_material);
	skr_shader_destroy     (&scene->shadow_caster_shader);
	skr_tex_destroy        (&scene->shadow_map);
	skr_buffer_destroy     (&scene->shadow_buffer);

	// Floor (materials before shaders — materials hold refs to shader meta)
	skr_mesh_destroy    (&scene->floor_mesh);
	skr_material_destroy(&scene->floor_material);
	skr_material_destroy(&scene->floor_material_vtx);
	skr_material_destroy(&scene->floor_material_cubemap);
	skr_tex_destroy     (&scene->floor_texture);

	// PBR shaders (after all materials referencing them are destroyed)
	skr_shader_destroy  (&scene->shader);
	skr_shader_destroy  (&scene->shader_vertex_gi);
	skr_shader_destroy  (&scene->shader_cubemap);

	// GI probes
	skr_tex_destroy        (&scene->gi_l0);
	skr_tex_destroy        (&scene->gi_dir);
	skr_buffer_destroy     (&scene->gi_hist);
	skr_buffer_destroy     (&scene->gi_sum);
	skr_compute_destroy    (&scene->gi_trace);
	skr_shader_destroy     (&scene->gi_trace_shader);
	skr_buffer_destroy     (&scene->gi_const_buffer);

	// GI voxels
	skr_buffer_destroy     (&scene->gi_vox);
	skr_buffer_destroy     (&scene->gi_occ);
	skr_buffer_destroy     (&scene->gi_rays);
	skr_tex_destroy        (&scene->gi_vox_target);
	skr_render_list_destroy(&scene->gi_voxelize_list);
	skr_material_destroy   (&scene->gi_voxelize_material);
	skr_shader_destroy     (&scene->gi_voxelize_shader);
	skr_compute_destroy    (&scene->gi_clear);
	skr_shader_destroy     (&scene->gi_clear_shader);
	skr_compute_destroy    (&scene->gi_occupancy);
	skr_shader_destroy     (&scene->gi_occupancy_shader);

	// GI debug
	skr_mesh_destroy    (&scene->gi_debug_mesh);
	skr_material_destroy(&scene->gi_debug_material);
	skr_shader_destroy  (&scene->gi_debug_shader);
	skr_mesh_destroy    (&scene->gi_debug_voxel_mesh);
	skr_material_destroy(&scene->gi_debug_voxel_material);
	skr_shader_destroy  (&scene->gi_debug_voxel_shader);

	free(scene);
}

///////////////////////////////////////////
// Update (camera controls)
///////////////////////////////////////////

static void _scene_gi_update(scene_t* base, float delta_time) {
	scene_gi_t* scene = (scene_gi_t*)base;
	scene->time       += delta_time;
	scene->delta_time  = delta_time;

	// Past a warm-up, so loading and first-use pipeline builds don't count
	skr_gpu_scope_t scopes[32];
	uint32_t        count = skr_renderer_get_gpu_scopes(scopes, 32);
	bool            found = false;
	for (uint32_t i = 0; i < count; i++) {
		int32_t idx = strcmp(scopes[i].name, "GI voxelize") == 0 ? 0 : strcmp(scopes[i].name, "GI probes") == 0 ? 1 : -1;
		if (idx < 0 || scene->gi_total_frames < 60) continue;
		scene->gi_scope_ms[idx] += scopes[i].gpu_ns / 1000000.0;
		found = true;
	}
	if (found) scene->gi_scope_frames++;
}

///////////////////////////////////////////
// GI capture helpers
///////////////////////////////////////////

// Compute GI volume bounds from the scaled model: a cube around its longest
// side, so voxels and probe cells are cubes too, plus a little padding.
static void _gi_update_volume_bounds(scene_gi_t* scene, su_bounds_t model_bounds, float scale) {
	// Model is scaled from its own origin, no translation
	float3 scene_min = {
		model_bounds.min.x * scale,
		model_bounds.min.y * scale,
		model_bounds.min.z * scale,
	};
	float3 scene_max = {
		model_bounds.max.x * scale,
		model_bounds.max.y * scale,
		model_bounds.max.z * scale,
	};

	// Pad by ~1.137 probe cells on each side to offset grid from unit-aligned geometry
	float3 tight_size = float3_sub(scene_max, scene_min);
	float  side       = fmaxf(tight_size.x, fmaxf(tight_size.y, tight_size.z));
	float  half       = 0.5f * side * (float)GI_GRID_SIZE / ((float)GI_GRID_SIZE - 2.0f * 1.137f);
	float3 center     = float3_mul_s(float3_add(scene_min, scene_max), 0.5f);
	scene->gi_volume_min = float3_sub(center, (float3){half, half, half});
	scene->gi_volume_max = float3_add(center, (float3){half, half, half});

	scene->gi_volume_computed  = true;
	scene->gi_prev_model_scale = scene->model_scale;
}

// Three orthographic views over the volume, one down each axis with a pixel
// per voxel, each from the volume's near face through all of it
static void _gi_voxel_cameras(float3 vol_min, float3 vol_max, su_system_buffer_t* out_sys) {
	float3 size   = float3_sub(vol_max, vol_min);
	float3 center = float3_mul_s(float3_add(vol_min, vol_max), 0.5f);
	memset(out_sys, 0, sizeof(*out_sys));
	out_sys->view_count = 3;

	const float3 forwards[3] = { {1, 0, 0}, {0, 1,  0}, {0, 0, 1} };
	const float3 ups     [3] = { {0, 1, 0}, {0, 0, -1}, {0, 1, 0} };
	const float  half_a  [3] = { size.z * 0.5f, size.x * 0.5f, size.x * 0.5f };
	const float  half_b  [3] = { size.y * 0.5f, size.z * 0.5f, size.y * 0.5f };
	const float  depth   [3] = { size.x, size.y, size.z };
	for (int32_t i = 0; i < 3; i++) {
		float3 cam_pos = center;
		if      (i == 0) cam_pos.x = vol_min.x;
		else if (i == 1) cam_pos.y = vol_min.y;
		else             cam_pos.z = vol_min.z;
		float4x4 view = float4x4_lookat(cam_pos, float3_add(cam_pos, forwards[i]), ups[i]);
		float4x4 proj = float4x4_orthographic(-half_a[i], half_a[i], -half_b[i], half_b[i], GI_CAM_NEAR, depth[i]);
		out_sys->view      [i] = view;
		out_sys->projection[i] = proj;
		out_sys->viewproj  [i] = float4x4_mul(proj, view);
		out_sys->cam_pos   [i] = (float4){cam_pos.x, cam_pos.y, cam_pos.z, 0};
		out_sys->cam_dir   [i] = (float4){forwards[i].x, forwards[i].y, forwards[i].z, 0};
	}
}

// One frame of GI: empty last frame's bricks, voxelize the scene in one raster
// pass, build the occupancy mips, then update every probe. The shadow map and
// the GIBuffer global have to be current, since the voxelizer lights with them.
static void _gi_update(scene_gi_t* scene, float4x4 floor_instance, float4x4 model_transform, su_gltf_state_ model_state) {
	float3   size      = float3_sub(scene->gi_volume_max, scene->gi_volume_min);
	float3   vox_per_m = { GI_VOXELS / size.x, GI_VOXELS / size.y, GI_VOXELS / size.z };
	uint32_t slot      = scene->gi_total_frames % GI_HISTORY;
	uint32_t rays      = (uint32_t)scene->gi_ray_count;

	skr_gpu_scope_begin("GI voxelize");
	skr_compute_execute(&scene->gi_clear, (GI_BRICKS * GI_BRICKS * GI_BRICKS) / 32, 1, 1);

	su_system_buffer_t vox_sys;
	_gi_voxel_cameras(scene->gi_volume_min, scene->gi_volume_max, &vox_sys);
	if (scene->show_floor)
		skr_render_list_add(&scene->gi_voxelize_list, &scene->floor_mesh, &scene->gi_voxelize_material, &floor_instance, sizeof(float4x4), 1);
	if (model_state == su_gltf_state_ready)
		su_gltf_add_to_render_list_shader(scene->model, &scene->gi_voxelize_list, &model_transform, 1);
	skr_pass_t pass = {
		.color      = &scene->gi_vox_target,
		.clear      = skr_clear_color_discard,
		.viewport   = {0, 0, (float)GI_VOXELS, (float)GI_VOXELS},
		.scissor    = {0, 0, GI_VOXELS, GI_VOXELS},
		.view_count = 3,
	};
	skr_pass_add_draw(&pass, &scene->gi_voxelize_list, &vox_sys, sizeof(su_system_buffer_t));
	skr_pass_submit  (&pass);
	skr_render_list_clear(&scene->gi_voxelize_list);

	uint32_t env_mip = (uint32_t)roundf(scene->gi_env_blur * (float)(scene->cubemap_texture.mip_levels > 0 ? scene->cubemap_texture.mip_levels - 1 : 0));
	skr_compute_set_param(&scene->gi_occupancy, "slot",         sksc_shader_var_uint,  1, &slot);
	skr_compute_set_param(&scene->gi_occupancy, "ray_count",    sksc_shader_var_uint,  1, &rays);
	skr_compute_set_param(&scene->gi_occupancy, "env_mip",      sksc_shader_var_uint,  1, &env_mip);
	skr_compute_set_param(&scene->gi_occupancy, "env_strength", sksc_shader_var_float, 1, &scene->gi_env_strength);
	skr_compute_set_param(&scene->gi_occupancy, "vox_per_m",    sksc_shader_var_float, 3, &vox_per_m);
	skr_compute_set_tex  (&scene->gi_occupancy, "env_cubemap",  &scene->cubemap_texture);
	skr_compute_execute  (&scene->gi_occupancy, 1, GI_BRICKS / 4, GI_BRICKS);
	skr_gpu_scope_end();

	skr_gpu_scope_begin("GI probes");
	skr_compute_set_param(&scene->gi_trace, "slot",      sksc_shader_var_uint, 1, &slot);
	skr_compute_set_param(&scene->gi_trace, "ray_count", sksc_shader_var_uint, 1, &rays);
	skr_compute_execute  (&scene->gi_trace, GI_GRID_SIZE / 4, GI_GRID_SIZE / 4, GI_GRID_SIZE / 4);
	scene->gi_total_frames++;
	skr_gpu_scope_end();
}

///////////////////////////////////////////
// Render
///////////////////////////////////////////

static void _scene_gi_render(scene_t* base, int32_t width, int32_t height, skr_render_list_t* ref_render_list, su_system_buffer_t* ref_system_buffer) {
	scene_gi_t* scene = (scene_gi_t*)base;

	// Compute light direction from angle/elevation
	float elevation = fmaxf(-0.999999f, fminf(0.999999f, scene->light_elevation));
	float angle_rad  = scene->light_angle * (3.14159265f / 180.0f);
	float horiz      = sqrtf(1.0f - elevation * elevation);
	scene->light_dir = (float3){ horiz * cosf(angle_rad), -elevation, horiz * sinf(angle_rad) };

	// Environment cubemap setup
	if (scene->cubemap_ready && ref_system_buffer) {
		ref_system_buffer->cubemap_info = (float4){
			(float)scene->cubemap_texture.size.x,
			(float)scene->cubemap_texture.size.y,
			(float)scene->cubemap_texture.mip_levels,
			0.0f
		};
		ref_system_buffer->time = scene->time;
		skr_renderer_set_global_tex("environment_map", &scene->cubemap_texture);
	}

	// Compute model transform (needed by both GI captures and main pass)
	su_gltf_state_ state           = su_gltf_get_state(scene->model);
	float4x4       model_transform = float4x4_identity();
	float4x4       floor_instance  = float4x4_identity();
	if (state == su_gltf_state_ready) {
		su_bounds_t bounds = su_gltf_get_bounds(scene->model);
		float scale = scene->model_scale;

		model_transform = float4x4_s((float3){scale, scale, scale});

		// Floor covers the model's XZ footprint at its base Y
		float floor_cx = (bounds.min.x + bounds.max.x) * 0.5f * scale;
		float floor_cz = (bounds.min.z + bounds.max.z) * 0.5f * scale;
		float floor_sx = (bounds.max.x - bounds.min.x) * scale / 20.0f;
		float floor_sz = (bounds.max.z - bounds.min.z) * scale / 20.0f;
		floor_instance = float4x4_trs(
			(float3){floor_cx, bounds.min.y * scale, floor_cz},
			(float4){0, 0, 0, 1},
			(float3){floor_sx, 1, floor_sz});

		// Recompute volume bounds when model first loads or scale changes
		if (!scene->gi_volume_computed ||
		    scene->model_scale != scene->gi_prev_model_scale) {
			_gi_update_volume_bounds(scene, bounds, scale);
		}
	}

	// --- Compute shadow data early (needed by GI capture draws and shadow pass) ---
	float  texel_size       = SHADOW_MAP_SIZE / SHADOW_MAP_RESOLUTION;
	float3 light_pos_init   = float3_add((float3){0, 0, 0}, float3_mul_s(scene->light_dir, -20.0f));
	float4x4 shadow_view_pre = float4x4_lookat(light_pos_init, float3_add(light_pos_init, scene->light_dir), (float3){0, 1, 0});
	float3 light_pos         = _quantize_light_pos(light_pos_init, shadow_view_pre, texel_size);

	float4x4 shadow_view = float4x4_lookat(light_pos, float3_add(light_pos, scene->light_dir), (float3){0, 1, 0});
	float4x4 shadow_proj = float4x4_orthographic(
		-SHADOW_MAP_SIZE * 0.5f, SHADOW_MAP_SIZE * 0.5f,
		-SHADOW_MAP_SIZE * 0.5f, SHADOW_MAP_SIZE * 0.5f,
		SHADOW_MAP_NEAR, SHADOW_MAP_FAR
	);
	float4x4 shadow_transform = float4x4_mul(shadow_proj, shadow_view);

	float slope_scale = fmaxf((SHADOW_MAP_FAR - SHADOW_MAP_NEAR) / 65536.0f, texel_size);
	shadow_buffer_data_t shadow_data = {
		.shadow_transform  = shadow_transform,
		.light_direction   = float3_mul_s(scene->light_dir, -1.0f),
		.shadow_bias       = slope_scale * 2.0f,
		.light_color       = scene->light_color,
		.shadow_pixel_size = 1.0f / SHADOW_MAP_RESOLUTION,
	};
	skr_buffer_set(&scene->shadow_buffer, &shadow_data, sizeof(shadow_buffer_data_t));

	// --- Shadow pass ---
	// Shadow pass system buffer (orthographic from light's perspective)
	su_system_buffer_t shadow_sys = {0};
	shadow_sys.view_count   = 1;
	shadow_sys.view      [0] = shadow_view;
	shadow_sys.projection[0] = shadow_proj;
	shadow_sys.viewproj  [0] = shadow_transform;

	// --- Shadow pass (depth only, using cheap shadow_caster shader) ---
	// Bind a dummy texture to shadow_map so the shadow map isn't simultaneously
	// bound as a texture while being used as the depth render target.
	skr_renderer_set_global_tex("shadow_map", &scene->white_texture);

	if (scene->show_floor)
		skr_render_list_add(&scene->shadow_list, &scene->floor_mesh, &scene->shadow_caster_material, &floor_instance, sizeof(float4x4), 1);
	if (state == su_gltf_state_ready) {
		su_gltf_add_to_render_list_override(scene->model, &scene->shadow_list, &model_transform, &scene->shadow_caster_material);
	}

	skr_pass_t shadow_pass = {
		.depth       = &scene->shadow_map,
		.clear       = skr_clear_depth,
		.clear_depth = 1.0f,
		.viewport    = {0, 0, (float)SHADOW_MAP_RESOLUTION, (float)SHADOW_MAP_RESOLUTION},
		.scissor     = {0, 0, SHADOW_MAP_RESOLUTION, SHADOW_MAP_RESOLUTION},
	};
	skr_pass_add_draw(&shadow_pass, &scene->shadow_list, &shadow_sys, sizeof(su_system_buffer_t));
	skr_pass_submit  (&shadow_pass);
	skr_render_list_clear(&scene->shadow_list);

	skr_renderer_set_global_buffer("ShadowBuffer", &scene->shadow_buffer);
	skr_renderer_set_global_tex   ("shadow_map",   &scene->shadow_map);

	// --- GI: voxelize with this frame's shadows, then update the probes ---
	{
		float3 vol_size = float3_sub(scene->gi_volume_max, scene->gi_volume_min);
		gi_buffer_data_t gi_data = {
			.gi_volume_min = scene->gi_volume_min,
			.gi_intensity  = scene->gi_mode != gi_mode_cubemap ? scene->gi_intensity : 0.0f,
			.gi_volume_inv = {
				1.0f / vol_size.x,
				1.0f / vol_size.y,
				1.0f / vol_size.z,
			},
			// 0.85/pi caps bounce reflectance below 1 even on pure-white surfaces
			.gi_bounce     = scene->gi_total_frames > 0 ? (0.85f / 3.14159265f) : 0.0f,
		};
		skr_buffer_set(&scene->gi_const_buffer, &gi_data, sizeof(gi_buffer_data_t));
		skr_renderer_set_global_buffer("GIBuffer", &scene->gi_const_buffer);
		skr_renderer_set_global_buffer("gi_vox",   &scene->gi_vox);
		skr_renderer_set_global_buffer("gi_occ",   &scene->gi_occ);
		skr_renderer_set_global_tex("gi_l0",  &scene->gi_l0);
		skr_renderer_set_global_tex("gi_dir", &scene->gi_dir);
	}
	if (scene->gi_mode != gi_mode_cubemap)
		_gi_update(scene, floor_instance, model_transform, state);

	// Bind cubemap globally for cubemap irradiance shader
	if (scene->cubemap_ready) {
		skr_renderer_set_global_tex("environment_map", &scene->cubemap_texture);
	}

	// --- Main pass setup ---

	// Skybox
	if (scene->cubemap_ready) {
		skr_render_list_add(ref_render_list, &scene->skybox_mesh, &scene->skybox_material, NULL, 0, 1);
	}

	// Floor (select material based on GI mode)
	if (scene->show_floor) {
		skr_material_t *floor_mats[] = { &scene->floor_material, &scene->floor_material_vtx, &scene->floor_material_cubemap };
		skr_render_list_add(ref_render_list, &scene->floor_mesh, floor_mats[scene->gi_mode], &floor_instance, sizeof(float4x4), 1);
	}

	// GLTF model (hidden when showing voxels)
	if (!scene->gi_show_voxels) {
		if (state != su_gltf_state_ready) {
			float4x4 world = float4x4_trs(
				(float3){0.0f, 0.0f, 0.0f},
				float4_quat_from_euler((float3){0.0f, scene->time * 2.0f, 0.0f}),
				(float3){1.0f, 1.0f, 1.0f}
			);
			skr_render_list_add(ref_render_list, &scene->placeholder_mesh, &scene->placeholder_material, &world, sizeof(float4x4), 1);
		} else {
			int32_t shader_sets[] = { 0, 2, 3 };
			su_gltf_add_to_render_list_shader(scene->model, ref_render_list, &model_transform, shader_sets[scene->gi_mode]);
		}
	}

	// --- Debug probe visualization ---
	if (scene->gi_show_probes) {
		uint32_t dm = (uint32_t)scene->gi_debug_mode;
		skr_material_set_param(&scene->gi_debug_material, "debug_mode", sksc_shader_var_uint, 1, &dm);
		float3 vol_size  = float3_sub(scene->gi_volume_max, scene->gi_volume_min);
		float3 cell_size = {
			vol_size.x / GI_GRID_SIZE,
			vol_size.y / GI_GRID_SIZE,
			vol_size.z / GI_GRID_SIZE,
		};
		float probe_radius = fminf(fminf(cell_size.x, cell_size.y), cell_size.z) * 0.07f;

		int32_t total_probes = GI_GRID_SIZE * GI_GRID_SIZE * GI_GRID_SIZE;
		float4  probe_data[GI_GRID_SIZE * GI_GRID_SIZE * GI_GRID_SIZE];
		int32_t i = 0;

		for (int32_t z = 0; z < GI_GRID_SIZE; z++) {
			for (int32_t y = 0; y < GI_GRID_SIZE; y++) {
				for (int32_t x = 0; x < GI_GRID_SIZE; x++) {
					probe_data[i++] = (float4){
						scene->gi_volume_min.x + (x + 0.5f) * cell_size.x,
						scene->gi_volume_min.y + (y + 0.5f) * cell_size.y,
						scene->gi_volume_min.z + (z + 0.5f) * cell_size.z,
						probe_radius,
					};
				}
			}
		}
		skr_render_list_add(ref_render_list, &scene->gi_debug_mesh, &scene->gi_debug_material, probe_data, sizeof(float4), total_probes);
	}

	// --- Voxel view: eye rays marched from the volume's box ---
	if (scene->gi_show_voxels) {
		float3   center = float3_mul_s(float3_add(scene->gi_volume_min, scene->gi_volume_max), 0.5f);
		float4x4 box    = float4x4_trs(center, (float4){0, 0, 0, 1}, float3_sub(scene->gi_volume_max, scene->gi_volume_min));
		skr_render_list_add(ref_render_list, &scene->gi_debug_voxel_mesh, &scene->gi_debug_voxel_material, &box, sizeof(float4x4), 1);
	}
}

///////////////////////////////////////////
// Camera
///////////////////////////////////////////

static bool _scene_gi_get_camera(scene_t* base, scene_camera_t* out_camera) {
	scene_gi_t* scene = (scene_gi_t*)base;
	float delta_time  = scene->delta_time;

	ImGuiIO* io = igGetIO_Nil();

#ifdef __ANDROID__
	// Arc rotation camera (touch)
	const float rotate_sensitivity = 0.0002f;
	const float pan_sensitivity    = 0.0001f;
	const float zoom_sensitivity   = 0.2f;
	const float velocity_damping   = 0.0001f;
	const float pitch_limit        = 1.5f;
	const float min_distance       = 1.0f;
	const float max_distance       = 40.0f;

	if (!io->WantCaptureMouse) {
		if (io->MouseDown[0] && io->MouseDownDuration[0] > 0.0f) {
			scene->cam_yaw_vel   -= io->MouseDelta.x * rotate_sensitivity;
			scene->cam_pitch_vel += io->MouseDelta.y * rotate_sensitivity;
		}
		if (io->MouseDown[1] && io->MouseDownDuration[1] > 0.0f) {
			float cos_yaw = cosf(scene->cam_yaw);
			float sin_yaw = sinf(scene->cam_yaw);
			float3 right  = { cos_yaw, 0.0f, -sin_yaw };
			float  pan_scale = scene->cam_distance * pan_sensitivity;
			scene->cam_target_vel.x -= right.x * io->MouseDelta.x * pan_scale;
			scene->cam_target_vel.z -= right.z * io->MouseDelta.x * pan_scale;
			scene->cam_target_vel.y += io->MouseDelta.y * pan_scale;
		}
		if (io->MouseWheel != 0.0f) {
			scene->cam_distance_vel -= io->MouseWheel * zoom_sensitivity;
		}
	}

	scene->cam_yaw      += scene->cam_yaw_vel;
	scene->cam_pitch    += scene->cam_pitch_vel;
	scene->cam_distance += scene->cam_distance_vel;
	scene->cam_target.x += scene->cam_target_vel.x;
	scene->cam_target.y += scene->cam_target_vel.y;
	scene->cam_target.z += scene->cam_target_vel.z;

	if (scene->cam_pitch >  pitch_limit) scene->cam_pitch =  pitch_limit;
	if (scene->cam_pitch < -pitch_limit) scene->cam_pitch = -pitch_limit;
	if (scene->cam_distance < min_distance) scene->cam_distance = min_distance;
	if (scene->cam_distance > max_distance) scene->cam_distance = max_distance;

	float damping = powf(velocity_damping, delta_time);
	scene->cam_yaw_vel      *= damping;
	scene->cam_pitch_vel    *= damping;
	scene->cam_distance_vel *= damping;
	scene->cam_target_vel.x *= damping;
	scene->cam_target_vel.y *= damping;
	scene->cam_target_vel.z *= damping;

	float cos_pitch = cosf(scene->cam_pitch);
	float sin_pitch = sinf(scene->cam_pitch);
	float cos_yaw   = cosf(scene->cam_yaw);
	float sin_yaw   = sinf(scene->cam_yaw);

	out_camera->position = (float3){
		scene->cam_target.x + scene->cam_distance * cos_pitch * sin_yaw,
		scene->cam_target.y + scene->cam_distance * sin_pitch,
		scene->cam_target.z + scene->cam_distance * cos_pitch * cos_yaw
	};
	out_camera->target = scene->cam_target;
	out_camera->up     = (float3){0, 1, 0};
#else
	// WASD+QE fly camera
	const float move_speed = 5.0f;
	const float look_speed = 0.002f;

	if (!io->WantCaptureMouse && io->MouseDown[1]) {
		scene->cam_yaw   -= io->MouseDelta.x * look_speed;
		scene->cam_pitch -= io->MouseDelta.y * look_speed;

		const float pitch_limit = 1.5f;
		if (scene->cam_pitch >  pitch_limit) scene->cam_pitch =  pitch_limit;
		if (scene->cam_pitch < -pitch_limit) scene->cam_pitch = -pitch_limit;
	}

	float cos_p = cosf(scene->cam_pitch);
	float sin_p = sinf(scene->cam_pitch);
	float cos_y = cosf(scene->cam_yaw);
	float sin_y = sinf(scene->cam_yaw);

	float3 forward = { -sin_y * cos_p, sin_p, -cos_y * cos_p };
	float3 right   = {  cos_y, 0.0f, -sin_y };
	float3 up      = {  0.0f,  1.0f,  0.0f  };

	float speed = move_speed * delta_time;
	if (!io->WantCaptureKeyboard) {
		if (igIsKeyDown_Nil(ImGuiKey_W)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(forward,  speed)); }
		if (igIsKeyDown_Nil(ImGuiKey_S)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(forward, -speed)); }
		if (igIsKeyDown_Nil(ImGuiKey_D)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(right,    speed)); }
		if (igIsKeyDown_Nil(ImGuiKey_A)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(right,   -speed)); }
		if (igIsKeyDown_Nil(ImGuiKey_E)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(up,       speed)); }
		if (igIsKeyDown_Nil(ImGuiKey_Q)) { scene->cam_pos = float3_add(scene->cam_pos, float3_mul_s(up,      -speed)); }
	}

	out_camera->position = scene->cam_pos;
	out_camera->target   = float3_add(scene->cam_pos, forward);
	out_camera->up       = (float3){0, 1, 0};
#endif

	return true;
}

///////////////////////////////////////////
// UI
///////////////////////////////////////////

static const char* _get_filename(const char* path) {
	if (!path) return "(none)";
	const char* last_slash  = strrchr(path, '/');
	const char* last_bslash = strrchr(path, '\\');
	const char* name = path;
	if (last_slash  && last_slash  > name) name = last_slash  + 1;
	if (last_bslash && last_bslash > name) name = last_bslash + 1;
	return name;
}

static void _scene_gi_render_ui(scene_t* base) {
	scene_gi_t* scene = (scene_gi_t*)base;

	// Model info
	igSliderFloat("Scale", &scene->model_scale, 0.1f, 5.0f, "%.2f", 0);
	igCheckbox("Show Floor", &scene->show_floor);

	if (su_file_dialog_supported()) {
		if (igButton("Load GLTF...", (ImVec2){-1, 0})) {
			char* path = su_file_dialog_open("Select GLTF Model", "GLTF Files", "glb;gltf");
			if (path) {
				_load_model(scene, path);
				free(path);
			}
		}
	} else {
		igBeginDisabled(true);
		igButton("Load GLTF...", (ImVec2){-1, 0});
		igEndDisabled();
		igTextDisabled("(File dialog not available)");
	}

	igSeparator();

	// Skybox
	igText("Skybox: %s", _get_filename(scene->skybox_path));

	if (su_file_dialog_supported()) {
		if (igButton("Load Skybox...", (ImVec2){-1, 0})) {
			char* path = su_file_dialog_open("Select Skybox Image", "Image Files", "hdr;jpg;png");
			if (path) {
				_load_skybox(scene, path);
				free(path);
			}
		}
	} else {
		igBeginDisabled(true);
		igButton("Load Skybox...", (ImVec2){-1, 0});
		igEndDisabled();
	}

	igSeparator();

	// Light direction (editable)
	igText("Light");
	igSliderFloat("Angle",     &scene->light_angle,     0.0f, 360.0f, "%.0f deg", 0);
	igSliderFloat("Elevation", &scene->light_elevation, -1, 1,  "%.2f",     0);
	igColorEdit3("Color", (float*)&scene->light_color, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);

	igSeparator();

	// GI probes
	igText("GI Probes");
	{
		const char* gi_modes[] = { "Per-Pixel", "Per-Vertex", "None" };
		igCombo_Str_arr("GI Mode", (int*)&scene->gi_mode, gi_modes, 3, 0);
	}
	if (scene->gi_mode != gi_mode_cubemap) {
		igSliderFloat("Intensity", &scene->gi_intensity, 0.0f, 5.0f, "%.2f", 0);
		igSliderInt("Rays/Probe", &scene->gi_ray_count, 1, 32, "%d", 0);
		igTextDisabled("%d-direction pattern over %d frames", scene->gi_ray_count * GI_HISTORY, GI_HISTORY);
		igSliderFloat("Env Blur", &scene->gi_env_blur, 0.0f, 1.0f, "%.2f", 0);
		igSliderFloat("Env Strength", &scene->gi_env_strength, 0.0f, 5.0f, "%.2f", 0);
	}

	if (igCollapsingHeader_TreeNodeFlags("Debug", 0)) {
		igCheckbox("Show Probes", &scene->gi_show_probes);
		igCheckbox("Show Voxels", &scene->gi_show_voxels);
		const char* modes[] = { "Irradiance", "L0 Color", "Direction" };
		igCombo_Str_arr("Probe View", &scene->gi_debug_mode, modes, 3, 0);
	}

	igSeparator();

	// Camera controls hint
#ifdef __ANDROID__
	igTextWrapped("Drag: rotate, Two-finger: pan, Pinch: zoom");
#else
	igTextWrapped("WASD: move, QE: up/down, Right-click drag: look");
#endif

	if (igButton("Reset Camera", (ImVec2){-1, 0})) {
#ifdef __ANDROID__
		scene->cam_yaw          = 0.4f;
		scene->cam_pitch        = 0.3f;
		scene->cam_distance     = 8.0f;
		scene->cam_target       = (float3){0.0f, 1.0f, 0.0f};
		scene->cam_yaw_vel      = 0.0f;
		scene->cam_pitch_vel    = 0.0f;
		scene->cam_distance_vel = 0.0f;
		scene->cam_target_vel   = (float3){0.0f, 0.0f, 0.0f};
#else
		scene->cam_pos   = (float3){0.0f, 3.0f, 8.0f};
		scene->cam_yaw   = 0.0f;
		scene->cam_pitch = -0.2f;
#endif
	}
}

///////////////////////////////////////////
// Vtable
///////////////////////////////////////////

const scene_vtable_t scene_gi_vtable = {
	.name       = "GI Scene",
	.create     = _scene_gi_create,
	.destroy    = _scene_gi_destroy,
	.update     = _scene_gi_update,
	.render     = _scene_gi_render,
	.get_camera = _scene_gi_get_camera,
	.render_ui  = _scene_gi_render_ui,
};
