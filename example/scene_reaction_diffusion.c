// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "scene.h"
#include "tools/scene_util.h"
#include "app.h"

#include <stdlib.h>
#include <string.h>

// Reaction-diffusion scene - displays compute shader simulation on a quad
typedef struct {
	scene_t       base;

	skr_mesh_t     quad_mesh;
	skr_shader_t   shader;
	skr_shader_t   compute_sh;
	skr_material_t quad_material;
	skr_compute_t  compute;
	skr_bind_t     bind_input;
	skr_bind_t     bind_output;
	skr_bind_t     bind_out_tex;
	skr_buffer_t   sim_buffers[2]; // each step reads one and writes the other
	skr_tex_t      compute_output;

	int32_t sim_size;
	int32_t compute_iteration;
	float   rotation;

	bool  invert_color; // flips once per second, see update
	float spec_timer;
} scene_reaction_diffusion_t;

// Matches the loose uniforms in compute_test.hlsl
typedef struct {
	float    feed;
	float    kill;
	float    diffuse_a;
	float    diffuse_b;
	float    timestep;
	uint32_t size;
} reaction_diffusion_params_t;

// Helper function for random hash
static float _hash_f(int32_t aPosition, uint32_t aSeed) {
	const uint32_t BIT_NOISE1 = 0x68E31DA4;
	const uint32_t BIT_NOISE2 = 0xB5297A4D;
	const uint32_t BIT_NOISE3 = 0x1B56C4E9;

	uint32_t mangled = (uint32_t)aPosition;
	mangled *= BIT_NOISE1;
	mangled += aSeed;
	mangled ^= (mangled >> 8);
	mangled += BIT_NOISE2;
	mangled ^= (mangled << 8);
	mangled *= BIT_NOISE3;
	mangled ^= (mangled >> 8);
	return (float)mangled / (float)4294967295;
}

static scene_t* _scene_reaction_diffusion_create(void) {
	scene_reaction_diffusion_t* scene = calloc(1, sizeof(scene_reaction_diffusion_t));
	if (!scene) return NULL;

	scene->base.size         = sizeof(scene_reaction_diffusion_t);
	scene->sim_size          = 512;
	scene->compute_iteration = 0;
	scene->rotation          = 0.0f;

	// Create double-sided quad mesh (front face + back face with flipped normals)
	su_vertex_t quad_vertices[] = {
		// Front face (Z+)
		{ .position = {-0.7f, -0.7f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f}, .uv = {0.0f, 0.0f}, .color = 0xFFFFFFFF },
		{ .position = { 0.7f, -0.7f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f}, .uv = {1.0f, 0.0f}, .color = 0xFFFFFFFF },
		{ .position = { 0.7f,  0.7f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f}, .uv = {1.0f, 1.0f}, .color = 0xFFFFFFFF },
		{ .position = {-0.7f,  0.7f, 0.0f}, .normal = { 0.0f,  0.0f,  1.0f}, .uv = {0.0f, 1.0f}, .color = 0xFFFFFFFF },
		// Back face (Z-) - same positions, flipped normals and winding
		{ .position = {-0.7f, -0.7f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f}, .uv = {0.0f, 0.0f}, .color = 0xFFFFFFFF },
		{ .position = { 0.7f, -0.7f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f}, .uv = {1.0f, 0.0f}, .color = 0xFFFFFFFF },
		{ .position = { 0.7f,  0.7f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f}, .uv = {1.0f, 1.0f}, .color = 0xFFFFFFFF },
		{ .position = {-0.7f,  0.7f, 0.0f}, .normal = { 0.0f,  0.0f, -1.0f}, .uv = {0.0f, 1.0f}, .color = 0xFFFFFFFF },
	};
	uint16_t quad_indices[] = {
		0, 1, 2,  2, 3, 0,  // Front face
		5, 4, 7,  7, 6, 5,  // Back face (flipped winding)
	};
	skr_mesh_create(&su_vertex_type, skr_index_fmt_u16, quad_vertices, 8, quad_indices, 12, &scene->quad_mesh);
	skr_mesh_set_name(&scene->quad_mesh, "quad");

	// Load shaders
	scene->shader = su_shader_load("shaders/test.hlsl.sks", "main_shader");
	skr_material_create((skr_material_info_t){
		.shader       = &scene->shader,
		.cull         = skr_cull_back,
		.write_mask   = skr_write_default,
		.depth_test   = skr_compare_less,
	}, &scene->quad_material);

	// Load compute shader
	scene->compute_sh = su_shader_load("shaders/compute_test.hlsl.sks", NULL);
	skr_compute_create(&scene->compute_sh, (skr_compute_info_t){0}, &scene->compute);
	scene->bind_input   = skr_compute_get_bind(&scene->compute, "input");
	scene->bind_output  = skr_compute_get_bind(&scene->compute, "output");
	scene->bind_out_tex = skr_compute_get_bind(&scene->compute, "out_tex");

	// Create compute resources
	float2* initial_data = malloc(scene->sim_size * scene->sim_size * sizeof(float2));
	for (int y = 0; y < scene->sim_size; y++) {
		for (int x = 0; x < scene->sim_size; x++) {
			float r = _hash_f(1, (uint32_t)((x/16)*13+(y/16)*127));
			initial_data[x + y * scene->sim_size].x = r;
			initial_data[x + y * scene->sim_size].y = 1.0f - r;
		}
	}

	for (int32_t i = 0; i < 2; i++)
		skr_buffer_create(initial_data, scene->sim_size * scene->sim_size, sizeof(float2), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->sim_buffers[i]);
	free(initial_data);

	skr_tex_sampler_t default_sampler = { .sample = skr_tex_sample_linear, .address = skr_tex_address_clamp };
	skr_tex_create(skr_tex_fmt_rgba32_linear,
		skr_tex_flags_readable | skr_tex_flags_compute | skr_tex_flags_uninitialized,
		default_sampler,
		(skr_vec3i_t){scene->sim_size, scene->sim_size, 1}, 1, 1, NULL, &scene->compute_output);

	// Bind texture to material
	skr_material_set_tex(&scene->quad_material, "tex", &scene->compute_output);

	return (scene_t*)scene;
}

static void _scene_reaction_diffusion_destroy(scene_t* base) {
	scene_reaction_diffusion_t* scene = (scene_reaction_diffusion_t*)base;

	skr_mesh_destroy(&scene->quad_mesh);
	skr_material_destroy(&scene->quad_material);
	skr_compute_destroy(&scene->compute);
	skr_shader_destroy(&scene->compute_sh);
	skr_shader_destroy(&scene->shader);
	skr_tex_destroy(&scene->compute_output);
	skr_buffer_destroy(&scene->sim_buffers[0]);
	skr_buffer_destroy(&scene->sim_buffers[1]);

	free(scene);
}

static void _scene_reaction_diffusion_update(scene_t* base, float delta_time) {
	scene_reaction_diffusion_t* scene = (scene_reaction_diffusion_t*)base;
	scene->rotation += delta_time;

	// Flip the palette each second to exercise switching pipelines
	scene->spec_timer += delta_time;
	if (scene->spec_timer >= 1.0f) {
		scene->spec_timer  -= 1.0f;
		scene->invert_color = !scene->invert_color;
	}

	// Each palette builds once, after that this only looks it up
	skr_spec_constant_t           spec     = { .name = "INVERT_COLOR", .value = scene->invert_color ? 1.0 : 0.0 };
	const skr_compute_pipeline_t* pipeline = skr_compute_get_pipeline(&scene->compute, (skr_compute_info_t){
		.spec_constants      = &spec,
		.spec_constant_count = 1,
	});

	reaction_diffusion_params_t params = {
		.feed      = 0.042f,
		.kill      = 0.059f,
		.diffuse_a = 0.2097f,
		.diffuse_b = 0.105f,
		.timestep  = 0.8f,
		.size      = (uint32_t)scene->sim_size,
	};
	for (int32_t c = 0; c < 2; c++) {
		int32_t            src     = scene->compute_iteration % 2;
		skr_compute_bind_t binds[] = {
			{ .bind = scene->bind_input,   .buffer = &scene->sim_buffers[src]     },
			{ .bind = scene->bind_output,  .buffer = &scene->sim_buffers[1 - src] },
			{ .bind = scene->bind_out_tex, .tex    = &scene->compute_output       },
		};
		skr_compute_dispatch(&scene->compute, pipeline, binds, 3, false, &params, sizeof(params), scene->sim_size / 8, scene->sim_size / 8, 1);
		scene->compute_iteration++;
	}
}

static void _scene_reaction_diffusion_render(scene_t* base, int32_t width, int32_t height, skr_render_list_t* ref_render_list, su_system_buffer_t* ref_system_buffer) {
	scene_reaction_diffusion_t* scene = (scene_reaction_diffusion_t*)base;

	// Build instance data for quad
	float4x4 quad_instance = float4x4_trs(
		(float3){0.0f, 0.0f, 0.0f},
		float4_quat_from_euler((float3){0.0f, -scene->rotation, 0.0f}),
		(float3){6.0f, 6.0f, 6.0f} );

	// Add to render list
	skr_render_list_add(ref_render_list, &scene->quad_mesh, &scene->quad_material, &quad_instance, sizeof(float4x4), 1);
}

const scene_vtable_t scene_reaction_diffusion_vtable = {
	.name       = "Reaction-Diffusion Simulation",
	.create     = _scene_reaction_diffusion_create,
	.destroy    = _scene_reaction_diffusion_destroy,
	.update     = _scene_reaction_diffusion_update,
	.render     = _scene_reaction_diffusion_render,
	.get_camera = NULL,
};
