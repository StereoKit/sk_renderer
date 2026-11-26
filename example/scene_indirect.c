// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

// GPU culling with indirect work. Every frame:
//   reset    writes the draw arguments with no instances yet
//   cull     tests each instance against the view frustum, appending the visible
//   prepare  turns the visible count into dispatch arguments
//   animate  runs once per visible instance, dispatched indirectly from those
//   draw     renders the animated survivors with one indirect draw
// The CPU never learns the count unless it asks, which this scene does a few
// times a second through an async readback, for the UI.

#include "scene.h"
#include "tools/scene_util.h"
#include "app.h"
#include "tools/float_math.h"

#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#include <cimgui.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GRID_SIDE      256
#define INSTANCE_COUNT (GRID_SIDE * GRID_SIDE)
#define GRID_SPACING   1.5f
#define BOB_HEIGHT     1.0f

typedef struct {
	float pos_scale[4]; // xyz position, w cube edge length
	float color    [4];
} indirect_instance_t;

typedef struct {
	scene_t               base;
	skr_mesh_t            cube;
	skr_shader_t          draw_shader;
	skr_shader_t          reset_shader;
	skr_shader_t          cull_shader;
	skr_shader_t          prepare_shader;
	skr_shader_t          animate_shader;
	skr_material_t        material;
	skr_compute_t         reset;
	skr_compute_t         cull;
	skr_compute_t         prepare;
	skr_compute_t         animate;
	skr_buffer_t          instances; // every cube, written once
	skr_buffer_t          visible;   // indices the cull pass kept this frame
	skr_buffer_t          drawn;     // the visible cubes as animate left them
	skr_buffer_t          args;      // skr_draw_indexed_args_t the indirect draw reads
	skr_buffer_t          dispatch;  // group counts the indirect dispatch reads
	skr_buffer_readback_t readback;
	bool                  readback_pending;
	uint32_t              visible_count;
	bool                  cull_enabled;
	bool                  orbit;
	float                 orbit_time;
	float                 time;
} scene_indirect_t;

static float _hash01(uint32_t x) {
	x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
	return (float)(x & 0xFFFFFF) / (float)0xFFFFFF;
}

// Full-saturation hue, h in [0, 1)
static void _hue_rgb(float h, float* out_rgb) {
	for (int32_t c = 0; c < 3; c++) {
		float k = fmodf(h * 6.0f + (float[]){ 5.0f, 3.0f, 1.0f }[c], 6.0f);
		out_rgb[c] = 1.0f - fmaxf(0.0f, fminf(fminf(k, 4.0f - k), 1.0f));
	}
}

static scene_t* _scene_indirect_create(void) {
	scene_indirect_t* scene = calloc(1, sizeof(scene_indirect_t));
	if (!scene) return NULL;
	scene->base.size    = sizeof(scene_indirect_t);
	scene->cull_enabled = true;
	scene->orbit        = true;

	scene->cube         = su_mesh_create_cube(1.0f, NULL);
	scene->draw_shader  = su_shader_load("shaders/indirect_draw.hlsl.sks",  "indirect_draw");
	scene->reset_shader = su_shader_load("shaders/indirect_reset.hlsl.sks", "indirect_reset");
	scene->cull_shader    = su_shader_load("shaders/indirect_cull.hlsl.sks",    "indirect_cull");
	scene->prepare_shader = su_shader_load("shaders/indirect_prepare.hlsl.sks", "indirect_prepare");
	scene->animate_shader = su_shader_load("shaders/indirect_animate.hlsl.sks", "indirect_animate");
	skr_material_create((skr_material_info_t){
		.shader     = &scene->draw_shader,
		.cull       = skr_cull_back,
		.write_mask = skr_write_default,
		.depth_test = skr_compare_less,
	}, &scene->material);

	// A grid of cubes with varied sizes and colors, centered on the origin
	indirect_instance_t* instances = malloc(sizeof(indirect_instance_t) * INSTANCE_COUNT);
	for (int32_t y = 0; y < GRID_SIDE; y++) {
		for (int32_t x = 0; x < GRID_SIDE; x++) {
			uint32_t             i    = (uint32_t)(y * GRID_SIDE + x);
			indirect_instance_t* inst = &instances[i];
			float                size = 0.4f + 0.6f * _hash01(i * 3 + 1);
			inst->pos_scale[0] = (x - GRID_SIDE * 0.5f) * GRID_SPACING;
			inst->pos_scale[1] = size * 0.5f + 1.5f * _hash01(i * 3 + 2) * _hash01(i * 7);
			inst->pos_scale[2] = (y - GRID_SIDE * 0.5f) * GRID_SPACING;
			inst->pos_scale[3] = size;
			_hue_rgb((float)(x + y) / (GRID_SIDE * 2) + 0.15f * _hash01(i * 5 + 3), inst->color);
			inst->color[3]     = 1.0f;
		}
	}
	skr_buffer_create(instances, INSTANCE_COUNT, sizeof(indirect_instance_t), skr_buffer_type_storage, skr_use_static, &scene->instances);
	free(instances);
	skr_buffer_create(NULL, INSTANCE_COUNT, sizeof(uint32_t),            skr_buffer_type_storage, skr_use_compute_readwrite, &scene->visible);
	skr_buffer_create(NULL, INSTANCE_COUNT, sizeof(indirect_instance_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->drawn);
	skr_buffer_create(&(skr_draw_indexed_args_t){0}, 1, sizeof(skr_draw_indexed_args_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->args);
	skr_buffer_create((uint32_t[3]){0}, 3, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_readwrite, &scene->dispatch);
	skr_buffer_set_name(&scene->instances, "indirect_instances");
	skr_buffer_set_name(&scene->visible,   "indirect_visible");
	skr_buffer_set_name(&scene->drawn,     "indirect_drawn");
	skr_buffer_set_name(&scene->args,      "indirect_args");
	skr_buffer_set_name(&scene->dispatch,  "indirect_dispatch");

	skr_compute_create(&scene->reset_shader, (skr_compute_info_t){0}, &scene->reset);
	skr_compute_create(&scene->cull_shader,    (skr_compute_info_t){0}, &scene->cull);
	skr_compute_create(&scene->prepare_shader, (skr_compute_info_t){0}, &scene->prepare);
	skr_compute_create(&scene->animate_shader, (skr_compute_info_t){0}, &scene->animate);
	skr_compute_set_buffer(&scene->reset,   "args",      &scene->args);
	skr_compute_set_buffer(&scene->cull,    "instances", &scene->instances);
	skr_compute_set_buffer(&scene->cull,    "visible",   &scene->visible);
	skr_compute_set_buffer(&scene->cull,    "args",      &scene->args);
	skr_compute_set_buffer(&scene->prepare, "args",      &scene->args);
	skr_compute_set_buffer(&scene->prepare, "dispatch",  &scene->dispatch);
	skr_compute_set_buffer(&scene->animate, "instances", &scene->instances);
	skr_compute_set_buffer(&scene->animate, "visible",   &scene->visible);
	skr_compute_set_buffer(&scene->animate, "args",      &scene->args);
	skr_compute_set_buffer(&scene->animate, "drawn",     &scene->drawn);
	uint32_t index_count    = skr_mesh_get_ind_count(&scene->cube);
	uint32_t instance_count = INSTANCE_COUNT;
	skr_compute_set_param(&scene->reset, "index_count",    sksc_shader_var_uint, 1, &index_count);
	float    bob_height     = BOB_HEIGHT;
	skr_compute_set_param(&scene->cull,    "instance_count", sksc_shader_var_uint,  1, &instance_count);
	skr_compute_set_param(&scene->cull,    "bob_height",     sksc_shader_var_float, 1, &bob_height);
	skr_compute_set_param(&scene->animate, "bob_height",     sksc_shader_var_float, 1, &bob_height);

	skr_material_set_buffer(&scene->material, "drawn", &scene->drawn);

	return (scene_t*)scene;
}

static void _scene_indirect_destroy(scene_t* base) {
	scene_indirect_t* scene = (scene_indirect_t*)base;
	su_log(su_log_info, "indirect: last count drew %u of %u cubes, culling %s", scene->visible_count, (uint32_t)INSTANCE_COUNT, scene->cull_enabled ? "on" : "off");
	if (scene->readback_pending) skr_buffer_readback_destroy(&scene->readback);
	skr_compute_destroy (&scene->reset);
	skr_compute_destroy (&scene->cull);
	skr_compute_destroy (&scene->prepare);
	skr_compute_destroy (&scene->animate);
	skr_material_destroy(&scene->material);
	skr_shader_destroy  (&scene->draw_shader);
	skr_shader_destroy  (&scene->reset_shader);
	skr_shader_destroy  (&scene->cull_shader);
	skr_shader_destroy  (&scene->prepare_shader);
	skr_shader_destroy  (&scene->animate_shader);
	skr_buffer_destroy  (&scene->instances);
	skr_buffer_destroy  (&scene->visible);
	skr_buffer_destroy  (&scene->drawn);
	skr_buffer_destroy  (&scene->args);
	skr_buffer_destroy  (&scene->dispatch);
	skr_mesh_destroy    (&scene->cube);
	free(scene);
}

static void _scene_indirect_update(scene_t* base, float delta_time) {
	scene_indirect_t* scene = (scene_indirect_t*)base;
	scene->time += delta_time;
	if (scene->orbit) scene->orbit_time += delta_time;

	// The count from a few frames back, for the UI only: the draw never waits on it
	if (scene->readback_pending && skr_future_check(&scene->readback.future) != skr_future_state_pending) {
		const skr_draw_indexed_args_t* args = (const skr_draw_indexed_args_t*)scene->readback.data;
		if (args) scene->visible_count = args->instance_count;
		skr_buffer_readback_destroy(&scene->readback);
		scene->readback_pending = false;
	}
}

static void _scene_indirect_render(scene_t* base, int32_t width, int32_t height, skr_render_list_t* ref_render_list, su_system_buffer_t* ref_system_buffer) {
	scene_indirect_t* scene = (scene_indirect_t*)base;
	(void)width; (void)height;

	// Cull against every view this frame renders, so XR keeps what either eye sees
	uint32_t view_count = ref_system_buffer->view_count < 2 ? ref_system_buffer->view_count : 2;
	uint32_t cull       = scene->cull_enabled ? 1 : 0;
	skr_compute_set_param(&scene->cull, "cull_viewproj", sksc_shader_var_float, 16 * view_count, ref_system_buffer->viewproj);
	skr_compute_set_param(&scene->cull, "view_count",    sksc_shader_var_uint,  1, &view_count);
	skr_compute_set_param(&scene->cull, "cull_enabled",  sksc_shader_var_uint,  1, &cull);

	skr_compute_set_param(&scene->animate, "time", sksc_shader_var_float, 1, &scene->time);

	skr_compute_execute         (&scene->reset,   1, 1, 1);
	skr_compute_execute         (&scene->cull,    (INSTANCE_COUNT + 63) / 64, 1, 1);
	skr_compute_execute         (&scene->prepare, 1, 1, 1);
	skr_compute_execute_indirect(&scene->animate, &scene->dispatch);

	if (!scene->readback_pending && skr_buffer_readback(&scene->args, &scene->readback) == skr_err_success)
		scene->readback_pending = true;

	skr_render_list_add_indirect(ref_render_list, &scene->cube, &scene->material, &scene->args, 0, 1);
}

static bool _scene_indirect_get_camera(scene_t* base, scene_camera_t* out_camera) {
	scene_indirect_t* scene = (scene_indirect_t*)base;
	float angle = scene->orbit_time * 0.15f;
	out_camera->position = (float3){ 0.0f, 8.0f, 0.0f };
	out_camera->target   = (float3){ cosf(angle) * 20.0f, 2.0f, sinf(angle) * 20.0f };
	out_camera->up       = (float3){ 0.0f, 1.0f, 0.0f };
	return true;
}

static void _scene_indirect_render_ui(scene_t* base) {
	scene_indirect_t* scene = (scene_indirect_t*)base;
	igText("Drawn: %u of %u cubes", scene->visible_count, (uint32_t)INSTANCE_COUNT);
	igText("The GPU sizes the animate dispatch and the draw");
	igCheckbox("GPU frustum culling", &scene->cull_enabled);
	igCheckbox("Orbit camera",        &scene->orbit);
}

const scene_vtable_t scene_indirect_vtable = {
	.name       = "Indirect Draw (GPU Culling)",
	.create     = _scene_indirect_create,
	.destroy    = _scene_indirect_destroy,
	.update     = _scene_indirect_update,
	.render     = _scene_indirect_render,
	.get_camera = _scene_indirect_get_camera,
	.render_ui  = _scene_indirect_render_ui,
};
