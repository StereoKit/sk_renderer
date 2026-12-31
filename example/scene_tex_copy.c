// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

// Test scene for texture copy and readback functionality
// - Renders spheres with varying vertex resolutions to individual icon textures
// - Uses skr_tex_create_copy to resolve MSAA and create mipped icon textures
// - Displays icons as quads moving towards/away from camera to observe mip-mapping
// - Uses skr_tex_readback to read back texture data and save to file

#include "scene.h"
#include "tools/scene_util.h"
#include "app.h"

#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#include <cimgui.h>

#if defined(SKR_VK) && defined(__linux__)
#define DMA_BUF_CHECK
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define ICON_SIZE 256
#define ICON_MSAA 4
#define SPHERE_COUNT 5
#define FILL_COUNT 1024  // uints written by buffer_fill.hlsl and read back

typedef struct {
	scene_t        base;

	// Meshes - varying resolutions
	skr_mesh_t     spheres[SPHERE_COUNT];

	// Shaders
	skr_shader_t   shader;       // Lit shader for rendering spheres
	skr_shader_t   icon_shader;  // Unlit shader for displaying icons
	skr_material_t sphere_materials[SPHERE_COUNT];

	// Per-sphere icon render targets (MSAA) - shared across all spheres
	skr_tex_t      icon_msaa;
	skr_tex_t      icon_depth;

	// Resolved icons with mips (one per sphere)
	skr_tex_t      icons[SPHERE_COUNT];
	skr_material_t icon_materials[SPHERE_COUNT];
	bool           icons_created;

	// Quad mesh for displaying icons
	skr_mesh_t     quad_mesh;

	// Readback state (for first icon)
	bool                 readback_pending;
	bool                 readback_saved;
	skr_tex_readback_t   readback;

	// Buffer readback: compute fills a storage buffer, we read it back and
	// verify the pattern byte-for-byte on both backends
	skr_shader_t          fill_shader;
	skr_compute_t         fill_compute; // Shared by every check that fills a buffer
	skr_bind_t            fill_bind;
	skr_buffer_t          fill_buffer;
	skr_buffer_readback_t buffer_readback;
	bool                  buffer_readback_pending;
	bool                  buffer_readback_done;
	bool                  buffer_readback_ok;

	// Dynamic buffer renaming: RENAME_SETS sets in one frame, each dispatch
	// must read the value set just before it, not a later one
	skr_shader_t          rename_shader;
	skr_compute_t         rename_compute;
	skr_buffer_t          rename_params;
	skr_buffer_t          rename_output;
	skr_buffer_readback_t rename_readback;
	bool                  rename_pending;
	uint32_t              rename_base;     // value of the current round's first set
	uint32_t              rename_rounds;
	uint32_t              rename_failures;

	// Static buffer created with data, read straight back: covers the upload
	// path, which writes in place on unified memory and stages elsewhere
	skr_buffer_t          static_buffer;
	skr_buffer_readback_t static_readback;
	bool                  static_pending;
	bool                  static_done;

	// The fill again, into a readback buffer that's peeked in place, and into
	// an exported one read through its DMA-BUF as another process would
	skr_buffer_t          peek_buffer;
	skr_buffer_t          export_buffer;
	skr_future_t          peek_future;
	bool                  peek_pending;
	bool                  peek_done;

	// Pipeline cache: each dispatch fills its slice with its own seed. Later
	// rounds come back to seeds the compute has evicted since
	skr_buffer_t          pipe_buffer;
	skr_buffer_readback_t pipe_readback;
	bool                  pipe_pending;
	uint32_t              pipe_rounds;
	uint32_t              pipe_failures;

	// Indirect dispatch: passes ping-pong two buffers, each reading its group
	// count from its own offset in args that a dispatch wrote just before
	skr_shader_t          step_shader;
	skr_compute_t         step_compute;
	skr_bind_t            step_bind_input;
	skr_bind_t            step_bind_output;
	skr_buffer_t          step_data[2];
	skr_buffer_t          step_counts;      // Every batch's group counts, copied into step_args
	skr_buffer_t          step_args;
	skr_buffer_t          step_not_storage; // Valid counts in a buffer type that can't be args
	skr_buffer_readback_t step_readback[2];
	bool                  step_pending;
	uint32_t              step_rounds;
	uint32_t              step_failures;

	float time;
} scene_tex_copy_t;

#define PIPE_SETS   8   // dispatches per round
#define PIPE_SLICE  64  // uints each one writes, a single thread group
#define PIPE_SEEDS  64  // well over the 16 pipelines a compute keeps
#define PIPE_ROUNDS 16  // two passes over the seeds

// Matches the loose uniforms in buffer_fill.hlsl
typedef struct {
	uint32_t count;
	uint32_t start;
} fill_params_t;

#define STEP_ROUNDS  16
#define STEP_BATCHES 2   // times a round rewrites the args and runs every pass
#define STEP_PASSES  4   // even, so each batch starts from step_data[0]
#define STEP_GROUP   4   // [numthreads] in buffer_step.hlsl
#define STEP_COUNT   64  // uints in each data buffer
#define STEP_ARGS    (STEP_PASSES * 3)

// Matches the loose uniforms in buffer_step.hlsl
typedef struct {
	uint32_t count;
	uint32_t start;
	uint32_t add;
} step_params_t;

#define RENAME_SETS 8  // twice the old fixed ring, so a reused slot shows up in one frame
typedef struct {
	uint32_t value;
	uint32_t slot;
	uint32_t _pad[2];
} rename_params_t;

static bool _fill_matches(const uint32_t* values, uint32_t count, uint32_t seed) {
	for (uint32_t i = 0; i < count; i++)
		if (values[i] != i * 2654435761u + seed) return false;
	return true;
}

static void _fill_dispatch(const scene_tex_copy_t* scene, skr_buffer_t* buffer) {
	skr_compute_bind_t bind   = { .bind = scene->fill_bind, .buffer = buffer };
	fill_params_t      params = { .count = FILL_COUNT };
	skr_compute_dispatch(&scene->fill_compute, NULL, &bind, 1, false, &params, sizeof(params), (FILL_COUNT + 63) / 64, 1, 1); // 64 = [numthreads] in buffer_fill.hlsl
}

static uint32_t _pipe_seed(uint32_t round, uint32_t set) {
	return (round * PIPE_SETS + set) % PIPE_SEEDS;
}

// Odd sets leave the buffer unbound, so it comes from the named global
static void _pipe_dispatch_round(scene_tex_copy_t* scene) {
	skr_compute_bind_t bind = { .bind = scene->fill_bind, .buffer = &scene->pipe_buffer };

	skr_renderer_set_global_buffer("output", &scene->pipe_buffer);
	for (uint32_t i = 0; i < PIPE_SETS; i++) {
		skr_spec_constant_t           seed     = { .name = "FILL_SEED", .value = _pipe_seed(scene->pipe_rounds, i) };
		const skr_compute_pipeline_t* pipeline = skr_compute_get_pipeline(&scene->fill_compute, (skr_compute_info_t){ .spec_constants = &seed, .spec_constant_count = 1 });
		fill_params_t                 params   = { .count = PIPE_SLICE, .start = i * PIPE_SLICE };
		bool                          global   = i % 2 == 1;
		skr_compute_dispatch(&scene->fill_compute, pipeline, &bind, global ? 0 : 1, global, &params, sizeof(params), 1, 1, 1);
	}
	skr_renderer_set_global_buffer("output", NULL);
}

// 0 to 16 groups, where 16 covers all of STEP_COUNT
static uint32_t _step_groups(uint32_t round, uint32_t batch, uint32_t pass) {
	return (round * 7 + batch * 5 + pass * 3) % (STEP_COUNT / STEP_GROUP + 1);
}

static uint32_t _step_add(uint32_t round, uint32_t batch, uint32_t pass) {
	return round * 1000 + batch * 100 + pass + 1;
}

static const skr_compute_pipeline_t* _step_pipeline(skr_compute_t* ref_compute, uint32_t mul) {
	skr_spec_constant_t constant = { .name = "STEP_MUL", .value = mul };
	return skr_compute_get_pipeline(ref_compute, (skr_compute_info_t){ .spec_constants = &constant, .spec_constant_count = 1 });
}

// Each of these logs an error and does nothing, a dispatch that runs breaks the round's values
static void _step_dispatch_invalid(const scene_tex_copy_t* scene, const skr_compute_bind_t* binds) {
	const step_params_t params = { .count = STEP_COUNT, .add = 0xBAD };
	const skr_buffer_t  empty  = {0};
	const struct { const skr_buffer_t* args; uint32_t offset; } invalid[] = {
		{ NULL,                     0 },
		{ &empty,                   0 },
		{ &scene->step_not_storage, 0 },
		{ &scene->step_args,        2 },
		{ &scene->step_args,        (STEP_ARGS - 2) * sizeof(uint32_t) },
		{ &scene->step_args,        UINT32_MAX - 3 },
#ifdef SKR_WEBGPU
		{ binds[1].buffer,          0 },
#endif
	};
	uint32_t count = sizeof(invalid) / sizeof(invalid[0]);
	su_log(su_log_info, "scene_tex_copy: indirect dispatch: %u invalid args, expect an error for each", count);
	for (uint32_t i = 0; i < count; i++)
		skr_compute_dispatch_indirect(&scene->step_compute, NULL, binds, 2, false, &params, sizeof(params), invalid[i].args, invalid[i].offset);
}

static void _step_dispatch_round(scene_tex_copy_t* scene) {
	const skr_compute_pipeline_t* fill  = _step_pipeline(&scene->step_compute, 0);
	const skr_compute_pipeline_t* copy  = _step_pipeline(&scene->step_compute, 1);
	const skr_compute_pipeline_t* mul_5 = _step_pipeline(&scene->step_compute, 5);
	uint32_t                      round = scene->step_rounds;

	for (uint32_t i = 0; i < 2; i++) {
		skr_compute_bind_t binds[] = {
			{ .bind = scene->step_bind_input,  .buffer = &scene->step_counts  },
			{ .bind = scene->step_bind_output, .buffer = &scene->step_data[i] }};
		step_params_t params = { .count = STEP_COUNT, .add = round + i };
		skr_compute_dispatch(&scene->step_compute, fill, binds, 2, false, &params, sizeof(params), STEP_COUNT / STEP_GROUP, 1, 1);
	}

	for (uint32_t batch = 0; batch < STEP_BATCHES; batch++) {
		skr_compute_bind_t arg_binds[] = {
			{ .bind = scene->step_bind_input,  .buffer = &scene->step_counts },
			{ .bind = scene->step_bind_output, .buffer = &scene->step_args   }};
		step_params_t arg_params = { .count = STEP_ARGS, .start = (round * STEP_BATCHES + batch) * STEP_ARGS };
		skr_compute_dispatch(&scene->step_compute, copy, arg_binds, 2, false, &arg_params, offsetof(step_params_t, add), STEP_ARGS / STEP_GROUP, 1, 1);

		for (uint32_t pass = 0; pass < STEP_PASSES; pass++) {
			skr_compute_bind_t binds[] = {
				{ .bind = scene->step_bind_input,  .buffer = &scene->step_data[pass % 2]       },
				{ .bind = scene->step_bind_output, .buffer = &scene->step_data[(pass + 1) % 2] }};
			step_params_t params = { .count = STEP_COUNT, .add = _step_add(round, batch, pass) };
			if (round == 0 && batch == 0 && pass == 0) _step_dispatch_invalid(scene, binds);
			skr_compute_dispatch_indirect(&scene->step_compute, pass % 2 ? mul_5 : NULL, binds, 2, false, &params, sizeof(params), &scene->step_args, pass * 3 * sizeof(uint32_t));
		}
	}
}

// Runs the same round on the CPU to compare against
static bool _step_matches(uint32_t round, const uint32_t* const values[2]) {
	uint32_t expected[2][STEP_COUNT];
	for (uint32_t i = 0; i < STEP_COUNT; i++) {
		expected[0][i] = round;
		expected[1][i] = round + 1;
	}
	for (uint32_t batch = 0; batch < STEP_BATCHES; batch++)
		for (uint32_t pass = 0; pass < STEP_PASSES; pass++)
			for (uint32_t i = 0; i < _step_groups(round, batch, pass) * STEP_GROUP; i++)
				expected[(pass + 1) % 2][i] = expected[pass % 2][i] * (pass % 2 ? 5 : 3) + _step_add(round, batch, pass);
	return memcmp(values[0], expected[0], sizeof(expected[0])) == 0
	    && memcmp(values[1], expected[1], sizeof(expected[1])) == 0;
}

#ifdef DMA_BUF_CHECK
static bool _dma_buf_fill_matches(const skr_buffer_t* buffer) {
	int32_t fd = skr_buffer_dma_fd(buffer);
	if (fd < 0) return false;
	size_t size   = FILL_COUNT * sizeof(uint32_t);
	void*  mapped = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
	bool   ok     = false;
	if (mapped != MAP_FAILED) {
		ioctl(fd, DMA_BUF_IOCTL_SYNC, &(struct dma_buf_sync){ .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ });
		ok = _fill_matches((const uint32_t*)mapped, FILL_COUNT, 42);
		ioctl(fd, DMA_BUF_IOCTL_SYNC, &(struct dma_buf_sync){ .flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ });
		munmap(mapped, size);
	}
	close(fd);
	return ok;
}
#endif

// Save RGBA data to PPM file (simple format, no external deps)
static bool _save_ppm(const char* filename, const uint8_t* data, int32_t width, int32_t height) {
	FILE* f = fopen(filename, "wb");
	if (!f) return false;

	// PPM header (P6 = binary RGB)
	fprintf(f, "P6\n%d %d\n255\n", width, height);

	// Write RGB data (skip alpha)
	for (int32_t i = 0; i < width * height; i++) {
		fputc(data[i * 4 + 0], f);  // R
		fputc(data[i * 4 + 1], f);  // G
		fputc(data[i * 4 + 2], f);  // B
	}

	fclose(f);
	return true;
}

static scene_t* _scene_tex_copy_create(void) {
	scene_tex_copy_t* scene = calloc(1, sizeof(scene_tex_copy_t));
	if (!scene) return NULL;

	scene->base.size = sizeof(scene_tex_copy_t);
	scene->time      = 0.0f;

	// Create spheres with varying vertex resolutions and colors
	int32_t    segments[SPHERE_COUNT] = {6, 10, 16, 24, 32};
	int32_t    rings   [SPHERE_COUNT] = {4, 6,  10, 16, 24};
	skr_vec4_t colors  [SPHERE_COUNT] = {
		{1.0f, 0.2f, 0.2f, 1.0f},  // Red - low poly
		{0.2f, 1.0f, 0.2f, 1.0f},  // Green
		{0.2f, 0.2f, 1.0f, 1.0f},  // Blue
		{1.0f, 1.0f, 0.2f, 1.0f},  // Yellow
		{1.0f, 0.2f, 1.0f, 1.0f},  // Magenta - high poly
	};

	for (int32_t i = 0; i < SPHERE_COUNT; i++) {
		scene->spheres[i] = su_mesh_create_sphere(segments[i], rings[i], 0.8f, colors[i]);
	}

	// Load shaders
	scene->shader      = su_shader_load("shaders/test.hlsl.sks",  "sphere_shader");
	scene->icon_shader = su_shader_load("shaders/unlit.hlsl.sks", "icon_shader"  );

	// Create materials for each sphere
	for (int32_t i = 0; i < SPHERE_COUNT; i++) {
		skr_material_create((skr_material_info_t){
			.shader     = &scene->shader,
			.write_mask = skr_write_default,
			.depth_test = skr_compare_less,
		}, &scene->sphere_materials[i]);
	}

	// Create shared MSAA render target for icon rendering (readable for copy source)
	skr_tex_create(
		skr_tex_fmt_rgba32_srgb,
		skr_tex_flags_writeable | skr_tex_flags_readable,
		su_sampler_linear_clamp,
		(skr_vec3i_t){ICON_SIZE, ICON_SIZE, 1},
		ICON_MSAA, 1, NULL, &scene->icon_msaa);
	skr_tex_set_name(&scene->icon_msaa, "icon_msaa");

	// Create depth buffer for icon rendering
	skr_tex_create(
		skr_tex_fmt_depth16,
		skr_tex_flags_writeable,
		(skr_tex_sampler_t){0},
		(skr_vec3i_t){ICON_SIZE, ICON_SIZE, 1},
		ICON_MSAA, 1, NULL, &scene->icon_depth);
	skr_tex_set_name(&scene->icon_depth, "icon_depth");

	// Create quad mesh for displaying icons (normal towards +Z to face camera at +Z)
	scene->quad_mesh = su_mesh_create_quad(1.5f, 1.5f, (skr_vec3_t){0, 0, 1}, false, (skr_vec4_t){1, 1, 1, 1});
	skr_mesh_set_name(&scene->quad_mesh, "icon_quad");

	// Compute-filled storage buffer for the buffer readback check
	scene->fill_shader = su_shader_load("shaders/buffer_fill.hlsl.sks", "buffer_fill");
	skr_buffer_create(NULL, FILL_COUNT, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_write | skr_use_uninitialized, &scene->fill_buffer);
	skr_buffer_set_name(&scene->fill_buffer, "fill_buffer");
	skr_compute_create(&scene->fill_shader, (skr_compute_info_t){0}, &scene->fill_compute);
	scene->fill_bind = skr_compute_get_bind(&scene->fill_compute, "output");
	skr_buffer_create(NULL, PIPE_SETS * PIPE_SLICE, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_write | skr_use_uninitialized, &scene->pipe_buffer);
	skr_buffer_set_name(&scene->pipe_buffer, "pipe_buffer");

	scene->rename_shader = su_shader_load("shaders/buffer_rename.hlsl.sks", "buffer_rename");
	skr_buffer_create(&(rename_params_t){0}, 1, sizeof(rename_params_t), skr_buffer_type_constant, skr_use_dynamic, &scene->rename_params);
	skr_buffer_create(NULL, RENAME_SETS, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_write | skr_use_uninitialized, &scene->rename_output);
	skr_compute_create(&scene->rename_shader, (skr_compute_info_t){0}, &scene->rename_compute);
	skr_compute_set_buffer(&scene->rename_compute, "RenameParams", &scene->rename_params);
	skr_compute_set_buffer(&scene->rename_compute, "output",       &scene->rename_output);

	uint32_t counts[STEP_ROUNDS * STEP_BATCHES * STEP_ARGS];
	for (uint32_t i = 0; i < STEP_ROUNDS * STEP_BATCHES * STEP_PASSES; i++) {
		counts[i * 3 + 0] = _step_groups(i / (STEP_BATCHES * STEP_PASSES), (i / STEP_PASSES) % STEP_BATCHES, i % STEP_PASSES);
		counts[i * 3 + 1] = 1;
		counts[i * 3 + 2] = 1;
	}
	scene->step_shader = su_shader_load("shaders/buffer_step.hlsl.sks", "buffer_step");
	skr_compute_create(&scene->step_shader, (skr_compute_info_t){0}, &scene->step_compute);
	scene->step_bind_input  = skr_compute_get_bind(&scene->step_compute, "input");
	scene->step_bind_output = skr_compute_get_bind(&scene->step_compute, "output");
	skr_buffer_create(counts, sizeof(counts) / sizeof(counts[0]), sizeof(uint32_t), skr_buffer_type_storage, skr_use_static, &scene->step_counts);
	skr_buffer_create((uint32_t[3]){1, 1, 1}, 3, sizeof(uint32_t), skr_buffer_type_vertex, skr_use_static, &scene->step_not_storage);
	skr_buffer_create(NULL, STEP_ARGS, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_write | skr_use_uninitialized, &scene->step_args);
	for (uint32_t i = 0; i < 2; i++)
		skr_buffer_create(NULL, STEP_COUNT, sizeof(uint32_t), skr_buffer_type_storage, skr_use_compute_write | skr_use_uninitialized, &scene->step_data[i]);

	// Peeking blocks on WebGPU, which a browser refuses
#ifndef __EMSCRIPTEN__
	if (skr_buffer_create(NULL, FILL_COUNT, sizeof(uint32_t), skr_buffer_type_storage, skr_use_readback | skr_use_compute_write | skr_use_uninitialized, &scene->peek_buffer) == skr_err_success)
		skr_buffer_set_name(&scene->peek_buffer, "peek_buffer");
#endif
#ifdef DMA_BUF_CHECK
	skr_err_ export_err = skr_buffer_create(NULL, FILL_COUNT, sizeof(uint32_t), skr_buffer_type_storage, skr_use_export | skr_use_readback | skr_use_compute_write | skr_use_uninitialized, &scene->export_buffer);
	if (export_err == skr_err_success) skr_buffer_set_name(&scene->export_buffer, "export_buffer");
	else                               su_log(su_log_info, "scene_tex_copy: exported buffer skipped, unsupported here (%d)", export_err);
#endif

	uint32_t pattern[FILL_COUNT];
	for (uint32_t i = 0; i < FILL_COUNT; i++) pattern[i] = i * 2246822519u + 7u;
	skr_buffer_create(pattern, FILL_COUNT, sizeof(uint32_t), skr_buffer_type_storage, skr_use_static, &scene->static_buffer);

	su_log(su_log_info, "scene_tex_copy: Created with %d spheres", SPHERE_COUNT);

	return &scene->base;
}

static void _scene_tex_copy_destroy(scene_t* s) {
	scene_tex_copy_t* scene = (scene_tex_copy_t*)s;

	// Clean up pending readback
	if (scene->readback_pending)
		skr_tex_readback_destroy(&scene->readback);
	if (scene->buffer_readback_pending)
		skr_buffer_readback_destroy(&scene->buffer_readback);
	skr_compute_destroy(&scene->fill_compute);
	skr_buffer_destroy (&scene->fill_buffer);
	skr_buffer_destroy (&scene->peek_buffer);
	skr_buffer_destroy (&scene->export_buffer);
	skr_shader_destroy (&scene->fill_shader);

	su_log(scene->pipe_failures == 0 ? su_log_info : su_log_warning,
		"scene_tex_copy: compute pipelines: %u rounds of %d sets, %u failures", scene->pipe_rounds, PIPE_SETS, scene->pipe_failures);
	if (scene->pipe_pending)
		skr_buffer_readback_destroy(&scene->pipe_readback);
	skr_buffer_destroy(&scene->pipe_buffer);

	su_log(scene->step_failures == 0 ? su_log_info : su_log_warning,
		"scene_tex_copy: indirect dispatch: %u rounds of %d passes, %u failures", scene->step_rounds, STEP_BATCHES * STEP_PASSES, scene->step_failures);
	for (uint32_t i = 0; i < 2; i++) {
		if (scene->step_pending)
			skr_buffer_readback_destroy(&scene->step_readback[i]);
		skr_buffer_destroy(&scene->step_data[i]);
	}
	skr_buffer_destroy (&scene->step_counts);
	skr_buffer_destroy (&scene->step_args);
	skr_buffer_destroy (&scene->step_not_storage);
	skr_compute_destroy(&scene->step_compute);
	skr_shader_destroy (&scene->step_shader);

	su_log(scene->rename_failures == 0 ? su_log_info : su_log_warning,
		"scene_tex_copy: buffer rename: %u rounds of %d sets, %u failures", scene->rename_rounds, RENAME_SETS, scene->rename_failures);
	if (scene->rename_pending)
		skr_buffer_readback_destroy(&scene->rename_readback);
	if (scene->static_pending)
		skr_buffer_readback_destroy(&scene->static_readback);
	skr_buffer_destroy(&scene->static_buffer);
	skr_compute_destroy(&scene->rename_compute);
	skr_buffer_destroy (&scene->rename_params);
	skr_buffer_destroy (&scene->rename_output);
	skr_shader_destroy (&scene->rename_shader);

	// Destroy icon textures and materials
	if (scene->icons_created) {
		for (int32_t i = 0; i < SPHERE_COUNT; i++) {
			skr_tex_destroy(&scene->icons[i]);
			skr_material_destroy(&scene->icon_materials[i]);
		}
	}

	// Destroy render targets
	skr_tex_destroy(&scene->icon_msaa);
	skr_tex_destroy(&scene->icon_depth);

	// Destroy sphere materials
	for (int32_t i = 0; i < SPHERE_COUNT; i++) {
		skr_material_destroy(&scene->sphere_materials[i]);
	}

	// Destroy meshes
	for (int32_t i = 0; i < SPHERE_COUNT; i++) {
		skr_mesh_destroy(&scene->spheres[i]);
	}
	skr_mesh_destroy(&scene->quad_mesh);

	// Destroy shaders
	skr_shader_destroy(&scene->shader);
	skr_shader_destroy(&scene->icon_shader);

	free(scene);
}

static void _scene_tex_copy_update(scene_t* s, float delta_time) {
	scene_tex_copy_t* scene = (scene_tex_copy_t*)s;
	scene->time += delta_time;

	// Check if readback is complete
	if (scene->readback_pending && skr_future_check(&scene->readback.future) == skr_future_state_ready) {
		// Save to file
		if (_save_ppm("icon_readback.ppm", (const uint8_t*)scene->readback.data, ICON_SIZE, ICON_SIZE)) {
			su_log(su_log_info, "scene_tex_copy: Saved icon to icon_readback.ppm (%u bytes)", scene->readback.size);
			scene->readback_saved = true;
		} else {
			su_log(su_log_warning, "scene_tex_copy: Failed to save icon_readback.ppm");
		}

		// Clean up
		skr_tex_readback_destroy(&scene->readback);
		scene->readback_pending = false;
	}

	// Check if the buffer readback is complete, and verify the compute pattern
	if (scene->buffer_readback_pending && skr_future_check(&scene->buffer_readback.future) == skr_future_state_ready) {
		bool ok = scene->buffer_readback.size == FILL_COUNT * sizeof(uint32_t) && _fill_matches((const uint32_t*)scene->buffer_readback.data, FILL_COUNT, 42);
		su_log(ok ? su_log_info : su_log_warning, "scene_tex_copy: buffer readback %s",
			ok ? "matches the compute pattern" : "DOES NOT match the compute pattern");

		skr_buffer_readback_destroy(&scene->buffer_readback);
		scene->buffer_readback_pending = false;
		scene->buffer_readback_done    = true;
		scene->buffer_readback_ok      = ok;
	}

	if (scene->peek_pending && skr_future_check(&scene->peek_future) != skr_future_state_pending) {
		if (skr_buffer_is_valid(&scene->peek_buffer)) {
			uint32_t values[FILL_COUNT];
			skr_buffer_peek(&scene->peek_buffer, values, sizeof(values));
			bool ok = _fill_matches(values, FILL_COUNT, 42);
			su_log(ok ? su_log_info : su_log_warning, "scene_tex_copy: readback buffer peek %s", ok ? "matches the compute pattern" : "DOES NOT match the compute pattern");
		}
#ifdef DMA_BUF_CHECK
		if (skr_buffer_is_valid(&scene->export_buffer)) {
			bool ok = _dma_buf_fill_matches(&scene->export_buffer);
			su_log(ok ? su_log_info : su_log_warning, "scene_tex_copy: exported buffer's DMA-BUF %s", ok ? "matches the compute pattern" : "DOES NOT match the compute pattern");
		}
#endif
		scene->peek_pending = false;
		scene->peek_done    = true;
	}

	if (scene->static_pending && skr_future_check(&scene->static_readback.future) == skr_future_state_ready) {
		const uint32_t* values = (const uint32_t*)scene->static_readback.data;
		bool ok = scene->static_readback.size == FILL_COUNT * sizeof(uint32_t);
		for (uint32_t i = 0; ok && i < FILL_COUNT; i++)
			ok = values[i] == i * 2246822519u + 7u;
		su_log(ok ? su_log_info : su_log_warning, "scene_tex_copy: static buffer upload %s", ok ? "matches its data" : "DOES NOT match its data");
		skr_buffer_readback_destroy(&scene->static_readback);
		scene->static_pending = false;
		scene->static_done    = true;
	}

	if (scene->rename_pending && skr_future_check(&scene->rename_readback.future) == skr_future_state_ready) {
		const uint32_t* values = (const uint32_t*)scene->rename_readback.data;
		for (uint32_t i = 0; i < RENAME_SETS; i++) {
			if (values[i] == scene->rename_base + i) continue;
			if (scene->rename_failures == 0)
				su_log(su_log_warning, "scene_tex_copy: buffer rename: dispatch %u read %u, expected %u", i, values[i], scene->rename_base + i);
			scene->rename_failures++;
			break;
		}
		skr_buffer_readback_destroy(&scene->rename_readback);
		scene->rename_pending = false;
		scene->rename_rounds++;
		scene->rename_base   += RENAME_SETS;
	}

	if (scene->pipe_pending && skr_future_check(&scene->pipe_readback.future) == skr_future_state_ready) {
		const uint32_t* values = (const uint32_t*)scene->pipe_readback.data;
		for (uint32_t i = 0; i < PIPE_SETS; i++) {
			uint32_t seed = _pipe_seed(scene->pipe_rounds, i);
			if (_fill_matches(&values[i * PIPE_SLICE], PIPE_SLICE, seed)) continue;
			if (scene->pipe_failures == 0)
				su_log(su_log_warning, "scene_tex_copy: compute pipelines: round %u, dispatch %u wrote %u, expected %u", scene->pipe_rounds, i, values[i * PIPE_SLICE], seed);
			scene->pipe_failures++;
			break;
		}
		skr_buffer_readback_destroy(&scene->pipe_readback);
		scene->pipe_pending = false;
		scene->pipe_rounds++;
	}

	if (scene->step_pending
		&& skr_future_check(&scene->step_readback[0].future) == skr_future_state_ready
		&& skr_future_check(&scene->step_readback[1].future) == skr_future_state_ready) {
		const uint32_t* values[2] = { (const uint32_t*)scene->step_readback[0].data, (const uint32_t*)scene->step_readback[1].data };
		if (!_step_matches(scene->step_rounds, values)) {
			if (scene->step_failures == 0)
				su_log(su_log_warning, "scene_tex_copy: indirect dispatch: round %u DOES NOT match the CPU's values", scene->step_rounds);
			scene->step_failures++;
		}
		skr_buffer_readback_destroy(&scene->step_readback[0]);
		skr_buffer_readback_destroy(&scene->step_readback[1]);
		scene->step_pending = false;
		scene->step_rounds++;
	}
}

static void _render_sphere_to_icon(scene_tex_copy_t* scene, int32_t sphere_idx, su_system_buffer_t* ref_system_buffer) {
	// Create temporary render list for icon rendering
	skr_render_list_t icon_list;
	skr_render_list_create(&icon_list);

	// Set up camera for icon (looking at origin from Z axis)
	su_system_buffer_t icon_system = *ref_system_buffer;
	icon_system.view_count = 1;  // Single view, not stereo
	float4x4 icon_view = float4x4_lookat(
		(float3){0, 0, 2.5f},   // Camera position
		(float3){0, 0, 0},      // Look at origin
		(float3){0, 1, 0});     // Up vector
	float4x4 icon_proj = float4x4_perspective(0.8f, 1.0f, 0.1f, 100.0f);
	// Note: float4x4_perspective already includes Vulkan Y-flip

	float4x4 icon_viewproj = float4x4_mul(icon_proj, icon_view);  // projection * view
	icon_system.viewproj[0]   = icon_viewproj;
	icon_system.view[0]       = icon_view;
	icon_system.projection[0] = icon_proj;

	// Render sphere at origin, slowly rotating
	float4x4 world = float4x4_trs(
		(float3){0, 0, 0},
		float4_quat_from_euler((float3){scene->time * 0.5f, scene->time * 0.3f, 0}),
		(float3){1, 1, 1});

	skr_render_list_add(&icon_list, &scene->spheres[sphere_idx], &scene->sphere_materials[sphere_idx],
		&world, sizeof(float4x4), 1);

	// Render to MSAA target
	skr_pass_t icon_pass = {
		.color       = &scene->icon_msaa,
		.depth       = &scene->icon_depth,
		.clear       = skr_clear_all,
		.clear_color = {0.1f, 0.1f, 0.15f, 1.0f},
		.clear_depth = 1.0f,
		.viewport    = {0, 0, (float)ICON_SIZE, (float)ICON_SIZE},
		.scissor     = {0, 0, ICON_SIZE, ICON_SIZE},
	};
	skr_pass_add_draw(&icon_pass, &icon_list, &icon_system, sizeof(su_system_buffer_t));
	skr_pass_submit  (&icon_pass);

	skr_render_list_destroy(&icon_list);
}

static void _scene_tex_copy_render(scene_t* s, int32_t width, int32_t height,
                                    skr_render_list_t* ref_render_list, su_system_buffer_t* ref_system_buffer) {
	scene_tex_copy_t* scene = (scene_tex_copy_t*)s;

	// Dispatch the fill and read its result back (once only)
	if (!scene->buffer_readback_done && !scene->buffer_readback_pending) {
		_fill_dispatch(scene, &scene->fill_buffer);
		skr_err_ err = skr_buffer_readback(&scene->fill_buffer, &scene->buffer_readback);
		if (err == skr_err_success) {
			scene->buffer_readback_pending = true;
		} else {
			su_log(su_log_warning, "scene_tex_copy: skr_buffer_readback failed: %d", err);
			scene->buffer_readback_done = true;
		}
	}

	if (!scene->peek_done && !scene->peek_pending) {
		if (skr_buffer_is_valid(&scene->peek_buffer))   _fill_dispatch(scene, &scene->peek_buffer);
		if (skr_buffer_is_valid(&scene->export_buffer)) _fill_dispatch(scene, &scene->export_buffer);
		scene->peek_future  = skr_future_get(); // This frame's, still recording
		scene->peek_pending = true;
	}

	if (!scene->static_done && !scene->static_pending)
		scene->static_pending = skr_buffer_readback(&scene->static_buffer, &scene->static_readback) == skr_err_success;

	if (!scene->rename_pending) {
		for (uint32_t i = 0; i < RENAME_SETS; i++) {
			skr_buffer_set(&scene->rename_params, &(rename_params_t){ .value = scene->rename_base + i, .slot = i }, sizeof(rename_params_t));
			skr_compute_execute(&scene->rename_compute, 1, 1, 1);
		}
		scene->rename_pending = skr_buffer_readback(&scene->rename_output, &scene->rename_readback) == skr_err_success;
	}

	if (!scene->pipe_pending && scene->pipe_rounds < PIPE_ROUNDS) {
		_pipe_dispatch_round(scene);
		scene->pipe_pending = skr_buffer_readback(&scene->pipe_buffer, &scene->pipe_readback) == skr_err_success;
	}

	if (!scene->step_pending && scene->step_rounds < STEP_ROUNDS) {
		_step_dispatch_round(scene);
		bool read_0 = skr_buffer_readback(&scene->step_data[0], &scene->step_readback[0]) == skr_err_success;
		bool read_1 = skr_buffer_readback(&scene->step_data[1], &scene->step_readback[1]) == skr_err_success;
		scene->step_pending = read_0 && read_1;
	}

	// First pass: Create icon textures for each sphere (once only)
	if (!scene->icons_created) {
		for (int32_t i = 0; i < SPHERE_COUNT; i++) {
			// Render sphere to MSAA target
			_render_sphere_to_icon(scene, i, ref_system_buffer);

			// Resolve MSAA and create mipped texture
			skr_err_ err = skr_tex_create_copy(
				&scene->icon_msaa,
				skr_tex_fmt_none,
				skr_tex_flags_readable | skr_tex_flags_gen_mips,
				1,  // Resolve to 1 sample
				&scene->icons[i]);

			if (err == skr_err_success) {
				char name[64];
				snprintf(name, sizeof(name), "icon_%d", i);
				skr_tex_set_name(&scene->icons[i], name);

				// Generate mips for the resolved texture
				skr_tex_generate_mips(&scene->icons[i], NULL);

				// Create material for displaying this icon (unlit, with V-flip)
				skr_material_create((skr_material_info_t){
					.shader     = &scene->icon_shader,
					.write_mask = skr_write_default,
					.depth_test = skr_compare_less,
				}, &scene->icon_materials[i]);
				skr_material_set_tex(&scene->icon_materials[i], "tex", &scene->icons[i]);
			} else {
				su_log(su_log_warning, "scene_tex_copy: skr_tex_create_copy failed for icon %d: %d", i, err);
			}
		}

		scene->icons_created = true;
		su_log(su_log_info, "scene_tex_copy: Created %d icon textures with mips", SPHERE_COUNT);

		// Start async readback of first icon
		skr_err_ err = skr_tex_readback(&scene->icons[0], 0, 0, &scene->readback);
		if (err == skr_err_success) {
			scene->readback_pending = true;
			su_log(su_log_info, "scene_tex_copy: Started async readback of first icon");
		} else {
			su_log(su_log_warning, "scene_tex_copy: skr_tex_readback failed: %d", err);
		}
	}

	// Main pass: Display icons as quads moving towards/away from camera
	if (scene->icons_created) {
		for (int32_t i = 0; i < SPHERE_COUNT; i++) {
			// Arrange icons in a horizontal row
			float x = (i - (SPHERE_COUNT - 1) * 0.5f) * 2.0f;

			// Each icon oscillates in Z at different phases to observe mip-mapping
			// Range from z=0 (close, high detail) to z=-8 (far, lower mips)
			float phase = scene->time * 0.8f + i * 1.2f;
			float z = -16.0f + sinf(phase) * 20.0f;

			float4x4 world = float4x4_trs(
				(float3){x, 0, z},
				float4_quat_from_euler((float3){0, 0, 0}),
				(float3){1, 1, 1});

			skr_render_list_add(ref_render_list, &scene->quad_mesh, &scene->icon_materials[i],
				&world, sizeof(float4x4), 1);
		}
	}
}

static void _scene_tex_copy_render_ui(scene_t* s) {
	scene_tex_copy_t* scene = (scene_tex_copy_t*)s;

	igText("Texture Copy & Mip-Mapping Test");
	igSeparator();
	igText("Each icon is a sphere rendered to texture");
	igText("Icons move towards/away to show mip levels");
	igSeparator();

	if (scene->icons_created) {
		igTextColored((ImVec4){0.4f, 1.0f, 0.4f, 1.0f}, "%d icons created!", SPHERE_COUNT);
		igText("  Size: %dx%d", ICON_SIZE, ICON_SIZE);
		igText("  MSAA: %dx (resolved to 1x)", ICON_MSAA);
		igText("  Mips: auto-generated");
	} else {
		igTextColored((ImVec4){1.0f, 1.0f, 0.4f, 1.0f}, "Creating icons...");
	}

	igSeparator();

	if (scene->readback_pending) {
		igTextColored((ImVec4){1.0f, 1.0f, 0.4f, 1.0f}, "Readback pending...");
	} else if (scene->readback_saved) {
		igTextColored((ImVec4){0.4f, 1.0f, 0.4f, 1.0f}, "Saved: icon_readback.ppm");
	}

	if (scene->buffer_readback_pending) {
		igTextColored((ImVec4){1.0f, 1.0f, 0.4f, 1.0f}, "Buffer readback pending...");
	} else if (scene->buffer_readback_done) {
		if (scene->buffer_readback_ok) igTextColored((ImVec4){0.4f, 1.0f, 0.4f, 1.0f}, "Buffer readback: pattern verified");
		else                           igTextColored((ImVec4){1.0f, 0.4f, 0.4f, 1.0f}, "Buffer readback: FAILED");
	}

	igSeparator();
	igText("Sphere resolutions: 6, 10, 16, 24, 32 segments");
	igText("Watch the texture detail change as icons");
	igText("move closer (sharp) and farther (blurry)");
}

const scene_vtable_t scene_tex_copy_vtable = {
	.name       = "Texture Copy Test",
	.create     = _scene_tex_copy_create,
	.destroy    = _scene_tex_copy_destroy,
	.update     = _scene_tex_copy_update,
	.render     = _scene_tex_copy_render,
	.get_camera = NULL,
	.render_ui  = _scene_tex_copy_render_ui,
};
