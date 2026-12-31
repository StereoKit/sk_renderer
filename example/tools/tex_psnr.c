// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) 2026 Qualcomm Technologies, Inc.

#include "tex_psnr.h"
#include "scene_util.h"

#include <math.h>
#include <stdlib.h>

typedef struct {
	skr_shader_t  shader;
	skr_compute_t compute;
	bool          initialized;
} tex_psnr_state_t;

// Matches the loose uniforms in tex_psnr.hlsl
typedef struct {
	uint32_t image_width;
	uint32_t image_height;
	uint32_t groups_x;
} tex_psnr_params_t;

static tex_psnr_state_t g_psnr = {0};

void tex_psnr_init(void) {
	if (g_psnr.initialized) return;

	g_psnr.shader = su_shader_load("shaders/tex_psnr.hlsl.sks", "tex_psnr");
	if (skr_shader_is_valid(&g_psnr.shader))
		skr_compute_create(&g_psnr.shader, (skr_compute_info_t){0}, &g_psnr.compute);
	g_psnr.initialized = true;
}

void tex_psnr_shutdown(void) {
	if (skr_compute_is_valid(&g_psnr.compute)) skr_compute_destroy(&g_psnr.compute);
	if (skr_shader_is_valid (&g_psnr.shader))  skr_shader_destroy (&g_psnr.shader);
	g_psnr = (tex_psnr_state_t){0};
}

double tex_psnr(const skr_tex_t* reference, const skr_tex_t* compressed) {
	if (!g_psnr.initialized || !skr_compute_is_valid(&g_psnr.compute)) return -1.0;
	if (!skr_tex_is_valid(reference) || !skr_tex_is_valid(compressed)) return -1.0;

	skr_vec3i_t size = skr_tex_get_size(reference);
	skr_vec3i_t csz  = skr_tex_get_size(compressed);
	if (size.x != csz.x || size.y != csz.y) return -1.0;

	uint32_t groups_x = ((uint32_t)size.x + 7) / 8;
	uint32_t groups_y = ((uint32_t)size.y + 7) / 8;
	uint32_t groups   = groups_x * groups_y;

	skr_buffer_t partials;
	if (skr_buffer_create(NULL, groups, sizeof(float),
			skr_buffer_type_storage,
			(skr_use_)(skr_use_readback | skr_use_compute_readwrite | skr_use_uninitialized),
			&partials) != skr_err_success) {
		return -1.0;
	}
	skr_buffer_set_name(&partials, "tex_psnr_partials");

	// Same begin/flush/end sandwich as the compression readback path — works
	// both inside and outside an open frame (see compress/tex_compress.c).
	skr_cmd_begin();

	skr_compute_bind_t binds[] = {
		{ .bind = skr_compute_get_bind(&g_psnr.compute, "tex_ref"),     .tex    = (skr_tex_t*)reference  },
		{ .bind = skr_compute_get_bind(&g_psnr.compute, "tex_cmp"),     .tex    = (skr_tex_t*)compressed },
		{ .bind = skr_compute_get_bind(&g_psnr.compute, "partial_sse"), .buffer = &partials              },
	};
	tex_psnr_params_t params = {
		.image_width  = (uint32_t)size.x,
		.image_height = (uint32_t)size.y,
		.groups_x     = groups_x,
	};
	skr_compute_dispatch(&g_psnr.compute, NULL, binds, 3, false, &params, sizeof(params), groups_x, groups_y, 1);

	skr_future_t f = skr_cmd_flush();
	skr_future_wait(&f);
	skr_cmd_end();

	float* sums = (float*)malloc(groups * sizeof(float));
	if (!sums) {
		skr_buffer_destroy(&partials);
		return -1.0;
	}
	skr_buffer_peek(&partials, sums, groups * sizeof(float));
	skr_buffer_destroy(&partials);

	double sse = 0.0;
	for (uint32_t i = 0; i < groups; i++)
		sse += sums[i];
	free(sums);

	double mse = sse / ((double)size.x * size.y * 3.0);
	return mse > 0.0 ? 10.0 * log10(255.0 * 255.0 / mse) : INFINITY;
}
