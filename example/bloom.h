// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#pragma once

#include <sk_renderer.h>

#define BLOOM_MAX_MIPS 7

typedef struct bloom_settings_t {
	float strength;   // Additive composite scale
	float threshold;  // Brightness threshold before bloom
	float soft_knee;  // Soft threshold transition width (0..1)
	float radius;     // Upsample tent filter spread in texels
	float scatter;    // Progressive upsample mip blend (0..1)
} bloom_settings_t;

typedef struct bloom_t {
	skr_tex_t      down_mips[BLOOM_MAX_MIPS];
	skr_tex_t      up_mips  [BLOOM_MAX_MIPS - 1];
	skr_shader_t   downsample_shader;
	skr_shader_t   upsample_shader;
	skr_shader_t   composite_shader;
	skr_material_t downsample_first_mat;
	skr_material_t downsample_mat;
	skr_material_t upsample_mat;
	skr_material_t composite_mat;
	skr_tex_fmt_   mip_format;
	int32_t        mip_count;
	int32_t        max_mips;
	int32_t        width;
	int32_t        height;
} bloom_t;

bool bloom_create       (int32_t max_mips, bloom_t* out_bloom);
bool bloom_is_valid     (const bloom_t* bloom);
void bloom_destroy      (bloom_t* ref_bloom);
void bloom_free_targets (bloom_t* ref_bloom);
void bloom_apply        (bloom_t* ref_bloom, skr_tex_t* scene_color, skr_tex_t* target, skr_vec2i_t view_size, bloom_settings_t settings);
