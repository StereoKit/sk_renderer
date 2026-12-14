// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "bloom.h"
#include "tools/scene_util.h"

#include <stdio.h>

typedef struct {
	float uv_bounds[4];
	float curve[4];
	float src_texel_size[2];
	float _pad[2];
} bloom_down_params_t;

typedef struct {
	float tap_offset[2];
	float scatter;
	float _pad;
} bloom_up_params_t;

typedef struct {
	float uv_scale[2];
	float uv_clamp[2];
	float tap_offset[2];
	float scatter;
	float bloom_strength;
} bloom_composite_params_t;

_Static_assert(sizeof(bloom_down_params_t)      == 48, "bloom_down_params_t must match bloom_downsample.hlsl $Global");
_Static_assert(sizeof(bloom_up_params_t)        == 16, "bloom_up_params_t must match bloom_upsample.hlsl $Global");
_Static_assert(sizeof(bloom_composite_params_t) == 32, "bloom_composite_params_t must match bloom_composite.hlsl $Global");

static void _bloom_ensure_targets(bloom_t* ref_bloom, int32_t width, int32_t height) {
	if (ref_bloom->width == width && ref_bloom->height == height && ref_bloom->mip_count > 0) return;

	bloom_free_targets(ref_bloom);

	int32_t count = 0;
	int32_t w     = width  / 2;
	int32_t h     = height / 2;
	if (w < 1) w = 1;
	if (h < 1) h = 1;
	for (int32_t i = 0; i < ref_bloom->max_mips; i++) {
		count++;
		if (w <= 2 && h <= 2) break;
		w = w > 1 ? w / 2 : 1;
		h = h > 1 ? h / 2 : 1;
	}

	skr_tex_sampler_t linear_clamp = { .sample = skr_tex_sample_linear, .address = skr_tex_address_clamp };
	// Color attachment only (no compute bit) so GPUs keep hardware DCC/UBWC compression enabled
	skr_tex_flags_    flags        = skr_tex_flags_readable | skr_tex_flags_writeable;

	w = width  / 2;
	h = height / 2;
	if (w < 1) w = 1;
	if (h < 1) h = 1;
	for (int32_t i = 0; i < count; i++) {
		char name[32];
		skr_tex_create(ref_bloom->mip_format, flags, linear_clamp, (skr_vec3i_t){w, h, 1}, 1, 1, NULL, &ref_bloom->down_mips[i]);
		snprintf(name, sizeof(name), "bloom_down_%d", i);
		skr_tex_set_name(&ref_bloom->down_mips[i], name);

		// Mip 0 upsample is fused into composite, and the smallest mip feeds directly
		if (i > 0 && i < count - 1) {
			skr_tex_create(ref_bloom->mip_format, flags, linear_clamp, (skr_vec3i_t){w, h, 1}, 1, 1, NULL, &ref_bloom->up_mips[i]);
			snprintf(name, sizeof(name), "bloom_up_%d", i);
			skr_tex_set_name(&ref_bloom->up_mips[i], name);
		}

		w = w > 1 ? w / 2 : 1;
		h = h > 1 ? h / 2 : 1;
	}

	ref_bloom->mip_count = count;
	ref_bloom->width     = width;
	ref_bloom->height    = height;
}

bool bloom_create(int32_t max_mips, bloom_t* out_bloom) {
	if (!out_bloom) return false;
	*out_bloom = (bloom_t){0};

	if (max_mips < 1)              max_mips = 1;
	if (max_mips > BLOOM_MAX_MIPS) max_mips = BLOOM_MAX_MIPS;
	out_bloom->max_mips = max_mips;

	// Prefer 32-bit float RGB to halve bandwidth and VRAM; fall back to rgba64f if unsupported
	out_bloom->mip_format = skr_tex_fmt_is_supported(skr_tex_fmt_rg11b10uf, skr_tex_flags_readable | skr_tex_flags_writeable, 1)
		? skr_tex_fmt_rg11b10uf
		: skr_tex_fmt_rgba64f;

	out_bloom->downsample_shader = su_shader_load("shaders/bloom_downsample.hlsl.sks", "bloom_downsample");
	out_bloom->upsample_shader   = su_shader_load("shaders/bloom_upsample.hlsl.sks",   "bloom_upsample");
	out_bloom->composite_shader  = su_shader_load("shaders/bloom_composite.hlsl.sks",  "bloom_composite");

	if (!skr_shader_is_valid(&out_bloom->downsample_shader) ||
	    !skr_shader_is_valid(&out_bloom->upsample_shader)   ||
	    !skr_shader_is_valid(&out_bloom->composite_shader)) {
		bloom_destroy(out_bloom);
		return false;
	}

	skr_spec_constant_t first_pass_spec = { .name = "FIRST_PASS", .value = 1.0 };
	skr_material_create((skr_material_info_t){
		.shader              = &out_bloom->downsample_shader,
		.depth_test          = skr_compare_always,
		.spec_constants      = &first_pass_spec,
		.spec_constant_count = 1,
	}, &out_bloom->downsample_first_mat);
	skr_material_create((skr_material_info_t){
		.shader     = &out_bloom->downsample_shader,
		.depth_test = skr_compare_always,
	}, &out_bloom->downsample_mat);
	skr_material_create((skr_material_info_t){
		.shader     = &out_bloom->upsample_shader,
		.depth_test = skr_compare_always,
	}, &out_bloom->upsample_mat);
	skr_material_create((skr_material_info_t){
		.shader     = &out_bloom->composite_shader,
		.depth_test = skr_compare_always,
	}, &out_bloom->composite_mat);

	if (!bloom_is_valid(out_bloom)) {
		bloom_destroy(out_bloom);
		return false;
	}
	return true;
}

bool bloom_is_valid(const bloom_t* bloom) {
	return bloom
		&& skr_material_is_valid(&bloom->downsample_first_mat)
		&& skr_material_is_valid(&bloom->downsample_mat)
		&& skr_material_is_valid(&bloom->upsample_mat)
		&& skr_material_is_valid(&bloom->composite_mat);
}

void bloom_free_targets(bloom_t* ref_bloom) {
	if (!ref_bloom) return;
	for (int32_t i = 0; i < BLOOM_MAX_MIPS; i++)     skr_tex_destroy(&ref_bloom->down_mips[i]);
	for (int32_t i = 0; i < BLOOM_MAX_MIPS - 1; i++) skr_tex_destroy(&ref_bloom->up_mips[i]);
	ref_bloom->mip_count = 0;
	ref_bloom->width     = 0;
	ref_bloom->height    = 0;
}

void bloom_destroy(bloom_t* ref_bloom) {
	if (!ref_bloom) return;
	bloom_free_targets(ref_bloom);
	skr_material_destroy(&ref_bloom->downsample_first_mat);
	skr_material_destroy(&ref_bloom->downsample_mat);
	skr_material_destroy(&ref_bloom->upsample_mat);
	skr_material_destroy(&ref_bloom->composite_mat);
	skr_shader_destroy  (&ref_bloom->downsample_shader);
	skr_shader_destroy  (&ref_bloom->upsample_shader);
	skr_shader_destroy  (&ref_bloom->composite_shader);
	*ref_bloom = (bloom_t){0};
}

void bloom_apply(bloom_t* ref_bloom, skr_tex_t* scene_color, skr_tex_t* target, skr_vec2i_t view_size, bloom_settings_t settings) {
	if (!bloom_is_valid(ref_bloom) || !scene_color || !target) return;

	skr_vec3i_t src_size = skr_tex_get_size(scene_color);
	if (src_size.x < 1 || src_size.y < 1 || view_size.x < 1 || view_size.y < 1) return;

	_bloom_ensure_targets(ref_bloom, src_size.x, src_size.y);

	skr_gpu_scope_begin("Bloom");

	float scene_uv_scale[2] = { (float)view_size.x / (float)src_size.x, (float)view_size.y / (float)src_size.y };
	float scene_uv_clamp[2] = { ((float)view_size.x - 0.5f) / (float)src_size.x, ((float)view_size.y - 0.5f) / (float)src_size.y };
	float knee              = settings.threshold * settings.soft_knee + 1e-5f;

	// Downsample pyramid
	for (int32_t i = 0; i < ref_bloom->mip_count; i++) {
		skr_tex_t*      src = (i == 0) ? scene_color : &ref_bloom->down_mips[i - 1];
		skr_tex_t*      dst = &ref_bloom->down_mips[i];
		skr_material_t* mat = (i == 0) ? &ref_bloom->downsample_first_mat : &ref_bloom->downsample_mat;
		skr_vec3i_t     ssz = skr_tex_get_size(src);

		bloom_down_params_t params = {
			.uv_bounds      = { scene_uv_scale[0], scene_uv_scale[1], scene_uv_clamp[0], scene_uv_clamp[1] },
			.curve          = { settings.threshold, settings.threshold - knee, 2.0f * knee, 0.25f / knee },
			.src_texel_size = { 1.0f / (float)ssz.x, 1.0f / (float)ssz.y },
		};
		skr_material_set_params(mat, &params, sizeof(params));
		skr_material_set_tex   (mat, "source_tex", src);
		skr_renderer_blit      (mat, dst, (skr_recti_t){0, 0, 0, 0});
	}

	// Progressive 4-tap tent upsample down to mip 1 (mip 0 is fused into composite)
	const float tent_scale = 0.70710678f * settings.radius;
	for (int32_t i = ref_bloom->mip_count - 2; i >= 1; i--) {
		skr_tex_t*  high = &ref_bloom->down_mips[i];
		skr_tex_t*  low  = (i == ref_bloom->mip_count - 2) ? &ref_bloom->down_mips[i + 1] : &ref_bloom->up_mips[i + 1];
		skr_tex_t*  dst  = &ref_bloom->up_mips[i];
		skr_vec3i_t lsz  = skr_tex_get_size(low);

		bloom_up_params_t params = {
			.tap_offset = { tent_scale / (float)lsz.x, tent_scale / (float)lsz.y },
			.scatter    = settings.scatter,
		};
		skr_material_set_params(&ref_bloom->upsample_mat, &params, sizeof(params));
		skr_material_set_tex   (&ref_bloom->upsample_mat, "high_tex", high);
		skr_material_set_tex   (&ref_bloom->upsample_mat, "low_tex",  low);
		skr_renderer_blit      (&ref_bloom->upsample_mat, dst, (skr_recti_t){0, 0, 0, 0});
	}

	// Full-target bounds use DONT_CARE to avoid loading an odd-sized swapchain before overwriting it
	skr_vec3i_t dst_size   = skr_tex_get_size(target);
	bool        full_cover = (view_size.x >= dst_size.x - 1) && (view_size.y >= dst_size.y - 1);
	skr_recti_t blit_rect  = full_cover ? (skr_recti_t){0, 0, 0, 0} : (skr_recti_t){0, 0, view_size.x, view_size.y};

	skr_tex_t*  high_tex = &ref_bloom->down_mips[0];
	skr_tex_t*  low_tex  = (ref_bloom->mip_count >= 3) ? &ref_bloom->up_mips[1]
	                     : (ref_bloom->mip_count == 2) ? &ref_bloom->down_mips[1]
	                     :                               &ref_bloom->down_mips[0];
	skr_vec3i_t lsz      = skr_tex_get_size(low_tex);
	bloom_composite_params_t comp_params = {
		.uv_scale       = { scene_uv_scale[0], scene_uv_scale[1] },
		.uv_clamp       = { scene_uv_clamp[0], scene_uv_clamp[1] },
		.tap_offset     = { tent_scale / (float)lsz.x, tent_scale / (float)lsz.y },
		.scatter        = (ref_bloom->mip_count > 1) ? settings.scatter : 0.0f,
		.bloom_strength = settings.strength,
	};
	skr_material_set_params(&ref_bloom->composite_mat, &comp_params, sizeof(comp_params));
	skr_material_set_tex   (&ref_bloom->composite_mat, "scene_tex", scene_color);
	skr_material_set_tex   (&ref_bloom->composite_mat, "high_tex",  high_tex);
	skr_material_set_tex   (&ref_bloom->composite_mat, "low_tex",   low_tex);
	skr_renderer_blit      (&ref_bloom->composite_mat, target, blit_rect);

	skr_gpu_scope_end();
}
