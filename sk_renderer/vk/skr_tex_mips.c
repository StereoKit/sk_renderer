// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

// Mip generation: blit, compute and render paths, and their materials

#include "sk_renderer.h"
#include "_sk_renderer.h"

#include "skr_vulkan.h"
#include "skr_conversions.h"
#include "skr_pipeline.h"
#include "skr_scratch.h"

#include <stdio.h>
#include <string.h>
#include <threads.h>

static void _skr_tex_generate_mips_blit   (skr_tex_t* tex, int32_t mip_levels, VkFilter filter_mode);
static void _skr_tex_generate_mips_render (VkDevice  device,    skr_tex_t* tex, int32_t mip_levels, const skr_shader_t* fragment_shader);
static bool _skr_tex_generate_mips_compute(VkDevice  device,    skr_tex_t* tex, int32_t mip_levels, const skr_shader_t* shader);

void skr_tex_generate_mips(skr_tex_t* ref_tex, const skr_shader_t* opt_filter_shader) {
	if (!skr_tex_is_valid(ref_tex)) {
		skr_log(skr_log_warning, "Cannot generate mipmaps for invalid texture");
		return;
	}

	// Use the actual mip count the VkImage was created with, not the
	// theoretical max from dimensions, to avoid accessing non-existent levels.
	int32_t mip_levels = ref_tex->mip_levels;

	if (mip_levels <= 1) {
		return;
	}

	// Caller-supplied shader: a compute stage plus storage usage plus
	// format-Unknown storage support runs the chain as dispatches, writing
	// each mip in place with no render passes, scratch, or copy-backs. The
	// pixel stage is the fallback for everything else.
	if (opt_filter_shader != NULL) {
		if (opt_filter_shader->compute_stage.shader != VK_NULL_HANDLE &&
		    (ref_tex->flags & skr_tex_flags_compute) != 0             &&
		    _skr_vk.has_storage_without_format                        &&
		    _skr_tex_generate_mips_compute(_skr_vk.device, ref_tex, mip_levels, opt_filter_shader)) {
			return;
		}
		// The render path draws 2D slices, so it can't filter across depth
		if (opt_filter_shader->pixel_stage.shader != VK_NULL_HANDLE && !(ref_tex->flags & skr_tex_flags_3d)) {
			_skr_tex_generate_mips_render(_skr_vk.device, ref_tex, mip_levels, opt_filter_shader);
			return;
		}
		skr_log(skr_log_critical, "Mip filter shader has no stage usable with this texture; leaving mips ungenerated");
		return;
	}

	// No shader: prefer the blit path when the format supports it (fast and
	// driver-native). Otherwise fall back to a render pass with a built-in
	// mipgen shader — needed for formats like B10G11R11_UFLOAT_PACK32 on
	// Mesa llvmpipe, which advertise COLOR_ATTACHMENT but not BLIT.
	VkFormat           vk_format = skr_tex_fmt_to_native(ref_tex->format);
	VkFormatProperties props;
	vkGetPhysicalDeviceFormatProperties(_skr_vk.physical_device, vk_format, &props);
	VkFormatFeatureFlags feats = props.optimalTilingFeatures;

	bool has_blit  = (feats & VK_FORMAT_FEATURE_BLIT_SRC_BIT)
	              && (feats & VK_FORMAT_FEATURE_BLIT_DST_BIT);
	bool has_color = (feats & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;

	if (has_blit) {
		VkFilter filter_mode = (feats & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
			? VK_FILTER_LINEAR
			: VK_FILTER_NEAREST;
		_skr_tex_generate_mips_blit(ref_tex, mip_levels, filter_mode);
		return;
	}

	// Layered non-cubemap (texture arrays) has no built-in shader variant;
	// fall through to safe-transition. Cubemap and 2D have built-ins created
	// at init time.
	if (has_color) {
		const skr_shader_t* builtin =
			(ref_tex->flags & skr_tex_flags_cubemap)                              ? &_skr_vk.builtin_mipgen_cube :
			(ref_tex->layer_count > 1 || (ref_tex->flags & skr_tex_flags_3d))    ? NULL                         :
			                                                                        &_skr_vk.builtin_mipgen_2d;
		if (builtin && skr_shader_is_valid(builtin)) {
			_skr_tex_generate_mips_render(_skr_vk.device, ref_tex, mip_levels, builtin);
			return;
		}
	}

	// Format supports neither path (or layered non-cubemap with no built-in):
	// leave the texture in a samplable layout so the caller's subsequent
	// sampling doesn't trip layout-mismatch validation errors.
	skr_log(skr_log_critical,
		"Texture format doesn't support blit or color-attachment mipgen (skr_tex_fmt=%d, VkFormat=%d); pass a custom shader to skr_tex_generate_mips",
		(int)ref_tex->format, (int)vk_format);
}

// Caller (skr_tex_generate_mips) has already verified the format supports
// BLIT_SRC/BLIT_DST and picked filter_mode based on SAMPLED_IMAGE_FILTER_LINEAR.
static VkImageMemoryBarrier _skr_mip_barrier(const skr_tex_t* tex, uint32_t base_mip, uint32_t mip_count, VkImageLayout old_layout, VkImageLayout new_layout, VkAccessFlags src_access, VkAccessFlags dst_access) {
	return (VkImageMemoryBarrier){
		.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask       = src_access,
		.dstAccessMask       = dst_access,
		.oldLayout           = old_layout,
		.newLayout           = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image               = tex->image,
		.subresourceRange    = { tex->aspect_mask, base_mip, mip_count, 0, tex->layer_count },
	};
}

// One barrier per level: every level is staged up front, so each blit only
// waits on the one before it
static void _skr_tex_generate_mips_blit(skr_tex_t* ref_tex, int32_t mip_levels, VkFilter filter_mode) {
	_skr_cmd_ctx_t ctx   = _skr_cmd_acquire();
	VkImageLayout  entry = _skr_tex_take_entry(ref_tex);
	uint32_t       last  = (uint32_t)mip_levels - 1;

	// The levels being overwritten share mip 0's source scope, so they also wait for earlier reads
	VkImageMemoryBarrier begin[2] = {
		_skr_mip_barrier(ref_tex, 0, 1,    entry,                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, _skr_layout_access_flags(entry), VK_ACCESS_TRANSFER_READ_BIT),
		_skr_mip_barrier(ref_tex, 1, last, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,                              VK_ACCESS_TRANSFER_WRITE_BIT),
	};
	vkCmdPipelineBarrier(ctx.cmd, _skr_tex_src_stage(ref_tex, entry), VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, begin);

	int32_t mip_width  = ref_tex->size.x;
	int32_t mip_height = ref_tex->size.y;
	int32_t mip_depth  = ref_tex->size.z;
	for (uint32_t i = 1; i <= last; i++) {
		int32_t next_width  = mip_width  > 1 ? mip_width  / 2 : 1;
		int32_t next_height = mip_height > 1 ? mip_height / 2 : 1;
		int32_t next_depth  = mip_depth  > 1 ? mip_depth  / 2 : 1;

		VkImageBlit blit = {
			.srcSubresource = { ref_tex->aspect_mask, i - 1, 0, ref_tex->layer_count },
			.srcOffsets[1]  = { mip_width, mip_height, mip_depth },
			.dstSubresource = { ref_tex->aspect_mask, i,     0, ref_tex->layer_count },
			.dstOffsets[1]  = { next_width, next_height, next_depth },
		};
		vkCmdBlitImage(ctx.cmd,
			ref_tex->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			ref_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &blit, filter_mode);

		if (i < last) {
			VkImageMemoryBarrier to_src = _skr_mip_barrier(ref_tex, i, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to_src);
		}
		mip_width  = next_width;
		mip_height = next_height;
		mip_depth  = next_depth;
	}

	// The last level was only written, so it goes to rest straight from DST
	VkPipelineStageFlags rest_stage;
	VkAccessFlags        rest_access;
	_skr_rest_scope(ref_tex->rest_layout, &rest_stage, &rest_access);
	VkImageMemoryBarrier end[2] = {
		_skr_mip_barrier(ref_tex, 0,    last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ref_tex->rest_layout, VK_ACCESS_TRANSFER_READ_BIT,  rest_access),
		_skr_mip_barrier(ref_tex, last, 1,    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ref_tex->rest_layout, VK_ACCESS_TRANSFER_WRITE_BIT, rest_access),
	};
	vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, rest_stage, 0, 0, NULL, 0, NULL, 2, end);

	_skr_cmd_release(ctx.cmd);
}

///////////////////////////////////////////////////////////////////////////////
// Mipgen materials
///////////////////////////////////////////////////////////////////////////////

// Each filter shader's mipgen material, owned by the renderer for the
// shader's lifetime. A per-call material would drop the pipeline slot's last
// reference on destroy, tearing down the compiled PSOs and recompiling them
// on the next call. Sharing is thread-safe because mipgen never routes
// per-mip parameters through the material; they stage via
// _skr_shader_param_write into per-call buffers.
#define _SKR_MIPGEN_MATERIAL_MAX 8

typedef struct _skr_mipgen_material_t {
	const skr_shader_t* shader;
	skr_material_t      material;
	VkPipeline          compute_pipeline; // lazily built for the compute path
} _skr_mipgen_material_t;

static _skr_mipgen_material_t _skr_mipgen_materials[_SKR_MIPGEN_MATERIAL_MAX];
static mtx_t                  _skr_mipgen_material_mutex;

void _skr_mipgen_materials_init(void) {
	mtx_init(&_skr_mipgen_material_mutex, mtx_plain);
}

void _skr_mipgen_materials_shutdown(void) {
	for (int32_t i = 0; i < _SKR_MIPGEN_MATERIAL_MAX; i++) {
		if (_skr_mipgen_materials[i].shader != NULL) {
			if (_skr_mipgen_materials[i].compute_pipeline != VK_NULL_HANDLE)
				_skr_destroy_shared_pipeline(_skr_mipgen_materials[i].compute_pipeline);
			skr_material_destroy(&_skr_mipgen_materials[i].material);
		}
		_skr_mipgen_materials[i] = (_skr_mipgen_material_t){0};
	}
	mtx_destroy(&_skr_mipgen_material_mutex);
}

// Returns the shader's mipgen material, creating it on first use. NULL when
// the table is full; entries otherwise live until their shader is destroyed,
// so the returned pointer stays valid for the caller's whole generation.
static skr_material_t* _skr_mipgen_material_get(const skr_shader_t* shader, skr_material_info_t info) {
	mtx_lock(&_skr_mipgen_material_mutex);
	skr_material_t* result    = NULL;
	int32_t         free_slot = -1;
	for (int32_t i = 0; i < _SKR_MIPGEN_MATERIAL_MAX; i++) {
		if (_skr_mipgen_materials[i].shader == shader) { result = &_skr_mipgen_materials[i].material; break; }
		if (_skr_mipgen_materials[i].shader == NULL && free_slot == -1) free_slot = i;
	}
	if (result == NULL && free_slot != -1) {
		skr_material_t material;
		skr_material_create(info, &material);
		if (skr_material_is_valid(&material)) {
			_skr_mipgen_materials[free_slot].shader   = shader;
			_skr_mipgen_materials[free_slot].material = material;
			result = &_skr_mipgen_materials[free_slot].material;
		}
	}
	mtx_unlock(&_skr_mipgen_material_mutex);
	return result;
}

// A destroyed shader's material must not keep a pipeline slot keyed on freed
// shader data alive; skr_shader_destroy calls this for every shader.
void _skr_mipgen_material_release(const skr_shader_t* shader) {
	mtx_lock(&_skr_mipgen_material_mutex);
	for (int32_t i = 0; i < _SKR_MIPGEN_MATERIAL_MAX; i++) {
		if (_skr_mipgen_materials[i].shader == shader) {
			if (_skr_mipgen_materials[i].compute_pipeline != VK_NULL_HANDLE)
				_skr_destroy_shared_pipeline(_skr_mipgen_materials[i].compute_pipeline);
			skr_material_destroy(&_skr_mipgen_materials[i].material);
			_skr_mipgen_materials[i] = (_skr_mipgen_material_t){0};
			break;
		}
	}
	mtx_unlock(&_skr_mipgen_material_mutex);
}

// The compute path's pipeline for a cached mipgen material, built on first
// use with the material slot's own layout so both paths share descriptors.
// The layout is passed in rather than fetched here: fetching would need the
// pipeline lock, which _skr_mipgen_material_get acquires in the opposite
// order of this function's own mutex.
static VkPipeline _skr_mipgen_compute_pipeline_get(const skr_shader_t* shader, VkPipelineLayout layout) {
	mtx_lock(&_skr_mipgen_material_mutex);
	VkPipeline result = VK_NULL_HANDLE;
	for (int32_t i = 0; i < _SKR_MIPGEN_MATERIAL_MAX; i++) {
		if (_skr_mipgen_materials[i].shader != shader) continue;

		if (_skr_mipgen_materials[i].compute_pipeline == VK_NULL_HANDLE) {
			uint32_t spec_values[SKR_MAX_SPEC_CONSTANTS];
			_skr_shader_resolve_spec_constants(&shader->meta, NULL, 0, spec_values);
			VkSpecializationMapEntry    spec_entries[SKR_MAX_SPEC_CONSTANTS];
			VkSpecializationInfo        spec_info;
			const VkSpecializationInfo* spec = _skr_shader_make_spec_info(&shader->meta, spec_values, spec_entries, &spec_info);

			VkComputePipelineCreateInfo pipeline_info = {
				.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
				.stage  = (VkPipelineShaderStageCreateInfo){
					.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
					.stage               = VK_SHADER_STAGE_COMPUTE_BIT,
					.module              = shader->compute_stage.shader,
					.pName               = "cs",
					.pSpecializationInfo = spec,
				},
				.layout = layout,
			};
			VkResult vr = vkCreateComputePipelines(_skr_vk.device, _skr_vk.pipeline_cache, 1, &pipeline_info, NULL, &_skr_mipgen_materials[i].compute_pipeline);
			if (vr != VK_SUCCESS) {
				SKR_VK_CHECK_NRET(vr, "vkCreateComputePipelines (mipgen)");
				_skr_mipgen_materials[i].compute_pipeline = VK_NULL_HANDLE;
			}
		}
		result = _skr_mipgen_materials[i].compute_pipeline;
		break;
	}
	mtx_unlock(&_skr_mipgen_material_mutex);
	return result;
}

// Builds the per-mip parameter buffer both mipgen paths bind at aligned
// offsets: one $Global block per destination mip, seeded with the material's
// defaults. Staging never touches the shared material, so concurrent
// generations are safe. Returns the aligned stride, 0 when the shader has no
// parameters.
static uint32_t _skr_mipgen_build_params(const skr_material_t* material, const skr_shader_t* shader, const skr_tex_t* ref_tex, int32_t mip_levels, skr_buffer_t* out_buffer) {
	*out_buffer = (skr_buffer_t){0};
	if (material->param_buffer_size == 0) return 0;

	// Align stride to minUniformBufferOffsetAlignment for descriptor offsets
	uint32_t align          = _skr_vk.min_ubo_offset_align;
	uint32_t aligned_stride = (material->param_buffer_size + align - 1) & ~(align - 1);
	int32_t  num_mips       = mip_levels - 1;
	uint8_t* all_params     = _skr_calloc(num_mips, aligned_stride);

	const sksc_shader_meta_t* shader_meta = &shader->meta;
	for (int32_t mip = 1; mip < mip_levels; mip++) {
		skr_vec3i_t dst_dims = skr_tex_calc_mip_dimensions(ref_tex->size, mip);
		skr_vec3i_t src_dims = skr_tex_calc_mip_dimensions(ref_tex->size, mip - 1);

		skr_vec2i_t src_size = {src_dims.x, src_dims.y};
		skr_vec2i_t dst_size = {dst_dims.x, dst_dims.y};
		uint32_t    src_mip  = mip - 1;

		uint8_t* params = all_params + (mip - 1) * aligned_stride;
		memcpy(params, material->param_buffer, material->param_buffer_size);
		_skr_shader_param_write(shader_meta, params, material->param_buffer_size, "src_size",      sksc_shader_var_uint, 2, &src_size);
		_skr_shader_param_write(shader_meta, params, material->param_buffer_size, "dst_size",      sksc_shader_var_uint, 2, &dst_size);
		_skr_shader_param_write(shader_meta, params, material->param_buffer_size, "src_mip_level", sksc_shader_var_uint, 1, &src_mip);
		_skr_shader_param_write(shader_meta, params, material->param_buffer_size, "mip_max",       sksc_shader_var_uint, 1, &mip_levels);
	}

	skr_buffer_create(all_params, num_mips, aligned_stride, skr_buffer_type_constant, skr_use_static, out_buffer);
	_skr_free(all_params);
	return aligned_stride;
}

///////////////////////////////////////////////////////////////////////////////

// Compute path: each mip is one dispatch writing the destination in place
// through a storage view, so there are no render passes, no scratch texture,
// and no copy-backs; the only cost between mips is a single-subresource
// compute barrier. Returns false when it can't run (no cached material slot,
// pipeline failure), letting the caller fall back to the render path.
static bool _skr_tex_generate_mips_compute(VkDevice device, skr_tex_t* ref_tex, int32_t mip_levels, const skr_shader_t* shader) {
	skr_bind_t bind_source = skr_shader_get_bind(shader, "src_tex");
	skr_bind_t bind_dst    = skr_shader_get_bind(shader, "dst_tex");
	if ((bind_source.stage_bits & skr_stage_compute) == 0 ||
	    (bind_dst   .stage_bits & skr_stage_compute) == 0) {
		skr_log(skr_log_warning, "Compute mip shader needs compute-stage 'src_tex' and 'dst_tex' bindings");
		return false;
	}

	skr_material_info_t mat_info = {
		.shader      = shader,
		.depth_test  = skr_compare_always,
		.write_mask  = skr_write_rgba,
	};
	// Compute needs a cached slot to hold its pipeline; a full table falls
	// back to the render path rather than rebuilding the pipeline per call.
	skr_material_t* material = _skr_mipgen_material_get(shader, mat_info);
	if (material == NULL || !skr_material_is_valid(material)) return false;

	_skr_pipeline_lock();
	VkPipelineLayout      layout      = _skr_pipeline_get_layout           (material->pipeline_material_idx);
	_skr_desc_layout_t    desc_layout = _skr_pipeline_get_descriptor_layout(material->pipeline_material_idx);
	_skr_pipeline_unlock();

	VkPipeline pipeline = _skr_mipgen_compute_pipeline_get(shader, layout);
	if (pipeline == VK_NULL_HANDLE) return false;

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	if (!ctx.cmd) return false;
	VkImageLayout entry = _skr_tex_take_entry(ref_tex);

	skr_buffer_t params_buffer;
	uint32_t     aligned_stride = _skr_mipgen_build_params(material, shader, ref_tex, mip_levels, &params_buffer);

	VkImageViewType src_view_type = VK_IMAGE_VIEW_TYPE_2D;
	if      (ref_tex->flags & skr_tex_flags_cubemap) src_view_type = VK_IMAGE_VIEW_TYPE_CUBE;
	else if (ref_tex->flags & skr_tex_flags_array)   src_view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	VkImageViewType dst_view_type = ref_tex->layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
	VkFormat        format        = skr_tex_fmt_to_native(ref_tex->format);

	// The whole image works in GENERAL: mip 0 keeps its contents, while the
	// higher mips are fully overwritten, so whatever inconsistent layouts
	// upstream passes left them in can discard through UNDEFINED.
	{
		VkImageMemoryBarrier to_general[2] = {
			{
				.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask       = _skr_layout_access_flags(entry),
				.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
				.oldLayout           = entry,
				.newLayout           = VK_IMAGE_LAYOUT_GENERAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image               = ref_tex->image,
				.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ref_tex->layer_count },
			},
			{
				.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask       = 0,
				.dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
				.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout           = VK_IMAGE_LAYOUT_GENERAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image               = ref_tex->image,
				.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 1, (uint32_t)(mip_levels - 1), 0, ref_tex->layer_count },
			},
		};
		vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 2, to_general);
	}

	vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

	for (int32_t mip = 1; mip < mip_levels; mip++) {
		skr_vec3i_t mip_dims = skr_tex_calc_mip_dimensions(ref_tex->size, mip);

		VkImageView src_view = VK_NULL_HANDLE;
		VkResult vr = vkCreateImageView(device, &(VkImageViewCreateInfo){
			.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image            = ref_tex->image,
			.viewType         = src_view_type,
			.format           = format,
			.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)(mip - 1), 1, 0, ref_tex->layer_count },
		}, NULL, &src_view);
		if (vr != VK_SUCCESS) { SKR_VK_CHECK_NRET(vr, "vkCreateImageView (compute mip src)"); continue; }
		_skr_destroy_private_image_view(src_view);

		VkImageView dst_view = VK_NULL_HANDLE;
		vr = vkCreateImageView(device, &(VkImageViewCreateInfo){
			.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image            = ref_tex->image,
			.viewType         = dst_view_type,
			.format           = format,
			.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mip, 1, 0, ref_tex->layer_count },
		}, NULL, &dst_view);
		if (vr != VK_SUCCESS) { SKR_VK_CHECK_NRET(vr, "vkCreateImageView (compute mip dst)"); continue; }
		_skr_destroy_private_image_view(dst_view);

		_skr_desc_writes_t desc;
		_skr_desc_writes_begin(&desc, material->pipeline_material_idx);
		if (skr_buffer_is_valid(&params_buffer))
			_skr_write_buffer(&desc, SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL, false, params_buffer.buffer, params_buffer.uid, (mip - 1) * aligned_stride, material->param_buffer_size);
		// Both views are in GENERAL, not the texture's canonical sample layout
		_skr_write_image(&desc, bind_source.slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ref_tex->sampler, src_view, _skr_uid_new(), VK_IMAGE_LAYOUT_GENERAL);
		_skr_write_image(&desc, bind_dst.slot,    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_NULL_HANDLE,   dst_view, _skr_uid_new(), VK_IMAGE_LAYOUT_GENERAL);

		const int32_t ignore_slots[] = {
			SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL,  // Already handled above
			bind_source.slot,                                             // Source view (per-mip, handled above)
			bind_dst.slot                                                 // Destination view (per-mip, handled above)
		};
		bool    split    = _skr_shader_split(material->key.shader);
		int32_t fail_idx = _skr_material_add_writes(_skr_bind_pool_get(material->bind_start), material->bind_count, skr_stage_compute, split, ignore_slots, sizeof(ignore_slots)/sizeof(ignore_slots[0]), &desc);
		if (fail_idx >= 0) {
			const sksc_shader_meta_t* meta = &material->key.shader->meta;
			skr_log(skr_log_critical, "Mipmap generation missing binding '%s' in shader '%s'", _skr_material_bind_name(meta, fail_idx), meta->name);
			continue;
		}

		if (split) _skr_cmd_bind_shared_set(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _skr_vk.shared_dummy_set);
		if (_skr_bind_descriptors(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _skr_shader_material_set(material->key.shader), material->bind_start, layout, desc_layout, &desc))
			vkCmdDispatch(ctx.cmd, ((uint32_t)mip_dims.x + 7) / 8, ((uint32_t)mip_dims.y + 7) / 8, ref_tex->layer_count);

		// Make this mip's writes visible: the next iteration samples it in
		// compute, and the last mip goes straight to whatever samples the
		// texture afterwards. GENERAL is already the canonical layout for
		// compute-flagged textures, so no final transition follows.
		bool last = mip + 1 >= mip_levels;
		VkImageMemoryBarrier barrier = {
			.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
			.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
			.newLayout           = VK_IMAGE_LAYOUT_GENERAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image               = ref_tex->image,
			.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mip, 1, 0, ref_tex->layer_count },
		};
		vkCmdPipelineBarrier(ctx.cmd,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			last ? _SKR_SHADER_STAGES : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			0, 0, NULL, 0, NULL, 1, &barrier);
	}

	// The image is uniformly in GENERAL now. For compute-flagged textures
	// that IS the canonical sample layout; for anything else this moves it.
	_skr_tex_to_rest(ctx.cmd, ref_tex, VK_IMAGE_LAYOUT_GENERAL);

	_skr_cmd_release(ctx.cmd);
	skr_buffer_destroy(&params_buffer);
	return true;
}

///////////////////////////////////////////////////////////////////////////////

static void _skr_tex_generate_mips_render(VkDevice device, skr_tex_t* ref_tex, int32_t mip_levels, const skr_shader_t* fragment_shader) {
	if (ref_tex->layer_count > 1 && ref_tex->layer_count > _skr_vk.max_multiview_view_count) {
		skr_log(skr_log_critical, "Mipgen requires %u multiview layers, device supports %u", ref_tex->layer_count, _skr_vk.max_multiview_view_count);
		return;
	}
	if (!skr_shader_is_valid(fragment_shader)) {
		skr_log(skr_log_warning, "Invalid fragment shader provided for mipmap generation");
		return;
	}

	// Validate that shader has required 'src_tex' binding
	skr_bind_t bind_source = skr_shader_get_bind(fragment_shader, "src_tex");
	if ((bind_source.stage_bits & skr_stage_pixel) == 0) {
		skr_log(skr_log_warning, "Mip shader missing 'src_tex' binding");
		return;
	}

	skr_material_info_t mat_info = {
		.shader      = fragment_shader,
		.depth_test  = skr_compare_always,
		.write_mask  = skr_write_rgba,
	};
	// The renderer owns one mipgen material per filter shader; a full table
	// falls back to a per-call material and accepts the PSO recompile.
	skr_material_t  temp_material = {0};
	skr_material_t* material      = _skr_mipgen_material_get(fragment_shader, mat_info);
	if (material == NULL) {
		skr_material_create(mat_info, &temp_material);
		material = &temp_material;
	}
	if (!skr_material_is_valid(material)) {
		skr_log(skr_log_warning, "Failed to create material for mipmap generation");
		return;
	}

	// Lock pipeline cache for the duration of this mipmap generation
	_skr_pipeline_lock();

	// Register render pass format with pipeline system (cached for reuse)
	// Use multiview for multi-layer textures (cubemaps, arrays)
	VkFormat format    = skr_tex_fmt_to_native(ref_tex->format);
	uint32_t view_mask = ref_tex->layer_count > 1 ? (1u << ref_tex->layer_count) - 1 : 0;
	skr_pipeline_renderpass_key_t rp_key = {
		.color_format   = format,
		.depth_format   = VK_FORMAT_UNDEFINED,
		.resolve_format = VK_FORMAT_UNDEFINED,
		.samples        = VK_SAMPLE_COUNT_1_BIT,
		.depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE,
		.color_load_op  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,  // Full blit
		.view_mask      = view_mask,
	};
	int32_t renderpass_idx = _skr_pipeline_register_renderpass_unlocked(&rp_key);
	int32_t vert_idx       = _skr_pipeline_register_vertformat_unlocked((skr_vert_type_t){0});

	// Get cached render pass
	VkRenderPass render_pass = _skr_pipeline_get_renderpass(renderpass_idx);
	if (render_pass == VK_NULL_HANDLE) {
		_skr_pipeline_unlock();
		if (material == &temp_material) skr_material_destroy(&temp_material);
		return;
	}

	// Acquire command buffer context
	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	if (!ctx.cmd) {
		skr_log(skr_log_warning, "Failed to acquire command buffer for mipmap generation");
		_skr_pipeline_unlock();
		if (material == &temp_material) skr_material_destroy(&temp_material);
		return;
	}

	// Textures with attachment usage render each mip directly into place. For
	// sampled-only textures, mips filter into a scratch texture (which has
	// COLOR_ATTACHMENT usage) and copy back, keeping ref_tex free of
	// COLOR_ATTACHMENT_BIT so the driver can keep it compressed.
	bool direct = (ref_tex->flags & skr_tex_flags_writeable) != 0
	           && (ref_tex->aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;

	skr_tex_t* scratch = NULL;
	if (!direct) {
		scratch = _skr_scratch_acquire(ref_tex);
		if (scratch == NULL) {
			skr_log(skr_log_warning, "Failed to acquire scratch texture for mipmap generation");
			_skr_cmd_release(ctx.cmd);
			_skr_pipeline_unlock();
			if (material == &temp_material) skr_material_destroy(&temp_material);
			return;
		}
		// Scratch contents from any previous mipgen are discarded — treat as fresh.
		scratch->needs_init      = true;
	}

	// Determine view type for layer rendering
	VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
	if (ref_tex->flags & skr_tex_flags_cubemap) {
		view_type = VK_IMAGE_VIEW_TYPE_CUBE;
	} else if (ref_tex->flags & skr_tex_flags_array) {
		view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	}

	// Get cached pipeline (lazy creation via 3D cache: material × renderpass × vertformat)
	VkPipeline pipeline = _skr_pipeline_get(material->pipeline_material_idx, renderpass_idx, vert_idx);
	if (pipeline == VK_NULL_HANDLE) {
		skr_log(skr_log_warning, "Failed to get pipeline for mipmap generation");
		_skr_scratch_release(scratch);
		_skr_cmd_release(ctx.cmd);
		_skr_pipeline_unlock();
		if (material == &temp_material) skr_material_destroy(&temp_material);
		return;
	}

	// Pre-populate parameter buffers for all mip levels, one block per mip
	// bound at aligned offsets.
	skr_buffer_t params_buffer;
	uint32_t     aligned_stride = _skr_mipgen_build_params(material, fragment_shader, ref_tex, mip_levels, &params_buffer);

	VkImageLayout entry = _skr_tex_take_entry(ref_tex);

	// Ensure ref_tex mip 0 is in SHADER_READ_ONLY so the first iteration can
	// sample it, and that cross-submission writes are visible. Only touch mip 0
	// per-mip: other mips may be in inconsistent layouts (e.g. after skr_renderer_blit
	// which only transitions mip 0 via its render pass). We overwrite them later
	// using UNDEFINED as the source layout, so their actual state doesn't matter.
	{
		// Scratch's intermediate mips live in SHADER_READ_ONLY_OPTIMAL (see the
		// per-mip transition below), so we land ref_tex's mip 0 in the same
		// layout for descriptor consistency, even if ref_tex's canonical sample
		// layout is GENERAL (compute). The final transition at end-of-function
		// moves the whole image to its canonical layout.
		VkImageMemoryBarrier mip0_barrier = {
			.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask       = _skr_layout_access_flags(entry),
			.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout           = entry,
			.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image               = ref_tex->image,
			.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ref_tex->layer_count },
		};
		vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &mip0_barrier);
	}

	// Generate each mip level. Iteration 1 samples ref_tex mip 0 (source
	// data); later iterations sample the previous mip, from ref_tex itself on
	// the direct path, or from scratch otherwise.
	for (int32_t mip = 1; mip < mip_levels; mip++) {
		skr_vec3i_t mip_dims   = skr_tex_calc_mip_dimensions(ref_tex->size, mip);
		uint32_t    mip_width  = mip_dims.x;
		uint32_t    mip_height = mip_dims.y;

		// Source view for sampling the previous mip. Scratch skips ref_tex's mip 0,
		// so its indexing is shifted by one: scratch mip 0 ≡ ref_tex mip 1.
		//   direct:   sample ref_tex mip (mip - 1)
		//   mip == 1: sample ref_tex mip 0
		//   mip >= 2: sample scratch mip (mip - 2)
		VkImage     src_image    = (direct || mip == 1) ? ref_tex->image : scratch->image;
		uint32_t    src_mip_base = direct ? (uint32_t)(mip - 1) : ((mip == 1) ? 0 : (uint32_t)(mip - 2));
		VkImageView src_view     = VK_NULL_HANDLE;
		{
			VkResult vr = vkCreateImageView(device, &(VkImageViewCreateInfo){
				.sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.image      = src_image,
				.viewType   = view_type,
				.format     = format,
				.subresourceRange = {
					.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
					.baseMipLevel   = src_mip_base,
					.levelCount     = 1,
					.baseArrayLayer = 0,
					.layerCount     = ref_tex->layer_count,
				},
			}, NULL, &src_view);
			if (vr != VK_SUCCESS) { SKR_VK_CHECK_NRET(vr, "vkCreateImageView (mip src)"); continue; }
			_skr_destroy_private_image_view(src_view);
		}


		// Build descriptor writes (shared across layers)
		_skr_desc_writes_t desc;
		_skr_desc_writes_begin(&desc, material->pipeline_material_idx);
		if (skr_buffer_is_valid(&params_buffer))
			_skr_write_buffer(&desc, SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL, false, params_buffer.buffer, params_buffer.uid, (mip - 1) * aligned_stride, material->param_buffer_size);
		// Both ref_tex mip 0 and scratch mips sit in SHADER_READ_ONLY_OPTIMAL
		// during the mip loop, whatever ref_tex's canonical sample layout is.
		_skr_write_image(&desc, bind_source.slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ref_tex->sampler, src_view, _skr_uid_new(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		// Add any other material bindings (textures/buffers, including globals)
		const int32_t ignore_slots[] = {
			SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL,  // Already handled above
			bind_source.slot                                               // Source texture (per-mip, handled above)
		};
		int32_t fail_idx = _skr_material_add_writes(_skr_bind_pool_get(material->bind_start), material->bind_count, (skr_stage_)(skr_stage_vertex | skr_stage_pixel), true, ignore_slots, sizeof(ignore_slots)/sizeof(ignore_slots[0]), &desc);
		if (fail_idx >= 0) {
			const sksc_shader_meta_t* meta = &material->key.shader->meta;
			skr_log(skr_log_critical, "Mipmap generation missing binding '%s' in shader '%s'", _skr_material_bind_name(meta, fail_idx), meta->name);
			continue;
		}

		{
			// Multiview mipgen: single renderpass broadcasts across all layers.
			// For single-layer textures, this is a regular non-multiview renderpass.
			VkImageView mip_view = VK_NULL_HANDLE;
			{
				// For framebuffer attachments, use 2D_ARRAY even for cubemaps
				VkImageViewType fb_view_type = (ref_tex->layer_count > 1)
					? VK_IMAGE_VIEW_TYPE_2D_ARRAY
					: VK_IMAGE_VIEW_TYPE_2D;
				// Direct targets ref_tex's own mip; scratch's indexing is
				// shifted by 1 (scratch has no mip 0)
				VkResult vr = vkCreateImageView(device, &(VkImageViewCreateInfo){
					.sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
					.image      = direct ? ref_tex->image : scratch->image,
					.viewType   = fb_view_type,
					.format     = format,
					.subresourceRange = {
						.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
						.baseMipLevel   = direct ? (uint32_t)mip : (uint32_t)(mip - 1),
						.levelCount     = 1,
						.baseArrayLayer = 0,
						.layerCount     = ref_tex->layer_count,
					},
				}, NULL, &mip_view);
				if (vr != VK_SUCCESS) { SKR_VK_CHECK_NRET(vr, "vkCreateImageView (mip target)"); continue; }
				_skr_destroy_private_image_view(mip_view);
			}

			VkFramebuffer framebuffer = VK_NULL_HANDLE;
			{
				VkResult vr = vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
					.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
					.renderPass      = render_pass,
					.attachmentCount = 1,
					.pAttachments    = &mip_view,
					.width           = mip_width,
					.height          = mip_height,
					.layers          = 1,  // Multiview: layers=1, view_mask controls layer count
				}, NULL, &framebuffer);
				if (vr != VK_SUCCESS) { SKR_VK_CHECK_NRET(vr, "vkCreateFramebuffer (mip)"); continue; }
				_skr_destroy_private_framebuffer(framebuffer);
			}

			vkCmdBeginRenderPass(ctx.cmd, &(VkRenderPassBeginInfo){
				.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
				.renderPass      = render_pass,
				.framebuffer     = framebuffer,
				.renderArea      = {{0, 0}, {mip_width, mip_height}},
				.clearValueCount = 0,
			}, VK_SUBPASS_CONTENTS_INLINE);

			vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
			// Flipped viewport, matching every other pass — fullscreen
			// shaders use the canonical negated-y vertex formula
			vkCmdSetViewport (ctx.cmd, 0, 1, &(VkViewport){0, (float)mip_height, (float)mip_width, -(float)mip_height, 0.0f, 1.0f});
			vkCmdSetScissor  (ctx.cmd, 0, 1, &(VkRect2D  ){{0, 0}, {mip_width, mip_height}});

			_skr_cmd_bind_shared_set(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, _skr_vk.shared_dummy_set);
			bool bound = _skr_bind_descriptors(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, SKSC_SET_MATERIAL, material->bind_start,
				_skr_pipeline_get_layout           (material->pipeline_material_idx),
				_skr_pipeline_get_descriptor_layout(material->pipeline_material_idx), &desc);
			if (bound) vkCmdDraw(ctx.cmd, 3, 1, 0, 0);  // Single instance, multiview broadcasts across layers
			vkCmdEndRenderPass(ctx.cmd);
		}

		// Transition just the written mip to SHADER_READ so the next
		// iteration can sample it.
		VkImageMemoryBarrier barrier = {
			.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image               = direct ? ref_tex->image : scratch->image,
			.subresourceRange    = {
				.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel   = direct ? (uint32_t)mip : (uint32_t)(mip - 1),
				.levelCount     = 1,
				.baseArrayLayer = 0,
				.layerCount     = ref_tex->layer_count,
			},
		};
		vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &barrier);
	}

	// Copy scratch → ref_tex mips 1..N-1. Mip 0 of ref_tex was not touched during
	// the loop and retains its source contents. Scratch's mips are shifted by 1
	// (scratch mip k ↔ ref_tex mip k+1). The direct path already wrote every
	// mip in place and left them in SHADER_READ_ONLY.
	if (!direct && mip_levels > 1) {
		// Batch both layout transitions into one vkCmdPipelineBarrier:
		//   scratch mips 0..N-2 (all of scratch): SHADER_READ → TRANSFER_SRC
		//   ref_tex mips 1..N-1:                   UNDEFINED  → TRANSFER_DST (discard; overwriting)
		// UNDEFINED as old layout lets us ignore any inconsistency from upstream
		// render-pass transitions that touched only mip 0 (e.g. skr_renderer_blit).
		VkImageMemoryBarrier barriers[2] = {
			{
				.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask       = VK_ACCESS_SHADER_READ_BIT,
				.dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
				.oldLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image               = scratch->image,
				.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, scratch->mip_levels, 0, scratch->layer_count },
			},
			{
				.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask       = 0,
				.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
				.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image               = ref_tex->image,
				.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 1, (uint32_t)(mip_levels - 1), 0, ref_tex->layer_count },
			},
		};
		vkCmdPipelineBarrier(ctx.cmd,
			VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			0, 0, NULL, 0, NULL, 2, barriers);

		// Build one copy region per mip. Scratch mipLevel k ↔ ref_tex mipLevel k+1.
		VkImageCopy regions[18];
		int32_t     region_count = 0;
		for (int32_t mip = 1; mip < mip_levels && region_count < (int32_t)(sizeof(regions)/sizeof(regions[0])); mip++) {
			skr_vec3i_t dims = skr_tex_calc_mip_dimensions(ref_tex->size, mip);
			regions[region_count++] = (VkImageCopy){
				.srcSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = (uint32_t)(mip - 1), .baseArrayLayer = 0, .layerCount = ref_tex->layer_count },
				.dstSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = (uint32_t)mip,       .baseArrayLayer = 0, .layerCount = ref_tex->layer_count },
				.extent         = { .width = (uint32_t)dims.x, .height = (uint32_t)dims.y, .depth = 1 },
			};
		}
		vkCmdCopyImage(ctx.cmd,
			scratch->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			ref_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			region_count, regions);

		// Final: ref_tex mips 1..N-1 → SHADER_READ_ONLY. Mip 0 is already there.
		VkImageMemoryBarrier final_barrier = {
			.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image               = ref_tex->image,
			.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 1, (uint32_t)(mip_levels - 1), 0, ref_tex->layer_count },
		};
		vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, _SKR_SHADER_STAGES, 0, 0, NULL, 0, NULL, 1, &final_barrier);
	}

	// The whole image is in SHADER_READ_ONLY now, which only differs from rest for compute textures
	_skr_tex_to_rest(ctx.cmd, ref_tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

	_skr_scratch_release(scratch);
	_skr_cmd_release    (ctx.cmd);
	_skr_pipeline_unlock();

	// Destroy after unlocking - skr_material_destroy internally locks the pipeline mutex
	skr_buffer_destroy(&params_buffer);
	if (material == &temp_material) skr_material_destroy(&temp_material);
}
