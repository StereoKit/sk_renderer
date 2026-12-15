// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "sk_renderer.h"
#include "_sk_renderer.h"

#include "skr_vulkan.h"
#include "skr_conversions.h"
#include "skr_pipeline.h"
#include "skr_scratch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

///////////////////////////////////////////////////////////////////////////////
// Helper functions
///////////////////////////////////////////////////////////////////////////////

// Create VkSamplerYcbcrConversion + immutable sampler for YUV textures.
// For AHB opaque formats, pass format=VK_FORMAT_UNDEFINED + pNext with VkExternalFormatANDROID.
// For explicit YUV (NV12, P010, etc.), pass the VkFormat directly with opt_pnext=NULL.
skr_err_ _skr_ycbcr_create(
	VkFormat                        format,
	const void*                     opt_pnext,
	VkSamplerYcbcrModelConversion   model,
	VkSamplerYcbcrRange             range,
	VkComponentMapping              components,
	VkChromaLocation                x_chroma_offset,
	VkChromaLocation                y_chroma_offset,
	VkSamplerYcbcrConversion*       out_conversion,
	VkSampler*                      out_sampler)
{
	*out_conversion = VK_NULL_HANDLE;
	*out_sampler    = VK_NULL_HANDLE;

	VkSamplerYcbcrConversionCreateInfo ycbcr_create = {
		.sType                       = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
		.pNext                       = opt_pnext,
		.format                      = format,
		.ycbcrModel                  = model,
		.ycbcrRange                  = range,
		.components                  = components,
		.xChromaOffset               = x_chroma_offset,
		.yChromaOffset               = y_chroma_offset,
		.chromaFilter                = VK_FILTER_LINEAR,
		.forceExplicitReconstruction = VK_FALSE,
	};

	VkResult vr = vkCreateSamplerYcbcrConversion(_skr_vk.device, &ycbcr_create, NULL, out_conversion);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "_skr_ycbcr_create: vkCreateSamplerYcbcrConversion failed: 0x%X", (uint32_t)vr);
		*out_conversion = VK_NULL_HANDLE;
		return skr_err_device_error;
	}

	VkSamplerYcbcrConversionInfo ycbcr_info = {
		.sType      = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
		.conversion = *out_conversion,
	};

	VkSamplerCreateInfo sampler_ci = {
		.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.pNext        = &ycbcr_info,
		.magFilter    = VK_FILTER_LINEAR,
		.minFilter    = VK_FILTER_LINEAR,
		.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};

	vr = vkCreateSampler(_skr_vk.device, &sampler_ci, NULL, out_sampler);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "_skr_ycbcr_create: vkCreateSampler (ycbcr) failed: 0x%X", (uint32_t)vr);
		vkDestroySamplerYcbcrConversion(_skr_vk.device, *out_conversion, NULL);
		*out_conversion = VK_NULL_HANDLE;
		return skr_err_device_error;
	}

	return skr_err_success;
}

// Transition image layout with a pipeline barrier (low-level helper)
static void _skr_transition_image_layout(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect_mask,
                                          uint32_t base_mip, uint32_t mip_count, uint32_t layer_count,
                                          VkImageLayout old_layout, VkImageLayout new_layout,
                                          VkPipelineStageFlags2 src_stage, VkPipelineStageFlags2 dst_stage,
                                          VkAccessFlags2 src_access, VkAccessFlags2 dst_access) {
	VkImageMemoryBarrier2 barrier = {
		.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
		.srcStageMask        = src_stage,
		.srcAccessMask       = src_access,
		.dstStageMask        = dst_stage,
		.dstAccessMask       = dst_access,
		.oldLayout           = old_layout,
		.newLayout           = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image               = image,
		.subresourceRange    = {
			.aspectMask     = aspect_mask,
			.baseMipLevel   = base_mip,
			.levelCount     = mip_count,
			.baseArrayLayer = 0,
			.layerCount     = layer_count,
		},
	};
	_skr_cmd_barrier(cmd, &(VkDependencyInfo){
		.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.imageMemoryBarrierCount = 1,
		.pImageMemoryBarriers    = &barrier,
	});
}

// Helper: Convert layout to typical source stage flags
static VkPipelineStageFlags2 _layout_to_src_stage(VkImageLayout layout) {
	switch (layout) {
		case VK_IMAGE_LAYOUT_UNDEFINED:
			return VK_PIPELINE_STAGE_2_NONE;
		case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
		case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
			return VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
		case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
			return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
			return VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
		case VK_IMAGE_LAYOUT_GENERAL:
			return _SKR_SHADER_STAGES;
		case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
			return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		default:
			return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	}
}

// Write accesses only: read accesses never need availability in srcAccessMask
VkAccessFlags2 _skr_layout_src_access(VkImageLayout layout) {
	switch (layout) {
		case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:             return VK_ACCESS_2_TRANSFER_WRITE_BIT;
		case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:         return VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		case VK_IMAGE_LAYOUT_GENERAL:                          return VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		default:                                               return 0;
	}
}

// UNDEFINED is free to leave unless something outside our queue timeline used
// the image last, and may still be reading it.
VkPipelineStageFlags2 _skr_tex_src_stage(const skr_tex_t* tex, VkImageLayout layout) {
	if (tex->external_prior_use && layout == VK_IMAGE_LAYOUT_UNDEFINED)
		return _SKR_ACQUIRE_WAIT_STAGE;
	return _layout_to_src_stage(layout);
}


///////////////////////////////////////////////////////////////////////////////
// Resting layouts
///////////////////////////////////////////////////////////////////////////////

// Canonical "ready to be sampled" layout for a texture. Single source of
// truth shared by the descriptor-write path and the transition helpers, so
// the two can't drift. Producers of external textures are responsible for
// ensuring the image is in this layout before any draw that samples it.
VkImageLayout _skr_tex_sample_layout(const skr_tex_t* tex) {
	if (tex->flags & skr_tex_flags_compute)             return VK_IMAGE_LAYOUT_GENERAL;
	if (tex->aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT)   return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// Where an image waits between operations. Sampled images rest ready to sample
// and attachment-only images ready to render, so most passes need no barrier.
VkImageLayout _skr_tex_rest_layout(const skr_tex_t* tex) {
	if (tex->flags & (skr_tex_flags_readable | skr_tex_flags_compute)) return _skr_tex_sample_layout(tex);
	if (tex->flags & skr_tex_flags_writeable)                          return _skr_tex_attachment_layout(tex);
	return _skr_tex_sample_layout(tex);
}

// Canonical attachment layout for a texture used as a render-pass attachment.
// Sibling to _skr_tex_sample_layout — picks DEPTH_STENCIL_ATTACHMENT_OPTIMAL
// for depth-aspect textures and COLOR_ATTACHMENT_OPTIMAL for color, so callers
// can't mistakenly transition a depth target into a color layout (VUID-01208).
VkImageLayout _skr_tex_attachment_layout(const skr_tex_t* tex) {
	return (tex->aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT)
		? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
		: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
}

VkImageMemoryBarrier2 _skr_tex_barrier_info(const skr_tex_t* tex, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
	return (VkImageMemoryBarrier2){
		.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
		.srcStageMask        = src_stage,
		.srcAccessMask       = src_access,
		.dstStageMask        = dst_stage,
		.dstAccessMask       = dst_access,
		.oldLayout           = old_layout,
		.newLayout           = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image               = tex->image,
		.subresourceRange    = {
			.aspectMask     = tex->aspect_mask,
			.baseMipLevel   = 0,
			.levelCount     = tex->mip_levels,
			.baseArrayLayer = 0,
			.layerCount     = tex->layer_count,
		},
	};
}

// Whole image, old → new. The source scope comes from old: whatever last used
// the image in that layout.
void _skr_tex_layout_barrier(VkCommandBuffer cmd, const skr_tex_t* tex, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
	_skr_transition_image_layout(cmd, tex->image, tex->aspect_mask,
		0, tex->mip_levels, tex->layer_count,
		old_layout, new_layout,
		_skr_tex_src_stage(tex, old_layout), dst_stage,
		_skr_layout_src_access(old_layout), dst_access);
}

// The layout an operation finds the image in: at rest, unless nothing has touched it yet
VkImageLayout _skr_tex_take_entry(skr_tex_t* ref_tex) {
	VkImageLayout entry = ref_tex->needs_init ? VK_IMAGE_LAYOUT_UNDEFINED : ref_tex->rest_layout;
	ref_tex->needs_init = false;
	return entry;
}

void _skr_tex_from_rest(VkCommandBuffer cmd, skr_tex_t* ref_tex, VkImageLayout new_layout, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
	_skr_tex_layout_barrier(cmd, ref_tex, _skr_tex_take_entry(ref_tex), new_layout, dst_stage, dst_access);
}

// Whatever uses an image at rest, which a barrier back to rest has to reach
void _skr_rest_scope(VkImageLayout rest, VkPipelineStageFlags2* out_stage, VkAccessFlags2* out_access) {
	VkPipelineStageFlags2 stage  = _SKR_SHADER_STAGES;
	VkAccessFlags2        access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	switch (rest) {
	case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:         stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;                                          access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;                 break;
	case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT; access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; break;
	case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:                  stage = VK_PIPELINE_STAGE_2_NONE;                                                                 access = 0;                                                                                              break;
	case VK_IMAGE_LAYOUT_GENERAL:                                                                                                                            access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; break;
	default: break;
	}
	*out_stage  = stage;
	*out_access = access;
}

// Ends an operation by putting the image back where every other operation expects it
void _skr_tex_to_rest(VkCommandBuffer cmd, skr_tex_t* ref_tex, VkImageLayout old_layout) {
	if (old_layout == ref_tex->rest_layout) return;
	VkPipelineStageFlags2 stage;
	VkAccessFlags2        access;
	_skr_rest_scope(ref_tex->rest_layout, &stage, &access);
	_skr_tex_layout_barrier(cmd, ref_tex, old_layout, ref_tex->rest_layout, stage, access);
	ref_tex->needs_init = false;
}

// For images nothing could transition at creation (swapchain, adopted)
void _skr_tex_init(VkCommandBuffer cmd, skr_tex_t* ref_tex) {
	if (ref_tex->needs_init) _skr_tex_to_rest(cmd, ref_tex, VK_IMAGE_LAYOUT_UNDEFINED);
}

// Every mip and layer, left in TRANSFER_DST for the caller's next transition
static void _skr_tex_zero(VkCommandBuffer cmd, skr_tex_t* ref_tex) {
	_skr_tex_from_rest(cmd, ref_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	VkImageSubresourceRange range = {
		.aspectMask = ref_tex->aspect_mask,
		.levelCount = VK_REMAINING_MIP_LEVELS,
		.layerCount = VK_REMAINING_ARRAY_LAYERS,
	};
	if (ref_tex->aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) vkCmdClearColorImage       (cmd, ref_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &(VkClearColorValue){0},        1, &range);
	else                                                  vkCmdClearDepthStencilImage(cmd, ref_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &(VkClearDepthStencilValue){0}, 1, &range);
}

// Upload texture data from skr_tex_data_t descriptor
// Handles multiple mips and layers in mip-major layout
static skr_err_ _skr_tex_upload_data(skr_tex_t* ref_tex, const skr_tex_data_t* data) {
	if (!ref_tex || !data || !data->data) return skr_err_invalid_parameter;
	if (data->mip_count == 0 || data->layer_count == 0) return skr_err_invalid_parameter;

	// row_pitch only valid for single-mip uploads
	if (data->row_pitch != 0 && data->mip_count > 1) {
		skr_log(skr_log_warning, "Texture upload: row_pitch only valid when mip_count == 1");
		return skr_err_invalid_parameter;
	}

	// Validate ranges
	if (data->base_mip + data->mip_count > ref_tex->mip_levels) {
		skr_log(skr_log_warning, "Texture upload: mip range [%u, %u) exceeds texture mip count %u",
			data->base_mip, data->base_mip + data->mip_count, ref_tex->mip_levels);
		return skr_err_invalid_parameter;
	}
	if (data->base_layer + data->layer_count > ref_tex->layer_count) {
		skr_log(skr_log_warning, "Texture upload: layer range [%u, %u) exceeds texture layer count %u",
			data->base_layer, data->base_layer + data->layer_count, ref_tex->layer_count);
		return skr_err_invalid_parameter;
	}

	// size.z is always the actual depth (1 for non-3D textures)
	skr_vec3i_t base_size = ref_tex->size;

	// Calculate total staging buffer size (always tightly packed)
	VkDeviceSize total_size = 0;
	for (uint32_t m = 0; m < data->mip_count; m++) {
		uint32_t mip        = data->base_mip + m;
		uint64_t layer_size = skr_tex_calc_mip_size(ref_tex->format, base_size, mip);
		total_size += layer_size * data->layer_count;
	}

	// Create staging buffer
	_skr_staging_t staging;
	if (_skr_staging_create(total_size, &staging) != skr_err_success) {
		skr_log(skr_log_critical, "Failed to create staging buffer for texture upload (%llu bytes)", (unsigned long long)total_size);
		return skr_err_out_of_memory;
	}

	// Copy data to staging buffer, handling row_pitch if needed
	if (data->row_pitch > 0 && data->mip_count == 1) {
		// Single mip with row pitch - copy row by row to make tightly packed
		skr_vec3i_t mip_size = skr_tex_calc_mip_dimensions(base_size, data->base_mip);

		uint32_t block_w, block_h, block_bytes;
		skr_tex_fmt_block_info(ref_tex->format, &block_w, &block_h, &block_bytes);
		uint32_t blocks_x   = (mip_size.x + block_w - 1) / block_w;
		uint32_t dst_pitch  = blocks_x * block_bytes;
		uint32_t row_count  = ((mip_size.y + block_h - 1) / block_h) * mip_size.z * data->layer_count;

		const uint8_t* src = (const uint8_t*)data->data;
		uint8_t*       dst = (uint8_t*)staging.mapped;
		for (uint32_t row = 0; row < row_count; row++) {
			memcpy(dst, src, dst_pitch);
			src += data->row_pitch;
			dst += dst_pitch;
		}
	} else {
		// Tightly packed - single memcpy
		memcpy(staging.mapped, data->data, total_size);
	}

	// Build copy regions (one per mip level, covering all layers for that mip)
	VkBufferImageCopy* regions = _skr_malloc(sizeof(VkBufferImageCopy) * data->mip_count);
	if (!regions) {
		_skr_staging_free_now(staging);
		return skr_err_out_of_memory;
	}

	VkDeviceSize offset = 0;
	for (uint32_t m = 0; m < data->mip_count; m++) {
		uint32_t    mip        = data->base_mip + m;
		skr_vec3i_t mip_size   = skr_tex_calc_mip_dimensions(base_size, mip);
		uint64_t    layer_size = skr_tex_calc_mip_size(ref_tex->format, base_size, mip);

		regions[m] = (VkBufferImageCopy){
			.bufferOffset      = offset,
			.bufferRowLength   = 0,  // Tightly packed
			.bufferImageHeight = 0,  // Tightly packed
			.imageSubresource  = {
				.aspectMask     = ref_tex->aspect_mask,
				.mipLevel       = mip,
				.baseArrayLayer = data->base_layer,
				.layerCount     = data->layer_count,
			},
			.imageOffset = {0, 0, 0},
			.imageExtent = {mip_size.x, mip_size.y, mip_size.z},
		};

		offset += layer_size * data->layer_count;
	}

	// Create command buffer and upload
	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	// Transition to TRANSFER_DST
	_skr_tex_from_rest(ctx.cmd, ref_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

	// Copy all regions
	vkCmdCopyBufferToImage(ctx.cmd, staging.buffer, ref_tex->image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, data->mip_count, regions);

	if (ref_tex->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		VkPipelineStageFlags2 rest_stage;
		VkAccessFlags2        rest_access;
		_skr_rest_scope(ref_tex->rest_layout, &rest_stage, &rest_access);
		VkImageMemoryBarrier2 done = _skr_tex_barrier_info(ref_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ref_tex->rest_layout,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, rest_stage, rest_access);
		_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &done });
		ref_tex->needs_init = false;
	}

	_skr_staging_retire(staging);
	_skr_cmd_release(ctx.cmd);

	_skr_free(regions);
	return skr_err_success;
}

///////////////////////////////////////////////////////////////////////////////

// Internal: create a YUV multi-plane texture with VkSamplerYcbcrConversion.
// YUV textures are read-only sampling textures - no render target, no storage, no mipmaps.
// Data layout for upload: plane 0 (Y) followed by plane 1 (UV for NV12/P010, U for YUV420P),
// then plane 2 (V for YUV420P). All tightly packed.
static skr_err_ _skr_tex_create_yuv(skr_tex_fmt_ format, skr_tex_sampler_t sampler, skr_vec3i_t size, const skr_tex_data_t* opt_data, skr_tex_t* out_tex) {
	VkFormat vk_format = skr_tex_fmt_to_native(format);

	// Validate: YUV textures are 2D only, no mipmaps, no render target, no storage.
	// YUV 4:2:0 requires even dimensions for correct chroma plane sizing.
	if (size.x <= 0 || size.y <= 0 || (size.x % 2) != 0 || (size.y % 2) != 0) {
		skr_log(skr_log_warning, "Invalid YUV texture size (must be positive and even)");
		return skr_err_invalid_parameter;
	}

	uint32_t plane_count = (format == skr_tex_fmt_yuv420p) ? 3 : 2;

	// Create image without DISJOINT_BIT - the driver handles multi-plane layout
	// internally with a single contiguous memory allocation. This avoids the
	// complexity of per-plane memory management.
	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType     = VK_IMAGE_TYPE_2D,
		.format        = vk_format,
		.extent        = { .width = size.x, .height = size.y, .depth = 1 },
		.mipLevels     = 1,
		.arrayLayers   = 1,
		.samples       = VK_SAMPLE_COUNT_1_BIT,
		.tiling        = VK_IMAGE_TILING_OPTIMAL,
		.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	VkResult vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "_skr_tex_create_yuv: vkCreateImage failed: 0x%X", (uint32_t)vr);
		return skr_err_device_error;
	}
	out_tex->usage = image_info.usage;

	// Single allocation for all planes (non-disjoint)
	skr_err_ mem_err = _skr_mem_bind_image(out_tex->image, out_tex->usage, _skr_mem_usage_gpu, skr_mem_category_texture, &out_tex->mem);
	if (mem_err != skr_err_success) {
		skr_log(skr_log_critical, "_skr_tex_create_yuv: failed to allocate texture memory");
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return mem_err;
	}

	// Create YCbCr conversion + immutable sampler with sensible defaults:
	// BT.709 narrow range (standard for video), cosited-even chroma (standard for NV12/P010)
	VkSamplerYcbcrConversion ycbcr_conversion = VK_NULL_HANDLE;
	VkSampler                ycbcr_sampler    = VK_NULL_HANDLE;

	skr_err_ err = _skr_ycbcr_create(
		vk_format,
		NULL,
		VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
		VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
		(VkComponentMapping){ VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
		VK_CHROMA_LOCATION_COSITED_EVEN,
		VK_CHROMA_LOCATION_COSITED_EVEN,
		&ycbcr_conversion,
		&ycbcr_sampler);

	if (err != skr_err_success) {
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return err;
	}

	// Create image view with YCbCr conversion info
	VkSamplerYcbcrConversionInfo ycbcr_view_info = {
		.sType      = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
		.conversion = ycbcr_conversion,
	};

	VkImageViewCreateInfo view_info = {
		.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.pNext    = &ycbcr_view_info,
		.image    = out_tex->image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format   = vk_format,
		.subresourceRange = {
			.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel   = 0,
			.levelCount     = 1,
			.baseArrayLayer = 0,
			.layerCount     = 1,
		},
	};

	vr = vkCreateImageView(_skr_vk.device, &view_info, NULL, &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "_skr_tex_create_yuv: vkCreateImageView failed: 0x%X", (uint32_t)vr);
		vkDestroySampler                (_skr_vk.device, ycbcr_sampler,    NULL);
		vkDestroySamplerYcbcrConversion (_skr_vk.device, ycbcr_conversion, NULL);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Fill out texture metadata
	out_tex->size              = (skr_vec3i_t){ size.x, size.y, 1 };
	out_tex->format            = format;
	out_tex->flags             = skr_tex_flags_none;
	out_tex->samples           = VK_SAMPLE_COUNT_1_BIT;
	out_tex->mip_levels        = 1;
	out_tex->layer_count       = 1;
	out_tex->aspect_mask       = VK_IMAGE_ASPECT_COLOR_BIT;
	out_tex->rest_layout        = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init         = true;
	out_tex->ycbcr_conversion  = ycbcr_conversion;
	out_tex->ycbcr_sampler     = ycbcr_sampler;
	out_tex->sampler_settings  = sampler;
	out_tex->sampler           = ycbcr_sampler;
	out_tex->bind_uid          = _skr_uid_new();

	// Upload data if provided
	if (opt_data && opt_data->data) {
		// For YUV textures, use per-plane copy regions
		// Data layout: plane 0 (Y) followed by plane 1 (UV/U) [followed by plane 2 (V) for 3-plane]
		uint32_t y_width  = size.x;
		uint32_t y_height = size.y;
		uint32_t y_size   = y_width * y_height;

		// Calculate plane sizes based on format
		uint32_t plane_sizes[3] = {0};
		uint32_t plane_widths[3]  = {0};
		uint32_t plane_heights[3] = {0};
		if (format == skr_tex_fmt_nv12) {
			plane_sizes[0]   = y_size;                       // Y: full res, 1 byte/pixel
			plane_sizes[1]   = y_size / 2;                   // UV: half res, 2 bytes/pixel pair
			plane_widths[0]  = y_width;  plane_heights[0] = y_height;
			plane_widths[1]  = y_width / 2; plane_heights[1] = y_height / 2;
		} else if (format == skr_tex_fmt_p010) {
			plane_sizes[0]   = y_size * 2;                   // Y: full res, 2 bytes/pixel
			plane_sizes[1]   = y_size;                       // UV: half res, 4 bytes/pixel pair
			plane_widths[0]  = y_width;  plane_heights[0] = y_height;
			plane_widths[1]  = y_width / 2; plane_heights[1] = y_height / 2;
		} else { // yuv420p
			plane_sizes[0]   = y_size;                       // Y: full res, 1 byte/pixel
			plane_sizes[1]   = y_size / 4;                   // U: quarter res, 1 byte/pixel
			plane_sizes[2]   = y_size / 4;                   // V: quarter res, 1 byte/pixel
			plane_widths[0]  = y_width;     plane_heights[0] = y_height;
			plane_widths[1]  = y_width / 2; plane_heights[1] = y_height / 2;
			plane_widths[2]  = y_width / 2; plane_heights[2] = y_height / 2;
		}

		VkDeviceSize total_size = 0;
		for (uint32_t p = 0; p < plane_count; p++) total_size += plane_sizes[p];

		_skr_staging_t staging;
		if (_skr_staging_create(total_size, &staging) != skr_err_success) {
			skr_log(skr_log_critical, "_skr_tex_create_yuv: staging buffer creation failed");
			// Texture is still valid, just without data
		} else {
			memcpy(staging.mapped, opt_data->data, total_size);

			_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

			// Transition to transfer dst
			_skr_transition_image_layout(ctx.cmd, out_tex->image, VK_IMAGE_ASPECT_COLOR_BIT,
				0, 1, 1,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT,
				0, VK_ACCESS_2_TRANSFER_WRITE_BIT);

			// Per-plane copy regions
			VkDeviceSize buffer_offset = 0;
			for (uint32_t p = 0; p < plane_count; p++) {
				VkBufferImageCopy region = {
					.bufferOffset      = buffer_offset,
					.bufferRowLength   = 0,
					.bufferImageHeight = 0,
					.imageSubresource  = {
						.aspectMask     = (p == 0) ? VK_IMAGE_ASPECT_PLANE_0_BIT :
						                  (p == 1) ? VK_IMAGE_ASPECT_PLANE_1_BIT :
						                             VK_IMAGE_ASPECT_PLANE_2_BIT,
						.mipLevel       = 0,
						.baseArrayLayer = 0,
						.layerCount     = 1,
					},
					.imageOffset = {0, 0, 0},
					.imageExtent = { plane_widths[p], plane_heights[p], 1 },
				};
				vkCmdCopyBufferToImage(ctx.cmd, staging.buffer, out_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
				buffer_offset += plane_sizes[p];
			}

			// Transition to shader read
			_skr_transition_image_layout(ctx.cmd, out_tex->image, VK_IMAGE_ASPECT_COLOR_BIT,
				0, 1, 1,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COPY_BIT, _SKR_SHADER_STAGES,
				VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

			out_tex->needs_init = false;

			_skr_staging_retire(staging);
			_skr_cmd_release(ctx.cmd);
		}
	}

	return skr_err_success;
}

// ASTC decodes to FP16 texels by default, twice the cache footprint 8 bit
// content needs. sRGB already decodes to 8 bits. UNDEFINED keeps the default.
static VkFormat _skr_astc_decode_mode(VkFormat format) {
	if (!_skr_vk.has_astc_decode_mode) return VK_FORMAT_UNDEFINED;

	bool is_ldr_unorm = format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK &&
	                    (format - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) % 2 == 0;
	if (is_ldr_unorm) return VK_FORMAT_R8G8B8A8_UNORM;

	// UNORM8 is invalid for HDR blocks. E5B9G9R9 reads alpha as 1.
	bool is_hdr = format >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK && format <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK;
	if (is_hdr && _skr_vk.has_astc_decode_e5) return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;

	return VK_FORMAT_UNDEFINED;
}

VkImageViewType _skr_tex_view_type(skr_tex_flags_ flags) {
	if (flags & skr_tex_flags_3d     ) return VK_IMAGE_VIEW_TYPE_3D;
	if (flags & skr_tex_flags_cubemap) return VK_IMAGE_VIEW_TYPE_CUBE;
	if (flags & skr_tex_flags_array  ) return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	return VK_IMAGE_VIEW_TYPE_2D;
}

// Views every mip and layer tex describes, in tex's format and aspect
VkResult _skr_tex_create_view(const skr_tex_t* tex, VkImage image, VkImageViewType view_type, VkImageView* out_view) {
	VkFormat              vk_format = skr_tex_fmt_to_native(tex->format);
	VkImageViewCreateInfo view_info = {
		.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image    = image,
		.viewType = view_type,
		.format   = vk_format,
		.subresourceRange = {
			.aspectMask     = tex->aspect_mask,
			.baseMipLevel   = 0,
			.levelCount     = tex->mip_levels,
			.baseArrayLayer = 0,
			.layerCount     = tex->layer_count,
		},
	};
	VkImageViewASTCDecodeModeEXT astc_decode = {
		.sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT,
		.decodeMode = _skr_astc_decode_mode(vk_format),
	};
	if (astc_decode.decodeMode != VK_FORMAT_UNDEFINED)
		view_info.pNext = &astc_decode;

	return vkCreateImageView(_skr_vk.device, &view_info, NULL, out_view);
}

// Lets cubes and plain 2D textures bind where a shader declares
// Texture2DArray. Created with the texture, since a view made later could race
// a caller swapping the skr_tex_t it lives in.
static void _skr_tex_create_array_view(skr_tex_t* ref_tex) {
	if ((ref_tex->flags & (skr_tex_flags_array | skr_tex_flags_3d)) || !(ref_tex->usage & VK_IMAGE_USAGE_SAMPLED_BIT) || ref_tex->samples != VK_SAMPLE_COUNT_1_BIT)
		return;

	if (_skr_tex_create_view(ref_tex, ref_tex->image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, &ref_tex->array_view) != VK_SUCCESS) {
		skr_log(skr_log_warning, "vkCreateImageView (2D array view) failed");
		ref_tex->array_view = VK_NULL_HANDLE;
	}
}

// 3D, multisampled, and external textures have no array view, and their own
// view type would mismatch the slot, so they bind as white.
const skr_tex_t* _skr_tex_array_view_src(const skr_tex_t* tex) {
	if (tex->array_view != VK_NULL_HANDLE) return tex;
	static _skr_atomic(uint32_t) warned = 0;
	if (!_skr_exchange_u32(&warned, 1))
		skr_log(skr_log_warning, "A 3D, multisampled, or external texture can't bind to a Texture2DArray slot, binding white instead");
	return &_skr_vk.default_tex[_skr_default_white];
}

skr_err_ skr_tex_create(skr_tex_fmt_ format, skr_tex_flags_ flags, skr_tex_sampler_t sampler, skr_vec3i_t size, int32_t multisample, int32_t mip_count, const skr_tex_data_t* opt_data, skr_tex_t* out_tex) {
	if (!out_tex) return skr_err_invalid_parameter;

	// Zero out immediately
	*out_tex = (skr_tex_t){0};

	// The YUV path ignores flags and mip_count; warn on the ones a caller expects to work.
	if (_skr_tex_fmt_is_yuv(format)) {
		if (flags & skr_tex_flags_gen_mips)
			skr_log(skr_log_warning, "skr_tex_create: YUV formats can't generate mipmaps; ignoring skr_tex_flags_gen_mips");
		if (mip_count > 1)
			skr_log(skr_log_warning, "skr_tex_create: YUV formats are single-mip; ignoring requested mip_count %d", mip_count);
		return _skr_tex_create_yuv(format, sampler, size, opt_data, out_tex);
	}

	// Validate parameters
	if (size.x <= 0 || size.y <= 0 || size.z <= 0) {
		skr_log(skr_log_warning, "Invalid texture size");
		return skr_err_invalid_parameter;
	}

	out_tex->flags            = flags;
	out_tex->sampler_settings = sampler;
	out_tex->format           = format;

	VkFormat vk_format = skr_tex_fmt_to_native(format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		return skr_err_unsupported;
	}

	// Determine image type, layer count, and normalize size
	// After this block, size.z is always the actual depth dimension (1 for 2D textures)
	// and layer_count holds the array layer count
	VkImageType image_type;
	if (out_tex->flags & skr_tex_flags_3d) {
		image_type           = VK_IMAGE_TYPE_3D;
		out_tex->layer_count = 1;
		out_tex->size        = size;  // z is actual depth
	} else if (out_tex->flags & skr_tex_flags_array) {
		image_type           = VK_IMAGE_TYPE_2D;
		out_tex->layer_count = size.z;
		out_tex->size        = (skr_vec3i_t){ size.x, size.y, 1 };
	} else if (out_tex->flags & skr_tex_flags_cubemap) {
		image_type           = VK_IMAGE_TYPE_2D;
		out_tex->layer_count = 6;
		out_tex->size        = (skr_vec3i_t){ size.x, size.y, 1 };
	} else {
		image_type           = VK_IMAGE_TYPE_2D;
		out_tex->layer_count = 1;
		out_tex->size        = (skr_vec3i_t){ size.x, size.y, 1 };
	}

	// Normalize mip count (default to 1 if not specified or zero)
	out_tex->mip_levels = mip_count <= 0 ? 1 : mip_count;

	// Normalize sample count with automatic capping to device limits
	int32_t clamped = multisample < 1 ? 1 : (multisample > _skr_vk.max_msaa_samples ? _skr_vk.max_msaa_samples : multisample);
	if (clamped != multisample) {
		skr_log(skr_log_warning, "Requested MSAA %dx capped to %dx (device limit)", multisample, clamped);
	}
	out_tex->samples = (VkSampleCountFlagBits)clamped;

	// Check if this is a depth format
	bool is_depth = _skr_format_is_depth(vk_format);

	// Determine usage flags
	// Don't add SAMPLED_BIT for MSAA depth textures - not supported by some drivers (NVIDIA returns size=0)
	// Don't add SAMPLED_BIT for in-tile textures - they stay in tile memory, never sampled
	bool is_msaa_depth  = (out_tex->samples > VK_SAMPLE_COUNT_1_BIT) && is_depth;
	bool is_in_tile     = (out_tex->flags & skr_tex_flags_in_tile_msaa) && !(out_tex->flags & skr_tex_flags_readable);
	VkImageUsageFlags usage = (is_msaa_depth || is_in_tile) ? 0 : VK_IMAGE_USAGE_SAMPLED_BIT;
	
	if (out_tex->flags & skr_tex_flags_readable) {
		usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	}

	// Determine aspect mask based on format
	out_tex->aspect_mask  = 0;
	if (is_depth)                           { out_tex->aspect_mask  |= VK_IMAGE_ASPECT_DEPTH_BIT;   }
	if (_skr_format_has_stencil(vk_format)) { out_tex->aspect_mask  |= VK_IMAGE_ASPECT_STENCIL_BIT; }
	if (out_tex->aspect_mask == 0)          { out_tex->aspect_mask   = VK_IMAGE_ASPECT_COLOR_BIT;   }


	// For MSAA or in-tile attachments, add transient bit for tile-local optimization
	// But only if the texture is NOT readable (transient means no memory backing)
	bool is_transient_candidate = (out_tex->samples > VK_SAMPLE_COUNT_1_BIT || is_in_tile) && (out_tex->flags & skr_tex_flags_writeable) && !(out_tex->flags & skr_tex_flags_readable);

	if (out_tex->flags & skr_tex_flags_writeable) {
		if (is_depth) {
			usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
		} else {
			usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
			// TRANSIENT_ATTACHMENT_BIT can't be combined with TRANSFER_DST_BIT
			if (!is_transient_candidate) {
				usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
			}
		}
	}
	if (opt_data && opt_data->data) {
		usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT; // Need to upload data
	}

	// Only use transient attachment if format+usage combination is supported
	// AND lazily allocated memory is available (required for transient attachments)
	if (is_transient_candidate) {
		VkImageUsageFlags test_usage = usage | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
		test_usage &= ~(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

		VkImageFormatProperties format_props;
		VkResult result = vkGetPhysicalDeviceImageFormatProperties(
			_skr_vk.physical_device,
			vk_format,
			image_type,
			VK_IMAGE_TILING_OPTIMAL,
			test_usage,
			0,
			&format_props);

		// Only use transient attachment if both format is supported AND lazy memory is available
		if (result == VK_SUCCESS && _skr_mem_has_lazy()) {
			usage |= VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
			// Remove SAMPLED_BIT and TRANSFER_DST_BIT for transient attachments
			usage &= ~(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
			// is_transient_candidate stays true - request lazy memory allocation
		} else {
			// Transient not supported, fall back to regular memory
			is_transient_candidate = false;
		}
	}

	// For compute shader storage images (RWTexture2D)
	if (out_tex->flags & skr_tex_flags_compute) {
		usage |= VK_IMAGE_USAGE_STORAGE_BIT;
	}

	// For input attachments (SubpassInput in shaders). In-tile MSAA
	// attachments get it too: a manual-resolve subpass reads the raw
	// samples that way, and the usage is transient-compatible.
	if (out_tex->flags & (skr_tex_flags_input_attachment | skr_tex_flags_in_tile_msaa)) {
		usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
	}

	// For dynamic textures (updated via skr_tex_set_data)
	if (out_tex->flags & skr_tex_flags_dynamic) {
		usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	}

	// For mipmap generation. Blit-path mipping only needs TRANSFER_SRC/DST;
	// render-path mipping routes through a scratch image (see skr_scratch.c)
	// so that final textures keep their compressed layout intact.
	if (out_tex->flags & skr_tex_flags_gen_mips) {
		usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

		// Auto-calculate mip count if not specified or is 1
		if (out_tex->mip_levels == 1) {
			out_tex->mip_levels = skr_tex_calc_mip_count(out_tex->size);
		}
	}

	// Data-less textures nothing renders into start zeroed, since pooled memory
	// holds whatever its last owner left. Render passes define their targets.
	uint32_t block_width = 1;
	skr_tex_fmt_block_info(format, &block_width, NULL, NULL);
	bool zero = !(opt_data && opt_data->data)
	         && !(flags & skr_tex_flags_uninitialized)
	         && !is_transient_candidate
	         && block_width == 1
	         && (!(flags & skr_tex_flags_writeable) || (flags & skr_tex_flags_compute));
	if (zero) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;

	// Create image (use normalized out_tex->size where z is always depth)
	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType     = image_type,
		.format        = vk_format,
		.extent        = { .width = out_tex->size.x, .height = out_tex->size.y, .depth = out_tex->size.z },
		.mipLevels     = out_tex->mip_levels,
		.arrayLayers   = out_tex->layer_count,
		.samples       = out_tex->samples,
		.tiling        = VK_IMAGE_TILING_OPTIMAL,
		.usage         = usage,
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.flags         = (out_tex->flags & skr_tex_flags_cubemap) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
	};

	VkResult vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkCreateImage failed");
		return skr_err_device_error;
	}
	out_tex->usage = usage;

	bool              gpu_written = out_tex->flags & (skr_tex_flags_writeable | skr_tex_flags_compute);
	skr_mem_category_ category    = gpu_written ? skr_mem_category_target : skr_mem_category_texture;
	skr_err_          mem_err     = _skr_mem_bind_image(out_tex->image, usage, is_transient_candidate ? _skr_mem_usage_lazy : _skr_mem_usage_gpu, category, &out_tex->mem);
	if (mem_err != skr_err_success) {
		skr_log(skr_log_critical, "Failed to allocate texture memory - Format: %d, Size: %dx%dx%d, Mips: %d, Layers: %d, Samples: %d, Usage: 0x%x, Flags: 0x%x",
			format, size.x, size.y, size.z, out_tex->mip_levels, out_tex->layer_count, out_tex->samples, usage, out_tex->flags);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return mem_err;
	}

	out_tex->rest_layout           = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init            = true;
	// Transient discard optimization for non-readable depth/MSAA/in-tile (tile GPU optimization)
	out_tex->is_transient_discard = (is_transient_candidate || (is_depth && !(flags & skr_tex_flags_readable)));

	// Upload texture data if provided (or just transition to shader read layout)
	if (opt_data && opt_data->data) {
		skr_err_ upload_err = _skr_tex_upload_data(out_tex, opt_data);
		if (upload_err != skr_err_success) {
			_skr_mem_free(out_tex->mem);
			vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
			*out_tex = (skr_tex_t){0};
			return upload_err;
		}
	} else if (!out_tex->is_transient_discard) {
		// Everything but transient attachments starts at rest, so no operation
		// ever has to ask whether an image was used before
		_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
		if (zero) _skr_tex_zero(ctx.cmd, out_tex);
		_skr_tex_to_rest(ctx.cmd, out_tex, zero ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED);
		_skr_cmd_release(ctx.cmd);
	}

	vr = _skr_tex_create_view(out_tex, out_tex->image, _skr_tex_view_type(out_tex->flags), &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkCreateImageView failed");
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}
	_skr_tex_create_array_view(out_tex);

	// Store texture properties
	out_tex->sampler  = _skr_sampler_cache_acquire(sampler);
	out_tex->bind_uid = _skr_uid_new();

	return skr_err_success;
}

// Create a scratch skr_tex_t for render-based mipmap generation. Final textures
// avoid COLOR_ATTACHMENT/STORAGE usage to preserve compression, so the render
// mipgen path allocates one of these, filters into it, and copies back.
//
// Scratch skips the template's mip 0 entirely — the mipgen loop samples the
// source's mip 0 directly on its first iteration, so scratch only needs to
// hold mips 1..N-1 (about 25% of the full chain's memory). Scratch "mip 0"
// therefore corresponds to the template's mip 1, scratch "mip k" corresponds
// to template's mip k+1. Indexing shifts are handled by the caller.
skr_err_ _skr_tex_create_scratch(const skr_tex_t* template_src, skr_tex_t* out_tex) {
	*out_tex = (skr_tex_t){0};

	if (template_src->mip_levels < 2) return skr_err_invalid_parameter;

	VkFormat    vk_format    = skr_tex_fmt_to_native(template_src->format);
	skr_vec3i_t scratch_size = skr_tex_calc_mip_dimensions(template_src->size, 1);

	out_tex->size        = scratch_size;
	out_tex->format      = template_src->format;
	out_tex->mip_levels  = template_src->mip_levels - 1;
	out_tex->layer_count = template_src->layer_count;
	out_tex->samples     = VK_SAMPLE_COUNT_1_BIT;
	out_tex->aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
	out_tex->flags       = template_src->flags & (skr_tex_flags_cubemap | skr_tex_flags_array);

	const VkImageUsageFlags usage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT     |
		VK_IMAGE_USAGE_TRANSFER_DST_BIT     |
		VK_IMAGE_USAGE_SAMPLED_BIT;

	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType     = VK_IMAGE_TYPE_2D,
		.format        = vk_format,
		.extent        = { .width = out_tex->size.x, .height = out_tex->size.y, .depth = 1 },
		.mipLevels     = out_tex->mip_levels,
		.arrayLayers   = out_tex->layer_count,
		.samples       = VK_SAMPLE_COUNT_1_BIT,
		.tiling        = VK_IMAGE_TILING_OPTIMAL,
		.usage         = usage,
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.flags         = (out_tex->flags & skr_tex_flags_cubemap) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
	};

	VkResult vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkCreateImage (scratch) failed: 0x%X", (uint32_t)vr);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}
	out_tex->usage = usage;

	skr_err_ mem_err = _skr_mem_bind_image(out_tex->image, usage, _skr_mem_usage_gpu, skr_mem_category_target, &out_tex->mem);
	if (mem_err != skr_err_success) {
		skr_log(skr_log_critical, "Failed to allocate scratch texture memory");
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return mem_err;
	}

	out_tex->rest_layout           = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init            = true;

	vr = _skr_tex_create_view(out_tex, out_tex->image, _skr_tex_view_type(out_tex->flags), &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkCreateImageView (scratch) failed: 0x%X", (uint32_t)vr);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	out_tex->bind_uid = _skr_uid_new();
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_IMAGE,      (uint64_t)out_tex->image, "mipgen_scratch");
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)out_tex->view,  "mipgen_scratch_view");

	return skr_err_success;
}

void skr_tex_destroy(skr_tex_t* ref_tex) {
	if (!ref_tex) return;

	_skr_destroy_batch_begin();

	// Only release from sampler cache if we acquired from it (not YCbCr immutable samplers)
	if (ref_tex->ycbcr_sampler == VK_NULL_HANDLE) {
		_skr_sampler_cache_release(ref_tex->sampler_settings);
	}
	_skr_destroy_shared_image_view (ref_tex->view);
	_skr_destroy_shared_image_view (ref_tex->array_view);

	// External images aren't ours to free. LIFO list: memory frees after the image
	if (!ref_tex->is_external) {
		_skr_destroy_shared_mem  (ref_tex->mem);
		_skr_destroy_shared_image(ref_tex->image);
	}

	// LIFO list: the sampler goes before the conversion it references
	_skr_destroy_shared_ycbcr_conversion(ref_tex->ycbcr_conversion);
	_skr_destroy_shared_sampler         (ref_tex->ycbcr_sampler);
	_skr_destroy_batch_end();

#ifdef __ANDROID__
	// Release AHB reference if we acquired one
	if (ref_tex->owns_ahb && ref_tex->ahb_handle) {
		AHardwareBuffer_release((AHardwareBuffer*)ref_tex->ahb_handle);
	}
#endif

	*ref_tex = (skr_tex_t){0};
}

bool skr_tex_is_valid(const skr_tex_t* tex) {
	return tex && tex->image != VK_NULL_HANDLE;
}

skr_vec3i_t skr_tex_get_size(const skr_tex_t* tex) {
	return tex ? tex->size : (skr_vec3i_t){0, 0, 0};
}

uint32_t skr_tex_get_array_count(const skr_tex_t* tex) {
	return tex ? tex->layer_count : 0;
}

skr_tex_fmt_ skr_tex_get_format(const skr_tex_t* tex) {
	return tex ? tex->format : skr_tex_fmt_none;
}

skr_tex_flags_ skr_tex_get_flags(const skr_tex_t* tex) {
	return tex ? tex->flags : 0;
}

int32_t skr_tex_get_multisample(const skr_tex_t* tex) {
	return tex ? tex->samples : VK_SAMPLE_COUNT_1_BIT;
}

skr_tex_sampler_t skr_tex_get_sampler(const skr_tex_t* tex) {
	return tex ? tex->sampler_settings : (skr_tex_sampler_t){0};
}

void skr_tex_set_sampler(skr_tex_t* ref_tex, skr_tex_sampler_t sampler) {
	if (!ref_tex || ref_tex->image == VK_NULL_HANDLE) return;

	// YCbCr textures use immutable samplers that can't be changed
	if (ref_tex->ycbcr_sampler != VK_NULL_HANDLE) return;

	// Release old sampler from cache
	if (ref_tex->sampler != VK_NULL_HANDLE) {
		_skr_sampler_cache_release(ref_tex->sampler_settings);
	}

	// Acquire new sampler from cache and update settings
	ref_tex->sampler          = _skr_sampler_cache_acquire(sampler);
	ref_tex->bind_uid         = _skr_uid_new();
	ref_tex->sampler_settings = sampler;
}

skr_err_ skr_tex_set_data(skr_tex_t* ref_tex, const skr_tex_data_t* data) {
	if (!ref_tex || !data || !data->data) return skr_err_invalid_parameter;
	if (ref_tex->image == VK_NULL_HANDLE) return skr_err_invalid_parameter;

	// The generic upload issues a single COLOR-aspect copy, invalid for multi-plane
	// YUV; its pixel data must be supplied at creation instead.
	if (_skr_tex_fmt_is_yuv(ref_tex->format)) {
		skr_log(skr_log_warning, "skr_tex_set_data: YUV textures can't be updated after creation; supply data via skr_tex_create");
		return skr_err_unsupported;
	}

	return _skr_tex_upload_data(ref_tex, data);
}

skr_err_ skr_tex_set_buffer(skr_tex_t* ref_tex, const skr_buffer_t* buffer, uint32_t base_mip, uint32_t mip_count) {
	if (!ref_tex || !buffer) return skr_err_invalid_parameter;
	if (ref_tex->image == VK_NULL_HANDLE || buffer->buffer == VK_NULL_HANDLE) return skr_err_invalid_parameter;
	if (mip_count == 0) return skr_err_invalid_parameter;

	if (base_mip + mip_count > ref_tex->mip_levels) {
		skr_log(skr_log_warning, "skr_tex_set_buffer: mip range [%u, %u) exceeds texture mip count %u",
			base_mip, base_mip + mip_count, ref_tex->mip_levels);
		return skr_err_invalid_parameter;
	}

	skr_vec3i_t base_size = ref_tex->size;

	// Build copy regions, one per mip level
	VkBufferImageCopy* regions = _skr_malloc(sizeof(VkBufferImageCopy) * mip_count);
	if (!regions) return skr_err_out_of_memory;

	VkDeviceSize offset = 0;
	for (uint32_t m = 0; m < mip_count; m++) {
		uint32_t    mip      = base_mip + m;
		skr_vec3i_t mip_size = skr_tex_calc_mip_dimensions(base_size, mip);
		uint64_t    mip_data = skr_tex_calc_mip_size(ref_tex->format, base_size, mip);

		regions[m] = (VkBufferImageCopy){
			.bufferOffset      = offset,
			.bufferRowLength   = 0,
			.bufferImageHeight = 0,
			.imageSubresource  = {
				.aspectMask     = ref_tex->aspect_mask,
				.mipLevel       = mip,
				.baseArrayLayer = 0,
				.layerCount     = ref_tex->layer_count,
			},
			.imageOffset = {0, 0, 0},
			.imageExtent = {mip_size.x, mip_size.y, mip_size.z},
		};

		offset += mip_data * ref_tex->layer_count;
	}

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	// Batch source buffer write → copy read with target image → TRANSFER_DST
	VkImageLayout entry = _skr_tex_take_entry(ref_tex);
	VkBufferMemoryBarrier2 buf_barrier = {
		.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
		.srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
		.srcAccessMask       = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
		.dstStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT,
		.dstAccessMask       = VK_ACCESS_2_TRANSFER_READ_BIT,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer              = buffer->buffer,
		.offset              = 0,
		.size                = buffer->size,
	};
	VkImageMemoryBarrier2 img_barrier = _skr_tex_barrier_info(ref_tex, entry, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		_skr_tex_src_stage(ref_tex, entry), _skr_layout_src_access(entry),
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.bufferMemoryBarrierCount = 1,
		.pBufferMemoryBarriers    = &buf_barrier,
		.imageMemoryBarrierCount  = 1,
		.pImageMemoryBarriers     = &img_barrier,
	});

	vkCmdCopyBufferToImage(ctx.cmd, buffer->buffer, ref_tex->image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mip_count, regions);

	if (ref_tex->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		VkPipelineStageFlags2 rest_stage;
		VkAccessFlags2        rest_access;
		_skr_rest_scope(ref_tex->rest_layout, &rest_stage, &rest_access);
		VkImageMemoryBarrier2 done = _skr_tex_barrier_info(ref_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ref_tex->rest_layout,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, rest_stage, rest_access);
		_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &done });
		ref_tex->needs_init = false;
	}

	_skr_cmd_release(ctx.cmd);
	_skr_free(regions);
	return skr_err_success;
}

void skr_tex_set_name(skr_tex_t* ref_tex, const char* name) {
	if (!ref_tex || ref_tex->image == VK_NULL_HANDLE) return;

	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_IMAGE, (uint64_t)ref_tex->image, name);

	// Also name the image view if it exists
	if (ref_tex->view != VK_NULL_HANDLE) {
		char view_name[256];
		snprintf(view_name, sizeof(view_name), "%s_view", name);
		_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)ref_tex->view, view_name);
	}
	if (ref_tex->array_view != VK_NULL_HANDLE) {
		char view_name[256];
		snprintf(view_name, sizeof(view_name), "%s_array_view", name);
		_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)ref_tex->array_view, view_name);
	}
}

///////////////////////////////////////////////////////////////////////////////

bool skr_tex_fmt_is_supported(skr_tex_fmt_ format, skr_tex_flags_ flags, int32_t multisample) {
	VkFormat vk_format = skr_tex_fmt_to_native(format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		return false;
	}
	// Format properties report the hardware, but sampling HDR ASTC also needs
	// the feature enabled on the device.
	if (vk_format == VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK && !_skr_vk.has_astc_hdr) {
		return false;
	}

	// Check if this is a depth format
	bool is_depth = _skr_format_is_depth(vk_format);

	// Build usage flags based on tex_flags
	VkImageUsageFlags usage = 0;

	if (flags & skr_tex_flags_writeable) {
		if (is_depth) { usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT; } 
		else          { usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; }
	}
	if (flags & skr_tex_flags_readable) { usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT; }
	if (flags & skr_tex_flags_dynamic)  { usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT; }
	if (flags & skr_tex_flags_compute)  { usage |= VK_IMAGE_USAGE_STORAGE_BIT; }

	// Default: sampled texture
	if (usage == 0 || !(flags & skr_tex_flags_writeable)) {
		// For MSAA depth textures, don't add SAMPLED_BIT as it's often not supported
		bool is_msaa_depth = (multisample > 1) && is_depth;
		if (!is_msaa_depth) { usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
	}

	VkSampleCountFlagBits samples = (multisample > 1) ? (VkSampleCountFlagBits)multisample : VK_SAMPLE_COUNT_1_BIT;

	VkImageFormatProperties format_props;
	VkResult result = vkGetPhysicalDeviceImageFormatProperties(
		_skr_vk.physical_device,
		vk_format,
		VK_IMAGE_TYPE_2D,
		VK_IMAGE_TILING_OPTIMAL,
		usage,
		0,
		&format_props);

	if (result != VK_SUCCESS) {
		return false;
	}

	// Check if requested sample count is supported
	if (multisample > 1 && !(format_props.sampleCounts & samples)) {
		return false;
	}

	return true;
}

///////////////////////////////////////////////////////////////////////////////
// Texture Copy and Readback
///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_tex_copy(const skr_tex_t* src, skr_tex_t* dst,
                      uint32_t src_mip, uint32_t src_layer,
                      uint32_t dst_mip, uint32_t dst_layer,
                      uint32_t layer_count) {
	// Validate inputs
	if (!src || !dst) return skr_err_invalid_parameter;
	if (src->image == VK_NULL_HANDLE || dst->image == VK_NULL_HANDLE) return skr_err_invalid_parameter;
	if (layer_count == 0) layer_count = 1;

	// Check mip/layer bounds
	if (src_mip >= src->mip_levels || src_layer + layer_count > src->layer_count) {
		skr_log(skr_log_critical, "skr_tex_copy: source mip/layer out of bounds");
		return skr_err_invalid_parameter;
	}
	if (dst_mip >= dst->mip_levels || dst_layer + layer_count > dst->layer_count) {
		skr_log(skr_log_critical, "skr_tex_copy: destination mip/layer out of bounds");
		return skr_err_invalid_parameter;
	}

	// Calculate mip dimensions
	int32_t src_width  = src->size.x >> src_mip; if (src_width  < 1) src_width  = 1;
	int32_t src_height = src->size.y >> src_mip; if (src_height < 1) src_height = 1;
	int32_t dst_width  = dst->size.x >> dst_mip; if (dst_width  < 1) dst_width  = 1;
	int32_t dst_height = dst->size.y >> dst_mip; if (dst_height < 1) dst_height = 1;

	// For MSAA resolve, dimensions must match
	bool is_resolve = (src->samples > VK_SAMPLE_COUNT_1_BIT && dst->samples == VK_SAMPLE_COUNT_1_BIT);
	if (is_resolve && (src_width != dst_width || src_height != dst_height)) {
		skr_log(skr_log_critical, "skr_tex_copy: MSAA resolve requires matching dimensions");
		return skr_err_invalid_parameter;
	}

	// For regular copy, dimensions must also match (we don't support scaling)
	if (!is_resolve && (src_width != dst_width || src_height != dst_height)) {
		skr_log(skr_log_critical, "skr_tex_copy: dimensions must match (use blit for scaling)");
		return skr_err_invalid_parameter;
	}

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	VkPipelineStageFlags2 op_stage  = is_resolve ? VK_PIPELINE_STAGE_2_RESOLVE_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
	VkImageLayout         src_entry = _skr_tex_take_entry((skr_tex_t*)src);
	VkImageLayout         dst_entry = _skr_tex_take_entry(dst);
	VkImageMemoryBarrier2 pre[2] = {
		_skr_tex_barrier_info(src, src_entry, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			_skr_tex_src_stage(src, src_entry), _skr_layout_src_access(src_entry),
			op_stage, VK_ACCESS_2_TRANSFER_READ_BIT),
		_skr_tex_barrier_info(dst, dst_entry, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			_skr_tex_src_stage(dst, dst_entry), _skr_layout_src_access(dst_entry),
			op_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT),
	};
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.imageMemoryBarrierCount = 2,
		.pImageMemoryBarriers    = pre,
	});

	if (is_resolve) {
		// MSAA resolve
		VkImageResolve resolve_region = {
			.srcSubresource = {
				.aspectMask     = src->aspect_mask,
				.mipLevel       = src_mip,
				.baseArrayLayer = src_layer,
				.layerCount     = layer_count,
			},
			.srcOffset = {0, 0, 0},
			.dstSubresource = {
				.aspectMask     = dst->aspect_mask,
				.mipLevel       = dst_mip,
				.baseArrayLayer = dst_layer,
				.layerCount     = layer_count,
			},
			.dstOffset = {0, 0, 0},
			.extent    = {src_width, src_height, 1},
		};

		vkCmdResolveImage(ctx.cmd,
			src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &resolve_region);
	} else {
		// Regular image copy
		VkImageCopy copy_region = {
			.srcSubresource = {
				.aspectMask     = src->aspect_mask,
				.mipLevel       = src_mip,
				.baseArrayLayer = src_layer,
				.layerCount     = layer_count,
			},
			.srcOffset = {0, 0, 0},
			.dstSubresource = {
				.aspectMask     = dst->aspect_mask,
				.mipLevel       = dst_mip,
				.baseArrayLayer = dst_layer,
				.layerCount     = layer_count,
			},
			.dstOffset = {0, 0, 0},
			.extent    = {src_width, src_height, 1},
		};

		vkCmdCopyImage(ctx.cmd,
			src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &copy_region);
	}

	VkImageMemoryBarrier2 post[2];
	uint32_t              post_ct = 0;
	if (src->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
		VkPipelineStageFlags2 s; VkAccessFlags2 a;
		_skr_rest_scope(src->rest_layout, &s, &a);
		post[post_ct++] = _skr_tex_barrier_info(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src->rest_layout, op_stage, 0, s, a);
	}
	if (dst->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		VkPipelineStageFlags2 s; VkAccessFlags2 a;
		_skr_rest_scope(dst->rest_layout, &s, &a);
		post[post_ct++] = _skr_tex_barrier_info(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dst->rest_layout, op_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT, s, a);
	}
	if (post_ct > 0) {
		_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
			.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.imageMemoryBarrierCount = post_ct,
			.pImageMemoryBarriers    = post,
		});
	}

	_skr_cmd_release(ctx.cmd);

	return skr_err_success;
}

skr_err_ skr_tex_create_copy(const skr_tex_t* src, skr_tex_fmt_ format, skr_tex_flags_ flags, int32_t multisample, skr_tex_t* out_tex) {
	if (!src || !out_tex)             return skr_err_invalid_parameter;
	if (src->image == VK_NULL_HANDLE) return skr_err_invalid_parameter;

	// Resolve parameters
	skr_tex_fmt_ dst_format  = (format      == skr_tex_fmt_none) ? src->format           : format;
	int32_t      dst_samples = (multisample == 0)                ? (int32_t)src->samples : multisample;

	// Create destination texture
	// Use the source's sampler settings for convenience
	skr_tex_sampler_t sampler = src->sampler_settings;

	skr_err_ err = skr_tex_create(dst_format, flags | skr_tex_flags_uninitialized, sampler, src->size, dst_samples, src->mip_levels, NULL, out_tex);
	if (err != skr_err_success) {
		return err;
	}

	// Copy all mip levels and layers
	bool is_resolve = (src->samples > VK_SAMPLE_COUNT_1_BIT && dst_samples == 1);

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	VkPipelineStageFlags2 op_stage  = is_resolve ? VK_PIPELINE_STAGE_2_RESOLVE_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
	VkImageLayout         src_entry = _skr_tex_take_entry((skr_tex_t*)src);
	VkImageLayout         dst_entry = _skr_tex_take_entry(out_tex);
	VkImageMemoryBarrier2 pre[2] = {
		_skr_tex_barrier_info(src, src_entry, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			_skr_tex_src_stage(src, src_entry), _skr_layout_src_access(src_entry),
			op_stage, VK_ACCESS_2_TRANSFER_READ_BIT),
		_skr_tex_barrier_info(out_tex, dst_entry, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			_skr_tex_src_stage(out_tex, dst_entry), _skr_layout_src_access(dst_entry),
			op_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT),
	};
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.imageMemoryBarrierCount = 2,
		.pImageMemoryBarriers    = pre,
	});

	// For MSAA resolve, we can only resolve mip 0 (MSAA textures typically have 1 mip)
	uint32_t mip_count = is_resolve ? 1 : src->mip_levels;

	for (uint32_t mip = 0; mip < mip_count; mip++) {
		skr_vec3i_t mip_size = skr_tex_calc_mip_dimensions(src->size, mip);

		for (uint32_t layer = 0; layer < src->layer_count; layer++) {
			if (is_resolve) {
				VkImageResolve resolve_region = {
					.srcSubresource = {
						.aspectMask     = src->aspect_mask,
						.mipLevel       = mip,
						.baseArrayLayer = layer,
						.layerCount     = 1,
					},
					.srcOffset = {0, 0, 0},
					.dstSubresource = {
						.aspectMask     = out_tex->aspect_mask,
						.mipLevel       = mip,
						.baseArrayLayer = layer,
						.layerCount     = 1,
					},
					.dstOffset = {0, 0, 0},
					.extent    = {mip_size.x, mip_size.y, 1},
				};

				vkCmdResolveImage(ctx.cmd,
					src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					out_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					1, &resolve_region);
			} else {
				VkImageCopy copy_region = {
					.srcSubresource = {
						.aspectMask     = src->aspect_mask,
						.mipLevel       = mip,
						.baseArrayLayer = layer,
						.layerCount     = 1,
					},
					.srcOffset = {0, 0, 0},
					.dstSubresource = {
						.aspectMask     = out_tex->aspect_mask,
						.mipLevel       = mip,
						.baseArrayLayer = layer,
						.layerCount     = 1,
					},
					.dstOffset = {0, 0, 0},
					.extent    = {mip_size.x, mip_size.y, 1},
				};

				vkCmdCopyImage(ctx.cmd,
					src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					out_tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					1, &copy_region);
			}
		}
	}

	VkImageMemoryBarrier2 post[2];
	uint32_t              post_ct = 0;
	if (src->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
		VkPipelineStageFlags2 s; VkAccessFlags2 a;
		_skr_rest_scope(src->rest_layout, &s, &a);
		post[post_ct++] = _skr_tex_barrier_info(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src->rest_layout, op_stage, 0, s, a);
	}
	if (out_tex->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		VkPipelineStageFlags2 s; VkAccessFlags2 a;
		_skr_rest_scope(out_tex->rest_layout, &s, &a);
		post[post_ct++] = _skr_tex_barrier_info(out_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, out_tex->rest_layout, op_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT, s, a);
	}
	if (post_ct > 0) {
		_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
			.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.imageMemoryBarrierCount = post_ct,
			.pImageMemoryBarriers    = post,
		});
	}

	_skr_cmd_release(ctx.cmd);

	return skr_err_success;
}

// Internal structure for readback state
typedef struct _skr_tex_readback_internal_t {
	VkBuffer   staging_buffer;
	_skr_mem_t staging_mem;
} _skr_tex_readback_internal_t;

skr_err_ skr_tex_readback(const skr_tex_t* tex, uint32_t mip_level, uint32_t array_layer, skr_tex_readback_t* out_readback) {
	if (!tex || !out_readback)        return skr_err_invalid_parameter;
	if (tex->image == VK_NULL_HANDLE) return skr_err_invalid_parameter;

	// The COLOR-aspect copy below can't read multi-plane YUV (which is also never readable).
	if (_skr_tex_fmt_is_yuv(tex->format)) {
		skr_log(skr_log_critical, "skr_tex_readback: YUV multi-plane textures can't be read back");
		return skr_err_unsupported;
	}

	// Check mip/layer bounds
	if (mip_level >= tex->mip_levels || array_layer >= tex->layer_count) {
		skr_log(skr_log_critical, "skr_tex_readback: mip/layer out of bounds");
		return skr_err_invalid_parameter;
	}

	// MSAA textures cannot be directly read back - must resolve first
	if (tex->samples > VK_SAMPLE_COUNT_1_BIT) {
		skr_log(skr_log_critical, "skr_tex_readback: MSAA textures cannot be read back directly. Use skr_tex_copy to resolve first.");
		return skr_err_unsupported;
	}

	// Check readable flag
	if (!(tex->flags & skr_tex_flags_readable)) {
		skr_log(skr_log_critical, "skr_tex_readback: texture was not created with skr_tex_flags_readable");
		return skr_err_unsupported;
	}

	// size.z is always the actual depth (1 for non-3D textures)
	skr_vec3i_t mip_size = skr_tex_calc_mip_dimensions(tex->size, mip_level);

	// Calculate data size (handle compressed formats)
	uint32_t block_width, block_height, bytes_per_block;
	skr_tex_fmt_block_info(tex->format, &block_width, &block_height, &bytes_per_block);

	uint32_t blocks_x  = (mip_size.x + block_width  - 1) / block_width;
	uint32_t blocks_y  = (mip_size.y + block_height - 1) / block_height;
	uint32_t data_size = blocks_x * blocks_y * mip_size.z * bytes_per_block;

	if (data_size == 0) {
		skr_log(skr_log_critical, "skr_tex_readback: unsupported format or zero data size");
		return skr_err_unsupported;
	}

	VkBuffer   staging_buffer;
	_skr_mem_t staging_mem;
	void*      mapped_data;
	skr_err_   err = _skr_buffer_create_vk(data_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, _skr_mem_usage_readback, skr_mem_category_staging, 0,
		&staging_buffer, &staging_mem, &mapped_data);
	if (err != skr_err_success) {
		skr_log(skr_log_critical, "skr_tex_readback: staging buffer creation failed");
		return err;
	}

	// Acquire command buffer and issue copy
	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	// Transition texture to TRANSFER_SRC_OPTIMAL
	_skr_tex_from_rest(ctx.cmd, (skr_tex_t*)tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

	// Copy image to buffer
	VkBufferImageCopy copy_region = {
		.bufferOffset      = 0,
		.bufferRowLength   = 0,  // Tightly packed
		.bufferImageHeight = 0,
		.imageSubresource  = {
			.aspectMask     = tex->aspect_mask,
			.mipLevel       = mip_level,
			.baseArrayLayer = array_layer,
			.layerCount     = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {mip_size.x, mip_size.y, mip_size.z},
	};

	vkCmdCopyImageToBuffer(ctx.cmd, tex->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging_buffer, 1, &copy_region);

	// Batch staging host-read visibility with restoring the image to rest
	VkBufferMemoryBarrier2 host_barrier = _skr_readback_host_barrier(staging_buffer, data_size);
	VkImageMemoryBarrier2  img_barrier;
	uint32_t               img_ct = 0;
	if (tex->rest_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
		VkPipelineStageFlags2 rest_stage;
		VkAccessFlags2        rest_access;
		_skr_rest_scope(tex->rest_layout, &rest_stage, &rest_access);
		img_barrier = _skr_tex_barrier_info(tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tex->rest_layout,
			VK_PIPELINE_STAGE_2_COPY_BIT, 0, rest_stage, rest_access);
		img_ct = 1;
	}
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.bufferMemoryBarrierCount = 1,
		.pBufferMemoryBarriers    = &host_barrier,
		.imageMemoryBarrierCount  = img_ct,
		.pImageMemoryBarriers     = img_ct ? &img_barrier : NULL,
	});

	// Get future before releasing command buffer
	skr_future_t future = skr_future_get();

	_skr_cmd_release(ctx.cmd);

	// Allocate internal state
	_skr_tex_readback_internal_t* internal = (_skr_tex_readback_internal_t*)_skr_malloc(sizeof(_skr_tex_readback_internal_t));
	if (!internal) {
		_skr_buffer_destroy_vk(staging_buffer, staging_mem);
		return skr_err_out_of_memory;
	}

	internal->staging_buffer = staging_buffer;
	internal->staging_mem    = staging_mem;

	// Populate output
	out_readback->data      = mapped_data;
	out_readback->size      = data_size;
	out_readback->future    = future;
	out_readback->_internal = internal;

	return skr_err_success;
}

void skr_tex_readback_destroy(skr_tex_readback_t* ref_readback) {
	if (!ref_readback || !ref_readback->_internal) return;

	_skr_tex_readback_internal_t* internal = (_skr_tex_readback_internal_t*)ref_readback->_internal;

	// No wait: the copy may sit in a command buffer this thread has yet to
	// submit, and blocking on that here deadlocks
	_skr_buffer_destroy_vk(internal->staging_buffer, internal->staging_mem);
	_skr_free(internal);

	*ref_readback = (skr_tex_readback_t){0};
}
