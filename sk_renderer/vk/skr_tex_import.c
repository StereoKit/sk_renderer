// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

// External textures: VkImages, GL, DMA-BUF and Android hardware buffers

#include "sk_renderer.h"
#include "_sk_renderer.h"

#include "skr_vulkan.h"
#include "skr_conversions.h"

#include <stdio.h>
#include <string.h>

#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

///////////////////////////////////////////////////////////////////////////////
// External texture support (for wrapping VkImages from FFmpeg, etc.)
///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_tex_create_external_vk(skr_tex_external_info_t info, skr_tex_t* out_tex) {
	if (out_tex    == NULL)           return skr_err_invalid_parameter;
	if (info.image == VK_NULL_HANDLE) return skr_err_invalid_parameter;

	*out_tex = (skr_tex_t){0};

	VkFormat vk_format = skr_tex_fmt_to_native(info.format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		skr_log(skr_log_warning, "skr_tex_create_external_vk: unsupported format");
		return skr_err_unsupported;
	}

	// Handle MSAA sample count
	VkSampleCountFlagBits vk_samples = VK_SAMPLE_COUNT_1_BIT;
	if (info.multisample > 1) {
		switch (info.multisample) {
		case 2:  vk_samples = VK_SAMPLE_COUNT_2_BIT;  break;
		case 4:  vk_samples = VK_SAMPLE_COUNT_4_BIT;  break;
		case 8:  vk_samples = VK_SAMPLE_COUNT_8_BIT;  break;
		case 16: vk_samples = VK_SAMPLE_COUNT_16_BIT; break;
		default: vk_samples = VK_SAMPLE_COUNT_4_BIT;  break;  // Default to 4x
		}
	}

	// Handle array layers
	int32_t layer_count = info.array_layers > 1 ? info.array_layers : 1;
	bool    is_array    = layer_count > 1;

	// Determine aspect mask based on format
	VkImageAspectFlags aspect_mask = 0;
	if (_skr_format_is_depth   (vk_format)) { aspect_mask |= VK_IMAGE_ASPECT_DEPTH_BIT;   }
	if (_skr_format_has_stencil(vk_format)) { aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT; }
	if (aspect_mask == 0)                   { aspect_mask  = VK_IMAGE_ASPECT_COLOR_BIT;   }

	// Store external image reference
	// Normalize size.z to 1 since external textures don't support 3D
	out_tex->image       = info.image;
	out_tex->size        = (skr_vec3i_t){ info.size.x, info.size.y, 1 };
	out_tex->format      = info.format;
	out_tex->flags       = is_array ? (skr_tex_flags_)(info.flags | skr_tex_flags_array) : info.flags;
	out_tex->samples     = vk_samples;
	out_tex->mip_levels  = 1;
	out_tex->layer_count = layer_count;
	out_tex->aspect_mask = aspect_mask;
	// Adopted image: the true usage is unknown, carry only what the caller's
	// flags promise (input attachment is the one bit pass submission gates on)
	out_tex->usage       = (info.flags & skr_tex_flags_input_attachment) ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0;
	out_tex->is_external = !info.owns_image;  // If we don't own it, it's external

	// Layout tracking
	out_tex->rest_layout         = info.current_layout != VK_IMAGE_LAYOUT_UNDEFINED ? info.current_layout : _skr_tex_rest_layout(out_tex);
	out_tex->needs_init           = info.current_layout == VK_IMAGE_LAYOUT_UNDEFINED; // adopted images can't be touched until their owner hands them over
	out_tex->is_transient_discard = false;

	// Create or use provided image view
	if (info.view != VK_NULL_HANDLE) {
		out_tex->view = info.view;
	} else {
		VkResult vr = _skr_tex_create_view(out_tex, info.image, is_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, &out_tex->view);
		if (vr != VK_SUCCESS) {
			skr_log(skr_log_critical, "skr_tex_create_external_vk: vkCreateImageView failed");
			*out_tex = (skr_tex_t){0};
			return skr_err_device_error;
		}
	}

	// An owned image hands over its memory too. Last, so every failure above
	// leaves the caller still owning it.
	if (info.owns_image && info.memory != VK_NULL_HANDLE) {
		VkMemoryRequirements reqs;
		vkGetImageMemoryRequirements(_skr_vk.device, info.image, &reqs);
		out_tex->mem = _skr_mem_import(info.memory, reqs.size);
		if (out_tex->mem.block == 0) {
			if (info.view == VK_NULL_HANDLE) vkDestroyImageView(_skr_vk.device, out_tex->view, NULL);
			*out_tex = (skr_tex_t){0};
			return skr_err_out_of_memory;
		}
	}

	// Acquire sampler from cache
	out_tex->sampler_settings = info.sampler;
	out_tex->sampler          = _skr_sampler_cache_acquire(info.sampler);
	out_tex->bind_uid         = _skr_uid_new();

	return skr_err_success;
}

skr_err_ skr_tex_update_external(skr_tex_t* ref_tex, skr_tex_external_update_t update) {
	if (!ref_tex) return skr_err_invalid_parameter;
	if (update.image == VK_NULL_HANDLE) return skr_err_invalid_parameter;

	// Create the new view BEFORE swapping, so the texture never has a null view
	// while the image is valid (prevents races with concurrent readers).
	VkImageView new_view;
	if (update.view != VK_NULL_HANDLE) {
		new_view = update.view;
	} else {
		// A recreated view can't carry this texture's YCbCr conversion, so YUV callers must supply update.view.
		if (ref_tex->ycbcr_conversion != VK_NULL_HANDLE) {
			skr_log(skr_log_warning, "skr_tex_update_external: YUV textures require a caller-supplied view");
			return skr_err_unsupported;
		}

		VkResult vr = _skr_tex_create_view(ref_tex, update.image, _skr_tex_view_type(ref_tex->flags), &new_view);
		if (vr != VK_SUCCESS) {
			skr_log(skr_log_critical, "skr_tex_update_external: vkCreateImageView failed");
			return skr_err_device_error;
		}
	}

	// Swap: update view and image, then defer-destroy the old view
	VkImageView old_view = ref_tex->view;
	ref_tex->view     = new_view;
	ref_tex->image    = update.image;
	ref_tex->bind_uid = _skr_uid_new();

	if (old_view != VK_NULL_HANDLE) {
		_skr_destroy_shared_image_view(old_view);
	}

	// Update layout tracking
	ref_tex->rest_layout    = update.current_layout != VK_IMAGE_LAYOUT_UNDEFINED ? update.current_layout : _skr_tex_rest_layout(ref_tex);
	ref_tex->needs_init     = update.current_layout == VK_IMAGE_LAYOUT_UNDEFINED;

	return skr_err_success;
}

///////////////////////////////////////////////////////////////////////////////
// Explicit external texture functions
///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_tex_create_external_gl(skr_tex_external_gl_info_t info, skr_tex_t* out_tex) {
	if (!out_tex) return skr_err_invalid_parameter;

	if (!_skr_vk.capabilities[skr_capability_external_gl]) {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: no external memory extension available");
		return skr_err_unsupported;
	}

	// Determine which handle type to use based on what the caller provided
	// and what extensions are available
	VkExternalMemoryHandleTypeFlagBits handle_type = 0;
	bool use_fd = false;

	if (info.fd >= 0 && _skr_vk.has_external_memory_fd) {
		handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
		use_fd = true;
	}
#ifdef _WIN32
	else if (info.handle != NULL && _skr_vk.has_external_memory_win32) {
		handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
	}
#endif
	else {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: no valid handle provided or matching extension unavailable");
		return skr_err_invalid_parameter;
	}

	VkFormat vk_format = skr_tex_fmt_to_native(info.format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: unsupported format");
		return skr_err_unsupported;
	}

	*out_tex = (skr_tex_t){0};

	// Determine image type and view type from flags
	VkImageType     image_type = VK_IMAGE_TYPE_2D;
	VkImageViewType view_type  = VK_IMAGE_VIEW_TYPE_2D;
	uint32_t layer_count       = info.array_layers > 0 ? info.array_layers : 1;
	uint32_t depth             = 1;

	if (info.flags & skr_tex_flags_3d) {
		image_type = VK_IMAGE_TYPE_3D;
		view_type  = VK_IMAGE_VIEW_TYPE_3D;
		depth      = info.size.z > 1 ? info.size.z : 1;
		layer_count = 1;
	} else if (info.flags & skr_tex_flags_cubemap) {
		view_type   = VK_IMAGE_VIEW_TYPE_CUBE;
		layer_count = 6;
	} else if ((info.flags & skr_tex_flags_array) || layer_count > 1) {
		view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	}

	uint32_t mip_levels = info.mip_levels > 0 ? info.mip_levels : 1;

	// Create VkImage with external memory info
	VkExternalMemoryImageCreateInfo external_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.handleTypes = handle_type,
	};
	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.pNext         = &external_info,
		.imageType     = image_type,
		.format        = vk_format,
		.extent        = { info.size.x, info.size.y, depth },
		.mipLevels     = mip_levels,
		.arrayLayers   = layer_count,
		.samples       = VK_SAMPLE_COUNT_1_BIT,
		.tiling        = info.linear_tiling ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
		.usage         = info.linear_tiling ? VK_IMAGE_USAGE_SAMPLED_BIT : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT),
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.flags         = (info.flags & skr_tex_flags_cubemap) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
	};

	VkResult vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_gl: vkCreateImage failed: 0x%X", (uint32_t)vr);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Query memory requirements
	VkMemoryRequirements mem_reqs;
	vkGetImageMemoryRequirements(_skr_vk.device, out_tex->image, &mem_reqs);

	// Find compatible memory type
	uint32_t memory_type_index = _skr_mem_find_type(mem_reqs.memoryTypeBits, _skr_mem_usage_gpu);

	if (memory_type_index == UINT32_MAX) {
		skr_log(skr_log_critical, "skr_tex_create_external_gl: no compatible memory type");
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_unsupported;
	}

	// Build the pNext chain for memory import. All import structs are declared
	// at this scope so they remain alive for vkAllocateMemory.
	// Chain: VkMemoryAllocateInfo -> VkMemoryDedicatedAllocateInfo -> VkImportMemory*InfoKHR
	VkImportMemoryFdInfoKHR import_fd = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = handle_type,
		.fd         = info.fd,
	};
#ifdef _WIN32
	VkImportMemoryWin32HandleInfoKHR import_win32 = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
		.handleType = handle_type,
		.handle     = (HANDLE)info.handle,
	};
#endif
	VkMemoryDedicatedAllocateInfo dedicated_info = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
		.pNext = use_fd ? (void*)&import_fd :
#ifdef _WIN32
		         (void*)&import_win32,
#else
		         NULL,
#endif
		.image = info.dedicated ? out_tex->image : VK_NULL_HANDLE,
	};
	VkMemoryAllocateInfo alloc_info = {
		.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext           = &dedicated_info,
		.allocationSize  = info.allocation_size > 0 ? info.allocation_size : mem_reqs.size,
		.memoryTypeIndex = memory_type_index,
	};

	// Note: on success, fd is consumed by vkAllocateMemory and must not be closed.
	// On Windows, the handle is duplicated internally.
	VkDeviceMemory memory;
	vr = vkAllocateMemory(_skr_vk.device, &alloc_info, NULL, &memory);

	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_gl: vkAllocateMemory failed: 0x%X", (uint32_t)vr);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}
	out_tex->mem = _skr_mem_import(memory, alloc_info.allocationSize);
	if (out_tex->mem.block == 0) {
		vkFreeMemory  (_skr_vk.device, memory, NULL);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_out_of_memory;
	}

	vr = vkBindImageMemory(_skr_vk.device, out_tex->image, memory, info.memory_offset);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_gl: vkBindImageMemory failed: 0x%X", (uint32_t)vr);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Determine aspect mask
	VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
	if (_skr_format_is_depth   (vk_format)) { aspect_mask  = VK_IMAGE_ASPECT_DEPTH_BIT;   }
	if (_skr_format_has_stencil(vk_format)) { aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT; }

	// Create image view
	VkImageViewCreateInfo view_info = {
		.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image    = out_tex->image,
		.viewType = view_type,
		.format   = vk_format,
		.subresourceRange = {
			.aspectMask     = aspect_mask,
			.baseMipLevel   = 0,
			.levelCount     = mip_levels,
			.baseArrayLayer = 0,
			.layerCount     = layer_count,
		},
	};

	vr = vkCreateImageView(_skr_vk.device, &view_info, NULL, &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_gl: vkCreateImageView failed: 0x%X", (uint32_t)vr);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Populate texture metadata
	out_tex->size        = (skr_vec3i_t){ info.size.x, info.size.y, (int32_t)depth };
	out_tex->format      = info.format;
	out_tex->flags       = info.flags;
	out_tex->samples     = VK_SAMPLE_COUNT_1_BIT;
	out_tex->mip_levels  = mip_levels;
	out_tex->layer_count = layer_count;
	out_tex->aspect_mask = aspect_mask;
	out_tex->usage       = image_info.usage;
	out_tex->is_external = false;  // We own the imported memory

	// Layout tracking
	out_tex->rest_layout           = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init            = true;
	out_tex->is_transient_discard = false;

	// Sampler
	out_tex->sampler_settings = info.sampler;
	out_tex->sampler          = _skr_sampler_cache_acquire(info.sampler);
	out_tex->bind_uid         = _skr_uid_new();

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	_skr_tex_init(ctx.cmd, out_tex);
	_skr_cmd_release(ctx.cmd);

	return skr_err_success;
}

///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_tex_create_external_dma(skr_tex_external_dma_info_t info, skr_tex_t* out_tex) {
	if (!out_tex) return skr_err_invalid_parameter;

	if (!_skr_vk.capabilities[skr_capability_external_dma]) {
		skr_log(skr_log_warning, "skr_tex_create_external_dma: DMA-BUF extensions not available");
		return skr_err_unsupported;
	}

	if (info.fd < 0) {
		skr_log(skr_log_warning, "skr_tex_create_external_dma: invalid fd");
		return skr_err_invalid_parameter;
	}

	VkFormat vk_format = skr_tex_fmt_to_native(info.format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		skr_log(skr_log_warning, "skr_tex_create_external_dma: unsupported format");
		return skr_err_unsupported;
	}

	*out_tex = (skr_tex_t){0};

	// Build pNext chain: ImageCreateInfo -> ExternalMemory -> FormatList -> DrmModifierExplicit
	VkExternalMemoryImageCreateInfo external_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
	};

	// DRM format modifier requires a format list (VK_KHR_image_format_list)
	VkImageFormatListCreateInfo format_list = {
		.sType           = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
		.pNext           = &external_info,
		.viewFormatCount = 1,
		.pViewFormats    = &vk_format,
	};

	// Plane layout for the modifier
	VkSubresourceLayout plane_layout = {
		.offset   = info.offset,
		.rowPitch = info.row_pitch,
		.size     = 0, // Ignored for single-plane
		.arrayPitch = 0,
		.depthPitch = 0,
	};

	VkImageDrmFormatModifierExplicitCreateInfoEXT drm_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
		.pNext                       = &format_list,
		.drmFormatModifier           = info.drm_modifier,
		.drmFormatModifierPlaneCount = 1,
		.pPlaneLayouts               = &plane_layout,
	};

	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.pNext         = &drm_info,
		.imageType     = VK_IMAGE_TYPE_2D,
		.format        = vk_format,
		.extent        = { info.size.x, info.size.y, 1 },
		.mipLevels     = 1,
		.arrayLayers   = 1,
		.samples       = VK_SAMPLE_COUNT_1_BIT,
		.tiling        = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
		.usage         = VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	VkResult vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_dma: vkCreateImage failed: 0x%X", (uint32_t)vr);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Query memory requirements
	VkMemoryRequirements mem_reqs;
	vkGetImageMemoryRequirements(_skr_vk.device, out_tex->image, &mem_reqs);

	// Find compatible memory type
	uint32_t memory_type_index = _skr_mem_find_type(mem_reqs.memoryTypeBits, _skr_mem_usage_gpu);

	if (memory_type_index == UINT32_MAX) {
		skr_log(skr_log_critical, "skr_tex_create_external_dma: no compatible memory type");
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_unsupported;
	}

	// Import memory from DMA-BUF fd
	VkImportMemoryFdInfoKHR import_fd = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
		.fd         = info.fd,
	};
	VkMemoryDedicatedAllocateInfo dedicated_info = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
		.pNext = &import_fd,
		.image = out_tex->image,
	};
	VkMemoryAllocateInfo alloc_info = {
		.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext           = &dedicated_info,
		.allocationSize  = info.allocation_size > 0 ? info.allocation_size : mem_reqs.size,
		.memoryTypeIndex = memory_type_index,
	};

	VkDeviceMemory memory;
	vr = vkAllocateMemory(_skr_vk.device, &alloc_info, NULL, &memory);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_dma: vkAllocateMemory failed: 0x%X", (uint32_t)vr);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}
	out_tex->mem = _skr_mem_import(memory, alloc_info.allocationSize);
	if (out_tex->mem.block == 0) {
		vkFreeMemory  (_skr_vk.device, memory, NULL);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_out_of_memory;
	}
	// Note: on success, the fd is consumed by vkAllocateMemory and must not be closed

	vr = vkBindImageMemory(_skr_vk.device, out_tex->image, memory, 0);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_dma: vkBindImageMemory failed: 0x%X", (uint32_t)vr);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// For YUV formats, create YCbCr conversion + immutable sampler
	VkSamplerYcbcrConversion ycbcr_conversion = VK_NULL_HANDLE;
	VkSampler                ycbcr_sampler    = VK_NULL_HANDLE;
	VkSamplerYcbcrConversionInfo ycbcr_view_info = {
		.sType      = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
		.conversion = VK_NULL_HANDLE,
	};

	bool is_yuv = _skr_tex_fmt_is_yuv(info.format);
	if (is_yuv) {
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
		ycbcr_view_info.conversion = ycbcr_conversion;
	}

	// Create image view (with YCbCr conversion in pNext for YUV formats)
	VkImageViewCreateInfo view_info = {
		.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.pNext    = is_yuv ? (void*)&ycbcr_view_info : NULL,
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
		skr_log(skr_log_critical, "skr_tex_create_external_dma: vkCreateImageView failed: 0x%X", (uint32_t)vr);
		if (ycbcr_sampler)    vkDestroySampler                (_skr_vk.device, ycbcr_sampler,    NULL);
		if (ycbcr_conversion) vkDestroySamplerYcbcrConversion (_skr_vk.device, ycbcr_conversion, NULL);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Populate texture metadata
	out_tex->size        = (skr_vec3i_t){ info.size.x, info.size.y, 1 };
	out_tex->format      = info.format;
	out_tex->flags       = 0;
	out_tex->samples     = VK_SAMPLE_COUNT_1_BIT;
	out_tex->mip_levels  = 1;
	out_tex->layer_count = 1;
	out_tex->aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
	out_tex->usage       = image_info.usage;
	out_tex->is_external = false; // We own the imported memory

	// Layout tracking
	out_tex->rest_layout           = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init            = true;
	out_tex->is_transient_discard = false;

	// YCbCr tracking
	out_tex->ycbcr_conversion = ycbcr_conversion;
	out_tex->ycbcr_sampler    = ycbcr_sampler;

	// Sampler: use immutable YCbCr sampler for YUV, otherwise use sampler cache
	out_tex->sampler_settings = info.sampler;
	out_tex->sampler          = ycbcr_sampler != VK_NULL_HANDLE ? ycbcr_sampler : _skr_sampler_cache_acquire(info.sampler);
	out_tex->bind_uid         = _skr_uid_new();

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	_skr_tex_init(ctx.cmd, out_tex);
	_skr_cmd_release(ctx.cmd);

	return skr_err_success;
}

///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_tex_create_external_ahb(skr_tex_external_ahb_info_t info, skr_tex_t* out_tex) {
#ifndef __ANDROID__
	(void)info;
	(void)out_tex;
	skr_log(skr_log_warning, "skr_tex_create_external_ahb: not available on this platform");
	return skr_err_unsupported;
#else
	if (!out_tex)              return skr_err_invalid_parameter;
	if (!info.hardware_buffer) return skr_err_invalid_parameter;

	if (!_skr_vk.capabilities[skr_capability_external_ahb]) {
		skr_log(skr_log_warning, "skr_tex_create_external_ahb: VK_ANDROID_external_memory_android_hardware_buffer not available");
		return skr_err_unsupported;
	}

	AHardwareBuffer* ahb = (AHardwareBuffer*)info.hardware_buffer;

	// Get AHardwareBuffer description
	AHardwareBuffer_Desc ahb_desc;
	AHardwareBuffer_describe(ahb, &ahb_desc);

	// Query Vulkan format properties from AHB
	VkAndroidHardwareBufferFormatPropertiesANDROID format_props = {
		.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
	};
	VkAndroidHardwareBufferPropertiesANDROID ahb_props = {
		.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
		.pNext = &format_props,
	};

	VkResult vr = vkGetAndroidHardwareBufferPropertiesANDROID(_skr_vk.device, ahb, &ahb_props);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: vkGetAndroidHardwareBufferPropertiesANDROID failed: 0x%X", (uint32_t)vr);
		return skr_err_device_error;
	}

	// Determine format: use provided, or auto-detect from AHB
	VkFormat vk_format = VK_FORMAT_UNDEFINED;
	if (info.format != skr_tex_fmt_none) {
		vk_format = skr_tex_fmt_to_native(info.format);
	}
	if (vk_format == VK_FORMAT_UNDEFINED) {
		vk_format = format_props.format;
	}

	// For YUV/external-format AHBs, format may be UNDEFINED - that's OK if externalFormat is set
	bool is_external_format = (vk_format == VK_FORMAT_UNDEFINED && format_props.externalFormat != 0);
	if (vk_format == VK_FORMAT_UNDEFINED && !is_external_format) {
		skr_log(skr_log_warning, "skr_tex_create_external_ahb: cannot determine format");
		return skr_err_unsupported;
	}

	skr_tex_fmt_ skr_format = info.format;
	if (skr_format == skr_tex_fmt_none && vk_format != VK_FORMAT_UNDEFINED) {
		skr_format = skr_tex_fmt_from_native(vk_format);
	}

	*out_tex = (skr_tex_t){0};

	// Build pNext chain for image creation
	VkExternalFormatANDROID external_format = {
		.sType          = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
		.externalFormat = format_props.externalFormat,
	};
	VkExternalMemoryImageCreateInfo external_mem_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.pNext       = is_external_format ? &external_format : NULL,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
	};

	VkImageCreateInfo image_info = {
		.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.pNext         = &external_mem_info,
		.imageType     = VK_IMAGE_TYPE_2D,
		.format        = is_external_format ? VK_FORMAT_UNDEFINED : vk_format,
		.extent        = { ahb_desc.width, ahb_desc.height, 1 },
		.mipLevels     = 1,
		.arrayLayers   = ahb_desc.layers > 0 ? ahb_desc.layers : 1,
		.samples       = VK_SAMPLE_COUNT_1_BIT,
		.tiling        = VK_IMAGE_TILING_OPTIMAL,
		.usage         = VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	vr = vkCreateImage(_skr_vk.device, &image_info, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: vkCreateImage failed: 0x%X", (uint32_t)vr);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Import AHB memory (requires dedicated allocation)
	VkImportAndroidHardwareBufferInfoANDROID import_info = {
		.sType  = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
		.buffer = ahb,
	};
	VkMemoryDedicatedAllocateInfo dedicated_info = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
		.pNext = &import_info,
		.image = out_tex->image,
	};

	// Find memory type from AHB-reported bits
	uint32_t memory_type_index = _skr_mem_find_type(ahb_props.memoryTypeBits, _skr_mem_usage_gpu);

	if (memory_type_index == UINT32_MAX) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: no compatible memory type");
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_unsupported;
	}

	VkMemoryAllocateInfo alloc_info = {
		.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext           = &dedicated_info,
		.allocationSize  = ahb_props.allocationSize,
		.memoryTypeIndex = memory_type_index,
	};

	VkDeviceMemory memory;
	vr = vkAllocateMemory(_skr_vk.device, &alloc_info, NULL, &memory);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: vkAllocateMemory failed: 0x%X", (uint32_t)vr);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}
	out_tex->mem = _skr_mem_import(memory, alloc_info.allocationSize);
	if (out_tex->mem.block == 0) {
		vkFreeMemory  (_skr_vk.device, memory, NULL);
		vkDestroyImage(_skr_vk.device, out_tex->image, NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_out_of_memory;
	}

	vr = vkBindImageMemory(_skr_vk.device, out_tex->image, memory, 0);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: vkBindImageMemory failed: 0x%X", (uint32_t)vr);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Acquire AHB reference if we own it
	if (info.owns_buffer) {
		AHardwareBuffer_acquire(ahb);
	}

	// Create YCbCr conversion + immutable sampler for YUV formats. This covers
	// both opaque external formats (VK_FORMAT_UNDEFINED) and known YUV formats
	// (NV12, P010, etc.) that the driver may report for AHB video frames.
	VkSamplerYcbcrConversion ycbcr_conversion = VK_NULL_HANDLE;
	VkSampler                ycbcr_sampler    = VK_NULL_HANDLE;
	VkSamplerYcbcrConversionInfo ycbcr_info   = {
		.sType      = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
		.conversion = VK_NULL_HANDLE,
	};

	bool needs_ycbcr = is_external_format || _skr_tex_fmt_is_yuv(skr_format);
	if (needs_ycbcr) {
		VkExternalFormatANDROID ext_fmt = {
			.sType          = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
			.externalFormat = format_props.externalFormat,
		};

		skr_err_ err = _skr_ycbcr_create(
			is_external_format ? VK_FORMAT_UNDEFINED : vk_format,
			is_external_format ? &ext_fmt             : NULL,
			format_props.suggestedYcbcrModel,
			format_props.suggestedYcbcrRange,
			format_props.samplerYcbcrConversionComponents,
			format_props.suggestedXChromaOffset,
			format_props.suggestedYChromaOffset,
			&ycbcr_conversion,
			&ycbcr_sampler);

		if (err != skr_err_success) {
			if (info.owns_buffer) AHardwareBuffer_release(ahb);
			_skr_mem_free(out_tex->mem);
			vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
			*out_tex = (skr_tex_t){0};
			return err;
		}

		ycbcr_info.conversion = ycbcr_conversion;
	}

	// Create image view
	uint32_t layer_count = ahb_desc.layers > 0 ? ahb_desc.layers : 1;

	VkImageViewCreateInfo view_info = {
		.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image    = out_tex->image,
		.viewType = layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
		.format   = is_external_format ? VK_FORMAT_UNDEFINED : vk_format,
		.subresourceRange = {
			.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel   = 0,
			.levelCount     = 1,
			.baseArrayLayer = 0,
			.layerCount     = layer_count,
		},
	};

	// Attach YCbCr conversion info to the view for any YUV format
	if (needs_ycbcr) {
		view_info.pNext = &ycbcr_info;
	}

	vr = vkCreateImageView(_skr_vk.device, &view_info, NULL, &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "skr_tex_create_external_ahb: vkCreateImageView failed: 0x%X", (uint32_t)vr);
		if (ycbcr_sampler)    vkDestroySampler                (_skr_vk.device, ycbcr_sampler,    NULL);
		if (ycbcr_conversion) vkDestroySamplerYcbcrConversion (_skr_vk.device, ycbcr_conversion, NULL);
		if (info.owns_buffer) AHardwareBuffer_release(ahb);
		_skr_mem_free(out_tex->mem);
		vkDestroyImage(_skr_vk.device, out_tex->image,  NULL);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	// Store metadata
	out_tex->size        = (skr_vec3i_t){ (int32_t)ahb_desc.width, (int32_t)ahb_desc.height, 1 };
	out_tex->format      = skr_format;
	out_tex->flags       = layer_count > 1 ? skr_tex_flags_array : skr_tex_flags_none;
	out_tex->samples     = VK_SAMPLE_COUNT_1_BIT;
	out_tex->mip_levels  = 1;
	out_tex->layer_count = layer_count;
	out_tex->aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
	out_tex->usage       = image_info.usage;
	out_tex->is_external = false;  // We own the imported memory

	// AHB tracking
	out_tex->ahb_handle      = info.hardware_buffer;
	out_tex->owns_ahb        = info.owns_buffer;
	out_tex->ycbcr_conversion = ycbcr_conversion;
	out_tex->ycbcr_sampler    = ycbcr_sampler;

	// Layout tracking
	out_tex->rest_layout           = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init            = true;
	out_tex->is_transient_discard = false;

	// Sampler: use the YCbCr immutable sampler if created, otherwise use the sampler cache
	if (ycbcr_sampler != VK_NULL_HANDLE) {
		out_tex->sampler_settings = info.sampler;
		out_tex->sampler          = ycbcr_sampler;
	} else {
		out_tex->sampler_settings = info.sampler;
		out_tex->sampler          = _skr_sampler_cache_acquire(info.sampler);
	}
	out_tex->bind_uid = _skr_uid_new();

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	_skr_tex_init(ctx.cmd, out_tex);
	_skr_cmd_release(ctx.cmd);

	return skr_err_success;
#endif // __ANDROID__
}
