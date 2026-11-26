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
// Memory imports: GL, DMA-BUF and Android hardware buffers
///////////////////////////////////////////////////////////////////////////////

// What one import path brings: the image it describes, the memory it hands
// over, and how to view and sample the result
typedef struct {
	const char*                   caller;          // for logs
	VkImageCreateInfo             image;           // its pNext chain built by the caller
	const void*                   memory_import;   // VkImport*Info chain for vkAllocateMemory
	bool                          dedicated;
	uint32_t                      memory_type_bits; // 0 = the image's own requirements
	VkDeviceSize                  allocation_size;  // 0 = the image's own requirements
	VkDeviceSize                  memory_offset;
	VkImageViewType               view_type;
	VkImageAspectFlags            aspect_mask;
	bool                          ycbcr;
	const void*                   ycbcr_pnext;      // VkExternalFormatANDROID for an opaque format
	VkSamplerYcbcrModelConversion ycbcr_model;
	VkSamplerYcbcrRange           ycbcr_range;
	VkComponentMapping            ycbcr_components;
	VkChromaLocation              ycbcr_x_chroma;
	VkChromaLocation              ycbcr_y_chroma;
	skr_tex_fmt_                  format;
	skr_tex_flags_                flags;
	skr_tex_sampler_t             sampler;
} _skr_tex_import_t;

// Frees whatever a failed import created, newest first
static void _skr_tex_import_undo(skr_tex_t* ref_tex) {
	if (ref_tex->view             != VK_NULL_HANDLE) vkDestroyImageView             (_skr_vk.device, ref_tex->view,             NULL);
	if (ref_tex->ycbcr_sampler    != VK_NULL_HANDLE) vkDestroySampler               (_skr_vk.device, ref_tex->ycbcr_sampler,    NULL);
	if (ref_tex->ycbcr_conversion != VK_NULL_HANDLE) vkDestroySamplerYcbcrConversion(_skr_vk.device, ref_tex->ycbcr_conversion, NULL);
	if (ref_tex->mem.block        != 0)              _skr_mem_free(ref_tex->mem);
	if (ref_tex->image            != VK_NULL_HANDLE) vkDestroyImage                 (_skr_vk.device, ref_tex->image,            NULL);
	*ref_tex = (skr_tex_t){0};
}

static skr_err_ _skr_tex_import(const _skr_tex_import_t* import, skr_tex_t* out_tex) {
	*out_tex = (skr_tex_t){0};

	VkResult vr = vkCreateImage(_skr_vk.device, &import->image, NULL, &out_tex->image);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "%s: vkCreateImage failed: 0x%X", import->caller, (uint32_t)vr);
		*out_tex = (skr_tex_t){0};
		return skr_err_device_error;
	}

	VkMemoryRequirements reqs;
	vkGetImageMemoryRequirements(_skr_vk.device, out_tex->image, &reqs);
	uint32_t memory_type = _skr_mem_find_type(import->memory_type_bits != 0 ? import->memory_type_bits : reqs.memoryTypeBits, _skr_mem_usage_gpu);
	if (memory_type == UINT32_MAX) {
		skr_log(skr_log_critical, "%s: no compatible memory type", import->caller);
		_skr_tex_import_undo(out_tex);
		return skr_err_unsupported;
	}

	// On success the handle belongs to the memory: an fd is consumed, a Win32 handle duplicated
	VkMemoryDedicatedAllocateInfo dedicated = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
		.pNext = import->memory_import,
		.image = import->dedicated ? out_tex->image : VK_NULL_HANDLE,
	};
	VkMemoryAllocateInfo alloc = {
		.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext           = &dedicated,
		.allocationSize  = import->allocation_size > 0 ? import->allocation_size : reqs.size,
		.memoryTypeIndex = memory_type,
	};
	VkDeviceMemory memory;
	vr = vkAllocateMemory(_skr_vk.device, &alloc, NULL, &memory);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "%s: vkAllocateMemory failed: 0x%X", import->caller, (uint32_t)vr);
		_skr_tex_import_undo(out_tex);
		return skr_err_device_error;
	}
	out_tex->mem = _skr_mem_import(memory, alloc.allocationSize);
	if (out_tex->mem.block == 0) {
		vkFreeMemory(_skr_vk.device, memory, NULL);
		_skr_tex_import_undo(out_tex);
		return skr_err_out_of_memory;
	}
	vr = vkBindImageMemory(_skr_vk.device, out_tex->image, memory, import->memory_offset);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "%s: vkBindImageMemory failed: 0x%X", import->caller, (uint32_t)vr);
		_skr_tex_import_undo(out_tex);
		return skr_err_device_error;
	}

	VkSamplerYcbcrConversionInfo ycbcr_view = { .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO };
	if (import->ycbcr) {
		skr_err_ err = _skr_ycbcr_create(import->image.format, import->ycbcr_pnext, import->ycbcr_model, import->ycbcr_range,
			import->ycbcr_components, import->ycbcr_x_chroma, import->ycbcr_y_chroma, &out_tex->ycbcr_conversion, &out_tex->ycbcr_sampler);
		if (err != skr_err_success) {
			_skr_tex_import_undo(out_tex);
			return err;
		}
		ycbcr_view.conversion = out_tex->ycbcr_conversion;
	}

	vr = vkCreateImageView(_skr_vk.device, &(VkImageViewCreateInfo){
		.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.pNext            = import->ycbcr ? &ycbcr_view : NULL,
		.image            = out_tex->image,
		.viewType         = import->view_type,
		.format           = import->image.format,
		.subresourceRange = { import->aspect_mask, 0, import->image.mipLevels, 0, import->image.arrayLayers },
	}, NULL, &out_tex->view);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "%s: vkCreateImageView failed: 0x%X", import->caller, (uint32_t)vr);
		out_tex->view = VK_NULL_HANDLE;
		_skr_tex_import_undo(out_tex);
		return skr_err_device_error;
	}

	out_tex->size             = (skr_vec3i_t){ (int32_t)import->image.extent.width, (int32_t)import->image.extent.height, (int32_t)import->image.extent.depth };
	out_tex->format           = import->format;
	out_tex->flags            = import->flags;
	out_tex->samples          = VK_SAMPLE_COUNT_1_BIT;
	out_tex->mip_levels       = import->image.mipLevels;
	out_tex->layer_count      = import->image.arrayLayers;
	out_tex->aspect_mask      = import->aspect_mask;
	out_tex->usage            = import->image.usage;
	out_tex->rest_layout      = _skr_tex_rest_layout(out_tex);
	out_tex->needs_init       = true;
	out_tex->sampler_settings = import->sampler;
	out_tex->sampler          = out_tex->ycbcr_sampler != VK_NULL_HANDLE ? out_tex->ycbcr_sampler : _skr_sampler_cache_acquire(import->sampler);
	out_tex->bind_uid         = _skr_uid_new();

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();
	_skr_tex_init(ctx.cmd, out_tex);
	_skr_cmd_release(ctx.cmd);
	return skr_err_success;
}

skr_err_ skr_tex_create_external_gl(skr_tex_external_gl_info_t info, skr_tex_t* out_tex) {
	if (!out_tex) return skr_err_invalid_parameter;

	if (!_skr_vk.capabilities[skr_capability_external_gl]) {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: no external memory extension available");
		return skr_err_unsupported;
	}

	// The handle the caller provided picks the import, when its extension is there
	VkImportMemoryFdInfoKHR import_fd = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
		.fd         = info.fd,
	};
#ifdef _WIN32
	VkImportMemoryWin32HandleInfoKHR import_win32 = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
		.handle     = (HANDLE)info.handle,
	};
#endif
	const void*                        memory_import = NULL;
	VkExternalMemoryHandleTypeFlagBits handle_type   = 0;
	if (info.fd >= 0 && _skr_vk.has_external_memory_fd) {
		memory_import = &import_fd;
		handle_type   = import_fd.handleType;
	}
#ifdef _WIN32
	else if (info.handle != NULL && _skr_vk.has_external_memory_win32) {
		memory_import = &import_win32;
		handle_type   = import_win32.handleType;
	}
#endif
	if (memory_import == NULL) {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: no valid handle provided or matching extension unavailable");
		return skr_err_invalid_parameter;
	}

	VkFormat vk_format = skr_tex_fmt_to_native(info.format);
	if (vk_format == VK_FORMAT_UNDEFINED) {
		skr_log(skr_log_warning, "skr_tex_create_external_gl: unsupported format");
		return skr_err_unsupported;
	}

	VkImageType     image_type  = VK_IMAGE_TYPE_2D;
	VkImageViewType view_type   = VK_IMAGE_VIEW_TYPE_2D;
	uint32_t        layer_count = info.array_layers > 0 ? info.array_layers : 1;
	uint32_t        depth       = 1;
	if (info.flags & skr_tex_flags_3d) {
		image_type  = VK_IMAGE_TYPE_3D;
		view_type   = VK_IMAGE_VIEW_TYPE_3D;
		depth       = info.size.z > 1 ? info.size.z : 1;
		layer_count = 1;
	} else if (info.flags & skr_tex_flags_cubemap) {
		view_type   = VK_IMAGE_VIEW_TYPE_CUBE;
		layer_count = 6;
	} else if ((info.flags & skr_tex_flags_array) || layer_count > 1) {
		view_type   = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	}

	VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
	if (_skr_format_is_depth   (vk_format)) aspect_mask  = VK_IMAGE_ASPECT_DEPTH_BIT;
	if (_skr_format_has_stencil(vk_format)) aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;

	VkExternalMemoryImageCreateInfo external_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.handleTypes = handle_type,
	};
	return _skr_tex_import(&(_skr_tex_import_t){
		.caller = "skr_tex_create_external_gl",
		.image  = {
			.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.pNext         = &external_info,
			.flags         = (info.flags & skr_tex_flags_cubemap) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
			.imageType     = image_type,
			.format        = vk_format,
			.extent        = { info.size.x, info.size.y, depth },
			.mipLevels     = info.mip_levels > 0 ? info.mip_levels : 1,
			.arrayLayers   = layer_count,
			.samples       = VK_SAMPLE_COUNT_1_BIT,
			.tiling        = info.linear_tiling ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
			.usage         = info.linear_tiling ? VK_IMAGE_USAGE_SAMPLED_BIT : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT),
			.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		},
		.memory_import   = memory_import,
		.dedicated       = info.dedicated,
		.allocation_size = info.allocation_size,
		.memory_offset   = info.memory_offset,
		.view_type       = view_type,
		.aspect_mask     = aspect_mask,
		.format          = info.format,
		.flags           = info.flags,
		.sampler         = info.sampler,
	}, out_tex);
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

	// A DRM format modifier needs a format list (VK_KHR_image_format_list)
	VkExternalMemoryImageCreateInfo external_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
	};
	VkImageFormatListCreateInfo format_list = {
		.sType           = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
		.pNext           = &external_info,
		.viewFormatCount = 1,
		.pViewFormats    = &vk_format,
	};
	VkSubresourceLayout plane_layout = {
		.offset   = info.offset,
		.rowPitch = info.row_pitch,
	};
	VkImageDrmFormatModifierExplicitCreateInfoEXT drm_info = {
		.sType                       = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
		.pNext                       = &format_list,
		.drmFormatModifier           = info.drm_modifier,
		.drmFormatModifierPlaneCount = 1,
		.pPlaneLayouts               = &plane_layout,
	};
	VkImportMemoryFdInfoKHR import_fd = {
		.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
		.fd         = info.fd,
	};
	return _skr_tex_import(&(_skr_tex_import_t){
		.caller = "skr_tex_create_external_dma",
		.image  = {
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
		},
		.memory_import    = &import_fd,
		.dedicated        = true,
		.allocation_size  = info.allocation_size,
		.view_type        = VK_IMAGE_VIEW_TYPE_2D,
		.aspect_mask      = VK_IMAGE_ASPECT_COLOR_BIT,
		.ycbcr            = _skr_tex_fmt_is_yuv(info.format),
		.ycbcr_model      = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
		.ycbcr_range      = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
		.ycbcr_components = { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
		.ycbcr_x_chroma   = VK_CHROMA_LOCATION_COSITED_EVEN,
		.ycbcr_y_chroma   = VK_CHROMA_LOCATION_COSITED_EVEN,
		.format           = info.format,
		.flags            = skr_tex_flags_none,
		.sampler          = info.sampler,
	}, out_tex);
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

	AHardwareBuffer*     ahb = (AHardwareBuffer*)info.hardware_buffer;
	AHardwareBuffer_Desc ahb_desc;
	AHardwareBuffer_describe(ahb, &ahb_desc);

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

	// The caller's format, else the buffer's own. An opaque external format
	// (video, mostly) stays UNDEFINED and samples through its YCbCr conversion.
	VkFormat vk_format = info.format != skr_tex_fmt_none ? skr_tex_fmt_to_native(info.format) : VK_FORMAT_UNDEFINED;
	if (vk_format == VK_FORMAT_UNDEFINED) vk_format = format_props.format;
	bool is_external_format = vk_format == VK_FORMAT_UNDEFINED && format_props.externalFormat != 0;
	if (vk_format == VK_FORMAT_UNDEFINED && !is_external_format) {
		skr_log(skr_log_warning, "skr_tex_create_external_ahb: cannot determine format");
		return skr_err_unsupported;
	}
	skr_tex_fmt_ skr_format = info.format;
	if (skr_format == skr_tex_fmt_none && vk_format != VK_FORMAT_UNDEFINED)
		skr_format = skr_tex_fmt_from_native(vk_format);

	VkExternalFormatANDROID external_format = {
		.sType          = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
		.externalFormat = format_props.externalFormat,
	};
	VkExternalMemoryImageCreateInfo external_mem_info = {
		.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.pNext       = is_external_format ? &external_format : NULL,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
	};
	VkImportAndroidHardwareBufferInfoANDROID import_info = {
		.sType  = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
		.buffer = ahb,
	};
	uint32_t layer_count = ahb_desc.layers > 0 ? ahb_desc.layers : 1;
	skr_err_ err = _skr_tex_import(&(_skr_tex_import_t){
		.caller = "skr_tex_create_external_ahb",
		.image  = {
			.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.pNext         = &external_mem_info,
			.imageType     = VK_IMAGE_TYPE_2D,
			.format        = is_external_format ? VK_FORMAT_UNDEFINED : vk_format,
			.extent        = { ahb_desc.width, ahb_desc.height, 1 },
			.mipLevels     = 1,
			.arrayLayers   = layer_count,
			.samples       = VK_SAMPLE_COUNT_1_BIT,
			.tiling        = VK_IMAGE_TILING_OPTIMAL,
			.usage         = VK_IMAGE_USAGE_SAMPLED_BIT,
			.sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		},
		.memory_import    = &import_info,
		.dedicated        = true,
		.memory_type_bits = ahb_props.memoryTypeBits,
		.allocation_size  = ahb_props.allocationSize,
		.view_type        = layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
		.aspect_mask      = VK_IMAGE_ASPECT_COLOR_BIT,
		// Opaque formats, and the YUV formats drivers report for video frames
		.ycbcr            = is_external_format || _skr_tex_fmt_is_yuv(skr_format),
		.ycbcr_pnext      = is_external_format ? &external_format : NULL,
		.ycbcr_model      = format_props.suggestedYcbcrModel,
		.ycbcr_range      = format_props.suggestedYcbcrRange,
		.ycbcr_components = format_props.samplerYcbcrConversionComponents,
		.ycbcr_x_chroma   = format_props.suggestedXChromaOffset,
		.ycbcr_y_chroma   = format_props.suggestedYChromaOffset,
		.format           = skr_format,
		.flags            = layer_count > 1 ? skr_tex_flags_array : skr_tex_flags_none,
		.sampler          = info.sampler,
	}, out_tex);
	if (err != skr_err_success) return err;

	if (info.owns_buffer) AHardwareBuffer_acquire(ahb);
	out_tex->ahb_handle = info.hardware_buffer;
	out_tex->owns_ahb   = info.owns_buffer;
	return skr_err_success;
#endif // __ANDROID__
}
