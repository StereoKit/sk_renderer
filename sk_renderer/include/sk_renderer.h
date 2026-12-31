// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "sksc_file.h"

// Symbol visibility macros
#if defined(_WIN32) || defined(_WIN64)
	#ifdef SKR_BUILD_SHARED
		#define SKR_API __declspec(dllexport)
	#else
		#define SKR_API
	#endif
#elif defined(__GNUC__) || defined(__clang__)
	#define SKR_API __attribute__((visibility("default")))
#else
	#define SKR_API
#endif

// The graphics backend is a build-time choice, normally propagated by CMake as
// a PUBLIC compile definition (SKR_VK or SKR_WEBGPU). When neither is defined,
// such as when these headers are consumed without the CMake target, default to
// Vulkan.
#if !defined(SKR_VK) && !defined(SKR_WEBGPU)
	#define SKR_VK
#endif
#if defined(SKR_VK) && defined(SKR_WEBGPU)
	#error "SKR_VK and SKR_WEBGPU are mutually exclusive, pick one backend"
#endif

///////////////////////////////////////////////////////////////////////////////

typedef struct skr_vec2_t {
	float x;
	float y;
} skr_vec2_t;

typedef struct skr_vec3_t {
	float x;
	float y;
	float z;
} skr_vec3_t;

typedef struct skr_vec4_t {
	float x;
	float y;
	float z;
	float w;
} skr_vec4_t;

typedef struct skr_vec2i_t {
	int32_t x;
	int32_t y;
} skr_vec2i_t;

typedef struct skr_vec3i_t {
	int32_t x;
	int32_t y;
	int32_t z;
} skr_vec3i_t;

typedef struct skr_vec4i_t {
	int32_t x;
	int32_t y;
	int32_t z;
	int32_t w;
} skr_vec4i_t;

typedef struct skr_quat_t {
	float x;
	float y;
	float z;
	float w;
} skr_quat_t;

typedef struct skr_matrix {
    // row-major
	float m[16];
} skr_matrix_t;

typedef struct skr_rect_t {
	float x;
	float y;
	float w;
	float h;
} skr_rect_t;

typedef struct skr_recti_t {
	int32_t x;
	int32_t y;
	int32_t w;
	int32_t h;
} skr_recti_t;

///////////////////////////////////////////////////////////////////////////////

typedef enum skr_err_ {
	skr_err_success           =  1, // Success code (positive)
	skr_err_failure           =  0, // General failure (zero)
	skr_err_out_of_memory     = -1, // malloc/calloc/realloc failure
	skr_err_invalid_parameter = -2, // NULL pointer, zero size, invalid arguments
	skr_err_unsupported       = -3, // Unsupported format, feature, or operation
	skr_err_device_error      = -4, // GPU/Vulkan error
} skr_err_;

typedef enum skr_future_state_ {
	skr_future_state_failed  = -1, // Can't complete, like work still pending when sk_renderer shut down
	skr_future_state_none    =  0, // Not a valid future, counts as done
	skr_future_state_pending =  1,
	skr_future_state_ready   =  2,
} skr_future_state_;

///////////////////////////////////////////////////////////////////////////////

typedef enum skr_buffer_type_ {
	skr_buffer_type_vertex   = 1 << 0,  // Vertex buffer (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
	skr_buffer_type_index    = 1 << 1,  // Index buffer (VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
	skr_buffer_type_constant = 1 << 2,  // Constant/uniform buffer (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
	skr_buffer_type_storage  = 1 << 3,  // Storage buffer (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) - compute, instance data, etc.
} skr_buffer_type_;

typedef enum skr_use_ {
	skr_use_static        = 1 << 1,
	skr_use_dynamic       = 1 << 2,
	skr_use_compute_read  = 1 << 3,
	skr_use_compute_write = 1 << 4,
	skr_use_compute_readwrite = skr_use_compute_read | skr_use_compute_write,
	skr_use_uninitialized = 1 << 5,  // Created without data, skip zeroing; contents start undefined (WebGPU always zeroes)
	skr_use_readback      = 1 << 6,  // GPU writes, skr_buffer_peek reads: CPU-cached memory where the device has it, for fast CPU reads. Not with dynamic
	skr_use_export        = 1 << 7,  // Its own device memory, which skr_buffer_dma_fd shares as a DMA-BUF. Add readback when its reader is a CPU. Not with dynamic. Vulkan only
} skr_use_;

typedef enum skr_tex_fmt_ {
	skr_tex_fmt_none = 0,

	// 4-channel 8-bit color
	skr_tex_fmt_rgba32_srgb,
	skr_tex_fmt_rgba32,
	skr_tex_fmt_bgra32_srgb,
	skr_tex_fmt_bgra32,

	// 4-channel 16-bit color
	skr_tex_fmt_rgba64un,
	skr_tex_fmt_rgba64sn,
	skr_tex_fmt_rgba64ui,
	skr_tex_fmt_rgba64si,
	skr_tex_fmt_rgba64f,

	// 4-channel 32-bit color
	skr_tex_fmt_rgba128f,

	// Packed 32-bit color
	skr_tex_fmt_rg11b10uf,
	skr_tex_fmt_rgb10a2,
	skr_tex_fmt_rgb9e5uf,

	// 1-channel 8-bit
	skr_tex_fmt_r8,
	skr_tex_fmt_r8sn,
	skr_tex_fmt_r8ui,
	skr_tex_fmt_r8si,
	skr_tex_fmt_r8_srgb,

	// 2-channel 8-bit
	skr_tex_fmt_r8g8,

	// 1-channel 16-bit
	skr_tex_fmt_r16,
	skr_tex_fmt_r16sn,
	skr_tex_fmt_r16ui,
	skr_tex_fmt_r16si,
	skr_tex_fmt_r16f,

	// 1-channel 32-bit
	skr_tex_fmt_r32ui,
	skr_tex_fmt_r32si,
	skr_tex_fmt_r32f,

	// Depth / stencil
	skr_tex_fmt_depth16,
	skr_tex_fmt_depth16s8,
	skr_tex_fmt_depth24s8,
	skr_tex_fmt_depth32,
	skr_tex_fmt_depth32s8,

	// BC compressed (desktop / console)
	skr_tex_fmt_bc1_rgb_srgb,
	skr_tex_fmt_bc1_rgb,
	skr_tex_fmt_bc1_rgba_srgb,
	skr_tex_fmt_bc1_rgba,
	skr_tex_fmt_bc2_rgba_srgb,
	skr_tex_fmt_bc2_rgba,
	skr_tex_fmt_bc3_rgba_srgb,
	skr_tex_fmt_bc3_rgba,
	skr_tex_fmt_bc4_r,
	skr_tex_fmt_bc4_rsn,
	skr_tex_fmt_bc5_rg,
	skr_tex_fmt_bc5_rgsn,
	skr_tex_fmt_bc6h_rgbuf,
	skr_tex_fmt_bc6h_rgbf,
	skr_tex_fmt_bc7_rgba_srgb,
	skr_tex_fmt_bc7_rgba,

	// ETC / EAC compressed (mobile)
	skr_tex_fmt_etc1_rgb,
	skr_tex_fmt_etc1_rgb_srgb,
	skr_tex_fmt_etc2_rgba_srgb,
	skr_tex_fmt_etc2_rgba,
	skr_tex_fmt_etc2_r11,
	skr_tex_fmt_etc2_rg11,

	// PVRTC compressed (PowerVR)
	skr_tex_fmt_pvrtc1_rgb_srgb,
	skr_tex_fmt_pvrtc1_rgb,
	skr_tex_fmt_pvrtc1_rgba_srgb,
	skr_tex_fmt_pvrtc1_rgba,
	skr_tex_fmt_pvrtc2_rgba_srgb,
	skr_tex_fmt_pvrtc2_rgba,

	// ASTC compressed
	skr_tex_fmt_astc4x4_rgba_srgb,
	skr_tex_fmt_astc4x4_rgba,
	skr_tex_fmt_astc6x6_rgba_srgb,
	skr_tex_fmt_astc6x6_rgba,
	skr_tex_fmt_astc8x8_rgba_hdr,  // Alpha may sample as 1, where the GPU decodes HDR ASTC to shared exponent

	// ATC compressed (Adreno)
	skr_tex_fmt_atc_rgb,
	skr_tex_fmt_atc_rgba,

	// YUV / multi-plane formats (require VkSamplerYcbcrConversion, read-only sampling)
	skr_tex_fmt_nv12,    // 2-plane 4:2:0: Y (8-bit) + interleaved UV (8-bit). Most common HW video decoder output.
	skr_tex_fmt_p010,    // 2-plane 4:2:0: Y (10-bit) + interleaved UV (10-bit). 10-bit HDR video.
	skr_tex_fmt_yuv420p, // 3-plane 4:2:0: Y + U + V (all 8-bit). Planar YUV, less common in HW paths.

	// Compatibility aliases
	skr_tex_fmt_rgba32_linear = skr_tex_fmt_rgba32,
	skr_tex_fmt_bgra32_linear = skr_tex_fmt_bgra32,
} skr_tex_fmt_;

typedef enum skr_tex_flags_ {
	skr_tex_flags_none      = 0,
	skr_tex_flags_readable  = 1 << 0,
	skr_tex_flags_writeable = 1 << 1,
	skr_tex_flags_dynamic   = 1 << 2,
	skr_tex_flags_gen_mips  = 1 << 3,
	skr_tex_flags_array     = 1 << 4,
	skr_tex_flags_3d        = 1 << 5,
	skr_tex_flags_in_tile_msaa = 1 << 6,
	skr_tex_flags_compute          = 1 << 7,  // For compute shader RWTexture (storage image)
	skr_tex_flags_cubemap          = 1 << 8,  // Cubemap texture (requires 6 array layers)
	skr_tex_flags_input_attachment = 1 << 9,  // Used as input attachment in subpass (SubpassInput)
	skr_tex_flags_uninitialized    = 1 << 10, // Created without data, skip zeroing; contents start undefined (WebGPU always zeroes)
} skr_tex_flags_;

typedef enum skr_tex_sample_ {
	skr_tex_sample_linear = 0,
	skr_tex_sample_point,
	skr_tex_sample_anisotropic
} skr_tex_sample_;

typedef enum skr_tex_address_ {
	skr_tex_address_wrap = 0,
	skr_tex_address_clamp,
	skr_tex_address_mirror,
} skr_tex_address_;

typedef enum skr_mip_filter_ {
	skr_mip_filter_default = 0,     // vkCmdBlitImage with linear filtering
	skr_mip_filter_alpha_weighted,  // Compute shader with alpha-weighted averaging
	skr_mip_filter_sdf,             // Compute shader optimized for SDF data
} skr_mip_filter_;

typedef enum skr_compare_ {
	skr_compare_none = 0,
	skr_compare_less,
	skr_compare_less_or_eq,
	skr_compare_greater,
	skr_compare_greater_or_eq,
	skr_compare_equal,
	skr_compare_not_equal,
	skr_compare_always,
	skr_compare_never,
} skr_compare_;

typedef enum skr_blend_factor_ {
	skr_blend_zero = 0,
	skr_blend_one,
	skr_blend_src_color,
	skr_blend_one_minus_src_color,
	skr_blend_dst_color,
	skr_blend_one_minus_dst_color,
	skr_blend_src_alpha,
	skr_blend_one_minus_src_alpha,
	skr_blend_dst_alpha,
	skr_blend_one_minus_dst_alpha,
	skr_blend_constant_color,
	skr_blend_one_minus_constant_color,
	skr_blend_constant_alpha,
	skr_blend_one_minus_constant_alpha,
	skr_blend_src_alpha_saturate,
	skr_blend_src1_color,
	skr_blend_one_minus_src1_color,
	skr_blend_src1_alpha,
	skr_blend_one_minus_src1_alpha,
} skr_blend_factor_;

typedef enum skr_blend_op_ {
	skr_blend_op_add = 0,
	skr_blend_op_subtract,
	skr_blend_op_reverse_subtract,
	skr_blend_op_min,
	skr_blend_op_max,
} skr_blend_op_;

typedef enum skr_stencil_op_ {
	skr_stencil_op_keep = 0,
	skr_stencil_op_zero,
	skr_stencil_op_replace,
	skr_stencil_op_increment_clamp,
	skr_stencil_op_decrement_clamp,
	skr_stencil_op_invert,
	skr_stencil_op_increment_wrap,
	skr_stencil_op_decrement_wrap,
} skr_stencil_op_;

typedef enum skr_write_ {
	skr_write_r       = 1 << 0,
	skr_write_g       = 1 << 1,
	skr_write_b       = 1 << 2,
	skr_write_a       = 1 << 3,
	skr_write_depth   = 1 << 4,
	skr_write_stencil = 1 << 5,
	skr_write_none    = 1 << 6,
	skr_write_rgba    = skr_write_r | skr_write_g | skr_write_b | skr_write_a,
	skr_write_default = skr_write_r | skr_write_g | skr_write_b | skr_write_a | skr_write_depth
} skr_write_;

typedef enum skr_cull_ {
	skr_cull_back = 0,
	skr_cull_front,
	skr_cull_none,
} skr_cull_;

typedef enum skr_index_fmt_ {
	skr_index_fmt_u16,
	skr_index_fmt_u32,
} skr_index_fmt_;

typedef enum skr_log_ {
	skr_log_info,
	skr_log_warning,
	skr_log_critical,
} skr_log_;

typedef enum skr_capability_ {
	skr_capability_external_vk,  // Same-device VkImage import (always true on Vulkan)
	skr_capability_external_gl,  // GL interop via external memory FD/Win32
	skr_capability_external_ahb, // Android Hardware Buffer
	skr_capability_external_dma, // DMA-BUF via VK_EXT_external_memory_dma_buf
	skr_capability_vk_video,     // Vulkan video decode (VK_KHR_video_decode_queue)
	skr_capability_presentation, // Window-system presentation (VK_KHR_surface + VK_KHR_swapchain). False on headless ICDs.
	skr_capability_gpu_timing,   // GPU timestamps, so frame GPU time and skr_gpu_scope_begin results are real rather than zero
	skr_capability_max           // Must be last - array size
} skr_capability_;

// Attachment load behavior. Omitting a bit means LOAD, the most expensive
// option, a full attachment load plus a barrier to make that load valid.
typedef enum skr_clear_ {
	skr_clear_none          = 0,
	skr_clear_color         = 1 << 0,
	skr_clear_depth         = 1 << 1, // Clears depth to clear_depth. Without it, a readable depth keeps its contents; other depth isn't stored between passes, so it clears anyway.
	skr_clear_stencil       = 1 << 2, // Same rule as depth
	skr_clear_color_discard = 1 << 3, // Start with undefined color instead of loading. Cheapest for an attachment the pass fully covers. Ignored if skr_clear_color is set.
	skr_clear_all           = skr_clear_color | skr_clear_depth | skr_clear_stencil,
} skr_clear_;

typedef enum skr_acquire_ {
	skr_acquire_success      = 1,   // Successfully acquired image
	skr_acquire_not_ready    = 0,   // Swapchain minimized/not ready (skip frame)
	skr_acquire_needs_resize = -1,  // Swapchain out of date, needs resize
	skr_acquire_surface_lost = -2,  // Surface lost, needs recreation
	skr_acquire_error        = -3,  // General error
} skr_acquire_;

typedef enum skr_present_mode_ {
	skr_present_mode_default = 0,  // Vulkan: fifo_relaxed where the surface offers it, else fifo. WebGPU: fifo
	skr_present_mode_fifo,         // vsync; a late frame waits for the next vblank
	skr_present_mode_fifo_relaxed, // vsync; a late frame tears rather than waits
	skr_present_mode_mailbox,      // vsync; always the newest frame, the ones in between are dropped
	skr_present_mode_immediate,    // no vsync
	skr_present_mode_max,
} skr_present_mode_;

// Where a present's display_ns came from. Higher ranks are more trustworthy,
// and a slot only ever upgrades.
typedef enum skr_timing_source_ {
	skr_timing_source_none = 0, // no display signal at all, display_ns is 0
	skr_timing_source_coarse,   // the image had already been released when the app looked: displayed at or before display_ns
	skr_timing_source_vblank,   // placed on the window system's vblank grid, one present per vblank from its submission on: a deep queue reads early
	skr_timing_source_estimate, // a blocking acquire returned: displayed at about display_ns
	skr_timing_source_reported, // the presentation engine reported the vblank itself
} skr_timing_source_;

// One entry of a surface's presentation timeline, one per skr_surface_present.
// Times are ns on the skr_time_now_ns clock; a stage the platform can't
// report stays 0.
typedef struct skr_present_info_t {
	uint64_t           id;             // monotonic per surface, starts at 1
	uint64_t           cpu_present_ns; // skr_surface_present was called
	uint64_t           gpu_done_ns;    // rendering into the image completed
	uint64_t           queued_ns;      // the presentation engine picked the request up
	uint64_t           display_ns;     // first pixel visible, or the best the source allows
	skr_timing_source_ source;
} skr_present_info_t;

// Arguments of one indirect draw, as a GPU buffer holds them for
// skr_render_list_add_indirect. Keep first_instance at 0: devices without
// drawIndirectFirstInstance, and WebGPU without indirect-first-instance, don't
// support others.
typedef struct skr_draw_indexed_args_t {
	uint32_t index_count;
	uint32_t instance_count;
	uint32_t first_index;
	int32_t  vertex_offset;
	uint32_t first_instance;
} skr_draw_indexed_args_t;

typedef struct skr_draw_args_t {
	uint32_t vertex_count;
	uint32_t instance_count;
	uint32_t first_vertex;
	uint32_t first_instance;
} skr_draw_args_t;

// One skr_gpu_scope_begin/end pair from a completed frame
typedef struct skr_gpu_scope_t {
	char     name[32]; // copied at begin, so it can be a temporary string
	uint64_t gpu_ns;   // Vulkan: the span between the two timestamps. WebGPU: the passes inside, summed, which Dawn rounds to about 65 us each
	uint32_t depth;    // nesting level, 0 = outermost
} skr_gpu_scope_t;

// Timing of the most recently completed renderer frame, on the
// skr_time_now_ns clock.
typedef struct skr_frame_timing_t {
	uint64_t cpu_begin_ns; // skr_renderer_frame_begin
	uint64_t cpu_end_ns;   // skr_renderer_frame_end, after submit
	uint64_t cpu_wait_ns;  // time inside acquire and future waits between the two
	uint64_t gpu_time_ns;  // 0 when the GPU timestamps weren't ready
	uint64_t present_id;   // the skr_surface_present of the first surface given to frame_end, when it came before the next frame_begin; 0 if none did
} skr_frame_timing_t;

typedef enum skr_mem_category_ {
	skr_mem_category_texture,  // sampled images with CPU-supplied data
	skr_mem_category_target,   // render targets, depth, storage images, mipgen scratch
	skr_mem_category_geometry, // vertex and index buffers, dynamic copies included
	skr_mem_category_buffer,   // constant and storage buffers
	skr_mem_category_frame,    // per-frame bump rings
	skr_mem_category_staging,  // upload and readback copies in flight
	skr_mem_category_max,
} skr_mem_category_;

// Device memory sk_renderer allocated. Swapchain images belong to the
// presentation engine or the XR runtime and aren't counted.
typedef struct skr_mem_stats_t {
	uint64_t reserved_bytes;                        // held from the driver, in blocks and dedicated allocations
	uint64_t used_bytes;                            // bound to live resources; reserved - used is slack
	uint64_t peak_used_bytes;                       // since skr_init
	uint64_t category_bytes[skr_mem_category_max];  // used, by category
	uint64_t lazy_bytes;                            // lazily allocated attachments, not in the totals above
	uint64_t external_bytes;                        // imported memory (AHB, dma-buf, GL), not in the totals above
	uint64_t budget_bytes;                          // device local heaps, 0 when the driver can't say
	uint64_t device_usage_bytes;                    // device local heaps, this process across all APIs, 0 when the driver can't say
	uint32_t block_count;                           // shared blocks that small allocations are packed into
	uint32_t dedicated_count;                       // allocations with a block to themselves, lazy and external excluded
	uint32_t allocation_count;                      // live allocations, packed plus dedicated
} skr_mem_stats_t;

typedef struct skr_tex_sampler_t {
	skr_tex_sample_      sample;
	skr_tex_address_     address;
	skr_compare_         sample_compare;
	int32_t              anisotropy;
} skr_tex_sampler_t;

// Texture data descriptor for uploading texture data with multiple mips/layers.
// Data layout is mip-major: all layers for mip0, then all layers for mip1, etc.
// This matches KTX2 file layout.
typedef struct skr_tex_data_t {
	const void* data;        // Contiguous data pointer
	uint32_t    mip_count;   // Exact number of mips present in data
	uint32_t    layer_count; // Exact number of layers present in data (1 for 3D textures)
	uint32_t    base_mip;    // Target mip level offset in texture
	uint32_t    base_layer;  // Target layer offset in texture
	int32_t     row_pitch;   // Source row pitch in bytes (0 = tightly packed, only valid when mip_count == 1)
} skr_tex_data_t;

typedef struct skr_blend_state_t {
	skr_blend_factor_ src_color_factor;
	skr_blend_factor_ dst_color_factor;
	skr_blend_op_     color_op;
	skr_blend_factor_ src_alpha_factor;
	skr_blend_factor_ dst_alpha_factor;
	skr_blend_op_     alpha_op;
} skr_blend_state_t;

// Common blend state presets
// Fields: src_color_factor, dst_color_factor, color_op, src_alpha_factor, dst_alpha_factor, alpha_op
static const skr_blend_state_t skr_blend_off          = { skr_blend_zero,      skr_blend_zero,                skr_blend_op_add, skr_blend_zero, skr_blend_zero,                skr_blend_op_add };
static const skr_blend_state_t skr_blend_alpha        = { skr_blend_src_alpha, skr_blend_one_minus_src_alpha, skr_blend_op_add, skr_blend_one,  skr_blend_one_minus_src_alpha, skr_blend_op_add };
static const skr_blend_state_t skr_blend_additive     = { skr_blend_src_alpha, skr_blend_one,                 skr_blend_op_add, skr_blend_one,  skr_blend_one,                 skr_blend_op_add };
static const skr_blend_state_t skr_blend_premultiplied= { skr_blend_one,       skr_blend_one_minus_src_alpha, skr_blend_op_add, skr_blend_one,  skr_blend_one_minus_src_alpha, skr_blend_op_add };

typedef struct skr_stencil_state_t {
	skr_compare_    compare;
	skr_stencil_op_ fail_op;
	skr_stencil_op_ pass_op;
	skr_stencil_op_ depth_fail_op;
	uint32_t        compare_mask;
	uint32_t        write_mask;
	uint32_t        reference;
} skr_stencil_state_t;

typedef enum skr_buffering_ {
	skr_buffering_default = 0,
	skr_buffering_double  = 2,
	skr_buffering_triple  = 3,
} skr_buffering_;

typedef enum skr_gpu_ {
	skr_gpu_none       = 0,
	skr_gpu_discrete   = 1 << 0,  // Discrete/dedicated GPU (not integrated)
	skr_gpu_integrated = 1 << 1,  // Integrated GPU (typically lower power)
	skr_gpu_video      = 1 << 2,  // GPU with hardware video decode support
} skr_gpu_;

#ifdef SKR_VK
typedef struct skr_device_request_t {
	void*        physical_device;               // VkPhysicalDevice to use (NULL = auto-select)
	const char** required_device_extensions;    // Device extensions to enable
	uint32_t     required_device_extension_count;
} skr_device_request_t;

// Callback type for device initialization. After VkInstance creation, before VkDevice creation.
typedef skr_device_request_t (*skr_device_init_callback_t)(void* vk_instance, void* user_data);

typedef struct skr_instance_create_info_t {
	void*        instance_create_info;  // VkInstanceCreateInfo* prepared by sk_renderer
	void*        get_instance_proc_addr; // PFN_vkGetInstanceProcAddr
} skr_instance_create_info_t;

// Callback type for instance creation, instead of vkCreateInstance when provided.
typedef void* (*skr_instance_create_callback_t)(skr_instance_create_info_t* create_info, void* user_data);

typedef struct skr_device_create_info_t {
	void*        vk_physical_device;    // VkPhysicalDevice selected by sk_renderer
	void*        device_create_info;    // VkDeviceCreateInfo* prepared by sk_renderer
	void*        get_instance_proc_addr; // PFN_vkGetInstanceProcAddr
} skr_device_create_info_t;

// Callback type for device creation, instead of vkCreateDevice when provided.
typedef void* (*skr_device_create_callback_t)(skr_device_create_info_t* create_info, void* user_data);
#endif // SKR_VK


typedef struct skr_settings_t {
	const char*  app_name;
	int32_t      app_version;
	bool         enable_validation;

	void*        physical_device; // Used if provided, backend-specific (VkPhysicalDevice for Vulkan)
	skr_gpu_     gpu_require;     // Required GPU features (fail if not found)
	skr_gpu_     gpu_prefer;      // Preferred GPU features (fallback if not found)

	const char** required_extensions;
	uint32_t     required_extension_count;

#ifdef SKR_WEBGPU
	// WebGPU pre-initialization. On web, JS must acquire the GPUDevice before
	// main() runs (browsers can never block), and pass it in here — wgpu_device
	// is mandatory on web. On native builds all three may be NULL, and
	// sk_renderer requests an adapter/device itself.
	void*        wgpu_instance; // WGPUInstance (required when wgpu_device is set)
	void*        wgpu_adapter;  // WGPUAdapter, optional
	void*        wgpu_device;   // WGPUDevice — mandatory on web, optional on native
#endif

#ifdef SKR_VK
	// Instance creation callback (optional, for OpenXR XR_KHR_vulkan_enable2 etc.)
	// If provided, called instead of vkCreateInstance to allow external systems
	// to create the VkInstance (e.g., via xrCreateVulkanInstanceKHR).
	skr_instance_create_callback_t instance_create_callback;
	void*                          instance_create_user_data;

	// Device initialization callback (optional, for OpenXR integration etc.)
	// If provided, called after VkInstance creation to get device requirements.
	// The callback can query external systems for required physical device and extensions.
	skr_device_init_callback_t device_init_callback;
	void*                      device_init_user_data;

	// Device creation callback (optional, for OpenXR XR_KHR_vulkan_enable2 etc.)
	// If provided, called instead of vkCreateDevice to allow external systems
	// to create the VkDevice (e.g., via xrCreateVulkanDeviceKHR).
	skr_device_create_callback_t device_create_callback;
	void*                        device_create_user_data;
#endif // SKR_VK

	void*      (*malloc_func) (size_t size);
	void*      (*calloc_func) (size_t count, size_t size);
	void*      (*realloc_func)(void* ptr, size_t size);
	void       (*free_func)   (void* ptr);

	
	skr_buffering_ buffering; // Swapchain image count (default = triple)
} skr_settings_t;

typedef struct skr_shader_t skr_shader_t;

typedef struct skr_shader_param_info_t {
	sksc_shader_var_ type;
	uint32_t         count;
	uint32_t         size;
} skr_shader_param_info_t;

typedef struct skr_shader_tex_info_t {
	const char* default_value;
} skr_shader_tex_info_t;

// A value for a shader spec constant ([[vk::constant_id(N)]] in HLSL). Values
// are converted to the constant's declared type; bools are 0/1.
typedef struct skr_spec_constant_t {
	const char* name;   // Variable name from the HLSL declaration
	double      value;
} skr_spec_constant_t;

typedef struct skr_material_info_t {
	const skr_shader_t*  shader;
	skr_cull_            cull;
	skr_write_           write_mask;
	skr_compare_         depth_test;
	skr_blend_state_t    blend_state;
	bool                 alpha_to_coverage;
	bool                 depth_clamp;   // Clamp depth to [0,1] instead of clipping (useful for shadow mapping)
	bool                 wireframe;    // Render as wireframe lines instead of filled polygons
	int8_t               queue_offset; // Render queue offset for sorting (lower draws first)
	skr_stencil_state_t  stencil_front;
	skr_stencil_state_t  stencil_back;

	// Spec constant overrides; unlisted constants keep their HLSL defaults.
	// Values are copied out, the array doesn't need to outlive this call.
	const skr_spec_constant_t* spec_constants;
	uint32_t                   spec_constant_count;
} skr_material_info_t;

// The mutable pipeline state of a compute; the shader is locked separately at
// create. Compute has no cull/blend/depth/stencil state, so this is spec-only.
typedef struct skr_compute_info_t {
	// Spec constant overrides; unlisted constants keep their HLSL defaults.
	// Values are copied out, the array doesn't need to outlive this call.
	const skr_spec_constant_t* spec_constants;
	uint32_t                   spec_constant_count;
} skr_compute_info_t;

///////////////////////////////////////////////////////////////////////////////
// Deferred pass assembly

#define SKR_PASS_MAX_DRAWS  4
#define SKR_PASS_MAX_POSTFX 2

typedef struct skr_tex_t         skr_tex_t;
typedef struct skr_render_list_t skr_render_list_t;
typedef struct skr_material_t    skr_material_t;

typedef struct skr_pass_draw_t {
	skr_render_list_t*   list;
	const void*          system_data;
	uint32_t             system_data_size;
} skr_pass_draw_t;

typedef struct skr_pass_t {
	skr_tex_t*  color;
	skr_tex_t*  depth;
	skr_tex_t*  resolve;
	skr_tex_t*  postfx_output;      // Final output for postfx chain (NULL = write back to resolve/color)
	skr_clear_  clear;
	skr_vec4_t  clear_color;
	float       clear_depth;
	uint32_t    clear_stencil;
	skr_rect_t  viewport;
	skr_recti_t scissor;            // Also bounds clears and resolves; after a clear or discard, pixels outside it are undefined, so atlas tiles load color and clear only depth. Zero = whole target.
	int32_t     view_count;         // Number of views to render (1 = single, 2 = stereo, etc.)
	bool        views_correlated;  // True if views see the same geometry from different viewpoints
	                                // (VR stereo). False for cubemap faces or independent layers.

	skr_pass_draw_t draws[SKR_PASS_MAX_DRAWS];
	uint32_t        draw_count;

	// Populated by skr_pass_add_resolve(). Requires an MSAA color target.
	// Input attachment 0 is the MSAA color ("color", SubpassInputMS); 1 is
	// optional depth ("depth"), following the same convention as postfx.
	skr_material_t* resolve_material;

	// Populated by skr_pass_add_postfx()
	skr_material_t* postfx[SKR_PASS_MAX_POSTFX];
	uint32_t        postfx_count;
} skr_pass_t;

///////////////////////////////////////////////////////////////////////////////

// While this project is primarily Vulkan, backends are selectable at build
// time (SKR_VK / SKR_WEBGPU, see the top of this header). We don't want to
// introduce pointer indirection to core graphics assets! We risk a bit of API
// bleed by letting each backend define its own structs, but gain the
// flexibility to manage the memory our structures use.
#ifdef SKR_VK
#include "../vk/skr_vulkan.h"
SKR_API VkInstance        skr_get_vk_instance              (void);
SKR_API VkDevice          skr_get_vk_device                (void);
SKR_API VkPhysicalDevice  skr_get_vk_physical_device       (void);
SKR_API VkQueue           skr_get_vk_graphics_queue            (void);
SKR_API uint32_t          skr_get_vk_graphics_queue_family     (void);
SKR_API uint32_t          skr_get_vk_transfer_queue_family     (void);
SKR_API uint32_t          skr_get_vk_video_decode_queue_family (void);  // UINT32_MAX if unavailable
SKR_API void              skr_get_vk_device_uuid               (uint8_t out_uuid[VK_UUID_SIZE]);
SKR_API void              skr_vk_queue_lock                    (uint32_t queue_family);
SKR_API void              skr_vk_queue_unlock                  (uint32_t queue_family);
SKR_API int32_t           skr_buffer_dma_fd                    (const skr_buffer_t* buffer);  // DMA-BUF FD for a skr_use_export buffer's memory, which it starts at offset 0. Caller closes it; -1 if unsupported or not exported

// Vulkan extension & feature requests. Register before skr_init; a request is
// copied, persists across skr_shutdown/skr_init, and enables atomically when
// all its extensions are present and every requested feature bit is supported,
// queried before enabling. Feature structs merge across requests by sType on
// VkDeviceCreateInfo.pNext; a `required` request that can't be met fails init.
//
// Feature structs are compared as raw VkBool32 dwords, tail padding included,
// so every byte must be zeroed before setting bits. Partial initialization
// only zeroes named fields on some compilers (MSVC leaves padding as stack
// garbage); use a static const struct or memset, not a stack compound literal.
typedef struct skr_vk_feature_t {
	const void* vk_struct; // VkPhysicalDevice*Features with sType set and desired bits VK_TRUE. Not VkPhysicalDeviceFeatures2.
	int32_t     size;
} skr_vk_feature_t;

typedef struct skr_vk_request_t {
	const char*             name;      // Handle for skr_vk_request_enabled, NULL = anonymous
	bool                    required;  // Fail skr_init if this can't be satisfied
	const char**            instance_extensions;
	int32_t                 instance_extension_count;
	const char**            device_extensions;
	int32_t                 device_extension_count;
	const skr_vk_feature_t* features;
	int32_t                 feature_count;
} skr_vk_request_t;

SKR_API void              skr_vk_request                   (const skr_vk_request_t* request);
SKR_API bool              skr_vk_request_enabled           (const char* name);
SKR_API bool              skr_vk_ext_enabled               (const char* extension_name);
SKR_API void*             skr_vk_get_function              (const char* function_name);
#endif

#ifdef SKR_WEBGPU
#include "../wgpu/skr_webgpu.h"
SKR_API WGPUInstance      skr_get_wgpu_instance            (void);
SKR_API WGPUAdapter       skr_get_wgpu_adapter             (void);
SKR_API WGPUDevice        skr_get_wgpu_device              (void);
SKR_API WGPUQueue         skr_get_wgpu_queue               (void);
#endif

///////////////////////////////////////////////////////////////////////////////

SKR_API bool              skr_init                         (skr_settings_t settings);
SKR_API void              skr_shutdown                     (void);
SKR_API void              skr_thread_init                  (void);  // Registers the calling thread for GPU work: uploads, command scopes, readbacks. skr_init registers its own thread. Any thread may destroy objects, registered or not; they free once every submission that could use them has finished
SKR_API void              skr_thread_shutdown              (void);  // Waits this thread's GPU work and unregisters it. Close any skr_cmd_begin scope first. Objects it destroyed that a frame still uses stay alive until that frame's fence
SKR_API bool              skr_thread_is_initialized        (void);  // Whether skr_thread_init ran on the calling thread
SKR_API bool              skr_is_capable                   (skr_capability_ capability);

SKR_API skr_future_t      skr_future_get                   (void);  // A future for all of this thread's GPU work so far, an open scope included. Invalid before anything has been submitted
SKR_API skr_future_t      skr_future_get_queue             (void);  // A future for everything submitted to the graphics queue so far, by any thread or outside submitter like an OpenXR runtime. Callable from any thread, each call costs an empty queue submit. Work still recording in an open scope isn't covered
SKR_API skr_future_state_ skr_future_check                 (const skr_future_t* future);  // Where that work is at, without blocking. Anything but pending is done, and after skr_shutdown every valid future reads failed. Any thread may ask
SKR_API skr_future_state_ skr_future_wait                  (const skr_future_t* future);  // Blocks until the GPU finished that work, and returns how it ended. Any thread may wait, even after the creating thread exited. Waiting on the calling thread's own open scope fails, skr_cmd_flush first. Native only: the web can't block, poll skr_future_check from the frame loop instead

SKR_API void              skr_cmd_begin                    (void);  // Opens a scope that batches this thread's GPU commands into one submission at skr_cmd_end. Keep it short: a scope held open while another thread destroys an object it uses is only protected on the frame thread
SKR_API skr_future_t      skr_cmd_end                      (void);  // Closes the scope. Scopes nest; the outermost end submits, and every end returns a future for that submission
SKR_API skr_future_t      skr_cmd_flush                    (void);  // Submits what the open scope has recorded so far and keeps it open; returns that submission's future, invalid when no scope is open
SKR_API bool              skr_cmd_is_active                (void);  // Whether the calling thread has a scope open

SKR_API void              skr_callback_log                 (void (*callback)(skr_log_ level, const char* text));
SKR_API void              skr_log                          (skr_log_ level, const char* text, ...);

SKR_API skr_err_          skr_buffer_create                (const void *opt_data, uint32_t size_count, uint32_t size_stride, skr_buffer_type_ type, skr_use_ use, skr_buffer_t *out_buffer);
SKR_API void              skr_buffer_destroy               (      skr_buffer_t* ref_buffer);  // Safe while queued or in-flight frames still use it, no wait needed. It frees once they finish
SKR_API bool              skr_buffer_is_valid              (const skr_buffer_t*     buffer);
SKR_API void              skr_buffer_set                   (      skr_buffer_t* ref_buffer, const void *data, uint32_t size_bytes);
SKR_API void              skr_buffer_peek                  (const skr_buffer_t*     buffer, void *ref_buffer, uint32_t buffer_size);  // Copies out a dynamic or readback buffer's contents without waiting: wait on the future of whatever wrote it first. WebGPU waits itself, so it's native only there
SKR_API uint32_t          skr_buffer_get_size              (const skr_buffer_t*     buffer);
SKR_API void              skr_buffer_set_name              (      skr_buffer_t* ref_buffer, const char* name);
SKR_API skr_err_          skr_buffer_readback              (const skr_buffer_t*     buffer, skr_buffer_readback_t* out_readback);
SKR_API void              skr_buffer_readback_destroy      (      skr_buffer_readback_t* ref_readback);
SKR_API uint32_t          skr_get_max_storage_size         (void);  // Largest buffer, in bytes, this device can create and bind whole as storage. Constant buffers bind far less

SKR_API skr_err_          skr_vert_type_create             (const skr_vert_component_t* items, int32_t item_count, skr_vert_type_t* out_type);
SKR_API bool              skr_vert_type_is_valid           (const skr_vert_type_t*     type);
SKR_API void              skr_vert_type_destroy            (      skr_vert_type_t* ref_type);

SKR_API skr_err_          skr_mesh_create                  (const skr_vert_type_t* vert_type, skr_index_fmt_ ind_type, const void* opt_vert_data, uint32_t vert_count, const void* opt_ind_data, uint32_t ind_count, skr_mesh_t* out_mesh);
SKR_API bool              skr_mesh_is_valid                (const skr_mesh_t*     mesh);
SKR_API void              skr_mesh_destroy                 (      skr_mesh_t* ref_mesh);  // Safe while queued or in-flight frames still use it, no wait needed. It frees once they finish
SKR_API uint32_t          skr_mesh_get_vert_count          (const skr_mesh_t*     mesh);
SKR_API uint32_t          skr_mesh_get_ind_count           (const skr_mesh_t*     mesh);
SKR_API void              skr_mesh_set_name                (      skr_mesh_t* ref_mesh, const char* name);
SKR_API skr_err_          skr_mesh_set_verts               (      skr_mesh_t* ref_mesh, const void* vert_data, uint32_t vert_count);  // Fills binding 0. NULL data drops all of the mesh's vertex buffers
SKR_API skr_err_          skr_mesh_set_verts_binding       (      skr_mesh_t* ref_mesh, uint32_t binding, const void* vert_data, uint32_t vert_count);  // NULL data drops just this binding's buffer
SKR_API skr_err_          skr_mesh_set_inds                (      skr_mesh_t* ref_mesh, skr_index_fmt_ ind_format, const void* ind_data, uint32_t ind_count);  // A different ind_format than last time rebuilds the index buffer
SKR_API skr_err_          skr_mesh_set_data                (      skr_mesh_t* ref_mesh, const void* vert_data, uint32_t vert_count, const void* ind_data, uint32_t ind_count);
SKR_API skr_err_          skr_mesh_set_vertex_buffer       (      skr_mesh_t* ref_mesh, uint32_t binding, const skr_buffer_t* buffer, uint32_t vert_count);
SKR_API skr_buffer_t*     skr_mesh_get_vertex_buffer       (const skr_mesh_t*     mesh, uint32_t binding);

SKR_API skr_err_          skr_tex_create                   (skr_tex_fmt_ format, skr_tex_flags_ flags, skr_tex_sampler_t sampler, skr_vec3i_t size, int32_t multisample, int32_t mip_count, const skr_tex_data_t* opt_data, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_create_copy              (const skr_tex_t*     src, skr_tex_fmt_ format, skr_tex_flags_ flags, int32_t multisample, skr_tex_t* out_tex);

#ifdef SKR_WEBGPU
typedef struct skr_tex_external_wgpu_info_t {
	void*             texture;       // WGPUTexture
	skr_tex_fmt_      format;
	skr_tex_sampler_t sampler;
	skr_vec3i_t       size;          // z = array layer count
	int32_t           multisample;
	bool              owns_texture;
} skr_tex_external_wgpu_info_t;
SKR_API skr_err_          skr_tex_create_external_wgpu     (skr_tex_external_wgpu_info_t info, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_update_external_wgpu     (skr_tex_t* ref_tex, void* texture);
#endif
#ifdef SKR_VK
SKR_API skr_err_          skr_tex_create_external_vk       (skr_tex_external_info_t info, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_create_external_gl       (skr_tex_external_gl_info_t info, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_create_external_ahb      (skr_tex_external_ahb_info_t info, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_create_external_dma      (skr_tex_external_dma_info_t info, skr_tex_t* out_tex);
SKR_API skr_err_          skr_tex_update_external          (      skr_tex_t* ref_tex, skr_tex_external_update_t update);
#endif

SKR_API bool              skr_tex_is_valid                 (const skr_tex_t*     tex);
SKR_API void              skr_tex_destroy                  (      skr_tex_t* ref_tex);  // Safe while queued or in-flight frames still use it, no wait needed. It frees once they finish
SKR_API skr_err_          skr_tex_copy                     (const skr_tex_t*     src, skr_tex_t* dst, uint32_t src_mip, uint32_t src_layer, uint32_t dst_mip, uint32_t dst_layer, uint32_t layer_count);
SKR_API skr_err_          skr_tex_readback                 (const skr_tex_t*     tex, uint32_t mip_level, uint32_t array_layer, skr_tex_readback_t* out_readback);
SKR_API void              skr_tex_readback_destroy         (      skr_tex_readback_t* ref_readback);
SKR_API skr_vec3i_t       skr_tex_get_size                 (const skr_tex_t*     tex);
SKR_API uint32_t          skr_tex_get_array_count          (const skr_tex_t*     tex);
SKR_API skr_tex_fmt_      skr_tex_get_format               (const skr_tex_t*     tex);
SKR_API skr_tex_flags_    skr_tex_get_flags                (const skr_tex_t*     tex);
SKR_API int32_t           skr_tex_get_multisample          (const skr_tex_t*     tex);
SKR_API void              skr_tex_set_sampler              (      skr_tex_t* ref_tex, skr_tex_sampler_t sampler);
SKR_API skr_tex_sampler_t skr_tex_get_sampler              (const skr_tex_t*     tex);
SKR_API skr_err_          skr_tex_set_data                 (      skr_tex_t* ref_tex, const skr_tex_data_t* data);
SKR_API skr_err_          skr_tex_set_buffer               (      skr_tex_t* ref_tex, const skr_buffer_t* buffer, uint32_t base_mip, uint32_t mip_count);
SKR_API void              skr_tex_generate_mips            (      skr_tex_t* ref_tex, const skr_shader_t* opt_filter_shader);
SKR_API void              skr_tex_set_name                 (      skr_tex_t* ref_tex, const char* name);
SKR_API bool              skr_tex_fmt_is_supported         (skr_tex_fmt_ format, skr_tex_flags_ flags, int32_t multisample);
SKR_API int32_t           skr_get_max_msaa_samples         (void);
SKR_API void              skr_tex_fmt_block_info           (skr_tex_fmt_ format, uint32_t* opt_out_block_width, uint32_t* opt_out_block_height, uint32_t* opt_out_bytes_per_block);
SKR_API uint32_t          skr_tex_fmt_to_native            (skr_tex_fmt_ format);
SKR_API skr_tex_fmt_      skr_tex_fmt_from_native          (uint32_t native_format);
SKR_API uint32_t          skr_tex_calc_mip_count           (skr_vec3i_t size);
SKR_API skr_vec3i_t       skr_tex_calc_mip_dimensions      (skr_vec3i_t base_size, uint32_t mip_level);
SKR_API uint64_t          skr_tex_calc_mip_size            (skr_tex_fmt_ format, skr_vec3i_t base_size, uint32_t mip_level);

typedef struct skr_surface_info_t {
	void*             native_surface; // VkSurfaceKHR or WGPUSurface; owned by the surface on success
	skr_vec2i_t       size;           // Only consulted where the surface can't report its own extent (Wayland, WebGPU)
	skr_present_mode_ present_mode;   // 0 is the backend default; falls back to that where the surface lacks the mode
} skr_surface_info_t;

SKR_API skr_err_          skr_surface_create               (skr_surface_info_t info, skr_surface_t* out_surface);
SKR_API bool              skr_surface_is_valid             (const skr_surface_t*     surface);
SKR_API void              skr_surface_destroy              (      skr_surface_t* ref_surface);
SKR_API void              skr_surface_resize               (      skr_surface_t* ref_surface, skr_vec2i_t size);
SKR_API skr_acquire_      skr_surface_next_tex             (      skr_surface_t* ref_surface, skr_vec2i_t size, skr_tex_t** out_tex);
SKR_API skr_acquire_      skr_surface_present              (      skr_surface_t* ref_surface);
SKR_API skr_vec2i_t       skr_surface_get_size             (const skr_surface_t*     surface);
SKR_API skr_present_mode_ skr_surface_get_present_mode     (const skr_surface_t*     surface);  // What the surface ended up with, never default

SKR_API uint64_t          skr_surface_get_refresh_ns       (const skr_surface_t*     surface);  // Driver, then skr_surface_set_refresh, then measured; 60 Hz until anything is known
SKR_API uint64_t          skr_surface_get_next_id          (const skr_surface_t*     surface);  // The id the next skr_surface_present will carry
SKR_API int32_t           skr_surface_present_history      (      skr_surface_t* ref_surface, skr_present_info_t* out_infos, int32_t max_count);
SKR_API void              skr_surface_set_refresh          (      skr_surface_t* ref_surface, uint64_t refresh_ns);   // Window system's word, used when the driver has none. 0 clears
SKR_API void              skr_surface_set_vblank           (      skr_surface_t* ref_surface, uint64_t vblank_ns);    // Window system's last vblank; waiting presents are placed on its grid unless the driver has said better. 0 is nothing to report
SKR_API bool              skr_surface_wait_present         (      skr_surface_t* ref_surface, uint64_t id, uint64_t timeout_ns);  // Blocks until present id is on screen, or without present_wait until its frame's GPU work is done; the browser can't block and returns at once. False on timeout or an id not yet presented

SKR_API skr_err_          skr_shader_create                (const void *shader_data, uint32_t data_size, skr_shader_t* out_shader);
SKR_API bool              skr_shader_is_valid              (const skr_shader_t*     shader);
SKR_API void              skr_shader_destroy               (      skr_shader_t* ref_shader);
SKR_API skr_bind_t        skr_shader_get_bind              (const skr_shader_t*     shader, const char* bind_name);
SKR_API bool              skr_shader_get_param_info        (const skr_shader_t*     shader, const char* param_name, skr_shader_param_info_t* opt_out_info);
SKR_API bool              skr_shader_get_tex_info          (const skr_shader_t*     shader, const char* tex_name,   skr_shader_tex_info_t*   opt_out_info);
SKR_API void              skr_shader_set_name              (      skr_shader_t* ref_shader, const char* name);

// One resource for skr_compute_dispatch. Resolve `bind` once with
// skr_compute_get_bind, and fill whichever of tex/buffer the slot takes; the
// other is ignored.
typedef struct skr_compute_bind_t {
	skr_bind_t    bind;
	skr_tex_t*    tex;
	skr_buffer_t* buffer;
} skr_compute_bind_t;

SKR_API skr_err_          skr_compute_create               (const skr_shader_t* shader, skr_compute_info_t info, skr_compute_t* out_compute);
SKR_API void              skr_compute_set_pipeline         (      skr_compute_t* ref_compute, skr_compute_info_t info);  // Changes what execute uses, via skr_compute_get_pipeline. Keeps the previous pipeline on failure
SKR_API const skr_compute_pipeline_t* skr_compute_get_pipeline(skr_compute_t* ref_compute, skr_compute_info_t info);     // Finds the pipeline for these spec constants, or builds it. NULL on failure. Stays valid while it's the latest one returned, and for 4 frames after another replaces it. Each new combination is a full pipeline build, so avoid constants with many values. Call from one thread at a time per compute; other threads can keep dispatching
SKR_API bool              skr_compute_is_valid             (const skr_compute_t*     compute);
SKR_API void              skr_compute_destroy              (      skr_compute_t* ref_compute);
SKR_API skr_bind_t        skr_compute_get_bind             (const skr_compute_t*     compute, const char* bind_name);
SKR_API void              skr_compute_execute              (      skr_compute_t* ref_compute, uint32_t x, uint32_t y, uint32_t z);  // Counts are thread groups. Every device takes 65535 per axis; going over the device's limit logs and skips the dispatch
SKR_API void              skr_compute_execute_indirect     (      skr_compute_t* ref_compute, skr_buffer_t* indirect_args);
SKR_API void              skr_compute_dispatch             (const skr_compute_t*     compute, const skr_compute_pipeline_t* opt_pipeline, const skr_compute_bind_t* binds, uint32_t bind_count, bool use_globals, const void* opt_params, uint32_t params_size, uint32_t x, uint32_t y, uint32_t z); // Stateless execute: binds and $Global params come from the arguments, so threads can share one compute. opt_pipeline comes from this compute's skr_compute_get_pipeline, NULL uses the one execute would. use_globals fills missing binds from the named globals. Params shorter than $Global keep the shader's defaults past params_size
SKR_API void              skr_compute_dispatch_indirect    (const skr_compute_t*     compute, const skr_compute_pipeline_t* opt_pipeline, const skr_compute_bind_t* binds, uint32_t bind_count, bool use_globals, const void* opt_params, uint32_t params_size, const skr_buffer_t* args, uint32_t args_offset); // skr_compute_dispatch with its x, y, z read by the GPU: 3 uint32 group counts, args_offset bytes into a storage buffer. Args that don't fit log and skip the dispatch. The counts can't be checked against the device's limit, so whatever writes them must stay under it. WebGPU also skips a dispatch that writes its own args
SKR_API void              skr_compute_set_tex              (      skr_compute_t* ref_compute, const char* name, skr_tex_t*    texture);  // Slot rules as in skr_material_set_tex
SKR_API void              skr_compute_set_buffer           (      skr_compute_t* ref_compute, const char* name, skr_buffer_t* buffer);
SKR_API void              skr_compute_set_params           (      skr_compute_t* ref_compute, const void* data, uint32_t size);
SKR_API void              skr_compute_set_param            (      skr_compute_t*     compute, const char* name, sksc_shader_var_ type, uint32_t count, const void* data);
SKR_API void              skr_compute_get_param            (const skr_compute_t*     compute, const char* name, sksc_shader_var_ type, uint32_t count, void* out_data);

SKR_API skr_err_          skr_material_create              (skr_material_info_t info, skr_material_t* out_material);
SKR_API void              skr_material_set_pipeline        (      skr_material_t* ref_material, skr_material_info_t info);
SKR_API bool              skr_material_is_valid            (const skr_material_t*     material);
SKR_API void              skr_material_set_tex             (      skr_material_t* ref_material, const char* name, skr_tex_t*    opt_texture);  // Wins over a named global; NULL restores the shader's default, which a named global may fill. A Texture2DArray slot also takes a 2D texture as one slice, or a cubemap as six in face order. 3D, multisampled, and external textures bind there as white. Global and compute textures follow the same rule
SKR_API void              skr_material_set_buffer          (      skr_material_t* ref_material, const char* name, skr_buffer_t* buffer);
SKR_API void              skr_material_set_params          (      skr_material_t* ref_material, const void* data, uint32_t size);
SKR_API void              skr_material_destroy             (      skr_material_t* ref_material);
SKR_API void              skr_material_set_param           (      skr_material_t* ref_material, const char* name, sksc_shader_var_ type, uint32_t count, const void* data);
SKR_API void              skr_material_get_param           (const skr_material_t*     material, const char* name, sksc_shader_var_ type, uint32_t count, void* out_data);
SKR_API bool              skr_material_get_param_info      (const skr_material_t*     material, const char* param_name, skr_shader_param_info_t* opt_out_info);
SKR_API bool              skr_material_get_tex_info        (const skr_material_t*     material, const char* tex_name,   skr_shader_tex_info_t*   opt_out_info);

SKR_API skr_err_          skr_render_list_create           (skr_render_list_t* out_list);
SKR_API void              skr_render_list_destroy          (skr_render_list_t* ref_list);
SKR_API void              skr_render_list_clear            (skr_render_list_t* ref_list);
SKR_API void              skr_render_list_add              (skr_render_list_t* ref_list, skr_mesh_t* mesh, skr_material_t* material, const void* opt_instance_data, uint32_t single_instance_data_size, uint32_t instance_count);
SKR_API void              skr_render_list_add_indexed      (skr_render_list_t* ref_list, skr_mesh_t* mesh, skr_material_t* material, int32_t first_index, int32_t index_count, int32_t vertex_offset, const void* opt_instance_data, uint32_t single_instance_data_size, uint32_t instance_count);
SKR_API void              skr_render_list_add_indirect     (skr_render_list_t* ref_list, skr_mesh_t* mesh, skr_material_t* material, const skr_buffer_t* args, uint32_t args_offset, uint32_t draw_count);  // Draws whose counts the GPU writes: draw_count back-to-back skr_draw_indexed_args_t for an indexed mesh, else skr_draw_args_t, in a storage buffer. Instances come from the shader's own buffers, not the list's instance data

SKR_API void              skr_renderer_frame_begin         (void);
SKR_API void              skr_renderer_frame_end           (skr_surface_t** opt_surfaces, uint32_t count);  // Submits the frame, with surface synchronization. Call before xrReleaseSwapchainImage: OpenXR needs the frame's writes queued first
SKR_API skr_err_          skr_renderer_frame_end_fd        (skr_surface_t** opt_surfaces, uint32_t count, int32_t* out_sync_fd);  // skr_renderer_frame_end, plus a sync file that signals when the frame's GPU work is done, or -1 if it already is. Caller closes it. On failure, -1: wait skr_future_get instead. Unsupported without VK_KHR_external_semaphore_fd, and on WebGPU
SKR_API void              skr_renderer_begin_pass          (skr_tex_t* color, skr_tex_t* depth, skr_tex_t* opt_resolve, skr_clear_ clear, skr_vec4_t clear_color, float clear_depth, uint32_t clear_stencil, uint32_t view_mask, uint32_t correlation_mask);
SKR_API void              skr_renderer_end_pass            (void);
SKR_API void              skr_renderer_set_global_tex      (const char* name, const skr_tex_t*    opt_tex);    // Fills every shader resource with this name that its material left at the shader's default. skr_compute_dispatch only reads these with use_globals. NULL clears. Call from one thread at a time
SKR_API void              skr_renderer_set_global_buffer   (const char* name, const skr_buffer_t* opt_buffer); // cbuffer, StructuredBuffer or RWStructuredBuffer with this name its material left unset, as skr_renderer_set_global_tex
SKR_API void              skr_renderer_set_global_constants(int32_t bind, const skr_buffer_t* buffer);         // Deprecated, use skr_renderer_set_global_buffer. Outranks material values and named globals
SKR_API void              skr_renderer_set_global_texture  (int32_t bind, const skr_tex_t* tex);               // Deprecated, use skr_renderer_set_global_tex. Outranks material values and named globals
SKR_API void              skr_renderer_set_viewport        (skr_rect_t viewport);
SKR_API void              skr_renderer_set_scissor         (skr_recti_t scissor);
SKR_API void              skr_renderer_blit                (skr_material_t* material, skr_tex_t* to, skr_recti_t bounds_px);

SKR_API void              skr_renderer_draw                (skr_render_list_t* list, const void* system_data, uint32_t system_data_size);
SKR_API void              skr_renderer_draw_mesh_immediate (skr_mesh_t* mesh, skr_material_t* material, int32_t first_index, int32_t index_count, int32_t vertex_offset, int32_t instance_count);
SKR_API uint64_t          skr_renderer_get_gpu_time_us     (void);
SKR_API uint64_t          skr_renderer_get_cpu_time_us     (void);
SKR_API bool              skr_renderer_get_frame_timing    (skr_frame_timing_t* out_timing);  // Most recently completed frame; false until one has
SKR_API void              skr_gpu_scope_begin              (const char* name);  // Times the GPU work recorded until the matching end. Frame thread, inside a frame and outside render passes. Scopes nest, up to 32 per frame
SKR_API void              skr_gpu_scope_end                (void);
SKR_API uint32_t          skr_renderer_get_gpu_scopes      (skr_gpu_scope_t* out_scopes, uint32_t max_count);  // The frame skr_renderer_get_frame_timing reports, in begin order; returns the count written
SKR_API uint64_t          skr_time_now_ns                  (void);  // The clock every timestamp in skr_frame_timing_t and skr_present_info_t is on
SKR_API void              skr_mem_get_stats                (skr_mem_stats_t* out_stats);

SKR_API void              skr_pass_add_draw                (skr_pass_t* pass, skr_render_list_t* list, const void* system_data, uint32_t system_data_size);
SKR_API void              skr_pass_add_resolve             (skr_pass_t* pass, skr_material_t* resolve_material);
SKR_API void              skr_pass_add_postfx              (skr_pass_t* pass, skr_material_t* postfx_material);
SKR_API void              skr_pass_submit                  (skr_pass_t* pass);

#ifdef __cplusplus
}
#endif
