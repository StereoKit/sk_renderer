// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#pragma once

#include "sk_renderer.h"
#include "skr_vulkan.h"
#include "../_skr_shared.h"

#include <volk.h>
#include <threads.h>

///////////////////////////////////////////////////////////////////////////////
// Memory allocation wrappers
///////////////////////////////////////////////////////////////////////////////

void* _skr_malloc (size_t size);
void* _skr_calloc (size_t count, size_t size);
void* _skr_realloc(void* ptr, size_t size);
void  _skr_free   (void* ptr);

///////////////////////////////////////////////////////////////////////////////
// Internal state
///////////////////////////////////////////////////////////////////////////////

// Boolean renderpass features, packed into skr_pipeline_renderpass_key_t.flags
// so a new boolean costs no struct layout churn.
typedef enum {
	skr_rp_flag_resolve_subpass    = 1 << 0, // Manual MSAA resolve subpass between geometry and postfx
	skr_rp_flag_custom_resolve     = 1 << 1, // VK_SUBPASS_DESCRIPTION_SHADER_RESOLVE_BIT_QCOM on resolve subpass
	skr_rp_flag_postfx_reads_depth = 1 << 2, // Postfx subpasses get depth as an input attachment. Under MSAA,
	                                         // geometry resolves depth on-tile (VK_KHR_depth_stencil_resolve)
	skr_rp_flag_postfx_depth_ms    = 1 << 3, // ...unless a depth-reading shader declared it as SubpassInputMS,
	                                         // which reads MSAA depth directly and skips that on-tile resolve
	skr_rp_flag_tile_shading       = 1 << 4, // VK_QCOM_tile_shading pass: a postfx shader reads an
	                                         // attachment as a tile attachment (neighborhood reads on-tile)
	skr_rp_flag_resolve_reads_depth= 1 << 5, // Tracked apart from the postfx flag so a depth-free resolve
	                                         // releases depth from tile memory after the geometry subpass
	skr_rp_flag_depth_load         = 1 << 6, // Load depth instead of clearing; only set for stored (readable) depth
	skr_rp_flag_stencil_load       = 1 << 7, // Same, for stencil
} skr_rp_flag_;

typedef struct {
	VkFormat              color_format;
	VkFormat              depth_format;
	VkFormat              resolve_format;
	VkSampleCountFlagBits samples;
	VkAttachmentStoreOp   depth_store_op;   // How to store depth (STORE or DONT_CARE)
	VkAttachmentLoadOp    color_load_op;    // How to load color (LOAD, CLEAR, or DONT_CARE)
	uint32_t              view_mask;        // 0 = single-view, non-zero = multiview (e.g. 0x3 for stereo)
	uint32_t              correlation_mask; // Bitmask of views that see the same geometry from different
	                                        // viewpoints (e.g. VR stereo eyes). The driver may reuse
	                                        // vertex processing, clipping, and binning across correlated
	                                        // views. Set to view_mask for stereo VR (0x3 for 2 eyes),
	                                        // 0 for cubemap faces (0x3F view_mask, 0x0 correlation) or
	                                        // independent array layers where each view sees different
	                                        // content. Single-view (view_mask=0x1) should use 0x1.
	uint8_t               subpass_index;    // 0 for geometry, 1+ for resolve/postfx subpasses
	uint8_t               postfx_count;     // 0 = single-subpass (legacy), 1+ = multi-subpass with postfx
	uint8_t               tile_apron[2];    // VkRenderPassTileShadingCreateInfoQCOM::tileApronSize, from
	                                        // the postfx shader's //--apron meta, clamped to maxApronSize
	uint32_t              flags;            // skr_rp_flag_* bits
	VkFormat              postfx_output_format;     // Format of the final postfx output attachment
	VkImageLayout         final_color_layout;       // 0 or COLOR_ATTACHMENT_OPTIMAL = default; SHADER_READ_ONLY = readable
	VkImageLayout         final_resolve_layout;     // 0 or COLOR_ATTACHMENT_OPTIMAL = default; SHADER_READ_ONLY = readable
	VkImageLayout         final_depth_layout;       // 0 or DEPTH_STENCIL_ATTACHMENT_OPTIMAL = default; DEPTH_STENCIL_READ_ONLY = readable
	VkImageLayout         final_scene_layout;       // Postfx passes: the geometry color when it's the caller's texture, 0 = attachment
} skr_pipeline_renderpass_key_t;
// The renderpass cache deduplicates by memcmp over this struct, so its layout
// must have no padding holes — every byte a named field, single-byte fields in
// groups of 4/8. The assert trips when a new field breaks that; re-pack (or add
// explicit pad bytes) rather than letting uninitialized padding poison dedup.
_Static_assert(sizeof(skr_pipeline_renderpass_key_t) == 60, "renderpass key must stay padding-free for memcmp dedup");

#define SKR_QUEUE_TYPE_COUNT    4   // graphics, present, transfer, video_decode
#define skr_MAX_COMMAND_RING    8   // Number of command buffers per thread
#define skr_MARKER_CHUNK_SIZE   8   // skr_future_get_queue slots per chunk
#define skr_MARKER_CHUNK_MAX    64  // Chunk table size, far past any real backlog
#define skr_MAX_THREAD_POOLS    16  // Maximum concurrent threads

// PostFX multi-subpass limits
#define SKR_POSTFX_MAX_ATTACHMENTS 8
#define SKR_POSTFX_MAX_SUBPASSES   (SKR_PASS_MAX_POSTFX + 2)  // geometry + resolve + postfx

// Stage the swapchain acquire semaphore is waited at (_skr_cmd_end_submit).
// A first write to an acquired image must source from this stage, or it runs
// ahead of the wait: barrier src scopes and external subpass dependencies.
#define _SKR_ACQUIRE_WAIT_STAGE VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT

// Every stage a resource may be read from after an upload, copy or transition.
// A dst mask only reaches logically later stages, so FRAGMENT alone misses VS.
#define _SKR_SHADER_STAGES (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)

#define SKR_VK_CHECK_RET(vkResult, fnName, returnVal) { VkResult __vr = (vkResult); if (__vr != VK_SUCCESS) { skr_log(skr_log_critical, "%s: 0x%X", fnName, (uint32_t)__vr); return returnVal; } }
#define SKR_VK_CHECK_NRET(vkResult, fnName) { VkResult __vr = (vkResult); if (__vr != VK_SUCCESS) { skr_log(skr_log_critical, "%s: 0x%X", fnName, (uint32_t)__vr); } }

typedef struct _skr_buffer_slot_t _skr_buffer_slot_t; // skr_buffer.c

// Deferred destruction. A list runs LIFO, so push dependents first: memory
// before image, conversion before sampler.
#define FOREACH_DESTROY_TYPE(X) \
	X(buffer,               VkBuffer,                vkDestroyBuffer)                \
	X(image,                VkImage,                 vkDestroyImage)                 \
	X(image_view,           VkImageView,             vkDestroyImageView)             \
	X(sampler,              VkSampler,               vkDestroySampler)               \
	X(framebuffer,          VkFramebuffer,           vkDestroyFramebuffer)           \
	X(render_pass,          VkRenderPass,            vkDestroyRenderPass)            \
	X(pipeline,             VkPipeline,              vkDestroyPipeline)              \
	X(pipeline_layout,      VkPipelineLayout,        vkDestroyPipelineLayout)        \
	X(descriptor_set_layout,VkDescriptorSetLayout,   vkDestroyDescriptorSetLayout)   \
	X(shader_module,        VkShaderModule,          vkDestroyShaderModule)          \
	X(ycbcr_conversion,     VkSamplerYcbcrConversion,vkDestroySamplerYcbcrConversion) \
	X(desc_template,        VkDescriptorUpdateTemplate, vkDestroyDescriptorUpdateTemplate)

typedef enum {
	#define MAKE_ENUM(name, type, func) skr_destroy_type_##name,
	FOREACH_DESTROY_TYPE(MAKE_ENUM)
	#undef MAKE_ENUM
	skr_destroy_type_bind_pool_slots,  // handle = start, aux = count
	skr_destroy_type_desc_set,         // handle = set, aux = pool index in the owning thread's cache; private only
	skr_destroy_type_mem,              // handle = _skr_mem_t
	skr_destroy_type_buffer_slot,      // handle = a dynamic buffer's rename slot, which this frees for reuse
	skr_destroy_type_staging_park,     // handle = staging cache slot, which this makes reusable
} skr_destroy_type_;

typedef struct {
	skr_destroy_type_ type;
	uint32_t          aux;
	uint64_t          handle;
} skr_destroy_item_t;

// Zero is an empty list. Only its owning thread touches it.
typedef struct skr_destroy_list_t {
	skr_destroy_item_t* items;
	uint32_t            count;
	uint32_t            capacity;
} skr_destroy_list_t;

// Shared destroys in transit on the lock-free pending stack. A block is
// stamped with the first submit whose fence covers it, and any later submit
// frees it once that fence has signaled.
typedef struct _skr_destroy_block_t {
	skr_destroy_list_t           list;
	skr_future_t                 covered_by;  // slot NULL until stamped
	struct _skr_destroy_block_t* next;
} _skr_destroy_block_t;

// Sampler cache for deduplicating VkSampler objects
// Most textures use one of a handful of sampler configurations
typedef struct {
	skr_tex_sampler_t settings;
	VkSampler         sampler;
	uint32_t          ref_count;
} _skr_sampler_entry_t;

typedef struct {
	_skr_sampler_entry_t* entries;
	uint32_t              count;
	uint32_t              capacity;
	mtx_t                 mutex;
} _skr_sampler_cache_t;

// The three bump-buffer bindings (material params, system data, instance
// data). Without push descriptors they are dynamic-offset descriptors, so a
// set survives across frames and the draw supplies the offsets, in binding
// order, for every dynamic binding the layout declares.
typedef struct {
	uint32_t bindings[3];
	uint32_t offsets [3];
	uint32_t count;
} _skr_dyn_offsets_t;

// Everything one bind needs: the writes, the infos they point at, and the
// dynamic offsets the draw supplies
#define _SKR_DESC_WRITES_MAX (_SKR_SHADER_MAX_BUFFERS + _SKR_SHADER_MAX_IMAGES)
typedef struct {
	VkWriteDescriptorSet   writes      [_SKR_DESC_WRITES_MAX];
	uint64_t               uids        [_SKR_DESC_WRITES_MAX]; // what each write points at, for the set cache
	VkDescriptorBufferInfo buffer_infos[_SKR_SHADER_MAX_BUFFERS];
	VkDescriptorImageInfo  image_infos [_SKR_SHADER_MAX_IMAGES];
	VkImage                images      [_SKR_SHADER_MAX_IMAGES]; // parallel to image_infos, for compute hazard tracking
	uint32_t               write_ct;
	uint32_t               buffer_ct;
	uint32_t               image_ct;
	uint16_t               write_buf_mask; // buffer_infos bits bound as readwrite
	uint16_t               read_buf_mask;  // buffer_infos bits read by shader (storage or compute-written uniform)
	uint16_t               write_img_mask; // images bits bound as readwrite
	uint16_t               read_img_mask;  // images bits read by shader
	uint8_t                write_usage;    // _skr_write_usage_ bits of bound RW resources
	bool                   draw_reads;     // a draw reads memory a dispatch may write, see _skr_cmd_note_draw_reads
	_skr_dyn_offsets_t     dyn;
} _skr_desc_writes_t;

// One descriptor in update template order, see _skr_material_layout_t
typedef union {
	VkDescriptorImageInfo  image;
	VkDescriptorBufferInfo buffer;
} _skr_desc_info_t;

// Everything binding a material's descriptors needs, one per pipeline material
typedef struct {
	VkPipelineLayout           layout;
	_skr_desc_layout_t         descriptor_layout;
	uint32_t                   dyn_bindings[3]; // dynamic-offset bindings of descriptor_layout, ascending
	uint32_t                   dyn_count;
	VkDescriptorUpdateTemplate gfx_template;    // the vertex and pixel bindings, null without any
	uint16_t                   gfx_bindings[_SKR_DESC_WRITES_MAX]; // binding of each template entry
	uint32_t                   gfx_count;
} _skr_material_layout_t;

///////////////////////////////////////////////////////////////////////////////

#define _SKR_SHARED_POOL_SETS 128

// Other threads read generation and the fence under the queue mutex, and a
// blocking wait holds `waiters` instead, so the owner can only reset or
// destroy the fence when neither is in progress
typedef struct {
	VkCommandBuffer       cmd;
	VkFence               fence;        // Null until the slot's first use, which reads as "never submitted"
	skr_destroy_list_t    destroy_list;
	uint64_t              generation;   // Starts at 1 and never resets, so a stale future can't match a reused slot
	_skr_atomic(uint32_t) waiters;      // Threads blocked in skr_future_wait on this fence
	VkDescriptorPool*     shared_pools; // set 0 for the slot's lists, reset when the slot is reused, grown as a frame needs
	uint32_t              shared_pool_count;
	uint32_t              shared_pool_cur;
} _skr_cmd_ring_slot_t;

// skr_future_get_queue's slots, usable from any thread. Futures point at `slot`.
typedef struct {
	_skr_cmd_ring_slot_t slot;
	_skr_atomic(void*)   claimed;       // Non-null while a caller is preparing the slot
} _skr_marker_t;

// Per-frame transient data (material params, system data, instance data,
// compute $Globals) for one thread: one host-visible buffer shared by every
// command ring slot, each slot's writes forming one contiguous range that its
// fence retires. Positions are absolute and never wrap, so the tail scan can
// order them directly; the buffer offset is position % capacity.
typedef struct {
	skr_buffer_t                buffer;
	uint32_t                    capacity;
	uint64_t                    head;                          // next write position
	uint64_t                    start[skr_MAX_COMMAND_RING];   // each slot's live range, empty when start == end
	uint64_t                    end  [skr_MAX_COMMAND_RING];
	uint32_t                    slot;                          // the slot recording now
	const _skr_cmd_ring_slot_t* slots;                         // the owning thread's ring, for fence polling
	skr_buffer_type_            buffer_type;
	uint32_t                    alignment;
} _skr_bump_ring_t;

typedef struct skr_bump_result_t {
	VkBuffer buffer; // VK_NULL_HANDLE when the write failed
	uint64_t uid;    // the buffer's, see _skr_uid_new
	uint32_t offset;
} skr_bump_result_t;

// Command context returned from command begin/acquire
typedef struct {
	VkCommandBuffer     cmd;
	_skr_bump_ring_t*   const_ring;
	_skr_bump_ring_t*   storage_ring;
} _skr_cmd_ctx_t;

// Resolved material descriptors per bind slice, pushed from or held in a set
// on devices without push descriptors. Thread-private, so no locking.
#define _SKR_DESC_CACHE_SHIFT      8
#define _SKR_DESC_CACHE_CHUNK      (1u << _SKR_DESC_CACHE_SHIFT)
#define _SKR_DESC_CACHE_MAX_CHUNKS 1024 // must cover the bind pool's whole index range, see _SKR_BIND_MAX_CHUNKS
typedef struct {
	VkDescriptorSet            set;
	uint64_t                   hash;         // of the writes the set was built from, 0 = empty
	uint64_t                   key;          // identity of the binds infos and set hold, see _skr_bind_material; 0 = empty
	uint64_t                   layout_uid;   // compared exactly, since slots reuse handles and uids are sequential
	uint64_t                   params_uid;
	_skr_desc_info_t*          infos;        // in gfx_template order
	VkPipelineLayout           layout;
	VkDescriptorUpdateTemplate gfx_template;
	uint8_t                    info_cap;
	int8_t                     param_idx;    // infos entry of the material params, -1 = none
	uint8_t                    dyn_count;
	uint8_t                    write_usage;  // _skr_write_usage_ bits when graphics stages bind RW storage
	bool                       note_reads;   // binds memory a dispatch may write
	uint8_t                    pool;         // index into _skr_desc_cache_t.pools
} _skr_desc_cache_entry_t;

typedef struct {
	_skr_desc_cache_entry_t* chunks[_SKR_DESC_CACHE_MAX_CHUNKS];
	VkDescriptorPool*        pools;         // free-set pools, a new one opens when none has room
	uint16_t*                pool_used;     // live sets per pool
	bool*                    pool_no_room;  // refused an alloc with sets left; cleared by the next free from it
	uint32_t                 pool_count;
	uint32_t                 pool_capacity;
} _skr_desc_cache_t;

#define _SKR_TRACK_BUFS 24
#define _SKR_TRACK_IMGS 16

typedef struct {
	VkCommandPool          cmd_pool;
	_skr_cmd_ring_slot_t   cmd_ring[skr_MAX_COMMAND_RING];
	_skr_bump_ring_t       const_ring;      // material params, system data, compute $Globals
	_skr_bump_ring_t       storage_ring;    // instance data
	_skr_desc_cache_t      desc_cache;
	skr_destroy_list_t     shared_open;     // Shared destroys waiting on this thread's next submit
	uint32_t               cur;             // Slot recording now (ref_count > 0) or last submitted
	uint32_t               thread_idx;
	_skr_atomic(int32_t)   ref_count;       // Open-buffer depth; other threads read it at submit
	uint32_t               pending_draw;            // _skr_write_ bits recorded here but not yet visible to draws
	uint32_t               pending_compute;         // the same, for dispatches
	uint32_t               pending_indirect;        // the same, for indirect draw/dispatch args
	uint32_t               pending_host;            // the same, for host reads after submit
	uint8_t                pending_draw_usage;      // _skr_write_usage_ bits still unflushed to draws
	uint8_t                pending_compute_usage;   // _skr_write_usage_ bits still unflushed to compute
	bool                   draw_reads;              // draws here read memory a dispatch may write
	VkBuffer               dirty_bufs[_SKR_TRACK_BUFS];
	VkImage                dirty_imgs[_SKR_TRACK_IMGS];
	VkBuffer               read_bufs [_SKR_TRACK_BUFS];
	VkImage                read_imgs [_SKR_TRACK_IMGS];
	uint8_t                dirty_buf_ct;
	uint8_t                dirty_img_ct;
	uint8_t                read_buf_ct;
	uint8_t                read_img_ct;
	bool                   dirty_all;
	bool                   read_all;
	bool                   alive;
} _skr_vk_thread_t;

// A frame split by skr_cmd_flush times each submission separately, so idle gaps between them don't count
#define _SKR_FRAME_SEGMENTS 4
#define _SKR_FRAME_QUERIES  (_SKR_FRAME_SEGMENTS * 2)
#define _SKR_GPU_SCOPES     32
#define _SKR_GPU_SCOPE_DEPTH 8
#define _SKR_FLIGHT_QUERIES (_SKR_FRAME_QUERIES + _SKR_GPU_SCOPES * 2) // frame segments, then scope begin/end pairs

typedef struct {
	VkInstance               instance;
	VkPhysicalDevice         physical_device;
	VkDevice                 device;
	VkQueue                  graphics_queue;
	VkQueue                  present_queue;
	VkQueue                  transfer_queue;
	uint32_t                 graphics_queue_family;
	uint32_t                 present_queue_family;
	uint32_t                 transfer_queue_family;
	uint32_t                 video_decode_queue_family;  // UINT32_MAX if not available
	mtx_t                    queue_mutexes[SKR_QUEUE_TYPE_COUNT]; // Mutexes for unique queues (graphics, present, transfer, video_decode)
	mtx_t*                   graphics_queue_mutex;     // Pointer to correct mutex (may alias)
	mtx_t*                   present_queue_mutex;      // Pointer to correct mutex (may alias)
	mtx_t*                   transfer_queue_mutex;     // Pointer to correct mutex (may alias)
	mtx_t*                   video_decode_queue_mutex; // Pointer to correct mutex (may alias, NULL if no video decode)
	VkPipelineCache          pipeline_cache;

	// Descriptor set 0, shared by every graphics pipeline: system and instance data
	VkDescriptorSetLayout    shared_set_layout;
	VkDescriptorSetLayout    empty_set_layout;        // set 1 of a split shader with no material binds
	VkPipelineLayout         shared_pipeline_layout;  // just set 0, for binding it
	skr_buffer_t             shared_dummy;            // fills set 0 bindings a draw has no data for
	VkDescriptorPool         shared_dummy_pool;
	VkDescriptorSet          shared_dummy_set;
	VkDebugUtilsMessengerEXT debug_messenger;
	bool                     validation_enabled;
	bool                     has_push_descriptors;        // VK_KHR_push_descriptor support
	bool                     has_astc_decode_mode;        // VK_EXT_astc_decode_mode, linear LDR ASTC views decode to UNORM8
	bool                     has_astc_decode_e5;          // decodeModeSharedExponent, HDR ASTC views decode to E5B9G9R9
	bool                     has_astc_hdr;                // VK_EXT_texture_compression_astc_hdr, the SFLOAT ASTC formats
	bool                     has_depth_clamp;             // VkPhysicalDeviceFeatures::depthClamp support
	bool                     has_fill_mode_non_solid;     // VkPhysicalDeviceFeatures::fillModeNonSolid support
	bool                     has_external_memory_fd;      // VK_KHR_external_memory_fd
	bool                     has_external_memory_win32;   // VK_KHR_external_memory_win32
	bool                     has_android_hardware_buffer; // VK_ANDROID_external_memory_android_hardware_buffer
	bool                     has_external_memory_dma_buf; // VK_EXT_external_memory_dma_buf
	bool                     has_drm_format_modifier;     // VK_EXT_image_drm_format_modifier
	bool                     has_sync_fd_export;          // VK_KHR_external_semaphore_fd, with SYNC_FD semaphores exportable
	bool                     has_video_decode;            // VK_KHR_video_decode_queue + related extensions
	bool                     has_ycbcr_conversion;        // VkPhysicalDeviceSamplerYcbcrConversionFeatures::samplerYcbcrConversion
	bool                     has_custom_resolve;          // VK_QCOM_render_pass_shader_resolve
	bool                     has_create_renderpass2;      // VK_KHR_create_renderpass2
	bool                     has_depth_stencil_resolve;   // VK_KHR_depth_stencil_resolve (implies create_renderpass2)
	bool                              has_sync2;                   // VK_KHR_synchronization2
	PFN_vkCmdPipelineBarrier2         cmd_pipeline_barrier2;       // NULL without has_sync2
	bool                              has_timeline_semaphore;      // VK_KHR_timeline_semaphore
	PFN_vkGetSemaphoreCounterValueKHR get_semaphore_counter_value; // NULL without has_timeline_semaphore
	PFN_vkWaitSemaphoresKHR           wait_semaphores;             // NULL without has_timeline_semaphore
	VkSemaphore                       queue_timeline;              // Signaled by skr_future_get_queue when available
	uint64_t                          queue_timeline_val;          // Guarded by graphics_queue_mutex
	bool                     has_present_fence;           // VK_EXT_swapchain_maintenance1, fences observe present completion
	bool                     has_present_timing;          // VK_EXT_present_timing, presentTiming feature
	bool                     has_present_wait2;           // VK_KHR_present_id2 + VK_KHR_present_wait2
	bool                     has_present_wait;            // VK_KHR_present_id + VK_KHR_present_wait
	bool                     has_display_timing_google;   // VK_GOOGLE_display_timing (Android)
	bool                     has_calibrated_timestamps;   // VK_KHR/EXT_calibrated_timestamps with a device + host domain pair
	PFN_vkGetCalibratedTimestampsKHR get_calibrated_timestamps; // Whichever spelling the driver enabled, NULL without has_calibrated_timestamps
	VkTimeDomainKHR          host_time_domain;            // The domain skr_time_now_ns reads
	uint64_t                 calib_device_ticks;          // Last calibration pair, device ticks and host ns
	uint64_t                 calib_host_ns;
	uint64_t                 frame_present_id[SKR_MAX_FRAMES_IN_FLIGHT]; // The present each frame fed, 0 if none
	skr_surface_t*           frame_surface   [SKR_MAX_FRAMES_IN_FLIGHT]; // and the surface it went to; cleared on surface destroy
	bool                     has_store_op_none;           // VK_ATTACHMENT_STORE_OP_NONE, from any of the KHR/EXT/QCOM extensions
	bool                     has_subpass_merge_feedback;  // VK_EXT_subpass_merge_feedback + feature bit
	bool                     has_subgroup_size_control;   // VK_EXT_subgroup_size_control + subgroupSizeControl feature
	bool                     has_storage_without_format;  // shaderStorageImage(Write+Read)WithoutFormat, for format Unknown storage access
	bool                     has_qcom_image_proc;         // VK_QCOM_image_processing + all three feature bits, plus its
	                                                      // SPIR-V 1.4 prerequisites (VK_KHR_spirv_1_4 + shader_float_controls)
	                                                      // and VK_KHR_format_feature_flags2
	bool                     has_qcom_tile_shading;       // VK_QCOM_tile_shading fragment-stage set (tileShading,
	                                                      // fragmentStage, colorAttachments, sampledAttachments, apron)
	                                                      // + VK_QCOM_tile_properties + synchronization2 + renderpass2
	uint32_t                 max_tile_apron;              // VkPhysicalDeviceTileShadingPropertiesQCOM::maxApronSize
	VkSampler                sampler_image_proc;          // The one legal QCOM image-processing sampler config (nearest,
	                                                      // clamp-to-edge, lod 0); bound in place of the texture's own
	                                                      // sampler on bindings whose meta shape declares bit 6
	uint32_t                 min_subgroup_size;           // From VkPhysicalDeviceSubgroupSizeControlPropertiesEXT
	uint32_t                 max_subgroup_size;
	VkShaderStageFlags       required_subgroup_size_stages; // Stages that allow VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
	bool                     initialized;
	uint32_t                 max_multiview_view_count;    // From VkPhysicalDeviceMultiviewProperties

	// Capability system (runtime-queried feature support)
	bool                     capabilities[skr_capability_max];

	char**                   enabled_instance_exts;       // Copied enabled ext names, for skr_vk_ext_enabled
	uint32_t                 enabled_instance_ext_count;
	char**                   enabled_device_exts;         // Copied enabled ext names, for skr_vk_ext_enabled
	uint32_t                 enabled_device_ext_count;

	// Shader-support mask: bit (1 << sksc_feature_bit_) set iff that device
	// feature is actually enabled at device creation. Compared against a
	// shader meta's `features` by skr_shader_check_support. See skr_initialize.c
	// where it's built, and keep it in sync as new features get enabled.
	uint64_t                 enabled_features;

	// Memory allocators
	void*                  (*malloc_func) (size_t size);
	void*                  (*calloc_func) (size_t count, size_t size);
	void*                  (*realloc_func)(void* ptr, size_t size);
	void                   (*free_func)   (void* ptr);

	skr_buffering_           buffering;
	bool                     in_frame;  // True when between frame_begin and frame_end
	VkSemaphore              frame_sync_semaphore;  // skr_renderer_frame_end_fd's, made on first use. Exporting unsignals it for the next frame
	uint32_t                 frame;
	uint32_t                 flight_idx;

	// GPU timing (single query pool, 2 queries per frame)
	VkQueryPool              timestamp_pool;
	float                    timestamp_period;       // ns per tick
	uint32_t                 min_ubo_offset_align;   // minUniformBufferOffsetAlignment
	uint32_t                 min_ssbo_offset_align;  // minStorageBufferOffsetAlignment
	uint32_t                 max_compute_groups[3];  // maxComputeWorkGroupCount
	int32_t                  max_msaa_samples;       // Maximum supported MSAA sample count
	uint32_t                 max_storage_size;       // maxStorageBufferRange, capped by maxMemoryAllocationSize
	uint64_t                 frame_timestamps[SKR_MAX_FRAMES_IN_FLIGHT][_SKR_FRAME_QUERIES];  // [frame][segment start/end pairs]
	uint32_t                 frame_segments  [SKR_MAX_FRAMES_IN_FLIGHT];  // submissions the frame's timestamps cover
	skr_gpu_scope_t          scopes          [SKR_MAX_FRAMES_IN_FLIGHT][_SKR_GPU_SCOPES];  // gpu_ns filled at readback
	uint32_t                 scope_count     [SKR_MAX_FRAMES_IN_FLIGHT];
	int32_t                  scope_open      [_SKR_GPU_SCOPE_DEPTH];  // the frame's open scopes, -1 for one that wasn't recorded
	uint32_t                 scope_open_count;
	uint32_t                 scope_overflow;     // begins past _SKR_GPU_SCOPE_DEPTH, which their ends unwind first
	int32_t                  scope_late      [_SKR_GPU_SCOPES];  // ended inside a render pass, so frame_end writes their ends
	uint32_t                 scope_late_count;
	skr_gpu_scope_t          scope_results   [_SKR_GPU_SCOPES];  // the frame last_frame_timing reports
	uint32_t                 scope_result_count;
	bool                     scope_warned;
	bool                     has_timestamps;
	bool                     has_multi_draw_indirect;
	uint32_t                 max_draw_indirect;  // draws one indirect call may read

	// CPU timing (wall-clock time for frame work, excluding vsync)
	uint64_t                 cpu_frame_start_ns  [SKR_MAX_FRAMES_IN_FLIGHT];
	uint64_t                 cpu_frame_end_ns    [SKR_MAX_FRAMES_IN_FLIGHT];
	uint64_t                 cpu_frame_wait_ns   [SKR_MAX_FRAMES_IN_FLIGHT];  // Accumulated wait time to subtract
	skr_frame_timing_t       last_frame_timing;      // Snapshot taken when a frame's timestamps are read back
	bool                     last_frame_timing_valid;

	// Current render pass (for pipeline lookup)
	int32_t                  current_renderpass_idx;
	bool                     in_pass;                  // Between skr_renderer_begin_pass and end_pass, where scopes can't write timestamps

	// Command system
	bool                     has_dedicated_transfer;
	_skr_vk_thread_t         thread_pools[skr_MAX_THREAD_POOLS];
	mtx_t                    thread_pool_mutex;
	_skr_atomic(_skr_marker_t*) marker_chunks[skr_MARKER_CHUNK_MAX]; // Fence-only slots for skr_future_get_queue, chunks never move once published
	_skr_atomic(uint32_t)    marker_next;     // Where the next marker claim scan starts
	_skr_atomic(uint32_t)    main_pool_idx;   // The frame thread's pool; shared destroys retire on its submits
	_skr_atomic(_skr_destroy_block_t*) pending; // Shared destroys waiting on a fence, see _skr_destroy_retire
	_skr_atomic(uint64_t)    next_uid;        // see _skr_uid_new

	// Default assets
	skr_tex_t                default_tex[_skr_default_count]; // by _skr_default_

	// Built-in mipgen fallbacks. Used by skr_tex_generate_mips when no shader
	// is passed and the texture format doesn't support blit.
	skr_shader_t             builtin_mipgen_2d;
	skr_shader_t             builtin_mipgen_cube;

	// Sampler cache
	_skr_sampler_cache_t     sampler_cache;
} _skr_vk_t;

extern _skr_vk_t _skr_vk;

// Identity for anything a descriptor can point at. Driver handle values get
// reused once an object is destroyed; these never are, so caches key on them.
static inline uint64_t _skr_uid_new(void) { return _skr_add_u64(&_skr_vk.next_uid, 1) + 1; }

// The loader moves system and instance data to set 0 in shaders with these stages
static inline bool _skr_shader_split(const skr_shader_t* shader) { return shader->vertex_stage.shader != VK_NULL_HANDLE || shader->pixel_stage.shader != VK_NULL_HANDLE; }
static inline uint32_t _skr_shader_material_set(const skr_shader_t* shader) { return _skr_shader_split(shader) ? SKSC_SET_MATERIAL : SKSC_SET_SHARED; }

///////////////////////////////////////////////////////////////////////////////
// Internal helpers
///////////////////////////////////////////////////////////////////////////////

VkFramebuffer         _skr_framebuffer_get                  (VkRenderPass render_pass, const skr_tex_t* const* attachments, uint32_t count, uint32_t width, uint32_t height); // Cached; caller holds the pipeline lock
VkSampler             _skr_sampler_create_vk                (VkDevice device, skr_tex_sampler_t settings);
skr_err_              _skr_tex_create_scratch               (const skr_tex_t* template_src, skr_tex_t* out_tex);
VkImageLayout         _skr_tex_take_entry                   (skr_tex_t* ref_tex);
VkAccessFlags2        _skr_layout_src_access                (VkImageLayout layout);
VkPipelineStageFlags2 _skr_tex_src_stage                    (const skr_tex_t* tex, VkImageLayout layout);
void                  _skr_rest_scope                       (VkImageLayout rest, VkPipelineStageFlags2* out_stage, VkAccessFlags2* out_access);
VkImageViewType       _skr_tex_view_type                    (skr_tex_flags_ flags);
VkResult              _skr_tex_create_view                  (const skr_tex_t* tex, VkImage image, VkImageViewType view_type, VkImageView* out_view);
skr_err_              _skr_ycbcr_create                     (VkFormat format, const void* opt_pnext, VkSamplerYcbcrModelConversion model, VkSamplerYcbcrRange range, VkComponentMapping components, VkChromaLocation x_chroma_offset, VkChromaLocation y_chroma_offset, VkSamplerYcbcrConversion* out_conversion, VkSampler* out_sampler);
VkDescriptorSetLayout _skr_shader_make_layout               (VkDevice device, bool has_push_descriptors, bool split, const sksc_shader_meta_t* meta, skr_stage_ stage_mask, const VkSampler* immutable_samplers, const int32_t* immutable_sampler_slots, int32_t immutable_sampler_count, VkDescriptorSetLayoutBinding* opt_out_bindings, uint32_t* opt_out_count);
void                  _skr_shader_resolve_spec_constants    (const sksc_shader_meta_t* meta, const skr_spec_constant_t* specs, uint32_t spec_count, uint32_t out_values[SKR_MAX_SPEC_CONSTANTS]);
const VkSpecializationInfo* _skr_shader_make_spec_info      (const sksc_shader_meta_t* meta, const uint32_t* spec_values, VkSpecializationMapEntry out_entries[SKR_MAX_SPEC_CONSTANTS], VkSpecializationInfo* out_info);

// Timing helpers
uint64_t              _skr_time_get_ns                      (void);
uint64_t              _skr_time_from_host_domain            (uint64_t stamp);  // A raw host_time_domain stamp onto the _skr_time_get_ns scale
void                  _skr_frame_note_present               (const skr_surface_t* surface, uint64_t id);  // Joins a present to the frame that just ended, when it was that frame's surface

void                  _skr_binds_init                       (const sksc_shader_meta_t* meta, bool globals, skr_material_bind_t* out_binds); // meta's buffers then resources, nothing bound

// Material descriptor caching. Returns -1 on success, or the failing bind index if a resource is missing.
int32_t               _skr_material_add_writes              (const skr_material_bind_t* binds, uint32_t bind_ct, skr_stage_ stage_mask, bool split, const int32_t* ignore_slots, int32_t ignore_ct, _skr_desc_writes_t* ref_writes);
const char*           _skr_material_bind_name               (const sksc_shader_meta_t* meta, int32_t bind_idx);

// Bind pool management
void                  _skr_bind_pool_init                   (void);
void                  _skr_bind_pool_shutdown               (void);
int32_t               _skr_bind_pool_alloc                  (uint32_t count);  // Returns start index, -1 on failure
void                  _skr_bind_pool_free                   (int32_t start, uint32_t count);
skr_material_bind_t*  _skr_bind_pool_get                    (int32_t start);   // Get pointer to slot (NULL if invalid)

// Sampler cache management
void                  _skr_sampler_cache_init               (void);
void                  _skr_sampler_cache_shutdown           (void);
void                  _skr_mipgen_materials_init            (void);
void                  _skr_mipgen_materials_shutdown        (void);
void                  _skr_mipgen_material_release          (const skr_shader_t* shader);
void                  _skr_shader_param_write               (const sksc_shader_meta_t* meta, void* param_buffer, uint32_t param_buffer_size, const char* name, sksc_shader_var_ type, uint32_t count, const void* data);
VkSampler             _skr_sampler_cache_acquire            (skr_tex_sampler_t settings);  // Get or create sampler, increment ref
void                  _skr_sampler_cache_release            (skr_tex_sampler_t settings);  // Decrement ref, destroy if zero

// Bump allocator management
void                  _skr_bump_ring_init                   (_skr_bump_ring_t* out_ring, skr_buffer_type_ type, uint32_t alignment, const _skr_cmd_ring_slot_t* slots);
void                  _skr_bump_ring_destroy                (_skr_bump_ring_t* ref_ring);
void                  _skr_bump_ring_slot_begin             (_skr_bump_ring_t* ref_ring, uint32_t slot);
skr_bump_result_t     _skr_bump_ring_write                  (_skr_bump_ring_t* ref_ring, const void* data, uint32_t size);

// Device memory (skr_memory.c), requested by what it's for rather than by property flags
typedef enum {
	_skr_mem_usage_gpu,      // device only: textures, static buffers, targets
	_skr_mem_usage_stream,   // CPU writes often, GPU reads: dynamic buffers, bump rings
	_skr_mem_usage_staging,  // CPU writes once, GPU copies
	_skr_mem_usage_readback, // GPU writes, CPU reads
	_skr_mem_usage_lazy,     // transient attachments, tile memory where the GPU has it
	_skr_mem_usage_upload,   // device only, but mapped when VRAM is host visible, so static data skips staging
	_skr_mem_usage_max,
} _skr_mem_usage_;

void                  _skr_mem_init                         (void);
void                  _skr_mem_shutdown                     (void);
void                  _skr_mem_tick                         (uint32_t frame); // Once per frame: returns long-empty blocks to the driver
skr_err_              _skr_mem_bind_buffer                  (VkBuffer buffer, _skr_mem_usage_ usage, skr_mem_category_ category, VkExternalMemoryHandleTypeFlags export_types, _skr_mem_t* out_mem, void** opt_out_mapped);
skr_err_              _skr_mem_bind_image                   (VkImage  image,  VkImageUsageFlags image_usage, _skr_mem_usage_ usage, skr_mem_category_ category, _skr_mem_t* out_mem);
_skr_mem_t            _skr_mem_import                       (VkDeviceMemory memory, VkDeviceSize size); // Takes ownership; zero on failure, and the caller still owns memory
void                  _skr_mem_free                         (_skr_mem_t mem);
VkDeviceMemory        _skr_mem_memory                       (_skr_mem_t mem); // The allocation it lives in, VK_NULL_HANDLE when none
bool                  _skr_mem_has_lazy                     (void);
uint32_t              _skr_mem_find_type                    (uint32_t type_bits, _skr_mem_usage_ usage); // For imports, which allocate their own; UINT32_MAX when none fits
skr_err_              _skr_buffer_create_vk                 (VkDeviceSize size, VkBufferUsageFlags usage, _skr_mem_usage_ mem_usage, skr_mem_category_ category, VkExternalMemoryHandleTypeFlags export_types, VkBuffer* out_buffer, _skr_mem_t* out_mem, void** opt_out_mapped);
void                  _skr_buffer_destroy_vk                (VkBuffer buffer, _skr_mem_t mem); // Shared destroy, once no submission reads it

// Upload source for one copy. Large ones come from and return to a small
// cache, since a fresh allocation's first write pays for the kernel zeroing it.
typedef struct {
	VkBuffer     buffer;
	_skr_mem_t   mem;
	void*        mapped;
	VkDeviceSize size;
	int32_t      slot; // staging cache slot, -1 for none
} _skr_staging_t;
skr_err_              _skr_staging_create                   (VkDeviceSize size, _skr_staging_t* out_staging);
void                  _skr_staging_retire                   (_skr_staging_t staging); // parks or frees it once no submission reads it
void                  _skr_staging_free_now                 (_skr_staging_t staging); // never submitted
void                  _skr_staging_park                     (int32_t slot);
void                  _skr_staging_tick                     (uint32_t frame);
void                  _skr_staging_shutdown                 (void);
void                  _skr_destroy_shared_staging_park      (int32_t slot);
VkBufferMemoryBarrier2 _skr_readback_host_barrier           (VkBuffer staging, VkDeviceSize size); // COPY → HOST

// Render list sorting
void                  _skr_render_list_sort                 (skr_render_list_t* ref_list);

// Debug
void                  _skr_set_debug_name                   (VkDevice device, VkObjectType type, uint64_t handle, const char* name);
void                  _skr_append_str                       (char* ref_str, size_t str_size, const char* text);
void                  _skr_append_vertex_format             (char* ref_str, size_t str_size, const skr_vert_component_t* components, uint32_t component_count);
const char*           _skr_semantic_name                    (skr_semantic_ semantic);
void                  _skr_append_material_config           (char* ref_str, size_t str_size, const _skr_pipeline_material_key_t* mat_key);
void                  _skr_append_renderpass_config         (char* ref_str, size_t str_size, const skr_pipeline_renderpass_key_t* rp_key);
void                  _skr_log_descriptor_writes            (const VkWriteDescriptorSet* writes, uint32_t write_ct, uint32_t buffer_ct, uint32_t image_ct);

// Images sit at rest_layout between operations; an operation leaves its images there
VkImageMemoryBarrier2 _skr_tex_barrier_info                 (const skr_tex_t* tex, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
void                  _skr_tex_layout_barrier               (VkCommandBuffer cmd, const skr_tex_t* tex, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
void                  _skr_tex_from_rest                    (VkCommandBuffer cmd, skr_tex_t* ref_tex, VkImageLayout new_layout, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
void                  _skr_tex_to_rest                      (VkCommandBuffer cmd, skr_tex_t* ref_tex, VkImageLayout old_layout);
void                  _skr_tex_init                         (VkCommandBuffer cmd, skr_tex_t* ref_tex);
VkImageLayout         _skr_tex_sample_layout                (const skr_tex_t*     tex); // Canonical layout for sampling a sk_renderer-owned texture (matches descriptor imageLayout)
const skr_tex_t*      _skr_tex_array_view_src               (const skr_tex_t*     tex);
VkImageLayout         _skr_tex_rest_layout                  (const skr_tex_t*     tex); // Layout every operation leaves the image in, from its flags
VkImageLayout         _skr_tex_attachment_layout            (const skr_tex_t*     tex); // Canonical layout for using a texture as a render-pass attachment (color vs depth, picked from aspect_mask)

// vkDeviceWaitIdle with every queue mutex held; the plain call implicitly
// uses all queues and races worker-thread submits (skr_initialize.c)
void                  _skr_device_wait_idle                 (void);

// Command buffer management
bool                  _skr_cmd_init                         (void);
void                  _skr_cmd_shutdown                     (void);
_skr_vk_thread_t*     _skr_cmd_get_thread                   (void);
_skr_cmd_ctx_t        _skr_cmd_begin                        (void);
skr_future_t          _skr_cmd_end_submit                   (const VkSemaphore* opt_waits, uint32_t wait_count, const VkSemaphore* opt_signals, uint32_t signal_count);
// Shader writes a later command in the same command buffer may read. Producers
// note them, consumers flush them, and every command buffer ends flushed.
typedef enum {
	_skr_write_compute  = 1 << 0,
	_skr_write_graphics = 1 << 1, // vertex/fragment storage writes
} _skr_write_;

typedef enum {
	_skr_write_usage_fs         = 1 << 0, // fragment shader read/write
	_skr_write_usage_vs         = 1 << 1, // vertex shader read/write
	_skr_write_usage_vertex     = 1 << 2, // buffer with skr_buffer_type_vertex
	_skr_write_usage_index      = 1 << 3, // buffer with skr_buffer_type_index
	_skr_write_usage_uniform    = 1 << 4, // buffer with skr_buffer_type_constant
	_skr_write_usage_indirect   = 1 << 5, // buffer with skr_buffer_type_storage (may feed indirect args)
	_skr_write_usage_attachment = 1 << 6, // texture with skr_tex_flags_writeable | skr_tex_flags_compute
	_skr_write_usage_host       = 1 << 7, // buffer with skr_use_readback | skr_use_export
} _skr_write_usage_;

void                  _skr_cmd_barrier                      (VkCommandBuffer cmd, const VkDependencyInfo* info);
void                  _skr_cmd_note_writes                  (uint32_t writes, uint8_t usage);
void                  _skr_cmd_note_draw_reads              (void); // compute-writable buffers/textures or indirect args: later dispatches wait for these draws
void                  _skr_cmd_flush_for_draw               (VkCommandBuffer cmd, bool allow_indirect, bool allow_vertex_input, bool allow_vertex_shader, bool allow_color_attachment);
void                  _skr_cmd_flush_for_compute            (VkCommandBuffer cmd, const _skr_desc_writes_t* writes, VkBuffer opt_indirect);
void                  _skr_cmd_note_compute_dispatch        (const _skr_desc_writes_t* writes, VkBuffer opt_indirect);
void                  _skr_frame_segment_split              (VkCommandBuffer cmd, bool opening);
void                  _skr_shared_set_init                  (void);
void                  _skr_shared_set_shutdown              (void);
VkDescriptorSet       _skr_cmd_shared_set                   (skr_bump_result_t system, uint32_t system_size, skr_bump_result_t instance, uint32_t instance_range);
void                  _skr_cmd_bind_shared_set              (VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkDescriptorSet set);
_skr_cmd_ctx_t        _skr_cmd_acquire                      (void);
void                  _skr_cmd_release                      (VkCommandBuffer buffer);

// Deferred destruction. Shared: anything another thread may have bound, frees
// once a fence that covers every open buffer has signaled. Private: only this
// thread's command buffers used it, frees with the recording slot's fence.
void                  _skr_destroy_list_execute             (skr_destroy_list_t* ref_list, _skr_desc_cache_t* opt_ref_cache);
_skr_destroy_block_t* _skr_destroy_retire                   (skr_destroy_list_t* ref_shared_open, skr_future_t cover, bool may_stamp);
void                  _skr_destroy_execute_blocks           (_skr_destroy_block_t* opt_blocks);
void                  _skr_destroy_disown                   (const _skr_cmd_ring_slot_t* slots);
uint32_t              _skr_destroy_drain                    (void);
void                  _skr_destroy_batch_begin              (void);  // Brackets a compound destroy so its items stay one ordered block
void                  _skr_destroy_batch_end                (void);

void                  _skr_destroy_shared_buffer                   (VkBuffer                 handle);
void                  _skr_destroy_shared_image                    (VkImage                  handle);
void                  _skr_destroy_shared_image_view               (VkImageView              handle);
void                  _skr_destroy_shared_sampler                  (VkSampler                handle);
void                  _skr_destroy_shared_framebuffer              (VkFramebuffer            handle);
void                  _skr_destroy_shared_render_pass              (VkRenderPass             handle);
void                  _skr_destroy_shared_pipeline                 (VkPipeline               handle);
void                  _skr_destroy_shared_pipeline_layout          (VkPipelineLayout         handle);
void                  _skr_destroy_shared_descriptor_set_layout    (VkDescriptorSetLayout    handle);
void                  _skr_destroy_shared_shader_module            (VkShaderModule           handle);
void                  _skr_destroy_shared_ycbcr_conversion         (VkSamplerYcbcrConversion handle);
void                  _skr_destroy_shared_desc_template            (VkDescriptorUpdateTemplate handle);
void                  _skr_destroy_shared_bind_pool_slots          (int32_t start, uint32_t count);
void                  _skr_destroy_shared_mem                      (_skr_mem_t mem);
void                  _skr_destroy_shared_buffer_slot              (_skr_buffer_slot_t* slot);
void                  _skr_buffer_slot_retired                     (_skr_buffer_slot_t* slot); // No submission reads it anymore

void                  _skr_destroy_private_buffer             (VkBuffer      handle);
void                  _skr_destroy_private_mem                (_skr_mem_t     mem);
void                  _skr_destroy_private_image_view         (VkImageView   handle);
void                  _skr_destroy_private_framebuffer        (VkFramebuffer handle);
void                  _skr_destroy_private_desc_set           (VkDescriptorSet set, uint8_t pool);

// Descriptor binding: push descriptors, or the per-thread set cache without them
void                  _skr_desc_writes_begin                (_skr_desc_writes_t* out_writes, int32_t material_idx);
void                  _skr_write_buffer                     (_skr_desc_writes_t* ref_writes, uint32_t binding, bool storage, VkBuffer buffer, uint64_t uid, uint32_t offset, uint32_t range);
void                  _skr_write_image                      (_skr_desc_writes_t* ref_writes, uint32_t binding, VkDescriptorType type, VkSampler sampler, VkImageView view, uint64_t uid, VkImageLayout layout);
bool                  _skr_bind_material                    (VkCommandBuffer cmd, int32_t material_idx, int32_t bind_start, uint32_t bind_count, skr_bump_result_t params, uint32_t params_size, int32_t* out_fail_idx);
bool                  _skr_bind_descriptors                 (VkCommandBuffer cmd, VkPipelineBindPoint bind_point, uint32_t set, int32_t bind_start, VkPipelineLayout layout, _skr_desc_layout_t desc_layout, _skr_desc_writes_t* ref_writes);
void                  _skr_desc_cache_destroy               (_skr_desc_cache_t* ref_cache);
void                  _skr_desc_cache_free                  (_skr_desc_cache_t* ref_cache, VkDescriptorSet set, uint8_t pool);
uint32_t              _skr_shader_dyn_bindings              (const sksc_shader_meta_t* meta, skr_stage_ stage_mask, bool has_push_descriptors, bool split, uint32_t out_bindings[3]);
uint32_t              _skr_pipeline_get_dyn_bindings        (int32_t material_idx, uint32_t out_bindings[3]);
