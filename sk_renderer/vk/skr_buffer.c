// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "_sk_renderer.h"
#include "skr_conversions.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

///////////////////////////////////////////////////////////////////////////////
// Helper functions
///////////////////////////////////////////////////////////////////////////////

skr_err_ _skr_buffer_create_vk(VkDeviceSize size, VkBufferUsageFlags usage, _skr_mem_usage_ mem_usage, skr_mem_category_ category, VkExternalMemoryHandleTypeFlags export_types, VkBuffer* out_buffer, _skr_mem_t* out_mem, void** opt_out_mapped) {
	*out_mem = (_skr_mem_t){0};
	VkExternalMemoryBufferCreateInfo external = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = export_types };
	VkResult vr = vkCreateBuffer(_skr_vk.device, &(VkBufferCreateInfo){
		.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.pNext       = export_types ? &external : NULL,
		.size        = size,
		.usage       = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	}, NULL, out_buffer);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkCreateBuffer: 0x%X", (uint32_t)vr);
		*out_buffer = VK_NULL_HANDLE;
		return skr_err_device_error;
	}

	skr_err_ err = _skr_mem_bind_buffer(*out_buffer, mem_usage, category, export_types, out_mem, opt_out_mapped);
	if (err != skr_err_success) {
		vkDestroyBuffer(_skr_vk.device, *out_buffer, NULL);
		*out_buffer = VK_NULL_HANDLE;
	}
	return err;
}

// Drivers can export some buffer usages as DMA-BUFs and not others
static bool _skr_buffer_dma_exportable(VkBufferUsageFlags usage) {
	if (!_skr_vk.has_external_memory_fd || !_skr_vk.has_external_memory_dma_buf) return false;
	VkExternalBufferProperties props = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES };
	vkGetPhysicalDeviceExternalBufferProperties(_skr_vk.physical_device, &(VkPhysicalDeviceExternalBufferInfo){
		.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
		.usage      = usage,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
	}, &props);
	return (props.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0;
}

void _skr_buffer_destroy_vk(VkBuffer buffer, _skr_mem_t mem) {
	_skr_destroy_batch_begin();
	_skr_destroy_shared_mem   (mem);
	_skr_destroy_shared_buffer(buffer);
	_skr_destroy_batch_end();
}

///////////////////////////////////////////////////////////////////////////////
// Staging cache, see _skr_staging_t. Smaller staging suballocates from
// pooled blocks, which already stay warm.

#define _SKR_STAGING_CACHE_MIN    (512u << 10) // matches the allocator's dedicated threshold for staging
#define _SKR_STAGING_CACHE_BYTES  (64u  << 20)
#define _SKR_STAGING_CACHE_SLOTS  8
#define _SKR_STAGING_CACHE_FRAMES 120 // idle longer than this and it goes back to the driver

enum { _skr_staging_free, _skr_staging_parked, _skr_staging_busy };

typedef struct {
	_skr_atomic(uint32_t) state;
	VkBuffer              buffer;
	_skr_mem_t            mem;
	void*                 mapped;
	VkDeviceSize          size;
	_skr_atomic(uint32_t) parked_frame; // frame + 1, stamped by the tick; 0 = not seen parked yet
} _skr_staging_slot_t;

static _skr_staging_slot_t   _skr_staging_slots[_SKR_STAGING_CACHE_SLOTS];
static _skr_atomic(uint64_t) _skr_staging_bytes; // held by slots in any state

// Quarter steps between powers of two, so similar sizes share buffers for at most 25% waste
static VkDeviceSize _skr_staging_round(VkDeviceSize size) {
	VkDeviceSize pow2 = 1;
	while (pow2 * 2 <= size) pow2 <<= 1;
	VkDeviceSize step = pow2 / 4 > 0 ? pow2 / 4 : 1;
	return (size + step - 1) / step * step;
}

// The smallest parked buffer that holds size without doubling it
static int32_t _skr_staging_take(VkDeviceSize size) {
	for (int32_t attempt = 0; attempt < 2; attempt++) {
		int32_t best = -1;
		for (int32_t i = 0; i < _SKR_STAGING_CACHE_SLOTS; i++) {
			const _skr_staging_slot_t* slot = &_skr_staging_slots[i];
			if (_skr_load_u32_acquire(&slot->state) != _skr_staging_parked)    continue;
			if (slot->size < size || slot->size > size * 2)                    continue;
			if (best < 0 || slot->size < _skr_staging_slots[best].size) best = i;
		}
		if (best < 0) return -1;
		_skr_staging_slot_t* slot = &_skr_staging_slots[best];
		if (!_skr_cas_acq_rel_u32(&slot->state, _skr_staging_parked, _skr_staging_busy)) continue;
		// It may have been released and refilled since the scan
		if (slot->size >= size && slot->size <= size * 2) return best;
		_skr_store_u32_release(&slot->state, _skr_staging_parked);
	}
	return -1;
}

skr_err_ _skr_staging_create(VkDeviceSize size, _skr_staging_t* out_staging) {
	*out_staging = (_skr_staging_t){ .slot = -1 };
	if (size >= _SKR_STAGING_CACHE_MIN) {
		int32_t taken = _skr_staging_take(size);
		if (taken >= 0) {
			const _skr_staging_slot_t* slot = &_skr_staging_slots[taken];
			*out_staging = (_skr_staging_t){ slot->buffer, slot->mem, slot->mapped, slot->size, taken };
			return skr_err_success;
		}
		size = _skr_staging_round(size);
	}
	out_staging->size = size;
	return _skr_buffer_create_vk(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, _skr_mem_usage_staging, skr_mem_category_staging, 0,
		&out_staging->buffer, &out_staging->mem, &out_staging->mapped);
}

// Gives a fresh buffer a slot to park in, if one is free and the cache has room
static int32_t _skr_staging_adopt(_skr_staging_t staging) {
	if (staging.size < _SKR_STAGING_CACHE_MIN) return -1;
	for (int32_t i = 0; i < _SKR_STAGING_CACHE_SLOTS; i++) {
		_skr_staging_slot_t* slot = &_skr_staging_slots[i];
		if (!_skr_cas_acq_rel_u32(&slot->state, _skr_staging_free, _skr_staging_busy)) continue;
		if (_skr_add_u64(&_skr_staging_bytes, staging.size) + staging.size > _SKR_STAGING_CACHE_BYTES) {
			_skr_add_u64(&_skr_staging_bytes, (uint64_t)0 - staging.size);
			_skr_store_u32_release(&slot->state, _skr_staging_free);
			return -1;
		}
		slot->buffer = staging.buffer;
		slot->mem    = staging.mem;
		slot->mapped = staging.mapped;
		slot->size   = staging.size;
		return i;
	}
	return -1;
}

void _skr_staging_retire(_skr_staging_t staging) {
	int32_t slot = staging.slot >= 0 ? staging.slot : _skr_staging_adopt(staging);
	if (slot >= 0) _skr_destroy_shared_staging_park(slot);
	else           _skr_buffer_destroy_vk(staging.buffer, staging.mem);
}

void _skr_staging_free_now(_skr_staging_t staging) {
	if (staging.slot >= 0) { _skr_staging_park(staging.slot); return; }
	vkDestroyBuffer(_skr_vk.device, staging.buffer, NULL);
	_skr_mem_free(staging.mem);
}

// Runs once no submission reads the slot's buffer, on whichever thread retires it
void _skr_staging_park(int32_t slot) {
	_skr_store_u32(&_skr_staging_slots[slot].parked_frame, 0);
	_skr_store_u32_release(&_skr_staging_slots[slot].state, _skr_staging_parked);
}

static void _skr_staging_release(_skr_staging_slot_t* ref_slot) {
	vkDestroyBuffer(_skr_vk.device, ref_slot->buffer, NULL);
	_skr_mem_free(ref_slot->mem);
	_skr_add_u64(&_skr_staging_bytes, (uint64_t)0 - ref_slot->size);
	ref_slot->buffer = VK_NULL_HANDLE;
	ref_slot->size   = 0;
	_skr_store_u32_release(&ref_slot->state, _skr_staging_free);
}

void _skr_staging_tick(uint32_t frame) {
	for (int32_t i = 0; i < _SKR_STAGING_CACHE_SLOTS; i++) {
		_skr_staging_slot_t* slot = &_skr_staging_slots[i];
		if (_skr_load_u32_acquire(&slot->state) != _skr_staging_parked) continue;
		uint32_t parked = _skr_load_u32(&slot->parked_frame);
		if (parked == 0)                                   { _skr_store_u32(&slot->parked_frame, frame + 1); continue; }
		if (frame + 1 - parked <= _SKR_STAGING_CACHE_FRAMES) continue;
		if (_skr_cas_acq_rel_u32(&slot->state, _skr_staging_parked, _skr_staging_busy))
			_skr_staging_release(slot);
	}
}

// After the device is idle and every destroy list has run
void _skr_staging_shutdown(void) {
	for (int32_t i = 0; i < _SKR_STAGING_CACHE_SLOTS; i++)
		if (_skr_staging_slots[i].buffer != VK_NULL_HANDLE) _skr_staging_release(&_skr_staging_slots[i]);
}

// Creation and rename slots share this, so a slot always matches the buffer it renames
static VkBufferUsageFlags _skr_buffer_usage(skr_buffer_type_ type, skr_use_ use, bool initial_data) {
	VkBufferUsageFlags usage = _skr_to_vk_buffer_usage(type);
	if (initial_data && !(use & (skr_use_dynamic | skr_use_readback))) usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	return usage;
}

static skr_mem_category_ _skr_buffer_category(skr_buffer_type_ type) {
	return (type & (skr_buffer_type_vertex | skr_buffer_type_index)) ? skr_mem_category_geometry : skr_mem_category_buffer;
}

///////////////////////////////////////////////////////////////////////////////
// Buffer creation and destruction
///////////////////////////////////////////////////////////////////////////////

static skr_err_ _skr_buffer_create(const void* opt_data, uint32_t size, skr_buffer_type_ type, skr_use_ use, skr_mem_category_ category, skr_buffer_t* out_buffer) {
	*out_buffer = (skr_buffer_t){ .size = size, .type = type, .use = use };
	bool readback = use & skr_use_readback;
	bool dynamic  = use & skr_use_dynamic;
	bool exported = use & skr_use_export;
	bool zero     = opt_data == NULL && !(use & skr_use_uninitialized);

	// A dynamic buffer moves to fresh memory on skr_buffer_set, leaving an exported FD behind
	if (dynamic && (readback || exported)) {
		skr_log(skr_log_critical, "skr_use_dynamic doesn't combine with skr_use_readback or skr_use_export");
		*out_buffer = (skr_buffer_t){0};
		return skr_err_invalid_parameter;
	}
	VkBufferUsageFlags usage = _skr_buffer_usage(type, use, opt_data != NULL || zero);
	if (exported && !_skr_buffer_dma_exportable(usage)) {
		skr_log(skr_log_critical, "skr_use_export: this device can't share a buffer of this type as a DMA-BUF");
		*out_buffer = (skr_buffer_t){0};
		return skr_err_unsupported;
	}

	VkExternalMemoryHandleTypeFlags export_types = exported ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT : 0;
	_skr_mem_usage_                 mem_usage    = readback ? _skr_mem_usage_readback : dynamic ? _skr_mem_usage_stream : opt_data ? _skr_mem_usage_upload : _skr_mem_usage_gpu;
	void*                           mapped       = NULL;
	skr_err_                        err          = _skr_buffer_create_vk(size, usage, mem_usage, category, export_types, &out_buffer->buffer, &out_buffer->mem, &mapped);
	if (err != skr_err_success) {
		*out_buffer = (skr_buffer_t){0};
		return err;
	}
	if (dynamic || readback) out_buffer->mapped = mapped;
	out_buffer->uid = _skr_uid_new();

	// Zeroed unless asked not to, since pooled memory holds whatever its last owner left
	if (opt_data == NULL && !zero) return skr_err_success;
	// Memory the CPU can write directly needs no staging copy: vkQueueSubmit
	// makes earlier host writes visible to anything it runs
	if (mapped) {
		if (opt_data) memcpy(mapped, opt_data, size);
		else          memset(mapped, 0, size);
		return skr_err_success;
	}

	_skr_staging_t staging = { .slot = -1 };
	if (opt_data) {
		err = _skr_staging_create(size, &staging);
		if (err != skr_err_success) {
			vkDestroyBuffer(_skr_vk.device, out_buffer->buffer, NULL);
			_skr_mem_free(out_buffer->mem);
			*out_buffer = (skr_buffer_t){0};
			return err;
		}
		memcpy(staging.mapped, opt_data, size);
	}

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	if (opt_data) vkCmdCopyBuffer(ctx.cmd, staging.buffer, out_buffer->buffer, 1, &(VkBufferCopy){ .size = out_buffer->size });
	else          vkCmdFillBuffer(ctx.cmd, out_buffer->buffer, 0, VK_WHOLE_SIZE, 0);

	// The copy carries no implicit dependency with later reads. Those reads
	// may land in this same command buffer (_skr_cmd_acquire hands back the
	// active one, so creation can nest inside an open context), or in a
	// later submission on this queue — submissions overlap freely. Either
	// way the barrier below is what orders them.
	VkAccessFlags2        dst_access = 0;
	VkPipelineStageFlags2 dst_stage  = 0;
	if (type & skr_buffer_type_vertex) {
		dst_access |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
		dst_stage  |= VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
	}
	if (type & skr_buffer_type_index) {
		dst_access |= VK_ACCESS_2_INDEX_READ_BIT;
		dst_stage  |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
	}
	if (type & skr_buffer_type_constant) {
		dst_access |= VK_ACCESS_2_UNIFORM_READ_BIT;
		dst_stage  |= _SKR_SHADER_STAGES;
	}
	if (type & skr_buffer_type_storage) {
		// SHADER_STORAGE_WRITE covers WAW against a compute pass that writes the
		// buffer on its first dispatch. Storage buffers also double as indirect args.
		dst_access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
		dst_stage  |= _SKR_SHADER_STAGES | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
	}
	if (dst_stage == 0) {
		assert(false && "skr_buffer_type_ has no barrier mapping, add one above");
		dst_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
		dst_stage  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	}
	VkBufferMemoryBarrier2 buffer_barrier = {
		.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
		.srcStageMask        = opt_data ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_CLEAR_BIT,
		.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT,
		.dstStageMask        = dst_stage,
		.dstAccessMask       = dst_access,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer              = out_buffer->buffer,
		.offset              = 0,
		.size                = out_buffer->size,
	};
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.bufferMemoryBarrierCount = 1,
		.pBufferMemoryBarriers    = &buffer_barrier,
	});

	if (opt_data) _skr_staging_retire(staging);
	_skr_cmd_release(ctx.cmd);
	return skr_err_success;
}

skr_err_ skr_buffer_create(const void* opt_data, uint32_t size_count, uint32_t size_stride,
                            skr_buffer_type_ type, skr_use_ use, skr_buffer_t* out_buffer) {
	if (!out_buffer) return skr_err_invalid_parameter;
	*out_buffer = (skr_buffer_t){0};
	if (size_count == 0 || size_stride == 0) return skr_err_invalid_parameter;

	return _skr_buffer_create(opt_data, size_count * size_stride, type, use, _skr_buffer_category(type), out_buffer);
}

bool skr_buffer_is_valid(const skr_buffer_t* buffer) {
	return buffer && buffer->buffer != VK_NULL_HANDLE;
}

///////////////////////////////////////////////////////////////////////////////
// Rename slots. skr_buffer_set writes into a slot no submission reads, and
// the slot it replaces retires through the shared destroy path, the same proof
// a destroy waits for, before anything writes it again.

typedef enum {
	_skr_slot_current,
	_skr_slot_pending, // replaced, a submission may still read it
	_skr_slot_free,
	_skr_slot_orphan,  // its buffer was destroyed while pending; retiring frees it
} _skr_slot_;

// Slots live until their buffer is destroyed: render list items keep the
// handle they captured, so an idle slot may still be drawn
struct _skr_buffer_slot_t {
	VkBuffer              buffer;
	_skr_mem_t            mem;
	void*                 mapped;
	uint64_t              uid;
	_skr_atomic(uint32_t) state; // _skr_slot_
};

typedef struct _skr_buffer_ring_t {
	_skr_buffer_slot_t** slots;
	uint32_t             count;
	uint32_t             capacity;
	uint32_t             current;
} _skr_buffer_ring_t;

void _skr_buffer_slot_retired(_skr_buffer_slot_t* slot) {
	if (_skr_exchange_u32(&slot->state, _skr_slot_free) != _skr_slot_orphan) return;
	vkDestroyBuffer(_skr_vk.device, slot->buffer, NULL);
	_skr_mem_free(slot->mem);
	_skr_free(slot);
}

static bool _skr_buffer_ring_add(_skr_buffer_ring_t* ref_ring, _skr_buffer_slot_t* slot) {
	if (ref_ring->count == ref_ring->capacity) {
		uint32_t             capacity = ref_ring->capacity == 0 ? 4 : ref_ring->capacity * 2;
		_skr_buffer_slot_t** slots    = _skr_realloc(ref_ring->slots, capacity * sizeof(_skr_buffer_slot_t*));
		if (!slots) return false;
		ref_ring->slots    = slots;
		ref_ring->capacity = capacity;
	}
	ref_ring->slots[ref_ring->count++] = slot;
	return true;
}

// The buffer's own allocation becomes the first slot
static _skr_buffer_ring_t* _skr_buffer_ring_create(const skr_buffer_t* buffer) {
	_skr_buffer_ring_t* ring = _skr_calloc(1, sizeof(_skr_buffer_ring_t));
	_skr_buffer_slot_t* slot = _skr_malloc(sizeof(_skr_buffer_slot_t));
	if (!ring || !slot || !_skr_buffer_ring_add(ring, slot)) {
		_skr_free(ring);
		_skr_free(slot);
		return NULL;
	}
	*slot = (_skr_buffer_slot_t){ .buffer = buffer->buffer, .mem = buffer->mem, .mapped = buffer->mapped, .uid = buffer->uid, .state = _skr_slot_current };
	return ring;
}

// A free slot, or a new one when the set rate outruns the ring
static _skr_buffer_slot_t* _skr_buffer_ring_take(_skr_buffer_ring_t* ref_ring, const skr_buffer_t* buffer) {
	for (uint32_t i = 0; i < ref_ring->count; i++)
		if (_skr_load_u32(&ref_ring->slots[i]->state) == _skr_slot_free) return ref_ring->slots[i];

	_skr_buffer_slot_t* taken = _skr_malloc(sizeof(_skr_buffer_slot_t));
	if (!taken) return NULL;
	*taken = (_skr_buffer_slot_t){ .uid = _skr_uid_new(), .state = _skr_slot_free };
	if (_skr_buffer_create_vk(buffer->size, _skr_buffer_usage(buffer->type, buffer->use, false), _skr_mem_usage_stream, (skr_mem_category_)buffer->mem.category, 0,
	                          &taken->buffer, &taken->mem, &taken->mapped) != skr_err_success
	    || !_skr_buffer_ring_add(ref_ring, taken)) {
		if (taken->buffer != VK_NULL_HANDLE) {
			vkDestroyBuffer(_skr_vk.device, taken->buffer, NULL);
			_skr_mem_free(taken->mem);
		}
		_skr_free(taken);
		return NULL;
	}
	return taken;
}

void skr_buffer_set(skr_buffer_t* ref_buffer, const void* data, uint32_t size_bytes) {
	if (!ref_buffer || !data) return;

	if (!(ref_buffer->use & skr_use_dynamic)) {
		skr_log(skr_log_critical, "skr_buffer_set only supports dynamic buffers");
		return;
	}

	uint32_t copy_size = size_bytes < ref_buffer->size ? size_bytes : ref_buffer->size;

	if (!ref_buffer->_ring) ref_buffer->_ring = _skr_buffer_ring_create(ref_buffer);
	_skr_buffer_ring_t* ring = ref_buffer->_ring;
	_skr_buffer_slot_t* next = ring ? _skr_buffer_ring_take(ring, ref_buffer) : NULL;
	if (!next) {
		skr_log(skr_log_critical, "skr_buffer_set: out of memory for a rename slot, overwriting data that may still be in use");
		memcpy(ref_buffer->mapped, data, copy_size);
		return;
	}

	memcpy(next->mapped, data, copy_size);
	_skr_store_u32(&next->state, _skr_slot_current);

	_skr_buffer_slot_t* prev = ring->slots[ring->current];
	_skr_store_u32(&prev->state, _skr_slot_pending);
	_skr_destroy_shared_buffer_slot(prev);

	for (uint32_t i = 0; i < ring->count; i++)
		if (ring->slots[i] == next) ring->current = i;
	ref_buffer->buffer = next->buffer;
	ref_buffer->mem    = next->mem;
	ref_buffer->mapped = next->mapped;
	ref_buffer->uid    = next->uid;
}

void skr_buffer_peek(const skr_buffer_t *buffer, void *ref_buffer, uint32_t buffer_size) {
	if (!buffer || !ref_buffer) return;

	if (!(buffer->use & (skr_use_dynamic | skr_use_readback))) {
		skr_log(skr_log_critical, "skr_buffer_peek only supports dynamic and readback buffers");
		return;
	}

	if (!buffer->mapped) {
		skr_log(skr_log_critical, "Buffer is not mapped");
		return;
	}

	// Copy min of requested size and actual buffer size
	uint32_t copy_size = buffer_size < buffer->size ? buffer_size : buffer->size;
	memcpy(ref_buffer, buffer->mapped, copy_size);
}

uint32_t skr_buffer_get_size(const skr_buffer_t* buffer) {
	return buffer ? buffer->size : 0;
}

int32_t skr_buffer_dma_fd(const skr_buffer_t* buffer) {
	if (!buffer || !(buffer->use & skr_use_export) || buffer->mem.block == 0) return -1;

	int32_t  fd = -1;
	VkResult vr = vkGetMemoryFdKHR(_skr_vk.device, &(VkMemoryGetFdInfoKHR){
		.sType      = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
		.memory     = _skr_mem_memory(buffer->mem),
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
	}, &fd);
	if (vr != VK_SUCCESS) {
		skr_log(skr_log_warning, "vkGetMemoryFdKHR: 0x%X", (uint32_t)vr);
		return -1;
	}
	return fd;
}

// A fence wait alone doesn't make device writes visible to the host
VkBufferMemoryBarrier2 _skr_readback_host_barrier(VkBuffer staging, VkDeviceSize size) {
	return (VkBufferMemoryBarrier2){
		.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
		.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT,
		.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT,
		.dstStageMask        = VK_PIPELINE_STAGE_2_HOST_BIT,
		.dstAccessMask       = VK_ACCESS_2_HOST_READ_BIT,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer              = staging,
		.offset              = 0,
		.size                = size,
	};
}

// Internal state for readback: the host-visible staging snapshot
typedef struct _skr_buffer_readback_internal_t {
	VkBuffer   staging_buffer;
	_skr_mem_t staging_mem;
} _skr_buffer_readback_internal_t;

skr_err_ skr_buffer_readback(const skr_buffer_t* buffer, skr_buffer_readback_t* out_readback) {
	if (!buffer || !out_readback) return skr_err_invalid_parameter;
	memset(out_readback, 0, sizeof(*out_readback));

	// Storage is the only type both backends can copy out of; see the header
	if (!(buffer->type & skr_buffer_type_storage)) {
		skr_log(skr_log_critical, "skr_buffer_readback needs a storage-type buffer");
		return skr_err_unsupported;
	}

	VkBuffer   staging_buffer;
	_skr_mem_t staging_mem;
	void*      mapped;
	skr_err_   err = _skr_buffer_create_vk(buffer->size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, _skr_mem_usage_readback, skr_mem_category_staging, 0,
		&staging_buffer, &staging_mem, &mapped);
	if (err != skr_err_success) return err;

	_skr_cmd_ctx_t ctx = _skr_cmd_acquire();

	// Order the copy after shader writes and the initial-data upload
	VkBufferMemoryBarrier2 before_copy = {
		.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
		.srcStageMask        = _SKR_SHADER_STAGES | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
		.srcAccessMask       = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
		.dstStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT,
		.dstAccessMask       = VK_ACCESS_2_TRANSFER_READ_BIT,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer              = buffer->buffer,
		.offset              = 0,
		.size                = buffer->size,
	};
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.bufferMemoryBarrierCount = 1,
		.pBufferMemoryBarriers    = &before_copy,
	});

	vkCmdCopyBuffer(ctx.cmd, buffer->buffer, staging_buffer, 1, &(VkBufferCopy){ .size = buffer->size });

	// Later shader writes wait on the copy (WAR: execution-only, no cache flush),
	// and the copied bytes become visible to the host once the fence signals.
	VkBufferMemoryBarrier2 after_copy[2] = {
		{
			.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
			.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask       = 0,
			.dstStageMask        = _SKR_SHADER_STAGES,
			.dstAccessMask       = 0,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer              = buffer->buffer,
			.offset              = 0,
			.size                = buffer->size,
		},
		_skr_readback_host_barrier(staging_buffer, buffer->size),
	};
	_skr_cmd_barrier(ctx.cmd, &(VkDependencyInfo){
		.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.bufferMemoryBarrierCount = 2,
		.pBufferMemoryBarriers    = after_copy,
	});

	// Future before release, matching skr_tex_readback: release submits this
	// command buffer when the readback isn't nested inside a larger batch
	skr_future_t future = skr_future_get();
	_skr_cmd_release(ctx.cmd);

	_skr_buffer_readback_internal_t* internal = (_skr_buffer_readback_internal_t*)_skr_malloc(sizeof(_skr_buffer_readback_internal_t));
	internal->staging_buffer = staging_buffer;
	internal->staging_mem    = staging_mem;

	out_readback->data      = mapped;
	out_readback->size      = buffer->size;
	out_readback->future    = future;
	out_readback->_internal = internal;
	return skr_err_success;
}

void skr_buffer_readback_destroy(skr_buffer_readback_t* ref_readback) {
	if (!ref_readback || !ref_readback->_internal) return;
	_skr_buffer_readback_internal_t* internal = (_skr_buffer_readback_internal_t*)ref_readback->_internal;

	// No wait: the copy may sit in a command buffer this thread has yet to
	// submit, and blocking on that here deadlocks
	_skr_buffer_destroy_vk(internal->staging_buffer, internal->staging_mem);
	_skr_free(internal);

	*ref_readback = (skr_buffer_readback_t){0};
}

void skr_buffer_set_name(skr_buffer_t* ref_buffer, const char* name) {
	if (!ref_buffer || ref_buffer->buffer == VK_NULL_HANDLE) return;
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_BUFFER, (uint64_t)ref_buffer->buffer, name);
}

// Private when only this thread's command buffers have read it (the bump ring)
typedef enum {
	_skr_buffer_free_shared,   // any thread may have bound it
	_skr_buffer_free_private,  // only this thread's command buffers read it (the bump ring)
	_skr_buffer_free_now,      // every fence that could read it has been waited
} _skr_buffer_free_;

static void _skr_buffer_free_pair(_skr_buffer_free_ how, _skr_mem_t mem, VkBuffer buffer) {
	switch (how) {
		case _skr_buffer_free_shared:  _skr_destroy_shared_mem (mem); _skr_destroy_shared_buffer (buffer); break;
		case _skr_buffer_free_private: _skr_destroy_private_mem(mem); _skr_destroy_private_buffer(buffer); break;
		case _skr_buffer_free_now:     vkDestroyBuffer(_skr_vk.device, buffer, NULL); _skr_mem_free(mem); break;
	}
}

static void _skr_buffer_release(skr_buffer_t* ref_buffer, _skr_buffer_free_ how) {
	if (ref_buffer->buffer == VK_NULL_HANDLE) return;

	_skr_destroy_batch_begin();
	_skr_buffer_ring_t* ring = ref_buffer->_ring;
	if (ring) {
		// A pending slot's retire item still holds it, so that frees it instead
		for (uint32_t i = 0; i < ring->count; i++) {
			_skr_buffer_slot_t* slot = ring->slots[i];
			if (_skr_exchange_u32(&slot->state, _skr_slot_orphan) == _skr_slot_pending) continue;
			_skr_buffer_free_pair(how, slot->mem, slot->buffer);
			_skr_free(slot);
		}
		_skr_free(ring->slots);
		_skr_free(ring);
	} else {
		_skr_buffer_free_pair(how, ref_buffer->mem, ref_buffer->buffer);
	}
	_skr_destroy_batch_end();

	*ref_buffer = (skr_buffer_t){0};
}

void skr_buffer_destroy(skr_buffer_t* ref_buffer) {
	if (!ref_buffer) return;
	_skr_buffer_release(ref_buffer, _skr_buffer_free_shared);
}

///////////////////////////////////////////////////////////////////////////////
// Bump ring, see _skr_bump_ring_t

#define _SKR_BUMP_RING_MIN (64 * 1024)

void _skr_bump_ring_init(_skr_bump_ring_t* out_ring, skr_buffer_type_ type, uint32_t alignment, const _skr_cmd_ring_slot_t* slots) {
	*out_ring = (_skr_bump_ring_t){
		.buffer_type = type,
		.alignment   = alignment > 0 ? alignment : 1,
		.slots       = slots,
	};
}

// Only called once every fence that could read the ring has been waited
void _skr_bump_ring_destroy(_skr_bump_ring_t* ref_ring) {
	_skr_buffer_release(&ref_ring->buffer, _skr_buffer_free_now);
	*ref_ring = (_skr_bump_ring_t){0};
}

void _skr_bump_ring_slot_begin(_skr_bump_ring_t* ref_ring, uint32_t slot) {
	ref_ring->slot        = slot;
	ref_ring->start[slot] = ref_ring->head;
	ref_ring->end  [slot] = ref_ring->head;
}

// Oldest position any slot still reads, or head when nothing is live
static uint64_t _skr_bump_ring_tail(const _skr_bump_ring_t* ring) {
	uint64_t tail = ring->head;
	for (uint32_t i = 0; i < skr_MAX_COMMAND_RING; i++)
		if (ring->start[i] != ring->end[i] && ring->start[i] < tail) tail = ring->start[i];
	return tail;
}

// A slot whose fence has signaled no longer reads its range. Only worth the
// driver calls when the ring is full.
static void _skr_bump_ring_poll(_skr_bump_ring_t* ref_ring) {
	for (uint32_t i = 0; i < skr_MAX_COMMAND_RING; i++) {
		if (i == ref_ring->slot || ref_ring->start[i] == ref_ring->end[i]) continue;
		if (vkGetFenceStatus(_skr_vk.device, ref_ring->slots[i].fence) == VK_SUCCESS)
			ref_ring->end[i] = ref_ring->start[i];
	}
}

// In-flight slots and descriptors written earlier still read the old buffer;
// the private destroy retires it with the recording slot's fence, which
// orders after every earlier submission.
static bool _skr_bump_ring_grow(_skr_bump_ring_t* ref_ring, uint32_t min_capacity) {
	uint32_t capacity = ref_ring->capacity == 0 ? _SKR_BUMP_RING_MIN : ref_ring->capacity;
	while (capacity < min_capacity && capacity != 0) capacity *= 2;
	if (capacity == 0) {
		skr_log(skr_log_critical, "Bump ring can't hold a %u byte write", min_capacity);
		return false;
	}
	// Create first, so a failed grow keeps the old buffer instead of none
	skr_buffer_t grown = {0};
	skr_err_ err = _skr_buffer_create(NULL, capacity, ref_ring->buffer_type, skr_use_dynamic | skr_use_uninitialized, skr_mem_category_frame, &grown);
	if (err != skr_err_success) {
		skr_log(skr_log_critical, "Bump ring couldn't grow to %u bytes: %d", capacity, err);
		return false;
	}
	_skr_buffer_release(&ref_ring->buffer, _skr_buffer_free_private);
	ref_ring->buffer   = grown;
	ref_ring->capacity = capacity;
	ref_ring->head     = 0;
	for (uint32_t i = 0; i < skr_MAX_COMMAND_RING; i++) {
		ref_ring->start[i] = 0;
		ref_ring->end  [i] = 0;
	}
	return true;
}

skr_bump_result_t _skr_bump_ring_write(_skr_bump_ring_t* ref_ring, const void* data, uint32_t size) {
	skr_bump_result_t result = {0};
	if (size == 0) return result;

	if (ref_ring->capacity < size && !_skr_bump_ring_grow(ref_ring, size)) return result;

	for (int32_t attempt = 0; ; attempt++) {
		uint64_t pos    = (ref_ring->head + ref_ring->alignment - 1) & ~(uint64_t)(ref_ring->alignment - 1);
		uint32_t offset = (uint32_t)(pos % ref_ring->capacity);
		if (offset + size > ref_ring->capacity) { // never straddle the end
			pos   += ref_ring->capacity - offset;
			offset = 0;
		}
		uint64_t end = pos + size;
		if (end - _skr_bump_ring_tail(ref_ring) <= ref_ring->capacity) {
			memcpy((uint8_t*)ref_ring->buffer.mapped + offset, data, size);
			uint32_t slot = ref_ring->slot;
			if (ref_ring->start[slot] == ref_ring->end[slot]) ref_ring->start[slot] = pos;
			ref_ring->end[slot] = end;
			ref_ring->head      = end;
			return (skr_bump_result_t){ .buffer = ref_ring->buffer.buffer, .uid = ref_ring->buffer.uid, .offset = offset };
		}
		if (attempt == 0) { _skr_bump_ring_poll(ref_ring); continue; }
		if (!_skr_bump_ring_grow(ref_ring, ref_ring->capacity * 2)) return result;
	}
}
