// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#include "_sk_renderer.h"
#include "skr_pipeline.h"

#include <assert.h>
#include <threads.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

///////////////////////////////////////////////////////////////////////////////

thread_local int32_t _skr_thread_idx = -1;

static void         _skr_cmd_slot_retire(_skr_cmd_ring_slot_t* ref_slot, bool destroy_fence);
static skr_future_t _skr_cmd_submit     (_skr_vk_thread_t* ref_pool, const VkSemaphore* opt_waits, uint32_t wait_count, const VkSemaphore* opt_signals, uint32_t signal_count);
static void         _skr_shared_pools_free(_skr_cmd_ring_slot_t* ref_slot);

///////////////////////////////////////////////////////////////////////////////

bool _skr_cmd_init(void) {
	memset(_skr_vk.thread_pools, 0, sizeof(_skr_vk.thread_pools));
	_skr_vk.queue_timeline     = VK_NULL_HANDLE;
	_skr_vk.queue_timeline_val = _skr_gen_floor;
	if (_skr_vk.has_timeline_semaphore) {
		VkSemaphoreTypeCreateInfo type_info = {
			.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
			.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
			.initialValue  = _skr_gen_floor,
		};
		VkResult vr = vkCreateSemaphore(_skr_vk.device, &(VkSemaphoreCreateInfo){
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
			.pNext = &type_info,
		}, NULL, &_skr_vk.queue_timeline);
		if (vr != VK_SUCCESS) {
			skr_log(skr_log_warning, "vkCreateSemaphore (timeline): 0x%X", (uint32_t)vr);
			_skr_vk.queue_timeline         = VK_NULL_HANDLE;
			_skr_vk.has_timeline_semaphore = false;
		} else {
			_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_SEMAPHORE, (uint64_t)_skr_vk.queue_timeline, "Queue_Timeline_Semaphore");
		}
	}
	return true;
}

///////////////////////////////////////////////////////////////////////////////

void _skr_cmd_shutdown(void) {
	_skr_device_wait_idle();

	mtx_lock(&_skr_vk.thread_pool_mutex);
	for (uint32_t i = 0; i < skr_MAX_THREAD_POOLS; i++) {
		_skr_vk_thread_t *thread = &_skr_vk.thread_pools[i];
		_skr_bump_ring_destroy(&thread->const_ring);
		_skr_bump_ring_destroy(&thread->storage_ring);
		for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++) {
			if (thread->cmd_ring[c].fence == VK_NULL_HANDLE) continue;
			_skr_destroy_list_execute(&thread->cmd_ring[c].destroy_list, &thread->desc_cache);
			_skr_free(thread->cmd_ring[c].destroy_list.items);
			vkDestroyFence(_skr_vk.device, thread->cmd_ring[c].fence, NULL);
			_skr_shared_pools_free(&thread->cmd_ring[c]);
		}
		_skr_destroy_list_execute(&thread->shared_open, &thread->desc_cache);
		_skr_free(thread->shared_open.items);
		_skr_desc_cache_destroy(&thread->desc_cache); // after the lists, which free sets into it
		if (thread->cmd_pool != VK_NULL_HANDLE)
			vkDestroyCommandPool(_skr_vk.device, thread->cmd_pool, NULL);

		memset(thread, 0, sizeof(*thread)); // Not a compound literal, see _skr_atomic
	}
	mtx_unlock(&_skr_vk.thread_pool_mutex);

	for (uint32_t c = 0; c < skr_MARKER_CHUNK_MAX && _skr_vk.marker_chunks[c]; c++) {
		for (uint32_t m = 0; m < skr_MARKER_CHUNK_SIZE; m++) {
			if (_skr_vk.marker_chunks[c][m].slot.fence != VK_NULL_HANDLE)
				vkDestroyFence(_skr_vk.device, _skr_vk.marker_chunks[c][m].slot.fence, NULL);
		}
		_skr_free(_skr_vk.marker_chunks[c]);
		_skr_vk.marker_chunks[c] = NULL;
	}
	if (_skr_vk.queue_timeline != VK_NULL_HANDLE) {
		vkDestroySemaphore(_skr_vk.device, _skr_vk.queue_timeline, NULL);
		_skr_vk.queue_timeline = VK_NULL_HANDLE;
	}
	_skr_vk.marker_next = 0;
	_skr_destroy_drain();

	// Each thread's pool index is a thread_local this loop can't reach. Reset
	// the calling thread's so a later skr_init can re-register it.
	_skr_thread_idx = -1;
}

///////////////////////////////////////////////////////////////////////////////

_skr_vk_thread_t* _skr_cmd_get_thread(void) {
	if (_skr_thread_idx >= 0) {
		return &_skr_vk.thread_pools[_skr_thread_idx];
	}
	return NULL;
}

///////////////////////////////////////////////////////////////////////////////

void skr_thread_init(void) {
	// Already initialized for this thread
	if (_skr_thread_idx >= 0) {
		skr_log(skr_log_critical, "Thread already initialized with index %d", _skr_thread_idx);
		return;
	}

	// Create command pool first (outside the lock)
	_skr_vk_thread_t thread = {
		.alive = true,
		.cur   = skr_MAX_COMMAND_RING - 1, // so the first begin takes slot 0
	};
	VkResult vr = vkCreateCommandPool(_skr_vk.device, &(VkCommandPoolCreateInfo){
		.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = _skr_vk.graphics_queue_family,
	}, NULL, &thread.cmd_pool);
	SKR_VK_CHECK_RET(vr, "vkCreateCommandPool",);

	// Lock and find an available slot
	mtx_lock(&_skr_vk.thread_pool_mutex);

	// Search for first available slot (either never used or marked non-alive)
	int32_t thread_idx = -1;
	for (uint32_t i = 0; i < skr_MAX_THREAD_POOLS; i++) {
		if (!_skr_vk.thread_pools[i].alive) {
			thread_idx = i;
			break;
		}
	}

	if (thread_idx < 0) {
		mtx_unlock(&_skr_vk.thread_pool_mutex);
		vkDestroyCommandPool(_skr_vk.device, thread.cmd_pool, NULL);
		skr_log(skr_log_critical, "Exceeded maximum thread pools (%d)", skr_MAX_THREAD_POOLS);
		return;
	}

	// Generations outlive the pool's previous owner, so its futures never match
	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++)
		thread.cmd_ring[c].generation = _skr_vk.thread_pools[thread_idx].cmd_ring[c].generation;

	// Register thread - set thread_idx and copy to array atomically
	_skr_thread_idx                  = thread_idx;
	thread.thread_idx                = thread_idx;
	_skr_vk.thread_pools[thread_idx] = thread;
	_skr_vk_thread_t* pool = &_skr_vk.thread_pools[thread_idx];
	_skr_bump_ring_init(&pool->const_ring,   skr_buffer_type_constant, _skr_vk.min_ubo_offset_align,  pool->cmd_ring);
	_skr_bump_ring_init(&pool->storage_ring, skr_buffer_type_storage,  _skr_vk.min_ssbo_offset_align, pool->cmd_ring);

	mtx_unlock(&_skr_vk.thread_pool_mutex);

	char name[64];
	snprintf(name, sizeof(name), "CommandPool_thr%d", thread_idx);
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_COMMAND_POOL, (uint64_t)thread.cmd_pool, name);

	return;
}

///////////////////////////////////////////////////////////////////////////////

bool skr_thread_is_initialized(void) {
	return _skr_thread_idx >= 0;
}

///////////////////////////////////////////////////////////////////////////////

void skr_thread_shutdown(void) {
	if (_skr_thread_idx < 0) {
		skr_log(skr_log_warning, "Thread not initialized, nothing to shutdown");
		return;
	}

	_skr_vk_thread_t *thread = &_skr_vk.thread_pools[_skr_thread_idx];

	// An open scope here is an app bug, but its buffer holds real work and
	// its fence would never signal, so submit it rather than hang below
	assert(thread->ref_count == 0 && "skr_thread_shutdown inside an open skr_cmd_begin scope");
	if (thread->ref_count > 0) {
		skr_log(skr_log_warning, "skr_thread_shutdown inside an open command scope, submitting it");
		_skr_cmd_submit(thread, NULL, 0, NULL, 0);
		_skr_store_u32(&thread->ref_count, 0);
	}

	mtx_lock(&_skr_vk.thread_pool_mutex);

	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++) {
		if (thread->cmd_ring[c].fence != VK_NULL_HANDLE)
			vkWaitForFences(_skr_vk.device, 1, &thread->cmd_ring[c].fence, VK_TRUE, UINT64_MAX);
	}

	_skr_bump_ring_destroy(&thread->const_ring);
	_skr_bump_ring_destroy(&thread->storage_ring);

	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++) {
		if (thread->cmd_ring[c].fence == VK_NULL_HANDLE) continue;
		_skr_destroy_list_execute(&thread->cmd_ring[c].destroy_list, &thread->desc_cache);
		_skr_free(thread->cmd_ring[c].destroy_list.items);
	}
	_skr_desc_cache_destroy(&thread->desc_cache); // after the lists, which free sets into it
	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++)
		_skr_shared_pools_free(&thread->cmd_ring[c]);

	// Shared destroys may still be bound in the frame, so they stay pending,
	// and blocks stamped with these fences lose the stamp before the fences go
	mtx_lock(_skr_vk.graphics_queue_mutex);
	_skr_destroy_block_t* done = _skr_destroy_retire(&thread->shared_open, (skr_future_t){0}, false);
	_skr_destroy_disown(thread->cmd_ring);
	mtx_unlock(_skr_vk.graphics_queue_mutex);
	_skr_destroy_execute_blocks(done);
	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++) {
		if (thread->cmd_ring[c].fence != VK_NULL_HANDLE)
			_skr_cmd_slot_retire(&thread->cmd_ring[c], true);
	}

	if (thread->cmd_pool != VK_NULL_HANDLE)
		vkDestroyCommandPool(_skr_vk.device, thread->cmd_pool, NULL);

	// Mark as non-alive for reuse. Generations stay, so a future from this
	// thread can't match the next one to take the pool.
	thread->alive    = false;
	thread->cmd_pool = VK_NULL_HANDLE;
	thread->cur      = 0;
	_skr_store_u32(&thread->ref_count, 0);
	for (uint32_t c = 0; c < skr_MAX_COMMAND_RING; c++) {
		thread->cmd_ring[c].cmd          = VK_NULL_HANDLE;
		thread->cmd_ring[c].fence        = VK_NULL_HANDLE;
		thread->cmd_ring[c].destroy_list = (skr_destroy_list_t){0};
	}

	_skr_thread_idx = -1;

	mtx_unlock(&_skr_vk.thread_pool_mutex);
}

///////////////////////////////////////////////////////////////////////////////

// Ends the slot's generation, then resets or destroys its fence, all under
// the queue mutex: other threads read generation and the fence under it, and
// a thread blocked in skr_future_wait holds `waiters`, which only drains once
// the fence has signaled, so the spin is short.
static void _skr_cmd_slot_retire(_skr_cmd_ring_slot_t* ref_slot, bool destroy_fence) {
	mtx_lock(_skr_vk.graphics_queue_mutex);
	ref_slot->generation++;
	while (_skr_load_u32(&ref_slot->waiters) > 0)
		thrd_yield();
	if (destroy_fence) {
		vkDestroyFence(_skr_vk.device, ref_slot->fence, NULL);
		ref_slot->fence = VK_NULL_HANDLE;
	} else {
		vkResetFences(_skr_vk.device, 1, &ref_slot->fence);
	}
	mtx_unlock(_skr_vk.graphics_queue_mutex);
}

static _skr_cmd_ring_slot_t *_skr_cmd_ring_begin(_skr_vk_thread_t* ref_pool) {
	uint32_t              idx  = (ref_pool->cur + 1) % skr_MAX_COMMAND_RING;
	_skr_cmd_ring_slot_t* slot = &ref_pool->cmd_ring[idx];
	ref_pool->cur = idx;

	// A slot that has been submitted before is the oldest in flight
	if (slot->fence != VK_NULL_HANDLE) {
		vkWaitForFences(_skr_vk.device, 1, &slot->fence, VK_TRUE, UINT64_MAX);
		_skr_destroy_list_execute(&slot->destroy_list, &ref_pool->desc_cache);
		_skr_cmd_slot_retire(slot, false);
		vkResetCommandBuffer(slot->cmd, 0);
		for (uint32_t p = 0; p < slot->shared_pool_count; p++)
			vkResetDescriptorPool(_skr_vk.device, slot->shared_pools[p], 0);
		slot->shared_pool_cur = 0;
	} else {
		vkAllocateCommandBuffers(_skr_vk.device, &(VkCommandBufferAllocateInfo){
			.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandPool        = ref_pool->cmd_pool,
			.commandBufferCount = 1,
		}, &slot->cmd);
		vkCreateFence(_skr_vk.device, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &slot->fence);
		char name[64];
		snprintf(name,sizeof(name), "CommandBuffer_thr%u_%u", ref_pool->thread_idx, idx);
		_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_COMMAND_BUFFER, (uint64_t)slot->cmd, name);

		snprintf(name,sizeof(name), "Command_Fence_thr%u_%u", ref_pool->thread_idx, idx);
		_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_FENCE, (uint64_t)slot->fence, name);
		if (slot->generation == 0) slot->generation = _skr_gen_floor;
	}
	_skr_bump_ring_slot_begin(&ref_pool->const_ring,   idx);
	_skr_bump_ring_slot_begin(&ref_pool->storage_ring, idx);

	vkBeginCommandBuffer(slot->cmd, &(VkCommandBufferBeginInfo){
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	});

	return slot;
}

///////////////////////////////////////////////////////////////////////////////
// Descriptor writes

void _skr_desc_writes_begin(_skr_desc_writes_t* out_writes, int32_t material_idx) {
	out_writes->write_ct       = 0;
	out_writes->buffer_ct      = 0;
	out_writes->image_ct       = 0;
	out_writes->write_buf_mask = 0;
	out_writes->read_buf_mask  = 0;
	out_writes->write_img_mask = 0;
	out_writes->read_img_mask  = 0;
	out_writes->write_usage    = 0;
	out_writes->draw_reads     = false;
	out_writes->dyn            = (_skr_dyn_offsets_t){0};
	out_writes->dyn.count      = _skr_pipeline_get_dyn_bindings(material_idx, out_writes->dyn.bindings);
}

// Every buffer descriptor goes through here, so the layout's choice of dynamic
// vs plain is honored no matter which caller supplies the buffer
void _skr_write_buffer(_skr_desc_writes_t* ref_writes, uint32_t binding, bool storage, VkBuffer buffer, uint64_t uid, uint32_t offset, uint32_t range) {
	if (ref_writes->write_ct >= _SKR_DESC_WRITES_MAX || ref_writes->buffer_ct >= _SKR_SHADER_MAX_BUFFERS) return;
	assert((buffer == VK_NULL_HANDLE || uid != 0) && "Buffer without an identity, see _skr_uid_new");

	// A dynamic binding keeps the buffer at offset 0 in the set and takes the
	// draw's offset at bind time, so the set stays valid across frames
	bool dynamic = false;
	for (uint32_t i = 0; i < ref_writes->dyn.count; i++) {
		if (ref_writes->dyn.bindings[i] != binding) continue;
		ref_writes->dyn.offsets[i] = offset;
		dynamic = true;
	}
	VkDescriptorType type = storage
		? (dynamic ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
		: (dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
	ref_writes->buffer_infos[ref_writes->buffer_ct] = (VkDescriptorBufferInfo){
		.buffer = buffer,
		.offset = dynamic ? 0 : offset,
		.range  = range == UINT32_MAX ? VK_WHOLE_SIZE : range,
	};
	ref_writes->writes[ref_writes->write_ct] = (VkWriteDescriptorSet){
		.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstBinding      = binding,
		.descriptorCount = 1,
		.descriptorType  = type,
		.pBufferInfo     = &ref_writes->buffer_infos[ref_writes->buffer_ct],
	};
	ref_writes->uids[ref_writes->write_ct] = uid;
	ref_writes->buffer_ct++;
	ref_writes->write_ct++;
}

void _skr_write_image(_skr_desc_writes_t* ref_writes, uint32_t binding, VkDescriptorType type, VkSampler sampler, VkImageView view, uint64_t uid, VkImageLayout layout) {
	if (ref_writes->write_ct >= _SKR_DESC_WRITES_MAX || ref_writes->image_ct >= _SKR_SHADER_MAX_IMAGES) return;
	assert((view == VK_NULL_HANDLE || uid != 0) && "View without an identity, see _skr_uid_new");

	ref_writes->image_infos[ref_writes->image_ct] = (VkDescriptorImageInfo){
		.sampler     = sampler,
		.imageView   = view,
		.imageLayout = layout,
	};
	ref_writes->writes[ref_writes->write_ct] = (VkWriteDescriptorSet){
		.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstBinding      = binding,
		.descriptorCount = 1,
		.descriptorType  = type,
		.pImageInfo      = &ref_writes->image_infos[ref_writes->image_ct],
	};
	ref_writes->uids[ref_writes->write_ct] = uid;
	ref_writes->image_ct++;
	ref_writes->write_ct++;
}

static inline uint64_t _skr_hash_word(uint64_t hash, uint64_t word) {
	hash ^= word;
	hash *= 0x9E3779B97F4A7C15ull;
	return hash ^ (hash >> 29);
}

// Keys on identities rather than handles, see _skr_uid_new. Never returns 0.
static uint64_t _skr_hash_writes(uint64_t layout_uid, const _skr_desc_writes_t* writes) {
	uint64_t hash = _skr_hash_word(0x9E3779B97F4A7C15ull, layout_uid);
	for (uint32_t i = 0; i < writes->write_ct; i++) {
		const VkWriteDescriptorSet* write = &writes->writes[i];
		hash = _skr_hash_word(hash, ((uint64_t)write->dstBinding << 32) | (uint32_t)write->descriptorType);
		hash = _skr_hash_word(hash, writes->uids[i]);
		if (write->pBufferInfo) {
			hash = _skr_hash_word(hash, write->pBufferInfo->offset);
			hash = _skr_hash_word(hash, write->pBufferInfo->range);
		} else if (write->pImageInfo) {
			hash = _skr_hash_word(hash, (uint64_t)write->pImageInfo->imageLayout);
		}
	}
	return hash ? hash : 1;
}

///////////////////////////////////////////////////////////////////////////////
// Descriptor set cache, see _skr_desc_cache_t

#define _SKR_DESC_TYPE_COUNT 9
static const VkDescriptorType _skr_desc_types[_SKR_DESC_TYPE_COUNT] = {
	VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
	VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
	VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
	VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
	VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
	VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM,
	VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM,
};
#define _SKR_DESC_QCOM_FIRST    7 // index of the first type that needs VK_QCOM_image_processing
#define _SKR_DESC_POOL_SETS     512
#define _SKR_DESC_POOL_PER_TYPE 2048

static VkDescriptorPool _skr_desc_pool_create(void) {
	VkDescriptorPoolSize sizes[_SKR_DESC_TYPE_COUNT];
	uint32_t             size_ct = 0;
	for (int32_t i = 0; i < _SKR_DESC_TYPE_COUNT; i++) {
		if (i >= _SKR_DESC_QCOM_FIRST && !_skr_vk.has_qcom_image_proc) continue;
		sizes[size_ct++] = (VkDescriptorPoolSize){ .type = _skr_desc_types[i], .descriptorCount = _SKR_DESC_POOL_PER_TYPE };
	}
	VkDescriptorPool pool = VK_NULL_HANDLE;
	VkResult vr = vkCreateDescriptorPool(_skr_vk.device, &(VkDescriptorPoolCreateInfo){
		.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
		.maxSets       = _SKR_DESC_POOL_SETS,
		.poolSizeCount = size_ct,
		.pPoolSizes    = sizes,
	}, NULL, &pool);
	if (vr != VK_SUCCESS) skr_log(skr_log_critical, "vkCreateDescriptorPool failed: %d", vr);
	return pool;
}

static _skr_desc_cache_entry_t* _skr_desc_cache_entry(_skr_desc_cache_t* ref_cache, int32_t bind_start) {
	uint32_t chunk_idx = (uint32_t)bind_start >> _SKR_DESC_CACHE_SHIFT;
	if (bind_start < 0 || chunk_idx >= _SKR_DESC_CACHE_MAX_CHUNKS) return NULL;
	if (ref_cache->chunks[chunk_idx] == NULL)
		ref_cache->chunks[chunk_idx] = _skr_calloc(_SKR_DESC_CACHE_CHUNK, sizeof(_skr_desc_cache_entry_t));
	return &ref_cache->chunks[chunk_idx][(uint32_t)bind_start & (_SKR_DESC_CACHE_CHUNK - 1)];
}

static bool _skr_desc_cache_alloc(_skr_desc_cache_t* ref_cache, VkDescriptorSetLayout layout, VkDescriptorSet* out_set, uint8_t* out_pool) {
	VkDescriptorSetAllocateInfo info = {
		.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorSetCount = 1,
		.pSetLayouts        = &layout,
	};
	// Freed sets go back to the pool they came from, so any pool may have room.
	// One that fails with sets left has run out of a descriptor type, not sets.
	for (uint32_t i = 0; i < ref_cache->pool_count; i++) {
		if (ref_cache->pool_used[i] >= _SKR_DESC_POOL_SETS || ref_cache->pool_no_room[i]) continue;
		info.descriptorPool = ref_cache->pools[i];
		if (vkAllocateDescriptorSets(_skr_vk.device, &info, out_set) != VK_SUCCESS) {
			ref_cache->pool_no_room[i] = true;
			continue;
		}
		ref_cache->pool_used[i]++;
		*out_pool = (uint8_t)i;
		return true;
	}
	if (ref_cache->pool_count >= 255) {
		skr_log(skr_log_critical, "Descriptor set cache is out of pools");
		return false;
	}
	VkDescriptorPool pool = _skr_desc_pool_create();
	if (pool == VK_NULL_HANDLE) return false;
	if (ref_cache->pool_count == ref_cache->pool_capacity) {
		ref_cache->pool_capacity = ref_cache->pool_capacity == 0 ? 4 : ref_cache->pool_capacity * 2;
		ref_cache->pools         = _skr_realloc(ref_cache->pools,        ref_cache->pool_capacity * sizeof(VkDescriptorPool));
		ref_cache->pool_used     = _skr_realloc(ref_cache->pool_used,    ref_cache->pool_capacity * sizeof(uint16_t));
		ref_cache->pool_no_room  = _skr_realloc(ref_cache->pool_no_room, ref_cache->pool_capacity * sizeof(bool));
	}
	uint32_t idx = ref_cache->pool_count++;
	ref_cache->pools       [idx] = pool;
	ref_cache->pool_used   [idx] = 0;
	ref_cache->pool_no_room[idx] = false;
	info.descriptorPool = pool;
	if (vkAllocateDescriptorSets(_skr_vk.device, &info, out_set) != VK_SUCCESS) {
		skr_log(skr_log_critical, "vkAllocateDescriptorSets failed on a fresh cache pool");
		return false;
	}
	ref_cache->pool_used[idx] = 1;
	*out_pool = (uint8_t)idx;
	return true;
}

// Identity of everything a draw's material binds resolve to, globals included.
// 0 means a bind is missing, so the caller takes the path that reports it.
static uint64_t _skr_material_key(const skr_material_bind_t* binds, uint32_t bind_ct) {
	_skr_globals_snap_t globals = _skr_globals_snap();
	uint64_t            key     = 0xcbf29ce484222325ull;
	for (uint32_t i = 0; i < bind_ct; i++) {
		const skr_material_bind_t* bind = &binds[i];
		if ((bind->bind.stage_bits & (skr_stage_vertex | skr_stage_pixel)) == 0) continue;
		if (sksc_bind_is_shared(bind->bind.slot, bind->bind.register_type))   continue;
		if (bind->bind.slot == SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL)         continue;

		uint64_t id;
		switch (bind->bind.register_type) {
		case skr_register_constant:
		case skr_register_read_buffer:
		case skr_register_readwrite: {
			const skr_buffer_t* buffer = _skr_bind_buffer(globals, bind);
			if (!buffer) return 0;
			id = buffer->uid;
			if (buffer == bind->buffer) id ^= (((uint64_t)bind->buffer_offset << 32) | bind->buffer_range) * 0x9E3779B97F4A7C15ull;
		} break;
		case skr_register_texture:
		case skr_register_readwrite_tex: {
			const skr_tex_t* tex = _skr_bind_tex(globals, bind);
			if (!tex) return 0;
			id = tex->bind_uid;
		} break;
		default:
			if (!bind->texture) return 0;
			id = bind->texture->bind_uid;
			break;
		}
		key = (key ^ id) * 0x100000001b3ull;
	}
	return key != 0 ? key : 1;
}

// Rebuilds the entry from the full write path. False leaves it empty, which
// is the case for writes the template doesn't cover in full.
static bool _skr_material_cache_fill(_skr_desc_cache_t* ref_cache, _skr_desc_cache_entry_t* ref_entry, const _skr_material_layout_t* layouts, const _skr_desc_writes_t* writes) {
	ref_entry->key = 0;
	if (layouts->gfx_template == VK_NULL_HANDLE || writes->write_ct != layouts->gfx_count) return false;

	if (ref_entry->info_cap < layouts->gfx_count) {
		_skr_free(ref_entry->infos);
		ref_entry->infos    = _skr_malloc(layouts->gfx_count * sizeof(_skr_desc_info_t));
		ref_entry->info_cap = (uint8_t)layouts->gfx_count;
	}
	uint64_t filled = 0;
	ref_entry->param_idx = -1;
	for (uint32_t w = 0; w < writes->write_ct; w++) {
		const VkWriteDescriptorSet* write = &writes->writes[w];
		uint32_t idx = 0;
		while (idx < layouts->gfx_count && layouts->gfx_bindings[idx] != write->dstBinding) idx++;
		if (idx == layouts->gfx_count) return false;
		if (write->pBufferInfo) ref_entry->infos[idx].buffer = write->pBufferInfo[0];
		else                    ref_entry->infos[idx].image  = write->pImageInfo [0];
		if (write->dstBinding == SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL) ref_entry->param_idx = (int8_t)idx;
		filled |= 1ull << idx;
	}
	if (filled != (1ull << layouts->gfx_count) - 1) return false;

	ref_entry->write_usage  = writes->write_usage;
	ref_entry->note_reads   = writes->draw_reads;
	ref_entry->layout       = layouts->layout;
	ref_entry->gfx_template = layouts->gfx_template;
	ref_entry->dyn_count    = (uint8_t)writes->dyn.count;

	if (!_skr_vk.has_push_descriptors) {
		// The replaced set may still be bound in an in-flight buffer, see _skr_bind_descriptors
		if (ref_entry->set != VK_NULL_HANDLE)
			_skr_destroy_private_desc_set(ref_entry->set, ref_entry->pool);
		ref_entry->set  = VK_NULL_HANDLE;
		ref_entry->hash = 0;
		if (!_skr_desc_cache_alloc(ref_cache, layouts->descriptor_layout.handle, &ref_entry->set, &ref_entry->pool))
			return false;
		vkUpdateDescriptorSetWithTemplate(_skr_vk.device, ref_entry->set, layouts->gfx_template, ref_entry->infos);
	}
	return true;
}

// A draw's material bind. The resolved descriptors are cached per thread and
// bind slice, so a repeat bind only patches the param offset.
bool _skr_bind_material(VkCommandBuffer cmd, int32_t material_idx, int32_t bind_start, uint32_t bind_count, skr_bump_result_t params, uint32_t params_size, int32_t* out_fail_idx) {
	*out_fail_idx = -1;
	const _skr_material_layout_t* layouts = _skr_pipeline_get_material_layout(material_idx);
	if (layouts == NULL) return false;

	_skr_desc_cache_t*         cache = &_skr_cmd_get_thread()->desc_cache;
	_skr_desc_cache_entry_t*   entry = _skr_desc_cache_entry(cache, bind_start);
	const skr_material_bind_t* binds = _skr_bind_pool_get(bind_start);
	if (entry == NULL) {
		skr_log(skr_log_critical, "Descriptor bind without a bind slice");
		return false;
	}

	// The param buffer is baked into a cached set, so a ring reallocation rebuilds it
	uint64_t key = _skr_material_key(binds, bind_count);
	bool     hit = key != 0 && entry->key == key && entry->layout_uid == layouts->descriptor_layout.uid && entry->params_uid == params.uid;
	if (!hit) {
		_skr_desc_writes_t desc;
		_skr_desc_writes_begin(&desc, material_idx);
		if (params_size > 0 && params.buffer)
			_skr_write_buffer(&desc, SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL, false, params.buffer, params.uid, params.offset, params_size);
		const int32_t ignore_slots[] = { SKSC_SLOT_CONSTANT + SKR_BIND_MATERIAL };
		*out_fail_idx = _skr_material_add_writes(binds, bind_count, (skr_stage_)(skr_stage_vertex | skr_stage_pixel), true, ignore_slots, 1, &desc);
		if (*out_fail_idx >= 0) return false;

		if (!_skr_material_cache_fill(cache, entry, layouts, &desc))
			return _skr_bind_descriptors(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, SKSC_SET_MATERIAL, bind_start, layouts->layout, layouts->descriptor_layout, &desc);
		entry->key        = key;
		entry->layout_uid = layouts->descriptor_layout.uid;
		entry->params_uid = params.uid;
	}

	if (entry->write_usage) _skr_cmd_note_writes(_skr_write_graphics, entry->write_usage);
	if (entry->note_reads)  _skr_cmd_note_draw_reads();
	if (_skr_vk.has_push_descriptors) {
		if (entry->param_idx >= 0)
			entry->infos[entry->param_idx].buffer = (VkDescriptorBufferInfo){ params.buffer, params.offset, params_size };
		vkCmdPushDescriptorSetWithTemplateKHR(cmd, entry->gfx_template, entry->layout, SKSC_SET_MATERIAL, entry->infos);
	} else {
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, entry->layout, SKSC_SET_MATERIAL, 1, &entry->set, entry->dyn_count, &params.offset);
	}
	return true;
}

bool _skr_bind_descriptors(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, uint32_t set, int32_t bind_start, VkPipelineLayout layout, _skr_desc_layout_t desc_layout, _skr_desc_writes_t* ref_writes) {
	if (ref_writes->write_ct == 0) return true;

	if (_skr_vk.has_push_descriptors) {
		vkCmdPushDescriptorSetKHR(cmd, bind_point, layout, set, ref_writes->write_ct, ref_writes->writes);
		return true;
	}

	// One entry per bind slice, so a caller that varies its writes within one
	// material (mipgen's per-mip views) misses every time and churns a set per call
	_skr_desc_cache_t*       cache = &_skr_cmd_get_thread()->desc_cache;
	_skr_desc_cache_entry_t* entry = _skr_desc_cache_entry(cache, bind_start);
	if (entry == NULL) {
		skr_log(skr_log_critical, "Descriptor bind without a bind slice");
		return false;
	}

	uint64_t hash = _skr_hash_writes(desc_layout.uid, ref_writes);
	if (entry->hash != hash) {
		// The replaced set may still be bound in an in-flight buffer, so it
		// frees with this slot's fence, which orders after every earlier submit
		if (entry->set != VK_NULL_HANDLE)
			_skr_destroy_private_desc_set(entry->set, entry->pool);
		entry->set  = VK_NULL_HANDLE;
		entry->hash = 0;
		entry->key  = 0;
		if (!_skr_desc_cache_alloc(cache, desc_layout.handle, &entry->set, &entry->pool))
			return false;
		for (uint32_t i = 0; i < ref_writes->write_ct; i++)
			ref_writes->writes[i].dstSet = entry->set;
		vkUpdateDescriptorSets(_skr_vk.device, ref_writes->write_ct, ref_writes->writes, 0, NULL);
		entry->hash = hash;
	}
	vkCmdBindDescriptorSets(cmd, bind_point, layout, set, 1, &entry->set, ref_writes->dyn.count, ref_writes->dyn.offsets);
	return true;
}

void _skr_desc_cache_destroy(_skr_desc_cache_t* ref_cache) {
	for (uint32_t i = 0; i < _SKR_DESC_CACHE_MAX_CHUNKS; i++) {
		if (ref_cache->chunks[i] == NULL) continue;
		for (uint32_t e = 0; e < _SKR_DESC_CACHE_CHUNK; e++)
			_skr_free(ref_cache->chunks[i][e].infos);
		_skr_free(ref_cache->chunks[i]);
	}
	for (uint32_t i = 0; i < ref_cache->pool_count; i++)
		vkDestroyDescriptorPool(_skr_vk.device, ref_cache->pools[i], NULL);
	_skr_free(ref_cache->pools);
	_skr_free(ref_cache->pool_used);
	_skr_free(ref_cache->pool_no_room);
	*ref_cache = (_skr_desc_cache_t){0};
}

// A set freed back to its pool reopens that pool for allocation
void _skr_desc_cache_free(_skr_desc_cache_t* ref_cache, VkDescriptorSet set, uint8_t pool) {
	vkFreeDescriptorSets(_skr_vk.device, ref_cache->pools[pool], 1, &set);
	ref_cache->pool_used   [pool]--;
	ref_cache->pool_no_room[pool] = false;
}

///////////////////////////////////////////////////////////////////////////////

_skr_cmd_ctx_t _skr_cmd_begin(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	(void)pool; // only read by the asserts below
	assert(pool);
	assert(pool->ref_count == 0 && "Ref count should be 0 at batch start");

	return _skr_cmd_acquire();
}

///////////////////////////////////////////////////////////////////////////////

// Other threads read ref_count at submit, so writes go through the atomic
static void _skr_ref_add(_skr_vk_thread_t* ref_pool, int32_t delta) {
	_skr_store_u32(&ref_pool->ref_count, ref_pool->ref_count + delta);
}

_skr_cmd_ctx_t _skr_cmd_acquire(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	assert(pool);

	if (pool->ref_count == 0)
		_skr_cmd_ring_begin(pool);

	_skr_ref_add(pool, 1);
	return (_skr_cmd_ctx_t){
		.cmd          = pool->cmd_ring[pool->cur].cmd,
		.const_ring   = &pool->const_ring,
		.storage_ring = &pool->storage_ring,
	};
}

///////////////////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////////////////
// Descriptor set 0
///////////////////////////////////////////////////////////////////////////////

static void _skr_shared_set_write(VkDescriptorSet set, VkBuffer system, uint32_t system_offset, uint32_t system_range, VkBuffer instance, uint32_t instance_offset, uint32_t instance_range) {
	VkDescriptorBufferInfo infos[2] = {
		{ system,   system_offset,   system_range   },
		{ instance, instance_offset, instance_range },
	};
	VkWriteDescriptorSet writes[2] = {
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = SKSC_SLOT_CONSTANT + SKR_BIND_SYSTEM,   .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &infos[0] },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = SKSC_SLOT_TEXTURE  + SKR_BIND_INSTANCE, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[1] },
	};
	vkUpdateDescriptorSets(_skr_vk.device, 2, writes, 0, NULL);
}

static VkDescriptorPool _skr_shared_pool_create(uint32_t sets) {
	VkDescriptorPoolSize sizes[2] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sets },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets },
	};
	VkDescriptorPool pool = VK_NULL_HANDLE;
	vkCreateDescriptorPool(_skr_vk.device, &(VkDescriptorPoolCreateInfo){
		.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets       = sets,
		.poolSizeCount = 2,
		.pPoolSizes    = sizes,
	}, NULL, &pool);
	return pool;
}

// The slot's set-0 pools, at thread or renderer shutdown once nothing reads them
static void _skr_shared_pools_free(_skr_cmd_ring_slot_t* ref_slot) {
	for (uint32_t p = 0; p < ref_slot->shared_pool_count; p++)
		vkDestroyDescriptorPool(_skr_vk.device, ref_slot->shared_pools[p], NULL);
	_skr_free(ref_slot->shared_pools);
	ref_slot->shared_pools      = NULL;
	ref_slot->shared_pool_count = 0;
	ref_slot->shared_pool_cur   = 0;
}

#define _SKR_SHARED_DUMMY_SIZE 16384 // maxUniformBufferRange's guaranteed minimum, so any b1 a shader declares reads zeros

void _skr_shared_set_init(void) {
	VkDescriptorSetLayoutBinding bindings[2] = {
		{ SKSC_SLOT_CONSTANT + SKR_BIND_SYSTEM,   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, NULL },
		{ SKSC_SLOT_TEXTURE  + SKR_BIND_INSTANCE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, NULL },
	};
	vkCreateDescriptorSetLayout(_skr_vk.device, &(VkDescriptorSetLayoutCreateInfo){
		.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 2,
		.pBindings    = bindings,
	}, NULL, &_skr_vk.shared_set_layout);
	vkCreateDescriptorSetLayout(_skr_vk.device, &(VkDescriptorSetLayoutCreateInfo){
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
	}, NULL, &_skr_vk.empty_set_layout);
	vkCreatePipelineLayout(_skr_vk.device, &(VkPipelineLayoutCreateInfo){
		.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts    = &_skr_vk.shared_set_layout,
	}, NULL, &_skr_vk.shared_pipeline_layout);
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, (uint64_t)_skr_vk.shared_set_layout, "shared_set_layout");

	skr_buffer_create(NULL, 1, _SKR_SHARED_DUMMY_SIZE, (skr_buffer_type_)(skr_buffer_type_constant | skr_buffer_type_storage), skr_use_static, &_skr_vk.shared_dummy);
	skr_buffer_set_name(&_skr_vk.shared_dummy, "shared_dummy");

	_skr_vk.shared_dummy_pool = _skr_shared_pool_create(1);
	vkAllocateDescriptorSets(_skr_vk.device, &(VkDescriptorSetAllocateInfo){
		.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool     = _skr_vk.shared_dummy_pool,
		.descriptorSetCount = 1,
		.pSetLayouts        = &_skr_vk.shared_set_layout,
	}, &_skr_vk.shared_dummy_set);
	_skr_shared_set_write(_skr_vk.shared_dummy_set,
		_skr_vk.shared_dummy.buffer, 0, _SKR_SHARED_DUMMY_SIZE,
		_skr_vk.shared_dummy.buffer, 0, _SKR_SHARED_DUMMY_SIZE);
}

// After pipeline shutdown: pipeline layouts must not outlive the set layouts they use
void _skr_shared_set_shutdown(void) {
	vkDestroyDescriptorPool     (_skr_vk.device, _skr_vk.shared_dummy_pool,      NULL);
	vkDestroyPipelineLayout     (_skr_vk.device, _skr_vk.shared_pipeline_layout, NULL);
	vkDestroyDescriptorSetLayout(_skr_vk.device, _skr_vk.shared_set_layout,      NULL);
	vkDestroyDescriptorSetLayout(_skr_vk.device, _skr_vk.empty_set_layout,       NULL);
}

// A set 0 for one list, from the recording slot's pools. Missing data points at
// the dummy buffer, so a shader that declares it never reads an unwritten descriptor.
VkDescriptorSet _skr_cmd_shared_set(skr_bump_result_t system, uint32_t system_size, skr_bump_result_t instance, uint32_t instance_range) {
	_skr_vk_thread_t*     thread = _skr_cmd_get_thread();
	_skr_cmd_ring_slot_t* slot   = &thread->cmd_ring[thread->cur];

	VkDescriptorSet set = VK_NULL_HANDLE;
	while (set == VK_NULL_HANDLE) {
		if (slot->shared_pool_cur == slot->shared_pool_count) {
			VkDescriptorPool  pool  = _skr_shared_pool_create(_SKR_SHARED_POOL_SETS);
			VkDescriptorPool* pools = pool != VK_NULL_HANDLE ? _skr_realloc(slot->shared_pools, (slot->shared_pool_count + 1) * sizeof(VkDescriptorPool)) : NULL;
			if (pools == NULL) {
				if (pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(_skr_vk.device, pool, NULL);
				skr_log(skr_log_critical, "Out of memory for a descriptor pool, drawing with empty system and instance data");
				return _skr_vk.shared_dummy_set;
			}
			slot->shared_pools = pools;
			slot->shared_pools[slot->shared_pool_count++] = pool;
		}
		VkResult vr = vkAllocateDescriptorSets(_skr_vk.device, &(VkDescriptorSetAllocateInfo){
			.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool     = slot->shared_pools[slot->shared_pool_cur],
			.descriptorSetCount = 1,
			.pSetLayouts        = &_skr_vk.shared_set_layout,
		}, &set);
		if (vr != VK_SUCCESS) { set = VK_NULL_HANDLE; slot->shared_pool_cur++; }
	}

	bool has_system   = system  .buffer && system_size    > 0;
	bool has_instance = instance.buffer && instance_range > 0;
	_skr_shared_set_write(set,
		has_system   ? system  .buffer : _skr_vk.shared_dummy.buffer, has_system   ? system  .offset : 0, has_system   ? system_size    : _SKR_SHARED_DUMMY_SIZE,
		has_instance ? instance.buffer : _skr_vk.shared_dummy.buffer, has_instance ? instance.offset : 0, has_instance ? instance_range : _SKR_SHARED_DUMMY_SIZE);
	return set;
}

// Set 0 stays bound across material layouts only while no pipeline layout has push constant ranges
void _skr_cmd_bind_shared_set(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkDescriptorSet set) {
	vkCmdBindDescriptorSets(cmd, bind_point, _skr_vk.shared_pipeline_layout, SKSC_SET_SHARED, 1, &set, 0, NULL);
}

static VkPipelineStageFlags _skr_stage2_to_1_raw(VkPipelineStageFlags2 s) {
	VkPipelineStageFlags out = (VkPipelineStageFlags)(s & 0xFFFFFFFFull);
	if (s & (VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT))
		out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
	if (s & (VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT))
		out |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
	return out;
}

static VkAccessFlags _skr_access2_to_1(VkAccessFlags2 a) {
	VkAccessFlags out = (VkAccessFlags)(a & 0xFFFFFFFFull);
	if (a & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
		out |= VK_ACCESS_SHADER_READ_BIT;
	if (a & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
		out |= VK_ACCESS_SHADER_WRITE_BIT;
	return out;
}

void _skr_cmd_barrier(VkCommandBuffer cmd, const VkDependencyInfo* info) {
	if (_skr_vk.has_sync2) {
		_skr_vk.cmd_pipeline_barrier2(cmd, info);
		return;
	}

	VkMemoryBarrier       mem[4];
	VkBufferMemoryBarrier buf[4];
	VkImageMemoryBarrier  img[4];
	uint32_t              mem_ct    = 0;
	uint32_t              buf_ct    = 0;
	uint32_t              img_ct    = 0;
	VkPipelineStageFlags  src_stage = 0;
	VkPipelineStageFlags  dst_stage = 0;

	assert(info->memoryBarrierCount       <= 4);
	assert(info->bufferMemoryBarrierCount <= 4);
	assert(info->imageMemoryBarrierCount  <= 4);

	for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
		const VkMemoryBarrier2* b = &info->pMemoryBarriers[i];
		src_stage |= _skr_stage2_to_1_raw(b->srcStageMask);
		dst_stage |= _skr_stage2_to_1_raw(b->dstStageMask);
		VkAccessFlags sa = _skr_access2_to_1(b->srcAccessMask);
		VkAccessFlags da = _skr_access2_to_1(b->dstAccessMask);
		if (sa | da) {
			mem[mem_ct++] = (VkMemoryBarrier){
				.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
				.srcAccessMask = sa,
				.dstAccessMask = da,
			};
		}
	}
	for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; i++) {
		const VkBufferMemoryBarrier2* b = &info->pBufferMemoryBarriers[i];
		src_stage |= _skr_stage2_to_1_raw(b->srcStageMask);
		dst_stage |= _skr_stage2_to_1_raw(b->dstStageMask);
		buf[buf_ct++] = (VkBufferMemoryBarrier){
			.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask       = _skr_access2_to_1(b->srcAccessMask),
			.dstAccessMask       = _skr_access2_to_1(b->dstAccessMask),
			.srcQueueFamilyIndex = b->srcQueueFamilyIndex,
			.dstQueueFamilyIndex = b->dstQueueFamilyIndex,
			.buffer              = b->buffer,
			.offset              = b->offset,
			.size                = b->size,
		};
	}
	for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
		const VkImageMemoryBarrier2* b = &info->pImageMemoryBarriers[i];
		src_stage |= _skr_stage2_to_1_raw(b->srcStageMask);
		dst_stage |= _skr_stage2_to_1_raw(b->dstStageMask);
		img[img_ct++] = (VkImageMemoryBarrier){
			.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask       = _skr_access2_to_1(b->srcAccessMask),
			.dstAccessMask       = _skr_access2_to_1(b->dstAccessMask),
			.oldLayout           = b->oldLayout,
			.newLayout           = b->newLayout,
			.srcQueueFamilyIndex = b->srcQueueFamilyIndex,
			.dstQueueFamilyIndex = b->dstQueueFamilyIndex,
			.image               = b->image,
			.subresourceRange    = b->subresourceRange,
		};
	}

	if (src_stage == 0) src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	if (dst_stage == 0) dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, info->dependencyFlags,
		mem_ct, mem_ct ? mem : NULL,
		buf_ct, buf_ct ? buf : NULL,
		img_ct, img_ct ? img : NULL);
}

static bool _skr_track_has_buf(const VkBuffer* list, uint8_t count, VkBuffer handle) {
	for (uint8_t i = 0; i < count; i++)
		if (list[i] == handle) return true;
	return false;
}

static bool _skr_track_has_img(const VkImage* list, uint8_t count, VkImage handle) {
	for (uint8_t i = 0; i < count; i++)
		if (list[i] == handle) return true;
	return false;
}

static void _skr_track_add_buf(VkBuffer* list, uint8_t* ref_count, bool* ref_all, VkBuffer handle) {
	if (*ref_all || handle == VK_NULL_HANDLE) return;
	if (_skr_track_has_buf(list, *ref_count, handle)) return;
	if (*ref_count >= _SKR_TRACK_BUFS) { *ref_all = true; return; }
	list[(*ref_count)++] = handle;
}

static void _skr_track_add_img(VkImage* list, uint8_t* ref_count, bool* ref_all, VkImage handle) {
	if (*ref_all || handle == VK_NULL_HANDLE) return;
	if (_skr_track_has_img(list, *ref_count, handle)) return;
	if (*ref_count >= _SKR_TRACK_IMGS) { *ref_all = true; return; }
	list[(*ref_count)++] = handle;
}

static VkPipelineStageFlags2 _skr_writers_src_stage(uint32_t writers) {
	VkPipelineStageFlags2 stage = 0;
	if (writers & _skr_write_compute)  stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	if (writers & _skr_write_graphics) stage |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	return stage;
}

void _skr_cmd_note_writes(uint32_t writes, uint8_t usage) {
	_skr_vk_thread_t* thread = _skr_cmd_get_thread();
	uint8_t draw_usage = usage & (uint8_t)~(_skr_write_usage_host | _skr_write_usage_indirect);
	if (draw_usage) {
		thread->pending_draw       |= writes;
		thread->pending_draw_usage |= draw_usage;
	}
	thread->pending_compute       |= writes;
	thread->pending_compute_usage |= usage;
	if (usage & _skr_write_usage_indirect) thread->pending_indirect |= writes;
	if (usage & _skr_write_usage_host)     thread->pending_host     |= writes;
	if (writes & _skr_write_graphics)      thread->dirty_all         = true;
}

void _skr_cmd_note_draw_reads(void) {
	_skr_cmd_get_thread()->draw_reads = true;
}

static uint8_t _skr_draw_dst_scope(uint8_t usage, bool allow_vertex_input, bool allow_vertex_shader, bool allow_color_attachment, VkPipelineStageFlags2* out_stage, VkAccessFlags2* out_access) {
	VkPipelineStageFlags2 stage   = 0;
	VkAccessFlags2        access  = 0;
	uint8_t               flushed = 0;

	if (usage & _skr_write_usage_fs) {
		stage   |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		access  |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		flushed |= _skr_write_usage_fs;
	}
	if (allow_vertex_shader && (usage & _skr_write_usage_vs)) {
		stage   |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
		access  |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		flushed |= _skr_write_usage_vs;
	}
	if ((usage & _skr_write_usage_uniform) && (flushed & (_skr_write_usage_fs | _skr_write_usage_vs))) {
		access  |= VK_ACCESS_2_UNIFORM_READ_BIT;
		if (allow_vertex_shader) flushed |= _skr_write_usage_uniform;
	}
	if (allow_vertex_input && (usage & _skr_write_usage_vertex)) {
		stage   |= VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
		access  |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
		flushed |= _skr_write_usage_vertex;
	}
	if (allow_vertex_input && (usage & _skr_write_usage_index)) {
		stage   |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
		access  |= VK_ACCESS_2_INDEX_READ_BIT;
		flushed |= _skr_write_usage_index;
	}
	if (allow_color_attachment && (usage & _skr_write_usage_attachment)) {
		stage   |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		access  |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
		flushed |= _skr_write_usage_attachment;
	}

	*out_stage  = stage;
	*out_access = access;
	return flushed;
}

void _skr_cmd_flush_for_draw(VkCommandBuffer cmd, bool allow_indirect, bool allow_vertex_input, bool allow_vertex_shader, bool allow_color_attachment) {
	_skr_vk_thread_t* thread         = _skr_cmd_get_thread();
	bool              flush_indirect = allow_indirect && thread->pending_indirect != 0;
	if (thread->pending_draw == 0 && !flush_indirect) return;

	VkPipelineStageFlags2 dst_stage  = 0;
	VkAccessFlags2        dst_access = 0;
	uint8_t               flushed    = 0;
	uint32_t              writers    = 0;
	if (thread->pending_draw != 0) {
		flushed = _skr_draw_dst_scope(thread->pending_draw_usage, allow_vertex_input, allow_vertex_shader, allow_color_attachment, &dst_stage, &dst_access);
		if (dst_stage != 0) writers |= thread->pending_draw;
	}
	if (flush_indirect) {
		writers    |= thread->pending_indirect;
		dst_stage  |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
		dst_access |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
	}
	if (dst_stage == 0) return;

	VkMemoryBarrier2 barrier = {
		.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask  = _skr_writers_src_stage(writers),
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask  = dst_stage,
		.dstAccessMask = dst_access,
	};
	_skr_cmd_barrier(cmd, &(VkDependencyInfo){
		.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers    = &barrier,
	});

	if (flushed) {
		thread->pending_draw_usage &= (uint8_t)~flushed;
		if (thread->pending_draw_usage == 0) thread->pending_draw = 0;
	}
	if (flush_indirect) thread->pending_indirect = 0;
}

void _skr_cmd_flush_for_compute(VkCommandBuffer cmd, const _skr_desc_writes_t* writes, VkBuffer opt_indirect) {
	_skr_vk_thread_t* thread = _skr_cmd_get_thread();

	bool need_indirect = opt_indirect != VK_NULL_HANDLE && thread->pending_indirect != 0;
	bool need_mem      = need_indirect;
	if (!need_mem && thread->pending_compute != 0) {
		if (thread->dirty_all || (thread->pending_compute & _skr_write_graphics)) {
			need_mem = true;
		} else {
			uint16_t buf_mask = (uint16_t)(writes->read_buf_mask | writes->write_buf_mask);
			for (uint32_t i = 0; i < writes->buffer_ct && !need_mem; i++)
				if ((buf_mask & (1u << i)) && _skr_track_has_buf(thread->dirty_bufs, thread->dirty_buf_ct, writes->buffer_infos[i].buffer))
					need_mem = true;
			uint16_t img_mask = (uint16_t)(writes->read_img_mask | writes->write_img_mask);
			for (uint32_t i = 0; i < writes->image_ct && !need_mem; i++)
				if ((img_mask & (1u << i)) && _skr_track_has_img(thread->dirty_imgs, thread->dirty_img_ct, writes->images[i]))
					need_mem = true;
		}
	}

	bool need_war = false;
	if (!need_mem && (writes->write_buf_mask || writes->write_img_mask)) {
		if (thread->read_all) {
			need_war = true;
		} else {
			for (uint32_t i = 0; i < writes->buffer_ct && !need_war; i++)
				if ((writes->write_buf_mask & (1u << i)) && _skr_track_has_buf(thread->read_bufs, thread->read_buf_ct, writes->buffer_infos[i].buffer))
					need_war = true;
			for (uint32_t i = 0; i < writes->image_ct && !need_war; i++)
				if ((writes->write_img_mask & (1u << i)) && _skr_track_has_img(thread->read_imgs, thread->read_img_ct, writes->images[i]))
					need_war = true;
		}
	}

	bool need_draw_war = thread->draw_reads && writes->write_usage != 0;
	if (!need_mem && !need_war && !need_draw_war) return;

	VkMemoryBarrier2 barriers[2];
	uint32_t         count = 0;

	if (need_mem) {
		uint32_t              writers    = thread->pending_compute | (need_indirect ? thread->pending_indirect : 0);
		VkPipelineStageFlags2 dst_stage  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (need_indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0);
		VkAccessFlags2        dst_access = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
			| (need_indirect ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0)
			| ((thread->pending_compute_usage & _skr_write_usage_uniform) ? VK_ACCESS_2_UNIFORM_READ_BIT : 0);
		barriers[count++] = (VkMemoryBarrier2){
			.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask  = _skr_writers_src_stage(writers),
			.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			.dstStageMask  = dst_stage,
			.dstAccessMask = dst_access,
		};
		thread->pending_compute       = 0;
		thread->pending_compute_usage = 0;
		if (need_indirect) thread->pending_indirect = 0;
		thread->dirty_buf_ct = 0;
		thread->dirty_img_ct = 0;
		thread->dirty_all    = false;
		thread->read_buf_ct  = 0;
		thread->read_img_ct  = 0;
		thread->read_all     = false;
	} else if (need_war) {
		barriers[count++] = (VkMemoryBarrier2){
			.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		};
		thread->read_buf_ct = 0;
		thread->read_img_ct = 0;
		thread->read_all    = false;
	}

	if (need_draw_war) {
		barriers[count++] = (VkMemoryBarrier2){
			.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		};
		thread->draw_reads = false;
	}

	_skr_cmd_barrier(cmd, &(VkDependencyInfo){
		.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = count,
		.pMemoryBarriers    = barriers,
	});
}

void _skr_cmd_note_compute_dispatch(const _skr_desc_writes_t* writes, VkBuffer opt_indirect) {
	_skr_vk_thread_t* thread = _skr_cmd_get_thread();
	if (opt_indirect != VK_NULL_HANDLE)
		_skr_track_add_buf(thread->read_bufs, &thread->read_buf_ct, &thread->read_all, opt_indirect);
	for (uint32_t i = 0; i < writes->buffer_ct; i++) {
		if (writes->read_buf_mask  & (1u << i)) _skr_track_add_buf(thread->read_bufs,  &thread->read_buf_ct,  &thread->read_all,  writes->buffer_infos[i].buffer);
		if (writes->write_buf_mask & (1u << i)) _skr_track_add_buf(thread->dirty_bufs, &thread->dirty_buf_ct, &thread->dirty_all, writes->buffer_infos[i].buffer);
	}
	for (uint32_t i = 0; i < writes->image_ct; i++) {
		if (writes->read_img_mask  & (1u << i)) _skr_track_add_img(thread->read_imgs,  &thread->read_img_ct,  &thread->read_all,  writes->images[i]);
		if (writes->write_img_mask & (1u << i)) _skr_track_add_img(thread->dirty_imgs, &thread->dirty_img_ct, &thread->dirty_all, writes->images[i]);
	}
	if (writes->write_usage)
		_skr_cmd_note_writes(_skr_write_compute, writes->write_usage);
}

// Ends and submits the recording slot. Callers own ref_count and keep it
// above zero until this returns, see _skr_cmd_release.
static skr_future_t _skr_cmd_submit(_skr_vk_thread_t* ref_pool, const VkSemaphore* opt_waits, uint32_t wait_count, const VkSemaphore* opt_signals, uint32_t signal_count) {
	_skr_cmd_ring_slot_t* slot = &ref_pool->cmd_ring[ref_pool->cur];

	// Flush only the consumer stages that haven't already seen this CB's writes,
	// and keep draw_reads separate so fragment shaders don't stall frame N+1 draws
	VkMemoryBarrier2 barriers[3];
	uint32_t         barrier_ct = 0;

	uint32_t writers_gpu = ref_pool->pending_draw | ref_pool->pending_compute | ref_pool->pending_indirect;
	if (writers_gpu != 0) {
		VkPipelineStageFlags2 dst_stage  = 0;
		VkAccessFlags2        dst_access = 0;
		if (ref_pool->pending_draw) {
			_skr_draw_dst_scope(ref_pool->pending_draw_usage, true, true, true, &dst_stage, &dst_access);
		}
		if (ref_pool->pending_compute) {
			dst_stage  |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			dst_access |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
			            | ((ref_pool->pending_compute_usage & _skr_write_usage_uniform) ? VK_ACCESS_2_UNIFORM_READ_BIT : 0);
		}
		if (ref_pool->pending_indirect) {
			dst_stage  |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
			dst_access |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
		}
		if (dst_stage != 0) {
			barriers[barrier_ct++] = (VkMemoryBarrier2){
				.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask  = _skr_writers_src_stage(writers_gpu),
				.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				.dstStageMask  = dst_stage,
				.dstAccessMask = dst_access,
			};
		}
	}
	if (ref_pool->pending_host != 0) {
		barriers[barrier_ct++] = (VkMemoryBarrier2){
			.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask  = _skr_writers_src_stage(ref_pool->pending_host),
			.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			.dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
			.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
		};
	}
	if (ref_pool->draw_reads) {
		barriers[barrier_ct++] = (VkMemoryBarrier2){
			.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		};
	}

	ref_pool->pending_draw          = 0;
	ref_pool->pending_compute       = 0;
	ref_pool->pending_indirect      = 0;
	ref_pool->pending_host          = 0;
	ref_pool->pending_draw_usage    = 0;
	ref_pool->pending_compute_usage = 0;
	ref_pool->draw_reads               = false;
	ref_pool->dirty_buf_ct             = 0;
	ref_pool->dirty_img_ct             = 0;
	ref_pool->read_buf_ct              = 0;
	ref_pool->read_img_ct              = 0;
	ref_pool->dirty_all                = false;
	ref_pool->read_all                 = false;

	if (barrier_ct > 0) {
		if (_skr_vk.has_sync2) {
			_skr_cmd_barrier(slot->cmd, &(VkDependencyInfo){
				.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = barrier_ct,
				.pMemoryBarriers    = barriers,
			});
		} else {
			for (uint32_t i = 0; i < barrier_ct; i++) {
				_skr_cmd_barrier(slot->cmd, &(VkDependencyInfo){
					.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
					.memoryBarrierCount = 1,
					.pMemoryBarriers    = &barriers[i],
				});
			}
		}
	}
	vkEndCommandBuffer(slot->cmd);

	assert(wait_count   <= SKR_MAX_SURFACES     && "Wait count exceeds maximum surfaces");
	assert(signal_count <= SKR_MAX_SURFACES + 1 && "Signal count exceeds maximum surfaces and the frame's sync FD");
	VkPipelineStageFlags wait_stages[SKR_MAX_SURFACES];
	for (uint32_t i = 0; i < wait_count; i++)
		wait_stages[i] = _SKR_ACQUIRE_WAIT_STAGE;

	mtx_lock(_skr_vk.graphics_queue_mutex);
	vkQueueSubmit(_skr_vk.graphics_queue, 1, &(VkSubmitInfo){
		.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount   = 1,
		.pCommandBuffers      = &slot->cmd,
		.waitSemaphoreCount   = wait_count,
		.pWaitSemaphores      = opt_waits,
		.pWaitDstStageMask    = wait_count > 0 ? wait_stages : NULL,
		.signalSemaphoreCount = signal_count,
		.pSignalSemaphores    = opt_signals,
	}, slot->fence);
	// Still under the mutex: this fence covers every earlier submission, and
	// main's open frame is the only buffer that can outlive one
	skr_future_t future    = { .slot = slot, .generation = slot->generation };
	uint32_t     main_idx  = _skr_load_u32(&_skr_vk.main_pool_idx);
	bool         may_stamp = ref_pool->thread_idx == main_idx || _skr_load_u32(&_skr_vk.thread_pools[main_idx].ref_count) == 0;
	_skr_destroy_block_t* done = _skr_destroy_retire(&ref_pool->shared_open, future, may_stamp);
	mtx_unlock(_skr_vk.graphics_queue_mutex);
	_skr_destroy_execute_blocks(done);

	return future;
}

///////////////////////////////////////////////////////////////////////////////

void _skr_cmd_release(VkCommandBuffer buffer) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	assert(pool);

	assert(pool->ref_count > 0 && "Unbalanced acquire/release");
	assert(pool->cmd_ring[pool->cur].cmd == buffer && "Shouldn't release someone else's buffer!");

	// Submit before the count drops: a worker that sees main at zero stamps
	// against its own fence, which only covers what is already in the queue
	if (pool->ref_count == 1)
		_skr_cmd_submit(pool, NULL, 0, NULL, 0);
	_skr_ref_add(pool, -1);
}

///////////////////////////////////////////////////////////////////////////////

skr_future_t _skr_cmd_end_submit(const VkSemaphore* opt_waits, uint32_t wait_count, const VkSemaphore* opt_signals, uint32_t signal_count) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	assert(pool);

	assert(pool->ref_count == 1 && "Unbalanced acquire/release - ref count should be 1");

	skr_future_t future = _skr_cmd_submit(pool, opt_waits, wait_count, opt_signals, signal_count);
	_skr_ref_add(pool, -1);
	return future;
}

//TODO: all of this is just using the graphics_queue! It should be configurable

///////////////////////////////////////////////////////////////////////////////
// Future API - for GPU/CPU synchronization
///////////////////////////////////////////////////////////////////////////////

skr_future_t skr_future_get(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();

	// Invalid future if not on an initialized thread
	if (!pool || !pool->alive) {
		return (skr_future_t){ .slot = NULL, .generation = 0 };
	}

	// The recording slot if there is one, otherwise the last submitted
	_skr_cmd_ring_slot_t* target = &pool->cmd_ring[pool->cur];

	// Return invalid if no command has been submitted yet
	if (target->fence == VK_NULL_HANDLE) {
		return (skr_future_t){ .slot = NULL, .generation = 0 };
	}

	return (skr_future_t){
		.slot       = target,
		.generation = target->generation,
	};
}

// Claims a marker whose fence is unused or already signaled, so taking one never waits
static _skr_marker_t* _skr_marker_claim(uint32_t idx) {
	_skr_marker_t* chunk = _skr_load_acquire(&_skr_vk.marker_chunks[idx / skr_MARKER_CHUNK_SIZE]);
	_skr_marker_t* marker = &chunk[idx % skr_MARKER_CHUNK_SIZE];
	if (_skr_exchange_ptr(&marker->claimed, (void*)1) != NULL) return NULL;
	if (marker->slot.fence == VK_NULL_HANDLE || vkGetFenceStatus(_skr_vk.device, marker->slot.fence) == VK_SUCCESS) return marker;
	_skr_store_release(&marker->claimed, NULL);
	return NULL;
}

// Losing the race to publish a chunk is fine, the winner's chunk serves both
static void _skr_marker_grow(uint32_t chunk_idx) {
	_skr_marker_t* chunk    = _skr_calloc(skr_MARKER_CHUNK_SIZE, sizeof(_skr_marker_t));
	_skr_marker_t* expected = NULL;
	if (!_skr_cas_ptr(&_skr_vk.marker_chunks[chunk_idx], expected, chunk))
		_skr_free(chunk);
}

// An empty submit's fence still covers everything earlier in submission
// order, including work other threads or an OpenXR runtime put on the queue
skr_future_t skr_future_get_queue(void) {
	if (!_skr_future_enter()) return (skr_future_t){0};
	if (_skr_vk.queue_timeline != VK_NULL_HANDLE) {
		mtx_lock(_skr_vk.graphics_queue_mutex);
		uint64_t val = ++_skr_vk.queue_timeline_val;
		VkTimelineSemaphoreSubmitInfo timeline_info = {
			.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
			.signalSemaphoreValueCount = 1,
			.pSignalSemaphoreValues    = &val,
		};
		vkQueueSubmit(_skr_vk.graphics_queue, 1, &(VkSubmitInfo){
			.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.pNext                = &timeline_info,
			.signalSemaphoreCount = 1,
			.pSignalSemaphores    = &_skr_vk.queue_timeline,
		}, VK_NULL_HANDLE);
		mtx_unlock(_skr_vk.graphics_queue_mutex);
		_skr_future_leave();
		return (skr_future_t){ .slot = &_skr_vk.queue_timeline, .generation = val };
	}
	_skr_marker_t* marker = NULL;
	while (marker == NULL) {
		uint32_t chunks = 0;
		while (chunks < skr_MARKER_CHUNK_MAX && _skr_load_acquire(&_skr_vk.marker_chunks[chunks]) != NULL) chunks++;

		uint32_t capacity = chunks * skr_MARKER_CHUNK_SIZE;
		uint32_t start    = _skr_add_u32(&_skr_vk.marker_next, 1);
		for (uint32_t i = 0; i < capacity && marker == NULL; i++)
			marker = _skr_marker_claim((start + i) % capacity);

		if (marker != NULL) break;
		if (chunks < skr_MARKER_CHUNK_MAX) _skr_marker_grow(chunks);
		else                               thrd_yield(); // Hundreds of unfinished markers, the GPU has to catch up
	}
	_skr_cmd_ring_slot_t* slot = &marker->slot;

	if (slot->fence != VK_NULL_HANDLE) {
		_skr_cmd_slot_retire(slot, false);
	} else {
		vkCreateFence(_skr_vk.device, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &slot->fence);
		_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_FENCE, (uint64_t)slot->fence, "Queue_Marker_Fence");
		slot->generation = _skr_gen_floor;
	}

	mtx_lock(_skr_vk.graphics_queue_mutex);
	vkQueueSubmit(_skr_vk.graphics_queue, 0, NULL, slot->fence);
	skr_future_t future = { .slot = slot, .generation = slot->generation };
	mtx_unlock(_skr_vk.graphics_queue_mutex);

	_skr_store_release(&marker->claimed, NULL);
	_skr_future_leave();
	return future;
}

// A generation mismatch means the slot moved on, which its owner only does
// after waiting the fence.
skr_future_state_ skr_future_check(const skr_future_t* future) {
	if (!future || !future->slot) return skr_future_state_none;
	if (!_skr_future_enter()) return skr_future_state_failed;
	if (!_skr_future_current(future)) { _skr_future_leave(); return skr_future_state_failed; }
	if (future->slot == &_skr_vk.queue_timeline) {
		uint64_t done_val = 0;
		VkResult vr = _skr_vk.get_semaphore_counter_value(_skr_vk.device, _skr_vk.queue_timeline, &done_val);
		_skr_future_leave();
		if (vr != VK_SUCCESS) return skr_future_state_failed;
		return done_val >= future->generation ? skr_future_state_ready : skr_future_state_pending;
	}
	_skr_cmd_ring_slot_t* slot = (_skr_cmd_ring_slot_t*)future->slot;

	mtx_lock(_skr_vk.graphics_queue_mutex);
	VkResult status = slot->generation != future->generation
		? VK_SUCCESS
		: vkGetFenceStatus(_skr_vk.device, slot->fence);
	mtx_unlock(_skr_vk.graphics_queue_mutex);
	_skr_future_leave();

	if (status == VK_SUCCESS)   return skr_future_state_ready;
	if (status == VK_NOT_READY) return skr_future_state_pending;
	return skr_future_state_failed; // Like a lost device, so it will never finish
}

skr_future_state_ skr_future_wait(const skr_future_t* future) {
	if (!future || !future->slot) return skr_future_state_none;
	if (!_skr_future_enter()) return skr_future_state_failed;
	if (!_skr_future_current(future)) { _skr_future_leave(); return skr_future_state_failed; }
	if (future->slot == &_skr_vk.queue_timeline) {
		VkResult vr = _skr_vk.wait_semaphores(_skr_vk.device, &(VkSemaphoreWaitInfo){
			.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
			.semaphoreCount = 1,
			.pSemaphores    = &_skr_vk.queue_timeline,
			.pValues        = &future->generation,
		}, UINT64_MAX);
		_skr_future_leave();
		return vr == VK_SUCCESS ? skr_future_state_ready : skr_future_state_failed;
	}
	_skr_cmd_ring_slot_t* slot = (_skr_cmd_ring_slot_t*)future->slot;

	// Only this thread can submit its open scope, so that wait would never return
	_skr_vk_thread_t* self = _skr_cmd_get_thread();
	if (self && self->ref_count > 0 && slot == &self->cmd_ring[self->cur] && slot->generation == future->generation) {
		skr_log(skr_log_critical, "skr_future_wait on this thread's open scope would deadlock, skr_cmd_flush it first");
		_skr_future_leave();
		return skr_future_state_failed;
	}

	// Registered under the mutex, so the owner either sees us before it
	// retires the generation, or we see the retired generation
	mtx_lock(_skr_vk.graphics_queue_mutex);
	bool done = slot->generation != future->generation;
	if (!done) _skr_add_u32(&slot->waiters, 1);
	mtx_unlock(_skr_vk.graphics_queue_mutex);

	VkResult result = VK_SUCCESS;
	if (!done) {
		result = vkWaitForFences(_skr_vk.device, 1, &slot->fence, VK_TRUE, UINT64_MAX);
		_skr_add_u32(&slot->waiters, -1);
	}
	_skr_future_leave();
	return result == VK_SUCCESS ? skr_future_state_ready : skr_future_state_failed;
}

///////////////////////////////////////////////////////////////////////////////
// Command Batching API - for grouping multiple GPU operations
///////////////////////////////////////////////////////////////////////////////

void skr_cmd_begin(void) {
	_skr_cmd_acquire();
}

skr_future_t skr_cmd_end(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	assert(pool && pool->ref_count > 0 && "Unbalanced skr_cmd_begin/end");

	_skr_cmd_ring_slot_t* slot   = &pool->cmd_ring[pool->cur];
	skr_future_t          future = { .slot = slot, .generation = slot->generation };

	_skr_cmd_release(slot->cmd);

	return future;
}

///////////////////////////////////////////////////////////////////////////////

bool skr_cmd_is_active(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	return pool && pool->ref_count > 0;
}

skr_future_t skr_cmd_flush(void) {
	_skr_vk_thread_t* pool = _skr_cmd_get_thread();
	assert(pool);

	// Nothing to flush if not recording
	if (pool->ref_count == 0) {
		return (skr_future_t){ .slot = NULL, .generation = 0 };
	}

	// Outstanding acquires keep their ref level and get the next slot
	bool         frame  = _skr_vk.in_frame && pool->thread_idx == _skr_load_u32(&_skr_vk.main_pool_idx);
	if (frame) _skr_frame_segment_split(pool->cmd_ring[pool->cur].cmd, false);
	skr_future_t result = _skr_cmd_submit(pool, NULL, 0, NULL, 0);
	_skr_cmd_ring_begin(pool);
	if (frame) _skr_frame_segment_split(pool->cmd_ring[pool->cur].cmd, true);
	return result;
}
