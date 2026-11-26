// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

#include "sk_renderer.h"
#include "_sk_renderer.h"

#include "skr_vulkan.h"
#include "skr_conversions.h"

#include <stdio.h>
#include <string.h>
#include <threads.h>

///////////////////////////////////////////////////////////////////////////////
// Sampler creation
///////////////////////////////////////////////////////////////////////////////

VkSampler _skr_sampler_create_vk(VkDevice device, skr_tex_sampler_t settings) {
	VkFilter             filter      = _skr_to_vk_filter (settings.sample);
	VkSamplerAddressMode address     = _skr_to_vk_address(settings.address);
	VkCompareOp          compare_op  = _skr_to_vk_compare(settings.sample_compare);
	bool                 anisotropic = settings.sample == skr_tex_sample_anisotropic;

	VkSamplerCreateInfo sampler_info = {
		.sType                   = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter               = filter,
		.minFilter               = filter,
		.mipmapMode              = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU            = address,
		.addressModeV            = address,
		.addressModeW            = address,
		.anisotropyEnable        = anisotropic ? VK_TRUE : VK_FALSE,
		.maxAnisotropy           = anisotropic ? (float)settings.anisotropy : 1.0f,
		.compareEnable           = settings.sample_compare != skr_compare_none ? VK_TRUE : VK_FALSE,
		.compareOp               = compare_op,
		.minLod                  = 0.0f,
		.maxLod                  = VK_LOD_CLAMP_NONE,
		.borderColor             = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};

	VkSampler vk_sampler = VK_NULL_HANDLE;
	VkResult  vr         = vkCreateSampler(device, &sampler_info, NULL, &vk_sampler);
	SKR_VK_CHECK_RET(vr, "vkCreateSampler", VK_NULL_HANDLE);

	// Generate debug name based on sampler settings
	const char* filter_str = 
		settings.sample         == skr_tex_sample_linear      ? "linear" :
		settings.sample         == skr_tex_sample_point       ? "point" :
		settings.sample         == skr_tex_sample_anisotropic ? "aniso" : "unk";
	const char* address_str = 
		settings.address        == skr_tex_address_wrap       ? "wrap" :
		settings.address        == skr_tex_address_clamp      ? "clamp" :
		settings.address        == skr_tex_address_mirror     ? "mirror" : "unk";
	const char* compare_str = 
		settings.sample_compare == skr_compare_none           ? "" :
		settings.sample_compare == skr_compare_less           ? "_less" :
		settings.sample_compare == skr_compare_less_or_eq     ? "_lesseq" : "_cmp";

	char name[128];
	snprintf(name, sizeof(name), "sampler_%s_%s_%s", filter_str, address_str, compare_str);
	_skr_set_debug_name(_skr_vk.device, VK_OBJECT_TYPE_SAMPLER, (uint64_t)vk_sampler, name);

	return vk_sampler;
}

///////////////////////////////////////////////////////////////////////////////
// Sampler cache implementation
///////////////////////////////////////////////////////////////////////////////

#define SKR_SAMPLER_CACHE_INITIAL_CAPACITY 16

static bool _skr_sampler_settings_equal(skr_tex_sampler_t a, skr_tex_sampler_t b) {
	return a.sample         == b.sample &&
	       a.address        == b.address &&
	       a.sample_compare == b.sample_compare &&
	       a.anisotropy     == b.anisotropy;
}

void _skr_sampler_cache_init(void) {
	_skr_sampler_cache_t* cache = &_skr_vk.sampler_cache;

	mtx_init(&cache->mutex, mtx_plain);

	cache->capacity = SKR_SAMPLER_CACHE_INITIAL_CAPACITY;
	cache->count    = 0;
	cache->entries  = _skr_calloc(cache->capacity, sizeof(_skr_sampler_entry_t));
}

void _skr_sampler_cache_shutdown(void) {
	_skr_sampler_cache_t* cache = &_skr_vk.sampler_cache;

	// Destroy all cached samplers
	for (uint32_t i = 0; i < cache->count; i++) {
		if (cache->entries[i].sampler != VK_NULL_HANDLE) {
			vkDestroySampler(_skr_vk.device, cache->entries[i].sampler, NULL);
		}
	}

	mtx_destroy(&cache->mutex);

	_skr_free(cache->entries);
	*cache = (_skr_sampler_cache_t){0};
}

VkSampler _skr_sampler_cache_acquire(skr_tex_sampler_t settings) {
	_skr_sampler_cache_t* cache = &_skr_vk.sampler_cache;
	VkSampler result = VK_NULL_HANDLE;

	mtx_lock(&cache->mutex);

	// Search for existing sampler with matching settings
	for (uint32_t i = 0; i < cache->count; i++) {
		if (_skr_sampler_settings_equal(cache->entries[i].settings, settings)) {
			cache->entries[i].ref_count++;
			result = cache->entries[i].sampler;
			goto done;
		}
	}

	// Not found, create new sampler (this can be slow, but happens rarely)
	result = _skr_sampler_create_vk(_skr_vk.device, settings);
	if (result == VK_NULL_HANDLE) {
		goto done;
	}

	// Grow cache if needed
	if (cache->count >= cache->capacity) {
		uint32_t new_capacity = cache->capacity * 2;
		_skr_sampler_entry_t* new_entries = _skr_realloc(cache->entries, new_capacity * sizeof(_skr_sampler_entry_t));
		if (!new_entries) {
			skr_log(skr_log_warning, "Failed to grow sampler cache, sampler will not be cached");
			// Return the sampler anyway - it just won't be cached for reuse
			goto done;
		}
		cache->entries  = new_entries;
		cache->capacity = new_capacity;
	}

	// Add new entry
	cache->entries[cache->count++] = (_skr_sampler_entry_t){
		.settings  = settings,
		.sampler   = result,
		.ref_count = 1,
	};

done:
	mtx_unlock(&cache->mutex);
	return result;
}

void _skr_sampler_cache_release(skr_tex_sampler_t settings) {
	_skr_sampler_cache_t* cache = &_skr_vk.sampler_cache;

	mtx_lock(&cache->mutex);

	// Find the entry and decrement ref count
	// We don't destroy samplers when ref hits zero because the GPU might still
	// be using them. Samplers are tiny (~64 bytes) and reused, so keeping them
	// until shutdown is fine. They'll be destroyed in _skr_sampler_cache_shutdown.
	for (uint32_t i = 0; i < cache->count; i++) {
		if (_skr_sampler_settings_equal(cache->entries[i].settings, settings)) {
			if (cache->entries[i].ref_count > 0) {
				cache->entries[i].ref_count--;
			}
			mtx_unlock(&cache->mutex);
			return;
		}
	}

	mtx_unlock(&cache->mutex);
}
