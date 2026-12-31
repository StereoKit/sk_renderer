// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

#include "skr_pipeline.h"

///////////////////////////////////////////////////////////////////////////////

static WGPUComputePipeline _skr_compute_pipeline_create(const skr_shader_t* shader, WGPUPipelineLayout layout, const uint32_t spec_values[SKR_MAX_SPEC_CONSTANTS]) {
	const sksc_shader_meta_t* meta = &shader->meta;

	WGPUConstantEntry constants[SKR_MAX_SPEC_CONSTANTS];
	_skr_const_key_t  keys     [SKR_MAX_SPEC_CONSTANTS];
	uint32_t constant_count = _skr_stage_constants(meta, spec_values, skr_stage_compute, false, 0, constants, keys, SKR_MAX_SPEC_CONSTANTS);

	WGPUComputePipelineDescriptor desc = {
		.label  = { meta->name, strnlen(meta->name, sizeof(meta->name)) },
		.layout = layout,
		.compute = {
			.module        = shader->compute_stage.shader,
			.entryPoint    = { NULL, WGPU_STRLEN }, // single entry per module
			.constantCount = constant_count,
			.constants     = constants,
		},
	};
	return wgpuDeviceCreateComputePipeline(_skr_wgpu.device, &desc);
}

///////////////////////////////////////////////////////////////////////////////

skr_err_ skr_compute_create(const skr_shader_t* shader, skr_compute_info_t info, skr_compute_t* out_compute) {
	if (out_compute == NULL) return skr_err_invalid_parameter;
	memset(out_compute, 0, sizeof(*out_compute));
	if (shader == NULL || shader->compute_stage.shader == NULL) {
		skr_log(skr_log_critical, "Invalid shader or no compute stage");
		return skr_err_invalid_parameter;
	}

	const sksc_shader_meta_t* meta = &shader->meta;
	out_compute->shader = shader;

	bool split = _skr_shader_split(shader);
	out_compute->bind_group_layout = _skr_bind_layout_create(meta, skr_stage_compute, split);
	WGPUBindGroupLayout groups[2] = { _skr_shared_layout(), out_compute->bind_group_layout };
	WGPUPipelineLayoutDescriptor layout_desc = {
		.bindGroupLayoutCount = split ? 2 : 1,
		.bindGroupLayouts     = split ? groups : &out_compute->bind_group_layout,
	};
	out_compute->layout = wgpuDeviceCreatePipelineLayout(_skr_wgpu.device, &layout_desc);

	skr_compute_set_pipeline(out_compute, info);
	if (out_compute->pipeline == NULL) {
		skr_compute_destroy(out_compute);
		return skr_err_device_error;
	}

	out_compute->bind_count = meta->resource_count + meta->buffer_count;
	out_compute->binds      = (skr_material_bind_t*)_skr_calloc(out_compute->bind_count > 0 ? out_compute->bind_count : 1, sizeof(skr_material_bind_t));
	_skr_binds_init(meta, true, out_compute->binds);

	if (meta->global_buffer_id >= 0) {
		sksc_shader_buffer_t* global_buffer = &meta->buffers[meta->global_buffer_id];
		out_compute->param_buffer_size = global_buffer->size;
		out_compute->param_buffer      = _skr_malloc(global_buffer->size);
		if (global_buffer->defaults) memcpy(out_compute->param_buffer, global_buffer->defaults, global_buffer->size);
		else                         memset(out_compute->param_buffer, 0, global_buffer->size);
	}
	return skr_err_success;
}

static void _skr_compute_evict_pipelines(skr_compute_t* ref_compute) {
	uint32_t                 count = 0;
	skr_compute_pipeline_t** link  = &ref_compute->pipelines;
	while (*link != NULL) {
		skr_compute_pipeline_t* curr = *link;
		count += 1;
		if (count <= _SKR_COMPUTE_PIPELINE_KEEP || curr == ref_compute->pipeline || _skr_wgpu.frame - curr->last_used <= _SKR_COMPUTE_PIPELINE_FRAMES) {
			link = &curr->next;
			continue;
		}
		*link = curr->next;
		wgpuComputePipelineRelease(curr->pipeline);
		_skr_free(curr);
	}
}

const skr_compute_pipeline_t* skr_compute_get_pipeline(skr_compute_t* ref_compute, skr_compute_info_t info) {
	if (ref_compute == NULL || ref_compute->shader == NULL) return NULL;
	const sksc_shader_meta_t* meta = &ref_compute->shader->meta;

	uint32_t spec_values[SKR_MAX_SPEC_CONSTANTS];
	_skr_resolve_spec_constants(meta, info.spec_constants, info.spec_constant_count, spec_values);

	// Callers can hold the front pipeline without asking for it again, so its
	// time only starts once it's replaced.
	if (ref_compute->pipelines != NULL) ref_compute->pipelines->last_used = _skr_wgpu.frame;

	for (skr_compute_pipeline_t** link = &ref_compute->pipelines; *link != NULL; link = &(*link)->next) {
		skr_compute_pipeline_t* curr = *link;
		if (memcmp(curr->spec_values, spec_values, sizeof(spec_values)) != 0) continue;

		*link                  = curr->next;
		curr->next             = ref_compute->pipelines;
		ref_compute->pipelines = curr;
		return curr;
	}

	WGPUComputePipeline pipeline = _skr_compute_pipeline_create(ref_compute->shader, ref_compute->layout, spec_values);
	if (pipeline == NULL) {
		skr_log(skr_log_critical, "Compute '%s' failed to build a pipeline", meta->name);
		return NULL;
	}

	skr_compute_pipeline_t* result = (skr_compute_pipeline_t*)_skr_calloc(1, sizeof(skr_compute_pipeline_t));
	memcpy(result->spec_values, spec_values, sizeof(spec_values));
	result->pipeline       = pipeline;
	result->next           = ref_compute->pipelines;
	ref_compute->pipelines = result;
	_skr_compute_evict_pipelines(ref_compute);
	return result;
}

void skr_compute_set_pipeline(skr_compute_t* ref_compute, skr_compute_info_t info) {
	const skr_compute_pipeline_t* pipeline = skr_compute_get_pipeline(ref_compute, info);
	if (pipeline != NULL) ref_compute->pipeline = pipeline;
}

bool skr_compute_is_valid(const skr_compute_t* compute) {
	return compute != NULL && compute->pipeline != NULL;
}

void skr_compute_destroy(skr_compute_t* ref_compute) {
	if (ref_compute == NULL) return;
	for (skr_compute_pipeline_t* curr = ref_compute->pipelines; curr != NULL;) {
		skr_compute_pipeline_t* next = curr->next;
		wgpuComputePipelineRelease(curr->pipeline);
		_skr_free(curr);
		curr = next;
	}
	if (ref_compute->layout)            wgpuPipelineLayoutRelease(ref_compute->layout);
	if (ref_compute->bind_group_layout) wgpuBindGroupLayoutRelease(ref_compute->bind_group_layout);
	_skr_free(ref_compute->binds);
	_skr_free(ref_compute->param_buffer);
	memset(ref_compute, 0, sizeof(*ref_compute));
}

///////////////////////////////////////////////////////////////////////////////

static bool _skr_binds_write_buffer(const skr_material_bind_t* binds, uint32_t bind_count, const skr_buffer_t* buffer) {
	_skr_globals_snap_t globals = _skr_globals_snap();
	for (uint32_t i = 0; i < bind_count; i++) {
		if (binds[i].bind.register_type != skr_register_readwrite) continue;
		const skr_buffer_t* bound = _skr_bind_buffer(globals, &binds[i]);
		if (bound && bound->buffer == buffer->buffer) return true;
	}
	return false;
}

// Every kind of dispatch ends up here. Everything per-dispatch arrives as
// arguments, so this never writes to the compute.
static void _skr_compute_record(const skr_compute_t* compute, const skr_compute_pipeline_t* pipeline, const skr_material_bind_t* binds, uint32_t bind_count, const void* opt_params, uint32_t params_size, uint32_t x, uint32_t y, uint32_t z, const skr_buffer_t* opt_indirect, uint32_t indirect_offset) {
	uint32_t max = _skr_wgpu.limits.maxComputeWorkgroupsPerDimension;
	if (x > max || y > max || z > max) {
		skr_log(skr_log_critical, "Compute dispatch of %ux%ux%u groups in '%s' is over the device limit of %u per axis", x, y, z, compute->shader->meta.name, max);
		return;
	}
	// WebGPU rejects this at submit, which loses the whole command buffer
	if (opt_indirect && _skr_binds_write_buffer(binds, bind_count, opt_indirect)) {
		skr_log(skr_log_critical, "Compute dispatch in '%s' writes the buffer its group counts come from, which WebGPU doesn't allow", compute->shader->meta.name);
		return;
	}

	_skr_draw_buffers_t db = {0};
	if (opt_params && params_size > 0) {
		_skr_bump_uniform_write(opt_params, params_size, &db.material_offset);
		db.material_size = params_size;
	}
	uint32_t      dyn_offsets[3];
	uint32_t      dyn_count  = _skr_dynamic_offsets(&compute->shader->meta, (uint8_t)skr_stage_compute, &db, dyn_offsets);
	bool          split      = _skr_shader_split(compute->shader);
	WGPUBindGroup bind_group = _skr_build_bind_group_meta(&compute->shader->meta, (uint8_t)skr_stage_compute, split, compute->bind_group_layout, binds, bind_count);
	if (bind_group == NULL) {
		skr_log(skr_log_critical, "Compute dispatch missing bindings in shader '%s'", compute->shader->meta.name);
		return;
	}

	WGPUComputePassDescriptor pass_desc = {0};
	WGPUPassTimestampWrites   ts;
	pass_desc.timestampWrites = _skr_timer_pass_writes(&ts);
	WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(_skr_cmd_get(), &pass_desc);
	wgpuComputePassEncoderSetPipeline (pass, pipeline->pipeline);
	if (split) wgpuComputePassEncoderSetBindGroup(pass, 0, _skr_shared_group(false, false), 2, (uint32_t[2]){0, 0});
	wgpuComputePassEncoderSetBindGroup(pass, split ? 1 : 0, bind_group, dyn_count, dyn_offsets);
	if (opt_indirect) wgpuComputePassEncoderDispatchWorkgroupsIndirect(pass, opt_indirect->buffer, indirect_offset);
	else              wgpuComputePassEncoderDispatchWorkgroups        (pass, x, y, z);
	wgpuComputePassEncoderEnd(pass);
	wgpuComputePassEncoderRelease(pass);
	wgpuBindGroupRelease(bind_group);
}

void skr_compute_execute(skr_compute_t* ref_compute, uint32_t x, uint32_t y, uint32_t z) {
	if (!skr_compute_is_valid(ref_compute)) return;
	_skr_compute_record(ref_compute, ref_compute->pipeline, ref_compute->binds, ref_compute->bind_count, ref_compute->param_buffer, ref_compute->param_buffer_size, x, y, z, NULL, 0);
}

void skr_compute_execute_indirect(skr_compute_t* ref_compute, skr_buffer_t* indirect_args) {
	if (!skr_compute_is_valid(ref_compute) || indirect_args == NULL || indirect_args->buffer == NULL) return;
	_skr_compute_record(ref_compute, ref_compute->pipeline, ref_compute->binds, ref_compute->bind_count, ref_compute->param_buffer, ref_compute->param_buffer_size, 0, 0, 0, indirect_args, 0);
}

static void _skr_compute_dispatch(const skr_compute_t* compute, const skr_compute_pipeline_t* opt_pipeline, const skr_compute_bind_t* binds, uint32_t bind_count, bool use_globals, const void* opt_params, uint32_t params_size, uint32_t x, uint32_t y, uint32_t z, const skr_buffer_t* opt_indirect, uint32_t indirect_offset) {
	const sksc_shader_meta_t* meta = &compute->shader->meta;

	skr_material_bind_t slots[32] = {0};
	if (compute->bind_count > sizeof(slots) / sizeof(slots[0])) {
		skr_log(skr_log_critical, "Compute dispatch: shader '%s' has %u binds, above the %u it supports", meta->name, compute->bind_count, (uint32_t)(sizeof(slots) / sizeof(slots[0])));
		return;
	}
	_skr_binds_init(meta, use_globals, slots);
	for (uint32_t b = 0; b < bind_count; b++) {
		for (uint32_t i = 0; i < compute->bind_count; i++) {
			if (slots[i].bind.slot != binds[b].bind.slot || slots[i].bind.register_type != binds[b].bind.register_type) continue;
			// StructuredBuffers sit among the resources, so the register decides
			uint8_t reg = binds[b].bind.register_type;
			if (reg == skr_register_constant || reg == skr_register_read_buffer || reg == skr_register_readwrite) slots[i].buffer  = binds[b].buffer;
			else                                                                                                  slots[i].texture = binds[b].tex;
			break;
		}
	}

	uint8_t     pad[256];
	uint8_t*    heap   = NULL;
	const void* params = NULL;
	uint32_t    size   = 0;
	if (meta->global_buffer_id >= 0) {
		const sksc_shader_buffer_t* global = &meta->buffers[meta->global_buffer_id];
		size   = global->size;
		params = opt_params;
		if (!opt_params || params_size < size) {
			uint8_t* dst = size > sizeof(pad) ? (heap = (uint8_t*)_skr_malloc(size)) : pad;
			if (global->defaults) memcpy(dst, global->defaults, size);
			else                  memset(dst, 0, size);
			if (opt_params) memcpy(dst, opt_params, params_size);
			params = dst;
		}
	}
	_skr_compute_record(compute, opt_pipeline ? opt_pipeline : compute->pipeline, slots, compute->bind_count, params, size, x, y, z, opt_indirect, indirect_offset);
	_skr_free(heap);
}

void skr_compute_dispatch(const skr_compute_t* compute, const skr_compute_pipeline_t* opt_pipeline, const skr_compute_bind_t* binds, uint32_t bind_count, bool use_globals, const void* opt_params, uint32_t params_size, uint32_t x, uint32_t y, uint32_t z) {
	if (!skr_compute_is_valid(compute)) return;
	_skr_compute_dispatch(compute, opt_pipeline, binds, bind_count, use_globals, opt_params, params_size, x, y, z, NULL, 0);
}

void skr_compute_dispatch_indirect(const skr_compute_t* compute, const skr_compute_pipeline_t* opt_pipeline, const skr_compute_bind_t* binds, uint32_t bind_count, bool use_globals, const void* opt_params, uint32_t params_size, const skr_buffer_t* args, uint32_t args_offset) {
	if (!skr_compute_is_valid(compute) || !_skr_dispatch_args_fit(args, args_offset)) return;
	_skr_compute_dispatch(compute, opt_pipeline, binds, bind_count, use_globals, opt_params, params_size, 0, 0, 0, args, args_offset);
}

///////////////////////////////////////////////////////////////////////////////

skr_bind_t skr_compute_get_bind(const skr_compute_t* compute, const char* bind_name) {
	if (compute == NULL || compute->shader == NULL) { skr_bind_t empty = {0}; return empty; }
	return sksc_shader_meta_get_bind(&compute->shader->meta, bind_name);
}

void skr_compute_set_tex(skr_compute_t* ref_compute, const char* name, skr_tex_t* texture) {
	if (ref_compute == NULL || name == NULL || ref_compute->shader == NULL) return;
	skr_bind_t bind = sksc_shader_meta_get_bind(&ref_compute->shader->meta, name);
	if (bind.stage_bits == 0) return;
	for (uint32_t i = 0; i < ref_compute->bind_count; i++)
		if (ref_compute->binds[i].bind.slot == bind.slot && ref_compute->binds[i].bind.register_type == bind.register_type) {
			ref_compute->binds[i].texture = texture;
			return;
		}
}

void skr_compute_set_buffer(skr_compute_t* ref_compute, const char* name, skr_buffer_t* buffer) {
	if (ref_compute == NULL || name == NULL || ref_compute->shader == NULL) return;
	skr_bind_t bind = sksc_shader_meta_get_bind(&ref_compute->shader->meta, name);
	if (bind.stage_bits == 0) return;
	for (uint32_t i = 0; i < ref_compute->bind_count; i++)
		if (ref_compute->binds[i].bind.slot == bind.slot && ref_compute->binds[i].bind.register_type == bind.register_type) {
			ref_compute->binds[i].buffer = buffer;
			return;
		}
}

///////////////////////////////////////////////////////////////////////////////

void skr_compute_set_params(skr_compute_t* ref_compute, const void* data, uint32_t size) {
	if (ref_compute == NULL || ref_compute->param_buffer == NULL || data == NULL) return;
	if (size > ref_compute->param_buffer_size) size = ref_compute->param_buffer_size;
	memcpy(ref_compute->param_buffer, data, size);
}

void skr_compute_set_param(skr_compute_t* compute, const char* name, sksc_shader_var_ type, uint32_t count, const void* data) {
	if (compute == NULL || compute->param_buffer == NULL || name == NULL || data == NULL) return;
	const sksc_shader_meta_t* meta = &compute->shader->meta;
	int32_t idx = sksc_shader_meta_get_var_index(meta, name);
	if (idx < 0) return;
	const sksc_shader_var_t* var = sksc_shader_meta_get_var_info(meta, idx);
	if (var == NULL || var->type != (uint16_t)type) return;

	uint32_t elem = type == sksc_shader_var_double ? 8 : type == sksc_shader_var_uint8 ? 1 : 4;
	uint32_t size = elem * count;
	if (size > var->size) size = var->size;
	memcpy((uint8_t*)compute->param_buffer + var->offset, data, size);
}

void skr_compute_get_param(const skr_compute_t* compute, const char* name, sksc_shader_var_ type, uint32_t count, void* out_data) {
	if (compute == NULL || compute->param_buffer == NULL || name == NULL || out_data == NULL) return;
	const sksc_shader_meta_t* meta = &compute->shader->meta;
	int32_t idx = sksc_shader_meta_get_var_index(meta, name);
	if (idx < 0) return;
	const sksc_shader_var_t* var = sksc_shader_meta_get_var_info(meta, idx);
	if (var == NULL || var->type != (uint16_t)type) return;

	uint32_t elem = type == sksc_shader_var_double ? 8 : type == sksc_shader_var_uint8 ? 1 : 4;
	uint32_t size = elem * count;
	if (size > var->size) size = var->size;
	memcpy(out_data, (const uint8_t*)compute->param_buffer + var->offset, size);
}
