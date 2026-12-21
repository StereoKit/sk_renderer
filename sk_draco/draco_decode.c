// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// The file as a whole: header, metadata, the attribute layout, and turning
// decoded integers back into per point output.

#include "draco_internal.h"

#include <math.h>
#include <stdlib.h>

const char* draco_result_str(draco_result_ result) {
	switch (result) {
	case draco_result_success:       return "success";
	case draco_result_not_draco:     return "not a Draco file";
	case draco_result_corrupt:       return "corrupt";
	case draco_result_unsupported:   return "unsupported";
	case draco_result_too_large:     return "too large";
	case draco_result_out_of_memory: return "out of memory";
	default:                         return "unknown";
	}
}

const draco_attr_t* draco_find_attr(const draco_mesh_t* mesh, uint32_t unique_id) {
	for (int32_t i = 0; i < mesh->attr_count; i++)
		if (mesh->attrs[i].unique_id == unique_id) return &mesh->attrs[i];
	return NULL;
}

void draco_mesh_free(draco_mesh_t* ref_mesh) {
	free(ref_mesh->memory);
	*ref_mesh = (draco_mesh_t){0};
}

///////////////////////////////////////////////////////////////////////////////

// Nothing here affects decoding, so it's only walked past
static bool _metadata_skip(draco_buf_t* ref_buf, int32_t depth) {
	if (depth > 32) return false;
	uint32_t entries = draco_var32(ref_buf);
	for (uint32_t i = 0; i < entries && !ref_buf->overrun; i++) {
		draco_take(ref_buf, draco_u8(ref_buf));
		draco_take(ref_buf, draco_u8(ref_buf));
	}
	uint32_t children = draco_var32(ref_buf);
	for (uint32_t i = 0; i < children && !ref_buf->overrun; i++) {
		draco_take(ref_buf, draco_u8(ref_buf));
		if (!_metadata_skip(ref_buf, depth + 1)) return false;
	}
	return !ref_buf->overrun;
}

static draco_result_ _groups_read(draco_dec_t* ref_dec) {
	draco_buf_t* buf   = &ref_dec->buf;
	uint8_t      count = draco_u8(buf);
	if (count > DRACO_MAX_GROUPS) return draco_result_too_large;
	ref_dec->group_count = count;

	if (ref_dec->method == draco_method_edgebreaker) {
		for (int32_t g = 0; g < count; g++) {
			draco_group_t* group = &ref_dec->groups[g];
			// The spec pairs group g with stream g - 1, but files name it here
			group->seam_stream = draco_u8(buf);
			group->kind        = draco_u8(buf);
			group->order       = draco_u8(buf);
			if (group->kind  > draco_group_corner) return draco_result_unsupported;
			if (group->order > draco_order_degree) return draco_result_unsupported;
			// 255 is no stream, which only vertex groups may have
			bool stream = draco_group_cut(group) || group->seam_stream != 255;
			if (stream && group->seam_stream >= ref_dec->seam_stream_count) return draco_result_corrupt;
		}
	}

	for (int32_t g = 0; g < count; g++) {
		draco_group_t* group = &ref_dec->groups[g];
		uint32_t       attrs = draco_var32(buf);
		if (attrs > (uint32_t)(DRACO_MAX_ATTRS - ref_dec->attr_count)) return draco_result_too_large;
		group->attr_first = ref_dec->attr_count;
		group->attr_count = (int32_t)attrs;
		ref_dec->attr_count += (int32_t)attrs;

		for (int32_t i = 0; i < group->attr_count; i++) {
			draco_attrib_t* attr = &ref_dec->attrs[group->attr_first + i];
			attr->type       = draco_u8(buf);
			attr->data_type  = draco_u8(buf);
			attr->components = draco_u8(buf);
			attr->normalized = draco_u8(buf) != 0;
			attr->unique_id  = draco_var32(buf);
		}
		for (int32_t i = 0; i < group->attr_count; i++) {
			draco_attrib_t* attr = &ref_dec->attrs[group->attr_first + i];
			attr->coding = draco_u8(buf);
			attr->comps  = attr->coding == draco_coding_normals ? 2 : attr->components;
			if (attr->type > draco_attr_type_generic)                              return draco_result_unsupported;
			if (attr->components == 0 || attr->components > DRACO_MAX_COMPONENTS) return draco_result_unsupported;
			if (attr->coding > draco_coding_normals)                              return draco_result_unsupported;
			if (attr->coding == draco_coding_normals && attr->components != 3)    return draco_result_unsupported;
			// Geometry aware predictions read the positions as integers, by
			// position vertex, which unquantized float positions can't serve
			bool integers = attr->coding == draco_coding_quantization || attr->coding == draco_coding_integer;
			if (attr->type == draco_attr_type_position && ref_dec->pos_attr < 0 && attr->components == 3 && integers && !draco_group_cut(group)) {
				ref_dec->pos_attr  = group->attr_first + i;
				ref_dec->pos_group = g;
			}
		}
	}
	return buf->overrun ? draco_result_corrupt : draco_result_success;
}

// Read once a whole group's values are in, as the bitstream orders it
static bool _dequant_read(draco_buf_t* ref_buf, draco_attrib_t* ref_attr) {
	if (ref_attr->coding == draco_coding_quantization) {
		for (int32_t k = 0; k < ref_attr->comps; k++) ref_attr->quant_min[k] = draco_f32(ref_buf);
		ref_attr->quant_range = draco_f32(ref_buf);
	}
	if (ref_attr->coding == draco_coding_quantization || ref_attr->coding == draco_coding_normals) {
		// Octahedral normals span 0 to 2^bits - 2, so they need a second bit
		int32_t min_bits = ref_attr->coding == draco_coding_normals ? 2 : 1;
		ref_attr->quant_bits = draco_u8(ref_buf);
		if (ref_attr->quant_bits < min_bits || ref_attr->quant_bits > 30) return false;
	}
	return !ref_buf->overrun;
}

// fminf is a libm call for the sake of NaNs, which these never are
static inline float _min(float a, float b) { return a < b ? a : b; }

static void _oct_to_vector(float s, float t, float* out_vec) {
	float spt    = s + t;
	float smt    = s - t;
	float x_sign = 1.0f;
	if (!(spt >= 0.5f && spt <= 1.5f && smt >= -0.5f && smt <= 0.5f)) {
		// The far hemisphere is folded over the near one's corners
		float s0 = s, t0 = t;
		x_sign = -1.0f;
		if      (spt <=  0.5f) { s = 0.5f - t0; t = 0.5f - s0; }
		else if (spt >=  1.5f) { s = 1.5f - t0; t = 1.5f - s0; }
		else if (smt <= -0.5f) { s = t0 - 0.5f; t = s0 + 0.5f; }
		else                   { s = t0 + 0.5f; t = s0 - 0.5f; }
		spt = s + t;
		smt = s - t;
	}
	float y   = 2.0f * s - 1.0f;
	float z   = 2.0f * t - 1.0f;
	float x   = _min(_min(2.0f * spt - 1.0f, 3.0f - 2.0f * spt), _min(2.0f * smt + 1.0f, 1.0f - 2.0f * smt)) * x_sign;
	float len = x * x + y * y + z * z;
	if (len < 1e-6f) {
		out_vec[0] = out_vec[1] = out_vec[2] = 0;
		return;
	}
	float d = 1.0f / sqrtf(len);
	out_vec[0] = x * d;
	out_vec[1] = y * d;
	out_vec[2] = z * d;
}

static void _attr_output(const draco_dec_t* dec, const draco_group_t* group, const draco_attrib_t* attr, void* out_data) {
	int32_t n     = attr->comps;
	int32_t count = dec->point_count;

	if (attr->coding == draco_coding_integer || attr->coding == draco_coding_generic) {
		int32_t* dst = out_data;
		for (int32_t p = 0; p < count; p++) {
			int32_t e = group->point_entry ? group->point_entry[p] : p;
			memcpy(dst + (size_t)p * n, attr->values + (size_t)e * n, sizeof(int32_t) * (size_t)n);
		}
		return;
	}

	float* dst = out_data;
	if (attr->coding == draco_coding_normals) {
		float scale = 1.0f / (float)((1 << attr->quant_bits) - 2);
		for (int32_t p = 0; p < count; p++) {
			int32_t        e = group->point_entry ? group->point_entry[p] : p;
			const int32_t* v = attr->values + (size_t)e * 2;
			_oct_to_vector((float)v[0] * scale, (float)v[1] * scale, dst + (size_t)p * 3);
		}
		return;
	}

	// Bit exact with the reference decoder, which steps by range / max rather
	// than the spec's (q / max) * range
	float delta = attr->quant_range / (float)((1u << attr->quant_bits) - 1);
	for (int32_t p = 0; p < count; p++) {
		int32_t        e = group->point_entry ? group->point_entry[p] : p;
		const int32_t* v = attr->values + (size_t)e * n;
		for (int32_t k = 0; k < n; k++)
			dst[(size_t)p * n + k] = (float)v[k] * delta + attr->quant_min[k];
	}
}

static draco_result_ _output(const draco_dec_t* dec, draco_mesh_t* out_mesh) {
	if ((uint32_t)dec->point_count > dec->max_points) return draco_result_too_large;

	// 64 bit, since a maximal mesh overflows a 32 bit size_t
	size_t   corners = (size_t)dec->face_count * 3;
	uint64_t total   = sizeof(uint32_t) * (uint64_t)corners;
	for (int32_t a = 0; a < dec->attr_count; a++)
		total += sizeof(float) * (uint64_t)dec->point_count * (uint64_t)dec->attrs[a].components;
#if SIZE_MAX < UINT64_MAX
	if (total > SIZE_MAX) return draco_result_too_large;
#endif

	uint8_t* mem = malloc(total ? (size_t)total : 1);
	if (!mem) return draco_result_out_of_memory;
	out_mesh->memory      = mem;
	out_mesh->indices     = (uint32_t*)mem;
	out_mesh->face_count  = (uint32_t)dec->face_count;
	out_mesh->point_count = (uint32_t)dec->point_count;
	out_mesh->attr_count  = dec->attr_count;
	mem += sizeof(uint32_t) * corners;

	const int32_t* corner_point = dec->method == draco_method_edgebreaker ? dec->corner_point : dec->corner_vert;
	// Never negative by now, so their bits are the uint32_t indices
	memcpy(out_mesh->indices, corner_point, sizeof(uint32_t) * corners);

	for (int32_t g = 0; g < dec->group_count; g++) {
		const draco_group_t* group = &dec->groups[g];
		for (int32_t i = 0; i < group->attr_count; i++) {
			int32_t               a    = group->attr_first + i;
			const draco_attrib_t* attr = &dec->attrs[a];
			out_mesh->attrs[a] = (draco_attr_t){
				.unique_id  = attr->unique_id,
				.type       = (draco_attr_type_)attr->type,
				.data_type  = (draco_data_type_)attr->data_type,
				.components = attr->components,
				.normalized = attr->normalized,
				.integer    = attr->coding == draco_coding_integer || (attr->coding == draco_coding_generic &&
				              attr->data_type != draco_data_type_f32 && attr->data_type != draco_data_type_f64),
				.data       = mem,
			};
			_attr_output(dec, group, attr, mem);
			mem += sizeof(float) * (size_t)dec->point_count * attr->components;
		}
	}
	return draco_result_success;
}

static draco_result_ _decode(draco_dec_t* ref_dec, draco_mesh_t* out_mesh) {
	draco_buf_t*   buf   = &ref_dec->buf;
	const uint8_t* magic = draco_take(buf, 5);
	if (!magic || memcmp(magic, "DRACO", 5) != 0) return draco_result_not_draco;

	uint8_t  major = draco_u8(buf);
	uint8_t  minor = draco_u8(buf);
	uint8_t  type  = draco_u8(buf);
	ref_dec->method = draco_u8(buf);
	uint16_t flags = draco_u16(buf);
	if (buf->overrun)                     return draco_result_corrupt;
	if (major != 2 || minor != 2)         return draco_result_unsupported;
	if (type != 1)                        return draco_result_unsupported; // point clouds
	if (ref_dec->method > draco_method_edgebreaker) return draco_result_unsupported;

	if (flags & 0x8000) {
		uint32_t count = draco_var32(buf);
		for (uint32_t i = 0; i < count; i++) {
			draco_var32(buf);
			if (!_metadata_skip(buf, 0)) return draco_result_corrupt;
		}
		if (!_metadata_skip(buf, 0)) return draco_result_corrupt;
	}

	draco_result_ result = ref_dec->method == draco_method_edgebreaker
		? draco_edgebreaker(ref_dec)
		: draco_sequential (ref_dec);
	if (result != draco_result_success) return result;

	result = _groups_read(ref_dec);
	if (result != draco_result_success) return result;

	if (ref_dec->method == draco_method_edgebreaker) {
		result = draco_attribute_connectivity(ref_dec);
		if (result != draco_result_success) return result;
	} else {
		for (int32_t g = 0; g < ref_dec->group_count; g++)
			ref_dec->groups[g].entry_count = ref_dec->point_count;
	}

	for (int32_t g = 0; g < ref_dec->group_count; g++) {
		const draco_group_t* group = &ref_dec->groups[g];
		for (int32_t i = 0; i < group->attr_count; i++) {
			result = draco_attribute_values(ref_dec, g, group->attr_first + i);
			if (result != draco_result_success) return result;
		}
		for (int32_t i = 0; i < group->attr_count; i++)
			if (!_dequant_read(buf, &ref_dec->attrs[group->attr_first + i])) return draco_result_corrupt;
	}
	return _output(ref_dec, out_mesh);
}

static uint32_t _limit(uint32_t opt_limit, uint32_t max) {
	return opt_limit == 0 || opt_limit > max ? max : opt_limit;
}

draco_result_ draco_decode_with(draco_scratch_t* ref_scratch, const void* data, size_t bytes, const draco_limits_t* opt_limits, draco_mesh_t* out_mesh) {
	*out_mesh = (draco_mesh_t){0};
	draco_limits_t limits = opt_limits ? *opt_limits : (draco_limits_t){0};
	draco_dec_t dec = {
		.buf        = { .data = (const uint8_t*)data, .bytes = bytes },
		.arena      = { .spare = ref_scratch->chunks },
		.max_faces  = _limit(limits.max_faces,  DRACO_MAX_FACES),
		.max_points = _limit(limits.max_points, DRACO_MAX_VERTICES),
		.pos_attr   = -1,
	};
	draco_result_ result = _decode(&dec, out_mesh);
	draco_arena_rewind(&dec.arena, (draco_mark_t){0});
	ref_scratch->chunks = dec.arena.spare;
	if (result != draco_result_success) draco_mesh_free(out_mesh);
	return result;
}

draco_result_ draco_decode(const void* data, size_t bytes, draco_mesh_t* out_mesh) {
	draco_scratch_t scratch = {0};
	draco_result_   result  = draco_decode_with(&scratch, data, bytes, NULL, out_mesh);
	draco_scratch_free(&scratch);
	return result;
}

void draco_scratch_free(draco_scratch_t* ref_scratch) {
	draco_arena_t arena = { .spare = ref_scratch->chunks };
	draco_arena_free(&arena);
	*ref_scratch = (draco_scratch_t){0};
}
