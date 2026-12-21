// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Internals shared between the stream readers, connectivity, traversal and
// prediction. Not installed - `sk_draco.h` is the public surface.

#pragma once

#include "sk_draco.h"

#include <string.h>

// Annotations portable_asm reads, which other compilers build as plain C
#include "pa.h"

// Attributes sharing one connectivity, the spec's "attribute decoders"
#define DRACO_MAX_GROUPS 16
#define DRACO_MAX_COMPONENTS 4

enum {
	draco_method_sequential  = 0,
	draco_method_edgebreaker = 1,
};

enum {
	draco_traversal_standard = 0,
	draco_traversal_valence  = 2,
};

// Edgebreaker symbols, as their bit patterns
enum {
	draco_topo_c = 0,
	draco_topo_s = 1,
	draco_topo_l = 3,
	draco_topo_r = 5,
	draco_topo_e = 7,
};

enum {
	draco_group_vertex = 0,  // shares the position connectivity
	draco_group_corner = 1,  // has seams, so its own vertices
};

enum {
	draco_order_depth_first = 0,
	draco_order_degree      = 1,
};

enum {
	draco_coding_generic      = 0,
	draco_coding_integer      = 1,
	draco_coding_quantization = 2,
	draco_coding_normals      = 3,
};

enum {
	draco_predict_none          = -2,
	draco_predict_difference    = 0,
	draco_predict_parallelogram = 1,
	draco_predict_multi         = 4,
	draco_predict_texcoords     = 5,
	draco_predict_normal        = 6,
};

enum {
	draco_transform_wrap       = 1,
	draco_transform_octahedron = 3,
};

///////////////////////////////////////////////////////////////////////////////
// Byte reader. Past the end yields zeroes and latches `overrun`, so callers
// check once per section rather than once per read.

typedef struct draco_buf_t {
	const uint8_t* data;
	size_t         bytes;
	size_t         at;
	bool           overrun;
} draco_buf_t;

static inline uint8_t draco_u8(draco_buf_t* ref_buf) {
	if (ref_buf->at >= ref_buf->bytes) { ref_buf->overrun = true; return 0; }
	return ref_buf->data[ref_buf->at++];
}

// One read per statement: in `a(buf) | a(buf) << 8` the order is unspecified
static inline uint16_t draco_u16(draco_buf_t* ref_buf) {
	uint16_t value = draco_u8(ref_buf);
	value |= (uint16_t)(draco_u8(ref_buf) << 8);
	return value;
}

static inline uint32_t draco_u32(draco_buf_t* ref_buf) {
	uint32_t value = 0;
	for (int32_t i = 0; i < 4; i++) value |= (uint32_t)draco_u8(ref_buf) << (8 * i);
	return value;
}

static inline float draco_f32(draco_buf_t* ref_buf) {
	uint32_t bits  = draco_u32(ref_buf);
	float    value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

uint64_t       draco_var  (draco_buf_t* ref_buf);
uint32_t       draco_var32(draco_buf_t* ref_buf);
const uint8_t* draco_take (draco_buf_t* ref_buf, uint64_t bytes);

///////////////////////////////////////////////////////////////////////////////
// Bit reader, LSB first within each byte.

typedef struct draco_bits_t {
	const uint8_t* data;
	size_t         bytes;
	uint64_t       at;      // in bits
	bool           overrun;
} draco_bits_t;

static inline uint32_t draco_bits(draco_bits_t* ref_bits, int32_t count) {
	if (count == 0) return 0;
	uint64_t byte  = ref_bits->at >> 3;
	int32_t  shift = (int32_t)(ref_bits->at & 7);
	uint64_t word  = 0;
	if (byte + 8 <= ref_bits->bytes) {
		memcpy(&word, ref_bits->data + byte, sizeof(word));
	} else {
		if (((ref_bits->at + (uint64_t)count + 7) >> 3) > ref_bits->bytes) {
			ref_bits->overrun = true;
			return 0;
		}
		for (uint64_t i = 0; byte + i < ref_bits->bytes; i++)
			word |= (uint64_t)ref_bits->data[byte + i] << (8 * i);
	}
	ref_bits->at += (uint64_t)count;
	return (uint32_t)((word >> shift) & ((count == 32) ? 0xFFFFFFFFull : ((1ull << count) - 1)));
}

// Bits read straight from the main stream, which resumes at the next whole byte
static inline draco_bits_t draco_bits_begin(const draco_buf_t* buf) {
	size_t at = buf->at < buf->bytes ? buf->at : buf->bytes;
	return (draco_bits_t){ .data = buf->data + at, .bytes = buf->bytes - at };
}
static inline void draco_bits_end(draco_buf_t* ref_buf, const draco_bits_t* bits) {
	ref_buf->at += (size_t)((bits->at + 7) / 8);
	if (bits->overrun) ref_buf->overrun = true;
}

///////////////////////////////////////////////////////////////////////////////
// rANS, read from the end of its buffer toward the start.

typedef struct draco_ans_t {
	const uint8_t* buf;
	size_t         at;
	uint32_t       state;
} draco_ans_t;

// Inline, so a decoder's state stays a local its loop keeps in registers
static inline bool draco_ans_init(draco_ans_t* out_ans, const uint8_t* buf, size_t bytes, uint32_t l_base) {
	*out_ans = (draco_ans_t){ .buf = buf };
	if (bytes == 0) return false;

	// The top two bits of the last byte say how many bytes hold the initial state
	uint32_t extra = buf[bytes - 1] >> 6;
	if (bytes < extra + 1) return false;
	uint32_t state = 0;
	for (uint32_t i = 0; i <= extra; i++)
		state |= (uint32_t)buf[bytes - 1 - extra + i] << (8 * i);
	out_ans->at    = bytes - 1 - extra;
	out_ans->state = (state & ((1u << (6 + 8 * extra)) - 1)) + l_base;
	return true;
}

// One bit, with an 8 bit probability of it being zero
// The state read once into a local, since a decoder in memory would otherwise be read again after the refill
static inline bool draco_rabs(draco_ans_t* ref_ans, uint8_t prob_zero) {
	uint32_t p = 256 - prob_zero;
	uint32_t x = ref_ans->state;
	if (x < 4096 && ref_ans->at > 0) x = x * 256 + ref_ans->buf[--ref_ans->at];
	uint32_t xn   = (x >> 8) * p;
	uint32_t rem  = x & 255;
	bool     bit  = rem < p;
	ref_ans->state = bit ? xn + rem : x - xn - p;
	return bit;
}


///////////////////////////////////////////////////////////////////////////////
// Bump allocator in doubling chunks, freed all at once when decoding ends.
// Arrays are sized from header counts, often generously, so only what's
// written gets touched: zero only what's read before it's written. Each
// phase allocates what outlives it first, then rewinds its own temporaries,
// whose chunks later phases reuse rather than faulting in fresh pages.

typedef struct draco_chunk_t draco_chunk_t;

typedef struct draco_arena_t {
	draco_chunk_t* head;
	draco_chunk_t* spare;   // rewound, waiting for reuse
	bool           failed;
} draco_arena_t;

typedef struct draco_mark_t {
	draco_chunk_t* chunk;
	size_t         used;
} draco_mark_t;

void*        draco_alloc       (draco_arena_t* ref_arena, size_t bytes);
void*        draco_alloc_zero  (draco_arena_t* ref_arena, size_t bytes);
draco_mark_t draco_arena_mark  (const draco_arena_t* arena);
void         draco_arena_rewind(draco_arena_t* ref_arena, draco_mark_t mark);
void         draco_arena_free  (draco_arena_t* ref_arena);

// A whole symbol stream: the scheme byte, its tables, and `count` values.
// The tables are arena scratch, rewound before this returns.
bool draco_symbols(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t count, uint32_t components, uint32_t* out_values);

///////////////////////////////////////////////////////////////////////////////
// Decoder state

typedef struct draco_attrib_t {
	uint8_t  type;
	uint8_t  data_type;
	uint8_t  components;
	bool     normalized;
	uint32_t unique_id;
	uint8_t  coding;       // draco_coding_*
	int8_t   predict;      // draco_predict_*
	int8_t   transform;    // draco_transform_*
	int32_t  comps;        // as stored: normals are 2D octahedral
	int32_t* values;       // entry_count * comps, quantized integers

	int32_t  wrap_min;
	int32_t  wrap_max;
	int32_t  oct_quant;    // octahedral transform: values wrap at this
	int32_t  oct_center;
	int32_t  quant_bits;
	float    quant_min[DRACO_MAX_COMPONENTS];
	float    quant_range;
} draco_attrib_t;

typedef struct draco_group_t {
	uint8_t  kind;          // draco_group_*
	uint8_t  order;         // draco_order_*
	uint8_t  seam_stream;   // which of Edgebreaker's seam streams is theirs, 255 for none
	int32_t  attr_first;
	int32_t  attr_count;

	// Groups with a seam stream only, which corner groups always have
	const uint8_t* seam;         // per corner, its opposite edge is a seam
	const uint8_t* vert_on_seam; // per position vertex, touches a seam edge
	int32_t*       corner_vert;  // per corner, this group's vertex
	int32_t        vert_count;

	const int32_t* cut;          // per corner, its opposite, or -1 across one of a corner group's seams

	// Encoding order of this group's values
	int32_t* entry_corner;  // per entry, the corner it was visited from
	int32_t* vert_entry;    // per group vertex
	int32_t  entry_count;
	int32_t* point_entry;   // per point; NULL for sequential meshes, where it's the identity
} draco_group_t;

typedef struct draco_dec_t {
	draco_buf_t   buf;
	draco_arena_t arena;
	uint32_t      max_faces;
	uint32_t      max_points;
	uint8_t       method;

	int32_t  face_count;
	int32_t  vert_count;    // id space, some unused after merges
	int32_t* corner_vert;   // 3 per face, position vertices
	int32_t* opposite;      // per corner, -1 across a boundary
	int32_t* vert_corner;   // per vertex, -1 once unused
	uint8_t* vert_hole;     // per vertex, on a boundary
	int32_t* corner_point;  // per corner, Edgebreaker only
	int32_t  point_count;
	int32_t* merged;        // vertices S symbols merged away, in decode order
	int32_t  merged_count;

	// Edgebreaker's seam streams, which corner groups pick from
	int32_t        seam_stream_count;
	uint8_t        seam_prob    [DRACO_MAX_GROUPS];
	const uint8_t* seam_data    [DRACO_MAX_GROUPS];
	size_t         seam_bytes   [DRACO_MAX_GROUPS];
	uint8_t*       seams        [DRACO_MAX_GROUPS];  // per corner
	uint8_t*       verts_on_seam[DRACO_MAX_GROUPS];  // per position vertex
	int32_t        pos_attr;    // what geometry aware predictions read, -1 for none
	int32_t        pos_group;   // and the group holding it

	draco_group_t  groups[DRACO_MAX_GROUPS];
	int32_t        group_count;
	draco_attrib_t attrs[DRACO_MAX_ATTRS];
	int32_t        attr_count;
} draco_dec_t;

///////////////////////////////////////////////////////////////////////////////
// Corner table

// For corners known not negative: n * 0xAAAAAAAB < 0x55555556 is n % 3 == 0, with no remainder computed
static inline int32_t draco_next_ok(int32_t c) { return ((uint32_t)c + 1u) * 0xAAAAAAABu < 0x55555556u ? c - 2 : c + 1; }
static inline int32_t draco_prev_ok(int32_t c) { return  (uint32_t)c       * 0xAAAAAAABu < 0x55555556u ? c + 2 : c - 1; }

static inline int32_t draco_next(int32_t c) { return c < 0 ? c : draco_next_ok(c); }
static inline int32_t draco_prev(int32_t c) { return c < 0 ? c : draco_prev_ok(c); }
static inline int32_t draco_face(int32_t c) { return (int32_t)((uint32_t)c / 3u); }

static inline int32_t draco_opp(const draco_dec_t* dec, int32_t c) {
	return c < 0 ? -1 : dec->opposite[c];
}

// Only corner groups see the mesh cut at their seams. Vertex groups use the
// position connectivity even when they carry a seam stream.
static inline bool draco_group_cut(const draco_group_t* opt_group) {
	return opt_group && opt_group->kind == draco_group_corner;
}

// Around the vertex of corner c, not negative, across cut (the opposites or a group's cut): -1 where the fan ends
static inline int32_t draco_swing_left (const int32_t* cut, int32_t c) { return draco_next(cut[draco_next_ok(c)]); }
static inline int32_t draco_swing_right(const int32_t* cut, int32_t c) { return draco_prev(cut[draco_prev_ok(c)]); }

static inline const int32_t* draco_group_verts(const draco_dec_t* dec, const draco_group_t* group) {
	return draco_group_cut(group) ? group->corner_vert : dec->corner_vert;
}

///////////////////////////////////////////////////////////////////////////////

draco_result_ draco_sequential (draco_dec_t* ref_dec);
draco_result_ draco_edgebreaker(draco_dec_t* ref_dec);

// After the group headers: seams, group vertices, points, then each group's value order
draco_result_ draco_attribute_connectivity(draco_dec_t* ref_dec);

// One attribute's portable values, read and un-predicted
draco_result_ draco_attribute_values(draco_dec_t* ref_dec, int32_t g, int32_t a);
