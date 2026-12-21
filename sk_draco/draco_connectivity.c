// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Connectivity: a plain index list for sequential meshes, or the Edgebreaker
// corner table for everything else.

#include "draco_internal.h"

draco_result_ draco_sequential(draco_dec_t* ref_dec) {
	draco_buf_t* buf    = &ref_dec->buf;
	uint32_t     faces  = draco_var32(buf);
	uint32_t     points = draco_var32(buf);
	uint8_t      method = draco_u8(buf);
	if (buf->overrun)                  return draco_result_corrupt;
	if (faces  > ref_dec->max_faces)  return draco_result_too_large;
	if (points > ref_dec->max_points) return draco_result_too_large;

	uint32_t corners = faces * 3;
	int32_t* verts   = draco_alloc(&ref_dec->arena, sizeof(int32_t) * corners);
	if (!verts) return draco_result_out_of_memory;

	if (method == 0) {
		// Deltas between consecutive indices, sign in the low bit
		draco_mark_t scratch = draco_arena_mark(&ref_dec->arena);
		uint32_t*    symbols = draco_alloc(&ref_dec->arena, sizeof(uint32_t) * corners);
		if (!symbols) return draco_result_out_of_memory;
		if (corners > 0 && !draco_symbols(buf, &ref_dec->arena, corners, 1, symbols)) return draco_result_corrupt;
		int64_t last = 0;
		for (uint32_t i = 0; i < corners; i++) {
			int64_t delta = symbols[i] >> 1;
			last += (symbols[i] & 1) ? -delta : delta;
			if (last < 0 || last >= points) return draco_result_corrupt;
			verts[i] = (int32_t)last;
		}
		draco_arena_rewind(&ref_dec->arena, scratch);
	} else if (method == 1) {
		for (uint32_t i = 0; i < corners; i++) {
			uint32_t index;
			if      (points < (1u << 8))  index = draco_u8(buf);
			else if (points < (1u << 16)) index = draco_u16(buf);
			else if (points < (1u << 21)) index = draco_var32(buf);
			else                          index = draco_u32(buf);
			if (index >= points) return draco_result_corrupt;
			verts[i] = (int32_t)index;
		}
	} else {
		return draco_result_unsupported;
	}
	if (buf->overrun) return draco_result_corrupt;

	ref_dec->face_count  = (int32_t)faces;
	ref_dec->vert_count  = (int32_t)points;
	ref_dec->point_count = (int32_t)points;
	ref_dec->corner_vert = verts;
	return draco_result_success;
}

///////////////////////////////////////////////////////////////////////////////
// Edgebreaker

typedef struct _draco_eb_t {
	draco_dec_t* dec;
	int32_t      corner_count;
	int32_t      face_count;      // faces decoded so far
	int32_t      last_vert;       // most recent new vertex id
	int32_t*     alias;           // merged vertices point at what replaced them

	int32_t*     stack;           // active corners
	int32_t      stack_count;
	int32_t      stack_cap;

	// Split events in encoder symbol order, consumed from the back
	int32_t*     split_source;
	int32_t*     split_target;
	uint8_t*     split_edge;
	int32_t      split_left;
	// Ones already reached, waiting for their S symbol, in a list per symbol
	int32_t*     pending_corner;
	int32_t*     pending_next;    // per pending, -1 at a list's end
	int32_t*     pending_head;    // per symbol
	int32_t*     pending_tail;    // per symbol
	int32_t      pending_count;

	int32_t*     valence;         // valence traversal only
} _draco_eb_t;

// Most vertices never merge, so only the chase after an alias is out of line
PA_NOINLINE static int32_t _eb_find_merged(int32_t* ref_alias, int32_t v) {
	while (ref_alias[v] != v) {
		ref_alias[v] = ref_alias[ref_alias[v]];
		v = ref_alias[v];
	}
	return v;
}

static inline int32_t _eb_find(int32_t* ref_alias, int32_t v) {
	return ref_alias[v] == v ? v : _eb_find_merged(ref_alias, v);
}

static inline int32_t _eb_vert(_draco_eb_t* ref_eb, int32_t c) {
	return _eb_find(ref_eb->alias, ref_eb->dec->corner_vert[c]);
}

static inline void _eb_link(int32_t* ref_opposite, int32_t a, int32_t b) {
	ref_opposite[a] = b;
	ref_opposite[b] = a;
}

static inline void _eb_face(_draco_eb_t* ref_eb, int32_t corner, int32_t v0, int32_t v1, int32_t v2) {
	int32_t* cv     = ref_eb->dec->corner_vert;
	int32_t* vc     = ref_eb->dec->vert_corner;
	cv[corner    ] = v0;  vc[v0] = corner;
	cv[corner + 1] = v1;  vc[v1] = corner + 1;
	cv[corner + 2] = v2;  vc[v2] = corner + 2;
	ref_eb->face_count++;
}

// Walks across already decoded faces to the free edge, and gives up on a
// cycle, which only corrupt data produces
static int32_t _eb_walk_prev(const int32_t* opposite, int32_t c, int32_t limit) {
	for (int32_t i = 0; opposite[c] >= 0; i++) {
		if (i >= limit) return -1;
		c = draco_prev(opposite[c]);
	}
	return c;
}
static int32_t _eb_walk_next(const int32_t* opposite, int32_t c, int32_t limit) {
	for (int32_t i = 0; opposite[c] >= 0; i++) {
		if (i >= limit) return -1;
		c = draco_next(opposite[c]);
	}
	return c;
}

static bool _eb_new_vert(_draco_eb_t* ref_eb, int32_t* out_vert) {
	if (ref_eb->last_vert + 1 >= ref_eb->dec->vert_count) return false;
	*out_vert = ++ref_eb->last_vert;
	return true;
}

// Valence each symbol adds to its face's three vertices, by bit pattern
static const uint8_t _eb_valence_add[8][3] = {
	[draco_topo_c] = { 0, 1, 1 },
	[draco_topo_s] = { 0, 1, 1 },
	[draco_topo_l] = { 1, 2, 1 },
	[draco_topo_r] = { 1, 1, 2 },
	[draco_topo_e] = { 2, 2, 2 },
};

// Returns the vertex whose valence picks the next symbol's context, or -1 on corrupt data
static int32_t _eb_symbol(_draco_eb_t* ref_eb, int32_t symbol, int32_t symbol_id, int32_t symbol_count) {
	draco_dec_t* dec      = ref_eb->dec;
	int32_t*     opposite = dec->opposite;
	int32_t*     valence  = ref_eb->valence;
	int32_t      corner   = symbol_id * 3;
	int32_t      vert = 0, next = 0, prev = 0, merged = -1;

	if (symbol != draco_topo_e && ref_eb->stack_count == 0) return -1;
	int32_t* top = ref_eb->stack_count > 0 ? &ref_eb->stack[ref_eb->stack_count - 1] : NULL;

	switch (symbol) {
	case draco_topo_c: {
		int32_t a = *top;
		int32_t b = _eb_walk_prev(opposite, draco_prev(a), ref_eb->corner_count);
		if (b < 0) return -1;
		_eb_link(opposite, a, corner + 1);
		_eb_link(opposite, b, corner + 2);
		*top = corner;
		vert = _eb_vert(ref_eb, draco_next(a));
		next = _eb_vert(ref_eb, draco_next(b));
		prev = _eb_vert(ref_eb, draco_prev(a));
		dec->vert_hole[vert] = 0;
	} break;

	case draco_topo_s: {
		int32_t b = *top;
		ref_eb->stack_count--;
		for (int32_t i = ref_eb->pending_head[symbol_id]; i >= 0; i = ref_eb->pending_next[i]) {
			if (ref_eb->stack_count >= ref_eb->stack_cap) return -1;
			ref_eb->stack[ref_eb->stack_count++] = ref_eb->pending_corner[i];
		}
		if (ref_eb->stack_count == 0) return -1;
		top = &ref_eb->stack[ref_eb->stack_count - 1];
		int32_t a = *top;
		_eb_link(opposite, a, corner + 2);
		_eb_link(opposite, b, corner + 1);
		*top = corner;
		vert = _eb_vert(ref_eb, draco_prev(a));
		next = _eb_vert(ref_eb, draco_next(a));
		prev = _eb_vert(ref_eb, draco_prev(b));

		// The two ends of the boundary meet, so one vertex replaces the other
		merged = _eb_vert(ref_eb, draco_next(b));
		if (valence) valence[vert] += valence[merged];
		if (merged != vert) ref_eb->alias[merged] = vert;
		dec->merged[dec->merged_count++] = merged;
	} break;

	case draco_topo_r: {
		int32_t a = *top;
		_eb_link(opposite, corner + 2, a);
		*top = corner;
		vert = _eb_vert(ref_eb, draco_prev(a));
		next = _eb_vert(ref_eb, draco_next(a));
		if (!_eb_new_vert(ref_eb, &prev)) return -1;
	} break;

	case draco_topo_l: {
		int32_t a = *top;
		_eb_link(opposite, corner + 1, a);
		*top = corner;
		vert = _eb_vert(ref_eb, draco_next(a));
		if (!_eb_new_vert(ref_eb, &next)) return -1;
		prev = _eb_vert(ref_eb, draco_prev(a));
	} break;

	case draco_topo_e: {
		if (ref_eb->stack_count >= ref_eb->stack_cap) return -1;
		ref_eb->stack[ref_eb->stack_count++] = corner;
		if (!_eb_new_vert(ref_eb, &vert) || !_eb_new_vert(ref_eb, &next) || !_eb_new_vert(ref_eb, &prev)) return -1;
	} break;

	default: return -1;
	}

	if (valence) {
		valence[vert] += _eb_valence_add[symbol][0];
		valence[next] += _eb_valence_add[symbol][1];
		valence[prev] += _eb_valence_add[symbol][2];
	}
	_eb_face(ref_eb, corner, vert, next, prev);

	// After a merge, the surviving vertex's corner is the far end of its fan
	if (symbol == draco_topo_s) {
		int32_t c = draco_next(opposite[corner + 1]);
		for (int32_t i = 0; c >= 0; i++) {
			if (i >= ref_eb->corner_count) return -1;
			dec->vert_corner[vert] = c;
			c = draco_next(draco_opp(dec, draco_next(c)));
		}
		dec->vert_corner[merged] = -1;
	}

	// Split events name the encoder's symbol order, which runs backward from
	// ours. Only symbols that open a new boundary end can carry one.
	if (symbol >= draco_topo_l) {
		int32_t encoder_id = symbol_count - symbol_id - 1;
		while (ref_eb->split_left > 0 && ref_eb->split_source[ref_eb->split_left - 1] == encoder_id) {
			int32_t i      = --ref_eb->split_left;
			int32_t active = ref_eb->stack[ref_eb->stack_count - 1];
			int32_t target = symbol_count - ref_eb->split_target[i] - 1;
			int32_t at     = ref_eb->pending_count++;
			ref_eb->pending_corner[at] = ref_eb->split_edge[i] ? draco_next(active) : draco_prev(active);
			ref_eb->pending_next  [at] = -1;
			if (ref_eb->pending_tail[target] < 0) ref_eb->pending_head[target]                     = at;
			else                                  ref_eb->pending_next[ref_eb->pending_tail[target]] = at;
			ref_eb->pending_tail[target] = at;
		}
	}
	return next;
}

// Components with no boundary end with an open loop of corners; the start face
// bits say which of those loops close up with one more face
static bool _eb_interior_faces(_draco_eb_t* ref_eb, const uint8_t* data, size_t bytes, uint8_t prob_zero) {
	if (ref_eb->stack_count == 0) return true;
	draco_ans_t ans;
	if (!draco_ans_init(&ans, data, bytes, 4096)) return false;

	draco_dec_t* dec      = ref_eb->dec;
	int32_t*     opposite = dec->opposite;
	int32_t      limit    = ref_eb->corner_count;
	while (ref_eb->stack_count > 0) {
		int32_t a = ref_eb->stack[--ref_eb->stack_count];
		if (!draco_rabs(&ans, prob_zero)) continue;

		int32_t b = _eb_walk_prev(opposite, draco_prev(a), limit);
		int32_t c = _eb_walk_next(opposite, draco_next(a), limit);
		if (b < 0 || c < 0 || ref_eb->face_count >= dec->face_count) return false;
		int32_t corner = ref_eb->face_count * 3;
		_eb_link(opposite, corner,     a);
		_eb_link(opposite, corner + 1, b);
		_eb_link(opposite, corner + 2, c);
		int32_t next_a = _eb_vert(ref_eb, draco_next(a));
		int32_t next_b = _eb_vert(ref_eb, draco_next(b));
		int32_t next_c = _eb_vert(ref_eb, draco_next(c));
		_eb_face(ref_eb, corner, next_b, next_c, next_a);
		dec->vert_hole[next_a] = 0;
		dec->vert_hole[next_b] = 0;
		dec->vert_hole[next_c] = 0;
	}
	return true;
}

// Topology splits tell S symbols which earlier corner their second boundary
// starts at, in encoder symbol order
static draco_result_ _eb_splits_read(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t symbols, _draco_eb_t* ref_eb) {
	uint32_t splits = draco_var32(ref_buf);
	if (splits > symbols) return draco_result_corrupt;
	ref_eb->split_source   = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)splits + 1));
	ref_eb->split_target   = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)splits + 1));
	ref_eb->split_edge     = draco_alloc(ref_arena, (size_t)splits + 1);
	ref_eb->pending_corner = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)splits + 1));
	ref_eb->pending_next   = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)splits + 1));
	ref_eb->pending_head   = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)symbols + 1));
	ref_eb->pending_tail   = draco_alloc(ref_arena, sizeof(int32_t) * ((size_t)symbols + 1));
	if (ref_arena->failed) return draco_result_out_of_memory;
	memset(ref_eb->pending_head, 0xFF, sizeof(int32_t) * ((size_t)symbols + 1));
	memset(ref_eb->pending_tail, 0xFF, sizeof(int32_t) * ((size_t)symbols + 1));

	int64_t last = 0;
	for (uint32_t i = 0; i < splits; i++) {
		int64_t source = last + draco_var32(ref_buf);
		int64_t target = source - draco_var32(ref_buf);
		if (source >= symbols || target < 0) return draco_result_corrupt;
		ref_eb->split_source[i] = (int32_t)source;
		ref_eb->split_target[i] = (int32_t)target;
		last = source;
	}
	draco_bits_t bits = draco_bits_begin(ref_buf);
	for (uint32_t i = 0; i < splits; i++) ref_eb->split_edge[i] = (uint8_t)draco_bits(&bits, 1);
	draco_bits_end(ref_buf, &bits);
	ref_eb->split_left = (int32_t)splits;
	return ref_buf->overrun ? draco_result_corrupt : draco_result_success;
}

// The standard traversal's bit stream, or one of the valence traversal's six,
// picked by the valence of the vertex the last symbol left active
typedef struct _draco_eb_source_t {
	bool         valence;
	draco_bits_t bits;
	uint32_t*    symbols[6];  // per context, read from the back
	uint32_t     left   [6];
	int32_t      context;     // -1 until the first symbol
} _draco_eb_source_t;

static draco_result_ _eb_contexts_read(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t symbols, _draco_eb_source_t* ref_src) {
	for (int32_t i = 0; i < 6; i++) {
		ref_src->left[i] = draco_var32(ref_buf);
		if (ref_src->left[i] > symbols) return draco_result_corrupt;
		if (ref_src->left[i] == 0) continue;
		ref_src->symbols[i] = draco_alloc(ref_arena, sizeof(uint32_t) * ref_src->left[i]);
		if (!ref_src->symbols[i]) return draco_result_out_of_memory;
		if (!draco_symbols(ref_buf, ref_arena, ref_src->left[i], 1, ref_src->symbols[i])) return draco_result_corrupt;
	}
	return draco_result_success;
}

// The next symbol as its bit pattern, or -1 on corrupt data
static int32_t _eb_source_next(_draco_eb_source_t* ref_src) {
	if (!ref_src->valence) {
		int32_t symbol = (int32_t)draco_bits(&ref_src->bits, 1);
		if (symbol != draco_topo_c) symbol |= (int32_t)draco_bits(&ref_src->bits, 2) << 1;
		return symbol;
	}
	if (ref_src->context < 0) return draco_topo_e;
	static const uint8_t by_id[5] = { draco_topo_c, draco_topo_s, draco_topo_l, draco_topo_r, draco_topo_e };
	int32_t ctx = ref_src->context;
	if (ref_src->left[ctx] == 0) return -1;
	uint32_t id = ref_src->symbols[ctx][--ref_src->left[ctx]];
	return id < 5 ? by_id[id] : -1;
}

draco_result_ draco_edgebreaker(draco_dec_t* ref_dec) {
	draco_buf_t*   buf        = &ref_dec->buf;
	draco_arena_t* arena      = &ref_dec->arena;
	uint8_t        traversal  = draco_u8(buf);
	uint32_t       enc_verts  = draco_var32(buf);
	uint32_t       faces      = draco_var32(buf);
	uint8_t        seam_count = draco_u8(buf);
	uint32_t       symbols    = draco_var32(buf);
	uint32_t       split_syms = draco_var32(buf);
	if (buf->overrun) return draco_result_corrupt;
	if (traversal != draco_traversal_standard && traversal != draco_traversal_valence) return draco_result_unsupported;
	if (faces > ref_dec->max_faces || seam_count >= DRACO_MAX_GROUPS)                  return draco_result_too_large;
	if ((uint64_t)enc_verts + split_syms > DRACO_MAX_VERTICES)                         return draco_result_too_large;
	// S symbols merge vertices away, one each, and there are never more than faces
	if ((uint64_t)enc_verts + split_syms > (uint64_t)ref_dec->max_points + faces)      return draco_result_too_large;
	if (symbols > faces)                                                               return draco_result_corrupt;

	_draco_eb_t eb = {
		.dec          = ref_dec,
		.corner_count = (int32_t)faces * 3,
		.last_vert    = -1,
		.stack_cap    = (int32_t)symbols + 1,
	};
	ref_dec->face_count = (int32_t)faces;
	ref_dec->vert_count = (int32_t)(enc_verts + split_syms);

	// What the attribute section needs comes first, so the rest can be rewound
	int32_t corner_count = eb.corner_count;
	int32_t vert_count   = ref_dec->vert_count;
	ref_dec->corner_vert = draco_alloc(arena, sizeof(int32_t) * (size_t)corner_count);
	ref_dec->opposite    = draco_alloc(arena, sizeof(int32_t) * (size_t)corner_count);
	ref_dec->vert_corner = draco_alloc(arena, sizeof(int32_t) * (size_t)vert_count);
	ref_dec->vert_hole   = draco_alloc(arena, (size_t)vert_count);
	ref_dec->merged      = draco_alloc(arena, sizeof(int32_t) * (size_t)eb.stack_cap);
	if (arena->failed) return draco_result_out_of_memory;
	draco_mark_t scratch = draco_arena_mark(arena);

	draco_result_ result = _eb_splits_read(buf, arena, symbols, &eb);
	if (result != draco_result_success) return result;

	_draco_eb_source_t source = { .valence = traversal == draco_traversal_valence, .context = -1 };
	if (!source.valence) {
		uint64_t       bytes = draco_var(buf);
		const uint8_t* data  = draco_take(buf, bytes);
		source.bits = (draco_bits_t){ .data = data, .bytes = (size_t)bytes };
	}
	uint8_t        start_prob  = draco_u8(buf);
	uint32_t       start_bytes = draco_var32(buf);
	const uint8_t* start_data  = draco_take(buf, start_bytes);

	ref_dec->seam_stream_count = seam_count;
	for (int32_t i = 0; i < seam_count; i++) {
		ref_dec->seam_prob [i] = draco_u8(buf);
		ref_dec->seam_bytes[i] = draco_var32(buf);
		ref_dec->seam_data [i] = draco_take(buf, ref_dec->seam_bytes[i]);
	}
	if (buf->overrun) return draco_result_corrupt;

	if (source.valence) {
		result = _eb_contexts_read(buf, arena, symbols, &source);
		if (result != draco_result_success) return result;
		eb.valence = draco_alloc_zero(arena, sizeof(int32_t) * (size_t)vert_count);
	}
	eb.alias = draco_alloc(arena, sizeof(int32_t) * (size_t)vert_count);
	eb.stack = draco_alloc(arena, sizeof(int32_t) * (size_t)eb.stack_cap);
	if (arena->failed) return draco_result_out_of_memory;
	memset(ref_dec->opposite,    0xFF, sizeof(int32_t) * (size_t)corner_count);
	memset(ref_dec->vert_corner, 0xFF, sizeof(int32_t) * (size_t)vert_count);
	memset(ref_dec->vert_hole,   1,    (size_t)vert_count);
	for (int32_t v = 0; v < vert_count; v++) eb.alias[v] = v;

	for (uint32_t i = 0; i < symbols; i++) {
		int32_t symbol = _eb_source_next(&source);
		int32_t active = symbol < 0 ? -1 : _eb_symbol(&eb, symbol, (int32_t)i, (int32_t)symbols);
		if (active < 0) return draco_result_corrupt;
		if (source.valence) {
			int32_t valence = eb.valence[active];
			source.context = (valence < 2 ? 2 : valence > 7 ? 7 : valence) - 2;
		}
	}
	if (source.bits.overrun) return draco_result_corrupt;

	if (!_eb_interior_faces(&eb, start_data, start_bytes, start_prob)) return draco_result_corrupt;
	if (eb.face_count != (int32_t)faces)                               return draco_result_corrupt;

	for (int32_t c = 0; c < corner_count; c++)
		ref_dec->corner_vert[c] = _eb_find(eb.alias, ref_dec->corner_vert[c]);
	draco_arena_rewind(arena, scratch);
	return draco_result_success;
}
