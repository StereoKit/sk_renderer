// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Bitstream primitives: varints, bits, rANS and its symbol tables, and the
// arena everything else allocates from.

#include "draco_internal.h"

#include <stdlib.h>

uint64_t draco_var(draco_buf_t* ref_buf) {
	uint64_t value = 0;
	for (int32_t shift = 0; shift < 64; shift += 7) {
		uint8_t in = draco_u8(ref_buf);
		value |= (uint64_t)(in & 0x7F) << shift;
		if ((in & 0x80) == 0) return value;
	}
	ref_buf->overrun = true;
	return 0;
}

uint32_t draco_var32(draco_buf_t* ref_buf) {
	uint64_t value = draco_var(ref_buf);
	if (value > UINT32_MAX) { ref_buf->overrun = true; return 0; }
	return (uint32_t)value;
}

const uint8_t* draco_take(draco_buf_t* ref_buf, uint64_t bytes) {
	if (bytes > ref_buf->bytes - ref_buf->at) {
		ref_buf->overrun = true;
		ref_buf->at      = ref_buf->bytes;
		return NULL;
	}
	const uint8_t* result = ref_buf->data + ref_buf->at;
	ref_buf->at += (size_t)bytes;
	return result;
}

// Per slot, the owning symbol's probability with its first slot in the high half: one load
// per symbol on the decode's dependency chain, and one constant fill per symbol to build.
typedef struct _draco_table_t {
	uint64_t* slots;
	uint32_t* values;  // per slot, the owning symbol, off the dependency chain
	uint32_t  precision_bits;
	uint32_t  mask;    // a state's slot is state & mask
} _draco_table_t;

// Allocated from the arena, which the caller rewinds once the stream is read.
// Returned by value so the caller's copy stays in registers; no slots on failure.
PA_NOINLINE static _draco_table_t _draco_table_read(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t symbol_count, uint32_t precision_bits) {
	uint32_t       precision = 1u << precision_bits;
	uint64_t*      slots     = draco_alloc(ref_arena, sizeof(uint64_t) * (size_t)precision);
	uint32_t*      values    = draco_alloc(ref_arena, sizeof(uint32_t) * (size_t)precision);
	_draco_table_t none      = {0};
	if (!slots || !values) return none;

	uint32_t cum = 0;
	for (uint64_t i = 0; i < symbol_count && !ref_buf->overrun; i++) {
		uint8_t  first = draco_u8(ref_buf);
		uint32_t token = first & 3;
		if (token == 3) {
			i += first >> 2; // a run of zero probability symbols
			continue;
		}
		uint32_t prob = first >> 2;
		for (uint32_t j = 0; j < token; j++)
			prob |= (uint32_t)draco_u8(ref_buf) << (8 * (j + 1) - 2);
		if (prob > precision - cum) { ref_buf->overrun = true; break; }

		// A symbol can own most of a million slots, and small meshes fill a table per stream
		pa_fill_u64(slots + cum, (uint64_t)prob | (uint64_t)cum << 32, prob);
		pa_fill_u32(values + cum, (uint32_t)i, prob);
		cum += prob;
	}
	if (cum != precision || ref_buf->overrun) return none;
	return (_draco_table_t){ .slots = slots, .values = values, .precision_bits = precision_bits, .mask = precision - 1 };
}

static inline uint32_t _draco_ans_symbol(draco_ans_t* ref_ans, uint32_t l_base, const _draco_table_t* table) {
	// Refilling is a coin flip, so it's a select rather than a branch. Only the
	// rare second byte loops.
	uint32_t state = ref_ans->state;
	size_t   at    = ref_ans->at;
	while (at > 0) {
		uint32_t refilled = state * 256 + ref_ans->buf[at - 1];
		bool     refill   = state < l_base;
		at   -= refill;
		state = pa_select_u32(refill, refilled, state);
		if (state >= l_base) break;
	}
	ref_ans->at = at;
	uint32_t rem  = state & table->mask;
	uint64_t slot = table->slots[rem];
	ref_ans->state = (state >> table->precision_bits) * (uint32_t)slot + rem - (uint32_t)(slot >> 32);
	return table->values[rem];
}

// Each group of `components` values shares one rANS coded bit length, and the
// values themselves follow the rANS data as raw bits
static bool _draco_symbols_tagged(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t count, uint32_t components, uint32_t* out_values) {
	if (components == 0 || count % components != 0) return false;

	uint32_t       symbol_count = draco_var32(ref_buf);
	_draco_table_t table = _draco_table_read(ref_buf, ref_arena, symbol_count, 12);
	if (!table.slots) return false;

	uint64_t       size = draco_var(ref_buf);
	const uint8_t* data = draco_take(ref_buf, size);
	draco_ans_t    ans;
	bool           ok   = data && draco_ans_init(&ans, data, (size_t)size, 16384);

	draco_bits_t bits = draco_bits_begin(ref_buf);
	for (uint32_t i = 0; ok && i < count; i += components) {
		uint32_t bit_count = _draco_ans_symbol(&ans, 16384, &table);
		if (bit_count > 32) { ok = false; break; }
		for (uint32_t j = 0; j < components; j++)
			out_values[i + j] = draco_bits(&bits, (int32_t)bit_count);
	}
	draco_bits_end(ref_buf, &bits);
	return ok && !ref_buf->overrun;
}

static bool _draco_symbols_raw(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t count, uint32_t* out_values) {
	uint8_t  max_bits     = draco_u8(ref_buf);
	uint32_t symbol_count = draco_var32(ref_buf);
	uint32_t precision    = (3u * max_bits) / 2;
	if (precision > 20) precision = 20;
	if (precision < 12) precision = 12;
	uint32_t l_base = (1u << precision) * 4;

	_draco_table_t table = _draco_table_read(ref_buf, ref_arena, symbol_count, precision);
	if (!table.slots) return false;

	uint64_t       size = draco_var(ref_buf);
	const uint8_t* data = draco_take(ref_buf, size);
	draco_ans_t    ans;
	bool           ok   = data && draco_ans_init(&ans, data, (size_t)size, l_base);
	for (uint32_t i = 0; ok && i < count; i++)
		out_values[i] = _draco_ans_symbol(&ans, l_base, &table);
	return ok;
}

bool draco_symbols(draco_buf_t* ref_buf, draco_arena_t* ref_arena, uint32_t count, uint32_t components, uint32_t* out_values) {
	draco_mark_t scratch = draco_arena_mark(ref_arena);
	bool         ok      = false;
	switch (draco_u8(ref_buf)) {
	case 0: ok = _draco_symbols_tagged(ref_buf, ref_arena, count, components, out_values); break;
	case 1: ok = _draco_symbols_raw   (ref_buf, ref_arena, count, out_values);             break;
	}
	draco_arena_rewind(ref_arena, scratch);
	return ok;
}

///////////////////////////////////////////////////////////////////////////////

struct draco_chunk_t {
	draco_chunk_t* prev;
	size_t         capacity;
	size_t         used;
	size_t         pad_;      // keeps the data after this header 16 byte aligned
};

// Rewound chunks come back before new ones, already paged in
static draco_chunk_t* _draco_spare_take(draco_arena_t* ref_arena, size_t bytes) {
	for (draco_chunk_t** at = &ref_arena->spare; *at; at = &(*at)->prev) {
		draco_chunk_t* chunk = *at;
		if (chunk->capacity < bytes) continue;
		*at = chunk->prev;
		return chunk;
	}
	return NULL;
}

void* draco_alloc(draco_arena_t* ref_arena, size_t bytes) {
	bytes = (bytes + 15) & ~(size_t)15;
	draco_chunk_t* head = ref_arena->head;
	if (!head || head->capacity - head->used < bytes) {
		draco_chunk_t* chunk = _draco_spare_take(ref_arena, bytes);
		if (!chunk) {
			// Big arrays get a chunk of their own rather than growing every later one
			size_t capacity = head ? head->capacity * 2 : (size_t)64 * 1024;
			if (capacity > (size_t)16 << 20) capacity = (size_t)16 << 20;
			if (capacity < bytes)            capacity = bytes;
			chunk = malloc(sizeof(draco_chunk_t) + capacity);
			if (!chunk) {
				ref_arena->failed = true;
				return NULL;
			}
			chunk->capacity = capacity;
		}
		chunk->prev     = head;
		chunk->used     = 0;
		ref_arena->head = head = chunk;
	}
	uint8_t* result = (uint8_t*)(head + 1) + head->used;
	head->used += bytes;
	return result;
}

draco_mark_t draco_arena_mark(const draco_arena_t* arena) {
	return (draco_mark_t){ .chunk = arena->head, .used = arena->head ? arena->head->used : 0 };
}

void draco_arena_rewind(draco_arena_t* ref_arena, draco_mark_t mark) {
	while (ref_arena->head != mark.chunk) {
		draco_chunk_t* chunk = ref_arena->head;
		ref_arena->head  = chunk->prev;
		chunk->prev      = ref_arena->spare;
		ref_arena->spare = chunk;
	}
	if (ref_arena->head) ref_arena->head->used = mark.used;
}

void* draco_alloc_zero(draco_arena_t* ref_arena, size_t bytes) {
	void* result = draco_alloc(ref_arena, bytes);
	if (result) memset(result, 0, bytes);
	return result;
}

void draco_arena_free(draco_arena_t* ref_arena) {
	draco_chunk_t* lists[2] = { ref_arena->head, ref_arena->spare };
	for (int32_t i = 0; i < 2; i++) {
		for (draco_chunk_t* chunk = lists[i]; chunk;) {
			draco_chunk_t* prev = chunk->prev;
			free(chunk);
			chunk = prev;
		}
	}
	*ref_arena = (draco_arena_t){0};
}
