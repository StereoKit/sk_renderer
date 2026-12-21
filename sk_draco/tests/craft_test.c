// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Hand built hostile files, each aimed at one defense. No corpus needed.
//
// Usage: draco_craft

#include <sk_draco.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct craft_t {
	uint8_t* data;
	size_t   size;
	size_t   capacity;
	uint32_t bit;      // bits used in the last byte, 8 when a new one is needed
} craft_t;

static void put(craft_t* ref_c, uint8_t value) {
	if (ref_c->size == ref_c->capacity) {
		ref_c->capacity = ref_c->capacity ? ref_c->capacity * 2 : 256;
		ref_c->data     = realloc(ref_c->data, ref_c->capacity);
	}
	ref_c->data[ref_c->size++] = value;
	ref_c->bit = 8;
}

static void put_var(craft_t* ref_c, uint64_t value) {
	do {
		uint8_t b = value & 0x7F;
		value >>= 7;
		put(ref_c, value ? (b | 0x80) : b);
	} while (value);
}

static void put_bits(craft_t* ref_c, uint32_t value, uint32_t count) {
	for (uint32_t i = 0; i < count; i++) {
		if (ref_c->size == 0 || ref_c->bit == 8) { put(ref_c, 0); ref_c->bit = 0; }
		if ((value >> i) & 1) ref_c->data[ref_c->size - 1] |= (uint8_t)(1u << ref_c->bit);
		ref_c->bit++;
	}
}

static void put_header(craft_t* ref_c, uint8_t method) {
	const uint8_t header[] = { 'D','R','A','C','O', 2, 2, 1, method, 0, 0 };
	for (size_t i = 0; i < sizeof(header); i++) put(ref_c, header[i]);
}

// k E symbols then k - 1 S symbols, with a split event on every E that no S
// ever claims: every S used to scan every pending split.
static craft_t make_splits(uint32_t k) {
	craft_t  c = {0};
	uint32_t n = 2 * k - 1;
	put_header(&c, 1);
	put(&c, 0); put_var(&c, 3ull * k); put_var(&c, n); put(&c, 0); put_var(&c, n); put_var(&c, 0);

	put_var(&c, k);
	uint32_t last = 0;
	for (uint32_t i = 0; i < k; i++) {
		uint32_t source = n - k + i;
		put_var(&c, source - last);
		put_var(&c, 0);
		last = source;
	}
	for (uint32_t i = 0; i < k; i++) put_bits(&c, 0, 1);

	craft_t symbols = {0};
	for (uint32_t i = 0; i < k;     i++) { put_bits(&symbols, 1, 1); put_bits(&symbols, 3, 2); }
	for (uint32_t i = 0; i < k - 1; i++) { put_bits(&symbols, 1, 1); put_bits(&symbols, 0, 2); }
	put_var(&c, symbols.size);
	for (size_t i = 0; i < symbols.size; i++) put(&c, symbols.data[i]);
	free(symbols.data);

	put(&c, 128); put_var(&c, 1); put(&c, 0);
	return c;
}

// A few bytes that claim the most faces and points the format allows
static craft_t make_huge(uint8_t method) {
	craft_t c = {0};
	put_header(&c, method);
	if (method == 1) {
		put(&c, 2); put_var(&c, DRACO_MAX_VERTICES - 1); put_var(&c, DRACO_MAX_FACES); put(&c, 0);
		put_var(&c, DRACO_MAX_FACES); put_var(&c, 0); put_var(&c, 0);
	} else {
		put_var(&c, DRACO_MAX_FACES); put_var(&c, DRACO_MAX_VERTICES - 1); put(&c, 1);
	}
	for (int32_t i = 0; i < 64; i++) put(&c, 0);
	return c;
}

static double now_s(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + t.tv_nsec / 1e9;
}

static int32_t failures = 0;
static void check(bool ok, const char* what) {
	printf("%s %s\n", ok ? "ok  " : "FAIL", what);
	if (!ok) failures++;
}

int main(void) {
	draco_mesh_t mesh;

	craft_t splits = make_splits(100000);
	double  start  = now_s();
	draco_decode(splits.data, splits.size, &mesh);
	draco_mesh_free(&mesh);
	check(now_s() - start < 0.5, "100k unclaimed split events decode in linear time");
	free(splits.data);

	const draco_limits_t small = { .max_faces = 1000, .max_points = 1000 };
	for (uint8_t method = 0; method <= 1; method++) {
		craft_t huge = make_huge(method);
		draco_scratch_t scratch = {0};
		draco_result_   result  = draco_decode_with(&scratch, huge.data, huge.size, &small, &mesh);
		draco_mesh_free(&mesh);
		check(result == draco_result_too_large && scratch.chunks == NULL, method == 0
			? "limits reject a sequential header before allocating"
			: "limits reject an Edgebreaker header before allocating");
		draco_scratch_free(&scratch);
		free(huge.data);
	}

	printf("%d failed\n", failures);
	return failures ? 1 : 0;
}
