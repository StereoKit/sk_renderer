// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Mutation fuzzing from a seed corpus: byte flips, overwrites and truncations
// of real files, which reach far deeper than random bytes would. Nothing is
// checked but survival, so run it under ASan and UBSan. One scratch serves
// every decode, so stale memory from the last one is what each next one sees.
// Usage: draco_fuzz <folder of .drc> [mutations per file]

#include <sk_draco.h>

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static uint32_t rng(void) {
	rng_state ^= rng_state << 13;
	rng_state ^= rng_state >> 7;
	rng_state ^= rng_state << 17;
	return (uint32_t)(rng_state >> 16);
}

static void mutate(uint8_t* ref_data, size_t* ref_size) {
	size_t size = *ref_size;
	if (size == 0) return;
	switch (rng() % 4) {
	case 0: // a few flipped bits
		for (uint32_t i = 0, n = 1 + rng() % 4; i < n; i++) ref_data[rng() % size] ^= (uint8_t)(1u << (rng() % 8));
		break;
	case 1: // a few random bytes, past the header so they reach deeper
		for (uint32_t i = 0, n = 1 + rng() % 8; i < n; i++) ref_data[11 + rng() % (size > 11 ? size - 11 : 1) % size] = (uint8_t)rng();
		break;
	case 2: // a run of one value, as zeroed or 0xFF filled damage looks
		{
			size_t at  = rng() % size;
			size_t len = 1 + rng() % 32;
			if (at + len > size) len = size - at;
			memset(ref_data + at, (rng() & 1) ? 0xFF : 0, len);
		}
		break;
	default: // truncated
		*ref_size = rng() % size;
		break;
	}
}

int main(int argc, char** argv) {
	if (argc < 2) { fprintf(stderr, "usage: draco_fuzz <folder> [mutations per file]\n"); return 2; }
	int32_t rounds = argc > 2 ? atoi(argv[2]) : 200;

	DIR* dir = opendir(argv[1]);
	if (!dir) { fprintf(stderr, "can't open %s\n", argv[1]); return 2; }

	int64_t         counts[draco_result_out_of_memory + 1] = {0};
	draco_scratch_t scratch = {0};
	int32_t         files   = 0;
	for (struct dirent* e; (e = readdir(dir));) {
		size_t len = strlen(e->d_name);
		if (len < 5 || strcmp(e->d_name + len - 4, ".drc") != 0) continue;

		char path[4096];
		snprintf(path, sizeof(path), "%s/%s", argv[1], e->d_name);
		FILE* f = fopen(path, "rb");
		if (!f) continue;
		fseek(f, 0, SEEK_END);
		size_t size = (size_t)ftell(f);
		fseek(f, 0, SEEK_SET);
		uint8_t* original = malloc(size);
		uint8_t* copy     = malloc(size);
		size_t   got      = fread(original, 1, size, f);
		fclose(f);
		files++;

		for (int32_t r = 0; r < rounds; r++) {
			size_t copy_size = got;
			memcpy(copy, original, got);
			mutate(copy, &copy_size);
			draco_mesh_t  mesh;
			draco_result_ result = draco_decode_with(&scratch, copy, copy_size, NULL, &mesh);
			counts[result]++;
			draco_mesh_free(&mesh);
		}
		free(original);
		free(copy);
	}
	closedir(dir);
	draco_scratch_free(&scratch);

	printf("%d files x %d mutations:", files, rounds);
	for (int32_t i = 0; i <= draco_result_out_of_memory; i++)
		printf(" %s %lld,", draco_result_str((draco_result_)i), (long long)counts[i]);
	printf("\n");
	return 0;
}
