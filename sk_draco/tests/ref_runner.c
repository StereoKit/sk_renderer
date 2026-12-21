// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Decodes every .drc in a folder and compares it against the reference
// decoder's .ply beside it: point and face counts, indices, positions,
// normals, and per corner texcoords. Usage: draco_ref <folder> [-v]

#include <sk_draco.h>

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct ply_t {
	int32_t  vert_count;
	int32_t  face_count;
	int32_t  vert_props;   // properties per vertex, read as floats
	int32_t  vert_bytes;
	int8_t   prop_bytes[16];
	int32_t  pos_at;       // property index of x, -1 if absent
	int32_t  norm_at;
	int32_t  color_at;
	float*   verts;
	uint32_t* indices;
	float*   texcoords;    // 6 per face, NULL if absent
} ply_t;

static uint8_t* file_read(const char* path, size_t* out_size) {
	FILE* f = fopen(path, "rb");
	if (!f) return NULL;
	fseek(f, 0, SEEK_END);
	long size = ftell(f);
	fseek(f, 0, SEEK_SET);
	uint8_t* data = malloc(size > 0 ? (size_t)size : 1);
	*out_size = fread(data, 1, (size_t)size, f);
	fclose(f);
	return data;
}

// Just enough PLY for what draco_decoder writes: float vertex properties, and
// faces as a uchar counted int list, optionally with a float texcoord list
static bool ply_read(const char* path, ply_t* out_ply) {
	*out_ply = (ply_t){ .pos_at = -1, .norm_at = -1, .color_at = -1 };
	size_t   size = 0;
	uint8_t* data = file_read(path, &size);
	if (!data) return false;
	char* end = strstr((char*)data, "end_header\n");
	if (!end) { free(data); return false; }
	*end = 0;

	bool  in_verts = false, has_uv = false;
	char* save     = NULL;
	for (char* line = strtok_r((char*)data, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
		if (sscanf(line, "element vertex %d", &out_ply->vert_count) == 1) { in_verts = true;  continue; }
		if (sscanf(line, "element face %d",   &out_ply->face_count) == 1) { in_verts = false; continue; }
		bool is_float = strncmp(line, "property float ", 15) == 0;
		bool is_uchar = strncmp(line, "property uchar ", 15) == 0;
		if (in_verts && (is_float || is_uchar) && out_ply->vert_props < 16) {
			if (strcmp(line + 15, "x")   == 0) out_ply->pos_at   = out_ply->vert_props;
			if (strcmp(line + 15, "nx")  == 0) out_ply->norm_at  = out_ply->vert_props;
			if (strcmp(line + 15, "red") == 0) out_ply->color_at = out_ply->vert_props;
			out_ply->prop_bytes[out_ply->vert_props++] = is_float ? 4 : 1;
			out_ply->vert_bytes += is_float ? 4 : 1;
		}
		if (strstr(line, "texcoord")) has_uv = true;
	}

	const uint8_t* at = (const uint8_t*)end + 11;
	out_ply->verts   = malloc(sizeof(float) * (size_t)out_ply->vert_count * out_ply->vert_props + 1);
	out_ply->indices = malloc(sizeof(uint32_t) * (size_t)out_ply->face_count * 3 + 1);
	if (has_uv) out_ply->texcoords = malloc(sizeof(float) * (size_t)out_ply->face_count * 6 + 1);
	for (int32_t v = 0; v < out_ply->vert_count; v++) {
		for (int32_t k = 0; k < out_ply->vert_props; k++) {
			float* dst = &out_ply->verts[(size_t)v * out_ply->vert_props + k];
			if (out_ply->prop_bytes[k] == 4) memcpy(dst, at, 4);
			else                             *dst = *at;
			at += out_ply->prop_bytes[k];
		}
	}
	for (int32_t f = 0; f < out_ply->face_count; f++) {
		at++; // count, always 3
		memcpy(&out_ply->indices[f * 3], at, 12); at += 12;
		if (has_uv) { at++; memcpy(&out_ply->texcoords[f * 6], at, 24); at += 24; }
	}
	free(data);
	return true;
}

static const draco_attr_t* attr_of(const draco_mesh_t* mesh, draco_attr_type_ type) {
	for (int32_t i = 0; i < mesh->attr_count; i++)
		if (mesh->attrs[i].type == type) return &mesh->attrs[i];
	return NULL;
}

static bool near(float a, float b, float tolerance) {
	return fabsf(a - b) <= tolerance * fmaxf(1.0f, fabsf(b));
}

// Returns a description of the first difference, or NULL on a match
static const char* compare(const draco_mesh_t* mesh, const ply_t* ply, char* out_detail, size_t detail_size) {
	if ((int32_t)mesh->point_count != ply->vert_count) { snprintf(out_detail, detail_size, "points %u vs %d", mesh->point_count, ply->vert_count); return out_detail; }
	if ((int32_t)mesh->face_count  != ply->face_count) { snprintf(out_detail, detail_size, "faces %u vs %d",  mesh->face_count,  ply->face_count); return out_detail; }
	for (uint32_t i = 0; i < mesh->face_count * 3; i++)
		if (mesh->indices[i] != ply->indices[i]) { snprintf(out_detail, detail_size, "index %u: %u vs %u", i, mesh->indices[i], ply->indices[i]); return out_detail; }

	const draco_attr_t* pos  = attr_of(mesh, draco_attr_type_position);
	const draco_attr_t* norm = attr_of(mesh, draco_attr_type_normal);
	const draco_attr_t* uv    = attr_of(mesh, draco_attr_type_texcoord);
	const draco_attr_t* color = attr_of(mesh, draco_attr_type_color);
	for (int32_t v = 0; v < ply->vert_count; v++) {
		const float* ref = &ply->verts[(size_t)v * ply->vert_props];
		for (int32_t k = 0; k < 3 && pos && ply->pos_at >= 0; k++) {
			float ours = ((const float*)pos->data)[v * 3 + k];
			if (ours != ref[ply->pos_at + k]) { snprintf(out_detail, detail_size, "position %d.%d: %.9g vs %.9g", v, k, ours, ref[ply->pos_at + k]); return out_detail; }
		}
		for (int32_t k = 0; k < 3 && color && ply->color_at >= 0; k++) {
			float ours = color->integer ? (float)((const int32_t*)color->data)[v * color->components + k]
			                            : ((const float*)color->data)[v * color->components + k] * 255.0f;
			if (fabsf(ours - ref[ply->color_at + k]) > 0.5f) { snprintf(out_detail, detail_size, "color %d.%d: %.9g vs %.9g", v, k, ours, ref[ply->color_at + k]); return out_detail; }
		}
		for (int32_t k = 0; k < 3 && norm && ply->norm_at >= 0; k++) {
			float ours = ((const float*)norm->data)[v * 3 + k];
			if (!near(ours, ref[ply->norm_at + k], 1e-6f)) { snprintf(out_detail, detail_size, "normal %d.%d: %.9g vs %.9g", v, k, ours, ref[ply->norm_at + k]); return out_detail; }
		}
	}
	if (uv && ply->texcoords) {
		for (uint32_t i = 0; i < mesh->face_count * 3; i++) {
			for (int32_t k = 0; k < 2; k++) {
				float ours = ((const float*)uv->data)[mesh->indices[i] * 2 + k];
				if (ours != ply->texcoords[i * 2 + k]) { snprintf(out_detail, detail_size, "texcoord corner %u.%d: %.9g vs %.9g", i, k, ours, ply->texcoords[i * 2 + k]); return out_detail; }
			}
		}
	}
	return NULL;
}

// A glTF loader caps with the mesh's real counts, which must never reject it
static bool exact_limits_ok(const uint8_t* data, size_t size, const draco_mesh_t* mesh) {
	draco_scratch_t scratch = {0};
	draco_limits_t  limits  = { .max_faces = mesh->face_count, .max_points = mesh->point_count };
	draco_mesh_t    again;
	draco_result_   result  = draco_decode_with(&scratch, data, size, &limits, &again);
	draco_mesh_free(&again);
	draco_scratch_free(&scratch);
	return result == draco_result_success;
}

static double now_ms(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int name_cmp(const void* a, const void* b) {
	return strcmp(*(char* const*)a, *(char* const*)b);
}

int main(int argc, char** argv) {
	if (argc < 2) { fprintf(stderr, "usage: draco_ref <folder> [-v]\n"); return 2; }
	bool verbose = argc > 2 && strcmp(argv[2], "-v") == 0;

	DIR* dir = opendir(argv[1]);
	if (!dir) { fprintf(stderr, "can't open %s\n", argv[1]); return 2; }
	char**  names = NULL;
	int32_t count = 0;
	for (struct dirent* e; (e = readdir(dir));) {
		size_t len = strlen(e->d_name);
		if (len < 5 || strcmp(e->d_name + len - 4, ".drc") != 0) continue;
		names = realloc(names, sizeof(char*) * (size_t)(count + 1));
		names[count++] = strdup(e->d_name);
	}
	closedir(dir);
	qsort(names, (size_t)count, sizeof(char*), name_cmp);

	int32_t passed = 0, failed = 0;
	double  total_ms = 0;
	size_t  total_bytes = 0;
	for (int32_t i = 0; i < count; i++) {
		char path[4096], ply_path[4096], detail[256];
		snprintf(path,     sizeof(path),     "%s/%s", argv[1], names[i]);
		snprintf(ply_path, sizeof(ply_path), "%.*s.ply", (int)(strlen(path) - 4), path);

		size_t   size = 0;
		uint8_t* data = file_read(path, &size);
		draco_mesh_t  mesh;
		double        start  = now_ms();
		draco_result_ result = draco_decode(data, size, &mesh);
		total_ms    += now_ms() - start;
		total_bytes += size;

		const char* problem = NULL;
		ply_t       ply;
		if (result != draco_result_success)  problem = draco_result_str(result);
		else if (!ply_read(ply_path, &ply))  problem = "no reference .ply";
		else if (!exact_limits_ok(data, size, &mesh)) problem = "rejected by limits of its own size";
		else {
			problem = compare(&mesh, &ply, detail, sizeof(detail));
			free(ply.verts); free(ply.indices); free(ply.texcoords);
		}
		if (problem) { failed++; printf("FAIL %s: %s\n", names[i], problem); }
		else         { passed++; if (verbose) printf("ok   %s\n", names[i]); }
		draco_mesh_free(&mesh);
		free(data);
		free(names[i]);
	}
	free(names);
	printf("%d passed, %d failed, %.1f ms decoding %.1f MB\n", passed, failed, total_ms, total_bytes / 1e6);
	return failed ? 1 : 0;
}
