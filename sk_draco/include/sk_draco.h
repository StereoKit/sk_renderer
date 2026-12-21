// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// sk_draco - a Draco mesh decoder in C11.
//
// Scope is glTF's KHR_draco_mesh_compression: triangle meshes in bitstream
// version 2.2, sequential or Edgebreaker connectivity, and the attribute
// prediction schemes that version defines. Point clouds, older bitstreams and
// encoding stay out. Written from the Draco bitstream specification.
//
//   draco_mesh_t mesh;
//   if (draco_decode(bytes, size, &mesh) != draco_result_success) return;
//   const draco_attr_t* pos = draco_find_attr(&mesh, unique_id);
//   ...
//   draco_mesh_free(&mesh);

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#if defined(_WIN32) || defined(_WIN64)
	#ifdef DRACO_BUILD_SHARED
		#define DRACO_API __declspec(dllexport)
	#else
		#define DRACO_API
	#endif
#elif defined(__GNUC__) || defined(__clang__)
	#define DRACO_API __attribute__((visibility("default")))
#else
	#define DRACO_API
#endif

// Keeps draco_mesh_t a fixed size POD. glTF primitives rarely carry more than six.
#define DRACO_MAX_ATTRS 16

// Every per-corner array is sized from the header before any of it is checked,
// so these bound what a small hostile file can make us allocate: about 2 GB at
// the limit. Callers that know the expected counts pass them as draco_limits_t.
#define DRACO_MAX_FACES    (1 << 24)
#define DRACO_MAX_VERTICES (1 << 24)

///////////////////////////////////////////////////////////////////////////////

typedef enum draco_result_ {
	draco_result_success = 0,
	draco_result_not_draco,      // bad identifier
	draco_result_corrupt,        // truncated or inconsistent data
	draco_result_unsupported,    // valid Draco, but a feature we don't decode
	draco_result_too_large,      // over DRACO_MAX_FACES, DRACO_MAX_VERTICES or DRACO_MAX_ATTRS
	draco_result_out_of_memory,
} draco_result_;

typedef enum draco_attr_type_ {
	draco_attr_type_position = 0,
	draco_attr_type_normal,
	draco_attr_type_color,
	draco_attr_type_texcoord,
	draco_attr_type_generic,
} draco_attr_type_;

// The attribute's type before encoding, numbered as the bitstream stores it
typedef enum draco_data_type_ {
	draco_data_type_invalid = 0,
	draco_data_type_i8,
	draco_data_type_u8,
	draco_data_type_i16,
	draco_data_type_u16,
	draco_data_type_i32,
	draco_data_type_u32,
	draco_data_type_i64,
	draco_data_type_u64,
	draco_data_type_f32,
	draco_data_type_f64,
	draco_data_type_bool,
} draco_data_type_;

typedef struct draco_attr_t {
	uint32_t          unique_id;   // what KHR_draco_mesh_compression's attribute map names
	draco_attr_type_  type;
	draco_data_type_  data_type;
	int32_t           components;
	bool              normalized;
	bool              integer;     // data holds int32_t values, otherwise float
	void*             data;        // point_count * components, tightly packed
} draco_attr_t;

// Everything points into `memory`, one allocation that draco_mesh_free releases
typedef struct draco_mesh_t {
	uint32_t*    indices;          // face_count * 3
	uint32_t     face_count;
	uint32_t     point_count;
	int32_t      attr_count;
	draco_attr_t attrs[DRACO_MAX_ATTRS];
	void*        memory;
} draco_mesh_t;

///////////////////////////////////////////////////////////////////////////////

DRACO_API const char* draco_result_str(draco_result_ result);

// Decodes a whole mesh. On failure out_mesh is zeroed and owns nothing.
DRACO_API draco_result_ draco_decode   (const void* data, size_t bytes, draco_mesh_t* out_mesh);
DRACO_API void          draco_mesh_free(draco_mesh_t* ref_mesh);

// Decoding a large mesh uses a few hundred bytes of scratch per triangle, and
// faulting that in fresh is a fifth of the time. Decoding many meshes through
// one draco_scratch_t (zero it first) reuses what earlier ones touched, and
// holds on to the largest one's worth until draco_scratch_free.
typedef struct draco_scratch_t {
	void* chunks;
} draco_scratch_t;

// Lower caps on what a file may claim, checked before anything is allocated.
// glTF's accessor counts are a good source. Zero uses the DRACO_MAX_ default.
typedef struct draco_limits_t {
	uint32_t max_faces;
	uint32_t max_points;
} draco_limits_t;

DRACO_API draco_result_ draco_decode_with (draco_scratch_t* ref_scratch, const void* data, size_t bytes, const draco_limits_t* opt_limits, draco_mesh_t* out_mesh);
DRACO_API void          draco_scratch_free(draco_scratch_t* ref_scratch);

// NULL when the mesh has no attribute with that id
DRACO_API const draco_attr_t* draco_find_attr(const draco_mesh_t* mesh, uint32_t unique_id);

#ifdef __cplusplus
}
#endif
