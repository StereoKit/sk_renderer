// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Attribute values: entropy decoded corrections, then each prediction scheme
// rebuilding the quantized integers in encoding order. Intermediate math is
// 64 bit, wrapping where corrupt positions could still overflow it, and
// narrows where the format's own integers would.

#include "draco_internal.h"

#include <math.h>
#include <stdlib.h>

static inline int64_t _abs64(int64_t v) { return v < 0 ? -v : v; }

// Geometry sums that corrupt positions can push past 64 bits wrap instead
static inline int64_t _wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t _wsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static inline int64_t _wmul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t _wabs(int64_t v)            { return v < 0 ? _wsub(0, v) : v; }
static inline int64_t _wdiv(int64_t a, int64_t b) { return b == -1 ? _wsub(0, a) : a / b; } // b != 0

///////////////////////////////////////////////////////////////////////////////
// Transforms: how a prediction and a correction combine

// Masks rather than branches, since which side a value wraps to is data. The
// bounds and count are locals, as the stores could otherwise alias attr.
static void _wrap_apply(const draco_attrib_t* attr, const int32_t* pred, int32_t* ref_values) {
	int64_t min   = attr->wrap_min;
	int64_t max   = attr->wrap_max;
	int64_t range = max - min + 1;
	int32_t comps = attr->comps;
	for (int32_t k = 0; k < comps; k++) {
		int64_t p = pred[k] > max ? max : pred[k] < min ? min : pred[k];
		int64_t v = p + ref_values[k];
		ref_values[k] = (int32_t)(v + (range & -(int64_t)(v < min)) - (range & -(int64_t)(v > max)));
	}
}

typedef struct _draco_st_t {
	int64_t s, t;
} _draco_st_t;

// Reflects a point across the octahedron's diamond edge into the other half.
// By value, so the caller's point stays in registers around this rare call.
PA_NOINLINE static _draco_st_t _oct_invert_diamond(_draco_st_t p, int64_t center) {
	int64_t sign_s, sign_t;
	if      (p.s >= 0 && p.t >= 0) { sign_s =  1; sign_t =  1; }
	else if (p.s <= 0 && p.t <= 0) { sign_s = -1; sign_t = -1; }
	else { sign_s = p.s > 0 ? 1 : -1; sign_t = p.t > 0 ? 1 : -1; }

	int64_t corner_s = sign_s * center;
	int64_t corner_t = sign_t * center;
	int64_t s = 2 * p.s - corner_s;
	int64_t t = 2 * p.t - corner_t;
	if (sign_s * sign_t >= 0) { int64_t tmp = s; s = -t; t = -tmp; }
	else                      { int64_t tmp = s; s =  t; t =  tmp; }
	return (_draco_st_t){ (s + corner_s) / 2, (t + corner_t) / 2 };
}

static inline _draco_st_t _oct_rotate(_draco_st_t p, int32_t count) {
	switch (count) {
	case 1:  return (_draco_st_t){  p.t, -p.s };
	case 2:  return (_draco_st_t){ -p.s, -p.t };
	case 3:  return (_draco_st_t){ -p.t,  p.s };
	default: return p;
	}
}

static inline int64_t _oct_mod(int64_t x, int64_t center, int64_t quant) {
	return x > center ? x - quant : x < -center ? x + quant : x;
}

// Corrections are coded in a frame rotated so the prediction sits in the
// bottom left quadrant of the inner diamond
static void _oct_apply(int32_t center, int32_t quant, const int32_t* pred_in, int32_t* ref_values) {
	_draco_st_t pred       = { (int64_t)pred_in[0] - center, (int64_t)pred_in[1] - center };
	bool        in_diamond = _abs64(pred.s) + _abs64(pred.t) <= center;
	if (!in_diamond) pred = _oct_invert_diamond(pred, center);

	// Zero turns exactly when it's already in the bottom left
	int32_t rotation;
	if      (pred.s == 0) rotation = pred.t == 0 ? 0 : pred.t > 0 ? 3 : 1;
	else if (pred.s >  0) rotation = pred.t >= 0 ? 2 : 1;
	else                  rotation = pred.t <= 0 ? 0 : 3;
	pred = _oct_rotate(pred, rotation);

	_draco_st_t orig = {
		_oct_mod(pred.s + ref_values[0], center, quant),
		_oct_mod(pred.t + ref_values[1], center, quant),
	};
	orig = _oct_rotate(orig, (4 - rotation) & 3);
	if (!in_diamond) orig = _oct_invert_diamond(orig, center);
	ref_values[0] = (int32_t)(orig.s + center);
	ref_values[1] = (int32_t)(orig.t + center);
}

static void _transform_apply(const draco_attrib_t* attr, const int32_t* pred, int32_t* ref_values) {
	if (attr->transform == draco_transform_wrap) _wrap_apply(attr, pred, ref_values);
	else                                         _oct_apply (attr->oct_center, attr->oct_quant, pred, ref_values);
}

PA_NOINLINE static bool _transform_read(draco_buf_t* ref_buf, draco_attrib_t* ref_attr) {
	if (ref_attr->transform == draco_transform_wrap) {
		ref_attr->wrap_min = (int32_t)draco_u32(ref_buf);
		ref_attr->wrap_max = (int32_t)draco_u32(ref_buf);
		return ref_attr->wrap_min <= ref_attr->wrap_max;
	}
	if (ref_attr->transform == draco_transform_octahedron) {
		uint32_t max = draco_u32(ref_buf);
		draco_u32(ref_buf); // the center, which follows from max anyway
		if (max == 0 || max >= (1u << 30) || ref_attr->comps != 2) return false;
		int32_t bits = 0;
		while (max >> bits) bits++;
		ref_attr->oct_quant  = (1 << bits) - 1;
		ref_attr->oct_center = (ref_attr->oct_quant - 1) / 2;
		return true;
	}
	return false;
}

///////////////////////////////////////////////////////////////////////////////
// Mesh predictions

typedef struct _draco_pred_t {
	const draco_dec_t*   dec;
	const draco_group_t* group;
	const int32_t*       verts;       // group corner to vertex
	const int32_t*       cut;         // the group's opposites, cut at its seams
	draco_attrib_t*      attr;
	int32_t*             values;
	int32_t              comps;
	const int32_t*       positions;   // quantized, by entry of pos_entries
	const int32_t*       pos_entries; // per position vertex
} _draco_pred_t;

static inline int32_t _pred_entry(const _draco_pred_t* pred, int32_t c) {
	return pred->group->vert_entry[pred->verts[c]];
}

static inline const int32_t* _pred_position(const _draco_pred_t* pred, int32_t c) {
	return pred->positions + 3 * (size_t)pred->pos_entries[pred->dec->corner_vert[c]];
}

// The far corner of the neighboring face, mirrored across the shared edge
static bool _parallelogram(const _draco_pred_t* pred, int32_t entry, int32_t c, int32_t* out_pred) {
	int32_t opp = pred->cut[c];
	if (opp < 0) return false;
	int32_t e_opp  = _pred_entry(pred, opp);
	int32_t e_next = _pred_entry(pred, draco_next_ok(opp));
	int32_t e_prev = _pred_entry(pred, draco_prev_ok(opp));
	if (e_opp >= entry || e_next >= entry || e_prev >= entry) return false;

	// Unsigned, as it narrows to 32 bits anyway, and wrapping is what that does
	const uint32_t* v    = (const uint32_t*)pred->values;
	int32_t         n    = pred->comps;
	const uint32_t* next = v + (size_t)e_next * n;
	const uint32_t* prev = v + (size_t)e_prev * n;
	const uint32_t* far  = v + (size_t)e_opp  * n;
	for (int32_t k = 0; k < n; k++)
		out_pred[k] = (int32_t)(next[k] + prev[k] - far[k]);
	return true;
}

static void _predict_parallelogram(_draco_pred_t* ref_pred) {
	int32_t  n    = ref_pred->comps;
	int32_t  zero[DRACO_MAX_COMPONENTS] = {0};
	int32_t  guess[DRACO_MAX_COMPONENTS];
	_wrap_apply(ref_pred->attr, zero, ref_pred->values);
	for (int32_t e = 1; e < ref_pred->group->entry_count; e++) {
		int32_t* dst = ref_pred->values + e * n;
		if (_parallelogram(ref_pred, e, ref_pred->group->entry_corner[e], guess)) _wrap_apply(ref_pred->attr, guess,   dst);
		else                                                                        _wrap_apply(ref_pred->attr, dst - n, dst);
	}
}

typedef struct _draco_creases_t {
	uint8_t* flags[4];
	uint32_t count[4];
	uint32_t used [4];
} _draco_creases_t;

// Averages the parallelograms around the vertex, minus the ones the encoder
// flagged as crossing a crease
static bool _predict_multi(_draco_pred_t* ref_pred, _draco_creases_t* ref_creases) {
	const draco_dec_t* dec   = ref_pred->dec;
	int32_t            n     = ref_pred->comps;
	int32_t            limit = dec->face_count * 3;
	int32_t            zero[DRACO_MAX_COMPONENTS] = {0};
	int32_t            guesses[4][DRACO_MAX_COMPONENTS];
	_transform_apply(ref_pred->attr, zero, ref_pred->values);

	for (int32_t e = 1; e < ref_pred->group->entry_count; e++) {
		int32_t start = ref_pred->group->entry_corner[e];
		int32_t c     = start;
		int32_t found = 0;
		bool    left  = true;
		for (int32_t i = 0; c >= 0; i++) {
			if (i >= limit) return false;
			if (_parallelogram(ref_pred, e, c, guesses[found]) && ++found == 4) break;
			c = left ? draco_swing_left(ref_pred->cut, c) : draco_swing_right(ref_pred->cut, c);
			if (c == start) break;
			if (c < 0 && left) {
				left = false;
				c    = draco_swing_right(ref_pred->cut, start);
			}
		}

		int64_t sum[DRACO_MAX_COMPONENTS] = {0};
		int32_t used = 0;
		if (found > 0) {
			int32_t context = found - 1;
			for (int32_t i = 0; i < found; i++) {
				if (ref_creases->used[context] >= ref_creases->count[context]) return false;
				if (ref_creases->flags[context][ref_creases->used[context]++]) continue;
				used++;
				for (int32_t k = 0; k < n; k++) sum[k] += guesses[i][k];
			}
		}

		int32_t* dst = ref_pred->values + e * n;
		if (used == 0) {
			_transform_apply(ref_pred->attr, dst - n, dst);
		} else {
			int32_t guess[DRACO_MAX_COMPONENTS];
			for (int32_t k = 0; k < n; k++) guess[k] = (int32_t)(sum[k] / used);
			_transform_apply(ref_pred->attr, guess, dst);
		}
	}
	return true;
}

// floor(sqrt(n)), which the spec's Newton iteration always lands on. The
// double is within one of it, then nudged exact.
static uint64_t _isqrt(uint64_t number) {
	uint64_t root = (uint64_t)sqrt((double)number);
	if (root > 0xFFFFFFFFull) root = 0xFFFFFFFFull;
	while (root * root > number) root--;
	while (root < 0xFFFFFFFFull && (root + 1) * (root + 1) <= number) root++;
	return root;
}

// Projects the new vertex onto the opposite edge in 3D, then places the UV the
// same distance off that edge in UV space, on the side the encoder flagged
static bool _predict_texcoords(_draco_pred_t* ref_pred, const uint8_t* orientations, uint32_t orientation_count) {
	int32_t* values = ref_pred->values;
	for (int32_t e = 0; e < ref_pred->group->entry_count; e++) {
		int32_t  c      = ref_pred->group->entry_corner[e];
		int32_t  next_e = _pred_entry(ref_pred, draco_next_ok(c));
		int32_t  prev_e = _pred_entry(ref_pred, draco_prev_ok(c));
		int32_t  guess[2] = {0};
		bool     done   = false;

		if (prev_e < e && next_e < e) {
			const int32_t* n_uv = values + next_e * 2;
			const int32_t* p_uv = values + prev_e * 2;
			if (p_uv[0] == n_uv[0] && p_uv[1] == n_uv[1]) {
				guess[0] = p_uv[0];
				guess[1] = p_uv[1];
				done     = true;
			} else {
				const int32_t* tip  = _pred_position(ref_pred, c);
				const int32_t* next = _pred_position(ref_pred, draco_next_ok(c));
				const int32_t* prev = _pred_position(ref_pred, draco_prev_ok(c));
				int64_t pn[3], cn[3];
				int64_t pn_len2 = 0, cn_dot_pn = 0;
				for (int32_t k = 0; k < 3; k++) {
					pn[k]     = (int64_t)prev[k] - next[k];
					cn[k]     = (int64_t)tip [k] - next[k];
					pn_len2   = _wadd(pn_len2,   _wmul(pn[k], pn[k]));
					cn_dot_pn = _wadd(cn_dot_pn, _wmul(cn[k], pn[k]));
				}
				if (pn_len2 != 0) {
					int64_t pn_uv[2] = { (int64_t)p_uv[0] - n_uv[0], (int64_t)p_uv[1] - n_uv[1] };
					int64_t x_uv [2] = {
						_wadd(_wmul(pn_uv[0], cn_dot_pn), _wmul(n_uv[0], pn_len2)),
						_wadd(_wmul(pn_uv[1], cn_dot_pn), _wmul(n_uv[1], pn_len2)),
					};
					int64_t cx_len2 = 0;
					for (int32_t k = 0; k < 3; k++) {
						int64_t cx = _wsub(tip[k], _wadd(next[k], _wdiv(_wmul(pn[k], cn_dot_pn), pn_len2)));
						cx_len2 = _wadd(cx_len2, _wmul(cx, cx));
					}
					int64_t scale    = (int64_t)_isqrt((uint64_t)cx_len2 * (uint64_t)pn_len2);
					int64_t cx_uv[2] = { _wmul(pn_uv[1], scale), _wmul(-pn_uv[0], scale) };
					if (orientation_count == 0) return false;
					bool    flip     = orientations[--orientation_count];
					for (int32_t k = 0; k < 2; k++)
						guess[k] = (int32_t)_wdiv(flip ? _wadd(x_uv[k], cx_uv[k]) : _wsub(x_uv[k], cx_uv[k]), pn_len2);
					done = true;
				}
			}
		}
		if (!done) {
			const int32_t* src = next_e < e ? values + next_e * 2 : e > 0 ? values + (e - 1) * 2 : NULL;
			if (src) { guess[0] = src[0]; guess[1] = src[1]; }
		}
		_wrap_apply(ref_pred->attr, guess, values + e * 2);
	}
	return true;
}

// Each face's (b - a) x (c - a). Every corner's (next - it) x (prev - it) is
// the same vector, exactly, even wrapped, so fans sum these instead
static int64_t* _face_normals(draco_dec_t* ref_dec, const _draco_pred_t* pred) {
	int32_t  faces  = ref_dec->face_count;
	int64_t* normal = draco_alloc(&ref_dec->arena, sizeof(int64_t) * 3 * (size_t)faces);
	if (!normal) return NULL;
	for (int32_t f = 0; f < faces; f++) {
		const int32_t* a = _pred_position(pred, f * 3);
		const int32_t* b = _pred_position(pred, f * 3 + 1);
		const int32_t* c = _pred_position(pred, f * 3 + 2);
		int64_t ab[3] = { (int64_t)b[0] - a[0], (int64_t)b[1] - a[1], (int64_t)b[2] - a[2] };
		int64_t ac[3] = { (int64_t)c[0] - a[0], (int64_t)c[1] - a[1], (int64_t)c[2] - a[2] };
		int64_t* dst  = normal + 3 * (size_t)f;
		dst[0] = _wsub(_wmul(ab[1], ac[2]), _wmul(ab[2], ac[1]));
		dst[1] = _wsub(_wmul(ab[2], ac[0]), _wmul(ab[0], ac[2]));
		dst[2] = _wsub(_wmul(ab[0], ac[1]), _wmul(ab[1], ac[0]));
	}
	return normal;
}

// Sums the face normals around the vertex from already decoded positions, then
// moves that into the same octahedral space as the stored normal
// One fan walked a step at a time, so two can share a loop: left round from
// the start until it closes or meets a boundary, then right from the start
typedef enum _draco_fan_stage_ {
	_draco_fan_left,
	_draco_fan_right,
	_draco_fan_done,
} _draco_fan_stage_;

typedef struct _draco_fan_t {
	int32_t           start;
	int32_t           c;
	_draco_fan_stage_ stage;
	int32_t           budget;   // steps left, which only corrupt data runs out of
	int64_t           normal[3];
} _draco_fan_t;

static inline bool _fan_step(_draco_fan_t* ref_fan, const int32_t* cut, const int64_t* face_normals) {
	if (--ref_fan->budget < 0) return false;
	int32_t        c    = ref_fan->c;
	const int64_t* face = face_normals + 3 * (size_t)draco_face(c);
	ref_fan->normal[0] = _wadd(ref_fan->normal[0], face[0]);
	ref_fan->normal[1] = _wadd(ref_fan->normal[1], face[1]);
	ref_fan->normal[2] = _wadd(ref_fan->normal[2], face[2]);
	if (ref_fan->stage == _draco_fan_left) {
		int32_t next = draco_swing_left(cut, c);
		if (next == ref_fan->start) {
			ref_fan->stage = _draco_fan_done;
		} else if (next < 0) {
			ref_fan->c     = draco_swing_right(cut, ref_fan->start);
			ref_fan->stage = ref_fan->c < 0 ? _draco_fan_done : _draco_fan_right;
		} else {
			ref_fan->c = next;
		}
	} else {
		ref_fan->c = draco_swing_right(cut, c);
		if (ref_fan->c < 0) ref_fan->stage = _draco_fan_done;
	}
	return true;
}

static void _normal_out(_draco_pred_t* ref_pred, const uint8_t* flips, int32_t e, const int64_t* normal_in);

// Entries are independent, and each fan step waits on the swing before it, so
// two fans walk in one loop: each one's loads and swings fill the other's wait
static bool _predict_normals(_draco_pred_t* ref_pred, const int64_t* face_normals, const uint8_t* flips) {
	const int32_t* cut     = ref_pred->cut;
	const int32_t* corners = ref_pred->group->entry_corner;
	int32_t        limit   = ref_pred->dec->face_count * 3;
	int32_t        count   = ref_pred->group->entry_count;

	for (int32_t e = 0; e < count; e += 2) {
		bool         two = e + 1 < count;
		_draco_fan_t a   = { .start = corners[e], .c = corners[e], .stage = _draco_fan_left, .budget = limit };
		_draco_fan_t b   = { .stage = _draco_fan_done, .budget = limit };
		if (two) b = (_draco_fan_t){ .start = corners[e + 1], .c = corners[e + 1], .stage = _draco_fan_left, .budget = limit };
		while (a.stage != _draco_fan_done || b.stage != _draco_fan_done) {
			if (a.stage != _draco_fan_done && !_fan_step(&a, cut, face_normals)) return false;
			if (b.stage != _draco_fan_done && !_fan_step(&b, cut, face_normals)) return false;
		}
		_normal_out(ref_pred, flips, e, a.normal);
		if (two) _normal_out(ref_pred, flips, e + 1, b.normal);
	}
	return true;
}

// One entry's summed face normals, onto the octahedron and corrected
static void _normal_out(_draco_pred_t* ref_pred, const uint8_t* flips, int32_t e, const int64_t* normal_in) {
	int64_t center    = ref_pred->attr->oct_center;
	int64_t max       = center * 2;
	int64_t normal[3] = { normal_in[0], normal_in[1], normal_in[2] };

	// Onto the octahedron's surface, |x| + |y| + |z| == center, scaled down first when large
	int64_t sum = _wadd(_wadd(_wabs(normal[0]), _wabs(normal[1])), _wabs(normal[2]));
	if (sum > (1 << 29)) {
		int64_t quotient = sum / (1 << 29);
		for (int32_t k = 0; k < 3; k++) normal[k] /= quotient;
		sum = _wadd(_wadd(_wabs(normal[0]), _wabs(normal[1])), _wabs(normal[2]));
	}
	if (sum == 0) {
		normal[0] = center;
	} else {
		normal[0] = _wdiv(_wmul(normal[0], center), sum);
		normal[1] = _wdiv(_wmul(normal[1], center), sum);
		int64_t z = _wsub(_wsub(center, _wabs(normal[0])), _wabs(normal[1]));
		normal[2] = normal[2] >= 0 ? z : _wsub(0, z);
	}
	if (flips[e]) for (int32_t k = 0; k < 3; k++) normal[k] = _wsub(0, normal[k]);

	int64_t s, t;
	if (normal[0] >= 0) {
		s = _wadd(normal[1], center);
		t = _wadd(normal[2], center);
	} else {
		s = normal[1] < 0 ? _wabs(normal[2]) : _wsub(max, _wabs(normal[2]));
		t = normal[2] < 0 ? _wabs(normal[1]) : _wsub(max, _wabs(normal[1]));
	}
	// The octahedron's outer edge is one point, mirrored, so pick a single spelling
	if ((s == 0 && t == 0) || (s == 0 && t == max) || (s == max && t == 0)) { s = max; t = max; }
	else if (s == 0   && t > center) t = center - (t - center);
	else if (s == max && t < center) t = center + (center - t);
	else if (t == max && s < center) s = center + (center - s);
	else if (t == 0   && s > center) s = center - (s - center);

	int32_t guess[2] = { (int32_t)s, (int32_t)t };
	_oct_apply(ref_pred->attr->oct_center, ref_pred->attr->oct_quant, guess, ref_pred->values + e * 2);
}

///////////////////////////////////////////////////////////////////////////////

// A run of rABS coded flags, as the multi parallelogram, texcoord and normal
// predictions store their side data
PA_NOINLINE static uint8_t* _flags_read(draco_dec_t* ref_dec, uint32_t count) {
	draco_buf_t*   buf   = &ref_dec->buf;
	uint8_t        prob  = draco_u8(buf);
	uint32_t       size  = draco_var32(buf);
	const uint8_t* data  = draco_take(buf, size);
	uint8_t*       flags = draco_alloc(&ref_dec->arena, (size_t)count + 1);
	draco_ans_t    ans;
	if (!data || !flags || !draco_ans_init(&ans, data, size, 4096)) return NULL;
	for (uint32_t i = 0; i < count; i++) flags[i] = draco_rabs(&ans, prob);
	return flags;
}

// Generic attributes are stored as is, in their own type. Floats keep their
// bits in `values`, everything else widens to int32.
static draco_result_ _generic_read(draco_buf_t* ref_buf, draco_attrib_t* ref_attr, size_t count) {
	static const uint8_t sizes[] = { 0, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8, 1 };
	if (ref_attr->data_type >= sizeof(sizes) || sizes[ref_attr->data_type] == 0) return draco_result_unsupported;
	if (ref_attr->data_type == draco_data_type_i64 || ref_attr->data_type == draco_data_type_u64) return draco_result_unsupported;
	const uint8_t* src = draco_take(ref_buf, (uint64_t)count * sizes[ref_attr->data_type]);
	if (!src) return draco_result_corrupt;

	int32_t* dst = ref_attr->values;
	for (size_t i = 0; i < count; i++) {
		switch (ref_attr->data_type) {
		case draco_data_type_i8:  dst[i] = (int8_t)src[i]; break;
		case draco_data_type_u8:
		case draco_data_type_bool: dst[i] = src[i]; break;
		case draco_data_type_i16: dst[i] = (int16_t)(src[i * 2] | (src[i * 2 + 1] << 8)); break;
		case draco_data_type_u16: dst[i] =           src[i * 2] | (src[i * 2 + 1] << 8);  break;
		case draco_data_type_f64: {
			double d;
			float  f;
			memcpy(&d, src + i * 8, 8);
			f = (float)d;
			memcpy(&dst[i], &f, 4);
		} break;
		default: memcpy(&dst[i], src + i * 4, 4); break;
		}
	}
	return draco_result_success;
}

// Side data and the scheme itself, whose temporaries the caller rewinds
static draco_result_ _values_predict(draco_dec_t* ref_dec, const draco_group_t* group, int32_t a) {
	draco_buf_t*    buf   = &ref_dec->buf;
	draco_attrib_t* attr  = &ref_dec->attrs[a];
	int32_t         n     = attr->comps;
	size_t          count = (size_t)group->entry_count * (size_t)n;

	bool             mesh_scheme = attr->predict != draco_predict_difference;
	_draco_creases_t creases     = {0};
	uint8_t*         side        = NULL;
	uint32_t         side_count  = 0;
	if (mesh_scheme && ref_dec->method != draco_method_edgebreaker) return draco_result_unsupported;

	switch (attr->predict) {
	case draco_predict_difference:
	case draco_predict_parallelogram:
		if (!_transform_read(buf, attr)) return draco_result_corrupt;
		break;
	case draco_predict_multi:
		for (int32_t i = 0; i < 4; i++) {
			creases.count[i] = draco_var32(buf);
			if (creases.count[i] > count * 4) return draco_result_corrupt;
			if (creases.count[i] == 0) continue;
			creases.flags[i] = _flags_read(ref_dec, creases.count[i]);
			if (!creases.flags[i]) return draco_result_corrupt;
		}
		if (!_transform_read(buf, attr)) return draco_result_corrupt;
		break;
	case draco_predict_texcoords: {
		side_count = draco_u32(buf);
		if (side_count > (uint32_t)group->entry_count) return draco_result_corrupt;
		uint8_t* bits = _flags_read(ref_dec, side_count);
		if (!bits) return draco_result_corrupt;
		// Stored as changes, starting from true
		bool orientation = true;
		for (uint32_t i = 0; i < side_count; i++) {
			if (!bits[i]) orientation = !orientation;
			bits[i] = orientation;
		}
		side = bits;
		if (!_transform_read(buf, attr) || attr->transform != draco_transform_wrap || n != 2) return draco_result_corrupt;
	} break;
	case draco_predict_normal:
		if (!_transform_read(buf, attr) || attr->transform != draco_transform_octahedron) return draco_result_corrupt;
		side = _flags_read(ref_dec, (uint32_t)group->entry_count);
		if (!side) return draco_result_corrupt;
		break;
	default:
		return draco_result_unsupported;
	}
	if (buf->overrun) return draco_result_corrupt;

	if (!mesh_scheme) {
		int32_t zero[DRACO_MAX_COMPONENTS] = {0};
		if (count > 0) _transform_apply(attr, zero, attr->values);
		for (size_t i = (size_t)n; i < count; i += (size_t)n)
			_transform_apply(attr, attr->values + i - n, attr->values + i);
		return draco_result_success;
	}

	_draco_pred_t pred = {
		.dec    = ref_dec,
		.group  = group,
		.verts  = draco_group_verts(ref_dec, group),
		.cut    = group->cut,
		.attr   = attr,
		.values = attr->values,
		.comps  = n,
	};

	// Schemes that look at geometry need the positions decoded first
	if (attr->predict == draco_predict_texcoords || attr->predict == draco_predict_normal) {
		int32_t p = ref_dec->pos_attr;
		if (p < 0 || p == a || !ref_dec->attrs[p].values) return draco_result_unsupported;
		pred.positions   = ref_dec->attrs[p].values;
		pred.pos_entries = ref_dec->groups[ref_dec->pos_group].vert_entry;
	}
	if (count == 0) return draco_result_success;
	switch (attr->predict) {
	case draco_predict_parallelogram:
		if (attr->transform != draco_transform_wrap) return draco_result_unsupported;
		_predict_parallelogram(&pred);
		return draco_result_success;
	case draco_predict_multi:     return _predict_multi    (&pred, &creases)        ? draco_result_success : draco_result_corrupt;
	case draco_predict_texcoords: return _predict_texcoords(&pred, side, side_count) ? draco_result_success : draco_result_corrupt;
	case draco_predict_normal: {
		const int64_t* face_normals = _face_normals(ref_dec, &pred);
		if (!face_normals) return draco_result_out_of_memory;
		return _predict_normals(&pred, face_normals, side) ? draco_result_success : draco_result_corrupt;
	}
	default:                      return draco_result_unsupported;
	}
}

draco_result_ draco_attribute_values(draco_dec_t* ref_dec, int32_t g, int32_t a) {
	draco_buf_t*         buf   = &ref_dec->buf;
	const draco_group_t* group = &ref_dec->groups[g];
	draco_attrib_t*      attr  = &ref_dec->attrs[a];
	int32_t              n     = attr->comps;
	size_t               count = (size_t)group->entry_count * (size_t)n;

	if (attr->coding == draco_coding_generic) {
		attr->values = draco_alloc(&ref_dec->arena, sizeof(int32_t) * (count + 1));
		if (!attr->values) return draco_result_out_of_memory;
		return _generic_read(buf, attr, count);
	}

	attr->predict = (int8_t)draco_u8(buf);
	if (attr->predict == draco_predict_none) return draco_result_unsupported;
	attr->transform = (int8_t)draco_u8(buf);
	if (draco_u8(buf) == 0) return draco_result_unsupported; // uncompressed values

	attr->values = draco_alloc(&ref_dec->arena, sizeof(int32_t) * (count + 1));
	if (!attr->values) return draco_result_out_of_memory;
	if (count > 0 && !draco_symbols(buf, &ref_dec->arena, (uint32_t)count, (uint32_t)n, (uint32_t*)attr->values)) return draco_result_corrupt;

	// Octahedral corrections are already in range; everything else is zigzag coded
	if (attr->transform != draco_transform_octahedron) {
		for (size_t i = 0; i < count; i++) {
			uint32_t u = (uint32_t)attr->values[i];
			attr->values[i] = (u & 1) ? -(int32_t)(u >> 1) - 1 : (int32_t)(u >> 1);
		}
	}

	draco_mark_t  scratch = draco_arena_mark(&ref_dec->arena);
	draco_result_ result  = _values_predict(ref_dec, group, a);
	draco_arena_rewind(&ref_dec->arena, scratch);
	return result;
}
