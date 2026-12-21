// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith

// Attribute connectivity on Edgebreaker meshes: where the seams fall, the
// vertices they split off in each corner group, the points (corners sharing
// every attribute) that become output vertices, and the order each group's
// values were encoded in.

#include "draco_internal.h"

static bool _seams_read(draco_dec_t* ref_dec) {
	int32_t corners = ref_dec->face_count * 3;
	int32_t streams = ref_dec->seam_stream_count;
	if (streams == 0) return true;

	// Locals, since the byte stores below may alias anything reached through ref_dec
	draco_ans_t ans  [DRACO_MAX_GROUPS];
	uint8_t*    seams[DRACO_MAX_GROUPS];
	uint8_t*    on   [DRACO_MAX_GROUPS];
	uint8_t     prob [DRACO_MAX_GROUPS];
	for (int32_t s = 0; s < streams; s++) {
		if (!draco_ans_init(&ans[s], ref_dec->seam_data[s], ref_dec->seam_bytes[s], 4096)) return false;
		seams[s] = ref_dec->seams        [s] = draco_alloc_zero(&ref_dec->arena, (size_t)corners);
		on   [s] = ref_dec->verts_on_seam[s] = draco_alloc_zero(&ref_dec->arena, (size_t)ref_dec->vert_count);
		prob [s] = ref_dec->seam_prob[s];
		if (ref_dec->arena.failed) return false;
	}

	// Boundary edges are seams for everyone, interior ones carry a bit per
	// stream. Either way the edge's two vertices are on that seam.
	const int32_t* opposite = ref_dec->opposite;
	const int32_t* cv       = ref_dec->corner_vert;
	for (int32_t c = 0; c < corners; c++) {
		int32_t opp = opposite[c];
		if (opp >= 0 && opp < c) continue;
		for (int32_t s = 0; s < streams; s++) {
			if (opp >= 0 && !draco_rabs(&ans[s], prob[s])) continue;
			seams[s][c] = 1;
			if (opp >= 0) seams[s][opp] = 1;
			on[s][cv[draco_next_ok(c)]] = 1;
			on[s][cv[draco_prev_ok(c)]] = 1;
		}
	}
	for (int32_t g = 0; g < ref_dec->group_count; g++) {
		draco_group_t* group = &ref_dec->groups[g];
		if (group->seam_stream >= streams) continue;
		group->seam         = ref_dec->seams        [group->seam_stream];
		group->vert_on_seam = ref_dec->verts_on_seam[group->seam_stream];
	}
	return true;
}

// Boundary vertices start their swing from the left most corner, so a single
// swing right covers every face around them
static bool _hole_corners_fix(draco_dec_t* ref_dec) {
	int32_t        limit    = ref_dec->face_count * 3;
	const int32_t* opposite = ref_dec->opposite;
	for (int32_t v = 0; v < ref_dec->vert_count; v++) {
		int32_t first = ref_dec->vert_corner[v];
		if (!ref_dec->vert_hole[v] || first < 0) continue;
		int32_t c   = first;
		int32_t act = draco_swing_left(opposite, first);
		for (int32_t i = 0; act >= 0 && act != first; i++) {
			if (i >= limit) return false;
			c   = act;
			act = draco_swing_left(opposite, act);
		}
		if (act != first) ref_dec->vert_corner[v] = c;
	}
	return true;
}

// Four at a time over two accumulators, with no early exit, so it's a few instructions a value
static bool _any_negative(const int32_t* values, int32_t count) {
	int32_t a = 0, b = 0, i = 0;
	for (; i + 4 <= count; i += 4) {
		a |= values[i]     | values[i + 1];
		b |= values[i + 2] | values[i + 3];
	}
	for (; i < count; i++) a |= values[i];
	return (a | b) < 0;
}

// A seamed group's own vertices: each position vertex splits wherever one of
// the group's seams passes through it
static bool _group_verts(const draco_dec_t* dec, draco_group_t* ref_group, const int32_t* swing_right) {
	int32_t        corners     = dec->face_count * 3;
	int32_t        vert_count  = dec->vert_count;
	const int32_t* vert_corner = dec->vert_corner;
	const int32_t* cut         = ref_group->cut;
	const uint8_t* seam        = ref_group->seam;
	const uint8_t* on_seam     = ref_group->vert_on_seam;
	int32_t*       gcv         = ref_group->corner_vert;
	memset(gcv, 0xFF, sizeof(int32_t) * (size_t)corners);

	int32_t count = 0;
	for (int32_t v = 0; v < vert_count; v++) {
		int32_t c = vert_corner[v];
		if (c < 0) continue;

		int32_t id    = count++;
		int32_t first = c;
		if (on_seam[v]) {
			int32_t act = draco_swing_left(cut, first);
			for (int32_t i = 0; act >= 0; i++) {
				if (i >= corners) return false;
				first = act;
				act   = draco_swing_left(cut, act);
			}
		}
		gcv[first] = id;
		int32_t act = swing_right[first];
		for (int32_t i = 0; act >= 0 && act != first; i++) {
			if (i >= corners) return false;
			if (seam[draco_next_ok(act)]) id = count++;
			gcv[act] = id;
			act = swing_right[act];
		}
	}
	if (_any_negative(gcv, corners)) return false;
	ref_group->vert_count = count;
	return true;
}

// Without seams every vertex is a point. Ids stay put, except that each vertex
// an S symbol merged away is refilled by the highest remaining one, in merge
// order, which is how the reference decoder numbers them.
static bool _points_from_verts(draco_dec_t* ref_dec) {
	int32_t* point = draco_alloc(&ref_dec->arena, sizeof(int32_t) * (size_t)ref_dec->vert_count);
	if (!point) return false;

	int32_t live = 0;
	for (int32_t v = 0; v < ref_dec->vert_count; v++) {
		point[v] = v;
		if (ref_dec->vert_corner[v] >= 0) live++;
	}
	int32_t top = ref_dec->vert_count - 1;
	for (int32_t i = 0; i < ref_dec->merged_count; i++) {
		int32_t hole = ref_dec->merged[i];
		if (hole >= live) continue;
		while (top > hole && ref_dec->vert_corner[top] < 0) top--;
		if (top <= hole) return false;
		point[top--] = hole;
	}

	for (int32_t c = 0; c < ref_dec->face_count * 3; c++) {
		int32_t p = point[ref_dec->corner_vert[c]];
		if (p >= live) return false;
		ref_dec->corner_point[c] = p;
	}
	ref_dec->point_count = live;
	return true;
}

// With seams, points are runs of corners around a vertex where no seamed
// group's vertex changes
static bool _points_from_fans(draco_dec_t* ref_dec, const int32_t* swing_right) {
	int32_t        corners     = ref_dec->face_count * 3;
	int32_t        vert_count  = ref_dec->vert_count;
	const int32_t* vert_corner = ref_dec->vert_corner;
	const uint8_t* vert_hole   = ref_dec->vert_hole;
	int32_t*       cp          = ref_dec->corner_point;
	memset(cp, 0xFF, sizeof(int32_t) * (size_t)corners);

	// In seam stream order, which decides whose seam a closed fan starts after
	const int32_t* split_cv[DRACO_MAX_GROUPS];
	const uint8_t* split_on[DRACO_MAX_GROUPS];
	int32_t        split_count = 0;
	for (int32_t s = 0; s < ref_dec->seam_stream_count; s++) {
		for (int32_t g = 0; g < ref_dec->group_count; g++) {
			const draco_group_t* group = &ref_dec->groups[g];
			if (!group->seam || group->seam_stream != s) continue;
			split_cv[split_count] = group->corner_vert;
			split_on[split_count] = group->vert_on_seam;
			split_count++;
		}
	}

	int32_t count = 0;
	for (int32_t v = 0; v < vert_count; v++) {
		int32_t c = vert_corner[v];
		if (c < 0) continue;

		// Closed fans start right after a seam, so a run never wraps past the
		// start. The reference decoder searches from one face further right
		// than the spec's corner, and point order follows it.
		int32_t first = c;
		if (!vert_hole[v]) {
			int32_t right = swing_right[c];
			if (right >= 0) c = first = right;
			for (int32_t i = 0; i < split_count && first == c; i++) {
				if (!split_on[i][v]) continue;
				const int32_t* scv = split_cv[i];
				int32_t        id  = scv[c];
				int32_t        act = swing_right[c];
				for (int32_t n = 0; act >= 0 && act != c; n++) {
					if (n >= corners) return false;
					if (scv[act] != id) { first = act; break; }
					act = swing_right[act];
				}
			}
		}

		cp[first] = count++;
		int32_t prev = first;
		int32_t act  = swing_right[first];
		for (int32_t n = 0; act >= 0 && act != first; n++) {
			if (n >= corners) return false;
			// A new point at the first split stream whose vertex changes
			int32_t point = cp[prev];
			for (int32_t i = 0; i < split_count; i++) {
				if (split_cv[i][act] == split_cv[i][prev]) continue;
				point = count++;
				break;
			}
			cp[act] = point;
			prev    = act;
			act     = swing_right[act];
		}
	}
	if (_any_negative(cp, corners)) return false;
	ref_dec->point_count = count;
	return true;
}

///////////////////////////////////////////////////////////////////////////////
// Traversal: the order a group's values were encoded in, so predictions can
// lean on neighbors decoded before them

// The walks take their arrays as arguments, since their byte stores to visited
// may alias anything reached through the decoder

// A vertex's entry doubles as its visited flag, -1 until then, which saves
// a second random access per vertex
static inline void _walk_visit(int32_t* ve, int32_t* ec, int32_t* ref_entries, int32_t vert, int32_t corner) {
	if (ve[vert] >= 0) return;
	ec[*ref_entries] = corner;
	ve[vert]         = (*ref_entries)++;
}

// A face is entered by marking all three of its corners, so whether it's done
// is one byte at any of them, with no divide by three
static inline void _walk_enter(uint8_t* visited, int32_t c, int32_t n, int32_t p) {
	visited[c] = 1;
	visited[n] = 1;
	visited[p] = 1;
}

static inline bool _walk_done(const uint8_t* visited, int32_t c) {
	return c < 0 || visited[c];
}

// Interior vertices are finished by sweeping around them to the right; other
// neighbors come from cut, and boundary marks holes and the group's seams
static int32_t _walk_depth_first(int32_t corners, const int32_t* verts, uint8_t* visited, const int32_t* opposite, const int32_t* cut,
                                 const int32_t* pos_cv, const uint8_t* boundary, int32_t* ve, int32_t* ec, int32_t* stack, int32_t cap) {
	int32_t entries = 0;
	for (int32_t start = 0; start < corners; start += 3) {
		if (visited[start]) continue;
		int32_t count = 0;
		stack[count++] = start;
		_walk_visit(ve, ec, &entries, verts[start + 1], start + 1);
		_walk_visit(ve, ec, &entries, verts[start + 2], start + 2);

		while (count > 0) {
			int32_t c = stack[count - 1];
			if (visited[c]) { count--; continue; }
			for (;;) {
				int32_t n = draco_next_ok(c);
				int32_t p = draco_prev_ok(c);
				_walk_enter(visited, c, n, p);
				int32_t vert = verts[c];
				if (ve[vert] < 0) {
					bool on_boundary = boundary[pos_cv[c]];
					_walk_visit(ve, ec, &entries, vert, c);
					int32_t right = opposite[n];
					if (!on_boundary && right >= 0) { c = right; continue; }
				}
				int32_t right      = cut[n];
				int32_t left       = cut[p];
				bool    right_done = _walk_done(visited, right);
				bool    left_done  = _walk_done(visited, left);
				if (right_done && left_done) { count--; break; }
				if (right_done) { c = left;  continue; }
				if (left_done)  { c = right; continue; }
				// Valid meshes never revisit a face, so only corrupt ones fill this, and they abandon this start
				if (count >= cap) { count = 0; break; }
				stack[count - 1] = left;
				stack[count++]   = right;
				break;
			}
		}
	}
	return entries;
}

// Prefers faces whose tip vertex already has a decoded neighbor (0), then one seen once before (1)
static inline int32_t _walk_priority(const int32_t* verts, const int32_t* ve, int32_t* degree, int32_t c) {
	int32_t tip = verts[c];
	if (ve[tip] >= 0) return 0;
	return ++degree[tip] > 1 ? 1 : 2;
}

// Pushes lower best to their priority, so no stack below best holds anything
// and a pop takes the first one that does
static int32_t _walk_degree(int32_t corners, const int32_t* verts, uint8_t* visited, const int32_t* opposite,
                            int32_t* ve, int32_t* ec, int32_t* degree, int32_t* s0, int32_t* s1, int32_t* s2) {
	int32_t entries = 0;
	// Unlike depth first, a start whose face is done still visits its three vertices, as the reference does
	for (int32_t start = 0; start < corners; start += 3) {
		int32_t n0 = 0, n1 = 0, n2 = 0, best = 0;
		s0[n0++] = start;
		_walk_visit(ve, ec, &entries, verts[start + 1], start + 1);
		_walk_visit(ve, ec, &entries, verts[start + 2], start + 2);
		_walk_visit(ve, ec, &entries, verts[start],     start);

		for (;;) {
			int32_t c;
			if      (n0 > 0) { best = 0; c = s0[--n0]; }
			else if (n1 > 0) { best = 1; c = s1[--n1]; }
			else if (n2 > 0) { best = 2; c = s2[--n2]; }
			else break;
			if (visited[c]) continue;
			for (;;) {
				int32_t n = draco_next_ok(c);
				int32_t p = draco_prev_ok(c);
				_walk_enter(visited, c, n, p);
				_walk_visit(ve, ec, &entries, verts[c], c);
				int32_t right      = opposite[n];
				int32_t left       = opposite[p];
				bool    right_done = _walk_done(visited, right);
				bool    left_done  = _walk_done(visited, left);
				if (!left_done) {
					int32_t priority = _walk_priority(verts, ve, degree, left);
					if (right_done && priority <= best) { c = left; continue; }
					if      (priority == 0) s0[n0++] = left;
					else if (priority == 1) s1[n1++] = left;
					else                    s2[n2++] = left;
					if (priority < best) best = priority;
				}
				if (!right_done) {
					int32_t priority = _walk_priority(verts, ve, degree, right);
					if (priority <= best) { c = right; continue; }
					// Above best, so 1 or 2
					if (priority == 1) s1[n1++] = right;
					else               s2[n2++] = right;
				}
				break;
			}
		}
	}
	return entries;
}

static bool _group_order(draco_dec_t* ref_dec, draco_group_t* ref_group) {
	draco_arena_t* arena = &ref_dec->arena;
	int32_t        faces = ref_dec->face_count;
	bool           seams = draco_group_cut(ref_group);
	int32_t        verts = seams ? ref_group->vert_count : ref_dec->vert_count;

	ref_group->entry_corner = draco_alloc(arena, sizeof(int32_t) * (size_t)verts);
	ref_group->vert_entry   = draco_alloc(arena, sizeof(int32_t) * (size_t)verts);
	// Zeroed: points no corner reaches, which only corrupt data has, still read in bounds
	ref_group->point_entry  = draco_alloc_zero(arena, sizeof(int32_t) * (size_t)ref_dec->point_count);
	if (arena->failed) return false;
	memset(ref_group->vert_entry, 0xFF, sizeof(int32_t) * (size_t)verts);

	draco_mark_t   scratch = draco_arena_mark(arena);
	int32_t        corners = faces * 3;
	int32_t*       ve      = ref_group->vert_entry;
	int32_t*       ec      = ref_group->entry_corner;
	const int32_t* gv      = draco_group_verts(ref_dec, ref_group);
	uint8_t*       visited = draco_alloc_zero(arena, (size_t)corners);
	if (ref_group->order == draco_order_depth_first) {
		const uint8_t* boundary = ref_dec->vert_hole;
		if (ref_group->vert_on_seam) {
			uint8_t* both = draco_alloc(arena, (size_t)ref_dec->vert_count);
			if (!both) return false;
			for (int32_t v = 0; v < ref_dec->vert_count; v++) both[v] = ref_dec->vert_hole[v] | ref_group->vert_on_seam[v];
			boundary = both;
		}
		int32_t* stack = draco_alloc(arena, sizeof(int32_t) * ((size_t)faces + 2));
		if (arena->failed) return false;
		ref_group->entry_count = _walk_depth_first(corners, gv, visited, ref_dec->opposite, ref_group->cut, ref_dec->corner_vert, boundary, ve, ec, stack, faces + 2);
	} else {
		// Every visited face pushes at most two corners
		size_t   depth  = (size_t)faces * 2 + 1;
		int32_t* degree = draco_alloc_zero(arena, sizeof(int32_t) * (size_t)verts);
		int32_t* stacks = draco_alloc     (arena, sizeof(int32_t) * depth * 3);
		if (arena->failed) return false;
		ref_group->entry_count = _walk_degree(corners, gv, visited, ref_dec->opposite, ve, ec, degree, stacks, stacks + depth, stacks + depth * 2);
	}

	// Corrupt connectivity can strand a vertex, which must still read in bounds
	for (int32_t v = 0; v < verts; v++)
		if (ve[v] < 0) ve[v] = 0;
	const int32_t* cp = ref_dec->corner_point;
	int32_t*       pe = ref_group->point_entry;
	for (int32_t c = 0; c < corners; c++)
		pe[cp[c]] = ve[gv[c]];
	draco_arena_rewind(arena, scratch);
	return true;
}

draco_result_ draco_attribute_connectivity(draco_dec_t* ref_dec) {
	draco_arena_t* arena   = &ref_dec->arena;
	int32_t        corners = ref_dec->face_count * 3;
	if (!_seams_read(ref_dec))       return arena->failed ? draco_result_out_of_memory : draco_result_corrupt;
	if (!_hole_corners_fix(ref_dec)) return draco_result_corrupt;

	const int32_t* opposite = ref_dec->opposite;
	for (int32_t g = 0; g < ref_dec->group_count; g++) {
		draco_group_t* group = &ref_dec->groups[g];
		group->cut = opposite;
		if (!group->seam) continue;
		group->corner_vert = draco_alloc(arena, sizeof(int32_t) * (size_t)corners);
		if (!draco_group_cut(group)) continue;
		int32_t* cut = draco_alloc(arena, sizeof(int32_t) * (size_t)corners);
		if (!cut) return draco_result_out_of_memory;
		// -seam is all ones across a seam, and -1 | anything is -1
		for (int32_t c = 0; c < corners; c++) cut[c] = -(int32_t)group->seam[c] | opposite[c];
		group->cut = cut;
	}
	ref_dec->corner_point = draco_alloc(arena, sizeof(int32_t) * (size_t)corners);
	if (arena->failed) return draco_result_out_of_memory;

	draco_mark_t scratch = draco_arena_mark(arena);
	if (ref_dec->seam_stream_count == 0) {
		if (!_points_from_verts(ref_dec)) return arena->failed ? draco_result_out_of_memory : draco_result_corrupt;
	} else {
		// Fans get walked once per seamed group and again for points, and each
		// step is otherwise two divides by three and a load
		int32_t* swing_right = draco_alloc(arena, sizeof(int32_t) * (size_t)corners);
		if (!swing_right) return draco_result_out_of_memory;
		for (int32_t c = 0; c < corners; c++) swing_right[c] = draco_swing_right(opposite, c);
		for (int32_t g = 0; g < ref_dec->group_count; g++)
			if (ref_dec->groups[g].seam && !_group_verts(ref_dec, &ref_dec->groups[g], swing_right)) return draco_result_corrupt;
		if (!_points_from_fans(ref_dec, swing_right)) return draco_result_corrupt;
	}
	draco_arena_rewind(arena, scratch);

	for (int32_t g = 0; g < ref_dec->group_count; g++)
		if (!_group_order(ref_dec, &ref_dec->groups[g])) return draco_result_out_of_memory;
	return draco_result_success;
}
