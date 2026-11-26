// Voxels and their occupancy pyramid, shared by the GI passes. Include after
// declaring gi_occ (read-only or RW) as a uint structured buffer.
//
// gi_vox: one word per voxel of a GI_VOX^3 cube, brick-major (a 4^3 brick's 64
//   voxels are contiguous). Packed radiance over 6 face bits, 0 = empty.
// gi_occ: 1 bit per cell, a 4^3 cube of cells per 2-word texel, three levels
//   back to back: level 0 cell = 1 voxel, level 1 = a brick, level 2 = 4^3 bricks.
//   Word 0 holds z-slices 0|1<<16, word 1 slices 2|3<<16, bit x + 4y.

#ifndef GI_VOXEL_HLSLI
#define GI_VOXEL_HLSLI

#define GI_VOX_SHIFT 6u                    // 64 voxels per axis, at least 6; scene_gi.c's GI_VOXELS matches
#define GI_VOX       (1u << GI_VOX_SHIFT)
#define GI_BRICKS    (GI_VOX / 4u)
#define GI_OCC_T1    (GI_VOX / 16u) // texels per axis of levels 1 and 2
#define GI_OCC_T2    (GI_VOX / 64u)
#define GI_OCC_L1    (2u * GI_BRICKS * GI_BRICKS * GI_BRICKS) // word offset of each level
#define GI_OCC_L2    (GI_OCC_L1 + 2u * GI_OCC_T1 * GI_OCC_T1 * GI_OCC_T1)
#define GI_TOP_LEVEL 2
#define GI_MAX_STEPS 128

uint gi_vox_index(uint3 v) {
	uint3 b = v >> 2, s = v & 3u;
	return ((b.x + GI_BRICKS * (b.y + GI_BRICKS * b.z)) << 6) | (s.x + 4u * s.y + 16u * s.z);
}

// Word holding cell `c` of level `lvl`, in that level's cell units. Rows are
// powers of two, so shifts rather than multiplies, on every march step.
uint gi_occ_word(uint lvl, uint3 c) {
	uint3 t    = c >> 2;
	uint  row  = GI_VOX_SHIFT - 2u - 2u * lvl;
	uint  base = lvl == 0u ? 0u : (lvl == 1u ? GI_OCC_L1 : GI_OCC_L2);
	return base + ((t.x | (t.y << row) | (t.z << (2u * row))) << 1) + ((c.z & 3u) >> 1);
}
uint gi_occ_bit(uint3 c) {
	uint3 s = c & 3u;
	return 1u << ((s.z & 1u) * 16u + s.y * 4u + s.x);
}

// Which way a voxel's surfaces face, 6 bits (+x -x +y -y +z -z). A ray hit is
// front facing if a surface faces against the ray on an axis it moves along.
uint gi_faces_of(float3 n) {
	uint b = 0;
	if (abs(n.x) > 0.35) b |= n.x > 0 ? 0x01u : 0x02u;
	if (abs(n.y) > 0.35) b |= n.y > 0 ? 0x04u : 0x08u;
	if (abs(n.z) > 0.35) b |= n.z > 0 ? 0x10u : 0x20u;
	return b;
}
uint gi_faces_wanted(float3 dir) {
	return (abs(dir.x) > 0.01 ? (dir.x > 0 ? 0x02u : 0x01u) : 0u)
	     | (abs(dir.y) > 0.01 ? (dir.y > 0 ? 0x08u : 0x04u) : 0u)
	     | (abs(dir.z) > 0.01 ? (dir.z > 0 ? 0x20u : 0x10u) : 0u);
}

// Shared exponent on top, so an atomic max keeps roughly the brightest
// fragment, deterministically
uint gi_pack_radiance(float3 c, uint faces) {
	c = max(c, 0);
	float peak = max(max(c.r, c.g), max(c.b, 1e-6));
	float ex   = clamp(ceil(log2(peak)) + 16.0, 0.0, 31.0);
	uint3 q    = uint3(min(c * exp2(16.0 - ex), 1.0) * float3(127, 127, 63) + 0.5);
	return max(((uint)ex << 26) | (q.r << 19) | (q.g << 12) | (q.b << 6) | faces, 1u);
}
float3 gi_unpack_radiance(uint v) {
	return float3((v >> 19) & 127u, (v >> 12) & 127u, (v >> 6) & 63u) / float3(127, 127, 63) * exp2((float)(v >> 26) - 16.0);
}

bool gi_occ_test(int lvl, int3 c) {
	return (gi_occ[gi_occ_word((uint)lvl, uint3(c))] & gi_occ_bit(uint3(c))) != 0u;
}

struct gi_hit_t {
	bool hit;
	int3 cell;
};

// March p0 + s * dir, s in [s_min, s_max], all in voxel units. Empty space is
// skipped a whole occupancy cell at a time: on a set bit, descend a level from
// the same point; on a clear one, jump to the cell's exit plane, and ascend
// when the jump leaves the parent.
gi_hit_t gi_trace(float3 p0, float3 dir, float s_min, float s_max) {
	gi_hit_t h;
	h.hit  = false;
	h.cell = 0;

	float3 sgn = float3(dir.x < 0 ? -1 : 1, dir.y < 0 ? -1 : 1, dir.z < 0 ? -1 : 1);
	float3 d   = float3(abs(dir.x) < 1e-8 ? sgn.x * 1e-8 : dir.x,
	                    abs(dir.y) < 1e-8 ? sgn.y * 1e-8 : dir.y,
	                    abs(dir.z) < 1e-8 ? sgn.z * 1e-8 : dir.z);
	float3 inv = 1.0 / d;
	float3 fwd = step(0, d);

	float3 ta = -p0 * inv, tb = ((float)GI_VOX - p0) * inv;
	float3 tn = min(ta, tb), tf = max(ta, tb);
	float  s_enter = max(max(max(tn.x, tn.y), tn.z), s_min);
	float  s_leave = min(min(min(tf.x, tf.y), tf.z), s_max);
	if (s_leave <= s_enter) return h;

	float  s  = s_enter + 1e-4;
	int    py = GI_TOP_LEVEL;
	float3 p  = p0 + s * d;
	int3   c  = int3(floor(p));

	[loop] for (uint iter = 0u; iter < GI_MAX_STEPS; iter++) {
		if (s >= s_leave) break;
		if (any(asuint(c) >= GI_VOX)) break;

		int  shift = 2 * py;
		int3 bc    = c >> shift;
		if (gi_occ_test(py, bc)) {
			if (py > 0) { py--; continue; }
			h.hit  = true;
			h.cell = c;
			return h;
		}

		float  size  = (float)(1 << shift);
		float3 plane = (float3(bc) + fwd) * size;
		float3 tmax  = (plane - p) * inv;
		float  dt    = min(min(tmax.x, tmax.y), tmax.z);

		int3 parent = bc >> 2;
		s += max(dt, 1e-4) + 1e-3; // nudge past the plane
		p  = p0 + s * d;
		c  = int3(floor(p));
		if (py < GI_TOP_LEVEL && any(((c >> shift) >> 2) != parent)) py++;
	}
	return h;
}

#endif
