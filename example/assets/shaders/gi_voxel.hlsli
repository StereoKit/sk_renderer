// Voxels and their occupancy pyramid, shared by the GI passes. Include after
// declaring gi_occ (read-only or RW) as a uint structured buffer.
//
// gi_vox: one word per voxel of a GI_VOX^3 cube, brick-major (a 4^3 brick's 64
//   voxels are contiguous). Packed radiance over 6 face bits, 0 = empty.
// gi_occ: two levels back to back:
//   level 0: 1 bit per voxel, 2 words per 4^3 brick, word 0 = z-slices 0|1<<16,
//            word 1 = slices 2|3<<16, bit x + 4y, indexed linearly by brick.
//   level 1: 1 bit per brick, linear bit index b.x | (b.y << 4) | (b.z << 8).

#ifndef GI_VOXEL_HLSLI
#define GI_VOXEL_HLSLI

#define GI_VOX_SHIFT 6u                    // 64 voxels per axis; scene_gi.c's GI_VOXELS matches
#define GI_VOX       (1u << GI_VOX_SHIFT)
#define GI_BRICKS    (GI_VOX / 4u)
#define GI_OCC_L1    (2u * GI_BRICKS * GI_BRICKS * GI_BRICKS) // word offset of level 1 (128 uints)
#define GI_MAX_RAYS  32u

struct gi_ray_t {
	float4 dir_faces; // xyz = sphere direction, w = asfloat(faces_wanted)
	float4 ray;       // xyz = voxel-space ray direction (clamped away from 0)
	float4 inv;       // xyz = 1 / ray
	float4 env;       // xyz = cubemap radiance * env_strength
};

uint gi_brick_index(uint3 b) {
	return b.x | (b.y << 4) | (b.z << 8);
}

uint gi_vox_index(uint3 v) {
	uint3 b = v >> 2, s = v & 3u;
	return (gi_brick_index(b) << 6) | (s.x | (s.y << 2) | (s.z << 4));
}

// Level-0 occupancy word and bit for voxel `v`
uint gi_occ0_word(uint3 v) {
	return (gi_brick_index(v >> 2) << 1) + ((v.z & 3u) >> 1);
}
uint gi_occ0_bit(uint3 v) {
	return 1u << (((v.z & 1u) << 4) | ((v.y & 3u) << 2) | (v.x & 3u));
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

struct gi_hit_t {
	bool hit;
	int3 cell;
};

// March p0 + s * dir, s in [s_min, s_max], all in voxel units. Marches the
// 16^3 brick grid via level-1 occupancy, then runs register-only DDA inside
// each occupied 4^3 brick.
gi_hit_t gi_trace(float3 p0, float3 dir, float s_min, float s_max) {
	gi_hit_t h;
	h.hit  = false;
	h.cell = 0;

	float3 sgn     = float3(dir.x < 0 ? -1 : 1, dir.y < 0 ? -1 : 1, dir.z < 0 ? -1 : 1);
	float3 d       = float3(abs(dir.x) < 1e-8 ? sgn.x * 1e-8 : dir.x,
	                        abs(dir.y) < 1e-8 ? sgn.y * 1e-8 : dir.y,
	                        abs(dir.z) < 1e-8 ? sgn.z * 1e-8 : dir.z);
	float3 inv     = 1.0 / d;
	float3 abs_inv = abs(inv);
	float3 fwd     = step(0, d);
	int3   step_i  = int3(d.x < 0 ? -1 : 1, d.y < 0 ? -1 : 1, d.z < 0 ? -1 : 1);

	float3 ta      = -p0 * inv, tb = ((float)GI_VOX - p0) * inv;
	float3 tn_v    = min(ta, tb), tf_v = max(ta, tb);
	float  s_enter = max(max(max(tn_v.x, tn_v.y), tn_v.z), s_min);
	float  s_leave = min(min(min(tf_v.x, tf_v.y), tf_v.z), s_max);
	if (s_leave <= s_enter) return h;

	float  t_enter = s_enter + 1e-4;
	int3   c0      = int3(floor(p0 + t_enter * d));
	if (any(uint3(c0) >= GI_VOX)) return h;

	int3   b         = c0 >> 2;
	float3 btm       = ((float3(b) + fwd) * 4.0 - p0) * inv;
	float3 b_abs_inv = abs_inv * 4.0;

	[loop] for (uint iter = 0u; iter < 48u; iter++) {
		uint bidx = gi_brick_index(uint3(b));
		if (((gi_occ[GI_OCC_L1 + (bidx >> 5)] >> (bidx & 31u)) & 1u) != 0u) {
			uint   w0   = bidx << 1;
			uint2  mask = uint2(gi_occ[w0], gi_occ[w0 + 1u]);
			int3   lc   = clamp(int3(floor(p0 + t_enter * d)) - (b << 2), 0, 3);
			float3 tm   = (float3((b << 2) + lc) + fwd - p0) * inv;

			uint hit_flag;
			int3 hit_lc;
			[loop] do {
				uint bword = (lc.z & 2) != 0 ? mask.y : mask.x;
				uint bit   = (((uint)lc.z & 1u) << 4) | ((uint)lc.y << 2) | (uint)lc.x;
				hit_flag   = (bword >> bit) & 1u;
				hit_lc     = lc;
				float  tn  = min(tm.x, min(tm.y, tm.z));
				float3 fm  = float3(tm.x <= tn ? 1.0 : 0.0, tm.y <= tn ? 1.0 : 0.0, tm.z <= tn ? 1.0 : 0.0);
				tm += fm * abs_inv;
				lc += int3(fm) * step_i;
			} while (hit_flag == 0u && (((uint)(lc.x | lc.y | lc.z) & ~3u) == 0u));

			if (hit_flag != 0u) {
				h.hit  = true;
				h.cell = (b << 2) | hit_lc;
				return h;
			}
		}

		float  btn = min(btm.x, min(btm.y, btm.z));
		if (btn >= s_leave) break;
		t_enter    = btn;
		float3 bfm = float3(btm.x <= btn ? 1.0 : 0.0, btm.y <= btn ? 1.0 : 0.0, btm.z <= btn ? 1.0 : 0.0);
		btm += bfm * b_abs_inv;
		b   += int3(bfm) * step_i;
		if (((uint)(b.x | b.y | b.z) & ~15u) != 0u) break;
	}
	return h;
}

#endif
