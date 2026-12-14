//--name = gi_trace

// Updates every probe every frame with a fixed sample pattern, so a static
// scene settles on an exact value instead of wandering. Directions come from
// one history * ray_count point Fibonacci sphere: history slot k always traces
// points {k + r * history}, so the slots together cover every point once and
// the published value is their exact mean. Every probe uses the same spiral:
// rotating it per probe turned the pattern's error into splotches at probe
// spacing, while a shared one errs alike in neighbours, and traces coherently.
//
// The mean is a fixed-point running sum: a frame adds its slot's new value and
// subtracts the one it replaces, both through the same stored fp16 bits, so
// the sum can't drift the way a float one would.

StructuredBuffer<uint>     gi_vox  : register(t0);
StructuredBuffer<uint>     gi_occ  : register(t1);
// Published as gi_probe.hlsli reads it
[[vk::image_format("r11f_g11f_b10f")]] RWTexture3D<float3> gi_l0  : register(u0);
[[vk::image_format("rgba8")]]          RWTexture3D<float4> gi_dir : register(u1);
RWStructuredBuffer<uint>   gi_hist : register(u3); // slot-major, SoA, brick-major, 2 words/slot
RWStructuredBuffer<int2>   gi_sum  : register(u4); // SoA, brick-major fixed-point sums

#include "gi_voxel.hlsli"

StructuredBuffer<gi_ray_t> gi_rays : register(t2);

uint slot;      // frame % history
uint history;
uint ray_count; // per probe per frame

#define MAX_RADIANCE 4.0
#define FIX          65536.0 // |value| <= ~25, times 65536 * 32 slots stays inside int32
#define PROBE_DIM    32u
#define PROBE_COUNT  (PROBE_DIM * PROBE_DIM * PROBE_DIM)
#define GI_DIR_RANGE 1.7320508 // gi_probe.hlsli decodes with the same
#define LUM_WEIGHTS  float3(0.2126, 0.7152, 0.0722)

// Pack L0 (9/9/9 unsigned) and L1 (10/10/10 signed, two's complement so 0
// decodes to exact 0) under one 5-bit shared exponent into 2 words
void _pack_slot(float3 l0, float3 l1, out uint w0, out uint w1) {
	l0 = max(l0, 0.0);
	float peak    = max(max(l0.r, l0.g), max(l0.b, 1e-6));
	float l1_peak = max(abs(l1.x), max(abs(l1.y), abs(l1.z))) * 0.5;
	float ex      = clamp(ceil(log2(max(peak, l1_peak))) + 16.0, 0.0, 31.0);
	float inv_s   = exp2(16.0 - ex);
	uint3 q0      = uint3(saturate(l0 * inv_s) * 511.0 + 0.5);
	int3  q1      = int3(round(clamp(l1 * (inv_s * 0.5), -1.0, 1.0) * 511.0));
	w0 = ((uint)ex << 27) | (q0.r << 18) | (q0.g << 9) | q0.b;
	w1 = ((uint)(q1.z & 1023) << 20) | ((uint)(q1.y & 1023) << 10) | (uint)(q1.x & 1023);
}

void _unpack_fix(uint w0, uint w1, out int3 f0, out int3 f1) {
	float  s  = exp2((float)(w0 >> 27) - 16.0) * (FIX / 511.0);
	float3 c0 = float3((w0 >> 18) & 511u, (w0 >> 9) & 511u, w0 & 511u);
	int3   i1 = int3(int(w1 << 22) >> 22, int(w1 << 12) >> 22, int(w1 << 2) >> 22);
	f0 = int3(round(c0 * s));
	f1 = int3(round(float3(i1) * (2.0 * s)));
}

#define SPLIT 1

#if SPLIT > 1
groupshared float4 g_l0[SPLIT][64]; // rgb = radiance sum, w = seen ray count
groupshared float3 g_l1[SPLIT][64]; // luminance-weighted direction sum
#endif
groupshared uint g_occ_l1[128]; // entire 512 B linear level-1 brick occupancy

gi_hit_t _trace_cached(float3 p0, float3 d, float3 inv) {
	gi_hit_t h;
	h.hit  = false;
	h.cell = 0;

	float3 abs_inv   = abs(inv);
	float3 b_abs_inv = abs_inv * 4.0;
	float3 fwd       = step(0, d);
	int3   step_i    = int3(d.x < 0 ? -1 : 1, d.y < 0 ? -1 : 1, d.z < 0 ? -1 : 1);

	float  t_enter = 1.0001;
	int3   c0      = int3(floor(p0 + t_enter * d));
	if (any(uint3(c0) >= GI_VOX)) return h;

	int3   b   = c0 >> 2;
	float3 btm = ((float3(b) + fwd) * 4.0 - p0) * inv;

	[loop] for (uint iter = 0u; iter < 48u && (((uint)(b.x | b.y | b.z) & ~15u) == 0u); iter++) {
		uint bidx = gi_brick_index(uint3(b));
		if (((g_occ_l1[bidx >> 5] >> (bidx & 31u)) & 1u) != 0u) {
			uint   w0   = bidx << 1;
			uint2  mask = uint2(gi_occ[w0], gi_occ[w0 + 1u]);
			int3   lc   = clamp(int3(floor(p0 + t_enter * d)) - (b << 2), 0, 3);
			int3   rem  = int3(step_i.x > 0 ? 3 - lc.x : lc.x,
			                   step_i.y > 0 ? 3 - lc.y : lc.y,
			                   step_i.z > 0 ? 3 - lc.z : lc.z);
			float3 tm   = btm - float3(rem) * abs_inv;
			// Pack local voxel coords with guard bits at 2, 5, 8 (mask 0x124)
			uint   lc_p = (uint)lc.x | ((uint)lc.y << 3) | ((uint)lc.z << 6);
			int    spx  = step_i.x;
			int    spy  = step_i.y << 3;
			int    spz  = step_i.z << 6;

			uint hit_flag;
			uint hit_p;
			[loop] do {
				uint bword = (lc_p & 128u) != 0u ? mask.y : mask.x;
				uint bit   = (lc_p & 3u) | ((lc_p & 24u) >> 1) | ((lc_p & 64u) >> 2);
				hit_flag   = (bword >> bit) & 1u;
				hit_p      = lc_p;
				float tn   = min(tm.x, min(tm.y, tm.z));
				bool  mx   = tm.x <= tn;
				bool  my   = tm.y <= tn;
				bool  mz   = tm.z <= tn;
				tm.x += mx ? abs_inv.x : 0.0;
				tm.y += my ? abs_inv.y : 0.0;
				tm.z += mz ? abs_inv.z : 0.0;
				lc_p  = (uint)((int)lc_p + (mx ? spx : 0) + (my ? spy : 0) + (mz ? spz : 0));
			} while (hit_flag == 0u && (lc_p & 0x124u) == 0u);

			if (hit_flag != 0u) {
				h.hit  = true;
				h.cell = (b << 2) | int3(hit_p & 3u, (hit_p >> 3) & 3u, (hit_p >> 6) & 3u);
				return h;
			}
		}

		float  btn = min(btm.x, min(btm.y, btm.z));
		t_enter    = btn;
		float3 bfm = float3(btm.x <= btn ? 1.0 : 0.0, btm.y <= btn ? 1.0 : 0.0, btm.z <= btn ? 1.0 : 0.0);
		btm += bfm * b_abs_inv;
		b   += int3(bfm) * step_i;
	}
	return h;
}

[numthreads(64, SPLIT, 1)]
void cs(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
	[unroll] for (uint i = gi; i < 128u; i += 64u * SPLIT) {
		g_occ_l1[i] = gi_occ[GI_OCC_L1 + i];
	}
	GroupMemoryBarrierWithGroupSync();

	uint   lane  = gtid.x, sub = gtid.y;
	uint3  id    = gid * 4u + uint3(lane & 3u, (lane >> 2) & 3u, lane >> 4);
	// Brick-major probe index so a wave's 64 probes hit contiguous memory
	uint   probe = ((gid.x + (PROBE_DIM / 4u) * (gid.y + (PROBE_DIM / 4u) * gid.z)) << 6) | lane;
	float3 p0    = (float3(id) + 0.5) * (float)(GI_VOX / PROBE_DIM);

	float3 sum_l0 = 0;
	float3 sum_l1 = 0;
	float  seen   = 0;
	for (uint r = sub; r < ray_count; r += SPLIT) {
		gi_ray_t ray = gi_rays[r];
		gi_hit_t h   = _trace_cached(p0, ray.ray.xyz, ray.inv.xyz);
		float3   L   = ray.env.xyz;
		if (h.hit) {
			// A backface hit means the probe sits in or behind a solid, and
			// that ray saw nothing of the room: leave it out of the average
			uint word = gi_vox[gi_vox_index(uint3(h.cell))];
			if ((word & asuint(ray.dir_faces.w)) == 0u) continue;
			L = gi_unpack_radiance(word);
		}
		L = min(L, MAX_RADIANCE);
		sum_l0 += L;
		sum_l1 += ray.dir_faces.xyz * dot(L, LUM_WEIGHTS);
		seen   += 1.0;
	}
#if SPLIT > 1
	g_l0[sub][lane] = float4(sum_l0, seen);
	g_l1[sub][lane] = sum_l1;
	GroupMemoryBarrierWithGroupSync();
	if (sub != 0u) return;
#endif

	// Read all history and sums before writing so stores don't serialize loads
	uint h_base = slot * 2u * PROBE_COUNT + probe;
	uint old_w0 = gi_hist[h_base];
	uint old_w1 = gi_hist[h_base + PROBE_COUNT];
	int2 sum0   = gi_sum [probe];
	int2 sum1   = gi_sum [probe + PROBE_COUNT];
	int2 sum2   = gi_sum [probe + PROBE_COUNT * 2u];

#if SPLIT > 1
	[unroll] for (uint j = 1; j < SPLIT; j++) {
		float4 pl0 = g_l0[j][lane];
		sum_l0 += pl0.rgb;
		seen   += pl0.w;
		sum_l1 += g_l1[j][lane];
	}
#endif

	// Clamp denominator to half the rays so a probe buried inside a wall with
	// only 1-2 escaping rays can't amplify them and leak sky light through solids
	float  w  = seen > 0.0 ? 12.56637 / max(seen, (float)ray_count * 0.5) : 0.0;
	float3 l0 = sum_l0 * (0.28209 * w);
	float3 l1 = sum_l1 * (0.48860 * w);
	uint   new_w0, new_w1;
	_pack_slot(l0, l1, new_w0, new_w1);

	int3 new_f0, new_f1, old_f0, old_f1;
	_unpack_fix(new_w0, new_w1, new_f0, new_f1);
	_unpack_fix(old_w0, old_w1, old_f0, old_f1);

	sum0 = sum0 + new_f0.rg                - old_f0.rg;
	sum1 = sum1 + int2(new_f0.b, new_f1.x) - int2(old_f0.b, old_f1.x);
	sum2 = sum2 + new_f1.yz                - old_f1.yz;
	gi_hist[h_base]                   = new_w0;
	gi_hist[h_base + PROBE_COUNT]     = new_w1;
	gi_sum [probe]                    = sum0;
	gi_sum [probe + PROBE_COUNT]      = sum1;
	gi_sum [probe + PROBE_COUNT * 2u] = sum2;

	float  inv  = 1.0 / (FIX * (float)history);
	float3 m0   = float3(sum0, sum1.x) * inv;
	float3 m1   = float3(sum1.y, sum2) * inv;
	float  lum0 = dot(m0, LUM_WEIGHTS);
	float3 dir  = lum0 > 1e-6 ? m1 / lum0 : 0;
	gi_l0 [id] = max(m0, 0);
	gi_dir[id] = float4(saturate(dir * (0.5 / GI_DIR_RANGE) + 0.5), 1);
}
