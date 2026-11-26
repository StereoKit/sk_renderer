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

StructuredBuffer<uint>    gi_vox        : register(t0);
StructuredBuffer<uint>    gi_occ        : register(t1);
TextureCube<float4>       env_cubemap   : register(t2);
SamplerState              env_cubemap_s : register(s2);
RWTexture3D<float4>       sh_r          : register(u0);
RWTexture3D<float4>       sh_g          : register(u1);
RWTexture3D<float4>       sh_b          : register(u2);
RWStructuredBuffer<uint2> gi_hist       : register(u3); // (probe * history + slot) * 3 + channel, 4 x fp16
RWStructuredBuffer<int4>  gi_sum        : register(u4); // probe * 3 + channel

#include "gi_voxel.hlsli"

uint   slot;         // frame % history
uint   history;
uint   ray_count;    // per probe per frame
float  env_mip;      // cubemap mip for rays that leave the volume
float  env_strength;
float3 vox_per_m;    // voxels per meter on each axis

#define MAX_RADIANCE 4.0
#define FIX          65536.0 // |coefficient| <= ~25, times 65536 * 32 slots stays inside int32
#define PROBE_DIM    32u

float3 _fib_dir(uint index, uint total) {
	float i   = (float)index + 0.5;
	float z   = 1.0 - 2.0 * i / (float)total;
	float r   = sqrt(max(0.0, 1.0 - z * z));
	float phi = 6.28318530718 * frac(i * 0.61803398875);
	return float3(r * cos(phi), r * sin(phi), z);
}

uint2  _pack4  (float4 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)); }
float4 _unpack4(uint2  p) { return float4(f16tof32(p.x), f16tof32(p.x >> 16), f16tof32(p.y), f16tof32(p.y >> 16)); }
int4   _fix    (uint2  p) { return int4(round(_unpack4(p) * FIX)); }

// A group is a 4^3 block of probes (x) times SPLIT ray subsets (y). One thread
// per probe left too few waves to hide each march step's dependent load;
// splitting the rays multiplies them, and the partial sums meet in groupshared.
#define SPLIT 4

groupshared float4 g_part[SPLIT][64][3];
groupshared uint   g_seen[SPLIT][64];

[numthreads(64, SPLIT, 1)]
void cs(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
	uint   lane   = gtid.x, sub = gtid.y;
	uint3  id     = gid * 4u + uint3(lane & 3u, (lane >> 2) & 3u, lane >> 4);
	uint   probe  = id.x + PROBE_DIM * (id.y + PROBE_DIM * id.z);
	float3 p0     = (float3(id) + 0.5) * (float)(GI_VOX / PROBE_DIM); // the probe cell's center, in voxels
	uint   total  = history * ray_count;

	float4 cr = 0, cg = 0, cb = 0;
	uint   seen = 0;
	for (uint r = sub; r < ray_count; r += SPLIT) {
		float3   dir = _fib_dir(slot + r * history, total);
		gi_hit_t h   = gi_trace(p0, normalize(dir * vox_per_m), 1.0, 1e6);
		float3   L;
		if (h.hit) {
			// A backface hit means the probe sits in or behind a solid, and
			// that ray saw nothing of the room: leave it out of the average
			uint word = gi_vox[gi_vox_index(uint3(h.cell))];
			if ((word & gi_faces_wanted(dir)) == 0u) continue;
			L = gi_unpack_radiance(word);
		} else {
			L = env_cubemap.SampleLevel(env_cubemap_s, dir, env_mip).rgb * env_strength;
		}
		L = min(L, MAX_RADIANCE);
		float4 sh = float4(0.28209, 0.48860 * dir.y, 0.48860 * dir.z, 0.48860 * dir.x);
		cr += sh * L.r;
		cg += sh * L.g;
		cb += sh * L.b;
		seen++;
	}
	g_seen[sub][lane]    = seen;
	g_part[sub][lane][0] = cr;
	g_part[sub][lane][1] = cg;
	g_part[sub][lane][2] = cb;
	GroupMemoryBarrierWithGroupSync();
	if (sub != 0u) return;
	[unroll] for (uint j = 1; j < SPLIT; j++) {
		cr   += g_part[j][lane][0];
		cg   += g_part[j][lane][1];
		cb   += g_part[j][lane][2];
		seen += g_seen[j][lane];
	}

	// This slot's SH estimate over the directions that saw the room
	float w  = seen > 0u ? 12.56637 / (float)seen : 0.0;
	uint2 er = _pack4(cr * w), eg = _pack4(cg * w), eb = _pack4(cb * w);

	uint h3 = (probe * history + slot) * 3u;
	uint s3 = probe * 3u;
	int4 sr = gi_sum[s3 + 0u] + _fix(er) - _fix(gi_hist[h3 + 0u]);
	int4 sg = gi_sum[s3 + 1u] + _fix(eg) - _fix(gi_hist[h3 + 1u]);
	int4 sb = gi_sum[s3 + 2u] + _fix(eb) - _fix(gi_hist[h3 + 2u]);
	gi_hist[h3 + 0u] = er;
	gi_hist[h3 + 1u] = eg;
	gi_hist[h3 + 2u] = eb;
	gi_sum [s3 + 0u] = sr;
	gi_sum [s3 + 1u] = sg;
	gi_sum [s3 + 2u] = sb;

	float inv = 1.0 / (FIX * (float)history);
	sh_r[id] = float4(sr) * inv;
	sh_g[id] = float4(sg) * inv;
	sh_b[id] = float4(sb) * inv;
}
