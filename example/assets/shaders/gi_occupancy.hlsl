//--name = gi_occupancy

// Builds the linear level-1 brick occupancy mask (1 bit per brick, 128 uints)
// from level 0, and precomputes this frame's ray table (directions, reciprocals,
// face masks, and environment cubemap taps) once for all probes.

RWStructuredBuffer<uint>     gi_occ        : register(u0);
TextureCube<float4>          env_cubemap   : register(t0);
SamplerState                 env_cubemap_s : register(s0);

#include "gi_voxel.hlsli"

RWStructuredBuffer<gi_ray_t> gi_rays       : register(u1);

uint   slot;
uint   history;
uint   ray_count;
uint   env_mip;
float  env_strength;
float3 vox_per_m;

float3 _fib_dir(uint index, uint total) {
	float i   = (float)index + 0.5;
	float z   = 1.0 - 2.0 * i / (float)total;
	float r   = sqrt(max(0.0, 1.0 - z * z));
	float phi = 6.28318530718 * frac(i * 0.61803398875);
	return float3(r * cos(phi), r * sin(phi), z);
}

groupshared uint g_mask[2];

[numthreads(16, 4, 1)]
void cs(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
	if (gi < 2u) g_mask[gi] = 0u;
	GroupMemoryBarrierWithGroupSync();

	uint3 b    = uint3(gtid.x, gid.y * 4u + gtid.y, gid.z);
	uint  bidx = gi_brick_index(b);
	uint  w0   = bidx << 1;
	if ((gi_occ[w0] | gi_occ[w0 + 1u]) != 0u)
		InterlockedOr(g_mask[gtid.y >> 1], 1u << (gtid.x | ((gtid.y & 1u) << 4)));
	GroupMemoryBarrierWithGroupSync();

	if (gi < 2u)
		gi_occ[GI_OCC_L1 + (gid.z << 3) + (gid.y << 1) + gi] = g_mask[gi];

	// Group 0 also populates this frame's ray table once instead of per probe group
	if ((gid.y | gid.z) == 0u && gi < ray_count) {
		float3 dir = _fib_dir(slot + gi * history, history * ray_count);
		float3 vd  = normalize(dir * vox_per_m);
		float3 sgn = float3(vd.x < 0 ? -1 : 1, vd.y < 0 ? -1 : 1, vd.z < 0 ? -1 : 1);
		float3 d   = float3(abs(vd.x) < 1e-8 ? sgn.x * 1e-8 : vd.x,
		                    abs(vd.y) < 1e-8 ? sgn.y * 1e-8 : vd.y,
		                    abs(vd.z) < 1e-8 ? sgn.z * 1e-8 : vd.z);
		gi_ray_t r;
		r.dir_faces = float4(dir, asfloat(gi_faces_wanted(dir)));
		r.ray       = float4(d, 0);
		r.inv       = float4(1.0 / d, 0);
		r.env       = float4(env_cubemap.SampleLevel(env_cubemap_s, dir, (float)env_mip).rgb * env_strength, 0);
		gi_rays[gi] = r;
	}
}
