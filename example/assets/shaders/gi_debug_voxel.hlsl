//--name = gi_debug_voxel

// Shows the voxel volume by marching an eye ray per pixel through the
// occupancy pyramid, the same trace the probes use. Drawn as the volume's
// box, unculled, so it works from inside the volume too.

#include "common.hlsli"

struct Inst {
	float4x4 world;
};
StructuredBuffer<Inst> inst : register(t12);

cbuffer GIBuffer : register(b12, space0) {
	float3 gi_volume_min;
	float  gi_intensity;
	float3 gi_volume_inv; // 1.0 / (volume_max - volume_min)
	float  _gi_pad;
};

StructuredBuffer<uint> gi_vox : register(t2);
StructuredBuffer<uint> gi_occ : register(t3);

#include "gi_voxel.hlsli"

struct vsIn {
	float3 pos   : SV_POSITION;
	float3 norm  : NORMAL0;
	float2 uv    : TEXCOORD0;
	float4 color : COLOR0;
};

struct psIn {
	float4 pos   : SV_POSITION;
	float3 world : TEXCOORD0;
	nointerpolation uint view : TEXCOORD1;
};

psIn vs(vsIn input, skr_ids_t ids) {
	psIn o;
	o.world = mul(float4(input.pos, 1), inst[ids.inst].world).xyz;
	o.pos   = mul(float4(o.world, 1), viewproj[ids.view]);
	o.view  = ids.view;
	return o;
}

float4 ps(psIn input) : SV_TARGET {
	float3 to_vox = gi_volume_inv * (float)GI_VOX;
	float3 p0     = (cam_pos[input.view].xyz - gi_volume_min) * to_vox;
	float3 p1     = (input.world             - gi_volume_min) * to_vox;
	float3 dir    = normalize(p1 - p0);

	gi_hit_t h = gi_trace(p0, dir, 0.0, 1e6);
	if (!h.hit) discard;

	// Radiance, plus a little shading by which way the voxel's surfaces face
	// so unlit voxels still read as shapes
	uint   word  = gi_vox[gi_vox_index(uint3(h.cell))];
	float3 faces = float3((word & 3u) != 0u, (word & 12u) != 0u, (word & 48u) != 0u);
	return float4(gi_unpack_radiance(word) + 0.04 + faces * 0.03, 1);
}
