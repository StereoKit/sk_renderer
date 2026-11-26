//--name = gi_debug
//--debug_mode = 0

// Debug visualization shader for GI light probes.
// Renders instanced spheres colored by the SH irradiance at each probe position.
// debug_mode: 0=SH irradiance, 1=face mask, 2=raw L0, 3=SH detail,
//             4=voxel radiance, 5=voxel opacity

#include "common.hlsli"

uint debug_mode;

///////////////////////////////////////////
// Instance Data
///////////////////////////////////////////

struct Inst {
	float4 pos_scale; // xyz=position, w=uniform scale
};
StructuredBuffer<Inst> inst : register(t12, space0);

///////////////////////////////////////////
// GI Probe Buffer (b12)
///////////////////////////////////////////

cbuffer GIBuffer : register(b12, space0) {
	float3 gi_volume_min;
	float  gi_intensity;
	float3 gi_volume_inv; // 1.0 / (volume_max - volume_min)
	float  _gi_pad;
};

#include "gi_probe.hlsli"

///////////////////////////////////////////
// Vertex/Pixel Shader I/O
///////////////////////////////////////////

struct vsIn {
	float3 pos   : SV_POSITION;
	float3 norm  : NORMAL0;
	float2 uv    : TEXCOORD0;
	float4 color : COLOR0;
};

struct psIn {
	float4 pos       : SV_POSITION;
	float3 normal    : NORMAL0;
	float3 world_pos : TEXCOORD0;
};

///////////////////////////////////////////
// Vertex Shader
///////////////////////////////////////////

psIn vs(vsIn input, skr_ids_t ids) {
	psIn output;

	float  scale = inst[ids.inst].pos_scale.w;
	float3 center = inst[ids.inst].pos_scale.xyz;
	output.world_pos = input.pos * scale + center;
	output.pos       = mul(float4(output.world_pos, 1), viewproj[ids.view]);
	output.normal    = input.norm; // uniform scale, normal unchanged
	return output;
}

///////////////////////////////////////////
// Pixel Shader
///////////////////////////////////////////

float4 ps(psIn input) : SV_TARGET {
	// World position -> probe volume UVW [0,1]
	float3 uvw = (input.world_pos - gi_volume_min) * gi_volume_inv;
	uvw = saturate(uvw);

	// Mode 1: the L0 color (ambient, direction-independent)
	if (debug_mode == 1) {
		return float4(gi_l0.SampleLevel(gi_l0_s, uvw, 0).rgb, 1.0);
	}

	// Mode 2: the shared direction, xyz as rgb around mid gray
	if (debug_mode == 2) {
		return float4(gi_probe_dir(uvw) / (2.0 * GI_DIR_RANGE) + 0.5, 1.0);
	}

	// Mode 0 (default): irradiance for the sphere's surface normal
	return float4(gi_probe_irradiance(uvw, input.normal) * gi_intensity, 1.0);
}
