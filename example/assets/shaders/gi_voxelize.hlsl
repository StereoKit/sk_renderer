//--name = gi_voxelize
//--color:color           = 1,1,1,1
//--emission_factor:color = 0,0,0,0
//--tex_trans             = 0,0,1,1

// Voxelizes the scene in one raster pass. The scene draws once through three
// orthographic views, one per axis, into a throwaway target with one pixel
// per voxel; each fragment keeps only the view down its triangle's dominant
// axis, so every triangle lands once. A fragment lights itself (sun, shadow,
// previous-frame GI bounce, and emission) and merges into the voxel volume.

#include "common.hlsli"

float4 color;
float4 emission_factor;
float4 tex_trans;

struct Inst {
	float4x4 world;
};
StructuredBuffer<Inst> inst : register(t12);

cbuffer GIBuffer : register(b12, space0) {
	float3 gi_volume_min;
	float  gi_intensity;
	float3 gi_volume_inv; // 1.0 / (volume_max - volume_min)
	float  gi_bounce;
};

cbuffer ShadowBuffer : register(b13, space0) {
	float4x4 shadow_transform;
	float3   light_direction;
	float    shadow_bias;
	float3   light_color;
	float    shadow_pixel_size;
};

Texture2D              emission_tex       : register(t0);
SamplerState           emission_tex_s     : register(s0);
Texture2D              albedo_tex         : register(t1);
SamplerState           albedo_tex_s       : register(s1);
Texture2D              shadow_map         : register(t14);
SamplerComparisonState shadow_map_sampler : register(s14);

#include "gi_probe.hlsli"

RWStructuredBuffer<uint> gi_vox : register(u2);
RWStructuredBuffer<uint> gi_occ : register(u3);

#include "gi_voxel.hlsli"

struct vsIn {
	float3 pos   : SV_POSITION;
	float3 norm  : NORMAL0;
	float2 uv    : TEXCOORD0;
	float4 color : COLOR0;
};

struct psIn {
	float4 pos       : SV_POSITION;
	float3 world     : TEXCOORD0;
	float3 normal    : NORMAL0;
	float2 uv        : TEXCOORD1;
	float4 color     : COLOR0;
	float3 shadow_uv : TEXCOORD2;
	nointerpolation uint view : TEXCOORD3;
};

psIn vs(vsIn input, skr_ids_t ids) {
	psIn o;
	float3 world = mul(float4(input.pos, 1), inst[ids.inst].world).xyz;
	o.pos    = mul(float4(world, 1), viewproj[ids.view]);
	o.world  = world;
	o.normal = normalize(mul(float4(input.norm, 0), inst[ids.inst].world).xyz);
	o.uv     = input.uv * tex_trans.zw + tex_trans.xy;
	o.color  = input.color * color;
	o.view   = ids.view;

	float  ndotl = dot(o.normal, light_direction);
	float  slope = saturate(min(1.0, sqrt(1.0 - ndotl * ndotl) / max(0.001, ndotl)));
	float4 shadow_pos = mul(float4(world + o.normal * (shadow_bias * slope), 1), shadow_transform);
	o.shadow_uv = float3(shadow_pos.xy * float2(0.5, -0.5) + 0.5, shadow_pos.z / shadow_pos.w);
	return o;
}

float4 ps(psIn input) : SV_TARGET {
	// The triangle's dominant axis, from derivatives rather than the
	// interpolated normal, picks the one view that keeps it
	float3 fn       = abs(cross(ddx(input.world), ddy(input.world)));
	uint   dominant = fn.x >= fn.y && fn.x >= fn.z ? 0u : (fn.y >= fn.z ? 1u : 2u);
	if (dominant != input.view) discard;

	float3 uvw_vox = (input.world - gi_volume_min) * gi_volume_inv;
	int3   v       = int3(floor(uvw_vox * (float)GI_VOX));
	if (any(asuint(v) >= GI_VOX)) discard;

	// A voxel wants averages, not detail: one filtered shadow tap, albedo
	// from the 8x8 mip, plus previous-frame GI for energy-conserving multi-bounce
	float3 n      = normalize(input.normal);
	float  ndotl  = dot(n, light_direction);
	float  shadow = 0.0;
	[branch] if (ndotl > 0.0) {
		shadow = shadow_map.SampleCmpLevelZero(shadow_map_sampler, input.shadow_uv.xy, input.shadow_uv.z);
	}
	uint   width, height, mips;
	albedo_tex.GetDimensions(0, width, height, mips);
	float3 albedo = albedo_tex.SampleLevel(albedo_tex_s, input.uv, max((float)mips - 4.0, 0.0)).rgb * input.color.rgb;
	float3 bounce = 0;
	[branch] if (gi_bounce > 0.0) {
		bounce = gi_probe_irradiance(saturate(uvw_vox + n * (0.5 / 32.0)), n) * gi_bounce;
	}
	float3 lit = albedo * (light_color * (saturate(ndotl) * shadow) + bounce);
	if (any(emission_factor.rgb > 0.0)) {
		lit += emission_tex.SampleLevel(emission_tex_s, input.uv, 0).rgb * emission_factor.rgb;
	}

	// The max keeps one fragment whole; face bits gather over all of them, so
	// the loser's are OR-ed back in
	uint word  = gi_pack_radiance(lit, gi_faces_of(n));
	uint index = gi_vox_index(uint3(v));
	uint prior;
	InterlockedMax(gi_vox[index], word, prior);
	uint missing = min(prior, word) & ~max(prior, word) & 63u;
	if (missing != 0u) InterlockedOr(gi_vox[index], missing);
	InterlockedOr(gi_occ[gi_occ0_word(uint3(v))], gi_occ0_bit(uint3(v)));
	return 0;
}
