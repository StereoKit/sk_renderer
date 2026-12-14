//--name = pbr_gi

#include "common.hlsli"

///////////////////////////////////////////
// Material Parameters
///////////////////////////////////////////

//--color:color           = 1,1,1,1
//--emission_factor:color = 0,0,0,0
//--tex_trans             = 0,0,1,1

float4 color;
float4 emission_factor;
float4 tex_trans;

///////////////////////////////////////////
// Instance Data
///////////////////////////////////////////

struct Inst {
	float4x4 world;
};
 StructuredBuffer<Inst> inst : register(t12);

///////////////////////////////////////////
// Shadow Buffer (b13)
///////////////////////////////////////////

cbuffer ShadowBuffer : register(b13, space0) {
	float4x4 shadow_transform;
	float3   light_direction;
	float    shadow_bias;
	float3   light_color;
	float    shadow_pixel_size;
};

///////////////////////////////////////////
// GI Probe Buffer (b12)
///////////////////////////////////////////

cbuffer GIBuffer : register(b12, space0) {
	float3 gi_volume_min;
	float  gi_intensity;
	float3 gi_volume_inv; // 1.0 / (volume_max - volume_min)
	float  _gi_pad;
};

///////////////////////////////////////////
// Textures
///////////////////////////////////////////

Texture2D    albedo_tex   : register(t1);
SamplerState albedo_tex_s : register(s1);

Texture2D    emission_tex   : register(t0);
SamplerState emission_tex_s : register(s0);

#include "gi_probe.hlsli"

// Shadow map (t14/s14)
Texture2D              shadow_map         : register(t14);
SamplerComparisonState shadow_map_sampler : register(s14);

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
	float4 pos        : SV_POSITION;
	float3 normal     : NORMAL0;
	float2 uv         : TEXCOORD0;
	float4 color      : COLOR0;
	float3 gi_uvw     : TEXCOORD1;  // pre-computed GI probe UVW
	float4 shadow_uv  : TEXCOORD2;  // .xyz = shadow coords, .w = ndotl
};

///////////////////////////////////////////
// Vertex Shader
///////////////////////////////////////////

psIn vs(vsIn input, skr_ids_t ids) {
	psIn output;

	float3 world_pos = mul(float4(input.pos, 1), inst[ids.inst].world).xyz;
	float3 normal    = normalize(mul(float4(input.norm, 0), inst[ids.inst].world).xyz);
	output.pos       = mul(float4(world_pos, 1), viewproj[ids.view]);
	output.normal    = normal;
	output.uv        = (input.uv * tex_trans.zw) + tex_trans.xy;
	output.color     = input.color * color;

	// GI probe UVW, half a probe cell out along the normal, so trilinear
	// blends the probes in front of the surface rather than those inside it
	output.gi_uvw = (world_pos - gi_volume_min) * gi_volume_inv + normal * (0.5 / 32.0);

	// Shadow map projection + ndotl (reused in PS for diffuse lighting)
	float  ndotl = dot(normal, light_direction);
	float  slope = saturate(min(1.0, sqrt(1.0 - ndotl * ndotl) / max(0.001, ndotl)));
	float3 bias  = normal * (shadow_bias * slope);
	float4 shadow_pos  = mul(float4(world_pos + bias, 1), shadow_transform);
	output.shadow_uv   = float4(shadow_pos.xy * float2(0.5, -0.5) + 0.5, shadow_pos.z / shadow_pos.w, ndotl);

	return output;
}

///////////////////////////////////////////
// Shadow Sampling
///////////////////////////////////////////

// 4-tap 3x3 tent PCF via hardware 2x2 comparison filtering (Castaño / The Witness)
float shadow_factor_pcf3(float3 uv, float scale) {
	float  px   = shadow_pixel_size * scale;
	float2 uv_t = uv.xy / px + 0.5;
	float2 base = floor(uv_t);
	float2 f    = uv_t - base;
	float2 uw   = float2(3.0 - 2.0 * f.x, 1.0 + 2.0 * f.x);
	float2 vw   = float2(3.0 - 2.0 * f.y, 1.0 + 2.0 * f.y);
	float2 u    = float2((2.0 - f.x) / uw.x - 1.0, f.x / uw.y + 1.0);
	float2 v    = float2((2.0 - f.y) / vw.x - 1.0, f.y / vw.y + 1.0);
	float2 o    = (base - 0.5) * px;
	u *= px;
	v *= px;

	float sum = 0.0;
	sum += uw.x * vw.x * shadow_map.SampleCmpLevelZero(shadow_map_sampler, o + float2(u.x, v.x), uv.z);
	sum += uw.y * vw.x * shadow_map.SampleCmpLevelZero(shadow_map_sampler, o + float2(u.y, v.x), uv.z);
	sum += uw.x * vw.y * shadow_map.SampleCmpLevelZero(shadow_map_sampler, o + float2(u.x, v.y), uv.z);
	sum += uw.y * vw.y * shadow_map.SampleCmpLevelZero(shadow_map_sampler, o + float2(u.y, v.y), uv.z);
	return sum * (1.0 / 16.0);
}

///////////////////////////////////////////
// Pixel Shader
///////////////////////////////////////////

float4 ps(psIn input) : SV_TARGET {
	float4 albedo   = albedo_tex.Sample(albedo_tex_s, input.uv) * input.color;
	float3 emissive = 0;
	if (any(emission_factor.rgb > 0.0)) {
		emissive = emission_tex.Sample(emission_tex_s, input.uv).rgb * emission_factor.rgb;
	}

	// GI probe irradiance (UVW pre-computed in VS)
	float3 irradiance = gi_probe_irradiance(saturate(input.gi_uvw), normalize(input.normal)) * gi_intensity;

	// Shadow (ndotl from VS via shadow_uv.w)
	float ndotl  = input.shadow_uv.w;
	float shadow = 0.0;
	if (ndotl > 0.0) {
		shadow = shadow_factor_pcf3(input.shadow_uv.xyz, 1.0);
	}

	float3 lit = albedo.rgb * (irradiance + light_color * (saturate(ndotl) * shadow)) + emissive;
	return float4(lit, albedo.a);
}
