//--name = bloom_composite
// Fullscreen blit that fuses the final upsample (mip 1 -> mip 0) with additive
// scene composite, avoiding an extra half-res write and readback pass.

float2 uv_scale;
float2 uv_clamp;
float2 tap_offset;
float  scatter;
float  bloom_strength;

Texture2D    scene_tex   : register(t0);
SamplerState scene_tex_s : register(s0);
Texture2D    high_tex    : register(t1);
SamplerState high_tex_s  : register(s1);
Texture2D    low_tex     : register(t2);
SamplerState low_tex_s   : register(s2);

struct psIn {
	float4 pos : SV_POSITION;
	float2 uv  : TEXCOORD0;
};

psIn vs(uint id : SV_VertexID) {
	psIn o;
	o.uv  = float2(id & 2, (id << 1) & 2);
	o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
	return o;
}

float4 ps(psIn input) : SV_TARGET {
	float2 scene_uv = min(input.uv * uv_scale, uv_clamp);
	float4 scene    = scene_tex.SampleLevel(scene_tex_s, scene_uv, 0);
	float3 high     = high_tex.SampleLevel(high_tex_s, input.uv, 0).rgb;

	float2 d   = tap_offset;
	float3 low = (
		low_tex.SampleLevel(low_tex_s, input.uv + float2(-d.x, -d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2( d.x, -d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2(-d.x,  d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2( d.x,  d.y), 0).rgb) * 0.25;

	float3 bloom = lerp(high, low, scatter);
	return float4(scene.rgb + bloom * bloom_strength, scene.a);
}
