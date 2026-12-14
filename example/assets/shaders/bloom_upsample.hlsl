//--name = bloom_upsample
// 4-tap variance-matched bilinear tent upsample blended with the current mip.

float2 tap_offset;
float  scatter;
float  _pad;

Texture2D    high_tex   : register(t0);
SamplerState high_tex_s : register(s0);
Texture2D    low_tex    : register(t1);
SamplerState low_tex_s  : register(s1);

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
	float2 d = tap_offset;
	float3 upsampled = (
		low_tex.SampleLevel(low_tex_s, input.uv + float2(-d.x, -d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2( d.x, -d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2(-d.x,  d.y), 0).rgb +
		low_tex.SampleLevel(low_tex_s, input.uv + float2( d.x,  d.y), 0).rgb) * 0.25;
	float3 current = high_tex.SampleLevel(high_tex_s, input.uv, 0).rgb;

	return float4(lerp(current, upsampled, scatter), 1.0);
}
