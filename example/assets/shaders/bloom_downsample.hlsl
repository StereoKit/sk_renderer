//--name = bloom_downsample
// 5-tap Dual-Kawase [1,3,3,1] bilinear downsample. FIRST_PASS specializes pass 0
// with soft-knee prefilter, viewport clamping, and Karis average.

[[vk::constant_id(0)]] const bool FIRST_PASS = false;

float4 uv_bounds;       // xy = uv_scale, zw = uv_max (FIRST_PASS only)
float4 curve;           // x = threshold, y = threshold - knee, z = 2*knee, w = 0.25/knee
float2 src_texel_size;
float2 _pad;

Texture2D    source_tex   : register(t0);
SamplerState source_tex_s : register(s0);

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

float _luma(float3 c) {
	return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 _prefilter(float3 c) {
	float br   = max(c.r, max(c.g, c.b));
	float rq   = clamp(br - curve.y, 0.0, curve.z);
	float soft = rq * rq * curve.w;
	float w    = max(soft, br - curve.x) / max(br, 1e-5);
	return c * w;
}

float3 _tap(float2 uv, float2 offset) {
	if (FIRST_PASS) {
		float3 c = source_tex.SampleLevel(source_tex_s, min(uv + offset, uv_bounds.zw), 0).rgb;
		return _prefilter(c);
	}
	return source_tex.SampleLevel(source_tex_s, uv + offset, 0).rgb;
}

// 5 bilinear taps (center + 4 corners at +-1 texel) form a [1,3,3,1] tent over 4x4 texels
float4 ps(psIn input) : SV_TARGET {
	float2 uv = FIRST_PASS ? (input.uv * uv_bounds.xy) : input.uv;
	float2 t  = src_texel_size;

	float3 c  = _tap(uv, float2( 0.0,  0.0));
	float3 tl = _tap(uv, float2(-t.x, -t.y));
	float3 tr = _tap(uv, float2( t.x, -t.y));
	float3 bl = _tap(uv, float2(-t.x,  t.y));
	float3 br = _tap(uv, float2( t.x,  t.y));

	float3 result;
	if (FIRST_PASS) {
		float wc  = 0.5   / (1.0 + _luma(c));
		float wtl = 0.125 / (1.0 + _luma(tl));
		float wtr = 0.125 / (1.0 + _luma(tr));
		float wbl = 0.125 / (1.0 + _luma(bl));
		float wbr = 0.125 / (1.0 + _luma(br));
		result    = (c * wc + tl * wtl + tr * wtr + bl * wbl + br * wbr) / max(wc + wtl + wtr + wbl + wbr, 1e-5);
	} else {
		result = c * 0.5 + (tl + tr + bl + br) * 0.125;
	}

	return float4(result, 1.0);
}
