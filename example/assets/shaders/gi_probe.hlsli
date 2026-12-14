// The GI probes as lit shaders read them, written by gi_trace.hlsl: an L0
// color, and one direction every channel shares, the luminance L1 over L0.
// For light that is never negative that ratio stays within sqrt(3), so it
// fits a biased 8-bit texture.

#ifndef GI_PROBE_HLSLI
#define GI_PROBE_HLSLI

Texture3D<float4> gi_l0    : register(t6);
SamplerState      gi_l0_s  : register(s6);
Texture3D<float4> gi_dir   : register(t7);
SamplerState      gi_dir_s : register(s7);

#define GI_DIR_RANGE 1.7320508 // gi_trace.hlsl encodes with the same

float3 gi_probe_dir(float3 uvw) {
	return gi_dir.SampleLevel(gi_dir_s, uvw, 0).xyz * (2.0 * GI_DIR_RANGE) - GI_DIR_RANGE;
}

// Irradiance at uvw for a surface facing `normal`, before gi_intensity.
// Geomerics non-linear L1 SH avoids negative-lobe ringing and sharpens contrast.
float3 gi_probe_irradiance(float3 uvw, float3 normal) {
	float3 l0   = gi_l0.SampleLevel(gi_l0_s, uvw, 0).rgb;
	float3 R    = gi_dir.SampleLevel(gi_dir_s, uvw, 0).xyz * 2.0 - 1.0;
	float  rlen = min(length(R), 1.0);
	float  q    = rlen > 1e-5 ? saturate(0.5 + 0.5 * dot(R, normal) / rlen) : 0.5;
	float  p    = 1.0 + 2.0 * rlen;
	float  a    = (1.0 - rlen) / (1.0 + rlen);
	return l0 * (0.88623 * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 1e-6), p)));
}

#endif
