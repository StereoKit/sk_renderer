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

// Irradiance at uvw for a surface facing `normal`, before gi_intensity
float3 gi_probe_irradiance(float3 uvw, float3 normal) {
	float3 l0 = gi_l0.SampleLevel(gi_l0_s, uvw, 0).rgb;
	return max(l0 * (0.88623 + 1.02333 * dot(gi_probe_dir(uvw), normal)), 0);
}

#endif
