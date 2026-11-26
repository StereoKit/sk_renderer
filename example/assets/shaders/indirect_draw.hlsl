//--name = indirect_draw

#include "common.hlsli"

// Only what the cull pass kept, as the animate pass left it
struct Instance {
	float4 pos_scale; // xyz position, w cube edge length
	float4 color;
};
StructuredBuffer<Instance> drawn : register(t13);

struct vsIn {
	float3 pos  : SV_POSITION;
	float3 norm : NORMAL;
	float2 uv   : TEXCOORD0;
	float4 color: COLOR0;
};
struct psIn {
	float4 pos   : SV_POSITION;
	float4 color : COLOR0;
};

psIn vs(vsIn input, skr_ids_t ids) {
	Instance inst  = drawn[ids.inst];
	float3   world = input.pos * inst.pos_scale.w + inst.pos_scale.xyz;
	float    light = 0.45 + 0.55 * saturate(dot(input.norm, normalize(float3(0.4, 1.0, 0.25))));

	psIn output;
	output.pos   = mul(float4(world, 1), viewproj[ids.view]);
	output.color = float4(inst.color.rgb * light, 1);
	return output;
}

float4 ps(psIn input) : SV_TARGET {
	return input.color;
}
