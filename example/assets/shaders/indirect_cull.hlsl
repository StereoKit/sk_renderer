//--name = indirect_cull

// One thread per instance: instances inside any view's frustum append their
// index to the visible list and count themselves into the draw arguments.

struct Instance {
	float4 pos_scale; // xyz position, w cube edge length
	float4 color;
};
StructuredBuffer<Instance> instances : register(t0);
RWStructuredBuffer<uint>   visible   : register(u0);
RWStructuredBuffer<uint>   args      : register(u1); // skr_draw_indexed_args_t, as uints

float4x4 cull_viewproj[2];
uint     view_count;
uint     instance_count;
uint     cull_enabled;
float    bob_height;

// With row vectors, clip = mul(p, m), so each clip component comes from a
// column of m. The side planes need w +- x and w +- y.
bool in_frustum(float4x4 m, float3 center, float radius) {
	float4 col_x = float4(m[0][0], m[1][0], m[2][0], m[3][0]);
	float4 col_y = float4(m[0][1], m[1][1], m[2][1], m[3][1]);
	float4 col_w = float4(m[0][3], m[1][3], m[2][3], m[3][3]);
	float4 planes[4] = { col_w + col_x, col_w - col_x, col_w + col_y, col_w - col_y };
	for (uint i = 0; i < 4; i++) {
		float4 p = planes[i] / length(planes[i].xyz);
		if (dot(p.xyz, center) + p.w < -radius) return false;
	}
	return true;
}

[numthreads(64, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	if (id.x >= instance_count) return;

	Instance inst   = instances[id.x];
	float    radius = inst.pos_scale.w * 0.8661 + bob_height; // half a cube's diagonal, plus where animate may move it
	bool     keep   = cull_enabled == 0;
	for (uint v = 0; v < view_count && !keep; v++)
		keep = in_frustum(cull_viewproj[v], inst.pos_scale.xyz, radius);
	if (!keep) return;

	uint slot;
	InterlockedAdd(args[1], 1, slot);
	visible[slot] = id.x;
}
