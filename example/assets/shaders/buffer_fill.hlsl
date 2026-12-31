// Writes a deterministic pattern for scene_tex_copy's buffer readback checks.
// The seed is a spec constant, so the values show which pipeline wrote them.

[[vk::constant_id(0)]] const uint FILL_SEED = 42;

RWStructuredBuffer<uint> output : register(u1);

uint count;
uint start; // first element written

[numthreads(64, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	if (id.x < count)
		output[start + id.x] = id.x * 2654435761u + FILL_SEED;
}
