// Steps values from one buffer to another for scene_tex_copy's indirect dispatch
// check. With a STEP_MUL of 1 it's a plain copy, which is how the args get written.

[[vk::constant_id(0)]] const uint STEP_MUL = 3;

StructuredBuffer<uint>   input  : register(t1);
RWStructuredBuffer<uint> output : register(u2);

uint count;
uint start; // first element read
uint add;

[numthreads(4, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	if (id.x < count)
		output[id.x] = input[start + id.x] * STEP_MUL + add;
}
