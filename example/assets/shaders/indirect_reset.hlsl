//--name = indirect_reset

// Starts a frame's culling: the draw arguments the indirect draw will read,
// with no instances yet. The cull pass counts them in with atomics.

RWStructuredBuffer<uint> args : register(u0); // skr_draw_indexed_args_t, as uints

uint index_count;

[numthreads(1, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	args[0] = index_count; // index_count
	args[1] = 0;           // instance_count, the cull pass's atomic counter
	args[2] = 0;           // first_index
	args[3] = 0;           // vertex_offset
	args[4] = 0;           // first_instance
}
