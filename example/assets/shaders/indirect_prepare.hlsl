//--name = indirect_prepare

// Sizes the animate pass from the cull pass's count, so the CPU never needs
// it: dispatch arguments as skr_compute_execute_indirect reads them.

StructuredBuffer<uint>   args     : register(t0); // skr_draw_indexed_args_t, as uints
RWStructuredBuffer<uint> dispatch : register(u0); // x, y, z group counts

[numthreads(1, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	dispatch[0] = (args[1] + 63) / 64; // matches indirect_animate's numthreads
	dispatch[1] = 1;
	dispatch[2] = 1;
}
