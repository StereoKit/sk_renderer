//--name = gi_voxel_clear

// Empties the bricks the previous frame's voxelize filled, before this frame's
// merges into them: their 64 voxel words and their occupancy bits. Level 0
// occupancy still describes last frame here. One group per 4^3 bricks, one
// lane per brick; an empty brick costs two loads.

RWStructuredBuffer<uint> gi_vox : register(u0);
RWStructuredBuffer<uint> gi_occ : register(u1);

#include "gi_voxel.hlsli"

[numthreads(4, 4, 4)]
void cs(uint3 id : SV_DispatchThreadID) {
	uint w = gi_occ_word(0u, id * 4u);
	if ((gi_occ[w] | gi_occ[w + 1u]) == 0u) return;
	gi_occ[w]      = 0u;
	gi_occ[w + 1u] = 0u;

	uint first = gi_vox_index(id * 4u);
	for (uint i = 0u; i < 64u; i++) gi_vox[first + i] = 0u;
}
