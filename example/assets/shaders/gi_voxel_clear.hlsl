//--name = gi_voxel_clear

// Empties the bricks the previous frame's voxelize filled, before this frame's
// merges into them. Each group covers one 32-brick word of linear level-1
// occupancy: empty chunks exit on one load, and each occupied brick's 64
// voxels are cleared coalesced across all 64 lanes.

RWStructuredBuffer<uint> gi_vox : register(u0);
RWStructuredBuffer<uint> gi_occ : register(u1);

#include "gi_voxel.hlsli"

[numthreads(64, 1, 1)]
void cs(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
	uint mask = gi_occ[GI_OCC_L1 + gid.x];
	if (mask == 0u) return;

	uint base_brick = gid.x << 5;
	gi_occ[(base_brick << 1) + gi] = 0u;

	while (mask != 0u) {
		uint bit = firstbitlow(mask);
		mask &= mask - 1u;
		gi_vox[((base_brick + bit) << 6) + gi] = 0u;
	}
}
