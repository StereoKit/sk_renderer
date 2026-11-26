//--name = gi_occupancy

// One level of the occupancy pyramid from the one below: a bit is set when
// any bit of the texel under it is. One group per destination texel, one lane
// per source texel. Every destination word is rewritten, so these levels
// never need clearing.

RWStructuredBuffer<uint> gi_occ : register(u0);

#include "gi_voxel.hlsli"

uint level; // 1 or 2

groupshared uint g_mask[2];

[numthreads(4, 4, 4)]
void cs(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
	if (gi < 2u) g_mask[gi] = 0u;
	GroupMemoryBarrierWithGroupSync();

	uint3 cell = gid * 4u + gtid;
	uint  w    = gi_occ_word(level - 1u, cell * 4u);
	if ((gi_occ[w] | gi_occ[w + 1u]) != 0u)
		InterlockedOr(g_mask[(gtid.z & 3u) >> 1], gi_occ_bit(cell));
	GroupMemoryBarrierWithGroupSync();

	if (gi < 2u) gi_occ[gi_occ_word(level, gid * 4u) + gi] = g_mask[gi];
}
