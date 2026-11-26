//--name = indirect_animate

// One thread per visible instance, dispatched indirectly: the work follows
// what's on screen rather than the whole field.

struct Instance {
	float4 pos_scale; // xyz position, w cube edge length
	float4 color;
};
StructuredBuffer<Instance>   instances : register(t0);
StructuredBuffer<uint>       visible   : register(t1);
StructuredBuffer<uint>       args      : register(t2); // skr_draw_indexed_args_t, as uints
RWStructuredBuffer<Instance> drawn     : register(u0);

float time;
float bob_height;

[numthreads(64, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
	// The last group runs past the count
	if (id.x >= args[1]) return;

	Instance inst = instances[visible[id.x]];
	float    wave = 0.5 + 0.5 * sin(inst.pos_scale.x * 0.15 + inst.pos_scale.z * 0.1 - time * 2.0);
	inst.pos_scale.y += wave * bob_height;
	inst.color.rgb   *= 0.65 + 0.35 * wave;
	drawn[id.x] = inst;
}
