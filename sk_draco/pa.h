// pa.h: annotations portable_asm reads in C, which other compilers build as
// plain C11 [c.pa]. Copy it beside a library that uses it; pa carries its own.
//
// PA_RANGE(lo, hi)     in a declaration: values of it lie in [lo, hi]
// PA_TRUST(x, lo, hi)  x, trusted to lie in [lo, hi]; around a float to int
//                      cast, a conversion that doesn't saturate
// PA_COLD;             this block is rarely run
// PA_PIN               on a local: it stays in a register
// PA_TABLE             before a switch: it becomes a jump table
// PA_INLINE            on a static function: expanded at every call
// PA_NOINLINE          never expanded
// pa_select_T(c, a, b) c ? a : b without a branch, both arms evaluated
// pa_fill_T(p, v, n)   n copies of v from p, as one fill
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__PA__)

#define PA_RANGE(lo, hi)    __pa_range(lo, hi)
#define PA_TRUST(x, lo, hi) __pa_trust(x, lo, hi)
#define PA_COLD             __pa_cold
#define PA_PIN              __pa_pin
#define PA_TABLE            __pa_table
#define PA_INLINE           __pa_inline
#define PA_NOINLINE         __pa_noinline

#define pa_select_u32(c, a, b) ((uint32_t)__pa_select(c, (uint32_t)(a), (uint32_t)(b)))
#define pa_select_i32(c, a, b) ((int32_t) __pa_select(c, (int32_t)(a),  (int32_t)(b)))
#define pa_select_u64(c, a, b) ((uint64_t)__pa_select(c, (uint64_t)(a), (uint64_t)(b)))
#define pa_select_i64(c, a, b) ((int64_t) __pa_select(c, (int64_t)(a),  (int64_t)(b)))
#define pa_select_f32(c, a, b) ((float)   __pa_select(c, (float)(a),    (float)(b)))
#define pa_select_f64(c, a, b) ((double)  __pa_select(c, (double)(a),   (double)(b)))

#define pa_fill_u8(p, v, n)  __pa_fill((uint8_t*)(p),  (uint8_t)(v),  (size_t)(n))
#define pa_fill_u32(p, v, n) __pa_fill((uint32_t*)(p), (uint32_t)(v), (size_t)(n))
#define pa_fill_u64(p, v, n) __pa_fill((uint64_t*)(p), (uint64_t)(v), (size_t)(n))

#else

#define PA_RANGE(lo, hi)
#define PA_TRUST(x, lo, hi) (x)
#define PA_COLD             ((void)0)
#define PA_PIN
#define PA_TABLE
#if defined(_MSC_VER)
	#define PA_INLINE   __forceinline
	#define PA_NOINLINE __declspec(noinline)
#else
	#define PA_INLINE   inline __attribute__((always_inline))
	#define PA_NOINLINE __attribute__((noinline))
#endif

// Masks, since compilers turn ?: back into a branch
static inline uint32_t pa_select_u32(int c, uint32_t a, uint32_t b) { uint32_t m = 0u - (uint32_t)(c != 0); return (a & m) | (b & ~m); }
static inline int32_t  pa_select_i32(int c, int32_t a, int32_t b)   { return (int32_t)pa_select_u32(c, (uint32_t)a, (uint32_t)b); }
static inline uint64_t pa_select_u64(int c, uint64_t a, uint64_t b) { uint64_t m = 0ull - (uint64_t)(c != 0); return (a & m) | (b & ~m); }
static inline int64_t  pa_select_i64(int c, int64_t a, int64_t b)   { return (int64_t)pa_select_u64(c, (uint64_t)a, (uint64_t)b); }
static inline float    pa_select_f32(int c, float a, float b)       { return c ? a : b; }
static inline double   pa_select_f64(int c, double a, double b)     { return c ? a : b; }

// Compilers make no string store of a loop storing a 4 or 8 byte value, so
// past a few stores memcpy doubles what's written
static inline void pa_fill_doubling_(uint8_t* p, size_t filled, size_t total) {
	while (filled < total) {
		size_t n = total - filled < filled ? total - filled : filled;
		memcpy(p + filled, p, n);
		filled += n;
	}
}
static inline void pa_fill_u8(void* p, uint8_t v, size_t n) { memset(p, v, n); }
static inline void pa_fill_u32(void* p, uint32_t v, size_t n) {
	size_t first = n < 16 ? n : 16;
	for (size_t i = 0; i < first; i++) ((uint32_t*)p)[i] = v;
	pa_fill_doubling_((uint8_t*)p, first * 4, n * 4);
}
static inline void pa_fill_u64(void* p, uint64_t v, size_t n) {
	size_t first = n < 16 ? n : 16;
	for (size_t i = 0; i < first; i++) ((uint64_t*)p)[i] = v;
	pa_fill_doubling_((uint8_t*)p, first * 8, n * 8);
}

#endif
