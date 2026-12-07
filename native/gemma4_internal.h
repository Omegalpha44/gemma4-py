#ifndef GEMMA4_INTERNAL_H
#define GEMMA4_INTERNAL_H

#include "gemma4_native.h"
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#if defined(_MSC_VER)
  #define G4_RESTRICT __restrict
  #define G4_INLINE   static __forceinline
  #define G4_ALIGN(n) __declspec(align(n))
#else
  #define G4_RESTRICT __restrict__
  #define G4_INLINE   static inline __attribute__((always_inline))
  #define G4_ALIGN(n) __attribute__((aligned(n)))
#endif

/* =========================================================================
 * GGML Quantization Block Layouts (exact binary compatibility with GGUF)
 * ========================================================================= */

#define QK4_0 32
#define QK8_0 32
#define QK_K  256
#define K_SCALE_SIZE 12

#pragma pack(push, 1)

typedef struct {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
} g4_block_q4_0;

typedef struct {
    uint16_t d;
    int8_t   qs[QK8_0];
} g4_block_q8_0;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
} g4_block_q4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
} g4_block_q5_K;

typedef struct {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
} g4_block_q6_K;

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} g4_block_q8_K;

#pragma pack(pop)

/* Pre-packed 8-token Q8_K tile for zero-spill 512-bit Q4_K / Q6_K prefill GEMM */
typedef struct {
    G4_ALIGN(64) int8_t  q0[8][64];  /* Q4_K: lo0 (0..31|64..95),   Q6_K: qs[0..63]   */
    G4_ALIGN(64) int8_t  q1[8][64];  /* Q4_K: hi0 (32..63|96..127), Q6_K: qs[64..127] */
    G4_ALIGN(64) int8_t  q2[8][64];  /* Q4_K: lo1 (128..159|192..223), Q6_K: qs[128..191] */
    G4_ALIGN(64) int8_t  q3[8][64];  /* Q4_K: hi1 (160..191|224..255), Q6_K: qs[192..255] */
    G4_ALIGN(64) int16_t q8s[64];    /* Q4_K: 8 tokens x 8 pairwise bsums (2 ZMMs) */
    G4_ALIGN(64) float   yd4[32];    /* Q4_K: {d0x4,d1x4,d2x4,d3x4} & {d4x4..d7x4} (2 ZMMs) */
    G4_ALIGN(64) int16_t bsums[8][16]; /* Q6_K: 8 tokens x 16 bsums */
    G4_ALIGN(64) float   d[8];
    uint8_t _pad[32];
} g4_q8k_tile8;

/* Compile-time size checks */
typedef char g4_check_q4_0[sizeof(g4_block_q4_0) == 18 ? 1 : -1];
typedef char g4_check_q8_0[sizeof(g4_block_q8_0) == 34 ? 1 : -1];
typedef char g4_check_q4_K[sizeof(g4_block_q4_K) == 144 ? 1 : -1];
typedef char g4_check_q5_K[sizeof(g4_block_q5_K) == 176 ? 1 : -1];
typedef char g4_check_q6_K[sizeof(g4_block_q6_K) == 210 ? 1 : -1];
typedef char g4_check_q8_K[sizeof(g4_block_q8_K) == 292 ? 1 : -1];

/* =========================================================================
 * Fast FP16 & BF16 Conversion Helpers (universal, zero-dependency)
 * ========================================================================= */

extern float g4_fp16_to_fp32_table[65536];
void g4_init_fp16_table(void);

G4_INLINE float g4_fp16_to_fp32(uint16_t h) {
    return g4_fp16_to_fp32_table[h];
}

G4_INLINE float g4_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

G4_INLINE uint16_t g4_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u);
    } else if (exp > 30) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

G4_INLINE float g4_gelu_tanh_scalar(float x) {
    /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    const float c = 0.7978845608028654f;
    float inner = c * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

G4_INLINE size_t g4_row_bytes(int32_t type, int32_t k) {
    switch (type) {
        case GEMMA4_TYPE_F32:  return (size_t)k * 4;
        case GEMMA4_TYPE_F16:  return (size_t)k * 2;
        case GEMMA4_TYPE_BF16: return (size_t)k * 2;
        case GEMMA4_TYPE_Q4_0: return (size_t)(k / QK4_0) * sizeof(g4_block_q4_0);
        case GEMMA4_TYPE_Q8_0: return (size_t)(k / QK8_0) * sizeof(g4_block_q8_0);
        case GEMMA4_TYPE_Q4_K: return (size_t)(k / QK_K)  * sizeof(g4_block_q4_K);
        case GEMMA4_TYPE_Q5_K: return (size_t)(k / QK_K)  * sizeof(g4_block_q5_K);
        case GEMMA4_TYPE_Q6_K: return (size_t)(k / QK_K)  * sizeof(g4_block_q6_K);
        default: return 0;
    }
}

/* =========================================================================
 * Multi-TU SIMD Kernel Dispatch Table
 * ========================================================================= */

typedef void (*g4_quantize_q8_K_fn)(const float* G4_RESTRICT x, g4_block_q8_K* G4_RESTRICT y, int k);
typedef void (*g4_quantize_q8_0_fn)(const float* G4_RESTRICT x, g4_block_q8_0* G4_RESTRICT y, int k);

/* Compute rows [r0, r1) of y = W @ x (single token) */
typedef void (*g4_matvec_q8k_fn)(
    const void* G4_RESTRICT W,
    const g4_block_q8_K* G4_RESTRICT x,
    float* G4_RESTRICT y,
    int k,
    int r0,
    int r1
);

typedef void (*g4_matvec_q80_fn)(
    const void* G4_RESTRICT W,
    const g4_block_q8_0* G4_RESTRICT x,
    float* G4_RESTRICT y,
    int k,
    int r0,
    int r1
);

typedef void (*g4_matvec_f32_in_fn)(
    const void* G4_RESTRICT W,
    const float* G4_RESTRICT x,
    float* G4_RESTRICT y,
    int k,
    int r0,
    int r1
);

/* Compute rows [r0, r1) of Y[b, r] = W[r] . X[b] for b in [0, B)
 * Y layout: Y[b * y_stride + r]
 * X layout: X[b * x_blocks_stride] (for q8k/q80) or X[b * k] (for f32)
 */
typedef void (*g4_matmat_q8k_fn)(
    const void* G4_RESTRICT W,
    const g4_block_q8_K* G4_RESTRICT X,
    float* G4_RESTRICT Y,
    int k,
    int r0,
    int r1,
    int B,
    int x_blk_stride,
    int y_stride
);

typedef void (*g4_matmat_q80_fn)(
    const void* G4_RESTRICT W,
    const g4_block_q8_0* G4_RESTRICT X,
    float* G4_RESTRICT Y,
    int k,
    int r0,
    int r1,
    int B,
    int x_blk_stride,
    int y_stride
);

/* High-throughput pre-packed 8-token VNNI/BW GEMM for prefill (B >= 8).
 * tiles layout: tiles[(b0 / 8) * nb + i] for b0 = 0, 8, ... < (B & ~7)
 */
typedef void (*g4_pack_q8k_tile8_fn)(
    const g4_block_q8_K* G4_RESTRICT X,
    g4_q8k_tile8* G4_RESTRICT tiles,
    int nb,
    int B,
    int for_q4k /* 1 = Q4_K permuted layout, 0 = Q6_K linear layout */
);

typedef void (*g4_matmat_q8k_t8_fn)(
    const void* G4_RESTRICT W,
    const g4_q8k_tile8* G4_RESTRICT tiles,
    float* G4_RESTRICT Y,
    int k,
    int r0,
    int r1,
    int n_tiles,
    int y_stride
);

typedef void (*g4_rmsnorm_fn)(float* G4_RESTRICT dst, const float* G4_RESTRICT src, const float* G4_RESTRICT w, int n, float eps);
typedef void (*g4_rmsnorm_now_fn)(float* G4_RESTRICT dst, const float* G4_RESTRICT src, int n, float eps);
typedef float (*g4_dot_f32_fn)(const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n);
typedef void (*g4_axpy_f32_fn)(float* G4_RESTRICT y, const float* G4_RESTRICT x, float a, int n);
typedef void (*g4_vec_add_fn)(float* G4_RESTRICT dst, const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n);
typedef void (*g4_vec_scale_fn)(float* G4_RESTRICT dst, const float* G4_RESTRICT src, float s, int n);
typedef void (*g4_geglu_mul_fn)(float* G4_RESTRICT dst_gate, const float* G4_RESTRICT up, int n);
typedef void (*g4_softcap_tanh_fn)(float* G4_RESTRICT x, int n, float cap);

typedef struct gemma4_kernels {
    const char* name;

    g4_quantize_q8_K_fn quantize_q8_K;
    g4_quantize_q8_0_fn quantize_q8_0;

    g4_matvec_q8k_fn    matvec_q4_K;
    g4_matvec_q8k_fn    matvec_q5_K;
    g4_matvec_q8k_fn    matvec_q6_K;
    g4_matvec_q80_fn    matvec_q4_0;
    g4_matvec_q80_fn    matvec_q8_0;
    g4_matvec_f32_in_fn matvec_f32;
    g4_matvec_f32_in_fn matvec_bf16;
    g4_matvec_f32_in_fn matvec_f16;

    g4_matmat_q8k_fn     matmat_q4_K;
    g4_matmat_q8k_fn     matmat_q5_K;
    g4_matmat_q8k_fn     matmat_q6_K;
    g4_matmat_q80_fn     matmat_q8_0;
    g4_pack_q8k_tile8_fn pack_q8k_tile8;
    g4_matmat_q8k_t8_fn  matmat_q4_K_t8;
    g4_matmat_q8k_t8_fn  matmat_q6_K_t8;

    g4_rmsnorm_fn       rmsnorm;
    g4_rmsnorm_now_fn   rmsnorm_now;
    g4_dot_f32_fn       dot_f32;
    g4_axpy_f32_fn      axpy_f32;
    g4_vec_add_fn       vec_add;
    g4_vec_scale_fn     vec_scale;
    g4_geglu_mul_fn     geglu_mul;
    g4_softcap_tanh_fn  softcap_tanh;
} gemma4_kernels;

/* Kernel table initializers (each in its own /arch-isolated TU) */
void g4_init_kernels_scalar(gemma4_kernels* k);
void g4_init_kernels_avx2(gemma4_kernels* k);
void g4_init_kernels_avx2_vnni(gemma4_kernels* k);
void g4_init_kernels_avx512(gemma4_kernels* k, int has_vnni);

/* Universal row dequantization (used for embeddings & 1D weight conversion) */
void g4_dequantize_row(int32_t type, const void* G4_RESTRICT src, float* G4_RESTRICT dst, int k);

/* =========================================================================
 * Ultra-low-latency Thread Pool
 * ========================================================================= */

typedef struct g4_pool g4_pool;
typedef void (*g4_task_fn)(int tid, int n_threads, void* arg);

g4_pool* g4_pool_create(int n_threads);
void     g4_pool_destroy(g4_pool* pool);
void     g4_pool_run(g4_pool* pool, g4_task_fn fn, void* arg);
int      g4_pool_num_threads(const g4_pool* pool);

/* Aligned allocation helpers */
void* g4_aligned_alloc(size_t alignment, size_t size);
void  g4_aligned_free(void* ptr);

#endif /* GEMMA4_INTERNAL_H */
