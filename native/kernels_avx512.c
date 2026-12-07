#include "gemma4_internal.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(_MSC_VER) && defined(__AVX512F__))

G4_INLINE float hsum128_ps_512(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* =========================================================================
 * AVX-512 Activation Quantization (Q8_K & Q8_0)
 * ========================================================================= */

static void quantize_q8_K_avx512(const float* G4_RESTRICT x, g4_block_q8_K* G4_RESTRICT y, int k) {
    const int nb = k / QK_K;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        __m512 ma0 = _mm512_setzero_ps();
        __m512 ma1 = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            __m512 v0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)),      abs_mask));
            __m512 v1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j + 16)), abs_mask));
            ma0 = _mm512_max_ps(ma0, v0);
            ma1 = _mm512_max_ps(ma1, v1);
        }
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(ma0, ma1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }

        const float d = amax / 127.0f;
        const float iscale = 127.0f / amax;
        y[i].d = d;
        const __m512 vis = _mm512_set1_ps(iscale);

        for (int j = 0; j < 16; ++j) {
            __m512  v  = _mm512_mul_ps(_mm512_loadu_ps(x + j * 16), vis);
            __m512i iv = _mm512_cvtps_epi32(v);
            iv = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, iv));
            y[i].bsums[j] = (int16_t)_mm512_reduce_add_epi32(iv);
            _mm_storeu_si128((__m128i*)(y[i].qs + j * 16), _mm512_cvtsepi32_epi8(iv));
        }
        x += QK_K;
    }
}

static void quantize_q8_0_avx512(const float* G4_RESTRICT x, g4_block_q8_0* G4_RESTRICT y, int k) {
    const int nb = k / QK8_0;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        __m512 v0 = _mm512_loadu_ps(x +  0);
        __m512 v1 = _mm512_loadu_ps(x + 16);
        x += 32;
        __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));

        const float d = amax / 127.0f;
        y[i].d = g4_fp32_to_fp16(d);
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const __m512 vis = _mm512_set1_ps(id);

        __m512i i0 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v0, vis))));
        __m512i i1 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, _mm512_cvtps_epi32(_mm512_mul_ps(v1, vis))));
        _mm_storeu_si128((__m128i*)(y[i].qs +  0), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i*)(y[i].qs + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

/* =========================================================================
 * Helper: Load Q8_K activation block into 4 ZMMs for Q4_K / Q5_K
 * ========================================================================= */

G4_INLINE void load_q8k_for_q4k_512(
    const g4_block_q8_K* G4_RESTRICT xb,
    __m512i* y_lo0, __m512i* y_hi0,
    __m512i* y_lo1, __m512i* y_hi1,
    __m128i* q8s
) {
    const __m256i bsums = _mm256_loadu_si256((const __m256i*)xb->bsums);
    *q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bsums), _mm256_extracti128_si256(bsums, 1));

    const int8_t* q8 = xb->qs;
    *y_lo0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(q8 +   0))),
                                _mm256_loadu_si256((const __m256i*)(q8 +  64)), 1);
    *y_hi0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(q8 +  32))),
                                _mm256_loadu_si256((const __m256i*)(q8 +  96)), 1);
    *y_lo1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(q8 + 128))),
                                _mm256_loadu_si256((const __m256i*)(q8 + 192)), 1);
    *y_hi1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(q8 + 160))),
                                _mm256_loadu_si256((const __m256i*)(q8 + 224)), 1);
}

/* =========================================================================
 * Q4_K x Q8_K Block Kernels: VNNI and Non-VNNI AVX-512 F/BW
 * ========================================================================= */

G4_INLINE void q4k_block_avx512_vnni(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    __m512i y_lo0, __m512i y_hi0,
    __m512i y_lo1, __m512i y_hi1,
    __m512* acc,
    __m128* acc_m
) {
    static const uint32_t kmask1 = 0x3f3f3f3fu;
    static const uint32_t kmask2 = 0x0f0f0f0fu;
    static const uint32_t kmask3 = 0x03030303u;
    const __m512i m4   = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i idx_02 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2);
    const __m512i idx_13 = _mm512_setr_epi32(1,1,1,1,1,1,1,1, 3,3,3,3,3,3,3,3);
    const __m512i idx_46 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6);
    const __m512i idx_57 = _mm512_setr_epi32(5,5,5,5,5,5,5,5, 7,7,7,7,7,7,7,7);

    const float d    = yd * g4_fp16_to_fp32(b->d);
    const float dmin = -yd * g4_fp16_to_fp32(b->dmin);

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    const __m512i sc_z = _mm512_castsi256_si512(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, utmp[1], utmp[0])));

    const __m512i q4b0 = _mm512_loadu_si512((const __m512i*)(b->qs +  0));
    const __m512i q4b1 = _mm512_loadu_si512((const __m512i*)(b->qs + 64));

    const __m512i q4l0 = _mm512_and_si512(q4b0, m4);
    const __m512i q4h0 = _mm512_and_si512(_mm512_srli_epi16(q4b0, 4), m4);
    const __m512i q4l1 = _mm512_and_si512(q4b1, m4);
    const __m512i q4h1 = _mm512_and_si512(_mm512_srli_epi16(q4b1, 4), m4);

    const __m512i dot_l0 = _mm512_dpbusd_epi32(zero, q4l0, y_lo0);
    const __m512i dot_h0 = _mm512_dpbusd_epi32(zero, q4h0, y_hi0);
    const __m512i dot_l1 = _mm512_dpbusd_epi32(zero, q4l1, y_lo1);
    const __m512i dot_h1 = _mm512_dpbusd_epi32(zero, q4h1, y_hi1);

    const __m512i p0 = _mm512_mullo_epi32(dot_l0, _mm512_permutexvar_epi32(idx_02, sc_z));
    const __m512i p1 = _mm512_mullo_epi32(dot_h0, _mm512_permutexvar_epi32(idx_13, sc_z));
    const __m512i p2 = _mm512_mullo_epi32(dot_l1, _mm512_permutexvar_epi32(idx_46, sc_z));
    const __m512i p3 = _mm512_mullo_epi32(dot_h1, _mm512_permutexvar_epi32(idx_57, sc_z));

    const __m512i sumi = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);
}

G4_INLINE void q4k_block_avx512_bw(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    __m512i y_lo0, __m512i y_hi0,
    __m512i y_lo1, __m512i y_hi1,
    __m512* acc,
    __m128* acc_m
) {
    static const uint32_t kmask1 = 0x3f3f3f3fu;
    static const uint32_t kmask2 = 0x0f0f0f0fu;
    static const uint32_t kmask3 = 0x03030303u;
    const __m512i m4     = _mm512_set1_epi8(0x0F);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i idx_02 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2);
    const __m512i idx_13 = _mm512_setr_epi32(1,1,1,1,1,1,1,1, 3,3,3,3,3,3,3,3);
    const __m512i idx_46 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6);
    const __m512i idx_57 = _mm512_setr_epi32(5,5,5,5,5,5,5,5, 7,7,7,7,7,7,7,7);

    const float d    = yd * g4_fp16_to_fp32(b->d);
    const float dmin = -yd * g4_fp16_to_fp32(b->dmin);

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    const __m512i sc_z = _mm512_castsi256_si512(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, utmp[1], utmp[0])));

    const __m512i q4b0 = _mm512_loadu_si512((const __m512i*)(b->qs +  0));
    const __m512i q4b1 = _mm512_loadu_si512((const __m512i*)(b->qs + 64));

    const __m512i q4l0 = _mm512_and_si512(q4b0, m4);
    const __m512i q4h0 = _mm512_and_si512(_mm512_srli_epi16(q4b0, 4), m4);
    const __m512i q4l1 = _mm512_and_si512(q4b1, m4);
    const __m512i q4h1 = _mm512_and_si512(_mm512_srli_epi16(q4b1, 4), m4);

    const __m512i dot_l0 = _mm512_madd_epi16(_mm512_maddubs_epi16(q4l0, y_lo0), ones16);
    const __m512i dot_h0 = _mm512_madd_epi16(_mm512_maddubs_epi16(q4h0, y_hi0), ones16);
    const __m512i dot_l1 = _mm512_madd_epi16(_mm512_maddubs_epi16(q4l1, y_lo1), ones16);
    const __m512i dot_h1 = _mm512_madd_epi16(_mm512_maddubs_epi16(q4h1, y_hi1), ones16);

    const __m512i p0 = _mm512_mullo_epi32(dot_l0, _mm512_permutexvar_epi32(idx_02, sc_z));
    const __m512i p1 = _mm512_mullo_epi32(dot_h0, _mm512_permutexvar_epi32(idx_13, sc_z));
    const __m512i p2 = _mm512_mullo_epi32(dot_l1, _mm512_permutexvar_epi32(idx_46, sc_z));
    const __m512i p3 = _mm512_mullo_epi32(dot_h1, _mm512_permutexvar_epi32(idx_57, sc_z));

    const __m512i sumi = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);
}

#define DEFINE_MATVEC_Q4K_512(SUFFIX, BLOCK_FN) \
static void matvec_q4_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) { \
    const int nb = k / QK_K; \
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb; \
        const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb; \
        const g4_block_q4_K* w2 = rows + (size_t)(r + 2) * nb; \
        const g4_block_q4_K* w3 = rows + (size_t)(r + 3) * nb; \
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            if (i + 2 < nb) { \
                _mm_prefetch((const char*)(w0 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w1 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w2 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w3 + i + 2), _MM_HINT_T0); \
            } \
            __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
            __m128i q8s; \
            load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
            const float yd = x[i].d; \
            BLOCK_FN(w0 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
            BLOCK_FN(w1 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a1, &m1); \
            BLOCK_FN(w2 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a2, &m2); \
            BLOCK_FN(w3 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a3, &m3); \
        } \
        y[r + 0] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
        y[r + 1] = _mm512_reduce_add_ps(a1) + hsum128_ps_512(m1); \
        y[r + 2] = _mm512_reduce_add_ps(a2) + hsum128_ps_512(m2); \
        y[r + 3] = _mm512_reduce_add_ps(a3) + hsum128_ps_512(m3); \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q4_K* w0 = rows + (size_t)r * nb; \
        __m512 a0 = _mm512_setzero_ps(); \
        __m128 m0 = _mm_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
            __m128i q8s; \
            load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
            BLOCK_FN(w0 + i, x[i].d, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
        } \
        y[r] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
    } \
} \
static void matmat_q4_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) { \
    const int nb = k / QK_K; \
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb; \
        const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb; \
        const g4_block_q4_K* w2 = rows + (size_t)(r + 2) * nb; \
        const g4_block_q4_K* w3 = rows + (size_t)(r + 3) * nb; \
        for (int b = 0; b < B; ++b) { \
            const g4_block_q8_K* xb = X + (size_t)b * x_blk_stride; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
                __m128i q8s; \
                load_q8k_for_q4k_512(xb + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
                const float yd = xb[i].d; \
                BLOCK_FN(w0 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
                BLOCK_FN(w1 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a1, &m1); \
                BLOCK_FN(w2 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a2, &m2); \
                BLOCK_FN(w3 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a3, &m3); \
            } \
            float* yb = Y + (size_t)b * y_stride + r; \
            yb[0] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
            yb[1] = _mm512_reduce_add_ps(a1) + hsum128_ps_512(m1); \
            yb[2] = _mm512_reduce_add_ps(a2) + hsum128_ps_512(m2); \
            yb[3] = _mm512_reduce_add_ps(a3) + hsum128_ps_512(m3); \
        } \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q4_K* w0 = rows + (size_t)r * nb; \
        for (int b = 0; b < B; ++b) { \
            const g4_block_q8_K* xb = X + (size_t)b * x_blk_stride; \
            __m512 a0 = _mm512_setzero_ps(); \
            __m128 m0 = _mm_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
                __m128i q8s; \
                load_q8k_for_q4k_512(xb + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
                BLOCK_FN(w0 + i, xb[i].d, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
            } \
            Y[(size_t)b * y_stride + r] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
        } \
    } \
}

DEFINE_MATVEC_Q4K_512(avx512_vnni, q4k_block_avx512_vnni)
DEFINE_MATVEC_Q4K_512(avx512_bw,   q4k_block_avx512_bw)

/* =========================================================================
 * Q5_K x Q8_K Block Kernels: VNNI and Non-VNNI AVX-512 F/BW
 * ========================================================================= */

#define Q5K_UNPACK_AND_DOT(DOT_OP) \
    static const uint32_t kmask1 = 0x3f3f3f3fu; \
    static const uint32_t kmask2 = 0x0f0f0f0fu; \
    static const uint32_t kmask3 = 0x03030303u; \
    const __m512i m4     = _mm512_set1_epi8(0x0F); \
    const __m512i idx_02 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2); \
    const __m512i idx_13 = _mm512_setr_epi32(1,1,1,1,1,1,1,1, 3,3,3,3,3,3,3,3); \
    const __m512i idx_46 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6); \
    const __m512i idx_57 = _mm512_setr_epi32(5,5,5,5,5,5,5,5, 7,7,7,7,7,7,7,7); \
    const float d    = yd * g4_fp16_to_fp32(b->d); \
    const float dmin = -yd * g4_fp16_to_fp32(b->dmin); \
    uint32_t utmp[4]; \
    memcpy(utmp, b->scales, 12); \
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4); \
    uint32_t uaux = utmp[1] & kmask1; \
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4); \
    utmp[2] = uaux; \
    utmp[0] &= kmask1; \
    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2])); \
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m); \
    const __m512i sc_z = _mm512_castsi256_si512(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, utmp[1], utmp[0]))); \
    const __m512i q5b0 = _mm512_loadu_si512((const __m512i*)(b->qs +  0)); \
    const __m512i q5b1 = _mm512_loadu_si512((const __m512i*)(b->qs + 64)); \
    const __m256i qh   = _mm256_loadu_si256((const __m256i*)b->qh); \
    const __m512i h_lo0 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(1)), 4)), \
        _mm256_slli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(4)), 2), 1); \
    const __m512i h_hi0 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(2)), 3)), \
        _mm256_slli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(8)), 1), 1); \
    const __m512i h_lo1 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_and_si256(qh, _mm256_set1_epi8(16))), \
        _mm256_srli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(64)), 2), 1); \
    const __m512i h_hi1 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_srli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8(32)), 1)), \
        _mm256_srli_epi16(_mm256_and_si256(qh, _mm256_set1_epi8((char)-128)), 3), 1); \
    const __m512i q5l0 = _mm512_or_si512(_mm512_and_si512(q5b0, m4), h_lo0); \
    const __m512i q5h0 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q5b0, 4), m4), h_hi0); \
    const __m512i q5l1 = _mm512_or_si512(_mm512_and_si512(q5b1, m4), h_lo1); \
    const __m512i q5h1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q5b1, 4), m4), h_hi1); \
    const __m512i dot_l0 = DOT_OP(q5l0, y_lo0); \
    const __m512i dot_h0 = DOT_OP(q5h0, y_hi0); \
    const __m512i dot_l1 = DOT_OP(q5l1, y_lo1); \
    const __m512i dot_h1 = DOT_OP(q5h1, y_hi1); \
    const __m512i p0 = _mm512_mullo_epi32(dot_l0, _mm512_permutexvar_epi32(idx_02, sc_z)); \
    const __m512i p1 = _mm512_mullo_epi32(dot_h0, _mm512_permutexvar_epi32(idx_13, sc_z)); \
    const __m512i p2 = _mm512_mullo_epi32(dot_l1, _mm512_permutexvar_epi32(idx_46, sc_z)); \
    const __m512i p3 = _mm512_mullo_epi32(dot_h1, _mm512_permutexvar_epi32(idx_57, sc_z)); \
    const __m512i sumi = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3)); \
    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);

G4_INLINE void q5k_block_avx512_vnni(
    const g4_block_q5_K* G4_RESTRICT b, float yd, __m128i q8s,
    __m512i y_lo0, __m512i y_hi0, __m512i y_lo1, __m512i y_hi1,
    __m512* acc, __m128* acc_m
) {
    const __m512i zero = _mm512_setzero_si512();
    #define G4_DP_VNNI(a, c) _mm512_dpbusd_epi32(zero, (a), (c))
    Q5K_UNPACK_AND_DOT(G4_DP_VNNI)
    #undef G4_DP_VNNI
}

G4_INLINE void q5k_block_avx512_bw(
    const g4_block_q5_K* G4_RESTRICT b, float yd, __m128i q8s,
    __m512i y_lo0, __m512i y_hi0, __m512i y_lo1, __m512i y_hi1,
    __m512* acc, __m128* acc_m
) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    #define G4_DP_BW(a, c) _mm512_madd_epi16(_mm512_maddubs_epi16((a), (c)), ones16)
    Q5K_UNPACK_AND_DOT(G4_DP_BW)
    #undef G4_DP_BW
}

#define DEFINE_MATVEC_Q5K_512(SUFFIX, BLOCK_FN) \
static void matvec_q5_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) { \
    const int nb = k / QK_K; \
    const g4_block_q5_K* rows = (const g4_block_q5_K*)W; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const g4_block_q5_K* w0 = rows + (size_t)(r + 0) * nb; \
        const g4_block_q5_K* w1 = rows + (size_t)(r + 1) * nb; \
        const g4_block_q5_K* w2 = rows + (size_t)(r + 2) * nb; \
        const g4_block_q5_K* w3 = rows + (size_t)(r + 3) * nb; \
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
            __m128i q8s; \
            load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
            const float yd = x[i].d; \
            BLOCK_FN(w0 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
            BLOCK_FN(w1 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a1, &m1); \
            BLOCK_FN(w2 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a2, &m2); \
            BLOCK_FN(w3 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a3, &m3); \
        } \
        y[r + 0] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
        y[r + 1] = _mm512_reduce_add_ps(a1) + hsum128_ps_512(m1); \
        y[r + 2] = _mm512_reduce_add_ps(a2) + hsum128_ps_512(m2); \
        y[r + 3] = _mm512_reduce_add_ps(a3) + hsum128_ps_512(m3); \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q5_K* w0 = rows + (size_t)r * nb; \
        __m512 a0 = _mm512_setzero_ps(); \
        __m128 m0 = _mm_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
            __m128i q8s; \
            load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
            BLOCK_FN(w0 + i, x[i].d, q8s, y_lo0, y_hi0, y_lo1, y_hi1, &a0, &m0); \
        } \
        y[r] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
    } \
} \
static void matmat_q5_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) { \
    for (int b = 0; b < B; ++b) { \
        matvec_q5_K_##SUFFIX(W, X + (size_t)b * x_blk_stride, Y + (size_t)b * y_stride, k, r0, r1); \
    } \
}

DEFINE_MATVEC_Q5K_512(avx512_vnni, q5k_block_avx512_vnni)
DEFINE_MATVEC_Q5K_512(avx512_bw,   q5k_block_avx512_bw)

/* =========================================================================
 * Q6_K x Q8_K Block Kernels: VNNI and Non-VNNI AVX-512 F/BW
 * ========================================================================= */

#define Q6K_UNPACK_AND_DOT(DOT_OP) \
    const __m512i m15  = _mm512_set1_epi8(15); \
    const __m256i m3   = _mm256_set1_epi8(3); \
    const __m256i m12  = _mm256_set1_epi8(12); \
    const __m256i m48  = _mm256_set1_epi8(48); \
    const __m256i m192 = _mm256_set1_epi8((char)-64); \
    const __m512i idx_0123 = _mm512_setr_epi32( 0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3); \
    const __m512i idx_4567 = _mm512_setr_epi32( 4, 4, 4, 4,  5, 5, 5, 5,  6, 6, 6, 6,  7, 7, 7, 7); \
    const __m512i idx_89ab = _mm512_setr_epi32( 8, 8, 8, 8,  9, 9, 9, 9, 10,10,10,10, 11,11,11,11); \
    const __m512i idx_cdef = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15); \
    const float d = yd * g4_fp16_to_fp32(b->d); \
    const __m512i sc_all = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)b->scales)); \
    const __m512i sub_term = _mm512_slli_epi32(_mm512_mullo_epi32(sc_all, bsums32), 5); \
    const __m512i ql0 = _mm512_loadu_si512((const __m512i*)(b->ql +  0)); \
    const __m512i ql1 = _mm512_loadu_si512((const __m512i*)(b->ql + 64)); \
    const __m256i qh0 = _mm256_loadu_si256((const __m256i*)(b->qh +  0)); \
    const __m256i qh1 = _mm256_loadu_si256((const __m256i*)(b->qh + 32)); \
    const __m512i qha0 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh0, m3), 4)), \
        _mm256_slli_epi16(_mm256_and_si256(qh0, m12), 2), 1); \
    const __m512i qhb0 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_and_si256(qh0, m48)), \
        _mm256_srli_epi16(_mm256_and_si256(qh0, m192), 2), 1); \
    const __m512i qha1 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh1, m3), 4)), \
        _mm256_slli_epi16(_mm256_and_si256(qh1, m12), 2), 1); \
    const __m512i qhb1 = _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_and_si256(qh1, m48)), \
        _mm256_srli_epi16(_mm256_and_si256(qh1, m192), 2), 1); \
    const __m512i q6_0 = _mm512_or_si512(_mm512_and_si512(ql0, m15), qha0); \
    const __m512i q6_1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), m15), qhb0); \
    const __m512i q6_2 = _mm512_or_si512(_mm512_and_si512(ql1, m15), qha1); \
    const __m512i q6_3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), m15), qhb1); \
    const __m512i d0 = DOT_OP(q6_0, y0); \
    const __m512i d1 = DOT_OP(q6_1, y1); \
    const __m512i d2 = DOT_OP(q6_2, y2); \
    const __m512i d3 = DOT_OP(q6_3, y3); \
    const __m512i p0 = _mm512_mullo_epi32(d0, _mm512_permutexvar_epi32(idx_0123, sc_all)); \
    const __m512i p1 = _mm512_mullo_epi32(d1, _mm512_permutexvar_epi32(idx_4567, sc_all)); \
    const __m512i p2 = _mm512_mullo_epi32(d2, _mm512_permutexvar_epi32(idx_89ab, sc_all)); \
    const __m512i p3 = _mm512_mullo_epi32(d3, _mm512_permutexvar_epi32(idx_cdef, sc_all)); \
    const __m512i sumi = _mm512_sub_epi32(_mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3)), sub_term); \
    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);

G4_INLINE void q6k_block_avx512_vnni(
    const g4_block_q6_K* G4_RESTRICT b, float yd, __m512i bsums32,
    __m512i y0, __m512i y1, __m512i y2, __m512i y3,
    __m512* acc
) {
    const __m512i zero = _mm512_setzero_si512();
    #define G4_DP_VNNI(a, c) _mm512_dpbusd_epi32(zero, (a), (c))
    Q6K_UNPACK_AND_DOT(G4_DP_VNNI)
    #undef G4_DP_VNNI
}

G4_INLINE void q6k_block_avx512_bw(
    const g4_block_q6_K* G4_RESTRICT b, float yd, __m512i bsums32,
    __m512i y0, __m512i y1, __m512i y2, __m512i y3,
    __m512* acc
) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    #define G4_DP_BW(a, c) _mm512_madd_epi16(_mm512_maddubs_epi16((a), (c)), ones16)
    Q6K_UNPACK_AND_DOT(G4_DP_BW)
    #undef G4_DP_BW
}

#define DEFINE_MATVEC_Q6K_512(SUFFIX, BLOCK_FN) \
static void matvec_q6_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) { \
    const int nb = k / QK_K; \
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb; \
        const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb; \
        const g4_block_q6_K* w2 = rows + (size_t)(r + 2) * nb; \
        const g4_block_q6_K* w3 = rows + (size_t)(r + 3) * nb; \
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            if (i + 2 < nb) { \
                _mm_prefetch((const char*)(w0 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w1 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w2 + i + 2), _MM_HINT_T0); \
                _mm_prefetch((const char*)(w3 + i + 2), _MM_HINT_T0); \
            } \
            const float yd = x[i].d; \
            const __m512i bsums32 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)x[i].bsums)); \
            const __m512i y0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0)); \
            const __m512i y1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64)); \
            const __m512i y2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128)); \
            const __m512i y3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192)); \
            BLOCK_FN(w0 + i, yd, bsums32, y0, y1, y2, y3, &a0); \
            BLOCK_FN(w1 + i, yd, bsums32, y0, y1, y2, y3, &a1); \
            BLOCK_FN(w2 + i, yd, bsums32, y0, y1, y2, y3, &a2); \
            BLOCK_FN(w3 + i, yd, bsums32, y0, y1, y2, y3, &a3); \
        } \
        y[r + 0] = _mm512_reduce_add_ps(a0); \
        y[r + 1] = _mm512_reduce_add_ps(a1); \
        y[r + 2] = _mm512_reduce_add_ps(a2); \
        y[r + 3] = _mm512_reduce_add_ps(a3); \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q6_K* w0 = rows + (size_t)r * nb; \
        __m512 a0 = _mm512_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            const __m512i bsums32 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)x[i].bsums)); \
            const __m512i y0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0)); \
            const __m512i y1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64)); \
            const __m512i y2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128)); \
            const __m512i y3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192)); \
            BLOCK_FN(w0 + i, x[i].d, bsums32, y0, y1, y2, y3, &a0); \
        } \
        y[r] = _mm512_reduce_add_ps(a0); \
    } \
} \
static void matmat_q6_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) { \
    const int nb = k / QK_K; \
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb; \
        const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb; \
        const g4_block_q6_K* w2 = rows + (size_t)(r + 2) * nb; \
        const g4_block_q6_K* w3 = rows + (size_t)(r + 3) * nb; \
        for (int b = 0; b < B; ++b) { \
            const g4_block_q8_K* xb = X + (size_t)b * x_blk_stride; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                const float yd = xb[i].d; \
                const __m512i bsums32 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)xb[i].bsums)); \
                const __m512i y0 = _mm512_loadu_si512((const __m512i*)(xb[i].qs +   0)); \
                const __m512i y1 = _mm512_loadu_si512((const __m512i*)(xb[i].qs +  64)); \
                const __m512i y2 = _mm512_loadu_si512((const __m512i*)(xb[i].qs + 128)); \
                const __m512i y3 = _mm512_loadu_si512((const __m512i*)(xb[i].qs + 192)); \
                BLOCK_FN(w0 + i, yd, bsums32, y0, y1, y2, y3, &a0); \
                BLOCK_FN(w1 + i, yd, bsums32, y0, y1, y2, y3, &a1); \
                BLOCK_FN(w2 + i, yd, bsums32, y0, y1, y2, y3, &a2); \
                BLOCK_FN(w3 + i, yd, bsums32, y0, y1, y2, y3, &a3); \
            } \
            float* yb = Y + (size_t)b * y_stride + r; \
            yb[0] = _mm512_reduce_add_ps(a0); \
            yb[1] = _mm512_reduce_add_ps(a1); \
            yb[2] = _mm512_reduce_add_ps(a2); \
            yb[3] = _mm512_reduce_add_ps(a3); \
        } \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q6_K* w0 = rows + (size_t)r * nb; \
        for (int b = 0; b < B; ++b) { \
            const g4_block_q8_K* xb = X + (size_t)b * x_blk_stride; \
            __m512 a0 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                const __m512i bsums32 = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)xb[i].bsums)); \
                const __m512i y0 = _mm512_loadu_si512((const __m512i*)(xb[i].qs +   0)); \
                const __m512i y1 = _mm512_loadu_si512((const __m512i*)(xb[i].qs +  64)); \
                const __m512i y2 = _mm512_loadu_si512((const __m512i*)(xb[i].qs + 128)); \
                const __m512i y3 = _mm512_loadu_si512((const __m512i*)(xb[i].qs + 192)); \
                BLOCK_FN(w0 + i, xb[i].d, bsums32, y0, y1, y2, y3, &a0); \
            } \
            Y[(size_t)b * y_stride + r] = _mm512_reduce_add_ps(a0); \
        } \
    } \
}

DEFINE_MATVEC_Q6K_512(avx512_vnni, q6k_block_avx512_vnni)
DEFINE_MATVEC_Q6K_512(avx512_bw,   q6k_block_avx512_bw)

/* =========================================================================
 * AVX-512 Q4_0 & Q8_0 (VNNI + F/BW)
 * ========================================================================= */

static void matvec_q4_0_avx512_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK4_0;
    const g4_block_q4_0* rows = (const g4_block_q4_0*)W;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i off  = _mm256_set1_epi8(8);
    const __m256i zero = _mm256_setzero_si256();

    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d));
            const __m128i tmp = _mm_loadu_si128((const __m128i*)wr[i].qs);
            __m256i qx = _mm256_sub_epi8(_mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1), m4), off);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_dpbusd_epi32(zero, ax, sy);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        y[r] = hsum128_ps_512(_mm_add_ps(lo, hi));
    }
}

static void matvec_q4_0_avx512_bw(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK4_0;
    const g4_block_q4_0* rows = (const g4_block_q4_0*)W;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d));
            const __m128i tmp = _mm_loadu_si128((const __m128i*)wr[i].qs);
            __m256i qx = _mm256_sub_epi8(_mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1), m4), off);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        y[r] = hsum128_ps_512(_mm_add_ps(lo, hi));
    }
}

static void matvec_q8_0_avx512_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i zero = _mm256_setzero_si256();
    for (int r = r0; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d));
            __m256i qx = _mm256_loadu_si256((const __m256i*)wr[i].qs);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_dpbusd_epi32(zero, ax, sy);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        y[r] = hsum128_ps_512(_mm_add_ps(lo, hi));
    }
}

static void matvec_q8_0_avx512_bw(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d));
            __m256i qx = _mm256_loadu_si256((const __m256i*)wr[i].qs);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        y[r] = hsum128_ps_512(_mm_add_ps(lo, hi));
    }
}

/* =========================================================================
 * AVX-512 F32 / BF16 / F16 4-row parallel Matvec
 * ========================================================================= */

static void matvec_f32_avx512(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const float* rows = (const float*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const float* w0 = rows + (size_t)(r + 0) * k;
        const float* w1 = rows + (size_t)(r + 1) * k;
        const float* w2 = rows + (size_t)(r + 2) * k;
        const float* w3 = rows + (size_t)(r + 3) * k;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) {
            __m512 xv = _mm512_loadu_ps(x + i);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + i), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + i), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + i), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + i), xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += w0[i] * xv; s1 += w1[i] * xv; s2 += w2[i] * xv; s3 += w3[i] * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const float* w0 = rows + (size_t)r * k;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + i), _mm512_loadu_ps(x + i), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; i < k; ++i) s0 += w0[i] * x[i];
        y[r] = s0;
    }
}

static void matvec_bf16_avx512(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = rows + (size_t)(r + 0) * k;
        const uint16_t* w1 = rows + (size_t)(r + 1) * k;
        const uint16_t* w2 = rows + (size_t)(r + 2) * k;
        const uint16_t* w3 = rows + (size_t)(r + 3) * k;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) {
            __m512 xv = _mm512_loadu_ps(x + i);
            __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w0 + i))), 16));
            __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w1 + i))), 16));
            __m512 f2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2 + i))), 16));
            __m512 f3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w3 + i))), 16));
            a0 = _mm512_fmadd_ps(f0, xv, a0);
            a1 = _mm512_fmadd_ps(f1, xv, a1);
            a2 = _mm512_fmadd_ps(f2, xv, a2);
            a3 = _mm512_fmadd_ps(f3, xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += g4_bf16_to_fp32(w0[i]) * xv; s1 += g4_bf16_to_fp32(w1[i]) * xv;
            s2 += g4_bf16_to_fp32(w2[i]) * xv; s3 += g4_bf16_to_fp32(w3[i]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = rows + (size_t)r * k;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) {
            __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w0 + i))), 16));
            a0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(x + i), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        for (; i < k; ++i) s0 += g4_bf16_to_fp32(w0[i]) * x[i];
        y[r] = s0;
    }
}

static void matvec_f16_avx512(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = rows + (size_t)(r + 0) * k;
        const uint16_t* w1 = rows + (size_t)(r + 1) * k;
        const uint16_t* w2 = rows + (size_t)(r + 2) * k;
        const uint16_t* w3 = rows + (size_t)(r + 3) * k;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) {
            __m512 xv = _mm512_loadu_ps(x + i);
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + i))), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w1 + i))), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w2 + i))), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w3 + i))), xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += g4_fp16_to_fp32(w0[i]) * xv; s1 += g4_fp16_to_fp32(w1[i]) * xv;
            s2 += g4_fp16_to_fp32(w2[i]) * xv; s3 += g4_fp16_to_fp32(w3[i]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = rows + (size_t)r * k;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + i))), _mm512_loadu_ps(x + i), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; i < k; ++i) s0 += g4_fp16_to_fp32(w0[i]) * x[i];
        y[r] = s0;
    }
}

/* =========================================================================
 * AVX-512 Vector Ops
 * ========================================================================= */

static void rmsnorm_avx512(float* G4_RESTRICT dst, const float* G4_RESTRICT src, const float* G4_RESTRICT w, int n, float eps) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    float ss = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(src + i), vinv), _mm512_loadu_ps(w + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * inv * w[i];
}

static void rmsnorm_now_avx512(float* G4_RESTRICT dst, const float* G4_RESTRICT src, int n, float eps) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    float ss = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 15 < n; i += 16) _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vinv));
    for (; i < n; ++i) dst[i] = src[i] * inv;
}

static float dot_f32_avx512(const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void axpy_f32_avx512(float* G4_RESTRICT y, const float* G4_RESTRICT x, float a, int n) {
    __m512 va = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

static void vec_add_avx512(float* G4_RESTRICT dst, const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    int i = 0;
    for (; i + 15 < n; i += 16) _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

static void vec_scale_avx512(float* G4_RESTRICT dst, const float* G4_RESTRICT src, float s, int n) {
    __m512 vs = _mm512_set1_ps(s);
    int i = 0;
    for (; i + 15 < n; i += 16) _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vs));
    for (; i < n; ++i) dst[i] = src[i] * s;
}

void g4_init_kernels_avx512(gemma4_kernels* k, int has_vnni) {
    k->name          = has_vnni ? "AVX512_VNNI" : "AVX512";
    k->quantize_q8_K = quantize_q8_K_avx512;
    k->quantize_q8_0 = quantize_q8_0_avx512;
    k->matvec_q4_K   = has_vnni ? matvec_q4_K_avx512_vnni : matvec_q4_K_avx512_bw;
    k->matvec_q5_K   = has_vnni ? matvec_q5_K_avx512_vnni : matvec_q5_K_avx512_bw;
    k->matvec_q6_K   = has_vnni ? matvec_q6_K_avx512_vnni : matvec_q6_K_avx512_bw;
    k->matvec_q4_0   = has_vnni ? matvec_q4_0_avx512_vnni : matvec_q4_0_avx512_bw;
    k->matvec_q8_0   = has_vnni ? matvec_q8_0_avx512_vnni : matvec_q8_0_avx512_bw;
    k->matvec_f32    = matvec_f32_avx512;
    k->matvec_bf16   = matvec_bf16_avx512;
    k->matvec_f16    = matvec_f16_avx512;
    k->matmat_q4_K   = has_vnni ? matmat_q4_K_avx512_vnni : matmat_q4_K_avx512_bw;
    k->matmat_q5_K   = has_vnni ? matmat_q5_K_avx512_vnni : matmat_q5_K_avx512_bw;
    k->matmat_q6_K   = has_vnni ? matmat_q6_K_avx512_vnni : matmat_q6_K_avx512_bw;
    k->rmsnorm       = rmsnorm_avx512;
    k->rmsnorm_now   = rmsnorm_now_avx512;
    k->dot_f32       = dot_f32_avx512;
    k->axpy_f32      = axpy_f32_avx512;
    k->vec_add       = vec_add_avx512;
    k->vec_scale     = vec_scale_avx512;
}

#else
void g4_init_kernels_avx512(gemma4_kernels* k, int has_vnni) {
    (void)has_vnni;
    g4_init_kernels_avx2(k);
}
#endif
