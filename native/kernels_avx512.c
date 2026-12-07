#include "gemma4_internal.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(_MSC_VER) && defined(__AVX512F__))

#if !defined(_MSC_VER) && !defined(_mm512_setr_epi16)
#define _mm512_setr_epi16( \
    e0,  e1,  e2,  e3,  e4,  e5,  e6,  e7,  e8,  e9,  e10, e11, e12, e13, e14, e15, \
    e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29, e30, e31) \
    _mm512_set_epi16( \
    e31, e30, e29, e28, e27, e26, e25, e24, e23, e22, e21, e20, e19, e18, e17, e16, \
    e15, e14, e13, e12, e11, e10, e9,  e8,  e7,  e6,  e5,  e4,  e3,  e2,  e1,  e0)
#endif

/* Streaming prefetch hint for large Q4_K / Q6_K weights (> L3 cache size).
 * _MM_HINT_NTA avoids evicting the 44 MB Q8_0 PLE weights & KV cache from 3D V-Cache. */
#ifndef G4_PF_STREAM
#define G4_PF_STREAM _MM_HINT_NTA
#endif

/* Row unroll factor for Q4_K / Q6_K matvec (2 or 4; benchmarkable) */
#ifndef G4_Q4K_UNROLL_512
#define G4_Q4K_UNROLL_512 4
#endif
#ifndef G4_Q6K_UNROLL_512
#define G4_Q6K_UNROLL_512 4
#endif

G4_INLINE float hsum128_ps_512(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Hardware F16C FP16 -> FP32 (eliminates 256 KB LUT L1 cache misses) */
G4_INLINE float f16_to_f32_512(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

G4_INLINE void f16_pair_to_f32_512(const void* p, float* d0, float* d1) {
    int bits;
    memcpy(&bits, p, 4);
    __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    *d0 = _mm_cvtss_f32(f);
    *d1 = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
}

/* =========================================================================
 * Fast Vectorized exp(t) for t in [-40, 0] (max relative error < 2e-7)
 * ========================================================================= */

G4_INLINE __m512 fast_exp_neg_avx512(__m512 t) {
    const __m512 log2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 c6     = _mm512_set1_ps(1.38888889e-3f);
    const __m512 c5     = _mm512_set1_ps(8.33333333e-3f);
    const __m512 c4     = _mm512_set1_ps(4.16666667e-2f);
    const __m512 c3     = _mm512_set1_ps(1.66666667e-1f);
    const __m512 c2     = _mm512_set1_ps(5.00000000e-1f);
    const __m512 one    = _mm512_set1_ps(1.0f);

    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(t, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(kf, ln2_hi, t);
    r         = _mm512_fnmadd_ps(kf, ln2_lo, r);

    __m512 p = _mm512_fmadd_ps(c6, r, c5);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);

    __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

/* =========================================================================
 * AVX-512 Activation Quantization (Q8_K & Q8_0)
 * ========================================================================= */

static void quantize_q8_K_avx512(const float* G4_RESTRICT x, g4_block_q8_K* G4_RESTRICT y, int k) {
    const int nb = k / QK_K;
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        __m512 vmax0 = _mm512_setzero_ps();
        __m512 vmax1 = _mm512_setzero_ps();
        __m512 vmin0 = _mm512_setzero_ps();
        __m512 vmin1 = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            __m512 v0 = _mm512_loadu_ps(x + j);
            __m512 v1 = _mm512_loadu_ps(x + j + 16);
            vmax0 = _mm512_max_ps(vmax0, v0);
            vmax1 = _mm512_max_ps(vmax1, v1);
            vmin0 = _mm512_min_ps(vmin0, v0);
            vmin1 = _mm512_min_ps(vmin1, v1);
        }
        const float max_pos = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        const float min_neg = _mm512_reduce_min_ps(_mm512_min_ps(vmin0, vmin1));
        const float maxv = (max_pos >= -min_neg) ? max_pos : min_neg;
        if (maxv == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }

        const float iscale = -127.0f / maxv;
        y[i].d = 1.0f / iscale;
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
        y[i].d = (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0);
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
 * Q4_K x Q8_K Block Kernels: Low-Register-Pressure VNNI & Non-VNNI BW
 * ========================================================================= */

G4_INLINE void q4k_block_avx512_vnni(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    __m512i y_lo0, __m512i y_hi0,
    __m512i y_lo1, __m512i y_hi1,
    __m512i m4, __m512i zero,
    __m512i idx16_0123, __m512i idx16_4567,
    __m512* acc,
    __m128* acc_m
) {
    const uint32_t kmask1 = 0x3f3f3f3fu;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t kmask3 = 0x03030303u;

    float bd, bdmin;
    f16_pair_to_f32_512(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    const __m512i sc16_z = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[1], utmp[0])));

    /* Zero vpmulld: pack 14-bit dpbusd outputs to int16 and scale+sum via vpmaddwd! */
    __m512i q4b = _mm512_loadu_si512((const __m512i*)(b->qs + 0));
    __m512i d0  = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q4b, m4), y_lo0);
    __m512i d1  = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4), y_hi0);
    __m512i sumi = _mm512_madd_epi16(_mm512_packs_epi32(d0, d1), _mm512_permutexvar_epi16(idx16_0123, sc16_z));

    q4b = _mm512_loadu_si512((const __m512i*)(b->qs + 64));
    d0  = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q4b, m4), y_lo1);
    d1  = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4), y_hi1);
    sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(_mm512_packs_epi32(d0, d1), _mm512_permutexvar_epi16(idx16_4567, sc16_z)));

    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);
}

G4_INLINE void q4k_block_avx512_bw(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    __m512i y_lo0, __m512i y_hi0,
    __m512i y_lo1, __m512i y_hi1,
    __m512i m4, __m512i ones16,
    __m512i idx16_0123, __m512i idx16_4567,
    __m512* acc,
    __m128* acc_m
) {
    const uint32_t kmask1 = 0x3f3f3f3fu;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t kmask3 = 0x03030303u;

    float bd, bdmin;
    f16_pair_to_f32_512(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    const __m512i sc16_z = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[1], utmp[0])));

    __m512i q4b = _mm512_loadu_si512((const __m512i*)(b->qs + 0));
    __m512i d0  = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(q4b, m4), y_lo0), ones16);
    __m512i d1  = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4), y_hi0), ones16);
    __m512i sumi = _mm512_madd_epi16(_mm512_packs_epi32(d0, d1), _mm512_permutexvar_epi16(idx16_0123, sc16_z));

    q4b = _mm512_loadu_si512((const __m512i*)(b->qs + 64));
    d0  = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(q4b, m4), y_lo1), ones16);
    d1  = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4), y_hi1), ones16);
    sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(_mm512_packs_epi32(d0, d1), _mm512_permutexvar_epi16(idx16_4567, sc16_z)));

    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);
}

/* Pre-packed 4-token Q8_K tile for high-throughput prefill matmat_q4_K */
typedef struct {
    G4_ALIGN(64) __m512i lo0[4];
    G4_ALIGN(64) __m512i hi0[4];
    G4_ALIGN(64) __m512i lo1[4];
    G4_ALIGN(64) __m512i hi1[4];
    G4_ALIGN(64) __m512i q8s_4;
    G4_ALIGN(64) __m512  yd_4;
    float d[4];
} g4_q8k_pack4_512;

G4_INLINE void pack4_q8k_block_512(
    const g4_block_q8_K* xb0, const g4_block_q8_K* xb1,
    const g4_block_q8_K* xb2, const g4_block_q8_K* xb3,
    g4_q8k_pack4_512* dst
) {
    __m128i s0, s1, s2, s3;
    load_q8k_for_q4k_512(xb0, &dst->lo0[0], &dst->hi0[0], &dst->lo1[0], &dst->hi1[0], &s0);
    load_q8k_for_q4k_512(xb1, &dst->lo0[1], &dst->hi0[1], &dst->lo1[1], &dst->hi1[1], &s1);
    load_q8k_for_q4k_512(xb2, &dst->lo0[2], &dst->hi0[2], &dst->lo1[2], &dst->hi1[2], &s2);
    load_q8k_for_q4k_512(xb3, &dst->lo0[3], &dst->hi0[3], &dst->lo1[3], &dst->hi1[3], &s3);

    __m256i s01 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
    __m256i s23 = _mm256_inserti128_si256(_mm256_castsi128_si256(s2), s3, 1);
    dst->q8s_4 = _mm512_inserti64x4(_mm512_castsi256_si512(s01), s23, 1);

    dst->d[0] = xb0->d; dst->d[1] = xb1->d; dst->d[2] = xb2->d; dst->d[3] = xb3->d;
    __m256 d01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(xb0->d)), _mm_set1_ps(xb1->d), 1);
    __m256 d23 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(xb2->d)), _mm_set1_ps(xb3->d), 1);
    dst->yd_4 = _mm512_insertf32x8(_mm512_castps256_ps512(d01), d23, 1);
}

#define Q4K_UNPACK_SCALES_512(bptr, bd_var, bdmin_var, scz_var, mins16_var) \
    float bd_var, bdmin_var; \
    f16_pair_to_f32_512(&(bptr)->d, &bd_var, &bdmin_var); \
    uint32_t utmp_##bd_var[4]; \
    memcpy(utmp_##bd_var, (bptr)->scales, 12); \
    utmp_##bd_var[3] = ((utmp_##bd_var[2] >> 4) & 0x0f0f0f0fu) | (((utmp_##bd_var[1] >> 6) & 0x03030303u) << 4); \
    { uint32_t uaux_ = utmp_##bd_var[1] & 0x3f3f3f3fu; \
      utmp_##bd_var[1] = (utmp_##bd_var[2] & 0x0f0f0f0fu) | (((utmp_##bd_var[0] >> 6) & 0x03030303u) << 4); \
      utmp_##bd_var[2] = uaux_; \
      utmp_##bd_var[0] &= 0x3f3f3f3fu; } \
    const __m128i mins16_var = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp_##bd_var[3], utmp_##bd_var[2])); \
    const __m512i scz_var = _mm512_castsi256_si512(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, utmp_##bd_var[1], utmp_##bd_var[0])))

#define Q4K_REDUCE_M4_LANE(m512, lane) hsum128_ps_512(_mm512_extractf32x4_ps((m512), (lane)))

#define G4_Q4K_MM2_STEP(t, acc0, acc1, lo_arr, hi_arr, DOT_EXPR) do { \
    const __m512i yl_ = (lo_arr)[t]; \
    const __m512i yh_ = (hi_arr)[t]; \
    __m512i sm0_ = _mm512_add_epi32(_mm512_mullo_epi32(DOT_EXPR(q0l, yl_), s0l), \
                                    _mm512_mullo_epi32(DOT_EXPR(q0h, yh_), s0h)); \
    __m512i sm1_ = _mm512_add_epi32(_mm512_mullo_epi32(DOT_EXPR(q1l, yl_), s1l), \
                                    _mm512_mullo_epi32(DOT_EXPR(q1h, yh_), s1h)); \
    (acc0) = _mm512_fmadd_ps(_mm512_set1_ps(d0 * px[i].d[t]), _mm512_cvtepi32_ps(sm0_), (acc0)); \
    (acc1) = _mm512_fmadd_ps(_mm512_set1_ps(d1 * px[i].d[t]), _mm512_cvtepi32_ps(sm1_), (acc1)); \
} while (0)

#define G4_Q4K_MM1_STEP(t, acc0, lo_arr, hi_arr, d_arr, DOT_EXPR) do { \
    __m512i sm0_ = _mm512_add_epi32(_mm512_mullo_epi32(DOT_EXPR(q0l, (lo_arr)[t]), s0l), \
                                    _mm512_mullo_epi32(DOT_EXPR(q0h, (hi_arr)[t]), s0h)); \
    (acc0) = _mm512_fmadd_ps(_mm512_set1_ps(d0 * (d_arr)[t]), _mm512_cvtepi32_ps(sm0_), (acc0)); \
} while (0)

#define DEFINE_MATVEC_Q4K_512(SUFFIX, BLOCK_FN, AUX_INIT, DOT_EXPR) \
static void matvec_q4_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) { \
    const int nb = k / QK_K; \
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W; \
    const __m512i m4  = _mm512_set1_epi8(0x0F); \
    const __m512i aux = AUX_INIT; \
    const __m512i idx16_0123 = _mm512_setr_epi16(0,0,0,0,1,1,1,1, 0,0,0,0,1,1,1,1, 2,2,2,2,3,3,3,3, 2,2,2,2,3,3,3,3); \
    const __m512i idx16_4567 = _mm512_setr_epi16(4,4,4,4,5,5,5,5, 4,4,4,4,5,5,5,5, 6,6,6,6,7,7,7,7, 6,6,6,6,7,7,7,7); \
    int r = r0; \
    if (G4_Q4K_UNROLL_512 == 4) { \
        for (; r + 3 < r1; r += 4) { \
            const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb; \
            const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb; \
            const g4_block_q4_K* w2 = rows + (size_t)(r + 2) * nb; \
            const g4_block_q4_K* w3 = rows + (size_t)(r + 3) * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                if (i + 2 < nb) { \
                    _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM); \
                } \
                __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
                __m128i q8s; \
                load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
                const float yd = x[i].d; \
                BLOCK_FN(w0 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a0, &m0); \
                BLOCK_FN(w1 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a1, &m1); \
                BLOCK_FN(w2 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a2, &m2); \
                BLOCK_FN(w3 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a3, &m3); \
            } \
            y[r + 0] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
            y[r + 1] = _mm512_reduce_add_ps(a1) + hsum128_ps_512(m1); \
            y[r + 2] = _mm512_reduce_add_ps(a2) + hsum128_ps_512(m2); \
            y[r + 3] = _mm512_reduce_add_ps(a3) + hsum128_ps_512(m3); \
        } \
    } else { \
        for (; r + 1 < r1; r += 2) { \
            const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb; \
            const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(); \
            __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                if (i + 2 < nb) { \
                    _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM); \
                } \
                __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
                __m128i q8s; \
                load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
                const float yd = x[i].d; \
                BLOCK_FN(w0 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a0, &m0); \
                BLOCK_FN(w1 + i, yd, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a1, &m1); \
            } \
            y[r + 0] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
            y[r + 1] = _mm512_reduce_add_ps(a1) + hsum128_ps_512(m1); \
        } \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q4_K* w0 = rows + (size_t)r * nb; \
        __m512 a0 = _mm512_setzero_ps(); \
        __m128 m0 = _mm_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            __m512i y_lo0, y_hi0, y_lo1, y_hi1; \
            __m128i q8s; \
            load_q8k_for_q4k_512(x + i, &y_lo0, &y_hi0, &y_lo1, &y_hi1, &q8s); \
            BLOCK_FN(w0 + i, x[i].d, q8s, y_lo0, y_hi0, y_lo1, y_hi1, m4, aux, idx16_0123, idx16_4567, &a0, &m0); \
        } \
        y[r] = _mm512_reduce_add_ps(a0) + hsum128_ps_512(m0); \
    } \
} \
static void matmat_q4_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) { \
    const int nb = k / QK_K; \
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W; \
    const __m512i m4     = _mm512_set1_epi8(0x0F); \
    const __m512i aux    = AUX_INIT; \
    const __m512i idx_02 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2); \
    const __m512i idx_13 = _mm512_setr_epi32(1,1,1,1,1,1,1,1, 3,3,3,3,3,3,3,3); \
    const __m512i idx_46 = _mm512_setr_epi32(4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6); \
    const __m512i idx_57 = _mm512_setr_epi32(5,5,5,5,5,5,5,5, 7,7,7,7,7,7,7,7); \
    int b0 = 0; \
    for (; b0 + 3 < B; b0 += 4) { \
        const g4_block_q8_K* xb0 = X + (size_t)(b0 + 0) * x_blk_stride; \
        const g4_block_q8_K* xb1 = X + (size_t)(b0 + 1) * x_blk_stride; \
        const g4_block_q8_K* xb2 = X + (size_t)(b0 + 2) * x_blk_stride; \
        const g4_block_q8_K* xb3 = X + (size_t)(b0 + 3) * x_blk_stride; \
        if (nb <= 12) { \
            g4_q8k_pack4_512 px[12]; \
            for (int i = 0; i < nb; ++i) { \
                pack4_q8k_block_512(xb0 + i, xb1 + i, xb2 + i, xb3 + i, &px[i]); \
            } \
            int r = r0; \
            for (; r + 1 < r1; r += 2) { \
                const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb; \
                const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb; \
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(); \
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(); \
                __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps(); \
                for (int i = 0; i < nb; ++i) { \
                    Q4K_UNPACK_SCALES_512(w0 + i, d0, dmin0, scz0, mins0); \
                    Q4K_UNPACK_SCALES_512(w1 + i, d1, dmin1, scz1, mins1); \
                    m0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-dmin0), px[i].yd_4), \
                                         _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_broadcast_i32x4(mins0), px[i].q8s_4)), m0); \
                    m1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-dmin1), px[i].yd_4), \
                                         _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_broadcast_i32x4(mins1), px[i].q8s_4)), m1); \
                    /* Half 0: qs + 0 */ \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 0)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_02, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_13, scz0); \
                        const __m512i b1v = _mm512_loadu_si512((const __m512i*)(w1[i].qs + 0)); \
                        const __m512i q1l = _mm512_and_si512(b1v, m4); \
                        const __m512i q1h = _mm512_and_si512(_mm512_srli_epi16(b1v, 4), m4); \
                        const __m512i s1l = _mm512_permutexvar_epi32(idx_02, scz1); \
                        const __m512i s1h = _mm512_permutexvar_epi32(idx_13, scz1); \
                        G4_Q4K_MM2_STEP(0, a00, a10, px[i].lo0, px[i].hi0, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(1, a01, a11, px[i].lo0, px[i].hi0, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(2, a02, a12, px[i].lo0, px[i].hi0, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(3, a03, a13, px[i].lo0, px[i].hi0, DOT_EXPR); \
                    } \
                    /* Half 1: qs + 64 */ \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 64)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_46, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_57, scz0); \
                        const __m512i b1v = _mm512_loadu_si512((const __m512i*)(w1[i].qs + 64)); \
                        const __m512i q1l = _mm512_and_si512(b1v, m4); \
                        const __m512i q1h = _mm512_and_si512(_mm512_srli_epi16(b1v, 4), m4); \
                        const __m512i s1l = _mm512_permutexvar_epi32(idx_46, scz1); \
                        const __m512i s1h = _mm512_permutexvar_epi32(idx_57, scz1); \
                        G4_Q4K_MM2_STEP(0, a00, a10, px[i].lo1, px[i].hi1, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(1, a01, a11, px[i].lo1, px[i].hi1, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(2, a02, a12, px[i].lo1, px[i].hi1, DOT_EXPR); \
                        G4_Q4K_MM2_STEP(3, a03, a13, px[i].lo1, px[i].hi1, DOT_EXPR); \
                    } \
                } \
                Y[(size_t)(b0 + 0) * y_stride + r + 0] = _mm512_reduce_add_ps(a00) + Q4K_REDUCE_M4_LANE(m0, 0); \
                Y[(size_t)(b0 + 1) * y_stride + r + 0] = _mm512_reduce_add_ps(a01) + Q4K_REDUCE_M4_LANE(m0, 1); \
                Y[(size_t)(b0 + 2) * y_stride + r + 0] = _mm512_reduce_add_ps(a02) + Q4K_REDUCE_M4_LANE(m0, 2); \
                Y[(size_t)(b0 + 3) * y_stride + r + 0] = _mm512_reduce_add_ps(a03) + Q4K_REDUCE_M4_LANE(m0, 3); \
                Y[(size_t)(b0 + 0) * y_stride + r + 1] = _mm512_reduce_add_ps(a10) + Q4K_REDUCE_M4_LANE(m1, 0); \
                Y[(size_t)(b0 + 1) * y_stride + r + 1] = _mm512_reduce_add_ps(a11) + Q4K_REDUCE_M4_LANE(m1, 1); \
                Y[(size_t)(b0 + 2) * y_stride + r + 1] = _mm512_reduce_add_ps(a12) + Q4K_REDUCE_M4_LANE(m1, 2); \
                Y[(size_t)(b0 + 3) * y_stride + r + 1] = _mm512_reduce_add_ps(a13) + Q4K_REDUCE_M4_LANE(m1, 3); \
            } \
            for (; r < r1; ++r) { \
                const g4_block_q4_K* w0 = rows + (size_t)r * nb; \
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(); \
                __m512 m0 = _mm512_setzero_ps(); \
                for (int i = 0; i < nb; ++i) { \
                    Q4K_UNPACK_SCALES_512(w0 + i, d0, dmin0, scz0, mins0); \
                    m0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-dmin0), px[i].yd_4), \
                                         _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_broadcast_i32x4(mins0), px[i].q8s_4)), m0); \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 0)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_02, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_13, scz0); \
                        G4_Q4K_MM1_STEP(0, a00, px[i].lo0, px[i].hi0, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(1, a01, px[i].lo0, px[i].hi0, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(2, a02, px[i].lo0, px[i].hi0, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(3, a03, px[i].lo0, px[i].hi0, px[i].d, DOT_EXPR); \
                    } \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 64)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_46, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_57, scz0); \
                        G4_Q4K_MM1_STEP(0, a00, px[i].lo1, px[i].hi1, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(1, a01, px[i].lo1, px[i].hi1, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(2, a02, px[i].lo1, px[i].hi1, px[i].d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(3, a03, px[i].lo1, px[i].hi1, px[i].d, DOT_EXPR); \
                    } \
                } \
                Y[(size_t)(b0 + 0) * y_stride + r] = _mm512_reduce_add_ps(a00) + Q4K_REDUCE_M4_LANE(m0, 0); \
                Y[(size_t)(b0 + 1) * y_stride + r] = _mm512_reduce_add_ps(a01) + Q4K_REDUCE_M4_LANE(m0, 1); \
                Y[(size_t)(b0 + 2) * y_stride + r] = _mm512_reduce_add_ps(a02) + Q4K_REDUCE_M4_LANE(m0, 2); \
                Y[(size_t)(b0 + 3) * y_stride + r] = _mm512_reduce_add_ps(a03) + Q4K_REDUCE_M4_LANE(m0, 3); \
            } \
        } else { \
            /* Large-K fallback (nb > 12): unpack 1 block of 4 tokens on the fly */ \
            for (int r = r0; r < r1; ++r) { \
                const g4_block_q4_K* w0 = rows + (size_t)r * nb; \
                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(); \
                __m512 m0 = _mm512_setzero_ps(); \
                for (int i = 0; i < nb; ++i) { \
                    g4_q8k_pack4_512 pb; \
                    pack4_q8k_block_512(xb0 + i, xb1 + i, xb2 + i, xb3 + i, &pb); \
                    Q4K_UNPACK_SCALES_512(w0 + i, d0, dmin0, scz0, mins0); \
                    m0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-dmin0), pb.yd_4), \
                                         _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_broadcast_i32x4(mins0), pb.q8s_4)), m0); \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 0)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_02, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_13, scz0); \
                        G4_Q4K_MM1_STEP(0, a00, pb.lo0, pb.hi0, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(1, a01, pb.lo0, pb.hi0, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(2, a02, pb.lo0, pb.hi0, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(3, a03, pb.lo0, pb.hi0, pb.d, DOT_EXPR); \
                    } \
                    { \
                        const __m512i b0v = _mm512_loadu_si512((const __m512i*)(w0[i].qs + 64)); \
                        const __m512i q0l = _mm512_and_si512(b0v, m4); \
                        const __m512i q0h = _mm512_and_si512(_mm512_srli_epi16(b0v, 4), m4); \
                        const __m512i s0l = _mm512_permutexvar_epi32(idx_46, scz0); \
                        const __m512i s0h = _mm512_permutexvar_epi32(idx_57, scz0); \
                        G4_Q4K_MM1_STEP(0, a00, pb.lo1, pb.hi1, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(1, a01, pb.lo1, pb.hi1, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(2, a02, pb.lo1, pb.hi1, pb.d, DOT_EXPR); \
                        G4_Q4K_MM1_STEP(3, a03, pb.lo1, pb.hi1, pb.d, DOT_EXPR); \
                    } \
                } \
                Y[(size_t)(b0 + 0) * y_stride + r] = _mm512_reduce_add_ps(a00) + Q4K_REDUCE_M4_LANE(m0, 0); \
                Y[(size_t)(b0 + 1) * y_stride + r] = _mm512_reduce_add_ps(a01) + Q4K_REDUCE_M4_LANE(m0, 1); \
                Y[(size_t)(b0 + 2) * y_stride + r] = _mm512_reduce_add_ps(a02) + Q4K_REDUCE_M4_LANE(m0, 2); \
                Y[(size_t)(b0 + 3) * y_stride + r] = _mm512_reduce_add_ps(a03) + Q4K_REDUCE_M4_LANE(m0, 3); \
            } \
        } \
    } \
    for (; b0 < B; ++b0) { \
        matvec_q4_K_##SUFFIX(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1); \
    } \
}

#define G4_DOT512_VNNI(a, b) _mm512_dpbusd_epi32(aux, (a), (b))
#define G4_DOT512_BW(a, b)   _mm512_madd_epi16(_mm512_maddubs_epi16((a), (b)), aux)

DEFINE_MATVEC_Q4K_512(avx512_vnni, q4k_block_avx512_vnni, _mm512_setzero_si512(), G4_DOT512_VNNI)
DEFINE_MATVEC_Q4K_512(avx512_bw,   q4k_block_avx512_bw,   _mm512_set1_epi16(1),   G4_DOT512_BW)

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
    float bd, bdmin; \
    f16_pair_to_f32_512(&b->d, &bd, &bdmin); \
    const float d    = yd * bd; \
    const float dmin = -yd * bdmin; \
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
 * Q6_K x Q8_K Block Kernels: Zero-vpmulld Low-Register-Pressure VNNI & BW
 * ========================================================================= */

#define Q6K_BLOCK_SEQ_BODY(DOT_OP) \
    const float d = yd * f16_to_f32_512(b->d); \
    const __m256i sc16_256 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)b->scales)); \
    const __m512i sc16_z   = _mm512_castsi256_si512(sc16_256); \
    const __m512i sub_term = _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, bsums16), 5)); \
    __m512i ql = _mm512_loadu_si512((const __m512i*)(b->ql + 0)); \
    __m256i qh = _mm256_loadu_si256((const __m256i*)(b->qh + 0)); \
    __m512i q6a = _mm512_or_si512(_mm512_and_si512(ql, m15), _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), \
        _mm256_slli_epi16(_mm256_and_si256(qh, m12), 2), 1)); \
    __m512i q6b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m15), _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_and_si256(qh, m48)), \
        _mm256_srli_epi16(_mm256_and_si256(qh, m192), 2), 1)); \
    __m512i sumi = _mm512_madd_epi16(_mm512_packs_epi32(DOT_OP(q6a, y0), DOT_OP(q6b, y1)), \
                                     _mm512_permutexvar_epi16(idx16_01, sc16_z)); \
    ql = _mm512_loadu_si512((const __m512i*)(b->ql + 64)); \
    qh = _mm256_loadu_si256((const __m256i*)(b->qh + 32)); \
    q6a = _mm512_or_si512(_mm512_and_si512(ql, m15), _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), \
        _mm256_slli_epi16(_mm256_and_si256(qh, m12), 2), 1)); \
    q6b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m15), _mm512_inserti64x4( \
        _mm512_castsi256_si512(_mm256_and_si256(qh, m48)), \
        _mm256_srli_epi16(_mm256_and_si256(qh, m192), 2), 1)); \
    sumi = _mm512_add_epi32(sumi, _mm512_madd_epi16(_mm512_packs_epi32(DOT_OP(q6a, y2), DOT_OP(q6b, y3)), \
                                                    _mm512_permutexvar_epi16(idx16_23, sc16_z))); \
    sumi = _mm512_sub_epi32(sumi, sub_term); \
    *acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), *acc);

G4_INLINE void q6k_block_avx512_vnni(
    const g4_block_q6_K* G4_RESTRICT b, float yd, __m256i bsums16,
    __m512i y0, __m512i y1, __m512i y2, __m512i y3,
    __m512i m15, __m256i m3, __m256i m12, __m256i m48, __m256i m192,
    __m512i aux, __m512i idx16_01, __m512i idx16_23,
    __m512* acc
) {
    Q6K_BLOCK_SEQ_BODY(G4_DOT512_VNNI)
}

G4_INLINE void q6k_block_avx512_bw(
    const g4_block_q6_K* G4_RESTRICT b, float yd, __m256i bsums16,
    __m512i y0, __m512i y1, __m512i y2, __m512i y3,
    __m512i m15, __m256i m3, __m256i m12, __m256i m48, __m256i m192,
    __m512i aux, __m512i idx16_01, __m512i idx16_23,
    __m512* acc
) {
    Q6K_BLOCK_SEQ_BODY(G4_DOT512_BW)
}

#define G4_Q6_MM2_H0(t, acc0, acc1, DOT_EXPR) do { \
    const __m512i ya_ = _mm512_loadu_si512((const __m512i*)(xb[t][i].qs + 0)); \
    const __m512i yb_ = _mm512_loadu_si512((const __m512i*)(xb[t][i].qs + 64)); \
    const __m256i bs_ = _mm256_loadu_si256((const __m256i*)xb[t][i].bsums); \
    const float yd_ = xb[t][i].d; \
    __m512i sm0_ = _mm512_sub_epi32( \
        _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(q0a, ya_), DOT_EXPR(q0b, yb_)), s0ab), \
        _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc0_16, bs_), 5))); \
    __m512i sm1_ = _mm512_sub_epi32( \
        _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(q1a, ya_), DOT_EXPR(q1b, yb_)), s1ab), \
        _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc1_16, bs_), 5))); \
    (acc0) = _mm512_fmadd_ps(_mm512_set1_ps(d0 * yd_), _mm512_cvtepi32_ps(sm0_), (acc0)); \
    (acc1) = _mm512_fmadd_ps(_mm512_set1_ps(d1 * yd_), _mm512_cvtepi32_ps(sm1_), (acc1)); \
} while (0)

#define G4_Q6_MM2_H1(t, acc0, acc1, DOT_EXPR) do { \
    const __m512i ya_ = _mm512_loadu_si512((const __m512i*)(xb[t][i].qs + 128)); \
    const __m512i yb_ = _mm512_loadu_si512((const __m512i*)(xb[t][i].qs + 192)); \
    const float yd_ = xb[t][i].d; \
    __m512i sm0_ = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(q0a, ya_), DOT_EXPR(q0b, yb_)), s0ab); \
    __m512i sm1_ = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(q1a, ya_), DOT_EXPR(q1b, yb_)), s1ab); \
    (acc0) = _mm512_fmadd_ps(_mm512_set1_ps(d0 * yd_), _mm512_cvtepi32_ps(sm0_), (acc0)); \
    (acc1) = _mm512_fmadd_ps(_mm512_set1_ps(d1 * yd_), _mm512_cvtepi32_ps(sm1_), (acc1)); \
} while (0)

#define DEFINE_MATVEC_Q6K_512(SUFFIX, BLOCK_FN, AUX_INIT, DOT_EXPR) \
static void matvec_q6_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) { \
    const int nb = k / QK_K; \
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W; \
    const __m512i m15  = _mm512_set1_epi8(15); \
    const __m256i m3   = _mm256_set1_epi8(3); \
    const __m256i m12  = _mm256_set1_epi8(12); \
    const __m256i m48  = _mm256_set1_epi8(48); \
    const __m256i m192 = _mm256_set1_epi8((char)-64); \
    const __m512i aux  = AUX_INIT; \
    const __m512i idx16_01 = _mm512_setr_epi16(0,0,0,0,4,4,4,4, 1,1,1,1,5,5,5,5, 2,2,2,2,6,6,6,6, 3,3,3,3,7,7,7,7); \
    const __m512i idx16_23 = _mm512_setr_epi16(8,8,8,8,12,12,12,12, 9,9,9,9,13,13,13,13, 10,10,10,10,14,14,14,14, 11,11,11,11,15,15,15,15); \
    int r = r0; \
    if (G4_Q6K_UNROLL_512 == 4) { \
        for (; r + 3 < r1; r += 4) { \
            const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb; \
            const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb; \
            const g4_block_q6_K* w2 = rows + (size_t)(r + 2) * nb; \
            const g4_block_q6_K* w3 = rows + (size_t)(r + 3) * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                if (i + 2 < nb) { \
                    _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 128, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 128, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w2 + i + 2) + 128, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w3 + i + 2) + 128, G4_PF_STREAM); \
                } \
                const float yd = x[i].d; \
                const __m256i bsums16 = _mm256_loadu_si256((const __m256i*)x[i].bsums); \
                const __m512i y0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0)); \
                const __m512i y1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64)); \
                const __m512i y2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128)); \
                const __m512i y3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192)); \
                BLOCK_FN(w0 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a0); \
                BLOCK_FN(w1 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a1); \
                BLOCK_FN(w2 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a2); \
                BLOCK_FN(w3 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a3); \
            } \
            y[r + 0] = _mm512_reduce_add_ps(a0); \
            y[r + 1] = _mm512_reduce_add_ps(a1); \
            y[r + 2] = _mm512_reduce_add_ps(a2); \
            y[r + 3] = _mm512_reduce_add_ps(a3); \
        } \
    } else { \
        for (; r + 1 < r1; r += 2) { \
            const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb; \
            const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                if (i + 2 < nb) { \
                    _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w0 + i + 2) + 128, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM); \
                    _mm_prefetch((const char*)(w1 + i + 2) + 128, G4_PF_STREAM); \
                } \
                const float yd = x[i].d; \
                const __m256i bsums16 = _mm256_loadu_si256((const __m256i*)x[i].bsums); \
                const __m512i y0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0)); \
                const __m512i y1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64)); \
                const __m512i y2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128)); \
                const __m512i y3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192)); \
                BLOCK_FN(w0 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a0); \
                BLOCK_FN(w1 + i, yd, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a1); \
            } \
            y[r + 0] = _mm512_reduce_add_ps(a0); \
            y[r + 1] = _mm512_reduce_add_ps(a1); \
        } \
    } \
    for (; r < r1; ++r) { \
        const g4_block_q6_K* w0 = rows + (size_t)r * nb; \
        __m512 a0 = _mm512_setzero_ps(); \
        for (int i = 0; i < nb; ++i) { \
            const __m256i bsums16 = _mm256_loadu_si256((const __m256i*)x[i].bsums); \
            const __m512i y0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0)); \
            const __m512i y1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64)); \
            const __m512i y2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128)); \
            const __m512i y3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192)); \
            BLOCK_FN(w0 + i, x[i].d, bsums16, y0, y1, y2, y3, m15, m3, m12, m48, m192, aux, idx16_01, idx16_23, &a0); \
        } \
        y[r] = _mm512_reduce_add_ps(a0); \
    } \
} \
static void matmat_q6_K_##SUFFIX(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) { \
    const int nb = k / QK_K; \
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W; \
    const __m512i m15  = _mm512_set1_epi8(15); \
    const __m256i m3   = _mm256_set1_epi8(3); \
    const __m256i m12  = _mm256_set1_epi8(12); \
    const __m256i m48  = _mm256_set1_epi8(48); \
    const __m256i m192 = _mm256_set1_epi8((char)-64); \
    const __m512i aux  = AUX_INIT; \
    const __m512i idx16_01 = _mm512_setr_epi16(0,0,0,0,4,4,4,4, 1,1,1,1,5,5,5,5, 2,2,2,2,6,6,6,6, 3,3,3,3,7,7,7,7); \
    const __m512i idx16_23 = _mm512_setr_epi16(8,8,8,8,12,12,12,12, 9,9,9,9,13,13,13,13, 10,10,10,10,14,14,14,14, 11,11,11,11,15,15,15,15); \
    int b0 = 0; \
    for (; b0 + 3 < B; b0 += 4) { \
        const g4_block_q8_K* xb[4] = { \
            X + (size_t)(b0 + 0) * x_blk_stride, \
            X + (size_t)(b0 + 1) * x_blk_stride, \
            X + (size_t)(b0 + 2) * x_blk_stride, \
            X + (size_t)(b0 + 3) * x_blk_stride \
        }; \
        int r = r0; \
        for (; r + 1 < r1; r += 2) { \
            const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb; \
            const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb; \
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(); \
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                const float d0 = f16_to_f32_512(w0[i].d); \
                const float d1 = f16_to_f32_512(w1[i].d); \
                const __m256i sc0_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w0[i].scales)); \
                const __m256i sc1_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w1[i].scales)); \
                const __m512i sc0_z  = _mm512_castsi256_si512(sc0_16); \
                const __m512i sc1_z  = _mm512_castsi256_si512(sc1_16); \
                { \
                    const __m512i ql0 = _mm512_loadu_si512((const __m512i*)(w0[i].ql + 0)); \
                    const __m256i qh0 = _mm256_loadu_si256((const __m256i*)(w0[i].qh + 0)); \
                    const __m512i q0a = _mm512_or_si512(_mm512_and_si512(ql0, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh0, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh0, m12), 2), 1)); \
                    const __m512i q0b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh0, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh0, m192), 2), 1)); \
                    const __m512i s0ab = _mm512_permutexvar_epi16(idx16_01, sc0_z); \
                    const __m512i ql1 = _mm512_loadu_si512((const __m512i*)(w1[i].ql + 0)); \
                    const __m256i qh1 = _mm256_loadu_si256((const __m256i*)(w1[i].qh + 0)); \
                    const __m512i q1a = _mm512_or_si512(_mm512_and_si512(ql1, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh1, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh1, m12), 2), 1)); \
                    const __m512i q1b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh1, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh1, m192), 2), 1)); \
                    const __m512i s1ab = _mm512_permutexvar_epi16(idx16_01, sc1_z); \
                    G4_Q6_MM2_H0(0, a00, a10, DOT_EXPR); G4_Q6_MM2_H0(1, a01, a11, DOT_EXPR); \
                    G4_Q6_MM2_H0(2, a02, a12, DOT_EXPR); G4_Q6_MM2_H0(3, a03, a13, DOT_EXPR); \
                } \
                { \
                    const __m512i ql0 = _mm512_loadu_si512((const __m512i*)(w0[i].ql + 64)); \
                    const __m256i qh0 = _mm256_loadu_si256((const __m256i*)(w0[i].qh + 32)); \
                    const __m512i q0a = _mm512_or_si512(_mm512_and_si512(ql0, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh0, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh0, m12), 2), 1)); \
                    const __m512i q0b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh0, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh0, m192), 2), 1)); \
                    const __m512i s0ab = _mm512_permutexvar_epi16(idx16_23, sc0_z); \
                    const __m512i ql1 = _mm512_loadu_si512((const __m512i*)(w1[i].ql + 64)); \
                    const __m256i qh1 = _mm256_loadu_si256((const __m256i*)(w1[i].qh + 32)); \
                    const __m512i q1a = _mm512_or_si512(_mm512_and_si512(ql1, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh1, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh1, m12), 2), 1)); \
                    const __m512i q1b = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh1, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh1, m192), 2), 1)); \
                    const __m512i s1ab = _mm512_permutexvar_epi16(idx16_23, sc1_z); \
                    G4_Q6_MM2_H1(0, a00, a10, DOT_EXPR); G4_Q6_MM2_H1(1, a01, a11, DOT_EXPR); \
                    G4_Q6_MM2_H1(2, a02, a12, DOT_EXPR); G4_Q6_MM2_H1(3, a03, a13, DOT_EXPR); \
                } \
            } \
            Y[(size_t)(b0 + 0) * y_stride + r + 0] = _mm512_reduce_add_ps(a00); \
            Y[(size_t)(b0 + 1) * y_stride + r + 0] = _mm512_reduce_add_ps(a01); \
            Y[(size_t)(b0 + 2) * y_stride + r + 0] = _mm512_reduce_add_ps(a02); \
            Y[(size_t)(b0 + 3) * y_stride + r + 0] = _mm512_reduce_add_ps(a03); \
            Y[(size_t)(b0 + 0) * y_stride + r + 1] = _mm512_reduce_add_ps(a10); \
            Y[(size_t)(b0 + 1) * y_stride + r + 1] = _mm512_reduce_add_ps(a11); \
            Y[(size_t)(b0 + 2) * y_stride + r + 1] = _mm512_reduce_add_ps(a12); \
            Y[(size_t)(b0 + 3) * y_stride + r + 1] = _mm512_reduce_add_ps(a13); \
        } \
        for (; r < r1; ++r) { \
            for (int t = 0; t < 4; ++t) { \
                matvec_q6_K_##SUFFIX(W, xb[t], Y + (size_t)(b0 + t) * y_stride, k, r, r + 1); \
            } \
        } \
    } \
    for (; b0 < B; ++b0) { \
        matvec_q6_K_##SUFFIX(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1); \
    } \
}

DEFINE_MATVEC_Q6K_512(avx512_vnni, q6k_block_avx512_vnni, _mm512_setzero_si512(), G4_DOT512_VNNI)
DEFINE_MATVEC_Q6K_512(avx512_bw,   q6k_block_avx512_bw,   _mm512_set1_epi16(1),   G4_DOT512_BW)

/* =========================================================================
 * AVX-512 Q4_0 & High-Speed 4-Row 512-Bit Q8_0 (VNNI + F/BW)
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
            const __m256 d = _mm256_set1_ps(f16_to_f32_512(wr[i].d) * f16_to_f32_512(x[i].d));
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
            const __m256 d = _mm256_set1_ps(f16_to_f32_512(wr[i].d) * f16_to_f32_512(x[i].d));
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

/* 4-row parallel 512-bit Q8_0 VNNI using exact unsigned-offset trick:
 *   dot(w, x) = dpbusd(-128 * bsum(x), w ^ 0x80, x)
 * Processes 2 Q8_0 blocks (64 bytes) per ZMM step with 1-block tail.
 * Note: PLE Q8_0 weights (~44 MB) stay temporal in L3 V-Cache (no NTA). */
static void matvec_q8_0_avx512_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m512i c128     = _mm512_set1_epi8((char)0x80);
    const __m512i zero     = _mm512_setzero_si512();
    const __m256i c128_256 = _mm256_set1_epi8((char)0x80);
    const __m256i zero_256 = _mm256_setzero_si256();

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q8_0* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q8_0* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q8_0* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q8_0* w3 = rows + (size_t)(r + 3) * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const float xd0 = f16_to_f32_512(x[i + 0].d);
            const float xd1 = f16_to_f32_512(x[i + 1].d);
            const __m512i xv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)x[i + 0].qs)),
                _mm256_loadu_si256((const __m256i*)x[i + 1].qs), 1);
            const __m512i neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, c128, xv));

            #define G4_Q80_2B_VNNI(wptr, acc) do { \
                const __m512 d512 = _mm512_insertf32x8( \
                    _mm512_castps256_ps512(_mm256_set1_ps(f16_to_f32_512((wptr)[i + 0].d) * xd0)), \
                    _mm256_set1_ps(f16_to_f32_512((wptr)[i + 1].d) * xd1), 1); \
                const __m512i wv = _mm512_xor_si512(_mm512_inserti64x4( \
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(wptr)[i + 0].qs)), \
                    _mm256_loadu_si256((const __m256i*)(wptr)[i + 1].qs), 1), c128); \
                const __m512i dot = _mm512_dpbusd_epi32(neg_bias, wv, xv); \
                (acc) = _mm512_fmadd_ps(d512, _mm512_cvtepi32_ps(dot), (acc)); \
            } while (0)

            G4_Q80_2B_VNNI(w0, a0);
            G4_Q80_2B_VNNI(w1, a1);
            G4_Q80_2B_VNNI(w2, a2);
            G4_Q80_2B_VNNI(w3, a3);
            #undef G4_Q80_2B_VNNI
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        if (i < nb) {
            const float xd0 = f16_to_f32_512(x[i].d);
            const __m256i xv = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i neg_bias = _mm256_sub_epi32(zero_256, _mm256_dpbusd_epi32(zero_256, c128_256, xv));
            #define G4_Q80_1B_VNNI(wptr, s) do { \
                const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(wptr)[i].qs), c128_256); \
                const __m256i dot = _mm256_dpbusd_epi32(neg_bias, wv, xv); \
                __m256 fv = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32_512((wptr)[i].d) * xd0), _mm256_cvtepi32_ps(dot)); \
                (s) += hsum128_ps_512(_mm_add_ps(_mm256_castps256_ps128(fv), _mm256_extractf128_ps(fv, 1))); \
            } while (0)
            G4_Q80_1B_VNNI(w0, s0); G4_Q80_1B_VNNI(w1, s1); G4_Q80_1B_VNNI(w2, s2); G4_Q80_1B_VNNI(w3, s3);
            #undef G4_Q80_1B_VNNI
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const g4_block_q8_0* w0 = rows + (size_t)r * nb;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const float xd0 = f16_to_f32_512(x[i + 0].d);
            const float xd1 = f16_to_f32_512(x[i + 1].d);
            const __m512i xv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)x[i + 0].qs)),
                _mm256_loadu_si256((const __m256i*)x[i + 1].qs), 1);
            const __m512i neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, c128, xv));
            const __m512 d512 = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(f16_to_f32_512(w0[i + 0].d) * xd0)),
                _mm256_set1_ps(f16_to_f32_512(w0[i + 1].d) * xd1), 1);
            const __m512i wv = _mm512_xor_si512(_mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)w0[i + 0].qs)),
                _mm256_loadu_si256((const __m256i*)w0[i + 1].qs), 1), c128);
            a0 = _mm512_fmadd_ps(d512, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(neg_bias, wv, xv)), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        if (i < nb) {
            const float xd0 = f16_to_f32_512(x[i].d);
            const __m256i xv = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i neg_bias = _mm256_sub_epi32(zero_256, _mm256_dpbusd_epi32(zero_256, c128_256, xv));
            const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)w0[i].qs), c128_256);
            __m256 fv = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32_512(w0[i].d) * xd0), _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(neg_bias, wv, xv)));
            s0 += hsum128_ps_512(_mm_add_ps(_mm256_castps256_ps128(fv), _mm256_extractf128_ps(fv, 1)));
        }
        y[r] = s0;
    }
}

static void matvec_q8_0_avx512_bw(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m512i ones16     = _mm512_set1_epi16(1);
    const __m256i ones16_256 = _mm256_set1_epi16(1);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q8_0* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q8_0* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q8_0* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q8_0* w3 = rows + (size_t)(r + 3) * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const float xd0 = f16_to_f32_512(x[i + 0].d);
            const float xd1 = f16_to_f32_512(x[i + 1].d);
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*)x[i + 0].qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i*)x[i + 1].qs);

            #define G4_Q80_2B_BW(wptr, acc) do { \
                const __m512 d512 = _mm512_insertf32x8( \
                    _mm512_castps256_ps512(_mm256_set1_ps(f16_to_f32_512((wptr)[i + 0].d) * xd0)), \
                    _mm256_set1_ps(f16_to_f32_512((wptr)[i + 1].d) * xd1), 1); \
                const __m256i qx0 = _mm256_loadu_si256((const __m256i*)(wptr)[i + 0].qs); \
                const __m256i qx1 = _mm256_loadu_si256((const __m256i*)(wptr)[i + 1].qs); \
                const __m512i ax = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_sign_epi8(qx0, qx0)), _mm256_sign_epi8(qx1, qx1), 1); \
                const __m512i sy = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_sign_epi8(qy0, qx0)), _mm256_sign_epi8(qy1, qx1), 1); \
                const __m512i dot = _mm512_madd_epi16(_mm512_maddubs_epi16(ax, sy), ones16); \
                (acc) = _mm512_fmadd_ps(d512, _mm512_cvtepi32_ps(dot), (acc)); \
            } while (0)

            G4_Q80_2B_BW(w0, a0);
            G4_Q80_2B_BW(w1, a1);
            G4_Q80_2B_BW(w2, a2);
            G4_Q80_2B_BW(w3, a3);
            #undef G4_Q80_2B_BW
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        if (i < nb) {
            const float xd0 = f16_to_f32_512(x[i].d);
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*)x[i].qs);
            #define G4_Q80_1B_BW(wptr, s) do { \
                const __m256i qx0 = _mm256_loadu_si256((const __m256i*)(wptr)[i].qs); \
                const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qx0, qx0), _mm256_sign_epi8(qy0, qx0)), ones16_256); \
                __m256 fv = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32_512((wptr)[i].d) * xd0), _mm256_cvtepi32_ps(dot)); \
                (s) += hsum128_ps_512(_mm_add_ps(_mm256_castps256_ps128(fv), _mm256_extractf128_ps(fv, 1))); \
            } while (0)
            G4_Q80_1B_BW(w0, s0); G4_Q80_1B_BW(w1, s1); G4_Q80_1B_BW(w2, s2); G4_Q80_1B_BW(w3, s3);
            #undef G4_Q80_1B_BW
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const g4_block_q8_0* w0 = rows + (size_t)r * nb;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const float xd0 = f16_to_f32_512(x[i + 0].d);
            const float xd1 = f16_to_f32_512(x[i + 1].d);
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*)x[i + 0].qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i*)x[i + 1].qs);
            const __m512 d512 = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(f16_to_f32_512(w0[i + 0].d) * xd0)),
                _mm256_set1_ps(f16_to_f32_512(w0[i + 1].d) * xd1), 1);
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*)w0[i + 0].qs);
            const __m256i qx1 = _mm256_loadu_si256((const __m256i*)w0[i + 1].qs);
            const __m512i ax = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_sign_epi8(qx0, qx0)), _mm256_sign_epi8(qx1, qx1), 1);
            const __m512i sy = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_sign_epi8(qy0, qx0)), _mm256_sign_epi8(qy1, qx1), 1);
            a0 = _mm512_fmadd_ps(d512, _mm512_cvtepi32_ps(_mm512_madd_epi16(_mm512_maddubs_epi16(ax, sy), ones16)), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        if (i < nb) {
            const __m256i qx0 = _mm256_loadu_si256((const __m256i*)w0[i].qs);
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qx0, qx0), _mm256_sign_epi8(qy0, qx0)), ones16_256);
            __m256 fv = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32_512(w0[i].d) * f16_to_f32_512(x[i].d)), _mm256_cvtepi32_ps(dot));
            s0 += hsum128_ps_512(_mm_add_ps(_mm256_castps256_ps128(fv), _mm256_extractf128_ps(fv, 1)));
        }
        y[r] = s0;
    }
}

/* 2-row x 4-token tiled 512-bit Q8_0 matmat for fast PLE prefill */
static void matmat_q8_0_avx512_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    const __m512i zero = _mm512_setzero_si512();

    if ((nb & 1) != 0) {
        for (int b = 0; b < B; ++b) {
            matvec_q8_0_avx512_vnni(W, X + (size_t)b * x_blk_stride, Y + (size_t)b * y_stride, k, r0, r1);
        }
        return;
    }

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_0* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const g4_block_q8_0* w0 = rows + (size_t)(r + 0) * nb;
            const g4_block_q8_0* w1 = rows + (size_t)(r + 1) * nb;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            for (int i = 0; i < nb; i += 2) {
                const float wd00 = f16_to_f32_512(w0[i + 0].d), wd01 = f16_to_f32_512(w0[i + 1].d);
                const float wd10 = f16_to_f32_512(w1[i + 0].d), wd11 = f16_to_f32_512(w1[i + 1].d);
                const __m512i wv0 = _mm512_xor_si512(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)w0[i + 0].qs)),
                    _mm256_loadu_si256((const __m256i*)w0[i + 1].qs), 1), c128);
                const __m512i wv1 = _mm512_xor_si512(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)w1[i + 0].qs)),
                    _mm256_loadu_si256((const __m256i*)w1[i + 1].qs), 1), c128);

                #define G4_Q80_MM_STEP(t, acc0, acc1) do { \
                    const float xd0 = f16_to_f32_512(xb[t][i + 0].d); \
                    const float xd1 = f16_to_f32_512(xb[t][i + 1].d); \
                    const __m512i xv = _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)xb[t][i + 0].qs)), \
                        _mm256_loadu_si256((const __m256i*)xb[t][i + 1].qs), 1); \
                    const __m512i nb_ = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, c128, xv)); \
                    const __m512 s0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(wd00 * xd0)), _mm256_set1_ps(wd01 * xd1), 1); \
                    const __m512 s1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(wd10 * xd0)), _mm256_set1_ps(wd11 * xd1), 1); \
                    acc0 = _mm512_fmadd_ps(s0, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb_, wv0, xv)), acc0); \
                    acc1 = _mm512_fmadd_ps(s1, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb_, wv1, xv)), acc1); \
                } while (0)

                G4_Q80_MM_STEP(0, a00, a10);
                G4_Q80_MM_STEP(1, a01, a11);
                G4_Q80_MM_STEP(2, a02, a12);
                G4_Q80_MM_STEP(3, a03, a13);
                #undef G4_Q80_MM_STEP
            }
            Y[(size_t)(b0 + 0) * y_stride + r + 0] = _mm512_reduce_add_ps(a00);
            Y[(size_t)(b0 + 1) * y_stride + r + 0] = _mm512_reduce_add_ps(a01);
            Y[(size_t)(b0 + 2) * y_stride + r + 0] = _mm512_reduce_add_ps(a02);
            Y[(size_t)(b0 + 3) * y_stride + r + 0] = _mm512_reduce_add_ps(a03);
            Y[(size_t)(b0 + 0) * y_stride + r + 1] = _mm512_reduce_add_ps(a10);
            Y[(size_t)(b0 + 1) * y_stride + r + 1] = _mm512_reduce_add_ps(a11);
            Y[(size_t)(b0 + 2) * y_stride + r + 1] = _mm512_reduce_add_ps(a12);
            Y[(size_t)(b0 + 3) * y_stride + r + 1] = _mm512_reduce_add_ps(a13);
        }
        for (; r < r1; ++r) {
            for (int t = 0; t < 4; ++t) {
                matvec_q8_0_avx512_vnni(W, xb[t], Y + (size_t)(b0 + t) * y_stride, k, r, r + 1);
            }
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q8_0_avx512_vnni(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

static void matmat_q8_0_avx512_bw(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    for (int b = 0; b < B; ++b) {
        matvec_q8_0_avx512_bw(W, X + (size_t)b * x_blk_stride, Y + (size_t)b * y_stride, k, r0, r1);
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
            s0 += f16_to_f32_512(w0[i]) * xv; s1 += f16_to_f32_512(w1[i]) * xv;
            s2 += f16_to_f32_512(w2[i]) * xv; s3 += f16_to_f32_512(w3[i]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = rows + (size_t)r * k;
        __m512 a0 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < k; i += 16) a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + i))), _mm512_loadu_ps(x + i), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; i < k; ++i) s0 += f16_to_f32_512(w0[i]) * x[i];
        y[r] = s0;
    }
}

/* =========================================================================
 * AVX-512 Vector Ops (incl. Fast Vectorized GeGLU & Softcap Tanh)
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

/* Vectorized GeGLU: dst_gate[i] = gelu_tanh(dst_gate[i]) * up[i]
 * Uses exact identity 0.5 * (1 + tanh(z)) = sigmoid(2z):
 *   e = exp(-2 * min(|z|, 20))
 *   sig = (z >= 0) ? 1/(1+e) : e/(1+e)
 */
static void geglu_mul_avx512(float* G4_RESTRICT dst_gate, const float* G4_RESTRICT up, int n) {
    const __m512 vc       = _mm512_set1_ps(0.7978845608028654f);
    const __m512 v044715  = _mm512_set1_ps(0.044715f);
    const __m512 one      = _mm512_set1_ps(1.0f);
    const __m512 zero     = _mm512_setzero_ps();
    const __m512 neg_two  = _mm512_set1_ps(-2.0f);
    const __m512 clamp_hi = _mm512_set1_ps(20.0f);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);

    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 x = _mm512_loadu_ps(dst_gate + i);
        __m512 u = _mm512_loadu_ps(up + i);
        __m512 x2 = _mm512_mul_ps(x, x);
        __m512 z = _mm512_mul_ps(_mm512_mul_ps(vc, x), _mm512_fmadd_ps(v044715, x2, one));
        __m512 az = _mm512_min_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(z), absmask)), clamp_hi);
        __m512 e = fast_exp_neg_avx512(_mm512_mul_ps(neg_two, az));
        __mmask16 is_neg = _mm512_cmp_ps_mask(z, zero, _CMP_LT_OQ);
        __m512 num = _mm512_mask_blend_ps(is_neg, one, e);
        __m512 sig = _mm512_div_ps(num, _mm512_add_ps(one, e));
        _mm512_storeu_ps(dst_gate + i, _mm512_mul_ps(_mm512_mul_ps(x, sig), u));
    }
    for (; i < n; ++i) {
        dst_gate[i] = g4_gelu_tanh_scalar(dst_gate[i]) * up[i];
    }
}

/* Vectorized softcap: x[i] = cap * tanh(x[i] / cap) */
static void softcap_tanh_avx512(float* G4_RESTRICT x, int n, float cap) {
    const __m512 vcap     = _mm512_set1_ps(cap);
    const __m512 vinv_cap = _mm512_set1_ps(1.0f / cap);
    const __m512 one      = _mm512_set1_ps(1.0f);
    const __m512 neg_two  = _mm512_set1_ps(-2.0f);
    const __m512 clamp_hi = _mm512_set1_ps(10.0f);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i sgnmask = _mm512_set1_epi32((int)0x80000000u);

    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 z   = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv_cap);
        __m512i zi = _mm512_castps_si512(z);
        __m512 az  = _mm512_min_ps(_mm512_castsi512_ps(_mm512_and_si512(zi, absmask)), clamp_hi);
        __m512 e   = fast_exp_neg_avx512(_mm512_mul_ps(neg_two, az));
        __m512 ta  = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
        __m512 t   = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(ta), _mm512_and_si512(zi, sgnmask)));
        _mm512_storeu_ps(x + i, _mm512_mul_ps(vcap, t));
    }
    const float inv_cap = 1.0f / cap;
    for (; i < n; ++i) {
        x[i] = cap * tanhf(x[i] * inv_cap);
    }
}

/* =========================================================================
 * AVX-512 Zero-Spill Pre-Packed 1x8 VNNI/BW Prefill GEMM (Q4_K & Q6_K)
 * ========================================================================= */

static void pack_q8k_tile8_avx512(
    const g4_block_q8_K* G4_RESTRICT X,
    g4_q8k_tile8* G4_RESTRICT tiles,
    int nb,
    int B,
    int for_q4k
) {
    const int n_tiles = B / 8;
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int b0 = ti * 8;
        g4_q8k_tile8* dst_base = tiles + (size_t)ti * nb;
        for (int i = 0; i < nb; ++i) {
            g4_q8k_tile8* p = &dst_base[i];
            for (int t = 0; t < 8; ++t) {
                const g4_block_q8_K* xb = X + (size_t)(b0 + t) * nb + i;
                p->d[t] = xb->d;
                if (for_q4k) {
                    __m512i lo0, hi0, lo1, hi1;
                    __m128i q8s;
                    load_q8k_for_q4k_512(xb, &lo0, &hi0, &lo1, &hi1, &q8s);
                    _mm512_store_si512((__m512i*)p->q0[t], lo0);
                    _mm512_store_si512((__m512i*)p->q1[t], hi0);
                    _mm512_store_si512((__m512i*)p->q2[t], lo1);
                    _mm512_store_si512((__m512i*)p->q3[t], hi1);
                    _mm_storeu_si128((__m128i*)(p->q8s + t * 8), q8s);
                    p->yd4[t * 4 + 0] = xb->d;
                    p->yd4[t * 4 + 1] = xb->d;
                    p->yd4[t * 4 + 2] = xb->d;
                    p->yd4[t * 4 + 3] = xb->d;
                } else {
                    _mm512_store_si512((__m512i*)p->q0[t], _mm512_loadu_si512((const __m512i*)(xb->qs +   0)));
                    _mm512_store_si512((__m512i*)p->q1[t], _mm512_loadu_si512((const __m512i*)(xb->qs +  64)));
                    _mm512_store_si512((__m512i*)p->q2[t], _mm512_loadu_si512((const __m512i*)(xb->qs + 128)));
                    _mm512_store_si512((__m512i*)p->q3[t], _mm512_loadu_si512((const __m512i*)(xb->qs + 192)));
                    _mm256_storeu_si256((__m256i*)p->bsums[t], _mm256_loadu_si256((const __m256i*)xb->bsums));
                }
            }
        }
    }
}

#define DEFINE_MATMAT_Q4K_T8_512(SUFFIX, AUX_INIT, DOT_EXPR) \
static void matmat_q4_K_t8_##SUFFIX( \
    const void* G4_RESTRICT W, \
    const g4_q8k_tile8* G4_RESTRICT tiles, \
    float* G4_RESTRICT Y, \
    int k, int r0, int r1, int n_tiles, int y_stride \
) { \
    const int nb = k / QK_K; \
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W; \
    const __m512i m4  = _mm512_set1_epi8(0x0F); \
    const __m512i aux = AUX_INIT; \
    const __m512i idx16_0123 = _mm512_setr_epi16(0,0,0,0,1,1,1,1, 0,0,0,0,1,1,1,1, 2,2,2,2,3,3,3,3, 2,2,2,2,3,3,3,3); \
    const __m512i idx16_4567 = _mm512_setr_epi16(4,4,4,4,5,5,5,5, 4,4,4,4,5,5,5,5, 6,6,6,6,7,7,7,7, 6,6,6,6,7,7,7,7); \
    for (int ti = 0; ti < n_tiles; ++ti) { \
        const g4_q8k_tile8* tile = tiles + (size_t)ti * nb; \
        const int b0 = ti * 8; \
        for (int r = r0; r < r1; ++r) { \
            const g4_block_q4_K* wr = rows + (size_t)r * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps(); \
            __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                const g4_q8k_tile8* p = &tile[i]; \
                float wd, wdmin; \
                f16_pair_to_f32_512(&wr[i].d, &wd, &wdmin); \
                uint32_t utmp[4]; \
                memcpy(utmp, wr[i].scales, 12); \
                utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4); \
                { uint32_t uaux_ = utmp[1] & 0x3f3f3f3fu; \
                  utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4); \
                  utmp[2] = uaux_; \
                  utmp[0] &= 0x3f3f3f3fu; } \
                const __m128i mins16  = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2])); \
                const __m512i sc16_z  = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[1], utmp[0]))); \
                const __m512i mins512 = _mm512_broadcast_i32x4(mins16); \
                const __m512  vndmin  = _mm512_set1_ps(-wdmin); \
                m0 = _mm512_fmadd_ps(_mm512_mul_ps(vndmin, _mm512_load_ps(p->yd4 +  0)), \
                                     _mm512_cvtepi32_ps(_mm512_madd_epi16(mins512, _mm512_load_si512((const __m512i*)(p->q8s +  0)))), m0); \
                m1 = _mm512_fmadd_ps(_mm512_mul_ps(vndmin, _mm512_load_ps(p->yd4 + 16)), \
                                     _mm512_cvtepi32_ps(_mm512_madd_epi16(mins512, _mm512_load_si512((const __m512i*)(p->q8s + 32)))), m1); \
                __m512i s0, s1, s2, s3, s4, s5, s6, s7; \
                { \
                    const __m512i q4b = _mm512_loadu_si512((const __m512i*)(wr[i].qs + 0)); \
                    const __m512i ql  = _mm512_and_si512(q4b, m4); \
                    const __m512i qh  = _mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4); \
                    const __m512i sc  = _mm512_permutexvar_epi16(idx16_0123, sc16_z); \
                    s0 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[0])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[0]))), sc); \
                    s1 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[1])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[1]))), sc); \
                    s2 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[2])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[2]))), sc); \
                    s3 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[3])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[3]))), sc); \
                    s4 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[4])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[4]))), sc); \
                    s5 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[5])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[5]))), sc); \
                    s6 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[6])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[6]))), sc); \
                    s7 = _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q0[7])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q1[7]))), sc); \
                } \
                { \
                    const __m512i q4b = _mm512_loadu_si512((const __m512i*)(wr[i].qs + 64)); \
                    const __m512i ql  = _mm512_and_si512(q4b, m4); \
                    const __m512i qh  = _mm512_and_si512(_mm512_srli_epi16(q4b, 4), m4); \
                    const __m512i sc  = _mm512_permutexvar_epi16(idx16_4567, sc16_z); \
                    s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[0])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[0]))), sc)); \
                    s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[1])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[1]))), sc)); \
                    s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[2])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[2]))), sc)); \
                    s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[3])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[3]))), sc)); \
                    s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[4])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[4]))), sc)); \
                    s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[5])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[5]))), sc)); \
                    s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[6])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[6]))), sc)); \
                    s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(ql, _mm512_load_si512((const __m512i*)p->q2[7])), DOT_EXPR(qh, _mm512_load_si512((const __m512i*)p->q3[7]))), sc)); \
                } \
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[0]), _mm512_cvtepi32_ps(s0), a0); \
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[1]), _mm512_cvtepi32_ps(s1), a1); \
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[2]), _mm512_cvtepi32_ps(s2), a2); \
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[3]), _mm512_cvtepi32_ps(s3), a3); \
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[4]), _mm512_cvtepi32_ps(s4), a4); \
                a5 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[5]), _mm512_cvtepi32_ps(s5), a5); \
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[6]), _mm512_cvtepi32_ps(s6), a6); \
                a7 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[7]), _mm512_cvtepi32_ps(s7), a7); \
            } \
            Y[(size_t)(b0 + 0) * y_stride + r] = _mm512_reduce_add_ps(a0) + Q4K_REDUCE_M4_LANE(m0, 0); \
            Y[(size_t)(b0 + 1) * y_stride + r] = _mm512_reduce_add_ps(a1) + Q4K_REDUCE_M4_LANE(m0, 1); \
            Y[(size_t)(b0 + 2) * y_stride + r] = _mm512_reduce_add_ps(a2) + Q4K_REDUCE_M4_LANE(m0, 2); \
            Y[(size_t)(b0 + 3) * y_stride + r] = _mm512_reduce_add_ps(a3) + Q4K_REDUCE_M4_LANE(m0, 3); \
            Y[(size_t)(b0 + 4) * y_stride + r] = _mm512_reduce_add_ps(a4) + Q4K_REDUCE_M4_LANE(m1, 0); \
            Y[(size_t)(b0 + 5) * y_stride + r] = _mm512_reduce_add_ps(a5) + Q4K_REDUCE_M4_LANE(m1, 1); \
            Y[(size_t)(b0 + 6) * y_stride + r] = _mm512_reduce_add_ps(a6) + Q4K_REDUCE_M4_LANE(m1, 2); \
            Y[(size_t)(b0 + 7) * y_stride + r] = _mm512_reduce_add_ps(a7) + Q4K_REDUCE_M4_LANE(m1, 3); \
        } \
    } \
}

#define DEFINE_MATMAT_Q6K_T8_512(SUFFIX, AUX_INIT, DOT_EXPR) \
static void matmat_q6_K_t8_##SUFFIX( \
    const void* G4_RESTRICT W, \
    const g4_q8k_tile8* G4_RESTRICT tiles, \
    float* G4_RESTRICT Y, \
    int k, int r0, int r1, int n_tiles, int y_stride \
) { \
    const int nb = k / QK_K; \
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W; \
    const __m512i m15  = _mm512_set1_epi8(15); \
    const __m256i m3   = _mm256_set1_epi8(3); \
    const __m256i m12  = _mm256_set1_epi8(12); \
    const __m256i m48  = _mm256_set1_epi8(48); \
    const __m256i m192 = _mm256_set1_epi8((char)-64); \
    const __m512i aux  = AUX_INIT; \
    const __m512i idx16_01 = _mm512_setr_epi16(0,0,0,0,4,4,4,4, 1,1,1,1,5,5,5,5, 2,2,2,2,6,6,6,6, 3,3,3,3,7,7,7,7); \
    const __m512i idx16_23 = _mm512_setr_epi16(8,8,8,8,12,12,12,12, 9,9,9,9,13,13,13,13, 10,10,10,10,14,14,14,14, 11,11,11,11,15,15,15,15); \
    for (int ti = 0; ti < n_tiles; ++ti) { \
        const g4_q8k_tile8* tile = tiles + (size_t)ti * nb; \
        const int b0 = ti * 8; \
        for (int r = r0; r < r1; ++r) { \
            const g4_block_q6_K* wr = rows + (size_t)r * nb; \
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(); \
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps(); \
            for (int i = 0; i < nb; ++i) { \
                const g4_q8k_tile8* p = &tile[i]; \
                const float wd = f16_to_f32_512(wr[i].d); \
                const __m256i sc16_256 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)wr[i].scales)); \
                const __m512i sc16_z   = _mm512_castsi256_si512(sc16_256); \
                const __m512i z0 = _mm512_setzero_si512(); \
                __m512i s0 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[0])), 5))); \
                __m512i s1 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[1])), 5))); \
                __m512i s2 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[2])), 5))); \
                __m512i s3 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[3])), 5))); \
                __m512i s4 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[4])), 5))); \
                __m512i s5 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[5])), 5))); \
                __m512i s6 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[6])), 5))); \
                __m512i s7 = _mm512_sub_epi32(z0, _mm512_zextsi256_si512(_mm256_slli_epi32(_mm256_madd_epi16(sc16_256, _mm256_loadu_si256((const __m256i*)p->bsums[7])), 5))); \
                { \
                    const __m512i ql = _mm512_loadu_si512((const __m512i*)(wr[i].ql + 0)); \
                    const __m256i qh = _mm256_loadu_si256((const __m256i*)(wr[i].qh + 0)); \
                    const __m512i qa = _mm512_or_si512(_mm512_and_si512(ql, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh, m12), 2), 1)); \
                    const __m512i qb = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh, m192), 2), 1)); \
                    const __m512i sc = _mm512_permutexvar_epi16(idx16_01, sc16_z); \
                    s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[0])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[0]))), sc)); \
                    s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[1])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[1]))), sc)); \
                    s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[2])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[2]))), sc)); \
                    s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[3])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[3]))), sc)); \
                    s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[4])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[4]))), sc)); \
                    s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[5])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[5]))), sc)); \
                    s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[6])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[6]))), sc)); \
                    s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q0[7])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q1[7]))), sc)); \
                } \
                { \
                    const __m512i ql = _mm512_loadu_si512((const __m512i*)(wr[i].ql + 64)); \
                    const __m256i qh = _mm256_loadu_si256((const __m256i*)(wr[i].qh + 32)); \
                    const __m512i qa = _mm512_or_si512(_mm512_and_si512(ql, m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), \
                        _mm256_slli_epi16(_mm256_and_si256(qh, m12), 2), 1)); \
                    const __m512i qb = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), m15), _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(qh, m48)), \
                        _mm256_srli_epi16(_mm256_and_si256(qh, m192), 2), 1)); \
                    const __m512i sc = _mm512_permutexvar_epi16(idx16_23, sc16_z); \
                    s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[0])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[0]))), sc)); \
                    s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[1])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[1]))), sc)); \
                    s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[2])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[2]))), sc)); \
                    s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[3])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[3]))), sc)); \
                    s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[4])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[4]))), sc)); \
                    s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[5])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[5]))), sc)); \
                    s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[6])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[6]))), sc)); \
                    s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(_mm512_packs_epi32(DOT_EXPR(qa, _mm512_load_si512((const __m512i*)p->q2[7])), DOT_EXPR(qb, _mm512_load_si512((const __m512i*)p->q3[7]))), sc)); \
                } \
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[0]), _mm512_cvtepi32_ps(s0), a0); \
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[1]), _mm512_cvtepi32_ps(s1), a1); \
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[2]), _mm512_cvtepi32_ps(s2), a2); \
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[3]), _mm512_cvtepi32_ps(s3), a3); \
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[4]), _mm512_cvtepi32_ps(s4), a4); \
                a5 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[5]), _mm512_cvtepi32_ps(s5), a5); \
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[6]), _mm512_cvtepi32_ps(s6), a6); \
                a7 = _mm512_fmadd_ps(_mm512_set1_ps(wd * p->d[7]), _mm512_cvtepi32_ps(s7), a7); \
            } \
            Y[(size_t)(b0 + 0) * y_stride + r] = _mm512_reduce_add_ps(a0); \
            Y[(size_t)(b0 + 1) * y_stride + r] = _mm512_reduce_add_ps(a1); \
            Y[(size_t)(b0 + 2) * y_stride + r] = _mm512_reduce_add_ps(a2); \
            Y[(size_t)(b0 + 3) * y_stride + r] = _mm512_reduce_add_ps(a3); \
            Y[(size_t)(b0 + 4) * y_stride + r] = _mm512_reduce_add_ps(a4); \
            Y[(size_t)(b0 + 5) * y_stride + r] = _mm512_reduce_add_ps(a5); \
            Y[(size_t)(b0 + 6) * y_stride + r] = _mm512_reduce_add_ps(a6); \
            Y[(size_t)(b0 + 7) * y_stride + r] = _mm512_reduce_add_ps(a7); \
        } \
    } \
}

DEFINE_MATMAT_Q4K_T8_512(avx512_vnni, _mm512_setzero_si512(), G4_DOT512_VNNI)
DEFINE_MATMAT_Q4K_T8_512(avx512_bw,   _mm512_set1_epi16(1),   G4_DOT512_BW)
DEFINE_MATMAT_Q6K_T8_512(avx512_vnni, _mm512_setzero_si512(), G4_DOT512_VNNI)
DEFINE_MATMAT_Q6K_T8_512(avx512_bw,   _mm512_set1_epi16(1),   G4_DOT512_BW)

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
    k->matmat_q8_0   = has_vnni ? matmat_q8_0_avx512_vnni : matmat_q8_0_avx512_bw;
    k->pack_q8k_tile8 = pack_q8k_tile8_avx512;
    k->matmat_q4_K_t8 = has_vnni ? matmat_q4_K_t8_avx512_vnni : matmat_q4_K_t8_avx512_bw;
    k->matmat_q6_K_t8 = has_vnni ? matmat_q6_K_t8_avx512_vnni : matmat_q6_K_t8_avx512_bw;
    k->rmsnorm       = rmsnorm_avx512;
    k->rmsnorm_now   = rmsnorm_now_avx512;
    k->dot_f32       = dot_f32_avx512;
    k->axpy_f32      = axpy_f32_avx512;
    k->vec_add       = vec_add_avx512;
    k->vec_scale     = vec_scale_avx512;
    k->geglu_mul     = geglu_mul_avx512;
    k->softcap_tanh  = softcap_tanh_avx512;
}

#else
void g4_init_kernels_avx512(gemma4_kernels* k, int has_vnni) {
    (void)has_vnni;
    g4_init_kernels_avx2(k);
}
#endif
