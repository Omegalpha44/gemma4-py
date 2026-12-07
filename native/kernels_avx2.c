#include "gemma4_internal.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))

#ifndef G4_PF_STREAM_AVX2
#define G4_PF_STREAM_AVX2 _MM_HINT_NTA
#endif

#define G4_MM256_SET_M128I(hi, lo) _mm256_inserti128_si256(_mm256_castsi128_si256(lo), (hi), 1)

G4_INLINE float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

G4_INLINE float hsum128_ps(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Hardware F16C FP16 -> FP32 (eliminates 256 KB LUT L1 cache misses) */
G4_INLINE float f16_to_f32_avx2(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

G4_INLINE void f16_pair_to_f32_avx2(const void* p, float* d0, float* d1) {
    int bits;
    memcpy(&bits, p, 4);
    __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    *d0 = _mm_cvtss_f32(f);
    *d1 = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
}

/* Fast vectorized exp(t) for t in [-40, 0] (max relative error < 2e-7) */
G4_INLINE __m256 fast_exp_neg_avx2(__m256 t) {
    const __m256 log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 c6     = _mm256_set1_ps(1.38888889e-3f);
    const __m256 c5     = _mm256_set1_ps(8.33333333e-3f);
    const __m256 c4     = _mm256_set1_ps(4.16666667e-2f);
    const __m256 c3     = _mm256_set1_ps(1.66666667e-1f);
    const __m256 c2     = _mm256_set1_ps(5.00000000e-1f);
    const __m256 one    = _mm256_set1_ps(1.0f);

    __m256 kf = _mm256_round_ps(_mm256_mul_ps(t, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(kf, ln2_hi, t);
    r         = _mm256_fnmadd_ps(kf, ln2_lo, r);

    __m256 p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

G4_INLINE __m256i get_scale_shuffle_k4_avx2(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

G4_INLINE __m128i get_scale_shuffle_q6k_avx2(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

/* =========================================================================
 * AVX2 Activation Quantization (Q8_K & Q8_0)
 * ========================================================================= */

static void quantize_q8_K_avx2(const float* G4_RESTRICT x, g4_block_q8_K* G4_RESTRICT y, int k) {
    const int nb = k / QK_K;
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        __m256 vmax0 = _mm256_setzero_ps();
        __m256 vmax1 = _mm256_setzero_ps();
        __m256 vmin0 = _mm256_setzero_ps();
        __m256 vmin1 = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 16) {
            __m256 v0 = _mm256_loadu_ps(x + j);
            __m256 v1 = _mm256_loadu_ps(x + j + 8);
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
            vmin0 = _mm256_min_ps(vmin0, v0);
            vmin1 = _mm256_min_ps(vmin1, v1);
        }
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(vmax0, 1), _mm256_castps256_ps128(vmax0));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float max_pos = _mm_cvtss_f32(m4);

        vmin0 = _mm256_min_ps(vmin0, vmin1);
        __m128 n4 = _mm_min_ps(_mm256_extractf128_ps(vmin0, 1), _mm256_castps256_ps128(vmin0));
        n4 = _mm_min_ps(n4, _mm_movehl_ps(n4, n4));
        n4 = _mm_min_ss(n4, _mm_movehdup_ps(n4));
        const float min_neg = _mm_cvtss_f32(n4);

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
        const __m256 vis = _mm256_set1_ps(iscale);

        for (int j = 0; j < QK_K; j += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j +  0), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j +  8), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j + 16), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j + 24), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

            i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i0));
            i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i1));
            i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i2));
            i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i3));

            __m256i p0 = _mm256_packs_epi32(i0, i1);
            __m256i p1 = _mm256_packs_epi32(i2, i3);
            __m256i q8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p0, p1), perm);
            _mm256_storeu_si256((__m256i*)(y[i].qs + j), q8);

            __m256i s16 = _mm256_maddubs_epi16(ones8, q8);
            __m256i s32 = _mm256_madd_epi16(s16, ones16);
            __m128i lo  = _mm256_castsi256_si128(s32);
            __m128i hi  = _mm256_extracti128_si256(s32, 1);
            __m128i h1  = _mm_hadd_epi32(lo, hi);
            __m128i h2  = _mm_hadd_epi32(h1, h1);
            y[i].bsums[j / 16 + 0] = (int16_t)_mm_extract_epi32(h2, 0);
            y[i].bsums[j / 16 + 1] = (int16_t)_mm_extract_epi32(h2, 1);
        }
        x += QK_K;
    }
}

static void quantize_q8_0_avx2(const float* G4_RESTRICT x, g4_block_q8_0* G4_RESTRICT y, int k) {
    const int nb = k / QK8_0;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);

    for (int i = 0; i < nb; ++i) {
        __m256 v0 = _mm256_loadu_ps(x +  0);
        __m256 v1 = _mm256_loadu_ps(x +  8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 ma = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3))
        );
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(ma, 1), _mm256_castps256_ps128(ma));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);

        const float d = amax / 127.0f;
        y[i].d = (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0);
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);

        __m256i i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        __m256i i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        __m256i i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        __m256i i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), perm);
        _mm256_storeu_si256((__m256i*)y[i].qs, i0);
    }
}

/* =========================================================================
 * AVX2 Q4_K x Q8_K (4-row parallel + 4-token tiled matmat)
 * ========================================================================= */

G4_INLINE void q4k_block_avx2(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    const __m256i q8v[8],
    __m256i m4,
    __m256* acc,
    __m128* acc_m
) {
    const uint32_t kmask1 = 0x3f3f3f3fu;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t kmask3 = 0x03030303u;

    float bd, bdmin;
    f16_pair_to_f32_avx2(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), *acc_m);

    const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
    const __m256i scales = G4_MM256_SET_M128I(sc128, sc128);

    const uint8_t* q4 = b->qs;
    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
        const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 0));
        const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 1));
        const __m256i q4bits  = _mm256_loadu_si256((const __m256i*)(q4 + j * 32));
        const __m256i q4l = _mm256_and_si256(q4bits, m4);
        const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8v[2 * j + 0]));
        __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8v[2 * j + 1]));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

static void matvec_q4_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    int r = r0;

    for (; r + 3 < r1; r += 4) {
        const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q4_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q4_K* w3 = rows + (size_t)(r + 3) * nb;

        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM_AVX2);
            }
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));

            q4k_block_avx2(w0 + i, yd, q8s, q8v, m4, &a0, &m0);
            q4k_block_avx2(w1 + i, yd, q8s, q8v, m4, &a1, &m1);
            q4k_block_avx2(w2 + i, yd, q8s, q8v, m4, &a2, &m2);
            q4k_block_avx2(w3 + i, yd, q8s, q8v, m4, &a3, &m3);
        }
        y[r + 0] = hsum256_ps(a0) + hsum128_ps(m0);
        y[r + 1] = hsum256_ps(a1) + hsum128_ps(m1);
        y[r + 2] = hsum256_ps(a2) + hsum128_ps(m2);
        y[r + 3] = hsum256_ps(a3) + hsum128_ps(m3);
    }

    for (; r < r1; ++r) {
        const g4_block_q4_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q4k_block_avx2(w0 + i, yd, q8s, q8v, m4, &a0, &m0);
        }
        y[r] = hsum256_ps(a0) + hsum128_ps(m0);
    }
}

/* 1-row x 4-token tiled Q4_K matmat: unpacks each weight block ONCE for 4 tokens */
static void matmat_q4_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_K* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q4_K* w0 = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                float bd, bdmin;
                f16_pair_to_f32_avx2(&w0[i].d, &bd, &bdmin);

                uint32_t utmp[4];
                memcpy(utmp, w0[i].scales, 12);
                utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
                uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
                utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
                utmp[2] = uaux;
                utmp[0] &= 0x3f3f3f3fu;

                const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
                const __m128i mins16 = _mm256_extracti128_si256(mins_and_scales, 1);
                const __m128i sc128  = _mm256_castsi256_si128(mins_and_scales);
                const __m256i scales = G4_MM256_SET_M128I(sc128, sc128);

                #define G4_AVX2_MIN_STEP(t, acc_m) do { \
                    const __m256i qs_ = _mm256_loadu_si256((const __m256i*)xb[t][i].bsums); \
                    const __m128i q8s_ = _mm_hadd_epi16(_mm256_castsi256_si128(qs_), _mm256_extracti128_si256(qs_, 1)); \
                    (acc_m) = _mm_fmadd_ps(_mm_set1_ps(-bdmin * xb[t][i].d), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s_)), (acc_m)); \
                } while (0)
                G4_AVX2_MIN_STEP(0, m0); G4_AVX2_MIN_STEP(1, m1);
                G4_AVX2_MIN_STEP(2, m2); G4_AVX2_MIN_STEP(3, m3);
                #undef G4_AVX2_MIN_STEP

                __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
                const uint8_t* q4 = w0[i].qs;
                for (int j = 0; j < 4; ++j) {
                    const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 0));
                    const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 1));
                    const __m256i q4bits  = _mm256_loadu_si256((const __m256i*)(q4 + j * 32));
                    const __m256i q4l = _mm256_and_si256(q4bits, m4);
                    const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                    const int off_l = (2 * j + 0) * 32;
                    const int off_h = (2 * j + 1) * 32;
                    #define G4_AVX2_DOT_STEP(t, sumi) do { \
                        __m256i pl_ = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + off_l)))); \
                        __m256i ph_ = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + off_h)))); \
                        (sumi) = _mm256_add_epi32((sumi), _mm256_add_epi32(pl_, ph_)); \
                    } while (0)
                    G4_AVX2_DOT_STEP(0, s0); G4_AVX2_DOT_STEP(1, s1);
                    G4_AVX2_DOT_STEP(2, s2); G4_AVX2_DOT_STEP(3, s3);
                    #undef G4_AVX2_DOT_STEP
                }
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[0][i].d), _mm256_cvtepi32_ps(s0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[1][i].d), _mm256_cvtepi32_ps(s1), a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[2][i].d), _mm256_cvtepi32_ps(s2), a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[3][i].d), _mm256_cvtepi32_ps(s3), a3);
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0) + hsum128_ps(m0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1) + hsum128_ps(m1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2) + hsum128_ps(m2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3) + hsum128_ps(m3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q4_K_avx2(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

/* =========================================================================
 * AVX2 Q5_K x Q8_K
 * ========================================================================= */

G4_INLINE void q5k_block_avx2(
    const g4_block_q5_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    const __m256i q8v[8],
    __m256* acc,
    __m128* acc_m
) {
    static const uint32_t kmask1 = 0x3f3f3f3fu;
    static const uint32_t kmask2 = 0x0f0f0f0fu;
    static const uint32_t kmask3 = 0x03030303u;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i mone = _mm256_set1_epi8(1);

    float bd, bdmin;
    f16_pair_to_f32_avx2(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), *acc_m);

    const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
    const __m256i scales = G4_MM256_SET_M128I(sc128, sc128);
    const __m256i hbits = _mm256_loadu_si256((const __m256i*)b->qh);
    __m256i hmask = mone;

    const uint8_t* q5 = b->qs;
    __m256i sumi = _mm256_setzero_si256();
    int bit = 0;
    for (int j = 0; j < 4; ++j) {
        const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 0));
        const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4_avx2(2 * j + 1));
        const __m256i q5bits  = _mm256_loadu_si256((const __m256i*)(q5 + j * 32));

        const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
        const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
        const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
        hmask = _mm256_slli_epi16(hmask, 1);

        const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
        const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
        const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
        hmask = _mm256_slli_epi16(hmask, 1);

        __m256i p0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8v[2 * j + 0]));
        __m256i p1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8v[2 * j + 1]));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

static void matvec_q5_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q5_K* rows = (const g4_block_q5_K*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q5_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q5_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q5_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q5_K* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q5k_block_avx2(w0 + i, yd, q8s, q8v, &a0, &m0);
            q5k_block_avx2(w1 + i, yd, q8s, q8v, &a1, &m1);
            q5k_block_avx2(w2 + i, yd, q8s, q8v, &a2, &m2);
            q5k_block_avx2(w3 + i, yd, q8s, q8v, &a3, &m3);
        }
        y[r + 0] = hsum256_ps(a0) + hsum128_ps(m0);
        y[r + 1] = hsum256_ps(a1) + hsum128_ps(m1);
        y[r + 2] = hsum256_ps(a2) + hsum128_ps(m2);
        y[r + 3] = hsum256_ps(a3) + hsum128_ps(m3);
    }
    for (; r < r1; ++r) {
        const g4_block_q5_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q5k_block_avx2(w0 + i, yd, q8s, q8v, &a0, &m0);
        }
        y[r] = hsum256_ps(a0) + hsum128_ps(m0);
    }
}

static void matmat_q5_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    for (int b = 0; b < B; ++b) {
        matvec_q5_K_avx2(W, X + (size_t)b * x_blk_stride, Y + (size_t)b * y_stride, k, r0, r1);
    }
}

/* =========================================================================
 * AVX2 Q6_K x Q8_K (4-row parallel + 4-token tiled matmat)
 * ========================================================================= */

G4_INLINE void q6k_block_avx2(
    const g4_block_q6_K* G4_RESTRICT b,
    float yd,
    __m256i q8sums,
    const __m256i q8v[8],
    __m256* acc
) {
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i m12  = _mm256_set1_epi8(12);
    const __m256i m48  = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char)-64);
    const __m256i m15  = _mm256_set1_epi8(15);

    const float d = yd * f16_to_f32_avx2(b->d);
    const __m128i scales = _mm_loadu_si128((const __m128i*)b->scales);
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

    const uint8_t* q4 = b->ql;
    const uint8_t* qh = b->qh;
    __m256i sumi = _mm256_setzero_si256();
    int is = 0;

    for (int j = 0; j < 2; ++j) {
        const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)(q4 + 0));
        const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)(q4 + 32));
        q4 += 64;
        const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh);
        qh += 32;

        const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
        const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
        const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
        const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2);

        const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
        const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
        const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
        const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

        __m256i p0 = _mm256_maddubs_epi16(q4_0, q8v[4 * j + 0]);
        __m256i p1 = _mm256_maddubs_epi16(q4_1, q8v[4 * j + 1]);
        __m256i p2 = _mm256_maddubs_epi16(q4_2, q8v[4 * j + 2]);
        __m256i p3 = _mm256_maddubs_epi16(q4_3, q8v[4 * j + 3]);

        const __m128i s0 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 0));
        const __m128i s1 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 1));
        const __m128i s2 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 2));
        const __m128i s3 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 3));
        is += 4;

        p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s0), p0);
        p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s1), p1);
        p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s2), p2);
        p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s3), p3);

        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
    }
    sumi = _mm256_sub_epi32(sumi, q8sclsub);
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

static void matvec_q6_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    int r = r0;

    for (; r + 3 < r1; r += 4) {
        const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q6_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q6_K* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 128, G4_PF_STREAM_AVX2);
            }
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q6k_block_avx2(w0 + i, yd, q8sums, q8v, &a0);
            q6k_block_avx2(w1 + i, yd, q8sums, q8v, &a1);
            q6k_block_avx2(w2 + i, yd, q8sums, q8v, &a2);
            q6k_block_avx2(w3 + i, yd, q8sums, q8v, &a3);
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }

    for (; r < r1; ++r) {
        const g4_block_q6_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q6k_block_avx2(w0 + i, yd, q8sums, q8v, &a0);
        }
        y[r] = hsum256_ps(a0);
    }
}

/* 1-row x 4-token tiled Q6_K matmat: unpacks each weight block ONCE for 4 tokens */
static void matmat_q6_K_avx2(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i m12  = _mm256_set1_epi8(12);
    const __m256i m48  = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char)-64);
    const __m256i m15  = _mm256_set1_epi8(15);

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_K* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q6_K* w0 = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float wd = f16_to_f32_avx2(w0[i].d);
                const __m128i scales = _mm_loadu_si128((const __m128i*)w0[i].scales);
                const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);

                __m256i sum0 = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[0][i].bsums), scales_16), 5));
                __m256i sum1 = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[1][i].bsums), scales_16), 5));
                __m256i sum2 = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[2][i].bsums), scales_16), 5));
                __m256i sum3 = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[3][i].bsums), scales_16), 5));

                const uint8_t* q4 = w0[i].ql;
                const uint8_t* qh = w0[i].qh;
                int is = 0;
                for (int j = 0; j < 2; ++j) {
                    const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)(q4 + 0));
                    const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)(q4 + 32));
                    q4 += 64;
                    const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh);
                    qh += 32;

                    const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4));
                    const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2));
                    const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), _mm256_and_si256(q4bitsH, m48));
                    const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2));

                    const __m256i sc0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 0)));
                    const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 1)));
                    const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 2)));
                    const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k_avx2(is + 3)));
                    is += 4;
                    const int base = j * 128;

                    #define G4_Q6_AVX2_STEP(t, sm) do { \
                        __m256i p0_ = _mm256_madd_epi16(sc0, _mm256_maddubs_epi16(q4_0, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base +  0)))); \
                        __m256i p1_ = _mm256_madd_epi16(sc1, _mm256_maddubs_epi16(q4_1, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 32)))); \
                        __m256i p2_ = _mm256_madd_epi16(sc2, _mm256_maddubs_epi16(q4_2, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 64)))); \
                        __m256i p3_ = _mm256_madd_epi16(sc3, _mm256_maddubs_epi16(q4_3, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 96)))); \
                        (sm) = _mm256_add_epi32((sm), _mm256_add_epi32(_mm256_add_epi32(p0_, p1_), _mm256_add_epi32(p2_, p3_))); \
                    } while (0)
                    G4_Q6_AVX2_STEP(0, sum0); G4_Q6_AVX2_STEP(1, sum1);
                    G4_Q6_AVX2_STEP(2, sum2); G4_Q6_AVX2_STEP(3, sum3);
                    #undef G4_Q6_AVX2_STEP
                }
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[0][i].d), _mm256_cvtepi32_ps(sum0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[1][i].d), _mm256_cvtepi32_ps(sum1), a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[2][i].d), _mm256_cvtepi32_ps(sum2), a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[3][i].d), _mm256_cvtepi32_ps(sum3), a3);
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q6_K_avx2(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

/* =========================================================================
 * AVX2 Q4_0 & Fast 4-Row Q8_0
 * ========================================================================= */

static void matvec_q4_0_avx2(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK4_0;
    const g4_block_q4_0* rows = (const g4_block_q4_0*)W;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(f16_to_f32_avx2(wr[i].d) * f16_to_f32_avx2(x[i].d));
            const __m128i tmp = _mm_loadu_si128((const __m128i*)wr[i].qs);
            __m256i qx = _mm256_sub_epi8(_mm256_and_si256(G4_MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp), m4), off);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

static void matvec_q8_0_avx2(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q8_0* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q8_0* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q8_0* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q8_0* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16_to_f32_avx2(x[i].d);
            const __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            #define G4_Q80_AVX2_ROW(wptr, acc) do { \
                const __m256 d_ = _mm256_set1_ps(f16_to_f32_avx2((wptr)[i].d) * xd); \
                const __m256i qx_ = _mm256_loadu_si256((const __m256i*)(wptr)[i].qs); \
                const __m256i dot_ = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qx_, qx_), _mm256_sign_epi8(qy, qx_)), ones16); \
                (acc) = _mm256_fmadd_ps(d_, _mm256_cvtepi32_ps(dot_), (acc)); \
            } while (0)
            G4_Q80_AVX2_ROW(w0, a0);
            G4_Q80_AVX2_ROW(w1, a1);
            G4_Q80_AVX2_ROW(w2, a2);
            G4_Q80_AVX2_ROW(w3, a3);
            #undef G4_Q80_AVX2_ROW
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }
    for (; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(f16_to_f32_avx2(wr[i].d) * f16_to_f32_avx2(x[i].d));
            __m256i qx = _mm256_loadu_si256((const __m256i*)wr[i].qs);
            __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            __m256i ax = _mm256_sign_epi8(qx, qx);
            __m256i sy = _mm256_sign_epi8(qy, qx);
            __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

static void matmat_q8_0_avx2(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i ones16 = _mm256_set1_epi16(1);

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_0* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q8_0* wr = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float wd = f16_to_f32_avx2(wr[i].d);
                const __m256i qx = _mm256_loadu_si256((const __m256i*)wr[i].qs);
                const __m256i ax = _mm256_sign_epi8(qx, qx);
                #define G4_Q80_MM_AVX2(t, acc) do { \
                    const __m256i qy_ = _mm256_loadu_si256((const __m256i*)xb[t][i].qs); \
                    const __m256i dot_ = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy_, qx)), ones16); \
                    (acc) = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32_avx2(xb[t][i].d)), _mm256_cvtepi32_ps(dot_), (acc)); \
                } while (0)
                G4_Q80_MM_AVX2(0, a0); G4_Q80_MM_AVX2(1, a1);
                G4_Q80_MM_AVX2(2, a2); G4_Q80_MM_AVX2(3, a3);
                #undef G4_Q80_MM_AVX2
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q8_0_avx2(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

/* =========================================================================
 * AVX2 F32 / BF16 / F16 4-row parallel Matvec
 * ========================================================================= */

static void matvec_f32_avx2(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const float* rows = (const float*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const float* w0 = rows + (size_t)(r + 0) * k;
        const float* w1 = rows + (size_t)(r + 1) * k;
        const float* w2 = rows + (size_t)(r + 2) * k;
        const float* w3 = rows + (size_t)(r + 3) * k;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += w0[i] * xv; s1 += w1[i] * xv; s2 += w2[i] * xv; s3 += w3[i] * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const float* w0 = rows + (size_t)r * k;
        __m256 a0 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), _mm256_loadu_ps(x + i), a0);
        float s0 = hsum256_ps(a0);
        for (; i < k; ++i) s0 += w0[i] * x[i];
        y[r] = s0;
    }
}

static void matvec_bf16_avx2(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = rows + (size_t)(r + 0) * k;
        const uint16_t* w1 = rows + (size_t)(r + 1) * k;
        const uint16_t* w2 = rows + (size_t)(r + 2) * k;
        const uint16_t* w3 = rows + (size_t)(r + 3) * k;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w0 + i))), 16));
            __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w1 + i))), 16));
            __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w2 + i))), 16));
            __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w3 + i))), 16));
            a0 = _mm256_fmadd_ps(f0, xv, a0);
            a1 = _mm256_fmadd_ps(f1, xv, a1);
            a2 = _mm256_fmadd_ps(f2, xv, a2);
            a3 = _mm256_fmadd_ps(f3, xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += g4_bf16_to_fp32(w0[i]) * xv; s1 += g4_bf16_to_fp32(w1[i]) * xv;
            s2 += g4_bf16_to_fp32(w2[i]) * xv; s3 += g4_bf16_to_fp32(w3[i]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = rows + (size_t)r * k;
        __m256 a0 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w0 + i))), 16));
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        }
        float s0 = hsum256_ps(a0);
        for (; i < k; ++i) s0 += g4_bf16_to_fp32(w0[i]) * x[i];
        y[r] = s0;
    }
}

static void matvec_f16_avx2(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = rows + (size_t)(r + 0) * k;
        const uint16_t* w1 = rows + (size_t)(r + 1) * k;
        const uint16_t* w2 = rows + (size_t)(r + 2) * k;
        const uint16_t* w3 = rows + (size_t)(r + 3) * k;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w0 + i))), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w1 + i))), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w2 + i))), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w3 + i))), xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < k; ++i) {
            float xv = x[i];
            s0 += f16_to_f32_avx2(w0[i]) * xv; s1 += f16_to_f32_avx2(w1[i]) * xv;
            s2 += f16_to_f32_avx2(w2[i]) * xv; s3 += f16_to_f32_avx2(w3[i]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = rows + (size_t)r * k;
        __m256 a0 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < k; i += 8) a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w0 + i))), _mm256_loadu_ps(x + i), a0);
        float s0 = hsum256_ps(a0);
        for (; i < k; ++i) s0 += f16_to_f32_avx2(w0[i]) * x[i];
        y[r] = s0;
    }
}

/* =========================================================================
 * AVX2 Vector Ops (incl. Fast Vectorized GeGLU & Softcap Tanh)
 * ========================================================================= */

static void rmsnorm_avx2(float* G4_RESTRICT dst, const float* G4_RESTRICT src, const float* G4_RESTRICT w, int n, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 a = _mm256_loadu_ps(src + i);
        __m256 b = _mm256_loadu_ps(src + i + 8);
        s0 = _mm256_fmadd_ps(a, a, s0);
        s1 = _mm256_fmadd_ps(b, b, s1);
    }
    float ss = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), vinv), _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * inv * w[i];
}

static void rmsnorm_now_avx2(float* G4_RESTRICT dst, const float* G4_RESTRICT src, int n, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 a = _mm256_loadu_ps(src + i);
        __m256 b = _mm256_loadu_ps(src + i + 8);
        s0 = _mm256_fmadd_ps(a, a, s0);
        s1 = _mm256_fmadd_ps(b, b, s1);
    }
    float ss = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv));
    for (; i < n; ++i) dst[i] = src[i] * inv;
}

static float dot_f32_avx2(const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float sum = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void axpy_f32_avx2(float* G4_RESTRICT y, const float* G4_RESTRICT x, float a, int n) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

static void vec_add_avx2(float* G4_RESTRICT dst, const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

static void vec_scale_avx2(float* G4_RESTRICT dst, const float* G4_RESTRICT src, float s, int n) {
    __m256 vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vs));
    for (; i < n; ++i) dst[i] = src[i] * s;
}

static void geglu_mul_avx2(float* G4_RESTRICT dst_gate, const float* G4_RESTRICT up, int n) {
    const __m256 vc       = _mm256_set1_ps(0.7978845608028654f);
    const __m256 v044715  = _mm256_set1_ps(0.044715f);
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 zero     = _mm256_setzero_ps();
    const __m256 neg_two  = _mm256_set1_ps(-2.0f);
    const __m256 clamp_hi = _mm256_set1_ps(20.0f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);

    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 x  = _mm256_loadu_ps(dst_gate + i);
        __m256 u  = _mm256_loadu_ps(up + i);
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 z  = _mm256_mul_ps(_mm256_mul_ps(vc, x), _mm256_fmadd_ps(v044715, x2, one));
        __m256 az = _mm256_min_ps(_mm256_andnot_ps(signmask, z), clamp_hi);
        __m256 e  = fast_exp_neg_avx2(_mm256_mul_ps(neg_two, az));
        __m256 is_neg = _mm256_cmp_ps(z, zero, _CMP_LT_OQ);
        __m256 num = _mm256_blendv_ps(one, e, is_neg);
        __m256 sig = _mm256_div_ps(num, _mm256_add_ps(one, e));
        _mm256_storeu_ps(dst_gate + i, _mm256_mul_ps(_mm256_mul_ps(x, sig), u));
    }
    for (; i < n; ++i) {
        dst_gate[i] = g4_gelu_tanh_scalar(dst_gate[i]) * up[i];
    }
}

static void softcap_tanh_avx2(float* G4_RESTRICT x, int n, float cap) {
    const __m256 vcap     = _mm256_set1_ps(cap);
    const __m256 vinv_cap = _mm256_set1_ps(1.0f / cap);
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 neg_two  = _mm256_set1_ps(-2.0f);
    const __m256 clamp_hi = _mm256_set1_ps(10.0f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);

    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 z  = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv_cap);
        __m256 az = _mm256_min_ps(_mm256_andnot_ps(signmask, z), clamp_hi);
        __m256 e  = fast_exp_neg_avx2(_mm256_mul_ps(neg_two, az));
        __m256 ta = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        __m256 t  = _mm256_xor_ps(ta, _mm256_and_ps(z, signmask));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vcap, t));
    }
    const float inv_cap = 1.0f / cap;
    for (; i < n; ++i) {
        x[i] = cap * tanhf(x[i] * inv_cap);
    }
}

void g4_init_kernels_avx2(gemma4_kernels* k) {
    k->name           = "AVX2";
    k->quantize_q8_K  = quantize_q8_K_avx2;
    k->quantize_q8_0  = quantize_q8_0_avx2;
    k->matvec_q4_K    = matvec_q4_K_avx2;
    k->matvec_q5_K    = matvec_q5_K_avx2;
    k->matvec_q6_K    = matvec_q6_K_avx2;
    k->matvec_q4_0    = matvec_q4_0_avx2;
    k->matvec_q8_0    = matvec_q8_0_avx2;
    k->matvec_f32     = matvec_f32_avx2;
    k->matvec_bf16    = matvec_bf16_avx2;
    k->matvec_f16     = matvec_f16_avx2;
    k->matmat_q4_K    = matmat_q4_K_avx2;
    k->matmat_q5_K    = matmat_q5_K_avx2;
    k->matmat_q6_K    = matmat_q6_K_avx2;
    k->matmat_q8_0    = matmat_q8_0_avx2;
    k->pack_q8k_tile8 = NULL;
    k->matmat_q4_K_t8 = NULL;
    k->matmat_q6_K_t8 = NULL;
    k->rmsnorm       = rmsnorm_avx2;
    k->rmsnorm_now   = rmsnorm_now_avx2;
    k->dot_f32       = dot_f32_avx2;
    k->axpy_f32      = axpy_f32_avx2;
    k->vec_add       = vec_add_avx2;
    k->vec_scale     = vec_scale_avx2;
    k->geglu_mul     = geglu_mul_avx2;
    k->softcap_tanh  = softcap_tanh_avx2;
}

/* =========================================================================
 * AVX2 + AVX-VNNI (VEX 256-bit vpdpbusd ONLY — ZERO EVEX/AVX-512)
 * Targets Intel Core Ultra (Arrow Lake-U / Meteor Lake / Alder / Raptor)
 * and AMD Zen 5 when running in AVX2_VNNI mode.
 * ========================================================================= */

#if defined(_MSC_VER)
  #define G4_AVXVNNI_INLINE static __forceinline
  #define G4_AVXVNNI_FN     static
#elif defined(__GNUC__) || defined(__clang__)
  #define G4_AVXVNNI_INLINE __attribute__((target("avx2,fma,f16c,avxvnni"), always_inline)) static inline
  #define G4_AVXVNNI_FN     __attribute__((target("avx2,fma,f16c,avxvnni"))) static
#else
  #define G4_AVXVNNI_INLINE static inline
  #define G4_AVXVNNI_FN     static
#endif

G4_AVXVNNI_INLINE void q4k_block_avx2_vnni(
    const g4_block_q4_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    const __m256i q8v[8],
    __m256i m4,
    __m256i zero,
    __m256* acc,
    __m128* acc_m
) {
    float bd, bdmin;
    f16_pair_to_f32_avx2(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
    utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3fu;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    uint8_t sc[8];
    memcpy(sc, utmp, 8);

    const uint8_t* q4 = b->qs;
    __m256 bsum = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
        const __m256i q4bits = _mm256_loadu_si256((const __m256i*)(q4 + j * 32));
        const __m256i q4l = _mm256_and_si256(q4bits, m4);
        const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        const __m256i dl = _mm256_dpbusd_avx_epi32(zero, q4l, q8v[2 * j + 0]);
        const __m256i dh = _mm256_dpbusd_avx_epi32(zero, q4h, q8v[2 * j + 1]);
        const __m256 fl = _mm256_mul_ps(_mm256_set1_ps(d * (float)sc[2 * j + 0]), _mm256_cvtepi32_ps(dl));
        bsum = _mm256_add_ps(bsum, _mm256_fmadd_ps(_mm256_set1_ps(d * (float)sc[2 * j + 1]), _mm256_cvtepi32_ps(dh), fl));
    }
    *acc = _mm256_add_ps(*acc, bsum);
}

G4_AVXVNNI_FN void matvec_q4_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    int r = r0;

    for (; r + 3 < r1; r += 4) {
        const g4_block_q4_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q4_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q4_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q4_K* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM_AVX2);
            }
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q4k_block_avx2_vnni(w0 + i, yd, q8s, q8v, m4, zero, &a0, &m0);
            q4k_block_avx2_vnni(w1 + i, yd, q8s, q8v, m4, zero, &a1, &m1);
            q4k_block_avx2_vnni(w2 + i, yd, q8s, q8v, m4, zero, &a2, &m2);
            q4k_block_avx2_vnni(w3 + i, yd, q8s, q8v, m4, zero, &a3, &m3);
        }
        y[r + 0] = hsum256_ps(a0) + hsum128_ps(m0);
        y[r + 1] = hsum256_ps(a1) + hsum128_ps(m1);
        y[r + 2] = hsum256_ps(a2) + hsum128_ps(m2);
        y[r + 3] = hsum256_ps(a3) + hsum128_ps(m3);
    }
    for (; r < r1; ++r) {
        const g4_block_q4_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q4k_block_avx2_vnni(w0 + i, yd, q8s, q8v, m4, zero, &a0, &m0);
        }
        y[r] = hsum256_ps(a0) + hsum128_ps(m0);
    }
}

G4_AVXVNNI_FN void matmat_q4_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_K* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q4_K* w0 = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                float bd, bdmin;
                f16_pair_to_f32_avx2(&w0[i].d, &bd, &bdmin);

                uint32_t utmp[4];
                memcpy(utmp, w0[i].scales, 12);
                utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
                uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
                utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
                utmp[2] = uaux;
                utmp[0] &= 0x3f3f3f3fu;

                const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
                uint8_t sc[8];
                memcpy(sc, utmp, 8);

                #define G4_VNNI2_MIN(t, acc_m) do { \
                    const __m256i qs_ = _mm256_loadu_si256((const __m256i*)xb[t][i].bsums); \
                    const __m128i q8s_ = _mm_hadd_epi16(_mm256_castsi256_si128(qs_), _mm256_extracti128_si256(qs_, 1)); \
                    (acc_m) = _mm_fmadd_ps(_mm_set1_ps(-bdmin * xb[t][i].d), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s_)), (acc_m)); \
                } while (0)
                G4_VNNI2_MIN(0, m0); G4_VNNI2_MIN(1, m1); G4_VNNI2_MIN(2, m2); G4_VNNI2_MIN(3, m3);
                #undef G4_VNNI2_MIN

                __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
                const uint8_t* q4 = w0[i].qs;
                for (int j = 0; j < 4; ++j) {
                    const __m256i q4bits = _mm256_loadu_si256((const __m256i*)(q4 + j * 32));
                    const __m256i q4l = _mm256_and_si256(q4bits, m4);
                    const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                    const __m256i scl = _mm256_set1_epi32((int)sc[2 * j + 0]);
                    const __m256i sch = _mm256_set1_epi32((int)sc[2 * j + 1]);
                    const int off_l = (2 * j + 0) * 32;
                    const int off_h = (2 * j + 1) * 32;
                    #define G4_VNNI2_Q4_STEP(t, sm) do { \
                        __m256i dl_ = _mm256_dpbusd_avx_epi32(zero, q4l, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + off_l))); \
                        __m256i dh_ = _mm256_dpbusd_avx_epi32(zero, q4h, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + off_h))); \
                        (sm) = _mm256_add_epi32((sm), _mm256_add_epi32(_mm256_mullo_epi32(dl_, scl), _mm256_mullo_epi32(dh_, sch))); \
                    } while (0)
                    G4_VNNI2_Q4_STEP(0, s0); G4_VNNI2_Q4_STEP(1, s1);
                    G4_VNNI2_Q4_STEP(2, s2); G4_VNNI2_Q4_STEP(3, s3);
                    #undef G4_VNNI2_Q4_STEP
                }
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[0][i].d), _mm256_cvtepi32_ps(s0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[1][i].d), _mm256_cvtepi32_ps(s1), a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[2][i].d), _mm256_cvtepi32_ps(s2), a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(bd * xb[3][i].d), _mm256_cvtepi32_ps(s3), a3);
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0) + hsum128_ps(m0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1) + hsum128_ps(m1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2) + hsum128_ps(m2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3) + hsum128_ps(m3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q4_K_avx2_vnni(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

G4_AVXVNNI_INLINE void q5k_block_avx2_vnni(
    const g4_block_q5_K* G4_RESTRICT b,
    float yd,
    __m128i q8s,
    const __m256i q8v[8],
    __m256i zero,
    __m256* acc,
    __m128* acc_m
) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i mone = _mm256_set1_epi8(1);

    float bd, bdmin;
    f16_pair_to_f32_avx2(&b->d, &bd, &bdmin);
    const float d    = yd * bd;
    const float dmin = -yd * bdmin;

    uint32_t utmp[4];
    memcpy(utmp, b->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
    utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3fu;

    const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), *acc_m);

    uint8_t sc[8];
    memcpy(sc, utmp, 8);
    const __m256i hbits = _mm256_loadu_si256((const __m256i*)b->qh);
    __m256i hmask = mone;

    const uint8_t* q5 = b->qs;
    __m256i sumi = zero;
    int bit = 0;
    for (int j = 0; j < 4; ++j) {
        const __m256i q5bits = _mm256_loadu_si256((const __m256i*)(q5 + j * 32));
        const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
        const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
        const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
        hmask = _mm256_slli_epi16(hmask, 1);

        const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
        const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
        const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
        hmask = _mm256_slli_epi16(hmask, 1);

        __m256i p0 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q5_0, q8v[2 * j + 0]), _mm256_set1_epi32((int)sc[2 * j + 0]));
        __m256i p1 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q5_1, q8v[2 * j + 1]), _mm256_set1_epi32((int)sc[2 * j + 1]));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

G4_AVXVNNI_FN void matvec_q5_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q5_K* rows = (const g4_block_q5_K*)W;
    const __m256i zero = _mm256_setzero_si256();
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q5_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q5_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q5_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q5_K* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps(),    m1 = _mm_setzero_ps(),    m2 = _mm_setzero_ps(),    m3 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q5k_block_avx2_vnni(w0 + i, yd, q8s, q8v, zero, &a0, &m0);
            q5k_block_avx2_vnni(w1 + i, yd, q8s, q8v, zero, &a1, &m1);
            q5k_block_avx2_vnni(w2 + i, yd, q8s, q8v, zero, &a2, &m2);
            q5k_block_avx2_vnni(w3 + i, yd, q8s, q8v, zero, &a3, &m3);
        }
        y[r + 0] = hsum256_ps(a0) + hsum128_ps(m0);
        y[r + 1] = hsum256_ps(a1) + hsum128_ps(m1);
        y[r + 2] = hsum256_ps(a2) + hsum128_ps(m2);
        y[r + 3] = hsum256_ps(a3) + hsum128_ps(m3);
    }
    for (; r < r1; ++r) {
        const g4_block_q5_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m128 m0 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q5k_block_avx2_vnni(w0 + i, yd, q8s, q8v, zero, &a0, &m0);
        }
        y[r] = hsum256_ps(a0) + hsum128_ps(m0);
    }
}

G4_AVXVNNI_FN void matmat_q5_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    for (int b = 0; b < B; ++b) {
        matvec_q5_K_avx2_vnni(W, X + (size_t)b * x_blk_stride, Y + (size_t)b * y_stride, k, r0, r1);
    }
}

G4_AVXVNNI_INLINE __m256i q6k_pair_scale_avx2(int s0, int s1) {
    return G4_MM256_SET_M128I(_mm_set1_epi32(s1), _mm_set1_epi32(s0));
}

G4_AVXVNNI_INLINE void q6k_block_avx2_vnni(
    const g4_block_q6_K* G4_RESTRICT b,
    float yd,
    __m256i q8sums,
    const __m256i q8v[8],
    __m256i zero,
    __m256* acc
) {
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i m12  = _mm256_set1_epi8(12);
    const __m256i m48  = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char)-64);
    const __m256i m15  = _mm256_set1_epi8(15);

    const float d = yd * f16_to_f32_avx2(b->d);
    const __m128i scales = _mm_loadu_si128((const __m128i*)b->scales);
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

    const int8_t* sc = b->scales;
    const uint8_t* q4 = b->ql;
    const uint8_t* qh = b->qh;
    __m256i sumi = zero;

    for (int j = 0; j < 2; ++j) {
        const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)(q4 + 0));
        const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)(q4 + 32));
        q4 += 64;
        const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh);
        qh += 32;

        const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4));
        const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2));
        const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), _mm256_and_si256(q4bitsH, m48));
        const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2));

        __m256i p0 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_0, q8v[4 * j + 0]), q6k_pair_scale_avx2(sc[8 * j + 0], sc[8 * j + 1]));
        __m256i p1 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_1, q8v[4 * j + 1]), q6k_pair_scale_avx2(sc[8 * j + 2], sc[8 * j + 3]));
        __m256i p2 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_2, q8v[4 * j + 2]), q6k_pair_scale_avx2(sc[8 * j + 4], sc[8 * j + 5]));
        __m256i p3 = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_3, q8v[4 * j + 3]), q6k_pair_scale_avx2(sc[8 * j + 6], sc[8 * j + 7]));

        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
    }
    sumi = _mm256_sub_epi32(sumi, q8sclsub);
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

G4_AVXVNNI_FN void matvec_q6_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    const __m256i zero = _mm256_setzero_si256();
    int r = r0;

    for (; r + 3 < r1; r += 4) {
        const g4_block_q6_K* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q6_K* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q6_K* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q6_K* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                _mm_prefetch((const char*)(w0 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w0 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w1 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w2 + i + 2) + 128, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2), G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 64, G4_PF_STREAM_AVX2);
                _mm_prefetch((const char*)(w3 + i + 2) + 128, G4_PF_STREAM_AVX2);
            }
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q6k_block_avx2_vnni(w0 + i, yd, q8sums, q8v, zero, &a0);
            q6k_block_avx2_vnni(w1 + i, yd, q8sums, q8v, zero, &a1);
            q6k_block_avx2_vnni(w2 + i, yd, q8sums, q8v, zero, &a2);
            q6k_block_avx2_vnni(w3 + i, yd, q8sums, q8v, zero, &a3);
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }
    for (; r < r1; ++r) {
        const g4_block_q6_K* w0 = rows + (size_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float yd = x[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[i].bsums);
            __m256i q8v[8];
            for (int t = 0; t < 8; ++t) q8v[t] = _mm256_loadu_si256((const __m256i*)(x[i].qs + t * 32));
            q6k_block_avx2_vnni(w0 + i, yd, q8sums, q8v, zero, &a0);
        }
        y[r] = hsum256_ps(a0);
    }
}

G4_AVXVNNI_FN void matmat_q6_K_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i m12  = _mm256_set1_epi8(12);
    const __m256i m48  = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char)-64);
    const __m256i m15  = _mm256_set1_epi8(15);
    const __m256i zero = _mm256_setzero_si256();

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_K* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q6_K* w0 = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float wd = f16_to_f32_avx2(w0[i].d);
                const __m128i scales = _mm_loadu_si128((const __m128i*)w0[i].scales);
                const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
                const int8_t* sc = w0[i].scales;

                __m256i sum0 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[0][i].bsums), scales_16), 5));
                __m256i sum1 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[1][i].bsums), scales_16), 5));
                __m256i sum2 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[2][i].bsums), scales_16), 5));
                __m256i sum3 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xb[3][i].bsums), scales_16), 5));

                const uint8_t* q4 = w0[i].ql;
                const uint8_t* qh = w0[i].qh;
                for (int j = 0; j < 2; ++j) {
                    const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)(q4 + 0));
                    const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)(q4 + 32));
                    q4 += 64;
                    const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh);
                    qh += 32;

                    const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4));
                    const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2));
                    const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), _mm256_and_si256(q4bitsH, m48));
                    const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2));

                    const __m256i sc0 = q6k_pair_scale_avx2(sc[8 * j + 0], sc[8 * j + 1]);
                    const __m256i sc1 = q6k_pair_scale_avx2(sc[8 * j + 2], sc[8 * j + 3]);
                    const __m256i sc2 = q6k_pair_scale_avx2(sc[8 * j + 4], sc[8 * j + 5]);
                    const __m256i sc3 = q6k_pair_scale_avx2(sc[8 * j + 6], sc[8 * j + 7]);
                    const int base = j * 128;

                    #define G4_Q6_VNNI2_STEP(t, sm) do { \
                        __m256i p0_ = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_0, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base +  0))), sc0); \
                        __m256i p1_ = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_1, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 32))), sc1); \
                        __m256i p2_ = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_2, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 64))), sc2); \
                        __m256i p3_ = _mm256_mullo_epi32(_mm256_dpbusd_avx_epi32(zero, q4_3, _mm256_loadu_si256((const __m256i*)(xb[t][i].qs + base + 96))), sc3); \
                        (sm) = _mm256_add_epi32((sm), _mm256_add_epi32(_mm256_add_epi32(p0_, p1_), _mm256_add_epi32(p2_, p3_))); \
                    } while (0)
                    G4_Q6_VNNI2_STEP(0, sum0); G4_Q6_VNNI2_STEP(1, sum1);
                    G4_Q6_VNNI2_STEP(2, sum2); G4_Q6_VNNI2_STEP(3, sum3);
                    #undef G4_Q6_VNNI2_STEP
                }
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[0][i].d), _mm256_cvtepi32_ps(sum0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[1][i].d), _mm256_cvtepi32_ps(sum1), a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[2][i].d), _mm256_cvtepi32_ps(sum2), a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * xb[3][i].d), _mm256_cvtepi32_ps(sum3), a3);
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q6_K_avx2_vnni(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

G4_AVXVNNI_FN void matvec_q4_0_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK4_0;
    const g4_block_q4_0* rows = (const g4_block_q4_0*)W;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i c8   = _mm256_set1_epi8(8);
    const __m256i zero = _mm256_setzero_si256();

    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(f16_to_f32_avx2(wr[i].d) * f16_to_f32_avx2(x[i].d));
            const __m128i tmp = _mm_loadu_si128((const __m128i*)wr[i].qs);
            const __m256i qx_u8 = _mm256_and_si256(G4_MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp), m4);
            const __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i neg_bias = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, c8, qy));
            const __m256i dot = _mm256_dpbusd_avx_epi32(neg_bias, qx_u8, qy);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

G4_AVXVNNI_FN void matvec_q8_0_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    const __m256i zero = _mm256_setzero_si256();

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const g4_block_q8_0* w0 = rows + (size_t)(r + 0) * nb;
        const g4_block_q8_0* w1 = rows + (size_t)(r + 1) * nb;
        const g4_block_q8_0* w2 = rows + (size_t)(r + 2) * nb;
        const g4_block_q8_0* w3 = rows + (size_t)(r + 3) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16_to_f32_avx2(x[i].d);
            const __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i neg_bias = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, c128, qy));
            #define G4_Q80_VNNI2_ROW(wptr, acc) do { \
                const __m256 d_ = _mm256_set1_ps(f16_to_f32_avx2((wptr)[i].d) * xd); \
                const __m256i wv_ = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(wptr)[i].qs), c128); \
                const __m256i dot_ = _mm256_dpbusd_avx_epi32(neg_bias, wv_, qy); \
                (acc) = _mm256_fmadd_ps(d_, _mm256_cvtepi32_ps(dot_), (acc)); \
            } while (0)
            G4_Q80_VNNI2_ROW(w0, a0);
            G4_Q80_VNNI2_ROW(w1, a1);
            G4_Q80_VNNI2_ROW(w2, a2);
            G4_Q80_VNNI2_ROW(w3, a3);
            #undef G4_Q80_VNNI2_ROW
        }
        y[r + 0] = hsum256_ps(a0);
        y[r + 1] = hsum256_ps(a1);
        y[r + 2] = hsum256_ps(a2);
        y[r + 3] = hsum256_ps(a3);
    }
    for (; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256 d = _mm256_set1_ps(f16_to_f32_avx2(wr[i].d) * f16_to_f32_avx2(x[i].d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*)x[i].qs);
            const __m256i neg_bias = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, c128, qy));
            const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)wr[i].qs), c128);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(neg_bias, wv, qy)), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

G4_AVXVNNI_FN void matmat_q8_0_avx2_vnni(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    const __m256i zero = _mm256_setzero_si256();

    int b0 = 0;
    for (; b0 + 3 < B; b0 += 4) {
        const g4_block_q8_0* xb[4] = {
            X + (size_t)(b0 + 0) * x_blk_stride,
            X + (size_t)(b0 + 1) * x_blk_stride,
            X + (size_t)(b0 + 2) * x_blk_stride,
            X + (size_t)(b0 + 3) * x_blk_stride
        };
        for (int r = r0; r < r1; ++r) {
            const g4_block_q8_0* wr = rows + (size_t)r * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const float wd = f16_to_f32_avx2(wr[i].d);
                const __m256i wv = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)wr[i].qs), c128);
                #define G4_Q80_MM_VNNI2(t, acc) do { \
                    const __m256i qy_ = _mm256_loadu_si256((const __m256i*)xb[t][i].qs); \
                    const __m256i nb_ = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, c128, qy_)); \
                    const __m256i dot_ = _mm256_dpbusd_avx_epi32(nb_, wv, qy_); \
                    (acc) = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32_avx2(xb[t][i].d)), _mm256_cvtepi32_ps(dot_), (acc)); \
                } while (0)
                G4_Q80_MM_VNNI2(0, a0); G4_Q80_MM_VNNI2(1, a1);
                G4_Q80_MM_VNNI2(2, a2); G4_Q80_MM_VNNI2(3, a3);
                #undef G4_Q80_MM_VNNI2
            }
            Y[(size_t)(b0 + 0) * y_stride + r] = hsum256_ps(a0);
            Y[(size_t)(b0 + 1) * y_stride + r] = hsum256_ps(a1);
            Y[(size_t)(b0 + 2) * y_stride + r] = hsum256_ps(a2);
            Y[(size_t)(b0 + 3) * y_stride + r] = hsum256_ps(a3);
        }
    }
    for (; b0 < B; ++b0) {
        matvec_q8_0_avx2_vnni(W, X + (size_t)b0 * x_blk_stride, Y + (size_t)b0 * y_stride, k, r0, r1);
    }
}

void g4_init_kernels_avx2_vnni(gemma4_kernels* k) {
    g4_init_kernels_avx2(k);
    k->name        = "AVX2_VNNI";
    k->matvec_q4_K = matvec_q4_K_avx2_vnni;
    k->matvec_q5_K = matvec_q5_K_avx2_vnni;
    k->matvec_q6_K = matvec_q6_K_avx2_vnni;
    k->matvec_q4_0 = matvec_q4_0_avx2_vnni;
    k->matvec_q8_0 = matvec_q8_0_avx2_vnni;
    k->matmat_q4_K = matmat_q4_K_avx2_vnni;
    k->matmat_q5_K = matmat_q5_K_avx2_vnni;
    k->matmat_q6_K = matmat_q6_K_avx2_vnni;
    k->matmat_q8_0 = matmat_q8_0_avx2_vnni;
}

#else
void g4_init_kernels_avx2(gemma4_kernels* k) {
    g4_init_kernels_scalar(k);
}
void g4_init_kernels_avx2_vnni(gemma4_kernels* k) {
    g4_init_kernels_scalar(k);
}
#endif
