#include "gemma4_internal.h"
#include <math.h>
#include <string.h>

/* =========================================================================
 * FP16 Lookup Table (initialized once)
 * ========================================================================= */

float g4_fp16_to_fp32_table[65536];
static int g4_fp16_table_ready = 0;

static float g4_fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            /* Subnormal */
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

void g4_init_fp16_table(void) {
    if (g4_fp16_table_ready) return;
    for (uint32_t i = 0; i < 65536; ++i) {
        g4_fp16_to_fp32_table[i] = g4_fp16_bits_to_f32((uint16_t)i);
    }
    g4_fp16_table_ready = 1;
}

/* =========================================================================
 * K-quant 6-bit scale/min unpacking helper
 * ========================================================================= */

G4_INLINE void get_scale_min_k4(int j, const uint8_t* G4_RESTRICT q, uint8_t* G4_RESTRICT d, uint8_t* G4_RESTRICT m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

/* =========================================================================
 * Universal Row Dequantization (used for embeddings and 1D weight init)
 * ========================================================================= */

void g4_dequantize_row(int32_t type, const void* G4_RESTRICT src, float* G4_RESTRICT dst, int k) {
    switch (type) {
        case GEMMA4_TYPE_F32:
            memcpy(dst, src, (size_t)k * sizeof(float));
            return;

        case GEMMA4_TYPE_F16: {
            const uint16_t* s = (const uint16_t*)src;
            for (int i = 0; i < k; ++i) dst[i] = g4_fp16_to_fp32(s[i]);
            return;
        }

        case GEMMA4_TYPE_BF16: {
            const uint16_t* s = (const uint16_t*)src;
            for (int i = 0; i < k; ++i) dst[i] = g4_bf16_to_fp32(s[i]);
            return;
        }

        case GEMMA4_TYPE_Q4_0: {
            const g4_block_q4_0* x = (const g4_block_q4_0*)src;
            const int nb = k / QK4_0;
            for (int i = 0; i < nb; ++i) {
                const float d = g4_fp16_to_fp32(x[i].d);
                float* y = dst + i * QK4_0;
                for (int j = 0; j < QK4_0 / 2; ++j) {
                    const int x0 = (x[i].qs[j] & 0x0F) - 8;
                    const int x1 = (x[i].qs[j] >>   4) - 8;
                    y[j]             = x0 * d;
                    y[j + QK4_0 / 2] = x1 * d;
                }
            }
            return;
        }

        case GEMMA4_TYPE_Q8_0: {
            const g4_block_q8_0* x = (const g4_block_q8_0*)src;
            const int nb = k / QK8_0;
            for (int i = 0; i < nb; ++i) {
                const float d = g4_fp16_to_fp32(x[i].d);
                float* y = dst + i * QK8_0;
                for (int j = 0; j < QK8_0; ++j) {
                    y[j] = x[i].qs[j] * d;
                }
            }
            return;
        }

        case GEMMA4_TYPE_Q4_K: {
            const g4_block_q4_K* x = (const g4_block_q4_K*)src;
            const int nb = k / QK_K;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* q = x[i].qs;
                const float d   = g4_fp16_to_fp32(x[i].d);
                const float min = g4_fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >>  4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }

        case GEMMA4_TYPE_Q5_K: {
            const g4_block_q5_K* x = (const g4_block_q5_K*)src;
            const int nb = k / QK_K;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                const float d   = g4_fp16_to_fp32(x[i].d);
                const float min = g4_fp16_to_fp32(x[i].dmin);
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }

        case GEMMA4_TYPE_Q6_K: {
            const g4_block_q6_K* x = (const g4_block_q6_K*)src;
            const int nb = k / QK_K;
            float* y = dst;
            for (int i = 0; i < nb; ++i) {
                const float d = g4_fp16_to_fp32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t*  sc = x[i].scales;
                for (int n = 0; n < QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }

        default:
            memset(dst, 0, (size_t)k * sizeof(float));
            return;
    }
}

/* =========================================================================
 * Scalar Activation Quantization (Q8_K & Q8_0)
 * ========================================================================= */

static void quantize_q8_K_scalar(const float* G4_RESTRICT x, g4_block_q8_K* G4_RESTRICT y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        float maxv = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            float ax = fabsf(x[j]);
            if (ax > amax) {
                amax = ax;
                maxv = x[j];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < QK_K; ++j) {
            int v = (int)lrintf(iscale * x[j]);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) sum += y[i].qs[j * 16 + l];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
}

static void quantize_q8_0_scalar(const float* G4_RESTRICT x, g4_block_q8_0* G4_RESTRICT y, int k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            float ax = fabsf(x[j]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = g4_fp32_to_fp16(d);
        for (int j = 0; j < QK8_0; ++j) {
            int v = (int)lrintf(x[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
        x += QK8_0;
    }
}

/* =========================================================================
 * Scalar Dot / Matvec Kernels (Universal Fallback)
 * ========================================================================= */

static float dot_q4_K_q8_K_scalar(const g4_block_q4_K* G4_RESTRICT x, const g4_block_q8_K* G4_RESTRICT y, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d    = y[i].d * g4_fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * g4_fp16_to_fp32(x[i].dmin);
        const uint8_t* q4 = x[i].qs;
        const int8_t*  q8 = y[i].qs;

        int sumi = 0;
        int summs = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j + 0, x[i].scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, x[i].scales, &sc1, &m1);

            summs += m0 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1]);
            summs += m1 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);

            int s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) {
                s0 += (q4[l] & 0xF) * q8[l];
                s1 += (q4[l] >>  4) * q8[l + 32];
            }
            sumi += sc0 * s0 + sc1 * s1;
            q4 += 32;
            q8 += 64;
        }
        sumf += d * (float)sumi - dmin * (float)summs;
    }
    return sumf;
}

static float dot_q5_K_q8_K_scalar(const g4_block_q5_K* G4_RESTRICT x, const g4_block_q8_K* G4_RESTRICT y, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d    = y[i].d * g4_fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * g4_fp16_to_fp32(x[i].dmin);
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const int8_t*  q8 = y[i].qs;

        int sumi = 0;
        int summs = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j + 0, x[i].scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, x[i].scales, &sc1, &m1);

            summs += m0 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1]);
            summs += m1 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);

            int s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) {
                int v0 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                int v1 = (ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0);
                s0 += v0 * q8[l];
                s1 += v1 * q8[l + 32];
            }
            sumi += sc0 * s0 + sc1 * s1;
            ql += 32;
            q8 += 64;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (float)sumi - dmin * (float)summs;
    }
    return sumf;
}

static float dot_q6_K_q8_K_scalar(const g4_block_q6_K* G4_RESTRICT x, const g4_block_q8_K* G4_RESTRICT y, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * g4_fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        const int8_t*  q8 = y[i].qs;

        int sumi = 0;
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += sc[is + 0] * q1 * q8[l +  0];
                sumi += sc[is + 2] * q2 * q8[l + 32];
                sumi += sc[is + 4] * q3 * q8[l + 64];
                sumi += sc[is + 6] * q4 * q8[l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
        }
        sumf += d * (float)sumi;
    }
    return sumf;
}

static void matvec_q4_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    for (int r = r0; r < r1; ++r) {
        y[r] = dot_q4_K_q8_K_scalar(rows + (size_t)r * nb, x, nb);
    }
}

static void matvec_q5_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q5_K* rows = (const g4_block_q5_K*)W;
    for (int r = r0; r < r1; ++r) {
        y[r] = dot_q5_K_q8_K_scalar(rows + (size_t)r * nb, x, nb);
    }
}

static void matvec_q6_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    for (int r = r0; r < r1; ++r) {
        y[r] = dot_q6_K_q8_K_scalar(rows + (size_t)r * nb, x, nb);
    }
}

static void matmat_q4_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q4_K* rows = (const g4_block_q4_K*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_K* wr = rows + (size_t)r * nb;
        for (int b = 0; b < B; ++b) {
            Y[(size_t)b * y_stride + r] = dot_q4_K_q8_K_scalar(wr, X + (size_t)b * x_blk_stride, nb);
        }
    }
}

static void matmat_q5_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q5_K* rows = (const g4_block_q5_K*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q5_K* wr = rows + (size_t)r * nb;
        for (int b = 0; b < B; ++b) {
            Y[(size_t)b * y_stride + r] = dot_q5_K_q8_K_scalar(wr, X + (size_t)b * x_blk_stride, nb);
        }
    }
}

static void matmat_q6_K_scalar(const void* G4_RESTRICT W, const g4_block_q8_K* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK_K;
    const g4_block_q6_K* rows = (const g4_block_q6_K*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q6_K* wr = rows + (size_t)r * nb;
        for (int b = 0; b < B; ++b) {
            Y[(size_t)b * y_stride + r] = dot_q6_K_q8_K_scalar(wr, X + (size_t)b * x_blk_stride, nb);
        }
    }
}

static void matvec_q4_0_scalar(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK4_0;
    const g4_block_q4_0* rows = (const g4_block_q4_0*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q4_0* wr = rows + (size_t)r * nb;
        float sumf = 0.0f;
        for (int i = 0; i < nb; ++i) {
            int sumi = 0;
            for (int j = 0; j < QK4_0 / 2; ++j) {
                int v0 = (wr[i].qs[j] & 0x0F) - 8;
                int v1 = (wr[i].qs[j] >>   4) - 8;
                sumi += v0 * x[i].qs[j] + v1 * x[i].qs[j + QK4_0 / 2];
            }
            sumf += (float)sumi * g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d);
        }
        y[r] = sumf;
    }
}

static void matvec_q8_0_scalar(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        float sumf = 0.0f;
        for (int i = 0; i < nb; ++i) {
            int sumi = 0;
            for (int j = 0; j < QK8_0; ++j) {
                sumi += (int)wr[i].qs[j] * (int)x[i].qs[j];
            }
            sumf += (float)sumi * g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(x[i].d);
        }
        y[r] = sumf;
    }
}

static void matmat_q8_0_scalar(const void* G4_RESTRICT W, const g4_block_q8_0* G4_RESTRICT X, float* G4_RESTRICT Y, int k, int r0, int r1, int B, int x_blk_stride, int y_stride) {
    const int nb = k / QK8_0;
    const g4_block_q8_0* rows = (const g4_block_q8_0*)W;
    for (int r = r0; r < r1; ++r) {
        const g4_block_q8_0* wr = rows + (size_t)r * nb;
        for (int b = 0; b < B; ++b) {
            const g4_block_q8_0* xb = X + (size_t)b * x_blk_stride;
            float sumf = 0.0f;
            for (int i = 0; i < nb; ++i) {
                int sumi = 0;
                for (int j = 0; j < QK8_0; ++j) {
                    sumi += (int)wr[i].qs[j] * (int)xb[i].qs[j];
                }
                sumf += (float)sumi * g4_fp16_to_fp32(wr[i].d) * g4_fp16_to_fp32(xb[i].d);
            }
            Y[(size_t)b * y_stride + r] = sumf;
        }
    }
}

static void matvec_f32_scalar(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const float* rows = (const float*)W;
    for (int r = r0; r < r1; ++r) {
        const float* wr = rows + (size_t)r * k;
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) sum += wr[i] * x[i];
        y[r] = sum;
    }
}

static void matvec_bf16_scalar(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = rows + (size_t)r * k;
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) sum += g4_bf16_to_fp32(wr[i]) * x[i];
        y[r] = sum;
    }
}

static void matvec_f16_scalar(const void* G4_RESTRICT W, const float* G4_RESTRICT x, float* G4_RESTRICT y, int k, int r0, int r1) {
    const uint16_t* rows = (const uint16_t*)W;
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = rows + (size_t)r * k;
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) sum += g4_fp16_to_fp32(wr[i]) * x[i];
        y[r] = sum;
    }
}

/* =========================================================================
 * Scalar Vector Ops
 * ========================================================================= */

static void rmsnorm_scalar(float* G4_RESTRICT dst, const float* G4_RESTRICT src, const float* G4_RESTRICT w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) dst[i] = src[i] * inv * w[i];
}

static void rmsnorm_now_scalar(float* G4_RESTRICT dst, const float* G4_RESTRICT src, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) dst[i] = src[i] * inv;
}

static float dot_f32_scalar(const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void axpy_f32_scalar(float* G4_RESTRICT y, const float* G4_RESTRICT x, float a, int n) {
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

static void vec_add_scalar(float* G4_RESTRICT dst, const float* G4_RESTRICT a, const float* G4_RESTRICT b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] + b[i];
}

static void vec_scale_scalar(float* G4_RESTRICT dst, const float* G4_RESTRICT src, float s, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] * s;
}

static void geglu_mul_scalar(float* G4_RESTRICT dst_gate, const float* G4_RESTRICT up, int n) {
    for (int i = 0; i < n; ++i) {
        dst_gate[i] = g4_gelu_tanh_scalar(dst_gate[i]) * up[i];
    }
}

static void softcap_tanh_scalar(float* G4_RESTRICT x, int n, float cap) {
    const float inv_cap = 1.0f / cap;
    for (int i = 0; i < n; ++i) {
        x[i] = cap * tanhf(x[i] * inv_cap);
    }
}

void g4_init_kernels_scalar(gemma4_kernels* k) {
    k->name          = "SCALAR";
    k->quantize_q8_K = quantize_q8_K_scalar;
    k->quantize_q8_0 = quantize_q8_0_scalar;
    k->matvec_q4_K   = matvec_q4_K_scalar;
    k->matvec_q5_K   = matvec_q5_K_scalar;
    k->matvec_q6_K   = matvec_q6_K_scalar;
    k->matvec_q4_0   = matvec_q4_0_scalar;
    k->matvec_q8_0   = matvec_q8_0_scalar;
    k->matvec_f32    = matvec_f32_scalar;
    k->matvec_bf16   = matvec_bf16_scalar;
    k->matvec_f16    = matvec_f16_scalar;
    k->matmat_q4_K   = matmat_q4_K_scalar;
    k->matmat_q5_K   = matmat_q5_K_scalar;
    k->matmat_q6_K    = matmat_q6_K_scalar;
    k->matmat_q8_0    = matmat_q8_0_scalar;
    k->pack_q8k_tile8 = NULL;
    k->matmat_q4_K_t8 = NULL;
    k->matmat_q6_K_t8 = NULL;
    k->rmsnorm       = rmsnorm_scalar;
    k->rmsnorm_now   = rmsnorm_now_scalar;
    k->dot_f32       = dot_f32_scalar;
    k->axpy_f32      = axpy_f32_scalar;
    k->vec_add       = vec_add_scalar;
    k->vec_scale     = vec_scale_scalar;
    k->geglu_mul     = geglu_mul_scalar;
    k->softcap_tanh  = softcap_tanh_scalar;
}
