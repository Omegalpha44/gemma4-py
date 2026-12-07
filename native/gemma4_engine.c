#include "gemma4_internal.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <float.h>

#if defined(_WIN32) || defined(_WIN64)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <intrin.h>
#else
  #include <fcntl.h>
  #include <unistd.h>
  #include <sys/stat.h>
  #include <sys/mman.h>
  #include <time.h>
  #if defined(__x86_64__) || defined(__i386__)
    #include <cpuid.h>
    #include <immintrin.h>
  #endif
#endif

#define G4_MAX_BATCH 64

/* =========================================================================
 * Error Reporting & High-Resolution Timer
 * ========================================================================= */

static char g4_err_buf[512] = "";

static void g4_set_error(const char* msg) {
    if (!msg) msg = "unknown error";
    size_t len = strlen(msg);
    if (len >= sizeof(g4_err_buf)) len = sizeof(g4_err_buf) - 1;
    memcpy(g4_err_buf, msg, len);
    g4_err_buf[len] = '\0';
}

GEMMA4_API const char* gemma4_last_error(void) {
    return g4_err_buf;
}

static double g4_now_ms(void) {
#if defined(_WIN32) || defined(_WIN64)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

/* =========================================================================
 * Safe Baseline x64 Runtime CPUID Detection
 * ========================================================================= */

static gemma4_kernels g4_global_kernels;
static int g4_kernels_initialized = 0;

static void g4_cpuid_ex(int out[4], int leaf, int subleaf) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    __cpuidex(out, leaf, subleaf);
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count((unsigned int)leaf, (unsigned int)subleaf, a, b, c, d);
    out[0] = (int)a; out[1] = (int)b; out[2] = (int)c; out[3] = (int)d;
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

static uint64_t g4_read_xcr0(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _xgetbv(0);
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#else
    return 0;
#endif
}

static void g4_init_global_kernels(void) {
    if (g4_kernels_initialized) return;
    g4_init_fp16_table();

    int info[4] = {0, 0, 0, 0};
    g4_cpuid_ex(info, 0, 0);
    int max_leaf = info[0];

    int has_avx2 = 0, has_fma = 0, has_f16c = 0;
    int has_avx512 = 0, has_avx512_vnni = 0;

    if (max_leaf >= 7) {
        int l1[4] = {0, 0, 0, 0};
        g4_cpuid_ex(l1, 1, 0);
        int osxsave = (l1[2] >> 27) & 1;
        int avx     = (l1[2] >> 28) & 1;
        has_fma     = (l1[2] >> 12) & 1;
        has_f16c    = (l1[2] >> 29) & 1;

        if (osxsave && avx) {
            uint64_t xcr0 = g4_read_xcr0();
            int ymm_ok = ((xcr0 & 0x06ull) == 0x06ull);
            int zmm_ok = ((xcr0 & 0xE6ull) == 0xE6ull);

            int l7[4] = {0, 0, 0, 0};
            g4_cpuid_ex(l7, 7, 0);

            if (ymm_ok && ((l7[1] >> 5) & 1) && has_fma && has_f16c) {
                has_avx2 = 1;
            }
            if (zmm_ok && has_fma && has_f16c &&
                ((l7[1] >> 16) & 1) && /* AVX512F  */
                ((l7[1] >> 17) & 1) && /* AVX512DQ */
                ((l7[1] >> 30) & 1) && /* AVX512BW */
                ((l7[1] >> 31) & 1)) { /* AVX512VL */
                has_avx512 = 1;
                has_avx512_vnni = (l7[2] >> 11) & 1;
            }
        }
    }

    const char* force_isa = getenv("GEMMA4_ISA");
    if (force_isa && force_isa[0]) {
        if (strcmp(force_isa, "SCALAR") == 0) {
            g4_init_kernels_scalar(&g4_global_kernels);
        } else if (strcmp(force_isa, "AVX2") == 0 && has_avx2) {
            g4_init_kernels_avx2(&g4_global_kernels);
        } else if (strcmp(force_isa, "AVX512") == 0 && has_avx512) {
            g4_init_kernels_avx512(&g4_global_kernels, 0);
        } else if (strcmp(force_isa, "AVX512_VNNI") == 0 && has_avx512 && has_avx512_vnni) {
            g4_init_kernels_avx512(&g4_global_kernels, 1);
        } else {
            g4_init_kernels_scalar(&g4_global_kernels);
        }
    } else if (has_avx512) {
        g4_init_kernels_avx512(&g4_global_kernels, has_avx512_vnni);
    } else if (has_avx2) {
        g4_init_kernels_avx2(&g4_global_kernels);
    } else {
        g4_init_kernels_scalar(&g4_global_kernels);
    }
    g4_kernels_initialized = 1;
}

GEMMA4_API const char* gemma4_cpu_caps(void) {
    g4_init_global_kernels();
    return g4_global_kernels.name;
}

/* =========================================================================
 * Internal Context Structures
 * ========================================================================= */

typedef struct g4_matrix {
    const void* data;
    int32_t     type;
    int32_t     ne0; /* columns */
    int32_t     ne1; /* rows */
    size_t      row_bytes;
} g4_matrix;

typedef struct g4_layer {
    int32_t is_swa;
    int32_t n_ff;
    int32_t head_dim;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t has_kv;
    int32_t kv_src;
    int32_t has_v;
    int32_t has_out_scale;
    float   out_scale;

    float* attn_norm;
    float* attn_q_norm;
    float* attn_k_norm;
    float* post_attention_norm;
    float* ffn_norm;
    float* post_ffw_norm;
    float* ple_post_norm;

    g4_matrix attn_q;
    g4_matrix attn_k;
    g4_matrix attn_v;
    g4_matrix attn_output;
    g4_matrix ffn_gate;
    g4_matrix ffn_up;
    g4_matrix ffn_down;
    g4_matrix ple_inp_gate;
    g4_matrix ple_proj;

    /* KV cache (allocated only if has_kv == 1)
     * Layout: [n_head_kv, kv_cap, head_dim]
     */
    int32_t kv_cap;
    float*  k_cache;
    float*  v_cache;
} g4_layer;

struct gemma4_ctx {
    /* Memory-mapped GGUF file */
#if defined(_WIN32) || defined(_WIN64)
    HANDLE hFile;
    HANDLE hMap;
#else
    int    fd;
#endif
    const uint8_t* mmap_base;
    size_t         mmap_size;

    /* Hyperparameters */
    int32_t n_vocab;
    int32_t n_embd;
    int32_t n_layer;
    int32_t n_layer_kv_from_start;
    int32_t n_embd_per_layer;
    int32_t n_swa;
    int32_t rope_dim_swa;
    int32_t rope_dim_full;
    int32_t max_ctx;
    int32_t max_n_ff;
    int32_t max_q_dim;
    int32_t max_kv_dim;
    int32_t max_n_head;

    float rms_eps;
    float ple_proj_eps; /* rms_eps * n_embd */
    float embd_scale;   /* sqrt(n_embd) */
    float ple_tok_scale;/* sqrt(d_ple) / sqrt(2) */
    float final_logit_softcapping;

    /* Precomputed RoPE inverse frequencies */
    float*  inv_freq_swa;
    float*  inv_freq_full;
    int32_t active_rot_swa;
    int32_t active_rot_full;

    /* Global weights */
    g4_matrix token_embd;
    g4_matrix output_weight;
    g4_matrix per_layer_token_embd;
    g4_matrix per_layer_model_proj;
    float*    output_norm;
    float*    per_layer_proj_norm_scaled; /* folded * (1 / sqrt(2)) */

    g4_layer* layers;

    /* Thread pool & kernels */
    g4_pool*       pool;
    gemma4_kernels k;

    /* Scratch buffers (single-token decode + batched prefill) */
    float* x_buf;        /* [G4_MAX_BATCH * n_embd] */
    float* u_buf;        /* [G4_MAX_BATCH * n_embd] */
    float* a_buf;        /* [G4_MAX_BATCH * n_embd] */
    float* o_buf;        /* [G4_MAX_BATCH * n_embd] */
    float* q_buf;        /* [G4_MAX_BATCH * max_q_dim] */
    float* k_buf;        /* [G4_MAX_BATCH * max_kv_dim] */
    float* v_buf;        /* [G4_MAX_BATCH * max_kv_dim] */
    float* attn_out_buf; /* [G4_MAX_BATCH * max_q_dim] */
    float* gate_buf;     /* [G4_MAX_BATCH * max_n_ff] */
    float* up_buf;       /* [G4_MAX_BATCH * max_n_ff] */
    float* ffn_out_buf;  /* [G4_MAX_BATCH * n_embd] */
    float* ple_buf;      /* [G4_MAX_BATCH * n_layer * n_embd_per_layer] */
    float* ple_tok_buf;  /* [G4_MAX_BATCH * n_layer * n_embd_per_layer] */
    float* ple_g_buf;    /* [G4_MAX_BATCH * n_embd_per_layer] */
    float* ple_p_buf;    /* [G4_MAX_BATCH * n_embd] */
    float* scores_buf;   /* [max_n_head * max_ctx] */
    float* logits_buf;   /* [n_vocab] (used by forward_argmax) */

    g4_block_q8_K* q8k_embd; /* [G4_MAX_BATCH * (n_embd / QK_K)] */
    g4_block_q8_K* q8k_qdim; /* [G4_MAX_BATCH * (max_q_dim / QK_K)] */
    g4_block_q8_K* q8k_ff;   /* [G4_MAX_BATCH * (max_n_ff / QK_K)] */
    g4_block_q8_0* q80_tmp;  /* [G4_MAX_BATCH * (max_n_ff / QK8_0)] */

    /* Last forward timing breakdown (ms) */
    double ms_attn;
    double ms_ffn;
    double ms_ple;
    double ms_lm_head;
};

/* =========================================================================
 * Tensor Binding & Validation Helpers
 * ========================================================================= */

static int g4_tensor_present(const gemma4_tensor_desc* td) {
    return td && td->type >= 0 && td->offset != UINT64_MAX && td->ne0 > 0;
}

static int g4_bind_matrix(gemma4_ctx* ctx, const gemma4_tensor_desc* td, g4_matrix* out, const char* name) {
    memset(out, 0, sizeof(*out));
    out->type = GEMMA4_TYPE_NONE;
    if (!g4_tensor_present(td)) return 0;

    size_t rb = g4_row_bytes(td->type, td->ne0);
    if (rb == 0) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Unsupported tensor type %d for %s", td->type, name);
        g4_set_error(msg);
        return -1;
    }
    int32_t rows = td->ne1 > 0 ? td->ne1 : 1;
    size_t total = rb * (size_t)rows;
    if (td->offset > ctx->mmap_size || total > ctx->mmap_size - (size_t)td->offset) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Tensor %s out of mmap bounds (off=%llu, bytes=%zu, file=%zu)",
                 name, (unsigned long long)td->offset, total, ctx->mmap_size);
        g4_set_error(msg);
        return -1;
    }

    out->data      = ctx->mmap_base + td->offset;
    out->type      = td->type;
    out->ne0       = td->ne0;
    out->ne1       = rows;
    out->row_bytes = rb;
    return 0;
}

static float* g4_load_1d_f32(gemma4_ctx* ctx, const gemma4_tensor_desc* td, const char* name) {
    if (!g4_tensor_present(td)) return NULL;
    g4_matrix m;
    if (g4_bind_matrix(ctx, td, &m, name) != 0) return NULL;
    int n = m.ne0 * m.ne1;
    float* buf = (float*)g4_aligned_alloc(64, (size_t)n * sizeof(float));
    if (!buf) {
        g4_set_error("OOM allocating 1D weight buffer");
        return NULL;
    }
    g4_dequantize_row(m.type, m.data, buf, n);
    return buf;
}

/* =========================================================================
 * Activation Quantization & Matrix Dispatch Helpers
 * ========================================================================= */

G4_INLINE int g4_is_kquant(int32_t type) {
    return type == GEMMA4_TYPE_Q4_K || type == GEMMA4_TYPE_Q5_K || type == GEMMA4_TYPE_Q6_K;
}

G4_INLINE int g4_is_q80_quant(int32_t type) {
    return type == GEMMA4_TYPE_Q4_0 || type == GEMMA4_TYPE_Q8_0;
}

static void g4_matvec_slice(
    const gemma4_kernels* k,
    const g4_matrix* W,
    const float* x_f32,
    const g4_block_q8_K* x_q8k,
    const g4_block_q8_0* x_q80,
    float* y,
    int r0,
    int r1
) {
    if (r0 >= r1) return;
    switch (W->type) {
        case GEMMA4_TYPE_Q4_K: k->matvec_q4_K(W->data, x_q8k, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_Q5_K: k->matvec_q5_K(W->data, x_q8k, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_Q6_K: k->matvec_q6_K(W->data, x_q8k, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_Q4_0: k->matvec_q4_0(W->data, x_q80, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_Q8_0: k->matvec_q8_0(W->data, x_q80, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_F32:  k->matvec_f32 (W->data, x_f32, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_BF16: k->matvec_bf16(W->data, x_f32, y, W->ne0, r0, r1); break;
        case GEMMA4_TYPE_F16:  k->matvec_f16 (W->data, x_f32, y, W->ne0, r0, r1); break;
        default: break;
    }
}

static void g4_matmat_slice(
    const gemma4_kernels* k,
    const g4_matrix* W,
    const float* X_f32,
    const g4_block_q8_K* X_q8k,
    const g4_block_q8_0* X_q80,
    float* Y,
    int r0,
    int r1,
    int B,
    int y_stride
) {
    if (r0 >= r1) return;
    int col = W->ne0;
    if (B == 1) {
        g4_matvec_slice(k, W, X_f32, X_q8k, X_q80, Y, r0, r1);
        return;
    }
    switch (W->type) {
        case GEMMA4_TYPE_Q4_K:
            k->matmat_q4_K(W->data, X_q8k, Y, col, r0, r1, B, col / QK_K, y_stride);
            return;
        case GEMMA4_TYPE_Q5_K:
            k->matmat_q5_K(W->data, X_q8k, Y, col, r0, r1, B, col / QK_K, y_stride);
            return;
        case GEMMA4_TYPE_Q6_K:
            k->matmat_q6_K(W->data, X_q8k, Y, col, r0, r1, B, col / QK_K, y_stride);
            return;
        default:
            for (int b = 0; b < B; ++b) {
                g4_matvec_slice(
                    k, W,
                    X_f32 ? X_f32 + (size_t)b * col : NULL,
                    X_q8k ? X_q8k + (size_t)b * (col / QK_K) : NULL,
                    X_q80 ? X_q80 + (size_t)b * (col / QK8_0) : NULL,
                    Y + (size_t)b * y_stride,
                    r0, r1
                );
            }
            return;
    }
}

G4_INLINE void g4_split_rows(int total, int align, int tid, int nt, int* r0, int* r1) {
    int blocks = (total + align - 1) / align;
    int b0 = (blocks * tid) / nt;
    int b1 = (blocks * (tid + 1)) / nt;
    *r0 = b0 * align;
    *r1 = b1 * align;
    if (*r0 > total) *r0 = total;
    if (*r1 > total) *r1 = total;
}

/* =========================================================================
 * Parallel Task Workers
 * ========================================================================= */

/* Task 1: Generic single-matrix matvec/matmat */
typedef struct {
    const gemma4_kernels* k;
    const g4_matrix*      W;
    const float*          X_f32;
    const g4_block_q8_K*  X_q8k;
    const g4_block_q8_0*  X_q80;
    float*                Y;
    int                   B;
    int                   y_stride;
} g4_mm_task;

static void g4_run_mm_task(int tid, int nt, void* arg) {
    g4_mm_task* t = (g4_mm_task*)arg;
    int r0, r1;
    g4_split_rows(t->W->ne1, 4, tid, nt, &r0, &r1);
    g4_matmat_slice(t->k, t->W, t->X_f32, t->X_q8k, t->X_q80, t->Y, r0, r1, t->B, t->y_stride);
}

/* Task 2: Fused Q + K + V projection (single dispatch!) */
typedef struct {
    const gemma4_kernels* k;
    const g4_layer*       L;
    const float*          X_f32;
    const g4_block_q8_K*  X_q8k;
    const g4_block_q8_0*  X_q80;
    float*                Q;
    float*                K;
    float*                V;
    int                   B;
    int                   q_dim;
    int                   kv_dim;
} g4_qkv_task;

static void g4_run_qkv_task(int tid, int nt, void* arg) {
    g4_qkv_task* t = (g4_qkv_task*)arg;
    const g4_layer* L = t->L;
    const int q_dim = t->q_dim;
    const int k_dim = L->has_kv ? t->kv_dim : 0;
    const int v_dim = (L->has_kv && L->has_v) ? t->kv_dim : 0;
    const int total = q_dim + k_dim + v_dim;

    int s0, s1;
    g4_split_rows(total, 4, tid, nt, &s0, &s1);

    /* Q range: [0, q_dim) */
    if (s0 < q_dim) {
        int qr0 = s0;
        int qr1 = s1 < q_dim ? s1 : q_dim;
        g4_matmat_slice(t->k, &L->attn_q, t->X_f32, t->X_q8k, t->X_q80, t->Q, qr0, qr1, t->B, q_dim);
    }
    /* K range: [q_dim, q_dim + k_dim) */
    if (k_dim > 0 && s1 > q_dim && s0 < q_dim + k_dim) {
        int kr0 = s0 > q_dim ? (s0 - q_dim) : 0;
        int kr1 = (s1 < q_dim + k_dim ? s1 : (q_dim + k_dim)) - q_dim;
        g4_matmat_slice(t->k, &L->attn_k, t->X_f32, t->X_q8k, t->X_q80, t->K, kr0, kr1, t->B, t->kv_dim);
    }
    /* V range: [q_dim + k_dim, total) */
    if (v_dim > 0 && s1 > q_dim + k_dim) {
        int vr0 = s0 > (q_dim + k_dim) ? (s0 - q_dim - k_dim) : 0;
        int vr1 = s1 - q_dim - k_dim;
        g4_matmat_slice(t->k, &L->attn_v, t->X_f32, t->X_q8k, t->X_q80, t->V, vr0, vr1, t->B, t->kv_dim);
    }
}

/* Task 3: Fused Gate + Up + GeGLU + Inline Q8_K/Q8_0 Quantization! */
typedef struct {
    const gemma4_kernels* k;
    const g4_layer*       L;
    const float*          X_f32;
    const g4_block_q8_K*  X_q8k;
    const g4_block_q8_0*  X_q80;
    float*                gate_buf;
    float*                up_buf;
    g4_block_q8_K*        out_q8k;
    g4_block_q8_0*        out_q80;
    int                   B;
    int                   n_ff;
    int                   quant_inline_q8k;
    int                   quant_inline_q80;
} g4_ffn_gu_task;

static void g4_run_ffn_gu_task(int tid, int nt, void* arg) {
    g4_ffn_gu_task* t = (g4_ffn_gu_task*)arg;
    const int align = t->quant_inline_q8k ? QK_K : (t->quant_inline_q80 ? QK8_0 : 4);
    int r0, r1;
    g4_split_rows(t->n_ff, align, tid, nt, &r0, &r1);
    if (r0 >= r1) return;

    g4_matmat_slice(t->k, &t->L->ffn_gate, t->X_f32, t->X_q8k, t->X_q80, t->gate_buf, r0, r1, t->B, t->n_ff);
    g4_matmat_slice(t->k, &t->L->ffn_up,   t->X_f32, t->X_q8k, t->X_q80, t->up_buf,   r0, r1, t->B, t->n_ff);

    for (int b = 0; b < t->B; ++b) {
        float* gb = t->gate_buf + (size_t)b * t->n_ff;
        const float* ub = t->up_buf + (size_t)b * t->n_ff;
        for (int j = r0; j < r1; ++j) {
            gb[j] = g4_gelu_tanh_scalar(gb[j]) * ub[j];
        }
        if (t->quant_inline_q8k) {
            t->k->quantize_q8_K(gb + r0, t->out_q8k + (size_t)b * (t->n_ff / QK_K) + (r0 / QK_K), r1 - r0);
        } else if (t->quant_inline_q80) {
            t->k->quantize_q8_0(gb + r0, t->out_q80 + (size_t)b * (t->n_ff / QK8_0) + (r0 / QK8_0), r1 - r0);
        }
    }
}

/* Task 4: Fused PLE model projection + per-layer RMSNorm + E_ple add */
typedef struct {
    const gemma4_ctx*     ctx;
    const float*          X_f32;
    const g4_block_q8_K*  X_q8k;
    const g4_block_q8_0*  X_q80;
    const float*          ple_tok; /* [B, n_layer, d_ple] */
    float*                ple_out; /* [B, n_layer, d_ple] */
    int                   B;
} g4_ple_proj_task;

static void g4_run_ple_proj_task(int tid, int nt, void* arg) {
    g4_ple_proj_task* t = (g4_ple_proj_task*)arg;
    const gemma4_ctx* ctx = t->ctx;
    const int d_ple   = ctx->n_embd_per_layer;
    const int n_layer = ctx->n_layer;
    const int stride  = n_layer * d_ple;

    /* Partition by whole layers so each thread finishes full RMSNorm + add per layer */
    int l0 = (n_layer * tid) / nt;
    int l1 = (n_layer * (tid + 1)) / nt;
    if (l0 >= l1) return;

    int r0 = l0 * d_ple;
    int r1 = l1 * d_ple;
    g4_matmat_slice(&ctx->k, &ctx->per_layer_model_proj, t->X_f32, t->X_q8k, t->X_q80, t->ple_out, r0, r1, t->B, stride);

    for (int b = 0; b < t->B; ++b) {
        for (int il = l0; il < l1; ++il) {
            float* p = t->ple_out + (size_t)b * stride + (size_t)il * d_ple;
            const float* e = t->ple_tok + (size_t)b * stride + (size_t)il * d_ple;
            ctx->k.rmsnorm(p, p, ctx->per_layer_proj_norm_scaled, d_ple, ctx->ple_proj_eps);
            ctx->k.vec_add(p, p, e, d_ple);
        }
    }
}

/* Task 5: Parallel Multi-Head Attention (for longer contexts) */
typedef struct {
    const gemma4_kernels* k;
    const float*          Q;        /* [n_head, head_dim] */
    const float*          K_cache;  /* [n_head_kv, kv_cap, head_dim] */
    const float*          V_cache;  /* [n_head_kv, kv_cap, head_dim] */
    float*                out;      /* [n_head, head_dim] */
    float*                scores;   /* [n_head, kv_cap] */
    int                   n_head;
    int                   n_head_kv;
    int                   head_dim;
    int                   kv_cap;
    int                   kv_len;
} g4_attn_task;

static void g4_attn_single_head(const g4_attn_task* t, int qh) {
    const int head_dim = t->head_dim;
    const int kv_len   = t->kv_len;
    const int kv_h     = qh / (t->n_head / t->n_head_kv);
    const float* q     = t->Q + (size_t)qh * head_dim;
    const float* kc    = t->K_cache + (size_t)kv_h * t->kv_cap * head_dim;
    const float* vc    = t->V_cache + (size_t)kv_h * t->kv_cap * head_dim;
    float* sc          = t->scores + (size_t)qh * t->kv_cap;
    float* oh          = t->out + (size_t)qh * head_dim;

    float max_s = -FLT_MAX;
    for (int p = 0; p < kv_len; ++p) {
        float s = t->k->dot_f32(q, kc + (size_t)p * head_dim, head_dim);
        sc[p] = s;
        if (s > max_s) max_s = s;
    }

    float sum_e = 0.0f;
    for (int p = 0; p < kv_len; ++p) {
        float w = expf(sc[p] - max_s);
        sc[p] = w;
        sum_e += w;
    }
    float inv_sum = 1.0f / sum_e;

    memset(oh, 0, (size_t)head_dim * sizeof(float));
    for (int p = 0; p < kv_len; ++p) {
        t->k->axpy_f32(oh, vc + (size_t)p * head_dim, sc[p] * inv_sum, head_dim);
    }
}

static void g4_run_attn_task(int tid, int nt, void* arg) {
    g4_attn_task* t = (g4_attn_task*)arg;
    for (int qh = tid; qh < t->n_head; qh += nt) {
        g4_attn_single_head(t, qh);
    }
}

/* Task 6: Parallel LM Head + Inline Softcapping + Optional Per-Thread Argmax */
typedef struct {
    const gemma4_kernels* k;
    const g4_matrix*      W;
    const float*          x_f32;
    const g4_block_q8_K*  x_q8k;
    const g4_block_q8_0*  x_q80;
    float*                logits;
    float                 softcap;
    int                   find_argmax;
    int32_t               best_idx[128];
    float                 best_val[128];
} g4_lmhead_task;

static void g4_run_lmhead_task(int tid, int nt, void* arg) {
    g4_lmhead_task* t = (g4_lmhead_task*)arg;
    int r0, r1;
    g4_split_rows(t->W->ne1, 4, tid, nt, &r0, &r1);
    if (r0 >= r1) {
        t->best_idx[tid] = 0;
        t->best_val[tid] = -FLT_MAX;
        return;
    }

    g4_matvec_slice(t->k, t->W, t->x_f32, t->x_q8k, t->x_q80, t->logits, r0, r1);

    const float cap = t->softcap;
    if (cap != 0.0f) {
        const float inv_cap = 1.0f / cap;
        for (int r = r0; r < r1; ++r) {
            t->logits[r] = cap * tanhf(t->logits[r] * inv_cap);
        }
    }

    if (t->find_argmax) {
        int32_t bi = r0;
        float   bv = t->logits[r0];
        for (int r = r0 + 1; r < r1; ++r) {
            if (t->logits[r] > bv) {
                bv = t->logits[r];
                bi = r;
            }
        }
        t->best_idx[tid] = bi;
        t->best_val[tid] = bv;
    }
}

/* =========================================================================
 * NeoX + Proportional RoPE Helper
 * ========================================================================= */

static void g4_apply_rope(
    float* vec,
    int n_head,
    int head_dim,
    int n_rot,
    int active_pairs,
    const float* inv_freq,
    int pos
) {
    const int half = n_rot / 2;
    const float fpos = (float)pos;
    /* Compute cos/sin once for all heads at this position */
    float cos_t[512];
    float sin_t[512];
    if (active_pairs > 512) active_pairs = 512;
    for (int k = 0; k < active_pairs; ++k) {
        float inv = inv_freq[k];
        if (inv == 0.0f) {
            cos_t[k] = 1.0f;
            sin_t[k] = 0.0f;
        } else {
            float theta = fpos * inv;
            cos_t[k] = cosf(theta);
            sin_t[k] = sinf(theta);
        }
    }
    for (int h = 0; h < n_head; ++h) {
        float* v = vec + (size_t)h * head_dim;
        for (int k = 0; k < active_pairs; ++k) {
            float c = cos_t[k];
            float s = sin_t[k];
            float x0 = v[k];
            float x1 = v[k + half];
            v[k]        = x0 * c - x1 * s;
            v[k + half] = x0 * s + x1 * c;
        }
    }
}

/* =========================================================================
 * Helper: Quantize batch X[B, dim] as required by matrix type(s)
 * ========================================================================= */

static void g4_prepare_x_quant(
    const gemma4_kernels* k,
    int need_q8k,
    int need_q80,
    const float* X,
    g4_block_q8_K* X_q8k,
    g4_block_q8_0* X_q80,
    int dim,
    int B
) {
    if (need_q8k) {
        int nb = dim / QK_K;
        for (int b = 0; b < B; ++b) {
            k->quantize_q8_K(X + (size_t)b * dim, X_q8k + (size_t)b * nb, dim);
        }
    }
    if (need_q80) {
        int nb = dim / QK8_0;
        for (int b = 0; b < B; ++b) {
            k->quantize_q8_0(X + (size_t)b * dim, X_q80 + (size_t)b * nb, dim);
        }
    }
}

/* =========================================================================
 * Create & Free Context
 * ========================================================================= */

GEMMA4_API gemma4_ctx* gemma4_create(
    const char* gguf_path,
    const gemma4_model_desc* desc,
    int32_t max_ctx,
    int32_t n_threads
) {
    g4_init_global_kernels();

    if (!gguf_path || !desc || !desc->layers || desc->n_layer <= 0 || desc->n_embd <= 0 || desc->n_vocab <= 0) {
        g4_set_error("Invalid arguments to gemma4_create");
        return NULL;
    }
    if (max_ctx <= 0) max_ctx = 4096;
    if (n_threads <= 0) n_threads = 4;

    gemma4_ctx* ctx = (gemma4_ctx*)calloc(1, sizeof(gemma4_ctx));
    if (!ctx) {
        g4_set_error("OOM allocating gemma4_ctx");
        return NULL;
    }
    ctx->k = g4_global_kernels;

    /* Memory-map the GGUF file read-only */
#if defined(_WIN32) || defined(_WIN64)
    ctx->hFile = CreateFileA(
        gguf_path, GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL
    );
    if (ctx->hFile == INVALID_HANDLE_VALUE) {
        g4_set_error("Failed to open GGUF file");
        free(ctx);
        return NULL;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(ctx->hFile, &fsz) || fsz.QuadPart <= 0) {
        g4_set_error("Failed to query GGUF file size");
        CloseHandle(ctx->hFile);
        free(ctx);
        return NULL;
    }
    ctx->mmap_size = (size_t)fsz.QuadPart;
    ctx->hMap = CreateFileMappingA(ctx->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!ctx->hMap) {
        g4_set_error("CreateFileMappingA failed");
        CloseHandle(ctx->hFile);
        free(ctx);
        return NULL;
    }
    ctx->mmap_base = (const uint8_t*)MapViewOfFile(ctx->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!ctx->mmap_base) {
        g4_set_error("MapViewOfFile failed");
        CloseHandle(ctx->hMap);
        CloseHandle(ctx->hFile);
        free(ctx);
        return NULL;
    }
#else
    ctx->fd = open(gguf_path, O_RDONLY);
    if (ctx->fd < 0) {
        g4_set_error("Failed to open GGUF file");
        free(ctx);
        return NULL;
    }
    struct stat st;
    if (fstat(ctx->fd, &st) != 0 || st.st_size <= 0) {
        g4_set_error("Failed to fstat GGUF file");
        close(ctx->fd);
        free(ctx);
        return NULL;
    }
    ctx->mmap_size = (size_t)st.st_size;
    void* p = mmap(NULL, ctx->mmap_size, PROT_READ, MAP_PRIVATE, ctx->fd, 0);
    if (p == MAP_FAILED) {
        g4_set_error("mmap failed");
        close(ctx->fd);
        free(ctx);
        return NULL;
    }
    ctx->mmap_base = (const uint8_t*)p;
#endif

    /* Copy hyperparameters */
    ctx->n_vocab               = desc->n_vocab;
    ctx->n_embd                = desc->n_embd;
    ctx->n_layer               = desc->n_layer;
    ctx->n_layer_kv_from_start = desc->n_layer_kv_from_start > 0 ? desc->n_layer_kv_from_start : desc->n_layer;
    ctx->n_embd_per_layer      = desc->n_embd_per_layer;
    ctx->n_swa                 = desc->n_swa > 0 ? desc->n_swa : 512;
    ctx->rope_dim_swa          = desc->rope_dim_swa;
    ctx->rope_dim_full         = desc->rope_dim_full;
    ctx->max_ctx               = max_ctx;

    ctx->rms_eps               = desc->rms_eps > 0.0f ? desc->rms_eps : 1e-6f;
    ctx->ple_proj_eps          = ctx->rms_eps * (float)ctx->n_embd;
    ctx->embd_scale            = sqrtf((float)ctx->n_embd);
    ctx->ple_tok_scale         = ctx->n_embd_per_layer > 0 ? (sqrtf((float)ctx->n_embd_per_layer) / sqrtf(2.0f)) : 0.0f;
    ctx->final_logit_softcapping = desc->final_logit_softcapping;

    /* Bind global tensors */
    if (g4_bind_matrix(ctx, &desc->token_embd, &ctx->token_embd, "token_embd") != 0) goto fail;
    if (g4_tensor_present(&desc->output_weight)) {
        if (g4_bind_matrix(ctx, &desc->output_weight, &ctx->output_weight, "output_weight") != 0) goto fail;
    } else {
        ctx->output_weight = ctx->token_embd;
    }
    ctx->output_norm = g4_load_1d_f32(ctx, &desc->output_norm, "output_norm");
    if (!ctx->output_norm) goto fail;

    if (ctx->n_embd_per_layer > 0) {
        if (g4_bind_matrix(ctx, &desc->per_layer_token_embd, &ctx->per_layer_token_embd, "per_layer_token_embd") != 0) goto fail;
        if (g4_bind_matrix(ctx, &desc->per_layer_model_proj, &ctx->per_layer_model_proj, "per_layer_model_proj") != 0) goto fail;
        ctx->per_layer_proj_norm_scaled = g4_load_1d_f32(ctx, &desc->per_layer_proj_norm, "per_layer_proj_norm");
        if (!ctx->per_layer_proj_norm_scaled) goto fail;
        float inv_sqrt2 = 1.0f / sqrtf(2.0f);
        for (int i = 0; i < ctx->n_embd_per_layer; ++i) {
            ctx->per_layer_proj_norm_scaled[i] *= inv_sqrt2;
        }
    }

    /* Precompute RoPE inverse frequency tables */
    {
        float freq_scale = desc->rope_freq_scale > 0.0f ? desc->rope_freq_scale : 1.0f;
        float base_swa   = desc->rope_freq_base_swa > 0.0f ? desc->rope_freq_base_swa : 10000.0f;
        float base_full  = desc->rope_freq_base > 0.0f ? desc->rope_freq_base : 1000000.0f;

        int half_swa = ctx->rope_dim_swa / 2;
        if (half_swa > 0) {
            ctx->inv_freq_swa = (float*)g4_aligned_alloc(64, (size_t)half_swa * sizeof(float));
            if (!ctx->inv_freq_swa) { g4_set_error("OOM inv_freq_swa"); goto fail; }
            for (int k = 0; k < half_swa; ++k) {
                ctx->inv_freq_swa[k] = (float)(1.0 / pow((double)base_swa, (2.0 * k) / (double)ctx->rope_dim_swa));
            }
            ctx->active_rot_swa = half_swa;
        }

        int half_full = ctx->rope_dim_full / 2;
        if (half_full > 0) {
            float* ff = g4_load_1d_f32(ctx, &desc->rope_freqs, "rope_freqs");
            ctx->inv_freq_full = (float*)g4_aligned_alloc(64, (size_t)half_full * sizeof(float));
            if (!ctx->inv_freq_full) { g4_aligned_free(ff); g4_set_error("OOM inv_freq_full"); goto fail; }
            int active = 0;
            for (int k = 0; k < half_full; ++k) {
                double ffk = ff ? (double)ff[k] : 1.0;
                if (ffk > 1e10) {
                    ctx->inv_freq_full[k] = 0.0f;
                } else {
                    ctx->inv_freq_full[k] = (float)((double)freq_scale / (ffk * pow((double)base_full, (2.0 * k) / (double)ctx->rope_dim_full)));
                    active = k + 1;
                }
            }
            ctx->active_rot_full = active;
            g4_aligned_free(ff);
        }
    }

    /* Bind per-layer tensors & allocate KV caches */
    ctx->layers = (g4_layer*)calloc((size_t)ctx->n_layer, sizeof(g4_layer));
    if (!ctx->layers) { g4_set_error("OOM layers"); goto fail; }

    for (int il = 0; il < ctx->n_layer; ++il) {
        const gemma4_layer_desc* ld = &desc->layers[il];
        g4_layer* L = &ctx->layers[il];

        L->is_swa    = ld->is_swa ? 1 : 0;
        L->n_ff      = ld->n_ff;
        L->head_dim  = ld->head_dim;
        L->n_head    = ld->n_head;
        L->n_head_kv = ld->n_head_kv;

        if (ld->kv_src >= 0) {
            L->has_kv = 0;
            L->kv_src = ld->kv_src;
        } else if (il < ctx->n_layer_kv_from_start) {
            L->has_kv = 1;
            L->kv_src = -1;
        } else {
            L->has_kv = 0;
            L->kv_src = ctx->n_layer_kv_from_start - (L->is_swa ? 2 : 1);
        }

        int q_dim  = L->n_head * L->head_dim;
        int kv_dim = L->n_head_kv * L->head_dim;
        if (L->n_ff > ctx->max_n_ff) ctx->max_n_ff = L->n_ff;
        if (q_dim   > ctx->max_q_dim) ctx->max_q_dim = q_dim;
        if (kv_dim  > ctx->max_kv_dim) ctx->max_kv_dim = kv_dim;
        if (L->n_head > ctx->max_n_head) ctx->max_n_head = L->n_head;

        L->attn_norm           = g4_load_1d_f32(ctx, &ld->attn_norm, "attn_norm");
        L->attn_q_norm         = g4_load_1d_f32(ctx, &ld->attn_q_norm, "attn_q_norm");
        L->post_attention_norm = g4_load_1d_f32(ctx, &ld->post_attention_norm, "post_attention_norm");
        L->ffn_norm            = g4_load_1d_f32(ctx, &ld->ffn_norm, "ffn_norm");
        L->post_ffw_norm       = g4_load_1d_f32(ctx, &ld->post_ffw_norm, "post_ffw_norm");
        if (!L->attn_norm || !L->attn_q_norm || !L->post_attention_norm || !L->ffn_norm || !L->post_ffw_norm) goto fail;

        if (g4_bind_matrix(ctx, &ld->attn_q,      &L->attn_q,      "attn_q")      != 0) goto fail;
        if (g4_bind_matrix(ctx, &ld->attn_output, &L->attn_output, "attn_output") != 0) goto fail;
        if (g4_bind_matrix(ctx, &ld->ffn_gate,    &L->ffn_gate,    "ffn_gate")    != 0) goto fail;
        if (g4_bind_matrix(ctx, &ld->ffn_up,      &L->ffn_up,      "ffn_up")      != 0) goto fail;
        if (g4_bind_matrix(ctx, &ld->ffn_down,    &L->ffn_down,    "ffn_down")    != 0) goto fail;

        if (L->has_kv) {
            L->attn_k_norm = g4_load_1d_f32(ctx, &ld->attn_k_norm, "attn_k_norm");
            if (!L->attn_k_norm) goto fail;
            if (g4_bind_matrix(ctx, &ld->attn_k, &L->attn_k, "attn_k") != 0) goto fail;
            if (g4_tensor_present(&ld->attn_v)) {
                L->has_v = 1;
                if (g4_bind_matrix(ctx, &ld->attn_v, &L->attn_v, "attn_v") != 0) goto fail;
            } else {
                L->has_v = 0; /* K = V sharing */
            }

            L->kv_cap = L->is_swa ? (ctx->n_swa < max_ctx ? ctx->n_swa : max_ctx) : max_ctx;
            size_t kv_elems = (size_t)L->n_head_kv * (size_t)L->kv_cap * (size_t)L->head_dim;
            L->k_cache = (float*)g4_aligned_alloc(64, kv_elems * sizeof(float));
            L->v_cache = (float*)g4_aligned_alloc(64, kv_elems * sizeof(float));
            if (!L->k_cache || !L->v_cache) { g4_set_error("OOM KV cache"); goto fail; }
            memset(L->k_cache, 0, kv_elems * sizeof(float));
            memset(L->v_cache, 0, kv_elems * sizeof(float));
        }

        if (ctx->n_embd_per_layer > 0) {
            if (g4_bind_matrix(ctx, &ld->inp_gate, &L->ple_inp_gate, "inp_gate") != 0) goto fail;
            if (g4_bind_matrix(ctx, &ld->proj,     &L->ple_proj,     "proj")     != 0) goto fail;
            L->ple_post_norm = g4_load_1d_f32(ctx, &ld->post_norm, "post_norm");
            if (!L->ple_post_norm) goto fail;
        }

        if (g4_tensor_present(&ld->layer_output_scale)) {
            float* s = g4_load_1d_f32(ctx, &ld->layer_output_scale, "layer_output_scale");
            if (!s) goto fail;
            L->has_out_scale = 1;
            L->out_scale = s[0];
            g4_aligned_free(s);
        } else {
            L->has_out_scale = 0;
            L->out_scale = 1.0f;
        }
    }

    /* Allocate workspace buffers */
    ctx->x_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    ctx->u_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    ctx->a_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    ctx->o_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    ctx->q_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_q_dim * sizeof(float));
    ctx->k_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_kv_dim * sizeof(float));
    ctx->v_buf        = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_kv_dim * sizeof(float));
    ctx->attn_out_buf = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_q_dim * sizeof(float));
    ctx->gate_buf     = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_n_ff * sizeof(float));
    ctx->up_buf       = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->max_n_ff * sizeof(float));
    ctx->ffn_out_buf  = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    ctx->scores_buf   = (float*)g4_aligned_alloc(64, (size_t)ctx->max_n_head * ctx->max_ctx * sizeof(float));
    ctx->logits_buf   = (float*)g4_aligned_alloc(64, (size_t)ctx->n_vocab * sizeof(float));

    if (ctx->n_embd_per_layer > 0) {
        size_t ple_sz = (size_t)G4_MAX_BATCH * ctx->n_layer * ctx->n_embd_per_layer;
        ctx->ple_buf     = (float*)g4_aligned_alloc(64, ple_sz * sizeof(float));
        ctx->ple_tok_buf = (float*)g4_aligned_alloc(64, ple_sz * sizeof(float));
        ctx->ple_g_buf   = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd_per_layer * sizeof(float));
        ctx->ple_p_buf   = (float*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * ctx->n_embd * sizeof(float));
    }

    int q8k_embd_nb = (ctx->n_embd + QK_K - 1) / QK_K;
    int q8k_qdim_nb = (ctx->max_q_dim + QK_K - 1) / QK_K;
    int q8k_ff_nb   = (ctx->max_n_ff + QK_K - 1) / QK_K;
    int max_dim     = ctx->max_n_ff > ctx->max_q_dim ? ctx->max_n_ff : ctx->max_q_dim;
    if (ctx->n_embd > max_dim) max_dim = ctx->n_embd;
    int q80_nb      = (max_dim + QK8_0 - 1) / QK8_0;

    ctx->q8k_embd = (g4_block_q8_K*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * q8k_embd_nb * sizeof(g4_block_q8_K));
    ctx->q8k_qdim = (g4_block_q8_K*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * q8k_qdim_nb * sizeof(g4_block_q8_K));
    ctx->q8k_ff   = (g4_block_q8_K*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * q8k_ff_nb * sizeof(g4_block_q8_K));
    ctx->q80_tmp  = (g4_block_q8_0*)g4_aligned_alloc(64, (size_t)G4_MAX_BATCH * q80_nb * sizeof(g4_block_q8_0));

    if (!ctx->x_buf || !ctx->u_buf || !ctx->a_buf || !ctx->o_buf || !ctx->q_buf ||
        !ctx->k_buf || !ctx->v_buf || !ctx->attn_out_buf || !ctx->gate_buf ||
        !ctx->up_buf || !ctx->ffn_out_buf || !ctx->scores_buf || !ctx->logits_buf ||
        !ctx->q8k_embd || !ctx->q8k_qdim || !ctx->q8k_ff || !ctx->q80_tmp) {
        g4_set_error("OOM allocating workspace buffers");
        goto fail;
    }

    ctx->pool = g4_pool_create(n_threads);
    if (!ctx->pool) {
        g4_set_error("Failed to create thread pool");
        goto fail;
    }

    return ctx;

fail:
    gemma4_free(ctx);
    return NULL;
}

GEMMA4_API void gemma4_free(gemma4_ctx* ctx) {
    if (!ctx) return;
    if (ctx->pool) g4_pool_destroy(ctx->pool);

    if (ctx->layers) {
        for (int il = 0; il < ctx->n_layer; ++il) {
            g4_layer* L = &ctx->layers[il];
            g4_aligned_free(L->attn_norm);
            g4_aligned_free(L->attn_q_norm);
            g4_aligned_free(L->attn_k_norm);
            g4_aligned_free(L->post_attention_norm);
            g4_aligned_free(L->ffn_norm);
            g4_aligned_free(L->post_ffw_norm);
            g4_aligned_free(L->ple_post_norm);
            g4_aligned_free(L->k_cache);
            g4_aligned_free(L->v_cache);
        }
        free(ctx->layers);
    }

    g4_aligned_free(ctx->output_norm);
    g4_aligned_free(ctx->per_layer_proj_norm_scaled);
    g4_aligned_free(ctx->inv_freq_swa);
    g4_aligned_free(ctx->inv_freq_full);

    g4_aligned_free(ctx->x_buf);
    g4_aligned_free(ctx->u_buf);
    g4_aligned_free(ctx->a_buf);
    g4_aligned_free(ctx->o_buf);
    g4_aligned_free(ctx->q_buf);
    g4_aligned_free(ctx->k_buf);
    g4_aligned_free(ctx->v_buf);
    g4_aligned_free(ctx->attn_out_buf);
    g4_aligned_free(ctx->gate_buf);
    g4_aligned_free(ctx->up_buf);
    g4_aligned_free(ctx->ffn_out_buf);
    g4_aligned_free(ctx->ple_buf);
    g4_aligned_free(ctx->ple_tok_buf);
    g4_aligned_free(ctx->ple_g_buf);
    g4_aligned_free(ctx->ple_p_buf);
    g4_aligned_free(ctx->scores_buf);
    g4_aligned_free(ctx->logits_buf);
    g4_aligned_free(ctx->q8k_embd);
    g4_aligned_free(ctx->q8k_qdim);
    g4_aligned_free(ctx->q8k_ff);
    g4_aligned_free(ctx->q80_tmp);

#if defined(_WIN32) || defined(_WIN64)
    if (ctx->mmap_base) UnmapViewOfFile(ctx->mmap_base);
    if (ctx->hMap)      CloseHandle(ctx->hMap);
    if (ctx->hFile && ctx->hFile != INVALID_HANDLE_VALUE) CloseHandle(ctx->hFile);
#else
    if (ctx->mmap_base) munmap((void*)ctx->mmap_base, ctx->mmap_size);
    if (ctx->fd >= 0)   close(ctx->fd);
#endif

    free(ctx);
}

GEMMA4_API void gemma4_reset_kv(gemma4_ctx* ctx) {
    /* Ring buffer / position-indexed KV cache requires no memset on reset;
     * callers simply pass pos_start = 0 for a new sequence. */
    (void)ctx;
}

/* =========================================================================
 * Core Forward Pass (Supports B=1 Decode & Batched Prefill + KV Pruning)
 * ========================================================================= */

static void g4_run_layer_batch(
    gemma4_ctx* ctx,
    int il,
    int B,
    int pos_start,
    const float* ple_for_chunk /* [B, n_layer, d_ple] or NULL */
) {
    const g4_layer* L = &ctx->layers[il];
    const int n_embd   = ctx->n_embd;
    const int head_dim = L->head_dim;
    const int n_head   = L->n_head;
    const int n_hkv    = L->n_head_kv;
    const int q_dim    = n_head * head_dim;
    const int kv_dim   = n_hkv * head_dim;
    const int n_ff     = L->n_ff;
    const float eps    = ctx->rms_eps;

    double t0 = g4_now_ms();

    /* 1. Pre-Attention RMSNorm */
    for (int b = 0; b < B; ++b) {
        ctx->k.rmsnorm(ctx->u_buf + (size_t)b * n_embd,
                       ctx->x_buf + (size_t)b * n_embd,
                       L->attn_norm, n_embd, eps);
    }

    /* 2. Fused Q + K + V projection */
    int need_q8k = g4_is_kquant(L->attn_q.type) ||
                   (L->has_kv && (g4_is_kquant(L->attn_k.type) || (L->has_v && g4_is_kquant(L->attn_v.type))));
    int need_q80 = g4_is_q80_quant(L->attn_q.type) ||
                   (L->has_kv && (g4_is_q80_quant(L->attn_k.type) || (L->has_v && g4_is_q80_quant(L->attn_v.type))));
    g4_prepare_x_quant(&ctx->k, need_q8k, need_q80, ctx->u_buf, ctx->q8k_embd, ctx->q80_tmp, n_embd, B);

    {
        g4_qkv_task task = {
            &ctx->k, L, ctx->u_buf, ctx->q8k_embd, ctx->q80_tmp,
            ctx->q_buf, ctx->k_buf, ctx->v_buf, B, q_dim, kv_dim
        };
        g4_pool_run(ctx->pool, g4_run_qkv_task, &task);
    }

    /* 3. Per-head Q/K/V norms, RoPE, KV Cache write, and Causal Attention */
    const g4_layer* kv_L = L->has_kv ? L : &ctx->layers[L->kv_src];
    const float* inv_freq = L->is_swa ? ctx->inv_freq_swa : ctx->inv_freq_full;
    const int    n_rot    = L->is_swa ? ctx->rope_dim_swa : ctx->rope_dim_full;
    const int    act_rot  = L->is_swa ? ctx->active_rot_swa : ctx->active_rot_full;

    for (int b = 0; b < B; ++b) {
        const int pos = pos_start + b;
        float* qb = ctx->q_buf + (size_t)b * q_dim;

        /* Q per-head RMSNorm + RoPE */
        for (int h = 0; h < n_head; ++h) {
            ctx->k.rmsnorm(qb + (size_t)h * head_dim, qb + (size_t)h * head_dim, L->attn_q_norm, head_dim, eps);
        }
        g4_apply_rope(qb, n_head, head_dim, n_rot, act_rot, inv_freq, pos);

        /* K & V norm, RoPE, and KV cache store (only if layer owns KV) */
        if (L->has_kv) {
            float* kb = ctx->k_buf + (size_t)b * kv_dim;
            float* vb = L->has_v ? (ctx->v_buf + (size_t)b * kv_dim) : (ctx->v_buf + (size_t)b * kv_dim);
            if (!L->has_v) {
                /* K = V sharing: copy RAW pre-norm, pre-RoPE K into V */
                memcpy(vb, kb, (size_t)kv_dim * sizeof(float));
            }
            for (int h = 0; h < n_hkv; ++h) {
                ctx->k.rmsnorm(kb + (size_t)h * head_dim, kb + (size_t)h * head_dim, L->attn_k_norm, head_dim, eps);
                ctx->k.rmsnorm_now(vb + (size_t)h * head_dim, vb + (size_t)h * head_dim, head_dim, eps);
            }
            g4_apply_rope(kb, n_hkv, head_dim, n_rot, act_rot, inv_freq, pos);

            /* Write into KV cache [n_head_kv, kv_cap, head_dim] */
            const int slot = L->is_swa ? (pos % L->kv_cap) : pos;
            for (int h = 0; h < n_hkv; ++h) {
                memcpy(L->k_cache + ((size_t)h * L->kv_cap + slot) * head_dim, kb + (size_t)h * head_dim, (size_t)head_dim * sizeof(float));
                memcpy(L->v_cache + ((size_t)h * L->kv_cap + slot) * head_dim, vb + (size_t)h * head_dim, (size_t)head_dim * sizeof(float));
            }
        }

        /* Attention over kv_L->k_cache / v_cache (scale = 1.0f!) */
        const int kv_len = L->is_swa ? ((pos + 1 < kv_L->kv_cap) ? (pos + 1) : kv_L->kv_cap) : (pos + 1);
        g4_attn_task at = {
            &ctx->k,
            qb,
            kv_L->k_cache,
            kv_L->v_cache,
            ctx->attn_out_buf + (size_t)b * q_dim,
            ctx->scores_buf,
            n_head, n_hkv, head_dim, kv_L->kv_cap, kv_len
        };
        if (kv_len > 64 && g4_pool_num_threads(ctx->pool) > 1) {
            g4_pool_run(ctx->pool, g4_run_attn_task, &at);
        } else {
            for (int qh = 0; qh < n_head; ++qh) g4_attn_single_head(&at, qh);
        }
    }

    /* 4. Output projection O = attn_output @ attn_out */
    g4_prepare_x_quant(&ctx->k, g4_is_kquant(L->attn_output.type), g4_is_q80_quant(L->attn_output.type),
                       ctx->attn_out_buf, ctx->q8k_qdim, ctx->q80_tmp, q_dim, B);
    {
        g4_mm_task task = { &ctx->k, &L->attn_output, ctx->attn_out_buf, ctx->q8k_qdim, ctx->q80_tmp, ctx->o_buf, B, n_embd };
        g4_pool_run(ctx->pool, g4_run_mm_task, &task);
    }

    /* 5. Post-Attention Norm + Residual: a = x + RMSNorm(O) * post_attention_norm */
    for (int b = 0; b < B; ++b) {
        float* ob = ctx->o_buf + (size_t)b * n_embd;
        float* ab = ctx->a_buf + (size_t)b * n_embd;
        const float* xb = ctx->x_buf + (size_t)b * n_embd;
        ctx->k.rmsnorm(ob, ob, L->post_attention_norm, n_embd, eps);
        ctx->k.vec_add(ab, xb, ob, n_embd);
    }

    double t1 = g4_now_ms();
    ctx->ms_attn += (t1 - t0);

    /* 6. Pre-FFN Norm */
    for (int b = 0; b < B; ++b) {
        ctx->k.rmsnorm(ctx->u_buf + (size_t)b * n_embd,
                       ctx->a_buf + (size_t)b * n_embd,
                       L->ffn_norm, n_embd, eps);
    }

    /* 7. Fused Gate + Up + GeGLU + Inline Activation Quantization for ffn_down */
    need_q8k = g4_is_kquant(L->ffn_gate.type) || g4_is_kquant(L->ffn_up.type);
    need_q80 = g4_is_q80_quant(L->ffn_gate.type) || g4_is_q80_quant(L->ffn_up.type);
    g4_prepare_x_quant(&ctx->k, need_q8k, need_q80, ctx->u_buf, ctx->q8k_embd, ctx->q80_tmp, n_embd, B);

    const int down_q8k = g4_is_kquant(L->ffn_down.type);
    const int down_q80 = g4_is_q80_quant(L->ffn_down.type);
    const int can_inline_q8k = down_q8k && ((n_ff % QK_K) == 0);
    const int can_inline_q80 = down_q80 && ((n_ff % QK8_0) == 0);

    {
        g4_ffn_gu_task task = {
            &ctx->k, L, ctx->u_buf, ctx->q8k_embd, ctx->q80_tmp,
            ctx->gate_buf, ctx->up_buf, ctx->q8k_ff, ctx->q80_tmp,
            B, n_ff, can_inline_q8k, can_inline_q80
        };
        g4_pool_run(ctx->pool, g4_run_ffn_gu_task, &task);
    }

    if ((down_q8k && !can_inline_q8k) || (down_q80 && !can_inline_q80)) {
        g4_prepare_x_quant(&ctx->k, down_q8k, down_q80, ctx->gate_buf, ctx->q8k_ff, ctx->q80_tmp, n_ff, B);
    }

    /* 8. FFN Down: f = ffn_down @ hidden */
    {
        g4_mm_task task = { &ctx->k, &L->ffn_down, ctx->gate_buf, ctx->q8k_ff, ctx->q80_tmp, ctx->ffn_out_buf, B, n_embd };
        g4_pool_run(ctx->pool, g4_run_mm_task, &task);
    }

    /* 9. Post-FFN Norm + Residual: x = a + RMSNorm(f) * post_ffw_norm */
    for (int b = 0; b < B; ++b) {
        float* fb = ctx->ffn_out_buf + (size_t)b * n_embd;
        float* xb = ctx->x_buf + (size_t)b * n_embd;
        const float* ab = ctx->a_buf + (size_t)b * n_embd;
        ctx->k.rmsnorm(fb, fb, L->post_ffw_norm, n_embd, eps);
        ctx->k.vec_add(xb, ab, fb, n_embd);
    }

    double t2 = g4_now_ms();
    ctx->ms_ffn += (t2 - t1);

    /* 10. Per-Layer Embedding (PLE) Residual Injection */
    if (ctx->n_embd_per_layer > 0 && ple_for_chunk) {
        const int d_ple = ctx->n_embd_per_layer;
        const int ple_stride = ctx->n_layer * d_ple;

        g4_prepare_x_quant(&ctx->k, g4_is_kquant(L->ple_inp_gate.type), g4_is_q80_quant(L->ple_inp_gate.type),
                           ctx->x_buf, ctx->q8k_embd, ctx->q80_tmp, n_embd, B);
        {
            g4_mm_task task = { &ctx->k, &L->ple_inp_gate, ctx->x_buf, ctx->q8k_embd, ctx->q80_tmp, ctx->ple_g_buf, B, d_ple };
            g4_pool_run(ctx->pool, g4_run_mm_task, &task);
        }

        for (int b = 0; b < B; ++b) {
            float* gb = ctx->ple_g_buf + (size_t)b * d_ple;
            const float* pb = ple_for_chunk + (size_t)b * ple_stride + (size_t)il * d_ple;
            for (int j = 0; j < d_ple; ++j) {
                gb[j] = g4_gelu_tanh_scalar(gb[j]) * pb[j];
            }
        }

        g4_prepare_x_quant(&ctx->k, g4_is_kquant(L->ple_proj.type), g4_is_q80_quant(L->ple_proj.type),
                           ctx->ple_g_buf, ctx->q8k_embd, ctx->q80_tmp, d_ple, B);
        {
            g4_mm_task task = { &ctx->k, &L->ple_proj, ctx->ple_g_buf, ctx->q8k_embd, ctx->q80_tmp, ctx->ple_p_buf, B, n_embd };
            g4_pool_run(ctx->pool, g4_run_mm_task, &task);
        }

        for (int b = 0; b < B; ++b) {
            float* pb = ctx->ple_p_buf + (size_t)b * n_embd;
            float* xb = ctx->x_buf + (size_t)b * n_embd;
            ctx->k.rmsnorm(pb, pb, L->ple_post_norm, n_embd, eps);
            ctx->k.vec_add(xb, xb, pb, n_embd);
        }
    }

    /* 11. Layer Output Scale */
    if (L->has_out_scale) {
        const float sc = L->out_scale;
        for (int b = 0; b < B; ++b) {
            float* xb = ctx->x_buf + (size_t)b * n_embd;
            ctx->k.vec_scale(xb, xb, sc, n_embd);
        }
    }

    double t3 = g4_now_ms();
    ctx->ms_ple += (t3 - t2);
}

static int32_t g4_forward_impl(
    gemma4_ctx* ctx,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t compute_logits,
    float* out_logits,
    int32_t* out_argmax
) {
    if (!ctx || !tokens || n_tokens <= 0 || pos_start < 0) {
        g4_set_error("Invalid arguments to gemma4_forward");
        return -1;
    }
    if (pos_start + n_tokens > ctx->max_ctx) {
        g4_set_error("Sequence length exceeds max_ctx");
        return -2;
    }

    ctx->ms_attn = 0.0;
    ctx->ms_ffn = 0.0;
    ctx->ms_ple = 0.0;
    ctx->ms_lm_head = 0.0;

    const int n_embd = ctx->n_embd;
    const int d_ple  = ctx->n_embd_per_layer;
    const int n_kv_layers = ctx->n_layer_kv_from_start;

    /* Process tokens in chunks of up to G4_MAX_BATCH */
    int offset = 0;
    while (offset < n_tokens) {
        const int B = (n_tokens - offset) > G4_MAX_BATCH ? G4_MAX_BATCH : (n_tokens - offset);
        const int is_last_chunk = (offset + B == n_tokens);
        const int chunk_pos = pos_start + offset;

        double t_ple0 = g4_now_ms();

        /* Token Embeddings: h = dequant(token_embd[tok]) * sqrt(n_embd) */
        for (int b = 0; b < B; ++b) {
            int32_t tok = tokens[offset + b];
            if (tok < 0 || tok >= ctx->n_vocab) tok = 0;
            const uint8_t* row = (const uint8_t*)ctx->token_embd.data + (size_t)tok * ctx->token_embd.row_bytes;
            float* xb = ctx->x_buf + (size_t)b * n_embd;
            g4_dequantize_row(ctx->token_embd.type, row, xb, n_embd);
            ctx->k.vec_scale(xb, xb, ctx->embd_scale, n_embd);
        }

        /* Per-Layer Embeddings (PLE) */
        if (d_ple > 0) {
            const int ple_row_dim = ctx->n_layer * d_ple;
            for (int b = 0; b < B; ++b) {
                int32_t tok = tokens[offset + b];
                if (tok < 0 || tok >= ctx->n_vocab) tok = 0;
                const uint8_t* row = (const uint8_t*)ctx->per_layer_token_embd.data + (size_t)tok * ctx->per_layer_token_embd.row_bytes;
                float* eb = ctx->ple_tok_buf + (size_t)b * ple_row_dim;
                g4_dequantize_row(ctx->per_layer_token_embd.type, row, eb, ple_row_dim);
                ctx->k.vec_scale(eb, eb, ctx->ple_tok_scale, ple_row_dim);
            }

            g4_prepare_x_quant(&ctx->k, g4_is_kquant(ctx->per_layer_model_proj.type),
                               g4_is_q80_quant(ctx->per_layer_model_proj.type),
                               ctx->x_buf, ctx->q8k_embd, ctx->q80_tmp, n_embd, B);
            {
                g4_ple_proj_task task = {
                    ctx, ctx->x_buf, ctx->q8k_embd, ctx->q80_tmp,
                    ctx->ple_tok_buf, ctx->ple_buf, B
                };
                g4_pool_run(ctx->pool, g4_run_ple_proj_task, &task);
            }
        }

        ctx->ms_ple += (g4_now_ms() - t_ple0);

        /* Layers 0 .. n_layer_kv_from_start - 1 (own KV caches: process all B tokens) */
        for (int il = 0; il < n_kv_layers; ++il) {
            g4_run_layer_batch(ctx, il, B, chunk_pos, d_ple > 0 ? ctx->ple_buf : NULL);
        }

        /* Layers n_layer_kv_from_start .. n_layer - 1 (KV-shared layers!):
         * Never write to KV cache, so ONLY run on the LAST token of the LAST chunk
         * (and only if logits are requested!).
         */
        if (is_last_chunk && compute_logits && n_kv_layers < ctx->n_layer) {
            const int last_b   = B - 1;
            const int last_pos = chunk_pos + last_b;
            if (last_b > 0) {
                memcpy(ctx->x_buf, ctx->x_buf + (size_t)last_b * n_embd, (size_t)n_embd * sizeof(float));
            }
            const float* last_ple = (d_ple > 0) ? (ctx->ple_buf + (size_t)last_b * ctx->n_layer * d_ple) : NULL;
            for (int il = n_kv_layers; il < ctx->n_layer; ++il) {
                g4_run_layer_batch(ctx, il, 1, last_pos, last_ple);
            }
        } else if (is_last_chunk && compute_logits && B > 1) {
            /* No KV-shared layers: move last token hidden state to x_buf[0] */
            memcpy(ctx->x_buf, ctx->x_buf + (size_t)(B - 1) * n_embd, (size_t)n_embd * sizeof(float));
        }

        offset += B;
    }

    /* Final Output Norm + LM Head */
    if (compute_logits) {
        double t_lm0 = g4_now_ms();
        float* logits_dst = out_logits ? out_logits : ctx->logits_buf;

        ctx->k.rmsnorm(ctx->u_buf, ctx->x_buf, ctx->output_norm, n_embd, ctx->rms_eps);
        g4_prepare_x_quant(&ctx->k, g4_is_kquant(ctx->output_weight.type),
                           g4_is_q80_quant(ctx->output_weight.type),
                           ctx->u_buf, ctx->q8k_embd, ctx->q80_tmp, n_embd, 1);

        g4_lmhead_task task;
        task.k           = &ctx->k;
        task.W           = &ctx->output_weight;
        task.x_f32       = ctx->u_buf;
        task.x_q8k       = ctx->q8k_embd;
        task.x_q80       = ctx->q80_tmp;
        task.logits      = logits_dst;
        task.softcap     = ctx->final_logit_softcapping;
        task.find_argmax = (out_argmax != NULL) ? 1 : 0;

        g4_pool_run(ctx->pool, g4_run_lmhead_task, &task);

        if (out_argmax) {
            int nt = g4_pool_num_threads(ctx->pool);
            int32_t bi = task.best_idx[0];
            float   bv = task.best_val[0];
            for (int t = 1; t < nt; ++t) {
                if (task.best_val[t] > bv) {
                    bv = task.best_val[t];
                    bi = task.best_idx[t];
                }
            }
            *out_argmax = bi;
        }

        ctx->ms_lm_head = g4_now_ms() - t_lm0;
    }

    return 0;
}

GEMMA4_API int32_t gemma4_forward(
    gemma4_ctx* ctx,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t compute_logits,
    float* out_logits
) {
    return g4_forward_impl(ctx, tokens, n_tokens, pos_start, compute_logits, out_logits, NULL);
}

GEMMA4_API int32_t gemma4_forward_argmax(
    gemma4_ctx* ctx,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t pos_start
) {
    int32_t argmax = -1;
    if (g4_forward_impl(ctx, tokens, n_tokens, pos_start, 1, NULL, &argmax) != 0) {
        return -1;
    }
    return argmax;
}

GEMMA4_API int32_t gemma4_get_last_timing(
    gemma4_ctx* ctx,
    double* ms_attn,
    double* ms_ffn,
    double* ms_ple,
    double* ms_lm_head
) {
    if (!ctx) return -1;
    if (ms_attn)    *ms_attn    = ctx->ms_attn;
    if (ms_ffn)     *ms_ffn     = ctx->ms_ffn;
    if (ms_ple)     *ms_ple     = ctx->ms_ple;
    if (ms_lm_head) *ms_lm_head = ctx->ms_lm_head;
    return 0;
}
