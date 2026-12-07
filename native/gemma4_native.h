#ifndef GEMMA4_NATIVE_H
#define GEMMA4_NATIVE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(_WIN64)
  #ifdef GEMMA4_BUILDING_DLL
    #define GEMMA4_API __declspec(dllexport)
  #else
    #define GEMMA4_API __declspec(dllimport)
  #endif
#else
  #define GEMMA4_API __attribute__((visibility("default")))
#endif

/* Supported GGML / GGUF tensor types */
enum gemma4_ggml_type {
    GEMMA4_TYPE_NONE = -1,
    GEMMA4_TYPE_F32  = 0,
    GEMMA4_TYPE_F16  = 1,
    GEMMA4_TYPE_Q4_0 = 2,
    GEMMA4_TYPE_Q8_0 = 8,
    GEMMA4_TYPE_Q4_K = 12,
    GEMMA4_TYPE_Q5_K = 13,
    GEMMA4_TYPE_Q6_K = 14,
    GEMMA4_TYPE_BF16 = 30
};

/* Descriptor for a single tensor in the GGUF file */
typedef struct gemma4_tensor_desc {
    uint64_t offset; /* Absolute byte offset in GGUF file, or UINT64_MAX if absent */
    int32_t  type;   /* gemma4_ggml_type, or -1 if absent */
    int32_t  ne0;    /* Inner dimension (columns / contiguous) */
    int32_t  ne1;    /* Outer dimension (rows), 1 for 1D tensors */
    int32_t  _pad;
} gemma4_tensor_desc;

/* Descriptor for a single Gemma 4 transformer block */
typedef struct gemma4_layer_desc {
    int32_t is_swa;    /* 1 = sliding window attention, 0 = full global attention */
    int32_t n_ff;      /* FFN intermediate width (may vary per layer, e.g. 6144 vs 12288) */
    int32_t head_dim;  /* Head dimension (256 for SWA, 512 for Full on E2B/E4B) */
    int32_t n_head;    /* Number of query heads */
    int32_t n_head_kv; /* Number of KV heads */
    int32_t kv_src;    /* -1 if layer owns KV cache, else source layer index to share from */
    int32_t _pad0;
    int32_t _pad1;

    gemma4_tensor_desc attn_norm;
    gemma4_tensor_desc attn_q;
    gemma4_tensor_desc attn_k;              /* Optional if kv_src >= 0 */
    gemma4_tensor_desc attn_v;              /* Optional if kv_src >= 0 or K=V sharing */
    gemma4_tensor_desc attn_output;
    gemma4_tensor_desc attn_q_norm;
    gemma4_tensor_desc attn_k_norm;         /* Optional if kv_src >= 0 */
    gemma4_tensor_desc post_attention_norm;

    gemma4_tensor_desc ffn_norm;
    gemma4_tensor_desc ffn_gate;
    gemma4_tensor_desc ffn_up;
    gemma4_tensor_desc ffn_down;
    gemma4_tensor_desc post_ffw_norm;

    gemma4_tensor_desc inp_gate;            /* PLE: [n_embd, n_embd_per_layer] */
    gemma4_tensor_desc proj;                /* PLE: [n_embd_per_layer, n_embd] */
    gemma4_tensor_desc post_norm;           /* PLE: [n_embd] */

    gemma4_tensor_desc layer_output_scale;  /* Optional scalar [1] */
} gemma4_layer_desc;

/* Top-level Gemma 4 model descriptor passed from Python GGUF parser */
typedef struct gemma4_model_desc {
    int32_t n_vocab;
    int32_t n_embd;
    int32_t n_layer;
    int32_t n_layer_kv_from_start; /* Layers [0 .. this-1] own KV caches (0 => n_layer) */
    int32_t n_embd_per_layer;      /* d_ple (0 if no PLE) */
    int32_t n_swa;                 /* Sliding window length (e.g. 512) */
    int32_t rope_dim_swa;          /* NeoX RoPE rotary dim for SWA layers */
    int32_t rope_dim_full;         /* NeoX RoPE rotary dim for Full layers */

    float   rms_eps;
    float   rope_freq_base;
    float   rope_freq_base_swa;
    float   rope_freq_scale;       /* 1.0f if <= 0 */
    float   final_logit_softcapping; /* 0.0f if disabled */
    int32_t ple_exact;               /* 0 = fast Q8_0 PLE compression, 1 = exact F32/BF16 PLE */

    gemma4_tensor_desc token_embd;
    gemma4_tensor_desc output_norm;
    gemma4_tensor_desc output_weight;        /* Optional: tied to token_embd if absent */
    gemma4_tensor_desc rope_freqs;           /* Optional: [rope_dim_full/2] F32 */

    gemma4_tensor_desc per_layer_token_embd; /* Optional if n_embd_per_layer == 0 */
    gemma4_tensor_desc per_layer_model_proj; /* Optional if n_embd_per_layer == 0 */
    gemma4_tensor_desc per_layer_proj_norm;  /* Optional if n_embd_per_layer == 0 */

    const gemma4_layer_desc* layers;         /* Pointer to array of n_layer structs */
} gemma4_model_desc;

/* Opaque engine context */
typedef struct gemma4_ctx gemma4_ctx;

/* Returns detected ISA tier: "AVX512_VNNI", "AVX512", "AVX2", or "SCALAR" */
GEMMA4_API const char* gemma4_cpu_caps(void);

/* Create an inference context by memory-mapping gguf_path.
 * Returns NULL on error (call gemma4_last_error() for details).
 */
GEMMA4_API gemma4_ctx* gemma4_create(
    const char* gguf_path,
    const gemma4_model_desc* desc,
    int32_t max_ctx,
    int32_t n_threads
);

/* Free all resources and unmap file */
GEMMA4_API void gemma4_free(gemma4_ctx* ctx);

/* Reset KV cache state (zero-cost) */
GEMMA4_API void gemma4_reset_kv(gemma4_ctx* ctx);

/* Run forward pass for n_tokens starting at pos_start.
 * If compute_logits != 0 and out_logits != NULL, writes n_vocab floats
 * for the LAST token (tokens[n_tokens - 1]) into out_logits.
 * Returns 0 on success, non-zero on error.
 */
GEMMA4_API int32_t gemma4_forward(
    gemma4_ctx* ctx,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t compute_logits,
    float* out_logits
);

/* Convenience helper: runs forward pass and returns argmax token id directly
 * (avoids copying 1 MB logits back to Python during greedy decoding).
 * Returns -1 on error.
 */
GEMMA4_API int32_t gemma4_forward_argmax(
    gemma4_ctx* ctx,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t pos_start
);

/* Built-in micro-profiler: returns last gemma4_forward() timing breakdown in ms */
GEMMA4_API int32_t gemma4_get_last_timing(
    gemma4_ctx* ctx,
    double* ms_attn,
    double* ms_ffn,
    double* ms_ple,
    double* ms_lm_head
);

/* Returns last error string (thread-local / static buffer) */
GEMMA4_API const char* gemma4_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA4_NATIVE_H */
