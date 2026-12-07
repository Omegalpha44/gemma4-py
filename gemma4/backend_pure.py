"""100% Pure-Python Gemma 4 CPU inference backend.

Uses ONLY the Python 3.9+ standard library (`array`, `dataclasses`, `math`,
`operator`, `typing`) with ZERO third-party dependencies and ZERO native
`.dll`/`.pyd`/`.so` binaries. Designed to run cleanly even in strictly
air-gapped WDAC/AppLocker environments.

Implements the exact Gemma 4 (E2B / E4B / 26B-A4B / 31B) architecture matching
`llama.cpp` `src/models/gemma4.cpp`:
- Token embeddings scaled by `sqrt(n_embd)`
- Per-Layer Embeddings (PLE) with `per_layer_token_embd`,
  `per_layer_model_proj`, and `per_layer_proj_norm`
- Hybrid Sliding-Window Attention (SWA) + Full Global Attention
- Per-head weighted Q/K RMSNorm (direct weight, no `+1` shift)
- Per-head weightless V RMSNorm (no weight multiplier, no RoPE)
- K=V sharing (when `attn_v.weight` is absent, V uses raw pre-norm K)
- Cross-layer KV cache sharing (`n_kv_shared_layers`) with prefill pruning
- NeoX RoPE with per-layer base/scale and `rope_freqs.weight` (skipping
  rotation when `ff[k] > 1e10`)
- Attention scale = `1.0` (no `1/sqrt(head_dim)` scaling, no attention logit
  softcapping)
- GeGLU FFN with tanh-approximated GELU
- Optional per-layer `layer_output_scale`
- Final RMSNorm, tied or untied LM head, and `final_logit_softcapping`
"""

from __future__ import annotations

import array
import math
import operator
from dataclasses import dataclass
from typing import Optional, Sequence

from gemma4.config import Gemma4Config
from gemma4.gguf import GGUFFile

_MUL = operator.mul
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_ROPE_SKIP_THRESHOLD = 1e10

# (tensor_name, row_start, n_rows)
_ProjSpec = tuple[str, int, int]


def _gelu_tanh(x: float) -> float:
    """Tanh-approximated GELU activation (`ggml_gelu` / PyTorch `gelu_pytorch_tanh`)."""
    return 0.5 * x * (1.0 + math.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def _rms_norm_weighted(
    x: list[float],
    w: list[float],
    eps: float,
) -> list[float]:
    """Weighted RMSNorm with direct weights (NO `+1` shift)."""
    n = len(x)
    ss = sum(map(_MUL, x, x))
    inv_rms = 1.0 / math.sqrt(ss / n + eps)
    return [xi * inv_rms * wi for xi, wi in zip(x, w)]


def _rms_norm_unweighted(x: list[float], eps: float) -> list[float]:
    """Weightless RMSNorm (used for V heads in Gemma 4)."""
    n = len(x)
    ss = sum(map(_MUL, x, x))
    inv_rms = 1.0 / math.sqrt(ss / n + eps)
    return [xi * inv_rms for xi in x]


def _apply_rope_neox_inplace(
    head: list[float],
    rot: list[tuple[int, float, float]],
    half: int,
) -> None:
    """Apply NeoX rotary embedding in-place to a single head vector."""
    for k, c, s in rot:
        kh = k + half
        x0 = head[k]
        x1 = head[kh]
        head[k] = x0 * c - x1 * s
        head[kh] = x0 * s + x1 * c


@dataclass(frozen=True)
class _LayerMeta:
    """Pre-resolved metadata and cached 1D weights for a single transformer block."""

    index: int
    is_swa: bool
    has_kv: bool
    kv_src: int
    head_dim: int
    n_head: int
    n_head_kv: int
    n_head_per_kv: int
    n_ff: int
    rope_half: int
    rope_active_pairs: tuple[tuple[int, float], ...]

    # Cached 1D F32 weights as list[float]
    attn_norm: list[float]
    attn_q_norm: Optional[list[float]]
    attn_k_norm: Optional[list[float]]
    post_attention_norm: list[float]
    ffn_norm: list[float]
    post_ffw_norm: list[float]
    post_norm: Optional[list[float]]
    layer_output_scale: Optional[float]

    # 2D projection specs (streamed row-by-row via gguf.dequantize_f32)
    q_proj: _ProjSpec
    k_proj: Optional[_ProjSpec]
    v_proj: Optional[_ProjSpec]  # None on K=V layers or KV-shared layers
    o_proj: _ProjSpec
    ffn_gate: _ProjSpec
    ffn_up: _ProjSpec
    ffn_down: _ProjSpec
    inp_gate: Optional[_ProjSpec]
    ple_proj: Optional[_ProjSpec]


class PurePythonBackend:
    """Zero-dependency pure-Python inference backend for Gemma 4 GGUF models."""

    def __init__(
        self,
        gguf: GGUFFile,
        config: Gemma4Config,
        max_ctx: int = 2048,
    ) -> None:
        if max_ctx <= 0:
            raise ValueError(f"max_ctx must be positive, got {max_ctx}")

        self._gguf: GGUFFile = gguf
        self._config: Gemma4Config = config
        self._max_ctx: int = max_ctx
        self._closed: bool = False

        tensors = gguf.tensors
        n_embd = config.n_embd
        n_layer = config.n_layer
        d_ple = config.n_embd_per_layer

        if "token_embd.weight" not in tensors:
            raise KeyError("Missing required tensor 'token_embd.weight'")
        if "output_norm.weight" not in tensors:
            raise KeyError("Missing required tensor 'output_norm.weight'")

        self._embd_scale: float = math.sqrt(n_embd)
        self._output_norm: list[float] = self._load_1d("output_norm.weight")
        self._lm_head_name: str = (
            "output.weight" if "output.weight" in tensors else "token_embd.weight"
        )
        self._rope_freqs: Optional[list[float]] = (
            self._load_1d("rope_freqs.weight")
            if "rope_freqs.weight" in tensors
            else None
        )

        # Per-Layer Embeddings (PLE)
        self._has_ple: bool = d_ple > 0
        self._ple_tok_scale: float = math.sqrt(d_ple) * _INV_SQRT_2 if d_ple > 0 else 0.0
        self._ple_proj_eps: float = config.rms_eps * n_embd
        self._ple_proj_norm_scaled: Optional[list[float]] = None
        if self._has_ple:
            for req in (
                "per_layer_token_embd.weight",
                "per_layer_model_proj.weight",
                "per_layer_proj_norm.weight",
            ):
                if req not in tensors:
                    raise KeyError(
                        f"Model configures n_embd_per_layer={d_ple} but tensor {req!r} is missing"
                    )
            raw_proj_norm = self._load_1d("per_layer_proj_norm.weight")
            self._ple_proj_norm_scaled = [w * _INV_SQRT_2 for w in raw_proj_norm]

        # Resolve per-layer metadata, cached 1D weights, and RoPE frequencies
        self._layers: list[_LayerMeta] = [
            self._init_layer(il) for il in range(n_layer)
        ]

        # KV cache: only layers with has_kv(il) own a cache.
        # Indexed as self._kv_k[il][kv_head][slot] -> Optional[list[float]]
        self._kv_cap: dict[int, int] = {}
        self._kv_k: dict[int, list[list[Optional[list[float]]]]] = {}
        self._kv_v: dict[int, list[list[Optional[list[float]]]]] = {}
        for il in range(n_layer):
            if config.has_kv(il):
                cap = min(config.n_swa, max_ctx) if config.is_swa[il] else max_ctx
                self._kv_cap[il] = cap
        self.reset_kv()

    @property
    def name(self) -> str:
        """Human-readable backend identifier."""
        return "pure-python"

    @property
    def max_ctx(self) -> int:
        """Maximum sequence length supported by this backend instance."""
        return self._max_ctx

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PurePythonBackend has been closed")

    def _load_1d(self, tensor_name: str) -> list[float]:
        """Dequantize a small 1D tensor and cache it as a Python list[float]."""
        return self._gguf.dequantize_f32(tensor_name).tolist()

    def _init_layer(self, il: int) -> _LayerMeta:
        cfg = self._config
        tensors = self._gguf.tensors
        prefix = f"blk.{il}."

        is_swa = cfg.is_swa[il]
        has_kv = cfg.has_kv(il)
        kv_src = cfg.kv_source(il)
        head_dim = cfg.head_dim(il)
        n_head = cfg.n_head[il]
        n_head_kv = cfg.n_head_kv[il]
        n_ff = cfg.n_ff[il]

        if n_head % n_head_kv != 0:
            raise ValueError(
                f"Layer {il}: n_head={n_head} is not divisible by n_head_kv={n_head_kv}"
            )
        n_head_per_kv = n_head // n_head_kv

        if not has_kv:
            if not (0 <= kv_src < cfg.n_layer_kv_from_start):
                raise ValueError(
                    f"Layer {il}: invalid kv_source={kv_src} for "
                    f"n_layer_kv_from_start={cfg.n_layer_kv_from_start}"
                )
            if cfg.head_dim(kv_src) != head_dim or cfg.n_head_kv[kv_src] != n_head_kv:
                raise ValueError(
                    f"Layer {il} KV sharing mismatch with source layer {kv_src}"
                )

        # Precompute active NeoX RoPE frequency pairs for this layer
        n_rot = cfg.rope_dim(il)
        rope_half = n_rot // 2
        rope_base = cfg.rope_base(il)
        rope_scale = cfg.rope_scale(il)
        ff = None if is_swa else self._rope_freqs
        active_pairs: list[tuple[int, float]] = []
        for k in range(rope_half):
            factor = ff[k] if (ff is not None and k < len(ff)) else 1.0
            if factor > _ROPE_SKIP_THRESHOLD:
                continue
            inv_freq = rope_scale / (factor * (rope_base ** (2.0 * k / n_rot)))
            active_pairs.append((k, inv_freq))

        # Q / K / V projection resolution (supports separate attn_q/k/v or fused attn_qkv)
        q_dim = n_head * head_dim
        kv_dim = n_head_kv * head_dim
        q_name = prefix + "attn_q.weight"
        k_name = prefix + "attn_k.weight"
        v_name = prefix + "attn_v.weight"
        qkv_name = prefix + "attn_qkv.weight"

        k_proj: Optional[_ProjSpec] = None
        v_proj: Optional[_ProjSpec] = None

        if q_name in tensors:
            q_proj: _ProjSpec = (q_name, 0, q_dim)
            if has_kv:
                if k_name not in tensors:
                    raise KeyError(f"Missing required tensor {k_name!r}")
                k_proj = (k_name, 0, kv_dim)
                if v_name in tensors:
                    v_proj = (v_name, 0, kv_dim)
                # else: v_proj remains None -> K=V sharing (V uses raw pre-norm K)
        elif qkv_name in tensors:
            qkv_rows = tensors[qkv_name].n_rows
            q_proj = (qkv_name, 0, q_dim)
            if has_kv:
                if qkv_rows < q_dim + kv_dim:
                    raise ValueError(
                        f"Fused tensor {qkv_name!r} has {qkv_rows} rows, "
                        f"expected at least {q_dim + kv_dim}"
                    )
                k_proj = (qkv_name, q_dim, kv_dim)
                if qkv_rows >= q_dim + 2 * kv_dim:
                    v_proj = (qkv_name, q_dim + kv_dim, kv_dim)
                # else: K=V sharing
        else:
            raise KeyError(f"Layer {il}: missing both {q_name!r} and {qkv_name!r}")

        q_norm_name = prefix + "attn_q_norm.weight"
        k_norm_name = prefix + "attn_k_norm.weight"
        attn_q_norm = self._load_1d(q_norm_name) if q_norm_name in tensors else None
        attn_k_norm = (
            self._load_1d(k_norm_name)
            if (has_kv and k_norm_name in tensors)
            else None
        )

        # PLE per-layer weights
        inp_gate: Optional[_ProjSpec] = None
        ple_proj: Optional[_ProjSpec] = None
        post_norm: Optional[list[float]] = None
        if self._has_ple:
            d_ple = cfg.n_embd_per_layer
            inp_gate_name = prefix + "inp_gate.weight"
            proj_name = prefix + "proj.weight"
            post_norm_name = prefix + "post_norm.weight"
            for req in (inp_gate_name, proj_name, post_norm_name):
                if req not in tensors:
                    raise KeyError(f"Layer {il}: missing required PLE tensor {req!r}")
            inp_gate = (inp_gate_name, 0, d_ple)
            ple_proj = (proj_name, 0, cfg.n_embd)
            post_norm = self._load_1d(post_norm_name)

        # Optional layer output scale
        scale_name = prefix + "layer_output_scale.weight"
        layer_output_scale: Optional[float] = None
        if scale_name in tensors:
            scale_vals = self._load_1d(scale_name)
            layer_output_scale = float(scale_vals[0])

        return _LayerMeta(
            index=il,
            is_swa=is_swa,
            has_kv=has_kv,
            kv_src=kv_src,
            head_dim=head_dim,
            n_head=n_head,
            n_head_kv=n_head_kv,
            n_head_per_kv=n_head_per_kv,
            n_ff=n_ff,
            rope_half=rope_half,
            rope_active_pairs=tuple(active_pairs),
            attn_norm=self._load_1d(prefix + "attn_norm.weight"),
            attn_q_norm=attn_q_norm,
            attn_k_norm=attn_k_norm,
            post_attention_norm=self._load_1d(prefix + "post_attention_norm.weight"),
            ffn_norm=self._load_1d(prefix + "ffn_norm.weight"),
            post_ffw_norm=self._load_1d(prefix + "post_ffw_norm.weight"),
            post_norm=post_norm,
            layer_output_scale=layer_output_scale,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=(prefix + "attn_output.weight", 0, cfg.n_embd),
            ffn_gate=(prefix + "ffn_gate.weight", 0, n_ff),
            ffn_up=(prefix + "ffn_up.weight", 0, n_ff),
            ffn_down=(prefix + "ffn_down.weight", 0, cfg.n_embd),
            inp_gate=inp_gate,
            ple_proj=ple_proj,
        )

    def reset_kv(self) -> None:
        """Clear all KV cache slots."""
        self._ensure_open()
        cfg = self._config
        self._kv_k.clear()
        self._kv_v.clear()
        for il, cap in self._kv_cap.items():
            n_hkv = cfg.n_head_kv[il]
            self._kv_k[il] = [[None] * cap for _ in range(n_hkv)]
            self._kv_v[il] = [[None] * cap for _ in range(n_hkv)]

    def close(self) -> None:
        """Release cached weights and KV buffers. Does not close the caller's GGUFFile."""
        if not self._closed:
            self._kv_k.clear()
            self._kv_v.clear()
            self._layers.clear()
            self._output_norm.clear()
            self._rope_freqs = None
            self._ple_proj_norm_scaled = None
            self._closed = True

    def __enter__(self) -> PurePythonBackend:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _matmul_batch(
        self,
        proj: _ProjSpec,
        xs: list[list[float]],
    ) -> list[list[float]]:
        """Compute `W[row_start : row_start + n_rows] @ x` for every `x` in `xs`.

        Streams quantized rows lazily via `gguf.dequantize_f32` so each row is
        dequantized only once per batch, and uses CPython's C-level
        `sum(map(operator.mul, row, x))` for the inner dot product.
        """
        name, row_start, n_rows = proj
        dequant = self._gguf.dequantize_f32
        mul = _MUL
        n_tok = len(xs)
        if n_tok == 1:
            x0 = xs[0]
            return [
                [sum(map(mul, dequant(name, row_start + r), x0)) for r in range(n_rows)]
            ]

        outs: list[list[float]] = [[0.0] * n_rows for _ in range(n_tok)]
        for r in range(n_rows):
            row = dequant(name, row_start + r)
            for t in range(n_tok):
                outs[t][r] = sum(map(mul, row, xs[t]))
        return outs

    def _compute_embeddings_and_ple(
        self,
        tokens: Sequence[int],
        compute_logits: bool,
    ) -> tuple[list[list[float]], Optional[list[list[Optional[list[float]]]]]]:
        """Compute scaled token embeddings and (if configured) per-layer embeddings."""
        cfg = self._config
        dequant = self._gguf.dequantize_f32
        embd_scale = self._embd_scale
        n_tok = len(tokens)

        xs: list[list[float]] = []
        for tok in tokens:
            emb = dequant("token_embd.weight", tok)
            xs.append([v * embd_scale for v in emb])

        if not self._has_ple:
            return xs, None

        d_ple = cfg.n_embd_per_layer
        n_layer = cfg.n_layer
        n_kv_layers = cfg.n_layer_kv_from_start
        tok_scale = self._ple_tok_scale
        proj_eps = self._ple_proj_eps
        proj_norm_scaled = self._ple_proj_norm_scaled
        assert proj_norm_scaled is not None

        # Only project rows that will actually be consumed after prefill pruning:
        # - Layers [0 .. n_kv_layers - 1]: needed for all tokens.
        # - Layers [n_kv_layers .. n_layer - 1]: only needed for the last token,
        #   and only when compute_logits is True.
        kv_rows = n_kv_layers * d_ple
        proj_kv = self._matmul_batch(("per_layer_model_proj.weight", 0, kv_rows), xs)

        proj_tail_last: Optional[list[float]] = None
        if compute_logits and n_kv_layers < n_layer:
            tail_rows = (n_layer - n_kv_layers) * d_ple
            proj_tail_last = self._matmul_batch(
                ("per_layer_model_proj.weight", kv_rows, tail_rows),
                [xs[-1]],
            )[0]

        ples: list[list[Optional[list[float]]]] = [
            [None] * n_layer for _ in range(n_tok)
        ]

        for m, tok in enumerate(tokens):
            tok_ple = dequant("per_layer_token_embd.weight", tok)
            p_kv = proj_kv[m]
            ple_m = ples[m]
            for il in range(n_kv_layers):
                off = il * d_ple
                p_normed = _rms_norm_weighted(
                    p_kv[off : off + d_ple], proj_norm_scaled, proj_eps
                )
                ple_m[il] = [
                    tok_ple[off + i] * tok_scale + p_normed[i] for i in range(d_ple)
                ]

            if m == n_tok - 1 and proj_tail_last is not None:
                for il in range(n_kv_layers, n_layer):
                    off = il * d_ple
                    tail_off = (il - n_kv_layers) * d_ple
                    p_normed = _rms_norm_weighted(
                        proj_tail_last[tail_off : tail_off + d_ple],
                        proj_norm_scaled,
                        proj_eps,
                    )
                    ple_m[il] = [
                        tok_ple[off + i] * tok_scale + p_normed[i] for i in range(d_ple)
                    ]

        return xs, ples

    def _run_layer(
        self,
        layer: _LayerMeta,
        xs: list[list[float]],
        positions: list[int],
        ples: Optional[list[list[Optional[list[float]]]]],
    ) -> list[list[float]]:
        """Execute a single Gemma 4 transformer layer for all active tokens."""
        cfg = self._config
        eps = cfg.rms_eps
        il = layer.index
        n_tok = len(xs)
        head_dim = layer.head_dim
        n_head = layer.n_head
        n_head_kv = layer.n_head_kv
        n_head_per_kv = layer.n_head_per_kv
        rope_half = layer.rope_half
        active_pairs = layer.rope_active_pairs

        # 1. Pre-attention RMSNorm (direct weights, no +1 shift)
        us = [_rms_norm_weighted(x, layer.attn_norm, eps) for x in xs]

        # 2. Q, K, V linear projections (batched so weight rows dequantize once)
        qs = self._matmul_batch(layer.q_proj, us)

        ks: Optional[list[list[float]]] = None
        vs: Optional[list[list[float]]] = None
        if layer.has_kv:
            assert layer.k_proj is not None
            ks = self._matmul_batch(layer.k_proj, us)
            if layer.v_proj is not None:
                vs = self._matmul_batch(layer.v_proj, us)
            else:
                # K=V sharing: V starts from raw pre-norm, pre-RoPE K
                vs = [list(k) for k in ks]

        # 3. Per-token Q/K/V norm, RoPE, KV cache update, and causal attention.
        #    Updating KV cache right before attending for each position `pos`
        #    preserves exact ring-buffer semantics even when len(tokens) > n_swa.
        kv_src = layer.kv_src
        src_k = self._kv_k[kv_src]
        src_v = self._kv_v[kv_src]
        src_cap = self._kv_cap[kv_src]
        n_swa = cfg.n_swa
        is_swa = layer.is_swa
        q_norm_w = layer.attn_q_norm
        k_norm_w = layer.attn_k_norm
        mul = _MUL

        attn_outs: list[list[float]] = []
        for m in range(n_tok):
            pos = positions[m]

            # Precompute NeoX RoPE (k, cos, sin) once for this position
            rot: Optional[list[tuple[int, float, float]]] = None
            if pos != 0 and active_pairs:
                rot = [
                    (k_idx, math.cos(pos * inv_f), math.sin(pos * inv_f))
                    for k_idx, inv_f in active_pairs
                ]

            # Update KV cache if this layer owns its KV cache
            if layer.has_kv:
                assert ks is not None and vs is not None
                k_flat = ks[m]
                v_flat = vs[m]
                slot = pos % src_cap
                for kvh in range(n_head_kv):
                    off = kvh * head_dim
                    k_head = k_flat[off : off + head_dim]
                    if k_norm_w is not None:
                        k_head = _rms_norm_weighted(k_head, k_norm_w, eps)
                    if rot is not None:
                        _apply_rope_neox_inplace(k_head, rot, rope_half)
                    src_k[kvh][slot] = k_head

                    # Weightless RMSNorm on V (no weight multiplier, no RoPE)
                    v_head = _rms_norm_unweighted(v_flat[off : off + head_dim], eps)
                    src_v[kvh][slot] = v_head

            # Causal attention window
            t_start = max(0, pos - n_swa + 1) if is_swa else 0
            n_attend = pos - t_start + 1

            q_flat = qs[m]
            attn_concat: list[float] = [0.0] * (n_head * head_dim)

            # Gather cached KV slices per KV head (reused across GQA query heads)
            for kvh in range(n_head_kv):
                k_ring = src_k[kvh]
                v_ring = src_v[kvh]
                k_vecs: list[list[float]] = []
                v_vecs: list[list[float]] = []
                for t in range(t_start, pos + 1):
                    s_idx = t % src_cap
                    kv = k_ring[s_idx]
                    vv = v_ring[s_idx]
                    if kv is None or vv is None:
                        raise RuntimeError(
                            f"Missing KV cache entry at layer {kv_src}, head {kvh}, pos {t}"
                        )
                    k_vecs.append(kv)
                    v_vecs.append(vv)

                qh_begin = kvh * n_head_per_kv
                qh_end = qh_begin + n_head_per_kv
                for qh in range(qh_begin, qh_end):
                    q_off = qh * head_dim
                    q_head = q_flat[q_off : q_off + head_dim]
                    if q_norm_w is not None:
                        q_head = _rms_norm_weighted(q_head, q_norm_w, eps)
                    if rot is not None:
                        _apply_rope_neox_inplace(q_head, rot, rope_half)

                    if n_attend == 1:
                        attn_concat[q_off : q_off + head_dim] = v_vecs[0]
                        continue

                    # Attention scale = 1.0 (no 1/sqrt(head_dim), no logit softcap)
                    scores = [sum(map(mul, q_head, kv)) for kv in k_vecs]
                    max_s = max(scores)
                    exps = [math.exp(s - max_s) for s in scores]
                    inv_sum = 1.0 / sum(exps)
                    probs = [e * inv_sum for e in exps]

                    out_h = [0.0] * head_dim
                    for prob, vv in zip(probs, v_vecs):
                        if prob != 0.0:
                            out_h = [o + prob * vi for o, vi in zip(out_h, vv)]
                    attn_concat[q_off : q_off + head_dim] = out_h

            attn_outs.append(attn_concat)

        # 4. Attention output projection + post-attention RMSNorm + residual
        o_projs = self._matmul_batch(layer.o_proj, attn_outs)
        a_list: list[list[float]] = []
        post_attn_w = layer.post_attention_norm
        for x, o in zip(xs, o_projs):
            o_norm = _rms_norm_weighted(o, post_attn_w, eps)
            a_list.append([xi + oi for xi, oi in zip(x, o_norm)])

        # 5. FFN GeGLU: z = RMSNorm(a) * ffn_norm, h = gelu_tanh(W_gate @ z) * (W_up @ z)
        ffn_norm_w = layer.ffn_norm
        zs = [_rms_norm_weighted(a, ffn_norm_w, eps) for a in a_list]
        gates = self._matmul_batch(layer.ffn_gate, zs)
        ups = self._matmul_batch(layer.ffn_up, zs)
        hs = [
            [_gelu_tanh(g) * u for g, u in zip(gate, up)]
            for gate, up in zip(gates, ups)
        ]
        fs = self._matmul_batch(layer.ffn_down, hs)

        post_ffw_w = layer.post_ffw_norm
        ys: list[list[float]] = []
        for a, f in zip(a_list, fs):
            f_norm = _rms_norm_weighted(f, post_ffw_w, eps)
            ys.append([ai + fi for ai, fi in zip(a, f_norm)])

        # 6. Per-Layer Embedding (PLE) injection
        if self._has_ple:
            assert (
                layer.inp_gate is not None
                and layer.ple_proj is not None
                and layer.post_norm is not None
                and ples is not None
            )
            g_ins = self._matmul_batch(layer.inp_gate, ys)
            gs: list[list[float]] = []
            for m, g_in in enumerate(g_ins):
                ple_vec = ples[m][il]
                assert ple_vec is not None
                gs.append([_gelu_tanh(gi) * pi for gi, pi in zip(g_in, ple_vec)])
            ps = self._matmul_batch(layer.ple_proj, gs)
            post_norm_w = layer.post_norm
            ys_ple: list[list[float]] = []
            for y, p in zip(ys, ps):
                p_norm = _rms_norm_weighted(p, post_norm_w, eps)
                ys_ple.append([yi + pi for yi, pi in zip(y, p_norm)])
            ys = ys_ple

        # 7. Optional layer output scale
        scale = layer.layer_output_scale
        if scale is not None:
            ys = [[v * scale for v in y] for y in ys]

        return ys

    def forward(
        self,
        tokens: Sequence[int],
        pos_start: int,
        compute_logits: bool = True,
    ) -> Optional[array.array]:
        """Run Gemma 4 forward pass for `tokens` starting at `pos_start`.

        Args:
            tokens: Non-empty sequence of token IDs.
            pos_start: Sequence position of `tokens[0]` in the KV cache.
            compute_logits: If True, compute and return float32 logits (`array('f')`
                of length `n_vocab`) for the last token `tokens[-1]`. If False,
                only populate the KV cache and return `None`.

        Returns:
            `array.array('f')` of length `config.n_vocab` when `compute_logits=True`,
            otherwise `None`.
        """
        self._ensure_open()
        n_tok = len(tokens)
        if n_tok == 0:
            raise ValueError("tokens must be non-empty")
        if pos_start < 0 or pos_start + n_tok > self._max_ctx:
            raise ValueError(
                f"Token span [{pos_start}, {pos_start + n_tok}) exceeds "
                f"max_ctx={self._max_ctx}"
            )

        cfg = self._config
        n_vocab = cfg.n_vocab
        for tok in tokens:
            if tok < 0 or tok >= n_vocab:
                raise ValueError(f"Token id {tok} out of range [0, {n_vocab})")

        xs, ples = self._compute_embeddings_and_ple(tokens, compute_logits)
        positions = list(range(pos_start, pos_start + n_tok))

        n_kv_layers = cfg.n_layer_kv_from_start
        for il, layer in enumerate(self._layers):
            if il == n_kv_layers:
                if not compute_logits:
                    # Remaining layers are KV-shared and do not mutate KV caches.
                    return None
                if len(xs) > 1:
                    # Prefill pruning: KV-shared layers only need the last token.
                    xs = [xs[-1]]
                    positions = [positions[-1]]
                    if ples is not None:
                        ples = [ples[-1]]

            xs = self._run_layer(layer, xs, positions, ples)

        if not compute_logits:
            return None

        # Final RMSNorm + LM head + optional final_logit_softcapping
        h_norm = _rms_norm_weighted(xs[-1], self._output_norm, cfg.rms_eps)
        dequant = self._gguf.dequantize_f32
        lm_name = self._lm_head_name
        mul = _MUL
        softcap = cfg.final_logit_softcapping

        logits = array.array("f", [0.0]) * n_vocab
        if softcap != 0.0:
            inv_cap = 1.0 / softcap
            tanh = math.tanh
            for v in range(n_vocab):
                val = sum(map(mul, dequant(lm_name, v), h_norm))
                logits[v] = softcap * tanh(val * inv_cap)
        else:
            for v in range(n_vocab):
                logits[v] = sum(map(mul, dequant(lm_name, v), h_norm))

        return logits
