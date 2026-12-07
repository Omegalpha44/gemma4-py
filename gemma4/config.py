"""Gemma 4 model configuration parsed from GGUF metadata.

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


def _broadcast_int(value: Any, n_layer: int, key: str) -> tuple[int, ...]:
    """Broadcast a scalar int or validate a per-layer int sequence to length n_layer."""
    if isinstance(value, bool):
        raise TypeError(f"Expected int or sequence of ints for {key!r}, got bool")
    if isinstance(value, int):
        return (value,) * n_layer
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        result = tuple(int(x) for x in value)
        if len(result) != n_layer:
            raise ValueError(
                f"Expected {n_layer} entries for {key!r}, got {len(result)}"
            )
        return result
    raise TypeError(f"Expected int or sequence of ints for {key!r}, got {type(value).__name__}")


def _broadcast_bool(value: Any, n_layer: int, key: str) -> tuple[bool, ...]:
    """Broadcast a scalar bool/int or convert a per-layer sequence to tuple[bool, ...]."""
    if isinstance(value, (bool, int)):
        return (bool(value),) * n_layer
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        result = tuple(bool(x) for x in value)
        if len(result) != n_layer:
            raise ValueError(
                f"Expected {n_layer} entries for {key!r}, got {len(result)}"
            )
        return result
    raise TypeError(
        f"Expected bool/int or sequence for {key!r}, got {type(value).__name__}"
    )


@dataclass(frozen=True)
class Gemma4Config:
    """Architecture hyperparameters for a Gemma 4 model."""

    arch: str
    name: str
    n_vocab: int
    n_ctx_train: int
    n_embd: int
    n_layer: int
    n_ff: tuple[int, ...]
    n_head: tuple[int, ...]
    n_head_kv: tuple[int, ...]
    head_dim_full: int
    head_dim_swa: int
    rms_eps: float
    n_swa: int
    is_swa: tuple[bool, ...]
    n_kv_shared_layers: int
    n_layer_kv_from_start: int
    n_embd_per_layer: int
    rope_dim_full: int
    rope_dim_swa: int
    rope_freq_base: float
    rope_freq_base_swa: float
    rope_freq_scale: float
    final_logit_softcapping: float
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    unk_token_id: int

    @classmethod
    def from_gguf_metadata(cls, meta: Mapping[str, Any]) -> Gemma4Config:
        """Construct a ``Gemma4Config`` from a parsed GGUF metadata mapping."""
        arch = str(meta.get("general.architecture", ""))
        if arch != "gemma4":
            raise ValueError(
                f"Unsupported GGUF architecture: expected 'gemma4', got {arch!r}"
            )

        name = str(meta.get("general.name", "gemma4"))

        tokens = meta.get("tokenizer.ggml.tokens")
        if tokens is None:
            raise KeyError("Missing required GGUF metadata key 'tokenizer.ggml.tokens'")
        n_vocab = len(tokens)

        n_ctx_train = int(meta.get("gemma4.context_length", 131072))
        n_embd = int(meta["gemma4.embedding_length"])
        n_layer = int(meta["gemma4.block_count"])

        n_ff = _broadcast_int(
            meta["gemma4.feed_forward_length"], n_layer, "gemma4.feed_forward_length"
        )
        n_head = _broadcast_int(
            meta["gemma4.attention.head_count"], n_layer, "gemma4.attention.head_count"
        )

        if "gemma4.attention.head_count_kv" in meta:
            n_head_kv = _broadcast_int(
                meta["gemma4.attention.head_count_kv"],
                n_layer,
                "gemma4.attention.head_count_kv",
            )
        else:
            n_head_kv = n_head

        head_dim_full = int(
            meta.get("gemma4.attention.key_length", n_embd // n_head[0])
        )
        head_dim_swa = int(
            meta.get("gemma4.attention.key_length_swa", head_dim_full)
        )
        rms_eps = float(meta.get("gemma4.attention.layer_norm_rms_epsilon", 1e-6))
        n_swa = int(meta.get("gemma4.attention.sliding_window", 512))

        if "gemma4.attention.sliding_window_pattern" in meta:
            is_swa = _broadcast_bool(
                meta["gemma4.attention.sliding_window_pattern"],
                n_layer,
                "gemma4.attention.sliding_window_pattern",
            )
        else:
            is_swa = (False,) * n_layer

        n_kv_shared_layers = int(meta.get("gemma4.attention.shared_kv_layers", 0))
        n_layer_kv_from_start = n_layer - n_kv_shared_layers
        n_embd_per_layer = int(
            meta.get("gemma4.embedding_length_per_layer_input", 0)
        )

        rope_dim_full = int(meta.get("gemma4.rope.dimension_count", head_dim_full))
        rope_dim_swa = int(meta.get("gemma4.rope.dimension_count_swa", head_dim_swa))
        rope_freq_base = float(meta.get("gemma4.rope.freq_base", 1000000.0))
        rope_freq_base_swa = float(meta.get("gemma4.rope.freq_base_swa", 10000.0))

        scaling_factor = meta.get("gemma4.rope.scaling.factor")
        rope_freq_scale = (
            1.0 / float(scaling_factor) if scaling_factor is not None else 1.0
        )

        final_logit_softcapping = float(
            meta.get("gemma4.final_logit_softcapping", 30.0)
        )

        bos_token_id = int(meta.get("tokenizer.ggml.bos_token_id", 2))
        eos_token_id = int(meta.get("tokenizer.ggml.eos_token_id", 106))
        pad_token_id = int(meta.get("tokenizer.ggml.padding_token_id", 0))
        unk_token_id = int(meta.get("tokenizer.ggml.unknown_token_id", 3))

        return cls(
            arch=arch,
            name=name,
            n_vocab=n_vocab,
            n_ctx_train=n_ctx_train,
            n_embd=n_embd,
            n_layer=n_layer,
            n_ff=n_ff,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim_full=head_dim_full,
            head_dim_swa=head_dim_swa,
            rms_eps=rms_eps,
            n_swa=n_swa,
            is_swa=is_swa,
            n_kv_shared_layers=n_kv_shared_layers,
            n_layer_kv_from_start=n_layer_kv_from_start,
            n_embd_per_layer=n_embd_per_layer,
            rope_dim_full=rope_dim_full,
            rope_dim_swa=rope_dim_swa,
            rope_freq_base=rope_freq_base,
            rope_freq_base_swa=rope_freq_base_swa,
            rope_freq_scale=rope_freq_scale,
            final_logit_softcapping=final_logit_softcapping,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            unk_token_id=unk_token_id,
        )

    def has_kv(self, il: int) -> bool:
        """Return True if layer ``il`` owns its own KV cache (not KV-shared)."""
        return il < self.n_layer_kv_from_start

    def kv_source(self, il: int) -> int:
        """Return the layer index whose KV cache is used by layer ``il``."""
        if self.has_kv(il):
            return il
        return (
            self.n_layer_kv_from_start - 2
            if self.is_swa[il]
            else self.n_layer_kv_from_start - 1
        )

    def head_dim(self, il: int) -> int:
        """Return attention head dimension for layer ``il``."""
        return self.head_dim_swa if self.is_swa[il] else self.head_dim_full

    def rope_dim(self, il: int) -> int:
        """Return rotary embedding dimension for layer ``il``."""
        return self.rope_dim_swa if self.is_swa[il] else self.rope_dim_full

    def rope_base(self, il: int) -> float:
        """Return RoPE frequency base (theta) for layer ``il``."""
        return self.rope_freq_base_swa if self.is_swa[il] else self.rope_freq_base

    def rope_scale(self, il: int) -> float:
        """Return RoPE frequency scale factor for layer ``il``."""
        return 1.0 if self.is_swa[il] else self.rope_freq_scale
