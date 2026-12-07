"""Comprehensive stdlib unittest suite for gemma4-py.

Run with:
    python -m unittest discover -s tests -v

Uses ONLY Python 3.9+ standard library.
"""

from __future__ import annotations

import array
import ctypes
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

from gemma4 import (
    GGMLType,
    GGUFFile,
    Gemma4Config,
    Gemma4Model,
    Gemma4Tokenizer,
    GenerationStats,
    JsonSchemaConstraint,
    NativeBackend,
    PurePythonBackend,
    Sampler,
    SamplingParams,
    StreamingDecoder,
    TokenConstraint,
    compile_json_schema,
    validate_json_against_schema,
)
from gemma4.backend_native import find_native_library
from gemma4.gguf import GGUFValueType, dequantize_bytes_f32
from gemma4.tokenizer import (
    TOKEN_TYPE_BYTE,
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_MODEL_PATH = REPO_ROOT / ".bench" / "models" / "gemma-4-E2B-it-Q4_K_M.gguf"


# ---------------------------------------------------------------------------
# Helpers: synthetic GGUF writer and quantization block encoders
# ---------------------------------------------------------------------------

def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_value(vtype: GGUFValueType, val: Any) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _pack_gguf_string(str(val))
    if vtype == GGUFValueType.UINT8:
        return struct.pack("<B", int(val))
    if vtype == GGUFValueType.INT8:
        return struct.pack("<b", int(val))
    if vtype == GGUFValueType.UINT16:
        return struct.pack("<H", int(val))
    if vtype == GGUFValueType.INT16:
        return struct.pack("<h", int(val))
    if vtype == GGUFValueType.UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUFValueType.INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUFValueType.FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUFValueType.BOOL:
        return struct.pack("<?", bool(val))
    if vtype == GGUFValueType.UINT64:
        return struct.pack("<Q", int(val))
    if vtype == GGUFValueType.INT64:
        return struct.pack("<q", int(val))
    if vtype == GGUFValueType.FLOAT64:
        return struct.pack("<d", float(val))
    if vtype == GGUFValueType.ARRAY:
        elem_type, items = val
        chunks = [struct.pack("<IQ", int(elem_type), len(items))]
        for item in items:
            chunks.append(_pack_gguf_value(elem_type, item))
        return b"".join(chunks)
    raise ValueError(f"Unsupported vtype: {vtype}")


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def write_synthetic_gguf(
    path: Path,
    metadata: Sequence[tuple[str, GGUFValueType, Any]],
    tensors: Sequence[tuple[str, tuple[int, ...], GGMLType, bytes]],
    *,
    version: int = 3,
    alignment: int = 32,
) -> None:
    """Write a spec-compliant GGUF v2/v3 file."""
    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(metadata))

    for key, vtype, val in metadata:
        buf += _pack_gguf_string(key)
        buf += struct.pack("<I", int(vtype))
        buf += _pack_gguf_value(vtype, val)

    # Assign aligned relative offsets for tensor payload
    rel_offsets: list[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        cur = _align_up(cur, alignment)
        rel_offsets.append(cur)
        cur += len(raw)

    for (name, dims, gtype, _), rel_off in zip(tensors, rel_offsets):
        buf += _pack_gguf_string(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", int(gtype), rel_off)

    # Pad header to data alignment
    data_start = _align_up(len(buf), alignment)
    buf += b"\x00" * (data_start - len(buf))

    # Write tensor payloads at exact relative offsets
    for (_, _, _, raw), rel_off in zip(tensors, rel_offsets):
        target = data_start + rel_off
        if len(buf) < target:
            buf += b"\x00" * (target - len(buf))
        buf += raw

    path.write_bytes(bytes(buf))


def _f32_bytes(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _bf16_bytes(values: Sequence[float]) -> bytes:
    """Round float32 values to nearest BF16 (truncation/round-to-nearest-even)."""
    u32s = struct.unpack(f"<{len(values)}I", _f32_bytes(values))
    u16s: list[int] = []
    for u in u32s:
        # Round-to-nearest-even to upper 16 bits
        rounding = 0x7FFF + ((u >> 16) & 1)
        u16s.append(((u + rounding) >> 16) & 0xFFFF)
    return struct.pack(f"<{len(u16s)}H", *u16s)


def _encode_weight_2d(
    values: Sequence[float],
    dtype: GGMLType,
) -> bytes:
    if dtype == GGMLType.F32:
        return _f32_bytes(values)
    if dtype == GGMLType.BF16:
        return _bf16_bytes(values)
    raise ValueError(f"Unsupported synthetic 2D dtype: {dtype}")


def _rand_vec(rng: random.Random, n: int, scale: float = 0.25) -> list[float]:
    return [rng.uniform(-scale, scale) for _ in range(n)]


def _rand_norm(rng: random.Random, n: int) -> list[float]:
    return [rng.uniform(0.7, 1.3) for _ in range(n)]


def build_synthetic_gemma4_gguf(
    path: Path,
    weight_dtype: GGMLType = GGMLType.F32,
    seed: int = 2026,
    include_json_chars: bool = False,
) -> dict[str, Any]:
    """Create a tiny Gemma 4 E2B-like GGUF exercising ALL architectural features.

    Features covered:
      - PLE (per_layer_token_embd, per_layer_model_proj, per_layer_proj_norm,
        per-layer inp_gate, proj, post_norm)
      - Hybrid SWA + Full global attention (`[True, True, False, True, False]`, n_swa=4)
      - KV sharing (`n_kv_shared_layers=2`, `n_layer_kv_from_start=3`)
      - K=V sharing on layer 2 (omits `blk.2.attn_v.weight`)
      - `rope_freqs.weight` with both finite values and skipped (>1e10) values
      - Per-layer `layer_output_scale.weight`
      - `final_logit_softcapping = 30.0`
    """
    rng = random.Random(seed)

    n_vocab = 64
    n_embd = 32
    n_layer = 5
    n_kv_shared = 2  # layers 0,1,2 own KV; layer 3 shares from 1 (SWA), layer 4 shares from 2 (Full)
    is_swa = [True, True, False, True, False]
    n_swa = 4
    n_head = 4
    n_head_kv = 2
    head_dim_swa = 8
    head_dim_full = 16
    rope_dim_swa = 8
    rope_dim_full = 16
    n_ff = [48, 48, 48, 48, 48]
    d_ple = 8

    # Construct a tiny valid tokenizer vocab of size 64
    tokens: list[str] = ["<pad>", "<eos>", "<bos>", "<unk>", "<turn|>"]
    token_types: list[int] = [
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_UNKNOWN,
        TOKEN_TYPE_CONTROL,
    ]
    if include_json_chars:
        base_pieces = [
            "{", "}", "[", "]", ":", ",", '"', " ",
            "true", "false", "null",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "k", "l", "m", "n",
            "o", "p", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", ".",
            "\u2581", "\u2581hello", "\u2581world", "hello", "world",
        ]
    else:
        base_pieces = [
            "\u2581", "\u2581hello", "\u2581world", "hello", "world", "\u2581the",
            "\u2581cat", "\u2581sat", "!", ".", ",", "?", "\n",
        ]
    for p in base_pieces:
        tokens.append(p)
        token_types.append(TOKEN_TYPE_NORMAL)
    # Add lowercase letters a-z and digits to reach 64 tokens
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    idx = 0
    while len(tokens) < n_vocab:
        ch = alphabet[idx]
        idx += 1
        if ch not in tokens:
            tokens.append(ch)
            token_types.append(TOKEN_TYPE_NORMAL)

    merges = ["h e", "he l", "hel l", "hell o", "\u2581 hello", "w o", "wo r", "wor l", "worl d", "\u2581 world"]

    metadata: list[tuple[str, GGUFValueType, Any]] = [
        ("general.architecture", GGUFValueType.STRING, "gemma4"),
        ("general.name", GGUFValueType.STRING, f"synthetic-gemma4-{weight_dtype.name.lower()}"),
        ("general.alignment", GGUFValueType.UINT32, 32),
        ("gemma4.context_length", GGUFValueType.UINT32, 128),
        ("gemma4.embedding_length", GGUFValueType.UINT32, n_embd),
        ("gemma4.block_count", GGUFValueType.UINT32, n_layer),
        ("gemma4.feed_forward_length", GGUFValueType.ARRAY, (GGUFValueType.UINT32, n_ff)),
        ("gemma4.attention.head_count", GGUFValueType.UINT32, n_head),
        ("gemma4.attention.head_count_kv", GGUFValueType.UINT32, n_head_kv),
        ("gemma4.attention.key_length", GGUFValueType.UINT32, head_dim_full),
        ("gemma4.attention.key_length_swa", GGUFValueType.UINT32, head_dim_swa),
        ("gemma4.attention.layer_norm_rms_epsilon", GGUFValueType.FLOAT32, 1e-6),
        ("gemma4.attention.sliding_window", GGUFValueType.UINT32, n_swa),
        ("gemma4.attention.sliding_window_pattern", GGUFValueType.ARRAY, (GGUFValueType.BOOL, is_swa)),
        ("gemma4.attention.shared_kv_layers", GGUFValueType.UINT32, n_kv_shared),
        ("gemma4.embedding_length_per_layer_input", GGUFValueType.UINT32, d_ple),
        ("gemma4.rope.dimension_count", GGUFValueType.UINT32, rope_dim_full),
        ("gemma4.rope.dimension_count_swa", GGUFValueType.UINT32, rope_dim_swa),
        ("gemma4.rope.freq_base", GGUFValueType.FLOAT32, 1000000.0),
        ("gemma4.rope.freq_base_swa", GGUFValueType.FLOAT32, 10000.0),
        ("gemma4.final_logit_softcapping", GGUFValueType.FLOAT32, 30.0),
        ("tokenizer.ggml.tokens", GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUFValueType.ARRAY, (GGUFValueType.INT32, token_types)),
        ("tokenizer.ggml.merges", GGUFValueType.ARRAY, (GGUFValueType.STRING, merges)),
        ("tokenizer.ggml.bos_token_id", GGUFValueType.UINT32, 2),
        ("tokenizer.ggml.eos_token_id", GGUFValueType.UINT32, 1),
        ("tokenizer.ggml.padding_token_id", GGUFValueType.UINT32, 0),
        ("tokenizer.ggml.unknown_token_id", GGUFValueType.UINT32, 3),
    ]

    tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []

    def add_1d(name: str, vals: Sequence[float]) -> None:
        tensors.append((name, (len(vals),), GGMLType.F32, _f32_bytes(vals)))

    def add_2d(name: str, ne0: int, ne1: int, scale: float = 0.2) -> None:
        vals = _rand_vec(rng, ne0 * ne1, scale=scale)
        tensors.append((name, (ne0, ne1), weight_dtype, _encode_weight_2d(vals, weight_dtype)))

    # Global tensors
    add_2d("token_embd.weight", n_embd, n_vocab, scale=0.15)
    add_1d("output_norm.weight", _rand_norm(rng, n_embd))
    # rope_freqs.weight: half of rope_dim_full = 8 entries, including > 1e10 skipped entries
    add_1d("rope_freqs.weight", [1.0, 1.5, 2.0, 1e12, 1.0, 1e15, 0.75, 1.25])

    # PLE global tensors
    add_2d("per_layer_token_embd.weight", d_ple * n_layer, n_vocab, scale=0.15)
    add_2d("per_layer_model_proj.weight", n_embd, d_ple * n_layer, scale=0.15)
    add_1d("per_layer_proj_norm.weight", _rand_norm(rng, d_ple))

    # Per-layer tensors
    n_kv_from_start = n_layer - n_kv_shared
    layer_scales = [0.85, 1.12, 0.94, 1.08, 0.91]
    for il in range(n_layer):
        p = f"blk.{il}"
        hd = head_dim_swa if is_swa[il] else head_dim_full
        q_dim = n_head * hd
        kv_dim = n_head_kv * hd
        has_kv = il < n_kv_from_start

        add_1d(f"{p}.attn_norm.weight", _rand_norm(rng, n_embd))
        add_2d(f"{p}.attn_q.weight", n_embd, q_dim)
        add_1d(f"{p}.attn_q_norm.weight", _rand_norm(rng, hd))

        if has_kv:
            add_2d(f"{p}.attn_k.weight", n_embd, kv_dim)
            add_1d(f"{p}.attn_k_norm.weight", _rand_norm(rng, hd))
            # Layer 2 intentionally omits attn_v.weight to exercise K=V sharing!
            if il != 2:
                add_2d(f"{p}.attn_v.weight", n_embd, kv_dim)

        add_2d(f"{p}.attn_output.weight", q_dim, n_embd)
        add_1d(f"{p}.post_attention_norm.weight", _rand_norm(rng, n_embd))

        add_1d(f"{p}.ffn_norm.weight", _rand_norm(rng, n_embd))
        add_2d(f"{p}.ffn_gate.weight", n_embd, n_ff[il])
        add_2d(f"{p}.ffn_up.weight", n_embd, n_ff[il])
        add_2d(f"{p}.ffn_down.weight", n_ff[il], n_embd)
        add_1d(f"{p}.post_ffw_norm.weight", _rand_norm(rng, n_embd))

        # PLE per-layer tensors
        add_2d(f"{p}.inp_gate.weight", n_embd, d_ple)
        add_2d(f"{p}.proj.weight", d_ple, n_embd)
        add_1d(f"{p}.post_norm.weight", _rand_norm(rng, n_embd))

        # Per-layer output scale
        add_1d(f"{p}.layer_output_scale.weight", [layer_scales[il]])

    write_synthetic_gguf(path, metadata, tensors, version=3, alignment=32)
    return {
        "n_vocab": n_vocab,
        "n_embd": n_embd,
        "n_layer": n_layer,
        "n_swa": n_swa,
        "n_kv_shared": n_kv_shared,
        "d_ple": d_ple,
    }


# ---------------------------------------------------------------------------
# 1. GGUF Parsing & Dequantization Tests
# ---------------------------------------------------------------------------

class TestGGUFAndDequantization(unittest.TestCase):
    def test_gguf_v2_and_v3_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for ver in (2, 3):
                p = Path(td) / f"sample_v{ver}.gguf"
                meta = [
                    ("general.architecture", GGUFValueType.STRING, "gemma4"),
                    ("general.alignment", GGUFValueType.UINT32, 32),
                    ("test.i32", GGUFValueType.INT32, -42),
                    ("test.f32", GGUFValueType.FLOAT32, 3.25),
                    ("test.bool", GGUFValueType.BOOL, True),
                    ("test.arr_u32", GGUFValueType.ARRAY, (GGUFValueType.UINT32, [1, 2, 3])),
                    ("test.arr_str", GGUFValueType.ARRAY, (GGUFValueType.STRING, ["a", "bb"])),
                ]
                t_vals = [float(i) * 0.5 for i in range(12)]
                tensors = [
                    ("w", (4, 3), GGMLType.F32, _f32_bytes(t_vals)),
                ]
                write_synthetic_gguf(p, meta, tensors, version=ver, alignment=32)

                with GGUFFile(p) as gf:
                    self.assertEqual(gf.version, ver)
                    self.assertEqual(gf.alignment, 32)
                    self.assertEqual(gf.get_metadata("general.architecture"), "gemma4")
                    self.assertEqual(gf.get_metadata("test.i32"), -42)
                    self.assertAlmostEqual(gf.get_metadata("test.f32"), 3.25, places=6)
                    self.assertIs(gf.get_metadata("test.bool"), True)
                    self.assertEqual(gf.get_metadata("test.arr_u32"), [1, 2, 3])
                    self.assertEqual(gf.get_metadata("test.arr_str"), ["a", "bb"])
                    self.assertIn("w", gf.tensors)
                    self.assertEqual(gf.tensors["w"].dims, (4, 3))
                    self.assertEqual(gf.tensors["w"].n_rows, 3)
                    self.assertGreater(gf.tensor_pointer("w"), 0)

                    full = list(gf.dequantize_f32("w"))
                    self.assertEqual(full, t_vals)
                    row1 = list(gf.dequantize_f32("w", row_idx=1))
                    self.assertEqual(row1, t_vals[4:8])
                    row_last = list(gf.dequantize_f32("w", row_idx=-1))
                    self.assertEqual(row_last, t_vals[8:12])

    def test_dequant_f32_f16_bf16(self) -> None:
        vals = [-2.5, -0.25, 0.0, 0.5, 1.0, 3.5]

        # F32
        out_f32 = list(dequantize_bytes_f32(_f32_bytes(vals), GGMLType.F32, len(vals)))
        self.assertEqual(out_f32, vals)

        # F16
        raw_f16 = struct.pack(f"<{len(vals)}e", *vals)
        out_f16 = list(dequantize_bytes_f32(raw_f16, GGMLType.F16, len(vals)))
        for a, b in zip(out_f16, vals):
            self.assertAlmostEqual(a, b, places=3)

        # BF16
        raw_bf16 = _bf16_bytes(vals)
        out_bf16 = list(dequantize_bytes_f32(raw_bf16, GGMLType.BF16, len(vals)))
        for a, b in zip(out_bf16, vals):
            self.assertAlmostEqual(a, b, places=2)

    def test_dequant_q4_0_and_q8_0(self) -> None:
        # Q4_0: d=0.5, 16 bytes with low nibble j and high nibble j+16
        d = 0.5
        qs = [((15 - j) << 4) | (j & 0x0F) for j in range(16)]
        raw_q4 = struct.pack("<e16B", d, *qs)
        out_q4 = list(dequantize_bytes_f32(raw_q4, GGMLType.Q4_0, 32))
        for j in range(16):
            self.assertAlmostEqual(out_q4[j], (j - 8) * d, places=5)
            self.assertAlmostEqual(out_q4[j + 16], ((15 - j) - 8) * d, places=5)

        # Q8_0: d=0.25, 32 signed int8 values
        d8 = 0.25
        qs8 = [j - 16 for j in range(32)]
        raw_q8 = struct.pack("<e32b", d8, *qs8)
        out_q8 = list(dequantize_bytes_f32(raw_q8, GGMLType.Q8_0, 32))
        for j in range(32):
            self.assertAlmostEqual(out_q8[j], qs8[j] * d8, places=5)

    def test_dequant_q4_k(self) -> None:
        # Construct 1 Q4_K block (256 elements) exercising both j<4 and j>=4 scales
        d = 0.5
        dmin = 0.25
        sc_vals = [1, 2, 3, 4, 5, 6, 7, 8]
        m_vals = [2, 1, 4, 3, 6, 5, 8, 7]
        # Pack scales[0..11] inverting _get_scale_min_k4
        scales = [0] * 12
        for j in range(4):
            scales[j] = (sc_vals[j] & 63) | ((sc_vals[j + 4] >> 4) << 6)
            scales[j + 4] = (m_vals[j] & 63) | ((m_vals[j + 4] >> 4) << 6)
            scales[j + 8] = (sc_vals[j + 4] & 0x0F) | ((m_vals[j + 4] & 0x0F) << 4)

        qs = [(((i * 3 + 1) & 0x0F) << 4) | ((i * 5 + 2) & 0x0F) for i in range(128)]
        raw = struct.pack("<ee12B128B", d, dmin, *scales, *qs)
        out = list(dequantize_bytes_f32(raw, GGMLType.Q4_K, 256))
        self.assertEqual(len(out), 256)

        idx = 0
        for g in range(4):
            d1, min1 = d * sc_vals[2 * g], dmin * m_vals[2 * g]
            d2, min2 = d * sc_vals[2 * g + 1], dmin * m_vals[2 * g + 1]
            for l in range(32):
                q = qs[g * 32 + l]
                self.assertAlmostEqual(out[idx], d1 * (q & 0x0F) - min1, places=4)
                idx += 1
            for l in range(32):
                q = qs[g * 32 + l]
                self.assertAlmostEqual(out[idx], d2 * (q >> 4) - min2, places=4)
                idx += 1

    def test_dequant_q5_k(self) -> None:
        d = 0.5
        dmin = 0.125
        sc_vals = [3, 5, 7, 9, 11, 13, 15, 17]
        m_vals = [1, 2, 3, 4, 5, 6, 7, 8]
        scales = [0] * 12
        for j in range(4):
            scales[j] = (sc_vals[j] & 63) | ((sc_vals[j + 4] >> 4) << 6)
            scales[j + 4] = (m_vals[j] & 63) | ((m_vals[j + 4] >> 4) << 6)
            scales[j + 8] = (sc_vals[j + 4] & 0x0F) | ((m_vals[j + 4] & 0x0F) << 4)

        qh = [(l * 37) & 0xFF for l in range(32)]
        ql = [(((i + 7) & 0x0F) << 4) | ((i * 3) & 0x0F) for i in range(128)]
        raw = struct.pack("<ee12B32B128B", d, dmin, *scales, *qh, *ql)
        out = list(dequantize_bytes_f32(raw, GGMLType.Q5_K, 256))
        self.assertEqual(len(out), 256)

        idx = 0
        u1, u2 = 1, 2
        for g in range(4):
            d1, min1 = d * sc_vals[2 * g], dmin * m_vals[2 * g]
            d2, min2 = d * sc_vals[2 * g + 1], dmin * m_vals[2 * g + 1]
            for l in range(32):
                hi = 16 if (qh[l] & u1) else 0
                self.assertAlmostEqual(
                    out[idx], d1 * ((ql[g * 32 + l] & 0x0F) + hi) - min1, places=4
                )
                idx += 1
            for l in range(32):
                hi = 16 if (qh[l] & u2) else 0
                self.assertAlmostEqual(
                    out[idx], d2 * ((ql[g * 32 + l] >> 4) + hi) - min2, places=4
                )
                idx += 1
            u1 <<= 2
            u2 <<= 2

    def test_dequant_q6_k(self) -> None:
        ql = [(i * 7 + 3) & 0xFF for i in range(128)]
        qh = [(i * 11 + 5) & 0xFF for i in range(64)]
        sc = [(i - 8) for i in range(16)]
        d = 0.25
        raw = struct.pack("<128B64B16be", *ql, *qh, *sc, d)
        out = list(dequantize_bytes_f32(raw, GGMLType.Q6_K, 256))
        self.assertEqual(len(out), 256)

        # Spot-check both halves (n = 0 and n = 1)
        for half in range(2):
            y_base = half * 128
            ql_off = half * 64
            qh_off = half * 32
            sc_off = half * 8
            for l in range(32):
                is_idx = l >> 4
                ql0 = ql[ql_off + l]
                ql1 = ql[ql_off + l + 32]
                qhv = qh[qh_off + l]
                q1 = ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32
                q2 = ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32
                q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32
                q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32
                self.assertAlmostEqual(out[y_base + l + 0], d * sc[sc_off + is_idx + 0] * q1, places=5)
                self.assertAlmostEqual(out[y_base + l + 32], d * sc[sc_off + is_idx + 2] * q2, places=5)
                self.assertAlmostEqual(out[y_base + l + 64], d * sc[sc_off + is_idx + 4] * q3, places=5)
                self.assertAlmostEqual(out[y_base + l + 96], d * sc[sc_off + is_idx + 6] * q4, places=5)


# ---------------------------------------------------------------------------
# 2. Gemma4Config Tests
# ---------------------------------------------------------------------------

class TestGemma4Config(unittest.TestCase):
    def test_config_helpers_and_broadcasting(self) -> None:
        meta = {
            "general.architecture": "gemma4",
            "general.name": "gemma4-test",
            "tokenizer.ggml.tokens": ["<pad>", "<eos>", "<bos>", "a"],
            "gemma4.context_length": 131072,
            "gemma4.embedding_length": 1536,
            "gemma4.block_count": 6,
            "gemma4.feed_forward_length": 6144,
            "gemma4.attention.head_count": 8,
            "gemma4.attention.head_count_kv": [2, 2, 1, 2, 2, 1],
            "gemma4.attention.key_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.sliding_window": 512,
            "gemma4.attention.sliding_window_pattern": [True, True, False, True, True, False],
            "gemma4.attention.shared_kv_layers": 3,
            "gemma4.embedding_length_per_layer_input": 256,
            "gemma4.rope.dimension_count": 512,
            "gemma4.rope.dimension_count_swa": 256,
            "gemma4.rope.freq_base": 1000000.0,
            "gemma4.rope.freq_base_swa": 10000.0,
            "gemma4.rope.scaling.factor": 2.0,
            "gemma4.final_logit_softcapping": 30.0,
        }
        cfg = Gemma4Config.from_gguf_metadata(meta)
        self.assertEqual(cfg.n_vocab, 4)
        self.assertEqual(cfg.n_layer_kv_from_start, 3)
        self.assertEqual(cfg.n_ff, (6144,) * 6)

        # has_kv
        for il in range(3):
            self.assertTrue(cfg.has_kv(il))
            self.assertEqual(cfg.kv_source(il), il)
        for il in range(3, 6):
            self.assertFalse(cfg.has_kv(il))

        # kv_source: SWA -> n_layer_kv_from_start - 2 = 1; Full -> n_layer_kv_from_start - 1 = 2
        self.assertEqual(cfg.kv_source(3), 1)
        self.assertEqual(cfg.kv_source(4), 1)
        self.assertEqual(cfg.kv_source(5), 2)

        # head_dim, rope_dim, rope_base, rope_scale
        self.assertEqual(cfg.head_dim(0), 256)
        self.assertEqual(cfg.head_dim(2), 512)
        self.assertEqual(cfg.rope_dim(0), 256)
        self.assertEqual(cfg.rope_dim(2), 512)
        self.assertEqual(cfg.rope_base(0), 10000.0)
        self.assertEqual(cfg.rope_base(2), 1000000.0)
        self.assertEqual(cfg.rope_scale(0), 1.0)
        self.assertEqual(cfg.rope_scale(2), 0.5)

    def test_wrong_architecture_raises(self) -> None:
        with self.assertRaises(ValueError):
            Gemma4Config.from_gguf_metadata({"general.architecture": "llama"})


# ---------------------------------------------------------------------------
# 3. Sampler Tests
# ---------------------------------------------------------------------------

class TestSampler(unittest.TestCase):
    def test_greedy_and_nan_safety(self) -> None:
        sampler = Sampler(SamplingParams(temperature=0.0))
        self.assertEqual(sampler.sample([0.1, 2.5, -1.0, 2.4]), 1)
        self.assertEqual(sampler.sample([float("nan"), -3.0, 1.2, float("nan")]), 2)

        # ctypes.c_float array compatibility
        c_arr = (ctypes.c_float * 4)(0.5, 0.2, 9.5, 1.0)
        self.assertEqual(sampler.sample(c_arr), 2)

    def test_deterministic_seed(self) -> None:
        logits = [0.2, 0.5, 0.8, 1.1, 0.9, 0.4, 0.7]
        s1 = Sampler(SamplingParams(temperature=0.9, top_k=0, top_p=1.0, min_p=0.0, seed=42))
        s2 = Sampler(SamplingParams(temperature=0.9, top_k=0, top_p=1.0, min_p=0.0, seed=42))
        draws1 = [s1.sample(logits) for _ in range(25)]
        draws2 = [s2.sample(logits) for _ in range(25)]
        self.assertEqual(draws1, draws2)
        self.assertGreater(len(set(draws1)), 1)

    def test_top_k_top_p_min_p_filtering(self) -> None:
        # top_k=2 should only ever sample from indices 3 (10.0) and 1 (9.8)
        logits = [0.0, 9.8, 0.1, 10.0, -5.0, 2.0]
        s_topk = Sampler(SamplingParams(temperature=1.0, top_k=2, top_p=1.0, min_p=0.0, seed=7))
        seen = {s_topk.sample(logits) for _ in range(50)}
        self.assertTrue(seen.issubset({1, 3}))

        # min_p=0.5 removes any candidate with prob < 0.5 * max_prob -> only index 0 survives
        logits_minp = [10.0, 5.0, 1.0, 0.0]
        s_minp = Sampler(SamplingParams(temperature=1.0, top_k=0, top_p=1.0, min_p=0.5, seed=9))
        for _ in range(20):
            self.assertEqual(s_minp.sample(logits_minp), 0)

        # top_p=0.6 with dominant logit -> always picks index 2
        logits_topp = [0.0, 0.0, 8.0, 0.0]
        s_topp = Sampler(SamplingParams(temperature=1.0, top_k=0, top_p=0.6, min_p=0.0, seed=11))
        for _ in range(20):
            self.assertEqual(s_topp.sample(logits_topp), 2)

    def test_repeat_penalty_and_non_mutation(self) -> None:
        # Positive logit gets divided by penalty; negative logit gets multiplied
        logits = array.array("f", [2.0, 1.5, -1.0])
        orig = list(logits)
        s = Sampler(SamplingParams(temperature=0.0, repeat_penalty=2.0, repeat_last_n=4))
        # Token 0 penalized: 2.0 / 2.0 = 1.0 < 1.5 -> token 1 wins
        self.assertEqual(s.sample(logits, recent_tokens=[0]), 1)
        # Input logits must never be mutated
        self.assertEqual(list(logits), orig)

        # Negative logits: token 0 is -0.5, token 1 is -0.8; penalize token 0 -> -1.0 < -0.8
        neg_logits = [-0.5, -0.8]
        self.assertEqual(s.sample(neg_logits, recent_tokens=[0]), 1)

        # repeat_last_n=1 ignores older token 0 when recent_tokens=[0, 2]
        s_win = Sampler(SamplingParams(temperature=0.0, repeat_penalty=2.0, repeat_last_n=1))
        self.assertEqual(s_win.sample(logits, recent_tokens=[0, 2]), 0)


# ---------------------------------------------------------------------------
# 4. Tokenizer & StreamingDecoder Tests
# ---------------------------------------------------------------------------

class TestTokenizerAndStreaming(unittest.TestCase):
    def test_streaming_decoder_multibyte_utf8(self) -> None:
        # Build a minimal vocab with byte tokens <0x00>..<0xFF> + control tokens
        tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<turn|>", "\u2581hi"]
        ttypes = [
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_UNKNOWN,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_NORMAL,
        ]
        for b in range(256):
            tokens.append(f"<0x{b:02X}>")
            ttypes.append(TOKEN_TYPE_BYTE)

        tok = Gemma4Tokenizer(tokens, ttypes, merges=())
        dec = StreamingDecoder(tok, skip_special=True)

        # Euro sign '€' is 3 UTF-8 bytes: 0xE2, 0x82, 0xAC
        euro_bytes = "€".encode("utf-8")
        euro_ids = [6 + b for b in euro_bytes]
        out_parts = [dec.decode(5)]  # " hi"
        for tid in euro_ids:
            out_parts.append(dec.decode(tid))
        out_parts.append(dec.flush())
        self.assertEqual("".join(out_parts), " hi€")
        self.assertTrue(tok.is_eog(1))
        self.assertTrue(tok.is_eog(4))


# ---------------------------------------------------------------------------
# 5. Synthetic Gemma 4 E2B-like End-to-End & Parity Tests
# ---------------------------------------------------------------------------

class TestSyntheticGemma4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.f32_path = Path(cls._tmpdir.name) / "synth_gemma4_f32.gguf"
        cls.bf16_path = Path(cls._tmpdir.name) / "synth_gemma4_bf16.gguf"
        cls.meta_f32 = build_synthetic_gemma4_gguf(cls.f32_path, GGMLType.F32, seed=101)
        cls.meta_bf16 = build_synthetic_gemma4_gguf(cls.bf16_path, GGMLType.BF16, seed=202)
        cls.has_native = find_native_library() is not None

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pure_prefill_plus_decode_matches_token_by_token(self) -> None:
        # 6 prompt tokens (> n_swa=4 to force SWA ring-buffer wrap!) + 2 decode tokens
        seq = [2, 6, 7, 10, 15, 22, 31, 40]
        with GGUFFile(self.f32_path) as gf:
            cfg = Gemma4Config.from_gguf_metadata(gf.metadata)

            # Path A: batch prefill (first 6 tokens) + 2 decode steps
            with PurePythonBackend(gf, cfg, max_ctx=32) as be_batch:
                logits_pf_batch = be_batch.forward(seq[:6], pos_start=0, compute_logits=True)
                logits_d1_batch = be_batch.forward([seq[6]], pos_start=6, compute_logits=True)
                logits_d2_batch = be_batch.forward([seq[7]], pos_start=7, compute_logits=True)

            # Path B: strictly 1-token-at-a-time sequential forward
            with PurePythonBackend(gf, cfg, max_ctx=32) as be_seq:
                logits_pf_seq = None
                for pos, tok in enumerate(seq[:6]):
                    logits_pf_seq = be_seq.forward([tok], pos_start=pos, compute_logits=(pos == 5))
                logits_d1_seq = be_seq.forward([seq[6]], pos_start=6, compute_logits=True)
                logits_d2_seq = be_seq.forward([seq[7]], pos_start=7, compute_logits=True)

        assert logits_pf_batch is not None and logits_pf_seq is not None
        assert logits_d1_batch is not None and logits_d1_seq is not None
        assert logits_d2_batch is not None and logits_d2_seq is not None

        for label, a, b in (
            ("prefill(6)", logits_pf_batch, logits_pf_seq),
            ("decode(pos=6)", logits_d1_batch, logits_d1_seq),
            ("decode(pos=7)", logits_d2_batch, logits_d2_seq),
        ):
            max_diff = max(abs(x - y) for x, y in zip(a, b))
            self.assertLess(
                max_diff,
                1e-5,
                f"PurePythonBackend batch vs sequential mismatch at {label}: max_abs_diff={max_diff}",
            )

    def _assert_native_matches_pure(
        self,
        model_path: Path,
        tol: float = 1e-4,
        *,
        ple_exact: bool = False,
    ) -> None:
        if not self.has_native:
            self.skipTest("gemma4_native shared library not available")

        # 6 prompt tokens (wraps n_swa=4!) + 3 decode steps
        seq = [2, 6, 7, 11, 18, 25, 33, 44, 51]
        with GGUFFile(model_path) as gf:
            cfg = Gemma4Config.from_gguf_metadata(gf.metadata)
            with (
                PurePythonBackend(gf, cfg, max_ctx=32) as be_pure,
                NativeBackend(gf, cfg, max_ctx=32, n_threads=2, ple_exact=ple_exact) as be_nat,
            ):
                p_pf = be_pure.forward(seq[:6], pos_start=0, compute_logits=True)
                n_pf = be_nat.forward(seq[:6], pos_start=0, compute_logits=True)
                assert p_pf is not None and n_pf is not None
                diff_pf = max(abs(a - b) for a, b in zip(p_pf, n_pf))
                self.assertLess(diff_pf, tol, f"Prefill parity failed ({model_path.name}): {diff_pf}")

                for pos in range(6, len(seq)):
                    p_dec = be_pure.forward([seq[pos]], pos_start=pos, compute_logits=True)
                    n_dec = be_nat.forward([seq[pos]], pos_start=pos, compute_logits=True)
                    assert p_dec is not None and n_dec is not None
                    diff_dec = max(abs(a - b) for a, b in zip(p_dec, n_dec))
                    self.assertLess(
                        diff_dec,
                        tol,
                        f"Decode pos={pos} parity failed ({model_path.name}): {diff_dec}",
                    )

                # Also check forward_argmax parity on fresh reset
                be_pure.reset_kv()
                be_nat.reset_kv()
                p_logits = be_pure.forward(seq[:6], pos_start=0, compute_logits=True)
                assert p_logits is not None
                p_best = max(range(len(p_logits)), key=p_logits.__getitem__)
                n_best = be_nat.forward_argmax(seq[:6], pos_start=0)
                self.assertEqual(n_best, p_best)

    def test_native_vs_pure_parity_f32(self) -> None:
        # Native backend compresses F32/BF16 PLE matrices to Q8_0 at load time
        # for bandwidth efficiency (~0.02-0.04 max logit delta, exact argmax).
        self._assert_native_matches_pure(self.f32_path, tol=0.05)

    def test_native_vs_pure_parity_bf16(self) -> None:
        self._assert_native_matches_pure(self.bf16_path, tol=0.05)

    def test_native_ple_exact_parity_f32(self) -> None:
        self._assert_native_matches_pure(self.f32_path, tol=1e-4, ple_exact=True)

    def test_native_ple_exact_parity_bf16(self) -> None:
        self._assert_native_matches_pure(self.bf16_path, tol=1e-4, ple_exact=True)

    def test_multiturn_kv_prefix_caching_parity(self) -> None:
        """Verify SWA-safe KV prefix caching matches fresh evaluation (< 1e-5 logit diff)."""
        sampling = SamplingParams(temperature=0.0)
        backends_to_test: list[tuple[str, bool]] = [("pure", False)]
        if self.has_native:
            backends_to_test.append(("native", True))

        for be_name, ple_exact in backends_to_test:
            with Gemma4Model(
                self.f32_path,
                backend=be_name,
                max_ctx=32,
                n_threads=2,
                ple_exact=ple_exact,
            ) as m_cached, Gemma4Model(
                self.f32_path,
                backend=be_name,
                max_ctx=32,
                n_threads=2,
                ple_exact=ple_exact,
            ) as m_fresh:
                # 1) Inside SWA window (n_swa = 4): prompt1 = 3 tokens, prompt2 = 4 tokens
                p1 = "hello"
                p2 = "hello world"
                m_cached.generate(p1, max_tokens=1, sampling=sampling, stop_on_eog=False)
                assert m_cached.last_stats is not None
                self.assertEqual(m_cached.last_stats.cached_prompt_tokens, 0)

                out_cached_short = m_cached.generate(
                    p2, max_tokens=4, sampling=sampling, stop_on_eog=False
                )
                assert m_cached.last_stats is not None
                self.assertGreater(m_cached.last_stats.cached_prompt_tokens, 0)

                m_fresh.reset()
                out_fresh_short = m_fresh.generate(
                    p2, max_tokens=4, sampling=sampling, stop_on_eog=False
                )
                self.assertEqual(out_cached_short, out_fresh_short)

                # 2) Across SWA wrap (> n_swa = 4): continue strictly forward from exact cached prefix
                m_cached.reset()
                p_long_1 = "hello world hello world"
                r1 = m_cached.generate(p_long_1, max_tokens=3, sampling=sampling, stop_on_eog=False)
                # Ensure KV cache length > n_swa (=4)
                self.assertGreater(len(m_cached._cached_tokens), m_cached.config.n_swa)

                # Exact continuation of the cached prompt + evaluated tokens
                # Build p_long_2 by extending the exact cached prefix with 2 new tokens
                cached_ids = list(m_cached._cached_tokens)
                p_long_2_ids = cached_ids + [6, 7]
                # Compare backend logits directly for bit-exactness (< 1e-5)
                reuse = m_cached._compute_prefix_reuse(p_long_2_ids, need_logits=True)
                self.assertEqual(reuse, len(cached_ids))
                logits_cached = m_cached.backend.forward(
                    p_long_2_ids[reuse:], reuse, compute_logits=True
                )
                m_fresh.reset()
                logits_fresh = m_fresh.backend.forward(
                    p_long_2_ids, 0, compute_logits=True
                )
                assert logits_cached is not None and logits_fresh is not None
                max_diff = max(abs(a - b) for a, b in zip(logits_cached, logits_fresh))
                self.assertLess(
                    max_diff,
                    1e-5,
                    f"KV prefix cache across SWA wrap diverged ({be_name}): max_diff={max_diff}",
                )

                # 3) Unsafe SWA truncation: cached length > n_swa, new prompt shares only partial prefix
                m_cached._cached_tokens = list(p_long_2_ids)
                # Diverge at position 2 (< len(cached_ids) > n_swa) -> must NOT reuse!
                p_diverged_ids = p_long_2_ids[:2] + [10, 11]
                self.assertEqual(
                    m_cached._compute_prefix_reuse(p_diverged_ids, need_logits=True),
                    0,
                )
                # And high-level generate on a diverged prompt after SWA wrap must reset & match fresh
                out_div_cached = m_cached.generate(
                    "hello the cat", max_tokens=3, sampling=sampling, stop_on_eog=False
                )
                assert m_cached.last_stats is not None
                self.assertEqual(m_cached.last_stats.cached_prompt_tokens, 0)
                m_fresh.reset()
                out_div_fresh = m_fresh.generate(
                    "hello the cat", max_tokens=3, sampling=sampling, stop_on_eog=False
                )
                self.assertEqual(out_div_cached, out_div_fresh)
                _ = r1

    def test_high_level_model_generate_and_stream(self) -> None:
        sampling = SamplingParams(temperature=0.0)

        with Gemma4Model(self.f32_path, backend="pure", max_ctx=32) as m_pure:
            self.assertEqual(m_pure.backend_name, "pure-python")
            self.assertGreaterEqual(m_pure.load_ms, 0.0)
            out_pure = m_pure.generate("hello world", max_tokens=6, sampling=sampling, stop_on_eog=False)
            stats_pure = m_pure.last_stats
            self.assertIsInstance(stats_pure, GenerationStats)
            assert stats_pure is not None
            self.assertEqual(stats_pure.generated_tokens, 6)
            self.assertGreater(stats_pure.prompt_tokens, 0)
            self.assertGreater(stats_pure.prefill_ms, 0.0)
            self.assertGreater(stats_pure.prompt_tps, 0.0)
            self.assertGreater(stats_pure.decode_tps, 0.0)

            streamed_pure = "".join(
                m_pure.stream_generate("hello world", max_tokens=6, sampling=sampling, stop_on_eog=False)
            )
            self.assertEqual(streamed_pure, out_pure)

        # Auto fallback when explicit lib_path does not exist
        with Gemma4Model(
            self.f32_path,
            backend="auto",
            max_ctx=32,
            lib_path=Path(self._tmpdir.name) / "nonexistent_blocked.dll",
        ) as m_fallback:
            self.assertEqual(m_fallback.backend_name, "pure-python")

        # Native high-level parity with pure
        if self.has_native:
            with Gemma4Model(self.f32_path, backend="native", max_ctx=32, n_threads=2) as m_nat:
                self.assertTrue(m_nat.backend_name.startswith("native-"))
                out_nat = m_nat.generate("hello world", max_tokens=6, sampling=sampling, stop_on_eog=False)
                streamed_nat = "".join(
                    m_nat.stream_generate("hello world", max_tokens=6, sampling=sampling, stop_on_eog=False)
                )
                self.assertEqual(out_nat, out_pure)
                self.assertEqual(streamed_nat, out_pure)
                assert m_nat.last_stats is not None
                self.assertEqual(m_nat.last_stats.generated_tokens, 6)

    def test_unified_http_server_openai_ollama_llama(self) -> None:
        import json
        import threading
        import urllib.request
        from gemma4 import create_server

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        with Gemma4Model(self.f32_path, backend="pure", max_ctx=32) as model:
            srv = create_server(model, host="127.0.0.1", port=0, model_name="gemma4:test")
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # Ollama root + health + tags + models
                self.assertEqual(opener.open(f"{base}/").read().decode(), "Ollama is running")
                health = json.loads(opener.open(f"{base}/health").read().decode())
                self.assertEqual(health["status"], "ok")
                tags = json.loads(opener.open(f"{base}/api/tags").read().decode())
                self.assertEqual(tags["models"][0]["name"], "gemma4:test")
                oai_models = json.loads(opener.open(f"{base}/v1/models").read().decode())
                self.assertEqual(oai_models["data"][0]["id"], "gemma4:test")

                # OpenAI /v1/chat/completions (non-streaming)
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemma4:test",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "temperature": 0.0,
                        "max_tokens": 4,
                        "stream": False,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                oai = json.loads(opener.open(req).read().decode())
                self.assertEqual(oai["object"], "chat.completion")
                self.assertIn("content", oai["choices"][0]["message"])

                # Ollama /api/chat (NDJSON stream)
                req2 = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({
                        "model": "gemma4:test",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "options": {"temperature": 0.0, "num_predict": 4},
                        "stream": True,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                lines = [json.loads(ln) for ln in opener.open(req2).read().decode().splitlines() if ln.strip()]
                self.assertTrue(lines[-1]["done"])

                # llama-server /completion
                req3 = urllib.request.Request(
                    f"{base}/completion",
                    data=json.dumps({"prompt": "hello world", "n_predict": 4, "temperature": 0.0}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                ls = json.loads(opener.open(req3).read().decode())
                self.assertIn("content", ls)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_server_auth_hardening_and_structured_output(self) -> None:
        import json
        import threading
        import urllib.error
        import urllib.request
        from gemma4 import create_server

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        json_gguf = Path(self._tmpdir.name) / "synth_gemma4_json.gguf"
        build_synthetic_gemma4_gguf(
            json_gguf, GGMLType.F32, seed=303, include_json_chars=True
        )

        api_key = "secret-test-key-42"
        simple_schema = {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "n": {"type": "integer", "minimum": 0, "maximum": 9},
            },
            "required": ["ok", "n"],
            "additionalProperties": False,
        }

        with Gemma4Model(json_gguf, backend="pure", max_ctx=128) as model:
            srv = create_server(
                model,
                host="127.0.0.1",
                port=0,
                model_name="gemma4:auth",
                api_key=api_key,
                max_body_bytes=512,
                request_timeout=30.0,
            )
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"

                # 1. Open endpoints (/ and /health) work WITHOUT auth
                self.assertEqual(opener.open(f"{base}/").read().decode(), "Ollama is running")
                health = json.loads(opener.open(f"{base}/health").read().decode())
                self.assertEqual(health["status"], "ok")

                # 2. Protected endpoints return 401 + WWW-Authenticate without/wrong key
                for headers in ({}, {"Authorization": "Bearer wrong-key"}, {"X-API-Key": "wrong"}):
                    req_unauth = urllib.request.Request(f"{base}/v1/models", headers=headers)
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        opener.open(req_unauth)
                    self.assertEqual(ctx.exception.code, 401)
                    self.assertEqual(ctx.exception.headers.get("WWW-Authenticate"), "Bearer")
                    err_body = json.loads(ctx.exception.read().decode())
                    self.assertEqual(err_body["error"]["code"], "invalid_api_key")

                # 3. Valid Authorization: Bearer and X-API-Key both succeed
                req_bearer = urllib.request.Request(
                    f"{base}/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                self.assertEqual(
                    json.loads(opener.open(req_bearer).read().decode())["data"][0]["id"],
                    "gemma4:auth",
                )
                req_xkey = urllib.request.Request(
                    f"{base}/api/tags",
                    headers={"X-API-Key": api_key},
                )
                self.assertEqual(
                    json.loads(opener.open(req_xkey).read().decode())["models"][0]["name"],
                    "gemma4:auth",
                )

                # 4. Oversized body returns 413 Payload Too Large
                big_payload = json.dumps({"prompt": "a" * 1024}).encode("utf-8")
                req_big = urllib.request.Request(
                    f"{base}/completion",
                    data=big_payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_big:
                    opener.open(req_big)
                self.assertEqual(ctx_big.exception.code, 413)

                # 5. OpenAI response_format=json_schema produces valid schema-conforming JSON
                req_oai_schema = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemma4:auth",
                        "messages": [{"role": "user", "content": "hello"}],
                        "temperature": 0.0,
                        "repeat_penalty": 1.5,
                        "max_tokens": 64,
                        "stream": False,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "status", "schema": simple_schema},
                        },
                    }).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                )
                oai_resp = json.loads(opener.open(req_oai_schema).read().decode())
                oai_content = oai_resp["choices"][0]["message"]["content"]
                oai_parsed = json.loads(oai_content)
                self.assertTrue(
                    validate_json_against_schema(oai_parsed, simple_schema),
                    f"OpenAI json_schema output invalid: {oai_content!r}",
                )

                # 6. Ollama format=<schema dict> produces valid schema-conforming JSON
                req_ollama_schema = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({
                        "model": "gemma4:auth",
                        "messages": [{"role": "user", "content": "hello"}],
                        "options": {"temperature": 0.0, "repeat_penalty": 1.5, "num_predict": 64},
                        "stream": False,
                        "format": simple_schema,
                    }).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-API-Key": api_key,
                    },
                )
                ol_resp = json.loads(opener.open(req_ollama_schema).read().decode())
                ol_content = ol_resp["message"]["content"]
                ol_parsed = json.loads(ol_content)
                self.assertTrue(
                    validate_json_against_schema(ol_parsed, simple_schema),
                    f"Ollama format schema output invalid: {ol_content!r}",
                )
            finally:
                srv.shutdown()
                srv.server_close()


# ---------------------------------------------------------------------------
# 5b. Structured Output / JsonSchemaConstraint Unit Tests
# ---------------------------------------------------------------------------

class TestStructuredOutput(unittest.TestCase):
    @staticmethod
    def _make_json_tokenizer() -> Gemma4Tokenizer:
        tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<turn|>"]
        ttypes = [
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_UNKNOWN,
            TOKEN_TYPE_CONTROL,
        ]
        # Single printable ASCII chars + common JSON/word tokens
        chars = [chr(c) for c in range(32, 127)]
        extras = [
            "true", "false", "null", "get_weather", "search_docs",
            "city", "unit", "query", "limit", "Paris", "celsius", "fahrenheit",
            "name", "address", "zip", "tags", "tool", "args",
        ]
        for piece in chars + extras:
            if piece not in tokens:
                tokens.append(piece)
                ttypes.append(TOKEN_TYPE_NORMAL)
        return Gemma4Tokenizer(tokens, ttypes, merges=())

    def _run_constrained_random_decode(
        self,
        tok: Gemma4Tokenizer,
        schema: dict[str, Any],
        *,
        seed: int = 123,
        max_steps: int = 128,
    ) -> Any:
        import json

        rng = random.Random(seed)
        constraint = compile_json_schema(tok, schema)
        self.assertIsInstance(constraint, TokenConstraint)
        self.assertIsInstance(constraint, JsonSchemaConstraint)
        constraint.reset()
        sampler = Sampler(SamplingParams(temperature=0.0))

        gen_ids: list[int] = []
        for _ in range(max_steps):
            allowed = constraint.allowed_token_ids()
            self.assertIsNotNone(allowed)
            assert allowed is not None
            self.assertGreater(len(allowed), 0)
            logits = [rng.uniform(-5.0, 5.0) for _ in range(tok.vocab_size)]
            # Bias EOG slightly upward once complete so random decode terminates cleanly
            if constraint.is_complete():
                logits[tok.eos_token_id] = 10.0
            tid = sampler.sample(logits, allowed_tokens=allowed)
            self.assertIn(tid, allowed)
            constraint.advance(tid)
            if tok.is_eog(tid):
                break
            gen_ids.append(tid)

        text = tok.decode(gen_ids, skip_special=True)
        parsed = json.loads(text)
        self.assertTrue(
            validate_json_against_schema(parsed, schema),
            f"Constrained output failed schema validation: {text!r}",
        )
        return parsed

    def test_nested_object_schema(self) -> None:
        tok = self._make_json_tokenizer()
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 12},
                "address": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "enum": ["Paris", "Berlin"]},
                        "zip": {"type": "integer", "minimum": 10, "maximum": 99},
                    },
                    "required": ["city", "zip"],
                    "additionalProperties": False,
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 6},
                    "minItems": 1,
                    "maxItems": 3,
                },
            },
            "required": ["name", "address", "tags"],
            "additionalProperties": False,
        }
        parsed = self._run_constrained_random_decode(tok, schema, seed=11)
        self.assertIn(parsed["address"]["city"], ("Paris", "Berlin"))
        self.assertGreaterEqual(parsed["address"]["zip"], 10)
        self.assertLessEqual(parsed["address"]["zip"], 99)
        self.assertGreaterEqual(len(parsed["tags"]), 1)

    def test_anyof_tool_calling_schema(self) -> None:
        tok = self._make_json_tokenizer()
        tool_schema = {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "tool": {"const": "get_weather"},
                        "args": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string", "minLength": 1, "maxLength": 10},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city", "unit"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["tool", "args"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "tool": {"const": "search_docs"},
                        "args": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "minLength": 1, "maxLength": 10},
                                "limit": {"type": "integer", "minimum": 1, "maximum": 5},
                            },
                            "required": ["query", "limit"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["tool", "args"],
                    "additionalProperties": False,
                },
            ]
        }
        parsed = self._run_constrained_random_decode(tok, tool_schema, seed=22)
        self.assertIn(parsed["tool"], ("get_weather", "search_docs"))

    def test_ref_defs_and_validator(self) -> None:
        tok = self._make_json_tokenizer()
        schema = {
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer", "minimum": 0, "maximum": 9},
                        "y": {"type": "integer", "minimum": 0, "maximum": 9},
                    },
                    "required": ["x", "y"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {
                "a": {"$ref": "#/$defs/Point"},
                "b": {"$ref": "#/$defs/Point"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        }
        parsed = self._run_constrained_random_decode(tok, schema, seed=33)
        self.assertIn("x", parsed["a"])
        self.assertIn("y", parsed["b"])

        # Explicit positive & negative validation checks
        self.assertTrue(
            validate_json_against_schema({"a": {"x": 1, "y": 2}, "b": {"x": 3, "y": 4}}, schema)
        )
        self.assertFalse(
            validate_json_against_schema({"a": {"x": 1}, "b": {"x": 3, "y": 4}}, schema)
        )
        self.assertFalse(
            validate_json_against_schema({"a": {"x": 99, "y": 2}, "b": {"x": 3, "y": 4}}, schema)
        )
        self.assertFalse(
            validate_json_against_schema({"a": {"x": True, "y": 2}, "b": {"x": 3, "y": 4}}, schema)
        )


# ---------------------------------------------------------------------------
# 6. Optional Real Gemma 4 E2B Integration Test
# ---------------------------------------------------------------------------

@unittest.skipUnless(
    REAL_MODEL_PATH.is_file(),
    f"Real Gemma 4 GGUF not found at {REAL_MODEL_PATH}",
)
class TestRealGemma4E2B(unittest.TestCase):
    def test_tokenizer_roundtrip_and_chat_paris(self) -> None:
        if find_native_library() is None:
            self.skipTest("gemma4_native shared library not available for real-model integration test")

        with Gemma4Model(REAL_MODEL_PATH, backend="native", max_ctx=512, n_threads=8) as model:
            tok = model.tokenizer
            for sample in (
                "The capital of France is Paris.",
                "Line 1\nLine 2\n\nLine 3",
                "Unicode: café, naïve, €100, 日本語!",
            ):
                ids = tok.encode(sample, add_bos=True)
                self.assertEqual(ids[0], tok.bos_token_id)
                decoded = tok.decode(ids, skip_special=True)
                self.assertEqual(decoded, sample)

            reply = model.chat(
                [{"role": "user", "content": "What is the capital of France? Reply with one short sentence."}],
                max_tokens=32,
                sampling=SamplingParams(temperature=0.0),
            )
            self.assertIn("Paris", reply, f"Expected 'Paris' in reply, got: {reply!r}")
            assert model.last_stats is not None
            self.assertGreater(model.last_stats.generated_tokens, 0)
            self.assertGreater(model.last_stats.prompt_tps, 0.0)

    def test_tool_calling_json_schema(self) -> None:
        import json

        if find_native_library() is None:
            self.skipTest("gemma4_native shared library not available for real-model integration test")

        tool_schema = {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "tool": {"const": "get_weather"},
                        "arguments": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string", "minLength": 1},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city", "unit"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["tool", "arguments"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "tool": {"const": "calculate"},
                        "arguments": {
                            "type": "object",
                            "properties": {
                                "expression": {"type": "string", "minLength": 1},
                            },
                            "required": ["expression"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["tool", "arguments"],
                    "additionalProperties": False,
                },
            ]
        }

        with Gemma4Model(REAL_MODEL_PATH, backend="native", max_ctx=512, n_threads=8) as model:
            reply = model.chat(
                [
                    {
                        "role": "user",
                        "content": (
                            "Call the get_weather tool for Paris in celsius. "
                            "Reply with ONLY a JSON object."
                        ),
                    }
                ],
                max_tokens=64,
                sampling=SamplingParams(temperature=0.0),
                json_schema=tool_schema,
            )
            parsed = json.loads(reply)
            self.assertTrue(
                validate_json_against_schema(parsed, tool_schema),
                f"Real Gemma 4 E2B tool-calling JSON invalid: {reply!r}",
            )
            self.assertEqual(parsed["tool"], "get_weather")
            self.assertIn("paris", parsed["arguments"]["city"].lower())
            self.assertEqual(parsed["arguments"]["unit"], "celsius")


if __name__ == "__main__":
    unittest.main()
