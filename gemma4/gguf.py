"""Zero-dependency GGUF v2/v3 parser and pure-Python GGML dequantizer.

Uses only the Python 3.9+ standard library (`struct`, `mmap`, `os`, `array`,
`ctypes`, `dataclasses`, `enum`, `pathlib`, `typing`).
"""

from __future__ import annotations

import array
import ctypes
import mmap
import os
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_SUPPORTED_VERSIONS = (2, 3)

# Precompiled little-endian struct formats for hot-path metadata parsing.
_STRUCT_U8 = struct.Struct("<B")
_STRUCT_I8 = struct.Struct("<b")
_STRUCT_U16 = struct.Struct("<H")
_STRUCT_I16 = struct.Struct("<h")
_STRUCT_U32 = struct.Struct("<I")
_STRUCT_I32 = struct.Struct("<i")
_STRUCT_U64 = struct.Struct("<Q")
_STRUCT_I64 = struct.Struct("<q")
_STRUCT_F32 = struct.Struct("<f")
_STRUCT_F64 = struct.Struct("<d")
_STRUCT_BOOL = struct.Struct("<?")
_STRUCT_HEADER = struct.Struct("<4sIQQ")

# Precompiled block structs for pure-Python dequantization.
_STRUCT_Q4_0 = struct.Struct("<e16B")
_STRUCT_Q4_1 = struct.Struct("<ee16B")
_STRUCT_Q5_0 = struct.Struct("<eI16B")
_STRUCT_Q5_1 = struct.Struct("<eeI16B")
_STRUCT_Q8_0 = struct.Struct("<e32b")
_STRUCT_Q4_K = struct.Struct("<ee12B128B")
_STRUCT_Q5_K = struct.Struct("<ee12B32B128B")
_STRUCT_Q6_K = struct.Struct("<128B64B16be")


class GGUFValueType(IntEnum):
    """GGUF metadata value types (matches `enum gguf_type` in gguf.h)."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# Scalar GGUF metadata type -> (Struct, format_char, item_size_bytes)
_SCALAR_META_INFO: dict[int, tuple[struct.Struct, str, int]] = {
    GGUFValueType.UINT8: (_STRUCT_U8, "B", 1),
    GGUFValueType.INT8: (_STRUCT_I8, "b", 1),
    GGUFValueType.UINT16: (_STRUCT_U16, "H", 2),
    GGUFValueType.INT16: (_STRUCT_I16, "h", 2),
    GGUFValueType.UINT32: (_STRUCT_U32, "I", 4),
    GGUFValueType.INT32: (_STRUCT_I32, "i", 4),
    GGUFValueType.FLOAT32: (_STRUCT_F32, "f", 4),
    GGUFValueType.BOOL: (_STRUCT_BOOL, "?", 1),
    GGUFValueType.UINT64: (_STRUCT_U64, "Q", 8),
    GGUFValueType.INT64: (_STRUCT_I64, "q", 8),
    GGUFValueType.FLOAT64: (_STRUCT_F64, "d", 8),
}


class GGMLType(IntEnum):
    """Exact GGML tensor data type IDs (matches `enum ggml_type` in ggml.h)."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43

    @property
    def block_size(self) -> int:
        """Number of elements per quantization block (1 for unquantized types)."""
        return _GGML_TYPE_TRAITS[self][0]

    @property
    def type_size(self) -> int:
        """Size in bytes of one block (or one element when block_size == 1)."""
        return _GGML_TYPE_TRAITS[self][1]

    @property
    def is_quantized(self) -> bool:
        """Whether this type uses block quantization."""
        return _GGML_TYPE_TRAITS[self][0] > 1


# Mapping: GGMLType -> (block_size, type_size_in_bytes)
# Verified against ggml-common.h and type_traits in ggml.c (QK_K = 256).
_GGML_TYPE_TRAITS: dict[GGMLType, tuple[int, int]] = {
    GGMLType.F32: (1, 4),
    GGMLType.F16: (1, 2),
    GGMLType.Q4_0: (32, 18),      # 2 + 32/2
    GGMLType.Q4_1: (32, 20),      # 4 + 32/2
    GGMLType.Q5_0: (32, 22),      # 2 + 4 + 32/2
    GGMLType.Q5_1: (32, 24),      # 4 + 4 + 32/2
    GGMLType.Q8_0: (32, 34),      # 2 + 32
    GGMLType.Q8_1: (32, 36),      # 4 + 32
    GGMLType.Q2_K: (256, 84),     # 16 + 64 + 4
    GGMLType.Q3_K: (256, 110),    # 32 + 64 + 12 + 2
    GGMLType.Q4_K: (256, 144),    # 4 + 12 + 128
    GGMLType.Q5_K: (256, 176),    # 4 + 12 + 32 + 128
    GGMLType.Q6_K: (256, 210),    # 128 + 64 + 16 + 2
    GGMLType.Q8_K: (256, 292),    # 4 + 256 + 32
    GGMLType.IQ2_XXS: (256, 66),  # 2 + 64
    GGMLType.IQ2_XS: (256, 74),   # 2 + 64 + 8
    GGMLType.IQ3_XXS: (256, 98),  # 2 + 96
    GGMLType.IQ1_S: (256, 50),    # 2 + 32 + 16
    GGMLType.IQ4_NL: (32, 18),    # 2 + 16
    GGMLType.IQ3_S: (256, 110),   # 2 + 64 + 8 + 32 + 4
    GGMLType.IQ2_S: (256, 82),    # 2 + 64 + 8 + 8
    GGMLType.IQ4_XS: (256, 136),  # 2 + 2 + 4 + 128
    GGMLType.I8: (1, 1),
    GGMLType.I16: (1, 2),
    GGMLType.I32: (1, 4),
    GGMLType.I64: (1, 8),
    GGMLType.F64: (1, 8),
    GGMLType.IQ1_M: (256, 56),    # 32 + 16 + 8
    GGMLType.BF16: (1, 2),
    GGMLType.TQ1_0: (256, 54),    # 48 + 4 + 2
    GGMLType.TQ2_0: (256, 66),    # 64 + 2
    GGMLType.MXFP4: (32, 17),     # 1 + 16
    GGMLType.NVFP4: (64, 36),     # 4 + 32
    GGMLType.Q1_0: (128, 18),     # 2 + 16
    GGMLType.Q2_0: (64, 18),      # 2 + 16
    GGMLType.F8_E4M3: (1, 1),
}

BLOCK_SIZE: dict[GGMLType, int] = {t: v[0] for t, v in _GGML_TYPE_TRAITS.items()}
TYPE_SIZE: dict[GGMLType, int] = {t: v[1] for t, v in _GGML_TYPE_TRAITS.items()}


def block_size(ggml_type: Union[GGMLType, int]) -> int:
    """Return the block size (elements per block) for a GGMLType."""
    return _GGML_TYPE_TRAITS[GGMLType(ggml_type)][0]


def type_size(ggml_type: Union[GGMLType, int]) -> int:
    """Return the byte size per block for a GGMLType."""
    return _GGML_TYPE_TRAITS[GGMLType(ggml_type)][1]


def tensor_nbytes(dims: tuple[int, ...], ggml_type: GGMLType) -> int:
    """Compute exact byte size of a GGML tensor from its dimensions and type.

    In GGML, `dims[0]` (`ne[0]`) is the innermost contiguous dimension along
    which quantization blocks are laid out.
    """
    bs, ts = _GGML_TYPE_TRAITS[ggml_type]
    if not dims:
        if bs != 1:
            raise ValueError(f"Scalar tensor cannot use quantized type {ggml_type.name}")
        return ts
    ne0 = dims[0]
    if ne0 % bs != 0:
        raise ValueError(
            f"Innermost dimension ne[0]={ne0} is not divisible by "
            f"block_size={bs} for {ggml_type.name}"
        )
    row_bytes = (ne0 // bs) * ts
    n_rows = 1
    for d in dims[1:]:
        n_rows *= d
    return row_bytes * n_rows


@dataclass(frozen=True)
class TensorInfo:
    """Descriptor for a single tensor stored in a GGUF file."""

    name: str
    dims: tuple[int, ...]  # GGUF order: ne[0] is innermost/contiguous dimension
    ggml_type: GGMLType
    offset: int            # Byte offset relative to GGUFFile.data_offset
    abs_offset: int        # Absolute byte offset from start of file
    nbytes: int            # Exact byte length of tensor data

    @property
    def nelements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_rows(self) -> int:
        """Number of contiguous rows (product of dims[1:], 1 for 1D tensors)."""
        n = 1
        for d in self.dims[1:]:
            n *= d
        return n

    @property
    def row_nbytes(self) -> int:
        """Byte length of a single contiguous row of length `dims[0]`."""
        bs, ts = _GGML_TYPE_TRAITS[self.ggml_type]
        ne0 = self.dims[0] if self.dims else 1
        return (ne0 // bs) * ts


# CPython buffer protocol struct for obtaining the base address of a read-only mmap.
class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def _get_readonly_buffer_address(obj: Any) -> int:
    """Return the raw memory address of a Python buffer object (even if read-only)."""
    py_buf = _PyBuffer()
    rc = ctypes.pythonapi.PyObject_GetBuffer(
        ctypes.py_object(obj), ctypes.byref(py_buf), ctypes.c_int(0)
    )
    if rc != 0:
        raise RuntimeError("Failed to query buffer address via PyObject_GetBuffer")
    try:
        addr = py_buf.buf
        if not addr:
            raise RuntimeError("Buffer returned NULL pointer")
        return int(addr)
    finally:
        ctypes.pythonapi.PyBuffer_Release(ctypes.byref(py_buf))


def _decode_utf8(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", "replace")


def _read_string(buf: mmap.mmap, pos: int) -> tuple[str, int]:
    slen = _STRUCT_U64.unpack_from(buf, pos)[0]
    pos += 8
    end = pos + slen
    return _decode_utf8(buf[pos:end]), end


def _read_value(buf: mmap.mmap, pos: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUFValueType.STRING:
        return _read_string(buf, pos)

    if vtype == GGUFValueType.ARRAY:
        elem_type = _STRUCT_U32.unpack_from(buf, pos)[0]
        count = _STRUCT_U64.unpack_from(buf, pos + 4)[0]
        pos += 12

        if elem_type == GGUFValueType.STRING:
            # Hot path for tokenizer.ggml.tokens (262k) & merges (515k).
            # Local bindings eliminate global/attribute lookups in the tight loop.
            unpack_u64 = _STRUCT_U64.unpack_from
            out: list[str] = [None] * count  # type: ignore[list-item]
            try:
                for i in range(count):
                    slen = unpack_u64(buf, pos)[0]
                    pos += 8
                    end = pos + slen
                    out[i] = buf[pos:end].decode("utf-8")
                    pos = end
            except UnicodeDecodeError:
                # Re-decode current element with replacement and continue safely.
                out[i] = buf[pos:end].decode("utf-8", "replace")
                pos = end
                for j in range(i + 1, count):
                    slen = unpack_u64(buf, pos)[0]
                    pos += 8
                    end = pos + slen
                    out[j] = buf[pos:end].decode("utf-8", "replace")
                    pos = end
            return out, pos

        scalar = _SCALAR_META_INFO.get(elem_type)
        if scalar is not None:
            _, fmt_char, item_size = scalar
            byte_len = count * item_size
            if count == 0:
                return [], pos
            vals = list(struct.unpack_from(f"<{count}{fmt_char}", buf, pos))
            return vals, pos + byte_len

        if elem_type == GGUFValueType.ARRAY:
            # Nested arrays.
            nested: list[Any] = [None] * count
            for i in range(count):
                nested[i], pos = _read_value(buf, pos, GGUFValueType.ARRAY)
            return nested, pos

        raise ValueError(f"Unknown GGUF array element type: {elem_type}")

    scalar = _SCALAR_META_INFO.get(vtype)
    if scalar is not None:
        st, _, item_size = scalar
        return st.unpack_from(buf, pos)[0], pos + item_size

    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _get_scale_min_k4(j: int, scales: tuple[int, ...]) -> tuple[int, int]:
    """Unpack 6-bit scale and min for sub-block `j` in Q4_K / Q5_K.

    Exact port of `get_scale_min_k4` in `ggml-quants.c`.
    """
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc, m


def dequantize_bytes_f32(
    buf: Union[memoryview, bytes, bytearray],
    ggml_type: GGMLType,
    n_elements: int,
) -> array.array:
    """Dequantize raw tensor/row bytes into an `array('f')` of float32 values.

    Matches exact formulas in `ggml-quants.c` and `ggml.c`.
    Supports: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
    """
    if n_elements == 0:
        return array.array("f")

    if ggml_type == GGMLType.F32:
        out = array.array("f")
        out.frombytes(buf[: n_elements * 4])
        return out

    if ggml_type == GGMLType.F16:
        vals = struct.unpack_from(f"<{n_elements}e", buf, 0)
        return array.array("f", vals)

    if ggml_type == GGMLType.BF16:
        # BF16 bits occupy the upper 16 bits of IEEE-754 float32.
        u16s = struct.unpack_from(f"<{n_elements}H", buf, 0)
        u32s = array.array("I", (u << 16 for u in u16s))
        out = array.array("f")
        out.frombytes(u32s.tobytes())
        return out

    if ggml_type == GGMLType.Q4_0:
        qk = 32
        if n_elements % qk != 0:
            raise ValueError(f"Q4_0 element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q4_0.unpack_from
        offset = 0
        for i in range(nb):
            vals = unpack(buf, offset)
            offset += 18
            d = vals[0]
            base = i * 32
            for j in range(16):
                q = vals[1 + j]
                out[base + j] = ((q & 0x0F) - 8) * d
                out[base + j + 16] = ((q >> 4) - 8) * d
        return out

    if ggml_type == GGMLType.Q4_1:
        qk = 32
        if n_elements % qk != 0:
            raise ValueError(f"Q4_1 element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q4_1.unpack_from
        offset = 0
        for i in range(nb):
            vals = unpack(buf, offset)
            offset += 20
            d = vals[0]
            m = vals[1]
            base = i * 32
            for j in range(16):
                q = vals[2 + j]
                out[base + j] = (q & 0x0F) * d + m
                out[base + j + 16] = (q >> 4) * d + m
        return out

    if ggml_type == GGMLType.Q5_0:
        qk = 32
        if n_elements % qk != 0:
            raise ValueError(f"Q5_0 element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q5_0.unpack_from
        offset = 0
        for i in range(nb):
            vals = unpack(buf, offset)
            offset += 22
            d = vals[0]
            qh = vals[1]
            base = i * 32
            for j in range(16):
                xh0 = ((qh >> j) << 4) & 0x10
                xh1 = (qh >> (j + 12)) & 0x10
                q = vals[2 + j]
                x0 = ((q & 0x0F) | xh0) - 16
                x1 = ((q >> 4) | xh1) - 16
                out[base + j] = x0 * d
                out[base + j + 16] = x1 * d
        return out

    if ggml_type == GGMLType.Q5_1:
        qk = 32
        if n_elements % qk != 0:
            raise ValueError(f"Q5_1 element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q5_1.unpack_from
        offset = 0
        for i in range(nb):
            vals = unpack(buf, offset)
            offset += 24
            d = vals[0]
            m = vals[1]
            qh = vals[2]
            base = i * 32
            for j in range(16):
                xh0 = ((qh >> j) << 4) & 0x10
                xh1 = (qh >> (j + 12)) & 0x10
                q = vals[3 + j]
                x0 = (q & 0x0F) | xh0
                x1 = (q >> 4) | xh1
                out[base + j] = x0 * d + m
                out[base + j + 16] = x1 * d + m
        return out

    if ggml_type == GGMLType.Q8_0:
        qk = 32
        if n_elements % qk != 0:
            raise ValueError(f"Q8_0 element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q8_0.unpack_from
        offset = 0
        for i in range(nb):
            vals = unpack(buf, offset)
            offset += 34
            d = vals[0]
            base = i * 32
            for j in range(32):
                out[base + j] = vals[1 + j] * d
        return out

    if ggml_type == GGMLType.Q4_K:
        qk = 256
        if n_elements % qk != 0:
            raise ValueError(f"Q4_K element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q4_K.unpack_from
        offset = 0
        y_idx = 0
        for _ in range(nb):
            vals = unpack(buf, offset)
            offset += 144
            d = vals[0]
            dmin = vals[1]
            scales = vals[2:14]
            qs = vals[14:142]
            is_idx = 0
            q_off = 0
            for _ in range(4):
                sc1, m1 = _get_scale_min_k4(is_idx, scales)
                d1 = d * sc1
                min1 = dmin * m1
                sc2, m2 = _get_scale_min_k4(is_idx + 1, scales)
                d2 = d * sc2
                min2 = dmin * m2
                for l in range(32):
                    out[y_idx] = d1 * (qs[q_off + l] & 0x0F) - min1
                    y_idx += 1
                for l in range(32):
                    out[y_idx] = d2 * (qs[q_off + l] >> 4) - min2
                    y_idx += 1
                q_off += 32
                is_idx += 2
        return out

    if ggml_type == GGMLType.Q5_K:
        qk = 256
        if n_elements % qk != 0:
            raise ValueError(f"Q5_K element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q5_K.unpack_from
        offset = 0
        y_idx = 0
        for _ in range(nb):
            vals = unpack(buf, offset)
            offset += 176
            d = vals[0]
            dmin = vals[1]
            scales = vals[2:14]
            qh = vals[14:46]
            ql = vals[46:174]
            is_idx = 0
            ql_off = 0
            u1 = 1
            u2 = 2
            for _ in range(4):
                sc1, m1 = _get_scale_min_k4(is_idx, scales)
                d1 = d * sc1
                min1 = dmin * m1
                sc2, m2 = _get_scale_min_k4(is_idx + 1, scales)
                d2 = d * sc2
                min2 = dmin * m2
                for l in range(32):
                    hi = 16 if (qh[l] & u1) else 0
                    out[y_idx] = d1 * ((ql[ql_off + l] & 0x0F) + hi) - min1
                    y_idx += 1
                for l in range(32):
                    hi = 16 if (qh[l] & u2) else 0
                    out[y_idx] = d2 * ((ql[ql_off + l] >> 4) + hi) - min2
                    y_idx += 1
                ql_off += 32
                is_idx += 2
                u1 <<= 2
                u2 <<= 2
        return out

    if ggml_type == GGMLType.Q6_K:
        qk = 256
        if n_elements % qk != 0:
            raise ValueError(f"Q6_K element count {n_elements} must be divisible by {qk}")
        nb = n_elements // qk
        out = array.array("f", [0.0]) * n_elements
        unpack = _STRUCT_Q6_K.unpack_from
        offset = 0
        y_base = 0
        for _ in range(nb):
            vals = unpack(buf, offset)
            offset += 210
            ql = vals[0:128]
            qh = vals[128:192]
            sc = vals[192:208]
            d = vals[208]
            ql_off = 0
            qh_off = 0
            sc_off = 0
            for _ in range(2):
                for l in range(32):
                    is_idx = l >> 4
                    ql0 = ql[ql_off + l]
                    ql1 = ql[ql_off + l + 32]
                    qhv = qh[qh_off + l]
                    q1 = ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32
                    q2 = ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32
                    q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32
                    q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32
                    out[y_base + l + 0] = d * sc[sc_off + is_idx + 0] * q1
                    out[y_base + l + 32] = d * sc[sc_off + is_idx + 2] * q2
                    out[y_base + l + 64] = d * sc[sc_off + is_idx + 4] * q3
                    out[y_base + l + 96] = d * sc[sc_off + is_idx + 6] * q4
                y_base += 128
                ql_off += 64
                qh_off += 32
                sc_off += 8
        return out

    raise NotImplementedError(f"Pure-Python dequantization not implemented for {ggml_type.name}")


class GGUFFile:
    """Memory-mapped GGUF v2/v3 file reader.

    Supports context manager usage (`with GGUFFile(path) as f:`) and explicit
    `.close()`. Tensor slices returned by `get_tensor_bytes` and
    `get_tensor_row_bytes` are zero-copy `memoryview` objects backed by the
    read-only mmap; drop any retained slices before calling `.close()`.
    """

    def __init__(self, path: Union[str, os.PathLike[str]]) -> None:
        self.file_path: str = os.fspath(Path(path))
        self.version: int = 0
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, TensorInfo] = {}

        self._file: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self._mv: Optional[memoryview] = None
        self._mmap_base_addr: Optional[int] = None
        self._closed: bool = False

        try:
            self._open_and_parse()
        except Exception:
            self.close()
            raise

    def _open_and_parse(self) -> None:
        f = open(self.file_path, "rb")
        self._file = f
        file_size = os.fstat(f.fileno()).st_size
        if file_size < _STRUCT_HEADER.size:
            raise ValueError(
                f"File too small ({file_size} bytes) to be a valid GGUF file: {self.file_path}"
            )

        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._mm = mm
        self._mv = memoryview(mm)

        # Header: magic(4s), version(u32), n_tensors(u64), n_kv(u64)
        magic, version, n_tensors, n_kv = _STRUCT_HEADER.unpack_from(mm, 0)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} (expected {GGUF_MAGIC!r})")
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported GGUF version {version} (supported: {GGUF_SUPPORTED_VERSIONS})"
            )
        self.version = version

        pos = _STRUCT_HEADER.size
        metadata = self.metadata
        unpack_u32 = _STRUCT_U32.unpack_from
        unpack_u64 = _STRUCT_U64.unpack_from

        # Metadata key-value pairs.
        for _ in range(n_kv):
            key, pos = _read_string(mm, pos)
            vtype = unpack_u32(mm, pos)[0]
            pos += 4
            val, pos = _read_value(mm, pos, vtype)
            metadata[key] = val

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0:
            raise ValueError(f"Invalid general.alignment: {alignment}")
        self.alignment = alignment

        # Tensor infos (parsed in two passes so abs_offset uses final data_offset).
        raw_tensors: list[tuple[str, tuple[int, ...], GGMLType, int, int]] = []
        for _ in range(n_tensors):
            name, pos = _read_string(mm, pos)
            n_dims = unpack_u32(mm, pos)[0]
            pos += 4
            if n_dims == 0:
                dims: tuple[int, ...] = ()
            else:
                dims = struct.unpack_from(f"<{n_dims}Q", mm, pos)
                pos += 8 * n_dims
            raw_type = unpack_u32(mm, pos)[0]
            rel_offset = unpack_u64(mm, pos + 4)[0]
            pos += 12
            ggml_type = GGMLType(raw_type)
            nbytes = tensor_nbytes(dims, ggml_type)
            raw_tensors.append((name, dims, ggml_type, rel_offset, nbytes))

        # Tensor data starts at `pos` aligned up to `general.alignment`.
        if n_tensors > 0:
            rem = pos % alignment
            if rem != 0:
                pos += alignment - rem
        self.data_offset = pos

        tensors = self.tensors
        for name, dims, ggml_type, rel_offset, nbytes in raw_tensors:
            abs_offset = pos + rel_offset
            if abs_offset + nbytes > file_size:
                raise ValueError(
                    f"Tensor {name!r} extends past EOF "
                    f"({abs_offset} + {nbytes} > {file_size})"
                )
            tensors[name] = TensorInfo(
                name=name,
                dims=dims,
                ggml_type=ggml_type,
                offset=rel_offset,
                abs_offset=abs_offset,
                nbytes=nbytes,
            )

    def _ensure_open(self) -> memoryview:
        if self._closed or self._mv is None:
            raise ValueError("I/O operation on closed GGUFFile")
        return self._mv

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Return metadata value for `key`, or `default` if absent."""
        return self.metadata.get(key, default)

    def get_tensor_bytes(self, name: str) -> memoryview:
        """Return a zero-copy `memoryview` slice covering tensor `name`."""
        mv = self._ensure_open()
        info = self.tensors[name]
        return mv[info.abs_offset : info.abs_offset + info.nbytes]

    def get_tensor_row_bytes(self, name: str, row_idx: int) -> memoryview:
        """Return a zero-copy `memoryview` slice for a single row of tensor `name`.

        For a 2D tensor with GGUF dims `(ne[0], ne[1])`, `ne[0]` is the row
        length (elements per contiguous row) and `ne[1]` is the row count.
        Supports negative indexing like Python sequences.
        """
        mv = self._ensure_open()
        info = self.tensors[name]
        n_rows = info.n_rows
        if row_idx < 0:
            row_idx += n_rows
        if row_idx < 0 or row_idx >= n_rows:
            raise IndexError(
                f"Row index {row_idx} out of range for tensor {name!r} with {n_rows} rows"
            )
        row_nbytes = info.row_nbytes
        start = info.abs_offset + row_idx * row_nbytes
        return mv[start : start + row_nbytes]

    def tensor_pointer(self, name: str) -> int:
        """Return the raw virtual memory address of tensor `name` inside the mmap.

        Works on read-only mmaps via CPython's buffer protocol. The pointer is
        valid only while this `GGUFFile` remains open.
        """
        self._ensure_open()
        info = self.tensors[name]
        if self._mmap_base_addr is None:
            self._mmap_base_addr = _get_readonly_buffer_address(self._mm)
        return self._mmap_base_addr + info.abs_offset

    def dequantize_f32(self, name: str, row_idx: Optional[int] = None) -> array.array:
        """Dequantize a full tensor or a single row to a float32 `array('f')`.

        Args:
            name: Tensor name in `self.tensors`.
            row_idx: If given, dequantize only that contiguous row (length `dims[0]`).
                     If None, dequantize the entire tensor.
        """
        info = self.tensors[name]
        if row_idx is not None:
            raw = self.get_tensor_row_bytes(name, row_idx)
            n_elems = info.dims[0] if info.dims else 1
        else:
            raw = self.get_tensor_bytes(name)
            n_elems = info.nelements
        try:
            return dequantize_bytes_f32(raw, info.ggml_type, n_elems)
        finally:
            raw.release()

    def close(self) -> None:
        """Release the memoryview, close the mmap, and close the file handle."""
        if self._closed:
            return
        self._closed = True
        self._mmap_base_addr = None
        if self._mv is not None:
            try:
                self._mv.release()
            except BufferError:
                pass
            self._mv = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                # External memoryview slices from get_tensor_bytes() are still
                # alive; dropping self._mm lets GC unmap once they are released.
                pass
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> GGUFFile:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return (
            f"GGUFFile({self.file_path!r}, version={self.version}, "
            f"tensors={len(self.tensors)}, kv={len(self.metadata)}, {state})"
        )
