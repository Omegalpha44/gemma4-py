"""Native C/SIMD ctypes backend for Gemma 4 (zero external dependencies, zero .exe).

Loads ``gemma4/bin/gemma4_native.dll`` (Windows) or ``gemma4/bin/libgemma4_native.so``
(Linux/macOS) via Python's built-in ``ctypes``. The native library is linked with
a static C runtime (only ``KERNEL32.dll`` on Windows) and uses runtime CPUID
dispatch (AVX-512 VNNI -> AVX-512 -> AVX2+FMA -> Scalar).
"""

from __future__ import annotations

import array
import ctypes
import os
import platform
from pathlib import Path
from typing import Optional, Sequence

from .config import Gemma4Config
from .gguf import GGUFFile

_UINT64_MAX = (1 << 64) - 1


class _TensorDesc(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint64),
        ("type", ctypes.c_int32),
        ("ne0", ctypes.c_int32),
        ("ne1", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class _LayerDesc(ctypes.Structure):
    _fields_ = [
        ("is_swa", ctypes.c_int32),
        ("n_ff", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("n_head", ctypes.c_int32),
        ("n_head_kv", ctypes.c_int32),
        ("kv_src", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("attn_norm", _TensorDesc),
        ("attn_q", _TensorDesc),
        ("attn_k", _TensorDesc),
        ("attn_v", _TensorDesc),
        ("attn_output", _TensorDesc),
        ("attn_q_norm", _TensorDesc),
        ("attn_k_norm", _TensorDesc),
        ("post_attention_norm", _TensorDesc),
        ("ffn_norm", _TensorDesc),
        ("ffn_gate", _TensorDesc),
        ("ffn_up", _TensorDesc),
        ("ffn_down", _TensorDesc),
        ("post_ffw_norm", _TensorDesc),
        ("inp_gate", _TensorDesc),
        ("proj", _TensorDesc),
        ("post_norm", _TensorDesc),
        ("layer_output_scale", _TensorDesc),
    ]


class _ModelDesc(ctypes.Structure):
    _fields_ = [
        ("n_vocab", ctypes.c_int32),
        ("n_embd", ctypes.c_int32),
        ("n_layer", ctypes.c_int32),
        ("n_layer_kv_from_start", ctypes.c_int32),
        ("n_embd_per_layer", ctypes.c_int32),
        ("n_swa", ctypes.c_int32),
        ("rope_dim_swa", ctypes.c_int32),
        ("rope_dim_full", ctypes.c_int32),
        ("rms_eps", ctypes.c_float),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_base_swa", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("final_logit_softcapping", ctypes.c_float),
        ("ple_exact", ctypes.c_int32),
        ("token_embd", _TensorDesc),
        ("output_norm", _TensorDesc),
        ("output_weight", _TensorDesc),
        ("rope_freqs", _TensorDesc),
        ("per_layer_token_embd", _TensorDesc),
        ("per_layer_model_proj", _TensorDesc),
        ("per_layer_proj_norm", _TensorDesc),
        ("layers", ctypes.POINTER(_LayerDesc)),
    ]


def find_native_library(explicit_path: Optional[str | os.PathLike[str]] = None) -> Optional[Path]:
    """Locate the prebuilt ``gemma4_native`` shared library, or return ``None``."""
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None

    env_path = os.environ.get("GEMMA4_NATIVE_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    sys_name = platform.system().lower()
    if sys_name == "windows":
        lib_names = ("gemma4_native.dll",)
    elif sys_name == "darwin":
        lib_names = ("libgemma4_native.dylib", "gemma4_native.dylib")
    else:
        lib_names = ("libgemma4_native.so", "gemma4_native.so")

    pkg_dir = Path(__file__).resolve().parent
    search_dirs = (
        pkg_dir / "bin",
        pkg_dir,
        pkg_dir.parent / "native" / "build",
    )
    for d in search_dirs:
        for name in lib_names:
            cand = d / name
            if cand.is_file():
                return cand
    return None


def _load_cdll(lib_path: Path) -> ctypes.CDLL:
    dll = ctypes.CDLL(str(lib_path))

    dll.gemma4_cpu_caps.argtypes = []
    dll.gemma4_cpu_caps.restype = ctypes.c_char_p

    dll.gemma4_last_error.argtypes = []
    dll.gemma4_last_error.restype = ctypes.c_char_p

    dll.gemma4_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_ModelDesc),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    dll.gemma4_create.restype = ctypes.c_void_p

    dll.gemma4_free.argtypes = [ctypes.c_void_p]
    dll.gemma4_free.restype = None

    dll.gemma4_reset_kv.argtypes = [ctypes.c_void_p]
    dll.gemma4_reset_kv.restype = None

    dll.gemma4_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    dll.gemma4_forward.restype = ctypes.c_int32

    dll.gemma4_forward_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    dll.gemma4_forward_argmax.restype = ctypes.c_int32

    dll.gemma4_get_last_timing.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    dll.gemma4_get_last_timing.restype = ctypes.c_int32

    return dll


def _tensor_desc(gguf: GGUFFile, name: str) -> _TensorDesc:
    info = gguf.tensors.get(name)
    if info is None:
        return _TensorDesc(_UINT64_MAX, -1, 0, 0, 0)
    ne0 = info.dims[0] if len(info.dims) >= 1 else 1
    ne1 = info.dims[1] if len(info.dims) >= 2 else 1
    return _TensorDesc(int(info.abs_offset), int(info.ggml_type), int(ne0), int(ne1), 0)


def _default_thread_count() -> int:
    # Physical cores are optimal for memory-bandwidth-bound LLM decode on SMT CPUs
    n = os.cpu_count() or 4
    return max(1, n // 2) if n >= 8 else max(1, n)


class NativeBackend:
    """High-speed Gemma 4 CPU backend backed by ``gemma4_native.dll`` via ``ctypes``."""

    def __init__(
        self,
        gguf: GGUFFile,
        config: Gemma4Config,
        max_ctx: int = 2048,
        n_threads: Optional[int] = None,
        lib_path: Optional[str | os.PathLike[str]] = None,
        ple_exact: bool = False,
    ) -> None:
        resolved = find_native_library(lib_path)
        if resolved is None:
            raise FileNotFoundError(
                "Could not locate gemma4_native shared library. "
                "Build it with native/build_win.ps1 or use backend='pure'."
            )

        self._dll = _load_cdll(resolved)
        self._lib_path = resolved
        self._config = config
        self._max_ctx = int(max_ctx)
        self._n_threads = int(n_threads) if n_threads and n_threads > 0 else _default_thread_count()
        self._ple_exact = bool(ple_exact)
        self._caps = self._dll.gemma4_cpu_caps().decode("utf-8", errors="replace")
        self._ctx: Optional[int] = None
        self._logits_buf = (ctypes.c_float * config.n_vocab)()

        layers_arr = (_LayerDesc * config.n_layer)()
        for il in range(config.n_layer):
            has_kv = config.has_kv(il)
            kv_src = -1 if has_kv else config.kv_source(il)
            p = f"blk.{il}"
            layers_arr[il] = _LayerDesc(
                is_swa=1 if config.is_swa[il] else 0,
                n_ff=config.n_ff[il],
                head_dim=config.head_dim(il),
                n_head=config.n_head[il],
                n_head_kv=config.n_head_kv[il],
                kv_src=kv_src,
                _pad0=0,
                _pad1=0,
                attn_norm=_tensor_desc(gguf, f"{p}.attn_norm.weight"),
                attn_q=_tensor_desc(gguf, f"{p}.attn_q.weight"),
                attn_k=_tensor_desc(gguf, f"{p}.attn_k.weight") if has_kv else _TensorDesc(_UINT64_MAX, -1, 0, 0, 0),
                attn_v=_tensor_desc(gguf, f"{p}.attn_v.weight") if has_kv else _TensorDesc(_UINT64_MAX, -1, 0, 0, 0),
                attn_output=_tensor_desc(gguf, f"{p}.attn_output.weight"),
                attn_q_norm=_tensor_desc(gguf, f"{p}.attn_q_norm.weight"),
                attn_k_norm=_tensor_desc(gguf, f"{p}.attn_k_norm.weight") if has_kv else _TensorDesc(_UINT64_MAX, -1, 0, 0, 0),
                post_attention_norm=_tensor_desc(gguf, f"{p}.post_attention_norm.weight"),
                ffn_norm=_tensor_desc(gguf, f"{p}.ffn_norm.weight"),
                ffn_gate=_tensor_desc(gguf, f"{p}.ffn_gate.weight"),
                ffn_up=_tensor_desc(gguf, f"{p}.ffn_up.weight"),
                ffn_down=_tensor_desc(gguf, f"{p}.ffn_down.weight"),
                post_ffw_norm=_tensor_desc(gguf, f"{p}.post_ffw_norm.weight"),
                inp_gate=_tensor_desc(gguf, f"{p}.inp_gate.weight"),
                proj=_tensor_desc(gguf, f"{p}.proj.weight"),
                post_norm=_tensor_desc(gguf, f"{p}.post_norm.weight"),
                layer_output_scale=_tensor_desc(gguf, f"{p}.layer_output_scale.weight"),
            )

        desc = _ModelDesc(
            n_vocab=config.n_vocab,
            n_embd=config.n_embd,
            n_layer=config.n_layer,
            n_layer_kv_from_start=config.n_layer_kv_from_start,
            n_embd_per_layer=config.n_embd_per_layer,
            n_swa=config.n_swa,
            rope_dim_swa=config.rope_dim_swa,
            rope_dim_full=config.rope_dim_full,
            rms_eps=config.rms_eps,
            rope_freq_base=config.rope_freq_base,
            rope_freq_base_swa=config.rope_freq_base_swa,
            rope_freq_scale=config.rope_freq_scale,
            final_logit_softcapping=config.final_logit_softcapping,
            ple_exact=1 if self._ple_exact else 0,
            token_embd=_tensor_desc(gguf, "token_embd.weight"),
            output_norm=_tensor_desc(gguf, "output_norm.weight"),
            output_weight=_tensor_desc(gguf, "output.weight"),
            rope_freqs=_tensor_desc(gguf, "rope_freqs.weight"),
            per_layer_token_embd=_tensor_desc(gguf, "per_layer_token_embd.weight"),
            per_layer_model_proj=_tensor_desc(gguf, "per_layer_model_proj.weight"),
            per_layer_proj_norm=_tensor_desc(gguf, "per_layer_proj_norm.weight"),
            layers=layers_arr,
        )

        # Encode path cleanly for Windows ANSI/UTF-8 C open
        path_bytes = os.fsencode(os.path.abspath(str(gguf.file_path)))
        ctx = self._dll.gemma4_create(path_bytes, ctypes.byref(desc), self._max_ctx, self._n_threads)
        if not ctx:
            err = self._dll.gemma4_last_error()
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"gemma4_create failed: {msg}")
        self._ctx = int(ctx)

    @property
    def name(self) -> str:
        return f"native-{self._caps.lower()}"

    @property
    def cpu_caps(self) -> str:
        return self._caps

    @property
    def max_ctx(self) -> int:
        return self._max_ctx

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @property
    def ple_exact(self) -> bool:
        return self._ple_exact

    def reset_kv(self) -> None:
        if self._ctx:
            self._dll.gemma4_reset_kv(self._ctx)

    def forward(
        self,
        tokens: Sequence[int],
        pos_start: int,
        compute_logits: bool = True,
    ) -> Optional[ctypes.Array]:
        if not self._ctx:
            raise RuntimeError("NativeBackend is closed")
        n = len(tokens)
        if n == 0:
            raise ValueError("tokens must be non-empty")
        tok_arr = (ctypes.c_int32 * n)(*tokens)
        out_ptr = self._logits_buf if compute_logits else None
        rc = self._dll.gemma4_forward(
            self._ctx,
            tok_arr,
            n,
            int(pos_start),
            1 if compute_logits else 0,
            out_ptr,
        )
        if rc != 0:
            err = self._dll.gemma4_last_error()
            msg = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
            raise RuntimeError(f"gemma4_forward failed: {msg}")
        return self._logits_buf if compute_logits else None

    def forward_argmax(self, tokens: Sequence[int], pos_start: int) -> int:
        """Fast greedy decode: computes argmax inside C without copying logits."""
        if not self._ctx:
            raise RuntimeError("NativeBackend is closed")
        n = len(tokens)
        if n == 0:
            raise ValueError("tokens must be non-empty")
        tok_arr = (ctypes.c_int32 * n)(*tokens)
        tok = self._dll.gemma4_forward_argmax(self._ctx, tok_arr, n, int(pos_start))
        if tok < 0:
            err = self._dll.gemma4_last_error()
            msg = err.decode("utf-8", errors="replace") if err else f"tok={tok}"
            raise RuntimeError(f"gemma4_forward_argmax failed: {msg}")
        return int(tok)

    def last_timing_ms(self) -> dict[str, float]:
        """Return micro-profiler breakdown (ms) for the last forward pass."""
        if not self._ctx:
            return {"attn": 0.0, "ffn": 0.0, "ple": 0.0, "lm_head": 0.0}
        a = ctypes.c_double()
        f = ctypes.c_double()
        p = ctypes.c_double()
        l = ctypes.c_double()
        self._dll.gemma4_get_last_timing(
            self._ctx, ctypes.byref(a), ctypes.byref(f), ctypes.byref(p), ctypes.byref(l)
        )
        return {"attn": a.value, "ffn": f.value, "ple": p.value, "lm_head": l.value}

    def close(self) -> None:
        if self._ctx:
            self._dll.gemma4_free(self._ctx)
            self._ctx = None

    def __enter__(self) -> "NativeBackend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
