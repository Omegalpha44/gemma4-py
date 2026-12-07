"""High-level Gemma 4 inference engine API.

Uses ONLY the Python 3.9+ standard library (`dataclasses`, `os`, `time`, `typing`).
Supports automatic backend selection (native C/SIMD DLL with transparent fallback
to 100% pure Python for strict air-gapped WDAC/AppLocker environments).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

from .backend_native import NativeBackend
from .backend_pure import PurePythonBackend
from .config import Gemma4Config
from .gguf import GGUFFile
from .sampler import Sampler, SamplingParams
from .structured import TokenConstraint, compile_json_schema
from .tokenizer import Gemma4Tokenizer

_BackendType = Union[NativeBackend, PurePythonBackend]


@dataclass
class GenerationStats:
    """Performance and token statistics for a generation call."""

    prompt_tokens: int
    generated_tokens: int
    load_ms: float
    prefill_ms: float
    decode_ms: float
    backend: str
    prompt_tps: float
    decode_tps: float
    cached_prompt_tokens: int = 0


class Gemma4Model:
    """High-level Gemma 4 text generation and chat engine.

    Supports context manager usage::

        with Gemma4Model("gemma-4-E2B-it-Q4_K_M.gguf") as model:
            print(model.chat([{"role": "user", "content": "Hello!"}]))
    """

    def __init__(
        self,
        model_path: Union[str, os.PathLike[str]],
        backend: str = "auto",
        max_ctx: int = 4096,
        n_threads: Optional[int] = None,
        lib_path: Optional[Union[str, os.PathLike[str]]] = None,
        ple_exact: bool = False,
    ) -> None:
        if backend not in ("auto", "native", "pure"):
            raise ValueError(
                f"Invalid backend {backend!r}: expected 'auto', 'native', or 'pure'"
            )
        if max_ctx <= 0:
            raise ValueError(f"max_ctx must be positive, got {max_ctx}")

        t0 = time.perf_counter()
        self._model_path: str = os.fspath(model_path)
        self._max_ctx: int = int(max_ctx)
        self._n_threads: Optional[int] = n_threads
        self._ple_exact: bool = bool(ple_exact)
        self._gguf: Optional[GGUFFile] = None
        self._backend: Optional[_BackendType] = None
        self._closed: bool = False
        self._pos: int = 0
        self._cached_tokens: list[int] = []
        self._last_stats: Optional[GenerationStats] = None

        try:
            gguf = GGUFFile(self._model_path)
            self._gguf = gguf
            self._config: Gemma4Config = Gemma4Config.from_gguf_metadata(gguf.metadata)
            self._tokenizer: Gemma4Tokenizer = Gemma4Tokenizer.from_gguf_metadata(
                gguf.metadata
            )

            if backend == "native":
                self._backend = NativeBackend(
                    gguf,
                    self._config,
                    max_ctx=self._max_ctx,
                    n_threads=n_threads,
                    lib_path=lib_path,
                    ple_exact=self._ple_exact,
                )
            elif backend == "pure":
                self._backend = PurePythonBackend(
                    gguf,
                    self._config,
                    max_ctx=self._max_ctx,
                )
            else:
                # "auto": prefer native C/SIMD DLL, gracefully fall back to pure Python
                # if the DLL is absent or blocked by WDAC/AppLocker policy.
                try:
                    self._backend = NativeBackend(
                        gguf,
                        self._config,
                        max_ctx=self._max_ctx,
                        n_threads=n_threads,
                        lib_path=lib_path,
                        ple_exact=self._ple_exact,
                    )
                except (FileNotFoundError, OSError, RuntimeError):
                    self._backend = PurePythonBackend(
                        gguf,
                        self._config,
                        max_ctx=self._max_ctx,
                    )
        except Exception:
            self.close()
            raise

        self._load_ms: float = (time.perf_counter() - t0) * 1000.0

    @property
    def config(self) -> Gemma4Config:
        """Parsed Gemma 4 architecture configuration."""
        return self._config

    @property
    def tokenizer(self) -> Gemma4Tokenizer:
        """Gemma 4 BPE tokenizer loaded from GGUF metadata."""
        return self._tokenizer

    @property
    def gguf(self) -> GGUFFile:
        """Underlying memory-mapped GGUF file."""
        self._ensure_open()
        assert self._gguf is not None
        return self._gguf

    @property
    def backend(self) -> _BackendType:
        """Active inference backend (`NativeBackend` or `PurePythonBackend`)."""
        self._ensure_open()
        assert self._backend is not None
        return self._backend

    @property
    def backend_name(self) -> str:
        """Human-readable identifier of the active backend."""
        self._ensure_open()
        assert self._backend is not None
        return self._backend.name

    @property
    def max_ctx(self) -> int:
        """Configured KV cache context limit."""
        return self._max_ctx

    @property
    def load_ms(self) -> float:
        """Total model initialization time in milliseconds."""
        return self._load_ms

    @property
    def last_stats(self) -> Optional[GenerationStats]:
        """Statistics from the most recent generation call, if any."""
        return self._last_stats

    def _ensure_open(self) -> None:
        if self._closed or self._backend is None or self._gguf is None:
            raise RuntimeError("Gemma4Model is closed")

    def reset(self) -> None:
        """Reset KV cache state and internal sequence position."""
        self._ensure_open()
        assert self._backend is not None
        self._backend.reset_kv()
        self._pos = 0
        self._cached_tokens.clear()

    def close(self) -> None:
        """Release backend buffers and close the underlying GGUF mmap."""
        if self._closed:
            return
        self._closed = True
        if self._backend is not None:
            try:
                self._backend.close()
            finally:
                self._backend = None
        if self._gguf is not None:
            try:
                self._gguf.close()
            finally:
                self._gguf = None

    def __enter__(self) -> Gemma4Model:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_constraint(
        self,
        json_schema: Optional[dict[str, Any]],
        json_mode: bool,
        constraint: Optional[TokenConstraint],
    ) -> Optional[TokenConstraint]:
        if constraint is not None:
            return constraint
        if json_schema is not None or json_mode:
            return compile_json_schema(self._tokenizer, json_schema)
        return None

    def _compute_prefix_reuse(
        self, prompt_ids: Sequence[int], *, need_logits: bool
    ) -> int:
        """Compute SWA-safe KV cache prefix length to reuse for ``prompt_ids``."""
        cached = self._cached_tokens
        if not cached:
            return 0
        limit = min(len(cached), len(prompt_ids))
        common = 0
        while common < limit and cached[common] == prompt_ids[common]:
            common += 1
        if common <= 0:
            return 0
        # SWA ring-buffer safety rule:
        # Prefix reuse is bit-exact ONLY if cached length did not exceed n_swa
        # (no ring-buffer wrap overwrite occurred) OR the entire cached prefix
        # is reused verbatim (continuing strictly forward from the exact end).
        if not (len(cached) <= self._config.n_swa or common == len(cached)):
            return 0
        if need_logits:
            # At least 1 token must run to produce next-token logits.
            return min(common, len(prompt_ids) - 1)
        return common

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        sampling: Optional[SamplingParams] = None,
        add_bos: bool = True,
        stop_on_eog: bool = True,
        json_schema: Optional[dict[str, Any]] = None,
        json_mode: bool = False,
        constraint: Optional[TokenConstraint] = None,
    ) -> Iterator[str]:
        """Stream generated text pieces for ``prompt``.

        Uses ``StreamingDecoder`` for clean multi-byte UTF-8 handling, SWA-safe
        multi-turn KV prefix caching, optional JSON/Schema constrained decoding,
        and the zero-copy C argmax fast path when running unconstrained greedy
        decoding on ``NativeBackend``.
        """
        self._ensure_open()
        assert self._backend is not None

        params = sampling if sampling is not None else SamplingParams()
        prompt_ids = self._tokenizer.encode(prompt, add_bos=add_bos, parse_special=True)
        if not prompt_ids:
            if self._tokenizer.bos_token_id >= 0:
                prompt_ids = [self._tokenizer.bos_token_id]
            else:
                raise ValueError("Prompt encoded to zero tokens")

        n_prompt = len(prompt_ids)
        if n_prompt > self._max_ctx:
            raise ValueError(
                f"Prompt length ({n_prompt} tokens) exceeds max_ctx ({self._max_ctx})"
            )

        active_constraint = self._resolve_constraint(json_schema, json_mode, constraint)
        if active_constraint is not None:
            active_constraint.reset()

        backend = self._backend
        tokenizer = self._tokenizer
        decoder = tokenizer.streaming_decoder(skip_special=True)
        is_native = isinstance(backend, NativeBackend)
        fast_greedy = (
            is_native
            and active_constraint is None
            and params.temperature <= 0.0
            and params.repeat_penalty == 1.0
        )
        sampler = None if fast_greedy else Sampler(params)

        reuse = self._compute_prefix_reuse(prompt_ids, need_logits=(max_tokens > 0))
        if reuse == 0:
            backend.reset_kv()
            self._cached_tokens.clear()
        cached_prompt_tokens = reuse
        eval_prompt_ids = prompt_ids[reuse:]
        n_eval_prompt = len(eval_prompt_ids)

        if max_tokens <= 0:
            t_pf0 = time.perf_counter()
            if eval_prompt_ids:
                try:
                    backend.forward(eval_prompt_ids, reuse, compute_logits=False)
                except BaseException:
                    self._cached_tokens.clear()
                    raise
            prefill_s = time.perf_counter() - t_pf0
            self._cached_tokens = list(prompt_ids)
            self._pos = n_prompt
            self._last_stats = GenerationStats(
                prompt_tokens=n_prompt,
                generated_tokens=0,
                load_ms=self._load_ms,
                prefill_ms=prefill_s * 1000.0,
                decode_ms=0.0,
                backend=backend.name,
                prompt_tps=(n_eval_prompt / prefill_s) if prefill_s > 0.0 and n_eval_prompt > 0 else 0.0,
                decode_tps=0.0,
                cached_prompt_tokens=cached_prompt_tokens,
            )
            return

        recent_tokens: list[int] = list(prompt_ids)
        generated_tokens = 0
        decode_steps = 0
        decode_s = 0.0
        prefill_s = 0.0

        try:
            # Prefill prompt (or uncached suffix) and obtain first generated token
            t_pf0 = time.perf_counter()
            try:
                if fast_greedy:
                    assert isinstance(backend, NativeBackend)
                    next_tok = backend.forward_argmax(eval_prompt_ids, reuse)
                else:
                    assert sampler is not None
                    logits = backend.forward(eval_prompt_ids, reuse, compute_logits=True)
                    assert logits is not None
                    allowed = (
                        active_constraint.allowed_token_ids()
                        if active_constraint is not None
                        else None
                    )
                    next_tok = sampler.sample(
                        logits, recent_tokens, allowed_tokens=allowed
                    )
            except BaseException:
                self._cached_tokens.clear()
                raise
            prefill_s = time.perf_counter() - t_pf0

            # All prompt_ids are now committed in the KV cache.
            self._cached_tokens = list(prompt_ids)
            pos = n_prompt
            self._pos = pos

            if active_constraint is not None:
                active_constraint.advance(next_tok)

            # Autoregressive decode loop
            while generated_tokens < max_tokens:
                if stop_on_eog and tokenizer.is_eog(next_tok):
                    break

                generated_tokens += 1
                recent_tokens.append(next_tok)

                piece = decoder.decode(next_tok)
                if piece:
                    yield piece

                if generated_tokens >= max_tokens or pos >= self._max_ctx:
                    break

                cur_tok = next_tok
                t_dec0 = time.perf_counter()
                try:
                    if fast_greedy:
                        assert isinstance(backend, NativeBackend)
                        next_tok = backend.forward_argmax((cur_tok,), pos)
                    else:
                        assert sampler is not None
                        logits = backend.forward((cur_tok,), pos, compute_logits=True)
                        assert logits is not None
                        allowed = (
                            active_constraint.allowed_token_ids()
                            if active_constraint is not None
                            else None
                        )
                        next_tok = sampler.sample(
                            logits, recent_tokens, allowed_tokens=allowed
                        )
                except BaseException:
                    self._cached_tokens.clear()
                    raise
                decode_s += time.perf_counter() - t_dec0
                decode_steps += 1
                # cur_tok's K/V has now been written to the KV cache at `pos`.
                self._cached_tokens.append(cur_tok)
                pos += 1
                self._pos = pos

                if active_constraint is not None:
                    active_constraint.advance(next_tok)

            tail = decoder.flush()
            if tail:
                yield tail
        finally:
            prefill_ms = prefill_s * 1000.0
            decode_ms = decode_s * 1000.0
            self._last_stats = GenerationStats(
                prompt_tokens=n_prompt,
                generated_tokens=generated_tokens,
                load_ms=self._load_ms,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                backend=backend.name,
                prompt_tps=(n_eval_prompt / prefill_s) if prefill_s > 0.0 and n_eval_prompt > 0 else 0.0,
                decode_tps=(decode_steps / decode_s) if decode_s > 0.0 else 0.0,
                cached_prompt_tokens=cached_prompt_tokens,
            )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        sampling: Optional[SamplingParams] = None,
        add_bos: bool = True,
        stop_on_eog: bool = True,
        json_schema: Optional[dict[str, Any]] = None,
        json_mode: bool = False,
        constraint: Optional[TokenConstraint] = None,
    ) -> str:
        """Generate a complete string response for ``prompt``."""
        return "".join(
            self.stream_generate(
                prompt,
                max_tokens=max_tokens,
                sampling=sampling,
                add_bos=add_bos,
                stop_on_eog=stop_on_eog,
                json_schema=json_schema,
                json_mode=json_mode,
                constraint=constraint,
            )
        )

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int = 256,
        sampling: Optional[SamplingParams] = None,
        enable_thinking: bool = False,
        json_schema: Optional[dict[str, Any]] = None,
        json_mode: bool = False,
        constraint: Optional[TokenConstraint] = None,
    ) -> Iterator[str]:
        """Format chat ``messages`` with the Gemma 4 template and stream the reply."""
        self._ensure_open()
        prompt = self._tokenizer.format_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            sampling=sampling,
            add_bos=True,
            stop_on_eog=True,
            json_schema=json_schema,
            json_mode=json_mode,
            constraint=constraint,
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int = 256,
        sampling: Optional[SamplingParams] = None,
        enable_thinking: bool = False,
        json_schema: Optional[dict[str, Any]] = None,
        json_mode: bool = False,
        constraint: Optional[TokenConstraint] = None,
    ) -> str:
        """Format chat ``messages`` and return the complete assistant reply."""
        return "".join(
            self.stream_chat(
                messages,
                max_tokens=max_tokens,
                sampling=sampling,
                enable_thinking=enable_thinking,
                json_schema=json_schema,
                json_mode=json_mode,
                constraint=constraint,
            )
        )
