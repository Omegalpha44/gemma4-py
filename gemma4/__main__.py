"""Command-line interface for gemma4-py (`python -m gemma4 <command>`).

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .backend_native import NativeBackend, find_native_library
from .config import Gemma4Config
from .engine import Gemma4Model, GenerationStats
from .gguf import GGMLType, GGUFFile
from .sampler import SamplingParams


def _configure_stdio() -> None:
    """Ensure UTF-8-friendly stdout/stderr on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(errors="replace")
            except Exception:
                pass


def _fmt_bytes(nbytes: int) -> str:
    val = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{nbytes} B"


def _fmt_stats(stats: GenerationStats) -> str:
    return (
        f"[backend={stats.backend} | load={stats.load_ms:.1f} ms | "
        f"prefill={stats.prompt_tokens} tok ({stats.prefill_ms:.1f} ms, {stats.prompt_tps:.2f} t/s) | "
        f"decode={stats.generated_tokens} tok ({stats.decode_ms:.1f} ms, {stats.decode_tps:.2f} t/s)]"
    )


def _parse_int_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val > 0:
            out.append(val)
    return out


def _detect_native_isa() -> tuple[Optional[Path], str]:
    """Probe the native DLL and query its runtime CPUID tier without opening a model."""
    lib_path = find_native_library()
    if lib_path is None:
        return None, "unavailable (native DLL not found; pure-python fallback)"
    try:
        dll = ctypes.CDLL(str(lib_path))
        dll.gemma4_cpu_caps.argtypes = []
        dll.gemma4_cpu_caps.restype = ctypes.c_char_p
        caps = dll.gemma4_cpu_caps()
        isa = caps.decode("utf-8", errors="replace") if caps else "unknown"
        return lib_path, isa
    except OSError as exc:
        return lib_path, f"blocked/unusable ({exc}); pure-python fallback"


def _load_json_schema_arg(spec: Optional[str]) -> Optional[dict]:
    """Load a JSON Schema from a file path or inline JSON string."""
    if not spec:
        return None
    p = Path(spec)
    if p.is_file():
        raw = p.read_text(encoding="utf-8")
    else:
        raw = spec
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--json-schema must be a JSON object (schema dict)")
    return parsed


def _cmd_run(args: argparse.Namespace) -> int:
    sampling = SamplingParams(
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        seed=args.seed,
    )
    json_schema = _load_json_schema_arg(args.json_schema)

    with Gemma4Model(
        args.model,
        backend=args.backend,
        max_ctx=args.ctx,
        n_threads=args.threads,
        ple_exact=args.ple_exact,
    ) as model:
        use_chat = bool(args.chat or args.system is not None or args.think)
        if use_chat:
            messages: list[dict[str, str]] = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            messages.append({"role": "user", "content": args.prompt})
            stream = model.stream_chat(
                messages,
                max_tokens=args.max_tokens,
                sampling=sampling,
                enable_thinking=args.think,
                json_schema=json_schema,
                json_mode=args.json_mode,
            )
        else:
            stream = model.stream_generate(
                args.prompt,
                max_tokens=args.max_tokens,
                sampling=sampling,
                json_schema=json_schema,
                json_mode=args.json_mode,
            )

        last_char = ""
        for chunk in stream:
            sys.stdout.write(chunk)
            sys.stdout.flush()
            if chunk:
                last_char = chunk[-1]
        if last_char != "\n":
            sys.stdout.write("\n")
            sys.stdout.flush()

        if args.stats and model.last_stats is not None:
            print(_fmt_stats(model.last_stats), file=sys.stderr)

    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    sampling = SamplingParams(
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        seed=args.seed,
    )

    print(f"Loading {args.model} ...", file=sys.stderr, flush=True)
    with Gemma4Model(
        args.model,
        backend=args.backend,
        max_ctx=args.ctx,
        n_threads=args.threads,
        ple_exact=args.ple_exact,
    ) as model:
        print(
            f"Ready: {model.config.name} | backend={model.backend_name} | "
            f"ctx={model.max_ctx} | load={model.load_ms:.1f} ms",
            file=sys.stderr,
        )
        print(
            "Commands: /reset (clear history), /stats (last turn stats), /quit (exit)",
            file=sys.stderr,
        )

        messages: list[dict[str, str]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})

        while True:
            try:
                user_text = input("\nYou> ").strip()
            except EOFError:
                print("", file=sys.stderr)
                break
            except KeyboardInterrupt:
                print("\nInterrupted. Type /quit to exit.", file=sys.stderr)
                continue

            if not user_text:
                continue

            cmd = user_text.lower()
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/reset":
                messages = (
                    [{"role": "system", "content": args.system}] if args.system else []
                )
                model.reset()
                print("Conversation history and KV cache cleared.", file=sys.stderr)
                continue
            if cmd == "/stats":
                if model.last_stats is not None:
                    print(_fmt_stats(model.last_stats), file=sys.stderr)
                else:
                    print("No generation stats recorded yet.", file=sys.stderr)
                continue

            messages.append({"role": "user", "content": user_text})
            reply_chunks: list[str] = []
            sys.stdout.write("Gemma4> ")
            sys.stdout.flush()
            try:
                for chunk in model.stream_chat(
                    messages,
                    max_tokens=args.max_tokens,
                    sampling=sampling,
                    enable_thinking=args.think,
                ):
                    reply_chunks.append(chunk)
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                sys.stdout.write("\n")
                sys.stdout.flush()
            except KeyboardInterrupt:
                sys.stdout.write("\n[generation interrupted]\n")
                sys.stdout.flush()

            reply = "".join(reply_chunks)
            messages.append({"role": "assistant", "content": reply})

    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    pp_sizes = _parse_int_list(args.pp)
    tg_sizes = _parse_int_list(args.tg)
    reps = max(1, int(args.reps))

    model_path = Path(args.model)
    file_size = model_path.stat().st_size if model_path.is_file() else 0

    with Gemma4Model(
        model_path,
        backend=args.backend,
        max_ctx=args.ctx,
        n_threads=args.threads,
        ple_exact=args.ple_exact,
    ) as model:
        backend = model.backend
        is_native = isinstance(backend, NativeBackend)
        threads_str = (
            str(backend.n_threads)
            if isinstance(backend, NativeBackend)
            else "1"
        )
        n_vocab = model.config.n_vocab
        bos = model.config.bos_token_id if 0 <= model.config.bos_token_id < n_vocab else 1
        fill_tok = min(100, n_vocab - 1)

        def _eval_step(toks: Sequence[int], pos_start: int) -> int:
            if is_native:
                assert isinstance(backend, NativeBackend)
                return backend.forward_argmax(toks, pos_start)
            backend.forward(toks, pos_start, compute_logits=True)
            return fill_tok

        # Warmup pass to fault mmap pages and spin up worker threads
        backend.reset_kv()
        _eval_step((bos,), 0)

        rows: list[tuple[str, float, float]] = []

        # Prompt processing (pp)
        for p in pp_sizes:
            if p > model.max_ctx:
                print(
                    f"Skipping pp{p}: exceeds --ctx {model.max_ctx}",
                    file=sys.stderr,
                )
                continue
            prompt_toks = [bos] + [fill_tok] * (p - 1)
            rates: list[float] = []
            for _ in range(reps):
                backend.reset_kv()
                t0 = time.perf_counter()
                _eval_step(prompt_toks, 0)
                dt = time.perf_counter() - t0
                rates.append(p / dt if dt > 0.0 else 0.0)
            mean_tps = statistics.mean(rates)
            std_tps = statistics.stdev(rates) if len(rates) > 1 else 0.0
            rows.append((f"pp{p}", mean_tps, std_tps))

        # Token generation (tg)
        for n in tg_sizes:
            if n > model.max_ctx:
                print(
                    f"Skipping tg{n}: exceeds --ctx {model.max_ctx}",
                    file=sys.stderr,
                )
                continue
            rates = []
            for _ in range(reps):
                backend.reset_kv()
                tok = bos
                t0 = time.perf_counter()
                for pos in range(n):
                    tok = _eval_step((tok,), pos)
                dt = time.perf_counter() - t0
                rates.append(n / dt if dt > 0.0 else 0.0)
            mean_tps = statistics.mean(rates)
            std_tps = statistics.stdev(rates) if len(rates) > 1 else 0.0
            rows.append((f"tg{n}", mean_tps, std_tps))

        model_label = model.config.name or model_path.stem
        size_label = _fmt_bytes(file_size)

        print(f"gemma4-py {__version__} | cold load: {model.load_ms:.1f} ms | reps: {reps}\n")
        print("| model | size | backend | threads | test | t/s |")
        print("| --- | ---: | --- | ---: | --- | ---: |")
        for test_name, mean_tps, std_tps in rows:
            print(
                f"| {model_label} | {size_label} | {model.backend_name} | "
                f"{threads_str} | {test_name} | {mean_tps:.2f} +/- {std_tps:.2f} |"
            )

    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    file_size = model_path.stat().st_size

    with GGUFFile(model_path) as gguf:
        cfg = Gemma4Config.from_gguf_metadata(gguf.metadata)

        n_swa_layers = sum(1 for x in cfg.is_swa if x)
        n_full_layers = cfg.n_layer - n_swa_layers
        pattern_str = "".join("S" if x else "F" for x in cfg.is_swa)

        # Tensor type breakdown
        type_counts: Counter[GGMLType] = Counter()
        type_bytes: dict[GGMLType, int] = defaultdict(int)
        total_tensor_bytes = 0
        total_params = 0
        for info in gguf.tensors.values():
            type_counts[info.ggml_type] += 1
            type_bytes[info.ggml_type] += info.nbytes
            total_tensor_bytes += info.nbytes
            total_params += info.nelements

        # Estimated KV cache footprint at ctx=4096 (F32 K+V buffers in native backend)
        est_ctx = 4096
        kv_floats = 0
        for il in range(cfg.n_layer):
            if cfg.has_kv(il):
                cap = min(cfg.n_swa, est_ctx) if cfg.is_swa[il] else est_ctx
                kv_floats += 2 * cap * cfg.n_head_kv[il] * cfg.head_dim(il)
        kv_bytes_f32 = kv_floats * 4

        lib_path, isa_str = _detect_native_isa()

        print(f"File:                 {model_path}")
        print(f"GGUF version:         v{gguf.version} (alignment={gguf.alignment} B, data_offset={gguf.data_offset})")
        print(f"File size:            {_fmt_bytes(file_size)} ({file_size:,} B)")
        print(f"Parameters:           {total_params / 1e9:.3f}B ({total_params:,} elements across {len(gguf.tensors)} tensors)")
        print("")
        print("Architecture:")
        print(f"  arch / name:        {cfg.arch} / {cfg.name}")
        print(f"  vocab / ctx_train:  {cfg.n_vocab:,} / {cfg.n_ctx_train:,}")
        print(f"  n_embd:             {cfg.n_embd}")
        print(f"  n_layer:            {cfg.n_layer} ({n_swa_layers} SWA + {n_full_layers} Full)")
        print(f"  SWA/Full pattern:   {pattern_str} (window={cfg.n_swa})")
        print(
            f"  KV sharing:         {cfg.n_kv_shared_layers} shared layers "
            f"(KV owned by layers 0..{cfg.n_layer_kv_from_start - 1})"
        )
        print(
            f"  PLE (per-layer):    n_embd_per_layer={cfg.n_embd_per_layer} "
            f"({'enabled' if cfg.n_embd_per_layer > 0 else 'disabled'})"
        )
        print(
            f"  heads (Q / KV):     {min(cfg.n_head)}..{max(cfg.n_head)} / "
            f"{min(cfg.n_head_kv)}..{max(cfg.n_head_kv)}"
        )
        print(
            f"  head_dim (SWA/Full): {cfg.head_dim_swa} / {cfg.head_dim_full}"
        )
        print(
            f"  n_ff (min..max):    {min(cfg.n_ff)}..{max(cfg.n_ff)}"
        )
        print(
            f"  RoPE dim (SWA/Full): {cfg.rope_dim_swa} / {cfg.rope_dim_full}"
        )
        print(
            f"  RoPE base (SWA/Full): {cfg.rope_freq_base_swa:g} / {cfg.rope_freq_base:g} "
            f"(scale={cfg.rope_freq_scale:g})"
        )
        print(
            f"  rms_eps / softcap:  {cfg.rms_eps:g} / {cfg.final_logit_softcapping:g}"
        )
        print(
            f"  special tokens:     bos={cfg.bos_token_id}, eos={cfg.eos_token_id}, "
            f"pad={cfg.pad_token_id}, unk={cfg.unk_token_id}"
        )
        print("")
        print("Tensor Type Breakdown:")
        for ttype, cnt in sorted(type_counts.items(), key=lambda kv: type_bytes[kv[0]], reverse=True):
            tb = type_bytes[ttype]
            pct = (100.0 * tb / total_tensor_bytes) if total_tensor_bytes > 0 else 0.0
            print(f"  {ttype.name:<8}  {cnt:>4} tensors   {_fmt_bytes(tb):>12} ({pct:5.1f}%)")
        print("")
        print("Memory & Runtime:")
        print(f"  Weight mmap size:   {_fmt_bytes(total_tensor_bytes)}")
        print(f"  Est. KV @ ctx=4096: {_fmt_bytes(kv_bytes_f32)} (F32)")
        print(f"  Native library:     {lib_path if lib_path else 'not found'}")
        print(f"  Detected CPU ISA:   {isa_str}")

    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve_model

    model_path = Path(args.model)
    file_size = model_path.stat().st_size if model_path.is_file() else 0

    with Gemma4Model(
        model_path,
        backend=args.backend,
        max_ctx=args.ctx,
        n_threads=args.threads,
        ple_exact=args.ple_exact,
    ) as model:
        serve_model(
            model,
            host=args.host,
            port=args.port,
            model_name=args.model_name,
            file_size=file_size,
            api_key=args.api_key,
            max_body_bytes=max(1, int(float(args.max_body_mb) * 1024 * 1024)),
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma4",
        description="gemma4-py: Zero-dependency Gemma 4 CPU inference engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"gemma4-py {__version__}",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run single-prompt generation or chat.")
    p_run.add_argument("model", help="Path to Gemma 4 GGUF model file.")
    p_run.add_argument("-p", "--prompt", required=True, help="Input prompt text.")
    p_run.add_argument("-n", "--max-tokens", type=int, default=128, dest="max_tokens", help="Maximum tokens to generate (default: 128).")
    p_run.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy).")
    p_run.add_argument("--top-k", type=int, default=64, dest="top_k", help="Top-k sampling limit (default: 64).")
    p_run.add_argument("--top-p", type=float, default=0.95, dest="top_p", help="Top-p nucleus threshold (default: 0.95).")
    p_run.add_argument("--min-p", type=float, default=0.05, dest="min_p", help="Min-p relative threshold (default: 0.05).")
    p_run.add_argument("--repeat-penalty", type=float, default=1.0, dest="repeat_penalty", help="Repetition penalty (default: 1.0).")
    p_run.add_argument("--seed", type=int, default=None, help="Random seed for stochastic sampling.")
    p_run.add_argument("--ctx", type=int, default=4096, help="Maximum context length (default: 4096).")
    p_run.add_argument("-t", "--threads", type=int, default=None, help="CPU thread count (default: auto).")
    p_run.add_argument("--backend", choices=("auto", "native", "pure"), default="auto", help="Inference backend (default: auto).")
    p_run.add_argument("--ple-exact", action="store_true", dest="ple_exact", help="Keep PLE matrices in exact F32/BF16 instead of Q8_0 repacking.")
    p_run.add_argument("--json", action="store_true", dest="json_mode", help="Constrain output to valid JSON.")
    p_run.add_argument("--json-schema", type=str, default=None, dest="json_schema", help="JSON Schema (.json file path or inline JSON string) for constrained decoding.")
    p_run.add_argument("--chat", action="store_true", help="Format prompt with Gemma 4 chat template.")
    p_run.add_argument("--system", type=str, default=None, help="Optional system prompt (implies --chat).")
    p_run.add_argument("--think", action="store_true", help="Enable Gemma 4 thinking mode (implies --chat).")
    p_run.add_argument("--stats", action="store_true", help="Print timing and throughput stats to stderr.")
    p_run.set_defaults(func=_cmd_run)

    # chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn offline chat REPL.")
    p_chat.add_argument("model", help="Path to Gemma 4 GGUF model file.")
    p_chat.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_chat.add_argument("--ctx", type=int, default=4096, help="Maximum context length (default: 4096).")
    p_chat.add_argument("-t", "--threads", type=int, default=None, help="CPU thread count (default: auto).")
    p_chat.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    p_chat.add_argument("--top-k", type=int, default=64, dest="top_k", help="Top-k sampling limit (default: 64).")
    p_chat.add_argument("--top-p", type=float, default=0.95, dest="top_p", help="Top-p nucleus threshold (default: 0.95).")
    p_chat.add_argument("--min-p", type=float, default=0.05, dest="min_p", help="Min-p relative threshold (default: 0.05).")
    p_chat.add_argument("--repeat-penalty", type=float, default=1.0, dest="repeat_penalty", help="Repetition penalty (default: 1.0).")
    p_chat.add_argument("--seed", type=int, default=None, help="Random seed.")
    p_chat.add_argument("-n", "--max-tokens", type=int, default=512, dest="max_tokens", help="Max generated tokens per turn (default: 512).")
    p_chat.add_argument("--think", action="store_true", help="Enable Gemma 4 thinking mode.")
    p_chat.add_argument("--backend", choices=("auto", "native", "pure"), default="auto", help="Inference backend (default: auto).")
    p_chat.add_argument("--ple-exact", action="store_true", dest="ple_exact", help="Keep PLE matrices in exact F32/BF16 instead of Q8_0 repacking.")
    p_chat.set_defaults(func=_cmd_chat)

    # bench
    p_bench = sub.add_parser("bench", help="Run llama-bench-style pp and tg throughput benchmarks.")
    p_bench.add_argument("model", help="Path to Gemma 4 GGUF model file.")
    p_bench.add_argument("-t", "--threads", type=int, default=8, help="CPU thread count (default: 8).")
    p_bench.add_argument("-p", "--pp", type=str, default="32,128", help="Comma-separated prompt lengths (default: 32,128).")
    p_bench.add_argument("-n", "--tg", type=str, default="64,128", help="Comma-separated generation lengths (default: 64,128).")
    p_bench.add_argument("-r", "--reps", type=int, default=3, help="Repetitions per test (default: 3).")
    p_bench.add_argument("--ctx", type=int, default=4096, help="Maximum context length (default: 4096).")
    p_bench.add_argument("--backend", choices=("auto", "native", "pure"), default="auto", help="Inference backend (default: auto).")
    p_bench.add_argument("--ple-exact", action="store_true", dest="ple_exact", help="Keep PLE matrices in exact F32/BF16 instead of Q8_0 repacking.")
    p_bench.set_defaults(func=_cmd_bench)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect GGUF architecture, tensor types, and CPU ISA.")
    p_inspect.add_argument("model", help="Path to Gemma 4 GGUF model file.")
    p_inspect.set_defaults(func=_cmd_inspect)

    # serve (OpenAI + llama-server + Ollama unified HTTP server)
    p_serve = sub.add_parser(
        "serve",
        help="Start unified OpenAI, llama-server, and Ollama compatible HTTP server.",
    )
    p_serve.add_argument("model", help="Path to Gemma 4 GGUF model file.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument(
        "--port",
        type=int,
        default=11434,
        help="Bind port (default: 11434 for Ollama compatibility; OpenAI /v1 & llama-server also served on same port).",
    )
    p_serve.add_argument(
        "--model-name",
        type=str,
        default=None,
        dest="model_name",
        help="Model alias reported by /v1/models and /api/tags (default: derived from GGUF metadata/filename).",
    )
    p_serve.add_argument("--ctx", type=int, default=4096, help="Maximum context length (default: 4096).")
    p_serve.add_argument("-t", "--threads", type=int, default=None, help="CPU thread count (default: auto).")
    p_serve.add_argument("--backend", choices=("auto", "native", "pure"), default="auto", help="Inference backend (default: auto).")
    p_serve.add_argument("--ple-exact", action="store_true", dest="ple_exact", help="Keep PLE matrices in exact F32/BF16 instead of Q8_0 repacking.")
    p_serve.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("GEMMA4_API_KEY"),
        dest="api_key",
        help="Optional API key (default: GEMMA4_API_KEY env var). Protects all endpoints except / and /health.",
    )
    p_serve.add_argument(
        "--max-body-mb",
        type=float,
        default=10.0,
        dest="max_body_mb",
        help="Maximum HTTP request body size in MiB (default: 10.0).",
    )
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
