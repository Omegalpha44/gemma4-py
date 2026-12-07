#!/usr/bin/env python3
"""Reproducible side-by-side benchmark: gemma4-py (native) vs llama.cpp llama-bench.

Uses ONLY the Python 3.9+ standard library.
Measures cold load time, prompt processing (pp32, pp128), and token generation
(tg64, tg128) and prints a clean Markdown comparison table.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma4 import Gemma4Model, NativeBackend, __version__


def _parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip() and int(x.strip()) > 0]


def _run_gemma4_py(
    model_path: Path,
    pp_sizes: list[int],
    tg_sizes: list[int],
    threads: int,
    reps: int,
    ctx: int,
    backend: str = "native",
) -> dict[str, Any]:
    results: dict[str, tuple[float, float]] = {}

    with Gemma4Model(
        model_path,
        backend=backend,
        max_ctx=ctx,
        n_threads=threads,
    ) as model:
        load_ms = model.load_ms
        backend_name = model.backend_name
        be = model.backend
        is_native = isinstance(be, NativeBackend)
        n_vocab = model.config.n_vocab
        bos = model.config.bos_token_id if 0 <= model.config.bos_token_id < n_vocab else 1
        fill_tok = min(100, n_vocab - 1)

        def _step(toks: list[int], pos: int) -> int:
            if is_native:
                assert isinstance(be, NativeBackend)
                return be.forward_argmax(toks, pos)
            be.forward(toks, pos, compute_logits=True)
            return fill_tok

        # Warmup pass
        be.reset_kv()
        _step([bos], 0)

        for p in pp_sizes:
            prompt_toks = [bos] + [fill_tok] * (p - 1)
            rates: list[float] = []
            for _ in range(reps):
                be.reset_kv()
                t0 = time.perf_counter()
                _step(prompt_toks, 0)
                dt = time.perf_counter() - t0
                rates.append(p / dt if dt > 0.0 else 0.0)
            results[f"pp{p}"] = (
                statistics.mean(rates),
                statistics.stdev(rates) if len(rates) > 1 else 0.0,
            )

        for n in tg_sizes:
            rates = []
            for _ in range(reps):
                be.reset_kv()
                tok = bos
                t0 = time.perf_counter()
                for pos in range(n):
                    tok = _step([tok], pos)
                dt = time.perf_counter() - t0
                rates.append(n / dt if dt > 0.0 else 0.0)
            results[f"tg{n}"] = (
                statistics.mean(rates),
                statistics.stdev(rates) if len(rates) > 1 else 0.0,
            )

    return {
        "engine": f"gemma4-py {__version__}",
        "backend": backend_name,
        "threads": threads,
        "load_ms": load_ms,
        "tests": results,
    }


def _run_llama_bench(
    llama_bench_exe: Path,
    model_path: Path,
    pp_sizes: list[int],
    tg_sizes: list[int],
    threads: int,
    reps: int,
) -> dict[str, Any]:
    pp_arg = ",".join(str(x) for x in pp_sizes) if pp_sizes else "0"
    tg_arg = ",".join(str(x) for x in tg_sizes) if tg_sizes else "0"

    # Measure cold load time via minimal 1-token run minus compute time
    load_cmd = [
        str(llama_bench_exe),
        "-m", str(model_path),
        "-t", str(threads),
        "-ngl", "0",
        "-p", "1",
        "-n", "0",
        "-r", "1",
        "-o", "json",
    ]
    t_load0 = time.perf_counter()
    load_proc = subprocess.run(
        load_cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    wall_load_ms = (time.perf_counter() - t_load0) * 1000.0
    try:
        load_data = json.loads(load_proc.stdout)
        eval_ms = float(load_data[0].get("avg_ns", 0.0)) / 1e6 if load_data else 0.0
    except (ValueError, IndexError, KeyError):
        eval_ms = 0.0
    llama_load_ms = max(0.0, wall_load_ms - eval_ms)

    cmd = [
        str(llama_bench_exe),
        "-m", str(model_path),
        "-t", str(threads),
        "-ngl", "0",
        "-p", pp_arg,
        "-n", tg_arg,
        "-r", str(reps),
        "-o", "json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    entries = json.loads(proc.stdout)

    results: dict[str, tuple[float, float]] = {}
    for entry in entries:
        n_p = int(entry.get("n_prompt", 0))
        n_g = int(entry.get("n_gen", 0))
        avg_ts = float(entry.get("avg_ts", 0.0))
        std_ts = float(entry.get("stddev_ts", 0.0))
        if n_p > 0 and n_g == 0:
            results[f"pp{n_p}"] = (avg_ts, std_ts)
        elif n_g > 0 and n_p == 0:
            results[f"tg{n_g}"] = (avg_ts, std_ts)
        else:
            results[f"pp{n_p}+tg{n_g}"] = (avg_ts, std_ts)

    return {
        "engine": "llama.cpp (llama-bench)",
        "backend": "CPU",
        "threads": threads,
        "load_ms": llama_load_ms,
        "tests": results,
    }


def _format_markdown(
    model_path: Path,
    test_order: list[str],
    g4: dict[str, Any],
    lc: Optional[dict[str, Any]],
) -> str:
    size_gib = model_path.stat().st_size / (1024.0 ** 3)
    lines: list[str] = []
    lines.append(f"### Benchmark: `{model_path.name}` ({size_gib:.2f} GiB, threads={g4['threads']})")
    lines.append("")
    lines.append(f"- **gemma4-py backend**: `{g4['backend']}`")
    if lc is not None:
        lines.append(f"- **Baseline**: `{lc['engine']}` (`-ngl 0`)")
    lines.append("")

    if lc is not None:
        lines.append("| Test | gemma4-py (t/s) | llama.cpp (t/s) | Ratio (gemma4-py / llama.cpp) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for tname in test_order:
            g_mean, g_std = g4["tests"].get(tname, (0.0, 0.0))
            l_mean, l_std = lc["tests"].get(tname, (0.0, 0.0))
            ratio = (100.0 * g_mean / l_mean) if l_mean > 0.0 else 0.0
            lines.append(
                f"| `{tname}` | {g_mean:.2f} +/- {g_std:.2f} | "
                f"{l_mean:.2f} +/- {l_std:.2f} | {ratio:.1f}% |"
            )
        load_ratio = (
            (lc["load_ms"] / g4["load_ms"])
            if g4["load_ms"] > 0.0 and lc["load_ms"] > 0.0
            else 0.0
        )
        lines.append(
            f"| `cold load` | {g4['load_ms']:.1f} ms | "
            f"{lc['load_ms']:.1f} ms | {load_ratio:.2f}x faster |"
        )
    else:
        lines.append("| Test | gemma4-py (t/s) |")
        lines.append("| --- | ---: |")
        for tname in test_order:
            g_mean, g_std = g4["tests"].get(tname, (0.0, 0.0))
            lines.append(f"| `{tname}` | {g_mean:.2f} +/- {g_std:.2f} |")
        lines.append(f"| `cold load` | {g4['load_ms']:.1f} ms |")

    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    default_model = REPO_ROOT / ".bench" / "models" / "gemma-4-E2B-it-Q4_K_M.gguf"
    default_llama_bench = (
        REPO_ROOT / ".bench" / "llama-build" / "bin" / "Release" / "llama-bench.exe"
    )

    parser = argparse.ArgumentParser(
        description="Side-by-side benchmark: gemma4-py vs llama.cpp llama-bench."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=default_model,
        help=f"Path to Gemma 4 GGUF model (default: {default_model}).",
    )
    parser.add_argument(
        "--llama-bench",
        type=Path,
        default=default_llama_bench,
        help=f"Path to llama-bench executable (default: {default_llama_bench}).",
    )
    parser.add_argument("-t", "--threads", type=int, default=8, help="CPU threads (default: 8).")
    parser.add_argument("-p", "--pp", type=str, default="32,128", help="Prompt lengths (default: 32,128).")
    parser.add_argument("-n", "--tg", type=str, default="64,128", help="Generation lengths (default: 64,128).")
    parser.add_argument("-r", "--reps", type=int, default=3, help="Repetitions per test (default: 3).")
    parser.add_argument("--ctx", type=int, default=4096, help="Context size (default: 4096).")
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "pure"),
        default="native",
        help="gemma4-py backend (default: native).",
    )
    parser.add_argument(
        "--skip-llama-cpp",
        action="store_true",
        help="Skip llama.cpp comparison even if llama-bench.exe exists.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save raw JSON results.",
    )
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"Error: model file not found: {args.model}", file=sys.stderr)
        return 1

    pp_sizes = _parse_int_list(args.pp)
    tg_sizes = _parse_int_list(args.tg)
    test_order = [f"pp{p}" for p in pp_sizes] + [f"tg{n}" for n in tg_sizes]

    print("Running gemma4-py benchmark...", file=sys.stderr, flush=True)
    g4 = _run_gemma4_py(
        args.model,
        pp_sizes=pp_sizes,
        tg_sizes=tg_sizes,
        threads=args.threads,
        reps=args.reps,
        ctx=args.ctx,
        backend=args.backend,
    )

    lc: Optional[dict[str, Any]] = None
    if not args.skip_llama_cpp and args.llama_bench.is_file():
        print("Running llama.cpp llama-bench comparison...", file=sys.stderr, flush=True)
        lc = _run_llama_bench(
            args.llama_bench,
            args.model,
            pp_sizes=pp_sizes,
            tg_sizes=tg_sizes,
            threads=args.threads,
            reps=args.reps,
        )
    elif not args.skip_llama_cpp:
        print(
            f"Note: llama-bench not found at {args.llama_bench}; showing gemma4-py only.",
            file=sys.stderr,
        )

    md = _format_markdown(args.model, test_order, g4, lc)
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": str(args.model), "gemma4_py": g4, "llama_cpp": lc}
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
