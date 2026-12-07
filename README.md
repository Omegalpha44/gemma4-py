# gemma4-py

**Zero-dependency, zero-`.exe`, air-gap-ready CPU inference engine dedicated to Google's Gemma 4 (E2B / E4B) architecture — faster than stock `llama.cpp` on CPU, with unified OpenAI, `llama-server`, and Ollama HTTP APIs.**

## Highlights

- **Faster than `llama.cpp` on Gemma 4 CPU**: Beats Release AVX-512 `llama.cpp` (`REPACK=1`, `LLAMAFILE=1`) across prompt prefill (`+11.5%` to `+29.9%`), token generation (`+20.2%` to `+24.8%`), and cold load (`9.2x` faster).
- **Zero `.exe`, Zero Install, Zero Admin, 100% Offline / Air-Gap Ready**:
  - Python driver uses **only Python 3.9+ standard library** (`struct`, `mmap`, `ctypes`, `http.server`, `json`, etc. — **zero `pip install`**).
  - Native acceleration ships as a single self-contained DLL (`gemma4/bin/gemma4_native.dll`, ~370 KB) linked with static CRT (`/MT`) — its **sole Windows dependency is `KERNEL32.dll`** (no Visual C++ Redistributable required).
  - Automatic fallback to a **100% pure-Python stdlib engine** (`backend="pure"`) if unsigned DLL loading is blocked by strict WDAC/AppLocker policies.
- **Universal x86_64 Support (AMD & Intel — including Intel Core Ultra 235U / Arrow Lake-U)**:
  - Single DLL with multi-TU runtime `CPUID` + `XGETBV` dispatch across 5 ISA tiers:
    1. `AVX512_VNNI` (AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+)
    2. `AVX512` (Intel Skylake-SP / Cascade Lake)
    3. `AVX2_VNNI` — VEX-encoded 256-bit `vpdpbusd` with zero EVEX/ZMM instructions (Intel Core 12th–14th Gen & **Core Ultra 235U / Arrow Lake-U**)
    4. `AVX2` (AVX2 + FMA + F16C — all x86_64 CPUs since ~2013)
    5. `SCALAR` (universal x86_64 fallback)
  - Dynamic atomic work-stealing row chunking automatically balances heterogeneous **Intel P-cores + E-cores** without stalling on slower E-cores.
- **Drop-in OpenAI + `llama-server` + Ollama Server** (`python -m gemma4 serve`):
  - Serves OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), `llama.cpp` (`/completion`, `/health`, `/props`, `/tokenize`, `/detokenize`), and Ollama (`GET /`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat` NDJSON) simultaneously on one port — in pure Python stdlib!
  - **JSON Schema Constrained Decoding** (`gemma4/structured.py`): 100% stdlib token-level logit masking supporting `response_format` (`json_object` / `json_schema`), Ollama `format`, `llama-server` `json_schema`, and CLI `--json` / `--json-schema` — guaranteeing 100% schema-valid JSON for structured tool calling (`anyOf`/`oneOf`, `$ref`/`$defs`, enums, required fields, nested objects/arrays).
  - **Multi-turn KV Prefix Caching**: SWA-safe automatic KV prefix reuse across chat turns.
  - **Server Hardening & Auth**: Optional `--api-key` (`GEMMA4_API_KEY`, constant-time Bearer / `X-API-Key` check), `--max-body-mb` payload limit (`413`), and socket timeouts.
  - **Exact vs Fast PLE Mode**: Fast `Q8_0` PLE compression by default (`41+ tok/s`), or `--ple-exact` / `GEMMA4_PLE_EXACT=1` to keep untouched `F32`/`BF16` PLE weights (`< 2.1e-6` parity vs pure-Python reference, ~39.4 tok/s).
- **License**: Apache License 2.0 ([LICENSE](LICENSE)).

---

## Benchmarks vs `llama.cpp`

Measured on **AMD Ryzen 7 9800X3D** (8 threads, CPU-only, `-ngl 0`), model `gemma-4-E2B-it-Q4_K_M.gguf` (2.89 GiB), comparing `gemma4-py` (`native-avx512_vnni`, zero `.exe`) against Release AVX-512 `llama.cpp` (`llama-bench`, `REPACK=1`, `LLAMAFILE=1`):

| Test | `gemma4-py` (t/s) | `llama.cpp` (t/s) | Speedup (`gemma4-py` / `llama.cpp`) |
| --- | ---: | ---: | ---: |
| `pp32` (prompt prefill, 32 tok) | **708.80 ± 16.17** | 545.61 ± 25.70 | **1.30× (+29.9%)** |
| `pp128` (prompt prefill, 128 tok) | **1048.53 ± 4.25** | 940.18 ± 84.69 | **1.12× (+11.5%)** |
| `tg64` (decode, 64 tok) | **41.63 ± 0.29** | 33.35 ± 0.62 | **1.25× (+24.8%)** |
| `tg128` (decode, 128 tok) | **38.82 ± 2.58** | 32.29 ± 2.49 | **1.20× (+20.2%)** |
| `cold load` (mmap + init) | **243.5 ms** | 2240.2 ms | **9.20× faster** |

### Why is `gemma4-py` faster than `llama.cpp` on Gemma 4?
1. **Zero dynamic computation-graph overhead**: Direct static-arena C execution dedicated strictly to Gemma 4 (no per-token `ggml_cgraph` construction/scheduling across 35+ layers).
2. **Load-time `Q8_0` compression of uncompressed PLE matrices**: In Gemma 4 E2B `Q4_K_M`, `blk.*.inp_gate`, `blk.*.proj` (F32, 110 MB) and `per_layer_model_proj` (BF16, 27.5 MB) account for 137.6 MB/token; compressing them to aligned `Q8_0` at load time (~15 ms) cuts them to **43.8 MB/token** — saving ~94 MB of DRAM traffic per token!
3. **Fused Gemma 4 operations & low-latency spin-wait thread pool**: Single-dispatch fused `Q+K+V`, fused `Gate+Up+GeGLU+inline Q8_K`, vectorized AVX-512/AVX2 GeGLU, monotonic argmax skipping 262,144 `tanhf()` softcaps on greedy decode, prefill pruning before the 20 KV-shared layers, zero-copy cross-layer KV sharing, and non-temporal streaming prefetch (`_MM_HINT_NTA`).
4. **4-token blocked `matmat` prefill + VNNI `vpdpbusd` kernels**: Reuses unpacked quantized weight blocks across multiple prompt tokens in registers.

---

## Quick Start (Zero Install)

Copy the repository (or unzip the air-gap bundle) anywhere on your machine and run with Python 3.9+:

### 1. Single-Prompt Run & Interactive Chat
```bash
# Single prompt (chat template + stats)
python run_gemma4.py run path/to/gemma-4-E2B-it-Q4_K_M.gguf -p "What is the capital of France?" --chat --stats

# Interactive offline terminal chat
python run_gemma4.py chat path/to/gemma-4-E2B-it-Q4_K_M.gguf

# Inspect GGUF architecture, SWA/Full pattern, KV sharing, and detected CPU ISA
python run_gemma4.py inspect path/to/gemma-4-E2B-it-Q4_K_M.gguf

# Throughput benchmark (llama-bench style)
python run_gemma4.py bench path/to/gemma-4-E2B-it-Q4_K_M.gguf -t 8

# Single prompt with strict JSON Schema constrained decoding (tool calling)
python run_gemma4.py run path/to/gemma-4-E2B-it-Q4_K_M.gguf --chat -p "Get weather in Paris in celsius" \
  --json-schema '{"type":"object","properties":{"tool":{"const":"get_weather"},"city":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["tool","city","unit"],"additionalProperties":false}'

# Exact bit-faithful F32/BF16 PLE mode (disables load-time Q8_0 PLE compression)
python run_gemma4.py run path/to/gemma-4-E2B-it-Q4_K_M.gguf -p "Hello" --ple-exact

# Force 100% pure-Python stdlib fallback (zero DLL)
python run_gemma4.py run path/to/gemma-4-E2B-it-Q4_K_M.gguf -p "Hello" --backend pure
```

### 2. Unified OpenAI + `llama-server` + Ollama Server
Start one server on port `11434` (default Ollama port) and connect **any** OpenAI, `llama.cpp`, or Ollama client (add `--api-key` or `GEMMA4_API_KEY` when binding beyond `127.0.0.1`):
```bash
python run_gemma4.py serve path/to/gemma-4-E2B-it-Q4_K_M.gguf --host 127.0.0.1 --port 11434 --model-name gemma4:e2b --api-key my-secret-key
```

- **OpenAI Python SDK (with JSON Schema Structured Tool Calling)**:
  ```python
  from openai import OpenAI
  client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="my-secret-key")
  resp = client.chat.completions.create(
      model="gemma4:e2b",
      messages=[{"role": "user", "content": "Call get_weather for Tokyo in celsius."}],
      response_format={
          "type": "json_schema",
          "json_schema": {
              "name": "tool_call",
              "schema": {
                  "type": "object",
                  "properties": {
                      "name": {"const": "get_weather"},
                      "arguments": {
                          "type": "object",
                          "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}},
                          "required": ["city", "unit"],
                          "additionalProperties": False,
                      },
                  },
                  "required": ["name", "arguments"],
                  "additionalProperties": False,
              },
          },
      },
  )
  print(resp.choices[0].message.content)
  ```
- **Ollama clients (`curl`, `ollama` SDK, `ChatOllama`, Open WebUI Ollama connector — supports `format: "json"` or JSON Schema dict)**:
  ```bash
  curl http://127.0.0.1:11434/api/chat -H "Authorization: Bearer my-secret-key" -d '{
    "model": "gemma4:e2b",
    "messages": [{"role": "user", "content": "Bonjour !"}],
    "format": "json"
  }'
  ```
- **`llama-server` native clients**:
  ```bash
  curl http://127.0.0.1:11434/completion -d '{"prompt": "The capital of France is", "n_predict": 16, "temperature": 0}'
  ```

### 3. Python Library API
```python
from gemma4 import Gemma4Model, SamplingParams

with Gemma4Model("gemma-4-E2B-it-Q4_K_M.gguf", max_ctx=4096, n_threads=8) as model:
    for chunk in model.stream_chat(
        [{"role": "user", "content": "Give me 3 facts about Paris."}],
        max_tokens=128,
        sampling=SamplingParams(temperature=0.7, top_p=0.95),
    ):
        print(chunk, end="", flush=True)
    print("\n", model.last_stats)
```

---

## Air-Gap Deployment & Rebuilding

### Create a Standalone Air-Gap ZIP (~250 KB, Zero `.exe`)
```bash
python scripts/build_airgap_bundle.py
# Output: dist/gemma4-py-airgap.zip (automatically verified: 0 .exe files, 0 third-party imports)
```
Unzip on the air-gapped Windows machine alongside your `.gguf` model and run `python run_gemma4.py ...`.

### Notes for Intel Core Ultra 235U (Arrow Lake-U) & Hybrid Intel CPUs
- `gemma4_native.dll` automatically selects `AVX2_VNNI` (VEX-encoded 256-bit `vpdpbusd`, verified zero EVEX/AVX-512 instructions) on Intel Core Ultra 235U / 12th–14th Gen CPUs.
- Dynamic atomic work-stealing balances P-cores and E-cores automatically; for peak battery/thermal efficiency on 2P+8E laptops, try `-t 8` or `-t 10`.
- You can manually override the ISA tier for diagnostics via `GEMMA4_ISA=SCALAR|AVX2|AVX2_VNNI|AVX512|AVX512_VNNI`.

### Rebuild Native Library (Reproducible Build)
Full compiler flags, deterministic `/Brepro` build provenance, SHA-256 verification, and VEX/EVEX security audits are documented in **[`native/BUILD.md`](native/BUILD.md)** (and verified automatically in CI via [`.github/workflows/build-and-test.yml`](.github/workflows/build-and-test.yml)):
- **Windows (MSVC Build Tools)**: `.\native\build_win.ps1` -> `gemma4/bin/gemma4_native.dll` (deterministic `/Brepro`, static CRT `/MT`, sole dependency `KERNEL32.dll`)
- **Linux (GCC/Clang)**: `bash native/build_linux.sh` -> `gemma4/bin/libgemma4_native.so`

### Tests & Benchmarks
```bash
# Pure stdlib unittest suite (27 tests)
python -m unittest discover -s tests -v

# Side-by-side benchmark vs llama.cpp (when .bench/ is present)
python bench/benchmark.py -t 8 -p 32,128 -n 64,128 -r 3
```

---

## License
Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).

---

## Supported Gemma 4 Architecture Features
- **Models**: Gemma 4 E2B, E4B (and dense Gemma 4 variants with/without PLE) in GGUF v2/v3
- **Quantizations**: `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `BF16`, `F16`, `F32`
- **Architectural primitives**: Per-Layer Embeddings (PLE), Interleaved Sliding Window Attention (SWA) + Global Attention, Cross-Layer KV Sharing, `K=V` sharing, per-head Q/K weighted RMSNorm + weightless V-Norm, NeoX Dual/Proportional RoPE (`p-RoPE` via `rope_freqs.weight`), GeGLU (tanh approx), `layer_output_scale`, tied/untied LM head, `final_logit_softcapping`, exact Gemma 4 SPM-BPE tokenizer & chat template.
