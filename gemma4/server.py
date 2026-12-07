"""Zero-dependency unified HTTP inference server for Gemma 4.

Uses ONLY the Python 3.9+ standard library (``http.server``, ``json``,
``threading``, ``time``, ``datetime``, ``hashlib``, ``re``, ``urllib.parse``,
``uuid``, etc.) with ZERO third-party dependencies.

Simultaneously exposes three API surfaces on the same host and port:

1. **OpenAI-compatible API** (OpenAI Python/JS SDKs, Open WebUI, LangChain,
   Continue, Cursor):
   - ``GET  /v1/models``, ``GET /models``, ``GET /v1/models/<id>``
   - ``POST /v1/chat/completions`` (streaming SSE + non-streaming JSON)
   - ``POST /v1/completions`` (streaming SSE + non-streaming JSON)
2. **llama.cpp (``llama-server``) native API**:
   - ``GET  /health``
   - ``GET  /props``
   - ``POST /completion`` (streaming SSE + non-streaming JSON)
   - ``POST /tokenize``
   - ``POST /detokenize``
3. **Ollama-compatible API** (``ollama`` SDK, LangChain ``ChatOllama``,
   Open WebUI Ollama connector):
   - ``GET  /``, ``HEAD /`` (``"Ollama is running"``)
   - ``GET  /api/version``
   - ``GET  /api/tags``
   - ``GET  /api/ps``
   - ``POST /api/show``
   - ``POST /api/generate`` (NDJSON streaming default + non-streaming JSON)
   - ``POST /api/chat`` (NDJSON streaming default + non-streaming JSON)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Iterator, Mapping, Optional, Sequence
from urllib.parse import urlsplit
import uuid

from .sampler import SamplingParams

__all__ = [
    "Gemma4HTTPServer",
    "Gemma4RequestHandler",
    "create_server",
    "serve_model",
]

_SERVER_VERSION = "0.2.0"
_OLLAMA_BANNER = b"Ollama is running"

_PARAM_SIZE_RE = re.compile(r"(?:^|[-_\s])(E?\d+(?:\.\d+)?[BM](?:-A\d+(?:\.\d+)?[BM])?)(?:$|[-_\s.])", re.IGNORECASE)
_QUANT_RE = re.compile(r"(?:^|[-_\s.])((?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32))(?:$|[-_\s.])", re.IGNORECASE)

_DEFAULT_CHAT_TEMPLATE = (
    "<|turn>system\n{{ .System }}<turn|>\n"
    "<|turn>user\n{{ .Prompt }}<turn|>\n"
    "<|turn>model\n"
)


# ---------------------------------------------------------------------------
# Helpers: timestamps, metadata inference, stop-sequence buffering, sampling
# ---------------------------------------------------------------------------


def _iso_utc(dt: Optional[datetime] = None) -> str:
    """Return an RFC-3339 / ISO-8601 UTC timestamp string (Python 3.9+ safe)."""
    cur = dt if dt is not None else datetime.now(timezone.utc)
    return cur.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _detect_model_path(model: Any) -> str:
    """Best-effort extraction of the model's GGUF file path."""
    for attr in ("model_path", "gguf_path", "file_path", "path"):
        val = getattr(model, attr, None)
        if val:
            return str(val)
    gguf = getattr(model, "gguf", None) or getattr(model, "_gguf", None)
    if gguf is not None:
        val = getattr(gguf, "file_path", None)
        if val:
            return str(val)
    return ""


def _detect_file_size(model: Any, explicit_size: int) -> int:
    """Return ``explicit_size`` if positive, else stat the model file if present."""
    if explicit_size and explicit_size > 0:
        return int(explicit_size)
    mpath = _detect_model_path(model)
    if mpath:
        try:
            return int(os.path.getsize(mpath))
        except OSError:
            pass
    return 0


def _detect_model_alias(model: Any, explicit_name: Optional[str]) -> str:
    """Resolve a clean display alias for the served model."""
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()
    mpath = _detect_model_path(model)
    if mpath:
        stem = Path(mpath).stem
        if stem:
            return stem
    cfg = getattr(model, "config", None)
    cfg_name = getattr(cfg, "name", None) if cfg is not None else None
    if cfg_name and str(cfg_name).strip():
        return str(cfg_name).strip()
    return "gemma4"


def _detect_max_ctx(model: Any) -> int:
    """Resolve active context window size for the served model."""
    for attr in ("max_ctx", "n_ctx"):
        val = getattr(model, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    backend = getattr(model, "backend", None) or getattr(model, "_backend", None)
    if backend is not None:
        val = getattr(backend, "max_ctx", None)
        if isinstance(val, int) and val > 0:
            return val
    cfg = getattr(model, "config", None)
    if cfg is not None:
        val = getattr(cfg, "n_ctx_train", None)
        if isinstance(val, int) and val > 0:
            return val
    return 2048


def _infer_model_details(model: Any, model_alias: str, model_path: str) -> dict[str, Any]:
    """Build Ollama-compatible ``details`` metadata dict."""
    cfg = getattr(model, "config", None)
    arch = str(getattr(cfg, "arch", "gemma4") or "gemma4")
    cfg_name = str(getattr(cfg, "name", "") or "")
    search_blob = " ".join(part for part in (model_alias, Path(model_path).stem if model_path else "", cfg_name) if part)

    param_size = "unknown"
    m_size = _PARAM_SIZE_RE.search(search_blob)
    if m_size:
        param_size = m_size.group(1).upper()
    elif cfg is not None:
        n_embd = getattr(cfg, "n_embd", 0)
        n_layer = getattr(cfg, "n_layer", 0)
        if n_embd and n_layer:
            if n_embd <= 1536:
                param_size = "E2B"
            elif n_embd <= 2560:
                param_size = "E4B"
            else:
                param_size = f"{n_layer}L"

    quant_level = "unknown"
    m_quant = _QUANT_RE.search(search_blob)
    if m_quant:
        quant_level = m_quant.group(1).upper()

    return {
        "parent_model": "",
        "format": "gguf",
        "family": arch,
        "families": [arch],
        "parameter_size": param_size,
        "quantization_level": quant_level,
    }


def _normalize_stop(raw_stop: Any) -> list[str]:
    """Normalize a ``stop`` parameter (None, str, or sequence of str) into non-empty strings."""
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, Sequence) and not isinstance(raw_stop, (bytes, bytearray)):
        seen: set[str] = set()
        out: list[str] = []
        for item in raw_stop:
            if isinstance(item, str) and item and item not in seen:
                seen.add(item)
                out.append(item)
        return out
    return []


def _parse_optional_float(value: Any, default: float) -> float:
    """Convert ``value`` to float if not None, otherwise return ``default``."""
    if value is None:
        return default
    return float(value)


def _parse_optional_int(value: Any, default: int) -> int:
    """Convert ``value`` to int if not None, otherwise return ``default``."""
    if value is None:
        return default
    return int(value)


def _build_sampling(
    source: Mapping[str, Any],
    *,
    default_temperature: float = 0.7,
) -> SamplingParams:
    """Construct ``SamplingParams`` from a request dict or Ollama ``options`` dict."""
    temp = _parse_optional_float(source.get("temperature"), default_temperature)
    top_k = _parse_optional_int(source.get("top_k"), 64)
    top_p = _parse_optional_float(source.get("top_p"), 0.95)
    min_p = _parse_optional_float(source.get("min_p"), 0.05)

    raw_rp = source.get("repeat_penalty")
    if raw_rp is None:
        raw_rp = source.get("repetition_penalty")
    repeat_penalty = _parse_optional_float(raw_rp, 1.0)
    repeat_last_n = _parse_optional_int(source.get("repeat_last_n"), 64)

    raw_seed = source.get("seed")
    seed: Optional[int] = None
    if raw_seed is not None:
        seed_int = int(raw_seed)
        if seed_int >= 0:
            seed = seed_int

    return SamplingParams(
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repeat_penalty=repeat_penalty,
        repeat_last_n=repeat_last_n,
        seed=seed,
    )


def _extract_stats(model: Any, elapsed_ms: float) -> dict[str, Any]:
    """Safely read ``model.last_stats`` and return normalized numeric counters."""
    stats = getattr(model, "last_stats", None)
    prompt_tokens = int(getattr(stats, "prompt_tokens", 0) or 0)
    generated_tokens = int(getattr(stats, "generated_tokens", 0) or 0)
    prefill_ms = float(getattr(stats, "prefill_ms", 0.0) or 0.0)
    decode_ms = float(getattr(stats, "decode_ms", 0.0) or 0.0)
    prompt_tps = float(getattr(stats, "prompt_tps", 0.0) or 0.0)
    decode_tps = float(getattr(stats, "decode_tps", 0.0) or 0.0)

    if prefill_ms <= 0.0 and decode_ms <= 0.0 and elapsed_ms > 0.0:
        decode_ms = elapsed_ms

    if prompt_tps <= 0.0 and prompt_tokens > 0 and prefill_ms > 0.0:
        prompt_tps = prompt_tokens / (prefill_ms / 1000.0)
    if decode_tps <= 0.0 and generated_tokens > 0 and decode_ms > 0.0:
        decode_tps = generated_tokens / (decode_ms / 1000.0)

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "prompt_tps": prompt_tps,
        "decode_tps": decode_tps,
        "total_ms": max(elapsed_ms, prefill_ms + decode_ms),
    }


def _llama_timings(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Format timing fields matching ``llama-server``."""
    p_n = int(stats["prompt_tokens"])
    p_ms = float(stats["prefill_ms"])
    g_n = int(stats["generated_tokens"])
    g_ms = float(stats["decode_ms"])
    return {
        "prompt_n": p_n,
        "prompt_ms": round(p_ms, 3),
        "prompt_per_token_ms": round(p_ms / p_n, 3) if p_n > 0 else 0.0,
        "prompt_per_second": round(float(stats["prompt_tps"]), 3),
        "predicted_n": g_n,
        "predicted_ms": round(g_ms, 3),
        "predicted_per_token_ms": round(g_ms / g_n, 3) if g_n > 0 else 0.0,
        "predicted_per_second": round(float(stats["decode_tps"]), 3),
    }


def _ollama_durations(stats: Mapping[str, Any], load_ms: float) -> dict[str, int]:
    """Format Ollama duration fields in integer nanoseconds."""
    return {
        "total_duration": int(round(float(stats["total_ms"]) * 1_000_000.0)),
        "load_duration": int(round(max(0.0, float(load_ms)) * 1_000_000.0)),
        "prompt_eval_count": int(stats["prompt_tokens"]),
        "prompt_eval_duration": int(round(float(stats["prefill_ms"]) * 1_000_000.0)),
        "eval_count": int(stats["generated_tokens"]),
        "eval_duration": int(round(float(stats["decode_ms"]) * 1_000_000.0)),
    }


class _StopSequenceFilter:
    """Streaming stop-sequence filter that NEVER emits a partial stop string.

    Buffers up to ``max_stop_len - 1`` trailing characters whenever the tail
    of the buffered output matches a non-empty proper prefix of any configured
    stop sequence. As soon as a full stop sequence appears, only the text
    strictly preceding the earliest match is emitted and ``stopped`` becomes
    ``True``.
    """

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        self._stops: tuple[str, ...] = tuple(s for s in stop_sequences if s)
        self._max_len: int = max((len(s) for s in self._stops), default=0)
        self._buf: str = ""
        self.stopped: bool = False
        self.matched_stop: str = ""

    def feed(self, piece: str) -> str:
        """Feed a newly decoded text piece and return safe-to-emit text."""
        if self.stopped or not piece:
            return ""
        if not self._stops:
            return piece

        buf = self._buf + piece

        # Locate the earliest complete stop-sequence match in ``buf``.
        best_idx = -1
        best_stop = ""
        for stop in self._stops:
            idx = buf.find(stop)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
                best_stop = stop

        if best_idx != -1:
            self.stopped = True
            self.matched_stop = best_stop
            self._buf = ""
            return buf[:best_idx]

        # Hold back the longest suffix of ``buf`` (at most max_len - 1 chars)
        # that is a proper prefix of any stop sequence.
        hold = 0
        max_check = min(len(buf), self._max_len - 1)
        if max_check > 0:
            for length in range(max_check, 0, -1):
                tail = buf[-length:]
                for stop in self._stops:
                    if len(stop) > length and stop.startswith(tail):
                        hold = length
                        break
                if hold:
                    break

        if hold:
            emit = buf[:-hold]
            self._buf = buf[-hold:]
            return emit

        self._buf = ""
        return buf

    def flush(self) -> str:
        """Flush any remaining buffered text when the upstream generator ends."""
        if self.stopped or not self._buf:
            self._buf = ""
            return ""
        tail = self._buf
        self._buf = ""
        return tail


def _finish_reason(
    *,
    stopped_by_seq: bool,
    generated_tokens: int,
    max_tokens: int,
) -> str:
    """Compute standard ``'stop'`` vs ``'length'`` termination reason."""
    if stopped_by_seq:
        return "stop"
    if max_tokens > 0 and generated_tokens >= max_tokens:
        return "length"
    return "stop"


class _PayloadTooLargeError(Exception):
    """Raised when an incoming HTTP request body exceeds ``max_body_bytes``."""


def _parse_openai_response_format(
    raw_rf: Any,
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Parse OpenAI ``response_format`` into ``(json_mode, json_schema)``."""
    if not isinstance(raw_rf, Mapping):
        return False, None
    rf_type = str(raw_rf.get("type") or "").strip().lower()
    if rf_type == "json_object":
        return True, None
    if rf_type == "json_schema":
        js = raw_rf.get("json_schema")
        if isinstance(js, Mapping):
            inner = js.get("schema")
            if isinstance(inner, Mapping):
                return False, dict(inner)
            if any(k in js for k in ("type", "properties", "anyOf", "oneOf", "items", "$ref")):
                return False, dict(js)
        direct_schema = raw_rf.get("schema")
        if isinstance(direct_schema, Mapping):
            return False, dict(direct_schema)
        return True, None
    return False, None


def _parse_ollama_format(raw_fmt: Any) -> tuple[bool, Optional[dict[str, Any]]]:
    """Parse Ollama ``format`` field into ``(json_mode, json_schema)``."""
    if raw_fmt == "json":
        return True, None
    if isinstance(raw_fmt, Mapping):
        return False, dict(raw_fmt)
    return False, None


# ---------------------------------------------------------------------------
# HTTP Server & Request Handler
# ---------------------------------------------------------------------------


class Gemma4HTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server sharing a single ``Gemma4Model`` safely."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        model: Any,
        *,
        model_name: Optional[str] = None,
        file_size: int = 0,
        quiet: bool = False,
        api_key: Optional[str] = None,
        max_body_bytes: int = 10 * 1024 * 1024,
        request_timeout: float = 120.0,
    ) -> None:
        self.model: Any = model
        self.model_path: str = _detect_model_path(model)
        self.model_alias: str = _detect_model_alias(model, model_name)
        self.file_size: int = _detect_file_size(model, file_size)
        self.max_ctx: int = _detect_max_ctx(model)
        self.backend_name: str = str(getattr(model, "backend_name", "unknown") or "unknown")
        self.load_ms: float = float(getattr(model, "load_ms", 0.0) or 0.0)
        self.created_ts: int = int(time.time())
        self.modified_at: str = _iso_utc()
        self.details: dict[str, Any] = _infer_model_details(
            model, self.model_alias, self.model_path
        )
        self.digest: str = hashlib.sha256(
            f"{self.model_alias}:{self.file_size}:{self.model_path}".encode("utf-8")
        ).hexdigest()
        self.quiet: bool = quiet
        self.api_key: Optional[str] = api_key if (api_key is not None and api_key != "") else None
        self.max_body_bytes: int = max(1, int(max_body_bytes))
        self.request_timeout: float = float(request_timeout)

        # Serializes stateful KV-cache generation across concurrent HTTP clients
        # without blocking /health, /, /v1/models, /api/tags, /api/version, etc.
        self.generation_lock: threading.Lock = threading.Lock()
        # Separate lightweight lock for tokenizer endpoints (guards lazy regex init)
        self.tokenizer_lock: threading.Lock = threading.Lock()

        super().__init__(server_address, Gemma4RequestHandler)


class Gemma4RequestHandler(BaseHTTPRequestHandler):
    """Unified OpenAI + llama.cpp + Ollama HTTP request handler."""

    protocol_version = "HTTP/1.1"
    server: Gemma4HTTPServer

    def setup(self) -> None:
        super().setup()
        timeout = getattr(self.server, "request_timeout", None)
        if timeout is not None and timeout > 0:
            self.connection.settimeout(timeout)

    # -- Logging -------------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write(
            "[gemma4-server] %s - %s\n"
            % (self.address_string(), format % args)
        )

    # -- Low-level HTTP helpers ----------------------------------------------

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        head_only: bool = False,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self._send_cors_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)
        self.wfile.flush()

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            "application/json; charset=utf-8",
            extra_headers=extra_headers,
        )

    def _send_error_json(
        self,
        status: int,
        message: str,
        error_type: str = "invalid_request_error",
    ) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": error_type}},
        )

    def _check_auth(self, *, head_only: bool = False) -> bool:
        """Verify ``Authorization: Bearer`` or ``X-API-Key`` when ``api_key`` is configured."""
        expected = getattr(self.server, "api_key", None)
        if not expected:
            return True

        candidate = ""
        auth_header = self.headers.get("Authorization")
        if auth_header:
            stripped = auth_header.strip()
            if len(stripped) >= 7 and stripped[:7].lower() == "bearer ":
                candidate = stripped[7:].strip()
        if not candidate:
            x_api_key = self.headers.get("X-API-Key")
            if x_api_key:
                candidate = x_api_key.strip()

        if candidate and hmac.compare_digest(candidate, expected):
            return True

        payload = {
            "error": {
                "message": "Invalid or missing API key",
                "type": "authentication_error",
                "code": "invalid_api_key",
            }
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            401,
            raw,
            "application/json; charset=utf-8",
            head_only=head_only,
            extra_headers={"WWW-Authenticate": "Bearer"},
        )
        return False

    def _begin_chunked_stream(self, content_type: str) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_chunk(self, data: bytes) -> None:
        if not data:
            return
        header = f"{len(data):x}\r\n".encode("ascii")
        self.wfile.write(header)
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _end_chunked_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _write_sse_json(self, payload: Any) -> None:
        line = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
        self._write_chunk(line.encode("utf-8"))

    def _write_sse_done(self) -> None:
        self._write_chunk(b"data: [DONE]\n\n")

    def _write_ndjson(self, payload: Any) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        self._write_chunk(line.encode("utf-8"))

    def _read_request_body(self) -> bytes:
        max_bytes = getattr(self.server, "max_body_bytes", 10 * 1024 * 1024)
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline()
                if not size_line:
                    break
                size_str = size_line.split(b";", 1)[0].strip()
                if not size_str:
                    continue
                chunk_len = int(size_str, 16)
                if chunk_len == 0:
                    # Drain optional trailer lines until blank line
                    while True:
                        trailer = self.rfile.readline()
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                total += chunk_len
                if total > max_bytes:
                    raise _PayloadTooLargeError(
                        f"Request body exceeds maximum allowed size of {max_bytes} bytes"
                    )
                chunks.append(self.rfile.read(chunk_len))
                self.rfile.readline()  # trailing CRLF
            return b"".join(chunks)

        cl = self.headers.get("Content-Length")
        if not cl:
            return b""
        length = int(cl)
        if length <= 0:
            return b""
        if length > max_bytes:
            raise _PayloadTooLargeError(
                f"Request Content-Length ({length} bytes) exceeds maximum allowed size of {max_bytes} bytes"
            )
        return self.rfile.read(length)

    def _read_json_body(self, *, allow_empty: bool = False) -> Optional[dict[str, Any]]:
        try:
            raw = self._read_request_body()
        except _PayloadTooLargeError as exc:
            self._send_error_json(413, str(exc), error_type="invalid_request_error")
            return None
        except Exception as exc:
            self._send_error_json(400, f"Failed to read request body: {exc}")
            return None

        if not raw.strip():
            if allow_empty:
                return {}
            self._send_error_json(400, "Request body must be a JSON object")
            return None

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_error_json(400, f"Invalid JSON payload: {exc}")
            return None

        if not isinstance(parsed, dict):
            self._send_error_json(400, "JSON body must be an object")
            return None
        return parsed

    def _normalized_path(self) -> str:
        path = urlsplit(self.path).path
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/")
        return path or "/"

    # -- HTTP verb dispatch --------------------------------------------------

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()

    def do_HEAD(self) -> None:
        path = self._normalized_path()
        if path == "/":
            self._send_bytes(200, _OLLAMA_BANNER, "text/plain; charset=utf-8", head_only=True)
            return
        if path == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self._send_bytes(200, body, "application/json; charset=utf-8", head_only=True)
            return
        if not self._check_auth(head_only=True):
            return
        self._send_bytes(404, b"", "application/json; charset=utf-8", head_only=True)

    def do_GET(self) -> None:
        path = self._normalized_path()
        if path == "/":
            self._send_bytes(200, _OLLAMA_BANNER, "text/plain; charset=utf-8")
            return
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if not self._check_auth():
            return
        if path == "/props":
            self._handle_props()
            return
        if path in ("/v1/models", "/models"):
            self._handle_openai_models()
            return
        if path.startswith("/v1/models/") or path.startswith("/models/"):
            self._handle_openai_model_single(path)
            return
        if path == "/api/version":
            self._send_json(200, {"version": _SERVER_VERSION})
            return
        if path == "/api/tags":
            self._handle_ollama_tags()
            return
        if path == "/api/ps":
            self._handle_ollama_ps()
            return
        self._send_error_json(404, f"Unknown endpoint: GET {path}", error_type="not_found_error")

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = self._normalized_path()
        if path == "/v1/chat/completions":
            self._handle_openai_chat_completions()
            return
        if path == "/v1/completions":
            self._handle_openai_completions()
            return
        if path == "/completion":
            self._handle_llama_completion()
            return
        if path == "/tokenize":
            self._handle_llama_tokenize()
            return
        if path == "/detokenize":
            self._handle_llama_detokenize()
            return
        if path == "/api/show":
            self._handle_ollama_show()
            return
        if path == "/api/generate":
            self._handle_ollama_generate()
            return
        if path == "/api/chat":
            self._handle_ollama_chat()
            return
        self._send_error_json(404, f"Unknown endpoint: POST {path}", error_type="not_found_error")

    # -- Metadata / Health / Tokenize handlers (lock-free w.r.t. generation) -

    def _openai_model_object(self) -> dict[str, Any]:
        return {
            "id": self.server.model_alias,
            "object": "model",
            "created": self.server.created_ts,
            "owned_by": "gemma4-py",
        }

    def _handle_openai_models(self) -> None:
        self._send_json(
            200,
            {
                "object": "list",
                "data": [self._openai_model_object()],
            },
        )

    def _handle_openai_model_single(self, path: str) -> None:
        requested = path.rsplit("/", 1)[-1]
        obj = self._openai_model_object()
        if requested and requested != self.server.model_alias:
            obj = dict(obj, id=requested)
        self._send_json(200, obj)

    def _handle_props(self) -> None:
        self._send_json(
            200,
            {
                "default_generation_settings": {
                    "n_ctx": self.server.max_ctx,
                    "model": self.server.model_alias,
                },
                "total_slots": 1,
                "model_path": self.server.model_path,
                "backend": self.server.backend_name,
            },
        )

    def _handle_llama_tokenize(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        content = body.get("content")
        if not isinstance(content, str):
            self._send_error_json(400, "'content' must be a string")
            return
        add_special = bool(body.get("add_special", False))
        parse_special = bool(body.get("parse_special", True))
        try:
            with self.server.tokenizer_lock:
                tokens = self.server.model.tokenizer.encode(
                    content,
                    add_bos=add_special,
                    parse_special=parse_special,
                )
        except Exception as exc:
            self._send_error_json(500, f"Tokenization failed: {exc}", error_type="server_error")
            return
        self._send_json(200, {"tokens": list(tokens)})

    def _handle_llama_detokenize(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        tokens = body.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            self._send_error_json(400, "'tokens' must be a list of integers")
            return
        try:
            with self.server.tokenizer_lock:
                content = self.server.model.tokenizer.decode(tokens, skip_special=False)
        except Exception as exc:
            self._send_error_json(500, f"Detokenization failed: {exc}", error_type="server_error")
            return
        self._send_json(200, {"content": content})

    def _handle_ollama_tags(self) -> None:
        srv = self.server
        self._send_json(
            200,
            {
                "models": [
                    {
                        "name": srv.model_alias,
                        "model": srv.model_alias,
                        "modified_at": srv.modified_at,
                        "size": srv.file_size,
                        "digest": srv.digest,
                        "details": dict(srv.details),
                    }
                ]
            },
        )

    def _handle_ollama_ps(self) -> None:
        srv = self.server
        expires_at = _iso_utc(datetime.now(timezone.utc) + timedelta(hours=1))
        self._send_json(
            200,
            {
                "models": [
                    {
                        "name": srv.model_alias,
                        "model": srv.model_alias,
                        "size": srv.file_size,
                        "digest": srv.digest,
                        "details": dict(srv.details),
                        "expires_at": expires_at,
                        "size_vram": 0,
                    }
                ]
            },
        )

    def _handle_ollama_show(self) -> None:
        body = self._read_json_body(allow_empty=True)
        if body is None:
            return
        srv = self.server
        cfg = getattr(srv.model, "config", None)
        tok = getattr(srv.model, "tokenizer", None)

        arch = str(getattr(cfg, "arch", "gemma4") or "gemma4")
        n_ctx_train = int(getattr(cfg, "n_ctx_train", srv.max_ctx) or srv.max_ctx)
        n_embd = int(getattr(cfg, "n_embd", 0) or 0)
        n_layer = int(getattr(cfg, "n_layer", 0) or 0)
        n_vocab = int(getattr(cfg, "n_vocab", 0) or 0)
        template = getattr(tok, "chat_template", None) or _DEFAULT_CHAT_TEMPLATE

        model_ref = srv.model_path or srv.model_alias
        self._send_json(
            200,
            {
                "modelfile": f"FROM {model_ref}\n",
                "parameters": "temperature 0.7\ntop_p 0.95\ntop_k 64\n",
                "template": template,
                "details": dict(srv.details),
                "model_info": {
                    "general.architecture": arch,
                    "general.name": str(getattr(cfg, "name", srv.model_alias) or srv.model_alias),
                    f"{arch}.context_length": n_ctx_train,
                    f"{arch}.embedding_length": n_embd,
                    f"{arch}.block_count": n_layer,
                    f"{arch}.vocab_size": n_vocab,
                },
            },
        )

    # -- Shared generation runner --------------------------------------------

    def _iter_filtered(
        self,
        stream_iter: Iterator[str],
        stop_filter: _StopSequenceFilter,
    ) -> Iterator[str]:
        """Yield stop-filtered text chunks and always close ``stream_iter``."""
        try:
            for piece in stream_iter:
                if not piece:
                    continue
                emit = stop_filter.feed(piece)
                if emit:
                    yield emit
                if stop_filter.stopped:
                    break
            else:
                tail = stop_filter.flush()
                if tail:
                    yield tail
        finally:
            close_fn = getattr(stream_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    # -- OpenAI: POST /v1/chat/completions -----------------------------------

    def _handle_openai_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "'messages' must be a non-empty list")
            return

        resp_model = str(body.get("model") or self.server.model_alias)
        stream = bool(body.get("stream", False))
        raw_max = body.get("max_completion_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
        max_tokens = _parse_optional_int(raw_max, 512)
        if max_tokens < 0:
            max_tokens = self.server.max_ctx

        sampling = _build_sampling(body, default_temperature=0.7)
        stops = _normalize_stop(body.get("stop"))
        enable_thinking = bool(
            body.get("enable_thinking")
            if body.get("enable_thinking") is not None
            else body.get("think", False)
        )
        stream_options = body.get("stream_options")
        include_usage = bool(
            isinstance(stream_options, Mapping) and stream_options.get("include_usage")
        )
        json_mode, json_schema = _parse_openai_response_format(body.get("response_format"))

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stop_filter = _StopSequenceFilter(stops)

        if not stream:
            t0 = time.perf_counter()
            chunks: list[str] = []
            try:
                with self.server.generation_lock:
                    gen = self.server.model.stream_chat(
                        messages,
                        max_tokens=max_tokens,
                        sampling=sampling,
                        enable_thinking=enable_thinking,
                        json_schema=json_schema,
                        json_mode=json_mode,
                    )
                    for out_piece in self._iter_filtered(gen, stop_filter):
                        chunks.append(out_piece)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stats = _extract_stats(self.server.model, elapsed_ms)
            except Exception as exc:
                self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                return

            full_text = "".join(chunks)
            reason = _finish_reason(
                stopped_by_seq=stop_filter.stopped,
                generated_tokens=stats["generated_tokens"],
                max_tokens=max_tokens,
            )
            prompt_tok = stats["prompt_tokens"]
            cmpl_tok = stats["generated_tokens"]
            self._send_json(
                200,
                {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": full_text,
                            },
                            "finish_reason": reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": cmpl_tok,
                        "total_tokens": prompt_tok + cmpl_tok,
                    },
                    "timings": _llama_timings(stats),
                },
            )
            return

        # Streaming SSE mode
        try:
            with self.server.generation_lock:
                self._begin_chunked_stream("text/event-stream; charset=utf-8")
                self._write_sse_json(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": resp_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                t0 = time.perf_counter()
                gen = self.server.model.stream_chat(
                    messages,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    enable_thinking=enable_thinking,
                    json_schema=json_schema,
                    json_mode=json_mode,
                )
                for out_piece in self._iter_filtered(gen, stop_filter):
                    self._write_sse_json(
                        {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": out_piece},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = _extract_stats(self.server.model, elapsed_ms)

                reason = _finish_reason(
                    stopped_by_seq=stop_filter.stopped,
                    generated_tokens=stats["generated_tokens"],
                    max_tokens=max_tokens,
                )
                final_chunk: dict[str, Any] = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": reason,
                        }
                    ],
                }
                if include_usage:
                    p_tok = stats["prompt_tokens"]
                    c_tok = stats["generated_tokens"]
                    final_chunk["usage"] = {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                    }
                self._write_sse_json(final_chunk)
                self._write_sse_done()
                self._end_chunked_stream()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self.log_message("Streaming /v1/chat/completions error: %s", exc)

    # -- OpenAI: POST /v1/completions ----------------------------------------

    def _handle_openai_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        raw_prompt = body.get("prompt")
        if raw_prompt is None:
            self._send_error_json(400, "'prompt' is required")
            return
        if isinstance(raw_prompt, list):
            if not raw_prompt:
                prompt = ""
            else:
                prompt = str(raw_prompt[0])
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            self._send_error_json(400, "'prompt' must be a string or list of strings")
            return

        resp_model = str(body.get("model") or self.server.model_alias)
        stream = bool(body.get("stream", False))
        max_tokens = _parse_optional_int(body.get("max_tokens"), 512)
        if max_tokens < 0:
            max_tokens = self.server.max_ctx

        sampling = _build_sampling(body, default_temperature=0.7)
        stops = _normalize_stop(body.get("stop"))
        stream_options = body.get("stream_options")
        include_usage = bool(
            isinstance(stream_options, Mapping) and stream_options.get("include_usage")
        )
        json_mode, json_schema = _parse_openai_response_format(body.get("response_format"))

        cmpl_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stop_filter = _StopSequenceFilter(stops)

        if not stream:
            t0 = time.perf_counter()
            chunks: list[str] = []
            try:
                with self.server.generation_lock:
                    gen = self.server.model.stream_generate(
                        prompt,
                        max_tokens=max_tokens,
                        sampling=sampling,
                        add_bos=True,
                        stop_on_eog=True,
                        json_schema=json_schema,
                        json_mode=json_mode,
                    )
                    for out_piece in self._iter_filtered(gen, stop_filter):
                        chunks.append(out_piece)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stats = _extract_stats(self.server.model, elapsed_ms)
            except Exception as exc:
                self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                return

            full_text = "".join(chunks)
            reason = _finish_reason(
                stopped_by_seq=stop_filter.stopped,
                generated_tokens=stats["generated_tokens"],
                max_tokens=max_tokens,
            )
            prompt_tok = stats["prompt_tokens"]
            cmpl_tok = stats["generated_tokens"]
            self._send_json(
                200,
                {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "text": full_text,
                            "logprobs": None,
                            "finish_reason": reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": cmpl_tok,
                        "total_tokens": prompt_tok + cmpl_tok,
                    },
                    "timings": _llama_timings(stats),
                },
            )
            return

        # Streaming SSE mode
        try:
            with self.server.generation_lock:
                self._begin_chunked_stream("text/event-stream; charset=utf-8")
                t0 = time.perf_counter()
                gen = self.server.model.stream_generate(
                    prompt,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    add_bos=True,
                    stop_on_eog=True,
                    json_schema=json_schema,
                    json_mode=json_mode,
                )
                for out_piece in self._iter_filtered(gen, stop_filter):
                    self._write_sse_json(
                        {
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": resp_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": out_piece,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = _extract_stats(self.server.model, elapsed_ms)

                reason = _finish_reason(
                    stopped_by_seq=stop_filter.stopped,
                    generated_tokens=stats["generated_tokens"],
                    max_tokens=max_tokens,
                )
                final_chunk: dict[str, Any] = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "logprobs": None,
                            "finish_reason": reason,
                        }
                    ],
                }
                if include_usage:
                    p_tok = stats["prompt_tokens"]
                    c_tok = stats["generated_tokens"]
                    final_chunk["usage"] = {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                    }
                self._write_sse_json(final_chunk)
                self._write_sse_done()
                self._end_chunked_stream()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self.log_message("Streaming /v1/completions error: %s", exc)

    # -- llama.cpp native: POST /completion ----------------------------------

    def _handle_llama_completion(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        prompt = body.get("prompt")
        if prompt is None:
            prompt = ""
        elif not isinstance(prompt, str):
            self._send_error_json(400, "'prompt' must be a string")
            return

        raw_n_predict = body.get("n_predict")
        if raw_n_predict is None:
            raw_n_predict = body.get("max_tokens")
        n_predict = _parse_optional_int(raw_n_predict, 256)
        if n_predict < 0:
            n_predict = self.server.max_ctx

        stream = bool(body.get("stream", False))
        sampling = _build_sampling(body, default_temperature=0.7)
        stops = _normalize_stop(body.get("stop"))
        stop_filter = _StopSequenceFilter(stops)
        raw_schema = body.get("json_schema")
        json_schema: Optional[dict[str, Any]] = (
            dict(raw_schema) if isinstance(raw_schema, Mapping) else None
        )

        if not stream:
            t0 = time.perf_counter()
            chunks: list[str] = []
            try:
                with self.server.generation_lock:
                    gen = self.server.model.stream_generate(
                        prompt,
                        max_tokens=n_predict,
                        sampling=sampling,
                        add_bos=True,
                        stop_on_eog=True,
                        json_schema=json_schema,
                    )
                    for out_piece in self._iter_filtered(gen, stop_filter):
                        chunks.append(out_piece)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stats = _extract_stats(self.server.model, elapsed_ms)
            except Exception as exc:
                self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                return

            reason = _finish_reason(
                stopped_by_seq=stop_filter.stopped,
                generated_tokens=stats["generated_tokens"],
                max_tokens=n_predict,
            )
            self._send_json(
                200,
                {
                    "content": "".join(chunks),
                    "model": self.server.model_alias,
                    "stop": True,
                    "stopped_eos": (not stop_filter.stopped and reason == "stop"),
                    "stopped_limit": (reason == "length"),
                    "stopped_word": stop_filter.stopped,
                    "stopping_word": stop_filter.matched_stop,
                    "tokens_evaluated": stats["prompt_tokens"],
                    "tokens_predicted": stats["generated_tokens"],
                    "timings": _llama_timings(stats),
                },
            )
            return

        # Streaming SSE mode
        try:
            with self.server.generation_lock:
                self._begin_chunked_stream("text/event-stream; charset=utf-8")
                t0 = time.perf_counter()
                gen = self.server.model.stream_generate(
                    prompt,
                    max_tokens=n_predict,
                    sampling=sampling,
                    add_bos=True,
                    stop_on_eog=True,
                    json_schema=json_schema,
                )
                for out_piece in self._iter_filtered(gen, stop_filter):
                    self._write_sse_json({"content": out_piece, "stop": False})
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = _extract_stats(self.server.model, elapsed_ms)

                reason = _finish_reason(
                    stopped_by_seq=stop_filter.stopped,
                    generated_tokens=stats["generated_tokens"],
                    max_tokens=n_predict,
                )
                self._write_sse_json(
                    {
                        "content": "",
                        "model": self.server.model_alias,
                        "stop": True,
                        "stopped_eos": (not stop_filter.stopped and reason == "stop"),
                        "stopped_limit": (reason == "length"),
                        "stopped_word": stop_filter.stopped,
                        "stopping_word": stop_filter.matched_stop,
                        "tokens_evaluated": stats["prompt_tokens"],
                        "tokens_predicted": stats["generated_tokens"],
                        "timings": _llama_timings(stats),
                    }
                )
                self._end_chunked_stream()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self.log_message("Streaming /completion error: %s", exc)

    # -- Ollama: POST /api/generate ------------------------------------------

    def _handle_ollama_generate(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        resp_model = str(body.get("model") or self.server.model_alias)
        prompt = body.get("prompt")
        if prompt is None:
            prompt = ""
        elif not isinstance(prompt, str):
            self._send_error_json(400, "'prompt' must be a string")
            return

        system_prompt = body.get("system")
        raw = bool(body.get("raw", False))
        # IMPORTANT: Ollama defaults stream to True!
        stream = bool(body.get("stream", True))
        think = bool(body.get("think", False))

        options = body.get("options")
        opt_map: Mapping[str, Any] = options if isinstance(options, Mapping) else {}
        sampling = _build_sampling(opt_map, default_temperature=0.7)

        raw_num_predict = opt_map.get("num_predict")
        if raw_num_predict is None:
            max_tokens = 512
        else:
            np_int = int(raw_num_predict)
            max_tokens = self.server.max_ctx if np_int <= 0 else np_int

        stops = _normalize_stop(opt_map.get("stop") if "stop" in opt_map else body.get("stop"))
        stop_filter = _StopSequenceFilter(stops)
        json_mode, json_schema = _parse_ollama_format(body.get("format"))

        use_raw = raw or ("<|turn>" in prompt)
        chat_messages: list[dict[str, str]] = []
        if not use_raw:
            if isinstance(system_prompt, str) and system_prompt:
                chat_messages.append({"role": "system", "content": system_prompt})
            chat_messages.append({"role": "user", "content": prompt})

        def _start_gen() -> Iterator[str]:
            if use_raw:
                return self.server.model.stream_generate(
                    prompt,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    add_bos=True,
                    stop_on_eog=True,
                    json_schema=json_schema,
                    json_mode=json_mode,
                )
            return self.server.model.stream_chat(
                chat_messages,
                max_tokens=max_tokens,
                sampling=sampling,
                enable_thinking=think,
                json_schema=json_schema,
                json_mode=json_mode,
            )

        if not stream:
            t0 = time.perf_counter()
            chunks: list[str] = []
            try:
                with self.server.generation_lock:
                    gen = _start_gen()
                    for out_piece in self._iter_filtered(gen, stop_filter):
                        chunks.append(out_piece)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stats = _extract_stats(self.server.model, elapsed_ms)
            except Exception as exc:
                self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                return

            reason = _finish_reason(
                stopped_by_seq=stop_filter.stopped,
                generated_tokens=stats["generated_tokens"],
                max_tokens=max_tokens,
            )
            payload: dict[str, Any] = {
                "model": resp_model,
                "created_at": _iso_utc(),
                "response": "".join(chunks),
                "done": True,
                "done_reason": reason,
            }
            payload.update(_ollama_durations(stats, self.server.load_ms))
            self._send_json(200, payload)
            return

        # Streaming NDJSON mode
        try:
            with self.server.generation_lock:
                self._begin_chunked_stream("application/x-ndjson")
                t0 = time.perf_counter()
                gen = _start_gen()
                for out_piece in self._iter_filtered(gen, stop_filter):
                    self._write_ndjson(
                        {
                            "model": resp_model,
                            "created_at": _iso_utc(),
                            "response": out_piece,
                            "done": False,
                        }
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = _extract_stats(self.server.model, elapsed_ms)

                reason = _finish_reason(
                    stopped_by_seq=stop_filter.stopped,
                    generated_tokens=stats["generated_tokens"],
                    max_tokens=max_tokens,
                )
                final_obj: dict[str, Any] = {
                    "model": resp_model,
                    "created_at": _iso_utc(),
                    "response": "",
                    "done": True,
                    "done_reason": reason,
                }
                final_obj.update(_ollama_durations(stats, self.server.load_ms))
                self._write_ndjson(final_obj)
                self._end_chunked_stream()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self.log_message("Streaming /api/generate error: %s", exc)

    # -- Ollama: POST /api/chat ----------------------------------------------

    def _handle_ollama_chat(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "'messages' must be a non-empty list")
            return

        resp_model = str(body.get("model") or self.server.model_alias)
        # IMPORTANT: Ollama defaults stream to True!
        stream = bool(body.get("stream", True))
        think = bool(body.get("think", False))

        options = body.get("options")
        opt_map: Mapping[str, Any] = options if isinstance(options, Mapping) else {}
        sampling = _build_sampling(opt_map, default_temperature=0.7)

        raw_num_predict = opt_map.get("num_predict")
        if raw_num_predict is None:
            max_tokens = 512
        else:
            np_int = int(raw_num_predict)
            max_tokens = self.server.max_ctx if np_int <= 0 else np_int

        stops = _normalize_stop(opt_map.get("stop") if "stop" in opt_map else body.get("stop"))
        stop_filter = _StopSequenceFilter(stops)
        json_mode, json_schema = _parse_ollama_format(body.get("format"))

        if not stream:
            t0 = time.perf_counter()
            chunks: list[str] = []
            try:
                with self.server.generation_lock:
                    gen = self.server.model.stream_chat(
                        messages,
                        max_tokens=max_tokens,
                        sampling=sampling,
                        enable_thinking=think,
                        json_schema=json_schema,
                        json_mode=json_mode,
                    )
                    for out_piece in self._iter_filtered(gen, stop_filter):
                        chunks.append(out_piece)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stats = _extract_stats(self.server.model, elapsed_ms)
            except Exception as exc:
                self._send_error_json(500, f"Generation failed: {exc}", error_type="server_error")
                return

            reason = _finish_reason(
                stopped_by_seq=stop_filter.stopped,
                generated_tokens=stats["generated_tokens"],
                max_tokens=max_tokens,
            )
            payload: dict[str, Any] = {
                "model": resp_model,
                "created_at": _iso_utc(),
                "message": {
                    "role": "assistant",
                    "content": "".join(chunks),
                },
                "done": True,
                "done_reason": reason,
            }
            payload.update(_ollama_durations(stats, self.server.load_ms))
            self._send_json(200, payload)
            return

        # Streaming NDJSON mode
        try:
            with self.server.generation_lock:
                self._begin_chunked_stream("application/x-ndjson")
                t0 = time.perf_counter()
                gen = self.server.model.stream_chat(
                    messages,
                    max_tokens=max_tokens,
                    sampling=sampling,
                    enable_thinking=think,
                    json_schema=json_schema,
                    json_mode=json_mode,
                )
                for out_piece in self._iter_filtered(gen, stop_filter):
                    self._write_ndjson(
                        {
                            "model": resp_model,
                            "created_at": _iso_utc(),
                            "message": {
                                "role": "assistant",
                                "content": out_piece,
                            },
                            "done": False,
                        }
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stats = _extract_stats(self.server.model, elapsed_ms)

                reason = _finish_reason(
                    stopped_by_seq=stop_filter.stopped,
                    generated_tokens=stats["generated_tokens"],
                    max_tokens=max_tokens,
                )
                final_obj: dict[str, Any] = {
                    "model": resp_model,
                    "created_at": _iso_utc(),
                    "message": {
                        "role": "assistant",
                        "content": "",
                    },
                    "done": True,
                    "done_reason": reason,
                }
                final_obj.update(_ollama_durations(stats, self.server.load_ms))
                self._write_ndjson(final_obj)
                self._end_chunked_stream()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            self.log_message("Streaming /api/chat error: %s", exc)


# ---------------------------------------------------------------------------
# Public factory & convenience runner
# ---------------------------------------------------------------------------


def create_server(
    model: Any,
    host: str = "127.0.0.1",
    port: int = 11434,
    model_name: Optional[str] = None,
    file_size: int = 0,
    api_key: Optional[str] = None,
    max_body_bytes: int = 10 * 1024 * 1024,
    request_timeout: float = 120.0,
) -> Gemma4HTTPServer:
    """Create and bind a ``Gemma4HTTPServer`` ready to serve ``model``."""
    return Gemma4HTTPServer(
        (host, int(port)),
        model,
        model_name=model_name,
        file_size=file_size,
        api_key=api_key,
        max_body_bytes=max_body_bytes,
        request_timeout=request_timeout,
    )


def serve_model(
    model: Any,
    host: str = "127.0.0.1",
    port: int = 11434,
    model_name: Optional[str] = None,
    file_size: int = 0,
    api_key: Optional[str] = None,
    max_body_bytes: int = 10 * 1024 * 1024,
    request_timeout: float = 120.0,
) -> None:
    """Start the unified OpenAI / Ollama / llama.cpp HTTP server until Ctrl+C."""
    server = create_server(
        model,
        host=host,
        port=port,
        model_name=model_name,
        file_size=file_size,
        api_key=api_key,
        max_body_bytes=max_body_bytes,
        request_timeout=request_timeout,
    )
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in ("0.0.0.0", "") else str(bound_host)
    base_url = f"http://{display_host}:{bound_port}"

    banner = (
        f"\n"
        f"gemma4-py unified inference server (v{_SERVER_VERSION})\n"
        f"  Model        : {server.model_alias} ({server.details['parameter_size']} / {server.details['quantization_level']})\n"
        f"  Backend      : {server.backend_name} (n_ctx={server.max_ctx})\n"
        f"  OpenAI API   : {base_url}/v1  (chat/completions, completions, models)\n"
        f"  Ollama API   : {base_url}     (/api/chat, /api/generate, /api/tags, /api/ps, /api/show)\n"
        f"  llama-server : {base_url}/completion  (/health, /props, /tokenize, /detokenize)\n"
        f"Press Ctrl+C to stop.\n"
    )
    print(banner, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down gemma4-py server...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
