"""gemma4-py: Zero-dependency, air-gap-ready Gemma 4 CPU inference engine."""

from __future__ import annotations

from .backend_native import NativeBackend
from .backend_pure import PurePythonBackend
from .config import Gemma4Config
from .engine import Gemma4Model, GenerationStats
from .gguf import GGMLType, GGUFFile
from .sampler import Sampler, SamplingParams
from .server import Gemma4HTTPServer, create_server, serve_model
from .structured import (
    JsonSchemaConstraint,
    TokenConstraint,
    compile_json_schema,
    validate_json_against_schema,
)
from .tokenizer import Gemma4Tokenizer, StreamingDecoder

__version__ = "0.2.0"

# Convenience alias for loading a Gemma 4 GGUF model.
load = Gemma4Model

__all__ = [
    "__version__",
    "Gemma4Model",
    "GenerationStats",
    "Gemma4Config",
    "Gemma4Tokenizer",
    "StreamingDecoder",
    "GGUFFile",
    "GGMLType",
    "SamplingParams",
    "Sampler",
    "TokenConstraint",
    "JsonSchemaConstraint",
    "compile_json_schema",
    "validate_json_against_schema",
    "NativeBackend",
    "PurePythonBackend",
    "Gemma4HTTPServer",
    "create_server",
    "serve_model",
    "load",
]
