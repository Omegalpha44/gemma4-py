"""Zero-dependency JSON & JSON Schema constrained decoding engine for Gemma 4.

Pure Python 3.9+ standard library only (zero third-party imports).
Engineered for fast token-masking over Gemma 4's 262,144-token vocabulary,
with first-character + first-non-whitespace-character indexing, safe string
interior fast paths, NFA branching for ``anyOf``/``oneOf``, and ``$ref``
resolution.
"""

from __future__ import annotations

import json
import math
import weakref
from typing import Any, Mapping, Optional, Sequence, Union

from .tokenizer import Gemma4Tokenizer, TOKEN_TYPE_NORMAL

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_JSON_WS = frozenset((" ", "\t", "\r", "\n"))
_DIGITS = frozenset("0123456789")
_NONZERO_DIGITS = frozenset("123456789")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_ESCAPE_CHARS = frozenset(('"', "\\", "/", "b", "f", "n", "r", "t", "u"))
_MAX_NUMBER_LEN = 32
_MAX_CACHE_ENTRIES = 4096

# Parser state tags (small ints for fast hashing & comparison)
_ST_VALUE = 0
_ST_OBJ_OPEN = 1
_ST_OBJ_KEY = 2
_ST_OBJ_COLON = 3
_ST_OBJ_AFTER_VAL = 4
_ST_OBJ_AFTER_COMMA = 5
_ST_ARR_OPEN = 6
_ST_ARR_AFTER_VAL = 7
_ST_ARR_AFTER_COMMA = 8
_ST_STR = 9
_ST_NUM = 10
_ST_LIT = 11
_ST_DONE = 12

# Number DFA phases
_NUM_AFTER_MINUS = 1
_NUM_ZERO = 2
_NUM_INT = 3
_NUM_DOT = 4
_NUM_FRAC = 5
_NUM_EXP = 6
_NUM_EXP_SIGN = 7
_NUM_EXP_DIG = 8
_NUM_COMPLETE_PHASES = frozenset((_NUM_ZERO, _NUM_INT, _NUM_FRAC, _NUM_EXP_DIG))

# Schema kind tags
_K_ANY = "any"
_K_UNION = "union"
_K_OBJECT = "object"
_K_ARRAY = "array"
_K_STRING = "string"
_K_NUMBER = "number"
_K_INTEGER = "integer"
_K_BOOLEAN = "boolean"
_K_NULL = "null"


# ---------------------------------------------------------------------------
# Standalone JSON Schema validator (for verification & oneOf/post-checks)
# ---------------------------------------------------------------------------


def _json_equal(a: Any, b: Any) -> bool:
    """JSON-semantic equality that distinguishes bool from int/float."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not _json_equal(v, b[k]):
                return False
        return True
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_json_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _resolve_json_pointer(root: Mapping[str, Any], ref: str) -> Any:
    """Resolve a local JSON Pointer reference such as ``#/$defs/Address``."""
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise ValueError(f"Only local JSON pointer $ref is supported, got: {ref!r}")
    cur: Any = root
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)):
            cur = cur[int(part)]
        else:
            raise KeyError(f"Unresolvable $ref pointer {ref!r} at segment {part!r}")
    return cur


def _matches_json_type(value: Any, type_name: str) -> bool:
    if type_name == "null":
        return value is None
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "object":
        return isinstance(value, dict)
    return False


def _validate_node(value: Any, schema: Any, root: Mapping[str, Any]) -> bool:
    if schema is None or schema is True:
        return True
    if schema is False:
        return False
    if not isinstance(schema, Mapping):
        return True

    if "$ref" in schema:
        target = _resolve_json_pointer(root, str(schema["$ref"]))
        if not _validate_node(value, target, root):
            return False
        # Validate any sibling keywords (JSON Schema 2020-12)
        if len(schema) > 1:
            siblings = {k: v for k, v in schema.items() if k != "$ref"}
            if not _validate_node(value, siblings, root):
                return False
        return True

    if "const" in schema:
        if not _json_equal(value, schema["const"]):
            return False

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not any(_json_equal(value, ev) for ev in enum_vals):
            return False

    if "anyOf" in schema:
        if not any(_validate_node(value, sub, root) for sub in schema["anyOf"]):
            return False

    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if _validate_node(value, sub, root))
        if matches != 1:
            return False

    if "allOf" in schema:
        if not all(_validate_node(value, sub, root) for sub in schema["allOf"]):
            return False

    if "type" in schema:
        t = schema["type"]
        if isinstance(t, str):
            if not _matches_json_type(value, t):
                return False
        elif isinstance(t, (list, tuple)):
            if not any(_matches_json_type(value, item) for item in t):
                return False

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            return False
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            return False

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            return False

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            return False
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return False
        if "items" in schema:
            item_schema = schema["items"]
            if item_schema is False and len(value) > 0:
                return False
            if isinstance(item_schema, Mapping):
                for elem in value:
                    if not _validate_node(elem, item_schema, root):
                        return False

    if isinstance(value, dict):
        req = schema.get("required")
        if req:
            for req_key in req:
                if req_key not in value:
                    return False
        props = schema.get("properties") or {}
        add_props = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not _validate_node(v, props[k], root):
                    return False
            else:
                if add_props is False:
                    return False
                if isinstance(add_props, Mapping):
                    if not _validate_node(v, add_props, root):
                        return False

    return True


def validate_json_against_schema(
    value: Any, schema: Optional[dict[str, Any]]
) -> bool:
    """Validate a decoded Python JSON value against a JSON Schema dict.

    Supports ``type``, ``properties``, ``required``, ``additionalProperties``,
    ``items``, ``minItems``, ``maxItems``, ``enum``, ``const``, ``minLength``,
    ``maxLength``, ``minimum``, ``maximum``, ``exclusiveMinimum``,
    ``exclusiveMaximum``, ``anyOf``, ``oneOf``, ``allOf``, and local ``$ref``.
    """
    if schema is None:
        return True
    return _validate_node(value, schema, schema)


# ---------------------------------------------------------------------------
# Compiled Schema IR
# ---------------------------------------------------------------------------


class _CompiledSchema:
    """Immutable-after-compile schema node with identity hashing (supports cycles)."""

    __slots__ = (
        "kind",
        "branches",
        "is_one_of",
        # object
        "properties",
        "encoded_properties",
        "required",
        "additional_properties",  # True, False, or _CompiledSchema
        # array
        "items",  # None (any), False (none), or _CompiledSchema
        "min_items",
        "max_items",
        # string
        "enum_strings",
        "encoded_enum_strings",
        "min_length",
        "max_length",
        # number / integer
        "is_integer",
        "enum_numbers",
        "enum_num_strs",
        "minimum",
        "maximum",
        "exclusive_minimum",
        "exclusive_maximum",
        # boolean
        "allowed_bools",
        # helper flag
        "has_one_of",
    )

    def __init__(self, kind: str = _K_ANY) -> None:
        self.kind: str = kind
        self.branches: tuple[_CompiledSchema, ...] = ()
        self.is_one_of: bool = False
        self.properties: dict[str, _CompiledSchema] = {}
        self.encoded_properties: dict[str, str] = {}
        self.required: frozenset[str] = frozenset()
        self.additional_properties: Union[bool, _CompiledSchema] = True
        self.items: Union[None, bool, _CompiledSchema] = None
        self.min_items: int = 0
        self.max_items: Optional[int] = None
        self.enum_strings: Optional[tuple[str, ...]] = None
        self.encoded_enum_strings: Optional[tuple[str, ...]] = None
        self.min_length: int = 0
        self.max_length: Optional[int] = None
        self.is_integer: bool = False
        self.enum_numbers: Optional[tuple[Union[int, float], ...]] = None
        self.enum_num_strs: Optional[tuple[str, ...]] = None
        self.minimum: Optional[float] = None
        self.maximum: Optional[float] = None
        self.exclusive_minimum: Optional[float] = None
        self.exclusive_maximum: Optional[float] = None
        self.allowed_bools: frozenset[bool] = frozenset((True, False))
        self.has_one_of: bool = False


def _make_any_schema() -> _CompiledSchema:
    """Build the recursive generic JSON value schema (any valid JSON value)."""
    any_node = _CompiledSchema(_K_UNION)

    obj_node = _CompiledSchema(_K_OBJECT)
    obj_node.additional_properties = any_node

    arr_node = _CompiledSchema(_K_ARRAY)
    arr_node.items = any_node

    str_node = _CompiledSchema(_K_STRING)
    num_node = _CompiledSchema(_K_NUMBER)
    bool_node = _CompiledSchema(_K_BOOLEAN)
    null_node = _CompiledSchema(_K_NULL)

    any_node.branches = (obj_node, arr_node, str_node, num_node, bool_node, null_node)
    return any_node


_GENERIC_ANY_SCHEMA = _make_any_schema()


def _compile_const_value(val: Any) -> _CompiledSchema:
    """Compile an exact JSON constant value into a ``_CompiledSchema``."""
    if val is None:
        return _CompiledSchema(_K_NULL)
    if isinstance(val, bool):
        node = _CompiledSchema(_K_BOOLEAN)
        node.allowed_bools = frozenset((val,))
        return node
    if isinstance(val, (int, float)):
        is_int = isinstance(val, int)
        node = _CompiledSchema(_K_INTEGER if is_int else _K_NUMBER)
        node.is_integer = is_int
        node.enum_numbers = (val,)
        node.enum_num_strs = (str(val),) if is_int else None
        return node
    if isinstance(val, str):
        node = _CompiledSchema(_K_STRING)
        node.enum_strings = (val,)
        node.encoded_enum_strings = (json.dumps(val, ensure_ascii=False)[1:-1],)
        return node
    if isinstance(val, dict):
        node = _CompiledSchema(_K_OBJECT)
        node.properties = {str(k): _compile_const_value(v) for k, v in val.items()}
        node.encoded_properties = {
            json.dumps(k, ensure_ascii=False)[1:-1]: k for k in node.properties
        }
        node.required = frozenset(node.properties.keys())
        node.additional_properties = False
        return node
    if isinstance(val, list):
        node = _CompiledSchema(_K_ARRAY)
        node.min_items = len(val)
        node.max_items = len(val)
        if not val:
            node.items = False
        else:
            # Union of element consts (exact order checked at completion if needed)
            elems = tuple(_compile_const_value(x) for x in val)
            if len(elems) == 1:
                node.items = elems[0]
            else:
                u = _CompiledSchema(_K_UNION)
                u.branches = elems
                node.items = u
        return node
    return _GENERIC_ANY_SCHEMA


def _compile_enum_values(values: Sequence[Any]) -> _CompiledSchema:
    """Compile a JSON Schema ``enum`` list into a ``_CompiledSchema``."""
    strs: list[str] = []
    ints: list[int] = []
    floats: list[Union[int, float]] = []
    bools: set[bool] = set()
    has_null = False
    complex_nodes: list[_CompiledSchema] = []

    for v in values:
        if v is None:
            has_null = True
        elif isinstance(v, bool):
            bools.add(v)
        elif isinstance(v, int):
            ints.append(v)
        elif isinstance(v, float):
            floats.append(v)
        elif isinstance(v, str):
            strs.append(v)
        else:
            complex_nodes.append(_compile_const_value(v))

    branches: list[_CompiledSchema] = []
    if strs:
        n = _CompiledSchema(_K_STRING)
        uniq_strs = tuple(dict.fromkeys(strs))
        n.enum_strings = uniq_strs
        n.encoded_enum_strings = tuple(
            json.dumps(s, ensure_ascii=False)[1:-1] for s in uniq_strs
        )
        branches.append(n)
    if ints and not floats:
        n = _CompiledSchema(_K_INTEGER)
        n.is_integer = True
        uniq_ints = tuple(dict.fromkeys(ints))
        n.enum_numbers = uniq_ints
        n.enum_num_strs = tuple(str(x) for x in uniq_ints)
        branches.append(n)
    elif ints or floats:
        n = _CompiledSchema(_K_NUMBER)
        n.is_integer = False
        n.enum_numbers = tuple(ints) + tuple(floats)
        branches.append(n)
    if bools:
        n = _CompiledSchema(_K_BOOLEAN)
        n.allowed_bools = frozenset(bools)
        branches.append(n)
    if has_null:
        branches.append(_CompiledSchema(_K_NULL))
    branches.extend(complex_nodes)

    if not branches:
        return _GENERIC_ANY_SCHEMA
    if len(branches) == 1:
        return branches[0]
    u = _CompiledSchema(_K_UNION)
    u.branches = tuple(branches)
    return u


class _SchemaCompiler:
    """Compiles a raw JSON Schema dict into a ``_CompiledSchema`` graph."""

    def __init__(self, root: Mapping[str, Any]) -> None:
        self._root = root
        self._ref_memo: dict[str, _CompiledSchema] = {}
        self.has_one_of: bool = False

    def compile(self, raw: Any) -> _CompiledSchema:
        if raw is None or raw is True:
            return _GENERIC_ANY_SCHEMA
        if raw is False:
            # Unsatisfiable schema
            node = _CompiledSchema(_K_UNION)
            node.branches = ()
            return node
        if not isinstance(raw, Mapping) or len(raw) == 0:
            return _GENERIC_ANY_SCHEMA

        if "$ref" in raw:
            ref = str(raw["$ref"])
            if len(raw) == 1 and ref in self._ref_memo:
                return self._ref_memo[ref]
            target = _resolve_json_pointer(self._root, ref)
            if len(raw) == 1:
                placeholder = _CompiledSchema(_K_ANY)
                self._ref_memo[ref] = placeholder
                self._populate(placeholder, target)
                return placeholder
            # Merge sibling keywords over target (Draft 2020-12)
            merged = dict(target) if isinstance(target, Mapping) else {}
            for k, v in raw.items():
                if k != "$ref":
                    merged[k] = v
            node = _CompiledSchema(_K_ANY)
            self._populate(node, merged)
            return node

        node = _CompiledSchema(_K_ANY)
        self._populate(node, raw)
        return node

    def _populate(self, node: _CompiledSchema, raw: Mapping[str, Any]) -> None:
        # Handle $ref inside target
        if "$ref" in raw:
            resolved = self.compile(raw)
            self._copy_into(node, resolved)
            return

        if "const" in raw:
            c = _compile_const_value(raw["const"])
            self._copy_into(node, c)
            return

        if "enum" in raw:
            e = _compile_enum_values(raw["enum"])
            self._copy_into(node, e)
            return

        if "anyOf" in raw:
            node.kind = _K_UNION
            node.branches = tuple(self.compile(sub) for sub in raw["anyOf"])
            return

        if "oneOf" in raw:
            self.has_one_of = True
            node.kind = _K_UNION
            node.is_one_of = True
            node.has_one_of = True
            node.branches = tuple(self.compile(sub) for sub in raw["oneOf"])
            return

        raw_type = raw.get("type")
        if isinstance(raw_type, (list, tuple)):
            node.kind = _K_UNION
            branches: list[_CompiledSchema] = []
            for tname in raw_type:
                sub = dict(raw)
                sub["type"] = tname
                branches.append(self.compile(sub))
            node.branches = tuple(branches)
            return

        if raw_type is None:
            # Infer type from keywords if present
            if "properties" in raw or "required" in raw or "additionalProperties" in raw:
                raw_type = "object"
            elif "items" in raw or "minItems" in raw or "maxItems" in raw:
                raw_type = "array"
            elif "minLength" in raw or "maxLength" in raw:
                raw_type = "string"
            elif any(
                k in raw
                for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
            ):
                raw_type = "number"
            else:
                self._copy_into(node, _GENERIC_ANY_SCHEMA)
                return

        if raw_type == "object":
            node.kind = _K_OBJECT
            props = raw.get("properties")
            if isinstance(props, Mapping):
                node.properties = {str(k): self.compile(v) for k, v in props.items()}
                node.encoded_properties = {
                    json.dumps(k, ensure_ascii=False)[1:-1]: k for k in node.properties
                }
            req = raw.get("required")
            if isinstance(req, (list, tuple, set, frozenset)):
                node.required = frozenset(str(k) for k in req)
            add_props = raw.get("additionalProperties", True)
            if isinstance(add_props, bool):
                node.additional_properties = add_props
            elif isinstance(add_props, Mapping):
                node.additional_properties = self.compile(add_props)
            else:
                node.additional_properties = True
            return

        if raw_type == "array":
            node.kind = _K_ARRAY
            node.min_items = max(0, int(raw.get("minItems", 0)))
            if "maxItems" in raw and raw["maxItems"] is not None:
                node.max_items = max(0, int(raw["maxItems"]))
            items = raw.get("items", True)
            if items is False:
                node.items = False
            elif items is True or items is None:
                node.items = _GENERIC_ANY_SCHEMA
            else:
                node.items = self.compile(items)
            return

        if raw_type == "string":
            node.kind = _K_STRING
            node.min_length = max(0, int(raw.get("minLength", 0)))
            if "maxLength" in raw and raw["maxLength"] is not None:
                node.max_length = max(0, int(raw["maxLength"]))
            return

        if raw_type in ("integer", "number"):
            node.kind = _K_INTEGER if raw_type == "integer" else _K_NUMBER
            node.is_integer = raw_type == "integer"
            if "minimum" in raw and raw["minimum"] is not None:
                node.minimum = float(raw["minimum"])
            if "maximum" in raw and raw["maximum"] is not None:
                node.maximum = float(raw["maximum"])
            if "exclusiveMinimum" in raw and raw["exclusiveMinimum"] is not None:
                node.exclusive_minimum = float(raw["exclusiveMinimum"])
            if "exclusiveMaximum" in raw and raw["exclusiveMaximum"] is not None:
                node.exclusive_maximum = float(raw["exclusiveMaximum"])
            return

        if raw_type == "boolean":
            node.kind = _K_BOOLEAN
            node.allowed_bools = frozenset((True, False))
            return

        if raw_type == "null":
            node.kind = _K_NULL
            return

        self._copy_into(node, _GENERIC_ANY_SCHEMA)

    @staticmethod
    def _copy_into(dst: _CompiledSchema, src: _CompiledSchema) -> None:
        for slot in _CompiledSchema.__slots__:
            setattr(dst, slot, getattr(src, slot))


# ---------------------------------------------------------------------------
# VocabIndex (lazily cached per Gemma4Tokenizer)
# ---------------------------------------------------------------------------


class VocabIndex:
    """Pre-indexed vocabulary tables for sub-millisecond token masking.

    Built once per ``Gemma4Tokenizer`` (~0.2s for 262k tokens) and cached via
    ``WeakKeyDictionary``.
    """

    def __init__(self, tokenizer: Gemma4Tokenizer) -> None:
        vocab_size = tokenizer.vocab_size
        tokens = tokenizer.tokens
        token_types = tokenizer.token_types
        control_ids = tokenizer._control_ids

        token_texts: list[str] = [""] * vocab_size
        by_first_char: dict[str, list[int]] = {}
        by_first_non_ws: dict[str, list[int]] = {}
        pure_ws: list[int] = []
        safe_str: list[int] = []
        str_special: list[int] = []

        for tid in range(vocab_size):
            if token_types[tid] != TOKEN_TYPE_NORMAL or tid in control_ids:
                continue
            raw_tok = tokens[tid]
            if not raw_tok:
                continue
            text = raw_tok.replace("\u2581", " ")
            if not text:
                continue
            token_texts[tid] = text

            ch0 = text[0]
            bucket = by_first_char.get(ch0)
            if bucket is None:
                by_first_char[ch0] = [tid]
            else:
                bucket.append(tid)

            if ch0 in _JSON_WS:
                stripped = text.lstrip(" \t\r\n")
                if not stripped:
                    pure_ws.append(tid)
                else:
                    s0 = stripped[0]
                    nb = by_first_non_ws.get(s0)
                    if nb is None:
                        by_first_non_ws[s0] = [tid]
                    else:
                        nb.append(tid)

            # Classify for JSON string interior fast path:
            # - safe_str: no '"', no '\\', no raw control char < 0x20
            # - str_special: contains '"' or '\\', and has no raw control char
            #   before the first '"' (so it could legally appear inside a string)
            has_q = '"' in text
            has_bs = "\\" in text
            if not has_q and not has_bs:
                if all(ord(c) >= 0x20 for c in text):
                    safe_str.append(tid)
            else:
                # Check if any control char occurs before the first '"'
                if has_q:
                    q_pos = text.index('"')
                    prefix = text[:q_pos]
                    if all(ord(c) >= 0x20 for c in prefix):
                        str_special.append(tid)
                else:
                    if all(ord(c) >= 0x20 for c in text):
                        str_special.append(tid)

        self.vocab_size: int = vocab_size
        self.token_texts: list[str] = token_texts
        self.by_first_char: dict[str, list[int]] = by_first_char
        self.by_first_non_ws: dict[str, list[int]] = by_first_non_ws
        self.pure_ws_ids: tuple[int, ...] = tuple(pure_ws)
        self.safe_string_interior_ids: frozenset[int] = frozenset(safe_str)
        self.string_special_ids: tuple[int, ...] = tuple(str_special)
        self.eog_ids: frozenset[int] = frozenset(tokenizer.eog_token_ids)


_VOCAB_INDEX_CACHE: weakref.WeakKeyDictionary[Gemma4Tokenizer, VocabIndex] = (
    weakref.WeakKeyDictionary()
)


def get_vocab_index(tokenizer: Gemma4Tokenizer) -> VocabIndex:
    """Return (or lazily build and cache) the ``VocabIndex`` for ``tokenizer``."""
    idx = _VOCAB_INDEX_CACHE.get(tokenizer)
    if idx is None:
        idx = VocabIndex(tokenizer)
        _VOCAB_INDEX_CACHE[tokenizer] = idx
    return idx


# ---------------------------------------------------------------------------
# Incremental JSON Schema NFA Engine
# ---------------------------------------------------------------------------

# State representation:
#   state = (stack, active)
#   stack = tuple of parent frames:
#       ("obj", obj_schema, seen_keys_frozenset)
#       ("arr", arr_schema, count_int)
#   active = tuple starting with _ST_* tag

_State = tuple[tuple[Any, ...], tuple[Any, ...]]


def _expand_value_states(
    stack: tuple[Any, ...], schema: _CompiledSchema, out: list[_State]
) -> None:
    """Expand a schema into concrete leaf ``(_ST_VALUE, leaf_schema)`` states."""
    if schema.kind == _K_UNION:
        for branch in schema.branches:
            _expand_value_states(stack, branch, out)
    else:
        out.append((stack, (_ST_VALUE, schema)))


def _pop_value_complete(stack: tuple[Any, ...]) -> _State:
    """Transition after completing a JSON value by popping its parent frame."""
    if not stack:
        return ((), (_ST_DONE,))
    parent = stack[-1]
    rest = stack[:-1]
    if parent[0] == "obj":
        # parent = ("obj", obj_schema, seen_keys)
        return (rest, (_ST_OBJ_AFTER_VAL, parent[1], parent[2]))
    # parent = ("arr", arr_schema, count)
    return (rest, (_ST_ARR_AFTER_VAL, parent[1], parent[2]))


def _check_number_value(schema: _CompiledSchema, buf: str) -> bool:
    """Verify a completed JSON number literal against schema bounds & enums."""
    try:
        val: Union[int, float] = int(buf) if schema.is_integer else float(buf)
    except ValueError:
        return False
    if not math.isfinite(val):
        return False
    if schema.enum_numbers is not None:
        if not any(val == ev for ev in schema.enum_numbers):
            return False
    if schema.minimum is not None and val < schema.minimum:
        return False
    if schema.maximum is not None and val > schema.maximum:
        return False
    if schema.exclusive_minimum is not None and val <= schema.exclusive_minimum:
        return False
    if schema.exclusive_maximum is not None and val >= schema.exclusive_maximum:
        return False
    return True


def _check_number_prefix(schema: _CompiledSchema, buf: str, phase: int) -> bool:
    """Prune obviously out-of-bounds number prefixes early."""
    if len(buf) > _MAX_NUMBER_LEN:
        return False
    if schema.enum_num_strs is not None:
        if not any(s.startswith(buf) for s in schema.enum_num_strs):
            return False
    if schema.is_integer and phase in (_NUM_ZERO, _NUM_INT):
        try:
            iv = int(buf)
        except ValueError:
            return False
        if iv >= 0:
            if schema.maximum is not None and schema.maximum >= 0 and iv > schema.maximum:
                return False
            if (
                schema.exclusive_maximum is not None
                and schema.exclusive_maximum >= 0
                and iv >= schema.exclusive_maximum
            ):
                return False
        else:
            if schema.minimum is not None and schema.minimum <= 0 and iv < schema.minimum:
                return False
            if (
                schema.exclusive_minimum is not None
                and schema.exclusive_minimum <= 0
                and iv <= schema.exclusive_minimum
            ):
                return False
    return True


def _step_char(state: _State, ch: str, out: list[_State]) -> None:
    """Advance a single parser ``state`` by one character ``ch``, appending next states to ``out``."""
    stack, active = state
    tag = active[0]

    # --- 0. Expecting a value (with optional leading whitespace) ---
    if tag == _ST_VALUE:
        if ch in _JSON_WS:
            out.append(state)
            return
        schema: _CompiledSchema = active[1]
        kind = schema.kind
        if kind == _K_OBJECT:
            if ch == "{":
                out.append((stack, (_ST_OBJ_OPEN, schema)))
            return
        if kind == _K_ARRAY:
            if ch == "[":
                out.append((stack, (_ST_ARR_OPEN, schema)))
            return
        if kind == _K_STRING:
            if ch == '"':
                buf_init: Optional[str] = "" if schema.enum_strings is not None else None
                out.append((stack, (_ST_STR, schema, 0, buf_init, 0, "")))
            return
        if kind in (_K_INTEGER, _K_NUMBER):
            if ch == "-":
                if (
                    (schema.minimum is not None and schema.minimum >= 0)
                    or (schema.exclusive_minimum is not None and schema.exclusive_minimum >= 0)
                ):
                    return
                if schema.enum_num_strs is not None and not any(
                    s.startswith("-") for s in schema.enum_num_strs
                ):
                    return
                out.append((stack, (_ST_NUM, schema, _NUM_AFTER_MINUS, "-")))
            elif ch == "0":
                if _check_number_prefix(schema, "0", _NUM_ZERO):
                    out.append((stack, (_ST_NUM, schema, _NUM_ZERO, "0")))
            elif ch in _NONZERO_DIGITS:
                if _check_number_prefix(schema, ch, _NUM_INT):
                    out.append((stack, (_ST_NUM, schema, _NUM_INT, ch)))
            return
        if kind == _K_BOOLEAN:
            if ch == "t" and True in schema.allowed_bools:
                out.append((stack, (_ST_LIT, "true", 1)))
            elif ch == "f" and False in schema.allowed_bools:
                out.append((stack, (_ST_LIT, "false", 1)))
            return
        if kind == _K_NULL:
            if ch == "n":
                out.append((stack, (_ST_LIT, "null", 1)))
            return
        return

    # --- 1. Inside a string value ---
    if tag == _ST_STR:
        # active = (_ST_STR, schema, length, buf_or_none, esc_mode, u_buf)
        schema = active[1]
        length: int = active[2]
        buf: Optional[str] = active[3]
        esc_mode: int = active[4]
        u_buf: str = active[5]

        # Exact prefix matching for enum/const strings (dead-end-free!)
        if buf is not None:
            enc_enums = schema.encoded_enum_strings
            if ch == '"':
                if enc_enums is not None and buf in enc_enums:
                    out.append(_pop_value_complete(stack))
                return
            new_buf = buf + ch
            if enc_enums is not None and any(s.startswith(new_buf) for s in enc_enums):
                out.append((stack, (_ST_STR, schema, length + 1, new_buf, 0, "")))
            return

        if esc_mode == 0:
            if ch == '"':
                if length < schema.min_length:
                    return
                out.append(_pop_value_complete(stack))
                return
            if ch == "\\":
                if schema.max_length is not None and length >= schema.max_length:
                    return
                out.append((stack, (_ST_STR, schema, length, None, 1, "")))
                return
            if ord(ch) < 0x20:
                return
            if schema.max_length is not None and length >= schema.max_length:
                return
            # Unconstrained or length-only string:
            # Cap length at min_length when max_length is None so state stays invariant!
            if schema.max_length is None:
                new_len = length + 1 if length < schema.min_length else length
            else:
                new_len = length + 1
            out.append((stack, (_ST_STR, schema, new_len, None, 0, "")))
            return

        if esc_mode == 1:
            if ch == "u":
                out.append((stack, (_ST_STR, schema, length, None, 2, "")))
                return
            if ch not in _SIMPLE_ESCAPES:
                return
            if schema.max_length is None:
                new_len = length + 1 if length < schema.min_length else length
            else:
                new_len = length + 1
            out.append((stack, (_ST_STR, schema, new_len, None, 0, "")))
            return

        # esc_mode == 2: reading 4 hex digits for \uXXXX
        if ch not in _HEX_DIGITS:
            return
        new_u = u_buf + ch
        if len(new_u) < 4:
            out.append((stack, (_ST_STR, schema, length, None, 2, new_u)))
            return
        if schema.max_length is None:
            new_len = length + 1 if length < schema.min_length else length
        else:
            new_len = length + 1
        out.append((stack, (_ST_STR, schema, new_len, None, 0, "")))
        return

    # --- 2. Inside a number literal ---
    if tag == _ST_NUM:
        # active = (_ST_NUM, schema, phase, buf)
        schema = active[1]
        phase: int = active[2]
        buf_num: str = active[3]

        if phase == _NUM_AFTER_MINUS:
            if ch == "0":
                nb = buf_num + "0"
                if _check_number_prefix(schema, nb, _NUM_ZERO):
                    out.append((stack, (_ST_NUM, schema, _NUM_ZERO, nb)))
            elif ch in _NONZERO_DIGITS:
                nb = buf_num + ch
                if _check_number_prefix(schema, nb, _NUM_INT):
                    out.append((stack, (_ST_NUM, schema, _NUM_INT, nb)))
            return

        if phase == _NUM_ZERO:
            if not schema.is_integer:
                if ch == ".":
                    nb = buf_num + "."
                    if len(nb) <= _MAX_NUMBER_LEN:
                        out.append((stack, (_ST_NUM, schema, _NUM_DOT, nb)))
                    return
                if ch in ("e", "E"):
                    nb = buf_num + ch
                    if len(nb) <= _MAX_NUMBER_LEN:
                        out.append((stack, (_ST_NUM, schema, _NUM_EXP, nb)))
                    return
            # Otherwise number ends here -> validate and re-process `ch` in parent
            if _check_number_value(schema, buf_num):
                _step_char(_pop_value_complete(stack), ch, out)
            return

        if phase == _NUM_INT:
            if ch in _DIGITS:
                nb = buf_num + ch
                if _check_number_prefix(schema, nb, _NUM_INT):
                    out.append((stack, (_ST_NUM, schema, _NUM_INT, nb)))
                return
            if not schema.is_integer:
                if ch == ".":
                    nb = buf_num + "."
                    if len(nb) <= _MAX_NUMBER_LEN:
                        out.append((stack, (_ST_NUM, schema, _NUM_DOT, nb)))
                    return
                if ch in ("e", "E"):
                    nb = buf_num + ch
                    if len(nb) <= _MAX_NUMBER_LEN:
                        out.append((stack, (_ST_NUM, schema, _NUM_EXP, nb)))
                    return
            if _check_number_value(schema, buf_num):
                _step_char(_pop_value_complete(stack), ch, out)
            return

        if phase == _NUM_DOT:
            if ch in _DIGITS:
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_FRAC, nb)))
            return

        if phase == _NUM_FRAC:
            if ch in _DIGITS:
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_FRAC, nb)))
                return
            if ch in ("e", "E"):
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_EXP, nb)))
                return
            if _check_number_value(schema, buf_num):
                _step_char(_pop_value_complete(stack), ch, out)
            return

        if phase == _NUM_EXP:
            if ch in ("+", "-"):
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_EXP_SIGN, nb)))
            elif ch in _DIGITS:
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_EXP_DIG, nb)))
            return

        if phase == _NUM_EXP_SIGN:
            if ch in _DIGITS:
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_EXP_DIG, nb)))
            return

        if phase == _NUM_EXP_DIG:
            if ch in _DIGITS:
                nb = buf_num + ch
                if len(nb) <= _MAX_NUMBER_LEN:
                    out.append((stack, (_ST_NUM, schema, _NUM_EXP_DIG, nb)))
                return
            if _check_number_value(schema, buf_num):
                _step_char(_pop_value_complete(stack), ch, out)
            return
        return

    # --- 3. Inside true / false / null literal ---
    if tag == _ST_LIT:
        target: str = active[1]
        pos: int = active[2]
        if ch == target[pos]:
            nxt_pos = pos + 1
            if nxt_pos == len(target):
                out.append(_pop_value_complete(stack))
            else:
                out.append((stack, (_ST_LIT, target, nxt_pos)))
        return

    # --- 4. Object states ---
    if tag == _ST_OBJ_OPEN:
        if ch in _JSON_WS:
            out.append(state)
            return
        obj_schema: _CompiledSchema = active[1]
        if ch == "}":
            if not obj_schema.required:
                out.append(_pop_value_complete(stack))
            return
        if ch == '"':
            if obj_schema.additional_properties is not False or len(obj_schema.properties) > 0:
                out.append((stack, (_ST_OBJ_KEY, obj_schema, frozenset(), "", 0, "")))
            return
        return

    if tag == _ST_OBJ_KEY:
        # active = (_ST_OBJ_KEY, obj_schema, seen_keys, buf, esc_mode, u_buf)
        obj_schema = active[1]
        seen: frozenset[str] = active[2]
        kbuf: str = active[3]
        esc_mode = active[4]
        u_buf = active[5]

        # Closed property set: dead-end-free exact prefix match on JSON-encoded keys!
        if obj_schema.additional_properties is False:
            enc_props = obj_schema.encoded_properties
            if ch == '"':
                raw_key = enc_props.get(kbuf)
                if raw_key is not None and raw_key not in seen:
                    out.append((stack, (_ST_OBJ_COLON, obj_schema, seen, raw_key)))
                return
            new_kbuf = kbuf + ch
            if any(
                ek.startswith(new_kbuf)
                for ek, rk in enc_props.items()
                if rk not in seen
            ):
                out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, new_kbuf, 0, "")))
            return

        if esc_mode == 0:
            if ch == '"':
                if kbuf in seen:
                    return
                out.append((stack, (_ST_OBJ_COLON, obj_schema, seen, kbuf)))
                return
            if ch == "\\":
                out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf, 1, "")))
                return
            if ord(ch) < 0x20:
                return
            out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf + ch, 0, "")))
            return

        if esc_mode == 1:
            if ch == "u":
                out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf, 2, "")))
                return
            decoded = _SIMPLE_ESCAPES.get(ch)
            if decoded is None:
                return
            out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf + decoded, 0, "")))
            return

        # esc_mode == 2
        if ch not in _HEX_DIGITS:
            return
        new_u = u_buf + ch
        if len(new_u) < 4:
            out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf, 2, new_u)))
            return
        out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, kbuf + chr(int(new_u, 16)), 0, "")))
        return

    if tag == _ST_OBJ_COLON:
        if ch in _JSON_WS:
            out.append(state)
            return
        if ch == ":":
            obj_schema = active[1]
            seen = active[2]
            key_str: str = active[3]
            val_schema = obj_schema.properties.get(key_str)
            if val_schema is None:
                add_p = obj_schema.additional_properties
                val_schema = add_p if isinstance(add_p, _CompiledSchema) else _GENERIC_ANY_SCHEMA
            new_stack = stack + (("obj", obj_schema, seen | {key_str}),)
            _expand_value_states(new_stack, val_schema, out)
        return

    if tag == _ST_OBJ_AFTER_VAL:
        if ch in _JSON_WS:
            out.append(state)
            return
        obj_schema = active[1]
        seen = active[2]
        if ch == "}":
            if obj_schema.required.issubset(seen):
                out.append(_pop_value_complete(stack))
            return
        if ch == ",":
            if obj_schema.additional_properties is not False or any(
                k not in seen for k in obj_schema.properties
            ):
                out.append((stack, (_ST_OBJ_AFTER_COMMA, obj_schema, seen)))
            return
        return

    if tag == _ST_OBJ_AFTER_COMMA:
        if ch in _JSON_WS:
            out.append(state)
            return
        if ch == '"':
            obj_schema = active[1]
            seen = active[2]
            out.append((stack, (_ST_OBJ_KEY, obj_schema, seen, "", 0, "")))
        return

    # --- 5. Array states ---
    if tag == _ST_ARR_OPEN:
        if ch in _JSON_WS:
            out.append(state)
            return
        arr_schema: _CompiledSchema = active[1]
        if ch == "]":
            if arr_schema.min_items == 0:
                out.append(_pop_value_complete(stack))
            return
        if arr_schema.items is not False and (
            arr_schema.max_items is None or arr_schema.max_items > 0
        ):
            item_schema = (
                arr_schema.items
                if isinstance(arr_schema.items, _CompiledSchema)
                else _GENERIC_ANY_SCHEMA
            )
            new_stack = stack + (("arr", arr_schema, 1),)
            expanded: list[_State] = []
            _expand_value_states(new_stack, item_schema, expanded)
            for st in expanded:
                _step_char(st, ch, out)
        return

    if tag == _ST_ARR_AFTER_VAL:
        if ch in _JSON_WS:
            out.append(state)
            return
        arr_schema = active[1]
        count: int = active[2]
        if ch == "]":
            if count >= arr_schema.min_items:
                out.append(_pop_value_complete(stack))
            return
        if ch == ",":
            if arr_schema.max_items is None or count < arr_schema.max_items:
                out.append((stack, (_ST_ARR_AFTER_COMMA, arr_schema, count)))
            return
        return

    if tag == _ST_ARR_AFTER_COMMA:
        if ch in _JSON_WS:
            out.append(state)
            return
        arr_schema = active[1]
        count = active[2]
        item_schema = (
            arr_schema.items
            if isinstance(arr_schema.items, _CompiledSchema)
            else _GENERIC_ANY_SCHEMA
        )
        new_stack = stack + (("arr", arr_schema, count + 1),)
        expanded = []
        _expand_value_states(new_stack, item_schema, expanded)
        for st in expanded:
            _step_char(st, ch, out)
        return

    # --- 6. Done (root complete; only trailing whitespace allowed) ---
    if tag == _ST_DONE:
        if ch in _JSON_WS:
            out.append(state)
        return


def _step_text(states: frozenset[_State], text: str) -> frozenset[_State]:
    """Advance an NFA state set through every character of ``text``."""
    cur: Union[frozenset[_State], set[_State]] = states
    for ch in text:
        nxt: list[_State] = []
        for st in cur:
            _step_char(st, ch, nxt)
        if not nxt:
            return frozenset()
        cur = set(nxt)
    return frozenset(cur)


def _state_can_advance_text(states: frozenset[_State], text: str) -> bool:
    """Fast boolean check: is ``text`` accepted by at least one state in ``states``?"""
    cur: Any = states
    for ch in text:
        nxt: list[_State] = []
        for st in cur:
            _step_char(st, ch, nxt)
        if not nxt:
            return False
        cur = nxt if len(nxt) <= 2 else set(nxt)
    return True


def _is_state_complete(state: _State) -> bool:
    """Return True if a single parser branch represents a complete JSON value."""
    stack, active = state
    if stack:
        return False
    tag = active[0]
    if tag == _ST_DONE:
        return True
    if tag == _ST_NUM:
        # Root-level number complete if in a complete phase & passes bounds/enum
        if active[2] in _NUM_COMPLETE_PHASES:
            return _check_number_value(active[1], active[3])
    return False


def _expected_next_chars_for_value(schema: _CompiledSchema, chars: set[str]) -> None:
    """Add all valid starting non-whitespace characters for ``schema`` into ``chars``."""
    kind = schema.kind
    if kind == _K_UNION:
        for b in schema.branches:
            _expected_next_chars_for_value(b, chars)
    elif kind == _K_OBJECT:
        chars.add("{")
    elif kind == _K_ARRAY:
        chars.add("[")
    elif kind == _K_STRING:
        chars.add('"')
    elif kind in (_K_INTEGER, _K_NUMBER):
        chars.update(_DIGITS)
        if not (
            (schema.minimum is not None and schema.minimum >= 0)
            or (schema.exclusive_minimum is not None and schema.exclusive_minimum >= 0)
        ):
            chars.add("-")
    elif kind == _K_BOOLEAN:
        if True in schema.allowed_bools:
            chars.add("t")
        if False in schema.allowed_bools:
            chars.add("f")
    elif kind == _K_NULL:
        chars.add("n")


def _collect_state_expectations(
    state: _State,
    expected_chars: set[str],
) -> tuple[bool, bool, bool]:
    """Inspect a single state and update ``expected_chars``.

    Returns:
        ``(allow_ws, needs_free_string, needs_all_normal_scan)``
        - ``allow_ws``: True if leading JSON whitespace is accepted.
        - ``needs_free_string``: True if ``safe_string_interior_ids`` are all valid
          and ``string_special_ids`` should be checked.
        - ``needs_all_normal_scan``: True only for bounded ``maxLength`` strings
          where only short safe tokens are valid.
    """
    stack, active = state
    tag = active[0]

    if tag == _ST_VALUE:
        _expected_next_chars_for_value(active[1], expected_chars)
        return (True, False, False)

    if tag == _ST_OBJ_OPEN:
        obj_schema: _CompiledSchema = active[1]
        if not obj_schema.required:
            expected_chars.add("}")
        if obj_schema.additional_properties is not False or len(obj_schema.properties) > 0:
            expected_chars.add('"')
        return (True, False, False)

    if tag == _ST_OBJ_KEY:
        obj_schema = active[1]
        seen: frozenset[str] = active[2]
        kbuf: str = active[3]
        esc_mode: int = active[4]
        if esc_mode == 1:
            expected_chars.update(_ESCAPE_CHARS)
            return (False, False, False)
        if esc_mode == 2:
            expected_chars.update(_HEX_DIGITS)
            return (False, False, False)
        if obj_schema.additional_properties is False:
            for ek, rk in obj_schema.encoded_properties.items():
                if rk not in seen and ek.startswith(kbuf):
                    if len(ek) == len(kbuf):
                        expected_chars.add('"')
                    else:
                        expected_chars.add(ek[len(kbuf)])
            return (False, False, False)
        # Open object key: any safe string interior token is valid
        return (False, True, False)

    if tag == _ST_OBJ_COLON:
        expected_chars.add(":")
        return (True, False, False)

    if tag == _ST_OBJ_AFTER_VAL:
        obj_schema = active[1]
        seen = active[2]
        if obj_schema.required.issubset(seen):
            expected_chars.add("}")
        if obj_schema.additional_properties is not False or any(
            k not in seen for k in obj_schema.properties
        ):
            expected_chars.add(",")
        return (True, False, False)

    if tag == _ST_OBJ_AFTER_COMMA:
        expected_chars.add('"')
        return (True, False, False)

    if tag == _ST_ARR_OPEN:
        arr_schema: _CompiledSchema = active[1]
        if arr_schema.min_items == 0:
            expected_chars.add("]")
        if arr_schema.items is not False and (
            arr_schema.max_items is None or arr_schema.max_items > 0
        ):
            item_schema = (
                arr_schema.items
                if isinstance(arr_schema.items, _CompiledSchema)
                else _GENERIC_ANY_SCHEMA
            )
            _expected_next_chars_for_value(item_schema, expected_chars)
        return (True, False, False)

    if tag == _ST_ARR_AFTER_VAL:
        arr_schema = active[1]
        count: int = active[2]
        if count >= arr_schema.min_items:
            expected_chars.add("]")
        if arr_schema.max_items is None or count < arr_schema.max_items:
            expected_chars.add(",")
        return (True, False, False)

    if tag == _ST_ARR_AFTER_COMMA:
        arr_schema = active[1]
        item_schema = (
            arr_schema.items
            if isinstance(arr_schema.items, _CompiledSchema)
            else _GENERIC_ANY_SCHEMA
        )
        _expected_next_chars_for_value(item_schema, expected_chars)
        return (True, False, False)

    if tag == _ST_STR:
        schema: _CompiledSchema = active[1]
        length: int = active[2]
        buf: Optional[str] = active[3]
        esc_mode = active[4]

        if esc_mode == 1:
            expected_chars.update(_ESCAPE_CHARS)
            return (False, False, False)
        if esc_mode == 2:
            expected_chars.update(_HEX_DIGITS)
            return (False, False, False)

        if buf is not None:
            # Constrained enum/const string
            for es in schema.encoded_enum_strings:  # type: ignore[union-attr]
                if es.startswith(buf):
                    if len(es) == len(buf):
                        expected_chars.add('"')
                    else:
                        expected_chars.add(es[len(buf)])
            return (False, False, False)

        if schema.max_length is not None:
            if length >= schema.max_length:
                expected_chars.add('"')
                return (False, False, False)
            # Bounded max_length string: needs length-filtered scan
            return (False, False, True)

        # Unconstrained (or minLength-only) string:
        # ALL safe_string_interior_ids are valid + check string_special_ids!
        return (False, True, False)

    if tag == _ST_NUM:
        schema = active[1]
        phase: int = active[2]
        allow_ws = False
        if phase == _NUM_AFTER_MINUS:
            expected_chars.update(_DIGITS)
        elif phase == _NUM_ZERO:
            if not schema.is_integer:
                expected_chars.update((".", "e", "E"))
        elif phase == _NUM_INT:
            expected_chars.update(_DIGITS)
            if not schema.is_integer:
                expected_chars.update((".", "e", "E"))
        elif phase == _NUM_DOT:
            expected_chars.update(_DIGITS)
        elif phase == _NUM_FRAC:
            expected_chars.update(_DIGITS)
            expected_chars.update(("e", "E"))
        elif phase == _NUM_EXP:
            expected_chars.update(_DIGITS)
            expected_chars.update(("+", "-"))
        elif phase == _NUM_EXP_SIGN:
            expected_chars.update(_DIGITS)
        elif phase == _NUM_EXP_DIG:
            expected_chars.update(_DIGITS)

        # If number is in a complete phase, it may also end immediately and
        # transition to the parent frame!
        if phase in _NUM_COMPLETE_PHASES and _check_number_value(schema, active[3]):
            parent_state = _pop_value_complete(stack)
            p_ws, _, _ = _collect_state_expectations(parent_state, expected_chars)
            allow_ws = allow_ws or p_ws
        return (allow_ws, False, False)

    if tag == _ST_LIT:
        target: str = active[1]
        pos: int = active[2]
        expected_chars.add(target[pos])
        return (False, False, False)

    if tag == _ST_DONE:
        return (True, False, False)

    return (False, False, False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class TokenConstraint:
    """Base protocol/class for stateful token-level constrained decoding."""

    def reset(self) -> None:
        """Reset constraint state to the beginning of generation."""
        raise NotImplementedError

    def allowed_token_ids(self) -> Optional[Union[set[int], frozenset[int]]]:
        """Return allowed token IDs for the next step, or ``None`` if unconstrained."""
        raise NotImplementedError

    def advance(self, token_id: int) -> None:
        """Advance internal state after ``token_id`` is sampled."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True if the generated sequence so far is complete and valid."""
        raise NotImplementedError


class JsonSchemaConstraint(TokenConstraint):
    """Constrained decoder guaranteeing valid JSON conforming to a JSON Schema."""

    def __init__(
        self,
        tokenizer: Gemma4Tokenizer,
        schema: Optional[dict[str, Any]] = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._raw_schema = schema
        self._vocab = get_vocab_index(tokenizer)

        if schema is None:
            self._compiled = _GENERIC_ANY_SCHEMA
            self._has_one_of = False
        else:
            compiler = _SchemaCompiler(schema)
            self._compiled = compiler.compile(schema)
            self._has_one_of = compiler.has_one_of

        init_list: list[_State] = []
        _expand_value_states((), self._compiled, init_list)
        self._initial_states: frozenset[_State] = frozenset(init_list)

        self._states: frozenset[_State] = self._initial_states
        self._generated_chunks: list[str] = []
        self._finished: bool = False
        self._allowed_cache: dict[
            tuple[frozenset[_State], bool], Union[set[int], frozenset[int]]
        ] = {}

    @property
    def generated_text(self) -> str:
        """Return the decoded JSON text generated so far."""
        return "".join(self._generated_chunks)

    def reset(self) -> None:
        """Reset parser state to start a fresh JSON document."""
        self._states = self._initial_states
        self._generated_chunks.clear()
        self._finished = False

    def is_complete(self) -> bool:
        """Return True if the generated text is a complete valid JSON document."""
        if self._finished:
            return True
        if not any(_is_state_complete(st) for st in self._states):
            return False
        if self._has_one_of and self._raw_schema is not None:
            try:
                val = json.loads("".join(self._generated_chunks))
            except Exception:
                return False
            return validate_json_against_schema(val, self._raw_schema)
        return True

    def advance(self, token_id: int) -> None:
        """Consume a sampled ``token_id`` and update the incremental NFA state."""
        if token_id in self._vocab.eog_ids:
            self._finished = True
            return
        if token_id < 0 or token_id >= self._vocab.vocab_size:
            return
        text = self._vocab.token_texts[token_id]
        if not text:
            return
        self._generated_chunks.append(text)
        self._states = _step_text(self._states, text)

    def allowed_token_ids(self) -> Optional[Union[set[int], frozenset[int]]]:
        """Compute the set of valid next token IDs for the current parser state."""
        vocab = self._vocab
        complete = self.is_complete()

        if self._finished:
            return vocab.eog_ids

        if not self._states:
            # Safety fallback: never return empty if EOG is available
            return vocab.eog_ids

        cache_key = (self._states, complete)
        cached = self._allowed_cache.get(cache_key)
        if cached is not None:
            return cached

        expected_chars: set[str] = set()
        allow_ws = False
        has_free_string = False
        has_bounded_string = False

        for st in self._states:
            ws, free_s, bounded_s = _collect_state_expectations(st, expected_chars)
            if ws:
                allow_ws = True
            if free_s:
                has_free_string = True
            if bounded_s:
                has_bounded_string = True

        token_texts = vocab.token_texts
        states = self._states
        valid_extra: set[int] = set()

        if has_bounded_string:
            # Bounded maxLength string: check short safe interior tokens + special tokens
            max_rem = 0
            for st in states:
                act = st[1]
                if act[0] == _ST_STR and act[1].max_length is not None:
                    rem = act[1].max_length - act[2]
                    if rem > max_rem:
                        max_rem = rem
            if max_rem > 0:
                for tid in vocab.safe_string_interior_ids:
                    if len(token_texts[tid]) <= max_rem:
                        valid_extra.add(tid)
            for tid in vocab.string_special_ids:
                if _state_can_advance_text(states, token_texts[tid]):
                    valid_extra.add(tid)

        if has_free_string:
            # Fast path: all 260k safe_string_interior_ids are valid immediately;
            # only validate the ~1,362 tokens containing '"' or '\\'!
            for tid in vocab.string_special_ids:
                if _state_can_advance_text(states, token_texts[tid]):
                    valid_extra.add(tid)

        # Collect structural / non-free-string candidate tokens via first-char buckets
        if expected_chars or allow_ws:
            by_first = vocab.by_first_char
            by_non_ws = vocab.by_first_non_ws

            if allow_ws:
                for tid in vocab.pure_ws_ids:
                    if _state_can_advance_text(states, token_texts[tid]):
                        valid_extra.add(tid)

            for ch in expected_chars:
                bucket = by_first.get(ch)
                if bucket is not None:
                    for tid in bucket:
                        if tid not in valid_extra and _state_can_advance_text(
                            states, token_texts[tid]
                        ):
                            valid_extra.add(tid)
                if allow_ws:
                    nbucket = by_non_ws.get(ch)
                    if nbucket is not None:
                        for tid in nbucket:
                            if tid not in valid_extra and _state_can_advance_text(
                                states, token_texts[tid]
                            ):
                                valid_extra.add(tid)

        if complete:
            valid_extra.update(vocab.eog_ids)

        result: Union[set[int], frozenset[int]]
        if has_free_string:
            result = (
                vocab.safe_string_interior_ids | valid_extra
                if valid_extra
                else vocab.safe_string_interior_ids
            )
        else:
            result = valid_extra

        # Safety rule: never return an empty set if EOG is possible
        if not result:
            result = vocab.eog_ids

        if len(self._allowed_cache) >= _MAX_CACHE_ENTRIES:
            self._allowed_cache.clear()
        self._allowed_cache[cache_key] = result
        return result


def compile_json_schema(
    tokenizer: Gemma4Tokenizer,
    schema: Optional[dict[str, Any]] = None,
) -> JsonSchemaConstraint:
    """Compile a JSON Schema into a reusable ``JsonSchemaConstraint``."""
    return JsonSchemaConstraint(tokenizer, schema)
