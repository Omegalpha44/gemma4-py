"""Gemma 4 SPM-style BPE tokenizer matching llama.cpp's LLAMA_VOCAB_PRE_TYPE_GEMMA4.

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import codecs
from heapq import heappop, heappush
import re
from typing import Any, Mapping, Sequence

# GGUF tokenizer.ggml.token_type enum values
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6

SPIECE_UNDERLINE = "\u2581"  # '▁'

_NEWLINE_SPLIT_RE = re.compile(r"[^\n]+|[\n]+")
_EOG_TOKEN_STRINGS = ("<eos>", "<turn|>", "<|tool_response>")


def _strip_thinking(text: str) -> str:
    """Strip ``<|channel>...<channel|>`` thinking blocks from model history text."""
    parts = text.split("<channel|>")
    out: list[str] = []
    for part in parts:
        idx = part.find("<|channel>")
        if idx != -1:
            out.append(part[:idx])
        else:
            out.append(part)
    return "".join(out).strip()


def _extract_content_text(content: Any, is_model: bool) -> str:
    """Extract rendered text from a message content string or content-parts sequence."""
    if content is None:
        return ""
    if isinstance(content, str):
        return _strip_thinking(content) if is_model else content.strip()
    if isinstance(content, Sequence):
        chunks: list[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                continue
            item_type = item.get("type")
            if item_type == "text":
                txt = str(item.get("text", ""))
                chunks.append(_strip_thinking(txt) if is_model else txt.strip())
            elif item_type in ("image", "image_url"):
                chunks.append("<|image|>")
            elif item_type in ("audio", "input_audio"):
                chunks.append("<|audio|>")
            elif item_type == "video":
                chunks.append("<|video|>")
        return "".join(chunks)
    return str(content).strip()


class StreamingDecoder:
    """Stateful streaming token decoder that cleanly buffers multi-byte UTF-8 byte tokens."""

    def __init__(self, tokenizer: Gemma4Tokenizer, skip_special: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special = skip_special
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._has_pending_bytes = False

    def decode(self, token_id: int) -> str:
        """Feed one generated token ID and return any newly completed UTF-8 text."""
        byte_val = self._tokenizer._byte_values.get(token_id)
        if byte_val is not None:
            self._has_pending_bytes = True
            return self._utf8_decoder.decode(bytes((byte_val,)), final=False)

        prefix = ""
        if self._has_pending_bytes:
            prefix = self._utf8_decoder.decode(b"", final=True)
            self._utf8_decoder.reset()
            self._has_pending_bytes = False

        piece = self._tokenizer._decode_non_byte_token(
            token_id, skip_special=self._skip_special
        )
        return prefix + piece

    def flush(self) -> str:
        """Flush any trailing incomplete multi-byte UTF-8 bytes at end of stream."""
        if not self._has_pending_bytes:
            return ""
        tail = self._utf8_decoder.decode(b"", final=True)
        self._utf8_decoder.reset()
        self._has_pending_bytes = False
        return tail

    def reset(self) -> None:
        """Reset buffered decoder state."""
        self._utf8_decoder.reset()
        self._has_pending_bytes = False


class Gemma4Tokenizer:
    """Exact Gemma 4 tokenizer matching llama.cpp ``LLAMA_VOCAB_PRE_TYPE_GEMMA4``."""

    def __init__(
        self,
        tokens: Sequence[str],
        token_types: Sequence[int],
        merges: Sequence[str],
        *,
        bos_token_id: int = 2,
        eos_token_id: int = 106,
        pad_token_id: int = 0,
        unk_token_id: int = 3,
        chat_template: str | None = None,
    ) -> None:
        self.tokens: list[str] = list(tokens)
        self.token_types: list[int] = list(token_types)
        self.vocab_size: int = len(self.tokens)
        self.bos_token_id: int = bos_token_id
        self.eos_token_id: int = eos_token_id
        self.pad_token_id: int = pad_token_id
        self.unk_token_id: int = unk_token_id
        self.chat_template: str | None = chat_template

        # Fast C-speed dict builds (~60ms total for 262k tokens + 515k merges)
        self.token_to_id: dict[str, int] = dict(
            zip(self.tokens, range(self.vocab_size))
        )
        self._merges_rank: dict[str, int] = dict(zip(merges, range(len(merges))))

        # Collect control / unknown / user-defined / byte token tables
        control_ids: set[int] = set()
        user_defined_ids: set[int] = set()
        byte_values: dict[int, int] = {}
        byte_token_ids: list[int | None] = [None] * 256

        for tid, ttype in enumerate(self.token_types):
            if ttype == TOKEN_TYPE_NORMAL:
                continue
            if ttype == TOKEN_TYPE_BYTE:
                tok_str = self.tokens[tid]
                if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                    bval = int(tok_str[3:5], 16)
                    byte_values[tid] = bval
                    byte_token_ids[bval] = tid
            elif ttype == TOKEN_TYPE_CONTROL or ttype == TOKEN_TYPE_UNKNOWN:
                control_ids.add(tid)
            elif ttype == TOKEN_TYPE_USER_DEFINED:
                user_defined_ids.add(tid)

        # Match llama.cpp EOG & control-promotion rules for Gemma 4:
        # <eos>, <turn|>, and <|tool_response> are EOG tokens and treated as CONTROL.
        eog_ids: set[int] = set()
        if 0 <= eos_token_id < self.vocab_size:
            eog_ids.add(eos_token_id)

        for eog_text in _EOG_TOKEN_STRINGS:
            tid = self.token_to_id.get(eog_text)
            if tid is not None:
                eog_ids.add(tid)
                control_ids.add(tid)
                user_defined_ids.discard(tid)

        self.eog_token_ids: set[int] = eog_ids
        self._control_ids: set[int] = control_ids
        self._user_defined_ids: set[int] = user_defined_ids
        self._byte_values: dict[int, int] = byte_values
        self._byte_token_ids: list[int | None] = byte_token_ids

        # Lazily compiled regexes for special-token partitioning
        self._special_re: re.Pattern[str] | None = None
        self._special_re_built: bool = False
        self._user_defined_re: re.Pattern[str] | None = None
        self._user_defined_re_built: bool = False

    @classmethod
    def from_gguf_metadata(cls, meta: Mapping[str, Any]) -> Gemma4Tokenizer:
        """Construct a ``Gemma4Tokenizer`` from a parsed GGUF metadata mapping."""
        tokens = meta["tokenizer.ggml.tokens"]
        token_types = meta.get("tokenizer.ggml.token_type")
        if token_types is None:
            token_types = [TOKEN_TYPE_NORMAL] * len(tokens)
        merges = meta.get("tokenizer.ggml.merges", ())

        return cls(
            tokens=tokens,
            token_types=token_types,
            merges=merges,
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 2)),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 106)),
            pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 0)),
            unk_token_id=int(meta.get("tokenizer.ggml.unknown_token_id", 3)),
            chat_template=meta.get("tokenizer.chat_template"),
        )

    def is_eog(self, token_id: int) -> bool:
        """Return True if ``token_id`` is an end-of-generation token."""
        return token_id in self.eog_token_ids

    def _get_split_regex(self, parse_special: bool) -> re.Pattern[str] | None:
        """Lazily build and cache the special-token splitting regex (longest first)."""
        if parse_special:
            if not self._special_re_built:
                all_ids = self._control_ids | self._user_defined_ids
                pieces = [self.tokens[i] for i in all_ids if self.tokens[i]]
                pieces.sort(key=len, reverse=True)
                if pieces:
                    self._special_re = re.compile(
                        "(" + "|".join(re.escape(p) for p in pieces) + ")"
                    )
                self._special_re_built = True
            return self._special_re

        if not self._user_defined_re_built:
            pieces = [self.tokens[i] for i in self._user_defined_ids if self.tokens[i]]
            pieces.sort(key=len, reverse=True)
            if pieces:
                self._user_defined_re = re.compile(
                    "(" + "|".join(re.escape(p) for p in pieces) + ")"
                )
            self._user_defined_re_built = True
        return self._user_defined_re

    def _bpe_encode_chunk(self, word: str, output: list[int]) -> None:
        """Run llama.cpp-compatible priority-queue BPE on a single newline-split chunk."""
        token_to_id = self.token_to_id

        # Match llama.cpp pull/21343: pure-newline chunks verbatim in vocab emit directly
        if word[0] == "\n":
            direct = token_to_id.get(word)
            if direct is not None:
                output.append(direct)
                return

        m = len(word)
        if m == 1:
            tok_id = token_to_id.get(word)
            if tok_id is not None:
                output.append(tok_id)
            else:
                byte_token_ids = self._byte_token_ids
                for b in word.encode("utf-8"):
                    btok = byte_token_ids[b]
                    if btok is not None:
                        output.append(btok)
            return

        merges_rank = self._merges_rank

        # Doubly-linked list of symbol spans over `word`
        sym_start = list(range(m))
        sym_len = [1] * m
        sym_prev = list(range(-1, m - 1))
        sym_next = list(range(1, m)) + [-1]

        # Min-heap of (rank, left_idx, right_idx, merged_char_len).
        # Ties on rank naturally break by smallest left_idx, matching llm_bigram_bpe::comparator.
        heap: list[tuple[int, int, int, int]] = []
        for i in range(m - 1):
            rank = merges_rank.get(f"{word[i]} {word[i + 1]}")
            if rank is not None:
                heappush(heap, (rank, i, i + 1, 2))

        while heap:
            _, left, right, merged_len = heappop(heap)
            left_len = sym_len[left]
            right_len = sym_len[right]
            if left_len == 0 or right_len == 0 or left_len + right_len != merged_len:
                continue

            # Merge right symbol into left symbol
            sym_len[left] = merged_len
            sym_len[right] = 0

            nxt = sym_next[right]
            sym_next[left] = nxt
            if nxt != -1:
                sym_prev[nxt] = left

            ls = sym_start[left]
            left_str = word[ls : ls + merged_len]

            prv = sym_prev[left]
            if prv != -1:
                ps = sym_start[prv]
                pl = sym_len[prv]
                rank = merges_rank.get(f"{word[ps : ps + pl]} {left_str}")
                if rank is not None:
                    heappush(heap, (rank, prv, left, pl + merged_len))

            if nxt != -1:
                ns = sym_start[nxt]
                nl = sym_len[nxt]
                rank = merges_rank.get(f"{left_str} {word[ns : ns + nl]}")
                if rank is not None:
                    heappush(heap, (rank, left, nxt, merged_len + nl))

        byte_token_ids = self._byte_token_ids
        i = 0
        while i != -1:
            slen = sym_len[i]
            if slen > 0:
                start = sym_start[i]
                piece = word[start : start + slen]
                tok_id = token_to_id.get(piece)
                if tok_id is not None:
                    output.append(tok_id)
                else:
                    for b in piece.encode("utf-8"):
                        btok = byte_token_ids[b]
                        if btok is not None:
                            output.append(btok)
            i = sym_next[i]

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        parse_special: bool = True,
    ) -> list[int]:
        """Encode ``text`` into a list of Gemma 4 token IDs."""
        output: list[int] = []
        if add_bos and self.bos_token_id >= 0:
            output.append(self.bos_token_id)

        if not text:
            return output

        split_re = self._get_split_regex(parse_special)
        if split_re is not None:
            parts = split_re.split(text)
        else:
            parts = [text]

        token_to_id = self.token_to_id
        for idx, part in enumerate(parts):
            if not part:
                continue
            # Odd indices from capturing-group re.split() are matched special tokens
            if split_re is not None and (idx & 1):
                output.append(token_to_id[part])
                continue

            escaped = part.replace(" ", SPIECE_UNDERLINE)
            for chunk in _NEWLINE_SPLIT_RE.findall(escaped):
                self._bpe_encode_chunk(chunk, output)

        return output

    def _decode_non_byte_token(self, token_id: int, skip_special: bool = False) -> str:
        """Decode a single non-BYTE token ID into its string piece."""
        if token_id < 0 or token_id >= self.vocab_size:
            return ""
        if token_id in self._control_ids:
            return "" if skip_special else self.tokens[token_id]
        if token_id in self._user_defined_ids:
            return self.tokens[token_id]
        if self.token_types[token_id] == TOKEN_TYPE_UNUSED:
            return ""
        return self.tokens[token_id].replace(SPIECE_UNDERLINE, " ")

    def decode(self, token_ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode a sequence of token IDs back into text."""
        parts: list[str] = []
        byte_buf = bytearray()
        byte_values = self._byte_values

        for tid in token_ids:
            bval = byte_values.get(tid)
            if bval is not None:
                byte_buf.append(bval)
                continue

            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

            piece = self._decode_non_byte_token(tid, skip_special=skip_special)
            if piece:
                parts.append(piece)

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))

        return "".join(parts)

    def decode_token(self, token_id: int, skip_special: bool = False) -> str:
        """Decode a single token ID into text (for simple non-buffered streaming)."""
        bval = self._byte_values.get(token_id)
        if bval is not None:
            return bytes((bval,)).decode("utf-8", errors="replace")
        return self._decode_non_byte_token(token_id, skip_special=skip_special)

    def streaming_decoder(self, skip_special: bool = True) -> StreamingDecoder:
        """Create a ``StreamingDecoder`` bound to this tokenizer."""
        return StreamingDecoder(self, skip_special=skip_special)

    def format_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        """Format chat messages using the Gemma 4 instruction turn template.

        Does NOT prepend ``<bos>`` so callers can pass the result directly into
        ``encode(..., add_bos=True)`` without duplicating the BOS token.
        """
        out: list[str] = []
        loop_messages = list(messages)

        # System / developer turn and optional thinking switch
        has_system = bool(
            loop_messages and loop_messages[0].get("role") in ("system", "developer")
        )
        if enable_thinking or has_system:
            out.append("<|turn>system\n")
            if enable_thinking:
                out.append("<|think|>\n")
            if has_system:
                sys_content = loop_messages[0].get("content", "")
                if isinstance(sys_content, str):
                    out.append(sys_content.strip())
                elif isinstance(sys_content, Sequence):
                    for item in sys_content:
                        if isinstance(item, Mapping) and "text" in item:
                            out.append(str(item["text"]).strip() + " ")
                loop_messages = loop_messages[1:]
            out.append("<turn|>\n")

        # Locate last user message for reasoning gate (matching official template)
        last_user_idx = -1
        for idx, msg in enumerate(loop_messages):
            if msg.get("role") == "user":
                last_user_idx = idx

        prev_non_tool_role: str | None = None
        for idx, msg in enumerate(loop_messages):
            raw_role = str(msg.get("role", "user"))
            if raw_role == "tool":
                continue

            role = "model" if raw_role == "assistant" else raw_role
            continue_same_model_turn = (
                role == "model" and prev_non_tool_role == "assistant"
            )
            if not continue_same_model_turn:
                out.append(f"<|turn>{role}\n")

            thinking_text = msg.get("reasoning") or msg.get("reasoning_content")
            if thinking_text and idx > last_user_idx:
                out.append(f"<|channel>thought\n{thinking_text}\n<channel|>")

            out.append(_extract_content_text(msg.get("content", ""), is_model=(role == "model")))

            # Check whether next non-tool message continues the same assistant turn
            next_role: str | None = None
            for j in range(idx + 1, len(loop_messages)):
                if loop_messages[j].get("role") != "tool":
                    next_role = str(loop_messages[j].get("role"))
                    break

            continues_into_next = role == "model" and next_role == "assistant"
            if not continues_into_next:
                out.append("<turn|>\n")

            prev_non_tool_role = raw_role

        if add_generation_prompt:
            out.append("<|turn>model\n")

        return "".join(out)
