"""Zero-dependency pure-Python token sampler for LLM logits.

Supports greedy argmax (fast path when `temperature <= 0.0`) and the full
sampling chain: repeat penalty -> top-k -> temperature -> softmax -> min-p ->
top-p -> categorical draw, with optional deterministic seeding.
"""

from __future__ import annotations

import array
import ctypes
import heapq
import math
import random
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

LogitsLike = Union[Sequence[float], array.array, ctypes.Array]


@dataclass
class SamplingParams:
    """Configuration parameters for token sampling."""

    temperature: float = 0.0
    top_k: int = 64
    top_p: float = 0.95
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    seed: Optional[int] = None


def _penalize_logit(logit: float, penalty: float) -> float:
    """Apply standard Keskar / llama.cpp repetition penalty to a single logit."""
    if logit <= 0.0:
        return logit * penalty
    return logit / penalty


def _to_fast_sequence(logits: LogitsLike) -> Union[list[float], array.array, tuple[float, ...]]:
    """Return a sequence supporting C-speed `max()` and `.index()`.

    Avoids copying when `logits` is already a `list`, `tuple`, or `array('f')`.
    Converts `ctypes` float arrays via a single C-level buffer copy.
    """
    if isinstance(logits, (list, tuple, array.array)):
        return logits
    if isinstance(logits, ctypes.Array) and getattr(logits, "_type_", None) is ctypes.c_float:
        arr = array.array("f")
        mv = memoryview(logits)
        try:
            arr.frombytes(mv.cast("B"))
        finally:
            mv.release()
        return arr
    return list(logits)


class Sampler:
    """Pure-Python token sampler operating on float logits."""

    def __init__(self, params: Optional[SamplingParams] = None) -> None:
        self.params: SamplingParams = params if params is not None else SamplingParams()
        self._rng: random.Random = random.Random(self.params.seed)

    def reset_seed(self, seed: Optional[int] = None) -> None:
        """Re-seed the internal RNG (defaults to `self.params.seed`)."""
        self._rng.seed(self.params.seed if seed is None else seed)

    def _collect_penalized_tokens(
        self, recent_tokens: Optional[Sequence[int]], n_vocab: int
    ) -> set[int]:
        p = self.params
        if not recent_tokens or p.repeat_penalty == 1.0 or p.repeat_last_n <= 0:
            return set()
        window = (
            recent_tokens[-p.repeat_last_n :]
            if len(recent_tokens) > p.repeat_last_n
            else recent_tokens
        )
        return {tid for tid in window if 0 <= tid < n_vocab}

    def _sample_greedy(
        self,
        seq: Union[list[float], array.array, tuple[float, ...]],
        penalized_ids: set[int],
    ) -> int:
        penalty = self.params.repeat_penalty

        # Fast path: no penalized tokens -> C-level max() + index().
        if not penalized_ids:
            max_val = max(seq)
            if not math.isnan(max_val):
                return seq.index(max_val)
            return self._argmax_nan_safe(seq, penalized_ids, penalty)

        # Fast path when penalty > 1.0: penalizing tokens can only lower their
        # logits, so if the global unpenalized argmax is not penalized it wins.
        if penalty > 1.0:
            max_val = max(seq)
            if not math.isnan(max_val):
                max_idx = seq.index(max_val)
                if max_idx not in penalized_ids:
                    return max_idx

        return self._argmax_nan_safe(seq, penalized_ids, penalty)

    @staticmethod
    def _argmax_nan_safe(
        seq: Union[list[float], array.array, tuple[float, ...]],
        penalized_ids: set[int],
        penalty: float,
    ) -> int:
        best_idx = 0
        best_val = -math.inf
        has_penalized = bool(penalized_ids)
        for i, val in enumerate(seq):
            if math.isnan(val):
                continue
            if has_penalized and i in penalized_ids:
                val = _penalize_logit(val, penalty)
            if val > best_val:
                best_val = val
                best_idx = i
        return best_idx

    def _sample_greedy_allowed(
        self,
        seq: Union[list[float], array.array, tuple[float, ...]],
        penalized_ids: set[int],
        allowed_tokens: Union[set[int], frozenset[int], list[int], tuple[int, ...]],
        n_vocab: int,
    ) -> int:
        penalty = self.params.repeat_penalty

        # Fast path for large allowed sets (e.g. >8k tokens inside a free JSON string):
        # C-speed max(seq) hits >99% of the time in ~0.5 ms.
        if isinstance(allowed_tokens, (set, frozenset)) and len(allowed_tokens) > 8192:
            if not penalized_ids or penalty > 1.0:
                max_val = max(seq)
                if not math.isnan(max_val):
                    max_idx = seq.index(max_val)
                    if max_idx in allowed_tokens and (
                        not penalized_ids or max_idx not in penalized_ids
                    ):
                        return max_idx

        best_idx = -1
        best_val = -math.inf
        first_valid = -1

        if not penalized_ids:
            for tid in allowed_tokens:
                if 0 <= tid < n_vocab:
                    if first_valid == -1:
                        first_valid = tid
                    val = seq[tid]
                    if val > best_val:
                        best_val = val
                        best_idx = tid
        else:
            for tid in allowed_tokens:
                if 0 <= tid < n_vocab:
                    if first_valid == -1:
                        first_valid = tid
                    val = seq[tid]
                    if math.isnan(val):
                        continue
                    if tid in penalized_ids:
                        val = _penalize_logit(val, penalty)
                    if val > best_val:
                        best_val = val
                        best_idx = tid

        if best_idx != -1:
            return best_idx
        if first_valid != -1:
            return first_valid
        return self._sample_greedy(seq, penalized_ids)

    def sample(
        self,
        logits: LogitsLike,
        recent_tokens: Optional[Sequence[int]] = None,
        allowed_tokens: Optional[Iterable[int]] = None,
    ) -> int:
        """Sample a single token ID from `logits`.

        Does not mutate `logits`.

        Args:
            logits: 1D sequence of float logits (`list[float]`, `array('f')`,
                    or `ctypes` float array).
            recent_tokens: Optional history of recently generated/prompt token
                           IDs used when `repeat_penalty != 1.0`.
            allowed_tokens: Optional non-empty iterable/set of allowed token IDs.
                            When provided, only token IDs in `allowed_tokens`
                            are considered in both greedy and stochastic paths.

        Returns:
            Selected token ID in `[0, len(logits))`.
        """
        n_vocab = len(logits)
        if n_vocab == 0:
            raise ValueError("logits must be non-empty")

        seq = _to_fast_sequence(logits)
        penalized_ids = self._collect_penalized_tokens(recent_tokens, n_vocab)
        p = self.params

        allowed_coll: Optional[Union[set[int], frozenset[int], list[int], tuple[int, ...]]] = None
        if allowed_tokens is not None:
            if isinstance(allowed_tokens, (set, frozenset, list, tuple)):
                if allowed_tokens:
                    allowed_coll = allowed_tokens
            else:
                materialized = list(allowed_tokens)
                if materialized:
                    allowed_coll = materialized

        # 1. Fast greedy path.
        if p.temperature <= 0.0:
            if allowed_coll is not None:
                return self._sample_greedy_allowed(seq, penalized_ids, allowed_coll, n_vocab)
            return self._sample_greedy(seq, penalized_ids)

        # 2 & 3. Repeat penalty + top-k filtering.
        top_k = p.top_k
        if allowed_coll is not None:
            penalty = p.repeat_penalty
            has_penalized = bool(penalized_ids)
            if not has_penalized and 0 < top_k < len(allowed_coll):
                valid_allowed = (
                    allowed_coll
                    if len(allowed_coll) <= n_vocab
                    and all(0 <= t < n_vocab for t in allowed_coll)
                    else [t for t in allowed_coll if 0 <= t < n_vocab]
                )
                if valid_allowed:
                    top_indices = heapq.nlargest(top_k, valid_allowed, key=seq.__getitem__)
                    candidates = [
                        (seq[i], i) for i in top_indices if not math.isnan(seq[i])
                    ]
                    if len(candidates) < min(top_k, len(valid_allowed)):
                        non_nan = [i for i in valid_allowed if not math.isnan(seq[i])]
                        top_indices = heapq.nlargest(top_k, non_nan, key=seq.__getitem__)
                        candidates = [(seq[i], i) for i in top_indices]
                else:
                    candidates = []
            else:
                candidates = []
                for tid in allowed_coll:
                    if 0 <= tid < n_vocab:
                        val = seq[tid]
                        if math.isnan(val):
                            continue
                        if has_penalized and tid in penalized_ids:
                            val = _penalize_logit(val, penalty)
                        candidates.append((val, tid))
                if 0 < top_k < len(candidates):
                    candidates = heapq.nlargest(top_k, candidates, key=lambda pair: pair[0])
                else:
                    candidates.sort(key=lambda pair: pair[0], reverse=True)
        else:
            # 2. Apply repeat penalty (on a copy so caller's buffer is never mutated).
            work: Union[list[float], array.array, tuple[float, ...]]
            if penalized_ids:
                if isinstance(seq, array.array):
                    work_mut: Union[list[float], array.array] = array.array("f", seq)
                else:
                    work_mut = list(seq)
                penalty = p.repeat_penalty
                for tid in penalized_ids:
                    work_mut[tid] = _penalize_logit(work_mut[tid], penalty)
                work = work_mut
            else:
                work = seq

            # 3. Top-k filtering (produces candidates sorted descending by logit).
            if 0 < top_k < n_vocab:
                top_indices = heapq.nlargest(top_k, range(n_vocab), key=work.__getitem__)
                candidates = [
                    (work[i], i) for i in top_indices if not math.isnan(work[i])
                ]
                if len(candidates) < top_k:
                    # A NaN in the first `top_k` entries can block heapq comparisons;
                    # re-run over finite/non-NaN indices only.
                    valid_indices = [i for i, v in enumerate(work) if not math.isnan(v)]
                    top_indices = heapq.nlargest(top_k, valid_indices, key=work.__getitem__)
                    candidates = [(work[i], i) for i in top_indices]
            else:
                candidates = [
                    (v, i) for i, v in enumerate(work) if not math.isnan(v)
                ]
                candidates.sort(key=lambda pair: pair[0], reverse=True)

        if not candidates:
            return 0
        if len(candidates) == 1:
            return candidates[0][1]

        # 4. Temperature scaling + numerically stable softmax.
        inv_temp = 1.0 / p.temperature
        max_scaled = candidates[0][0] * inv_temp
        exps: list[float] = []
        token_ids: list[int] = []
        for logit_val, tid in candidates:
            exps.append(math.exp(logit_val * inv_temp - max_scaled))
            token_ids.append(tid)

        sum_exp = math.fsum(exps)
        if sum_exp <= 0.0 or not math.isfinite(sum_exp):
            return token_ids[0]

        inv_sum = 1.0 / sum_exp
        probs = [e * inv_sum for e in exps]

        # 5. Min-p filtering (relative to top probability).
        if 0.0 < p.min_p <= 1.0:
            threshold = p.min_p * probs[0]
            keep = 1
            n_cand = len(probs)
            while keep < n_cand and probs[keep] >= threshold:
                keep += 1
            if keep < n_cand:
                probs = probs[:keep]
                token_ids = token_ids[:keep]
                # Renormalize so top-p operates on a valid distribution.
                sub_sum = math.fsum(probs)
                if sub_sum > 0.0:
                    inv_sub = 1.0 / sub_sum
                    probs = [pr * inv_sub for pr in probs]

        # 6. Top-p (nucleus) filtering.
        if 0.0 < p.top_p < 1.0 and len(probs) > 1:
            cumsum = 0.0
            keep = 0
            for pr in probs:
                cumsum += pr
                keep += 1
                if cumsum >= p.top_p:
                    break
            if keep < len(probs):
                probs = probs[:keep]
                token_ids = token_ids[:keep]

        # 7. Categorical draw using seeded/isolated RNG.
        total = math.fsum(probs)
        r = self._rng.random() * total
        cumsum = 0.0
        for pr, tid in zip(probs, token_ids):
            cumsum += pr
            if cumsum >= r:
                return tid
        return token_ids[-1]
