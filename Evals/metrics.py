"""Scoring primitives: edit-distance alignment plus the metric family built
on top of it.

Everything here is dependency free and deterministic so that a score computed
on a laptop matches one computed in CI.  The alignment is a standard
Levenshtein DP with backtrace; from a single alignment we derive WER, CER,
MER, WIL and the error-type breakdown, and we keep the operation list around
so the report can show real confusion pairs instead of just a number.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

EPS = 1e-12

# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------

@dataclass
class Alignment:
    """Result of aligning one hypothesis against one reference."""

    hits: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0
    hyp_len: int = 0
    # (op, ref_token, hyp_token) with op in {equal, sub, del, ins}
    ops: list[tuple[str, str | None, str | None]] = field(default_factory=list)

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        """Errors / reference length. Undefined for an empty reference: we
        return 0.0 when the hypothesis is also empty, else 1.0 per insertion."""
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else 1.0
        return self.errors / self.ref_len

    @property
    def match_error_rate(self) -> float:
        denom = self.hits + self.errors
        return self.errors / denom if denom else 0.0

    @property
    def word_information_lost(self) -> float:
        if self.ref_len == 0 or self.hyp_len == 0:
            return 0.0 if self.ref_len == self.hyp_len else 1.0
        return 1.0 - (self.hits / self.ref_len) * (self.hits / self.hyp_len)


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> Alignment:
    """Levenshtein alignment with equal cost for sub/ins/del (WER convention)."""
    n, m = len(reference), len(hypothesis)

    # dp[i][j] = cost of aligning reference[:i] with hypothesis[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ref_tok = reference[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if ref_tok == hypothesis[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])

    a = Alignment(ref_len=n, hyp_len=m)
    i, j = n, m
    ops: list[tuple[str, str | None, str | None]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("equal", reference[i - 1], hypothesis[j - 1]))
            a.hits += 1
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", reference[i - 1], hypothesis[j - 1]))
            a.substitutions += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", reference[i - 1], None))
            a.deletions += 1
            i -= 1
        else:
            ops.append(("ins", None, hypothesis[j - 1]))
            a.insertions += 1
            j -= 1
    a.ops = list(reversed(ops))
    return a


def word_alignment(reference: str, hypothesis: str) -> Alignment:
    return align(reference.split(), hypothesis.split())


def char_alignment(reference: str, hypothesis: str) -> Alignment:
    """CER is computed on characters with spaces kept (standard practice)."""
    return align(list(reference), list(hypothesis))


def wer(reference: str, hypothesis: str) -> float:
    return word_alignment(reference, hypothesis).error_rate


def cer(reference: str, hypothesis: str) -> float:
    return char_alignment(reference, hypothesis).error_rate


# --------------------------------------------------------------------------
# corpus aggregation
# --------------------------------------------------------------------------

def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100]. Empty -> nan."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (pos - low))


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else float("nan")


def bootstrap_ci(alignments: Sequence[Alignment], n_resamples: int = 1000,
                 confidence: float = 0.95, seed: int = 1234) -> tuple[float, float]:
    """Bootstrap CI for corpus WER by resampling utterances with replacement.

    A WER quoted without a CI hides how much of a model-vs-model gap is noise;
    on a few hundred utterances the interval is often wider than the gap.
    """
    if not alignments:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(alignments)
    samples: list[float] = []
    for _ in range(n_resamples):
        errors = ref_len = 0
        for _ in range(n):
            a = alignments[rng.randrange(n)]
            errors += a.errors
            ref_len += a.ref_len
        samples.append(errors / ref_len if ref_len else 0.0)
    tail = (1.0 - confidence) / 2.0
    return (percentile(samples, tail * 100), percentile(samples, (1 - tail) * 100))


def keyword_recall(reference_tokens: Sequence[str], hypothesis_tokens: Sequence[str],
                   keywords: Sequence[str]) -> tuple[int, int]:
    """(found, total) for domain terms that must survive transcription.

    Counts multiset occurrences so a keyword said twice must appear twice.
    """
    from collections import Counter

    hyp_counts = Counter(hypothesis_tokens)
    found = total = 0
    for kw in keywords:
        parts = kw.split()
        if len(parts) == 1:
            n_ref = reference_tokens.count(parts[0]) or 1
            total += n_ref
            found += min(hyp_counts.get(parts[0], 0), n_ref)
        else:  # multi-word term: substring match over the token stream
            n_ref = _count_sublist(reference_tokens, parts) or 1
            total += n_ref
            found += min(_count_sublist(hypothesis_tokens, parts), n_ref)
    return found, total


def _count_sublist(tokens: Sequence[str], needle: Sequence[str]) -> int:
    n = len(needle)
    if n == 0 or n > len(tokens):
        return 0
    return sum(1 for i in range(len(tokens) - n + 1) if list(tokens[i:i + n]) == list(needle))
