"""Scoring: turn raw run observations into the metric bundle.

Why more than one WER
---------------------
``wer`` here is the corpus (micro) WER -- total errors over total reference
words -- which is what leaderboards quote.  ``avg_wer`` is the macro average
of per-utterance WER, which weights a two-word utterance the same as a
two-minute one.  They diverge sharply on datasets with mixed utterance
lengths, and a model tuned for one can look bad on the other, so both are
always reported alongside the median and p90 so the tail is visible.

Why more than one RTFx
----------------------
``rtfx`` is audio seconds divided by total wall seconds: throughput, including
any queueing from ``--concurrency``.  ``rtfx_stream`` divides by the summed
per-request latency instead: how fast a single stream moves, which is what a
live voice agent experiences.  Running 32 requests in parallel inflates the
first and leaves the second alone -- reporting only the first is how a slow
model gets marketed as fast.

The rest of the bundle exists because WER alone hides the failure modes that
actually break a voice product: a model that hallucinates a sentence into
silence, one that truncates long audio, one that loops, one that drops the
product names you care about, and one whose p95 latency is four times its
mean.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .metrics import (Alignment, align, bootstrap_ci, keyword_recall, mean,
                      percentile)
from .normalizer import get_normalizer, identity_normalizer
from .runner import Record, RunResult

# An utterance whose hypothesis is this many times longer than the reference
# is treated as a runaway (hallucinated) output rather than a bad transcript.
RUNAWAY_RATIO = 2.0
# ...and this much shorter as a truncation (decode stopped early).
TRUNCATION_RATIO = 0.5
# A 4-gram repeated this many times in a row is a decoder loop.
LOOP_NGRAM = 4
LOOP_REPEATS = 3


@dataclass
class UtteranceScore:
    id: str
    duration: float
    reference: str
    hypothesis: str
    wer: float
    cer: float
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int
    hyp_words: int
    ref_chars: int = 0
    char_errors: int = 0
    latency_s: float | None = None
    ttfb_s: float | None = None
    rtfx: float | None = None
    length_ratio: float = 0.0
    is_empty: bool = False
    is_runaway: bool = False
    is_truncated: bool = False
    is_looping: bool = False
    keyword_found: int = 0
    keyword_total: int = 0
    error: str | None = None
    group: dict[str, str] = field(default_factory=dict)


@dataclass
class ScoreReport:
    model: str
    dataset: str
    n_samples: int
    accuracy: dict[str, Any]
    speed: dict[str, Any]
    robustness: dict[str, Any]
    cost: dict[str, Any]
    breakdowns: dict[str, dict[str, dict[str, Any]]]
    diagnostics: dict[str, Any]
    meta: dict[str, Any]
    utterances: list[UtteranceScore]

    @property
    def wer(self) -> float:
        return self.accuracy["wer"]

    @property
    def rtfx(self) -> float:
        return self.speed["rtfx"]

    def to_dict(self, include_utterances: bool = True) -> dict[str, Any]:
        data = {
            "model": self.model, "dataset": self.dataset, "n_samples": self.n_samples,
            "accuracy": self.accuracy, "speed": self.speed,
            "robustness": self.robustness, "cost": self.cost,
            "breakdowns": self.breakdowns, "diagnostics": self.diagnostics,
            "meta": self.meta,
        }
        if include_utterances:
            data["utterances"] = [asdict(u) for u in self.utterances]
        return data


def _is_looping(tokens: Sequence[str]) -> bool:
    n = LOOP_NGRAM
    if len(tokens) < n * LOOP_REPEATS:
        return False
    for i in range(len(tokens) - n * LOOP_REPEATS + 1):
        window = list(tokens[i:i + n])
        if all(list(tokens[i + k * n:i + (k + 1) * n]) == window
               for k in range(1, LOOP_REPEATS)):
            return True
    return False


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


def score_run(result: RunResult, *, normalizer: str | Callable[[str], str] = "english",
              group_by: Sequence[str] = ("duration_bucket",),
              samples: Iterable[Any] | None = None,
              bootstrap: int = 1000,
              top_confusions: int = 15,
              worst_n: int = 10,
              include_failed: bool = False) -> ScoreReport:
    """Score a completed run.

    ``group_by`` names manifest fields (plus the synthetic ``duration_bucket``)
    to break the metrics down by -- speaker, accent, domain, noise condition.
    A model that averages 8% WER but sits at 22% for one accent is a different
    product decision than one that is uniformly at 9%.

    Utterances whose request failed (a timeout, a 402, a provider outage) are
    excluded from the accuracy and speed numbers by default and reported as
    ``failure_rate`` instead.  Scoring an HTTP error as a 100% WER deletion
    would blame the model for the invoice, and a run with a third of its
    requests rejected would look like a bad model rather than a bad run.  Pass
    ``include_failed=True`` to score them as empty hypotheses -- the right
    choice when a failure genuinely means "no transcript for the caller".
    """
    normalize = get_normalizer(normalizer) if isinstance(normalizer, str) else normalizer
    group_values: dict[str, dict[str, str]] = {}
    if samples is not None:
        for sample in samples:
            group_values[sample.id] = {key: sample.group(key) for key in group_by}

    scores: list[UtteranceScore] = []
    alignments: list[Alignment] = []
    raw_alignments: list[Alignment] = []
    confusions: Counter[tuple[str, str]] = Counter()
    deleted_words: Counter[str] = Counter()
    inserted_words: Counter[str] = Counter()

    for record in result.records:
        ref_norm = normalize(record.reference)
        hyp_norm = normalize(record.hypothesis)
        ref_tokens, hyp_tokens = ref_norm.split(), hyp_norm.split()

        alignment = align(ref_tokens, hyp_tokens)
        alignments.append(alignment)
        char_alignment = align(list(ref_norm), list(hyp_norm))
        raw_alignments.append(align(identity_normalizer(record.reference).split(),
                                    identity_normalizer(record.hypothesis).split()))

        for op, ref_tok, hyp_tok in alignment.ops:
            if op == "sub":
                confusions[(ref_tok or "", hyp_tok or "")] += 1
            elif op == "del":
                deleted_words[ref_tok or ""] += 1
            elif op == "ins":
                inserted_words[hyp_tok or ""] += 1

        length_ratio = _safe_div(len(hyp_tokens), len(ref_tokens))
        found = total_kw = 0
        if record.keywords:
            found, total_kw = keyword_recall(ref_tokens, hyp_tokens,
                                             [normalize(k) for k in record.keywords])

        scores.append(UtteranceScore(
            id=record.id,
            duration=record.duration,
            reference=ref_norm,
            hypothesis=hyp_norm,
            wer=alignment.error_rate,
            cer=char_alignment.error_rate,
            hits=alignment.hits,
            substitutions=alignment.substitutions,
            deletions=alignment.deletions,
            insertions=alignment.insertions,
            ref_words=alignment.ref_len,
            hyp_words=alignment.hyp_len,
            ref_chars=char_alignment.ref_len,
            char_errors=char_alignment.errors,
            latency_s=record.latency_s,
            ttfb_s=record.ttfb_s,
            rtfx=_safe_div(record.duration, record.latency_s or 0.0),
            length_ratio=length_ratio,
            is_empty=not hyp_tokens,
            is_runaway=bool(ref_tokens) and length_ratio > RUNAWAY_RATIO,
            is_truncated=bool(ref_tokens) and length_ratio < TRUNCATION_RATIO,
            is_looping=_is_looping(hyp_tokens),
            keyword_found=found,
            keyword_total=total_kw,
            error=record.error,
            group=group_values.get(record.id, {}),
        ))

    # Accuracy and speed are computed over the utterances that actually came
    # back; robustness and cost are computed over everything that was attempted.
    keep = [i for i, s in enumerate(scores) if include_failed or s.error is None]
    scored = [scores[i] for i in keep]
    scored_alignments = [alignments[i] for i in keep]
    scored_raw = [raw_alignments[i] for i in keep]

    n = len(scores)
    accuracy = _accuracy_metrics(scored_alignments, scored_raw, scored, bootstrap)
    speed = _speed_metrics(result, scored, scores)
    robustness = _robustness_metrics(result, scored, scored_alignments, n)
    cost = _cost_metrics(result, scores)
    accuracy["n_scored"] = len(scored)
    accuracy["n_excluded_failures"] = n - len(scored)

    breakdowns: dict[str, dict[str, dict[str, Any]]] = {}
    for key in group_by:
        buckets: dict[str, list[int]] = {}
        for index, score in zip(keep, scored):
            buckets.setdefault(score.group.get(key, "unknown"), []).append(index)
        if len(buckets) <= 1 and "unknown" in buckets:
            continue
        breakdowns[key] = {
            bucket: _bucket_summary([alignments[i] for i in indices],
                                    [scores[i] for i in indices])
            for bucket, indices in sorted(buckets.items())
        }

    worst = sorted((s for s in scored if s.ref_words >= 3 and (s.wer > 0 or s.error)),
                   key=lambda s: (-s.wer, -s.ref_words))[:worst_n]
    diagnostics = {
        "top_confusions": [{"reference": r, "hypothesis": h, "count": c}
                           for (r, h), c in confusions.most_common(top_confusions)],
        "top_deletions": [{"word": w, "count": c} for w, c in deleted_words.most_common(top_confusions)],
        "top_insertions": [{"word": w, "count": c} for w, c in inserted_words.most_common(top_confusions)],
        "worst_utterances": [
            {"id": s.id, "wer": round(s.wer, 4), "duration": round(s.duration, 2),
             "reference": s.reference, "hypothesis": s.hypothesis} for s in worst],
    }

    meta = {
        "normalizer": normalizer if isinstance(normalizer, str) else getattr(normalizer, "__name__", "custom"),
        "started_at": result.started_at,
        "concurrency": result.config.get("concurrency", 1),
        "include_failed": include_failed,
        "warmup_s": round(result.warmup_s, 3),
        "environment": result.environment,
        "model_config": result.model,
        "dataset_config": result.dataset,
    }

    return ScoreReport(
        model=result.model.get("name", "model"),
        dataset=result.dataset.get("name", "dataset"),
        n_samples=n,
        accuracy=accuracy, speed=speed, robustness=robustness, cost=cost,
        breakdowns=breakdowns, diagnostics=diagnostics, meta=meta,
        utterances=scores,
    )


def _accuracy_metrics(alignments: Sequence[Alignment], raw_alignments: Sequence[Alignment],
                      scores: Sequence[UtteranceScore], bootstrap: int) -> dict[str, Any]:
    total_ref = sum(a.ref_len for a in alignments)
    total_hyp = sum(a.hyp_len for a in alignments)
    total_hits = sum(a.hits for a in alignments)
    subs = sum(a.substitutions for a in alignments)
    dels = sum(a.deletions for a in alignments)
    ins = sum(a.insertions for a in alignments)
    errors = subs + dels + ins

    ref_chars = sum(s.ref_chars for s in scores)
    char_errors = sum(s.char_errors for s in scores)

    ci_low, ci_high = bootstrap_ci(alignments, n_resamples=bootstrap) if bootstrap else (float("nan"),) * 2
    per_utt = [s.wer for s in scores]

    raw_ref = sum(a.ref_len for a in raw_alignments)
    raw_errors = sum(a.errors for a in raw_alignments)

    return {
        # headline
        "wer": _safe_div(errors, total_ref),                 # corpus / micro
        "avg_wer": mean(per_utt),                            # macro, per utterance
        "median_wer": percentile(per_utt, 50),
        "p90_wer": percentile(per_utt, 90),
        "wer_ci95": [ci_low, ci_high],
        "cer": _safe_div(char_errors, ref_chars),
        "cer_macro": mean([s.cer for s in scores]),
        # error composition -- tells you *how* it fails
        "substitution_rate": _safe_div(subs, total_ref),
        "deletion_rate": _safe_div(dels, total_ref),
        "insertion_rate": _safe_div(ins, total_ref),
        "substitutions": subs, "deletions": dels, "insertions": ins,
        "hits": total_hits, "ref_words": total_ref, "hyp_words": total_hyp,
        # jiwer-compatible companions
        "mer": _safe_div(errors, total_hits + errors),
        "wil": 1.0 - _safe_div(total_hits, total_ref) * _safe_div(total_hits, total_hyp)
               if total_ref and total_hyp else float("nan"),
        "wip": _safe_div(total_hits, total_ref) * _safe_div(total_hits, total_hyp)
               if total_ref and total_hyp else float("nan"),
        # utterance level
        "sentence_error_rate": mean([1.0 if s.wer > 0 else 0.0 for s in scores]),
        "utterances_wer_zero": sum(1 for s in scores if s.wer == 0),
        # how much of the score is formatting rather than recognition
        "wer_unnormalized": _safe_div(raw_errors, raw_ref),
        "normalization_gain": _safe_div(raw_errors, raw_ref) - _safe_div(errors, total_ref),
    }


def _speed_metrics(result: RunResult, scores: Sequence[UtteranceScore],
                   all_scores: Sequence[UtteranceScore] | None = None) -> dict[str, Any]:
    all_scores = all_scores if all_scores is not None else scores
    # Wall time covers every attempt, including the failed ones, so throughput
    # RTFx is measured against all the audio that was sent, not just the audio
    # that came back.
    attempted_audio_s = sum(s.duration for s in all_scores)
    audio_s = sum(s.duration for s in scores)
    latencies = [s.latency_s for s in scores if s.latency_s is not None]
    sum_latency = sum(latencies)
    per_utt_rtfx = [s.rtfx for s in scores if s.rtfx and not math.isnan(s.rtfx)]
    ttfbs = [s.ttfb_s for s in scores if s.ttfb_s is not None]
    concurrency = result.config.get("concurrency", 1)

    metrics = {
        "rtfx": _safe_div(attempted_audio_s, result.wall_s),  # throughput
        "rtfx_stream": _safe_div(audio_s, sum_latency),       # single stream
        "rtf": _safe_div(result.wall_s, audio_s),
        "rtfx_mean_utt": mean(per_utt_rtfx),
        "rtfx_median_utt": percentile(per_utt_rtfx, 50),
        "rtfx_p10_utt": percentile(per_utt_rtfx, 10),         # slowest decile
        "audio_seconds": audio_s,
        "attempted_audio_seconds": attempted_audio_s,
        "wall_seconds": result.wall_s,
        "sum_latency_seconds": sum_latency,
        "warmup_seconds": result.warmup_s,
        "concurrency": concurrency,
        "latency_mean_s": mean(latencies),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p90_s": percentile(latencies, 90),
        "latency_p95_s": percentile(latencies, 95),
        "latency_p99_s": percentile(latencies, 99),
        "latency_max_s": max(latencies) if latencies else float("nan"),
        "audio_hours_per_wall_hour": _safe_div(attempted_audio_s, result.wall_s),
        "utterances_per_minute": _safe_div(len(all_scores) * 60.0, result.wall_s),
        "faster_than_realtime_rate": mean([1.0 if (s.rtfx or 0) >= 1 else 0.0 for s in scores]),
    }
    if ttfbs:
        metrics.update({
            "ttfb_mean_s": mean(ttfbs),
            "ttfb_p50_s": percentile(ttfbs, 50),
            "ttfb_p90_s": percentile(ttfbs, 90),
            "ttfb_p95_s": percentile(ttfbs, 95),
        })
    return metrics


def _robustness_metrics(result: RunResult, scores: Sequence[UtteranceScore],
                        alignments: Sequence[Alignment],
                        n_attempted: int | None = None) -> dict[str, Any]:
    n_attempted = n_attempted if n_attempted is not None else len(scores)
    n = len(scores) or 1
    total_errors = sum(a.errors for a in alignments)
    kw_found = sum(s.keyword_found for s in scores)
    kw_total = sum(s.keyword_total for s in scores)
    metrics = {
        "failure_rate": _safe_div(sum(1 for r in result.records if r.error), n_attempted),
        "failures": sum(1 for r in result.records if r.error),
        "n_attempted": n_attempted,
        "empty_hypothesis_rate": sum(1 for s in scores if s.is_empty) / n,
        "runaway_rate": sum(1 for s in scores if s.is_runaway) / n,
        "truncation_rate": sum(1 for s in scores if s.is_truncated) / n,
        "looping_rate": sum(1 for s in scores if s.is_looping) / n,
        "mean_length_ratio": mean([s.length_ratio for s in scores if not math.isnan(s.length_ratio)]),
        # what share of the WER is the model inventing words vs mishearing them
        "insertion_share_of_errors": _safe_div(sum(a.insertions for a in alignments), total_errors),
        "deletion_share_of_errors": _safe_div(sum(a.deletions for a in alignments), total_errors),
        "retry_rate": mean([1.0 if r.attempts > 1 else 0.0 for r in result.records])
                       if result.records else float("nan"),
    }
    if kw_total:
        metrics["keyword_recall"] = kw_found / kw_total
        metrics["keyword_total"] = kw_total
    return metrics


def _cost_metrics(result: RunResult, scores: Sequence[UtteranceScore]) -> dict[str, Any]:
    costs = [r.cost_usd for r in result.records if r.cost_usd is not None]
    audio_hours = sum(s.duration for s in scores) / 3600.0
    in_tokens = [r.input_tokens for r in result.records if r.input_tokens is not None]
    out_tokens = [r.output_tokens for r in result.records if r.output_tokens is not None]
    metrics: dict[str, Any] = {}
    if costs:
        metrics["total_usd"] = sum(costs)
        metrics["usd_per_audio_hour"] = _safe_div(sum(costs), audio_hours)
        metrics["usd_per_utterance"] = mean(costs)
    if in_tokens:
        metrics["input_tokens"] = sum(in_tokens)
    if out_tokens:
        metrics["output_tokens"] = sum(out_tokens)
    return metrics


def _bucket_summary(alignments: Sequence[Alignment],
                    scores: Sequence[UtteranceScore]) -> dict[str, Any]:
    total_ref = sum(a.ref_len for a in alignments)
    errors = sum(a.errors for a in alignments)
    latencies = [s.latency_s for s in scores if s.latency_s is not None]
    audio_s = sum(s.duration for s in scores)
    return {
        "n": len(scores),
        "wer": _safe_div(errors, total_ref),
        "avg_wer": mean([s.wer for s in scores]),
        "audio_seconds": audio_s,
        "rtfx_stream": _safe_div(audio_s, sum(latencies)) if latencies else float("nan"),
        "latency_p90_s": percentile(latencies, 90) if latencies else float("nan"),
    }
