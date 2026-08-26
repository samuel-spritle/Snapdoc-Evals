"""Execution: run a backend over a dataset and record what happened.

The runner only produces raw observations -- hypothesis text, wall-clock
timings, failures.  Scoring is a separate pass over those observations
(:mod:`Evals.scoring`) so that changing the normaliser, adding a metric or
fixing a scoring bug never requires re-running the model.  Runs are therefore
cheap to re-score and expensive to repeat, which is the right way round.

Timing rules, because RTFx is easy to fake:

* warmup is run first and discarded -- model load, CUDA autotune, TLS setup;
* ``latency_s`` is measured per utterance around the backend call only;
* ``wall_s`` is measured across the whole run, so it includes the queueing
  that concurrency introduces;
* failed utterances are recorded, never silently dropped.
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import os
import platform
import socket
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .dataset import Dataset, Sample
from .models.base import ASRModel, Transcription


@dataclass
class Record:
    """One utterance, as observed. No scores here -- see scoring.py."""

    id: str
    duration: float
    reference: str
    hypothesis: str = ""
    latency_s: float | None = None
    ttfb_s: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    attempts: int = 1
    error: str | None = None
    keywords: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class RunResult:
    model: dict[str, Any]
    dataset: dict[str, Any]
    config: dict[str, Any]
    environment: dict[str, Any]
    records: list[Record]
    wall_s: float
    warmup_s: float
    started_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "config": self.config,
            "environment": self.environment,
            "wall_s": self.wall_s,
            "warmup_s": self.warmup_s,
            "started_at": self.started_at,
            "records": [asdict(r) for r in self.records],
        }


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = torch.cuda.device_count()
    except Exception:
        pass
    return env


def _as_transcription(result: Transcription | str) -> Transcription:
    return result if isinstance(result, Transcription) else Transcription(text=str(result))


def run(model: ASRModel, dataset: Dataset, *, concurrency: int = 1,
        warmup: bool = True, max_retries: int = 1, retry_backoff: float = 2.0,
        request_delay: float = 0.0,
        progress: Callable[[int, int, Record], None] | None = None,
        config_extra: dict[str, Any] | None = None) -> RunResult:
    """Transcribe every sample and return the raw observations.

    ``request_delay`` paces sequential requests. Hosted providers often reject
    a burst that they would happily serve spread out, and a run that trips a
    rate limit measures the quota, not the model. The delay sits between
    requests and is excluded from per-utterance latency, but it does land in
    the wall clock, so throughput RTFx stays honest about what the run cost.
    """
    if concurrency > 1 and not getattr(model, "supports_concurrency", True):
        concurrency = 1  # local GPU backends serialise anyway; keep RTFx honest

    warmup_s = 0.0
    if warmup and dataset.samples:
        start = time.perf_counter()
        try:
            model.warmup(dataset.samples[0].audio_path)
        except NotImplementedError:
            pass
        except Exception as e:                     # a failed warmup is not fatal
            print(f"[warn] warmup failed: {e}")
        warmup_s = time.perf_counter() - start

    def transcribe_one(sample: Sample) -> Record:
        record = Record(id=sample.id, duration=sample.duration,
                        reference=sample.reference, keywords=list(sample.keywords))
        for attempt in range(1, max_retries + 1):
            record.attempts = attempt
            start = time.perf_counter()
            try:
                out = _as_transcription(model.transcribe(sample.audio_path, sample))
                record.latency_s = time.perf_counter() - start
                record.hypothesis = out.text or ""
                record.ttfb_s = out.ttfb_s
                record.cost_usd = out.cost_usd
                record.input_tokens = out.input_tokens
                record.output_tokens = out.output_tokens
                record.extra = dict(out.extra)
                record.error = None
                # A backend that replays recorded timings overrides ours.
                if "replay_latency_s" in record.extra:
                    record.latency_s = float(record.extra["replay_latency_s"])
                return record
            except Exception as e:
                record.latency_s = time.perf_counter() - start
                record.error = f"{type(e).__name__}: {e}"
                record.extra["traceback"] = traceback.format_exc(limit=3)
                if attempt < max_retries:
                    time.sleep(retry_backoff ** (attempt - 1))
        return record

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records: list[Record] = []
    total = len(dataset.samples)
    wall_start = time.perf_counter()

    if concurrency <= 1:
        for i, sample in enumerate(dataset.samples, 1):
            if request_delay and i > 1:
                time.sleep(request_delay)
            record = transcribe_one(sample)
            records.append(record)
            if progress:
                progress(i, total, record)
    else:
        with futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            pending = {pool.submit(transcribe_one, s): s for s in dataset.samples}
            done = 0
            for future in futures.as_completed(pending):
                record = future.result()
                records.append(record)
                done += 1
                if progress:
                    progress(done, total, record)
        order = {s.id: i for i, s in enumerate(dataset.samples)}
        records.sort(key=lambda r: order.get(r.id, 0))

    wall_s = time.perf_counter() - wall_start

    return RunResult(
        model=model.describe(),
        dataset={"name": dataset.name, "manifest": str(dataset.manifest_path),
                 "n_samples": total, "audio_seconds": dataset.total_audio_seconds},
        config={"concurrency": concurrency, "warmup": warmup,
                "max_retries": max_retries, "request_delay": request_delay,
                **(config_extra or {})},
        environment=_environment(),
        records=records,
        wall_s=wall_s,
        warmup_s=warmup_s,
        started_at=started_at,
    )


def save_predictions(result: RunResult, path: str | Path) -> Path:
    """Write predictions as JSONL -- replayable with the precomputed backend."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for record in result.records:
            f.write(json.dumps({
                "id": record.id, "text": record.hypothesis,
                "reference": record.reference, "duration": record.duration,
                "latency_s": record.latency_s, "ttfb_s": record.ttfb_s,
                "cost_usd": record.cost_usd, "error": record.error,
            }, ensure_ascii=False) + "\n")
    return p


def load_run(path: str | Path) -> RunResult:
    """Re-load a saved run so it can be re-scored without re-running."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = [Record(**{k: v for k, v in row.items() if k in Record.__annotations__})
               for row in data["records"]]
    return RunResult(model=data["model"], dataset=data["dataset"], config=data["config"],
                     environment=data.get("environment", {}), records=records,
                     wall_s=data["wall_s"], warmup_s=data.get("warmup_s", 0.0),
                     started_at=data.get("started_at", ""))


def merge_runs(new: RunResult, previous: Sequence[RunResult]) -> RunResult:
    """Fold successful records from earlier runs into a fresh one.

    Retrying only the utterances a provider rejected is cheaper than paying
    for the whole dataset again, but the merged result has to stay honest: the
    wall clock is the sum across every run that contributed, so throughput
    RTFx still reflects what the transcripts actually cost to obtain.
    """
    by_id: dict[str, Record] = {}
    for result in list(previous) + [new]:
        for record in result.records:
            existing = by_id.get(record.id)
            # A success always beats a failure; otherwise the newest wins.
            if existing is None or existing.error is not None or record.error is None:
                by_id[record.id] = record

    order = {r.id: i for i, r in enumerate(new.records)}
    for result in previous:
        for record in result.records:
            order.setdefault(record.id, len(order))
    records = sorted(by_id.values(), key=lambda r: order.get(r.id, 0))

    wall_s = new.wall_s + sum(r.wall_s for r in previous)
    return RunResult(
        model=new.model, dataset=new.dataset,
        config={**new.config, "merged_runs": len(previous) + 1},
        environment=new.environment, records=records, wall_s=wall_s,
        warmup_s=new.warmup_s, started_at=new.started_at,
    )
