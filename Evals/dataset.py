"""Dataset loading.

A dataset is a directory with a JSONL manifest and audio files.  One line per
utterance:

    {"id": "...", "audio": "audio/x.flac", "text": "...", "duration": 3.5,
     "speaker_id": 6930, "keywords": ["buckingham"], "domain": "audiobook"}

Required: an id, a path to audio (``audio`` or ``file``) and a reference
transcript (``text``, ``reference``, ``transcript`` or ``sentence`` -- the
field names used by the common HF speech datasets).  Everything else is
optional; unknown fields are kept in ``extra`` and can be used with
``--group-by`` to slice the results (per speaker, per accent, per domain).

Durations are read from the manifest when present and probed from the audio
header otherwise, then written back with ``cache_durations`` so later runs
start instantly.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .audio import get_duration

_AUDIO_KEYS = ("audio", "file", "path", "audio_filepath", "wav")
_TEXT_KEYS = ("text", "reference", "transcript", "transcription", "sentence", "normalized_text")


@dataclass
class Sample:
    id: str
    audio_path: Path
    reference: str
    duration: float
    keywords: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def group(self, key: str) -> str:
        """Value used for a ``--group-by`` breakdown."""
        if key == "duration_bucket":
            return duration_bucket(self.duration)
        if key in {"id", "duration"}:
            return str(getattr(self, key))
        return str(self.extra.get(key, "unknown"))


def duration_bucket(seconds: float) -> str:
    for limit, label in ((5, "0-5s"), (10, "5-10s"), (20, "10-20s"), (30, "20-30s")):
        if seconds < limit:
            return label
    return "30s+"


@dataclass
class Dataset:
    name: str
    root: Path
    manifest_path: Path
    samples: list[Sample]

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    @property
    def total_audio_seconds(self) -> float:
        return sum(s.duration for s in self.samples)


def _pick(row: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def load_dataset(path: str | Path, *, name: str | None = None, limit: int | None = None,
                 shuffle_seed: int | None = None, max_duration: float | None = None,
                 min_duration: float | None = None, probe_durations: bool = True) -> Dataset:
    """Load a manifest (or a dataset directory containing ``metadata.jsonl``)."""
    p = Path(path)
    if p.is_dir():
        candidates = [p / "metadata.jsonl", p / "manifest.jsonl", p / "test.jsonl"]
        manifest = next((c for c in candidates if c.exists()), None)
        if manifest is None:
            found = sorted(p.glob("*.jsonl"))
            if not found:
                raise FileNotFoundError(f"no .jsonl manifest found in {p}")
            manifest = found[0]
    else:
        manifest = p
    root = manifest.parent

    samples: list[Sample] = []
    with open(manifest, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{manifest}:{lineno}: invalid JSON ({e})") from None

            audio_value = _pick(row, _AUDIO_KEYS)
            if isinstance(audio_value, dict):          # HF-style {"path": ...}
                audio_value = audio_value.get("path")
            if audio_value is None:
                raise ValueError(f"{manifest}:{lineno}: no audio path (looked for {_AUDIO_KEYS})")
            audio_path = Path(audio_value)
            if not audio_path.is_absolute():
                audio_path = root / audio_path

            reference = _pick(row, _TEXT_KEYS)
            if reference is None:
                raise ValueError(f"{manifest}:{lineno}: no reference text (looked for {_TEXT_KEYS})")

            duration = row.get("duration")
            if duration is None and probe_durations:
                duration = get_duration(audio_path)

            extra = {k: v for k, v in row.items()
                     if k not in _AUDIO_KEYS + _TEXT_KEYS + ("id", "duration", "keywords")}
            samples.append(Sample(
                id=str(row.get("id", audio_path.stem)),
                audio_path=audio_path,
                reference=str(reference),
                duration=float(duration or 0.0),
                keywords=list(row.get("keywords") or []),
                extra=extra,
            ))

    if min_duration is not None:
        samples = [s for s in samples if s.duration >= min_duration]
    if max_duration is not None:
        samples = [s for s in samples if s.duration <= max_duration]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(samples)
    if limit is not None:
        samples = samples[:limit]

    return Dataset(name=name or root.name, root=root, manifest_path=manifest, samples=samples)


def cache_durations(dataset: Dataset) -> int:
    """Write probed durations back into the manifest. Returns rows updated."""
    rows: list[dict] = []
    updated = 0
    by_id = {s.id: s for s in dataset.samples}
    with open(dataset.manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("id", ""))
            if "duration" not in row and sample_id in by_id:
                row["duration"] = round(by_id[sample_id].duration, 3)
                updated += 1
            rows.append(row)
    if updated:
        with open(dataset.manifest_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return updated
