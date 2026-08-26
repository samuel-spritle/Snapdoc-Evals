
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription


class PrecomputedModel(ASRModel):
    def __init__(self, predictions: str | Path, name: str | None = None,
                 text_key: str = "text", id_key: str = "id"):
        self.path = Path(predictions)
        self.name = name or f"precomputed/{self.path.stem}"
        self.rows: dict[str, dict[str, Any]] = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.rows[str(row[id_key])] = row
        self.text_key = text_key

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        sample_id = str(getattr(sample, "id", Path(audio_path).stem))
        row = self.rows.get(sample_id)
        if row is None:
            raise KeyError(f"no prediction for sample {sample_id!r} in {self.path}")
        latency = row.get("latency_s")
        if latency:                 # replay the recorded latency for the timing report
            time.sleep(0)           # no real sleep: the runner reads extra["latency_s"]
        return Transcription(text=str(row.get(self.text_key, "")),
                             ttfb_s=row.get("ttfb_s"),
                             cost_usd=row.get("cost_usd"),
                             extra={"replay_latency_s": latency} if latency else {})

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "PrecomputedModel", "predictions": str(self.path)}
