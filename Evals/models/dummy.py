"""Reference backends used to exercise the harness itself.

``oracle`` returns the ground truth (WER must be 0), ``noisy`` corrupts it at
a known rate (WER should land near that rate), ``empty`` returns nothing (WER
1.0).  Together they are how the test-suite proves the scoring code is right
without touching a real model, and how you sanity-check a new dataset before
spending GPU hours on it.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription


class DummyModel(ASRModel):
    def __init__(self, mode: str = "oracle", error_rate: float = 0.1,
                 seed: int = 0, delay: float = 0.0, rtf: float = 0.0,
                 name: str | None = None):
        self.mode = mode
        self.error_rate = float(error_rate)
        self.delay = float(delay)          # fixed per-utterance latency
        self.rtf = float(rtf)              # latency proportional to audio length
        self.rng = random.Random(seed)
        self.name = name or f"dummy-{mode}"

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        reference = getattr(sample, "reference", "")
        duration = float(getattr(sample, "duration", 0.0))
        if self.delay or self.rtf:
            time.sleep(self.delay + self.rtf * duration)

        if self.mode == "oracle":
            text = reference
        elif self.mode == "empty":
            text = ""
        elif self.mode == "noisy":
            text = self._corrupt(reference)
        elif self.mode == "hallucinate":
            text = reference + " " + " ".join(["thank you for watching"] * 3)
        else:
            raise ValueError(f"unknown dummy mode {self.mode!r}")
        return Transcription(text=text, ttfb_s=self.delay or None)

    def _corrupt(self, reference: str) -> str:
        words = reference.split()
        out: list[str] = []
        for word in words:
            roll = self.rng.random()
            if roll < self.error_rate / 3:
                out.append("zzz")                    # substitution
            elif roll < 2 * self.error_rate / 3:
                pass                                 # deletion
            elif roll < self.error_rate:
                out.extend([word, "zzz"])            # insertion
            else:
                out.append(word)
        return " ".join(out)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "DummyModel", "mode": self.mode,
                "error_rate": self.error_rate}
