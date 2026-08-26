from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription


class FasterWhisperModel(ASRModel):
    def __init__(self, model_id: str = "small.en", device: str = "auto",
                 compute_type: str = "default", beam_size: int = 5,
                 language: str | None = None, vad_filter: bool = False,
                 num_workers: int = 1, name: str | None = None, **decode_kwargs: Any):
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self.beam_size = int(beam_size)
        self.language = language
        self.vad_filter = bool(vad_filter)
        self.num_workers = int(num_workers)
        self.decode_kwargs = decode_kwargs
        self.name = name or f"faster-whisper/{model_id}"
        self.supports_concurrency = False
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_id, device=self.device,
                                       compute_type=self.compute_type,
                                       num_workers=self.num_workers)
        return self._model

    def warmup(self, sample_path: Path | None = None) -> None:
        if sample_path is not None:
            self.transcribe(sample_path)

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        segments, _info = self.model.transcribe(
            str(audio_path), beam_size=self.beam_size, language=self.language,
            vad_filter=self.vad_filter, **self.decode_kwargs)
        text = " ".join(seg.text.strip() for seg in segments)
        return Transcription(text=text.strip())

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "FasterWhisperModel", "model_id": self.model_id,
                "device": self.device, "compute_type": self.compute_type,
                "beam_size": self.beam_size}
