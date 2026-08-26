from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..audio import load_waveform
from .base import ASRModel, Transcription


class WhisperHFModel(ASRModel):
    def __init__(self, model_id: str = "openai/whisper-small.en", device: str | None = None,
                 dtype: str = "auto", batch_size: int = 1, language: str | None = None,
                 task: str = "transcribe", chunk_length_s: float | None = None,
                 attn_implementation: str | None = None, name: str | None = None,
                 **generate_kwargs: Any):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.batch_size = int(batch_size)
        self.language = language
        self.task = task
        self.chunk_length_s = chunk_length_s
        self.attn_implementation = attn_implementation
        self.generate_kwargs = generate_kwargs
        self.name = name or model_id
        self._pipe = None
        # A GPU forward pass is not thread safe in a useful way here: parallel
        # python threads would serialise on the GIL and distort RTFx.
        self.supports_concurrency = False

    def _build(self):
        import torch
        from transformers import pipeline

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.dtype == "auto":
            torch_dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        else:
            torch_dtype = getattr(torch, self.dtype)

        kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        pipe_kwargs: dict[str, Any] = {}
        if self.chunk_length_s:
            pipe_kwargs["chunk_length_s"] = self.chunk_length_s

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            device=self.device,
            model_kwargs=kwargs,
            **pipe_kwargs,
        )
        return self._pipe

    @property
    def pipe(self):
        return self._pipe if self._pipe is not None else self._build()

    def warmup(self, sample_path: Path | None = None) -> None:
        import numpy as np

        pipe = self.pipe
        audio = (load_waveform(sample_path) if sample_path
                 else np.zeros(16_000, dtype="float32"))
        pipe({"array": audio[: 16_000 * 5], "sampling_rate": 16_000},
             generate_kwargs=self._gen_kwargs())

    def _gen_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self.generate_kwargs)
        if self.language:
            kwargs["language"] = self.language
            kwargs["task"] = self.task
        return kwargs

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        audio = load_waveform(audio_path)
        start = time.perf_counter()
        out = self.pipe({"array": audio, "sampling_rate": 16_000},
                        generate_kwargs=self._gen_kwargs())
        compute_s = time.perf_counter() - start
        text = out["text"] if isinstance(out, dict) else str(out)
        return Transcription(text=text.strip(), raw=out,
                             extra={"compute_s": compute_s})

    def close(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            try:
                import torch, gc
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "WhisperHFModel", "model_id": self.model_id,
                "device": self.device, "dtype": self.dtype,
                "batch_size": self.batch_size, "language": self.language}
