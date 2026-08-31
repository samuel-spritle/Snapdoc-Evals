"""NVIDIA Nemotron 3.5 ASR (streaming FastConformer-RNNT), run locally.

A 0.6B cache-aware streaming model. It is prompt-conditioned on the target
language, and -- unlike Whisper -- that prompt goes through the *processor*,
not through ``generate``, so the generic transformers-pipeline backend cannot
express it: the pipeline silently uses language prompt index 0. This backend
passes it properly, so ``language="auto"`` (detect and emit an ``<xx-XX>``
tag) and an explicit locale are both reachable.

    --model nemotron:nvidia/nemotron-3.5-asr-streaming-0.6b
    --model-arg language=auto          # detect instead of assuming en-US

Requires transformers >= 5.13, which is where ``Nemotron3_5Asr`` landed.

Note this benchmarks the model in offline mode: the whole utterance is fed at
once. The checkpoint's reason for existing is cache-aware *streaming* at a
chosen chunk size, and that configuration trades accuracy for latency. Numbers
here are therefore its accuracy ceiling, not what a live stream at
``att_context_size=[56,13]`` would give you.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..audio import load_waveform
from .base import ASRModel, Transcription

DEFAULT_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"


class NemotronASRModel(ASRModel):
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda:0",
                 dtype: str = "bfloat16", language: str = "en-US",
                 keep_language_tag: bool = False, revision: str | None = None,
                 name: str | None = None, **kwargs: Any):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.language = language
        # In language="auto" the model appends an <xx-XX> tag after the final
        # punctuation. It is a special token, so decoding strips it unless you
        # actually want the language label -- keeping it would otherwise score
        # as an inserted word.
        self.keep_language_tag = bool(keep_language_tag)
        self.revision = revision
        self.name = name or model_id
        self.extra = kwargs
        self._model = None
        self._processor = None
        self.supports_concurrency = False   # one GPU, one forward pass

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self._model = AutoModelForRNNT.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype),
            device_map=self.device, revision=self.revision)
        self._model.eval()

    def warmup(self, sample_path: Path | None = None) -> None:
        if self._model is None:
            self._load()
        if sample_path is not None:
            self.transcribe(sample_path)

    @property
    def sampling_rate(self) -> int:
        return int(self._processor.feature_extractor.sampling_rate)

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        import torch

        if self._model is None:
            self._load()
        audio = load_waveform(audio_path, sample_rate=self.sampling_rate)

        inputs = self._processor(audio, sampling_rate=self.sampling_rate,
                                 language=self.language, return_tensors="pt")
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        start = time.perf_counter()
        with torch.inference_mode():
            output = self._model.generate(**inputs, return_dict_in_generate=True, **self.extra)
        compute_s = time.perf_counter() - start

        text = self._processor.decode(output.sequences,
                                      skip_special_tokens=not self.keep_language_tag)
        if isinstance(text, (list, tuple)):
            text = text[0] if text else ""
        return Transcription(text=str(text).strip(), extra={"compute_s": compute_s})

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = self._processor = None
            try:
                import gc

                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "NemotronASRModel", "model_id": self.model_id,
                "device": self.device, "dtype": self.dtype, "language": self.language,
                "keep_language_tag": self.keep_language_tag, "mode": "offline",
                "revision": self.revision}
