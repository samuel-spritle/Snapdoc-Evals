"""Hugging Face Inference Providers (serverless).

One key, many providers: ``fal-ai``, ``together``, ``replicate``,
``hf-inference`` and the rest are all reachable through
:class:`huggingface_hub.InferenceClient`, which is how you benchmark a model
that has no local checkpoint or whose weights you have not downloaded yet::

    --model hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b \\
    --model-arg provider=fal-ai

Auth falls back to the token cached by ``huggingface-cli login`` when the
environment variable is unset, so a logged-in machine needs no extra setup.

Response shape varies by provider -- ``text`` on some, ``output`` on others,
``chunks`` when timestamps were requested -- so the transcript is pulled from
whichever field carries it rather than assuming one.  Timings here are
end-to-end network latency, so RTFx from this backend measures the service,
not the model in isolation; run it at the concurrency you would actually
deploy.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription


class HFInferenceModel(ASRModel):
    def __init__(self, model_id: str, provider: str = "auto",
                 api_key_env: str = "HF_TOKEN", api_key: str | None = None,
                 timeout: float = 180.0, bill_to: str | None = None,
                 name: str | None = None, **extra: Any):
        self.model_id = model_id
        self.provider = provider
        self.api_key_env = api_key_env
        # Accepted so a key passed inline never lands in **extra, which is
        # serialised into every results file. Prefer the environment variable.
        self._api_key = api_key
        self.timeout = float(timeout)
        self.bill_to = bill_to
        self.extra = extra
        self.name = name or f"{model_id}@{provider}"
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from huggingface_hub import InferenceClient

            kwargs: dict[str, Any] = {"provider": self.provider, "timeout": self.timeout}
            api_key = self._api_key or os.environ.get(self.api_key_env)
            if api_key:
                kwargs["api_key"] = api_key      # else: fall back to the cached login
            if self.bill_to:
                kwargs["bill_to"] = self.bill_to
            self._client = InferenceClient(**kwargs)
        return self._client

    def warmup(self, sample_path: Path | None = None) -> None:
        """First call pays for TLS setup and a cold worker on the provider."""
        if sample_path is not None:
            try:
                self.transcribe(sample_path)
            except Exception as e:
                print(f"[warn] hf-inference warmup failed: {type(e).__name__}: {e}")

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        start = time.perf_counter()
        response = self.client.automatic_speech_recognition(
            str(audio_path), model=self.model_id, **self.extra)
        elapsed = time.perf_counter() - start
        return Transcription(text=_extract_text(response), raw=None,
                             extra={"request_s": elapsed})

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "HFInferenceModel",
                "model_id": self.model_id, "provider": self.provider,
                **({"params": self.extra} if self.extra else {})}


def _extract_text(response: Any) -> str:
    """Pull the transcript out of whatever shape the provider returned."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response.strip()
    if isinstance(response, dict):
        for key in ("text", "output", "transcription", "transcript"):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        chunks = response.get("chunks")
        if chunks:
            return " ".join(str(c.get("text", "")).strip() for c in chunks).strip()
        return ""
    for key in ("text", "output", "transcription", "transcript"):
        value = getattr(response, key, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    chunks = getattr(response, "chunks", None)
    if chunks:
        return " ".join(str(getattr(c, "text", "") or "").strip() for c in chunks).strip()
    return ""
