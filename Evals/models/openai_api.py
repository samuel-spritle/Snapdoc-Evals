"""Hosted / OpenAI-compatible speech endpoints.

Covers the OpenAI transcription models, and -- because ``base_url`` is
configurable -- any server that speaks the same protocol: vLLM, Groq,
Fireworks, a local whisper.cpp server, your own gateway.  Set ``api_key_env``
to read the key from a different variable per provider.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription

# USD per audio minute; used only to report cost per audio hour. Override with
# --model-arg price_per_minute=... when your contract differs.
_DEFAULT_PRICES = {
    "whisper-1": 0.006,
    "gpt-4o-transcribe": 0.006,
    "gpt-4o-mini-transcribe": 0.003,
}


class OpenAIAPIModel(ASRModel):
    def __init__(self, model_id: str = "whisper-1", base_url: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY", language: str | None = None,
                 prompt: str | None = None, temperature: float = 0.0,
                 response_format: str = "text", timeout: float = 120.0,
                 max_retries: int = 3, price_per_minute: float | None = None,
                 name: str | None = None, **extra: Any):
        self.model_id = model_id
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.language = language
        self.prompt = prompt
        self.temperature = float(temperature)
        self.response_format = response_format
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.price_per_minute = (price_per_minute if price_per_minute is not None
                                 else _DEFAULT_PRICES.get(model_id))
        self.extra = extra
        self.name = name or model_id
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = os.environ.get(self.api_key_env)
            if not api_key and not self.base_url:
                raise RuntimeError(f"{self.api_key_env} is not set")
            self._client = OpenAI(api_key=api_key or "not-needed",
                                  base_url=self.base_url,
                                  timeout=self.timeout,
                                  max_retries=self.max_retries)
        return self._client

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "response_format": self.response_format,
            "temperature": self.temperature,
        }
        if self.language:
            kwargs["language"] = self.language
        if self.prompt:
            kwargs["prompt"] = self.prompt
        kwargs.update(self.extra)

        with open(audio_path, "rb") as f:
            start = time.perf_counter()
            response = self.client.audio.transcriptions.create(file=f, **kwargs)
            elapsed = time.perf_counter() - start

        text = response if isinstance(response, str) else getattr(response, "text", str(response))
        cost = None
        if self.price_per_minute is not None:
            duration = float(getattr(sample, "duration", 0.0))
            cost = self.price_per_minute * duration / 60.0
        return Transcription(text=str(text).strip(), cost_usd=cost,
                             extra={"request_s": elapsed})

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "OpenAIAPIModel", "model_id": self.model_id,
                "base_url": self.base_url, "language": self.language,
                "temperature": self.temperature}
