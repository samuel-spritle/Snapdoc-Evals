from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription

DEFAULT_SYSTEM_PROMPT = (
    "You are a speech transcription engine. Transcribe the audio verbatim. "
    "Output only the transcript text: no preamble, no explanation, no quotes, "
    "no timestamps, no speaker labels, and no commentary. If the audio is "
    "silent or unintelligible, output nothing."
)

_PREAMBLE = re.compile(
    r"^\s*(sure[,!.]?\s*)?(here('s| is)( the)?\s*)?"
    r"(transcript|transcription|the audio says|audio)\s*[:\-]\s*",
    re.IGNORECASE,
)
_WRAPPING_QUOTES = re.compile(r'^["“\'](.*)["”\']$', re.DOTALL)

_MIME = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".ogg": "ogg",
         ".m4a": "m4a", ".webm": "webm", ".opus": "opus"}


class VoiceLLMModel(ASRModel):
    def __init__(self, model_id: str = "gpt-4o-audio-preview", base_url: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY",
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 user_prompt: str = "Transcribe this audio verbatim.",
                 temperature: float = 0.0, max_tokens: int = 1024,
                 audio_format: str | None = None, stream: bool = True,
                 strip_preamble: bool = True, timeout: float = 180.0,
                 max_retries: int = 3, input_price_per_million: float | None = None,
                 output_price_per_million: float | None = None,
                 name: str | None = None, **extra: Any):
        self.model_id = model_id
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.audio_format = audio_format
        self.stream = bool(stream)
        self.strip_preamble = bool(strip_preamble)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.input_price = input_price_per_million
        self.output_price = output_price_per_million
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
            self._client = OpenAI(api_key=api_key or "not-needed", base_url=self.base_url,
                                  timeout=self.timeout, max_retries=self.max_retries)
        return self._client

    def _encode(self, audio_path: Path) -> tuple[str, str]:
        fmt = self.audio_format or _MIME.get(audio_path.suffix.lower())
        if fmt is None:
            raise ValueError(
                f"unknown audio format for {audio_path.name}; pass "
                f"--model-arg audio_format=wav (and convert the file if needed)"
            )
        data = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        return data, fmt

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        data, fmt = self._encode(Path(audio_path))
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": self.user_prompt},
                {"type": "input_audio", "input_audio": {"data": data, "format": fmt}},
            ]},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model_id, "messages": messages,
            "temperature": self.temperature, "max_tokens": self.max_tokens,
        }
        kwargs.update(self.extra)

        ttfb: float | None = None
        usage = None
        start = time.perf_counter()
        if self.stream:
            chunks: list[str] = []
            stream = self.client.chat.completions.create(
                stream=True, stream_options={"include_usage": True}, **kwargs)
            for event in stream:
                if getattr(event, "usage", None):
                    usage = event.usage
                for choice in event.choices or []:
                    piece = getattr(choice.delta, "content", None)
                    if piece:
                        if ttfb is None:
                            ttfb = time.perf_counter() - start
                        chunks.append(piece)
            text = "".join(chunks)
        else:
            response = self.client.chat.completions.create(**kwargs)
            message = response.choices[0].message
            text = message.content or ""
            if not text and getattr(message, "audio", None) is not None:
                text = getattr(message.audio, "transcript", "") or ""
            usage = getattr(response, "usage", None)

        text = self._clean(text)
        in_tok = getattr(usage, "prompt_tokens", None)
        out_tok = getattr(usage, "completion_tokens", None)
        cost = None
        if self.input_price is not None and in_tok is not None:
            cost = in_tok / 1e6 * self.input_price
            if self.output_price is not None and out_tok is not None:
                cost += out_tok / 1e6 * self.output_price
        return Transcription(text=text, ttfb_s=ttfb, cost_usd=cost,
                             input_tokens=in_tok, output_tokens=out_tok)

    def _clean(self, text: str) -> str:
        text = (text or "").strip()
        if self.strip_preamble:
            text = _PREAMBLE.sub("", text).strip()
            match = _WRAPPING_QUOTES.match(text)
            if match:
                text = match.group(1).strip()
        return text

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "VoiceLLMModel", "model_id": self.model_id,
                "base_url": self.base_url, "stream": self.stream,
                "temperature": self.temperature, "system_prompt": self.system_prompt}
