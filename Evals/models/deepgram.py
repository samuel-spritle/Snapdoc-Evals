"""Deepgram hosted transcription (speech-to-text API).

Pre-recorded transcription through the Deepgram Listen endpoint::

    POST https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true
    Authorization: Token $DEEPGRAM_API_KEY
    <raw audio bytes>

The key comes from ``DEEPGRAM_API_KEY`` (override with ``api_key_env=``).
Common knobs are explicit ``--model-arg`` options; anything else you want as
a query parameter can be dropped in with ``--model-arg some_param=value``.

Example::

    python run_eval.py run --dataset librispeech_sample \\
        --model deepgram:nova-3 --concurrency 4 \\
        --model-arg smart_format=true --model-arg language=en \\
        --model-arg price_per_minute=0.00075
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_BASE_URL = "https://api.deepgram.com/v1/listen"

# Content types Deepgram understands, keyed by file extension.
_CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".mpc": "audio/x-musepack",
    ".amr": "audio/amr",
}


def _content_type(audio_path: Path) -> str:
    return _CONTENT_TYPES.get(audio_path.suffix.lower(), "application/octet-stream")


class DeepgramModel(ASRModel):
    def __init__(self, model_id: str = "nova-3",
                 base_url: str = _DEFAULT_BASE_URL,
                 api_key_env: str = "DEEPGRAM_API_KEY",
                 language: str | None = None,
                 smart_format: bool | None = None,
                 punctuate: bool | None = None,
                 detect_language: bool = False,
                 diarize: bool = False,
                 keywords: list[str] | None = None,
                 timeout: float = 300.0,
                 max_retries: int = 3,
                 price_per_minute: float | None = None,
                 name: str | None = None,
                 **extra: Any):
        self.model_id = model_id
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.language = language
        self.smart_format = smart_format
        self.punctuate = punctuate
        self.detect_language = bool(detect_language)
        self.diarize = bool(diarize)
        self.keywords = list(keywords) if keywords else None
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.price_per_minute = price_per_minute
        self.extra = extra
        self.name = name or model_id
        self._session = None

    @property
    def api_key(self) -> str:
        key = getattr(self, "_api_key", None)
        if key is None:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.api_key_env} is not set")
            self._api_key = key
        return self._api_key

    @property
    def session(self):
        if self._session is None:
            import requests
            from urllib3.util.retry import Retry

            retry = Retry(total=self.max_retries, backoff_factor=0.5,
                          status_forcelist=(429, 500, 502, 503, 504))
            adapter = requests.adapters.HTTPAdapter(max_retries=retry)
            session = requests.Session()
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            self._session = session
        return self._session

    def _params(self) -> dict[str, str]:
        params = {"model": self.model_id}
        if self.language:
            params["language"] = self.language
        if self.smart_format is not None:
            params["smart_format"] = str(self.smart_format).lower()
        if self.punctuate is not None:
            params["punctuate"] = str(self.punctuate).lower()
        if self.detect_language:
            params["detect_language"] = "true"
        if self.diarize:
            params["diarize"] = "true"
        if self.keywords:
            params["keywords"] = ",".join(self.keywords)
        for key, value in self.extra.items():
            if isinstance(value, bool):
                value = str(value).lower()
            params[str(key)] = str(value)
        return params

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        with open(audio_path, "rb") as f:
            audio = f.read()
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": _content_type(audio_path),
        }
        start = time.perf_counter()
        response = self.session.post(self.base_url, params=self._params(),
                                     data=audio, headers=headers,
                                     timeout=self.timeout)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        body = response.json()

        channels = body.get("results", {}).get("channels", [])
        alternative = channels[0]["alternatives"][0] if channels else {}
        text = alternative.get("transcript", "")
        confidence = alternative.get("confidence")
        metadata = body.get("metadata", {})

        cost = None
        if self.price_per_minute is not None:
            duration = float(getattr(sample, "duration", 0.0))
            cost = self.price_per_minute * duration / 60.0
        return Transcription(
            text=str(text).strip(),
            cost_usd=cost,
            extra={"request_s": elapsed,
                   "confidence": confidence,
                   "audio_seconds": metadata.get("duration"),
                   "model_used": metadata.get("model_info", {})
                               .get(self.model_id, {}).get("name")},
        )

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "DeepgramModel",
                "model_id": self.model_id, "base_url": self.base_url,
                "language": self.language, "smart_format": self.smart_format,
                "diarize": self.diarize}