"""AssemblyAI hosted transcription (Universal-3 Pro and Universal-3.5 Pro).

One ``kind``, two HTTP flows chosen by model id at construction:

* ``universal-3-5-pro`` (``u3-sync-pro`` / ``u3-pro`` are accepted aliases) is
  served by the Sync API -- a single multipart POST to
  https://sync.assemblyai.com/transcribe returns the transcript immediately.
  Audio must be 80 ms - 120 s and <= 40 MB, and the server enforces a ~30 s
  per-request deadline.

* every other model (``universal-3-pro``, ``universal-2``, ...) uses the async
  pre-recorded flow: upload to /v2/upload, submit the job to /v2/transcript,
  poll GET /v2/transcript/{id} until ``completed``.

The key is read from ``ASSEMBLYAI_API_KEY`` (override with ``api_key_env=``).
The Universal-Pro models are promptable; pass context/vocabulary via
``--model-arg prompt=...`` or ``--model-arg keyterms='["ramipril"]'``.

Example::

    python run_eval.py run --dataset librispeech_sample \
        --model assemblyai:universal-3-5-pro --concurrency 4 \
        --model-arg language_code=en --model-arg price_per_minute=0.0035

    python run_eval.py run --dataset librispeech_sample \
        --model assemblyai:universal-3-pro --concurrency 4 \
        --model-arg language_code=en
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .base import ASRModel, Transcription

_SYNC_URL = "https://sync.assemblyai.com/transcribe"
_ASYNC_BASE_URL = "https://api.assemblyai.com"

# Sync API model routing header: sync is only served for Universal-3.5 Pro
# (with two legacy aliases).
_SYNC_MODELS = {"universal-3-5-pro", "u3-sync-pro", "u3-pro"}

_AUDIO_TYPES = {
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
}


def _audio_type(audio_path: Path) -> str:
    return _AUDIO_TYPES.get(audio_path.suffix.lower(), "application/octet-stream")


class AssemblyAIModel(ASRModel):
    def __init__(self, model_id: str = "universal-3-5-pro",
                 mode: str = "auto",
                 base_url: str | None = None,
                 api_key_env: str = "ASSEMBLYAI_API_KEY",
                 language_code: str | None = None,
                 prompt: str | None = None,
                 keyterms: list[str] | None = None,
                 timestamps: bool = False,
                 poll_interval: float = 1.0,
                 poll_timeout: float = 180.0,
                 timeout: float = 60.0,
                 max_retries: int = 3,
                 price_per_minute: float | None = None,
                 name: str | None = None,
                 **extra: Any):
        if mode not in ("auto", "sync", "async"):
            raise ValueError(f"mode must be auto|sync|async, got {mode!r}")
        self.model_id = model_id
        self.mode = mode
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.language_code = language_code
        self.prompt = prompt
        self.keyterms = list(keyterms) if keyterms else None
        self.timestamps = bool(timestamps)
        self.poll_interval = float(poll_interval)
        self.poll_timeout = float(poll_timeout)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.price_per_minute = price_per_minute
        self.extra = extra
        self.name = name or model_id
        self._session = None

    @property
    def use_sync(self) -> bool:
        if self.mode == "sync":
            return True
        if self.mode == "async":
            return False
        return self.model_id in _SYNC_MODELS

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

    def _async_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"speech_models": [self.model_id]}
        if self.language_code:
            config["language_code"] = self.language_code
        if self.prompt:
            config["prompt"] = self.prompt
        if self.keyterms:
            config["keyterms"] = self.keyterms
        config.update(self.extra)
        return config

    def _sync_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if self.language_code:
            config["language_code"] = self.language_code
        if self.prompt:
            config["prompt"] = self.prompt
        if self.keyterms:
            config["keyterms"] = self.keyterms
        if self.timestamps:
            config["timestamps"] = True
        for key, value in self.extra.items():
            if self._known_sync_key(key):
                config[key] = value
        return config

    @staticmethod
    def _known_sync_key(key: str) -> bool:
        return key in {"sample_rate", "channels", "conversation_context"}

    def _transcribe_sync(self, audio_path: Path) -> Transcription:
        with open(audio_path, "rb") as f:
            audio = f.read()
        headers = {"Authorization": self.api_key,
                   "X-AAI-Model": self.model_id}
        files: list = [("audio", (audio_path.name, audio, _audio_type(audio_path)))]
        config = self._sync_config()
        if config:
            files.append(("config", (None, json.dumps(config), "application/json")))

        start = time.perf_counter()
        response = self.session.post(self._sync_url, headers=headers,
                                     files=files, timeout=self.timeout)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        body = response.json()
        return Transcription(
            text=str(body.get("text", "")).strip(),
            extra={"request_s": elapsed,
                   "confidence": body.get("confidence"),
                   "audio_duration_ms": body.get("audio_duration_ms"),
                   "request_time_ms": body.get("request_time_ms"),
                   "session_id": body.get("session_id")},
        )

    def _submit_with_retry(self, base: str, headers: dict[str, str],
                           audio: bytes):
        """Upload + submit; AssemblyAI transiently returns 400
        "audio_url not found" on fresh uploads, and a re-upload usually fixes
        it, so retry the pair with backoff."""
        for attempt in range(self.max_retries + 1):
            upload = self.session.post(f"{base}/v2/upload", headers=headers,
                                       data=audio, timeout=self.timeout)
            upload.raise_for_status()
            audio_url = upload.json()["upload_url"]

            config = self._async_config()
            config["audio_url"] = audio_url
            submit = self.session.post(f"{base}/v2/transcript", headers=headers,
                                       json=config,
                                       timeout=self.timeout)
            if 200 <= submit.status_code < 300:
                return submit.json()["id"]

            transient = submit.status_code in (429, 500, 502, 503, 504)
            if not transient and "not found" in submit.text.lower():
                transient = True
            if transient and attempt < self.max_retries:
                time.sleep(self.poll_interval * (attempt + 1))
                continue
            submit.raise_for_status()
        raise RuntimeError("unreachable")

    def _transcribe_async(self, audio_path: Path) -> Transcription:
        base = self.base_url or _ASYNC_BASE_URL
        headers = {"Authorization": self.api_key}
        with open(audio_path, "rb") as f:
            audio = f.read()

        start = time.perf_counter()
        transcript_id = self._submit_with_retry(base, headers, audio)

        deadline = start + self.poll_timeout
        while True:
            time.sleep(self.poll_interval)
            poll = self.session.get(f"{base}/v2/transcript/{transcript_id}",
                                    headers=headers, timeout=self.timeout)
            poll.raise_for_status()
            body = poll.json()
            status = body.get("status")
            if status == "completed":
                break
            if status == "error":
                raise RuntimeError(
                    f"AssemblyAI transcription failed: {body.get('error')}")
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"AssemblyAI transcript {transcript_id} not finished "
                    f"after {self.poll_timeout}s")
        elapsed = time.perf_counter() - start

        cost = None
        if self.price_per_minute is not None and body.get("audio_duration"):
            cost = self.price_per_minute * body["audio_duration"] / 60.0
        return Transcription(
            text=str(body.get("text", "")).strip(),
            cost_usd=cost,
            extra={"request_s": elapsed,
                   "confidence": body.get("confidence"),
                   "audio_duration": body.get("audio_duration"),
                   "language_code": body.get("language_code"),
                   "transcript_id": body.get("id")},
        )

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        if self.use_sync:
            return self._transcribe_sync(audio_path)
        return self._transcribe_async(audio_path)

    @property
    def _sync_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return _SYNC_URL

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "AssemblyAIModel",
                "model_id": self.model_id, "mode": self.mode,
                "language_code": self.language_code,
                "prompt": bool(self.prompt)}