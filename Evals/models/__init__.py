"""Backend registry.

Backends are addressed by a spec string ``kind[:model_id]`` plus optional
``--model-arg key=value`` pairs, e.g.::

    whisper-hf:openai/whisper-small.en
    faster-whisper:large-v3 --model-arg compute_type=int8
    openai-api:gpt-4o-transcribe
    hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b --model-arg provider=fal-ai
    voice-llm:gpt-4o-audio-preview --model-arg stream=true
    voice-llm:Qwen/Qwen2-Audio-7B-Instruct --model-arg base_url=http://localhost:8000/v1
    dummy:oracle

Imports are lazy so a missing torch or openai install only breaks the backend
that needs it.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .base import ASRModel, Transcription


def _whisper_hf(**kwargs):
    from .whisper_hf import WhisperHFModel
    return WhisperHFModel(**kwargs)


def _faster_whisper(**kwargs):
    from .faster_whisper import FasterWhisperModel
    return FasterWhisperModel(**kwargs)


def _openai_api(**kwargs):
    from .openai_api import OpenAIAPIModel
    return OpenAIAPIModel(**kwargs)


def _hf_inference(**kwargs):
    from .hf_inference import HFInferenceModel
    return HFInferenceModel(**kwargs)


def _voice_llm(**kwargs):
    from .voice_llm import VoiceLLMModel
    return VoiceLLMModel(**kwargs)


def _deepgram(**kwargs):
    from .deepgram import DeepgramModel
    return DeepgramModel(**kwargs)


def _assemblyai(**kwargs):
    from .assemblyai import AssemblyAIModel
    return AssemblyAIModel(**kwargs)


def _dummy(model_id: str | None = None, **kwargs):
    from .dummy import DummyModel
    if model_id:
        kwargs.setdefault("mode", model_id)
    return DummyModel(**kwargs)


def _precomputed(model_id: str | None = None, **kwargs):
    from .precomputed import PrecomputedModel
    if model_id:
        kwargs.setdefault("predictions", model_id)
    return PrecomputedModel(**kwargs)


REGISTRY: dict[str, Callable[..., ASRModel]] = {
    "whisper-hf": _whisper_hf,
    "hf": _whisper_hf,
    "faster-whisper": _faster_whisper,
    "hf-inference": _hf_inference,
    "hf-api": _hf_inference,
    "inference": _hf_inference,
    "openai-api": _openai_api,
    "api": _openai_api,
    "deepgram": _deepgram,
    "assemblyai": _assemblyai,
    "assembly-ai": _assemblyai,
    "voice-llm": _voice_llm,
    "dummy": _dummy,
    "precomputed": _precomputed,
}


def _coerce(value: str) -> Any:
    """Turn a CLI string into the type the backend expects."""
    lowered = value.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if value.startswith(("{", "[")):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def parse_model_args(pairs: list[str] | None) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--model-arg expects key=value, got {pair!r}")
        key, _, value = pair.partition("=")
        args[key.strip()] = _coerce(value.strip())
    return args


def build_model(spec: str, **kwargs: Any) -> ASRModel:
    """Instantiate a backend from ``kind[:model_id]``."""
    kind, _, model_id = spec.partition(":")
    kind = kind.strip().lower()
    if kind not in REGISTRY:
        raise ValueError(f"unknown backend {kind!r}; available: {sorted(REGISTRY)}")
    if model_id:
        kwargs.setdefault("model_id", model_id.strip())
    factory = REGISTRY[kind]
    if kind in ("dummy", "precomputed"):
        return factory(model_id=kwargs.pop("model_id", None), **kwargs)
    return factory(**kwargs)


__all__ = ["ASRModel", "Transcription", "REGISTRY", "build_model",
           "parse_model_args"]
