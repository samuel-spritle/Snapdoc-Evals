"""Higgs Audio v3 STT (bosonai/higgs-audio-v3-stt).

A Whisper-Large-v3 encoder bolted to a Qwen3-1.7B decoder (2.68B params) with
a custom architecture, so it loads with ``trust_remote_code=True`` and cannot
go through the standard ASR pipeline.

The repo ships its own ``transcribe.py`` -- prompt construction, audio
collation, thinking-block stripping and the deterministic repetition/loop
post-processing -- and describes it as the exact pipeline behind its Open ASR
Leaderboard entry. This backend loads that file straight out of the model
snapshot and calls it, rather than reimplementing the preprocessing here:
a reimplementation that drifts by one token turns a model comparison into a
comparison of our two harnesses. The upstream module notes that mis-padding
alone moves LibriSpeech WER from 2% to 14%, which is the size of mistake
worth not making.

Note the model emits lowercase, unpunctuated text by design (its prompt asks
for it), so ``wer_unnormalized`` will look unusually close to ``wer`` -- there
is no casing or punctuation for normalisation to strip.

    --model higgs:bosonai/higgs-audio-v3-stt
    --model higgs --model-arg enable_thinking=false   # faster, slightly worse

Needs ``transformers>=4.51`` and a GPU with ~8GB free for bfloat16.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

from ..audio import load_waveform
from .base import ASRModel, Transcription

DEFAULT_MODEL_ID = "bosonai/higgs-audio-v3-stt"


class HiggsAudioModel(ASRModel):
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda:0",
                 dtype: str = "bfloat16", enable_thinking: bool = True,
                 max_new_tokens: int = 1024, prompt: str | None = None,
                 attn_implementation: str = "eager", revision: str | None = None,
                 name: str | None = None, **kwargs: Any):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.enable_thinking = bool(enable_thinking)
        self.max_new_tokens = int(max_new_tokens)
        self.prompt = prompt
        self.attn_implementation = attn_implementation
        self.revision = revision
        self.name = name or model_id
        self.extra = kwargs
        self._model = None
        self._tokenizer = None
        self._transcribe = None
        # One GPU, one forward pass at a time: threads would serialise on the
        # GIL and make the RTFx numbers a lie.
        self.supports_concurrency = False

    # -- loading -----------------------------------------------------------

    def _load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        snapshot = Path(snapshot_download(self.model_id, revision=self.revision))
        self._transcribe = _load_bundled_transcribe(snapshot)

        self._model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=getattr(torch, self.dtype),
            trust_remote_code=True,
            attn_implementation=self.attn_implementation,
            device_map=self.device,
            revision=self.revision,
        )
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        # The remote code reads these off the model object during generation.
        self._model.audio_out_bos_token_id = self._tokenizer.convert_tokens_to_ids("<|audio_out_bos|>")
        self._model.audio_eos_token_id = self._tokenizer.convert_tokens_to_ids("<|audio_eos|>")

        # The custom generate() reads and writes GenerationConfig.generation_kwargs,
        # a wild-card dict that older transformers initialised to {} and current
        # versions dropped. The model only ever .get()s from it (with defaults)
        # and writes the audio BOS id into it, so an empty dict restores exactly
        # the behaviour the code was written against.
        config = self._model.generation_config
        if not hasattr(config, "generation_kwargs"):
            config.generation_kwargs = {}

    def warmup(self, sample_path: Path | None = None) -> None:
        """Load weights and run one generation.

        Loading 2.68B params and building CUDA kernels costs far more than any
        single utterance; counting it would make the model look several times
        slower than it is.
        """
        if self._model is None:
            self._load()
        if sample_path is not None:
            self.transcribe(sample_path)

    # -- inference ---------------------------------------------------------

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription:
        if self._model is None:
            self._load()
        audio = load_waveform(audio_path, sample_rate=16_000)
        kwargs: dict[str, Any] = {
            "sample_rate": 16_000,
            "enable_thinking": self.enable_thinking,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.prompt:
            kwargs["user_prompt"] = self.prompt

        start = time.perf_counter()
        text = self._transcribe.transcribe(self._model, self._tokenizer, audio, **kwargs)
        compute_s = time.perf_counter() - start
        return Transcription(text=(text or "").strip(), extra={"compute_s": compute_s})

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._tokenizer = None
            try:
                import gc

                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": "HiggsAudioModel", "model_id": self.model_id,
                "device": self.device, "dtype": self.dtype,
                "enable_thinking": self.enable_thinking,
                "max_new_tokens": self.max_new_tokens,
                "attn_implementation": self.attn_implementation,
                "revision": self.revision, "prompt": self.prompt}


def _load_bundled_transcribe(snapshot: Path):
    """Import ``transcribe.py`` from the model snapshot.

    It does a relative import of its sibling ``higgs_audio_collator``, so the
    snapshot directory goes on ``sys.path`` and the module is registered under
    a package-free name before execution.
    """
    path = snapshot / "transcribe.py"
    if not path.exists():
        raise RuntimeError(
            f"{path} not found -- this backend expects the model repo to bundle "
            f"transcribe.py (it did as of the June 2026 checkpoint)"
        )
    if str(snapshot) not in sys.path:
        sys.path.insert(0, str(snapshot))
    spec = importlib.util.spec_from_file_location("higgs_transcribe", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["higgs_transcribe"] = module
    spec.loader.exec_module(module)
    return module
