"""The contract every system under test implements.

Plugging in a new model -- a local checkpoint, a hosted API, a voice LLM
behind your own gateway -- means subclassing :class:`ASRModel` and returning
text.  The harness handles timing, retries, scoring and reporting, so the
backend stays a thin adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Transcription:
    """What a backend returns for one utterance.

    Only ``text`` is required.  The optional fields feed extra report columns
    when the backend can supply them: ``ttfb_s`` for streaming backends (time
    to first token, the number that decides whether a voice agent feels
    responsive), ``cost_usd``/token counts for hosted APIs.
    """

    text: str
    ttfb_s: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


class ASRModel:
    """Base class for systems under test."""

    #: Shown in reports; set by subclasses or via ``self.name = ...``.
    name: str = "unnamed-model"
    #: Advertised so the report can say whether RTFx was measured concurrently.
    supports_concurrency: bool = True

    def warmup(self, sample_path: Path | None = None) -> None:
        """Run once before timing starts.

        The first call to a model pays for weight loading, CUDA kernel
        autotuning or a TLS handshake.  Counting that in RTFx makes a fast
        model look slow, so the runner calls this first and discards it.
        """

    def transcribe(self, audio_path: Path, sample: Any = None) -> Transcription | str:
        raise NotImplementedError

    def close(self) -> None:
        """Release resources (GPU memory, HTTP sessions)."""

    def __enter__(self) -> "ASRModel":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def describe(self) -> dict[str, Any]:
        """Metadata recorded in the results file for reproducibility."""
        return {"name": self.name, "class": type(self).__name__}
