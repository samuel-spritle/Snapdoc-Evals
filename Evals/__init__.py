"""A small, dependency-light harness for benchmarking speech recognition and
audio-native ("voice") LLMs against transcription datasets.

    from Evals import load_dataset, build_model, run, score_run, render_report

    dataset = load_dataset("librispeech_sample")
    model = build_model("whisper-hf:openai/whisper-small.en")
    result = run(model, dataset)
    report = score_run(result, samples=dataset.samples)
    print(render_report(report))
"""

from .audio import get_duration, load_waveform
from .dataset import Dataset, Sample, load_dataset
from .metrics import align, cer, wer
from .models import ASRModel, Transcription, build_model, parse_model_args
from .normalizer import get_normalizer
from .report import render_comparison, render_markdown, render_report
from .runner import Record, RunResult, load_run, run, save_predictions
from .scoring import ScoreReport, score_run

__version__ = "0.1.0"

__all__ = [
    "Dataset", "Sample", "load_dataset", "get_duration", "load_waveform",
    "align", "wer", "cer", "get_normalizer",
    "ASRModel", "Transcription", "build_model", "parse_model_args",
    "Record", "RunResult", "run", "load_run", "save_predictions",
    "ScoreReport", "score_run",
    "render_report", "render_comparison", "render_markdown",
]
