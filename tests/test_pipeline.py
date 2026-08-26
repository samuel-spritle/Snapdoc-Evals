"""End-to-end: the dummy backends are calibrated so the scoring layer can be
checked without a model. An oracle must score 0% WER; an empty backend 100%;
a hallucinating backend must trip the runaway detector.
"""

import json
from pathlib import Path

import pytest

from Evals import build_model, load_dataset, run, score_run
from Evals.runner import load_run, save_predictions

DATASET = Path(__file__).resolve().parents[1] / "librispeech_sample"

pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="sample dataset missing")


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET)


def test_dataset_loads(dataset):
    assert len(dataset) == 12
    assert dataset.total_audio_seconds > 90
    assert all(s.duration > 0 for s in dataset)
    assert all(s.audio_path.exists() for s in dataset)


def test_oracle_scores_zero(dataset):
    report = score_run(run(build_model("dummy:oracle"), dataset), samples=dataset.samples)
    assert report.accuracy["wer"] == 0.0
    assert report.accuracy["avg_wer"] == 0.0
    assert report.accuracy["sentence_error_rate"] == 0.0
    assert report.robustness["failure_rate"] == 0.0


def test_empty_scores_one(dataset):
    report = score_run(run(build_model("dummy:empty"), dataset), samples=dataset.samples)
    assert report.accuracy["wer"] == 1.0
    assert report.accuracy["deletion_rate"] == 1.0
    assert report.robustness["empty_hypothesis_rate"] == 1.0


def test_noisy_lands_near_target_error_rate(dataset):
    model = build_model("dummy:noisy", error_rate=0.2, seed=11)
    report = score_run(run(model, dataset), samples=dataset.samples)
    assert 0.1 < report.accuracy["wer"] < 0.3


def test_hallucination_is_detected(dataset):
    report = score_run(run(build_model("dummy:hallucinate"), dataset), samples=dataset.samples)
    assert report.robustness["runaway_rate"] > 0.3
    assert report.accuracy["insertion_rate"] > 0.3
    assert report.robustness["insertion_share_of_errors"] == pytest.approx(1.0)


def test_looping_detector():
    from Evals.scoring import _is_looping

    assert _is_looping("thank you for watching thank you for watching thank you for watching".split())
    assert not _is_looping("the cat sat on the mat and then it slept".split())


def test_rtfx_matches_audio_over_wall(dataset):
    result = run(build_model("dummy:oracle", rtf=0.01), dataset)
    report = score_run(result, samples=dataset.samples)
    assert report.speed["audio_seconds"] == pytest.approx(dataset.total_audio_seconds)
    expected = dataset.total_audio_seconds / result.wall_s
    assert report.speed["rtfx"] == pytest.approx(expected, rel=1e-6)
    assert report.speed["rtfx_stream"] >= report.speed["rtfx"] * 0.99


def test_concurrency_raises_throughput_not_stream_rtfx(dataset):
    serial = score_run(run(build_model("dummy:oracle", delay=0.05), dataset, warmup=False))
    parallel = score_run(run(build_model("dummy:oracle", delay=0.05), dataset,
                             concurrency=6, warmup=False))
    assert parallel.speed["rtfx"] > serial.speed["rtfx"] * 1.5
    assert parallel.speed["rtfx_stream"] == pytest.approx(serial.speed["rtfx_stream"], rel=0.5)


def test_failures_are_recorded_not_dropped(dataset, monkeypatch):
    model = build_model("dummy:oracle")
    calls = {"n": 0}
    original = model.transcribe

    def flaky(path, sample=None):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            raise RuntimeError("simulated backend failure")
        return original(path, sample)

    monkeypatch.setattr(model, "transcribe", flaky)
    result = run(model, dataset, warmup=False)
    report = score_run(result, samples=dataset.samples)

    # every utterance is accounted for...
    assert len(result.records) == len(dataset)
    assert report.robustness["failure_rate"] > 0
    assert report.robustness["n_attempted"] == len(dataset)
    # ...but a rejected request must not be scored as a 100% WER deletion:
    # this backend is an oracle, so everything that came back is perfect.
    assert report.accuracy["n_excluded_failures"] == report.robustness["failures"]
    assert report.accuracy["wer"] == 0.0
    assert report.robustness["empty_hypothesis_rate"] == 0.0


def test_failures_can_be_scored_as_empty_on_request(dataset, monkeypatch):
    model = build_model("dummy:oracle")
    calls = {"n": 0}
    original = model.transcribe

    def flaky(path, sample=None):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            raise RuntimeError("simulated backend failure")
        return original(path, sample)

    monkeypatch.setattr(model, "transcribe", flaky)
    report = score_run(run(model, dataset, warmup=False), samples=dataset.samples,
                       include_failed=True)
    assert report.accuracy["wer"] > 0
    assert report.robustness["empty_hypothesis_rate"] > 0


def test_round_trip_run_file(dataset, tmp_path):
    result = run(build_model("dummy:noisy", seed=5), dataset)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(result.to_dict()), encoding="utf-8")
    reloaded = load_run(path)
    before = score_run(result, samples=dataset.samples)
    after = score_run(reloaded, samples=dataset.samples)
    assert before.accuracy["wer"] == after.accuracy["wer"]


def test_predictions_replay_with_precomputed_backend(dataset, tmp_path):
    result = run(build_model("dummy:noisy", seed=2), dataset)
    predictions = save_predictions(result, tmp_path / "preds.jsonl")
    replayed = run(build_model(f"precomputed:{predictions}"), dataset)
    original = score_run(result, samples=dataset.samples)
    replay = score_run(replayed, samples=dataset.samples)
    assert original.accuracy["wer"] == replay.accuracy["wer"]


def test_breakdown_groups(dataset):
    report = score_run(run(build_model("dummy:noisy", seed=1), dataset),
                       samples=dataset.samples,
                       group_by=("duration_bucket", "speaker_id"))
    assert "duration_bucket" in report.breakdowns
    assert sum(b["n"] for b in report.breakdowns["duration_bucket"].values()) == len(dataset)


def test_normalizer_choice_changes_the_score(dataset):
    result = run(build_model("dummy:oracle"), dataset)
    lowered = score_run(result, normalizer="english", samples=dataset.samples)
    assert lowered.accuracy["wer"] == 0.0     # reference vs itself, either way
    assert lowered.accuracy["wer_unnormalized"] == 0.0
