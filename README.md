# Snapdoc ASR / voice-LLM evaluation harness

Benchmarks speech recognition systems (classic ASR models and audio-native
"voice" LLMs) against transcription datasets, and scores them on accuracy,
speed, and the failure modes that plain WER hides.

Scoring only needs `numpy`; each backend pulls in its own dependency when you
actually use it. Audio decoding uses `ffmpeg` (already on most machines) or
`soundfile` if installed.

```bash
# sanity check: harness + dataset, no model, no GPU, no network
python run_eval.py run --dataset librispeech_sample --model dummy:oracle

# full pipeline against simulated models of known quality
python run_eval.py suite suites/smoke.json

python -m pytest            # 38 tests, ~3s
```

## Running a real model

```bash
# local checkpoint through transformers
python run_eval.py run --dataset librispeech_sample \
    --model whisper-hf:openai/whisper-small.en

# CTranslate2
python run_eval.py run --dataset librispeech_sample \
    --model faster-whisper:large-v3 --model-arg compute_type=int8

# hosted transcription endpoint
export OPENAI_API_KEY=...
python run_eval.py run --dataset librispeech_sample \
    --model openai-api:gpt-4o-transcribe --concurrency 8

# audio-native chat model, streamed so TTFB is measured
python run_eval.py run --dataset librispeech_sample \
    --model voice-llm:gpt-4o-audio-preview --concurrency 8

# a local custom-architecture model (Higgs Audio v3 STT: Whisper encoder + Qwen decoder)
python run_eval.py run --dataset librispeech_sample --model higgs:bosonai/higgs-audio-v3-stt

# Hugging Face Inference Providers (fal-ai, together, replicate, hf-inference...)
python run_eval.py run --dataset librispeech_sample \
    --model hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b \
    --model-arg provider=fal-ai --concurrency 4

# any OpenAI-compatible server (vLLM, Groq, whisper.cpp, your own gateway)
python run_eval.py run --dataset librispeech_sample \
    --model voice-llm:Qwen/Qwen2-Audio-7B-Instruct \
    --model-arg base_url=http://localhost:8000/v1 \
    --model-arg api_key_env=VLLM_API_KEY
```

Every run writes four files to `results/`:

| file | what it is |
| --- | --- |
| `*.run.json` | raw observations: hypotheses, timings, errors, environment |
| `*.score.json` | the full metric bundle plus per-utterance scores |
| `*.utterances.csv` | one row per utterance, for spreadsheets |
| `*.predictions.jsonl` | replayable predictions (`precomputed:` backend) |

Scoring runs as a separate pass over `*.run.json`. Changing the normaliser or
adding a metric doesn't mean re-running the model:

```bash
python run_eval.py score results/*.run.json --normalizer basic
python run_eval.py compare results/*.score.json --sort rtfx --markdown board.md
python run_eval.py inspect results/whisper-small.en__librispeech_sample.score.json --sort wer
```

## The metrics

### Accuracy

| metric | meaning |
| --- | --- |
| `wer` | corpus (micro) WER: total errors / total reference words. The headline number. |
| `avg_wer` | macro WER: mean of per-utterance WER, so a 2-word and a 2-minute utterance count equally. |
| `median_wer`, `p90_wer` | the tail of the distribution, since mean WER alone can hide it. |
| `wer_ci95` | bootstrap 95% confidence interval over utterances, for checking whether a gap between two models is real or noise. |
| `cer` | character error rate; separates misheard words from mangled ones. |
| `mer`, `wil`, `wip` | match error rate / word information lost / preserved (jiwer-compatible). |
| `substitution_rate`, `deletion_rate`, `insertion_rate` | breakdown of *how* errors happen: mishearing, dropping, or inventing words. |
| `sentence_error_rate` | share of utterances with any error at all. |
| `wer_unnormalized`, `normalization_gain` | WER before normalisation, and how much of the score came from formatting versus recognition. |

### Speed

| metric | meaning |
| --- | --- |
| `rtfx` | audio seconds / total wall seconds. Throughput, including queueing at `--concurrency > 1`. |
| `rtfx_stream` | audio seconds / summed request latency. Single-stream speed, closer to what a live voice agent sees. |
| `rtfx_median_utt`, `rtfx_p10_utt` | per-utterance speed and its slow decile. |
| `latency_p50/p90/p95/p99/max` | request latency distribution. |
| `ttfb_*` | time to first token, for streaming backends -- what decides whether a voice agent feels responsive. |
| `faster_than_realtime_rate` | share of utterances decoded faster than they play. |
| `audio_hours_per_wall_hour`, `utterances_per_minute` | capacity planning. |

High concurrency inflates `rtfx` without changing `rtfx_stream`, so both are
always printed together with the concurrency they were measured at.

### Robustness -- the failure modes an averaged WER can miss

| metric | meaning |
| --- | --- |
| `failure_rate` | requests that errored after retries. Recorded, never silently dropped, and excluded from accuracy (see below). |
| `empty_hypothesis_rate` | the model returned nothing. |
| `runaway_rate` | hypothesis > 2x the reference length: hallucinated continuation. |
| `truncation_rate` | hypothesis < 0.5x: decode stopped early, common on long audio. |
| `looping_rate` | a 4-gram repeated 3+ times in a row: decoder loop ("thank you for watching..."). |
| `insertion_share_of_errors` | how much of the WER is invention rather than mishearing. |
| `keyword_recall` | recall of domain terms listed per-sample in the manifest -- catches a low-WER run that drops every product name. |
| `retry_rate`, `mean_length_ratio` | flakiness and length bias. |

### Failed requests

Scoring a timeout or a provider outage as 100% WER would blame the model for
an infrastructure problem, and enough failed requests can make a run look
like a bad model when it's really a bad run. By default accuracy and speed
are computed only over the utterances that came back; the report header
states how many were excluded, and `failure_rate` carries the rest:

```
nvidia/nemotron-3.5-asr-streaming-0.6b@fal-ai  on  librispeech_sample
  (4/12 utterances scored, 8 failed requests excluded, 0.8 min audio)
```

`--score-failures` scores failures as empty hypotheses instead, for cases
where a failed request really does mean "no transcript for the caller."
Throughput (`rtfx`) always divides by the audio that was *sent*, since the
wall clock includes the failures too.

In CI, gate on both WER and failure rate
(`--fail-over-wer 0.12 --fail-over-failure-rate 0.05`) -- a WER gate alone
still passes if most of the run never came back.

### Cost

`total_usd`, `usd_per_audio_hour`, `usd_per_utterance` and token counts, when
the backend can report them (`price_per_minute` / `input_price_per_million`
model args, or a `cost_usd` in replayed predictions).

### Breakdowns and diagnostics

`--group-by duration_bucket speaker_id accent domain` slices every headline
metric by any manifest field, so a model averaging 8% overall but 22% on one
accent doesn't get scored the same as one sitting uniformly at 9%.

Each report also lists the top reference-to-hypothesis confusions, the
most-deleted and most-inserted words, and the worst utterances with their
text.

## Datasets

A dataset is a directory with audio and a JSONL manifest, one line per
utterance:

```json
{"id": "6930-75918-0000", "audio": "audio/6930-75918-0000.flac",
 "text": "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
 "duration": 3.505, "speaker_id": 6930, "keywords": ["concord"]}
```

Required fields are `id`, an audio path (`audio` / `file` / `path` /
`audio_filepath`), and a reference (`text` / `reference` / `transcript` /
`sentence`) -- these aliases cover the common Hugging Face speech datasets.
`duration` is probed from the file header if absent (`--cache-durations`
writes it back). Every other field is kept and available to `--group-by`;
`keywords` enables keyword recall.

Build new ones with:

```bash
python scripts/prepare_dataset.py hf --dataset librispeech_asr --config other \
    --split test --out librispeech_test_other --limit 500

python scripts/prepare_dataset.py folder --audio-dir /data/calls \
    --transcripts /data/calls/transcripts.tsv --out support_calls --copy
```

Worth having several side by side, since they stress different things:
librispeech test-clean/test-other (read speech, clean vs noisy), tedlium and
earnings22 (long-form, domain vocabulary), gigaspeech (varied, punctuated),
ami (far-field meetings), common_voice and fleurs (accents and languages).

## Normalisation

Scoring raw output punishes formatting rather than recognition, so both
sides are normalised first (`--normalizer`):

- `english` (default) -- lowercase, strip punctuation, expand contractions
  and abbreviations, unify British/American spelling, drop fillers, fold
  spelled-out numbers to digits.
- `basic` -- lowercase, strip punctuation, collapse whitespace. Language
  agnostic.
- `identity` -- score exactly what came out, for measuring punctuation and
  formatting ability on purpose.

`wer_unnormalized` is always reported alongside, so you can see how much
normalisation is doing.

## Comparing several systems

```bash
python run_eval.py suite suites/example.json --sort wer
```

One JSON config defines a models x datasets matrix; every model sees
identical audio and identical scoring rules. A failing backend is reported
and skipped rather than losing the rest of the matrix (`--strict` to abort
instead).

Keep `dummy:oracle` in the suite as a sanity anchor: it should score 0% WER.
If it doesn't, the manifest or normaliser is wrong, not the model.

## Run log

Benchmarked systems are recorded in [RESULTS.md](RESULTS.md): a headline
table plus, for each run, the caveats that make the number readable (sample
size, confidence interval, what the provider did). `run_eval.py compare`
regenerates the leaderboard table from whatever is in `results/`.

## CI gates

```bash
python run_eval.py run --dataset regression --model voice-llm:my-model \
    --fail-over-wer 0.12 --fail-under-rtfx 3.0 --fail-over-failure-rate 0.05
```

Exits 2 when a threshold is breached, so a regression fails the build.

## Adding a backend

Subclass `ASRModel`, return text, register it:

```python
# Evals/models/my_model.py
from .base import ASRModel, Transcription

class MyModel(ASRModel):
    def __init__(self, model_id="v1", **kwargs):
        self.name = model_id

    def warmup(self, sample_path=None):
        ...                       # cold start is measured and discarded

    def transcribe(self, audio_path, sample=None):
        text = my_client.transcribe(audio_path)
        return Transcription(text=text, ttfb_s=..., cost_usd=...)
```

Add it to `REGISTRY` in `Evals/models/__init__.py` and it becomes addressable
as `--model my-model:v1 --model-arg key=value`. The harness handles timing,
retries, scoring and reporting.

## Layout

```
Evals/            the harness package (imported as `Evals`)
  normalizer.py   text normalisation (english / basic / identity)
  metrics.py      alignment, WER/CER primitives, bootstrap CI, keyword recall
  audio.py        duration probing (flac/wav headers, ffprobe) and decoding
  dataset.py      manifest loading, grouping, duration caching
  runner.py       execution, timing, retries, concurrency, run files
  scoring.py      the metric bundle: accuracy, speed, robustness, cost, breakdowns
  report.py       console tables, markdown, CSV, leaderboard
  models/         backends: whisper-hf, faster-whisper, higgs-audio,
                  hf-inference, openai-api, voice-llm, precomputed (replay),
                  dummy (calibrated fakes)
run_eval.py            CLI: run | score | compare | suite | inspect
scripts/               dataset builders
suites/                models x datasets configs
librispeech_sample/    a dataset: audio/ + metadata.jsonl (datasets live at the repo root)
```

## Notes

- `transformers` in this environment currently fails to import
  (`huggingface_hub` version skew). Run `pip install -U transformers
  huggingface_hub` before using the `whisper-hf` backend; the rest of the
  harness is unaffected since backend imports are lazy.
- Voice LLMs are prompted to emit verbatim text only, and an obvious "Sure,
  here's the transcript:" preamble is stripped before scoring
  (`--model-arg strip_preamble=false` to score it as-is). Without this you're
  measuring instruction-following, not recognition.
