# Snapdoc ASR / voice-LLM evaluation harness

Benchmark speech recognition systems -- classic ASR models and audio-native
"voice" LLMs -- against transcription datasets, and score them on accuracy,
speed and the failure modes that WER alone hides.

Nothing but `numpy` is required to score; each backend pulls in its own
dependency only when you use it. Audio decoding uses `ffmpeg` (already on
most boxes) or `soundfile` if installed.

```bash
# prove the harness and the dataset are sane -- no model, no GPU, no network
python run_eval.py run --dataset librispeech_sample --model dummy:oracle

# the whole pipeline against simulated models of known quality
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

Scoring is a separate pass over `*.run.json`, so changing the normaliser or
adding a metric never means paying for the model again:

```bash
python run_eval.py score results/*.run.json --normalizer basic
python run_eval.py compare results/*.score.json --sort rtfx --markdown board.md
python run_eval.py inspect results/whisper-small.en__librispeech_sample.score.json --sort wer
```

## The metrics

### Accuracy

| metric | meaning |
| --- | --- |
| `wer` | corpus (micro) WER: total errors / total reference words. The leaderboard number. |
| `avg_wer` | macro WER: mean of per-utterance WER. Weights a 2-word utterance like a 2-minute one. |
| `median_wer`, `p90_wer` | the tail. A model with 8% mean and 40% p90 is not an 8% model. |
| `wer_ci95` | bootstrap 95% confidence interval over utterances. If two models' intervals overlap, the gap is noise. |
| `cer` | character error rate -- separates "misheard a word" from "mangled the word". |
| `mer`, `wil`, `wip` | match error rate / word information lost / preserved (jiwer-compatible). |
| `substitution_rate`, `deletion_rate`, `insertion_rate` | *how* it fails: mishearing vs dropping vs inventing. |
| `sentence_error_rate` | share of utterances with any error at all. |
| `wer_unnormalized`, `normalization_gain` | WER before normalisation, and how much of the score was formatting rather than recognition. |

### Speed

| metric | meaning |
| --- | --- |
| `rtfx` | audio seconds / total wall seconds. Throughput, including queueing at `--concurrency > 1`. |
| `rtfx_stream` | audio seconds / summed request latency. Single-stream speed -- what a live voice agent gets. |
| `rtfx_median_utt`, `rtfx_p10_utt` | per-utterance speed and its slow decile. |
| `latency_p50/p90/p95/p99/max` | request latency distribution. p95 is what your users complain about. |
| `ttfb_*` | time to first token, for streaming backends. The number that decides whether a voice agent feels responsive. |
| `faster_than_realtime_rate` | share of utterances decoded faster than they play. |
| `audio_hours_per_wall_hour`, `utterances_per_minute` | capacity planning. |

Running 32 requests in parallel inflates `rtfx` and leaves `rtfx_stream`
alone, which is exactly how a slow model gets marketed as fast -- so both are
always printed, with the concurrency they were measured at.

### Robustness -- the failure modes WER averages away

| metric | meaning |
| --- | --- |
| `failure_rate` | requests that errored after retries. Recorded, never silently dropped, and **excluded from the accuracy numbers** -- see below. |
| `empty_hypothesis_rate` | the model returned nothing. |
| `runaway_rate` | hypothesis > 2x the reference length: hallucinated continuation. |
| `truncation_rate` | hypothesis < 0.5x: decode stopped early, common on long audio. |
| `looping_rate` | a 4-gram repeated 3+ times in a row: decoder loop ("thank you for watching..."). |
| `insertion_share_of_errors` | how much of the WER is invention rather than mishearing. |
| `keyword_recall` | recall of domain terms listed per-sample in the manifest. A 6% WER that drops every product name is worse than an 8% WER that keeps them. |
| `retry_rate`, `mean_length_ratio` | flakiness and length bias. |

### Failed requests

A timeout, a 402, a provider outage: scoring those as 100% WER deletions
would blame the model for the invoice, and a run with a third of its requests
rejected would look like a bad model rather than a bad run. So by default
accuracy and speed are computed over the utterances that came back, the
report header says how many were excluded, and `failure_rate` carries the
rest of the story:

```
nvidia/nemotron-3.5-asr-streaming-0.6b@fal-ai  on  librispeech_sample
  (4/12 utterances scored, 8 failed requests excluded, 0.8 min audio)
```

`--score-failures` scores them as empty hypotheses instead -- the right choice
when a failed request genuinely means "no transcript for the caller".
Throughput `rtfx` always divides by the audio that was *sent*, since the wall
clock covers the failures too.

In CI, gate on both: `--fail-over-wer 0.12 --fail-over-failure-rate 0.05`. A
WER gate alone passes happily when most of the run never came back.

### Cost

`total_usd`, `usd_per_audio_hour`, `usd_per_utterance` and token counts, when
the backend can report them (`price_per_minute` / `input_price_per_million`
model args, or a `cost_usd` in replayed predictions).

### Breakdowns and diagnostics

`--group-by duration_bucket speaker_id accent domain` slices every headline
metric by any manifest field. A model that averages 8% but sits at 22% on one
accent is a different product decision than one uniformly at 9%.

Each report also lists the top reference→hypothesis confusions, the most-
deleted and most-inserted words, and the worst utterances with their text --
which is usually where the actual bug is.

## Datasets

A dataset is a directory with audio and a JSONL manifest, one line per
utterance:

```json
{"id": "6930-75918-0000", "audio": "audio/6930-75918-0000.flac",
 "text": "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
 "duration": 3.505, "speaker_id": 6930, "keywords": ["concord"]}
```

`id`, an audio path (`audio` / `file` / `path` / `audio_filepath`) and a
reference (`text` / `reference` / `transcript` / `sentence`) are required --
those aliases cover the common Hugging Face speech datasets. `duration` is
probed from the file header if absent (`--cache-durations` writes it back).
Every other field is kept and can be used with `--group-by`; `keywords`
enables keyword recall.

Build new ones with:

```bash
python scripts/prepare_dataset.py hf --dataset librispeech_asr --config other \
    --split test --out librispeech_test_other --limit 500

python scripts/prepare_dataset.py folder --audio-dir /data/calls \
    --transcripts /data/calls/transcripts.tsv --out support_calls --copy
```

Worth having side by side, since they stress different things: librispeech
test-clean/test-other (read speech, clean vs noisy), tedlium and earnings22
(long-form, domain vocabulary), gigaspeech (varied, punctuated), ami
(far-field meetings), common_voice and fleurs (accents and languages).

## Normalisation

Scoring raw output punishes formatting, not recognition, so both sides are
normalised first (`--normalizer`):

- `english` (default) -- lowercase, strip punctuation, expand contractions and
  abbreviations, unify British/American spelling, drop fillers, fold spelled
  numbers to digits.
- `basic` -- lowercase, strip punctuation, collapse whitespace. Language agnostic.
- `identity` -- score exactly what came out, to measure punctuation and
  formatting ability on purpose.

`wer_unnormalized` is always reported alongside, so you can see how much
normalisation is doing.

## Comparing several systems

```bash
python run_eval.py suite suites/example.json --sort wer
```

One JSON config, a models × datasets matrix, every model seeing identical
audio and identical scoring rules. A failing backend is reported and skipped
rather than losing the rest of the matrix (`--strict` to abort instead).

Keep `dummy:oracle` in the suite as a sanity anchor: it must score 0% WER. If
it does not, the manifest or the normaliser is wrong, not the model.

## Run log

Benchmarked systems are recorded in [RESULTS.md](RESULTS.md) -- headline table
plus, for each run, the caveats that make the number readable (sample size,
confidence interval, what the provider did). `run_eval.py compare` regenerates
the leaderboard table from whatever is in `results/`.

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

Add it to `REGISTRY` in `Evals/models/__init__.py` and it is addressable as
`--model my-model:v1 --model-arg key=value`. The harness handles timing,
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
  models/         backends: whisper-hf, faster-whisper, hf-inference,
                  openai-api, voice-llm, precomputed (replay),
                  dummy (calibrated fakes)
run_eval.py            CLI: run | score | compare | suite | inspect
scripts/               dataset builders
suites/                models x datasets configs
librispeech_sample/    a dataset: audio/ + metadata.jsonl (datasets live at the repo root)
```

## Notes

- `transformers` in this environment currently fails to import
  (`huggingface_hub` version skew). `pip install -U transformers huggingface_hub`
  before using the `whisper-hf` backend; the rest of the harness is unaffected
  because backend imports are lazy.
- Voice LLMs are prompted to emit verbatim text only, and an obvious
  "Sure, here's the transcript:" preamble is stripped before scoring
  (`--model-arg strip_preamble=false` to score it as-is). Without this you are
  measuring instruction-following, not recognition.
