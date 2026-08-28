# Run log

Append one entry per benchmarked system. Numbers come from
`results/*.score.json`; the run files beside them reproduce every number
without re-calling the model (`python run_eval.py score results/<tag>.run.json`).

Read the caveats as part of the result, not as footnotes. A WER quoted without
its sample size, confidence interval and failure rate is not a measurement.

| date | model | dataset | n | WER | avg WER | CER | RTFx/stream | p90 latency | failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-08-28 | bosonai/higgs-audio-v3-stt (local, RTX 4060 Ti) | librispeech_sample | 12 | 0.37% | 0.27% | 0.21% | 6.5x | 1.61s | 0.0% |
| 2026-08-26 | nvidia/nemotron-3.5-asr-streaming-0.6b @ fal-ai | librispeech_sample | 12 | 1.50% | 1.00% | 0.62% | 6.9x | 1.49s | 0.0% |

---

## 2026-08-28 · bosonai/higgs-audio-v3-stt

Whisper-Large-v3 encoder + Qwen3-1.7B decoder (2.68B params), run locally in
bfloat16 on an RTX 4060 Ti (4.98 GiB VRAM, 6.6s load), sequential. Scored with
the `english` normaliser.

Artifacts: `results/higgs-v3-stt.{run,score}.json`, `.utterances.csv`,
`.predictions.jsonl`; `higgs-v3-stt-nothink.*` for the no-thinking variant.

### Accuracy

| metric | value |
| --- | --- |
| WER (corpus) | **0.37%**  (95% CI 0.00% – 1.26%) |
| avg WER (per utterance) | 0.27%  (median 0.00%, p90 0.00%) |
| CER | 0.21% |
| substitutions / deletions / insertions | 0.37% / 0.00% / 0.00% |
| sentence error rate | 8.33%  (11/12 utterances clean) |

One word wrong in the whole set: `before` → `for`. Eleven of twelve
utterances are exact matches. No deletions, no insertions, length ratio
1.000, no runaway/truncation/looping.

WER by clip length: 0.00% everywhere except the 10–20s bucket (0.93%), which
holds the single error.

### Speed

| metric | value |
| --- | --- |
| RTFx (single stream) | 6.5x  (median utt 4.9x, p10 3.3x) |
| latency | mean 1.25s · p50 1.11s · p90 1.61s · p99 2.07s |
| load / VRAM | 6.6s · 4.98 GiB bfloat16 |

Latency is roughly flat in clip length (1.04s p90 at 0–5s vs 2.12s at 23s),
so per-utterance RTFx climbs from 3.6x on short clips to 11x on the longest.
As with any streaming-oriented model, the ~1.1s floor is what a voice agent
feels, not the 6.5x aggregate.

### `enable_thinking` is a no-op on this data

The card recommends thinking mode, so both settings were run. They produced
**byte-identical hypotheses** and the same WER, ~0.5% apart on latency.
Inspecting the raw decode explains why: with `enable_thinking=True` the model
emits no `<think>` block at all on this audio, and with `False` the prompt
merely pre-fills an empty one. There is no accuracy/latency trade-off to make
here. It may well engage on harder audio (AMI, accented, far-field) — that is
where the flag is worth re-testing, not on clean read speech.

### Caveats

- **n = 12, CI 0.00%–1.26%.** At this error level the sample is far too small
  to separate this from any other strong model: one word decides the score.
  Re-run on librispeech test-clean/test-other for a real number.
- Single speaker, clean read audio, one domain. LibriSpeech is also in this
  checkpoint's fine-tuning mix (per the model card), so this is close to an
  in-domain result and should not be read as generalisation.
- `wer_unnormalized` is 100% by construction: the model is prompted to emit
  lowercase, unpunctuated text while the reference is uppercase, so the
  unnormalised comparison is meaningless for this model. The normalised WER
  is the real number.
- Uses the repo's bundled `transcribe.py` (prompt construction, collation,
  repetition/loop post-processing) rather than a reimplementation, so the
  numbers stay comparable to its Open ASR Leaderboard entry.

### Environment notes

The model card says `transformers>=4.51.0`; in practice **4.51.3 is what
works**. 4.56/4.57 fail because `_sample` was refactored into module-level
decoding methods and no longer matches the model's override; 5.x fails
differently. The custom `generate()` also reads
`GenerationConfig.generation_kwargs`, a wild-card dict current transformers
dropped — the backend restores it as `{}`, which is the old default.

`boson_multimodal` (named as a requirement) is **not** needed: PyPI pins it to
`transformers<4.47`, which contradicts the model's own `>=4.51`, and the repo
bundles the collator it provides.

Deps live in `.venv-higgs/` (gitignored) to keep them off the system Python.

### Reproduce

```bash
python3 -m venv .venv-higgs
echo "$HOME/.local/lib/python3.10/site-packages" \
    > .venv-higgs/lib/python3.10/site-packages/zz_user_site.pth   # reuse system torch
.venv-higgs/bin/pip install "transformers==4.51.3" scipy jmespath librosa soundfile

.venv-higgs/bin/python run_eval.py run --dataset librispeech_sample \
    --model higgs:bosonai/higgs-audio-v3-stt --tag higgs-v3-stt
```

## 2026-08-26 · nvidia/nemotron-3.5-asr-streaming-0.6b @ fal-ai

Served through Hugging Face Inference Providers
(`hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b --model-arg provider=fal-ai`),
sequential, on `librispeech_sample` (12 utterances, 1.6 min of read audio,
single speaker 6930). Scored with the `english` normaliser.

Artifacts: `results/nemotron-merged.{run,score}.json`, `.utterances.csv`,
`.predictions.jsonl`.

### Accuracy

| metric | value |
| --- | --- |
| WER (corpus) | **1.50%**  (95% CI 0.50% – 2.48%) |
| avg WER (per utterance) | 1.00%  (median 0.00%, p90 3.21%) |
| CER | 0.62% |
| MER / WIL | 1.50% / 2.97% |
| substitutions / deletions / insertions | 1.50% / 0.00% / 0.00% |
| sentence error rate | 33.33%  (8/12 utterances clean) |

Four word errors in the entire set, every one a substitution:
`raoul`→`ral`, `had`→`has`, `before`→`for`, `the`→`a`. No deletions, no
insertions, length ratio exactly 1.000 — it transcribes what is there and
invents nothing. Runaway, truncation and looping rates were all zero.

WER by clip length: 0.00% (0–5s), 1.92% (5–10s), 1.87% (10–20s), 1.56% (23s).
No long-form degradation on this sample.

### Speed

| metric | value |
| --- | --- |
| RTFx (single stream) | 6.9x  (median utt 4.6x, p10 3.2x) |
| latency | mean 1.19s · p50 1.11s · p90 1.49s · p99 1.54s |
| RTFx (throughput) | 0.3x — **meaningless here**, see below |

Latency is flat at ~1.2s regardless of clip length, so per-utterance RTFx
climbs from 3.5x on short clips to 23x on the 23s one. For a streaming model
in a voice agent that fixed ~1.2s floor is the number that matters, not the
6.9x aggregate.

Throughput RTFx is dominated by the 30s pacing delays needed to get around
the provider's rate limiting (below), not by the model. Do not compare it
against another system's throughput.

### Caveats

- **n = 12, CI 0.50%–2.48%.** Enough to confirm the integration and rank a
  shortlist; not enough to publish or to separate this from another
  low-single-digit system. Re-run on librispeech test-clean/test-other for a
  real number.
- Single speaker, single domain, clean read audio. Says nothing about
  accents, far-field, overlapping speech or domain vocabulary.
- **The run was assembled over five passes.** The provider returned
  `402 Payment Required` ("depleted your monthly included credits") in bursts
  while spaced-out calls succeeded, so the set was completed with
  `--request-delay` 6s → 30s and `--retry-failed-from`. Accuracy is unaffected
  (each utterance was transcribed exactly once, by the same model); only the
  wall-clock/throughput numbers are.
- Both HF accounts used are now out of included credits. A clean single-pass
  run needs PRO or pre-paid credits.

### Reproduce

```bash
export HF_TOKEN=...
python run_eval.py run --dataset librispeech_sample \
    --model hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b \
    --model-arg provider=fal-ai --concurrency 1 --request-delay 6 --max-retries 3

# if the provider rejects some requests, finish the set without re-paying
# for what already came back:
python run_eval.py run --dataset librispeech_sample \
    --model hf-inference:nvidia/nemotron-3.5-asr-streaming-0.6b \
    --model-arg provider=fal-ai --request-delay 20 --max-retries 5 \
    --retry-failed-from results/<tag>.run.json --tag <tag>
```
