# Run log

Append one entry per benchmarked system. Numbers come from
`results/*.score.json`; the run files beside them reproduce every number
without re-calling the model (`python run_eval.py score results/<tag>.run.json`).

Read the caveats as part of the result, not as footnotes. A WER quoted without
its sample size, confidence interval and failure rate is not a measurement.

| date | model | dataset | n | WER | avg WER | CER | RTFx/stream | p90 latency | failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-08-31 | nvidia/nemotron-3.5-asr-streaming-0.6b (local, RTX 4060 Ti) | eka_medical_complex | 100 | 17.97% | 19.35% | 8.56% | 112.3x | 0.20s | 0.0% |
| 2026-08-31 | nvidia/nemotron-3.5-asr-streaming-0.6b (local, RTX 4060 Ti) | librispeech_sample | 12 | 1.87% | 1.19% | - | 95.2x | - | 0.0% |
| 2026-08-26 | nvidia/nemotron-3.5-asr-streaming-0.6b @ fal-ai | librispeech_sample | 12 | 1.50% | 1.00% | 0.62% | 6.9x | 1.49s | 0.0% |

---

## 2026-08-31 · nvidia/nemotron-3.5-asr-streaming-0.6b, run locally

The same model previously benchmarked through fal-ai, now installed and run on
the box: 0.6B FastConformer-RNNT, bfloat16, 1.19 GiB VRAM, 8.5s load.
Offline mode (whole utterance at once), `language=en-US`.
Artifacts: `results/nemotron-local__eka-medical.*`, `results/nemotron-local__librispeech.*`.

Needed a new backend (`Evals/models/nemotron_asr.py`): this model is
prompt-conditioned on the target language and that prompt goes through the
**processor**, not `generate`, so the generic transformers-pipeline backend
cannot express it — it silently uses language prompt index 0. Requires
transformers >= 5.13 (`AutoModelForRNNT`).

### It is in a different speed class entirely

| | nemotron (local) | whisper-large-v3 | higgs-audio-v3-stt |
| --- | --- | --- | --- |
| WER | 17.97% | 9.28% | **8.64%** |
| keyword recall | 63.7% | **84.8%** | 82.8% |
| RTFx (stream) | **112.3x** | 10.9x | 9.1x |
| p90 latency | **0.20s** | 1.92s | 2.28s |
| VRAM | **1.19 GiB** | 2.88 GiB | 4.98 GiB |

**10x the throughput, at roughly double the error rate.** p90 latency is
0.20s against ~2s for the other two, and it fits in 1.19 GiB. That is the
trade this checkpoint exists to make, and on a live voice agent 0.2s versus
2s is the difference between interruptible and not.

But **keyword recall is 63.7%**: more than a third of medical terms are lost,
against ~1 in 6 for the other two. For a medical scribe that is
disqualifying, whatever the latency. For a live captioning or
command-and-control use case, it may be exactly right.

### Accuracy

| metric | value |
| --- | --- |
| WER (corpus) | 17.97%  (95% CI 15.32% – 21.06%) |
| avg WER (per utterance) | 19.35%  (median 15.77%, p90 34.97%) |
| CER | 8.56% |
| keyword recall | 63.7%  (316 of 870 terms lost) |
| substitutions / deletions / insertions | 11.38% / 3.94% / 2.66% |
| sentence error rate | 98.00%  (2/100 clean) |

Errors are dominated by substitutions (11.38%), not deletions — it produces a
fluent-length transcript (length ratio 0.995, no truncation or looping) with
the wrong words in it, which is harder to detect downstream than a gap.

### Part of the gap is numeral formatting, not mishearing

It writes numbers as spoken words: `Dolo 650` comes back as `Do lo six fifty`,
`Panto DSR 40` as `pant of DSR forty`. The normaliser folds spelled numbers,
but "six fifty" folds to `6 50`, not `650`, so each of those scores as two
errors.

Measured share of errors involving a numeral, same dataset, same normaliser:

| model | numeral-related errors |
| --- | --- |
| nemotron (local) | 71/616 = **11.5%** |
| whisper-large-v3 | 15/318 = 4.7% |
| higgs-audio-v3-stt | 14/296 = 4.7% |

So roughly 7 points of its error share is a numeral-convention penalty the
other two do not pay. Even crediting all of it back, it stays near ~16% WER
against their ~9%, so the ranking does not change — but the true gap is
narrower than the headline. Folding "six fifty" to 650 is genuinely ambiguous
(it is also a clock time), which is why the normaliser leaves it alone.

### Local vs hosted, same model

| | WER | RTFx (stream) | failures |
| --- | --- | --- | --- |
| local (this run) | 1.87% | 95.2x | 0% |
| fal-ai (2026-08-26) | 1.50% | 6.9x | 0% after 5 passes |

On `librispeech_sample` the local run is 14x faster per stream and needed no
retries; the hosted run took five passes around HTTP 402s. The 0.37-point WER
difference is one word at n=12 and means nothing. Worth noting the hosted
endpoint was never the model's speed — it was the network.

### Caveats

- **Offline mode.** This is a cache-aware *streaming* checkpoint; benchmarking
  it whole-utterance measures its accuracy ceiling, not what a live stream at
  `att_context_size=[56,13]` gives. A streaming-configured run would be slower
  and likely less accurate.
- n = 100 on the medical set; n = 12 on librispeech.
- Requires transformers >= 5.13 in its own venv (`.venv-nemotron`).

### Reproduce

```bash
.venv-nemotron/bin/python run_eval.py run --dataset eka_medical_complex \
    --model nemotron:nvidia/nemotron-3.5-asr-streaming-0.6b \
    --group-by recording_context type_concept --tag nemotron-local__eka-medical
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
