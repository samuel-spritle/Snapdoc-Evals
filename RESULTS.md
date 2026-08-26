# Run log

Append one entry per benchmarked system. Numbers come from
`results/*.score.json`; the run files beside them reproduce every number
without re-calling the model (`python run_eval.py score results/<tag>.run.json`).

Read the caveats as part of the result, not as footnotes. A WER quoted without
its sample size, confidence interval and failure rate is not a measurement.

| date | model | dataset | n | WER | avg WER | CER | RTFx/stream | p90 latency | failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-08-26 | nvidia/nemotron-3.5-asr-streaming-0.6b @ fal-ai | librispeech_sample | 12 | 1.50% | 1.00% | 0.62% | 6.9x | 1.49s | 0.0% |

---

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
