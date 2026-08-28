# Run log

Append one entry per benchmarked system. Numbers come from
`results/*.score.json`; the run files beside them reproduce every number
without re-calling the model (`python run_eval.py score results/<tag>.run.json`).

Read the caveats as part of the result, not as footnotes. A WER quoted without
its sample size, confidence interval and failure rate is not a measurement.

| date | model | dataset | n | WER | avg WER | CER | RTFx/stream | p90 latency | failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-08-28 | openai/whisper-large-v3 (local, RTX 4060 Ti) | librispeech_sample | 12 | 0.37% | 0.27% | 0.21% | 9.1x | 1.40s | 0.0% |
| 2026-08-26 | nvidia/nemotron-3.5-asr-streaming-0.6b @ fal-ai | librispeech_sample | 12 | 1.50% | 1.00% | 0.62% | 6.9x | 1.49s | 0.0% |

---

## 2026-08-28 · openai/whisper-large-v3

The 1.55B-param Whisper baseline, run locally in float16 on an RTX 4060 Ti
(2.88 GiB VRAM, 6.5s load), sequential, `language=en` pinned so language
detection cannot vary between runs. Scored with the `english` normaliser.

Artifacts: `results/whisper-large-v3.{run,score}.json`, `.utterances.csv`,
`.predictions.jsonl`.

### Accuracy

| metric | value |
| --- | --- |
| WER (corpus) | **0.37%**  (95% CI 0.00% – 1.26%) |
| avg WER (per utterance) | 0.27%  (median 0.00%, p90 0.00%) |
| CER | 0.21% |
| substitutions / deletions / insertions | 0.37% / 0.00% / 0.00% |
| sentence error rate | 8.33%  (11/12 utterances clean) |

One word wrong in the set: `before` → `for`, in utterance
`6930-75918-0004`. No deletions, no insertions, length ratio 1.000, no
runaway/truncation/looping.

### Speed

| metric | value |
| --- | --- |
| RTFx (single stream) | 9.1x  (median utt 8.0x, p10 6.4x) |
| latency | mean 0.90s · p50 0.71s · p90 1.40s · p99 2.14s |
| load / VRAM | 6.5s · 2.88 GiB fp16 |

Unlike the two streaming-oriented models logged here, latency scales with
clip length (0.56s p90 at 0–5s vs 2.22s at 23s) rather than sitting on a
fixed floor — an encoder-decoder processing the whole clip, not a streaming
decoder. Short utterances are therefore much cheaper: 0.71s median.

### Caveats

- **n = 12, CI 0.00%–1.26%.** At this error level one word decides the score.
  This does not separate whisper-large-v3 from higgs-audio-v3-stt, which made
  the identical single error on the identical utterance.
- LibriSpeech test-clean-style read speech is the easiest case for Whisper and
  is in-domain for its training data. Not a generalisation result.
- `--model-arg language=en` skips language detection. Leave it off if you want
  to measure detection cost and failure on multilingual input.

### Comparison on this dataset

| model | WER | RTFx/stream | p90 latency | notes |
| --- | --- | --- | --- | --- |
| openai/whisper-large-v3 | 0.37% | 9.1x | 1.40s | local, 2.88 GiB VRAM |
| bosonai/higgs-audio-v3-stt | 0.37% | 6.5x | 1.61s | local, 4.98 GiB VRAM (branch `eval/higgs-audio-v3-stt`) |
| nvidia/nemotron-3.5-asr-streaming-0.6b | 1.50% | 6.9x | 1.49s | hosted via fal-ai |

The two local models tie exactly, including which word they got wrong. On 12
utterances that is a coincidence worth nothing until re-run at scale.

### Cache note

`models--openai--whisper-large-v3` may already exist at ~4 MB without any
weights: that is just the processor config, which the Higgs backend pulls via
`WhisperProcessor.from_pretrained`. Downloading with `allow_patterns=["*.safetensors"]`
also drags in the fp32 shards (5.75 GiB) that transformers never loads —
fetch `model.safetensors` explicitly instead.

### Reproduce

```bash
python3 -m venv .venv-asr
echo "$HOME/.local/lib/python3.10/site-packages" \
    > .venv-asr/lib/python3.10/site-packages/zz_user_site.pth   # reuse system torch
.venv-asr/bin/pip install "transformers==4.57.6" scipy jmespath

.venv-asr/bin/python run_eval.py run --dataset librispeech_sample \
    --model whisper-hf:openai/whisper-large-v3 --model-arg language=en \
    --tag whisper-large-v3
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
