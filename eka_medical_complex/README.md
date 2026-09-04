# eka_medical_complex

A hard 100-utterance subset of
[ekacare/eka-medical-asr-evaluation-dataset](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset)
(MIT licensed), in the harness manifest format.

Rebuild with:

```bash
python scripts/prepare_eka_medical.py --out eka_medical_complex --limit 100
```

## Why a subset

The source English split is 3,619 utterances (8.4h), but it is not uniformly
difficult:

| context | n | median duration | median entities | words/s |
| --- | --- | --- | --- | --- |
| `narration_entity` | 2206 | 3.7s | 1 | 0.81 |
| `narration_sentence` | 1303 | 15.1s | 6 | 2.21 |
| `conversation` | 110 | 13.0s | 4 | 1.87 |

Nearly two thirds is a single medical term read into a quiet mic
("facial swelling"). A model can score well on the full split while failing at
everything a medical scribe actually has to do. Averaging over it hides the
thing you want to measure, so this subset keeps the hard end and discards the
easy bulk.

## What was selected

100 utterances, 25.9 min, 11.4 MiB, 31 speakers across 82 sessions.

| | |
| --- | --- |
| conversation (spontaneous, disfluent) | 40 |
| narration_sentence (dense drug/dosage) | 45 |
| narration_entity (long brand names) | 15 |
| duration | 3.1s – 28.3s, median 15.6s |
| speaking rate | median 2.09 words/s, max 3.80 |
| utterances with disfluencies | 18 |
| scored keywords | 750 (256 drug mentions, 139 dosage patterns) |

Entity categories present: drugs 93, clinical_findings 69, advices 26,
misc_medical 25, diagnostics 13.

Ranked by a composite complexity score computed from the data — entity
density, drug load, duration, speaking rate, disfluency, and lexical
difficulty (long/rare tokens) — then sampled by context quota so one failure
mode cannot dominate. Weights and definitions are in
`scripts/prepare_eka_medical.py`; nothing was hand-picked.

Near-duplicate readings of the same sentence are dropped (292 in the source),
since keeping both would double-count one utterance's errors.

## The metric that matters here

Every manifest row carries `keywords`, so the harness reports **keyword
recall** alongside WER. On a medical transcript that is the number to read
first: a 12% WER that drops every drug name is worse than a 15% WER that keeps
them, and WER alone cannot tell you which you have.

`keywords` holds only entities the annotation gives a character span for, i.e.
the ones literally spoken. The source expands coordinations — "skin **and** eye
disorders" is annotated as both `eye disorders` (spanned) and `skin disorders`
(no span, never uttered as that string). Including the span-less ones would put
the recall ceiling below 100% and charge every model for words the speaker
never said. Verified: `dummy:oracle` scores 0.00% WER and 100% keyword recall
on this manifest, so any shortfall is the model's.

## Grouping

`--group-by` works on any manifest field. The useful ones here:

```bash
--group-by recording_context      # spontaneous vs read speech
--group-by type_concept           # drugs vs clinical_findings vs misc
--group-by speaker                # 31 speakers, accent/voice variation
--group-by duration_bucket
```

## Caveats

- Indian-English medical speech from one provider's collection pipeline;
  accent and vocabulary are specific to it.
- Audio is the source MP3 written through unchanged — no transcode artefacts,
  but also no control over the original encoding.
- 100 utterances is enough to expose failure modes, not to separate two close
  models. Raise `--limit` for tighter confidence intervals.
- Reference text is verbatim-style with punctuation and casing; use the
  `english` normaliser (the default) unless you are deliberately measuring
  formatting.
