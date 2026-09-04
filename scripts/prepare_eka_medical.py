#!/usr/bin/env python3
"""
Build a hard subset of ekacare/eka-medical-asr-evaluation-dataset.

Why a subset, and why this one
------------------------------
The source split is 3,619 English utterances (8.4h) but it is not uniformly
difficult. It splits three ways by ``recording_context``:

    narration_entity     2206 utts   3.7s   1 entity    0.81 words/s
    narration_sentence   1303 utts  15.1s   6 entities  2.21 words/s
    conversation          110 utts  13.0s   4 entities  1.87 words/s

Nearly two thirds is one medical term read aloud into a quiet mic
("facial swelling"). A model can score well on the whole split while failing
at everything a medical scribe actually has to do. Averaging over it hides
exactly what you want to measure.

So this script keeps the hard end: spontaneous doctor-patient speech, dense
drug-and-dosage sentences, and the awkward multi-word brand names -- and
throws away the easy bulk.

What "complex" means here
-------------------------
Every criterion below is computed from the data, never hand-picked, so the
selection is reproducible and arguable:

* entity density -- medical entities per second; how much clinical content
  is packed in
* drug load -- entities in the ``drugs`` category, plus dosage patterns
  ("650 mg", "thrice a day", "5 days"). Brand names (Dolo, Pantop DSR,
  Zincovit) are the hardest tokens and the ones that matter clinically:
  a transcript that mishears the dose is worse than one that drops a word
* duration -- longer audio gives decoders more room to drift, truncate or loop
* speaking rate -- words per second
* disfluency -- fillers and immediate word repeats, the signature of real
  speech rather than read speech
* lexical difficulty -- long and rare tokens (drug names are neither common
  English nor phonetically regular)

Scores are z-normalised within the split and summed, then sampled by tier so
the result is not 100 variations of one failure mode.

Output is the harness's standard layout -- ``audio/`` plus
``metadata.jsonl`` -- with ``keywords`` carrying the medical entities, which
turns on the harness's keyword-recall metric. That is the number to read on
this dataset: a 12% WER that drops every drug name is worse than a 15% WER
that keeps them.

Usage:
    python scripts/prepare_eka_medical.py --out eka_medical_complex --limit 100
    
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = "ekacare/eka-medical-asr-evaluation-dataset"

FILLERS = {"hmm", "hm", "uh", "um", "mm", "mhm", "okay", "ok", "yeah", "yes",
           "so", "actually", "basically", "right"}

# Dosage / frequency / duration patterns: the numeric content a scribe must
# not get wrong.
DOSAGE = re.compile(
    r"\b(\d+\s*(mg|ml|mcg|g|iu|units?)\b|\d+\s*times?\s+(a|per)\s+day|"
    r"once|twice|thrice|bd|od|tds|sos|after meals|before meals|"
    r"for\s+\d+\s+(day|week|month)s?)\b", re.IGNORECASE)

COMMON_WORDS = set("""
the a an and or but if then than that this these those is are was were be been being am
i you he she it we they me him her us them my your his its our their
have has had do does did will would shall should can could may might must
to of in on at for with from by about into over after before under between
not no yes so as too very just also only then now here there when where how what which who
take takes taking give gives given get got go going come came see seen say said tell told
patient doctor day days time times good well need needs okay ok please thank thanks
one two three four five six seven eight nine ten
""".split())


def _entities(raw: str | None) -> list[list]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []


def _spanned_entities(raw: str | None) -> list[list]:
    """Entities that are literally spoken, i.e. carry a character span.

    The annotation expands coordinations: "skin and eye disorders" becomes
    both ``eye disorders`` (span [206:219]) and ``skin disorders`` (no span,
    because that exact string is never said). Scoring the span-less ones as
    keywords would put the keyword-recall ceiling below 100% and quietly
    charge every model for words the speaker did not utter. 76 entities in
    the split are like this; they are kept out of ``keywords``.
    """
    return [e for e in _entities(raw)
            if len(e) > 2 and e[2] and e[2][0] and e[2][0][0] is not None]


def _zscore(values: list[float]) -> list[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    mu = statistics.mean(values)
    sigma = statistics.pstdev(values) or 1.0
    return [(v - mu) / sigma for v in values]


def _disfluency(text: str) -> int:
    words = [w.strip(".,!?").lower() for w in text.split()]
    count = sum(1 for w in words if w in FILLERS)
    count += sum(1 for a, b in zip(words, words[1:]) if a == b and a)  # "okay okay"
    return count


def _lexical_difficulty(text: str) -> int:
    words = [w.strip(".,!?;:").lower() for w in text.split()]
    return sum(1 for w in words if len(w) >= 8 and w not in COMMON_WORDS and w.isalpha())


def score_rows(rows: list[dict]) -> None:
    """Attach a ``complexity`` score to every row, in place."""
    density, drugs, duration, rate, disfl, lexical, dosage = [], [], [], [], [], [], []
    for r in rows:
        ents = _entities(r["medical_entities"])
        dur = max(float(r["duration"]), 0.1)
        words = r["text"].split()
        density.append(len(ents) / dur)
        drugs.append(sum(1 for e in ents if len(e) > 1 and e[1] == "drugs"))
        duration.append(dur)
        rate.append(len(words) / dur)
        disfl.append(_disfluency(r["text"]))
        lexical.append(_lexical_difficulty(r["text"]))
        dosage.append(len(DOSAGE.findall(r["text"])))

    parts = [_zscore(x) for x in (density, drugs, duration, rate, disfl, lexical, dosage)]
    # Drug load and entity density are weighted highest: on a medical
    # transcript they are what a wrong answer actually costs.
    weights = [1.5, 1.5, 1.0, 1.0, 0.75, 0.75, 1.0]
    for i, r in enumerate(rows):
        r["complexity"] = sum(w * p[i] for w, p in zip(weights, parts))
        r["_n_entities"] = len(_entities(r["medical_entities"]))
        r["_n_drugs"] = drugs[i]
        r["_dosage_hits"] = dosage[i]
        r["_words_per_s"] = rate[i]
        r["_disfluency"] = disfl[i]


def select(rows: list[dict], limit: int) -> list[dict]:
    """Take the hardest rows, stratified by context so one failure mode
    cannot dominate the set."""
    # Spontaneous speech is the rarest and hardest material, so it gets the
    # largest share; single-term narration is capped because it is the easy
    # bulk and only the long brand names are interesting.
    quotas = {"conversation": 0.40, "narration_sentence": 0.45, "narration_entity": 0.15}
    by_context: dict[str, list[dict]] = {}
    for r in rows:
        by_context.setdefault(r["recording_context"], []).append(r)

    picked: list[dict] = []
    for context, share in quotas.items():
        pool = sorted(by_context.get(context, []), key=lambda r: -r["complexity"])
        picked.extend(pool[: round(limit * share)])

    # Backfill from whatever is hardest overall if a context was short.
    if len(picked) < limit:
        chosen = {id(r) for r in picked}
        rest = sorted((r for r in rows if id(r) not in chosen),
                      key=lambda r: -r["complexity"])
        picked.extend(rest[: limit - len(picked)])
    return sorted(picked, key=lambda r: -r["complexity"])[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="eka_medical_complex")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--config", default="en", choices=["en", "hi"])
    parser.add_argument("--min-duration", type=float, default=3.0,
                        help="drop very short clips; they are single-term narration")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(REPO, repo_type="dataset",
                                  allow_patterns=[f"{args.config}/*.parquet"]))
    shards = sorted((root / args.config).glob("*.parquet"))
    if not shards:
        print(f"error: no parquet shards under {root/args.config}", file=sys.stderr)
        return 1

    meta_cols = ["md5_text", "file_name", "duration", "text", "audio_language",
                 "session_id", "speaker", "type_concept", "recording_context",
                 "medical_entities"]
    rows: list[dict] = []
    for shard in shards:
        rows.extend(pq.read_table(shard, columns=meta_cols).to_pylist())
    print(f"loaded {len(rows)} rows from {len(shards)} shards")

    # The split contains near-duplicate readings of the same sentence; keeping
    # both would double-count one utterance's errors.
    seen: set[str] = set()
    unique = []
    for r in rows:
        key = " ".join(r["text"].lower().split())
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    dropped_dupes = len(rows) - len(unique)
    rows = [r for r in unique if float(r["duration"]) >= args.min_duration]
    print(f"after dedupe (-{dropped_dupes}) and min-duration filter: {len(rows)}")

    score_rows(rows)
    picked = select(rows, args.limit)

    # Re-read only the audio for the rows we kept, matched on md5_text.
    wanted = {r["md5_text"]: r for r in picked}
    audio: dict[str, bytes] = {}
    for shard in shards:
        table = pq.read_table(shard, columns=["md5_text", "audio"])
        for r in table.to_pylist():
            if r["md5_text"] in wanted and r["md5_text"] not in audio:
                audio[r["md5_text"]] = bytes(r["audio"])

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    manifest, total_s, total_bytes = [], 0.0, 0
    for i, r in enumerate(picked):
        blob = audio.get(r["md5_text"])
        if not blob:
            print(f"[warn] no audio for {r['md5_text']}", file=sys.stderr)
            continue
        # Source audio is MP3; written through unchanged so the eval sees the
        # same bytes the dataset ships, with no transcode artefacts.
        sample_id = f"{r['recording_context']}-{i:03d}-{r['md5_text'][:8]}"
        name = f"{sample_id}.mp3"
        (out / "audio" / name).write_bytes(blob)
        total_bytes += len(blob)
        total_s += float(r["duration"])
        ents = _entities(r["medical_entities"])
        spanned = _spanned_entities(r["medical_entities"])
        manifest.append({
            "id": sample_id,
            "audio": f"audio/{name}",
            "text": r["text"],
            "duration": round(float(r["duration"]), 3),
            "keywords": [e[0] for e in spanned if e and e[0]],
            "entity_categories": sorted({e[1] for e in ents if len(e) > 1}),
            "n_entities": r["_n_entities"],
            "n_keywords": len(spanned),
            "n_drugs": r["_n_drugs"],
            "dosage_mentions": r["_dosage_hits"],
            "words_per_second": round(r["_words_per_s"], 2),
            "disfluencies": r["_disfluency"],
            "complexity": round(r["complexity"], 3),
            "recording_context": r["recording_context"],
            "type_concept": r["type_concept"],
            "speaker": r["speaker"],
            "session_id": r["session_id"],
            "source_file": r["file_name"],
        })

    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    contexts = Counter(m["recording_context"] for m in manifest)
    print(f"\nwrote {out/'metadata.jsonl'}: {len(manifest)} utterances, "
          f"{total_s/60:.1f} min audio, {total_bytes/2**20:.1f} MiB")
    print("  by context:", dict(contexts))
    print(f"  entities: {sum(m['n_entities'] for m in manifest)} "
          f"({sum(m['n_drugs'] for m in manifest)} drug mentions, "
          f"{sum(m['dosage_mentions'] for m in manifest)} dosage patterns)")
    print(f"  duration: {min(m['duration'] for m in manifest):.1f}s - "
          f"{max(m['duration'] for m in manifest):.1f}s")
    print(f"  speakers: {len({m['speaker'] for m in manifest})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
