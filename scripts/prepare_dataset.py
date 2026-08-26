#!/usr/bin/env python3
"""Build eval datasets in the harness manifest format.

Two sources:

    # a public set from the Hugging Face hub
    python scripts/prepare_dataset.py hf \
        --dataset librispeech_asr --config clean --split test \
        --out librispeech_test_clean --limit 500

    # audio you already have, with transcripts in a sidecar file or .txt files
    python scripts/prepare_dataset.py folder \
        --audio-dir /data/calls --transcripts /data/calls/transcripts.tsv \
        --out support_calls

The output is a directory with ``audio/`` and ``metadata.jsonl``, which is all
``run_eval.py`` needs.  Durations are probed once at build time and written
into the manifest so later runs never re-probe.

Datasets worth having side by side (they stress different things):
    librispeech test-clean / test-other   read speech, clean vs noisy
    tedlium / earnings22                  long-form, domain vocabulary
    gigaspeech                            varied, punctuated
    ami                                   far-field meetings, overlapping talk
    common_voice / fleurs                 accents and languages
    voxpopuli                             accented parliamentary speech
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Evals.audio import get_duration  # noqa: E402

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm"}


def _write_manifest(rows: list[dict], out: Path) -> Path:
    manifest = out / "metadata.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def from_hf(args: argparse.Namespace) -> int:
    try:
        import soundfile as sf
        from datasets import load_dataset as hf_load
    except ImportError as e:
        print(f"error: needs 'datasets' and 'soundfile' installed ({e})", file=sys.stderr)
        return 1

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)

    ds = hf_load(args.dataset, args.config, split=args.split,
                 streaming=args.streaming, trust_remote_code=True)
    rows: list[dict] = []
    for i, item in enumerate(ds):
        if args.limit and i >= args.limit:
            break
        audio = item[args.audio_column]
        text = item.get(args.text_column)
        if text is None:
            raise KeyError(f"column {args.text_column!r} not in {list(item)}")
        sample_id = str(item.get("id") or item.get("segment_id") or f"{args.split}-{i:06d}")
        path = out / "audio" / f"{sample_id}.wav"
        sf.write(path, audio["array"], audio["sampling_rate"])
        row = {
            "id": sample_id,
            "audio": f"audio/{path.name}",
            "text": text,
            "duration": round(len(audio["array"]) / audio["sampling_rate"], 3),
        }
        for column in args.keep or []:
            if column in item:
                row[column] = item[column]
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} utterances...", file=sys.stderr)

    manifest = _write_manifest(rows, out)
    total = sum(r["duration"] for r in rows)
    print(f"wrote {manifest}: {len(rows)} utterances, {total / 60:.1f} min audio")
    return 0


def from_folder(args: argparse.Namespace) -> int:
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    audio_dir = Path(args.audio_dir)

    transcripts: dict[str, str] = {}
    if args.transcripts:
        tpath = Path(args.transcripts)
        if tpath.suffix in (".tsv", ".csv"):
            delimiter = "\t" if tpath.suffix == ".tsv" else ","
            with open(tpath, encoding="utf-8") as f:
                for row in csv.reader(f, delimiter=delimiter):
                    if len(row) >= 2:
                        transcripts[Path(row[0]).stem] = row[1]
        elif tpath.suffix == ".jsonl":
            with open(tpath, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    transcripts[str(row["id"])] = row.get("text", "")
        else:
            print(f"error: unsupported transcript file {tpath.suffix}", file=sys.stderr)
            return 1

    rows: list[dict] = []
    missing: list[str] = []
    for path in sorted(audio_dir.rglob("*")):
        if path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        stem = path.stem
        text = transcripts.get(stem)
        if text is None:                       # fall back to a sibling .txt
            sidecar = path.with_suffix(".txt")
            text = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else None
        if text is None:
            missing.append(stem)
            continue
        target = out / "audio" / path.name
        if args.copy and not target.exists():
            shutil.copy2(path, target)
        audio_ref = f"audio/{path.name}" if args.copy else str(path.resolve())
        rows.append({
            "id": stem, "audio": audio_ref, "text": text,
            "duration": round(get_duration(path), 3),
        })

    if missing:
        print(f"[warn] {len(missing)} audio files had no transcript "
              f"(e.g. {', '.join(missing[:3])})", file=sys.stderr)
    manifest = _write_manifest(rows, out)
    total = sum(r["duration"] for r in rows)
    print(f"wrote {manifest}: {len(rows)} utterances, {total / 60:.1f} min audio")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_hf = sub.add_parser("hf", help="materialise a Hugging Face speech dataset")
    p_hf.add_argument("--dataset", required=True)
    p_hf.add_argument("--config", default=None)
    p_hf.add_argument("--split", default="test")
    p_hf.add_argument("--out", required=True)
    p_hf.add_argument("--limit", type=int, default=None)
    p_hf.add_argument("--audio-column", default="audio")
    p_hf.add_argument("--text-column", default="text")
    p_hf.add_argument("--keep", nargs="*", default=["speaker_id", "gender", "accent"],
                      help="extra columns to carry into the manifest for --group-by")
    p_hf.add_argument("--streaming", action="store_true")
    p_hf.set_defaults(func=from_hf)

    p_folder = sub.add_parser("folder", help="build a manifest from local audio")
    p_folder.add_argument("--audio-dir", required=True)
    p_folder.add_argument("--transcripts", default=None,
                          help="tsv/csv (id,text) or jsonl; omit to use sibling .txt files")
    p_folder.add_argument("--out", required=True)
    p_folder.add_argument("--copy", action="store_true",
                          help="copy audio into the dataset dir instead of referencing it")
    p_folder.set_defaults(func=from_folder)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
