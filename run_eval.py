#!/usr/bin/env python3
"""
Command line entry point for the ASR / voice-LLM evaluation harness.

    # sanity check the harness and the dataset (no model needed)
    python run_eval.py run --dataset librispeech_sample --model dummy:oracle

    # a local checkpoint
    python run_eval.py run --dataset librispeech_sample \
        --model whisper-hf:openai/whisper-small.en

    # an audio-native chat model, 8 requests in flight
    python run_eval.py run --dataset librispeech_sample \
        --model voice-llm:gpt-4o-audio-preview --concurrency 8

    # re-score a finished run with a different normaliser (no model re-run)
    python run_eval.py score results/run-*.json --normalizer basic

    # leaderboard across every run in results/
    python run_eval.py compare results/*.json --sort rtfx
    
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

from Evals import (build_model, load_dataset, load_run, parse_model_args,
                      render_comparison, render_markdown, render_report, run,
                      save_predictions, score_run)
from Evals.dataset import cache_durations
from Evals.runner import merge_runs
from Evals.report import write_json, write_utterance_csv


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-").lower()


def _expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for pattern in paths:
        matches = sorted(glob.glob(pattern))
        out.extend(Path(m) for m in (matches or [pattern]))
    return out



def cmd_run(args: argparse.Namespace) -> int:
    dataset = load_dataset(
        args.dataset, name=args.dataset_name, limit=args.limit,
        shuffle_seed=args.shuffle_seed, max_duration=args.max_duration,
        min_duration=args.min_duration,
    )
    if not len(dataset):
        print(f"error: no samples in {args.dataset}", file=sys.stderr)
        return 1
    previous: list = []
    if args.retry_failed_from:
        done: set[str] = set()
        for path in _expand(args.retry_failed_from):
            if not Path(path).exists():
                print(f"[warn] no such run file: {path}", file=sys.stderr)
                continue
            prior = load_run(path)
            previous.append(prior)
            done.update(r.id for r in prior.records if not r.error)
        remaining = [s for s in dataset.samples if s.id not in done]
        print(f"resuming: {len(done)} utterances already transcribed, "
              f"{len(remaining)} to go")
        if not remaining:
            print("nothing left to run -- re-scoring the merged result")
        dataset.samples = remaining

    if args.cache_durations:
        updated = cache_durations(dataset)
        if updated:
            print(f"cached durations for {updated} manifest rows")

    model = build_model(args.model, **parse_model_args(args.model_arg))
    if not len(dataset) and not previous:
        print("error: nothing to run", file=sys.stderr)
        return 1
    print(f"model    {model.name}\n"
          f"dataset  {dataset.name}  ({len(dataset)} utterances, "
          f"{dataset.total_audio_seconds / 60:.1f} min audio)\n"
          f"config   concurrency={args.concurrency} warmup={not args.no_warmup} "
          f"retries={args.max_retries}\n")
    sys.stdout.flush()

    start = time.perf_counter()

    def progress(done: int, total: int, record) -> None:
        elapsed = time.perf_counter() - start
        flag = "!" if record.error else " "
        sys.stderr.write(
            f"\r{flag} {done}/{total}  {elapsed:5.1f}s elapsed"
            f"  last {record.latency_s or 0:.2f}s   ")
        sys.stderr.flush()
        if done == total:
            sys.stderr.write("\n")

    result = run(
        model, dataset,
        concurrency=args.concurrency,
        warmup=not args.no_warmup,
        max_retries=args.max_retries,
        request_delay=args.request_delay,
        progress=None if args.quiet else progress,
        config_extra={"normalizer": args.normalizer, "cli": " ".join(sys.argv[1:])},
    )
    try:
        model.close()
    except Exception:
        pass

    if previous:
        result = merge_runs(result, previous)
        print(f"merged {len(previous) + 1} runs -> {len(result.records)} utterances "
              f"({sum(1 for r in result.records if not r.error)} transcribed)")
        # Grouping needs the full sample list back, not just the retried slice.
        dataset = load_dataset(args.dataset, name=args.dataset_name)

    report = score_run(
        result, normalizer=args.normalizer, samples=dataset.samples,
        group_by=tuple(args.group_by), bootstrap=args.bootstrap,
        include_failed=args.score_failures,
    )
    print(render_report(report, color=not args.no_color))

    outdir = Path(args.output_dir)
    stem = args.tag or f"{_slug(model.name)}__{_slug(dataset.name)}"
    run_path = outdir / f"{stem}.run.json"
    outdir.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
                        encoding="utf-8")
    score_path = write_json(report, outdir / f"{stem}.score.json")
    csv_path = write_utterance_csv(report, outdir / f"{stem}.utterances.csv")
    pred_path = save_predictions(result, outdir / f"{stem}.predictions.jsonl")
    print(f"wrote {run_path}\n      {score_path}\n      {csv_path}\n      {pred_path}")

    if args.fail_over_wer is not None and report.accuracy["wer"] > args.fail_over_wer:
        print(f"FAIL: WER {report.accuracy['wer']:.4f} > threshold {args.fail_over_wer}",
              file=sys.stderr)
        return 2
    if args.fail_under_rtfx is not None and report.speed["rtfx"] < args.fail_under_rtfx:
        print(f"FAIL: RTFx {report.speed['rtfx']:.2f} < threshold {args.fail_under_rtfx}",
              file=sys.stderr)
        return 2
    if (args.fail_over_failure_rate is not None
            and report.robustness["failure_rate"] > args.fail_over_failure_rate):
        print(f"FAIL: failure rate {report.robustness['failure_rate']:.1%} > threshold "
              f"{args.fail_over_failure_rate:.1%}", file=sys.stderr)
        return 2
    return 0


# ---score --------

def cmd_score(args: argparse.Namespace) -> int:
    reports = []
    for path in _expand(args.runs):
        result = load_run(path)
        dataset = None
        if args.dataset:
            dataset = load_dataset(args.dataset)
        elif Path(result.dataset.get("manifest", "")).exists():
            dataset = load_dataset(result.dataset["manifest"])
        report = score_run(result, normalizer=args.normalizer,
                           samples=dataset.samples if dataset else None,
                           group_by=tuple(args.group_by), bootstrap=args.bootstrap,
                           include_failed=args.score_failures)
        reports.append(report)
        print(render_report(report, color=not args.no_color))
        if args.output_dir:
            write_json(report, Path(args.output_dir) / f"{Path(path).stem}.rescored.json")
    if len(reports) > 1:
        print(render_comparison(reports, sort_by=args.sort))
    return 0


# ------- compare --------

def cmd_compare(args: argparse.Namespace) -> int:
    reports = []
    for path in _expand(args.scores):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "records" in data:                     # a raw run file: score it first
            reports.append(score_run(load_run(path), normalizer=args.normalizer))
            continue
        reports.append(_report_from_dict(data))
    if not reports:
        print("error: nothing to compare", file=sys.stderr)
        return 1
    print()
    print(render_comparison(reports, sort_by=args.sort, color=not args.no_color))
    print()
    if args.markdown:
        Path(args.markdown).write_text(render_markdown(reports) + "\n", encoding="utf-8")
        print(f"wrote {args.markdown}")
    return 0


def _report_from_dict(data: dict):
    from Evals.scoring import ScoreReport

    return ScoreReport(
        model=data["model"], dataset=data["dataset"], n_samples=data["n_samples"],
        accuracy=_floats(data["accuracy"]), speed=_floats(data["speed"]),
        robustness=_floats(data["robustness"]), cost=_floats(data.get("cost", {})),
        breakdowns=data.get("breakdowns", {}), diagnostics=data.get("diagnostics", {}),
        meta=data.get("meta", {}), utterances=[],
    )


def _floats(section: dict) -> dict:
    """JSON has no NaN: values written as null come back as nan."""
    out = {}
    for key, value in section.items():
        if value is None:
            out[key] = float("nan")
        elif isinstance(value, str):
            try:
                out[key] = float(value)
            except ValueError:
                out[key] = value
        elif isinstance(value, list):
            out[key] = [float("nan") if v is None else v for v in value]
        else:
            out[key] = value
    return out



# ------ suite --------

def cmd_suite(args: argparse.Namespace) -> int:
    """Run a models x datasets matrix defined in a JSON config.

    This is the mode you want when the question is "which of these five
    systems should we ship": one config, one leaderboard, every model seeing
    exactly the same audio under the same scoring rules.
    """
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    defaults = config.get("defaults", {})
    outdir = Path(args.output_dir or defaults.get("output_dir", "results"))
    reports = []

    datasets = config["datasets"]
    models = config["models"]
    if args.only:
        models = [m for m in models if m.get("name", m["spec"]) in args.only]
        if not models:
            print(f"error: no model in the config matches {args.only}", file=sys.stderr)
            return 1

    for ds_config in datasets:
        dataset = load_dataset(
            ds_config["path"], name=ds_config.get("name"),
            limit=ds_config.get("limit", defaults.get("limit")),
            shuffle_seed=ds_config.get("shuffle_seed", defaults.get("shuffle_seed")),
            max_duration=ds_config.get("max_duration"),
            min_duration=ds_config.get("min_duration"),
        )
        for model_config in models:
            spec = model_config["spec"]
            model_args = dict(defaults.get("model_args", {}))
            model_args.update(model_config.get("args", {}))
            label = model_config.get("name")
            if label:
                model_args.setdefault("name", label)
            print(f"\n=== {label or spec}  x  {dataset.name} "
                  f"({len(dataset)} utts) ===")
            sys.stdout.flush()
            try:
                model = build_model(spec, **model_args)
                result = run(
                    model, dataset,
                    concurrency=model_config.get("concurrency",
                                                 defaults.get("concurrency", 1)),
                    warmup=model_config.get("warmup", defaults.get("warmup", True)),
                    max_retries=model_config.get("max_retries",
                                                 defaults.get("max_retries", 1)),
                    config_extra={"suite": str(args.config)},
                )
                model.close()
            except Exception as e:
                # One broken backend must not lose the results of the others.
                print(f"[error] {label or spec} failed: {type(e).__name__}: {e}",
                      file=sys.stderr)
                if args.strict:
                    raise
                continue

            report = score_run(
                result,
                normalizer=model_config.get("normalizer",
                                            defaults.get("normalizer", "english")),
                samples=dataset.samples,
                group_by=tuple(defaults.get("group_by", ["duration_bucket"])),
                bootstrap=defaults.get("bootstrap", 1000),
            )
            reports.append(report)
            print(render_report(report, show_diagnostics=not args.brief,
                                color=not args.no_color))
            stem = f"{_slug(report.model)}__{_slug(dataset.name)}"
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / f"{stem}.run.json").write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            write_json(report, outdir / f"{stem}.score.json")
            save_predictions(result, outdir / f"{stem}.predictions.jsonl")

    if not reports:
        print("error: every run failed", file=sys.stderr)
        return 1
    print()
    print(render_comparison(reports, sort_by=args.sort, color=not args.no_color))
    print()
    markdown = args.markdown or str(outdir / "leaderboard.md")
    Path(markdown).write_text(render_markdown(reports) + "\n", encoding="utf-8")
    print(f"wrote {markdown}")
    return 0


# -------- inspect --------

def cmd_inspect(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.score).read_text(encoding="utf-8"))
    utterances = data.get("utterances", [])
    if not utterances:
        print("no per-utterance data in this file (was it written with --no-utterances?)")
        return 1
    key = args.sort
    utterances.sort(key=lambda u: (u.get(key) if u.get(key) is not None else -1),
                    reverse=not args.ascending)
    for utt in utterances[: args.limit]:
        print(f"\n{utt['id']}   WER {utt['wer'] * 100:.1f}%   "
              f"{utt['duration']:.1f}s   latency {utt.get('latency_s') or float('nan'):.2f}s")
        print(f"  ref: {utt['reference']}")
        print(f"  hyp: {utt['hypothesis']}")
    return 0


# ----cli --------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--normalizer", default="english",
                        choices=["english", "basic", "identity"],
                        help="text normalisation applied to both sides before scoring")
    common.add_argument("--group-by", nargs="*", default=["duration_bucket"],
                        help="manifest fields to break results down by "
                             "(e.g. speaker_id accent domain), plus duration_bucket")
    common.add_argument("--bootstrap", type=int, default=1000,
                        help="bootstrap resamples for the WER confidence interval (0 disables)")
    common.add_argument("--score-failures", action="store_true",
                        help="score failed requests as empty hypotheses instead of "
                             "excluding them from accuracy (they are always counted "
                             "in failure_rate)")
    common.add_argument("--no-color", action="store_true")

    p_run = sub.add_parser("run", parents=[common], help="run a model over a dataset")
    p_run.add_argument("--dataset", required=True, help="dataset dir or manifest .jsonl")
    p_run.add_argument("--dataset-name", default=None)
    p_run.add_argument("--model", required=True,
                       help="backend spec, e.g. whisper-hf:openai/whisper-small.en, "
                            "voice-llm:gpt-4o-audio-preview, dummy:oracle")
    p_run.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE",
                       help="extra backend kwargs; repeatable")
    p_run.add_argument("--concurrency", type=int, default=1,
                       help="parallel requests; >1 measures throughput RTFx, not stream RTFx")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--shuffle-seed", type=int, default=None)
    p_run.add_argument("--min-duration", type=float, default=None)
    p_run.add_argument("--max-duration", type=float, default=None)
    p_run.add_argument("--max-retries", type=int, default=1)
    p_run.add_argument("--request-delay", type=float, default=0.0, metavar="SECONDS",
                       help="pause between sequential requests; hosted providers "
                            "often reject a burst they would serve spread out")
    p_run.add_argument("--retry-failed-from", nargs="*", default=None, metavar="RUN.JSON",
                       help="run only the utterances these earlier runs failed on, "
                            "then merge in what they already transcribed")
    p_run.add_argument("--no-warmup", action="store_true",
                       help="include cold-start cost in the timings")
    p_run.add_argument("--cache-durations", action="store_true",
                       help="write probed durations back into the manifest")
    p_run.add_argument("--output-dir", default="results")
    p_run.add_argument("--tag", default=None, help="output filename stem")
    p_run.add_argument("--quiet", action="store_true")
    p_run.add_argument("--fail-over-wer", type=float, default=None,
                       help="exit 2 if corpus WER exceeds this (for CI gates)")
    p_run.add_argument("--fail-under-rtfx", type=float, default=None,
                       help="exit 2 if RTFx falls below this (for CI gates)")
    p_run.add_argument("--fail-over-failure-rate", type=float, default=None,
                       help="exit 2 if too many requests failed -- a WER gate alone "
                            "passes happily when most of the run never came back")
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", parents=[common],
                             help="re-score saved runs without re-running the model")
    p_score.add_argument("runs", nargs="+", help="*.run.json files")
    p_score.add_argument("--dataset", default=None, help="override manifest for grouping")
    p_score.add_argument("--output-dir", default=None)
    p_score.add_argument("--sort", default="wer")
    p_score.set_defaults(func=cmd_score)

    p_cmp = sub.add_parser("compare", help="leaderboard across score/run files")
    p_cmp.add_argument("scores", nargs="+", help="*.score.json or *.run.json files")
    p_cmp.add_argument("--sort", default="wer",
                       choices=["wer", "avg_wer", "cer", "rtfx", "rtfx_stream", "p90_lat"])
    p_cmp.add_argument("--normalizer", default="english")
    p_cmp.add_argument("--markdown", default=None, help="also write a markdown table here")
    p_cmp.add_argument("--no-color", action="store_true")
    p_cmp.set_defaults(func=cmd_compare)

    p_suite = sub.add_parser("suite", help="run a models x datasets matrix from a JSON config")
    p_suite.add_argument("config", help="suite JSON, e.g. suites/example.json")
    p_suite.add_argument("--output-dir", default=None)
    p_suite.add_argument("--only", nargs="*", default=None, help="run only these model names")
    p_suite.add_argument("--sort", default="wer",
                         choices=["wer", "avg_wer", "cer", "rtfx", "rtfx_stream", "p90_lat"])
    p_suite.add_argument("--markdown", default=None)
    p_suite.add_argument("--brief", action="store_true", help="skip the diagnostics sections")
    p_suite.add_argument("--strict", action="store_true", help="abort if any backend fails")
    p_suite.add_argument("--no-color", action="store_true")
    p_suite.set_defaults(func=cmd_suite)

    p_ins = sub.add_parser("inspect", help="page through per-utterance results")
    p_ins.add_argument("score", help="a *.score.json file")
    p_ins.add_argument("--sort", default="wer",
                       help="utterance field to sort by (wer, latency_s, duration...)")
    p_ins.add_argument("--ascending", action="store_true")
    p_ins.add_argument("--limit", type=int, default=20)
    p_ins.set_defaults(func=cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
