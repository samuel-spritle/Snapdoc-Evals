"""Rendering: console tables, markdown and CSV.

No third-party table library -- the harness should run on a bare box.  Every
renderer takes :class:`~Evals.scoring.ScoreReport` objects, so the same
numbers drive the terminal output, the markdown you paste into a PR and the
CSV you hand to a spreadsheet.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .scoring import ScoreReport

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def _pct(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def _num(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]],
           align_right: Sequence[bool] | None = None) -> str:
    if not rows:
        return "(no rows)"
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    right = align_right or [False] + [True] * (len(headers) - 1)

    def line(cells: Sequence[Any], bold: bool = False) -> str:
        out = []
        for i, cell in enumerate(cells):
            text = str(cell)
            out.append(text.rjust(widths[i]) if right[i] else text.ljust(widths[i]))
        rendered = "  ".join(out)
        return f"{BOLD}{rendered}{RESET}" if bold else rendered

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([line(headers, bold=True), sep, *[line(r) for r in rows]])


def render_report(report: ScoreReport, *, show_breakdowns: bool = True,
                  show_diagnostics: bool = True, color: bool = True) -> str:
    acc, speed, rob, cost = report.accuracy, report.speed, report.robustness, report.cost
    ci_low, ci_high = acc["wer_ci95"]

    out: list[str] = []
    out.append("")
    excluded = acc.get("n_excluded_failures", 0)
    scope = f"{report.n_samples} utterances"
    if excluded:
        scope = (f"{acc['n_scored']}/{report.n_samples} utterances scored, "
                 f"{excluded} failed requests excluded")
    out.append(f"{BOLD}{report.model}{RESET}  on  {BOLD}{report.dataset}{RESET}"
               f"   ({scope}, {speed['audio_seconds'] / 60:.1f} min audio)")
    out.append(f"{DIM}normalizer={report.meta['normalizer']}  "
               f"concurrency={report.meta['concurrency']}  "
               f"started={report.meta['started_at']}{RESET}")
    out.append("")

    headline = [
        ("WER (corpus)", _pct(acc["wer"]), f"95% CI {_pct(ci_low)} - {_pct(ci_high)}"),
        ("avg WER (per utt)", _pct(acc["avg_wer"]), f"median {_pct(acc['median_wer'])}, p90 {_pct(acc['p90_wer'])}"),
        ("RTFx (throughput)", _num(speed["rtfx"], 1) + "x", f"{speed['audio_seconds']:.0f}s audio in {speed['wall_seconds']:.1f}s wall"),
        ("RTFx (single stream)", _num(speed["rtfx_stream"], 1) + "x", f"median utt {_num(speed['rtfx_median_utt'], 1)}x, p10 {_num(speed['rtfx_p10_utt'], 1)}x"),
    ]
    out.append(_table(["metric", "value", "detail"],
                      [[k, v, d] for k, v, d in headline],
                      align_right=[False, True, False]))
    out.append("")

    out.append(f"{BOLD}Accuracy{RESET}")
    out.append(_table(
        ["metric", "value", "metric", "value"],
        [
            ["CER", _pct(acc["cer"]), "MER", _pct(acc["mer"])],
            ["sentence error rate", _pct(acc["sentence_error_rate"]), "WIL", _pct(acc["wil"])],
            ["substitution rate", _pct(acc["substitution_rate"]), "deletion rate", _pct(acc["deletion_rate"])],
            ["insertion rate", _pct(acc["insertion_rate"]), "clean utterances", f"{acc['utterances_wer_zero']}/{acc.get('n_scored', report.n_samples)}"],
            ["WER unnormalized", _pct(acc["wer_unnormalized"]), "normalization gain", _pct(acc["normalization_gain"])],
        ],
        align_right=[False, True, False, True]))
    out.append("")

    out.append(f"{BOLD}Latency{RESET}")
    latency_rows = [
        ["mean", _num(speed["latency_mean_s"], 3) + "s", "p50", _num(speed["latency_p50_s"], 3) + "s"],
        ["p90", _num(speed["latency_p90_s"], 3) + "s", "p95", _num(speed["latency_p95_s"], 3) + "s"],
        ["p99", _num(speed["latency_p99_s"], 3) + "s", "max", _num(speed["latency_max_s"], 3) + "s"],
        ["faster than realtime", _pct(speed["faster_than_realtime_rate"], 1),
         "utt/min", _num(speed["utterances_per_minute"], 1)],
    ]
    if "ttfb_mean_s" in speed:
        latency_rows.append(["TTFB mean", _num(speed["ttfb_mean_s"], 3) + "s",
                             "TTFB p90", _num(speed["ttfb_p90_s"], 3) + "s"])
    out.append(_table(["metric", "value", "metric", "value"], latency_rows,
                      align_right=[False, True, False, True]))
    out.append("")

    out.append(f"{BOLD}Robustness{RESET}")
    rob_rows = [
        ["failures", _pct(rob["failure_rate"], 1), "empty outputs", _pct(rob["empty_hypothesis_rate"], 1)],
        ["runaway (hyp>2x ref)", _pct(rob["runaway_rate"], 1), "truncated (hyp<0.5x ref)", _pct(rob["truncation_rate"], 1)],
        ["looping outputs", _pct(rob["looping_rate"], 1), "mean length ratio", _num(rob["mean_length_ratio"], 3)],
        ["insertions / errors", _pct(rob["insertion_share_of_errors"], 1),
         "deletions / errors", _pct(rob["deletion_share_of_errors"], 1)],
    ]
    if "keyword_recall" in rob:
        rob_rows.append(["keyword recall", _pct(rob["keyword_recall"], 1),
                         "keywords scored", str(rob["keyword_total"])])
    out.append(_table(["metric", "value", "metric", "value"], rob_rows,
                      align_right=[False, True, False, True]))

    if cost:
        out.append("")
        out.append(f"{BOLD}Cost{RESET}")
        cost_rows = [[k.replace("_", " "), _num(v, 4) if isinstance(v, float) else str(v)]
                     for k, v in cost.items()]
        out.append(_table(["metric", "value"], cost_rows))

    if show_breakdowns and report.breakdowns:
        for key, buckets in report.breakdowns.items():
            out.append("")
            out.append(f"{BOLD}Breakdown by {key}{RESET}")
            out.append(_table(
                ["group", "n", "WER", "avg WER", "audio(s)", "RTFx", "p90 lat"],
                [[bucket, str(b["n"]), _pct(b["wer"]), _pct(b["avg_wer"]),
                  _num(b["audio_seconds"], 1), _num(b["rtfx_stream"], 1),
                  _num(b["latency_p90_s"], 2)] for bucket, b in buckets.items()]))

    if show_diagnostics:
        diag = report.diagnostics
        if diag["top_confusions"]:
            out.append("")
            out.append(f"{BOLD}Top confusions{RESET} {DIM}(reference -> hypothesis){RESET}")
            out.append(_table(["reference", "hypothesis", "count"],
                              [[c["reference"], c["hypothesis"], str(c["count"])]
                               for c in diag["top_confusions"][:10]]))
        if diag["worst_utterances"]:
            out.append("")
            out.append(f"{BOLD}Worst utterances{RESET}")
            for item in diag["worst_utterances"][:5]:
                out.append(f"  {item['id']}  WER {_pct(item['wer'], 1)}  ({item['duration']}s)")
                out.append(f"    {DIM}ref:{RESET} {item['reference'][:160]}")
                out.append(f"    {DIM}hyp:{RESET} {item['hypothesis'][:160]}")
    out.append("")

    text = "\n".join(out)
    if not color:
        for code in (BOLD, DIM, RESET):
            text = text.replace(code, "")
    return text


def render_comparison(reports: Sequence[ScoreReport], sort_by: str = "wer",
                      color: bool = True) -> str:
    """Leaderboard across models (and datasets) -- the shape of the Open ASR
    Leaderboard: accuracy first, speed next to it, so neither can be read
    alone."""
    rows = []
    for report in reports:
        acc, speed, rob = report.accuracy, report.speed, report.robustness
        rows.append({
            "model": report.model,
            "dataset": report.dataset,
            "n": report.n_samples,
            "wer": acc["wer"],
            "avg_wer": acc["avg_wer"],
            "cer": acc["cer"],
            "rtfx": speed["rtfx"],
            "rtfx_stream": speed["rtfx_stream"],
            "p90_lat": speed["latency_p90_s"],
            "fail": rob["failure_rate"],
            "hallu": rob["runaway_rate"],
        })
    reverse = sort_by in ("rtfx", "rtfx_stream")
    rows.sort(key=lambda r: (float("inf") if math.isnan(r[sort_by]) else r[sort_by]),
              reverse=reverse)
    table = _table(
        ["model", "dataset", "n", "WER", "avg WER", "CER", "RTFx", "RTFx/stream", "p90 lat", "fail", "runaway"],
        [[r["model"], r["dataset"], str(r["n"]), _pct(r["wer"]), _pct(r["avg_wer"]),
          _pct(r["cer"]), _num(r["rtfx"], 1), _num(r["rtfx_stream"], 1),
          _num(r["p90_lat"], 2), _pct(r["fail"], 1), _pct(r["hallu"], 1)] for r in rows])
    if not color:
        for code in (BOLD, DIM, RESET):
            table = table.replace(code, "")
    return table


def render_markdown(reports: Sequence[ScoreReport]) -> str:
    header = ("| model | dataset | n | WER | avg WER | CER | RTFx | RTFx/stream | "
              "p90 latency | failures |")
    sep = "|" + "---|" * 10
    lines = [header, sep]
    for r in reports:
        lines.append(
            f"| {r.model} | {r.dataset} | {r.n_samples} | {_pct(r.accuracy['wer'])} | "
            f"{_pct(r.accuracy['avg_wer'])} | {_pct(r.accuracy['cer'])} | "
            f"{_num(r.speed['rtfx'], 1)} | {_num(r.speed['rtfx_stream'], 1)} | "
            f"{_num(r.speed['latency_p90_s'], 2)}s | {_pct(r.robustness['failure_rate'], 1)} |")
    return "\n".join(lines)


def write_utterance_csv(report: ScoreReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "duration", "wer", "cer", "ref_words", "hyp_words",
              "substitutions", "deletions", "insertions", "latency_s", "ttfb_s",
              "rtfx", "length_ratio", "is_empty", "is_runaway", "is_truncated",
              "is_looping", "error", "reference", "hypothesis"]
    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for utt in report.utterances:
            row = {k: getattr(utt, k) for k in fields}
            writer.writerow(row)
    return p


def write_json(report: ScoreReport, path: str | Path, include_utterances: bool = True) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(include_utterances), indent=2, ensure_ascii=False,
                            default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)),
                 encoding="utf-8")
    return p
