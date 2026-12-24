"""Window statistics from saved metrics, preserving every target and label."""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

HISTOGRAMS = tuple(
    "atom:" + name
    for name in (
        "gpu_forward_seconds",
        "prefill_request_gpu_forward_seconds",
        "decode_batch_size",
        "decode_context_tokens",
        "prefill_batch_tokens",
        "prefill_context_tokens",
        "request_queue_time_seconds",
        "pd_kv_transfer_seconds",
        "pd_send_phase_seconds",
    )
)
COUNTERS = tuple(
    "atom:" + name
    for name in (
        "preemptions_total",
        "requests_finished_total",
        "prompt_tokens_total",
        "generation_tokens_total",
        "prefill_admission_stops_total",
        "prefill_admission_gate_seconds_total",
        "requests_deferred_free_seconds_total",
        "pd_admission_deferred_total",
        "prefix_cache_cached_tokens_total",
        "prefix_cache_offload_tokens_total",
    )
)
GAUGES = tuple(
    "atom:" + name
    for name in (
        "scheduler_requests",
        "scheduler_kv_cache_blocks",
        "pd_admission_pending_requests",
        "pd_admission_pending_kv_bytes",
        "requests_running",
        "requests_waiting",
        "requests_parked_kv_load",
        "requests_partial_prefill",
        "requests_deferred_free",
        "kv_cache_blocks_used",
        "kv_cache_blocks_free",
        "kv_cache_blocks_total",
        "kv_cache_blocks_indexed",
        "kv_cache_blocks_deferred_free",
        "kv_cache_usage_ratio",
    )
)
TYPES = {
    **dict.fromkeys(COUNTERS, "counter"),
    **dict.fromkeys(GAUGES, "gauge"),
    **{
        f"{name}_{field}": "counter"
        for name in HISTOGRAMS
        for field in ("sum", "count")
    },
}
_KEY = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?")
_LABEL = re.compile(
    r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\[\\"n])*)"\s*(?:,|$)'
)
_ESCAPE = re.compile(r'\\([\\"n])')


def series_key(raw: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Parse the complete Prometheus label set, rejecting partial or duplicate labels."""
    match = _KEY.fullmatch(raw)
    if match is None:
        raise ValueError("invalid metric key")
    name, rest = match.groups()
    labels, pos = {}, 0
    while rest and pos < len(rest):
        label = _LABEL.match(rest, pos)
        if label is None or label[1] in labels:
            raise ValueError("invalid or duplicate label")
        labels[label[1]] = _ESCAPE.sub(
            lambda m: "\n" if m[1] == "n" else m[1], label[2]
        )
        pos = label.end()
    return name, tuple(sorted(labels.items()))


def _number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None
    return float(value)


def summarize(records, t0, t1, *, targets=None, patterns=None, kinds=None):
    """Use complete consecutive target-scrape intervals with both endpoints in the window.

    A failed fetch, absent series, counter reset or conflicting duplicate rejects
    that interval. Gauge integrals hold the left sample until the right sample.
    """
    if not math.isfinite(t0) or not math.isfinite(t1) or t1 <= t0:
        raise ValueError("window end must be later than its finite start")
    kinds = {**TYPES, **(kinds or {})}
    targets = targets or {}
    patterns = patterns or list(TYPES)
    exact = {p for p in patterns if not any(c in p for c in "*?[")}
    globs = [p for p in patterns if p not in exact]
    by_target, diagnostics = defaultdict(dict), Counter()
    for row in records:
        if (
            not isinstance(row, dict)
            or (stamp := _number(row.get("t"))) is None
            or not isinstance(row.get("target"), str)
        ):
            diagnostics["malformed_records"] += 1
            continue
        if not t0 <= stamp <= t1:
            continue
        target = row["target"]
        payload = row.get("m") or {}
        if not isinstance(payload, dict):
            diagnostics["malformed_records"] += 1
            payload = {}
        values, invalid = {}, set()
        for raw, value in payload.items():
            try:
                key = series_key(raw)
            except (ValueError, TypeError):
                diagnostics["invalid_metric_keys"] += 1
                continue
            if key[0] not in exact and not any(
                fnmatch.fnmatchcase(key[0], p) for p in globs
            ):
                continue
            number = _number(value)
            if number is not None and kinds.get(key[0]) == "counter" and number < 0:
                number = None
            if number is None:
                invalid.add(key)
                diagnostics["invalid_metric_values"] += 1
            elif key in values:
                invalid.add(key)
                diagnostics["duplicate_series"] += 1
            else:
                values[key] = number
        for key in invalid:
            values.pop(key, None)
        sample = {"t": stamp, "values": values, "error": bool(row.get("error"))}
        previous = by_target[target].get(stamp)
        if previous is not None:
            diagnostics["duplicate_records"] += 1
            if previous != sample:
                diagnostics["conflicting_duplicate_records"] += 1
                sample = {"t": stamp, "values": {}, "error": True}
            else:
                continue
        by_target[target][stamp] = sample

    series, histograms, target_info = [], [], {}
    for target, indexed in sorted(by_target.items()):
        rows = [indexed[t] for t in sorted(indexed)]
        keys = sorted({key for row in rows for key in row["values"]})
        target_info[target] = {
            "metadata": targets.get(target),
            "scrapes": len(rows),
            "failed_or_conflicting_scrapes": sum(r["error"] for r in rows),
            "sample_bounds": [rows[0]["t"], rows[-1]["t"]],
            "dp_ranks": sorted(
                {dict(k[1])["dp_rank"] for k in keys if "dp_rank" in dict(k[1])}
            ),
            "missing_selected_exact_metrics": sorted(exact - {k[0] for k in keys}),
        }

        def intervals(required, counter_keys, rows=rows):
            usable, rejected = [], Counter()
            for left, right in pairwise(rows):
                if left["error"] or right["error"]:
                    rejected["failed_scrape"] += 1
                elif any(
                    k not in left["values"] or k not in right["values"]
                    for k in required
                ):
                    rejected["missing_or_invalid_series"] += 1
                elif any(right["values"][k] < left["values"][k] for k in counter_keys):
                    rejected["counter_decrease"] += 1
                else:
                    usable.append((left, right))
            return usable, dict(rejected)

        def support(valid, rejected):
            seconds = sum(b["t"] - a["t"] for a, b in valid)
            return {
                "status": "measured" if valid else "not measured",
                "intervals": len(valid),
                "covered_interval_s": seconds,
                "unmeasured_window_s": (t1 - t0) - seconds,
                "window_coverage_fraction": seconds / (t1 - t0),
                "max_interval_s": max(
                    (b["t"] - a["t"] for a, b in valid), default=None
                ),
                "rejected_intervals": rejected,
                "interval_bounds": [[a["t"], b["t"]] for a, b in valid],
            }

        for key in keys:
            name, pairs = key
            labels, kind = dict(pairs), kinds.get(name, "unknown")
            samples = [
                (r["t"], r["values"][key])
                for r in rows
                if not r["error"] and key in r["values"]
            ]
            valid, rejected = intervals([key], [key] if kind == "counter" else [])
            measure = support(valid, rejected)
            scope = (
                "dp_rank_label"
                if labels.get("dp_rank", "-1").isdigit()
                else "target_aggregate_or_unscoped"
            )
            if not labels and (name.startswith("atom:kv_cache_") or name in GAUGES):
                scope = "target_aggregate"
            item = {
                "target": target,
                "metric": name,
                "labels": labels,
                "scope": scope,
                "kind": kind,
                "samples": len(samples),
                "sample_bounds": [samples[0][0], samples[-1][0]] if samples else None,
                "min_sample": min((v for _, v in samples), default=None),
                "max_sample": max((v for _, v in samples), default=None),
                **measure,
            }
            seconds = measure["covered_interval_s"]
            if kind == "counter":
                delta = sum(b["values"][key] - a["values"][key] for a, b in valid)
                item.update(
                    delta=delta if valid else None,
                    rate_per_covered_s=delta / seconds if seconds else None,
                )
            elif kind == "gauge":
                integral = sum(a["values"][key] * (b["t"] - a["t"]) for a, b in valid)
                item.update(
                    integral_value_s=integral if valid else None,
                    time_weighted_mean=integral / seconds if seconds else None,
                )
            else:
                item.update(
                    status="untyped",
                    reason="declare --counter or --gauge to compute interval statistics",
                )
            series.append(item)

        for key in keys:
            name, pairs = key
            if (
                not name.endswith("_sum")
                or (count_key := (name[:-4] + "_count", pairs)) not in keys
            ):
                continue
            if kinds.get(name) != "counter" or kinds.get(count_key[0]) != "counter":
                continue
            valid, rejected = intervals([key, count_key], [key, count_key])
            consistent = []
            for left, right in valid:
                dc = right["values"][count_key] - left["values"][count_key]
                ds = right["values"][key] - left["values"][key]
                if dc == 0 and ds != 0:
                    rejected["sum_increased_without_count"] = (
                        rejected.get("sum_increased_without_count", 0) + 1
                    )
                else:
                    consistent.append((left, right))
            valid = consistent
            total = sum(b["values"][key] - a["values"][key] for a, b in valid)
            count = sum(
                b["values"][count_key] - a["values"][count_key] for a, b in valid
            )
            histograms.append(
                {
                    "target": target,
                    "family": name[:-4],
                    "labels": dict(pairs),
                    "sum_delta": total if valid else None,
                    "count_delta": count if valid else None,
                    "mean_in_metric_units": total / count if count else None,
                    **support(valid, rejected),
                }
            )

    present = {r["metric"] for r in series}
    return {
        "schema": "atom.sysprof.metrics-summary/1",
        "window": [t0, t1],
        "window_s": t1 - t0,
        "targets": target_info,
        "series": series,
        "histograms": histograms,
        "diagnostics": dict(diagnostics),
        "missing_exact_metrics": sorted(
            p for p in patterns if not any(c in p for c in "*?[") and p not in present
        ),
        "notes": [
            "Each target and complete label set is independent. Absent DP labels remain aggregate or unscoped.",
            "dp_rank is preserved literally. Some scheduler builds flatten DP and PP into this label. Verify topology before comparing families.",
            "Only complete consecutive scrape intervals inside the window are used. Window edges are excluded.",
            "Missing series, failed scrapes, conflicting duplicates and counter decreases reject their intervals.",
            "Counter rates use covered seconds. Hidden resets between scrapes cannot be detected.",
            "Gauge integrals assume the left value holds until the next scrape. Sample extrema may miss short events.",
            "Histogram means use joint sum/count intervals with identical full labels and native metric units.",
            "No ratios between forward time and decode rows are formed. Their labels and call populations can differ.",
            "Free KV blocks can be derived from evictable plus vacant only on matching target, other labels and scrape times. Separately covered means cannot be added.",
            "Missing selected metrics describe absent input. Every family need not apply to every target role.",
            "Malformed input may hide scrapes or restarts. Coverage seconds describe intervals between observed endpoints.",
        ],
    }


def analyze(run, t0, t1, **kwargs):
    from hostview.runsrc import open_run

    root = Path(run)
    src = open_run(root / "host" if (root / "host" / "run.json").is_file() else root)
    shift = src.shift(src.scrape_host())
    malformed, errors = [], []

    def records():
        for path in src.scrape_files():
            opener = gzip.open if path.suffix == ".gz" else open
            try:
                with opener(path, "rt") as stream:
                    for lineno, line in enumerate(stream, 1):
                        try:
                            row = json.loads(line)
                            if (
                                isinstance(row, dict)
                                and _number(row.get("t")) is not None
                            ):
                                row["t"] -= shift
                            yield row
                        except ValueError:
                            malformed.append({"path": str(path), "line": lineno})
            except (OSError, EOFError) as exc:
                errors.append({"path": str(path), "error": str(exc)})

    result = summarize(records(), t0, t1, targets=src.targets_json(), **kwargs)
    result.update(
        run=str(src.root),
        scrape_clock_offset_s=shift,
        source_files=list(map(str, src.scrape_files())),
        malformed_json_lines=malformed,
        input_errors=errors,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    return result


def render(result):
    lines = [
        "# Metrics by target and complete labels",
        "",
        f"Selected window duration is {result['window_s']:.3f} seconds.",
        "",
        "| Target | Metric | Labels | Scope | Value | Covered s |",
        "|---|---|---|---|---|---:|",
    ]
    for row in result["series"]:
        value = (
            row.get("rate_per_covered_s")
            if row["kind"] == "counter"
            else row.get("time_weighted_mean")
        )
        value = "unmeasured" if value is None else f"{value:.6g}"
        metric = row["metric"] + (" rate/s" if row["kind"] == "counter" else " mean")
        labels = json.dumps(row["labels"], sort_keys=True).replace("|", "/")
        lines.append(
            f"| {row['target']} | {metric} | {labels} | {row['scope']} | {value} | {row['covered_interval_s']:.3f} |"
        )
    lines += [
        "",
        "## Histogram means",
        "",
        "| Target | Family | Labels | Mean in native units | Count | Covered s |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in result["histograms"]:
        mean = row["mean_in_metric_units"]
        value = "unmeasured" if mean is None else f"{mean:.6g}"
        lines.append(
            f"| {row['target']} | {row['family']} | {json.dumps(row['labels'], sort_keys=True)} | {value} | "
            f"{row['count_delta']} | {row['covered_interval_s']:.3f} |"
        )
    lines += [
        "",
        "## Measurement limits",
        "",
        *(f"- {note}" for note in result["notes"]),
    ]
    lines += [
        "",
        "## Input diagnostics",
        "",
        f"Malformed JSON lines total {len(result.get('malformed_json_lines', []))}.",
        f"Unreadable input files total {len(result.get('input_errors', []))}.",
    ]
    for name, count in sorted(result["diagnostics"].items()):
        lines.append(f"- `{name}` counted {count}.")
    for error in result.get("input_errors", []):
        lines.append(f"- `{error['path']}` could not be read ({error['error']}).")
    if result["missing_exact_metrics"]:
        lines += [
            "",
            "Missing selected metrics are "
            + ", ".join(result["missing_exact_metrics"])
            + ".",
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--point")
    parser.add_argument("--window-from", type=float)
    parser.add_argument("--window-to", type=float)
    parser.add_argument("--skip-s", type=float, default=0)
    parser.add_argument(
        "--metric", action="append", help="metric name or glob, repeatable"
    )
    parser.add_argument(
        "--counter", action="append", default=[], help="exact additional counter name"
    )
    parser.add_argument(
        "--gauge", action="append", default=[], help="exact additional gauge name"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.point:
            from hostview.runsrc import open_run

            root = (
                args.run / "host"
                if (args.run / "host" / "run.json").is_file()
                else args.run
            )
            t0, t1 = open_run(root).window(args.point)
        elif args.window_from is not None and args.window_to is not None:
            t0, t1 = args.window_from, args.window_to
        else:
            parser.error("give --point or both window endpoints")
        if set(args.counter) & set(args.gauge):
            parser.error("a metric cannot be both counter and gauge")
        kinds = {
            **dict.fromkeys(args.counter, "counter"),
            **dict.fromkeys(args.gauge, "gauge"),
        }
        patterns = [*(args.metric or TYPES), *kinds]
        result = analyze(args.run, t0 + args.skip_s, t1, patterns=patterns, kinds=kinds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
