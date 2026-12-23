"""Summarize native Store latency histograms on jointly valid scrape intervals."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from hostview.metrics_summary import _number, series_key

FAMILIES = (
    "mooncake_transfer_batch_put_latency",
    "mooncake_transfer_batch_get_latency",
    "mooncake_client_rpc_latency",
    "mooncake_transfer_read_operation_latency",
    "mooncake_transfer_write_operation_latency",
)
STATIC_FAMILIES = frozenset(FAMILIES[:2])
THRESHOLDS_US = (100_000, 1_000_000)


def _component(raw, static_client_mode):
    name, labels = series_key(raw)
    for suffix in ("_bucket", "_sum", "_count"):
        if name.endswith(suffix) and name[: -len(suffix)] in FAMILIES:
            family = name[: -len(suffix)]
            fields = dict(labels)
            if suffix == "_bucket":
                bound = float(fields.pop("le"))
                if math.isnan(bound) or bound < 0:
                    raise ValueError("invalid latency bound")
            else:
                if "le" in fields:
                    raise ValueError("le on a non-bucket component")
                bound = None
            alias = False
            if (
                static_client_mode is not None
                and family in STATIC_FAMILIES
                and suffix == "_bucket"
                and fields == {"client_mode": static_client_mode}
            ):
                # This opt-in handles the verified static YLT exporter schema.
                # Dynamic RPC and operation labels always retain full identity.
                fields = {}
                alias = True
            return (family, tuple(sorted(fields.items()))), (suffix[1:], bound), alias
    return None


def _sum_within_buckets(total, bounds, cumulative):
    """Check the attainable sum interval, allowing floating serialization error."""
    previous_count, previous_bound = 0.0, 0.0
    lower, upper = 0.0, 0.0
    for bound, count in zip(bounds, cumulative):
        population = count - previous_count
        if population:
            lower += population * previous_bound
            upper += population * bound
        previous_count, previous_bound = count, bound
    # At an open lower boundary the limit may round to the boundary itself.
    # This is a plausibility check, not proof of an atomic exporter snapshot.
    scale = max(
        abs(total), abs(lower), abs(upper) if math.isfinite(upper) else 0.0, 1.0
    )
    tolerance = max(1e-6, 32 * math.ulp(scale))
    return total + tolerance >= lower and (
        not math.isfinite(upper) or total - tolerance <= upper
    )


def _invalid_sample(values, required, bounds):
    if not required <= values.keys():
        return "missing_components"
    if any(_number(values[key]) is None or values[key] < 0 for key in required):
        return "invalid_values"
    count = values[("count", None)]
    buckets = [values[("bucket", b)] for b in bounds]
    if not count.is_integer() or any(not value.is_integer() for value in buckets):
        return "noninteger_counts"
    if any(a > b for a, b in pairwise(buckets)):
        return "nonmonotonic_buckets"
    if buckets[-1] != count:
        return "infinite_bucket_count_mismatch"
    if not _sum_within_buckets(values[("sum", None)], bounds, buckets):
        return "sum_outside_bucket_bounds"
    return None


def _quantile_bounds(bounds, counts, count, q):
    if not count:
        return None
    rank, lower = math.ceil(count * q), 0.0
    for index, (upper, cumulative) in enumerate(zip(bounds, counts)):
        if cumulative >= rank:
            return {
                "lower_us": lower,
                "upper_us": upper if math.isfinite(upper) else None,
                "lower_inclusive": index == 0,
                "upper_inclusive": math.isfinite(upper),
                "overflow": not math.isfinite(upper),
            }
        lower = upper
    raise ValueError("infinite bucket did not contain the quantile")


def summarize(records, t0, t1, *, static_client_mode=None):
    """Keep targets and label groups separate. Return bucket bounds, without interpolation."""
    if not math.isfinite(t0) or not math.isfinite(t1) or t1 <= t0:
        raise ValueError("invalid histogram window")
    indexed, diagnostics = defaultdict(dict), Counter()
    aliased = set()
    for row in records:
        if (
            not isinstance(row, dict)
            or _number(row.get("t")) is None
            or not isinstance(row.get("target"), str)
        ):
            diagnostics["malformed_records"] += 1
            continue
        stamp, target = row["t"], row["target"]
        if not t0 <= stamp <= t1:
            continue
        payload = row.get("m") or {}
        error = bool(row.get("error"))
        if not isinstance(payload, dict):
            payload, error = {}, True
        groups, invalid = defaultdict(dict), set()
        for raw, value in payload.items():
            try:
                component = _component(raw, static_client_mode)
                if component is None:
                    continue
                group, key, alias = component
            except (ValueError, TypeError, KeyError, OverflowError):
                # A malformed metric may be relevant. Reject this scrape rather
                # than bridge an interval across data whose identity is unknown.
                diagnostics["invalid_metric_keys"] += 1
                error = True
                continue
            if alias:
                aliased.add((target, group))
            if key in groups[group]:
                invalid.add(group)
                diagnostics["duplicate_components"] += 1
            groups[group][key] = _number(value)
        for group in invalid:
            groups[group] = {}
        sample = {"error": error, "groups": dict(groups)}
        previous = indexed[target].get(stamp)
        if previous is not None:
            diagnostics["duplicate_records"] += 1
            if previous != sample:
                diagnostics["conflicting_duplicate_records"] += 1
                sample = {"error": True, "groups": {}}
        indexed[target][stamp] = sample

    results = []
    for target, samples in sorted(indexed.items()):
        rows = [(t, samples[t]) for t in sorted(samples)]
        groups = sorted({g for _, row in rows for g in row["groups"]})
        for group in groups:
            family, labels = group
            bounds = sorted(
                {
                    key[1]
                    for _, row in rows
                    for key in row["groups"].get(group, {})
                    if key[0] == "bucket"
                }
            )
            ambiguous = (target, group) in aliased and any(
                other_family == family and other_labels != labels
                for other_family, other_labels in groups
            )
            required = {
                ("sum", None),
                ("count", None),
                *(("bucket", b) for b in bounds),
            }
            rejected, intervals = Counter(), []
            deltas = dict.fromkeys(required, 0.0)
            for (ta, a), (tb, b) in pairwise(rows):
                left, right = a["groups"].get(group, {}), b["groups"].get(group, {})
                reason = (
                    "static_label_ambiguity"
                    if ambiguous
                    else (
                        "failed_scrape"
                        if a["error"] or b["error"]
                        else (
                            "missing_infinite_bucket"
                            if not bounds or bounds[-1] != math.inf
                            else _invalid_sample(left, required, bounds)
                            or _invalid_sample(right, required, bounds)
                        )
                    )
                )
                if reason is None:
                    delta = {key: right[key] - left[key] for key in required}
                    cumulative = [delta[("bucket", v)] for v in bounds]
                    if any(value < 0 for value in delta.values()):
                        reason = "counter_decrease"
                    elif any(a > b for a, b in pairwise(cumulative)):
                        reason = "nonmonotonic_bucket_deltas"
                    elif delta[("count", None)] == 0 and delta[("sum", None)] != 0:
                        reason = "sum_increased_without_count"
                    elif not _sum_within_buckets(
                        delta[("sum", None)], bounds, cumulative
                    ):
                        reason = "sum_delta_outside_bucket_bounds"
                if reason is not None:
                    rejected[reason] += 1
                    continue
                intervals.append([ta, tb])
                for key, value in delta.items():
                    deltas[key] += value
            covered = sum(b - a for a, b in intervals)
            count, total = deltas[("count", None)], deltas[("sum", None)]
            bucket_counts = [deltas[("bucket", b)] for b in bounds]
            tails = []
            for threshold in THRESHOLDS_US:
                available = bool(intervals) and threshold in bounds
                n = count - deltas[("bucket", threshold)] if available else None
                tails.append(
                    {
                        "greater_than_us": threshold,
                        "count": n,
                        "fraction": n / count if available and count else None,
                    }
                )
            results.append(
                {
                    "target": target,
                    "family": family,
                    "labels": dict(labels),
                    "unit": "us",
                    "static_label_adapter": (
                        static_client_mode if (target, group) in aliased else None
                    ),
                    "status": "measured" if intervals else "not measured",
                    "count_delta": count if intervals else None,
                    "sum_delta_us": total if intervals else None,
                    "mean_us": total / count if intervals and count else None,
                    "quantile_bounds": {
                        str(q): (
                            _quantile_bounds(bounds, bucket_counts, count, q)
                            if intervals
                            else None
                        )
                        for q in (0.5, 0.9, 0.99)
                    },
                    "tails": tails,
                    "bucket_deltas": (
                        [
                            {"le_us": b if math.isfinite(b) else "+Inf", "count": n}
                            for b, n in zip(bounds, bucket_counts)
                        ]
                        if intervals
                        else []
                    ),
                    "interval_bounds": intervals,
                    "covered_interval_s": covered,
                    "window_coverage_fraction": covered / (t1 - t0),
                    "max_interval_s": max((b - a for a, b in intervals), default=None),
                    "rejected_intervals": dict(rejected),
                }
            )
    return {
        "schema": "atom.sysprof.native-histograms/1",
        "window": [t0, t1],
        "histograms": results,
        "diagnostics": dict(diagnostics),
        "notes": [
            "Each histogram uses joint sum, count and all bucket intervals on one target and full label set.",
            "The optional static-client-mode adapter applies only to the two named transfer batch families.",
            "Quantiles are bucket bounds in microseconds. No within-bucket interpolation is performed.",
            "Failed scrapes, missing components, conflicting duplicates, resets, inconsistent buckets and impossible latency sums reject intervals.",
            "Hidden resets and unrecorded scrapes cannot be recovered. Sample intervals may span gaps in collection.",
            "These aggregates cannot associate an RPC, transfer and operation with a particular save request.",
            "RPC populations include calls outside puts. Operation and transfer durations must not be subtracted to infer a causal wait.",
        ],
    }


def analyze(run, t0, t1, *, static_client_mode=None):
    from hostview.runsrc import open_run

    root = Path(run)
    src = open_run(root / "host" if (root / "host/run.json").is_file() else root)
    shift = src.shift(src.scrape_host())
    malformed, errors = [], []

    def records():
        for path in src.scrape_files():
            opener = gzip.open if path.suffix == ".gz" else open
            try:
                with opener(path, "rt") as stream:
                    for line_number, line in enumerate(stream, 1):
                        try:
                            row = json.loads(line)
                            if (
                                isinstance(row, dict)
                                and _number(row.get("t")) is not None
                            ):
                                row["t"] -= shift
                            yield row
                        except ValueError:
                            malformed.append({"path": str(path), "line": line_number})
            except (OSError, EOFError) as exc:
                errors.append({"path": str(path), "error": str(exc)})

    result = summarize(records(), t0, t1, static_client_mode=static_client_mode)
    result.update(
        run=str(src.root),
        targets=src.targets_json(),
        scrape_clock_offset_s=shift,
        source_files=list(map(str, src.scrape_files())),
        malformed_json_lines=malformed,
        input_errors=errors,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--point")
    parser.add_argument("--window-from", type=float)
    parser.add_argument("--window-to", type=float)
    parser.add_argument(
        "--static-client-mode", help="explicit static YLT exporter bucket-label adapter"
    )
    args = parser.parse_args(argv)
    try:
        if args.point:
            from hostview.runsrc import open_run

            root = (
                args.run / "host"
                if (args.run / "host/run.json").is_file()
                else args.run
            )
            t0, t1 = open_run(root).window(args.point)
        elif args.window_from is not None and args.window_to is not None:
            t0, t1 = args.window_from, args.window_to
        else:
            parser.error("give --point or both window endpoints")
        result = analyze(args.run, t0, t1, static_client_mode=args.static_client_mode)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
