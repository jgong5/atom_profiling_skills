# SPDX-License-Identifier: MIT
"""Store save latency and put tails from recorded worker logs.

Completion logs identify rank-save operations. One save can contain several
native batches. The submitted-to-method-start residual includes executor,
thread scheduling and GIL wait. Native phase attribution needs client metrics
and per-batch correlation in addition to these records.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

MARK = "[OFFLOAD-SAVE-PROF]"
KV = re.compile(r"(\w+)=(\S+)")
FLOATS = (
    "exists_ms",
    "pack_ms",
    "put_ms",
    "store_ms",
    "total_ms",
    "wall_ms",
    "slot_wait_ms",
    "pack_gpu_ms",
)
INTS = (
    "chunks",
    "held_chunks",
    "put_chunks",
    "put_bytes",
    "windows",
    "segments",
    "pieces",
)


def stats(values):
    values = sorted(values)
    n = len(values)
    return {
        "n": n,
        "sum": sum(values) if n else None,
        "mean": sum(values) / n if n else None,
        **{
            f"p{p}": values[min(n - 1, int(n * p / 100))] if n else None
            for p in (50, 90, 99)
        },
        "max": values[-1] if n else None,
    }


def parse_saves(pairs, t0, t1):
    rows, invalid = [], 0
    for stamp, line in pairs:
        if MARK not in line or not t0 <= stamp < t1:
            continue
        raw = dict(KV.findall(line[line.index(MARK) :]))
        row = {
            "t": stamp,
            **{
                k: raw[k]
                for k in ("rank", "req", "status", "path", "dp_rank", "pid")
                if k in raw
            },
        }
        try:
            for field in FLOATS + INTS:
                if field in raw:
                    row[field] = (float if field in FLOATS else int)(raw[field])
                    if not math.isfinite(row[field]) or row[field] < 0:
                        raise ValueError(field)
            if not {"rank", "req", "status", "total_ms"} <= row.keys():
                raise ValueError("missing required fields")
        except ValueError:
            invalid += 1
            continue
        rows.append(row)
    return rows, invalid


def summarize(rows, t0, t1, invalid=0):
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
        raise ValueError("the end of the window must follow its start")
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row.get("dp_rank", "unrecorded"),
                row["rank"],
                row.get("pid", "unrecorded"),
                row.get("path", "unrecorded"),
            )
        ].append(row)
    per_rank_path = []
    for (dp_rank, rank, pid, path), selected in sorted(groups.items()):
        fields = {
            name: stats(r[name] for r in selected if name in r)
            for name in FLOATS + INTS
        }
        put = [r for r in selected if "put_ms" in r]
        put_sum = sum(r["put_ms"] for r in put)
        tails = []
        for threshold in (100, 1000):
            slow = [r for r in put if r["put_ms"] > threshold]
            tails.append(
                {
                    "above_ms": threshold,
                    "count": len(slow),
                    "statuses": dict(Counter(r["status"] for r in slow)),
                    "put_sum_ms": sum(r["put_ms"] for r in slow),
                    "fraction_of_put_sum": sum(r["put_ms"] for r in slow) / put_sum
                    if put_sum
                    else None,
                }
            )
        residual = [
            r["wall_ms"] - r["total_ms"]
            for r in selected
            if path == "save_thread"
            and "wall_ms" in r
            and r["wall_ms"] >= r["total_ms"]
        ]
        bad_residual = sum(
            path == "save_thread" and "wall_ms" in r and r["wall_ms"] < r["total_ms"]
            for r in selected
        )
        wall = sum(
            r["wall_ms"]
            for r in selected
            if path == "save_thread"
            and "wall_ms" in r
            and r["wall_ms"] >= r["total_ms"]
        )
        per_rank_path.append(
            {
                "rank": rank,
                "dp_rank": dp_rank,
                "pid": pid,
                "path": path,
                "count": len(selected),
                "statuses": dict(Counter(r["status"] for r in selected)),
                "fields": fields,
                "put_tails": tails,
                "successful_put_ms": stats(
                    r["put_ms"] for r in put if r["status"] == "ok"
                ),
                "failed_put_ms": stats(r["put_ms"] for r in put if r["status"] != "ok"),
                "submitted_to_method_start_ms": stats(residual),
                "residual_status": "measured" if residual else "not measured",
                "residual_fraction_of_wall": sum(residual) / wall if wall else None,
                "invalid_residual_rows": bad_residual,
                "top_put_examples": sorted(put, key=lambda r: -r["put_ms"])[:10],
            }
        )
    return {
        "schema": "atom.sysprof.storeput/1",
        "status": "measured" if rows else "not measured",
        "reason": None
        if rows
        else "no usable OFFLOAD-SAVE-PROF records in this window",
        "window": [t0, t1],
        "rank_save_operations": len(rows),
        "invalid_rows": invalid,
        "per_rank_path": per_rank_path,
        "native_attribution": {
            "status": "not measured",
            "reason": "save totals have no per-native-batch phase correlation",
        },
        "measurement_notes": [
            "Records are selected by completion log timestamp in [start, end).",
            "Log timestamps have one-second resolution. Processing may begin before the window.",
            "Percentiles use sorted[min(n-1, floor(p*n))]. Each sample is one rank-save operation.",
            "Submitted-to-method-start includes executor, host scheduling, GIL waits and the method entry stream setup.",
            "Behind-forward slot_wait_ms spans submission through the last piece enqueue.",
            "put_bytes is successful-return payload. It does not measure actual link traffic.",
            "Summed host durations do not measure GPU occupancy or prove bandwidth saturation.",
            "PP stages and DP ranks can reuse a rank label. Preserve instance and PID in future logs.",
        ],
    }


NATIVE_FAMILIES = (
    "mooncake_transfer_write_operation_latency",
    "mooncake_transfer_batch_put_latency",
    "mooncake_client_rpc_latency",
)
_NATIVE = re.compile(r"(" + "|".join(NATIVE_FAMILIES) + r")_(count|sum)(\{.*\})?$")
_LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def native_summary(src, t0, t1):
    """Independent histogram deltas per client and label set, in microseconds.

    No subtraction between families or p99 values is valid without matched
    call populations. Keep each observation's own count and time interval.
    """
    samples = defaultdict(list)
    errors = Counter()
    malformed = 0
    shift = src.shift(src.scrape_host())
    seen = set()
    for path in src.scrape_files():
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    stamp = float(row["t"]) - shift
                    target = row["target"]
                except (ValueError, KeyError, TypeError):
                    malformed += 1
                    continue
                if not math.isfinite(stamp) or not t0 <= stamp <= t1:
                    continue
                if (target, stamp) in seen:
                    continue
                seen.add((target, stamp))
                if "error" in row:
                    errors[target] += 1
                    continue
                values = defaultdict(dict)
                for name, value in (row.get("m") or {}).items():
                    match = _NATIVE.fullmatch(name)
                    if match is None:
                        continue
                    family, field, labels = match.groups()
                    label_pairs = tuple(sorted(_LABEL.findall(labels or "")))
                    label_map = dict(label_pairs)
                    if (
                        family == NATIVE_FAMILIES[0]
                        and label_map.get("op_name") != "batch_put_from"
                    ):
                        continue
                    if family == NATIVE_FAMILIES[2] and label_map.get(
                        "rpc_name"
                    ) not in ("BatchPutStart", "BatchPutEnd", "BatchPutRevoke"):
                        continue
                    if (
                        isinstance(value, (int, float))
                        and math.isfinite(value)
                        and value >= 0
                    ):
                        values[(family, label_pairs)][field] = value
                for (family, labels), values_pair in values.items():
                    samples[(target, family, labels)].append((stamp, values_pair))
    summaries = []
    for (target, family, labels), rows in sorted(samples.items()):
        rows.sort(key=lambda row: row[0])
        count = total_us = seconds = 0.0
        rejected = intervals = 0
        max_gap = 0.0
        for (start, previous), (end, current) in itertools.pairwise(rows):
            if set(previous) != {"count", "sum"} or set(current) != {"count", "sum"}:
                rejected += 1
                continue
            dc, ds = (
                current["count"] - previous["count"],
                current["sum"] - previous["sum"],
            )
            if end <= start or dc < 0 or ds < 0 or (dc == 0 and ds != 0):
                rejected += 1
                continue
            count += dc
            total_us += ds
            seconds += end - start
            max_gap = max(max_gap, end - start)
            intervals += 1
        summaries.append(
            {
                "target": target,
                "family": family,
                "labels": dict(labels),
                "status": "measured" if intervals else "not measured",
                "calls": count,
                "sum_ms": total_us / 1000,
                "mean_ms": total_us / count / 1000 if count else None,
                "intervals": intervals,
                "covered_interval_s": seconds,
                "max_interval_s": max_gap,
                "rejected_intervals": rejected,
                "sample_bounds": [rows[0][0], rows[-1][0]],
                "failed_fetches": errors[target],
            }
        )
    targets = src.targets_json()
    return {
        "status": "measured"
        if any(r["intervals"] for r in summaries)
        else "not measured",
        "families": summaries,
        "malformed_scrape_rows": malformed,
        "client_targets": {
            name: {k: value.get(k) for k in ("kind", "node", "role", "keep", "scraped")}
            for name, value in targets.items()
            if value.get("kind") == "mooncake_client"
        },
        "reason": None
        if summaries
        else "no matching native client histogram series retained",
        "notes": [
            "Native histogram units are microseconds in Mooncake ffee58f0. Verify units when upgrading.",
            "Only complete monotonic intervals with both endpoints inside the window are summed.",
            "Families retain separate call populations. They include no per-save correlation.",
            "Histograms include supported failed operations. Success-only native tails remain unmeasured.",
            "Scrape intervals can bridge failed fetches. Counters cannot reveal a reset hidden by later growth.",
        ],
    }


def analyze(run, t0, t1, server="prefill", point=None):
    from hostview import source_digest
    from hostview.runsrc import open_run

    src = open_run(run)
    log = src.log(server, point)
    if log is None or log.fmt != "atom":
        result = summarize([], t0, t1)
        result["reason"] = f"no readable ATOM-format log for {server}"
    else:
        # LF preserves embedded CR from progress bars within a single record.
        with log.path.open(errors="replace", newline="\n") as stream:
            rows, invalid = parse_saves(log.stamped(stream, MARK), t0, t1)
        result = summarize(rows, t0, t1, invalid)
        result["source_log"] = str(log.path)
        result["log_clock"] = {"offset_s": log.offset, "zone": log.zone}
    result["analysis_source_digest"] = source_digest()
    result["server"] = server
    result["native_histograms"] = native_summary(src, t0, t1)
    return result


def render(result):
    out = ["# Store save analysis", "", f"Measurement status is {result['status']}."]
    if result.get("reason"):
        out.extend(["", result["reason"]])
    for row in result["per_rank_path"]:
        fields = row["fields"]

        def show(value):
            return "unmeasured" if value is None else f"{value:.3f}"

        out.extend(
            [
                "",
                f"## DP {row['dp_rank']} rank {row['rank']} PID {row['pid']} with {row['path']}",
                "",
                f"Recorded {row['count']} completed save operations.",
                "",
                "| Duration | Mean ms | p90 ms | p99 ms |",
                "|---|---:|---:|---:|",
            ]
        )
        for key in ("wall_ms", "total_ms", "pack_ms", "put_ms"):
            value = fields[key]
            out.append(
                f"| {key} | {show(value['mean'])} | {show(value['p90'])} | {show(value['p99'])} |"
            )
        value = row["submitted_to_method_start_ms"]
        out.append(
            f"| Submitted to method start | {show(value['mean'])} | {show(value['p90'])} | {show(value['p99'])} |"
        )
        for tail in row["put_tails"]:
            out.extend(
                [
                    "",
                    (
                        f"Put above {tail['above_ms']} ms occurred {tail['count']} times. "
                        f"Its share of summed put time is {show(tail['fraction_of_put_sum'])}. "
                        f"Recorded terminal states are {json.dumps(tail['statuses'], sort_keys=True)}."
                    ),
                ]
            )
    native = result.get("native_histograms", {})
    out.extend(["", "## Native client histograms", ""])
    if native.get("status") == "measured":
        out.extend(
            [
                "| Client target | Metric | Calls | Mean ms | Covered s |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for metric in native["families"]:
            mean = (
                "unmeasured"
                if metric["mean_ms"] is None
                else f"{metric['mean_ms']:.3f}"
            )
            out.append(
                f"| {metric['target']} | {metric['family']} {json.dumps(metric['labels'], sort_keys=True)} "
                f"| {metric['calls']:g} | {mean} | {metric['covered_interval_s']:.3f} |"
            )
    else:
        out.append(
            native.get("reason") or "Native client histogram deltas were not measured."
        )
    out.extend(["", "## Measurement limits", ""])
    out.extend(f"- {note}" for note in result["measurement_notes"])
    out.extend(f"- {note}" for note in native.get("notes", []))
    out.append(
        "- Native phase attribution is unmeasured because save totals lack batch correlation."
    )
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--point")
    parser.add_argument("--window-from", type=float)
    parser.add_argument("--window-to", type=float)
    parser.add_argument("--skip-s", type=float, default=0)
    parser.add_argument("--server", default="prefill")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.point:
        from hostview.runsrc import open_run

        t0, t1 = open_run(args.run).window(args.point)
    elif args.window_from is not None and args.window_to is not None:
        t0, t1 = args.window_from, args.window_to
    else:
        parser.error("give --point or --window-from and --window-to")
    try:
        result = analyze(args.run, t0 + args.skip_s, t1, args.server, args.point)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
