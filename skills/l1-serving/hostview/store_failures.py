# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Analyze completed saves and monotonic Store counter intervals offline.

This tool uses the Store save parser and percentile function.
It does not connect to a server, run a GPU workload, or modify a runtime.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from hostview import storeput as base


SAVE = base.MARK
STORE = "[OFFLOAD-STORE-STATS]"
CLOCK = re.compile(r"\[atom (\d\d):(\d\d):(\d\d)\]")
ATOM_START = re.compile(r"\[atom\b")
FAILURE = re.compile(r"([\w]+:[\w]+\(-?\d+\))x(\d+)")
IDENTITY = ("dp_rank", "rank", "pid")
GUARDS = (
    "puts", "put_keys", "put_bytes", "save_exists", "save_put_chunks",
    "save_held_chunks", "save_held_bytes", "gets", "get_keys", "get_bytes",
)
EXTRA_INTS = ("toks", "skip", "in_place_segments", "producer_fenced")
MISSING = "unrecorded"


def digest(path, method="sha256"):
    h = hashlib.new(method)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_window(t0, t1):
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
        raise ValueError("the finite window end must follow its start")


def stamped_records(lines, anchor_epoch_s, utc_offset_s=0):
    """Map short capture clocks to the nearest local calendar day of the anchor.

    Each timestamp is resolved independently, preserving out-of-order records.
    Captures further than 12 hours from the anchor need a date-bearing format.
    Multiple ATOM records can share one physical LF line. Each fragment keeps
    that line number and uses only its own clock. Unstamped prefixes and
    malformed clock fragments never borrow a later fragment's timestamp.
    """
    local_anchor = anchor_epoch_s + utc_offset_s
    midnight = math.floor(local_anchor / 86400) * 86400
    for number, line in enumerate(lines, 1):
        if SAVE not in line and STORE not in line:
            continue
        starts = sorted({0, *(match.start() for match in ATOM_START.finditer(line))})
        for start, end in zip(starts, starts[1:] + [len(line)]):
            fragment = line[start:end].rstrip("\n")
            if SAVE not in fragment and STORE not in fragment:
                continue
            match = CLOCK.match(fragment)
            if match is None:
                yield number, None, fragment
                continue
            hour, minute, second = map(int, match.groups())
            if hour > 23 or minute > 59 or second > 59:
                yield number, None, fragment
                continue
            nominal = midnight + hour * 3600 + minute * 60 + second
            nearest = min((nominal - 86400, nominal, nominal + 86400),
                          key=lambda value: abs(value - local_anchor))
            yield number, nearest - utc_offset_s, fragment


def parse_failure_map(value):
    if value == "-":
        return {}
    if not value:
        return None
    result = {}
    for token in value.split(","):
        match = FAILURE.fullmatch(token)
        if match is None or match[1] in result:
            return None
        result[match[1]] = int(match[2])
    return result


def parse_records(records, t0, t1, stream_id):
    validate_window(t0, t1)
    saves, counters = [], []
    quality = Counter()
    seen_saves = set()
    for line_number, stamp, line in records:
        marker_count = line.count(SAVE) + line.count(STORE)
        if not marker_count:
            continue
        # Direct callers can bypass stamped_records. One supplied timestamp
        # cannot safely timestamp several records or identify their fields.
        if marker_count != 1 or len(ATOM_START.findall(line)) > 1:
            quality["ambiguous_record_fragments"] += 1
            continue
        if stamp is None or not math.isfinite(stamp):
            quality["missing_or_invalid_clock"] += 1
            continue
        marker = SAVE if SAVE in line else STORE
        raw = dict(base.KV.findall(line.split(marker, 1)[1]))
        identity = {name: raw.get(name, MISSING) for name in IDENTITY}
        if SAVE in line:
            if not t0 <= stamp < t1:
                quality["save_rows_outside_window"] += 1
                continue
            rows, invalid = base.parse_saves([(stamp, line)], t0, t1)
            quality["invalid_save_rows"] += invalid
            if not rows:
                continue
            row = rows[0]
            try:
                for name in EXTRA_INTS:
                    if name in raw:
                        row[name] = int(raw[name])
                        if row[name] < 0:
                            raise ValueError(name)
            except ValueError:
                quality["invalid_save_rows"] += 1
                continue
            fingerprint = (stamp, tuple(sorted(raw.items())))
            if fingerprint in seen_saves:
                quality["exact_duplicate_save_candidates_kept"] += 1
            seen_saves.add(fingerprint)
            row.update(identity)
            row.update(stream_id=stream_id, line_number=line_number)
            row.setdefault("path", MISSING)
            saves.append(row)
        elif STORE in line:
            if "rank" not in raw:
                quality["stats_rows_missing_rank"] += 1
                continue
            counts = {}
            bad_guard = False
            for name in GUARDS:
                if name in raw:
                    try:
                        counts[name] = int(raw[name])
                        if counts[name] < 0:
                            raise ValueError(name)
                    except ValueError:
                        bad_guard = True
            failures = parse_failure_map(raw.get("failures"))
            if failures is None:
                quality["stats_rows_missing_or_malformed_failures"] += 1
            if bad_guard:
                quality["stats_rows_invalid_guard"] += 1
            counters.append({
                "t": stamp, **identity, "stream_id": stream_id,
                "line_number": line_number, "failures": failures,
                "counts": counts, "invalid_guard": bad_guard,
            })
    return saves, counters, dict(quality)


def segment_class(row):
    value = row.get("segments")
    if value is None:
        return "unrecorded"
    return "0" if value == 0 else "1" if value == 1 else ">1"


def save_metrics(rows):
    fields = {name: base.stats(row[name] for row in rows if name in row)
              for name in base.FLOATS + base.INTS}
    put = [row for row in rows if "put_ms" in row]
    total = sum(row["put_ms"] for row in put)
    tails = []
    for threshold in (100, 1000):
        slow = [row for row in put if row["put_ms"] > threshold]
        slow_sum = sum(row["put_ms"] for row in slow)
        tails.append({
            "above_ms": threshold, "count": len(slow),
            "fraction_of_recorded_put_samples": len(slow) / len(put) if put else None,
            "put_sum_ms": slow_sum,
            "fraction_of_put_sum": slow_sum / total if total else None,
        })
    residual = [row["wall_ms"] - row["total_ms"] for row in rows
                if row["path"] == "save_thread" and "wall_ms" in row
                and row["wall_ms"] >= row["total_ms"]]
    return {
        "count": len(rows), "fields": fields, "put_tails": tails,
        "submitted_to_method_start_ms": base.stats(residual),
        "invalid_residual_rows": sum(
            row["path"] == "save_thread" and "wall_ms" in row
            and row["wall_ms"] < row["total_ms"] for row in rows),
        "missing_put_ms_rows": len(rows) - len(put),
        "top_put_examples": sorted(put, key=lambda row: -row["put_ms"])[:5],
    }


def grouped_saves(rows, include_instance):
    names = (("stream_id",) + IDENTITY if include_instance else ()) + (
        "path", "status", "segment_class")
    groups = defaultdict(list)
    for row in rows:
        annotated = {**row, "segment_class": segment_class(row)}
        groups[tuple(annotated[name] for name in names)].append(row)
    return [{**dict(zip(names, key)), **save_metrics(selected)}
            for key, selected in sorted(groups.items())]


def counter_intervals(rows, t0, t1, identity_declaration=None, require_process_identity=False):
    """Use complete adjacent intervals with both snapshot timestamps in the window.

    A missing failures field is a barrier. Explicit '-' represents an empty
    cumulative map. Repeated identical snapshots collapse. Conflicting rows at
    the same timestamp form a barrier because the log clock cannot order them.
    """
    validate_window(t0, t1)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in ("stream_id",) + IDENTITY)].append(row)
    output = []
    for identity, selected in sorted(groups.items()):
        by_time = defaultdict(list)
        for row in selected:
            by_time[row["t"]].append(row)
        snapshots, duplicates, conflicts = [], 0, 0
        for stamp, same_time in sorted(by_time.items()):
            unique = {}
            for row in same_time:
                fingerprint = json.dumps({name: row[name] for name in
                    ("failures", "counts", "invalid_guard")}, sort_keys=True)
                unique[fingerprint] = row
            duplicates += len(same_time) - len(unique)
            if len(unique) != 1:
                conflicts += 1
                snapshots.append({"t": stamp, "conflict": True})
            else:
                snapshots.append(next(iter(unique.values())))
        accepted, rejected = [], []
        all_failures = sorted({key for row in selected
                               for key in (row["failures"] or {})})
        totals = {key: 0 for key in all_failures}
        guard_totals = Counter()
        for previous, current in itertools.pairwise(snapshots):
            interval = {"start": previous["t"], "end": current["t"]}
            if not (t0 <= previous["t"] < current["t"] < t1):
                reason = "endpoint_outside_window"
            elif previous.get("conflict") or current.get("conflict"):
                reason = "conflicting_same_timestamp"
            elif previous["failures"] is None or current["failures"] is None:
                reason = "missing_or_malformed_failures"
            elif previous["invalid_guard"] or current["invalid_guard"]:
                reason = "invalid_guard"
            else:
                before, after = previous["failures"], current["failures"]
                delta = {key: after.get(key, 0) - before.get(key, 0)
                         for key in set(before) | set(after)}
                common = previous["counts"].keys() & current["counts"].keys()
                guard_delta = {key: current["counts"][key] - previous["counts"][key]
                               for key in sorted(common)}
                if any(value < 0 for value in (*delta.values(), *guard_delta.values())):
                    reason = "counter_decrease_or_restart"
                    interval["decreasing_fields"] = sorted(
                        key for key, value in {**delta, **guard_delta}.items() if value < 0)
                else:
                    interval.update(duration_s=current["t"] - previous["t"],
                                    failure_key_deltas=delta, counter_deltas=guard_delta)
                    accepted.append(interval)
                    for key, value in delta.items():
                        totals[key] += value
                    guard_totals.update(guard_delta)
                    continue
            interval["reason"] = reason
            rejected.append(interval)
        covered = sum(row["duration_s"] for row in accepted)
        inside = [row["t"] for row in selected if t0 <= row["t"] < t1]
        missing_identity = any(value == MISSING for value in identity[1:])
        decreases = sum(row["reason"] == "counter_decrease_or_restart" for row in rejected)
        warnings = []
        if missing_identity:
            warnings.append("DP rank or PID is unrecorded. One Store rank may refer to multiple worker processes.")
        if conflicts:
            warnings.append(f"{conflicts} timestamp groups contain conflicting counters for the same recorded identity.")
        if decreases:
            warnings.append(f"{decreases} counter-decrease intervals may represent resets or interleaved process identities.")
        scope_verified = not missing_identity or bool(
            identity_declaration and not require_process_identity and not conflicts and not decreases)
        output.append({
            **dict(zip(("stream_id",) + IDENTITY, identity)),
            "status": "measured" if accepted else "not measured",
            "identity_complete": not missing_identity,
            "delta_attribution_status": "verified scope" if scope_verified else "unverified identity",
            "identity_declaration": identity_declaration,
            "require_process_identity": require_process_identity,
            "identity_warnings": warnings,
            "counter_decrease_intervals": decreases,
            "failure_key_deltas": totals if accepted else {},
            "counter_deltas": dict(guard_totals),
            "covered_interval_s": covered,
            "fraction_of_requested_window": covered / (t1 - t0),
            "inside_sample_bounds": [min(inside), max(inside)] if inside else None,
            "capture_sample_bounds": [min(by_time), max(by_time)],
            "accepted_intervals": accepted, "rejected_intervals": rejected,
            "rejected_reasons": dict(Counter(row["reason"] for row in rejected)),
            "exact_duplicate_snapshots_removed": duplicates,
            "conflicting_timestamp_groups": conflicts,
            "extrapolated": False,
        })
    return output


def analyze(path, anchor_epoch_s, start_s=480, end_s=900, utc_offset_s=0,
            identity_declaration=None, require_process_identity=False):
    path = Path(path)
    t0, t1 = anchor_epoch_s + start_s, anchor_epoch_s + end_s
    validate_window(t0, t1)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace", newline="\n") as stream:
        records = stamped_records(stream, anchor_epoch_s, utc_offset_s)
        saves, counters, quality = parse_records(records, t0, t1, path.name)
    instances = sorted({tuple(row[name] for name in ("stream_id",) + IDENTITY)
                        for row in saves + counters})
    return {
        "schema": "atom.sysprof.store_failure_analysis/1",
        "source": {"path": str(path), "sha256": digest(path), "md5": digest(path, "md5")},
        "profile_t0_epoch_s": anchor_epoch_s,
        "window": {"start": t0, "end": t1, "start_relative_s": start_s,
                   "end_relative_s": end_s, "duration_s": end_s - start_s},
        "log_clock": {"utc_offset_s": utc_offset_s, "resolution_s": 1,
                      "mapping": "nearest local calendar day of profile_t0"},
        "rank_save_operations": len(saves),
        "statuses": dict(Counter(row["status"] for row in saves)),
        "paths": dict(Counter(row["path"] for row in saves)),
        "identity_values": [dict(zip(("stream_id",) + IDENTITY, values)) for values in instances],
        "quality": quality,
        "save_summary_by_status_segment": grouped_saves(saves, False),
        "save_summary_by_instance_status_segment": grouped_saves(saves, True),
        "failure_counters": counter_intervals(counters, t0, t1, identity_declaration,
                                               require_process_identity),
        "native_attribution": {"status": "not measured",
            "reason": "save completion totals have no native phase or batch ID correlation"},
        "measurement_notes": [
            "ATOM fragments are timestamped independently. Multiple fragments can share one physical LF line number.",
            "Unstamped or malformed-clock fragments are excluded. Ambiguous unsplit records are rejected and counted.",
            "SAVE-PROF selection uses completion log timestamps in [start, end).",
            "Each latency sample is one rank-save operation. put_ms can sum multiple calls.",
            "segments are reported pack/put segments. windows are not put calls.",
            "Successful save_thread records with segments=1 and put_chunks>0 provide a one-call wrapper subset after source verification.",
            "Failure-path put_ms can omit the call that raised before timing accumulation.",
            "Missing status is invalid. Missing timings and segments remain unrecorded.",
            "DP rank and PID are never inferred from the Store rank or another process.",
            "Counter attribution defaults to unverified when DP rank or PID is missing. Raw differences remain visible.",
            "An external verified topology declaration can establish a per-rank stream scope. Conflicts or decreases block that fallback.",
            "Exact duplicate save candidates are counted and retained because operation IDs are absent.",
            "Counter differences count failed per-key return codes, not saves or failed native calls.",
            "Only complete adjacent monotonic counter intervals with both endpoints inside the window are included.",
            "No snapshot-boundary interpolation or full-window extrapolation is performed.",
            "Counter decreases reject their interval. Restarts hidden by later growth remain undetectable without process identity.",
            "Log resolution is one second. Accepted counter intervals and completion boundaries inherit that precision.",
            "Submitted-to-method-start includes executor, host scheduling and GIL waits. It does not isolate one queue.",
            "Summed durations may include work begun before the window and do not equal window occupancy.",
            "put_bytes is successful-return payload, including already-held keys, and is not wire traffic.",
            "Percentiles use sorted[min(n-1, floor(p*n))], matching the frozen sysprof storeput implementation.",
        ],
    }


def render(result):
    show = lambda value: "未记录" if value is None else f"{value:.2f}"
    out = ["# Store save 离线分组分析", "",
           f"输入文件为 `{result['source']['path']}`。", "",
           f"窗口使用 profile t0 后 [{result['window']['start_relative_s']}, "
           f"{result['window']['end_relative_s']}) 秒的完成日志，共 {result['rank_save_operations']} 条。", "",
           "| save status | segments | n | put p50 ms | p90 ms | p99 ms | max ms | >100 ms | >1000 ms |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in result["save_summary_by_status_segment"]:
        put = row["fields"]["put_ms"]
        out.append(f"| {row['status']} | {row['segment_class']} | {row['count']} | "
                   f"{show(put['p50'])} | {show(put['p90'])} | {show(put['p99'])} | "
                   f"{show(put['max'])} | {row['put_tails'][0]['count']} | {row['put_tails'][1]['count']} |")
    out.extend(["", "## failure counters 的完整区间", "",
                "数值为已观测完整区间中的失败 key 增量，未外推到完整窗口。", "",
                "| DP rank | rank | PID | 归因状态 | 覆盖秒数 | key 增量 | 采样边界相对 t0 |",
                "| --- | --- | --- | --- | --- | --- | --- |"])
    for row in result["failure_counters"]:
        bounds = row["inside_sample_bounds"]
        relative = [round(value - result["profile_t0_epoch_s"], 3) for value in bounds] if bounds else None
        out.append(f"| {row['dp_rank']} | {row['rank']} | {row['pid']} | {row['delta_attribution_status']} | "
                   f"{row['covered_interval_s']:.0f} | {json.dumps(row['failure_key_deltas'], sort_keys=True)} | {relative} |")
        out.extend("\n- " + warning for warning in row["identity_warnings"])
    out.extend(["", "## 测量限制", ""])
    out.extend("- " + note for note in result["measurement_notes"])
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", type=Path)
    parser.add_argument("--profile-t0-ns", type=int, required=True)
    parser.add_argument("--start-s", type=float, default=480)
    parser.add_argument("--end-s", type=float, default=900)
    parser.add_argument("--utc-offset-s", type=int, default=0)
    parser.add_argument("--verified-identity-scope", help="External verified topology statement for legacy logs")
    parser.add_argument("--require-process-identity", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze(args.log, args.profile_t0_ns / 1e9, args.start_s, args.end_s, args.utc_offset_s,
                     args.verified_identity_scope, args.require_process_identity)
    result["profile_t0_ns"] = args.profile_t0_ns
    args.output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
