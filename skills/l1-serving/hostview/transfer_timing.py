# SPDX-License-Identifier: MIT
"""Analyze local STORE-TRANSFER-TRACE v1 records without inferring DMA completion."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .warmup_stall import digest, records

MARKER = "[STORE-TRANSFER-TRACE]"
PRODUCER_COMMIT = "3cc20597706c08412fdc585b241eb31b5a4bd86f"
PRODUCER_HEADER_SHA256 = (
    "f3b096a88b7508c146127247ebb35e5a4070f0bdea05c44899176ed0d25bbae0"
)
U64 = 2**64 - 1
UINT_FIELDS = (
    "task_id",
    "parent_task_id",
    "pid",
    "submit_tid",
    "context_tid",
    "api_call_id",
    "batch_put_id",
    "parent_batch_put_id",
    "bytes",
    "slice_count",
    "submit_ns",
    "event_ns",
)
BOOL_FIELDS = ("timed_out", "relay_fallback", "metadata_valid", "clock_valid")
ENUMS = {
    "clock_domain": {"CLOCK_MONOTONIC"},
    "api": {"unknown", "BatchGet", "BatchPut", "batch_put_from"},
    "op": {"READ", "WRITE"},
    "path": {"UNKNOWN", "LOCAL_MEMCPY", "TRANSFER_ENGINE", "DEVICE_RELAY", "SPLIT"},
    "event": {"result_published", "submission_failed"},
}
FIELDS = (
    set(UINT_FIELDS)
    | set(BOOL_FIELDS)
    | set(ENUMS)
    | {
        "schema_version",
        "intent",
        "error_code",
        "backend_terminal",
        "te_batch_id",
        "result_published_ns",
        "transfers",
    }
)
TRANSFER_FIELDS = {"source_endpoint", "destination_endpoint", "bytes", "slice_count"}


def _integer(value, lower=0, upper=U64):
    return type(value) is int and lower <= value <= upper


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("nonfinite JSON constant")


def validate(row):
    """Return semantic issues, rejecting records outside the frozen structural schema."""
    if not isinstance(row, dict):
        raise TypeError("trace must be an object")
    if set(row) != FIELDS:
        raise ValueError("trace fields differ from frozen v1 schema")
    if type(row["schema_version"]) is not int or row["schema_version"] != 1:
        raise ValueError("unsupported schema version")
    for key in UINT_FIELDS:
        if not _integer(row[key]):
            raise ValueError("invalid unsigned integer field " + key)
    for key in ("task_id", "pid", "submit_tid", "context_tid"):
        if row[key] == 0:
            raise ValueError("zero identity field " + key)
    for key in BOOL_FIELDS:
        if type(row[key]) is not bool:
            raise TypeError("invalid boolean field " + key)
    for key, choices in ENUMS.items():
        if type(row[key]) is not str or row[key] not in choices:
            raise ValueError("unsupported value for " + key)
    for key in ("te_batch_id", "result_published_ns"):
        if row[key] is not None and not _integer(row[key]):
            raise ValueError("invalid nullable unsigned integer field " + key)
    if not _integer(row["intent"], -(2**31), 2**31 - 1):
        raise ValueError("invalid intent")
    if row["error_code"] is not None and not _integer(
        row["error_code"], -(2**31), 2**31 - 1
    ):
        raise ValueError("invalid error_code")
    if (
        row["backend_terminal"] is not None
        and type(row["backend_terminal"]) is not bool
    ):
        raise TypeError("invalid backend_terminal")
    if not isinstance(row["transfers"], list):
        raise TypeError("transfers must be an array")
    pairs = []
    for transfer in row["transfers"]:
        if not isinstance(transfer, dict) or set(transfer) != TRANSFER_FIELDS:
            raise ValueError("invalid transfer fields")
        for key in ("source_endpoint", "destination_endpoint"):
            if type(transfer[key]) is not str:
                raise TypeError("endpoint must be a string")
        for key in ("bytes", "slice_count"):
            if not _integer(transfer[key]):
                raise ValueError("invalid transfer integer " + key)
        pairs.append((transfer["source_endpoint"], transfer["destination_endpoint"]))
    issues = []
    if not row["metadata_valid"]:
        issues.append("producer_metadata_invalid")
    elif any(
        sum(t[key] for t in row["transfers"]) != row[key]
        for key in ("bytes", "slice_count")
    ) or len(pairs) != len(set(pairs)):
        issues.append("inconsistent_endpoint_aggregates")
    if not row["clock_valid"]:
        issues.append("producer_clock_invalid")
    if (
        not row["submit_ns"]
        or not row["event_ns"]
        or row["event_ns"] < row["submit_ns"]
    ):
        issues.append("invalid_clock_values")
    if row["event"] == "result_published":
        if row["result_published_ns"] != row["event_ns"] or row["error_code"] is None:
            issues.append("inconsistent_result_publication")
    elif (
        any(
            row[key] is not None
            for key in ("result_published_ns", "error_code", "backend_terminal")
        )
        or row["timed_out"]
    ):
        issues.append("inconsistent_submission_failure")
    if row["parent_task_id"] == row["task_id"]:
        issues.append("self_parent")
    return issues


def duration_stats(values):
    """Nearest-rank quantiles of independent recorded publication durations."""
    ordered = sorted(values)
    if not ordered:
        return {
            "count": 0,
            "min_ns": None,
            "p50_ns": None,
            "p95_ns": None,
            "p99_ns": None,
            "max_ns": None,
        }
    result = {"count": len(ordered), "min_ns": ordered[0], "max_ns": ordered[-1]}
    for percent in (50, 95, 99):
        result[f"p{percent}_ns"] = ordered[(len(ordered) * percent + 99) // 100 - 1]
    return result


def _task_key(record):
    row = record["data"]
    return record["node"], row["pid"], row["task_id"]


def analyze(logs):
    """Read (explicit node/PID-namespace label, path) pairs from a single run."""
    inputs, malformed = [], []
    variants = defaultdict(dict)
    quality = Counter()
    malformed_tasks = set()
    for node, filename in logs:
        if not isinstance(node, str) or not node.strip():
            raise ValueError(
                "an explicit nonempty node/PID-namespace label is required"
            )
        path = Path(filename)
        read_errors, trace_lines = [], 0
        for ref, text in records(path, read_errors):
            if MARKER not in text:
                continue
            trace_lines += 1
            provenance = {"node": node, "path": str(path), **ref}
            row = None
            try:
                row = json.loads(
                    text.split(MARKER, 1)[1].strip(),
                    object_pairs_hook=_object,
                    parse_constant=_constant,
                )
                issues = validate(row)
            except (TypeError, ValueError) as error:
                quality["malformed_trace_records"] += 1
                # Do not retain raw log text or unsupported payload fields.
                identity = None
                if isinstance(row, dict) and all(
                    _integer(row.get(k), 1) for k in ("pid", "task_id")
                ):
                    identity = [node, row["pid"], row["task_id"]]
                    malformed_tasks.add(tuple(identity))
                malformed.append(
                    {**provenance, "error": str(error), "task_identity": identity}
                )
                continue
            key = node, row["pid"], row["task_id"], row["event"]
            canonical = json.dumps(row, sort_keys=True, allow_nan=False)
            if canonical in variants[key]:
                quality["identical_duplicate_records"] += 1
                variants[key][canonical]["observations"].append(provenance)
            else:
                variants[key][canonical] = {
                    "node": node,
                    "data": row,
                    "issues": issues,
                    "observations": [provenance],
                }
        inputs.append(
            {
                "node": node,
                "path": str(path),
                "sha256": digest(path),
                "trace_records_seen": trace_lines,
                "read_complete": not read_errors,
                "read_errors": read_errors,
            }
        )
    output = []
    by_task = defaultdict(list)
    for key, rows in sorted(variants.items()):
        if len(rows) > 1:
            quality["conflicting_event_identities"] += 1
        for record in rows.values():
            if key[:3] in malformed_tasks:
                record["issues"].append("malformed_record_for_task_identity")
            if len(rows) > 1:
                record["issues"].append("conflicting_event_identity")
            output.append(record)
            by_task[key[:3]].append(record)
    unique_tasks = {}
    for key, rows in by_task.items():
        if len({r["data"]["event"] for r in rows}) > 1:
            quality["conflicting_task_event_kinds"] += 1
            for record in rows:
                record["issues"].append("conflicting_task_event_kinds")
        if len(rows) == 1:
            unique_tasks[key] = rows[0]
    # Detect cycles only through unambiguous observed parent identities.
    finished, cycles = set(), set()
    for start in unique_tasks:
        walk, positions, key = [], {}, start
        while key in unique_tasks and key not in finished:
            if key in positions:
                cycles.update(walk[positions[key] :])
                break
            positions[key] = len(walk)
            walk.append(key)
            row = unique_tasks[key]["data"]
            if not row["parent_task_id"]:
                break
            key = key[0], key[1], row["parent_task_id"]
        finished.update(walk)
    for key in cycles:
        unique_tasks[key]["issues"].append("parent_cycle")
    quality["tasks_in_parent_cycles"] = len(cycles)
    relations, groups = [], defaultdict(list)
    for record in output:
        row = record["data"]
        parent_id = row["parent_task_id"]
        if parent_id:
            key = record["node"], row["pid"], parent_id
            parent = unique_tasks.get(key)
            relation = {
                "node": record["node"],
                "pid": row["pid"],
                "task_id": row["task_id"],
                "event": row["event"],
                "parent_task_id": parent_id,
                "parent_observation": "observed"
                if parent
                else "ambiguous"
                if key in by_task
                else "unobserved",
                "relationship": "unclassified",
            }
            if parent and not parent["issues"] and not record["issues"]:
                pdata = parent["data"]
                if pdata["path"] == "SPLIT":
                    relation["relationship"] = "split_child"
                elif (
                    pdata["path"] == "DEVICE_RELAY"
                    and pdata["relay_fallback"]
                    and row["path"] == "TRANSFER_ENGINE"
                ):
                    relation["relationship"] = "relay_fallback_child"
                else:
                    relation["relationship"] = "declared_parent_child"
            relations.append(relation)
        if row["event"] == "submission_failed":
            logical_result = "submission_failed"
        elif row["error_code"] is None:
            logical_result = "unknown"
        else:
            logical_result = "success" if row["error_code"] == 0 else "failure"
        terminal = (
            "unknown"
            if row["backend_terminal"] is None
            else "true"
            if row["backend_terminal"]
            else "false"
        )
        record["transfer_engine_protocol"] = None
        record["logical_result"] = logical_result
        record["backend_terminal_interpretation"] = terminal
        record["duration_eligible"] = (
            not record["issues"] and row["event"] == "result_published"
        )
        record["submit_to_result_publication_ns"] = (
            row["result_published_ns"] - row["submit_ns"]
            if record["duration_eligible"]
            else None
        )
        for issue in record["issues"]:
            quality[issue + "_records"] += 1
        if record["duration_eligible"]:
            group = (
                record["node"],
                row["pid"],
                row["op"],
                row["path"],
                bool(parent_id),
                logical_result,
                terminal,
                row["timed_out"],
                row["relay_fallback"],
            )
            groups[group].append(record["submit_to_result_publication_ns"])
    fields = (
        "node",
        "pid",
        "op",
        "path",
        "has_declared_parent",
        "logical_result",
        "backend_terminal",
        "timed_out",
        "relay_fallback",
    )
    distributions = [
        {**dict(zip(fields, key)), **duration_stats(values)}
        for key, values in sorted(groups.items())
    ]
    return {
        "schema_version": 1,
        "producer_schema_version": 1,
        "producer_commit": PRODUCER_COMMIT,
        "producer_header_sha256": PRODUCER_HEADER_SHA256,
        "inputs": inputs,
        "all_inputs_read_complete": all(s["read_complete"] for s in inputs),
        "trace_observed": bool(output or malformed),
        "records": output,
        "malformed_records": malformed,
        "quality": dict(quality),
        "parent_relationships": relations,
        "publication_duration_distributions": distributions,
        "counts": {
            "trace_lines": sum(s["trace_records_seen"] for s in inputs),
            "distinct_record_variants": len(output),
            "task_identities": len(by_task),
            "eligible_duration_records": sum(r["duration_eligible"] for r in output),
        },
        "quantile_method": "nearest rank, integer nanoseconds",
        "identity": ["explicit node/PID namespace", "pid", "task_id", "event"],
        "automatic_id_domain_joins": [],
        "bandwidth_computed": False,
        "limitations": [
            "The caller must keep separate runs and PID namespaces distinguishable. Process restarts and PID reuse cannot be identified reliably from this schema.",
            "Producer threshold filtering retains slow successes and errors. These observed distributions do not describe all transfers or an unbiased workload population.",
            "SPLIT aggregates and relay parents overlap their children in bytes and intervals. No additive total of those durations or payloads is computed.",
            "An unobserved parent can be threshold-filtered, missing from a capture or lost during exit. Missing records do not establish a leaf, an orphan error or a completion rate.",
            "Result publication records the Store operation result. It does not establish DMA completion, callback quiescence, safe buffer reuse or enclosing request completion.",
            "backend_terminal null stays unknown. A true observation still does not establish callback or buffer cleanup safety.",
            "Path describes Store selection. TRANSFER_ENGINE does not identify the final backend protocol, transport, GPU stream or event. The protocol remains unknown and cannot be inferred from configuration.",
            "TE batch IDs, BatchPut IDs, API call IDs and task IDs are separate domains. No automatic cross-domain join or raw-key analysis is performed.",
            "Only a record's own CLOCK_MONOTONIC timestamps are subtracted. Hosts are not clock-aligned or ordered against each other.",
            "Damaged gzip input preserves its readable prefix with an explicit read error. A successful read alone does not prove capture completeness.",
            "No watchdog record is present for a permanently blocked task. No throughput, bandwidth, performance score or accuracy gate is produced.",
        ],
    }


def render(report):
    lines = [
        "# Store transfer publication timing",
        "",
        f"Observed trace is {report['trace_observed']}. All inputs were read completely is {report['all_inputs_read_complete']}.",
        "",
        "The distributions below use eligible observed records. Producer threshold filtering limits their population.",
        "",
        "| Node | PID | Operation | Store path | Declared parent | Logical result | Backend terminal | Timeout | Relay fallback | Samples | p50 ns | p99 ns |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["publication_duration_distributions"]:
        node = row["node"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {node} | {row['pid']} | {row['op']} | {row['path']} | {row['has_declared_parent']} | {row['logical_result']} | {row['backend_terminal']} | {row['timed_out']} | {row['relay_fallback']} | {row['count']} | {row['p50_ns']} | {row['p99_ns']} |"
        )
    lines += [
        "",
        "## Quality",
        "",
        f"Malformed records total {len(report['malformed_records'])}. Quality counters are preserved in JSON.",
        "",
        "## Limits",
        "",
    ]
    lines += ["- " + limit for limit in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        action="append",
        required=True,
        metavar="NODE=PATH",
        help="explicit host/PID namespace and one-run log, repeatable",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="directory for JSON and Markdown"
    )
    args = parser.parse_args(argv)
    logs = []
    for value in args.log:
        node, separator, path = value.partition("=")
        if not separator or not node.strip() or not path:
            parser.error("--log needs NODE=PATH")
        logs.append((node, Path(path)))
    report = analyze(logs)
    report["analysis_source_sha256"] = digest(__file__)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "transfer_timing.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (args.output / "transfer_timing.md").write_text(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
