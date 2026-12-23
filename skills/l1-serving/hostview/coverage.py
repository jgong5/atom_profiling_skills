# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a trace measured and what it could not: coverage families, their exact status texts, and the
``atom.coverage`` instants an importer writes (stdlib only).

An entry is ``'<family> <scope>'`` -> ``'present'`` or a status text of the vocabulary below; the instant's args are
family, scope, status, key (the vocabulary's key, '' when present) and measured. Every absent input has one; the
card and the verdict read them instead of a silent 0 or pass.

  M-PR    not measured: needs <metric or module> (<ATOM change>); <cause>
  M-SCR   not measured: no /metrics scrape of <target> (<scraper not run | target down N of M rounds>)
  M-NODE  not recorded: no node sampler on <host>
  M-GPU   not measured: GPUs of <node> not identified (<n> nodes on host <h>; give gpus in the spec), or (KFD lists
          GPU memory only under pids that are not <node>'s: a pid namespace mismatch, as when recorded inside a
          container; give gpus in the spec)
  M-HOOK  not measured: <server> not launched with the sysprof hook env (or: launched with it, but no process of its
          node opened a drain file)
  M-AUS   not measured: no stack samples (austin <not configured | failed: <reason> | off: it runs in span mode only>)
  M-REC   not measured: no AIPerf records for point <P>
  M-LOG   not measured: no log for <server> (<path not given | not readable | stdout is a pipe | ATOM_LOG_MORE format>)
  M-DT    not measured: device timer off on <server> (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)
  M-OFF   not measured: OFFLOAD_PROFILE off on <server>
  M-IA    not measured: interactivity.py not found in <root> (non-checkout install); AIPerf total_token_throughput
          shown instead
  M-NA    not applicable: <reason>

Engine metric families (``ENGINE``): each family's metric names, the ATOM change that brings them and the server
roles that export them, a view of ``export.tracks.ENGINE_TRACKS``. The cause depends on the scrape (``scrape_cause``):
the skill's scraper keeps every ``atom:`` series (its keep-list version is in targets.json), so a family absent there
is one the build does not export.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
from functools import lru_cache
from pathlib import Path

from hostview.export.tracks import ENGINE_TRACKS


def _engine() -> dict[str, tuple[tuple[str, ...], str, tuple[str, ...]]]:
    """family -> (metrics, change, roles) over the ENGINE_TRACKS rows of each family, in row order; a histogram's
    ``_sum`` / ``_count`` series count as its metric (``has`` finds every series of it)."""
    out: dict[str, tuple[tuple[str, ...], str, tuple[str, ...]]] = {}
    for t in ENGINE_TRACKS:
        if t.coverage:
            metrics, change, roles = out.get(t.coverage, ((), t.change, ()))
            m = re.sub(r"_(sum|count)$", "", t.metric)
            out[t.coverage] = (metrics + (m,) * (m not in metrics), change,
                               roles + tuple(r for r in t.roles if r not in roles))
    return out


ENGINE = _engine()
STATUSES = ("not measured: ", "not recorded: ", "not applicable: ")  # how each absent input's status starts
CAUSE_SKILL = "this ATOM build does not export it"
CAUSE_SCRAPE = "absent from the scrape"
FAMILY_KEY = {
    "records": "M-REC", "scrape": "M-SCR", "node telemetry": "M-NODE", "gpus": "M-GPU", "hook": "M-HOOK",
    "stacks": "M-AUS", "log": "M-LOG", "device timer": "M-DT", "offload profile": "M-OFF", "interactivity": "M-IA",
    "span files": "M-HOOK",
    "store lookups": "M-LOG", "clock": "", "tracepoints": "M-PR", **dict.fromkeys(ENGINE, "M-PR"),
}
# A P->D send's queue wait or write that neither the spans (a pd-send child's listener) nor the tracepoints give
PD_SEND_UNMEASURED = "not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds"
# A run whose trace holds no engine tracepoint note (export-run writes it as the 'tracepoints' family)
TP_UNMEASURED = ("not measured: needs atom.utils.tracepoints (ROCm/ATOM#4348 (open)); no tracepoint note in this trace "
                 "(an ATOM build without it, a server without the hook env, or ATOM_SYSPROF_TP=0)")


def has(names: set[str], metric: str) -> bool:
    """A metric among scraped series names: itself, or its _sum / _count / _bucket / _total series."""
    return metric in names or any(n.startswith(metric + "_") for n in names)


def engine_status(family: str, names: set[str], cause: str) -> str:
    """'present', or M-PR naming the family's metrics the scrape lacks."""
    metrics, change, _roles = ENGINE[family]
    missing = [m for m in metrics if not has(names, m)]
    return "present" if not missing else f"not measured: needs {', '.join(missing)} ({change}); {cause}"


def scrape_cause(keep) -> str:
    """Why a series is absent from a target's scrape, by the keep-list it was taken with (targets.json keep)."""
    return CAUSE_SKILL if keep else CAUSE_SCRAPE


def device_timer_status(server: str, names: set[str], steps_moved: bool) -> str:
    """M-DT when the scheduler's batch counters move and no atom:gpu_forward_seconds series exists (the timer's
    default is off); 'present' otherwise."""
    if not steps_moved or has(names, "atom:gpu_forward_seconds"):
        return "present"
    return f"not measured: device timer off on {server} (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)"


def split(entry: str) -> tuple[str, str]:
    """'<family> <scope>' -> (family, scope), by the longest known family."""
    fam = max((f for f in FAMILY_KEY if entry == f or entry.startswith(f + " ")), key=len, default=entry)
    return fam, entry[len(fam):].strip()


def instants(entries: dict[str, str]) -> list[dict]:
    """The atom.coverage instants' args, sorted by family and scope."""
    out = []
    for k, status in entries.items():
        fam, scope = split(k)
        ok = status.startswith("present")
        key = ("" if ok else "M-NA" if status.startswith("not applicable") else
               "M-SCR" if status.startswith("not measured: no /metrics scrape") else FAMILY_KEY.get(fam, ""))
        out.append({"family": fam, "scope": scope, "status": status, "key": key, "measured": ok})
    return sorted(out, key=lambda a: (a["family"], a["scope"]))


def write(w, track: int, ts_ns: int, entries: dict[str, str]) -> None:
    """One 'atom.coverage' instant per entry on ``track``."""
    for args in instants(entries):
        w.instant(track, ts_ns, "atom.coverage", args)


def _object(path: Path) -> tuple[dict, str | None]:
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise TypeError("expected a JSON object")
        return value, None
    except (OSError, ValueError, TypeError) as e:
        return {}, f"{path.name} unreadable ({type(e).__name__}, {e})"


@lru_cache(maxsize=128)
def _sample_count(path: str, size: int, mtime_ns: int) -> dict:
    """Stream complete samples and retain counts only. File changes invalidate the cache."""
    from hostview.sampling.mojo import scan_range

    info: dict = {}
    try:
        scan_range(path, t_ranges=[], info=info)
    except (OSError, ValueError, TypeError, IndexError) as e:
        return {"samples": 0, "error": f"{type(e).__name__}, {e}"}
    return {"samples": info.get("samples", 0), "cut": info.get("cut")}


@lru_cache(maxsize=1)
def _drain_module():
    # Loading this stdlib-only reader also supports the standalone module CLI,
    # where the runtime directory need not already be on sys.path.
    path = Path(__file__).resolve().parents[1] / "runtime" / "drain.py"
    spec = importlib.util.spec_from_file_location("_coverage_drain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=128)
def _drain_count(path: str, size: int, mtime_ns: int) -> dict:
    info = {"corrupt": [], "truncated": 0}
    try:
        with open(path, "rb") as f:
            lives = _drain_module().scan(f.fileno(), size, info)
    except (OSError, ValueError) as e:
        return {"records": 0, "error": f"{type(e).__name__}, {e}"}
    return {"records": sum(c[1] for life in lives for c in life["chunks"]), **info}


def _counted_file(path: Path, *, samples: bool) -> dict:
    key = "samples" if samples else "records"
    try:
        st = path.stat()
    except OSError as e:
        return {"path": str(path), key: 0, "error": f"{type(e).__name__}, {e}"}
    count = _sample_count if samples else _drain_count
    return {"path": str(path), "bytes": st.st_size, **count(str(path), st.st_size, st.st_mtime_ns)}


def collector_inputs(src) -> dict[str, dict]:
    """Audit each node's saved collector inputs without contacting a process.

    Counts cover whole saved files. An index record denotes a pipe read and
    supplies no sample count. Old process files explicitly skipped by the
    collector are retained as evidence and excluded from span coverage.
    """
    manifest = src.manifest
    requested = bool((manifest.get("record") or {}).get("austin"))
    told = manifest.get("austin") or {}
    span_dirs = {n.name: d for n, d in src.spans_dirs()}
    out = {}
    for node in src.nodes():
        directory = src.root / "nodes" / node.name
        doc, problem = _object(directory / "collector.json")
        rows, row_errors = [], []
        procs_file = directory / "procs.jsonl"
        try:
            for i, line in enumerate(procs_file.read_text().splitlines(), 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError("expected a JSON object")
                    rows.append(row)
                except (ValueError, TypeError) as e:
                    row_errors.append(f"procs.jsonl line {i} unreadable ({e})")
        except OSError as e:
            row_errors.append(f"procs.jsonl unreadable ({e})")
        skipped = doc.get("skipped") or {}
        sample_paths = {directory / r["mojo"] for r in rows if r.get("mojo")}
        if not procs_file.exists():
            sample_paths.update((directory / "samples").glob("*.mojo"))
        samples = [_counted_file(p, samples=True) for p in sorted(sample_paths)]
        total = sum(r["samples"] for r in samples)
        span_paths = {directory / r["drain"] for r in rows if r.get("drain")}
        if not procs_file.exists() and node.name in span_dirs:
            span_paths.update(span_dirs[node.name].glob("spans-*.bin"))
        spans = [_counted_file(p, samples=False) for p in sorted(span_paths) if p.name not in skipped]
        records = sum(r["records"] for r in spans)
        config, sched = doc.get("config") or {}, doc.get("sched") or {}
        configured = bool(config.get("austin")) if "austin" in config else requested
        states = {k: (v.get("austin") or {}).get("status", "unknown")
                  for k, v in (doc.get("procs") or {}).items()}
        disabled = sched.get("austin_disabled")
        if total:
            reason, category = None, "measured"
        elif not configured and not requested:
            reason, category = "austin not configured", "not_configured"
        elif node.name in told:
            reason, category = told[node.name], "disabled"
        elif disabled:
            reason, category = f"austin failed: {disabled}", "failed"
        elif problem:
            reason, category = problem, "unavailable"
        elif any(r.get("error") or r.get("cut") for r in samples):
            reason, category = "austin produced zero complete samples, sample files unreadable or incomplete", "failed"
        elif any("fail" in v for v in states.values()):
            reason, category = "austin produced zero complete samples, a process sampler failed", "failed"
        else:
            reason, category = "austin configured, zero complete samples recorded", "empty"
        stack_status = ("present" if total else reason if reason.startswith("not measured: ") else
                        f"not measured: no stack samples ({reason})")
        span_notes = []
        if skipped:
            span_notes.append(f"{len(skipped)} files skipped ({', '.join(sorted(set(skipped.values())))})")
        awaiting = doc.get("awaiting_header") or []
        if awaiting:
            span_notes.append(f"{len(awaiting)} files awaiting a header")
        missing = sum(bool(r.get("error")) for r in spans)
        if missing:
            span_notes.append(f"{missing} recorded drain files unreadable")
        detail = ", ".join(span_notes)
        span_status = (f"present ({records} drain records in {len(spans)} files)" if records else
                       "not measured: no span drain records" + (f" ({detail})" if detail else ""))
        if records and detail:
            span_status += f" ({detail})"
        out[node.name] = {
            "collector": str(directory / "collector.json"), "collector_status": doc.get("status"),
            "collector_problem": problem, "configured": configured, "requested": requested,
            "category": category, "stacks": stack_status, "samples": total, "sample_files": samples,
            "austin_started": (doc.get("counters") or {}).get("austin_started"),
            "austin_disabled": disabled, "process_sampler_status": states,
            "span_files": span_status, "drain_records": records, "drain_files": spans,
            "skipped": skipped, "awaiting_header": awaiting, "process_record_errors": row_errors,
            "collector_errors": doc.get("errors") or [],
        }
    return out


def collector_entries(inputs: dict[str, dict]) -> dict[str, str]:
    return {f"{family} {node}": d[field] for node, d in inputs.items()
            for family, field in (("stacks", "stacks"), ("span files", "span_files"))}


TRACE_SCOPE = (
    "The L1 pftrace container holds imported host events and telemetry. Device kernel timelines and native "
    "call traces require their own recorded sources and explicit coverage checks. Drain record counts include "
    "host spans and tracepoint records. Counts below cover whole saved files."
)


def audit(run: Path, point: str | None = None) -> dict:
    from hostview.runsrc import SkillRun

    root = run / "host" if (run / "host" / "run.json").is_file() else run
    src = SkillRun(root)
    inputs = collector_inputs(src)
    files = [Path(__file__), Path(__file__).with_name("runsrc.py"),
             Path(__file__).parent / "sampling" / "mojo.py",
             Path(__file__).resolve().parents[1] / "runtime" / "drain.py"]
    return {"schema": "atom.sysprof.coverage/1", "run": str(root.resolve()),
            "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
            "source_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])):
                              hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "trace_scope": TRACE_SCOPE, "coverage": src.coverage(point), "collectors": inputs}


def render(report: dict) -> str:
    lines = ["# Collection coverage", "", report["trace_scope"], "",
             "| Input | Status |", "|---|---|"]
    for name, status in sorted(report["coverage"].items()):
        lines.append(f"| {name} | {status.replace('|', '/')} |")
    for node, d in report["collectors"].items():
        lines += ["", f"## Collector {node}", "",
                  f"Austin category {d['category']}. Complete samples {d['samples']}."]
        if d["collector_problem"]:
            lines.append(d["collector_problem"])
        for name, why in sorted(d["skipped"].items()):
            lines.append(f"- `{name}` skipped because {why}")
        for name in d["awaiting_header"]:
            lines.append(f"- `{name}` awaits its drain header")
        for row in d["sample_files"] + d["drain_files"]:
            if row.get("error"):
                lines.append(f"- `{row['path']}` could not be read ({row['error']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hostview.coverage", description="Audit saved collection inputs")
    parser.add_argument("run", type=Path)
    parser.add_argument("--point")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit(args.run, args.point)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
