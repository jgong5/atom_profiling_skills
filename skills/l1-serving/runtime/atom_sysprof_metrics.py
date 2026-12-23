# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""atom_sysprof_metrics.py: the deployment's /metrics endpoints, one record per target per round, until a stop file or SIGTERM.

    python3 -I <skill-dir>/runtime/atom_sysprof_metrics.py --out <run>/telemetry/scrape.jsonl --stop-file <path> \\
        --target <name>=<url>[,kind=atom|router|mooncake|mooncake_client][,node=..][,host=..][,role=..] ... \\
        [--interval 10] [--mooncake]

Runs on the load node, SCHED_IDLE + nice 19, HTTP GET only (no proxy), stdlib only, Python >= 3.10. Every
--interval s (10: the readers' intervals assume it) it fetches each target once, one after another, and
writes one JSON line per target (epochs in s):

  {"t", "target", "m": {"<metric>{<labels verbatim>}": value}, "t_fetch_ms", "node"}
        t: that target's own fetch midpoint; m: the keep-list's series (finite values only)
  {"t", "target", "error"}
        a fetch that failed: a target down is never a series absent

At stop the file is gzipped to <out>.gz (a gzip member appended when one exists; readers take .jsonl and
.jsonl.gz). targets.json beside --out: target -> {url, node, host, role, kind, keep,
scraped[, note]}; keep is the keep-list version (KEEP_VERSION), so a reader can tell a series this
build does not export from one the scraper did not keep.

Kinds: atom (a server's url + /metrics), router (the router's --prometheus-port), mooncake (a Mooncake
master's /metrics) and mooncake_client (one native Store client's /metrics). Both Mooncake kinds are
off unless --mooncake. A master endpoint supplies only master metrics. Native client operation, transfer
and RPC latency histograms come from the client endpoint and retain their microsecond units and labels.
Keep-list, from what
sysprof reads: every series of the kind's PREFIXES (counters, gauges, _sum, _count) except histogram
buckets, summary quantiles and _created; buckets only of BUCKET_FAMILIES (window quantiles). A url with
no path gets /metrics. A fetch times out after FETCH_TIMEOUT_S.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

_runtime = os.path.dirname(os.path.abspath(__file__))
if _runtime not in sys.path:
    sys.path.insert(0, _runtime)

import daemon  # noqa: E402

KEEP_VERSION = "atom.sysprof.keep/3"
KINDS = ("atom", "router", "mooncake", "mooncake_client")
MOONCAKE_KINDS = ("mooncake", "mooncake_client")
PREFIXES = {"atom": ("atom:", "mesh_"), "router": ("atom:", "mesh_"), "mooncake": ("master_",),
            "mooncake_client": ("mooncake_",)}
BUCKET_FAMILIES = ("atom:pd_send_phase_seconds", "atom:pd_kv_transfer_seconds", "atom:request_queue_time_seconds",
                   "atom:time_to_first_token_seconds", "atom:inter_token_latency_seconds", "mesh_router_ttft_seconds",
                   "mooncake_transfer_write_operation_latency", "mooncake_transfer_read_operation_latency",
                   "mooncake_transfer_batch_put_latency", "mooncake_transfer_batch_get_latency",
                   "mooncake_transfer_put_latency", "mooncake_transfer_get_latency", "mooncake_client_rpc_latency")
SAMPLE = re.compile(r"([A-Za-z_:][A-Za-z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+-?\d+)?\s*")
NAME = re.compile(r"[\w.:-]+")
MAX_BYTES = 64 << 20
MISS_LOG = (1, 10, 100, 1000)
FETCH_TIMEOUT_S = 5.0
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # cluster endpoints: never via a proxy


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", file=sys.stderr, flush=True)


def keep(name: str, labels: str, kind: str) -> bool:
    if not name.startswith(PREFIXES[kind]):
        return False
    if name.endswith("_bucket"):
        return name[: -len("_bucket")] in BUCKET_FAMILIES
    return not name.endswith("_created") and 'quantile="' not in labels


def parse(text: str, kind: str) -> dict[str, float]:
    """The kept series of one exposition: {name + labels verbatim: value}."""
    out: dict[str, float] = {}
    prefixes = PREFIXES[kind]
    for line in text.splitlines():
        if not line.startswith(prefixes):  # also drops comments and blank lines
            continue
        m = SAMPLE.fullmatch(line)
        if not m or not keep(m.group(1), m.group(2) or "", kind):
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        if math.isfinite(v):
            out[m.group(1) + (m.group(2) or "")] = v
    return out


def target(name: str, d: dict) -> dict:
    """One target, checked: {url (with /metrics), kind, node, host, role}."""
    if not NAME.fullmatch(name):
        raise ValueError(f"target name {name!r}: letters, digits and _.:- only")
    kind = d.get("kind") or "atom"
    if kind not in KINDS:
        raise ValueError(f"target {name}: kind {kind!r} is not one of {', '.join(KINDS)}")
    url, u = d["url"], urllib.parse.urlsplit(d["url"])
    if u.scheme not in ("http", "https") or not u.netloc:
        raise ValueError(f"target {name}: {url!r} is not an http(s) url")
    if u.path in ("", "/"):
        url = url.rstrip("/") + "/metrics"
    return {"url": url, "kind": kind, "node": d.get("node"), "host": d.get("host"), "role": d.get("role")}


def load_targets(specs: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for spec in specs:  # name=<url>[,key=value...]
        first, *rest = spec.split(",")
        name, _, url = first.partition("=")
        if name in out:
            raise ValueError(f"target {name}: given twice")
        out[name] = target(name, {"url": url, **dict(kv.partition("=")[::2] for kv in rest)})
    return out


def fetch(name: str, tg: dict, timeout: float) -> dict:
    """One target's record: its kept series stamped with its own fetch midpoint, or the error."""
    w0, m0 = time.time(), time.monotonic()
    try:
        req = urllib.request.Request(tg["url"], headers={"Accept": "text/plain; version=0.0.4"})
        with OPENER.open(req, timeout=timeout) as r:
            body = r.read(MAX_BYTES + 1)
        dt = time.monotonic() - m0
        if len(body) > MAX_BYTES:
            raise ValueError(f"exposition over {MAX_BYTES >> 20} MiB")
        m = parse(body.decode("utf-8", "replace"), tg["kind"])
    except Exception as e:  # noqa: BLE001 - a target down is a record, never the scraper's end
        dt = time.monotonic() - m0
        return {"t": round(w0 + dt / 2, 3), "target": name, "error": f"{type(e).__name__}: {e}"[:300]}
    return {"t": round(w0 + dt / 2, 3), "target": name, "m": m, "t_fetch_ms": round(dt * 1e3, 1), "node": tg["node"]}


def gzip_into(path: Path) -> str:
    """path -> path.gz (one more member when it exists), path removed; on failure path stays."""
    gz = path.with_name(path.name + ".gz")
    tmp = path.with_name(path.name + ".gz.tmp")
    try:
        with open(tmp, "wb") as f:
            if gz.exists():
                with open(gz, "rb") as old:
                    shutil.copyfileobj(old, f, 1 << 20)
            with open(path, "rb") as src, gzip.GzipFile(filename=path.name, mode="wb", fileobj=f) as z:
                shutil.copyfileobj(src, z, 1 << 20)
        os.replace(tmp, gz)
        os.remove(path)
    except OSError as e:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return f"not gzipped ({e}); {path.name} kept"
    return f"gzipped to {gz.name}"


def run(a: argparse.Namespace, targets: dict[str, dict]) -> int:
    active = {n: tg for n, tg in targets.items() if tg["kind"] not in MOONCAKE_KINDS or a.mooncake}
    listed = {}
    for n, tg in targets.items():
        listed[n] = {**tg, "keep": KEEP_VERSION, "scraped": n in active}
        if n not in active:
            listed[n]["note"] = f"kind {tg['kind']} is off by default (--mooncake), a third-party endpoint"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    daemon.write_json(a.out.parent / "targets.json", listed)
    if not active:
        log("no target to scrape")
        return 2
    got = daemon.stop_signals()
    kinds = ", ".join(n + "=" + tg["kind"] for n, tg in active.items())
    sched = ", ".join(f"{k} {v}" for k, v in daemon.lower_priority().items())
    log(f"start: {len(active)} targets ({kinds}), every {a.interval:g} s, {sched}, pid {os.getpid()}")
    ok, errors, streak = dict.fromkeys(active, 0), dict.fromkeys(active, 0), dict.fromkeys(active, 0)
    rounds, why = 0, ""
    due = time.monotonic()
    with open(a.out, "a") as out:
        while True:
            if got:
                why = f"signal {got[0]}"
            elif daemon.stop_file_seen(a.stop_file):
                why = "stop-file"
            if why:
                break
            for name, tg in active.items():
                rec = fetch(name, tg, FETCH_TIMEOUT_S)
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if "error" in rec:
                    errors[name] += 1
                    streak[name] += 1
                    if errors[name] in MISS_LOG:
                        log(f"{name}: {rec['error']} (error {errors[name]})")
                else:
                    if streak[name]:
                        log(f"{name}: answers again after {streak[name]} failed fetches")
                    ok[name], streak[name] = ok[name] + 1, 0
            out.flush()
            rounds += 1
            due = daemon.next_due(due, a.interval, min(1.0, a.interval))
            while not got and time.monotonic() < due:
                time.sleep(min(0.25, max(due - time.monotonic(), 0.0)))
                if daemon.stop_file_seen(a.stop_file):
                    break
    done = gzip_into(a.out)
    per = ", ".join(f"{n} {ok[n]} ok / {errors[n]} failed" for n in active)
    log(f"stop ({why}): {rounds} rounds; {per}; {done}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="the JSONL file (<run>/telemetry/scrape.jsonl)")
    ap.add_argument("--stop-file", type=Path, required=True, help="stops when this file exists")
    ap.add_argument("--target", action="append", default=[], help="<name>=<url>[,kind=..][,node=..][,host=..][,role=..]")
    ap.add_argument("--interval", type=float, default=10.0, help="s between rounds (default 10)")
    ap.add_argument("--mooncake", action="store_true", help="scrape mooncake master and client targets (off by default)")
    a = ap.parse_args(argv)
    if a.interval < 0.1:
        ap.error("--interval must be >= 0.1")
    try:
        targets = load_targets(a.target)
    except ValueError as e:
        ap.error(str(e))
    if not targets:
        ap.error("give --target")
    return run(a, targets)


if __name__ == "__main__":
    sys.exit(main())
