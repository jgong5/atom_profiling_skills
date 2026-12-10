# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``convert-kit``: one point of a perf-kit run as the skill's run directory (the importer's map of the design's
section 2.4, in reverse), to read old kit runs through ``SkillRun`` and to build fixtures (stdlib only).

    python -m hostview convert-kit KIT_RUN --point P -o RUN [--cut A:B | --cut window] [--pad S] [--keep]
        [--interactivity FILE]

The raw streams are symlinked, never copied (``cp -rL RUN`` makes a copy that holds them):
  sweep.json hosts, n_decode     run.json: hosts (no exec; no clock offsets, a kit run records none), nodes P, D<i>,
                                 N<i> named by their tag, servers prefill on P and decode<i> on D<i>, the router and
                                 the load on P (the kit ran both there)
  <role dir>/env.txt             launch/<server>.json: argv = its ARGS line (the server's flags), env = its NAME=value
                                 lines, env_partial (the kit recorded some only), log clock UTC (the kit's rule)
  p/, d<i>/, router/ logs        logs/<server>.log: whole logs, dated from the run's start as KitRun dates them
  points/<P>/ AIPerf files       points/<P>/aiperf/<file>: profile_export*, server_metrics_export*,
                                 gpu_telemetry_export*, inputs.json, logs/ and the console aiperf.log
  telemetry/<kind>-<host>.csv    telemetry/<kind>-<host>.csv
  telemetry/scrape.jsonl[.gz]    the same files; with --cut or --keep one rewritten scrape.jsonl.gz: the records of
                                 [the kit window's start + A - pad, its start + B + pad] ('window': the whole window
                                 +- pad) and, with --keep, only the series the skill's scraper keeps (its keep-list
                                 from the package's copy, sampling/scrape.py). Streamed a line at a time: a record
                                 outside the cut is skipped by its stamp, never decoded
  the scrape's target names      telemetry/targets.json: prefill and the router on P, decode<i> on D<i>, store<k> on
                                 P (kind mooncake), each with keep 'kit' (an absent series may be one the kit's
                                 keep-list dropped)
  sysprof/<host>/                sysprof/<node>/ (the node's collector dir, as KitRun finds it)
  points/<P>/cpu/                points/<P>/cpu/: the CPU-layout probe, whose role registry names the producer's
                                 processes (stage, rank, container pid) when its node has no collector procs.jsonl
  --interactivity FILE           inputs/atom/interactivity.py: a copy of ATOM main's file of the servers' tree
Then points/<P>/sysprof-point.json from pointsum: the skill's window, TTFT and event rules over the same records and
logs. Not carried, and listed in run.json converted_from.dropped: the kit's point.json (its window_utc and infx),
client.txt, the Store check and start files and every other kit-only file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from hostview import pointsum
from hostview.runsrc import RUN_SCHEMA, KitRun, SkillRun

AIPERF = ("profile_export", "server_metrics_export", "gpu_telemetry_export", "inputs.json", "logs", "aiperf.log")
PROBE = "cpu"  # points/<P>/cpu: the kit's CPU-layout probe (its role registry)
SCAN_LINES = 200  # lines of a scrape read for its target names (each round has every target that answers)
HEAD_BYTES = 512  # a record's stamp and target come first (both scrapers write t, target, then m)
_HEAD = re.compile(rb'\{\s*"t"\s*:\s*(-?[0-9][0-9.eE+-]*)\s*,\s*"target"\s*:\s*"((?:[^"\\]|\\.)*)"')
_KIND = {"store": "mooncake"}  # a kit target kind -> the skill scraper's


def parse_cut(text: str | None) -> tuple[float, float] | str | None:
    """None, 'window', or A:B seconds after the window start (A < B); ValueError otherwise."""
    if text in (None, "", "window"):
        return text or None
    a, sep, b = text.partition(":")
    try:
        cut = (float(a), float(b)) if sep else None
    except ValueError:
        cut = None
    if cut is None or not all(math.isfinite(x) for x in cut) or not cut[0] < cut[1]:
        raise ValueError(f"--cut {text!r}: give A:B seconds after the window start (A < B), or 'window'")
    return cut


def keep_list():
    """The skill scraper's module, its keep() and KEEP_VERSION: the package's copy (sampling/scrape.py, the same
    bytes as runtime/atom_sysprof_metrics.py), found wherever the package is."""
    from hostview.sampling import scrape

    return scrape


def _link(dst: Path, src: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src.resolve())


def _json(path: Path, d) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1) + "\n")


def _open(p: Path):
    """The scrape file as bytes, read a buffer at a time (a line is one record, up to some 0.4 MB)."""
    return gzip.open(p, "rb") if p.suffix == ".gz" else p.open("rb")


def _head(line: bytes) -> tuple[float, str] | None:
    """A record's stamp and target from its first bytes, without decoding the record; None when they are not
    there (the record is then decoded whole)."""
    m = _HEAD.match(line, 0, HEAD_BYTES)
    if m is None:
        return None
    try:
        return float(m.group(1)), json.loads(b'"' + m.group(2) + b'"')
    except ValueError:
        return None


def _scan_names(files: list[Path]) -> set[str]:
    names: set[str] = set()
    for p in files:
        try:
            with _open(p) as f:
                for _, line in zip(range(SCAN_LINES), f, strict=False):
                    if (h := _head(line)) is not None:
                        names.add(h[1])
                        continue
                    try:
                        names.add(json.loads(line)["target"])
                    except (ValueError, KeyError, TypeError):
                        continue
        except (EOFError, OSError):
            continue
    return names


def rewrite_scrape(files: list[Path], dst: Path, rng: tuple[float, float] | None, keep, kind_of,
                   names: set[str]) -> str:
    """The records of ``files`` inside ``rng`` (scraper clock, epoch s) into one gzip member at ``dst``, with
    ``keep`` (the scraper module) only its keep-list's series for the target's kind (``kind_of``); error records
    stay. Streamed a line at a time: a record outside ``rng`` is skipped by its head (stamp, target), one inside
    is decoded, and written as read without ``keep``. Adds the target names to ``names``; returns what it did."""
    n = {"read": 0, "kept": 0, "outside": 0, "torn": 0, "series dropped": 0}
    stopped = []
    with gzip.open(dst, "wb") as w:
        for p in files:
            with _open(p) as f:
                try:
                    for line in f:
                        body = line.rstrip(b"\r\n")
                        h = _head(body) if body.endswith(b"}") else None  # no closing brace: cut by a killed scraper
                        if h is not None and rng is not None and not rng[0] <= h[0] <= rng[1]:
                            n["read"] += 1
                            n["outside"] += 1
                            names.add(h[1])
                            continue
                        try:
                            d = json.loads(body)
                            t, target = float(d["t"]), d["target"]
                        except (ValueError, KeyError, TypeError):
                            n["torn"] += 1
                            continue
                        n["read"] += 1
                        names.add(target)
                        if rng is not None and not rng[0] <= t <= rng[1]:
                            n["outside"] += 1
                            continue
                        if keep is not None and isinstance(d.get("m"), dict):
                            kind = kind_of(target)
                            m = {k: v for k, v in d["m"].items() if keep.keep(k.partition("{")[0],
                                                                                 k[len(k.partition("{")[0]):], kind)}
                            n["series dropped"] += len(d["m"]) - len(m)
                            d["m"] = m
                            body = json.dumps(d, separators=(",", ":")).encode()
                        w.write(body + b"\n")
                        n["kept"] += 1
                except (EOFError, OSError) as e:  # a .gz cut short: what came before stays
                    stopped.append(f"{p.name}: read stopped ({type(e).__name__})")
    return "rewritten: " + ", ".join(f"{k} {v}" for k, v in n.items()) + "".join(f"; {x}" for x in stopped)


def convert(kit_run: str | Path, point: str, out: str | Path, cut=None, pad: float = 60.0, keep: bool = False,
            interactivity: str | Path | None = None) -> list[str]:
    """Write ``out`` (absent or empty) from ``point`` of the kit run; returns what it did, one line each."""
    k, out = KitRun(kit_run), Path(out)
    try:
        start, win = k.start(), k.window(point)
        nodes = k.nodes()
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"convert-kit: {kit_run}: point {point}: {type(e).__name__}: {e}") from e
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"convert-kit: {out} exists and is not empty")
    if interactivity is not None and not Path(interactivity).is_file():
        raise SystemExit(f"convert-kit: --interactivity {interactivity}: not a file")
    out.mkdir(parents=True, exist_ok=True)
    dropped: list[str] = []
    per_host = Counter(n.host for n in nodes)
    hosts = list(per_host)
    P = nodes[0]

    def server(name: str, role: str, node) -> dict:
        e = {"name": name, "node": node.role, "url": "", **({"role": role} if role else {})}
        if (log := k.log(name)) is not None:
            _link(out / "logs" / f"{name}.log", log.path)
            e["log"] = {"kind": "path", "path": str(log.path)}
        if (snap := k.launch(name)) is not None:
            _json(out / "launch" / f"{name}.json", {
                "argv": snap["argv"] or [], "env": snap["env"], "env_partial": True,
                "log_clock": {"gmtoff": 0, "source": "kit run: UTC"}, "converted_from": snap["source"]})
            e["snapshot"] = f"launch/{name}.json"
        return e

    servers = [server("prefill", "prefill", P)] + [server(f"decode{n.role[1:]}", "decode", n)
                                                   for n in nodes if n.role.startswith("D")]
    router = server("router", "", P)
    kit_files = {"sweep.json", "points", "telemetry", "sysprof", "p", "router", *(f"d{n.role[1:]}" for n in nodes)}
    dropped += sorted(e.name for e in k.root.iterdir() if e.name not in kit_files)
    pd = k.root / "points" / point
    for e in sorted(pd.iterdir()):
        if e.name.startswith(AIPERF):
            _link(out / "points" / point / "aiperf" / e.name, e)
        elif e.name == PROBE and e.is_dir():  # the producer's role registry when it has no collector
            _link(out / "points" / point / PROBE, e)
        else:
            dropped.append(f"points/{point}/{e.name}")
    tel = k.root / "telemetry"
    for f in sorted(tel.glob("*.csv")):
        if any(f.stem.endswith(f"-{h}") for h in hosts):
            _link(out / "telemetry" / f.name, f)
    files, how = k.scrape_files(), "none: no telemetry/scrape.jsonl[.gz]"
    names = set(k.targets()) | _scan_names(files)
    kinds = {t.name: t.kind for t in k.targets(names).values()}

    def kind_of(name: str) -> str:  # the scraper's kind; a name the scan missed by the kit's naming rule
        if name not in kinds:
            kinds[name] = getattr(k.targets({name}).get(name), "kind", "atom")
        return _KIND.get(kinds[name], kinds[name])

    km = keep_list() if keep and files else None
    rng = None
    if cut == "window":
        rng = (win[0] - pad, win[1] + pad)
    elif cut is not None:
        rng = (win[0] + cut[0] - pad, win[0] + cut[1] + pad)
    if files and (rng is not None or km is not None):
        how = rewrite_scrape(files, out / "telemetry" / "scrape.jsonl.gz", rng, km, kind_of, names)
    elif files:
        for f in files:
            _link(out / "telemetry" / f.name, f)
        how = "linked: " + ", ".join(f.name for f in files)
    keep_note = "kit" + (f"; then {km.KEEP_VERSION} (convert-kit --keep)" if km is not None else "")
    try:
        urls = {d.get("name"): d.get("url") or "" for d in json.loads((tel / "targets.json").read_text())}
    except (OSError, ValueError, TypeError, AttributeError):
        urls = {}
    by_idx = {n.idx: n for n in nodes}
    if files:
        _json(out / "telemetry" / "targets.json", {
            t.name: {"url": urls.get(t.name, ""), "node": by_idx[t.node].role, "host": by_idx[t.node].host,
                     "role": t.role, "kind": _KIND.get(t.kind, t.kind), "keep": keep_note, "scraped": True}
            for t in k.targets(names).values()})
    austin = ""
    for n, d in k.collector_dirs():
        _link(out / "sysprof" / n.role, d)
        if (d / "samples").is_dir() and any((d / "samples").iterdir()):
            austin = "the kit's collector (stack samples present)"
    if interactivity is not None:
        (out / "inputs" / "atom").mkdir(parents=True)
        shutil.copyfile(interactivity, out / "inputs" / "atom" / "interactivity.py")
        ia = {"root": str(Path(interactivity).resolve().parent), "source": "convert-kit --interactivity"}
    else:
        ia = {"root": "the kit run", "why": "a kit run records none: give convert-kit --interactivity"}
    _json(out / "run.json", {
        "schema": RUN_SCHEMA, "run": out.name, "mode": "converted", "created_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "converted_from": {"kind": "kit", "run": str(k.root.resolve()), "point": point, "scrape": how,
                           "dropped": dropped},
        "atom": {"interactivity": ia}, "hosts": [{"name": h, "exec": [], "clock": {}} for h in hosts],
        "nodes": [{"name": n.role, "host": n.host, "tag": n.role, "gpus": [],
                   "gpu_source": "host-all" if per_host[n.host] == 1 else "unidentified"} for n in nodes],
        "servers": servers, "router": router, "services": [], "load": {"node": P.role, "host": P.host},
        "record": {"austin": austin},
        "observers": ([{"kind": "scraper", "host": P.host, "node": P.role}] if files else [])
        + [{"kind": "node-sampler", "host": h} for h in hosts if k.telemetry(h, "sched")],
        "status": "converted"})
    src = SkillRun(out)
    pj = pointsum.summarize(src, point)
    pj["notes"].append(f"converted from the kit run {k.root.name} point {point} (convert-kit)")
    _json(out / "points" / point / "sysprof-point.json", pj)
    return [f"{out}: {len(nodes)} nodes ({', '.join(n.tag for n in nodes)}), point {point}", f"scrape: {how}",
            f"window (records, ns): {pj.get('window_ns')}; kit window_utc {k.point(point)['window_utc']}",
            f"not carried: {', '.join(dropped) or 'nothing'}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hostview convert-kit",
                                 description="one point of a perf-kit run as a sysprof run dir (run.json)")
    ap.add_argument("kit_run")
    ap.add_argument("--point", required=True)
    ap.add_argument("-o", "--out", required=True, help="the run dir to write (absent or empty)")
    ap.add_argument("--cut", help="rewrite the scrape to A:B seconds after the kit window's start, or 'window'")
    ap.add_argument("--pad", type=float, default=60.0, help="seconds kept around the cut (default 60)")
    ap.add_argument("--keep", action="store_true", help="rewrite the scrape with the skill scraper's keep-list")
    ap.add_argument("--interactivity", help="ATOM main's .github/scripts/atomesh/interactivity.py, copied in")
    a = ap.parse_args(argv)
    try:
        cut = parse_cut(a.cut)
    except ValueError as e:
        ap.error(str(e))
    if a.pad < 0:
        ap.error("--pad must be >= 0")
    for line in convert(a.kit_run, a.point, a.out, cut, a.pad, a.keep, a.interactivity):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
