#!/usr/bin/env python3
"""Check a profiling run directory: `accept.py <layer> <run_dir>` (`l1`,
`l2` or `l3`), or an overview directory: `accept.py overview <dir>`.

Reads `<run_dir>/findings.md` with `read_findings`, which checks the
layer's required keys and types, then checks the artifacts the block names
and the rules each layer must keep. Prints one line per failed check and
exits 1; exits 0 when every check passes. A file the block names that does
not exist is one line, however many keys name it. An L1 run with the host
view (its `host` key) has a Perfetto timeline, read through trace_processor
from ATOM_SYSPROF_TP_BIN, and its recording under `<run_dir>/host`.

An overview directory passes when its `inputs.json` names runs that have a
findings.md, its `overview.html` holds only the elements and attributes the
generator writes (so it loads nothing), a section per run, the same-analysis
result recomputed from the runs, each L1 run's host view values as its
block gives them, and the fixed text of its language.
"""

import gzip
import json
import os
import re
import string
import struct
import sys
import zlib
from collections import Counter
from fnmatch import fnmatch
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "skills" / "overview"), str(ROOT / "skills" / "l1-serving"),
                str(ROOT / "skills" / "l3-kernel-pipeline")]
from atomprof import findings_block, read_findings, redact_env  # noqa: E402
from hostview.analyze import REPORT  # noqa: E402
from hostview.coverage import STATUSES  # noqa: E402
from hostview.runsrc import SkillRun  # noqa: E402
from l1_timeline import panel_series  # noqa: E402
from l3_ktrace_view import LAUNCH, read_pftrace  # noqa: E402
from overview import LAYERS, STRINGS, host_summary, same_analysis  # noqa: E402

# Rank directory names `ModelRunner.__init__` builds from TP, DP and PP.
RANK_DIR = re.compile(r"(pp\d+_)?(rank_\d+|dp\d+_tp\d+)")
TRACE = "*_ts_*.pt.trace.json.gz"
EPOCH_US = (1e15, 1e17)
EPOCH_NS = (1e18, 1e20)


class Run:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.fails = []
        self.missing = {}  # path as the block names it -> keys naming it

    def fail(self, line):
        self.fails.append(line)

    def file(self, rel, where):
        """`<run_dir>/<rel>`, or None, recording it as missing, when it does not exist."""
        if not isinstance(rel, str) or not rel:
            self.fail(f"{where}: expected a path, got {rel!r}")
            return None
        path = self.dir / rel
        if path.exists():
            return path
        self.missing.setdefault(rel, []).append(where)
        return None

    def lines(self):
        return [f"{rel}: missing (named by {', '.join(keys)})"
                for rel, keys in self.missing.items()] + self.fails


def no_window(run, block, why):
    if any(i["kind"] == "window" for i in block["intrusions"]):
        run.fail(f"intrusions: holds a window entry; {why}")


def check_l1(run, b):
    if "host" in b:
        check_host(run, b)
    else:
        chrome_timeline(run, b)
    no_window(run, b, "L1 opens no profiler window")
    for i, row in enumerate(b["clock_offsets"]):
        if not row["method"]:
            run.fail(f"clock_offsets[{i}].method: empty")


def chrome_timeline(run, b):
    path = run.file(b["timeline"], "timeline")
    if path:
        try:
            with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
                trace = json.load(f)
        except (OSError, EOFError, ValueError) as e:
            run.fail(f"timeline: {b['timeline']} does not parse: {e}")
        else:
            events = trace.get("traceEvents") if isinstance(trace, dict) else trace
            events = [e for e in events or [] if isinstance(e, dict)]
            phases = {e.get("ph") for e in events}
            if "X" not in phases:
                run.fail("timeline: no AIPerf request spans (ph X events)")
            if "C" not in phases:
                run.fail("timeline: no counter tracks (ph C events)")
            bad = [e["ts"] for e in events if "ts" in e and not (
                isinstance(e["ts"], (int, float)) and EPOCH_US[0] <= e["ts"] <= EPOCH_US[1])]
            if bad:
                run.fail(f"timeline: {len(bad)} ts outside Unix-epoch microseconds "
                         f"(1e15-1e17), first {bad[0]!r}")


def check_host(run, b):
    """L1 with the host view: its Perfetto timeline, card and verdict, the recording's collection, its clocks,
    the span mode's state and the statuses of the missing inputs."""
    h = b["host"]
    path = run.file(b["timeline"], "timeline")
    if path:
        for line in perfetto_timeline(path, run.dir / REPORT):
            run.fail(f"timeline: {line}")
    run.file(h["card"], "host.card")
    run.file(h["verdict"]["path"], "host.verdict.path")
    try:
        recorded = [i for i in SkillRun(run.dir / "host").manifest.get("intrusions") or []
                    if i.get("kind") == "collection"]
    except (OSError, ValueError, AttributeError) as e:
        run.fail(f"host/run.json: not read: {e}")
    else:
        if not recorded:
            run.fail("host/run.json: records no collection intrusion")
        else:
            lo, hi = min(i["start_us"] for i in recorded), max(i["end_us"] for i in recorded)
            if not any(i["kind"] == "collection" and i["start_us"] <= lo and i["end_us"] >= hi
                       for i in b["intrusions"]):
                run.fail(f"intrusions: no collection entry covers the recording's, {lo}-{hi} us (host/run.json)")
    for i, c in enumerate(h["clocks"]):
        if not c["method"]:
            run.fail(f"host.clocks[{i}].method: empty")
        elif None in (c["start_us"], c["end_us"]) and not c["method"].startswith("not measured"):
            run.fail(f"host.clocks[{i}]: offset null, method {c['method']!r} is not 'not measured: ...'")
    if h["spans"]:
        tp = h["tp_state"]
        if not isinstance(tp, str):
            run.fail("host.tp_state: null with spans on")
        elif not isinstance(h["records_lost"], int) and not tp.startswith("not measured"):
            run.fail(f"host.records_lost: null with spans on, and tp_state {tp!r} is not 'not measured: ...'")
    for i, m in enumerate(h["missing"]):
        if not m["status"].startswith(STATUSES):
            run.fail(f"host.missing[{i}].status: {m['status']!r} does not start with one of {list(STATUSES)}")


def perfetto_timeline(path, report_path) -> list:
    """What a host view timeline lacks: request slices, a counter track per report-data series (when
    report-data exists), Unix-epoch nanoseconds on every slice and counter."""
    tp_bin = os.environ.get("ATOM_SYSPROF_TP_BIN") or ""
    if not os.access(tp_bin, os.X_OK):
        return ["not read: trace_processor_shell not found (set ATOM_SYSPROF_TP_BIN)"]
    want = []
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text())
            want = [name for name, _, _ in panel_series(report["panels"])]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            return [f"{REPORT} does not read: {e!r}"]
    from hostview.query import _rows, _tp

    try:
        tp = _tp(str(path))
    except Exception as e:  # noqa: BLE001 - perfetto's import and load errors share no type
        return [f"{path.name} does not load: {e}"]
    try:
        requests = _rows(tp, "SELECT count(*) AS n FROM slice WHERE name = 'request'")[0]["n"]
        tracks = {r["name"] for r in _rows(tp, "SELECT name FROM counter_track")}
        bad = _rows(tp, f"SELECT count(*) AS n, min(ts) AS ts FROM (SELECT ts FROM slice UNION ALL SELECT ts "
                        f"FROM counter) WHERE ts < {EPOCH_NS[0]:.0f} OR ts > {EPOCH_NS[1]:.0f}")[0]
    finally:
        tp.close()
    lost = [n for n in want if n not in tracks]
    return ((["no request slice"] if not requests else [])
            + ([f"no counter track for {len(lost)} report-data series, first {lost[0]!r}"] if lost else [])
            + ([f"{bad['n']} ts outside Unix-epoch nanoseconds (1e18-1e20), first {bad['ts']}"] if bad["n"] else []))


def check_l2(run, b):
    cap = b["capture"]
    for where, env in (("capture.server_env", cap["server_env"]),
                       ("capture.server_profiler_flags", cap["server_profiler_flags"])):
        if isinstance(env, dict):
            on = sorted(k for k, v in env.items() if k.startswith("ATOM_PROFILER_")
                        and k != "ATOM_PROFILER_TIMEOUT" and v in ("1", 1))
            if on:
                run.fail(f"{where}: profiler flag set to 1: {', '.join(on)}")
    if cap["window"] is not None:
        pi = cap["polluted_interval"]
        if not (isinstance(pi, list) and len(pi) == 2
                and all(isinstance(x, (int, float)) for x in pi) and pi[0] < pi[1]):
            run.fail(f"capture.polluted_interval: {pi!r}, expected [start, end] with start "
                     "before end when capture.window is set")
    else:
        no_window(run, b, "capture.window is null")

    if not b["ranks"]:
        run.fail("ranks: empty")
    inputs = Path(os.path.abspath(run.dir / "inputs"))
    by_dir, gone = {}, set()
    for i, r in enumerate(b["ranks"]):
        where = f"ranks[{i}].trace"
        path = Path(os.path.abspath(run.dir / r["trace"]))
        if (inputs not in path.parents or not RANK_DIR.fullmatch(path.parent.name)
                or not fnmatch(path.name, TRACE)):
            run.fail(f"{where}: {r['trace']} is not a {TRACE} in a rank directory under inputs/")
            continue
        by_dir.setdefault(path.parent, []).append(i)
        if not run.file(r["trace"], where):
            gone.add(path.parent)
    found = {d for d in inputs.rglob("*") if d.is_dir() and RANK_DIR.fullmatch(d.name)}
    for d in sorted(found | set(by_dir)):
        rel = d.relative_to(os.path.abspath(run.dir))
        if d not in by_dir:
            run.fail(f"{rel}: rank directory has no ranks entry")
        elif len(by_dir[d]) > 1:
            run.fail(f"{rel}: {len(by_dir[d])} ranks entries, expected one")
        n = len(list(d.glob(TRACE)))
        if n != 1 and d not in gone:
            run.fail(f"{rel}: {n} {TRACE} files, expected one")
    want = Counter(r["rank"] for r in b["ranks"])
    rows = Counter(row["rank"] for row in b["rank_steps"])
    for rank in set(want) | set(rows):
        if rows[rank] != want[rank]:
            run.fail(f"rank_steps: {rows[rank]} rows for rank {rank!r}, "
                     f"{want[rank]} ranks entries")

    h = b["l3_handoff"]
    if not h["kernel"]:
        run.fail("l3_handoff.kernel: empty")
    for key in ("grid", "block"):  # null where kineto lacks it; L3's counting run fills it
        v = h[key]
        if v is not None and not (v and all(isinstance(x, int) and x > 0 for x in v)):
            run.fail(f"l3_handoff.{key}: {v!r}, expected positive integers")
    if h["shapes"] in (None, "", [], {}):
        run.fail("l3_handoff.shapes: empty")
    for where, env in (("capture.server_env", cap["server_env"]),
                       ("l3_handoff.server_env", h["server_env"])):
        if env:
            clear = sorted(k for k, v in redact_env(env).items() if v != env[k])
            if clear:
                run.fail(f"{where}: not <redacted>: {', '.join(clear)}")


# The proposal fields every direction of a panorama run carries, and the statuses it may have.
PROPOSAL = ("location", "change", "mechanism", "prerequisites", "risks", "experiment", "accept_reject", "status")
STATUS = ("proposed", "implemented", "validated")
PHASE_CLASSES = ("compute", "memory", "wait", "sync", "mixed", "control")


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_ktrace(run, b, kt, in_situ):
    """`pipeline.ktrace`: its mode, each rank's native trace and launches, the perturbation, and panorama's views,
    phase classes and proposal fields."""
    if not isinstance(kt, dict):
        run.fail(f"pipeline.ktrace: a {type(kt).__name__}, expected the object "
                 "{mode, build, trees, kernels, phases, ..., ranks: [{rank, ordinals, launches, trace, view}]}")
        return
    if kt.get("mode") not in ("probe", "panorama"):
        run.fail(f"pipeline.ktrace.mode: {kt.get('mode')!r}, expected probe or panorama")
    ranks = kt.get("ranks")
    if not (isinstance(ranks, list) and ranks and all(isinstance(r, dict) for r in ranks)):
        run.fail(f"pipeline.ktrace.ranks: {ranks!r}, expected a non-empty list of objects")
        ranks = []
    for i, r in enumerate(ranks):
        where = f"pipeline.ktrace.ranks[{i}]"
        launches, ordinals = r.get("launches"), r.get("ordinals")
        if not (isinstance(launches, int) and isinstance(ordinals, list) and launches == len(ordinals)):
            run.fail(f"{where}.launches: {launches!r}, expected the length of ordinals {ordinals!r}")
        rel = r.get("trace")
        if isinstance(rel, str) and not rel.endswith(".pftrace.gz"):
            run.fail(f"{where}.trace: {rel} is not a .pftrace.gz")
        elif path := run.file(rel, f"{where}.trace"):
            try:
                tracks = read_pftrace(path)["tracks"]
            except (OSError, EOFError, zlib.error, struct.error, ValueError, TypeError) as e:
                run.fail(f"{where}.trace: {rel} does not decode as a KTRACE trace: {e}")
            else:
                n = sum(bool(LAUNCH.fullmatch(t["name"])) for t in tracks)
                if n != launches:
                    run.fail(f"{where}.trace: {rel} holds {n} launch tracks, launches says {launches!r}")
        if kt.get("mode") == "panorama":
            run.file(r.get("view"), f"{where}.view")

    p = b["run"]["perturbation"]
    p = p if isinstance(p, dict) else {}
    for key in ("traced_ratio", "build_switch_ratio"):
        if not is_num(p.get(key)):
            run.fail(f"run.perturbation.{key}: {p.get(key)!r}, expected a number")
    if in_situ:
        runs = p.get("runs")
        if not (isinstance(runs, dict) and runs):
            run.fail(f"run.perturbation.runs: {runs!r}, expected an object of runs")
        else:
            for name, r in runs.items():
                step = r.get("step_ms") if isinstance(r, dict) else None
                if not is_num(step):
                    run.fail(f"run.perturbation.runs.{name}.step_ms: {step!r}, expected a number in situ")

    if kt.get("mode") != "panorama":
        return
    phases = kt.get("phases")
    if not isinstance(phases, list):
        run.fail(f"pipeline.ktrace.phases: {phases!r}, expected a list")
        phases = []
    for i, ph in enumerate(phases):
        c = ph.get("class") if isinstance(ph, dict) else None
        if c not in PHASE_CLASSES:
            run.fail(f"pipeline.ktrace.phases[{i}].class: {c!r}, expected one of {', '.join(PHASE_CLASSES)}")
    for i, d in enumerate(b["directions"]):
        gone = [k for k in PROPOSAL if k not in d]
        if gone:
            run.fail(f"directions[{i}]: missing {', '.join(gone)}; a panorama run's directions carry "
                     "the proposal fields")
        elif d["status"] not in STATUS:
            run.fail(f"directions[{i}].status: {d['status']!r}, expected one of {', '.join(STATUS)}")


def check_l3(run, b):
    venue, pipe = b["run"]["venue"], b["pipeline"]
    ktrace = pipe.get("ktrace")
    if venue == "standalone" and not b["run"]["command"].strip():
        run.fail("run.command: empty; a standalone run needs its repro command")
    if ktrace is not None:
        check_ktrace(run, b, ktrace, venue != "standalone")
    if venue != "standalone" and b["run"]["consistency"] is None:
        run.fail(f"run.consistency: null; the {venue} venue needs the consistency result")
    if venue == "standalone" or ktrace is not None:  # KTRACE and ATT never share a run
        return
    att = pipe.get("att")
    if not isinstance(att, dict):
        run.fail(f"pipeline.att: missing; the {venue} venue needs ATT")
        att = {}
    if "stats_csv" in att:
        run.file(att["stats_csv"], "pipeline.att.stats_csv")
    elif att:
        run.fail("pipeline.att.stats_csv: missing")
    if att and not (isinstance(att.get("hotspots"), list) and att["hotspots"]):
        run.fail("pipeline.att.hotspots: expected a non-empty list")
    if not (isinstance(pipe.get("counters"), dict) and pipe["counters"]):
        run.fail("pipeline.counters: expected a non-empty object")


CHECKS = {"l1": check_l1, "l2": check_l2, "l3": check_l3}


def check(layer, run_dir) -> list:
    """One line per failed check of `run_dir` as a `layer` run; empty when all pass."""
    findings = Path(run_dir) / "findings.md"
    try:
        block = read_findings(findings)
    except OSError as e:
        return [f"{findings}: {e.strerror}"]
    except ValueError as e:
        return str(e).splitlines()
    if block["layer"] != layer:
        return [f"layer: {block['layer']!r}, expected {layer!r}"]
    run = Run(run_dir)
    CHECKS[layer](run, block)
    for i, v in enumerate(block["viewers"]):
        run.file(v["path"], f"viewers[{i}].path")
    return run.lines()


# What the overview generator writes: a page holding anything else may load a resource.
ELEMENTS = {"html", "head", "meta", "title", "style", "body", "h1", "h2", "h3", "section", "div",
            "p", "span", "code", "pre", "a", "ul", "li", "table", "tr", "th", "td", "details",
            "summary", "svg", "rect", "line", "polyline", "circle", "text"}
ATTRIBUTES = {"lang", "charset", "name", "content", "id", "class", "open", "href", "data-t",
              "data-result", "data-run", "data-layer", "data-host", "viewbox", "width", "height", "x", "y",
              "x1", "y1", "x2", "y2", "cx", "cy", "r", "points"}
# No quote, backslash, `@` or `(`: so no url(), image-set(), @import or an escape spelling them.
STYLE_CHARS = set(string.ascii_letters + string.digits + string.whitespace + "#.,:;{}%-_>*[]=")
# The characters `urllib.parse.quote` writes, no leading `/`: no scheme, no host.
RELATIVE = re.compile(r"[A-Za-z0-9_.~%-][A-Za-z0-9_.~%/-]*")


class Page(HTMLParser):
    """What `check_overview` reads of a page."""

    def __init__(self):
        super().__init__()
        self.refused, self.sections, self.results = [], set(), []
        self.marked = {"data-t": [], "data-host": []}  # per attribute: (run, key, text, href) of each element
        self.lang = self._m = self._run = None
        self.style, self._in_style = "", False

    def handle_starttag(self, tag, attrs):
        if tag not in ELEMENTS:
            self.refused.append(f"<{tag}>")
        for k, v in attrs:
            if k not in ATTRIBUTES or (k == "href" and (tag != "a" or not RELATIVE.fullmatch(v or ""))):
                self.refused.append(f"<{tag} {k}={v!r}>")
        a = dict(attrs)
        if tag == "html" and self.lang is None:
            self.lang = a.get("lang")
        if tag == "section" and "data-run" in a:
            self.sections.add((a["data-run"], a.get("data-layer")))
            self._run = a["data-run"]
        if a.get("id") == "same-analysis":
            self.results.append(a.get("data-result"))
        if self._m:  # a data-t or data-host element holds text only; a child element makes its text wrong
            self._m[3] += f"<{tag}>"
            self._mark()
        attr = next((k for k in self.marked if k in a), None)
        self._m = [attr, self._run, a[attr], "", a.get("href"), tag] if attr else None
        self._in_style = tag == "style"

    # A browser and html.parser can end these at different places; the generator writes none.
    def handle_startendtag(self, tag, attrs):
        self.refused.append(f"<{tag}/>")

    def handle_decl(self, decl):
        if decl != "DOCTYPE html":
            self.refused.append(repr(f"<!{decl}"[:40]))

    def handle_comment(self, data):
        self.refused.append(repr(f"<!--{data}"[:40]))

    def unknown_decl(self, data):
        self.refused.append(repr(f"<![{data}"[:40]))

    def handle_pi(self, data):
        self.refused.append(repr(f"<?{data}"[:40]))

    def handle_endtag(self, tag):
        if self._m:  # so does another element's end tag
            if tag != self._m[5]:
                self._m[3] += f"</{tag}>"
            self._mark()
        self._m = None
        self._in_style = False

    def close(self):
        if self.cdata_elem in ("style", "script"):  # unclosed: a browser still applies it
            self.refused.append(f"unparsed at end of file {self.rawdata[:40]!r}")
            self.rawdata = ""  # so html.parser 3.12.12 and later do not pass it on as data
        super().close()
        if self.rawdata:  # html.parser before 3.12.12 can open a <style> in super().close() itself
            self.refused.append(f"unparsed at end of file {self.rawdata[:40]!r}")
        if self._m:  # an element open at end of file still shows its text
            self._mark()

    def _mark(self):
        self.marked[self._m[0]].append(tuple(self._m[1:5]))

    def handle_data(self, data):
        if self._m:
            self._m[3] += data
        if self._in_style:
            self.style += data


def check_overview(out) -> list:
    """One line per failed check of an overview directory; empty when all pass."""
    out, fails = Path(out), []
    lang = rels = None
    try:
        inputs = json.loads((out / "inputs.json").read_text())
    except (OSError, ValueError) as e:
        fails.append(f"inputs.json: {e}")
    else:
        if (isinstance(inputs, dict) and isinstance(inputs.get("lang"), str)
                and isinstance(inputs.get("runs"), list) and all(isinstance(r, str) for r in inputs["runs"])):
            lang, rels = inputs["lang"], inputs["runs"]
        else:
            fails.append('inputs.json: expected {"lang": <string>, "runs": [<path>, ...]}')
    layers, hosts = {}, {}
    for rel in rels or []:
        try:
            block = findings_block(out / rel, LAYERS)
            layers[rel] = block["layer"]
            hosts[rel] = host_summary(rel, block["host"]) if block["layer"] == "l1" and "host" in block else []
        except OSError as e:
            fails.append(f"inputs.json: run {rel}: {e.strerror}")
        except ValueError as e:
            fails.append(f"inputs.json: run {rel}: {e}")
    runs_ok = rels is not None and not fails
    page = Page()
    try:
        html = (out / "overview.html").read_text(encoding="utf-8")
        # html.parser before 3.12.12 ends a <style> at `</ style>` or `</style\v>`, which a browser
        # does not, and raises on `<![foo[`. A browser ends a comment opened `<!-->` or `<!--->` at that
        # `>`; html.parser does so only from 3.12.12 and only when no `-->` follows. Refuse all three, and
        # blank them so every html.parser reads text (a space, as deleting them can join their neighbours
        # into a new one).
        odd = r"</(?![a-z][a-z0-9]*>)|<!\[(?!CDATA\[)|<!---?>"
        page.refused += [repr(m[:40]) for m in re.findall(f"(?:{odd}).*", html)]
        page.feed(re.sub(odd, " ", html))
        page.close()
    except (OSError, ValueError) as e:
        return fails + [f"overview.html: {e}"]
    bad_style = sorted(set(page.style) - STYLE_CHARS)
    if page.refused or bad_style:
        fails.append("overview.html: may load a resource: "
                     + ", ".join([*dict.fromkeys(page.refused)]
                                 + ([f"<style> holds {''.join(bad_style)!r}"] if bad_style else [])))
    if runs_ok:
        missing = [f'<section data-run="{r}" data-layer="{layers[r]}">' for r in rels
                   if (r, layers[r]) not in page.sections]
        if missing:
            fails.append(f"sections: missing {', '.join(missing)}")
        for r in rels:
            got = [h[1:] for h in page.marked["data-host"] if h[0] == r]
            if got != hosts[r]:
                wrong = [f"{k} {t!r}" + (f" -> {u}" if u else "") for k, t, u in hosts[r] if (k, t, u) not in got]
                extra = [f"{k} {t!r}" for k, t, u in got if (k, t, u) not in hosts[r]]
                fails.append(f"host: run {r}: the page lacks {wrong or 'nothing'}, and shows {extra or 'nothing'} "
                             "the block does not give")
        try:
            result = same_analysis([out / r for r in rels])[0]
        except (OSError, ValueError) as e:
            fails.append(f"same analysis: cannot recompute: {e}")
        else:
            sentences = [k for _, k, _, _ in page.marked["data-t"] if k.startswith("result_")]
            if page.results != [result] or sentences != [f"result_{result}"]:
                fails.append(f"same analysis: #same-analysis data-result {page.results}, "
                             f"sentence {sentences}, recomputed {result!r}")
    if lang is not None:
        if page.lang != lang:
            fails.append(f"language: <html lang> {page.lang!r}, inputs.json lang {lang!r}")
        wrong = [f"data-t {k!r} reads {t!r}" for _, k, t, _ in page.marked["data-t"]
                 if t != STRINGS.get(k, {}).get(lang)]
        if wrong:
            fails.append(f"language: not the {lang!r} string: {', '.join(wrong)}")
    return fails


def main(argv) -> int:
    if len(argv) != 2 or argv[0] not in (*CHECKS, "overview"):
        print(f"usage: accept.py {{{','.join(CHECKS)},overview}} <dir>", file=sys.stderr)
        return 2
    lines = check_overview(argv[1]) if argv[0] == "overview" else check(*argv)
    for line in lines:
        print(line)
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
