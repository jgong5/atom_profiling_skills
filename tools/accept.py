#!/usr/bin/env python3
"""Check a profiling run directory: `accept.py <layer> <run_dir>` (`l1`,
`l2`, `l3` or `sysprof`), or an overview directory: `accept.py overview <dir>`.

Reads `<run_dir>/findings.md` with `read_findings`, which checks the
layer's required keys and types, then checks the artifacts the block names
and the rules each layer must keep. Prints one line per failed check and
exits 1; exits 0 when every check passes. A file the block names that does
not exist is one line, however many keys name it.

An overview directory passes when its `inputs.json` names runs that have a
findings.md, its `overview.html` holds only the elements and attributes the
generator writes (so it loads nothing), a section per run, the same-analysis
result recomputed from the runs, and the fixed text of its language.
"""

import gzip
import json
import os
import re
import string
import sys
from collections import Counter
from fnmatch import fnmatch
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "skills" / "overview")]
from atomprof import findings_block, read_findings, redact_env  # noqa: E402
from overview import LAYERS, STRINGS, same_analysis  # noqa: E402

# Rank directory names `ModelRunner.__init__` builds from TP, DP and PP.
RANK_DIR = re.compile(r"(pp\d+_)?(rank_\d+|dp\d+_tp\d+)")
TRACE = "*_ts_*.pt.trace.json.gz"
EPOCH_US = (1e15, 1e17)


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
    no_window(run, b, "L1 opens no profiler window")
    for i, row in enumerate(b["clock_offsets"]):
        if not row["method"]:
            run.fail(f"clock_offsets[{i}].method: empty")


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


def check_l3(run, b):
    venue, pipe = b["run"]["venue"], b["pipeline"]
    if venue == "standalone":
        if not b["run"]["command"].strip():
            run.fail("run.command: empty; a standalone run needs its repro command")
        ktrace = pipe.get("ktrace")
        if ktrace and not isinstance(ktrace, list):
            run.fail(f"pipeline.ktrace: {ktrace!r}, expected a list of .pftrace.gz paths")
        elif ktrace:
            for i, rel in enumerate(ktrace):
                where = f"pipeline.ktrace[{i}]"
                if isinstance(rel, str) and not rel.endswith(".pftrace.gz"):
                    run.fail(f"{where}: {rel} is not a .pftrace.gz")
                    continue
                path = run.file(rel, where)
                if path:
                    try:
                        with gzip.open(path) as f:
                            while f.read(1 << 20):
                                pass
                    except (OSError, EOFError) as e:
                        run.fail(f"{where}: {rel} does not gunzip: {e}")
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
    if b["run"]["consistency"] is None:
        run.fail(f"run.consistency: null; the {venue} venue needs the consistency result")


def check_sysprof(run, b):
    """A sysprof run dir: run.json, each point's record and artifacts, statuses
    naming their cause, clocks, and the intrusions its mode must record."""
    try:
        manifest = json.loads((run.dir / "run.json").read_text())
    except (OSError, ValueError) as e:
        run.fail(f"run.json: not read: {e}")
        manifest = None
    if isinstance(manifest, dict):
        for key in ("run", "mode"):
            if manifest.get(key) != b[key]:
                run.fail(f"run.json: {key} {manifest.get(key)!r}, the block says {b[key]!r}")
    for i, p in enumerate(b["points"]):
        run.file(f"points/{p['point']}/sysprof-point.json", f"points[{i}].point")
        if p["analysis"] == "ok":
            for key in ("card", "verdict"):
                run.file(p[key], f"points[{i}].{key}")
            run.file(f"artifacts/{p['point']}/run.pftrace.gz", f"points[{i}].analysis")
        elif not p["analysis"].startswith(("not run: ", "failed: ")):
            run.fail(f"points[{i}].analysis: {p['analysis']!r} names no cause "
                     "('not run: ...' or 'failed: ...')")
    for i, c in enumerate(b["clock_offsets"]):
        if not c["method"]:
            run.fail(f"clock_offsets[{i}].method: empty")
        elif c["offset_us"] is None and not c["method"].startswith("not measured"):
            run.fail(f"clock_offsets[{i}]: offset null, method {c['method']!r} is not "
                     "'not measured: ...'")
    kinds = {x["kind"] for x in b["intrusions"]}
    if b["mode"] == "observe" and kinds & {"launch", "load"}:
        run.fail(f"intrusions: {', '.join(sorted(kinds & {'launch', 'load'}))} in an observe "
                 "run, which starts observers only")
    if b["mode"] != "observe" and b["points"] and "load" not in kinds:
        run.fail(f"intrusions: no load entry: the {b['mode']} run has points, so AIPerf ran")
    if b["mode"] == "launch" and b["points"] and "launch" not in kinds:
        run.fail("intrusions: no launch entry: the launch run has points, so it started servers")


CHECKS = {"l1": check_l1, "l2": check_l2, "l3": check_l3, "sysprof": check_sysprof}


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
              "data-result", "data-run", "data-layer", "viewbox", "width", "height", "x", "y",
              "x1", "y1", "x2", "y2", "cx", "cy", "r", "points"}
# No quote, backslash, `@` or `(`: so no url(), image-set(), @import or an escape spelling them.
STYLE_CHARS = set(string.ascii_letters + string.digits + string.whitespace + "#.,:;{}%-_>*[]=")
# The characters `urllib.parse.quote` writes, no leading `/`: no scheme, no host.
RELATIVE = re.compile(r"[A-Za-z0-9_.~%-][A-Za-z0-9_.~%/-]*")


class Page(HTMLParser):
    """What `check_overview` reads of a page."""

    def __init__(self):
        super().__init__()
        self.refused, self.sections, self.results, self.texts = [], set(), [], []
        self.lang = self._t = None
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
        if a.get("id") == "same-analysis":
            self.results.append(a.get("data-result"))
        if self._t:  # a data-t element holds text only; a child element makes its text wrong
            self._t[1] += f"<{tag}>"
            self.texts.append(tuple(self._t[:2]))
        self._t = [a["data-t"], "", tag] if "data-t" in a else None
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
        if self._t:  # so does another element's end tag
            if tag != self._t[2]:
                self._t[1] += f"</{tag}>"
            self.texts.append(tuple(self._t[:2]))
        self._t, self._in_style = None, False

    def close(self):
        if self.cdata_elem in ("style", "script"):  # unclosed: a browser still applies it
            self.refused.append(f"unparsed at end of file {self.rawdata[:40]!r}")
            self.rawdata = ""  # so html.parser 3.12.12 and later do not pass it on as data
        super().close()
        if self.rawdata:  # html.parser before 3.12.12 can open a <style> in super().close() itself
            self.refused.append(f"unparsed at end of file {self.rawdata[:40]!r}")
        if self._t:  # an element open at end of file still shows its text
            self.texts.append(tuple(self._t[:2]))

    def handle_data(self, data):
        if self._t:
            self._t[1] += data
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
    layers = {}
    for rel in rels or []:
        try:
            layers[rel] = findings_block(out / rel, LAYERS)["layer"]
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
        try:
            result = same_analysis([out / r for r in rels])[0]
        except (OSError, ValueError) as e:
            fails.append(f"same analysis: cannot recompute: {e}")
        else:
            sentences = [k for k, _ in page.texts if k.startswith("result_")]
            if page.results != [result] or sentences != [f"result_{result}"]:
                fails.append(f"same analysis: #same-analysis data-result {page.results}, "
                             f"sentence {sentences}, recomputed {result!r}")
    if lang is not None:
        if page.lang != lang:
            fails.append(f"language: <html lang> {page.lang!r}, inputs.json lang {lang!r}")
        wrong = [f"data-t {k!r} reads {t!r}" for k, t in page.texts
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
