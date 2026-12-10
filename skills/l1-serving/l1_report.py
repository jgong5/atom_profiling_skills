#!/usr/bin/env python3
"""Write an L1 run's report-data.json from the host view's /metrics scrape, with no Prometheus.

    l1_report.py <run_dir>

Reads `<run_dir>/host/telemetry/scrape.jsonl.gz` (and `scrape.jsonl`, left by a scraper stopped before its gzip)
with `targets.json`, and writes `<run_dir>/inputs/report-data.json` in the format of ATOM's
`export_report.py --save-data`: ATOM's panels for the deployment (standalone when a server target has that role,
else pd), each statistic ATOM asks of a panel, one point every STEP s over the scrape, each over the WINDOW s
before it. A panel's selector picks the targets by its job (the target's kind) and role, and the series by its
other labels. A histogram's mean is its `_sum` increase over its `_count` increase, a quantile is linear
interpolation over its summed `_bucket` increases, queue and KV-block states are their last sample, cache ratios
are counter increases over the prompt-token increase; an increase is summed over series and a counter reset
counts from zero. A statistic the scrape cannot give gets no points and one `meta.notes` line naming the panel,
the statistic and why. ATOM's `validate_data` checks the file before it is written.
"""

import argparse
import bisect
import functools
import gzip
import importlib.util
import json
import math
import re
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from atomprof import atom_root  # noqa: E402

STEP, WINDOW = 5, 60  # s: collect_metrics.py's REPORT_STEP, and its window at the scraper's 10 s interval
JOB_KIND = {"atom": "atom", "atom-mesh": "router"}  # a panel selector's job -> the scrape target's kind
LABEL = re.compile(r'(\w+)="([^"]*)"')
SELECTOR = re.compile(rf'{LABEL.pattern}(?:,{LABEL.pattern})*')
# export_report.py: cache_count_query_for's counter per state, and query_for's states per cache statistic
CACHE_COUNTER = {"cached": "atom:prefix_cache_cached_tokens_total", "gpu": "atom:prefix_cache_cached_tokens_total",
                 "lmcache": "atom:prefix_cache_offload_tokens_total", "prompt": "atom:prefix_cache_full_tokens_total"}
CACHE_STATES = {"hit": ("cached",), "reuse": ("gpu", "lmcache"), "gpu": ("gpu",), "lmcache": ("lmcache",)}


@functools.cache
def load_exporter():
    """ATOM's export_report module, loaded by path as `l1_timeline.py: load_converter` loads the converter."""
    path = atom_root() / ".github" / "scripts" / "atomesh" / "observability" / "export_report.py"
    spec = importlib.util.spec_from_file_location("export_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@functools.cache
def split(key):
    """A scrape series key `name{labels}` as (name, {label: value})."""
    name, _, rest = key.partition("{")
    return name, dict(LABEL.findall(rest))


def load_scrape(telemetry):
    """{target: [(t, {metric: {series key: (labels, value)}})]} of the scrape's records, by time; errors skipped."""
    out = defaultdict(list)
    for path in (telemetry / "scrape.jsonl.gz", telemetry / "scrape.jsonl"):
        if not path.exists():
            continue
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:  # the torn last line of a scraper killed mid-write
                    continue
                if "m" not in rec:
                    continue
                index = defaultdict(dict)
                for key, v in rec["m"].items():
                    name, labels = split(key)
                    index[name][key] = (labels, v)
                out[rec["target"]].append((rec["t"], index))
    return {name: sorted(recs, key=lambda r: r[0]) for name, recs in out.items()}


def matching(sample, name, want):
    """(labels, value) of a sample's series `name` whose labels include `want`."""
    return [(labels, v) for labels, v in sample.get(name, {}).values() if want.items() <= labels.items()]


def increases(window, name, want):
    """{series key: (labels, increase)} over a target's window of the series `name` whose labels include `want`."""
    out = {}
    for (_, a), (_, b) in zip(window, window[1:]):
        before = a.get(name, {})
        for key, (labels, v) in b.get(name, {}).items():
            if key in before and want.items() <= labels.items():
                u = before[key][1]
                out[key] = (labels, out.get(key, (labels, 0.0))[1] + (v - u if v >= u else v))
    return out


def total(windows, name, want):
    """(summed increase or None without a series, number of series) over the targets' windows."""
    incs = [x for w in windows for _, x in increases(w, name, want).values()]
    return (sum(incs) if incs else None), len(incs)


def last(windows, name, want):
    """The matching series summed over each target's latest sample in its window; None without one."""
    vals = [v for w in windows if w for _, v in matching(w[-1][1], name, want)]
    return sum(vals) if vals else None


def div(a, b):
    return None if a is None or not b else a / b


def quantile(q, buckets):
    """Prometheus's histogram_quantile over {le: cumulative count}: linear inside the bucket holding rank q."""
    bs = sorted(buckets.items())
    if len(bs) < 2 or bs[-1][0] != math.inf or not bs[-1][1]:
        return None
    rank, lo, below = q * bs[-1][1], 0.0, 0.0
    for le, count in bs:
        if count >= rank:
            return lo if le == math.inf else lo + (le - lo) * (rank - below) / (count - below)
        lo, below = le, count
    return None


def value(panel, stat, want, windows):
    """One statistic of a panel over the targets' windows, as ATOM's `query_for` defines it; None when not given."""
    metric, kind = panel["metric"], panel.get("kind")
    if kind == "queues":
        return last(windows, metric, {**want, "state": stat})
    if kind == "blocks":
        r = div(last(windows, metric, {**want, "state": stat}), last(windows, metric, {**want, "state": "total"}))
        return None if r is None else 100 * r
    if kind == "cache":
        prompt, n = total(windows, CACHE_COUNTER["prompt"], want)
        hit = 0.0
        for state in CACHE_STATES[stat]:
            x, k = total(windows, CACHE_COUNTER[state], want)
            if x is None or (panel.get("cache_breakdown") and k != n):  # a tier missing on a series: no value
                return None
            hit += x
        r = div(hit, prompt)
        return None if r is None else 100 * r
    scale = panel.get("scale", 1000)
    if stat == "mean":
        r = div(total(windows, metric + "_sum", want)[0], total(windows, metric + "_count", want)[0])
    else:
        buckets = defaultdict(float)
        for w in windows:
            for labels, x in increases(w, metric + "_bucket", want).values():
                buckets[float(labels["le"])] += x
        r = quantile(load_exporter().STATISTICS[stat], buckets)
    return None if r is None else scale * r


def missing(panel, stat, want, samples):
    """Why the scrape cannot give a panel's statistic, or None when it can."""
    def has(name):
        return any(matching(s, name, want) for recs in samples for _, s in recs)

    metric, kind = panel["metric"], panel.get("kind")
    if kind in ("queues", "blocks"):
        names = [metric]
    elif kind == "cache":
        names = [CACHE_COUNTER[s] for s in ("prompt", *CACHE_STATES[stat])]
    elif stat == "mean":
        names = [metric + "_sum", metric + "_count"]
    elif has(metric + "_count") and not has(metric + "_bucket"):
        return f"{metric} has no buckets in the scrape, so its quantiles are not measured"
    else:
        names = [metric + "_bucket"]
    absent = [n for n in names if not has(n)]
    return f"{', '.join(absent)} absent from the scrape" if absent else None


def report(run_dir):
    """report-data of a run's scrape: {"meta", "panels"} as ATOM's `export_report.py --save-data` writes it."""
    telemetry = run_dir / "host" / "telemetry"
    targets = json.loads((telemetry / "targets.json").read_text())
    scrape = load_scrape(telemetry)
    times = [t for recs in scrape.values() for t, _ in recs]
    if len(times) < 2:
        raise ValueError(f"{telemetry}: fewer than two scrape records, so no increase to report")
    start, end = min(times), max(times)
    grid = [start + i * STEP for i in range(int((end - start) // STEP) + 1)]
    stamps = {name: [t for t, _ in recs] for name, recs in scrape.items()}

    def windows(names, t):
        return [scrape[n][bisect.bisect_right(stamps[n], t - WINDOW):bisect.bisect_right(stamps[n], t)] for n in names]

    def points(panel, stat, want, names):
        return [[t, v] for t in grid if (v := value(panel, stat, want, windows(names, t))) is not None]

    er = load_exporter()
    roles = {d["role"] for d in targets.values() if d["kind"] == "atom"}
    panels, notes = er.panels_for("standalone" if "standalone" in roles else "pd"), []
    for panel in panels:
        if not SELECTOR.fullmatch(panel["selector"]):  # a !=, =~ or !~ matcher would be dropped, not applied
            raise ValueError(f'{panel["id"]}: selector {panel["selector"]!r} is not all label="value" matchers')
        want = dict(LABEL.findall(panel["selector"]))
        kind, role = JOB_KIND[want.pop("job")], want.pop("role", None)
        names = [n for n, d in targets.items() if n in scrape and d["kind"] == kind
                 and (role is None or d["role"] == role)]
        panel["series"], panel["instances"] = {}, {}
        scoped = {n: {"series": {}} for n in names} if panel["role"] != "overall" else {}
        for stat in er.statistics_for(panel):
            why = missing(panel, stat, want, [scrape[n] for n in names])
            if why:
                notes.append(f"{panel['id']} {stat}: {why}")
            panel["series"][stat] = [] if why else points(panel, stat, want, names)
            for n, bundle in scoped.items():
                bundle["series"][stat] = [] if why else points(panel, stat, want, [n])
        for n, bundle in scoped.items():
            if any(bundle["series"].values()):
                panel["instances"][urllib.parse.urlsplit(targets[n]["url"]).netloc] = bundle
    data = {"meta": {"title": "Agentic inference report", "model": "ATOM", "start": start, "end": end,
                     "step": STEP, "window": WINDOW, "source": str(telemetry), "kind": "scrape",
                     "exported_at": time.time(), "notes": notes,
                     "instances": [{"role": r, "instance": i} for r, i in
                                   sorted({(p["role"], i) for p in panels for i in p["instances"]})]},
            "panels": panels}
    er.validate_data(data)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="the L1 run directory (its host/ holds the recording)")
    args = ap.parse_args(argv)
    out = args.run_dir / "inputs" / "report-data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report(args.run_dir), ensure_ascii=False, indent=2, allow_nan=False))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
