---
name: atom-profiling-overview
description: "Put chosen ATOM profiling runs (L1 serving, L2 forward step, L3 kernel pipeline) on one self-contained HTML page: a summary with each layer's verdict, every intrusion and whether the runs belong to one analysis, then each run's charts, tables, findings prose and viewer links. Use when asked for an overview, a summary page or the whole performance picture of profiling runs, or for a 总览 or 汇总 of them. Reads only what the runs wrote; profiles nothing."
---

# atom-profiling-overview

Puts the run directories the layer skills wrote on one page that opens
offline in any browser.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/overview`
if that exists, otherwise the directory this file was read from, with
symlinks resolved (`realpath`), since `../..` has to reach this repository.
`<repo>` is `<skill-dir>/../..`; `<repo>/shared/conventions.md` describes a
run directory and its findings block.

## Which runs

The user names the layers (l1, l2, l3). For each named layer:

1. the directories the user names;
2. otherwise the run directories that layer's skill wrote in this session;
3. otherwise the newest `./atomprof_runs/<layer>-*` (the names sort by
   their UTC stamp).

List the chosen directories, each L3 run with `run.venue` from its
findings block, and let the user confirm or change them before generating.
A layer may give several runs, such as one L2 window per instance of a
disaggregated deployment.

## What the runs hold

The generator reads, per run, only:

- `findings.md`: the prose up to the last fenced json block, and that
  block, whose `layer` decides the run's layer. A key the block lacks shows
  as not recorded;
- L1: `inputs/report-data.json`, the Prometheus panels the time series
  draws;
- L2: nothing else; `capture.l1_baseline_forward_ms` is compared with L1's
  `l2_handoff.baseline_forward_ms`;
- L3: `inputs/l2_findings.md`, the copy of the L2 findings the run started
  from, compared byte for byte with each chosen L2 run's `findings.md`
  (an in-service run copies none, so its pair reads not checked); the
  phase totals and counts from the file `pipeline.ktrace_summary` names,
  in any venue.

## The page

A summary: each run with its layer, deployment and verdict, whether the
runs belong to one analysis (`one`, `partial`, `mismatch`, or `none` with
one layer) with each compared pair and both values, and every intrusion.
Then one folded section per run: L1's TTFT split, ITL against batch size,
throughput, failures, anomalies and a time series with the anomaly windows
shaded; L2's per-rank steps, category shares, top kernels, inflation and L3
handoff; L3's consistency, stall shares, hotspots, counters, roofline,
verdict evidence and directions. An L3 run with `pipeline.ktrace` gets a
KTRACE part instead of the separate perturbation and directions: the mean
per-wave time of each phase labelled with its class, the phase totals, the
phase-to-source table, the perturbation, the directions as a proposals
table, and every rank's native trace and view as links. Every run's
findings prose, verbatim and folded, and its viewers as relative links.

## Commands

1. `python3 <skill-dir>/overview.py --lang <zh|en> --out ./atomprof_runs/overview-<UTC %Y%m%dT%H%M%SZ>/ <run_dir>...`,
   with `zh` when the user writes Chinese, else `en`. It prints the page's
   path and the result. A line naming a file means that run cannot be read:
   tell the user, and drop or replace the run.
2. `python3 <repo>/tools/accept.py overview <out>`; fix every line it
   prints before reporting.
3. Report `<out>/overview.html` and the result. On `mismatch` or
   `partial`, name the pairs and their values from the page's summary.
