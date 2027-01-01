---
name: atom-step-profile
description: "Break down one ATOM forward step across ranks on AMD GPUs (L2): a short torch-profiler window on a running server, or existing kineto traces, giving a rank x step table, stragglers, compute versus collective time and the top kernels. Use when asked what a prefill or decode step spends its time on, which rank is slow, or which kernel to look at next. Opens a profiler window only after the user agrees."
---

# atom-step-profile

Layer 2 of the ATOM profiling skills: forward-step analysis over per-rank kineto traces, handing the kernel-pipeline layer one kernel with its grid, block and shapes.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l2-forward-step`
if that exists, otherwise the directory this file was read from, with
symlinks resolved (`realpath`), since `../..` has to reach this repository. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.

L2 reads one forward step. It opens at most one short profiler window, on
one instance at a time, and never starts, restarts or reconfigures a
server.

## Inputs

Ask for whatever the user or the task has not named:

- the instance: its base URL (`http://<host>:<port>`), from L1's
  `l2_handoff.instance` when L1 ran, and the ssh host it runs on, from
  `l2_handoff.host` (none: this host);
- the step regime to read (`prefill`, `decode`, `eager_decode`, with batch
  size and context), from `l2_handoff.step_regime`;
- L1's `l2_handoff.baseline_forward_ms`, for the inflation;
- or existing traces: a profiler directory or trace files, local or
  `host:path`. Then no window is opened (step 3).

`<recipes>` is `<skill-dir>/recipes.md`: how to read each format L2 meets.
Read the section of a format before reading a file in it.

## Steps

1. **Run directory.** Create `<run_dir>` with `inputs/` and `artifacts/`
   as the conventions say (`l2-<UTC stamp>` by default).
2. **Window.** Skip to step 3 when the user named existing traces.
   - Ask the user before opening the window, unless the task already
     authorises it: the window slows the server while it lasts and while
     each rank exports its trace.
   - The server must run with `--torch-profiler-dir`. Do not
     ask for a relaunch with `ATOM_PROFILER_*` shape, stack or memory
     flags: they cost host time on every step.
   - The traffic to explain must be running, in the regime L1 named; with
     no traffic the window holds no steps.
   - Run `python3 <skill-dir>/l2_window.py <base_url> --run-dir <run_dir>
     --seconds <N>`, N from `l2_handoff.suggested_window_s`, 3 to 5,
     default 4. It finds the server's pid by its port (`--pid` overrides),
     reads TP, DP and PP from its command line with ATOM's
     `EngineArgs.add_cli_args`, POSTs `/start_profile`, sleeps, POSTs
     `/stop_profile`, waits up to the server's `ATOM_PROFILER_TIMEOUT`
     (300 s by default) for every rank's finished trace written after the
     start request, and copies each into
     `inputs/<host>_<port>/<rank_dir>/`. It writes
     `artifacts/l2_window.json` (`<recipes>`) as soon as the window closes.
   - A server on another host (`l2_handoff.host`, or one the user names):
     add `--host <ssh host> --profiler-dir <its --torch-profiler-dir, as a
     path on that host> --cmdline <SRC> --environ <SRC>`, each SRC a copy
     of the server's `/proc/<pid>/cmdline` or `environ`, local or
     `host:path`; ask the user for any of them not named. It runs every
     remote step over `atomprof.SSH`, takes the host's clock offset before
     the window, and gathers into `inputs/<ssh host>/<rank_dir>/`.
   - On failure it exits 1 with the reason. "without a trace_dir": the
     server has no profiler directory; nothing was captured. "no finished
     trace ... for: <ranks>": those ranks did not export in time; say which
     in findings and do not report a rank x step table without them. The
     window still happened: record its `intrusion` either way.
   - Then go to step 4.
3. **Existing traces.** Copy or fetch, per rank directory (`rank_<t>`,
   `dp<d>_tp<t>`, `pp<p>_...`), the newest `*_ts_*.pt.trace.json.gz`, or
   the files the user named, into `inputs/<host or instance>/<rank_dir>/`;
   a profiler directory keeps earlier windows, so never copy it whole. For
   `host:path` sources, list each rank directory over `atomprof.SSH`
   (`ssh -o BatchMode=yes <host> ls -t <dir>`) and `fetch` the newest file,
   then move it under its rank directory. Ask for TP, DP and PP when the
   rank directories do not show them all.
4. **Rank x step table.** From `<run_dir>`, run `python3
   <skill-dir>/l2_steps.py <trace>... > artifacts/l2_steps.json` over every
   rank's trace, each as its path under `<run_dir>` (`ranks[].trace` of
   `l2_window.json`), so `ranks` in its output is relative to `<run_dir>`.
   Read `rank_steps` (`<recipes>`): a rank whose mean step
   is more than 10% over the cross-rank median is a straggler; `wait_ms`
   is how much longer a rank waited in its collectives than the fastest
   rank at the same step; `dummy_share` is the fraction of a rank's steps
   that were DP dummies. When no step is of the instance's kind (a decode
   instance running no request, a prefill one idle, as under KV
   backpressure on a disaggregated deployment), say so in findings and
   open a new window in a new run directory while the load runs.
5. **Breakdown.** Run `l2_steps.py <trace>... --breakdown <rank> --kind
   <kind> > artifacts/l2_breakdown_<rank>.json`, `<kind>` the
   regime's label prefix, for rank 0 (`rank_0`, `dp0_tp0`); with a
   straggler, for the worst straggler and one normal rank instead. Read
   `categories`, `top_kernels`, `overlap_ms` (compute under collectives),
   `graph_mode` and `launch_gap_share`. `kernel_verdict` is "between
   kernels" when launch gaps exceed 20% of step time, else "few kernels"
   when the top 5 hold over half of kernel time, else "spread". Say which
   number decides it.
6. **Capture context.**
   - `capture` is `l2_window.json`'s `capture`, which holds the window,
     the polluted interval [stop sent, stop answered], the pid and the
     server's environment through `redact_env()`, with
     `server_profiler_flags` its `ATOM_PROFILER_*` names. Cross-check them
     with `l2_steps.py`'s `input_dims`: `true` means shapes were recorded.
     `host` is the server's host: the ssh host in remote mode, this host
     locally, and for existing traces the host they came from.
     For existing traces, `window`, `polluted_interval` and `server_pid`
     are null, `server_env` null unless the user gives it, and
     `server_profiler_flags` is `{"record_shapes": <input_dims>}`.
   - Inflation: the window's mean step time over L1's
     `baseline_forward_ms`, into `inflation` and `l1_baseline_forward_ms`
     (the baseline copied unrounded);
     null without an L1 baseline. L1's baseline on an aggregated server
     mixes prefill and decode steps, so compare it with the mean over the
     same mix (every non-dummy step of rank 0), and give the per-kind means
     beside it. Say whether the ratio comes from the profiler's cost or
     from a step mix that differs from L1's.
   - A trace runs a little past the stop request, into the polluted
     interval, while rank 0 stops its profiler; do not take a straggler or
     a slow step from a step inside it (`<recipes>` maps a trace's `ts` to
     Unix time).
7. **L3 handoff.** Pick the kernel to hand on: the top entry of
   `top_kernels` outside the collective category, unless the verdict
   points elsewhere ("between kernels": say the step is launch-bound and
   still hand on the top kernel). A name can appear twice, launched
   eagerly with a grid and replayed from a graph without one: add the
   `time_share` of every entry of that name. Then:
   - `kernel`, `step_regime` (the entry's label, verbatim), `per_call_ms`,
     and `grid`, `block`, `registers`, `lds_bytes` (from `shared_memory`)
     as the entry has them. Keep each one null where the entry is null;
     never fill it from elsewhere: L3 reads the missing ones from its own
     counting run.
   - `time_share`: the summed share; `tp` and `dcp` from `l2_window.json`
     (asked for with existing traces); `family` from L3's routing table
     (`<skill-dir>/../l3-kernel-pipeline/SKILL.md`, Routing table);
     `server_env`: `capture.server_env`.
   - `shapes`: the operand shapes from the label's `bs`, `tok` and `ctx`
     with the model's `config.json` (`--model` in the server's command
     line) and TP, for example a GEMM's M = `tok`, N and K from
     `hidden_size`, `intermediate_size` or the expert sizes divided by TP;
     `shapes_source: "derived"`. When `--mark-trace` capture traces
     exist (`<profiler root>/<rank_dir>/capture_traces/bs_<bs>_q_<q>_rank<r>.json.gz`)
     with `Input Dims` for the kernel's op, take them from there,
     `shapes_source: "capture_trace"`.
8. **Findings.** Write `<run_dir>/findings.md` in the user's language:
   the window and its cost, the rank x step table and any straggler, where
   one step's time goes (categories, overlap, launch gaps, graph or
   eager), the verdict and the number behind it, the inflation, the
   kernel handed to L3 and why, and how to open the traces. End with the
   json block: `"layer": "l2"`, `capture`, `ranks` and `rank_steps` from
   `l2_steps.json`, `breakdown` and `kernel_verdict` of the representative
   rank, `l3_handoff`, `intrusions` (the window's `intrusion`; empty for
   existing traces) and `viewers`: each rank's trace, open with Perfetto
   UI (<https://ui.perfetto.dev>), and `artifacts/l2_window.json`.
9. **Check.** Run `python3 <repo>/tools/accept.py l2 <run_dir>` and fix
   every line it prints before reporting. When two or more layers have run
   in this session, tell the user that `atom-profiling-overview` can put
   them on one page.
