---
name: atom-serving-profile
description: "Explain where serving time goes in an ATOM deployment on AMD GPUs (L1): TTFT split, ITL against batch size, throughput, anomaly windows and whether the forward pass dominates, from both ends of serving with an epoch-aligned Perfetto timeline: the client side from AIPerf's records, the server side from its host view. The host view's default mode records out of process over the AIPerf phase: ATOM's /metrics, per-process CPU, GPU clocks, node telemetry, the P->D hand-off hold, the Mooncake Store; its span mode, opt-in, adds phase spans, GC pauses, P->D sends and engine tracepoints. With a bottleneck card, a verdict on whether the run is bound by GPU compute alone, run-vs-run compare and point analyses. Use when asked why an ATOM server is slow, where latency goes, to profile serving end to end, or for dispatch, PP stage, pd-send, GIL, GC or slow-node questions. Observes only; starts no service."
---

# atom-serving-profile

Layer 1 of the ATOM profiling skills: serving-level analysis that reads what a running deployment already emits and hands the forward-step layer a window to profile.

L1 reads serving from both ends and joins them in one timeline and one
findings file:

- **client side**: AIPerf's records, each request's TTFT, ITL and end;
- **server side**: the host view, which records the serving engine over
  the AIPerf phase in one of two modes:
  - **default mode**: out of process only, no server restart: the node
    sampler, the `/metrics` scraper, per-process and per-thread CPU;
  - **span mode** (opt-in): the user restarts the servers with the
    environment `$HV env` prints (Steps, step 4); the recording then adds
    the in-process hook's phase spans, GC pauses and P->D sends, ATOM's
    engine tracepoints, and austin stack samples when configured.

A past run has no host view: its server side is only the report-data,
server logs or OTLP span export the user has.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l1-serving`
if that exists, otherwise the directory this file was read from. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.

L1 observes. It never starts, restarts or reconfigures a service and never
opens a profiler window. Its host view, after the user's one consent, runs
collectors on the deployment's hosts over the AIPerf phase the user runs:
a node sampler per host, a `/metrics` scraper, a collector per pid
namespace. The skills assume the user already holds the GPUs and nodes to
measure.

`<recipes>` is `<skill-dir>/recipes.md`: how to read each input and output.
Read the section of a format before reading a file in it.

## Two kinds of run

- **Live** (the load is still to run): the host view records it. Nothing
  but ATOM and AIPerf is needed; the report-data comes from the host view's
  own scrape, so no Prometheus runs.
- **Past** (the load already ran, with no host view): L1 reads AIPerf's
  artifacts and a report-data the user has, and writes its Chrome timeline.
  When the forward does not dominate (`forward_verdict` `outside`), the
  findings recommend recording the host view on the next load.

## Inputs

Ask for whatever the user or the task has not named:

- the deployment: aggregated (one server, role `standalone`) or PD
  (prefill, decode and the mesh router), each server's URL and the host it
  runs on (default this host);
- live: how each host and container is reached, as exec prefixes
  (`<recipes>`, Exec prefixes): `ssh -o BatchMode=yes <host>`, then
  `docker exec -i <container>` for a server in a container; and the
  directory the user will give AIPerf's `--output-artifact-dir`;
- past: AIPerf's artifact directory from the run (its
  `profile_export.jsonl` and `logs/aiperf.log`); a report-data source, a
  collector `--output` directory holding `report-data.json` or a running
  Prometheus URL; under PD each server's console log, prefill and decode,
  and the prefill server's command line as a NUL-separated copy of its
  `/proc/<pid>/cmdline`, each as a path on that server's host. A server
  writes one log for its whole life and L1 counts every KV transfer failure
  in it, so the log must cover the run alone: the run is the first load
  since the server started. When it was not, the count includes earlier
  loads; say so in the findings;
- an OpenTelemetry OTLP JSON export, when the deployment sends spans;
- for each input on another host, `host:path`.

A past run with no report-data source cannot be explained by L1: say so,
and offer the host view for the next load.

## Setup (live)

`$HV` is `python3 -m hostview` run with

```
export PYTHONPATH=<skill-dir>:<perfetto dir>
export ATOM_SYSPROF_TP_BIN=<trace_processor_shell>
```

on Python 3.12 (`tomllib`). `<cache>` is `/workspace/.cache/atom-profiling`.

| Tool | Needed for | Check | Install, after the consent |
|---|---|---|---|
| `perfetto` 0.59.1 | the analysis | `$HV init` prints `analysis: perfetto` | `pip install --target <cache>/perfetto/0.59.1 perfetto==0.59.1` (an `install` intrusion); `<perfetto dir>` is that target |
| `trace_processor_shell` v59.1 | the analysis | `$HV init` prints `analysis: trace_processor` (`ATOM_SYSPROF_TP_BIN` names an executable) | `PYTHONPATH=<cache>/perfetto/0.59.1 python3 -c "from perfetto.prebuilts.manifests.trace_processor_shell import TRACE_PROCESSOR_SHELL_MANIFEST as M; from perfetto.prebuilts.perfetto_prebuilts import get_perfetto_prebuilt as g; print(g(M))"` downloads the SHA-pinned binary and prints its path (a `download` intrusion); set `ATOM_SYSPROF_TP_BIN` to it |
| Python >= 3.10 | the runtime on each host | the recording's pre-check: `host <h> Python` | `[[host]] python = "<path>"`, or `[record] node_telemetry = "container"` |
| Python 3.12 | span mode: a server below it records no spans | the pre-check: `<server> Python` | relaunch the server on 3.12, or record it without spans |
| austin 4.x (optional, GPL, the user's; never vendored) | stack samples; without it the card reads `not measured: no stack samples` | the pre-check: `austin on <node>` (`austin -V` in the server's namespace, ptrace permission from CapEff and yama, no attach), on a node with an armed server only | the user's, e.g. `pip install --target <cache>/austin/4.1.0 austin-dist==4.1.0` inside the server's image (the 4.1.0 binary needs glibc >= 2.38); `[record] austin = "<cache>/austin/4.1.0/bin/austin"`; a container needs `--cap-add SYS_PTRACE` |

In span mode austin's request-rate change was +0.39% (95% interval -1.81%
to +2.59%) on and off over 10 pairs, Qwen3-0.6B TP1 on one MI308X (#117).
In the default mode, on the same server, it was -1.17% (95% interval
-3.59% to +1.25%, 9 pairs below 40% host busy; #185): a change above 1%,
which keeps austin out of the default host view. austin therefore runs in
span mode only, on the processes the hook armed. A default recording's
collector still samples each process titled `<title_prefix>::` when the
profiling phase starts, its process and thread CPU, without stack samples.

The node sampler keeps `gpuclk_sampler.py` as its own child process and
keeps its per-thread schedstat read: neither change was shown harmless
against unchanged sampling, Qwen3-0.6B TP1 on one MI308X under #116's load,
10 blocks in random order (#118).
Sampling gpuclk inside the node sampler kept gpuclk coverage and the host
findings, but its request-rate change, +3.37% (95% interval -4.85% to
+11.59%, 5 blocks below 40% host busy), does not rule out a cost. It would
save only the child process, about 0.05 s of CPU and 15 MiB per recording:
the per-tick GPU reads, 0.34 to 0.41 s, move into the node sampler.
Dropping the schedstat read cut the node sampler's CPU per tick by about
17% and changed request rate by +3.97% (-4.32% to +12.26%, 4 blocks). It
also cut the server's sched rows from 1.85 to 1.72 per second, lower in
each of the 4 blocks, because a process shown only for its run-queue wait
loses its row. And it removed the run-queue input of "router / client
waited for a CPU", the finding all 20 runs with the read raised, from all
10 runs without it.

## Steps

1. **Run directory.** Create `<run_dir>` with `inputs/` and `artifacts/`
   as the conventions say (`l1-<UTC stamp>` by default). Past run: go to
   step 7.
2. **Spec.** `$HV init --discover <host>[=<exec words>] ... -o spec.toml`
   drafts a spec from the servers found on this host, by their `ATOM::`
   process titles or the server argv (port, role, log on fd 1); a host
   named with an exec prefix is searched by the recording's pre-check,
   after the consent. `$HV init --observe -o spec.toml` drafts one to fill
   by hand.
   Either runs nothing remote and prints the analysis rows of the Setup
   table. Edit it (`<recipes>`, Spec): a `[[host]]` and `[[node]]` per
   host and container with their exec prefixes, a `[[server]]` per server;
   `[record] scrape_interval_s` at most half the profiling phase, since a
   report point and the decode views need whole scrape intervals inside
   it; under a Mooncake Store, `[record] mooncake = true` and the master as
   a `[[service]]` of kind `mooncake` with its `/metrics` URL, which feeds
   the Store criteria V3 and V4. `$HV plan spec.toml` prints what the
   recording starts; it exits 3 until the gate is satisfied.
3. **Consent, once.** Show the plan and ask before anything runs: each
   host and what runs there (the runtime install into the run directory,
   the node sampler, the scraper, the collectors over the phase, austin
   when configured) and the perfetto and trace_processor installs the
   Setup table marks missing. When the task already authorised the
   recording, do not ask: record that authority in the spec (`[gate]
   confirm = "given"`, `authority = "<the task text>"`). With consent or
   that authority, make the installs. Declined: L1 runs as a past run once the user's load is done, with
   the report-data the user has.
4. **Span mode (optional).** Spans and engine tracepoints need the
   servers started with the hook: `$HV env --node <node> --spans-root
   <dir>` prints the environment (`<recipes>`, Hook environment). The user
   restarts the servers with it; L1 never does. Recording stops only by
   relaunching without it: drains have no size cap. Watch the disk rows
   the recording's pre-check prints.
5. **Record.** Start, in the background, with its output in a log:
   `$HV record <run_dir> --spec spec.toml --aiperf-dir <dir> --confirm`.
   It installs the runtime, runs the pre-check (a refused row stops it
   before any observer), starts the observers and waits for AIPerf. Tell
   the user to start the load with `--output-artifact-dir <dir>` (and
   `AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10`, so AIPerf's own polling
   does not compete with the streams). The collectors run over AIPerf's
   profiling phase; then the recorder takes the clocks again, cuts the
   server logs to the phase, packs each host's files under
   `<run_dir>/host/` and exits. Wait for that exit. `$HV status <run_dir>`
   shows its phase and notes; `$HV stop <run_dir>` ends it early. A
   non-zero exit: read `<run_dir>/host/record.log` and report its cause.
6. **Host view.** `python3 <skill-dir>/l1_report.py <run_dir>` writes
   `inputs/report-data.json` from the scrape. Then `$HV analyze <run_dir>`
   writes `artifacts/l1_timeline.pftrace.gz` and `artifacts/host/`: the
   card, the verdict and `host.json`. It prints `ok -> ...`; anything else
   is its status (also `artifacts/host/analysis.json`): `not run: <why>`
   or `failed: <step> exit <n>` with that step's log beside it. Then there
   is no `host.json`, and step 8 writes a Chrome timeline without the host
   view: repeat the status in the findings and in your report.
7. **Past run inputs.** Copy or fetch every input with
   `fetch([...], <run_dir>)` from `<repo>/shared/atomprof.py`: a local
   path, or `<host>:<path>` for one on another host, which lands under
   `inputs/<host>/`. Record `clock_offset(<host>)` for this host and every
   host an input came from, each host once, in `clock_offsets`; repeat any
   `warning` in the prose. If `fetch` raises, list its `scp` commands for
   the user and stop. report-data is the collector's
   `<output>/report-data.json`, or from a running Prometheus: ATOM's
   `python3 <atom_root>/.github/scripts/atomesh/observability/export_report.py
   --prometheus-url <url> --deployment standalone|pd --start <t0> --end <t1>
   --output <run_dir>/artifacts/report.html --save-data <run_dir>/inputs/report-data.json`
   with `<t0>`, `<t1>` the AIPerf run's first request start and last end
   (Unix seconds, from the records). `<atom_root>` is `atom_root()` from
   `atomprof.py`.
8. **Timeline and breakdown.** Run
   `python3 <skill-dir>/l1_timeline.py --aiperf <aiperf dir>/profile_export.jsonl
   --report <run_dir>/inputs/report-data.json --out <run_dir>/artifacts
   --aiperf-log <aiperf dir>/logs/aiperf.log --anomalies`.
   With `artifacts/host/host.json` it takes the host view's trace as the
   timeline, copies `host.json` into the breakdown as `host`, takes the
   host view's KV-transfer failure count over every server log of the
   recording, and refuses `--decode-log`. Without it, it writes `artifacts/l1_timeline.json.gz`;
   under PD pass `--decode-log <run_dir>/inputs/<host>/server.log` once per
   server log, prefill and decode. When AIPerf ran on another host than
   this one, pass its offset as `--aiperf-offset-us` (live: the mean of
   that host's `start_us` and `end_us` in `host.json`'s `clocks`; past: its
   `offset_us` in `clock_offsets`); past, pass the report host's as
   `--report-offset-us`. Under PD, pass `--chunked-transfer` when the
   prefill uses Mooncake chunked transfer, which its command line or
   `GET /kv_transfer_info` shows (`<recipes>`, PD transfer path). Pass
   `--phase all` to keep AIPerf's warmup records. It fails when
   report-data lacks the ITL, TTFT or forward panels the verdict needs:
   say which panel is missing and why (most often the server ran without
   `ATOM_ENABLE_METRICS_DEVICE_TIMER=1`, which the `gpu_forward` panels
   need).
9. **Read the breakdown.** In `l1_breakdown.json`:
   - `e2e.ttft_split_ms`: routing (relay path: mesh TTFT minus prefill
     and decode TTFT, since the router sends decode only after prefill
     answers; chunked transfer: mesh minus decode TTFT, since both leave
     together and prefill queue and forward overlap the KV wait), prefill
     queue, prefill forward, KV-transfer wait, first decode (decode TTFT
     minus the KV wait); null where the topology has none. Means of the
     report's 5 s points in `e2e.means_window_s`: from the AIPerf phase's
     first request plus the report's rate window to its last response, so
     no point's rate window reaches into warmup or the time before the
     phase. When the phase is shorter than the rate window the start is the
     phase's first request and the means include earlier traffic; say so.
     Routing is a difference of means of separate histograms, so it can
     come out slightly negative; report it as computed.
   - `e2e.itl_vs_batch`: ITL mean and p90 per rounded decode batch size,
     over every report point;
     `e2e.per_instance`: each instance's millisecond panels, to compare
     instances of one role.
   - `e2e.failures`: `kv_transfer`, the requests whose KV transfer failed
     (null when aggregated or with no server log); `cancelled`, the
     requests AIPerf cancelled at the phase's end, which leave no record
     (null with no AIPerf log); `empty_replies`, the phase's records AIPerf
     failed as `InvalidInferenceResultError` (`<recipes>`, Failure counts).
     The three overlap: a failed transfer reaches AIPerf as an empty reply
     or a cancellation, and ATOM also ends some replies with no text.
     Nonzero counts are findings, not a reason to stop.
   - `forward_verdict`: `itl_forward_share` (GPU forward step over ITL),
     `ttft_forward_share` (prefill GPU forward over TTFT) and
     `ttft_queue_share` (queue over TTFT); `inside` when the forward is
     more than half of both ITL and TTFT, else `outside`. Say which share
     decides it, and where the rest goes (queue, routing, KV wait, or the
     host gap between steps).
   - `anomalies`: report steps whose p90 TTFT, ITL or queue time exceeds
     twice the run median, merged when adjacent, with the instance's batch
     size and context tokens over the window. Review each window against
     the timeline and the AIPerf records inside it (warmup, drain, a burst
     of long prompts) before it enters findings; drop or annotate a
     window you can explain as load-pattern rather than server behaviour.
   - `l2_handoff`: with the host view, the instance its verdict names
     (`host.l2_target`: the producer's pacing PP stage, or the decode node
     that fails D6) with its `reason` and `stage`; otherwise the decode
     role's instance with the longest mean forward step. A 4 s window, its
     median batch size and context, and its mean forward step as
     `baseline_forward_ms`, all over `e2e.means_window_s`. Change the
     instance or regime when the findings point elsewhere, and say why.
   When the user gave OTLP spans, read them by `<recipes>` and use their
   `prefill_waiting`, `prefill_forward` and `decode_forward` durations to
   confirm or correct the split; spans stay out of the timeline.
10. **Read the host view.** `artifacts/host/card.md` and `verdict.md`
    (`<recipes>`, Reading a trace and The verdict): the limiting role,
    the failing criteria ranked by gain, and every `not measured`, `not
    applicable` and `not judged` line with its cause, each repeated in the
    findings; a host whose two clock offsets differ by over 1 ms is a
    warning to repeat. `host.missing` lists each absent input with its
    status. For a question the card does not answer, `$HV query`,
    `compare`, `capacity`, `sessions` and `storeload` (`<recipes>`,
    Analysis commands). People open `l1_timeline.pftrace.gz` at
    <https://ui.perfetto.dev>.
11. **Findings.** Write `<run_dir>/findings.md` in the user's language:
    where serving time goes, the TTFT split and, under PD, which transfer
    path (relay or chunked) it assumed and how that was established, ITL
    against batch size, throughput, the failure counts and how they
    overlap, each anomaly window and what explains it, the verdict and what
    it means for the next step, the host view's limiting role and failing
    criteria, clocks, and how to open the timeline; a past run whose
    verdict is `outside` recommends recording the host view. End with the
    json block: `"layer": "l1"`, `inputs` (the paths under `inputs/`),
    `clock_offsets`, `intrusions`, and from `l1_breakdown.json`
    `timeline`, `e2e`, `forward_verdict`, `anomalies`, `l2_handoff`,
    `viewers` and, with the host view, `host`. Live, `clock_offsets` has
    one row per host of `host.clocks` with the mean of its `start_us` and
    `end_us` as `offset_us`, and `intrusions` holds every entry of
    `<run_dir>/host/run.json`'s `intrusions` (its runtime `install` and its
    `collection`) plus the perfetto `install` and the trace_processor
    `download` when step 3 made them. Under PD add `host` to `l2_handoff`:
    the ssh host of its instance, where L2 opens its window. Add
    `artifacts/report.html` to `viewers` (open with a browser) when ATOM
    wrote one.
12. **Check.** Run `python3 <repo>/tools/accept.py l1 <run_dir>` and fix
    every line it prints before reporting. When two or more layers have run
    in this session, tell the user that `atom-profiling-overview` can put
    them on one page.

## What the host view needs from ATOM

ROCm/ATOM main alone gives the hook's spans, node telemetry, the scrape,
AIPerf, the router, the server logs, the decode views (decode steps from
`atom:decode_batch_size_count{dp_rank="0"}`, labelled a stand-in for
`atom:forward_steps_total`), sessions and the PP head. ROCm/ATOM#4348 (open)
adds the engine tracepoints (span mode): the per-request TTFT chain, the
decode prefix hit per request, the exact P->D send queue and write (also for
the runner's sends, which have no queue span), the PP pass. ROCm/ATOM#4369 (open) adds the producer stage metrics, the P/D send
phases, the hand-off hold's legs, the admission gates and the engine GC
pauses. Without them each row reads `not measured: needs ...` with the
missing input, never a 0 or a pass. Two run settings, not ATOM changes:
`ATOM_ENABLE_METRICS_DEVICE_TIMER=1` (forward, padding, gap) and
`OFFLOAD_PROFILE=1` (Store load lines). The full table is `<recipes>`, What
each analysis needs.

## Prefill computation and supply

For a producer that queues work below a measured whole-model reference, read
`../../docs/prefill-flow-analysis.md`. The offline `prefill-flow` and
`prefill-reference` commands retain LOAD/ready/schedule timing bounds, DP-labelled
gate evidence and the actual computed-token comparison. They use existing
recordings and explicit model, operator, topology and workload metadata. Keep
the reference distinct from a capacity inferred using production forward event
time, and keep the client performance score on its own population and window.
Do not treat a reference gap or overlapping gate seconds as measured GPU idle
time or recoverable Store overhead.

## Cost

The hook costs about 1.3 us a span on a VM (+2.3 us with thread CPU; about
half on bare metal), at most once per pass, step, RPC, request or send. The
collector, node sampler and scraper run at idle priority and record their
own CPU in the run; the analysis is the heavy part (minutes and GB per run)
and runs after the recording. The table is `<recipes>`, Cost.

## Rules

- Never stop, restart or signal a server; never measure on a node that
  runs someone else's benchmark. The hook and the observers are light; the
  export and the card are not: analyse after the recording, on a host with
  spare cores and no ATOM server.
- A number from a trace whose export log reports problems is not a result.
- Do not edit `<skill-dir>/runtime/` or `hostview/` between the recording
  and its analysis: the recording runs its own copy of the runtime, and
  `analysis.json` records the analysis source's digest.
