# Shared conventions

Every layer skill (L1 serving: client side from AIPerf, server side from
its host view; L2 forward step; L3 kernel pipeline) follows these rules.
`<repo>` is `<skill-dir>/../..`; the helpers named below live in
`<repo>/shared/atomprof.py`, which scripts import by path.

## Run directory

The user names `<run_dir>`; otherwise it is
`./atomprof_runs/<layer>-<UTC %Y%m%dT%H%M%SZ>/`, for example
`atomprof_runs/l1-20261202T081500Z/`. It holds:

- `findings.md`, the run's findings;
- `inputs/`, native tool outputs copied or fetched as they are, remote ones
  under `inputs/<host>/`;
- `artifacts/`, everything a skill script or tool wrote.

Paths inside the findings block are relative to `<run_dir>`.

L1's host view keeps its recording under `<run_dir>/host/`, described in
L1's `recipes.md` (The recording).

An L3 KTRACE run also keeps `git archive` snapshots of the trees it
annotates under `inputs/src/<tree>/` (as archived) and
`inputs/src_annotated/<tree>/` (annotated), and its traces under
`artifacts/ktrace/`; L3's `ktrace.md` lists them.

## Findings and the handoff block

`findings.md` is Markdown in the user's language. It ends with a fenced
`json` block, the last one in the file, holding `"layer"` (`l1`, `l2`,
or `l3`) and that layer's keys. The next layer reads this block, not the prose.

The required keys and their types are `REQUIRED` in `shared/atomprof.py`;
`read_findings(<run_dir>)` returns the block and raises with one line per
missing or mistyped key. Two lists appear in every layer:

- `intrusions`: every profiler window, fallback collection, download and
  install the run made, as `{kind, start_us, end_us, what}` with `kind` one
  of `window`, `collection`, `download`, `install`. Ask the user before
  making any of them, unless the task already authorises it. L1's host
  view records its runtime install and its collection in
  `host/run.json`; L1 copies them into its block.
- `viewers`: `{path, open_with}` for each file a human should open.

Before reporting a run, check it with `python3 <repo>/tools/accept.py
<layer> <run_dir>`: it prints one line per failed check and exits 1, or
exits 0 when the block and the artifacts it names pass. `tools/accept.py`
holds the per-layer checks.

## Locating ATOM

ATOM facts (launch flags, labels, CI scripts) are read at run time from the
checkout that `import atom` loads: `atom_root()` returns it without
importing the package. Never use a fixed path such as `/app/ATOM`.

The skills read these files under `atom_root()`. If one has moved, find it
by the symbol named, or use the summary.

| File | What the skills use | Fallback summary |
|---|---|---|
| `.github/scripts/aiperf_to_chrome_trace.py` | `build_trace` | Builds a Chrome trace from AIPerf `profile_export.jsonl` records; `ts` is relative to `metadata.origin_ns`, the earliest `request_start_ns`. |
| `.github/scripts/generate_aiperf_traces.py` | `load_converter` | Loads the converter above by path with `importlib.util.spec_from_file_location`. |
| `.github/scripts/atomesh/observability/collect_metrics.py` | `--standalone`, `--prefill`, `--decode`, `--output`, `-- <command>` | Runs a temporary Prometheus that scrapes the servers' `/metrics` while a command runs, then writes `report-data.json` into `--output`; `ATOMESH_PROMETHEUS_BIN` names the Prometheus binary. |
| `.github/scripts/atomesh/observability/export_report.py` | `--prometheus-url`, `--save-data`, `panels_for`, `latency_panels_for`, `statistics_for`, `validate_data` | Exports a report and `report-data.json` from a running Prometheus; panels are per role (`standalone` when aggregated, else prefill and decode). |
| `.github/scripts/atomesh/observability/report-data.example.json` | panel layout | Series are `[unix_s, value]` pairs at the step in `meta.step`. |
| `docs/observability/README.md` | span names | OpenTelemetry spans `prefill_waiting`, `prefill_forward`, `decode_forward`, sent over OTLP/HTTP to a collector the user runs. |
| `atom/metrics/gpu.py` | `GPUForwardMetrics` | GPU forward time is kept as histograms only. |
| `atom/entrypoints/openai/api_server.py` | `start_profile`, `stop_profile` | `POST /start_profile` and `POST /stop_profile`; the stop response carries rank 0's `trace_dir` and `elapsed`. |
| `atom/model_engine/model_runner.py` | `ModelRunner.__init__`, `start_profiler`, `stop_profiler` | Per-rank trace directory `rank_<t>`, or `dp<d>_tp<t>` when DP exceeds 1, prefixed `pp<p>_` when PP exceeds 1; files `<worker>_ts_<YYYYmmdd_HHMMSS>_<ms>.pt.trace.json.gz`, written as `.json` first and gzipped. |
| `atom/model_engine/arg_utils.py` | `EngineArgs.add_cli_args`, `from_cli_args`, `create_engine` | The server and engine command-line arguments, including TP, DP and PP. |
| `atom/model_engine/run_labels.py` | `build_run_label` | Step labels `prefill`, `decode`, `eager_decode`, `dummy_*`, with fields `bs`, `tok`, `ctx`, `p`/`d`. |
| `atom/utils/envs.py` | `ATOM_PROFILER_*`, `ATOM_PROFILER_TIMEOUT`, `ATOM_SHUTDOWN_TIMEOUT_S`, `ATOM_MONO_TIMELINE` | Profiler detail flags; stop-profile wait (300 s default); worker shutdown timeout (5 s default); mono timeline prefix. |
| `atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py` | `_complete_recv`, `_fail_recv` | A failed KV receive on the decode side logs `[CONSUMER] req <id> failed;` when it holds the request's pages (`ATOM_PD_FAILED_WRITE_HOLD_S` above 0, 60 by default) and `[CONSUMER] Producer reported transfer failure for req <id>` when it reports the failure. |
| `atom/utils/__init__.py` | `getLogger` | Console lines are stamped `[atom %H:%M:%S]`, with no date or zone, unless `ATOM_LOG_MORE` is set. |
| `atom/config.py` | `HF_TOKEN` | Read from the environment, so a recorded server environment needs redaction. |
| `atom/model_engine/scheduler.py` | `ScheduledBatch.context_lens` | A prefill's cached plus scheduled tokens; a decode's sequence length. |
| `atom/model_engine/engine_core.py` | shutdown | Kills a worker after `ATOM_SHUTDOWN_TIMEOUT_S`. |
| `atom/examples/profile_offline.py` | `main` | Offline engine run that always starts the torch profiler. |
| `atom/mono/runtime/timeline.py` | `LayerTimeline` | `<prefix>_r<rank>_s<S>_<i>.pt`, int64 `[layer][CTA][point]` `s_memrealtime` ticks at 100 MHz, unreached points 0. |
| `tools/analyze_trace_summary.py` | `load_trace_events`, `parse_label` | Loads a kineto trace's events; parses a step label's `key=value` fields. |
| `tools/parse_trace.py` | `decode_gpu_window`, `replay_kernels_in_window`, `union_duration` | Finds a label's GPU window by `External id`, the kernels inside it, and the union length of intervals. |
| `.claude/skills/capture-trace/SKILL.md` | profiler setup | The torch-profiler directory keeps earlier traces; profiler flags belong on the server. |

AIPerf is not part of ATOM; L1 and its host view read its log through
`shared/aiperf_log.py`, the only copy. The phase-complete line, written by
`aiperf/timing/phase/runner.py: _format_phase_complete` in the installed
`aiperf` package, reads `Phase <name> (<kind>) complete | completed=<n>,
cancelled=<n>, errors=<n>` since AIPerf 0.12 and `Phase <phase> complete |
...` in 0.8.0, numbers with thousands separators. `logs/aiperf.log` in the
artifact dir stamps a line `YYYY-mm-dd HH:MM:SS.mmm`, the console (often
teed by the caller) `HH:MM:SS.mmm`; both are the AIPerf host's local time,
with no zone.

## Remote inputs

An input named `host:path` is fetched with `fetch([...], <run_dir>)`:
rsync over `atomprof.SSH`, ssh in batch mode and the one ssh command every
remote step runs, into `inputs/<host>/`; a local path is
copied into `inputs/`. When ssh fails, `fetch` raises with one `scp`
command per file: list them for the user and stop. Nothing is launched on a
remote host.

L1's host view is the exception, after the user's consent: its recorder
runs its agent and observers on other hosts. Each remote step is an argv
behind the user's exec prefixes, the host's `exec` and then the node's (for
example `ssh -o BatchMode=yes <host>`, then `docker exec -i <container>`),
never a shell string: an argument a remote shell would split goes on stdin
(`exec_argv`; `hostview/harness/transport.py` keeps the same rule). An
empty prefix is the recorder's own host; for a host named without one,
`hostview init --discover` drafts `ssh -o BatchMode=yes <host>`, the
batch-mode ssh `fetch` uses. Without a
shared file system the runtime is written through the same prefix
(`install_file`) and the results come back as a tar stream on stdout.

## Sandboxed shells

Codex and DeepSeek Harness (dsh) run shell commands in a sandbox by default,
and other harnesses can. Inside it the host's processes and `/dev/kfd` are
missing, ssh fails, and only the workspace is writable. Codex also blocks
docker and every port, 127.0.0.1 included. dsh gives each command its own
empty `/tmp`.

Run these outside the sandbox:

| Command | Inside the sandbox |
|---|---|
| L1's `$HV init --discover`, `record`, `status` and `stop` | they look processes up in `/proc`: `status` calls a live recorder not running, and `stop` then tears the recording down beside it |
| in Codex, every `$HV` command that reads a trace (`analyze`, `card`, `verdict`, `query`, `compare`, `capacity`, `sessions` and the like) and `tools/accept.py l1` on a run with a host view | trace_processor answers on a 127.0.0.1 port, so they fail |
| L2's `l2_window.py` | it calls the server's port and reads its `/proc` |
| `fetch` and `clock_offset` for another host, and any other ssh or rsync | no connection |
| in Codex, docker and a request to a server or a Prometheus | no connection |
| anything else that reads another process's `/proc/<pid>`, lists processes or signals one, such as L3's `kill -- -<pgid>` of an overdue run | the process looks absent, and a signal never reaches it: the run keeps its GPUs |
| L3's engine, rocprofv3 and repro runs, and anything else on a GPU | no GPU |
| an install, a download, or a write outside the workspace, such as to the tool cache or a `<run_dir>` elsewhere | the write is refused |
| in dsh, copying an input that lies under `/tmp` into `<run_dir>` | the input looks absent |

The rest works inside: reading files, `l1_report.py`, `l1_timeline.py`,
`l2_steps.py`, `overview.py` and the other checks.

What `docker exec` starts runs outside the sandbox already, so once the
sandbox lets `docker exec` through, or the user approves it, the command in
the container needs no approval of its own.

Ask for each command through the harness's own approval, saying what it
does. That approval does not replace the consent an intrusion needs. Never
ask the user to turn the sandbox off for the session. When the approval is
refused or nobody can give it, stop that step and name the command: a
process, device, file or host missing inside the sandbox says nothing about
the deployment, so never report it as a measurement. Keep intermediate files
under `<run_dir>`, not `/tmp`.

## Clocks

Timelines from different hosts are compared only after
`clock_offset(<host>)` has been recorded for each host in `clock_offsets`.
It asks one ssh session for ten stamps and keeps the smallest-RTT one; the local
host is offset 0 with method `local`. When the returned row carries a
`warning` (offset plus uncertainty above 1 ms), repeat it in the findings
prose. L1's host view runs the same stamp loop through the user's exec
prefix (`clock_offset(exec=<prefix>, agent=<path>)`, method `exec`) at the
recording's start and end, and applies one value per host, the mean of the
two.

## Environment redaction

Any recorded environment goes through `redact_env()`, which replaces the
value of every name containing `TOKEN`, `KEY`, `SECRET` or `PASSWORD`
(any case) with `<redacted>`.

## Dependencies

Each SKILL.md names the check, the offer and the install command for its own
tools. Install nothing without the user's consent, and record each download
and install in `intrusions`. Tools go under
`/workspace/.cache/atom-profiling/<tool>/<version>/`; Python packages with
`pip install --target` there. L1's host view declares two analysis
dependencies, the `perfetto` package 0.59.1 and `trace_processor_shell`
v59.1, and one optional tool, austin 4.x for stack samples, which the user
installs and the skill never vendors.

## Timelines

A converter writes gzipped Chrome trace JSON with `ts` in Unix-epoch
microseconds, named `artifacts/<layer>_<what>[_<host or rank>].json.gz`,
and lists it in `viewers` with `open_with` Perfetto UI
(<https://ui.perfetto.dev>). With its host view, L1's one timeline is the
host view's Perfetto trace, `artifacts/l1_timeline.pftrace.gz`, with `ts`
in Unix-epoch nanoseconds.

L3's KTRACE traces are the other exception: FlyDSL writes each rank's
`artifacts/ktrace/rank<r>.pftrace.gz` (and, in a panorama,
`rank<r>_view.pftrace.gz`), gzipped Perfetto protobuf in nanoseconds from
that rank's earliest record, not Unix epoch, so ranks are compared by
duration only.
