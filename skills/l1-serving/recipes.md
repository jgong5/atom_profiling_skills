# L1 reading recipes

How to read each native input of the serving layer. Read files with
`python3` and `json`; none needs a package beyond the standard library.
ATOM paths are relative to `atom_root()`.

## AIPerf `profile_export.jsonl`

One JSON object per request, written by AIPerf into its
`--output-artifact-dir` (`profile_export_aiperf.json` beside it is the
run summary).

- `metadata`: `request_start_ns` and `request_end_ns` (Unix nanoseconds,
  `time.time_ns()`), `benchmark_phase` (`warmup` or `profiling`; only
  `profiling` counts by default), `x_request_id`, `conversation_id`,
  `turn_index`, `session_num`, and correlation ids.
- `metrics`: each value wrapped as `{"value": ..., "unit": ...}`; read it
  with ATOM's `aiperf_to_chrome_trace.py: metric_value`. Useful ones:
  `time_to_first_token` and `inter_token_latency` (ms),
  `full_decode_duration` (ms), `request_latency` (ms),
  `input_sequence_length` and `output_sequence_length` (tokens),
  `http_req_waiting` and `http_req_sending` (ms).
- `error`: null, or the failure as `{type, message, cause_chain}`; a
  failed request still has its times.

To find the requests inside a window `[start_us, end_us]`, compare
`request_start_ns / 1000` and `request_end_ns / 1000` with it.

## `report-data.json`

What ATOM's collector (`collect_metrics.py`) or `export_report.py
--save-data` writes; the panel definitions are
`export_report.py: panels_for` and `latency_panels_for`, and
`report-data.example.json` shows the layout.

- `meta`: `start`, `end` (Unix seconds), `step` (5 s), `window` (the PromQL
  rate window, 60 s or more), `instances` (`{role, instance}` scraped),
  `notes` and, from the collector, `benchmark_end` and `collection_end`
  (points after `benchmark_end` include post-run traffic).
- `panels[]`: `id`, `title`, `role` (`standalone` when aggregated,
  `prefill` or `decode` under PD, `overall` for the mesh), `unit`
  (`ms`, `requests`, `tokens`, `%`), `series` (aggregate over instances)
  and `instances` (`{address: {"series": ...}}`).
- `series`: `{statistic: [[unix_s, value_or_null], ...]}`. Latency and
  workload panels have `mean`, `p50`, `p90`, `p95`, `p99`; each point
  summarizes the preceding `window` seconds, so a short burst spreads over
  that many seconds. Queue panels have `running`, `waiting`,
  `waiting_kv`; KV-block panels `used`, `evictable`, `vacant` (%); cache
  panels `reuse`, `gpu`, `lmcache` (%). `null` is no observation in the
  window, not zero.
- Panels with `kind: "requests"` (`*_request_context_tokens`) hold
  `records` of `{timestamp, request_id, sequence_id, context_tokens,
  instance}` instead of series, and only when the server ran with
  `--enable-request-context-metrics`.

Panels the breakdown uses, with `<p>` the prefill role and `<d>` the
decode role (both `standalone` when aggregated):

| Panel | What it is |
|---|---|
| `api_ttft` / `mesh_ttft` | user-visible TTFT, aggregated / PD |
| `prefill_ttft`, `decode_ttft` | each PD server's local TTFT |
| `decode_itl` | inter-token latency |
| `<p>_queue_time` | engine receipt to first forward dispatch |
| `<p>_request_gpu_forward` | sum of a request's prefill-chunk batch times |
| `<d>_gpu_forward`, `<p>_gpu_forward` | one GPU forward step; needs `ATOM_ENABLE_METRICS_DEVICE_TIMER=1` |
| `pd_kv_transfer` | PD KV-transfer wait on decode |
| `decode_batch_size` | real decode rows per forward |
| `prefill_context_tokens`, `decode_context_tokens` | batch context tokens |

## PD transfer path

No report-data series tells the relay path from chunked transfer; the
prefill server's configuration does. Chunked transfer is on when the
prefill's `--kv-transfer-config` JSON (its `cmdline`, NUL-separated as in
`/proc`) has a Mooncake producer entry with `"enable_chunked_transfer":
true`, or when `curl -s <prefill>/kv_transfer_info` returns a
`chunked_transfer` key (ATOM `atom/entrypoints/openai/api_server.py:
kv_transfer_info`). Otherwise the router takes the relay path.

## Failure counts

`l1_timeline.py` reads these lines; the ATOM and AIPerf code that writes
them is listed in `shared/conventions.md` (Locating ATOM).

- Server logs (the console output of `atom.entrypoints.openai_server`,
  as the launch redirected it), prefill and decode: a failed KV receive
  logs `[CONSUMER] req <id> failed; ...` and, once the failure is
  reported, `[CONSUMER] Producer reported transfer failure for req <id>`;
  the producer logs `[PRODUCER] transfer failed for req <id>`. A
  request's producer and consumer, and each TP rank, log the same id, so
  one request counts once. Lines are stamped `%H:%M:%S` with no date or
  zone: a log passed with `--decode-log` is counted whole, while the host
  view dates each line of its log slices (`host/logs/`) on this host's
  clock and counts those inside the AIPerf phase.
- AIPerf `logs/aiperf.log`: at the end of each phase, `Phase <phase>
  (<kind>) complete | completed=<n>, cancelled=<n>, errors=<n> | ...`
  (AIPerf 0.12; 0.8.0 has no `(<kind>)`), numbers with thousands
  separators. A `Phase <phase> timed out ... cancelled=0`
  warning comes before it when the grace period expires; its count is not
  the phase's. A cancelled request leaves no record in
  `profile_export.jsonl`.
- AIPerf records: an empty reply is a record whose `error.type` is
  `InvalidInferenceResultError`; it keeps its times.

## OpenTelemetry spans (OTLP JSON)

Only when the deployment exports spans (`ATOM_ENABLE_OTEL_TRACE=1`, see
ATOM `docs/observability/README.md`). Each line of a JSON export
(`otlp_sink.py` or a collector's file exporter) is an OTLP object:
`resourceSpans[].scopeSpans[].spans[]` with `name`, `traceId`, `spanId`,
`parentSpanId`, `startTimeUnixNano`, `endTimeUnixNano` (strings) and
`attributes` as `[{key, value: {stringValue|intValue|doubleValue}}]`.

The tree is `atom.request` > `engine.request` > `prefill_waiting`,
`prefill_forward`, `decode_forward`. `prefill_waiting` is the queue,
`prefill_forward` the prefill; both are wall time including scheduling and
chunk interleaving, not device time, so they bound the report-data split
from above.

## `artifacts/l1_timeline.json.gz`

Chrome trace JSON for Perfetto UI, written when there is no host view.
Process 1 is ATOM's AIPerf request timeline (one lane per session:
`request #<n>` spans with `prefill`, `decode`, `HTTP send` and milestone
events, from AIPerf's per-request times); process 2 holds one counter track
per report-data panel and instance, named `<panel id> [<instance or all>]
(<unit>)`, with one counter per statistic. Every `ts` is Unix-epoch
microseconds, so a window from `anomalies` can be found by its `start_us`.

## `artifacts/l1_timeline.pftrace.gz`

The host view's Perfetto trace, written by `hostview analyze`: every
recorded process, the AIPerf requests and phases, and one global counter
track per report-data panel, statistic and instance, named `<panel id>
<statistic> [<instance>]`. Every `ts` is Unix-epoch nanoseconds. Agents read
it through PerfettoSQL (Reading a trace); people open it at
<https://ui.perfetto.dev>.

# The host view

`$HV` is `python3 -m hostview` with `PYTHONPATH=<skill-dir>:<perfetto dir>`
and `ATOM_SYSPROF_TP_BIN` set (SKILL.md, Setup).

## Parts

| Part | Where | Runs |
|---|---|---|
| hook | `runtime/sitecustomize.py`, `atom_sysprof_spans.py`, `atom_sysprof_catalog.py`, `drain.py` | span mode, inside every armed ATOM server process: stdlib, CPython 3.12 `sys.monitoring` local events; per-phase spans into an mmap ring, drained once a second; arms ATOM's tracepoint module when the tree has it |
| collector | `runtime/atom_sysprof_collector.py`, `austin_tap.py` | one per node (pid namespace), SCHED_IDLE, nice 19: per-thread CPU, optional austin stacks; it samples only processes whose drain file proves they are armed |
| node sampler | `runtime/atom_sysprof_node.py`, `gpuclk_sampler.py` | one per host, outside containers, nice 19: GPU busy, clocks, power, KFD evictions, NIC, memory, run queue |
| scraper | `runtime/atom_sysprof_metrics.py` | on the load node: each server's and the router's `/metrics` every `scrape_interval_s` |
| agent | `runtime/atom_sysprof_agent.py` | behind each exec prefix, on demand: host facts, clocks, discover, the pre-check, snapshots, observers and collectors, log slices, pack |
| recorder | `hostview/record.py` (`$HV record`) | the driver: install, pre-check, observers, the wait for AIPerf's profiling phase, the collectors over it, clocks, log slices, pack |
| analysis | `hostview/` (`$HV analyze`, `export-run`, `card`, `verdict`, `compare`, ...) | anywhere with the run directory; no GPU, never imports ATOM |

## Spec

`spec.toml`, schema `atom.sysprof.spec/1`, read with `tomllib`. `$HV init`
drafts one; every key below has the default shown. An unknown key is
refused, so a typo never runs as a default. The recording keeps a copy as
`<run_dir>/host/spec.toml`.

| Table | Keys (default) |
|---|---|
| `[run]` | `analyze` (`off`; `after`: the recorder runs `$HV analyze` once packed, before L1 has written the report-data), `spans_root` (where `$HV env` pointed the hook, absolute), `shared_fs` (`true`; `false` installs the runtime on each place and packs the results back), `python` (`python3`) |
| `[gate]` | `confirm` (`ask`; `given` needs `authority`, the task text that authorised the recording) |
| `[record]` | `roles` (intended hook roles recorded in the manifest, with `""` meaning all roles. Set `ATOM_SYSPROF_ROLES` when starting the server to apply a filter), `austin` (`""`: no stacks; else the austin binary's path inside the server's namespace), `rates` (each hooked role's `rate` in `runtime/atom_sysprof_catalog.py: ROLES`, Hz), `scrape` (`true`), `scrape_interval_s` (10; at most half the profiling phase), `mooncake` (`false`, Mooncake master and client endpoints are scraped only when true), `node_telemetry` (`host`; `container`: the same data from inside, KFD process attribution lost; `off`), `gpuclk` (`true`), `tail_s` (30: the collectors run this long past the phase), `cut` (`auto`: the middle 120 s of the window in detail; `full`; `A:B`), `title_prefix` (`ATOM`, ATOM's `ATOM_PROCESS_NAME_PREFIX`), `watch` (`""`: an extra node-sampler regex) |
| `[load]` | `node` (where AIPerf runs and the scraper with it: the router's node, else the first server's), `url` (the URL AIPerf loads, recorded: the router's, else the only server's), `aiperf` (`["aiperf"]`, recorded), `duration_s` (1200: the phase's length, for the disk check), `poll_s` (5: how often AIPerf's log is read) |
| `[[host]]` | `name`, `exec` (`[]` = this host), `python`, `run_dir` (where the host keeps its recordings, as it sees them), `sysfs`, `procfs` |
| `[[node]]` | one pid namespace = one collector: `name`, `host`, `exec` (appended to the host's), `python`, `run_dir`, `sysfs`, `procfs` |
| `[[server]]` | `name`, `role` (prefill, decode, standalone; `aggregated` = standalone; checked against the argv's `kv_role`), `node`, `url`, `gpus` (PCI ids, `05:00.0` meaning `0000:05:00.0`, or ROCR UUIDs; empty = from KFD), `log` (path in the node's namespace) or `log_exec` (argv run through the host's prefix after the phase, `{since}` / `{until}` (epoch s) and `{since_iso}` / `{until_iso}` filled, e.g. `["docker", "logs", "--since", "{since}", "--until", "{until}", "<ctr>"]`; neither: the server's fd 1 when it is a file) |
| `[router]` | `node`, `url`, `metrics` (the router's `--prometheus-port` URL), `log`, `log_exec` |
| `[[service]]` | other processes, snapshotted and scraped: `name`, `node`, `url`, `metrics`, `kind`, `log`, `log_exec` |

**The Store.** V3 (usable Store against its plan), V4 (stranded objects)
and the capacity ledger's Store shrink read a recorded Mooncake master:
`[record] mooncake = true` and the master as a service of kind `mooncake`
on a recorded host:

```toml
[[service]]
name = "store"
node = "P"
kind = "mooncake"
metrics = "http://10.0.0.1:9003/metrics"
```

The node sampler notes every `mooncake_master` and `mooncake_client`
process on a recorded host with its command line: a pool is a master
joined to its process by `--metrics_port`, its owners the clients whose
`--master_server_address` names the master's `--rpc_port`, its planned
size their `--global_segment_size`. A missing piece reads as V3's status.

### Native Store client metrics

A client endpoint must be listed separately for each worker that makes Store
calls. Keep `[record] mooncake = true` and add the client's existing HTTP
endpoint as a `mooncake_client` service. The master service remains `mooncake`.

```toml
[[service]]
name = "P-store-client-dp0-tp0"
node = "P"
kind = "mooncake_client"
metrics = "http://10.0.0.1:19300/metrics"

[[service]]
name = "P-store-client-dp1-tp0"
node = "P"
kind = "mooncake_client"
metrics = "http://10.0.0.1:19301/metrics"
```

This example has two DP workers with PP=1 and TP=1. Choose unused ports for
the deployment. ATOM's optional `mooncake_store.client_metrics_port_base` in
the Store connector's extra configuration enables these endpoints. A
worker's port is `base + (dp_rank * pp_size + pp_rank) * tp_size + tp_rank`.
Use separate ranges for separate servers on the same host. Omitting this
setting preserves the existing setup call and opens no client endpoint.
Scheduler lookup clients keep HTTP disabled, so their Store calls are outside
this worker-only capture. A decode using only the P/D connector has no Store
worker endpoint to list.

The native Mooncake C++ setup accepts `enable_client_http_server=True` and
`client_http_port=<port>`. `MOONCAKE_ENABLE_CLIENT_HTTP_SERVER` and
`MOONCAKE_CLIENT_HTTP_PORT` are read by Mooncake's Python configuration
loader, so setting them alone does not change ATOM's direct setup call.
`MC_STORE_CLIENT_METRIC=1` enables native metrics. Setting
`MC_STORE_CLIENT_METRIC_INTERVAL=0` disables periodic summary logging while
keeping the HTTP metrics available. These options require a Mooncake build
with the native client HTTP API. The recorder only observes endpoints the
deployment already opened.

Verify each `/metrics` URL after startup. A build with version metrics emits
`mooncake_build_info`, which also records the native library version. The
native HTTP listener can fail to bind while client setup continues, so a
successful ATOM startup alone does not establish metrics availability.
Operation and RPC label series appear after calls reach those paths.

The `atom.sysprof.keep/3` scraper preserves native counters and the count,
sum and buckets of the following latency families, retaining all labels and
the original microsecond units.

| Family | Measurement |
|---|---|
| `mooncake_transfer_write_operation_latency{op_name="batch_put_from"}` | The complete client operation, including failed operations |
| `mooncake_transfer_batch_put_latency` | The native batch-put transfer portion |
| `mooncake_client_rpc_latency{rpc_name="BatchPutStart"}` | The client-side start RPC |
| `mooncake_client_rpc_latency{rpc_name="BatchPutEnd"}` | The client-side completion RPC |
| `mooncake_client_rpc_latency{rpc_name="BatchPutRevoke"}` | The client-side revoke RPC |

The operation latency observation runs whenever the native client exists.
Its byte counter counts successful-return payload, while the latency
histogram also includes failed operations. It has no success-only label.

Read-operation and native get/put latency buckets are also retained. Counts
and bytes remain available under `mooncake_transfer_*` and
`mooncake_client_*`. `targets.json` records each target's kind, keep version,
node and host. A missing client endpoint or an older keep version cannot
establish a zero duration. Master metrics alone cannot provide these client
measurements, and the operation, transfer and RPC durations overlap.

**P/D over three hosts** (a producer in a container on host A, two decodes
on B and C, the router on A):

```toml
schema = "atom.sysprof.spec/1"

[run]
spans_root = "/shared/atomprof_spans"

[gate]
confirm = "ask"

[[host]]
name = "A"
exec = ["ssh", "-o", "BatchMode=yes", "hostA"]
[[host]]
name = "B"
exec = ["ssh", "-o", "BatchMode=yes", "hostB"]
[[host]]
name = "C"
exec = ["ssh", "-o", "BatchMode=yes", "hostC"]

[[node]]
name = "P"
host = "A"
exec = ["docker", "exec", "-i", "atom-p"]
[[node]]
name = "D0"
host = "B"
exec = ["docker", "exec", "-i", "atom-d"]
[[node]]
name = "D1"
host = "C"
exec = ["docker", "exec", "-i", "atom-d"]

[[server]]
name = "prefill"
role = "prefill"
node = "P"
url = "http://10.0.0.1:8000"
[[server]]
name = "decode0"
role = "decode"
node = "D0"
url = "http://10.0.0.2:8000"
[[server]]
name = "decode1"
role = "decode"
node = "D1"
url = "http://10.0.0.3:8000"

[router]
node = "P"
url = "http://10.0.0.1:28000"
metrics = "http://10.0.0.1:29000/metrics"

[load]
duration_s = 1200
```

Node tags come from the server roles: `P` (producer), `D<i>` (decode),
`S<i>` (aggregated), `R` (router only). Every P- and D-keyed view reads
them, so a role that does not match the server's argv is refused. Two pid
namespaces on one host (1P1D split 4+4 on one machine) are two `[[node]]`
entries with the same `host`: one node sampler and one clock for the host,
two collectors, and GPU tracks split per node (by KFD, else the spec's
`gpus`; without either, host-level tracks and `M-GPU`). A host's only node
reads its known GPUs (the spec's or KFD's) too, else every GPU of the host;
when KFD lists GPU memory only under other pids (a node recorded inside a
container sees its own pids, KFD the host's), none, with `M-GPU`.
A node with no `[[server]]` row records the servers the pre-check finds
there.

## Exec prefixes

Every remote step is `<host.exec> [<node.exec>] <argv>`: the agent
(`<python> -I <run_dir>/host/runtime/atom_sysprof_agent.py <cmd>`), the
clock stamp loop, the subtree pack and `log_exec`. The skill passes argv
through and names no transport.

| Where | Prefix |
|---|---|
| this host | `[]` |
| another host | `["ssh", "-o", "BatchMode=yes", "<host>"]` (what `$HV init --discover <host>` drafts) |
| a container on that host | node `exec = ["docker", "exec", "-i", "<container>"]` |
| a site's own launcher | whatever argv reaches the namespace, e.g. `["kubectl", "exec", "-i", "<pod>", "--"]` |

An argument a remote shell would split or expand is refused
(`atomprof.exec_argv`): such data goes on stdin. Without a shared file
system (`[run] shared_fs = false`), the runtime is written through the
prefix first (`atomprof.install_file`), and at the end the agent's `pack`
streams each place's subtree back as a tar on stdout.

## Hook environment

`$HV env --node <node> --spans-root <dir>` prints the environment for the
servers the user restarts (span mode):

```
export PYTHONPATH=<skill-dir>/runtime${PYTHONPATH:+:$PYTHONPATH}
export ATOM_SYSPROF_SPANS=1 ATOM_SYSPROF_SPANS_DIR=<dir>/<node>   # stable across runs, not per run
# optional: export ATOM_SYSPROF_ROLES=pp_head_engine,pp_stage_engine,model_worker,kv_sender,engine
# recommended: export ATOM_ENABLE_METRICS_DEVICE_TIMER=1 OFFLOAD_PROFILE=1
# AIPerf run by the user: export AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10
# in a container: -v <dir>:<dir> -v <run-root>:<run-root> --cap-add SYS_PTRACE
# recording stops only by relaunching without these: drains have no size cap and no runtime off switch
```

When the hook drains outside the recorded node directory, the collector keeps
an open descriptor for each verified writer's regular file. At normal stop
(including SIGTERM), it copies those files into `host/nodes/<node>/spans`
before the recorder packages the run. `procs.jsonl` names the portable copy.
Each copy ends at the source size observed when copying begins, so later
appends remain in the server's original file. Symlink candidates and symlink
destination directories are refused. Replacing the original path cannot
redirect a copy to another file.

The copy shares the collector's stop timeout. Deadline, I/O and short-read
failures are recorded in `collector.json` under `drain_archive` and `errors`.
An incomplete copy is removed. A collector killed with SIGKILL before copying
can leave external spans unavailable in the packaged run. For a run that
needs its spans present throughout collection, point the hook directly at
that node's `host/nodes/<node>/spans` within the remote run directory.
Files already inside the node directory are packaged without this copy.
Check the decoded span count and recorded errors after transfer.

The hook (`runtime/sitecustomize.py`) is read once, at interpreter start;
every process of the server inherits it through spawn. A process arms the
role whose trigger it runs first (`runtime/atom_sysprof_catalog.py:
ROLES`), drains its spans into `ATOM_SYSPROF_SPANS_DIR`, and arms the
engine tree's tracepoint module, `atom.utils.tracepoints`, when the tree
has one (ROCm/ATOM#4348). More knobs, read by
`runtime/atom_sysprof_spans.py`:

| Variable | Effect |
|---|---|
| `ATOM_SYSPROF_ROLES=a,b` | arm only these roles |
| `ATOM_SYSPROF_SPANS_EXTRA=[role/]mod:Qual.name=label[@cpu][@gen],...` | more targets (another build's functions) |
| `ATOM_SYSPROF_ARGS=1\|0` | every catalog argument capture on, or none |
| `ATOM_SYSPROF_TP=0` | do not arm the engine's tracepoint module |
| `ATOM_SYSPROF_SPANS_RECORDS=<n>` | ring records (a power of two) |

`ATOM_ENABLE_METRICS_DEVICE_TIMER=1` and `OFFLOAD_PROFILE=1` are run
settings, not ATOM changes: without the first the decode and stage forward
seconds read `device timer off`, without the second the Store load lines
read `OFFLOAD_PROFILE off`. `$HV env` prints both as recommended.

A server started without the hook keeps its metrics, logs, node telemetry
and AIPerf; its span sections read `not measured: <server> not launched
with the sysprof hook env` (M-HOOK).

## The recording

```
<run_dir>/host/                 the recording; run.json is atom.sysprof.run/1
  run.json                      hosts and their clocks at both ends, nodes and tags, servers, observers,
                                intrusions (the runtime install, the collection), the phase, notes, status
  spec.toml  record.log  state.json   the resolved spec, the recorder's log, its phase and heartbeat
  runtime/                      the copy of <skill-dir>/runtime this recording ran
  hosts/<host>.json             kernel, Python, CPUs, NUMA free memory
  launch/<name>.json            per server, router, service: argv, filtered and redacted environ, pid, start
                                ticks, GPUs, hook state, spans dir, log locator and log clock, atom-root
  logs/<server>.log             each server's log over the phase
  nodes/<node>/                 the collector's: procs.jsonl, samples/, threads/, proc/, collector.json
  telemetry/<kind>-<host>.csv   node sampler: gpu, gpuclk, gpumap, kfd, kfdvram, nic, mem, vm, sched, procinfo;
                                sampler-<host>.json
  telemetry/scrape.jsonl.gz     the scraper's records; targets.json maps targets to nodes and the keep-list
  aiperf/                       the phase's AIPerf artifact dir
  inputs/atom/interactivity.py  ATOM's .github/scripts/atomesh/interactivity.py from the servers' own tree
<run_dir>/inputs/report-data.json        l1_report.py, from the scrape
<run_dir>/artifacts/l1_timeline.pftrace.gz   $HV analyze: the one trace
<run_dir>/artifacts/host/       card.md, verdict.md, verdict.json, export.log, analysis.json, host.json
```

In span mode the drains stay in the servers' own spans dir, which `run.json`
names.

`hosts/<host>.json` records `vm.numa_balancing` from
`/proc/sys/kernel/numa_balancing` during the one-shot `host-facts` read.
The trimmed kernel text is preserved, including values such as `2` and `3`.
`vm_observations.numa_balancing` records the sysctl name, source path, read
start and completion epochs in host-clock Unix seconds, and `observed` or
`unknown` status. Read or decoding failures leave the value null and record
the error class. Existing `vm` fields keep their string-or-null types.
Older recordings can omit both additions. This observation describes its
read interval only and does not establish that the setting stayed unchanged
throughout a benchmark. Collection does not write the setting.

The pre-check, read-only and signalling no process, prints one row per
item (refused, ok, or a note with its cause): per server, its process on
the URL's port, its role against its argv (a mismatch is refused), its
GPUs (tp x pp x dp, without dp under `--enable-dp-attention`), hook state,
Python, ATOM root and `interactivity.py`, and log; the GPUs in all; the run
dir writable from each node; per node, the free disk against the spans
dir's growth over 10 s times `[load] duration_s`; austin and ptrace when
configured; each host's Python and GPU telemetry. The analysis rows are
`$HV init`'s.

The phase's summary, the trace's `profiling window` slice args, is computed
from these files when read (`hostview/pointsum.py`): the window (first
request start to last request end of the profiling records, on the AIPerf
host's clock), the AIPerf phase ranges, the concurrency, completed and
failed requests, cancelled ones (from AIPerf's phase-complete log line
only), tok/s by ATOM's `interactivity.agentic_throughput` (the InferenceX
method) or `null` with `M-IA`, AIPerf's own `total_token_throughput` beside
it (never compared with the other), `tpot_p90_ms`, TTFT p50 / p90 and
requests per second over the successful records (linear percentiles), and
the transfer events of each server's log slice inside the window.

## Statuses

An absent input prints its status with its cause, never a 0 or a pass:
`not measured: <why>`, `not recorded: <why>`, `not applicable: <why>`.
Each has a key (`M-PR`, `M-SCR`, `M-NODE`, ...); the keys and their texts
are `hostview/coverage.py`'s. The importer writes each as an
`atom.coverage` instant, the card lists them in its last section, and
`host.missing` names each with its input. On the verdict page a criterion
reads pass, FAIL, `not judged: <terms> not measured` (any unmeasured term;
never a pass), `not decided` (a value whose bound straddles the target) or
a status. `not applicable` gives its reason (`no Store in the
deployment`, `aggregated server: no P/D hand-off`). The verdict adds one
status of its own, M-CEIL: `not measured: no producer ceiling (...)` with
its cause (`hostview/verdict.py: M_CEIL`). Compare prints `not comparable:
<series> absent on A|B`. Kernel-level parts (D2's collective waits) read
`kernel-level (out of scope)`. An analysis reads `ok`, `failed: <step>
exit <n>` or `not run: <why>`.

## What each analysis needs

ROCm/ATOM main alone gives the hook's spans, node telemetry, the scraper,
AIPerf and the logs. Two ATOM PRs add the rest:
ROCm/ATOM#4348 (open), the engine tracepoints (`atom.utils.tracepoints`,
armed by the hook when the server's tree has it), and ROCm/ATOM#4369
(open), the engine metrics `atom:pp_stage_seconds_total{part,pp_rank,...}`,
`atom:pp_stage_steps_total`, `atom:pd_send_phase_seconds{phase,outcome,...}`,
`atom:requests_deferred_free_seconds_total{leg}`,
`atom:prefill_admission_stops_total{reason}`,
`atom:prefill_admission_gate_seconds_total{gate}` and
`atom:gc_pause_seconds{process,generation}`.

The tracepoint reader takes #4348's formats: a transfer's key is
key(producer IP, producer base handshake port, transfer_id); pd.submit /
pd.exec / pd.done carry the consumer TP rank in b's high 32 bits (each of
D's TP ranks sends its own write request, paired on its own); pp.batch is
noted before the fan-out, so a PP transit is never negative; d.recv is noted
only for a request with a transfer id, again on a re-admission after
preemption. An older patch's note (b < 2^32) reads consumer rank 0.

| Analysis | ATOM main alone | + ROCm/ATOM#4348 | + ROCm/ATOM#4369 |
|---|---|---|---|
| span ledger, hot functions, GIL, off-CPU, GC pauses from spans (`atom.spans`, `atom.cpuprof`, `atom.gc`) | span mode (stacks need austin: else M-AUS) | | engine GC pause histogram (else M-PR) |
| node: GPU busy, clocks and power, KFD evictions, NIC, memory (`atom.gpu`, `atom.health`) | yes (node sampler; else M-NODE) | | |
| client: TTFT, requests, errors, sessions (`atom.sessions`, card run rows) | yes (AIPerf records; else M-REC) | | |
| router and client health per second (`atom.router`) | yes (router log, router `/metrics`, AIPerf log) | | |
| decode views D1-D7 (`atom.decode_bins`, decode node speed) | yes: decode steps from `atom:decode_batch_size_count{dp_rank="0"}`, labelled a stand-in for `atom:forward_steps_total`; forward, padding and gap need the device timer (M-DT); a view needs a whole scrape interval inside the phase | | |
| PP head replay (`atom.headreplay`), stage host split (`atom.stages` split) | span mode | | |
| producer P1-P4, P6, the P7 ratio, the producer ceiling, capacity ledger, stage fit, stage pacing | the device timer's busy share per stage (`atom:gpu_forward_seconds`, tp_rank 0), labelled `F includes upstream wait`: an upper bound of F, R not measured; P1 and P4 fail only below their floor; P2, P6, S2, S5, S10, S11 not judged; no ceiling or capacity ledger from it; without the timer M-PR (`atom:pp_stage_*`) | | yes |
| P/D send S4 (`atom.pdsend`) | pool use and queue vs send from a send subprocess's spans; the runner's sends (ATOM's default) have no queue span: `not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds` | exact queue and write per send (in the runner too; S4 reads stages with >= 20 paired sends) | phase quantiles |
| hand-off hold (`atom.hold`) | Little on the `requests_deferred_free` gauge; steps from spans | keyed write -> release pairs; the pd-send part per send | leg request-seconds |
| admission gates S5, S10, S11, P4 segments, card admission rows | no: `gate unmeasured`, M-PR | | yes |
| collapse detector (`atom.agentx`) | its main-series signals; the queue and gate signals read not measured | | queue and gate signals |
| per-request TTFT chain, decode prefix hit per request, PP pass (`atom.tp`) | no: M-PR (`tracepoints`) | span mode | |
| Store load (`atom.storeload`) | with `OFFLOAD_PROFILE=1` (else M-OFF); the per-request part is not measured: no dispatch / first-get pair in ATOM main or either PR | | |
| Store usable capacity V3, stranded objects V4 | with the master scraped and its processes on a recorded host (The Store, under Spec) | | |
| compare engine rows | rows of the series both traces have; else `not comparable` | | |

## Cost

| Part | Where, how | Rate | Cost | Read it in |
|---|---|---|---|---|
| hook (span mode) | every armed server process, local `sys.monitoring` events | once per pass, step, RPC, request or send, never per token | about 1.3 us a span on a VM (+2.3 us with thread CPU), about half on bare metal; an argument capture 1.2-2.5 us | the spans per unit of work per role: `runtime/atom_sysprof_catalog.py`; lost records: the card, `host.records_lost` |
| collector | each node's pid namespace, SCHED_IDLE, nice 19 | /proc every 1 s | its own CPU share | `host/nodes/<node>/collector.json` (`self_cpu_core_pct`) |
| austin (optional, span mode) | started by the collector per armed process, ptrace permission | the `rates`, per role | its CPU, separately | `collector.json` (`austin_cpu_s`, `tap_cpu_s`) |
| node sampler, gpuclk | each host outside containers, nice 19, an ordinary user | 1 s | CPU per tick, max RSS | `host/telemetry/sampler-<host>.json`, `gpuclk-<host>.log` |
| scraper | the load node, SCHED_IDLE, nice 19, HTTP GET only | every `scrape_interval_s` per target | one `/metrics` render per target per round | `host/telemetry/targets.json`, error records |
| AIPerf (the user's) | the load node | the load itself | its server-metrics polling at 10 s (`AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10`) instead of 0.333 s, so it does not compete with streaming on the API server | `host/aiperf/` |
| analysis | the host running `$HV analyze`, after the recording | once | minutes and GB per run (a 120 s detail cut: about 4-5 min at 8 cores) | `artifacts/host/analysis.json` (seconds per step) |

## Analysis commands

`$HV analyze <run_dir>` runs the export, the card and the verdict (its
window the detail cut); run them by hand for other cuts or traces.

```
$HV export-run <run_dir>/host --point profiling -o run.pftrace.gz [--cut A:B ...]   # one trace, every node (pids namespaced)
$HV export-run <run_dir>/host --window-from <epoch> --window-to <epoch> --pad 5 --no-aggregate -o detail.pftrace.gz
$HV card <trace> [--json]                                            # the bottleneck card
$HV query <trace> --include atom.<module> "<SQL>" [--json]
$HV serve <trace> [--port 9001]                                      # trace_processor RPC for the Perfetto UI
$HV verdict <trace> -o <dir> [--register <levers.md>] \
    [--stage-ref <ref.json>] [--decode-ref <ref.json>] [--ceiling <tok/s>] [--held-ok <share>]
$HV compare <A> <B> [--stage-ref ref.json --decode-ref ref.json]    # traces or L1 run directories
$HV capacity <trace> [--run <run_dir>/host] [--json out.json] [--md out.md] [--hop-us X]
$HV sessions <trace> [<trace B>] [--records profile_export.jsonl] [--json]
$HV storeload <run_dir>/host --point profiling [--skip-s S] [--json]
$HV storeput <run_dir>/host --point profiling [--skip-s S] [--json]
$HV coverage <run_dir>/host [--json]
$HV metrics-summary <run_dir>/host --point profiling [--skip-s S] [--json]
```

For DEP deployments, use [metrics-summary](metrics-summary.md) to preserve
each target and the complete metric labels. That guide identifies the older
PP-oriented calculations that combine DP ranks or compare different rank
populations, and explains how to select a strict benchmark window.

### Store save analysis and input coverage

`storeput` reads `OFFLOAD-SAVE-PROF` completion records for the selected
window. Use `--window-from <epoch> --window-to <epoch>` for an absolute
window, or `--point profiling --skip-s 480` to omit the phase's first 480
seconds. The recorded phase can include request draining beyond the nominal
benchmark duration. For a strict `[480, 900)` comparison, compute both
absolute endpoints from the profiling start and pass them explicitly.
Results preserve the DP rank, Store rank, PID
and save path. Older logs without DP identity retain an explicit
`unrecorded` label. Successful and failed put durations are summarized
separately, with counts and time contributions above 100 ms and 1000 ms.

For `save_thread`, `wall_ms - total_ms` measures the interval from submission
to the start of the timed method body. It includes executor delay, host
scheduling, GIL waits and method-entry stream setup. It cannot identify
which component caused the delay. The behind-forward path's `slot_wait_ms`
ends at the last piece enqueue and includes work beyond waiting for a slot.
These host durations do not measure GPU occupancy or link utilization.

Native client histogram summaries keep the operation, transfer and RPC
families separate for each target and label set. They sum count and duration
deltas only across monotonic intervals whose endpoints are both inside the
window. Output durations are milliseconds for the microsecond histograms
in Mooncake `ffee58f0`. Rejected intervals, scrape failures and covered time
are included in the output. A failed fetch can be bridged by the next
sample, and a counter reset followed by sufficient growth can remain
undetected. Different families can cover different calls and overlapping
phases, so their averages and percentiles cannot be subtracted to attribute
a save's latency. Per-batch phase correlation remains unmeasured.

`coverage` checks the archived files themselves. It reports complete Austin
samples and readable span records, including missing, corrupt, empty and
header-only inputs. Configuring Austin or starting its process does not
establish sample coverage. A missing external drain path in a historical
archive establishes that the local archive lacks that input. It does not
establish whether the original server wrote spans during the run.

`--cut A:B` (seconds after the window start, repeatable) keeps those parts
in detail (spans, samples, thread CPU) and the whole window as per-second
aggregates. A trace takes its name only when complete: an export that lost
data exits non-zero and leaves `<out>.partial`; a number from a trace whose
export log lists problems is not a result.

Without `--point`, `export-run` reads only the node directories, over the
window given in epoch seconds: any directory holding collector output as
`nodes/<node>/` (a `run.json` beside them, when present, still names the
nodes and their clocks) exports that way, with no engine, node-sampler or
AIPerf tracks. Check such output before reading it: every armed process
has a drain file, no records are lost (`lost` per process in the export
log), and the card's span-target rows show none absent from the build and
none refused.

## Reading a trace

- Agents: `$HV card <trace>`, each row with its number and a note, then
  `$HV query` on the modules. People: open the `.pftrace.gz` at
  <https://ui.perfetto.dev> (the file stays in the browser). Process names
  are `<node> · <role>` (a node that runs several servers keys each one's
  decode engine metrics and launch facts `<node>/<server>`; its GPU busy
  share reads not measured, the GPUs being the node's); each span carries
  `cpu_ms` / `offcpu_ms`; a thread's `Callstacks` track gives a flame graph
  for any range; `<off-CPU>` and `<GC>` leaves mark waits and GC.
- Modules: `atom.spans` (span ledger), `atom.cpuprof` (hot functions),
  `atom.stages` (which PP stage paces the pipeline: compute, waiting for its
  GPU, or upstream), `atom.pdsend` / `atom.pdsend_detail` (P->D send phases
  and stall events with a likely cause; the sends of a send subprocess or,
  ATOM's default, of a runner, whose queue wait and write per send come from
  the ROCm/ATOM#4348 tracepoints, else `not measured: needs ROCm/ATOM#4348
  tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds`), `atom.gc`, `atom.gpu` (clocks and
  power per stage GPU), `atom.health` (KFD evictions, node memory),
  `atom.router` (5xx, GoAway, retries per second), `atom.agentx` (multi-turn
  hand-off: decode prefix hit, bytes per request, the collapse detector),
  `atom.tp` (the engine's tracepoints, ROCm/ATOM#4348: per-request TTFT chain, exact send
  queue / write, PP pass), `atom.capacity`, `atom.sessions`,
  `atom.storeload`, `atom.hold`, `atom.headreplay`.
- The card's `span targets (hook)` rows: a target in a module the process
  never imported is a path the deployment did not run (expected); one absent
  from an imported module means the catalog does not match the build, and
  its time stays in the parent span. Check the catalog against a server's
  tree without importing it: `PYTHONPATH=<skill-dir> python3 -m
  hostview.attach.check <atom-root>` (it resolves on ROCm/ATOM main; another
  build's targets go in `ATOM_SYSPROF_SPANS_EXTRA`).
- TTFT reads the successful requests (a failed one carries `error = 1`),
  with linear percentiles.

## Compare

`compare` joins every metric on (metric, scope), prints what moved past a
noise band, the node behind each role, and one verdict line that separates
a node change, a concurrency change, a load composition change and a real
gain or regression. An L1 run directory is read through its findings'
`host` block (its trace, and the `verdict.json` beside `host.verdict.path`);
one without `host` prints `not comparable: <run> has no host view` and is
skipped. The engine rows come from each trace's engine tracks; a row whose
series one trace lacks reads `not comparable: <series> absent on A`, not a
change. The config change is each server's launch argv and filtered env
(the trace's `atom.launch` instants; `ATOM_SYSPROF_*` keys are
instrumentation only); a server without a launch snapshot leaves the config
not read. When the two runs send P->D differently (a send process vs a
runner's send workers: `ATOM_PD_SEND_PROCESS` from the prefill's launch
env, else the spans), their pd-send queue / lookup / write rows read `not
comparable: send modes differ (...)`: the phases are not the same work
across send modes. `--stage-ref` / `--decode-ref` take
references built from earlier traces (`python3 -m hostview.stagefit fit
OUT.json TRACE ...`, `hostview.decode_index.build_reference`) for the noise
bands.

## Point analyses

- **Capacity ledger** (`atom.capacity`): how far the run is from being
  bound by GPU compute alone. Per PP stage the pass time t = a + b x new
  tokens + c x context, fitted on each scrape's engine metrics with the
  producer's per-pass log (passes in FIFO order; the 30 s interval fit
  without the log), with R2, standard errors, a
  split-half check and its validity range; a stage under R2 0.8 is a poor
  fit and nothing is derived from it. Ceilings in new tok/s: A (the binding
  stage at F = 1 at the window's pass mix; measured / A is its F), C (full
  steps at F = 1, the slowest stage), B1 (A x the F the stage reaches when
  fed), B2 (a pipeline model fed the window's passes back to back; a PP
  hop's transfer only with `--hop-us`, else an upper bound). Then the
  binding stage's wall, the closed loop (time out of service Z, the bound
  with the producer queue gone, the knee N* and whether a higher
  concurrency can still help), and, when the Store came up below its plan,
  the free memory, page cache and compaction per NUMA node before it
  started (its start logs' `[numa-budget]` lines) and the likely cause.
- **Sessions** (`atom.sessions`): client requests paired into session turns
  (AIPerf `x_correlation_id`, turn - 1); per turn computed = ISL - cached,
  and the avoidable part: big prefix losses (>= 4,096 tokens of the previous
  prompt recomputed after it ended; an upper bound) and draft window
  rebuilds; shares by idle age and gap, by whose turn, per minute, the closed
  loop. Two traces: the computed-per-request split and the same turns side
  by side. A trace without session ids reads the run's
  `profile_export.jsonl`, else pairs by conversation (flagged: replays of one
  conversation mix).
- **Store load** (`atom.storeload`): a PP producer's Store loads from queued
  to data ready: per request from the `[OFFLOAD-LOAD-PROF]` lines (max over
  ranks of the wait for a load thread and the load, the critical rank's
  split), the load threads' busy split from stack samples (fence on the
  forward stream, slot wait, get, host work off CPU), host fences and the
  head's dispatch from spans. The per-request wait before a load needs a
  dispatch stamp the ATOM main lines do not carry: not measured, said so.
- **Hand-off hold** (`atom.hold`): a finished request's KV hold until the
  P->D hand-off releases it, two ways over one set: the deferred-free
  request-seconds by leg per finished request (the primary one;
  ROCm/ATOM#4369) and Little on the `requests_deferred_free` gauge, which
  reads high because the gauge is read right after a pass's collect added
  its finished requests (`atom_hold_gauge_phase` measures it). With spans,
  its steps: write request -> release, release -> report, report -> applied
  at the head, read on whichever process runs the sends (a send subprocess,
  or the runner); write request -> send done per send on every node that
  sends, its queue from the listener spans or the ROCm/ATOM#4348
  tracepoints (in the runner only those). Write request -> release pairs
  each request's first write request with its last release by the transfer
  key the hook records on both, measured when the fully keyed requests hold
  at least 90% of the window's write request and release spans (the
  coverage is printed), else not measured (the rest of the hold is then
  shown as A + C, never as A). The report path is read from the push spans
  (`pd.report.push`); with stack samples its line also says on which send
  processes the push call shows ("push seen in stacks on ..."), evidence
  beside the spans, not the path.
- **PP head** (`atom.headreplay`, spans): the stage-0 GPU timeline replayed
  per forward; each gap split by who held the next launch, giving the head's
  share of the stage-0 wall: measured on the gaps an exact anchor pinned, an
  upper bound on all of them (a gap capped by an upper-bound anchor is not
  measured); judged only when enough gaps have an exact anchor, the replay
  hits its anchors within the 5 ms gap threshold and its idle correlates
  with the engine's (else not judged, with the reason); its carry to every
  stage (an estimate; the verdict reads its own binding stage's); GIL
  overlap of the head's threads
  from stack samples; block accounting per pass by caller over the full
  window. Over a detail cut the share is that cut's.

## The verdict

`verdict.md` / `verdict.json`: the limiting role (producer, decode or the
P->D hand-off), every criterion (producer P*, decode D*, system S*,
validity V*) with its value, target, status and an estimated tok/s gain,
failing criteria ranked by gain, and the TTFT split. Each criterion's
group, role, inputs, flags, lever and gain model are one row of
`hostview/criteria.py: CRITERIA`, in the page's order. The thresholds are
`hostview/sql/atom/thresholds.sql`, which the card reads too.

- **Producer ceiling.** Read from the run unless `--ceiling` is given: the
  capacity ledger's C when every stage's pass-time fit is good, else its
  full-feed rate at F = 1; the page prints both and which one it used, and
  appends the capacity ledger. A run with neither has no ceiling: the
  ceiling, the producer's spare and the tok/s losses read M-CEIL. A loss
  row never goes negative: a part computed above the ceiling shows 0 with a
  note.
- **Launch facts.** Seats (`max_num_seqs`), CUDA-graph sizes and the
  producer's token budget come from each server's launch argv (the
  `atom.launch` instant, parsed by `runtime/launchfacts.py`), then the
  defaults `atom-root` read from the servers' own tree, then the fallback
  summary of ATOM main f8b83d0805 (`atom/model_engine/arg_utils.py`:
  `max_num_seqs` 512, `cudagraph_capture_sizes`
  `[1,2,3,4,5,6,7,8,16,32,48,64,128,256,512]`, `max_num_batched_tokens`
  16384). The page names the source of each. As ATOM does at run time
  (`launchfacts.py: decode_shape`), sizes above the schedulable batch are
  dropped, `--enable-tbo all` makes the seats and every size above 2 even,
  and `--enforce-eager` pads nothing.
- **Producer.** Without ROCm/ATOM#4369's pp-stage series the producer is
  read from the device timer's busy share per stage
  (`atom:gpu_forward_seconds`, tp_rank 0), labelled `F includes upstream
  wait`: an upper bound of F with R not measured, so a stage below a floor
  still fails (P1, P4), while F differences and the R-based rows (P2, P6,
  S2, S5, S10, S11) are not judged and no full-feed ceiling is taken from
  it. P3 (partial-step fixed cost) uses the run's own fitted per-pass cost
  when that fit is good; P8 (avoidable prefill) pairs turns by session
  instance and says which source it read. With spans in the trace, P5 / P9
  judge host pacing and GC, and P10-P12 the PP head (holding the stage-0
  GPU, GIL contention, block accounting; causes inside P4 / the gates, not
  added to them).
- **Decode.** D6 (node speed) compares each decode's step time at matched
  batch N with the run's other decodes (8-row N cells, the median of at
  least two peers, moved along the slope inside each node); a second pass
  leaves out the peers the first read slow, and a node left with fewer
  than two peers keeps a first failure, else is not judged ("a peer is
  slow"). With `--decode-ref`, D6 also compares against the reference, only
  when its recorded decode config (model, compilation level, CUDA-graph
  mode and sizes or eager, quantization, speculative method and tokens per
  step, forced acceptance length, block size, TP / DCP, KV and index cache
  dtypes; `hostview/decode_index.py: MATCH`) equals the run's; else "not
  judged: reference config differs (...)". Only a D6 failure against the
  peers lets a decode tier under 0.6 of its seats (`seats_full`) be the
  limiting role. D4 (host gap) with decode spans in the trace: per step the
  EngineCore's step wall, the TP workers' wait for the GPU and for the next
  step, and the EngineCore's own host phases; the criterion is the
  workers' wait for the next step, at most 1% of the step; its gain is
  capped by the engine's non-forward gap. Without decode spans D4 is the
  non-forward gap, not split. D7's held threshold is 0.73, a labelled
  default calibrated on one workload, not derived; `--held-ok` overrides
  it.
- **Hand-off.** It is the limiting role only when finished requests hold
  over a quarter of the producer's KV pool while its kv gate is closed
  (that gate dominant at least a quarter of the window), or a decode parks
  over 5% of its resident seats on P->D loads. Requests parked on a Store
  load are their own criterion (S10); the hand-off's part of the kv gate is
  S11. The floor (P4) and each gate's loss below it (S5, S10, S11) are
  counted once. An aggregated deployment (nodes `S<i>`) is judged on its
  decode views; the P/D rows (S3, S4, the TTFT split) read `not
  applicable`. S4's queue vs write reads the engine's pd-send phases, else
  the tracepoints' exact sends (ROCm/ATOM#4348; stages with at least 20
  paired sends), else the spans' send summary (`atom_pd_send_summary`, a
  send process's sends), and names the source it used, or each source's
  cause when none had it.
- **Validity.** A run whose GPU queues the KFD driver evicted for more than
  1% of the window is INVALID (V1). V2 marks device time that is not
  compute. V3 (usable Store below 0.95 of the plan) and V4 (stranded Store
  objects) mark a confound, never a lever; without a Store they read `not
  applicable`, and without the master scraped (The Store, under Spec) `not
  measured`, naming `[record] mooncake`. S4 shows GB per request but never
  judges it against a model size.
- **Estimates.** An item estimated (E) ranks at half its gain. `--register`
  maps failing criteria to the rows of a Markdown register of levers. Each
  page records the verdict version and a digest of the package source.

## Site overlay

A site whose engine build logs or names things ROCm/ATOM main does not can
map them onto what the modules read without putting those names in this
package: `ATOM_SYSPROF_OVERLAY=<dir>`, read only when set. The package ships
no overlay content.

- `<dir>/logs.json`: per module, log fields and line patterns. A field maps
  a site's log field to a slot the module reads, with its type (`int`,
  `float`, `str`); a pattern is a regex with the named groups its slot
  needs. Slots: `storeload` fields `d2g` (the dispatch stamp to a load's
  first get, ms) and `slot_wait` (slot waits inside a load, ms); `capacity`
  pattern `owners_autosized` (named groups `numa`, `free_2m`, `planned`,
  `factor`, `owners`).
- `<dir>/atom_overlay/patterns.sql`: a PerfettoSQL package that replaces
  the shipped empty `atom_overlay.patterns` with rows (module, kind, GLOB
  pattern) matched against function or thread names. Kinds: `storeload`
  `slot wait` and `ahead thread`, `hold` `push frame`.
- Extra hook targets go into `ATOM_SYSPROF_SPANS_EXTRA` as usual.

An example with made-up names: a build that logs its load's queue wait as
`queue_ms` and waits on a helper `ExamplePool.wait`:

```
logs.json:                 {"storeload": {"fields": {"queue_ms": ["d2g", "float"]}}}
atom_overlay/patterns.sql: CREATE PERFETTO TABLE atom_overlay_pattern(module STRING, kind STRING, pattern STRING) AS
                           SELECT 'storeload' AS module, 'slot wait' AS kind, '*ExamplePool.wait*' AS pattern;
```

The overlay is checked once a process (`hostview/overlay.py`): `logs.json`
parses, every value has the type its module reads, each pattern compiles
with the named groups its slot needs; `patterns.sql` loads in a throwaway
trace processor on an empty trace, gives the columns module, kind,
pattern, and the modules that read it load with it. A bad part is dropped
as if unset, with a warning on stderr and in the page, card or import
sources; no command fails on a bad overlay. Without an overlay the slots
read not measured, with the reason (`not measured: no overlay on this
engine build`; ATOM main's own names are still matched).
