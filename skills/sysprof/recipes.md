# atom-system-profile: recipes

Reference for [SKILL.md](SKILL.md): the spec, exec prefixes, the hook env,
the run directory, every status, what each analysis needs, what each part
costs, the analysis commands and how to read their output. `$SP` is
`python3.12 -m atom.sysprof` with `PYTHONPATH=<skill-dir>/src:<perfetto>`
(SKILL.md, Setup).

## 1. The spec

`spec.toml`, schema `atom.sysprof.spec/1`, read with `tomllib`. `profile
init` drafts one; every key below has the default shown. An unknown key is
refused, so a typo never runs as a default. `{utc}` in a run dir becomes the
run's UTC stamp. `profile run` keeps a copy as `<run>/spec.toml`, with every
env value whose name holds TOKEN, KEY, SECRET or PASSWORD redacted.

| Table | Keys (default) |
|---|---|
| `[run]` | `dir` (`atomprof_runs/sysprof-{utc}`), `mode` (`attach`: observe, attach or launch), `analyze` (`after`: after the teardown; `bg`: during the next point, only on a driver host that serves no ATOM server; `off`), `spans_root` (attach: where `profile env` pointed the hook, absolute), `shared_fs` (`true`; `false` installs the runtime on each place and packs the results back), `python` (`python3`), `analysis_memory` (`8G`) |
| `[gate]` | `confirm` (`ask`; `given` needs `authority`, the task text that authorised the GPU use), `max_hours` (4), `acquire`, `check`, `release` (optional site commands, argv lists; `check` runs before each point, non-zero stops the sweep; the release gets the result note), `on_held_vram` (`hold`: launch mode, VRAM still held after the teardown holds the release; `release`) |
| `[record]` | `roles` (`""`: every catalog role; else `ATOM_SYSPROF_ROLES`), `austin` (`""`: no stacks; else the austin binary's path inside the server namespace), `rates` (each hooked role's `rate` in `runtime/atom_sysprof_catalog.py: ROLES`, Hz), `scrape` (`true`), `scrape_interval_s` (10), `mooncake` (`false`: a Mooncake master `/metrics` target is a third-party endpoint, scraped only when true), `node_telemetry` (`host`; `container`: same data from inside, KFD process attribution lost; `off`), `gpuclk` (`true`), `tail_s` (30), `cut` (`auto`: the middle 120 s of the window in detail; `full`; `A:B`), `title_prefix` (`ATOM`, ATOM's `ATOM_PROCESS_NAME_PREFIX`), `watch` (`""`: extra node-sampler regex) |
| `[teardown]` | `weight_cache` (`report`, the only value: ATOM's weight-cache daemons are listed, never shut down), `grace_s` (10) |
| `[load]` | `node` (the router's node, else the first server's), `url` (the router's, else the only server's), `aiperf` (`["aiperf"]`), `args` (the workload flags), `warmup` (the warm-up flags), `env`, `duration_s` (1200), `slack_s` (1800), `watchdog_s` (1200), `abort_grace_s` (120), `poll_s` (5) |
| `[sweep]` | `concurrency` (the points, `C<n>`), `tpot_p90_limit_ms` (0 = off), `min_gain` (0.03), `flat_points` (2), `max_error_rate` (0.10), `on_errors` (`stop`; `continue`) |
| `[[host]]` | `name`, `exec` (`[]` = the driver's host), `python`, `run_dir` (the run dir as the host sees it), `sysfs`, `procfs` |
| `[[node]]` | one pid namespace = one collector: `name`, `host`, `exec` (appended to the host's), `python`, `run_dir`, `sysfs`, `procfs` |
| `[[server]]` | `name`, `role` (prefill, decode, standalone; `aggregated` = standalone; checked against the argv's `kv_role`), `node`, `url`, `gpus` (PCI ids, `05:00.0` meaning `0000:05:00.0`, or ROCR UUIDs; empty = from KFD after start; the node's GPU rows read only these, and the teardown's VRAM check), `log` (path in the node's namespace) or `log_exec` (argv run through the host's prefix after each point, `{since}` / `{until}` (epoch s) and `{since_iso}` / `{until_iso}` filled, e.g. `["docker", "logs", "--since", "{since}", "--until", "{until}", "<ctr>"]`; neither: the server's fd 1 when it is a file), `env`, `cwd`, `launch` (launch mode), `ready` (`completion`; `health`), `ready_timeout_s` (3600), `ready_poll_s` (5), `part` (`[[server.part]]` tables with `node`, `launch`, `url`, `env`, `cwd`: one server over several nodes, the part with `url` its API server; GPUs count once per server) |
| `[router]` | `node`, `url`, `metrics` (the router's `--prometheus-port` URL), `log`, `log_exec`, `launch`, `env`, `cwd` |
| `[[service]]` | other processes, started first and stopped last in launch mode, snapshotted in every mode: `name`, `node`, `url`, `metrics`, `kind`, `log`, `log_exec`, `launch`, `env`, `cwd` |
| `[[launcher]]` | one command that starts several servers (ATOM's `.github/scripts/atomesh/pd_server_atom.sh`, say): `name`, `node`, `launch`; its servers are bound to `[[server]]` entries by port |

The harness sets these AIPerf flags per point and refuses them in `args`
or `warmup`: `--output-artifact-dir` (and its alias `--artifact-dir`),
`--concurrency`, `--benchmark-duration`, `--slice-duration`, `--url`.

**Launch mode, one node, aggregated.**

```
$SP profile init --launch --node local --url http://127.0.0.1:8000 -o spec.toml \
    -- python3 -m atom.entrypoints.openai_server --model <model> -tp 8 --kv-cache-dtype fp8
```

then edit `[load] args` (the workload) and `[sweep] concurrency`.

**Attach mode, P/D over three hosts** (a producer in a container on host
A, two decodes on B and C, the router on A):

```toml
schema = "atom.sysprof.spec/1"

[run]
dir = "/shared/atomprof_runs/sysprof-{utc}"
mode = "attach"
spans_root = "/shared/atomprof_spans"

[gate]
confirm = "ask"
max_hours = 4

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
args = ["--endpoint-type", "chat", "--endpoint", "/v1/chat/completions", "--streaming",
        "--model", "<model>", "--tokenizer", "<model>", "--use-server-token-count",
        "--no-gpu-telemetry", "<workload flags>"]
warmup = ["--warmup-request-count", "64"]
duration_s = 1200

[sweep]
concurrency = [32, 64, 128, 256]
```

Node tags come from the server roles: `P` (producer), `D<i>` (decode),
`S<i>` (aggregated), `R` (router only). Every P- and D-keyed view reads
them, so a role that does not match the server's argv is refused. Two pid
namespaces on one host (1P1D split 4+4 on one machine) are two `[[node]]`
entries with the same `host`: one node sampler and one clock for the host,
two collectors, and GPU tracks split per node (by KFD, else the spec's
`gpus`; without either, host-level tracks and `M-GPU`). A host's only node
reads its known GPUs (the spec's or KFD's) too, else every GPU of the host.

## 2. Exec prefixes

Every remote step is `<host.exec> [<node.exec>] <argv>`: the agent
(`<python> -I <run_dir>/runtime/atom_sysprof_agent.py <cmd>`), the clock
stamp loop, the subtree pack, and in launch mode the user's launch argv and
`log_exec`. The skill passes argv through and names no transport.

| Where | Prefix |
|---|---|
| the driver's host | `[]` |
| another host | `["ssh", "-o", "BatchMode=yes", "<host>"]` (what `profile init --discover <host>` drafts) |
| a container on that host | node `exec = ["docker", "exec", "-i", "<container>"]` |
| a site's own launcher | whatever argv reaches the namespace, e.g. `["kubectl", "exec", "-i", "<pod>", "--"]` |

An argument a remote shell would split or expand is refused
(`atomprof.exec_argv`): such data goes on stdin. Without a shared file
system (`[run] shared_fs = false`), the agent's own file is written first
with `python3 -I -` through the prefix, and at the end the agent's `pack`
streams each node's subtree back as a tar on stdout.

## 3. The hook env

`$SP profile env --node <node> --spans-root <dir>` prints the env for
servers the user starts (attach mode):

```
export PYTHONPATH=<skill-dir>/runtime${PYTHONPATH:+:$PYTHONPATH}
export ATOM_SYSPROF_SPANS=1 ATOM_SYSPROF_SPANS_DIR=<dir>/<node>   # stable across runs, not per run
# optional: export ATOM_SYSPROF_ROLES=pp_head_engine,pp_stage_engine,model_worker,kv_sender,engine
# recommended: export ATOM_ENABLE_METRICS_DEVICE_TIMER=1 OFFLOAD_PROFILE=1
# AIPerf run by the user (observe mode): export AIPERF_SERVER_METRICS_COLLECTION_INTERVAL=10
# in a container: -v <dir>:<dir> -v <run-root>:<run-root> --cap-add SYS_PTRACE
# recording stops only by relaunching without these: drains have no size cap and no runtime off switch
```

The hook (`runtime/sitecustomize.py`) is read once, at interpreter start;
every process of the server inherits it through spawn. It drops
`<skill-dir>/src` (SKILL.md's Setup PYTHONPATH) from the server's path, whose
empty `atom` package would hide ATOM's; `$SP` (`python -m atom.sysprof`) keeps
it, so one shell can hold both. Launch mode adds the
same env itself, with `ATOM_SYSPROF_SPANS_DIR=<run>/sysprof/<node>/spans`
and the run marker `ATOM_SYSPROF_RUN=<run id>`. More knobs, read by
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
read `OFFLOAD_PROFILE off`. `profile plan` lists both for attach and
launch mode.

## 4. The run directory

```
<run>/                          atomprof_runs/sysprof-<UTC %Y%m%dT%H%M%SZ>/
  spec.toml                     the spec, env values redacted
  run.json                      manifest (atom.sysprof.run/1): mode, hosts and clocks, nodes and tags, servers,
                                gate, intrusions, observers, teardown, status
  sweep.json  sweep.md          the points in order, the stop rule and reason, the throughput source, the best point
  findings.md                   prose and the handoff block (layer sysprof); tools/accept.py sysprof checks it
  driver.log  state.json        the harness's log and heartbeat
  runtime/                      the frozen copy of <skill-dir>/runtime this run used
  hosts/<host>.json             kernel, Python, CPUs, NUMA free memory, clock offsets
  launch/<name>.json            per server, router, service: full argv, filtered and redacted environ (with TZ),
                                pid, pgid, start ticks, GPUs, spans dir, log locator and log clock, atom-root
  logs/<server>.log             launch mode: each server's stdout and stderr
  sysprof/<node>/               the collector's dir: procs.jsonl, samples/, threads/, proc/, collector.json,
                                spans/ in launch mode (attach: the servers' own spans dir, named in run.json)
  telemetry/<kind>-<host>.csv   node sampler: gpu, gpuclk, gpumap, kfd, kfdvram, nic, mem, vm, sched, procinfo;
                                sampler-<host>.json
  telemetry/scrape.jsonl.gz     the scraper's records; targets.json maps targets to nodes and the keep-list
  points/<P>/                   sysprof-point.json, aiperf/ (AIPerf's artifact dir, untouched),
                                aiperf.console.log, logs/<server>.log (each server's log over the point)
  inputs/atom/interactivity.py  ATOM's .github/scripts/atomesh/interactivity.py from the servers' own tree
  artifacts/<P>/                run.pftrace.gz, card.md, verdict.md, verdict.json, export.log, analysis.json
```

`sysprof-point.json` (`atom.sysprof.point/1`): the window (first request
start to last request end of the successful profiling records), the AIPerf
phase ranges, the concurrency, completed and failed requests, cancelled
ones (from AIPerf's phase-complete log line only), `tok_s` by ATOM's
`interactivity.agentic_throughput` (InferenceX method) or `null` with
`M-IA`, AIPerf's own `total_token_throughput` beside it (never compared
with the other), `tpot_p90_ms`, TTFT p50 / p90 and requests per second
over the successful records (linear percentiles), the transfer events of
each server's log slice inside the window, the AIPerf argv and exit code,
and the point's status.

## 5. Statuses

An absent input prints one of these, with its cause; the importer writes
each as an `atom.coverage` instant, the card lists them in its last section
("not measured"), and every verdict criterion keeps its row.

| Key | Text |
|---|---|
| M-PR | `not measured: needs <metric> (ROCm/ATOM#4369 (open)); this ATOM build does not export it`; the tracepoints: `not measured: needs atom.utils.tracepoints (ROCm/ATOM#4348 (open)); no tracepoint note in this trace (<causes>)` |
| M-SCR | `not measured: no /metrics scrape of <target> (scraper not run \| target down N of M rounds)` |
| M-NODE | `not recorded: no node sampler on <host>` |
| M-GPU | `not measured: GPUs of <node> not identified (<n> nodes on host <h>; give gpus in the spec)` |
| M-HOOK | `not measured: <server> not launched with the sysprof hook env`; `not measured: <server> launched with the sysprof hook env, but no process of node <n> opened a drain file (...)` |
| M-AUS | `not measured: no stack samples (austin not configured \| failed: <reason>)` |
| M-REC | `not measured: no AIPerf records for point <P>` |
| M-LOG | `not measured: no log for <server> (path not given \| not readable \| stdout is a pipe \| ATOM_LOG_MORE format)` |
| M-DT | `not measured: device timer off on <server> (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)` |
| M-OFF | `not measured: OFFLOAD_PROFILE off on <server>` |
| M-IA | `not measured: interactivity.py not found in <root> (non-checkout install); AIPerf total_token_throughput shown instead` |
| M-CEIL | `not measured: no producer ceiling (no full-feed intervals and no stage fit; give --ceiling or a stage reference)` |
| M-PUB | `not available on the public path: <field> (third-party endpoint: the Mooncake master's /metrics, a default-off scrape target)` |
| M-NA | `not applicable: <reason>` (`no Store in the deployment`, `aggregated server: no P/D hand-off`) |

On the verdict page a criterion reads pass, FAIL, `not judged: <terms> not
measured` (any unmeasured term; never a pass), `not decided` (a value whose
bound straddles the target) or one of the statuses above. Compare prints
`not comparable: <series> absent on A|B` for an engine row one trace lacks.
Kernel-level parts read `out of scope (kernel level)`. A run's analysis
reads `ok`, `failed: <step> exit <n>` or `not run: <why>`.

## 6. What each analysis needs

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
| span ledger, hot functions, GIL, off-CPU, GC pauses from spans (`atom.spans`, `atom.cpuprof`, `atom.gc`) | yes (stacks need austin: else M-AUS) | | engine GC pause histogram (else M-PR) |
| node: GPU busy, clocks and power, KFD evictions, NIC, memory (`atom.gpu`, `atom.health`) | yes (node sampler; else M-NODE) | | |
| client: TTFT, requests, errors, sessions (`atom.sessions`, card run rows) | yes (AIPerf records; else M-REC) | | |
| router and client health per second (`atom.router`) | yes (router log, router `/metrics`, AIPerf log) | | |
| decode views D1-D7 (`atom.decode_bins`, decode node speed) | yes: decode steps from `atom:decode_batch_size_count{dp_rank="0"}`, labelled a stand-in for `atom:forward_steps_total`; forward, padding and gap need the device timer (M-DT) | | |
| PP head replay (`atom.headreplay`), stage host split (`atom.stages` split) | yes (spans) | | |
| producer P1-P4, P6, the P7 ratio, the producer ceiling, capacity ledger, stage fit, stage pacing | the device timer's busy share per stage (`atom:gpu_forward_seconds`, tp_rank 0), labelled `F includes upstream wait`: an upper bound of F, R not measured; P1 and P4 fail only below their floor; P2, P6, S2, S5, S10, S11 not judged; no ceiling or capacity ledger from it; without the timer M-PR (`atom:pp_stage_*`) | | yes |
| P/D send S4 (`atom.pdsend`) | pool use and queue vs send from a send subprocess's spans; the runner's sends (ATOM's default) have no queue span: `not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds` | exact queue and write per send (in the runner too; S4 reads stages with >= 20 paired sends) | phase quantiles |
| hand-off hold (`atom.hold`) | Little on the `requests_deferred_free` gauge; steps from spans | keyed write -> release pairs; the pd-send part per send | leg request-seconds |
| admission gates S5, S10, S11, P4 segments, card admission rows | no: `gate unmeasured`, M-PR | | yes |
| collapse detector (`atom.agentx`) | its main-series signals; the queue and gate signals read not measured | | queue and gate signals |
| per-request TTFT chain, decode prefix hit per request, PP pass (`atom.tp`) | no: M-PR (`tracepoints`) | yes | |
| Store load (`atom.storeload`) | with `OFFLOAD_PROFILE=1` (else M-OFF); the per-request part is not measured: no dispatch / first-get pair in ATOM main or either PR | | |
| Store usable capacity V3, stranded puts V4 | the plan from ATOM's launcher log; usable and puts are M-PUB unless `[record] mooncake = true` | | |
| compare engine rows | rows of the series both traces have; else `not comparable` | | |

## 7. Cost

| Part | Where, how | Rate | Cost | Read it in |
|---|---|---|---|---|
| hook | every armed server process, local `sys.monitoring` events | once per pass, step, RPC, request or send, never per token | about 1.3 us a span on a VM (+2.3 us with thread CPU), about half on bare metal; an argument capture 1.2-2.5 us | the spans per unit of work per role: `runtime/atom_sysprof_catalog.py`; lost records: the card |
| collector | each node's pid namespace, SCHED_IDLE, nice 19 | /proc every 1 s | its own CPU share | `sysprof/<node>/collector.json` (`self_cpu_core_pct`) |
| austin (optional) | started by the collector per armed process, ptrace permission | the `rates`, per role | its CPU, separately | `collector.json` (`austin_cpu_s`, `tap_cpu_s`) |
| node sampler, gpuclk | each host outside containers, nice 19, an ordinary user | 1 s | CPU per tick, max RSS | `telemetry/sampler-<host>.json`, `gpuclk-<host>.log` |
| scraper | the load node, SCHED_IDLE, nice 19, HTTP GET only | every 10 s per target | one `/metrics` render per target per round | `telemetry/targets.json`, error records |
| AIPerf | the load node | the load itself | its server-metrics polling at 10 s instead of 0.333 s, so it does not compete with streaming on the API server | `points/<P>/aiperf/` |
| analysis | the analysis host, `systemd-run --user --scope -p MemoryMax=8G` | after the teardown | minutes and GB per point (a 120 s detail cut: about 4-5 min at 8 cores) | `artifacts/<P>/analysis.json` (seconds per step) |

## 8. Analysis commands

`profile analyze <run>` runs these per point (the verdict with the trace as
its own `--spans`: an export's first cut is its window); run them by hand for
other cuts or traces.

```
$SP export-run <run> --point <P> -o run.pftrace.gz [--cut A:B ...]   # one trace, every node (pids namespaced)
$SP export-run <run> --window-from <epoch> --window-to <epoch> --pad 5 --no-aggregate -o detail.pftrace.gz
$SP card <trace> [--json]                                            # the bottleneck card
$SP query <trace> --include atom.<module> "<SQL>" [--json]
$SP serve <trace> [--port 9001]                                      # trace_processor RPC for the Perfetto UI
$SP verdict <trace> -o <dir> [--spans <detail trace>] [--register <levers.md>] \
    [--stage-ref <ref.json>] [--decode-ref <ref.json>] [--ceiling <tok/s>] [--held-ok <share>]
$SP compare A.pftrace B.pftrace [--stage-ref ref.json --decode-ref ref.json]
$SP capacity <trace> [--run <run dir>] [--json out.json] [--md out.md] [--hop-us X]
$SP sessions <trace> [<trace B>] [--records profile_export.jsonl] [--json]
$SP storeload <run dir> --point <P> [--skip-s S] [--json]
$SP pointsum <run dir> --point <P> [--write] [--json]                # sysprof-point.json again
```

`--cut A:B` (seconds after the window start, repeatable) keeps those parts
in detail (spans, samples, thread CPU) and the whole window as per-second
aggregates. A trace takes its name only when complete: an export that lost
data exits non-zero and leaves `<out>.partial`; a number from a trace whose
export log lists problems is not a result.

## 9. Reading a trace

- Agents: `$SP card <trace>`, each row with its number and a note, then
  `$SP query` on the modules. People: open the `.pftrace.gz` at
  <https://ui.perfetto.dev> (the file stays in the browser). Process names
  are `<node> · <role>` (a node that runs several servers keys each one's
  decode engine metrics and launch facts `<node>/<server>`; its GPU busy
  share reads not measured, the GPUs being the node's); each span carries
  `cpu_ms` / `offcpu_ms`; a thread's
  `Callstacks` track gives a flame graph for any range; `<off-CPU>` and
  `<GC>` leaves mark waits and GC.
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
  `atom.tp` (the engine's tracepoints, ROCm/ATOM#4348: per-request TTFT
  chain, exact send queue / write, PP pass), `atom.capacity`, `atom.sessions`,
  `atom.storeload`, `atom.hold`, `atom.headreplay`.
- The card's `span targets (hook)` rows: a target in a module the process
  never imported is a path the deployment did not run (expected); one absent
  from an imported module means the catalog does not match the build, and
  its time stays in the parent span. Check the catalog against a server's
  tree without importing it: `python3 -m atom.sysprof.attach.check
  <atom-root>` (it resolves on ROCm/ATOM main; another build's targets go in
  `ATOM_SYSPROF_SPANS_EXTRA`).
- TTFT reads the successful requests (a failed one carries `error = 1`),
  with linear percentiles.

## 10. Compare

`compare` joins every metric on (metric, scope), prints what moved past a
noise band, the node behind each role, and one verdict line that separates
a node change, a concurrency change, a load composition change and a real
gain or regression. The engine rows come from each trace's engine tracks;
a row whose series one trace lacks reads `not comparable: <series> absent
on A`, not a change. The config change is each server's launch argv and
filtered env (`atom.launch`; `ATOM_SYSPROF_*` keys are instrumentation
only); a server without a launch snapshot leaves the config not read.
When the two runs send P->D differently (a send process vs a runner's send
workers: `ATOM_PD_SEND_PROCESS` from the prefill's launch env, else the
spans), their pd-send queue / lookup / write rows read `not comparable: send
modes differ (...)`: the phases are not the same work across send modes.
`--stage-ref` / `--decode-ref` take references built from earlier traces
(`python -m atom.sysprof.stagefit fit OUT.json TRACE ...`,
`decode_index.build_reference`) for the noise bands.

## 11. Point analyses

- **Capacity ledger** (`atom.capacity`): how far the point is from being
  bound by GPU compute alone. Per PP stage the pass time t = a + b x new
  tokens + c x context, fitted on the 10 s engine metrics with the
  producer's per-pass log (passes in FIFO order; the 30 s interval fit
  without the log), with R2, standard errors, a split-half check and its
  validity range; a stage under R2 0.8 is a poor fit and nothing is derived
  from it. Ceilings in new tok/s: A (the binding stage at F = 1 at the
  window's pass mix; measured / A is its F), C (full steps at F = 1, the
  slowest stage), B1 (A x the F the stage reaches when fed), B2 (a pipeline
  model fed the window's passes back to back; a PP hop's transfer only with
  `--hop-us`, else an upper bound). Then the binding stage's wall, the
  closed loop (time out of service Z, the bound with the producer queue
  gone, the knee N* and whether a higher concurrency can still help), and,
  when the Store came up below its plan, the free memory and page cache per
  NUMA node before it started.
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
  request-seconds by leg per finished request (the primary one; ROCm/ATOM#4369)
  and Little on the `requests_deferred_free` gauge, which reads high because
  the gauge is read right after a pass's collect added its finished requests
  (the phase check measures it). With spans, its steps: write request ->
  release, release -> report, report -> applied at the head, read on
  whichever process runs the sends (a send subprocess, or the runner); write
  request -> send done per send on every node that sends, its queue from the
  listener spans or the ROCm/ATOM#4348 tracepoints (in the runner only
  those). Write request
  -> release pairs each request's first write request with its last release
  by the transfer key the hook records on both, measured when the fully
  keyed requests hold at least 90% of the window's write request and
  release spans (the coverage is printed), else not measured (the rest of
  the hold is then shown as A + C, never as A). The report path is read from
  the push spans (`pd.report.push`); with stack samples its line also says
  on which send processes the push call shows ("push seen in stacks on stage
  N (k samples)"), evidence beside the spans, not the path.
- **PP head** (`atom.headreplay`, spans): the stage-0 GPU timeline replayed
  per forward; each gap split by who held the next launch, giving the head's
  share of the stage-0 wall: measured on the gaps an exact anchor pinned, an
  upper bound on all of them (a gap capped by an upper-bound anchor is not
  measured); judged only when enough gaps have an exact anchor, the replay
  hits its anchors within the 5 ms gap threshold and its idle correlates
  with the engine's (else not judged, with the reason); its carry to every
  stage (an estimate; the verdict reads its own binding stage's); GIL
  overlap of the head's threads from stack samples; block accounting per
  pass by caller over the full window. Over a detail cut the share is that
  cut's.

## 12. The verdict

`verdict.md` / `verdict.json`: the limiting role (producer, decode or the
P->D hand-off), every criterion (producer P*, decode D*, system S*,
validity V*) with its value, target, status and an estimated tok/s gain,
failing criteria ranked by gain, and the TTFT split. Each criterion's
group, role, inputs, flags, lever and gain model are one row of
`hostview/criteria.py: CRITERIA`, in the page's order.

- **Producer ceiling.** Read from the run unless `--ceiling` is given: the
  capacity ledger's C when every stage's pass-time fit is good, else its
  full-feed rate at F = 1; the page prints both and which one it used, and
  appends the capacity ledger. A run with neither has no ceiling: the
  ceiling, the producer's spare and the tok/s losses read M-CEIL. A loss row
  never goes negative: a part computed above the ceiling shows 0 with a note.
- **Launch facts.** Seats (`max_num_seqs`), CUDA-graph sizes and the
  producer's token budget come from each server's launch argv (the
  `atom.launch` instant), then the defaults `atom-root` read from the
  servers' own tree, then the fallback summary of ATOM main f8b83d0805
  (SKILL.md). The page names the source of each. As ATOM does at run time,
  sizes above the schedulable batch are dropped, `--enable-tbo all` makes the
  seats and every size above 2 even, and `--enforce-eager` pads nothing.
- **Producer.** Without ROCm/ATOM#4369's pp-stage series the producer is
  read from the device timer's busy share per stage
  (`atom:gpu_forward_seconds`, tp_rank 0), labelled `F includes upstream
  wait`: an upper bound of F with R not measured, so a stage below a floor
  still fails (P1, P4), while F differences and the R-based rows (P2, P6,
  S2, S5, S10, S11) are not judged and no full-feed ceiling is taken from
  it. P3 (partial-step fixed cost) uses the run's own fitted
  per-pass cost when that fit is good; P8 (avoidable prefill) pairs turns by
  session instance and says which source it read. With `--spans`, P5 / P9
  judge host pacing and GC, and P10-P12 the PP head (holding the stage-0
  GPU, GIL contention, block accounting; causes inside P4 / the gates, not
  added to them).
- **Decode.** D6 (node speed) compares each decode's step time at matched
  batch N with the run's other decodes (8-row N cells, the median of at
  least two peers, moved along the slope inside each node); a second pass
  leaves out the peers the first read slow, and a node left with fewer than
  two peers keeps a first failure, else is not judged ("a peer is slow").
  With `--decode-ref`, D6 also compares against the reference, only when its
  recorded decode config (model, compilation level, CUDA-graph mode and
  sizes or eager, quantization, speculative method and tokens per step,
  forced acceptance length, block size, TP / DCP, KV and index cache dtypes)
  equals the run's; else "not judged: reference config differs (...)". Only
  a D6 failure against the peers lets a decode tier under 0.6 of its seats be
  the limiting role. D4 (host gap) with decode spans in `--spans`: per step
  the EngineCore's step wall, the TP workers' wait for the GPU and for the
  next step, and the EngineCore's own host phases; the criterion is the
  workers' wait for the next step, at most 1% of the step; its gain is
  capped by the engine's non-forward gap. Without decode spans D4 is the
  non-forward gap, not split. D7's held threshold is 0.73, a labelled
  default calibrated on one workload, not derived; `--held-ok` overrides it.
- **Hand-off.** It is the limiting role only when finished requests hold
  over a quarter of the producer's KV pool while its kv gate is closed (that
  gate dominant at least a quarter of the window), or a decode parks over 5%
  of its resident seats on P->D loads. Requests parked on a Store load are
  their own criterion (S10); the hand-off's part of the kv gate is S11. The
  floor (P4) and each gate's loss below it (S5, S10, S11) are counted once.
  An aggregated deployment (nodes `S<i>`) is judged on its decode views; the
  P/D rows (S3, S4, the TTFT split) read `not applicable`. S4's queue vs
  write reads the engine's pd-send phases, else the tracepoints' exact sends
  (ROCm/ATOM#4348; stages with at least 20 paired sends), else the spans'
  send summary (`atom_pd_send_summary`, a send process's sends), and names
  the source it used, or each source's cause when none had it.
- **Validity.** A point whose GPU queues the KFD driver evicted for more than
  1% of the window is INVALID (V1). V2 marks device time that is not compute.
  V3 (usable Store below 0.95 of the plan) and V4 (stranded Store objects)
  mark a confound, never a lever; without a Store they read
  `not applicable`, and the Store's usable capacity and puts are M-PUB. S4
  shows GB per request but never judges it against a model size.
- **Estimates.** An item estimated (E) ranks at half its gain. `--register`
  maps failing criteria to the rows of a Markdown register of levers. Each
  page records the verdict version and a digest of the package source.

## 13. Recording without the harness

Arm the servers with the env of section 3. Then, per node, inside the
server's namespace, for the measured window:

```
python3 -I <skill-dir>/runtime/atom_sysprof_collector.py --out <run>/sysprof/<node> \
    --spans-dir <spans dir> [--austin <austin> --tap <skill-dir>/runtime/austin_tap.py] \
    [--rates model_worker=50,...] --stop-file <path>
```

and on each host `python3 -I <skill-dir>/runtime/atom_sysprof_node.py --out
<run>/telemetry --stop-file <path>`, on the load node
`python3 -I <skill-dir>/runtime/atom_sysprof_metrics.py --out
<run>/telemetry/scrape.jsonl --stop-file <path> --target <name>=<url> ...`.
The collector samples only processes whose drain file proves they are
armed. Check a recording: every armed process has a drain file, `records
lost` is 0, and the card's span-target rows show none absent from the
build and none refused. `export-run <run dir> --window-from ... --window-to
...` reads such a directory.

## 14. Site overlay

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

The overlay is checked once a process: `logs.json` parses, every value has
the type its module reads, each pattern compiles with the named groups its
slot needs; `patterns.sql` loads in a throwaway trace processor on an empty
trace, gives the columns module, kind, pattern, and the modules that read
it load with it. A bad part is dropped as if unset, with a warning on
stderr and in the page, card or import sources; no command fails on a bad
overlay. Without an overlay the slots read not measured, with the reason
(`not measured: no overlay on this engine build`; ATOM main's own names are
still matched).
