# Design: layered performance profiling skills for ROCm/ATOM

This document designs the plugin that [#1](https://github.com/jgong5/atom_profiling_skills/issues/1)
specifies: three Claude Code skills that profile ATOM at the serving (L1),
forward-step (L2) and kernel-pipeline (L3) layers, their shared conventions,
their scripts, and the acceptance checker. The requirement, its goals and its
acceptance items A1-A7 live in #1 and are not restated here. Its extension to
a 1P1D deployment with simulated hosts, acceptance items B1-B5, lives in
[#44](https://github.com/jgong5/atom_profiling_skills/issues/44). A fourth
skill, an HTML overview across the layers' runs, and the change of #1's A1
to four skills live in
[#61](https://github.com/jgong5/atom_profiling_skills/issues/61), acceptance
items A1-A4 there, written #61 A1 and so on below. The system profile's
move into L1 as its host view lives in
[#83](https://github.com/jgong5/atom_profiling_skills/issues/83) and is
designed in its own section, L1 host view, near the end. KTRACE as an
optional L3 tool for every FlyDSL kernel ATOM runs lives in
[#205](https://github.com/jgong5/atom_profiling_skills/issues/205) and is
designed in the last section, L3 KTRACE. The principles
in force are the agent-team default list plus [principles.md](principles.md).

Code facts below were checked at ATOM `adc8f9d8e4` (`/workspace/ATOM`, what
`import atom` loads), FlyDSL `61acf05` (`/workspace/dsl_study/FlyDSL`) and
ROCm 7.2.4 in the `gpu_docker` container on node-39 (8x MI308X, gfx942).
"Measured" marks a probe run on that machine while writing this design.

## Scenarios

### S1. L1 explains where serving time goes (Goal 2, A3)

```mermaid
flowchart TD
  U[user or task names the deployment and inputs] --> F[fetch: local copy or rsync host:path into inputs/]
  F --> P{Prometheus source}
  P -->|collector output| R[report-data.json]
  P -->|running Prometheus URL| E[ATOM export_report.py --save-data] --> R
  P -->|neither| C[ask, then ATOM collect_metrics.py -- sleep N] --> R
  F --> A[AIPerf profile_export.jsonl]
  A --> T[l1_timeline.py: ATOM build_trace, shift to epoch us, add counter tracks]
  R --> T
  T --> TL[artifacts/l1_timeline.json.gz]
  R --> B[TTFT split, ITL vs batch, forward verdict, anomaly windows]
  F --> K[clock_offset per host]
  B --> FD[findings.md with l1 JSON block and L2 handoff]
  K --> FD
  TL --> FD
  FD --> ACC[tools/accept.py l1 run_dir]
```

L1 never opens a profiler window; its `intrusions` list stays empty unless the
fallback collection ran, which scrapes `/metrics` only and opens no profiler
window. Amended for the L1 host view: the fallback collection is the host
view's recording (H1, D71), and a past run takes H3.

### S2. L2 breaks down one forward step (Goal 3, A4)

```mermaid
flowchart TD
  H[L1 handoff or user instruction: instance, regime, baseline] --> X{user names existing traces?}
  X -->|yes, local or host:path as S6| EX[newest trace per rank dir into inputs/, window and polluted interval null]
  EX --> S
  X -->|no| Q{task authorises a window?}
  Q -->|no| ASK[ask the user] --> W
  Q -->|yes| W[l2_window.py: POST /start_profile, 3-5 s, POST /stop_profile]
  W --> WJ[artifacts/l2_window.json: times, polluted interval, each engine core's rank 0 trace_dir]
  WJ --> RD[rank directories from the server's TP, DP and PP]
  RD --> WT[wait until each holds a new finished trace]
  WT --> G[gather each rank's new trace into inputs/]
  G --> S[l2_steps.py: rank x step table over all ranks]
  S --> RR{straggler?}
  RR -->|no| B0[breakdown of rank 0]
  RR -->|yes| B1[breakdown of straggler and one normal rank]
  B0 --> V[kernel vs between-kernels verdict, L3 handoff with derived shapes]
  B1 --> V
  V --> FD[findings.md with l2 JSON block]
  FD --> ACC[tools/accept.py l2 run_dir]
```

### S3. L3 in-situ: ATT and PMC on a one-step engine run (Goal 4, A5)

```mermaid
flowchart TD
  H[L2 handoff: kernel, grid, shapes, TP, step label, server env] --> MA[l3_one_step.py maps the step label to token-id prompts, summing to its tok for a prefill, corpus text for a decode, and the output length]
  MA --> D{ATT decoder present?}
  D -->|no| ASK[ask, then download 0.1.6 into /workspace/.cache] --> GP
  D -->|yes| GP{TP idle GPUs in rocm-smi?}
  GP -->|no| STOP[stop and ask the user]
  GP -->|yes, g0 is rank 0| CNT[counting run: rocprofv3 --kernel-trace only, same tree and env]
  CNT --> N[in the step L3 reads on rank 0: a null grid and block from the launch with the most time; N = index of the last dispatch with the name, grid and block, within its kernel_id]
  N --> RUN[whole tree: rocprofv3 --kernel-trace --att --att-gpu-index g0 --pmc --kernel-iteration-range N, kernel regex, -o run_%pid%, shutdown timeout 600 s, -- l3_one_step.py with the server's env]
  RUN --> TO{exit 0 within 900 s, rank 0 CSV written?}
  TO -->|no, first time| RUN
  TO -->|no, again| FAIL[stop: findings name the failed runs and their logs]
  TO -->|yes| O[artifacts/rocprof: rank 0 stats CSVs and ui_output dirs, one rocpd db per process]
  O --> PK[pick rank 0's traced dispatch with the handoff's name, grid and block]
  PK --> AS[l3_att_summary.py: hotspots and stall classes]
  O --> CC[consistency with L2: name, grid, untraced median in band]
  PK --> PM[counters from rocpd pmc_events]
  AS --> VD[bottleneck verdict with evidence, directions]
  CC --> VD
  PM --> VD
  VD --> FD[findings.md with l3 JSON block and viewers]
  FD --> ACC[tools/accept.py l3 run_dir]
```

### S4. L3 auxiliary: standalone FlyDSL repro with KTRACE (A6)

Superseded for KTRACE by L3 KTRACE (#205), scenarios T1-T5; the snapshot
and routing steps below stay.

```mermaid
flowchart TD
  I[user instruction or L2 handoff naming a kernel] --> RT[routing table in SKILL.md: family and repro entry]
  RT --> FL{FlyDSL kernel?}
  FL -->|no| REP[aiter op_tests or torch script repro, no KTRACE]
  FL -->|yes| SN[git archive FlyDSL HEAD into inputs/flydsl_src]
  SN --> AN[add coarse ktrace.range phases to the kernel copy]
  AN --> RUNK[run routed test with checkout build on PYTHONPATH, KTRACE env, one GPU]
  RUNK --> PF[artifacts/*.pftrace.gz and summary]
  REP --> FD[findings.md venue standalone]
  PF --> FD
  FD --> ACC[tools/accept.py l3 run_dir_aux]
```

### S5. Mono timeline conversion and L3 in-service (Goal 4, A7, backlog #4)

```mermaid
flowchart TD
  SV[server already runs with ATOM_MONO_TIMELINE and --enforce-eager] --> PT[prefix_rRANK_sS_I.pt files]
  OS[or an in-situ run L3 launches with those flags] --> PT
  PT --> MC[l3_mono_timeline.py with point names from the kernel source]
  MC --> J[artifacts/l3_mono_*.json.gz: pid per rank and layer, tid per CTA]
  J --> PU[Perfetto UI]
  J --> FD[findings: per-CTA phases, wait phases]
  MC -.-> TS[pytest -k mono on a synthetic tensor]
```

A server already under rocprofv3 ATT and PMC:

```mermaid
flowchart TD
  E[server_env holds ROCPROF_ADVANCED_THREAD_TRACE and ROCPROF_COUNTERS] --> R[resolve a relative ROCPROF_OUTPUT_PATH against /proc/server_pid/cwd] --> X[ask the user to stop the server, L3 never stops it]
  X --> O[after exit: that directory holds rank 0 stats CSVs and one rocpd db per process]
  O --> PK{rank 0 traced a dispatch with the handoff's name, grid and block?}
  PK -->|no| IS[findings: which dispatches were traced, run in situ, S3]
  PK -->|yes| AS[l3_att_summary.py: hotspots, counters, consistency]
  AS --> FD2[findings.md with l3 JSON block, venue in_service]
  FD2 --> ACC[tools/accept.py l3 run_dir]
```

### S6. Offline and remote inputs (Goal 2, backlog #3)

```mermaid
flowchart LR
  IN[host:path inputs] --> SSH{ssh BatchMode works?}
  SSH -->|yes| RS[rsync into inputs/host/] --> CO[clock_offset host: one ssh session, 10 stamps, min RTT midpoint]
  SSH -->|no| LIST[stop and list scp commands for a human]
  CO --> WARN{offset + uncertainty > 1 ms?}
  WARN -->|yes| FW[warning in findings]
  WARN -->|no| OK[recorded in clock_offsets]
```

L1 and L2 run unchanged on fetched files; nothing is launched.

### S7. Plugin and tests (A1, A2, B5, #61 A1, #61 A2)

```mermaid
flowchart LR
  M[.claude-plugin/marketplace.json: plugin atom-profiling, four skills] --> V[claude plugin validate . on the host]
  V --> I[throwaway CLAUDE_CONFIG_DIR: marketplace add, install, plugin details lists four skills]
  T[tests/ synthetic fixtures, ATOM helpers loaded from ATOM_ROOT] --> PY[python3 -m pytest tests -q in the container]
```

### S8. The acceptor launches 1P1D and serves the A3 load (#44 B1)

```mermaid
flowchart TD
  SH[setup_sim_hosts.sh --container, once per container start] --> G
  G[rocm-smi: 4 idle GPUs] --> P[prefill server, TP2, kv_producer, D35]
  G --> D[decode server, TP2, kv_consumer, D35]
  P --> H{both answer /health?}
  D --> H
  H -->|yes| CE[cat each server's /proc cmdline and environ into its log dir, owned by the alias user, mode 0600]
  CE --> R[atomesh 0.2.0 launch --pd-disaggregation]
  R --> C[collect_metrics.py --prefill --decode --mesh -- A3 aiperf command]
  C --> O[run dir: aiperf/ with logs/aiperf.log, metrics/report-data.json]
  P -.-> PL[prefill-node: log and profiler dirs]
  D -.-> DL[decode-node: log and profiler dirs]
  O --> L1[S9: L1 findings report KV transfer failures, cancellations, empty replies]
```

The servers' log and profiler directories live under
`/workspace/.cache/atom-profiling/pd-sim/<role>/`; the skills reach them only
as `prefill-node:` and `decode-node:` paths, which are host paths
(`/md1/users/jgong5/.cache/...`). Expect mean TTFT of 1.5-20 s: decode's
Mooncake TCP io thread sets the KV transfer time
([#49](https://github.com/jgong5/atom_profiling_skills/issues/49)), and a run
either drains its KV queue after the ramp or does not.

### S9. L1 on the 1P1D deployment across hosts (#44 B1, B2)

```mermaid
flowchart TD
  U[acceptor names instances and hosts: prefill-node, decode-node] --> F[fetch: aiperf dir and report-data local, decode-node:log/server.log]
  F --> K[clock_offset: this host 0, prefill-node, decode-node]
  F --> T[l1_timeline.py --decode-log --aiperf-log]
  K --> T
  T --> S[TTFT split, relay path: routing = mesh - prefill - decode TTFT, KV wait, first decode]
  T --> X[e2e.failures: kv_transfer, cancelled, empty_replies]
  T --> PI[per_instance: prefill and decode]
  S --> FD[findings.md: l1 block, l2_handoff.host decode-node]
  X --> FD
  PI --> FD
  K --> FD
  FD --> ACC[tools/accept.py l1 run_dir]
```

### S10. L2 opens a window on a remote instance (#44 B3, #37)

```mermaid
flowchart TD
  H[instance URL, ssh host, profiler dir on that host, cmdline and environ as host:path] --> F[fetch cmdline and environ into inputs/host/]
  F --> A[TP, DP, PP from cmdline; timeout and server_env from environ]
  A --> O[clock_offset host]
  O --> W[POST /start_profile, 4 s, POST /stop_profile]
  W --> P[one ssh find per poll: new finished trace per rank dir, mtime against start + offset]
  P --> G[fetch each rank's trace, move into inputs/host/rank_dir/]
  G --> S[l2_steps.py as S2]
  S --> Q{steps of the instance's kind?}
  Q -->|no, KV backpressure| AG[findings say so; B3 repeats in a new run dir]
  Q -->|yes| FD[findings.md: capture.host, L3 handoff]
  FD --> ACC[tools/accept.py l2 run_dir]
```

Once per instance, decode first, each window during its own A3 run after the
60 s ramp.

### S11. Two clocks merged onto one timeline (#44 B4)

```mermaid
flowchart LR
  FS[atomprof.SSH points at a fake ssh adding a known offset to each stamp] --> CO[clock_offset: offset within 1 ms of the injected one, warning above 1 ms]
  CO --> L[l1_timeline.py --aiperf-offset-us: AIPerf spans moved onto this host's clock]
  L --> CHK[each span within 1 ms of its true epoch time]
  CHK --> PY[python3 -m pytest tests -q -k skew]
```

### S12. One page over L1, L2 and L3 of one analysis (#61 Goals 1-5, A3)

```mermaid
flowchart TD
  U[user asks for an overview of L1, L2, L3 in Chinese] --> C{runs from this session?}
  C -->|yes| R[those run dirs]
  C -->|no| L[list newest atomprof_runs/layer-* per named layer, or the dirs the user names] --> OK[user confirms] --> R
  R --> G[overview.py --lang zh --out atomprof_runs/overview-stamp run dirs]
  G --> B[per run: findings_block, prose before the block]
  B --> RD[L1: inputs/report-data.json]
  B --> SA[same-analysis: L2 baseline equals L1 baseline; L3 l2_findings.md equals L2 findings.md]
  RD --> P[overview.html: summary, one section per run, charts as inline SVG, prose folded, relative viewer links]
  SA --> P
  B --> P
  G --> J[inputs.json: lang, runs relative to the overview dir]
  P --> ACC[tools/accept.py overview dir: exit 0, result one]
  J --> ACC
```

### S13. A disaggregated deployment with one L2 window per instance (#61 A4)

```mermaid
flowchart TD
  U[user asks in English for L1 and L2 of 44acc] --> R[44acc/l1, 44acc/l2-decode.1, 44acc/l2-prefill.1]
  R --> G[overview.py --lang en]
  G --> D[decode L2: l1_baseline_forward_ms 11.07 equals L1 baseline: match]
  G --> PF[prefill L2: l1_baseline_forward_ms null: not checked]
  D --> RES[result partial, both pairs listed]
  PF --> RES
  G --> TS[L1 time series with PD panels: KV wait, decode waiting_kv, mesh TTFT; anomaly windows shaded]
  RES --> P[overview.html: one L1 section, two L2 sections]
  TS --> P
  P --> ACC[tools/accept.py overview dir: exit 0]
```

### S14. Runs that may not belong together (#61 Goal 3, A2)

```mermaid
flowchart LR
  L1[L1 run: baseline 20.9] --> CMP{L2 capture.l1_baseline_forward_ms}
  L2[L2 run of another L1 run: baseline 11.1] --> CMP
  CMP -->|differs| MM[pair mismatch]
  MM --> TOP[summary: may not be one analysis, naming the pair and both values]
  TOP --> T[pytest: data-result mismatch]
```

### S15. Users learn the overview exists (#61 Goal 6)

```mermaid
flowchart LR
  A[a layer skill's last step: accept.py passed] --> N{two or more layers run in this session?}
  N -->|yes| H[tell the user atom-profiling-overview can put them on one page]
  N -->|no| E[report as before]
  Q[user asks for an overview, summary page, 总览, 汇总] --> DESC[the overview skill's description matches] --> S12[S12]
```

## Decisions

Each names its basis (`code:`, `reference:`, `principle:`, or `measured`)
and its strongest rejected alternative.

### Layout

**D1. Plugin and marketplace.** One `.claude-plugin/marketplace.json`, one
plugin `atom-profiling` with `source: "./"` and a `skills` list of
`./skills/l1-serving`, `./skills/l2-forward-step`, `./skills/l3-kernel-pipeline`
and, since #61, `./skills/overview`;
no `plugin.json`. Skill names: `atom-serving-profile`, `atom-step-profile`,
`atom-kernel-pipeline`, `atom-profiling-overview`. Basis: reference: jgong5/skills
`.claude-plugin/marketplace.json` serves its plugins this way. Rejected: a
`plugins/atom-profiling/.claude-plugin/plugin.json` subtree, one more manifest
and path level for one plugin.

**D2. Shared conventions document.** `shared/conventions.md`, read by each
SKILL.md as `<skill-dir>/../../shared/conventions.md`. With `source: "./"` the
whole repository is installed, so the relative path holds in the plugin cache.
Basis: reference: jgong5/skills `skills/agent-team/design.md` reads
`<skill-dir>/../auto-grilling/SKILL.md`. Rejected: a copy per skill, three
copies that drift (principle: Reuse existing code and dependencies first).

**D3. Shared code.** One module `shared/atomprof.py` with `atom_root()`,
`fetch()`, `clock_offset()`, `read_findings()`, `redact_env()` (D21) and
`REQUIRED`, the per-layer handoff keys and types. Skill scripts and
`tools/accept.py` import it by path.
Once built, `REQUIRED` is the source of truth for the keys listed under D6 and
`conventions.md` points to it. Basis: principle: Reuse existing code and
dependencies first; rules.md asks for a fact that must stay in step with code
to live in code. Rejected: a pip-installable package, an install step for one
module.

**D4. Scripts, recipes, tests.** Scripts and a per-format reading recipe
(`recipes.md`) sit in each skill directory; tests in `tests/<skill_dir>/`
with a `conftest.py` that puts the skill directory, and `shared/`, on
`sys.path`. Basis: reference: jgong5/skills keeps `skills/kernel-perf/*.py`
beside its SKILL.md and `tests/kernel_perf/conftest.py` inserts the skill
directory; principle: Follow the project's existing conventions. No native
format is read by two layers, so no recipe is shared. Rejected: a top-level
`scripts/` and `shared/recipes/`, which split a skill's material across trees.

### Conventions

**D5. Run directory.** `<run_dir>` given by the user, else
`./atomprof_runs/<layer>-<UTC %Y%m%dT%H%M%SZ>/`, holding `findings.md`,
`inputs/` (native outputs copied or fetched; remote ones under
`inputs/<host>/`) and `artifacts/` (everything a skill or tool wrote). Paths
in the JSON block are relative to `<run_dir>`; an L1 run with a host view
adds `host/` (D66). Basis: principle: The simplest
solution that meets acceptance; `accept.py` takes one directory. Rejected:
runs under `/tmp`, lost on a shared machine and outside `/workspace`.

**D6. Findings and handoff block.** `findings.md` is Markdown in the user's
language ending in a fenced `json` block, the last one in the file, with
`"layer"` and the keys below; `read_findings()` returns it and checks
`REQUIRED[layer]` by plain Python. Basis: the requirement fixes the format
(Goal 5); code: `import jsonschema` fails in the container. Rejected: JSON
Schema plus `jsonschema`, a new dependency for key and type checks.

| Layer | Required keys (nested keys after the colon) |
|---|---|
| l1 | `inputs`; `e2e`: `ttft_split_ms` (routing, prefill_queue, prefill_forward, kv_transfer_wait, first_decode; null where the topology has none), `itl_vs_batch`, `throughput`, `failures` (kv_transfer, cancelled, empty_replies; D37); `anomalies` (start_us, end_us, role, instance, series, regime); `forward_verdict`: `verdict` inside or outside, `itl_forward_share`, `ttft_forward_share`, `ttft_queue_share`; `clock_offsets` (host, offset_us, uncertainty_us, method); `intrusions`; `timeline`; `l2_handoff`: role, instance, suggested_window_s, step_regime, baseline_forward_ms; `viewers` |
| l2 | `capture`: instance, host (D39), window, polluted_interval, server_profiler_flags, server_pid, server_env, inflation, l1_baseline_forward_ms; `ranks` (rank, trace); `rank_steps` (rank, steps, step_ms, compute_ms, collective_ms, wait_ms, straggler, dummy_share); `breakdown`: rank, categories, top_kernels, overlap_ms, graph_mode, launch_gap_share; `kernel_verdict`; `l3_handoff`: kernel, grid, block, registers, lds_bytes, time_share, shapes, shapes_source, step_regime, tp, dcp, family, server_env; `intrusions`; `viewers` |
| l3 | `run`: venue (in_situ, in_service, standalone), command, tool_flags, arch, consistency, perturbation; `pipeline`: any of att, counters, roofline, mono, ktrace; `verdict`: class, evidence; `directions` (text, confidence); `intrusions`; `viewers` |

`intrusions` records each profiler window, fallback collection, download
and install as `{kind, start_us, end_us, what}`, `kind` one of `window`,
`collection`, `download`, `install` (principle: Ask before touching shared
state).
`viewers` lists `{path, open_with}`. Amended for the L1 host view (D81): `l1`
has an optional `host` key, checked when present.

**D7. ATOM_ROOT.** `Path(importlib.util.find_spec("atom").origin).parents[1]`,
never `/app/ATOM`, no override. Basis: the requirement and the owner fix
"from `import atom`"; code: `find_spec` locates the package without running
`atom/__init__.py`, which imports `atom.plugin.sglang`; in the container
`atom.__file__` is `/workspace/ATOM/atom/__init__.py`. Rejected: an
`ATOM_ROOT` override variable, which no requirement case needs (principle:
No generality for speculative needs). `conventions.md` lists each ATOM file
the skills read, with a one-line fallback summary in case it moves.

**D8. Remote inputs.** `fetch()` runs `rsync -a -e "ssh -o BatchMode=yes"`
into `inputs/<host>/`; a local path is copied; on ssh failure it raises with
one `scp` command per file, which the skill lists for a human. Basis: the
owner fixed rsync over ssh and the human fallback; code: `/usr/bin/rsync` and
`/usr/bin/ssh` exist in the container; `BatchMode=yes` turns a password prompt
into an error instead of a hang. Rejected: paramiko, a new dependency.

Amended for the L1 host view (D59, D65): its remote steps run behind the user's exec
prefixes, `[[host]].exec` then `[[node]].exec` (`exec_prefix`, `exec_argv`,
which the recorder's transport calls), and `exec_prefix` falls back to `SSH` to the host when the user gives none,
so ssh in batch mode stays the default. `exec_argv` refuses an argument a
remote shell would split or expand; such data goes on the program's stdin.
Without a shared file system `install_file` writes the runtime through the
prefix, and the agent's `pack` sends results back as a tar stream on stdout.
Basis: a server's pid namespace is often inside a container that ssh alone
does not reach (`docker exec`), and the skill names no site's transport.
Rejected: ssh only, which cannot enter a container; scp or rsync for the
runtime, which assume sshd and a shell on the far side. L1-L3 keep `fetch`
as above.

**D9. Clock offsets.** Per remote host, one ssh session running
`python3 -uc` with a loop that prints `int(time.time()*1e9)` for each line it
reads; `clock_offset` writes a line, times the stamp's return, ten times.
Offset = remote minus the local midpoint of the smallest-RTT round trip,
uncertainty = RTT/2. The local host is recorded as offset 0, method `local`.
Warn when |offset| + uncertainty exceeds 1 ms. `atomprof.SSH`, the argv
prefix `ssh -o BatchMode=yes`, is the one ssh command `fetch` (as rsync's
`-e`), `clock_offset` and `l2_window.py` (D39) run. Basis:
reference: the NTP offset estimate,
[RFC 5905 section 8](https://www.rfc-editor.org/rfc/rfc5905#section-8);
measured on the simulated hosts (D35), whose clock is this host's, so the
truth is 0: one ssh per stamp took about 3 s per round trip and gave
+1.5 s, and `time.time_ns()` fails on the hosts' Python 3.6; the in-session
loop gave an RTT of 0.04 ms and an offset of 0.002 ms;
1 ms is a tenth of a decode inter-token interval on the order of 10 ms, the
shortest interval L1 compares across hosts (code: ATOM
`.github/scripts/atomesh/observability/export_report.py` panel `decode_itl`,
in milliseconds). Rejected: a 10 ms threshold, the size of one ITL, so a skew
that reorders one token's spans across hosts would pass; a
`while read; do date +%s%N; done` loop, which needs no Python but measured
an RTT of 0.6 ms and an offset of 0.25 ms, a quarter of the threshold spent
on fork time; one ssh per stamp, as before #44, wrong by half its 3 s RTT.

Amended for the L1 host view (D68): `clock_offset(exec=<prefix>, agent=<path>)` keeps
this method, one session asked for ten stamps with the smallest RTT kept,
and runs the loop as `<prefix> <python> -I <agent> stamp-loop` (method
`exec`; `[]` is the local host, method `local`). With no `exec`, the session
is `SSH` as above. A container shares its host's clock, so one offset per
host; the host view takes it at the recording's start and end and warns when they
differ by more than 1 ms. Basis: the D8 amendment; the stamp loop is the
measured part of D9, not ssh. Rejected: one offset per container, which
measures the same clock again.

**D10. Dependencies.** Each SKILL.md names the check, the offer and the
install command for its own tools; `conventions.md` states the rule and the
cache root `/workspace/.cache/atom-profiling/<tool>/<version>/`. No installer
code. Basis: each install is one download and unpack the agent runs after
consent; principle: The simplest solution that meets acceptance. Rejected: a
shared `ensure_tool()` helper for three short commands. Tools: Prometheus for
L1's fallback (D12), the ATT decoder (D21), and the optional `perfetto`
package (`pip install --target` into the cache). Amended for the L1 host
view (D71, D88): L1 installs no Prometheus; the host view's perfetto and
trace_processor are offered as D88 says.

**D11. Timelines.** Every converter writes gzipped Chrome trace JSON on
Unix-epoch microseconds, named `artifacts/<layer>_<what>[_<host or rank>].json.gz`,
opened in Perfetto UI. Basis: principle: Native outputs, converters only for
human eyes; code: ATOM `aiperf_to_chrome_trace.py: build_trace` already writes
Chrome JSON. Rejected: Perfetto protobuf, which needs the `perfetto` package
(`import perfetto` fails in the container). Amended for the L1 host view
(D72): with a host view, L1's timeline is the host view's
`artifacts/l1_timeline.pftrace.gz`, epoch nanoseconds, under the amended
principle Native outputs, converters only for human eyes.

### L1

**D12. Prometheus input.** One format, report-data.json, from (1) the
collector's `--output` directory; else (2) a running Prometheus, exported with
ATOM's `export_report.py --prometheus-url ... --save-data`; else (3) after
asking, ATOM's `collect_metrics.py --standalone <addr>` (or `--prefill`/`--decode`)
`-- sleep <N>`, N 60 s by default, with `ATOMESH_PROMETHEUS_BIN` pointing at a
Prometheus 3.5.0 cached under D10. Basis: code: `collect_metrics.py:
publish_report` writes `report-data.json`; its TSDB lives in a
`tempfile.TemporaryDirectory` removed at exit, so (1) leaves only that file;
`collect_metrics.py: ensure_prometheus` honours `ATOMESH_PROMETHEUS_BIN` and
otherwise downloads into the temporary directory each run. Rejected: an own
`/metrics` scraper for (3), new code and a second input format.

Case (3) starts a Prometheus process from L1, which principle: Observe; only
L3 launches reserves for L3. Goal 2 settles it: L1 "collects a bounded
interval itself only as a fallback", and the principle cites Goal 2 as its
source. The settlement stays narrow: (3) runs only after the user agrees, for
a bounded N, starts no ATOM process, only reads `/metrics`, and is recorded in
`intrusions`.

Amended by the L1 host view (D71): (3) and its Prometheus download go;
a recording L1 makes report-data.json from the host view's own `/metrics`
scrape, the own scraper rejected above, because #83 Goal 3 allows no
Prometheus download. (1) and (2) stay.

**D13. Timeline builder.** `l1_timeline.py` loads ATOM's
`.github/scripts/aiperf_to_chrome_trace.py` from ATOM_ROOT with `importlib`,
as `generate_aiperf_traces.py: load_converter` does, calls `build_trace`, adds
`metadata.origin_ns / 1000` to every `ts`, and appends one `"ph": "C"` counter
track per report-data panel series and instance (Unix seconds times 1e6).
Basis: code: `build_trace` writes `ts` relative to `origin_ns =
min(request_start_ns)` and returns `metadata.origin_ns`; AIPerf 0.8.0
`aiperf/common/models/record_models.py` defines `request_start_ns` as
`time.time_ns()`; report-data series are
`[unix_s, value]` pairs (`report-data.example.json`). principle: Reference
ATOM, never copy it. Rejected: an own AIPerf converter, a second copy of
ATOM's lane packing.

**D14. OpenTelemetry spans.** Read natively by L1's recipe when the user
names an OTLP JSON export, and used for the TTFT split; not added to the
timeline. Basis: code: ATOM `docs/observability/README.md` sends spans over
OTLP/HTTP to a collector the user runs, with spans `prefill_waiting`,
`prefill_forward`, `decode_forward`; A3 asks for AIPerf spans and Prometheus
counters only. principle: Native outputs, converters only for human eyes.
Rejected: converting spans into the timeline, for an input the acceptance
deployment does not enable.

**D15. TTFT split and forward verdict.** Per role and instance from
report-data panels: routing = `mesh_ttft` minus `prefill_ttft` minus
`decode_ttft` (PD only), or `mesh_ttft` minus `decode_ttft` with
`--chunked-transfer`;
prefill queue = `<role>_queue_time`; prefill forward =
`<role>_request_gpu_forward`; PD KV wait = `pd_kv_transfer`; first decode =
`decode_ttft` minus the KV wait (PD only); ITL against `decode_batch_size`.
Verdict: forward share of ITL = decode `<role>_gpu_forward` mean over
`decode_itl` mean, and of TTFT = prefill forward over TTFT, with the queue
share = queue over TTFT reported apart; TTFT is `api_ttft` when aggregated
and `mesh_ttft` under PD; "inside" when forward time is the larger part, all
three ratios reported. Basis: code: `export_report.py: latency_panels_for`
defines `api_ttft` for a standalone deployment and `mesh_ttft` otherwise;
`export_report.py: panels_for` defines the role panels, with roles
`("standalone",)` when aggregated; `atom/metrics/gpu.py: GPUForwardMetrics` keeps histograms
only. Routing subtracts both roles' TTFT on the relay path, where ATOM's
router sends the decode request only after prefill answers: code: ATOM
`atom/mesh/src/routers/http_pd_router.rs: dispatch_atom_relay_internal`
awaits the prefill response and builds the decode request's
`kv_transfer_params` from its body; measured on four 1P1D runs of spike #46:
`mesh_ttft` minus `prefill_ttft` gave 8.0-16.4 s, about each run's
`decode_ttft`, so it reported the KV queue as routing, while subtracting
`decode_ttft` too leaves -0.03 to 2.4 s. When the prefill's Mooncake
`--kv-transfer-config` sets `enable_chunked_transfer`, its
`/kv_transfer_info` advertises `chunked_transfer`
(`atom/entrypoints/openai/api_server.py: kv_transfer_info`), and the router
hands every single-sequence request (`n` and `best_of` 1, as A3's are:
`atom/mesh/src/core/placement/backend/atom.rs: can_chunk_request`) to
`dispatch_atom_chunked_internal`, which sends prefill and decode together
with `tokio::try_join!`. Decode's TTFT then spans prefill, whose KV it waits
for (ATOM `recipes/pd_disaggregation_guide.md`, Chunked KV transfer), so
routing is `mesh_ttft` minus `decode_ttft`, and prefill queue and forward
overlap the KV wait instead of preceding decode. This path rests on code
alone: D35's deployment takes the relay path, and no run here enables
chunked transfer. The L1 skill passes
`--chunked-transfer` when the prefill's `--kv-transfer-config` (its copied
`cmdline`) or `GET /kv_transfer_info` shows it, and findings name the path
used; no report-data series tells the two paths apart
(`atom/metrics/exporter.py` has none). Means of separate histograms can leave a small negative routing
figure; it is reported as computed. Rejected: a busy fraction from
`rate(atom:gpu_forward_seconds_sum)`, which needs the live TSDB that D12 (1)
no longer has; routing as `mesh_ttft` minus `prefill_ttft` alone, this
decision before #44, which assumed both requests leave the router together;
routing null under chunked transfer, which needs the same flag and drops a
figure the code supports.

**D16. Anomaly windows.** `l1_timeline.py --anomalies` flags each 5 s report
step where a TTFT, ITL or queue-time p90 exceeds twice that series' run
median, merges adjacent steps, and tags each window with role, instance and
the batch-size and context panels in it. Basis: code: report-data.json uses
5 s steps (`meta.step`). Rejected: a z-score over the run, which assumes a
stationary baseline that an AIPerf run with warmup and drain lacks. Low
confidence (see below).

### L2

**D17. Window.** `l2_window.py <base_url> --seconds N` (default 4, 3-5
allowed) POSTs `/start_profile`, sleeps, POSTs `/stop_profile`, and writes
`artifacts/l2_window.json` with the Unix-ns time of each request and response
and both bodies; the polluted interval is [stop sent, stop answered]. It fails
when the stop response carries no `trace_dir`. The skill confirms first unless
the task authorises the window, and opens one instance at a time. Basis:
code: ATOM `atom/entrypoints/openai/api_server.py: start_profile, stop_profile`;
`ModelRunner.start_profiler` does nothing and still returns True when
`profiler_dir` is None, so a 200 from `/start_profile` proves nothing;
`ModelRunner.stop_profiler` returns `{"trace_dir", "elapsed"}` after the
synchronous export, but `LLMEngine.stop_profile` returns one result per
engine core, rank 0's alone: `engine_utility.py: _handle_stop_profile`
waits on `call_func("stop_profiler", wait_out=True)`, which reads the
primary output channel, and only rank 0 gets that channel's address
(`async_proc.py`, where the runner processes start). The owner
fixed 3-5 s, confirm first, one instance. Rejected: curl lines in SKILL.md,
with the polluted interval timed by hand.

**D18. Gathering traces.** The profiler root is the parent of a returned
`trace_dir`. The rank directories under it are the names
`ModelRunner.__init__` builds from the server's TP, DP and PP: `rank_<t>`
when DP is 1, else `dp<d>_tp<t>`, each prefixed `pp<p>_` when PP exceeds
1. Under `--enable-dp-attention`, `CoreManager.__init__` first multiplies
DP (and the local DP count) by TP and sets TP to 1, so `-tp 4` gives
`dp0_tp0` to `dp3_tp0`. TP, DP and PP come from the server's
`/proc/<pid>/cmdline` when local, parsed with ATOM's
`EngineArgs.add_cli_args` as `api_server.py` builds its parser, and from
the fetched command line when the server is remote (D39).
`l2_window.py` then waits, up to `ATOM_PROFILER_TIMEOUT` (300 s by
default), until every rank directory holds one
`*_ts_*.pt.trace.json.gz` with mtime after the start request and no
`.pt.trace.json` of the same stem beside it, and copies or fetches each
into `inputs/<instance>/<rank_dir>/`; a rank still missing at the limit
fails the window, named in findings. Basis: code:
`ModelRunner.start_profiler` names files
`<worker>_ts_<YYYYmmdd_HHMMSS>_<ms>.pt.trace.json.gz` under
`<torch_profiler_dir>/<rank_name>`; its `_on_trace_ready` exports to the
`.json` path, gzips it into the final name and only then removes the
`.json`, so a `.gz` with its `.json` beside it is still being written;
no response names a rank other than 0 (D17); `ATOM_PROFILER_TIMEOUT`
in `atom/utils/envs.py` is how long `LLMEngine.stop_profile` waits; ATOM's
`capture-trace` SKILL.md warns the directory keeps earlier traces.
Rejected: every rank directory found under the root, which picks up
directories of an earlier launch at another TP; copying the whole profiler
directory, which picks up earlier windows and capture traces.

When the user names existing traces, a local profiler directory or
`host:path` fetched as D8 does, L2 opens no window: it takes the newest
`*_ts_*.pt.trace.json.gz` per rank directory, or the files the user names.
Then `capture.window`, `polluted_interval` and `server_pid` are null,
`server_profiler_flags` come from the `Input Dims` check alone (D21),
`inflation` is null unless an L1 baseline is given, and `intrusions` lists no
window. Basis: Goal 3 allows reading existing traces; S6 fetches them.
Rejected: every trace in each rank directory, which mixes windows.

**D19. Rank x step table.** `l2_steps.py` loads, from ATOM_ROOT by path,
`tools/analyze_trace_summary.py` (`load_trace_events`, `parse_label`) and
`tools/parse_trace.py` (`decode_gpu_window`, `replay_kernels_in_window`,
`union_duration`). Per rank it selects steps whose label matches
`^(dummy_)?(eager_)?(prefill|decode)\[`; per step it takes the kernels inside
the label's GPU window and reports step time, compute (union of
non-collective kernels), collective (kernels matching a collective name
pattern), and pre-collective wait = this rank's collective time minus the
minimum across ranks at the same step index. `dummy_*` steps give the DP
dummy share. Basis: code: `atom/model_engine/run_labels.py` documents the
label kinds and the `bs`, `tok`, `ctx`, `dp` fields;
`analyze_trace_summary.extract_labeled_events` keeps only `prefill[`,
`decode[`, `propose_`, so it would drop eager and dummy steps;
`parse_trace.decode_gpu_window` finds a label's `gpu_user_annotation` by
`External id`, which also spans CUDAGraph replays whose kernels have no
per-kernel launch, and none of the three helpers depends on the step being a
decode. principle: Reference ATOM, never copy it. The min-excess wait needs
no clock alignment across ranks, which the owner reserved for cross-host
comparisons. Rejected: wait from collective start-time skew, which needs
aligned clocks.

**D20. Representative breakdown and verdict.** Rank 0, or the worst
straggler (step time over the cross-rank median by more than 10%) plus one
normal rank. `l2_steps.py --breakdown <rank>` groups kernels by a name-pattern
table (GEMM, attention, MoE, collective, norm/elementwise, copy, other); lists
top kernels with grid, block, registers and shared memory from the kineto
kernel args, each null where the trace lacks it, for L3 to fill (D25a);
overlap = compute time intersected with collective time; graph
versus eager from the label kind; launch gaps = GPU window minus the union of
its kernels. Verdict: "between kernels" when gaps exceed 20% of step time,
else "few kernels" when the top 5 hold over half of kernel time, else
"spread". Basis: the owner fixed the rank choice, and ruled the nulls on
PR #27; code: on CUDA, kineto kernel events carry `grid`, `block`,
`registers per thread` and `shared memory`; measured on gfx942 with the
container's torch 2.10.0+rocm7.2.4: kernels launched by `hipLaunchKernel`
or `hipExtModuleLaunchKernel` carry `grid` and `block` only, and
`hipGraphLaunch` replays carry neither; in a Kimi-K3 trace from gfx1250 on
HIP 7.16, `hipDrvLaunchKernelEx` launches lack both too;
`run_labels.py` separates `decode` (CUDAGraph) from `eager_decode`.
Rejected: Perfetto `trace_processor` SQL, which the owner made an optional
accelerator for large traces only. Low confidence (see below).

**D21. Capture context and derived shapes.** Server profiler flags and the
server environment from `/proc/<server pid>/environ` when local (asked
otherwise), cross-checked by the absence of `Input Dims` on `cpu_op` events;
the environment passes through `atomprof.redact_env()`, which replaces the
value of every name matching `TOKEN`, `KEY`, `SECRET` or `PASSWORD`
(case-insensitive) with `<redacted>`, and `server_pid` keeps the pid for
L3 (D23); `step_regime` in the L3 handoff is the label of the step the
kernel was timed in, verbatim;
inflation = window mean step time of the matching kind over L1's
`baseline_forward_ms`; shapes derived from the label's `bs`, `tok`, `ctx`
with the model's `config.json` and TP, marked `shapes_source: derived`, or
taken from `--mark-trace` capture traces when they exist. Basis: code:
`ModelRunner.start_profiler` reads `ATOM_PROFILER_RECORD_SHAPES`,
`_WITH_STACK`, `_PROFILE_MEMORY`, `_MORE` from the server environment;
`ModelRunner.start_capture_profiler` writes
`capture_traces/bs_<bs>_q_<q>_rank<r>.json.gz` only with `--mark-trace`;
ATOM `atom/config.py` reads `HF_TOKEN` from the environment, and findings are
written for humans to share (Goal 5). principle: No host-side cost by default.
Rejected: asking for a relaunch with `ATOM_PROFILER_RECORD_SHAPES=1`, which
L2 may not do (Goal 3); recording only `ATOM_*` names, which drops what L3
replays (D23).

### L3

**D22. One-step runner.** `l3_one_step.py` adds ATOM's
`EngineArgs.add_cli_args` plus `--bs`, `--input-length`, `--output-length`
and `--from-label <step_regime>`, which sets the prompts and the output
length from the handoff's step label. Prompts are token-id lists, not
text, so the run schedules exactly the label's tokens:
`prefill[bs=B tok=T ...]`, or `tok=T/R` when padded, gives B prompts
summing to T: the lengths in `ctx` when all are shown and sum to T (no
cached prefix), else T split evenly, the first T mod B one longer; output
length 1, and `--max-num-batched-tokens T` when T exceeds the engine's
default, so the prefill runs as one chunk. `eager_decode[bs=B ... ctx=C]` gives B prompts of C's values
less one when all are shown, else of the mean of the shown values less
one; output length 16. CUDAGraph `decode[bs=R/G ...]` or `decode[bs=G ...]`
gives G prompts, the graph's rows its kernels ran at, of the user's input
length or else 1024; output length 16. Without `--from-label`, `--bs` prompts
of `--input-length` tokens. A decode label's prompts are contiguous slices,
at random offsets, of AIPerf's corpus (`aiperf/dataset/generator/assets/shakespeare.txt`)
tokenized by the model's tokenizer; other prompts' token ids are drawn from
the model's vocabulary and differ per prompt. The step L3 reads is the run's
only prefill, or every decode but the last, which only surfaces the final
token (ATOM's deferred output). It builds the engine with
`EngineArgs.from_cli_args(...).create_engine()`, calls `generate` once with
`SamplingParams(max_tokens=<output length>, ignore_eos=True)` under a
`__main__` guard, and starts no profiler. It runs with `--enforce-eager` and
the handoff's TP. Basis: measured in spike #7: this runner (its
`one_step.py`) ran gpt-oss-120b TP4 on node-39 under rocprofv3 to a clean
exit, 5 of 5 runs; code: `atom/examples/profile_offline.py: main` always
calls `llm.start_profile()` and defaults `--torch-profiler-dir`, so it would
run kineto inside rocprofv3; measured: a runner without the `__main__` guard
died in `multiprocessing.spawn._check_not_importing_main` when the engine
spawned workers. Eager mode keeps CUDAGraph capture at engine start from
dispatching the target kernel once per captured batch size under ATT.
Measured in spike #39 (PR #40 at `f954c8a`, gpt-oss-120b TP4 on node-39,
`decode[bs=32 tok=32 d=32]`, five runs per variant by the developer and five
on idle GPUs in review): with random token ids and output length 2, the
decode `_moe_gemm_a16w4` down grid ran below 0.5x of L2's 0.197 ms in 10 of
10 runs; with corpus-text prompts and output length 16, reading the decodes
before the last, both decode grids fell within 0.5x-2x in 10 of 10 runs,
eager or CUDAGraph (gate-up 0.71-1.03x, down 0.55-0.75x); corpus text at
output length 2 left the down grid below the band in 4 of 10. Grids move
between two levels from run to run, so a grid near a band edge can flip.
code: `atom/model_engine/run_labels.py: build_run_label` writes `bs=<real>/<graph>`
on the CUDAGraph path when the graph is padded, `tok=<scheduled>/<running>`
when the forward runs padded rows, the eager path's scheduled `bs` and
`ctx` (the first three values and a count past five sequences), and no
`ctx` on the CUDAGraph path; an eager run at the real
batch would dispatch another grid than the graph replay did; `ScheduledBatch.context_lens`
(`atom/model_engine/scheduler.py`) is a prefill's cached plus scheduled
tokens and a decode's `seq.num_tokens`, the prompt plus the one generated
token; `LLMEngine.generate` hands its prompts to `LLMEngine.add_request`,
which takes `list[str | list[int]]` and encodes only a `str`; aiter
`RoutingData.n_blocks(n_rows, block_m)` sizes the MoE grid from the token
rows, so a token count off by one can change the prefill grid; measured in
spike #11: spike #7's text prompt of 1024 words ran 8200 tokens for 8
sequences, one more per sequence than asked, and `--max-num-batched-tokens
8192` chunked that prefill off its grid; `EngineArgs.max_num_batched_tokens`
defaults to 16384; `BlockManager.allocate` defers
hash registration to after the forward, so prompts in one batch share no
cached prefix. Rejected:
`profile_offline.py` as is, a second profiler in the process; the agent
choosing `--bs` and `--input-length` per run, a mapping retyped each time
and untested; text prompts, whose token count the tokenizer
decides and `T/B` rounding misses; random token ids at output length 2 for
a decode, which ran the decode MoE GEMM's down grid below the band (spike #39).

**D23. Environment and GPUs of the in-situ run.** L3 replays the served
instance's whole environment that L2 recorded (`server_env`), minus
`ATOM_PROFILER_*`, `ATOM_MONO_TIMELINE` (unless the mono venue asks for it)
and the device-visibility variables (`HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`), and asks for it when no L2
findings exist. A value L2 redacted is re-read from
`/proc/<server_pid>/environ` when that process still runs on this host, and
asked for otherwise; `run.command` records the environment through
`redact_env()`. It sets `HIP_VISIBLE_DEVICES` to TP GPUs that `rocm-smi`
shows idle, never the served instance's, which still hold its weights, and
records them in `run.command`; with fewer than TP idle GPUs it stops and asks
the user, never picking a busy one. Basis: measured: the container's default
environment failed to start `/workspace/ATOM`, each time for another reason:
the installed aiter lacks `aiter.ops.topk._FLYDSL_HERD_MAX_M`; the installed
flydsl is 0.3.1 against ATOM's required 0.5.0 or later; and gpt-oss MXFP4 on
gfx942 asserts `ATOM_USE_TRITON_GEMM or ATOM_USE_TRITON_MOE`
(`atom/model_ops/fused_moe_triton.py: _swizzle_mxfp4`); measured in spike #7:
the engine also needed `CK_DIR` (#8, since fixed in `/workspace/aiter`),
which no `ATOM_*`/`AITER_*` allow-list would carry, and ran on the GPUs
another user left free. Rejected: an
allow-list of `PYTHONPATH`, `ATOM_*` and `AITER_*`, which drops `CK_DIR` and
any variable the next environment problem adds.

**D24. rocprofv3 launch.** One rocprofv3 wrapping the whole process tree,
run with `artifacts/rocprof/` as its working directory:

```
ATOM_SHUTDOWN_TIMEOUT_S=600 HIP_VISIBLE_DEVICES=<g0,g1,...> \
rocprofv3 --kernel-trace --kernel-include-regex <target> \
  --kernel-iteration-range [<N>] \
  --att --att-gpu-index <g0> --att-library-path <decoder dir> \
  --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_INSTS_LDS SQ_INSTS_VMEM_RD \
        SQ_BUSY_CYCLES TCC_HIT_sum TCC_MISS_sum GRBM_GUI_ACTIVE \
  -d . -o run_%pid% -- python3 l3_one_step.py ...
```

Each process writes `run_<pid>_results.db` (rocpd SQLite, views `kernels`,
`pmc_events`); rank 0's process also writes
`stats_ui_output_agent_<a>_dispatch_<d>.csv` and `ui_output_agent_<a>_dispatch_<d>/`
per traced dispatch. `--kernel-include-regex` limits ATT and PMC to the
target; the kernel trace keeps every kernel, which D28 uses. The counting
run before it (D25a) is the same command without `--kernel-iteration-range`,
`--att*` and `--pmc`. `ATOM_SHUTDOWN_TIMEOUT_S` defaults to 600 s and is the
skill's knob for a longer decode. L3 starts the tree in its own process
group and kills that group when the run passes 900 s; a run that times
out, exits non-zero or leaves rank 0 without a stats CSV is retried once,
and a second failure stops the run with both logs named in findings.
Basis: measured in spike #7 (PR #9 at `c6a2af2`, gpt-oss-120b
TP4 on node-39, 5 of 5 runs, reproduced in review): this launch with three of
the counters exits 0 with rank 0's decoded CSVs in about 229 s against 69 s
unprofiled; with a shared `-o run` every process writes the same code-object
file names and the exit-time decode faults and hangs; rank 0 runs on the first
entry of `HIP_VISIBLE_DEVICES`, and `--att-gpu-index` takes that entry's
`rocm-smi` index, not the ordinal 0; rank 0's exit-time ATT decode takes 147 to 159 s, and ATOM
kills a worker after `ATOM_SHUTDOWN_TIMEOUT_S` (default 5 s,
`atom/utils/envs.py`; `atom/model_engine/engine_core.py`), which loses the
CSVs; rocprofv3's working directory receives its `.rocprofv3/` scratch.
Measured on gfx942 while drafting: the nine-counter set collects in one pass
together with ATT; code: `rocprofv3 --help` says a set needing two passes
fails the job. Rejected: `rocprof-compute profile`, which replays the
application per counter pass, each pass reloading a 120B engine; a
`sitecustomize` hook giving the tool environment only to `ModelRunner0`,
which spike #7 also ran cleanly, at the same wall time but with an import
hook to maintain; `rocprofv3 --attach`, under which rank 0 or rocprofv3
died with SIGSEGV in every spike run. The timeout and retry: measured in
spike #11 (PR #13 at `6e3be5f`): with `--pmc`, rank 0 intermittently aborts
with `HSA Err: 4118` and the tree hangs until killed (#12, root cause open
upstream), while each clean run of this launch in spikes #7 and #11 took
about 175 to 230 s, so
900 s leaves room for a slower dispatch without waiting out a hang for
long. Rejected: dropping `--pmc` to avoid the abort, which loses the
counters A5 asks for.

**D25. ATT decoder.** Detected as `librocprof-trace-decoder.so` on
`ROCPROF_ATT_LIBRARY_PATH`, in `/opt/rocm/lib`, or in
`/workspace/.cache/atom-profiling/rocprof-trace-decoder/0.1.6/`; when absent,
after consent, `rocprof-trace-decoder-manylinux-2.28-0.1.6-Linux.tar.gz` is
downloaded there and its `opt/rocm/lib` passed as `--att-library-path`.
Basis: code: `/opt/rocm/bin/rocprofv3: check_att_capability` searches
`--att-library-path` and `ROCPROF_ATT_LIBRARY_PATH` for that library;
reference: [release 0.1.6](https://github.com/ROCm/rocprof-trace-decoder/releases/tag/0.1.6)
ships the tarball and the repository README says ROCm 7.13 and later bundle
the library; measured: that tarball decoded ATT on gfx942 here. Rejected:
installing the .deb into `/opt/rocm`, which changes the image and is lost
when the container is recreated.

**D25a. Which dispatch L3 reads.** rocprofv3 picks the dispatches it
traces with ATT and PMC by a per-process count of each `kernel_id`'s
dispatches: iteration 1 by default, iteration N under
`--kernel-iteration-range [N]`. L3 reads, on rank 0, the last dispatch of
the handoff's kernel name with the handoff's grid and block in the step L3
reads (D22). A counting run (D24's command with kernel trace only) finds
it: in rank 0's `kernels` view, N is that dispatch's 1-based position among
the dispatches of its `kernel_id`, ordered by start. The ATT and PMC run
then passes `--kernel-iteration-range [N]`, and `l3_att_summary.py` takes
rank 0's traced dispatch with the handoff's name, grid and block in that
step, failing when there is none.
The step's forwards are found on rank 0 by ATOM's
`_fill_deferred_decode_ids_kernel`, which every decode forward launches
as it stages its input ids, before the model's kernels: a decode step's dispatches start at or after its first dispatch
and before its last, which opens the decode that only surfaces the final
token; a prefill step's are the later half of the name's dispatches before
the first decode, the earlier half being the warmup's, since the warmup and
the one-chunk prefill are both prefill-path forwards over every layer.
When the handoff's grid or block is null, the counting run supplies both:
among rank 0's dispatches of the handoff's kernel name in the step L3
reads, the grid and block holding the largest share of their total
duration, which every later step uses and findings record as chosen; null
registers and LDS come from the same trace's `vgpr_count`,
`accum_vgpr_count`, `sgpr_count` and `lds_size` of the picked dispatch.
Basis: the owner ruled on PR #27 and, on #23, that the run reads neither
the warmup, a prefill nor the deferred decode; code: the rocpd `kernels`
view carries grid, workgroup, register counts and LDS size for every
dispatch, where kineto records none on a graph replay (D20);
`atom/model_engine/model_runner.py: _stage_input_ids` calls
`fill_deferred_decode_ids` (`atom/model_ops/decode_input_ids.py`) on every
decode forward when output is deferred, to read the previous forward's
sampled ids on device; `atom/model_engine/scheduler.py: defers_output` holds
outside PP and a recurrent-state P/D producer; measured on spike #39's 20
runs: the dispatches between the first and the last such kernel reprint
its per-grid medians, 1080 `_moe_gemm_a16w4` dispatches (15 decodes) at
output length 16; on spike #11's bs 8 run, the halves before the first
decode hold 72 dispatches each, the warmup's at its 16384-token grids and
the prefill's at its own.
The last dispatch in the step, not the first, because the engine's warmup
runs first: `ModelRunner.warmup_model` runs one forward on `[0] * seq_len`
dummy tokens before any request, and a kernel whose grid does not depend on
the token count dispatches there at the handoff's grid too. Basis: measured
in spike #11 (PR #13 at `6e3be5f`, gpt-oss-120b TP4, bs 8, input 1024,
output 2, on node-39, 5 of 5 runs, reproduced in review):
`--kernel-iteration-range [37]` traced the 8200-token prefill's first
`_moe_gemm_a16w4` dispatch after the warmup's 36, with a decoded stats CSV
and 36 `pmc_events` rows, at 0.91-0.92x the untraced median; code:
`is_targeted_kernel` in rocprofiler-sdk `tool.cpp` at the 7.2.4 revision
`97f5574fe2` counts each `kernel_id`'s dispatches per process from 1;
measured while revising this design, on GPUs 0-3 without `CK_DIR`: the
counting run exited 0 in 73 s with the same `kernel_id`s, grids and
per-grid counts on rank 0 as the spike's ATT runs, giving N = 72 for the
prefill grid; `--kernel-iteration-range [72]` then exited 0 in 201 s and
traced that dispatch with a decoded stats CSV and 36 `pmc_events` rows, at
0.97x the untraced median, one run.
Rejected: `--max-num-batched-tokens` sized to the step, which traces the
warmup's dispatch on dummy tokens; `--selected-regions` with roctx around
the step, which in 7.2.4 fails every rank's db write once `--pmc` is set;
`--att-consecutive-kernels`, which still starts at each symbol's first
dispatch (all measured in spike #11); the first dispatch at the handoff's
grid, which is the warmup's when the warmup ran at that grid.

**D25b. In-service rocprofv3.** L3 takes the in-service venue for ATT and
PMC when L2's `server_env` holds `ROCPROF_ADVANCED_THREAD_TRACE` and
`ROCPROF_COUNTERS`. It reads the output only after the server exits, which
the user does: L3 asks and never stops it. The output directory is
`ROCPROF_OUTPUT_PATH` from that environment, else asked; a relative one,
such as the `.` that `-d .` exports, is resolved against
`/proc/<server_pid>/cwd` before L3 asks, while the process still runs, and
recorded in `run.tool_flags`. L3 copies rank 0's
stats CSVs and every rocpd db into `inputs/rocprof/` and reads them with
D26-D28. The dispatch it reads is the traced one on rank 0 with the
handoff's name, grid and block; with none, findings list the traced
dispatches and point to the in-situ run. `run.tool_flags` records the
server's `ROCPROF_KERNEL_FILTER_RANGE`, but L3 never proposes one for a
server: the server's count before a given request depends on its load, and
with no range set its iteration 1 falls in the warmup's dummy forward
(D25a), which D28's band then judges. Basis: code: `/opt/rocm/bin/rocprofv3`
exports `ROCPROF_ADVANCED_THREAD_TRACE`, `ROCPROF_COUNTERS`,
`ROCPROF_OUTPUT_PATH` and `ROCPROF_KERNEL_FILTER_RANGE` into the
application's environment, `ROCPROF_OUTPUT_PATH` as `-d` gave it, else its
own working directory; measured in spike #7: rank 0's ATT decode runs
at process exit, and ATOM kills a worker after `ATOM_SHUTDOWN_TIMEOUT_S`, so
findings warn when the server's value is below D24's 600 s. principle: Ask
before touching shared state. Rejected: `rocprofv3 --attach` to a running
server, which died in every spike #7 run.

**D26. ATT summary.** `l3_att_summary.py <rocprof dir>` reads each
`stats_ui_output_agent_*_dispatch_*.csv` (`CodeObj, Vaddr, Instruction,
Hitcount, Latency, Stall, Idle, Source`) and writes
`artifacts/l3_att_summary.json`: top instructions by `Stall` and by
`Latency`, and stall share per instruction class by mnemonic prefix. Given
the handoff's kernel, grid, block and per-call time, it also reads rank 0's
rocpd db with the standard `sqlite3` module, picks the dispatch (D25a), and
writes its counters (D27), the consistency result and the perturbation
(D28), so these rules are code with tests rather than queries an agent
retypes each run. Basis:
reference: [rocprofiler-sdk thread trace](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-thread-trace.html)
defines the columns; measured: the header on gfx942 matched. Rejected:
parsing the per-wave JSON files in `ui_output_*`, an undocumented layout,
when the CSV already aggregates per instruction; that directory stays for
ROCprof Compute Viewer.

**D27. Roofline and counters.** FLOPs and bytes come analytically from L2's
shapes and the kernel family, over the untraced median duration D28
takes, against gfx942 peaks the SKILL.md cites. D24's counters
give the instruction mix, occupancy (`SQ_BUSY_CYCLES` over `GRBM_GUI_ACTIVE`,
`SQ_WAVES`) and L2 hit rate, read from `pmc_events` of rank 0's db for the
dispatch D25a picks. Basis: D24's set fits one pass, and the shapes are
already in the handoff; measured in spike #7: with `--att`, `pmc_events`
holds rows only for the dispatches ATT selects, on every GPU. Rejected:
counter-measured FLOPs and bytes, a second engine launch or a larger single
pass nobody has shown to fit.

**D28. Consistency and perturbation.** In rank 0's `kernels` view, the
target's dispatches with the handoff's name, grid and block must exist, and
their median duration over the dispatches ATT did not select, in the step
L3 reads (D25a) for an in-situ run, must fall
within 0.5x-2x of L2's per-call time; otherwise findings show both values and
mark the verdict unconfirmed. Perturbation = the duration of the dispatch
D25a picks over that untraced median, plus the run's wall time. Basis: the
owner fixed the check against "kernel name, grid and time"; code: the rocpd
`kernels` view carries `kernel_id`, `grid_x/y/z`, `workgroup_x/y/z`,
`duration`; measured on spike #7's output (rank 0 db, run 1 of each
mechanism) and on D25a's decode probe: outside the engine's warmup
pass, each traced dispatch took 0.77x to 1.08x the untraced median of its
symbol and grid; in the warmup pass one run's first dispatch took 4.8x.
The same-device comparison holds at TP 1, where no untraced rank exists. Rejected: an exact duration match, which eager mode and ATT
serialisation never meet; the traced rank against the other ranks, which
also carry PMC on the same dispatches and so are not untraced. Low
confidence (see below).

**D29. Routing table.** A Markdown table in the L3 SKILL.md: kernel-name
pattern, family, repro entry (aiter `op_tests` and `op_tests/op_benchmarks`,
FlyDSL `tests/kernels`, else a minimal torch script on
ATOM's call path), KTRACE applicable (FlyDSL only). A repro's numbers count
only after its kernel name and grid match L2's. Basis: the owner fixed the
sources and the check; code: FlyDSL `tests/kernels/test_layernorm.py` imports
`kernels.norm.layernorm_kernel`. Rejected: a Python routing module, for a
judgement only the agent makes.

**D30. KTRACE on a standalone FlyDSL kernel.** Rewritten by L3 KTRACE
(#205) below: KTRACE runs on every FlyDSL kernel ATOM runs, in situ by
default, through a `ktrace.capture` overlay; the standalone venue is D103.
What stays from this entry: the routed test runs from a `git archive`
snapshot of the tree that defines the kernel, on one free GPU, with a
ktrace-capable build first on `PYTHONPATH`, and the skill asks for that
build when the importable `flydsl` lacks `flydsl.expr.ktrace`.
Basis: code: FlyDSL `docs/ktrace_guide.md` records events only at
`ktrace.range` or `mark` annotations, allows one traced device per process,
and lists the `FLYDSL_KTRACE_*` settings; no module under FlyDSL `kernels/`
uses `ktrace`; measured: `/opt/venv` flydsl 0.3.1 has no `flydsl.expr.ktrace`,
while the checkout's `build-fly/python_packages` ran
`examples/07-ktrace_wave_timeline.py` on gfx942 and wrote `.pftrace.gz`
files. rules.md: a tree is a worktree or a `git archive` snapshot. Rejected:
annotating the checkout in place, which edits a shared tree (principle: Ask
before touching shared state).

**D31. Mono timeline converter.** `l3_mono_timeline.py <file.pt>...
[--points n0,n1,...]` loads each int64 `[layer][CTA][point]` tensor and, per
layer and CTA, emits an `X` slice from each reached (non-zero) point to the
next reached one, named from `--points` or `p<k>`; pid `r<rank> L<layer>`,
tid = CTA; ticks to microseconds at 100 MHz; each file anchored at its own
minimum stamp plus the file's mtime in epoch microseconds. Basis: code:
`atom/mono/runtime/timeline.py` documents the `<prefix>_r<rank>_s<S>_<i>.pt`
name, the tensor layout, `s_memrealtime` at 100 MHz and unreached points
left 0; point meanings are comments in each kernel (Kimi-K3: the comments
around `TL_POINTS` in `atom/models/kimi_k3/mono/kernels/layer.py`), so names
are an argument. A cross-rank wait shows as the duration of the phase that
waits, inside each CTA, with no assumption about clocks across devices.
Rejected: one anchor shared by all ranks, which assumes `s_memrealtime` is
synchronised across devices.

**D32. Bottleneck verdict.** One of memory, compute, latency/occupancy,
synchronisation, launch/tail, chosen from the roofline side (D27), the top
stall class in the ATT summary, occupancy from the counters, and wait phases
from a mono or KTRACE timeline when present; each verdict cites at least two,
and each direction carries high or low confidence. Basis: the requirement's
L3 findings contents. Rejected: a scoring script, since inputs differ per
venue and a formula hides which evidence decided.

### 1P1D on simulated hosts (#44)

**D35. The acceptance launch.** The acceptor, not a skill, starts the
deployment with ATOM's TP-only disaggregation recipe, Mooncake over TCP, on
4 GPUs `rocm-smi` shows idle (`<G>` two per role). Per role, from
`D=/workspace/.cache/atom-profiling/pd-sim/<role>` with `log/` and
`profiler/` created, prefill's values first and decode's after the slash:

```
HIP_VISIBLE_DEVICES=<G> ATOM_HOST_IP=127.0.0.1 MC_TRANSFER_TIMEOUT=120 \
ATOM_USE_TRITON_MOE=1 ATOM_ENABLE_METRICS_DEVICE_TIMER=1 \
ATOM_DP_MASTER_PORT=29510/29710 ATOM_DP_BASE_PORT=29610/29810 \
PYTHONPATH=/workspace/aiter:/workspace/dsl_study/FlyDSL/build-fly/python_packages:/workspace/.cache/atom-profiling/pydeps/jsonschema-4.26.0 \
setsid python3 -m atom.entrypoints.openai_server --model /data/gpt-oss-120b -tp 2 \
  --host 127.0.0.1 --server-port 18110/18120 --port 18111/18121 --block-size 128 \
  --torch-profiler-dir $D/profiler \
  --kv-transfer-config '{"kv_role":"kv_producer"/"kv_consumer","kv_connector":"mooncake","protocol":"tcp","handshake_port":16301/16303}' \
  > $D/log/server.log 2>&1 &
```

Once both answer `/health`, the acceptor writes each server's
`/proc/<pid>/cmdline` and `/proc/<pid>/environ` (the pid listening on its
server port) into `$D/log/` and hands both copies to the user the role's ssh
alias logs in as:

```
for f in cmdline environ; do cat /proc/<pid>/$f > $D/log/$f; done
chown "$(ssh <role>-node id -u)" $D/log/cmdline $D/log/environ
chmod 0600 $D/log/cmdline $D/log/environ
```

then starts the router:

```
/workspace/.cache/atom-profiling/atomesh/src-b7b5ec3f2/atom/mesh/target/release/atomesh launch \
  --host 127.0.0.1 --port 18100 --pd-disaggregation --prefill http://127.0.0.1:18110 \
  --decode http://127.0.0.1:18120 --policy random --backend atom --prometheus-port 29010 \
  --disable-health-check --disable-circuit-breaker
```

and runs the A3 AIPerf command (#1, A3) with `--url http://127.0.0.1:18100
--output-artifact-dir <run>/aiperf` under
`ATOMESH_PROMETHEUS_BIN=/workspace/.cache/atom-profiling/prometheus/3.5.0/prometheus
python3 <atom_root>/.github/scripts/atomesh/observability/collect_metrics.py
--output <run>/metrics --model /data/gpt-oss-120b --prefill 127.0.0.1:18110
--decode 127.0.0.1:18120 --mesh 127.0.0.1:29010 --`. It stops each server and
the router by process group and waits until each group is empty before
reusing the ports: TP workers outlive their leader and keep the handshake
ports bound. Nothing of this lands in the repository.
Basis: code: ATOM `atom/kv_transfer/disaggregation/README.md` (TP-only mode);
`.github/scripts/atomesh/pd_server_atom.sh`, single-node layout, which gives
decode the handshake port of prefill plus prefill's TP and its own DP ports;
`mooncake_connector.py: _configure_mooncake_transport` honours
`"protocol": "tcp"`; ATOM's MoRI-IO connector hard-codes its RDMA backend,
and node-39 has no RDMA device (`/sys/class/infiniband` is empty). The
image's atomesh 0.1.0 records router TTFT for gRPC only, so report-data had
no `mesh_ttft` and D15 failed under PD; atomesh 0.2.0, built with `cargo
build --release` from a `git archive` of ATOM's `atom/mesh` at `b7b5ec3f2`
(unchanged up to `adc8f9d8e4`), exports it for HTTP PD (measured).
`ATOM_HOST_IP=127.0.0.1` keeps Mooncake on loopback, where the host's
`tcp_tw_reuse=2` reuses TIME_WAIT ports: on the host address, 8 of 12 requests
failed with "Cannot assign requested address" (measured).
`--block-size 128` and `MC_TRANSFER_TIMEOUT=120`: measured in spike #46,
the setting with the fewest transfer failures, 2 of 26 runs. Over
`ssh prefill-node` (the host user) the container's root server has another pid
and its `/proc/<pid>/environ` is unreadable (measured), hence the copies.
`cp` would keep `environ`'s mode 0400 and root owner, which the alias user
cannot read; `cat`, `chown` and mode 0600 let that user read it, measured
with `ssh decode-node wc -c` on such a copy, and keep the server's
environment from other users. The ssh steps need the aliases in the
container: `/workspace/.cache/atom-profiling/ssh/setup_sim_hosts.sh
--container` once per container start (`.claude/agent-team.local.md`).
Requirement #44 has the acceptor launch, not a skill; principle: No
generality for speculative needs. Rejected: `pd_server_atom.sh` itself, a
CI driver that also runs its own benchmark and evaluation; a launch script in
the repository, code kept for one acceptance run; `--kv_cache_dtype fp8` with
block 128, clean 3 of 3 in spike #46 but on fewer runs and fewer requests
served.

**D36. L1 on PD across hosts.** L1 asks for each instance's ssh host
(default this host), fetches the decode instance's server log from it
(D37), records `clock_offset` for this host, each instance's host and each
input's host, and names the decode instance's host in `l2_handoff.host`
for L2. AIPerf's artifact directory and the collector's output stay local
inputs: the acceptor runs both on this host. Both instances appear in
`e2e.per_instance` with their roles, which B1 and B2 read; no new key names
the deployment. Basis: code: `l1_timeline.py: breakdown` builds
`per_instance` from report-data's per-instance panels, and `roles` tells PD
from aggregated by the absence of `api_ttft`; requirement #44 B2; principle:
Change public interfaces only when the requirement does. Rejected: a
required deployment block mapping instances to hosts, a format change B2
reads nothing from.

**D37. Failure counts.** `l1_timeline.py --decode-log PATH` (repeatable)
and `--aiperf-log PATH` add `e2e.failures`, each value an integer or null:

- `kv_transfer`: distinct request ids in the decode logs' `[CONSUMER] req
  <id> failed;` and `[CONSUMER] Producer reported transfer failure for req
  <id>` lines; null when aggregated or with no decode log. Amended for the
  L1 host view (D74): every server log, both sides' lines, inside the
  window.
- `cancelled`: `cancelled=` of AIPerf's `Phase <phase> [(<kind>)] complete |
  completed=..., cancelled=...` line in `<artifact dir>/logs/aiperf.log`
  (thousands separators allowed); null with no AIPerf log.
- `empty_replies`: the phase's AIPerf records whose `error.type` is
  `InvalidInferenceResultError`.

The three overlap, and the findings prose says so: a failed KV transfer
reaches AIPerf as an empty reply or a cancellation, and ATOM also ends some
gpt-oss-120b replies with no text
([#48](https://github.com/jgong5/atom_profiling_skills/issues/48)). The whole
decode log is counted, so L1 asks for a log that covers the run alone.
Basis: Ruling (b) on #46 and principle: Upstream defects are measured, not
blocking ("a run's findings count them"), so every run reports the counts
and `REQUIRED` makes `accept.py` check them; code: ATOM
`atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py:
_complete_recv` logs the first line for every failed receive while
`ATOM_PD_FAILED_WRITE_HOLD_S` is above 0 (60 by default), including the
expiry path where the producer goes silent, and `_fail_recv` the second when
the failure is reported; `atom/metrics/scheduler.py: finish_kv_wait`
observes successful loads only, so no Prometheus series counts failures;
AIPerf 0.8.0 `aiperf/timing/phase/runner.py: _format_phase_complete` writes
the cancelled count; ATOM's console log format stamps `%H:%M:%S` only
(`atom/utils/__init__.py`), with no date or zone to place a line in the
run. Measured on spike #46's recorded runs, under `agent_scratch/46/` in
the main checkout (git-ignored): `r7/block128-timeout120.1` gives 2 KV
transfer failures, 15 cancelled, 0 empty; `r7/block128-timeout120.2`, 0, 32
and 0; its
`profile_export.jsonl` holds 8 warmup and 48 profiling records, so a
cancelled request leaves no record; `out/baseline.0` gives 19, 12 and 7, its
19 failures surfacing as the 7 empty replies and the 12 cancellations; every
AIPerf error in the spike's runs is an `InvalidInferenceResultError`.
Rejected: the prefill log's `[PRODUCER] transfer failed` lines, which miss a
failure the consumer declares after its producer goes silent; AIPerf errors
as the KV count, which cannot tell a failed transfer from #48; filtering log
lines by their stamp, wrong across midnight and time zones; the counts in
prose only, unchecked.

**D38. Two hosts on one timeline.** `l1_timeline.py --aiperf-offset-us X
--report-offset-us Y` (default 0; each the `offset_us` that `clock_offset`
recorded for the host the input came from) subtracts the offset from every
time of that input as it loads, before any comparison: AIPerf's request
times, and report-data's point times, which `means_window` and the counter
tracks use. Basis: code: `l1_timeline.py: build_timeline, means_window`
already put AIPerf (the client's clock) and report-data (the Prometheus
host's clock) on one epoch timeline and compare their times, assuming one
clock; principle: Fix shared code, not callers. Rejected: a merger of the
prefill and decode kineto traces onto one timeline, which no goal or
acceptance item asks for, since B3 opens the two windows apart.

**D39. Remote L2 window.** `l2_window.py <base_url> --host <ssh host>
--profiler-dir <path on that host> --cmdline SRC --environ SRC` selects
remote mode whatever the URL resolves to; each SRC is a local path or
`host:path` of a NUL-separated file as in `/proc`, fetched into
`inputs/<host>/`. TP, DP, PP and the profiler flag come from the fetched
command line as D18 parses it; `ATOM_PROFILER_TIMEOUT`, the profiler flags
and `server_env` from the fetched environment; `server_pid` is null.
`clock_offset(host)` is taken before the window and kept as
`capture.clock_offset`. Each poll runs one `find <root>/<rank_dir>...
-maxdepth 1 -name '*_ts_*.pt.trace.json*' -printf '%T@ %p\n'` over
`atomprof.SSH`; a `.gz` is new when its mtime exceeds the start request's
local time plus the host's `offset_us`, and finished when no `.json` of its
stem is listed. Each rank's trace is fetched with `fetch` into
`inputs/<host>/` and moved into `inputs/<host>/<rank_dir>/` before the next.
`capture.host` is required: the ssh host in remote mode, this host's name in
local mode, and for existing traces the host they came from. Basis: code:
`l2_window.py: main` reads `/proc/<pid>` and polls a local directory, and
refuses a URL that is not this host;
[#37](https://github.com/jgong5/atom_profiling_skills/issues/37) names the
same three steps; measured: the simulated hosts' servers answer on
127.0.0.1, so the URL cannot say which host serves it, and the server's
`trace_dir` is a container path (`/workspace/...`) that the ssh host sees as
`/md1/users/jgong5/...`; trace names start with the model and a time stamp
(`gpt-oss-120b_ts_20261202_124659_205.pt.trace.json.gz`), so two ranks can
share a base name; `atomprof.fetch` lands a remote file at
`inputs/<host>/<base name>`; `accept.py: check_l2` finds rank directories
anywhere under `inputs/`; one ssh takes about 3 s on node-39, well inside
`ATOM_PROFILER_TIMEOUT`. A remote mtime is stamped by the remote clock,
hence the offset. Requirement #44 B3 reads the alias host from `capture`,
whose `instance` is `127.0.0.1:<port>` here. Rejected: the profiler root
from the returned `trace_dir`, wrong whenever the server runs in a
container, as here; a destination argument on `fetch`, an interface change
for one caller; the host read from the trace paths, which a local window
does not have.

**D40. ssh in tests.** A test points `atomprof.SSH` at a fake ssh script
that drops the options and the host and runs the command locally, adding a
known offset to each stamp line where a test needs skew. `fetch`,
`clock_offset` and `l2_window.py` all run through it. Basis: requirement #44
B4 and B5 run wherever the container does, without the alias key, and
node-39's hosts share one clock (Goal 4); code: `tests/shared/test_atomprof.py`
monkeypatches `_round_trip` today, which D9 removes, so those tests move to
the fake. Rejected: tests that ssh to `prefill-node`, which fail without the
owner's key and cannot inject skew.

**D41. B3 windows under KV backpressure.** With the KV queue stalled,
decode can run no request (spike #46 Evidence: `PD backpressure: parked=32,
waiting=32, running=0`) and prefill idles once every user waits on KV. A
window whose rank x step table holds no step of the instance's kind is
reported so, as the L2 skill already does, and B3 repeats in a new run
directory; each window opens after the A3 ramp. Basis: principle: Upstream
defects are measured, not blocking; requirement #44 B3 needs one window per
instance that reaches an L3 handoff. Rejected: a lighter load for B3, whose
window would show a regime other than the one L1's handoff names.

### Overview (#61)

**D42. Reading a run.** `atomprof.findings_block(path)` returns the last
fenced json block of a findings.md (or of `<run_dir>/findings.md`) without
checking `REQUIRED`; `read_findings` becomes that call plus its check. The
generator uses `findings_block` and never validates: a key it would show
that the block lacks renders as "not recorded". Basis: measured:
`read_findings` raises on #1's acceptance runs, which #61 A3 names, because
L1's `e2e.failures` (D37) and L2's `capture.host` (D39) were added after
they were written; principle: High cohesion (one parser of the block).
Rejected: `read_findings` as is, which fails A3; a copy of `_JSON_BLOCK` in
the generator, a second parser of one format.

**D43. What the page reads.** Each run's block, and its prose: findings.md
up to the last json fence. L1's `inputs/report-data.json`. A summary file
only through a path the block names and only for what the block lacks,
which today is L3 standalone's `pipeline.ktrace_summary` (phase totals;
read for any venue since D102).
L3's `inputs/l2_findings.md`, for D45. Nothing else. Basis: #61 Goal 2
limits content to what the runs wrote; code: the findings steps of
`skills/l1-serving/SKILL.md`, `skills/l2-forward-step/SKILL.md` and
`skills/l3-kernel-pipeline/SKILL.md` copy `l1_breakdown.json`,
`l2_steps.json`, the rank breakdown and the ATT summary into the block,
while the standalone venue records only the path of `ktrace_summary.json`.
Rejected: reading every layer's summary files, a second reader of data the
block carries, by file names no block contract fixes.

**D44. Generator.** `skills/overview/overview.py --lang zh|en --out <dir>
RUN_DIR...`, standard library only. Each run's layer is its block's
`layer`; a run with no findings.md, no parseable last block, or a layer
other than l1, l2, l3 stops the generator with one line per run. It writes
`<out>/overview.html` and `<out>/inputs.json`, `{"lang": ..., "runs":
[...]}` with each run's path relative to `<out>`, and links every file it
names relative to `<out>`. Runs are ordered by layer, then path. The page
holds no generation time, random id or path of the generating host; values
the runs recorded, such as `meta.model` or an anomaly's times, appear as
recorded. Numbers the generator computes have fixed precision, so the
same runs give the same bytes in any argument order.
The SKILL.md passes `--out ./atomprof_runs/overview-<UTC stamp>/` (D5's
naming). Basis: the owner's build decisions on #62 (a deterministic
generator, `--lang`, `inputs.json`); #61 Goal 5; code:
`l1_timeline.py` likewise takes `--out` from the skill. Rejected: a flag
per layer (`--l1 DIR`), which can only disagree with the block's `layer`; a
generation time on the page, which breaks byte equality while the directory
name already carries the time.

**D45. Same analysis.** Pairs, each a match, a mismatch or not checked:

- each L2 run against the chosen L1 runs: a match when its
  `capture.l1_baseline_forward_ms` equals (`==`) some L1 run's
  `l2_handoff.baseline_forward_ms`, a mismatch when it differs from all,
  not checked when either side is null or absent;
- each L3 run against the chosen L2 runs: a match when its
  `inputs/l2_findings.md` is byte-equal to some L2 run's `findings.md`, a
  mismatch when it differs from all, not checked when the file is absent.
  With L1 chosen but no L2, the `capture.l1_baseline_forward_ms` of the
  block in `inputs/l2_findings.md` is compared with L1 as above.

The page result is `mismatch` when any pair mismatches, else `one` when
every pair matched, else `partial`; `none` when no pair exists (one layer
chosen). The summary shows the result and every pair with both values as
recorded: each number by `repr`, which prints any two different floats
differently, so a mismatched pair cannot print equal.
Basis: the owner's build decision on #62 fixes the two comparisons; code:
`skills/l2-forward-step/SKILL.md` (Inflation) copies L1's
`baseline_forward_ms` into `l1_baseline_forward_ms`, and
`skills/l3-kernel-pipeline/SKILL.md` (In-situ venue) copies
`<l2>/findings.md` to `inputs/l2_findings.md`, so a match is exact.
The first rests on the agent copying the number unrounded:
`l2_window.py: main` leaves `l1_baseline_forward_ms` null for the skill to
fill, so a copy rounded to 20.9 reads as a mismatch, with both values on
the page. T10 adds "unrounded" to that SKILL.md step. Measured: #1's runs match on both pairs (20.903859027413233 on both sides;
the two findings files `cmp` equal), #44's decode window matches its L1
(11.073229307169884), and its prefill window holds null because L1 handed
L2 the decode instance. Rejected: a relative tolerance such as 0.1%, which
two L1 runs of one deployment can fall within, where a copied value needs
none; instance membership (`capture.instance` among L1's instances), which
cannot tell two deployments on the same `127.0.0.1:<port>` apart and is not
a field the owner named; comparing at the shorter value's printed
precision, under which a copied 20.9 matches every L1 baseline from 20.85
to 20.95, a tolerance like the first. Not checked is not a mismatch: low
confidence (see below).

**D46. What the page shows.**

| Part | Content, from the block unless named |
|---|---|
| Summary | each run: layer, relative link, deployment (L1: `report-data.json` `meta.model` and `meta.instances`; L2: `capture.instance`, `capture.host`, `l3_handoff.tp`; L3: `run.venue`, `run.arch`); the verdicts in layer order (`forward_verdict.verdict`, `kernel_verdict`, `verdict.class`); D45's result and pairs; every run's `intrusions` |
| L1 | TTFT split (`e2e.ttft_split_ms`) as a stacked bar; ITL against batch size (`e2e.itl_vs_batch`); `e2e.throughput` and `e2e.failures`; `e2e.per_instance`; `anomalies`; `clock_offsets`; the time series (D47) |
| L2 | per rank: mean step, compute, collective and wait, straggler, dummy share (`rank_steps`); `breakdown.categories` shares as bars, with `launch_gap_share`; `breakdown.top_kernels`; `capture.inflation`; `l3_handoff` |
| L3 | `run.consistency`, `run.perturbation`; `pipeline.att.stall_share` as bars; `pipeline.att.hotspots`; `pipeline.counters`; `pipeline.roofline`; `verdict.evidence`, `directions`; with `pipeline.ktrace`, in any venue, the KTRACE part (D102), which holds the phase-totals bars from `pipeline.ktrace_summary` |
| Every run | the findings prose, verbatim in `<pre>` inside a closed `<details>`; `viewers` as relative links with `open_with` |

Basis: #61 Goal 2. Rejected: rendering the prose's Markdown as HTML, a
renderer the standard library lacks, where Goal 2 asks for it verbatim.

**D47. Charts.** Inline SVG with no script: each bar, point or band holds a
`<title>` with its label and value, which the browser shows on hover; each
run section and each prose block folds with `<details>`. L1's time series
is one small chart per report-data panel present among `decode_itl`,
`decode_batch_size`, `<role>_gpu_forward`, `<role>_queue_time` (each its
`mean`), `pd_kv_transfer` (`mean`), `decode_queues` (`waiting_kv`) and
`mesh_ttft` (`mean`), one line per instance through
`l1_timeline.py: bundles` and `points`, imported, over `meta.start` to
`meta.end`, with every L1 anomaly window shaded on every chart. A panel the
file lacks is skipped, so the aggregated and PD cases need no branch.
Basis: the owner's build decisions on #62 (inline SVG, hover values,
folding; the metric list); measured: #1's report-data has
`standalone_gpu_forward`, `standalone_queue_time`, `decode_itl` and
`decode_batch_size`, and #44's adds the prefill and decode variants,
`pd_kv_transfer`, `decode_queues` and `mesh_ttft`; reference: MDN on
[SVG `<title>`](https://developer.mozilla.org/en-US/docs/Web/SVG/Element/title),
shown as a tooltip, and
[`<details>`](https://developer.mozilla.org/en-US/docs/Web/HTML/Element/details);
principle: KISS (use what the project has: `bundles` is the one reader of
the panel layout). Rejected: JavaScript tooltips and toggles, code the
tests cannot run for what the browser does; shifting report-data points by
L1's clock offsets, which the block does not tie to a host and which D9
keeps far below one 5 s report step.

**D48. Language.** One dict in `overview.py` maps each key to its Chinese
and English string: every heading, label, table header, result phrase and
"not recorded". Each fixed string sits in an element with
`data-t="<key>"`, and `<html lang>` is `--lang`. Identifiers, values,
units and the prose stay as written. Basis: #61 Goal 4; the prose may be in
either language (#1's findings are English, #61 A3's page Chinese), so only
a mark tells fixed text apart for D49. Rejected: a separate strings file,
which the checker can import from the module instead.

**D49. `tools/accept.py overview <dir>`.** `main` routes `overview` to
its own `check_overview(dir)` before the layer dispatch, since `check`
reads `<dir>/findings.md` before it calls a `CHECKS` entry and an overview
directory has none; the usage line lists `overview` beside the layers.
`check_overview` checks:

1. `inputs.json` parses, and each run it names is a directory with a
   findings.md;
2. `overview.html` exists and loads nothing: every element is one the
   generator writes and every attribute one it writes, both allowlists in
   `accept.py` (the SVG elements are shapes, `<text>` and `<title>`; no
   `<image>`, `<use>`, `<feImage>` or `<foreignObject>`; no `style` or
   `on*` attribute); `href` appears only on `<a>`, as a relative path with
   no scheme and no leading `/`; the `<style>` text is drawn from a
   character allowlist in `accept.py` (ASCII letters, digits, whitespace
   and `# . , : ; { } % - _ > * [ ] =`), so it holds no quote, backslash,
   `@` or `(`, and the generator writes colours in hex. Without `(` no CSS
   function such as `url()` or `image-set()` exists, without `@` no
   `@import`, and without a backslash no escape spells either. The page
   holds no self-closed tag, comment, CDATA section, processing instruction,
   declaration but `<!DOCTYPE html>`, or end tag but `</name>` with a
   lowercase name: the generator writes none, and a browser can end each at
   a different place than `html.parser`, so markup the parser counts as
   inside one can load in the browser. So neither an http or https resource
   nor a second file loads;
3. a `<section data-run="<path>" data-layer="<layer>">` per run in
   `inputs.json`;
4. the `data-result` of `#same-analysis` equals D45's result recomputed
   from the runs, and the page holds one `result_*` sentence, that result's;
5. `<html lang>` equals `inputs.json`'s `lang`, and each `data-t`
   element's text equals that key's string in that language.

It parses HTML with `html.parser`, imports D45's rule and D48's dict from
`skills/overview/overview.py` by path, prints one line per failed check and
exits 1. Basis: the owner's build decision on #62 lists the checks; #61 A3
asks exit 0 to mean the page reports one analysis, which only a
recomputation shows; code: `accept.py: main` dispatches on the first
argument, `accept.py: check` reads and validates the findings block before
any `CHECKS` entry, and the module imports `atomprof` by path. Rejected: an
entry in `CHECKS`, which `check` never reaches without a findings.md;
a list of refused attributes, elements and CSS tokens, which misses SVG's
`href` and `xlink:href` on `<image>`, `<use>` and `<feImage>`, and CSS
`image-set("https://...")` or an escaped `u\72l(` (principle: Make
illegal states unrepresentable; fail fast, whose inputs pass a list of
what is read); taking the allowlists from `overview.py`, where a
generator change would widen its own check;
checking only that
a result is present, which passes a page calling mismatched runs one
analysis; scanning the text for `http`, which trips on prose and on
`open_with` values such as `Perfetto UI (https://ui.perfetto.dev)`.

**D50. The skill.** `skills/overview/SKILL.md`, name
`atom-profiling-overview`, says only: which runs (the user names the
layers; run directories the layer skills wrote in this session, else the
newest `./atomprof_runs/<layer>-*` per named layer, or directories the user
names, listed for the user to confirm; a layer may give several runs);
where each layer's outputs are and their format (D43); what goes on the
page (D46); and the commands: the generator with the user's language and
D44's `--out`, then `accept.py overview`, then the page's path. Its
description names the request in both languages ("overview", "summary
page", "whole performance picture", "总览", "汇总"). Each layer SKILL.md's
last step (L1's and L2's Check step, L3's Verdict and findings section and
its standalone venue's last step) gains one line: when two or more layers
have run in this session, tell the user `atom-profiling-overview` can put
them on one page. Basis: the owner's build decision on #62 (a thin skill);
#61 Goals 1 and 6; D4 keeps a skill's script beside its SKILL.md.
Rejected: the generator searching for runs itself, which would choose
silently what Goal 1 has the user confirm; the generator under `tools/`,
which holds the acceptance checker.

**D51. Overview tests.** `tests/overview/`, its conftest putting
`skills/overview`, `skills/l1-serving` and `shared` on `sys.path`, writes
synthetic runs (an L1 with a small report-data.json and an anomaly, two L2
runs, an L3 whose `inputs/l2_findings.md` copies one L2's findings) and
covers: a Chinese and an English page (`lang`, `data-t` text); a layer with
two runs; a mismatched choice; a null baseline giving `partial`; equal bytes
for the runs in two orders; a block lacking optional keys still renders.
`tests/tools/test_accept.py` gains a generated page that passes and one
broken page per D49 check, check 2's twice: an inline SVG
`<image href="https://...">`, and a `<style>` holding
`image-set("https://...")`. Basis: #61 A2; D34. Rejected: fixtures
copied from the acceptance runs, megabytes of traces for fields a few lines hold.

### Checker, tests, gate

**D33. `tools/accept.py <layer> <run_dir>`.** Checks `REQUIRED[layer]`, then
the artifacts the block names: l1, the timeline parses, holds AIPerf `X`
events and `C` counter events, every `ts` lies in 1e15-1e17 (epoch
microseconds), `intrusions` holds no `window` entry, each clock offset has a
method; l2, one trace per rank directory D18 derives under `inputs/`, no `ATOM_PROFILER_*` flag set to 1,
when `capture.window` is set a polluted interval with start before end, else
no `window` entry in `intrusions`, a rank x step row per rank, an L3 handoff with
kernel and shapes, its grid and block positive integers unless null, and
every `server_env` value under a name `redact_env()` matches equal to `<redacted>`; l3, by venue, in-situ and
in-service need the stats CSV of the picked dispatch, non-empty hotspots and counters and a
consistency result,
standalone needs a repro command and, when `ktrace` is set, a `.pftrace.gz`
that gunzips (amended by D101: any venue's `ktrace` object); every layer needs viewers whose paths exist. It prints one line
per failed check and exits 1. Basis: A3-A6 list what the findings hold.
Rejected: key presence only, which passes a findings file naming a timeline
that does not exist. Amended for the L1 host view (D82): `l1` with `host`
checks the Perfetto timeline and the block; `sysprof` goes.

**D34. Tests and gate.** pytest under `tests/` (`tests/shared/`,
`tests/tools/`, one directory per skill) on small synthetic fixtures the tests
write: AIPerf records, a report-data.json, a two-rank kineto trace with step
labels, a mono `.pt`, a stats CSV, a SQLite db with the rocpd `kernels` and `pmc_events` columns L3 reads, good and broken run directories for
`accept.py`. Tests of `l1_timeline.py` and `l2_steps.py` run ATOM's
converter and trace helpers from ATOM_ROOT, so they exercise code the PRs do
not add. No test needs a GPU. `gate_task` becomes `python3 -m pytest tests -q`
(A2), set in `.claude/agent-team.md` by T1. Basis: A2 fixes the command;
rules.md bars tests on prose; code: the container's `python3` is
`/opt/venv/bin/python3` with torch. Rejected: committed real traces as
fixtures; `_on_trace_ready` chunks its gzip because a trace JSON can reach
about 30 GB.

## Simpler alternative

Skills as prose only: three SKILL.md files and recipes, with the agent writing
throwaway code per run and no scripts beyond `tools/accept.py`. It fails A7,
which needs a converter that `pytest -k mono` selects, and A2 can then test
nothing but the checker; A3's epoch-aligned timeline would be rebuilt by hand
each run, against principle: Reuse existing code and dependencies first. A
single skill with three sections fails Goal 1 and A1 (exactly three skills,
no router).

For #44: no remote window and no counts in code. L2 reaches a remote server
through the existing-traces path, with the agent opening the window by hand
over ssh, and the agent reads the failure counts from the logs into prose.
It fails B3, where L2 opens the window, and B1 as ruled on #46, whose counts
belong in the L1 findings every run, a key `accept.py` can check (principle:
Upstream defects are measured, not blocking).

For #61: no generator. The SKILL.md tells the agent to write the page by
hand from the blocks each run. It fails the owner's build decisions on #62
(a deterministic generator tested on synthetic runs) and #61 A2, whose
page cases would have no code to test. A generator that only concatenates
each findings.md into one page, with no charts and no same-analysis rule,
fails #61 Goals 2 and 3.

## Low confidence

- **D16 anomaly factor 2x over the run median.** A reporting heuristic: no
  ground truth labels which windows are anomalous, so no measurement settles
  it. The agent reviews each window before it enters findings.
- **D20 cut-offs (10% straggler, 20% gaps, top 5 over half).** Heuristics
  for verdict words; the findings carry the underlying numbers, so a wrong
  word is visible and the numbers stay right. No measurement defines a
  correct cut-off.
- **D28 duration band 0.5x-2x.** The band compares an eager one-step run
  with the served instance (often CUDAGraph, under load), whose gap varies
  per kernel and regime; no measurement fixes a band for kernels not yet
  profiled. It only decides whether the verdict is marked unconfirmed, and
  both durations are always reported.
- **D45 a pair with no field to compare is "not checked", not a
  mismatch.** #61 Goal 3 asks the page to say when runs may not belong,
  judged from fields; a null field judges neither way, and #61 A4's own
  prefill window holds one. Reading null as "may not belong" is the
  stricter rival, and choosing between them is the owner's preference, not
  a measurement. The page lists every pair not checked, with the null
  field, so either reading is visible.

## Dependencies

Spike [#7](https://github.com/jgong5/atom_profiling_skills/issues/7),
closed by spike PR [#9](https://github.com/jgong5/atom_profiling_skills/pull/9)
at `c6a2af2`, unmerged (`refs/pull/9/head` keeps the scripts). Result:
whole-tree `rocprofv3 --kernel-trace --pmc --att` with `-o run_%pid%`, the
`rocm-smi` index for `--att-gpu-index` and `ATOM_SHUTDOWN_TIMEOUT_S=600`
collects rank 0's decoded ATT and PMC from the gpt-oss-120b TP4 one-step
engine with a clean exit, 5 of 5 runs; `--attach` failed. D22, D23, D24,
D25a, D27 and D28 rest on it.

Spike [#11](https://github.com/jgong5/atom_profiling_skills/issues/11),
closed by spike PR [#13](https://github.com/jgong5/atom_profiling_skills/pull/13)
at `6e3be5f`, unmerged (`refs/pull/13/head` keeps the scripts). Result:
`--kernel-iteration-range [N]` traces a later dispatch with ATT and PMC on
rank 0, N the 1-based per-process count of that `kernel_id`'s dispatches;
`[37]` caught the prefill's `_moe_gemm_a16w4` after the warmup's 36, 5 of 5
runs. `--max-num-batched-tokens` traces the warmup's dummy dispatch,
`--selected-regions` loses PMC, `--att-consecutive-kernels` never reaches a
later dispatch. With `--pmc`, rank 0 intermittently aborts and the tree
hangs ([#12](https://github.com/jgong5/atom_profiling_skills/issues/12),
backlog). D24's range, timeout and retry and D25a rest on it.

Spike [#39](https://github.com/jgong5/atom_profiling_skills/issues/39),
closed by spike PR [#40](https://github.com/jgong5/atom_profiling_skills/pull/40)
at `f954c8a`, unmerged (`refs/pull/40/head` keeps the scripts). Result:
corpus-text prompts and output length 16, reading the decodes before the
last, put both decode `_moe_gemm_a16w4` grids within D28's band in 10 of 10
runs, eager or CUDAGraph; random token ids at output length 2 did not. D22,
D25a and D28 rest on it.

Spike [#46](https://github.com/jgong5/atom_profiling_skills/issues/46),
closed by spike PR [#47](https://github.com/jgong5/atom_profiling_skills/pull/47)
at `176bafb`, unmerged (`refs/pull/47/head` keeps `spike/pd_load.py`, which
launches the deployment D35 describes). Result: no launch setting tried
serves the A3 load on single-node 1P1D over Mooncake TCP free of KV transfer
failures in every run; `--block-size 128` with `MC_TRANSFER_TIMEOUT=120`
failed transfers in 2 of 26 runs. Ruling (b) on #46 keeps the A3 load and
has B1 count the failures. D35, D37 and D41 rest on it. Its upstream
findings are backlog issues
[#48](https://github.com/jgong5/atom_profiling_skills/issues/48) (empty
replies) and [#49](https://github.com/jgong5/atom_profiling_skills/issues/49)
(the KV transfer time).

No sync issue: this repository forks no upstream, and every ATOM interface
used exists at `adc8f9d8e4`; atomesh 0.2.0 is built from that checkout's
`atom/mesh` (D35).

#61 needs no spike and no sync issue: the overview reads only files the
layers already write, and every fact it rests on was read from the
acceptance runs of #1 and #44.

## Summary

**Deliverable.** One plugin, `atom-profiling`, served from this repository as
its own marketplace: three independent skills, a shared conventions document,
the shared module, the scripts of each layer, `tools/accept.py`, README and
tests. For #44: clock offsets in one ssh session, two-host merging and
failure counts in L1, the corrected PD routing share, and L2's remote window,
validated on a 1P1D deployment the acceptor launches (D35). For #61: the
fourth skill, `atom-profiling-overview`, its generator and tests,
`atomprof.findings_block`, `accept.py overview`, and four skills in the
plugin.

**Scope and non-goals.** As #1. In addition: no installer code (D10), no
OTLP converter (D14), no counter-measured roofline (D27), no change to
ATOM or FlyDSL checkouts (D22, D30). For #44: as its requirement; no launch
script in the repository (D35), no multi-host kineto merge (D38), no L3
change. For #61: as its requirement; in addition no script on the page
(D47), no Markdown rendering (D46), no change to any findings block (D42
only reads them).

**Change per file.**

| File | Content | Task |
|---|---|---|
| `.claude-plugin/marketplace.json` | D1 | T1 |
| `README.md` | install, the three skills, where runs go | T1 |
| `shared/conventions.md` | D5-D11: run dir, findings, `REQUIRED` pointer, ATOM_ROOT and the ATOM files read with fallbacks, `host:path`, clocks, dependencies, timeline naming | T1 |
| `shared/atomprof.py` | `atom_root`, `fetch`, `clock_offset`, `read_findings`, `REQUIRED` | T1 |
| `tools/accept.py` | D33 | T1 |
| `skills/*/SKILL.md` | frontmatter (name, description); body pointing at the conventions | T1 |
| `.claude/agent-team.md` | `gate_task: python3 -m pytest tests -q` | T1 |
| `tests/shared/`, `tests/tools/` | atomprof and accept.py | T1 |
| `skills/l1-serving/` SKILL.md body, `recipes.md`, `l1_timeline.py` | D12-D16 | T2 |
| `tests/l1_serving/` | builder and anomalies on fixtures, through ATOM's `build_trace` | T2 |
| `skills/l2-forward-step/` SKILL.md body, `recipes.md`, `l2_window.py`, `l2_steps.py` | D17-D21 | T3 |
| `tests/l2_forward_step/` | window against a stub HTTP server; steps and breakdown through ATOM's trace helpers | T3 |
| `skills/l3-kernel-pipeline/l3_mono_timeline.py`, `tests/l3_kernel_pipeline/test_mono_timeline.py` | D31 | T4 |
| `skills/l3-kernel-pipeline/` SKILL.md body, `recipes.md`, `l3_one_step.py`, `l3_att_summary.py`; `tests/l3_kernel_pipeline/` | D22-D30, D32 | T5 |
| `shared/atomprof.py` `SSH`, `clock_offset`; `shared/conventions.md` Clocks | D9, D40 | T6 |
| `tests/shared/test_atomprof.py` | fake ssh; offset and warning under injected skew; the `_round_trip` tests move to the fake | T6 |
| `skills/l1-serving/l1_timeline.py` | D15 routing and `--chunked-transfer`, D37 `--decode-log`, `--aiperf-log`, D38 offsets | T7 |
| `shared/atomprof.py` `REQUIRED["l1"]`; `shared/conventions.md` ATOM files read | `e2e.failures` (D37); `mooncake_connector.py` and AIPerf's log line with fallbacks | T7 |
| `skills/l1-serving/` SKILL.md, `recipes.md` | D15, D36, D37: hosts, the decode log, AIPerf's artifact directory, the counts in findings, the chunked-transfer check | T7 |
| `tests/l1_serving/`, `tests/tools/`, `tests/shared/` | counts on synthetic logs and records; two-host merge under `-k skew`; findings fixtures gain `e2e.failures`; the PD split test's routing follows D15 on both paths | T7 |
| `skills/l2-forward-step/l2_window.py`, SKILL.md, `recipes.md`; `shared/atomprof.py` `REQUIRED["l2"]` | D39 | T8 |
| `tests/l2_forward_step/test_l2_window.py`, `tests/tools/` | remote window through the fake ssh against the stub server; findings fixtures gain `capture.host` | T8 |
| `shared/atomprof.py` `findings_block`, `read_findings` | D42 | T9 |
| `skills/overview/overview.py` | D43-D48 | T9 |
| `tests/overview/`, `tests/shared/test_atomprof.py` | D51; `findings_block` on a block `read_findings` rejects | T9 |
| `tools/accept.py`, `tests/tools/test_accept.py` | D49, D51 | T10 |
| `skills/overview/SKILL.md` | D50 | T10 |
| `skills/l1-serving/SKILL.md`, `skills/l2-forward-step/SKILL.md`, `skills/l3-kernel-pipeline/SKILL.md` | D50: the overview line in each last step; D45: L2's Inflation step copies `baseline_forward_ms` unrounded | T10 |
| `.claude-plugin/marketplace.json`, `README.md` | D1: `./skills/overview` listed, the overview in the plugin description and the skill table | T10 |

**Tasks.** Each is one PR; estimates are weighted lines (rules.md).

| Task | Depends on | Named result | Code | Tests |
|---|---|---|---|---|
| T1 scaffold | none | A1 lists the three skills; A2 green | 650 | 250 |
| T2 L1 | T1 | A3: `accept.py l1` exits 0 on the local deployment | 450 | 150 |
| T3 L2 | T2 (A4 needs A3's baseline) | A4: `accept.py l2` exits 0 | 550 | 200 |
| T4 mono converter | T1 | A7: `pytest tests -q -k mono` selects and passes | 90 | 70 |
| T5 L3 | T3 (A4's handoff), T4 | A5 and A6: `accept.py l3` exits 0 on both run dirs | 550 | 200 |
| T6 clock offsets | none | `pytest tests -q -k skew` selects the offset tests and passes; `clock_offset("decode-node")` on node-39 within 1 ms of 0, no warning | 50 | 60 |
| T7 L1 on PD | T6 | B1 and B2 on the D35 deployment: `accept.py l1` exits 0, the findings show both instances, a KV wait, offsets for `prefill-node` and `decode-node`, and the counts; on spike #46's `agent_scratch/46/r7/block128-timeout120.1` in the main checkout (git-ignored; `decode.log`, `aiperf/logs/aiperf.log`, `aiperf/profile_export.jsonl`), counts 2, 15 and 0; B4 | 120 | 100 |
| T8 remote L2 window ([#37](https://github.com/jgong5/atom_profiling_skills/issues/37)) | T6 | B3: `accept.py l2` exits 0 for a decode and a prefill window, each `capture.host` its alias; the PR records how many runs each took (D41) | 130 | 90 |
| T9 overview generator | none | #61 A2's page cases pass: a Chinese and an English page, a layer with two runs, a choice reported as `mismatch`; and `overview.py` on #1's three runs writes a page with result `one` | 450 | 250 |
| T10 overview skill, checker and plugin | T9 | #61 A1 lists four skills; #61 A3 and A4: `accept.py overview` exits 0 on the pages an agent following the skill wrote, A3's result `one` | 200 | 100 |

**Acceptance trace.**

| Item | Design part |
|---|---|
| A1 | D1, T1 |
| A2 | D34, every task's tests |
| A3 | S1; D5-D9, D12-D16, D33; T2 |
| A4 | S2; D17-D21, D33; T3 |
| A5 | S3; D22-D28, D32, D33; T5 |
| A6 | S4; D29, D30, D33; T5 |
| A7 | S5; D31, D34; T4 |
| Goal 2 remote inputs, backlog #3 | S6; D8, D9 |
| Goal 4 in-service, backlog #4 and #5 | S5; D31, D24-D26, D25b |
| #44 B1 | S8, S9; D35, D37; T7 |
| #44 B2 | S9; D9, D15, D36-D38; T6, T7 |
| #44 B3 | S10; D18, D39, D41; T8 |
| #44 B4 | S11; D9, D38, D40; T6, T7 |
| #44 B5 | S7; D34, D40; T6-T8 |
| #44 Goal 1 real PD, Goal 2 simulated hosts | S8-S10; D35, D36, D39 |
| #44 Goal 3 remote window, Goal 4 clock skew | S10, S11; D9, D38-D40 |
| #61 Goal 1 the skill and choosing runs | S12, S13; D44, D50; T9, T10 |
| #61 Goal 2 self-contained page and its contents | S12; D42, D43, D46, D47, D49 (check 2); T9 |
| #61 Goal 3 same analysis | S12-S14; D45, D49 (check 4); T9 |
| #61 Goal 4 language | D48, D49 (check 5); T9 |
| #61 Goal 5 overview run directory, `inputs.json`, relative links | S12; D44; T9 |
| #61 Goal 6 discovery | S15; D50; T10 |
| #61 A1 four skills | S7; D1, D50; T10 |
| #61 A2 tests | S7, S14; D51; T9, T10 |
| #61 A3 #1's runs, Chinese, one analysis | S12; D42, D45, D49; T10 |
| #61 A4 #44's runs, English, two L2 instances | S13; D45, D47, D49; T10 |

## L1 host view (#83)

[#83](https://github.com/jgong5/atom_profiling_skills/issues/83) folds the
system profile (`skills/sysprof`, `atom-system-profile`, PRs #77-#81) into
L1 as its host view: one skill, every profiling function kept, nothing
needed beyond ATOM and AIPerf, and simpler code. Its goals, acceptance
items A1-A13 and the owner's design input live there and are not restated;
below they are written #83 A1 and so on. The owner's design input binds
this section. These decisions replace D52-D56, which described sysprof as a
skill of its own with attach and launch modes; D8, D9, D10, D11 and D12
carry amendments that point here.

Code facts below were checked at origin/main af4f56c, whose `skills/sysprof`
is bb41f47's, and at ATOM ec32e2b0e (ROCm/ATOM main with #4348 and #4369
merged, the checkout `import atom` loads on the acceptance host). `<sp>`
stands for `skills/sysprof/src/atom/sysprof` and `<rt>` for
`skills/sysprof/runtime`, their paths at that commit. After the move the
runtime is `skills/l1-serving/runtime/` and the analysis package
`skills/l1-serving/hostview/` (D57).

### Scenarios

#### H1. Default host view during a live load (#83 Goals 1, 3, 4; A6)

```mermaid
sequenceDiagram
  participant A as L1 skill (agent)
  participant R as hostview record
  participant H as each host (agent, observers)
  participant P as AIPerf (user)
  participant Y as hostview analyze
  A->>A: ask inputs, hostview init, one consent (D67)
  A->>A: install perfetto, trace_processor if missing (D88)
  A->>R: record run_dir --spec --aiperf-dir --confirm, in the background (D65)
  R->>H: install runtime, clocks, node sampler, scraper (D59, D63, D68)
  P->>P: user starts the load
  R->>H: profiling phase seen in aiperf.log: collectors start
  R->>H: phase complete: collectors and observers stop, end clocks, log slices, pack
  A->>A: l1_report.py: scrape to inputs/report-data.json (D71)
  A->>Y: analyze run_dir
  Y->>A: l1_timeline.pftrace.gz, card, verdict, host.json with l2_target (D81, D84)
  A->>A: l1_timeline.py reads artifacts/host/host.json (D72)
  A->>A: findings.md with host block, then accept.py l1 (D82)
```

No server is started or restarted and no Prometheus is used; the servers
carry no `ATOM_SYSPROF_` variable, so `host.spans` is false.

#### H2. Span mode (#83 Goal 4; A7)

```mermaid
sequenceDiagram
  participant A as L1 skill (agent)
  participant U as user
  participant S as ATOM servers
  participant R as hostview record
  A->>U: hostview env prints the hook environment
  U->>S: restart servers with it
  A->>R: record, each server's launch snapshot shows the hook armed
  S->>R: hook drains spans and tracepoint notes (D60)
  R->>A: host.spans true, tp_state armed, records_lost 0
```

#### H3. A past run, no host data (#83 design input)

```mermaid
flowchart TD
  I["inputs: AIPerf dir, report-data.json or a Prometheus URL"] --> T["l1_timeline.py (no host.json)"]
  T --> J["artifacts/l1_timeline.json.gz is timeline"]
  T --> F["findings.md without host"]
  F --> O{"forward_verdict"}
  O -->|"outside"| R["findings recommend recording the host view"]
  O -->|"inside"| E["as before #83"]
```

#### H4. Servers on other hosts (#83 design input)

```mermaid
sequenceDiagram
  participant R as hostview record (L1 host)
  participant X as exec prefix (ssh, docker exec)
  participant G as installed agent on the host
  R->>X: install_file puts the runtime in the run dir (D59)
  R->>X: agent stamp-loop: clock at start (D68)
  R->>X: agent observers-start, collect-start (OBSERVERS rows)
  X->>G: argv only, unsafe values on stdin (exec_argv)
  R->>X: agent collect-stop, observers-stop
  R->>X: agent stamp-loop: clock at end
  R->>X: log slices on the mean offset, pack (tar on stdout)
```

#### H5. Every kept function on the run (#83 Goal 2; A3, A4)

```mermaid
flowchart LR
  D["run_dir (inputs, host)"] --> E["hostview export: one pftrace"]
  E --> C["card"]
  E --> V["verdict"]
  E --> Q["query, serve"]
  E --> K["capacity, sessions, storeload"]
  D --> M["compare run_dir_a run_dir_b (D83)"]
  E --> G["golden: trace_canon digest (D87)"]
```

#### H6. One definition (#83 Goal 5; A5)

```mermaid
flowchart TD
  L["l1_timeline.py: phase_span, failures (D73, D74)"] --> B["L1 e2e"]
  L --> W["trace atom_window slice and KV-failure count"]
  W --> S["SQL views: atom_stage_fr, fed floor, collapse and degraded minutes, start-stamped intervals (D75, D77, D78)"]
  T["thresholds.sql (D76)"] --> CARD["card.sql findings"]
  T --> VER["verdict criteria (D79)"]
  S --> CARD
  S --> VER
```

#### H7. A missing input (#83 A9)

```mermaid
flowchart LR
  X["ATOM build without a #4369 family, or no tracepoints"] --> CV["coverage status: not measured: needs metric (ROCm/ATOM#4369)"]
  CV --> CR["card row prints the status"]
  CV --> VJ["criterion: not judged, terms named"]
  CV --> HB["host.missing lists input and status"]
```

#### H8. A role or a criterion added (#83 A10)

```mermaid
flowchart LR
  RR["catalog ROLES row (D70)"] --> CS["collector selection and rate"]
  RR --> PN["export process name and role= label"]
  PN --> PS["procs.sql atom_process"]
  CC["criteria.py CRITERIA row (D79)"] --> OR["verdict order"]
  CC --> ST["status and not judged terms"]
  CC --> OU["verdict.md and verdict.json"]
```

#### H9. The overview and the L2 hand-off (#83 A11, design input)

```mermaid
flowchart LR
  V["verdict: binding stage, or the slow node of criterion D6"] --> T["host.l2_target (D84)"]
  T --> H["l2_handoff: role, instance, reason"]
  B["findings host block"] --> O["overview.py host part (D85)"]
  O --> A["accept.py overview checks it"]
```

#### H10. austin measured (#83 A8)

```mermaid
flowchart TD
  AB["alternating AIPerf runs, austin on and off"] --> D["request-rate change and 95% interval"]
  D --> Q{"under 1% and the interval includes 0"}
  Q -->|"yes"| DF["OBSERVERS austin row: default"]
  Q -->|"no"| SP["OBSERVERS austin row: spans_only"]
  DF --> SK["SKILL.md states the figures"]
  SP --> SK
```

#### H11. One skill, nothing removed survives, docs, gate (#83 A1, A2, A12, A13)

```mermaid
flowchart LR
  MV["git mv into skills/l1-serving (D57)"] --> DUP["one runtime copy (D58)"]
  MV --> DEL["kit, attach, launch, site hooks deleted (D65)"]
  DOC["principles.md, design.md, conventions.md, README, marketplace"] --> A12["A1 and A12 greps"]
  DEL --> A2["A2 grep"]
  DUP --> A1["A1 sha1 check"]
  T["hermetic tests: fake sysfs, no systemd (D80, D87)"] --> A13["gate green, no atom-sysprof unit"]
```

### Decisions

Each names its basis and its strongest rejected alternative.

#### Module boundaries

**D57. Layout and package.** `skills/l1-serving/runtime/` holds everything
that runs inside a server or on a host (hook, catalog, collector, austin
tap, node sampler, gpuclk sampler, scraper, agent), stdlib only;
`skills/l1-serving/hostview/` holds the recorder and the analysis, run as
`python3 -m hostview <command>` with `PYTHONPATH=<skill-dir>:<perfetto
dir>`; tests live in `tests/l1_serving/`. `<sp>/../__init__.py`, the empty
`atom` package, goes, and so does `<sp>/aiperf_log.py`: `shared/aiperf_log.py`
is the only copy (design input). Basis: D4 (scripts beside SKILL.md, tests in
`tests/<skill_dir>/`); #83 Goal 6 (no package named `atom`); code:
`skills/sysprof/SKILL.md` Setup says `<skill-dir>/src` holds an empty
`atom` package that hides ATOM's, and `tests/sysprof/conftest.py:
sysprof_importable` swaps it in and out per module. Rejected:
`shared/hostview/`, since `shared/` holds what every layer uses (D3) and
only L1 uses this.

**D58. One runtime copy.** `runtime/` is a flat directory of top-level
modules; `hostview/__init__.py` puts it on `sys.path`, and the analysis
imports the catalog, the drain format, the scraper's keep-list and the
launch parser from it. A runtime script that imports a sibling first puts
its own directory on `sys.path`, since it runs under `python -I`, which
leaves the script directory off the path. Every package `__init__.py`
carries its own docstring, so no two `.py` files hash alike. Basis: code:
`<rt>/atom_sysprof_catalog.py`, `atom_sysprof_spans.py`,
`atom_sysprof_collector.py`, `atom_sysprof_metrics.py`, `austin_tap.py`
and `gpuclk_sampler.py` are byte-identical to `<sp>/attach/catalog.py`,
`attach/spans.py`, `collector.py`, `sampling/scrape.py`,
`sampling/austin_tap.py` and `sampling/gpuclk.py`, which #83 A1's `uniq
-w40 -D` rejects; code: `<sp>/harness/transport.py: Where.argv` runs
`<python> -I <agent>`. Rejected: copies kept equal by tests, as
`tests/sysprof/test_catalog.py: test_runtime_copies_match_the_package`
does, which fails A1; a runtime subpackage run with `-m`, which `-I`
cannot find from the run directory.

**D59. The runtime is installed before any agent call.** Right after the
user's consent, `record` installs the runtime into `<run_dir>/host/runtime`
(a copy on a shared file system, else `atomprof.install_file` through the
exec prefix), and every agent command runs that installed copy, so the
agent imports its siblings. The stdin agent path goes. Basis: code:
`<sp>/harness/transport.py` module docstring and `Where.call`: the agent
runs from stdin only before the run directory exists, for `profile plan`,
`check` and `init`; #83's one consent at L1's start leaves no step before
the install. Rejected: keeping the agent one self-contained file, which
keeps its own `DRAIN` regex and `opt` / `has_flag` argv parser beside
D60's and D62's.

**D60. The drain format.** `runtime/drain.py` holds the magics, the
header structs, the file-name pattern, the chunk writer the hook drains
through and the reader. The hook, the collector, the node-directory
reader, the agent's discovery and the span decoder use it. Basis: code:
the format is written in `<sp>/attach/spans.py: _drain_loop`,
`_write_header` and `drain_name` and read by `spans.decode`,
`<sp>/collector.py: read_drain_header` (its own `DRAIN_MAGIC` and a copied
header struct) and `parse_drain_name`, `<sp>/export/nodedir.py:
drain_pid` (the pid at a fixed byte offset) and `<rt>/atom_sysprof_agent.py:
DRAIN`; #83 Goal 6. Rejected: the reader in `hostview`, which the
collector and the agent, running on hosts, could not import.

**D61. Daemon helpers.** `runtime/daemon.py`: the stop file (read through
`listdir`, for NFS), SCHED_IDLE plus nice 19, stop on a signal, the tick
that never piles up, the atomic JSON write and process start ticks. The
node sampler, scraper, collector, gpuclk sampler, austin tap and agent use
it. Basis: code: `<rt>/atom_sysprof_metrics.py` and
`<rt>/atom_sysprof_node.py: stop_file_seen` (the same text twice),
`<sp>/collector.py: Collector._stop_file_seen` and `_lower_priority`,
`atom_sysprof_metrics.py: lower_priority`, and `gpuclk_sampler.py: run`,
whose plain `stop.exists()` lacks the NFS read the others have; principle:
High cohesion, low coupling (one job one way). Rejected: leaving them, the
copies having already drifted.

**D62. One launch-argument parser.** `launchfacts.py` moves to
`runtime/launchfacts.py` and is the only parser of a server's argv and the
only source of launch facts (seats, CUDA-graph sizes, token budget, tp, pp,
dp). The agent's `opt` / `has_flag`, `<sp>/pointsum.py: option`,
`<sp>/decode_index.py: config_from_argv`, `<sp>/compare.py: _argv_map` and
`<sp>/stagefit.py: token_budget` call it; the kit's parsers in
`<sp>/legacy/kit_run.py` go with the kit. Basis: code: those parsers
exist beside `<sp>/launchfacts.py: option`, `parse` and `resolve`; the
agent runs on hosts, so the parser is stdlib and in `runtime/`; #83 Goal 6
and design input ("launch facts from `launchfacts` alone"). Rejected:
keeping it in `hostview`, which the agent cannot import.

**D63. Observers and engine tracks are table rows.**
`runtime/atom_sysprof_agent.py: OBSERVERS` holds one row per
out-of-process recorder: name, script, scope (each host, each server node,
the load node), `spans_only`, how its argv is built from the spec, and its
stop file; `observers-start` / `stop` and `collect-start` / `stop` walk the
rows. `hostview/export/tracks.py: ENGINE_TRACKS` holds one row per
engine-metric track: family, track name, unit, rate or gauge, the
deployment roles that export it and its coverage key; the importer's
engine-track pass and the coverage check read it, and `coverage.ENGINE`
becomes a view of it. Basis: code: `<rt>/atom_sysprof_agent.py:
cmd_observers_start` adds one `plan.append` branch per observer;
`<sp>/legacy/kit_run.py: RunImporter._engine_tracks` writes one
`_emit_rate` or `_emit_gauge` call per track while `<sp>/coverage.py:
ENGINE` lists the families apart; #83 Goal 6. Rejected: one module per
observer found by a naming convention, an implicit registry in which each
observer still needs its scope.

**D64. Query helpers.** `hostview/query.py` opens a trace in
trace_processor (`ATOM_SYSPROF_TP_BIN`), includes the `atom` SQL modules
and returns rows; the CLI and every analysis module import it, and
`overlay_logs` moves to the module that reads the overlay, so no core
module imports `cli.py`. Basis: code: `<sp>/cli.py: _tp`, `_rows` and
`overlay_logs` are imported by `compare.py` at the top and lazily by
`decode_index`, `capacity`, `stagefit`, `sessions`, `storeload` and
`verdict`; #83 Goal 6. Rejected: `trace.py`, the name #83's grilling used,
which `hostview/trace/` (the writer package) already takes; the helpers in
`export/`, which would make every reader depend on the writer.

#### Recording

**D65. The recorder** (replaces D52). `python3 -m hostview record
<run_dir> --spec <spec.toml> --aiperf-dir <dir> --confirm` is the
harness's observe path, kept whole: `<sp>/harness/driver.py:
Driver.setup` without the site gate, the runtime install (D59), host facts
and clocks (D68), the observers, the server snapshots, `observe_point`'s
wait for AIPerf's profiling phase (`<sp>/harness/load.py: Watch.feed`),
the collectors over it, `collectors_stop`, the end clocks (D68),
`log_slices` and the pack. L1 starts `record` as a background process
of the agent's shell, its output in the recorder's log; it exits by
itself once AIPerf's profiling phase completes and the pack is done,
and L1 waits for that exit before its next step. `hostview init` drafts
the spec from the servers, hosts and exec prefixes L1 asks for, running
nothing remote, and prints the analysis dependency rows (D88);
`hostview stop <run_dir>` ends a recording early, as `profile down`
does: SIGTERM to the recorder `state.json` names while it lives, whose
teardown stops the collectors and packs what they wrote, else that
teardown run from the run directory;
`hostview env` prints span mode's environment.
Everything else the harness does goes, as #83 Goal 2 lists: the attach
and launch modes (`Driver.run`, `sweep_points`, `run_point`,
`launch_all`, `_td_launched`, `load.aiperf_argv`, `rules.judge`,
`cli.cmd_run`, `cmd_resume`), `gate.acquire / check / release`,
`on_held_vram`, `max_hours`, the agent's `gpus-idle` and `vram`, the
weight-cache report, `cli.detach` (`systemd-run`) and
`analyze.cap_prefix` (the memory scope). The disk pre-check and the
consent stay. Basis: code: `Driver.observe` and `observe_point` already
record one AIPerf phase without starting a server or AIPerf;
`<sp>/harness/cli.py: cmd_down` stops a live driver by the pid
`driver.driver_alive` reads from `state.json` and tears down without one,
so no service manager is needed to stop a background recorder;
`plan.analysis_rows` reports perfetto and trace_processor; principle:
Observe; only L3 launches (as approved on #84); principle: Profile, don't
provision. Rejected: the agent starting each observer by hand from a
recipe, which loses phase detection, stop files and the multi-host pack
that the observe path has and tests.

**D66. The run directory** (amends D5). One L1 run directory explains one
AIPerf phase. The recording sits under `<run_dir>/host/`: `run.json`,
`spec.toml`, `runtime/`, `agent/`, `hosts/`, `launch/<server>.json`,
`logs/<server>.log` (each server's log over the phase), `nodes/<node>/`
(the collector's directory, drains included) and `telemetry/` (node
sampler CSVs, `scrape.jsonl.gz`, `targets.json`), and the recorder's own
log. There is no `points/<P>/` level, no `sweep.json` and no
`sysprof-point.json`. The scrape-made report goes to
`inputs/report-data.json`; the trace to
`artifacts/l1_timeline.pftrace.gz`; card, verdict, export log and
`host.json` to `artifacts/host/`. Persisted names keep theirs: the
schema strings `atom.sysprof.*/N`, the `ATOM_SYSPROF_*` variables and the
PerfettoSQL `atom.` prefix (design input). Basis: D5; #83 Goal 2
removes sweeps, so a point level would always hold one entry; code:
`skills/overview/overview.py` reads an L1 run's `inputs/report-data.json`,
and #83 keeps the overview unchanged for it; code:
`skills/sysprof/recipes.md` section 4 lists the files the export reads.
Rejected: `inputs/hostview/`, since the recording is the skill's own and
`inputs/<host>/` is keyed by host names a host could take; keeping
`points/<P>/`, a level with one entry.

**D67. Consent and intrusions** (amends D6 for L1). L1 asks once, before
the load, naming each host and what runs there (runtime install, node
sampler, scraper, collectors over the profiling phase, austin when its row
says so) and any perfetto or trace_processor install; `record` refuses
without `--confirm`. The findings record one `collection` intrusion over
the recording, whose `what` names the hosts, the collectors and whether
spans were on, plus `install` and `download` entries. Span mode adds no
kind: the user restarts the servers. Basis: design input (one consent,
`collection`; no kinds beyond `collection`, `download`, `install`);
principle: Ask before touching shared state; code:
`<sp>/harness/cli.py: _confirmed` and `GATE_EXIT` already refuse a run
without consent. Rejected: one intrusion per host or collector, more
entries for one consent and one interval.

**D68. One clock path** (replaces D9's amendment). Each host's offset is
measured with `atomprof.clock_offset(exec=, agent=)` at the recording's
start and right after the collectors and observers stop, before the log
slices and the pack, and stored in `host/run.json`; one value per host,
the mean of the two, is applied through one function,
`hostview/clocks.py: shift`, which the exporter, the log slicer, the
recorder and `sessions` call. A
host whose two offsets differ by more than 1 ms gets a warning (D9). L1's
`clock_offsets` row for a host carries the applied value and
`host.clocks` both ends. Basis: code: `<sp>/runsrc.py:
SkillRun.clock_table` applies the mean while `<sp>/harness/driver.py:
Driver.shift` applies the start only, and `<sp>/sessions.py:
match_records` estimates its own offset from a median start difference;
`<sp>/harness/transport.py: Where.clock` repeats `clock_offset`'s stamp
loop; #83 Goal 6. Rejected: the start value only, which puts the run's
whole drift on its end.

**D69. One process table.** One table per run keyed by host and host pid:
the collector's `procs.jsonl` gives each ATOM process its role (catalog
triggers or titles) and its namespace pid; the node sampler's `procinfo`
and `sched` rows join on the host pid for CPU, run queue and threads and
keep the non-ATOM lanes (the AIPerf client, other processes); the exporter
names each process once from it. `RunImporter._role_names` (argv
regexes, registry, spawn order) and `<sp>/export/run.py:
MergedWriter.claim` / `_same_process` go. Basis: code:
`<sp>/legacy/kit_run.py: RunImporter._processes` and `_role_names` name
processes from the sched CSV while `<sp>/collector.py: infer_role`,
`TITLE_ROLES`, `<sp>/export/run.py: _fill_roles` and `export/naming.py`
name them from the catalog, and `MergedWriter.claim` reconciles the two by
title; #83 Goal 6. Rejected: the sched-CSV naming as the base with the
collector on top, which keeps two role vocabularies and cannot see a role
inside a container.

**D70. A role is declared once.** `runtime/atom_sysprof_catalog.py:
ROLES` holds one row per role, `engine`, `pp_head_engine`,
`pp_stage_engine`, `model_worker`, `kv_sender` and the unhooked `api` and
`router`, each with its hook triggers, title patterns, span-name prefix,
collector sample rate, display label and order. The collector
(`DEFAULT_RATES`, `ROLE_ORDER`, `TITLE_ROLES`), `export/naming.py`
(`PREFIX_ROLE`, `ROLE_ORDER`, `label`), the spec's rate default and
`spans._plan_roles` read the rows; the exporter writes `role=` and
`stage=` process labels from them, and `procs.sql: atom_process` reads
only the labels. SQL about one role names it by its new name; span names
such as `runner.*` keep theirs. Basis: code: `<rt>/atom_sysprof_catalog.py:
ROLES` names `pp_head`, `pp_stage`, `runner`, `pd_send`, `engine_core`,
and the collector, naming, spec, `spans._plan_roles` and `procs.sql` (its
stage default for `pp_head`) each repeat role strings; `procs.sql` already
reads `role=` labels; design input (names, declared once, no mapping from
old names); #83 A10. Rejected: a role table written into each trace for
SQL to join, a second carrier beside the `role=` label.

#### L1 seams

**D71. `report-data.json` from the scrape** (amends D12; rewrites D54).
New `skills/l1-serving/l1_report.py` reads `host/telemetry/scrape.jsonl.gz`
and `targets.json` and writes `inputs/report-data.json` in `--save-data`'s
format: panels from ATOM's `export_report.py: panels_for(deployment)`,
loaded by path at run time as `l1_timeline.py: load_converter` loads the
converter, statistics from `statistics_for`, `meta.step` 5 s and
`meta.window` 60 s, `meta.kind` `scrape`. Each statistic follows
`query_for` by panel kind: a histogram mean is the window's `_sum` delta
over its `_count` delta, a quantile is linear interpolation over the summed
`_bucket` deltas, queue and block states are the last sample, cache ratios
come from counter deltas; a panel's `job` and `role` selector matches the
target's kind and role. A series the scrape cannot give gets empty
points and one `meta.notes` line naming the panel, the statistic and why:
the metric is absent, or the histogram is present without buckets, so
its quantiles are not measured (decode batch size, GPU forward, context
tokens: neither `l1_timeline.py` nor the overview reads their
quantiles). ATOM's `validate_data` checks the output in the tests.

The scraper (`runtime/atom_sysprof_metrics.py`, run on the load node by
the agent's scrape observer) fetches each server's `url + /metrics` and
the router's `--prometheus-port` every 10 s, the interval the SQL
readers assume, one record per target and round stamped at that
target's fetch midpoint; a failed fetch is an error record (`target down
N of M rounds`), never an absent series. It keeps every `atom:` and
`mesh_` counter, gauge, `_sum` and `_count`, and buckets only of the
histograms read as window quantiles; it gzips at stop, and
`targets.json` maps targets to nodes and names the keep-list version. A
Mooncake master's `/metrics` is a target kind that is off unless
`[record] mooncake = true`, since the master is a third-party process
of the deployment. It runs under SCHED_IDLE at nice 19 and sends HTTP
GET only. Its keep-list becomes `atom.sysprof.keep/2`, adding the
buckets of `atom:time_to_first_token_seconds`,
`atom:inter_token_latency_seconds` and `mesh_router_ttft_seconds`, the
p90 series `l1_timeline.py` reads (with
`atom:request_queue_time_seconds`, already kept). D12's sources become: a `report-data.json` the
user has, a running Prometheus exported by ATOM's `export_report.py`, or
the host view's scrape; the Prometheus download and ATOM's
`collect_metrics.py` leave L1. Basis: design input (generated from the
scrape with ATOM's panel list); code: `export_report.py: panels_for`,
`statistics_for` and `query_for` are pure functions; `collect_metrics.py`
sets `window = max(60, ceil(4*interval))`, 60 s at a 10 s scrape, and
`REPORT_STEP` 5; `<sp>/sampling/scrape.py: BUCKET_FAMILIES` keeps only the
pd-send, pd-KV-transfer and queue-time buckets, so L1's p90 series are
absent today; `export_report.py: statistics_for` asks every histogram
panel for p50-p99, and `l1_timeline.py` reads only the p90 of the TTFT,
ITL and queue-time panels; `<sp>/sampling/scrape.py` module docstring and
`<sp>/harness/driver.py: Driver.targets` for the scraper's records,
targets and keep rules. Rejected: evaluating the PromQL strings `query_for` returns,
a PromQL parser for a handful of query shapes; a second input format in
`l1_timeline.py`, which #83's grilling rejected.

**D72. The timeline** (amends D11 for the host view). With a host view the
timeline is `artifacts/l1_timeline.pftrace.gz`, written by `hostview
export`: the host trace as the exporter writes it, its client request
slices included, plus one counter track per report-data panel series and
instance built with `l1_timeline.py: bundles` and `points`: a global
counter track, `<panel> <statistic> [<instance>]`, on no process, written
by `hostview/export/run.py: panel_tracks` from the scraper host's clock. So
`hostview analyze` runs before `l1_timeline.py`: it needs only
`inputs/`, `host/` and `inputs/report-data.json`. When
`<out>/host/host.json` exists, `l1_timeline.py` writes no Chrome file,
records the block's `trace` as `timeline` and passes its `l2_target` to
`l2_handoff` (D84); it takes no new option. Without a host view L1
writes `artifacts/l1_timeline.json.gz` as before. Basis: design input;
principle: Native outputs, converters only for human eyes (as approved
on #84); code: `<sp>/legacy/kit_run.py: RunImporter._requests` writes
per-request slices with the args `requests.sql: atom_request` and the
sessions SQL read; ATOM's `aiperf_to_chrome_trace.py: build_trace`
events carry the input and output lengths, the cached tokens and
`x_request_id` under other names, but not the turn, the conversation,
the agent depth, the session-instance and parent correlation ids or
whether the request was cancelled. Rejected: adding `build_trace`'s lanes too, a second layout of the
same records in one file; rewriting the request SQL over `build_trace`'s
events, a larger change for no new fact that puts #83 A3 at risk.

**D73. L1's facts in the host view.** `hostview` imports
`l1_timeline.py` and calls the same functions on the same inputs:
`phase_rows` and `phase_span` give the window (the trace's `atom_window`
slice); `failures` gives KV-transfer failures and cancelled requests;
L1's AIPerf records give the request slices and concurrency C; the GPU
count is tp x pp x dp per server from `launchfacts` (D62).
`<sp>/aiperf.py: AiperfDir.window` and `phase_counts`, `pointsum`'s window
and `REQUEST_EVENTS` counts, and the verdict's own counts go. Basis:
design input (records, window, failure counts, C and GPU count from L1's
inputs); #83 Goal 5 and A5; code: `AiperfDir.window` keeps successful
records and `phase_counts` the last phase line, while `l1_timeline.py:
phase_span` takes every phase record and `failures` sums the lines.
Rejected: reading the numbers from `artifacts/l1_breakdown.json`, which
ties the export to step order and needs a new `e2e` key for the window.

**D74. A KV-transfer failure** (amends D37). One request id, counted once
over every server log L1 is given, prefill and decode, from the
request-level failure lines of `l1_timeline.py: KV_FAILED` and
`<sp>/pointsum.py: REQUEST_EVENTS` together, stamped inside the window on
its host's clock; `l1_timeline.py: failures` is the one function, and
L1's `e2e.failures.kv_transfer`, the verdict's criterion S7 and the card read it.
The Store taint line stays a Store count. With a host view the count is
one: `pointsum` passes `failures` every `host/logs/<server>.log` of the
recording (D66) it reads, on its clocks, inside its window, and
`l1_timeline.py`, seeing `host.json` (D72), takes that count from the
phase summary (`events.kv_transfer`) and refuses a `--decode-log`
beside it, naming `host/logs/`. Without a host view,
under PD, L1 asks for the prefill server's log too and passes both with
`--decode-log`. Basis: code: `l1_timeline.py: failures` counts
distinct ids over whole decode logs given as `--decode-log`,
`pointsum.count_events` counts lines in the window over every server
log of the recording, and ATOM logs the producer side on the prefill
(`mooncake_connector.py`, "[PRODUCER] transfer failed for req"); #83
Goal 5 and A5, which compare the two counts; principle: Make illegal
states unrepresentable; fail fast (a setting that would take no effect
is refused). Rejected: counting lines, as `pointsum` does, which
counts a request once per rank and side that logs it.

#### One definition

**D75. One stamp convention.** Every counter value the exporter or
the importer writes at `ts` holds over [`ts`, next `ts`) of its track,
clipped to the window: a rate made from samples at `ta` < `tb` is
written at `ta`, a value held over an interval at the interval's start,
and a gauge sample at its own time, holding until the next one. A
gauge "at an interval's end" is the sample stamped at the interval's
next `ts`.

- Already on it: `<sp>/export/run.py: _proc_counters`,
  `<sp>/export/process.py: _held_counter` and `_summed`,
  `<sp>/export/aggregate.py: write_aggregates`, and in
  `<sp>/legacy/kit_run.py: RunImporter`, `_kfd_evictions`,
  `_node_memory`'s vmstat rates, `_requests`' in-flight bins,
  `router_client_health`'s per-second rows and every gauge writer
  (`_emit_gauge`, `_emit_rounded`, `_emit_changes`, `_pd_send_ranks`,
  the GPU and NUMA rows of `_node_counters`).
- Writers that move, each to its interval's start, all in the importer
  core (`hostview/export/importer.py` after HV5): `_rate_series` (so
  `_emit_rate`), `_emit_ratio`, `_node_counters`' NIC tx and rx,
  `_proc_counters` for the node sampler's sched rows (each row's rate
  covers the sampler tick before it), `_passes_from_log`,
  `_gates_from_log`, `_cache_pool_from_log`'s eviction rate,
  `_store_lookups`' stranded objects per minute, and
  `_gate_summaries_from_log`, whose summary covers the period since the
  line before it.
- Readers that move, from LAG to the next sample: `verdict.sql:
  _atom_v_raw` and the views over it (`verdict.sql`'s stage, gate and
  feed views, with `atom_v_feed_iv`'s `waiting_end` and its two-ended
  KV means reading the samples at `ts` and the next `ts`;
  `capacity.sql`'s interval tables; `decode_bins.sql`;
  `headreplay.sql: atom_head_share_iv`; `stagefit.sql`'s 30 s bounds,
  which read `atom_v_stage_iv`'s interval ends, and its joins to
  `atom_v_feed_iv` and the context track on the interval's start),
  `headreplay.sql: _atom_hr_eng_g`, and `pdsend_detail.sql`'s Store
  eviction and NIC intervals. Each reads `base.sql: atom_proc_counter_iv` or takes LEAD
  as it does.
- Readers that stay and read the moved rates one interval earlier:
  `atom_proc_counter_iv`, `atom_proc_counter_mean` and every module
  reading them (`agentx`, `capacity`, `card`, `cpu`, `decode`, `gc`,
  `gpu`, `health`, `metrics`, `pdsend_detail`, `pp`, `router`,
  `scheduler`, `verdict`), and `hold.sql: _atom_hd_metric`'s
  `requests finished/s`. `cpu.sql: atom_thread_cpu`, `procs.sql:
  atom_thread_cpu_proc`, `ledger_base.sql: _atom_agg_iv_of` and
  `pdsend_detail.sql`'s thread and aggregate intervals take LEAD over
  the exporter's start-stamped tracks and do not move.

D72's report-data panel tracks are outside the convention: each point
is a statistic over `meta.window` seconds ending at its time, not one
interval of a partition. They stay at that time, as L1's Chrome
timeline draws them, and no SQL view reads them: they are global counter
tracks, and `atom_proc_counter_iv` reads process counter tracks only.
The PR shows each moved number before and after.

Basis: reference: Perfetto's own reading of a counter, the UI's step
from each value to the next and the standard library's
[`counters.intervals: counter_leading_intervals`](https://perfetto.dev/docs/analysis/stdlib-docs#counters-intervals) (a value "should
continue to have that value until the next value change"), so the timeline the user opens (D72) draws each value over the
time it describes; code: `base.sql: atom_proc_counter_iv` already holds
each sample until the next; the change-only writers (`_held_counter`,
`write_aggregates`, `_emit_rounded`, `_emit_changes`) are correct only
when a value holds forward, since a skipped repeat must keep its
interval; the importer stamps a rate at the later scrape
(`RunImporter._emit_ratio`), which `verdict.sql: _atom_v_raw` reads
with LAG and every LEAD reader reads one scrape late; #83 Goal 5.
Rejected: end stamps and LAG over every track, which moves more writers
(the exporter's and the importer's held and change-only ones),
makes every change-only writer write each value, and draws every
counter one interval late in the timeline.

**D76. One threshold table.** `sql/atom/thresholds.sql:
atom_threshold(name, value, unit, rule)` is the only home of a cut-off,
one row per measure; `card.sql`'s findings join it and the verdict loads
it once. Where card and verdict cut the same measure at different
values, the verdict's value becomes the one row: a P->D send's queue
over its write, 1x (card findings 13, 41 and 53 used 2x, each over the
statistic it reads: engine means, listener-span means, tracepoint
p50s), and GPU active over the device compute share, 0.9 (card finding
30 used 0.7). Rules over different measures stay separate rows under
their own names: the card's admission gate closed over 20% of the
window (finding 15) beside the verdict's gates' throughput loss of at
most 0.01 below the full-feed F (S5); the card's GC over 3% of a loop
thread's window (finding 34) beside the verdict's GC of at most 0.005
of each process's wall (P9). Basis: code: `<sp>/verdict.py: T4`,
`_pd_queue_write` (S4's queue against the same stage's write) and
`BUSY_VS_F` (V2) against `card.sql`'s findings 13, 41, 53 and 30;
finding 15 reads `atom_admission_gates.closed_share` while S5 reads the
gates' loss from `atom_v_feed_seg`; finding 34 reads
`atom_loop_split.gc` per loop thread while P9 reads GC per process wall;
the verdict prints each target (`verdict.py: Criterion.target`) and
computes gains against it; #83 Goal 5. Rejected: the card's values,
as heuristic, which would move the targets the gains are computed
against; one row per finding pair regardless of measure, which gives
one number two meanings. Low confidence (below).

**D77. SQL computes, Python judges.** One view per fact, read alike by
card, verdict, capacity and compare: stage F and R over each stage's own
measured intervals (`stages.sql: atom_stage_fr`, replacing
`verdict._producer`'s sums, `capacity.sql: atom_cap_stage` and
`pp.sql: atom_pp_stage`'s own; `atom_cap_stage` reads it); the decode
slope `decode_bins.sql: atom_decode_slope_from`, which capacity's
upper-batch fit reads through a start-share parameter and the verdict
through `atom_decode_slope` (its 64-row floor); the TTFT split
`tp_summary.sql: atom_ttft_split` (the tracepoint chain when present, else
Little's law over the queue counters, over the phase's requests); the
degraded hand-off minutes `agentx.sql: atom_agentx_degraded_minute` beside
the collapse views; the token budget from `launchfacts.resolve` only, its
small-pass cut derived from it. Python keeps targets, statuses, gains and
levers. Basis: code: `<sp>/verdict.py: _producer` divides every stage by
stage 0's interval total while `atom_cap_stage` divides by each stage's
own; `verdict._decode` refits what `atom_decode_slope` computes and
`capacity._decode_model` fits a third subset; `verdict._ttft` and
`agentx.sql: atom_agentx_summary` take different request sets;
`verdict.py: DEGRADED_HIT` and `DEGRADED_QUEUE_X` classify minutes in
Python beside `atom_agentx_collapse_minute`; the default token budget is
written in `launchfacts.FALLBACK`, `verdict.FULL_STEP_TOK`,
`stagefit.FULL_STEP_TOK` and `capacity.FULL_STEP_TOK`, and the small-pass
cut in `kit_run._SMALL_PASS`; #83 Goals 5-6, A5. Rejected: stage 0's
total for every stage, which reads a lower F for a stage that missed a
scrape.

**D78. The fed interval.** The `floor` segment of
`verdict.sql: atom_v_feed_seg` (at least 50 requests waiting at the
interval's end and under 5% small passes) is the one definition; capacity's
reachable F (B1) reads it, and `capacity.py: _fed` with `FED_R`,
`FED_TOK` and its R-only fallback goes. `FED_MIN_S` stays as capacity's
own rule for enough fed time. Basis: #83 A5 (card and verdict agree on the
fed interval); code: `atom_v_feed_seg` and `capacity._fed` select
different intervals for one idea; the ledger's rule reads the scheduler's
waiting gauge and the `prefill small-pass share` track the importer
builds from the server log, while `_fed` needs `atom:pp_stage_seconds_total`
(ROCm/ATOM#4369) for R. Rejected: capacity's rule, which leaves an ATOM
build without #4369 with no fed interval at all. Low confidence (below).

**D79. A criterion is declared once.** `hostview/criteria.py: CRITERIA`
holds one row per criterion id in verdict order: group (V, P, D, S, C),
role, scope, the target's name in `atom_threshold`, the inputs it needs
(coverage keys, which make `not judged` name its terms), flags
(kernel-level, structural, validity), the lever (topic words or a fixed
text) and the gain model. Each criterion function takes its row by id;
`verdict.py: EXPECTED`, `_complete`'s order, `_judge`'s lists and flags,
`LEVER_TOPIC`, `LEVER_FIXED`, `_status` and `render_md` read the table, and
the CLI help and the skill's docs point at it. Basis: code: a criterion's
facts sit in `verdict.py`'s constants, each `Criterion(...)` call,
`EXPECTED`, `_complete`, `_judge`, `_gains`, `LEVER_TOPIC` /
`LEVER_FIXED`, `_status` / `render_md`, `card.sql`'s findings and
`cli.py`'s verdict help; #83 Goal 6 and A10. Rejected: the table in SQL,
which moves judging into SQL.

**D80. What else goes.** `pointsum` stays a module that builds the
window slice's args (TTFT percentiles, tok/s by ATOM's
`interactivity.py`, request counts) from D73's functions; its subcommand
and its file go. The verdict's `--spans` second trace goes: the trace is
one file. An option goes when the recorder does not pass it: a test that
passes one only to exercise it goes with it, and a test that bounds a
run with `--duration` stops it through its stop file instead
(`tests/sysprof/test_metrics_scrape.py` passes the scraper's
`--duration`, `--targets` and `--no-gzip`). The node sampler's `--sys`
and `--proc` stay because the spec's `sysfs` and `procfs` now reach
them, so tests point every sampler at a fake tree.
Also deleted, by the design input: `GPU_PAUSE`,
`ATOM_SYSPROF_SPANS_RING_DIR`, `teardown.weight_cache`, the `RunSource`
protocol and the engine-side tracepoint copy `<sp>/tp.py` (D88).
Capacity's B1 and B2 model stays (design input).
Basis: code: `<sp>/runsrc.py: SkillRun` reads `sysprof-point.json` only
for the window slice and computes it when absent;
`<sp>/harness/analyze.py` passes the trace as its own `--spans`, so the
verdict reads the hook's spans from the one trace it judges; the agent
never passes the node sampler's `--every`, `--proc`, `--sys`, the
collector's `--austin-attempts`, `--cold-every`, `--max-fds`,
`--snapshot-period`, or the scraper's `--timeout`, `--no-gzip`; and the
recorder (`<sp>/harness/driver.py: Driver`) sends `observers-start`
repeated `target` and no `duration` or `targets`, so the agent's
pass-through in `<rt>/atom_sysprof_agent.py: cmd_observers_start`
(`--targets` when given, `--duration` to both observers) goes with the
node sampler's and the scraper's `--duration` and the scraper's
`--targets`, while `collect-start` keeps the collector's `--duration`,
which the recorder sends; #83 Goals 2 and 6 and Scope (hermetic tests);
[#86](https://github.com/jgong5/atom_profiling_skills/issues/86).
Rejected: keeping `pointsum` as a subcommand, a second summary of the run
beside L1's findings.

#### Findings, checker, compare, overview

**D81. The `host` block** (replaces D55). An optional `l1` key, written by
`hostview analyze` as `artifacts/host/host.json` and copied whole:

| Key | Content |
|---|---|
| `spans` | bool |
| `clocks` | per host `start_us`, `end_us`, `uncertainty_us`, `method`; offsets null with `method` `not measured: <why>` |
| `trace`, `card` | paths |
| `verdict` | `path`, `gpu_bound`, `binding_role`, `failing` (ranked ids) |
| `roles` | the armed roles |
| `tp_state` | the drain header's text (`armed (...)` or why not); null without spans |
| `records_lost` | the decoder's `lost_total`; null without spans, or with spans when no drain header was read (`tp_state` starts `not measured`) |
| `missing` | `{input, status}` per absent input, in coverage's statuses |
| `l2_target` | D84 |

`atomprof.py` gains `OPTIONAL = {"l1": {"host": ...}}`, checked when
present; `REQUIRED["sysprof"]` and `SYSPROF_INTRUSIONS` go. Basis: design
input (the block's content); #83 A6 and A7 read `spans`, `tp_state`,
`records_lost`; code: `shared/atomprof.py: _check` treats every key of a
spec as required; `<sp>/attach/spans.py` writes `tp_state` into the drain
header and `spans.decode` counts `lost_total`; `<sp>/coverage.py` holds
the statuses. Rejected: `host` in `REQUIRED` with null for a past run, an
empty object the requirement says is absent.

**D82. `accept.py l1` with a host view** (amends D33). The `.pftrace.gz`
timeline is opened through `hostview.query`: at least one `request`
slice, a counter track per report-data panel L1 reads, and every `ts` in
epoch nanoseconds (1e18-1e20); `host.card` and `host.verdict.path` exist;
a `collection` intrusion covers the recording's own (`host/run.json`);
each `host.clocks` row has a method, and a null offset a method starting
`not measured`; with `spans` true, `tp_state` is a string and
`records_lost` an int, or null when `tp_state` starts `not measured` (no
drain header was read); every `missing` status starts with one of coverage's statuses. Without `host`,
as before. `accept.py sysprof` goes. Basis: D33 (check the named
artifacts, not key presence); code: `tools/accept.py: check_l1` checks a
Chrome timeline and `check_sysprof` carries the clock and status rules
that move here. Rejected: parsing the protobuf in `accept.py`, a second
trace reader where the host view already needs trace_processor.

**D83. `compare` on run directories.** A directory argument is read as an
L1 run: `findings_block` gives `host.trace`, the `verdict.json` beside
`host.verdict.path` is the side file, and the servers' argv come from
the trace's `atom.launch` instants, which the importer writes from
`host/launch/*.json`, through `launchfacts`; a run without `host` prints
`not comparable: <run> has no host view` and is skipped. Trace paths keep
working. Basis: design input; code: `<sp>/compare.py: load` takes trace
paths and `_side_files` reads the verdict beside the trace;
`hostview/compare.py: _config_diff` reads the `atom.launch` instants
(the kit's argv reader went with the kit, #140). Rejected: comparing
`l1_breakdown.json` numbers too, beyond the requirement.

**D84. `l2_handoff` follows the host view** (amends D6's `l2_handoff`).
`host.l2_target` = `{role, instance, host, stage, reason}` when the
verdict's limiting role is the producer (its `binding_stage`, the pacing
PP stage) or a decode node fails the verdict's criterion D6 (the slow node); the instance is that
server's `/metrics` instance in `targets.json`. `hostview analyze`
writes it before L1's timeline step, and `l1_timeline.py: l2_handoff`
takes it from `artifacts/host/host.json` (D72) as `target`: that role and instance, baseline and
regime from the instance's own panels, plus `reason` and `stage`. With no
target, the decode instance with the longest mean forward, as before.
Basis: design input; code: `<sp>/verdict.py` keeps
`producer["binding_stage"]` and judges criterion D6 per node; `l1_timeline.py:
l2_handoff` picks the longest forward. Rejected: the agent editing
`l2_handoff` after reading `verdict.md`, an untested pick that can
disagree with the verdict.

**D85. The overview's host part** (amends D43). `overview.py: l1_parts`
adds a part `host`, sourced `host`, when the block has one: spans on or
off, `verdict.gpu_bound`, `binding_role`, the ranked failing ids, the
missing inputs, `l2_target.reason`, and links to `trace`, `card` and the
verdict. `accept.py overview` checks that each L1 run with `host` has that
part with those values. Basis: design input and #83 A11; code:
`overview.py: l1_parts` builds one `part(id, source, html)` per block key
and `accept.py: check_overview` recomputes page facts from the blocks.
Rejected: the overview reading `verdict.json`, a second reader of what the
block summarises.

#### Modes, dependencies, tests

**D86. Spans on or off.** No spec key: span mode is a server launched
with the hook armed, by the environment `hostview env` prints. The
recorder reads it per server from the launch snapshot that `run.json`
names (`skills/l1-serving/hostview/record.py: Recorder._armed`) and names
the armed servers in the collection intrusion; the findings carry
`host.spans`, whether the hook's spans were measured. austin is an
`OBSERVERS` row whose `spans_only` field starts true: until measured,
austin runs only in span mode. #83 A8's A/B decides it: alternating AIPerf runs of one
load with austin on and off, the request-rate change with its 95%
interval, as PR #77's head bench reported the hook (+0.12% +/- 0.49).
austin joins the default when the change is under 1% and the interval
includes 0, and `SKILL.md` states the figures either way. The same live
run measures the gpuclk merge and the schedstat drop and applies each
only if harmless. Whichever task runs the live acceptance (HV18, or the
MI355 issue #87; Dependencies) owns these measurements; until one does,
the code ships with austin in span mode, the gpuclk sampler separate and
the schedstat read kept. Basis: #83 Goal 4 and A8; design input;
principle: No host-side cost by default (a sampler whose cost is not
measured negligible is opt-in); an `OBSERVERS` field makes either
outcome one change. Rejected: austin in the default before the A/B,
an unmeasured cost on every run.

**D87. Fixtures and tests.** One fixture writer,
`tests/l1_serving/host_fixture.py` (`tests/sysprof/skillrun_fixture.py`
moved to the D66 layout), is #83 A3's recorded fixture and A4's golden
input. Tests carry the names the checks select: `test_parity_*` (a literal
list of bb41f47's kept subcommands, SQL modules, card sections and
criterion ids, each run on the fixture and asserted to give rows or a
`not measured` / `not judged` status with its reason), `test_golden_*`
(the fixture's export through `trace_canon` against
`tests/l1_serving/golden/host_run.json`), `test_one_definition_*`,
`test_missing_metric_*` (without each #4369 family and without
tracepoints), `test_role_declared_once` and
`test_criterion_declared_once` (a row registered in a test copy of the
table, followed to its consumers). The golden is recorded by the first
task, before any behaviour change; every later PR that changes it lists
each moved track and the #83 Goal or design input behind it, and the last one
states the whole difference from bb41f47's export. No test starts a
systemd unit or reads the host's GPUs. Basis: #83 Scope; code:
`tests/sysprof/skillrun_fixture.py` writes a two-host skill run with
skewed clocks, a missing device timer and an unhooked server, and
`tests/sysprof/test_kit_golden.py` with `trace_canon.py` is the golden
pattern; #83's grilling (the skill-run golden replaces the kit golden).
Rejected: a live recording committed as the fixture, neither hermetic to
make nor small.

**D88. Dependencies and tracepoint constants** (rewrites D53). Analysis:
the `perfetto` package 0.59.1 and `trace_processor_shell` v59.1.
`hostview init` prints `analysis_rows`: perfetto importable, and
`ATOM_SYSPROF_TP_BIN` naming an executable. When either is missing,
L1's one consent (D67) names the install; after it the agent runs `pip
install --target <cache>/perfetto/0.59.1 perfetto==0.59.1` (an `install`
intrusion) and puts that target on `PYTHONPATH`, then fetches the
package's SHA-pinned `trace_processor_shell` through
`perfetto.prebuilts.perfetto_prebuilts: get_perfetto_prebuilt` (a
`download` intrusion) and sets `ATOM_SYSPROF_TP_BIN` to the path it
prints. Declined, L1 runs without the host view, as H3. austin 4.x is
the user's, never vendored (GPL-3.0+, started by the collector as a
separate process); without it the card says `not measured: no stack
samples`. Python: 3.12 for a recorded server in span mode (the hook's
`sys.monitoring`); 3.10 on each host for the runtime; 3.12 for the
recorder and the analysis (`tomllib`, `tarfile` extraction filters). The
tracepoint kinds, names and `key()` live in the decoder
(`hostview/export/tpnotes.py`), tested against `atom.utils.tracepoints`
when ATOM is importable; `TP_MODULES` names ATOM's module only and
`<sp>/tp.py` goes. Basis: #83 Goal 3 and design input; code:
`<rt>/atom_sysprof_spans.py: TP_MODULES` arms `atom.utils.tracepoints`
and falls back to `atom.sysprof.tp`, whose kinds, `NAMES` and `key` equal
ATOM ec32e2b0e's `atom/utils/tracepoints.py` with no test holding them
equal; `<sp>/harness/plan.py: analysis_rows` and
`skills/sysprof/SKILL.md`'s dependency table hold these checks and
commands. Rejected: vendoring the trace_processor binary, a large binary in
the repository against D10.

**D89. Inputs ATOM lacks** (rewrites D56). Every row or criterion whose
input is absent prints its status, never a 0 or a pass, with the coverage
keys and texts of `<sp>/coverage.py`; a #4369 family absent from the
scrape reads `not measured: needs <metric> (ROCm/ATOM#4369); this ATOM
build does not export it`, tracepoints absent read their #4348 status, and
no span-based stand-in replaces a missing metric. The decode-step count
keeps its metric stand-in: `atom:decode_batch_size_count{dp_rank="0"}`,
one observation per decode batch of ATOM main, counts the steps
`atom:forward_steps_total` would, a counter no ATOM main build exports.
It moves unchanged with the importer core in HV5, as the
`forward-steps` row of `ENGINE_TRACKS` (D63) with its source named in the
`decode steps source` instant, the `decode_steps=` process label and the
coverage text, so the golden does not move and the parity list keeps
the decode criteria that read steps. Basis: #83 A9; #83's
grilling (no stand-in); principle: Upstream defects are measured, not
blocking; code: `<sp>/coverage.py: ENGINE["forward-steps"]` and
`<sp>/legacy/kit_run.py: STEPS_STAND_IN` and `RunImporter._decode_steps`; ATOM
ec32e2b0e has no `atom:forward_steps_total` and observes
`atom:decode_batch_size` once per decode batch
(`atom/metrics/scheduler.py`). Rejected: approximating a missing metric
from spans, which mixes two measures in one criterion; dropping the
step stand-in with the kit, which leaves every ATOM main build without
decode steps.

**D90. The Store's inputs.** V3, V4 and `capacity.store_shrink` read
what a host view run records, with the Mooncake master's scrape on
(`[record] mooncake = true`, the master a `[[service]]` of kind
`mooncake`). The node sampler watches `mooncake_master` and
`mooncake_client` and writes a procinfo row, with the full command line,
for every watched process, idle ones included. A pool is a master target,
joined to its `mooncake_master` by its `targets.json` node's host and
`--metrics_port`; its owners are the `mooncake_client` processes whose
`--master_server_address` names the master's `--rpc_port` (Mooncake's
defaults when a flag is absent: 9003, `--port` 50051, `127.0.0.1:50051`).
The importer's `atom.store_capacity` instant gives each pool its planned
GiB (its owners' `--global_segment_size`, read with `launchfacts.option`:
bytes, or a number with `KB`, `MB`, `GB` or `TB`, a space allowed, 4 GB
when absent), its mounted GiB (`master_total_capacity_bytes`, the minimum
inside the window: it reads 0 before the owners mount) and its mount
failures, and the Store its planned, usable (planned x the smallest
pool's mounted / planned) and limiting pool; a missing input (no owner
command line, an unreadable size, a master target joined to no process,
an owner in two pools) is its `status`, which V3 prints. V4's
denominator is the masters' key count change plus their evicted keys
over the window, per minute, from two `store` rows of `ENGINE_TRACKS`.
Without a start log or `atom.store_start` instant, `store_shrink` names
each pool below `store_usable_share` with its mounted and planned GiB and
mount failures. Basis: the owner's decision of 2026-12-10 on #139 (no
function is removed; the kit was these criteria's only input); code:
`mooncake_client --help` (the flags and defaults), and on this host a
real master's `master_batch_put_end_requests_total` counts BatchPutEnd
requests, not objects. Rejected: `master_batch_put_end_requests_total`
as the objects written, which counts batches; the master's
`segment_total_capacity_bytes{segment=...}`, which names the transfer
engine's address, not the owner.

### Simpler alternative

Move `skills/sysprof` into `skills/l1-serving` as it is, drop the kit,
attach and launch, and add the `host` block, with no structural change. It
fails #83 A1 (the byte-identical runtime copies), A5 (card and verdict
disagree on thresholds and stage F; L1 and the host view on KV failures,
window and cancelled count), A10 (roles and criteria repeated across
modules) and Goal 6. Keeping sysprof a skill of its own, linked from L1,
fails Goal 1 and A1.

### Low confidence

- **D76 the verdict's cut-offs win for queue over write and GPU active
  over device compute.** Both are heuristics: no measurement defines a
  correct P->D queue ratio or busy share. The card prints each number
  beside its flag and the verdict each target, so a wrong cut-off is
  visible and the numbers stay right.
- **D78 the fed interval is the ledger's floor.** Two proxies for "the
  producer was fed": no ground truth scores either, so no measurement
  settles it. Both inputs (waiting requests, small passes, upstream wait)
  stay on the card.

### Dependencies

No spike and no sync issue: this repository forks no upstream, and the
ATOM interfaces used (`export_report.py`, `aiperf_to_chrome_trace.py`,
`atom.utils.tracepoints`, the #4369 metrics) exist at ATOM ec32e2b0e;
without #4348 or #4369 the host view reads statuses (D89). The baseline
is final: the sysprof work PRs #77-#81 delivered is finished, so
`skills/sysprof` at bb41f47 does not move under the tasks.

Live acceptance (#83 A6-A8) needs ATOM main with both PRs serving a
model on GPUs. This host has no ATOM build with GPU torch and aiter for
its gfx1250 GPUs, and the public TheRock nightly index has no gfx1250
wheels, so it cannot serve one now. The owner has not ruled where A6-A8
run. The live chain is two tasks, so that HV17 lands under either
ruling:

- HV17 runs under any ruling: the whole chain (`hostview init`,
  `record` in the background, `l1_report.py`, `analyze`,
  `l1_timeline.py`, a findings block with `host`, `accept.py l1`, the
  overview) on this host
  against fake ATOM servers (a stdlib HTTP server serving recorded
  `/metrics` text under a catalog process title, and in span mode the
  same process started with `hostview env`'s environment, arming
  `atom.utils.tracepoints` from the ATOM checkout on `PYTHONPATH`) and a
  fake AIPerf (a script writing `aiperf.log`'s phase lines and
  `profile_export.jsonl` over a few seconds), with the node sampler on a
  fake sysfs. The test sets `ATOM_PROCESS_NAME_PREFIX` to a prefix of
  its own for the fake servers and the recording, so a second gate on
  the host is not seen: the agent's `discover` and the node sampler
  default `--title-prefix` to it. It is
  a test under `tests/l1_serving/`, so the gate runs it; it asserts
  A6's and A7's checks on the fake run, and leaves no process or unit
  behind (A13).
- HV18 runs A6-A8 on a real `<run>` and `<run-spans>`, sets the
  `OBSERVERS` austin row and applies the gpuclk and schedstat results
  (D86), and states the figures in `skills/l1-serving/SKILL.md`. Its
  issue is opened only once the owner rules where A6-A8 run. If the
  owner moves them to #87, there is no HV18: #87's brief gains A6-A8
  and those measurements, and #83's A6-A8 are met there. If the owner
  keeps them on this host, HV18 depends on HV17 and waits, labeled
  `agent-team/need-human`, until the owner provides an ATOM build that
  serves a model on gfx1250.

PP, PD, Store and multi-node paths are validated by
[#87](https://github.com/jgong5/atom_profiling_skills/issues/87).

### Summary

**Deliverable.** `atom-system-profile` gone and its functions in
`atom-serving-profile` as the host view: `skills/l1-serving/runtime/`,
`skills/l1-serving/hostview/`, `l1_report.py`, L1's `host` block, one
`.pftrace.gz` timeline, the overview's host part, `compare` on run
directories, and the structural changes D58-D64, D69-D70 and D75-D79.

**Scope and non-goals.** #83's. This design adds none.

**Change per file.**

| File or directory | Content | Task |
|---|---|---|
| `skills/sysprof/` to `skills/l1-serving/runtime/`, `hostview/`; `tests/sysprof/` to `tests/l1_serving/`; `tools/gate.py` | D57, the package renamed, `hostview/aiperf_log.py` replaced by `shared/aiperf_log.py`; parity and golden tests (D87); the four harness ids in `KNOWN` renamed to their moved paths, so the gate keeps deselecting them | HV1 |
| `runtime/drain.py`, the hook, `hostview/export/nodedir.py`, `export/tpnotes.py` | D58 (hook and catalog copies), D60, D88's constants | HV2 |
| `runtime/daemon.py`, collector, node sampler, scraper, gpuclk, austin tap, agent `OBSERVERS` | D58 (the other copies), D61, D63, D80's options | HV3 |
| `runtime/launchfacts.py`, `hostview/query.py` and their callers | D62, D64 | HV4 |
| `hostview/legacy/`, `convert.py`, `runsrc.py`, `cli.py`, `hostview/export/importer.py`, `hostview/export/tracks.py`, `coverage.py` | the kit and `RunSource` removed; the importer core kept with `RunImporter._passes_from_log`, the engine-track pass and its `ENGINE_TRACKS` rows (D63), the decode-step stand-in (D89) | HV5 |
| `hostview/harness/`, agent commands, their tests and `harness_fixture.py`, `tools/gate.py` | D65's deletions; delivers [#86](https://github.com/jgong5/atom_profiling_skills/issues/86): the non-hermetic harness tests go with the modes they test, and their `KNOWN` ids leave `tools/gate.py` | HV6 |
| `hostview/record.py` (the harness's observe path), `hostview/clocks.py`, spec | D59, D65, D66, D67, D68 | HV7 |
| catalog `ROLES`, collector, `export/naming.py`, `export/run.py`, `procs.sql` and role-naming SQL | D69, D70 | HV8 |
| `hostview/criteria.py`, `verdict.py`, `cli.py` help | D79 | HV9 |
| `sql/atom/*.sql`, `thresholds.sql`, `verdict.py`, `capacity.py`, `stagefit.py`, the rate writers of `hostview/export/importer.py` | D75-D78 | HV10 |
| `l1_timeline.py: failures`, `hostview` window and counts, `pointsum.py`, `aiperf.py` | D73, D74, D80's `pointsum` | HV11 |
| `skills/l1-serving/l1_report.py`, `runtime` scraper keep-list | D71 | HV12 |
| `hostview analyze`, `l1_timeline.py` (reads `host.json` and `host/logs/`, `l2_handoff`), `shared/atomprof.py`, `tools/accept.py` | D72, D74, D81, D82, D84 | HV13 |
| `hostview/compare.py` | D83 | HV14 |
| `skills/overview/overview.py`, `tools/accept.py` overview | D85 | HV15 |
| `skills/l1-serving/SKILL.md`, `recipes.md`, `shared/conventions.md`, `README.md`, `.claude-plugin/marketplace.json`; `skills/sysprof/` and `tests/sysprof/test_skill_doc.py` deleted | D66, D67, D86, D88, D89 | HV16 |
| `tests/l1_serving/` live-chain test on fake servers and a fake AIPerf | Dependencies | HV17 |
| `runtime/atom_sysprof_agent.py: OBSERVERS` austin row, the gpuclk and schedstat changes D86 allows, `skills/l1-serving/SKILL.md` figures; only if A6-A8 stay on this host | D86, Dependencies | HV18 |

**Tasks.** Each is one PR; estimates are weighted lines (rules.md);
`Depends on` chains tasks that edit one file.

| Task | Depends on | Named result | Code | Tests |
|---|---|---|---|---|
| HV1 move and guards | none | `pytest tests -q -k "parity or golden"` passes; `test ! -e skills/sysprof/src` | 450 | 350 |
| HV2 drain module, hook copy | HV1 | A1's `sha1sum` check prints no hook or catalog pair; the tracepoint constants test passes against ATOM | 750 | 100 |
| HV3 daemon helpers, observers, collector copies | HV2 | A1's `sha1sum` check prints nothing; a node-sampler test reads a fake sysfs only | 700 | 150 |
| HV4 launch parser, query helpers | HV3 | no module but `__main__.py` and `cli.py` imports `hostview.cli`; one `launchfacts` test per former parser's case | 300 | 100 |
| HV5 kit removed | HV4 | A2's grep prints no `KitRun`, `kit_run`, `convert-kit`, `import-kit` or `headbench` line; golden unchanged | 550 | 250 |
| HV6 attach, launch and site removed (closes #86) | HV5 | A2's grep prints nothing; `pytest tests/l1_serving -q` passes and leaves no `atom-sysprof*` unit; `KNOWN` holds no harness id | 450 | 200 |
| HV7 the L1 recorder | HV6 | `hostview record` on a stub server and a fake AIPerf log writes D66's `host/` with clocks at both ends | 450 | 250 |
| HV8 roles, process table | HV7 | `pytest tests -q -k role_declared_once` passes | 600 | 200 |
| HV9 criterion table | HV8 | `pytest tests -q -k criterion_declared_once` passes | 600 | 150 |
| HV10 SQL one definition | HV9 | `pytest tests -q -k one_definition` passes for stage F, the collapse rule, the fed interval and the stamp convention (one step in a scrape-made rate and in a held counter lands at the same `ts`); the PR lists each moved number | 700 | 250 |
| HV11 L1's facts in the host view | HV7, HV10 | `pytest tests -q -k one_definition` passes for KV failures, window and cancelled count | 300 | 150 |
| HV12 `l1_report.py` | HV3 | a synthetic scrape's `report-data.json` passes ATOM's `validate_data` and `l1_timeline.py` | 250 | 200 |
| HV13 L1 integration | HV11, HV12 | `accept.py l1` exits 0 on the fixture run with `host`; `pytest tests -q -k missing_metric` passes | 650 | 300 |
| HV14 compare on run directories | HV13 | `compare` on two fixture run directories prints the moved rows; one without `host` reads `not comparable` | 150 | 100 |
| HV15 overview host part | HV13 | #83 A11 on the fixture run | 150 | 120 |
| HV16 skill docs and plugin | HV14, HV15 | #83 A1 and A12 pass | 600 | 0 |
| HV17 live chain on fakes | HV16 | the live-chain test passes in the gate, asserting A6's and A7's checks on the fake run; A13 | 50 | 250 |
| HV18 real run, only if A6-A8 stay on this host (Dependencies) | HV17 | #83 A6-A8 on a real `<run>` and `<run-spans>`; A13 | 50 | 0 |

**Acceptance trace.**

| Item | Design part |
|---|---|
| #83 A1 | H11; D57, D58; HV1-HV3, HV16 |
| #83 A2 | H11; D65, D80; HV5, HV6 |
| #83 A3 | H5; D87; HV1, kept green by every task |
| #83 A4 | H5; D87; HV1, every task that moves the golden |
| #83 A5 | H6; D73-D78; HV10, HV11 |
| #83 A6 | H1; D65-D68, D71, D72, D81, D82; HV13, HV17, HV18 or #87 |
| #83 A7 | H2; D81, D86, D88; HV17, HV18 or #87 |
| #83 A8 | H10; D86; HV18 or #87 |
| #83 A9 | H7; D89; HV13 |
| #83 A10 | H8; D70, D79; HV8, HV9 |
| #83 A11 | H9; D85; HV15 |
| #83 A12 | H11; this section, `docs/principles.md`; HV16 |
| #83 A13 | H11; D80, D87; HV6, HV17 |
| #83 Goal 1 one skill | H1, H11; D57, D66, D81 |
| #83 Goal 2 every function kept | H5; D65, D80, D87 |
| #83 Goal 3 ATOM and AIPerf only | H1; D71, D88 |
| #83 Goal 4 default on, spans opt-in | H1, H2, H10; D67, D86 |
| #83 Goal 5 one definition | H6; D73-D78 |
| #83 Goal 6 simpler code | H8; D57-D64, D69, D70, D75-D80 |
| design input: remote hosts | H4; D59, D65, D68 |
| design input: the `host` block, intrusion kinds | D67, D81 |
| design input: `docs/principles.md` | this section's PR |
| design input: report-data, timeline, L1's inputs | D71, D72, D73 |
| design input: roles, tracepoint constants, persisted names | D66, D70, D88 |
| design input: `shared/aiperf_log.py`, what stays and goes | D57, D80 |
| design input: gpuclk merge, schedstat read | D86 |
| design input: past run | H3; D81 |
| design input: compare, `l2_handoff` | H9; D83, D84 |

## L3 KTRACE (#205)

[#205](https://github.com/jgong5/atom_profiling_skills/issues/205) makes
FlyDSL KTRACE an optional, default-off L3 tool for every FlyDSL kernel ATOM
runs, traced inside a real engine step: a probe mode the agent may use and a
panorama mode the user asks for. Its goals, the owner's decisions 1-14 and
acceptance items A1-A6, B1-B2 live there, written #205 A1 and so on below;
the decisions bind this section and are cited, not restated. The reference
skill in #205's first comment is the source rewritten into `ktrace.md`. This
section replaces D30 (rewritten above) and amends D33, D43 and D46 where they
point here; D22-D28 and D29 are reused as they stand.

Code facts were checked at origin/main f9c4119, FlyDSL `61acf05`
(`/workspace/dsl_study/FlyDSL`, `python/flydsl/expr/ktrace.py`,
`python/flydsl/compiler/backends/_rocm_ktrace_trace.py`), ATOM `adc8f9d8e4`
and aiter `03f9f3757f` (`/workspace/aiter`). "Measured" marks the probes
below, P1-P4 run on node-39 GPU 0 while writing this section with a
throwaway overlay of the shape D91 fixes, P5 read from an existing trace:

- P1: a `git archive` snapshot of `/workspace/aiter` with
  `AITER_JIT_DIR` on a copy of the tree's built `aiter/jit/*.so` ran
  `topk_select(k=1)` correctly with no JIT build.
- P2: the same with the overlay entering `ktrace.capture` and an annotated
  copy of `topk_per_row_argmax`: 10 launches for 5 calls (a `fold0` and a
  `fold1` kernel per call), the records JSON-serialisable.
- P3: gpt-oss-120b TP1 `--enforce-eager` one-step (bs 4, input 128,
  output 4) under `rocprofv3 --kernel-trace` with the overlay on the whole
  command's path: all four Python processes, rocprofv3's own CLI among
  them, entered the capture, the model runner exported 12 launches and the
  others none, the runner's rocpd db held 12 argmax
  dispatches in the same order, exit 0 in 75.8 s, and
  `git -C /workspace/aiter status --porcelain` was unchanged.
- P4: all blocks of a 64-row argmax launch (1024 blocks, 4096 waves): each
  record's `xcc_id` equals the block's linear id mod 4.
- P5: the rank-0 kineto trace of an earlier gpt-oss-120b L2 capture
  (worktree 18, 2026-12-02): 170 step labels, 170 dispatches each of
  `topk_per_row_argmax_fold0_*` and `fold1_*`, none inside a label's GPU
  window, and exactly one `fold0` between one label's window start and the
  next label's.

### Scenarios

#### T1. Probe in situ (#205 Goal 1, decisions 2, 9; A1, A3)

```mermaid
flowchart TD
  H["L2 run: step label, TP, server env, rank traces; FlyDSL kernels to trace"] --> L2T["l2_steps.py --kernel: each kernel's L2 per-call time"]
  L2T --> W["routing table: tree that defines it: aiter, ATOM or FlyDSL"]
  W --> SN["git archive HEAD of a clean tree, twice: original and annotation copy; aiter JIT copy; every imported tree's status recorded"]
  SN --> B{"server's flydsl has flydsl.expr.ktrace?"}
  B -->|"no"| ASK{"user agrees to switch builds?"}
  ASK -->|"no"| STOP["stop and report; the kernel is never adapted"]
  ASK -->|"yes"| S["run S: original source, server's flydsl"]
  S --> O
  B -->|"yes, S is O"| O["run O: original source, ktrace build, rocprofv3 kernel trace, greedy, tokens out"]
  O -->|"original kernel fails"| STOP
  O --> SZ["buffer size from the recorded blocks' waves over O's launches"]
  SZ -->|"over 2 GiB"| STOP
  SZ --> AN["3-8 coarse ranges in the annotation copy, diff saved"]
  AN --> A["run A: annotated, overlay off"]
  A --> T["run T: annotated, overlay on, FLYDSL_KTRACE_BLOCKS=0,0,0"]
  T --> OV{"overflow or count mismatch?"}
  OV -->|"yes"| SZ
  OV -->|"no"| CR{"S, A and T tokens equal O's?"}
  CR -->|"no"| O2["run O again"]
  O2 --> SAME{"O equals itself?"}
  SAME -->|"yes"| STOP
  SAME -->|"no"| NC["correctness: not comparable"]
  CR -->|"yes"| SEL["l3_att_summary.py ktrace: launches matched by ordinal, step only"]
  NC --> SEL
  SEL --> NT["per rank: native step trace, summary, step records"]
  SEL --> PT["run.perturbation and run.consistency per traced kernel, correctness"]
  NT --> RD["agent reads summary and launches"]
  PT --> VD["verdict, directions"]
  RD --> VD
  VD --> ACC["accept.py l3; every imported tree's status unchanged"]
```

#### T2. Panorama in situ (#205 Goal 2, decisions 2, 11; A2)

```mermaid
flowchart TD
  U["user asks for a panorama"] --> PH["phase table: every functional phase, class, payload, source line"]
  PH --> AN["annotate the snapshot; event budget per wave checked"]
  AN --> O["run O as T1"]
  O --> FIT{"all blocks fit in 2 GiB?"}
  FIT -->|"yes"| RUNS["runs A, T as T1, all blocks"]
  FIT -->|"no"| X0{"xcc:0 fits in 2 GiB?"}
  X0 -->|"yes"| RUNS0["runs A, T as T1, xcc:0, coverage recorded"]
  X0 -->|"no"| STOP["stop: bytes needed per kernel; fewer kernels or probe"]
  RUNS --> SEL["l3_att_summary.py ktrace"]
  RUNS0 --> SEL
  SEL --> V["l3_ktrace_view.py per rank: Root, Rank, Layer or Invocation, Stage Breakdown, kernel, Block, WaveNN, StackedRanges"]
  V --> VAL["l3_ktrace_view.py --validate"]
  VAL --> PR["directions with the proposal fields"]
  PR --> ACC["accept.py l3"]
```

#### T3. Cost measured (#205 Goal 3; A4)

```text
in situ, topk_per_row_argmax:  T1 run -> traced_ratio at probe density
                               T2 run -> traced_ratio at panorama density
standalone, two aiter op_tests: O, A, T per density (T5) -> traced_ratio
beside PR #33 layernorm 1.12x / 1.10x -> D105 table and the default (off)
```

#### T4. Verdict and proposals in the overview (#205 Goal 4, decision 13; A5)

```mermaid
flowchart LR
  F["findings: pipeline.ktrace, ktrace_summary, run.perturbation, directions"] --> OVW["overview.py"]
  OVW --> SEC["KTRACE section: stage overview, phase-to-source, perturbation, proposals, trace links"]
```

#### T5. Standalone (#205 decision 4; A4 standalone, B2)

```mermaid
flowchart LR
  K["kernel and its routed test"] --> SN["snapshot of the defining tree"]
  SN --> R["runs O, A, T of the test under rocprofv3 kernel trace, overlay on T"]
  R --> P["perturbation over all launches; the test's own pass is correctness"]
  P --> ACC["accept.py l3"]
```

#### T6. MoE, best effort (#205 B1)

```mermaid
flowchart LR
  C["counting run: ATOM_USE_TRITON_MOE=0, ATOM_USE_TRITON_GEMM=1, prefill of at least 256 tokens"] --> Q{"flydsl_moe_stage1/2 in rank 0's step?"}
  Q -->|"yes"| P["T1 on those kernels"]
  Q -->|"no, or the engine fails"| M["comment on #205 with the evidence, move B1 to #5"]
```

#### T7. Gate (#205 A6)

`tools/gate.py` runs `tests/l3_kernel_pipeline/test_ktrace_view.py` with the
rest; its regrouping tests always run, and those that encode with FlyDSL run
when `ATOM_L3_FLYDSL` names a ktrace-capable build (D107).

### Decisions

Each names its basis and its strongest rejected alternative.

#### Module boundaries and the hook

**D91. The capture overlay.** `skills/l3-kernel-pipeline/ktrace_overlay/`
holds only `sitecustomize.py`. The skill prepends it to `PYTHONPATH` of the
traced command alone, after rocprofv3's `--`, so the rocprofv3 CLI and the
untraced runs never load it. In each process it imports
`flydsl.expr.ktrace` and enters `ktrace.capture(f"ktrace_{pid}")` with no
`blocks` or `out_dir`, so FlyDSL's own `FLYDSL_KTRACE_BLOCKS`,
`FLYDSL_KTRACE_BUFFER_BYTES` and `FLYDSL_KTRACE_DUMP_DIR` govern it; with no
dump directory set it prints one line and does not capture. An atexit
handler under try/except exits the capture, calls `export()` and writes
`ktrace_<pid>.json.gz`: pid, `torch.cuda.current_device()`, the `flydsl`
package path and version, the name table, `launches()` and the raw records;
on any exception, overflow included, it writes `ktrace_<pid>.error` with the
message instead. A process with no records writes nothing. Then, as
`skills/l1-serving/runtime/sitecustomize.py` does, it runs the next
`sitecustomize` on `sys.path` after its own directory that has not run,
keeping its own copy of those lines. Basis: #205 decision 5; code:
`Capture.__enter__` adds a blocks hint only when given;
`CompilationContext.compile_hints` is `threading.local`, and
`atom/model_engine/async_proc.py: AsyncIOProc.__init__` builds the runner
and runs `busy_loop` on the spawned process's main thread, the thread
sitecustomize runs on, so every compile in a worker sees the hint;
`Capture` keeps records only in `_records` and `_names`, which D95 and D98
need; `atom/model_engine/model_runner.py` sets the device to the local rank;
measured P2, P3. Reading `_records` and `_names` is a stopgap on private
attributes: D107's FlyDSL test fails when they change, and
[#208](https://github.com/jgong5/atom_profiling_skills/issues/208) holds
the public API that replaces it (principle Measure first; prefer two-way
doors). Rejected: an overlay
always on the server's path with variables of its own, which repeats
FlyDSL's settings and loads flydsl into rocprofv3's own Python; decoding the
native export back into records, which loses the `kind`, `slot` and
`start_slot` fields `build_timeline` pairs on; importing L1's chaining code,
which ties L3 to a runtime installed on remote hosts.

**D92. Tree snapshots.** The kernel is annotated in a snapshot of the tree
that defines it, taken only when `git -C <tree> status --porcelain
--untracked-files=no` is empty; otherwise the skill asks. `git -C <tree>
archive HEAD` is extracted twice: `<run_dir>/inputs/src/<aiter|atom|flydsl>`
stays as archived and goes first on `PYTHONPATH` for runs S and O;
`inputs/src_annotated/<tree>` takes the annotations and goes first for runs
A and T. So all runs import the same code, and O's rerun (D93) needs no undo.
The tree is the one the server imports (`server_env` `PYTHONPATH`, else the
import's `__file__`). For aiter, `AITER_JIT_DIR=<run_dir>/inputs/aiter_jit`
holds a copy of `<tree>/aiter/jit/*.so`, shared by both extracts.
`artifacts/ktrace/<tree>.diff` is `diff -ruN` of the two extracts, never in
the repo (#205 decision 14). `pipeline.ktrace.trees` records every aiter,
ATOM and FlyDSL tree the runs import, with its path, HEAD and `status
--porcelain` before the first run and after the last (#205 A3): a
snapshotted package's source tree, and for every other package, the server's
flydsl and the ktrace build included, `git -C <dir of its __file__>
rev-parse --show-toplevel` under that run's `PYTHONPATH`; a package outside
any git tree is recorded with a null HEAD. Basis: #205 decision 3, A3;
rules.md (a tree is a worktree or a `git archive` snapshot); code:
`aiter/jit/core.py: get_user_jit_dir` builds into the package's own `jit/`
when writable, which in a bare snapshot is every module; measured P1, P3,
the snapshot 243 MB and the module copy 38 MB per run. Rejected:
`AITER_JIT_DIR=<tree>/aiter/jit`, which builds any missing module into the
shared tree; one extract with the annotation diff reverse-applied before an
S or O run, which makes every unannotated run depend on the patch applying
back cleanly, for 243 MB of disk saved.

**D93. The runs.** Every KTRACE run is one D22 one-step under `rocprofv3
--kernel-trace -d . -o run_%pid%` in `artifacts/rocprof_<run>/`, with D23's
environment minus every `FLYDSL_KTRACE_*`, on the same GPUs, and D24's
`ATOM_SHUTDOWN_TIMEOUT_S=600` and own process group, killed past 900 s; a
killed run stops the KTRACE run, naming its log:

| Run | Source | flydsl | Overlay | Purpose |
|---|---|---|---|---|
| S | original | the server's | no | only when the server's lacks `flydsl.expr.ktrace`, after asking to switch; else S is O |
| O | original | ktrace build | no | baseline, consistency (D95a), buffer size (D94) |
| A | annotated | ktrace build | no | annotation cost with tracing off |
| T | annotated | ktrace build | yes | the trace |

`l3_one_step.py` gains `--temperature` (the KTRACE runs pass 0) and
`--tokens-out <json>`; correctness is every run's output token ids equal to
O's. On a mismatch O runs once more: when O disagrees with itself the
result is `not comparable`; when O agrees with itself and S, A or T
differs, or the original kernel fails on the ktrace build, the run stops and
says so, never adapting the kernel (#205 decision 9). A traced kernel that
does not dispatch at temperature 0 runs at the default and records
`not comparable`. Run T exports into
`FLYDSL_KTRACE_DUMP_DIR=artifacts/ktrace/raw/`. Basis: #205 decisions 7, 9;
code: `atom/model_ops/sampler.py: Sampler.forward` returns
`topk_select(logits, 1)` for an all-greedy batch, and
`SamplingParams.temperature` defaults to 1.0, which samples; the overlay
exports in an atexit handler while the worker shuts down, and ATOM kills a
worker after `ATOM_SHUTDOWN_TIMEOUT_S` (default 5 s, D24); measured: the earlier in-situ run's
`artifacts/l3.env` (worktree 23) has the FlyDSL checkout's build on
`PYTHONPATH`, which is ktrace-capable, so S is O on node-39. Rejected: a
separate counting run, an engine start for numbers O gives; no in-situ
correctness check, which fails decision 9.

**D94. Buffer and coverage.** Only a recorded block's waves claim buffer
regions, so the size counts recorded waves. From O's db, for every
annotated kernel and every launch of it in the traced rank's process,
warmup included, since the capture never reads mid-run: recorded blocks
per launch (1 in probe, which sets `FLYDSL_KTRACE_BLOCKS=0,0,0`; every
workgroup in panorama; ceil(workgroups / X) under `xcc:0`, X the device's
XCD count, `num_xcc` in its KFD topology node's `properties`, 4 on node-39) x
ceil(workgroup threads / 64), summed. `FLYDSL_KTRACE_BUFFER_BYTES` = 8 KiB
x that sum x 1.25, the margin for partitions that fill unevenly, at least
64 MiB and at most 2 GiB, FlyDSL's limit. Panorama starts with every block;
when that size exceeds 2 GiB it sets `FLYDSL_KTRACE_BLOCKS=xcc:0`, every
X-th block, and `pipeline.ktrace.coverage` states the recorded blocks
read back from the records. When the size still exceeds 2 GiB at the
mode's narrowest filter, probe's one block or panorama's `xcc:0`, the run
stops before A and T and reports the bytes needed with each kernel's
launches and waves, so the user can trace fewer kernels per run or take
probe. An overflow `.error` names FlyDSL's `FLYDSL_KTRACE_BUFFER_BYTES>=`
size: T reruns at that size when it is at most 2 GiB, else at the next
filter or stops as above. A truncation `.error` naming a
`FLYDSL_KTRACE_BUFFER_BYTES>=` size, a partition out of room, reruns at it
like an overflow; one naming none, a wave past its event budget, is
answered by coarser annotation, not a larger buffer. A launch
count that D95 cannot match means rerun with a larger buffer or fewer
blocks; a partial trace is never used. Basis: #205 decisions 2, 7; code
(FlyDSL 61acf05): `ktrace_format.py` `RECORD_BYTES` 32 x `EVENTS_PER_WAVE`
256 = 8 KiB per wave; `FlyKtraceToROCDL.cpp: emitPrologue` claims a region
only where the block filter records; `partitionOf` spreads waves over up
to 256 partitions by block, wave and dispatch id, and `ktrace_format.py:
layout` gives each partition an equal share; `utils/env.py:
KtraceEnvManager.buffer_bytes` has `max_value=1 << 31`, which
`EnvOption.__get__` enforces with a `ValueError`;
`rocm_ktrace_buffer.py: read_records` raises on overflow with the size
that holds the busiest partition, and on truncation, naming that size
only when a partition ran out of room; measured P4.
Rejected: guarding annotations by `block_idx % s`, which changes the
kernel's control flow; sizing from every block of every launch in probe,
which a MoE stage's warmup grid can push past FlyDSL's limit though probe
records one block.

**D95. Step selection.** `l3_att_summary.py ktrace` takes the runs'
directories, `--kernel` once per annotated kernel name, `--l2-named
artifacts/l2_named.json` (D95a), `--step-regime` (the handoff's step
label), the model path and `--out artifacts/l3_ktrace.json`. Every rule below runs per annotated
kernel name, whichever kernel the handoff named.
For each `ktrace_<pid>.json.gz` of run T it opens
`run_<pid>_results.db`, lists that db's dispatches of the annotated names
by start, and pairs the k-th with the k-th KTRACE launch; unequal counts
stop it with both counts. The step's launches are those whose dispatch is in
`step_dispatches` (D25a) for its name, which fails on an odd prefill count,
so a kernel the warmup forward does not dispatch stops the run rather than
splitting wrong. Per rank r, with the flydsl path the
records file names on `sys.path`, it writes `artifacts/ktrace/rank<r>.pftrace.gz`
through FlyDSL's `write_trace` on the step's records only,
`rank<r>_summary.json` through `summarize`, and `rank<r>.records.json.gz`
(step records, name table, each launch's kernel name and group, rank,
model name, layer count, flydsl path) for D98. Basis: #205 decision 7, A1; principle High
cohesion: the step rule, the rank dbs and the ATT perturbation already live
in `l3_att_summary.py`; code: `Capture.launches` carries the AQL queue and
packet ids and no kernel name, while rocpd's `dispatch_id` is rocprofiler's;
`Capture.export` is `write_trace` on the snapshot; measured P3 (12 = 12,
in order). Rejected: a `step` command in `l3_ktrace_view.py`, which probe
would then use (#205 decision 11); clearing the capture at the step's
start, which needs a hook in ATOM's loop (#205 decision 5); matching by
dispatch id, two id spaces.

**D95a. L2 time of a traced kernel.** The kernels traced are the user's or
the agent's choice, not the handoff's: #205 A1 traces the sampler's
`topk_per_row_argmax` from a gpt-oss-120b L2 run, whose handoffs on node-39
have named the Triton MoE GEMM `_moe_gemm_a16w4` (D22).
Each traced kernel's L2 per-call time comes from `l2_steps.py <L2's
ranks[].trace> --breakdown <breakdown.rank> --kind <the handoff label's
kind> --kernel <name>`, a new repeatable flag, saved as
`artifacts/l2_named.json`: `breakdown.named` lists, per name, every (grid,
block) group with `top_kernels`' fields. A named kernel
belongs to the step whose GPU window start is the last at or before its
own start, over every step label in the trace; the `--kind` filter applies
after, so a prefill's sampler kernels never count in the decode before it. `run.consistency` then holds
D28's check per traced kernel: O's median over the step's dispatches at the
grid D25a's null-grid rule picks, against L2's group of that name and grid,
within 0.5x-2x. A kernel L2 has no group for, at that grid or at all, shows
the null or the L2 grids and marks the verdict unconfirmed. Basis: #205 A1,
decision 10; D28; code: `atom/model_engine/model_runner.py: run_model`
wraps only the model in `record_function(label)` and `postprocess` runs the
sampler after it, while `l2_steps.py: load_rank` keeps only the window's
kernels; measured P5. Rejected: the handoff's `per_call_ms`, which times
another kernel; no L2 check for a non-handoff kernel, which drops D28's
name, grid and time check from the acceptance venue.

**D96. Perturbation.** `run.perturbation`: `runs`, keyed S, O, A, T, each
`{median_us, dispatches}` per annotated kernel in the step on the traced
rank (rank 0 when it traced) plus `step_ms`; `kernels`, per annotated
kernel, its `build_switch_ratio` O/S, `traced_ratio` T/O and
`annotated_ratio` A/O; the same three ratios at the top over the sum of the
annotated kernels' medians, one call's time; and `over_signal`, true when
any kernel's `traced_ratio` exceeds 1.05, which makes findings say the
phase shares cannot rank hotspots. `step_ms` is the mean, over the steps L3
reads, of a step's span from its first dispatch's start to its last
dispatch's end on that rank. Standalone: the same over all the kernels'
launches, `step_ms` null. Basis: #205 decision 10, A1; reference section 10
(`traced_median / original_median`); P2: one call can be several kernels.
Rejected: T/A as the ratio, which hides a cost the annotations add with
tracing off; A/O shows it on its own; ratios of the handoff's kernel, which
the run may not trace.

**D97. Layer or invocation.** Group k holds the k-th step launch of each
annotated kernel. It is `<model> Layer k` only when every annotated kernel's
step launch count equals `num_hidden_layers` in the model's `config.json`,
else `Invocation k`; `pipeline.ktrace.group` says which. Basis: #205
decision 8; measured P2, P5: the k=1 argmax is a `fold0` and a `fold1`
kernel per call. Rejected: one group per launch, which splits a call's two kernels.

**D98. Panorama view.** `l3_ktrace_view.py <rank<r>.records.json.gz> --out
<rank<r>_view.pftrace.gz>` imports `build_timeline` and `encode_pftrace`
from the flydsl path the records file names. It calls `build_timeline` once
on the rank's step records, the call `write_trace` makes for
`rank<r>.pftrace.gz` (D95), so every launch shares the rank's one origin.
It then re-parents each launch subtree: a `launch <k> (queue <q>, dispatch
<d>)` track's `WG` and `Wave<n>` tracks go under Root / `Rank r` / group
(D97) / `<kernel>` / `Block x` or `Block(x,y,z)` / `WaveNN` /
`StackedRanges`, the launch identified by queue and dispatch through the
records file, every slice and instant moved unchanged, token-range lanes
included. Under each group a `Stage Breakdown` track holds one derived
slice per phase name, minimum start to maximum end of that name's complete
ranges in the group, ordered by name-table id (first annotation order), with
the contributing range count as payload; a phase with only marks or
unclosed ranges gets no envelope. Sibling order is numeric through each
track's order. Beside it `rank<r>_view.map.json` records the records path,
rank, group rule and each wave track's hardware location and dispatch ids.
The native trace stays. Basis: #205 decisions 5, 11; reference sections
6.1-6.3 (one origin per rank or capture); code: `build_timeline` sets one
origin at the earliest record given, names tracks `launch <k> (queue <q>,
dispatch <d>)`, `WG(x, y, z)` and `Wave<n>`, and `encode_pftrace` writes a
track's `order` as `sibling_order_rank`. Parsing those names is a stopgap
D107's FlyDSL test guards, and
[#208](https://github.com/jgong5/atom_profiling_skills/issues/208) holds
the public API that replaces it. Rejected: `build_timeline` per launch,
which zeroes each launch at its own earliest record and puts a group's
kernels on unrelated axes; an encoder of our own (#205 decision 11);
hardware location in track names, which the reference keeps as metadata.

**D99. Validation.** `l3_ktrace_view.py --validate <view>` reads the file
with a standard-library decoder of the fields `encode_pftrace` writes, finds
the records through the map beside it, and checks reference section 6.4:
unique track ids; every parent resolves; each `WaveNN` sits under the
rank, group, kernel and block the map names; begins and ends balance per
track; no negative duration; per-track time order; every slice and instant
of one `build_timeline` call on all those records present with its time,
name and payload; every derived envelope equal to its contributors' bounds and
counted apart from recorded events. It prints one line per failure and
exits 1. Basis: #205 decision 11, A2; principle KISS. Rejected:
trace_processor, the L1 host view's opt-in install (D88), which would make
A2 depend on it.

#### Findings, checker, overview, docs

**D100. Run directory and findings.** A KTRACE run adds:

```text
inputs/src/<tree>/            git archive snapshot as archived, runs S and O (D92)
inputs/src_annotated/<tree>/  the same, annotated, runs A and T (D92)
inputs/aiter_jit/             copy of the tree's built aiter/jit/*.so
artifacts/rocprof_<S|O|A|T>/  run_<pid>_results.db per process (D93)
artifacts/tokens_<run>.json   output token ids (D93)
artifacts/ktrace/<tree>.diff  annotation diff of the two extracts
artifacts/ktrace/raw/         run T's FLYDSL_KTRACE_DUMP_DIR: ktrace_<pid>_ktrace.pftrace.gz, ktrace_<pid>.json.gz
artifacts/l2_named.json       l2_steps.py --kernel output (D95a)
artifacts/ktrace/rank<r>.pftrace.gz, rank<r>_summary.json, rank<r>.records.json.gz
artifacts/ktrace/rank<r>_view.pftrace.gz, rank<r>_view.map.json   (panorama)
artifacts/l3_ktrace.json      D95's output
```

`pipeline.ktrace` becomes an object in every venue: `mode` (probe,
panorama), `build` {path, version}, `trees` (D92), `kernels`, `phases`
[{name, class, source, payload}] with `class` one of compute, memory, wait,
sync, mixed, control, `blocks`, `buffer_bytes`, `coverage`, `group`,
`correctness`, and `ranks` [{rank, pid, ordinals, launches, waves, records,
trace, view}]. `pipeline.ktrace_summary` stays, naming the traced rank's
summary. `run.perturbation` is D96's; in situ, `run.consistency` holds
D95a's result per traced kernel. `directions` entries keep `text` and
`confidence` and may carry `location`, `change`, `mechanism`,
`prerequisites`, `risks`, `experiment`, `accept_reject` and `status`
(proposed, implemented, validated). `viewers` lists each native trace and
view with Perfetto UI. `REQUIRED` does not change. Basis: #205 decisions 10,
12, 13, A1, A3; principle Keep what users already see (`ktrace_summary` and
the overview's bars from it stay); code: `atomprof._check` passes extra
keys. Rejected: `pipeline.ktrace` as a list of paths, which cannot carry the
mode, ranks or trees A1 and A3 read.

**D101. `accept.py l3`.** With `pipeline.ktrace` set, in any venue:
`mode` is probe or panorama; every rank's `trace` exists, ends
`.pftrace.gz`, decodes with D99's reader and holds `launches` launch
tracks, and `launches` equals the length of `ordinals`;
`run.perturbation` has numeric `traced_ratio` and `build_switch_ratio`, and
in situ each run's `step_ms`. Panorama adds: each rank's `view` exists;
every phase has a class; every direction carries the proposal fields listed in D100 with a
valid `status`. An in-situ KTRACE run needs no ATT or counters, since
KTRACE and ATT never share a run, and still needs `run.consistency`. A list
`pipeline.ktrace` fails with one line naming the object form, so
`tests/tools/test_accept.py`'s standalone fixture changes with this
requirement. Basis: #205 A1, A2, decision 12, Non-goals; D33's gunzip row
keeps an input. Rejected: running `--validate` inside accept, a second home
for A2's check.

**D102. Overview.** An L3 run with `pipeline.ktrace` gets a KTRACE part:
the stage overview, bars of mean per-wave time per phase (`total_ns /
count` from `pipeline.ktrace_summary`) labelled with the phase's class; the
phase-to-source table from `pipeline.ktrace.phases`; `run.perturbation`; a
proposals table from `directions`; and links to every rank's native trace
and view. The standalone phase-totals bars move into that part unchanged,
and `side_file` reads `pipeline.ktrace_summary` in any venue. Basis: #205
decision 13, A5; D43. Rejected: reading the view or records, a second
reader of files no block contract fixes.

**D103. Standalone venue.** The routed test (D29) runs from the snapshot's
root with the overlay on run T, as O, A and T under `rocprofv3
--kernel-trace`; no step selection, so the overlay's export is the native
trace and D96 uses every launch. The test's own pass against its reference
is correctness. aiter and ATOM kernels get a standalone entry through their
snapshot; the FlyDSL-checkout row keeps its procedure with the capture API
in place of the `collect` wrapper. Standalone serves fast iteration and A/B
of proposals; acceptance is in situ. Basis: #205 decisions 4, 6, B2.
Rejected: keeping the `collect` wrapper, which decision 6 replaces.

**D104. Skill documents.** `skills/l3-kernel-pipeline/ktrace.md` is new,
read on demand: the modes and what each records (probe's reasons to use
it, never required, and panorama only on request), snapshots (D92), the
phase table and annotation rules (names `function.phase[.role]`, numeric
identity in payloads, 3-8 coarse ranges then 1-2 refined, the 255-event
wave budget counted over loop trips, no new waits or barriers), the runs
(D93-D96), the view (D98-D99), reading `summary()`, `launches()` and both
traces (`recipes.md`'s KTRACE section moved here), the findings fields
(D100) and the proposal fields with their acceptance rules (reference
sections 11-12, rewritten), and the reference's troubleshooting table.
`SKILL.md` keeps when to use KTRACE and which mode and points to
`ktrace.md`; its routing table marks KTRACE yes for kernels under aiter
`aiter/ops/flydsl/` and for a new row, ATOM's FlyDSL kernels under
`atom/mono` and `atom/models/*/mono/kernels`. Basis: #205 decisions 1, 3,
12. Rejected: the reference verbatim, which carries another repo's paths and
none of the run directory or findings conventions.

#### Cost, B1, tests

**D105. KTRACE cost.** `traced_ratio` (D96) of each measured target, one
row per target and density:

| Target | Venue | Probe | Panorama |
|---|---|---|---|
| aiter `topk_per_row_argmax` (gpt-oss-120b sampler) | in situ, #205 A1 and A2 | 1.07x per call on rank 1: `fold0` 1.11x, `fold1` 0.98x; rank 0 0.99x (2f71815) | 1.36x and 1.35x per call on ranks 1 and 2: `fold0` 1.43x and 1.42x, `fold1` 1.13x and 1.15x; rank 0 1.43x (2f71815) |
| aiter `op_tests/test_flydsl_moe_gfx942.py`, one case | standalone | 1.02x (5d1a560) | 1.08x (5d1a560) |
| aiter `op_tests/test_flydsl_pa_decode.py`, one case | standalone | 1.01x (5d1a560) | 1.02x (5d1a560) |
| FlyDSL `layernorm_kernel_0` | standalone, #205 B2 | PR #33's old wrapper 1.12x, 1.10x on a rerun; the capture API 1.10x (5d1a560) | not measured |

Probe density is 3-8 coarse ranges on block 0; panorama every phase on all
blocks. The default that follows: KTRACE stays off unless the agent
chooses probe or the user asks for panorama (#205 Goal 3). Within each
density the cost follows the records a launch writes (`records` in
`rank<r>_summary.json`) per microsecond of its untraced time. Probe: about
0.1 and 0.2 per us on the 229 us MoE and 107 us PA kernels, 1.02x and
1.01x; 2 per us on the 26 us argmax call, 1.07x; 5 per us on the 5 us
layernorm, 1.10x. Panorama: about 3 per us on PA, 1.02x; 640 on MoE,
1.08x; 4000 on the argmax call, 1.35x. A probe's records cost more each
than a panorama's: layernorm's 5 per us cost 1.10x, MoE's 640 1.08x. A
traced run also recompiles what it traces, and a panorama spends its exit
reading records: the MoE panorama's run T took 94 s against O's 13 s. So
probe is cheap enough to be the agent's choice where it writes under 1
record per us. `traced_ratio` passes the 5% signal from 2 probe records
per us, on the argmax call and layernorm, and from 640 panorama records
per us, on MoE and the argmax call. There the phase shares cannot rank
hotspots, and the findings coarsen and rerun or rest on O, as `ktrace.md`
says for `run.perturbation`. Basis: #205 A4; code:
`test_flydsl_moe_gfx942.py` targets the gfx942 whole-MoE backend and `test_flydsl_pa_decode.py` runs on gfx942. Rejected:
`op_tests/test_flydsl_hgemm.py`, whose `SUPPORTED_GFX` is gfx950 and
gfx1250. A chosen case that fails on the ktrace build is replaced by
another gfx942 FlyDSL op_test, named in K8's PR.

The in-situ row (K7, #217): gpt-oss-120b TP4 `--enforce-eager` on node-39,
`decode[bs=32 tok=32 d=32]`, the step's 15 decode calls on each rank. Each
call is two kernels: `fold0` scans the row in 32x32 workgroups (about 20 us
untraced), `fold1` folds the partials in 32 (4-7 us). The probe traced
block 0 with 7 ranges per kernel pair; the panorama traced every block of
the step's launches, 15840 per rank, with 9 phases, 24 events per wave.
"Per call" is the ratio of the summed medians, taken per rank from each
run's rocpd dbs the way `run.perturbation` takes rank 0's. `fold1` is
bimodal per rank: in each run O and A one rank's median sits at 3.5-4.2 us
and three at 6.6-6.9 us, and which rank is fast changes between runs. Rank
0 was fast in the probe's T and the panorama's O, so its ratios in
`run.perturbation` (`fold1` 0.70x and 1.85x, per call 0.99x and 1.43x)
compare the two modes. The cells lead with ranks whose `fold1` was slow in
both O and T: there the probe costs 1.07x per call, above the 5% signal,
and the panorama slows `fold1` too. `annotated_ratio` stayed within
0.85-1.01x on the ranks the cells give. The panorama export ran within
65 s of the workers' shutdown, against the 600 s `ATOM_SHUTDOWN_TIMEOUT_S`.

The standalone rows (K8, #218): node-39, one GPU, aiter 03f9f3757f and
FlyDSL 61acf05 (build 0.5.1, so S is O), runs O, A and T per density as
D103 says. MoE: the shipped row `test_moe(2048, 4096, 192, 192, 8,
'per_tensor', 'silu', '64_128_256_True:1x4_64x256:128')`, called alone
because the script's `main` runs every row; its Gate/Up kernel
`moe_2stage_gateup_prefill_1x4_0`, 1344 workgroups, 14 launches per run.
The probe traced 4 ranges; the panorama 10 phases, one per K-loop trip
included, on the 16086 blocks that ran, 32 events per wave. PA:
`test_pa_decode[fp8-torch.bfloat16-per-tensor-plain-v-head1024]`, the
longest gfx942 FP8 case, `pa_decode_tile_kernel_kvfp8_qbf16_d1024_bs128_gqa4_mtp1_vplain`,
6 workgroups, one launch per run, so its ratios hold to about 1%: O took
107.0 and 106.1 us in the two runs. The probe traced 3 ranges; the
panorama 7 phases, one per KV tile included, on the 5 blocks with work.
`annotated_ratio` stayed within 0.99-1.01x. Layernorm: the routed test with
`ROCDSL_LAYERNORM_SHAPES=64,8192,bf16`, 113 launches, 3 ranges on block 0.

**D106. B1 on gfx942.** K9 first runs one O-style run (no overlay) of
gpt-oss-120b with `ATOM_USE_TRITON_MOE=0` and `ATOM_USE_TRITON_GEMM=1` on
a prefill label of at least 256 tokens. When rank 0's db holds
`flydsl_moe_stage1` or `stage2` dispatches in the step, K9 runs T1 on them
and `accept.py l3`; otherwise it comments on #205 with the engine log or the
MoE kernels that ran, and moves B1 to #5. Basis: #205 B1 and its design
input (no native FP4 MFMA on gfx942, unchecked on GPU); D23 (gpt-oss MXFP4
on gfx942 asserts `ATOM_USE_TRITON_GEMM or ATOM_USE_TRITON_MOE`).
Rejected: deciding from the routing code alone, when whether the stage
kernels build and dispatch is a run-time fact.

Result (K9, #219): B1 moved to #5 (5f7a5be). The counting run, TP1 on a
`prefill[bs=1 tok=512 ctx=512]` label, aborted in warmup: aiter took its
a4w4 FlyDSL fallback, and the activation quant that feeds stage 1 has
no fp4x2 output in this build. Neither stage dispatched;
[the evidence on #205](https://github.com/jgong5/atom_profiling_skills/issues/205#issuecomment-7673659036).

**D107. Tests and gate.** `tests/l3_kernel_pipeline/`: the overlay in a
subprocess with a stub `flydsl.expr.ktrace` package on the path (capture
entered, files written at exit, an exception leaves the process running,
no dump directory means no capture, the next `sitecustomize` runs once);
`l3_att_summary.py ktrace` on synthetic rocpd dbs and records (ordinal
pairing, unequal counts, step only, ratios); the view's regrouping and
envelopes on synthetic timeline dicts; and, through FlyDSL's real
`build_timeline`, `encode_pftrace` and `write_trace`, the view and
`--validate` end to end on synthetic records, a broken view failing. The
FlyDSL tests import from `ATOM_L3_FLYDSL`, a ktrace-capable
`python_packages` directory, and skip without it, as the trace-processor
tests do with `ATOM_SYSPROF_TP_BIN`; on node-39 the local overlay file's
export line gains
`ATOM_L3_FLYDSL=/workspace/dsl_study/FlyDSL/build-fly/python_packages`.
No test needs a GPU. Basis: #205 A6; D34; code:
`tests/l1_serving/conftest.py` skips the same way, and the gate's
`/opt/venv` flydsl 0.3.1 has no `flydsl.expr.ktrace`. Rejected: tests
hard-coding the checkout path, false on any other machine.

### Simpler alternative

Keep D30's standalone procedure and only swap `ktrace.collect` for
`ktrace.capture` inside a test wrapper: no overlay, no step selection, no
view. It fails #205 Goal 1 and decision 4 (in situ is the acceptance venue),
A1 and A2 (in-situ runs), decision 11 (the panorama layout) and decision 5
(the hook). An overlay without step selection, exporting every launch of
the process, fails A1's "the step's launches only".

### Low confidence

None. The decisions that turned on a number rest on P1-P4. Whether
gpt-oss-120b's greedy output repeats run to run is not measured; D93's
rule gives a result either way.

### Dependencies

No spike and no sync issue: this repository forks no upstream, and every
interface used exists at the commits above. One owner action, outside the
repository: the node-39 export line in `.claude/agent-team.local.md` gains
`ATOM_L3_FLYDSL` (D107). Without it the FlyDSL tests skip and the gate
still passes; A6 holds through the regrouping tests, which always run, and
fully once the variable is set. K7-K9 use idle GPUs on node-39, which the
local overlay file allows.

### Summary

**Deliverable.** KTRACE in L3 as #205 decides: the capture overlay, a
`ktrace` mode of `l3_att_summary.py`, `l2_steps.py --kernel`, `l3_ktrace_view.py`, the findings
fields, `accept.py l3` and overview changes, `ktrace.md` with the
`SKILL.md`, `recipes.md` and routing-table changes, and the D105 figures.

**Scope and non-goals.** #205's. This design adds two `l3_one_step.py`
flags (D93) for decision 9's in-situ correctness, and `l2_steps.py
--kernel` (D95a) for the L2 time of a kernel the handoff does not name. Fixes the live runs find
are tasks of their own.

**Change per file.**

| File | Content | Task |
|---|---|---|
| `skills/l3-kernel-pipeline/ktrace_overlay/sitecustomize.py`, `tests/l3_kernel_pipeline/test_ktrace_overlay.py` | D91 | K1 |
| `skills/l3-kernel-pipeline/l3_one_step.py`, `l3_att_summary.py`, `tests/l3_kernel_pipeline/test_one_step.py`, `test_att_summary.py` | D93's flags, D95, D96, D97's group | K2 |
| `skills/l2-forward-step/l2_steps.py`, `tests/l2_forward_step/test_l2_steps.py` | D95a | K10 |
| `skills/l3-kernel-pipeline/l3_ktrace_view.py`, `tests/l3_kernel_pipeline/test_ktrace_view.py`, `conftest.py` | D98, D99, D107 | K3 |
| `tools/accept.py`, `tests/tools/test_accept.py` | D101 | K4 |
| `skills/overview/overview.py`, `skills/overview/SKILL.md`, `tests/overview/test_overview.py` | D102 | K5 |
| `skills/l3-kernel-pipeline/ktrace.md` (new), `SKILL.md`, `recipes.md`, `shared/conventions.md` | D92-D94, D100, D103, D104 | K6 |
| `docs/design.md` D105 in-situ cells | #205 A1-A3, A5, A4 in situ | K7 |
| `docs/design.md` D105 standalone cells and default | #205 A4, B2 | K8 |
| none, or a comment on #205 and #5 | #205 B1, D106 | K9 |

**Tasks.** One PR each; estimates are weighted lines (rules.md).

| Task | Depends on | Named result | Code | Tests |
|---|---|---|---|---|
| K1 capture overlay | none | `pytest tests/l3_kernel_pipeline -q -k overlay` passes, the stub capture entered in a child process and its files written at exit | 70 | 130 |
| K2 one-step flags, step selection, perturbation | none | `pytest tests/l3_kernel_pipeline -q -k "ktrace or one_step"` passes; unequal counts fail naming both; two kernels per call give per-kernel and summed ratios | 210 | 220 |
| K10 L2 time of a named kernel | none | `pytest tests/l2_forward_step -q -k named` passes; a synthetic trace's kernel after the window counts in its step | 30 | 50 |
| K3 panorama view and validator | none | with `ATOM_L3_FLYDSL` set, `pytest tests/l3_kernel_pipeline -q -k ktrace_view` passes with no skip; a broken view fails `--validate` | 280 | 220 |
| K4 checker | K3 | `pytest tests/tools -q -k l3` passes; a panorama fixture missing a proposal field fails | 90 | 120 |
| K5 overview KTRACE part | none | `pytest tests/overview -q` passes; the fixture page has the KTRACE part with every rank's trace link | 90 | 80 |
| K6 skill documents | K1, K2, K3, K4, K5, K10 | `grep -rn "ktrace.collect" skills/l3-kernel-pipeline` prints nothing; `claude plugin validate .` passes | 380 | 0 |
| K7 live probe and panorama | K6 | #205 A1, A2, A3, A5 on gpt-oss-120b `topk_per_row_argmax`; D105's in-situ cells filled | 30 | 0 |
| K8 standalone cost and B2 | K6 | #205 B2; D105's standalone cells and the default filled | 30 | 0 |
| K9 MoE best effort | K6 | #205 B1 met, or B1 moved to #5 with D106's evidence | 0 | 0 |

**Acceptance trace.**

| Item | Design part |
|---|---|
| #205 Goal 1 any FlyDSL kernel ATOM runs, trees untouched | T1; D91, D92, D104; K1, K6, K7 |
| #205 Goal 2 panorama a human can verify | T2; D97-D99; K3, K7 |
| #205 Goal 3 cost on gfx942, default off | T3; D105; K7, K8 |
| #205 Goal 4 verdict and proposals in the overview | T4; D100, D102; K5, K7 |
| decision 1 `ktrace.md`, `recipes.md` moved, `SKILL.md` trimmed | D104; K6 |
| decision 2 probe and panorama | T1, T2; D94, D104 |
| decision 3 snapshots, routing column | D92, D104 |
| decision 4 in situ default, standalone for iteration | D93, D103 |
| decision 5 sitecustomize overlay, one file per rank | D91, D95 |
| decision 6 `ktrace.capture` only | D91, D103, D104 |
| decision 7 kernel trace, ordinal, buffer, overflow | D93-D95 |
| decision 8 Layer or Invocation | D97 |
| decision 9 one ktrace build, build-switch run, stop on failure | T1; D92, D93 |
| decision 10 perturbation and the 5% signal | D95a, D96 |
| decision 11 view, validation, synthetic tests | D98, D99, D107 |
| decision 12 proposal fields | D100, D101 |
| decision 13 overview part | D102 |
| decision 14 diffs are run artifacts | D92, D100 |
| A1 probe in situ | T1; D95, D95a, D96, D101; K7, K10 |
| A2 panorama in situ | T2; D98, D99, D101; K7 |
| A3 trees untouched | D92; K7 |
| A4 cost measured | T3; D105; K7, K8 |
| A5 overview | T4; D102; K5, K7 |
| A6 gate | T7; D107; K1-K5 |
| B1 MoE | T6; D106; K9 |
| B2 FlyDSL-checkout row | T5; D103; K8 |

## Codex and dsh (#252)

[#252](https://github.com/jgong5/atom_profiling_skills/issues/252) lets Codex and DeepSeek Harness (dsh) users run the four skills.
One copy of each skill serves every harness. Developing this repository from
them is out of scope.

**D108. Other harnesses.**

- Install: Codex reads `.claude-plugin/marketplace.json` (D1). dsh has no
  marketplace; its users link `skills/*` into `~/.dsh/skills`. Basis:
  measured with Codex 0.180.0; reference: jgong5/skills `README.md`.
  Rejected: a `.codex-plugin/plugin.json`, a second copy of the version and
  description that Codex generates itself; a dsh bundle, a package tied to
  interfaces dsh still changes; dsh's `customSkillDirs`, which is set per
  profile and replaces any value an earlier layer set.
- Paths: each SKILL.md resolves symlinks in `<skill-dir>`, because
  `../../shared` (D2) simplified through a link names a directory that does
  not exist.
- Sandbox: `shared/conventions.md` (Sandboxed shells) names the commands that
  run outside it, each approved on its own, because a command does not show
  that it reads `/proc` or opens a port. Rejected: detection in the
  scripts, since a container's private PID namespace looks the same.
- Descriptions are at most 500 characters, where dsh cuts them in its
  catalog, and say when to use the skill early. `tests/tools/test_plugin.py`
  checks the length.
