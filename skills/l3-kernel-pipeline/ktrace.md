# KTRACE in L3

FlyDSL's in-kernel wave tracing, for any FlyDSL kernel ATOM runs: ATOM's
own, aiter's `aiter/ops/flydsl/` and the FlyDSL checkout's `kernels/`.
`SKILL.md` (KTRACE) says when to use it and which mode; this file says how.
The API is the `flydsl/expr/ktrace.py` of the build in use, and its guide
`docs/ktrace_guide.md` in that FlyDSL checkout: read both before annotating,
since names and signatures change between versions. Every step here edits
only copies under `<run_dir>`; the aiter, ATOM and FlyDSL trees stay as
they are.

## How it records

An annotation (`ktrace.mark`, `ktrace.range`, ...) compiles to an
`s_memrealtime` read and a record store, per wave: the payload comes from
the first active lane. Records stay in a device buffer that
`ktrace.capture(...)` clears on entry and reads on exit; only kernels
compiled inside the capture are instrumented, and a launch that recorded
nothing does not appear. One process traces one device, so every TP rank
writes its own file; ranks are compared by duration, never aligned in time.
Times are nanoseconds from the earliest record of the file.

L3 never edits a launcher to enter the capture. `<skill-dir>/ktrace_overlay/`
holds a `sitecustomize.py`: first on a command's `PYTHONPATH` with
`FLYDSL_KTRACE_DUMP_DIR` set, it enters `ktrace.capture("ktrace_<pid>")` in
every Python process at start-up and, at exit, writes
`ktrace_<pid>.json.gz` (pid, device, flydsl path and version, name table,
launches, raw records) and FlyDSL's own `ktrace_<pid>_ktrace.pftrace.gz`
into that directory, or `ktrace_<pid>.error` with the exception. FlyDSL's
`FLYDSL_KTRACE_BLOCKS` and `FLYDSL_KTRACE_BUFFER_BYTES` govern it. It
chains to any other `sitecustomize` on the path.

## Modes

- **Probe**, the agent's choice and never required. Use it when the verdict
  hinges on how time splits between phases, on wave or role imbalance
  (fused, persistent or producer/consumer kernels), or when ATT's
  perturbation is out of band. 3-8 coarse ranges, then 1-2 refined ranges
  inside the phase that dominates; block 0 only (`FLYDSL_KTRACE_BLOCKS=0,0,0`).
  Not using it needs no justification.
- **Panorama**, only when the user asks; never escalate to it. Every
  functional phase of the kernel, each classed, with payloads for tile,
  iteration or layer; every block of the step's launches, or every block of
  XCD 0 when the buffer cannot hold them all (Buffer and coverage),
  disclosed in `pipeline.ktrace.coverage`. It adds the view (Panorama view)
  and the proposal fields (Proposals).

KTRACE and ATT never share a run: a KTRACE run is its own L3 run directory.

## Annotating

**Phase table first.** Before editing, list every phase you will annotate:
`name`, the original source line and the annotated one, function or role,
`class`, `payload`, and what the interval cannot show. Names are
`function.phase[.role]` (`argmax.fold.reduce`, `moe.stage1.consumer.wait`),
one name per source location reused across iterations; numeric identity
(row, tile, iteration, layer) goes in the payload, a value uniform across
the wave. `class` is one of:

| Class | Covers | The interval is not |
|---|---|---|
| `compute` | MFMA, vector or SFU arithmetic | exclusive ALU busy time; it holds waits too |
| `memory` | issuing loads or stores, LDS code | data completion time |
| `wait` | a dependency or resource wait the program already has | a wait you added |
| `sync` | barriers, cross-lane or LDS reductions and exchanges | free of the slowest wave's work |
| `mixed` | loads, arithmetic and stores interleaved too closely to split | separable |
| `control` | address calculation, scalar control, task acquisition | idle |

**API.**

| Call | Records | Use for |
|---|---|---|
| `mark(name, payload=None)` | one instant | reaching a location, an iteration boundary |
| `with range(name, payload=None):` | begin and end, nested | a phase with a lexical scope |
| `range_push` / `range_pop()` | the same, LIFO | nesting not shaped as a `with` |
| `tok = range_start(name, payload=None)` / `range_stop(tok)` | begin and end by token, may overlap | a phase spanning loop iterations or code blocks |
| `inactive_token(name)` | nothing | a token's value before a path that may never start it |

```python
from flydsl.expr import ktrace

with ktrace.range("layernorm.load_sum"):
    for tile_i in range_constexpr(NUM_VEC_ITERS):
        ...
with ktrace.range("layernorm.block_reduce"):
    ...
ktrace.mark("layernorm.store", row)
```

**Rules.**

- Each wave records at most 255 events per launch: a range costs two, a
  mark one, counted over every loop trip the wave takes and over both sides
  of a lane-divergent branch. Keep ranges out of loops; around a loop, one
  range plus first, middle and last marks. Aim for 64 or fewer on a first
  pass.
- Add no wait, barrier or reordering to make a phase look pure, and no
  condition on `block_idx` or lanes: the trace must time the original
  control flow. A `memory` range surrounds only the code that issues
  requests; a token range up to data ready only where the program already
  waits for it.
- Annotate the role branches a producer/consumer or specialised kernel
  already has (`*.producer.load_issue`, `*.consumer.compute`); wave 0 may
  run one role only.
- Start and stop a range on uniform control flow within one wave; a range
  never spans launches. Close every range on every path, early returns
  included, or it shows as `(unclosed)`.

## Snapshots

For each tree that defines a kernel you annotate (aiter, ATOM or FlyDSL),
take the tree the server imports: the entry of `<h>.server_env`'s
`PYTHONPATH` that holds the package, else
`python3 -c "import <pkg>; print(<pkg>.__file__)"` under that `PYTHONPATH`,
then `git -C <dir> rev-parse --show-toplevel`. Snapshot it only when
`git -C <tree> status --porcelain --untracked-files=no` prints nothing;
otherwise ask the user. Extract it twice:

```
mkdir -p <run_dir>/inputs/src/<tree> <run_dir>/inputs/src_annotated/<tree>
git -C <path> archive HEAD | tar -x -C <run_dir>/inputs/src/<tree>
git -C <path> archive HEAD | tar -x -C <run_dir>/inputs/src_annotated/<tree>
```

`<tree>` is `aiter`, `atom` or `flydsl`. Annotate only `inputs/src_annotated/`.
For aiter, copy the tree's built modules, `cp <path>/aiter/jit/*.so
<run_dir>/inputs/aiter_jit/`, and set `AITER_JIT_DIR=<run_dir>/inputs/aiter_jit`
on every run, so neither extract builds into a shared tree. After the
annotations, `diff -ruN -x __pycache__ inputs/src/<tree>
inputs/src_annotated/<tree> > artifacts/ktrace/<tree>.diff`; it stays in the
run directory. `-x __pycache__` drops the `.pyc` files the runs write there.

`pipeline.ktrace.trees` lists every aiter, ATOM and FlyDSL tree the runs
import, the server's flydsl and the ktrace build included, as `{package,
path, head, status_before, status_after}`: `git -C <path> rev-parse HEAD`
and `git -C <path> status --porcelain` before the first run and after the
last. A package outside any git tree gets `head` null. The two statuses
must be equal.

## The runs

`<P>` is `PYTHONPATH` in `artifacts/l3.env` (`SKILL.md`, In-situ venue,
steps 2-4: GPUs, environment, `<one_step>`), with every `FLYDSL_KTRACE_*`
dropped from that file. `<src>` and `<ann>` are the roots of the
`inputs/src/` and `inputs/src_annotated/` extracts, `:`-joined. Commands
run from `<run_dir>` unless they name another directory.

**The ktrace build.** `env -i $(cat artifacts/l3.env) python3 -c "import
flydsl.expr.ktrace"`: when it succeeds, the server's flydsl is the ktrace
build, `<B>` is empty and run S is run O. When it fails, ask the user for a
ktrace-capable build (a FlyDSL checkout's `build-fly/python_packages`)
and whether to switch; `<B>` is that directory followed by `:`. Without the user's yes, stop
and report.

| Run | `PYTHONPATH` after `--` | Purpose |
|---|---|---|
| S | `<src>:<P>` | only when `<B>` is not empty: the original source on the server's flydsl |
| O | `<src>:<B><P>` | the baseline: correctness, perturbation, buffer size, L2 consistency |
| A | `<ann>:<B><P>` | the annotations' cost with tracing off |
| T | `<skill-dir>/ktrace_overlay:<ann>:<B><P>` | the trace |

Each run starts in its own directory `artifacts/rocprof_<run>/`, in its own
process group, killed (`kill -- -<pgid>`) past 900 s:

```
setsid env -i $(cat <run_dir>/artifacts/l3.env) ATOM_SHUTDOWN_TIMEOUT_S=600 HIP_VISIBLE_DEVICES=<g0,...> \
  rocprofv3 --kernel-trace -d . -o run_%pid% -- \
  env PYTHONPATH=<run's path> [AITER_JIT_DIR=<run_dir>/inputs/aiter_jit] [T's variables] \
  <one_step> --temperature 0 --tokens-out <run_dir>/artifacts/tokens_<run>.json
```

T's variables are `FLYDSL_KTRACE_DUMP_DIR=<run_dir>/artifacts/ktrace/raw`,
`FLYDSL_KTRACE_BUFFER_BYTES=<bytes>` and, except for a panorama on every
block, `FLYDSL_KTRACE_BLOCKS` (`0,0,0` or `xcc:0`). The overlay goes after
`--` so rocprofv3's own Python never loads it. A killed run stops the
KTRACE run; findings name its log.

Order: S (when needed), O, size the buffer from O, annotate, A, T. When
the original kernel fails on the ktrace build (run O), stop and report: the
kernel is never adapted. When a traced kernel does not dispatch at
temperature 0, drop `--temperature 0` from every run and record `not
comparable`.

**Correctness.** Every run's `tokens_<run>.json` equals O's. On a mismatch
run O once more (`tokens_O2.json`): when O disagrees with itself the result
is `not comparable`; when O agrees with itself and S, A or T differs, stop
and report which. `pipeline.ktrace.correctness` is `{result, compared}`,
`result` one of `equal`, `not comparable`, and in the standalone venue
`passed`; `compared` names the token files or the test.

## Buffer and coverage

Only a recorded block's waves claim buffer room: 8 KiB per wave (256
record slots of 32 bytes). Count, from O's db for rank 0 (the one whose
`kernels.agent_type_index` is `g0`), every launch of every annotated kernel,
warmup included, since the capture keeps everything from process start.
`<X>` is the device's XCD count, `num_xcc` in its
`/sys/class/kfd/kfd/topology/nodes/<n>/properties` (4 on MI308X);
under `xcc:0` FlyDSL records every `<X>`-th block.

```sql
WITH l AS (SELECT name,
  ((grid_x + workgroup_x - 1) / workgroup_x) * ((grid_y + workgroup_y - 1) / workgroup_y)
    * ((grid_z + workgroup_z - 1) / workgroup_z) AS wg,
  (workgroup_x * workgroup_y * workgroup_z + 63) / 64 AS wpb
  FROM kernels WHERE agent_type_index = <g0> AND name IN (<annotated names>))
SELECT name, COUNT(*) AS launches, SUM(wpb) AS probe, SUM(wg * wpb) AS every_block,
  SUM((wg + <X> - 1) / <X> * wpb) AS xcc0
FROM l GROUP BY name;
```

`FLYDSL_KTRACE_BUFFER_BYTES` = 8192 x the mode's column summed over the
names x 1.25, at least 64 MiB, at most 2 GiB (FlyDSL refuses more). A
panorama starts with `every_block` and falls back to `xcc0` with
`FLYDSL_KTRACE_BLOCKS=xcc:0` when that passes 2 GiB. When the mode's
narrowest column, probe's or `xcc0`, still passes 2 GiB, stop before A and
report the bytes needed with each kernel's launches and waves, so the user
can trace fewer kernels per run or take probe.

After T, a `ktrace_<pid>.error` in `artifacts/ktrace/raw/` decides:

- `trace overflowed`, or `trace truncated` naming
  `FLYDSL_KTRACE_BUFFER_BYTES>=<n>` (a partition out of room): rerun T at
  that size when it is at most 2 GiB, else at the next filter, else stop as
  above.
- `trace truncated` naming no size (a wave past its event budget): coarser
  annotation, then A and T again. A larger buffer does not help.
- A launch count `l3_att_summary.py ktrace` cannot match: rerun T with a
  larger buffer or fewer blocks. A partial trace is never used.

A rerun first empties its `artifacts/rocprof_<run>/` and, for T,
`artifacts/ktrace/raw/`: the step selection stops on an old `.error`, on
two dumps for one rank, or on two rocpd dbs for rank 0's GPU.

`pipeline.ktrace.blocks` is the `FLYDSL_KTRACE_BLOCKS` T ran with (`all`
when unset), `buffer_bytes` its size, and `coverage` the recorded and total
blocks per kernel that the step selection reads back from the records.

## Step selection and perturbation

The kernels traced need not be the handoff's. For each, its L2 per-call
time, at every (grid, block) it ran:

```
python3 <repo>/skills/l2-forward-step/l2_steps.py <l2>/<each ranks[].trace> \
  --breakdown <breakdown.rank> --kind <the handoff label's kind> \
  --kernel '<name>' [--kernel '<name>' ...] > artifacts/l2_named.json
```

Then, after T:

```
python3 <skill-dir>/l3_att_summary.py ktrace <run_dir> --kernel '<name>' [--kernel '<name>' ...] \
  --step-regime '<h.step_regime>' --l2-named artifacts/l2_named.json --model <model dir> \
  --out artifacts/l3_ktrace.json
```

`--kernel` names every annotated kernel as rocpd's `kernels.name` shows it.
It pairs each traced process's KTRACE launches with its db's dispatches by
start, k-th with k-th, keeps the step's (`SKILL.md`, In-situ venue, step 4), and
writes per traced rank `artifacts/ktrace/rank<r>.pftrace.gz` (the step's
native trace), `rank<r>_summary.json` and `rank<r>.records.json.gz`. Its
output holds `pipeline.ktrace` (`build`, `kernels`, `group`, `coverage`,
`ranks`), `pipeline.ktrace_summary`, `run.perturbation` and
`run.consistency`; copy them into the findings block. Unequal counts stop
it, naming both.

- `group` is `layer` when every annotated kernel's step launch count equals
  the model's `num_hidden_layers`, one per layer in order, else
  `invocation`; group k holds the k-th step launch of each kernel.
- `run.perturbation` holds each run's median dispatch time per kernel in the
  step on the traced rank and `step_ms`, and per kernel and summed over one
  call: `build_switch_ratio` O/S, `traced_ratio` T/O, `annotated_ratio`
  A/O. `over_signal` is true when a `traced_ratio` passes 1.05: findings
  then say the phase shares cannot rank hotspots. 5% is a signal, not a
  gate: coarsen and rerun, or base conclusions on O.
- `run.consistency` holds, per kernel, O's median at the grid and block
  holding most of the step's time against L2's group there, band
  0.5x-2x; outside it, or with no L2 group, the verdict is unconfirmed.

## Panorama view

Per traced rank:

```
python3 <skill-dir>/l3_ktrace_view.py artifacts/ktrace/rank<r>.records.json.gz \
  --out artifacts/ktrace/rank<r>_view.pftrace.gz
python3 <skill-dir>/l3_ktrace_view.py --validate artifacts/ktrace/rank<r>_view.pftrace.gz
```

The view regroups the rank's native trace as Root / `Rank r` / `<model>
Layer k` or `Invocation k` / `<kernel>` / `Block x` or `Block(x,y,z)` /
`WaveNN` / `StackedRanges`, with a `Stage Breakdown` under each group: one
derived slice per phase from its earliest complete range's start to its
latest end. Envelopes overlap and include gaps; never sum them. It writes
`rank<r>_view.map.json` beside it (hardware location and dispatch ids per
wave track) and keeps the native trace. `--validate` exits 1 with one line
per failure; fix the cause, never ship a view that fails. Set
`ranks[].view` to the view's path.

## Reading the outputs

- **`rank<r>_summary.json`**, what an agent reads: `waves` traced,
  `records`, and per phase `count` (ranges closed or marks recorded, one
  per wave for a phase outside loops) and `total_ns`; `total_ns / count` is
  the mean per occurrence. Summed over waves it is not kernel time.
- **Launches**: `rank<r>.records.json.gz`'s `launches` list the step's
  launches (queue, dispatch, kernel, ordinal); the matching entries of the
  dump's `launches` in `artifacts/ktrace/raw/ktrace_<pid>.json.gz` carry
  each launch's phase statistics. Compare waves of one role and workload.
- **`rank<r>.pftrace.gz`**, FlyDSL's gzipped Perfetto protobuf, for humans:
  open it in Perfetto UI (<https://ui.perfetto.dev>). Tracks nest rank,
  launch, CU (`XCD/SE/SH/CU`), `WG(x, y, z)`, `WaveN`; each wave starts with
  a `Wave Span` slice, the first to last recorded event, and its ranges nest
  inside; token ranges may sit on `ranges N` child tracks; a range still
  open at the wave's last event is labelled `(unclosed)`. The raw
  `ktrace_<pid>_ktrace.pftrace.gz` holds every launch, warmup included.
- **Caveats.** Timestamps tick at 100 MHz, about 40 ns resolvable, so a
  short phase can show as zero. Loads are issued without waiting: a phase
  that only issues loads looks short, and the phase holding their first use
  carries the memory wait. Reading the clock can drain outstanding LDS and
  scalar traffic, and the compiler may move work across an annotation.
  Trust phase times only as far as `traced_ratio` allows.

## Standalone venue

For fast iteration and A/B of a proposal; acceptance is in situ. Route the
kernel (`SKILL.md`, Routing table) and snapshot its tree as above. For the
FlyDSL-checkout row the tree is the user's checkout, or the root of an
importable `flydsl` in `<checkout>/build-fly/python_packages`; `<B>` is
that directory once `PYTHONPATH=<B> python3 -c "import flydsl.expr.ktrace"`
passes, else ask for a checkout with a ktrace build.

Run the routed test (`python3 -m pytest <test>::<case> -p no:cacheprovider`,
or its script) on one idle GPU from each extract's root: O from
`inputs/src/<tree>`, A and T from `inputs/src_annotated/<tree>`, each under
`rocprofv3 --kernel-trace -d <run_dir>/artifacts/rocprof_<run> -o run_%pid%
--`, with the in-situ table's `PYTHONPATH`, `<P>` the handoff's `server_env`
`PYTHONPATH` (empty for the FlyDSL-checkout row), and T with the overlay
and its variables, the buffer sized from O as above. Pass the case and
shape matching the handoff (`-k`, or a variable the test reads such as
`ROCDSL_LAYERNORM_SHAPES=64,8192,bf16`). Then `l3_att_summary.py ktrace
<run_dir> --kernel ...` without `--step-regime` and `--model`: it keeps
every launch, and the perturbation covers them all with `step_ms` null.
`run.consistency` is null without a handoff; with one, pass `--l2-named`
built as in situ. Correctness is the test's own pass in each run. Venue
`standalone`; `run.command` is T's command line.

## Findings

On top of `SKILL.md`'s block, a KTRACE run sets:

- `pipeline.ktrace`: the step selection's object plus `mode` (`probe` or
  `panorama`), `trees`, `phases` (`[{name, class, source, payload}]`, the
  phase table; `source` as `<file>:<line>` in the original), `blocks`,
  `buffer_bytes`, `correctness`, and each rank's `view` (null in probe).
- `pipeline.ktrace_summary`, `run.perturbation`, `run.consistency`
  from the step selection.
- `run.tool_flags`: every run's command, the ktrace build, `<X>`.
- `verdict` on the phases, the ratios and their limits; `evidence` names the
  phase, rank, launch ordinal, block and wave, payload and source line.
- `directions`: `{text, confidence}`, and in panorama every proposal field
  below.
- `viewers`: each rank's native trace and view, Perfetto UI.

Then `python3 <repo>/tools/accept.py l3 <run_dir>`, and check the trees'
statuses are unchanged. The overview renders the KTRACE part from these
fields.

## Proposals

Report observed facts and coverage before hypotheses. Give 1-3 proposals
grounded in the source and the trace, ranked by evidence, the work they
can affect, cost and risk; name the first and why. When the evidence does
not support one, say `insufficient evidence` and the measurement that
would decide. Each `directions` entry carries:

| Field | Holds |
|---|---|
| `location` | file, function and line; the phase or mark; the shapes or roles affected; the finding behind it |
| `change` | the loop, indexing, reuse, reduction, tile parameter or schedule to change; a sketch or diff when useful |
| `mechanism` | how it could cut repeated work, traffic, a dependency chain, cross-wave communication or tail work |
| `prerequisites` | whether the code already does it; shape, alignment, dtype, GPU, synchronisation and register or LDS limits that must hold, and how to settle unknowns |
| `risks` | development cost; register, LDS or spill pressure; occupancy; precision, bounds, aliasing; other shapes regressing |
| `experiment` | baseline and candidate on the same workload, one factor changed, target and boundary shapes, phases to trace again |
| `accept_reject` | accept only on the original reference and tolerances and a full-kernel gain beyond measured noise, untraced; reject when only a range shrinks or another shape regresses |
| `status` | the bare word `proposed`, `implemented` or `validated`; results or what is missing go in `experiment` or `text` |

Promise no speedup percentage: phase shares from an instrumented trace do
not predict end-to-end gains. A proposal implemented as an A/B runs in the
standalone venue, original and candidate untraced, then traced again.

## Troubleshooting

| Symptom | Check first |
|---|---|
| no `ktrace_<pid>.json.gz` for a rank | a `ktrace_<pid>.error` beside it? did the kernel launch in that process? was an executed block selected? |
| the overlay printed `FLYDSL_KTRACE_DUMP_DIR is not set` | T's variables went before `--` or were dropped |
| `compiled to bound its stores at ... slots` | one `FLYDSL_KTRACE_BUFFER_BYTES` per process, or rerun with `FLYDSL_RUNTIME_ENABLE_CACHE=0` |
| an extra launch | warmup recorded (the step selection drops it), or a default `flyc.compile` that also launches |
| a range is `(unclosed)` | paired paths, early returns, loop counts; draw no conclusion from its duration |
| overflow or truncation | Buffer and coverage |
| a payload does not match every thread | it comes from one active lane; use a wave-uniform identity |
| a large gap between two kernels | first-use runtime work, host submission, unannotated work; the gap alone proves no bottleneck |
| a tiny range is zero or noisy | timestamp resolution, scheduling across the annotation; take a coarser real interval |
| tokens differ between runs | Correctness, above |
