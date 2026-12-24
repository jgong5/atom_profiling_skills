# Prefill computation and supply analysis

These offline commands help investigate a producer that has queued requests but
does not reach a measured reference rate. They read existing recordings and
files. They do not acquire GPUs, start services, change a scheduler, or enable
profiling. Model names, operator versions, GPU group size, shapes and measurement
windows come from the inputs.

Use Python 3.12 for these offline commands. Run the examples from the repository
root with the host view on the module path.

```bash
export PYTHONPATH="$PWD/skills/l1-serving${PYTHONPATH:+:$PYTHONPATH}"
```

## Start with a whole-model reference

Measure the existing complete prefill model with Store and remote KV transfer
isolated. Preserve the producer lifecycle and auxiliary model work used by the
deployment. Record new tokens and elapsed time, the operator stack and topology,
the context and batch shapes, supply conditions, errors and source evidence.
Representative fixed shapes are measured scenarios with limited coverage.
For a targeted fault diagnostic, verify the actual worker instrumentation and
implementation coverage using [Diagnostic coverage](diagnostic-coverage.md).

Compare production using the tokens actually computed after cache reuse. Keep
full prompt tokens, cached tokens, scheduled tokens and executed tokens distinct.
Do not infer operator-only capacity from production forward event duration. Those
events may include communication and contention. The existing `capacity` command
continues to expose its conditional service model. It does not replace this
whole-model measurement.

`python3.12 -m hostview prefill-reference` compares explicit observations with one or
more measured references. An input reference has this structure.

```json
{
  "kind": "whole_prefill_model",
  "name": "representative fixed-context run",
  "semantics": "executed_new_prefill_tokens",
  "model": "the measured model revision",
  "operator_stack": "the recorded ATOM and operator revisions and configuration",
  "gpu_count": 2,
  "topology": {"dp": 2, "tp": 1, "pp": 1},
  "new_tokens": 200000,
  "elapsed_s": 2.0,
  "workload": {
    "context_tokens": 32768,
    "batch_new_tokens": [4096, 8192],
    "supply": "regular, Store isolated"
  },
  "source": {
    "path": "reference-measurement.json",
    "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  }
}
```

These values illustrate the schema and are not performance claims. Optional
`topology`, `hardware`, `precision` and `producer_semantics` metadata can describe additional
comparability conditions. A conflicting value recorded on both sides suppresses
the ratio. Different workload conditions remain visible with a warning. The
ratio can exceed one when the reference does not cover the production workload.

A production observation uses the same fields with `kind` set to
`production_prefill`. Supported token semantics are
`executed_new_prefill_tokens` and `scheduled_new_prefill_tokens`. A comparison
between those two populations reports their difference explicitly.

```bash
python3.12 -m hostview prefill-reference \
  --observation production.json \
  --reference reference.json \
  --output reference-comparison.json \
  --markdown reference-comparison.md
```

The JSON preserves the measurement provenance, errors, identity mismatches,
actual/reference ratio and absolute gap. It never classifies the whole gap as
recoverable Store overhead. Missing data produces an unavailable comparison,
and a valid zero-token observation remains zero. A zero-token reference cannot
establish a comparison. Existing output files are preserved.

## Read production computation from saved counters

The existing metrics command preserves target and complete label identity,
rejects counter resets and missing intervals, and records exact covered
intervals. Select the intended producer target and expected disjoint DP ranks.
Do not add an aggregate counter to its labelled components.

```bash
python3.12 -m hostview metrics-summary RUN \
  --window-from START_EPOCH_SECONDS --window-to END_EPOCH_SECONDS \
  --metric atom:prefill_batch_tokens_sum --json > producer-metrics.json

python3.12 -m hostview prefill-reference \
  --metrics-summary producer-metrics.json \
  --context production-context.json --target prefill \
  --reference reference.json --output metrics-reference-comparison.json
```

The context JSON supplies `model`, `operator_stack`, `gpu_count`, `workload` and
`dp_ranks`, for example `[0, 1]`. Each requested rank must have one unambiguous
complete-label series. Their accepted interval boundaries must match. A known
unlabelled target aggregate can instead be selected explicitly with
`counter_scope` set to `target_aggregate`. Additional labels are retained in the
evidence. The command does not substitute full prompt tokens when computation
counters are missing.

Covered counter intervals may be discontinuous and differ from the requested
window or the client's request population. Their duration is reported without
rounding it to the nominal experiment duration. A production metrics source is
hashed automatically. Counter semantics still depend on the ATOM version that
emitted them and should be checked against that source.

An optional `--client-score score.json` keeps a separate performance target. That
file records `value`, `target`, `metric`, `unit`, `population`, `window` and
`source`. The tool reports the remaining change in that score without translating
the prefill ratio through a hit rate or a different request cohort.

## Follow KV loading through ready admission

### Interpret longer completion waits

When GET becomes faster and unpack synchronization becomes longer, compare the
whole LOAD call and the work overlapping the wait. A completion event on a
forward stream can wait for previously submitted model work. A longer host span
alone cannot establish a slower unpack operator or a throughput bottleneck.

The flow report includes `load_synchronization` when the saved recording has
`cuda.event_sync` spans. It associates a synchronization call with one complete
LOAD call in the same process lifetime and thread, using containment and call
depth. Flagged spans and shared overflow-thread slots remain excluded and
counted. All LOADs in an overlapping same-thread group are conservatively
excluded, including nested calls. The
recorder configuration and runtime are unchanged by this offline analysis.

The report retains both the sum across calls and the union of their intervals
inside the exact analysis window. It intersects that union with recorded
same-process `runner.forward` calls. Summed waits can exceed the window when
threads overlap. Neither the sum nor the union measures lost GPU time. A forward
call contains host work, submissions, communication and waits. Its overlap also
does not establish that the next batch has enough ready requests.

For complete LOAD calls inside the window that recorded thread CPU time, let
`W` be the call's wall duration, `C` its thread CPU duration and `S` the union of
its observed synchronization subintervals. CPU time inside those subintervals is
bounded below by `max(0, C - (W - S))` and above by `min(C, S)`. The JSON reports
the contributing call count and the exclusions. Missing CPU measurements remain
unavailable. These bounds describe observed calls and may include runtime
polling, profiler work and GIL reacquisition.

Keep this evidence separate from a whole-model reference comparison. Real
batches can differ in token count, context distribution, auxiliary output work
and rank balance. Compare those distributions before attributing every remaining
reference gap to loading. A scheduler cost estimate or a rank token ratio does
not replace a whole-model measurement or prove padding waste. Request readiness
and eligibility need their own evidence before changing admission or completion
semantics.

`python3.12 -m hostview prefill-flow` correlates existing LOAD records, scheduler
ready markers, first prefill schedules, native host spans and saved gate metrics.
Its inputs retain node and process identity. A merged DP log can be attributed
using request notes in the matching span files. A process restart or ambiguous
request identity is reported, never silently joined across lifetimes.

Logs with only time-of-day stamps need an explicit recording date and timezone
for absolute timing. One-second timestamps produce interval bounds rather than
invented subsecond dispatch times. Missing dates, missing span records and
unattributable schedules remain visible in coverage results. The command can
still report the parts supported by its available inputs.

For a run with several input files, save a manifest like the following. The
paths and 60-second window are illustrative and must be replaced with the
recording's paths and epoch nanoseconds.

```json
{
  "logs": [
    {"node": "producer-0", "instance": "run-A", "path": "/recording/server.log"}
  ],
  "spans": [
    {"node": "producer-0", "instance": "run-A", "path": "/recording/worker.bin"},
    {"node": "producer-0", "instance": "run-A", "path": "/recording/engine.bin"}
  ],
  "metrics": [
    {"node": "producer-0", "instance": "run-A", "path": "/recording/scrape.jsonl.gz"}
  ],
  "window_ns": [1767225600000000000, 1767225660000000000],
  "log_date": "2026-01-01",
  "log_timezone": "UTC"
}
```

```bash
python3.12 -m hostview prefill-flow --manifest flow-inputs.json \
  --output flow.json --markdown flow.md
```

The flow report has its own schema. It is not accepted as a
`prefill-reference --observation` file. Use the metrics-summary comparison path
above, or construct a documented `production_prefill` observation from counts
whose coverage and token semantics have been verified.

Use one span descriptor per relevant engine and worker process. The optional
`instance` separates deployments that share a node name. A known `dp_rank` may
be supplied on a span descriptor. Recorded process lifetimes still determine
whether requests can be joined. For a quick log-only inspection, use
`--log producer-0=/recording/server.log` with `--log-date` and
`--log-timezone`. Missing spans and metrics remain explicit in that report.

Metrics recordings may contain scrapes of remote targets. Their descriptor's
`node` names the recording source. The saved target and recorded node remain
separate fields, and the analyzer does not infer an execution host from the
recording location.

Worker counts are read from startup declarations when available. Optional
`worker_counts` entries can supply `node`, `dp_rank` and `workers`, with `pid`
or `process_instance` when necessary to disambiguate. Without a worker count,
the analyzer still reports observed active-thread intervals and their union.
It leaves the occupancy denominator unknown.

Log descriptors can record `sampling`, `complete_capture` and `coverage_ns`
when those facts are independently established. A matching file digest proves
the identity of the input. It does not prove full sampling or complete capture.
Unknown coverage permits observed counts and timing evidence, while keeping a
whole-window computation rate unavailable.

The analysis separates these observations.

| Observation | What it establishes | Interpretation boundary |
|---|---|---|
| LOAD service and GET duration | Time recorded inside the loader call | Includes host and completion waits |
| LOAD terminal to ready marker | Completion publication interval | Marker precision and process identity apply |
| Ready marker to first schedule | Post-load admission delay bounds | Does not establish the unique scheduler gate |
| Worker interval union and overlap | Concurrent host calls, with observed worker count | Does not measure DMA or GPU utilization |
| DP-labelled gate deltas | Constraints hit by that engine in the sampled interval | Cannot assign every delta to an individual request |
| Scheduled new-token counts | Dispatch composition and supply over its selected window | Can differ from executed-token counters |

Gate time can overlap other gates and normal model computation. Do not add it to
LOAD service time or report it as GPU idle time. A batch below its configured
token limit can be constrained by cost balance, chunk alignment, checkpoint
rules, queue eligibility or supply. The unused nominal token count alone does
not identify wasted compute capacity.

## Iterate with evidence

Before a change, save the reference, prediction, fixed configuration and readings
that would support or contradict its mechanism. Afterward, compare computation
rate, LOAD/GET service, post-ready delays, gate counters, batch composition,
errors and the separate client score over explicit populations and windows.

An improved GET duration with unchanged computation supply calls for further
scheduler and rank-balance analysis. A better client score can also reflect a
different request mix or reuse rate. Neither pattern is automatically attributed
to the code change. Keep unresolved causes in the report and use the next
measurement to distinguish them.

Use the same analysis for another model by supplying its own measured complete
prefill reference and checking the new-token counter definition at its recorded
operator revision. Keep a model revision and operator configuration in
`model` and `operator_stack`. Preserve the GPU group, DP/TP/PP/EP topology, hardware, precision,
auxiliary work and workload metadata. A reference for a different model or
operator stack cannot establish the new deployment's comparison.

`prefill-reference` accepts the documented measurement schema. `prefill-flow`
currently reads ATOM log, span and metric formats. An additional serving runtime
needs an input adapter with verified counter and event semantics.

Each experiment report should retain the following quantities and evidence.

| Item | Required meaning |
|---|---|
| Reference | Measured complete prefill new tokens/s for the recorded shapes and GPU group |
| Prediction | Expected rate or client score and range saved before the run, with its mechanism and source |
| Production | Actual new-token count over its accepted counter intervals or fully covered schedule window |
| Difference | Production/reference, the absolute difference and the prediction error in matching units |
| Client score | Separate request population, input/output composition, GPU denominator and target |
| Explanation | Measured time, occupied resources and data volume that support each proposed limitation |
| Unresolved causes | Missing measurements, confounders and an observation that could refute each hypothesis |

Mark direct measurements as M, quantities derived from them as D, and estimates
as E. Queueing with a low production/reference ratio motivates supply and
scheduling investigation. The ratio alone does not identify a cause. A cause
needs independent support, such as a source-level mechanism and a matching
measurement or a controlled change. Do not fill an unexplained difference with
a residual labelled as Store overhead.

The commands compute supported observations and comparisons. The experiment's
prediction and causal assessment remain explicit analyst inputs. JSON preserves
the detailed evidence and missing-data states. Markdown gives a concise summary.

This workflow does not require a new kernel profile for every optimization.
Missing causal evidence should be named precisely so a later measurement can
target that question with its collection cost recorded.

## Follow an internal request from arrival to first output

The `request_lifecycle` section reads `req.arrive`, every `req.admit` and
`d.first` from each engine lifetime. In a prefill engine, `d.first` marks its
internal first output. Client first content remains a separate measurement.
The reader preserves each note's `a`, `b`, kind, thread slot and source index.
Requests are keyed by recording node, service instance, engine lifetime and
numeric request ID. Worker LOADs require a unique same-scope parent PID and
compatible DP identity. Reused PIDs are reported as ambiguous across captured
lifetimes. Time proximity never resolves an identity ambiguity.

The existing command and schema remain valid. The new section contains
`all_observed`, `first_output_selected`, `single_load_completion_selected` and
`interval_occupancy`. The two selected populations use half-open window
boundaries and their stated endpoints. Mean durations and P95 use the same
nearest-rank convention as existing flow statistics. Per-request records retain
all admissions, contradictory or missing notes and LOAD spans. `--summary-only`
omits these records while retaining counts, distributions and exclusions.

To establish the absence of a recorded KV LOAD, declare the number of model
worker processes belonging to each engine from the deployment topology. This
count concerns processes, independently of the number of LOAD executor threads.
The engine span descriptor can include the following field.

```json
{
  "node": "producer-0",
  "instance": "run-A",
  "path": "/recording/engine.bin",
  "expected_worker_processes": 1
}
```

The supplied workers must match that count, record the `store.load` target and
cover the request's arrival-to-first-output interval without decoder loss or
missing request arguments. Otherwise an absent LOAD is `unknown`. A complete
capture with no observed KV LOAD can still contain state-only restoration.
Observed LOADs remain visible when capture is incomplete, while their request
remains excluded from single-LOAD stages because unobserved LOADs are possible. Multiple LOADs,
flagged spans and shared-thread-slot spans do not enter the single-LOAD stage
statistics. Missing or contradictory lifecycle notes also stay outside stage
statistics, with their reasons counted and retained.

Arrival to admission includes scheduler work and preceding waits. The admission
note does not identify the first forward dispatch or isolate a particular cost
policy. The stages after a KV LOAD can include joint state completion, terminal
propagation and scheduling. Their sum cannot identify each component without
additional endpoints. The occupancy section clips every eligible observed
interval to the exact window, including requests whose endpoints fall outside
it, and divides accumulated request-seconds by window seconds. It reports the
contributing interval count for each stage.
Stages with no eligible interval remain unavailable with null duration and
occupancy. A known interval with no overlap with the window contributes a measured zero.

The external identity summary diagnoses missing payloads, the tracepoint
`key(None)` sentinel and repeated arrival fingerprints. Unique fingerprints are
candidates for an independent bridge. The tool never equates them with client
UUIDs or subtracts independent client and internal cohorts.

### Associate native state transfers from saved traces

When investigating a state-loading path, begin with the profiled worker thread
registry. Establish a unique state-load thread inside one process lifetime and
verify thread overflow, TID reuse and capture boundaries. Select native READ
records through their recorded submission/context TID. Request bytes and sizes
can corroborate this classification but cannot supply request identity.

Join native and relay records through an exact process lifetime and task ID.
If a relay record supplies a requester identity and RPC sequence, join only the
copy round identified by that pair. A selected maximum RPC sequence identifies
one round. It does not establish the slowest round, every round, or a Python
request. Keep missing copy records and duplicate identities visible. No client
UUID or KV request association follows from time proximity.

Read the actual tracing configuration together with the saved startup log.
Slow thresholds and periodic sampling bound the observed population. Statistics
from those records describe that traced population. Summed phases across
concurrent rounds can exceed the native task's wall duration. A copy drain can
include producer-event dependencies and data movement. Its meaning requires
source evidence from the recorded runtime version. A controlled comparison is
needed to quantify the benefit of changing a readiness contract. This method
uses existing host traces and introduces no kernel collection.

### Retain LOAD terminal observations

When a runtime emits the optional state, joint and engine LOAD terminal notes,
the flow report retains them in each process's `load_terminal_notes`. The process
record supplies its lifetime, parent and DP identity. Each note preserves its
request ID, generation, timestamp and original payload. Unknown generation is
represented by `-1`. Unsupported identities appear separately in
`note_diagnostics` and never create a request ID.

State success means the codec reported success. GPU scatter can still be queued
at that point. Joint completion describes the worker's combined terminal state.
Engine completion marks an accepted notification after its generation check.
These observations do not independently establish ready-queue insertion or GPU
execution. A legacy bare identity cannot prove an exact request generation.

Terminal-only engine identities can add incomplete chains to `all_observed`.
An internal first-output note can place such a chain in the first-output
population even when earlier endpoints are missing. Its incomplete status
remains visible, and invalid stages contribute neither duration samples nor
occupancy. The reader does not infer missing endpoints from nearby timestamps.

The exporter retains these notes without adding automatic request-flow links
across generations or processes. Associating terminal stages requires verified
process relationships, a compatible request generation and explicit capture
coverage. The terminal observations remain available in summary mode.
