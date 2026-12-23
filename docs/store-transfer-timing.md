# Analyze Store transfer publication timing

`hostview.transfer_timing` is an offline reader for the frozen
`[STORE-TRANSFER-TRACE]` schema version 1 from native commit
`3cc20597706c08412fdc585b241eb31b5a4bd86f`. It uses local captured logs and writes
JSON evidence plus a Markdown timing overview. It performs no remote actions,
changes no recorder or existing hostview command, and needs no GPU.

The expected producer header SHA-256 is
`f3b096a88b7508c146127247ebb35e5a4070f0bdea05c44899176ed0d25bbae0`.
This identifies the implemented schema. It does not attest to the binary that
produced an arbitrary input log.

## Run the analyzer

Run from the sysprof repository with Python 3.11 or later.

```bash
PYTHONPATH=skills/l1-serving:skills/l1-serving/runtime:shared \
python3 -m hostview.transfer_timing \
  --log 'node-p/container-a=/capture/server-p.log' \
  --log 'node-d/container-b=/capture/server-d.log.gz' \
  --output /analysis/store-transfers
```

`--log NODE=PATH` is repeatable. The label identifies the host and PID namespace.
Use separate labels for containers with separate PID namespaces. Supply logs from
one run. When comparing separate runs, keep their inputs separate or explicitly
include the run in each label. The schema has no process start identifier, so PID
reuse or restart cannot be inferred reliably. Conflicting reused task identities
are quarantined when detectable.

The output directory receives `transfer_timing.json` and `transfer_timing.md`.
Inputs and analyzer source are hashed. Plain logs and `.gz` files are supported.
Every observation retains its path, physical LF line, CR-separated part and record
number. Damaged gzip input preserves the readable prefix and reports the read
error. A readable file alone does not establish that a capture is complete.

## Identity and schema validation

A record is identified by explicit NODE, PID, task ID and event. Repeated identical
records share one evidence row with all observed locations. Conflicting payloads
under the same identity are all retained and excluded from timing distributions.
The producer emits at most one event per task. A task that has both
`submission_failed` and `result_published` is therefore also quarantined.

Malformed records with an identifiable NODE/PID/task also quarantine other rows
for that task. This prevents a structurally invalid copy from being silently
ignored during duplicate resolution. Other malformed records remain explicit
parse errors. Duplicate JSON members and nonfinite numeric constants are rejected.

The parser accepts exactly the frozen fields and enumerations. It checks integer
ranges, boolean types, nullable fields, endpoint aggregates, publication fields
and timestamp consistency. Unknown schema fields and versions are reported as
unsupported. It does not interpret, retain or export raw keys or unsupported
payload fields. Raw log lines are not copied into the report.

## What the evidence means

| Evidence | Interpretation |
| --- | --- |
| `op`, `path` | Recorded READ/WRITE and Store-selected LOCAL_MEMCPY, TRANSFER_ENGINE, DEVICE_RELAY, SPLIT or UNKNOWN |
| `transfers` | Recorded source and destination endpoint directions, requested bytes and slice counts |
| READ direction | Remote replica endpoint is the source and the submitting endpoint is the destination |
| WRITE direction | Submitting endpoint is the source and the replica endpoint is the destination |
| `api`, `api_call_id` | Producer's explicit enclosing API identity, interpreted together with NODE and PID |
| `batch_put_id`, `parent_batch_put_id`, `te_batch_id` | Preserved identifiers in their own domains, without automatic cross-domain joins |
| `parent_task_id` | Explicit parent link within the same NODE and PID |
| `relay_fallback` | Recorded relay task entered its TE fallback closure |
| `logical_result` | Operation result derived from the recorded event and error code, with missing results retained as unknown |
| `backend_terminal` | Preserved true/false observation or unknown for null |

Endpoint equality uses the complete string. A shared IP or host is insufficient
to infer in-process memcpy. The analyzer preserves the producer's selected path
and does not choose one based on endpoint shape. TRANSFER_ENGINE does not reveal
its underlying HIP/fabric/TCP transport, GPU stream or event.
`transfer_engine_protocol` stays null in the analysis. The native schema does
not record the final protocol selection. A configured `protocol=hip` cannot fill
that gap because Transfer Engine can choose using target segment metadata.
Endpoint identity can support a separate metadata correlation.

Parent relationships are listed independently of timing. An observed SPLIT
parent establishes a split child. An observed DEVICE_RELAY parent with its
fallback flag and a TRANSFER_ENGINE child establishes a relay fallback child.
Other declared links remain general parent/child relationships. Missing parents
are marked unobserved. Ambiguous parent identities remain ambiguous. Missing
records can result from threshold filtering, capture boundaries or process exit.
They do not establish a leaf, an orphan error or a completion rate. Cyclic parent
links are quality errors.

## Timing population and limits

Only `result_published` rows with valid schema, unambiguous identities,
`metadata_valid=true`, `clock_valid=true`, consistent timestamps and no semantic
quality issue enter timing distributions. The recorded result publication time
must equal event time, and timestamps must be positive and nondecreasing. A
producer-invalid clock remains excluded even when the numeric values appear
ordered. Submission failures have no published-result duration.

Durations use integer nanoseconds from one record's own CLOCK_MONOTONIC values.
Hosts are not aligned or chronologically ordered against each other. Quantiles
use the nearest-rank method. Distributions are separated by NODE, PID, operation,
Store path, declared-parent presence, logical result, backend state, timeout and
fallback flags. JSON retains endpoint details and provenance for individual rows.
There is no combined parent-and-child duration sum.

The producer filters fast successful records using its configured threshold,
while errors and timeouts bypass that threshold. The schema does not record the
actual runtime threshold. The default producer threshold is 100 ms, but this
analyzer does not assume that a supplied capture used the default. Observed
samples do not form an unbiased workload population. The analyzer cannot infer
unobserved task counts, successful-request counts, completion rates or a formal
benchmark window.

SPLIT aggregates and relay parents overlap their children in both payload and
time. Adding them double-counts work. Requested bytes do not establish successful
traffic. The analyzer computes no bandwidth, throughput or performance score.

Store result publication does not establish DMA completion, callback quiescence,
safe buffer reuse or enclosing request completion. `backend_terminal=null` remains
unknown. Even true does not prove callback cleanup or buffer safety. A timeout
can publish a failure while work remains outstanding. The producer has no
watchdog for a task that never publishes a result.

This tool does not introduce an accuracy gate or change benchmark requirements.
An old log containing only `[BATCH-PUT-TRACE]` or TE timeout text produces no new
transfer records. CPU fixtures demonstrate parser behavior and are not evidence
that any historical workload emitted the new trace.

## CPU tests

```bash
python3 -m pytest -q tests/l1_serving/test_transfer_timing.py
```

Tests cover strict frozen fields, node/PID identity, duplicates and conflicts,
parent links and cycles, unknown backend state, metadata/clock quality, threshold
interpretation, gzip truncation, LF/CR provenance and CLI output. They exercise no
GPU or native transfer operation.
