# Offline relay phase analysis

`hostview.relay_phase` reads captured `[STORE-RELAY-REQUESTER-TRACE]` and `[STORE-RELAY-OWNER-TRACE]` JSON records. It has an independent module entry point and uses the repeatable `--log NODE=PATH` convention of `hostview.save_timing`. It runs locally without a service connection or GPU access.

```bash
PYTHONPATH=skills/l1-serving python3 -m hostview.relay_phase \
  --log e17-14/p-container=/path/to/server-p.log \
  --log e17-12/d-container=/path/to/mc-owner-d.log.gz \
  --namespace e17-14/p-container=p-container-run1 \
  --namespace e17-12/d-container=d-container-run1 \
  --join-limit 100 --detail-limit 64 --source-limit 8 \
  -o relay-phase.json
```

Input labels identify a host and PID namespace. Each namespace must cover one process lifetime per PID. Files from the same process can share a label. Give separate labels to separate containers and analyze restarts or host boots separately. `--namespace` records an additional explicit namespace name and defaults to the input label. The tool trusts these caller-supplied labels and cannot discover a container or host boot from the trace.

Plain text and gzip inputs are supported. Source references retain path, physical LF line number and a one-based CR fragment number. ANSI color sequences are stripped before parsing. Binary LF iteration preserves physical line numbers when progress output contains carriage returns.

## Schema and identity

The parser accepts trace `schema_version=1` and `clock_domain=CLOCK_MONOTONIC`. Required integers and booleans are checked strictly. Requester `result` may be a negative error code, and owner `device` may be `-1`. Context IDs such as `task_id` and `api_call_id` can be zero. All required duration fields must be present. Extension fields are retained and participate in conflict detection.

| Role | Local record identity | RPC reference |
| --- | --- | --- |
| Requester | Input node, process namespace, PID, requester UUID, operation ID | Requester UUID and `max_rpc_sequence` |
| Owner | Input node, process namespace, PID, requester UUID, sequence | Requester UUID and `sequence` |

The requester UUID is an opaque string emitted by the relay instance. Its current native format uses two decimal components. The parser does not require RFC UUID syntax.

Cross-host joins use the two explicit RPC fields only. The tool checks that operations agree. It does not compare cross-host monotonic timestamps or select records by time proximity. The owner result does not have to equal the operation result because a different RPC in the same operation can fail.

Only the slowest recorded RPC of an operation has an explicit sequence in the requester trace. An operation can have many RPCs, so this association does not provide its complete owner breakdown.

## Duplicate, conflict and malformed records

Identical valid observations within one local identity contribute once to distributions. Duplicate counts and bounded source examples remain visible. Differences in any parsed field create a conflict. Conflicting local identities are excluded from distributions and unique joins, with up to three variants shown in diagnostics. Variant counts include variants beyond that limit.

The parser rejects duplicate JSON keys, nonfinite numbers, inconsistent timestamp intervals, invalid UTF-8, multiple relay markers within one CR fragment and trailing text after JSON. A malformed decoded object can still expose local identities or RPC keys. Every recovered local identity is blocked. Every recovered RPC key blocks unique association, including a record whose PID is missing. Excessive duplicate identity candidates invalidate that role's namespace and prevent an unsupported unique association.

Completely undecodable JSON may have no recoverable identity or RPC key. These errors are counted and disclosed. A `matched` result establishes uniqueness among parsed and recoverably identified observations. Missing or unrecoverably malformed log content can conceal additional candidates.

Multiple owner identities with the same RPC key produce an ambiguous association. Distinct requester operations claiming the same slowest-RPC key also produce an ambiguous association. No representative is selected. Independent role distributions still describe valid local identities whose fields are internally consistent. Association ambiguity is shown separately in join counts and data quality.

## Output and bounds

`summary` groups trusted local identities by requester or owner role, READ or WRITE operation, and result. Requester results retain their signed numeric error code. Owner results use `ok` and `error` from the recorded boolean. `process_summary` adds node, namespace and PID to the same grouping.

Each duration distribution reports count, missing count, sum, mean, nearest-rank p50, nearest-rank p99 and maximum in nanoseconds. Counter distributions and boolean counts are separate. An entirely unobserved distribution has null numerical statistics, including its sum.

`records` contains bounded record details for both roles, ordered by local identity. `joins` contains full status counts plus bounded details ordered by decreasing requester `max_rpc_ns` and then identity. Invalid requester identities appear last. Every displayed valid record keeps its data and provenance. Invalid records have null representative data and link to conflict diagnostics through their local identity. An invalid requester also has a null join key and null candidate count. A join's owner is null whenever no unique usable association is established.

| Option | Default | Scope |
| --- | --- | --- |
| `--join-limit` | 100 | Number of requester-to-owner details |
| `--detail-limit` | 64 | Examples in each diagnostic category, record details per role and owner candidates per join |
| `--source-limit` | 8 | Source examples per valid local identity |

Each limited section reports omitted counts. Limits affect examples only. They do not change group distributions, duplicate counts, conflict detection or association status counts. Zero suppresses the corresponding examples. A conflicted identity retains at most three example variants. Full distinct-variant counts and every valid variant's RPC key remain available internally for ambiguity detection.

The tool keeps one internal group per local identity and fingerprints for distinct observations. Output bounds do not impose a fixed memory bound on arbitrarily large input populations. Parse-error examples can retain up to 256 recovered identity or RPC-key candidates per malformed observation.

## Interpreting phases

| Field or group | Interpretation |
| --- | --- |
| Requester `wall_ns` | Operation submission through completion |
| Requester `queue_ns`, `plan_ns`, `plan_publish_wait_ns`, `scheduler_idle_ns` | Recorded requester scheduling and planning measurements |
| Requester `round_wall_sum_ns` and other round `*_sum_ns` fields | Cumulative measurements across rounds, potentially overlapping in time |
| Requester `owner_rpc_sum_ns` | Connection, RPC, owner queue and execution, and response consumption |
| Requester `max_rpc_ns` | Slowest measured RPC, unknown when no RPC was issued |
| Owner `handler_wall_ns` | Recorded handler execution interval |
| Owner `queue_wait_ns` | Worker-pool queue measurement when `queue_observed=true` |
| Owner map, copy and engine fields | Instrumented handler subphase measurements with their existing native boundaries |
| Requester `peak_concurrent` | Concurrent rounds within this single operation |
| Requester dispatch maxima | Scheduler snapshots observed when traced operations acquire a round |

Concurrent round sums can exceed operation wall time. Phases can also contain other measurements. The tool does not add phases into a wall-time composition, calculate phase shares, subtract owner intervals from RPC time, or infer a network-only duration.

An owner record with `queue_observed=false` retains its raw queue placeholder in detailed data, while its queue distribution receives null. Missing owner records remain unknown. A slow operation can contain only RPCs below the owner logging threshold, leaving all owner detail unobserved. `no_rpc` specifically requires recorded `rpc_calls=0`, `max_rpc_sequence=0` and `max_rpc_ns=0`.

The native probe is threshold-filtered and also emits failed operations. Observed sample counts and bytes do not establish total traffic, physical link bandwidth or request-level volume. Scheduler snapshots do not establish GPU activity or full-run concurrency maxima. The tool makes no automatic performance-gain estimate.

## CPU validation

The module is standalone. It does not change the global hostview CLI, the recorder or the service runtime. Its tests run with the repository's pytest configuration.

```bash
python3 -m pytest -q \
  tests/l1_serving/test_relay_phase.py \
  tests/l1_serving/test_save_timing.py
```

Synthetic tests cover identity isolation, exact cross-host joins, missing measurements, duplicate and conflicting records, multiple owner namespaces, conflicting requester references, malformed schema and JSON, gzip and CR provenance, and all output bounds.

Existing CPU logs from the relay probe were also parsed locally. They are external validation inputs and are not checked into this repository.

| CPU log | Requester observations | Owner observations | Join outcomes | Parse errors |
| --- | --- | --- | --- | --- |
| `formatted_trace_1.log` | 6 | 13 | 6 matched | 0 |
| `formatted_trace_0.log` | 0 | 0 | None | 0 |
| `all_trace_on.log` | 167 | 522 | 157 matched, 10 no RPC | 0 |
| `all_trace_off.log` | 0 | 0 | None | 0 |
| `default_threshold.log` | 2 | 2 | 2 matched | 0 |
| `concurrent_repeat.log` | 20 | 80 | 20 matched | 0 |

The `formatted_trace_*` logs validate the final native formatting. The larger `all_trace_*` logs come from the earlier full CPU regression run. They exercise the same JSON schema. These checks validate parsing and association behavior. Performance conclusions require logs from the intended GPU workload.
