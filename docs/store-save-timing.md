# Save and native put timing

`hostview save-timing` reads captured server logs and correlates serial save events, Python native-call boundaries and native BatchPut phases. It runs offline and leaves the recorder and service configuration unchanged.

```bash
python -m hostview save-timing \
  --log e17-14/p-container=/path/to/server-p.log \
  --log e17-12/d-container=/path/to/server-d.log \
  -o save-timing.json
```

Each input label identifies a host and PID namespace. Use one service incarnation per label and PID. Separate restarts and host boots into separate analyses. Files from the same process may share a label. Plain text and gzip logs are supported. The analysis preserves source line numbers for malformed records and conflicting duplicate identities.

## Measurements

The JSON retains individual saves and puts, their identities and nanosecond timestamps. Per-process summaries use the nearest-rank quantile method and report the observed sample counts.

| Measurement | Interpretation |
| --- | --- |
| `queue_ns` | Submit timestamp through save method entry, including executor submission and dispatch, host scheduling and GIL delay |
| `entry_prepare_ns` | Entry through service start, including stream setup |
| `service_ns` | Service start through method end, including any instrumentation inside those boundaries |
| `worker_ns` | Entry through method end |
| `queue_overlap_worker_ns` | Union of other completed save intervals on the same execution thread overlapping this save's submission-to-entry interval |
| `queue_overlap_put_ns` | Union of recorded Python put intervals on that thread overlapping the same interval |
| `queue_unattributed_ns` | Submission-to-entry time outside the observed completed save intervals |

Repeated embedded timestamps can recover a boundary whose separate event line is absent. `observed_phases` shows which events were actually read. Missing or inconsistent boundaries remain null. Unattributed time can contain lost records and instrumentation outside measured intervals. It cannot establish worker idle time or CPU utilization.

Overlap sums count each waiting save. When several saves wait together, their summed overlap can exceed elapsed wall time. Temporal overlap supports investigating a blocking call. Throughput attribution still requires scheduler, KV release and decode-supply measurements.

## Matching native calls

Save identity uses input domain, PID and save ID. The submit thread may differ from the execution thread. Python put identity adds its process-local put ID. A native `batch_put_from` with parent ID zero must be completely contained in exactly one Python interval on the same input domain, PID and native thread ID. Both directions must be unique. Key counts, valid requested bytes and known result counts must agree.

Identical duplicates are counted once and reported. Conflicting duplicates retain their possible intervals and block a match they could otherwise explain. Nested and direct C++ calls stay visible without being attached to Python calls. Invalid clocks, inconsistent phase intervals and impossible result counts are reported explicitly. Overlapping serial execution intervals on one thread are flagged and excluded from queue coverage attribution.

Native `client` contains the top-level phases. `start_rpc` is a subphase of `start`. The top-level duration sum uses only `prepare`, `start`, `pre_submit`, `submit`, `wait`, `post_wait`, `finalize` and `collect`. Repeated phase calls report cumulative duration together with their enclosing interval. The analysis never adds `start_rpc` or `client` to that sum.

The `start` phase includes work around the RPC. The `wait` phase includes future completion. These phases require additional transport and thread evidence to isolate device-copy time.

## Completed save service composition

The tool also reads `[OFFLOAD-SAVE-PROF]` records. The additive output keeps `schema_version=1`, all existing records and the existing summary semantics. Each process summary gains `completed_service_breakdown`. Its `overall` and `by_status` sections use only profiles associated with a valid, completely observed save service.

Association requires the same input node, PID and save ID, together with matching request, save generation, rank, data-parallel rank and observed end status. Identical profile repeats contribute once. Conflicting records, malformed observations with identifiable IDs, invalid or overlapping save execution, unsupported profile paths and components exceeding the service beyond rounding tolerance are excluded from the new aggregates. An end record containing the service-start timestamp can establish a complete service even when the separate service marker is absent.

Each aggregate reports component count, sum, mean, p50, p99 and maximum in nanoseconds. Its denominator is the sum of `service_ns` for that same selected cohort. `shares_of_service` divides each component sum by this denominator. The status-specific sections keep successful and returned-error services separately visible. A zero denominator yields null shares.

| Component | Source and interpretation |
| --- | --- |
| `pack_host_fenced_ns` | `pack_ms`, including host preparation, submission and completion wait in the measured pack region |
| `put_host_ns` | `put_ms`, the host elapsed time in the save's put regions |
| `exists_host_ns` | `exists_ms`, the host elapsed time in the existence-check regions |

Pack includes producer dependencies, preparation and the existing host fence. These records do not isolate GPU execution. The legacy `save_thread` values `pack_gpu_ms=0.00` and `slot_wait_ms=0.00` are placeholders. They remain visible as `reported_*` fields with explicit interpretations and never enter the service composition. Nonzero values in those fields are also kept outside the aggregates because this parser does not establish their timing semantics.

`component_remainder_ns` retains the signed difference between measured service and the three component sums. Its distribution and service share are also reported. The three source components are logged with two decimal places in milliseconds, giving a combined rounding tolerance of 15,000 ns per save. Small negative remainders remain visible. Larger negative remainders carry `components_exceed_service_beyond_rounding`, preserve their numeric discrepancy in `save_profiles` and are excluded from aggregation. The aggregate tolerance is 15,000 ns multiplied by the number of selected saves. Positive remainder includes service work outside the three measured regions and timing or logging boundary differences.

Profiles without a matching complete service stay visible in `save_profiles`. Missing end records yield `incomplete_service` when the observed identity is consistent. They remain incompletely observed and do not establish a failed save. Legacy profiles lacking PID or save ID contribute only to `legacy_unassociated_count`, grouped counts and up to eight source examples per legacy identity. They are never assigned to a request by proximity.

`save_profile_diagnostics` has separate parse-error counts, conflicts and data quality. The original top-level `data_quality`, `parse_errors` and duplicate counters retain their original save, put and native coverage. Profile source examples are limited to eight per identity, conflict details to the first variant plus three alternatives and parse-error examples to 64. Full observation, distinct-variant and error counts remain available even when examples are capped. Additional profile fields are preserved and participate in conflict detection.

### Optional service window

```bash
python -m hostview save-timing \
  --log e17-14/p-container=/path/to/server-p.log \
  --service-window e17-14/p-container=18817568600206:18891684706689 \
  -o warmup-service-composition.json
```

`--service-window NODE=START_NS:END_NS` is repeatable for different input nodes. Both boundaries belong to that node's CLOCK_MONOTONIC domain. They are example values above and must be chosen from the current run. A service enters the new breakdown only when its start is at or after `START_NS`, its start precedes `END_NS` and its end is at or before `END_NS`. Nodes without a window retain all otherwise eligible complete services.

The window filters only the new completed-service composition. Existing save, put, queue, native and matched-phase records and summaries remain unfiltered, including their counts and percentiles. `save_profile_scope` describes the selected windows, and `save_profiles` retains every parsed profile with its inclusion flag and exclusion reason. Use a separate analysis or explicit downstream cohort selection when a window is needed for the older measurements.

Captured logs can span smoke checks, warmup and a later workload. Choose a complete-service cohort appropriate to the question. Early warmup percentiles do not establish steady-state performance, and incomplete snapshots cannot provide final success or failure rates.

## Coverage and limitations

- Native logging has a duration threshold. A Python call without a native record has an unmeasured native breakdown. Summaries of matched native phases describe the recorded population.
- Both Python and native completion records appear after the call returns or raises. A missing completion can result from a live call, process failure or lost logs. Runtime thread stacks and metrics provide additional evidence for a call still in progress.
- Returned errors and raised calls retain their durations. Unknown result counts remain unknown.
- CLOCK_MONOTONIC timestamps can be compared within the identified host and clock domain. Alignment with wall-clock metrics or another host needs separate clock calibration.
- Log output and extra clock reads have a measurement cost. This offline tool cannot quantify service instrumentation overhead.
- The currently instrumented path is serial `save_thread` with its sender disabled. Pipeline, behind-forward and state-image paths retain their own coverage limits.
