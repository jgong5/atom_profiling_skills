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

## Coverage and limitations

- Native logging has a duration threshold. A Python call without a native record has an unmeasured native breakdown. Summaries of matched native phases describe the recorded population.
- Both Python and native completion records appear after the call returns or raises. A missing completion can result from a live call, process failure or lost logs. Runtime thread stacks and metrics provide additional evidence for a call still in progress.
- Returned errors and raised calls retain their durations. Unknown result counts remain unknown.
- CLOCK_MONOTONIC timestamps can be compared within the identified host and clock domain. Alignment with wall-clock metrics or another host needs separate clock calibration.
- Log output and extra clock reads have a measurement cost. This offline tool cannot quantify service instrumentation overhead.
- The currently instrumented path is serial `save_thread` with its sender disabled. Pipeline, behind-forward and state-image paths retain their own coverage limits.
