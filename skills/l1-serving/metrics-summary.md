# Metrics by target and complete labels

`hostview metrics-summary` reads the saved scrape JSONL or gzip files directly. It retains every target and complete label set. It uses the Python standard library and does not require a live process, GPU or Perfetto trace processor.

Use explicit epoch endpoints for a fixed comparison window.

```bash
python -m hostview metrics-summary RUN --window-from E0 --window-to E1 --json
```

The run may be the recording directory or its `host` directory. `--point profiling` uses the source's recorded phase window. `--skip-s 480` moves its start while retaining its recorded end. A phase with a post-workload drain can extend beyond 900 seconds, so this option does not guarantee a 420-second window. For an intended `[480, 900)` comparison, use explicit `profiling_start + 480` and `profiling_start + 900` endpoints. The output reports `window` and `window_s`.

The default families cover scheduler queues, KV block states, PD admission, prefill gates, deferred-free request time, prefix-cache counters, decode rows and context, prefill tokens and context, GPU forward time and PD transfer time. Select exact names or glob patterns with repeated `--metric` arguments.

```bash
python -m hostview metrics-summary RUN --window-from E0 --window-to E1 \
  --metric 'atom:scheduler_kv_cache_blocks' \
  --metric 'atom:pd_admission_*' --json
```

Known metric types are declared in the module. Additional metrics remain untyped until their exact names are supplied with `--counter` or `--gauge`. Declaring a type also selects the metric. An untyped series reports its samples and extrema without a counter delta or gauge average.

## Identity and scope

The grouping key contains the target, metric name and all labels. `dp_rank`, `pp_rank`, `tp_rank`, `engine_role`, state, reason and any other labels remain independent. Prometheus label order has no effect on identity. Malformed labels and duplicate label names are rejected.

`dp_rank_label` means that the source exported a nonnegative `dp_rank` label. Its physical interpretation depends on the ATOM build. Some scheduler metrics flatten DP and PP into this index, while GPU metrics expose separate `dp_rank` and `pp_rank`. Check the launch topology and metric definitions before joining different families. The command performs no forward-time-to-decode-row ratio.

The existing unlabelled `atom:kv_cache_blocks_*` and scheduler snapshot gauges are marked `target_aggregate`. They provide no per-DP split. The existing `atom:scheduler_kv_cache_blocks` family has `dp_rank`, `engine_role` and `state` labels. Its states include `used`, `evictable`, `vacant` and `total`.

Free blocks can be derived by adding `evictable` and `vacant` only when the target, other labels and scrape timestamp match. The command retains those two state series separately. Adding averages with different valid intervals is invalid. Missing selected metrics are listed globally and by target. A missing family can also be inapplicable to a target's role.

## Window statistics

Each interval connects two consecutive scrapes of one target with both endpoints inside the selected window. No boundary interpolation is performed. An endpoint exactly at the window end may close an interval ending there.

| Field | Meaning |
|---|---|
| `covered_interval_s` | Sum of accepted interval durations |
| `unmeasured_window_s` | Selected window duration minus accepted interval durations |
| `window_coverage_fraction` | Accepted duration divided by the selected window duration |
| `interval_bounds` | The exact accepted interval endpoints |
| `max_interval_s` | Longest accepted interval, useful for finding slow or missing scrapes |
| Counter `delta` | Sum of nonnegative changes over accepted intervals |
| Counter `rate_per_covered_s` | Delta divided by accepted duration |
| Gauge `time_weighted_mean` | Left sample held until the next scrape, averaged over accepted duration |
| `min_sample` and `max_sample` | Extrema of the valid recorded samples in the window |

Failed fetches, absent or invalid series, counter decreases and conflicting duplicate scrapes reject the affected intervals. Exact duplicate scrape records, including overlap between gzip and plain files, are counted once. Negative counter values are invalid. Negative gauge values are allowed. Malformed JSON and unreadable input files are reported.

A histogram mean pairs `_sum` and `_count` from the same target and identical full labels. It uses only intervals valid for both series. A positive sum change with no count change is rejected. Zero observations leave the mean unmeasured. Values retain the metric's original units, so `gpu_forward_seconds` means are in seconds and `decode_batch_size` means are rows per recorded batch.

Counters cannot expose a reset hidden by later growth between two scrapes. Gauge integration assumes the left sample persists, and sample extrema can miss short events. A long accepted interval increases this uncertainty. These summaries do not identify individual requests, recover missing samples, establish an exclusive device execution time or correlate ATOM saves with native Store batches.

## DEP and the existing PP reports

The general trace importer and verdict retain their existing PP-oriented grouping. Producer stage tracks group by `pp_rank`. Device busy tracks select PP and TP labels and can combine multiple DP series. Decode steps, rows and context tracks select `dp_rank=0`, while some forward tracks and scheduler gauges have a broader scope.

Consequently, the following outputs need an explicit topology check before use in a DEP2 or DEP4 conclusion.

- A producer PP-stage busy share interpreted as one physical GPU's utilization
- PP `stagefit` or full-feed capacity estimates applied to a different DP/PP topology
- A decode forward or gap value formed from a broader worker population than the step denominator
- Decode empty-seat or per-row claims that combine aggregate gauges with DP0 rows

For the P DEP2 and D DEP4 experiment, use `metrics-summary` for complete-label metric windows, `storeput` for per-worker save operations and `storeload` for receive/load completion groups. Preserve the original scrape and logs. Treat general PP verdicts as reference material and explicitly mark the above derived quantities unavailable until their population and topology assumptions have been checked.

L1 host spans, native client histograms and device kernel traces each have their own coverage requirements. A measured metric series does not establish coverage for either of the other sources.

## Automatic report guard for DP deployments

The automated card and verdict now check archived launch arguments for multiple DP ranks or DP attention with more than one TP rank. For these topologies, the legacy PP-derived rows are marked `not judged`. The verdict skips producer capacity, decode fill, D6 comparison and gain calculations. It retains client errors and direct KFD validity evidence. Store capacity based on the smallest rank pool and stranded-object judgments based on uneven rank hits are withheld until their DP interpretation is verified.

The L1 breakdown keeps independently scoped AIPerf throughput and failure counts. Report-panel latency, TTFT split, per-instance means, anomaly windows, forward-bound verdict and ITL-to-batch comparison are withheld. It makes no automatic L2 target recommendation. The capacity and automatic comparison commands also withhold their derived output. A `topology_guard` field records the launch evidence and reason when the guard applies. Single-DP reports keep their previous behavior.

This guard does not change the recorded data or make the trace importer DP-aware. Direct SQL queries print a warning and retain their requested output. Queries of the legacy PP tables still require the population checks described above. Use complete-label summaries, per-worker operation logs and per-GPU telemetry for DEP analysis. A historical trace without usable launch arguments may lack enough evidence to activate this guard.
