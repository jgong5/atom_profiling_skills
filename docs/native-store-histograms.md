# Native Store latency histograms

`hostview native-histograms` summarizes saved native Store histogram scrapes for a selected window. It reports operation, transfer and RPC families separately, preserving each target and every label.

```bash
python -m hostview native-histograms /path/to/run --point S
```

The JSON contains jointly covered intervals, counter increments, mean latency in microseconds, quantile bucket bounds and counts above 100 ms and 1 second. Tail counts require those exact boundaries in the histogram. A quantile in the last infinite bucket has a finite lower bound and an unknown upper bound. The tool does not interpolate within buckets.

## Matching the actual exporter

The reviewed Mooncake 62e package exports `client_mode` on the bucket series of `mooncake_transfer_batch_put_latency` and `mooncake_transfer_batch_get_latency`. Their sum and count series have no labels. The dynamic RPC and operation histograms include their full label sets on all components.

By default, these unmatched static series are reported as unmeasured. After verifying this exporter schema, explicitly select its client mode to pair the two static transfer families.

```bash
python -m hostview native-histograms /path/to/run --point S --static-client-mode real
```

The adapter is recorded in each affected output row. It only removes the sole `client_mode` label from buckets in those two named families. Additional label groups in the same target and family make the pairing ambiguous and are rejected. The adapter never strips RPC names, operation names or dynamic labels.

## Coverage and interpretation

- All selected buckets, sum and count must exist at both ends of an interval. The infinite bucket must match the count.
- Failed scrapes, conflicting duplicates, component resets, invalid values and inconsistent bucket increments reject that interval.
- Both cumulative endpoints and their increment must have a latency sum inside the bounds implied by their buckets. The numerical tolerance is the larger of 32 floating-point ULPs and 0.000001 microseconds. This check can reject inconsistent exporter snapshots, while its success does not prove atomic collection.
- Window-edge intervals are excluded. Counts and means describe the retained intervals, with their actual duration reported.
- Zero events produce a measured zero count. Their latency and tail fraction remain undefined.
- Timestamps come from the saved scrape clock and receive the same host offset correction used by the other run analyses.
- Missing lines can hide a scrape or reset. The reported coverage measures intervals between observed endpoints, and `max_interval_s` exposes long gaps.
- RPC, transfer and operation populations can differ. Their aggregate durations cannot identify the internal cause of a particular slow save, and subtracting their means does not establish a causal wait.

The analysis is offline. Adding it does not alter a frozen recorder, its sampling rates or a running service.
