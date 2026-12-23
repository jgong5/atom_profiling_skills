# Analyze captured warmup and Store failures

`hostview.warmup_stall` reads local logs, a Prometheus snapshot and an optional
AIPerf request export. It writes JSON evidence and a Markdown overview. It makes
no remote calls, changes no recorder settings and performs no workload actions.
The existing hostview commands are unchanged.

Run from the sysprof repository with Python 3.11 or later.

```bash
PYTHONPATH=skills/l1-serving:skills/l1-serving/runtime:shared \
python3 -m hostview.warmup_stall \
  --p-log /capture/server-p.log \
  --aiperf-log /capture/aiperf.log \
  --metrics /capture/d_metrics.prom \
  --profile-export /capture/profile_export.jsonl \
  --log-date 2026-12-23 \
  --utc-offset-hours 0 \
  --input-scope capture \
  --output /analysis/warmup
```

Repeat `--p-log`, `--aiperf-log` or `--metrics` for additional files. A client
wrapper log containing `aiperf rc=...` can be supplied as another AIPerf log.
Paths ending in `.gz` are decompressed while reading. Input hashes refer to the
original file bytes. JSON includes the analyzer source hash. Damaged gzip input
retains the readable prefix, records the read error and marks counts as partial.
The declared `complete_run` scope cannot override a failed archive read.

## Evidence preserved

- Physical LF line number, CR-separated part and logical record number identify
  each event. ANSI escape sequences are removed from the retained text.
- The first explicit `lease_expired_before_data_transfer_completed` and the first
  TE timeout are retained separately. Their timestamp difference is reported
  when both timestamps are available. First occurrence means supplied file order.
- `TRANSFER_FAIL`, `LEASE_EXPIRED`, key read/write results, buffer retirement,
  state load reports, explicit stage fields and Store counters are preserved.
  The key scheme `/w<rank>of<world>/state-<layout>/<hash>` identifies a state image.
  `/w<rank>of<world>/<hex-digest>` identifies paged data. Other keys stay unknown.
  Pipeline stage needs an explicit field or external topology mapping.
- Native BatchPut records preserve process, thread and batch identity, result
  counts and wait duration. Identical repeated identities are counted once.
  Conflicting records are retained and flagged. Their totals remain ambiguous.
  Missing results remain unknown. Reported success requires known results,
  matching key/result counts and consistent success/error counts.
- The final engine report is retained without asserting current rank progress.
  Metrics remain raw sample values. No queue count is converted into a rate.
- AIPerf formal profiling requires explicit PhaseRunner phase records or exported
  `metadata.benchmark_phase == "profiling"`. Initialization plans, the system
  lifecycle state `AIPerf System is PROFILING`, and service startup messages do
  not establish that the warmup phase finished.
- A client plateau spans observed unchanged counters with requests in flight.
  A changed count, phase transition or decreasing elapsed time starts a new
  interval. The interval extends only between supplied progress observations.

## Interpretation limits

The `--input-scope` value is a declaration by the caller. The analyzer does not
verify archive completeness. A capture or tail without a profiling record means
formal profiling was unobserved within that input. A whole-run archive can also
contain startup tests and smoke traffic. Native totals are observed trace record
counts and may be subject to producer-side thresholds.

The per-kind event list defaults to 1000 rows. Counts, first/last events and native
aggregates still use the entire input. `omitted_event_rows` records each truncation.
Client progress and phase records are retained separately in full for plateau
calculation. Their duplicate appearance in the event list is intentional.

Clock parsing preserves nanoseconds. Classic `E1223` glog prefixes require a
supplied or previously observed year and are labeled `year_inferred`. The tool
does not infer a year boundary from these records. A month/day jump exceeding
180 days yields an unknown timestamp labeled `year_ambiguous` until an explicit
date establishes the year again. Full date-bearing timestamps override the
supplied date. Explicit ISO timezone offsets override `--utc-offset-hours` on
that record. Time-only records require a supplied or previously seen explicit
date. A backward time-of-day jump exceeding 12 hours infers midnight rollover and
is labeled `rollover_inferred`. Reordered records can resemble midnight rollover.
Smaller backward jumps remain out of order. No cross-host clock alignment or
causal proof is performed.

Several lines can describe one failed transfer or request. Event counts cannot
be interpreted as failed request counts. TE batch IDs and native BatchPut IDs
belong to separate identifier domains and are never automatically joined.
A native batch's key count does not reveal its key family or transfer endpoint.

A 60-second timeout and deferred busy cleanup leave underlying buffer quiescence
unproven. This analyzer recommends preserving diagnostics and reviewing an orderly
stop. It never cancels a transfer or decides when a buffer is safe to reuse.
A plateau alone cannot establish a collective or stream dependency deadlock.

Exporter refresh can succeed while serving cached rank metrics. Snapshot
availability, refresh time and a successful scrape therefore do not prove fresh
per-rank activity. Request population and source clock alignment require separate
verification before joining P, D and client counters.

`--stagnation-seconds` defaults to 90 seconds and is a configurable diagnostic
choice. It imposes no benchmark requirement or accuracy gate. The analyzer does
not compute a throughput score, formal benchmark duration or model accuracy.

## CPU tests

```bash
python3 -m pytest -q tests/l1_serving/test_warmup_stall.py
```

Tests cover nanosecond clocks, date inference, malformed dates, midnight rollover,
LF/CR provenance, gzip, missing native fields, malformed and conflicting traces,
truncated event lists, phase semantics, client resets, metric freshness and CLI
artifacts. They require no GPU and cannot establish HIP recovery behavior.
