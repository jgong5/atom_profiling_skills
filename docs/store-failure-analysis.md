# Store save and failure analysis

The offline command groups completed saves by status, segment count and worker
identity. It also computes cumulative failure-counter changes over complete
observed intervals.

Run it from a checkout with the serving skill and its runtime on PYTHONPATH.

    python3 -m hostview store-failures server-p.log.gz \
      --profile-t0-ns 1798000000000000000 \
      --start-s 480 --end-s 900 --output artifacts/store-failures

The JSON retains per-instance data and measurement coverage. The Markdown
summary shows the same save cohorts and counter attribution status. It reads
existing files and does not contact a server or change the recording runtime.

## Interpretation

- A save can contain several put calls. The successful save_thread subset with
  segments equal to one and positive put_chunks provides a one-call wrapper
  measurement when that backend's source confirms the mapping.
- Window count includes held data. It cannot substitute for the number of put
  calls or provide a denominator for per-call latency.
- Failure counters count failed key return codes. They do not count failed
  requests, saves, native calls or log lines.
- Each accepted counter interval has both endpoints inside the requested window.
  Coverage is reported explicitly. No interpolation or extrapolation is applied.
- Missing DP rank or PID leaves counter attribution unverified. A caller may
  supply --verified-identity-scope with a previously checked topology statement
  for historical single-worker streams. --require-process-identity keeps the
  stronger requirement for explicit identity. Decreases and conflicting
  snapshots prevent that historical fallback.
- Exception paths can omit the failed call from the reported put_ms. The tool
  preserves missing values and reports this limit.
- Native phase attribution remains unmeasured without matching batch identifiers
  and native timing data.

The tests cover success and failure cohorts, missing fields, timestamp rollover,
duplicate and conflicting snapshots, counter decreases, worker identities and
window boundaries.
