# Verify diagnostic coverage before interpreting a negative result

A diagnostic experiment can finish without an error while missing the path it
was intended to exercise. Record positive evidence that its observations were
installed in the actual workers and that the requested workload reached the
relevant implementation. This is especially useful when a small unit test passes
and a complete serving run stalls.

These checks apply to experiments whose conclusion depends on the new
instrumentation. They can usually reuse startup and warmup work. They do not
require an additional GPU benchmark or kernel trace for every performance run.

## Separate installation, execution and completion

| Evidence | Supported conclusion | Additional evidence needed |
|---|---|---|
| Deployed source hashes | The specified files reached the deployment | Actual import location and implementation identity |
| A wrapper installed in the launcher | That launcher has the wrapper | Installation or inherited-wrapper verification in each worker |
| A selector returns a kernel variant | The variant was a candidate | The actual implementation entry after fallback decisions |
| Host implementation entry and return | The host entered or returned from that implementation call | A device event or another established completion signal |
| Graph capture observations | Those choices were observed during capture | Successful capture and identity of the current graph, bucket and segments used by replay |
| An empty failure buffer | No committed failure record was retained | Successful installation, executed scope and retention guarantees |

Keep process, rank, run and clock identities with each record. A forked worker
can inherit wrappers from its parent while having a new process identity. Emit
or verify the inherited state in that worker. Preserve unknown states when an
identity or observation is missing.

## Exercise the real import chain on CPU

An isolated wrapper test can pass while a framework import hook bypasses it.
For example, an AITER source recorder can insert its own finder at the front of
`sys.meta_path` and return a loader directly. A diagnostic finder installed
before importing AITER can then miss later AITER modules, even while ATOM target
records continue to work.

A useful CPU integration test imports the actual framework initialization,
source recorder and target module bodies. GPU dependencies can use explicit
stand-ins when no GPU objects are constructed. State that limitation in the
test result. Include the ordering used by the deployment and the already-loaded
module case.

When composing loaders, retain the framework's source hashing, original
execution, source lookup and exception behavior. Check that the original loader
executes once and that an import error cannot produce a success receipt.
Removing the framework's recorder changes a separate part of the experiment.

At runtime, verify the implementation classes in each actual worker. For an
experiment that requires path observations, a successful service health check
can be combined with a small positive observation from its existing warmup.
If the required observation remains unavailable, report the coverage failure
and end that diagnostic through its normal cleanup. Record the chosen timeout
as an experiment parameter.

## Use the actual workload shape

A client suffix length can be split by chunked prefill, scheduling balance,
cache-block boundaries or checkpoint requirements. Log the actual scheduled
new tokens, cached positions and post-padding forward context on each rank.
Retain the distinction between an idle rank and a padded dummy token.

Compare the actual implementation selected after fallback decisions. Equal
compiled variants can still receive different token counts, row bounds, routing
and weights. A test of one variant over a smaller dynamic workload has that
coverage limit.

For captured graphs, connect a replay to its recorded graph instance, bucket,
phase and current segments. A stale summary from an earlier capture is
insufficient. A Python observation at replay entry describes the host action.
Device completion must come from its own observation.

## Preserve the meaning of failure records

A failure-only device buffer is useful when a normal core omits the wave state
or kernel arguments needed for diagnosis. Record its allocation identity,
worker binding, installation result, format version and commit protocol.
Preserve partial records explicitly.

A normal GPU write followed by worker exit can validate visibility in that
scenario. Retention during a trap or device failure remains a separate
property. An all-zero buffer with unconfirmed installation cannot exclude a
failure in the target kernel.

Keep the buffer owner alive while a live GPU process can reference it. Base
cleanup decisions on actual process and device observations. A helper process
that inherits GPU file descriptors can need additional ownership checks. A
classification gap alone does not establish a driver or fabric failure.

## Report negative results with their boundaries

Report the original hypothesis, the covered shapes and paths, completed work,
versions, environmental differences, instrumentation errors and cleanup
outcome. For an interrupted load generator, state whether request records or
end-of-window counters were written. Avoid deriving a complete-window rate
from a nominal duration when that population is unavailable.

Continue to use the complete-model reference and actual new-token accounting
from [Prefill computation and supply analysis](prefill-flow-analysis.md).
A low-concurrency diagnostic can calibrate its own workload. A broader
throughput comparison also needs the batch distribution, cache reuse and
supply conditions. Preserve the original reference as a separately measured
scenario.

A passing diagnostic narrows the tested conditions. A root-cause claim needs a
mechanism supported by independent evidence and a regression that verifies the
proposed repair under the relevant conditions.
