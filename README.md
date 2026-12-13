# ATOM profiling skills

A Claude Code plugin, `atom-profiling`, with four skills: three profile an
[ATOM](https://github.com/ROCm/ATOM) deployment on AMD GPUs one layer at a
time, and a fourth puts chosen runs of those layers on one HTML page. Each
layer reads native tool outputs and writes findings whose closing JSON block
is what the next layer reads.

| Skill | Layer | Answers |
|---|---|---|
| `atom-serving-profile` (`skills/l1-serving`) | L1 serving | Where serving time goes, from both ends: the client side from AIPerf's records, the server side from its host view. Together: TTFT split, ITL against batch size, anomaly windows, whether the forward pass dominates, a bottleneck card, run-vs-run compare and a verdict on whether the run is bound by GPU compute alone. The host view's default mode records out of process: ATOM's `/metrics`, per-process CPU, GC, GPU clocks, P->D sends; its span mode, opt-in, adds phase spans and engine tracepoints. |
| `atom-step-profile` (`skills/l2-forward-step`) | L2 forward step | What one forward step does across ranks: stragglers, compute versus collective, top kernels. |
| `atom-kernel-pipeline` (`skills/l3-kernel-pipeline`) | L3 kernel pipeline | Why one kernel is slow: rocprofv3 ATT and PMC, KTRACE or the mono timeline, and a bottleneck verdict. |
| `atom-profiling-overview` (`skills/overview`) | Overview | The whole picture on one self-contained page: each layer's verdict, whether the runs belong to one analysis, charts, findings prose and viewer links. |

## Install

This repository is its own marketplace:

```
claude plugin marketplace add jgong5/atom_profiling_skills
claude plugin install atom-profiling@atom-profiling-skills
```

The skills run their tools (ATOM, AIPerf, rocprofv3, FlyDSL) wherever ATOM
runs, usually a ROCm container; they find ATOM through `import atom`.

## Runs

Each run writes `./atomprof_runs/<layer>-<UTC timestamp>/` unless you name a
directory: `findings.md`, `inputs/` and `artifacts/`.
[shared/conventions.md](shared/conventions.md) describes the layout and the
findings block. The overview writes `./atomprof_runs/overview-<UTC timestamp>/`:
`overview.html` and `inputs.json`, the runs it covers.

## Development

The design is in [docs/](docs/README.md). Tests run with
`python3 -m pytest tests -q`; the host view's tests need the `perfetto`
package on `PYTHONPATH` and `ATOM_SYSPROF_TP_BIN` naming
`trace_processor_shell`, and skip without them.
