---
name: atom-kernel-pipeline
description: "Explain why one GPU kernel in an ATOM model is slow on AMD Instinct (L3): rocprofv3 ATT and PMC counters on a one-step engine run, an in-service rocprofv3 capture, FlyDSL KTRACE in situ or standalone, or ATOM's mono timeline, ending in a bottleneck verdict with evidence. Use when asked to profile or explain a specific kernel's pipeline, stalls, occupancy or roofline position."
---

# atom-kernel-pipeline

Layer 3 of the ATOM profiling skills: kernel-pipeline analysis, the only layer that launches processes.

`<skill-dir>` is this skill's own directory: `${CLAUDE_PLUGIN_ROOT}/skills/l3-kernel-pipeline`
if that exists, otherwise the directory this file was read from, with
symlinks resolved (`realpath`), since `../..` has to reach this repository. Read
`<skill-dir>/../../shared/conventions.md` first: it fixes the run directory,
the findings file and its handoff block, how ATOM is located, remote inputs,
clocks, dependencies and timeline naming for every layer.

## Routing table

Route a kernel named by the user or by L2's `l3_handoff` to a repro entry.
Find where its name is defined: `grep -rn "<name without a trailing _<n>>"`
under the FlyDSL checkout's `kernels/` and the aiter the server imports
(`server_env` `PYTHONPATH`, else `import aiter`). A FlyDSL `@flyc.kernel`
`def <stem>` appears in a trace as `<stem>_<n>`, for example
`layernorm_kernel_0`.

The first row that matches wins.

| Kernel name | Family | Repro entry | KTRACE |
|---|---|---|---|
| `<stem>_<n>`, `def <stem>` under FlyDSL `kernels/<family>/` | the `kernels/` subdirectory: `norm`, `gemm`, `moe`, `attention`, ... | FlyDSL `tests/kernels/test_*.py` that imports that module, else a `tests/kernels/bench_*.py` that does, else a minimal script that builds and launches the kernel from that module | yes |
| defined under aiter `aiter/ops/flydsl/` (`topk_per_row_argmax_*`) | the aiter op | the aiter `op_tests/` file that imports the `aiter/ops/*.py` entry calling the kernel's wrapper (`topk_per_row_argmax_*`: `aiter/ops/topk_select.py`, so `python3 op_tests/test_topk_select.py -k 1`) | yes |
| defined under ATOM `atom/mono/` or `atom/models/*/mono/kernels/` | the model's mono kernel | an ATOM `tests/` file that imports the module, else in situ only | yes |
| `Cijk_*` | GEMM (hipBLASLt) | aiter `op_tests/test_gemm_a16w16.py` | no |
| `_moe_gemm_*`, `_reduce_grouped_*`, `_ep_*` | MoE (aiter Triton) | aiter `op_tests/triton_tests/moe/`, `op_tests/op_benchmarks/triton/` | no |
| `aiter::*rmsnorm*`, `*layernorm*` | norm | aiter `op_tests/test_rmsnorm2d*.py`, `test_layernorm2d*.py` | no |
| `ck_tile::FmhaFwdKernel*`, `*fmha*`, `*mha*` | attention prefill | aiter `op_tests/test_mha*.py` | no |
| `paged_attention_*`, `aiter::pa_*` | attention decode | aiter `op_tests/test_pa*.py` | no |
| `*rope*cache*`, `*topk*` | rope and KV cache, top-k | aiter `op_tests/test_rope.py`, `triton_tests/rope/`, `test_topk*.py` | no |
| `ncclDevKernel_*`, `aiter::*allreduce*`, `*reduce_scatter*`, `*allgather*` | collective | aiter `op_tests/multigpu_tests/` | no |
| anything else (`triton_poi_*`, `at::native::*`, `vllm::*`) | torch glue | a minimal torch script calling the op the way ATOM's model code does | no |

A repro's numbers count only once its kernel name and grid match L2's:
rocprofv3 reports `Grid_Size_*` in work-items, so divide by `Workgroup_Size_*`
before comparing with the kineto grid, which counts workgroups. Pick the
test case or shape that matches the handoff's `shapes`.

## Choosing a venue

- **In-service**: L2's `server_env` holds `ROCPROF_ADVANCED_THREAD_TRACE`
  and `ROCPROF_COUNTERS`, so the server already runs under rocprofv3 ATT
  and PMC.
- **In-situ**: the default for a kernel L2 handed off; it launches a
  one-step engine under rocprofv3 on idle GPUs.
- **Standalone**: below; for a repro outside ATOM, or fast iteration and
  A/B of a KTRACE proposal.
- **KTRACE**: below; a FlyDSL kernel's phases, in situ or standalone.
- **Mono timeline**: for ATOM's mono kernels, alongside any venue.

## In-situ venue

`<l2>` is the L2 run directory, `<h>` its findings block's `l3_handoff`.
Copy `<l2>/findings.md` to `<run_dir>/inputs/l2_findings.md`. Without L2
findings, ask the user for the kernel, step label, TP, model and server
environment.

1. **Decoder.** ATT needs `librocprof-trace-decoder.so` on
   `ROCPROF_ATT_LIBRARY_PATH`, in `/opt/rocm/lib`, or under
   `/workspace/.cache/atom-profiling/rocprof-trace-decoder/0.1.6/opt/rocm/lib`.
   When none has it, ask, then download and unpack it there:
   ```
   D=/workspace/.cache/atom-profiling/rocprof-trace-decoder/0.1.6
   mkdir -p $D && curl -fsSL -o $D/d.tar.gz https://github.com/ROCm/rocprof-trace-decoder/releases/download/0.1.6/rocprof-trace-decoder-manylinux-2.28-0.1.6-Linux.tar.gz
   tar -xzf $D/d.tar.gz -C $D --strip-components=1
   ```
   Record a `download` and an `install` entry in `intrusions`, with the
   times the files were written when an earlier run installed it.
2. **GPUs.** `rocm-smi --showuse --showmemuse`: pick `<h>.tp` GPUs at 0%
   use and 0% VRAM, never the served instance's (its `HIP_VISIBLE_DEVICES`),
   whose memory still holds its weights. With fewer, stop and ask. `g0`, the
   first, runs rank 0. Recheck just before each launch; another user's job
   can arrive between runs.
3. **Environment.** `<h>.server_env` minus `ATOM_PROFILER_*`,
   `ATOM_MONO_TIMELINE` (unless the mono venue asks for it),
   `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`.
   A `<redacted>` value is re-read from `/proc/<server_pid>/environ` when
   that process still runs here, else asked for. Write it, one `NAME=value`
   per line and unquoted, to `artifacts/l3.env`, and run each command below
   as `env -i $(cat <run_dir>/artifacts/l3.env) ATOM_SHUTDOWN_TIMEOUT_S=600
   HIP_VISIBLE_DEVICES=<g0,g1,...> <command>`.
4. **One-step command.** `<one_step>` is `python3
   <skill-dir>/l3_one_step.py --model <model> -tp <h.tp> --enforce-eager
   --from-label '<h.step_regime>'`. It runs one `generate()` of that step's
   batch: a prefill label gives output length 1, a decode label prompts of
   corpus text and output length 16. The step L3 reads is the prefill, or
   every decode but the last.
5. **Counting run**, in `artifacts/rocprof_count/` as working directory:
   `rocprofv3 --kernel-trace -d . -o run_%pid% -- <one_step>`. Then
   ```
   python3 <skill-dir>/l3_att_summary.py count artifacts/rocprof_count \
     --kernel '<h.kernel>' --att-gpu-index <g0> --step-regime '<h.step_regime>' \
     [--grid <x,y,z> --block <x,y,z>]
   ```
   With the handoff's grid and block it prints N. When either is null,
   leave both out: it prints JSON with the launch holding the most of the
   name's time in the step (`grid`, `block`, `time_share`), its
   `vgpr_count`, `accum_vgpr_count`, `sgpr_count`, `lds_bytes`, and N as
   `iteration`. Use that grid and block from here on, and say in findings
   that the counting run chose them, with the time share.
6. **ATT and PMC run**, in `artifacts/rocprof/`:
   ```
   rocprofv3 --kernel-trace --kernel-include-regex '^<h.kernel, regex-escaped>$' \
     --kernel-iteration-range '[<N>]' \
     --att --att-gpu-index <g0> --att-library-path <decoder lib dir> \
     --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_INSTS_LDS SQ_INSTS_VMEM_RD \
           SQ_BUSY_CYCLES TCC_HIT_sum TCC_MISS_sum GRBM_GUI_ACTIVE \
     -d . -o run_%pid% -- <one_step>
   ```
   Start it in its own process group (`setsid`), note its wall time, and
   kill that group (`kill -- -<pgid>`) once it passes 900 s. A run that
   times out, exits non-zero or writes no `stats_ui_output_agent_*_dispatch_*.csv`
   is retried once into a fresh directory; a second failure stops: findings
   name both runs and their logs. Every `-o run_%pid%` matters: a shared
   name makes the exit-time decode fault and hang.
7. **Summary.**
   ```
   python3 <skill-dir>/l3_att_summary.py summary artifacts/rocprof \
     --kernel '<h.kernel>' --grid <x,y,z> --block <x,y,z> --att-gpu-index <g0> \
     --step-regime '<h.step_regime>' --per-call-us <h.per_call_ms x 1000> \
     --wall-s <wall> --out artifacts/l3_att_summary.json
   ```
   It writes the hotspots and stall classes of every stats CSV, and for
   rank 0's traced dispatch at that grid its counters, the consistency with
   L2 (untraced median in the step against `per_call_ms`, band 0.5x-2x) and
   the perturbation. Out of band, the verdict is unconfirmed: report both
   times. `recipes.md` (ATT, rocpd) says how to read each output.
8. **Roofline** (below), **verdict and findings** (below), venue `in_situ`.

## In-service venue

1. Output directory: `ROCPROF_OUTPUT_PATH` from `<h>.server_env`, else ask.
   A relative one (`.` from `-d .`) is resolved against
   `readlink /proc/<server_pid>/cwd` now, while the server runs. Record the
   resolved path and the server's `ROCPROF_KERNEL_FILTER_RANGE`,
   `ROCPROF_ADVANCED_THREAD_TRACE` and `ROCPROF_COUNTERS` in
   `run.tool_flags`. Never propose a range for a server: its dispatch count
   before a request depends on its load.
2. When the server's `ATOM_SHUTDOWN_TIMEOUT_S` is unset or below 600, warn
   in findings: ATOM may kill rank 0 before its exit-time ATT decode
   finishes, losing the CSVs.
3. Ask the user to stop the server and say when it has exited. Never stop it.
4. Copy rank 0's `stats_ui_output_agent_*_dispatch_*.csv`, its
   `ui_output_agent_*` directories and every `*_results.db` into
   `inputs/rocprof/`. `g0` is the GPU index rank 0 ran on, the first entry
   of the server's `HIP_VISIBLE_DEVICES`.
5. With a null grid, run `count inputs/rocprof --kernel '<h.kernel>'
   --att-gpu-index <g0>` without `--step-regime` for the launch with the
   most time. Then `summary inputs/rocprof` as in the in-situ step 7, without
   `--step-regime` and `--wall-s`.
6. When it fails with no traced dispatch, rank 0 traced none of that name,
   grid and block: list the traced dispatches (`recipes.md`, rocpd) in
   findings and run the in-situ venue instead.
7. Roofline, verdict and findings as below, venue `in_service`; no
   `intrusions` entry, since the server's owner started rocprofv3.

## Mono timeline

For ATOM's mono kernels, which stamp per-CTA phase times. The server, or an
in-situ run L3 launches, runs with `ATOM_MONO_TIMELINE=<prefix>` and
`--enforce-eager`, and writes `<prefix>_r<rank>_s<S>_<i>.pt` files. Copy
them into `inputs/mono/`. Point names are the comments that list the
timeline points in the kernel's source (Kimi-K3:
`atom/models/kimi_k3/mono/kernels/layer.py` under `atom_root()`), in index
order. Take every listed point, wherever the list continues: in Kimi-K3's
`layer.py` it starts above `TL_POINTS` and runs on through that line and the
one after it. The name count must equal the point dimension of the stamp
tensor (`torch.load(<file>).shape[-1]`); a point left unnamed shows as
`p<k>`.

```
python3 <skill-dir>/l3_mono_timeline.py inputs/mono/<prefix>_r*_s*_*.pt --points <n0,n1,...>
```

It writes `artifacts/l3_mono_<stem>.json.gz` per file. List them in
`pipeline.mono` and `viewers` (Perfetto UI). A phase that waits on another
rank shows as a long phase inside each CTA; compare it across ranks by
duration, never by timestamp, since each file is anchored on its own.

## Roofline

From `<h>.shapes` and the family, analytic FLOPs and bytes per dispatch
over the untraced median (`consistency.untraced_median_us`). A GEMM is
2·M·N·K FLOPs; bytes are the weights it reads (MXFP4: 0.5 byte per
element plus one scale byte per 32), plus activations in and out. For an
MoE GEMM, M is the routed rows, and the weights are read once per expert
the rows reach: at most `min(experts, routed rows)` experts, an upper
bound, said as such. Peaks for gfx942 MI308X, from `rocminfo` (80 CUs, max
clock 1850 MHz) and AMD's MI300X data sheet, the same CDNA 3 compute unit
(1307.4 TFLOPS dense BF16 over 304 CUs at 2100 MHz, 2048 FLOPs per CU per
clock; 5.3 TB/s HBM3):

| Peak | Value |
|---|---|
| dense BF16/FP16 MFMA | 80 x 1.85 GHz x 2048 = 303 TFLOPS |
| HBM bandwidth | 5.3 TB/s (MI300X's 8-stack HBM3; MI308X carries the same 192 GB) |
| ridge point | 57 FLOPs per byte |

Reference: [AMD Instinct MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf).
Write `pipeline.roofline` as `{flops, bytes, bytes_note, median_us,
tflops, tb_s, peak_tflops, peak_tb_s, intensity, ridge, side}`.

## Verdict and findings

The verdict is one of memory, compute, latency/occupancy,
synchronisation, launch/tail, chosen from the roofline side and its
fraction of peak, the top stall class, the instruction mix and
`sq_busy_share`, and wait phases from a mono or KTRACE timeline when there
is one. Cite at least two of these as `verdict.evidence`. Each direction
has `confidence` high or low.

The findings block (`layer` `l3`) holds `run` {venue, command (through
`redact_env()`), tool_flags (GPUs, N, the chosen launch and its source,
decoder path, counters), arch `gfx942`, consistency, perturbation},
`pipeline` {att: {stats_csv, hotspots (top stall rows), stall_share,
summary}, counters, roofline, and mono or ktrace when present}, `verdict`,
`directions`, `intrusions`, `viewers` (`artifacts/rocprof/ui_output_agent_*`
in ROCprof Compute Viewer, the l3_att_summary.json, any timeline). Then
`python3 <repo>/tools/accept.py l3 <run_dir>`. When two or more layers have
run in this session, tell the user that `atom-profiling-overview` can put
them on one page.

## KTRACE

FlyDSL's in-kernel wave tracing, for a kernel whose routing row says
KTRACE yes; it is off unless one of its modes applies. Read
`<skill-dir>/ktrace.md` before using it: annotation rules, the runs,
buffer sizing, step selection, the view, findings and proposals.

- **Probe**, the agent's choice, never required: when the verdict hinges on
  how time splits between the kernel's phases, on wave or role imbalance
  (fused, persistent or producer/consumer kernels), or ATT's perturbation is
  out of band. Not using it needs no justification.
- **Panorama**, only when the user asks for it: every phase on every block,
  with the panorama view and executable proposals. Never escalate a probe
  to it.

In situ is the default: the in-situ venue's steps 2-4 (GPUs, environment,
one-step command), then `ktrace.md`'s runs in place of the counting and ATT
runs, in a run directory of its own, since KTRACE and ATT never share a
run. Its standalone form serves fast iteration and A/B of a proposal.

## Standalone venue

Use it when the user asks for a repro outside ATOM; a FlyDSL kernel's
phases standalone follow `ktrace.md` (Standalone venue). Run on one GPU
that `rocm-smi` shows idle (`HIP_VISIBLE_DEVICES=<g>`).

1. Route the kernel and run its repro entry with the `PYTHONPATH` from the
   handoff's `server_env`, so it imports the aiter and FlyDSL the server
   did (ask the user for it without a handoff), under `rocprofv3
   --kernel-trace --stats -d <run_dir>/artifacts/rocprof -o repro
   --output-format csv -- <repro>`, and check name and grid.
2. Write findings with venue `standalone`: `run.command` the repro command
   line, `run.tool_flags` the rocprofv3 settings, `run.consistency` the
   name and grid check against L2 (null without a handoff),
   `run.perturbation` null. Base the verdict on the stats.
3. `python3 <repo>/tools/accept.py l3 <run_dir>`. When two or more layers
   have run in this session, tell the user that `atom-profiling-overview`
   can put them on one page.
