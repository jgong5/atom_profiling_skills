# L3 reading recipes

How to produce and read each native output of the kernel-pipeline layer.
KTRACE's outputs are read as `ktrace.md` (Reading the outputs) says.

## ATT

rocprofv3 `--att` writes, for each dispatch it traced on the
`--att-gpu-index` GPU, decoded at process exit:

- `stats_ui_output_agent_<a>_dispatch_<d>.csv`, one row per instruction:
  `CodeObj, Vaddr, Instruction, Hitcount, Latency, Stall, Idle, Source`.
  `Hitcount` is how many times waves issued it, `Latency` its cycles from
  issue to completion summed over hits, `Stall` the cycles waves waited to
  issue it, `Idle` the cycles with no wave issuing. Rows whose
  `Instruction` starts with `;` label a symbol. `<d>` is rocpd's
  `dispatch_id`.
- `ui_output_agent_<a>_dispatch_<d>/`, per-wave instruction timelines for
  ROCprof Compute Viewer; its JSON layout is undocumented, so read the CSV.

`l3_att_summary.py summary` reduces each CSV to the top instructions by
stall and by latency and the stall share per instruction class
(`s_waitcnt`, `s_barrier`, VALU, MFMA, LDS, VMEM, scalar). Reading it: a
`s_waitcnt vmcnt(n)` on top means waves wait for global loads (memory
latency or bandwidth); `lgkmcnt` for LDS or scalar loads; `s_barrier` for
the slowest wave of a workgroup; a VALU or MFMA class on top means issue
pressure. `Source` maps a row to the kernel's source line when the code
object carries line info.

Two dispatches can be traced when `--kernel-iteration-range [N]` reaches
the N-th dispatch of two `kernel_id`s of the same name; the summary picks
the one at the given grid.

## rocpd

Each process writes `run_<pid>_results.db`, SQLite; read it with
`sqlite3` or Python's `sqlite3` module. Rank 0's db is the one whose
`kernels.agent_type_index` is the `--att-gpu-index` GPU.

- `kernels`: one row per dispatch with `dispatch_id`, `kernel_id`, `name`,
  `start`, `end`, `duration` (ns), `grid_x/y/z` in work-items,
  `workgroup_x/y/z`, `vgpr_count`, `accum_vgpr_count`, `sgpr_count`,
  `lds_size`. Workgroups are `grid_x / workgroup_x`.
- `pmc_events`: `dispatch_id`, `counter_name`, `counter_value`, one row per
  counter instance; sum the instances of a counter for the dispatch.

```sql
-- the dispatches ATT traced, by name and launch
SELECT dispatch_id, name, grid_x / workgroup_x AS wg, workgroup_x, duration
FROM kernels WHERE dispatch_id IN (SELECT DISTINCT dispatch_id FROM pmc_events);
-- a kernel's launches and their time
SELECT grid_x / workgroup_x, workgroup_x, COUNT(*), SUM(duration) / 1e3 AS us
FROM kernels WHERE name = '<kernel>' GROUP BY 1, 2 ORDER BY 4 DESC;
```

Derived counters as `summary` reports them: `l2_hit_rate` is
`TCC_HIT_sum / (TCC_HIT_sum + TCC_MISS_sum)`; `sq_busy_share` the mean
`SQ_BUSY_CYCLES` per instance over the mean `GRBM_GUI_ACTIVE`, how much of
the GPU's active time the shader sequencers had waves; `inst_mix` the
shares of VALU, MFMA, LDS and VMEM-read instructions. `SQ_WAVES` counts the
waves launched.

## Mono timeline

`l3_mono_timeline.py` turns each `<prefix>_r<rank>_s<S>_<i>.pt` into
`artifacts/l3_mono_<stem>.json.gz`: one process per rank and layer
(`r<rank> L<layer>`), one thread per CTA, one slice per phase, named after
the point that ends it. Open it in Perfetto UI. Stamps are `s_memrealtime`
at 100 MHz, so a phase under 10 ns shows as zero. A point a CTA never
reached is skipped, so the next slice spans both phases. Each file is
placed at its own mtime: compare phases across ranks by duration only.
