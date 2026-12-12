# Project principles

These add to the agent-team default principles; nothing here overrides one of them.

## Observe; only L3 launches
L1 and L2 never start or restart a service: they read what a running deployment already emits, and L2 only toggles the profiler the server was launched with. L3 alone launches processes, because its tools (ATT, PMC, mono timeline) can only be set at launch.
L1's host view starts only its out-of-process collectors (node sampler, `/metrics` scraper, thread and stack samplers), which are its measurement, after the user's consent. Its span mode needs a hook armed at interpreter start: the skill prints the environment and the user restarts the servers.
Source: requirement Goals 2-4 and Non-goals; the L1 host view requirement (#83).

## No host-side cost by default
Nothing a skill turns on by default adds op-level or host-side recording to a service: no per-step boxes in L1, no shape/stack/memory recording in L2. Such data is used when the deployment already has it, derived when it can be, and otherwise asked for.
L1's default host view records out of process only; the in-process hook and any sampler whose cost is not measured as negligible are the user's opt-in, with their measured cost stated.
Source: requirement Goals 2-3 and Non-goals; the L1 host view requirement (#83).

## Native outputs, converters only for human eyes
Agents read each tool's own output format through a reading recipe. A converter is written only when humans would otherwise have no timeline to open, and what it writes follows the shared naming convention on Unix-epoch microseconds.
When a tool's native output is binary and readable only through a query engine -- the host view's hook drain files, stack samples and collector telemetry -- the tool and its exporter count as one tool: its native output is the one Perfetto trace it writes (epoch nanoseconds, `.pftrace.gz`); agents read it through PerfettoSQL and humans open the same file.
Source: requirement Goal 5 and Non-goals; the L1 host view requirement (#83).

## Profile, don't provision
The skills assume the user already holds the GPUs and nodes to measure and runs the load to explain. Acquiring and releasing resources, load sweeps and starting servers are not a profiling skill's job.
Source: the L1 host view requirement (#83).

## Reference ATOM, never copy it
Facts about ATOM -- launch flags, record_function labels, CI scripts, the capture-trace skill -- are read from the ATOM checkout `import atom` loads, at run time, with a short fallback summary in case a file moves.
Source: requirement Goal 5.

## Ask before touching shared state
Opening a profiler window on a shared service, downloading a binary or installing a package happens only after the user agrees, unless the task already authorises it; every intrusion is recorded in findings with the interval it disturbed.
Source: requirement Goals 3-4.

## Upstream defects are measured, not blocking
Defects in ATOM or its dependencies (Mooncake, aiter, rocprofv3) do not block this project's work: the skills measure and report them, a run's findings count them, and each gets an upstream issue labeled `agent-team/backlog` for the owner to raise. A profiling skill's job is to show what the deployment does, failures included, and this project cannot fix upstream code. Precedents: #12, #48, #49.
Source: [owner Ruling on #46](https://github.com/jgong5/atom_profiling_skills/issues/46#issuecomment-7360367240).

## Keep what users already see
No change removes, as a side effect, a function, CLI command, check row, verdict branch, note, or detail on a timeline or card. Whatever loses its input gets a new input. A change for cost or speed that drops existing detail is a regression; a removal happens only when a requirement or Ruling names it. Precedent: #197, reverted by #198.
Source: the [owner decision on #139](https://github.com/jgong5/atom_profiling_skills/issues/139) ("no existing function is removed") and the [owner Ruling on #115](https://github.com/jgong5/atom_profiling_skills/issues/115#issuecomment-7648138005).
