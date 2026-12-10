# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sysprof harness, ``python -m hostview profile ...``: a run directory recorded over the user's own servers and
AIPerf with this skill alone; it never starts a server or AIPerf.

Procedure: ``profile init`` drafts a spec (``spec``: TOML, [[host]] / [[node]] exec prefixes, [[server]] roles and
URLs) and prints the analysis dependency rows; ``profile plan`` prints what will start and the intrusions, and exits
3 until the gate is confirmed; ``profile observe --point P --confirm`` installs the runtime, runs the pre-check (the
GPUs each server takes, the disk budget, the preconditions, no process signalled) and records the collectors over
the user's AIPerf profiling phase (``driver``);
``profile status`` follows it; ``profile down`` stops it; ``profile analyze`` exports the point and writes its card
and verdict (``analyze``).

The run directory is the contract ``atom.sysprof.runsrc.SkillRun`` reads: run.json (schema atom.sysprof.run/1),
launch/<name>.json, hosts/<host>.json, telemetry/, sysprof/<node>/, points/<P>/ (aiperf/, logs/<server>.log,
sysprof-point.json), artifacts/<P>/, findings.md.
"""
