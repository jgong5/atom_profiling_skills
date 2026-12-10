# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sysprof harness, ``python -m hostview profile ...``: a run directory recorded end to end from ROCm/ATOM
main, AIPerf and this skill alone.

Procedure: ``profile init`` drafts a spec (``spec``: TOML, [[host]] / [[node]] exec prefixes, [[server]] roles and
URLs, [load] the AIPerf workload, [sweep] the concurrencies); ``profile plan`` prints what will start, the GPUs each
server takes, the time and disk budgets and the intrusions, and exits 3 until the gate is confirmed; ``profile check``
reads the preconditions without signalling any process; ``profile run --confirm [--detach]`` records (``driver``);
``profile status`` follows it; ``profile down`` stops it; ``profile analyze`` exports each point and writes its card
and verdict (``analyze``). Modes: observe (the user's servers and AIPerf), attach (the user's servers, the harness's
AIPerf and stop rules), launch (the harness starts the user's launch commands with the hook env and tears them down).

The run directory is the contract ``atom.sysprof.runsrc.SkillRun`` reads: run.json (schema atom.sysprof.run/1),
launch/<name>.json, hosts/<host>.json, telemetry/, sysprof/<node>/, points/<P>/ (aiperf/, logs/<server>.log,
sysprof-point.json), sweep.json / sweep.md, artifacts/<P>/, findings.md. Site leasing plugs in through the optional
gate.acquire / check / release commands; the skill ships none.
"""
