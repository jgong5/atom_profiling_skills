# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run exporter: a run's kit files and per-node sysprof dirs -> one Perfetto trace.

``nodedir`` reads one ``<RUN>/sysprof/<host>/`` dir (contract section 2),
``naming`` turns a process record into its trace name and labels (section 4),
``process`` writes one process's threads, spans, GC, samples and CPU counters,
``run`` assembles the run (``python -m hostview export-run``).
"""
