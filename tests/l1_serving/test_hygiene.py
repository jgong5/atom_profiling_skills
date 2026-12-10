# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The public skill carries no private deployment's names, hosts, run names or calibration evidence."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TREES = [ROOT / "skills", ROOT / "docs", ROOT / "shared", ROOT / "tools", ROOT / "tests", ROOT / ".claude-plugin",
         ROOT / "README.md"]
# words joined at run time, so this file never matches itself
DENY = [
    "camp" + "aign", "pit" + "2", "mini" + "max", "yu" + "hua", "share" + "_nfs", "router" + "-rca", "s7" + "-vs-1e",
    "spec" + "-zh", "spec" + " gap", "t11" + r"\.md", "healthy" + " points", "1P2D" + " knee", "cost" + "_compare",
    r"\bC" + r"(?:640|720)\b", r"\bm3(?:\.1)?\b", r"-g\d" + r"\d\b", r"\(g\d" + r"\d\)", r"g\d\d" + "-style",
    "readout" + " §", "§" + "1d", r"\bB2\b (?:at|464)",
    # private analysis and script names, host-style example names, the metrics PR before it had a number
    "analysis" + r"-\d{4}", "refute" + "-", r"\bmatch" + r"\.py\b", r"\bstage_fit" + r"\.py\b", "sysprof" + r" T\d",
    r"\bhost" + r"\d\b", "engine" + "-metrics PR",
    # private task numbers used as labels in user-visible text
    r"\bT1" + r" fit\b", r"\bT10" + r" (?:index|excess|reference)\b", r"\bT11" + r"\b", r"\(T9" + r"\)",
    r"\bT9" + r" args\b",
    # a threshold's calibration evidence from a private workload (its label says "calibrated on one workload")
    "where retention" + " sufficed",
    # field and thread names of a private engine build's logs (the overlay ships none)
    "dispatch_to" + "_get", "settle" + "_ms", "pp-load" + "-fanout", r"\bwait" + r"_event\b",
]
PATTERN = re.compile("|".join(f"(?:{w})" for w in DENY), re.IGNORECASE)
SUFFIXES = (".py", ".sql", ".md", ".toml", ".json", ".sh")


def _files():
    for tree in TREES:
        for p in sorted(tree.rglob("*")) if tree.is_dir() else [tree]:
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in SUFFIXES and p != Path(__file__):
                yield p


def test_no_private_names_in_the_public_trees():
    hits = []
    for p in _files():
        for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if m := PATTERN.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{n}: {m.group(0)!r}")
    assert not hits, "\n".join(hits)


def test_the_deny_list_catches_what_was_removed():
    for text in ("the " + "camp" + "aign's run", "(analysis-" + "1204 segments)", "refute" + "-producer/match.py",
                 "Producer stage time (sysprof " + "T1)", '"P-host' + '1"', "the ROCm/ATOM engine" + "-metrics PR (open)",
                 "settle" + "_ms=3.1", "thread pp-load" + "-fanout-0", "no " + "T1 fit", "Args (T" + "9)",
                 "(held 0.76-0.80 where retention" + " sufficed, minus 0.03)"):
        assert PATTERN.search(text), text
    for text in ("ROCm/ATOM#4369 (open)", '"P-<host>"', "host-a", "match_window", "a stage_fit of", "--window T0:T1"):
        assert not PATTERN.search(text), text
