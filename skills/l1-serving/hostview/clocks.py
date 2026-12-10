# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One clock path. A host's offset is its clock minus the recorder's (``atomprof.clock_offset``'s sign), measured at
the recording's start and again once its collectors and observers stopped (run.json ``hosts[].clock.start`` and
``.end``). The value applied is the mean of the two, and ``shift`` is the one function that gives it: a stamp ``t`` of
that host is ``t - shift`` on the reference clock. Stdlib only."""

from __future__ import annotations

DRIFT_US = 1000.0  # start and end offsets further apart than this (or measured to worse): a warning


def table(hosts: list[dict]) -> dict[str, dict]:
    """host -> {start_us, end_us, drift_us, uncertainty_us, offset_s (applied: the mean), warning (when they moved
    more than DRIFT_US or were measured to worse)} for each host of run.json's ``hosts`` with an offset."""
    out = {}
    for h in hosts:
        c = h.get("clock") or {}
        rows = [c[k] for k in ("start", "end") if isinstance(c.get(k), dict) and c[k].get("offset_us") is not None]
        if not rows:
            continue
        us = [float(r["offset_us"]) for r in rows]
        t = {"start_us": us[0], "end_us": us[-1], "drift_us": us[-1] - us[0],
             "uncertainty_us": max(float(r.get("uncertainty_us") or 0.0) for r in rows),
             "offset_s": sum(us) / len(us) / 1e6}
        if abs(t["drift_us"]) > DRIFT_US or t["uncertainty_us"] > DRIFT_US:
            t["warning"] = (f"clock of {h['name']} moved {t['drift_us'] / 1e3:+.1f} ms between the run's start and end "
                            f"(offsets measured to +/- {t['uncertainty_us']:.0f} us): its streams are placed to that "
                            "error")
        out[h["name"]] = t
    return out


def shift(hosts: list[dict], host: str | None) -> float:
    """Seconds a stamp of ``host`` is ahead of the reference clock: the mean of its measured offsets; 0 for no host
    or one without an offset."""
    return table(hosts).get(host, {}).get("offset_s", 0.0) if host else 0.0
