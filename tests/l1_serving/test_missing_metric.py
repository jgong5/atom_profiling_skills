# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Inputs ATOM lacks: `hostview analyze` on the skill run without each family ROCm/ATOM#4369 adds, and without
tracepoints, names each in the card's 'not measured' rows and host.json's missing inputs with its coverage status,
and no verdict criterion that needs it and has no value passes."""

import gzip
import json

import pytest

import host_fixture as sf
from hostview import coverage as cov
from hostview import criteria as cr
from test_parity import _need_tp

FAMILIES = [f for f, (_m, change, _r) in cov.ENGINE.items() if "ROCm/ATOM#4369" in change]


def _analyze(run) -> tuple[dict, dict, str]:
    """(host.json, verdict.json, card.md) of ``hostview analyze`` on the recording ``run``."""
    from hostview import analyze

    assert analyze.analyze(run)["status"] == "ok"
    art = run.parent / "artifacts" / "host"
    return (json.loads((art / "host.json").read_text()), json.loads((art / "verdict.json").read_text()),
            (art / "card.md").read_text())


@pytest.fixture(scope="module")
def every_family(tmp_path_factory):
    """The skill run with every ROCm/ATOM#4369 family, analyzed: the control."""
    _need_tp()
    return _analyze(sf.build(tmp_path_factory.mktemp("every-family") / "runs", pr=True))


def test_missing_metric_only_what_the_scrape_lacks_is_named(every_family):
    """The fixture scrapes the admission stops without their gate seconds: only that metric is named."""
    host, _, card = every_family
    status = ("not measured: needs atom:prefill_admission_gate_seconds_total (ROCm/ATOM#4369 (open)); "
              f"{cov.CAUSE_SKILL}")
    assert [m for m in host["missing"] if m["input"].split(" ")[0] in FAMILIES] == [
        {"input": "prefill-admission prefill", "status": status}]
    assert [f for f in FAMILIES if f"| {f} (" in card] == ["prefill-admission"]


def test_missing_metric_without_tracepoints(every_family):
    """No tracepoint note in the trace: the card and host.json give ROCm/ATOM#4348's status."""
    host, _, card = every_family
    assert {"input": "tracepoints", "status": cov.TP_UNMEASURED} in host["missing"]
    assert f"| tracepoints | M-PR | {cov.TP_UNMEASURED} |" in card


@pytest.mark.parametrize("family", FAMILIES)
def test_missing_metric_each_family_reads_its_status(tmp_path, family):
    _need_tp()
    metrics, change, roles = cov.ENGINE[family]
    run = sf.build(tmp_path / "runs", pr=True)
    scrape = run / "telemetry" / "scrape.jsonl.gz"
    with gzip.open(scrape, "rt") as f:
        rows = [json.loads(x) for x in f]
    for r in rows:
        if "m" in r:
            r["m"] = {k: v for k, v in r["m"].items() if not any(cov.has({k.split("{")[0]}, m) for m in metrics)}
    scrape.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    host, vj, card = _analyze(run)

    status = f"not measured: needs {', '.join(metrics)} ({change}); {cov.CAUSE_SKILL}"
    scopes = sorted(name for name, t in json.loads((run / "telemetry" / "targets.json").read_text()).items()
                    if t["role"] in roles)
    assert [m for m in host["missing"] if m["input"].split(" ")[0] == family] == [
        {"input": f"{family} {s}", "status": status} for s in scopes]
    assert f"| {family} ({', '.join(scopes)}) | M-PR | {status} |" in card
    need = {r.id for r in cr.CRITERIA if family in r.needs}
    unmade = [c for c in vj["criteria"] if c["id"] in need and c["value"] is None]
    assert [c for c in unmade if c["pass"] is not None or c["status"] == "pass" or not c["note"]] == []
