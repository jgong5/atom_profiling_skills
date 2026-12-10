# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What a trace measured and what it could not: coverage families, their exact status texts, and the
``atom.coverage`` instants an importer writes (stdlib only).

An entry is ``'<family> <scope>'`` -> ``'present'`` or a status text of the vocabulary below; the instant's args are
family, scope, status, key (the vocabulary's key, '' when present) and measured. Every absent input has one; the
card and the verdict read them instead of a silent 0 or pass.

  M-PR    not measured: needs <metric or module> (<ATOM change>); <cause>
  M-SCR   not measured: no /metrics scrape of <target> (<scraper not run | target down N of M rounds>)
  M-NODE  not recorded: no node sampler on <host>
  M-GPU   not measured: GPUs of <node> not identified (<n> nodes on host <h>; give gpus in the spec)
  M-HOOK  not measured: <server> not launched with the sysprof hook env (or: launched with it, but no process of its
          node opened a drain file)
  M-AUS   not measured: no stack samples (austin <not configured | failed: <reason>>)
  M-REC   not measured: no AIPerf records for point <P>
  M-LOG   not measured: no log for <server> (<path not given | not readable | stdout is a pipe | ATOM_LOG_MORE format>)
  M-DT    not measured: device timer off on <server> (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)
  M-OFF   not measured: OFFLOAD_PROFILE off on <server>
  M-IA    not measured: interactivity.py not found in <root> (non-checkout install); AIPerf total_token_throughput
          shown instead
  M-NA    not applicable: <reason>

Engine metric families: each family's metric names, the ATOM change that brings them and the server roles that
export them. The cause depends on the scrape (``scrape_cause``): the skill's scraper keeps every ``atom:`` series (its
keep-list version is in targets.json), so a family absent there is one the build does not export; a kit's scrape
(a kit run, or one convert-kit wrote: keep 'kit') may have dropped it.
"""

from __future__ import annotations

ENGINE_CHANGE = "ROCm/ATOM#4369 (open)"
ENGINE: dict[str, tuple[tuple[str, ...], str, tuple[str, ...]]] = {
    "pp-stage": (("atom:pp_stage_seconds_total", "atom:pp_stage_steps_total"), ENGINE_CHANGE, ("prefill",)),
    "pd-send-phase": (("atom:pd_send_phase_seconds",), ENGINE_CHANGE, ("prefill",)),
    "deferred-free": (("atom:requests_deferred_free_seconds_total",), ENGINE_CHANGE, ("prefill",)),
    "prefill-admission": (("atom:prefill_admission_stops_total", "atom:prefill_admission_gate_seconds_total"),
                          ENGINE_CHANGE, ("prefill",)),
    "gc-pause": (("atom:gc_pause_seconds",), ENGINE_CHANGE, ("prefill", "decode", "standalone")),
    "forward-steps": (("atom:forward_steps_total",),
                      'not ported to ATOM main; atom:decode_batch_size_count{dp_rank="0"} stands in',
                      ("decode", "standalone")),
}
CAUSE_SKILL = "this ATOM build does not export it"
CAUSE_SCRAPE = "absent from the scrape"
CAUSE_KIT = "absent from the scrape: the engine build lacks it or the kit's keep-list drops it"
FAMILY_KEY = {
    "records": "M-REC", "scrape": "M-SCR", "node telemetry": "M-NODE", "gpus": "M-GPU", "hook": "M-HOOK",
    "stacks": "M-AUS", "log": "M-LOG", "device timer": "M-DT", "offload profile": "M-OFF", "interactivity": "M-IA",
    "store lookups": "M-LOG", "clock": "", "tracepoints": "M-PR", **dict.fromkeys(ENGINE, "M-PR"),
}
# A P->D send's queue wait or write that neither the spans (a pd-send child's listener) nor the tracepoints give
PD_SEND_UNMEASURED = "not measured: needs ROCm/ATOM#4348 tracepoints or ROCm/ATOM#4369 pd_send_phase_seconds"
# A run whose trace holds no engine tracepoint note (export-run writes it as the 'tracepoints' family)
TP_UNMEASURED = ("not measured: needs atom.utils.tracepoints (ROCm/ATOM#4348 (open)); no tracepoint note in this trace "
                 "(an ATOM build without it, a server without the hook env, or ATOM_SYSPROF_TP=0)")


def has(names: set[str], metric: str) -> bool:
    """A metric among scraped series names: itself, or its _sum / _count / _bucket / _total series."""
    return metric in names or any(n.startswith(metric + "_") for n in names)


def engine_status(family: str, names: set[str], cause: str) -> str:
    """'present', or M-PR naming the family's metrics the scrape lacks."""
    metrics, change, _roles = ENGINE[family]
    missing = [m for m in metrics if not has(names, m)]
    return "present" if not missing else f"not measured: needs {', '.join(missing)} ({change}); {cause}"


def scrape_cause(keep) -> str:
    """Why a series is absent from a target's scrape, by the keep-list it was taken with (targets.json keep)."""
    return CAUSE_SCRAPE if not keep else CAUSE_KIT if str(keep).startswith("kit") else CAUSE_SKILL


def device_timer_status(server: str, names: set[str], steps_moved: bool, cause: str = CAUSE_SKILL) -> str:
    """M-DT when the scheduler's batch counters move and no atom:gpu_forward_seconds series exists (the timer's
    default is off; a kit's keep-list may also have dropped it); 'present' otherwise."""
    if not steps_moved or has(names, "atom:gpu_forward_seconds"):
        return "present"
    if cause == CAUSE_KIT:
        return f"not measured: device timer off on {server} or atom:gpu_forward_seconds dropped ({cause})"
    return f"not measured: device timer off on {server} (set ATOM_ENABLE_METRICS_DEVICE_TIMER=1)"


def split(entry: str) -> tuple[str, str]:
    """'<family> <scope>' -> (family, scope), by the longest known family."""
    fam = max((f for f in FAMILY_KEY if entry == f or entry.startswith(f + " ")), key=len, default=entry)
    return fam, entry[len(fam):].strip()


def instants(entries: dict[str, str]) -> list[dict]:
    """The atom.coverage instants' args, sorted by family and scope."""
    out = []
    for k, status in entries.items():
        fam, scope = split(k)
        ok = status.startswith("present")
        key = ("" if ok else "M-NA" if status.startswith("not applicable") else
               "M-SCR" if status.startswith("not measured: no /metrics scrape") else FAMILY_KEY.get(fam, ""))
        out.append({"family": fam, "scope": scope, "status": status, "key": key, "measured": ok})
    return sorted(out, key=lambda a: (a["family"], a["scope"]))


def write(w, track: int, ts_ns: int, entries: dict[str, str]) -> None:
    """One 'atom.coverage' instant per entry on ``track``."""
    for args in instants(entries):
        w.instant(track, ts_ns, "atom.coverage", args)
