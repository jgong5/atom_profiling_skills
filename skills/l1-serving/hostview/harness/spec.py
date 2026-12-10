# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The profile spec (schema ``atom.sysprof.spec/1``, TOML read with tomllib): what to observe, load or launch, where,
and through which exec prefixes. Stdlib only.

``load(path)`` returns the spec as plain dicts with every default filled in, or raises SpecError listing each problem.
Tables: [run] [gate] [record] [teardown] [load] [sweep], arrays [[host]] [[node]] [[server]] ([[server.part]])
[[service]] [[launcher]], one [router]. Unknown keys are refused, so a typo never runs as a default. ``resolve``
expands ``{utc}`` in the run dirs. ``dump`` writes a spec back as TOML (``profile init`` and the run's redacted copy).
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
import tomllib
from pathlib import Path

SCHEMA = "atom.sysprof.spec/1"
MODES = ("observe", "attach", "launch")
ROLES = {"prefill": "prefill", "decode": "decode", "standalone": "standalone", "aggregated": "standalone"}
# AIPerf flags the harness sets per point; --artifact-dir is --output-artifact-dir's alias (AIPerf cli_config)
FORCED = ("--output-artifact-dir", "--artifact-dir", "--concurrency", "--benchmark-duration", "--slice-duration",
          "--url")
NAME = re.compile(r"[A-Za-z0-9_.@%+-]+")
SECRET = re.compile("TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)  # shared/conventions.md redaction rule
RESERVED_HOSTS = ("scrape",)  # the scraper's record label in <run>/agent/

DEFAULTS: dict[str, dict] = {
    "run": {"dir": "atomprof_runs/sysprof-{utc}", "mode": "attach", "analyze": "after", "spans_root": "",
            "shared_fs": True, "python": "python3", "analysis_memory": "8G"},
    "gate": {"confirm": "ask", "authority": "", "max_hours": 4.0, "acquire": [], "check": [], "release": [],
             "on_held_vram": "hold"},
    "record": {"roles": "", "austin": "", "rates": "pp_head=100,pp_stage=20,runner=20,pd_send=5,engine_core=50",
               "scrape": True, "scrape_interval_s": 10.0, "mooncake": False, "node_telemetry": "host",
               "gpuclk": True, "tail_s": 30.0, "cut": "auto", "title_prefix": "ATOM", "watch": ""},
    "teardown": {"weight_cache": "report", "grace_s": 10.0},
    "load": {"node": "", "url": "", "aiperf": ["aiperf"], "args": [], "warmup": [], "env": {}, "duration_s": 1200.0,
             "slack_s": 1800.0, "watchdog_s": 1200.0, "abort_grace_s": 120.0, "poll_s": 5.0},
    "sweep": {"concurrency": [], "tpot_p90_limit_ms": 0.0, "min_gain": 0.03, "flat_points": 2, "max_error_rate": 0.10,
              "on_errors": "stop"},
}
CHOICES = {("run", "mode"): MODES, ("run", "analyze"): ("after", "bg", "off"), ("gate", "confirm"): ("ask", "given"),
           ("gate", "on_held_vram"): ("hold", "release"), ("record", "node_telemetry"): ("host", "container", "off"),
           ("teardown", "weight_cache"): ("report",), ("sweep", "on_errors"): ("stop", "continue")}
KEYS = {
    "host": {"name", "exec", "python", "run_dir", "sysfs", "procfs"},
    "node": {"name", "host", "exec", "python", "run_dir", "sysfs", "procfs"},
    "server": {"name", "role", "node", "url", "gpus", "log", "log_exec", "env", "launch", "cwd", "ready",
               "ready_timeout_s", "ready_poll_s", "part"},
    "part": {"node", "launch", "url", "env", "cwd"},
    "router": {"name", "node", "url", "metrics", "log", "log_exec", "launch", "env", "cwd", "ready_timeout_s",
               "ready_poll_s"},
    "service": {"name", "node", "url", "metrics", "kind", "log", "log_exec", "launch", "env", "cwd", "ready_timeout_s",
                "ready_poll_s"},
    "launcher": {"name", "node", "launch", "env", "cwd", "ready_timeout_s", "ready_poll_s"},
}
TOP = {"schema", "run", "gate", "record", "teardown", "load", "sweep", "host", "node", "server", "router", "service",
       "launcher"}


class SpecError(ValueError):
    """Every problem of a spec, one per line."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def _strs(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def forced_flags(argv: list[str]) -> list[str]:
    """The flags of ``argv`` the harness sets itself (FORCED, ``--flag value`` or ``--flag=value``)."""
    return [x for x in argv if x.split("=", 1)[0] in FORCED]


def port_of(url: str | None) -> int | None:
    m = re.match(r"^(\w+)://[^/:]+(?::(\d+))?", url or "")
    if not m:
        return None
    return int(m[2]) if m[2] else (443 if m[1] == "https" else 80)


def parse(data: dict) -> dict:
    """The spec of a parsed TOML document with defaults filled in; SpecError listing every problem."""
    problems: list[str] = []
    out: dict = {}
    if data.get("schema", SCHEMA) != SCHEMA:
        problems.append(f"schema: {data.get('schema')!r}, not {SCHEMA}")
    for k in sorted(set(data) - TOP):
        problems.append(f"unknown table or key {k!r}")
    for table, dflt in DEFAULTS.items():
        got = data.get(table, {})
        if not isinstance(got, dict):
            problems.append(f"[{table}]: a table")
            got = {}
        for k in sorted(set(got) - set(dflt)):
            problems.append(f"[{table}] unknown key {k!r}")
        t = copy.deepcopy(dflt)
        for k, v in got.items():
            if k in dflt:
                ok, v = _typed(dflt[k], k, v)
                if ok:
                    t[k] = v
                else:
                    want = dflt[k]
                    problems.append(f"[{table}] {k}: {v!r} is not a {type(want).__name__}"
                                    + (" of strings" if isinstance(want, (list, dict)) else ""))
        out[table] = t
    for (table, k), allowed in CHOICES.items():
        if out[table][k] not in allowed:
            why = (" (report only: a weight-cache shutdown acts on every daemon of the user on the machine)"
                   if k == "weight_cache" else "")
            problems.append(f"[{table}] {k} = {out[table][k]!r}: one of {', '.join(allowed)}{why}")
    for key, rows in (("host", "hosts"), ("node", "nodes"), ("server", "servers"), ("service", "services"),
                      ("launcher", "launchers")):
        out[rows] = _rows(data, key, problems)
    r = data.get("router")
    if r is not None and not isinstance(r, dict):
        problems.append("[router]: a table")
        r = None
    out["router"] = _row(r, "router", problems) if r else None
    _fill(out, problems)
    if problems:
        raise SpecError(problems)
    return out


def _typed(want, k: str, v) -> tuple[bool, object]:
    if isinstance(want, bool):
        return isinstance(v, bool), v
    if isinstance(want, float):
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        return ok, float(v) if ok else v
    if isinstance(want, int):
        return isinstance(v, int) and not isinstance(v, bool), v
    if isinstance(want, list):
        if k == "concurrency":
            return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in v), v
        return _strs(v), v
    if isinstance(want, dict):
        return isinstance(v, dict) and all(isinstance(x, str) for x in v.values()), v
    return isinstance(v, str), v


def _rows(data: dict, key: str, problems: list[str]) -> list[dict]:
    rows = data.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        problems.append(f"[[{key}]]: an array of tables")
        return []
    return [_row(r, key, problems) for r in rows]


def _row(r: dict, kind: str, problems: list[str]) -> dict:
    where = f"[[{kind}]] {r.get('name') or ''}".rstrip()
    for k in sorted(set(r) - KEYS[kind]):
        problems.append(f"{where}: unknown key {k!r}")
    out = dict(r)
    for k in ("exec", "launch", "log_exec", "gpus"):
        if k in out and not _strs(out[k]):
            problems.append(f"{where}: {k} must be a list of strings")
    if "env" in out and not (isinstance(out["env"], dict) and all(isinstance(v, str) for v in out["env"].values())):
        problems.append(f"{where}: env must be a table of strings")
    for k in ("name", "host", "node", "url", "metrics", "log", "role", "python", "run_dir", "sysfs", "procfs", "cwd",
              "ready", "kind"):
        if k in out and not isinstance(out[k], str):
            problems.append(f"{where}: {k} must be a string")
    if "part" in out:
        parts = out["part"]
        if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
            problems.append(f"{where}: [[server.part]] must be an array of tables")
            out["part"] = []
        else:
            out["part"] = [_row(p, "part", problems) for p in parts]
    return out


def _fill(s: dict, problems: list[str]) -> None:
    """Defaults that depend on other tables, and the cross-table checks."""
    mode = s["run"]["mode"]
    if not s["hosts"]:
        s["hosts"] = [{"name": "local", "exec": []}]
    for h in s["hosts"]:
        h.setdefault("exec", [])
        h.setdefault("python", s["run"]["python"])
        h.setdefault("run_dir", s["run"]["dir"])
    hosts = {h.get("name"): h for h in s["hosts"]}
    if not s["nodes"]:
        s["nodes"] = [{"name": h["name"], "host": h["name"]} for h in s["hosts"]]
    for n in s["nodes"]:
        if "host" not in n and len(s["hosts"]) == 1:
            n["host"] = s["hosts"][0]["name"]
        h = hosts.get(n.get("host"), {})
        n.setdefault("exec", [])
        n.setdefault("python", h.get("python", s["run"]["python"]))
        n.setdefault("run_dir", h.get("run_dir", s["run"]["dir"]))
    nodes = {n.get("name"): n for n in s["nodes"]}
    for kind, rows in (("host", s["hosts"]), ("node", s["nodes"])):
        seen_names: set[str] = set()
        for r in rows:
            nm = r.get("name")
            if not isinstance(nm, str) or not NAME.fullmatch(nm):
                problems.append(f"[[{kind}]] name {nm!r}: letters, digits and _.@%+- only")
            elif nm in seen_names:
                problems.append(f"[[{kind}]] {nm}: given twice")
            elif kind == "host" and nm in RESERVED_HOSTS:
                problems.append(f"[[host]] name {nm!r} is reserved (the scraper's record)")
            seen_names.add(nm)
    for n in s["nodes"]:
        if n.get("host") not in hosts:
            problems.append(f"[[node]] {n.get('name')}: host {n.get('host')!r} is not a [[host]]")
    if s["record"]["node_telemetry"] == "container":
        per_host = [n.get("host") for n in s["nodes"]]
        for h in sorted({x for x in per_host if per_host.count(x) > 1}, key=str):
            problems.append(f"[record] node_telemetry = 'container' with several nodes on host {h}: their samplers "
                            "would write the same host files (use 'host')")
    one_node = s["nodes"][0]["name"] if len(s["nodes"]) == 1 else None
    seen: set[str] = set()
    for kind, rows in (("server", s["servers"]), ("service", s["services"]), ("launcher", s["launchers"])):
        for i, r in enumerate(rows):
            r.setdefault("name", f"{kind}{i}")
            if not isinstance(r["name"], str) or not NAME.fullmatch(r["name"]):
                problems.append(f"[[{kind}]] name {r['name']!r}: letters, digits and _.@%+- only")
            if r["name"] in seen or r["name"] in ("router", "aiperf"):
                problems.append(f"[[{kind}]] {r['name']}: name used twice (or reserved: router, aiperf)")
            seen.add(r["name"])
            if one_node and "node" not in r:
                r["node"] = one_node
            if r.get("node") not in nodes:
                problems.append(f"[[{kind}]] {r['name']}: node {r.get('node')!r} is not a [[node]]")
            r.setdefault("env", {})
            r.setdefault("ready_timeout_s", 3600.0)
            r.setdefault("ready_poll_s", 5.0)
            if mode == "launch" and kind == "launcher" and not r.get("launch"):
                problems.append(f"[[launcher]] {r['name']}: launch = [...] is required")
            if mode != "launch" and (r.get("launch") or r.get("part")):
                problems.append(f"[[{kind}]] {r['name']}: launch / part only in mode = 'launch'")
    for r in s["servers"]:
        role = ROLES.get(r.get("role", ""))
        if role is None:
            problems.append(f"[[server]] {r['name']}: role {r.get('role')!r}: one of prefill, decode, standalone")
        r["role"] = role or r.get("role")
        r.setdefault("gpus", [])
        r.setdefault("ready", "completion")
        if r["ready"] not in ("health", "completion"):
            problems.append(f"[[server]] {r['name']}: ready = {r['ready']!r}: health or completion")
        if not r.get("url") and not any(p.get("url") for p in r.get("part", [])):
            problems.append(f"[[server]] {r['name']}: url is required")
        if mode == "launch" and not (r.get("launch") or r.get("part") or s["launchers"]):
            problems.append(f"[[server]] {r['name']}: launch = [...] (or a [[launcher]]) in mode = 'launch'")
        for p in r.get("part", []):
            p.setdefault("env", {})
            if p.get("node") not in nodes:
                problems.append(f"[[server]] {r['name']}: part node {p.get('node')!r} is not a [[node]]")
            if mode == "launch" and not p.get("launch"):
                problems.append(f"[[server]] {r['name']}: every [[server.part]] needs launch = [...]")
        if r.get("log") and r.get("log_exec"):
            problems.append(f"[[server]] {r['name']}: log or log_exec, not both")
    if s["router"] is not None:
        r = s["router"]
        r.setdefault("name", "router")
        r.setdefault("env", {})
        r.setdefault("ready_timeout_s", 3600.0)
        r.setdefault("ready_poll_s", 5.0)
        if one_node and "node" not in r:
            r["node"] = one_node
        if r.get("node") not in nodes:
            problems.append(f"[router]: node {r.get('node')!r} is not a [[node]]")
        if mode != "launch" and r.get("launch"):
            problems.append("[router]: launch only in mode = 'launch'")
    ld = s["load"]
    if not ld["node"]:
        first = s["servers"][0].get("node") if s["servers"] else one_node
        ld["node"] = (s["router"] or {}).get("node") or first or ""
    if ld["node"] not in nodes:
        problems.append(f"[load] node {ld['node']!r} is not a [[node]]")
    if not ld["url"]:
        if s["router"] and s["router"].get("url"):
            ld["url"] = s["router"]["url"]
        elif len(s["servers"]) == 1:
            sv = s["servers"][0]
            ld["url"] = sv.get("url") or next((p["url"] for p in sv.get("part", []) if p.get("url")), "")
    if mode != "observe":
        if not ld["url"]:
            problems.append("[load] url: give it (several servers and no [router] url)")
        if not s["sweep"]["concurrency"]:
            problems.append("[sweep] concurrency: at least one point")
        if not ld["aiperf"]:
            problems.append('[load] aiperf: the AIPerf command, e.g. ["aiperf"]')
        if not s["servers"]:
            problems.append("[[server]]: at least one")
    for k in ("args", "warmup"):
        bad = forced_flags(ld[k])
        if bad:
            problems.append(f"[load] {k}: {', '.join(bad)}: set by the harness per point (refused: remove them)")
    if ld["duration_s"] <= 0:
        problems.append("[load] duration_s: above 0")
    if s["gate"]["confirm"] == "given" and not s["gate"]["authority"].strip():
        problems.append("[gate] confirm = 'given' needs authority = '<the task text that authorised it>'")
    if not 0 <= s["sweep"]["max_error_rate"] <= 1:
        problems.append("[sweep] max_error_rate: a fraction in [0, 1]")
    if s["sweep"]["flat_points"] < 1:
        problems.append("[sweep] flat_points: at least 1")
    if s["run"]["spans_root"] and not os.path.isabs(s["run"]["spans_root"]):
        problems.append("[run] spans_root: an absolute path")


def load(path: str | Path) -> dict:
    """The spec at ``path``, defaults filled; SpecError on any problem."""
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise SpecError([f"{path}: {e.strerror or e}"]) from None
    except tomllib.TOMLDecodeError as e:
        raise SpecError([f"{path}: not TOML ({e})"]) from None
    return parse(data)


def utc_stamp(t: float) -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t))


def resolve(spec: dict, utc: str, base: str | Path | None = None) -> dict:
    """A copy with ``{utc}`` expanded in every run dir; a relative run dir is made absolute against ``base``."""
    s = copy.deepcopy(spec)
    base = Path(base or os.getcwd())

    def exp(p: str) -> str:
        p = p.replace("{utc}", utc)
        return p if os.path.isabs(p) else str(base / p)

    rel = s["run"]["dir"]
    s["run"]["dir"] = exp(rel)
    for rows in (s["hosts"], s["nodes"]):
        for r in rows:
            r["run_dir"] = s["run"]["dir"] if r.get("run_dir") == rel else exp(r["run_dir"])
    return s


def redacted(spec: dict) -> dict:
    """A copy whose env values under a secret-looking name read '<redacted>'."""
    s = copy.deepcopy(spec)
    rows = [*s["servers"], *s["services"], *s["launchers"], *([s["router"]] if s["router"] else []), s["load"]]
    for r in rows + [p for sv in s["servers"] for p in sv.get("part", [])]:
        env = r.get("env")
        if isinstance(env, dict):
            r["env"] = {k: "<redacted>" if SECRET.search(k) else v for k, v in env.items()}
    return s


# -- TOML out ----------------------------------------------------------------------------------------------------
def _val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_val(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"no TOML for {type(v).__name__}")


def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


def dump(spec: dict, comments: dict[str, str] | None = None) -> str:
    """The spec as TOML (load() reads it back to the same dicts); ``comments``: a line above a table."""
    c = comments or {}
    out = [f'schema = "{SCHEMA}"', ""]

    def table(head: str, key: str, d: dict) -> None:
        out.extend(([f"# {c[key]}"] if key in c else []) + [head])
        out.extend(f"{_key(k)} = {_val(v)}" for k, v in d.items() if k != "part" and v is not None)
        out.append("")

    for t in DEFAULTS:
        if t in spec:
            table(f"[{t}]", t, spec[t])
    for key, rows in (("host", "hosts"), ("node", "nodes"), ("server", "servers"), ("service", "services"),
                      ("launcher", "launchers")):
        for r in spec.get(rows) or []:
            table(f"[[{key}]]", key, r)
            for p in r.get("part", []):
                table("[[server.part]]", "part", p)
    if spec.get("router"):
        table("[router]", "router", spec["router"])
    return "\n".join(out)
