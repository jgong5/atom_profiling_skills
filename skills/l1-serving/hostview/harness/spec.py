# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The profile spec (schema ``atom.sysprof.spec/1``, TOML read with tomllib): what to observe, where, and through
which exec prefixes. Stdlib only.

``load(path)`` returns the spec as plain dicts with every default filled in, or raises SpecError listing each problem.
Tables: [run] [gate] [record] [load], arrays [[host]] [[node]] [[server]] [[service]], one [router]. Unknown keys
are refused, so a typo never runs as a default. A [[host]] or [[node]] ``run_dir`` names the directory that holds
that place's recordings, as the place sees it, with or without a shared file system; ``resolve`` gives each recording
its own directory there. ``dump`` writes a spec back as TOML (``hostview init`` and the recording's copy).
"""

from __future__ import annotations

import copy
import json
import os
import re
import tomllib
from pathlib import Path

from atom_sysprof_catalog import default_rates
from atom_sysprof_metrics import KINDS as SCRAPE_KINDS

SCHEMA = "atom.sysprof.spec/1"
ROLES = {"prefill": "prefill", "decode": "decode", "standalone": "standalone", "aggregated": "standalone"}
NAME = re.compile(r"[A-Za-z0-9_.@%+-]+")
RESERVED_HOSTS = ("scrape",)  # the scraper's record label in <run>/agent/

DEFAULTS: dict[str, dict] = {
    "run": {"analyze": "off", "spans_root": "", "shared_fs": True, "python": "python3"},
    "gate": {"confirm": "ask", "authority": ""},
    "record": {"roles": "", "austin": "", "rates": default_rates(),
               "scrape": True, "scrape_interval_s": 10.0, "mooncake": False, "node_telemetry": "host",
               "gpuclk": True, "tail_s": 30.0, "cut": "auto", "title_prefix": "ATOM", "watch": ""},
    "load": {"node": "", "url": "", "aiperf": ["aiperf"], "duration_s": 1200.0, "poll_s": 5.0},
}
CHOICES = {("run", "analyze"): ("after", "off"), ("gate", "confirm"): ("ask", "given"),
           ("record", "node_telemetry"): ("host", "container", "off")}
KEYS = {
    "host": {"name", "exec", "python", "run_dir", "sysfs", "procfs"},
    "node": {"name", "host", "exec", "python", "run_dir", "sysfs", "procfs"},
    "server": {"name", "role", "node", "url", "gpus", "log", "log_exec"},
    "router": {"name", "node", "url", "metrics", "log", "log_exec"},
    "service": {"name", "node", "url", "metrics", "kind", "log", "log_exec"},
}
TOP = {"schema", "run", "gate", "record", "load", "host", "node", "server", "router", "service"}


class SpecError(ValueError):
    """Every problem of a spec, one per line."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def _strs(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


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
                ok, v = _typed(dflt[k], v)
                if ok:
                    t[k] = v
                else:
                    want = dflt[k]
                    problems.append(f"[{table}] {k}: {v!r} is not a {type(want).__name__}"
                                    + (" of strings" if isinstance(want, list) else ""))
        out[table] = t
    for (table, k), allowed in CHOICES.items():
        if out[table][k] not in allowed:
            problems.append(f"[{table}] {k} = {out[table][k]!r}: one of {', '.join(allowed)}")
    for key, rows in (("host", "hosts"), ("node", "nodes"), ("server", "servers"), ("service", "services")):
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


def _typed(want, v) -> tuple[bool, object]:
    if isinstance(want, bool):
        return isinstance(v, bool), v
    if isinstance(want, float):
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        return ok, float(v) if ok else v
    if isinstance(want, list):
        return _strs(v), v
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
    for k in ("exec", "log_exec", "gpus"):
        if k in out and not _strs(out[k]):
            problems.append(f"{where}: {k} must be a list of strings")
    for k in ("name", "host", "node", "url", "metrics", "log", "role", "python", "run_dir", "sysfs", "procfs", "kind"):
        if k in out and not isinstance(out[k], str):
            problems.append(f"{where}: {k} must be a string")
    return out


def _fill(s: dict, problems: list[str]) -> None:
    """Defaults that depend on other tables, and the cross-table checks."""
    if not s["hosts"]:
        s["hosts"] = [{"name": "local", "exec": []}]
    for h in s["hosts"]:
        h.setdefault("exec", [])
        h.setdefault("python", s["run"]["python"])
    hosts = {h.get("name"): h for h in s["hosts"]}
    if not s["nodes"]:  # a derived node is its host: it reads the host's roots; a listed node keeps its own
        s["nodes"] = [{"name": h["name"], "host": h["name"], **{k: h[k] for k in ("procfs", "sysfs") if k in h}}
                      for h in s["hosts"]]
    for n in s["nodes"]:
        if "host" not in n and len(s["hosts"]) == 1:
            n["host"] = s["hosts"][0]["name"]
        h = hosts.get(n.get("host"), {})
        n.setdefault("exec", [])
        n.setdefault("python", h.get("python", s["run"]["python"]))
        if "run_dir" in h:
            n.setdefault("run_dir", h["run_dir"])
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
    for kind, rows in (("server", s["servers"]), ("service", s["services"])):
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
    for r in s["servers"]:
        role = ROLES.get(r.get("role", ""))
        if role is None:
            problems.append(f"[[server]] {r['name']}: role {r.get('role')!r}: one of prefill, decode, standalone")
        r["role"] = role or r.get("role")
        r.setdefault("gpus", [])
        if not r.get("url"):
            problems.append(f"[[server]] {r['name']}: url is required")
        if r.get("log") and r.get("log_exec"):
            problems.append(f"[[server]] {r['name']}: log or log_exec, not both")
    for r in s["services"]:
        if r.get("metrics") and (r.get("kind") or "atom") not in SCRAPE_KINDS:
            problems.append(f"[[service]] {r['name']} has unsupported metrics kind {r.get('kind')!r}, "
                            f"choose one of {', '.join(SCRAPE_KINDS)}")
    if s["router"] is not None:
        r = s["router"]
        r.setdefault("name", "router")
        if one_node and "node" not in r:
            r["node"] = one_node
        if r.get("node") not in nodes:
            problems.append(f"[router]: node {r.get('node')!r} is not a [[node]]")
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
            ld["url"] = s["servers"][0].get("url") or ""
    if ld["duration_s"] <= 0:
        problems.append("[load] duration_s: above 0")
    if s["gate"]["confirm"] == "given" and not s["gate"]["authority"].strip():
        problems.append("[gate] confirm = 'given' needs authority = '<the task text that authorised it>'")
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


def resolve(spec: dict, run_dir: str | Path, base: str | Path | None = None) -> dict:
    """A copy for the recording into ``run_dir``: a host or node with a run dir of its own (or its host's) records
    into ``<that dir>/<name of run_dir>``, one without into ``run_dir``. Every run dir is made absolute against
    ``base`` (the working directory). Not idempotent: the recording's resolved copy is used as written."""
    s = copy.deepcopy(spec)
    base = Path(base or os.getcwd())
    name = Path(base, run_dir).resolve().name
    for rows in (s["hosts"], s["nodes"]):
        for r in rows:
            r["run_dir"] = str(base / r["run_dir"] / name if "run_dir" in r else base / run_dir)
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
        out.extend(f"{_key(k)} = {_val(v)}" for k, v in d.items() if v is not None)
        out.append("")

    for t in DEFAULTS:
        if t in spec:
            table(f"[{t}]", t, spec[t])
    for key, rows in (("host", "hosts"), ("node", "nodes"), ("server", "servers"), ("service", "services")):
        for r in spec.get(rows) or []:
            table(f"[[{key}]]", key, r)
    if spec.get("router"):
        table("[router]", "router", spec["router"])
    return "\n".join(out)
