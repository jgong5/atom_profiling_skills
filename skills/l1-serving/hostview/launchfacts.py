# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A server's launch facts the verdict reads: its seats (max_num_seqs), its CUDA-graph capture sizes and its token
budget (max_num_batched_tokens), each with where it came from (stdlib only; ATOM is not imported).

``resolve`` takes each fact from the first source that has it (design C5):

1. the server's launch argv (a skill run's launch snapshot, a kit run's env.txt ARGS line);
2. the servers' own ATOM tree, read from source by the agent's ``atom-root`` (the launch snapshot's
   ``atom_root.defaults``; an entry with ``miss`` is the agent's fallback, not a read);
3. FALLBACK, ATOM main f8b83d0805's defaults (atom/model_engine/arg_utils.py:190-192, :610-613), the summary
   SKILL.md prints. runtime/atom_sysprof_agent.py keeps the same table; a test holds the two equal.

``decode_shape`` applies what ATOM main does to them at run time: ``--enable-tbo all`` rounds the seats down to an
even bound of min(max_num_seqs, max_num_batched_tokens // (k + 1)) (Config._even_decode_requests) and every capture
size above 2 up to even (Config.capture_sizes); sizes above the schedulable batch min(max_num_seqs,
max_num_batched_tokens // (k + 1)) are dropped (ModelRunner, mixed_budget.max_schedulable_decode_bs; k = the
speculative tokens when --method is set); ``--enforce-eager`` captures none. The sequence-parallel ladder
(split_rows_graph_ladder) is not modelled.
"""

from __future__ import annotations

import ast
import json

FALLBACK = {"max_num_seqs": 512, "cudagraph_capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64, 128, 256, 512],
            "max_num_batched_tokens": 16384}
FALLBACK_SOURCE = "fallback: ATOM main f8b83d0805 defaults (atom/model_engine/arg_utils.py)"
FLAGS = {"max_num_seqs": "--max-num-seqs", "cudagraph_capture_sizes": "--cudagraph-capture-sizes",
         "max_num_batched_tokens": "--max-num-batched-tokens"}


def option(argv: list[str], names: tuple[str, ...]) -> str | None:
    """A flag's last value, '--flag value' or '--flag=value', '_' read as '-'; '' for a flag with no value; None
    when absent."""
    out = None
    for i, a in enumerate(argv):
        flag, eq, val = a.partition("=")
        if flag.replace("_", "-") in names:
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            out = val if eq else nxt if nxt is not None and not nxt.startswith("--") else ""
    return out


def parse(key: str, raw) -> int | list[int] | None:
    """A fact's value as launched ('[1,2,4]', '1 2 4' or a list for the sizes); None when it does not parse."""
    if raw is None or raw == "":
        return None
    if key != "cudagraph_capture_sizes":
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None
    v = raw
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            v = v.replace(",", " ").split()
    v = [v] if isinstance(v, int) else v
    try:
        return sorted({int(x) for x in v}) or None
    except (TypeError, ValueError):
        return None


def resolve(argv: list[str] | None, atom_root: dict | None = None, argv_source: str = "launch argv") -> dict:
    """{fact: {"value", "source"}} for FLAGS: the argv, else the atom-root read, else FALLBACK."""
    out = {}
    defaults = (atom_root or {}).get("defaults") or {}
    for key, flag in FLAGS.items():
        v = parse(key, option(argv or [], (flag,)))
        if v is not None:
            out[key] = {"value": v, "source": f"{argv_source} {flag}"}
            continue
        d = defaults.get(key) if isinstance(defaults.get(key), dict) else {}
        v = None if d.get("miss") else parse(key, d.get("value"))
        out[key] = ({"value": v, "source": f"atom-root: {d.get('source') or 'the servers ATOM tree'}"} if v is not None
                    else {"value": FALLBACK[key], "source": FALLBACK_SOURCE})
    return out


def as_args(facts: dict) -> dict:
    """The facts as instant args: <fact> (a list as JSON) and <fact>_source."""
    out = {}
    for k, x in facts.items():
        out[k] = json.dumps(x["value"]) if isinstance(x["value"], list) else x["value"]
        out[f"{k}_source"] = x["source"]
    return out


def from_args(args: dict) -> dict:
    """as_args read back: {fact: {"value", "source"}} for the facts the args carry."""
    return {k: {"value": parse(k, args[k]), "source": args.get(f"{k}_source") or ""}
            for k in FLAGS if parse(k, args.get(k)) is not None}


def decode_shape(argv: list[str] | None, facts: dict) -> dict:
    """{seats, seats_source, ladder (the sizes a decode step replays; () eager), ladder_source} as ATOM main runs
    them from these facts (the module doc)."""
    argv = argv or []
    seats, mnbt = facts["max_num_seqs"]["value"], facts["max_num_batched_tokens"]["value"]
    k = (parse("max_num_seqs", option(argv, ("--num-speculative-tokens",))) or 0) if option(argv, ("--method",)) else 0
    seats_src, lad_src = [facts["max_num_seqs"]["source"]], [facts["cudagraph_capture_sizes"]["source"]]
    tbo = option(argv, ("--enable-tbo",)) == "all"
    if tbo:
        even = min(seats, mnbt // (k + 1))
        even -= even % 2
        if even != seats:
            seats_src.append(f"--enable-tbo all: {seats} -> {even} (even, within max_num_batched_tokens {mnbt} at "
                             f"{k + 1} tokens a request)")
        seats = even
    if option(argv, ("--enforce-eager",)) is not None:
        return {"seats": seats, "seats_source": "; ".join(seats_src), "ladder": (),
                "ladder_source": "--enforce-eager: no CUDA graphs, no padding"}
    sizes = list(facts["cudagraph_capture_sizes"]["value"])
    if tbo:
        sizes = sorted({s + s % 2 if s > 2 else s for s in sizes})
        lad_src.append("--enable-tbo all: sizes above 2 rounded up to even")
    top = min(seats, mnbt // (k + 1))
    kept = [s for s in sizes if s <= top]
    if len(kept) < len(sizes):
        lad_src.append(f"sizes above the schedulable batch {top} dropped")
    return {"seats": seats, "seats_source": "; ".join(seats_src), "ladder": tuple(kept),
            "ladder_source": "; ".join(lad_src)}


def padded(n: float, ladder: tuple[int, ...]) -> float:
    """The rows a decode step of n rows replays: the next capture size up; n itself past the largest (eager)."""
    return float(next((s for s in ladder if s >= n), n))
