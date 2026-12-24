# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compare computed prefill tokens with a measured whole-model reference, offline.

The reference measures the existing complete prefill model with Store and remote
transfer isolated. A capacity inferred from production forward event time is a
different measurement and is deliberately rejected here. No hardware maximum or
recoverable Store overhead is inferred from the ratio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = 1
SEMANTICS = {"executed_new_prefill_tokens", "scheduled_new_prefill_tokens"}
IDENTITY_FIELDS = ("model", "operator_stack", "gpu_count")
OPTIONAL_IDENTITY_FIELDS = ("topology", "hardware", "precision", "producer_semantics")
LIMITS = [
    "A measured reference covers its recorded workload and supply conditions. It is not an unconditional hardware ceiling.",
    "The reference gap is not measured recoverable overhead. Store, scheduling, shapes, rank balance and other effects may overlap.",
    "Forward event duration and hardware busy counters do not establish operator-only capacity or physical saturation.",
    "A production token count uses its own selected population and time window. It does not replace a client throughput score.",
    "No conversion to total input/output tokens per GPU is made from cache hit rate or a different request population.",
]


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        finite = math.isfinite(value)
    except OverflowError:
        return None
    if not finite or value < 0 or (positive and value == 0):
        return None
    return value


def _rate(tokens, seconds):
    """Reject unrepresentable rates while preserving a genuinely zero count."""
    value = tokens / seconds
    return _number(value, positive=tokens > 0)


def file_identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON input must be an object in {path}")
    return value


def _measurement_errors(value, expected_kind):
    errors = []
    if not isinstance(value, dict):
        return ["measurement is not an object"]
    if value.get("kind") != expected_kind:
        errors.append(f"kind must be {expected_kind}")
    if value.get("semantics") not in SEMANTICS:
        errors.append("new-token measurement semantics are missing or unsupported")
    if _number(value.get("new_tokens")) is None:
        errors.append("new_tokens must be finite and nonnegative")
    if _number(value.get("elapsed_s"), positive=True) is None:
        errors.append("elapsed_s must be finite and positive")
    for field in ("model", "operator_stack"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            errors.append(f"{field} identity is missing")
    gpu_count = value.get("gpu_count")
    if not isinstance(gpu_count, int) or _number(gpu_count, positive=True) is None:
        errors.append("gpu_count must identify a positive integer group size")
    source = value.get("source")
    if (not isinstance(source, dict) or not source.get("path") or
            not re.fullmatch(r"[0-9a-fA-F]{64}", str(source.get("sha256", "")))):
        errors.append("source path and SHA256 are missing")
    if not value.get("workload"):
        errors.append("workload and supply description is missing")
    if value.get("status", "measured") != "measured":
        errors.append("input measurement is unavailable or incomplete")
    return errors


def compare_reference(observation: dict, reference: dict) -> dict:
    """Preserve provenance and refuse ratios from incompatible measurement identities."""
    observation_errors = _measurement_errors(observation, "production_prefill")
    reference_errors = _measurement_errors(reference, "whole_prefill_model")
    if not reference_errors and reference["new_tokens"] == 0:
        reference_errors.append("reference has no measured new tokens")
    mismatches = []
    if not observation_errors and not reference_errors:
        for field in IDENTITY_FIELDS:
            if observation[field] != reference[field]:
                mismatches.append(field)
        for field in OPTIONAL_IDENTITY_FIELDS:
            if observation.get(field) and reference.get(field) and observation[field] != reference[field]:
                mismatches.append(field)
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "not measured",
        "observation": observation,
        "reference": reference,
        "observation_errors": observation_errors,
        "reference_errors": reference_errors,
        "identity_mismatches": mismatches,
        "comparison": None,
        "limits": list(LIMITS),
    }
    if observation_errors or reference_errors or mismatches:
        return result
    measured = _rate(observation["new_tokens"], observation["elapsed_s"])
    measured_reference = _rate(reference["new_tokens"], reference["elapsed_s"])
    if measured is None:
        observation_errors.append("production rate is outside the supported numeric range")
    if measured_reference is None:
        reference_errors.append("reference rate is outside the supported numeric range")
    if observation_errors or reference_errors:
        return result
    ratio = measured / measured_reference
    per_gpu = _rate(measured, observation["gpu_count"])
    reference_per_gpu = _rate(measured_reference, reference["gpu_count"])
    if _number(ratio, positive=measured > 0) is None or per_gpu is None or reference_per_gpu is None:
        observation_errors.append("comparison is outside the supported numeric range")
        return result
    warnings = []
    if observation["semantics"] != reference["semantics"]:
        warnings.append("scheduled and executed token populations differ, compare their boundaries before interpretation")
    if observation["workload"] != reference["workload"]:
        warnings.append("workload or supply conditions differ, the reference is a measured scenario")
    for name in OPTIONAL_IDENTITY_FIELDS:
        if observation.get(name) != reference.get(name):
            warnings.append(f"{name} metadata differs or is missing on one side")
    if ratio > 1:
        warnings.append("production exceeds this measured reference, recheck shape coverage and measurement populations")
    result.update(
        status="compared",
        warnings=warnings,
        comparison={
            "production_new_tokens_per_s": measured,
            "reference_new_tokens_per_s": measured_reference,
            "actual_over_reference": ratio,
            "gap_new_tokens_per_s": measured_reference - measured,
            "gap_fraction_of_reference": 1 - ratio,
            "gpu_count": observation["gpu_count"],
            "production_new_tokens_per_s_per_gpu": per_gpu,
            "reference_new_tokens_per_s_per_gpu": reference_per_gpu,
            "recoverable_gap_measured": False,
            "hardware_limit_established": False,
        },
    )
    return result


def observation_from_metrics(summary: dict, context: dict, *, target: str) -> dict:
    """Read the existing metrics-summary output without mixing aggregate and DP rows.

    context.dp_ranks lists the disjoint engine ranks to sum. An explicitly selected
    target aggregate instead uses context.counter_scope = 'target_aggregate'.
    Complete interval boundaries must match on every selected series. Labels and
    rejected intervals remain in the evidence even when a ratio is unavailable.
    """
    if not isinstance(context, dict):
        raise ValueError("metrics context must be an object")
    result = {**context, "kind": "production_prefill", "status": "not measured",
              "semantics": "executed_new_prefill_tokens", "new_tokens": None,
              "elapsed_s": None, "metric": "atom:prefill_batch_tokens_sum", "target": target}
    if not isinstance(summary, dict) or not isinstance(summary.get("series"), list):
        result["errors"] = ["metrics summary requires a series array"]
        return result
    if any(not isinstance(row, dict) or not isinstance(row.get("labels", {}), dict)
           for row in summary["series"]):
        result["errors"] = ["each metrics series and its labels must be objects"]
        return result
    rows = [row for row in summary.get("series", [])
            if row.get("target") == target and row.get("metric") == result["metric"]]
    errors = []
    selected = []
    if context.get("counter_scope") == "target_aggregate":
        selected = [row for row in rows if not row.get("labels")]
        if len(selected) != 1:
            errors.append("one explicitly selected unlabelled target aggregate is required")
    else:
        ranks = context.get("dp_ranks")
        if not isinstance(ranks, list) or not ranks or any(isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in ranks):
            errors.append("dp_ranks must list the expected disjoint nonnegative engine ranks")
        elif len(set(ranks)) != len(ranks):
            errors.append("dp_ranks contains duplicates")
        else:
            for rank in ranks:
                matches = [row for row in rows if str(row.get("labels", {}).get("dp_rank")) == str(rank)]
                if len(matches) != 1:
                    errors.append(f"DP rank {rank} has missing or ambiguous complete-label series")
                else:
                    selected.append(matches[0])
    intervals = None
    for row in selected:
        if row.get("kind") != "counter" or row.get("status") != "measured":
            errors.append("selected series is not a measured counter")
        if _number(row.get("delta")) is None or _number(row.get("covered_interval_s"), positive=True) is None:
            errors.append("selected series has invalid delta or coverage")
        bounds = row.get("interval_bounds")
        if not isinstance(bounds, list) or not bounds:
            errors.append("selected series lacks complete interval boundaries")
            continue
        valid_bounds = all(isinstance(pair, list) and len(pair) == 2 and
                           _number(pair[0]) is not None and _number(pair[1]) is not None and
                           pair[1] > pair[0] for pair in bounds)
        if not valid_bounds:
            errors.append("selected series has invalid interval boundaries")
            continue
        if any(left[1] > right[0] for left, right in zip(bounds, bounds[1:])):
            errors.append("selected series intervals overlap or are unsorted")
        seconds = sum(right - left for left, right in bounds)
        coverage = _number(row.get("covered_interval_s"), positive=True)
        if coverage is None or not math.isclose(seconds, coverage, rel_tol=1e-9, abs_tol=1e-6):
            errors.append("coverage does not match interval boundaries")
        if intervals is None:
            intervals = bounds
        elif intervals != bounds:
            errors.append("rank counter coverage intervals differ")
    result["metric_evidence"] = selected
    result["errors"] = sorted(set(errors))
    if errors or not selected:
        return result
    new_tokens = sum(row["delta"] for row in selected)
    if _number(new_tokens) is None:
        result["errors"] = ["combined token count is outside the supported numeric range"]
        return result
    result.update(status="measured", new_tokens=new_tokens,
                  elapsed_s=selected[0]["covered_interval_s"], interval_bounds=intervals)
    result["population_note"] = "Complete metric intervals and delayed counter publication determine this population. Client request cohorts can differ."
    return result


def score_target(score: dict | None) -> dict:
    """Keep an optional client score target separate from the prefill comparison."""
    if score is None:
        return {"status": "not supplied"}
    if not isinstance(score, dict):
        return {"status": "not measured", "input": score, "reason": "client score must be an object"}
    value, target = _number(score.get("value")), _number(score.get("target"), positive=True)
    required = ("metric", "unit", "population", "window", "source")
    missing = [key for key in required if not score.get(key)]
    if value is None or target is None or missing:
        return {"status": "not measured", "input": score, "reason": "invalid score, target or missing provenance", "missing": missing}
    increase = max(0, target / value - 1) if value else None
    if increase is not None and _number(increase) is None:
        return {"status": "not measured", "input": score, "reason": "score ratio is outside the supported numeric range"}
    return {"status": "compared", "input": score, "target_met": value >= target,
            "required_absolute_increase": max(0, target - value),
            "required_fractional_increase": increase,
            "inferred_from_prefill_ratio": False}


def render(result):
    lines = ["# Prefill reference comparison", ""]
    for row in result["comparisons"]:
        name = row["reference"].get("name", "reference") if isinstance(row["reference"], dict) else "invalid reference"
        lines += [f"## {name}", ""]
        if row["status"] != "compared":
            lines += ["A comparison is unavailable.", ""]
            for kind in ("observation_errors", "reference_errors", "identity_mismatches"):
                lines += [f"- {kind.replace('_', ' ')} includes {value}." for value in row[kind]]
            continue
        comp = row["comparison"]
        lines += ["| Measurement | Value |", "|---|---:|",
                  f"| Production new tokens/s | {comp['production_new_tokens_per_s']:.6f} |",
                  f"| Measured reference new tokens/s | {comp['reference_new_tokens_per_s']:.6f} |",
                  f"| Production / reference | {comp['actual_over_reference']:.4%} |",
                  f"| Reference gap in new tokens/s | {comp['gap_new_tokens_per_s']:.6f} |", ""]
        lines += [f"- {warning}." for warning in row["warnings"]]
    score = result["client_score"]
    if score["status"] == "compared":
        lines += ["", "## Separate client score", "",
                  f"The recorded score is {score['input']['value']} {score['input']['unit']} and its target is {score['input']['target']}.",
                  "The prefill ratio was not used to derive this score."]
    lines += ["", "## Interpretation limits", "", *(f"- {note}" for note in LIMITS)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path)
    source.add_argument("--metrics-summary", type=Path)
    parser.add_argument("--context", type=Path, help="model, operator stack, GPU group and expected DP ranks for metrics input")
    parser.add_argument("--target", help="exact saved metrics target")
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--client-score", type=Path)
    parser.add_argument("--output", type=Path, help="JSON output, stdout when omitted")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = []
        if args.metrics_summary:
            if args.context is None or args.target is None:
                parser.error("metrics input requires --context and --target")
            context = read_object(args.context)
            context["source"] = file_identity(args.metrics_summary)
            observation = observation_from_metrics(read_object(args.metrics_summary), context, target=args.target)
            inputs += [file_identity(args.context), context["source"]]
        else:
            observation = read_object(args.observation)
            inputs.append(file_identity(args.observation))
        references = [read_object(path) for path in args.reference]
        inputs += [file_identity(path) for path in args.reference]
        client = read_object(args.client_score) if args.client_score else None
        if args.client_score:
            inputs.append(file_identity(args.client_score))
        result = {"schema_version": SCHEMA_VERSION, "cpu_only": True, "inputs": inputs,
                  "comparisons": [compare_reference(observation, value) for value in references],
                  "client_score": score_target(client), "analysis_source": file_identity(__file__)}
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output and args.markdown and args.output.resolve() == args.markdown.resolve():
            raise ValueError("JSON and Markdown outputs must have different paths")
        for path in (args.output, args.markdown):
            if path is not None and path.exists():
                raise FileExistsError(f"output already exists {path}")
        if args.output:
            args.output.write_text(text)
        else:
            print(text, end="")
        if args.markdown:
            args.markdown.write_text(render(result))
        complete = (all(row["status"] == "compared" for row in result["comparisons"])
                    and result["client_score"]["status"] != "not measured")
        return 0 if complete else 1
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
