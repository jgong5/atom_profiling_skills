import copy
import json

import pytest

from hostview.prefill_reference import compare_reference, main, observation_from_metrics, render, score_target


def measurement(kind="production_prefill", **values):
    return {"kind": kind, "semantics": "executed_new_prefill_tokens", "model": "model-A",
            "operator_stack": "operators-revision-A", "gpu_count": 2,
            "new_tokens": 12000, "elapsed_s": 2,
            "source": {"path": "recorded.json", "sha256": "a" * 64},
            "workload": {"context": "recorded distribution", "supply": "closed loop"}, **values}


def reference(**values):
    return {**measurement("whole_prefill_model", new_tokens=20000), **values}


def test_same_stack_ratio_and_separate_group_units():
    result = compare_reference(measurement(), reference())
    assert result["status"] == "compared"
    c = result["comparison"]
    assert c["actual_over_reference"] == .6
    assert c["gap_fraction_of_reference"] == .4
    assert c["production_new_tokens_per_s"] == 6000
    assert c["production_new_tokens_per_s_per_gpu"] == 3000
    assert not c["recoverable_gap_measured"]
    assert not c["hardware_limit_established"]


@pytest.mark.parametrize("field,value", [("model", "model-B"), ("operator_stack", "other-stack"), ("gpu_count", 4)])
def test_incompatible_identity_has_no_ratio(field, value):
    result = compare_reference(measurement(**{field: value}), reference())
    assert result["status"] == "not measured"
    assert result["comparison"] is None
    assert result["identity_mismatches"] == [field]


@pytest.mark.parametrize("field,value", [("new_tokens", -1), ("new_tokens", float("nan")),
    ("new_tokens", True), ("elapsed_s", 0), ("elapsed_s", float("inf")),
    ("gpu_count", 1.5), ("gpu_count", True), ("source", {}), ("workload", None),
    ("semantics", "full_prompt_tokens"), ("status", "partial")])
def test_bad_observation_is_not_a_zero_or_success(field, value):
    result = compare_reference(measurement(**{field: value}), reference())
    assert result["status"] == "not measured"
    assert result["observation_errors"]
    assert result["comparison"] is None


def test_reject_forward_event_derived_capacity():
    result = compare_reference(measurement(), reference(kind="production_forward_conditional_capacity"))
    assert result["reference_errors"]
    assert result["comparison"] is None


def test_zero_reference_and_zero_actual_are_different():
    assert compare_reference(measurement(), measurement("whole_prefill_model", new_tokens=0))["comparison"] is None
    result = compare_reference(measurement(new_tokens=0), reference())
    assert result["comparison"]["actual_over_reference"] == 0


def test_above_reference_preserves_negative_gap_and_warns():
    result = compare_reference(measurement(new_tokens=30000), reference())
    assert result["comparison"]["gap_fraction_of_reference"] == -.5
    assert any("exceeds" in text for text in result["warnings"])


def test_workload_and_counter_semantics_disclosed():
    result = compare_reference(measurement(), reference(semantics="scheduled_new_prefill_tokens", workload="fixed supply"))
    assert len(result["warnings"]) == 2


def metric(rank, delta=6000, **values):
    return {"target": "producer", "metric": "atom:prefill_batch_tokens_sum", "kind": "counter",
            "labels": {"dp_rank": str(rank), "engine_role": "default"}, "status": "measured",
            "delta": delta, "covered_interval_s": 2, "interval_bounds": [[10, 11], [11, 12]], **values}


def context(**values):
    return {**measurement(), "dp_ranks": [0, 1], **values}


def test_metrics_uses_computed_tokens_and_keeps_full_labels():
    summary = {"series": [metric(0), metric(1), metric(0, labels={}),
                           metric(0, target="decoder"), metric(0, metric="atom:prompt_tokens_total")]}
    obs = observation_from_metrics(summary, context(), target="producer")
    assert obs["new_tokens"] == 12000
    assert obs["elapsed_s"] == 2
    assert len(obs["metric_evidence"]) == 2
    assert obs["metric_evidence"][0]["labels"]["engine_role"] == "default"


@pytest.mark.parametrize("rows,context_changes", [
    ([metric(0)], {}),
    ([metric(0), metric(1), metric(0, labels={"dp_rank": "0", "engine_role": "different"})], {}),
    ([metric(0), metric(1, delta=-1)], {}),
    ([metric(0), metric(1, interval_bounds=[[11, 12], [12, 13]])], {}),
    ([metric(0), metric(1, interval_bounds=[[10, 12], [11, 12]])], {}),
    ([metric(0), metric(1, interval_bounds=[[10, 11]])], {}),
    ([metric(0), metric(1, status="not measured")], {}),
    ([metric(0), metric(1)], {"dp_ranks": [0, 0]}),
    ([metric(0), metric(1)], {"dp_ranks": []}),
    ([metric(0), metric(1)], {"dp_ranks": [False, 1]}),
])
def test_missing_ambiguous_or_mismatched_metrics_fail_closed(rows, context_changes):
    result = observation_from_metrics({"series": rows}, context(**context_changes), target="producer")
    assert result["status"] == "not measured"
    assert result["new_tokens"] is None
    assert result["errors"]


def test_explicit_target_aggregate_does_not_sum_rank_rows():
    result = observation_from_metrics({"series": [metric(0), metric(1), metric(0, 9, labels={})]},
                                     context(counter_scope="target_aggregate"), target="producer")
    assert result["new_tokens"] == 9


def test_discontinuous_matching_coverage_is_explicit():
    rows = [metric(i, interval_bounds=[[10, 11], [15, 16]]) for i in range(2)]
    result = observation_from_metrics({"series": rows}, context(), target="producer")
    assert result["elapsed_s"] == 2
    assert result["interval_bounds"] == [[10, 11], [15, 16]]


def test_score_target_is_independent_of_prefill_population():
    value = {"value": 100, "target": 125, "metric": "total_io", "unit": "tokens/s/GPU",
             "population": "successful starts with drain", "window": [1, 5], "source": "client.json"}
    result = score_target(value)
    assert result["required_fractional_increase"] == .25
    assert not result["inferred_from_prefill_ratio"]
    value["value"] = 0
    assert score_target(value)["required_fractional_increase"] is None
    assert score_target(None)["status"] == "not supplied"
    del value["population"]
    assert score_target(value)["status"] == "not measured"


def test_cli_outputs_provenance_without_overwriting(tmp_path):
    obs, ref, out, md = [tmp_path / name for name in ("obs.json", "ref.json", "out.json", "out.md")]
    obs.write_text(json.dumps(measurement()))
    ref.write_text(json.dumps(reference()))
    argv = ["--observation", str(obs), "--reference", str(ref), "--output", str(out), "--markdown", str(md)]
    assert main(argv) == 0
    result = json.loads(out.read_text())
    assert len(result["inputs"]) == 2
    assert result["analysis_source"]["sha256"]
    assert "60.0000%" in md.read_text()
    original = out.read_bytes()
    with pytest.raises(SystemExit):
        main(argv)
    assert out.read_bytes() == original


def test_cli_metrics_input_and_distinct_outputs(tmp_path):
    summary, ctx, ref = [tmp_path / name for name in ("metrics.json", "context.json", "ref.json")]
    summary.write_text(json.dumps({"series": [metric(0), metric(1)]}))
    ctx.write_text(json.dumps(context()))
    ref.write_text(json.dumps(reference()))
    output = tmp_path / "result.json"
    args = ["--metrics-summary", str(summary), "--context", str(ctx), "--target", "producer",
            "--reference", str(ref), "--output", str(output)]
    with pytest.raises(SystemExit):
        main(args + ["--markdown", str(output)])
    assert not output.exists()
    assert main(args) == 0
    result = json.loads(output.read_text())
    assert result["comparisons"][0]["observation"]["source"]["path"] == str(summary)


def test_incomplete_reference_render_is_safe():
    result = {"comparisons": [compare_reference(measurement(), None)], "client_score": score_target(None)}
    assert "unavailable" in render(result)


@pytest.mark.parametrize('side,changes', [
    ('observation', {'new_tokens': 10**1000}),
    ('observation', {'new_tokens': 1e300, 'elapsed_s': 1e-300}),
    ('reference', {'new_tokens': 1e-300, 'elapsed_s': 1e300}),
    ('observation', {'new_tokens': 1e-300, 'elapsed_s': 1e300}),
    ('reference', {'new_tokens': 1e-310, 'elapsed_s': 1}),
    ('observation', {'gpu_count': 10**1000}),
])
def test_unrepresentable_rates_do_not_crash_or_emit_nonfinite(side, changes):
    obs, ref = measurement(), reference()
    (obs if side == 'observation' else ref).update(changes)
    result = compare_reference(obs, ref)
    assert result['status'] == 'not measured'
    assert result['comparison'] is None


@pytest.mark.parametrize('bad', [None, [], 1, {'series': [1]}, {'series': [{'labels': []}]}])
def test_invalid_metrics_structure_is_explicit(bad):
    result = observation_from_metrics(bad, context(), target='producer')
    assert result['status'] == 'not measured'
    assert result['errors']


def test_metric_sum_overflow_is_unavailable():
    result = observation_from_metrics({'series': [metric(0, 1e308), metric(1, 1e308)]},
                                      context(), target='producer')
    assert result['status'] == 'not measured'
    assert result['new_tokens'] is None


@pytest.mark.parametrize('bad', [None, [], 1])
def test_cli_json_structure_errors_are_controlled(tmp_path, bad):
    obs, ref = tmp_path / 'observation.json', tmp_path / 'reference.json'
    obs.write_text(json.dumps(bad))
    ref.write_text(json.dumps(reference()))
    with pytest.raises(SystemExit) as exc:
        main(['--observation', str(obs), '--reference', str(ref)])
    assert exc.value.code == 2


def test_client_score_overflow_and_already_met_target():
    base = {'value': 1e-300, 'target': 1e300, 'metric': 'total_io', 'unit': 'tokens/s/GPU',
            'population': 'completed', 'window': [1, 5], 'source': 'client.json'}
    assert score_target(base)['status'] == 'not measured'
    assert score_target([])['status'] == 'not measured'
    result = score_target(dict(base, value=200, target=100))
    assert result['required_fractional_increase'] == 0


def test_equal_gpu_count_different_topology_suppresses_comparison():
    result = compare_reference(measurement(topology={'dp': 2, 'pp': 1}),
                               reference(topology={'dp': 1, 'pp': 2}))
    assert result['comparison'] is None
    assert result['identity_mismatches'] == ['topology']
    one_missing = compare_reference(measurement(), reference(topology={'dp': 2, 'pp': 1}))
    assert any('topology' in note for note in one_missing['warnings'])
