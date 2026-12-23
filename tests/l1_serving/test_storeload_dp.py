"""Store load workers and request quorums stay within their recorded DP identity."""

import copy

import pytest
from hostview import storeload


@pytest.fixture(autouse=True)
def stamped_fields(monkeypatch):
    monkeypatch.setattr(storeload, "fields", lambda: {
        **storeload._FIELDS, "d2g_ms": ("d2g", float), "slot_wait_ms": ("slot_wait", float),
    })


def worker(rank=0, *, dp=0, pid=10, world=1, threads=2):
    identity = (f" dp_rank={dp}" if dp is not None else "") + (f" pid={pid}" if pid is not None else "")
    return (0.0, f"[Store] worker rank={rank} world={world}: namespace=x load_workers={threads}" + identity)


def load(rank=0, *, dp=0, pid=10, req="same", total=20, d2g=10):
    identity = (f" dp_rank={dp}" if dp is not None else "") + (f" pid={pid}" if pid is not None else "")
    return (1.0, f"[OFFLOAD-LOAD-PROF] rank={rank} req={req} status=ok windows=1 in_place_windows=1 "
                 f"get_ms=2 unpack_ms=3 total_ms={total} d2g_ms={d2g} slot_wait_ms=0" + identity)


def summary(lines):
    return storeload.summarize(storeload.parse_loads(lines, 0, 10), 10)


def test_two_dep_workers_with_rank_zero_and_same_request_stay_separate():
    s = summary([worker(dp=0, pid=10), worker(dp=1, pid=20),
                 load(dp=0, pid=10, total=20), load(dp=1, pid=20, total=60)])
    assert s["identity_status"] == "identified"
    assert set(s["per_rank"]) == {"dp0.rank0.pid10", "dp1.rank0.pid20"}
    assert s["per_rank"]["dp0.rank0.pid10"]["thread_busy"] == pytest.approx(.001)
    assert s["per_rank"]["dp1.rank0.pid20"]["thread_busy"] == pytest.approx(.003)
    assert s["request"]["n"] == 2
    assert s["request"]["L_ms"]["mean"] == 50
    assert s["request"]["per_dp_requests"] == {"0": 1, "1": 1}
    args = storeload.summary_args(s)
    assert args["requests"] == 2 and args["identity_status"] == "identified"
    assert "rankdp0.rank0.pid10_thread_busy" in args


def test_pp_quorum_is_checked_independently_inside_each_dp():
    logs = [worker(r, dp=dp, pid=10 + 10 * dp + r, world=2)
            for dp in (0, 1) for r in (0, 1)]
    # Together these look like ranks 0 and 1 of request "same". Neither DP
    # has the complete request, so this cannot produce a request latency.
    s = summary(logs + [load(0, dp=0, pid=10), load(1, dp=1, pid=21)])
    assert s["rank_loads"] == 2 and s["request"]["status"] == "not measured"
    assert "same DP replica" in s["request"]["reason"]
    s = summary(logs + [load(r, dp=dp, pid=10 + 10 * dp + r)
                        for dp in (0, 1) for r in (0, 1)])
    assert s["request"]["n"] == 2 and s["request"]["ranks"] == {"0": 2, "1": 2}
    assert len(s["per_rank"]) == 4


def test_different_dp_worlds_and_thread_counts_remain_local():
    s = summary([worker(0, dp=0, world=1, pid=10, threads=2),
                 worker(0, dp=1, world=2, pid=20, threads=4),
                 worker(1, dp=1, world=2, pid=21, threads=4),
                 load(0, dp=0, pid=10), load(0, dp=1, pid=20), load(1, dp=1, pid=21)])
    assert s["load_threads_per_rank"] is None
    assert s["per_rank"]["dp0.rank0.pid10"]["load_threads"] == 2
    assert s["per_rank"]["dp1.rank0.pid20"]["load_threads"] == 4
    assert s["request"]["n"] == 2 and s["request"]["ranks"] == {"0": 1, "1": 2}


@pytest.mark.parametrize("dp,pid", [(None, 10), (0, None), (-1, 10)])
def test_incomplete_identity_retains_aggregate_and_refuses_request_attribution(dp, pid):
    s = summary([worker(), load(dp=dp, pid=pid)])
    assert s["status"] == "measured" and s["rank_loads"] == 1
    assert s["identity_status"] == "ambiguous"
    assert s["request"]["status"] == "not measured"
    assert "incomplete" in s["request"]["reason"]


def test_mixed_legacy_and_identified_records_cannot_silently_share_a_dp():
    s = summary([worker(), load(), load(dp=None, pid=None, req="legacy")])
    assert s["rank_loads"] == 2 and len(s["per_rank"]) == 2
    assert s["request"]["status"] == "not measured"


def test_reused_dp_rank_with_different_pid_keeps_worker_loads_separate():
    s = summary([worker(pid=10), worker(pid=20), load(pid=10), load(pid=20, req="later")])
    assert len(s["per_rank"]) == 2 and s["rank_loads"] == 2
    assert s["request"]["status"] == "not measured"
    assert "multiple process IDs" in s["request"]["reason"]


@pytest.mark.parametrize("identified", [False, True])
def test_duplicate_request_rank_records_need_attempt_identity(identified):
    identity = {} if identified else {"dp": None, "pid": None}
    s = summary([worker(**identity), load(**identity), load(**identity, total=40)])
    assert s["rank_loads"] == 2 and s["per_load_ms"]["total"]["mean"] == 30
    assert s["request"]["status"] == "not measured"
    assert "duplicate DP/request/rank" in s["request"]["reason"]


def test_legacy_unique_rank_data_keeps_historical_numbers_and_keys():
    ident = {"dp": None, "pid": None}
    s = summary([worker(0, world=2, **ident), worker(1, world=2, **ident),
                 load(0, total=20, **ident), load(1, total=40, **ident)])
    assert set(s["per_rank"]) == {0, 1}
    assert s["identity_status"] == "legacy" and "unavailable" in s["identity_reason"]
    assert s["request"]["n"] == 1 and s["request"]["ranks"] == 2
    assert s["request"]["L_ms"]["mean"] == 50
    assert "rank0_thread_busy" in storeload.summary_args(s)


def test_legacy_two_worker_announcements_for_one_rank_are_ambiguous():
    ident = {"dp": None, "pid": None}
    s = summary([worker(**ident), worker(**ident), load(**ident)])
    assert s["identity_status"] == "ambiguous"
    assert s["per_rank"][0]["thread_busy"] is None
    assert s["request"]["status"] == "not measured"
    assert "multiple worker announcements" in storeload.render(s)


@pytest.mark.parametrize("workers", [[], [worker(world=1), worker(world=2)]])
def test_identified_requests_need_unambiguous_worker_world(workers):
    s = summary(workers + [load()])
    assert s["request"]["status"] == "not measured"
    assert "unambiguous logged worker world" in s["request"]["reason"]


def test_summary_leaves_source_rows_unchanged():
    data = storeload.parse_loads([worker(), load()], 0, 10)
    original = copy.deepcopy(data)
    assert storeload.summarize(data, 10) == storeload.summarize(data, 10)
    assert data == original
