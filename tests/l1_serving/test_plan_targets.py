# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The read-only plan counts endpoints according to the scraper's enablement."""

import tomllib

import pytest
from hostview import record
from hostview.harness import spec


@pytest.mark.parametrize("mooncake,count,disabled", [(True, 6, 0), (False, 3, 3)])
def test_plan_counts_master_and_each_native_worker(mooncake, count, disabled):
    text = f'''
[record]
mooncake = {str(mooncake).lower()}
[[server]]
name = "prefill"
role = "prefill"
url = "http://h:8010"
[[server]]
name = "decode"
role = "decode"
url = "http://h:8020"
[router]
url = "http://h:8000"
metrics = "http://h:8001/metrics"
[[service]]
name = "store"
kind = "mooncake"
metrics = "http://h:9003/metrics"
[[service]]
name = "client0"
kind = "mooncake_client"
metrics = "http://h:19300/metrics"
[[service]]
name = "client1"
kind = "mooncake_client"
metrics = "http://h:19301/metrics"
[[service]]
name = "owner-without-metrics"
kind = "mooncake"
'''
    parsed = spec.parse(tomllib.loads(text))
    (scrape,) = [line for line in record.plan(parsed)["processes"] if line.startswith("/metrics")]
    assert f"{count} targets every " in scrape
    if disabled:
        assert f"{disabled} Mooncake targets disabled" in scrape
    else:
        assert "disabled" not in scrape
    parsed["record"]["scrape"] = False
    assert not any(line.startswith("/metrics") for line in record.plan(parsed)["processes"])


def test_plan_counts_other_service_metrics_without_mooncake_opt_in():
    parsed = spec.parse(tomllib.loads('''
[[server]]
name = "server"
role = "standalone"
url = "http://h:8000"
[[service]]
name = "other"
kind = "atom"
metrics = "http://h:8001/metrics"
'''))
    (scrape,) = [line for line in record.plan(parsed)["processes"] if line.startswith("/metrics")]
    assert "2 targets every " in scrape and "disabled" not in scrape
