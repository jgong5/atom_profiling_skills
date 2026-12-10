# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""runsrc: the engine-log clock."""

import datetime as dt
import io

import pytest

START = dt.datetime(2026, 1, 5, 23, 30, tzinfo=dt.timezone.utc).timestamp()


@pytest.mark.parametrize("gmtoff", [0, 8 * 3600, -5 * 3600])
def test_log_clock_steps_the_day_and_applies_the_zone(gmtoff):
    from hostview.runsrc import LogSlice

    start = START
    loc = start + gmtoff
    hms = lambda s: f"{int(s // 3600) % 24:02d}:{int(s // 60) % 60:02d}:{int(s) % 60:02d}"  # noqa: E731
    text = "".join(f"[atom {hms(loc % 86400 + d)}] Engine 000: x\n" for d in (600, 1800, 3600)) + "no stamp Engine 000\n"
    got = [t for t, _ in LogSlice(None, start, gmtoff).stamped(io.StringIO(text), "Engine 000")]
    assert got == [start + 600, start + 1800, start + 3600]
    first_past_midnight = f"[atom {hms(loc % 86400 + 3 * 3600)}] Engine 000\n"  # 02:30 local, after a 23:30 start
    assert [t for t, _ in LogSlice(None, start, gmtoff).stamped(io.StringIO(first_past_midnight), "Engine")] == \
        [start + 3 * 3600]
