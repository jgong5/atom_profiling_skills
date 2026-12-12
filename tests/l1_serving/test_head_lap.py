# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The PP head's idle lap under the real catalog: the hook armed by the head's own trigger on toy modules
that carry the catalog's module and qualnames records a fixed set of spans a lap."""

import os
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[2] / "skills" / "l1-serving" / "runtime"
LAPS = 200

# An idle lap as ATOM main runs it with requests unfinished and nothing to launch: schedule (and its
# three helpers) returns None, the idle KV advance, flush_pp_send, the kv_status poll, collect.
_TREE = {
    "atom/__init__.py": "", "atom/model_engine/__init__.py": "", "atom/distributed/__init__.py": "",
    "aiter/__init__.py": "", "aiter/dist/__init__.py": "",
    "aiter/dist/shm_broadcast.py": """
        import contextlib

        class MessageQueue:
            @contextlib.contextmanager
            def acquire_write(self):
                yield bytearray(8)

            def enqueue(self, msg):
                with self.acquire_write() as buf:
                    buf[0] = len(msg)
        """,
    "atom/model_engine/block_table_codec.py": """
        class BlockTableDeltaEncoder:
            def encode_rpc(self, name, args):
                return args
        """,
    "atom/model_engine/async_proc.py": """
        from aiter.dist.shm_broadcast import MessageQueue
        from atom.model_engine.block_table_codec import BlockTableDeltaEncoder

        class AsyncIOProcManager:
            def __init__(self):
                self.mq, self.enc = MessageQueue(), BlockTableDeltaEncoder()

            def call_func(self, func_name, *args, wait_out=False):
                self.mq.enqueue((func_name, *self.enc.encode_rpc(func_name, args)))

            def call_func_with_aggregation(self, func_name, *args):
                self.mq.enqueue((func_name, *args))  # the next aggregation; nothing complete
        """,
    "atom/model_engine/scheduler.py": """
        class Scheduler:
            def schedule(self):
                self._early_load_tier_prefixes()
                self._prioritize_ready_remote_kv_requests()
                self._prefetch_waiting_lookups()
                return None

            def _early_load_tier_prefixes(self):
                pass

            def _prioritize_ready_remote_kv_requests(self):
                pass

            def _prefetch_waiting_lookups(self):
                pass
        """,
    "atom/distributed/pp_transport.py": """
        class PPStageTransport:
            def recv_kv_status(self):
                return []
        """,
    "atom/model_engine/engine_core.py": """
        class EngineCore:
            def _advance_idle_kv_transfer(self):
                pass  # throttled: most laps return here
        """,
    "atom/model_engine/pp_engine_core.py": """
        from atom.distributed.pp_transport import PPStageTransport
        from atom.model_engine.async_proc import AsyncIOProcManager
        from atom.model_engine.engine_core import EngineCore
        from atom.model_engine.scheduler import Scheduler

        class PPEngineCoreProc(EngineCore):
            def __init__(self):
                self.scheduler, self.runner_mgr, self.pp_transport = Scheduler(), AsyncIOProcManager(), PPStageTransport()
                self._in_flight = []

            def _head_busy_loop(self, laps):
                for _ in range(laps):
                    self._pp_head_step()

            def _pp_head_step(self):
                if self.scheduler.schedule() is None:
                    self._advance_idle_kv_transfer()
                self.runner_mgr.call_func("flush_pp_send", wait_out=True)
                self._poll_kv_transfer_progress()
                self._collect_pp_completions(1)

            def _poll_kv_transfer_progress(self):
                self.runner_mgr.call_func_with_aggregation("async_proc_aggregation")
                self.pp_transport.recv_kv_status()

            def _collect_pp_completions(self, poll_ms):
                while self._in_flight:
                    pass
        """,
}

_CHILD = """
import gc, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import atom_sysprof_spans as spans
spans.install()
gc.disable()
from atom.model_engine.pp_engine_core import PPEngineCoreProc
PPEngineCoreProc()._head_busy_loop(int(sys.argv[3]))
spans.stop()
print(spans._S["drain_path"])
"""


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the hook needs CPython 3.12 sys.monitoring")
def test_an_idle_head_lap_records_only_its_cost_row(sp, tmp_path):
    for rel, src in _TREE.items():
        (tmp_path / "tree" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tree" / rel).write_text(textwrap.dedent(src))
    env = {k: v for k, v in os.environ.items() if not k.startswith("ATOM_SYSPROF")}
    env.update(ATOM_SYSPROF_SPANS_DIR=str(tmp_path / "out"), ATOM_SYSPROF_SPANS_RECORDS=str(1 << 16))
    p = subprocess.run([sys.executable, "-I", "-c", _CHILD, str(RUNTIME), str(tmp_path / "tree"), str(LAPS)],
                       env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr[-3000:]
    out = sp.load("atom_sysprof_spans").decode(p.stdout.split()[-1])
    assert out["meta"]["role"] == "pp_head_engine"
    labels = Counter(s[1] for s in out["slices"])
    cpu = {s[1] for s in out["slices"] if s[6] is not None}
    assert labels == {k: LAPS for k in ("head.step", "schedule", "poll.idle", "dispatch.rpc", "poll", "collect")}
    assert cpu == {"schedule", "dispatch.rpc"}
    assert (out["stats"]["records"], out["stats"]["args"], out["gc"]) == (16 * LAPS, 0, [])
