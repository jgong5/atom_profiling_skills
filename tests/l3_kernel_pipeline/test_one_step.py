import json
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
from atom.model_engine.run_labels import build_run_label

import l3_one_step
from l3_one_step import step_plan


def label(ctx, tok, cudagraph=False, prefill=True, running_bs=None, running_tokens=None):
    ctx = np.array(ctx)
    batch = SimpleNamespace(context_lens=ctx, total_tokens_num=tok, num_scheduled_tokens=ctx,
                            total_seqs_num_prefill=0, total_seqs_num_decode=len(ctx), num_spec_step=0)
    return build_run_label(is_prefill=prefill, use_cudagraph=cudagraph, is_dummy=False, tbo_on=False,
                           scheduled_bs=len(ctx), batch=batch, running_bs=running_bs or len(ctx),
                           running_tokens=running_tokens)


@pytest.mark.parametrize("lab, lengths, out", [
    # unpadded prefill, ctx truncated past five sequences: tok split evenly
    (label([1024] * 8, 8192), [1024] * 8, 1),
    (label([1024] * 8, 8195), [1025] * 3 + [1024] * 5, 1),
    # padded prefill, every ctx shown and summing to tok: the ctx lengths
    (label([300, 300, 400], 1000, running_tokens=1024), [300, 300, 400], 1),
    (label([5000], 5000), [5000], 1),
    # ctx past tok (a cached prefix): tok split evenly
    (label([600, 600, 600], 1001), [334, 334, 333], 1),
    # eager decode: ctx less the token the prefill generated
    (label([101, 201, 301], 3, prefill=False), [100, 200, 300], 16),
    (label([100, 200, 300, 9, 9, 9, 9], 7, prefill=False), [199] * 7, 16),
    # CUDAGraph decode, padded and not: the graph's rows of 1024 tokens
    (label([50] * 5, 5, cudagraph=True, prefill=False, running_bs=8), [1024] * 8, 16),
    (label([50] * 4, 4, cudagraph=True, prefill=False), [1024] * 4, 16),
])
def test_step_plan(lab, lengths, out):
    assert step_plan(lab) == (lengths, out)


def test_decode_takes_input_length():
    lab = label([50] * 5, 5, cudagraph=True, prefill=False, running_bs=8)
    assert lab.startswith("decode[bs=5/8 ")
    assert step_plan(lab, 512) == ([512] * 8, 16)


def test_rejects_dummy_step():
    with pytest.raises(ValueError):
        step_plan("dummy_prefill[bs=1 tok=1 ctx=1]")


class FakeLLM:
    tokenizer = SimpleNamespace(vocab_size=1000)
    calls = []

    def generate(self, prompts, params):  # no start_profile: calling it would raise
        self.calls.append((prompts, params))
        return prompts


def test_main_runs_one_generate_without_profiler(monkeypatch):
    seen = {}

    class Args(l3_one_step.EngineArgs):
        @classmethod
        def from_cli_args(cls, a):
            seen["batched"] = a.max_num_batched_tokens
            return SimpleNamespace(create_engine=FakeLLM)

    monkeypatch.setattr(l3_one_step, "EngineArgs", Args)
    l3_one_step.main(["--model", "m", "--from-label", "prefill[bs=2 tok=20000 ctx=[10000, 10000]]"])
    assert seen["batched"] == 20000
    [(prompts, params)] = FakeLLM.calls
    assert [len(p) for p in prompts] == [10000, 10000] and prompts[0] != prompts[1]
    assert all(0 <= t < 1000 for p in prompts for t in p)
    assert (params.max_tokens, params.ignore_eos) == (1, True)


def test_decode_prompts_are_corpus_slices(monkeypatch):
    class TextLLM(FakeLLM):
        tokenizer = SimpleNamespace(vocab_size=1000, encode=lambda text, add_special_tokens: list(range(len(text))))

    class Args(l3_one_step.EngineArgs):
        @classmethod
        def from_cli_args(cls, a):
            return SimpleNamespace(create_engine=TextLLM)

    monkeypatch.setattr(l3_one_step, "EngineArgs", Args)
    FakeLLM.calls.clear()
    l3_one_step.main(["--model", "m", "--from-label", "decode[bs=2 tok=2 d=2]", "--input-length", "3000"])
    [(prompts, params)] = FakeLLM.calls
    # Each prompt is a run of consecutive corpus positions, beyond the 1000-token vocabulary.
    assert [len(p) for p in prompts] == [3000, 3000] and prompts[0] != prompts[1]
    assert all(p == list(range(p[0], p[0] + 3000)) for p in prompts)
    assert (params.max_tokens, params.ignore_eos) == (16, True)


def test_temperature_and_tokens_out(monkeypatch, tmp_path):
    class TokenLLM(FakeLLM):
        def generate(self, prompts, params):
            self.calls.append((prompts, params))
            return [{"token_ids": [i, len(p)]} for i, p in enumerate(prompts)]

    class Args(l3_one_step.EngineArgs):
        @classmethod
        def from_cli_args(cls, a):
            return SimpleNamespace(create_engine=TokenLLM)

    monkeypatch.setattr(l3_one_step, "EngineArgs", Args)
    out = tmp_path / "t.json"
    FakeLLM.calls.clear()
    l3_one_step.main(["--model", "m", "--bs", "3", "--input-length", "5", "--temperature", "0", "--tokens-out", str(out)])
    [(_, params)] = FakeLLM.calls
    assert params.temperature == 0
    assert json.loads(out.read_text()) == [[0, 5], [1, 5], [2, 5]]

    # Without the flags: ATOM's default temperature, and no token file.
    FakeLLM.calls.clear()
    out.unlink()
    l3_one_step.main(["--model", "m", "--bs", "3", "--input-length", "5"])
    [(_, params)] = FakeLLM.calls
    assert params.temperature == l3_one_step.SamplingParams().temperature
    assert not out.exists()


def test_spawn_reimport_runs_nothing():
    # A spawned worker re-imports the file as __mp_main__; that must not build an engine.
    ns = runpy.run_path(l3_one_step.__file__, run_name="__mp_main__")
    assert "main" in ns
