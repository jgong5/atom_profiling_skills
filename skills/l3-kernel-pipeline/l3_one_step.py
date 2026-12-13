"""One generate() call of an ATOM engine that runs one step of a given shape.

L3 launches this under rocprofv3; it starts no profiler of its own. With
`--from-label`, the prompts and output length come from an L2 step label, so
the engine schedules exactly that step's batch; prompts are token-id lists, so
no tokenizer decides their length. A decode step's prompts are slices of the
tokenized corpus AIPerf draws its synthetic prompts from, since MoE routing
and so the decode MoE time follow the token content; other prompts are random
token ids. Run it with `--enforce-eager` and the served instance's TP.
"""
import importlib.util
import json
import random
import re
from pathlib import Path

from atom import SamplingParams
from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser

# Decodes per run: the step L3 reads is every decode but the last, which
# surfaces the final token a step late (ATOM's deferred output).
DECODE_OUTPUT = 16


def step_plan(label, input_length=None):
    """(prompt lengths, output length) that reproduce the step `label` names.

    `label` is an ATOM step label (`build_run_label`): `prefill[...]`,
    `eager_decode[...]` or the CUDAGraph `decode[...]`. A prefill gets prompts
    summing to its scheduled tokens and output length 1; a decode gets prompts
    one token short of its context, since the decode step's context counts the
    token the prefill generated, and output length DECODE_OUTPUT.
    """
    m = re.fullmatch(r"(prefill|eager_decode|decode)\[(.*)\]", label)
    if not m:
        raise ValueError(f"not a real prefill or decode step label: {label!r}")
    kind, body = m.groups()
    bs = re.search(r"\bbs=(\d+)(?:/(\d+))?", body)
    if not bs:
        raise ValueError(f"no bs= in {label!r}")
    if kind == "decode":
        # The graph's rows, what the replayed kernels ran at; no ctx on this path.
        return [input_length or 1024] * int(bs.group(2) or bs.group(1)), DECODE_OUTPUT
    b = int(bs.group(1))
    ctx = re.search(r"\bctx=(?:(\d+)|\[([\d, ]*)\](\.\.\.)?)", body)
    if not ctx:
        raise ValueError(f"no ctx= in {label!r}")
    shown = [int(ctx.group(1))] if ctx.group(1) else [int(c) for c in ctx.group(2).split(",")]
    all_shown = not ctx.group(3)
    if kind == "eager_decode":
        if all_shown:
            return [c - 1 for c in shown], DECODE_OUTPUT
        return [round(sum(shown) / len(shown)) - 1] * b, DECODE_OUTPUT
    tok = re.search(r"\btok=(\d+)", body)
    if not tok:
        raise ValueError(f"no tok= in {label!r}")
    t = int(tok.group(1))
    if all_shown and sum(shown) == t:
        return shown, 1
    q, r = divmod(t, b)
    return [q + 1] * r + [q] * (b - r), 1


def text_prompts(tokenizer, lengths, rng):
    """One contiguous slice of AIPerf's tokenized corpus per length, at a random offset."""
    corpus = Path(importlib.util.find_spec("aiperf").origin).parent / "dataset/generator/assets/shakespeare.txt"
    ids = tokenizer.encode(corpus.read_text(), add_special_tokens=False)
    return [ids[o:o + n] for n in lengths for o in [rng.randrange(len(ids) - n)]]


def main(argv=None):
    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--input-length", type=int, default=None, help="default 1024")
    p.add_argument("--output-length", type=int, default=1)
    p.add_argument("--from-label", help="an L2 step label; sets the prompts and output length")
    p.add_argument("--temperature", type=float, help="sampling temperature (0 is greedy); default ATOM's")
    p.add_argument("--tokens-out", help="write each output's token ids, in prompt order, to this JSON file")
    a = p.parse_args(argv)
    if a.from_label:
        lengths, out_len = step_plan(a.from_label, a.input_length)
        if a.from_label.startswith("prefill"):
            # Keep the prefill in one chunk, as the step ran.
            a.max_num_batched_tokens = max(a.max_num_batched_tokens, sum(lengths))
    else:
        lengths, out_len = [a.input_length or 1024] * a.bs, a.output_length
    llm = EngineArgs.from_cli_args(a).create_engine()
    rng = random.Random(0)
    if a.from_label and not a.from_label.startswith("prefill"):
        prompts = text_prompts(llm.tokenizer, lengths, rng)
    else:
        vocab = llm.tokenizer.vocab_size
        prompts = [[rng.randrange(vocab) for _ in range(n)] for n in lengths]
    print(f"l3_one_step: {len(lengths)} prompts of {lengths} tokens, output length {out_len}", flush=True)
    # Only a given temperature is passed, so a run without one samples at ATOM's default.
    temp = {} if a.temperature is None else {"temperature": a.temperature}
    out = llm.generate(prompts, SamplingParams(max_tokens=out_len, ignore_eos=True, **temp))
    print("l3_one_step: done,", len(out), "outputs", flush=True)
    if a.tokens_out:
        # generate() returns the outputs in prompt order.
        Path(a.tokens_out).write_text(json.dumps([o["token_ids"] for o in out]))


# The guard matters: the engine spawns workers, which re-import this file.
if __name__ == "__main__":
    main()
