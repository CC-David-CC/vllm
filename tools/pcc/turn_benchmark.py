# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure warmed PCC token delivery and verify interrupted turns in a new process."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from branch_model_probe import row_digest
from context_time_travel.execution_receipt import tokens_digest
from probe import FIXTURE, write_json

from vllm import SamplingParams
from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel
from vllm.sampling_params import RequestOutputKind

PROMPTS = (
    (
        "Describe how a modern freight rail network works, covering scheduling, "
        "yards, and signaling. Give a detailed explanation.\n"
    ),
    (
        "Write a detailed guide for designing a rainwater collection system for "
        "a small community garden.\n"
    ),
    (
        "Write a long opening chapter about an archivist investigating an abandoned "
        "observatory. Include dialogue.\n"
    ),
    (
        "Explain the process of restoring a historic mechanical clock, with a "
        "section for each stage.\n"
    ),
    (
        "Write a detailed account of how fresh produce reaches a city market, "
        "from farm to final stall.\n"
    ),
)


def capture(model, directory):
    backend = model.backend
    trials = []
    for index, prompt in enumerate((PROMPTS[0], *PROMPTS)):
        ids = backend._engine.get_tokenizer().encode(prompt, add_special_tokens=False)
        root = model.start_generation(model.create(ids), {"temperature": 0}, "greedy")
        before = backend.work_counters()
        times = []
        start = perf_counter()
        turn = model.generate_turn(
            root, 512, on_token=lambda _, record=times.append: record(perf_counter())
        )
        end = perf_counter()
        after = backend.work_counters()
        n = len(turn.token_ids)
        assert n == len(times) and n > 1
        assert after["frontier_rows_exported"] - before["frontier_rows_exported"] == 1
        assert after["forward_tokens"] - before["forward_tokens"] == n
        trials.append(
            dict(
                warmup=index == 0,
                input_tokens=len(ids),
                output_tokens=n,
                decode_tps=(n - 1) / (times[-1] - times[0]),
                turn_tps=n / (end - start),
                seal_ms=1000 * (end - times[-1]),
                final_row=row_digest(turn.logits),
                token_ids_sha256=tokens_digest(turn.token_ids),
            )
        )
        write_json(directory / "speed.json", trials)
        if index == 1:
            checkpoint(model, directory, "short", root, 17)

    ids = (FIXTURE * (2055 // len(FIXTURE) + 1))[:2055]
    root = model.start_generation(model.create(ids), {"temperature": 0}, "long")
    checkpoint(model, directory, "long", root, 3)


def checkpoint(model, directory, name, root, cut):
    uninterrupted = model.generate_turn(root, cut + 8)
    emitted = []
    turn = model.generate_turn(
        root, cut + 8, on_token=emitted.append, interrupted=lambda: len(emitted) == cut
    )
    assert turn.interrupted and tuple(emitted) == uninterrupted.token_ids[:cut]
    model.store.fork(name, root)
    model.save_branch(name, 0, turn.snapshot_id, f"interrupt-{name}")
    more = model.generate_turn(turn.snapshot_id, 8)
    assert more.token_ids == uninterrupted.token_ids[cut:] and len(more.token_ids) == 8
    assert row_digest(more.logits) == row_digest(uninterrupted.logits)
    write_json(
        directory / f"{name}.json",
        dict(
            snapshot=turn.snapshot_id,
            worker=model.backend.native_pid,
            position=len(model.history(turn.snapshot_id)),
            row=row_digest(turn.logits),
            next_tokens=more.token_ids,
            next_row=row_digest(more.logits),
        ),
    )


def reopen(model, directory, name):
    saved = json.loads((directory / f"{name}.json").read_text())
    assert model.backend.native_pid != saved["worker"]
    receipt = model.restore_checkpoint(saved["snapshot"])
    assert receipt["forward_tokens"] == 0
    assert row_digest(model.next_logits(saved["snapshot"])) == saved["row"]
    before = model.backend.work_counters()
    more = model.generate_turn(saved["snapshot"], 8)
    after = model.backend.work_counters()
    assert list(more.token_ids) == saved["next_tokens"]
    assert row_digest(more.logits) == saved["next_row"]
    assert after["forward_tokens"] - before["forward_tokens"] == 8
    assert after["frontier_rows_exported"] - before["frontier_rows_exported"] == 1
    write_json(
        directory / f"{name}-reopen.json",
        dict(
            receipt=receipt,
            next_tokens=more.token_ids,
            next_row=row_digest(more.logits),
            before=before,
            after=after,
        ),
    )


def public_decode(backend, directory):
    """Run the ordinary vLLM scheduler on an idle engine with identical settings."""
    expected = json.loads((directory / "speed.json").read_text())
    engine = backend._engine.llm_engine
    trials = []
    for index, prompt in enumerate((PROMPTS[0], *PROMPTS)):
        ids = backend._engine.get_tokenizer().encode(prompt, add_special_tokens=False)
        params = SamplingParams(
            temperature=0,
            max_tokens=512,
            detokenize=False,
            stop_token_ids=backend.profile["execution"]["eos_tokens"],
            output_kind=RequestOutputKind.DELTA,
        )
        tokens, times = [], []
        engine.add_request(str(index), {"prompt_token_ids": ids}, params)
        while engine.has_unfinished_requests():
            for request in engine.step():
                (output,) = request.outputs
                now = perf_counter()
                tokens.extend(output.token_ids)
                times.extend([now] * len(output.token_ids))
        same = tokens_digest(tokens) == expected[index]["token_ids_sha256"]
        trials.append(
            dict(
                warmup=index == 0,
                output_tokens=len(tokens),
                decode_tps=(len(tokens) - 1) / (times[-1] - times[0]),
                same_tokens=same,
            )
        )
        write_json(directory / "public-speed.json", trials)
    assert all(t["same_tokens"] for t in trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen", "public"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--profile", choices=("experimental-blackwell-fp8", "reference"), required=True
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    backend = PCCBackend(
        args.model, 2071, trust_remote_code=True, execution_profile=args.profile
    )
    try:
        if args.mode == "public":
            public_decode(backend, args.directory)
            return
        model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
        if args.mode == "capture":
            capture(model, args.directory)
        else:
            for name in ("short", "long"):
                reopen(model, args.directory, name)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
