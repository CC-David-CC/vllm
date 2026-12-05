# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check bounded PCC prefill batches and cold continuation against Torch fixtures."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import torch
from branch_model_probe import row_digest
from probe import FIXTURE, write_json
from safetensors.torch import load_file
from torch_reference import MAX_ABS, MAX_RMS

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


def run(args, backend):
    model = PCCBranchingModel(args.output / "store", backend, backend.profile)
    for path in args.oracles:
        oracle = json.loads((path / "public.json").read_text())
        length = oracle["prefix_length"]
        output = args.output / f"capture-{length}.json"
        if args.mode == "capture":
            tokens = (FIXTURE * ((length + len(FIXTURE) - 1) // len(FIXTURE)))[:length]
            before = backend.work_counters()["forward_tokens"]
            root = model.create(tokens)
            assert backend.work_counters()["forward_tokens"] - before == length
            chunks = backend.last_execution_receipt["chunks"]
            assert chunks == [
                [i, min(args.prefill_chunk, length - i)]
                for i in range(0, length, args.prefill_chunk)
            ]
            row = torch.tensor(model.next_logits(root))
            reference = load_file(path / "reference/torch-frontier.safetensors")[
                "logits"
            ].flatten()
            error = row.double() - reference.double()
            maximum = error.abs().max().item()
            rms = error.square().mean().sqrt().item()
            torch_pass = (
                maximum <= MAX_ABS
                and rms <= MAX_RMS
                and row.argmax() == reference.argmax()
            )
            start = model.start_generation(root, {"temperature": 0}, f"chunk-{length}")
            model.checkpoint(start)
            warm = model.generate_turn(start, 8)
            write_json(
                output,
                dict(
                    worker=backend.native_pid,
                    snapshot=start,
                    chunks=chunks,
                    torch_pass=bool(torch_pass),
                    max_abs=maximum,
                    rms=rms,
                    seed_match=int(row.argmax()) == int(reference.argmax()),
                    saved_row=row_digest(model.next_logits(start)),
                    tokens=list(warm.token_ids),
                    terminal_row=row_digest(warm.logits),
                ),
            )
        else:
            saved = json.loads(output.read_text())
            assert saved["worker"] != backend.native_pid
            before = backend.work_counters()["forward_tokens"]
            receipt = model.restore_checkpoint(saved["snapshot"])
            assert (
                receipt["forward_tokens"] == 0
                and before == backend.work_counters()["forward_tokens"]
            )
            assert (
                row_digest(model.next_logits(saved["snapshot"])) == saved["saved_row"]
            )
            cold = model.generate_turn(saved["snapshot"], 8)
            assert (
                list(cold.token_ids) == saved["tokens"]
                and row_digest(cold.logits) == saved["terminal_row"]
            )
            assert backend.work_counters()["forward_tokens"] - before == len(
                cold.token_ids
            )
            write_json(
                args.output / f"reopen-{length}.json",
                dict(
                    worker=backend.native_pid,
                    prefix_forwards=0,
                    committed=len(cold.token_ids),
                    terminal_row=saved["terminal_row"],
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--prefill-chunk", type=int, required=True)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"))
    parser.add_argument("--reference-grouped-qsa", action="store_true")
    parser.add_argument("--oracles", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    with closing(
        PCCBackend(
            args.model,
            args.capacity,
            trust_remote_code=True,
            prefill_chunk=args.prefill_chunk,
            kv_cache_dtype=args.kv_cache_dtype,
            reference_grouped_qsa=args.reference_grouped_qsa,
        )
    ) as backend:
        run(args, backend)


if __name__ == "__main__":
    main()
