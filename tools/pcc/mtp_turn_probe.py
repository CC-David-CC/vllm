# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare PCC speculative turn boundaries against full depth-zero logit rows."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from branch_model_probe import row_digest
from probe import FIXTURE, write_json

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.checkpoint import canonical_json
from vllm.entrypoints.pcc.model import PCCBranchingModel


def controller_digest(state):
    return hashlib.sha256(canonical_json(state).encode()).hexdigest()


def check_turn(turn, oracle, start, end):
    assert list(turn.token_ids) == oracle["token_ids"][start:end]
    assert row_digest(turn.logits) == oracle["row_sha256"][end]


def run(args, backend):
    model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
    for oracle_path in args.oracles:
        oracle = json.loads(oracle_path.read_text())
        length = oracle["prefix_length"]
        dest = args.directory / f"cut-{length}.json"
        if args.mode == "reopen":
            saved = json.loads(dest.read_text())
            assert saved["worker"] != backend.native_pid
            before = backend.work_counters()
            receipt = model.restore_checkpoint(saved["snapshot"])
            assert receipt["forward_tokens"] == 0
            assert (
                row_digest(model.next_logits(saved["snapshot"]))
                == oracle["row_sha256"][2]
            )
            assert backend.work_counters()["forward_tokens"] == before["forward_tokens"]
            turn = model.generate_turn(saved["snapshot"], 6)
            check_turn(turn, oracle, 2, 8)
            assert (
                controller_digest(model.controller(turn.snapshot_id))
                == saved["controller_sha256"]
            )
            assert backend.last_execution_receipt == saved["resume_schedule"]
            verified = (
                backend.work_counters()["forward_tokens"] - before["forward_tokens"]
            )
            assert (
                verified
                == saved["resume_target_forwards"]
                == backend.last_native_request["verified_target_tokens"]
            )
            write_json(
                args.directory / f"reopen-{length}.json",
                dict(
                    worker=backend.native_pid,
                    verified_target_tokens=verified,
                    cold_prefix_forwards=0,
                    frontier_sha256=row_digest(turn.logits),
                    tokens=list(turn.token_ids),
                ),
            )
            continue
        prefix = (FIXTURE * (length // len(FIXTURE) + 1))[:length]
        root = model.create(prefix)
        assert row_digest(model.next_logits(root)) == oracle["row_sha256"][0]
        start = model.start_generation(root, {"temperature": 0}, f"greedy-{length}")
        model.store.fork(f"cut-{length}", start)
        for k in range(1, 9):
            turn = model.generate_turn(start, k)
            check_turn(turn, oracle, 0, k)
        expected_controller = model.controller(turn.snapshot_id)
        emitted = []
        cut = model.generate_turn(
            start,
            8,
            on_token=emitted.append,
            interrupted=lambda emitted=emitted: len(emitted) == 2,
        )
        assert cut.interrupted and tuple(emitted) == cut.token_ids
        check_turn(cut, oracle, 0, 2)
        cut_schedule = backend.last_execution_receipt.copy()
        receipt = model.save_branch(
            f"cut-{length}", 0, cut.snapshot_id, f"interrupt-{length}"
        )
        before = backend.work_counters()
        warm = model.generate_turn(cut.snapshot_id, 6)
        check_turn(warm, oracle, 2, 8)
        after = backend.work_counters()
        assert model.controller(warm.snapshot_id) == expected_controller
        write_json(
            dest,
            dict(
                worker=backend.native_pid,
                snapshot=cut.snapshot_id,
                cut_schedule=cut_schedule,
                resume_schedule=backend.last_execution_receipt,
                resume_target_forwards=after["forward_tokens"]
                - before["forward_tokens"],
                save=receipt,
                controller_sha256=controller_digest(expected_controller),
                checked_full_rows=9,
                terminal_sha256=row_digest(warm.logits),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mtp-depth", type=int, choices=range(1, 4), required=True)
    parser.add_argument("--reference-gdn-sum", action="store_true")
    parser.add_argument("--oracles", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with closing(
        PCCBackend(
            args.model,
            2071,
            trust_remote_code=True,
            mtp_depth=args.mtp_depth,
            reference_gdn_sum=args.reference_gdn_sum,
        )
    ) as backend:
        run(args, backend)


if __name__ == "__main__":
    main()
