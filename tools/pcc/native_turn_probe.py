# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare native token streaming, turn boundaries and cold continuation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from branch_model_probe import row_digest
from probe import FIXTURE, write_json

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--short-oracle", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    backend = PCCBackend(args.model, 2071, trust_remote_code=True)
    try:
        graphs = backend.work_counters()["reference_expert_graphs_at_open"]
        assert graphs == backend._text["num_hidden_layers"]
        model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
        rows = json.loads(args.oracle.read_text())["branches"]["left"]["rows"]
        if args.mode == "capture":
            prefix = (FIXTURE * (2055 // len(FIXTURE) + 1))[:2055]
            root = model.create(prefix)
            assert row_digest(model.next_logits(root)) == rows[0]
            start = model.start_generation(root, {"allowed": [123]}, "turn")
            model.store.fork("turn", start)
            emitted = []
            before = backend.work_counters()
            turn = model.generate_turn(
                start, 8, on_token=emitted.append, interrupted=lambda: len(emitted) == 3
            )
            after = backend.work_counters()
            assert turn.interrupted and emitted == [123] * 3
            assert list(turn.token_ids) == emitted
            assert (
                after["frontier_rows_exported"] - before["frontier_rows_exported"] == 1
            )
            assert after["forward_tokens"] - before["forward_tokens"] == 3
            assert turn.logits == model.next_logits(turn.snapshot_id)
            assert row_digest(turn.logits) == rows[3]
            reference = model.generate(start, 3)
            assert model.controller(turn.snapshot_id) == model.controller(
                reference.snapshot_id
            )
            receipt = model.save_branch("turn", 0, turn.snapshot_id, "interrupt")
            if args.short_oracle:
                short = json.loads(args.short_oracle.read_text())
                short_root = model.create(prefix[:67])
                assert (
                    row_digest(model.next_logits(short_root)) == short["row_sha256"][0]
                )
                greedy = model.start_generation(short_root, {"temperature": 0}, "short")
                short_turn = model.generate_turn(greedy, 3)
                assert list(short_turn.token_ids) == short["token_ids"][:3]
                assert row_digest(short_turn.logits) == short["row_sha256"][3]
            write_json(
                args.directory / "turn.json",
                dict(
                    snapshot=turn.snapshot_id,
                    before=before,
                    after=after,
                    receipt=receipt,
                    worker=backend.native_pid,
                    expert_graphs=graphs,
                ),
            )
        else:
            saved = json.loads((args.directory / "turn.json").read_text())
            assert saved["worker"] != backend.native_pid
            snapshot = saved["snapshot"]
            receipt = model.restore_checkpoint(snapshot)
            assert (
                receipt["forward_tokens"] == 0
                and row_digest(model.next_logits(snapshot)) == rows[3]
            )
            before = backend.work_counters()
            turn = model.generate_turn(snapshot, 5)
            after = backend.work_counters()
            assert not turn.interrupted and turn.token_ids == (123,) * 5
            assert turn.logits == model.next_logits(turn.snapshot_id)
            assert row_digest(turn.logits) == rows[8]
            assert (
                after["frontier_rows_exported"] - before["frontier_rows_exported"] == 1
            )
            assert after["forward_tokens"] - before["forward_tokens"] == 5
            greedy = model.start_generation(snapshot, {"temperature": 0}, "plain")
            untouched = model.generate_turn(greedy, 4, interrupted=lambda: True)
            assert untouched.snapshot_id == greedy and not untouched.token_ids
            ordinary = model.generate_turn(greedy, 4)
            serial = model.generate(greedy, 4)
            assert ordinary.token_ids == serial.accepted_tokens
            assert ordinary.logits == model.next_logits(serial.snapshot_id)
            assert model.controller(ordinary.snapshot_id) == model.controller(
                serial.snapshot_id
            )
            # Compare wall time at the same consumed boundary and token budget.
            times = []
            for i in range(7):
                for native in [True, False] if i % 2 else [False, True]:
                    t = perf_counter()
                    result = (model.generate_turn if native else model.generate)(
                        snapshot, 12
                    )
                    duration = perf_counter() - t
                    assert model.history(result.snapshot_id)[-12:] == (123,) * 12
                    times.append(dict(warmup=i == 0, native=native, seconds=duration))
                    write_json(args.directory / "turn-speed.json", times)
            write_json(
                args.directory / "turn-reopen.json",
                dict(
                    before=before,
                    after=after,
                    worker=backend.native_pid,
                    receipt=receipt,
                    last_row=rows[8],
                    greedy_tokens=ordinary.token_ids,
                    greedy_final_row=row_digest(ordinary.logits),
                ),
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
