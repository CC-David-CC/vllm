# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the PCC history/controller API with native vLLM images."""

import argparse
import hashlib
import json
import os
import struct
from concurrent.futures import CancelledError
from pathlib import Path

from context_time_travel.store import Conflict
from cow_worker import BRANCHES
from probe import FIXTURE, write_json

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


def row_digest(row):
    return hashlib.sha256(struct.pack(f"<{len(row)}f", *row)).hexdigest()


def capture(model, prefix, oracle, directory):
    backend = model.backend
    root = model.create(prefix)
    assert backend.work_counters()["forward_tokens"] == len(prefix)
    frontier = row_digest(model.next_logits(root))
    tips, histories, measured = {}, {}, {}
    for name, token in BRANCHES.items():
        model.store.fork(name, root)
        tips[name] = model.start_generation(
            root, {"allowed": [token], "temperature": 1.0}, name
        )
        histories[name] = []
        measured[name] = [frontier]
    for step in range(8):
        for name, token in BRANCHES.items():
            start = backend.work_counters()["forward_tokens"]
            gen = model.generate(tips[name], 1)
            assert gen.accepted_tokens == (token,)
            tips[name] = gen.snapshot_id
            histories[name].append(gen.snapshot_id)
            assert model.history(gen.snapshot_id) == tuple(
                prefix + [token] * (step + 1)
            )
            assert model.controller(gen.snapshot_id)["next_draw"] == step + 1
            measured[name].append(row_digest(model.next_logits(gen.snapshot_id)))
            assert backend.work_counters()["forward_tokens"] - start == 1
    for name in BRANCHES:
        assert measured[name] == oracle["branches"][name]["rows"]
    assert model.controller(root) == {"status": "idle"}
    assert row_digest(model.next_logits(root)) == frontier

    checkpoint = histories["left"][2]
    receipt = model.save_branch("left", 0, checkpoint, "publish-left")
    retry = model.save_branch("left", 0, checkpoint, "publish-left")
    assert retry == receipt
    try:
        model.store.move("left", 0, tips["left"], "stale-write")
        raise AssertionError("A stale branch revision advanced")
    except Conflict:
        pass
    start = backend.work_counters()["forward_tokens"]
    rewound = model.generate(checkpoint, 2)
    assert rewound.snapshot_id == histories["left"][4]
    nested = model.feed(checkpoint, [400, 400])
    assert model.history(nested) == tuple(prefix + [123] * 3 + [400] * 2)
    assert backend.work_counters()["forward_tokens"] - start == 4
    nested_row = row_digest(model.next_logits(nested))

    def cancel(point):
        assert point == "after_token_consume"
        raise CancelledError

    before = set(model.store.objects.iterdir())
    model._lease_fault = cancel
    try:
        model.feed(checkpoint, [181])
        raise AssertionError("Cancelled append was published")
    except CancelledError:
        pass
    finally:
        model._lease_fault = lambda point: None
    assert set(model.store.objects.iterdir()) == before
    assert model.store.head("left").tip == checkpoint
    result = {
        "pid": os.getpid(),
        "worker_pid": model.backend.native_pid,
        "root": root,
        "checkpoint": checkpoint,
        "profile_id": backend.profile["execution_profile_id"],
        "controller": model.controller(checkpoint),
        "rows": measured,
        "left_snapshots": histories["left"],
        "nested_row": nested_row,
        "work": backend.work_counters(),
        "receipt": receipt,
    }
    write_json(directory / "capture.json", result)


def reopen(model, directory):
    expected = json.loads((directory / "capture.json").read_text())
    assert expected["pid"] != os.getpid()
    assert expected["worker_pid"] != model.backend.native_pid
    sid = expected["checkpoint"]
    before = model.backend.work_counters()["forward_tokens"]
    receipt = model.restore_checkpoint(sid)
    assert row_digest(model.next_logits(sid)) == expected["rows"]["left"][3]
    assert model.controller(sid) == expected["controller"]
    assert model.backend.work_counters()["forward_tokens"] == before == 0
    hashes = []
    for index in range(4, 9):
        result = model.generate(sid, 1)
        sid = result.snapshot_id
        assert sid == expected["left_snapshots"][index - 1]
        hashes.append(row_digest(model.next_logits(sid)))
    assert hashes == expected["rows"]["left"][4:]
    assert model.backend.work_counters()["forward_tokens"] == 5
    write_json(
        directory / "reopen.json",
        {
            "pid": os.getpid(),
            "worker_pid": model.backend.native_pid,
            "prefix_forwards": before,
            "remaining_rows": hashes,
            "restore": receipt,
        },
    )


def boundary_forks(model, prefix, oracle, directory, *, cold):
    """Keep both durable children across native page growth and resident eviction."""
    backend = model.backend
    model.cache.entry_limit = 2
    initial = backend.work_counters()
    expected_forwards = 0 if cold else len(prefix)
    depth = model.profile["execution"]["speculative_depth"]

    def check_work(before, consumed):
        after = backend.work_counters()
        assert after["consumed_tokens"] - before["consumed_tokens"] == consumed
        verified = after["forward_tokens"] - before["forward_tokens"]
        assert consumed <= verified <= consumed * (depth + 1)
        if depth:
            assert verified == backend.last_native_request["verified_target_tokens"]
        return verified

    checkpoints = directory / "boundary-forks.json"
    if cold:
        saved = json.loads(checkpoints.read_text())
        assert saved["worker"] != backend.native_pid and saved["driver"] != os.getpid()
        root = saved["root"]
    else:
        root = model.create(prefix)
        model.checkpoint(root)
        saved = dict(root=root, driver=os.getpid(), worker=backend.native_pid, tips={})

    # At a 2,173-token root these endpoints are 2,176 (full) and 2,177 (partial).
    cuts = {"left": 3, "right": 4}
    order = reversed(BRANCHES) if cold else BRANCHES
    receipts = {}
    for name in order:
        token, cut = BRANCHES[name], cuts[name]
        expected = oracle["branches"][name]["rows"]
        if cold:
            tip = model.store.head(name).tip
            binding = saved["tips"][name]
            assert tip == binding["snapshot"]
            receipt = model.restore_checkpoint(tip)
            assert receipt["forward_tokens"] == 0
            assert receipt["payload_sha256"] == binding["save"]["payload_sha256"]
            assert model.controller(tip) == binding["controller"]
        else:
            assert model.restore_checkpoint(root)["forward_tokens"] == 0
            model.store.fork(name, root)
            start = model.start_generation(
                root, {"temperature": 1, "allowed": [token]}, name
            )
            before = backend.work_counters()
            turn = model.generate_turn(start, cut)
            assert turn.token_ids == (token,) * cut
            expected_forwards += check_work(before, cut)
            tip = turn.snapshot_id
            receipt = model.save_branch(name, 0, tip, f"save-{name}")
            assert model.save_branch(name, 0, tip, f"save-{name}") == receipt
            saved["tips"][name] = dict(
                snapshot=tip, controller=model.controller(tip), save=receipt
            )
        assert model.controller(tip)["next_draw"] == cut
        assert model.history(tip) == tuple(prefix + [token] * cut)
        assert row_digest(model.next_logits(tip)) == expected[cut]
        assert model.store.head(name).revision == 1
        before = backend.work_counters()
        suffix = model.generate_turn(tip, 8 - cut)
        assert suffix.token_ids == (token,) * (8 - cut)
        assert row_digest(suffix.logits) == expected[8]
        assert model.controller(suffix.snapshot_id)["next_draw"] == 8
        suffix_forwards = check_work(before, 8 - cut)
        expected_forwards += suffix_forwards
        if cold:
            assert (
                suffix_forwards == saved["capture"]["branches"][name]["suffix_forwards"]
            )
        receipts[name] = dict(
            position=len(prefix) + cut,
            row=expected[cut],
            final_row=expected[8],
            suffix_forwards=suffix_forwards,
            receipt=receipt,
        )

    assert model.restore_checkpoint(root)["forward_tokens"] == 0
    assert row_digest(model.next_logits(root)) == oracle["branches"]["left"]["rows"][0]
    assert model.controller(root) == {"status": "idle"}
    assert (
        saved["tips"]["left"]["save"]["payload_sha256"]
        != saved["tips"]["right"]["save"]["payload_sha256"]
    )
    assert model.cache.entry_evictions > 0
    model.cache.clear()
    final = backend.work_counters()
    assert final["free_pages"] == initial["free_pages"] and final["images"] == 0
    assert final["forward_tokens"] == expected_forwards
    report = dict(
        worker=backend.native_pid,
        branches=receipts,
        evictions=model.cache.entry_evictions,
        counters=final,
    )
    if cold:
        write_json(directory / "boundary-reopen.json", report)
    else:
        write_json(checkpoints, {**saved, "capture": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("capture", "reopen", "boundary-capture", "boundary-reopen")
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--mtp-depth", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    prefix = (FIXTURE * ((args.tokens + len(FIXTURE) - 1) // len(FIXTURE)))[
        : args.tokens
    ]
    backend = PCCBackend(
        args.model,
        max(256, args.tokens + 16),
        trust_remote_code=True,
        mtp_depth=args.mtp_depth,
    )
    try:
        model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
        if args.mode.startswith("boundary-"):
            boundary_forks(
                model,
                prefix,
                json.loads(args.oracle.read_text()),
                args.directory,
                cold=args.mode == "boundary-reopen",
            )
        elif args.mode == "capture":
            capture(model, prefix, json.loads(args.oracle.read_text()), args.directory)
        else:
            reopen(model, args.directory)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
