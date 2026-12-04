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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    prefix = (FIXTURE * ((args.tokens + len(FIXTURE) - 1) // len(FIXTURE)))[
        : args.tokens
    ]
    backend = PCCBackend(args.model, max(256, args.tokens + 16), trust_remote_code=True)
    try:
        model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
        if args.mode == "capture":
            capture(model, prefix, json.loads(args.oracle.read_text()), args.directory)
        else:
            reopen(model, args.directory)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
