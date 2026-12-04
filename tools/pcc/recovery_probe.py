# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise PCC publication and strict recovery on private copies of a saved store."""

import argparse
import json
import os
import shutil
import signal
import tempfile
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

import numpy as np
from branch_model_probe import row_digest
from context_time_travel.pools import DiskCheckpointPool
from context_time_travel.store import IntegrityError, InvalidOperation
from probe import write_json

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


@contextmanager
def refused(error):
    try:
        yield
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def disk_faults(model, capture):
    backend = model.backend
    sid = capture["checkpoint"]
    history = model.history(sid)
    frontier = capture["rows"]["left"][3]
    manifest = model.checkpoint_manifest(sid)
    directory = model.checkpoint_directory
    metadata = directory / f"{sid}.json"
    payload = directory / (manifest["payload_sha256"] + ".state")
    original = metadata.read_bytes()
    head = model.store.head("left")
    assert not model.cache and head.tip == sid
    before = backend.work_counters()
    with refused(PermissionError):
        model.for_principal("ungranted").restore_checkpoint(sid)
    with refused(IntegrityError):
        model.restore_checkpoint(sid, expected_schedule_sha256="0" * 64)
    with payload.open("r+b") as stream:
        stream.seek(manifest["state_bytes"] // 2)
        pos = stream.tell()
        byte = stream.read(1)
        stream.seek(pos)
        stream.write(bytes([byte[0] ^ 1]))
        stream.flush()
        with refused(IntegrityError):
            model.restore_checkpoint(sid)
        with refused(IntegrityError):
            model.save_branch("left", 0, sid, "publish-left")
        stream.seek(pos)
        stream.write(byte)
    with payload.open("r+b") as stream:
        stream.seek(-13, 2)
        tail = stream.read()
        stream.truncate(stream.tell() - len(tail))
        with refused(IntegrityError):
            model.restore_checkpoint(sid)
        stream.seek(0, 2)
        stream.write(tail)
    metadata.write_bytes(original[: len(original) // 2])
    with refused(IntegrityError):
        model.restore_checkpoint(sid)
    metadata.unlink()
    with refused(IntegrityError):
        model.restore_checkpoint(sid)
    with refused(IntegrityError):
        model.next_logits(sid)
    assert (
        model.history(sid) == history and model.controller(sid) == capture["controller"]
    )
    assert model.store.head("left") == head and not model.cache
    assert backend.work_counters() == before
    metadata.write_bytes(original)
    restore = model.restore_checkpoint(
        sid, expected_schedule_sha256=manifest["schedule_sha256"]
    )
    assert row_digest(model.next_logits(sid)) == frontier
    parked = model.park_checkpoint(sid)
    assert type(model.cache[sid].blob) is bytes and parked["forward_tokens"] == 0
    assert row_digest(model.next_logits(sid)) == frontier
    assert backend.work_counters()["forward_tokens"] == 0
    return {
        "faults": [
            "denied",
            "schedule",
            "bit-flip",
            "corrupt-save-retry",
            "truncated-payload",
            "truncated-manifest",
            "missing-manifest",
            "missing-ordinary-resume",
        ],
        "before": before,
        "restore": restore,
        "park": parked,
    }


def controller_lifecycle(model, capture):
    backend = model.backend
    source = capture["checkpoint"]
    root_frontier = row_digest(model.next_logits(source))
    grammar = {"start": "a", "transitions": {"a": {"123": "b"}, "b": {"400": "a"}}}
    policies = [
        {"allowed": [123, 400], "grammar": grammar, "stop_sequences": [[123, 400]]},
        {"allowed": [248044], "eos_tokens": []},
    ]
    futures = [
        model.start_generation(source, policy, f"scope-{i}")
        for i, policy in enumerate(policies)
    ]
    before = backend.work_counters()["forward_tokens"]
    barrier = Barrier(2)

    def run(sid):
        barrier.wait(timeout=30)
        return model.generate(sid, 5)

    with ThreadPoolExecutor(2) as workers:
        a, b = workers.map(run, futures)
    assert a.accepted_tokens == (123, 400) and b.accepted_tokens == (248044,)
    a_state, b_state = (model.controller(f.snapshot_id) for f in (a, b))
    assert a_state["status"] == b_state["status"] == "stopped"
    assert a_state["grammar_state"] == "a" and a_state["stop_tail"] == [123, 400]
    assert a_state["next_draw"] == 2 and b_state["next_draw"] == 1
    assert model.generate(a.snapshot_id, 1).accepted_tokens == ()
    assert model.generate(b.snapshot_id, 1).accepted_tokens == ()
    assert row_digest(model.next_logits(source)) == root_frontier
    assert model.controller(source) == capture["controller"]
    assert backend.work_counters()["forward_tokens"] - before == 3
    return {"grammar": a_state, "official_eos": b_state, "new_forwards": 3}


def publication(model, capture):
    source = capture["checkpoint"]
    model.store.fork("atomic", source)
    gen = model.generate(source, 1)
    target = gen.snapshot_id
    assert target == capture["left_snapshots"][3]
    prepared = model.prepare_checkpoint(target)
    old_head = model.store.head("atomic")
    manifest = model.checkpoint_directory / f"{target}.json"
    restored = []
    for point in (
        "payload_during_write",
        "manifest_during_write",
        "before_branch_publish",
        "branch_committed_before_ack",
    ):

        def fail(name, requested=point):
            if name == requested:
                raise InterruptedError(name)

        model._checkpoint_fault = fail
        with refused(InterruptedError):
            model.save_prepared_branch("atomic", 0, prepared, "save-atomic")
        current = model.store.head("atomic")
        if point == "branch_committed_before_ack":
            assert current.tip == target and current.revision == old_head.revision + 1
        else:
            assert current == old_head
        assert manifest.exists() == (
            point in ("before_branch_publish", "branch_committed_before_ack")
        )
        if manifest.exists():
            model.validate_checkpoint(target)
        assert not tuple(model.checkpoint_directory.glob(".stage-*"))
        restored.append(point)
    model._checkpoint_fault = lambda _: None
    receipt = model.save_prepared_branch("atomic", 0, prepared, "save-atomic")
    assert model.save_prepared_branch("atomic", 0, prepared, "save-atomic") == receipt
    return {"faults": restored, "receipt": receipt}


def reconstruct(model, capture, source):
    backend = model.backend
    sid = capture["checkpoint"]
    manifest = model.validate_checkpoint(sid)
    canonical = model.snapshot_bytes(sid)
    history = model.history(sid)
    # The durable bytes must survive residency changes and physical relocation.
    first = model.prepare_checkpoint(sid)
    second = model.prepare_checkpoint(sid)
    assert (
        first.checkpoint.checksum
        == second.checkpoint.checksum
        == manifest["payload_sha256"]
    )
    model.publish_prepared_checkpoint(second)
    del first, second
    before = backend.work_counters()["forward_tokens"]
    with refused(InvalidOperation):
        model.rebuild_materialization(sid)
    with refused(PermissionError):
        model.for_principal("ungranted").evict_all()
    model.evict_all()
    with refused(IntegrityError):
        model.restore_checkpoint(sid)
    with refused(IntegrityError):
        model.next_logits(sid)
    with refused(PermissionError):
        model.for_principal("ungranted").rebuild_materialization(sid)
    with refused(CancelledError):
        model.rebuild_materialization(sid, cancelled=lambda: True)
    assert backend.work_counters()["forward_tokens"] == before
    with refused(CancelledError):
        model.rebuild_materialization(
            sid, cancelled=lambda: backend.work_counters()["forward_tokens"] > before
        )
    partial_work = backend.work_counters()["forward_tokens"] - before
    assert partial_work == len(history) - 3 and not model.cache
    stats = backend.work_counters()
    assert stats["images"] == 0
    rebuilt = model.rebuild_materialization(sid)
    assert rebuilt["forward_tokens"] == len(history)
    assert rebuilt["source_kind"] == "recomputed-history" and not rebuilt["durable"]
    assert rebuilt["schedule_sha256"] == manifest["schedule_sha256"]
    assert rebuilt["frontier_sha256"] == capture["rows"]["left"][3]
    assert model.controller(sid) == capture["controller"]
    assert model.snapshot_bytes(sid) == canonical
    assert not (model.checkpoint_directory / (sid + ".json")).exists()
    prepared = model.prepare_checkpoint(sid).checkpoint
    replay = model.generate(sid, 5)
    assert list(replay.boundaries) == capture["left_snapshots"][3:]
    assert [row_digest(model.next_logits(t)) for t in replay.boundaries] == capture[
        "rows"
    ]["left"][4:]
    if prepared.checksum != manifest["payload_sha256"]:
        original = (
            source / "store" / "checkpoints" / (manifest["payload_sha256"] + ".state")
        )
        saved = np.memmap(original, mode="r", dtype=np.uint8)
        rebuilt_state = np.frombuffer(prepared.blob, dtype=np.uint8)
        saved_state = saved[: manifest["state_bytes"]]
        detail = {
            "original_sha256": manifest["payload_sha256"],
            "rebuilt_sha256": prepared.checksum,
            "original_state_bytes": len(saved_state),
            "rebuilt_state_bytes": len(rebuilt_state),
            "same_size_differing_state_bytes": (
                int(np.count_nonzero(saved_state != rebuilt_state))
                if saved_state.shape == rebuilt_state.shape
                else None
            ),
            "matching_continuation_rows": len(replay.boundaries),
            "tokens": list(replay.accepted_tokens),
        }
        write_json(source / "reconstruction-difference.json", detail)
        raise AssertionError(detail)
    return {
        "rebuild": rebuilt,
        "interrupted_prefix_forwards": partial_work,
        "same_durable_bytes": manifest["payload_sha256"],
        "rebuilt_payload_sha256": prepared.checksum,
        "suffix_forwards": 5,
    }


def leases(backend):
    before = backend.work_counters()
    with backend.lease() as lease, ThreadPoolExecutor(1) as pool, refused(ValueError):
        pool.submit(backend.consume, lease, (123,)).result()
    with refused(ValueError):
        backend.consume(lease, (123,))
    assert before == backend.work_counters()


def crash_recovery(args, model, capture):
    sid = capture["checkpoint"]
    target = capture["left_snapshots"][3]
    directory = model.checkpoint_directory
    if args.crash == "payload_during_write":
        model.store.fork("crash", sid)
    else:
        head = model.store.head("crash")
        committed = args.crash == "retry"
        assert head.tip == (target if committed else sid) and head.revision == int(
            committed
        )
        if committed:
            assert model.restore_checkpoint(target)["forward_tokens"] == 0
        else:
            with refused(IntegrityError):
                model.restore_checkpoint(target)
            assert tuple(directory.glob(".stage-*"))
        DiskCheckpointPool(model.store, 2**30).collect()
        assert not tuple(directory.glob(".stage-*"))
    if args.crash != "retry":
        assert model.restore_checkpoint(sid)["forward_tokens"] == 0
        generated = model.generate(sid, 1)
        assert generated.snapshot_id == target
    prepared = model.prepare_checkpoint(target)
    assert row_digest(model.next_logits(target)) == capture["rows"]["left"][4]

    def crash(point):
        if point == args.crash:
            write_json(
                args.source / f"crash-{point}-writer.json",
                {
                    "pid": os.getpid(),
                    "worker_pid": model.backend.native_pid,
                    "point": point,
                    "target": target,
                    "checksum": prepared.checkpoint.checksum,
                },
            )
            # Simulate loss of both processes. Killing only the driver can
            # leave its dedicated EngineCore alive with the GPU still reserved.
            os.kill(model.backend.native_pid, signal.SIGKILL)
            os._exit(75)

    model._checkpoint_fault = crash
    receipt = model.save_prepared_branch("crash", 0, prepared, "crash-save")
    assert args.crash == "retry"
    writers = [
        json.loads((args.source / f"crash-{point}-writer.json").read_text())
        for point in ("payload_during_write", "branch_committed_before_ack")
    ]
    assert len({os.getpid(), *(writer["pid"] for writer in writers)}) == 3
    assert (
        len({model.backend.native_pid, *(writer["worker_pid"] for writer in writers)})
        == 3
    )
    assert all(writer["checksum"] == receipt["payload_sha256"] for writer in writers)
    assert receipt == model.save_prepared_branch("crash", 0, prepared, "crash-save")
    assert model.backend.work_counters()["forward_tokens"] == 0
    write_json(
        args.source / "crash-recovery.json",
        {
            "worker_pid": model.backend.native_pid,
            "receipt": receipt,
            "work": model.backend.work_counters(),
            "head_revision": model.store.head("crash").revision,
            "interrupted_writers": writers,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument(
        "--crash",
        choices=("payload_during_write", "branch_committed_before_ack", "retry"),
    )
    args = parser.parse_args()
    capture = json.loads((args.source / "capture.json").read_text())
    backend = PCCBackend(args.model, args.capacity, trust_remote_code=True)
    try:
        if args.crash:
            # Only the initial crash trial creates a store. A retry uses the
            # predecessor's exact files, including the interrupted staging inode.
            store = args.source / "crash-store"
            if args.crash == "payload_during_write":
                shutil.copytree(args.source / "store", store)
            crash_recovery(
                args, PCCBranchingModel(store, backend, backend.profile), capture
            )
            return
        with tempfile.TemporaryDirectory(dir=args.source) as copy:
            store = Path(copy) / "store"
            shutil.copytree(args.source / "store", store)
            model = PCCBranchingModel(store, backend, backend.profile)
            audit = disk_faults(model, capture)
            lifecycle = controller_lifecycle(model, capture)
            saved = publication(model, capture)
            rebuilt = reconstruct(model, capture, args.source)
            leases(backend)
            model.cache.clear()
            end = backend.work_counters()
            assert (
                end["images"] == 0
                and end["free_pages"] == audit["before"]["free_pages"]
            )
            write_json(
                args.source / "recovery-faults.json",
                {
                    "disk": audit,
                    "controller": lifecycle,
                    "publication": saved,
                    "reconstruction": rebuilt,
                    "end": end,
                },
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
