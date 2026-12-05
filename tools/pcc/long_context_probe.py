# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the PCC three-code retrieval fixture to capacity in two vLLM processes."""

import argparse
import hashlib
import json
import subprocess
import time
from contextlib import closing
from pathlib import Path

import regex as re
from branch_model_probe import row_digest
from context_time_travel.store import InvalidOperation
from probe import write_json

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel
from vllm.entrypoints.pcc.worker import PCCWorker

FULL_CAPACITY = 1_048_576
FULL_PREFIX_SHA256 = "52d9418a536bcc1d54b96837f16fddd5534839fc31d84881a30846ef30026d28"
OUTPUT_BUDGET = 512
CODES = {"Orchard": "6839", "Cape": "7413", "Basin": "2951"}


def gpu_memory_mib():
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    return [int(value) for value in values]


def retrieval(text):
    # Count a label paired with its own code, including Markdown tables and lists.
    fields = "|".join([*CODES, *CODES.values()])
    words = list(re.finditer(rf"\b({fields})\b", text, re.IGNORECASE))
    return {
        label: any(
            a.group().casefold() == label.casefold()
            and b.group() == code
            and b.start() - a.end() <= 120
            for a, b in zip(words, words[1:])
        )
        for label, code in CODES.items()
    }


def check_full_row(row):
    if len(row) != 248_320:
        raise ValueError("The worker returned an incomplete logit row")
    return row_digest(row)


def prefill(model, prefix, chunk):
    backend = model.backend
    before = backend.work_counters()["forward_tokens"]
    snapshot = model.create(prefix)
    stats = backend.work_counters()
    assert stats["forward_tokens"] - before == len(prefix)
    receipt = backend.last_execution_receipt
    expected = [[i, min(len(prefix) - i, chunk)] for i in range(0, len(prefix), chunk)]
    assert receipt["operator"] == "layer-prefill" and receipt["chunks"] == expected
    return snapshot, receipt


def continue_to_capacity(model, snapshot, capacity):
    backend = model.backend
    before = backend.work_counters()
    start = time.monotonic()
    turn = model.generate_turn(snapshot, OUTPUT_BUDGET)
    elapsed = time.monotonic() - start
    after = backend.work_counters()
    assert len(turn.token_ids) == OUTPUT_BUDGET
    assert after["forward_tokens"] - before["forward_tokens"] == OUTPUT_BUDGET
    assert model.consumed(turn.snapshot_id) == capacity
    text = b"".join(backend.piece(token) for token in turn.token_ids).decode(
        "utf-8", errors="replace"
    )
    try:
        model.generate_turn(turn.snapshot_id, 1)
    except InvalidOperation as exc:
        if "exceeds the model context" not in str(exc):
            raise
    else:
        raise AssertionError("The full context accepted another position")
    assert backend.work_counters()["forward_tokens"] == after["forward_tokens"]
    return dict(
        tokens=list(turn.token_ids),
        terminal_row=check_full_row(turn.logits),
        answer=text,
        retrieval=retrieval(text),
        next_position_refused=True,
        committed=OUTPUT_BUDGET,
        seconds=elapsed,
        gpu_mib=gpu_memory_mib(),
    )


def run(args, backend, prefix, prefix_hash):
    out = args.output
    model = PCCBranchingModel(out / "store", backend, backend.profile)
    receipt = dict(
        worker=backend.native_pid,
        prefix_tokens=len(prefix),
        prefix_sha256=prefix_hash,
        capacity=args.capacity,
        execution_profile_id=backend.profile["execution_profile_id"],
        chunk=args.prefill_chunk,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    allocation = backend._rpc(PCCWorker.pcc_cache_capacity)
    assert allocation["capacity"] == args.capacity
    receipt["kv_cache"] = allocation
    if args.mode == "capacity":
        receipt["gpu_mib"] = gpu_memory_mib()
        receipt["forward_tokens"] = backend.work_counters()["forward_tokens"]
        write_json(out / "capacity.json", receipt)
        assert receipt["forward_tokens"] == 0
        assert allocation["blocks_per_full_request"] <= allocation["free_blocks"]
        return
    if args.mode == "capture":
        begin = time.monotonic()
        root, receipt["prefill_schedule"] = prefill(model, prefix, args.prefill_chunk)
        receipt["prefill_seconds"] = time.monotonic() - begin
        # Fix the length of both greedy continuations while allowing the full vocabulary
        # of non-EOG tokens. Record the exact excluded token IDs with the evidence.
        eos = [i for i in range(backend.vocab_size) if backend.is_eog(i)]
        excluded = set(eos)
        allowed = [i for i in range(backend.vocab_size) if i not in excluded]
        snapshot = model.start_generation(
            root, {"temperature": 0, "allowed": allowed}, "long-retrieval"
        )
        row = check_full_row(model.next_logits(snapshot))
        begin = time.monotonic()
        files = model.checkpoint(snapshot)
        receipt.update(
            snapshot=snapshot,
            saved_row=row,
            excluded_eog=eos,
            checkpoint_seconds=time.monotonic() - begin,
            payload_bytes=files["payload_path"].stat().st_size,
            warm_prefix_forwards=backend.work_counters()["forward_tokens"],
        )
        assert receipt["warm_prefix_forwards"] == len(prefix)
    else:
        warm = json.loads((out / "capture.json").read_text())
        assert warm["worker"] != backend.native_pid
        for key in ("capacity", "chunk", "execution_profile_id", "prefix_sha256"):
            assert warm[key] == receipt[key]
        snapshot = warm["snapshot"]
        before = backend.work_counters()["forward_tokens"]
        begin = time.monotonic()
        restored = model.restore_checkpoint(snapshot)
        assert restored["forward_tokens"] == before == 0
        assert backend.work_counters()["forward_tokens"] == before
        assert tuple(prefix) == model.history(snapshot)
        assert check_full_row(model.next_logits(snapshot)) == warm["saved_row"]
        receipt.update(
            snapshot=snapshot,
            saved_row=warm["saved_row"],
            restore_seconds=time.monotonic() - begin,
            cold_prefix_forwards=0,
        )
    receipt["continuation"] = continue_to_capacity(model, snapshot, args.capacity)
    write_json(out / f"{args.mode}.json", receipt)
    if args.mode == "reopen":
        for key in ("tokens", "terminal_row", "retrieval"):
            assert warm["continuation"][key] == receipt["continuation"][key]
        assert all(receipt["continuation"]["retrieval"].values()), "Retrieval failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capacity", "capture", "reopen"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-ids", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=FULL_CAPACITY)
    parser.add_argument("--prefill-chunk", type=int, default=1024)
    parser.add_argument("--reference-grouped-qsa", action="store_true")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"), required=True)
    parser.add_argument("--resident-cache-bytes", type=int, default=32 * 1024**3)
    args = parser.parse_args()
    raw = args.prefix_ids.read_bytes()
    prefix_hash = hashlib.sha256(raw).hexdigest()
    prefix = list(map(int, raw.split()))
    if len(prefix) + OUTPUT_BUDGET != args.capacity or (
        args.capacity == FULL_CAPACITY and prefix_hash != FULL_PREFIX_SHA256
    ):
        parser.error(
            "The prefix must match the reserved output and million-token fixture"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(
        PCCBackend(
            args.model,
            args.capacity,
            trust_remote_code=True,
            prefill_chunk=args.prefill_chunk,
            reference_grouped_qsa=args.reference_grouped_qsa,
            kv_cache_dtype=args.kv_cache_dtype,
            indexer_kv_dtype="fp8",
            resident_cache_bytes=args.resident_cache_bytes,
        )
    ) as backend:
        run(args, backend, prefix, prefix_hash)


if __name__ == "__main__":
    main()
