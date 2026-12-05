# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the PCC three-code retrieval fixture to capacity in two vLLM processes."""

import argparse
import hashlib
import json
import struct
import subprocess
import time
from bisect import bisect_right
from contextlib import closing
from pathlib import Path

import regex as re
from branch_model_probe import row_digest
from context_time_travel import controller
from context_time_travel.checkpoint_cache import validate_manifest
from context_time_travel.execution_receipt import validate_direct_schedule
from context_time_travel.store import InvalidOperation, Store, _json_bytes
from probe import write_json
from tools.qwen4_tokenizer import Qwen4Tokenizer

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.checkpoint import VOCAB_SIZE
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
    labels = "|".join(CODES)
    words = list(re.finditer(rf"\b({labels}|[0-9]{{4}})\b", text, re.IGNORECASE))
    return {
        label: any(
            a.group().casefold() == label.casefold()
            and b.group() == code
            and b.start() - a.end() <= 120
            for a, b in zip(words, words[1:])
        )
        for label, code in CODES.items()
    }


def answer_fields(tokenizer, tokens):
    raw = tokenizer.decode(tokens)
    try:
        parsed = tokenizer.parse_assistant_response_ids(tokens)
    except ValueError as exc:
        return dict(answer=raw, visible_answer="", answer_error=str(exc))
    return dict(answer=raw, visible_answer=parsed["content"] or "", answer_error=None)


def fixture_positions(tokenizer, prefix):
    prompt, offsets = tokenizer.encoding.decode_with_offsets(prefix)
    question = "List the three inspection codes for Orchard, Cape, and Basin"
    if prompt.count(question) != 1:
        raise ValueError("Expected the three-code retrieval question once")
    question_start = prompt.index(question)
    question_token = bisect_right(offsets, question_start) - 1
    locations = {}
    for label, code in CODES.items():
        hits = list(re.finditer(rf"\b{code}\b", prompt))
        if len(hits) != 1 or hits[0].end() > question_start:
            raise ValueError(f"Expected exactly one {label} code before the question")
        match = hits[0]
        if not prompt.endswith(f"The label {label} uses the code ", 0, match.start()):
            raise ValueError(f"Fixture assigns {code} to a different label")
        start = bisect_right(offsets, match.start()) - 1
        stop = bisect_right(offsets, match.end() - 1)
        locations[label] = dict(
            code=code,
            start=start,
            stop=stop,
            tokens_before_question=question_token - stop,
        )

    return dict(question_token=question_token, codes=locations)


def verify_saved_frontier(directory, warm, prefix):
    sid = warm["snapshot"]
    assert re.fullmatch(r"[0-9a-f]{64}", sid)
    store_path = directory / "store"
    if not (store_path / "refs.json").is_file():
        raise ValueError("Missing PCC history store")
    store = Store(store_path)
    record = store.get_snapshot(sid)
    root, history = store.lineage(sid)
    if history != list(prefix):
        raise ValueError("Saved PCC history differs from the original prompt")
    checkpoints = store_path / "checkpoints"
    expected = dict(
        schema=3,
        snapshot=sid,
        model_contract_id=record["model_contract_id"],
        execution_profile_id=warm["execution_profile_id"],
        input_identity=PCCBranchingModel._input_identity(prefix),
        execution_schedule=[warm["prefill_schedule"]],
        consumed=len(prefix),
        positions="absolute-zero-based",
        logits_count=VOCAB_SIZE,
    )
    envelope = json.loads((checkpoints / (sid + ".json")).read_bytes())
    manifest = validate_manifest(envelope, expected)
    schedule = validate_direct_schedule(
        manifest["execution_schedule"], prefix, warm["chunk"], prefill="layer-prefill"
    )
    assert schedule == manifest["schedule_sha256"]
    checksum = manifest["payload_sha256"]
    path = checkpoints / (checksum + ".state")
    assert (
        path.stat().st_size
        == warm["payload_bytes"]
        == manifest["state_bytes"] + VOCAB_SIZE * 4
    )
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == checksum
        f.seek(manifest["state_bytes"])
        assert hashlib.sha256(f.read()).hexdigest() == warm["saved_row"]
    return dict(
        history_root=root,
        payload_sha256=checksum,
        payload_bytes=warm["payload_bytes"],
        saved_row=warm["saved_row"],
        schedule_sha256=schedule,
    )


def verify_saved_turn(directory, warm, prefix, tokenizer, checkpoint):
    store = Store(directory / "store")
    sid = warm["snapshot"]
    parent = store.get_snapshot(sid)
    excluded = {tokenizer.special_tokens[t] for t in ("<|im_end|>", "<|endoftext|>")}
    assert sorted(excluded) == warm["excluded_eog"]
    allowed = [i for i in range(VOCAB_SIZE) if i not in excluded]
    start = controller.start(
        {"temperature": 0, "allowed": allowed}, "long-retrieval", prefix, VOCAB_SIZE
    )
    assert parent["controller"] == start, "Saved retrieval policy or history changed"
    path = store.root / "checkpoints" / (checkpoint["payload_sha256"] + ".state")
    with path.open("rb") as f:
        f.seek(-4 * VOCAB_SIZE, 2)
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == checkpoint["saved_row"]
    first, decoder = controller.choose(struct.unpack(f"<{VOCAB_SIZE}f", raw), start)
    tokens = warm["continuation"]["tokens"]
    assert tokens[0] == first, "First output differs from the saved greedy frontier"
    assert all(
        type(t) is int and 0 <= t < VOCAB_SIZE and t not in excluded for t in tokens
    )
    terminal = controller.consume_many(
        decoder, ((token, tokenizer.token_bytes(token), False) for token in tokens)
    )
    expected = dict(parent, parent=sid, inputs=tokens, controller=terminal)
    tip = hashlib.sha256(_json_bytes(expected)).hexdigest()
    assert store.get_snapshot(tip) == expected
    return dict(
        first_token=first,
        eligible_tokens=len(allowed),
        terminal_snapshot=tip,
        terminal_controller_sha256=hashlib.sha256(_json_bytes(terminal)).hexdigest(),
        accepted_tokens=terminal["accepted_in_scope"],
    )


def verify_retrieval(args, tokenizer, prefix, prefix_hash):
    positions = fixture_positions(tokenizer, prefix)
    warm, cold = (
        json.loads((args.output / f"{mode}.json").read_bytes())
        for mode in ("capture", "reopen")
    )
    assert warm["worker"] != cold["worker"], "Cold restore reused the capture worker"
    assert cold["cold_prefix_forwards"] == 0, (
        f"Cold restore forwarded {cold['cold_prefix_forwards']} prefix tokens"
    )
    assert warm["warm_prefix_forwards"] == len(prefix)
    for key in ("snapshot", "execution_profile_id", "saved_row"):
        assert warm[key] == cold[key]
    for record in (warm, cold):
        assert record["capacity"] == args.capacity
        assert record["prefix_tokens"] == len(prefix)
        assert record["prefix_sha256"] == prefix_hash
        assert record["continuation"]["committed"] == OUTPUT_BUDGET
        assert record["continuation"]["next_position_refused"]
    a, b = warm["continuation"], cold["continuation"]
    assert len(a["tokens"]) == OUTPUT_BUDGET and a["tokens"] == b["tokens"]
    assert a["terminal_row"] == b["terminal_row"]
    fields = answer_fields(tokenizer, a["tokens"])
    assert fields["answer"] == a["answer"] == b["answer"]
    checkpoint = verify_saved_frontier(args.output, warm, prefix)
    result = dict(
        prefix_sha256=prefix_hash,
        prefix_tokens=len(prefix),
        **positions,
        checkpoint=checkpoint,
        turn=verify_saved_turn(args.output, warm, prefix, tokenizer, checkpoint),
        tokenizer_sha256=tokenizer.input_sha256,
        source_worker=warm["worker"],
        fresh_worker=cold["worker"],
        snapshot=warm["snapshot"],
        terminal_row=a["terminal_row"],
        answer_sha256=hashlib.sha256(fields["answer"].encode()).hexdigest(),
        visible_sha256=hashlib.sha256(fields["visible_answer"].encode()).hexdigest(),
        answer_error=fields["answer_error"],
        retrieval=retrieval(fields["visible_answer"]),
    )
    assert result["answer_error"] is None and all(result["retrieval"].values()), (
        "Visible retrieval failed"
    )
    write_json(args.output / "verified-retrieval.json", result)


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


def continue_to_capacity(model, snapshot, capacity, tokenizer):
    backend = model.backend
    before = backend.work_counters()
    start = time.monotonic()
    turn = model.generate_turn(snapshot, OUTPUT_BUDGET)
    elapsed = time.monotonic() - start
    after = backend.work_counters()
    assert len(turn.token_ids) == OUTPUT_BUDGET
    assert after["forward_tokens"] - before["forward_tokens"] == OUTPUT_BUDGET
    assert model.consumed(turn.snapshot_id) == capacity
    fields = answer_fields(tokenizer, turn.token_ids)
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
        **fields,
        retrieval=retrieval(fields["visible_answer"]),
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
    receipt["continuation"] = continue_to_capacity(
        model, snapshot, args.capacity, Qwen4Tokenizer(args.model)
    )
    write_json(out / f"{args.mode}.json", receipt)
    if args.mode == "reopen":
        for key in ("tokens", "terminal_row", "retrieval"):
            assert warm["continuation"][key] == receipt["continuation"][key]
        assert all(receipt["continuation"]["retrieval"].values()), "Retrieval failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capacity", "capture", "reopen", "verify"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-ids", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=FULL_CAPACITY)
    parser.add_argument("--prefill-chunk", type=int, default=1024)
    parser.add_argument("--reference-grouped-qsa", action="store_true")
    parser.add_argument("--reference-gdn-sum", action="store_true")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"))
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
    if args.mode == "verify":
        verify_retrieval(args, Qwen4Tokenizer(args.model), prefix, prefix_hash)
        return
    if args.kv_cache_dtype is None:
        parser.error("GPU runs require --kv-cache-dtype")
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(
        PCCBackend(
            args.model,
            args.capacity,
            trust_remote_code=True,
            prefill_chunk=args.prefill_chunk,
            reference_grouped_qsa=args.reference_grouped_qsa,
            reference_gdn_sum=args.reference_gdn_sum,
            kv_cache_dtype=args.kv_cache_dtype,
            indexer_kv_dtype="fp8",
            resident_cache_bytes=args.resident_cache_bytes,
        )
    ) as backend:
        run(args, backend, prefix, prefix_hash)


if __name__ == "__main__":
    main()
