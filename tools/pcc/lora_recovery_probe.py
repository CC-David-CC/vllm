# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check an explicitly selected BF16 head adapter against Torch and cold PCC restore."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from branch_model_probe import row_digest
from context_time_travel.store import IntegrityError
from probe import write_json
from safetensors.torch import load_file, save_file
from tools.qwen4_pytorch_lora import (
    NAMES,
    load_candidate,
    load_features,
    verified_bytes,
)

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel
from vllm.entrypoints.pcc.worker import PCCWorker

MAX_ABS, MAX_RMS = 0.05, 0.005


def heldout_rows(model, args, factors, *, manifest=None):
    if manifest is None:
        manifest = (args.features / "features.json").read_bytes()
    base_id, _, _, _, holdout = load_features(args.features, manifest=manifest)
    assert base_id == model.backend.profile["model_weights_sha256"]
    features = json.loads(manifest)
    prompts = [e["tokens"] for e in features["examples"] if e["split"] == "holdout"]
    results, roots = [], []
    observed = {}
    for prefix, (hidden, base, _) in zip(prompts, holdout, strict=True):
        sid = model.create(prefix)
        assert tuple(model.history(sid)) == tuple(prefix)
        row = torch.tensor(model.next_logits(sid), dtype=torch.float32)
        observed[f"heldout_{len(results)}"] = row
        expected = base
        if factors is not None:
            a, b = (factors[n] for n in NAMES)
            expected = (base.bfloat16() + F.linear(F.linear(hidden, a), b)).float()
        assert row.shape == expected.shape == (248320,)
        assert torch.isfinite(row).all() and torch.isfinite(expected).all()
        diff = row.double() - expected.double()
        results.append(
            dict(
                length=len(prefix),
                prefix_ids=prefix,
                max_abs=diff.abs().max().item(),
                rms=diff.square().mean().sqrt().item(),
                top=row.argmax().item(),
                reference_top=expected.argmax().item(),
                changed_from_base=int((row != base).sum()),
                sha256=row_digest(row.tolist()),
                reference_sha256=row_digest(expected.tolist()),
                base_sha256=row_digest(base.tolist()),
            )
        )
        roots.append(sid)
    save_file(observed, str(args.directory / f"{args.mode}-heldout.safetensors"))
    write_json(args.directory / f"{args.mode}-heldout.json", results)
    for r in results:
        assert r["max_abs"] <= MAX_ABS and r["rms"] <= MAX_RMS
        assert r["top"] == r["reference_top"]
        if factors is not None:
            assert r["changed_from_base"] > 0
    return roots


def continue_rows(model, snapshot):
    rows = {
        "checkpoint": torch.tensor(model.next_logits(snapshot), dtype=torch.float32)
    }
    tokens = []
    for i in range(5):
        turn = model.generate_turn(snapshot, 1)
        (token,) = turn.token_ids
        tokens.append(token)
        snapshot = turn.snapshot_id
        rows[f"step_{i + 1}"] = torch.tensor(turn.logits, dtype=torch.float32)
    assert all(r.shape == (248320,) and torch.isfinite(r).all() for r in rows.values())
    return rows, tokens, snapshot


def capture(model, args, factors, manifest):
    root = heldout_rows(model, args, factors, manifest=manifest)[0]
    greedy = model.start_generation(root, {"temperature": 0}, "greedy")
    expected_top = max(enumerate(model.next_logits(root)), key=lambda x: x[1])[0]
    assert model.generate_turn(greedy, 1).token_ids == (expected_top,)
    # Both legal tokens are ordinary text, so this continuation reaches the
    # full test length even where an unconstrained answer would stop early.
    start = model.start_generation(
        root, {"allowed": [123, 400], "temperature": 0}, "restore"
    )
    model.store.fork("restore", start)
    emitted = []
    turn = model.generate_turn(
        start, 8, on_token=emitted.append, interrupted=lambda: len(emitted) == 3
    )
    assert turn.interrupted and len(emitted) == 3 and list(turn.token_ids) == emitted
    sid = turn.snapshot_id
    history = list(model.history(sid))
    assert history == list(model.history(root)) + emitted
    position = len(history)
    allocation = model.backend._rpc(PCCWorker.pcc_cache_capacity)
    block_sizes = sorted(
        {
            g["block_size"]
            for g in allocation["groups"]
            if g["manager"] == "FullAttentionManager"
        }
    )
    assert any(position % size for size in block_sizes), (
        "Expected a partial attention page"
    )
    receipt = model.save_branch("restore", 0, sid, "lora-capture")
    rows, tokens, terminal = continue_rows(model, sid)
    assert list(model.history(terminal)) == history + tokens
    save_file(rows, str(args.directory / "continuation.safetensors"))
    write_json(
        args.directory / "capture.json",
        dict(
            pid=os.getpid(),
            worker=model.backend.native_pid,
            profile=model.backend.profile,
            version_sha256=args.sha256,
            features_sha256=hashlib.sha256(manifest).hexdigest(),
            adapters=list(model.contract["adapters"]),
            checkpoint=sid,
            position=position,
            attention_block_sizes=block_sizes,
            history=history,
            controller=model.controller(sid),
            receipt=receipt,
            interrupted_ids=emitted,
            continuation=tokens,
            terminal_snapshot=terminal,
            terminal_controller=model.controller(terminal),
            row_sha256={k: row_digest(v.tolist()) for k, v in rows.items()},
        ),
    )


def verify_cold(model, args, saved):
    assert os.getpid() != saved["pid"] and model.backend.native_pid != saved["worker"]
    assert model.backend.work_counters()["forward_tokens"] == 0
    sid = model.store.head("restore").tip
    assert sid == saved["checkpoint"]
    if args.mode == "base":
        try:
            model.restore_checkpoint(sid)
        except IntegrityError as exc:
            if "Snapshot model contract mismatch" not in str(exc):
                raise
        else:
            raise AssertionError("Base worker opened an adapter-bound checkpoint")
        assert model.backend.work_counters()["forward_tokens"] == 0
        manifest = verified_bytes(
            args.features / "features.json",
            saved["features_sha256"],
            "Base-control features differ from the adapter capture",
        )
        heldout_rows(model, args, None, manifest=manifest)
        write_json(
            args.directory / "base.json",
            dict(
                worker=model.backend.native_pid,
                mismatched_adapter_refused=True,
                prefix_forwards_before_refusal=0,
            ),
        )
        return
    assert args.sha256 == saved["version_sha256"]
    assert list(model.contract["adapters"]) == saved["adapters"]
    assert model.backend.profile == saved["profile"]
    receipt = model.restore_checkpoint(sid)
    for key in (
        "snapshot",
        "payload_sha256",
        "model_contract_id",
        "execution_profile_id",
    ):
        assert receipt[key] == saved["receipt"][key]
    assert receipt["consumed"] == saved["position"]
    assert list(model.history(sid)) == saved["history"]
    assert model.controller(sid) == saved["controller"]
    assert (
        receipt["forward_tokens"]
        == model.backend.work_counters()["forward_tokens"]
        == 0
    )
    rows, tokens, terminal = continue_rows(model, sid)
    save_file(rows, str(args.directory / "reopen-continuation.safetensors"))
    expected = load_file(str(args.directory / "continuation.safetensors"))
    assert set(rows) == set(expected)
    for key, row in rows.items():
        assert row_digest(row.tolist()) == saved["row_sha256"][key]
        assert torch.equal(row.view(torch.int32), expected[key].view(torch.int32))
    assert tokens == saved["continuation"] and terminal == saved["terminal_snapshot"]
    assert model.controller(terminal) == saved["terminal_controller"]
    assert list(model.history(terminal)) == saved["history"] + tokens
    assert model.backend.work_counters()["forward_tokens"] == len(tokens)
    write_json(
        args.directory / "reopen.json",
        dict(
            worker=model.backend.native_pid,
            pid=os.getpid(),
            restore=receipt,
            prefix_forwards=0,
            exact_rows=len(rows),
            logits_per_row=248320,
            continuation=tokens,
            terminal_snapshot=terminal,
            forward_tokens=model.backend.work_counters()["forward_tokens"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reopen", "base"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--approved-version", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    factors = manifest = None
    expected_adapters = ()
    if args.mode != "base":
        if args.approved_version is None or args.sha256 is None:
            parser.error("An approved version and manifest SHA-256 are required")
        candidate = load_candidate(
            args.approved_version, args.sha256, weights_only=True
        )
        serving_files = {
            name: candidate.checkpoint["files"][name]
            for name in ("adapter_model.safetensors", "adapter_config.json")
        }
        encoded = json.dumps(serving_files, sort_keys=True, separators=(",", ":"))
        expected_adapters = (hashlib.sha256(encoded.encode()).hexdigest(),)
        if args.mode == "capture":
            factors = candidate.weights
            manifest = verified_bytes(
                args.features / "features.json",
                candidate.checkpoint["features"],
                "Held-out features differ from the training checkpoint",
            )
    elif args.approved_version is not None or args.sha256 is not None:
        parser.error("The base control requires an adapter-free worker")
    backend = PCCBackend(
        args.base_model,
        256,
        trust_remote_code=True,
        reference_gdn_sum=True,
        adapter_version=args.approved_version,
        adapter_version_sha256=args.sha256,
    )
    try:
        model = PCCBranchingModel(args.directory / "store", backend, backend.profile)
        assert model.contract["adapters"] == expected_adapters
        if args.mode == "capture":
            capture(model, args, factors, manifest)
        else:
            verify_cold(
                model, args, json.loads((args.directory / "capture.json").read_bytes())
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
