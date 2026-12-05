# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare a reopened BF16 branch with independent, same-history Torch logits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from checkpoint_io import digest
from probe import write_json
from safetensors.torch import load, load_file
from torch_reference import MAX_ABS, MAX_RMS

from vllm.entrypoints.pcc.checkpoint import VOCAB_SIZE


def compare(directory, reference, tensor_file, *, base_control=False):
    expected = json.loads(reference.read_bytes())["source"]
    warm = json.loads((directory / "capture.json").read_bytes())
    cold = json.loads((directory / "reopen.json").read_bytes())
    selected = warm["adapters"]
    if base_control:
        if selected or warm["version_sha256"] is not None:
            raise ValueError("Base control requires a branch without an adapter")
    elif len(selected) != 1 or warm["version_sha256"] != expected["version"]:
        raise ValueError("Captured adapter differs from the independent reference")
    if (
        warm["profile"]["model_weights_sha256"] != expected["base"]
        or warm["features_sha256"] != expected["features"]
    ):
        raise ValueError("Base weights or training features differ from the reference")

    interrupted = expected["interrupted_tokens"]
    suffix = expected["continuation"]
    if (
        warm["history"] != expected["prompt"] + interrupted
        or warm["position"] != len(warm["history"])
        or warm["interrupted_ids"] != interrupted
        or warm["continuation"] != suffix
    ):
        raise ValueError(
            "Captured token history differs from the independent reference"
        )
    restore = cold["restore"]
    if (
        cold["worker"] == warm["worker"]
        or cold["pid"] == warm["pid"]
        or restore["forward_tokens"] != 0
        or cold["prefix_forwards"] != 0
        or cold["forward_tokens"] != len(suffix)
        or cold["exact_rows"] != len(suffix) + 1
        or cold["logits_per_row"] != VOCAB_SIZE
        or restore["native_pid"] != cold["worker"]
        or cold["continuation"] != suffix
        or cold["terminal_snapshot"] != warm["terminal_snapshot"]
        or restore["snapshot"] != warm["checkpoint"]
        or restore["consumed"] != warm["position"]
        or restore["execution_profile_id"] != warm["profile"]["execution_profile_id"]
    ):
        raise ValueError("Fresh-process recovery receipt differs from the capture")

    raw = tensor_file.read_bytes()
    if not base_control and hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError("Independent adapter tensor file failed its digest")
    oracle = load(raw)
    captured = load_file(directory / "continuation.safetensors")
    reopened = load_file(directory / "reopen-continuation.safetensors")
    count = len(suffix) + 1
    keys = ["checkpoint", *(f"step_{i}" for i in range(1, count))]
    if set(captured) != set(keys) or set(reopened) != set(keys):
        raise ValueError("Missing or unexpected warm or reopened rows")

    checks = []
    for offset, key in enumerate(keys):
        step = len(interrupted) + offset
        row = reopened[key]
        target = oracle[f"step_{step}"]
        record = expected["rows"][step]
        for tensor in (row, captured[key], target):
            if tensor.shape != (VOCAB_SIZE,) or tensor.dtype != torch.float32:
                raise ValueError(f"Incomplete or wrong-dtype vocabulary row at {key}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite logits at {key}")
        observed_sha = digest(row)
        expected_sha = digest(target)
        field = "base_sha256" if base_control else "adapted_sha256"
        if (
            expected_sha != record[field]
            or record["consumed"] != warm["position"] + offset
        ):
            raise ValueError(f"Independent reference row or position changed at {key}")
        if observed_sha != warm["row_sha256"][key] or not torch.equal(
            row.view(torch.int32), captured[key].view(torch.int32)
        ):
            raise ValueError(f"Warm and reopened logits differ at {key}")
        difference = row.double() - target.double()
        maximum = difference.abs().max().item()
        rms = difference.square().mean().sqrt().item()
        top = int(row.argmax())
        expected_top = int(target.argmax())
        allowed = record["allowed"]
        eligible = allowed[int(row[allowed].argmax())]
        reference_eligible = allowed[int(target[allowed].argmax())]
        if offset < len(suffix) and eligible != suffix[offset]:
            raise ValueError(
                f"Captured choice differs from its vocabulary row at {key}"
            )
        if not base_control and reference_eligible != record["next_eligible"]:
            raise ValueError(
                f"Independent choice differs from its recorded row at {key}"
            )
        checks.append(
            dict(
                position=record["consumed"],
                sha256=observed_sha,
                reference_sha256=expected_sha,
                exact=observed_sha == expected_sha,
                max_abs=maximum,
                rms=rms,
                top=top,
                reference_top=expected_top,
                eligible_top=eligible,
                reference_eligible_top=reference_eligible,
                passed=(
                    maximum <= MAX_ABS
                    and rms <= MAX_RMS
                    and top == expected_top
                    and eligible == reference_eligible
                ),
            )
        )
    return dict(
        base_control=base_control,
        version_sha256=warm["version_sha256"],
        source_worker=warm["worker"],
        fresh_worker=cold["worker"],
        prefix_forwards=restore["forward_tokens"],
        continuation=suffix,
        max_abs_limit=MAX_ABS,
        rms_limit=MAX_RMS,
        rows=checks,
        passed=all(check["passed"] for check in checks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_tensors", type=Path)
    parser.add_argument("--base-control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(
        args.directory,
        args.reference,
        args.reference_tensors,
        base_control=args.base_control,
    )
    write_json(args.directory / "independent-continuation.json", report)
    if not report["passed"]:
        raise SystemExit("Cached continuation exceeded the frozen independent limits")


if __name__ == "__main__":
    main()
