# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture independent frozen BF16 head features for a bounded PCC training split."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from checkpoint_io import canonical_json, sha256_file
from safetensors.torch import save_file
from tools.qwen4_tokenizer import Qwen4Tokenizer
from torch_reference import reference_head


def examples(path, tokenizer):
    records = json.loads(path.read_bytes())
    if not isinstance(records, list) or not 2 <= len(records) <= 8:
        raise ValueError("A bounded training split and held-out split are required")
    seen = set()
    result = []
    for item in records:
        split = item["split"]
        ids = tokenizer.encode(item["prompt"])
        target = tokenizer.encode(item["completion"])
        if (
            split not in ("train", "holdout")
            or not 1 <= len(ids) <= 128
            or len(target) != 1
            or tuple(ids) in seen
        ):
            raise ValueError("Expected distinct bounded prompts and one target token")
        seen.add(tuple(ids))
        result.append(dict(split=split, tokens=ids, target=target[0]))
    if {r["split"] for r in result} != {"train", "holdout"}:
        raise ValueError("Both training and held-out examples are required")
    return result


@torch.inference_mode()
def capture(model, fixture, directory):
    config = json.loads((model / "config.json").read_bytes())
    if "quantization_config" in config or config["text_config"]["hidden_size"] != 2048:
        raise ValueError("Expected the official unquantized Qwen4 BF16 base")
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    weights = {
        name: sha256_file(model / name)
        for name in sorted(set(index["weight_map"].values()))
    }
    weight_id = hashlib.sha256(canonical_json(weights).encode()).hexdigest()
    inputs = examples(fixture, Qwen4Tokenizer(model))
    profile = dict(
        dtype="torch.bfloat16",
        kv_cache_dtype="auto",
        indexer_dtype="auto",
        indexer_topk="torch",
    )
    tensors = {}
    for i, item in enumerate(inputs):
        hidden, head = reference_head(
            model, dict(profile=profile, prefix=item["tokens"])
        )
        base = F.linear(hidden, head).float()
        if hidden.shape != (1, 2048) or base.shape != (1, 248320):
            raise ValueError("Incomplete frozen-head forward")
        tensors[f"hidden_{i}"] = hidden[0].cpu().contiguous()
        tensors[f"logits_{i}"] = base[0].cpu().contiguous()
        del head, hidden, base
    if directory.exists():
        raise FileExistsError(directory)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir(mode=0o700)
        payload = stage / "features.safetensors"
        save_file(tensors, str(payload))
        manifest = dict(
            schema=1,
            model=str(model),
            model_weights_sha256=weight_id,
            shard_sha256=weights,
            model_config_sha256=sha256_file(model / "config.json"),
            tokenizer_sha256=sha256_file(model / "tiktoken.model"),
            fixture_sha256=sha256_file(fixture),
            payload_sha256=sha256_file(payload),
            execution=profile,
            examples=inputs,
        )
        (stage / "features.json").write_text(canonical_json(manifest) + "\n")
        stage.rename(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    capture(args.model.resolve(strict=True), args.examples, args.directory.resolve())


if __name__ == "__main__":
    main()
