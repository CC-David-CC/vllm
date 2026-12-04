# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared PCC probe checkpoint format and integrity checks."""

import json
from hashlib import file_digest, sha256

import torch

CHECKPOINT_VERSION = 1
VOCAB_SIZE = 248_320


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def sha256_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_manifest(checkpoint):
    metadata = checkpoint.metadata() or {}
    encoded = metadata.get("pcc_probe", "")
    if sha256(encoded.encode()).hexdigest() != metadata.get("pcc_digest"):
        raise ValueError("Checkpoint manifest digest mismatch")
    manifest = json.loads(encoded)
    if not isinstance(manifest, dict) or manifest.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Missing or unsupported PCC probe checkpoint manifest")
    return manifest
