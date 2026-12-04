# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared PCC probe checkpoint format and integrity checks."""

import json
from hashlib import file_digest, sha256

import torch

CHECKPOINT_VERSION = 2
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
    if "pcc_manifest" in metadata:
        envelope = json.loads(metadata["pcc_manifest"])
        if not isinstance(envelope, dict) or set(envelope) != {"manifest", "sha256"}:
            raise ValueError("Invalid PCC checkpoint envelope")
        manifest = envelope["manifest"]
        encoded = canonical_json(manifest)
        expected = envelope["sha256"]
        version = CHECKPOINT_VERSION
    else:
        encoded = metadata.get("pcc_probe", "")
        expected = metadata.get("pcc_digest")
        manifest = json.loads(encoded) if encoded else None
        version = 1
    if sha256(encoded.encode()).hexdigest() != expected:
        raise ValueError("Checkpoint manifest digest mismatch")
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] != version
    ):
        raise ValueError("Missing or unsupported PCC checkpoint manifest")
    return manifest
