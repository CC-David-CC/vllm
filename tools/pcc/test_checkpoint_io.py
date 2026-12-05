# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from vllm.entrypoints.pcc import state as page_state
from vllm.entrypoints.pcc.checkpoint import CHECKPOINT_VERSION, canonical_json, digest
from vllm.entrypoints.pcc.state import (
    atomic_save,
    logical_tables,
    read_state,
    zero_private_pages,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
)


def test_bounded_transfers_preserve_page_order_and_skip_unowned_pages(monkeypatch):
    monkeypatch.setattr(page_state, "_PAGE_TRANSFER_BYTES", 8)
    data = torch.arange(36, dtype=torch.uint8).reshape(9, 4)
    views = CanonicalKVCaches(
        [CanonicalKVCacheTensor(data, 4)], [[CanonicalKVCacheRef(0, 4)]]
    )
    captured = page_state.snapshot(views, {0: [4, 7, 3, 5, 1]})
    expected = data[[4, 7, 3, 5, 1]].clone()
    assert torch.equal(captured["page_0"], expected)
    assert digest(captured["page_0"]) == sha256(expected.numpy().tobytes()).hexdigest()
    data.fill_(254)
    captured["frontier"] = torch.zeros(1)
    page_state.restore(views, {0: [2, 8, 5, 7, 3]}, captured)
    assert torch.equal(data[[2, 8, 5, 7, 3]], expected)
    assert torch.all(data[[0, 1, 4, 6]] == 254)


def test_repeated_serialization_has_one_content_address(tmp_path):
    state = {"page_0": torch.arange(96, dtype=torch.uint8)}
    manifest = {
        "version": CHECKPOINT_VERSION,
        "tensors": {"page_0": digest(state["page_0"])},
    }
    path = tmp_path / "checkpoint"
    hashes = set()
    for _ in range(24):
        atomic_save(path, state, manifest)
        hashes.add(sha256(path.read_bytes()).hexdigest())
    assert len(hashes) == 1
    actual, restored = read_state(path)
    assert actual == manifest
    assert torch.equal(restored["page_0"], state["page_0"])


def test_old_manifest_still_requires_its_original_digest(tmp_path):
    data = torch.arange(9)
    state = {"page_0": data}
    old = {"version": 1, "tensors": {"page_0": digest(data)}}
    encoded = canonical_json(old)
    path = tmp_path / "old"
    metadata = {
        "pcc_probe": encoded,
        "pcc_digest": sha256(encoded.encode()).hexdigest(),
    }
    save_file(state, str(path), metadata=metadata)
    manifest, restored = read_state(path)
    assert manifest == old and torch.equal(restored["page_0"], data)
    metadata["pcc_digest"] = "0" * 64
    save_file(state, str(path), metadata=metadata)
    with pytest.raises(ValueError, match="manifest digest"):
        read_state(path)


def test_logical_page_table_is_independent_of_allocator_order():
    expected = [[1, 2], [0, 1], [3]]
    assert logical_tables([[5, 9], [0, 5], [2]]) == expected
    assert logical_tables([[3, 2], [0, 3], [9]]) == expected


def test_recycled_pages_clear_all_packed_bytes_and_preserve_shared_rows():
    storage = torch.full((6, 32), 37, dtype=torch.int8)
    views = CanonicalKVCaches(
        [CanonicalKVCacheTensor(storage, 32)],
        [[CanonicalKVCacheRef(0, 32)], [CanonicalKVCacheRef(0, 4)]],
    )
    zero_private_pages(views, ([1, 4], [0, 3]), parent=([1, 2], [5]))
    expected = torch.full_like(storage, 37)
    expected[3:5] = 0
    assert torch.equal(storage, expected)
