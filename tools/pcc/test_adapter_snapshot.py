# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_snapshot import ResidentKVSnapshot
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request


@pytest.fixture
def manager():
    spec = AttentionSpec(block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32)
    group = KVCacheGroup(
        {"layer": spec}, FullAttentionManager.config(), spec.block_size
    )
    config = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[group])
    return KVCacheManager(config, 32, 8, 8, enable_caching=False)


def request(name, tokens, adapter):
    return Request(
        name, tokens, SamplingParams(max_tokens=1), None, lora_request=adapter
    )


@pytest.mark.parametrize("with_adapter", [False, True])
def test_matching_adapter_forks_and_releases_pages(manager, with_adapter):
    # Exercise allocator ownership without loading weights or running a model.
    bound = LoRARequest("head", 1, "/fixture/head") if with_adapter else None
    prefix = list(range(9))
    initial_free = manager.block_pool.get_num_free_blocks()
    root = request("root", prefix, bound)
    assert manager.allocate_slots(root, len(prefix)) is not None
    root.num_computed_tokens = len(prefix)
    snapshot = ResidentKVSnapshot.take(manager, root, bound_lora=bound)
    (source,) = snapshot.get_block_ids()
    child = request("child", prefix + [23], bound)
    child.num_computed_tokens = len(prefix)
    with snapshot.writable_fork(child, 1) as copies:
        (destination,) = manager.get_block_ids(child.request_id)
        assert destination[0] == source[0] and destination[1] != source[1]
        assert copies == [(source[1], destination[1])]
    manager.free(child)
    snapshot.release()
    assert manager.block_pool.get_num_free_blocks() == initial_free


@pytest.mark.parametrize(
    "other",
    [
        None,
        LoRARequest("other", 1, "/fixture/head"),
        LoRARequest("head", 2, "/fixture/head"),
        LoRARequest("head", 1, "/fixture/other"),
        LoRARequest("head", 1, "/fixture/head", load_inplace=True),
    ],
    ids=["base", "name", "id", "path", "in-place"],
)
def test_adapter_mismatch_preserves_owned_pages(manager, other):
    bound = LoRARequest("head", 1, "/fixture/head")
    prefix = list(range(9))
    initial_free = manager.block_pool.get_num_free_blocks()
    root = request("root", prefix, bound)
    assert manager.allocate_slots(root, len(prefix)) is not None
    root.num_computed_tokens = len(prefix)
    free_with_root = manager.block_pool.get_num_free_blocks()
    original = manager.get_block_ids(root.request_id)
    with pytest.raises(ValueError, match="adapter"):
        ResidentKVSnapshot.take(manager, root, bound_lora=other)
    assert manager.get_block_ids(root.request_id) == original
    assert manager.block_pool.get_num_free_blocks() == free_with_root

    snapshot = ResidentKVSnapshot.take(manager, root, bound_lora=bound)
    child = request("child", prefix + [23], other)
    child.num_computed_tokens = len(prefix)
    with pytest.raises(ValueError, match="adapter"), snapshot.writable_fork(child, 1):
        pytest.fail("Mismatched adapter reached a writable fork")
    assert snapshot.get_block_ids() == original
    assert manager.block_pool.get_num_free_blocks() == free_with_root
    snapshot.release()
    assert manager.block_pool.get_num_free_blocks() == initial_free
