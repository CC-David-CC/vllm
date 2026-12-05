# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident page ownership for consumed, single-rank hybrid cache frontiers."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Self

from vllm.lora.request import LoRARequest
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock, KVCacheBlockCopy
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.request import Request


@dataclass(eq=False)
class ResidentKVSnapshot:
    """Pin a completed request's pages until its controller releases the snapshot.

    The owning scheduler serializes page operations. Its worker must finish
    the source forward before capture and finish fork copies before returning
    from writable_fork(). A successful fork becomes a normal managed request.
    """

    manager: KVCacheManager
    prefix: tuple[int, ...]
    _cache_salt: str | None
    _blocks: KVCacheBlocks | None
    _shared_counts: tuple[int, ...]
    _bound_adapter: tuple[str, int, str] | None = None

    @classmethod
    def take(
        cls,
        manager: KVCacheManager,
        request: Request,
        *,
        bound_lora: LoRARequest | None = None,
    ) -> Self:
        """Transfer a request's consumed frontier from the scheduler to a snapshot."""
        length = request.num_computed_tokens
        if not 0 < length <= request.num_tokens:
            raise ValueError("A snapshot requires a consumed token frontier")
        if manager.enable_caching:
            raise ValueError("Resident hybrid snapshots require prefix caching off")
        adapter = cls._adapter_key(bound_lora)
        cls._validate_request(request, adapter)
        shared_counts = []
        tables: list[tuple[KVCacheBlock, ...]] = []
        groups = manager.coordinator.single_type_managers
        for group, blocks in zip(
            groups, manager.get_blocks(request.request_id).blocks, strict=True
        ):
            if type(group) is FullAttentionManager:
                used = cdiv(length, group.block_size)
                shared = length // group.block_size
            elif type(group) is CircularBufferManager:
                used, shared = 1, 0
            elif (
                type(group) is MambaManager
                and not group.prefix_caching
                and group.block_size >= manager.max_model_len
            ):
                used, shared = 1 + group.num_speculative_blocks, 0
            else:
                raise ValueError(
                    f"Unsupported resident cache group {type(group).__name__}"
                )
            table = tuple(blocks[:used])
            if len(table) != used or any(b.is_null or b.ref_cnt <= 0 for b in table):
                raise ValueError("Incomplete resident cache at the consumed frontier")
            tables.append(table)
            shared_counts.append(shared)
        snapshot = cls(
            manager,
            tuple(request.all_token_ids[:length]),
            request.cache_salt,
            KVCacheBlocks(tuple(tables)),
            tuple(shared_counts),
            adapter,
        )
        for table in tables:
            manager.block_pool.touch(table)
        manager.free(request)
        return snapshot

    @staticmethod
    def _adapter_key(lora: LoRARequest | None) -> tuple[str, int, str] | None:
        if lora is None:
            return None
        if lora.load_inplace:
            raise ValueError("A resident snapshot requires immutable adapter weights")
        return lora.lora_name, lora.lora_int_id, lora.lora_path

    @classmethod
    def _validate_request(
        cls, request: Request, bound_adapter: tuple[str, int, str] | None
    ) -> None:
        if (
            request.num_in_flight_tokens
            or cls._adapter_key(request.lora_request) != bound_adapter
            or request.prompt_embeds is not None
            or request.mm_features
        ):
            raise ValueError(
                "Forks require a completed token frontier with the same bound adapter"
            )

    def get_block_ids(self) -> tuple[list[int], ...]:
        if self._blocks is None:
            raise ValueError("Resident snapshot was released")
        return self._blocks.get_block_ids()

    def release(self) -> None:
        if self._blocks is not None:
            for table in self._blocks.blocks:
                self.manager.block_pool.free_blocks(reversed(table))
            self._blocks = None

    @contextmanager
    def writable_fork(
        self, request: Request, num_new_tokens: int
    ) -> Iterator[list[KVCacheBlockCopy]]:
        """Allocate private write targets and supply the worker's first-step copies."""
        if self._blocks is None:
            raise ValueError("Resident snapshot was released")
        self._validate_request(request, self._bound_adapter)
        length = len(self.prefix)
        if (
            request.cache_salt != self._cache_salt
            or request.num_computed_tokens != length
            or tuple(request.all_token_ids[:length]) != self.prefix
            or not 0 < num_new_tokens <= self.manager.max_model_len - length
        ):
            raise ValueError(
                "Fork history, cursor or append size differs from the snapshot"
            )
        groups = self.manager.coordinator.single_type_managers
        if any(request.request_id in group.req_to_blocks for group in groups):
            raise ValueError("Fork requires a new request ID")

        pool = self.manager.block_pool
        pins: list[KVCacheBlock] = []
        try:
            # Install immutable pages before admission so the required capacity
            # scales with the private tail even when the pool is nearly full.
            for group, source, shared in zip(
                groups, self._blocks.blocks, self._shared_counts, strict=True
            ):
                if shared:
                    complete = source[:shared]
                    pool.touch(complete)
                    group.req_to_blocks[request.request_id].extend(complete)
            if self.manager.allocate_slots(request, num_new_tokens) is None:
                raise MemoryError("Insufficient free KV pages for the fork")
            copies = []
            allocated = self.manager.get_blocks(request.request_id)
            for source, target, shared in zip(
                self._blocks.blocks, allocated.blocks, self._shared_counts, strict=True
            ):
                for index in range(shared, len(source)):
                    src, dst = source[index], target[index]
                    if not pool.is_block_writable(dst):
                        raise RuntimeError("Fork destination has another cache owner")
                    pins.extend((src, dst))
                    copies.append(KVCacheBlockCopy(src.block_id, dst.block_id))
            pool.touch(pins)
            try:
                yield copies
            finally:
                pool.free_blocks(pins)
        except BaseException:
            # A cancelled first step can leave pending zeroes for destinations
            # that are about to return to the pool and acquire different owners.
            for group in groups:
                if group.new_block_ids:
                    owned = group.req_to_blocks.get(request.request_id, ())
                    private_ids = {
                        b.block_id for b in owned if pool.is_block_writable(b)
                    }
                    group.new_block_ids[:] = [
                        block
                        for block in group.new_block_ids
                        if block not in private_ids
                    ]
            self.manager.free(request)
            raise
