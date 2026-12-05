# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker extension for a dedicated single-rank PCC numerical engine."""

import os
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from vllm import SamplingParams, __version__
from vllm.config.utils import hash_config
from vllm.logger import init_logger
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.v1.core.kv_cache_snapshot import ResidentKVSnapshot
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from .checkpoint import CHECKPOINT_VERSION, VOCAB_SIZE, digest
from .mtp import DraftState, SpeculativeTurn, pending_drafts
from .state import (
    CacheViews,
    atomic_save,
    logical_tables,
    new_schedule,
    page_rows,
    profile,
    read_state,
    restore,
    run_step,
    snapshot,
    validate_page_state,
    zero_private_pages,
)
from .turn import NativeTurn

logger = init_logger(__name__)


@dataclass
class _Image:
    pages: ResidentKVSnapshot
    tables: tuple[list[int], ...]
    frontier: torch.Tensor
    images: tuple
    mtp: DraftState | None


class PCCWorker:
    model_runner: Any  # Provided by the vLLM worker extension interface.

    def pcc_open(
        self, execution_profile="reference", two_frame_video=False, adapter=None
    ):
        runner = self.model_runner
        if hasattr(self, "_pcc_images") or runner.req_states.req_id_to_index:
            raise RuntimeError("PCC requires an idle, dedicated engine")
        config = runner.vllm_config
        if (
            config.parallel_config.world_size != 1
            or config.scheduler_config.max_num_seqs != 1
        ):
            raise ValueError("PCC requires one sequence on one rank")
        reference = config.additional_config.get("qwen4_reference_arithmetic")
        if runner.speculator is not None and not (
            execution_profile == "reference"
            and reference
            and not two_frame_video
            and config.speculative_config.method == "mtp"
            and 1 <= runner.num_speculative_steps <= 3
            and not config.scheduler_config.async_scheduling
        ):
            raise ValueError("PCC MTP requires a synchronous reference text worker")
        if execution_profile == "reference":
            if not reference:
                raise ValueError(
                    "The PCC reference profile requires reference arithmetic"
                )
        elif not (
            execution_profile == "experimental-blackwell-fp8"
            and not reference
            and not runner.model_config.enforce_eager
            and runner.model_config.quantization == "fp8"
            and config.cache_config.cache_dtype == "nvfp4"
            and config.attention_config.indexer_kv_dtype == "fp8"
            and config.kernel_config.sparse_indexer_topk_backend == "torch"
            and is_deep_gemm_e8m0_used()
        ):
            raise ValueError("PCC worker configuration differs from its named profile")
        size, hash_size = resolve_kv_cache_block_sizes(runner.kv_cache_config, config)
        self._pcc_scheduler = Scheduler(
            config,
            runner.kv_cache_config,
            StructuredOutputManager(config),
            size,
            hash_size,
        )
        self._pcc_manager = self._pcc_scheduler.kv_cache_manager
        self._pcc_video = two_frame_video
        lora_request = None
        if adapter is not None:
            from vllm.lora.request import LoRARequest

            lora_request = LoRARequest(*adapter)
        if (lora_request is None) != (config.lora_config is None):
            raise ValueError("PCC worker and request disagree on adapter selection")
        self._pcc_lora = lora_request
        self._pcc_depth = runner.num_speculative_steps
        self._turn = SpeculativeTurn(self) if self._pcc_depth else NativeTurn(self)
        self._pcc_mtp_verified = self._pcc_mtp_consumed = 0
        self._pcc_mtp_proposed = self._pcc_mtp_accepted = 0
        self._pcc_views = CacheViews(runner).views
        self._pcc_images: dict[str, _Image] = {}
        self._pcc_forward_tokens = 0
        self._pcc_frontier_exports = 0
        self._pcc_decode_graphs = 0
        if reference:
            from vllm.models.qwen4_exp.nvidia.reference_arithmetic import ReferenceMoE

            self._pcc_decode_graphs = sum(
                isinstance(module, ReferenceMoE) and module.decode_graph is not None
                for module in runner.model.modules()
            )
        self._pcc_profile = profile(runner)
        self._pcc_profile.pop("model")
        if lora_request is not None:
            self._pcc_profile["adapter_sha256"] = lora_request.lora_name
        if self._pcc_depth:
            self._pcc_profile["mtp_depth"] = self._pcc_depth
        self._pcc_profile["source_version"] = __version__
        self._pcc_profile["cuda"] = torch.version.cuda
        self._pcc_profile["libraries"] = {
            name: version(name) for name in ("transformers", "triton", "cuda-bindings")
        }
        if not reference:
            self._pcc_profile["libraries"]["flashinfer-python"] = version(
                "flashinfer-python"
            )
            self._pcc_profile["compilation"] = hash_config(config.compilation_config)
        self._pcc_profile["fp8_e8m0"] = (
            is_deep_gemm_e8m0_used()
            if runner.model_config.quantization == "fp8"
            else None
        )
        return os.getpid(), self._pcc_profile

    def pcc_turn_begin(self, parent, first, allowed):
        self._turn.begin(parent, first, allowed)

    def pcc_turn_next(self):
        return self._turn.next()

    def pcc_turn_finish(self):
        return self._turn.finish()

    def pcc_turn_drop(self):
        self._turn.drop()

    def pcc_cache_capacity(self):
        """Report what one full request needs from the initialized native page pool."""
        runner = self.model_runner
        config = runner.kv_cache_config
        groups = []
        for group, refs in zip(
            config.kv_cache_groups, self._pcc_views.group_data_refs, strict=True
        ):
            blocks = group.max_allocated_blocks_per_request(runner.vllm_config)
            bytes_per_block = sum(
                self._pcc_views.tensors[i].tensor[0].nbytes
                for i in {r.tensor_idx for r in refs}
            )
            groups.append(
                dict(
                    manager=group.manager_cls.__name__,
                    block_size=group.block_size,
                    blocks_at_capacity=blocks,
                    bytes_per_block=bytes_per_block,
                )
            )
        return dict(
            capacity=runner.vllm_config.model_config.max_model_len,
            groups=groups,
            pool_blocks=config.num_blocks,
            free_blocks=self._pcc_manager.block_pool.get_num_free_blocks(),
            pool_bytes=sum(t.tensor.nbytes for t in self._pcc_views.tensors),
            blocks_per_full_request=sum(g["blocks_at_capacity"] for g in groups),
            estimated_image_bytes=sum(
                g["blocks_at_capacity"] * g["bytes_per_block"] for g in groups
            ),
        )

    def pcc_stats(self):
        return {
            "forward_tokens": self._pcc_forward_tokens,
            "consumed_tokens": self._pcc_forward_tokens
            - self._pcc_mtp_verified
            + self._pcc_mtp_consumed,
            "mtp_proposed": self._pcc_mtp_proposed,
            "mtp_accepted": self._pcc_mtp_accepted,
            "images": len(self._pcc_images),
            "free_pages": self._pcc_manager.block_pool.get_num_free_blocks(),
            "frontier_rows_exported": self._pcc_frontier_exports,
            "reference_expert_graphs_at_open": self._pcc_decode_graphs,
        }

    def pcc_page_ownership(self, handles):
        """Measure live physical KV ranges belonging to the requested snapshots."""
        from collections import Counter

        ranges = []
        for handle in handles:
            image = self._pcc_images[handle]
            owned = set()
            for idx, blocks in page_rows(self._pcc_views, image.tables).items():
                tensor = self._pcc_views.tensors[idx].tensor
                for block in blocks:
                    page = tensor[block]
                    owned.add((page.data_ptr(), page.nbytes))
            ranges.append(owned)
        owners = Counter(page for group in ranges for page in group)
        by_count: Counter[int] = Counter()
        for (_, size), count in owners.items():
            by_count[count] += size
        return {
            "snapshot_bytes": [sum(size for _, size in group) for group in ranges],
            "exclusive_bytes": [
                sum(size for address, size in group if owners[address, size] == 1)
                for group in ranges
            ],
            "bytes_by_owner_count": {
                str(count): size for count, size in by_count.items()
            },
            "physical_bytes": sum(by_count.values()),
            "physical_ranges": len(owners),
        }

    def pcc_drop(self, handles):
        for handle in handles:
            image = self._pcc_images.pop(handle, None)
            if image is not None:
                image.pages.release()

    def pcc_frontier(self, handle):
        image = self._pcc_images[handle]
        image.frontier = image.frontier.cpu().contiguous()
        self._pcc_frontier_exports += 1
        return image.frontier.numpy().tobytes()

    def pcc_choose_legal(self, handle, mask):
        if not isinstance(mask, bytes) or len(mask) != (VOCAB_SIZE + 7) // 8:
            raise ValueError("Invalid PCC grammar mask")
        import numpy as np

        row = self._pcc_images[handle].frontier.flatten()
        bits = np.unpackbits(np.frombuffer(mask, dtype=np.uint8), bitorder="little")
        if not bits.any():
            raise ValueError("PCC grammar mask has no legal token")
        allowed = torch.from_numpy(bits.view(np.bool_)).to(row.device)
        return row.masked_fill(~allowed, -torch.inf).argmax().item()

    def _pcc_publish(
        self, request, frontier, *, defer_frontier=False, images=(), mtp=None
    ):
        if frontier.dtype != torch.float32 or frontier.shape != (1, VOCAB_SIZE):
            raise ValueError("Invalid consumed frontier")
        handle = uuid4().hex
        if defer_frontier:
            frontier = frontier.clone()
            raw = None
        else:
            raw = frontier.numpy().tobytes()
        owner = ResidentKVSnapshot.take(
            self._pcc_manager, request, bound_lora=self._pcc_lora
        )
        try:
            tables = owner.get_block_ids()
            rows = page_rows(self._pcc_views, tables)
            size = sum(
                self._pcc_views.tensors[i].tensor[0].nbytes * len(blocks)
                for i, blocks in rows.items()
            )
            self._pcc_images[handle] = _Image(owner, tables, frontier, images, mtp)
        except BaseException:
            owner.release()
            raise
        self._pcc_frontier_exports += int(raw is not None)
        return {
            "handle": handle,
            "count": len(owner.prefix),
            "frontier": raw,
            "page_bytes": size,
            "tables": tables,
        }

    @torch.inference_mode()
    def pcc_consume(
        self, parent, ids, defer_frontier=False, additions=(), payloads=None
    ):
        image = None if parent is None else self._pcc_images[parent]
        prefix = () if image is None else image.pages.prefix
        images = (image.images if image else ()) + tuple(additions)
        if (
            not ids
            or any(type(t) is not int or not 0 <= t < VOCAB_SIZE for t in ids)
            or len(prefix) + len(ids) > self._pcc_manager.max_model_len
        ):
            raise ValueError("Invalid PCC input tokens or capacity")
        if isinstance(self._turn, SpeculativeTurn) and parent is not None:
            return self._turn.append(parent, ids, defer_frontier)
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=1)
        req_id = uuid4().hex
        prompt = [*prefix, *ids] if additions else list(prefix or ids)
        features = self._pcc_features([*prefix, *ids], images) if images else []
        request = Request(
            req_id, prompt, params, pooling_params=None, lora_request=self._pcc_lora
        )
        request.num_computed_tokens = len(prefix)
        manager = self._pcc_manager
        chunks = []
        mtp = None

        def step(
            history,
            tokens,
            copies=None,
            *,
            prefill=False,
            new_blocks=None,
            partial_prefill=False,
        ):
            nonlocal mtp
            pos = request.num_computed_tokens
            if new_blocks is None:
                schedule = new_schedule(
                    history,
                    params,
                    manager.get_block_ids(req_id),
                    seed=None if prefill or not pos else tokens[0],
                    computed=pos,
                    features=features,
                    request_id=req_id,
                    lora_request=request.lora_request,
                )
            else:
                schedule = SchedulerOutput.make_empty()
                schedule.scheduled_cached_reqs = CachedRequestData(
                    req_ids=[req_id],
                    new_token_ids=[],
                    new_block_ids=[new_blocks],
                    num_computed_tokens=[pos],
                    num_output_tokens=[0],
                )
            schedule.num_scheduled_tokens = {req_id: len(tokens)}
            schedule.total_num_scheduled_tokens = len(tokens)
            schedule.new_block_ids_to_zero = manager.take_new_block_ids()
            schedule.kv_cache_block_copies = copies
            schedule.num_spec_tokens_to_schedule = min(
                0 if partial_prefill else self._pcc_depth,
                manager.max_model_len - pos - len(tokens),
            )
            logits, actual = run_step(
                self.model_runner,
                schedule,
                pos,
                keep_logits_on_device=defer_frontier,
                partial_prefill=partial_prefill,
            )
            self._pcc_forward_tokens += len(actual["forward_ids"])
            if actual["forward_ids"] != list(tokens):
                raise RuntimeError("vLLM consumed different IDs from PCC history")
            if self._pcc_depth and not partial_prefill:
                mtp = DraftState(
                    request.num_prompt_tokens,
                    1,
                    actual["sampled"],
                    pending_drafts(
                        self.model_runner, req_id, schedule.num_spec_tokens_to_schedule
                    ),
                )
            request.num_computed_tokens += len(tokens)
            chunks.append([pos, len(tokens)])
            return logits

        def allocate(count):
            blocks = manager.allocate_slots(
                request, count, num_lookahead_tokens=self._pcc_depth
            )
            if blocks is None:
                raise MemoryError("Insufficient pages for PCC input")
            new_blocks = blocks.get_block_ids()
            zero_private_pages(self._pcc_views, new_blocks)
            return new_blocks

        chunk_size = (
            self.model_runner.vllm_config.scheduler_config.max_num_batched_tokens
        )

        def prefill(copies=None):
            for start in range(0, len(ids), chunk_size):
                tokens = ids[start : start + chunk_size]
                new_blocks = None
                if start or image is None:
                    allocated = allocate(len(tokens))
                    if start:
                        new_blocks = allocated
                frontier = step(
                    prompt,
                    tokens,
                    copies if start == 0 else None,
                    prefill=True,
                    new_blocks=new_blocks,
                    partial_prefill=start + len(tokens) < len(ids),
                )
                logger.debug(
                    "PCC prefill consumed %d of %d input tokens",
                    start + len(tokens),
                    len(ids),
                )
            return frontier

        cached = []
        try:
            if additions:
                from context_time_travel.vision_embeddings import parse_sve

                from .image import embedding_matrix

                runner = self.model_runner
                for added in additions:
                    key = added["sha256"]
                    if key in cached:
                        continue
                    value = parse_sve(
                        payloads[key],
                        expected_sha256=key,
                        expected_width=runner.model_config.hf_text_config.hidden_size,
                    )
                    matrix = embedding_matrix(value, added)
                    runner.encoder_cache.encoder_outputs[key] = matrix.to(
                        runner.device, runner.model_config.dtype
                    )
                    cached.append(key)
            if image is None:
                frontier = prefill()
            elif additions:
                with image.pages.writable_fork(
                    request, min(chunk_size, len(ids))
                ) as copies:
                    zero_private_pages(
                        self._pcc_views, manager.get_block_ids(req_id), image.tables
                    )
                    frontier = prefill(copies)
            else:
                for i, token in enumerate(ids):
                    history = list(request.all_token_ids)
                    request.append_output_token_ids(token)
                    if i == 0:
                        with image.pages.writable_fork(request, 1) as copies:
                            zero_private_pages(
                                self._pcc_views,
                                manager.get_block_ids(req_id),
                                image.tables,
                            )
                            frontier = step(history, [token], copies)
                    else:
                        allocate(1)
                        frontier = step(history, [token])
            result = self._pcc_publish(
                request, frontier, defer_frontier=defer_frontier, images=images, mtp=mtp
            )
            result["chunks"] = chunks
            return result
        finally:
            for key in cached:
                self.model_runner.encoder_cache.free_encoder_cache(key)
            manager.free(request)
            finished = SchedulerOutput.make_empty()
            finished.finished_req_ids = {req_id}
            self.model_runner.finish_requests(finished)

    @torch.inference_mode()
    def pcc_save(self, handle, path, execution_id, input_digest=None):
        image = self._pcc_images[handle]
        self._pcc_check_input_digest(input_digest)
        tables = logical_tables(image.tables)
        state = snapshot(
            self._pcc_views, page_rows(self._pcc_views, image.tables, tables)
        )
        state["frontier"] = image.frontier.cpu().contiguous()
        atomic_save(
            Path(path),
            state,
            {
                "version": CHECKPOINT_VERSION,
                "profile": self._pcc_profile,
                "execution_id": execution_id,
                "prefix": list(image.pages.prefix),
                **({"mtp": asdict(image.mtp)} if image.mtp is not None else {}),
                **(
                    {"inputs_sha256": input_digest, "images": list(image.images)}
                    if input_digest
                    else {}
                ),
                "block_ids": tables,
                "tensors": {k: digest(v) for k, v in state.items()},
            },
        )

    @torch.inference_mode()
    def pcc_load(
        self, path, history, frontier_sha256, execution_id, input_digest=None, images=()
    ):
        self._pcc_check_input_digest(input_digest)
        manifest, state = read_state(Path(path))
        if (
            manifest.get("profile") != self._pcc_profile
            or manifest.get("execution_id") != execution_id
            or manifest.get("prefix") != history
            or manifest.get("inputs_sha256") != input_digest
            or manifest.get("images", []) != list(images)
            or digest(state["frontier"]) != frontier_sha256
        ):
            raise ValueError(
                "PCC checkpoint differs from the requested history, profile or frontier"
            )
        if not 0 < len(history) <= self._pcc_manager.max_model_len or any(
            type(token) is not int or not 0 <= token < VOCAB_SIZE for token in history
        ):
            raise ValueError("Invalid PCC checkpoint token history")
        frontier = state["frontier"]
        if (
            frontier.dtype != torch.float32
            or frontier.shape != (1, VOCAB_SIZE)
            or not frontier.isfinite().all()
        ):
            raise ValueError("Invalid PCC checkpoint frontier")
        self._pcc_features(history, images)
        mtp = None
        if self._pcc_depth:
            mtp = DraftState.from_manifest(
                manifest.get("mtp"), len(history), self._pcc_depth
            )
        elif "mtp" in manifest:
            raise ValueError("Speculative checkpoint requires its MTP profile")
        saved_tables = manifest["block_ids"]
        validate_page_state(
            self._pcc_views, page_rows(self._pcc_views, saved_tables), state
        )
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=1)
        request = Request(
            uuid4().hex,
            history,
            params,
            pooling_params=None,
            lora_request=self._pcc_lora,
        )
        manager = self._pcc_manager
        try:
            if manager.allocate_slots(request, len(history)) is None:
                raise MemoryError("Insufficient pages to reopen the snapshot")
            manager.take_new_block_ids()  # Every live page below is overwritten.
            live = manager.get_block_ids(request.request_id)
            rows = page_rows(self._pcc_views, live, manifest["block_ids"])
            restore(self._pcc_views, rows, state)
            request.num_computed_tokens = len(history)
            return self._pcc_publish(
                request, state["frontier"], images=tuple(images), mtp=mtp
            )
        finally:
            manager.free(request)

    def _pcc_check_input_digest(self, digest):
        mm = self.model_runner.model_config.multimodal_config
        if mm is None or mm.language_model_only:
            if digest is not None:
                raise ValueError("Image history requires an image-enabled PCC worker")
        elif (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("An image-enabled checkpoint requires a history digest")

    def _pcc_features(self, prefix, images):
        if not images:
            return []
        from .image import image_feature

        config = self.model_runner.model_config
        if (
            config.multimodal_config is None
            or config.multimodal_config.language_model_only
        ):
            raise ValueError("Image input requires an image-enabled PCC worker")
        return [
            image_feature(
                prefix, image, config.hf_config, two_frame_video=self._pcc_video
            )
            for image in images
        ]
