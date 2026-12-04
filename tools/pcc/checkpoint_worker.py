# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated vLLM worker for PCC checkpoint qualification."""

import importlib.metadata
import os
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from checkpoint_io import (
    CHECKPOINT_VERSION,
    VOCAB_SIZE,
    canonical_json,
    digest,
    read_manifest,
    sha256_file,
)
from safetensors import safe_open
from safetensors.torch import save_file

from vllm import SamplingParams, __version__
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.request import Request

REQUEST_ID = "pcc-exact-probe"
CONTINUATION = 8


class CacheViews(OffloadingConnectorWorker):
    """Reuse offloading's page views with all local groups selected."""

    def __init__(self, runner):
        self.vllm_config = runner.vllm_config
        self.kv_cache_config = replace(runner.kv_cache_config)
        self.kv_cache_config.prefix_cacheable_group_ids = tuple(
            range(len(self.kv_cache_config.kv_cache_groups))
        )
        self.register_kv_caches(runner.kv_caches_by_layer)

    def _init_worker(self, kv_caches):
        self.views = kv_caches


def profile(runner):
    vllm_config = runner.vllm_config
    model = Path(vllm_config.model_config.model).resolve()
    engram = vllm_config.engram_config
    return {
        "version": importlib.metadata.version("vllm"),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(runner.device),
        "model": str(model),
        "model_manifest": {
            name: sha256_file(model / name)
            for name in (
                "config.json",
                "model.safetensors.index.json",
                "tokenizer_config.json",
                "tiktoken.model",
                "tokenization_qwen4.py",
                "encoding_qwen4.py",
            )
        },
        "dtype": str(vllm_config.model_config.dtype),
        "kv_cache_dtype": vllm_config.cache_config.cache_dtype,
        "indexer_dtype": vllm_config.attention_config.indexer_kv_dtype,
        "indexer_topk": vllm_config.kernel_config.sparse_indexer_topk_backend,
        "moe_backend": vllm_config.kernel_config.moe_backend,
        "gdn_prefill_backend": vllm_config.additional_config.get(
            "gdn_prefill_backend", "auto"
        ),
        **(
            {"qwen4_reference_arithmetic": "exact-shape-v1"}
            if vllm_config.additional_config.get("qwen4_reference_arithmetic")
            else {}
        ),
        "engram_cpu_offload": engram.cpu_offload,
        "engram_disk_offload": engram.disk_offload,
        "groups": [
            {
                "manager": group.manager_cls.__name__,
                "block_size": group.block_size,
                "prefix_cacheable": group.prefix_cacheable,
                "role": str(group.role),
                "specs": {
                    name: repr(spec) for name, spec in group.kv_cache_specs.items()
                },
            }
            for group in runner.kv_cache_config.kv_cache_groups
        ],
    }


def allocate(runner, prefix, params, displaced):
    config = runner.kv_cache_config
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(config, runner.vllm_config)
    manager = KVCacheManager(
        config,
        runner.model_config.max_model_len,
        scheduler_size,
        hash_size,
        enable_caching=False,
    )
    if displaced:
        pool = manager.block_pool
        blocks = pool.get_new_blocks(pool.get_num_free_blocks())
        pool.free_blocks(reversed(blocks))
    request = Request(REQUEST_ID, prefix, params, pooling_params=None)
    assert manager.allocate_slots(request, len(prefix) + CONTINUATION) is not None
    return manager.get_block_ids(REQUEST_ID), manager.take_new_block_ids()


def page_rows(views, tables, saved_tables=None):
    """Return live page IDs in the snapshot's original serialization order."""
    if saved_tables is None:
        saved_tables = tables
    rows = defaultdict(set)
    relocation = {0: 0}
    for refs, saved, live in zip(
        views.group_data_refs, saved_tables, tables, strict=True
    ):
        assert refs, "A live cache group has no offloader page views"
        for source, target in zip(saved, live, strict=True):
            if type(source) is not int or source < 0 or (source == 0) != (target == 0):
                raise ValueError("Invalid saved page ID or mismatched null page")
            if relocation.setdefault(source, target) != target:
                raise ValueError("One saved page maps to multiple live pages")
        for ref in refs:
            rows[ref.tensor_idx].update(block for block in saved if block)
    if len(set(relocation.values())) != len(relocation):
        raise ValueError("Multiple saved pages map to one live page")
    return {
        index: [relocation[block] for block in sorted(blocks)]
        for index, blocks in rows.items()
    }


def snapshot(views, rows):
    state = {}
    for index, blocks in rows.items():
        tensor = views.tensors[index].tensor
        ids = torch.tensor(blocks, device=tensor.device)
        state[f"page_{index}"] = tensor.index_select(0, ids).cpu().contiguous()
    return state


def restore(views, rows, state):
    expected = {f"page_{index}" for index in rows} | {"frontier"}
    if expected != set(state):
        raise ValueError(
            "Checkpoint tensor inventory differs from the live page layout"
        )
    for index, blocks in rows.items():
        tensor = views.tensors[index].tensor
        saved = state[f"page_{index}"]
        if saved.shape != (len(blocks), tensor.shape[1]) or saved.dtype != tensor.dtype:
            raise ValueError(
                f"Checkpoint page shape or dtype differs for tensor {index}"
            )
    for index, blocks in rows.items():
        tensor = views.tensors[index].tensor
        ids = torch.tensor(blocks, device=tensor.device)
        tensor.index_copy_(0, ids, state[f"page_{index}"].to(tensor.device))


def run_step(runner, schedule, expected_position):
    runner.execute_model(schedule)
    state = runner.execute_model_state
    batch = state.input_batch
    assert len(batch.req_ids) == 1
    token_ids = batch.input_ids[: batch.num_tokens].cpu().tolist()
    positions = batch.positions[: batch.num_tokens].cpu().tolist()
    assert positions == list(
        range(expected_position, expected_position + batch.num_tokens)
    )
    logits = (
        runner.model_state.compute_sample_logits(
            state.hidden_states[batch.logits_indices]
        )
        .float()
        .cpu()
        .contiguous()
    )
    assert logits.shape == (1, VOCAB_SIZE) and torch.isfinite(logits).all()
    output = runner.sample_tokens(None)
    if hasattr(output, "get_output"):
        output = output.get_output()
    ((sampled,),) = output.sampled_token_ids
    return logits, {
        "forward_positions": positions,
        "forward_ids": token_ids,
        "sampled": sampled,
        "logit_sha256": digest(logits),
    }


def new_schedule(
    prefix, params, tables, seed=None, zero_ids=None, request_id=REQUEST_ID
):
    schedule = SchedulerOutput.make_empty()
    schedule.scheduled_new_reqs = [
        NewRequestData(
            req_id=request_id,
            prompt_token_ids=prefix,
            mm_features=[],
            sampling_params=params,
            pooling_params=None,
            block_ids=tables,
            num_computed_tokens=0 if seed is None else len(prefix),
            lora_request=None,
            prefill_token_ids=prefix if seed is None else prefix + [seed],
        )
    ]
    count = len(prefix) if seed is None else 1
    schedule.num_scheduled_tokens = {request_id: count}
    schedule.total_num_scheduled_tokens = count
    schedule.new_block_ids_to_zero = zero_ids
    return schedule


def next_schedule(cursor, output_count):
    schedule = SchedulerOutput.make_empty()
    schedule.scheduled_cached_reqs = CachedRequestData(
        req_ids=[REQUEST_ID],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[cursor],
        num_output_tokens=[output_count],
    )
    schedule.num_scheduled_tokens = {REQUEST_ID: 1}
    schedule.total_num_scheduled_tokens = 1
    return schedule


def atomic_save(path, state, manifest=None):
    metadata = None
    if manifest is not None:
        encoded = canonical_json(manifest)
        metadata = {
            "pcc_probe": encoded,
            "pcc_digest": sha256(encoded.encode()).hexdigest(),
        }
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".pcc-", delete=False
        ) as temporary:
            stage = Path(temporary.name)
        try:
            save_file(state, str(stage), metadata=metadata)
            with stage.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(stage, path)
            os.fsync(directory)
        finally:
            stage.unlink(missing_ok=True)
    finally:
        os.close(directory)


def read_state(path):
    with safe_open(str(path), framework="pt") as checkpoint:
        manifest = read_manifest(checkpoint)
        tensors = manifest.get("tensors")
        if not isinstance(tensors, dict) or set(tensors) != set(checkpoint.keys()):
            raise ValueError("Checkpoint tensor inventory differs from its manifest")
        state = {name: checkpoint.get_tensor(name) for name in tensors}
        for name, tensor in state.items():
            if digest(tensor) != tensors[name]:
                raise ValueError(f"Checkpoint digest mismatch for {name}")
    return manifest, state


class CheckpointWorker:
    @torch.inference_mode()
    def pcc_checkpoint_probe(self, mode, path, prefix=None):
        runner = self.model_runner
        if (
            runner.speculator is not None
            or runner.vllm_config.parallel_config.world_size != 1
            or runner.req_states.req_id_to_index
        ):
            raise RuntimeError(
                "The probe requires an idle single-rank worker without MTP"
            )
        path = Path(path)
        settings = profile(runner)
        fp8_e8m0 = (
            is_deep_gemm_e8m0_used()
            if runner.model_config.quantization == "fp8"
            else None
        )
        if mode == "reopen":
            manifest, state = read_state(path)
            if canonical_json(manifest.get("profile")) != canonical_json(settings):
                raise ValueError("Checkpoint profile differs from the live engine")
            if manifest.get("source_version", __version__) != __version__:
                raise ValueError(
                    "Checkpoint vLLM source version differs from the worker"
                )
            if "fp8_e8m0" in manifest and manifest["fp8_e8m0"] != fp8_e8m0:
                raise ValueError(
                    "Checkpoint FP8 scale format differs from the live engine"
                )
            prefix = manifest.get("prefix")
            seed = manifest.get("seed")
            if type(seed) is not int or not 0 <= seed < VOCAB_SIZE:
                raise ValueError("Invalid checkpoint continuation token")
        elif mode != "capture":
            raise ValueError(f"Unknown checkpoint probe mode {mode}")
        if (
            not isinstance(prefix, list)
            or not prefix
            or any(
                type(token) is not int or not 0 <= token < VOCAB_SIZE
                for token in prefix
            )
        ):
            raise ValueError("Invalid checkpoint prefix tokens")
        assert any(
            group["block_size"] > 1 and len(prefix) % group["block_size"]
            for group in settings["groups"]
        )
        views = CacheViews(runner).views
        params = SamplingParams(
            temperature=0.0, max_tokens=CONTINUATION + 1, ignore_eos=True
        )
        tables, zero_ids = allocate(runner, prefix, params, displaced=mode == "reopen")
        rows = page_rows(
            views, tables, manifest["block_ids"] if mode == "reopen" else None
        )
        result = {
            "pid": os.getpid(),
            "source_version": __version__,
            "tables": tables,
            "rows": rows,
            "profile": settings,
        }
        first_continuation = None

        if mode == "capture":
            frontier, prefill = run_step(
                runner, new_schedule(prefix, params, tables, zero_ids=zero_ids), 0
            )
            assert prefill["forward_ids"] == prefix
            state = snapshot(views, rows)
            state["frontier"] = frontier
            seed = prefill["sampled"]
            atomic_save(
                path,
                state,
                dict(
                    version=CHECKPOINT_VERSION,
                    source_version=__version__,
                    fp8_e8m0=fp8_e8m0,
                    profile=settings,
                    prefix=prefix,
                    block_ids=tables,
                    seed=seed,
                    tensors={name: digest(tensor) for name, tensor in state.items()},
                ),
            )
        else:
            frontier = state["frontier"]
            if frontier.shape != (1, VOCAB_SIZE) or frontier.dtype != torch.float32:
                raise ValueError("Invalid checkpoint frontier shape or dtype")
            restore(views, rows, state)
            relocated = snapshot(views, rows)
            assert all(
                torch.equal(tensor, state[name]) for name, tensor in relocated.items()
            )
            first_continuation = new_schedule(prefix, params, tables, seed=seed)

        result["checkpoint_sha256"] = sha256_file(path)
        result["checkpoint_bytes"] = path.stat().st_size
        result["prefix_length"] = len(prefix)
        result["frontier_sha256"] = digest(frontier)
        result["seed"] = seed
        continuation = []
        continuation_logits = {}
        expected_id = seed
        for i in range(CONTINUATION):
            cursor = len(prefix) + i
            schedule = (
                first_continuation
                if i == 0 and first_continuation
                else next_schedule(cursor, i + 1)
            )
            logits, record = run_step(runner, schedule, cursor)
            assert record["forward_ids"] == [expected_id]
            expected_id = record["sampled"]
            continuation.append(record)
            continuation_logits[f"step_{i}"] = logits
        atomic_save(
            path.with_name(f"{mode}-continuation.safetensors"), continuation_logits
        )
        result["continuation"] = continuation
        return result
