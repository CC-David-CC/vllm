# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-rank page transport and consumed-token execution for PCC."""

import importlib.metadata
import os
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

from .checkpoint import VOCAB_SIZE, canonical_json, digest, read_manifest, sha256_file

REQUEST_ID = "pcc-exact-probe"
_PAGE_TRANSFER_BYTES = 64 * 1024**2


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
    mm = vllm_config.model_config.multimodal_config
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
            {
                "qwen4_reference_arithmetic": (
                    "exact-shape-image-rope-v1"
                    if mm is not None and not mm.language_model_only
                    else "exact-shape-text-indexer-rope-v1"
                )
            }
            if vllm_config.additional_config.get("qwen4_reference_arithmetic")
            else {}
        ),
        **(
            {"gdn_decode_reduction": "torch-key-axis-sum-v1"}
            if vllm_config.additional_config.get("qwen4_reference_gdn_sum")
            else {}
        ),
        **(
            {"qsa_kernel": "torch-grouped-kv-balanced-v2"}
            if vllm_config.additional_config.get("qwen4_reference_grouped_qsa")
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


def logical_tables(tables):
    """Number pages by their first logical occurrence, preserving aliases."""
    ordinals = {0: 0}
    return [
        [ordinals.setdefault(block, len(ordinals)) for block in group]
        for group in tables
    ]


def page_rows(views, tables, saved_tables=None):
    """Return live page IDs in the snapshot's original serialization order."""
    if saved_tables is None:
        saved_tables = tables
    rows: defaultdict[int, set[int]] = defaultdict(set)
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


def _transfer_batches(tensor, blocks):
    pages = max(1, _PAGE_TRANSFER_BYTES // tensor[0].nbytes)
    for start in range(0, len(blocks), pages):
        batch = slice(start, start + pages)
        ids = torch.tensor(blocks[batch], device=tensor.device)
        yield batch, ids


def snapshot(views, rows):
    state = {}
    for index, blocks in rows.items():
        tensor = views.tensors[index].tensor
        saved = torch.empty(
            (len(blocks), tensor.shape[1]), dtype=tensor.dtype, device="cpu"
        )
        for batch, ids in _transfer_batches(tensor, blocks):
            saved[batch].copy_(tensor.index_select(0, ids))
        state[f"page_{index}"] = saved
    return state


def zero_private_pages(views, tables, parent=()):
    """Initialize every serialized byte before a private page's first write."""
    if parent:
        shared = {block for group in parent for block in group}
        tables = [[block for block in group if block not in shared] for group in tables]
    if not any(tables):
        return
    for index, blocks in page_rows(views, tables).items():
        if blocks:
            tensor = views.tensors[index].tensor
            ids = async_tensor_h2d(blocks, device=tensor.device, dtype=torch.long)
            tensor.index_fill_(0, ids, 0)


def validate_page_state(views, rows, state):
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


def restore(views, rows, state):
    validate_page_state(views, rows, state)
    for index, blocks in rows.items():
        tensor = views.tensors[index].tensor
        for batch, ids in _transfer_batches(tensor, blocks):
            tensor.index_copy_(0, ids, state[f"page_{index}"][batch].to(tensor.device))


def run_step(
    runner,
    schedule,
    expected_position,
    *,
    keep_logits_on_device=False,
    partial_prefill=False,
):
    runner.execute_model(schedule)
    state = runner.execute_model_state
    batch = state.input_batch
    assert len(batch.req_ids) == 1
    token_ids = batch.input_ids[: batch.num_tokens].cpu().tolist()
    positions = batch.positions[: batch.num_tokens].cpu().tolist()
    assert positions == list(
        range(expected_position, expected_position + batch.num_tokens)
    )
    record = {"forward_positions": positions, "forward_ids": token_ids}
    logits = None
    if not partial_prefill:
        logits = runner.model_state.compute_sample_logits(
            state.hidden_states[batch.logits_indices]
        ).float()
        if not keep_logits_on_device:
            logits = logits.cpu().contiguous()
            record["logit_sha256"] = digest(logits)
        if logits.shape != (1, VOCAB_SIZE) or not torch.isfinite(logits).all():
            raise ValueError("Invalid Qwen4 full-logit frontier")
    output = runner.sample_tokens(None)
    if hasattr(output, "get_output"):
        output = output.get_output()
    (sampled,) = output.sampled_token_ids
    if partial_prefill:
        if sampled:
            raise RuntimeError("Partial vLLM prefill emitted an output token")
    else:
        (record["sampled"],) = sampled
    return logits, record


def new_schedule(
    prefix,
    params,
    tables,
    seed=None,
    zero_ids=None,
    request_id=REQUEST_ID,
    *,
    computed=0,
    features=(),
    lora_request=None,
):
    schedule = SchedulerOutput.make_empty()
    schedule.scheduled_new_reqs = [
        NewRequestData(
            req_id=request_id,
            prompt_token_ids=prefix,
            mm_features=list(features),
            sampling_params=params,
            pooling_params=None,
            block_ids=tables,
            num_computed_tokens=computed if seed is None else len(prefix),
            lora_request=lora_request,
            prefill_token_ids=prefix if seed is None else prefix + [seed],
        )
    ]
    count = len(prefix) - computed if seed is None else 1
    schedule.num_scheduled_tokens = {request_id: count}
    schedule.total_num_scheduled_tokens = count
    schedule.new_block_ids_to_zero = zero_ids
    return schedule


def atomic_save(path, state, manifest=None):
    metadata = None
    if manifest is not None:
        encoded = canonical_json(manifest)
        # safetensors does not guarantee ordering between metadata keys.
        metadata = {
            "pcc_manifest": canonical_json(
                {"manifest": manifest, "sha256": sha256(encoded.encode()).hexdigest()}
            )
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
