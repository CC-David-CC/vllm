# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated vLLM worker for PCC checkpoint qualification."""

import os
from pathlib import Path

import torch

from vllm import SamplingParams, __version__
from vllm.entrypoints.pcc.checkpoint import (
    CHECKPOINT_VERSION,
    VOCAB_SIZE,
    canonical_json,
    digest,
    sha256_file,
)
from vllm.entrypoints.pcc.state import (
    REQUEST_ID,
    CacheViews,
    atomic_save,
    new_schedule,
    page_rows,
    profile,
    read_state,
    restore,
    run_step,
    snapshot,
)
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.request import Request

CONTINUATION = 8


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


class CheckpointWorker:
    @torch.inference_mode()
    def pcc_checkpoint_probe(
        self, mode, path, prefix=None, image=None, embedding_path=None
    ):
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
        features = []
        if mode == "reopen" and manifest.get("image") != image:
            raise ValueError("Retained image binding differs from the saved checkpoint")
        if image is not None:
            from image_probe import image_embeddings, image_feature

            feature = image_feature(prefix, image, runner.model_config.hf_config)
            features.append(feature)
            if mode == "capture":
                matrix = image_embeddings(
                    embedding_path,
                    image,
                    runner.model_config.hf_text_config.hidden_size,
                    len(prefix),
                )
                runner.encoder_cache.encoder_outputs[feature.identifier] = matrix.to(
                    device=runner.device, dtype=runner.model_config.dtype
                )
            elif embedding_path is not None:
                raise ValueError("Reopen uses only the saved grid and native pages")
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
            initial = new_schedule(prefix, params, tables, zero_ids=zero_ids)
            initial.scheduled_new_reqs[0].mm_features = features
            frontier, prefill = run_step(runner, initial, 0)
            if features:
                rope = runner.model_state.rope_state
                result["prefill_mrope"] = rope.get_positions(len(prefix)).cpu().tolist()
                runner.encoder_cache.free_encoder_cache(features[0].identifier)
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
                    **({"image": image} if features else {}),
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
            first_continuation.scheduled_new_reqs[0].mm_features = features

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
            if features:
                record["mrope"] = (
                    runner.model_state.rope_state.get_positions(1).flatten().tolist()
                )
            assert record["forward_ids"] == [expected_id]
            expected_id = record["sampled"]
            continuation.append(record)
            continuation_logits[f"step_{i}"] = logits
        atomic_save(
            path.with_name(f"{mode}-continuation.safetensors"), continuation_logits
        )
        result["continuation"] = continuation
        return result
