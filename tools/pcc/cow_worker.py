# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise resident hybrid forks and compare them with public unbranched replay."""

import os
from contextlib import nullcontext

import torch
from checkpoint_io import VOCAB_SIZE, digest
from checkpoint_worker import CONTINUATION

from vllm import SamplingParams
from vllm.entrypoints.pcc.state import (
    CacheViews,
    new_schedule,
    page_rows,
    run_step,
    snapshot,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_snapshot import ResidentKVSnapshot
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import Request

BRANCHES = {"left": 123, "right": 400}


def public_trajectory(engine, prefix, tokens, *, trace=False):
    params = SamplingParams(
        temperature=0,
        ignore_eos=True,
        allowed_token_ids=None if trace else [tokens[0]],
        trace_decode_token_ids=tokens if trace else None,
        max_tokens=len(tokens),
        logprobs=-1,
        flat_logprobs=True,
        detokenize=False,
    )
    (request,) = engine.generate([{"prompt_token_ids": prefix}], params, use_tqdm=False)
    (output,) = request.outputs
    assert request.finished and list(request.prompt_token_ids) == prefix
    assert list(output.token_ids) == tokens
    flat = output.logprobs
    assert flat is not None and len(flat) == len(tokens)
    hashes = []
    for start, end in zip(flat.start_indices, flat.end_indices, strict=True):
        ids = torch.tensor(flat.token_ids[start:end], dtype=torch.long)
        assert torch.equal(ids.unique(), torch.arange(VOCAB_SIZE))
        values = torch.tensor(flat.logprobs[start:end], dtype=torch.float32)
        assert values.isfinite().all()
        hashes.append(digest(torch.empty(VOCAB_SIZE).scatter_(0, ids, values)))
    return {"tokens": tokens, "rows": hashes}


def public_oracle(engine, prefix):
    return {
        "pid": os.getpid(),
        "branches": {
            name: public_trajectory(engine, prefix, [token] * (CONTINUATION + 1))
            for name, token in BRANCHES.items()
        },
    }


def check_replay(measured, oracle):
    assert oracle["pid"] != measured["pid"]
    summary = []
    for order in measured["orders"]:
        for name, record in order.items():
            control = oracle["branches"][name]
            assert control["rows"] == [
                measured["frontier_sha256"],
                *record["row_sha256"],
            ], name
            assert control["tokens"][:-1] == record["forward_ids"]
            assert len(set(record["positions"])) == CONTINUATION
            assert record["copied"] and record["private_bytes"] > 0
            sources, destinations = zip(*record["copied"], strict=True)
            assert set(sources).isdisjoint(destinations)
            assert set(record["shared_pages"]).isdisjoint(destinations)
            assert record["shared_pages"] == measured["complete_page_ids"]
            assert (record["shared_bytes"] > 0) == bool(measured["complete_page_ids"])
            summary.append(
                {
                    "branch": name,
                    "shared_bytes": record["shared_bytes"],
                    "private_bytes": record["private_bytes"],
                    "copied_pages": len(sources),
                    "full_rows": len(control["rows"]),
                    "repeated_prefix_forwards": sum(
                        p < measured["prefix_forwards"] for p in record["positions"]
                    ),
                }
            )
    assert (
        oracle["branches"]["left"]["rows"][1:]
        != oracle["branches"]["right"]["rows"][1:]
    )
    return {
        "prefix": measured["prefix_forwards"],
        "branches": summary,
        "pool_free_before": measured["pool_free_before"],
        "pool_free_after": measured["pool_free_after"],
    }


class CowWorker:
    @torch.inference_mode()
    def pcc_cow_probe(self, prefix):
        runner = self.model_runner
        assert runner.speculator is None and not runner.req_states.req_id_to_index
        config = runner.kv_cache_config
        scheduler_size, hash_size = resolve_kv_cache_block_sizes(
            config, runner.vllm_config
        )
        manager = KVCacheManager(
            config,
            runner.model_config.max_model_len,
            scheduler_size,
            hash_size,
            enable_caching=False,
        )
        views = CacheViews(runner).views
        pool = manager.block_pool
        baseline = pool.get_num_free_blocks()
        length = len(prefix)
        params = SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=CONTINUATION + 1
        )
        root_request = Request("pcc-root", list(prefix), params, pooling_params=None)
        assert manager.allocate_slots(root_request, length) is not None
        root_tables = manager.get_block_ids(root_request.request_id)
        frontier, prefill = run_step(
            runner,
            new_schedule(
                prefix,
                params,
                root_tables,
                zero_ids=manager.take_new_block_ids(),
                request_id=root_request.request_id,
            ),
            0,
        )
        assert prefill["forward_ids"] == prefix
        root_request.num_computed_tokens = length
        root = ResidentKVSnapshot.take(manager, root_request)
        last_id = root_request.request_id

        def digests(tables):
            state = snapshot(views, page_rows(views, tables))
            return {key: digest(value) for key, value in state.items()}

        def addresses(tables):
            return [
                (
                    idx,
                    block,
                    views.tensors[idx].tensor[block].data_ptr(),
                    views.tensors[idx].tensor[block].nbytes,
                )
                for idx, blocks in page_rows(views, tables).items()
                for block in blocks
            ]

        initial = digests(root_tables)
        held = pool.get_num_free_blocks()
        results = []
        for order in (("left", "right"), ("right", "left")):
            children = {}
            receipts = {}
            last_hashes = {}
            for step in range(CONTINUATION):
                for name in order:
                    token = BRANCHES[name]
                    if step == 0:
                        branch_params = SamplingParams(
                            temperature=0,
                            ignore_eos=True,
                            allowed_token_ids=[token],
                            max_tokens=CONTINUATION + 1,
                        )
                        child = Request(
                            name, list(prefix), branch_params, pooling_params=None
                        )
                        child.num_computed_tokens = length
                        children[name] = child
                        receipts[name] = {
                            "row_sha256": [],
                            "forward_ids": [],
                            "positions": [],
                            "copied": [],
                        }
                    child = children[name]
                    history = list(child.all_token_ids)
                    child.append_output_token_ids(token)
                    if step == 0:
                        attach = root.writable_fork(child, 1)
                    else:
                        assert manager.allocate_slots(child, 1) is not None
                        attach = nullcontext([])
                    with attach as copies:
                        tables = manager.get_block_ids(name)
                        schedule = new_schedule(
                            history,
                            child.sampling_params,
                            tables,
                            seed=token,
                            zero_ids=manager.take_new_block_ids(),
                            request_id=name,
                        )
                        schedule.finished_req_ids = {last_id}
                        schedule.kv_cache_block_copies = copies
                        _, output = run_step(runner, schedule, length + step)
                        assert (
                            output["forward_ids"] == [token]
                            and output["sampled"] == token
                        )
                        last_id = name
                        receipt = receipts[name]
                        receipt["row_sha256"].append(output["logit_sha256"])
                        receipt["forward_ids"].extend(output["forward_ids"])
                        receipt["positions"].extend(output["forward_positions"])
                        receipt["copied"].extend(list(c) for c in copies)
                    child.num_computed_tokens += 1
                    assert digests(root_tables) == initial
                    for other, last in last_hashes.items():
                        if other != name:
                            assert digests(manager.get_block_ids(other)) == last
                    last_hashes[name] = digests(tables)
            root_ranges = set(addresses(root_tables))
            left = set(addresses(manager.get_block_ids("left")))
            right = set(addresses(manager.get_block_ids("right")))
            shared = left & right & root_ranges
            assert left & right == shared
            assert left - shared and right - shared
            for name, child in children.items():
                receipt = receipts[name]
                tables = manager.get_block_ids(name)
                receipt["tables"] = tables
                receipt["shared_pages"] = sorted({block for _, block, _, _ in shared})
                receipt["shared_bytes"] = sum(size for _, _, _, size in shared)
                receipt["shared_ranges"] = sorted(shared)
                receipt["private_bytes"] = sum(
                    x[-1] for x in set(addresses(tables)) - shared
                )
                assert receipt["positions"] == list(
                    range(length, length + CONTINUATION)
                )
                manager.free(child)
            assert pool.get_num_free_blocks() == held
            results.append(receipts)
        # Cancel before dispatch. Destination pages and pending zeroes must
        # be returned together before a different request reuses the pool.
        cancelled = Request("cancelled", list(prefix), params, pooling_params=None)
        cancelled.num_computed_tokens = length
        from concurrent.futures import CancelledError

        try:
            with root.writable_fork(cancelled, 1):
                raise CancelledError
        except CancelledError:
            pass
        assert manager.take_new_block_ids() == []
        assert pool.get_num_free_blocks() == held
        # Under pressure a failed attach must release its partial page ownership.
        taken = pool.get_new_blocks(pool.get_num_free_blocks())
        denied = Request("no-space", list(prefix), params, pooling_params=None)
        denied.num_computed_tokens = length
        try:
            with root.writable_fork(denied, 1):
                raise AssertionError("Fork admitted with no free write targets")
        except MemoryError:
            pass
        assert pool.get_num_free_blocks() == 0
        assert not any(manager.get_block_ids(denied.request_id))
        pool.free_blocks(taken)
        assert pool.get_num_free_blocks() == held
        assert digests(root_tables) == initial
        root.release()
        assert pool.get_num_free_blocks() == baseline
        empty = SchedulerOutput.make_empty()
        empty.finished_req_ids = {last_id}
        runner.finish_requests(empty)
        return {
            "pid": os.getpid(),
            "frontier_sha256": digest(frontier),
            "prefix_forwards": len(prefill["forward_ids"]),
            "root_tables": root_tables,
            "complete_page_ids": sorted(
                block
                for group, table in zip(
                    manager.coordinator.single_type_managers, root_tables, strict=True
                )
                if type(group) is FullAttentionManager
                for block in table[: length // group.block_size]
            ),
            "pool_free_before": baseline,
            "pool_free_after": pool.get_num_free_blocks(),
            "root_sha256": initial,
            "orders": results,
        }
