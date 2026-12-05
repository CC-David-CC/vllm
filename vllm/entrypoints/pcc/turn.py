# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A native vLLM decode request with a full-logit export at its boundary."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import torch

from vllm import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.sample.logit_bias import MAX_NUM_ALLOWED_TOKEN_IDS

from .state import new_schedule, run_step, zero_private_pages

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    from .worker import PCCWorker


def turn_sampling(runner, request_id, capacity, allowed):
    mask = None
    if allowed is not None and len(allowed) > MAX_NUM_ALLOWED_TOKEN_IDS:
        bits = np.zeros(((runner.vocab_size + 31) // 32) * 32, dtype=np.uint8)
        bits[np.asarray(allowed)] = 1
        packed = np.packbits(bits, bitorder="little").view(np.int32)
        mask = GrammarOutput(
            [request_id], np.tile(packed, (runner.decode_query_len, 1))
        )
        allowed = None
    return SamplingParams(
        temperature=0, ignore_eos=True, allowed_token_ids=allowed, max_tokens=capacity
    ), mask


class NativeTurn:
    """One scheduler request owned by the current backend lease."""

    def __init__(self, worker: PCCWorker):
        self.worker = worker
        self.request: Request | None = None
        self.pins = ExitStack()
        self.sampling_mask: GrammarOutput | None = None
        self.first_copies: list[KVCacheBlockCopy] | None = None
        self.images: tuple = ()
        self.features: list = []

    def begin(self, parent, first, allowed):
        if self.request is not None:
            raise RuntimeError("A native turn is already active")
        image = self.worker._pcc_images[parent]
        prefix = list(image.pages.prefix)
        self.images = image.images
        self.features = self.worker._pcc_features(prefix, self.images)
        if len(prefix) >= self.worker._pcc_manager.max_model_len:
            raise ValueError("Turn exceeds the model capacity")
        request_id = uuid4().hex
        params, self.sampling_mask = turn_sampling(
            self.worker.model_runner,
            request_id,
            self.worker._pcc_manager.max_model_len,
            allowed,
        )
        req = Request(
            request_id,
            prefix,
            params,
            None,
            resumable=True,
            lora_request=self.worker._pcc_lora,
        )
        req.append_output_token_ids(first)
        req.num_computed_tokens = len(prefix)
        self.request = req
        self.pins = ExitStack()
        try:
            self.first_copies = self.pins.enter_context(
                image.pages.writable_fork(req, 1)
            )
            tables = self.worker._pcc_manager.get_block_ids(req.request_id)
            zero_private_pages(self.worker._pcc_views, tables, image.tables)
            self.worker._pcc_scheduler.add_request(req)
        except BaseException:
            self.drop()
            raise

    @torch.inference_mode()
    def next(self):
        req = self.request
        if req is None:
            raise ValueError("No active turn")
        sched = self.worker._pcc_scheduler
        runner = self.worker.model_runner
        output = sched.schedule()
        for new in output.scheduled_new_reqs:
            new.mm_features = self.features
        if output.num_scheduled_tokens != {req.request_id: 1}:
            raise RuntimeError("Turn scheduling diverged from the consumed boundary")
        # The model runner applies COW copies after its own zeroing pass.
        output.kv_cache_block_copies = self.first_copies
        for groups in output.scheduled_cached_reqs.new_block_ids:
            if groups:
                zero_private_pages(self.worker._pcc_views, groups)
        result = runner.execute_model(output)
        if result is None:
            result = runner.sample_tokens(
                self.sampling_mask or sched.get_grammar_bitmask(output)
            )
        if hasattr(result, "get_output"):
            result = result.get_output()
        self.pins.close()
        self.first_copies = None
        replies = sched.update_from_output(output, result)
        self.worker._pcc_forward_tokens += 1
        (reply,) = replies[0].outputs
        (token,) = reply.new_token_ids
        if (
            reply.request_id != req.request_id
            or req.num_computed_tokens != req.num_tokens - 1
        ):
            raise RuntimeError("Native turn has an uncommitted scheduler step")
        return token

    @torch.inference_mode()
    def finish(self):
        req = self.request
        if req is None:
            raise ValueError("No active turn")
        try:
            history = list(req.all_token_ids)
            pos = len(history) - 1
            if req.num_computed_tokens != pos or req.num_in_flight_tokens:
                raise RuntimeError("Turn boundary requires one committed pending token")
            blocks = self.worker._pcc_manager.allocate_slots(req, 1)
            if blocks is None:
                raise MemoryError("Insufficient pages at the turn boundary")
            zero_private_pages(self.worker._pcc_views, blocks.get_block_ids())
            # The last emitted token has been sampled but has not yet been fed
            # to the model. Consume it once and keep the raw next-token row.
            finish = SchedulerOutput.make_empty()
            finish.finished_req_ids = {req.request_id}
            self.worker.model_runner.finish_requests(finish)
            schedule = new_schedule(
                history[:-1],
                req.sampling_params,
                self.worker._pcc_manager.get_block_ids(req.request_id),
                seed=history[-1],
                zero_ids=self.worker._pcc_manager.take_new_block_ids(),
                request_id=req.request_id,
                features=self.features,
                lora_request=req.lora_request,
            )
            schedule.kv_cache_block_copies = self.first_copies
            frontier, record = run_step(self.worker.model_runner, schedule, pos)
            self.worker._pcc_forward_tokens += len(record["forward_ids"])
            if record["forward_ids"] != history[-1:]:
                raise RuntimeError("Native turn sealed a different token")
            req.num_computed_tokens += 1
            return self.worker._pcc_publish(req, frontier, images=self.images)
        finally:
            self.drop()

    def drop(self):
        req = self.request
        if req is None:
            return
        self.request = None
        self.sampling_mask = None
        self.images = ()
        self.features = []
        self.pins.close()
        sched = self.worker._pcc_scheduler
        if req.request_id in sched.requests:
            sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            self.worker._pcc_manager.free(req)
        finish = SchedulerOutput.make_empty()
        finish.finished_req_ids = {req.request_id}
        self.worker.model_runner.finish_requests(finish)
