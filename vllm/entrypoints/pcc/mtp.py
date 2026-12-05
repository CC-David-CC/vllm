# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Qwen4 draft verification at a PCC-owned consumed boundary."""

from dataclasses import dataclass
from uuid import uuid4

import torch

from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, SchedulerOutput
from vllm.v1.request import Request

from .checkpoint import VOCAB_SIZE
from .state import new_schedule, zero_private_pages
from .turn import turn_sampling


@dataclass(frozen=True)
class DraftState:
    prompt_length: int
    accepted: int
    seed: int
    drafts: tuple[int, ...]

    @classmethod
    def from_manifest(cls, value, length, depth):
        if not isinstance(value, dict) or set(value) != {
            "prompt_length",
            "accepted",
            "seed",
            "drafts",
        }:
            raise ValueError("Incomplete MTP boundary")
        prompt_length, accepted = value["prompt_length"], value["accepted"]
        seed, drafts = value["seed"], value["drafts"]
        if not (
            type(prompt_length) is int
            and 1 <= prompt_length <= length
            and type(accepted) is int
            and 1 <= accepted <= min(depth + 1, max(1, length - prompt_length))
            and isinstance(drafts, list)
            and len(drafts) <= depth
            and all(type(i) is int and 0 <= i < VOCAB_SIZE for i in [seed, *drafts])
        ):
            raise ValueError("Invalid MTP boundary")
        return cls(prompt_length, accepted, seed, tuple(drafts))


def pending_drafts(runner, req_id, count):
    slot = runner.req_states.req_id_to_index[req_id]
    return tuple(runner.req_states.draft_tokens[slot, :count].tolist())


def register_consumed(
    runner, req_id, history, first, boundary, params, tables, copies=None, zero_ids=None
):
    prompt = history[: boundary.prompt_length]
    schedule = new_schedule(
        prompt,
        params,
        tables,
        computed=len(prompt),
        request_id=req_id,
        zero_ids=zero_ids,
    )
    schedule.scheduled_new_reqs[0].num_computed_tokens = len(history)
    schedule.num_scheduled_tokens = {}
    schedule.kv_cache_block_copies = copies
    runner.execute_model(schedule)
    states = runner.req_states
    slot = states.req_id_to_index[req_id]
    # Generated tokens must stay outside the original prefill range.
    states.all_token_ids.stage_write(
        slot, len(prompt), history[len(prompt) :] + [first]
    )
    states.total_len.stage_write_elem(slot, len(history) + 1)
    states.apply_staged_writes()
    states.last_sampled_tokens[slot].fill_(first)
    drafts = boundary.drafts if first == boundary.seed else ()
    if drafts:
        states.draft_tokens[slot, : len(drafts)].copy_(
            torch.tensor(drafts, device=runner.device)
        )
    runner.model_state.num_accepted_tokens_gpu[slot].fill_(boundary.accepted)


class SpeculativeTurn:
    """Keep the native verification window on the worker until PCC seals its cursor."""

    def __init__(self, worker):
        self.worker = worker
        self.request: Request | None = None
        self.sampling_mask: GrammarOutput | None = None
        self.hidden: torch.Tensor | None = None
        self.sampled = []
        self.draft_width = 0
        self.window_start = 0
        self.verified = 0
        self.chunks = []

    @torch.inference_mode()
    def begin(self, parent, first, allowed):
        if self.request is not None:
            raise RuntimeError("A speculative turn is already active")
        worker = self.worker
        image = worker._pcc_images[parent]
        boundary = image.mtp
        prefix = list(image.pages.prefix)
        capacity = worker._pcc_manager.max_model_len
        if boundary is None or len(prefix) >= capacity:
            raise ValueError("Invalid MTP source or turn exceeds capacity")
        request_id = uuid4().hex
        params, self.sampling_mask = turn_sampling(
            worker.model_runner, request_id, capacity, allowed
        )
        req = Request(request_id, prefix[: boundary.prompt_length], params, None)
        req.append_output_token_ids(prefix[boundary.prompt_length :] + [first])
        req.num_computed_tokens = self.start = len(prefix)
        self.request = req
        self.draft_width = len(boundary.drafts) if first == boundary.seed else 0
        self.hidden = None
        self.sampled = []
        self.verified = 0
        self.chunks.clear()
        try:
            with image.pages.writable_fork(req, 1) as copies:
                tables = worker._pcc_manager.get_block_ids(req.request_id)
                zero_private_pages(worker._pcc_views, tables, image.tables)
                register_consumed(
                    worker.model_runner,
                    req.request_id,
                    prefix,
                    first,
                    boundary,
                    params,
                    tables,
                    copies,
                    worker._pcc_manager.take_new_block_ids(),
                )
        except BaseException:
            self.drop()
            raise

    def _verify(self, width):
        req = self.request
        if req is None:
            raise RuntimeError("No active speculative turn")
        worker = self.worker
        runner = worker.model_runner
        manager = worker._pcc_manager
        cursor = req.num_tokens - 1
        remaining = manager.max_model_len - cursor
        if remaining < 1:
            raise ValueError("MTP verification exceeds capacity")
        width = min(width, remaining - 1)
        count = width + 1
        draft_count = min(runner.num_speculative_steps, remaining - count)
        req.num_computed_tokens = cursor
        blocks = manager.allocate_slots(req, count, num_lookahead_tokens=draft_count)
        if blocks is None:
            raise MemoryError("Insufficient pages for MTP verification")
        new_blocks = blocks.get_block_ids()
        zero_private_pages(worker._pcc_views, new_blocks)
        req_id = req.request_id
        schedule = SchedulerOutput.make_empty()
        schedule.scheduled_cached_reqs = CachedRequestData(
            req_ids=[req_id],
            new_token_ids=[],
            new_block_ids=[new_blocks],
            num_computed_tokens=[cursor],
            num_output_tokens=[req.num_output_tokens],
        )
        # The runner gathers the real candidate IDs from its GPU request state.
        schedule.scheduled_spec_decode_tokens = {req_id: [-1] * width}
        schedule.num_scheduled_tokens = {req_id: count}
        schedule.total_num_scheduled_tokens = count
        schedule.num_spec_tokens_to_schedule = draft_count
        schedule.new_block_ids_to_zero = manager.take_new_block_ids()
        runner.execute_model(schedule)
        state = runner.execute_model_state
        batch = state.input_batch
        if batch.req_ids != [req_id] or batch.num_tokens != count:
            raise RuntimeError("MTP target batch differs from its verification window")
        self.hidden = state.hidden_states[batch.logits_indices]
        result = runner.sample_tokens(self.sampling_mask)
        if hasattr(result, "get_output"):
            result = result.get_output()
        (self.sampled,) = result.sampled_token_ids
        accepted = len(self.sampled)
        if not 1 <= accepted <= count:
            raise RuntimeError("Invalid native MTP acceptance count")
        self.chunks.append([cursor, accepted])
        self.window_start = cursor
        self.draft_width = draft_count
        self.verified += count
        worker._pcc_forward_tokens += count
        worker._pcc_mtp_verified += count
        worker._pcc_mtp_proposed += width
        worker._pcc_mtp_accepted += accepted - 1

    @torch.inference_mode()
    def next(self):
        req = self.request
        if req is None:
            raise RuntimeError("No active speculative turn")
        if self.hidden is None or req.num_tokens - self.window_start > len(
            self.sampled
        ):
            self._verify(self.draft_width)
        token = self.sampled[req.num_tokens - self.window_start - 1]
        req.append_output_token_ids(token)
        return token

    @torch.inference_mode()
    def finish(self, *, defer_frontier=False):
        req = self.request
        if req is None:
            raise RuntimeError("No active speculative turn")
        try:
            if self.hidden is None or req.num_tokens - self.window_start > len(
                self.sampled
            ):
                self._verify(0)
            assert self.hidden is not None
            accepted = req.num_tokens - self.window_start
            index = accepted - 1
            logits = self.worker.model_runner.model_state.compute_sample_logits(
                self.hidden[index : index + 1]
            ).float()
            if not defer_frontier:
                logits = logits.cpu()
            drafts = (
                pending_drafts(
                    self.worker.model_runner, req.request_id, self.draft_width
                )
                if accepted == len(self.sampled)
                else ()
            )
            boundary = DraftState(
                req.num_prompt_tokens, accepted, self.sampled[index], drafts
            )
            req.num_computed_tokens = req.num_tokens
            result = self.worker._pcc_publish(
                req, logits, defer_frontier=defer_frontier, mtp=boundary
            )
            self.worker._pcc_mtp_consumed += req.num_tokens - self.start
            self.chunks[-1][1] = accepted
            result["verified_target_tokens"] = self.verified
            result["chunks"] = self.chunks.copy()
            return result
        finally:
            self.drop()

    @torch.inference_mode()
    def append(self, parent, ids, defer_frontier):
        self.begin(parent, ids[0], None)
        try:
            req = self.request
            assert req is not None
            runner = self.worker.model_runner
            for token in ids[1:]:
                self._verify(0)
                slot = runner.req_states.req_id_to_index[req.request_id]
                runner.req_states.last_sampled_tokens[slot].fill_(token)
                runner.req_states.all_token_ids.stage_write(
                    slot, req.num_tokens, [token]
                )
                runner.req_states.all_token_ids.apply_write()
                req.append_output_token_ids(token)
            result = self.finish(defer_frontier=defer_frontier)
            return result
        finally:
            self.drop()

    def drop(self):
        req = self.request
        if req is not None:
            self.worker._pcc_manager.free(req)
            done = SchedulerOutput.make_empty()
            done.finished_req_ids = {req.request_id}
            self.worker.model_runner.finish_requests(done)
        self.request = None
        self.sampling_mask = None
        self.hidden = None
        self.sampled = []
        self.draft_width = 0
