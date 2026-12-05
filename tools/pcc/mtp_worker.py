# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint a single native MTP request after a rejected proposal."""

import json
import os
from pathlib import Path

import torch
from checkpoint_worker import CONTINUATION, allocate, next_schedule

from vllm import SamplingParams
from vllm.entrypoints.pcc.checkpoint import CHECKPOINT_VERSION, VOCAB_SIZE, digest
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
    zero_private_pages,
)


def _draft_ids(runner):
    slot = runner.req_states.req_id_to_index[REQUEST_ID]
    return runner.req_states.draft_tokens[slot].tolist()


def _verify_window(runner, history, seed, drafts, original_length):
    start = len(history)
    depth = runner.num_speculative_steps
    remaining = CONTINUATION - (start - original_length)
    assert remaining > 0
    proposed = drafts[: remaining - 1]
    count = 1 + len(proposed)
    schedule = next_schedule(start, start - original_length + 1)
    schedule.scheduled_spec_decode_tokens = {REQUEST_ID: proposed}
    schedule.num_scheduled_tokens = {REQUEST_ID: count}
    schedule.total_num_scheduled_tokens = count
    schedule.num_spec_tokens_to_schedule = depth
    runner.execute_model(schedule)
    state = runner.execute_model_state
    batch = state.input_batch
    ids = batch.input_ids[: batch.num_tokens].tolist()
    positions = batch.positions[: batch.num_tokens].tolist()
    assert ids == [seed, *proposed] and positions == list(range(start, start + count))
    logits = (
        runner.model_state.compute_sample_logits(
            state.hidden_states[batch.logits_indices]
        )
        .float()
        .cpu()
    )
    assert logits.shape == (count, VOCAB_SIZE) and logits.isfinite().all()
    output = runner.sample_tokens(None)
    if hasattr(output, "get_output"):
        output = output.get_output()
    (sampled,) = output.sampled_token_ids
    assert 1 <= len(sampled) <= count and sampled[:-1] == proposed[: len(sampled) - 1]
    next_draft = _draft_ids(runner)
    assert len(next_draft) == depth and all(
        0 <= token < VOCAB_SIZE for token in next_draft
    )
    committed = len(sampled)
    row = logits[committed - 1 : committed]
    record = dict(
        positions=positions,
        input_ids=ids,
        proposed=proposed,
        sampled=sampled,
        row_sha256=[digest(tensor) for tensor in logits],
        next_draft=next_draft,
    )
    return history + ids[:committed], sampled[-1], next_draft, row, record


def _register_restored(
    runner, history, seed, drafts, original_length, accepted, params, tables
):
    schedule = new_schedule(history, params, tables, computed=len(history))
    (new,) = schedule.scheduled_new_reqs
    new.prompt_token_ids = history[:original_length]
    new.prefill_token_ids = new.prompt_token_ids
    schedule.num_scheduled_tokens = {}
    assert schedule.total_num_scheduled_tokens == 0
    runner.execute_model(schedule)
    states = runner.req_states
    slot = states.req_id_to_index[REQUEST_ID]
    # Restore sampled output separately so the next verify is a decode.
    states.all_token_ids.stage_write(
        slot, original_length, history[original_length:] + [seed]
    )
    states.total_len.stage_write_elem(slot, len(history) + 1)
    states.apply_staged_writes()
    states.last_sampled_tokens[slot].fill_(seed)
    states.draft_tokens[slot].copy_(torch.tensor(drafts, device=runner.device))
    runner.model_state.num_accepted_tokens_gpu[slot].fill_(accepted)


class MTPWorker:
    @torch.inference_mode()
    def pcc_mtp_restore_probe(self, mode, path, prompt=None):
        runner = self.model_runner
        config = runner.vllm_config
        if (
            runner.req_states.req_id_to_index
            or runner.speculator is None
            or config.speculative_config.method != "mtp"
            or not config.additional_config.get("qwen4_reference_arithmetic")
        ):
            raise ValueError(
                "MTP checkpoint probe requires an idle native reference MTP worker"
            )
        depth = runner.num_speculative_steps
        settings = profile(runner)
        settings["mtp_depth"] = depth
        path = Path(path)
        params = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
        views = CacheViews(runner).views
        openings = []
        prefill_sha256 = None
        prefix_positions = []
        if mode == "mtp-capture":
            assert prompt and all(
                type(i) is int and 0 <= i < VOCAB_SIZE for i in prompt
            )
            original_length = len(prompt)
            tables, zero = allocate(runner, prompt, params, displaced=False)
            zero_private_pages(views, tables)
            schedule = new_schedule(prompt, params, tables, zero_ids=zero)
            schedule.num_spec_tokens_to_schedule = depth
            first_row, prefill = run_step(runner, schedule, 0)
            assert prefill["forward_ids"] == prompt
            prefix_positions = prefill["forward_positions"]
            prefill_sha256 = digest(first_row)
            history, seed, drafts = prompt, prefill["sampled"], _draft_ids(runner)
            while True:
                history, seed, drafts, row, window = _verify_window(
                    runner, history, seed, drafts, original_length
                )
                openings.append(window)
                accepted = len(window["sampled"])
                if len(history) >= original_length + CONTINUATION:
                    raise ValueError(
                        "Fixture needs a rejection before its terminal row"
                    )
                if accepted <= len(window["proposed"]):
                    break
            assert any(
                group["block_size"] > 1 and len(history) % group["block_size"]
                for group in settings["groups"]
            )
            slot = runner.req_states.req_id_to_index[REQUEST_ID]
            assert accepted == int(runner.model_state.num_accepted_tokens_gpu[slot])
            tensors = snapshot(views, page_rows(views, tables))
            tensors["frontier"] = row
            atomic_save(
                path,
                tensors,
                dict(
                    version=CHECKPOINT_VERSION,
                    profile=settings,
                    prefix=history,
                    original_length=original_length,
                    block_ids=tables,
                    seed=seed,
                    drafts=drafts,
                    accepted=accepted,
                    tensors={name: digest(t) for name, t in tensors.items()},
                ),
            )
        elif mode == "mtp-reopen":
            manifest, tensors = read_state(path)
            if (
                manifest["version"] != CHECKPOINT_VERSION
                or manifest["profile"] != settings
            ):
                raise ValueError("MTP checkpoint version or profile mismatch")
            history = manifest["prefix"]
            original_length, seed = manifest["original_length"], manifest["seed"]
            accepted, drafts, row = (
                manifest["accepted"],
                manifest["drafts"],
                tensors["frontier"],
            )
            if not (
                isinstance(history, list)
                and isinstance(drafts, list)
                and all(
                    type(i) is int and 0 <= i < VOCAB_SIZE
                    for i in [*history, seed, *drafts]
                )
                and type(original_length) is int
                and 0 < original_length < len(history)
                and len(history) < original_length + CONTINUATION
                and type(accepted) is int
                and 1 <= accepted <= depth
                and len(drafts) == depth
                and row.dtype == torch.float32
                and row.shape == (1, VOCAB_SIZE)
                and row.isfinite().all()
                and seed == int(row.argmax())
            ):
                raise ValueError("Invalid consumed MTP checkpoint")
            tables, _ = allocate(
                runner, history[:original_length], params, displaced=True
            )
            restore(views, page_rows(views, tables, manifest["block_ids"]), tensors)
            _register_restored(
                runner, history, seed, drafts, original_length, accepted, params, tables
            )
        else:
            raise ValueError("Unknown MTP checkpoint mode")
        boundary, frontier_sha = len(history), digest(row)
        windows = []
        while len(history) < original_length + CONTINUATION:
            history, seed, drafts, row, record = _verify_window(
                runner, history, seed, drafts, original_length
            )
            windows.append(record)
        return dict(
            pid=os.getpid(),
            tables=tables,
            original_length=original_length,
            boundary=boundary,
            frontier_sha256=frontier_sha,
            accepted=accepted,
            prefix_positions=prefix_positions,
            prefill_sha256=prefill_sha256,
            openings=openings,
            windows=windows,
            terminal=len(history),
            terminal_sha256=digest(row),
        )


def compare(directory, oracle_dir):
    def read(path):
        return json.loads(path.read_text())

    warm, cold = (
        read(directory / f"mtp-{mode}.json") for mode in ("capture", "reopen")
    )
    oracle = read(oracle_dir / "public.json")
    assert warm["pid"] != cold["pid"] and warm["tables"] != cold["tables"]
    assert cold["prefix_positions"] == [] and not cold["openings"]
    assert warm["prefix_positions"] == list(range(oracle["prefix_length"]))
    for key in (
        "original_length",
        "boundary",
        "frontier_sha256",
        "accepted",
        "windows",
        "terminal",
        "terminal_sha256",
    ):
        assert cold[key] == warm[key], key
    start = warm["original_length"]
    expected = oracle["row_sha256"]
    assert warm["prefill_sha256"] == expected[0]
    assert cold["frontier_sha256"] == expected[cold["boundary"] - start]
    assert cold["windows"] and cold["windows"][0]["positions"][0] == cold["boundary"]
    rejected_window = warm["openings"][-1]
    assert cold["accepted"] == len(rejected_window["sampled"])
    assert cold["accepted"] <= len(rejected_window["proposed"])
    offset = 1
    for window in [*warm["openings"], *cold["windows"]]:
        count = len(window["sampled"])
        assert window["positions"][0] == start + offset - 1
        assert (
            window["input_ids"][:count]
            == oracle["token_ids"][offset - 1 : offset - 1 + count]
        )
        assert window["row_sha256"][:count] == expected[offset : offset + count]
        assert window["sampled"] == oracle["token_ids"][offset : offset + count]
        offset += count
    assert offset == len(expected) and cold["terminal_sha256"] == expected[-1]
    return dict(
        passed=True,
        cold_prefix_forwards=0,
        committed_rows=offset,
        boundary=cold["boundary"],
        terminal=cold["terminal"],
        terminal_sha256=cold["terminal_sha256"],
    )
