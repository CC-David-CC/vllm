# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.entrypoints.pcc.checkpoint import VOCAB_SIZE
from vllm.entrypoints.pcc.mtp import DraftState
from vllm.models.qwen4_exp.nvidia.reference_arithmetic import (
    _conv_history,
    _save_conv_history,
)
from vllm.models.qwen4_exp.nvidia.reference_mtp import _row_metadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


@pytest.mark.parametrize(
    ("length", "accepted", "drafts"),
    [(67, 1, [3, 4, 5]), (69, 2, []), (71, 4, [3, 4, 5])],
)
def test_load_prompt_interruption_and_fully_accepted_boundaries(
    length, accepted, drafts
):
    data = dict(prompt_length=67, accepted=accepted, seed=0, drafts=drafts)
    assert DraftState.from_manifest(data, length, 3) == DraftState(
        67, accepted, 0, tuple(drafts)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt_length": 0},
        {"prompt_length": 70},
        {"prompt_length": True},
        {"accepted": 0},
        {"accepted": 3},
        {"accepted": True},
        {"seed": -1},
        {"seed": VOCAB_SIZE},
        {"drafts": [True]},
        {"drafts": [VOCAB_SIZE]},
        {"drafts": [0, 0, 0, 0]},
        {"drafts": None},
        {"extra": 1},
    ],
)
def test_reject_invalid_durable_draft_state(changes):
    data = dict(prompt_length=67, accepted=2, seed=1, drafts=[])
    with pytest.raises(ValueError, match="MTP boundary"):
        DraftState.from_manifest(data | changes, 69, 3)


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [3, 6])
def test_rejection_selects_recurrent_slot_and_preserves_each_conv_window(
    accepted, width
):
    slots = torch.tensor([[4, 2, 6, 1]], dtype=torch.int32)
    meta = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=4,
        num_actual_tokens=4,
        spec_state_indices_tensor=slots,
        num_accepted_tokens=torch.tensor([accepted]),
    )
    pool = torch.zeros(7, width + 3, 2).transpose(1, 2)
    old = torch.arange(2 * (width + 3)).view(2, -1)
    pool[4] = old
    expected = old[:, accepted - 1 : accepted - 1 + width]
    saved_windows = []
    for index in range(4):
        row = _row_metadata(meta, index, 4, torch.tensor([0, 1]))
        expected_slot = slots[0, index - 1 if index else accepted - 1]
        assert row.read_slot.item() == expected_slot.item()
        assert row.non_spec_state_indices_tensor.item() == slots[0, index].item()
        assert row.conv_slot.item() == 4
        history = _conv_history(pool, row.conv_slot, width, None, row)
        assert torch.equal(history[0], expected)
        expected = torch.cat((expected[:, 1:], torch.full((2, 1), 100 + index)), dim=1)
        _save_conv_history(pool, row.conv_slot, expected.unsqueeze(0).float(), row)
        saved_windows.append(expected)
    for index, expected in enumerate(saved_windows):
        assert torch.equal(pool[4, :, index : index + width], expected)
    assert torch.count_nonzero(pool[[0, 1, 2, 3, 5, 6]]) == 0
