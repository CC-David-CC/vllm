# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise GPU-selected expert shapes after graph capture resources are reclaimed."""

import gc

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_expert_linear_lifetime(dtype):
    from vllm.models.qwen4_exp.nvidia.reference_experts import ExpertLinear

    capacity, hidden, width = 67, 2048, 512
    gate = ExpertLinear(capacity, hidden, width, dtype)
    down = ExpertLinear(capacity, width, hidden, dtype)
    inputs = torch.randn(capacity, hidden, device="cuda", dtype=dtype)
    gate_weight = torch.randn(width, hidden, device="cuda", dtype=dtype)
    down_weight = torch.randn(hidden, width, device="cuda", dtype=dtype)
    count = torch.zeros((), device="cuda", dtype=torch.int64)
    gc.collect()
    torch.accelerator.empty_cache()

    for length in (*range(capacity + 1), 0, 4, 1):
        count.fill_(length)
        actual = down(gate(inputs, gate_weight, count), down_weight, count)
        expected = (inputs[:length] @ gate_weight.T) @ down_weight.T
        torch.testing.assert_close(actual[:length], expected, rtol=0, atol=0)
