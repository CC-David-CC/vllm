# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import torch
import torch.nn.functional as F

from vllm import SamplingParams


def _record_expert_errors(model):
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

    block = next(m for m in model.modules() if isinstance(m, Qwen4ExpSparseMoeBlock))
    model.expert_errors = []

    def compare(block, args, output):
        hidden = args[0]
        scores, _ = block.gate(hidden)
        weights, ids = block.experts.router.select_experts(
            hidden, scores, topk_indices_dtype=torch.int32
        )
        experts = block.experts.routed_experts
        expected = torch.zeros_like(hidden)
        for idx in ids.unique(sorted=True).tolist():
            if idx < 0:
                continue
            slots, rows = torch.where(idx == ids.T)
            gate, up = F.linear(hidden[rows], experts.w13_weight[idx]).chunk(2, -1)
            result = F.linear(F.silu(gate) * up, experts.w2_weight[idx])
            expected[rows] += result * weights[rows, slots, None].to(hidden.dtype)
        delta = (output.routed.float() - expected.float()).abs()
        model.expert_errors.append(
            (len(hidden), delta.count_nonzero().item(), delta.max().item())
        )

    block.register_forward_hook(compare)


def _expert_errors(model):
    return model.expert_errors


def test_reference_experts_match_routed_rows_in_generation(
    tmp_path, vllm_runner, enable_pickle
):
    from .test_config import _text_config

    config = _text_config(
        hidden_size=2048,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        linear_key_head_dim=128,
        output_gate_type="sigmoid",
        linear_value_head_dim=128,
        hc_count=4,
        hc_lowrank=256,
        ple_layer_ids=[],
        mtp_num_hidden_layers=0,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {**config.to_dict(), "model_type": "qwen4_moe_text"},
                "vision_config": {"model_type": "qwen4_moe_vision"},
            }
        )
    )
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        language_model_only=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_num_seqs=1,
        max_num_batched_tokens=96,
        max_model_len=96,
        block_size=None,
        moe_backend="triton",
        gdn_prefill_backend="triton",
        additional_config={"qwen4_bf16_reference_experts": True},
    ) as runner:
        runner.apply_model(_record_expert_errors)
        runner.llm.generate(
            {"prompt_token_ids": list(range(2, 63))},
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
            ),
        )
        (errors,) = runner.apply_model(_expert_errors)
    assert errors == [(61, 0, 0.0), (1, 0, 0.0)]


@torch.inference_mode()
def test_bf16_projection_uses_device_row_count():
    from vllm.models.qwen4_exp.nvidia.reference_experts import _ExpertLinear

    gen = torch.Generator(device="cuda").manual_seed(17)
    inputs = torch.randn(67, 2048, device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16, generator=gen)
    project = _ExpertLinear(67, 2048, 1024)
    count = torch.zeros((), device="cuda", dtype=torch.int64)
    for n in (*range(68), 1, 0, 4):
        actual = project(inputs, weight, count.fill_(n))
        torch.testing.assert_close(
            actual[:n], F.linear(inputs[:n], weight), rtol=0, atol=0
        )
