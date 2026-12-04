# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import torch
from torch_reference import indexer_mask, nvfp4_cache_values
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from vllm.utils.torch_utils import set_default_torch_dtype


def test_nvfp4_cache_midpoint_ties_choose_even_with_one_scale_per_group():
    points = torch.tensor(
        [
            -6,
            -5,
            -3.5,
            -2.5,
            -1.75,
            -1.25,
            -0.75,
            -0.25,
            0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5,
        ],
        dtype=torch.bfloat16,
    )
    rounded = points.new_tensor(
        [-6, -4, -4, -2, -2, -1, -1, -0.0, 0, 0, 1, 1, 2, 2, 4, 4]
    )
    torch.testing.assert_close(
        nvfp4_cache_values(torch.cat((points, 2 * points))),
        torch.cat((rounded, 2 * rounded)),
        atol=0,
        rtol=0,
    )


def test_e4m3_indexer_matches_transformers_compressed_key_rounding():
    config = Qwen4ExpTextConfig(
        hidden_size=16,
        head_dim=16,
        num_attention_heads=1,
        num_key_value_heads=1,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=2,
        rms_norm_eps=1e-6,
    )
    with (
        torch.inference_mode(),
        torch.random.fork_rng(devices=[]),
        set_default_torch_dtype(torch.bfloat16),
    ):
        torch.manual_seed(2)
        indexer = hf.Qwen4ExpTextQSAIndexer(config, 0)
        hidden = torch.randn(1, 16, 16)
        angles = torch.randn(1, 16, 8).repeat(1, 1, 2)
        positions = (angles.cos(), angles.sin())
        mask = torch.zeros(1, 1, 16, 16)
        mask.masked_fill_(
            torch.ones(16, 16, dtype=torch.bool).triu(1), torch.finfo(hidden.dtype).min
        )
        dtype = torch.float8_e4m3fn
        actual = indexer_mask(indexer, hidden, positions, mask, None, dtype=dtype)
        rotate = hf.apply_rotary_pos_emb

        def rotate_and_store(*args, **kwargs):
            return rotate(*args, **kwargs).to(dtype).float()

        with patch.object(hf, "apply_rotary_pos_emb", rotate_and_store):
            expected = indexer(hidden, positions, mask, None)
        assert torch.equal(actual, expected)
