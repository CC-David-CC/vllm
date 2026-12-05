# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One retained PCC still image and its vLLM and Transformers input formats."""

from pathlib import Path

import torch

from vllm.entrypoints.pcc.image import embedding_matrix
from vllm.entrypoints.pcc.image import image_feature as image_feature


def image_embeddings(path, image, hidden_size, max_rows):
    from context_time_travel.vision_embeddings import read_sve

    bound = read_sve(
        Path(path),
        expected_sha256=image["sha256"],
        expected_width=hidden_size,
        max_rows=max_rows,
    )
    return embedding_matrix(bound, image)


def hf_positions(prefix, image, config):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpModel

    class RotaryLayout:
        get_vision_position_ids = Qwen4ExpModel.get_vision_position_ids

    layout = RotaryLayout()
    layout.config = config
    merge = config.vision_config.spatial_merge_size
    h, w = image["height"], image["width"]
    ids = torch.tensor([prefix])
    modalities = torch.zeros_like(ids)
    start = image["offset"]
    modality = image.get("modality", "image")
    modalities[:, start : start + h * w] = {"image": 1, "video": 2}[modality]
    positions, _ = Qwen4ExpModel.get_rope_index(
        layout,
        ids,
        modalities,
        **{modality + "_grid_thw": torch.tensor([[1, h * merge, w * merge]])},
    )
    return positions
