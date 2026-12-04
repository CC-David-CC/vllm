# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One retained PCC still image and its vLLM and Transformers input formats."""

from pathlib import Path

import torch

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)


def image_feature(prefix, image, config):
    start, h, w = (image[k] for k in ("offset", "height", "width"))
    if any(type(x) is not int for x in (start, h, w)) or min(h, w) <= 0:
        raise ValueError("Invalid retained image geometry")
    stop = start + h * w
    if not 0 < start < stop < len(prefix) or (
        prefix[start - 1] != config.vision_start_token_id
        or prefix[stop] != config.vision_end_token_id
        or any(t != config.image_token_id for t in prefix[start:stop])
    ):
        raise ValueError("Image grid differs from the canonical placeholders")
    merge = config.vision_config.spatial_merge_size
    grid = MultiModalFieldElem(
        data=torch.tensor([1, h * merge, w * merge]),
        field=MultiModalBatchedField(keep_on_cpu=True),
    )
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(image_grid_thw=grid),
        modality="image",
        identifier=image["sha256"],
        mm_position=PlaceholderRange(offset=start, length=h * w),
    )


def image_embeddings(path, image, hidden_size, max_rows):
    from context_time_travel.vision_embeddings import read_sve

    bound = read_sve(
        Path(path),
        expected_sha256=image["sha256"],
        expected_width=hidden_size,
        max_rows=max_rows,
    )
    if (bound.grid_height, bound.grid_width) != (image["height"], image["width"]):
        raise ValueError("Retained image grid differs from its binding")
    return torch.frombuffer(bytearray(bound.data), dtype=torch.float32).reshape(
        bound.rows, bound.width
    )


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
    modalities[:, start : start + h * w] = 1
    positions, _ = Qwen4ExpModel.get_rope_index(
        layout,
        ids,
        modalities,
        image_grid_thw=torch.tensor([[1, h * merge, w * merge]]),
    )
    return positions
