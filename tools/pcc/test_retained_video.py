# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from image_probe import hf_positions

from vllm.entrypoints.pcc.image import image_feature
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration


def test_video_positions_and_embedding_mask():
    config = SimpleNamespace(
        vision_start_token_id=1,
        vision_end_token_id=2,
        image_token_id=3,
        video_token_id=4,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    # Text on both sides of a rectangular grid exposes the post-grid cursor.
    ids = [7, 8, 1] + [4] * 6 + [2, 9, 10]
    desc = dict(offset=3, height=2, width=3, sha256="a" * 64, modality="video")
    with pytest.raises(ValueError):
        image_feature(ids, desc, config)
    with pytest.raises(ValueError):
        image_feature(ids, {**desc, "modality": "image"}, config, two_frame_video=True)
    feature = image_feature(ids, desc, config, two_frame_video=True)
    pos = feature.mm_position
    assert (pos.offset, pos.length, pos.get_num_embeds()) == (2, 8, 6)
    assert pos.is_embed.tolist() == [False] + [True] * 6 + [False]
    assert feature.data["video_grid_thw"].data.tolist() == [1, 4, 6]
    positions, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        ids, [feature], config
    )
    assert positions.tolist() == hf_positions(ids, desc, config)[:, 0].tolist()
    still_ids = [
        config.image_token_id if t == config.video_token_id else t for t in ids
    ]
    still_desc = {k: v for k, v in desc.items() if k != "modality"}
    still = image_feature(still_ids, still_desc, config, two_frame_video=True)
    assert (still.modality, still.mm_position.offset, still.mm_position.length) == (
        "image",
        3,
        6,
    )
    assert still.mm_position.is_embed is None
    assert (
        hf_positions(still_ids, still_desc, config)[:, 0].tolist() == positions.tolist()
    )
