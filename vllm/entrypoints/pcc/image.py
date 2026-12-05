# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retained PCC image bindings used by vLLM native requests."""

import torch

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)


def image_feature(prefix, image, config, *, two_frame_video=False):
    start, h, w = (image[k] for k in ("offset", "height", "width"))
    if any(type(x) is not int for x in (start, h, w)) or min(h, w) <= 0:
        raise ValueError("Invalid retained image geometry")
    stop = start + h * w
    if not 0 < start < stop < len(prefix):
        raise ValueError("Retained grid extends beyond its delimiters")
    modality = image.get("modality", "image")
    video = modality == "video"
    if modality != "image" and not (video and two_frame_video):
        raise ValueError("Unsupported retained media modality")
    pad = config.video_token_id if video else config.image_token_id
    if (
        prefix[start - 1] != config.vision_start_token_id
        or prefix[stop] != config.vision_end_token_id
        or any(t != pad for t in prefix[start:stop])
    ):
        raise ValueError("Image grid differs from the canonical placeholders")
    merge = config.vision_config.spatial_merge_size
    grid = MultiModalFieldElem(
        data=torch.tensor([1, h * merge, w * merge]),
        field=MultiModalBatchedField(keep_on_cpu=True),
    )
    position = PlaceholderRange(offset=start, length=h * w)
    if video:
        # vLLM locates each temporal patch by its opening delimiter. Only
        # the pad cells between delimiters receive projector embeddings.
        is_embed = torch.ones(h * w + 2, dtype=torch.bool)
        is_embed[0] = is_embed[-1] = False
        position = PlaceholderRange(
            offset=start - 1, length=len(is_embed), is_embed=is_embed
        )
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({modality + "_grid_thw": grid}),
        modality=modality,
        identifier=image["sha256"],
        mm_position=position,
    )


def embedding_matrix(bound, image):
    if (bound.grid_height, bound.grid_width) != (image["height"], image["width"]):
        raise ValueError("Retained image grid differs from its binding")
    return torch.frombuffer(bytearray(bound.data), dtype=torch.float32).reshape(
        bound.rows, bound.width
    )
