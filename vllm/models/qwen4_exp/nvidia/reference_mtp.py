# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify one native MTP window with the reference target's single-row shapes."""

from dataclasses import dataclass, fields, replace

import torch

from vllm.forward_context import get_forward_context, override_forward_context
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

from ..common.qsa_indexer import QSAIndexerMetadata
from .model import Qwen4ExpModel
from .qsa import Qwen4ExpQSANvidiaMetadata


@dataclass(kw_only=True)
class VerificationGDN(GDNAttentionMetadata):
    read_slot: torch.Tensor
    conv_slot: torch.Tensor
    row: int
    window_offset: torch.Tensor | None


@dataclass(kw_only=True)
class VerificationPLE(PleShortConvAttentionMetadata):
    row: int
    window_offset: torch.Tensor | None


def _row_metadata(metadata, index, count, query_start):
    row = slice(index, index + 1)
    if isinstance(metadata, (GDNAttentionMetadata, PleShortConvAttentionMetadata)):
        if not metadata.num_spec_decodes:
            return metadata
        assert metadata.spec_state_indices_tensor is not None
        assert metadata.num_accepted_tokens is not None
        # Native Mamba counts the correction/bonus token in the accepted length.
        offset = (metadata.num_accepted_tokens[:1].long() - 1).clamp_min(0)
        values = {
            field.name: getattr(metadata, field.name) for field in fields(metadata)
        }
        values.update(
            row=index, window_offset=offset if index == 0 else None, num_prefills=0
        )
        if isinstance(metadata, GDNAttentionMetadata):
            slots = metadata.spec_state_indices_tensor[0].long()
            source = (
                slots.index_select(0, offset)
                if index == 0
                else slots[index - 1 : index]
            )
            values.update(
                non_spec_state_indices_tensor=slots[row], has_initial_state=None
            )
            return VerificationGDN(**values, read_slot=source, conv_slot=slots[:1])
        values.update(
            state_indices_tensor=metadata.spec_state_indices_tensor[:1],
            has_initial_states_d=None,
        )
        return VerificationPLE(**values)

    if isinstance(metadata, QSAIndexerMetadata):
        return replace(
            metadata,
            slot_mapping=metadata.slot_mapping[row],
            token_to_req=metadata.token_to_req[row],
            logical_positions=metadata.logical_positions[row],
            visible_blocks=metadata.visible_blocks[row],
            common_slot_mapping=metadata.common_slot_mapping[row],
            seq_lens=metadata.logical_positions[row] + 1,
            query_start_loc=query_start,
            num_actual_tokens=1,
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=0,
            num_prefill_tokens=0,
            max_query_len=1,
            decode_query_len=1,
            max_seq_len=max(1, metadata.max_seq_len - count + index + 1),
        )
    if isinstance(metadata, Qwen4ExpQSANvidiaMetadata):
        remaining = count - index - 1
        return replace(
            metadata,
            slot_mapping=metadata.slot_mapping[row],
            max_seq_len=max(1, metadata.max_seq_len - remaining),
            num_actual_tokens=1,
            max_query_len=1,
            num_decode_tokens=1,
            num_decodes=1,
            seq_lens=None
            if metadata.seq_lens is None
            else metadata.seq_lens - remaining,
        )
    return metadata


class ReferenceMTPModel(Qwen4ExpModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._gdn_name = next(
            layer.linear_attn.prefix
            for layer in self.layers
            if hasattr(layer, "linear_attn")
        )

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        query_start_loc=None,
        ngram_context=None,
        deepstack_input_embeds=None,
    ):
        context = get_forward_context()
        metadata = context.attn_metadata
        gdn = metadata.get(self._gdn_name) if isinstance(metadata, dict) else None
        if not isinstance(gdn, GDNAttentionMetadata) or not gdn.num_spec_decodes:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
        if (
            gdn.num_spec_decodes != 1
            or gdn.num_prefills
            or gdn.num_decodes
            or intermediate_tensors is not None
            or deepstack_input_embeds is not None
        ):
            raise ValueError("Reference MTP requires one text verification window")
        assert input_ids is not None and query_start_loc is not None
        assert ngram_context is not None and self._mtp_hidden_buffer is not None
        assert isinstance(metadata, dict) and isinstance(context.slot_mapping, dict)
        count = positions.size(-1)
        query_start = torch.arange(
            2, device=positions.device, dtype=query_start_loc.dtype
        )
        input_history = torch.cat((ngram_context[:1], input_ids.reshape(1, -1)), dim=1)
        outputs = []
        draft_hidden = []
        for index in range(count):
            by_group = {}
            per_layer = {}
            for name, value in metadata.items():
                key = id(value)
                if key not in by_group:
                    by_group[key] = _row_metadata(value, index, count, query_start)
                per_layer[name] = by_group[key]
            row = slice(index, index + 1)
            slot_mapping = {
                name: slots[row] for name, slots in context.slot_mapping.items()
            }
            with override_forward_context(
                replace(context, attn_metadata=per_layer, slot_mapping=slot_mapping)
            ):
                outputs.append(
                    super().forward(
                        input_ids[row],
                        positions[..., row],
                        None,
                        None if inputs_embeds is None else inputs_embeds[row],
                        query_start,
                        input_history[:, index : index + ngram_context.size(1)],
                    )
                )
                draft_hidden.append(self._mtp_hidden_buffer[:1].clone())
        self._mtp_hidden_buffer[:count].copy_(torch.cat(draft_hidden))
        return torch.cat(outputs)
