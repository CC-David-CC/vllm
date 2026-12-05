# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 eager arithmetic for full-logit and recurrent-state comparisons."""

from functools import partial
from typing import cast

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
)
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

from ..common.qsa_indexer import QSAIndexerMetadata
from .host_staged_embedding import Qwen4ExpPLEHostStagedEmbedding
from .hyperconnection import BlockOutput, GatedResidual, GatedSharedMoEOutput
from .model import Qwen4ExpDecoderLayer, Qwen4ExpSparseMoeBlock
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention, Qwen4ExpQSANvidiaMetadata
from .reference_experts import ExpertLinear, routed_experts
from .reference_mtp import VerificationGDN, VerificationPLE


def _capture_row(row, compute, pool, stream):
    inputs = torch.empty_like(row)
    inputs.copy_(row)
    compute(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        output = compute(inputs)
    return graph, inputs, output


class ReferenceResidual(GatedResidual):
    decode_graph: torch.cuda.CUDAGraph | None = None

    def mix(self, hidden_states):
        if self.use_combine and hidden_states.shape[0]:
            if self.decode_graph is None:
                self.decode_graph, self.decode_input, self.decode_output = _capture_row(
                    hidden_states[:1], self._mix, self.decode_pool, self.decode_stream
                )
            if hidden_states.shape[0] == 1:
                self.decode_input.copy_(hidden_states)
                self.decode_graph.replay()
                mixed, injection = self.decode_output
                return hidden_states, mixed.clone(), injection.clone()
        mixed, injection = self._mix(hidden_states)
        return hidden_states, mixed, injection

    def _mix(self, hidden_states):
        normalized = self.hc_norm(hidden_states)
        if self.use_combine:
            down, inject, _ = self.input_mix_weight_down_block_inject.weight.split(
                (self.hc_lowrank, self.hc_count, self.pad_size)
            )
            injection = 2 * (F.linear(normalized, inject) / self.hc_count).sigmoid()
        else:
            down = self.input_mix_weight_down.weight
            injection = None
        lowrank = F.silu(F.linear(normalized, down) / self.hc_count)
        gate = self.input_mix_weight_up(lowrank).sigmoid()
        branches = (gate * normalized).unflatten(-1, (self.hc_count, self.hidden_size))
        return branches.mean(-2), injection

    def combine(self, hidden_states, block_output: BlockOutput, injection):
        if isinstance(block_output, GatedSharedMoEOutput):
            block_output = block_output.routed + (
                block_output.shared_gate.sigmoid() * block_output.shared
            )
        branches = hidden_states.unflatten(-1, (self.hc_count, self.hidden_size))
        update = block_output.unsqueeze(-2)
        if injection is not None:
            update = update * injection.unsqueeze(-1)
        return (branches + update).flatten(-2)

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        return self.mix(self.combine(hidden_states, prev_block_output, prev_injection))


class ReferenceMoE(Qwen4ExpSparseMoeBlock):
    decode_graph: torch.cuda.CUDAGraph | None = None
    config_norm_topk: bool

    def forward(self, hidden_states, already_sequence_parallel=False):
        if self.decode_graph is None and hidden_states.shape[0]:
            # Capture during the runner's memory profile, before it sizes the KV pool.
            self.decode_graph, self.decode_input, self.decode_output = _capture_row(
                hidden_states[:1],
                self._compute,
                self.decode_pool,
                self.projections[0].stream,
            )
        if hidden_states.shape[0] == 1:
            assert self.decode_graph is not None
            self.decode_input.copy_(hidden_states)
            self.decode_graph.replay()
            return self.decode_output.clone()
        return self._compute(hidden_states)

    def _compute(self, hidden_states):
        experts = self.experts.routed_experts
        scores = F.linear(hidden_states, self.gate.weight)
        weights, ids = (
            scores.float()
            .softmax(-1)
            .topk(self.experts.moe_config.experts_per_token, dim=-1)
        )
        if self.config_norm_topk:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = weights.to(scores.dtype)

        output = routed_experts(hidden_states, ids, weights, experts, self.projections)
        shared = self.shared_expert
        assert shared is not None
        gate_weight, up_weight = shared.gate_up_proj.weight.chunk(2)
        shared_input = F.silu(F.linear(hidden_states, gate_weight)) * F.linear(
            hidden_states, up_weight
        )
        shared_output = F.linear(shared_input, shared.down_proj.weight)
        return (
            output + self.shared_expert_gate(hidden_states)[0].sigmoid() * shared_output
        )

    def __init__(self, vllm_config: VllmConfig, prefix: str = "", reduce_results=True):
        super().__init__(vllm_config, prefix=prefix, reduce_results=reduce_results)
        self.config_norm_topk = vllm_config.model_config.hf_text_config.norm_topk_prob


def _conv_history(pool, slot, width, has_initial, metadata):
    if isinstance(metadata, (VerificationGDN, VerificationPLE)):
        if metadata.window_offset is not None:
            indices = torch.arange(width, device=slot.device) + metadata.window_offset
            return pool.index_select(0, slot).index_select(-1, indices)
        start = metadata.row - 1
    else:
        start = 0
    state = pool[..., start : start + width].index_select(0, slot)
    if has_initial is not None:
        state = torch.where(has_initial.reshape(1, 1, 1), state, 0)
    return state


def _save_conv_history(pool, slot, history, metadata):
    width = history.size(-1)
    if isinstance(metadata, (VerificationGDN, VerificationPLE)) and metadata.row:
        # Earlier candidates must stay available if the next draft is rejected.
        end = width + metadata.row
        pool[..., end - 1 : end].index_copy_(0, slot, history[..., -1:])
    else:
        pool[..., :width].index_copy_(0, slot, history)


def _chunk_gdn(query, key, value, decay, beta, state):
    # The triangular system includes the contributions of prior keys in each chunk.
    count, heads, _ = value.shape
    chunk_size = 64
    pad = (-count) % chunk_size

    def normalize(tensor):
        tensor = tensor.repeat_interleave(heads // tensor.shape[1], dim=1)
        tensor = tensor.transpose(0, 1).contiguous()
        return tensor * (tensor.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

    def chunks(tensor):
        padded = F.pad(tensor, (0, 0, 0, pad))
        return padded.reshape(heads, -1, chunk_size, tensor.shape[-1])

    query = normalize(query) * query.shape[-1] ** -0.5
    key = normalize(key)
    value = value.transpose(0, 1).contiguous()
    beta = beta.T.contiguous().unsqueeze(-1)
    weighted_key, weighted_value = chunks(key * beta), chunks(value * beta)
    query, key = chunks(query), chunks(key)
    log_decay = (
        F.pad(decay.T.contiguous(), (0, pad)).reshape(heads, -1, chunk_size).cumsum(-1)
    )
    causal = torch.ones(
        chunk_size, chunk_size, device=key.device, dtype=torch.bool
    ).triu(1)
    factors = (
        (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2))
        .masked_fill(causal, -torch.inf)
        .exp()
    )
    lower = (weighted_key @ key.transpose(-1, -2)) * factors
    intra = (query @ key.transpose(-1, -2)) * factors
    solved = torch.linalg.solve_triangular(
        lower, weighted_value, upper=False, unitriangular=True
    )
    carry_key = torch.linalg.solve_triangular(
        lower,
        weighted_key * log_decay.exp().unsqueeze(-1),
        upper=False,
        unitriangular=True,
    )
    previous = state.transpose(-1, -2).contiguous()
    outputs = []
    for i in range(log_decay.shape[1]):
        end = log_decay[:, i, -1]
        updates = solved[:, i] - carry_key[:, i] @ previous
        decayed_query = query[:, i] * log_decay[:, i].exp().unsqueeze(-1)
        outputs.append(decayed_query @ previous + intra[:, i] @ updates)
        carry = key[:, i] * (end[:, None] - log_decay[:, i]).exp().unsqueeze(-1)
        previous = (
            previous * end.exp()[:, None, None] + carry.transpose(-1, -2) @ updates
        )
    return torch.cat(outputs, dim=1)[:, :count].transpose(0, 1), previous.transpose(
        -1, -2
    )


class ReferenceGDN(QwenGatedDeltaNetAttention):
    def __init__(self, config, vllm_config, *args, **kwargs):
        super().__init__(config, vllm_config, *args, **kwargs)
        self.sum_recurrence = vllm_config.additional_config.get(
            "qwen4_reference_gdn_sum", False
        )

    def forward(self, hidden_states):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return super().forward(hidden_states)
        meta = metadata[self.prefix]
        assert isinstance(meta, GDNAttentionMetadata)
        assert meta.non_spec_state_indices_tensor is not None
        slot = meta.non_spec_state_indices_tensor.reshape(-1)[:1].long()
        conv_pool, recurrent_pool = self.kv_cache
        if not is_conv_state_dim_first():
            conv_pool = conv_pool.transpose(-1, -2)
        conv_slot = meta.conv_slot if isinstance(meta, VerificationGDN) else slot
        read_slot = meta.read_slot if isinstance(meta, VerificationGDN) else slot
        history = _conv_history(
            conv_pool,
            conv_slot,
            self.conv_kernel_size - 1,
            meta.has_initial_state,
            meta,
        )
        state = recurrent_pool.index_select(0, read_slot)[0].float()
        if meta.has_initial_state is not None:
            state = torch.where(meta.has_initial_state[:1], state, 0)
        mixed_weight, z_weight = self.in_proj_qkvz.weight.split(
            (2 * self.key_dim + self.value_dim, self.value_dim)
        )
        beta_weight, decay_weight = self.in_proj_ba.weight.chunk(2)
        mixed = F.linear(hidden_states, mixed_weight)
        z = F.linear(hidden_states, z_weight)
        beta = F.linear(hidden_states, beta_weight).sigmoid().float()
        decay = -self.A_log.float().exp() * F.softplus(
            F.linear(hidden_states, decay_weight).float() + self.dt_bias
        )
        count = mixed.shape[0]
        buffered = torch.cat((history, mixed.T.unsqueeze(0)), dim=-1)
        conv = F.conv1d(
            buffered, self.conv1d.weight, self.conv1d.bias, groups=mixed.shape[1]
        )
        _save_conv_history(
            conv_pool, conv_slot, buffered[:, :, -history.shape[-1] :], meta
        )
        query, key, value = (
            F.silu(conv[:, :, -count:])
            .transpose(1, 2)[0]
            .split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        )
        query = query.reshape(count, self.num_k_heads, self.head_k_dim).float()
        key = key.reshape_as(query).float()
        value = value.reshape(count, self.num_v_heads, self.head_v_dim).float()
        if meta.num_prefills:
            output, state = _chunk_gdn(query, key, value, decay, beta, state)
        else:

            def normalized(tensor):
                tensor = (
                    tensor[0]
                    * (tensor[0].square().sum(-1, keepdim=True) + 1e-6).rsqrt()
                )
                return tensor.repeat_interleave(
                    self.num_v_heads // self.num_k_heads, dim=0
                )

            key = normalized(key)
            query = normalized(query) * self.head_k_dim**-0.5
            if self.sum_recurrence:
                # Match the independent decoder's [key, value] reduction order.
                state = (
                    state.transpose(-1, -2).contiguous() * decay[0].exp()[:, None, None]
                )
                prediction = (state * key.unsqueeze(-1)).sum(dim=-2)
                update = (value[0] - prediction) * beta[0, :, None]
                state = state + key.unsqueeze(-1) * update.unsqueeze(-2)
                output = (state * query.unsqueeze(-1)).sum(dim=-2).unsqueeze(0)
                state = state.transpose(-1, -2)
            else:
                state = state * decay[0].exp()[:, None, None]
                prediction = torch.bmm(state, key.unsqueeze(-1)).squeeze(-1)
                update = (value[0] - prediction) * beta[0, :, None]
                state = state + update.unsqueeze(-1) * key[:, None, :]
                output = torch.bmm(state, query.unsqueeze(-1)).squeeze(-1).unsqueeze(0)
        recurrent_pool.index_copy_(0, slot, state.unsqueeze(0).to(recurrent_pool.dtype))
        output = output.to(hidden_states.dtype).float()
        output = (
            output * (output.square().mean(-1, keepdim=True) + self.norm.eps).rsqrt()
        )
        gated = (output.to(hidden_states.dtype) * self.norm.weight) * z.reshape_as(
            output
        ).float().sigmoid()
        return F.linear(
            gated.to(hidden_states.dtype).flatten(1).contiguous(), self.out_proj.weight
        )


class ReferencePLE(Qwen4ExpPLELayer):
    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return super().forward(
                hidden_states, input_ids, query_start_loc, ngram_context
            )
        meta = metadata[self.prefix]
        assert isinstance(meta, PleShortConvAttentionMetadata)
        staged = self.ple_embedding.ngram_embedding
        if isinstance(meta, VerificationPLE) and isinstance(
            staged, Qwen4ExpPLEHostStagedEmbedding
        ):
            embeddings = staged.staged_rows(meta.row + 1)[meta.row :]
        else:
            embeddings = self.ple_embedding(
                hidden_states, input_ids.reshape(-1), query_start_loc, ngram_context
            )
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
        key_weight, value_weight = self.kv_proj.weight.split(self.kv_proj.output_sizes)
        value = F.linear(embeddings, value_weight)
        width = value.shape[-1]
        key = self.norm_key(F.linear(embeddings, key_weight)).unflatten(-1, (-1, width))
        query = self.norm_query(hidden_states).unflatten(-1, (-1, width))
        gate = (key * query).sum(-1, keepdim=True) / width**0.5
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (gate.sigmoid() * value[:, None, :]).flatten(-2)
        x = self.norm_conv(gated).T.unsqueeze(0)
        pool = self.kv_cache[0]
        if not is_conv_state_dim_first():
            pool = pool.transpose(-1, -2)
        assert meta.state_indices_tensor is not None
        slot = meta.state_indices_tensor.reshape(-1)[:1].long()
        history = _conv_history(
            pool,
            slot,
            self.conv_state_len,
            meta.has_initial_states_p
            if meta.num_prefills
            else meta.has_initial_states_d,
            meta,
        )
        buffered = torch.cat((history, x), -1)
        _save_conv_history(pool, slot, buffered[:, :, -self.conv_state_len :], meta)
        filtered = F.conv1d(
            buffered,
            self.conv1d.weight,
            dilation=self.short_conv_dilation,
            groups=x.shape[1],
        )
        return hidden_states + (gated + F.silu(filtered)[0].T)


def _rotary_factors(embedding, positions, dtype):
    cos, sin = embedding.cos_sin_cache[positions.long()].to(dtype).chunk(2, dim=-1)
    if positions.ndim == 2:
        cos = apply_interleaved_rope(cos, embedding.mrope_section)
        sin = apply_interleaved_rope(sin, embedding.mrope_section)
    return cos.repeat(1, 2)[:, None, :], sin.repeat(1, 2)[:, None, :]


def _rotate(tensor, cos, sin):
    width = cos.size(-1)
    rotary, passthrough = tensor.split((width, tensor.size(-1) - width), -1)
    left, right = rotary.chunk(2, -1)
    return torch.cat(
        (rotary * cos + torch.cat((-right, left), -1) * sin, passthrough), -1
    )


def _indexer_rope(embedding, positions, tensor):
    return _rotate(tensor, *_rotary_factors(embedding, positions, tensor.dtype))


def _expand_nvfp4_kv(rows, head_dim, dtype, unit_scale):
    packed = rows.reshape(-1, head_dim // 2 + head_dim // 16)
    codes, scales = packed.split((head_dim // 2, head_dim // 16), dim=-1)
    expanded = dequantize_to_dtype(
        codes.contiguous(), scales, unit_scale, dtype, swizzle=False
    )
    return expanded.reshape(*rows.shape[:-1], 2 * head_dim)


class ReferenceQSA(Qwen4ExpQSAAttention):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_fused_qsa_prepare = False
        self.grouped_qsa = kwargs["vllm_config"].additional_config.get(
            "qwen4_reference_grouped_qsa", False
        )
        if self.impl.is_nvfp4:
            self.register_buffer(
                "kv_unit_scale", torch.ones(1, dtype=torch.float32), persistent=False
            )
        mm = kwargs["vllm_config"].model_config.multimodal_config
        self.multimodal_positions = mm is not None and not mm.language_model_only
        self.indexer.apply_rope = _indexer_rope

    def forward(self, positions, hidden_states):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return super().forward(positions, hidden_states)
        main = metadata[self.layer_name]
        assert isinstance(main, Qwen4ExpQSANvidiaMetadata)
        size = hidden_states.size(0)
        indexer_meta = cast(
            QSAIndexerMetadata, metadata[self.indexer.raw_key_cache.prefix]
        )
        pos = indexer_meta.logical_positions[:size]
        parts = [2 * self.q_size, self.kv_size, self.kv_size]
        if self.fuse_indexer_projection:
            parts.append(self.index_qk_size)
        wq, wk, wv, *index_weight = self.qkv_proj.weight.split(parts)
        wi = index_weight[0] if index_weight else self.indexer.index_qk_proj.weight
        projected = F.linear(hidden_states, wi)
        query, gate = (
            F.linear(hidden_states, wq)
            .reshape(size, self.num_heads, 2 * self.head_dim)
            .chunk(2, dim=-1)
        )
        key = F.linear(hidden_states, wk).reshape(
            size, self.num_kv_heads, self.head_dim
        )
        value = F.linear(hidden_states, wv).reshape_as(key)
        rope_pos = positions if self.multimodal_positions else pos
        cos, sin = _rotary_factors(self.rotary_emb, rope_pos, query.dtype)

        def prepare(tensor, norm):
            x = tensor.float()
            x = x * (x.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
            x = (x * (1 + norm.weight.float())).to(tensor.dtype)
            return _rotate(x, cos, sin)

        query, key = prepare(query, self.q_norm), prepare(key, self.k_norm)
        selected, _ = self.indexer(
            projected, positions, self.topk_indices_buffer[:size], attn=self
        )
        self.impl.do_kv_cache_update(
            self,
            key.contiguous(),
            value.contiguous(),
            self.kv_cache,
            main.slot_mapping[:size],
        )

        end = main.max_seq_len
        pages = self.kv_cache.transpose(1, 2)
        offsets = torch.arange(end, device=query.device)
        page_ids = main.block_table[0, offsets // pages.size(1)].long()
        valid = offsets <= pos[-1]
        page_ids = torch.where(valid, page_ids, 0)
        if self.grouped_qsa:
            output = self._grouped_page_attention(
                query, pages, page_ids, offsets, valid, pos, selected
            )
            return F.linear((output * gate.sigmoid()).flatten(1), self.o_proj.weight)
        rows = pages[page_ids, offsets % pages.size(1)]
        rows = torch.where(valid[:, None, None], rows, 0)
        if self.impl.is_nvfp4:
            rows = _expand_nvfp4_kv(
                rows, self.head_dim, query.dtype, self.kv_unit_scale
            )
        keys, values = rows.split(self.head_dim, -1)
        repeat = self.num_heads // self.num_kv_heads
        keys = keys.transpose(0, 1).repeat_interleave(repeat, 0)
        values = values.transpose(0, 1).repeat_interleave(repeat, 0)
        output = self._page_attention(query, keys, values, offsets, pos, selected)
        return F.linear((output * gate.sigmoid()).flatten(1), self.o_proj.weight)

    def _grouped_page_attention(
        self, query, pages, page_ids, offsets, valid, pos, selected
    ):
        end = offsets.numel()
        repeat = self.num_heads // self.num_kv_heads
        # One expanded physical KV head is shared by all of its query heads.
        rows = query.new_empty((end, 2 * self.head_dim))
        output = torch.empty_like(query)
        slots = offsets % pages.size(1)
        for head in range(self.num_kv_heads):
            for start in range(0, end, 16384):
                portion = slice(start, start + 16384)
                block = pages[page_ids[portion], slots[portion], head]
                block = torch.where(valid[portion, None], block, 0)
                if self.impl.is_nvfp4:
                    block = _expand_nvfp4_kv(
                        block, self.head_dim, query.dtype, self.kv_unit_scale
                    )
                rows[portion].copy_(block)
            keys, values = rows.split(self.head_dim, dim=-1)
            heads = slice(head * repeat, (head + 1) * repeat)
            output[:, heads] = self._page_attention(
                query[:, heads],
                keys.expand(repeat, -1, -1),
                values.expand(repeat, -1, -1),
                offsets,
                pos,
                selected,
            )
        return output

    def _page_attention(self, query, keys, values, offsets, pos, selected):
        end = offsets.numel()
        size = query.size(0)
        group = self.indexer.compress_ratio
        # Bound the temporary dense attention scores for large prefill chunks.
        query_chunk = max(1, (1 << 27) // (end * self.num_heads))
        if self.grouped_qsa:
            # Small final GEMMs can change BF16 logits. Balance the bounded slices.
            query_chunk = cdiv(size, cdiv(size, query_chunk))
        outputs = []
        for start in range(0, size, query_chunk):
            chunk = slice(start, start + query_chunk)
            causal = offsets[None, :] <= pos[chunk, None]
            if end > group * self.indexer.block_topk:
                complete = (pos[chunk] + 1) // group
                groups = (end + group - 1) // group
                allowed = torch.zeros(
                    (complete.size(0), groups + 1),
                    device=query.device,
                    dtype=torch.bool,
                )
                blocks = selected[chunk].long()
                allowed.scatter_(
                    1,
                    torch.where(
                        (blocks >= 0) & (blocks < complete[:, None]), blocks, groups
                    ),
                    True,
                )
                causal &= allowed[:, offsets // group] | (
                    offsets[None, :] >= complete[:, None] * group
                )
            scores = (
                query[chunk].transpose(0, 1) @ keys.transpose(-1, -2)
            ) * self.head_dim**-0.5
            scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
            outputs.append((probs @ values).transpose(0, 1))
        return torch.cat(outputs, dim=0).contiguous()


class ReferenceDecoderLayer(Qwen4ExpDecoderLayer):
    ple_cls = ReferencePLE
    gdn_cls = ReferenceGDN
    qsa_cls = ReferenceQSA
    moe_cls = ReferenceMoE
    residual_cls = ReferenceResidual

    def __init__(self, vllm_config, *, projections, decode_pool, **kwargs):
        super().__init__(vllm_config, **kwargs)
        self.mlp.projections = projections
        self.mlp.decode_pool = decode_pool
        for residual in (self.attn_hyper_connection, self.mlp_hyper_connection):
            residual.decode_pool = decode_pool
            residual.decode_stream = projections[0].stream

    @classmethod
    def factory(cls, config):
        cls.validate_config(config)
        text = config.model_config.hf_text_config
        capacity = config.scheduler_config.max_num_batched_tokens
        fp8 = config.quant_config is not None
        dtype = torch.float32 if fp8 else torch.bfloat16
        width = text.moe_intermediate_size
        projections = (
            ExpertLinear(
                capacity, text.hidden_size, width if fp8 else 2 * width, dtype
            ),
            ExpertLinear(capacity, width, text.hidden_size, dtype),
        )
        return partial(
            cls, projections=projections, decode_pool=torch.cuda.graph_pool_handle()
        )

    @staticmethod
    def validate_config(config: VllmConfig) -> None:
        if (
            config.model_config.dtype != torch.bfloat16
            or config.cache_config.cache_dtype not in ("auto", "nvfp4")
            or config.attention_config.indexer_kv_dtype not in ("auto", "fp8")
        ):
            raise ValueError(
                "Qwen4 reference arithmetic requires BF16 activations, "
                "BF16 or NVFP4 attention KV and a BF16 or E4M3 indexer"
            )
        quant = config.quant_config
        if quant is not None:
            from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

            if (
                not isinstance(quant, Fp8Config)
                or quant.weight_block_size != [128, 128]
                or quant.activation_scheme != "dynamic"
                or is_deep_gemm_e8m0_used()
            ):
                raise ValueError(
                    "Qwen4 reference FP8 requires 128-by-128 weight blocks "
                    "and dynamic FP32 activation scales"
                )
        if (
            config.parallel_config.world_size != 1
            or config.parallel_config.data_parallel_size != 1
            or config.scheduler_config.max_num_seqs != 1
            or not config.model_config.enforce_eager
        ):
            raise ValueError(
                "Qwen4 reference arithmetic requires one eager sequence on a single GPU"
            )
        if (
            config.cache_config.enable_prefix_caching
            or config.cache_config.enable_extensible_kv_cache
        ):
            raise ValueError("Qwen4 reference arithmetic requires prefix caching off")
        if config.lora_config is not None and (
            config.lora_config.target_modules != ["lm_head"]
            or config.quant_config is not None
            or config.speculative_config is not None
        ):
            raise ValueError(
                "Reference LoRA requires a BF16 output-head adapter with MTP off"
            )
        if (
            config.kernel_config.moe_backend != "triton"
            or config.kernel_config.sparse_indexer_topk_backend != "torch"
            or torch.get_float32_matmul_precision() != "highest"
        ):
            raise ValueError(
                "Qwen4 reference arithmetic requires Triton expert layout, Torch top-k "
                "and highest FP32 matmul precision"
            )
        mm_config = config.model_config.multimodal_config
        spec = config.speculative_config
        if spec is not None and spec.num_speculative_tokens > 3:
            raise ValueError(
                "Qwen4 reference MTP supports draft depths one through three"
            )
        if spec is not None and (
            spec.method != "mtp"
            or config.scheduler_config.async_scheduling
            or (mm_config is not None and not mm_config.language_model_only)
        ):
            raise ValueError(
                "Qwen4 reference MTP requires text-only native MTP "
                "with synchronous scheduling"
            )
        if mm_config is not None and not mm_config.language_model_only:
            text = config.model_config.hf_text_config
            if not text.rope_parameters.get("mrope_interleaved"):
                raise ValueError(
                    "Qwen4 multimodal reference requires interleaved M-RoPE"
                )
