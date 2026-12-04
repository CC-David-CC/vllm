# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 routed-expert arithmetic for comparison with eager PyTorch."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from cuda.bindings import runtime as cuda

from vllm.config import VllmConfig


def _cuda_result(result):
    status, *values = result
    if status != cuda.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA graph construction failed with {status}")
    return values


@contextmanager
def _when(graph, predicate):
    graph.begin_capture_to_if_node(predicate)
    try:
        yield
    finally:
        graph.end_capture_to_conditional_node()


class _ExpertLinear:
    """Select the unpadded cuBLAS matrix shape using an on-device row count."""

    def __init__(self, capacity: int, in_features: int, out_features: int):
        self.inputs = torch.zeros(
            capacity, in_features, device="cuda", dtype=torch.bfloat16
        )
        self.weight = self.inputs.new_zeros((out_features, in_features))
        self.output = self.inputs.new_zeros((capacity, out_features))
        self.count = torch.zeros((), device="cuda", dtype=torch.int64)
        self.lengths = torch.arange(capacity + 1, device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        self.stream = torch.cuda.Stream()
        # All child GEMMs share the cuBLAS workspace on this stream. Keep each
        # capture and its resources alive through the last replay of the parent.
        self.children: list[torch.cuda.CUDAGraph] = []
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._matmul(1)
            self._matmul(capacity)
            for length in range(1, capacity + 1):
                child = torch.cuda.CUDAGraph(keep_graph=True)
                child.capture_begin()
                self._matmul(length)
                child.capture_end()
                self.children.append(child)

        def select(low: int, high: int):
            if low == high:
                if low:
                    self._attach_child(self.children[low - 1])
                return
            middle = (low + high) // 2
            with _when(self.graph, at_most[middle]):
                select(low, middle)
            with _when(self.graph, above[middle]):
                select(middle + 1, high)

        with torch.cuda.graph(self.graph, stream=self.stream):
            at_most = self.count <= self.lengths
            above = self.count > self.lengths
            select(0, capacity)

    def _matmul(self, length):
        torch.mm(self.inputs[:length], self.weight.T, out=self.output[:length])

    @staticmethod
    def _attach_child(child):
        stream = torch.cuda.current_stream().cuda_stream
        _, _, owner, dependencies, _, count = _cuda_result(
            cuda.cudaStreamGetCaptureInfo(stream)
        )
        (node,) = _cuda_result(
            cuda.cudaGraphAddChildGraphNode(
                owner, dependencies, count, child.raw_cuda_graph()
            )
        )
        flags = cuda.cudaStreamUpdateCaptureDependenciesFlags
        _cuda_result(
            cuda.cudaStreamUpdateCaptureDependencies(
                stream, [node], None, 1, flags.cudaStreamSetCaptureDependencies
            )
        )

    def __call__(self, inputs, weight, count):
        self.inputs[: inputs.shape[0]].copy_(inputs)
        self.weight.copy_(weight)
        self.count.copy_(count.reshape(()))
        self.graph.replay()
        return self.output[: inputs.shape[0]]


class ReferenceExperts:
    """Run per-expert BF16 projections at the number of assigned token rows."""

    def __init__(self, config: VllmConfig):
        if (
            config.model_config.dtype != torch.bfloat16
            or config.model_config.hf_text_config.hidden_act != "silu"
            or config.quant_config is not None
            or config.kernel_config.moe_backend != "triton"
            or not config.model_config.enforce_eager
            or config.parallel_config.world_size != 1
            or config.parallel_config.data_parallel_size != 1
            or config.scheduler_config.max_num_seqs != 1
            or config.speculative_config is not None
            or config.lora_config is not None
            or config.parallel_config.enable_eplb
        ):
            raise ValueError(
                "Qwen4 BF16 reference experts require unquantized SiLU experts, the "
                "Triton MoE layout and one eager sequence on one GPU, with "
                "speculation, LoRA and expert load balancing disabled"
            )
        text = config.model_config.hf_text_config
        capacity = config.scheduler_config.max_num_batched_tokens
        hidden, width = text.hidden_size, text.moe_intermediate_size
        self.gate_up = _ExpertLinear(capacity, hidden, 2 * width)
        self.down = _ExpertLinear(capacity, width, hidden)

    def __call__(self, hidden, ids, weights, w13, w2):
        tokens, topk = ids.shape
        if tokens == 1:
            outputs = []
            for idx in ids[0].clamp_min(0).split(1):
                gate, up = F.linear(hidden, w13.index_select(0, idx)[0]).chunk(2, -1)
                outputs.append(F.linear(F.silu(gate) * up, w2.index_select(0, idx)[0]))
            routed = torch.stack(outputs, dim=1)
        else:
            flat = ids.T.reshape(-1)
            order = flat.argsort(stable=True)
            num_experts = w2.size(0)
            bounds = torch.searchsorted(
                flat[order], torch.arange(num_experts + 1, device=ids.device)
            )
            counts = bounds.diff()
            busiest = counts.argsort(descending=True)
            assignments = flat.numel()
            outputs = hidden.new_zeros((assignments + tokens, hidden.size(-1)))
            for rank in range(min(num_experts, assignments)):
                idx = busiest[rank : rank + 1]
                count = counts.index_select(0, idx)
                # Each preceding expert has at least this expert's count.
                limit = min(tokens, assignments // (rank + 1))
                row = torch.arange(limit, device=ids.device)
                start = bounds.index_select(0, idx)
                slots = order[(start + row).clamp_max(assignments - 1)]
                gate, up = self.gate_up(
                    hidden[slots % tokens], w13.index_select(0, idx)[0], count
                ).chunk(2, -1)
                result = self.down(F.silu(gate) * up, w2.index_select(0, idx)[0], count)
                outputs.index_copy_(
                    0, torch.where(row < count, slots, assignments + row), result
                )
            routed = (
                outputs[:assignments]
                .reshape(topk, tokens, hidden.size(-1))
                .transpose(0, 1)
            )

        weights = weights.to(hidden.dtype).masked_fill(ids < 0, 0)
        weighted = routed * weights.unsqueeze(-1)
        order = ids.argsort(-1)
        rows = torch.arange(tokens, device=ids.device)
        combined = torch.zeros_like(hidden)
        for slot in range(topk):
            combined = combined + weighted[rows, order[:, slot]]
        return combined
