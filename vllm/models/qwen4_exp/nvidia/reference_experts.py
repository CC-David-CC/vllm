# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-shape expert projections for the eager Qwen4 reference profile."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from cuda.bindings import runtime as cuda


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


class ExpertLinear:
    """Select the unpadded cuBLAS matrix shape using an on-device row count."""

    def __init__(self, capacity: int, in_features: int, out_features: int, dtype):
        self.inputs = torch.zeros(capacity, in_features, device="cuda", dtype=dtype)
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


def _block_activation(values, min_amax):
    tiles = values.float().unflatten(-1, (-1, 128))
    scales = tiles.abs().amax(-1, keepdim=True).clamp_min(min_amax) / 448
    quantized = (tiles / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (quantized.float() * scales).flatten(-2)


def _expert_weight(weights, scales, expert_id):
    # index_select keeps the expert ID on device.
    weight = weights.index_select(0, expert_id)[0]
    if scales is None:
        return weight
    scale = scales.index_select(0, expert_id)[0]
    rows, cols = weight.shape
    tiles = weight.float().reshape(rows // 128, 128, cols // 128, 128)
    return (tiles * scale[:, None, :, None]).reshape(rows, cols)


def routed_experts(hidden_states, ids, routing, experts, projections):
    tokens, topk = ids.shape
    fp8 = experts.w13_weight.dtype == torch.float8_e4m3fn
    gate_up_scales = experts.w13_weight_scale_inv if fp8 else None
    down_scales = experts.w2_weight_scale_inv if fp8 else None
    inputs = _block_activation(hidden_states, 1e-10) if fp8 else hidden_states

    def expert(inputs, expert_id, count=None):
        gate_up = _expert_weight(experts.w13_weight, gate_up_scales, expert_id)
        down = _expert_weight(experts.w2_weight, down_scales, expert_id)

        def project(values, weight, projection):
            if count is None:
                return F.linear(values, weight)
            return projection(values, weight, count)

        if fp8:
            gate_weight, up_weight = gate_up.chunk(2)
            # Each replay reuses its output. Materialize each BF16 projection.
            gate = project(inputs, gate_weight, projections[0]).bfloat16().float()
            up = project(inputs, up_weight, projections[0]).bfloat16().float()
            active = _block_activation(F.silu(gate) * up, 1 / 512)
        else:
            gate, up = project(inputs, gate_up, projections[0]).chunk(2, -1)
            active = F.silu(gate) * up
        return project(active, down, projections[1])

    if tokens == 1:
        routed = torch.stack([expert(inputs, idx) for idx in ids[0].split(1)], dim=1)
    else:
        # Preserve the per-expert token order of each checkpoint's reference.
        flat = ids.reshape(-1) if fp8 else ids.T.reshape(-1)
        order = flat.argsort(stable=True)
        num_experts = experts.w2_weight.shape[0]
        boundaries = torch.searchsorted(
            flat[order], torch.arange(num_experts + 1, device=ids.device)
        )
        counts = boundaries.diff()
        busiest = counts.argsort(descending=True)
        assignments = flat.numel()
        output = inputs.new_zeros((assignments + 1, hidden_states.size(-1)))
        for rank in range(min(num_experts, assignments)):
            expert_id = busiest[rank : rank + 1]
            count = counts.index_select(0, expert_id)
            # At most assignments // (rank + 1) rows can belong to this expert.
            capacity = min(tokens, assignments // (rank + 1))
            row = torch.arange(capacity, device=ids.device)
            start = boundaries.index_select(0, expert_id)
            slots = order[(start + row).clamp_max(assignments - 1)]
            source = inputs[slots // topk if fp8 else slots % tokens]
            result = expert(source, expert_id, count)
            output.index_copy_(0, torch.where(row < count, slots, assignments), result)
        if fp8:
            routed = output[:-1].reshape(tokens, topk, -1)
        else:
            routed = output[:-1].reshape(topk, tokens, -1).transpose(0, 1)
    if fp8:
        weighted = (routed * routing.float().unsqueeze(-1)).bfloat16()
        return weighted.float().sum(1).bfloat16()
    weighted = routed * routing.unsqueeze(-1)
    order = ids.argsort(-1)
    token_ids = torch.arange(tokens, device=ids.device)
    result = torch.zeros_like(hidden_states)
    for slot in range(topk):
        result = result + weighted[token_ids, order[:, slot]]
    return result
