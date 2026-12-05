# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare an eager Qwen4 PCC prefill with the independent Transformers decoder."""

import argparse
import inspect
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from checkpoint_io import VOCAB_SIZE, digest, read_manifest, sha256_file
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

MAX_ABS = 0.05
MAX_RMS = 0.005
LANGUAGE = "model.language_model."


def indexer_mask(indexer, hidden, position_embeddings, attention_mask, cache, *, dtype):
    """Select completed compression groups and the visible tail of a text prefill."""
    visible = attention_mask == 0
    batch, count, _ = hidden.shape
    end = visible.size(-1)
    if cache is None and end <= indexer.token_budget:
        return visible
    group = indexer.compress_ratio
    heads, width = indexer.index_n_heads, indexer.index_head_dim
    complete = end // group
    projected = indexer.index_qk_proj(hidden).reshape(batch, count, heads + 1, width)
    cos, sin = position_embeddings
    raw = projected[:, :, heads]
    if cache is not None:
        raw = cache.update_indexer(raw, indexer.layer_idx)
    if raw.size(1) != end:
        raise ValueError("Independent indexer history differs from the causal mask")
    if end <= indexer.token_budget:
        return visible
    query = hf.apply_rotary_pos_emb(
        indexer.q_layernorm(projected[:, :, :heads]),
        cos=cos[:, -count:],
        sin=sin[:, -count:],
        unsqueeze_dim=2,
    )
    raw = raw[:, : complete * group]
    pooled = raw.float().reshape(batch, complete, group, width).mean(2).bfloat16()
    key = hf.apply_rotary_pos_emb(
        indexer.k_layernorm(pooled).unsqueeze(2),
        cos=cos[:, : complete * group : group],
        sin=sin[:, : complete * group : group],
        unsqueeze_dim=2,
    ).squeeze(2)
    scores = (
        torch.einsum("bthd,bkd->bthk", query.to(dtype).float(), key.to(dtype).float())
        .relu()
        .sum(2)
    )
    positions = torch.arange(end, device=hidden.device)
    visible_groups = (positions[-count:] + 1) // group
    completed = torch.arange(complete, device=hidden.device) < visible_groups[:, None]
    ranked = scores.masked_fill(~completed, -torch.inf).argsort(
        dim=-1, descending=True, stable=True
    )
    chosen = ranked[:, :, : indexer.block_topk]
    selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, chosen, chosen < visible_groups[None, :, None]
    )
    selected = F.pad(selected.repeat_interleave(group, -1), (0, end % group))
    tail = positions >= (visible_groups * group)[:, None]
    return visible & (selected | tail).unsqueeze(1)


class Weights:
    """Read only the layer or embedding rows currently being evaluated."""

    def __init__(self, directory, stack):
        self.index = json.loads(
            (directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.shards = {
            name: stack.enter_context(safe_open(directory / name, framework="pt"))
            for name in set(self.index.values())
        }

    def tensor(self, name):
        return self.shards[self.index[name]].get_tensor(name)

    def row(self, name, index):
        return self.shards[self.index[name]].get_slice(name)[index : index + 1]

    def place(self, module, prefix, skip=()):
        for name, _ in list(module.named_parameters()):
            if name.startswith(skip):
                continue
            parent, _, key = name.rpartition(".")
            tensor = self.tensor(prefix + name).to("cuda", torch.bfloat16)
            setattr(
                module.get_submodule(parent), key, torch.nn.Parameter(tensor, False)
            )

    def place_lexical(self, module, prefix):
        for name in (
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        ):
            setattr(module, name, self.tensor(prefix + name).cuda())
        prefix += "ngram_embedding."
        first = prefix + "shard_0.weight"
        shard_size = self.shards[self.index[first]].get_slice(first).get_shape()[0]
        scale_name = prefix + "weight_scale"
        scale = self.tensor(scale_name).item() if scale_name in self.index else 1.0

        def lookup(ids):
            unique, inverse = ids.cpu().unique(return_inverse=True)
            rows = []
            for token in unique.tolist():
                shard, row = divmod(token, shard_size)
                rows.append(self.row(f"{prefix}shard_{shard}.weight", row))
            table = (torch.cat(rows).float() * scale).to(ids.device, torch.bfloat16)
            return table[inverse.to(ids.device)]

        module.ngram_embedding.forward = lookup

    def expert_weight(self, prefix, expert, name, e8m0=False):
        key = f"{prefix}{expert}.{name}_proj.weight"
        values = self.tensor(key).to("cuda", torch.float32)
        scales = self.tensor(key + "_scale_inv").to("cuda", torch.float32)
        decoded = (
            values
            * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[
                : values.shape[0], : values.shape[1]
            ]
        )
        if not e8m0:
            return decoded
        rows, cols = decoded.shape
        blocks = decoded.reshape(rows // 128, 128, cols // 128, 128)
        peak = blocks.abs().amax((1, 3), keepdim=True).clamp_min(1e-4)
        scale = (peak / 448).log2().ceil().exp2()
        return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(
            decoded
        )


def fp8_activations(values, min_amax, e8m0=False):
    groups = values.float().unflatten(-1, (-1, 128))
    scales = groups.abs().amax(-1, keepdim=True).clamp_min(min_amax) / 448
    if e8m0:
        scales = scales.log2().ceil().exp2()
    encoded = (groups / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (encoded.float() * scales).flatten(-2)


def fp8_experts(weights, prefix, hidden, ids, routing, *, e8m0=False):
    inputs = fp8_activations(hidden, 1e-10, e8m0)
    slots = hidden.new_empty(
        (*ids.shape, hidden.shape[-1]), dtype=torch.float32 if e8m0 else hidden.dtype
    )
    for expert in ids.unique().tolist():
        row, slot = torch.where(ids == expert)
        x = inputs[row]
        gate = F.linear(
            x, weights.expert_weight(prefix, expert, "gate", e8m0)
        ).bfloat16()
        up = F.linear(x, weights.expert_weight(prefix, expert, "up", e8m0)).bfloat16()
        middle = F.silu(gate.float()) * up.float()
        middle = (
            fp8_activations(middle.bfloat16(), 448e-10, True)
            if e8m0
            else fp8_activations(middle, 1 / 512)
        )
        down = F.linear(middle, weights.expert_weight(prefix, expert, "down", e8m0))
        if e8m0:
            down = down.bfloat16().float()
        slots[row, slot] = (down * routing[row, slot, None].float()).to(slots.dtype)
    return slots.float().sum(1).bfloat16()


def nvfp4_cache_values(values):
    """Round post-RoPE KV to the closest scaled E2M1 value, with even ties."""
    groups = values.float().unflatten(-1, (-1, 16))
    scales = (groups.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448)
    scales = scales.to(torch.float8_e4m3fn).float()
    # List even codes first so argmin resolves midpoint ties to even.
    levels = values.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6], dtype=torch.float32)
    distance = (groups.abs().unsqueeze(-1) - scales.unsqueeze(-1) * levels).abs()
    rounded = levels[distance.argmin(-1)] * scales
    return rounded.copysign(groups).flatten(-2).to(values.dtype)


@torch.inference_mode()
def reference_head(model, manifest, *, image=None, modality="image", batch_sizes=None):
    if batch_sizes is not None and (
        not batch_sizes
        or image is not None
        or any(type(n) is not int or n <= 0 for n in batch_sizes)
        or sum(batch_sizes) != len(manifest["prefix"])
    ):
        raise ValueError("Independent text batches must cover every consumed position")
    profile = manifest["profile"]
    config_json = json.loads((model / "config.json").read_text())
    fp8 = "quantization_config" in config_json
    scale_format = manifest.get("fp8_e8m0", profile.get("fp8_e8m0"))
    e8m0 = scale_format is True
    if fp8 and (
        config_json["quantization_config"].get("weight_block_size") != [128, 128]
        or config_json["quantization_config"].get("quant_method") != "fp8"
        or not (
            (profile["moe_backend"] == "triton" and scale_format is False)
            or (
                profile["moe_backend"] == "auto"
                and e8m0
                and profile["gpu"].startswith("NVIDIA RTX PRO 6000 Blackwell")
            )
        )
    ):
        raise ValueError("Unsupported FP8 expert format or scale configuration")
    if (
        profile["dtype"] != "torch.bfloat16"
        or profile["kv_cache_dtype"] not in ("auto", "nvfp4")
        or profile["indexer_dtype"] not in ("auto", "fp8")
        or profile["indexer_topk"] != "torch"
    ):
        raise ValueError("Unsupported reference cache format or QSA ordering")
    config = config_json["text_config"]
    config["layer_types"] = [
        "indexed_attention" if t == "full_attention" else t
        for t in config["layer_types"]
    ]
    config = Qwen4ExpTextConfig.from_dict(config)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    index_dtype = (
        torch.float8_e4m3fn if profile["indexer_dtype"] == "fp8" else torch.bfloat16
    )
    tokens = torch.tensor([manifest["prefix"]], device="cuda")
    count = tokens.shape[1]
    positions = torch.arange(count, device="cuda").expand(3, 1, -1)
    if image is not None:
        start, image_embeddings, image_positions = image
        stop = start + len(image_embeddings)
        if not 0 <= start < stop <= count or image_positions.shape != positions.shape:
            raise ValueError("Image rows or three-axis positions do not fit the prefix")
        if not torch.all(tokens[:, start:stop] == config_json[modality + "_token_id"]):
            raise ValueError("Unexpected placeholders at retained embedding rows")
        positions = image_positions.to(device="cuda", dtype=torch.long)
    mask = torch.zeros((1, 1, count, count), device="cuda", dtype=torch.bfloat16)
    mask.masked_fill_(
        torch.ones_like(mask, dtype=torch.bool).triu(1), torch.finfo(mask.dtype).min
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    with ExitStack() as stack:
        # Always execute the Transformers PyTorch fallbacks, including on hosts
        # with optional fused convolution or linear-attention packages installed.
        for name in (
            "torch_chunk_gated_delta_rule",
            "causal_conv1d_fn",
            "torch_recurrent_gated_delta_rule",
            "causal_conv1d_update",
        ):
            stack.enter_context(
                patch.object(hf, name, inspect.unwrap(getattr(hf, name)))
            )
        if profile["kv_cache_dtype"] == "nvfp4":
            attention = hf.eager_attention_forward

            def quantized_attention(module, query, key, value, *args, **kwargs):
                return attention(
                    module,
                    query,
                    nvfp4_cache_values(key),
                    nvfp4_cache_values(value),
                    *args,
                    **kwargs,
                )

            stack.enter_context(
                patch.object(hf, "eager_attention_forward", quantized_attention)
            )
        weights = Weights(model, stack)
        embeddings = torch.cat(
            [
                weights.row(LANGUAGE + "embed_tokens.weight", token)
                for token in manifest["prefix"]
            ]
        ).to("cuda", torch.bfloat16)
        if image is not None:
            embeddings[start:stop].copy_(image_embeddings)
        hidden = embeddings.unsqueeze(0).repeat(1, 1, config.hc_count)
        rotary = hf.Qwen4ExpTextRotaryEmbedding(config=config).cuda()(hidden, positions)
        for i in range(config.num_hidden_layers):
            with torch.device("meta"):
                layer = hf.Qwen4ExpTextDecoderLayer(config, i).eval()
            prefix = f"{LANGUAGE}layers.{i}."
            skip = ("ple.ple_embedding.",)
            if fp8:
                skip += ("mlp.experts.",)
                layer.mlp.experts.forward = partial(
                    fp8_experts, weights, prefix + "mlp.experts.", e8m0=e8m0
                )
            weights.place(layer, prefix, skip)
            if layer.ple is not None:
                weights.place_lexical(
                    layer.ple.ple_embedding, prefix + "ple.ple_embedding."
                )
            if layer.layer_type == "indexed_attention":
                indexer = layer.self_attn.indexer
                indexer.forward = partial(indexer_mask, indexer, dtype=index_dtype)
            if batch_sizes is None:
                hidden = layer(
                    hidden,
                    position_embeddings=rotary,
                    attention_mask=mask,
                    ple_input_ids=tokens,
                )
            else:
                # A layer owns its KV, recurrence, convolution and lexical state for
                # the entire prefix. Process every chunk before releasing the layer.
                cache = hf.DynamicCache(config=config)
                parts = []
                start = 0
                for length in batch_sizes:
                    end = start + length
                    parts.append(
                        layer(
                            hidden[:, start:end],
                            position_embeddings=tuple(t[:, :end] for t in rotary),
                            attention_mask=mask[:, :, start:end, :end],
                            ple_input_ids=tokens[:, start:end],
                            cache=cache,
                        )
                    )
                    start = end
                hidden = torch.cat(parts, dim=1)
                del parts, cache
            del layer
        with torch.device("meta"):
            mixer = hf.Qwen4ExpTextGatedResidual(config, use_combine=False)
        weights.place(mixer, LANGUAGE + "hyper_connection_mixer.")
        head = weights.tensor("lm_head.weight").to("cuda", torch.bfloat16)
        return mixer(hidden[:, -1:])[0], head


@torch.inference_mode()
def reference_logits(
    model, manifest, *, image=None, modality="image", batch_sizes=None
):
    hidden, head = reference_head(
        model, manifest, image=image, modality=modality, batch_sizes=batch_sizes
    )
    return F.linear(hidden, head).float().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="PCC state.safetensors")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--prefill-chunk",
        type=int,
        help="Use independent Transformers cache state across bounded text batches",
    )
    parser.add_argument(
        "--embedding", type=Path, help="Retained SVE1 payload for an image checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Reference evidence directory"
    )
    args = parser.parse_args()
    with safe_open(args.checkpoint, framework="pt") as checkpoint:
        manifest = read_manifest(checkpoint)
        measured = checkpoint.get_tensor("frontier")
    if measured.shape != (1, VOCAB_SIZE) or measured.dtype != torch.float32:
        raise ValueError("Expected one complete FP32 logit row")
    if digest(measured) != manifest["tensors"]["frontier"]:
        raise ValueError("Capture frontier digest mismatch")
    for name, expected in manifest["profile"]["model_manifest"].items():
        if sha256_file(args.model / name) != expected:
            raise ValueError(f"Reference model metadata differs for {name}")
    image = None
    binding = manifest.get("image")
    if manifest.get("images"):
        (binding,) = manifest["images"]
    if bool(args.embedding) != (binding is not None):
        raise ValueError("An image checkpoint requires its bound embedding")
    if binding is not None:
        from image_probe import hf_positions, image_embeddings
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

        config = Qwen4ExpConfig.from_dict(
            json.loads((args.model / "config.json").read_text())
        )
        prefix = manifest["prefix"]
        positions = hf_positions(prefix, binding, config)
        matrix = image_embeddings(
            args.embedding, binding, config.text_config.hidden_size, len(prefix)
        )
        image = (binding["offset"], matrix, positions)
    batch_sizes = None
    if args.prefill_chunk is not None:
        if args.prefill_chunk <= 0:
            parser.error("The prefill chunk must be positive")
        length = len(manifest["prefix"])
        batch_sizes = [
            min(args.prefill_chunk, length - i)
            for i in range(0, length, args.prefill_chunk)
        ]
    reference = reference_logits(
        args.model,
        manifest,
        image=image,
        batch_sizes=batch_sizes,
        modality=binding.get("modality", "image") if binding else "image",
    )
    if reference.shape != measured.shape:
        raise ValueError("Reference and captured vocabularies differ")
    errors = measured.double() - reference.double()
    finite = bool(torch.isfinite(errors).all())
    maximum = float(errors.abs().max()) if finite else None
    rms = float(errors.square().mean().sqrt()) if finite else None
    ref_top = reference.topk(5).indices[0].tolist()
    measured_top = measured.topk(5).indices[0].tolist()
    passed = (
        finite
        and ref_top[0] == measured_top[0]
        and maximum <= MAX_ABS
        and rms <= MAX_RMS
    )
    report = {
        "passed": passed,
        "prefix_length": len(manifest["prefix"]),
        "logits": measured.numel(),
        "finite": finite,
        "vllm_top5": measured_top,
        "torch_top5": ref_top,
        "max_abs": maximum,
        "max_abs_limit": MAX_ABS,
        "rms": rms,
        "rms_limit": MAX_RMS,
        "vllm_sha256": digest(measured),
        "torch_sha256": digest(reference),
    }
    if batch_sizes is not None:
        report["prefill_batch_sizes"] = batch_sizes
    args.output.mkdir(parents=True, exist_ok=True)
    save_file({"logits": reference}, args.output / "torch-frontier.safetensors")
    result = json.dumps(report, indent=2)
    (args.output / "comparison.json").write_text(result + "\n")
    print(result)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
