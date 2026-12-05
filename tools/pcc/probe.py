# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run each stage of the PCC checkpoint probe in a fresh vLLM engine."""

import argparse
import json
from pathlib import Path

import torch
from checkpoint_io import VOCAB_SIZE, digest, read_manifest
from checkpoint_worker import CONTINUATION
from safetensors import safe_open
from safetensors.torch import load_file

FIXTURE = [5, 123, 123, 248044, 88, 248044, 1045, 248319, 2096, 400, 493]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def compare(directory):
    capture = json.loads((directory / "capture.json").read_text())
    reopen = json.loads((directory / "reopen.json").read_text())
    assert capture["pid"] != reopen["pid"]
    assert capture["checkpoint_sha256"] == reopen["checkpoint_sha256"]
    assert capture["frontier_sha256"] == reopen["frontier_sha256"]
    assert capture["seed"] == reopen["seed"]
    assert capture["prefix_length"] == reopen["prefix_length"]
    if "source_version" in capture:
        assert capture["source_version"] == reopen["source_version"]
    length = capture["prefix_length"]
    assert len(capture["continuation"]) == len(reopen["continuation"]) == CONTINUATION
    reference = load_file(str(directory / "capture-continuation.safetensors"))
    restored = load_file(str(directory / "reopen-continuation.safetensors"))
    diagnostic = []
    for step, (before, after) in enumerate(
        zip(capture["continuation"], reopen["continuation"], strict=True)
    ):
        original = reference[f"step_{step}"]
        reopened = restored[f"step_{step}"]
        for tensor, record in ((original, before), (reopened, after)):
            if tensor.shape != (1, VOCAB_SIZE) or tensor.dtype != torch.float32:
                raise ValueError(f"Invalid full logit row at continuation step {step}")
            if digest(tensor) != record["logit_sha256"]:
                raise ValueError(f"Logit evidence digest mismatch at step {step}")
        difference = original - reopened
        diagnostic.append(
            {
                "position": length + step,
                "same_forward_ids": before["forward_ids"] == after["forward_ids"],
                "same_sampled_ids": before["sampled"] == after["sampled"],
                "same_logit_bytes": torch.equal(
                    original.view(torch.uint8), reopened.view(torch.uint8)
                ),
                "max_abs": float(difference.abs().max()),
                "rms": float(difference.square().mean().sqrt()),
            }
        )
    positions = [
        position
        for step in reopen["continuation"]
        for position in step["forward_positions"]
    ]
    result = {
        "version": capture.get("source_version", capture["profile"]["version"]),
        "frontier_tokens": length,
        "source_worker_pid": capture["pid"],
        "restored_worker_pid": reopen["pid"],
        "disk_bytes": capture["checkpoint_bytes"],
        "cache_groups": len(capture["tables"]),
        "frontier_logits": VOCAB_SIZE,
        "frontier_logit_bytes_equal": True,
        "prefix_forwards": sum(position < length for position in positions),
        "positions": positions,
        "continuation": diagnostic,
    }
    write_json(directory / "result.json", result)
    if positions != list(range(length, length + CONTINUATION)):
        raise SystemExit("The reopened worker did not forward only the suffix")
    if not all(
        row["same_forward_ids"] and row["same_sampled_ids"] and row["same_logit_bytes"]
        for row in diagnostic
    ):
        raise SystemExit(
            "The continuation diverged. See result.json for full-logit errors."
        )


def public_generation(engine, directory, prefix, prompt=None, *, mtp_depth=0):
    from vllm import SamplingParams

    with safe_open(str(directory / "state.safetensors"), framework="pt") as saved:
        frontier = saved.get_tensor("frontier")
        seed = read_manifest(saved)["seed"]
    continuation = load_file(str(directory / "capture-continuation.safetensors"))
    capture = json.loads((directory / "capture.json").read_text())
    expected_tokens = [seed, *(s["sampled"] for s in capture["continuation"])]
    rows = [frontier, *(continuation[f"step_{i}"] for i in range(CONTINUATION))]
    params = SamplingParams(
        temperature=0,
        ignore_eos=True,
        max_tokens=len(rows),
        detokenize=False,
        logprobs=-1,
        flat_logprobs=True,
    )
    (request,) = engine.generate(
        [prompt if prompt is not None else {"prompt_token_ids": prefix}],
        params,
        use_tqdm=False,
    )
    (output,) = request.outputs
    flat = output.logprobs
    if list(request.prompt_token_ids) != prefix:
        raise ValueError("Public generation consumed different prompt tokens")
    if not request.finished or flat is None or len(flat) != len(rows):
        raise ValueError("Public generation did not return every full logit row")
    row_hashes = []
    for i, expected in enumerate(rows):
        start, end = flat.start_indices[i], flat.end_indices[i]
        ids = torch.tensor(flat.token_ids[start:end], dtype=torch.long)
        values = torch.tensor(flat.logprobs[start:end], dtype=torch.float32)
        if (
            ids.min() < 0
            or ids.max() >= VOCAB_SIZE
            or ids.unique().numel() != VOCAB_SIZE
        ):
            raise ValueError(f"Public logit row {i} does not cover the vocabulary")
        if not torch.equal(
            values.view(torch.int32), expected.flatten()[ids].view(torch.int32)
        ):
            raise ValueError(
                f"Public raw logits differ from the captured row at step {i}"
            )
        measured = torch.empty_like(expected)
        measured.view(-1).scatter_(0, ids, values)
        row_hashes.append(digest(measured))
    if list(output.token_ids) != expected_tokens:
        raise ValueError("Public greedy tokens differ from the isolated worker")
    spec = {}
    if mtp_depth:
        metrics = {
            m.name: getattr(m, "value", getattr(m, "values", None))
            for m in engine.get_metrics()
            if m.name.startswith("vllm:spec_decode_")
        }
        proposed = metrics["vllm:spec_decode_num_draft_tokens"]
        verified = metrics["vllm:spec_decode_num_verified_tokens"]
        accepted = metrics["vllm:spec_decode_num_accepted_tokens"]
        if not 0 <= accepted <= verified <= proposed or not verified:
            raise ValueError("Native MTP did not verify a draft window")
        spec = {"mtp_depth": mtp_depth, "mtp_metrics": metrics}
    write_json(
        directory / "public.json",
        {
            "prefix_length": len(prefix),
            "token_ids": list(output.token_ids),
            "row_sha256": row_hashes,
            **spec,
        },
    )


def make_engine(args, length, *, with_image=False):
    from vllm import LLM

    gdn_sum = getattr(args, "reference_gdn_sum", False)
    if gdn_sum and not args.reference_arithmetic:
        raise ValueError("Torch GDN reduction requires reference arithmetic")
    grouped_qsa = getattr(args, "reference_grouped_qsa", False)
    if grouped_qsa and not args.reference_arithmetic:
        raise ValueError("Grouped reference attention requires reference arithmetic")
    engine_capacity = max(length + 16, 256)
    mtp_depth = getattr(args, "mtp_depth", 0)
    return LLM(
        model=str(args.model.resolve()),
        trust_remote_code=True,
        language_model_only=not with_image,
        **(
            {"enable_mm_embeds": True, "limit_mm_per_prompt": {"image": 0, "video": 0}}
            if with_image
            else {}
        ),
        max_model_len=engine_capacity,
        max_num_seqs=1,
        max_num_batched_tokens=engine_capacity,
        **(
            {
                "speculative_config": {
                    "method": "mtp",
                    "num_speculative_tokens": mtp_depth,
                },
                "async_scheduling": False,
                "disable_log_stats": False,
            }
            if mtp_depth
            else {}
        ),
        **(
            {"max_logprobs": -1, "logprobs_mode": "raw_logits"}
            if args.mode in ("public", "cow-oracle", "nested-oracle")
            else {
                "worker_extension_cls": {
                    "cow": "cow_worker.CowWorker",
                    "mtp-capture": "mtp_worker.MTPWorker",
                    "mtp-reopen": "mtp_worker.MTPWorker",
                }.get(args.mode, "checkpoint_worker.CheckpointWorker")
            }
        ),
        enable_trace_replay=args.mode == "nested-oracle",
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        num_gpu_blocks_override=64,
        gpu_memory_utilization=0.88,
        enforce_eager=not args.cuda_graphs,
        enable_flashinfer_autotune=False,
        additional_config={
            "qwen4_reference_arithmetic": args.reference_arithmetic,
            **({"qwen4_reference_gdn_sum": True} if gdn_sum else {}),
            **({"qwen4_reference_grouped_qsa": True} if grouped_qsa else {}),
        },
        moe_backend=args.moe_backend,
        gdn_prefill_backend=(
            None if args.gdn_prefill_backend == "auto" else args.gdn_prefill_backend
        ),
        sparse_indexer_topk_backend=args.indexer_topk,
        hf_config_path=str(args.hf_config.resolve()) if args.hf_config else None,
        attention_config={"indexer_kv_dtype": args.indexer_dtype},
        kv_cache_dtype=args.cache_dtype,
        engram_config={
            "cpu_offload": args.engram == "cpu",
            "disk_offload": args.engram == "disk",
        },
    )


def run(args):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "state.safetensors"
    image = None
    embedding_path = getattr(args, "embedding", None)
    if getattr(args, "image_fixture", None) is not None:
        fixture = json.loads(args.image_fixture.read_text())
        prefix, image = fixture["prefix"], fixture["image"]
        length = len(prefix)
    elif args.mode in ("capture", "cow", "cow-oracle", "nested-oracle", "mtp-capture"):
        length = args.tokens
        assert length > 0
        prefix = (FIXTURE * ((length + len(FIXTURE) - 1) // len(FIXTURE)))[:length]
    else:
        with safe_open(str(checkpoint), framework="pt") as saved:
            manifest = read_manifest(saved)
            prefix, image = manifest["prefix"], manifest.get("image")
        length = (
            manifest["original_length"] if args.mode == "mtp-reopen" else len(prefix)
        )
    if bool(embedding_path) != (
        image is not None and args.mode in ("capture", "public")
    ):
        raise ValueError(
            "Image capture and public generation require a retained embedding"
        )
    engine = make_engine(args, length, with_image=image is not None)
    if args.mode in ("mtp-capture", "mtp-reopen"):
        (result,) = engine.collective_rpc(
            "pcc_mtp_restore_probe",
            args=(
                args.mode,
                str(checkpoint),
                prefix if args.mode == "mtp-capture" else None,
            ),
        )
        write_json(directory / f"{args.mode}.json", result)
        return
    if args.mode == "nested-oracle":
        from cow_worker import public_trajectory

        capture = json.loads((directory / "capture.json").read_text())
        trajectory = public_trajectory(
            engine, prefix, [123] * 3 + [400] * 3, trace=True
        )
        assert trajectory["rows"][:4] == capture["rows"]["left"][:4]
        assert trajectory["rows"][-1] == capture["nested_row"]
        write_json(directory / "nested-oracle.json", trajectory)
        return
    if args.mode in ("cow", "cow-oracle"):
        from cow_worker import public_oracle

        if args.mode == "cow":
            (result,) = engine.collective_rpc("pcc_cow_probe", args=(prefix,))
        else:
            result = public_oracle(engine, prefix)
        write_json(directory / f"{args.mode}.json", result)
        return
    if args.mode == "public":
        prompt = None
        if image is not None:
            from image_probe import image_embeddings, image_feature

            config = engine.llm_engine.model_config.hf_config
            feature = image_feature(prefix, image, config)
            matrix = image_embeddings(
                embedding_path, image, config.text_config.hidden_size, length
            )
            start = feature.mm_position.offset
            prompt = dict(
                prompt_token_ids=prefix[: start + 1] + prefix[start + len(matrix) :],
                multi_modal_data={
                    "image": dict(
                        image_embeds=matrix.bfloat16(),
                        image_grid_thw=feature.data["image_grid_thw"].data.unsqueeze(0),
                    )
                },
            )
        public_generation(engine, directory, prefix, prompt, mtp_depth=args.mtp_depth)
        return
    (result,) = engine.collective_rpc(
        "pcc_checkpoint_probe",
        args=(
            args.mode,
            str(checkpoint),
            prefix if args.mode == "capture" else None,
            image,
            str(embedding_path.resolve()) if embedding_path else None,
        ),
    )
    if image is not None:
        from image_probe import hf_positions

        reference = hf_positions(
            prefix, image, engine.llm_engine.model_config.hf_config
        )
        if (
            args.mode == "capture"
            and result["prefill_mrope"] != reference[:, 0].tolist()
        ):
            raise ValueError("vLLM image positions differ from Transformers")
        cursor = int(reference.max()) + 1
        for i, step in enumerate(result["continuation"]):
            if step["mrope"] != [cursor + i] * 3:
                raise ValueError("Image continuation has an incorrect rotary position")
    write_json(directory / f"{args.mode}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in (
        "capture",
        "reopen",
        "public",
        "cow",
        "cow-oracle",
        "nested-oracle",
        "mtp-capture",
        "mtp-reopen",
    ):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--hf-config", type=Path)
        command.add_argument("--reference-arithmetic", action="store_true")
        command.add_argument("--reference-gdn-sum", action="store_true")
        command.add_argument("--reference-grouped-qsa", action="store_true")
        command.add_argument("--cuda-graphs", action="store_true")
        command.add_argument("--engram", choices=("gpu", "cpu", "disk"), required=True)
        command.add_argument("--cache-dtype", choices=("auto", "nvfp4"), default="auto")
        command.add_argument("--indexer-dtype", choices=("auto", "fp8"), default="auto")
        command.add_argument(
            "--indexer-topk",
            choices=("auto", "torch"),
            default="torch",
            help="Stable QSA selection by default. Use auto for comparisons.",
        )
        command.add_argument(
            "--moe-backend", choices=("auto", "triton"), default="auto"
        )
        command.add_argument(
            "--gdn-prefill-backend", choices=("auto", "triton"), default="auto"
        )
    capture = commands.choices["capture"]
    source = capture.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=int)
    source.add_argument("--image-fixture", type=Path)
    for name in ("capture", "public"):
        commands.choices[name].add_argument("--embedding", type=Path)
    commands.choices["public"].add_argument(
        "--mtp-depth", type=int, choices=range(5), default=0
    )
    for name in ("mtp-capture", "mtp-reopen"):
        commands.choices[name].add_argument(
            "--mtp-depth", type=int, choices=range(1, 4), required=True
        )
    for name in ("cow", "cow-oracle", "nested-oracle", "mtp-capture"):
        commands.choices[name].add_argument("--tokens", type=int, required=True)
    commands.add_parser("check").add_argument("directory", type=Path)
    commands.add_parser("cow-check").add_argument("directory", type=Path)
    mtp_check = commands.add_parser("mtp-check")
    mtp_check.add_argument("directory", type=Path)
    mtp_check.add_argument("--oracle", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "mtp-check":
        from mtp_worker import compare as compare_mtp

        write_json(
            args.directory / "mtp-check.json", compare_mtp(args.directory, args.oracle)
        )
    elif args.mode == "cow-check":
        from cow_worker import check_replay

        measured = json.loads((args.directory / "cow.json").read_text())
        oracle = json.loads((args.directory / "cow-oracle.json").read_text())
        write_json(args.directory / "cow-check.json", check_replay(measured, oracle))
    elif args.mode == "check":
        compare(args.directory)
    else:
        run(args)


if __name__ == "__main__":
    main()
