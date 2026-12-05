# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time authenticated PCC token streams from prepared prompts on a single GPU."""

import argparse
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from branchwrite_text_probe import frontier, service
from context_time_travel.execution_receipt import tokens_digest
from probe import write_json
from tools.qwen4_tokenizer import Qwen4Tokenizer
from turn_benchmark import PROMPTS


def benchmark(directory, model, ready, key, depth, limit):
    url = f"http://127.0.0.1:{ready['address'][1]}"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    tokenizer = Qwen4Tokenizer(model)
    prompts = [tokenizer.encode(prompt) for prompt in PROMPTS]

    def request(path, body):
        req = Request(url + path, data=json.dumps(body).encode(), headers=headers)
        try:
            return urlopen(req, timeout=600)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"{path} returned HTTP {exc.code}: {detail}") from exc

    roots = []
    for idx, ids in enumerate(prompts):
        name = f"prompt-{idx}"
        with request(
            "/cow/create",
            dict(branch=name, token_ids=ids, operation_id=name, stream=False),
        ) as response:
            roots.append(json.load(response)["receipt"]["snapshot"])

    def sample(work):
        idx, branch, barrier = work
        barrier.wait(timeout=60)
        start = perf_counter()
        tokens, times = [], []
        answer = None
        with request(
            "/cow/generate",
            dict(
                branch=branch,
                rendered_token_ids=prompts[idx],
                revision=0,
                operation_id=branch + "-generate",
                max_tokens=limit,
                stream=True,
            ),
        ) as response:
            for line in response:
                event = json.loads(line)
                if event["event"] == "token":
                    times.append(perf_counter())
                    tokens.append(event["token"])
                elif event["event"] == "complete":
                    end = perf_counter()
                    answer = event
                elif event["event"] == "error":
                    raise RuntimeError(event)
        assert answer is not None and tokens == answer["answer"]["tokens"]
        assert 1 < len(tokens) <= limit
        counters = answer["answer"]["counter_deltas"]
        assert counters["consumed_tokens"] == len(tokens)
        assert len(tokens) <= counters["forward_tokens"] <= (depth + 1) * len(tokens)
        if depth:
            assert counters["mtp_proposed"] > 0
        return dict(
            prompt=idx,
            tokens=len(tokens),
            start=start,
            end=end,
            first=times[0],
            last=times[-1],
            ttft_ms=1000 * (times[0] - start),
            decode_tps=(len(tokens) - 1) / (times[-1] - times[0]),
            e2e_tps=len(tokens) / (end - start),
            latency_ms=1000 * (end - start),
            counters=counters,
            tokens_sha256=tokens_digest(tokens),
            snapshot=answer["receipt"]["snapshot"],
        )

    results = []
    outputs = {}
    for clients in (1, 4):
        with ThreadPoolExecutor(max_workers=clients) as pool:
            for trial in range(-1, len(prompts)):
                work = []
                barrier = Barrier(clients)
                for offset in range(clients):
                    idx = (max(trial, 0) + offset) % len(prompts)
                    name = f"trial-{trial + 1}-{clients}-{offset}"
                    with request(
                        "/cow/fork",
                        dict(
                            name=name,
                            snapshot=roots[idx],
                        ),
                    ) as response:
                        response.read()
                    work.append((idx, name, barrier))
                streams = list(pool.map(sample, work))
                for row in streams:
                    row["frontier_sha256"] = frontier(
                        directory / "store", row["snapshot"]
                    )
                    identity = (row["tokens_sha256"], row["frontier_sha256"])
                    assert outputs.setdefault(row["prompt"], identity) == identity
                start = min(row["start"] for row in streams)
                end = max(row["end"] for row in streams)
                results.append(
                    dict(
                        clients=clients,
                        warmup=trial < 0,
                        streams=streams,
                        aggregate_e2e_tps=sum(row["tokens"] for row in streams)
                        / (end - start),
                    )
                )
                write_json(directory / "timing.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mtp-depth", type=int, choices=range(4), required=True)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"), required=True)
    parser.add_argument("--indexer-kv-dtype", choices=("auto", "fp8"), required=True)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(mode=0o700)
    key = secrets.token_urlsafe(32)
    with service(
        directory,
        args.model,
        key,
        "service",
        2071,
        mtp_depth=args.mtp_depth,
        kv_cache_dtype=args.kv_cache_dtype,
        indexer_kv_dtype=args.indexer_kv_dtype,
    ) as (ready, pid):
        write_json(
            directory / "server.json",
            dict(
                **ready,
                pid=pid,
                depth=args.mtp_depth,
                kv=args.kv_cache_dtype,
                indexer=args.indexer_kv_dtype,
                limit=args.tokens,
            ),
        )
        benchmark(directory, args.model, ready, key, args.mtp_depth, args.tokens)


if __name__ == "__main__":
    main()
