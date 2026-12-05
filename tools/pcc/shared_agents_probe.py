# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure four authenticated agents writing independent futures of one GPU prefix."""

import hashlib
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Thread
from time import monotonic
from urllib.request import Request, urlopen

import regex as re
from long_context_probe import answer_fields, gpu_memory_mib
from probe import write_json
from serve_text import open_server, server_parser
from tools.qwen4_tokenizer import Qwen4Tokenizer

from vllm.entrypoints.common.startup import cli_env_setup
from vllm.entrypoints.pcc.worker import PCCWorker

CODES = {"Orchard": "6839", "Cape": "7413", "Basin": "2951", "Copper": "5027"}


def first_visible_code(text):
    match = re.search(r"\b[0-9]{4}\b", text)
    return match[0] if match else None


def run(args, server, key, model):
    url = f"http://127.0.0.1:{server.server_address[1]}"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    tokenizer = Qwen4Tokenizer(args.model)
    prefix = list(map(int, args.prefix_ids.read_text().split()))
    if len(prefix) < 4096:
        raise ValueError("Expected at least 4,096 prompt tokens")

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        return urlopen(Request(url + path, data=payload, headers=headers), timeout=1800)

    def json_request(path, body=None):
        with request(path, body) as response:
            return json.load(response)

    backend = model.backend
    before = backend.work_counters()
    start = monotonic()
    created = json_request(
        "/cow/create",
        dict(
            branch="archive",
            token_ids=prefix,
            operation_id="archive-root",
            stream=False,
        ),
    )
    root_seconds = monotonic() - start
    root = json_request("/cow/head?branch=archive")
    assert root["tip"] == created["receipt"]["snapshot"]
    after_root = backend.work_counters()
    assert after_root["forward_tokens"] - before["forward_tokens"] == len(prefix)
    mem_root = gpu_memory_mib()
    heads = {}
    for label in CODES:
        json_request(
            "/cow/fork",
            dict(
                name=label,
                snapshot=root["tip"],
            ),
        )
        head = json_request(f"/cow/head?branch={label}")
        assert head["tip"] == root["tip"]
        heads[label] = head
    assert backend.work_counters()["forward_tokens"] == after_root["forward_tokens"]
    barrier = Barrier(4)

    def agent(label):
        suffix = tokenizer.encode(
            f"\nQuestion. What is the precise inspection code for {label}?\nAnswer. "
        )
        barrier.wait(timeout=60)
        started = monotonic()
        times, tokens = [], []
        complete = None
        with request(
            "/cow/generate",
            dict(
                branch=label,
                revision=heads[label]["revision"],
                operation_id=f"ask-{label}",
                rendered_token_ids=prefix + suffix,
                max_tokens=args.output_tokens,
                stream=True,
            ),
        ) as response:
            for line in response:
                event = json.loads(line)
                if event["event"] == "token":
                    times.append(monotonic())
                    tokens.append(event["token"])
                elif event["event"] == "complete":
                    complete = event
                elif event["event"] == "error":
                    raise RuntimeError(event)
        end = monotonic()
        assert (
            complete is not None and tokens == complete["answer"]["tokens"] and tokens
        )
        sid = complete["receipt"]["snapshot"]
        assert json_request(f"/cow/head?branch={label}")["tip"] == sid
        counters = complete["answer"]["counter_deltas"]
        assert counters["forward_tokens"] == len(suffix) + len(tokens)
        fields = answer_fields(tokenizer, tokens)
        code = first_visible_code(fields["visible_answer"])
        return dict(
            branch=label,
            snapshot=sid,
            suffix=suffix,
            tokens=tokens,
            **fields,
            first_visible_code=code,
            retrieved=code == CODES[label],
            start=started,
            end=end,
            ttft_ms=(times[0] - started) * 1000,
            latency_ms=(end - started) * 1000,
            counters=counters,
            prefix_forwards=0,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        agents = list(pool.map(agent, CODES))
    tips = [root["tip"], *(agent["snapshot"] for agent in agents)]
    assert len(set(tips)) == 5 and json_request("/cow/head?branch=archive") == root
    # Inspect the same live worker and the actual five images the HTTP clients used.
    # Looking up a missing tip through materialize() could silently reconstruct it.
    assert all(sid in model.cache for sid in tips)
    handles = [model.cache[sid].blob.handle for sid in tips]
    ownership = backend._rpc(PCCWorker.pcc_page_ownership, handles)
    after = backend.work_counters()
    new_forwards = sum(len(agent["suffix"]) + len(agent["tokens"]) for agent in agents)
    assert after["forward_tokens"] - after_root["forward_tokens"] == new_forwards
    span = max(agent["end"] for agent in agents) - min(
        agent["start"] for agent in agents
    )
    receipt = dict(
        worker=backend.native_pid,
        profile=backend.profile["execution_profile_id"],
        prefix_tokens=len(prefix),
        prefix_sha256=hashlib.sha256(args.prefix_ids.read_bytes()).hexdigest(),
        root=root["tip"],
        root_seconds=root_seconds,
        root_forwards=len(prefix),
        suffix_and_output_forwards=new_forwards,
        gpu_mib_after_root=mem_root,
        gpu_mib_after_agents=gpu_memory_mib(),
        ownership=ownership,
        root_counters=after_root,
        terminal_counters=after,
        aggregate_output_tokens_per_second=sum(len(a["tokens"]) for a in agents) / span,
        agents=agents,
    )
    write_json(args.output, receipt)
    assert all(agent["retrieved"] for agent in agents), "Agent retrieval failed"
    assert ownership["bytes_by_owner_count"]["5"] > 0
    assert all(size > 0 for size in ownership["exclusive_bytes"][1:])
    assert ownership["physical_bytes"] < sum(ownership["snapshot_bytes"])


def main():
    cli_env_setup()
    parser = server_parser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-ids", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.output_tokens < 1 or args.mtp_depth:
        parser.error("Use a text prefix of at least 4,096 tokens with MTP off")
    key = secrets.token_urlsafe(32)
    with open_server(args, key) as (server, _, model):
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            run(args, server, key, model)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
