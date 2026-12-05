# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise authenticated BranchWrite text streaming across a vLLM restart."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from branchwrite.capabilities import CapabilityError
from branchwrite.cow_client import (
    CowClient,
    CowClientError,
    OperationJournal,
    RequestRejected,
)


@contextmanager
def service(
    directory,
    model,
    key,
    stage,
    capacity,
    port=0,
    *,
    grammar_store=None,
    reasoning_effort=None,
    vision_config=None,
    two_frame_video=False,
    mtp_depth=0,
    kv_cache_dtype=None,
    indexer_kv_dtype=None,
):
    log = directory / (stage + ".log")
    args = [
        sys.executable,
        str(Path(__file__).with_name("serve_text.py")),
        "--model",
        str(model),
        "--store",
        str(directory / "store"),
        "--capacity",
        str(capacity),
        "--port",
        str(port),
        "--trust-remote-code",
    ]
    if mtp_depth:
        args.extend(["--mtp-depth", str(mtp_depth)])
    if kv_cache_dtype is not None:
        args.extend(["--kv-cache-dtype", kv_cache_dtype])
    if indexer_kv_dtype is not None:
        args.extend(["--indexer-kv-dtype", indexer_kv_dtype])
    if grammar_store is not None:
        args.extend(["--grammar-store", str(grammar_store)])
    if reasoning_effort is not None:
        args.extend(["--reasoning-effort", reasoning_effort])
    if vision_config is not None:
        args.extend(["--vision-config", str(vision_config)])
    if two_frame_video:
        args.append("--two-frame-video")
    with (
        log.open("w") as writer,
        subprocess.Popen(
            args,
            stdout=writer,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PCC_API_KEY": key},
        ) as server,
    ):
        try:
            with log.open() as reader:
                deadline = time.monotonic() + 600
                while server.poll() is None and time.monotonic() < deadline:
                    line = reader.readline()
                    if line.startswith('{"event": "ready"'):
                        yield json.loads(line), server.pid
                        return
                    if not line:
                        time.sleep(0.1)
                raise RuntimeError(f"PCC service failed to start. See {log}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=90)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def frontier_bytes(store, snapshot):
    envelope = json.loads((store / "checkpoints" / (snapshot + ".json")).read_text())
    manifest = envelope["manifest"]
    assert manifest["logits_count"] == 248320
    with (store / "checkpoints" / (manifest["payload_sha256"] + ".state")).open(
        "rb"
    ) as checkpoint:
        checkpoint.seek(manifest["state_bytes"])
        row = checkpoint.read()
    assert len(row) == 4 * manifest["logits_count"]
    return row


def frontier(store, snapshot):
    return hashlib.sha256(frontier_bytes(store, snapshot)).hexdigest()


def check_torch_fixture(client, store, fixture):
    from safetensors import safe_open

    from vllm.entrypoints.pcc.checkpoint import read_manifest

    expected = json.loads((fixture / "reference/comparison.json").read_text())
    with safe_open(fixture / "state.safetensors", framework="pt") as state:
        tokens = read_manifest(state)["prefix"]
    size = len(tokens)
    assert expected["passed"] and expected["prefix_length"] == size
    name = f"torch-{size}"
    body = dict(branch=name, operation_id=name, token_ids=tokens, stream=False)
    response = client.transport.request(
        "POST", "/cow/create", json.dumps(body).encode()
    )
    result = response.json_value
    assert result["answer"]["counter_deltas"]["forward_tokens"] == size
    digest = frontier(store, result["receipt"]["snapshot"])
    assert digest == expected["torch_sha256"]
    return size, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mtp-depth", type=int, choices=range(4), default=0)
    parser.add_argument("--reference-fixtures", nargs=2, type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(mode=0o700)
    journal = OperationJournal(directory / "client")
    key = secrets.token_urlsafe(32)
    capacity = 2071 if args.reference_fixtures else 512
    with service(
        directory, args.model, key, "capture", capacity, mtp_depth=args.mtp_depth
    ) as (
        ready,
        capture_pid,
    ):
        port = ready["address"][1]
        url = f"http://127.0.0.1:{port}"
        identities = (ready["model_contract_id"], ready["execution_profile_id"])
        options = dict(api_key=key, journal=journal, endpoint_pin=identities[1])
        client = CowClient.http(url, **options)
        capabilities = client.require_capabilities(
            *identities,
            required=("text", "native_checkpoints", "physical_prefix_sharing"),
        )
        assert capabilities["workers"][0]["native"]["inputs"] == ["text"]
        assert (
            capabilities["workers"][0]["native"].get("speculative_depth", 0)
            == args.mtp_depth
        )
        assert not capabilities["features"]["inline_grammars"]["enabled"]
        try:
            CowClient.http(url, journal=journal).transport.request("GET", "/cow/info")
        except RequestRejected as error:
            assert error.status_code == 401
        else:
            raise AssertionError("Anonymous discovery succeeded")
        try:
            client.require_capabilities("0" * 64, identities[1], required=("text",))
        except CapabilityError:
            pass
        else:
            raise AssertionError("Mismatched model identity was accepted")

        torch_rows = dict(
            check_torch_fixture(client, directory / "store", fixture)
            for fixture in args.reference_fixtures or ()
        )
        if args.reference_fixtures:
            assert set(torch_rows) == {67, 2055}
        ns = client.create_namespace("Text restart test", "namespace")["namespace_id"]
        root = client.prepare(
            "root", ns, "Count from one to one hundred in words.", "prepare"
        ).receipt.branch
        first = client.answer(root.name, root.revision, "first", 4)
        source = first.receipt.branch
        assert first.provisional_text and len(first.answer["tokens"]) == 4
        fork = client.fork(source.name, source.tip, "fork", "save-fork")
        warm = client.continue_(fork.name, fork.revision, "warm", 8)
        assert warm.answer["counter_deltas"]["frontier_rows_exported"] == 1
        expected_row = frontier(directory / "store", warm.receipt.snapshot)

        cancellation = []

        def cancel_on_text(_):
            if not cancellation:
                cancellation.append(client.cancel_generation("interrupt"))

        observer = CowClient.http(url, stream_handler=cancel_on_text, **options)
        try:
            observer.continue_(source.name, source.revision, "interrupt", 200)
        except CowClientError:
            assert cancellation and not client.operation("interrupt").durable
        else:
            raise AssertionError("Cancelled stream published")
        assert client.head(source.name) == source

    with service(
        directory, args.model, key, "reopen", capacity, port, mtp_depth=args.mtp_depth
    ) as (
        reopened,
        reopen_pid,
    ):
        assert reopened == ready and reopen_pid != capture_pid
        client = CowClient.http(url, **options)
        assert client.head(source.name) == source
        cold = client.continue_(source.name, source.revision, "cold", 8)
        assert (
            cold.answer["tokens"] == warm.answer["tokens"]
            and len(cold.answer["tokens"]) == 8
        )
        verified = cold.answer.get("native_verification_forwards", 8)
        assert cold.answer["counter_deltas"]["forward_tokens"] == verified
        assert cold.answer["counter_deltas"]["consumed_tokens"] == 8
        if args.mtp_depth:
            assert cold.answer["counter_deltas"]["mtp_proposed"] > 0
            assert all(
                cold.answer["counter_deltas"][key] == warm.answer["counter_deltas"][key]
                for key in (
                    "mtp_proposed",
                    "mtp_accepted",
                    "forward_tokens",
                    "consumed_tokens",
                )
            )
        assert cold.answer["counter_deltas"]["frontier_rows_exported"] == 2
        assert frontier(directory / "store", cold.receipt.snapshot) == expected_row
        assert client.head(fork.name) == warm.receipt.branch
        report = dict(
            model_contract_id=identities[0],
            execution_profile_id=identities[1],
            server_pids=[capture_pid, reopen_pid],
            source=source.tip,
            cancelled=cancellation,
            first_stream=list(first.provisional_text),
            tokens=cold.answer["tokens"],
            text=cold.answer["text"],
            full_row_sha256=expected_row,
            cold_counters=cold.answer["counter_deltas"],
            warm_counters=warm.answer["counter_deltas"],
            torch_rows=torch_rows,
            prefix_forwards=0,
        )
        (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
